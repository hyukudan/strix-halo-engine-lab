#pragma once

#include "strix/hip/core/b17_decode.cuh"
#include "strix/moe/var16_tile_plan.hpp"
#include <cstddef>
#include <cstdint>

#ifdef __HIPCC__
#include "strix/hip_arch_caps.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_ext.h>
#define STRIX_REGW_HD __host__ __device__
#else
#define STRIX_REGW_HD
#endif

namespace strix::hip::core::regw {
// Only the slot needs 32 bits. Keep the bucket workspace compact.
struct Tile {
    unsigned first;
    std::uint16_t expert, rows;
};
static_assert(sizeof(Tile) == 8);

STRIX_REGW_HD constexpr Tile pack(moe::var16::Tile t) {
    return {t.first, static_cast<std::uint16_t>(t.expert), static_cast<std::uint16_t>(t.rows)};
}

inline constexpr unsigned max_experts = 65535U;
inline constexpr unsigned max_slots = 196608;
inline constexpr unsigned tile_align = 256U;
constexpr bool admitted(unsigned experts, std::size_t slots) {
    // Grid Y is bounded by experts for F1-F6 and max_slots / 97 (2026) for F7.
    return experts && experts <= max_experts && slots && slots <= max_slots;
}
constexpr bool admits(unsigned experts, unsigned expert_hidden_dim,
                      unsigned w2_out, unsigned ep_world = 1U) noexcept {
    return ep_world == 1U && experts && experts <= max_experts &&
           expert_hidden_dim && expert_hidden_dim % tile_align == 0U &&
           w2_out && w2_out % tile_align == 0U;
}

// F6/F7 hold 96/112 FP32 accumulators per lane. Relax the wave floor
// only where Clang 24 spilled, keeping the full tile and one weight pass.
STRIX_REGW_HD constexpr unsigned wave_floor(unsigned bucket, bool relax) {
    return relax && (bucket == 6 || bucket == 7) ? 6U : 8U;
}

// Each CTA owns the entire tile and reads its weights once.
STRIX_REGW_HD constexpr unsigned parts(unsigned) { return 1; }

inline constexpr unsigned ordered_limit = 1024;
inline constexpr unsigned full_rows = moe::var16::max_rows;

STRIX_REGW_HD inline unsigned prefix_full(unsigned *base, unsigned experts) {
    unsigned total = 0;
    for (unsigned e = 0; e < experts; ++e) {
        const unsigned count = base[e];
        base[e] = total;
        total += count;
    }
    return total;
}

STRIX_REGW_HD inline unsigned place_full(Tile *tiles, unsigned pos, unsigned expert,
                                         unsigned first, unsigned end) {
    for (; end - first >= full_rows; first += full_rows)
        tiles[pos++] = pack({expert, first, full_rows});
    return first;
}

// Check every B17 exponent once during upload, even across unaligned chunk boundaries.
inline bool admitted_chunk(const std::uint8_t *data, std::size_t bytes, std::size_t done) {
    for (std::size_t i = (17 - done % 17) % 17; i < bytes; i += 17)
        if (data[i] > 128) return false;
    return true;
}

// One partial tile per expert. The last bucket also holds all full tiles.
inline constexpr unsigned buckets = 7;
constexpr bool only_first_bucket(unsigned max_expert_rows) {
    return max_expert_rows <= moe::var16::fragment;
}
struct Counts { unsigned size[buckets]; };

STRIX_REGW_HD constexpr unsigned limit(unsigned f, unsigned experts, unsigned slots) {
    const unsigned bound = slots / (16 * (f - 1) + 1);
    return f == buckets || bound < experts ? bound : experts;
}

STRIX_REGW_HD constexpr std::size_t offset(unsigned f, unsigned experts, unsigned slots) {
    std::size_t base = 0;
    for (unsigned i = 1; i < f; ++i) base += limit(i, experts, slots);
    return base;
}

constexpr std::size_t capacity(unsigned experts, unsigned slots) {
    return offset(buckets + 1, experts, slots);
}

STRIX_REGW_HD constexpr unsigned column(unsigned tid, unsigned peer) {
    return tid ^ (peer * 16);
}

STRIX_REGW_HD constexpr unsigned row(unsigned f, unsigned tid, unsigned i) {
    return 16 * f + 2 * i + ((tid >> 4) & 1);
}

// F7 owns 97..112 rows. Only its last fragment can need a store mask.
// Keep the expensive Up activation outside lane-dependent branches for rows 0..95.
template<unsigned Bucket, bool Up>
STRIX_REGW_HD constexpr bool store_row(unsigned r, unsigned rows) {
    if constexpr (Up && Bucket == 7)
        if (r < (Bucket - 1) * moe::var16::fragment) return true;
    return r < rows;
}

using b17::decode_word;
using b17::table_range;
// Match B17Ops scalar +0 for nibble 8 at exponents 114 and 140.
using b17::lds_table_range;
using b17::twice;

// E2M1 * 2^-14. Scalar B17 maps code 8 to +0 below the table range.
// Adding 0x7e sets the sign mask only for nonzero magnitudes, without byte carries.
template<unsigned Half>
STRIX_REGW_HD inline b17::HalfPairs unpack_word(unsigned w, unsigned e) {
    const unsigned mag = (Half ? w >> 3 : w << 1) & 0x0e0e0e0eU;
    const unsigned sign = (Half ? w : w << 4) & 0x80808080U;
    const unsigned m = mag | (sign & ((mag + 0x7e7e7e7eU) | (e >= 115 ? ~0U : 0U)));
    return {b17::perm_bytes(0, m, 0x010c000cU), b17::perm_bytes(0, m, 0x030c020cU)};
}

STRIX_REGW_HD constexpr unsigned scale_bits(unsigned e) {
    return e ? (e + 14) << 23 : 0;
}

#ifdef __HIPCC__
struct Work {
    Counts *counts;
    Tile *tiles; // capacity(experts, slots) entries, private to this stream
    std::size_t entries;
};

static __global__ void group(Work work, const unsigned *starts, unsigned experts, unsigned slots) {
    const unsigned tid = threadIdx.x;
    __shared__ unsigned base[ordered_limit];
    const bool ordered = experts <= ordered_limit;
    if (ordered) {
        for (unsigned e = tid; e < experts; e += 256)
            base[e] = (starts[e + 1] - starts[e]) / full_rows;
        __syncthreads();
        if (!tid) work.counts->size[buckets - 1] = prefix_full(base, experts);
    }
    if (tid < buckets - unsigned(ordered)) work.counts->size[tid] = 0;
    __syncthreads();
    for (unsigned e = tid; e < experts; e += 256) {
        const unsigned end = starts[e + 1];
        unsigned first = starts[e];
        if (ordered) {
            first = place_full(work.tiles + offset(buckets, experts, slots), base[e], e, first, end);
        }
        // F7 tails append after the reserved full tiles.
        while (first < end) {
            const auto t = moe::var16::next(e, first, end);
            const unsigned f = t.fragments();
            const unsigned pos = atomicAdd(&work.counts->size[f - 1], 1U);
            work.tiles[offset(f, experts, slots) + pos] = pack(t);
            first += t.rows;
        }
    }
}

using Frag = _Float16 __attribute__((ext_vector_type(16)));
using Payload = unsigned __attribute__((ext_vector_type(4)));
using Words = unsigned __attribute__((ext_vector_type(8)));

template<unsigned Half>
__device__ __forceinline__ Frag unpack(Payload payload, unsigned e) {
    // Binding checks e <= 128 before launch, so 2^(e-113) fits binary16.
    using P2 = _Float16 __attribute__((ext_vector_type(2)));
    const auto s = static_cast<_Float16>(__uint_as_float(scale_bits(e)));
    const P2 s2 = {s, s};
    Words bits;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const auto pair = unpack_word<Half>(payload[i], e);
        bits[2 * i] = __builtin_bit_cast(unsigned, __builtin_bit_cast(P2, pair.first) * s2);
        bits[2 * i + 1] = __builtin_bit_cast(unsigned, __builtin_bit_cast(P2, pair.second) * s2);
    }
    return __builtin_bit_cast(Frag, bits);
}

struct Chunk {
    Payload codes[2];
    unsigned exponent[2];
};

__device__ __forceinline__ Chunk load_chunk(const std::uint8_t *w) {
    Chunk chunk;
#pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        chunk.exponent[i] = w[17 * i];
        __builtin_memcpy(&chunk.codes[i], w + 17 * i + 1, 16);
    }
    return chunk;
}

#if defined(__gfx1151__) && __clang_major__ == 24
inline constexpr bool relax_large_tiles = true;
#else
inline constexpr bool relax_large_tiles = false;
#endif

template<unsigned Bucket, bool Up, class Ops>
__global__ __launch_bounds__(256, wave_floor(Bucket, relax_large_tiles)) void gemm(
    const Counts *counts, const Tile *tiles, const std::uint8_t *weights,
    const _Float16 *x, void *out, unsigned k, unsigned n, float clamp) {
#if STRIX_HAS_WMMA_F16_W32
    if (blockIdx.y >= counts->size[Bucket - 1]) return;
    constexpr unsigned F = Bucket;
    const auto tile = tiles[blockIdx.y];
    const unsigned tid = threadIdx.x;
    const unsigned base = blockIdx.x * 256;
    const std::size_t wrow = std::size_t(tile.expert) * n + base + tid;
    const auto *w = weights + wrow * (k / 32) * 17;
    alignas(16) __shared__ _Float16 a[2][16 * F][72];
    constexpr bool deep = !Up && F <= 5;
    Chunk next = load_chunk(w);
    Chunk ahead{};
    if constexpr (deep)
        if (k > 64) ahead = load_chunk(w + 34);
    typename Ops::Acc acc[F][2] = {};
    for (unsigned p = 0; p < k; p += 64, w += 34) {
        const unsigned bank = (p / 64) & 1;
        // The previous barrier retired all reads of this bank two steps ago.
        for (unsigned r = tid / 8; r < F * 16; r += 32) {
            const unsigned c = tid % 8 * 8;
            *reinterpret_cast<uint4 *>(&a[bank][r][c]) = r < tile.rows
                ? *reinterpret_cast<const uint4 *>(x + std::size_t(tile.first + r) * k + p + c)
                : uint4{};
        }
        __syncthreads();
        const Chunk current = next;
        if constexpr (deep) {
            next = ahead;
            if (k - p > 128) ahead = load_chunk(w + 68);
        } else if (p + 64 < k) next = load_chunk(w + 34);
#pragma unroll
        for (unsigned block = 0; block < 2; ++block) {
            const Payload payload = current.codes[block];
            const unsigned e = current.exponent[block];
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const Frag own = h ? unpack<1>(payload, e) : unpack<0>(payload, e);
                Words peer = __builtin_bit_cast(Words, own);
#pragma unroll
                for (unsigned i = 0; i < 8; ++i)
                    peer[i] = __builtin_amdgcn_permlanex16(
                        0, peer[i], 0x76543210U, 0xfedcba98U, false, false);
                // Both lane halves must supply identical B for each WMMA.
                const Frag other = __builtin_bit_cast(Frag, peer);
                const Frag lo = (tid & 16) ? other : own;
                const Frag hi = (tid & 16) ? own : other;
#pragma unroll
                for (unsigned f = 0; f < F; ++f) {
                    const auto av = Ops::load(&a[bank][16 * f + (tid & 15)][32 * block + 16 * h]);
                    acc[f][0] = Ops::mma(av, lo, acc[f][0]);
                    acc[f][1] = Ops::mma(av, hi, acc[f][1]);
                }
            }
        }
    }
#pragma unroll
    for (unsigned f = 0; f < F; ++f) {
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const unsigned r = row(f, tid, i);
                if (store_row<Bucket, Up>(r, tile.rows))
                    Ops::template store<Up>(out, std::size_t(tile.first + r) * n + base +
                        column(tid & ~16U, j), acc[f][j][i], clamp);
            }
        }
    }
#else
    __builtin_trap();
#endif
}

// Sorted rows and validated expert prefix sums are supplied by the binding.
// Down reuses up's immutable lists. Empty device buckets exit before loading A.
template<bool Up, class Ops, unsigned F = 1>
inline hipError_t launch(Work work, const unsigned *starts, const std::uint8_t *weights,
                         const std::uint16_t *input, void *out, unsigned experts, unsigned slots,
                         unsigned k, unsigned n, float clamp, hipStream_t stream, bool gfx1151_wave32,
                         unsigned max_expert_rows = full_rows) {
    if constexpr (F == 1) {
        if (!gfx1151_wave32) return hipErrorNotSupported;
        if (!admitted(experts, slots) || !k || k % 64 || !n || n % 256 || !weights || !input || !out ||
            !work.counts || !work.tiles || work.entries < capacity(experts, slots) ||
            (Up && !starts) || reinterpret_cast<std::uintptr_t>(input) % 16)
            return hipErrorInvalidValue;
        for (unsigned f = 1; f <= buckets; ++f)
            if (limit(f, experts, slots) > 65535) return hipErrorInvalidConfiguration;
        if constexpr (Up) {
            group<<<1, 256, 0, stream>>>(work, starts, experts, slots);
            if (auto err = hipGetLastError(); err != hipSuccess) return err;
        }
    }
    const unsigned count = limit(F, experts, slots);
    if (count) {
        // F1 always has a nonzero grid and fences Up. Down buckets read
        // immutable lists and write disjoint rows. F7 stays ordered.
        if constexpr (!Up && F > 1 && F < buckets) {
            hipExtLaunchKernelGGL((gemm<F, Up, Ops>), dim3(n / 256, count, parts(F)), dim3(256),
                0, stream, nullptr, nullptr, hipExtAnyOrderLaunch, work.counts,
                work.tiles + offset(F, experts, slots), weights,
                reinterpret_cast<const _Float16 *>(input), out, k, n, clamp);
        } else {
            gemm<F, Up, Ops><<<dim3(n / 256, count, parts(F)), 256, 0, stream>>>(
                work.counts, work.tiles + offset(F, experts, slots), weights,
                reinterpret_cast<const _Float16 *>(input), out, k, n, clamp);
        }
        if (auto err = hipGetLastError(); err != hipSuccess) return err;
    }
    // Only use a caller-proven bound. F1 is ordered for both projections.
    if constexpr (F == 1)
        if (only_first_bucket(max_expert_rows)) return hipSuccess;
    if constexpr (F < buckets)
        return launch<Up, Ops, F + 1>(work, starts, weights, input, out, experts, slots,
                                      k, n, clamp, stream, gfx1151_wave32);
    return hipSuccess;
}
#endif
} // namespace strix::hip::core::regw
#undef STRIX_REGW_HD
