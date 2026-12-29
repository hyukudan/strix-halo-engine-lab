#pragma once

#include "strix/moe/var16_tile_plan.hpp"
#include <cstddef>
#include <cstdint>

#ifdef __HIPCC__
#include "strix/hip_arch_caps.hpp"
#include <hip/hip_runtime.h>
#define STRIX_REGW_HD __host__ __device__
#else
#define STRIX_REGW_HD
#endif

namespace strix::hip::core::regw {
using moe::var16::Tile;

// One partial tile per expert. The last bucket also holds all full tiles.
inline constexpr unsigned buckets = 7;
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

// Twice E2M1 for one K16 slice of a B17 block. The slow exponent range
// follows the scalar B17 contract, including zero and signed-zero handling.
STRIX_REGW_HD constexpr int twice(unsigned byte, unsigned half_index) {
    const unsigned code = byte >> (4 * half_index);
    const int mag = int((0x0c08060403020100ULL >> (8 * (code & 7))) & 255);
    return code & 8 ? -mag : mag;
}

STRIX_REGW_HD constexpr bool table_range(unsigned e) {
    return e >= 114 && e <= 140;
}

// Host emulation covers the byte indices and zero selector used below.
STRIX_REGW_HD inline unsigned perm_bytes(unsigned hi, unsigned lo, unsigned selectors) {
#if defined(__HIP_DEVICE_COMPILE__) && STRIX_HAS_WMMA_F16_W32
    return __builtin_amdgcn_perm(hi, lo, selectors);
#else
    const auto bytes = (std::uint64_t(hi) << 32) | lo;
    unsigned result = 0;
    for (unsigned shift = 0; shift < 32; shift += 8) {
        const unsigned index = (selectors >> shift) & 255;
        if (index < 8) result |= unsigned((bytes >> (8 * index)) & 255) << shift;
    }
    return result;
#endif
}

struct HalfPairs { unsigned first, second; };

// Within table_range all nonzero halves are normal with zero low byte.
// Add the exponent bias to each high byte except magnitude zero.
template<unsigned Half>
STRIX_REGW_HD inline HalfPairs decode_word(unsigned w, unsigned e) {
    const unsigned d = (e - 128U) * 4U;
    const unsigned lo = 0x42403c00U + d * 0x01010100U;
    const unsigned hi = 0x4a484644U + d * 0x01010101U;
    const unsigned mag = perm_bytes(hi, lo, (w >> (4 * Half)) & 0x07070707U);
    const unsigned m = mag | ((Half ? w : w << 4) & 0x80808080U);
    return {perm_bytes(0, m, 0x010c000cU), perm_bytes(0, m, 0x030c020cU)};
}

#ifdef __HIPCC__
struct Work {
    Counts *counts;
    Tile *tiles; // capacity(experts, slots) entries, private to this stream
    std::size_t entries;
};

static __global__ void group(Work work, const unsigned *starts, unsigned experts, unsigned slots) {
    const unsigned tid = threadIdx.x;
    if (tid < buckets) work.counts->size[tid] = 0;
    __syncthreads();
    for (unsigned e = tid; e < experts; e += 256) {
        const unsigned end = starts[e + 1];
        for (unsigned first = starts[e]; first < end;) {
            const Tile t = moe::var16::next(e, first, end);
            const unsigned f = t.fragments();
            const unsigned pos = atomicAdd(&work.counts->size[f - 1], 1U);
            work.tiles[offset(f, experts, slots) + pos] = t;
            first += t.rows;
        }
    }
}

using Frag = _Float16 __attribute__((ext_vector_type(16)));
using Payload = unsigned __attribute__((ext_vector_type(4)));
using Words = unsigned __attribute__((ext_vector_type(8)));

template<unsigned Half>
__device__ __forceinline__ Frag unpack(Payload payload, unsigned e) {
    if (table_range(e)) {
        Words bits;
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const auto pair = decode_word<Half>(payload[i], e);
            bits[2 * i] = pair.first;
            bits[2 * i + 1] = pair.second;
        }
        return __builtin_bit_cast(Frag, bits);
    }
    Frag b;
    const float scale = e ? 0.5f * __uint_as_float(e << 23) : 0.0f;
#pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
        const unsigned byte = (payload[i / 4] >> (8 * (i % 4))) & 255;
        const int v = twice(byte, Half);
        b[i] = static_cast<_Float16>(float(v) * scale);
    }
    return b;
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

// Allow register headroom for the prefetched K64 above the F=7 accumulators.
template<unsigned F, bool Up, class Ops>
__global__ __launch_bounds__(256, 6) void gemm(
    const Counts *counts, const Tile *tiles, const std::uint8_t *weights,
    const _Float16 *x, void *out, unsigned k, unsigned n, float clamp) {
#if STRIX_HAS_WMMA_F16_W32
    if (blockIdx.y >= counts->size[F - 1]) return;
    const Tile tile = tiles[blockIdx.y];
    const unsigned tid = threadIdx.x;
    const unsigned base = blockIdx.x * 256;
    const std::size_t wrow = std::size_t(tile.expert) * n + base + tid;
    const auto *w = weights + wrow * (k / 32) * 17;
    alignas(16) __shared__ _Float16 a[2][16 * F][72];
    Chunk next = load_chunk(w);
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
        if (p + 64 < k) next = load_chunk(w + 34);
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
                if (r < tile.rows)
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
                         unsigned k, unsigned n, float clamp, hipStream_t stream, bool gfx1151_wave32) {
    if constexpr (F == 1) {
        if (!gfx1151_wave32) return hipErrorNotSupported;
        if (!experts || !slots || !k || k % 64 || !n || n % 256 || !weights || !input || !out ||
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
        gemm<F, Up, Ops><<<dim3(n / 256, count), 256, 0, stream>>>(
            work.counts, work.tiles + offset(F, experts, slots), weights,
            reinterpret_cast<const _Float16 *>(input), out, k, n, clamp);
        if (auto err = hipGetLastError(); err != hipSuccess) return err;
    }
    if constexpr (F < buckets)
        return launch<Up, Ops, F + 1>(work, starts, weights, input, out, experts, slots,
                                      k, n, clamp, stream, gfx1151_wave32);
    return hipSuccess;
}
#endif
} // namespace strix::hip::core::regw
#undef STRIX_REGW_HD
