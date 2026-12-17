#pragma once
#include <type_traits>

#include "core/lds_barrier.hpp"
#include "moe_core/decode_schedule.hpp"
#include "moe_core/exl3_trellis.hpp"
#include "strix/moe/declared_exp.hpp"
#include <hip/hip_runtime.h>
#include <type_traits>

namespace strix::moe_core::split_trellis {

// Single-row split-K schedule and ordered finishes for quantized expert shards.
// The adapter owns the layer layout and launch geometry.
__device__ __forceinline__ const std::uint32_t* words_at(const std::uint32_t* base, std::uint64_t byte_offset, std::uint64_t back_bytes) {
    // back_bytes: a rank's down matrix holds k tiles [k0, ...); the reader addresses k tiles from 0.
    return reinterpret_cast<const std::uint32_t*>(reinterpret_cast<std::uintptr_t>(base) + byte_offset - back_bytes);
}

// Bits of a layer whose (expert, matrix) pairs carry their own K in {1, 2}: the layer's `desc` table holds one word per
// (local expert * 3 + matrix) with the byte offset from the matrix region's base in the low 56 bits and K in the top 8
// bits (ds41_k2_experts.hpp make_desc). A CTA works on one (expert, matrix), so the branch is uniform per CTA and the
// waves never mix K. Bits 1..8 keep the uniform layout: expert e at e * L.tile_bytes (the incumbent instantiations).
inline constexpr int kMixedBits = 0;
inline constexpr unsigned kDescBitsShift = 56U;

// Calls f(std::integral_constant<int, K>, words) with the K and the tile words of local expert e's matrix m (0 gate,
// 1 up, 2 down) in `region`; back_per_bit: the bytes a K1 matrix of a TP rank is moved back by (down: its first k tile).
template <class Layer, int Bits, class F>
__device__ __forceinline__ void with_matrix(const Layer& L, const std::uint32_t* region, unsigned e, unsigned m,
                                            std::uint64_t back_per_bit, F&& f) {
    if constexpr (Bits == kMixedBits) {
        const std::uint64_t d = L.desc[static_cast<std::size_t>(e) * 3U + m];
        const std::uint64_t offset = d & ((std::uint64_t{1} << kDescBitsShift) - 1U);
        if ((d >> kDescBitsShift) == 1U) f(std::integral_constant<int, 1>{}, words_at(region, offset, back_per_bit));
        else f(std::integral_constant<int, 2>{}, words_at(region, offset, 2U * back_per_bit));
    } else {
        f(std::integral_constant<int, Bits>{}, words_at(region, static_cast<std::uint64_t>(e) * L.tile_bytes,
                                                        static_cast<std::uint64_t>(Bits) * back_per_bit));
    }
}

// Precondition of every kernel below: `ids` holds only this shard's experts, expert_first <= id < expert_first +
// local experts (the adapter filters the routes before launch). The local index is unsigned: an unfiltered global id
// below expert_first would wrap and address the shard's tables out of range.
// grid (local / 16 / Waves, gate_splits, entries * 2), block 32 * Waves.
template <class Layer, int Bits, int Waves, int Depth, unsigned StageHalves>
__global__ __launch_bounds__(32 * Waves) void gate_up_kernel(Layer L, const float* x, const std::int32_t* ids,
                                                                 std::uint32_t top_k, float* gu_part) {
    __shared__ _Float16 xs[StageHalves];
    const unsigned wave = threadIdx.x >> 5U, lane = threadIdx.x & 31U;
    const unsigned entry = blockIdx.z >> 1U, m = blockIdx.z & 1U, split = blockIdx.y;
    const unsigned splits = L.plan.gate_splits, split_ch = L.hidden / splits;
    const unsigned e = static_cast<unsigned>(ids[entry]) - L.expert_first;
    const std::uint16_t* suh = (m == 0 ? L.gate_suh : L.up_suh) + static_cast<std::size_t>(e) * L.hidden;
    const float* row = x + static_cast<std::size_t>(entry / top_k) * L.hidden;
    const unsigned c0 = split * split_ch, b0 = c0 / 128U, b1 = (c0 + split_ch + 127U) / 128U;
    for (unsigned b = b0 + wave; b < b1; b += Waves) transform_block_at(row, suh, xs, b * 128U, (b - b0) * 128U, lane);
    __syncthreads();
    const unsigned col = blockIdx.x * Waves + wave;
    float* part = gu_part + ((static_cast<std::size_t>(entry) * 2U + m) * splits + split) * L.local;
    with_matrix<Layer, Bits>(L, m == 0 ? L.gate : L.up, e, m, 0, [&](auto k, const std::uint32_t* w) {
        expert_split_rows<decltype(k)::value, 1, Depth>(w, L.local, L.hidden / 16U, splits, col, split, split_ch, xs + (c0 - b0 * 128U), 1,
                                                        lane, part, 0);
    });
}

// grid (local / 128, entries), block 32.
template <class Layer>
__global__ __launch_bounds__(32) void finish_gate_up_kernel(Layer L, const std::int32_t* ids, float limit, const float* gu_part,
                                                       _Float16* h) {
    const unsigned lane = threadIdx.x, block = blockIdx.x, entry = blockIdx.y;
    const unsigned splits = L.plan.gate_splits;
    const unsigned e = static_cast<unsigned>(ids[entry]) - L.expert_first;
    const float* pg = gu_part + (static_cast<std::size_t>(entry) * 2U) * splits * L.local + block * 128U + lane;
    const float* pu = pg + static_cast<std::size_t>(splits) * L.local;
    float g[4], u[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) g[j] = u[j] = 0.0F;
    for (unsigned s = 0; s < splits; ++s)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            g[j] += pg[static_cast<std::size_t>(s) * L.local + 32U * static_cast<unsigned>(j)];
            u[j] += pu[static_cast<std::size_t>(s) * L.local + 32U * static_cast<unsigned>(j)];
        }
    hadamard128(g, lane);
    hadamard128(u, lane);
    const std::size_t eo = static_cast<std::size_t>(e) * L.local;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned i = block * 128U + lane + 32U * static_cast<unsigned>(j);
        const float act = ::strix::moe::declared_math::swiglu_clamped(g[j] * half_bits(L.gate_svh[eo + i]), u[j] * half_bits(L.up_svh[eo + i]), limit);
        const float scaled = materialize(act * half_bits(L.down_suh[eo + i]));
        v[j] = static_cast<float>(static_cast<_Float16>(scaled));
    }
    hadamard128(v, lane);
    _Float16* out = h + static_cast<std::size_t>(entry) * L.local;
#pragma unroll
    for (int j = 0; j < 4; ++j) out[block * 128U + lane + 32U * static_cast<unsigned>(j)] = static_cast<_Float16>(v[j]);
}

// grid (H / 16 / Waves, down_end - down_first, entries), block 32 * Waves.
template <class Layer, int Bits, int Waves, int Depth, unsigned StageHalves>
__global__ __launch_bounds__(32 * Waves) void down_kernel(Layer L, const std::int32_t* ids, const _Float16* h,
                                                          float* down_part, bool wide_stage) {
    alignas(16) __shared__ _Float16 xs[StageHalves];
    const unsigned wave = threadIdx.x >> 5U, lane = threadIdx.x & 31U;
    const unsigned entry = blockIdx.z, split = L.plan.down_first + blockIdx.y;
    const unsigned splits = L.plan.down_splits, inter = L.inter;
    const unsigned split_ch = inter / splits, local0 = split * split_ch - L.plan.down_k_tile0 * 16U;
    const unsigned e = static_cast<unsigned>(ids[entry]) - L.expert_first;
    const _Float16* src = h + static_cast<std::size_t>(entry) * L.local + local0;
    if (!stage_decode_down_wide<32U * Waves>(xs, src, split_ch, wide_stage))
        for (unsigned i = threadIdx.x; i < split_ch; i += 32U * Waves) xs[i] = src[i];
    __syncthreads();
    const unsigned col = blockIdx.x * Waves + wave;
    const std::uint64_t back_per_bit = static_cast<std::uint64_t>(L.plan.down_k_tile0) * (L.hidden / 16U) * 32U;
    float* part = down_part + (static_cast<std::size_t>(entry) * splits + split) * L.hidden;
    with_matrix<Layer, Bits>(L, L.down, e, 2U, back_per_bit, [&](auto k, const std::uint32_t* w) {
        expert_split_rows<decltype(k)::value, 1, Depth>(w, L.hidden, inter / 16U, splits, col, split, split_ch, xs, 1, lane, part, 0);
    });
}

// grid (H / 128, rows), block 32.
template <class Layer>
__global__ __launch_bounds__(32) void finish_down_kernel(Layer L, const std::int32_t* ids, const float* weights,
                                                            std::uint32_t top_k, const float* down_part, float* y) {
    const unsigned lane = threadIdx.x, block = blockIdx.x, row = blockIdx.y;
    const unsigned splits = L.plan.down_splits;
    float out[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    for (unsigned slot = 0; slot < top_k; ++slot) {
        const unsigned entry = row * top_k + slot;
        const unsigned e = static_cast<unsigned>(ids[entry]) - L.expert_first;
        const float* p = down_part + static_cast<std::size_t>(entry) * splits * L.hidden + block * 128U + lane;
        float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        for (unsigned s = 0; s < splits; ++s)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] += p[static_cast<std::size_t>(s) * L.hidden + 32U * static_cast<unsigned>(j)];
        hadamard128(acc, lane);
        const float wgt = weights[entry];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned i = block * 128U + lane + 32U * static_cast<unsigned>(j);
            const float ye = materialize(acc[j] * half_bits(L.down_svh[static_cast<std::size_t>(e) * L.hidden + i]));
            out[j] = out[j] + wgt * ye;
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) y[static_cast<std::size_t>(row) * L.hidden + block * 128U + lane + 32U * static_cast<unsigned>(j)] = out[j];
}

// ---------------------------------------------------------------- routed row chunks (engine bindings)
// The same per-row arithmetic as the entry kernels above, with the entries of one expert grouped in chunks of up to
// MaxR rows that share one weight stream (expert_split_rows row buckets: every row keeps its own chains, so a row's
// bits do not depend on which rows share its chunk). The engine's raw output is unweighted per entry: the engine's
// own combine applies the router weights.
//
// Chunk list (built on the stream by build_route_chunks_kernel, or by count_routes_kernel, plan_chunks_kernel and
// scatter_routes_kernel when the experts exceed its LDS table):
//   order[i]                 entry (row * top_k + slot) at position i; the positions of one expert are contiguous
//   chunk_expert / first / n chunk c covers positions [first, first + n) of local expert chunk_expert, n <= MaxR
//   counts[0]                the number of chunks (CTAs past it return)
// Scratch is indexed by position: gu_part [pos][2][gate_splits][local], h [pos][local], down_part [pos][down_splits][H].
struct RouteChunks {
    std::uint32_t* counts = nullptr;   // [experts] entries per local expert, then [1] chunk count at counts[experts]
    std::uint32_t* offsets = nullptr;  // [experts] first position of each local expert
    std::uint32_t* cursor = nullptr;   // [experts]
    std::uint32_t* order = nullptr;    // [entries]
    std::uint32_t* chunk_expert = nullptr, * chunk_first = nullptr, * chunk_n = nullptr;  // [max_chunks]
};
// Chunks of `entries` routes over `experts` local experts, at most MaxR rows each: a bound for the launch grids.
__host__ __device__ constexpr unsigned max_route_chunks(unsigned entries, unsigned experts, unsigned max_r) {
    return (entries + max_r - 1U) / max_r + (entries < experts ? entries : experts);
}

// grid ceil(entries / 256), block 256. counts must be zero (the caller clears [experts + 1]).
template <class Layer>
__global__ __launch_bounds__(256) void count_routes_kernel(Layer L, const std::uint32_t* ids, unsigned entries, RouteChunks rc) {
    const unsigned i = blockIdx.x * 256U + threadIdx.x;
    if (i < entries) atomicAdd(rc.counts + (ids[i] - L.expert_first), 1U);
}
// grid 1, block 32: lane 0 walks the experts in ascending id (prefix and chunk list).
template <class Layer, int MaxR>
__global__ __launch_bounds__(32) void plan_chunks_kernel(Layer L, RouteChunks rc) {
    if (threadIdx.x != 0U) return;
    unsigned at = 0, chunks = 0;
    for (unsigned e = 0; e < L.expert_count; ++e) {
        const unsigned n = rc.counts[e];
        rc.offsets[e] = at;
        rc.cursor[e] = 0U;
        for (unsigned f = 0; f < n; f += static_cast<unsigned>(MaxR)) {
            rc.chunk_expert[chunks] = e;
            rc.chunk_first[chunks] = at + f;
            rc.chunk_n[chunks] = n - f < static_cast<unsigned>(MaxR) ? n - f : static_cast<unsigned>(MaxR);
            ++chunks;
        }
        at += n;
    }
    rc.counts[L.expert_count] = chunks;
}
// One-launch form of count_routes_kernel + plan_chunks_kernel + scatter_routes_kernel (no counts clear, no single-lane
// walk): grid 1, block Threads; L.expert_count <= MaxExperts (the caller checks). The counts live in LDS; each thread
// owns a contiguous range of experts in ascending id, so a block prefix scan of (entries, chunks) per range gives every
// expert the offset and chunk list the serial walk gives: the same counts[expert_count], chunk_expert / first / n
// (same chunk indices) and per-expert position ranges. The order of the entries inside one expert's range comes from
// LDS atomics, as the global atomics of scatter_routes_kernel left it unspecified: every row keeps its own chains and
// the raw output is written per entry, so no output bit depends on it. The WMMA plan writes offsets for stable scatter.
template <class Layer, int MaxR, unsigned MaxExperts, unsigned Threads>
__global__ __launch_bounds__(Threads) void build_route_chunks_kernel(Layer L, const std::uint32_t* __restrict__ ids, unsigned entries,
                                                                     RouteChunks rc) {
    static_assert((Threads & (Threads - 1U)) == 0U && Threads >= 32U, "power-of-two block of whole waves");
    __shared__ std::uint32_t at[MaxExperts];  // count, then the expert's next free position
    __shared__ std::uint32_t scan_n[Threads], scan_c[Threads];
    const unsigned t = threadIdx.x, experts = L.expert_count, first_id = L.expert_first;
    for (unsigned e = t; e < experts; e += Threads) at[e] = 0U;
    __syncthreads();
    for (unsigned i = t; i < entries; i += Threads) atomicAdd(at + (ids[i] - first_id), 1U);
    __syncthreads();
    const unsigned per = (experts + Threads - 1U) / Threads;
    const unsigned e0 = t * per < experts ? t * per : experts, e1 = e0 + per < experts ? e0 + per : experts;
    unsigned n_sum = 0U, c_sum = 0U;
    for (unsigned e = e0; e < e1; ++e) {
        const unsigned n = at[e];
        n_sum += n;
        c_sum += (n + static_cast<unsigned>(MaxR) - 1U) / static_cast<unsigned>(MaxR);
    }
    scan_n[t] = n_sum;
    scan_c[t] = c_sum;
    __syncthreads();
    for (unsigned d = 1U; d < Threads; d <<= 1U) {  // inclusive Hillis-Steele scan (integers: exact in any order)
        const unsigned an = t >= d ? scan_n[t - d] : 0U, ac = t >= d ? scan_c[t - d] : 0U;
        __syncthreads();
        scan_n[t] += an;
        scan_c[t] += ac;
        __syncthreads();
    }
    unsigned pos = scan_n[t] - n_sum, chunk = scan_c[t] - c_sum;
    for (unsigned e = e0; e < e1; ++e) {
        const unsigned n = at[e];
        if constexpr (MaxR == 16) rc.offsets[e] = pos;
        else at[e] = pos;
        for (unsigned f = 0; f < n; f += static_cast<unsigned>(MaxR)) {
            rc.chunk_expert[chunk] = e;
            rc.chunk_first[chunk] = pos + f;
            rc.chunk_n[chunk] = n - f < static_cast<unsigned>(MaxR) ? n - f : static_cast<unsigned>(MaxR);
            ++chunk;
        }
        pos += n;
    }
    if (t == Threads - 1U) rc.counts[experts] = scan_c[t];
    if constexpr (MaxR == 16) return;  // stable scatter follows
    __syncthreads();
    for (unsigned i = t; i < entries; i += Threads) rc.order[atomicAdd(at + (ids[i] - first_id), 1U)] = i;
}

// grid ceil(entries / 256), block 256.
template <class Layer>
__global__ __launch_bounds__(256) void scatter_routes_kernel(Layer L, const std::uint32_t* ids, unsigned entries, RouteChunks rc) {
    const unsigned i = blockIdx.x * 256U + threadIdx.x;
    if (i >= entries) return;
    const unsigned e = ids[i] - L.expert_first;
    rc.order[rc.offsets[e] + atomicAdd(rc.cursor + e, 1U)] = i;
}

// One wave per expert. Keep the scalar tail on the same tokens across reruns:
// atomic scatter can otherwise change which entries use WMMA.
template <class Layer>
__global__ __launch_bounds__(32) void stable_scatter_kernel(Layer L, const std::uint32_t* ids, unsigned entries, RouteChunks rc) {
    const unsigned lane = threadIdx.x, e = blockIdx.x;
    unsigned pos = rc.offsets[e];
    for (unsigned base = 0; base < entries; base += 32U) {
        const unsigned i = base + lane;
        const bool match = i < entries && ids[i] == L.expert_first + e;
        const unsigned mask = static_cast<unsigned>(__ballot(match));
        if (match) rc.order[pos + static_cast<unsigned>(__popc(mask & ((1U << lane) - 1U)))] = i;
        pos += static_cast<unsigned>(__popc(mask));
    }
}

// A full prefill chunk is one FP16 wave tile. Keep the existing split boundaries,
// FP32 partial layout and finishes. Short chunks retain the scalar reduction tree.
template <int Bits, int MaxR, int Depth>
__device__ __forceinline__ void routed_split(const std::uint32_t* w, unsigned output, unsigned kt, unsigned splits,
                                             unsigned col, unsigned split, unsigned channels, const _Float16* xs,
                                             unsigned n, unsigned lane, float* part, std::size_t stride) {
    if constexpr (MaxR == 16) {
        if (n == 16U) {
            using Reader = core::trellis::Fragment<Bits>;
            using Half16 = _Float16 __attribute__((ext_vector_type(16)));
            using Float8 = float __attribute__((ext_vector_type(8)));
            const unsigned c = lane & 15U;
            const Reader reader(static_cast<int>(c));
            const unsigned tiles = channels / 16U;
            const std::size_t pitch = (output / 16U) * (8U * Bits);
            const auto* base = w + split * tiles * pitch + col * (8U * Bits);
            Float8 sum{};
            std::uint32_t raw[Reader::kLoads];
            reader.issue(base, raw);
            for (unsigned k = 0; k < tiles; ++k) {
                std::uint32_t norm[Reader::kNormalized], frag[8];
                reader.normalize(raw, norm);
                if (k + 1U < tiles) reader.issue(base + (k + 1U) * pitch, raw);
                Reader::decode16(norm, frag);
                Half16 a;
#pragma unroll
                for (unsigned j = 0; j < 16U; ++j) a[j] = xs[c * channels + k * 16U + j];
                sum = STRIX_HIP_WMMA_F16(a, __builtin_bit_cast(Half16, frag), sum);
            }
#pragma unroll
            for (unsigned j = 0; j < 8U; ++j)
                part[(2U * j + lane / 16U) * stride + col * 16U + c] = sum[j];
            return;
        }
        for (unsigned r = 0; r < n; r += 4U)
            expert_split_partials<Bits, 4, 4>(w, output, kt, splits, col, split, channels, xs + r * channels,
                                              n - r < 4U ? n - r : 4U, lane, part + r * stride, stride);
    } else {
        expert_split_rows<Bits, MaxR, Depth>(w, output, kt, splits, col, split, channels, xs, n, lane, part, stride);
    }
}

// ---------------------------------------------------------------- decode / verify chunks (MaxR <= 8): primed weight ring
// The CTA of a (chunk, matrix, split group) issues the first Depth k tiles of its weight ring before it stages the LDS
// inputs and waits on an LDS-only barrier (core::lds_barrier), so the weight stream is in flight during the staging
// instead of starting after a vmcnt(0) drain. The chunk words are read together with the chunk count, a wave's first
// route entry is read before the ring is issued (its wait does not cover the ring) and the transform issues its loads
// together (transform_values_batched). Each split's partial is the one-split chain
// (LdsRingU::run_each: acc = 0 + reduce4(chain), stored at the split's slot), so the bits do not depend on Group (the
// gate splits one wave streams back to back) or on the ring timing.

// The words of chunk c, read in the same scalar round trip as the chunk count: c < the launch's chunk bound, the size
// of the chunk arrays, so the reads are in range even past the count (their values are then unused). The empty asm
// keeps the compiler from sinking them behind the count branch. False: c is past the count.
struct ChunkWords {
    unsigned e, first, n;
};
__device__ __forceinline__ bool chunk_words(const RouteChunks& rc, unsigned expert_count, unsigned c, ChunkWords& w) {
    const unsigned count = rc.counts[expert_count];
    w.e = rc.chunk_expert[c];
    w.first = rc.chunk_first[c];
    w.n = rc.chunk_n[c];
    asm volatile("" ::"s"(w.e), "s"(w.first), "s"(w.n));
    return c < count;
}

// Row bucket of a chunk of n rows (expert_split_rows: 1, 2, 4, MaxR).
template <int MaxR, class F>
__device__ __forceinline__ void with_row_bucket(unsigned n, F&& f) {
    if constexpr (MaxR == 1) {
        f(std::integral_constant<int, 1>{});
    } else {
        if (n == 1U) f(std::integral_constant<int, 1>{});
        else if (n == 2U || MaxR == 2) f(std::integral_constant<int, 2>{});
        else if constexpr (MaxR >= 4) {
            if (n <= 4U || MaxR == 4) f(std::integral_constant<int, 4>{});
            else f(std::integral_constant<int, MaxR>{});
        }
    }
}

// Runs the primed ring over its splits for the chunk's n rows; split s of row r lands at
// part + s * split_pitch + r * row_pitch + col * 16 + lane / 4 (+ 8), as expert_split_partials stores it.
template <int MaxR, class Ring>
__device__ __forceinline__ void run_chunk_splits(Ring& ring, const _Float16* xs, unsigned xs_stride, unsigned kofs, unsigned n,
                                                 unsigned lane, unsigned col, float* part, std::size_t split_pitch,
                                                 std::size_t row_pitch) {
    with_row_bucket<MaxR>(n, [&](auto rb) {
        constexpr int R = decltype(rb)::value;
        ring.template run_each<R>(xs, xs_stride, kofs, n, lane, [&](unsigned s, float (&sums)[R][2]) {
            float* ps = part + static_cast<std::size_t>(s) * split_pitch + col * 16U + lane / 4U;
#pragma unroll
            for (int r = 0; r < R; ++r)
                if (static_cast<unsigned>(r) < n) {
                    const float a0 = 0.0F + reduce4(sums[r][0]);
                    const float a1 = 0.0F + reduce4(sums[r][1]);
                    if ((lane & 3U) == 0U) {
                        float* pr = ps + static_cast<std::size_t>(r) * row_pitch;
                        pr[0] = a0;
                        pr[8] = a1;
                    }
                }
        });
    });
}

// LDS halves per row of the gate/up chunk kernel at a split group: >= Group gate splits and >= the routed form's row.
__host__ __device__ constexpr unsigned gate_group_row_halves(unsigned group, unsigned row_halves, unsigned gate_split_ch) {
    return group * gate_split_ch > row_halves ? group * gate_split_ch : row_halves;
}

template <class Layer, int Bits, int MaxR, int Waves, int Depth, unsigned Group>
__device__ __forceinline__ void gate_up_chunk_primed(const Layer& L, const float* x, std::uint32_t top_k, const RouteChunks& rc,
                                                     float* gu_part, _Float16* xs) {
    static_assert(MaxR <= 8 && Group >= 1U);
    const unsigned c = blockIdx.z >> 1U, m = blockIdx.z & 1U;
    ChunkWords cw;
    if (!chunk_words(rc, L.expert_count, c, cw)) return;
    const unsigned e = cw.e, first = cw.first, n = cw.n;
    const unsigned wave = core::trellis::uni(threadIdx.x >> 5U), lane = threadIdx.x & 31U;
    const unsigned splits = L.plan.gate_splits, split_ch = L.hidden / splits;
    const unsigned s0 = blockIdx.y * Group, width = Group * split_ch;
    const std::uint16_t* suh = (m == 0 ? L.gate_suh : L.up_suh) + static_cast<std::size_t>(e) * L.hidden;
    const unsigned c0 = s0 * split_ch, b0 = c0 / 128U, b1 = (c0 + width + 127U) / 128U, nb = b1 - b0;
    const unsigned col = blockIdx.x * Waves + wave;
    float* part = gu_part + (static_cast<std::size_t>(first) * 2U + m) * splits * L.local;
    with_matrix<Layer, Bits>(L, m == 0 ? L.gate : L.up, e, m, 0, [&](auto k, const std::uint32_t* w) {
        // The entry of the wave's first block is read before the ring is issued: its wait does not cover the ring.
        const unsigned entry0 = wave < n * nb ? rc.order[first + wave / nb] : 0U;
        LdsRingU<decltype(k)::value, Depth, true> ring(w, L.local, col, L.hidden / 16U, splits, s0, s0 + Group, lane);
        // Each wave transforms whole 128-blocks of one row (RN16 on the store) and keeps the group's channels.
        for (unsigned t = wave; t < n * nb; t += Waves) {
            const unsigned r = t / nb, b = b0 + t % nb;
            const unsigned entry = t == wave ? entry0 : rc.order[first + r];
            const float* row = x + static_cast<std::size_t>(entry / top_k) * L.hidden;
            float v[4];
            transform_values_batched(row, suh, b * 128U, lane, v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned ch = b * 128U + lane + 32U * static_cast<unsigned>(j);
                if (ch >= c0 && ch < c0 + width) xs[r * width + (ch - c0)] = static_cast<_Float16>(v[j]);
            }
        }
        core::lds_barrier();
        run_chunk_splits<MaxR>(ring, xs, width, c0 / 16U, n, lane, col, part, L.local,
                               static_cast<std::size_t>(2U) * splits * L.local);
    });
}

// grid (local / 16 / Waves, gate_splits / Group, chunk bound * 2), block 32 * Waves. LDS: MaxR compact rows of
// RowHalves (>= Group * split_ch) halves. MaxR 16 (the WMMA prefill tile) keeps one split per CTA (Group 1).
template <class Layer, int Bits, int MaxR, int Waves, int Depth, unsigned RowHalves, unsigned Group = 1U>
__global__ __launch_bounds__(32 * Waves) void gate_up_rows_kernel(Layer L, const float* x, std::uint32_t top_k, RouteChunks rc,
                                                                  float* gu_part) {
    __shared__ _Float16 xs[MaxR * RowHalves];
    if constexpr (MaxR <= 8) {
        gate_up_chunk_primed<Layer, Bits, MaxR, Waves, Depth, Group>(L, x, top_k, rc, gu_part, xs);
    } else {
    static_assert(Group == 1U);
    const unsigned c = blockIdx.z >> 1U, m = blockIdx.z & 1U, split = blockIdx.y;
    if (c >= rc.counts[L.expert_count]) return;
    const unsigned wave = threadIdx.x >> 5U, lane = threadIdx.x & 31U;
    const unsigned e = rc.chunk_expert[c], first = rc.chunk_first[c], n = rc.chunk_n[c];
    const unsigned splits = L.plan.gate_splits, split_ch = L.hidden / splits;
    const std::uint16_t* suh = (m == 0 ? L.gate_suh : L.up_suh) + static_cast<std::size_t>(e) * L.hidden;
    const unsigned c0 = split * split_ch, b0 = c0 / 128U, b1 = (c0 + split_ch + 127U) / 128U, nb = b1 - b0;
    // Each wave transforms whole 128-blocks of one row (the input transform's bits: RN16 on the store) and keeps the
    // split's channels of the block in the row's compact LDS row.
    for (unsigned t = wave; t < n * nb; t += Waves) {
        const unsigned r = t / nb, b = b0 + t % nb;
        const float* row = x + static_cast<std::size_t>(rc.order[first + r] / top_k) * L.hidden;
        float v[4];
        transform_values(row, suh, b * 128U, lane, v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned ch = b * 128U + lane + 32U * static_cast<unsigned>(j);
            if (ch >= c0 && ch < c0 + split_ch) xs[r * split_ch + (ch - c0)] = static_cast<_Float16>(v[j]);
        }
    }
    __syncthreads();
    const unsigned col = blockIdx.x * Waves + wave;
    float* part = gu_part + ((static_cast<std::size_t>(first) * 2U + m) * splits + split) * L.local;
    with_matrix<Layer, Bits>(L, m == 0 ? L.gate : L.up, e, m, 0, [&](auto k, const std::uint32_t* w) {
        routed_split<decltype(k)::value, MaxR, Depth>(w, L.local, L.hidden / 16U, splits, col, split, split_ch, xs, n, lane, part,
                                                           static_cast<std::size_t>(2U) * splits * L.local);
    });
    }
}

// grid (local / 128, max_chunks * MaxR), block 32: position first + r of chunk c.
template <class Layer, int MaxR>
__global__ __launch_bounds__(32) void finish_gate_up_rows_kernel(Layer L, RouteChunks rc, float limit, const float* gu_part, _Float16* h) {
    const unsigned c = blockIdx.y / static_cast<unsigned>(MaxR), r = blockIdx.y % static_cast<unsigned>(MaxR);
    if (c >= rc.counts[L.expert_count] || r >= rc.chunk_n[c]) return;
    const unsigned lane = threadIdx.x, block = blockIdx.x, pos = rc.chunk_first[c] + r;
    const unsigned splits = L.plan.gate_splits, e = rc.chunk_expert[c];
    const float* pg = gu_part + (static_cast<std::size_t>(pos) * 2U) * splits * L.local + block * 128U + lane;
    const float* pu = pg + static_cast<std::size_t>(splits) * L.local;
    float g[4], u[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) g[j] = u[j] = 0.0F;
    for (unsigned s = 0; s < splits; ++s)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            g[j] += pg[static_cast<std::size_t>(s) * L.local + 32U * static_cast<unsigned>(j)];
            u[j] += pu[static_cast<std::size_t>(s) * L.local + 32U * static_cast<unsigned>(j)];
        }
    hadamard128(g, lane);
    hadamard128(u, lane);
    const std::size_t eo = static_cast<std::size_t>(e) * L.local;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned i = block * 128U + lane + 32U * static_cast<unsigned>(j);
        const float act = ::strix::moe::declared_math::swiglu_clamped(g[j] * half_bits(L.gate_svh[eo + i]), u[j] * half_bits(L.up_svh[eo + i]), limit);
        const float scaled = materialize(act * half_bits(L.down_suh[eo + i]));
        v[j] = static_cast<float>(static_cast<_Float16>(scaled));
    }
    hadamard128(v, lane);
    _Float16* out = h + static_cast<std::size_t>(pos) * L.local;
#pragma unroll
    for (int j = 0; j < 4; ++j) out[block * 128U + lane + 32U * static_cast<unsigned>(j)] = static_cast<_Float16>(v[j]);
}

// Copies the n rows of a down split (split_ch halves each, at h + (first + r) * local + local0) to LDS rows of split_ch
// halves: 16-byte quads when the split width and row starts allow it, else halves; the same bytes at the same offsets.
template <int Waves>
__device__ __forceinline__ void stage_down_rows(_Float16* xs, const _Float16* h, std::size_t local, unsigned first, unsigned local0,
                                                unsigned n, unsigned split_ch) {
    using Quad = std::uint32_t __attribute__((ext_vector_type(4), may_alias));
    constexpr unsigned kThreads = 32U * static_cast<unsigned>(Waves);
    const _Float16* src = h + static_cast<std::size_t>(first) * local + local0;
    if (split_ch % 8U == 0U && local % 8U == 0U && reinterpret_cast<std::uintptr_t>(src) % alignof(Quad) == 0U) {
        const unsigned quads = split_ch / 8U;
        auto* to = reinterpret_cast<Quad*>(xs);
        for (unsigned q = threadIdx.x; q < n * quads; q += kThreads) {
            const unsigned r = q / quads, i = q % quads;
            to[q] = reinterpret_cast<const Quad*>(src + r * local)[i];
        }
    } else {
        for (unsigned i = threadIdx.x; i < n * split_ch; i += kThreads) xs[i] = src[(i / split_ch) * local + i % split_ch];
    }
}

template <class Layer, int Bits, int MaxR, int Waves, int Depth>
__device__ __forceinline__ void down_chunk_primed(const Layer& L, const RouteChunks& rc, const _Float16* h, float* down_part,
                                                  _Float16* xs) {
    static_assert(MaxR <= 8);
    const unsigned c = blockIdx.z;
    ChunkWords cw;
    if (!chunk_words(rc, L.expert_count, c, cw)) return;
    const unsigned e = cw.e, first = cw.first, n = cw.n;
    const unsigned wave = core::trellis::uni(threadIdx.x >> 5U), lane = threadIdx.x & 31U;
    const unsigned split = L.plan.down_first + blockIdx.y, splits = L.plan.down_splits, inter = L.inter;
    const unsigned split_ch = inter / splits, local0 = split * split_ch - L.plan.down_k_tile0 * 16U;
    const unsigned col = blockIdx.x * Waves + wave;
    const std::uint64_t back_per_bit = static_cast<std::uint64_t>(L.plan.down_k_tile0) * (L.hidden / 16U) * 32U;
    float* part = down_part + static_cast<std::size_t>(first) * splits * L.hidden;
    with_matrix<Layer, Bits>(L, L.down, e, 2U, back_per_bit, [&](auto k, const std::uint32_t* w) {
        LdsRingU<decltype(k)::value, Depth, true> ring(w, L.hidden, col, inter / 16U, splits, split, split + 1U, lane);
        stage_down_rows<Waves>(xs, h, L.local, first, local0, n, split_ch);
        core::lds_barrier();
        run_chunk_splits<MaxR>(ring, xs, split_ch, split * split_ch / 16U, n, lane, col, part, L.hidden,
                               static_cast<std::size_t>(splits) * L.hidden);
    });
}

// grid (H / 16 / Waves, down_end - down_first, chunk bound), block 32 * Waves.
template <class Layer, int Bits, int MaxR, int Waves, int Depth, unsigned RowHalves>
__global__ __launch_bounds__(32 * Waves) void down_rows_kernel(Layer L, RouteChunks rc, const _Float16* h, float* down_part) {
    alignas(16) __shared__ _Float16 xs[MaxR * RowHalves];
    if constexpr (MaxR <= 8) {
        down_chunk_primed<Layer, Bits, MaxR, Waves, Depth>(L, rc, h, down_part, xs);
    } else {
    const unsigned c = blockIdx.z;
    if (c >= rc.counts[L.expert_count]) return;
    const unsigned wave = threadIdx.x >> 5U, lane = threadIdx.x & 31U;
    const unsigned e = rc.chunk_expert[c], first = rc.chunk_first[c], n = rc.chunk_n[c];
    const unsigned split = L.plan.down_first + blockIdx.y, splits = L.plan.down_splits, inter = L.inter;
    const unsigned split_ch = inter / splits, local0 = split * split_ch - L.plan.down_k_tile0 * 16U;
    for (unsigned i = threadIdx.x; i < n * split_ch; i += 32U * Waves) {
        const unsigned r = i / split_ch, k = i % split_ch;
        xs[i] = h[static_cast<std::size_t>(first + r) * L.local + local0 + k];
    }
    __syncthreads();
    const unsigned col = blockIdx.x * Waves + wave;
    const std::uint64_t back_per_bit = static_cast<std::uint64_t>(L.plan.down_k_tile0) * (L.hidden / 16U) * 32U;
    float* part = down_part + (static_cast<std::size_t>(first) * splits + split) * L.hidden;
    with_matrix<Layer, Bits>(L, L.down, e, 2U, back_per_bit, [&](auto k, const std::uint32_t* w) {
        routed_split<decltype(k)::value, MaxR, Depth>(w, L.hidden, inter / 16U, splits, col, split, split_ch, xs, n, lane, part,
                                                           static_cast<std::size_t>(splits) * L.hidden);
    });
    }
}

// grid (H / 128, max_chunks * MaxR), block 32: raw[order[pos]] = H32(sum over ALL down splits in ascending order) * svh,
// unweighted (the engine's combine applies the router weight).
// Direct entries already occupy their destination slots. Only the addressing differs.
template <class Layer, int MaxR, class Routes = RouteChunks>
__global__ __launch_bounds__(32) void finish_down_rows_raw_kernel(Layer L, Routes rc, const float* down_part, float* raw) {
    const unsigned lane = threadIdx.x, block = blockIdx.x, splits = L.plan.down_splits;
    unsigned pos, e, entry;
    if constexpr (MaxR == 1 && std::is_pointer_v<Routes>) {
        pos = entry = blockIdx.y;
        e = rc[entry] - L.expert_first;
    } else {
        const unsigned c = blockIdx.y / static_cast<unsigned>(MaxR), r = blockIdx.y % static_cast<unsigned>(MaxR);
        if (c >= rc.counts[L.expert_count] || r >= rc.chunk_n[c]) return;
        pos = rc.chunk_first[c] + r;
        entry = rc.order[pos];
        e = rc.chunk_expert[c];
    }
    const float* p = down_part + static_cast<std::size_t>(pos) * splits * L.hidden + block * 128U + lane;
    float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    for (unsigned s = 0; s < splits; ++s)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] += p[static_cast<std::size_t>(s) * L.hidden + 32U * static_cast<unsigned>(j)];
    hadamard128(acc, lane);
    float* out = raw + static_cast<std::size_t>(entry) * L.hidden;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned i = block * 128U + lane + 32U * static_cast<unsigned>(j);
        out[i] = materialize(acc[j] * half_bits(L.down_svh[static_cast<std::size_t>(e) * L.hidden + i]));
    }
}

}  // namespace strix::moe_core::split_trellis
