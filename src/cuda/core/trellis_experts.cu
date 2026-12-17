// CUDA shared trellis routed experts (K1 / K2 / mixed descriptors): numeric contract in trellis_experts.hpp.
#include "trellis_experts.hpp"

#include "dense/trellis_row_mma.cuh"
#include "strix/moe/declared_exp.hpp"

#include <cuda_fp16.h>

#include <cstring>
#include <stdexcept>
#include <string>

namespace strix::cuda::core::trellis_experts {
namespace {

using trellis_ops::fh;
using trellis_ops::hf;

constexpr unsigned kFull = 0xffffffffU;
constexpr unsigned kWarps = 4;  // tile columns per core block
constexpr unsigned kFinishThreads = 256;
constexpr float kH128Scale = 0x1.6a09e6p-4f;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("trellis experts: ") + what + ": " + cudaGetErrorString(e));
}

std::size_t align256(std::size_t n) { return (n + 255U) & ~std::size_t{255}; }

// H128 over 128 values held as lane + 32 j: ascending strides (1..16 across lanes, 32 and 64 in registers), then the
// scale; the same operations in the same order as trellis_ops::hadamard.
__device__ __forceinline__ void h128(float (&v)[4], unsigned lane) {
#pragma unroll
    for (unsigned s = 1; s < 32U; s *= 2U) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float peer = __shfl_xor_sync(kFull, v[j], static_cast<int>(s));
            v[j] = (lane & s) != 0U ? __fsub_rn(peer, v[j]) : __fadd_rn(v[j], peer);
        }
    }
#pragma unroll
    for (int s = 1; s < 4; s *= 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if ((j & s) == 0) {
                const float l = v[j], r = v[j + s];
                v[j] = __fadd_rn(l, r);
                v[j + s] = __fsub_rn(l, r);
            }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], kH128Scale);
}

// Warp w of the launch -> (entry i, matrix m of {gate, up}, 128-block b) of the gate / up inputs.
__global__ void input_kernel(Table t, const std::uint32_t* rows, const std::uint32_t* slots, const std::uint32_t* ids, const float* x,
                             unsigned entries, std::uint16_t* out, std::uint32_t* inverse) {
    const unsigned lane = threadIdx.x & 31U;
    const unsigned warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5U;
    const unsigned nb = t.hidden / 128U;
    if (warp >= entries * 2U * nb) return;  // whole warps
    const unsigned b = warp % nb, mi = warp / nb, m = mi % 2U, i = mi / 2U;
    const unsigned e = ids[slots[i]];
    if (inverse && m == 0U && b == 0U && lane == 0U) inverse[slots[i]] = i;
    const float* xr = x + std::size_t{rows[i]} * t.hidden;
    const std::uint16_t* suh = (m == 0U ? t.suh[0] : t.suh[1]) + std::size_t{e} * t.hidden;  // no indexed param copy
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned n = b * 128U + lane + 32U * static_cast<unsigned>(j);
        v[j] = hf(fh(__fmul_rn(xr[n], hf(suh[n]))));
    }
    h128(v, lane);
    std::uint16_t* o = out + (std::size_t{m} * entries + i) * t.hidden;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[b * 128U + lane + 32U * static_cast<unsigned>(j)] = fh(v[j]);
}

// Lane l owns ring states 8 l .. 8 l + 7 of every tile: outputs n0 = l / 4 and n0 + 8, inputs kc = 2 (l % 4), kc + 1,
// kc + 8, kc + 9 (state 8 l + f: f bit 0 = k & 1, bit 1 = k & 8, bit 2 = n & 8). Those states are the ring bits
// [start, start + 16 + 7 K): the 32 bits from `start` (one funnel shift of two consecutive words) hold all of them.
// NR rows (a compile-time count: no per-row branches).
// Load schedule (no numeric effect): the warp loads G = 32 / (8 K) k tiles of its column per instruction, lane l word
// l % 8 K of tile l / 8 K, so every sector is fetched once; D such loads (PF = D G tiles) stay in flight while earlier
// tiles decode. Each lane takes its two words of a tile by shuffle, so its ring bits, decode and FMA order are those
// of a one-tile-at-a-time loop.
constexpr unsigned kPrefetchWords = 2;  // D: per-lane words in flight (8 K1 / 4 K2 tiles; 4 measured equal, more registers)

// fma(w, x, acc) of two FP16 values (the low or high halves of FP16 pairs) into FP32: the product is exact in FP32, so
// this is one rounded add, the same bits as fmaf of the widened values; sm_100+ issues it as one mixed-precision FMA.
__device__ __forceinline__ float fma16(unsigned short w, unsigned short x, float acc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    float d;
    asm("fma.rn.f32.f16 %0, %1, %2, %3;" : "=f"(d) : "h"(w), "h"(x), "f"(acc));
    return d;
#else
    return __fmaf_rn(__half2float(__ushort_as_half(w)), __half2float(__ushort_as_half(x)), acc);
#endif
}
__device__ __forceinline__ float fma_lo(std::uint32_t w2, std::uint32_t x2, float acc) {
    return fma16(static_cast<unsigned short>(w2 & 0xffffU), static_cast<unsigned short>(x2 & 0xffffU), acc);
}
__device__ __forceinline__ float fma_hi(std::uint32_t w2, std::uint32_t x2, float acc) {
    return fma16(static_cast<unsigned short>(w2 >> 16U), static_cast<unsigned short>(x2 >> 16U), acc);
}

template <unsigned B, unsigned NR>
__device__ __forceinline__ void tile_run(const std::uint32_t* __restrict__ tiles, unsigned tiles_n, unsigned tn, unsigned tk0, unsigned tk1,
                                         const __half* xs, unsigned split_ch, unsigned lane, float (&acc)[NR][2]) {
    constexpr unsigned words = 8U * B, ring = 256U * B, G = 32U / words, D = kPrefetchWords, PF = D * G;
    const unsigned start = ((8U * lane + 1U) * B + ring - 16U) % ring;
    const unsigned w0 = start >> 5U, w1 = (w0 + 1U) % words, off = start & 31U;
    const unsigned kc = 2U * (lane & 3U);
    const std::size_t stride = std::size_t{tiles_n} * words;  // words from one k tile to the next of a column
    const std::uint32_t* col = tiles + std::size_t{tn} * words + lane % words;
    const unsigned sub = lane / words, last = tk1 - 1U;
    // Group g0 .. g0 + G - 1 (tiles past the split's end re-read its last tile: in bounds, never decoded).
    const auto load = [&](unsigned g0) { return __ldg(col + std::size_t{min(g0 + sub, last)} * stride); };
    std::uint32_t buf[D];
#pragma unroll
    for (unsigned d = 0; d < D; ++d) buf[d] = tk0 + d * G < tk1 ? load(tk0 + d * G) : 0U;
    for (unsigned tb = tk0; tb < tk1; tb += PF) {
#pragma unroll
        for (unsigned d = 0; d < D; ++d) {
            const std::uint32_t cur = buf[d];
            if (tb + PF + d * G < tk1) buf[d] = load(tb + PF + d * G);
#pragma unroll
            for (unsigned g = 0; g < G; ++g) {
                const unsigned tk = tb + d * G + g;
                if (tk >= tk1) break;  // warp-uniform tail
                const std::uint32_t hi = __shfl_sync(kFull, cur, static_cast<int>(g * words + w0));
                const std::uint32_t lo = __shfl_sync(kFull, cur, static_cast<int>(g * words + w1));
                const std::uint32_t top = __funnelshift_l(lo, hi, off);  // ring bits [start, start + 32)
                std::uint32_t w[4];  // FP16 pairs (f, f + 1)
#pragma unroll
                for (unsigned f = 0; f < 8U; f += 2U)
                    w[f / 2U] = trellis_ops::packed_book_pair(top >> (16U - f * B), top >> (16U - (f + 1U) * B));
                const __half* xk = xs + (tk - tk0) * 16U + kc;
#pragma unroll
                for (unsigned q = 0; q < NR; ++q) {
                    const __half* xr = xk + q * split_ch;
                    const std::uint32_t x01 = *reinterpret_cast<const std::uint32_t*>(xr);
                    const std::uint32_t x89 = *reinterpret_cast<const std::uint32_t*>(xr + 8);
                    float a = acc[q][0], c = acc[q][1];
                    a = fma_lo(w[0], x01, a);
                    a = fma_hi(w[0], x01, a);
                    a = fma_lo(w[1], x89, a);
                    a = fma_hi(w[1], x89, a);
                    c = fma_lo(w[2], x01, c);
                    c = fma_hi(w[2], x01, c);
                    c = fma_lo(w[3], x89, c);
                    c = fma_hi(w[3], x89, c);
                    acc[q][0] = a;
                    acc[q][1] = c;
                }
            }
        }
    }
}

struct ChunkArgs {
    const std::uint32_t* tiles;
    unsigned tiles_n, tn, tk0, tk1;
    const __half* xs;
    unsigned split_ch, lane;
    float* part;  // the chunk's first entry, this tile column: part[q * out_dim + n % 16]
    unsigned out_dim;
};

// One chunk of NR entries: the split partials p_s = (a_0 + a_1) + (a_2 + a_3) of the tile column, lanes 4 j store.
template <unsigned B, unsigned NR>
__device__ __forceinline__ void chunk_run(const ChunkArgs& c) {
    float acc[NR][2] = {};
    tile_run<B, NR>(c.tiles, c.tiles_n, c.tn, c.tk0, c.tk1, c.xs, c.split_ch, c.lane, acc);
#pragma unroll
    for (unsigned q = 0; q < NR; ++q)
#pragma unroll
        for (unsigned h = 0; h < 2U; ++h) {
            float v = acc[q][h];
            v = __fadd_rn(v, __shfl_xor_sync(kFull, v, 1));
            v = __fadd_rn(v, __shfl_xor_sync(kFull, v, 2));
            if ((c.lane & 3U) == 0U) c.part[std::size_t{q} * c.out_dim + (c.lane >> 2U) + 8U * h] = v;
        }
}

template <unsigned B>
__device__ __forceinline__ void chunk_rows(const ChunkArgs& c, unsigned nr) {
    switch (nr) {  // block-uniform
    case 1: chunk_run<B, 1>(c); break;
    case 2: chunk_run<B, 2>(c); break;
    case 3: chunk_run<B, 3>(c); break;
    case 4: chunk_run<B, 4>(c); break;
    case 5: chunk_run<B, 5>(c); break;
    case 6: chunk_run<B, 6>(c); break;
    case 7: chunk_run<B, 7>(c); break;
    default: chunk_run<B, 8>(c); break;
    }
}

// One CTA partitions the route union once for both projections. List order
// is immaterial: each group writes its original disjoint partial range.
__global__ void partition_groups(Groups g, unsigned threshold, Scratch scratch) {
    __shared__ unsigned sizes[2];
    if (threadIdx.x < 2U) sizes[threadIdx.x] = 0;
    __syncthreads();
    for (unsigned j = threadIdx.x; j < g.counts[0]; j += blockDim.x) {
        const unsigned begin = g.begins[j], end = g.begins[j + 1U];
        const bool mma = end - begin >= threshold;
        auto* list = mma ? scratch.mma_groups : scratch.split_groups;
        list[1U + atomicAdd(&sizes[mma], 1U)] = j;
        for (unsigned i = begin; i < end; ++i) scratch.use_mma[i] = static_cast<std::uint8_t>(mma);
    }
    __syncthreads();
    if (!threadIdx.x) {
        scratch.split_groups[0] = sizes[0];
        scratch.mma_groups[0] = sizes[1];
    }
}

struct CoreArgs {
    Table t;
    Groups g;
    const std::uint16_t* in = nullptr;  // [mats][entries][in_dim] FP16
    float* part = nullptr;              // [mats][splits][entries][out_dim]
    unsigned entries = 0, in_dim = 0, out_dim = 0, splits = 0, mats = 0, mat0 = 0;
};

// Compact route offsets index the union, while descriptors index the actual
// expert. Decode B directly into fragments to avoid a full FP16 expert image.
// Mixed (Table::mma_min_rows): only the groups of at least mma_min_rows entries, their raw sums written as split 0 of
// the split core's partial layout (the finish reads that one split for them).
template <bool Mixed>
__device__ __forceinline__ void grouped_mma_group(const CoreArgs& a, unsigned mm, unsigned m, unsigned j) {
    const unsigned e = a.g.experts[j], begin = a.g.begins[j], rows = a.g.begins[j + 1] - begin;
    const auto desc = a.t.desc[std::size_t{e} * 3 + m];
    const auto* packed = reinterpret_cast<const std::uint16_t*>(a.t.tiles[m] + (desc & kDescOffsetMask));
    const trellis_ops::Matrix w{packed, nullptr, nullptr, a.in_dim, a.out_dim, static_cast<unsigned>(desc >> kDescBitsShift)};
    const std::size_t offset = std::size_t{mm} * a.entries + begin;
    const std::size_t part_at = Mixed ? std::size_t{mm} * a.splits * a.entries + begin : offset;
    const unsigned strip = blockIdx.x * kWarps + threadIdx.x / 32;
    trellis_ops::grouped_strip<true, true>(w, a.in + offset * a.in_dim, a.part + part_at * a.out_dim, rows, strip, nullptr);
}

template <bool Mixed = false>
__global__ void __launch_bounds__(128) grouped_mma(CoreArgs a) {
    const unsigned mm = blockIdx.z % a.mats, j = blockIdx.z / a.mats, m = a.mat0 + mm;
    if constexpr (Mixed) {
        const auto* list = a.g.counts;
        for (unsigned pos = j; pos < list[0]; pos += gridDim.z / a.mats)
            grouped_mma_group<true>(a, mm, m, list[1U + pos]);
    } else {
        if (j >= a.g.counts[0]) return;
        grouped_mma_group<false>(a, mm, m, j);
    }
}

// Block (column group, split s, union slot j x matrix): kWarps tile columns of one (expert, matrix), the split's k tiles,
// the expert's entries kRowChunk at a time (inputs staged in shared memory). K is uniform per block.
// Seven blocks per SM (72 registers): at eight (64 registers) the wide-row instances spill.
// Mixed keeps list traversal live across the inner loop. Allow one fewer
// resident block to avoid spilling that state.
template <bool Mixed = false>
__global__ void __launch_bounds__(kWarps * 32U, Mixed ? 6 : 7) core_kernel(CoreArgs a) {
    extern __shared__ __half xs[];  // [kRowChunk][split_ch]
    const unsigned mm = blockIdx.z % a.mats, first = blockIdx.z / a.mats, m = a.mat0 + mm;
    for (unsigned pos = first; ; pos += gridDim.z / a.mats) {
        if (pos >= a.g.counts[0]) return;
        const unsigned j = Mixed ? a.g.counts[1U + pos] : pos;
        const unsigned e = a.g.experts[j], b0 = a.g.begins[j], b1 = a.g.begins[j + 1U];
        const std::uint64_t d = a.t.desc[std::size_t{e} * 3U + m];
        const unsigned bits = static_cast<unsigned>(d >> kDescBitsShift);
        const auto* tiles = reinterpret_cast<const std::uint32_t*>(a.t.tiles[m] + (d & kDescOffsetMask));
        const unsigned tiles_n = a.out_dim / 16U, per = a.in_dim / 16U / a.splits;
        const unsigned s = blockIdx.y, tk0 = s * per, tk1 = tk0 + per, split_ch = per * 16U;
        const unsigned lane = threadIdx.x & 31U, tn = blockIdx.x * kWarps + (threadIdx.x >> 5U);
        const bool active = tn < tiles_n;
        for (unsigned c0 = b0; c0 < b1; c0 += kRowChunk) {
            const unsigned nr = min(kRowChunk, b1 - c0);
            __syncthreads();
            const unsigned pairs = split_ch / 2U;
            for (unsigned q = threadIdx.x; q < nr * pairs; q += blockDim.x) {
                const unsigned r = q / pairs, c = q % pairs;
                const auto* src = reinterpret_cast<const std::uint32_t*>(a.in + (std::size_t{mm} * a.entries + c0 + r) * a.in_dim + tk0 * 16U);
                reinterpret_cast<std::uint32_t*>(xs + r * split_ch)[c] = src[c];
            }
            __syncthreads();
            if (!active) continue;
            const ChunkArgs c{tiles, tiles_n, tn, tk0, tk1, xs, split_ch, lane,
                              a.part + ((std::size_t{mm} * a.splits + s) * a.entries + c0) * a.out_dim + tn * 16U, a.out_dim};
            if (bits == 1U) chunk_rows<1>(c, nr);
            else chunk_rows<2>(c, nr);
        }
        if constexpr (!Mixed) break;
    }
}

// Warp -> (entry i, 128-block b of I): split sums, H128 x svh for gate and up, clamped SwiGLU, the down input transform.
template <bool Mixed = false>
__global__ void finish_gate_up_kernel(Table t, const std::uint32_t* slots, const std::uint32_t* ids, unsigned entries, const float* part,
                                      float limit, std::uint16_t* down_in, const std::uint8_t* use_mma) {
    const unsigned lane = threadIdx.x & 31U;
    const unsigned warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5U;
    const unsigned I = t.inter, nb = I / 128U;
    if (warp >= entries * nb) return;
    const unsigned b = warp % nb, i = warp / nb;
    unsigned S = t.gate_splits;
    if constexpr (Mixed) {
        if (use_mma[i]) S = 1U;
    }
    const unsigned e = ids[slots[i]];
    // Splits outermost (each output still sums p_0, p_1, ... in order): one batch of loads covers four splits of all
    // eight outputs instead of a dependent round per output.
    float g[4] = {0.0F, 0.0F, 0.0F, 0.0F}, u[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    const float* pg = part + std::size_t{i} * I + b * 128U + lane;
    const float* pu = pg + std::size_t{t.gate_splits} * entries * I;
#pragma unroll 4
    for (unsigned s = 0; s < S; ++s) {
        const std::size_t o = std::size_t{s} * entries * I;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            g[j] = __fadd_rn(g[j], pg[o + 32U * static_cast<unsigned>(j)]);
            u[j] = __fadd_rn(u[j], pu[o + 32U * static_cast<unsigned>(j)]);
        }
    }
    h128(g, lane);
    h128(u, lane);
    float act[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const std::size_t n = std::size_t{e} * I + b * 128U + lane + 32U * static_cast<unsigned>(j);
        const float gv = __fmul_rn(g[j], hf(t.svh[0][n])), uv = __fmul_rn(u[j], hf(t.svh[1][n]));
        const float sw = ::strix::moe::declared_math::swiglu_clamped(gv, uv, limit);
        act[j] = hf(fh(__fmul_rn(sw, hf(t.suh[2][n]))));
    }
    h128(act, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) down_in[std::size_t{i} * I + b * 128U + lane + 32U * static_cast<unsigned>(j)] = fh(act[j]);
}

template <bool Mixed>
__device__ __forceinline__ void down_values(Table t, const std::uint32_t* ids, unsigned entries, const float* part,
                                            const std::uint8_t* use_mma, unsigned i,
                                            unsigned slot, unsigned b, float (&y)[4]) {
    const unsigned H = t.hidden, lane = threadIdx.x & 31U;
    unsigned S = t.down_splits;
    if constexpr (Mixed) {
        if (use_mma[i]) S = 1U;
    }
    const unsigned e = ids[slot];
    for (float& value : y) value = 0.0F;  // each output summed in split order
    const float* pd = part + std::size_t{i} * H + b * 128U + lane;
#pragma unroll 4
    for (unsigned s = 0; s < S; ++s) {
        const std::size_t o = std::size_t{s} * entries * H;
#pragma unroll
        for (int j = 0; j < 4; ++j) y[j] = __fadd_rn(y[j], pd[o + 32U * static_cast<unsigned>(j)]);
    }
    h128(y, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned n = b * 128U + lane + 32U * static_cast<unsigned>(j);
        y[j] = __fmul_rn(y[j], hf(t.svh[2][std::size_t{e} * H + n]));
    }
}

// Warp -> (entry i, 128-block b of H): the down finish into the entry's raw slot.
template <bool Mixed = false>
__global__ void finish_down_kernel(Table t, const std::uint32_t* slots, const std::uint32_t* ids, unsigned entries, const float* part,
                                   float* raw, const std::uint8_t* use_mma) {
    const unsigned lane = threadIdx.x & 31U;
    const unsigned warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5U;
    const unsigned H = t.hidden, nb = H / 128U;
    if (warp >= entries * nb) return;
    const unsigned b = warp % nb, i = warp / nb;
    const unsigned slot = slots[i];
    float y[4];
    down_values<Mixed>(t, ids, entries, part, use_mma, i, slot, b, y);
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) raw[std::size_t{slot} * H + b * 128U + lane + 32U * j] = y[j];
}

// A warp owns a row's 128 channels across all slots. Only the indexing
// changes: finish every slot before weighting, and fold each half from +0.
template <bool Mixed>
__global__ void finish_combine_kernel(View v, Combine c, Scratch s) {
    const unsigned warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5U;
    const unsigned H = v.table.hidden, nb = H / 128U, r = warp / nb, b = warp % nb;
    if (r >= v.entries / c.top_k) return;
    float low[4] = {}, high[4] = {};
    for (unsigned k = 0; k < c.top_k; ++k) {
        const unsigned slot = c.order[r * c.top_k + k];
        float y[4];
        down_values<Mixed>(v.table, v.ids, v.entries, s.down_part, s.use_mma,
                           s.inverse[slot], slot, b, y);
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const float term = __fmul_rn(c.weights[slot], y[j]);
            if (k < c.low_counts[r]) low[j] = __fadd_rn(low[j], term);
            else high[j] = __fadd_rn(high[j], term);
        }
    }
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned n = b * 128U + (threadIdx.x & 31U) + 32U * j;
        const auto i = std::size_t{r} * H + n;
        const float y = __fadd_rn(__fadd_rn(c.shared[i], low[j]), high[j]);
        c.out[i] = y;
        if (c.hc_out) {
            const float* mix = c.hc_mixes + std::size_t{r} * 24U;
            const auto base = std::size_t{r} * 4U * H;
            float expanded[4];
#pragma unroll
            for (unsigned q = 0; q < 4; ++q) {
                float sum = 0.0F;
#pragma unroll
                for (unsigned l = 0; l < 4; ++l)
                    sum = __fadd_rn(sum, __fmul_rn(mix[8U + l * 4U + q], c.hc_residual[base + l * H + n]));
                expanded[q] = __fadd_rn(__fmul_rn(mix[4U + q], y), sum);
                if (c.hc_pre_carry && !n) c.hc_pre_carry[std::size_t{r} * 4U + q] = mix[q];
            }
#pragma unroll
            for (unsigned q = 0; q < 4; ++q) c.hc_out[base + q * H + n] = expanded[q];
        }
    }
}

// Counts stay device-side for graph replay. Bound the worker grid by
// column/split parallelism, independent of the union capacity. Empty lists
// cost at most one worker grid; no worker scans rejected groups.
void launch_mixed(CoreArgs a, const Scratch& scratch, unsigned columns, std::size_t smem, cudaStream_t stream) {
    constexpr unsigned workers = 16U;
    const unsigned split_workers = 1U + (workers - 1U) / a.splits;
    const dim3 split_grid(columns, a.splits, split_workers * a.mats);
    // Each compact list starts with its count, replacing the union count.
    a.g.counts = scratch.split_groups;
    core_kernel<true><<<split_grid, kWarps * 32U, smem, stream>>>(a);
    check(cudaGetLastError(), "mixed split part");
    const dim3 mma_grid(columns, 1U, workers * a.mats);
    a.g.counts = scratch.mma_groups;
    grouped_mma<true><<<mma_grid, kWarps * 32U, 0, stream>>>(a);
}

unsigned warp_blocks(std::size_t warps) { return static_cast<unsigned>((warps * 32U + kFinishThreads - 1U) / kFinishThreads); }

}  // namespace

std::size_t workspace_bytes(const Table& t, std::uint32_t entries) noexcept {
    const std::size_t E = entries, H = t.hidden, I = t.inter;
    return align256(2U * E * H * 2U) + align256(2U * t.gate_splits * E * I * 4U) + align256(E * I * 2U) + align256(std::size_t{t.down_splits} * E * H * 4U) +
           align256(E * sizeof(unsigned)) + (t.mma_min_rows ? align256(2U * (E + 1U) * sizeof(unsigned) + E) : 0U);
}

Scratch scratch_views(const Table& t, std::uint32_t entries, void* workspace) noexcept {
    const std::size_t E = entries, H = t.hidden, I = t.inter;
    auto* p = static_cast<std::uint8_t*>(workspace);
    Scratch s;
    s.gate_up_in = reinterpret_cast<std::uint16_t*>(p);
    p += align256(2U * E * H * 2U);
    s.gate_up_part = reinterpret_cast<float*>(p);
    p += align256(2U * t.gate_splits * E * I * 4U);
    s.down_in = reinterpret_cast<std::uint16_t*>(p);
    p += align256(E * I * 2U);
    s.down_part = reinterpret_cast<float*>(p);
    p += align256(std::size_t{t.down_splits} * E * H * 4U);
    s.inverse = reinterpret_cast<std::uint32_t*>(p);
    if (t.mma_min_rows) {
        p += align256(E * sizeof(unsigned));
        s.split_groups = reinterpret_cast<std::uint32_t*>(p);
        s.mma_groups = s.split_groups + E + 1U;
        s.use_mma = reinterpret_cast<std::uint8_t*>(s.mma_groups + E + 1U);
    }
    return s;
}

void validate(const Table& t) {
    const auto fail = [](const std::string& why) { throw std::invalid_argument("trellis experts: " + why); };
    if (t.hidden == 0U || t.inter == 0U || t.hidden % 128U != 0U || t.inter % 128U != 0U) fail("hidden and inter must be multiples of 128");
    if (t.gate_splits == 0U || t.down_splits == 0U || (t.hidden / 16U) % t.gate_splits != 0U || (t.inter / 16U) % t.down_splits != 0U)
        fail("splits must divide the k tiles");
    if (t.gate_splits > 65535U || t.down_splits > 65535U) fail("split count");
    if (t.mma) {
        if (t.gate_splits != 1 || t.down_splits != 1) fail("MMA requires unsplit K");
        if (t.mma_min_rows != 0U) fail("per-group MMA dispatch excludes the all-MMA form");
        return;
    }
    const std::size_t smem_gate = std::size_t{kRowChunk} * (t.hidden / t.gate_splits) * 2U;
    const std::size_t smem_down = std::size_t{kRowChunk} * (t.inter / t.down_splits) * 2U;
    if (smem_gate > 48U * 1024U || smem_down > 48U * 1024U) fail("split inputs exceed 48 KiB of shared memory");
}

static void project(const View& v, cudaStream_t stream, bool fused) {
    const Table& t = v.table;
    validate(t);
    if (v.entries == 0U) return;
    if (v.groups.max_union == 0U || v.groups.max_union > 32767U) throw std::invalid_argument("trellis experts: max_union 1..32767");
    const Scratch s = scratch_views(t, v.entries, v.workspace);
    input_kernel<<<warp_blocks(std::size_t{v.entries} * 2U * (t.hidden / 128U)), kFinishThreads, 0, stream>>>(
        t, v.groups.rows, v.groups.slots, v.ids, v.x, v.entries, s.gate_up_in, fused ? s.inverse : nullptr);
    check(cudaGetLastError(), "input");
    CoreArgs a;
    a.t = t;
    a.g = v.groups;
    a.entries = v.entries;
    a.in = s.gate_up_in;
    a.part = s.gate_up_part;
    a.in_dim = t.hidden;
    a.out_dim = t.inter;
    a.splits = t.gate_splits;
    a.mats = 2;
    a.mat0 = 0;
    const bool mixed = t.mma_min_rows != 0U;
    if (mixed) {
        partition_groups<<<1, 256, 0, stream>>>(v.groups, t.mma_min_rows, s);
        check(cudaGetLastError(), "partition routes");
    }
    const dim3 grid_gu((t.inter / 16U + kWarps - 1U) / kWarps, t.gate_splits, v.groups.max_union * 2U);
    const std::size_t smem_gu = std::size_t{kRowChunk} * (t.hidden / t.gate_splits) * 2U;
    if (t.mma) grouped_mma<<<grid_gu, kWarps * 32U, 0, stream>>>(a);
    else if (!mixed) core_kernel<<<grid_gu, kWarps * 32U, smem_gu, stream>>>(a);
    else launch_mixed(a, s, grid_gu.x, smem_gu, stream);
    check(cudaGetLastError(), "gate/up");
    const unsigned fgu = warp_blocks(std::size_t{v.entries} * (t.inter / 128U));
    if (!mixed)
        finish_gate_up_kernel<<<fgu, kFinishThreads, 0, stream>>>(t, v.groups.slots, v.ids, v.entries, s.gate_up_part, v.limit, s.down_in,
                                                                 nullptr);
    else
        finish_gate_up_kernel<true><<<fgu, kFinishThreads, 0, stream>>>(t, v.groups.slots, v.ids, v.entries, s.gate_up_part, v.limit,
                                                                       s.down_in, s.use_mma);
    check(cudaGetLastError(), "gate/up finish");
    a.in = s.down_in;
    a.part = s.down_part;
    a.in_dim = t.inter;
    a.out_dim = t.hidden;
    a.splits = t.down_splits;
    a.mats = 1;
    a.mat0 = 2;
    const dim3 grid_d((t.hidden / 16U + kWarps - 1U) / kWarps, t.down_splits, v.groups.max_union);
    const std::size_t smem_d = std::size_t{kRowChunk} * (t.inter / t.down_splits) * 2U;
    if (t.mma) grouped_mma<<<grid_d, kWarps * 32U, 0, stream>>>(a);
    else if (!mixed) core_kernel<<<grid_d, kWarps * 32U, smem_d, stream>>>(a);
    else launch_mixed(a, s, grid_d.x, smem_d, stream);
    check(cudaGetLastError(), "down");
}

void enqueue_partials(const View& v, cudaStream_t stream) { project(v, stream, true); }

void enqueue_combine(const View& v, const Combine& c, cudaStream_t stream) {
    if (!v.entries) return;
    if (!c.top_k || v.entries % c.top_k || (c.hc_out && (!c.hc_residual || !c.hc_mixes)))
        throw std::invalid_argument("trellis experts: invalid combine geometry or HC inputs");
    const auto s = scratch_views(v.table, v.entries, v.workspace);
    const auto blocks = warp_blocks(std::size_t{v.entries / c.top_k} * (v.table.hidden / 128U));
    if (v.table.mma_min_rows) finish_combine_kernel<true><<<blocks, kFinishThreads, 0, stream>>>(v, c, s);
    else finish_combine_kernel<false><<<blocks, kFinishThreads, 0, stream>>>(v, c, s);
    check(cudaGetLastError(), "down combine");
}

void enqueue(const View& v, cudaStream_t stream) {
    project(v, stream, false);
    if (!v.entries) return;
    const auto& t = v.table;
    const auto s = scratch_views(t, v.entries, v.workspace);
    const bool mixed = t.mma_min_rows != 0U;
    const unsigned fd = warp_blocks(std::size_t{v.entries} * (t.hidden / 128U));
    if (!mixed)
        finish_down_kernel<<<fd, kFinishThreads, 0, stream>>>(t, v.groups.slots, v.ids, v.entries, s.down_part, v.raw, nullptr);
    else
        finish_down_kernel<true><<<fd, kFinishThreads, 0, stream>>>(t, v.groups.slots, v.ids, v.entries, s.down_part, v.raw,
                                                                   s.use_mma);
    check(cudaGetLastError(), "down finish");
}

}  // namespace strix::cuda::core::trellis_experts
