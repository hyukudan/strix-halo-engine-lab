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
                             unsigned entries, std::uint16_t* out) {
    const unsigned lane = threadIdx.x & 31U;
    const unsigned warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5U;
    const unsigned nb = t.hidden / 128U;
    if (warp >= entries * 2U * nb) return;  // whole warps
    const unsigned b = warp % nb, mi = warp / nb, m = mi % 2U, i = mi / 2U;
    const unsigned e = ids[slots[i]];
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
// NR rows (a compile-time count: no per-row branches); the next tile's two words are loaded one tile ahead.
template <unsigned B, unsigned NR>
__device__ __forceinline__ void tile_run(const std::uint32_t* __restrict__ tiles, unsigned tiles_n, unsigned tn, unsigned tk0, unsigned tk1,
                                         const __half* xs, unsigned split_ch, unsigned lane, float (&acc)[NR][2]) {
    constexpr unsigned words = 8U * B, ring = 256U * B;
    const unsigned start = ((8U * lane + 1U) * B + ring - 16U) % ring;
    const unsigned w0 = start >> 5U, w1 = (w0 + 1U) % words, off = start & 31U;
    const unsigned kc = 2U * (lane & 3U);
    const std::size_t stride = std::size_t{tiles_n} * words;  // words from one k tile to the next of a column
    const std::uint32_t* r = tiles + (std::size_t{tk0} * tiles_n + tn) * words;
    std::uint32_t hi = __ldg(r + w0), lo = __ldg(r + w1);
    for (unsigned tk = tk0; tk < tk1; ++tk) {
        const std::uint32_t top = __funnelshift_l(lo, hi, off);  // ring bits [start, start + 32)
        if (tk + 1U < tk1) {
            r += stride;
            hi = __ldg(r + w0);
            lo = __ldg(r + w1);
        }
        float w[8];
#pragma unroll
        for (unsigned f = 0; f < 8U; f += 2U) {
            const float2 v = __half22float2(trellis_ops::as_half2(
                trellis_ops::packed_book_pair(top >> (16U - f * B), top >> (16U - (f + 1U) * B))));
            w[f] = v.x;
            w[f + 1U] = v.y;
        }
        const __half* xk = xs + (tk - tk0) * 16U + kc;
#pragma unroll
        for (unsigned q = 0; q < NR; ++q) {
            const __half* xr = xk + q * split_ch;
            const float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(xr));
            const float2 x89 = __half22float2(*reinterpret_cast<const __half2*>(xr + 8));
            float a = acc[q][0], c = acc[q][1];
            a = __fmaf_rn(w[0], x01.x, a);
            a = __fmaf_rn(w[1], x01.y, a);
            a = __fmaf_rn(w[2], x89.x, a);
            a = __fmaf_rn(w[3], x89.y, a);
            c = __fmaf_rn(w[4], x01.x, c);
            c = __fmaf_rn(w[5], x01.y, c);
            c = __fmaf_rn(w[6], x89.x, c);
            c = __fmaf_rn(w[7], x89.y, c);
            acc[q][0] = a;
            acc[q][1] = c;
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

struct CoreArgs {
    Table t;
    Groups g;
    const std::uint16_t* in = nullptr;  // [mats][entries][in_dim] FP16
    float* part = nullptr;              // [mats][splits][entries][out_dim]
    unsigned entries = 0, in_dim = 0, out_dim = 0, splits = 0, mats = 0, mat0 = 0;
};

// Compact route offsets index the union, while descriptors index the actual
// expert. Decode B directly into fragments to avoid a full FP16 expert image.
__global__ void __launch_bounds__(128) grouped_mma(CoreArgs a) {
    const unsigned mm = blockIdx.z % a.mats, j = blockIdx.z / a.mats, m = a.mat0 + mm;
    if (j >= a.g.counts[0]) return;
    const unsigned e = a.g.experts[j], begin = a.g.begins[j], rows = a.g.begins[j + 1] - begin;
    const auto desc = a.t.desc[std::size_t{e} * 3 + m];
    const auto* packed = reinterpret_cast<const std::uint16_t*>(a.t.tiles[m] + (desc & kDescOffsetMask));
    const trellis_ops::Matrix w{packed, nullptr, nullptr, a.in_dim, a.out_dim, static_cast<unsigned>(desc >> kDescBitsShift)};
    const std::size_t offset = std::size_t{mm} * a.entries + begin;
    const unsigned strip = blockIdx.x * kWarps + threadIdx.x / 32;
    trellis_ops::grouped_strip<true, true>(w, a.in + offset * a.in_dim, a.part + offset * a.out_dim, rows, strip, nullptr);
}

// Block (column group, split s, union slot j x matrix): kWarps tile columns of one (expert, matrix), the split's k tiles,
// the expert's entries kRowChunk at a time (inputs staged in shared memory). K is uniform per block.
__global__ void __launch_bounds__(kWarps * 32U, 8) core_kernel(CoreArgs a) {
    extern __shared__ __half xs[];  // [kRowChunk][split_ch]
    const unsigned mm = blockIdx.z % a.mats, j = blockIdx.z / a.mats, m = a.mat0 + mm;
    if (j >= a.g.counts[0]) return;  // whole block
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
}

// Warp -> (entry i, 128-block b of I): split sums, H128 x svh for gate and up, clamped SwiGLU, the down input transform.
__global__ void finish_gate_up_kernel(Table t, const std::uint32_t* slots, const std::uint32_t* ids, unsigned entries, const float* part,
                                      float limit, std::uint16_t* down_in) {
    const unsigned lane = threadIdx.x & 31U;
    const unsigned warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5U;
    const unsigned I = t.inter, nb = I / 128U, S = t.gate_splits;
    if (warp >= entries * nb) return;
    const unsigned b = warp % nb, i = warp / nb;
    const unsigned e = ids[slots[i]];
    float g[4], u[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned n = b * 128U + lane + 32U * static_cast<unsigned>(j);
        float gs = 0.0F, us = 0.0F;
#pragma unroll 4
        for (unsigned s = 0; s < S; ++s) {
            gs = __fadd_rn(gs, part[((std::size_t{0} * S + s) * entries + i) * I + n]);
            us = __fadd_rn(us, part[((std::size_t{1} * S + s) * entries + i) * I + n]);
        }
        g[j] = gs;
        u[j] = us;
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

// Warp -> (entry i, 128-block b of H): the down finish into the entry's raw slot.
__global__ void finish_down_kernel(Table t, const std::uint32_t* slots, const std::uint32_t* ids, unsigned entries, const float* part,
                                   float* raw) {
    const unsigned lane = threadIdx.x & 31U;
    const unsigned warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5U;
    const unsigned H = t.hidden, nb = H / 128U, S = t.down_splits;
    if (warp >= entries * nb) return;
    const unsigned b = warp % nb, i = warp / nb;
    const unsigned slot = slots[i], e = ids[slot];
    float y[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned n = b * 128U + lane + 32U * static_cast<unsigned>(j);
        float a = 0.0F;
#pragma unroll 4
        for (unsigned s = 0; s < S; ++s) a = __fadd_rn(a, part[(std::size_t{s} * entries + i) * H + n]);
        y[j] = a;
    }
    h128(y, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned n = b * 128U + lane + 32U * static_cast<unsigned>(j);
        raw[std::size_t{slot} * H + n] = __fmul_rn(y[j], hf(t.svh[2][std::size_t{e} * H + n]));
    }
}

unsigned warp_blocks(std::size_t warps) { return static_cast<unsigned>((warps * 32U + kFinishThreads - 1U) / kFinishThreads); }

}  // namespace

std::size_t workspace_bytes(const Table& t, std::uint32_t entries) noexcept {
    const std::size_t E = entries, H = t.hidden, I = t.inter;
    return align256(2U * E * H * 2U) + align256(2U * t.gate_splits * E * I * 4U) + align256(E * I * 2U) + align256(std::size_t{t.down_splits} * E * H * 4U);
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
        return;
    }
    const std::size_t smem_gate = std::size_t{kRowChunk} * (t.hidden / t.gate_splits) * 2U;
    const std::size_t smem_down = std::size_t{kRowChunk} * (t.inter / t.down_splits) * 2U;
    if (smem_gate > 48U * 1024U || smem_down > 48U * 1024U) fail("split inputs exceed 48 KiB of shared memory");
}

void enqueue(const View& v, cudaStream_t stream) {
    const Table& t = v.table;
    validate(t);
    if (v.entries == 0U) return;
    if (v.groups.max_union == 0U || v.groups.max_union > 32767U) throw std::invalid_argument("trellis experts: max_union 1..32767");
    const Scratch s = scratch_views(t, v.entries, v.workspace);
    input_kernel<<<warp_blocks(std::size_t{v.entries} * 2U * (t.hidden / 128U)), kFinishThreads, 0, stream>>>(
        t, v.groups.rows, v.groups.slots, v.ids, v.x, v.entries, s.gate_up_in);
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
    const dim3 grid_gu((t.inter / 16U + kWarps - 1U) / kWarps, t.gate_splits, v.groups.max_union * 2U);
    if (t.mma) grouped_mma<<<grid_gu, kWarps * 32U, 0, stream>>>(a);
    else core_kernel<<<grid_gu, kWarps * 32U, std::size_t{kRowChunk} * (t.hidden / t.gate_splits) * 2U, stream>>>(a);
    check(cudaGetLastError(), "gate/up");
    finish_gate_up_kernel<<<warp_blocks(std::size_t{v.entries} * (t.inter / 128U)), kFinishThreads, 0, stream>>>(
        t, v.groups.slots, v.ids, v.entries, s.gate_up_part, v.limit, s.down_in);
    check(cudaGetLastError(), "gate/up finish");
    a.in = s.down_in;
    a.part = s.down_part;
    a.in_dim = t.inter;
    a.out_dim = t.hidden;
    a.splits = t.down_splits;
    a.mats = 1;
    a.mat0 = 2;
    const dim3 grid_d((t.hidden / 16U + kWarps - 1U) / kWarps, t.down_splits, v.groups.max_union);
    if (t.mma) grouped_mma<<<grid_d, kWarps * 32U, 0, stream>>>(a);
    else core_kernel<<<grid_d, kWarps * 32U, std::size_t{kRowChunk} * (t.inter / t.down_splits) * 2U, stream>>>(a);
    check(cudaGetLastError(), "down");
    finish_down_kernel<<<warp_blocks(std::size_t{v.entries} * (t.hidden / 128U)), kFinishThreads, 0, stream>>>(
        t, v.groups.slots, v.ids, v.entries, s.down_part, v.raw);
    check(cudaGetLastError(), "down finish");
}

}  // namespace strix::cuda::core::trellis_experts
