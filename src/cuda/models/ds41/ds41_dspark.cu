#include "strix/weight/formats/bf16_exponent_band.hpp"
// deepseek41 DSpark drafter on CUDA: the kernels of hip_ds41_dspark.hip (wave32 = one CUDA warp, same reduction
// trees) and the resident drafter, on the CUDA layer core for the operations it shares with the target.
#include "strix/device/graph_inspection.hpp"
#include "strix/cuda/ds41_dspark.hpp"
#include "strix/levers.hpp"

#include "strix/cuda/core/staged_upload.hpp"
#include "strix/cuda/ds41_core.hpp"
#include "strix/cuda/ds41_moe.hpp"
#include "strix/ds41_scalar_codecs.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strix::ds41::cuda {
namespace {

using namespace strix::ds41::dspark;

__device__ __forceinline__ float f16_device(std::uint16_t bits) { return __half2float(__ushort_as_half(bits)); }
// Wave-order reduction: every lane holds its ascending partial sum; butterfly d = 16..1.
__device__ __forceinline__ float butterfly(float v) {
    for (int d = 16; d != 0; d /= 2) v = v + __shfl_xor_sync(0xffffffffU, v, d, 32);
    return v;
}
__device__ __forceinline__ float entry_value_device(const std::uint8_t* entry, unsigned i) {
    return decode_e4m3(entry[i]) * scale_value(entry[head_dim + i / 32U]);
}

__global__ __launch_bounds__(256) void main_hidden_kernel(const float* l37, const float* l38, const float* l39, unsigned stride, float* out) {
    const unsigned i = blockIdx.x * 256U + threadIdx.x, r = blockIdx.y;
    if (i >= main_width) return;
    const unsigned l = i / hidden, c = i % hidden;
    const float* s = (l == 0U ? l37 : l == 1U ? l38 : l39) + static_cast<std::size_t>(r) * stride;
    out[static_cast<std::size_t>(r) * main_width + i] = (((s[c] + s[hidden + c]) + s[2U * hidden + c]) + s[3U * hidden + c]) * 0.25F;
}

// Chunked sum (chunk_sum): warp w of the block sums chunk w; the chunk sums are added in order.
__device__ __forceinline__ float block_chunk_sum(float lane_acc, float* partial) {
    const unsigned lane = threadIdx.x % 32U, wave = threadIdx.x / 32U, waves = blockDim.x / 32U;
    const float part = butterfly(lane_acc);
    if (lane == 0U) partial[wave] = part;
    __syncthreads();
    float total = partial[0];
    for (unsigned c = 1; c < waves; ++c) total = total + partial[c];
    __syncthreads();
    return total;
}

// One block per row, one warp per 640-value chunk of the row (width <= 640: one warp).
__global__ __launch_bounds__(1024) void rms_norm_kernel(const float* x, unsigned width, const float* weight, float* out) {
    __shared__ float partial[32];
    const unsigned lane = threadIdx.x % 32U, wave = threadIdx.x / 32U;
    const float* row = x + static_cast<std::size_t>(blockIdx.x) * width;
    const unsigned first = wave * sum_chunk, end = min(width, first + sum_chunk);
    float acc = 0.0F;
    for (unsigned i = first + lane; i < end; i += 32U) acc = acc + row[i] * row[i];
    const float rstd = rstd_of(block_chunk_sum(acc, partial), width, norm_eps);
    float* y = out + static_cast<std::size_t>(blockIdx.x) * width;
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) y[i] = (row[i] * rstd) * weight[i];
}

// blockIdx.x < 24: dot of fn row j with the row's stream; == 24: sum of squares. One warp per 640-value chunk.
__global__ __launch_bounds__(1024) void hc_dot_kernel(const float* streams, const std::uint16_t* fn, float* scratch) {
    __shared__ float partial[32];
    const unsigned lane = threadIdx.x % 32U, wave = threadIdx.x / 32U, j = blockIdx.x, r = blockIdx.y;
    const float* x = streams + static_cast<std::size_t>(r) * stream_width;
    const unsigned first = wave * sum_chunk, end = first + sum_chunk;
    float acc = 0.0F;
    if (j < mix_count) {
        const std::uint16_t* f = fn + static_cast<std::size_t>(j) * stream_width;
        for (unsigned i = first + lane; i < end; i += 32U) acc = acc + f16_device(f[i]) * x[i];
    } else {
        for (unsigned i = first + lane; i < end; i += 32U) acc = acc + x[i] * x[i];
    }
    const float total = block_chunk_sum(acc, partial);
    if (threadIdx.x == 0U) scratch[r * (mix_count + 1U) + j] = total;
}
__global__ void sinkhorn_kernel(const float* scratch, const float* scale, const float* base, unsigned rows, float* mixes) {
    const unsigned r = threadIdx.x;
    if (r >= rows) return;
    const float* raw = scratch + r * (mix_count + 1U);
    const float rstd = rstd_of(raw[mix_count], stream_width, norm_eps);
    float m[mix_count];
    for (unsigned j = 0; j < mix_count; ++j) m[j] = raw[j] * rstd;
    sinkhorn_core(m, scale, base, mixes + r * mix_count);
}

__global__ __launch_bounds__(256) void hc_pre_kernel(const float* streams, const float* coefficients, unsigned stride, float* out) {
    const unsigned i = blockIdx.x * 256U + threadIdx.x, r = blockIdx.y;
    if (i >= hidden) return;
    const float* x = streams + static_cast<std::size_t>(r) * stream_width;
    const float* p = coefficients + static_cast<std::size_t>(r) * stride;
    out[static_cast<std::size_t>(r) * hidden + i] =
        ((p[0] * x[i] + p[1] * x[hidden + i]) + p[2] * x[2U * hidden + i]) + p[3] * x[3U * hidden + i];
}
__global__ __launch_bounds__(256) void hc_post_kernel(const float* x, const float* residual, const float* mixes, float* out) {
    const unsigned i = blockIdx.x * 256U + threadIdx.x, r = blockIdx.y;
    if (i >= hidden) return;
    const float* m = mixes + static_cast<std::size_t>(r) * mix_count;
    const float* s = residual + static_cast<std::size_t>(r) * stream_width;
    const float* c = m + 2U * hc;
    const float xi = x[static_cast<std::size_t>(r) * hidden + i];
    for (unsigned k = 0; k < hc; ++k)
        out[static_cast<std::size_t>(r) * stream_width + k * hidden + i] =
            m[hc + k] * xi + (((c[0U * hc + k] * s[i] + c[1U * hc + k] * s[hidden + i]) + c[2U * hc + k] * s[2U * hidden + i]) +
                              c[3U * hc + k] * s[3U * hidden + i]);
}



constexpr unsigned max_keys = window + 8U;
// The parameters of a draft step that change from step to step, read by the kernels from device memory (written by the
// step's own copy from pinned memory), so one captured graph serves every step.
struct DraftParams {
    unsigned long long oldest;  // ring position of the first key
    unsigned ring_keys;         // ring keys of the step (then the block rows)
    unsigned keys;              // ring_keys + block rows
    unsigned extra;             // extra vocabulary rows in use
    unsigned pad[3];
};
// Decodes the keys of a block attention once (ring positions ascending, then the block rows) into FP32 rows of 512.
// Grid max_keys: blocks past the step's key count exit.
__global__ __launch_bounds__(256) void decode_keys_kernel(const std::uint8_t* ring, const DraftParams* prm, const std::uint8_t* block, float* keys) {
    const unsigned j = blockIdx.x, ring_keys = prm->ring_keys;
    if (j >= prm->keys) return;
    const unsigned long long oldest = prm->oldest;
    const std::uint8_t* k = j < ring_keys ? ring + ((oldest + j) % window) * entry_bytes : block + static_cast<std::size_t>(j - ring_keys) * entry_bytes;
    for (unsigned d = threadIdx.x; d < head_dim; d += 256U) keys[static_cast<std::size_t>(j) * head_dim + d] = entry_value_device(k, d);
}



// ---- MXFP4 routed experts (product_mxfp4: per 32-weight group float(dot of doubled E2M1 codes with the A8 codes)
// times (scale * delta), lane class l = groups l, l + 32, ... from 0 in ascending order, then the butterfly) ----
constexpr unsigned mx_block = 17;
constexpr unsigned max_entries = 8;  // entries of one expert per accumulator tile
// Four doubled E2M1 codes from the low nibbles of the four bytes of w (byte k -> int8 k): the magnitudes
// {0, 1, 2, 3, 4, 6, 8, 12} by one byte permute, then the bytes with the sign bit negated (fp4_e2m1_times_two).
__device__ __forceinline__ int e2m1x4_lo(std::uint32_t w) {
    const std::uint32_t sel = (w & 7U) | ((w >> 4U) & 0x70U) | ((w >> 8U) & 0x700U) | ((w >> 12U) & 0x7000U);
    const std::uint32_t mag = __byte_perm(0x03020100U, 0x0C080604U, sel);
    const std::uint32_t mask = ((w >> 3U) & 0x01010101U) * 0xFFU;
    return static_cast<int>((mag & ~mask) | (__vneg4(mag) & mask));
}
// Decoded MXFP4 block (32 doubled E2M1 codes as 8 packed int8x4 words + E8M0 half-scale).
// Decoded once per group and reused across all n routed entries sharing the expert row (100% bit-exact).
struct Mxfp4Block {
    int w[8];
    float scale;
};
__device__ __forceinline__ Mxfp4Block decode_mxfp4_block(const std::uint8_t* block) {
    Mxfp4Block b;
    b.scale = codec::e8m0_half(__ldg(block));
    std::uint32_t q[4];
#pragma unroll
    for (unsigned k = 0; k < 4U; ++k)
        q[k] = static_cast<std::uint32_t>(__ldg(block + 1U + 4U * k)) |
               (static_cast<std::uint32_t>(__ldg(block + 2U + 4U * k)) << 8U) |
               (static_cast<std::uint32_t>(__ldg(block + 3U + 4U * k)) << 16U) |
               (static_cast<std::uint32_t>(__ldg(block + 4U + 4U * k)) << 24U);
    b.w[0] = e2m1x4_lo(q[0]);
    b.w[1] = e2m1x4_lo(q[1]);
    b.w[2] = e2m1x4_lo(q[2]);
    b.w[3] = e2m1x4_lo(q[3]);
    b.w[4] = e2m1x4_lo(q[0] >> 4U);
    b.w[5] = e2m1x4_lo(q[1] >> 4U);
    b.w[6] = e2m1x4_lo(q[2] >> 4U);
    b.w[7] = e2m1x4_lo(q[3] >> 4U);
    return b;
}
// The integer dot of a decoded MXFP4 block with 32 A8 codes (16-byte aligned).
// Integer products are exact, so any order gives the declared int32 dot.
__device__ __forceinline__ int mxfp4_block_dot(const Mxfp4Block& b, const std::int8_t* x) {
    const int4 x0 = __ldg(reinterpret_cast<const int4*>(x));
    const int4 x1 = __ldg(reinterpret_cast<const int4*>(x) + 1);
    int dot = 0;
    dot = __dp4a(b.w[0], x0.x, dot);
    dot = __dp4a(b.w[1], x0.y, dot);
    dot = __dp4a(b.w[2], x0.z, dot);
    dot = __dp4a(b.w[3], x0.w, dot);
    dot = __dp4a(b.w[4], x1.x, dot);
    dot = __dp4a(b.w[5], x1.y, dot);
    dot = __dp4a(b.w[6], x1.z, dot);
    dot = __dp4a(b.w[7], x1.w, dot);
    return dot;
}

// gate_out / up_out [slot][inter] of every routed entry. Grid (inter / 8, union slots), one warp per output neuron;
// empty union slots exit (routes padded to rows * top_k).
// Routed-expert usage of a draft step (diagnostics): counts[ids[i]] += 1 for every (row, k) slot.
__global__ void route_count_kernel(const std::uint32_t* __restrict__ ids, std::uint32_t n, std::uint32_t* __restrict__ counts) {
    const std::uint32_t i = threadIdx.x;
    if (i < n) atomicAdd(counts + ids[i], 1U);
}

__global__ __launch_bounds__(256) void mxfp4_gate_up_kernel(const std::uint8_t* gate, const std::uint8_t* up, unsigned long long expert_bytes,
                                                            unsigned long long row_bytes, unsigned width, unsigned inter, MoeRoutes routes,
                                                            const std::int8_t* codes, const float* deltas, unsigned x_stride,
                                                            float* gate_out, float* up_out, const unsigned* remap) {
    const unsigned j = blockIdx.y;
    if (j >= routes.counts[0]) return;
    const unsigned lane = threadIdx.x % 32U, o = blockIdx.x * 8U + threadIdx.x / 32U;
    if (o >= inter) return;
    const unsigned begin = routes.begins[j], end = routes.begins[j + 1U];
    const unsigned e = remap ? remap[routes.experts[j]] : routes.experts[j], groups = width / 32U;
    const std::uint8_t* grow = gate + e * expert_bytes + static_cast<unsigned long long>(o) * row_bytes;
    const std::uint8_t* urow = up + e * expert_bytes + static_cast<unsigned long long>(o) * row_bytes;
    for (unsigned i0 = begin; i0 < end; i0 += max_entries) {
        const unsigned n = min(max_entries, end - i0);
        float ga[max_entries], ua[max_entries];
#pragma unroll
        for (unsigned k = 0; k < max_entries; ++k) { ga[k] = 0.0F; ua[k] = 0.0F; }
        for (unsigned g = lane; g < groups; g += 32U) {
            const Mxfp4Block gb = decode_mxfp4_block(grow + mx_block * g);
#pragma unroll
            for (unsigned k = 0; k < max_entries; ++k) {
                if (k >= n) break;
                const unsigned row = routes.rows[i0 + k];
                const std::int8_t* x = codes + static_cast<std::size_t>(row) * x_stride + 32U * g;
                const float delta = __ldg(deltas + static_cast<std::size_t>(row) * (x_stride / 32U) + g);
                const int dg = mxfp4_block_dot(gb, x);
                ga[k] = ga[k] + static_cast<float>(dg) * (gb.scale * delta);
            }
            const Mxfp4Block ub = decode_mxfp4_block(urow + mx_block * g);
#pragma unroll
            for (unsigned k = 0; k < max_entries; ++k) {
                if (k >= n) break;
                const unsigned row = routes.rows[i0 + k];
                const std::int8_t* x = codes + static_cast<std::size_t>(row) * x_stride + 32U * g;
                const float delta = __ldg(deltas + static_cast<std::size_t>(row) * (x_stride / 32U) + g);
                const int du = mxfp4_block_dot(ub, x);
                ua[k] = ua[k] + static_cast<float>(du) * (ub.scale * delta);
            }
        }
#pragma unroll
        for (unsigned k = 0; k < max_entries; ++k) {
            if (k >= n) break;
            const float gv = butterfly(ga[k]), uv = butterfly(ua[k]);
            if (lane == 0U) {
                const unsigned slot = routes.slots[i0 + k];
                gate_out[static_cast<std::size_t>(slot) * inter + o] = gv;
                up_out[static_cast<std::size_t>(slot) * inter + o] = uv;
            }
        }
    }
}
// raw[slot][hidden] = down rows . act[slot] (unweighted).
__global__ __launch_bounds__(256) void mxfp4_down_kernel(const std::uint8_t* down, unsigned long long expert_bytes, unsigned long long row_bytes,
                                                         unsigned width, unsigned outputs, MoeRoutes routes, const std::int8_t* codes,
                                                         const float* deltas, float* raw, const unsigned* remap) {
    const unsigned j = blockIdx.y;
    if (j >= routes.counts[0]) return;
    const unsigned lane = threadIdx.x % 32U, o = blockIdx.x * 8U + threadIdx.x / 32U;
    if (o >= outputs) return;
    const unsigned begin = routes.begins[j], end = routes.begins[j + 1U];
    const unsigned e = remap ? remap[routes.experts[j]] : routes.experts[j], groups = width / 32U;
    const std::uint8_t* drow = down + e * expert_bytes + static_cast<unsigned long long>(o) * row_bytes;
    for (unsigned i0 = begin; i0 < end; i0 += max_entries) {
        const unsigned n = min(max_entries, end - i0);
        float acc[max_entries];
#pragma unroll
        for (unsigned k = 0; k < max_entries; ++k) acc[k] = 0.0F;
        for (unsigned g = lane; g < groups; g += 32U) {
            const Mxfp4Block db = decode_mxfp4_block(drow + mx_block * g);
#pragma unroll
            for (unsigned k = 0; k < max_entries; ++k) {
                if (k >= n) break;
                const unsigned slot = routes.slots[i0 + k];
                const std::int8_t* x = codes + static_cast<std::size_t>(slot) * width + 32U * g;
                const int d = mxfp4_block_dot(db, x);
                acc[k] = acc[k] + static_cast<float>(d) * (db.scale * __ldg(deltas + static_cast<std::size_t>(slot) * groups + g));
            }
        }
#pragma unroll
        for (unsigned k = 0; k < max_entries; ++k) {
            if (k >= n) break;
            const float v = butterfly(acc[k]);
            if (lane == 0U) raw[static_cast<std::size_t>(routes.slots[i0 + k]) * outputs + o] = v;
        }
    }
}

// ---- head: the Markov chain, one pass over the Markov head per step fused with a partial argmax ----
struct HeadView {
    const float* logits_core;
    unsigned core;
    unsigned core_base;
    const float* logits_extra;
    unsigned extra_stride;          // row stride of logits_extra (the extra capacity)
    const DraftParams* prm;         // prm->extra: extra rows in use
    unsigned extra_base;
    const std::uint32_t* extra_ids;
    const std::uint16_t* embed;
    const std::uint16_t* head;
    std::uint32_t* tokens;
    float* markov;
    float* best_values;
    std::uint32_t* best_ids;
};
constexpr unsigned markov_blocks = 512;
__device__ __forceinline__ float head_logit(const HeadView& v, unsigned step, unsigned j) {
    return j < v.core ? v.logits_core[static_cast<unsigned long long>(step) * v.core + j]
                      : v.logits_extra[static_cast<unsigned long long>(step) * v.extra_stride + (j - v.core)];
}
__device__ __forceinline__ unsigned head_id(const HeadView& v, unsigned j) {
    return j < v.core ? v.core_base + j : v.extra_ids[v.extra_base + (j - v.core)];
}
__device__ __forceinline__ void unpack8(const uint4 q, float (&out)[8]) {
    const unsigned w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (unsigned k = 0; k < 4U; ++k) {
        out[2U * k] = f16_device(static_cast<std::uint16_t>(w[k] & 0xffffU));
        out[2U * k + 1U] = f16_device(static_cast<std::uint16_t>(w[k] >> 16U));
    }
}
template<bool export_scores = false>
__global__ __launch_bounds__(256) void markov_pass_kernel(HeadView v, unsigned step, float* scores = nullptr) {
    __shared__ float values[8];
    __shared__ unsigned ids[8];
    const unsigned lane = threadIdx.x % 32U, wave = threadIdx.x / 32U;
    const std::uint16_t* erow = v.embed + static_cast<unsigned long long>(v.tokens[step]) * markov_rank;
    float e[8];
    unpack8(reinterpret_cast<const uint4*>(erow)[lane], e);
    if (blockIdx.x == 0U && wave == 0U)
#pragma unroll
        for (unsigned k = 0; k < 8U; ++k) v.markov[static_cast<unsigned long long>(step) * markov_rank + 8U * lane + k] = e[k];
    float best = -__builtin_huge_valf();
    unsigned best_id = vocab;
    const unsigned size = v.core + v.prm->extra, waves = gridDim.x * 8U;
    for (unsigned j = blockIdx.x * 8U + wave; j < size; j += waves) {
        const unsigned id = head_id(v, j);
        float h[8];
        unpack8(reinterpret_cast<const uint4*>(v.head + static_cast<unsigned long long>(id) * markov_rank)[lane], h);
        float acc = 0.0F;
#pragma unroll
        for (unsigned k = 0; k < 8U; ++k) acc = acc + h[k] * e[k];
        acc = butterfly(acc);
        const float value = head_logit(v, step, j) + acc;
        if constexpr (export_scores) {
            if (lane == 0U) scores[j] = value;
        }
        if (better(value, id, best, best_id)) { best = value; best_id = id; }
    }
    if (lane == 0U) { values[wave] = best; ids[wave] = best_id; }
    __syncthreads();
    if (threadIdx.x == 0U) {
        for (unsigned w = 1; w < 8U; ++w)
            if (better(values[w], ids[w], best, best_id)) { best = values[w]; best_id = ids[w]; }
        v.best_values[blockIdx.x] = best;
        v.best_ids[blockIdx.x] = best_id;
    }
}
__global__ __launch_bounds__(markov_blocks) void markov_pick_kernel(HeadView v, unsigned step) {
    __shared__ float values[markov_blocks];
    __shared__ unsigned ids[markov_blocks];
    const unsigned t = threadIdx.x;
    values[t] = v.best_values[t];
    ids[t] = v.best_ids[t];
    __syncthreads();
    for (unsigned h = markov_blocks / 2U; h != 0U; h /= 2U) {
        if (t < h && better(values[t + h], ids[t + h], values[t], ids[t])) { values[t] = values[t + h]; ids[t] = ids[t + h]; }
        __syncthreads();
    }
    if (t == 0U) v.tokens[step + 1U] = ids[0];
}
// Gathers Q8_0 head rows of extra vocabulary ids into a packed table (rows first .. first + count).
// The shared block-drafter kernels (rotary, FP8 entries, block attention, embedding, confidence, this gather) with the
// CUDA hooks: the key count is read from DraftParams in device memory (one captured graph per step shape).
__device__ __forceinline__ float block_draft_xor(float v, int d) { return __shfl_xor_sync(0xffffffffU, v, d, 32); }
using BlockDraftKeys = const DraftParams*;
__device__ __forceinline__ unsigned block_draft_keys(BlockDraftKeys prm) { return prm->keys; }
#include "../../../spec/dspark/device/block_drafter_kernels.inc"

// The same Q8_0 rows from the tiled layout (Q8TiledBuffer::repack's inverse): block (group g, row r), lane k = code k.
// Row 16 t + m, group g: scale scales[(t G + g) 16 + m]; code k in lane 4 (m % 8) + k / 8, word (m >= 8) + 2 ((k % 8) / 4),
// byte k % 4 of the lane's 16 bytes.
__global__ __launch_bounds__(32) void gather_tiled_rows_kernel(Q8Tiled tiled, const std::uint32_t* ids, unsigned first, std::uint8_t* out) {
    const unsigned r = first + blockIdx.y, g = blockIdx.x, k = threadIdx.x, groups = tiled.width / 32U;
    const unsigned row = ids[r], t = row / 16U, m = row % 16U;
    const unsigned long long tg = static_cast<unsigned long long>(t) * groups + g;
    std::uint8_t* dst = out + static_cast<unsigned long long>(r) * groups * 34ULL + g * 34ULL;
    const unsigned lane = 4U * (m % 8U) + k / 8U, word = (m >= 8U ? 1U : 0U) + 2U * ((k % 8U) / 4U);
    dst[2U + k] = tiled.codes[(tg * 32ULL + lane) * 16ULL + word * 4ULL + (k % 4U)];
    if (k < 2U) {
        const std::uint16_t sc = tiled.scales[tg * 16ULL + m];
        dst[k] = static_cast<std::uint8_t>(k == 0U ? (sc & 0xffU) : (sc >> 8U));
    }
}

void launch_check(const char* what) { check(cudaGetLastError(), what, __FILE__, __LINE__); }

template <class T>
DeviceBuffer<T> upload_span(std::span<const T> s, ::strix::cuda::core::PinnedUploadRing& ring) {
    DeviceBuffer<T> b(s.size());
    if (!s.empty()) ring.upload_from_host(b.get(), s.data(), s.size() * sizeof(T));
    return b;
}

template<class... T>
std::size_t owned_bytes(const DeviceBuffer<T>&... buffers) noexcept {
    return ((buffers.size() * sizeof(T)) + ...);
}

// Upload consecutive Q8_0 row ranges into one temporary packed image. The
// shared repacker consumes it on the drafter stream before the scratch is freed.
Q8TiledBuffer tile_q8(const Q8WeightGrid& grid, ::strix::cuda::core::PinnedUploadRing& ring,
                      cudaStream_t st, std::span<const std::uint8_t> second = {}) {
    if (grid.bytes.size() != grid.outputs * grid.row_bytes() ||
        (!second.empty() && second.size() != grid.bytes.size()))
        throw std::invalid_argument("ds41 cuda dspark: Q8 row geometry");
    DeviceBuffer<std::uint8_t> packed(grid.bytes.size() + second.size());
    ring.upload_from_host(packed.get(), grid.bytes.data(), grid.bytes.size());
    if (!second.empty()) ring.upload_from_host(packed.get() + grid.bytes.size(), second.data(), second.size());
    ring.order_after(st);
    Q8TiledBuffer tiled;
    tiled.repack(packed.get(), grid.outputs * (second.empty() ? 1U : 2U), grid.width, st);
    STRIX_CUDA_CHECK(cudaStreamSynchronize(st));
    return tiled;
}

std::size_t tiled_bytes(const Q8TiledBuffer& w) noexcept {
    return owned_bytes(w.codes, w.scales);
}

struct DeviceStage {
    DeviceBuffer<std::uint16_t> hc_attn_fn, hc_ffn_fn;
    DeviceBuffer<float> hc_attn_scale, hc_attn_base, hc_ffn_scale, hc_ffn_base, attn_norm, ffn_norm, sinks, q_norm, kv_norm;
    Q8TiledBuffer q_a, q_b, kv, out_a, out_b;
    DeviceBuffer<float> router, bias, bias_image;
    DeviceBuffer<std::uint8_t> router_band;
    std::size_t router_pitch = 0;
    DeviceBuffer<std::uint8_t> routed_gate, routed_up, routed_down;
    std::uint64_t routed_gate_row = 0, routed_down_row = 0, routed_gate_expert = 0, routed_down_expert = 0;
    DeviceBuffer<std::uint32_t> remap;  // pruned stage: expert id -> compact index (empty: identity)
    std::uint32_t experts = max_experts;  // router rows of the stage (stage_experts: 128, or a pruned sidecar's count)
    Q8TiledBuffer shared_gate_up, shared_down;
    float limit = swiglu_limit;
    DeviceBuffer<std::uint8_t> ring;

    [[nodiscard]] std::size_t device_bytes() const noexcept {
        return owned_bytes(hc_attn_fn, hc_ffn_fn, hc_attn_scale, hc_attn_base, hc_ffn_scale, hc_ffn_base,
                           attn_norm, ffn_norm, sinks, q_norm, kv_norm, router, router_band, bias, bias_image, routed_gate, routed_up, routed_down,
                           remap, ring) +
               tiled_bytes(q_a) + tiled_bytes(q_b) + tiled_bytes(kv) + tiled_bytes(out_a) + tiled_bytes(out_b) +
               tiled_bytes(shared_gate_up) + tiled_bytes(shared_down);
    }
};

}  // namespace

struct CudaDrafter::Impl {
    std::uint32_t max_rows = 128;
    Stream stream;
    cudaStream_t st = nullptr;
    Q8TiledBuffer main_proj;
    DeviceBuffer<std::uint8_t> output_own;
    const std::uint8_t* output = nullptr;       // raw Q8_0 rows (null with a tiled head)
    std::uint64_t output_row_bytes = 0;
    Q8Tiled output_tiled{};                     // the head in the tiled layout (the target's, or the own copy tiled)
    Q8TiledBuffer output_tiled_own;
    DeviceBuffer<float> main_norm, final_norm, confidence;
    DeviceBuffer<std::uint16_t> transition_token_embedding, markov_head, token_embd_own;
    const std::uint16_t* token_embd = nullptr;
    DeviceStage stage[stages];
    DeviceBuffer<std::uint8_t> saved_rings;
    struct Frontier { std::uint64_t start, next; };
    std::vector<Frontier> frontiers;
    std::uint64_t next = 0, start = 0;  // ring positions [max(start, next - 128), next) hold appended rows
    // A8 scratch (the largest: max_rows x main_width).
    A8Buffer a8;
    // Append scratch.
    DeviceBuffer<float> x_main, proj, main_x, kv, kv_normed, rope_table;
    // Draft scratch starts at one block and grows on first use of a wider pass.
    DeviceBuffer<std::uint32_t> tokens{block_size + 1U};
    DeviceBuffer<float> streams{static_cast<std::size_t>(block_size) * stream_width}, streams2{static_cast<std::size_t>(block_size) * stream_width};
    DeviceBuffer<float> attn_mix{block_size * mix_count}, ffn_mix{block_size * mix_count}, pre_mix{block_size * mix_count},
        identity{block_size * mix_count};
    DeviceBuffer<float> mix_scratch{block_size * (mix_count + 1U)};
    DeviceBuffer<float> x{static_cast<std::size_t>(block_size) * hidden}, xn{static_cast<std::size_t>(block_size) * hidden};
    DeviceBuffer<float> qa{static_cast<std::size_t>(block_size) * q_rank}, qan{static_cast<std::size_t>(block_size) * q_rank};
    DeviceBuffer<float> q{static_cast<std::size_t>(block_size) * q_width}, o{static_cast<std::size_t>(block_size) * q_width};
    DeviceBuffer<float> low{static_cast<std::size_t>(block_size) * o_width}, y{static_cast<std::size_t>(block_size) * hidden};
    DeviceBuffer<std::uint8_t> block_entries{static_cast<std::size_t>(block_size) * entry_bytes};
    DeviceBuffer<float> key_scratch{static_cast<std::size_t>(max_keys) * head_dim};
    // MoE.
    DeviceBuffer<float> scores{static_cast<std::size_t>(block_size) * max_experts}, route_weights{block_size * top_k};
    DeviceBuffer<std::uint32_t> ids{block_size * top_k};
    DeviceBuffer<std::uint32_t> r_experts{block_size * top_k}, r_begins{block_size * top_k + 1U}, r_rows{block_size * top_k},
        r_slots{block_size * top_k}, r_order{block_size * top_k}, r_low{block_size}, r_counts{2};
    DeviceBuffer<float> gate_out{static_cast<std::size_t>(block_size) * top_k * inter}, up_out{static_cast<std::size_t>(block_size) * top_k * inter};
    A8Buffer act;
    DeviceBuffer<float> raw{static_cast<std::size_t>(block_size) * top_k * hidden}, shared_out{static_cast<std::size_t>(block_size) * hidden};
    DeviceBuffer<std::uint8_t> shared_ws;
    // Head and draft vocabulary.
    std::uint32_t extra_capacity = 8192;
    std::uint32_t core = vocab;
    std::vector<std::uint32_t> extra_host;
    std::vector<std::uint8_t> member = std::vector<std::uint8_t>(vocab, 0U);
    DeviceBuffer<std::uint32_t> extra_ids{8192};
    DeviceBuffer<std::uint8_t> extra_rows;
    // Allocating or freeing during sampled decode can fence a tier stream
    // waiting for this host thread. One score row serves every Markov step.
    DeviceBuffer<float> sampled_scores{vocab};
    DeviceBuffer<float> logits{static_cast<std::size_t>(block_size) * vocab}, logits_extra{static_cast<std::size_t>(block_size) * 8192};
    DeviceBuffer<float> markov{static_cast<std::size_t>(block_size) * markov_rank};
    DeviceBuffer<float> best_values{markov_blocks};
    DeviceBuffer<std::uint32_t> best_ids{markov_blocks};
    DeviceBuffer<float> confidence_out{block_size};
    // Pinned staging (rope rows, tokens, outputs) and the event that guards its reuse.
    float* rope_host = nullptr;
    std::uint32_t* tokens_host = nullptr;
    float* conf_host = nullptr;
    std::uint32_t* ids_stage = nullptr;
    std::uint32_t ids_stage_capacity = 0;
    cudaEvent_t ids_copied{};
    cudaEvent_t staged{}, ev_start{}, ev_end{}, producer_done{}, consumed{};
    static constexpr unsigned lanes = 8;
    unsigned capacity = 1;
    DeviceBuffer<DraftParams> params_dev{lanes};
    DraftParams* params_host = nullptr;
    // The draft step as one CUDA graph (STRIX_DS41_CUDA_DSPARK_GRAPH=0: eager launches), captured again when the
    // vocabulary geometry changes (core rows, extra capacity, extras present).
    bool use_graph = true;
    cudaGraphExec_t graph = nullptr;
    // Keep the source node alive for executable updates. The packed five-row
    // projection is one launch, even when the live vocabulary grows by one ID.
    using SourceGraph = std::unique_ptr<std::remove_pointer_t<cudaGraph_t>, decltype(&cudaGraphDestroy)>;
    SourceGraph graph_source{nullptr, cudaGraphDestroy};
    cudaGraphNode_t extra_node = nullptr;
    Q8A8View graph_extra{};
    std::uint32_t graph_core = 0, graph_capacity = 0, graph_rows = 0;
    // Zero entries denote absent lanes. Slot and depth determine every captured offset;
    // anchors, ring frontiers and rotary inputs are read from pinned staging on each replay.
    using Layout = std::array<std::uint64_t, lanes>;
    Layout graph_layout{};
    const std::uint8_t* graph_rings = nullptr;  // reserve_slots may relocate saved_rings
    bool graph_extras = false, graph_stats = false;
    bool route_stats = false;
    DeviceBuffer<std::uint32_t> route_counts;  // [stage][expert] when route_stats

    // Count the live owners, including member initializers and vocabulary growth.
    // Borrowed target tensors and buffers owned by other drafters never contribute.
    [[nodiscard]] std::size_t device_bytes() const noexcept {
        auto bytes = tiled_bytes(main_proj) + owned_bytes(output_own, output_tiled_own.codes, output_tiled_own.scales,
                                 main_norm, final_norm, confidence, transition_token_embedding, markov_head, token_embd_own,
                                 a8.codes, a8.deltas, a8.sums, x_main, proj, main_x, kv, kv_normed, rope_table,
                                 tokens, streams, streams2, attn_mix, ffn_mix, pre_mix, identity, mix_scratch,
                                 x, xn, qa, qan, q, o, low, y, block_entries, key_scratch, scores, route_weights,
                                 ids, r_experts, r_begins, r_rows, r_slots, r_order, r_low, r_counts, gate_out, up_out,
                                 act.codes, act.deltas, act.sums, raw, shared_out, shared_ws, extra_ids, extra_rows,
                                 sampled_scores, logits, logits_extra, markov, best_values, best_ids, confidence_out, params_dev, route_counts);
        for (const auto& layer : stage) bytes += layer.device_bytes();
        bytes += saved_rings.size();
        return bytes;
    }

    Impl(const Weights& w, const CudaDrafterOptions& opt) : max_rows(opt.max_append_rows), st(stream.get()) {
        ::strix::cuda::core::PinnedUploadRing ring(2U, ::strix::cuda::core::PinnedUploadRing::kDefaultSlotBytes);
        main_proj = tile_q8(w.main_proj, ring, st);
        if (opt.output_tiled.codes) {
            if (opt.output_tiled.rows != vocab || opt.output_tiled.width != hidden) throw std::invalid_argument("ds41 cuda dspark: tiled head geometry");
            output_tiled = opt.output_tiled;
        } else if (opt.output) {
            output = opt.output;
        } else {
            output_own = upload_span(w.output.bytes, ring);
            output = output_own.get();
            if (opt.tile_head) {
                ring.order_after(st);
                output_tiled_own.repack(output, vocab, hidden, st);
                STRIX_CUDA_CHECK(cudaStreamSynchronize(st));
                output_own = {};  // only the tiled copy stays
                output = nullptr;
                output_tiled = output_tiled_own.view();
            }
        }
        output_row_bytes = w.output.row_bytes();
        main_norm = upload_span(w.main_norm, ring);
        final_norm = upload_span(w.final_norm, ring);
        confidence = upload_span(w.confidence, ring);
        transition_token_embedding = upload_span(w.transition_token_embedding.bits, ring);
        markov_head = upload_span(w.markov_head.bits, ring);
        if (opt.token_embd) {
            token_embd = opt.token_embd;
        } else {
            token_embd_own = upload_span(w.token_embd.bits, ring);
            token_embd = token_embd_own.get();
        }
        for (std::uint32_t s = 0; s < stages; ++s) {
            const auto& h = w.stage[s];
            auto& d = stage[s];
            if (h.routed.gate_up_format != WeightFormat::mxfp4 || h.routed.down_format != WeightFormat::mxfp4 ||
                h.shared.gate_up_format != WeightFormat::q8_0 || h.shared.down_format != WeightFormat::q8_0 || h.routed.hidden != hidden ||
                h.routed.inter != inter)
                throw std::invalid_argument("ds41 cuda dspark: expected MXFP4 routed and Q8_0 shared experts");
            d.hc_attn_fn = upload_span(h.hc_attn_fn.bits, ring); d.hc_ffn_fn = upload_span(h.hc_ffn_fn.bits, ring);
            d.hc_attn_scale = upload_span(h.hc_attn_scale, ring); d.hc_attn_base = upload_span(h.hc_attn_base, ring);
            d.hc_ffn_scale = upload_span(h.hc_ffn_scale, ring); d.hc_ffn_base = upload_span(h.hc_ffn_base, ring);
            d.attn_norm = upload_span(h.attn_norm, ring); d.ffn_norm = upload_span(h.ffn_norm, ring); d.sinks = upload_span(h.sinks, ring);
            d.q_norm = upload_span(h.q_norm, ring); d.kv_norm = upload_span(h.kv_norm, ring);
            d.q_a = tile_q8(h.q_a, ring, st);
            d.q_b = tile_q8(h.q_b, ring, st);
            d.kv = tile_q8(h.kv, ring, st);
            d.out_a = tile_q8(h.out_a, ring, st);
            d.out_b = tile_q8(h.out_b, ring, st);
            d.experts = stage_experts(h);
            const auto band = ::strix::weight::bf16_band::pack_expanded(h.router, d.experts, hidden);
            if (band.bytes.empty()) d.router = upload_span(h.router, ring);
            else {
                d.router_band = upload_span(std::span<const std::uint8_t>(band.bytes), ring);
                d.router_pitch = band.plan.pitch;
            }
            const std::uint32_t experts = d.experts;
            d.routed_gate_row = h.routed.gate_row_bytes(); d.routed_down_row = h.routed.down_row_bytes();
            d.routed_gate_expert = d.routed_gate_row * inter; d.routed_down_expert = d.routed_down_row * hidden;
            if (s >= opt.keep.size() || opt.keep[s].empty()) {
                d.bias = upload_span(h.bias, ring); d.bias_image = upload_span(h.bias_image, ring);
                d.routed_gate = upload_span(h.routed.gate, ring); d.routed_up = upload_span(h.routed.up, ring); d.routed_down = upload_span(h.routed.down, ring);
            } else {  // pruned: compact the kept experts, a -1e30 selection bias for the others
                const auto& keep = opt.keep[s];
                std::vector<std::uint32_t> remap(experts, 0U);
                std::vector<std::uint8_t> kept(experts, 0U);
                if (keep.size() < top_k || keep.size() > experts) throw std::invalid_argument("ds41 cuda dspark: keep top_k..E experts per stage");
                for (std::uint32_t i = 0; i < keep.size(); ++i) {
                    if (keep[i] >= experts || kept[keep[i]]) throw std::invalid_argument("ds41 cuda dspark: keep ids distinct and < E (the stage's experts)");
                    kept[keep[i]] = 1U;
                    remap[keep[i]] = i;
                }
                const auto compact = [&](std::span<const std::uint8_t> all, std::uint64_t per) {
                    if (all.size() != per * experts) throw std::invalid_argument("ds41 cuda dspark: routed tensor size");
                    std::vector<std::uint8_t> v(per * keep.size());
                    for (std::uint32_t i = 0; i < keep.size(); ++i) std::memcpy(v.data() + i * per, all.data() + keep[i] * per, per);
                    return upload_span(std::span<const std::uint8_t>(v), ring);
                };
                d.routed_gate = compact(h.routed.gate, d.routed_gate_expert);
                d.routed_up = compact(h.routed.up, d.routed_gate_expert);
                d.routed_down = compact(h.routed.down, d.routed_down_expert);
                const auto masked = [&](std::span<const float> b) {
                    std::vector<float> v(b.begin(), b.end());
                    for (std::size_t e = 0; e < v.size() && e < experts; ++e)
                        if (!kept[e]) v[e] = -1.0e30F;  // never in the top_k (finite: no inf arithmetic in the router)
                    return upload_span(std::span<const float>(v), ring);
                };
                d.bias = masked(h.bias); d.bias_image = masked(h.bias_image);
                d.remap = upload_span(std::span<const std::uint32_t>(remap), ring);
            }
            if (h.shared.up.empty()) throw std::invalid_argument("ds41 cuda dspark: missing shared up");
            d.shared_gate_up = tile_q8({h.shared.gate, hidden, inter}, ring, st, h.shared.up);
            d.shared_down = tile_q8({h.shared.down, inter, hidden}, ring, st);
            d.limit = h.routed.limit;
            d.ring = DeviceBuffer<std::uint8_t>(static_cast<std::size_t>(window) * entry_bytes);
            STRIX_CUDA_CHECK(cudaMemsetAsync(d.ring.get(), 0, d.ring.size(), st));
        }
        a8.resize(std::max(max_rows, block_size), std::max(main_width, q_width));
        x_main.resize(static_cast<std::size_t>(max_rows) * main_width);
        proj.resize(static_cast<std::size_t>(max_rows) * hidden);
        main_x.resize(static_cast<std::size_t>(max_rows) * hidden);
        kv.resize(static_cast<std::size_t>(std::max(max_rows, block_size)) * head_dim);
        kv_normed.resize(static_cast<std::size_t>(std::max(max_rows, block_size)) * head_dim);
        rope_table.resize(static_cast<std::size_t>(std::max(max_rows, block_size)) * rope_dim);
        act.resize(block_size * top_k, inter);
        shared_ws.resize(shared_expert_workspace_bytes(block_size, inter));
        extra_rows.resize(static_cast<std::size_t>(extra_capacity) * output_row_bytes);
        std::vector<float> ident(block_size * mix_count, 0.0F);
        for (std::uint32_t r = 0; r < block_size; ++r) ident[r * mix_count] = 1.0F;
        ring.upload_from_host(identity.get(), ident.data(), ident.size() * sizeof(float));
        ring.order_after(st);
        STRIX_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&rope_host), static_cast<std::size_t>(std::max(max_rows, lanes * block_size)) * rope_dim * sizeof(float)));
        STRIX_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&tokens_host), lanes * (block_size + 1U) * sizeof(std::uint32_t)));
        STRIX_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&conf_host), lanes * block_size * sizeof(float)));
        STRIX_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&params_host), lanes * sizeof(DraftParams)));
        *params_host = DraftParams{};
        if (const char* g = ::strix::levers::raw("STRIX_DS41_CUDA_DSPARK_GRAPH"); g && g[0] == '0') use_graph = false;
        STRIX_CUDA_CHECK(cudaEventCreateWithFlags(&staged, cudaEventDisableTiming));
        STRIX_CUDA_CHECK(cudaEventCreateWithFlags(&ids_copied, cudaEventDisableTiming));
        STRIX_CUDA_CHECK(cudaEventCreateWithFlags(&producer_done, cudaEventDisableTiming));
        STRIX_CUDA_CHECK(cudaEventCreateWithFlags(&consumed, cudaEventDisableTiming));
        STRIX_CUDA_CHECK(cudaEventCreate(&ev_start));
        STRIX_CUDA_CHECK(cudaEventCreate(&ev_end));
        STRIX_CUDA_CHECK(cudaEventRecord(staged, st));
        STRIX_CUDA_CHECK(cudaStreamSynchronize(st));
    }
    ~Impl() {
        (void)cudaStreamSynchronize(st);
        if (rope_host) cudaFreeHost(rope_host);
        if (tokens_host) cudaFreeHost(tokens_host);
        if (conf_host) cudaFreeHost(conf_host);
        if (params_host) cudaFreeHost(params_host);
        if (graph) cudaGraphExecDestroy(graph);
        if (ids_stage) cudaFreeHost(ids_stage);
        cudaEventDestroy(staged);
        cudaEventDestroy(ids_copied);
        cudaEventDestroy(consumed);
        cudaEventDestroy(producer_done);
        cudaEventDestroy(ev_start);
        cudaEventDestroy(ev_end);
    }

    // The pinned staging buffers are rewritten only after the copies of the previous use completed.
    void prepare(unsigned lane, Frontier f, unsigned token) {
        const auto oldest = std::max<std::uint64_t>(f.next > window ? f.next - window : 0U, f.start);
        const auto keys = static_cast<unsigned>(f.next - oldest);
        params_host[lane] = {oldest, keys, keys + block_size, static_cast<unsigned>(extra_host.size()), {}};
        auto* ids_host = tokens_host + lane * (block_size + 1U);
        ids_host[0] = token;
        for (unsigned r = 0; r < block_size; ++r) {
            const auto row = rope_row(f.next + r);
            auto* dst = rope_host + (lane * block_size + r) * rope_dim;
            std::copy(row.c.begin(), row.c.end(), dst);
            std::copy(row.s.begin(), row.s.end(), dst + rope_dim / 2U);
            ids_host[r + 1] = r + 1 < block_size ? noise_token : 0U;
        }
    }

    // A graph retains device pointers. Retire it before growing shared serial/batch scratch.
    void grow(unsigned count) {
        if (count <= capacity) return;
        STRIX_CUDA_CHECK(cudaStreamSynchronize(st));
        if (graph) STRIX_CUDA_CHECK(cudaGraphExecDestroy(graph));
        graph = nullptr;
        graph_source.reset();
        extra_node = nullptr;
        const auto n = count * block_size;
        streams.resize(n * stream_width);
        streams2.resize(n * stream_width);
        for (auto* mix : {&attn_mix, &ffn_mix, &pre_mix, &identity}) mix->resize(n * mix_count);
        mix_scratch.resize(n * (mix_count + 1U));
        for (auto* buf : {&x, &xn, &y}) buf->resize(n * hidden);
        qa.resize(n * q_rank);
        qan.resize(n * q_rank);
        q.resize(n * q_width);
        o.resize(n * q_width);
        low.resize(n * o_width);
        block_entries.resize(n * entry_bytes);
        if (n > max_rows) {
            kv.resize(n * head_dim);
            kv_normed.resize(n * head_dim);
            rope_table.resize(n * rope_dim);
            a8.resize(n, std::max(main_width, q_width));
        }
        const unsigned entries = n * top_k;
        scores.resize(n * max_experts);
        route_weights.resize(entries);
        for (auto* buf : {&ids, &r_experts, &r_rows, &r_slots, &r_order}) buf->resize(entries);
        r_begins.resize(entries + 1U);
        r_low.resize(n);
        gate_out.resize(entries * inter);
        up_out.resize(entries * inter);
        act.resize(entries, inter);
        raw.resize(entries * hidden);
        shared_out.resize(n * hidden);
        shared_ws.resize(shared_expert_workspace_bytes(n, inter));
        tokens.resize(count * (block_size + 1U));
        confidence_out.resize(n);
        logits.resize(n * vocab);
        logits_extra.resize(n * extra_capacity);
        std::vector<float> ident(n * mix_count);
        for (unsigned r = 0; r < n; ++r) ident[r * mix_count] = 1;
        identity.upload(ident.data(), ident.size());
        capacity = count;
    }

    void wait_staging() { STRIX_CUDA_CHECK(cudaEventSynchronize(staged)); }
    void staged_mark() { STRIX_CUDA_CHECK(cudaEventRecord(staged, st)); }

    A8Rows quantize(const float* xin, std::uint32_t rows, std::uint32_t width) {
        A8Rows out = a8.view();
        out.rows = rows;
        out.width = width;
        out.stride = width;
        QuantizeA8View v;
        v.x = xin; v.rows = rows; v.width = width; v.out = out;
        enqueue_quantize_a8(v, st);
        return out;
    }
    // y[rows][outputs] = Q8_0 linear of x (A8 per row).
    void q8_linear(const Q8Tiled& w, const float* xin, std::uint32_t rows, float* out, cudaEvent_t release = nullptr) {
        Q8A8View v;
        v.tiled = w;
        v.count = w.rows;
        v.x = quantize(xin, rows, w.width);
        if (release) STRIX_CUDA_CHECK(cudaEventRecord(release, st));  // only quantize reads xin
        v.out = out;
        enqueue_q8_0_a8(v, st);
    }
    void upload_rope(std::uint64_t first, std::uint32_t rows) {
        wait_staging();
        for (std::uint32_t r = 0; r < rows; ++r) {
            const auto row = rope_row(first + r);
            std::copy(row.c.begin(), row.c.end(), rope_host + static_cast<std::size_t>(r) * rope_dim);
            std::copy(row.s.begin(), row.s.end(), rope_host + static_cast<std::size_t>(r) * rope_dim + rope_dim / 2U);
        }
        rope_table.upload_async(rope_host, static_cast<std::size_t>(rows) * rope_dim, st);
        staged_mark();
    }
    void rms(const float* xin, std::uint32_t rows, std::uint32_t width, const float* weight, float* out) {
        const unsigned waves = width <= sum_chunk ? 1U : width / sum_chunk;
        rms_norm_kernel<<<rows, 32U * waves, 0, st>>>(xin, width, weight, out);
        launch_check("dspark rms norm");
    }
    void hc_mixes(const float* s, std::uint32_t rows, const std::uint16_t* fn, const float* scale, const float* base, float* mixes) {
        hc_dot_kernel<<<dim3(mix_count + 1U, rows), 32U * (stream_width / sum_chunk), 0, st>>>(s, fn, mix_scratch.get());
        sinkhorn_kernel<<<1, rows, 0, st>>>(mix_scratch.get(), scale, base, rows, mixes);
        launch_check("dspark hc mixes");
    }
    void hc_pre(const float* s, std::uint32_t rows, const float* coefficients, float* out) {
        hc_pre_kernel<<<dim3((hidden + 255U) / 256U, rows), 256, 0, st>>>(s, coefficients, mix_count, out);
        launch_check("dspark hc pre");
    }
    void hc_post(const float* xin, const float* residual, std::uint32_t rows, const float* mixes, float* out) {
        hc_post_kernel<<<dim3((hidden + 255U) / 256U, rows), 256, 0, st>>>(xin, residual, mixes, out);
        launch_check("dspark hc post");
    }
    void rope(float* xin, std::uint32_t rows, std::uint32_t row_width, bool inverse) {
        rope_kernel<<<rows, 256, 0, st>>>(xin, row_width, head_dim, rope_table.get(), inverse);
        launch_check("dspark rope");
    }
    // kv entries of `rows` rows of xin (stage input) at positions first..: into the ring or `linear`.
    void kv_entries(DeviceStage& s, const float* xin, std::uint32_t rows, std::uint64_t first, std::uint8_t* linear) {
        q8_linear(s.kv.view(), xin, rows, kv.get());
        rms(kv.get(), rows, head_dim, s.kv_norm.get(), kv_normed.get());
        rope(kv_normed.get(), rows, head_dim, false);
        fp8_entries_kernel<<<dim3(head_dim / 32U, rows), 32, 0, st>>>(kv_normed.get(), linear ? linear : s.ring.get(), linear ? 0U : window,
                                                                      static_cast<unsigned long long>(linear ? 0U : first));
        launch_check("dspark fp8 entries");
    }
    void append_device(const float* mx, std::uint32_t rows) {
        upload_rope(next, rows);
        for (auto& s : stage) kv_entries(s, mx, rows, next, nullptr);
        next += rows;
    }
    void main_rows_device(const float* hidden_rows, std::uint32_t rows, cudaEvent_t release = nullptr) {
        q8_linear(main_proj.view(), hidden_rows, rows, proj.get(), release);
        rms(proj.get(), rows, hidden, main_norm.get(), main_x.get());
    }
    void append_from_device(const float* input, std::uint32_t rows, cudaStream_t producer, bool ordered) {
        if (!rows || rows > max_rows || !input || (ordered && !producer))
            throw std::invalid_argument("ds41 cuda dspark append geometry or producer");
        STRIX_CUDA_CHECK(cudaEventRecord(producer_done, producer));
        STRIX_CUDA_CHECK(cudaStreamWaitEvent(st, producer_done, 0));
        main_rows_device(input, rows, ordered ? consumed : nullptr);
        if (ordered) STRIX_CUDA_CHECK(cudaStreamWaitEvent(producer, consumed, 0));
        append_device(main_x.get(), rows);
        if (!ordered) {
            // Blocking callers can free the input or publish the state immediately.
            STRIX_CUDA_CHECK(cudaEventRecord(consumed, st));
            STRIX_CUDA_CHECK(cudaEventSynchronize(consumed));
        }
    }
    void moe(DeviceStage& s, const float* xin, float* out, unsigned rows) {
        RouterView rv;
        rv.x = xin; rv.rows = rows; rv.weight = {s.router.get(), s.experts, hidden}; rv.bias = s.bias.get(); rv.bias_image = s.bias_image.get();
        rv.band = s.router_band.get();
        rv.pitch = s.router_pitch;
        rv.top_k = top_k; rv.route_scale = route_scale; rv.scores = scores.get(); rv.ids = ids.get(); rv.weights = route_weights.get();
        enqueue_router(rv, st);
        if (route_stats) {
            route_count_kernel<<<1, rows * top_k, 0, st>>>(ids.get(), rows * top_k, route_counts.get() + static_cast<std::size_t>(&s - stage) * max_experts);
            launch_check("dspark route counts");
        }
        const A8Rows xa = quantize(xin, rows, hidden);
        // Shared expert (Q8_0).
        SharedExpertView sv;
        sv.gate_up_tiled = s.shared_gate_up.view();
        sv.down_tiled = s.shared_down.view();
        sv.limit = s.limit; sv.x = xa; sv.out = shared_out.get(); sv.workspace = shared_ws.get();
        enqueue_shared_expert(sv, st);
        // Routes of the window (union in ascending id, entries in ascending row; split = the stage's experts / 2).
        MoeRoutesView mr;
        mr.ids = ids.get(); mr.rows = rows; mr.top_k = top_k; mr.experts = s.experts; mr.split = s.experts / 2U;
        mr.out = MoeRoutes{r_experts.get(), r_begins.get(), r_rows.get(), r_slots.get(), r_order.get(), r_low.get(), r_counts.get()};
        enqueue_moe_routes(mr, st);
        mxfp4_gate_up_kernel<<<dim3(inter / 8U, rows * top_k), 256, 0, st>>>(
            s.routed_gate.get(), s.routed_up.get(), s.routed_gate_expert, s.routed_gate_row, hidden, inter, mr.out, xa.codes, xa.deltas, xa.stride,
            gate_out.get(), up_out.get(), s.remap.get());
        launch_check("dspark mxfp4 gate/up");
        SwigluA8View sw;
        sw.gate = gate_out.get(); sw.up = up_out.get(); sw.rows = rows * top_k; sw.inter = inter; sw.limit = s.limit; sw.a8 = act.view();
        enqueue_swiglu_a8(sw, st);
        mxfp4_down_kernel<<<dim3(hidden / 8U, rows * top_k), 256, 0, st>>>(s.routed_down.get(), s.routed_down_expert, s.routed_down_row, inter,
                                                                           hidden, mr.out, act.codes.get(), act.deltas.get(), raw.get(),
                                                                           s.remap.get());
        launch_check("dspark mxfp4 down");
        MoeCombineView c;
        c.raw = raw.get(); c.shared = shared_out.get(); c.weights = route_weights.get(); c.order = r_order.get(); c.low_counts = r_low.get();
        c.rows = rows; c.top_k = top_k; c.hidden = hidden; c.out = out;
        enqueue_moe_combine(c, st);
    }
    // Grouped output: per row and group g, A8 of o[g * 4096 ..] times rows g * 1024 .. of out_a, then out_b.
    void output_projection(DeviceStage& s, float* out, unsigned rows) {
        Q8A8View v;
        v.tiled = s.out_a.view();
        v.count = o_width;
        v.per_group = o_rank;
        v.width = o_group_width;
        A8Rows xa = quantize(o.get(), rows, q_width);  // groups of 32: the same codes as per-group rows of 4096
        xa.width = o_group_width;
        v.x = xa;
        v.out = low.get();
        enqueue_q8_0_a8(v, st);
        q8_linear(s.out_b.view(), low.get(), rows, out);
    }
    struct LocalRows { std::uint32_t core_count, extra_count; };
    [[nodiscard]] LocalRows local_rows() const { return {core, static_cast<std::uint32_t>(extra_host.size())}; }
    void reserve_extra(std::uint32_t needed) {
        if (needed <= extra_capacity) return;
        const std::uint32_t cap = needed + 16384U;
        DeviceBuffer<std::uint32_t> ids_new(cap);
        DeviceBuffer<std::uint8_t> rows_new(static_cast<std::size_t>(cap) * output_row_bytes);
        const auto have = static_cast<std::size_t>(extra_host.size());
        if (have) {
            STRIX_CUDA_CHECK(cudaMemcpyAsync(ids_new.get(), extra_ids.get(), have * 4U, cudaMemcpyDeviceToDevice, st));
            STRIX_CUDA_CHECK(cudaMemcpyAsync(rows_new.get(), extra_rows.get(), have * output_row_bytes, cudaMemcpyDeviceToDevice, st));
        }
        STRIX_CUDA_CHECK(cudaStreamSynchronize(st));
        extra_ids = std::move(ids_new);
        extra_rows = std::move(rows_new);
        logits_extra = DeviceBuffer<float>(static_cast<std::size_t>(capacity) * block_size * cap);
        extra_capacity = cap;
    }
    void push_extra(const std::vector<std::uint32_t>& fresh) {
        if (fresh.empty()) return;
        reserve_extra(static_cast<std::uint32_t>(extra_host.size() + fresh.size()));
        const auto first = static_cast<std::uint32_t>(extra_host.size());
        extra_host.insert(extra_host.end(), fresh.begin(), fresh.end());
        for (const auto id : fresh) member[id] = 1U;
        // Only the H2D reads the pinned IDs. Gathering weights and any later
        // work stay ordered on st without blocking the next host fill.
        if (ids_stage) STRIX_CUDA_CHECK(cudaEventSynchronize(ids_copied));
        if (fresh.size() > ids_stage_capacity) {
            if (ids_stage) STRIX_CUDA_CHECK(cudaFreeHost(ids_stage));
            ids_stage_capacity = static_cast<std::uint32_t>(fresh.size()) + 4096U;
            STRIX_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&ids_stage), ids_stage_capacity * sizeof(std::uint32_t)));
        }
        std::copy(fresh.begin(), fresh.end(), ids_stage);
        STRIX_CUDA_CHECK(cudaMemcpyAsync(extra_ids.get() + first, ids_stage, fresh.size() * 4U, cudaMemcpyHostToDevice, st));
        STRIX_CUDA_CHECK(cudaEventRecord(ids_copied, st));
        if (output_tiled.codes)
            gather_tiled_rows_kernel<<<dim3(output_tiled.width / 32U, static_cast<unsigned>(fresh.size())), 32, 0, st>>>(output_tiled, extra_ids.get(), first,
                                                                                                                 extra_rows.get());
        else
            gather_rows_kernel<<<dim3(8, static_cast<unsigned>(fresh.size())), 256, 0, st>>>(output, output_row_bytes, extra_ids.get(), first,
                                                                                            extra_rows.get());
        launch_check("dspark gather rows");
    }
    // Head logits of the vocabulary rows, then the Markov chain and the confidence.
    void head(const float* input, std::uint32_t rows, bool capturing) {
        const A8Rows xa = quantize(input, rows, hidden);
        const auto [cc, ec] = local_rows();
        if (cc != 0U) {
            Q8A8View v;
            if (output_tiled.codes) v.tiled = output_tiled;
            else v.weight = {output, vocab, hidden};
            v.first = 0; v.count = cc; v.x = xa; v.out = logits.get();
            enqueue_q8_0_a8(v, st);
        }
        if (ec != 0U) {
            Q8A8View v;
            v.weight = {extra_rows.get(), extra_capacity, hidden};
            v.count = ec; v.x = xa; v.out = logits_extra.get(); v.out_stride = extra_capacity;
            enqueue_q8_0_a8(v, st);
            if (capturing) {
                cudaStreamCaptureStatus status{};
                const cudaGraphNode_t* deps = nullptr;
                std::size_t n = 0;
#if CUDART_VERSION >= 13000
                STRIX_CUDA_CHECK(cudaStreamGetCaptureInfo(st, &status, nullptr, nullptr, &deps, nullptr, &n));
#else
                STRIX_CUDA_CHECK(cudaStreamGetCaptureInfo(st, &status, nullptr, nullptr, &deps, &n));
#endif
                extra_node = n == 1U ? deps[0] : nullptr;
                graph_extra = v;
            }
        }
    }
    void pick(unsigned lane, unsigned first, unsigned rows) {
        HeadView h{logits.get() + first * core, core, 0U, logits_extra.get() + first * extra_capacity,
                   extra_capacity, params_dev.get() + lane, 0U, extra_ids.get(), transition_token_embedding.get(),
                   markov_head.get(), tokens.get() + lane * (block_size + 1U), markov.get(), best_values.get(), best_ids.get()};
        for (std::uint32_t i = 0; i < rows; ++i) {
            markov_pass_kernel<false><<<markov_blocks, 256, 0, st>>>(h, i);
            markov_pick_kernel<<<1, markov_blocks, 0, st>>>(h, i);
        }
        launch_check("dspark markov");
        confidence_kernel<<<rows, 32, 0, st>>>(confidence.get(), x.get() + lane * block_size * hidden, markov.get(), confidence_out.get() + lane * block_size);
        launch_check("dspark confidence");
    }
};

CudaDrafter::CudaDrafter(const Weights& weights, const CudaDrafterOptions& options) : impl_(std::make_unique<Impl>(weights, options)) {}
CudaDrafter::~CudaDrafter() = default;
std::uint64_t CudaDrafter::next() const noexcept { return impl_->next; }
std::size_t CudaDrafter::device_bytes() const noexcept { return impl_->device_bytes(); }
cudaStream_t CudaDrafter::stream() const noexcept { return impl_->st; }

void CudaDrafter::set_vocabulary(const Vocab& vocabulary) {
    auto& m = *impl_;
    if (vocabulary.core > vocab || vocabulary.size() == 0U) throw std::invalid_argument("ds41 cuda dspark draft vocabulary");
    std::vector<std::uint8_t> seen(vocab, 0U);
    for (const auto id : vocabulary.extra) {
        if (id < vocabulary.core || id >= vocab || seen[id]) throw std::invalid_argument("ds41 cuda dspark draft vocabulary: bad extra id");
        seen[id] = 1U;
    }
    m.core = vocabulary.core;
    m.extra_host.clear();
    std::fill(m.member.begin(), m.member.end(), 0U);
    m.push_extra(vocabulary.extra);
}
Vocab CudaDrafter::vocabulary() const { return Vocab{impl_->core, impl_->extra_host}; }
std::size_t CudaDrafter::add_vocabulary(std::span<const std::uint32_t> ids) {
    auto& m = *impl_;
    std::vector<std::uint32_t> fresh;
    for (const auto id : ids)
        if (id < vocab && id >= m.core && !m.member[id]) {
            m.member[id] = 1U;
            fresh.push_back(id);
        }
    for (const auto id : fresh) m.member[id] = 0U;  // push_extra sets them again
    m.push_extra(fresh);
    return fresh.size();
}
void CudaDrafter::set_route_stats(bool on) {
    auto& m = *impl_;
    if (on && m.route_counts.size() == 0U) {
        m.route_counts.resize(std::size_t{stages} * max_experts);
        STRIX_CUDA_CHECK(cudaMemsetAsync(m.route_counts.get(), 0, m.route_counts.size() * sizeof(std::uint32_t), m.st));
    }
    m.route_stats = on;
}
std::vector<std::uint32_t> CudaDrafter::route_stats() const {
    STRIX_CUDA_CHECK(cudaStreamSynchronize(impl_->st));
    return impl_->route_counts.size() ? impl_->route_counts.download() : std::vector<std::uint32_t>{};
}
void CudaDrafter::clear_route_stats() {
    auto& m = *impl_;
    if (m.route_counts.size()) STRIX_CUDA_CHECK(cudaMemsetAsync(m.route_counts.get(), 0, m.route_counts.size() * sizeof(std::uint32_t), m.st));
}
void CudaDrafter::reset(std::uint64_t position) {
    STRIX_CUDA_CHECK(cudaStreamSynchronize(impl_->st));
    for (auto& s : impl_->stage) STRIX_CUDA_CHECK(cudaMemsetAsync(s.ring.get(), 0, s.ring.size(), impl_->st));
    STRIX_CUDA_CHECK(cudaStreamSynchronize(impl_->st));
    impl_->next = position;
    impl_->start = position;
}

void CudaDrafter::reserve_slots(unsigned count) {
    auto& m = *impl_;
    m.frontiers.resize(count);
    m.saved_rings.resize(count * stages * m.stage[0].ring.size());
}

void CudaDrafter::save_slot(unsigned slot) {
    auto& m = *impl_;
    m.frontiers.at(slot) = {m.start, m.next};
    const auto bytes = m.stage[0].ring.size();
    for (unsigned i = 0; i < stages; ++i)
        STRIX_CUDA_CHECK(cudaMemcpyAsync(m.saved_rings.get() + (slot * stages + i) * bytes,
            m.stage[i].ring.get(), bytes, cudaMemcpyDeviceToDevice, m.st));
}

void CudaDrafter::load_slot(unsigned slot) {
    auto& m = *impl_;
    const auto f = m.frontiers.at(slot);
    m.start = f.start;
    m.next = f.next;
    const auto bytes = m.stage[0].ring.size();
    for (unsigned i = 0; i < stages; ++i)
        STRIX_CUDA_CHECK(cudaMemcpyAsync(m.stage[i].ring.get(),
            m.saved_rings.get() + (slot * stages + i) * bytes, bytes, cudaMemcpyDeviceToDevice, m.st));
}

CudaDrafterState CudaDrafter::export_state() const {
    auto& m=*impl_; STRIX_CUDA_CHECK(cudaStreamSynchronize(m.st));
    CudaDrafterState s; s.start=m.start; s.next=m.next; s.vocabulary=vocabulary();
    for (const auto& stage:m.stage) s.rings.push_back(stage.ring.download());
    return s;
}
void CudaDrafter::import_state(const CudaDrafterState& s) {
    auto& m=*impl_;
    if(s.start>s.next || s.rings.size()!=stages || s.vocabulary.core>vocab || s.vocabulary.size()==0)
        throw std::invalid_argument("ds41 cuda drafter state geometry");
    std::vector<bool> seen(vocab);
    for(auto id:s.vocabulary.extra) {
        if(id<s.vocabulary.core || id>=vocab || seen[id]) throw std::invalid_argument("ds41 cuda drafter vocabulary");
        seen[id]=true;
    }
    for(unsigned i=0;i<stages;++i)
        if(s.rings[i].size()!=m.stage[i].ring.size()) throw std::invalid_argument("ds41 cuda drafter ring bytes");
    STRIX_CUDA_CHECK(cudaStreamSynchronize(m.st));
    set_vocabulary(s.vocabulary);
    for(unsigned i=0;i<stages;++i)
        STRIX_CUDA_CHECK(cudaMemcpyAsync(m.stage[i].ring.get(),s.rings[i].data(),s.rings[i].size(),cudaMemcpyHostToDevice,m.st));
    STRIX_CUDA_CHECK(cudaStreamSynchronize(m.st));
    m.start=s.start; m.next=s.next;
}

std::vector<std::uint8_t> CudaDrafter::ring(std::uint32_t s) const {
    STRIX_CUDA_CHECK(cudaStreamSynchronize(impl_->st));
    return impl_->stage[s].ring.download();
}

std::vector<float> CudaDrafter::main_rows(std::span<const float> main_hidden, std::uint32_t rows) {
    auto& m = *impl_;
    if (rows == 0U || rows > m.max_rows || main_hidden.size() != static_cast<std::size_t>(rows) * main_width)
        throw std::invalid_argument("ds41 cuda dspark main rows geometry");
    STRIX_CUDA_CHECK(cudaStreamSynchronize(m.st));
    m.x_main.upload(main_hidden.data(), main_hidden.size());
    m.main_rows_device(m.x_main.get(), rows);
    STRIX_CUDA_CHECK(cudaStreamSynchronize(m.st));
    return m.main_x.download(static_cast<std::size_t>(rows) * hidden);
}
void CudaDrafter::append(std::span<const float> main_x, std::uint32_t rows) {
    auto& m = *impl_;
    if (rows == 0U || rows > m.max_rows || main_x.size() != static_cast<std::size_t>(rows) * hidden)
        throw std::invalid_argument("ds41 cuda dspark append geometry");
    STRIX_CUDA_CHECK(cudaStreamSynchronize(m.st));
    m.main_x.upload(main_x.data(), main_x.size());
    m.append_device(m.main_x.get(), rows);
    STRIX_CUDA_CHECK(cudaStreamSynchronize(m.st));
}
void CudaDrafter::append_hidden(std::span<const float> main_hidden, std::uint32_t rows) {
    auto& m = *impl_;
    if (rows == 0U || rows > m.max_rows || main_hidden.size() != static_cast<std::size_t>(rows) * main_width)
        throw std::invalid_argument("ds41 cuda dspark append geometry");
    STRIX_CUDA_CHECK(cudaStreamSynchronize(m.st));
    m.x_main.upload(main_hidden.data(), main_hidden.size());
    m.main_rows_device(m.x_main.get(), rows);
    m.append_device(m.main_x.get(), rows);
    STRIX_CUDA_CHECK(cudaStreamSynchronize(m.st));
}
void CudaDrafter::append_hidden_device(const float* main_hidden, std::uint32_t rows, cudaStream_t producer) {
    impl_->append_from_device(main_hidden, rows, producer, false);
}
void CudaDrafter::enqueue_hidden_device(const float* main_hidden, std::uint32_t rows, cudaStream_t producer) {
    impl_->append_from_device(main_hidden, rows, producer, true);
}

Draft CudaDrafter::draft(std::uint32_t token, bool keep_logits, CudaDraftTimes* times, std::uint32_t head_rows) {
    if (!head_rows || head_rows > block_size || (keep_logits && head_rows != block_size))
        throw std::invalid_argument("dspark output head rows");
    using clock = std::chrono::steady_clock;
    auto& m = *impl_;
    constexpr std::uint32_t rows = block_size;
    if (token >= vocab) throw std::invalid_argument("ds41 cuda dspark draft token");
    const auto start = clock::now();
    m.wait_staging();
    m.prepare(0, {m.start, m.next}, token);
    Draft out;
    if (times) STRIX_CUDA_CHECK(cudaEventRecord(m.ev_start, m.st));
    launch_step(m, keep_logits, out, head_rows);
    if (times) STRIX_CUDA_CHECK(cudaEventRecord(m.ev_end, m.st));
    m.staged_mark();
    m.wait_staging();  // the CPU needs tokens and confidence before verification
    std::copy(m.tokens_host, m.tokens_host + head_rows + 1U, out.tokens.begin());
    std::copy(m.conf_host, m.conf_host + head_rows, out.confidence.begin());
    const auto local = m.local_rows();
    std::fill_n(out.candidates.begin(), head_rows, local.core_count + local.extra_count);
    if (keep_logits) {
        const auto cc = local.core_count, ec = local.extra_count, size = cc + ec;
        out.logits.resize(static_cast<std::size_t>(rows) * size);
        const auto pitch = size * sizeof(float);
        if (cc) STRIX_CUDA_CHECK(cudaMemcpy2D(out.logits.data(), pitch, m.logits.get(), cc * sizeof(float),
                                             cc * sizeof(float), rows, cudaMemcpyDeviceToHost));
        if (ec) STRIX_CUDA_CHECK(cudaMemcpy2D(out.logits.data() + cc, pitch, m.logits_extra.get(), m.extra_capacity * sizeof(float),
                                             ec * sizeof(float), rows, cudaMemcpyDeviceToHost));
        out.head_in = m.x.download(static_cast<std::size_t>(rows) * hidden);
        out.markov = m.markov.download();
    }
    if (times) {
        STRIX_CUDA_CHECK(cudaEventElapsedTime(&times->device_ms, m.ev_start, m.ev_end));
        times->head_weight_bytes = (std::uint64_t(local.core_count) + local.extra_count) * m.output_row_bytes;
        times->wall_ms = std::chrono::duration<double, std::milli>(clock::now() - start).count();
    }
    return out;
}

void CudaDrafter::launch_step(Impl& m, bool keep_logits, Draft& out, std::uint32_t head_rows, const batch::Pass* pass) {
    const bool graphed = m.use_graph && !keep_logits;
    if (graphed) {
        const auto capture = [&](auto enqueue) {
            cudaGraph_t g = nullptr;
            STRIX_CUDA_CHECK(cudaStreamBeginCapture(m.st, cudaStreamCaptureModeThreadLocal));
            try {
                enqueue();
            } catch (...) {
                (void)cudaStreamEndCapture(m.st, &g);
                if (g) (void)cudaGraphDestroy(g);
                throw;
            }
            STRIX_CUDA_CHECK(cudaStreamEndCapture(m.st, &g));
            return Impl::SourceGraph(g, cudaGraphDestroy);
        };
        Impl::Layout layout{};
        if (pass) {
            for (const auto& lane : pass->lanes)
                layout[lane.row0 / block_size] = (std::uint64_t{lane.sequence} << 32) | lane.depth;
        }
        const auto ec = m.params_host->extra;
        const bool extras = ec != 0U;
        const auto* rings = pass ? m.saved_rings.get() : nullptr;
        bool rebuild = !m.graph || m.graph_layout != layout || m.graph_rings != rings || m.graph_rows != head_rows ||
                       m.graph_core != m.core || m.graph_capacity != m.extra_capacity ||
                       m.graph_extras != extras || m.graph_stats != m.route_stats;
        if (!rebuild && extras && m.graph_extra.count != ec) {
            // Ask the shared launcher for the new grid and arguments, without
            // depending on its kernel ABI or recapturing the three draft stages.
            auto view = m.graph_extra;
            view.count = ec;
            auto patch = capture([&] { enqueue_q8_0_a8(view, m.st); });
            std::size_t n = 0;
            STRIX_CUDA_CHECK(cudaGraphGetNodes(patch.get(), nullptr, &n));
            rebuild = !m.extra_node || n != 1U;
            if (!rebuild) {
                cudaGraphNode_t node = nullptr;
                cudaKernelNodeParams args{};
                STRIX_CUDA_CHECK(cudaGraphGetNodes(patch.get(), &node, &n));
                STRIX_CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &args));
                STRIX_CUDA_CHECK(cudaGraphExecKernelNodeSetParams(m.graph, m.extra_node, &args));
                m.graph_extra = view;
            }
        }
        if (rebuild) {
            if (m.graph) STRIX_CUDA_CHECK(cudaGraphExecDestroy(m.graph));
            m.graph = nullptr;
            m.graph_source.reset();
            m.extra_node = nullptr;
            auto g = capture([&] { enqueue_draft_step(m, false, out, head_rows, pass); });
            STRIX_CUDA_CHECK(::strix::device::native::instantiate_segment_graph(&m.graph, g.get(), 0));
            if (m.extra_node) m.graph_source = std::move(g);
            m.graph_layout = layout;
            m.graph_rings = rings;
            m.graph_rows = head_rows;
            m.graph_core = m.core;
            m.graph_capacity = m.extra_capacity;
            m.graph_extras = extras;
            m.graph_stats = m.route_stats;
        }
        STRIX_CUDA_CHECK(cudaGraphLaunch(m.graph, m.st));
    } else {
        enqueue_draft_step(m, keep_logits, out, head_rows, pass);
    }
}

void CudaDrafter::sample_markov(unsigned anchor, unsigned depth, CudaDraftTimes* times, const SampleRow& select) {
    auto& m = *impl_;
    // Reuse the normal forward and its resident pre-bias logits. The sampled
    // pass replaces every predecessor before scoring its successor.
    (void)draft(anchor, false, times, depth);
    const auto vocabulary_rows = vocabulary();
    std::vector<unsigned> ids(vocabulary_rows.size());
    for (unsigned j = 0; j < ids.size(); ++j) ids[j] = vocabulary_rows.id(j);
    auto& scores = m.sampled_scores;
    std::vector<float> host(ids.size());
    HeadView h{m.logits.get(), m.core, 0U, m.logits_extra.get(), m.extra_capacity, m.params_dev.get(),
               0U, m.extra_ids.get(), m.transition_token_embedding.get(), m.markov_head.get(),
               m.tokens.get(), m.markov.get(), m.best_values.get(), m.best_ids.get()};
    for (unsigned i = 0; i < depth; ++i) {
        STRIX_CUDA_CHECK(cudaMemcpyAsync(m.tokens.get()+i, &anchor, sizeof(anchor), cudaMemcpyHostToDevice, m.st));
        markov_pass_kernel<true><<<markov_blocks, 256, 0, m.st>>>(h, i, scores.get());
        launch_check("sampled Markov scores");
        STRIX_CUDA_CHECK(cudaMemcpyAsync(host.data(), scores.get(), host.size()*sizeof(float), cudaMemcpyDeviceToHost, m.st));
        STRIX_CUDA_CHECK(cudaStreamSynchronize(m.st));
        anchor = select(host, ids);
        if (anchor == vocab) break;
        if (anchor > vocab) throw std::invalid_argument("invalid sampled DSpark token");
    }
}

std::vector<Draft> CudaDrafter::draft_batch(std::span<const DraftRequest> requests) {
    auto& m = *impl_;
    std::vector<batch::LaneRequest> lanes;
    for (const auto& r : requests) {
        if (r.sequence >= m.frontiers.size() || r.token >= vocab) throw std::invalid_argument("dspark batch slot/token");
        lanes.push_back({r.sequence, r.depth, m.core, static_cast<unsigned>(m.extra_host.size())});
    }
    batch::Config config;
    config.one_pass = true;
    batch::Eligibility eligible;
    eligible.capacity = Impl::lanes;
    const auto schedule = batch::plan(lanes, config, eligible);
    std::vector<Draft> result(requests.size());
    const auto single = [&](unsigned index) {
        const auto& r = requests[index];
        load_slot(r.sequence);
        result[index] = draft(r.token, false, nullptr, r.depth);
    };
    if (!schedule.batched) {
        for (unsigned i = 0; i < requests.size(); ++i) single(i);
        return result;
    }
    for (const auto& pass : schedule.passes) {
        if (pass.single()) {
            single(pass.lanes.front().request);
            continue;
        }
        m.wait_staging();
        m.grow(static_cast<unsigned>(pass.lanes.size()));
        for (const auto& lane : pass.lanes)
            m.prepare(lane.row0 / block_size, m.frontiers[lane.sequence], requests[lane.request].token);
        Draft unused;
        launch_step(m, false, unused, 0, &pass);
        m.staged_mark();
        m.wait_staging();
        for (const auto& lane : pass.lanes) {
            auto& out = result[lane.request];
            std::copy_n(m.tokens_host + (lane.row0 / block_size) * (block_size + 1U), lane.depth + 1U, out.tokens.begin());
            std::copy_n(m.conf_host + lane.row0, lane.depth, out.confidence.begin());
            std::fill_n(out.candidates.begin(), lane.depth, m.core + lane.extras);
        }
    }
    return result;
}

// Everything a draft step enqueues on the drafter's stream (capturable: no host synchronisation; the host parameters
// come from the pinned buffers through the step's own copies). keep_logits (eager only) downloads every stage's streams.
void CudaDrafter::enqueue_draft_step(Impl& m, bool keep_logits, Draft& out, std::uint32_t head_rows, const batch::Pass* pass) {
    const unsigned rows = pass ? pass->rows : block_size;
    const unsigned count = rows / block_size;
    m.rope_table.upload_async(m.rope_host, static_cast<std::size_t>(rows) * rope_dim, m.st);
    STRIX_CUDA_CHECK(cudaMemcpyAsync(m.params_dev.get(), m.params_host, count * sizeof(DraftParams), cudaMemcpyHostToDevice, m.st));
    m.tokens.upload_async(m.tokens_host, count * (block_size + 1U), m.st);
    for (unsigned i = 0; i < count; ++i)
        embed_block_kernel<<<dim3((hidden + 255U) / 256U, block_size), 256, 0, m.st>>>(
            m.token_embd, m.tokens.get() + i * (block_size + 1U), m.streams.get() + i * block_size * stream_width);
    launch_check("dspark embed");
    const float* pre = m.identity.get();
    for (std::uint32_t si = 0; si < stages; ++si) {
        auto& s = m.stage[si];
        m.hc_mixes(m.streams.get(), rows, s.hc_attn_fn.get(), s.hc_attn_scale.get(), s.hc_attn_base.get(), m.attn_mix.get());
        m.hc_pre(m.streams.get(), rows, pre, m.x.get());
        m.rms(m.x.get(), rows, hidden, s.attn_norm.get(), m.xn.get());
        m.q8_linear(s.q_a.view(), m.xn.get(), rows, m.qa.get());
        m.rms(m.qa.get(), rows, q_rank, s.q_norm.get(), m.qan.get());
        m.q8_linear(s.q_b.view(), m.qan.get(), rows, m.q.get());
        m.rope(m.q.get(), rows, q_width, false);
        m.kv_entries(s, m.xn.get(), rows, 0U, m.block_entries.get());
        for (unsigned i = 0; i < count; ++i) {
            const auto row = i * block_size;
            const auto* ring = pass ? m.saved_rings.get() + (pass->lanes[i].sequence * stages + si) * s.ring.size() : s.ring.get();
            decode_keys_kernel<<<max_keys, 256, 0, m.st>>>(ring, m.params_dev.get() + i,
                m.block_entries.get() + row * entry_bytes, m.key_scratch.get());
            block_attention_kernel<<<dim3(heads, block_size), 256, 0, m.st>>>(m.q.get() + row * q_width,
                m.key_scratch.get(), m.params_dev.get() + i, s.sinks.get(), m.o.get() + row * q_width);
        }
        launch_check("dspark block attention");
        m.rope(m.o.get(), rows, q_width, true);
        m.output_projection(s, m.y.get(), rows);
        m.hc_post(m.y.get(), m.streams.get(), rows, m.attn_mix.get(), m.streams2.get());
        // Alternate the FFN coefficient buffers. The next attention (or
        // the head) reads the previous stage's result directly.
        float* ffn = (si & 1U) ? m.pre_mix.get() : m.ffn_mix.get();
        m.hc_mixes(m.streams2.get(), rows, s.hc_ffn_fn.get(), s.hc_ffn_scale.get(), s.hc_ffn_base.get(), ffn);
        m.hc_pre(m.streams2.get(), rows, m.attn_mix.get(), m.x.get());
        m.rms(m.x.get(), rows, hidden, s.ffn_norm.get(), m.xn.get());
        // A single union across lanes. The MXFP4 kernels tile each expert's entries in groups of eight.
        m.moe(s, m.xn.get(), m.y.get(), rows);
        m.hc_post(m.y.get(), m.streams2.get(), rows, ffn, m.streams.get());
        pre = ffn;
        if (keep_logits) {
            STRIX_CUDA_CHECK(cudaStreamSynchronize(m.st));
            out.stage_out[si] = m.streams.download(block_size * stream_width);
        }
    }
    // Head: hc_pre with the last stage's FFN pre coefficients, final norm, target output head, Markov chain.
    m.hc_pre(m.streams.get(), rows, pre, m.x.get());
    m.rms(m.x.get(), rows, hidden, m.final_norm.get(), m.xn.get());
    if (pass) {
        // All saved slots use the same head. Pack only requested prefixes, reusing dead projection scratch.
        for (const auto& lane : pass->lanes)
            STRIX_CUDA_CHECK(cudaMemcpyAsync(m.y.get() + lane.head_row0 * hidden, m.xn.get() + lane.row0 * hidden,
                lane.depth * hidden * sizeof(float), cudaMemcpyDeviceToDevice, m.st));
        m.head(m.y.get(), pass->head_rows, m.use_graph);
        for (unsigned i = 0; i < count; ++i)
            m.pick(i, pass->lanes[i].head_row0, pass->lanes[i].depth);
    } else {
        m.head(m.xn.get(), head_rows, m.use_graph && !keep_logits);
        m.pick(0, 0, head_rows);
    }
    STRIX_CUDA_CHECK(cudaMemcpyAsync(m.tokens_host, m.tokens.get(), (pass ? count * (block_size + 1U) : head_rows + 1U) * sizeof(std::uint32_t), cudaMemcpyDeviceToHost, m.st));
    STRIX_CUDA_CHECK(cudaMemcpyAsync(m.conf_host, m.confidence_out.get(), (pass ? rows : head_rows) * sizeof(float), cudaMemcpyDeviceToHost, m.st));
}

}  // namespace strix::ds41::cuda
