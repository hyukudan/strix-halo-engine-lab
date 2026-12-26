// Shared CUDA (sm_120a / sm_89 / sm_86) MLA, Compressed Group Indexer, Q8_0 GEMV, and Router kernels.
// Compiled with --fmad=false --prec-div=true --prec-sqrt=true --ftz=false for declared-arithmetic parity,
// with explicit __fmaf_rn inside bandwidth-bound inner dot loops where appropriate.

#include "mla_ops.cuh"
#include "norms/bf16_halving.cuh"

#include <type_traits>

#include "dense/a8_helpers.cuh"
#include "dense/q8_a8_packed.cuh"
#include "launch_smem.hpp"
#include "ops/glu/glu.hpp"
#include "ops/norm/norm.hpp"
#include "ops/norm/row_reduction.hpp"
#include "ptx.cuh"
#include "route_pick_ordered.cuh"
#include "strix/attn/group_indexer.hpp"
#include "strix/env_flags.hpp"
#include "strix/numeric/declared.hpp"
#include "strix/weight/formats/ieee_half.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strix::cuda::core::mla_ops {
namespace {

constexpr std::uint32_t kFullMask = 0xFFFFFFFFU;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, d, 32));
    }
    return v;
}

__device__ __forceinline__ float bf16_u16_to_f32(std::uint16_t h) {
    return __uint_as_float(static_cast<std::uint32_t>(h) << 16U);
}

__device__ __forceinline__ std::uint16_t f32_to_bf16_u16(float x) {
    const float r = ::strix::numeric::round_to_bf16(x);
    return static_cast<std::uint16_t>(__float_as_uint(r) >> 16U);
}

// ---- 1. Broadcast embedding to 4-stream residual -------------------------------------------------------------------

__global__ __launch_bounds__(256) void broadcast_4stream_kernel(
    const float* __restrict__ emb, float* __restrict__ stream_x,
    std::uint32_t rows, std::uint32_t hidden) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(rows) * hidden;
    if (idx >= total) return;
    const std::uint32_t r = static_cast<std::uint32_t>(idx / hidden);
    const std::uint32_t i = static_cast<std::uint32_t>(idx % hidden);
    const float v = ::strix::numeric::round_to_bf16(emb[idx]);
    float* dst = stream_x + static_cast<std::size_t>(r) * 4U * hidden + i;
    dst[0U * hidden] = v;
    dst[1U * hidden] = v;
    dst[2U * hidden] = v;
    dst[3U * hidden] = v;
}

// ---- 2. RMSNorm with BF16 double rounding (contiguous or strided) --------------------------------------------------

constexpr unsigned kRmsThreads = 256U;

__device__ __forceinline__ float row_inverse_rms(
    const float* xr, std::uint32_t width, float eps, float (&sums)[kRmsThreads]) {
    float a = 0.0F;
    for (std::uint32_t i = threadIdx.x; i < width; i += kRmsThreads) {
        const float v = xr[i];
        a = __fmaf_rn(v, v, a);
    }
    const float ss = ::strix::ops::norm::lds_halving_sum<kRmsThreads>(sums, a);
    return 1.0F / ::strix::numeric::declared_sqrt(ss / static_cast<float>(width) + eps);
}

template <bool StoreA8 = false>
__global__ __launch_bounds__(kRmsThreads) void rmsnorm_bf16_double_kernel(
    const float* __restrict__ x, std::uint32_t in_stride, const float* __restrict__ gain,
    float* __restrict__ y, std::uint32_t out_stride, std::uint32_t width, float eps,
    std::int8_t* __restrict__ a8_codes, float* __restrict__ a8_deltas, std::int32_t* __restrict__ a8_sums) {
    __shared__ float sums[kRmsThreads];
    const std::uint32_t r = blockIdx.x;
    const float* xr = x + static_cast<std::size_t>(r) * in_stride;
    float* yr = y ? (y + static_cast<std::size_t>(r) * out_stride) : nullptr;

    const float rr = row_inverse_rms(xr, width, eps, sums);
    const bool has_gain = (gain != nullptr);
    if constexpr (StoreA8) {
        const std::uint32_t warp = threadIdx.x >> 5U;
        const std::uint32_t lane = threadIdx.x & 31U;
        const std::uint32_t groups = width >> 5U;
        for (std::uint32_t g = warp; g < groups; g += (kRmsThreads >> 5U)) {
            const std::uint32_t i = g * 32U + lane;
            const float wi = has_gain ? gain[i] : 1.0F;
            const float val = ::strix::ops::norm::finish<::strix::ops::norm::OutputForm::bf16_double>(xr[i] * rr, wi, has_gain);
            if (yr != nullptr) yr[i] = val;
            dense::detail::store_a8_group(val, a8_codes, a8_deltas, a8_sums,
                                          static_cast<std::size_t>(r) * groups + g, lane);
        }
    } else {
        for (std::uint32_t i = threadIdx.x; i < width; i += kRmsThreads) {
            const float wi = has_gain ? gain[i] : 1.0F;
            yr[i] = ::strix::ops::norm::finish<::strix::ops::norm::OutputForm::bf16_double>(xr[i] * rr, wi, has_gain);
        }
    }
}

// ---- 3. Interleaved BF16 RoPE --------------------------------------------------------------------------------------

__device__ __forceinline__ float2 rotate_bf16(float a, float b, float c, float s) {
    const float ac = a * c;
    const float bs = b * s;
    const float as = a * s;
    const float bc = b * c;
    const float out0 = ::strix::numeric::round_to_bf16(ac - bs);
    const float out1 = ::strix::numeric::round_to_bf16(as + bc);
    return make_float2(out0, out1);
}

template<bool Rope>
__global__ __launch_bounds__(kRmsThreads) void norm_store_bf16_kernel(
    const float* x, const float* gain, std::uint16_t* dst, std::uint32_t width, float eps,
    std::uint32_t pairs, const float* cos_table, const float* sin_table,
    std::uint32_t pos0, std::uint32_t ring_slots, const std::uint32_t* d_pos0) {
    __shared__ float sums[kRmsThreads];
    const unsigned pos = (d_pos0 ? *d_pos0 : pos0) + blockIdx.x;
    const unsigned stride = width + 2U * pairs;
    const float* xr = x + static_cast<std::size_t>(blockIdx.x) * stride;
    auto* out = dst + static_cast<std::size_t>(ring_slots ? pos % ring_slots : pos) * stride;
    const float rr = row_inverse_rms(xr, width, eps, sums);
    for (unsigned i = threadIdx.x; i < width; i += kRmsThreads) {
        const float v = ::strix::ops::norm::finish<::strix::ops::norm::OutputForm::bf16_double>(
            xr[i] * rr, gain ? gain[i] : 1.0F, gain != nullptr);
        out[i] = f32_to_bf16_u16(v);
    }
    if constexpr (Rope) {
        for (unsigned i = threadIdx.x; i < pairs; i += kRmsThreads) {
            const auto t = static_cast<std::size_t>(pos) * pairs + i;
            const unsigned j = width + 2U * i;
            const auto v = rotate_bf16(xr[j], xr[j + 1U], cos_table[t], sin_table[t]);
            out[j] = f32_to_bf16_u16(v.x);
            out[j + 1U] = f32_to_bf16_u16(v.y);
        }
    }
}

__global__ __launch_bounds__(256) void rope_interleaved_bf16_kernel(
    float* __restrict__ x, std::uint32_t rows, std::uint32_t heads,
    std::uint32_t row_stride, std::uint32_t head_stride,
    std::uint32_t dim_offset, std::uint32_t pairs,
    const float* __restrict__ cos_table, const float* __restrict__ sin_table,
    std::uint32_t pos0_arg, const std::uint32_t* __restrict__ positions,
    const std::uint32_t* __restrict__ d_pos0,
    std::uint16_t* __restrict__ dst_bf16, std::uint32_t dst_row_stride,
    std::uint32_t dst_head_stride, std::uint32_t dst_dim_offset) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(rows) * heads * pairs;
    if (idx >= total) return;
    const std::uint32_t p = static_cast<std::uint32_t>(idx % pairs);
    const std::size_t rh = idx / pairs;
    const std::uint32_t h = static_cast<std::uint32_t>(rh % heads);
    const std::uint32_t r = static_cast<std::uint32_t>(rh / heads);
    const std::uint32_t pos0 = (d_pos0 != nullptr) ? *d_pos0 : pos0_arg;
    const std::uint32_t pos = positions ? positions[r] : (pos0 + r);
    const std::size_t t = static_cast<std::size_t>(pos) * pairs + p;
    const float c = cos_table[t];
    const float s = sin_table[t];
    float* ptr = x + static_cast<std::size_t>(r) * row_stride + static_cast<std::size_t>(h) * head_stride + dim_offset;
    const float a = ptr[2U * p];
    const float b = ptr[2U * p + 1U];
    const auto [out0, out1] = rotate_bf16(a, b, c, s);
    if (dst_bf16 != nullptr) {
        std::uint16_t* dptr = dst_bf16 + static_cast<std::size_t>(r) * dst_row_stride +
                              static_cast<std::size_t>(h) * dst_head_stride + dst_dim_offset + 2U * p;
        const std::uint32_t lo = __float_as_uint(out0) >> 16U;
        const std::uint32_t hi = __float_as_uint(out1) >> 16U;
        if ((reinterpret_cast<std::uintptr_t>(dptr) & 3U) == 0U) {
            *reinterpret_cast<std::uint32_t*>(dptr) = lo | (hi << 16U);
        } else {
            dptr[0] = static_cast<std::uint16_t>(lo);
            dptr[1] = static_cast<std::uint16_t>(hi);
        }
    } else {
        ptr[2U * p] = out0;
        ptr[2U * p + 1U] = out1;
    }
}

// ---- 4. Pointwise BF16 ops -----------------------------------------------------------------------------------------

__global__ __launch_bounds__(256) void bf16_round_bias_kernel(
    float* __restrict__ y, const float* __restrict__ bias,
    std::uint32_t rows, std::uint32_t cols) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(rows) * cols;
    if (idx >= total) return;
    float v = y[idx];
    if (bias != nullptr) v = v + bias[idx % cols];
    y[idx] = ::strix::numeric::round_to_bf16(v);
}

__global__ __launch_bounds__(256) void swiglu_bf16_kernel(
    const float* __restrict__ gate, const float* __restrict__ up,
    float* __restrict__ out, std::size_t count, float limit) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    out[idx] = ::strix::ops::glu::swiglu<::strix::ops::glu::DeclaredExp, ::strix::ops::glu::Round::bf16>(
        gate[idx], up[idx], limit);
}

__global__ __launch_bounds__(256) void swiglu_bf16_a8_kernel(
    const float* __restrict__ gate, const float* __restrict__ up,
    float* __restrict__ out, std::size_t groups, float limit,
    std::int8_t* __restrict__ a8_codes, float* __restrict__ a8_deltas, std::int32_t* __restrict__ a8_sums) {
    const std::size_t warp = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5U;
    const unsigned lane = threadIdx.x & 31U;
    if (warp >= groups) return;
    const std::size_t idx = warp * 32U + lane;
    const float val = ::strix::ops::glu::swiglu<::strix::ops::glu::DeclaredExp, ::strix::ops::glu::Round::bf16>(
        gate[idx], up[idx], limit);
    if (out != nullptr) out[idx] = val;
    dense::detail::store_a8_group(val, a8_codes, a8_deltas, a8_sums, warp, lane);
}

__global__ __launch_bounds__(256) void sigmoid_gate_bf16_kernel(
    const float* __restrict__ o, const float* __restrict__ gate,
    float* __restrict__ out, std::size_t count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    out[idx] = ::strix::ops::glu::sigmoid_gate<::strix::ops::glu::DeclaredExp, ::strix::ops::glu::Round::bf16>(
        o[idx], gate[idx]);
}

__global__ __launch_bounds__(256) void sigmoid_gate_bf16_a8_kernel(
    const float* __restrict__ o, const float* __restrict__ gate,
    float* __restrict__ out, std::size_t groups,
    std::int8_t* __restrict__ a8_codes, float* __restrict__ a8_deltas, std::int32_t* __restrict__ a8_sums) {
    const std::size_t warp = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5U;
    const unsigned lane = threadIdx.x & 31U;
    if (warp >= groups) return;
    const std::size_t idx = warp * 32U + lane;
    const float val = ::strix::ops::glu::sigmoid_gate<::strix::ops::glu::DeclaredExp, ::strix::ops::glu::Round::bf16>(
        o[idx], gate[idx]);
    if (out != nullptr) out[idx] = val;
    dense::detail::store_a8_group(val, a8_codes, a8_deltas, a8_sums, warp, lane);
}

__global__ __launch_bounds__(256) void add_bf16_kernel(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ out, std::size_t count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    out[idx] = ::strix::numeric::round_to_bf16(a[idx] + b[idx]);
}

// ---- 5. BF16 cache row store & MLA query pack ----------------------------------------------------------------------

__global__ __launch_bounds__(256) void store_bf16_rows_kernel(
    const float* __restrict__ src, std::uint32_t src_stride, std::uint16_t* __restrict__ dst,
    std::uint32_t rows, std::uint32_t width, std::uint32_t pos0_arg, std::uint32_t ring_slots,
    const std::uint32_t* __restrict__ d_pos0) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(rows) * width;
    if (idx >= total) return;
    const std::uint32_t r = static_cast<std::uint32_t>(idx / width);
    const std::uint32_t c = static_cast<std::uint32_t>(idx % width);
    const std::uint32_t pos0 = (d_pos0 != nullptr) ? *d_pos0 : pos0_arg;
    const std::uint32_t pos = pos0 + r;
    const std::uint32_t slot = (ring_slots != 0U)
        ? (((ring_slots & (ring_slots - 1U)) == 0U) ? (pos & (ring_slots - 1U)) : (pos % ring_slots))
        : pos;
    dst[static_cast<std::size_t>(slot) * width + c] =
        f32_to_bf16_u16(src[static_cast<std::size_t>(r) * src_stride + c]);
}

__global__ __launch_bounds__(256) void store_bf16_rows_batched_kernel(
    const float* __restrict__ src, std::uint32_t src_stride, std::uint16_t* __restrict__ dst,
    std::uint32_t rows, std::uint32_t width, const std::uint32_t* __restrict__ slot_ids,
    const std::uint32_t* __restrict__ positions, std::size_t slot_elem_stride, std::uint32_t ring_slots) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(rows) * width;
    if (idx >= total) return;
    const std::uint32_t r = static_cast<std::uint32_t>(idx / width);
    const std::uint32_t c = static_cast<std::uint32_t>(idx % width);
    const std::uint32_t pos = positions[r];
    const std::uint32_t cache_row = (ring_slots != 0U)
        ? (((ring_slots & (ring_slots - 1U)) == 0U) ? (pos & (ring_slots - 1U)) : (pos % ring_slots))
        : pos;
    const std::size_t dst_base = static_cast<std::size_t>(slot_ids[r]) * slot_elem_stride;
    dst[dst_base + static_cast<std::size_t>(cache_row) * width + c] =
        f32_to_bf16_u16(src[static_cast<std::size_t>(r) * src_stride + c]);
}

__global__ __launch_bounds__(256) void pack_mla_query_bf16_kernel(
    const float* __restrict__ q_lat, const float* __restrict__ qv, std::uint16_t* __restrict__ qt,
    std::uint32_t rows, std::uint32_t heads, std::uint32_t kv_lora,
    std::uint32_t qk_nope, std::uint32_t qk_rope) {
    const std::uint32_t row_w = kv_lora + qk_rope;
    const std::uint32_t qk_w = qk_nope + qk_rope;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(rows) * heads * row_w;
    if (idx >= total) return;
    const std::uint32_t c = static_cast<std::uint32_t>(idx % row_w);
    const std::size_t rh = idx / row_w;
    float v = 0.0F;
    if (c < kv_lora) {
        v = q_lat[rh * kv_lora + c];
    } else {
        v = qv[rh * qk_w + qk_nope + (c - kv_lora)];
    }
    qt[idx] = f32_to_bf16_u16(v);
}

// ---- 6. Coalesced Q8_0 linear GEMV/multi-row (FP32 activation, fused bias + BF16 round) ----------------------------

constexpr unsigned kQ8Warps = 4U;                              // 4 warps = 128 threads/CTA (768 CTAs on out=3072 -> <2% wave tail on 188 SMs)
constexpr unsigned kQ8ChunkBlocks32 = 32U;                     // 32 blocks * 34 B = 1088 B = 68 uint4s (16 B aligned!)
constexpr unsigned kQ8ChunkPadBytes32 = 1104U;                 // 16-byte aligned SMEM stride per warp
constexpr unsigned kHeadQ8Warps = 8U;                          // 8 warps = 256 threads/CTA for per-head k_b/v_b
constexpr unsigned kQ8ChunkBlocks = 16U;                       // 16 blocks * 34 B = 544 B/row (512 elems)
constexpr unsigned kQ8ChunkPadBytes = 560U;

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = __ldcs(reinterpret_cast<const uint4*>(glob_ptr));
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ std::uint32_t lds_u32_q8(const std::uint8_t* p) {
    return *reinterpret_cast<const std::uint32_t*>(p);
}

__device__ __forceinline__ float dot4_s8_f4(std::uint32_t w4, float4 x4) {
    const int i = static_cast<int>(w4);
    const float w0 = static_cast<float>((i << 24) >> 24);
    const float w1 = static_cast<float>((i << 16) >> 24);
    const float w2 = static_cast<float>((i << 8) >> 24);
    const float w3 = static_cast<float>(i >> 24);
    float s = __fmul_rn(w0, x4.x);
    s = __fmaf_rn(w1, x4.y, s);
    s = __fmaf_rn(w2, x4.z, s);
    s = __fmaf_rn(w3, x4.w, s);
    return s;
}

template <typename Weight>
struct Q8MultiKernelArgs {
    Weight w[kMaxMultiQ8];
    const float* bias[kMaxMultiQ8];
    float* y[kMaxMultiQ8];
    std::uint32_t out[kMaxMultiQ8];
    std::uint32_t row_end[kMaxMultiQ8];
    std::uint32_t n;
    bool round_bf16;
};

// High-bandwidth 1-lane-per-Q8-block kernel:
//   - R == 1: 3-stage cp.async.cg.shared.global pipeline (3 x 1088 B/warp in flight, zero Chunk-0 stall,
//             no cross-warp __syncthreads) + hardware __half2float + __funnelshift_r + float4 __ldg on x.
//   - R >= 2: 2-stage cp.async.cg.shared.global pipeline + CTA-shared conflict-free SMEM x staging
//             (36-float padded block stride -> zero LDS.128 bank conflicts) + unpack-once across all R rows.
// 0-ULP bit-exact with single-row execution across all R=1..8.
template <int R, bool Aligned16, typename Weight>
__global__ __launch_bounds__(kQ8Warps * 32U) void q8_linear_f32_multi_kernel(
    Q8MultiKernelArgs<Weight> ma, const float* __restrict__ x, std::uint32_t in_cols, std::uint32_t rows) {
    constexpr bool split = std::is_same_v<Weight, Q8SplitWeight>;
    constexpr unsigned block_bytes = split ? 32U : 34U;
    constexpr unsigned kStages = (R == 1 && Aligned16) ? 3U : (Aligned16 ? 2U : 1U);
    __shared__ __align__(16) std::uint8_t stage[kStages][kQ8Warps][kQ8ChunkPadBytes32];
    // For R >= 2, stage up to 4 rows at a time into conflict-free SMEM [<=4][32 blocks][36 floats]
    // (<= 18.4 KB + 8.8 KB stage = 27.3 KB total -> 3 CTAs/SM even at R=8, zero register spill!).
    constexpr int kSxTileR = (R > 4) ? 4 : R;
    constexpr unsigned kSxRows = (R > 1) ? static_cast<unsigned>(kSxTileR) : 1U;
    constexpr unsigned kSxFloatsPerRow = (R > 1) ? (kQ8ChunkBlocks32 * 36U) : 4U;
    __shared__ __align__(16) float sx[kSxRows][kSxFloatsPerRow];

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wib = tid >> 5U;
    const std::uint32_t lane = tid & 31U;
    const std::uint32_t g_row = blockIdx.x * kQ8Warps + wib;
    const bool active_row = (g_row < ma.row_end[ma.n - 1U]);
    if constexpr (R == 1) {
        if (!active_row) return;
    }

    std::uint32_t seg = 0U;
    std::uint32_t o = 0U;
    const std::uint32_t nb = in_cols >> 5U;
    const std::size_t row_bytes = static_cast<std::size_t>(nb) * block_bytes;
    const std::uint8_t* wrow = nullptr;
    const std::uint16_t* scales = nullptr;
    if (active_row) {
        while (seg + 1U < ma.n && g_row >= ma.row_end[seg]) ++seg;
        const std::uint32_t base_row = (seg == 0U) ? 0U : ma.row_end[seg - 1U];
        o = g_row - base_row;
        const auto offset = static_cast<std::size_t>(o) * row_bytes;
        if constexpr (split) {
            wrow = reinterpret_cast<const std::uint8_t*>(ma.w[seg].codes) + offset;
            scales = ma.w[seg].scales + static_cast<std::size_t>(o) * nb;
        } else {
            wrow = ma.w[seg] + offset;
        }
    }

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0F;

    const std::uint32_t num_chunks = (nb + kQ8ChunkBlocks32 - 1U) / kQ8ChunkBlocks32;
    auto issue_chunk_async = [&](std::uint32_t chunk_idx, unsigned buf_idx) {
        const std::uint32_t b0 = chunk_idx * kQ8ChunkBlocks32;
        const std::uint32_t nblk = (nb - b0 < kQ8ChunkBlocks32) ? (nb - b0) : kQ8ChunkBlocks32;
        // Split blocks always span two aligned vectors, including a partial chunk.
        const std::uint32_t v16 = (nblk * block_bytes) >> 4U;
        const uint4* src = reinterpret_cast<const uint4*>(wrow + static_cast<std::size_t>(b0) * block_bytes);
        uint4* dst = reinterpret_cast<uint4*>(stage[buf_idx][wib]);
#pragma unroll
        for (unsigned k = 0U; k < (split ? 2U : 3U); ++k) {
            const std::uint32_t idx = lane + 32U * k;
            if (idx < v16) {
                cp_async_cg_16(dst + idx, src + idx);
            }
        }
        cp_async_commit();
    };

    if constexpr (Aligned16) {
        if (active_row) {
#pragma unroll
            for (unsigned p = 0U; p < kStages; ++p) {
                if (p < num_chunks) {
                    issue_chunk_async(p, p);
                }
            }
        }
    }

    for (std::uint32_t c = 0U; c < num_chunks; ++c) {
        const std::uint32_t b0 = c * kQ8ChunkBlocks32;
        const std::uint32_t nblk = (nb - b0 < kQ8ChunkBlocks32) ? (nb - b0) : kQ8ChunkBlocks32;
        const unsigned buf_idx = (kStages == 3U) ? (c % 3U) : (c & (kStages - 1U));
        std::uint8_t* s = stage[buf_idx][wib];

        // For R >= 2, cooperatively stage first half of x[0..kSxTileR-1][b0*32 .. (b0+nblk)*32] while W streams in!
        if constexpr (R > 1) {
            const std::uint32_t f4_per_row = nblk * 8U;  // 8 float4 per Q8 block
            const std::uint32_t total_f4 = static_cast<std::uint32_t>(kSxTileR) * f4_per_row;
            for (std::uint32_t idx = tid; idx < total_f4; idx += kQ8Warps * 32U) {
                const std::uint32_t r = idx / f4_per_row;
                const std::uint32_t f4_in_row = idx - r * f4_per_row;
                const std::uint32_t blk = f4_in_row >> 3U;
                const std::uint32_t sub4 = f4_in_row & 7U;
                float4 xv = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
                if (r < rows) {
                    xv = __ldg(reinterpret_cast<const float4*>(
                                   x + static_cast<std::size_t>(r) * in_cols + static_cast<std::size_t>(b0) * 32U) +
                               f4_in_row);
                }
                reinterpret_cast<float4*>(sx[r])[blk * 9U + sub4] = xv;
            }
        }

        if (active_row) {
            if constexpr (Aligned16) {
                const std::uint32_t rem = num_chunks - 1U - c;
                if constexpr (kStages == 3U) {
                    if (rem >= 2U) cp_async_wait<2>();
                    else if (rem == 1U) cp_async_wait<1>();
                    else cp_async_wait<0>();
                } else {
                    if (rem >= 1U) cp_async_wait<1>();
                    else cp_async_wait<0>();
                }
                __syncwarp();
            } else {
                const std::uint32_t bytes = nblk * 34U;
                const std::uint32_t nh = bytes >> 1U;
                const auto* src16 = reinterpret_cast<const std::uint16_t*>(wrow + static_cast<std::size_t>(b0) * 34U);
                auto* dst16 = reinterpret_cast<std::uint16_t*>(s);
                for (std::uint32_t i = lane; i < nh; i += 32U) dst16[i] = __ldcs(src16 + i);
                __syncwarp();
            }
        }

        if constexpr (R > 1) {
            __syncthreads();
        }

        float d = 0.0F;
        std::uint32_t wc[8];
        if (active_row) {
            if (lane < nblk) {
                if constexpr (split) {
                    d = __half2float(__ushort_as_half(__ldg(scales + b0 + lane)));
                    const auto* codes = reinterpret_cast<const uint4*>(s) + 2U * lane;
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const uint4 v = codes[k];
                        wc[4 * k] = v.x;
                        wc[4 * k + 1] = v.y;
                        wc[4 * k + 2] = v.z;
                        wc[4 * k + 3] = v.w;
                    }
                } else {
                    const std::uint32_t off = lane * 34U;
                    const std::uint32_t cstart = off + 2U;
                    const std::uint32_t base = cstart & ~3U;
                    const std::uint32_t sh = (cstart & 3U) * 8U;
                    const std::uint32_t dword = lds_u32_q8(s + (off & ~3U));
                    const auto dbits = static_cast<std::uint16_t>((off & 3U) ? (dword >> 16U) : (dword & 0xFFFFU));
                    d = __half2float(__ushort_as_half(dbits));

                    std::uint32_t prev = lds_u32_q8(s + base);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const std::uint32_t next = lds_u32_q8(s + base + 4U * static_cast<std::uint32_t>(j + 1));
                        wc[j] = __funnelshift_r(prev, next, sh);
                        prev = next;
                    }
                }
            }

            // Immediately free stage[buf_idx][wib] and issue next async chunk BEFORE running the MAC loop!
            if constexpr (Aligned16) {
                __syncwarp();
                if (c + kStages < num_chunks) {
                    issue_chunk_async(c + kStages, buf_idx);
                }
            } else {
                __syncwarp();
            }

            if (lane < nblk) {
                if constexpr (R == 1) {
                    const std::uint32_t col0 = (b0 + lane) * 32U;
                    const float4* xp = reinterpret_cast<const float4*>(x + col0);
                    float ssum = dot4_s8_f4(wc[0], __ldg(xp + 0));
                    ssum = __fadd_rn(ssum, dot4_s8_f4(wc[1], __ldg(xp + 1)));
                    ssum = __fadd_rn(ssum, dot4_s8_f4(wc[2], __ldg(xp + 2)));
                    ssum = __fadd_rn(ssum, dot4_s8_f4(wc[3], __ldg(xp + 3)));
                    ssum = __fadd_rn(ssum, dot4_s8_f4(wc[4], __ldg(xp + 4)));
                    ssum = __fadd_rn(ssum, dot4_s8_f4(wc[5], __ldg(xp + 5)));
                    ssum = __fadd_rn(ssum, dot4_s8_f4(wc[6], __ldg(xp + 6)));
                    ssum = __fadd_rn(ssum, dot4_s8_f4(wc[7], __ldg(xp + 7)));
                    acc[0] = __fmaf_rn(d, ssum, acc[0]);
                } else {
                    float ssum[kSxTileR];
#pragma unroll
                    for (int r = 0; r < kSxTileR; ++r) ssum[r] = 0.0F;
                    const std::uint32_t sx_base4 = lane * 9U;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int iw = static_cast<int>(wc[j]);
                        const float w0 = static_cast<float>((iw << 24) >> 24);
                        const float w1 = static_cast<float>((iw << 16) >> 24);
                        const float w2 = static_cast<float>((iw << 8) >> 24);
                        const float w3 = static_cast<float>(iw >> 24);
#pragma unroll
                        for (int r = 0; r < kSxTileR; ++r) {
                            const float4 x4 = reinterpret_cast<const float4*>(sx[r])[sx_base4 + static_cast<unsigned>(j)];
                            float p = __fmul_rn(w0, x4.x);
                            p = __fmaf_rn(w1, x4.y, p);
                            p = __fmaf_rn(w2, x4.z, p);
                            p = __fmaf_rn(w3, x4.w, p);
                            ssum[r] = (j == 0) ? p : __fadd_rn(ssum[r], p);
                        }
                    }
#pragma unroll
                    for (int r = 0; r < kSxTileR; ++r) {
                        acc[r] = __fmaf_rn(d, ssum[r], acc[r]);
                    }
                }
            }
        }

        // For R in 5..8, stage second half of rows [4..R-1] into the same 18.4 KB sx buffer and reuse wc[0..7]!
        if constexpr (R > 4) {
            constexpr int kRemR = R - 4;
            __syncthreads();
            const std::uint32_t f4_per_row = nblk * 8U;
            const std::uint32_t total_f4 = static_cast<std::uint32_t>(kRemR) * f4_per_row;
            for (std::uint32_t idx = tid; idx < total_f4; idx += kQ8Warps * 32U) {
                const std::uint32_t r = idx / f4_per_row;
                const std::uint32_t f4_in_row = idx - r * f4_per_row;
                const std::uint32_t blk = f4_in_row >> 3U;
                const std::uint32_t sub4 = f4_in_row & 7U;
                float4 xv = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
                if (4U + r < rows) {
                    xv = __ldg(reinterpret_cast<const float4*>(
                                   x + static_cast<std::size_t>(4U + r) * in_cols + static_cast<std::size_t>(b0) * 32U) +
                               f4_in_row);
                }
                reinterpret_cast<float4*>(sx[r])[blk * 9U + sub4] = xv;
            }
            __syncthreads();

            if (active_row && lane < nblk) {
                float ssum[kRemR];
#pragma unroll
                for (int r = 0; r < kRemR; ++r) ssum[r] = 0.0F;
                const std::uint32_t sx_base4 = lane * 9U;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int iw = static_cast<int>(wc[j]);
                    const float w0 = static_cast<float>((iw << 24) >> 24);
                    const float w1 = static_cast<float>((iw << 16) >> 24);
                    const float w2 = static_cast<float>((iw << 8) >> 24);
                    const float w3 = static_cast<float>(iw >> 24);
#pragma unroll
                    for (int r = 0; r < kRemR; ++r) {
                        const float4 x4 = reinterpret_cast<const float4*>(sx[r])[sx_base4 + static_cast<unsigned>(j)];
                        float p = __fmul_rn(w0, x4.x);
                        p = __fmaf_rn(w1, x4.y, p);
                        p = __fmaf_rn(w2, x4.z, p);
                        p = __fmaf_rn(w3, x4.w, p);
                        ssum[r] = (j == 0) ? p : __fadd_rn(ssum[r], p);
                    }
                }
#pragma unroll
                for (int r = 0; r < kRemR; ++r) {
                    acc[4 + r] = __fmaf_rn(d, ssum[r], acc[4 + r]);
                }
            }
        }

        if constexpr (R > 1) {
            if (c + 1U < num_chunks) __syncthreads();
        }
    }

    if (!active_row) return;
    const float b_val = (ma.bias[seg] != nullptr) ? __ldg(ma.bias[seg] + o) : 0.0F;
    const std::uint32_t out_cols = ma.out[seg];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (static_cast<std::uint32_t>(r) < rows) {
            float v = warp_sum(acc[r]);
            if (lane == 0U) {
                if (ma.bias[seg] != nullptr) v = v + b_val;
                if (ma.round_bf16) v = ::strix::numeric::round_to_bf16(v);
                ma.y[seg][static_cast<std::size_t>(r) * out_cols + o] = v;
            }
        }
    }
}

// Fast single-chunk per-head Q8_0 linear kernel specialized for k_b (head_in=192, 16 rows/CTA = 2 rows/warp)
// and v_b (head_in=512, 8 rows/CTA = 1 row/warp): minimal SMEM footprint (10 KB for k_b, 20 KB for v_b at R=8),
// 16-byte coalesced cp.async.cg.shared.global weight loads overlapped with shared head activation sx SMEM staging.
template <int R, unsigned HeadMaxElems, unsigned RowsPerWarp>
__global__ __launch_bounds__(kHeadQ8Warps * 32U) void head_q8_linear_f32_fast_kernel(
    const std::uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    std::uint32_t rows, std::uint32_t heads, std::uint32_t head_in, std::uint32_t head_out,
    std::uint32_t x_row_stride, std::uint32_t x_head_stride,
    std::uint32_t y_row_stride, std::uint32_t y_head_stride, bool round_bf16, std::uint16_t* dst_bf16) {
    constexpr unsigned kCtaRows = kHeadQ8Warps * RowsPerWarp;
    constexpr unsigned kMaxStageBytes = kCtaRows * (HeadMaxElems / 32U) * 34U;
    __shared__ __align__(16) std::uint8_t stage[kMaxStageBytes];
    __shared__ __align__(16) float sx[R][HeadMaxElems];

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wib = tid >> 5U;
    const std::uint32_t lane = tid & 31U;
    const std::uint32_t o_base = blockIdx.x * kCtaRows;
    const std::uint32_t h = blockIdx.y;
    if (h >= heads) return;

    const std::uint32_t nb = head_in >> 5U;
    const std::size_t row_bytes = static_cast<std::size_t>(nb) * 34U;
    const std::uint8_t* w_cta = w + (static_cast<std::size_t>(h) * head_out + o_base) * row_bytes;

    // 8 * 34 = 272 is a multiple of 16, so kCtaRows * row_bytes is ALWAYS a multiple of 16 bytes!
    const std::uint32_t total_u4 = static_cast<std::uint32_t>((static_cast<std::size_t>(kCtaRows) * row_bytes) >> 4U);
    const uint4* src_u4 = reinterpret_cast<const uint4*>(w_cta);
    uint4* dst_u4 = reinterpret_cast<uint4*>(stage);
    for (std::uint32_t i = tid; i < total_u4; i += kHeadQ8Warps * 32U) {
        cp_async_cg_16(dst_u4 + i, src_u4 + i);
    }
    cp_async_commit();

    const bool x_vec4 = ((x_row_stride & 3U) == 0U) && ((x_head_stride & 3U) == 0U) &&
                        ((reinterpret_cast<std::uintptr_t>(x) & 15U) == 0U);
    if (x_vec4) {
        const std::uint32_t f4_per_row = head_in >> 2U;
        const std::uint32_t total_f4 = static_cast<std::uint32_t>(R) * f4_per_row;
        for (std::uint32_t i = tid; i < total_f4; i += kHeadQ8Warps * 32U) {
            const std::uint32_t r = i / f4_per_row;
            const std::uint32_t c4 = i - r * f4_per_row;
            float4 xv = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
            if (r < rows) {
                const float* xh = x + static_cast<std::size_t>(r) * x_row_stride +
                                  static_cast<std::size_t>(h) * x_head_stride;
                xv = __ldg(reinterpret_cast<const float4*>(xh) + c4);
            }
            reinterpret_cast<float4*>(sx[r])[c4] = xv;
        }
    } else {
        const std::uint32_t total_f = static_cast<std::uint32_t>(R) * head_in;
        for (std::uint32_t i = tid; i < total_f; i += kHeadQ8Warps * 32U) {
            const std::uint32_t r = i / head_in;
            const std::uint32_t c = i - r * head_in;
            sx[r][c] = (r < rows) ? __ldg(x + static_cast<std::size_t>(r) * x_row_stride +
                                          static_cast<std::size_t>(h) * x_head_stride + c)
                                  : 0.0F;
        }
    }

    cp_async_wait<0>();
    __syncthreads();

#pragma unroll
    for (unsigned rp = 0U; rp < RowsPerWarp; ++rp) {
        const std::uint32_t local_o = wib + rp * kHeadQ8Warps;
        const std::uint32_t o = o_base + local_o;
        const std::uint8_t* s_row = stage + static_cast<std::size_t>(local_o) * row_bytes;
        float acc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = 0.0F;

#pragma unroll 4
        for (std::uint32_t bi = 0U; bi < nb; ++bi) {
            const std::uint8_t* blk_p = s_row + bi * 34U;
            const std::uint16_t d_bits = *reinterpret_cast<const std::uint16_t*>(blk_p);
            const float d = __half2float(__ushort_as_half(d_bits));
            const float wv = __fmul_rn(d, static_cast<float>(static_cast<std::int8_t>(blk_p[2U + lane])));
            const std::uint32_t col = bi * 32U + lane;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                acc[r] = __fmaf_rn(wv, sx[r][col], acc[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (static_cast<std::uint32_t>(r) < rows) {
                float v = warp_sum(acc[r]);
                if (lane == 0U) {
                    if (round_bf16) v = ::strix::numeric::round_to_bf16(v);
                    const auto idx = static_cast<std::size_t>(r) * y_row_stride +
                                     static_cast<std::size_t>(h) * y_head_stride + o;
                    if (dst_bf16) dst_bf16[idx] = f32_to_bf16_u16(v);
                    else y[idx] = v;
                }
            }
        }
    }
}

// General per-head Q8_0 linear kernel (multi-chunk head_in > 512, non-multiple-of-8 head_out, or unaligned w).
template <int R>
__global__ __launch_bounds__(kHeadQ8Warps * 32U, 4) void head_q8_linear_f32_kernel(
    const std::uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    std::uint32_t rows, std::uint32_t heads, std::uint32_t head_in, std::uint32_t head_out,
    std::uint32_t x_row_stride, std::uint32_t x_head_stride,
    std::uint32_t y_row_stride, std::uint32_t y_head_stride, bool round_bf16) {
    __shared__ __align__(16) std::uint8_t stage[kHeadQ8Warps * kQ8ChunkPadBytes];
    __shared__ __align__(16) float sx[R][kQ8ChunkBlocks * 32U];

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wib = tid >> 5U;
    const std::uint32_t lane = tid & 31U;
    const std::uint32_t o_base = blockIdx.x * kHeadQ8Warps;
    const std::uint32_t o = o_base + wib;
    const std::uint32_t h = blockIdx.y;
    if (h >= heads) return;

    const bool active_row = (o < head_out);
    const std::uint32_t nb = head_in >> 5U;
    const std::size_t row_bytes = static_cast<std::size_t>(nb) * 34U;
    const std::uint8_t* wrow = w + (static_cast<std::size_t>(h) * head_out + o) * row_bytes;

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0F;

    const std::uint32_t num_chunks = (nb + kQ8ChunkBlocks - 1U) / kQ8ChunkBlocks;
    for (std::uint32_t c = 0U; c < num_chunks; ++c) {
        const std::uint32_t b0 = c * kQ8ChunkBlocks;
        const std::uint32_t nblk = (nb - b0 < kQ8ChunkBlocks) ? (nb - b0) : kQ8ChunkBlocks;
        const std::uint32_t chunk_elems = nblk * 32U;
        if (active_row) {
            const std::uint32_t bytes = nblk * 34U;
            const std::uint8_t* src = wrow + static_cast<std::size_t>(b0) * 34U;
            std::uint8_t* dst = stage + static_cast<std::size_t>(wib) * kQ8ChunkPadBytes;
            if (((reinterpret_cast<std::uintptr_t>(src) & 15U) == 0U) && ((bytes & 15U) == 0U)) {
                const std::uint32_t v16 = bytes >> 4U;
                const uint4* s4 = reinterpret_cast<const uint4*>(src);
                uint4* d4 = reinterpret_cast<uint4*>(dst);
                for (std::uint32_t i = lane; i < v16; i += 32U) cp_async_cg_16(d4 + i, s4 + i);
                cp_async_commit();
            } else if (((reinterpret_cast<std::uintptr_t>(src) & 3U) == 0U) && ((bytes & 3U) == 0U)) {
                const std::uint32_t v4 = bytes >> 2U;
                const auto* s32 = reinterpret_cast<const std::uint32_t*>(src);
                auto* d32 = reinterpret_cast<std::uint32_t*>(dst);
                for (std::uint32_t i = lane; i < v4; i += 32U) d32[i] = __ldcs(s32 + i);
            } else {
                const std::uint32_t nh = bytes >> 1U;
                const auto* s16 = reinterpret_cast<const std::uint16_t*>(src);
                auto* d16 = reinterpret_cast<std::uint16_t*>(dst);
                for (std::uint32_t i = lane; i < nh; i += 32U) d16[i] = __ldcs(s16 + i);
            }
        }

        const std::uint32_t total_f = static_cast<std::uint32_t>(R) * chunk_elems;
        for (std::uint32_t i = tid; i < total_f; i += kHeadQ8Warps * 32U) {
            const std::uint32_t r = i / chunk_elems;
            const std::uint32_t ci = i - r * chunk_elems;
            sx[r][ci] = (r < rows) ? __ldg(x + static_cast<std::size_t>(r) * x_row_stride +
                                           static_cast<std::size_t>(h) * x_head_stride + b0 * 32U + ci)
                                   : 0.0F;
        }
        if (active_row) {
            const std::uint32_t bytes = nblk * 34U;
            const std::uint8_t* src = wrow + static_cast<std::size_t>(b0) * 34U;
            if (((reinterpret_cast<std::uintptr_t>(src) & 15U) == 0U) && ((bytes & 15U) == 0U)) {
                cp_async_wait<0>();
            }
        }
        __syncthreads();

        if (active_row) {
            const std::uint8_t* s_row = stage + static_cast<std::size_t>(wib) * kQ8ChunkPadBytes;
#pragma unroll 4
            for (std::uint32_t bi = 0U; bi < nblk; ++bi) {
                const std::uint8_t* blk_p = s_row + bi * 34U;
                const std::uint16_t d_bits = *reinterpret_cast<const std::uint16_t*>(blk_p);
                const float d = __half2float(__ushort_as_half(d_bits));
                const float wv = __fmul_rn(d, static_cast<float>(static_cast<std::int8_t>(blk_p[2U + lane])));
                const std::uint32_t col = bi * 32U + lane;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    acc[r] = __fmaf_rn(wv, sx[r][col], acc[r]);
                }
            }
        }
        if (c + 1U < num_chunks) __syncthreads();
    }

    if (!active_row) return;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (static_cast<std::uint32_t>(r) < rows) {
            float v = warp_sum(acc[r]);
            if (lane == 0U) {
                if (round_bf16) v = ::strix::numeric::round_to_bf16(v);
                y[static_cast<std::size_t>(r) * y_row_stride + static_cast<std::size_t>(h) * y_head_stride + o] = v;
            }
        }
    }
}

// ---- 7. Absorbed MLA Attention (multi-head & multi-row shared-KV + cp.async double-buffer + Split-KV) --------------

constexpr unsigned kMlaLat = 512U;
constexpr unsigned kMlaRow = 576U;         // 512 + 64
constexpr unsigned kMlaHeadsPerCta = 4U;   // 4 warps = 128 threads (for R=1 & per-row sparse)
constexpr unsigned kMlaTileK = 8U;         // 8 * 576 * 2 B = 9216 B per buffer (18 KB double-buffered)

// Single-row (and per-row independent sparse list) split-KV attention kernel with 2-stage cp.async KV double-buffering.
__global__ __launch_bounds__(kMlaHeadsPerCta * 32U) void mla_attn_split_kernel(
    const std::uint16_t* __restrict__ qt, const std::uint16_t* __restrict__ latent,
    const float* __restrict__ sinks, float* __restrict__ out,
    float* __restrict__ split_m, float* __restrict__ split_l, float* __restrict__ split_o,
    const std::uint32_t* __restrict__ sparse_lists, const std::uint32_t* __restrict__ sparse_counts,
    std::uint32_t list_stride, std::uint32_t heads, std::uint32_t pos0_arg,
    std::uint32_t window, std::uint32_t ring_mask, std::uint32_t num_splits, float scale,
    bool shared_sparse_list, const std::uint32_t* __restrict__ slot_ids,
    const std::uint32_t* __restrict__ positions, std::size_t latent_slot_stride,
    const std::uint32_t* __restrict__ d_pos0) {
    __shared__ __align__(16) std::uint16_t s_kv[2][kMlaTileK][kMlaRow];
    const std::uint32_t wib = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t h = blockIdx.x * kMlaHeadsPerCta + wib;
    const std::uint32_t sp = blockIdx.y;
    const std::uint32_t r = blockIdx.z;

    const std::uint32_t pos0 = (d_pos0 != nullptr) ? *d_pos0 : pos0_arg;
    const std::uint32_t pos = (positions != nullptr) ? positions[r] : (pos0 + r);
    const std::uint16_t* row_latent =
        (slot_ids != nullptr) ? (latent + static_cast<std::size_t>(slot_ids[r]) * latent_slot_stride) : latent;

    std::uint32_t total_kv = 0U;
    std::uint32_t base_sparse_cnt = 0U;
    std::uint32_t win_begin = 0U;
    if (sparse_lists != nullptr) {
        if (shared_sparse_list) {
            base_sparse_cnt = sparse_counts[0];
            total_kv = base_sparse_cnt + r + 1U;
        } else {
            total_kv = sparse_counts[r];
        }
    } else if (window != 0U) {
        win_begin = (pos + 1U > window) ? (pos + 1U - window) : 0U;
        total_kv = pos + 1U - win_begin;
    } else {
        total_kv = pos + 1U;
    }

    constexpr std::uint32_t kMlaSplitChunk = 64U;
    const std::uint32_t chunk = (num_splits == 1U)
        ? total_kv
        : ((total_kv <= num_splits * kMlaSplitChunk) ? kMlaSplitChunk : ((total_kv + num_splits - 1U) / num_splits));
    const std::uint32_t t_begin = sp * chunk;
    const std::uint32_t t_end = (t_begin + chunk < total_kv) ? (t_begin + chunk) : total_kv;

    if (t_begin >= t_end) {
        if (num_splits > 1U && h < heads) {
            const std::size_t sp_idx = (static_cast<std::size_t>(r) * heads + h) * num_splits + sp;
            if (lane == 0U) {
                split_m[sp_idx] = -1e38F;
                split_l[sp_idx] = 0.0F;
            }
            float* dst = split_o + sp_idx * kMlaLat;
#pragma unroll
            for (unsigned i = 0U; i < 16U; ++i) dst[lane + i * 32U] = 0.0F;
        }
        return;
    }

    float qreg[18];
    float oreg[16];
    if (h < heads) {
        const std::uint16_t* qptr = qt + (static_cast<std::size_t>(r) * heads + h) * kMlaRow;
#pragma unroll
        for (unsigned i = 0U; i < 18U; ++i) {
            qreg[i] = bf16_u16_to_f32(__ldg(qptr + lane + i * 32U));
        }
    } else {
#pragma unroll
        for (unsigned i = 0U; i < 18U; ++i) qreg[i] = 0.0F;
    }
#pragma unroll
    for (unsigned i = 0U; i < 16U; ++i) oreg[i] = 0.0F;

    float m = -1e38F;
    float l = 0.0F;
    const std::uint32_t* row_list =
        sparse_lists ? (shared_sparse_list ? sparse_lists : (sparse_lists + static_cast<std::size_t>(r) * list_stride))
                     : nullptr;

    constexpr unsigned kU4PerRow = kMlaRow / 8U;  // 72
    auto issue_kv_tile = [&](std::uint32_t t0, unsigned buf_idx) {
        const std::uint32_t tk_n = (t_end - t0 < kMlaTileK) ? (t_end - t0) : kMlaTileK;
        const std::uint32_t total_u4 = tk_n * kU4PerRow;
        for (std::uint32_t idx = threadIdx.x; idx < total_u4; idx += kMlaHeadsPerCta * 32U) {
            const std::uint32_t ti = idx / kU4PerRow;
            const std::uint32_t u4i = idx - ti * kU4PerRow;
            const std::uint32_t t = t0 + ti;
            std::uint32_t slot = t;
            if (row_list != nullptr) {
                if (shared_sparse_list && t >= base_sparse_cnt) {
                    slot = pos0 + (t - base_sparse_cnt);
                } else {
                    slot = row_list[t];
                }
            } else if (window != 0U) {
                slot = (win_begin + t) & ring_mask;
            }
            const uint4* src = reinterpret_cast<const uint4*>(row_latent + static_cast<std::size_t>(slot) * kMlaRow);
            cp_async_cg_16(reinterpret_cast<uint4*>(s_kv[buf_idx][ti]) + u4i, src + u4i);
        }
        cp_async_commit();
    };

    const std::uint32_t num_tiles = (t_end - t_begin + kMlaTileK - 1U) / kMlaTileK;
    issue_kv_tile(t_begin, 0U);

    for (std::uint32_t tile = 0U; tile < num_tiles; ++tile) {
        const std::uint32_t t0 = t_begin + tile * kMlaTileK;
        const std::uint32_t tk_n = (t_end - t0 < kMlaTileK) ? (t_end - t0) : kMlaTileK;
        const unsigned cur = tile & 1U;
        if (tile + 1U < num_tiles) {
            issue_kv_tile(t0 + kMlaTileK, cur ^ 1U);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (h < heads) {
            for (std::uint32_t ti = 0U; ti < tk_n; ++ti) {
                const std::uint16_t* kptr = s_kv[cur][ti];
                float kv_lat[16];
                float dot = 0.0F;
#pragma unroll
                for (unsigned i = 0U; i < 16U; ++i) {
                    const float kv = bf16_u16_to_f32(kptr[lane + i * 32U]);
                    kv_lat[i] = kv;
                    dot = __fmaf_rn(qreg[i], kv, dot);
                }
                dot = __fmaf_rn(qreg[16], bf16_u16_to_f32(kptr[lane + 16U * 32U]), dot);
                dot = __fmaf_rn(qreg[17], bf16_u16_to_f32(kptr[lane + 17U * 32U]), dot);

                const float score = warp_sum(dot) * scale;
                const float m_new = (score > m) ? score : m;
                const float alpha = (l > 0.0F) ? ::strix::numeric::declared_exp(m - m_new) : 0.0F;
                const float p = ::strix::numeric::declared_exp(score - m_new);
                l = l * alpha + p;
                m = m_new;
#pragma unroll
                for (unsigned i = 0U; i < 16U; ++i) {
                    oreg[i] = __fmaf_rn(p, kv_lat[i], oreg[i] * alpha);
                }
            }
        }
        if (tile + 1U < num_tiles) __syncthreads();
    }

    if (h >= heads) return;

    if (num_splits == 1U) {
        const float sink = sinks[h];
        const float m_fin = (l > 0.0F && m > sink) ? m : sink;
        const float alpha = (l > 0.0F) ? ::strix::numeric::declared_exp(m - m_fin) : 0.0F;
        const float l_fin = ::strix::numeric::declared_exp(sink - m_fin) + l * alpha;
        const float inv_l = 1.0F / l_fin;
        float* dst = out + (static_cast<std::size_t>(r) * heads + h) * kMlaLat;
#pragma unroll
        for (unsigned i = 0U; i < 16U; ++i) {
            dst[lane + i * 32U] = __fmaf_rn(oreg[i], alpha, 0.0F) * inv_l;
        }
    } else {
        const std::size_t sp_idx = (static_cast<std::size_t>(r) * heads + h) * num_splits + sp;
        if (lane == 0U) {
            split_m[sp_idx] = m;
            split_l[sp_idx] = l;
        }
        float* dst = split_o + sp_idx * kMlaLat;
#pragma unroll
        for (unsigned i = 0U; i < 16U; ++i) {
            dst[lane + i * 32U] = oreg[i];
        }
    }
}

// Shared-KV Multi-Row MLA Attention kernel for R=2..8 (dense causal, sliding window ring, and DFly2 shared sparse):
//   - 1 warp per (head, row) -> lean register footprint identical to R=1 (zero register spills, high occupancy!).
//   - 2-stage cp.async.cg.shared.global KV double-buffer (18 KB SMEM) shared across ALL R rows in the CTA:
//       * R=2:    TileH=2, Warps=4 (128 threads) -> 2 heads x 2 rows = 4 queries/KV load, 2x row sharing
//       * R=3..4: TileH=1, Warps=4 (128 threads) -> 1 head  x 4 rows = 4 queries/KV load, 4x row sharing, high CTA count
//       * R=5..8: TileH=1, Warps=8 (256 threads) -> 1 head  x 8 rows = 8 queries/KV load, 8x row sharing, 2x fewer KV loads
template <unsigned TileH, unsigned Warps>
__global__ __launch_bounds__(Warps * 32U) void mla_attn_split_multirow_kernel(
    const std::uint16_t* __restrict__ qt, const std::uint16_t* __restrict__ latent,
    const float* __restrict__ sinks, float* __restrict__ out,
    float* __restrict__ split_m, float* __restrict__ split_l, float* __restrict__ split_o,
    const std::uint32_t* __restrict__ sparse_lists, const std::uint32_t* __restrict__ sparse_counts,
    std::uint32_t rows, std::uint32_t heads, std::uint32_t pos0_arg,
    std::uint32_t window, std::uint32_t ring_mask, std::uint32_t num_splits, float scale,
    bool shared_sparse_list, const std::uint32_t* __restrict__ d_pos0) {
    static_assert(TileH == 1U || TileH == 2U);
    static_assert(Warps == 4U || Warps == 8U);
    constexpr unsigned kRowsPerTile = Warps / TileH;

    __shared__ __align__(16) std::uint16_t s_kv[2][kMlaTileK][kMlaRow];
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wib = tid >> 5U;
    const std::uint32_t lane = tid & 31U;
    const std::uint32_t h_local = wib / kRowsPerTile;
    const std::uint32_t r = wib - h_local * kRowsPerTile;
    const std::uint32_t h = blockIdx.x * TileH + h_local;
    const std::uint32_t sp = blockIdx.y;
    const std::uint32_t pos0 = (d_pos0 != nullptr) ? *d_pos0 : pos0_arg;

    std::uint32_t u_total = 0U;
    std::uint32_t base_sparse_cnt = 0U;
    std::uint32_t u_begin = 0U;
    if (sparse_lists != nullptr && shared_sparse_list) {
        base_sparse_cnt = sparse_counts[0];
        u_total = base_sparse_cnt + rows;
    } else if (window != 0U) {
        u_begin = (pos0 + 1U > window) ? (pos0 + 1U - window) : 0U;
        u_total = (pos0 + rows) - u_begin;
    } else {
        u_total = pos0 + rows;
    }

    constexpr std::uint32_t kMlaSplitChunk = 64U;
    const bool swa = window != 0U && !(sparse_lists && shared_sparse_list);
    // Match the single-row split schedule, including when max_splits caps the grid.
    // Both endpoints advance monotonically. Stage the union, then mask per warp.
    auto split_range = [&](std::uint32_t row) {
        const std::uint32_t end = pos0 + row + 1U;
        const std::uint32_t count = swa ? min(end, window) : u_total;
        const std::uint32_t offset = swa ? end - count - u_begin : 0U;
        const std::uint32_t chunk = num_splits == 1U ? count :
            (count <= num_splits * kMlaSplitChunk ? kMlaSplitChunk : (count + num_splits - 1U) / num_splits);
        return make_uint2(offset + min(sp * chunk, count), offset + min((sp + 1U) * chunk, count));
    };
    const std::uint32_t t_begin = split_range(0U).x;
    const std::uint32_t t_end = split_range(rows - 1U).y;
    const bool valid = (h < heads) && (r < rows);
    const uint2 range = split_range(r);
    const std::uint32_t r_min_t = range.x;
    const std::uint32_t r_max_t = swa ? range.y :
        ((sparse_lists && shared_sparse_list) ? base_sparse_cnt : pos0) + r + 1U;

    if (t_begin >= t_end) {
        if (num_splits > 1U && valid) {
            const std::size_t sp_idx = (static_cast<std::size_t>(r) * heads + h) * num_splits + sp;
            if (lane == 0U) {
                split_m[sp_idx] = -1e38F;
                split_l[sp_idx] = 0.0F;
            }
            float* dst = split_o + sp_idx * kMlaLat;
#pragma unroll
            for (unsigned i = 0U; i < 16U; ++i) dst[lane + i * 32U] = 0.0F;
        }
        return;
    }

    float qreg[18];
    float oreg[16];
    if (valid) {
        const std::uint16_t* qptr = qt + (static_cast<std::size_t>(r) * heads + h) * kMlaRow;
#pragma unroll
        for (unsigned i = 0U; i < 18U; ++i) {
            qreg[i] = bf16_u16_to_f32(__ldg(qptr + lane + i * 32U));
        }
    } else {
#pragma unroll
        for (unsigned i = 0U; i < 18U; ++i) qreg[i] = 0.0F;
    }
#pragma unroll
    for (unsigned i = 0U; i < 16U; ++i) oreg[i] = 0.0F;

    float m = -1e38F;
    float l = 0.0F;

    constexpr unsigned kU4PerRow = kMlaRow / 8U;  // 72
    auto issue_kv_tile = [&](std::uint32_t t0, unsigned buf_idx) {
        const std::uint32_t tk_n = (t_end - t0 < kMlaTileK) ? (t_end - t0) : kMlaTileK;
        const std::uint32_t total_u4 = tk_n * kU4PerRow;
        for (std::uint32_t idx = tid; idx < total_u4; idx += Warps * 32U) {
            const std::uint32_t ti = idx / kU4PerRow;
            const std::uint32_t u4i = idx - ti * kU4PerRow;
            const std::uint32_t t = t0 + ti;
            std::uint32_t slot = t;
            if (sparse_lists != nullptr && shared_sparse_list) {
                slot = (t >= base_sparse_cnt) ? (pos0 + (t - base_sparse_cnt)) : sparse_lists[t];
            } else if (window != 0U) {
                slot = (u_begin + t) & ring_mask;
            }
            const uint4* src = reinterpret_cast<const uint4*>(latent + static_cast<std::size_t>(slot) * kMlaRow);
            cp_async_cg_16(reinterpret_cast<uint4*>(s_kv[buf_idx][ti]) + u4i, src + u4i);
        }
        cp_async_commit();
    };

    const std::uint32_t num_tiles = (t_end - t_begin + kMlaTileK - 1U) / kMlaTileK;
    issue_kv_tile(t_begin, 0U);

    for (std::uint32_t tile = 0U; tile < num_tiles; ++tile) {
        const std::uint32_t t0 = t_begin + tile * kMlaTileK;
        const std::uint32_t tk_n = (t_end - t0 < kMlaTileK) ? (t_end - t0) : kMlaTileK;
        const unsigned cur = tile & 1U;
        if (tile + 1U < num_tiles) {
            issue_kv_tile(t0 + kMlaTileK, cur ^ 1U);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (valid) {
            for (std::uint32_t ti = 0U; ti < tk_n; ++ti) {
                const std::uint32_t t = t0 + ti;
                if (t < r_min_t || t >= r_max_t) continue;
                const std::uint16_t* kptr = s_kv[cur][ti];
                float kv_lat[16];
                float dot = 0.0F;
#pragma unroll
                for (unsigned i = 0U; i < 16U; ++i) {
                    const float kv = bf16_u16_to_f32(kptr[lane + i * 32U]);
                    kv_lat[i] = kv;
                    dot = __fmaf_rn(qreg[i], kv, dot);
                }
                dot = __fmaf_rn(qreg[16], bf16_u16_to_f32(kptr[lane + 16U * 32U]), dot);
                dot = __fmaf_rn(qreg[17], bf16_u16_to_f32(kptr[lane + 17U * 32U]), dot);

                const float score = warp_sum(dot) * scale;
                const float m_new = (score > m) ? score : m;
                const float alpha = (l > 0.0F) ? ::strix::numeric::declared_exp(m - m_new) : 0.0F;
                const float p = ::strix::numeric::declared_exp(score - m_new);
                l = l * alpha + p;
                m = m_new;
#pragma unroll
                for (unsigned i = 0U; i < 16U; ++i) {
                    oreg[i] = __fmaf_rn(p, kv_lat[i], oreg[i] * alpha);
                }
            }
        }
        if (tile + 1U < num_tiles) __syncthreads();
    }

    if (!valid) return;

    if (num_splits == 1U) {
        const float sink = sinks[h];
        const float m_fin = (l > 0.0F && m > sink) ? m : sink;
        const float alpha = (l > 0.0F) ? ::strix::numeric::declared_exp(m - m_fin) : 0.0F;
        const float l_fin = ::strix::numeric::declared_exp(sink - m_fin) + l * alpha;
        const float inv_l = 1.0F / l_fin;
        float* dst = out + (static_cast<std::size_t>(r) * heads + h) * kMlaLat;
#pragma unroll
        for (unsigned i = 0U; i < 16U; ++i) {
            dst[lane + i * 32U] = __fmaf_rn(oreg[i], alpha, 0.0F) * inv_l;
        }
    } else {
        const std::size_t sp_idx = (static_cast<std::size_t>(r) * heads + h) * num_splits + sp;
        if (lane == 0U) {
            split_m[sp_idx] = m;
            split_l[sp_idx] = l;
        }
        float* dst = split_o + sp_idx * kMlaLat;
#pragma unroll
        for (unsigned i = 0U; i < 16U; ++i) {
            dst[lane + i * 32U] = oreg[i];
        }
    }
}

template <bool Vec4>
__global__ __launch_bounds__(128) void mla_attn_reduce_kernel(
    const float* __restrict__ split_m, const float* __restrict__ split_l,
    const float* __restrict__ split_o, const float* __restrict__ sinks,
    float* __restrict__ out, std::uint32_t heads, std::uint32_t num_splits) {
    const std::uint32_t h = blockIdx.x;
    const std::uint32_t r = blockIdx.y;
    const std::size_t base_sp = (static_cast<std::size_t>(r) * heads + h) * num_splits;

    __shared__ float s_w[64];
    __shared__ float s_inv_l;
    if (threadIdx.x == 0U) {
        float m_fin = sinks[h];
        for (std::uint32_t sp = 0U; sp < num_splits; ++sp) {
            const float ms = split_m[base_sp + sp];
            if (split_l[base_sp + sp] > 0.0F && ms > m_fin) m_fin = ms;
        }
        float l_fin = ::strix::numeric::declared_exp(sinks[h] - m_fin);
        for (std::uint32_t sp = 0U; sp < num_splits; ++sp) {
            const float ls = split_l[base_sp + sp];
            if (ls > 0.0F) {
                const float w = ::strix::numeric::declared_exp(split_m[base_sp + sp] - m_fin);
                s_w[sp] = w;
                l_fin = l_fin + ls * w;
            } else {
                s_w[sp] = 0.0F;
            }
        }
        s_inv_l = 1.0F / l_fin;
    }
    __syncthreads();

    const float inv_l = s_inv_l;
    float* dst = out + (static_cast<std::size_t>(r) * heads + h) * kMlaLat;
    if constexpr (Vec4) {
        if (threadIdx.x < (kMlaLat >> 2U)) {
            const std::uint32_t d4 = threadIdx.x;
            float4 acc = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
            for (std::uint32_t sp = 0U; sp < num_splits; ++sp) {
                const float w = s_w[sp];
                if (w > 0.0F) {
                    const float4 v = reinterpret_cast<const float4*>(split_o + (base_sp + sp) * kMlaLat)[d4];
                    acc.x = __fmaf_rn(v.x, w, acc.x);
                    acc.y = __fmaf_rn(v.y, w, acc.y);
                    acc.z = __fmaf_rn(v.z, w, acc.z);
                    acc.w = __fmaf_rn(v.w, w, acc.w);
                }
            }
            reinterpret_cast<float4*>(dst)[d4] = make_float4(acc.x * inv_l, acc.y * inv_l, acc.z * inv_l, acc.w * inv_l);
        }
    } else {
        for (std::uint32_t d = threadIdx.x; d < kMlaLat; d += 128U) {
            float acc = 0.0F;
            for (std::uint32_t sp = 0U; sp < num_splits; ++sp) {
                const float w = s_w[sp];
                if (w > 0.0F) {
                    acc = __fmaf_rn(split_o[(base_sp + sp) * kMlaLat + d], w, acc);
                }
            }
            dst[d] = acc * inv_l;
        }
    }
}

// BF16 Tensor Core Multi-Query FlashMLA Prefill Kernel (legacy v1 rollback: BM=32 queries x BN=32 keys, 1 head/CTA):
//   - Shares every 32-key KV tile across 32 query rows using mma.sync.aligned.m16n8k16.f32.bf16.bf16.f32.
//   - Supports both causal dense (window == 0) and sliding window ring (window > 0, ring_mask) + learnable sinks + d_pos0.
//   - Static SMEM = 43.6 KB (< 48 KB -> 2 CTAs/SM on sm_120 without cudaFuncSetAttribute).
__global__ __launch_bounds__(256) void mla_attn_flash_bf16_kernel(
    const std::uint16_t* __restrict__ qt, const std::uint16_t* __restrict__ latent,
    const float* __restrict__ sinks, float* __restrict__ out,
    std::uint32_t rows, std::uint32_t heads, std::uint32_t pos0_arg,
    std::uint32_t window, std::uint32_t ring_mask, float scale,
    const std::uint32_t* __restrict__ d_pos0, bool swa_align) {
    const std::uint32_t q_row0 = blockIdx.x * 32U;
    const std::uint32_t h = blockIdx.y;
    if (q_row0 >= rows || h >= heads) return;

    const std::uint32_t pos0 = (d_pos0 != nullptr) ? *d_pos0 : pos0_arg;
    const std::uint32_t q_count = (rows - q_row0 < 32U) ? (rows - q_row0) : 32U;
    const std::uint32_t q_pos_first = pos0 + q_row0;
    const std::uint32_t q_pos_last = q_pos_first + q_count - 1U;
    const std::uint32_t kv_end = q_pos_last + 1U;
    const std::uint32_t kv_begin_raw =
        (window > 0U && q_pos_first + 1U > window) ? (q_pos_first + 1U - window) : 0U;
    const std::uint32_t kv_begin = (window > 0U && swa_align) ? (kv_begin_raw & ~31U) : kv_begin_raw;

    __shared__ __align__(16) std::uint16_t s_q[32][584];
    union KvOrScores {
        __align__(16) std::uint16_t kv[32][72];
        float s[32][32];
    };
    __shared__ KvOrScores sm;
    __shared__ __align__(8) std::uint16_t s_p[32][36];
    __shared__ float s_m[32];
    __shared__ float s_l[32];
    __shared__ float s_alpha[32];

    const unsigned t = threadIdx.x;
    const unsigned warp = t >> 5U;
    const unsigned lane = t & 31U;
    const unsigned wm = warp >> 2U;     // 0..1 (rows 0..15, 16..31)
    const unsigned wn = warp & 3U;      // 0..3 (8-col / 16-col groups)
    const unsigned gid = lane >> 2U;
    const unsigned tig = lane & 3U;

    // 1. Load Q[32][576] BF16 into s_q ONCE per CTA (2304 uint4 = 9 per thread).
    for (unsigned idx = t; idx < 32U * 72U; idx += 256U) {
        const unsigned r = idx / 72U;
        const unsigned c8 = idx - r * 72U;
        const std::uint32_t qr = q_row0 + r;
        uint4 v = make_uint4(0U, 0U, 0U, 0U);
        if (qr < rows) {
            v = __ldg(reinterpret_cast<const uint4*>(
                          qt + (static_cast<std::size_t>(qr) * heads + h) * kMlaRow) +
                      c8);
        }
        reinterpret_cast<uint4*>(s_q[r])[c8] = v;
    }
    if (t < 32U) {
        s_m[t] = -3.402823466e+38F;
        s_l[t] = 0.0F;
        s_alpha[t] = 0.0F;
    }
    __syncthreads();

    float o_acc[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) o_acc[i][j] = 0.0F;

    // 2. Sweep KV tiles [kv_begin .. kv_end) in 32-key blocks.
    for (std::uint32_t t0 = kv_begin; t0 < kv_end; t0 += 32U) {
        // Phase 1: S[32][32] = Q[32][576] x K[32][576]^T in 9 strips of BK=64.
        float s_acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        for (unsigned d0 = 0U; d0 < kMlaRow; d0 += 64U) {
            {
                const unsigned ti = t >> 3U;
                const unsigned c8 = t & 7U;
                const std::uint32_t tk = t0 + ti;
                uint4 v = make_uint4(0U, 0U, 0U, 0U);
                if (tk >= kv_begin_raw && tk < kv_end) {
                    const std::uint32_t slot = (window > 0U) ? (tk & ring_mask) : tk;
                    v = __ldg(reinterpret_cast<const uint4*>(
                                  latent + static_cast<std::size_t>(slot) * kMlaRow + d0) +
                              c8);
                }
                reinterpret_cast<uint4*>(sm.kv[ti])[c8] = v;
            }
            __syncthreads();

            const unsigned r_lo = wm * 16U + gid;
            const unsigned r_hi = r_lo + 8U;
            const unsigned k_row = wn * 8U + gid;
#pragma unroll
            for (unsigned k16 = 0U; k16 < 64U; k16 += 16U) {
                const auto* ql = reinterpret_cast<const std::uint32_t*>(s_q[r_lo] + d0 + k16);
                const auto* qh = reinterpret_cast<const std::uint32_t*>(s_q[r_hi] + d0 + k16);
                const auto* kr = reinterpret_cast<const std::uint32_t*>(sm.kv[k_row] + k16);
                ::strix::cuda::core::ptx::mma_bf16(
                    s_acc, ql[tig], qh[tig], ql[4U + tig], qh[4U + tig], kr[tig], kr[4U + tig]);
            }
            __syncthreads();
        }

        // Write S[32][32] into sm.s (all threads finished reading sm.kv at the barrier above).
        {
            const unsigned r_lo = wm * 16U + gid;
            const unsigned c_lo = wn * 8U + 2U * tig;
            sm.s[r_lo][c_lo] = s_acc[0];
            sm.s[r_lo][c_lo + 1U] = s_acc[1];
            sm.s[r_lo + 8U][c_lo] = s_acc[2];
            sm.s[r_lo + 8U][c_lo + 1U] = s_acc[3];
        }
        __syncthreads();

        // Phase 2: Online softmax across 32 keys (1 warp = 32 lanes = all 32 keys for 4 rows/warp!).
        for (unsigned r = warp; r < 32U; r += 8U) {
            const std::uint32_t qr = q_row0 + r;
            const std::uint32_t q_pos = pos0 + qr;
            const std::uint32_t r_max_t = q_pos + 1U;
            const std::uint32_t r_min_t = (window > 0U && r_max_t > window) ? (r_max_t - window) : 0U;
            const std::uint32_t tk = t0 + lane;
            const bool valid_key = (qr < rows) && (tk >= r_min_t) && (tk < r_max_t);
            const unsigned any_valid = __ballot_sync(kFullMask, valid_key);
            if (any_valid == 0U) {
                if (lane == 0U) s_alpha[r] = 1.0F;
                s_p[r][lane] = 0U;
            } else {
                const float score = valid_key ? (sm.s[r][lane] * scale) : -3.402823466e+38F;
                float rmax = score;
#pragma unroll
                for (int d = 16; d > 0; d >>= 1) {
                    const float o = __shfl_xor_sync(kFullMask, rmax, d, 32);
                    rmax = (o > rmax) ? o : rmax;
                }
                const float m_old = s_m[r];
                const float l_old = s_l[r];
                const float m_new = (l_old > 0.0F && m_old > rmax) ? m_old : rmax;
                const float alpha = (l_old > 0.0F) ? __expf(m_old - m_new) : 0.0F;
                const float p_val = valid_key ? __expf(score - m_new) : 0.0F;
                const float rsum = warp_sum(p_val);
                if (lane == 0U) {
                    s_m[r] = m_new;
                    s_l[r] = l_old * alpha + rsum;
                    s_alpha[r] = alpha;
                }
                s_p[r][lane] = f32_to_bf16_u16(p_val);
            }
        }
        __syncthreads();

        // Rescale running O accumulators.
        {
            const float a_lo = s_alpha[wm * 16U + gid];
            const float a_hi = s_alpha[wm * 16U + gid + 8U];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                o_acc[i][0] *= a_lo;
                o_acc[i][1] *= a_lo;
                o_acc[i][2] *= a_hi;
                o_acc[i][3] *= a_hi;
            }
        }

        // Phase 3: O[32][512] += P[32][32] x V[32][512] in 8 strips of 64 output dims.
        for (unsigned strip = 0U; strip < 8U; ++strip) {
            const unsigned d0 = strip * 64U;
            {
                const unsigned ti = t >> 3U;
                const unsigned c8 = t & 7U;
                const std::uint32_t tk = t0 + ti;
                uint4 v = make_uint4(0U, 0U, 0U, 0U);
                if (tk >= kv_begin_raw && tk < kv_end) {
                    const std::uint32_t slot = (window > 0U) ? (tk & ring_mask) : tk;
                    v = __ldg(reinterpret_cast<const uint4*>(
                                  latent + static_cast<std::size_t>(slot) * kMlaRow + d0) +
                              c8);
                }
                reinterpret_cast<uint4*>(sm.kv[ti])[c8] = v;
            }
            __syncthreads();

            const unsigned r_lo = wm * 16U + gid;
            const unsigned r_hi = r_lo + 8U;
#pragma unroll
            for (unsigned k16 = 0U; k16 < 32U; k16 += 16U) {
                const auto* pl = reinterpret_cast<const std::uint32_t*>(s_p[r_lo] + k16);
                const auto* ph = reinterpret_cast<const std::uint32_t*>(s_p[r_hi] + k16);
                const std::uint32_t a0 = pl[tig];
                const std::uint32_t a1 = ph[tig];
                const std::uint32_t a2 = pl[4U + tig];
                const std::uint32_t a3 = ph[4U + tig];
#pragma unroll
                for (unsigned nt = 0U; nt < 2U; ++nt) {
                    const unsigned col = wn * 16U + nt * 8U + gid;
                    const std::uint32_t b0 =
                        static_cast<std::uint32_t>(sm.kv[k16 + 2U * tig][col]) |
                        (static_cast<std::uint32_t>(sm.kv[k16 + 2U * tig + 1U][col]) << 16U);
                    const std::uint32_t b1 =
                        static_cast<std::uint32_t>(sm.kv[k16 + 8U + 2U * tig][col]) |
                        (static_cast<std::uint32_t>(sm.kv[k16 + 8U + 2U * tig + 1U][col]) << 16U);
                    ::strix::cuda::core::ptx::mma_bf16(o_acc[strip * 2U + nt], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }
    }

    // 3. Final sink + softmax normalization epilogue.
    const float sink = sinks[h];
    const unsigned r_lo = wm * 16U + gid;
    const unsigned r_hi = r_lo + 8U;
    auto finish_scale = [&](unsigned r) -> float {
        const float m = s_m[r];
        const float l = s_l[r];
        const float m_fin = (l > 0.0F && m > sink) ? m : sink;
        const float alpha = (l > 0.0F) ? __expf(m - m_fin) : 0.0F;
        const float l_fin = __expf(sink - m_fin) + l * alpha;
        return alpha / l_fin;
    };
    const float sc_lo = (q_row0 + r_lo < rows) ? finish_scale(r_lo) : 0.0F;
    const float sc_hi = (q_row0 + r_hi < rows) ? finish_scale(r_hi) : 0.0F;
    const bool v_lo = (q_row0 + r_lo < rows);
    const bool v_hi = (q_row0 + r_hi < rows);
    float* dst_lo = v_lo ? (out + (static_cast<std::size_t>(q_row0 + r_lo) * heads + h) * kMlaLat) : nullptr;
    float* dst_hi = v_hi ? (out + (static_cast<std::size_t>(q_row0 + r_hi) * heads + h) * kMlaLat) : nullptr;

#pragma unroll
    for (unsigned strip = 0U; strip < 8U; ++strip) {
#pragma unroll
        for (unsigned nt = 0U; nt < 2U; ++nt) {
            const std::uint32_t d_col = strip * 64U + wn * 16U + nt * 8U + 2U * tig;
            const unsigned oi = strip * 2U + nt;
            if (v_lo) {
                dst_lo[d_col] = o_acc[oi][0] * sc_lo;
                dst_lo[d_col + 1U] = o_acc[oi][1] * sc_lo;
            }
            if (v_hi) {
                dst_hi[d_col] = o_acc[oi][2] * sc_hi;
                dst_hi[d_col + 1U] = o_acc[oi][3] * sc_hi;
            }
        }
    }
}

// BF16 Tensor Core Multi-Query FlashMLA Prefill Kernel v2 (BM=64 flattened queries x BN=32 keys, 8 warps = 4M x 2D):
//   - Flattens (row, head) into contiguous query rows so H=64 packs 1 token x 64 heads (0% mask waste) and H=32 packs
//     2 tokens x 32 heads (0.05% mask waste) with contiguous Q reads & streaming O writes and reverse-CTA causal balance.
//   - 4 M-warps (16 rows each) x 2 D-warps (256 lat + 32 rope = 288 Q-dims each): holds Q (72 regs) and O (128 regs)
//     permanently in registers (255 regs/thread -> 0 spills, 0 B s_q SMEM).
//   - Double-buffers the entire [32 keys x 576 dims] latent tile once per tile via 16B cp.async.cg into XOR-swizzled
//     SMEM (zero Phase-3 global KV reload, 100% memory-compute overlap).
//   - 2-way simultaneous score reduction needs only 1 lightweight 2-warp bar.sync 64 (0 RMW pass, 0 idle warps!).
//   - Software-pipelined ldmatrix.x4 (K & P, even-paired M1/M2 swap -> 0 MOVs) & ldmatrix.x4.trans (V, k16-outer -> 0 RAW
//     accumulator stalls), log2-domain hardware ex2.approx.ftz + cvt.rn.bf16, interior unmasked fast path.
//   - Slashes full-CTA __syncthreads() from 36 -> 1 per 32 keys (+ 2 lightweight 2-warp bar.sync 64 per M-group).
//   - Supports d_pos0 != nullptr natively (CUDA Graph capturable) + causal dense + SWA ring + learnable sinks.
struct FlashMlaV2Smem {
    uint4 kv[2][9][32][8];      // 73,728 B: 2 stages x 9 panels (8 lat + 1 rope) x 32 keys x 8 uint4 (XOR swizzled)
    float2 red[2][64][16];      // 16,384 B: 2 simultaneous D-warp score buffers x 64 rows x 16 float2 (XOR swizzled)
    uint4 p[64][4];             //  4,096 B: 64 rows x 32 BF16 softmax weights (XOR swizzled)
    float m[64];                //    256 B
    float l[64];                //    256 B
    float alpha[64];            //    256 B
    std::uint32_t rmin[64];     //    256 B
    std::uint32_t rmax[64];     //    256 B
};
static_assert(sizeof(FlashMlaV2Smem) == 95488U);

struct FlashMlaSparse32Smem {
    uint4 kv[2][9][32][8];      // 73,728 B: 2 stages x 9 panels (8 lat + 1 rope) x 32 keys x 8 uint4 (XOR swizzled)
    float2 red[4][32][16];      // 16,384 B: 4 simultaneous D-warp score buffers x 32 heads x 16 float2 (XOR swizzled)
    uint4 p[32][4];             //  2,048 B: 32 heads x 32 BF16 softmax weights (XOR swizzled)
    float m[32];                //    128 B
    float l[32];                //    128 B
    float alpha[32];            //    128 B
};
static_assert(sizeof(FlashMlaSparse32Smem) == 92544U);

__device__ __forceinline__ void bar_sync_64_wm(unsigned wm) {
    if (wm == 0U) {
        asm volatile("bar.sync 1, 64;\n" ::: "memory");
    } else if (wm == 1U) {
        asm volatile("bar.sync 2, 64;\n" ::: "memory");
    } else if (wm == 2U) {
        asm volatile("bar.sync 3, 64;\n" ::: "memory");
    } else {
        asm volatile("bar.sync 4, 64;\n" ::: "memory");
    }
}

__device__ __forceinline__ void bar_sync_128_wm(unsigned wm) {
    if (wm == 0U) {
        asm volatile("bar.sync 1, 128;\n" ::: "memory");
    } else {
        asm volatile("bar.sync 2, 128;\n" ::: "memory");
    }
}

__device__ __forceinline__ void ldsm_x4_u32(unsigned (&r)[4], std::uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void ldsm_x4_trans_u32(unsigned (&r)[4], std::uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void mma_bf16_sched(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                               unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ std::uint16_t f32_to_bf16_rn_ptx(float x) {
    std::uint16_t out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float fast_exp2f(float x) {
    float out;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ void st_global_cs_f2(float* ptr, float x, float y) {
    asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};\n" :: "l"(ptr), "f"(x), "f"(y));
}

// Quad-shuffle register-to-A8 epilogue helper for FlashMLA v2 (zero SMEM, zero barriers, 0-ULP vs launch_quantize_a8).
// Four lanes (tig = 0..3, same gid) collectively hold 32 contiguous latent columns [32*grp .. 32*grp+31] across 4 oi pairs.
__device__ __forceinline__ void flash_mla_store_a8_group32(
    const float vals[8], bool valid, std::size_t q_row, std::uint32_t grp_idx, unsigned tig,
    std::int8_t* __restrict__ out_a8_codes, float* __restrict__ out_a8_deltas) {
    float amax = 0.0F;
#pragma unroll
    for (unsigned k = 0U; k < 8U; ++k) {
        const float a = fabsf(vals[k]);
        amax = (a > amax) ? a : amax;
    }
    {
        const float o1 = __shfl_xor_sync(kFullMask, amax, 1U);
        amax = (o1 > amax) ? o1 : amax;
        const float o2 = __shfl_xor_sync(kFullMask, amax, 2U);
        amax = (o2 > amax) ? o2 : amax;
    }
    if (!valid) return;
    const bool tiny = (amax > 0.0F) && (amax < 0x1p-119F);
    const float delta = (amax == 0.0F || tiny) ? 1.0F : (amax / 127.0F);
    std::int8_t* c_dst = out_a8_codes + (q_row * 16U + grp_idx) * 32U;
#pragma unroll
    for (unsigned j = 0U; j < 4U; ++j) {
        const float r0 = tiny ? 0.0F : rintf(vals[2U * j + 0U] / delta);
        const float l0 = (-127.0F < r0) ? r0 : -127.0F;
        const auto q0 = static_cast<std::uint8_t>(static_cast<std::int8_t>(l0 < 127.0F ? l0 : 127.0F));
        const float r1 = tiny ? 0.0F : rintf(vals[2U * j + 1U] / delta);
        const float l1 = (-127.0F < r1) ? r1 : -127.0F;
        const auto q1 = static_cast<std::uint8_t>(static_cast<std::int8_t>(l1 < 127.0F ? l1 : 127.0F));
        const std::uint32_t col = j * 8U + 2U * tig;
        *reinterpret_cast<std::uint16_t*>(c_dst + col) =
            static_cast<std::uint16_t>(q0) | (static_cast<std::uint16_t>(q1) << 8U);
    }
    if (tig == 0U) {
        out_a8_deltas[q_row * 16U + grp_idx] = delta;
    }
}

// SparseMode:
//   0 = dense causal / sliding window ring (BM=64 flattened queries x BN=32 keys, reverse-CTA causal balance)
//   1 = shared sparse list (BM=64 flattened queries x BN=32 keys, sparse_lists[0..cnt-1] + causal suffix pos0..pos0+r)
//   2 = per-row sparse for heads > 32 (BM=64 heads of one row per CTA, grid=(rows, ceil(heads/64), 1))
template <int SparseMode>
__global__ __launch_bounds__(256, 1) void mla_attn_flash_bf16_v2_kernel(
    const std::uint16_t* __restrict__ qt, const std::uint16_t* __restrict__ latent,
    const float* __restrict__ sinks, float* __restrict__ out,
    const std::uint32_t* __restrict__ sparse_lists, const std::uint32_t* __restrict__ sparse_counts,
    std::uint32_t list_stride, std::uint32_t rows, std::uint32_t heads, std::uint32_t pos0_arg,
    std::uint32_t window, std::uint32_t ring_mask, float scale,
    const std::uint32_t* __restrict__ d_pos0, bool swa_align,
    std::int8_t* __restrict__ out_a8_codes, float* __restrict__ out_a8_deltas, bool out_a8_only) {
    const std::uint32_t total_q = rows * heads;
    std::uint32_t q_idx0 = 0U;
    std::uint32_t row_id = 0U;
    std::uint32_t head_base = 0U;
    if constexpr (SparseMode == 2) {
        row_id = blockIdx.x;
        head_base = blockIdx.y * 64U;
        if (row_id >= rows || head_base >= heads) return;
        q_idx0 = row_id * heads + head_base;
    } else {
        const std::uint32_t cta = gridDim.x - 1U - blockIdx.x;
        q_idx0 = cta * 64U;
        if (q_idx0 >= total_q) return;
    }

    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm = *reinterpret_cast<FlashMlaV2Smem*>(smem_raw);
    const std::uint32_t smem_base = ::strix::cuda::core::ptx::smem_addr(smem_raw);

    const std::uint32_t pos0 = (d_pos0 != nullptr) ? *d_pos0 : pos0_arg;
    std::uint32_t kv_begin = 0U;
    std::uint32_t kv_begin_raw = 0U;
    std::uint32_t kv_end = 0U;
    std::uint32_t cta_max_rmin = 0U;
    std::uint32_t cta_min_rmax = 0U;
    std::uint32_t base_sparse_cnt = 0U;
    const std::uint32_t* row_list = nullptr;
    if constexpr (SparseMode == 0) {
        const std::uint32_t q_count = (total_q - q_idx0 < 64U) ? (total_q - q_idx0) : 64U;
        const std::uint32_t r_first = q_idx0 / heads;
        const std::uint32_t r_last = (q_idx0 + q_count - 1U) / heads;
        kv_end = pos0 + r_last + 1U;
        kv_begin_raw = (window > 0U && pos0 + r_first + 1U > window) ? (pos0 + r_first + 1U - window) : 0U;
        // Chunk-invariant SWA tile start:
        //   - When (heads & 63U) == 0U (e.g., Hy4.1 SWA H=64), every BM=64 CTA owns a single token row
        //     (r_first == r_last == q_pos - pos0), so kv_begin_raw = max(0, q_pos + 1 - window) is already an
        //     exact chunk-invariant absolute key boundary (keeping 16 unmasked tiles at W=512, zero extra tiles).
        //   - When (heads & 63U) != 0U (multi-row CTAs such as H=32, 48, 13), CTA row packing phase depends on
        //     (pos0 * heads) % 64; aligning kv_begin = kv_begin_raw & ~31U pins every 32-key tile to absolute
        //     key boundaries [32*k .. 32*k + 31] regardless of chunk size or pos0.
        const bool need_align = swa_align && ((heads & 63U) != 0U);
        kv_begin = (window > 0U && need_align) ? (kv_begin_raw & ~31U) : kv_begin_raw;
        cta_max_rmin = (window > 0U && pos0 + r_last + 1U > window) ? (pos0 + r_last + 1U - window) : 0U;
        cta_min_rmax = (q_count == 64U) ? (pos0 + r_first + 1U) : 0U;
    } else if constexpr (SparseMode == 1) {
        const std::uint32_t q_count = (total_q - q_idx0 < 64U) ? (total_q - q_idx0) : 64U;
        const std::uint32_t r_first = q_idx0 / heads;
        const std::uint32_t r_last = (q_idx0 + q_count - 1U) / heads;
        base_sparse_cnt = sparse_counts[0];
        row_list = sparse_lists;
        kv_begin = 0U;
        kv_end = base_sparse_cnt + r_last + 1U;
        cta_max_rmin = 0U;
        cta_min_rmax = (q_count == 64U) ? (base_sparse_cnt + r_first + 1U) : 0U;
    } else {
        row_list = sparse_lists + static_cast<std::size_t>(row_id) * list_stride;
        kv_begin = 0U;
        kv_end = sparse_counts[row_id];
        cta_max_rmin = 0U;
        cta_min_rmax = kv_end;
    }
    const std::uint32_t num_tiles = (kv_end > kv_begin) ? ((kv_end - kv_begin + 31U) >> 5U) : 0U;

    const unsigned t = threadIdx.x;
    const unsigned warp = t >> 5U;    // 0..7 (8 warps = 4M x 2D)
    const unsigned lane = t & 31U;    // 0..31
    const unsigned wm = warp >> 1U;   // 0..3 (16 query rows each -> BM=64)
    const unsigned wd = warp & 1U;    // 0..1 (256 lat + 32 rope = 288 Q-dims each)
    const unsigned gid = lane >> 2U;  // 0..7
    const unsigned tig = lane & 3U;   // 0..3

    // 1. Precompute per-row softmax state & causal/SWA/sparse bounds once in SMEM (0 inner-loop UDIVs).
    if (t < 64U) {
        sm.m[t] = -3.402823466e+38F;
        sm.l[t] = 0.0F;
        sm.alpha[t] = 1.0F;
        if constexpr (SparseMode == 2) {
            sm.rmin[t] = 0U;
            sm.rmax[t] = kv_end;
        } else {
            const std::uint32_t qi = q_idx0 + t;
            if (qi < total_q) {
                const std::uint32_t qr = qi / heads;
                if constexpr (SparseMode == 0) {
                    const std::uint32_t r_max_t = pos0 + qr + 1U;
                    const std::uint32_t r_min_t = (window > 0U && r_max_t > window) ? (r_max_t - window) : 0U;
                    sm.rmin[t] = r_min_t;
                    sm.rmax[t] = r_max_t;
                } else {
                    sm.rmin[t] = 0U;
                    sm.rmax[t] = base_sparse_cnt + qr + 1U;
                }
            } else {
                sm.rmin[t] = 1U;
                sm.rmax[t] = 0U;
            }
        }
    }

    // Async KV loader: 256 threads uniformly load 9 x [32 keys x 64 BF16] panels via 16B cp.async.cg.
    constexpr std::uint32_t kKvStageBytes = 9U * 32U * 8U * 16U;  // 36,864 B
    constexpr std::uint32_t kKvPanelBytes = 32U * 8U * 16U;       //  4,096 B
    const unsigned cp_row = t >> 3U;                              // 0..31
    const unsigned cp_sub = t & 7U;                               // 0..7
    const unsigned cp_swz = cp_sub ^ (cp_row & 7U);
    const std::uint32_t cp_row_off = (cp_row * 8U + cp_swz) * 16U;

    auto issue_kv_stage = [&](unsigned stage, std::uint32_t tile_t0, std::uint32_t min_valid_tk) {
        const std::uint32_t tk = tile_t0 + cp_row;
        const bool valid = (tk >= min_valid_tk) && (tk < kv_end);
        std::uint32_t slot = 0U;
        if (valid) {
            if constexpr (SparseMode == 0) {
                slot = (window > 0U) ? (tk & ring_mask) : tk;
            } else if constexpr (SparseMode == 1) {
                slot = (tk < base_sparse_cnt) ? __ldg(row_list + tk) : (pos0 + (tk - base_sparse_cnt));
            } else {
                slot = __ldg(row_list + tk);
            }
        }
        const uint4* src_row = reinterpret_cast<const uint4*>(
            latent + static_cast<std::size_t>(slot) * kMlaRow);
        const std::uint32_t dst_stage = smem_base + stage * kKvStageBytes + cp_row_off;
#pragma unroll
        for (unsigned blk = 0U; blk < 9U; ++blk) {
            ::strix::cuda::core::ptx::cp_async16_zfill(
                dst_stage + blk * kKvPanelBytes, src_row + blk * 8U + cp_sub, valid);
        }
        ::strix::cuda::core::ptx::cp_async_commit();
    };

    // Kick off KV tile 0 asynchronously BEFORE loading Q into registers (free prologue overlap!).
    if (num_tiles > 0U) {
        issue_kv_stage(0U, kv_begin, kv_begin_raw);
    }

    // 2. Load Q permanently into registers (18 K-tiles x 4 = 72 regs/thread; 0 B s_q SMEM).
    std::uint32_t q_reg[18][4];
    const unsigned r_lo = wm * 16U + gid;
    const unsigned r_hi = r_lo + 8U;
    {
        const std::uint32_t q_lo = q_idx0 + r_lo;
        const std::uint32_t q_hi = q_idx0 + r_hi;
        const bool v_lo = (SparseMode == 2) ? (head_base + r_lo < heads) : (q_lo < total_q);
        const bool v_hi = (SparseMode == 2) ? (head_base + r_hi < heads) : (q_hi < total_q);
        const std::uint32_t* ql_base = v_lo
            ? reinterpret_cast<const std::uint32_t*>(qt + static_cast<std::size_t>(q_lo) * kMlaRow)
            : nullptr;
        const std::uint32_t* qh_base = v_hi
            ? reinterpret_cast<const std::uint32_t*>(qt + static_cast<std::size_t>(q_hi) * kMlaRow)
            : nullptr;
        const unsigned lat_u32_base = wd * 128U;
#pragma unroll
        for (unsigned kt = 0U; kt < 16U; ++kt) {
            const unsigned off = lat_u32_base + kt * 8U;
            q_reg[kt][0] = v_lo ? __ldg(ql_base + off + tig) : 0U;
            q_reg[kt][1] = v_hi ? __ldg(qh_base + off + tig) : 0U;
            q_reg[kt][2] = v_lo ? __ldg(ql_base + off + 4U + tig) : 0U;
            q_reg[kt][3] = v_hi ? __ldg(qh_base + off + 4U + tig) : 0U;
        }
        const unsigned rope_u32_base = 256U + wd * 16U;
#pragma unroll
        for (unsigned kt = 0U; kt < 2U; ++kt) {
            const unsigned off = rope_u32_base + kt * 8U;
            q_reg[16U + kt][0] = v_lo ? __ldg(ql_base + off + tig) : 0U;
            q_reg[16U + kt][1] = v_hi ? __ldg(qh_base + off + tig) : 0U;
            q_reg[16U + kt][2] = v_lo ? __ldg(ql_base + off + 4U + tig) : 0U;
            q_reg[16U + kt][3] = v_hi ? __ldg(qh_base + off + 4U + tig) : 0U;
        }
    }

    float o_acc[32][4];
#pragma unroll
    for (unsigned i = 0U; i < 32U; ++i) {
#pragma unroll
        for (unsigned j = 0U; j < 4U; ++j) o_acc[i][j] = 0.0F;
    }

    // Per-warp running row max in registers (8 rows/warp) + 8-bit init mask (0 sm.m/sm.l reads on lanes 1..31!).
    float m_reg[8];
#pragma unroll
    for (unsigned i = 0U; i < 8U; ++i) m_reg[i] = -3.402823466e+38F;
    std::uint32_t row_init_mask = 0U;

    if (num_tiles == 0U) {
        __syncthreads();
    }

    constexpr float kLog2E = 1.4426950408889634F;
    const float scale_log2 = scale * kLog2E;
    const unsigned red_swz = (r_lo & 3U) << 2U;
    // M1/M2-swapped K ldmatrix mapping so (k[0],k[1]) and (k[2],k[3]) are contiguous even pairs -> 0 MOVs!
    const unsigned k_row = ((lane >> 1U) & 8U) | (lane & 7U);
    const unsigned k_sub = (lane >> 3U) & 1U;
    const unsigned k_rswz = k_row & 7U;
    const unsigned v_row = lane & 15U;
    const unsigned v_sub = (lane >> 4U) & 1U;
    const unsigned v_rswz = v_row & 7U;
    const std::uint32_t kv_wd_lat_base = smem_base + wd * 4U * kKvPanelBytes;
    const unsigned p_ld_row = wm * 16U + v_row;
    const unsigned p_ld_swz = (p_ld_row >> 1U) & 3U;
    const std::uint32_t p_addr0 = ::strix::cuda::core::ptx::smem_addr(&sm.p[p_ld_row][v_sub ^ p_ld_swz]);

    // 3. Double-buffered KV tile loop: 1 full-CTA __syncthreads() + 2 lightweight 2-warp bar.sync 64 per 32 keys.
    for (std::uint32_t tile = 0U; tile < num_tiles; ++tile) {
        const unsigned cur = tile & 1U;
        const unsigned nxt = cur ^ 1U;
        const std::uint32_t t0 = kv_begin + tile * 32U;

        ::strix::cuda::core::ptx::cp_async_wait<0>();
        __syncthreads();

        if (tile + 1U < num_tiles) {
            issue_kv_stage(nxt, t0 + 32U, 0U);
        }

        const std::uint32_t stage_off = cur * kKvStageBytes;
        const std::uint32_t lat_cur_base = kv_wd_lat_base + stage_off;
        const std::uint32_t rope_cur_base = smem_base + 8U * kKvPanelBytes + stage_off;

        // Phase 1: Partial S[16][32] = Q_slice[16][288] x K_slice[32][288]^T (software-pipelined ldmatrix.x4).
        float s_acc[4][4] = {
            {0.0F, 0.0F, 0.0F, 0.0F},
            {0.0F, 0.0F, 0.0F, 0.0F},
            {0.0F, 0.0F, 0.0F, 0.0F},
            {0.0F, 0.0F, 0.0F, 0.0F},
        };
        auto k_addr = [&](unsigned kt) -> std::uint32_t {
            if (kt < 16U) {
                const std::uint32_t panel_addr = lat_cur_base + (kt >> 2U) * kKvPanelBytes;
                const unsigned sub = ((kt & 3U) * 2U + k_sub) ^ k_rswz;
                return panel_addr + (k_row * 8U + sub) * 16U;
            }
            const unsigned sub = ((wd * 2U + (kt - 16U)) * 2U + k_sub) ^ k_rswz;
            return rope_cur_base + (k_row * 8U + sub) * 16U;
        };
        unsigned kc[4], kn[4];
        ldsm_x4_u32(kc, k_addr(0U));
#pragma unroll
        for (unsigned kt = 0U; kt < 18U; ++kt) {
            const std::uint32_t a0 = k_addr(kt);
            ldsm_x4_u32(kn, a0 + 2048U);  // row + 16 has identical (row & 7U)!
            mma_bf16_sched(s_acc[0], q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], kc[0], kc[1]);
            mma_bf16_sched(s_acc[1], q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], kc[2], kc[3]);
            if (kt + 1U < 18U) {
                ldsm_x4_u32(kc, k_addr(kt + 1U));
            }
            mma_bf16_sched(s_acc[2], q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], kn[0], kn[1]);
            mma_bf16_sched(s_acc[3], q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], kn[2], kn[3]);
        }

        // Phase 2: Simultaneous 2-way D-warp score write (1 bar.sync 64, 0 RMW pass!) + interleaved 8-row softmax.
#pragma unroll
        for (unsigned nt = 0U; nt < 4U; ++nt) {
            const unsigned c2 = (nt * 4U + tig) ^ red_swz;
            sm.red[wd][r_lo][c2] = make_float2(s_acc[nt][0], s_acc[nt][1]);
            sm.red[wd][r_hi][c2] = make_float2(s_acc[nt][2], s_acc[nt][3]);
        }
        bar_sync_64_wm(wm);

        const bool tile_all_valid = (t0 >= cta_max_rmin) && (t0 + 32U <= cta_min_rmax);
        if (tile_all_valid) {
            // Interior unmasked fast path: interleave 4 rows at a time to hide SHFL + MUFU.EX2 latency!
#pragma unroll
            for (unsigned g = 0U; g < 2U; ++g) {
                float sc[4], rm[4];
#pragma unroll
                for (unsigned ri = 0U; ri < 4U; ++ri) {
                    const unsigned r = wm * 16U + wd * 8U + g * 4U + ri;
                    const unsigned fi = (((lane >> 1U) ^ ((r & 3U) << 2U)) << 1U) | (lane & 1U);
                    const float s0 = reinterpret_cast<const float*>(sm.red[0][r])[fi];
                    const float s1 = reinterpret_cast<const float*>(sm.red[1][r])[fi];
                    sc[ri] = __fadd_rn(s0, s1) * scale_log2;
                    rm[ri] = sc[ri];
                }
#pragma unroll
                for (int d = 16; d > 0; d >>= 1) {
#pragma unroll
                    for (unsigned ri = 0U; ri < 4U; ++ri) {
                        rm[ri] = fmaxf(rm[ri], __shfl_xor_sync(kFullMask, rm[ri], d, 32));
                    }
                }
                float pv[4], rs[4], al[4];
#pragma unroll
                for (unsigned ri = 0U; ri < 4U; ++ri) {
                    const unsigned idx = g * 4U + ri;
                    const bool has_prev = ((row_init_mask >> idx) & 1U) != 0U;
                    const float mo = m_reg[idx];
                    const float mn = has_prev ? fmaxf(mo, rm[ri]) : rm[ri];
                    al[ri] = has_prev ? fast_exp2f(mo - mn) : 0.0F;
                    m_reg[idx] = mn;
                    pv[ri] = fast_exp2f(sc[ri] - mn);
                    rs[ri] = pv[ri];
                }
#pragma unroll
                for (int d = 16; d > 0; d >>= 1) {
#pragma unroll
                    for (unsigned ri = 0U; ri < 4U; ++ri) {
                        rs[ri] = __fadd_rn(rs[ri], __shfl_xor_sync(kFullMask, rs[ri], d, 32));
                    }
                }
#pragma unroll
                for (unsigned ri = 0U; ri < 4U; ++ri) {
                    const unsigned idx = g * 4U + ri;
                    const unsigned r = wm * 16U + wd * 8U + idx;
                    const bool has_prev = ((row_init_mask >> idx) & 1U) != 0U;
                    if (lane == 0U) {
                        sm.l[r] = has_prev ? __fmaf_rn(sm.l[r], al[ri], rs[ri]) : rs[ri];
                        sm.alpha[r] = al[ri];
                    }
                    reinterpret_cast<std::uint16_t*>(sm.p[r])[lane ^ (((r >> 1U) & 3U) << 3U)] =
                        f32_to_bf16_rn_ptx(pv[ri]);
                }
            }
            row_init_mask = 0xFFU;
        } else {
            const std::uint32_t tk = t0 + lane;
#pragma unroll
            for (unsigned idx = 0U; idx < 8U; ++idx) {
                const unsigned r = wm * 16U + wd * 8U + idx;
                const bool valid_key = (tk >= sm.rmin[r]) && (tk < sm.rmax[r]);
                const unsigned any_valid = __ballot_sync(kFullMask, valid_key);
                const unsigned p_col_swz = lane ^ (((r >> 1U) & 3U) << 3U);
                auto* p_row = reinterpret_cast<std::uint16_t*>(sm.p[r]);
                if (any_valid == 0U) {
                    if (lane == 0U) sm.alpha[r] = 1.0F;
                    p_row[p_col_swz] = 0U;
                } else {
                    const unsigned fi = (((lane >> 1U) ^ ((r & 3U) << 2U)) << 1U) | (lane & 1U);
                    const float s0 = reinterpret_cast<const float*>(sm.red[0][r])[fi];
                    const float s1 = reinterpret_cast<const float*>(sm.red[1][r])[fi];
                    const float score = valid_key ? (__fadd_rn(s0, s1) * scale_log2) : -3.402823466e+38F;
                    float rmax = score;
#pragma unroll
                    for (int d = 16; d > 0; d >>= 1) {
                        rmax = fmaxf(rmax, __shfl_xor_sync(kFullMask, rmax, d, 32));
                    }
                    const bool has_prev = ((row_init_mask >> idx) & 1U) != 0U;
                    const float mo = m_reg[idx];
                    const float mn = has_prev ? fmaxf(mo, rmax) : rmax;
                    const float al = has_prev ? fast_exp2f(mo - mn) : 0.0F;
                    m_reg[idx] = mn;
                    row_init_mask |= (1U << idx);
                    const float p_val = valid_key ? fast_exp2f(score - mn) : 0.0F;
                    const float rsum = warp_sum(p_val);
                    if (lane == 0U) {
                        sm.l[r] = has_prev ? __fmaf_rn(sm.l[r], al, rsum) : rsum;
                        sm.alpha[r] = al;
                    }
                    p_row[p_col_swz] = f32_to_bf16_rn_ptx(p_val);
                }
            }
        }
        bar_sync_64_wm(wm);

        // Phase 3: Software-pipelined P x V with FP32 rescale overlapped inside the HMMA/LDSM loop!
        const float a_lo = sm.alpha[r_lo];
        const float a_hi = sm.alpha[r_hi];
        const bool do_scale_lo = (tile > 0U) && (__any_sync(kFullMask, a_lo != 1.0F) != 0);
        const bool do_scale_hi = (tile > 0U) && (__any_sync(kFullMask, a_hi != 1.0F) != 0);

        unsigned p0[4], p1[4];
        ldsm_x4_u32(p0, p_addr0);
        ldsm_x4_u32(p1, p_addr0 ^ 32U);  // (2 + v_sub) ^ p_ld_swz == (v_sub ^ p_ld_swz) ^ 2 -> +32B XOR!
        auto v_addr = [&](unsigned step) -> std::uint32_t {
            const unsigned b = step >> 2U;
            const unsigned d16 = step & 3U;
            const unsigned vs = (d16 * 2U + v_sub) ^ v_rswz;
            return lat_cur_base + b * kKvPanelBytes + (v_row * 8U + vs) * 16U;
        };
        unsigned vc[4], vn[4];
        ldsm_x4_trans_u32(vc, v_addr(0U));
#pragma unroll
        for (unsigned step = 0U; step < 16U; ++step) {
            const std::uint32_t va0 = v_addr(step);
            ldsm_x4_trans_u32(vn, va0 + 2048U);
            const unsigned oi = step * 2U;
            if (do_scale_lo) {
                o_acc[oi][0] *= a_lo;
                o_acc[oi][1] *= a_lo;
                o_acc[oi + 1U][0] *= a_lo;
                o_acc[oi + 1U][1] *= a_lo;
            }
            if (do_scale_hi) {
                o_acc[oi][2] *= a_hi;
                o_acc[oi][3] *= a_hi;
                o_acc[oi + 1U][2] *= a_hi;
                o_acc[oi + 1U][3] *= a_hi;
            }
            mma_bf16_sched(o_acc[oi], p0[0], p0[1], p0[2], p0[3], vc[0], vc[1]);
            mma_bf16_sched(o_acc[oi + 1U], p0[0], p0[1], p0[2], p0[3], vc[2], vc[3]);
            if (step + 1U < 16U) {
                ldsm_x4_trans_u32(vc, v_addr(step + 1U));
            }
            mma_bf16_sched(o_acc[oi], p1[0], p1[1], p1[2], p1[3], vn[0], vn[1]);
            mma_bf16_sched(o_acc[oi + 1U], p1[0], p1[1], p1[2], p1[3], vn[2], vn[3]);
        }
    }

    // 4. Final sink + softmax normalization epilogue (recompute q_idx0/total_q to keep loop regs minimal).
    if (lane == 0U) {
#pragma unroll
        for (unsigned i = 0U; i < 8U; ++i) {
            sm.m[wm * 16U + wd * 8U + i] = m_reg[i];
        }
    }
    bar_sync_64_wm(wm);

    const std::uint32_t ep_total_q = rows * heads;
    std::uint32_t q_lo = 0U;
    std::uint32_t q_hi = 0U;
    bool v_lo = false;
    bool v_hi = false;
    std::uint32_t h_lo = 0U;
    std::uint32_t h_hi = 0U;
    if constexpr (SparseMode == 2) {
        const std::uint32_t ep_row = blockIdx.x;
        const std::uint32_t ep_h0 = blockIdx.y * 64U;
        h_lo = ep_h0 + r_lo;
        h_hi = ep_h0 + r_hi;
        v_lo = (h_lo < heads);
        v_hi = (h_hi < heads);
        q_lo = ep_row * heads + h_lo;
        q_hi = ep_row * heads + h_hi;
    } else {
        const std::uint32_t ep_q_idx0 = (gridDim.x - 1U - blockIdx.x) * 64U;
        q_lo = ep_q_idx0 + r_lo;
        q_hi = ep_q_idx0 + r_hi;
        v_lo = (q_lo < ep_total_q);
        v_hi = (q_hi < ep_total_q);
        h_lo = v_lo ? (q_lo % heads) : 0U;
        h_hi = v_hi ? (q_hi % heads) : 0U;
    }
    auto finish_scale = [&](unsigned r, float sink_raw) -> float {
        const float sink = sink_raw * kLog2E;
        const float m = sm.m[r];
        const float l = sm.l[r];
        const float m_fin = (l > 0.0F) ? fmaxf(m, sink) : sink;
        const float alpha = (l > 0.0F) ? fast_exp2f(m - m_fin) : 0.0F;
        const float l_fin = __fmaf_rn(l, alpha, fast_exp2f(sink - m_fin));
        return alpha / l_fin;
    };
    const float sc_lo = v_lo ? finish_scale(r_lo, sinks[h_lo]) : 0.0F;
    const float sc_hi = v_hi ? finish_scale(r_hi, sinks[h_hi]) : 0.0F;

    if (out_a8_codes != nullptr) {
        const std::uint32_t g_base = wd * 8U;
#pragma unroll
        for (unsigned g = 0U; g < 8U; ++g) {
            float vlo[8], vhi[8];
#pragma unroll
            for (unsigned j = 0U; j < 4U; ++j) {
                const unsigned oi = g * 4U + j;
                vlo[2U * j + 0U] = o_acc[oi][0] * sc_lo;
                vlo[2U * j + 1U] = o_acc[oi][1] * sc_lo;
                vhi[2U * j + 0U] = o_acc[oi][2] * sc_hi;
                vhi[2U * j + 1U] = o_acc[oi][3] * sc_hi;
            }
            flash_mla_store_a8_group32(vlo, v_lo, q_lo, g_base + g, tig, out_a8_codes, out_a8_deltas);
            flash_mla_store_a8_group32(vhi, v_hi, q_hi, g_base + g, tig, out_a8_codes, out_a8_deltas);
        }
        if (out_a8_only || out == nullptr) return;
    }

    float* dst_lo = v_lo ? (out + static_cast<std::size_t>(q_lo) * kMlaLat) : nullptr;
    float* dst_hi = v_hi ? (out + static_cast<std::size_t>(q_hi) * kMlaLat) : nullptr;

    const bool out_aligned8 = (reinterpret_cast<std::uintptr_t>(out) & 7U) == 0U;
    const std::uint32_t d_base = wd * 256U + 2U * tig;
#pragma unroll
    for (unsigned oi = 0U; oi < 32U; ++oi) {
        const std::uint32_t d_col = d_base + oi * 8U;
        if (v_lo) {
            if (out_aligned8) {
                st_global_cs_f2(dst_lo + d_col, o_acc[oi][0] * sc_lo, o_acc[oi][1] * sc_lo);
            } else {
                dst_lo[d_col] = o_acc[oi][0] * sc_lo;
                dst_lo[d_col + 1U] = o_acc[oi][1] * sc_lo;
            }
        }
        if (v_hi) {
            if (out_aligned8) {
                st_global_cs_f2(dst_hi + d_col, o_acc[oi][2] * sc_hi, o_acc[oi][3] * sc_hi);
            } else {
                dst_hi[d_col] = o_acc[oi][2] * sc_hi;
                dst_hi[d_col + 1U] = o_acc[oi][3] * sc_hi;
            }
        }
    }
}

// BF16 Tensor Core Per-Row Sparse FlashMLA Kernel (BM=32 heads x BN=32 indexed keys, 8 warps = 2M x 4D):
//   - 1 CTA owns all H <= 32 heads of one token row, sharing every gathered 32-key KV tile across all heads (0%
//     redundant KV load, 100% warp utilization on H=32 indexed DSA layers, ~130 regs/thread -> 0 spills).
//   - Double-buffers [32 keys x 576 dims] via 16B cp.async.cg gathering latent[sparse_lists[r, tk]] into XOR-swizzled
//     SMEM (zero Phase-3 global reload, 100% memory-compute overlap).
//   - 4-way simultaneous D-warp score reduction with 1 lightweight 4-warp bar.sync 128 per M-group + 4-row interleaved
//     online softmax + software-pipelined ldmatrix.x4 (K & P) and ldmatrix.x4.trans (V).
//   - Reads sparse_counts[r] and sparse_lists[r, ...] on device -> 100% CUDA Graph capturable with d_pos0.
__global__ __launch_bounds__(256, 1) void mla_attn_flash_bf16_v2_sparse32_kernel(
    const std::uint16_t* __restrict__ qt, const std::uint16_t* __restrict__ latent,
    const float* __restrict__ sinks, float* __restrict__ out,
    const std::uint32_t* __restrict__ sparse_lists, const std::uint32_t* __restrict__ sparse_counts,
    std::uint32_t list_stride, std::uint32_t rows, std::uint32_t heads, float scale,
    std::int8_t* __restrict__ out_a8_codes, float* __restrict__ out_a8_deltas, bool out_a8_only) {
    const std::uint32_t row = blockIdx.x;
    if (row >= rows) return;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm = *reinterpret_cast<FlashMlaSparse32Smem*>(smem_raw);
    const std::uint32_t smem_base = ::strix::cuda::core::ptx::smem_addr(smem_raw);

    const std::uint32_t* row_list = sparse_lists + static_cast<std::size_t>(row) * list_stride;
    const std::uint32_t kv_count = sparse_counts[row];
    const std::uint32_t num_tiles = (kv_count + 31U) >> 5U;

    const unsigned t = threadIdx.x;
    const unsigned warp = t >> 5U;    // 0..7 (8 warps = 2M x 4D)
    const unsigned lane = t & 31U;    // 0..31
    const unsigned wm = warp >> 2U;   // 0..1 (16 heads each -> BM=32)
    const unsigned wd = warp & 3U;    // 0..3 (128 lat + 16 rope = 144 Q-dims each)
    const unsigned gid = lane >> 2U;  // 0..7
    const unsigned tig = lane & 3U;   // 0..3

    if (t < 32U) {
        sm.m[t] = -3.402823466e+38F;
        sm.l[t] = 0.0F;
        sm.alpha[t] = 1.0F;
    }

    constexpr std::uint32_t kKvStageBytes = 9U * 32U * 8U * 16U;  // 36,864 B
    constexpr std::uint32_t kKvPanelBytes = 32U * 8U * 16U;       //  4,096 B
    const unsigned cp_row = t >> 3U;                              // 0..31
    const unsigned cp_sub = t & 7U;                               // 0..7
    const unsigned cp_swz = cp_sub ^ (cp_row & 7U);
    const std::uint32_t cp_row_off = (cp_row * 8U + cp_swz) * 16U;

    auto issue_kv_stage = [&](unsigned stage, std::uint32_t tile_t0) {
        const std::uint32_t tk = tile_t0 + cp_row;
        const bool valid = (tk < kv_count);
        const std::uint32_t slot = valid ? __ldg(row_list + tk) : 0U;
        const uint4* src_row = reinterpret_cast<const uint4*>(
            latent + static_cast<std::size_t>(slot) * kMlaRow);
        const std::uint32_t dst_stage = smem_base + stage * kKvStageBytes + cp_row_off;
#pragma unroll
        for (unsigned blk = 0U; blk < 9U; ++blk) {
            ::strix::cuda::core::ptx::cp_async16_zfill(
                dst_stage + blk * kKvPanelBytes, src_row + blk * 8U + cp_sub, valid);
        }
        ::strix::cuda::core::ptx::cp_async_commit();
    };

    if (num_tiles > 0U) {
        issue_kv_stage(0U, 0U);
    }

    // 1. Load Q permanently into registers (9 K-tiles x 4 = 36 regs/thread; 0 B s_q SMEM).
    std::uint32_t q_reg[9][4];
    const unsigned r_lo = wm * 16U + gid;
    const unsigned r_hi = r_lo + 8U;
    {
        const bool v_lo = (r_lo < heads);
        const bool v_hi = (r_hi < heads);
        const std::size_t q_row_base = static_cast<std::size_t>(row) * heads;
        const std::uint32_t* ql_base = v_lo
            ? reinterpret_cast<const std::uint32_t*>(qt + (q_row_base + r_lo) * kMlaRow)
            : nullptr;
        const std::uint32_t* qh_base = v_hi
            ? reinterpret_cast<const std::uint32_t*>(qt + (q_row_base + r_hi) * kMlaRow)
            : nullptr;
        const unsigned lat_u32_base = wd * 64U;
#pragma unroll
        for (unsigned kt = 0U; kt < 8U; ++kt) {
            const unsigned off = lat_u32_base + kt * 8U;
            q_reg[kt][0] = v_lo ? __ldg(ql_base + off + tig) : 0U;
            q_reg[kt][1] = v_hi ? __ldg(qh_base + off + tig) : 0U;
            q_reg[kt][2] = v_lo ? __ldg(ql_base + off + 4U + tig) : 0U;
            q_reg[kt][3] = v_hi ? __ldg(qh_base + off + 4U + tig) : 0U;
        }
        const unsigned rope_off = 256U + wd * 8U;
        q_reg[8][0] = v_lo ? __ldg(ql_base + rope_off + tig) : 0U;
        q_reg[8][1] = v_hi ? __ldg(qh_base + rope_off + tig) : 0U;
        q_reg[8][2] = v_lo ? __ldg(ql_base + rope_off + 4U + tig) : 0U;
        q_reg[8][3] = v_hi ? __ldg(qh_base + rope_off + 4U + tig) : 0U;
    }

    float o_acc[16][4];
#pragma unroll
    for (unsigned i = 0U; i < 16U; ++i) {
#pragma unroll
        for (unsigned j = 0U; j < 4U; ++j) o_acc[i][j] = 0.0F;
    }

    // Per-warp running row max in registers (4 heads/warp).
    float m_reg[4] = {-3.402823466e+38F, -3.402823466e+38F, -3.402823466e+38F, -3.402823466e+38F};

    if (num_tiles == 0U) {
        __syncthreads();
    }

    constexpr float kLog2E = 1.4426950408889634F;
    const float scale_log2 = scale * kLog2E;
    const unsigned red_swz = (r_lo & 3U) << 2U;
    const unsigned k_row = ((lane >> 1U) & 8U) | (lane & 7U);
    const unsigned k_sub = (lane >> 3U) & 1U;
    const unsigned k_rswz = k_row & 7U;
    const unsigned v_row = lane & 15U;
    const unsigned v_sub = (lane >> 4U) & 1U;
    const unsigned v_rswz = v_row & 7U;
    const std::uint32_t kv_wd_lat_base = smem_base + wd * 2U * kKvPanelBytes;
    const unsigned p_ld_row = wm * 16U + v_row;
    const unsigned p_ld_swz = (p_ld_row >> 1U) & 3U;
    const std::uint32_t p_addr0 = ::strix::cuda::core::ptx::smem_addr(&sm.p[p_ld_row][v_sub ^ p_ld_swz]);

    // 2. Double-buffered indexed KV tile loop: 1 __syncthreads() + 2 lightweight 4-warp bar.sync 128 per 32 keys.
    for (std::uint32_t tile = 0U; tile < num_tiles; ++tile) {
        const unsigned cur = tile & 1U;
        const unsigned nxt = cur ^ 1U;
        const std::uint32_t t0 = tile * 32U;

        ::strix::cuda::core::ptx::cp_async_wait<0>();
        __syncthreads();

        if (tile + 1U < num_tiles) {
            issue_kv_stage(nxt, t0 + 32U);
        }

        const std::uint32_t stage_off = cur * kKvStageBytes;
        const std::uint32_t lat_cur_base = kv_wd_lat_base + stage_off;
        const std::uint32_t rope_cur_base = smem_base + 8U * kKvPanelBytes + stage_off;

        // Phase 1: Partial S[16][32] = Q_slice[16][144] x K_slice[32][144]^T (software-pipelined ldmatrix.x4).
        float s_acc[4][4] = {
            {0.0F, 0.0F, 0.0F, 0.0F},
            {0.0F, 0.0F, 0.0F, 0.0F},
            {0.0F, 0.0F, 0.0F, 0.0F},
            {0.0F, 0.0F, 0.0F, 0.0F},
        };
        auto k_addr = [&](unsigned kt) -> std::uint32_t {
            if (kt < 8U) {
                const std::uint32_t panel_addr = lat_cur_base + (kt >> 2U) * kKvPanelBytes;
                const unsigned sub = ((kt & 3U) * 2U + k_sub) ^ k_rswz;
                return panel_addr + (k_row * 8U + sub) * 16U;
            }
            const unsigned sub = (wd * 2U + k_sub) ^ k_rswz;
            return rope_cur_base + (k_row * 8U + sub) * 16U;
        };
        unsigned kc[4], kn[4];
        ldsm_x4_u32(kc, k_addr(0U));
#pragma unroll
        for (unsigned kt = 0U; kt < 9U; ++kt) {
            const std::uint32_t a0 = k_addr(kt);
            ldsm_x4_u32(kn, a0 + 2048U);
            mma_bf16_sched(s_acc[0], q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], kc[0], kc[1]);
            mma_bf16_sched(s_acc[1], q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], kc[2], kc[3]);
            if (kt + 1U < 9U) {
                ldsm_x4_u32(kc, k_addr(kt + 1U));
            }
            mma_bf16_sched(s_acc[2], q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], kn[0], kn[1]);
            mma_bf16_sched(s_acc[3], q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], kn[2], kn[3]);
        }

        // Phase 2: 4-way simultaneous D-warp score write + 4-row interleaved online softmax (0 idle warps!).
#pragma unroll
        for (unsigned nt = 0U; nt < 4U; ++nt) {
            const unsigned c2 = (nt * 4U + tig) ^ red_swz;
            sm.red[wd][r_lo][c2] = make_float2(s_acc[nt][0], s_acc[nt][1]);
            sm.red[wd][r_hi][c2] = make_float2(s_acc[nt][2], s_acc[nt][3]);
        }
        bar_sync_128_wm(wm);

        const bool has_prev = (tile > 0U);
        const bool tile_all_valid = (t0 + 32U <= kv_count);
        const bool valid_key = tile_all_valid || (lane < (kv_count - t0));

        float sc[4], rm[4];
#pragma unroll
        for (unsigned ri = 0U; ri < 4U; ++ri) {
            const unsigned r = wm * 16U + wd * 4U + ri;
            const unsigned fi = (((lane >> 1U) ^ ((r & 3U) << 2U)) << 1U) | (lane & 1U);
            const float s0 = reinterpret_cast<const float*>(sm.red[0][r])[fi];
            const float s1 = reinterpret_cast<const float*>(sm.red[1][r])[fi];
            const float s2 = reinterpret_cast<const float*>(sm.red[2][r])[fi];
            const float s3 = reinterpret_cast<const float*>(sm.red[3][r])[fi];
            const float sum = __fadd_rn(__fadd_rn(s0, s1), __fadd_rn(s2, s3));
            sc[ri] = valid_key ? (sum * scale_log2) : -3.402823466e+38F;
            rm[ri] = sc[ri];
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
#pragma unroll
            for (unsigned ri = 0U; ri < 4U; ++ri) {
                rm[ri] = fmaxf(rm[ri], __shfl_xor_sync(kFullMask, rm[ri], d, 32));
            }
        }
        float pv[4], rs[4], al[4];
#pragma unroll
        for (unsigned ri = 0U; ri < 4U; ++ri) {
            const float mo = m_reg[ri];
            const float mn = has_prev ? fmaxf(mo, rm[ri]) : rm[ri];
            al[ri] = has_prev ? fast_exp2f(mo - mn) : 0.0F;
            m_reg[ri] = mn;
            pv[ri] = valid_key ? fast_exp2f(sc[ri] - mn) : 0.0F;
            rs[ri] = pv[ri];
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
#pragma unroll
            for (unsigned ri = 0U; ri < 4U; ++ri) {
                rs[ri] = __fadd_rn(rs[ri], __shfl_xor_sync(kFullMask, rs[ri], d, 32));
            }
        }
#pragma unroll
        for (unsigned ri = 0U; ri < 4U; ++ri) {
            const unsigned r = wm * 16U + wd * 4U + ri;
            if (lane == 0U) {
                sm.l[r] = has_prev ? __fmaf_rn(sm.l[r], al[ri], rs[ri]) : rs[ri];
                sm.alpha[r] = al[ri];
            }
            reinterpret_cast<std::uint16_t*>(sm.p[r])[lane ^ (((r >> 1U) & 3U) << 3U)] =
                f32_to_bf16_rn_ptx(pv[ri]);
        }
        bar_sync_128_wm(wm);

        // Phase 3: Software-pipelined P x V with FP32 rescale overlapped inside the HMMA/LDSM loop!
        const float a_lo = sm.alpha[r_lo];
        const float a_hi = sm.alpha[r_hi];
        const bool do_scale_lo = has_prev && (__any_sync(kFullMask, a_lo != 1.0F) != 0);
        const bool do_scale_hi = has_prev && (__any_sync(kFullMask, a_hi != 1.0F) != 0);

        unsigned p0[4], p1[4];
        ldsm_x4_u32(p0, p_addr0);
        ldsm_x4_u32(p1, p_addr0 ^ 32U);
        auto v_addr = [&](unsigned step) -> std::uint32_t {
            const unsigned b = step >> 2U;
            const unsigned d16 = step & 3U;
            const unsigned vs = (d16 * 2U + v_sub) ^ v_rswz;
            return lat_cur_base + b * kKvPanelBytes + (v_row * 8U + vs) * 16U;
        };
        unsigned vc[4], vn[4];
        ldsm_x4_trans_u32(vc, v_addr(0U));
#pragma unroll
        for (unsigned step = 0U; step < 8U; ++step) {
            const std::uint32_t va0 = v_addr(step);
            ldsm_x4_trans_u32(vn, va0 + 2048U);
            const unsigned oi = step * 2U;
            if (do_scale_lo) {
                o_acc[oi][0] *= a_lo;
                o_acc[oi][1] *= a_lo;
                o_acc[oi + 1U][0] *= a_lo;
                o_acc[oi + 1U][1] *= a_lo;
            }
            if (do_scale_hi) {
                o_acc[oi][2] *= a_hi;
                o_acc[oi][3] *= a_hi;
                o_acc[oi + 1U][2] *= a_hi;
                o_acc[oi + 1U][3] *= a_hi;
            }
            mma_bf16_sched(o_acc[oi], p0[0], p0[1], p0[2], p0[3], vc[0], vc[1]);
            mma_bf16_sched(o_acc[oi + 1U], p0[0], p0[1], p0[2], p0[3], vc[2], vc[3]);
            if (step + 1U < 8U) {
                ldsm_x4_trans_u32(vc, v_addr(step + 1U));
            }
            mma_bf16_sched(o_acc[oi], p1[0], p1[1], p1[2], p1[3], vn[0], vn[1]);
            mma_bf16_sched(o_acc[oi + 1U], p1[0], p1[1], p1[2], p1[3], vn[2], vn[3]);
        }
    }

    // 3. Final sink + softmax normalization epilogue.
    if (lane == 0U) {
#pragma unroll
        for (unsigned i = 0U; i < 4U; ++i) {
            sm.m[wm * 16U + wd * 4U + i] = m_reg[i];
        }
    }
    bar_sync_128_wm(wm);

    const bool v_lo = (r_lo < heads);
    const bool v_hi = (r_hi < heads);
    auto finish_scale = [&](unsigned r, float sink_raw) -> float {
        const float sink = sink_raw * kLog2E;
        const float m = sm.m[r];
        const float l = sm.l[r];
        const float m_fin = (l > 0.0F) ? fmaxf(m, sink) : sink;
        const float alpha = (l > 0.0F) ? fast_exp2f(m - m_fin) : 0.0F;
        const float l_fin = __fmaf_rn(l, alpha, fast_exp2f(sink - m_fin));
        return alpha / l_fin;
    };
    const float sc_lo = v_lo ? finish_scale(r_lo, sinks[r_lo]) : 0.0F;
    const float sc_hi = v_hi ? finish_scale(r_hi, sinks[r_hi]) : 0.0F;
    const std::size_t out_row_base = static_cast<std::size_t>(row) * heads;

    if (out_a8_codes != nullptr) {
        const std::uint32_t g_base = wd * 4U;
#pragma unroll
        for (unsigned g = 0U; g < 4U; ++g) {
            float vlo[8], vhi[8];
#pragma unroll
            for (unsigned j = 0U; j < 4U; ++j) {
                const unsigned oi = g * 4U + j;
                vlo[2U * j + 0U] = o_acc[oi][0] * sc_lo;
                vlo[2U * j + 1U] = o_acc[oi][1] * sc_lo;
                vhi[2U * j + 0U] = o_acc[oi][2] * sc_hi;
                vhi[2U * j + 1U] = o_acc[oi][3] * sc_hi;
            }
            flash_mla_store_a8_group32(vlo, v_lo, out_row_base + r_lo, g_base + g, tig, out_a8_codes, out_a8_deltas);
            flash_mla_store_a8_group32(vhi, v_hi, out_row_base + r_hi, g_base + g, tig, out_a8_codes, out_a8_deltas);
        }
        if (out_a8_only || out == nullptr) return;
    }

    float* dst_lo = v_lo ? (out + (out_row_base + r_lo) * kMlaLat) : nullptr;
    float* dst_hi = v_hi ? (out + (out_row_base + r_hi) * kMlaLat) : nullptr;

    const bool out_aligned8 = (reinterpret_cast<std::uintptr_t>(out) & 7U) == 0U;
    const std::uint32_t d_base = wd * 128U + 2U * tig;
#pragma unroll
    for (unsigned oi = 0U; oi < 16U; ++oi) {
        const std::uint32_t d_col = d_base + oi * 8U;
        if (v_lo) {
            if (out_aligned8) {
                st_global_cs_f2(dst_lo + d_col, o_acc[oi][0] * sc_lo, o_acc[oi][1] * sc_lo);
            } else {
                dst_lo[d_col] = o_acc[oi][0] * sc_lo;
                dst_lo[d_col + 1U] = o_acc[oi][1] * sc_lo;
            }
        }
        if (v_hi) {
            if (out_aligned8) {
                st_global_cs_f2(dst_hi + d_col, o_acc[oi][2] * sc_hi, o_acc[oi][3] * sc_hi);
            } else {
                dst_hi[d_col] = o_acc[oi][2] * sc_hi;
                dst_hi[d_col + 1U] = o_acc[oi][3] * sc_hi;
            }
        }
    }
}

bool flash_mla_v2_enabled() {
    static const bool enabled = ::strix::envcfg::strict_flag("STRIX_CUDA_FLASH_MLA_V2", true);
    return enabled;
}

bool sparse_flash_mla_enabled() {
    static const bool enabled = ::strix::envcfg::strict_flag("STRIX_CUDA_SPARSE_FLASH_MLA", true);
    return enabled;
}

bool flash_mla_swa_align_enabled() {
    static const bool enabled = ::strix::envcfg::strict_flag("STRIX_CUDA_FLASH_MLA_SWA_ALIGN", true);
    return enabled;
}

// ---- 8. Compressed Group Indexer: Pool closed groups & 16-head ReLU score + exact radix top-511 --------------------

constexpr unsigned kIdxDim = 128U;
constexpr unsigned kIdxRatio = 4U;
constexpr unsigned kIdxHeads = 16U;

__device__ __forceinline__ void q8_dot_128_x4(
    const std::uint8_t* __restrict__ wrow, const float s_tk[kIdxRatio][kIdxDim], float out[kIdxRatio]) {
    float t0 = 0.0F, t1 = 0.0F, t2 = 0.0F, t3 = 0.0F;
#pragma unroll 1
    for (unsigned b = 0U; b < 4U; ++b) {
        const std::uint8_t* bp = wrow + b * 34U;
        const std::uint16_t db = static_cast<std::uint16_t>(__ldg(bp)) |
                                 (static_cast<std::uint16_t>(__ldg(bp + 1U)) << 8U);
        const float d = ::strix::numeric::f16_to_float(db);
        float s0 = 0.0F, s1 = 0.0F, s2 = 0.0F, s3 = 0.0F;
        const float4* x0 = reinterpret_cast<const float4*>(s_tk[0] + b * 32U);
        const float4* x1 = reinterpret_cast<const float4*>(s_tk[1] + b * 32U);
        const float4* x2 = reinterpret_cast<const float4*>(s_tk[2] + b * 32U);
        const float4* x3 = reinterpret_cast<const float4*>(s_tk[3] + b * 32U);
#pragma unroll 2
        for (unsigned j4 = 0U; j4 < 8U; ++j4) {
            const float4 v0 = x0[j4];
            const float4 v1 = x1[j4];
            const float4 v2 = x2[j4];
            const float4 v3 = x3[j4];
            const std::uint8_t* qp = bp + 2U + j4 * 4U;
            const float w0 = static_cast<float>(static_cast<std::int8_t>(__ldg(qp + 0U)));
            const float w1 = static_cast<float>(static_cast<std::int8_t>(__ldg(qp + 1U)));
            const float w2 = static_cast<float>(static_cast<std::int8_t>(__ldg(qp + 2U)));
            const float w3 = static_cast<float>(static_cast<std::int8_t>(__ldg(qp + 3U)));
            s0 = s0 + w0 * v0.x;
            s1 = s1 + w0 * v1.x;
            s2 = s2 + w0 * v2.x;
            s3 = s3 + w0 * v3.x;
            s0 = s0 + w1 * v0.y;
            s1 = s1 + w1 * v1.y;
            s2 = s2 + w1 * v2.y;
            s3 = s3 + w1 * v3.y;
            s0 = s0 + w2 * v0.z;
            s1 = s1 + w2 * v1.z;
            s2 = s2 + w2 * v2.z;
            s3 = s3 + w2 * v3.z;
            s0 = s0 + w3 * v0.w;
            s1 = s1 + w3 * v1.w;
            s2 = s2 + w3 * v2.w;
            s3 = s3 + w3 * v3.w;
        }
        t0 = t0 + d * s0;
        t1 = t1 + d * s1;
        t2 = t2 + d * s2;
        t3 = t3 + d * s3;
    }
    out[0] = t0;
    out[1] = t1;
    out[2] = t2;
    out[3] = t3;
}

__global__ __launch_bounds__(128, 8) void indexer_pool_groups_kernel(
    const std::uint16_t* __restrict__ token_ring, std::uint32_t ring_slots,
    const std::uint8_t* __restrict__ w_value_q8, const std::uint8_t* __restrict__ w_gate_q8,
    const float* __restrict__ ape, const float* __restrict__ norm_w,
    const float* __restrict__ cos_table, const float* __restrict__ sin_table,
    std::uint16_t* __restrict__ group_keys, std::uint32_t first_group, float rms_eps,
    const std::uint32_t* __restrict__ slot_ids, const std::uint32_t* __restrict__ group_ids,
    std::size_t token_slot_stride, std::size_t group_slot_stride,
    const std::uint32_t* __restrict__ d_pos0, std::uint32_t rows) {
    __shared__ __align__(16) float s_tk[kIdxRatio][kIdxDim];
    __shared__ float s_pool[kIdxDim];
    __shared__ float s_sq[128];

    std::uint32_t g = 0U;
    if (group_ids != nullptr) {
        g = group_ids[blockIdx.x];
    } else if (d_pos0 != nullptr) {
        const std::uint32_t pos0 = *d_pos0;
        const std::uint32_t g_first = pos0 / kIdxRatio;
        g = g_first + blockIdx.x;
        if (rows != 0U) {
            const std::uint32_t g_end = (pos0 + rows) / kIdxRatio;
            if (g >= g_end) return;
        }
    } else {
        g = first_group + blockIdx.x;
    }
    const std::uint32_t sid = (slot_ids != nullptr) ? slot_ids[blockIdx.x] : 0U;
    const std::uint16_t* tr = token_ring + static_cast<std::size_t>(sid) * token_slot_stride;
    std::uint16_t* gk = group_keys + static_cast<std::size_t>(sid) * group_slot_stride;
    const std::uint32_t ch = threadIdx.x;  // 0..127

    // Load 4 token keys for group g into SMEM.
    for (std::uint32_t s = 0U; s < kIdxRatio; ++s) {
        const std::uint32_t slot = (g * kIdxRatio + s) % ring_slots;
        s_tk[s][ch] = bf16_u16_to_f32(tr[static_cast<std::size_t>(slot) * kIdxDim + ch]);
    }
    __syncthreads();

    // Compute value[s][ch] and gate[s][ch] + ape[s][ch] for channel `ch`.
    constexpr std::size_t kQ8RowBytes128 = 4U * 34U;
    const std::uint8_t* wv_row = w_value_q8 + static_cast<std::size_t>(ch) * kQ8RowBytes128;
    const std::uint8_t* wg_row = w_gate_q8 + static_cast<std::size_t>(ch) * kQ8RowBytes128;

    float vals[kIdxRatio];
    float gates[kIdxRatio];
    q8_dot_128_x4(wv_row, s_tk, vals);
    q8_dot_128_x4(wg_row, s_tk, gates);
#pragma unroll
    for (std::uint32_t s = 0U; s < kIdxRatio; ++s) {
        gates[s] = gates[s] + ape[s * kIdxDim + ch];
    }

    const float pooled = ::strix::attn::group_indexer::gated_pool_channel<kIdxRatio>(
        gates, vals, [](float z) { return ::strix::numeric::declared_exp(z); });

    s_sq[ch] = pooled * pooled;
    __syncthreads();
    for (unsigned stride = 64U; stride > 0U; stride >>= 1U) {
        if (ch < stride) s_sq[ch] = s_sq[ch] + s_sq[ch + stride];
        __syncthreads();
    }
    const float rr = 1.0F / ::strix::numeric::declared_sqrt(s_sq[0] / static_cast<float>(kIdxDim) + rms_eps);
    s_pool[ch] = ::strix::numeric::round_to_bf16(norm_w[ch] * (pooled * rr));
    __syncthreads();

    // Interleaved BF16 RoPE on trailing half [64..127] (32 pairs) at position g * 4.
    const std::uint32_t rope_pos = g * kIdxRatio;
    if (ch < 32U) {
        const float c = cos_table[static_cast<std::size_t>(rope_pos) * 32U + ch];
        const float s = sin_table[static_cast<std::size_t>(rope_pos) * 32U + ch];
        const float a = s_pool[64U + 2U * ch];
        const float b = s_pool[64U + 2U * ch + 1U];
        s_pool[64U + 2U * ch] = ::strix::numeric::round_to_bf16(a * c - b * s);
        s_pool[64U + 2U * ch + 1U] = ::strix::numeric::round_to_bf16(a * s + b * c);
    }
    __syncthreads();

    gk[static_cast<std::size_t>(g) * kIdxDim + ch] = f32_to_bf16_u16(s_pool[ch]);
}

// 0-ULP bit-exact SMEM-tiled, cp.async.cg-double-buffered 16-head ReLU group scorer (4-group ILP):
//   - Loads iq[r, 16, 128] (8 KB) and scaled hw[r, 16] ONCE per CTA into bank-conflict-free padded SMEM.
//   - Streams TilesPerCta x 32 group keys via coalesced 16B cp.async.cg (4 uint4/thread), 16-way broadcast across heads.
//   - 128 threads = 8 group-quads x 16 heads: each thread evaluates 4 independent groups in parallel (4x FMA ILP +
//     4x s_q SMEM reuse), preserving exact ascending i=0..127 and h=0..15 FMA chains (0-ULP vs score_group).
template <unsigned TilesPerCta, bool Aligned16>
__global__ __launch_bounds__(128, 4) void indexer_score_kernel(
    const std::uint16_t* __restrict__ group_keys, const float* __restrict__ iq,
    const float* __restrict__ hw, std::uint32_t* __restrict__ score_keys,
    std::uint32_t pos0_arg, std::uint32_t pick_groups, std::uint32_t ratio, std::uint32_t group_cap,
    float head_scale, const std::uint32_t* __restrict__ slot_ids,
    const std::uint32_t* __restrict__ positions, std::size_t group_slot_stride,
    const std::uint32_t* __restrict__ d_pos0) {
    constexpr unsigned kTileG = 32U;
    constexpr unsigned kCtaG = TilesPerCta * kTileG;
    const std::uint32_t r = blockIdx.y;
    const std::uint32_t cta_g0 = blockIdx.x * kCtaG;
    const std::uint32_t pos0 = (d_pos0 != nullptr) ? *d_pos0 : pos0_arg;
    const std::uint32_t pos = (positions != nullptr) ? positions[r] : (pos0 + r);
    const std::uint32_t own = pos / ratio;
    if (own <= pick_groups || cta_g0 >= own) return;

    // 24,576 B static SMEM (8,192 B XOR-swizzled s_q + 16,384 B XOR-swizzled s_k) + 1,024 B SM120 reserved = 25,600 B/CTA -> 4 CTAs/SM.
    __shared__ __align__(16) float s_q[kIdxHeads][kIdxDim];
    __shared__ __align__(16) uint4 s_k[2][kTileG][16];

    const unsigned tid = threadIdx.x;    // 0..127
    const unsigned gq = tid >> 4U;       // 0..7 (each quad handles 4 consecutive groups)
    const unsigned g_base = gq * 4U;     // 0, 4, 8, ..., 28
    const unsigned h = tid & 15U;        // 0..15
    const unsigned lane = tid & 31U;     // 0..31

    const std::uint16_t* gk_base =
        (slot_ids != nullptr) ? (group_keys + static_cast<std::size_t>(slot_ids[r]) * group_slot_stride) : group_keys;
    const float* qr = iq + static_cast<std::size_t>(r) * kIdxHeads * kIdxDim;
    const float* hwr = hw + static_cast<std::size_t>(r) * kIdxHeads;

    const float hw_h = __ldg(hwr + h) * head_scale;

    if constexpr (Aligned16) {
        const float4* q4_src = reinterpret_cast<const float4*>(qr);
        const unsigned h0 = tid >> 5U;  // 0..3
        const unsigned c4 = tid & 31U;  // 0..31
#pragma unroll
        for (unsigned k = 0U; k < 4U; ++k) {
            const unsigned hh = h0 + k * 4U;
            reinterpret_cast<float4*>(s_q[hh])[c4 ^ (hh & 7U)] = __ldg(q4_src + hh * 32U + c4);
        }
    } else {
        for (unsigned idx = tid; idx < kIdxHeads * kIdxDim; idx += 128U) {
            const unsigned hh = idx >> 7U;
            const unsigned cc = idx & 127U;
            const unsigned c4_sw = (cc >> 2U) ^ (hh & 7U);
            s_q[hh][(c4_sw << 2U) | (cc & 3U)] = __ldg(qr + idx);
        }
    }

    const std::uint32_t cta_g_end = (cta_g0 + kCtaG < own) ? (cta_g0 + kCtaG) : own;
    const std::uint32_t num_tiles = (cta_g_end - cta_g0 + kTileG - 1U) / kTileG;

    auto issue_k_tile = [&](unsigned stage, std::uint32_t tile_g0) {
        if constexpr (Aligned16) {
#pragma unroll
            for (unsigned u = 0U; u < 4U; ++u) {
                const unsigned g_loc = g_base + u;
                const std::uint32_t g_ld = tile_g0 + g_loc;
                const bool valid_ld = (g_ld < own);
                const uint4* src = reinterpret_cast<const uint4*>(
                    gk_base + static_cast<std::size_t>(valid_ld ? g_ld : 0U) * kIdxDim);
                ::strix::cuda::core::ptx::cp_async16_zfill(
                    ::strix::cuda::core::ptx::smem_addr(&s_k[stage][g_loc][h ^ (g_loc & 7U)]), src + h, valid_ld);
            }
            ::strix::cuda::core::ptx::cp_async_commit();
        } else {
#pragma unroll
            for (unsigned u = 0U; u < 4U; ++u) {
                const unsigned g_loc = g_base + u;
                const std::uint32_t g_ld = tile_g0 + g_loc;
                auto* dst = reinterpret_cast<std::uint16_t*>(&s_k[stage][g_loc][h ^ (g_loc & 7U)]);
                if (g_ld < own) {
                    const std::uint16_t* src = gk_base + static_cast<std::size_t>(g_ld) * kIdxDim + h * 8U;
#pragma unroll
                    for (unsigned j = 0U; j < 8U; ++j) dst[j] = __ldg(src + j);
                } else {
#pragma unroll
                    for (unsigned j = 0U; j < 8U; ++j) dst[j] = 0U;
                }
            }
        }
    };

    issue_k_tile(0U, cta_g0);

    const float4* q4_row = reinterpret_cast<const float4*>(s_q[h]);
    const unsigned q_sw = h & 7U;
    const unsigned half_base = lane & 16U;

    for (std::uint32_t tile = 0U; tile < num_tiles; ++tile) {
        const unsigned cur = tile & 1U;
        const std::uint32_t tile_g0 = cta_g0 + tile * kTileG;
        if constexpr (Aligned16) {
            ::strix::cuda::core::ptx::cp_async_wait<0>();
        }
        __syncthreads();

        if constexpr (Aligned16) {
            if (tile + 1U < num_tiles) {
                issue_k_tile(cur ^ 1U, tile_g0 + kTileG);
            }
        }

        const unsigned sw4 = g_base & 4U;
        const unsigned base_u4 = g_base * 16U;
        const uint4* sk_flat = &s_k[cur][0][0];
        const uint4* kp = sk_flat + (base_u4 + sw4);
        const uint4* km = sk_flat + (base_u4 - sw4);
        float d0 = 0.0F, d1 = 0.0F, d2 = 0.0F, d3 = 0.0F;
#pragma unroll
        for (unsigned j = 0U; j < 16U; ++j) {
            const float4 q0 = q4_row[(2U * j) ^ q_sw];
            const float4 q1 = q4_row[(2U * j + 1U) ^ q_sw];
            const uint4* ks = ((j & 4U) == 0U) ? kp : km;
            const uint4 v0 = ks[0U * 16U + (j ^ 0U)];
            const uint4 v1 = ks[1U * 16U + (j ^ 1U)];
            const uint4 v2 = ks[2U * 16U + (j ^ 2U)];
            const uint4 v3 = ks[3U * 16U + (j ^ 3U)];
            d0 = __fmaf_rn(q0.x, __uint_as_float(v0.x << 16U), d0);
            d1 = __fmaf_rn(q0.x, __uint_as_float(v1.x << 16U), d1);
            d2 = __fmaf_rn(q0.x, __uint_as_float(v2.x << 16U), d2);
            d3 = __fmaf_rn(q0.x, __uint_as_float(v3.x << 16U), d3);

            d0 = __fmaf_rn(q0.y, __uint_as_float(v0.x & 0xFFFF0000U), d0);
            d1 = __fmaf_rn(q0.y, __uint_as_float(v1.x & 0xFFFF0000U), d1);
            d2 = __fmaf_rn(q0.y, __uint_as_float(v2.x & 0xFFFF0000U), d2);
            d3 = __fmaf_rn(q0.y, __uint_as_float(v3.x & 0xFFFF0000U), d3);

            d0 = __fmaf_rn(q0.z, __uint_as_float(v0.y << 16U), d0);
            d1 = __fmaf_rn(q0.z, __uint_as_float(v1.y << 16U), d1);
            d2 = __fmaf_rn(q0.z, __uint_as_float(v2.y << 16U), d2);
            d3 = __fmaf_rn(q0.z, __uint_as_float(v3.y << 16U), d3);

            d0 = __fmaf_rn(q0.w, __uint_as_float(v0.y & 0xFFFF0000U), d0);
            d1 = __fmaf_rn(q0.w, __uint_as_float(v1.y & 0xFFFF0000U), d1);
            d2 = __fmaf_rn(q0.w, __uint_as_float(v2.y & 0xFFFF0000U), d2);
            d3 = __fmaf_rn(q0.w, __uint_as_float(v3.y & 0xFFFF0000U), d3);

            d0 = __fmaf_rn(q1.x, __uint_as_float(v0.z << 16U), d0);
            d1 = __fmaf_rn(q1.x, __uint_as_float(v1.z << 16U), d1);
            d2 = __fmaf_rn(q1.x, __uint_as_float(v2.z << 16U), d2);
            d3 = __fmaf_rn(q1.x, __uint_as_float(v3.z << 16U), d3);

            d0 = __fmaf_rn(q1.y, __uint_as_float(v0.z & 0xFFFF0000U), d0);
            d1 = __fmaf_rn(q1.y, __uint_as_float(v1.z & 0xFFFF0000U), d1);
            d2 = __fmaf_rn(q1.y, __uint_as_float(v2.z & 0xFFFF0000U), d2);
            d3 = __fmaf_rn(q1.y, __uint_as_float(v3.z & 0xFFFF0000U), d3);

            d0 = __fmaf_rn(q1.z, __uint_as_float(v0.w << 16U), d0);
            d1 = __fmaf_rn(q1.z, __uint_as_float(v1.w << 16U), d1);
            d2 = __fmaf_rn(q1.z, __uint_as_float(v2.w << 16U), d2);
            d3 = __fmaf_rn(q1.z, __uint_as_float(v3.w << 16U), d3);

            d0 = __fmaf_rn(q1.w, __uint_as_float(v0.w & 0xFFFF0000U), d0);
            d1 = __fmaf_rn(q1.w, __uint_as_float(v1.w & 0xFFFF0000U), d1);
            d2 = __fmaf_rn(q1.w, __uint_as_float(v2.w & 0xFFFF0000U), d2);
            d3 = __fmaf_rn(q1.w, __uint_as_float(v3.w & 0xFFFF0000U), d3);
        }
        const float rel0 = (d0 > 0.0F) ? d0 : 0.0F;
        const float rel1 = (d1 > 0.0F) ? d1 : 0.0F;
        const float rel2 = (d2 > 0.0F) ? d2 : 0.0F;
        const float rel3 = (d3 > 0.0F) ? d3 : 0.0F;

        float t0 = 0.0F, t1 = 0.0F, t2 = 0.0F, t3 = 0.0F;
#pragma unroll
        for (unsigned hh = 0U; hh < kIdxHeads; ++hh) {
            const int src_lane = static_cast<int>(half_base + hh);
            const float r0 = __shfl_sync(kFullMask, rel0, src_lane, 32);
            const float r1 = __shfl_sync(kFullMask, rel1, src_lane, 32);
            const float r2 = __shfl_sync(kFullMask, rel2, src_lane, 32);
            const float r3 = __shfl_sync(kFullMask, rel3, src_lane, 32);
            const float w = __shfl_sync(kFullMask, hw_h, src_lane, 32);
            if (h == 0U) {
                t0 = __fmaf_rn(w, r0, t0);
                t1 = __fmaf_rn(w, r1, t1);
                t2 = __fmaf_rn(w, r2, t2);
                t3 = __fmaf_rn(w, r3, t3);
            }
        }
        if (h == 0U) {
            const std::uint32_t g0 = tile_g0 + g_base;
            std::uint32_t* dst = score_keys + static_cast<std::size_t>(r) * group_cap;
            if (g0 + 0U < own) dst[g0 + 0U] = ::strix::attn::group_indexer::score_key(t0);
            if (g0 + 1U < own) dst[g0 + 1U] = ::strix::attn::group_indexer::score_key(t1);
            if (g0 + 2U < own) dst[g0 + 2U] = ::strix::attn::group_indexer::score_key(t2);
            if (g0 + 3U < own) dst[g0 + 3U] = ::strix::attn::group_indexer::score_key(t3);
        }

        if constexpr (!Aligned16) {
            if (tile + 1U < num_tiles) {
                __syncthreads();
                issue_k_tile(cur ^ 1U, tile_g0 + kTileG);
            }
        }
    }
}

// Exact 4-byte radix threshold + ascending group-ID emission (1 block per row).
// Guarantees identical selection & ascending group order to strix::attn::group_indexer::select_groups().
__global__ __launch_bounds__(256) void indexer_radix_select_kernel(
    const std::uint32_t* __restrict__ score_keys, std::uint32_t* __restrict__ lists,
    std::uint32_t* __restrict__ counts, std::uint32_t pos0_arg, std::uint32_t group_cap,
    std::uint32_t pick_groups, std::uint32_t ratio, std::uint32_t list_stride,
    const std::uint32_t* __restrict__ positions, const std::uint32_t* __restrict__ d_pos0) {
    __shared__ std::uint32_t hist[256];
    __shared__ std::uint32_t s_prefix;
    __shared__ std::uint32_t s_need;
    __shared__ std::uint32_t s_gt_count;
    __shared__ std::uint32_t s_out_idx;

    const std::uint32_t r = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t pos0 = (d_pos0 != nullptr) ? *d_pos0 : pos0_arg;
    const std::uint32_t pos = (positions != nullptr) ? positions[r] : (pos0 + r);
    const std::uint32_t own = pos / ratio;
    const std::uint32_t* sk = score_keys + static_cast<std::size_t>(r) * group_cap;
    std::uint32_t* out_list = lists + static_cast<std::size_t>(r) * list_stride;

    // Fallback: if own <= pick_groups (dense row inside a mixed batch), emit [0..pos].
    if (own <= pick_groups) {
        const std::uint32_t n = pos + 1U;
        for (std::uint32_t t = tid; t < n; t += 256U) out_list[t] = t;
        if (tid == 0U) counts[r] = n;
        return;
    }

    if (tid == 0U) {
        s_prefix = 0U;
        s_need = pick_groups;
        s_gt_count = 0U;
    }
    __syncthreads();

    // 4 radix byte passes (MSB -> LSB) to locate the exact 32-bit threshold key and gt_count.
    for (int pass = 0; pass < 4; ++pass) {
        const unsigned shift = static_cast<unsigned>(24 - pass * 8);
        const std::uint32_t mask = (pass == 0) ? 0U : (0xFFFFFFFFU << (shift + 8U));
        const std::uint32_t want = s_prefix;
        hist[tid] = 0U;
        __syncthreads();

        for (std::uint32_t g = tid; g < own; g += 256U) {
            const std::uint32_t k = sk[g];
            if ((k & mask) == want) {
                atomicAdd(&hist[(k >> shift) & 0xFFU], 1U);
            }
        }
        __syncthreads();

        if (tid == 0U) {
            std::uint32_t acc = 0U;
            std::uint32_t chosen_bin = 0U;
            for (int b = 255; b >= 0; --b) {
                const std::uint32_t c = hist[b];
                if (acc + c >= s_need) {
                    chosen_bin = static_cast<std::uint32_t>(b);
                    s_gt_count += acc;
                    s_need -= acc;
                    break;
                }
                acc += c;
            }
            s_prefix = want | (chosen_bin << shift);
        }
        __syncthreads();
    }

    // Emit selected groups in ascending group ID order (thread 0 scans chunks? Better: single linear
    // scan on thread 0 or parallel prefix sum in SMEM! Even for own=8192, a block-parallel prefix scan
    // over 256-group chunks runs in < 5 us!).
    const std::uint32_t thresh = s_prefix;
    const std::uint32_t ties_allowed = pick_groups - s_gt_count;

    __shared__ std::uint32_t s_flag_gt[256];
    __shared__ std::uint32_t s_flag_eq[256];
    __shared__ std::uint32_t s_ties_taken;
    if (tid == 0U) {
        s_out_idx = 0U;
        s_ties_taken = 0U;
    }
    __syncthreads();

    for (std::uint32_t g0 = 0U; g0 < own; g0 += 256U) {
        const std::uint32_t g = g0 + tid;
        std::uint32_t is_gt = 0U;
        std::uint32_t is_eq = 0U;
        if (g < own) {
            const std::uint32_t k = sk[g];
            is_gt = (k > thresh) ? 1U : 0U;
            is_eq = (k == thresh) ? 1U : 0U;
        }
        s_flag_gt[tid] = is_gt;
        s_flag_eq[tid] = is_eq;
        __syncthreads();

        // Exclusive scan on s_flag_eq to know exact ascending tie rank within this 256-chunk.
        for (unsigned off = 1U; off < 256U; off <<= 1U) {
            const std::uint32_t ve = (tid >= off) ? s_flag_eq[tid - off] : 0U;
            __syncthreads();
            s_flag_eq[tid] += ve;
            __syncthreads();
        }
        const std::uint32_t eq_rank = s_ties_taken + s_flag_eq[tid] - is_eq;
        const std::uint32_t take = (is_gt != 0U || (is_eq != 0U && eq_rank < ties_allowed)) ? 1U : 0U;
        s_flag_gt[tid] = take;
        __syncthreads();

        // Exclusive scan on `take` to get ascending output position.
        for (unsigned off = 1U; off < 256U; off <<= 1U) {
            const std::uint32_t vt = (tid >= off) ? s_flag_gt[tid - off] : 0U;
            __syncthreads();
            s_flag_gt[tid] += vt;
            __syncthreads();
        }
        if (take != 0U) {
            const std::uint32_t pos_out = (s_out_idx + s_flag_gt[tid] - 1U) * ratio;
            for (std::uint32_t j = 0U; j < ratio; ++j) {
                out_list[pos_out + j] = g * ratio + j;
            }
        }
        __syncthreads();
        if (tid == 0U) {
            s_out_idx += s_flag_gt[255];
            s_ties_taken += s_flag_eq[255];
        }
        __syncthreads();
    }

    // Append own-group tail [own * ratio .. pos].
    const std::uint32_t tail0 = own * ratio;
    const std::uint32_t tail_n = pos - tail0 + 1U;
    if (tid < tail_n) {
        out_list[pick_groups * ratio + tid] = tail0 + tid;
    }
    if (tid == 0U) {
        counts[r] = pick_groups * ratio + tail_n;
    }
}

// ---- 9. Sigmoid + Bias Ordered Top-K Router (ascending expert IDs) -------------------------------------------------

constexpr std::uint32_t kMaxRouterPerLane = 16U;  // up to 512 experts per warp

__global__ __launch_bounds__(32) void sigmoid_route_select_ascending_kernel(
    const float* __restrict__ logits, std::uint32_t experts, const float* __restrict__ bias,
    std::uint32_t top_k, float route_scale, std::uint32_t* __restrict__ ids, float* __restrict__ weights) {
    const std::uint32_t r = blockIdx.x;
    const std::uint32_t lane = threadIdx.x;
    const float* lg = logits + static_cast<std::size_t>(r) * experts;

    float score[kMaxRouterPerLane];
    float key[kMaxRouterPerLane];
    std::uint32_t taken = 0U;
#pragma unroll
    for (std::uint32_t t = 0U; t < kMaxRouterPerLane; ++t) {
        const std::uint32_t e = lane + 32U * t;
        if (e < experts) {
            const float s = ::strix::numeric::declared_sigmoid(lg[e]);
            score[t] = s;
            key[t] = s + (bias ? bias[e] : 0.0F);
        } else {
            score[t] = 0.0F;
            key[t] = 0.0F;
        }
    }

    __shared__ std::uint32_t chosen[32];
    __shared__ float chosen_score[32];
    for (std::uint32_t k = 0U; k < top_k; ++k) {
        const std::uint32_t pick = ::strix::cuda::core::ordered_route_pick(key, experts, taken, lane);
        const std::uint32_t owner = pick & 31U;
        const std::uint32_t slot = pick >> 5U;
        // Constant indices keep the per-lane scores out of local memory.
        float selected = score[0];
#pragma unroll
        for (unsigned t = 1U; t < kMaxRouterPerLane; ++t) {
            if (slot == t) selected = score[t];
        }
        const float sc = __shfl_sync(kFullMask, selected, static_cast<int>(owner));
        if (lane == 0U) {
            chosen[k] = pick;
            chosen_score[k] = sc;
        }
        if (owner == lane) taken |= (1U << slot);
    }

    if (lane == 0U) {
        // Sort chosen (id, score) pairs in ascending expert ID order (matches Hy4 RouteOrder::ascending_id).
        for (std::uint32_t i = 1U; i < top_k; ++i) {
            const std::uint32_t id = chosen[i];
            const float sc = chosen_score[i];
            std::uint32_t j = i;
            while (j > 0U && chosen[j - 1U] > id) {
                chosen[j] = chosen[j - 1U];
                chosen_score[j] = chosen_score[j - 1U];
                --j;
            }
            chosen[j] = id;
            chosen_score[j] = sc;
        }
        float sum = 0.0F;
        for (std::uint32_t k = 0U; k < top_k; ++k) sum = sum + chosen_score[k];
        const float denom = sum + 1e-20F;
        for (std::uint32_t k = 0U; k < top_k; ++k) {
            ids[static_cast<std::size_t>(r) * top_k + k] = chosen[k];
            weights[static_cast<std::size_t>(r) * top_k + k] =
                ((top_k > 1U) ? (chosen_score[k] / denom) : chosen_score[k]) * route_scale;
        }
    }
}

__global__ void selection_ring_kernel(
    const std::uint32_t* lists, const std::uint32_t* counts, std::uint32_t* dst_lists, std::uint32_t* dst_counts,
    std::uint32_t rows, std::uint32_t stride, std::uint32_t slots, const std::uint32_t* d_pos0, bool predecessor) {
    const auto row = rows - gridDim.x + blockIdx.x;
    const auto src = predecessor ? (*d_pos0 - 1U) % slots : row;
    const auto dst = predecessor ? 0U : (*d_pos0 + row) % slots;
    const auto count = counts[src];
    if (threadIdx.x == 0U) dst_counts[dst] = count;
    for (auto j = threadIdx.x; j < count && j < stride; j += blockDim.x)
        dst_lists[std::size_t{dst} * stride + j] = lists[std::size_t{src} * stride + j];
}

template <unsigned FixedWidth = 0>
__global__ void rms_bf16_gain_kernel(const float* x, const std::uint16_t* gain, float* y,
                                     unsigned width, float epsilon, bool double_root) {
    __shared__ float squares[256];
    row_math::rms_bf16_halving_row<FixedWidth != 0>(
        x, gain, y, FixedWidth ? FixedWidth : width, epsilon, FixedWidth ? false : double_root, squares);
}

}  // namespace

void launch_rms_bf16_gain(const float* x, const std::uint16_t* gain, float* y, unsigned rows,
                          unsigned width, float epsilon, cudaStream_t stream, bool double_root) {
    rms_bf16_gain_kernel<><<<rows, 256, 0, stream>>>(x, gain, y, width, epsilon, double_root);
}

void launch_rms_bf16_gain_4096(const float* x, const std::uint16_t* gain, float* y, unsigned rows,
                               float epsilon, cudaStream_t stream) {
    rms_bf16_gain_kernel<4096><<<rows, 256, 0, stream>>>(x, gain, y, 4096, epsilon, false);
}

// ---- Host Launchers ------------------------------------------------------------------------------------------------

cudaError_t enqueue_broadcast_4stream(const float* emb, float* stream_x, std::uint32_t rows,
                                      std::uint32_t hidden, cudaStream_t stream) {
    if (!emb || !stream_x || rows == 0U || hidden == 0U) return cudaErrorInvalidValue;
    const std::size_t total = static_cast<std::size_t>(rows) * hidden;
    const unsigned blocks = static_cast<unsigned>((total + 255U) / 256U);
    broadcast_4stream_kernel<<<blocks, 256U, 0, stream>>>(emb, stream_x, rows, hidden);
    return cudaGetLastError();
}

cudaError_t enqueue_rmsnorm_bf16_double(const float* x, std::uint32_t in_stride, const float* gain,
                                        float* y, std::uint32_t out_stride, std::uint32_t rows,
                                        std::uint32_t width, float eps, cudaStream_t stream,
                                        std::int8_t* a8_codes, float* a8_deltas, std::int32_t* a8_sums) {
    if (!x || (!y && !a8_codes) || rows == 0U || width == 0U || in_stride < width ||
        (y && out_stride < width)) {
        return cudaErrorInvalidValue;
    }
    if (a8_codes != nullptr) {
        if (!a8_deltas || (width % 32U) != 0U) return cudaErrorInvalidValue;
        rmsnorm_bf16_double_kernel<true><<<rows, kRmsThreads, 0, stream>>>(
            x, in_stride, gain, y, out_stride, width, eps, a8_codes, a8_deltas, a8_sums);
    } else {
        rmsnorm_bf16_double_kernel<false><<<rows, kRmsThreads, 0, stream>>>(
            x, in_stride, gain, y, out_stride, width, eps, nullptr, nullptr, nullptr);
    }
    return cudaGetLastError();
}

cudaError_t enqueue_rope_interleaved_bf16(float* x, std::uint32_t rows, std::uint32_t heads,
                                          std::uint32_t row_stride, std::uint32_t head_stride,
                                          std::uint32_t dim_offset, std::uint32_t pairs,
                                          const float* cos_table, const float* sin_table,
                                          std::uint32_t pos0, const std::uint32_t* positions,
                                          cudaStream_t stream, const std::uint32_t* d_pos0,
                                          std::uint16_t* dst_bf16, std::uint32_t dst_row_stride,
                                          std::uint32_t dst_head_stride, std::uint32_t dst_dim_offset) {
    if (!x || !cos_table || !sin_table || rows == 0U || heads == 0U || pairs == 0U) {
        return cudaErrorInvalidValue;
    }
    const std::size_t total = static_cast<std::size_t>(rows) * heads * pairs;
    const unsigned blocks = static_cast<unsigned>((total + 255U) / 256U);
    rope_interleaved_bf16_kernel<<<blocks, 256U, 0, stream>>>(
        x, rows, heads, row_stride, head_stride, dim_offset, pairs, cos_table, sin_table, pos0, positions, d_pos0,
        dst_bf16, dst_row_stride, dst_head_stride, dst_dim_offset);
    return cudaGetLastError();
}

cudaError_t enqueue_bf16_round_bias(float* y, const float* bias, std::uint32_t rows,
                                    std::uint32_t cols, cudaStream_t stream) {
    if (!y || rows == 0U || cols == 0U) return cudaErrorInvalidValue;
    const std::size_t total = static_cast<std::size_t>(rows) * cols;
    const unsigned blocks = static_cast<unsigned>((total + 255U) / 256U);
    bf16_round_bias_kernel<<<blocks, 256U, 0, stream>>>(y, bias, rows, cols);
    return cudaGetLastError();
}

cudaError_t enqueue_swiglu_bf16(const float* gate, const float* up, float* out, std::size_t count,
                                float limit, cudaStream_t stream,
                                std::int8_t* a8_codes, float* a8_deltas, std::int32_t* a8_sums) {
    if (!gate || !up || (!out && !a8_codes) || count == 0U) return cudaErrorInvalidValue;
    if (a8_codes != nullptr) {
        if (!a8_deltas || (count % 32U) != 0U) return cudaErrorInvalidValue;
        const std::size_t groups = count >> 5U;
        const unsigned blocks = static_cast<unsigned>((groups + 7U) / 8U);
        swiglu_bf16_a8_kernel<<<blocks, 256U, 0, stream>>>(gate, up, out, groups, limit, a8_codes, a8_deltas, a8_sums);
    } else {
        const unsigned blocks = static_cast<unsigned>((count + 255U) / 256U);
        swiglu_bf16_kernel<<<blocks, 256U, 0, stream>>>(gate, up, out, count, limit);
    }
    return cudaGetLastError();
}

cudaError_t enqueue_sigmoid_gate_bf16(const float* o, const float* gate, float* out, std::size_t count,
                                      cudaStream_t stream,
                                      std::int8_t* a8_codes, float* a8_deltas, std::int32_t* a8_sums) {
    if (!o || !gate || (!out && !a8_codes) || count == 0U) return cudaErrorInvalidValue;
    if (a8_codes != nullptr) {
        if (!a8_deltas || (count % 32U) != 0U) return cudaErrorInvalidValue;
        const std::size_t groups = count >> 5U;
        const unsigned blocks = static_cast<unsigned>((groups + 7U) / 8U);
        sigmoid_gate_bf16_a8_kernel<<<blocks, 256U, 0, stream>>>(o, gate, out, groups, a8_codes, a8_deltas, a8_sums);
    } else {
        const unsigned blocks = static_cast<unsigned>((count + 255U) / 256U);
        sigmoid_gate_bf16_kernel<<<blocks, 256U, 0, stream>>>(o, gate, out, count);
    }
    return cudaGetLastError();
}

cudaError_t enqueue_add_bf16(const float* a, const float* b, float* out, std::size_t count,
                             cudaStream_t stream) {
    if (!a || !b || !out || count == 0U) return cudaErrorInvalidValue;
    const unsigned blocks = static_cast<unsigned>((count + 255U) / 256U);
    add_bf16_kernel<<<blocks, 256U, 0, stream>>>(a, b, out, count);
    return cudaGetLastError();
}

// Scatter the last ring-sized suffix, or gather the single predecessor for shared-list attention.
cudaError_t enqueue_selection_ring(
    const std::uint32_t* lists, const std::uint32_t* counts, std::uint32_t* dst_lists, std::uint32_t* dst_counts,
    std::uint32_t rows, std::uint32_t stride, std::uint32_t slots, const std::uint32_t* d_pos0,
    bool predecessor, cudaStream_t stream) {
    if (!lists || !counts || !dst_lists || !dst_counts || !rows || !stride || !slots || !d_pos0 ||
        (predecessor && rows != 1U)) return cudaErrorInvalidValue;
    selection_ring_kernel<<<std::min(rows, slots), 256, 0, stream>>>(
        lists, counts, dst_lists, dst_counts, rows, stride, slots, d_pos0, predecessor);
    return cudaGetLastError();
}

cudaError_t enqueue_ckv_norm_rope_store_bf16(
    const float* x, const float* gain, std::uint16_t* dst, std::uint32_t rows, std::uint32_t width, float eps,
    std::uint32_t pairs, const float* cos_table, const float* sin_table,
    std::uint32_t pos0, std::uint32_t ring_slots, cudaStream_t stream, const std::uint32_t* d_pos0) {
    if (!x || !dst || !rows || !width || (ring_slots && rows > ring_slots)) return cudaErrorInvalidValue;
    if (!pairs || !cos_table || !sin_table || pairs > (UINT32_MAX - width) / 2U) return cudaErrorInvalidValue;
    norm_store_bf16_kernel<true><<<rows, kRmsThreads, 0, stream>>>(
        x, gain, dst, width, eps, pairs, cos_table, sin_table, pos0, ring_slots, d_pos0);
    return cudaGetLastError();
}

cudaError_t enqueue_ik_norm_store_bf16(
    const float* x, const float* gain, std::uint16_t* dst, std::uint32_t rows, std::uint32_t width, float eps,
    std::uint32_t pos0, std::uint32_t ring_slots, cudaStream_t stream, const std::uint32_t* d_pos0) {
    if (!x || !dst || !rows || !width || (ring_slots && rows > ring_slots)) return cudaErrorInvalidValue;
    norm_store_bf16_kernel<false><<<rows, kRmsThreads, 0, stream>>>(
        x, gain, dst, width, eps, 0U, nullptr, nullptr, pos0, ring_slots, d_pos0);
    return cudaGetLastError();
}

cudaError_t enqueue_store_bf16_rows(const float* src, std::uint32_t src_stride, std::uint16_t* dst,
                                    std::uint32_t rows, std::uint32_t width, std::uint32_t pos0,
                                    std::uint32_t ring_slots, cudaStream_t stream,
                                    const std::uint32_t* d_pos0) {
    if (!src || !dst || rows == 0U || width == 0U || src_stride < width) return cudaErrorInvalidValue;
    const std::size_t total = static_cast<std::size_t>(rows) * width;
    const unsigned blocks = static_cast<unsigned>((total + 255U) / 256U);
    store_bf16_rows_kernel<<<blocks, 256U, 0, stream>>>(
        src, src_stride, dst, rows, width, pos0, ring_slots, d_pos0);
    return cudaGetLastError();
}

cudaError_t enqueue_store_bf16_rows_batched(const float* src, std::uint32_t src_stride, std::uint16_t* dst,
                                            std::uint32_t rows, std::uint32_t width,
                                            const std::uint32_t* slot_ids, const std::uint32_t* positions,
                                            std::size_t slot_elem_stride, std::uint32_t ring_slots,
                                            cudaStream_t stream) {
    if (!src || !dst || !slot_ids || !positions || rows == 0U || width == 0U || src_stride < width) {
        return cudaErrorInvalidValue;
    }
    const std::size_t total = static_cast<std::size_t>(rows) * width;
    const unsigned blocks = static_cast<unsigned>((total + 255U) / 256U);
    store_bf16_rows_batched_kernel<<<blocks, 256U, 0, stream>>>(
        src, src_stride, dst, rows, width, slot_ids, positions, slot_elem_stride, ring_slots);
    return cudaGetLastError();
}

cudaError_t enqueue_pack_mla_query_bf16(const float* q_lat, const float* qv, std::uint16_t* qt,
                                        std::uint32_t rows, std::uint32_t heads, std::uint32_t kv_lora,
                                        std::uint32_t qk_nope, std::uint32_t qk_rope,
                                        cudaStream_t stream) {
    if (!q_lat || !qv || !qt || rows == 0U || heads == 0U || kv_lora == 0U || qk_rope == 0U) {
        return cudaErrorInvalidValue;
    }
    const std::size_t total = static_cast<std::size_t>(rows) * heads * (kv_lora + qk_rope);
    const unsigned blocks = static_cast<unsigned>((total + 255U) / 256U);
    pack_mla_query_bf16_kernel<<<blocks, 256U, 0, stream>>>(q_lat, qv, qt, rows, heads, kv_lora, qk_nope, qk_rope);
    return cudaGetLastError();
}

template <typename Weight>
static cudaError_t launch_q8_multi(const Q8MultiDescT<Weight>& desc, const float* x, std::uint32_t in_cols,
                                        std::uint32_t rows, cudaStream_t stream) {
    if (!x || desc.n == 0U || desc.n > kMaxMultiQ8 || in_cols == 0U || (in_cols % 32U) != 0U || rows == 0U) {
        return cudaErrorInvalidValue;
    }
    Q8MultiKernelArgs<Weight> ma{};
    ma.n = desc.n;
    ma.round_bf16 = desc.round_bf16;
    const std::size_t row_bytes = static_cast<std::size_t>(in_cols >> 5U) * 34U;
    bool aligned16 = (row_bytes % 16U) == 0U;
    std::uint32_t total_out = 0U;
    for (std::uint32_t i = 0U; i < desc.n; ++i) {
        if (!desc.y[i] || desc.out[i] == 0U) return cudaErrorInvalidValue;
        if constexpr (std::is_same_v<Weight, Q8SplitWeight>) {
            const auto w = desc.w[i];
            if (!w.codes || !w.scales || (reinterpret_cast<std::uintptr_t>(w.codes) & 15U) ||
                (reinterpret_cast<std::uintptr_t>(w.scales) & 1U)) return cudaErrorInvalidValue;
        } else {
            if (!desc.w[i]) return cudaErrorInvalidValue;
            if ((reinterpret_cast<std::uintptr_t>(desc.w[i]) & 15U) != 0U) aligned16 = false;
        }
        ma.w[i] = desc.w[i];
        ma.bias[i] = desc.bias[i];
        ma.y[i] = desc.y[i];
        ma.out[i] = desc.out[i];
        total_out += desc.out[i];
        ma.row_end[i] = total_out;
    }
    const unsigned blocks = (total_out + kQ8Warps - 1U) / kQ8Warps;

    for (std::uint32_t r0 = 0U; r0 < rows; r0 += 8U) {
        const std::uint32_t nr = (rows - r0 < 8U) ? (rows - r0) : 8U;
        Q8MultiKernelArgs<Weight> sub = ma;
        for (std::uint32_t i = 0U; i < desc.n; ++i) {
            sub.y[i] = desc.y[i] + static_cast<std::size_t>(r0) * desc.out[i];
        }
        const float* xr = x + static_cast<std::size_t>(r0) * in_cols;
        auto dispatch = [&]<bool A16>() {
            switch (nr) {
            case 1: q8_linear_f32_multi_kernel<1, A16><<<blocks, kQ8Warps * 32U, 0, stream>>>(sub, xr, in_cols, 1U); break;
            case 2: q8_linear_f32_multi_kernel<2, A16><<<blocks, kQ8Warps * 32U, 0, stream>>>(sub, xr, in_cols, 2U); break;
            case 3: q8_linear_f32_multi_kernel<3, A16><<<blocks, kQ8Warps * 32U, 0, stream>>>(sub, xr, in_cols, 3U); break;
            case 4: q8_linear_f32_multi_kernel<4, A16><<<blocks, kQ8Warps * 32U, 0, stream>>>(sub, xr, in_cols, 4U); break;
            case 5: q8_linear_f32_multi_kernel<5, A16><<<blocks, kQ8Warps * 32U, 0, stream>>>(sub, xr, in_cols, 5U); break;
            case 6: q8_linear_f32_multi_kernel<6, A16><<<blocks, kQ8Warps * 32U, 0, stream>>>(sub, xr, in_cols, 6U); break;
            case 7: q8_linear_f32_multi_kernel<7, A16><<<blocks, kQ8Warps * 32U, 0, stream>>>(sub, xr, in_cols, 7U); break;
            default: q8_linear_f32_multi_kernel<8, A16><<<blocks, kQ8Warps * 32U, 0, stream>>>(sub, xr, in_cols, 8U); break;
            }
        };
        if constexpr (std::is_same_v<Weight, Q8SplitWeight>) dispatch.template operator()<true>();
        else if (aligned16) dispatch.template operator()<true>();
        else dispatch.template operator()<false>();
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

cudaError_t enqueue_q8_linear_f32_multi(const Q8MultiDesc& desc, const float* x, std::uint32_t in_cols,
                                        std::uint32_t rows, cudaStream_t stream) {
    return launch_q8_multi(desc, x, in_cols, rows, stream);
}

cudaError_t enqueue_q8_linear_f32_multi(const Q8SplitMultiDesc& desc, const float* x, std::uint32_t in_cols,
                                        std::uint32_t rows, cudaStream_t stream) {
    return launch_q8_multi(desc, x, in_cols, rows, stream);
}

cudaError_t enqueue_head_q8_linear_f32(const std::uint8_t* w, const float* x, float* y,
                                       std::uint32_t rows, std::uint32_t heads,
                                       std::uint32_t head_in, std::uint32_t head_out,
                                       std::uint32_t x_row_stride, std::uint32_t x_head_stride,
                                       std::uint32_t y_row_stride, std::uint32_t y_head_stride,
                                       bool round_bf16, cudaStream_t stream, std::uint16_t* dst_bf16) {
    if (!w || !x || ((y == nullptr) == (dst_bf16 == nullptr)) || rows == 0U || heads == 0U || head_in == 0U || (head_in % 32U) != 0U || head_out == 0U) {
        return cudaErrorInvalidValue;
    }
    const bool w_aligned16 = (reinterpret_cast<std::uintptr_t>(w) & 15U) == 0U;
    const bool fast_small = w_aligned16 && (head_in <= 256U) && ((head_out % (kHeadQ8Warps * 2U)) == 0U);
    const bool fast_med = !fast_small && w_aligned16 && (head_in <= 512U) && ((head_out % kHeadQ8Warps) == 0U);
    if (dst_bf16 && !fast_small && !fast_med) return cudaErrorNotSupported;
    const dim3 grid_fast_small(head_out / (kHeadQ8Warps * 2U), heads);
    const dim3 grid_std((head_out + kHeadQ8Warps - 1U) / kHeadQ8Warps, heads);

    for (std::uint32_t r0 = 0U; r0 < rows; r0 += 8U) {
        const std::uint32_t nr = (rows - r0 < 8U) ? (rows - r0) : 8U;
        const float* xr = x + static_cast<std::size_t>(r0) * x_row_stride;
        const auto offset = static_cast<std::size_t>(r0) * y_row_stride;
        float* yr = y ? y + offset : nullptr;
        auto* dr = dst_bf16 ? dst_bf16 + offset : nullptr;
        auto launch_r = [&]<int NR>() {
            if (fast_small) {
                head_q8_linear_f32_fast_kernel<NR, 256U, 2U><<<grid_fast_small, kHeadQ8Warps * 32U, 0, stream>>>(
                    w, xr, yr, static_cast<std::uint32_t>(NR), heads, head_in, head_out,
                    x_row_stride, x_head_stride, y_row_stride, y_head_stride, round_bf16, dr);
            } else if (fast_med) {
                head_q8_linear_f32_fast_kernel<NR, 512U, 1U><<<grid_std, kHeadQ8Warps * 32U, 0, stream>>>(
                    w, xr, yr, static_cast<std::uint32_t>(NR), heads, head_in, head_out,
                    x_row_stride, x_head_stride, y_row_stride, y_head_stride, round_bf16, dr);
            } else {
                head_q8_linear_f32_kernel<NR><<<grid_std, kHeadQ8Warps * 32U, 0, stream>>>(
                    w, xr, yr, static_cast<std::uint32_t>(NR), heads, head_in, head_out,
                    x_row_stride, x_head_stride, y_row_stride, y_head_stride, round_bf16);
            }
        };
        switch (nr) {
        case 1: launch_r.template operator()<1>(); break;
        case 2: launch_r.template operator()<2>(); break;
        case 3: launch_r.template operator()<3>(); break;
        case 4: launch_r.template operator()<4>(); break;
        case 5: launch_r.template operator()<5>(); break;
        case 6: launch_r.template operator()<6>(); break;
        case 7: launch_r.template operator()<7>(); break;
        default: launch_r.template operator()<8>(); break;
        }
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

cudaError_t enqueue_mla_attention(const MlaAttentionParams& p, cudaStream_t stream) {
    if (!p.qt || !p.latent || !p.sinks || (!p.out && !p.out_a8_codes) || p.rows == 0U || p.heads == 0U) {
        return cudaErrorInvalidValue;
    }
    if (p.out_a8_codes != nullptr && p.out_a8_deltas == nullptr) {
        return cudaErrorInvalidValue;
    }
    auto finish_fallback_a8 = [&](cudaError_t err) -> cudaError_t {
        if (err != cudaSuccess || p.out_a8_codes == nullptr) return err;
        return dense::launch_quantize_a8(p.out, p.rows * p.heads, kMlaLat / 32U, kMlaLat,
                                         p.out_a8_codes, p.out_a8_deltas, nullptr, kMlaLat, stream);
    };
    if (p.fast_flash_prefill && p.positions == nullptr && p.slot_ids == nullptr) {
        const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(p.latent) & 15U) == 0U) &&
                               ((reinterpret_cast<std::uintptr_t>(p.qt) & 3U) == 0U);
        if (p.sparse_lists == nullptr && p.rows >= 32U) {
            const bool swa_align = flash_mla_swa_align_enabled();
            if (flash_mla_v2_enabled() && aligned16 &&
                ::strix::cuda_core::launch_smem::ensure_smem(
                    reinterpret_cast<const void*>(mla_attn_flash_bf16_v2_kernel<0>), sizeof(FlashMlaV2Smem)) ==
                    cudaSuccess) {
                const std::uint32_t total_q = p.rows * p.heads;
                const dim3 grid((total_q + 63U) / 64U, 1U, 1U);
                mla_attn_flash_bf16_v2_kernel<0><<<grid, 256U, sizeof(FlashMlaV2Smem), stream>>>(
                    p.qt, p.latent, p.sinks, p.out, nullptr, nullptr, 0U,
                    p.rows, p.heads, p.pos0, p.window, p.ring_mask, p.scale, p.d_pos0, swa_align,
                    p.out_a8_codes, p.out_a8_deltas, p.out_a8_only);
                return cudaGetLastError();
            }
            if (!p.out) return cudaErrorInvalidValue;
            const dim3 grid((p.rows + 31U) / 32U, p.heads);
            mla_attn_flash_bf16_kernel<<<grid, 256U, 0, stream>>>(
                p.qt, p.latent, p.sinks, p.out, p.rows, p.heads, p.pos0, p.window, p.ring_mask, p.scale, p.d_pos0,
                swa_align);
            return finish_fallback_a8(cudaGetLastError());
        }
        if (p.sparse_lists != nullptr && p.sparse_counts != nullptr && p.rows > 8U && aligned16 &&
            sparse_flash_mla_enabled()) {
            if (p.shared_sparse_list) {
                if (::strix::cuda_core::launch_smem::ensure_smem(
                        reinterpret_cast<const void*>(mla_attn_flash_bf16_v2_kernel<1>), sizeof(FlashMlaV2Smem)) ==
                    cudaSuccess) {
                    const std::uint32_t total_q = p.rows * p.heads;
                    const dim3 grid((total_q + 63U) / 64U, 1U, 1U);
                    mla_attn_flash_bf16_v2_kernel<1><<<grid, 256U, sizeof(FlashMlaV2Smem), stream>>>(
                        p.qt, p.latent, p.sinks, p.out, p.sparse_lists, p.sparse_counts, p.list_stride,
                        p.rows, p.heads, p.pos0, 0U, 0U, p.scale, p.d_pos0, false,
                        p.out_a8_codes, p.out_a8_deltas, p.out_a8_only);
                    return cudaGetLastError();
                }
            } else if (p.heads <= 32U) {
                if (::strix::cuda_core::launch_smem::ensure_smem(
                        reinterpret_cast<const void*>(mla_attn_flash_bf16_v2_sparse32_kernel),
                        sizeof(FlashMlaSparse32Smem)) == cudaSuccess) {
                    const dim3 grid(p.rows, 1U, 1U);
                    mla_attn_flash_bf16_v2_sparse32_kernel<<<grid, 256U, sizeof(FlashMlaSparse32Smem), stream>>>(
                        p.qt, p.latent, p.sinks, p.out, p.sparse_lists, p.sparse_counts, p.list_stride,
                        p.rows, p.heads, p.scale, p.out_a8_codes, p.out_a8_deltas, p.out_a8_only);
                    return cudaGetLastError();
                }
            } else {
                if (::strix::cuda_core::launch_smem::ensure_smem(
                        reinterpret_cast<const void*>(mla_attn_flash_bf16_v2_kernel<2>), sizeof(FlashMlaV2Smem)) ==
                    cudaSuccess) {
                    const dim3 grid(p.rows, (p.heads + 63U) / 64U, 1U);
                    mla_attn_flash_bf16_v2_kernel<2><<<grid, 256U, sizeof(FlashMlaV2Smem), stream>>>(
                        p.qt, p.latent, p.sinks, p.out, p.sparse_lists, p.sparse_counts, p.list_stride,
                        p.rows, p.heads, p.pos0, 0U, 0U, p.scale, p.d_pos0, false,
                        p.out_a8_codes, p.out_a8_deltas, p.out_a8_only);
                    return cudaGetLastError();
                }
            }
        }
    }
    if (!p.out) return cudaErrorInvalidValue;
    const bool shared_kv_multirow = (p.positions == nullptr) && (p.slot_ids == nullptr) &&
                                    (p.rows >= 2U) && (p.rows <= 8U) &&
                                    (p.sparse_lists == nullptr || p.shared_sparse_list);

    constexpr std::uint32_t kMlaSplitChunk = 64U;
    const std::uint32_t cap = std::min<std::uint32_t>(p.max_splits, 64U);
    std::uint32_t max_kv = 0U;
    if (p.positions != nullptr) {
        max_kv = p.max_pos + 1U;
    } else if (p.d_pos0 != nullptr) {
        if (p.split_max_kv != 0U) {
            max_kv = p.split_max_kv;
        } else if (p.max_pos != 0U) {
            max_kv = p.max_pos + 1U;
        } else {
            max_kv = cap * kMlaSplitChunk;
        }
    } else {
        max_kv = p.pos0 + p.rows;
    }

    if (p.sparse_lists != nullptr) {
        const std::uint32_t sparse_bound = p.shared_sparse_list ? (p.list_stride + p.rows) : p.list_stride;
        max_kv = (p.d_pos0 != nullptr && p.split_max_kv != 0U) ? std::min(sparse_bound, p.split_max_kv) : sparse_bound;
    } else if (p.window != 0U) {
        if (p.d_pos0 != nullptr && p.split_max_kv == 0U && p.max_pos == 0U) {
            max_kv = p.window;
        } else {
            max_kv = std::min(max_kv, p.window);
        }
    }

    std::uint32_t num_splits = 1U;
    if (p.rows <= p.split_max_rows && max_kv > kMlaSplitChunk && p.split_m && p.split_l && p.split_o && p.max_splits > 1U) {
        num_splits = std::clamp((max_kv + kMlaSplitChunk - 1U) / kMlaSplitChunk, 1U, cap);
    }

    if (shared_kv_multirow) {
        if (p.rows <= 2U) {
            const dim3 split_grid((p.heads + 1U) / 2U, num_splits, 1U);
            mla_attn_split_multirow_kernel<2U, 4U><<<split_grid, 128U, 0, stream>>>(
                p.qt, p.latent, p.sinks, p.out, p.split_m, p.split_l, p.split_o,
                p.sparse_lists, p.sparse_counts, p.rows, p.heads, p.pos0,
                p.window, p.ring_mask, num_splits, p.scale, p.shared_sparse_list, p.d_pos0);
        } else if (p.rows <= 4U) {
            const dim3 split_grid(p.heads, num_splits, 1U);
            mla_attn_split_multirow_kernel<1U, 4U><<<split_grid, 128U, 0, stream>>>(
                p.qt, p.latent, p.sinks, p.out, p.split_m, p.split_l, p.split_o,
                p.sparse_lists, p.sparse_counts, p.rows, p.heads, p.pos0,
                p.window, p.ring_mask, num_splits, p.scale, p.shared_sparse_list, p.d_pos0);
        } else {
            const dim3 split_grid(p.heads, num_splits, 1U);
            mla_attn_split_multirow_kernel<1U, 8U><<<split_grid, 256U, 0, stream>>>(
                p.qt, p.latent, p.sinks, p.out, p.split_m, p.split_l, p.split_o,
                p.sparse_lists, p.sparse_counts, p.rows, p.heads, p.pos0,
                p.window, p.ring_mask, num_splits, p.scale, p.shared_sparse_list, p.d_pos0);
        }
    } else {
        const dim3 split_grid((p.heads + kMlaHeadsPerCta - 1U) / kMlaHeadsPerCta, num_splits, p.rows);
        mla_attn_split_kernel<<<split_grid, kMlaHeadsPerCta * 32U, 0, stream>>>(
            p.qt, p.latent, p.sinks, p.out, p.split_m, p.split_l, p.split_o,
            p.sparse_lists, p.sparse_counts, p.list_stride, p.heads, p.pos0,
            p.window, p.ring_mask, num_splits, p.scale, p.shared_sparse_list,
            p.slot_ids, p.positions, p.latent_slot_stride, p.d_pos0);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;

    if (num_splits > 1U) {
        const bool vec4_ok = ((reinterpret_cast<std::uintptr_t>(p.out) |
                               reinterpret_cast<std::uintptr_t>(p.split_o)) & 15U) == 0U;
        if (vec4_ok) {
            mla_attn_reduce_kernel<true><<<dim3(p.heads, p.rows), 128U, 0, stream>>>(
                p.split_m, p.split_l, p.split_o, p.sinks, p.out, p.heads, num_splits);
        } else {
            mla_attn_reduce_kernel<false><<<dim3(p.heads, p.rows), 128U, 0, stream>>>(
                p.split_m, p.split_l, p.split_o, p.sinks, p.out, p.heads, num_splits);
        }
        return finish_fallback_a8(cudaGetLastError());
    }
    return finish_fallback_a8(cudaSuccess);
}

cudaError_t enqueue_indexer_pool_groups(const IndexerPoolParams& p, cudaStream_t stream) {
    std::uint32_t launch_groups = p.num_groups;
    if (p.d_pos0 != nullptr && p.group_ids == nullptr && p.rows != 0U) {
        launch_groups = (p.rows + kIdxRatio - 1U) / kIdxRatio;
    }
    if (launch_groups == 0U) return cudaSuccess;
    if (!p.token_ring || p.ring_slots < kIdxRatio || !p.w_value_q8 || !p.w_gate_q8 ||
        !p.ape || !p.norm_w || !p.cos_table || !p.sin_table || !p.group_keys) {
        return cudaErrorInvalidValue;
    }
    indexer_pool_groups_kernel<<<launch_groups, kIdxDim, 0, stream>>>(
        p.token_ring, p.ring_slots, p.w_value_q8, p.w_gate_q8, p.ape, p.norm_w,
        p.cos_table, p.sin_table, p.group_keys, p.first_group, p.rms_eps,
        p.slot_ids, p.group_ids, p.token_slot_stride, p.group_slot_stride,
        p.d_pos0, p.rows);
    return cudaGetLastError();
}

cudaError_t enqueue_indexer_score_select(const IndexerSelectParams& p, cudaStream_t stream) {
    if (p.rows == 0U) return cudaSuccess;
    if (!p.group_keys || !p.iq || !p.hw || !p.score_keys || !p.lists || !p.counts || p.group_cap == 0U) {
        return cudaErrorInvalidValue;
    }
    if (p.ratio == 0U || p.ratio > 256U || p.pick_groups == 0U) {
        return cudaErrorInvalidValue;
    }
    const std::uint64_t required_stride = (static_cast<std::uint64_t>(p.pick_groups) + 1ULL) * p.ratio;
    if (static_cast<std::uint64_t>(p.list_stride) < required_stride) {
        return cudaErrorInvalidValue;
    }
    std::uint64_t max_own64 = 0U;
    if (p.positions != nullptr) {
        max_own64 = static_cast<std::uint64_t>(p.max_pos) / p.ratio;
    } else if (p.d_pos0 != nullptr) {
        max_own64 = (p.max_pos != 0U)
            ? (static_cast<std::uint64_t>(p.max_pos) / p.ratio)
            : static_cast<std::uint64_t>(p.group_cap);
    } else {
        const std::uint64_t last_pos = static_cast<std::uint64_t>(p.pos0) + (p.rows - 1U);
        max_own64 = last_pos / p.ratio;
    }
    if (max_own64 > p.group_cap) return cudaErrorInvalidValue;
    const auto max_own = static_cast<std::uint32_t>(max_own64);
    if (max_own > p.pick_groups) {
        const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(p.group_keys) & 15U) == 0U) &&
                               ((reinterpret_cast<std::uintptr_t>(p.iq) & 15U) == 0U) &&
                               ((p.slot_ids == nullptr) || ((p.group_slot_stride & 7U) == 0U));
        if (p.rows <= 8U) {
            constexpr unsigned kTiles = 1U;  // 32 groups/CTA for decode/verify SM occupancy
            const dim3 score_grid((max_own + kTiles * 32U - 1U) / (kTiles * 32U), p.rows);
            if (aligned16) {
                indexer_score_kernel<kTiles, true><<<score_grid, 128U, 0, stream>>>(
                    p.group_keys, p.iq, p.hw, p.score_keys, p.pos0, p.pick_groups, p.ratio, p.group_cap, p.head_scale,
                    p.slot_ids, p.positions, p.group_slot_stride, p.d_pos0);
            } else {
                indexer_score_kernel<kTiles, false><<<score_grid, 128U, 0, stream>>>(
                    p.group_keys, p.iq, p.hw, p.score_keys, p.pos0, p.pick_groups, p.ratio, p.group_cap, p.head_scale,
                    p.slot_ids, p.positions, p.group_slot_stride, p.d_pos0);
            }
        } else {
            constexpr unsigned kTiles = 4U;  // 128 groups/CTA for prefill s_q reuse
            const dim3 score_grid((max_own + kTiles * 32U - 1U) / (kTiles * 32U), p.rows);
            if (aligned16) {
                indexer_score_kernel<kTiles, true><<<score_grid, 128U, 0, stream>>>(
                    p.group_keys, p.iq, p.hw, p.score_keys, p.pos0, p.pick_groups, p.ratio, p.group_cap, p.head_scale,
                    p.slot_ids, p.positions, p.group_slot_stride, p.d_pos0);
            } else {
                indexer_score_kernel<kTiles, false><<<score_grid, 128U, 0, stream>>>(
                    p.group_keys, p.iq, p.hw, p.score_keys, p.pos0, p.pick_groups, p.ratio, p.group_cap, p.head_scale,
                    p.slot_ids, p.positions, p.group_slot_stride, p.d_pos0);
            }
        }
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
    }
    indexer_radix_select_kernel<<<p.rows, 256U, 0, stream>>>(
        p.score_keys, p.lists, p.counts, p.pos0, p.group_cap, p.pick_groups, p.ratio, p.list_stride,
        p.positions, p.d_pos0);
    return cudaGetLastError();
}

cudaError_t enqueue_sigmoid_route_select_ascending(std::uint32_t rows, const float* logits,
                                                   std::uint32_t experts, const float* bias,
                                                   std::uint32_t top_k, float route_scale,
                                                   std::uint32_t* ids, float* weights,
                                                   cudaStream_t stream) {
    if (!logits || !ids || !weights || rows == 0U || experts == 0U || experts > 512U ||
        top_k == 0U || top_k > 32U || top_k > experts) {
        return cudaErrorInvalidValue;
    }
    sigmoid_route_select_ascending_kernel<<<rows, 32U, 0, stream>>>(
        logits, experts, bias, top_k, route_scale, ids, weights);
    return cudaGetLastError();
}

}  // namespace strix::cuda::core::mla_ops
