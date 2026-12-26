#pragma once
// Shared Blackwell (sm_120a) W4A8 INT4 decode/verify/batch kernels (R >= 1).
//
// Exploits the fact that group-256 asymmetric INT4 models with dynamic per-row
// A8 activations already quantize activations to exact signed INT8 * FP16_scale:
//   W[n, k] = (q_w + offset_g) * scale_g,   q_w in [0, 15]
//   X[r, k] = q_x * x_scale_r,              q_x in [-127, 127]
//
// Inside each 256-element group, INT8 Tensor Core mma.sync.m16n8k32.s32.s8.s8.s32
// accumulates the exact integer dot product d_int = sum(q_w * q_x) and group sum
// sx = sum(q_x) with ZERO rounding error, then applies the single FP32 epilogue:
//   acc = fmaf(fmaf(offset_g, float(sx), float(d_int)), scale_g, acc)
//
// Fixed per-shape SplitK guarantees bit-exact invariance across R >= 1
// (exact greedy parity between Plain R=1 and Adaptive/Full DFlash-2 / Cohort R>=2).

#include "../../ptx.cuh"
#include "strix/weight/formats/scalar_float.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strix::cuda::core::nvfp4::sm120 {

namespace a8_detail {

// Unpack 4 consecutive low-nibble INT4 values (low 16 bits of w) into 4 packed
// signed int8 bytes (0..15) in order [n0, n1, n2, n3].
__device__ __forceinline__ unsigned unpack4_nibbles_lo(unsigned w) {
    unsigned b0 = w & 0x0F0FU;         // byte0=n0, byte1=n2
    unsigned b1 = (w >> 4U) & 0x0F0FU; // byte0=n1, byte1=n3
    return __byte_perm(b0, b1, 0x5140U);
}

__device__ __forceinline__ float warp_max_a8(float v) {
#pragma unroll
    for (unsigned d = 16U; d > 0U; d >>= 1U)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, d));
    return v;
}

__device__ __forceinline__ int warp_sum_a8(int v) {
#pragma unroll
    for (unsigned d = 16U; d > 0U; d >>= 1U)
        v += __shfl_xor_sync(0xffffffffU, v, d);
    return v;
}

// Fused per-row FP32 -> INT8 quantization + exact per-256-group INT32 sums.
// Matches exec::dense_step::quantize's exact FP16 row scale formula:
//   scale = __half2float(__float2half(fmaxf(max|x| / 127.0f, 2^-24))).
// Grid: (rows), Block: 256 (8 warps). Requires width % 256 == 0.
__global__ void quantize_a8_rows_kernel(const float* __restrict__ src,
                                        std::int8_t* __restrict__ dst_q8,
                                        float* __restrict__ dst_scales,
                                        int* __restrict__ dst_grp_sums,
                                        unsigned width) {
    __shared__ float smem_max[8];
    const unsigned row = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5U;
    const unsigned lane = tid & 31U;
    const unsigned vec4_width = width >> 2U;
    const unsigned num_groups = width >> 8U;

    const float4* row_src = reinterpret_cast<const float4*>(src + std::size_t{row} * width);
    float local_max = 0.0f;
    for (unsigned i = tid; i < vec4_width; i += 256U) {
        float4 v = row_src[i];
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)),
                                           fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    local_max = warp_max_a8(local_max);
    if (lane == 0U) smem_max[warp] = local_max;
    __syncthreads();

    if (warp == 0U) {
        float m = (lane < 8U) ? smem_max[lane] : 0.0f;
        for (unsigned d = 4U; d > 0U; d >>= 1U)
            m = fmaxf(m, __shfl_xor_sync(0xffffffffU, m, d));
        if (lane == 0U) {
            float sc = __half2float(__float2half(fmaxf(m / 127.0f, 0x1p-24f)));
            smem_max[0] = sc;
            dst_scales[row] = sc;
        }
    }
    __syncthreads();

    const float scale = smem_max[0];
    int* row_gs = dst_grp_sums + std::size_t{row} * num_groups;
    char4* row_dst = reinterpret_cast<char4*>(dst_q8 + std::size_t{row} * width);

    auto q_one = [&](float v) -> int {
        float q = fminf(127.0f, fmaxf(-127.0f, nearbyintf(v / scale)));
        return static_cast<int>(q);
    };

    // Each warp handles one full 256-element group per iteration (32 lanes * 2 float4s = 256 elems).
    for (unsigned g = warp; g < num_groups; g += 8U) {
        const unsigned base4 = g * 64U; // 256 / 4 = 64 float4s per group
        float4 a = row_src[base4 + lane];
        float4 b = row_src[base4 + 32U + lane];
        int ax = q_one(a.x), ay = q_one(a.y), az = q_one(a.z), aw = q_one(a.w);
        int bx = q_one(b.x), by = q_one(b.y), bz = q_one(b.z), bw = q_one(b.w);
        row_dst[base4 + lane] = make_char4(static_cast<signed char>(ax),
                                           static_cast<signed char>(ay),
                                           static_cast<signed char>(az),
                                           static_cast<signed char>(aw));
        row_dst[base4 + 32U + lane] = make_char4(static_cast<signed char>(bx),
                                                 static_cast<signed char>(by),
                                                 static_cast<signed char>(bz),
                                                 static_cast<signed char>(bw));
        int sum = (ax + ay + az + aw) + (bx + by + bz + bw);
        sum = warp_sum_a8(sum);
        if (lane == 0U) row_gs[g] = sum;
    }
}

// Fused pre-RMSNorm + per-row INT8 quantization + exact per-256-group INT32 sums.
// Preserves op::norm's exact visit_row(batch=8) reduction order; bitwise identical to
// op::norm + quantize_a8_rows.
__global__ void norm_a8_rows_kernel(const float* __restrict__ x,
                                    float* __restrict__ y,
                                    const unsigned short* __restrict__ w_pre,
                                    std::int8_t* __restrict__ dst_q8,
                                    float* __restrict__ dst_scales,
                                    int* __restrict__ dst_grp_sums,
                                    unsigned width, float eps) {
    __shared__ float smem[256];
    namespace fp = weight::scalar_float;
    const unsigned row = blockIdx.x;
    const unsigned t = threadIdx.x;
    const unsigned warp = t >> 5U;
    const unsigned lane = t & 31U;
    const std::size_t base = std::size_t{row} * width;

    float s = 0.0f;
    unsigned j = t;
    for (; j + 7U * 256U < width; j += 8U * 256U) {
        float vals[8];
#pragma unroll
        for (unsigned k = 0U; k < 8U; ++k) vals[k] = x[base + j + k * 256U];
#pragma unroll
        for (unsigned k = 0U; k < 8U; ++k) s += vals[k] * vals[k];
    }
    for (; j < width; j += 256U) { float v = x[base + j]; s += v * v; }
    smem[t] = s;
    __syncthreads();
    for (unsigned d = 128U; d >= 32U; d >>= 1U) {
        if (t < d) smem[t] += smem[t + d];
        __syncthreads();
    }
    if (t < 32U) {
        float v = smem[t];
        for (unsigned d = 16U; d; d >>= 1U) v += __shfl_down_sync(0xffffffffU, v, d);
        if (t == 0U) smem[0] = v;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(smem[0] / width + eps);

    float peak = 0.0f;
    j = t;
    for (; j + 7U * 256U < width; j += 8U * 256U) {
        float vx[8], vw[8];
#pragma unroll
        for (unsigned k = 0U; k < 8U; ++k) {
            unsigned idx = j + k * 256U;
            vx[k] = x[base + idx];
            vw[k] = fp::u2f(unsigned(w_pre[idx]) << 16U) + 1.0f;
        }
#pragma unroll
        for (unsigned k = 0U; k < 8U; ++k) {
            float yn = fp::bf16_round(vx[k] * inv * vw[k]);
            y[base + j + k * 256U] = yn;
            peak = fmaxf(peak, fabsf(yn));
        }
    }
    for (; j < width; j += 256U) {
        float vw = fp::u2f(unsigned(w_pre[j]) << 16U) + 1.0f;
        float yn = fp::bf16_round(x[base + j] * inv * vw);
        y[base + j] = yn;
        peak = fmaxf(peak, fabsf(yn));
    }
    peak = warp_max_a8(peak);
    __syncthreads();
    if (lane == 0U) smem[warp] = peak;
    __syncthreads();
    if (warp == 0U) {
        float m = (lane < 8U) ? smem[lane] : 0.0f;
        for (unsigned d = 4U; d > 0U; d >>= 1U)
            m = fmaxf(m, __shfl_xor_sync(0xffffffffU, m, d));
        if (lane == 0U) {
            float sc = __half2float(__float2half(fmaxf(m / 127.0f, 0x1p-24f)));
            smem[0] = sc;
            dst_scales[row] = sc;
        }
    }
    __syncthreads();

    const float scale = smem[0];
    const unsigned num_groups = width >> 8U;
    const float4* row_src = reinterpret_cast<const float4*>(y + base);
    char4* row_dst = reinterpret_cast<char4*>(dst_q8 + base);
    int* row_gs = dst_grp_sums + std::size_t{row} * num_groups;
    auto q_one = [&](float v) -> int {
        return static_cast<int>(fminf(127.0f, fmaxf(-127.0f, nearbyintf(v / scale))));
    };
    for (unsigned g = warp; g < num_groups; g += 8U) {
        const unsigned base4 = g * 64U;
        float4 a = row_src[base4 + lane];
        float4 b = row_src[base4 + 32U + lane];
        int ax = q_one(a.x), ay = q_one(a.y), az = q_one(a.z), aw = q_one(a.w);
        int bx = q_one(b.x), by = q_one(b.y), bz = q_one(b.z), bw = q_one(b.w);
        row_dst[base4 + lane] = make_char4(static_cast<signed char>(ax), static_cast<signed char>(ay),
                                           static_cast<signed char>(az), static_cast<signed char>(aw));
        row_dst[base4 + 32U + lane] = make_char4(static_cast<signed char>(bx), static_cast<signed char>(by),
                                                 static_cast<signed char>(bz), static_cast<signed char>(bw));
        int sum = warp_sum_a8((ax + ay + az + aw) + (bx + by + bz + bw));
        if (lane == 0U) row_gs[g] = sum;
    }
}

// Fused post-norm residual + next pre-norm + INT8 A8 quantization + per-256-group sums.
// Bitwise identical to op::norm(post) + op::norm(pre) + quantize_a8_rows.
__global__ void norm_residual_prenorm_a8_rows_kernel(float* __restrict__ y,
                                                     float* __restrict__ x,
                                                     const unsigned short* __restrict__ w_post,
                                                     const unsigned short* __restrict__ w_pre,
                                                     std::int8_t* __restrict__ dst_q8,
                                                     float* __restrict__ dst_scales,
                                                     int* __restrict__ dst_grp_sums,
                                                     unsigned width, float eps_post, float eps_pre,
                                                     unsigned* __restrict__ clear_row_max = nullptr) {
    __shared__ float smem[256];
    namespace fp = weight::scalar_float;
    const unsigned row = blockIdx.x;
    const unsigned t = threadIdx.x;
    const unsigned warp = t >> 5U;
    const unsigned lane = t & 31U;
    const std::size_t base = std::size_t{row} * width;
    if (clear_row_max && t == 0U) clear_row_max[row] = 0U;

    float s1 = 0.0f;
    unsigned j = t;
    for (; j + 7U * 256U < width; j += 8U * 256U) {
        float vals[8];
#pragma unroll
        for (unsigned k = 0U; k < 8U; ++k) vals[k] = y[base + j + k * 256U];
#pragma unroll
        for (unsigned k = 0U; k < 8U; ++k) s1 += vals[k] * vals[k];
    }
    for (; j < width; j += 256U) { float v = y[base + j]; s1 += v * v; }
    smem[t] = s1;
    __syncthreads();
    for (unsigned d = 128U; d >= 32U; d >>= 1U) {
        if (t < d) smem[t] += smem[t + d];
        __syncthreads();
    }
    if (t < 32U) {
        float v = smem[t];
        for (unsigned d = 16U; d; d >>= 1U) v += __shfl_down_sync(0xffffffffU, v, d);
        if (t == 0U) smem[0] = v;
    }
    __syncthreads();
    const float inv1 = 1.0f / sqrtf(smem[0] / width + eps_post);

    float s2 = 0.0f;
    j = t;
    for (; j + 7U * 256U < width; j += 8U * 256U) {
        float vy[8], vw[8], vx[8];
#pragma unroll
        for (unsigned k = 0U; k < 8U; ++k) {
            unsigned idx = j + k * 256U;
            vy[k] = y[base + idx];
            vw[k] = fp::u2f(unsigned(w_post[idx]) << 16U) + 1.0f;
            vx[k] = x[base + idx];
        }
#pragma unroll
        for (unsigned k = 0U; k < 8U; ++k) {
            float xn = fp::bf16_round(vx[k] + fp::bf16_round(vy[k] * inv1 * vw[k]));
            x[base + j + k * 256U] = xn;
            s2 += xn * xn;
        }
    }
    for (; j < width; j += 256U) {
        float vw = fp::u2f(unsigned(w_post[j]) << 16U) + 1.0f;
        float xn = fp::bf16_round(x[base + j] + fp::bf16_round(y[base + j] * inv1 * vw));
        x[base + j] = xn;
        s2 += xn * xn;
    }
    __syncthreads();
    smem[t] = s2;
    __syncthreads();
    for (unsigned d = 128U; d >= 32U; d >>= 1U) {
        if (t < d) smem[t] += smem[t + d];
        __syncthreads();
    }
    if (t < 32U) {
        float v = smem[t];
        for (unsigned d = 16U; d; d >>= 1U) v += __shfl_down_sync(0xffffffffU, v, d);
        if (t == 0U) smem[0] = v;
    }
    __syncthreads();
    const float inv2 = 1.0f / sqrtf(smem[0] / width + eps_pre);

    float peak = 0.0f;
    j = t;
    for (; j + 7U * 256U < width; j += 8U * 256U) {
        float vx[8], vw[8];
#pragma unroll
        for (unsigned k = 0U; k < 8U; ++k) {
            unsigned idx = j + k * 256U;
            vx[k] = x[base + idx];
            vw[k] = fp::u2f(unsigned(w_pre[idx]) << 16U) + 1.0f;
        }
#pragma unroll
        for (unsigned k = 0U; k < 8U; ++k) {
            float yn = fp::bf16_round(vx[k] * inv2 * vw[k]);
            y[base + j + k * 256U] = yn;
            peak = fmaxf(peak, fabsf(yn));
        }
    }
    for (; j < width; j += 256U) {
        float vw = fp::u2f(unsigned(w_pre[j]) << 16U) + 1.0f;
        float yn = fp::bf16_round(x[base + j] * inv2 * vw);
        y[base + j] = yn;
        peak = fmaxf(peak, fabsf(yn));
    }
    peak = warp_max_a8(peak);
    __syncthreads();
    if (lane == 0U) smem[warp] = peak;
    __syncthreads();
    if (warp == 0U) {
        float m = (lane < 8U) ? smem[lane] : 0.0f;
        for (unsigned d = 4U; d > 0U; d >>= 1U)
            m = fmaxf(m, __shfl_xor_sync(0xffffffffU, m, d));
        if (lane == 0U) {
            float sc = __half2float(__float2half(fmaxf(m / 127.0f, 0x1p-24f)));
            smem[0] = sc;
            dst_scales[row] = sc;
        }
    }
    __syncthreads();

    const float scale = smem[0];
    const unsigned num_groups = width >> 8U;
    const float4* row_src = reinterpret_cast<const float4*>(y + base);
    char4* row_dst = reinterpret_cast<char4*>(dst_q8 + base);
    int* row_gs = dst_grp_sums + std::size_t{row} * num_groups;
    auto q_one = [&](float v) -> int {
        return static_cast<int>(fminf(127.0f, fmaxf(-127.0f, nearbyintf(v / scale))));
    };
    for (unsigned g = warp; g < num_groups; g += 8U) {
        const unsigned base4 = g * 64U;
        float4 a = row_src[base4 + lane];
        float4 b = row_src[base4 + 32U + lane];
        int ax = q_one(a.x), ay = q_one(a.y), az = q_one(a.z), aw = q_one(a.w);
        int bx = q_one(b.x), by = q_one(b.y), bz = q_one(b.z), bw = q_one(b.w);
        row_dst[base4 + lane] = make_char4(static_cast<signed char>(ax), static_cast<signed char>(ay),
                                           static_cast<signed char>(az), static_cast<signed char>(aw));
        row_dst[base4 + 32U + lane] = make_char4(static_cast<signed char>(bx), static_cast<signed char>(by),
                                                 static_cast<signed char>(bz), static_cast<signed char>(bw));
        int sum = warp_sum_a8((ax + ay + az + aw) + (bx + by + bz + bw));
        if (lane == 0U) row_gs[g] = sum;
    }
}

// Multi-CTA SwiGLU + exact deterministic atomicMax row peak (positive IEEE754 bits).
// Grid: (ceil(width / 1024), rows), Block: 256. Caller must ensure row_max_bits[0..rows) == 0.
__global__ void swiglu_rowmax_kernel(float* __restrict__ gate,
                                     const float* __restrict__ up,
                                     unsigned* __restrict__ row_max_bits,
                                     unsigned width) {
    __shared__ float smem[8];
    namespace fp = weight::scalar_float;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5U;
    const unsigned lane = tid & 31U;
    const unsigned row = blockIdx.y;
    const unsigned vec4_w = width >> 2U;
    const unsigned i = blockIdx.x * 256U + tid;
    float local_max = 0.0f;
    if (i < vec4_w) {
        float4* gv = reinterpret_cast<float4*>(gate) + std::size_t{row} * vec4_w;
        const float4* uv = reinterpret_cast<const float4*>(up) + std::size_t{row} * vec4_w;
        const float4 g = gv[i], u = uv[i];
        auto act = [](float a, float b) -> float {
            return fp::bf16_round(a / (1.0f + expf(-a)) * b);
        };
        const float4 out{act(g.x, u.x), act(g.y, u.y), act(g.z, u.z), act(g.w, u.w)};
        gv[i] = out;
        local_max = fmaxf(fmaxf(fabsf(out.x), fabsf(out.y)), fmaxf(fabsf(out.z), fabsf(out.w)));
    }
    local_max = warp_max_a8(local_max);
    if (lane == 0U) smem[warp] = local_max;
    __syncthreads();
    if (warp == 0U) {
        float m = (lane < 8U) ? smem[lane] : 0.0f;
        for (unsigned d = 4U; d > 0U; d >>= 1U)
            m = fmaxf(m, __shfl_xor_sync(0xffffffffU, m, d));
        if (lane == 0U && m > 0.0f) atomicMax(row_max_bits + row, __float_as_uint(m));
    }
}

// Multi-CTA A8 quantization from precomputed row_max_bits (1 warp per 256-elem group).
// Grid: (ceil((width / 256) / 8), rows), Block: 256. Bitwise identical to quantize_a8_rows.
__global__ void quantize_a8_from_max_kernel(const float* __restrict__ src,
                                            const unsigned* __restrict__ row_max_bits,
                                            std::int8_t* __restrict__ dst_q8,
                                            float* __restrict__ dst_scales,
                                            int* __restrict__ dst_grp_sums,
                                            unsigned width) {
    const unsigned row = blockIdx.y;
    const unsigned warp = threadIdx.x >> 5U;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned g = blockIdx.x * 8U + warp;
    const unsigned num_groups = width >> 8U;
    if (g >= num_groups) return;
    const float m = __uint_as_float(row_max_bits[row]);
    const float scale = __half2float(__float2half(fmaxf(m / 127.0f, 0x1p-24f)));
    if (g == 0U && lane == 0U) dst_scales[row] = scale;
    const float4* row_src = reinterpret_cast<const float4*>(src + std::size_t{row} * width);
    char4* row_dst = reinterpret_cast<char4*>(dst_q8 + std::size_t{row} * width);
    int* row_gs = dst_grp_sums + std::size_t{row} * num_groups;
    auto q_one = [&](float v) -> int {
        return static_cast<int>(fminf(127.0f, fmaxf(-127.0f, nearbyintf(v / scale))));
    };
    const unsigned base4 = g * 64U;
    float4 a = row_src[base4 + lane];
    float4 b = row_src[base4 + 32U + lane];
    int ax = q_one(a.x), ay = q_one(a.y), az = q_one(a.z), aw = q_one(a.w);
    int bx = q_one(b.x), by = q_one(b.y), bz = q_one(b.z), bw = q_one(b.w);
    row_dst[base4 + lane] = make_char4(static_cast<signed char>(ax), static_cast<signed char>(ay),
                                       static_cast<signed char>(az), static_cast<signed char>(aw));
    row_dst[base4 + 32U + lane] = make_char4(static_cast<signed char>(bx), static_cast<signed char>(by),
                                             static_cast<signed char>(bz), static_cast<signed char>(bw));
    int sum = warp_sum_a8((ax + ay + az + aw) + (bx + by + bz + bw));
    if (lane == 0U) row_gs[g] = sum;
}

// Software-pipelined INT8 Tensor Core m16n8k32 kernel for INT4 weights x A8 activations.
// Each warp computes 16 output channels x (8 * Fragments) activation rows.
// `SplitK` warps collaborate along the 256-element K groups inside a single CTA
// (deterministic shared-memory reduction; zero external partial buffer).
template <unsigned Warps, unsigned Fragments, unsigned SplitK, bool Prefetch = true>
__global__ void int4_mma_s8_rows(const unsigned* __restrict__ codes,
                                 const __half* __restrict__ scales,
                                 const __half* __restrict__ offsets,
                                 const std::int8_t* __restrict__ x_q8,
                                 const float* __restrict__ x_scales,
                                 const int* __restrict__ x_grp_sums,
                                 float* __restrict__ output,
                                 unsigned n, unsigned k, unsigned rows, unsigned parts) {
    constexpr unsigned Groups = Warps / SplitK;
    const unsigned warp = threadIdx.x >> 5U;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned g = lane >> 2U;  // 0..7
    const unsigned t = lane & 3U;   // 0..3
    const unsigned grp_id = warp / SplitK;
    const unsigned sk = warp % SplitK;
    const unsigned n_base = (blockIdx.x * Groups + grp_id) * 16U;
    if (n_base >= n) return;

    const unsigned panel_k = k / parts;
    const unsigned panel_u32 = panel_k >> 3U;  // uint32 words per row per panel
    const unsigned panel_grp = panel_k >> 8U;  // 256-element groups per panel
    const unsigned k_u32 = k >> 2U;            // int32 words per activation row
    const unsigned total_grp = parts * panel_grp;
    const unsigned row_base = blockIdx.y * (8U * Fragments);

    const unsigned n_lo = n_base + g;
    const unsigned n_hi = n_lo + 8U;
    const int* x_i32 = reinterpret_cast<const int*>(x_q8);

    unsigned xr[Fragments];
#pragma unroll
    for (unsigned u = 0U; u < Fragments; ++u) {
        const unsigned r = row_base + 8U * u + g;
        xr[u] = (r < rows) ? r : 0U;
    }

    struct GrpLoad {
        uint4 lo0, lo1, hi0, hi1;
        __half s0, o0, s1, o1;
    };

    auto issue_load = [&](unsigned tg) -> GrpLoad {
        const unsigned p = (parts == 1U) ? 0U : (tg >= panel_grp ? 1U : 0U);
        const unsigned pg = (parts == 1U) ? tg : (tg - p * panel_grp);
        const std::size_t p_row_off = std::size_t{p} * n;
        const std::size_t g_lo = (p_row_off + n_lo) * panel_grp + pg;
        const std::size_t g_hi = (p_row_off + n_hi) * panel_grp + pg;
        const uint4* w_lo_ptr = reinterpret_cast<const uint4*>(
            codes + (p_row_off + n_lo) * panel_u32 + pg * 32U);
        const uint4* w_hi_ptr = reinterpret_cast<const uint4*>(
            codes + (p_row_off + n_hi) * panel_u32 + pg * 32U);
        return GrpLoad{__ldg(w_lo_ptr + t), __ldg(w_lo_ptr + t + 4U),
                       __ldg(w_hi_ptr + t), __ldg(w_hi_ptr + t + 4U),
                       __ldg(scales + g_lo), __ldg(offsets + g_lo),
                       __ldg(scales + g_hi), __ldg(offsets + g_hi)};
    };

    float acc[Fragments][4]{};
    GrpLoad next{};
    if constexpr (Prefetch) {
        if (sk < total_grp) next = issue_load(sk);
    }

    const unsigned shift = (t & 1U) * 16U;
    for (unsigned tg = sk; tg < total_grp; tg += SplitK) {
        GrpLoad cur = Prefetch ? next : issue_load(tg);
        if constexpr (Prefetch) {
            if (tg + SplitK < total_grp) next = issue_load(tg + SplitK);
        }
        const float s0 = __half2float(cur.s0);
        const float o0 = __half2float(cur.o0);
        const float s1 = __half2float(cur.s1);
        const float o1 = __half2float(cur.o1);

        int32_t d_int[Fragments][4]{};
        const unsigned grp_k_i32 = tg * 64U;  // 256 bytes = 64 int32s
#pragma unroll
        for (unsigned half = 0U; half < 2U; ++half) {
            const unsigned l0 = half ? cur.lo1.x : cur.lo0.x;
            const unsigned l1 = half ? cur.lo1.y : cur.lo0.y;
            const unsigned l2 = half ? cur.lo1.z : cur.lo0.z;
            const unsigned l3 = half ? cur.lo1.w : cur.lo0.w;
            const unsigned h0 = half ? cur.hi1.x : cur.hi0.x;
            const unsigned h1 = half ? cur.hi1.y : cur.hi0.y;
            const unsigned h2 = half ? cur.hi1.z : cur.hi0.z;
            const unsigned h3 = half ? cur.hi1.w : cur.hi0.w;
#pragma unroll
            for (unsigned src = 0U; src < 4U; ++src) {
                // Keep shuffled operands uniform across the quad.
                unsigned lw0 = __shfl_sync(0xffffffffU, l0, src, 4);
                unsigned lw1 = __shfl_sync(0xffffffffU, l1, src, 4);
                unsigned lw2 = __shfl_sync(0xffffffffU, l2, src, 4);
                unsigned lw3 = __shfl_sync(0xffffffffU, l3, src, 4);
                unsigned hw0 = __shfl_sync(0xffffffffU, h0, src, 4);
                unsigned hw1 = __shfl_sync(0xffffffffU, h1, src, 4);
                unsigned hw2 = __shfl_sync(0xffffffffU, h2, src, 4);
                unsigned hw3 = __shfl_sync(0xffffffffU, h3, src, 4);
                unsigned lw_a = (t & 2U) ? lw1 : lw0;
                unsigned lw_b = (t & 2U) ? lw3 : lw2;
                unsigned hw_a = (t & 2U) ? hw1 : hw0;
                unsigned hw_b = (t & 2U) ? hw3 : hw2;
                unsigned a[4] = {
                    unpack4_nibbles_lo(lw_a >> shift),
                    unpack4_nibbles_lo(hw_a >> shift),
                    unpack4_nibbles_lo(lw_b >> shift),
                    unpack4_nibbles_lo(hw_b >> shift),
                };
                const unsigned x_off = grp_k_i32 + (half * 32U) + src * 8U + t;
#pragma unroll
                for (unsigned u = 0U; u < Fragments; ++u) {
                    const int* xp = x_i32 + std::size_t{xr[u]} * k_u32 + x_off;
                    ptx::mma_s8_accumulate(a, static_cast<unsigned>(xp[0]),
                                           static_cast<unsigned>(xp[4]), d_int[u]);
                }
            }
        }

#pragma unroll
        for (unsigned u = 0U; u < Fragments; ++u) {
            const unsigned r0 = row_base + 8U * u + 2U * t;
            const unsigned r1 = r0 + 1U;
            const float sx0 = (r0 < rows) ? static_cast<float>(x_grp_sums[std::size_t{r0} * total_grp + tg]) : 0.0f;
            const float sx1 = (r1 < rows) ? static_cast<float>(x_grp_sums[std::size_t{r1} * total_grp + tg]) : 0.0f;
            acc[u][0] = fmaf(fmaf(o0, sx0, static_cast<float>(d_int[u][0])), s0, acc[u][0]);
            acc[u][1] = fmaf(fmaf(o0, sx1, static_cast<float>(d_int[u][1])), s0, acc[u][1]);
            acc[u][2] = fmaf(fmaf(o1, sx0, static_cast<float>(d_int[u][2])), s1, acc[u][2]);
            acc[u][3] = fmaf(fmaf(o1, sx1, static_cast<float>(d_int[u][3])), s1, acc[u][3]);
        }
    }

    if constexpr (SplitK == 1U) {
#pragma unroll
        for (unsigned u = 0U; u < Fragments; ++u) {
            const unsigned r0 = row_base + 8U * u + 2U * t;
            const unsigned r1 = r0 + 1U;
            if (r0 < rows) {
                const float xs0 = x_scales[r0];
                output[std::size_t{r0} * n + n_lo] = weight::scalar_float::bf16_round(acc[u][0] * xs0);
                output[std::size_t{r0} * n + n_hi] = weight::scalar_float::bf16_round(acc[u][2] * xs0);
            }
            if (r1 < rows) {
                const float xs1 = x_scales[r1];
                output[std::size_t{r1} * n + n_lo] = weight::scalar_float::bf16_round(acc[u][1] * xs1);
                output[std::size_t{r1} * n + n_hi] = weight::scalar_float::bf16_round(acc[u][3] * xs1);
            }
        }
    } else {
        __shared__ float smem[Groups][SplitK][32][Fragments][4];
#pragma unroll
        for (unsigned u = 0U; u < Fragments; ++u) {
#pragma unroll
            for (unsigned i = 0U; i < 4U; ++i)
                smem[grp_id][sk][lane][u][i] = acc[u][i];
        }
        __syncthreads();
        if (sk == 0U) {
#pragma unroll
            for (unsigned u = 0U; u < Fragments; ++u) {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
                for (unsigned kw = 0U; kw < SplitK; ++kw) {
                    s0 += smem[grp_id][kw][lane][u][0];
                    s1 += smem[grp_id][kw][lane][u][1];
                    s2 += smem[grp_id][kw][lane][u][2];
                    s3 += smem[grp_id][kw][lane][u][3];
                }
                const unsigned r0 = row_base + 8U * u + 2U * t;
                const unsigned r1 = r0 + 1U;
                if (r0 < rows) {
                    const float xs0 = x_scales[r0];
                    output[std::size_t{r0} * n + n_lo] = weight::scalar_float::bf16_round(s0 * xs0);
                    output[std::size_t{r0} * n + n_hi] = weight::scalar_float::bf16_round(s2 * xs0);
                }
                if (r1 < rows) {
                    const float xs1 = x_scales[r1];
                    output[std::size_t{r1} * n + n_lo] = weight::scalar_float::bf16_round(s1 * xs1);
                    output[std::size_t{r1} * n + n_hi] = weight::scalar_float::bf16_round(s3 * xs1);
                }
            }
        }
    }
}

} // namespace a8_detail

inline void quantize_a8_rows(const float* src, std::int8_t* dst_q8, float* dst_scales,
                             int* dst_grp_sums, unsigned width, unsigned rows,
                             cudaStream_t stream) {
    a8_detail::quantize_a8_rows_kernel<<<rows, 256U, 0U, stream>>>(
        src, dst_q8, dst_scales, dst_grp_sums, width);
}

inline void norm_a8_rows(const float* x, float* y, const unsigned short* w_pre,
                         std::int8_t* dst_q8, float* dst_scales, int* dst_grp_sums,
                         unsigned width, float eps, unsigned rows, cudaStream_t stream) {
    a8_detail::norm_a8_rows_kernel<<<rows, 256U, 0U, stream>>>(
        x, y, w_pre, dst_q8, dst_scales, dst_grp_sums, width, eps);
}

inline void norm_residual_prenorm_a8_rows(float* y, float* x,
                                          const unsigned short* w_post,
                                          const unsigned short* w_pre,
                                          std::int8_t* dst_q8, float* dst_scales, int* dst_grp_sums,
                                          unsigned width, float eps_post, float eps_pre,
                                          unsigned rows, cudaStream_t stream,
                                          unsigned* clear_row_max = nullptr) {
    a8_detail::norm_residual_prenorm_a8_rows_kernel<<<rows, 256U, 0U, stream>>>(
        y, x, w_post, w_pre, dst_q8, dst_scales, dst_grp_sums, width, eps_post, eps_pre, clear_row_max);
}

inline void swiglu_a8_rows(float* gate, const float* up,
                           unsigned* row_max_bits,
                           std::int8_t* dst_q8, float* dst_scales, int* dst_grp_sums,
                           unsigned width, unsigned rows, cudaStream_t stream,
                           bool zero_max = false) {
    if (zero_max) cudaMemsetAsync(row_max_bits, 0, rows * sizeof(unsigned), stream);
    const unsigned bx = ((width >> 2U) + 255U) / 256U;
    const unsigned qx = ((width >> 8U) + 7U) / 8U;
    a8_detail::swiglu_rowmax_kernel<<<dim3(bx, rows), 256U, 0U, stream>>>(
        gate, up, row_max_bits, width);
    a8_detail::quantize_a8_from_max_kernel<<<dim3(qx, rows), 256U, 0U, stream>>>(
        gate, row_max_bits, dst_q8, dst_scales, dst_grp_sums, width);
}

// Dispatch software-pipelined W4A8 INT8 Tensor Core GEMM for R >= 1.
// Requires n % 64 == 0, k % (256 * parts) == 0, parts in {1, 2}, rows >= 1.
// SplitK depends only on (n, k) so every row r in [0, rows) is bit-identical across all rows.
inline void project_fractional_a8(const unsigned* codes, const __half* scales,
                                  const __half* offsets, const std::int8_t* x_q8,
                                  const float* x_scales, const int* x_grp_sums,
                                  float* output, unsigned n, unsigned k,
                                  unsigned rows, unsigned parts, cudaStream_t stream) {
    if (rows == 0U) return;
    const unsigned total_grp = k >> 8U;
    const unsigned grid_y = (rows <= 8U) ? 1U : ((rows + 15U) / 16U);
    if (n <= 512U && total_grp >= 8U) {
        if (rows <= 8U)
            a8_detail::int4_mma_s8_rows<8U, 1U, 8U, true><<<dim3(n / 16U, 1U), 256U, 0U, stream>>>(
                codes, scales, offsets, x_q8, x_scales, x_grp_sums, output, n, k, rows, parts);
        else if (rows <= 16U)
            a8_detail::int4_mma_s8_rows<8U, 2U, 8U, true><<<dim3(n / 16U, 1U), 256U, 0U, stream>>>(
                codes, scales, offsets, x_q8, x_scales, x_grp_sums, output, n, k, rows, parts);
        else if (rows <= 24U)
            a8_detail::int4_mma_s8_rows<8U, 3U, 8U, true><<<dim3(n / 16U, 1U), 256U, 0U, stream>>>(
                codes, scales, offsets, x_q8, x_scales, x_grp_sums, output, n, k, rows, parts);
        else
            a8_detail::int4_mma_s8_rows<8U, 2U, 8U, true><<<dim3(n / 16U, grid_y), 256U, 0U, stream>>>(
                codes, scales, offsets, x_q8, x_scales, x_grp_sums, output, n, k, rows, parts);
    } else if (n <= 8192U && total_grp >= 4U) {
        if (rows <= 8U)
            a8_detail::int4_mma_s8_rows<4U, 1U, 4U, true><<<dim3(n / 16U, 1U), 128U, 0U, stream>>>(
                codes, scales, offsets, x_q8, x_scales, x_grp_sums, output, n, k, rows, parts);
        else if (rows <= 16U)
            a8_detail::int4_mma_s8_rows<4U, 2U, 4U, true><<<dim3(n / 16U, 1U), 128U, 0U, stream>>>(
                codes, scales, offsets, x_q8, x_scales, x_grp_sums, output, n, k, rows, parts);
        else if (rows <= 24U)
            a8_detail::int4_mma_s8_rows<4U, 3U, 4U, true><<<dim3(n / 16U, 1U), 128U, 0U, stream>>>(
                codes, scales, offsets, x_q8, x_scales, x_grp_sums, output, n, k, rows, parts);
        else
            a8_detail::int4_mma_s8_rows<4U, 2U, 4U, true><<<dim3(n / 16U, grid_y), 128U, 0U, stream>>>(
                codes, scales, offsets, x_q8, x_scales, x_grp_sums, output, n, k, rows, parts);
    } else {
        if (rows <= 8U)
            a8_detail::int4_mma_s8_rows<4U, 1U, 1U, true><<<dim3(n / 64U, 1U), 128U, 0U, stream>>>(
                codes, scales, offsets, x_q8, x_scales, x_grp_sums, output, n, k, rows, parts);
        else if (rows <= 16U)
            a8_detail::int4_mma_s8_rows<4U, 2U, 1U, true><<<dim3(n / 64U, 1U), 128U, 0U, stream>>>(
                codes, scales, offsets, x_q8, x_scales, x_grp_sums, output, n, k, rows, parts);
        else if (rows <= 24U)
            a8_detail::int4_mma_s8_rows<4U, 3U, 1U, true><<<dim3(n / 64U, 1U), 128U, 0U, stream>>>(
                codes, scales, offsets, x_q8, x_scales, x_grp_sums, output, n, k, rows, parts);
        else
            a8_detail::int4_mma_s8_rows<4U, 2U, 1U, true><<<dim3(n / 64U, grid_y), 128U, 0U, stream>>>(
                codes, scales, offsets, x_q8, x_scales, x_grp_sums, output, n, k, rows, parts);
    }
}

} // namespace strix::cuda::core::nvfp4::sm120
