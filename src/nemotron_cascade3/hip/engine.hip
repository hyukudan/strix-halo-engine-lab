#include "engine_internal.hpp"

#include "strix/env_flags.hpp"
#include "core/row_layout.hpp"
#include "strix/serve/json.hpp"
#include "strix/weight/admission.hpp"
#include "strix/weight/nemotron_h_adapter.hpp"
#include "strix/weight/source.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::nemotron_cascade3 {

using hip_detail::ArgmaxPair;
using hip_detail::AttentionLayerDevice;
using hip_detail::ExpertBankWeight;
using hip_detail::GemvEpilogue;
using hip_detail::LayerDevice;
using hip_detail::MambaLayerDevice;
using hip_detail::MatrixWeight;
using hip_detail::MoeLayerDevice;
using hip_detail::MoeTileDesc;
using hip_detail::TpGeometry;

namespace {

// ============================================================================
// Shared HIP Wave32 kernels (embedding, fused RMSNorm, casts, 2-row/wave GEMVs,
// GPU load-time SoA quantizers, argmax, router top-K)
// ============================================================================

__global__ void embedding_lookup_batch_kernel(const std::uint16_t* __restrict__ table_bf16,
                                              const std::uint32_t* __restrict__ token_ids,
                                              std::uint32_t rows, std::uint32_t hidden,
                                              float* __restrict__ out) {
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.y);
    if (row >= rows) return;
    const std::uint32_t tok = token_ids[row];
    const std::uint16_t* src = table_bf16 + static_cast<std::size_t>(tok) * hidden;
    float* dst = out + static_cast<std::size_t>(row) * hidden;
    const std::uint32_t stride = static_cast<std::uint32_t>(gridDim.x * blockDim.x);
    for (std::uint32_t i = static_cast<std::uint32_t>(blockIdx.x * blockDim.x + threadIdx.x);
         i < hidden; i += stride) {
        dst[i] = hip_detail::c3_bf16_to_f32(src[i]);
    }
}

// Single-launch vectorized RMSNorm with BF16 gain, optionally emitting FP32 and optional FP16 or BF16 simultaneously.
template <bool EmitF32, bool Emit16, bool OutIsF16>
__global__ __launch_bounds__(256) void rmsnorm_bf16_gain_kernel(const float* __restrict__ x,
                                                                const std::uint16_t* __restrict__ gain_bf16,
                                                                float eps, std::uint32_t rows, std::uint32_t hidden,
                                                                float* __restrict__ out_f32,
                                                                std::uint16_t* __restrict__ out_16) {
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.x);
    if (row >= rows) return;
    const float* xr = x + static_cast<std::size_t>(row) * hidden;
    float* yr = EmitF32 ? (out_f32 + static_cast<std::size_t>(row) * hidden) : nullptr;
    std::uint16_t* y16 = Emit16 ? (out_16 + static_cast<std::size_t>(row) * hidden) : nullptr;

    float sum_sq = 0.0f;
    const bool vec4 = ((hidden & 3U) == 0U);
    if (vec4) {
        const float4* xv = reinterpret_cast<const float4*>(xr);
        const std::uint32_t n4 = hidden >> 2U;
        for (std::uint32_t i = static_cast<std::uint32_t>(threadIdx.x); i < n4;
             i += static_cast<std::uint32_t>(blockDim.x)) {
            const float4 v = xv[i];
            sum_sq = fmaf(v.x, v.x, sum_sq);
            sum_sq = fmaf(v.y, v.y, sum_sq);
            sum_sq = fmaf(v.z, v.z, sum_sq);
            sum_sq = fmaf(v.w, v.w, sum_sq);
        }
    } else {
        for (std::uint32_t i = static_cast<std::uint32_t>(threadIdx.x); i < hidden;
             i += static_cast<std::uint32_t>(blockDim.x)) {
            const float v = xr[i];
            sum_sq = fmaf(v, v, sum_sq);
        }
    }
    sum_sq = hip_detail::c3_wave32_sum(sum_sq);

    __shared__ float wave_sums[8];
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    if (lane == 0U) wave_sums[wave] = sum_sq;
    __syncthreads();

    __shared__ float inv_rms_shared;
    if (threadIdx.x == 0U) {
        float total = 0.0f;
#pragma unroll
        for (std::uint32_t w = 0U; w < 8U; ++w) total += wave_sums[w];
        inv_rms_shared = 1.0f / sqrtf(total / static_cast<float>(hidden) + eps);
    }
    __syncthreads();

    const float inv_rms = inv_rms_shared;
    if (vec4) {
        const float4* xv = reinterpret_cast<const float4*>(xr);
        const uint2* gv = reinterpret_cast<const uint2*>(gain_bf16);
        float4* yv = EmitF32 ? reinterpret_cast<float4*>(yr) : nullptr;
        uint2* y16v = Emit16 ? reinterpret_cast<uint2*>(y16) : nullptr;
        const std::uint32_t n4 = hidden >> 2U;
        for (std::uint32_t i = static_cast<std::uint32_t>(threadIdx.x); i < n4;
             i += static_cast<std::uint32_t>(blockDim.x)) {
            const float4 v = xv[i];
            const uint2 g = gv[i];
            const float o0 = v.x * inv_rms * hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(g.x & 0xFFFFU));
            const float o1 = v.y * inv_rms * hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(g.x >> 16U));
            const float o2 = v.z * inv_rms * hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(g.y & 0xFFFFU));
            const float o3 = v.w * inv_rms * hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(g.y >> 16U));
            if constexpr (EmitF32) {
                yv[i] = make_float4(o0, o1, o2, o3);
            }
            if constexpr (Emit16) {
                std::uint16_t h0, h1, h2, h3;
                if constexpr (OutIsF16) {
                    h0 = hip_detail::c3_f32_to_fp16(o0);
                    h1 = hip_detail::c3_f32_to_fp16(o1);
                    h2 = hip_detail::c3_f32_to_fp16(o2);
                    h3 = hip_detail::c3_f32_to_fp16(o3);
                } else {
                    h0 = hip_detail::c3_f32_to_bf16(o0);
                    h1 = hip_detail::c3_f32_to_bf16(o1);
                    h2 = hip_detail::c3_f32_to_bf16(o2);
                    h3 = hip_detail::c3_f32_to_bf16(o3);
                }
                y16v[i] = make_uint2(static_cast<std::uint32_t>(h0) | (static_cast<std::uint32_t>(h1) << 16U),
                                     static_cast<std::uint32_t>(h2) | (static_cast<std::uint32_t>(h3) << 16U));
            }
        }
    } else {
        for (std::uint32_t i = static_cast<std::uint32_t>(threadIdx.x); i < hidden;
             i += static_cast<std::uint32_t>(blockDim.x)) {
            const float v = xr[i] * inv_rms * hip_detail::c3_bf16_to_f32(gain_bf16[i]);
            if constexpr (EmitF32) {
                yr[i] = v;
            }
            if constexpr (Emit16) {
                y16[i] = OutIsF16 ? hip_detail::c3_f32_to_fp16(v) : hip_detail::c3_f32_to_bf16(v);
            }
        }
    }
}

template <bool OutIsF16>
__global__ __launch_bounds__(256) void f32_to_16_kernel(const float* __restrict__ src, std::uint16_t* __restrict__ dst,
                                                        std::size_t count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    if ((count & 3U) == 0U && ((reinterpret_cast<std::uintptr_t>(src) & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U)) {
        const std::size_t n4 = count >> 2U;
        const float4* sv = reinterpret_cast<const float4*>(src);
        uint2* dv = reinterpret_cast<uint2*>(dst);
        for (std::size_t i = idx; i < n4; i += stride) {
            const float4 v = sv[i];
            std::uint16_t h0, h1, h2, h3;
            if constexpr (OutIsF16) {
                h0 = hip_detail::c3_f32_to_fp16(v.x);
                h1 = hip_detail::c3_f32_to_fp16(v.y);
                h2 = hip_detail::c3_f32_to_fp16(v.z);
                h3 = hip_detail::c3_f32_to_fp16(v.w);
            } else {
                h0 = hip_detail::c3_f32_to_bf16(v.x);
                h1 = hip_detail::c3_f32_to_bf16(v.y);
                h2 = hip_detail::c3_f32_to_bf16(v.z);
                h3 = hip_detail::c3_f32_to_bf16(v.w);
            }
            dv[i] = make_uint2(static_cast<std::uint32_t>(h0) | (static_cast<std::uint32_t>(h1) << 16U),
                               static_cast<std::uint32_t>(h2) | (static_cast<std::uint32_t>(h3) << 16U));
        }
        return;
    }
    for (std::size_t i = idx; i < count; i += stride) {
        dst[i] = OutIsF16 ? hip_detail::c3_f32_to_fp16(src[i]) : hip_detail::c3_f32_to_bf16(src[i]);
    }
}

__global__ __launch_bounds__(256) void add_f32_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src,
                                                              std::size_t count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    if ((count & 3U) == 0U) {
        const std::size_t n4 = count >> 2U;
        float4* dv = reinterpret_cast<float4*>(dst);
        const float4* sv = reinterpret_cast<const float4*>(src);
        for (std::size_t i = idx; i < n4; i += stride) {
            float4 d = dv[i];
            const float4 s = sv[i];
            d.x += s.x;
            d.y += s.y;
            d.z += s.z;
            d.w += s.w;
            dv[i] = d;
        }
        return;
    }
    for (std::size_t i = idx; i < count; i += stride) {
        dst[i] += src[i];
    }
}

// ============================================================================
// GPU Load-Time SoA Quantizers (BF16 -> FP16 / SoA Q8_0 / SoA INT4)
// Cuts 30B load-time quantization from ~66s CPU to ~4s GPU!
// ============================================================================

__global__ __launch_bounds__(256) void quantize_bf16_to_fp16_kernel(const std::uint16_t* __restrict__ src_bf16,
                                                                    std::uint16_t* __restrict__ dst_fp16,
                                                                    std::size_t count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < count; i += stride) {
        dst_fp16[i] = hip_detail::c3_f32_to_fp16(hip_detail::c3_bf16_to_f32(src_bf16[i]));
    }
}

// 1 Wave32 (32 lanes) per 32-element group-32 block; 4 waves/block (128 threads).
__global__ __launch_bounds__(128) void quantize_bf16_to_q8_soa_kernel(const std::uint16_t* __restrict__ src_bf16,
                                                                      std::uint8_t* __restrict__ dst_qs,
                                                                      std::uint16_t* __restrict__ dst_scales,
                                                                      std::size_t dst_row_bytes,
                                                                      std::uint32_t rows, std::uint32_t in_dim) {
    const std::uint32_t num_blocks = in_dim >> 5U;
    const std::uint32_t total_blocks = rows * num_blocks;
    const std::uint32_t wave_global = static_cast<std::uint32_t>(blockIdx.x) * 4U + (static_cast<std::uint32_t>(threadIdx.x) >> 5U);
    if (wave_global >= total_blocks) return;

    const std::uint32_t row = wave_global / num_blocks;
    const std::uint32_t blk = wave_global % num_blocks;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::size_t elem_off = static_cast<std::size_t>(wave_global) * 32U + lane;
    const float v = hip_detail::c3_bf16_to_f32(src_bf16[elem_off]);
    const float amax = hip_detail::c3_wave32_max(fabsf(v));
    const float d = amax / 127.0f;
    const std::uint16_t d_f16 = hip_detail::c3_f32_to_fp16(d);
    const float d_eff = hip_detail::c3_fp16_to_f32(d_f16);
    const float inv_d = (d_eff != 0.0f) ? (1.0f / d_eff) : 0.0f;

    int q = static_cast<int>(rintf(v * inv_d));
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    dst_qs[static_cast<std::size_t>(row) * dst_row_bytes + static_cast<std::size_t>(blk) * 32U + lane] =
        static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
    if (lane == 0U) {
        dst_scales[wave_global] = d_f16;
    }
}

__global__ __launch_bounds__(128) void quantize_bf16_to_int4_soa_kernel(const std::uint16_t* __restrict__ src_bf16,
                                                                        std::uint8_t* __restrict__ dst_qs,
                                                                        std::uint16_t* __restrict__ dst_scales,
                                                                        std::size_t dst_row_bytes,
                                                                        std::uint32_t rows, std::uint32_t in_dim) {
    const std::uint32_t num_blocks = in_dim >> 5U;
    const std::uint32_t total_blocks = rows * num_blocks;
    const std::uint32_t wave_global = static_cast<std::uint32_t>(blockIdx.x) * 4U + (static_cast<std::uint32_t>(threadIdx.x) >> 5U);
    if (wave_global >= total_blocks) return;

    const std::uint32_t row = wave_global / num_blocks;
    const std::uint32_t blk = wave_global % num_blocks;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::size_t elem_off = static_cast<std::size_t>(wave_global) * 32U + lane;
    const float v = hip_detail::c3_bf16_to_f32(src_bf16[elem_off]);

    float best_a = fabsf(v);
    float best_v = v;
    std::uint32_t best_l = lane;
    auto merge = [&](float oa, float ov, std::uint32_t ol) {
        if (oa > best_a || (oa == best_a && ol < best_l)) {
            best_a = oa;
            best_v = ov;
            best_l = ol;
        }
    };
    merge(::strix::hip_wave32_dpp::xor32<16U>(best_a), ::strix::hip_wave32_dpp::xor32<16U>(best_v), ::strix::hip_wave32_dpp::xor32<16U>(best_l));
    merge(::strix::hip_wave32_dpp::xor32<8U>(best_a), ::strix::hip_wave32_dpp::xor32<8U>(best_v), ::strix::hip_wave32_dpp::xor32<8U>(best_l));
    merge(::strix::hip_wave32_dpp::xor32<4U>(best_a), ::strix::hip_wave32_dpp::xor32<4U>(best_v), ::strix::hip_wave32_dpp::xor32<4U>(best_l));
    merge(::strix::hip_wave32_dpp::xor32<2U>(best_a), ::strix::hip_wave32_dpp::xor32<2U>(best_v), ::strix::hip_wave32_dpp::xor32<2U>(best_l));
    merge(::strix::hip_wave32_dpp::xor32<1U>(best_a), ::strix::hip_wave32_dpp::xor32<1U>(best_v), ::strix::hip_wave32_dpp::xor32<1U>(best_l));

    const float d = best_v / -8.0f;
    const std::uint16_t d_f16 = hip_detail::c3_f32_to_fp16(d);
    const float d_eff = hip_detail::c3_fp16_to_f32(d_f16);
    const float inv_d = (d_eff != 0.0f) ? (1.0f / d_eff) : 0.0f;

    int q = static_cast<int>(floorf(v * inv_d + 8.5f));
    if (q < 0) q = 0;
    if (q > 15) q = 15;
    const int q_peer = ::strix::hip_wave32_dpp::xor32<1U>(q);
    if ((lane & 1U) == 0U) {
        dst_qs[static_cast<std::size_t>(row) * dst_row_bytes + static_cast<std::size_t>(blk) * 16U + (lane >> 1U)] =
            static_cast<std::uint8_t>((q & 0x0F) | ((q_peer & 0x0F) << 4));
    }
    if (lane == 0U) {
        dst_scales[wave_global] = d_f16;
    }
}

// ============================================================================
// High-Bandwidth 2-Row/Wave32 Decode GEMV Kernels (gfx1151: b128 + v_dot2_f32_f16)
// ============================================================================

template <GemvEpilogue Epilogue>
__device__ __forceinline__ void apply_gemv_epilogue(float* y, std::uint32_t row, float acc) noexcept {
    if constexpr (Epilogue == GemvEpilogue::add_inplace) {
        y[row] += acc;
    } else if constexpr (Epilogue == GemvEpilogue::relu2) {
        y[row] = hip_detail::c3_relu2(acc);
    } else {
        y[row] = acc;
    }
}

// 2 rows per Wave32 (8 rows/block, 128 threads): halves activation reads and boosts ILP on gfx1151.
template <GemvEpilogue Epilogue>
__global__ __launch_bounds__(128) void bf16_gemv_2row_vec8_kernel(const std::uint16_t* __restrict__ weight,
                                                                  const float* __restrict__ x,
                                                                  float* __restrict__ y,
                                                                  std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::uint32_t row0 = (static_cast<std::uint32_t>(blockIdx.x) * 4U + wave) * 2U;
    if (row0 >= out_dim) return;
    const bool has_r1 = (row0 + 1U < out_dim);

    const std::uint32_t chunks = in_dim >> 3U;
    const uint4* w0 = reinterpret_cast<const uint4*>(weight + static_cast<std::size_t>(row0) * in_dim);
    const uint4* w1 = has_r1 ? reinterpret_cast<const uint4*>(weight + static_cast<std::size_t>(row0 + 1U) * in_dim) : w0;
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (std::uint32_t c = lane; c < chunks; c += 32U) {
        const uint4 q0 = w0[c];
        const uint4 q1 = has_r1 ? w1[c] : uint4{0, 0, 0, 0};
        const float4 x0 = x_vec[c * 2U + 0U];
        const float4 x1 = x_vec[c * 2U + 1U];

        acc0 = fmaf(hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(q0.x & 0xFFFFU)), x0.x, acc0);
        acc0 = fmaf(hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(q0.x >> 16U)), x0.y, acc0);
        acc0 = fmaf(hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(q0.y & 0xFFFFU)), x0.z, acc0);
        acc0 = fmaf(hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(q0.y >> 16U)), x0.w, acc0);
        acc0 = fmaf(hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(q0.z & 0xFFFFU)), x1.x, acc0);
        acc0 = fmaf(hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(q0.z >> 16U)), x1.y, acc0);
        acc0 = fmaf(hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(q0.w & 0xFFFFU)), x1.z, acc0);
        acc0 = fmaf(hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(q0.w >> 16U)), x1.w, acc0);

        if (has_r1) {
            acc1 = fmaf(hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(q1.x & 0xFFFFU)), x0.x, acc1);
            acc1 = fmaf(hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(q1.x >> 16U)), x0.y, acc1);
            acc1 = fmaf(hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(q1.y & 0xFFFFU)), x0.z, acc1);
            acc1 = fmaf(hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(q1.y >> 16U)), x0.w, acc1);
            acc1 = fmaf(hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(q1.z & 0xFFFFU)), x1.x, acc1);
            acc1 = fmaf(hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(q1.z >> 16U)), x1.y, acc1);
            acc1 = fmaf(hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(q1.w & 0xFFFFU)), x1.z, acc1);
            acc1 = fmaf(hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(q1.w >> 16U)), x1.w, acc1);
        }
    }

    acc0 = hip_detail::c3_wave32_sum(acc0);
    if (has_r1) acc1 = hip_detail::c3_wave32_sum(acc1);
    if (lane == 0U) {
        apply_gemv_epilogue<Epilogue>(y, row0, acc0);
        if (has_r1) apply_gemv_epilogue<Epilogue>(y, row0 + 1U, acc1);
    }
}

template <GemvEpilogue Epilogue>
__global__ __launch_bounds__(128) void bf16_gemv_scalar_kernel(const std::uint16_t* __restrict__ weight,
                                                               const float* __restrict__ x,
                                                               float* __restrict__ y,
                                                               std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.x) * 4U + wave;
    if (row >= out_dim) return;

    const std::uint16_t* w_row = weight + static_cast<std::size_t>(row) * in_dim;
    float acc = 0.0f;
    for (std::uint32_t k = lane; k < in_dim; k += 32U) {
        acc = fmaf(hip_detail::c3_bf16_to_f32(w_row[k]), x[k], acc);
    }
    acc = hip_detail::c3_wave32_sum(acc);
    if (lane == 0U) apply_gemv_epilogue<Epilogue>(y, row, acc);
}

#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
// FP16 2-row/Wave32 GEMV using 16B uint4 loads + native v_dot2_f32_f16.
template <GemvEpilogue Epilogue>
__global__ __launch_bounds__(128) void fp16_gemv_2row_fdot2_kernel(const std::uint16_t* __restrict__ weight,
                                                                   const std::uint16_t* __restrict__ x_f16,
                                                                   float* __restrict__ y,
                                                                   std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::uint32_t row0 = (static_cast<std::uint32_t>(blockIdx.x) * 4U + wave) * 2U;
    if (row0 >= out_dim) return;
    const bool has_r1 = (row0 + 1U < out_dim);

    const std::uint32_t chunks = in_dim >> 3U;  // 8 FP16s = 16 bytes per uint4
    const uint4* w0 = reinterpret_cast<const uint4*>(weight + static_cast<std::size_t>(row0) * in_dim);
    const uint4* w1 = has_r1 ? reinterpret_cast<const uint4*>(weight + static_cast<std::size_t>(row0 + 1U) * in_dim) : w0;
    const uint4* xv = reinterpret_cast<const uint4*>(x_f16);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (std::uint32_t c = lane; c < chunks; c += 32U) {
        const uint4 q0 = w0[c];
        const uint4 q1 = has_r1 ? w1[c] : uint4{0, 0, 0, 0};
        const uint4 xq = xv[c];
        const auto xh0 = __builtin_bit_cast(hip_detail::Half2, xq.x);
        const auto xh1 = __builtin_bit_cast(hip_detail::Half2, xq.y);
        const auto xh2 = __builtin_bit_cast(hip_detail::Half2, xq.z);
        const auto xh3 = __builtin_bit_cast(hip_detail::Half2, xq.w);

        acc0 = hip_detail::c3_fdot2(__builtin_bit_cast(hip_detail::Half2, q0.x), xh0, acc0);
        acc0 = hip_detail::c3_fdot2(__builtin_bit_cast(hip_detail::Half2, q0.y), xh1, acc0);
        acc0 = hip_detail::c3_fdot2(__builtin_bit_cast(hip_detail::Half2, q0.z), xh2, acc0);
        acc0 = hip_detail::c3_fdot2(__builtin_bit_cast(hip_detail::Half2, q0.w), xh3, acc0);

        if (has_r1) {
            acc1 = hip_detail::c3_fdot2(__builtin_bit_cast(hip_detail::Half2, q1.x), xh0, acc1);
            acc1 = hip_detail::c3_fdot2(__builtin_bit_cast(hip_detail::Half2, q1.y), xh1, acc1);
            acc1 = hip_detail::c3_fdot2(__builtin_bit_cast(hip_detail::Half2, q1.z), xh2, acc1);
            acc1 = hip_detail::c3_fdot2(__builtin_bit_cast(hip_detail::Half2, q1.w), xh3, acc1);
        }
    }

    acc0 = hip_detail::c3_wave32_sum(acc0);
    if (has_r1) acc1 = hip_detail::c3_wave32_sum(acc1);
    if (lane == 0U) {
        apply_gemv_epilogue<Epilogue>(y, row0, acc0);
        if (has_r1) apply_gemv_epilogue<Epilogue>(y, row0 + 1U, acc1);
    }
}

// SoA Q8_0 2-row/Wave32 GEMV: 2 lanes per 32-element block, 16B coalesced uint4 loads (512B/wave!),
// v_perm_b32 int8->Half2 + native v_dot2_f32_f16!
template <GemvEpilogue Epilogue>
__global__ __launch_bounds__(128) void q8_0_gemv_soa_2row_fdot2_kernel(
    const std::uint8_t* __restrict__ qs, const std::uint16_t* __restrict__ scales,
    std::size_t row_bytes, std::size_t scale_row_elems,
    const std::uint16_t* __restrict__ x_f16, float* __restrict__ y,
    std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::uint32_t row0 = (static_cast<std::uint32_t>(blockIdx.x) * 4U + wave) * 2U;
    if (row0 >= out_dim) return;
    const bool has_r1 = (row0 + 1U < out_dim);

    const std::uint32_t num_blocks = in_dim >> 5U;
    const std::uint32_t half = lane & 1U;
    const uint4* w0 = reinterpret_cast<const uint4*>(qs + static_cast<std::size_t>(row0) * row_bytes);
    const uint4* w1 = has_r1 ? reinterpret_cast<const uint4*>(qs + static_cast<std::size_t>(row0 + 1U) * row_bytes) : w0;
    const std::uint16_t* s0 = scales + static_cast<std::size_t>(row0) * scale_row_elems;
    const std::uint16_t* s1 = has_r1 ? (scales + static_cast<std::size_t>(row0 + 1U) * scale_row_elems) : s0;
    const uint4* xv = reinterpret_cast<const uint4*>(x_f16);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (std::uint32_t blk = lane >> 1U; blk < num_blocks; blk += 16U) {
        const std::uint32_t c_idx = blk * 2U + half;  // 16 bytes of int8
        const uint4 q0 = w0[c_idx];
        const uint4 q1 = has_r1 ? w1[c_idx] : uint4{0, 0, 0, 0};
        const float d0 = hip_detail::c3_fp16_to_f32(s0[blk]);
        const float d1 = has_r1 ? hip_detail::c3_fp16_to_f32(s1[blk]) : 0.0f;

        // 16 FP16 activations = 2 x uint4
        const uint4 xa = xv[c_idx * 2U + 0U];
        const uint4 xb = xv[c_idx * 2U + 1U];
        const auto xh0 = __builtin_bit_cast(hip_detail::Half2, xa.x);
        const auto xh1 = __builtin_bit_cast(hip_detail::Half2, xa.y);
        const auto xh2 = __builtin_bit_cast(hip_detail::Half2, xa.z);
        const auto xh3 = __builtin_bit_cast(hip_detail::Half2, xa.w);
        const auto xh4 = __builtin_bit_cast(hip_detail::Half2, xb.x);
        const auto xh5 = __builtin_bit_cast(hip_detail::Half2, xb.y);
        const auto xh6 = __builtin_bit_cast(hip_detail::Half2, xb.z);
        const auto xh7 = __builtin_bit_cast(hip_detail::Half2, xb.w);

        {
            const std::uint32_t b0 = q0.x ^ 0x80808080U;
            const std::uint32_t b1 = q0.y ^ 0x80808080U;
            const std::uint32_t b2 = q0.z ^ 0x80808080U;
            const std::uint32_t b3 = q0.w ^ 0x80808080U;
            float dot = 0.0f;
            dot = hip_detail::c3_fdot2(hip_detail::c3_q8_pair_to_half2(b0, 0U), xh0, dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_q8_pair_to_half2(b0, 1U), xh1, dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_q8_pair_to_half2(b1, 0U), xh2, dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_q8_pair_to_half2(b1, 1U), xh3, dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_q8_pair_to_half2(b2, 0U), xh4, dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_q8_pair_to_half2(b2, 1U), xh5, dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_q8_pair_to_half2(b3, 0U), xh6, dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_q8_pair_to_half2(b3, 1U), xh7, dot);
            acc0 = fmaf(d0, dot, acc0);
        }
        if (has_r1) {
            const std::uint32_t b0 = q1.x ^ 0x80808080U;
            const std::uint32_t b1 = q1.y ^ 0x80808080U;
            const std::uint32_t b2 = q1.z ^ 0x80808080U;
            const std::uint32_t b3 = q1.w ^ 0x80808080U;
            float dot = 0.0f;
            dot = hip_detail::c3_fdot2(hip_detail::c3_q8_pair_to_half2(b0, 0U), xh0, dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_q8_pair_to_half2(b0, 1U), xh1, dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_q8_pair_to_half2(b1, 0U), xh2, dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_q8_pair_to_half2(b1, 1U), xh3, dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_q8_pair_to_half2(b2, 0U), xh4, dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_q8_pair_to_half2(b2, 1U), xh5, dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_q8_pair_to_half2(b3, 0U), xh6, dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_q8_pair_to_half2(b3, 1U), xh7, dot);
            acc1 = fmaf(d1, dot, acc1);
        }
    }

    acc0 = hip_detail::c3_wave32_sum(acc0);
    if (has_r1) acc1 = hip_detail::c3_wave32_sum(acc1);
    if (lane == 0U) {
        apply_gemv_epilogue<Epilogue>(y, row0, acc0);
        if (has_r1) apply_gemv_epilogue<Epilogue>(y, row0 + 1U, acc1);
    }
}

// SoA INT4 2-row/Wave32 GEMV: 1 lane per 32-element block (uint4 = 16B coalesced -> 512B/wave!),
// packed FP16 nibble unpack + native v_dot2_f32_f16!
template <GemvEpilogue Epilogue>
__global__ __launch_bounds__(128) void int4_gemv_soa_2row_fdot2_kernel(
    const std::uint8_t* __restrict__ qs, const std::uint16_t* __restrict__ scales,
    std::size_t row_bytes, std::size_t scale_row_elems,
    const std::uint16_t* __restrict__ x_f16, float* __restrict__ y,
    std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::uint32_t row0 = (static_cast<std::uint32_t>(blockIdx.x) * 4U + wave) * 2U;
    if (row0 >= out_dim) return;
    const bool has_r1 = (row0 + 1U < out_dim);

    const std::uint32_t num_blocks = in_dim >> 5U;
    const uint4* w0 = reinterpret_cast<const uint4*>(qs + static_cast<std::size_t>(row0) * row_bytes);
    const uint4* w1 = has_r1 ? reinterpret_cast<const uint4*>(qs + static_cast<std::size_t>(row0 + 1U) * row_bytes) : w0;
    const std::uint16_t* s0 = scales + static_cast<std::size_t>(row0) * scale_row_elems;
    const std::uint16_t* s1 = has_r1 ? (scales + static_cast<std::size_t>(row0 + 1U) * scale_row_elems) : s0;
    const uint4* xv = reinterpret_cast<const uint4*>(x_f16);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (std::uint32_t blk = lane; blk < num_blocks; blk += 32U) {
        const uint4 q0 = w0[blk];
        const uint4 q1 = has_r1 ? w1[blk] : uint4{0, 0, 0, 0};
        const float d0 = hip_detail::c3_fp16_to_f32(s0[blk]);
        const float d1 = has_r1 ? hip_detail::c3_fp16_to_f32(s1[blk]) : 0.0f;

        const uint4 x0 = xv[blk * 4U + 0U];
        const uint4 x1 = xv[blk * 4U + 1U];
        const uint4 x2 = xv[blk * 4U + 2U];
        const uint4 x3 = xv[blk * 4U + 3U];

        auto dot_u4 = [&](const uint4& q) -> float {
            float dot = 0.0f;
            dot = hip_detail::c3_fdot2(hip_detail::c3_int4_byte_to_half2(q.x, 0U), __builtin_bit_cast(hip_detail::Half2, x0.x), dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_int4_byte_to_half2(q.x, 1U), __builtin_bit_cast(hip_detail::Half2, x0.y), dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_int4_byte_to_half2(q.x, 2U), __builtin_bit_cast(hip_detail::Half2, x0.z), dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_int4_byte_to_half2(q.x, 3U), __builtin_bit_cast(hip_detail::Half2, x0.w), dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_int4_byte_to_half2(q.y, 0U), __builtin_bit_cast(hip_detail::Half2, x1.x), dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_int4_byte_to_half2(q.y, 1U), __builtin_bit_cast(hip_detail::Half2, x1.y), dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_int4_byte_to_half2(q.y, 2U), __builtin_bit_cast(hip_detail::Half2, x1.z), dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_int4_byte_to_half2(q.y, 3U), __builtin_bit_cast(hip_detail::Half2, x1.w), dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_int4_byte_to_half2(q.z, 0U), __builtin_bit_cast(hip_detail::Half2, x2.x), dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_int4_byte_to_half2(q.z, 1U), __builtin_bit_cast(hip_detail::Half2, x2.y), dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_int4_byte_to_half2(q.z, 2U), __builtin_bit_cast(hip_detail::Half2, x2.z), dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_int4_byte_to_half2(q.z, 3U), __builtin_bit_cast(hip_detail::Half2, x2.w), dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_int4_byte_to_half2(q.w, 0U), __builtin_bit_cast(hip_detail::Half2, x3.x), dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_int4_byte_to_half2(q.w, 1U), __builtin_bit_cast(hip_detail::Half2, x3.y), dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_int4_byte_to_half2(q.w, 2U), __builtin_bit_cast(hip_detail::Half2, x3.z), dot);
            dot = hip_detail::c3_fdot2(hip_detail::c3_int4_byte_to_half2(q.w, 3U), __builtin_bit_cast(hip_detail::Half2, x3.w), dot);
            return dot;
        };

        acc0 = fmaf(d0, dot_u4(q0), acc0);
        if (has_r1) acc1 = fmaf(d1, dot_u4(q1), acc1);
    }

    acc0 = hip_detail::c3_wave32_sum(acc0);
    if (has_r1) acc1 = hip_detail::c3_wave32_sum(acc1);
    if (lane == 0U) {
        apply_gemv_epilogue<Epilogue>(y, row0, acc0);
        if (has_r1) apply_gemv_epilogue<Epilogue>(y, row0 + 1U, acc1);
    }
}
#endif

// General fallback kernels (used when x_f16 is nullptr or non-aligned micro-shapes / mock HIP).
template <GemvEpilogue Epilogue>
__global__ __launch_bounds__(128) void fp16_gemv_scalar_kernel(const std::uint16_t* __restrict__ weight,
                                                               const float* __restrict__ x,
                                                               float* __restrict__ y,
                                                               std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.x) * 4U + wave;
    if (row >= out_dim) return;

    const std::uint16_t* w_row = weight + static_cast<std::size_t>(row) * in_dim;
    float acc = 0.0f;
    for (std::uint32_t k = lane; k < in_dim; k += 32U) {
        acc = fmaf(hip_detail::c3_fp16_to_f32(w_row[k]), x[k], acc);
    }
    acc = hip_detail::c3_wave32_sum(acc);
    if (lane == 0U) apply_gemv_epilogue<Epilogue>(y, row, acc);
}

template <GemvEpilogue Epilogue>
__global__ __launch_bounds__(128) void q8_0_gemv_soa_fallback_kernel(
    const std::uint8_t* __restrict__ qs, const std::uint16_t* __restrict__ scales,
    std::size_t row_bytes, std::size_t scale_row_elems,
    const float* __restrict__ x, float* __restrict__ y,
    std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.x) * 4U + wave;
    if (row >= out_dim) return;

    const std::uint8_t* w_row = qs + static_cast<std::size_t>(row) * row_bytes;
    const std::uint16_t* s_row = scales + static_cast<std::size_t>(row) * scale_row_elems;
    const std::uint32_t num_blocks = in_dim >> 5U;
    float acc = 0.0f;
    for (std::uint32_t blk = 0U; blk < num_blocks; ++blk) {
        const float d = hip_detail::c3_fp16_to_f32(s_row[blk]);
        const auto q = static_cast<std::int8_t>(w_row[blk * 32U + lane]);
        acc = fmaf(d * static_cast<float>(q), x[blk * 32U + lane], acc);
    }
    acc = hip_detail::c3_wave32_sum(acc);
    if (lane == 0U) apply_gemv_epilogue<Epilogue>(y, row, acc);
}

template <GemvEpilogue Epilogue>
__global__ __launch_bounds__(128) void int4_gemv_soa_fallback_kernel(
    const std::uint8_t* __restrict__ qs, const std::uint16_t* __restrict__ scales,
    std::size_t row_bytes, std::size_t scale_row_elems,
    const float* __restrict__ x, float* __restrict__ y,
    std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.x) * 4U + wave;
    if (row >= out_dim) return;

    const std::uint8_t* w_row = qs + static_cast<std::size_t>(row) * row_bytes;
    const std::uint16_t* s_row = scales + static_cast<std::size_t>(row) * scale_row_elems;
    const std::uint32_t num_blocks = in_dim >> 5U;
    float acc = 0.0f;
    for (std::uint32_t blk = 0U; blk < num_blocks; ++blk) {
        const float d = hip_detail::c3_fp16_to_f32(s_row[blk]);
        const std::uint8_t p = w_row[blk * 16U + (lane >> 1U)];
        const int q = ((lane & 1U) == 0U) ? static_cast<int>(p & 0x0FU) : static_cast<int>(p >> 4U);
        acc = fmaf(d * static_cast<float>(q - 8), x[blk * 32U + lane], acc);
    }
    acc = hip_detail::c3_wave32_sum(acc);
    if (lane == 0U) apply_gemv_epilogue<Epilogue>(y, row, acc);
}

// ============================================================================
// Argmax + TP2 ArgmaxPair Reduce + Router Top-K
// ============================================================================

__global__ __launch_bounds__(256) void argmax_stage1_kernel(const float* __restrict__ logits, std::uint32_t local_vocab,
                                                            std::uint32_t id_offset,
                                                            float* __restrict__ partial_vals,
                                                            std::uint32_t* __restrict__ partial_ids) {
    float best_v = hip_detail::c3_neg_inf();
    std::uint32_t best_i = 0xFFFFFFFFU;

    const std::uint32_t stride = static_cast<std::uint32_t>(gridDim.x * blockDim.x);
    for (std::uint32_t i = static_cast<std::uint32_t>(blockIdx.x * blockDim.x + threadIdx.x);
         i < local_vocab; i += stride) {
        const float v = logits[i];
        const std::uint32_t gid = id_offset + i;
        if (isfinite(v) && (v > best_v || (v == best_v && gid < best_i))) {
            best_v = v;
            best_i = gid;
        }
    }

    auto merge_xor = [&](float ov, std::uint32_t oi) {
        if (oi != 0xFFFFFFFFU && (best_i == 0xFFFFFFFFU || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    };
    merge_xor(::strix::hip_wave32_dpp::xor32<16U>(best_v), ::strix::hip_wave32_dpp::xor32<16U>(best_i));
    merge_xor(::strix::hip_wave32_dpp::xor32<8U>(best_v), ::strix::hip_wave32_dpp::xor32<8U>(best_i));
    merge_xor(::strix::hip_wave32_dpp::xor32<4U>(best_v), ::strix::hip_wave32_dpp::xor32<4U>(best_i));
    merge_xor(::strix::hip_wave32_dpp::xor32<2U>(best_v), ::strix::hip_wave32_dpp::xor32<2U>(best_i));
    merge_xor(::strix::hip_wave32_dpp::xor32<1U>(best_v), ::strix::hip_wave32_dpp::xor32<1U>(best_i));

    __shared__ float s_vals[8];
    __shared__ std::uint32_t s_ids[8];
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    if (lane == 0U) {
        s_vals[wave] = best_v;
        s_ids[wave] = best_i;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float bv = hip_detail::c3_neg_inf();
        std::uint32_t bi = 0xFFFFFFFFU;
        const std::uint32_t nwaves = static_cast<std::uint32_t>(blockDim.x) >> 5U;
        for (std::uint32_t w = 0U; w < nwaves; ++w) {
            const float ov = s_vals[w];
            const std::uint32_t oi = s_ids[w];
            if (oi != 0xFFFFFFFFU && (bi == 0xFFFFFFFFU || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        partial_vals[blockIdx.x] = bv;
        partial_ids[blockIdx.x] = bi;
    }
}

__global__ __launch_bounds__(32) void argmax_stage2_kernel(const float* __restrict__ partial_vals,
                                                           const std::uint32_t* __restrict__ partial_ids,
                                                           std::uint32_t n_blocks,
                                                           std::uint32_t* __restrict__ out_id,
                                                           ArgmaxPair* __restrict__ out_pair) {
    if (threadIdx.x != 0U) return;
    float bv = hip_detail::c3_neg_inf();
    std::uint32_t bi = 0xFFFFFFFFU;
    for (std::uint32_t b = 0U; b < n_blocks; ++b) {
        const float ov = partial_vals[b];
        const std::uint32_t oi = partial_ids[b];
        if (oi != 0xFFFFFFFFU && (bi == 0xFFFFFFFFU || ov > bv || (ov == bv && oi < bi))) {
            bv = ov;
            bi = oi;
        }
    }
    if (out_id != nullptr) out_id[0] = bi;
    if (out_pair != nullptr) {
        out_pair->val = bv;
        out_pair->id = bi;
    }
}

__global__ __launch_bounds__(32) void argmax_pair_reduce_kernel(const ArgmaxPair* __restrict__ local_p,
                                                                const ArgmaxPair* __restrict__ peer_p,
                                                                std::uint32_t* __restrict__ out_id) {
    if (threadIdx.x != 0U) return;
    const ArgmaxPair a = local_p[0];
    const ArgmaxPair b = peer_p[0];
    std::uint32_t win = a.id;
    if (b.id != 0xFFFFFFFFU && (a.id == 0xFFFFFFFFU || b.val > a.val || (b.val == a.val && b.id < a.id))) {
        win = b.id;
    }
    out_id[0] = win;
}

// Fast Wave32-parallel top-K router for n_group == 1 && n_experts <= 128 (Cascade-3: E=128, K=6).
// 1 Wave32 (32 threads) per token row: 4 experts/lane in registers, 6 DPP butterfly argmaxes (~5x faster!).
__global__ __launch_bounds__(32) void moe_router_topk_wave32_kernel(
    const float* __restrict__ router_logits, const float* __restrict__ router_bias,
    std::uint32_t rows, std::uint32_t n_experts, std::uint32_t top_k,
    bool norm_topk_prob, float routed_scaling_factor,
    std::uint32_t* __restrict__ out_ids, float* __restrict__ out_weights) {
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.x);
    if (row >= rows) return;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x);
    const float* l_row = router_logits + static_cast<std::size_t>(row) * n_experts;

    float scores[4];
    float choice[4];
#pragma unroll
    for (std::uint32_t i = 0U; i < 4U; ++i) {
        const std::uint32_t e = lane + i * 32U;
        if (e < n_experts) {
            const float sc = hip_detail::c3_sigmoid(l_row[e]);
            scores[i] = sc;
            choice[i] = sc + router_bias[e];
        } else {
            scores[i] = 0.0f;
            choice[i] = hip_detail::c3_neg_inf();
        }
    }

    std::uint32_t* ids_dst = out_ids + static_cast<std::size_t>(row) * top_k;
    float* w_dst = out_weights + static_cast<std::size_t>(row) * top_k;
    float sel_w[16];
    float sum_w = 0.0f;

    for (std::uint32_t k = 0U; k < top_k; ++k) {
        float bv = hip_detail::c3_neg_inf();
        float bs = 0.0f;
        std::uint32_t bi = 0xFFFFFFFFU;
#pragma unroll
        for (std::uint32_t i = 0U; i < 4U; ++i) {
            const std::uint32_t e = lane + i * 32U;
            if (choice[i] > bv || (choice[i] == bv && e < bi)) {
                bv = choice[i];
                bs = scores[i];
                bi = e;
            }
        }
        auto merge = [&](float ov, float os, std::uint32_t oi) {
            if (oi != 0xFFFFFFFFU && (bi == 0xFFFFFFFFU || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bs = os;
                bi = oi;
            }
        };
        merge(::strix::hip_wave32_dpp::xor32<16U>(bv), ::strix::hip_wave32_dpp::xor32<16U>(bs), ::strix::hip_wave32_dpp::xor32<16U>(bi));
        merge(::strix::hip_wave32_dpp::xor32<8U>(bv), ::strix::hip_wave32_dpp::xor32<8U>(bs), ::strix::hip_wave32_dpp::xor32<8U>(bi));
        merge(::strix::hip_wave32_dpp::xor32<4U>(bv), ::strix::hip_wave32_dpp::xor32<4U>(bs), ::strix::hip_wave32_dpp::xor32<4U>(bi));
        merge(::strix::hip_wave32_dpp::xor32<2U>(bv), ::strix::hip_wave32_dpp::xor32<2U>(bs), ::strix::hip_wave32_dpp::xor32<2U>(bi));
        merge(::strix::hip_wave32_dpp::xor32<1U>(bv), ::strix::hip_wave32_dpp::xor32<1U>(bs), ::strix::hip_wave32_dpp::xor32<1U>(bi));

#pragma unroll
        for (std::uint32_t i = 0U; i < 4U; ++i) {
            if (lane + i * 32U == bi) choice[i] = hip_detail::c3_neg_inf();
        }
        if (lane == 0U) {
            ids_dst[k] = bi;
            sel_w[k] = bs;
            sum_w += bs;
        }
    }
    if (lane == 0U) {
        const float scale = norm_topk_prob ? (routed_scaling_factor / (sum_w + 1e-20f)) : routed_scaling_factor;
        for (std::uint32_t k = 0U; k < top_k; ++k) {
            w_dst[k] = sel_w[k] * scale;
        }
    }
}

__global__ __launch_bounds__(128) void moe_router_topk_from_logits_kernel(
    const float* __restrict__ router_logits, const float* __restrict__ router_bias,
    std::uint32_t rows, std::uint32_t n_experts, std::uint32_t top_k,
    std::uint32_t n_group, std::uint32_t topk_group, bool norm_topk_prob,
    float routed_scaling_factor, std::uint32_t* __restrict__ out_ids,
    float* __restrict__ out_weights) {
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.x);
    if (row >= rows) return;

    __shared__ float s_scores[512];
    __shared__ float s_choice[512];

    const float* l_row = router_logits + static_cast<std::size_t>(row) * n_experts;
    for (std::uint32_t e = static_cast<std::uint32_t>(threadIdx.x); e < n_experts;
         e += static_cast<std::uint32_t>(blockDim.x)) {
        const float sc = hip_detail::c3_sigmoid(l_row[e]);
        s_scores[e] = sc;
        s_choice[e] = sc + router_bias[e];
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        if (topk_group < n_group && n_group > 1U) {
            const std::uint32_t epg = n_experts / n_group;
            float g_scores[64];
            bool keep_group[64];
            for (std::uint32_t g = 0U; g < n_group; ++g) {
                float t1 = hip_detail::c3_neg_inf();
                float t2 = hip_detail::c3_neg_inf();
                for (std::uint32_t j = 0U; j < epg; ++j) {
                    const float v = s_choice[g * epg + j];
                    if (v > t1) {
                        t2 = t1;
                        t1 = v;
                    } else if (v > t2) {
                        t2 = v;
                    }
                }
                g_scores[g] = (epg >= 2U) ? (t1 + t2) : t1;
                keep_group[g] = false;
            }
            for (std::uint32_t k = 0U; k < topk_group; ++k) {
                float best_v = hip_detail::c3_neg_inf();
                std::uint32_t best_g = 0U;
                for (std::uint32_t g = 0U; g < n_group; ++g) {
                    if (!keep_group[g] && g_scores[g] > best_v) {
                        best_v = g_scores[g];
                        best_g = g;
                    }
                }
                keep_group[best_g] = true;
            }
            for (std::uint32_t g = 0U; g < n_group; ++g) {
                if (!keep_group[g]) {
                    for (std::uint32_t j = 0U; j < epg; ++j) s_choice[g * epg + j] = 0.0f;
                }
            }
        }

        std::uint32_t* ids_dst = out_ids + static_cast<std::size_t>(row) * top_k;
        float* w_dst = out_weights + static_cast<std::size_t>(row) * top_k;
        float sum_w = 0.0f;
        for (std::uint32_t k = 0U; k < top_k; ++k) {
            float best_v = hip_detail::c3_neg_inf();
            std::uint32_t best_e = 0U;
            for (std::uint32_t e = 0U; e < n_experts; ++e) {
                const float v = s_choice[e];
                if (v > best_v) {
                    best_v = v;
                    best_e = e;
                }
            }
            ids_dst[k] = best_e;
            s_choice[best_e] = hip_detail::c3_neg_inf();
            const float uw = s_scores[best_e];
            w_dst[k] = uw;
            sum_w += uw;
        }
        const float scale = norm_topk_prob ? (routed_scaling_factor / (sum_w + 1e-20f)) : routed_scaling_factor;
        for (std::uint32_t k = 0U; k < top_k; ++k) {
            w_dst[k] *= scale;
        }
    }
}

// ============================================================================
// Host conversion, GPU-accelerated load-time SoA quantization, & TP2 slicing
// ============================================================================

struct DeviceScratchBuf {
    std::uint16_t* ptr = nullptr;
    std::size_t cap_elems = 0U;

    std::uint16_t* ensure(std::size_t elems) {
        if (elems > cap_elems) {
            if (ptr != nullptr) (void)hipFree(ptr);
            ptr = nullptr;
            cap_elems = 0U;
            hip_detail::check_hip(hipMalloc(reinterpret_cast<void**>(&ptr), elems * sizeof(std::uint16_t)),
                                  "hipMalloc(upload_scratch)", __LINE__);
            cap_elems = elems;
        }
        return ptr;
    }

    ~DeviceScratchBuf() noexcept {
        if (ptr != nullptr) (void)hipFree(ptr);
    }
};

void encode_f32_row_to_soa(const float* src, std::uint32_t in_dim, WeightFormat fmt,
                           std::uint8_t* dst_data, std::uint16_t* dst_scales) {
    switch (fmt) {
    case WeightFormat::bf16: {
        auto* out = reinterpret_cast<std::uint16_t*>(dst_data);
        for (std::uint32_t i = 0U; i < in_dim; ++i) out[i] = hip_detail::c3_f32_to_bf16(src[i]);
        return;
    }
    case WeightFormat::fp16: {
        auto* out = reinterpret_cast<std::uint16_t*>(dst_data);
        for (std::uint32_t i = 0U; i < in_dim; ++i) out[i] = hip_detail::c3_f32_to_fp16(src[i]);
        return;
    }
    case WeightFormat::q8_0: {
        const std::uint32_t nb = in_dim / hip_detail::kQuantBlockElems;
        for (std::uint32_t b = 0U; b < nb; ++b) {
            const float* sb = src + static_cast<std::size_t>(b) * 32U;
            float amax = 0.0f;
            for (std::uint32_t j = 0U; j < 32U; ++j) amax = std::max(amax, std::fabs(sb[j]));
            const float d = amax / 127.0f;
            const std::uint16_t d_f16 = hip_detail::c3_f32_to_fp16(d);
            const float d_eff = hip_detail::c3_fp16_to_f32(d_f16);
            const float inv_d = (d_eff != 0.0f) ? (1.0f / d_eff) : 0.0f;
            dst_scales[b] = d_f16;
            std::uint8_t* bd = dst_data + static_cast<std::size_t>(b) * 32U;
            for (std::uint32_t j = 0U; j < 32U; ++j) {
                const int q = std::clamp(static_cast<int>(std::lrintf(sb[j] * inv_d)), -127, 127);
                bd[j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
            }
        }
        return;
    }
    case WeightFormat::int4: {
        const std::uint32_t nb = in_dim / hip_detail::kQuantBlockElems;
        for (std::uint32_t b = 0U; b < nb; ++b) {
            const float* sb = src + static_cast<std::size_t>(b) * 32U;
            float amax = 0.0f;
            float vmax = 0.0f;
            for (std::uint32_t j = 0U; j < 32U; ++j) {
                const float av = std::fabs(sb[j]);
                if (av > amax) {
                    amax = av;
                    vmax = sb[j];
                }
            }
            const float d = vmax / -8.0f;
            const std::uint16_t d_f16 = hip_detail::c3_f32_to_fp16(d);
            const float d_eff = hip_detail::c3_fp16_to_f32(d_f16);
            const float inv_d = (d_eff != 0.0f) ? (1.0f / d_eff) : 0.0f;
            dst_scales[b] = d_f16;
            std::uint8_t* bd = dst_data + static_cast<std::size_t>(b) * 16U;
            for (std::uint32_t p = 0U; p < 16U; ++p) {
                const auto q0 =
                    static_cast<std::uint8_t>(std::clamp(static_cast<int>(std::floor(sb[2U * p] * inv_d + 8.5f)), 0, 15));
                const auto q1 =
                    static_cast<std::uint8_t>(std::clamp(static_cast<int>(std::floor(sb[2U * p + 1U] * inv_d + 8.5f)), 0, 15));
                bd[p] = static_cast<std::uint8_t>(q0 | static_cast<std::uint8_t>(q1 << 4U));
            }
        }
        return;
    }
    }
}

std::vector<float> decode_wire_to_f32(std::span<const std::byte> bytes, std::string_view wire_dtype,
                                      std::size_t expected_elems) {
    std::vector<float> out(expected_elems);
    if (wire_dtype == "F32") {
        if (bytes.size() != expected_elems * 4U)
            throw std::runtime_error("nemotron_cascade3 HIP: F32 byte size mismatch");
        std::memcpy(out.data(), bytes.data(), bytes.size());
    } else if (wire_dtype == "BF16") {
        if (bytes.size() != expected_elems * 2U)
            throw std::runtime_error("nemotron_cascade3 HIP: BF16 byte size mismatch");
        const auto* src = reinterpret_cast<const std::uint16_t*>(bytes.data());
        for (std::size_t i = 0U; i < expected_elems; ++i) out[i] = hip_detail::c3_bf16_to_f32(src[i]);
    } else if (wire_dtype == "F16") {
        if (bytes.size() != expected_elems * 2U)
            throw std::runtime_error("nemotron_cascade3 HIP: F16 byte size mismatch");
        const auto* src = reinterpret_cast<const std::uint16_t*>(bytes.data());
        for (std::size_t i = 0U; i < expected_elems; ++i) out[i] = hip_detail::c3_fp16_to_f32(src[i]);
    } else {
        throw std::runtime_error("nemotron_cascade3 HIP: unsupported safetensors dtype " + std::string(wire_dtype));
    }
    return out;
}

void decode_wire_slice_to_f32(std::span<const std::byte> bytes, std::string_view wire_dtype,
                              std::size_t elem_offset, std::size_t count, float* dst) {
    if (wire_dtype == "F32") {
        std::memcpy(dst, bytes.data() + elem_offset * 4U, count * 4U);
    } else if (wire_dtype == "BF16") {
        const auto* src = reinterpret_cast<const std::uint16_t*>(bytes.data()) + elem_offset;
        for (std::size_t i = 0U; i < count; ++i) dst[i] = hip_detail::c3_bf16_to_f32(src[i]);
    } else if (wire_dtype == "F16") {
        const auto* src = reinterpret_cast<const std::uint16_t*>(bytes.data()) + elem_offset;
        for (std::size_t i = 0U; i < count; ++i) dst[i] = hip_detail::c3_fp16_to_f32(src[i]);
    } else {
        throw std::runtime_error("nemotron_cascade3 HIP: unsupported safetensors dtype " + std::string(wire_dtype));
    }
}

std::size_t wire_elem_bytes(std::string_view wire_dtype) {
    if (wire_dtype == "F32") return 4U;
    if (wire_dtype == "BF16" || wire_dtype == "F16") return 2U;
    throw std::runtime_error("nemotron_cascade3 HIP: unsupported safetensors dtype " + std::string(wire_dtype));
}

void upload_bf16_vec_from_wire(std::uint16_t* dst_dev, std::span<const std::byte> bytes, std::string_view wire_dtype,
                               std::size_t expected_elems, hipStream_t stream) {
    if (wire_dtype == "BF16") {
        if (bytes.size() != expected_elems * 2U)
            throw std::runtime_error("nemotron_cascade3 HIP: BF16 vector byte size mismatch");
        C3_HIP_CK(hipMemcpyAsync(dst_dev, bytes.data(), bytes.size(), hipMemcpyHostToDevice, stream));
        C3_HIP_CK(hipStreamSynchronize(stream));
        return;
    }
    const auto f32 = decode_wire_to_f32(bytes, wire_dtype, expected_elems);
    std::vector<std::uint16_t> bf(expected_elems);
    for (std::size_t i = 0U; i < expected_elems; ++i) bf[i] = hip_detail::c3_f32_to_bf16(f32[i]);
    C3_HIP_CK(hipMemcpyAsync(dst_dev, bf.data(), bf.size() * 2U, hipMemcpyHostToDevice, stream));
    C3_HIP_CK(hipStreamSynchronize(stream));
}

void upload_bf16_vec_from_f32(std::uint16_t* dst_dev, std::span<const float> src, hipStream_t stream) {
    std::vector<std::uint16_t> bf(src.size());
    for (std::size_t i = 0U; i < src.size(); ++i) bf[i] = hip_detail::c3_f32_to_bf16(src[i]);
    C3_HIP_CK(hipMemcpyAsync(dst_dev, bf.data(), bf.size() * 2U, hipMemcpyHostToDevice, stream));
    C3_HIP_CK(hipStreamSynchronize(stream));
}

void upload_f32(float* dst_dev, std::span<const float> src, hipStream_t stream) {
    C3_HIP_CK(hipMemcpyAsync(dst_dev, src.data(), src.size() * sizeof(float), hipMemcpyHostToDevice, stream));
    C3_HIP_CK(hipStreamSynchronize(stream));
}

// Uploads a 2D slice of a wire matrix into MatrixWeight, using GPU-side SoA quantization when wire_dtype == "BF16".
void upload_matrix_slice_from_wire(const MatrixWeight& dst, std::uint32_t dst_row_offset,
                                   std::span<const std::byte> wire_bytes, std::string_view wire_dtype,
                                   std::uint32_t full_rows, std::uint32_t full_cols,
                                   std::uint32_t row_begin, std::uint32_t row_count,
                                   std::uint32_t col_begin, std::uint32_t col_count,
                                   DeviceScratchBuf& gpu_scratch, std::vector<std::uint16_t>& host_bf16_stage,
                                   hipStream_t stream) {
    const std::size_t eb = wire_elem_bytes(wire_dtype);
    if (wire_bytes.size() != static_cast<std::size_t>(full_rows) * full_cols * eb) {
        throw std::runtime_error("nemotron_cascade3 HIP: matrix wire byte size mismatch");
    }
    if (col_count != dst.in_dim || dst_row_offset + row_count > dst.out_dim) {
        throw std::runtime_error("nemotron_cascade3 HIP: matrix slice bounds mismatch");
    }

    std::uint8_t* dst_ptr = dst.data + static_cast<std::size_t>(dst_row_offset) * dst.row_bytes;
    std::uint16_t* dst_sc = dst.scales ? (dst.scales + static_cast<std::size_t>(dst_row_offset) * dst.scale_row_elems) : nullptr;

    // Fast path for BF16 checkpoints: direct copy or GPU-side quantization!
    if (wire_dtype == "BF16") {
        const std::size_t elems = static_cast<std::size_t>(row_count) * col_count;
        if (dst.format == WeightFormat::bf16) {
            if (col_begin == 0U && col_count == full_cols) {
                const std::size_t src_off = static_cast<std::size_t>(row_begin) * full_cols * 2U;
                C3_HIP_CK(hipMemcpyAsync(dst_ptr, wire_bytes.data() + src_off, elems * 2U, hipMemcpyHostToDevice, stream));
                C3_HIP_CK(hipStreamSynchronize(stream));
                return;
            }
            host_bf16_stage.resize(elems);
            for (std::uint32_t r = 0U; r < row_count; ++r) {
                const std::size_t src_off = (static_cast<std::size_t>(row_begin + r) * full_cols + col_begin) * 2U;
                std::memcpy(host_bf16_stage.data() + static_cast<std::size_t>(r) * col_count,
                            wire_bytes.data() + src_off, static_cast<std::size_t>(col_count) * 2U);
            }
            C3_HIP_CK(hipMemcpyAsync(dst_ptr, host_bf16_stage.data(), elems * 2U, hipMemcpyHostToDevice, stream));
            C3_HIP_CK(hipStreamSynchronize(stream));
            return;
        }

        // Upload contiguous BF16 slice into GPU scratch, then quantize on GPU!
        std::uint16_t* d_src = gpu_scratch.ensure(elems);
        if (col_begin == 0U && col_count == full_cols) {
            const std::size_t src_off = static_cast<std::size_t>(row_begin) * full_cols * 2U;
            C3_HIP_CK(hipMemcpyAsync(d_src, wire_bytes.data() + src_off, elems * 2U, hipMemcpyHostToDevice, stream));
        } else {
            host_bf16_stage.resize(elems);
            for (std::uint32_t r = 0U; r < row_count; ++r) {
                const std::size_t src_off = (static_cast<std::size_t>(row_begin + r) * full_cols + col_begin) * 2U;
                std::memcpy(host_bf16_stage.data() + static_cast<std::size_t>(r) * col_count,
                            wire_bytes.data() + src_off, static_cast<std::size_t>(col_count) * 2U);
            }
            C3_HIP_CK(hipMemcpyAsync(d_src, host_bf16_stage.data(), elems * 2U, hipMemcpyHostToDevice, stream));
        }

        if (dst.format == WeightFormat::fp16) {
            const std::uint32_t blocks =
                static_cast<std::uint32_t>(std::min<std::size_t>((elems + 255U) / 256U, 65535U));
            hipLaunchKernelGGL(quantize_bf16_to_fp16_kernel, dim3(blocks), dim3(256U), 0, stream,
                               d_src, reinterpret_cast<std::uint16_t*>(dst_ptr), elems);
        } else if (dst.format == WeightFormat::q8_0) {
            const std::uint32_t total_blocks = row_count * (col_count >> 5U);
            const std::uint32_t blocks = (total_blocks + 3U) / 4U;
            hipLaunchKernelGGL(quantize_bf16_to_q8_soa_kernel, dim3(blocks), dim3(128U), 0, stream,
                               d_src, dst_ptr, dst_sc, dst.row_bytes, row_count, col_count);
        } else {
            const std::uint32_t total_blocks = row_count * (col_count >> 5U);
            const std::uint32_t blocks = (total_blocks + 3U) / 4U;
            hipLaunchKernelGGL(quantize_bf16_to_int4_soa_kernel, dim3(blocks), dim3(128U), 0, stream,
                               d_src, dst_ptr, dst_sc, dst.row_bytes, row_count, col_count);
        }
        C3_HIP_CK(hipGetLastError());
        C3_HIP_CK(hipStreamSynchronize(stream));
        return;
    }

    // Host fallback for F32 / F16 checkpoints
    std::vector<std::uint8_t> packed(static_cast<std::size_t>(row_count) * dst.row_bytes);
    std::vector<std::uint16_t> sc_buf(static_cast<std::size_t>(row_count) * dst.scale_row_elems);
    std::vector<float> row_f32(col_count);
    for (std::uint32_t r = 0U; r < row_count; ++r) {
        const std::size_t elem_off = static_cast<std::size_t>(row_begin + r) * full_cols + col_begin;
        decode_wire_slice_to_f32(wire_bytes, wire_dtype, elem_off, col_count, row_f32.data());
        encode_f32_row_to_soa(row_f32.data(), col_count, dst.format,
                              packed.data() + static_cast<std::size_t>(r) * dst.row_bytes,
                              sc_buf.empty() ? nullptr : (sc_buf.data() + static_cast<std::size_t>(r) * dst.scale_row_elems));
    }
    C3_HIP_CK(hipMemcpyAsync(dst_ptr, packed.data(), packed.size(), hipMemcpyHostToDevice, stream));
    if (dst_sc != nullptr && !sc_buf.empty()) {
        C3_HIP_CK(hipMemcpyAsync(dst_sc, sc_buf.data(), sc_buf.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice, stream));
    }
    C3_HIP_CK(hipStreamSynchronize(stream));
}

void upload_matrix_slice_from_f32(const MatrixWeight& dst, std::uint32_t dst_row_offset,
                                  std::span<const float> src_f32,
                                  std::uint32_t full_rows, std::uint32_t full_cols,
                                  std::uint32_t row_begin, std::uint32_t row_count,
                                  std::uint32_t col_begin, std::uint32_t col_count,
                                  hipStream_t stream) {
    if (src_f32.size() != static_cast<std::size_t>(full_rows) * full_cols) {
        throw std::runtime_error("nemotron_cascade3 HIP: host FP32 matrix size mismatch");
    }
    if (col_count != dst.in_dim || dst_row_offset + row_count > dst.out_dim) {
        throw std::runtime_error("nemotron_cascade3 HIP: host FP32 slice bounds mismatch");
    }
    std::vector<std::uint8_t> packed(static_cast<std::size_t>(row_count) * dst.row_bytes);
    std::vector<std::uint16_t> sc_buf(static_cast<std::size_t>(row_count) * dst.scale_row_elems);
    for (std::uint32_t r = 0U; r < row_count; ++r) {
        const float* row_ptr = src_f32.data() + static_cast<std::size_t>(row_begin + r) * full_cols + col_begin;
        encode_f32_row_to_soa(row_ptr, col_count, dst.format,
                              packed.data() + static_cast<std::size_t>(r) * dst.row_bytes,
                              sc_buf.empty() ? nullptr : (sc_buf.data() + static_cast<std::size_t>(r) * dst.scale_row_elems));
    }
    std::uint8_t* dst_ptr = dst.data + static_cast<std::size_t>(dst_row_offset) * dst.row_bytes;
    C3_HIP_CK(hipMemcpyAsync(dst_ptr, packed.data(), packed.size(), hipMemcpyHostToDevice, stream));
    if (dst.scales != nullptr && !sc_buf.empty()) {
        std::uint16_t* dst_sc = dst.scales + static_cast<std::size_t>(dst_row_offset) * dst.scale_row_elems;
        C3_HIP_CK(hipMemcpyAsync(dst_sc, sc_buf.data(), sc_buf.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice, stream));
    }
    C3_HIP_CK(hipStreamSynchronize(stream));
}

void upload_mamba_in_proj_from_wire(const MatrixWeight& dst, std::span<const std::byte> wire_bytes,
                                    std::string_view wire_dtype, const TpGeometry& tp, std::uint32_t hidden,
                                    DeviceScratchBuf& gpu_scratch, std::vector<std::uint16_t>& host_bf16_stage,
                                    hipStream_t stream) {
    const auto& full = tp.mamba_full;
    const auto& loc = tp.mamba_local;
    const auto& sl = tp.mamba_slice;
    const std::uint32_t full_w = full.in_proj_width();

    if (tp.world_size == 1U) {
        upload_matrix_slice_from_wire(dst, 0U, wire_bytes, wire_dtype, full_w, hidden, 0U, full_w, 0U, hidden,
                                      gpu_scratch, host_bf16_stage, stream);
        return;
    }

    const std::uint32_t fd = full.d_inner();
    const std::uint32_t fg = full.gn();
    const std::uint32_t ld = loc.d_inner();
    const std::uint32_t lg = loc.gn();
    const std::uint32_t lh = loc.local_heads;

    std::uint32_t dst_r = 0U;
    upload_matrix_slice_from_wire(dst, dst_r, wire_bytes, wire_dtype, full_w, hidden, sl.d_inner_begin, ld, 0U, hidden, gpu_scratch, host_bf16_stage, stream);
    dst_r += ld;
    upload_matrix_slice_from_wire(dst, dst_r, wire_bytes, wire_dtype, full_w, hidden, fd + sl.d_inner_begin, ld, 0U, hidden, gpu_scratch, host_bf16_stage, stream);
    dst_r += ld;
    upload_matrix_slice_from_wire(dst, dst_r, wire_bytes, wire_dtype, full_w, hidden, 2U * fd + sl.gn_begin, lg, 0U, hidden, gpu_scratch, host_bf16_stage, stream);
    dst_r += lg;
    upload_matrix_slice_from_wire(dst, dst_r, wire_bytes, wire_dtype, full_w, hidden, 2U * fd + fg + sl.gn_begin, lg, 0U, hidden, gpu_scratch, host_bf16_stage, stream);
    dst_r += lg;
    upload_matrix_slice_from_wire(dst, dst_r, wire_bytes, wire_dtype, full_w, hidden, 2U * fd + 2U * fg + sl.head_begin, lh, 0U, hidden, gpu_scratch, host_bf16_stage, stream);
}

void upload_mamba_in_proj_from_f32(const MatrixWeight& dst, std::span<const float> src_f32,
                                   const TpGeometry& tp, std::uint32_t hidden, hipStream_t stream) {
    const auto& full = tp.mamba_full;
    const auto& loc = tp.mamba_local;
    const auto& sl = tp.mamba_slice;
    const std::uint32_t full_w = full.in_proj_width();

    if (tp.world_size == 1U) {
        upload_matrix_slice_from_f32(dst, 0U, src_f32, full_w, hidden, 0U, full_w, 0U, hidden, stream);
        return;
    }

    const std::uint32_t fd = full.d_inner();
    const std::uint32_t fg = full.gn();
    const std::uint32_t ld = loc.d_inner();
    const std::uint32_t lg = loc.gn();
    const std::uint32_t lh = loc.local_heads;

    std::uint32_t dst_r = 0U;
    upload_matrix_slice_from_f32(dst, dst_r, src_f32, full_w, hidden, sl.d_inner_begin, ld, 0U, hidden, stream);
    dst_r += ld;
    upload_matrix_slice_from_f32(dst, dst_r, src_f32, full_w, hidden, fd + sl.d_inner_begin, ld, 0U, hidden, stream);
    dst_r += ld;
    upload_matrix_slice_from_f32(dst, dst_r, src_f32, full_w, hidden, 2U * fd + sl.gn_begin, lg, 0U, hidden, stream);
    dst_r += lg;
    upload_matrix_slice_from_f32(dst, dst_r, src_f32, full_w, hidden, 2U * fd + fg + sl.gn_begin, lg, 0U, hidden, stream);
    dst_r += lg;
    upload_matrix_slice_from_f32(dst, dst_r, src_f32, full_w, hidden, 2U * fd + 2U * fg + sl.head_begin, lh, 0U, hidden, stream);
}

std::vector<float> slice_mamba_conv_f32(std::span<const float> full_src, const TpGeometry& tp,
                                        std::uint32_t row_width) {
    const auto& full = tp.mamba_full;
    const auto& loc = tp.mamba_local;
    const auto& sl = tp.mamba_slice;
    if (tp.world_size == 1U) {
        return std::vector<float>(full_src.begin(), full_src.end());
    }
    const std::size_t rw = row_width;
    const std::size_t fd = full.d_inner();
    const std::size_t fg = full.gn();
    const std::size_t ld = loc.d_inner();
    const std::size_t lg = loc.gn();

    std::vector<float> out(static_cast<std::size_t>(loc.conv_channels()) * rw);
    std::size_t dst_ch = 0U;
    std::memcpy(out.data() + dst_ch * rw, full_src.data() + static_cast<std::size_t>(sl.d_inner_begin) * rw,
                ld * rw * sizeof(float));
    dst_ch += ld;
    std::memcpy(out.data() + dst_ch * rw, full_src.data() + (fd + sl.gn_begin) * rw, lg * rw * sizeof(float));
    dst_ch += lg;
    std::memcpy(out.data() + dst_ch * rw, full_src.data() + (fd + fg + sl.gn_begin) * rw, lg * rw * sizeof(float));
    return out;
}

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("nemotron_cascade3 HIP: cannot open " + path.string());
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::uint32_t json_u32_or(const serve::Json& obj, const char* key, std::uint32_t fallback) {
    const auto* v = obj.find(key);
    if (!v || v->is_null()) return fallback;
    return static_cast<std::uint32_t>(v->as_int());
}

float json_f32_or(const serve::Json& obj, const char* key, float fallback) {
    const auto* v = obj.find(key);
    if (!v || v->is_null()) return fallback;
    return static_cast<float>(v->as_double());
}

bool json_bool_or(const serve::Json& obj, const char* key, bool fallback) {
    const auto* v = obj.find(key);
    if (!v || v->is_null()) return fallback;
    return v->as_bool();
}

void allocate_engine_storage(HipEngine::Impl& impl) {
    const Config& c = impl.config;
    validate_config(c);
    impl.tp = hip_detail::make_tp_geometry(c, impl.options);
    const auto pat = c.pattern();

    C3_HIP_CK(hipSetDevice(impl.options.device_index));
    hipDeviceProp_t prop{};
    C3_HIP_CK(hipGetDeviceProperties(&prop, impl.options.device_index));
    impl.stats.device_name = prop.name;
    impl.stats.gcn_arch_name = prop.gcnArchName;
    impl.stats.compute_units = prop.multiProcessorCount;
    impl.stats.weight_format = impl.options.weight_format;
    impl.stats.world_size = impl.tp.world_size;
    impl.stats.rank = impl.tp.rank;

    C3_HIP_CK(hipStreamCreateWithFlags(&impl.stream, hipStreamNonBlocking));
    if (impl.tp.world_size == 2U) {
        C3_HIP_CK(hipStreamCreateWithFlags(&impl.stream_comm, hipStreamNonBlocking));
        for (int i = 0; i < 2; ++i) {
            C3_HIP_CK(hipEventCreateWithFlags(&impl.ev_comp_done[i], hipEventDisableTiming));
            C3_HIP_CK(hipEventCreateWithFlags(&impl.ev_ar_done[i], hipEventDisableTiming));
        }
    }

    const std::uint32_t H = c.hidden;
    const std::uint32_t V = c.vocab;
    const std::uint32_t local_V = impl.tp.local_vocab;
    const WeightFormat req_fmt = impl.options.weight_format;

    std::uint64_t weight_bytes = 0ULL;
    auto alloc_w_u16 = [&](std::size_t elems) -> std::uint16_t* {
        weight_bytes += elems * sizeof(std::uint16_t);
        return impl.alloc_device_typed<std::uint16_t>(elems);
    };
    auto alloc_w_f32 = [&](std::size_t elems) -> float* {
        weight_bytes += elems * sizeof(float);
        return impl.alloc_device_typed<float>(elems);
    };
    auto alloc_w_matrix = [&](std::uint32_t out_dim, std::uint32_t in_dim, WeightFormat fmt_req) -> MatrixWeight {
        const WeightFormat eff = hip_detail::effective_weight_format(fmt_req, in_dim);
        const std::size_t rb = hip_detail::matrix_data_row_bytes(eff, in_dim);
        const std::size_t se = hip_detail::matrix_scale_row_elems(eff, in_dim);
        const std::size_t data_bytes = static_cast<std::size_t>(out_dim) * rb;
        const std::size_t scale_elems = static_cast<std::size_t>(out_dim) * se;
        const std::size_t scale_bytes = scale_elems * sizeof(std::uint16_t);
        weight_bytes += data_bytes + scale_bytes;
        return MatrixWeight{
            static_cast<std::uint8_t*>(impl.alloc_device(data_bytes)),
            scale_elems ? impl.alloc_device_typed<std::uint16_t>(scale_elems) : nullptr,
            out_dim,
            in_dim,
            eff,
            rb,
            se,
            data_bytes + scale_bytes,
        };
    };
    auto alloc_w_expert_bank = [&](std::uint32_t num_experts, std::uint32_t out_dim, std::uint32_t in_dim,
                                   WeightFormat fmt_req) -> ExpertBankWeight {
        const WeightFormat eff = hip_detail::effective_weight_format(fmt_req, in_dim);
        const std::size_t rb = hip_detail::matrix_data_row_bytes(eff, in_dim);
        const std::size_t se = hip_detail::matrix_scale_row_elems(eff, in_dim);
        const std::size_t eb = static_cast<std::size_t>(out_dim) * rb;
        const std::size_t ese = static_cast<std::size_t>(out_dim) * se;
        const std::size_t data_bytes = static_cast<std::size_t>(num_experts) * eb;
        const std::size_t scale_elems = static_cast<std::size_t>(num_experts) * ese;
        const std::size_t scale_bytes = scale_elems * sizeof(std::uint16_t);
        weight_bytes += data_bytes + scale_bytes;
        return ExpertBankWeight{
            static_cast<std::uint8_t*>(impl.alloc_device(data_bytes)),
            scale_elems ? impl.alloc_device_typed<std::uint16_t>(scale_elems) : nullptr,
            num_experts,
            out_dim,
            in_dim,
            eff,
            rb,
            se,
            eb,
            ese,
            data_bytes + scale_bytes,
        };
    };

    // Global weights (embeddings in BF16; lm_head BF16 unless quantize_lm_head requested; vocab-sharded when TP2 enabled)
    impl.embeddings = alloc_w_u16(static_cast<std::size_t>(V) * H);
    impl.norm_f = alloc_w_u16(H);
    const WeightFormat lm_head_fmt = impl.options.quantize_lm_head ? req_fmt : WeightFormat::bf16;
    if (c.tie_word_embeddings && hip_detail::effective_weight_format(lm_head_fmt, H) == WeightFormat::bf16) {
        const std::size_t row_off = static_cast<std::size_t>(impl.tp.vocab_begin) * H;
        impl.lm_head = MatrixWeight{
            reinterpret_cast<std::uint8_t*>(impl.embeddings + row_off),
            nullptr,
            local_V,
            H,
            WeightFormat::bf16,
            static_cast<std::size_t>(H) * 2U,
            0U,
            static_cast<std::size_t>(local_V) * H * 2U,
        };
        impl.lm_head_owned = false;
    } else {
        impl.lm_head = alloc_w_matrix(local_V, H, lm_head_fmt);
        impl.lm_head_owned = true;
    }

    // Check whether opt-in --moe-iu4-turbo can be activated for this engine configuration.
    if (impl.options.moe_iu4_turbo && pat.moe_count() > 0U) {
        if (req_fmt != WeightFormat::int4) {
            if (!impl.options.quiet && impl.tp.rank == 0U) {
                std::fprintf(stderr,
                             "[cascade3] WARN: --moe-iu4-turbo requires --weight-format int4 (got %s); falling back to W4A16\n",
                             weight_format_name(req_fmt));
            }
        } else if (impl.tp.world_size > 1U && impl.tp.moe_strategy == MoeTpStrategy::tp_split) {
            if (!impl.options.quiet && impl.tp.rank == 0U) {
                std::fprintf(stderr,
                             "[cascade3] WARN: --moe-iu4-turbo requires --moe-tp ep_experts in TP2 "
                             "(tp_split local_moe_inter=%u does not match 1856->1920); falling back to W4A16\n",
                             impl.tp.local_moe_inter);
            }
        } else if ((H % 128U) != 0U || (impl.tp.local_moe_inter % 16U) != 0U) {
            if (!impl.options.quiet && impl.tp.rank == 0U) {
                std::fprintf(stderr,
                             "[cascade3] WARN: --moe-iu4-turbo unsupported shape (hidden=%u, local_moe_inter=%u); falling back to W4A16\n",
                             H, impl.tp.local_moe_inter);
            }
        } else {
            impl.moe_iu4_turbo_active = true;
        }
    }

    // Check whether opt-in --iu4-dense-turbo can be activated for this engine configuration.
    if (impl.options.iu4_dense_turbo) {
        if (req_fmt != WeightFormat::int4) {
            if (!impl.options.quiet && impl.tp.rank == 0U) {
                std::fprintf(stderr,
                             "[cascade3] WARN: --iu4-dense-turbo requires --weight-format int4 (got %s); falling back to W4A16\n",
                             weight_format_name(req_fmt));
            }
        } else {
            impl.iu4_dense_turbo_active = true;
        }
    }

    auto alloc_turbo_dense = [&](MatrixWeight& mw) {
        if (!impl.iu4_dense_turbo_active) return;
        if (mw.format != WeightFormat::int4 || (mw.in_dim % 128U) != 0U || (mw.out_dim % 16U) != 0U) return;
        const std::size_t code_bytes = static_cast<std::size_t>(mw.out_dim) * mw.in_dim / 2U;
        const std::size_t step_elems = static_cast<std::size_t>(mw.out_dim) * (mw.in_dim / 128U);
        mw.turbo.in_dim = mw.in_dim;
        mw.turbo.out_dim = mw.out_dim;
        mw.turbo.codes = impl.alloc_device_typed<std::uint8_t>(code_bytes);
        mw.turbo.steps = impl.alloc_device_typed<float>(step_elems);
        weight_bytes += code_bytes + step_elems * sizeof(float);
    };

    const bool router_wmma_wanted =
        (impl.moe_iu4_turbo_active || impl.iu4_dense_turbo_active) &&
        pat.moe_count() > 0U && (H % 128U) == 0U && (c.n_routed_experts % 16U) == 0U;

    // Per-layer weights (rank-local TP shard)
    impl.layers.resize(c.layers);
    std::uint32_t m_idx = 0U, a_idx = 0U, e_idx = 0U;
    for (std::uint32_t l = 0U; l < c.layers; ++l) {
        LayerDevice& ld = impl.layers[l];
        ld.kind = pat.kinds[l];
        ld.norm_weight = alloc_w_u16(H);
        switch (ld.kind) {
        case LayerKind::mamba2: {
            ld.kind_index = m_idx++;
            const auto& loc = impl.tp.mamba_local;
            ld.mamba.in_proj = alloc_w_matrix(loc.in_proj_width(), H, req_fmt);
            ld.mamba.out_proj = alloc_w_matrix(H, loc.d_inner(), req_fmt);
            alloc_turbo_dense(ld.mamba.in_proj);
            alloc_turbo_dense(ld.mamba.out_proj);
            ld.mamba.conv_weight = alloc_w_f32(static_cast<std::size_t>(loc.conv_channels()) * loc.conv_kernel);
            if (c.conv_bias) ld.mamba.conv_bias = alloc_w_f32(loc.conv_channels());
            ld.mamba.dt_bias = alloc_w_f32(loc.local_heads);
            ld.mamba.a_log = alloc_w_f32(loc.local_heads);
            ld.mamba.ssm_d = alloc_w_f32(loc.local_heads);
            ld.mamba.norm_weight = alloc_w_f32(loc.d_inner());
            break;
        }
        case LayerKind::attention: {
            ld.kind_index = a_idx++;
            ld.attn.qkv_proj = alloc_w_matrix(impl.tp.local_qkv_w, H, req_fmt);
            ld.attn.o_proj = alloc_w_matrix(H, impl.tp.local_q_w, req_fmt);
            alloc_turbo_dense(ld.attn.qkv_proj);
            alloc_turbo_dense(ld.attn.o_proj);
            break;
        }
        case LayerKind::moe: {
            ld.kind_index = e_idx++;
            ld.moe.router_weight = alloc_w_f32(static_cast<std::size_t>(c.n_routed_experts) * H);
            if (router_wmma_wanted) {
                ld.moe.router_weight_f16 = alloc_w_u16(static_cast<std::size_t>(c.n_routed_experts) * H);
            }
            ld.moe.router_bias = alloc_w_f32(c.n_routed_experts);
            if (c.n_shared_experts > 0U) {
                ld.moe.shared_up = alloc_w_matrix(impl.tp.local_shared_inter, H, req_fmt);
                ld.moe.shared_down = alloc_w_matrix(H, impl.tp.local_shared_inter, req_fmt);
                alloc_turbo_dense(ld.moe.shared_up);
                alloc_turbo_dense(ld.moe.shared_down);
            }
            ld.moe.experts_up =
                alloc_w_expert_bank(impl.tp.local_n_experts, impl.tp.local_moe_inter, H, req_fmt);
            ld.moe.experts_down =
                alloc_w_expert_bank(impl.tp.local_n_experts, H, impl.tp.local_moe_inter, req_fmt);
            if (impl.moe_iu4_turbo_active) {
                const std::uint32_t inter_pad = ((impl.tp.local_moe_inter + 127U) / 128U) * 128U;
                const std::uint32_t ne = impl.tp.local_n_experts;
                const std::size_t up_code_stride = static_cast<std::size_t>(impl.tp.local_moe_inter) * H / 2U;
                const std::size_t up_step_stride = static_cast<std::size_t>(impl.tp.local_moe_inter) * (H / 128U);
                const std::size_t dn_code_stride = static_cast<std::size_t>(H) * inter_pad / 2U;
                const std::size_t dn_step_stride = static_cast<std::size_t>(H) * (inter_pad / 128U);
                auto& tb = ld.moe.turbo_experts;
                tb.num_experts = ne;
                tb.hidden = H;
                tb.inter = impl.tp.local_moe_inter;
                tb.inter_padded = inter_pad;
                tb.up_code_stride = up_code_stride;
                tb.up_step_stride = up_step_stride;
                tb.down_code_stride = dn_code_stride;
                tb.down_step_stride = dn_step_stride;
                tb.up_codes = impl.alloc_device_typed<std::uint8_t>(static_cast<std::size_t>(ne) * up_code_stride);
                tb.up_steps = impl.alloc_device_typed<float>(static_cast<std::size_t>(ne) * up_step_stride);
                tb.down_codes = impl.alloc_device_typed<std::uint8_t>(static_cast<std::size_t>(ne) * dn_code_stride);
                tb.down_steps = impl.alloc_device_typed<float>(static_cast<std::size_t>(ne) * dn_step_stride);
                C3_HIP_CK(hipMemsetAsync(tb.up_codes, 0, static_cast<std::size_t>(ne) * up_code_stride, impl.stream));
                C3_HIP_CK(hipMemsetAsync(tb.down_codes, 0, static_cast<std::size_t>(ne) * dn_code_stride, impl.stream));
                weight_bytes += static_cast<std::uint64_t>(ne) *
                                (up_code_stride + up_step_stride * sizeof(float) +
                                 dn_code_stride + dn_step_stride * sizeof(float));
            }
            break;
        }
        }
    }
    impl.stats.weight_bytes = weight_bytes;

    // Persistent recurrent & KV states (rank-local TP shard -> zero KV replication!)
    std::uint64_t state_bytes = 0ULL;
    if (pat.mamba_count() > 0U) {
        const std::size_t ssm_elems = static_cast<std::size_t>(impl.tp.mamba_local.ssm_state_elements());
        const std::size_t conv_elems = static_cast<std::size_t>(impl.tp.mamba_local.conv_state_elements());
        impl.mamba_ssm_states.resize(pat.mamba_count());
        impl.mamba_conv_states.resize(pat.mamba_count());
        for (std::uint32_t m = 0U; m < pat.mamba_count(); ++m) {
            impl.mamba_ssm_states[m] = impl.alloc_device_typed<float>(ssm_elems);
            impl.mamba_conv_states[m] = impl.alloc_device_typed<float>(conv_elems);
            state_bytes += (ssm_elems + conv_elems) * sizeof(float);
        }
    }

    if (pat.attention_count() > 0U) {
        const std::size_t kv_plane_elems =
            static_cast<std::size_t>(impl.tp.kv_cache_positions) * impl.tp.local_kv_heads * c.head_dim;
        impl.attn_k_caches.resize(pat.attention_count());
        impl.attn_v_caches.resize(pat.attention_count());
        for (std::uint32_t a = 0U; a < pat.attention_count(); ++a) {
            impl.attn_k_caches[a] = impl.alloc_device_typed<std::uint16_t>(kv_plane_elems);
            impl.attn_v_caches[a] = impl.alloc_device_typed<std::uint16_t>(kv_plane_elems);
            state_bytes += 2ULL * kv_plane_elems * sizeof(std::uint16_t);
        }
    }
    impl.stats.state_bytes = state_bytes;

    // Reusable activation & scratch workspace
    const std::uint32_t chunk = std::max(1U, impl.options.max_prefill_chunk);
    const std::size_t chunk_sz = chunk;
    const std::size_t K = c.num_experts_per_tok;
    std::uint64_t ws_bytes = 0ULL;
    auto alloc_ws_raw = [&](std::size_t bytes) -> void* {
        ws_bytes += bytes;
        return impl.alloc_device(bytes);
    };
    auto alloc_ws_f32 = [&](std::size_t elems) -> float* {
        return static_cast<float*>(alloc_ws_raw(elems * sizeof(float)));
    };
    auto alloc_ws_u16 = [&](std::size_t elems) -> std::uint16_t* {
        return static_cast<std::uint16_t*>(alloc_ws_raw(elems * sizeof(std::uint16_t)));
    };
    auto alloc_ws_u32 = [&](std::size_t elems) -> std::uint32_t* {
        return static_cast<std::uint32_t*>(alloc_ws_raw(elems * sizeof(std::uint32_t)));
    };

    impl.d_h = alloc_ws_f32(chunk_sz * H);
    if (impl.tp.world_size > 1U) {
        impl.d_tp_partial = alloc_ws_f32(chunk_sz * H + 256U);
    }
    impl.d_normed_f32 = alloc_ws_f32(chunk_sz * H);
    impl.d_normed_16 = alloc_ws_u16(chunk_sz * H);
    impl.d_normed_f16_lm = impl.d_normed_16;

    const std::size_t max_act_w = std::max<std::size_t>({
        static_cast<std::size_t>(H),
        pat.mamba_count() > 0U ? static_cast<std::size_t>(impl.tp.mamba_local.d_inner()) : 0U,
        pat.attention_count() > 0U ? static_cast<std::size_t>(impl.tp.local_q_w) : 0U,
    });
    // Defeat 4096 B / 8192 B MALL/L2 set aliasing on d_act_16 for out_proj & o_proj (e.g. +256 B pad).
    const std::uint64_t act_tight_bytes =
        ((static_cast<std::uint64_t>(max_act_w) * sizeof(std::uint16_t)) + 63ULL) & ~63ULL;
    const std::uint64_t act_phys_bytes =
        ::strix::core::physical_row_stride(act_tight_bytes, chunk_sz, 64ULL);
    impl.act_16_row_stride = static_cast<std::uint32_t>(act_phys_bytes / sizeof(std::uint16_t));
    impl.d_act_16 = alloc_ws_u16(chunk_sz * impl.act_16_row_stride);

    if (pat.mamba_count() > 0U) {
        const auto& loc = impl.tp.mamba_local;
        impl.d_mamba_in_proj = alloc_ws_f32(chunk_sz * loc.in_proj_width());
        impl.d_mamba_y_scratch = alloc_ws_f32(loc.d_inner());
        impl.d_mamba_out_f32 = alloc_ws_f32(chunk_sz * loc.d_inner());
        const auto chunk_layout = hip_detail::m2::make_chunk_workspace_layout(loc, chunk, true);
        impl.mamba_chunk_ws_bytes = static_cast<std::size_t>(chunk_layout.total_bytes());
        impl.d_mamba_chunk_ws = static_cast<float*>(alloc_ws_raw(impl.mamba_chunk_ws_bytes));
        const std::size_t num_chunks = (chunk_sz + loc.chunk_size - 1U) / loc.chunk_size;
        const std::size_t cb_elems = num_chunks * loc.local_groups * loc.chunk_size * loc.chunk_size;
        impl.mamba_cb_ws_bytes = cb_elems * sizeof(float);
        impl.d_mamba_cb_ws = alloc_ws_f32(cb_elems);
        impl.d_mamba_xbc_ws = alloc_ws_f32(chunk_sz * loc.conv_channels());
    }

    if (pat.attention_count() > 0U) {
        impl.d_attn_qkv_f32 = alloc_ws_f32(chunk_sz * impl.tp.local_qkv_w);
        impl.d_attn_out_f32 = alloc_ws_f32(chunk_sz * impl.tp.local_q_w);
        const std::size_t max_ws_floats = static_cast<std::size_t>(8U) * 1024U * 1024U;
        const std::size_t need_floats = std::min<std::size_t>(
            max_ws_floats, static_cast<std::size_t>(8U) * chunk_sz * impl.tp.local_q_heads * (c.head_dim + 2U));
        impl.attn_flash_ws_floats = need_floats;
        // Prefill and decode are serialized. Keep the prefill workspace limit unchanged.
        const std::size_t score_floats = (impl.options.split_gqa_scores && c.head_dim == 128U)
            ? static_cast<std::size_t>(impl.options.max_positions) * impl.tp.local_q_heads : 0U;
        impl.d_attn_flash_ws = alloc_ws_f32(std::max(need_floats, score_floats));
        impl.d_attn_flash_fail = alloc_ws_u32(1U);
    }

    const char* legacy_env = strix::envcfg::lookup_unrecorded("STRIX_C3_MOE_LEGACY_COMBINE");
    // Default to deterministic legacy combine (measured +2.6%..+8.9% faster than weighted_atomic_add on gfx1151).
    impl.moe_legacy_combine = (legacy_env == nullptr || legacy_env[0] != '0');

    if (pat.moe_count() > 0U) {
        impl.d_router_logits = alloc_ws_f32(chunk_sz * c.n_routed_experts);
        impl.d_topk_ids = alloc_ws_u32(chunk_sz * K);
        impl.d_topk_weights = alloc_ws_f32(chunk_sz * K);
        if (c.n_shared_experts > 0U) {
            impl.d_shared_act_f32 = alloc_ws_f32(impl.tp.local_shared_inter);
            impl.d_shared_act_16 = alloc_ws_u16(chunk_sz * impl.tp.local_shared_inter);
        }
        impl.d_routed_decode_act = alloc_ws_f32(K * impl.tp.local_moe_inter);
        impl.d_routed_decode_act_16 = alloc_ws_u16(K * impl.tp.local_moe_inter);
        impl.d_sorted_tok_idx = alloc_ws_u32(chunk_sz * K);
        impl.d_sorted_weights = alloc_ws_f32(chunk_sz * K);
        impl.d_tok_to_sorted = alloc_ws_u32(chunk_sz * K);
        const std::size_t max_tiles = chunk_sz * K + impl.tp.local_n_experts;
        impl.d_moe_tiles = static_cast<MoeTileDesc*>(alloc_ws_raw(max_tiles * sizeof(MoeTileDesc)));
        impl.d_moe_tiles_tail64 = static_cast<MoeTileDesc*>(alloc_ws_raw(impl.tp.local_n_experts * sizeof(MoeTileDesc)));
        impl.d_moe_tiles_tail32 = static_cast<MoeTileDesc*>(alloc_ws_raw(impl.tp.local_n_experts * sizeof(MoeTileDesc)));
        impl.d_moe_num_tiles = alloc_ws_u32(3U);
        impl.d_moe_act_16 = alloc_ws_u16(chunk_sz * K * impl.tp.local_moe_inter);
        if (impl.moe_legacy_combine || impl.moe_iu4_turbo_active) {
            impl.d_moe_down_f32 = alloc_ws_f32(chunk_sz * K * H);
        }
        if (impl.moe_iu4_turbo_active) {
            const std::uint32_t inter_pad = ((impl.tp.local_moe_inter + 127U) / 128U) * 128U;
            auto align256 = [](std::size_t n) { return (n + 255U) & ~std::size_t{255U}; };
            auto pad16 = [](std::size_t r) { return (r + 15U) & ~std::size_t{15U}; };
            const std::size_t max_slots = chunk_sz * K;
            std::size_t tb = 0U;
            tb += align256(pad16(chunk_sz) * H / 2U);
            tb += align256(pad16(chunk_sz) * (H / 128U) * sizeof(std::uint32_t));
            tb += align256(pad16(chunk_sz) * sizeof(float));
            tb += align256(max_slots * inter_pad * sizeof(float));
            tb += align256(pad16(max_slots) * inter_pad / 2U);
            tb += align256(pad16(max_slots) * (inter_pad / 128U) * sizeof(std::uint32_t));
            tb += align256(pad16(max_slots) * sizeof(float));
            impl.moe_turbo_ws_bytes = tb;
            impl.d_moe_turbo_ws = static_cast<std::uint8_t*>(alloc_ws_raw(tb));
            C3_HIP_CK(hipMemsetAsync(impl.d_moe_turbo_ws, 0, tb, impl.stream));
        }
        if (router_wmma_wanted) {
            impl.d_router_wmma_flags = alloc_ws_u32(chunk_sz);
            impl.d_router_wmma_overflow = alloc_ws_u32(1U);
            C3_HIP_CK(hipMemsetAsync(impl.d_router_wmma_flags, 0, chunk_sz * sizeof(unsigned), impl.stream));
            C3_HIP_CK(hipMemsetAsync(impl.d_router_wmma_overflow, 0, sizeof(unsigned), impl.stream));
        }
    }

    if (impl.iu4_dense_turbo_active) {
        const std::size_t max_dense_in = std::max<std::size_t>({
            static_cast<std::size_t>(H),
            pat.mamba_count() > 0U ? static_cast<std::size_t>(impl.tp.mamba_local.d_inner()) : 0U,
            pat.attention_count() > 0U ? static_cast<std::size_t>(impl.tp.local_q_w) : 0U,
            (pat.moe_count() > 0U && c.n_shared_experts > 0U) ? static_cast<std::size_t>(impl.tp.local_shared_inter) : 0U,
        });
        const std::size_t max_in_pad = (max_dense_in + 127U) & ~std::size_t{127U};
        const std::size_t chunk_pad16 = (chunk_sz + 15U) & ~std::size_t{15U};
        impl.d_dense_a4_codes = static_cast<std::uint8_t*>(alloc_ws_raw(chunk_pad16 * max_in_pad / 2U));
        impl.d_dense_a4_u = alloc_ws_u32(chunk_pad16 * (max_in_pad / 128U));
        impl.d_dense_a4_base = alloc_ws_f32(chunk_pad16);
        if (pat.moe_count() > 0U && c.n_shared_experts > 0U) {
            impl.d_shared_up_f32 = alloc_ws_f32(chunk_sz * impl.tp.local_shared_inter);
        }
    }

    impl.d_logits = alloc_ws_f32(local_V);
    if (impl.tp.lm_head_sharded) {
        impl.d_logits_peer = alloc_ws_f32(local_V);
        impl.d_argmax_pair = static_cast<ArgmaxPair*>(alloc_ws_raw(sizeof(ArgmaxPair)));
        impl.d_argmax_pair_peer = static_cast<ArgmaxPair*>(alloc_ws_raw(sizeof(ArgmaxPair)));
    }
    impl.d_argmax_vals = alloc_ws_f32(256U);
    impl.d_argmax_ids = alloc_ws_u32(256U);
    impl.d_out_token = alloc_ws_u32(1U);
    impl.d_token_ids = alloc_ws_u32(chunk_sz);
    impl.d_decode_pos = alloc_ws_u32(1U);
    impl.stats.workspace_bytes = ws_bytes;

    // Pinned host buffers
    C3_HIP_CK(hipHostMalloc(reinterpret_cast<void**>(&impl.h_pinned_out_token), sizeof(std::uint32_t), 0U));
    if (pat.moe_count() > 0U) {
        const std::size_t tk_bytes = chunk_sz * K * sizeof(std::uint32_t);
        const std::size_t tile_bytes = (chunk_sz * K + impl.tp.local_n_experts) * sizeof(MoeTileDesc);
        C3_HIP_CK(hipHostMalloc(reinterpret_cast<void**>(&impl.h_pinned_topk_ids), tk_bytes, 0U));
        C3_HIP_CK(hipHostMalloc(reinterpret_cast<void**>(&impl.h_pinned_sorted_tok_idx), tk_bytes, 0U));
        C3_HIP_CK(hipHostMalloc(reinterpret_cast<void**>(&impl.h_pinned_tok_to_sorted), tk_bytes, 0U));
        C3_HIP_CK(hipHostMalloc(reinterpret_cast<void**>(&impl.h_pinned_sorted_weights), chunk_sz * K * sizeof(float), 0U));
        C3_HIP_CK(hipHostMalloc(reinterpret_cast<void**>(&impl.h_pinned_moe_tiles), tile_bytes, 0U));
        const std::size_t tail_bytes = impl.tp.local_n_experts * sizeof(MoeTileDesc);
        C3_HIP_CK(hipHostMalloc(reinterpret_cast<void**>(&impl.h_pinned_moe_tiles_tail64), tail_bytes, 0U));
        C3_HIP_CK(hipHostMalloc(reinterpret_cast<void**>(&impl.h_pinned_moe_tiles_tail32), tail_bytes, 0U));
    }
}

template <GemvEpilogue Epilogue>
hipError_t dispatch_matrix_gemv_epilogue(const MatrixWeight& weight, const float* x_f32, const std::uint16_t* x_f16,
                                         float* y, hipStream_t stream) {
    const std::uint32_t blocks_2row = (weight.out_dim + 7U) / 8U;
    const std::uint32_t blocks_1row = (weight.out_dim + 3U) / 4U;

    switch (weight.format) {
    case WeightFormat::bf16: {
        const bool vec8_ok = ((weight.in_dim & 7U) == 0U) &&
                             ((reinterpret_cast<std::uintptr_t>(weight.data) & 15U) == 0U) &&
                             ((reinterpret_cast<std::uintptr_t>(x_f32) & 15U) == 0U);
        if (vec8_ok) {
            hipLaunchKernelGGL((bf16_gemv_2row_vec8_kernel<Epilogue>), dim3(blocks_2row), dim3(128U), 0, stream,
                               weight.as_u16(), x_f32, y, weight.out_dim, weight.in_dim);
        } else {
            hipLaunchKernelGGL((bf16_gemv_scalar_kernel<Epilogue>), dim3(blocks_1row), dim3(128U), 0, stream,
                               weight.as_u16(), x_f32, y, weight.out_dim, weight.in_dim);
        }
        return hipGetLastError();
    }
    case WeightFormat::fp16: {
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
        if (x_f16 != nullptr && (weight.in_dim & 7U) == 0U &&
            ((reinterpret_cast<std::uintptr_t>(weight.data) & 15U) == 0U) &&
            ((reinterpret_cast<std::uintptr_t>(x_f16) & 15U) == 0U)) {
            hipLaunchKernelGGL((fp16_gemv_2row_fdot2_kernel<Epilogue>), dim3(blocks_2row), dim3(128U), 0, stream,
                               weight.as_u16(), x_f16, y, weight.out_dim, weight.in_dim);
            return hipGetLastError();
        }
#endif
        hipLaunchKernelGGL((fp16_gemv_scalar_kernel<Epilogue>), dim3(blocks_1row), dim3(128U), 0, stream,
                           weight.as_u16(), x_f32, y, weight.out_dim, weight.in_dim);
        return hipGetLastError();
    }
    case WeightFormat::q8_0: {
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
        if (x_f16 != nullptr && (weight.in_dim & 31U) == 0U &&
            ((reinterpret_cast<std::uintptr_t>(weight.data) & 15U) == 0U) &&
            ((reinterpret_cast<std::uintptr_t>(x_f16) & 15U) == 0U)) {
            hipLaunchKernelGGL((q8_0_gemv_soa_2row_fdot2_kernel<Epilogue>), dim3(blocks_2row), dim3(128U), 0, stream,
                               weight.data, weight.scales, weight.row_bytes, weight.scale_row_elems,
                               x_f16, y, weight.out_dim, weight.in_dim);
            return hipGetLastError();
        }
#endif
        hipLaunchKernelGGL((q8_0_gemv_soa_fallback_kernel<Epilogue>), dim3(blocks_1row), dim3(128U), 0, stream,
                           weight.data, weight.scales, weight.row_bytes, weight.scale_row_elems,
                           x_f32, y, weight.out_dim, weight.in_dim);
        return hipGetLastError();
    }
    case WeightFormat::int4: {
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
        if (x_f16 != nullptr && (weight.in_dim & 31U) == 0U &&
            ((reinterpret_cast<std::uintptr_t>(weight.data) & 15U) == 0U) &&
            ((reinterpret_cast<std::uintptr_t>(x_f16) & 15U) == 0U)) {
            hipLaunchKernelGGL((int4_gemv_soa_2row_fdot2_kernel<Epilogue>), dim3(blocks_2row), dim3(128U), 0, stream,
                               weight.data, weight.scales, weight.row_bytes, weight.scale_row_elems,
                               x_f16, y, weight.out_dim, weight.in_dim);
            return hipGetLastError();
        }
#endif
        hipLaunchKernelGGL((int4_gemv_soa_fallback_kernel<Epilogue>), dim3(blocks_1row), dim3(128U), 0, stream,
                           weight.data, weight.scales, weight.row_bytes, weight.scale_row_elems,
                           x_f32, y, weight.out_dim, weight.in_dim);
        return hipGetLastError();
    }
    }
    return hipErrorInvalidValue;
}

}  // namespace

// ============================================================================
// Shared HIP launch wrappers (declared in engine_internal.hpp)
// ============================================================================

namespace hip_detail {

hipError_t launch_embedding_lookup_batch(const std::uint16_t* table_bf16, const std::uint32_t* token_ids,
                                         std::uint32_t rows, std::uint32_t hidden, float* out,
                                         hipStream_t stream) {
    if (rows == 0U) return hipSuccess;
    constexpr std::uint32_t kThreads = 256U;
    const dim3 grid((hidden + kThreads - 1U) / kThreads, rows);
    hipLaunchKernelGGL(embedding_lookup_batch_kernel, grid, dim3(kThreads), 0, stream,
                       table_bf16, token_ids, rows, hidden, out);
    return hipGetLastError();
}

hipError_t launch_rmsnorm_bf16_gain(const float* x, const std::uint16_t* gain_bf16, float eps,
                                    std::uint32_t rows, std::uint32_t hidden,
                                    float* out_f32, std::uint16_t* out_16, bool out_is_f16,
                                    hipStream_t stream, bool emit_f32) {
    if (rows == 0U) return hipSuccess;
    constexpr std::uint32_t kThreads = 256U;
    const bool do_f32 = emit_f32 && (out_f32 != nullptr);
    const bool do_16 = (out_16 != nullptr);
    if (!do_f32 && !do_16) return hipSuccess;
    if (do_f32 && !do_16) {
        hipLaunchKernelGGL((rmsnorm_bf16_gain_kernel<true, false, false>), dim3(rows), dim3(kThreads), 0, stream,
                           x, gain_bf16, eps, rows, hidden, out_f32, nullptr);
    } else if (do_f32 && out_is_f16) {
        hipLaunchKernelGGL((rmsnorm_bf16_gain_kernel<true, true, true>), dim3(rows), dim3(kThreads), 0, stream,
                           x, gain_bf16, eps, rows, hidden, out_f32, out_16);
    } else if (do_f32 && !out_is_f16) {
        hipLaunchKernelGGL((rmsnorm_bf16_gain_kernel<true, true, false>), dim3(rows), dim3(kThreads), 0, stream,
                           x, gain_bf16, eps, rows, hidden, out_f32, out_16);
    } else if (out_is_f16) {
        hipLaunchKernelGGL((rmsnorm_bf16_gain_kernel<false, true, true>), dim3(rows), dim3(kThreads), 0, stream,
                           x, gain_bf16, eps, rows, hidden, nullptr, out_16);
    } else {
        hipLaunchKernelGGL((rmsnorm_bf16_gain_kernel<false, true, false>), dim3(rows), dim3(kThreads), 0, stream,
                           x, gain_bf16, eps, rows, hidden, nullptr, out_16);
    }
    return hipGetLastError();
}

hipError_t launch_f32_to_bf16(const float* src, std::uint16_t* dst, std::size_t count, hipStream_t stream) {
    if (count == 0U) return hipSuccess;
    constexpr std::uint32_t kThreads = 256U;
    const std::size_t work = ((count & 3U) == 0U) ? (count >> 2U) : count;
    const std::uint32_t blocks =
        static_cast<std::uint32_t>(std::min<std::size_t>((work + kThreads - 1U) / kThreads, 65535U));
    hipLaunchKernelGGL((f32_to_16_kernel<false>), dim3(blocks), dim3(kThreads), 0, stream, src, dst, count);
    return hipGetLastError();
}

hipError_t launch_f32_to_f16(const float* src, std::uint16_t* dst, std::size_t count, hipStream_t stream) {
    if (count == 0U) return hipSuccess;
    constexpr std::uint32_t kThreads = 256U;
    const std::size_t work = ((count & 3U) == 0U) ? (count >> 2U) : count;
    const std::uint32_t blocks =
        static_cast<std::uint32_t>(std::min<std::size_t>((work + kThreads - 1U) / kThreads, 65535U));
    hipLaunchKernelGGL((f32_to_16_kernel<true>), dim3(blocks), dim3(kThreads), 0, stream, src, dst, count);
    return hipGetLastError();
}

hipError_t launch_add_f32_inplace(float* dst, const float* src, std::size_t count, hipStream_t stream) {
    if (count == 0U) return hipSuccess;
    constexpr std::uint32_t kThreads = 256U;
    const std::size_t work = ((count & 3U) == 0U) ? (count >> 2U) : count;
    const std::uint32_t blocks =
        static_cast<std::uint32_t>(std::min<std::size_t>((work + kThreads - 1U) / kThreads, 65535U));
    hipLaunchKernelGGL(add_f32_inplace_kernel, dim3(blocks), dim3(kThreads), 0, stream, dst, src, count);
    return hipGetLastError();
}

hipError_t launch_matrix_gemv(const MatrixWeight& weight, const float* x_f32, const std::uint16_t* x_f16,
                              float* y, GemvEpilogue epilogue, hipStream_t stream) {
    if (weight.out_dim == 0U) return hipSuccess;
    switch (epilogue) {
    case GemvEpilogue::none:
        return dispatch_matrix_gemv_epilogue<GemvEpilogue::none>(weight, x_f32, x_f16, y, stream);
    case GemvEpilogue::add_inplace:
        return dispatch_matrix_gemv_epilogue<GemvEpilogue::add_inplace>(weight, x_f32, x_f16, y, stream);
    case GemvEpilogue::relu2:
        return dispatch_matrix_gemv_epilogue<GemvEpilogue::relu2>(weight, x_f32, x_f16, y, stream);
    }
    return hipErrorInvalidValue;
}

hipError_t launch_argmax_f32(const float* logits, std::uint32_t local_vocab, std::uint32_t id_offset,
                             float* partial_vals, std::uint32_t* partial_ids,
                             std::uint32_t* out_id, ArgmaxPair* out_pair, hipStream_t stream) {
    constexpr std::uint32_t kThreads = 256U;
    const std::uint32_t blocks =
        std::min<std::uint32_t>(256U, std::max<std::uint32_t>(1U, (local_vocab + kThreads - 1U) / kThreads));
    hipLaunchKernelGGL(argmax_stage1_kernel, dim3(blocks), dim3(kThreads), 0, stream,
                       logits, local_vocab, id_offset, partial_vals, partial_ids);
    if (const hipError_t err = hipGetLastError(); err != hipSuccess) return err;
    hipLaunchKernelGGL(argmax_stage2_kernel, dim3(1U), dim3(32U), 0, stream,
                       partial_vals, partial_ids, blocks, out_id, out_pair);
    return hipGetLastError();
}

hipError_t launch_argmax_pair_reduce(const ArgmaxPair* local_pair, const ArgmaxPair* peer_pair,
                                     std::uint32_t* out_id, hipStream_t stream) {
    hipLaunchKernelGGL(argmax_pair_reduce_kernel, dim3(1U), dim3(32U), 0, stream,
                       local_pair, peer_pair, out_id);
    return hipGetLastError();
}

hipError_t launch_moe_router_topk_from_logits(const float* router_logits, const float* router_bias,
                                              std::uint32_t rows, std::uint32_t n_experts,
                                              std::uint32_t top_k, std::uint32_t n_group,
                                              std::uint32_t topk_group, bool norm_topk_prob,
                                              float routed_scaling_factor,
                                              std::uint32_t* out_ids, float* out_weights,
                                              hipStream_t stream) {
    if (rows == 0U) return hipSuccess;
    if (n_experts > 512U || top_k > 16U) return hipErrorInvalidValue;
    if ((n_group <= 1U || topk_group >= n_group) && n_experts <= 128U) {
        hipLaunchKernelGGL(moe_router_topk_wave32_kernel, dim3(rows), dim3(32U), 0, stream,
                           router_logits, router_bias, rows, n_experts, top_k,
                           norm_topk_prob, routed_scaling_factor, out_ids, out_weights);
        return hipGetLastError();
    }
    hipLaunchKernelGGL(moe_router_topk_from_logits_kernel, dim3(rows), dim3(128U), 0, stream,
                       router_logits, router_bias, rows, n_experts, top_k, n_group, topk_group,
                       norm_topk_prob, routed_scaling_factor, out_ids, out_weights);
    return hipGetLastError();
}

void invalidate_decode_graph(HipEngine::Impl& impl) noexcept {
    if (impl.decode_graph_exec != nullptr) {
        (void)hipGraphExecDestroy(impl.decode_graph_exec);
        impl.decode_graph_exec = nullptr;
    }
    if (impl.decode_graph != nullptr) {
        (void)hipGraphDestroy(impl.decode_graph);
        impl.decode_graph = nullptr;
    }
    impl.decode_graph_captured = false;
    for (hipGraphExec_t ge : impl.tp_seg_execs) {
        if (ge != nullptr) (void)hipGraphExecDestroy(ge);
    }
    impl.tp_seg_execs.clear();
    for (hipGraph_t g : impl.tp_seg_graphs) {
        if (g != nullptr) (void)hipGraphDestroy(g);
    }
    impl.tp_seg_graphs.clear();
    impl.tp_seg_captured = false;
}

void tp_all_reduce_and_add_slice(HipEngine::Impl& impl, std::uint32_t row_off, std::uint32_t sub_rows,
                                 std::uint32_t layer_idx, std::uint32_t tag_kind, bool has_next_layer,
                                 hipStream_t stream,
                                 const HipNextNormHint* next_norm, bool* out_next_norm_fused) {
    if (out_next_norm_fused != nullptr) *out_next_norm_fused = false;
    const std::size_t off = static_cast<std::size_t>(row_off) * impl.config.hidden;
    const std::size_t count = static_cast<std::size_t>(sub_rows) * impl.config.hidden;
    const std::size_t next_count = has_next_layer ? count : 0U;
    float* partial_ptr = impl.d_tp_partial + off;
    float* h_ptr = impl.d_h + off;
    if (impl.options.all_reduce_add_norm && next_norm != nullptr && next_norm->norm_weight != nullptr) {
        const bool fused = impl.options.all_reduce_add_norm(
            partial_ptr, h_ptr, count, next_count, *next_norm,
            static_cast<void*>(stream), layer_idx, tag_kind);
        ++impl.stats.all_reduces;
        if (out_next_norm_fused != nullptr) *out_next_norm_fused = fused;
        return;
    }
    if (impl.options.all_reduce_add) {
        impl.options.all_reduce_add(partial_ptr, h_ptr, count, next_count,
                                    static_cast<void*>(stream), layer_idx, tag_kind);
        ++impl.stats.all_reduces;
    } else {
        impl.options.all_reduce(partial_ptr, count, static_cast<void*>(stream), layer_idx, tag_kind);
        ++impl.stats.all_reduces;
        C3_HIP_CK(launch_add_f32_inplace(h_ptr, partial_ptr, count, stream));
    }
}

void tp_all_reduce_and_add(HipEngine::Impl& impl, std::uint32_t rows, std::uint32_t layer_idx,
                           std::uint32_t tag_kind, bool has_next_layer,
                           const HipNextNormHint* next_norm, bool* out_next_norm_fused) {
    tp_all_reduce_and_add_slice(impl, 0U, rows, layer_idx, tag_kind, has_next_layer,
                                impl.stream, next_norm, out_next_norm_fused);
}

}  // namespace hip_detail

// ============================================================================
// Public HipEngine API
// ============================================================================

Config HipEngine::config_from_hf_json(const std::filesystem::path& config_json_path) {
    const auto text = read_text_file(config_json_path);
    const auto root = serve::parse_json(text);
    if (!root.is_object()) {
        throw std::invalid_argument("nemotron_cascade3 HIP: config.json root is not an object");
    }

    Config c{};
    c.layers = json_u32_or(root, "num_hidden_layers", c.layers);
    c.hidden = json_u32_or(root, "hidden_size", c.hidden);
    c.vocab = json_u32_or(root, "vocab_size", c.vocab);
    c.context = json_u32_or(root, "max_position_embeddings", c.context);
    c.rms_eps = json_f32_or(root, "layer_norm_epsilon", json_f32_or(root, "norm_eps", c.rms_eps));
    c.tie_word_embeddings = json_bool_or(root, "tie_word_embeddings", c.tie_word_embeddings);
    c.residual_in_fp32 = json_bool_or(root, "residual_in_fp32", c.residual_in_fp32);
    c.rescale_prenorm_residual = json_bool_or(root, "rescale_prenorm_residual", c.rescale_prenorm_residual);
    if (const auto* pat = root.find("hybrid_override_pattern"); pat && pat->is_string()) {
        c.hybrid_override_pattern = pat->as_string();
    }

    c.mamba_num_heads = json_u32_or(root, "mamba_num_heads", c.mamba_num_heads);
    c.mamba_head_dim = json_u32_or(root, "mamba_head_dim", c.mamba_head_dim);
    c.ssm_state_size = json_u32_or(root, "ssm_state_size", c.ssm_state_size);
    c.n_groups = json_u32_or(root, "n_groups", c.n_groups);
    c.conv_kernel = json_u32_or(root, "conv_kernel", c.conv_kernel);
    c.conv_bias = json_bool_or(root, "use_conv_bias", c.conv_bias);
    c.mamba_proj_bias = json_bool_or(root, "mamba_proj_bias", c.mamba_proj_bias);
    c.chunk_size = json_u32_or(root, "chunk_size", c.chunk_size);
    c.time_step_min = json_f32_or(root, "time_step_min", c.time_step_min);
    c.time_step_max = json_f32_or(root, "time_step_max", c.time_step_max);
    c.time_step_floor = json_f32_or(root, "time_step_floor", c.time_step_floor);

    c.n_routed_experts = json_u32_or(root, "n_routed_experts", c.n_routed_experts);
    c.num_experts_per_tok = json_u32_or(root, "num_experts_per_tok", c.num_experts_per_tok);
    c.n_shared_experts = json_u32_or(root, "n_shared_experts", c.n_shared_experts);
    c.moe_intermediate_size = json_u32_or(root, "moe_intermediate_size", c.moe_intermediate_size);
    c.shared_intermediate_size =
        json_u32_or(root, "moe_shared_expert_intermediate_size", c.shared_intermediate_size);
    c.n_group = json_u32_or(root, "n_group", c.n_group);
    c.topk_group = json_u32_or(root, "topk_group", c.topk_group);
    c.norm_topk_prob = json_bool_or(root, "norm_topk_prob", c.norm_topk_prob);
    c.routed_scaling_factor = json_f32_or(root, "routed_scaling_factor", c.routed_scaling_factor);

    c.num_attention_heads = json_u32_or(root, "num_attention_heads", c.num_attention_heads);
    c.num_key_value_heads = json_u32_or(root, "num_key_value_heads", c.num_key_value_heads);
    c.head_dim = json_u32_or(root, "head_dim", c.head_dim);
    c.attention_bias = json_bool_or(root, "attention_bias", c.attention_bias);

    validate_config(c);
    return c;
}

HipEngine::HipEngine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
HipEngine::~HipEngine() = default;
HipEngine::HipEngine(HipEngine&&) noexcept = default;
HipEngine& HipEngine::operator=(HipEngine&&) noexcept = default;

std::unique_ptr<HipEngine> HipEngine::load_safetensors(const std::filesystem::path& model_dir,
                                                       const HipEngineOptions& options) {
    namespace fs = std::filesystem;
    const auto t0 = std::chrono::steady_clock::now();

    auto impl = std::make_unique<Impl>();
    impl->options = options;
    impl->config = config_from_hf_json(model_dir / "config.json");
    allocate_engine_storage(*impl);

    std::vector<fs::path> shards;
    const fs::path index_path = model_dir / "model.safetensors.index.json";
    if (fs::exists(index_path)) {
        const auto idx_json = serve::parse_json(read_text_file(index_path));
        const auto* wm = idx_json.find("weight_map");
        if (!wm || !wm->is_object()) {
            throw std::runtime_error("nemotron_cascade3 HIP: model.safetensors.index.json missing weight_map");
        }
        std::set<std::string> uniq;
        for (const auto& [tensor_name, shard_val] : wm->as_object()) {
            (void)tensor_name;
            uniq.insert(shard_val.as_string());
        }
        for (const auto& s : uniq) shards.push_back(model_dir / s);
    } else if (fs::exists(model_dir / "model.safetensors")) {
        shards.push_back(model_dir / "model.safetensors");
    } else {
        throw std::runtime_error("nemotron_cascade3 HIP: no safetensors files found in " + model_dir.string());
    }

    const Config& c = impl->config;
    const TpGeometry& tp = impl->tp;
    const std::uint32_t H = c.hidden;
    const std::uint32_t V = c.vocab;

    std::size_t loaded_tensors = 0U;
    std::vector<std::byte> host_buf;
    std::vector<std::uint16_t> host_bf16_stage;
    DeviceScratchBuf gpu_scratch;

    for (std::size_t si = 0U; si < shards.size(); ++si) {
        std::shared_ptr<const weight::Source> src;
        if (const auto st = weight::open_source_path(shards[si], src); !st) {
            throw std::runtime_error("nemotron_cascade3 HIP: failed to open " + shards[si].string() + ": " + st.detail);
        }
        weight::TensorIndex idx;
        weight::SafetensorsIndexLimits limits{};
        limits.max_tensors = 65536U;
        if (const auto st = weight::index_safetensors(src, idx, limits); !st) {
            throw std::runtime_error("nemotron_cascade3 HIP: failed to index " + shards[si].string() + ": " + st.detail);
        }

        if (!options.quiet) {
            std::fprintf(stderr, "[cascade3-hip r%u/%u %s] loading shard %zu/%zu: %s (%zu tensors)\n",
                         tp.rank, tp.world_size, weight_format_name(options.weight_format),
                         si + 1U, shards.size(), shards[si].filename().string().c_str(), idx.tensors.size());
        }

        for (const auto& t : idx.tensors) {
            const auto canon = weight::canonicalize_nemotron_h_tensor(t.name);
            if (!canon.has_value()) {
                throw std::runtime_error("nemotron_cascade3 HIP: unrecognized tensor in checkpoint: " + t.name);
            }

            using C = weight::NemotronHComponent;
            const auto comp = canon->component;

            if ((comp == C::moe_expert_up || comp == C::moe_expert_down) &&
                tp.world_size > 1U && tp.moe_strategy == MoeTpStrategy::ep_experts) {
                const auto e = static_cast<std::uint32_t>(canon->expert);
                if (e < tp.expert_begin || e >= tp.expert_begin + tp.local_n_experts) {
                    ++loaded_tensors;
                    continue;
                }
            }

            host_buf.resize(static_cast<std::size_t>(t.payload.range.bytes));
            if (const auto st = weight::read_slice(t.payload, host_buf); !st) {
                throw std::runtime_error("nemotron_cascade3 HIP: read failed for " + t.name + ": " + st.detail);
            }

            if (comp == C::embedding) {
                upload_bf16_vec_from_wire(impl->embeddings, host_buf, t.wire_dtype,
                                          static_cast<std::size_t>(V) * H, impl->stream);
                if (c.tie_word_embeddings && impl->lm_head_owned) {
                    upload_matrix_slice_from_wire(impl->lm_head, 0U, host_buf, t.wire_dtype, V, H,
                                                  tp.vocab_begin, tp.local_vocab, 0U, H,
                                                  gpu_scratch, host_bf16_stage, impl->stream);
                }
            } else if (comp == C::output_norm) {
                upload_bf16_vec_from_wire(impl->norm_f, host_buf, t.wire_dtype, H, impl->stream);
            } else if (comp == C::lm_head) {
                if (!c.tie_word_embeddings) {
                    upload_matrix_slice_from_wire(impl->lm_head, 0U, host_buf, t.wire_dtype, V, H,
                                                  tp.vocab_begin, tp.local_vocab, 0U, H,
                                                  gpu_scratch, host_bf16_stage, impl->stream);
                }
            } else {
                const auto layer = static_cast<std::uint32_t>(canon->layer);
                if (layer >= c.layers) {
                    throw std::runtime_error("nemotron_cascade3 HIP: layer index out of range for " + t.name);
                }
                LayerDevice& ld = impl->layers[layer];
                switch (comp) {
                case C::layer_norm:
                    upload_bf16_vec_from_wire(ld.norm_weight, host_buf, t.wire_dtype, H, impl->stream);
                    break;
                case C::ssm_in:
                    upload_mamba_in_proj_from_wire(ld.mamba.in_proj, host_buf, t.wire_dtype, tp, H,
                                                   gpu_scratch, host_bf16_stage, impl->stream);
                    break;
                case C::ssm_out:
                    upload_matrix_slice_from_wire(ld.mamba.out_proj, 0U, host_buf, t.wire_dtype,
                                                  H, tp.mamba_full.d_inner(),
                                                  0U, H, tp.mamba_slice.d_inner_begin, tp.mamba_local.d_inner(),
                                                  gpu_scratch, host_bf16_stage, impl->stream);
                    break;
                case C::ssm_conv1d_weight: {
                    const auto full = decode_wire_to_f32(
                        host_buf, t.wire_dtype, static_cast<std::size_t>(tp.mamba_full.conv_channels()) * c.conv_kernel);
                    const auto sliced = slice_mamba_conv_f32(full, tp, c.conv_kernel);
                    upload_f32(ld.mamba.conv_weight, sliced, impl->stream);
                    break;
                }
                case C::ssm_conv1d_bias: {
                    if (ld.mamba.conv_bias != nullptr) {
                        const auto full = decode_wire_to_f32(host_buf, t.wire_dtype, tp.mamba_full.conv_channels());
                        const auto sliced = slice_mamba_conv_f32(full, tp, 1U);
                        upload_f32(ld.mamba.conv_bias, sliced, impl->stream);
                    }
                    break;
                }
                case C::ssm_dt_bias: {
                    const auto full = decode_wire_to_f32(host_buf, t.wire_dtype, c.mamba_num_heads);
                    upload_f32(ld.mamba.dt_bias,
                               std::span<const float>(full).subspan(tp.mamba_slice.head_begin, tp.mamba_local.local_heads),
                               impl->stream);
                    break;
                }
                case C::ssm_a: {
                    const auto full = decode_wire_to_f32(host_buf, t.wire_dtype, c.mamba_num_heads);
                    upload_f32(ld.mamba.a_log,
                               std::span<const float>(full).subspan(tp.mamba_slice.head_begin, tp.mamba_local.local_heads),
                               impl->stream);
                    break;
                }
                case C::ssm_d: {
                    const auto full = decode_wire_to_f32(host_buf, t.wire_dtype, c.mamba_num_heads);
                    upload_f32(ld.mamba.ssm_d,
                               std::span<const float>(full).subspan(tp.mamba_slice.head_begin, tp.mamba_local.local_heads),
                               impl->stream);
                    break;
                }
                case C::ssm_norm: {
                    const auto full = decode_wire_to_f32(host_buf, t.wire_dtype, tp.mamba_full.d_inner());
                    upload_f32(ld.mamba.norm_weight,
                               std::span<const float>(full).subspan(tp.mamba_slice.d_inner_begin, tp.mamba_local.d_inner()),
                               impl->stream);
                    break;
                }
                case C::attn_q:
                    upload_matrix_slice_from_wire(ld.attn.qkv_proj, 0U, host_buf, t.wire_dtype,
                                                  c.attn_q_width(), H,
                                                  tp.q_head_begin * c.head_dim, tp.local_q_w, 0U, H,
                                                  gpu_scratch, host_bf16_stage, impl->stream);
                    break;
                case C::attn_k:
                    upload_matrix_slice_from_wire(ld.attn.qkv_proj, tp.local_q_w, host_buf, t.wire_dtype,
                                                  c.attn_kv_width(), H,
                                                  tp.kv_head_begin * c.head_dim, tp.local_kv_w, 0U, H,
                                                  gpu_scratch, host_bf16_stage, impl->stream);
                    break;
                case C::attn_v:
                    upload_matrix_slice_from_wire(ld.attn.qkv_proj, tp.local_q_w + tp.local_kv_w, host_buf, t.wire_dtype,
                                                  c.attn_kv_width(), H,
                                                  tp.kv_head_begin * c.head_dim, tp.local_kv_w, 0U, H,
                                                  gpu_scratch, host_bf16_stage, impl->stream);
                    break;
                case C::attn_o:
                    upload_matrix_slice_from_wire(ld.attn.o_proj, 0U, host_buf, t.wire_dtype,
                                                  H, c.attn_q_width(),
                                                  0U, H, tp.q_head_begin * c.head_dim, tp.local_q_w,
                                                  gpu_scratch, host_bf16_stage, impl->stream);
                    break;
                case C::moe_router: {
                    const auto f = decode_wire_to_f32(host_buf, t.wire_dtype,
                                                      static_cast<std::size_t>(c.n_routed_experts) * H);
                    upload_f32(ld.moe.router_weight, f, impl->stream);
                    break;
                }
                case C::moe_router_bias: {
                    const auto f = decode_wire_to_f32(host_buf, t.wire_dtype, c.n_routed_experts);
                    upload_f32(ld.moe.router_bias, f, impl->stream);
                    break;
                }
                case C::moe_shared_up:
                    upload_matrix_slice_from_wire(ld.moe.shared_up, 0U, host_buf, t.wire_dtype,
                                                  c.shared_intermediate_size, H,
                                                  tp.shared_inter_begin, tp.local_shared_inter, 0U, H,
                                                  gpu_scratch, host_bf16_stage, impl->stream);
                    break;
                case C::moe_shared_down:
                    upload_matrix_slice_from_wire(ld.moe.shared_down, 0U, host_buf, t.wire_dtype,
                                                  H, c.shared_intermediate_size,
                                                  0U, H, tp.shared_inter_begin, tp.local_shared_inter,
                                                  gpu_scratch, host_bf16_stage, impl->stream);
                    break;
                case C::moe_expert_up: {
                    const auto local_e = static_cast<std::uint32_t>(canon->expert) - tp.expert_begin;
                    const MatrixWeight ev = ld.moe.experts_up.expert_view(local_e);
                    upload_matrix_slice_from_wire(ev, 0U, host_buf, t.wire_dtype,
                                                  c.moe_intermediate_size, H,
                                                  tp.moe_inter_begin, tp.local_moe_inter, 0U, H,
                                                  gpu_scratch, host_bf16_stage, impl->stream);
                    if (impl->moe_iu4_turbo_active) {
                        auto& tb = ld.moe.turbo_experts;
                        C3_HIP_CK(hip_detail::launch_requantise_int4_soa_to_turbo(
                            ev, tb.hidden,
                            tb.up_codes + static_cast<std::size_t>(local_e) * tb.up_code_stride,
                            tb.up_steps + static_cast<std::size_t>(local_e) * tb.up_step_stride,
                            impl->stream));
                    }
                    break;
                }
                case C::moe_expert_down: {
                    const auto local_e = static_cast<std::uint32_t>(canon->expert) - tp.expert_begin;
                    const MatrixWeight ev = ld.moe.experts_down.expert_view(local_e);
                    upload_matrix_slice_from_wire(ev, 0U, host_buf, t.wire_dtype,
                                                  H, c.moe_intermediate_size,
                                                  0U, H, tp.moe_inter_begin, tp.local_moe_inter,
                                                  gpu_scratch, host_bf16_stage, impl->stream);
                    if (impl->moe_iu4_turbo_active) {
                        auto& tb = ld.moe.turbo_experts;
                        C3_HIP_CK(hip_detail::launch_requantise_int4_soa_to_turbo(
                            ev, tb.inter_padded,
                            tb.down_codes + static_cast<std::size_t>(local_e) * tb.down_code_stride,
                            tb.down_steps + static_cast<std::size_t>(local_e) * tb.down_step_stride,
                            impl->stream));
                    }
                    break;
                }
                default:
                    throw std::runtime_error("nemotron_cascade3 HIP: unhandled component for " + t.name);
                }
            }
            ++loaded_tensors;
        }
    }

    const auto pat = c.pattern();
    const std::size_t expected_count =
        (c.tie_word_embeddings ? 2U : 3U) +
        pat.mamba_count() * (c.conv_bias ? 9U : 8U) +
        pat.attention_count() * 5U +
        pat.moe_count() * (3U + (c.n_shared_experts > 0U ? 2U : 0U) + 2U * c.n_routed_experts);
    if (loaded_tensors != expected_count) {
        throw std::runtime_error("nemotron_cascade3 HIP: expected " + std::to_string(expected_count) +
                                 " tensors, loaded " + std::to_string(loaded_tensors));
    }

    auto finalize_turbo_weights = [&](HipEngine::Impl& st) {
        auto req_dense = [&](const MatrixWeight& mw) {
            if (!mw.turbo.valid()) return;
            C3_HIP_CK(hip_detail::launch_requantise_int4_soa_to_turbo(
                mw, mw.turbo.in_dim, mw.turbo.codes, mw.turbo.steps, st.stream));
        };
        for (const auto& ld : st.layers) {
            if (ld.kind == LayerKind::mamba2) {
                req_dense(ld.mamba.in_proj);
                req_dense(ld.mamba.out_proj);
            } else if (ld.kind == LayerKind::attention) {
                req_dense(ld.attn.qkv_proj);
                req_dense(ld.attn.o_proj);
            } else if (ld.kind == LayerKind::moe) {
                req_dense(ld.moe.shared_up);
                req_dense(ld.moe.shared_down);
                if (ld.moe.router_weight_f16 != nullptr && st.d_router_wmma_overflow != nullptr) {
                    C3_HIP_CK(hip_detail::launch_convert_router_f32_to_f16(
                        ld.moe.router_weight, ld.moe.router_weight_f16,
                        static_cast<std::size_t>(st.config.n_routed_experts) * st.config.hidden,
                        st.d_router_wmma_overflow, st.stream));
                }
            }
        }
    };
    finalize_turbo_weights(*impl);

#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
    if (!impl->tp.lm_head_sharded && impl->lm_head.format == WeightFormat::bf16 && impl->lm_head.data != nullptr &&
        ::strix::envcfg::flag("STRIX_CASCADE3_SCREENED_LM_HEAD", false) &&
        ::strix::core::screened_head_plan::enabled()) {
        auto sc = std::make_unique<::strix::core::hip_screened_head::ResidentScreen>(
            reinterpret_cast<const std::uint16_t*>(impl->lm_head.data), impl->config.vocab, impl->config.hidden,
            0.0F, impl->stream, ::strix::core::screened_head_plan::plane_bits(), 1U);
        if (sc && sc->usable()) {
            impl->d_screened_reply = impl->alloc_device_typed<HipGreedyRowsReply>(1U);
            C3_HIP_CK(hipHostMalloc(reinterpret_cast<void**>(&impl->h_pinned_screened_reply),
                                    sizeof(HipGreedyRowsReply), 0U));
            impl->stats.workspace_bytes += sc->device_bytes() + sizeof(HipGreedyRowsReply);
            impl->screened_head = std::move(sc);
        }
    }
#endif

    impl->stats.load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    auto engine = std::unique_ptr<HipEngine>(new HipEngine(std::move(impl)));
    engine->reset();

    if (!options.quiet) {
        std::fprintf(stderr,
                     "[cascade3-hip r%u/%u %s%s] ready on GPU %d (%s, %s, %d CUs): %.2f GiB weights, "
                     "%.1f MiB state, %.1f MiB ws in %.2f s\n",
                     engine->rank(), engine->world_size(), weight_format_name(engine->stats().weight_format),
                     engine->impl_->tp.lm_head_sharded ? " lm_tp" : "",
                     options.device_index, engine->stats().device_name.c_str(),
                     engine->stats().gcn_arch_name.c_str(), engine->stats().compute_units,
                     static_cast<double>(engine->stats().weight_bytes) / (1024.0 * 1024.0 * 1024.0),
                     static_cast<double>(engine->stats().state_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(engine->stats().workspace_bytes) / (1024.0 * 1024.0),
                     engine->stats().load_seconds);
    }
    return engine;
}

std::unique_ptr<HipEngine> HipEngine::from_host_weights(const Config& config,
                                                        const ref::BackboneWeights& weights,
                                                        const HipEngineOptions& options) {
    const auto t0 = std::chrono::steady_clock::now();
    auto impl = std::make_unique<Impl>();
    impl->options = options;
    impl->config = config;
    allocate_engine_storage(*impl);

    const Config& c = impl->config;
    const TpGeometry& tp = impl->tp;
    const std::uint32_t H = c.hidden;
    const std::uint32_t V = c.vocab;

    upload_bf16_vec_from_f32(impl->embeddings, weights.embeddings, impl->stream);
    upload_bf16_vec_from_f32(impl->norm_f, weights.norm_f, impl->stream);
    if (!c.tie_word_embeddings) {
        upload_matrix_slice_from_f32(impl->lm_head, 0U, weights.lm_head, V, H,
                                     tp.vocab_begin, tp.local_vocab, 0U, H, impl->stream);
    } else if (impl->lm_head_owned) {
        upload_matrix_slice_from_f32(impl->lm_head, 0U, weights.embeddings, V, H,
                                     tp.vocab_begin, tp.local_vocab, 0U, H, impl->stream);
    }

    for (std::uint32_t l = 0U; l < c.layers; ++l) {
        const auto& src = weights.layers[l];
        LayerDevice& dst = impl->layers[l];
        upload_bf16_vec_from_f32(dst.norm_weight, src.norm_weight, impl->stream);
        switch (dst.kind) {
        case LayerKind::mamba2: {
            upload_mamba_in_proj_from_f32(dst.mamba.in_proj, src.mamba2.in_proj, tp, H, impl->stream);
            upload_matrix_slice_from_f32(dst.mamba.out_proj, 0U, src.mamba2.out_proj,
                                         H, tp.mamba_full.d_inner(),
                                         0U, H, tp.mamba_slice.d_inner_begin, tp.mamba_local.d_inner(), impl->stream);
            const auto cw = slice_mamba_conv_f32(src.mamba2.conv_weight, tp, c.conv_kernel);
            upload_f32(dst.mamba.conv_weight, cw, impl->stream);
            if (dst.mamba.conv_bias != nullptr) {
                const auto cb = slice_mamba_conv_f32(src.mamba2.conv_bias, tp, 1U);
                upload_f32(dst.mamba.conv_bias, cb, impl->stream);
            }
            upload_f32(dst.mamba.dt_bias,
                       std::span<const float>(src.mamba2.dt_bias).subspan(tp.mamba_slice.head_begin, tp.mamba_local.local_heads),
                       impl->stream);
            upload_f32(dst.mamba.a_log,
                       std::span<const float>(src.mamba2.a_log).subspan(tp.mamba_slice.head_begin, tp.mamba_local.local_heads),
                       impl->stream);
            upload_f32(dst.mamba.ssm_d,
                       std::span<const float>(src.mamba2.d).subspan(tp.mamba_slice.head_begin, tp.mamba_local.local_heads),
                       impl->stream);
            upload_f32(dst.mamba.norm_weight,
                       std::span<const float>(src.mamba2.norm_weight).subspan(tp.mamba_slice.d_inner_begin, tp.mamba_local.d_inner()),
                       impl->stream);
            break;
        }
        case LayerKind::attention: {
            upload_matrix_slice_from_f32(dst.attn.qkv_proj, 0U, src.attention.q_proj,
                                         c.attn_q_width(), H,
                                         tp.q_head_begin * c.head_dim, tp.local_q_w, 0U, H, impl->stream);
            upload_matrix_slice_from_f32(dst.attn.qkv_proj, tp.local_q_w, src.attention.k_proj,
                                         c.attn_kv_width(), H,
                                         tp.kv_head_begin * c.head_dim, tp.local_kv_w, 0U, H, impl->stream);
            upload_matrix_slice_from_f32(dst.attn.qkv_proj, tp.local_q_w + tp.local_kv_w, src.attention.v_proj,
                                         c.attn_kv_width(), H,
                                         tp.kv_head_begin * c.head_dim, tp.local_kv_w, 0U, H, impl->stream);
            upload_matrix_slice_from_f32(dst.attn.o_proj, 0U, src.attention.o_proj,
                                         H, c.attn_q_width(),
                                         0U, H, tp.q_head_begin * c.head_dim, tp.local_q_w, impl->stream);
            break;
        }
        case LayerKind::moe: {
            upload_f32(dst.moe.router_weight, src.moe.router_weight, impl->stream);
            upload_f32(dst.moe.router_bias, src.moe.e_score_correction_bias, impl->stream);
            if (c.n_shared_experts > 0U) {
                upload_matrix_slice_from_f32(dst.moe.shared_up, 0U, src.moe.shared_expert.up_proj,
                                             c.shared_intermediate_size, H,
                                             tp.shared_inter_begin, tp.local_shared_inter, 0U, H, impl->stream);
                upload_matrix_slice_from_f32(dst.moe.shared_down, 0U, src.moe.shared_expert.down_proj,
                                             H, c.shared_intermediate_size,
                                             0U, H, tp.shared_inter_begin, tp.local_shared_inter, impl->stream);
            }
            for (std::uint32_t le = 0U; le < tp.local_n_experts; ++le) {
                const std::uint32_t ge = tp.expert_begin + le;
                const MatrixWeight ev_up = dst.moe.experts_up.expert_view(le);
                const MatrixWeight ev_dn = dst.moe.experts_down.expert_view(le);
                upload_matrix_slice_from_f32(ev_up, 0U, src.moe.experts[ge].up_proj,
                                             c.moe_intermediate_size, H,
                                             tp.moe_inter_begin, tp.local_moe_inter, 0U, H, impl->stream);
                upload_matrix_slice_from_f32(ev_dn, 0U, src.moe.experts[ge].down_proj,
                                             H, c.moe_intermediate_size,
                                             0U, H, tp.moe_inter_begin, tp.local_moe_inter, impl->stream);
                if (impl->moe_iu4_turbo_active) {
                    auto& tb = dst.moe.turbo_experts;
                    C3_HIP_CK(hip_detail::launch_requantise_int4_soa_to_turbo(
                        ev_up, tb.hidden,
                        tb.up_codes + static_cast<std::size_t>(le) * tb.up_code_stride,
                        tb.up_steps + static_cast<std::size_t>(le) * tb.up_step_stride,
                        impl->stream));
                    C3_HIP_CK(hip_detail::launch_requantise_int4_soa_to_turbo(
                        ev_dn, tb.inter_padded,
                        tb.down_codes + static_cast<std::size_t>(le) * tb.down_code_stride,
                        tb.down_steps + static_cast<std::size_t>(le) * tb.down_step_stride,
                        impl->stream));
                }
            }
            break;
        }
        }
    }

    for (const auto& ld : impl->layers) {
        if (ld.kind == LayerKind::mamba2) {
            if (ld.mamba.in_proj.turbo.valid()) {
                C3_HIP_CK(hip_detail::launch_requantise_int4_soa_to_turbo(
                    ld.mamba.in_proj, ld.mamba.in_proj.turbo.in_dim,
                    ld.mamba.in_proj.turbo.codes, ld.mamba.in_proj.turbo.steps, impl->stream));
            }
            if (ld.mamba.out_proj.turbo.valid()) {
                C3_HIP_CK(hip_detail::launch_requantise_int4_soa_to_turbo(
                    ld.mamba.out_proj, ld.mamba.out_proj.turbo.in_dim,
                    ld.mamba.out_proj.turbo.codes, ld.mamba.out_proj.turbo.steps, impl->stream));
            }
        } else if (ld.kind == LayerKind::attention) {
            if (ld.attn.qkv_proj.turbo.valid()) {
                C3_HIP_CK(hip_detail::launch_requantise_int4_soa_to_turbo(
                    ld.attn.qkv_proj, ld.attn.qkv_proj.turbo.in_dim,
                    ld.attn.qkv_proj.turbo.codes, ld.attn.qkv_proj.turbo.steps, impl->stream));
            }
            if (ld.attn.o_proj.turbo.valid()) {
                C3_HIP_CK(hip_detail::launch_requantise_int4_soa_to_turbo(
                    ld.attn.o_proj, ld.attn.o_proj.turbo.in_dim,
                    ld.attn.o_proj.turbo.codes, ld.attn.o_proj.turbo.steps, impl->stream));
            }
        } else if (ld.kind == LayerKind::moe) {
            if (ld.moe.shared_up.turbo.valid()) {
                C3_HIP_CK(hip_detail::launch_requantise_int4_soa_to_turbo(
                    ld.moe.shared_up, ld.moe.shared_up.turbo.in_dim,
                    ld.moe.shared_up.turbo.codes, ld.moe.shared_up.turbo.steps, impl->stream));
            }
            if (ld.moe.shared_down.turbo.valid()) {
                C3_HIP_CK(hip_detail::launch_requantise_int4_soa_to_turbo(
                    ld.moe.shared_down, ld.moe.shared_down.turbo.in_dim,
                    ld.moe.shared_down.turbo.codes, ld.moe.shared_down.turbo.steps, impl->stream));
            }
            if (ld.moe.router_weight_f16 != nullptr && impl->d_router_wmma_overflow != nullptr) {
                C3_HIP_CK(hip_detail::launch_convert_router_f32_to_f16(
                    ld.moe.router_weight, ld.moe.router_weight_f16,
                    static_cast<std::size_t>(impl->config.n_routed_experts) * impl->config.hidden,
                    impl->d_router_wmma_overflow, impl->stream));
            }
        }
    }

#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
    if (!impl->tp.lm_head_sharded && impl->lm_head.format == WeightFormat::bf16 && impl->lm_head.data != nullptr &&
        ::strix::envcfg::flag("STRIX_CASCADE3_SCREENED_LM_HEAD", false) &&
        ::strix::core::screened_head_plan::enabled()) {
        auto sc = std::make_unique<::strix::core::hip_screened_head::ResidentScreen>(
            reinterpret_cast<const std::uint16_t*>(impl->lm_head.data), impl->config.vocab, impl->config.hidden,
            0.0F, impl->stream, ::strix::core::screened_head_plan::plane_bits(), 1U);
        if (sc && sc->usable()) {
            impl->d_screened_reply = impl->alloc_device_typed<HipGreedyRowsReply>(1U);
            C3_HIP_CK(hipHostMalloc(reinterpret_cast<void**>(&impl->h_pinned_screened_reply),
                                    sizeof(HipGreedyRowsReply), 0U));
            impl->stats.workspace_bytes += sc->device_bytes() + sizeof(HipGreedyRowsReply);
            impl->screened_head = std::move(sc);
        }
    }
#endif

    impl->stats.load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto engine = std::unique_ptr<HipEngine>(new HipEngine(std::move(impl)));
    engine->reset();
    return engine;
}

void HipEngine::reset() {
    C3_HIP_CK(hipSetDevice(impl_->options.device_index));
    if (!impl_->mamba_ssm_states.empty()) {
        const std::size_t ssm_bytes =
            static_cast<std::size_t>(impl_->tp.mamba_local.ssm_state_elements()) * sizeof(float);
        const std::size_t conv_bytes =
            static_cast<std::size_t>(impl_->tp.mamba_local.conv_state_elements()) * sizeof(float);
        for (float* p : impl_->mamba_ssm_states) C3_HIP_CK(hipMemsetAsync(p, 0, ssm_bytes, impl_->stream));
        for (float* p : impl_->mamba_conv_states) C3_HIP_CK(hipMemsetAsync(p, 0, conv_bytes, impl_->stream));
    }

    if (!impl_->attn_k_caches.empty()) {
        const std::size_t kv_plane_bytes = static_cast<std::size_t>(impl_->tp.kv_cache_positions) *
                                           impl_->tp.local_kv_heads * impl_->config.head_dim * sizeof(std::uint16_t);
        for (std::uint16_t* p : impl_->attn_k_caches) C3_HIP_CK(hipMemsetAsync(p, 0, kv_plane_bytes, impl_->stream));
        for (std::uint16_t* p : impl_->attn_v_caches) C3_HIP_CK(hipMemsetAsync(p, 0, kv_plane_bytes, impl_->stream));
    }
    if (impl_->d_attn_flash_fail != nullptr) {
        C3_HIP_CK(hipMemsetAsync(impl_->d_attn_flash_fail, 0, sizeof(unsigned), impl_->stream));
    }
    C3_HIP_CK(hipStreamSynchronize(impl_->stream));
    impl_->position = 0U;
    impl_->last_step_screened = false;
}

std::uint32_t HipEngine::prefill(std::span<const std::uint32_t> token_ids, bool compute_logits) {
    return hip_detail::run_prefill(*impl_, token_ids, compute_logits);
}

std::uint32_t HipEngine::decode_step(std::uint32_t token_id, bool compute_logits) {
    return hip_detail::run_decode_step(*impl_, token_id, compute_logits);
}

void HipEngine::copy_last_logits(std::span<float> dst) const {
    if (dst.size() != impl_->config.vocab) {
        throw std::invalid_argument("nemotron_cascade3 HIP: copy_last_logits size mismatch");
    }
    C3_HIP_CK(hipSetDevice(impl_->options.device_index));
    if (!impl_->tp.lm_head_sharded) {
        if (impl_->last_step_screened) {
            const bool lm_f16 = hip_detail::format_uses_fp16_act(impl_->lm_head.format);
            C3_HIP_CK(hip_detail::launch_matrix_gemv(
                impl_->lm_head, impl_->d_normed_f32, lm_f16 ? impl_->d_normed_f16_lm : nullptr,
                impl_->d_logits, hip_detail::GemvEpilogue::none, impl_->stream));
            impl_->last_step_screened = false;
        }
        C3_HIP_CK(hipMemcpyAsync(dst.data(), impl_->d_logits, dst.size() * sizeof(float),
                                 hipMemcpyDeviceToHost, impl_->stream));
        C3_HIP_CK(hipStreamSynchronize(impl_->stream));
        return;
    }

    const std::size_t half_elems = impl_->tp.local_vocab;
    const std::size_t half_bytes = half_elems * sizeof(float);
    impl_->options.exchange_bytes(impl_->d_logits, impl_->d_logits_peer, half_bytes,
                                  static_cast<void*>(impl_->stream), impl_->config.layers,
                                  hip_detail::kExchangeTagLogits);
    const float* low_dev = (impl_->tp.rank == 0U) ? impl_->d_logits : impl_->d_logits_peer;
    const float* high_dev = (impl_->tp.rank == 0U) ? impl_->d_logits_peer : impl_->d_logits;
    C3_HIP_CK(hipMemcpyAsync(dst.data(), low_dev, half_bytes, hipMemcpyDeviceToHost, impl_->stream));
    C3_HIP_CK(hipMemcpyAsync(dst.data() + half_elems, high_dev, half_bytes, hipMemcpyDeviceToHost, impl_->stream));
    C3_HIP_CK(hipStreamSynchronize(impl_->stream));
}

std::size_t HipEngine::state_row_bytes(std::uint32_t layer, std::uint32_t row_begin,
                                       std::uint32_t row_end) const {
    if (layer >= impl_->config.layers) {
        throw std::out_of_range("nemotron_cascade3 HIP: state_row_bytes layer out of range");
    }
    if (row_begin >= row_end || row_end > impl_->options.max_positions) {
        throw std::invalid_argument("nemotron_cascade3 HIP: state_row_bytes invalid row range");
    }
    const auto& ld = impl_->layers[layer];
    switch (ld.kind) {
    case LayerKind::mamba2: {
        const std::size_t ssm_bytes =
            static_cast<std::size_t>(impl_->tp.mamba_local.ssm_state_elements()) * sizeof(float);
        const std::size_t conv_bytes =
            static_cast<std::size_t>(impl_->tp.mamba_local.conv_state_elements()) * sizeof(float);
        return ssm_bytes + conv_bytes;
    }
    case LayerKind::attention: {
        const std::size_t row_elems =
            static_cast<std::size_t>(impl_->tp.local_kv_heads) * impl_->config.head_dim;
        return 2U * static_cast<std::size_t>(row_end - row_begin) * row_elems * sizeof(std::uint16_t);
    }
    case LayerKind::moe:
        return 0U;
    }
    return 0U;
}

void HipEngine::export_state_rows(std::uint32_t layer, std::uint32_t row_begin, std::uint32_t row_end,
                                  void* host) const {
    const std::size_t need = state_row_bytes(layer, row_begin, row_end);
    if (need == 0U) return;
    if (host == nullptr) {
        throw std::invalid_argument("nemotron_cascade3 HIP: export_state_rows null host buffer");
    }
    C3_HIP_CK(hipSetDevice(impl_->options.device_index));
    auto* out = static_cast<std::byte*>(host);
    const auto copy = [&](const void* src, std::size_t bytes) {
        if (bytes == 0U) return;
        C3_HIP_CK(hipMemcpyAsync(out, src, bytes, hipMemcpyDeviceToHost, impl_->stream));
        out += bytes;
    };
    const auto& ld = impl_->layers[layer];
    if (ld.kind == LayerKind::mamba2) {
        const std::size_t ssm_bytes =
            static_cast<std::size_t>(impl_->tp.mamba_local.ssm_state_elements()) * sizeof(float);
        const std::size_t conv_bytes =
            static_cast<std::size_t>(impl_->tp.mamba_local.conv_state_elements()) * sizeof(float);
        copy(impl_->mamba_ssm_states[ld.kind_index], ssm_bytes);
        copy(impl_->mamba_conv_states[ld.kind_index], conv_bytes);
    } else if (ld.kind == LayerKind::attention) {
        const std::size_t row_elems =
            static_cast<std::size_t>(impl_->tp.local_kv_heads) * impl_->config.head_dim;
        const std::size_t off = static_cast<std::size_t>(row_begin) * row_elems;
        const std::size_t plane_bytes =
            static_cast<std::size_t>(row_end - row_begin) * row_elems * sizeof(std::uint16_t);
        copy(impl_->attn_k_caches[ld.kind_index] + off, plane_bytes);
        copy(impl_->attn_v_caches[ld.kind_index] + off, plane_bytes);
    }
    C3_HIP_CK(hipStreamSynchronize(impl_->stream));
}

void HipEngine::import_state_rows(std::uint32_t layer, std::uint32_t row_begin, std::uint32_t row_end,
                                  const void* host) {
    const std::size_t need = state_row_bytes(layer, row_begin, row_end);
    if (need == 0U) return;
    if (host == nullptr) {
        throw std::invalid_argument("nemotron_cascade3 HIP: import_state_rows null host buffer");
    }
    C3_HIP_CK(hipSetDevice(impl_->options.device_index));
    const auto* in = static_cast<const std::byte*>(host);
    const auto copy = [&](void* dst, std::size_t bytes) {
        if (bytes == 0U) return;
        C3_HIP_CK(hipMemcpyAsync(dst, in, bytes, hipMemcpyHostToDevice, impl_->stream));
        in += bytes;
    };
    const auto& ld = impl_->layers[layer];
    if (ld.kind == LayerKind::mamba2) {
        const std::size_t ssm_bytes =
            static_cast<std::size_t>(impl_->tp.mamba_local.ssm_state_elements()) * sizeof(float);
        const std::size_t conv_bytes =
            static_cast<std::size_t>(impl_->tp.mamba_local.conv_state_elements()) * sizeof(float);
        copy(impl_->mamba_ssm_states[ld.kind_index], ssm_bytes);
        copy(impl_->mamba_conv_states[ld.kind_index], conv_bytes);
    } else if (ld.kind == LayerKind::attention) {
        const std::size_t row_elems =
            static_cast<std::size_t>(impl_->tp.local_kv_heads) * impl_->config.head_dim;
        const std::size_t off = static_cast<std::size_t>(row_begin) * row_elems;
        const std::size_t plane_bytes =
            static_cast<std::size_t>(row_end - row_begin) * row_elems * sizeof(std::uint16_t);
        copy(impl_->attn_k_caches[ld.kind_index] + off, plane_bytes);
        copy(impl_->attn_v_caches[ld.kind_index] + off, plane_bytes);
    }
    C3_HIP_CK(hipStreamSynchronize(impl_->stream));
}

bool HipEngine::has_full_weights() const noexcept {
    return impl_->tp.world_size == 1U;
}

void HipEngine::set_use_hip_graph(bool enabled) {
    if (impl_->tp.world_size == 1U) impl_->options.use_hip_graph = enabled;
    else impl_->options.use_tp2_graph = enabled;
    if (!enabled) {
        hip_detail::invalidate_decode_graph(*impl_);
    }
}

const Config& HipEngine::config() const noexcept { return impl_->config; }
const HipEngineStats& HipEngine::stats() const noexcept { return impl_->stats; }
std::uint32_t HipEngine::position() const noexcept { return impl_->position; }
bool HipEngine::using_hip_graph() const noexcept {
    return (impl_->tp.world_size == 1U) ? impl_->options.use_hip_graph : impl_->options.use_tp2_graph;
}
std::uint32_t HipEngine::world_size() const noexcept { return impl_->tp.world_size; }
std::uint32_t HipEngine::rank() const noexcept { return impl_->tp.rank; }

}  // namespace strix::nemotron_cascade3
