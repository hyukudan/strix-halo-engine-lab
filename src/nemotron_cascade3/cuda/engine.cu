#include "engine_internal.cuh"

#include "cuda/core/moe_grouped_csr.cuh"
#include "strix/serve/json.hpp"
#include "strix/weight/admission.hpp"
#include "strix/weight/formats/scalar_float.hpp"
#include "strix/weight/nemotron_h_adapter.hpp"
#include "strix/weight/source.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace strix::nemotron_cascade3 {

using detail::AttentionLayerDevice;
using detail::GemvEpilogue;
using detail::LayerDevice;
using detail::MambaLayerDevice;
using detail::MoeLayerDevice;

namespace {

// ============================================================================
// Shared CUDA kernels (embedding, RMSNorm, FP32->BF16, BF16 GEMV, argmax, router top-K)
// ============================================================================

__global__ void embedding_lookup_batch_kernel(const __nv_bfloat16* __restrict__ table,
                                              const std::uint32_t* __restrict__ token_ids,
                                              std::uint32_t rows, std::uint32_t hidden,
                                              float* __restrict__ out) {
    const std::uint32_t row = blockIdx.y;
    if (row >= rows) return;
    const std::uint32_t tok = token_ids[row];
    const __nv_bfloat16* src = table + static_cast<std::size_t>(tok) * hidden;
    float* dst = out + static_cast<std::size_t>(row) * hidden;
    for (std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden; i += gridDim.x * blockDim.x) {
        dst[i] = __bfloat162float(src[i]);
    }
}

__global__ void rmsnorm_bf16_gain_kernel(const float* __restrict__ x,
                                         const __nv_bfloat16* __restrict__ gain,
                                         float eps, std::uint32_t rows, std::uint32_t hidden,
                                         float* __restrict__ out_f32,
                                         __nv_bfloat16* __restrict__ out_bf16) {
    const std::uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + static_cast<std::size_t>(row) * hidden;
    float* yr = out_f32 + static_cast<std::size_t>(row) * hidden;
    __nv_bfloat16* ybf = out_bf16 ? (out_bf16 + static_cast<std::size_t>(row) * hidden) : nullptr;

    float sum_sq = 0.0f;
    for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = xr[i];
        sum_sq += v * v;
    }
    sum_sq = detail::c3_warp_sum(sum_sq);

    __shared__ float warp_sums[8];
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    if (lane == 0U) warp_sums[warp] = sum_sq;
    __syncthreads();

    __shared__ float inv_rms_shared;
    if (threadIdx.x == 0U) {
        float total = 0.0f;
        const std::uint32_t nwarps = blockDim.x >> 5U;
        for (std::uint32_t w = 0U; w < nwarps; ++w) total += warp_sums[w];
        inv_rms_shared = rsqrtf(total / static_cast<float>(hidden) + eps);
    }
    __syncthreads();

    const float inv_rms = inv_rms_shared;
    for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = xr[i] * inv_rms * __bfloat162float(gain[i]);
        yr[i] = v;
        if (ybf != nullptr) ybf[i] = __float2bfloat16_rn(v);
    }
}

// Vectorized C=1 RMSNorm emitting both FP32 (for FP32 router) and FP16 (for fast half2 GEMVs) in 1 pass.
__global__ void rmsnorm_bf16_gain_c1_f16_kernel(const float* __restrict__ x,
                                                const __nv_bfloat16* __restrict__ gain,
                                                float eps, std::uint32_t hidden,
                                                float* __restrict__ out_f32,
                                                __half* __restrict__ out_f16) {
    float sum_sq = 0.0f;
    const bool vec4 = ((hidden & 3U) == 0U);
    if (vec4) {
        const std::uint32_t chunks = hidden >> 2U;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (std::uint32_t c = threadIdx.x; c < chunks; c += blockDim.x) {
            const float4 v = x4[c];
            sum_sq = fmaf(v.x, v.x, sum_sq);
            sum_sq = fmaf(v.y, v.y, sum_sq);
            sum_sq = fmaf(v.z, v.z, sum_sq);
            sum_sq = fmaf(v.w, v.w, sum_sq);
        }
    } else {
        for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
            const float v = x[i];
            sum_sq = fmaf(v, v, sum_sq);
        }
    }
    sum_sq = detail::c3_warp_sum(sum_sq);

    __shared__ float warp_sums[8];
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    if (lane == 0U) warp_sums[warp] = sum_sq;
    __syncthreads();

    __shared__ float inv_rms_shared;
    if (threadIdx.x == 0U) {
        float total = 0.0f;
        const std::uint32_t nwarps = blockDim.x >> 5U;
        for (std::uint32_t w = 0U; w < nwarps; ++w) total += warp_sums[w];
        inv_rms_shared = rsqrtf(total / static_cast<float>(hidden) + eps);
    }
    __syncthreads();

    const float inv_rms = inv_rms_shared;
    if (vec4) {
        const std::uint32_t chunks = hidden >> 2U;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const uint2* g4 = reinterpret_cast<const uint2*>(gain);
        float4* y4 = reinterpret_cast<float4*>(out_f32);
        uint2* h4 = reinterpret_cast<uint2*>(out_f16);
        for (std::uint32_t c = threadIdx.x; c < chunks; c += blockDim.x) {
            const float4 xv = x4[c];
            const uint2 gv = g4[c];
            const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.x));
            const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.y));
            const float4 yv = make_float4(xv.x * inv_rms * g0.x, xv.y * inv_rms * g0.y,
                                          xv.z * inv_rms * g1.x, xv.w * inv_rms * g1.y);
            if (y4 != nullptr) y4[c] = yv;
            const __half2 h0 = __floats2half2_rn(yv.x, yv.y);
            const __half2 h1 = __floats2half2_rn(yv.z, yv.w);
            h4[c] = make_uint2(*reinterpret_cast<const unsigned*>(&h0),
                               *reinterpret_cast<const unsigned*>(&h1));
        }
    } else {
        for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
            const float v = x[i] * inv_rms * __bfloat162float(gain[i]);
            if (out_f32 != nullptr) out_f32[i] = v;
            out_f16[i] = __float2half_rn(v);
        }
    }
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                   std::size_t count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < count; i += stride) {
        dst[i] = __float2bfloat16_rn(src[i]);
    }
}

// Vectorized BF16 GEMV: 4 warps/block (128 threads), 1 output row per warp.
// Uses 16B coalesced uint4 loads of W (8 BF16 elements/lane = 256 elements/warp step).
template <GemvEpilogue Epilogue>
__global__ void bf16_gemv_vec8_kernel(const __nv_bfloat16* __restrict__ weight,
                                      const float* __restrict__ x,
                                      float* __restrict__ y,
                                      std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t row = blockIdx.x * 4U + warp;
    if (row >= out_dim) return;

    const __nv_bfloat16* w_row = weight + static_cast<std::size_t>(row) * in_dim;
    const std::uint32_t chunks = in_dim >> 3U;  // in_dim / 8
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (std::uint32_t c = lane; c < chunks; c += 32U) {
        const uint4 wq = __ldg(w_vec + c);
        const float4 x0 = x_vec[c * 2U + 0U];
        const float4 x1 = x_vec[c * 2U + 1U];

        const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&wq.x);
        const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&wq.y);
        const __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(&wq.z);
        const __nv_bfloat162 p3 = *reinterpret_cast<const __nv_bfloat162*>(&wq.w);

        const float2 f0 = __bfloat1622float2(p0);
        const float2 f1 = __bfloat1622float2(p1);
        const float2 f2 = __bfloat1622float2(p2);
        const float2 f3 = __bfloat1622float2(p3);

        acc = fmaf(f0.x, x0.x, acc);
        acc = fmaf(f0.y, x0.y, acc);
        acc = fmaf(f1.x, x0.z, acc);
        acc = fmaf(f1.y, x0.w, acc);
        acc = fmaf(f2.x, x1.x, acc);
        acc = fmaf(f2.y, x1.y, acc);
        acc = fmaf(f3.x, x1.z, acc);
        acc = fmaf(f3.y, x1.w, acc);
    }

    acc = detail::c3_warp_sum(acc);
    if (lane == 0U) {
        if constexpr (Epilogue == GemvEpilogue::add_inplace) {
            y[row] += acc;
        } else if constexpr (Epilogue == GemvEpilogue::relu2) {
            y[row] = detail::c3_relu2(acc);
        } else {
            y[row] = acc;
        }
    }
}

// Scalar fallback GEMV for unaligned or non-multiple-of-8 micro-shape fixtures.
template <GemvEpilogue Epilogue>
__global__ void bf16_gemv_scalar_kernel(const __nv_bfloat16* __restrict__ weight,
                                        const float* __restrict__ x,
                                        float* __restrict__ y,
                                        std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t row = blockIdx.x * 4U + warp;
    if (row >= out_dim) return;

    const __nv_bfloat16* w_row = weight + static_cast<std::size_t>(row) * in_dim;
    float acc = 0.0f;
    for (std::uint32_t k = lane; k < in_dim; k += 32U) {
        acc = fmaf(__bfloat162float(w_row[k]), x[k], acc);
    }
    acc = detail::c3_warp_sum(acc);
    if (lane == 0U) {
        if constexpr (Epilogue == GemvEpilogue::add_inplace) {
            y[row] += acc;
        } else if constexpr (Epilogue == GemvEpilogue::relu2) {
            y[row] = detail::c3_relu2(acc);
        } else {
            y[row] = acc;
        }
    }
}

__global__ void argmax_stage1_kernel(const float* __restrict__ logits, std::uint32_t vocab,
                                     float* __restrict__ partial_vals,
                                     std::uint32_t* __restrict__ partial_ids) {
    float best_v = detail::c3_neg_inf();
    std::uint32_t best_i = 0xFFFFFFFFU;

    const std::uint32_t stride = gridDim.x * blockDim.x;
    for (std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab; i += stride) {
        const float v = logits[i];
        if (isfinite(v) && (v > best_v || (v == best_v && i < best_i))) {
            best_v = v;
            best_i = i;
        }
    }

    // Warp reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffU, best_v, offset);
        const std::uint32_t oi = __shfl_xor_sync(0xffffffffU, best_i, offset);
        if (oi != 0xFFFFFFFFU && (best_i == 0xFFFFFFFFU || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float s_vals[8];
    __shared__ std::uint32_t s_ids[8];
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    if (lane == 0U) {
        s_vals[warp] = best_v;
        s_ids[warp] = best_i;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float bv = detail::c3_neg_inf();
        std::uint32_t bi = 0xFFFFFFFFU;
        const std::uint32_t nwarps = blockDim.x >> 5U;
        for (std::uint32_t w = 0U; w < nwarps; ++w) {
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

__global__ void argmax_stage2_kernel(const float* __restrict__ partial_vals,
                                     const std::uint32_t* __restrict__ partial_ids,
                                     std::uint32_t n_blocks, std::uint32_t* __restrict__ out_id) {
    if (threadIdx.x != 0U) return;
    float bv = detail::c3_neg_inf();
    std::uint32_t bi = 0xFFFFFFFFU;
    for (std::uint32_t b = 0U; b < n_blocks; ++b) {
        const float ov = partial_vals[b];
        const std::uint32_t oi = partial_ids[b];
        if (oi != 0xFFFFFFFFU && (bi == 0xFFFFFFFFU || ov > bv || (ov == bv && oi < bi))) {
            bv = ov;
            bi = oi;
        }
    }
    out_id[0] = bi;
}

// Device-side NemotronHTopkRouter selection matching reference_cpu.cpp::moe_route_token.
// 1 block (128 threads) per token row; supports n_experts <= 512, top_k <= 16.
__global__ void moe_router_topk_from_logits_kernel(const float* __restrict__ router_logits,
                                                   const float* __restrict__ router_bias,
                                                   std::uint32_t rows, std::uint32_t n_experts,
                                                   std::uint32_t top_k, std::uint32_t n_group,
                                                   std::uint32_t topk_group, bool norm_topk_prob,
                                                   float routed_scaling_factor,
                                                   std::uint32_t* __restrict__ out_ids,
                                                   float* __restrict__ out_weights) {
    const std::uint32_t row = blockIdx.x;
    if (row >= rows) return;

    __shared__ float s_scores[512];
    __shared__ float s_choice[512];

    const float* l_row = router_logits + static_cast<std::size_t>(row) * n_experts;
    for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
        const float sc = detail::c3_sigmoid(l_row[e]);
        s_scores[e] = sc;
        s_choice[e] = sc + router_bias[e];
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        // Optional group top-2 masking when topk_group < n_group (no-op for Cascade-3 where 1 == 1).
        if (topk_group < n_group && n_group > 1U) {
            const std::uint32_t epg = n_experts / n_group;
            float g_scores[64];
            bool keep_group[64];
            for (std::uint32_t g = 0U; g < n_group; ++g) {
                float t1 = detail::c3_neg_inf(), t2 = detail::c3_neg_inf();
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
                float best_v = detail::c3_neg_inf();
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

        // Select top_k by biased s_choice with deterministic lower-index tie-break.
        std::uint32_t* ids_dst = out_ids + static_cast<std::size_t>(row) * top_k;
        float* w_dst = out_weights + static_cast<std::size_t>(row) * top_k;
        float sum_w = 0.0f;
        for (std::uint32_t k = 0U; k < top_k; ++k) {
            float best_v = detail::c3_neg_inf();
            std::uint32_t best_e = 0U;
            for (std::uint32_t e = 0U; e < n_experts; ++e) {
                const float v = s_choice[e];
                if (v > best_v) {
                    best_v = v;
                    best_e = e;
                }
            }
            ids_dst[k] = best_e;
            s_choice[best_e] = detail::c3_neg_inf();  // mark selected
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
// Host conversion & JSON config helpers
// ============================================================================

inline float bf16_bits_to_f32(std::uint16_t bits) noexcept {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16U;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float fp16_bits_to_f32(std::uint16_t bits) noexcept {
    const std::uint32_t sign = (bits >> 15U) & 1U;
    const std::uint32_t exp = (bits >> 10U) & 0x1FU;
    const std::uint32_t mant = bits & 0x3FFU;
    std::uint32_t u = 0U;
    if (exp == 0U) {
        if (mant == 0U) {
            u = sign << 31U;
        } else {
            std::uint32_t m = mant;
            std::uint32_t e = 127U - 14U;
            while ((m & 0x400U) == 0U) {
                m <<= 1U;
                --e;
            }
            m &= 0x3FFU;
            u = (sign << 31U) | (e << 23U) | (m << 13U);
        }
    } else if (exp == 31U) {
        u = (sign << 31U) | 0x7F800000U | (mant << 13U);
    } else {
        u = (sign << 31U) | ((exp + 112U) << 23U) | (mant << 13U);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

std::vector<float> decode_wire_to_f32(std::span<const std::byte> bytes, std::string_view wire_dtype,
                                      std::size_t expected_elems) {
    std::vector<float> out(expected_elems);
    if (wire_dtype == "F32") {
        if (bytes.size() != expected_elems * 4U)
            throw std::runtime_error("nemotron_cascade3: F32 byte size mismatch");
        std::memcpy(out.data(), bytes.data(), bytes.size());
    } else if (wire_dtype == "BF16") {
        if (bytes.size() != expected_elems * 2U)
            throw std::runtime_error("nemotron_cascade3: BF16 byte size mismatch");
        const auto* src = reinterpret_cast<const std::uint16_t*>(bytes.data());
        for (std::size_t i = 0; i < expected_elems; ++i) out[i] = bf16_bits_to_f32(src[i]);
    } else if (wire_dtype == "F16") {
        if (bytes.size() != expected_elems * 2U)
            throw std::runtime_error("nemotron_cascade3: F16 byte size mismatch");
        const auto* src = reinterpret_cast<const std::uint16_t*>(bytes.data());
        for (std::size_t i = 0; i < expected_elems; ++i) out[i] = fp16_bits_to_f32(src[i]);
    } else {
        throw std::runtime_error("nemotron_cascade3: unsupported safetensors dtype " + std::string(wire_dtype));
    }
    return out;
}

void upload_bf16_from_wire(const void* dst_dev, std::span<const std::byte> bytes, std::string_view wire_dtype,
                           std::size_t expected_elems, cudaStream_t stream) {
    if (wire_dtype == "BF16") {
        if (bytes.size() != expected_elems * 2U)
            throw std::runtime_error("nemotron_cascade3: BF16 matrix byte size mismatch");
        C3_CK(cudaMemcpyAsync(const_cast<void*>(dst_dev), bytes.data(), bytes.size(), cudaMemcpyHostToDevice, stream));
        C3_CK(cudaStreamSynchronize(stream));
        return;
    }
    const auto f32 = decode_wire_to_f32(bytes, wire_dtype, expected_elems);
    std::vector<std::uint16_t> bf(expected_elems);
    for (std::size_t i = 0; i < expected_elems; ++i) {
        bf[i] = weight::scalar_float::bf16_encode(f32[i]);
    }
    C3_CK(cudaMemcpyAsync(const_cast<void*>(dst_dev), bf.data(), bf.size() * 2U, cudaMemcpyHostToDevice, stream));
    C3_CK(cudaStreamSynchronize(stream));
}

void upload_bf16_from_f32(void* dst_dev, std::span<const float> src, cudaStream_t stream) {
    std::vector<std::uint16_t> bf(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        bf[i] = weight::scalar_float::bf16_encode(src[i]);
    }
    C3_CK(cudaMemcpyAsync(dst_dev, bf.data(), bf.size() * 2U, cudaMemcpyHostToDevice, stream));
    C3_CK(cudaStreamSynchronize(stream));
}

void upload_f32(void* dst_dev, std::span<const float> src, cudaStream_t stream) {
    C3_CK(cudaMemcpyAsync(dst_dev, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    C3_CK(cudaStreamSynchronize(stream));
}

struct DeviceStagingGuard {
    __nv_bfloat16* ptr = nullptr;
    std::size_t cap_elems = 0U;
    explicit DeviceStagingGuard(std::size_t elems) : cap_elems(elems) {
        if (elems > 0U) {
            C3_CK(cudaMalloc(&ptr, elems * sizeof(__nv_bfloat16)));
        }
    }
    ~DeviceStagingGuard() noexcept {
        if (ptr != nullptr) (void)cudaFree(ptr);
    }
    DeviceStagingGuard(const DeviceStagingGuard&) = delete;
    DeviceStagingGuard& operator=(const DeviceStagingGuard&) = delete;
};

void quantize_bf16_staging_into_linear(const detail::LinearWeight& dst,
                                       const __nv_bfloat16* src_bf16_dev,
                                       std::size_t row_offset, std::uint32_t rows, std::uint32_t cols,
                                       cudaStream_t stream) {
    if (dst.quant == WeightQuant::fp8) {
        C3_CK(detail::launch_quantize_bf16_to_fp8(
            src_bf16_dev,
            dst.fp8.data + row_offset * cols,
            dst.fp8.row_scale + row_offset,
            rows, cols, stream));
    } else if (dst.quant == WeightQuant::nvfp4) {
        C3_CK(detail::launch_quantize_bf16_to_nvfp4(
            src_bf16_dev,
            dst.nvfp4.data + row_offset * (cols >> 1U),
            dst.nvfp4.scales + row_offset * (cols >> 4U),
            dst.nvfp4.row_scale + row_offset,
            rows, cols, stream));
    }
    C3_CK(cudaStreamSynchronize(stream));
}

void upload_linear_from_wire(const detail::LinearWeight& dst, std::size_t row_offset,
                             std::size_t rows, std::size_t cols,
                             std::span<const std::byte> bytes, std::string_view wire_dtype,
                             const DeviceStagingGuard& staging, cudaStream_t stream) {
    if (dst.quant == WeightQuant::bf16) {
        upload_bf16_from_wire(dst.bf16 + row_offset * cols, bytes, wire_dtype, rows * cols, stream);
        return;
    }
    const std::size_t max_chunk_rows = std::max<std::size_t>(1U, staging.cap_elems / cols);
    if (wire_dtype == "BF16") {
        if (bytes.size() != rows * cols * 2U) {
            throw std::runtime_error("nemotron_cascade3: BF16 matrix byte size mismatch");
        }
        std::size_t done = 0U;
        while (done < rows) {
            const std::size_t cur = std::min(max_chunk_rows, rows - done);
            const std::size_t byte_off = done * cols * 2U;
            const std::size_t byte_len = cur * cols * 2U;
            C3_CK(cudaMemcpyAsync(staging.ptr, bytes.data() + byte_off, byte_len, cudaMemcpyHostToDevice, stream));
            quantize_bf16_staging_into_linear(dst, staging.ptr, row_offset + done,
                                              static_cast<std::uint32_t>(cur),
                                              static_cast<std::uint32_t>(cols), stream);
            done += cur;
        }
        return;
    }
    const auto f32 = decode_wire_to_f32(bytes, wire_dtype, rows * cols);
    std::vector<std::uint16_t> bf(rows * cols);
    for (std::size_t i = 0U; i < bf.size(); ++i) {
        bf[i] = weight::scalar_float::bf16_encode(f32[i]);
    }
    std::size_t done = 0U;
    while (done < rows) {
        const std::size_t cur = std::min(max_chunk_rows, rows - done);
        C3_CK(cudaMemcpyAsync(staging.ptr, bf.data() + done * cols, cur * cols * 2U, cudaMemcpyHostToDevice, stream));
        quantize_bf16_staging_into_linear(dst, staging.ptr, row_offset + done,
                                          static_cast<std::uint32_t>(cur),
                                          static_cast<std::uint32_t>(cols), stream);
        done += cur;
    }
}

void upload_linear_from_f32(const detail::LinearWeight& dst, std::size_t row_offset,
                            std::size_t rows, std::size_t cols,
                            std::span<const float> src,
                            const DeviceStagingGuard& staging, cudaStream_t stream) {
    if (dst.quant == WeightQuant::bf16) {
        upload_bf16_from_f32(dst.bf16 + row_offset * cols, src, stream);
        return;
    }
    std::vector<std::uint16_t> bf(src.size());
    for (std::size_t i = 0U; i < src.size(); ++i) {
        bf[i] = weight::scalar_float::bf16_encode(src[i]);
    }
    const std::size_t max_chunk_rows = std::max<std::size_t>(1U, staging.cap_elems / cols);
    std::size_t done = 0U;
    while (done < rows) {
        const std::size_t cur = std::min(max_chunk_rows, rows - done);
        C3_CK(cudaMemcpyAsync(staging.ptr, bf.data() + done * cols, cur * cols * 2U, cudaMemcpyHostToDevice, stream));
        quantize_bf16_staging_into_linear(dst, staging.ptr, row_offset + done,
                                          static_cast<std::uint32_t>(cur),
                                          static_cast<std::uint32_t>(cols), stream);
        done += cur;
    }
}

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("nemotron_cascade3: cannot open " + path.string());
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

void allocate_engine_storage(CudaEngine::Impl& impl) {
    const Config& c = impl.config;
    validate_config(c);
    const auto pat = c.pattern();

    C3_CK(cudaSetDevice(impl.options.device_index));
    cudaDeviceProp prop{};
    C3_CK(cudaGetDeviceProperties(&prop, impl.options.device_index));
    impl.stats.device_name = prop.name;
    impl.stats.sm_major = prop.major;
    impl.stats.sm_minor = prop.minor;

    C3_CK(cudaStreamCreateWithFlags(&impl.stream, cudaStreamNonBlocking));
    C3_CUBLAS(cublasCreate(&impl.cublas));
    C3_CUBLAS(cublasSetStream(impl.cublas, impl.stream));

    // Configure Mamba-2 kernel parameters (A precomputed as -exp(A_log), so a_is_log = false).
    impl.mamba_params.num_heads = c.mamba_num_heads;
    impl.mamba_params.head_dim = c.mamba_head_dim;
    impl.mamba_params.state_size = c.ssm_state_size;
    impl.mamba_params.n_groups = c.n_groups;
    impl.mamba_params.conv_kernel = c.conv_kernel;
    impl.mamba_params.conv_state_taps = c.conv_kernel > 0U ? (c.conv_kernel - 1U) : 0U;
    impl.mamba_params.chunk_size = c.chunk_size;
    impl.mamba_params.in_proj_stride = c.mamba_in_proj_width();
    impl.mamba_params.rms_eps = c.rms_eps;
    impl.mamba_params.time_step_limit_min = 0.0f;
    impl.mamba_params.time_step_limit_max = std::numeric_limits<float>::infinity();
    impl.mamba_params.conv_bias = c.conv_bias;
    impl.mamba_params.norm_before_gate = c.norm_before_gate;
    impl.mamba_params.a_is_log = false;

    const std::size_t H = c.hidden;
    const std::size_t V = c.vocab;
    const std::size_t d_inner = c.mamba_d_inner();
    const std::size_t conv_ch = c.mamba_conv_channels();
    const std::size_t in_proj_w = c.mamba_in_proj_width();
    const std::size_t q_w = c.attn_q_width();
    const std::size_t kv_w = c.attn_kv_width();
    const std::size_t qkv_w = q_w + 2U * kv_w;

    const WeightQuant body_q = impl.options.quant;
    const WeightQuant lm_q = resolve_lm_head_quant(body_q, impl.options.lm_head_quant);
    impl.stats.quant = body_q;
    impl.stats.lm_head_quant = lm_q;

    if (body_q == WeightQuant::nvfp4 || lm_q == WeightQuant::nvfp4) {
        if ((H & 31U) != 0U || (d_inner & 31U) != 0U || (q_w & 31U) != 0U ||
            (c.moe_intermediate_size & 31U) != 0U ||
            (c.n_shared_experts > 0U && (c.shared_intermediate_size & 31U) != 0U)) {
            throw std::invalid_argument("nemotron_cascade3: NVFP4 requires matrix inner dimensions to be multiples of 32");
        }
    } else if (body_q == WeightQuant::fp8 || lm_q == WeightQuant::fp8) {
        if ((H & 15U) != 0U || (d_inner & 15U) != 0U || (q_w & 15U) != 0U ||
            (c.moe_intermediate_size & 15U) != 0U ||
            (c.n_shared_experts > 0U && (c.shared_intermediate_size & 15U) != 0U)) {
            throw std::invalid_argument("nemotron_cascade3: FP8 requires matrix inner dimensions to be multiples of 16");
        }
    }

    std::uint64_t weight_bytes = 0ULL;
    auto alloc_w_bf16 = [&](std::size_t elems) -> __nv_bfloat16* {
        weight_bytes += elems * sizeof(__nv_bfloat16);
        return impl.alloc_device_typed<__nv_bfloat16>(elems);
    };
    auto alloc_w_f32 = [&](std::size_t elems) -> float* {
        weight_bytes += elems * sizeof(float);
        return impl.alloc_device_typed<float>(elems);
    };
    auto alloc_w_u8 = [&](std::size_t bytes) -> std::uint8_t* {
        weight_bytes += bytes;
        return impl.alloc_device_typed<std::uint8_t>(bytes);
    };
    auto alloc_linear = [&](std::size_t rows, std::size_t cols, WeightQuant q) -> detail::LinearWeight {
        detail::LinearWeight lw{};
        lw.quant = q;
        if (q == WeightQuant::bf16) {
            lw.bf16 = alloc_w_bf16(rows * cols);
        } else if (q == WeightQuant::fp8) {
            lw.fp8.data = alloc_w_u8(rows * cols);
            lw.fp8.row_scale = alloc_w_f32(rows);
        } else {
            lw.nvfp4.data = alloc_w_u8(rows * (cols >> 1U));
            lw.nvfp4.scales = alloc_w_u8(rows * (cols >> 4U));
            lw.nvfp4.row_scale = alloc_w_f32(rows);
        }
        return lw;
    };

    // Global weights
    impl.embeddings = alloc_w_bf16(V * H);
    impl.norm_f = alloc_w_bf16(H);
    if (c.tie_word_embeddings && lm_q == WeightQuant::bf16) {
        impl.lm_head = impl.embeddings;
        impl.lm_head_w.quant = WeightQuant::bf16;
        impl.lm_head_w.bf16 = impl.embeddings;
        impl.lm_head_owned = false;
    } else {
        impl.lm_head_w = alloc_linear(V, H, lm_q);
        impl.lm_head = impl.lm_head_w.bf16;
        impl.lm_head_owned = true;
    }

    // Per-layer weights
    impl.layers.resize(c.layers);
    std::uint32_t m_idx = 0U, a_idx = 0U, e_idx = 0U;
    for (std::uint32_t l = 0U; l < c.layers; ++l) {
        LayerDevice& ld = impl.layers[l];
        ld.kind = pat.kinds[l];
        ld.norm_weight = alloc_w_bf16(H);
        switch (ld.kind) {
        case LayerKind::mamba2:
            ld.kind_index = m_idx++;
            ld.mamba.in_proj_w = alloc_linear(in_proj_w, H, body_q);
            ld.mamba.out_proj_w = alloc_linear(H, d_inner, body_q);
            ld.mamba.in_proj = ld.mamba.in_proj_w.bf16;
            ld.mamba.out_proj = ld.mamba.out_proj_w.bf16;
            ld.mamba.conv_weight = alloc_w_f32(conv_ch * c.conv_kernel);
            if (c.conv_bias) ld.mamba.conv_bias = alloc_w_f32(conv_ch);
            ld.mamba.dt_bias = alloc_w_f32(c.mamba_num_heads);
            ld.mamba.ssm_a = alloc_w_f32(c.mamba_num_heads);
            ld.mamba.ssm_d = alloc_w_f32(c.mamba_num_heads);
            ld.mamba.norm_weight = alloc_w_f32(d_inner);
            break;
        case LayerKind::attention:
            ld.kind_index = a_idx++;
            ld.attn.qkv_proj_w = alloc_linear(qkv_w, H, body_q);
            ld.attn.o_proj_w = alloc_linear(H, q_w, body_q);
            ld.attn.qkv_proj = ld.attn.qkv_proj_w.bf16;
            ld.attn.o_proj = ld.attn.o_proj_w.bf16;
            break;
        case LayerKind::moe:
            ld.kind_index = e_idx++;
            ld.moe.router_weight = alloc_w_f32(static_cast<std::size_t>(c.n_routed_experts) * H);
            ld.moe.router_bias = alloc_w_f32(c.n_routed_experts);
            if (c.n_shared_experts > 0U) {
                ld.moe.shared_up_w = alloc_linear(c.shared_intermediate_size, H, body_q);
                ld.moe.shared_down_w = alloc_linear(H, c.shared_intermediate_size, body_q);
                ld.moe.shared_up = ld.moe.shared_up_w.bf16;
                ld.moe.shared_down = ld.moe.shared_down_w.bf16;
            }
            ld.moe.experts_up_w =
                alloc_linear(static_cast<std::size_t>(c.n_routed_experts) * c.moe_intermediate_size, H, body_q);
            ld.moe.experts_down_w =
                alloc_linear(static_cast<std::size_t>(c.n_routed_experts) * H, c.moe_intermediate_size, body_q);
            ld.moe.experts_up = ld.moe.experts_up_w.bf16;
            ld.moe.experts_down = ld.moe.experts_down_w.bf16;
            break;
        }
    }
    impl.stats.weight_bytes = weight_bytes;

    // Persistent recurrent & KV states
    std::uint64_t state_bytes = 0ULL;
    const std::size_t ssm_elems = static_cast<std::size_t>(impl.mamba_params.ssm_state_elements());
    const std::size_t conv_elems = static_cast<std::size_t>(impl.mamba_params.conv_state_elements());
    impl.mamba_ssm_states.resize(pat.mamba_count());
    impl.mamba_conv_states.resize(pat.mamba_count());
    for (std::uint32_t m = 0U; m < pat.mamba_count(); ++m) {
        impl.mamba_ssm_states[m] = impl.alloc_device_typed<float>(ssm_elems);
        impl.mamba_conv_states[m] = impl.alloc_device_typed<float>(conv_elems);
        state_bytes += (ssm_elems + conv_elems) * sizeof(float);
    }

    const std::size_t kv_cache_elems =
        static_cast<std::size_t>(impl.options.max_positions) * c.num_key_value_heads * (2U * c.head_dim);
    impl.attn_kv_caches.resize(pat.attention_count());
    for (std::uint32_t a = 0U; a < pat.attention_count(); ++a) {
        impl.attn_kv_caches[a] = impl.alloc_device_typed<__half>(kv_cache_elems);
        state_bytes += kv_cache_elems * sizeof(__half);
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
    auto alloc_ws_bf16 = [&](std::size_t elems) -> __nv_bfloat16* {
        return static_cast<__nv_bfloat16*>(alloc_ws_raw(elems * sizeof(__nv_bfloat16)));
    };
    auto alloc_ws_u32 = [&](std::size_t elems) -> std::uint32_t* {
        return static_cast<std::uint32_t*>(alloc_ws_raw(elems * sizeof(std::uint32_t)));
    };

    impl.d_h = alloc_ws_f32(chunk_sz * H);
    impl.d_normed_f32 = alloc_ws_f32(chunk_sz * H);
    impl.d_normed_bf16 = alloc_ws_bf16(chunk_sz * H);

    if (pat.mamba_count() > 0U) {
        impl.d_mamba_in_proj = alloc_ws_f32(chunk_sz * in_proj_w);
        impl.d_mamba_out_f32 = alloc_ws_f32(chunk_sz * d_inner);
        impl.d_mamba_out_bf16 = alloc_ws_bf16(chunk_sz * d_inner);
        impl.mamba_decode_scratch_bytes = cuda::mamba2::decode_scratch_bytes(impl.mamba_params, 1U);
        impl.d_mamba_decode_scratch = alloc_ws_raw(impl.mamba_decode_scratch_bytes);
        impl.mamba_chunk_ws_bytes = cuda::mamba2::chunk_workspace_bytes(impl.mamba_params, chunk);
        impl.d_mamba_chunk_ws = alloc_ws_raw(impl.mamba_chunk_ws_bytes);
    }

    if (pat.attention_count() > 0U) {
        impl.d_attn_qkv_f32 = alloc_ws_f32(chunk_sz * qkv_w);
        impl.d_attn_q_f32 = alloc_ws_f32(chunk_sz * q_w);
        impl.d_attn_out_bf16 = alloc_ws_bf16(chunk_sz * q_w);
        impl.d_attn_start = alloc_ws_u32(1U);
    }

    if (pat.moe_count() > 0U) {
        impl.d_router_logits = alloc_ws_f32(chunk_sz * c.n_routed_experts);
        impl.d_topk_ids = alloc_ws_u32(chunk_sz * K);
        impl.d_topk_weights = alloc_ws_f32(chunk_sz * K);
        if (c.n_shared_experts > 0U) {
            impl.d_shared_act_f32 = alloc_ws_f32(chunk_sz * c.shared_intermediate_size);
            impl.d_shared_act_bf16 = alloc_ws_bf16(chunk_sz * c.shared_intermediate_size);
        }
        impl.d_routed_decode_act = alloc_ws_f32(K * c.moe_intermediate_size);
        impl.d_sorted_tok_idx = alloc_ws_u32(chunk_sz * K);
        impl.d_tok_to_sorted = alloc_ws_u32(chunk_sz * K);
        impl.moe_csr_ws_bytes =
            cuda::core::moe_grouped_csr::csr_workspace_bytes(chunk, c.num_experts_per_tok, c.n_routed_experts);
        impl.d_moe_csr_ws = alloc_ws_raw(impl.moe_csr_ws_bytes);
        impl.d_moe_gathered_x = alloc_ws_bf16(chunk_sz * K * H);
        impl.d_moe_up_f32 = alloc_ws_f32(chunk_sz * K * c.moe_intermediate_size);
        impl.d_moe_act_bf16 = alloc_ws_bf16(chunk_sz * K * c.moe_intermediate_size);
        impl.d_moe_down_f32 = alloc_ws_f32(chunk_sz * K * H);
    }

    impl.d_logits = alloc_ws_f32(V);
    impl.d_argmax_vals = alloc_ws_f32(256U);
    impl.d_argmax_ids = alloc_ws_u32(256U);
    impl.d_out_token = alloc_ws_u32(1U);
    impl.d_token_ids = alloc_ws_u32(chunk_sz);
    impl.d_decode_pos = alloc_ws_u32(1U);

    // Opt-in quantized prefill scratch & multi-stream cuBLASLt FP8 setup
    if (body_q != WeightQuant::bf16) {
        impl.fp8_lt.init(CudaEngine::Impl::kLtWsPerStream, impl.stream);
        C3_CK(cudaEventCreateWithFlags(&impl.moe_start_ev, cudaEventDisableTiming));
        for (std::uint32_t s = 0U; s < CudaEngine::Impl::kMoeStreams; ++s) {
            C3_CK(cudaStreamCreateWithFlags(&impl.moe_streams[s], cudaStreamNonBlocking));
            C3_CK(cudaEventCreateWithFlags(&impl.moe_done_ev[s], cudaEventDisableTiming));
        }
        impl.d_lt_ws = alloc_ws_raw(CudaEngine::Impl::kMoeStreams * CudaEngine::Impl::kLtWsPerStream);
        impl.d_amax_state = static_cast<detail::Fp8AmaxState*>(alloc_ws_raw(sizeof(detail::Fp8AmaxState)));
        impl.d_normed_amax_state = static_cast<detail::Fp8AmaxState*>(alloc_ws_raw(sizeof(detail::Fp8AmaxState)));
        C3_CK(cudaMemsetAsync(impl.d_amax_state, 0, sizeof(detail::Fp8AmaxState), impl.stream));
        C3_CK(cudaMemsetAsync(impl.d_normed_amax_state, 0, sizeof(detail::Fp8AmaxState), impl.stream));
        impl.d_normed_fp8 = static_cast<std::uint8_t*>(alloc_ws_raw(chunk_sz * H));
        const std::size_t max_dense_w = std::max<std::size_t>({H, d_inner, q_w, c.shared_intermediate_size});
        const std::size_t max_moe_act =
            (pat.moe_count() > 0U) ? (chunk_sz * K * std::max<std::size_t>(H, c.moe_intermediate_size)) : 0U;
        impl.d_act_fp8 = static_cast<std::uint8_t*>(alloc_ws_raw(std::max(chunk_sz * max_dense_w, max_moe_act)));
        impl.d_tmp_proj_f32 = alloc_ws_f32(chunk_sz * H);
        if (pat.moe_count() > 0U) {
            impl.d_sorted_expert_idx = alloc_ws_u32(chunk_sz * K);
        }
        if (body_q == WeightQuant::nvfp4) {
            const std::size_t max_dense_mat = std::max<std::size_t>({
                in_proj_w * H, H * d_inner, qkv_w * H, H * q_w,
                static_cast<std::size_t>(c.shared_intermediate_size) * H,
            });
            impl.d_dequant_fp8_main = static_cast<std::uint8_t*>(alloc_ws_raw(max_dense_mat));
            if (pat.moe_count() > 0U) {
                const std::size_t exp_mat = static_cast<std::size_t>(c.moe_intermediate_size) * H;
                for (std::uint32_t s = 0U; s < CudaEngine::Impl::kMoeStreams; ++s) {
                    impl.d_dequant_fp8_moe[s] = static_cast<std::uint8_t*>(alloc_ws_raw(exp_mat));
                }
            }
        }
        // Fast C=1 decode FP16 activation buffers & lock-free fusion counters
        impl.d_normed_f16 = static_cast<__half*>(alloc_ws_raw(H * sizeof(__half)));
        if (pat.mamba_count() > 0U) {
            impl.d_mamba_out_f16 = static_cast<__half*>(alloc_ws_raw(d_inner * sizeof(__half)));
            impl.d_mamba_group_sq = alloc_ws_f32(std::max<std::size_t>(1U, c.n_groups));
            impl.d_mamba_group_done = alloc_ws_u32(std::max<std::size_t>(1U, c.n_groups));
            C3_CK(cudaMemsetAsync(impl.d_mamba_group_sq, 0, c.n_groups * sizeof(float), impl.stream));
            C3_CK(cudaMemsetAsync(impl.d_mamba_group_done, 0, c.n_groups * sizeof(unsigned), impl.stream));
        }
        if (pat.attention_count() > 0U) {
            impl.d_attn_out_f16 = static_cast<__half*>(alloc_ws_raw(q_w * sizeof(__half)));
        }
        if (pat.moe_count() > 0U) {
            impl.d_routed_decode_act_f16 =
                static_cast<__half*>(alloc_ws_raw(K * c.moe_intermediate_size * sizeof(__half)));
            if (c.n_shared_experts > 0U) {
                impl.d_shared_act_f16 =
                    static_cast<__half*>(alloc_ws_raw(c.shared_intermediate_size * sizeof(__half)));
            }
            impl.d_router_done = alloc_ws_u32(1U);
            C3_CK(cudaMemsetAsync(impl.d_router_done, 0, sizeof(unsigned), impl.stream));
        }
    } else if (lm_q != WeightQuant::bf16) {
        impl.d_normed_f16 = static_cast<__half*>(alloc_ws_raw(H * sizeof(__half)));
    }

    impl.stats.workspace_bytes = ws_bytes;

    // Pinned host buffers
    C3_CK(cudaMallocHost(reinterpret_cast<void**>(&impl.h_pinned_out_token), sizeof(std::uint32_t)));
    if (pat.moe_count() > 0U) {
        const std::size_t tk_bytes = chunk_sz * K * sizeof(std::uint32_t);
        C3_CK(cudaMallocHost(reinterpret_cast<void**>(&impl.h_pinned_topk_ids), tk_bytes));
        C3_CK(cudaMallocHost(reinterpret_cast<void**>(&impl.h_pinned_sorted_tok_idx), tk_bytes));
        C3_CK(cudaMallocHost(reinterpret_cast<void**>(&impl.h_pinned_tok_to_sorted), tk_bytes));
        if (body_q != WeightQuant::bf16) {
            C3_CK(cudaMallocHost(reinterpret_cast<void**>(&impl.h_pinned_sorted_expert_idx), tk_bytes));
        }
    }
}

}  // namespace

// ============================================================================
// Shared launch wrappers (declared in engine_internal.cuh)
// ============================================================================

namespace detail {

cudaError_t launch_embedding_lookup_batch(const __nv_bfloat16* table, const std::uint32_t* token_ids,
                                          std::uint32_t rows, std::uint32_t hidden, float* out,
                                          cudaStream_t stream) {
    if (rows == 0U) return cudaSuccess;
    constexpr std::uint32_t kThreads = 256U;
    const dim3 grid((hidden + kThreads - 1U) / kThreads, rows);
    embedding_lookup_batch_kernel<<<grid, kThreads, 0, stream>>>(table, token_ids, rows, hidden, out);
    return cudaGetLastError();
}

cudaError_t launch_rmsnorm_bf16_gain(const float* x, const __nv_bfloat16* gain, float eps,
                                     std::uint32_t rows, std::uint32_t hidden,
                                     float* out_f32, __nv_bfloat16* out_bf16, cudaStream_t stream) {
    if (rows == 0U) return cudaSuccess;
    constexpr std::uint32_t kThreads = 256U;
    rmsnorm_bf16_gain_kernel<<<rows, kThreads, 0, stream>>>(x, gain, eps, rows, hidden, out_f32, out_bf16);
    return cudaGetLastError();
}

cudaError_t launch_rmsnorm_bf16_gain_c1_f16(const float* x, const __nv_bfloat16* gain, float eps,
                                            std::uint32_t hidden, float* out_f32, __half* out_f16,
                                            cudaStream_t stream) {
    constexpr std::uint32_t kThreads = 256U;
    rmsnorm_bf16_gain_c1_f16_kernel<<<1U, kThreads, 0, stream>>>(x, gain, eps, hidden, out_f32, out_f16);
    return cudaGetLastError();
}

cudaError_t launch_f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t count, cudaStream_t stream) {
    if (count == 0U) return cudaSuccess;
    constexpr std::uint32_t kThreads = 256U;
    const std::uint32_t blocks =
        static_cast<std::uint32_t>(std::min<std::size_t>((count + kThreads - 1U) / kThreads, 65535U));
    f32_to_bf16_kernel<<<blocks, kThreads, 0, stream>>>(src, dst, count);
    return cudaGetLastError();
}

cudaError_t launch_bf16_gemv(const __nv_bfloat16* weight, const float* x, float* y,
                             std::uint32_t out_dim, std::uint32_t in_dim,
                             GemvEpilogue epilogue, cudaStream_t stream) {
    if (out_dim == 0U) return cudaSuccess;
    const std::uint32_t blocks = (out_dim + 3U) / 4U;
    const bool vec_ok = ((in_dim & 7U) == 0U) &&
                        ((reinterpret_cast<std::uintptr_t>(weight) & 15U) == 0U) &&
                        ((reinterpret_cast<std::uintptr_t>(x) & 15U) == 0U);
    if (vec_ok) {
        switch (epilogue) {
        case GemvEpilogue::none:
            bf16_gemv_vec8_kernel<GemvEpilogue::none><<<blocks, 128U, 0, stream>>>(weight, x, y, out_dim, in_dim);
            break;
        case GemvEpilogue::add_inplace:
            bf16_gemv_vec8_kernel<GemvEpilogue::add_inplace>
                <<<blocks, 128U, 0, stream>>>(weight, x, y, out_dim, in_dim);
            break;
        case GemvEpilogue::relu2:
            bf16_gemv_vec8_kernel<GemvEpilogue::relu2><<<blocks, 128U, 0, stream>>>(weight, x, y, out_dim, in_dim);
            break;
        }
    } else {
        switch (epilogue) {
        case GemvEpilogue::none:
            bf16_gemv_scalar_kernel<GemvEpilogue::none><<<blocks, 128U, 0, stream>>>(weight, x, y, out_dim, in_dim);
            break;
        case GemvEpilogue::add_inplace:
            bf16_gemv_scalar_kernel<GemvEpilogue::add_inplace>
                <<<blocks, 128U, 0, stream>>>(weight, x, y, out_dim, in_dim);
            break;
        case GemvEpilogue::relu2:
            bf16_gemv_scalar_kernel<GemvEpilogue::relu2><<<blocks, 128U, 0, stream>>>(weight, x, y, out_dim, in_dim);
            break;
        }
    }
    return cudaGetLastError();
}

cudaError_t launch_argmax_f32(const float* logits, std::uint32_t vocab,
                              float* partial_vals, std::uint32_t* partial_ids,
                              std::uint32_t* out_id, cudaStream_t stream) {
    constexpr std::uint32_t kThreads = 256U;
    const std::uint32_t blocks = std::min<std::uint32_t>(256U, std::max<std::uint32_t>(1U, (vocab + kThreads - 1U) / kThreads));
    argmax_stage1_kernel<<<blocks, kThreads, 0, stream>>>(logits, vocab, partial_vals, partial_ids);
    if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) return err;
    argmax_stage2_kernel<<<1U, 32U, 0, stream>>>(partial_vals, partial_ids, blocks, out_id);
    return cudaGetLastError();
}

cudaError_t launch_moe_router_topk_from_logits(const float* router_logits, const float* router_bias,
                                               std::uint32_t rows, std::uint32_t n_experts,
                                               std::uint32_t top_k, std::uint32_t n_group,
                                               std::uint32_t topk_group, bool norm_topk_prob,
                                               float routed_scaling_factor,
                                               std::uint32_t* out_ids, float* out_weights,
                                               cudaStream_t stream) {
    if (rows == 0U) return cudaSuccess;
    if (n_experts > 512U || top_k > 16U) return cudaErrorInvalidValue;
    moe_router_topk_from_logits_kernel<<<rows, 128U, 0, stream>>>(
        router_logits, router_bias, rows, n_experts, top_k, n_group, topk_group,
        norm_topk_prob, routed_scaling_factor, out_ids, out_weights);
    return cudaGetLastError();
}

void invalidate_decode_graph(CudaEngine::Impl& impl) noexcept {
    if (impl.decode_graph_exec != nullptr) {
        (void)cudaGraphExecDestroy(impl.decode_graph_exec);
        impl.decode_graph_exec = nullptr;
    }
    if (impl.decode_graph != nullptr) {
        (void)cudaGraphDestroy(impl.decode_graph);
        impl.decode_graph = nullptr;
    }
    impl.decode_graph_captured = false;
}

}  // namespace detail

// ============================================================================
// Public Config & CudaEngine API
// ============================================================================

Config config_from_hf_json(const std::filesystem::path& config_json_path) {
    const auto text = read_text_file(config_json_path);
    const auto root = serve::parse_json(text);
    if (!root.is_object()) {
        throw std::invalid_argument("nemotron_cascade3: config.json root is not an object");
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

CudaEngine::CudaEngine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
CudaEngine::~CudaEngine() = default;
CudaEngine::CudaEngine(CudaEngine&&) noexcept = default;
CudaEngine& CudaEngine::operator=(CudaEngine&&) noexcept = default;

std::unique_ptr<CudaEngine> CudaEngine::load_safetensors(const std::filesystem::path& model_dir,
                                                         const CudaEngineOptions& options) {
    namespace fs = std::filesystem;
    const auto t0 = std::chrono::steady_clock::now();

    auto impl = std::make_unique<Impl>();
    impl->options = options;
    impl->config = config_from_hf_json(model_dir / "config.json");
    allocate_engine_storage(*impl);

    // Discover safetensors shard files.
    std::vector<fs::path> shards;
    const fs::path index_path = model_dir / "model.safetensors.index.json";
    if (fs::exists(index_path)) {
        const auto idx_json = serve::parse_json(read_text_file(index_path));
        const auto* wm = idx_json.find("weight_map");
        if (!wm || !wm->is_object()) {
            throw std::runtime_error("nemotron_cascade3: model.safetensors.index.json missing weight_map");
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
        throw std::runtime_error("nemotron_cascade3: no safetensors files found in " + model_dir.string());
    }

    const Config& c = impl->config;
    const std::size_t H = c.hidden;
    const std::size_t V = c.vocab;
    const std::size_t d_inner = c.mamba_d_inner();
    const std::size_t conv_ch = c.mamba_conv_channels();
    const std::size_t in_proj_w = c.mamba_in_proj_width();
    const std::size_t q_w = c.attn_q_width();
    const std::size_t kv_w = c.attn_kv_width();

    std::size_t loaded_tensors = 0U;
    std::vector<std::byte> host_buf;
    const bool need_staging =
        (impl->stats.quant != WeightQuant::bf16) || (impl->stats.lm_head_quant != WeightQuant::bf16);
    const std::size_t staging_elems =
        need_staging ? std::max<std::size_t>({in_proj_w * H, H * d_inner, (q_w + 2U * kv_w) * H, 16384U * H}) : 0U;
    DeviceStagingGuard staging(staging_elems);

    for (std::size_t si = 0; si < shards.size(); ++si) {
        std::shared_ptr<const weight::Source> src;
        if (const auto st = weight::open_source_path(shards[si], src); !st) {
            throw std::runtime_error("nemotron_cascade3: failed to open " + shards[si].string() + ": " + st.detail);
        }
        weight::TensorIndex idx;
        weight::SafetensorsIndexLimits limits{};
        limits.max_tensors = 65536U;
        if (const auto st = weight::index_safetensors(src, idx, limits); !st) {
            throw std::runtime_error("nemotron_cascade3: failed to index " + shards[si].string() + ": " + st.detail);
        }

        if (!options.quiet) {
            std::fprintf(stderr, "[cascade3] loading shard %zu/%zu: %s (%zu tensors)\n",
                         si + 1U, shards.size(), shards[si].filename().string().c_str(), idx.tensors.size());
        }

        for (const auto& t : idx.tensors) {
            const auto canon = weight::canonicalize_nemotron_h_tensor(t.name);
            if (!canon.has_value()) {
                throw std::runtime_error("nemotron_cascade3: unrecognized tensor in checkpoint: " + t.name);
            }

            host_buf.resize(static_cast<std::size_t>(t.payload.range.bytes));
            if (const auto st = weight::read_slice(t.payload, host_buf); !st) {
                throw std::runtime_error("nemotron_cascade3: read failed for " + t.name + ": " + st.detail);
            }

            using C = weight::NemotronHComponent;
            const auto comp = canon->component;
            if (comp == C::embedding) {
                upload_bf16_from_wire(impl->embeddings, host_buf, t.wire_dtype, V * H, impl->stream);
                if (c.tie_word_embeddings && impl->lm_head_w.quant != WeightQuant::bf16) {
                    upload_linear_from_wire(impl->lm_head_w, 0U, V, H, host_buf, t.wire_dtype, staging, impl->stream);
                }
            } else if (comp == C::output_norm) {
                upload_bf16_from_wire(impl->norm_f, host_buf, t.wire_dtype, H, impl->stream);
            } else if (comp == C::lm_head) {
                if (!c.tie_word_embeddings) {
                    upload_linear_from_wire(impl->lm_head_w, 0U, V, H, host_buf, t.wire_dtype, staging, impl->stream);
                }
            } else {
                const auto layer = static_cast<std::uint32_t>(canon->layer);
                if (layer >= c.layers) {
                    throw std::runtime_error("nemotron_cascade3: layer index out of range for " + t.name);
                }
                LayerDevice& ld = impl->layers[layer];
                switch (comp) {
                case C::layer_norm:
                    upload_bf16_from_wire(ld.norm_weight, host_buf, t.wire_dtype, H, impl->stream);
                    break;
                case C::ssm_in:
                    upload_linear_from_wire(ld.mamba.in_proj_w, 0U, in_proj_w, H, host_buf, t.wire_dtype, staging,
                                            impl->stream);
                    break;
                case C::ssm_out:
                    upload_linear_from_wire(ld.mamba.out_proj_w, 0U, H, d_inner, host_buf, t.wire_dtype, staging,
                                            impl->stream);
                    break;
                case C::ssm_conv1d_weight: {
                    const auto f = decode_wire_to_f32(host_buf, t.wire_dtype, conv_ch * c.conv_kernel);
                    upload_f32(ld.mamba.conv_weight, f, impl->stream);
                    break;
                }
                case C::ssm_conv1d_bias: {
                    if (ld.mamba.conv_bias != nullptr) {
                        const auto f = decode_wire_to_f32(host_buf, t.wire_dtype, conv_ch);
                        upload_f32(ld.mamba.conv_bias, f, impl->stream);
                    }
                    break;
                }
                case C::ssm_dt_bias: {
                    const auto f = decode_wire_to_f32(host_buf, t.wire_dtype, c.mamba_num_heads);
                    upload_f32(ld.mamba.dt_bias, f, impl->stream);
                    break;
                }
                case C::ssm_a: {
                    auto f = decode_wire_to_f32(host_buf, t.wire_dtype, c.mamba_num_heads);
                    for (float& v : f) v = -std::exp(v);  // Precompute A = -exp(A_log)
                    upload_f32(ld.mamba.ssm_a, f, impl->stream);
                    break;
                }
                case C::ssm_d: {
                    const auto f = decode_wire_to_f32(host_buf, t.wire_dtype, c.mamba_num_heads);
                    upload_f32(ld.mamba.ssm_d, f, impl->stream);
                    break;
                }
                case C::ssm_norm: {
                    const auto f = decode_wire_to_f32(host_buf, t.wire_dtype, d_inner);
                    upload_f32(ld.mamba.norm_weight, f, impl->stream);
                    break;
                }
                case C::attn_q:
                    upload_linear_from_wire(ld.attn.qkv_proj_w, 0U, q_w, H, host_buf, t.wire_dtype, staging,
                                            impl->stream);
                    break;
                case C::attn_k:
                    upload_linear_from_wire(ld.attn.qkv_proj_w, q_w, kv_w, H, host_buf, t.wire_dtype, staging,
                                            impl->stream);
                    break;
                case C::attn_v:
                    upload_linear_from_wire(ld.attn.qkv_proj_w, q_w + kv_w, kv_w, H, host_buf, t.wire_dtype, staging,
                                            impl->stream);
                    break;
                case C::attn_o:
                    upload_linear_from_wire(ld.attn.o_proj_w, 0U, H, q_w, host_buf, t.wire_dtype, staging,
                                            impl->stream);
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
                    upload_linear_from_wire(ld.moe.shared_up_w, 0U, c.shared_intermediate_size, H, host_buf,
                                            t.wire_dtype, staging, impl->stream);
                    break;
                case C::moe_shared_down:
                    upload_linear_from_wire(ld.moe.shared_down_w, 0U, H, c.shared_intermediate_size, host_buf,
                                            t.wire_dtype, staging, impl->stream);
                    break;
                case C::moe_expert_up: {
                    const auto e = static_cast<std::size_t>(canon->expert);
                    upload_linear_from_wire(ld.moe.experts_up_w, e * c.moe_intermediate_size,
                                            c.moe_intermediate_size, H, host_buf, t.wire_dtype, staging, impl->stream);
                    break;
                }
                case C::moe_expert_down: {
                    const auto e = static_cast<std::size_t>(canon->expert);
                    upload_linear_from_wire(ld.moe.experts_down_w, e * H, H, c.moe_intermediate_size,
                                            host_buf, t.wire_dtype, staging, impl->stream);
                    break;
                }
                default:
                    throw std::runtime_error("nemotron_cascade3: unhandled component for " + t.name);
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
        throw std::runtime_error("nemotron_cascade3: expected " + std::to_string(expected_count) +
                                 " tensors, loaded " + std::to_string(loaded_tensors));
    }

#ifdef STRIX_HAS_CUDA_CORE_KERNELS
    if (impl->lm_head_w.quant == WeightQuant::bf16 && impl->lm_head != nullptr &&
        ::strix::envcfg::flag("STRIX_CASCADE3_SCREENED_LM_HEAD", false) &&
        ::strix::core::screened_head_plan::enabled()) {
        namespace hs = ::strix::cuda::core::head_screened;
        namespace plan = ::strix::core::screened_head_plan;
        auto sc = std::make_unique<hs::ResidentScreen>(
            reinterpret_cast<const std::uint16_t*>(impl->lm_head), c.vocab, c.hidden,
            0.0F, impl->stream, plan::plane_bits(), 1U);
        if (sc && sc->usable()) {
            impl->stats.workspace_bytes += sc->device_bytes();
            impl->screened_head = std::move(sc);
        }
    }
#endif

    impl->stats.load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    auto engine = std::unique_ptr<CudaEngine>(new CudaEngine(std::move(impl)));
    engine->reset();

    if (!options.quiet) {
        std::fprintf(stderr,
                     "[cascade3] ready on GPU %d (%s, sm_%d%d, quant=%s, lm_head=%s): %.2f GiB weights, %.1f MiB state, %.1f MiB ws in %.2f s\n",
                     options.device_index, engine->stats().device_name.c_str(),
                     engine->stats().sm_major, engine->stats().sm_minor,
                     weight_quant_name(engine->stats().quant),
                     weight_quant_name(engine->stats().lm_head_quant),
                     static_cast<double>(engine->stats().weight_bytes) / (1024.0 * 1024.0 * 1024.0),
                     static_cast<double>(engine->stats().state_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(engine->stats().workspace_bytes) / (1024.0 * 1024.0),
                     engine->stats().load_seconds);
    }
    return engine;
}

std::unique_ptr<CudaEngine> CudaEngine::from_host_weights(const Config& config,
                                                          const ref::BackboneWeights& weights,
                                                          const CudaEngineOptions& options) {
    const auto t0 = std::chrono::steady_clock::now();
    auto impl = std::make_unique<Impl>();
    impl->options = options;
    impl->config = config;
    allocate_engine_storage(*impl);

    const Config& c = impl->config;
    const std::size_t H = c.hidden;
    const std::size_t V = c.vocab;
    const std::size_t d_inner = c.mamba_d_inner();
    const std::size_t in_proj_w = c.mamba_in_proj_width();
    const std::size_t q_w = c.attn_q_width();
    const std::size_t kv_w = c.attn_kv_width();
    const bool need_staging =
        (impl->stats.quant != WeightQuant::bf16) || (impl->stats.lm_head_quant != WeightQuant::bf16);
    const std::size_t staging_elems =
        need_staging ? std::max<std::size_t>({V * H, in_proj_w * H, H * d_inner, (q_w + 2U * kv_w) * H}) : 0U;
    DeviceStagingGuard staging(staging_elems);

    upload_bf16_from_f32(impl->embeddings, weights.embeddings, impl->stream);
    upload_bf16_from_f32(impl->norm_f, weights.norm_f, impl->stream);
    if (!c.tie_word_embeddings) {
        upload_linear_from_f32(impl->lm_head_w, 0U, V, H, weights.lm_head, staging, impl->stream);
    } else if (impl->lm_head_w.quant != WeightQuant::bf16) {
        upload_linear_from_f32(impl->lm_head_w, 0U, V, H, weights.embeddings, staging, impl->stream);
    }

    for (std::uint32_t l = 0U; l < c.layers; ++l) {
        const auto& src = weights.layers[l];
        LayerDevice& dst = impl->layers[l];
        upload_bf16_from_f32(dst.norm_weight, src.norm_weight, impl->stream);
        switch (dst.kind) {
        case LayerKind::mamba2: {
            upload_linear_from_f32(dst.mamba.in_proj_w, 0U, in_proj_w, H, src.mamba2.in_proj, staging, impl->stream);
            upload_linear_from_f32(dst.mamba.out_proj_w, 0U, H, d_inner, src.mamba2.out_proj, staging, impl->stream);
            upload_f32(dst.mamba.conv_weight, src.mamba2.conv_weight, impl->stream);
            if (dst.mamba.conv_bias != nullptr) upload_f32(dst.mamba.conv_bias, src.mamba2.conv_bias, impl->stream);
            upload_f32(dst.mamba.dt_bias, src.mamba2.dt_bias, impl->stream);
            std::vector<float> a_neg(src.mamba2.a_log.size());
            for (std::size_t i = 0; i < a_neg.size(); ++i) a_neg[i] = -std::exp(src.mamba2.a_log[i]);
            upload_f32(dst.mamba.ssm_a, a_neg, impl->stream);
            upload_f32(dst.mamba.ssm_d, src.mamba2.d, impl->stream);
            upload_f32(dst.mamba.norm_weight, src.mamba2.norm_weight, impl->stream);
            break;
        }
        case LayerKind::attention: {
            upload_linear_from_f32(dst.attn.qkv_proj_w, 0U, q_w, H, src.attention.q_proj, staging, impl->stream);
            upload_linear_from_f32(dst.attn.qkv_proj_w, q_w, kv_w, H, src.attention.k_proj, staging, impl->stream);
            upload_linear_from_f32(dst.attn.qkv_proj_w, q_w + kv_w, kv_w, H, src.attention.v_proj, staging,
                                   impl->stream);
            upload_linear_from_f32(dst.attn.o_proj_w, 0U, H, q_w, src.attention.o_proj, staging, impl->stream);
            break;
        }
        case LayerKind::moe: {
            upload_f32(dst.moe.router_weight, src.moe.router_weight, impl->stream);
            upload_f32(dst.moe.router_bias, src.moe.e_score_correction_bias, impl->stream);
            if (c.n_shared_experts > 0U) {
                upload_linear_from_f32(dst.moe.shared_up_w, 0U, c.shared_intermediate_size, H,
                                       src.moe.shared_expert.up_proj, staging, impl->stream);
                upload_linear_from_f32(dst.moe.shared_down_w, 0U, H, c.shared_intermediate_size,
                                       src.moe.shared_expert.down_proj, staging, impl->stream);
            }
            for (std::uint32_t e = 0U; e < c.n_routed_experts; ++e) {
                upload_linear_from_f32(dst.moe.experts_up_w, static_cast<std::size_t>(e) * c.moe_intermediate_size,
                                       c.moe_intermediate_size, H, src.moe.experts[e].up_proj, staging, impl->stream);
                upload_linear_from_f32(dst.moe.experts_down_w, static_cast<std::size_t>(e) * H,
                                       H, c.moe_intermediate_size, src.moe.experts[e].down_proj, staging, impl->stream);
            }
            break;
        }
        }
    }

#ifdef STRIX_HAS_CUDA_CORE_KERNELS
    if (impl->lm_head_w.quant == WeightQuant::bf16 && impl->lm_head != nullptr &&
        ::strix::envcfg::flag("STRIX_CASCADE3_SCREENED_LM_HEAD", false) &&
        ::strix::core::screened_head_plan::enabled()) {
        namespace hs = ::strix::cuda::core::head_screened;
        namespace plan = ::strix::core::screened_head_plan;
        auto sc = std::make_unique<hs::ResidentScreen>(
            reinterpret_cast<const std::uint16_t*>(impl->lm_head), c.vocab, c.hidden,
            0.0F, impl->stream, plan::plane_bits(), 1U);
        if (sc && sc->usable()) {
            impl->stats.workspace_bytes += sc->device_bytes();
            impl->screened_head = std::move(sc);
        }
    }
#endif

    impl->stats.load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto engine = std::unique_ptr<CudaEngine>(new CudaEngine(std::move(impl)));
    engine->reset();
    return engine;
}

void CudaEngine::reset() {
    C3_CK(cudaSetDevice(impl_->options.device_index));
    const std::size_t ssm_bytes = static_cast<std::size_t>(impl_->mamba_params.ssm_state_elements()) * sizeof(float);
    const std::size_t conv_bytes = static_cast<std::size_t>(impl_->mamba_params.conv_state_elements()) * sizeof(float);
    for (float* p : impl_->mamba_ssm_states) C3_CK(cudaMemsetAsync(p, 0, ssm_bytes, impl_->stream));
    for (float* p : impl_->mamba_conv_states) C3_CK(cudaMemsetAsync(p, 0, conv_bytes, impl_->stream));

    const std::size_t kv_bytes = static_cast<std::size_t>(impl_->options.max_positions) *
                                 impl_->config.num_key_value_heads * (2U * impl_->config.head_dim) * sizeof(__half);
    for (__half* p : impl_->attn_kv_caches) C3_CK(cudaMemsetAsync(p, 0, kv_bytes, impl_->stream));
    C3_CK(cudaStreamSynchronize(impl_->stream));
    impl_->position = 0U;
    impl_->last_step_screened = false;
}

std::uint32_t CudaEngine::prefill(std::span<const std::uint32_t> token_ids, bool compute_logits) {
    return detail::run_prefill(*impl_, token_ids, compute_logits);
}

std::uint32_t CudaEngine::decode_step(std::uint32_t token_id, bool compute_logits) {
    return detail::run_decode_step(*impl_, token_id, compute_logits);
}

void CudaEngine::copy_last_logits(std::span<float> dst) const {
    if (dst.size() != impl_->config.vocab) {
        throw std::invalid_argument("nemotron_cascade3: copy_last_logits size mismatch");
    }
    C3_CK(cudaSetDevice(impl_->options.device_index));
    if (impl_->last_step_screened) {
        detail::materialize_last_logits(*impl_);
    }
    C3_CK(cudaMemcpyAsync(dst.data(), impl_->d_logits, dst.size() * sizeof(float),
                          cudaMemcpyDeviceToHost, impl_->stream));
    C3_CK(cudaStreamSynchronize(impl_->stream));
}

void CudaEngine::set_use_cuda_graph(bool enabled) {
    impl_->options.use_cuda_graph = enabled;
    if (!enabled) {
        detail::invalidate_decode_graph(*impl_);
    }
}

DecodeProfile CudaEngine::profile_decode(std::uint32_t steps) {
    return detail::run_profile_decode(*impl_, steps);
}

PrefillProfile CudaEngine::profile_prefill(std::span<const std::uint32_t> token_ids) {
    return detail::run_profile_prefill(*impl_, token_ids);
}

const Config& CudaEngine::config() const noexcept { return impl_->config; }
const CudaEngineStats& CudaEngine::stats() const noexcept { return impl_->stats; }
std::uint32_t CudaEngine::position() const noexcept { return impl_->position; }
bool CudaEngine::using_cuda_graph() const noexcept { return impl_->options.use_cuda_graph; }

}  // namespace strix::nemotron_cascade3
