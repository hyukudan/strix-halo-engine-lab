// nvfp4-a8-v1 & planar MXFP8 load-time GPU repack kernels (strix/cuda/core/nvfp4_a8_cuda.hpp).
// Same operations as the host oracles (reference_convert_q8_0 / reference_convert_ggml_nvfp4 /
// reference_convert_ggml_mxfp8), bit-for-bit identical.
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <stdexcept>

#include "strix/cuda/core/nvfp4_a8.cuh"
#include "strix/cuda/core/nvfp4_a8_cuda.hpp"
#include "strix/env_flags.hpp"
#include "../weight/ggml_sources.cuh"

namespace strix::cuda::core::nvfp4_a8 {
namespace {

bool kquant_repack_ptx_enabled() {
    static const bool enabled = ::strix::envcfg::strict_flag("STRIX_CUDA_KQUANT_REPACK_PTX", true);
    return enabled;
}

__device__ __forceinline__ float q8_value(const std::uint8_t* blk, std::uint32_t j) {
    const __half h = *reinterpret_cast<const __half*>(blk);   // 34-byte blocks: 2-byte aligned
    return __fmul_rn(__half2float(h), static_cast<float>(static_cast<std::int8_t>(blk[2 + j])));
}

// Explicit non-contracted FP32 decoders for GGUF Q8_0 / Q4_K / Q5_K / Q6_K so GPU matches the
// host oracle bit-for-bit regardless of --fmad settings.
template <std::uint32_t Type>
__device__ __forceinline__ void decode_ggml_group32(const std::uint8_t* row, std::uint32_t g, float (&y)[kBlock]) {
    namespace q = ::strix::cuda::quant;
    namespace qd = ::strix::cuda::quant::detail;
    if constexpr (Type == q::t_q8_0) {
        const std::uint8_t* blk = row + std::uint64_t{g} * 34U;
        const float d = qd::fp16(qd::u16(blk));
#pragma unroll
        for (std::uint32_t l = 0; l < kBlock; ++l)
            y[l] = __fmul_rn(static_cast<float>(static_cast<std::int8_t>(blk[2 + l])), d);
    } else if constexpr (Type == q::t_q4_k) {
        const std::uint8_t* x = row + std::uint64_t{g / 8U} * 144U;
        const unsigned sub = g & 7U;
        const std::uint8_t* qs = x + 16 + 32 * (sub / 2U);
        const float d = qd::fp16(qd::u16(x)), min_v = qd::fp16(qd::u16(x + 2));
        std::uint8_t sc, m;
        qd::scale_min_k4(static_cast<int>(sub), x + 4, &sc, &m);
        const float d1 = __fmul_rn(d, static_cast<float>(sc));
        const float m1 = __fmul_rn(min_v, static_cast<float>(m));
#pragma unroll
        for (std::uint32_t l = 0; l < kBlock; ++l) {
            const unsigned qv = (sub & 1U) ? (qs[l] >> 4) : (qs[l] & 0xFU);
            y[l] = __fsub_rn(__fmul_rn(d1, static_cast<float>(qv)), m1);
        }
    } else if constexpr (Type == q::t_q5_k) {
        const std::uint8_t* x = row + std::uint64_t{g / 8U} * 176U;
        const unsigned sub = g & 7U;
        const std::uint8_t* ql = x + 48 + 32 * (sub / 2U);
        const std::uint8_t* qh = x + 16;
        const float d = qd::fp16(qd::u16(x)), min_v = qd::fp16(qd::u16(x + 2));
        std::uint8_t sc, m;
        qd::scale_min_k4(static_cast<int>(sub), x + 4, &sc, &m);
        const float d1 = __fmul_rn(d, static_cast<float>(sc));
        const float m1 = __fmul_rn(min_v, static_cast<float>(m));
        const std::uint8_t u = static_cast<std::uint8_t>(1U << sub);
#pragma unroll
        for (std::uint32_t l = 0; l < kBlock; ++l) {
            const int v = static_cast<int>((sub & 1U) ? (ql[l] >> 4) : (ql[l] & 0xFU)) + ((qh[l] & u) ? 16 : 0);
            y[l] = __fsub_rn(__fmul_rn(d1, static_cast<float>(v)), m1);
        }
    } else {
        static_assert(Type == q::t_q6_k);
        const std::uint8_t* x = row + std::uint64_t{g / 8U} * 210U;
        const unsigned sub = g & 7U;
        const float d = qd::fp16(qd::u16(x + 208));
        const unsigned h = sub / 4U, k = sub & 3U;
        const std::uint8_t* ql = x + 64 * h + ((k & 1U) ? 32 : 0);
        const std::uint8_t* qh = x + 128 + 32 * h;
        const auto* sc = reinterpret_cast<const std::int8_t*>(x + 192 + 8 * h);
        const float ds0 = __fmul_rn(d, static_cast<float>(sc[2 * k]));
        const float ds1 = __fmul_rn(d, static_cast<float>(sc[2 * k + 1]));
#pragma unroll
        for (std::uint32_t l = 0; l < kBlock; ++l) {
            const int lo = (k >= 2U) ? (ql[l] >> 4) : (ql[l] & 0xFU);
            const std::int8_t qv = static_cast<std::int8_t>(static_cast<std::int8_t>(lo | (((qh[l] >> (2 * k)) & 3) << 4)) - 32);
            y[l] = __fmul_rn(l < 16U ? ds0 : ds1, static_cast<float>(qv));
        }
    }
}

template <bool FastPtx>
__device__ __forceinline__ std::uint32_t encode_e4m3_pos(float desired) {
    if constexpr (FastPtx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        return static_cast<std::uint32_t>(__nv_cvt_float_to_fp8(desired, __NV_SATFINITE, __NV_E4M3)) & 0x7FU;
#endif
    }
    return dev_encode_e4m3(desired);
}

template <bool FastPtx>
__device__ __forceinline__ std::uint8_t encode_e2m1_pair(float u, float w) {
    if constexpr (FastPtx) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
        return static_cast<std::uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(u, w), __NV_E2M1, cudaRoundNearest));
#endif
    }
    return static_cast<std::uint8_t>(dev_encode_e2m1(u) | (dev_encode_e2m1(w) << 4));
}

template <bool FastPtx>
__device__ __forceinline__ std::uint8_t encode_e4m3_signed_dev(float v) {
    if constexpr (FastPtx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        return static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
#endif
    }
    const float a = fminf(fabsf(v), 448.0F);
    return static_cast<std::uint8_t>(dev_encode_e4m3(a) | (signbit(v) ? 0x80U : 0U));
}

template <bool FastPtx>
__device__ __forceinline__ void encode_nvfp4_group16(const float* x, float ts, std::uint8_t* out_codes,
                                                     std::uint8_t* out_scale) {
    float amax = 0.0F;
#pragma unroll
    for (std::uint32_t j = 0; j < kGroup; ++j) amax = fmaxf(amax, fabsf(x[j]));
    const float desired = fminf(448.0F, __fdiv_rn(__fdiv_rn(amax, 6.0F), ts));
    const std::uint32_t sc = encode_e4m3_pos<FastPtx>(desired);
    *out_scale = static_cast<std::uint8_t>(sc);
    const float scale = __fmul_rn(dev_e4m3(sc), ts);
#pragma unroll
    for (std::uint32_t j = 0; j < kGroup; j += 2) {
        float u = 0.0F, w = 0.0F;
        if (scale != 0.0F) {
            u = __fdiv_rn(x[j], scale);
            u = u < -6.0F ? -6.0F : (6.0F < u ? 6.0F : u);
            w = __fdiv_rn(x[j + 1], scale);
            w = w < -6.0F ? -6.0F : (6.0F < w ? 6.0F : w);
        }
        out_codes[j / 2U] = encode_e2m1_pair<FastPtx>(u, w);
    }
}

__global__ void amax_kernel(const std::uint8_t* q8, std::uint64_t blocks, float* amax, int* nonfinite) {
    float m = 0.0F;
    for (std::uint64_t b = blockIdx.x * std::uint64_t{blockDim.x} + threadIdx.x; b < blocks;
         b += std::uint64_t{gridDim.x} * blockDim.x)
        for (std::uint32_t j = 0; j < kBlock; ++j) {
            const float v = q8_value(q8 + b * 34U, j);
            if (!isfinite(v)) atomicOr(nonfinite, 1);
            m = fmaxf(m, fabsf(v));
        }
    for (std::uint32_t off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFU, m, off));
    // Non-negative floats order as their bit patterns: max is order-independent (exact).
    if ((threadIdx.x & 31U) == 0) atomicMax(reinterpret_cast<unsigned int*>(amax), __float_as_uint(m));
}

template <bool FastPtx>
__global__ void quantize_kernel(const std::uint8_t* q8, std::uint32_t n, std::uint32_t k, float ts, std::uint8_t* codes,
                                std::uint8_t* scales) {
    const std::uint64_t groups = std::uint64_t{n} * (k / kGroup);
    for (std::uint64_t i = blockIdx.x * std::uint64_t{blockDim.x} + threadIdx.x; i < groups;
         i += std::uint64_t{gridDim.x} * blockDim.x) {
        const std::uint64_t r = i / (k / kGroup);
        const std::uint32_t g = static_cast<std::uint32_t>(i % (k / kGroup));
        const std::uint8_t* blk = q8 + (r * (k / kBlock) + g / 2U) * 34U;
        const std::uint32_t j0 = (g & 1U) * kGroup;
        float x[kGroup];
#pragma unroll
        for (std::uint32_t j = 0; j < kGroup; ++j) x[j] = q8_value(blk, j0 + j);
        encode_nvfp4_group16<FastPtx>(x, ts, codes + r * (k / 2U) + g * 8U, scales + r * (k / kGroup) + g);
    }
}

template <std::uint32_t Type>
__global__ void amax_ggml_kernel(const std::uint8_t* src, std::uint32_t n, std::uint32_t k, std::uint64_t row_bytes,
                                 float* amax, int* nonfinite) {
    const std::uint32_t g_per_row = k / kBlock;
    const std::uint64_t total_groups = std::uint64_t{n} * g_per_row;
    float m = 0.0F;
    for (std::uint64_t idx = blockIdx.x * std::uint64_t{blockDim.x} + threadIdx.x; idx < total_groups;
         idx += std::uint64_t{gridDim.x} * blockDim.x) {
        const std::uint64_t r = idx / g_per_row;
        const std::uint32_t g = static_cast<std::uint32_t>(idx % g_per_row);
        float vals[kBlock];
        decode_ggml_group32<Type>(src + r * row_bytes, g, vals);
#pragma unroll
        for (std::uint32_t j = 0; j < kBlock; ++j) {
            if (!isfinite(vals[j])) atomicOr(nonfinite, 1);
            m = fmaxf(m, fabsf(vals[j]));
        }
    }
    for (std::uint32_t off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFU, m, off));
    if ((threadIdx.x & 31U) == 0) atomicMax(reinterpret_cast<unsigned int*>(amax), __float_as_uint(m));
}

template <std::uint32_t Type, bool FastPtx>
__global__ void quantize_ggml_nvfp4_kernel(const std::uint8_t* src, std::uint32_t n, std::uint32_t k,
                                           std::uint64_t row_bytes, float ts, std::uint8_t* codes,
                                           std::uint8_t* scales) {
    const std::uint32_t g_per_row = k / kBlock;
    const std::uint64_t total_groups = std::uint64_t{n} * g_per_row;
    for (std::uint64_t idx = blockIdx.x * std::uint64_t{blockDim.x} + threadIdx.x; idx < total_groups;
         idx += std::uint64_t{gridDim.x} * blockDim.x) {
        const std::uint64_t r = idx / g_per_row;
        const std::uint32_t g = static_cast<std::uint32_t>(idx % g_per_row);
        float vals[kBlock];
        decode_ggml_group32<Type>(src + r * row_bytes, g, vals);
        const std::uint64_t code_base = r * (k / 2U) + std::uint64_t{g} * 16U;
        const std::uint64_t scale_base = r * (k / kGroup) + std::uint64_t{g} * 2U;
        encode_nvfp4_group16<FastPtx>(vals, ts, codes + code_base, scales + scale_base);
        encode_nvfp4_group16<FastPtx>(vals + kGroup, ts, codes + code_base + 8U, scales + scale_base + 1U);
    }
}

template <std::uint32_t Type, bool FastPtx>
__global__ void quantize_ggml_mxfp8_kernel(const std::uint8_t* src, std::uint32_t n, std::uint32_t k,
                                           std::uint64_t row_bytes, std::uint8_t* codes, std::uint8_t* scales,
                                           int* nonfinite) {
    const std::uint32_t g_per_row = k / kBlock;
    const std::uint64_t total_groups = std::uint64_t{n} * g_per_row;
    for (std::uint64_t idx = blockIdx.x * std::uint64_t{blockDim.x} + threadIdx.x; idx < total_groups;
         idx += std::uint64_t{gridDim.x} * blockDim.x) {
        const std::uint64_t r = idx / g_per_row;
        const std::uint32_t g = static_cast<std::uint32_t>(idx % g_per_row);
        float vals[kBlock];
        decode_ggml_group32<Type>(src + r * row_bytes, g, vals);
        float amax = 0.0F;
        bool bad = false;
#pragma unroll
        for (std::uint32_t j = 0; j < kBlock; ++j) {
            if (!isfinite(vals[j])) bad = true;
            amax = fmaxf(amax, fabsf(vals[j]));
        }
        if (bad) {
            if (nonfinite) atomicOr(nonfinite, 1);
            continue;
        }
        const std::uint64_t scale_idx = r * g_per_row + g;
        auto* out_u4 = reinterpret_cast<uint4*>(codes + r * k + std::uint64_t{g} * kBlock);
        if (amax == 0.0F) {
            scales[scale_idx] = 0U;
            out_u4[0] = make_uint4(0U, 0U, 0U, 0U);
            out_u4[1] = make_uint4(0U, 0U, 0U, 0U);
            continue;
        }
        const unsigned qb = __float_as_uint(__fdiv_rn(amax, 448.0F));
        const unsigned sb = min(254U, max(1U, (qb + 0x7FFFFFU) >> 23));
        scales[scale_idx] = static_cast<std::uint8_t>(sb);
        const float inv_scale = (sb < 254U) ? __uint_as_float((254U - sb) << 23) : __uint_as_float(1U << 23);
        std::uint32_t packed[8];
#pragma unroll
        for (std::uint32_t w = 0; w < 8U; ++w) {
            float v0 = vals[4 * w + 0], v1 = vals[4 * w + 1], v2 = vals[4 * w + 2], v3 = vals[4 * w + 3];
            if (sb == 254U) {
                v0 = __fmul_rn(v0, 0.5F);
                v1 = __fmul_rn(v1, 0.5F);
                v2 = __fmul_rn(v2, 0.5F);
                v3 = __fmul_rn(v3, 0.5F);
            }
            v0 = __fmul_rn(v0, inv_scale);
            v1 = __fmul_rn(v1, inv_scale);
            v2 = __fmul_rn(v2, inv_scale);
            v3 = __fmul_rn(v3, inv_scale);
            if constexpr (FastPtx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                std::uint16_t lo, hi;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(v1), "f"(v0));
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(v3), "f"(v2));
                packed[w] = static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16);
                continue;
#endif
            }
            packed[w] = static_cast<std::uint32_t>(encode_e4m3_signed_dev<false>(v0)) |
                        (static_cast<std::uint32_t>(encode_e4m3_signed_dev<false>(v1)) << 8) |
                        (static_cast<std::uint32_t>(encode_e4m3_signed_dev<false>(v2)) << 16) |
                        (static_cast<std::uint32_t>(encode_e4m3_signed_dev<false>(v3)) << 24);
        }
        out_u4[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
        out_u4[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
    }
}

bool valid_ggml_repack_shape(std::uint32_t ggml_type, std::uint32_t n, std::uint32_t k, std::uint64_t& row_bytes) {
    if (!supports_ggml_repack(ggml_type) || !n || !k) return false;
    const auto geo = ::strix::cuda::quant::geometry(ggml_type);
    if (!geo.block_elements || k % geo.block_elements != 0U) return false;
    row_bytes = std::uint64_t{k / geo.block_elements} * geo.block_bytes;
    return true;
}

}  // namespace

cudaError_t amax_q8_0_enqueue(const void* q8, std::uint32_t n, std::uint32_t k, float* amax, int* nonfinite,
                              cudaStream_t stream) {
    if (!q8 || !amax || !nonfinite || !n || !k || k % kBlock) return cudaErrorInvalidValue;
    const std::uint64_t blocks = std::uint64_t{n} * (k / kBlock);
    const unsigned grid = static_cast<unsigned>(blocks / 256U + 1U < 4096U ? blocks / 256U + 1U : 4096U);
    amax_kernel<<<grid, 256, 0, stream>>>(static_cast<const std::uint8_t*>(q8), blocks, amax, nonfinite);
    return cudaGetLastError();
}

cudaError_t quantize_q8_0_enqueue(const void* q8, std::uint32_t n, std::uint32_t k, float ts, std::uint8_t* codes,
                                  std::uint8_t* scales, cudaStream_t stream) {
    if (!q8 || !codes || !scales || !n || !k || k % kBlock || !(ts > 0.0F)) return cudaErrorInvalidValue;
    const std::uint64_t groups = std::uint64_t{n} * (k / kGroup);
    const unsigned grid = static_cast<unsigned>(groups / 256U + 1U < 65535U ? groups / 256U + 1U : 65535U);
    if (kquant_repack_ptx_enabled())
        quantize_kernel<true><<<grid, 256, 0, stream>>>(static_cast<const std::uint8_t*>(q8), n, k, ts, codes, scales);
    else
        quantize_kernel<false><<<grid, 256, 0, stream>>>(static_cast<const std::uint8_t*>(q8), n, k, ts, codes, scales);
    return cudaGetLastError();
}

cudaError_t convert_q8_0(const void* q8, std::uint32_t n, std::uint32_t k, Image& image, float* scratch,
                         cudaStream_t stream) {
    if (!image.codes || !image.scales || !scratch) return cudaErrorInvalidValue;
    float amax = 0.0F;
    int nonfinite = 0;
    {   // The amax pass reads every value the quantize pass reads: one nonfinite check, before any image is written.
        struct Flag {
            int* device = nullptr;
            ~Flag() { if (device) cudaFree(device); }
        } flag;
        cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&flag.device), sizeof(int));
        if (e == cudaSuccess) e = cudaMemsetAsync(flag.device, 0, sizeof(int), stream);
        if (e == cudaSuccess) e = cudaMemsetAsync(scratch, 0, sizeof(float), stream);
        if (e == cudaSuccess) e = amax_q8_0_enqueue(q8, n, k, scratch, flag.device, stream);
        if (e == cudaSuccess) e = cudaMemcpyAsync(&amax, scratch, sizeof amax, cudaMemcpyDeviceToHost, stream);
        if (e == cudaSuccess) e = cudaMemcpyAsync(&nonfinite, flag.device, sizeof nonfinite, cudaMemcpyDeviceToHost, stream);
        if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) return e;
    }
    if (nonfinite) throw std::invalid_argument("nonfinite q8_0 weight");
    image.n = n;
    image.k = k;
    image.tensor_scale = tensor_scale_for_amax(amax);
    return quantize_q8_0_enqueue(q8, n, k, image.tensor_scale, image.codes, image.scales, stream);
}

cudaError_t amax_ggml_enqueue(std::uint32_t ggml_type, const void* src, std::uint32_t n, std::uint32_t k, float* amax,
                              int* nonfinite, cudaStream_t stream) {
    std::uint64_t row_bytes = 0;
    if (!src || !amax || !nonfinite || !valid_ggml_repack_shape(ggml_type, n, k, row_bytes))
        return cudaErrorInvalidValue;
    const std::uint64_t groups = std::uint64_t{n} * (k / kBlock);
    const unsigned grid = static_cast<unsigned>(groups / 256U + 1U < 4096U ? groups / 256U + 1U : 4096U);
    const auto* p = static_cast<const std::uint8_t*>(src);
    namespace q = ::strix::cuda::quant;
    switch (ggml_type) {
    case q::t_q8_0: amax_ggml_kernel<q::t_q8_0><<<grid, 256, 0, stream>>>(p, n, k, row_bytes, amax, nonfinite); break;
    case q::t_q4_k: amax_ggml_kernel<q::t_q4_k><<<grid, 256, 0, stream>>>(p, n, k, row_bytes, amax, nonfinite); break;
    case q::t_q5_k: amax_ggml_kernel<q::t_q5_k><<<grid, 256, 0, stream>>>(p, n, k, row_bytes, amax, nonfinite); break;
    case q::t_q6_k: amax_ggml_kernel<q::t_q6_k><<<grid, 256, 0, stream>>>(p, n, k, row_bytes, amax, nonfinite); break;
    default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t quantize_ggml_nvfp4_enqueue(std::uint32_t ggml_type, const void* src, std::uint32_t n, std::uint32_t k,
                                        float ts, std::uint8_t* codes, std::uint8_t* scales, cudaStream_t stream) {
    std::uint64_t row_bytes = 0;
    if (!src || !codes || !scales || !(ts > 0.0F) || !valid_ggml_repack_shape(ggml_type, n, k, row_bytes))
        return cudaErrorInvalidValue;
    const std::uint64_t groups = std::uint64_t{n} * (k / kBlock);
    const unsigned grid = static_cast<unsigned>(groups / 256U + 1U < 65535U ? groups / 256U + 1U : 65535U);
    const auto* p = static_cast<const std::uint8_t*>(src);
    const bool ptx = kquant_repack_ptx_enabled();
    namespace q = ::strix::cuda::quant;
    const auto launch = [&]<std::uint32_t T>() {
        if (ptx) quantize_ggml_nvfp4_kernel<T, true><<<grid, 256, 0, stream>>>(p, n, k, row_bytes, ts, codes, scales);
        else quantize_ggml_nvfp4_kernel<T, false><<<grid, 256, 0, stream>>>(p, n, k, row_bytes, ts, codes, scales);
    };
    switch (ggml_type) {
    case q::t_q8_0: launch.template operator()<q::t_q8_0>(); break;
    case q::t_q4_k: launch.template operator()<q::t_q4_k>(); break;
    case q::t_q5_k: launch.template operator()<q::t_q5_k>(); break;
    case q::t_q6_k: launch.template operator()<q::t_q6_k>(); break;
    default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t convert_ggml_nvfp4(std::uint32_t ggml_type, const void* src, std::uint32_t n, std::uint32_t k, Image& image,
                               float* scratch, cudaStream_t stream) {
    if (!image.codes || !image.scales || !scratch) return cudaErrorInvalidValue;
    float amax = 0.0F;
    int nonfinite = 0;
    {
        struct Flag {
            int* device = nullptr;
            ~Flag() { if (device) cudaFree(device); }
        } flag;
        cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&flag.device), sizeof(int));
        if (e == cudaSuccess) e = cudaMemsetAsync(flag.device, 0, sizeof(int), stream);
        if (e == cudaSuccess) e = cudaMemsetAsync(scratch, 0, sizeof(float), stream);
        if (e == cudaSuccess) e = amax_ggml_enqueue(ggml_type, src, n, k, scratch, flag.device, stream);
        if (e == cudaSuccess) e = cudaMemcpyAsync(&amax, scratch, sizeof amax, cudaMemcpyDeviceToHost, stream);
        if (e == cudaSuccess) e = cudaMemcpyAsync(&nonfinite, flag.device, sizeof nonfinite, cudaMemcpyDeviceToHost, stream);
        if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) return e;
    }
    if (nonfinite) throw std::invalid_argument("nonfinite ggml weight");
    image.n = n;
    image.k = k;
    image.tensor_scale = tensor_scale_for_amax(amax);
    return quantize_ggml_nvfp4_enqueue(ggml_type, src, n, k, image.tensor_scale, image.codes, image.scales, stream);
}

cudaError_t quantize_ggml_mxfp8_enqueue(std::uint32_t ggml_type, const void* src, std::uint32_t n, std::uint32_t k,
                                        std::uint8_t* codes, std::uint8_t* scales, int* nonfinite, cudaStream_t stream) {
    std::uint64_t row_bytes = 0;
    if (!src || !codes || !scales || (reinterpret_cast<std::uintptr_t>(codes) & 15U) != 0U ||
        !valid_ggml_repack_shape(ggml_type, n, k, row_bytes))
        return cudaErrorInvalidValue;
    const std::uint64_t groups = std::uint64_t{n} * (k / kBlock);
    const unsigned grid = static_cast<unsigned>(groups / 256U + 1U < 65535U ? groups / 256U + 1U : 65535U);
    const auto* p = static_cast<const std::uint8_t*>(src);
    const bool ptx = kquant_repack_ptx_enabled();
    namespace q = ::strix::cuda::quant;
    const auto launch = [&]<std::uint32_t T>() {
        if (ptx) quantize_ggml_mxfp8_kernel<T, true><<<grid, 256, 0, stream>>>(p, n, k, row_bytes, codes, scales, nonfinite);
        else quantize_ggml_mxfp8_kernel<T, false><<<grid, 256, 0, stream>>>(p, n, k, row_bytes, codes, scales, nonfinite);
    };
    switch (ggml_type) {
    case q::t_q8_0: launch.template operator()<q::t_q8_0>(); break;
    case q::t_q4_k: launch.template operator()<q::t_q4_k>(); break;
    case q::t_q5_k: launch.template operator()<q::t_q5_k>(); break;
    case q::t_q6_k: launch.template operator()<q::t_q6_k>(); break;
    default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t convert_ggml_mxfp8(std::uint32_t ggml_type, const void* src, std::uint32_t n, std::uint32_t k,
                               Mxfp8Image& image, cudaStream_t stream) {
    if (!image.codes || !image.scales) return cudaErrorInvalidValue;
    int nonfinite = 0;
    {
        struct Flag {
            int* device = nullptr;
            ~Flag() { if (device) cudaFree(device); }
        } flag;
        cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&flag.device), sizeof(int));
        if (e == cudaSuccess) e = cudaMemsetAsync(flag.device, 0, sizeof(int), stream);
        if (e == cudaSuccess)
            e = quantize_ggml_mxfp8_enqueue(ggml_type, src, n, k, image.codes, image.scales, flag.device, stream);
        if (e == cudaSuccess) e = cudaMemcpyAsync(&nonfinite, flag.device, sizeof nonfinite, cudaMemcpyDeviceToHost, stream);
        if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) return e;
    }
    if (nonfinite) throw std::invalid_argument("nonfinite ggml weight");
    image.n = n;
    image.k = k;
    return cudaSuccess;
}

}  // namespace strix::cuda::core::nvfp4_a8
