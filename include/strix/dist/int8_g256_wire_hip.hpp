#pragma once
// Shared INT8_G256 wire compression kernels (group 256, signed INT8 payload + FP16 scales with 0x1p-24F floor).
// Extracted from strix/dist/mapped_reduction_hip.hpp so MappedReduction, HipPairGather, and tp_join_* reuse the exact
// same kernels and wire layout.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "strix/weight/formats/scalar_float.hpp"

#include <cstddef>
#include <cstdint>

namespace strix::dist {

inline constexpr unsigned int8_g256_floats(unsigned elems) noexcept {
    return elems / 4U + (elems / 256U + 1U) / 2U;
}

static __device__ __forceinline__ unsigned pack_int8_g256_q4(float4 v, float inv) noexcept {
    auto q8 = [&](float x) -> unsigned {
        const int q = static_cast<int>(nearbyintf(fminf(127.0F, fmaxf(-127.0F, x * inv))));
        return static_cast<unsigned>(static_cast<unsigned char>(static_cast<signed char>(q)));
    };
    return q8(v.x) | (q8(v.y) << 8) | (q8(v.z) << 16) | (q8(v.w) << 24);
}

static __device__ __forceinline__ float4 sum_int8_g256_4(unsigned lw, unsigned rw, float l_scale, float r_scale) noexcept {
    auto add_lane = [&](unsigned shift) -> float {
        const float lv = static_cast<float>(static_cast<signed char>((lw >> shift) & 0xFFU));
        const float rv = static_cast<float>(static_cast<signed char>((rw >> shift) & 0xFFU));
        return weight::scalar_float::bf16_round(l_scale * lv + r_scale * rv);
    };
    return float4{add_lane(0U), add_lane(8U), add_lane(16U), add_lane(24U)};
}

// Single-wave (32 threads/group, 8 elements/thread) INT8_G256 pack:
// zero LDS, zero __syncthreads(), half the waves on wave32 (gfx1151), bit-exact with pack_int8_g256.
static __global__ __launch_bounds__(32) void pack_int8_g256_w32(const float* __restrict__ src,
                                                                float* __restrict__ dst,
                                                                unsigned groups) {
    const unsigned g = blockIdx.x;
    const unsigned t = threadIdx.x;
    const std::size_t base = std::size_t{g} * 64U;
    const auto* src4 = reinterpret_cast<const float4*>(src);
    const float4 v0 = src4[base + t];
    const float4 v1 = src4[base + t + 32U];
    const float p0 = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    const float p1 = fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)));
    float peak = fmaxf(p0, p1);
#pragma unroll
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d, 32));
    const float raw_scale = (peak <= 65504.0F * 127.0F) ? (peak / 127.0F) : 65504.0F;
    const __half h_scale = __float2half(fminf(65504.0F, fmaxf(raw_scale, 0x1p-24F)));
    const float inv = 1.0F / __half2float(h_scale);
    auto* dst_u32 = reinterpret_cast<unsigned*>(dst);
    dst_u32[base + t] = pack_int8_g256_q4(v0, inv);
    dst_u32[base + t + 32U] = pack_int8_g256_q4(v1, inv);
    if (t == 0U) {
        auto* scales = reinterpret_cast<__half*>(dst + std::size_t{groups} * 64U);
        scales[g] = h_scale;
        if (g + 1U == groups && (groups & 1U)) scales[groups] = __float2half(0.0F);
    }
}

// Single-wave (32 threads/group, 8 elements/thread) INT8_G256 sum:
// reads scales once per wave and issues 2x coalesced loads up front for MLP over coherent RX memory.
static __global__ __launch_bounds__(32) void sum_mapped_int8_g256_w32(const float* __restrict__ local,
                                                                      const float* __restrict__ remote,
                                                                      float* __restrict__ dst,
                                                                      unsigned groups) {
    const unsigned g = blockIdx.x;
    const unsigned t = threadIdx.x;
    const std::size_t base = std::size_t{g} * 64U;
    const float l_scale = __half2float(reinterpret_cast<const __half*>(local + std::size_t{groups} * 64U)[g]);
    const float r_scale = __half2float(reinterpret_cast<const __half*>(remote + std::size_t{groups} * 64U)[g]);
    const auto* l_u32 = reinterpret_cast<const unsigned*>(local);
    const auto* r_u32 = reinterpret_cast<const unsigned*>(remote);
    const unsigned lw0 = l_u32[base + t];
    const unsigned rw0 = r_u32[base + t];
    const unsigned lw1 = l_u32[base + t + 32U];
    const unsigned rw1 = r_u32[base + t + 32U];
    auto* dst4 = reinterpret_cast<float4*>(dst);
    dst4[base + t] = sum_int8_g256_4(lw0, rw0, l_scale, r_scale);
    dst4[base + t + 32U] = sum_int8_g256_4(lw1, rw1, l_scale, r_scale);
}

static inline void launch_pack_int8_g256(hipStream_t stream, const float* src, float* dst, unsigned groups) {
    if (groups == 0U) return;
    pack_int8_g256_w32<<<groups, 32U, 0, stream>>>(src, dst, groups);
}

static inline void launch_sum_mapped_int8_g256(hipStream_t stream, const float* local, const float* remote,
                                               float* dst, unsigned groups) {
    if (groups == 0U) return;
    sum_mapped_int8_g256_w32<<<groups, 32U, 0, stream>>>(local, remote, dst, groups);
}

static __global__ __launch_bounds__(64) void pack_int8_g256(const float* __restrict__ src,
                                                            float* __restrict__ dst,
                                                            unsigned groups) {
    const unsigned g = blockIdx.x;
    const unsigned t = threadIdx.x;
    const float4 v = reinterpret_cast<const float4*>(src)[std::size_t{g} * 64U + t];
    float peak = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#if defined(__gfx1151__)
    __shared__ float wave_max[2];
#pragma unroll
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d, 32));
    if ((t & 31U) == 0U) wave_max[t >> 5] = peak;
    __syncthreads();
    const float gmax = fmaxf(wave_max[0], wave_max[1]);
#else
    __shared__ float peaks[64];
    peaks[t] = peak;
    __syncthreads();
    for (unsigned d = 32U; d; d >>= 1) {
        if (t < d) peaks[t] = fmaxf(peaks[t], peaks[t + d]);
        __syncthreads();
    }
    const float gmax = peaks[0];
#endif
    const float raw_scale = (gmax <= 65504.0F * 127.0F) ? (gmax / 127.0F) : 65504.0F;
    const __half h_scale = __float2half(fminf(65504.0F, fmaxf(raw_scale, 0x1p-24F)));
    const float inv = 1.0F / __half2float(h_scale);
    reinterpret_cast<unsigned*>(dst)[std::size_t{g} * 64U + t] = pack_int8_g256_q4(v, inv);
    if (t == 0U) {
        auto* scales = reinterpret_cast<__half*>(dst + std::size_t{groups} * 64U);
        scales[g] = h_scale;
        if (g + 1U == groups && (groups & 1U)) scales[groups] = __float2half(0.0F);
    }
}

static __global__ __launch_bounds__(64) void sum_mapped_int8_g256(const float* __restrict__ local,
                                                                  const float* __restrict__ remote,
                                                                  float* __restrict__ dst,
                                                                  unsigned groups) {
    const unsigned g = blockIdx.x;
    const unsigned t = threadIdx.x;
    const float l_scale = __half2float(reinterpret_cast<const __half*>(local + std::size_t{groups} * 64U)[g]);
    const float r_scale = __half2float(reinterpret_cast<const __half*>(remote + std::size_t{groups} * 64U)[g]);
    const unsigned lw = reinterpret_cast<const unsigned*>(local)[std::size_t{g} * 64U + t];
    const unsigned rw = reinterpret_cast<const unsigned*>(remote)[std::size_t{g} * 64U + t];
    reinterpret_cast<float4*>(dst)[std::size_t{g} * 64U + t] = sum_int8_g256_4(lw, rw, l_scale, r_scale);
}

}  // namespace strix::dist
