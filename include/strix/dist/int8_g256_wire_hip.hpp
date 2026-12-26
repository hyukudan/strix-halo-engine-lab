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

static __global__ void pack_int8_g256(const float* src, float* dst, unsigned groups) {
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
    auto q8 = [&](float x) -> unsigned {
        int q = static_cast<int>(nearbyintf(fminf(127.0F, fmaxf(-127.0F, x * inv))));
        return static_cast<unsigned>(static_cast<unsigned char>(static_cast<signed char>(q)));
    };
    reinterpret_cast<unsigned*>(dst)[std::size_t{g} * 64U + t] =
        q8(v.x) | (q8(v.y) << 8) | (q8(v.z) << 16) | (q8(v.w) << 24);
    if (t == 0U) {
        auto* scales = reinterpret_cast<__half*>(dst + std::size_t{groups} * 64U);
        scales[g] = h_scale;
        if (g + 1U == groups && (groups & 1U)) scales[groups] = __float2half(0.0F);
    }
}

static __global__ void sum_mapped_int8_g256(const float* local, const float* remote, float* dst, unsigned groups) {
    const unsigned g = blockIdx.x;
    const unsigned t = threadIdx.x;
    const float l_scale = __half2float(reinterpret_cast<const __half*>(local + std::size_t{groups} * 64U)[g]);
    const float r_scale = __half2float(reinterpret_cast<const __half*>(remote + std::size_t{groups} * 64U)[g]);
    const unsigned lw = reinterpret_cast<const unsigned*>(local)[std::size_t{g} * 64U + t];
    const unsigned rw = reinterpret_cast<const unsigned*>(remote)[std::size_t{g} * 64U + t];
    auto add_lane = [&](unsigned shift) -> float {
        const float lv = static_cast<float>(static_cast<signed char>((lw >> shift) & 0xFFU));
        const float rv = static_cast<float>(static_cast<signed char>((rw >> shift) & 0xFFU));
        return weight::scalar_float::bf16_round(l_scale * lv + r_scale * rv);
    };
    reinterpret_cast<float4*>(dst)[std::size_t{g} * 64U + t] =
        float4{add_lane(0U), add_lane(8U), add_lane(16U), add_lane(24U)};
}

}  // namespace strix::dist
