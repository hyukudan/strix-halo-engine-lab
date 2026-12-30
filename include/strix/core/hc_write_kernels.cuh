#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace strix::core {

inline constexpr unsigned kHcWriteMaxLanes = 8U;

inline constexpr bool hc_write_lanes_supported(unsigned n_lanes) noexcept {
    return n_lanes > 0U && n_lanes <= kHcWriteMaxLanes;
}

inline constexpr unsigned hc_write_blocks(unsigned H, unsigned n_lanes) noexcept {
    if (!hc_write_lanes_supported(n_lanes)) return 0U;
    if (n_lanes == 3U && (H & 3U) == 0U) return ((H >> 2U) + 255U) / 256U;
    return (H + 255U) / 256U;
}

inline unsigned hc_write_checked_blocks(unsigned H, unsigned n_lanes) {
    if (!hc_write_lanes_supported(n_lanes)) {
        throw std::invalid_argument(
            "hc_write: n_lanes=" + std::to_string(n_lanes) + " out of supported range [1, " +
            std::to_string(kHcWriteMaxLanes) + "]");
    }
    return hc_write_blocks(H, n_lanes);
}

#if defined(__CUDACC__) || defined(__HIPCC__)

template <int = 0>
__global__ void hc_write_add_batch_kernel(float *__restrict__ lanes_b, const float *__restrict__ mix,
                                          const float *__restrict__ w, const float *__restrict__ a_b,
                                          const float *__restrict__ b_b, unsigned H, unsigned n_lanes) {
    const unsigned t = blockIdx.y;
    if (n_lanes == 3U && (H & 3U) == 0U) {
        const unsigned h4 = H >> 2U;
        const unsigned j4 = blockIdx.x * blockDim.x + threadIdx.x;
        if (j4 >= h4) return;
        float4 *l0 = reinterpret_cast<float4 *>(lanes_b + std::size_t(t) * 3U * H);
        float4 *l1 = l0 + h4;
        float4 *l2 = l1 + h4;
        const float4 *a4 = reinterpret_cast<const float4 *>(a_b + std::size_t(t) * H);
        const float4 a = __ldg(a4 + j4);
        float4 y = a;
        if (b_b) {
            const float4 b = __ldg(reinterpret_cast<const float4 *>(b_b + std::size_t(t) * H) + j4);
            y.x += b.x; y.y += b.y; y.z += b.z; y.w += b.w;
        }
        const float4 o0 = l0[j4], o1 = l1[j4], o2 = l2[j4];
        const float w0 = __ldg(w + 0), w1 = __ldg(w + 1), w2 = __ldg(w + 2);
        const float m00 = __ldg(mix + 0), m01 = __ldg(mix + 1), m02 = __ldg(mix + 2);
        const float m10 = __ldg(mix + 3), m11 = __ldg(mix + 4), m12 = __ldg(mix + 5);
        const float m20 = __ldg(mix + 6), m21 = __ldg(mix + 7), m22 = __ldg(mix + 8);
        l0[j4] = make_float4(w0 * y.x + m00 * o0.x + m01 * o1.x + m02 * o2.x,
                             w0 * y.y + m00 * o0.y + m01 * o1.y + m02 * o2.y,
                             w0 * y.z + m00 * o0.z + m01 * o1.z + m02 * o2.z,
                             w0 * y.w + m00 * o0.w + m01 * o1.w + m02 * o2.w);
        l1[j4] = make_float4(w1 * y.x + m10 * o0.x + m11 * o1.x + m12 * o2.x,
                             w1 * y.y + m10 * o0.y + m11 * o1.y + m12 * o2.y,
                             w1 * y.z + m10 * o0.z + m11 * o1.z + m12 * o2.z,
                             w1 * y.w + m10 * o0.w + m11 * o1.w + m12 * o2.w);
        l2[j4] = make_float4(w2 * y.x + m20 * o0.x + m21 * o1.x + m22 * o2.x,
                             w2 * y.y + m20 * o0.y + m21 * o1.y + m22 * o2.y,
                             w2 * y.z + m20 * o0.z + m21 * o1.z + m22 * o2.z,
                             w2 * y.w + m20 * o0.w + m21 * o1.w + m22 * o2.w);
        return;
    }
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H || n_lanes == 0U || n_lanes > kHcWriteMaxLanes) return;
    float *lanes = lanes_b + std::size_t(t) * n_lanes * H;
    const float y = a_b[std::size_t(t) * H + j] + (b_b ? b_b[std::size_t(t) * H + j] : 0.f);
    float old[kHcWriteMaxLanes];
    for (unsigned i = 0; i < n_lanes; ++i) old[i] = lanes[std::size_t(i) * H + j];
    for (unsigned i = 0; i < n_lanes; ++i) {
        float acc = w[i] * y;
        for (unsigned k = 0; k < n_lanes; ++k) acc += mix[i * n_lanes + k] * old[k];
        lanes[std::size_t(i) * H + j] = acc;
    }
}

#endif

}  // namespace strix::core
