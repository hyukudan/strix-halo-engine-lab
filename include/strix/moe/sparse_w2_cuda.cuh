#pragma once

#include "strix/moe/sparse_w2.hpp"
#include <cuda_runtime.h>
#include <vector>

namespace strix::moe {

// Host staging for separate device planes. Regrouping scales is lossy.
struct W2ColPlanes {
    W2ColLayout layout;
    std::vector<std::uint8_t> codes, scales;
};

[[nodiscard]] inline W2ColPlanes prepare_w2_col(
    std::span<const std::uint8_t> codes, std::span<const std::uint8_t> scales,
    std::size_t experts, std::size_t rows, std::size_t cols) {
    const auto layout = make_w2_col_layout(experts, rows, cols);
    if (codes.size() != layout.total_codes_bytes || scales.size() != layout.total_scales_bytes)
        throw std::invalid_argument("prepare_w2_col: wrong plane sizes");
    W2ColPlanes out{layout, std::vector<std::uint8_t>(codes.size()),
                    std::vector<std::uint8_t>(scales.size())};
    transpose_mxfp4_row_to_col(codes, scales, out.codes, out.scales, layout);
    return out;
}

#if defined(__CUDACC__)
namespace sparse_w2_detail {
template<bool Pdl>
__global__ void pack_mask(const float* h, std::uint32_t* mask, unsigned mid, unsigned words) {
#if CUDART_VERSION >= 12000 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (Pdl) cudaGridDependencySynchronize();
#endif
    const unsigned lane = threadIdx.x & 31U;
    const unsigned word = blockIdx.x * (blockDim.x / 32U) + threadIdx.x / 32U;
    if (word >= words) return;
    const unsigned col = word * 32U + lane;
    const bool active = col < mid && (__float_as_uint(h[std::size_t(blockIdx.y) * mid + col])
                                      & 0x7fffffffU) != 0;
    const unsigned bits = __ballot_sync(0xffffffffU, active);
    if (lane == 0) mask[std::size_t(blockIdx.y) * words + word] = bits;
}
} // namespace sparse_w2_detail

// Enqueue after post-activation W1 on the same stream. Each slot overwrites
// mask_words(mid) words, including zero tail bits. Both signs of zero are inactive.
// PDL requires a native sm_120a build. Early launch requires a producer trigger.
[[nodiscard]] inline cudaError_t launch_w1_nz_mask(
    const float* d_h, std::uint32_t* d_h_nz_mask, unsigned slots, unsigned mid,
    cudaStream_t stream, bool pdl = false) {
    if (!d_h || !d_h_nz_mask || !slots || slots > 65535U || !mid)
        return cudaErrorInvalidValue;
    const auto words = static_cast<unsigned>(mask_words(mid));
    const dim3 grid((words + 7U) / 8U, slots);
    if (!pdl) {
        sparse_w2_detail::pack_mask<false><<<grid, 256, 0, stream>>>(d_h, d_h_nz_mask, mid, words);
        return cudaGetLastError();
    }
#if CUDART_VERSION >= 12000
    int device, major, minor;
    auto status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    status = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (status != cudaSuccess) return status;
    status = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    if (status != cudaSuccess) return status;
    if (major != 12 || minor != 0) return cudaErrorNotSupported;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(256);
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, sparse_w2_detail::pack_mask<true>, d_h, d_h_nz_mask, mid, words);
#else
    return cudaErrorNotSupported;
#endif
}
#endif
} // namespace strix::moe
