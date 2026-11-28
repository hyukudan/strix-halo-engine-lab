#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strix::cuda::core {
namespace {

constexpr int kExportThreads = 256;

template <class View>
__global__ __launch_bounds__(kExportThreads) void export_window_kernel(View v) {
    const std::uint32_t t = threadIdx.x, n = v.rows * v.top_k;
    for (std::uint32_t i = t; i < n; i += kExportThreads) { v.host_ids[i] = v.ids[i]; v.host_weights[i] = v.weights[i]; }
    const std::uint32_t code_words = v.rows * v.hidden / 16U, groups = v.rows * v.hidden / 32U;
    const auto* src = reinterpret_cast<const int4*>(v.codes);
    auto* dst = reinterpret_cast<int4*>(v.host_codes);
    for (std::uint32_t i = t; i < code_words; i += kExportThreads) dst[i] = src[i];
    for (std::uint32_t i = t; i < groups; i += kExportThreads) v.host_deltas[i] = v.deltas[i];
    __threadfence_system();
    __syncthreads();
    if (t == 0U) {
        __threadfence_system();
        *v.flag = v.sequence;
    }
}

}  // namespace

template <class View>
cudaError_t launch_export_window(const View& view, cudaStream_t stream) {
    export_window_kernel<View><<<1, kExportThreads, 0, stream>>>(view);
    return cudaGetLastError();
}

}  // namespace strix::cuda::core
