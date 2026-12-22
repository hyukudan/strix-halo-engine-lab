// MiniMax-H3-Image CUDA sm_120a GEMMs & ConvRot INT8 Quantizer.
// Reuses strix::cuda::core::ptx (cp_async16, ldsm_x4, mma_s8_accumulate, mma_bf16, mma_f16).

#include "h3_cuda_backend.hpp"
#include "h3_cuda_common.cuh"
#include "h3/gemm/ref.hpp"

#include "cuda/core/convrot_imma_gemm_kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace strix::h3::cuda {

namespace {

using namespace strix::cuda::core::convrot_imma_gemm;

}  // namespace

void launch_convrot_quantize(const std::uint16_t* d_x, std::uint64_t x_ld,
                             std::uint32_t rows, std::uint32_t k,
                             std::int8_t* d_q, float* d_scale,
                             unsigned* d_flushed, void* stream) {
    if (rows == 0 || k == 0) return;
    auto s = static_cast<cudaStream_t>(stream);
    if (k <= 8192U) {
        convrot_quantize_kernel<2U><<<rows, 256, 0, s>>>(d_x, x_ld, k, d_q, d_scale, d_flushed);
    } else {
        convrot_quantize_kernel<2U><<<rows, 512, 0, s>>>(d_x, x_ld, k, d_q, d_scale, d_flushed);
    }
    check_launch("convrot_quantize");
}

void launch_int8_imma_gemm(const std::int8_t* d_q, const float* d_row_scale,
                           const std::int8_t* d_w, const float* d_ch_scale,
                           std::uint32_t m, std::uint32_t n, std::uint32_t k,
                           std::uint16_t* d_y, bool fuse_swiglu,
                           const std::uint16_t* d_silu_table, void* stream) {
    if (m == 0 || n == 0 || k == 0) return;
    auto s = static_cast<cudaStream_t>(stream);
    const std::uint32_t m_tiles = div_up(m, kBM);
    const std::uint32_t n_tiles = div_up(n, kBN);
    dim3 grid(m_tiles * n_tiles);
    if (fuse_swiglu) {
        int8_imma_gemm_kernel<true><<<grid, kThreads, 0, s>>>(d_q, d_row_scale, d_w, d_ch_scale, m, n, k, d_y, d_silu_table);
    } else {
        int8_imma_gemm_kernel<false><<<grid, kThreads, 0, s>>>(d_q, d_row_scale, d_w, d_ch_scale, m, n, k, d_y, nullptr);
    }
    check_launch("int8_imma_gemm");
}

void launch_bf16_mma_linear(const std::uint16_t* d_x, std::uint32_t m,
                            const std::uint16_t* d_w, const std::uint16_t* d_b,
                            std::uint32_t n, std::uint32_t k,
                            std::uint16_t* d_y, void* stream) {
    if (m == 0 || n == 0 || k == 0) return;
    auto s = static_cast<cudaStream_t>(stream);
    dim3 grid(div_up(n, kFBN), div_up(m, kFBM));
    fp16_bf16_mma_linear_kernel<false><<<grid, kFThreads, 0, s>>>(d_x, m, d_w, d_b, n, k, d_y);
    check_launch("bf16_mma_linear");
}

void launch_f16_mma_linear(const std::uint16_t* d_x, std::uint32_t m,
                           const std::uint16_t* d_w, const std::uint16_t* d_b,
                           std::uint32_t n, std::uint32_t k,
                           std::uint16_t* d_y, void* stream) {
    if (m == 0 || n == 0 || k == 0) return;
    auto s = static_cast<cudaStream_t>(stream);
    dim3 grid(div_up(n, kFBN), div_up(m, kFBM));
    fp16_bf16_mma_linear_kernel<true><<<grid, kFThreads, 0, s>>>(d_x, m, d_w, d_b, n, k, d_y);
    check_launch("f16_mma_linear");
}

}  // namespace strix::h3::cuda
