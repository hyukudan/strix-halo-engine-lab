// MiniMax-H3-Image CUDA sm_120a GEMMs & ConvRot INT8 Quantizer.
// Reuses strix::cuda::core::ptx (cp_async16, ldsm_x4, mma_s8_accumulate, mma_bf16, mma_f16).

#include "h3_cuda_backend.hpp"
#include "h3_cuda_common.cuh"
#include "h3/gemm/ref.hpp"
#include "strix/env_flags.hpp"

#include "cuda/core/convrot_imma_gemm_kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace strix::h3::cuda {

namespace {

using namespace strix::cuda::core::convrot_imma_gemm;

std::uint32_t gemm_raster_m() {
    static const std::uint32_t v = []() -> std::uint32_t {
        const char* s = strix::envcfg::lookup_unrecorded("STRIX_H3_CUDA_RASTER_M");
        if (!s || s[0] == '\0') return 8U;
        const long val = std::strtol(s, nullptr, 10);
        return (val > 0L) ? static_cast<std::uint32_t>(val) : 8U;
    }();
    return v;
}

int gemm_tile_mode() {
    static const int v = []() -> int {
        const char* s = strix::envcfg::lookup_unrecorded("STRIX_H3_CUDA_GEMM_TILE");
        if (!s || s[0] == '\0') return 0;
        const long val = std::strtol(s, nullptr, 10);
        if (val == 1L || val == 2L) return static_cast<int>(val);
        return 0;
    }();
    return v;
}

template <bool FuseSwiGLU>
void launch_tile2(const std::int8_t* d_q, const float* d_row_scale,
                  const std::int8_t* d_w, const float* d_ch_scale,
                  std::uint32_t m, std::uint32_t n, std::uint32_t k,
                  std::uint16_t* d_y, const std::uint16_t* d_silu_table,
                  std::uint32_t raster_m, cudaStream_t s) {
    int dev = 0;
    cuda_check(cudaGetDevice(&dev), "int8_imma_gemm tile2 get device");
    static thread_local int configured_dev_mask[64] = {};
    if (dev < 0 || dev >= 64 || !configured_dev_mask[dev]) {
        auto fn = &int8_imma_gemm_tile_kernel<FuseSwiGLU, kBM2, kBN2, kThreads2, true, false, true>;
        cuda_check(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kDynSmemBytes2),
                   "int8_imma_gemm tile2 max dyn smem");
        if (dev >= 0 && dev < 64) configured_dev_mask[dev] = 1;
    }
    const std::uint32_t m_tiles = div_up(m, kBM2);
    const std::uint32_t n_tiles = div_up(n, kBN2);
    dim3 grid(m_tiles * n_tiles);
    int8_imma_gemm_tile_kernel<FuseSwiGLU, kBM2, kBN2, kThreads2, true, false, true>
        <<<grid, kThreads2, kDynSmemBytes2, s>>>(
            d_q, d_row_scale, d_w, d_ch_scale, m, n, k, d_y, d_silu_table, raster_m);
}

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

bool supports_gated_residual() { return gemm_tile_mode() == 0; }

void launch_int8_imma_gemm(const std::int8_t* d_q, const float* d_row_scale,
                           const std::int8_t* d_w, const float* d_ch_scale,
                           std::uint32_t m, std::uint32_t n, std::uint32_t k,
                           std::uint16_t* d_y, bool fuse_swiglu,
                           const std::uint16_t* d_silu_table, void* stream,
                           strix::core::GatedResidual residual) {
    if (m == 0 || n == 0 || k == 0) return;
    auto s = static_cast<cudaStream_t>(stream);
    const std::uint32_t rm = gemm_raster_m();
    const int tile_mode = gemm_tile_mode();
    if (residual.gate || residual.mod_row) {
        if (!residual.gate || !residual.mod_row || fuse_swiglu || tile_mode != 0)
            throw std::invalid_argument("unsupported gated residual GEMM");
        dim3 grid(div_up(m, kBM) * div_up(n, kBN));
        int8_imma_gemm_kernel<false, true><<<grid, kThreads, 0, s>>>(
            d_q, d_row_scale, d_w, d_ch_scale, m, n, k, d_y, nullptr, rm, residual);
    } else if (tile_mode == 2) {
        if (fuse_swiglu) launch_tile2<true>(d_q, d_row_scale, d_w, d_ch_scale, m, n, k, d_y, d_silu_table, rm, s);
        else launch_tile2<false>(d_q, d_row_scale, d_w, d_ch_scale, m, n, k, d_y, nullptr, rm, s);
    } else if (tile_mode == 1) {
        const std::uint32_t m_tiles = div_up(m, kBM);
        const std::uint32_t n_tiles = div_up(n, kBN);
        dim3 grid(m_tiles * n_tiles);
        if (fuse_swiglu) {
            int8_imma_gemm_tile_kernel<true, kBM, kBN, kThreads, true, false, false><<<grid, kThreads, 0, s>>>(
                d_q, d_row_scale, d_w, d_ch_scale, m, n, k, d_y, d_silu_table, rm);
        } else {
            int8_imma_gemm_tile_kernel<false, kBM, kBN, kThreads, true, false, false><<<grid, kThreads, 0, s>>>(
                d_q, d_row_scale, d_w, d_ch_scale, m, n, k, d_y, nullptr, rm);
        }
    } else {
        const std::uint32_t m_tiles = div_up(m, kBM);
        const std::uint32_t n_tiles = div_up(n, kBN);
        dim3 grid(m_tiles * n_tiles);
        if (fuse_swiglu) {
            int8_imma_gemm_kernel<true><<<grid, kThreads, 0, s>>>(
                d_q, d_row_scale, d_w, d_ch_scale, m, n, k, d_y, d_silu_table, rm);
        } else {
            int8_imma_gemm_kernel<false><<<grid, kThreads, 0, s>>>(
                d_q, d_row_scale, d_w, d_ch_scale, m, n, k, d_y, nullptr, rm);
        }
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
