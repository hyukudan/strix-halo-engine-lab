// MiniMax-H3-Image CUDA sm_120a block glue kernels (K3-K6).
// Clean CUDA equivalents of src/h3/block/glue.hip.

#include "h3_cuda_backend.hpp"
#include "h3_cuda_common.cuh"

#include "cuda/core/dit_block_glue_kernels.cuh"
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace strix::h3::cuda {

namespace {

using namespace strix::cuda::core::dit_block_glue;

}  // namespace

void launch_rmsnorm_mod(const std::uint16_t* x, const std::uint16_t* w,
                        const std::uint32_t* mod_row, const std::uint16_t* s1,
                        const std::uint16_t* shift, std::uint32_t rows,
                        std::uint32_t n, float eps, std::uint16_t* h, void* stream) {
    if (rows == 0 || n == 0) return;
    rmsnorm_mod_kernel<<<div_up(rows, kRmsWarpsPerBlock), kRmsWarpsPerBlock * 32U, 0, static_cast<cudaStream_t>(stream)>>>(
        x, w, mod_row, s1, shift, rows, n, eps, h);
    check_launch("rmsnorm_mod");
}

void launch_gate_residual(std::uint16_t* x, const std::uint16_t* o,
                          const std::uint32_t* mod_row, const std::uint16_t* g,
                          std::uint32_t rows, std::uint32_t n, void* stream) {
    if (rows == 0 || n == 0) return;
    const std::uint32_t grid_y = (rows < 65535U) ? rows : 65535U;
    const bool vec8 =
        ((n & 7U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(x) & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(o) & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(g) & 15U) == 0U);
    if (vec8) {
        dim3 grid(div_up(n >> 3U, 256U), grid_y);
        gate_residual_vec8_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            x, o, mod_row, g, rows, n);
    } else {
        dim3 grid(div_up(n, 256U), grid_y);
        gate_residual_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            x, o, mod_row, g, rows, n);
    }
    check_launch("gate_residual");
}

void launch_qk_norm_rope(const std::uint16_t* qkv, std::uint32_t S,
                         const std::uint16_t* qw, const std::uint16_t* kw,
                         const std::uint16_t* c, const std::uint16_t* s,
                         float eps, std::uint16_t* q, std::uint16_t* k, void* stream) {
    if (S == 0) return;
    dim3 grid(S, (2U * kHeads + 7U) / 8U);
    qk_norm_rope_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        qkv, S, qw, kw, c, s, eps, q, k);
    check_launch("qk_norm_rope");
}

void launch_transpose_v(const std::uint16_t* qkv, std::uint32_t S,
                        std::uint16_t* vt, std::uint64_t vt_pitch, void* stream) {
    if (S == 0) return;
    dim3 grid(div_up(S, 32), kHeads);
    transpose_v_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(qkv, S, vt, vt_pitch);
    check_launch("transpose_v");
}

void launch_add_residual(std::uint16_t* x, const std::uint16_t* o,
                         std::uint64_t n, void* stream) {
    if (n == 0) return;
    add_residual_kernel<<<div_up(n, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(x, o, n);
    check_launch("add_residual");
}

void launch_swiglu(const std::uint16_t* f1, std::uint32_t rows, std::uint32_t ffn,
                   const std::uint16_t* silu_table, std::uint16_t* out, void* stream) {
    if (rows == 0) return;
    const std::uint64_t total = static_cast<std::uint64_t>(rows) * ffn;
    swiglu_kernel<<<div_up(total, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        f1, rows, ffn, silu_table, out);
    check_launch("swiglu");
}

void launch_linear_f64(const float* x, std::uint32_t x_rs, std::uint32_t m,
                       const float* w, const float* b, std::uint32_t n,
                       std::uint32_t k, float* y, void* stream) {
    if (m == 0 || n == 0) return;
    dim3 grid(div_up(n, kF64TileN), div_up(m, kF64TileM));
    linear_f64_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, x_rs, m, w, b, n, k, y);
    check_launch("linear_f64");
}

void launch_mod_vectors(const float* ada, std::uint32_t rows,
                        std::uint16_t* const out[6], void* stream) {
    if (rows == 0) return;
    ModPtrs6 mp{};
    for (int i = 0; i < 6; ++i) mp.p[i] = out[i];
    const std::uint64_t total = static_cast<std::uint64_t>(rows) * kHidden;
    mod_vectors_kernel<<<div_up(total, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(ada, rows, mp);
    check_launch("mod_vectors");
}

void launch_patch_proj(const float* rows, std::uint32_t m, std::uint32_t k,
                       const float* w, const float* b,
                       const std::int32_t* dst_row, std::uint16_t* h, void* stream) {
    if (m == 0) return;
    const std::uint64_t total = static_cast<std::uint64_t>(m) * kHidden;
    patch_proj_kernel<<<div_up(total, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        rows, m, k, w, b, dst_row, h);
    check_launch("patch_proj");
}

void launch_final_mod(const std::uint16_t* x, std::uint32_t row0, std::uint32_t m,
                      const std::uint16_t* w, const float* shift,
                      const float* scale, float eps, float* f, void* stream) {
    if (m == 0) return;
    final_mod_kernel<<<div_up(m, 8), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, row0, m, w, shift, scale, eps, f);
    check_launch("final_mod");
}

}  // namespace strix::h3::cuda
