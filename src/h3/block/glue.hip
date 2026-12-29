// Bind the block's shapes and schedules to the shared device operations.
#include "h3/block/glue.hpp"
#include "strix/env_flags.hpp"

#include <hip/hip_runtime.h>

#include "attn_core/split_bf16_qkv_hip.hpp"
#include "core/ascending_dense_device.hpp"
#include "core/bf16_residual_device.hpp"
#include "ops/glu/table_bf16_device.hpp"

#include <cstdio>
#include <cstdlib>

namespace strix::h3::block::gpu {

namespace {

constexpr std::uint32_t kHidden = 5376, kHeads = 56, kHeadDim = 128, kRotaryHalf = 48;

void check_launch(const char* what) {
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        std::fprintf(stderr, "h3 glue: %s launch failed: %s\n", what, hipGetErrorString(e));
        std::abort();
    }
}
unsigned blocks_for(std::uint64_t n, unsigned per) { return static_cast<unsigned>((n + per - 1) / per); }

}  // namespace

void launch_rmsnorm_mod(const std::uint16_t* x, const std::uint16_t* w, const std::uint32_t* mod_row, const std::uint16_t* s1,
    const std::uint16_t* shift, std::uint32_t rows, std::uint32_t n, float eps, std::uint16_t* h, void* stream) {
    if (n % 32U || rows == 0) return;
    hipLaunchKernelGGL(ops::norm::rmsnorm_mod_kernel, dim3(blocks_for(rows, 8)), dim3(256), 0, static_cast<hipStream_t>(stream), x, w, mod_row, s1,
        shift, rows, n, eps, h);
    check_launch("rmsnorm_mod");
}
void launch_gate_residual(std::uint16_t* x, const std::uint16_t* o, const std::uint32_t* mod_row, const std::uint16_t* g,
    std::uint32_t rows, std::uint32_t n, void* stream) {
    if (rows == 0) return;
    hipLaunchKernelGGL(core::add_bf16_gated_residual_kernel, dim3(blocks_for(static_cast<std::uint64_t>(rows) * n, 256)), dim3(256), 0,
        static_cast<hipStream_t>(stream), x, o, mod_row, g, rows, n);
    check_launch("gate_residual");
}
void launch_qk_norm_rope(const std::uint16_t* qkv, std::uint32_t S, const std::uint16_t* qw, const std::uint16_t* kw,
    const std::uint16_t* c, const std::uint16_t* s, float eps, std::uint16_t* q, std::uint16_t* k, void* stream,
    std::uint32_t* head_sumsq_max) {
    if (S == 0) return;
    hipLaunchKernelGGL(HIP_KERNEL_NAME(attn_core::split_qk_norm_rope_kernel<kHeads, kHeadDim, kRotaryHalf>), dim3(S, 2U * kHeads / 8U), dim3(256), 0, static_cast<hipStream_t>(stream), qkv, S, qw, kw, c, s,
        eps, q, k, head_sumsq_max);
    check_launch("qk_norm_rope");
}
void launch_transpose_v(const std::uint16_t* qkv, std::uint32_t S, std::uint16_t* vt, std::uint64_t vt_pitch, void* stream) {
    if (S == 0) return;
    if (strix::envcfg::h3_v_tile64())
        hipLaunchKernelGGL(HIP_KERNEL_NAME(attn_core::transpose_packed_v_kernel<kHeads, kHeadDim, 64>),
            dim3(blocks_for(S, 64), kHeads), dim3(256), 0, static_cast<hipStream_t>(stream), qkv, S, vt, vt_pitch);
    else
        hipLaunchKernelGGL(HIP_KERNEL_NAME(attn_core::transpose_packed_v_kernel<kHeads, kHeadDim>), dim3(blocks_for(S, 128), kHeads), dim3(256), 0, static_cast<hipStream_t>(stream), qkv, S, vt, vt_pitch);
    check_launch("transpose_v");
}
void launch_add_residual(std::uint16_t* x, const std::uint16_t* o, std::uint64_t n, void* stream) {
    if (n == 0) return;
    hipLaunchKernelGGL(core::add_bf16_residual_kernel, dim3(blocks_for(n, 256)), dim3(256), 0, static_cast<hipStream_t>(stream), x, o, n);
    check_launch("add_residual");
}
void launch_bf16_linear(const std::uint16_t* x, std::uint32_t m, const std::uint16_t* w, const std::uint16_t* b, std::uint32_t n,
    std::uint32_t k, std::uint16_t* y, void* stream) {
    if (m == 0) return;
    hipLaunchKernelGGL(HIP_KERNEL_NAME(core::dense_ascending_kernel<std::uint16_t>), dim3(blocks_for(n, 64), blocks_for(m, 64)), dim3(256), 0, static_cast<hipStream_t>(stream), x, m, w, b,
        n, k, y, static_cast<const std::int32_t*>(nullptr));
    check_launch("bf16_linear");
}
void launch_swiglu(const std::uint16_t* f1, std::uint32_t rows, std::uint32_t ffn, const std::uint16_t* silu_table,
    std::uint16_t* out, void* stream) {
    if (rows == 0) return;
    hipLaunchKernelGGL(ops::glu::swiglu_bf16_table_kernel, dim3(blocks_for(static_cast<std::uint64_t>(rows) * ffn, 256)), dim3(256), 0,
        static_cast<hipStream_t>(stream), f1, rows, ffn, silu_table, out);
    check_launch("swiglu");
}
void launch_linear_f64(const float* x, std::uint32_t x_rs, std::uint32_t m, const float* w, const float* b, std::uint32_t n,
    std::uint32_t k, float* y, void* stream) {
    if (m == 0) return;
    hipLaunchKernelGGL(core::dense_fp64_accumulate_kernel, dim3(blocks_for(static_cast<std::uint64_t>(m) * n, 256)), dim3(256), 0,
        static_cast<hipStream_t>(stream), x, x_rs, m, w, b, n, k, y);
    check_launch("linear_f64");
}
void launch_mod_vectors(const float* ada, std::uint32_t rows, std::uint16_t* const out[6], void* stream) {
    constexpr unsigned kModulationSegments = 6;
    ops::norm::ModOut<kModulationSegments> o;
    for (unsigned j = 0; j < kModulationSegments; ++j) o.p[j] = out[j];
    hipLaunchKernelGGL(HIP_KERNEL_NAME(ops::norm::modulation_vectors_kernel<kHidden, kModulationSegments, (1U << 1U) | (1U << 4U)>), dim3(blocks_for(static_cast<std::uint64_t>(rows) * kHidden, 256)), dim3(256), 0,
        static_cast<hipStream_t>(stream), ada, rows, o);
    check_launch("mod_vectors");
}
void launch_patch_proj(const float* rows, std::uint32_t m, std::uint32_t k, const float* w, const float* b,
    const std::int32_t* dst_row, std::uint16_t* h, void* stream) {
    if (m == 0) return;
    hipLaunchKernelGGL(HIP_KERNEL_NAME(core::dense_ascending_kernel<float, kHidden>), dim3(blocks_for(kHidden, 64), blocks_for(m, 64)), dim3(256), 0, static_cast<hipStream_t>(stream),
        rows, m, w, b, kHidden, k, h, dst_row);
    check_launch("patch_proj");
}
void launch_final_mod(const std::uint16_t* x, std::uint32_t row0, std::uint32_t m, const std::uint16_t* w, const float* shift,
    const float* scale, float eps, float* f, void* stream) {
    if (m == 0) return;
    hipLaunchKernelGGL(HIP_KERNEL_NAME(ops::norm::final_modulation_kernel<kHidden>), dim3(blocks_for(m, 8)), dim3(256), 0, static_cast<hipStream_t>(stream), x, row0, m, w, shift, scale,
        eps, f);
    check_launch("final_mod");
}

void launch_row_rms_debug(const std::uint16_t* x, std::uint32_t rows, std::uint32_t n, float eps, float* ss, float* inv, void* stream) {
    hipLaunchKernelGGL(ops::norm::cascade_rms_debug_kernel, dim3(blocks_for(rows, 8)), dim3(256), 0, static_cast<hipStream_t>(stream), x, rows, n, eps, ss, inv);
    check_launch("row_rms_debug");
}

}  // namespace strix::h3::block::gpu
