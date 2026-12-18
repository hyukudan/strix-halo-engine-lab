#pragma once
// HIP body of router-f16-wmma-v1 (contract: moe_core/router_f16_wmma.hpp): the weight image, the guarded logits on the
// shared dense FP16 WMMA core (core/f16_dense_tall.hpp launch_matrix with the Guarded store) and the exact-chain
// fallback of flagged rows.
// Launch form: narrow4 (4-tile column blocks, column-fastest grid): the column blocks of one row block share x in L2,
// and a 512-expert router at 2048 rows gives 128 CTAs (the 16-tile plan form gives 32). It is the only form this router
// builds (launch_matrix<true>: no 16-tile kernel, whose WMMA chains sit in scratch at the 256-VGPR cap), so
// STRIX_F16_MATRIX_FORM does not apply here (same bits in every form).
#include "core/f16_dense_tall.hpp"
#include "moe_core/router_f16_wmma.hpp"
#include "strix/hip/legacy_launch.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strix::moe_core::router_f16_wmma::hip {
inline constexpr unsigned kThreads = kFallbackLanes;

__device__ inline float widen(float value) { return value; }
__device__ inline float widen(std::uint16_t value) {
    return __uint_as_float(static_cast<unsigned>(value) << 16U);
}

// w16[i] = fp16_rne(w[i]) (the _Float16 cast: RNE, overflow to inf); *overflow |= 1 for a finite w whose image is not.
template <class Weight>
__global__ __launch_bounds__(kThreads) void convert_kernel(const Weight* __restrict__ w, _Float16* __restrict__ w16, std::size_t n,
                                                           unsigned* overflow) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= n) return;
    const float v = widen(w[i]);
    const _Float16 h = static_cast<_Float16>(v);
    w16[i] = h;
    if (__builtin_isfinite(v) && !__builtin_isfinite(static_cast<float>(h))) atomicOr(overflow, 1U);
}
// overflow: one zeroed device word; nonzero after the stream reaches this point = decline the matrix (load guard).
template <class Weight>
inline void convert_weights(const Weight* w, std::uint16_t* w16, std::size_t n, unsigned* overflow, hipStream_t s) {
    if (n == 0U) return;
    STRIX_HIP_LAUNCH(Rdna3Layout, convert_kernel<Weight><<<static_cast<unsigned>((n + kThreads - 1U) / kThreads), kThreads, 0, s>>>(
                                      w, reinterpret_cast<_Float16*>(w16), n, overflow));
}

// Flagged rows only: y[r][e] in the exact dense rows chain form with the FP32 weights (contract header). Every thread of
// the block runs the walk (core::f16_dense_tall::exact_rows); flags are cleared for the next call.
template <class Weight>
__global__ __launch_bounds__(kThreads) void exact_rows_kernel(const float* __restrict__ x, const Weight* __restrict__ w, float* __restrict__ y,
                                                              unsigned rows, unsigned in, unsigned experts, unsigned* flags) {
    __shared__ unsigned list[kThreads];
    __shared__ unsigned count;
    __shared__ float scratch[kThreads];
    core::f16_dense_tall::exact_rows(flags, rows, kFallbackSpan, list, &count, [&](unsigned r) __attribute__((always_inline)) {
        const float* xr = x + static_cast<std::size_t>(r) * in;
        for (unsigned e = 0; e < experts; ++e) {
            const Weight* we = w + static_cast<std::size_t>(e) * in;
#define GEMV_TREE_THREADS kThreads
#define GEMV_TREE_SCRATCH scratch
#define GEMV_TREE_WIDTH in
#define GEMV_TREE_ACTIVATION(feature) xr[feature]
#define GEMV_TREE_WEIGHT(feature) widen(we[feature])
#include "core/gemv_tree.inc"
            if (threadIdx.x == 0U) y[static_cast<std::size_t>(r) * experts + e] = scratch[0];
        }
    });
}

// Stream-ordered conversion can defer the overflow check until the row fallback.
template <int = 0>
__global__ void mark_overflow_rows(unsigned* flags, unsigned rows, const unsigned* overflow) {
    const unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows && *overflow) flags[r] = 1U;
}

inline core::f16_dense_tall::MatrixForm form() { return core::f16_dense_tall::MatrixForm::narrow4; }

// y[r][e] (stride experts) of x[r][in] (stride in). w16: convert_weights(w) without overflow; flags: rows uint32 of
// zeroed device memory (left zero). A shape outside supported() or a launch error throws.
template <class Weight>
inline void logits(const float* x, const std::uint16_t* w16, const Weight* w, float* y, std::uint32_t rows, std::uint32_t in,
                   std::uint32_t experts, unsigned* flags, hipStream_t s, const unsigned* overflow = nullptr) {
    namespace tall = core::f16_dense_tall;
    if (!supported(rows, in, experts) || w16 == nullptr || w == nullptr || flags == nullptr)
        throw std::invalid_argument("router f16 wmma: unsupported shape or missing operand");
    const tall::Guarded<tall::RawStore> store{tall::RawStore{}, flags};
    tall::launch_matrix<true>(form(), x, rows, reinterpret_cast<const _Float16*>(w16), in, experts, y, experts, store, s);
    if (overflow) {
        STRIX_HIP_LAUNCH(Rdna3Layout, mark_overflow_rows<0><<<(rows + kThreads - 1U) / kThreads, kThreads, 0, s>>>(flags, rows, overflow));
    }
    STRIX_HIP_LAUNCH(Rdna3Layout, exact_rows_kernel<Weight><<<(rows + kFallbackSpan - 1U) / kFallbackSpan, kThreads, 0, s>>>(
                                      x, w, y, rows, in, experts, flags));
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) throw std::runtime_error(std::string("router f16 wmma: ") + hipGetErrorString(e));
}
}  // namespace strix::moe_core::router_f16_wmma::hip
