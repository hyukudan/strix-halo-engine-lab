#pragma once

#include "strix/core/dense_group_stride.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__HIPCC__) && __has_include(<hipblas/hipblas.h>)
#include <hipblas/hipblas.h>
#elif defined(__CUDACC__) && !defined(__HIPCC__) && __has_include(<cublas_v2.h>)
#include <cublas_v2.h>
#endif

namespace strix::core {

// Column-major C[m,n] = A[k,m]^T B[k,n]. All strides are in elements.
// Zero input stride shares a matrix. Only disjoint output slabs are admitted.
// The caller owns allocation bounds and must keep C separate from A and B.
struct StridedBatchedGemmPlan {
    int m, n, k, batch;
    int lda, ldb, ldc;
    std::int64_t strideA, strideB, strideC;

    enum class Call { invalid, single, folded, strided, loop };

    // Validate the last accessible byte before forming any pointer offsets.
    // Alignment applies to each matrix base, including subsequent batches.
    constexpr Call classify(std::size_t input_bytes = 2, std::size_t output_bytes = 4,
                            std::size_t alignment = 1) const {
        if (m <= 0 || n <= 0 || k <= 0 || batch <= 0 || lda < k || ldb < k || ldc < m ||
            alignment == 0 || (alignment & (alignment - 1)) != 0)
            return Call::invalid;
        const auto fits = [&](int rows, int cols, int ld, std::int64_t stride, std::size_t bytes) {
            if (stride < 0 || !bytes) return false;
            const auto span = std::uint64_t(ld) * std::uint64_t(cols - 1) + std::uint64_t(rows);
            const auto limit = std::uint64_t((std::numeric_limits<std::ptrdiff_t>::max)()) / bytes;
            if (span > limit) return false;
            if (batch == 1 || stride == 0) return true;
            const auto step = std::uint64_t(stride);
            return step >= span && step <= (limit - span) / std::uint64_t(batch - 1) &&
                   (step * bytes) % alignment == 0;
        };
        if ((batch > 1 && strideC == 0) || !fits(k, m, lda, strideA, input_bytes) ||
            !fits(k, n, ldb, strideB, input_bytes) || !fits(m, n, ldc, strideC, output_bytes))
            return Call::invalid;
        if (batch == 1) return Call::single;
        if (strideA && strideB) return Call::strided;
        if (!strideA && strideB == std::int64_t(ldb) * n && strideC == std::int64_t(ldc) * n &&
            dense_group_stride_fits((std::numeric_limits<int>::max)(), std::uint32_t(n), std::uint32_t(batch)))
            return Call::folded;
        return Call::loop;
    }
};

// Both callbacks return the backend status. The single callback also covers
// contiguous column folding and broadcasts unsupported by strided BLAS.
template<class Input, class Output, class Status, class Single, class Batched>
Status bind_strided_batched_gemm(const StridedBatchedGemmPlan& p, const Input* a, const Input* b, Output* c,
                                std::size_t alignment, Status success, Status invalid, Single single, Batched batched) {
    using Call = StridedBatchedGemmPlan::Call;
    const auto call = p.classify(sizeof(Input), sizeof(Output), alignment);
    if (call == Call::invalid || !a || !b || !c ||
        (reinterpret_cast<std::uintptr_t>(a) | reinterpret_cast<std::uintptr_t>(b) |
         reinterpret_cast<std::uintptr_t>(c)) % alignment != 0)
        return invalid;
    if (call == Call::strided) return batched(p, a, b, c);
    if (call == Call::folded) return single(p.n * p.batch, a, b, c);
    for (int i = 0; i < p.batch; ++i) {
        const auto status = single(p.n, a + i * p.strideA, b + i * p.strideB, c + i * p.strideC);
        if (status != success) return status;
    }
    return success;
}

// BF16 storage, FP32 compute/output. Scalars follow the handle's pointer mode.
// The caller supplies a handle already bound to the desired stream.
#if defined(__HIPCC__) && __has_include(<hipblas/hipblas.h>)
inline hipblasStatus_t hip_strided_batched_gemm(hipblasHandle_t h, const StridedBatchedGemmPlan& p,
    const float* alpha, const std::uint16_t* a, const std::uint16_t* b, const float* beta, float* c,
    std::size_t alignment = 1) {
    return bind_strided_batched_gemm(p, a, b, c, alignment, HIPBLAS_STATUS_SUCCESS, HIPBLAS_STATUS_INVALID_VALUE,
        [&](int n, auto x, auto y, auto z) {
            return hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, p.m, n, p.k, alpha, x, HIP_R_16BF, p.lda,
                y, HIP_R_16BF, p.ldb, beta, z, HIP_R_32F, p.ldc, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
        },
        [&](const auto& q, auto x, auto y, auto z) {
            return hipblasGemmStridedBatchedEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, q.m, q.n, q.k,
                alpha, x, HIP_R_16BF, q.lda, q.strideA, y, HIP_R_16BF, q.ldb, q.strideB,
                beta, z, HIP_R_32F, q.ldc, q.strideC, q.batch, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
        });
}
#elif defined(__CUDACC__) && !defined(__HIPCC__) && __has_include(<cublas_v2.h>)
inline cublasStatus_t cuda_strided_batched_gemm(cublasHandle_t h, const StridedBatchedGemmPlan& p,
    const float* alpha, const std::uint16_t* a, const std::uint16_t* b, const float* beta, float* c,
    std::size_t alignment = 1) {
    return bind_strided_batched_gemm(p, a, b, c, alignment, CUBLAS_STATUS_SUCCESS, CUBLAS_STATUS_INVALID_VALUE,
        [&](int n, auto x, auto y, auto z) {
            return cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, p.m, n, p.k, alpha, x, CUDA_R_16BF, p.lda,
                y, CUDA_R_16BF, p.ldb, beta, z, CUDA_R_32F, p.ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        },
        [&](const auto& q, auto x, auto y, auto z) {
            return cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, q.m, q.n, q.k,
                alpha, x, CUDA_R_16BF, q.lda, q.strideA, y, CUDA_R_16BF, q.ldb, q.strideB,
                beta, z, CUDA_R_32F, q.ldc, q.strideC, q.batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        });
}
#endif

}  // namespace strix::core
