#pragma once

// Two launches on one stream. All checks (including BF16 overflow) finish
// before any CTA can publish routed output. The only atomics are for status.
#include "moe_a8.cuh"
#include "strix/env_flags.hpp"
#include "strix/moe/ordered_commit.hpp"

namespace strix::cuda::core::moe_a8 {

inline bool commit_injection_enabled() {
    static const bool enabled = envcfg::flag("STRIX_CUDA_MOE_COMMIT_INJECT", false, EnvFlagMatch::exact);
    return enabled;
}

template<class Binding, bool RouteBF16>
__global__ __launch_bounds__(256) void merge_kernel(typename Binding::Rows v) {
    const unsigned row = blockIdx.y;
    auto* status = at(v.status, row);
    auto* header = v.csr.summary;
    if (header[0] || *status) return;
    const unsigned out = blockIdx.x * blockDim.x + threadIdx.x;
    if (out >= Binding::hidden) return;
    const auto* routes = at(v.routes, row);
    for (unsigned slot = 0; slot < Binding::top_k; ++slot) if (routes[slot] >= Binding::experts) return;

    using Word = std::conditional_t<RouteBF16, std::uint16_t, float>;
    const auto* dots = reinterpret_cast<const Word*>(at(v.rawdots, row));
    const float sum = moe_slot_merge::ordered_sum<Binding::top_k, Binding::hidden>(at(v.route_weights, row), dots, out);
    at(v.accumulation, row)[out] = canon(sum);
    if (moe_slot_merge::fails_commit(__float_as_uint(sum), true)) {
        atomicOr(status, Binding::projection_nonfinite);
        atomicOr(header, Binding::projection_nonfinite);
    }
}

template<class Binding>
__device__ __forceinline__ void commit_body(const typename Binding::Rows& v, std::uint32_t rows, std::uint32_t* record,
                                            const moe_slot_merge::CommitInjection* injection) {
    auto* header = v.csr.summary;
    const std::uint32_t failure = header[0];
    if (blockIdx.x == 0U && blockIdx.y == 0U) {
        __shared__ std::uint32_t first_bad;
        if (threadIdx.x == 0U) first_bad = rows;
        __syncthreads();
        for (std::uint32_t r = threadIdx.x; r < rows; r += blockDim.x)
            if (*at(v.status, r)) { atomicMin(&first_bad, r); break; }
        __syncthreads();
        if (threadIdx.x == 0U) {
            if (failure & 7U) {
                for (const unsigned word : {1U, 2U, 4U, 5U}) header[word] = 0U;
                for (unsigned word = 8U; word < 24U; ++word) header[word] = 0U;
            }
            if (first_bad < rows && record) {
                const std::uint32_t bits = *at(v.status, first_bad);
                if (bits != 0U && record[0] == 0U) {
                    record[1] = bits;
                    record[0] = Binding::error_domain;
                }
            }
        }
    }
    if (failure && !injection) return;
    const unsigned out = blockIdx.x * blockDim.x + threadIdx.x;
    if (out >= Binding::hidden) return;
    const unsigned row = blockIdx.y;
    // The next failed pass may read this image. Always keep the successful
    // store, bypass its reload and the private combined image on the HC path.
    const auto routed = moe_slot_merge::commit_word(failure != 0U, at(v.accumulation, row) + out, at(v.output, row)[out]);
    if (injection) injection->inject<Binding::hidden, Binding::streams>(row, out, routed);
}

template<class Binding>
__global__ __launch_bounds__(256) void commit_kernel(typename Binding::Rows v, std::uint32_t rows, std::uint32_t* record) {
    commit_body<Binding>(v, rows, record, nullptr);
}

template<class Binding>
__global__ __launch_bounds__(256) void commit_inject_kernel(typename Binding::Rows v, std::uint32_t rows, std::uint32_t* record,
                                                            moe_slot_merge::CommitInjection injection) {
    commit_body<Binding>(v, rows, record, &injection);
}

template<class Binding>
inline cudaError_t launch_merge(const typename Binding::Rows& v, std::uint32_t rows, cudaStream_t stream) {
    const dim3 grid((Binding::hidden + 255U) / 256U, rows);
    if (v.route_bf16) merge_kernel<Binding, true><<<grid, 256, 0, stream>>>(v);
    else merge_kernel<Binding, false><<<grid, 256, 0, stream>>>(v);
    return cudaGetLastError();
}

template<class Binding>
inline cudaError_t launch_commit(const typename Binding::Rows& v, std::uint32_t rows, std::uint32_t* record,
                                 cudaStream_t stream, const moe_slot_merge::CommitInjection* injection = nullptr) {
    const dim3 grid((Binding::hidden + 255U) / 256U, rows);
    if (injection) commit_inject_kernel<Binding><<<grid, 256, 0, stream>>>(v, rows, record, *injection);
    else commit_kernel<Binding><<<grid, 256, 0, stream>>>(v, rows, record);
    return cudaGetLastError();
}

} // namespace strix::cuda::core::moe_a8
