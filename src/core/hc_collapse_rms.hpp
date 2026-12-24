#pragma once
// Shared HIP launch for the final mix, collapse and wide RMS stages of a hyper-connection site.
#if defined(__HIPCC__)
#include "strix/hip/legacy_intrinsics.hpp"

#include "core/hc_core.hpp"
#include "ops/norm/norm_device.hpp"

namespace strix::core::hc {

// Finalize the mixes on the first wave, then use the wide RMS block's original lane ownership and reduction tree.
// Optional NormStore runs inside rmsnorm_row's output store (e.g. ops::a8::NormStore for A8 activation rows; default
// ops::norm::NoStore writes the FP32 output only).
template <Spec S, Store CollapseStore, class Norm, unsigned Hidden, MixEpsilon Epsilon, class M,
          class NormStore = ops::norm::NoStore>
__global__ __launch_bounds__(256) void mix_collapse_rms_kernel(
    const float* stream, const float* partial, const float* base, const float* scale, unsigned iters, float hc_eps,
    float mix_eps, const typename Norm::Scale* gain, float rms_eps, M* mixes, float* output,
    NormStore norm_store = {}) {
    constexpr unsigned lanes = 256U;
    constexpr unsigned flat = Hidden * S.streams;
    constexpr unsigned chunks = (flat + chunk - 1U) / chunk;
    static_assert(Hidden > lanes && flat % wave == 0U);
    static_assert(Norm::reduction_order == ops::norm::ReductionOrder::lane_strided_fma_lds_halving);
    __shared__ float collapsed[Hidden];
    __shared__ float sums[lanes];
    const unsigned row = blockIdx.x;
    if (threadIdx.x < wave)
        mix_final_wave<S, Epsilon>(partial, base, scale, flat, chunks, iters, hc_eps, mix_eps, mixes, row);
    __syncthreads();
    const float* x = stream + std::size_t{row} * flat;
    for (unsigned i = threadIdx.x; i < Hidden; i += lanes)
        collapsed[i] = ::strix::hc::collapse_at(x, Hidden, i, mixes[row].pre, S.streams, CollapseStore);
    // Each lane reads the same columns it wrote, before the RMS reduction's block barrier.
    float* const row_out = ops::norm::replaces_row_store<NormStore> ? nullptr : output + std::size_t{row} * Hidden;
    ops::norm::rmsnorm_row<Norm, lanes, false>(sums, collapsed, nullptr, nullptr, gain, 0, Hidden, rms_eps,
        row_out, std::size_t{row} * Hidden, norm_store);
}

template <Spec S, Store CollapseStore, class Norm, unsigned Hidden, MixEpsilon Epsilon = MixEpsilon::inside_sqrt,
          class M, class NormStore = ops::norm::NoStore>
hipError_t enqueue_mix_collapse_rms(const float* stream, const FnElem<S>* fn, const float* base, const float* scale,
                                    unsigned rows, unsigned iters, float hc_eps, float mix_eps,
                                    const typename Norm::Scale* gain, float rms_eps, M* mixes, float* partial,
                                    float* output, hipStream_t s, NormStore norm_store = {}) {
    constexpr unsigned flat = Hidden * S.streams, chunks = (flat + chunk - 1U) / chunk;
    hipLaunchKernelGGL((mix_partial_kernel<S>), dim3(chunks, (rows + mix_tile - 1U) / mix_tile),
                       dim3(wave * mix_waves<S>), 0, s, stream, fn, Hidden, rows, chunks, partial);
    if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    hipLaunchKernelGGL((mix_collapse_rms_kernel<S, CollapseStore, Norm, Hidden, Epsilon, M, NormStore>), dim3(rows),
                       dim3(256), 0, s, stream, partial, base, scale, iters, hc_eps, mix_eps, gain, rms_eps, mixes,
                       output, norm_store);
    return hipGetLastError();
}

}  // namespace strix::core::hc
#endif
