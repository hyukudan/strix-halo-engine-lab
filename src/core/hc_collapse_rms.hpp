#pragma once
// Shared HIP launch for the final mix, collapse and wide RMS stages of a hyper-connection site.
#if defined(__HIPCC__)
#include "strix/hip/legacy_intrinsics.hpp"

#include "core/hc_core.hpp"
#include "strix/hip/core/hc_x16_writer.cuh"
#include "ops/norm/norm_device.hpp"

namespace strix::core::hc {

// Register-resident collapse + 256-lane FMA LDS-halving RMSNorm + optional NormStore (zero collapsed[Hidden] LDS
// footprint; exact kRegs = ceil(Hidden/256) VGPRs instead of kRowRegs=32, 0-ULP identical to collapse + rmsnorm_row).
template <Spec NextS, Store CollapseStore, class Norm, unsigned Hidden, class NormStore = ops::norm::NoStore>
__device__ __forceinline__ void collapse_rms_norm_row(float* sums, const float* row_stream, const float* pre,
                                                      const typename Norm::Scale* gain, float rms_eps, unsigned row,
                                                      float* output, NormStore norm_store = {}) {
    constexpr unsigned lanes = 256U;
    constexpr unsigned kRegs = (Hidden + lanes - 1U) / lanes;
    constexpr bool weighted = !requires(float vx, typename Norm::ScaleFormat f) { Norm::finish(vx, f); };
    static_assert(Norm::reduction_order == ops::norm::ReductionOrder::lane_strided_fma_lds_halving);

    float p[NextS.streams];
#pragma unroll
    for (unsigned c = 0; c < NextS.streams; ++c) p[c] = pre[c];

    float* const row_out = ops::norm::replaces_row_store<NormStore> ? nullptr : output + std::size_t{row} * Hidden;
    // Bind chunked x16 output once for both register and wide-row schedules.
    const auto store = [&]() {
        if constexpr (requires { norm_store.template bind_hc_row<Hidden>(row, output); })
            return norm_store.template bind_hc_row<Hidden>(row, output);
        else
            return norm_store;
    }();
    const std::size_t row_base = std::size_t{row} * Hidden;

    if constexpr (kRegs <= kFusedRmsRegs) {
        float v[kRegs];
        float wv[kRegs];
#pragma unroll
        for (unsigned k = 0; k < kRegs; ++k) {
            const unsigned i = threadIdx.x + k * lanes;
            v[k] = (i < Hidden) ? ::strix::hc::collapse_at(row_stream, Hidden, i, p, NextS.streams, CollapseStore)
                                : 0.0F;
        }
        float a = 0.0F;
#pragma unroll
        for (unsigned k = 0; k < kRegs; ++k) {
            const unsigned i = threadIdx.x + k * lanes;
            if (i < Hidden) a = ops::norm::square_step<ops::norm::square_form_of<Norm>()>(a, v[k]);
        }
#pragma unroll
        for (unsigned k = 0; k < kRegs; ++k) wv[k] = 1.0F;
        if constexpr (weighted) {
            if (gain != nullptr) {
#pragma unroll
                for (unsigned k = 0; k < kRegs; ++k) {
                    const unsigned i = threadIdx.x + k * lanes;
                    wv[k] = (i < Hidden) ? Norm::load(gain, 0, i) : 1.0F;
                }
            }
        }
        const float ss = rms_lds_halving_core<lanes>(sums, a);
        const float r = Norm::inv_sqrt(ss / static_cast<float>(Hidden) + rms_eps);
#pragma unroll
        for (unsigned k = 0; k < kRegs; ++k) {
            const unsigned i = threadIdx.x + k * lanes;
            if (i < Hidden) ops::norm::rmsnorm_emit<Norm>(gain, 0, row_out, row_base, store, i, v[k], r, wv[k]);
        }
        return;
    }

    float a = 0.0F;
    for (unsigned i = threadIdx.x; i < Hidden; i += lanes) {
        const float cv = ::strix::hc::collapse_at(row_stream, Hidden, i, p, NextS.streams, CollapseStore);
        a = ops::norm::square_step<ops::norm::square_form_of<Norm>()>(a, cv);
    }
    const float ss = rms_lds_halving_core<lanes>(sums, a);
    const float r = Norm::inv_sqrt(ss / static_cast<float>(Hidden) + rms_eps);
    for (unsigned i = threadIdx.x; i < Hidden; i += lanes) {
        const float cv = ::strix::hc::collapse_at(row_stream, Hidden, i, p, NextS.streams, CollapseStore);
        float wi = 1.0F;
        if constexpr (weighted) wi = gain ? Norm::load(gain, 0, i) : 1.0F;
        ops::norm::rmsnorm_emit<Norm>(gain, 0, row_out, row_base, store, i, cv, r, wi);
    }
}

// Finalize the mixes on the first wave, then run register-resident collapse + wide RMS (+ optional NormStore).
// Optional NormStore runs inside rmsnorm_emit (e.g. ops::a8::NormStore for A8 activation rows; default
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
    __shared__ float sums[lanes];
    __shared__ float s_pre[S.streams];
    const unsigned row = blockIdx.x;
    if (threadIdx.x < wave)
        mix_final_wave<S, Epsilon>(partial, base, scale, flat, chunks, iters, hc_eps, mix_eps, mixes, row, s_pre);
    __syncthreads();
    collapse_rms_norm_row<S, CollapseStore, Norm, Hidden, NormStore>(
        sums, stream + std::size_t{row} * flat, s_pre, gain, rms_eps, row, output, norm_store);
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

// Single-kernel fused boundary with NormTraits + optional NormStore (1 row / 256-thread WG): eliminates the
// stream_out UMA round-trip on wide prefill batches where stream_out exceeds MALL while preserving 0-ULP parity.
// Keeps collapsed values in registers (zero collapsed[Hidden] LDS footprint, exact kRegs = ceil(Hidden/256)).
template <Spec ExpandS, Spec NextS, Store CollapseStore, class Norm, unsigned Hidden, MixEpsilon Epsilon,
          class MPrev, class MNext, class Sub, bool Packed = false, class NormStore = ops::norm::NoStore>
__global__ __launch_bounds__(256) void expand_mix_collapse_rms_norm_kernel(
    Sub sub, const float* residual, const MPrev* prev_mixes, const FnElem<NextS>* __restrict__ next_fn,
    const float* __restrict__ next_base, const float* __restrict__ next_scale, unsigned next_iters, float next_hc_eps,
    float next_mix_eps, const typename Norm::Scale* gain, float rms_eps, float* stream_out,
    MNext* next_mixes, float* output, NormStore norm_store = {}) {
    static_assert(ExpandS.post_rows() != 0U && ExpandS.streams == NextS.streams);
    constexpr unsigned lanes = 256U;
    constexpr unsigned flat = Hidden * NextS.streams;
    constexpr unsigned chunks = (flat + chunk - 1U) / chunk;
    constexpr unsigned kPasses = (mix_rows<NextS> + kFusedDotWaves - 1U) / kFusedDotWaves;
    static_assert(Hidden > lanes && flat % wave == 0U);
    static_assert(Norm::reduction_order == ops::norm::ReductionOrder::lane_strided_fma_lds_halving);

    __shared__ float s_x[2][chunk];
    __shared__ float s_d[mix_waves<NextS>];
    __shared__ float sums[lanes];
    __shared__ float s_pre[NextS.streams];

    const unsigned w = threadIdx.x / wave;
    const unsigned l = threadIdx.x % wave;
    const unsigned row = blockIdx.x;

    float d_sum[kPasses];
#pragma unroll
    for (unsigned p = 0; p < kPasses; ++p) d_sum[p] = 0.0F;
    float sq_sum = 0.0F;

    for (unsigned c = 0; c < chunks; ++c) {
        const unsigned c0 = c * chunk;
        const unsigned len = (c0 + chunk < flat) ? chunk : (flat - c0);
        const unsigned k_count = len / wave;
        const unsigned k0 = c0 / Hidden;
        const unsigned i0 = c0 - k0 * Hidden;
        float* sx = s_x[c & 1U];
        float* out_r = stream_out + static_cast<std::size_t>(row) * flat + c0;

        float f[kPasses][chunk_k];
#pragma unroll
        for (unsigned p = 0; p < kPasses; ++p) {
            const unsigned m = p * kFusedDotWaves + w;
#pragma unroll
            for (unsigned k = 0; k < chunk_k; ++k) {
                f[p][k] = (m < mix_rows<NextS> && k < k_count)
                              ? fn_value<NextS>(next_fn, static_cast<std::size_t>(m) * flat + c0 + k * wave + l)
                              : 0.0F;
            }
        }
        for (unsigned idx = threadIdx.x; idx < len; idx += lanes) {
            unsigned k_stream;
            unsigned i;
            if constexpr (Hidden >= chunk) {
                i = i0 + idx;
                k_stream = k0;
                if (i >= Hidden) {
                    i -= Hidden;
                    ++k_stream;
                }
            } else {
                const unsigned flat_idx = c0 + idx;
                k_stream = flat_idx / Hidden;
                i = flat_idx % Hidden;
            }
            const float val = copy_value<ExpandS, Packed>(sub, residual, prev_mixes, row, k_stream, i, Hidden);
            out_r[idx] = val;
            sx[idx] = val;
        }
        hc_lds_barrier();

        float xv[chunk_k];
#pragma unroll
        for (unsigned k = 0; k < chunk_k; ++k) xv[k] = (k < k_count) ? sx[k * wave + l] : 0.0F;

#pragma unroll
        for (unsigned p = 0; p < kPasses; ++p) {
            const unsigned m = p * kFusedDotWaves + w;
            if (m < mix_rows<NextS>) {
                float acc = 0.0F;
#pragma unroll
                for (unsigned k = 0; k < chunk_k; ++k)
                    if (k < k_count) acc = acc + f[p][k] * xv[k];
                acc = butterfly(acc);
                if (l == 0U) d_sum[p] = d_sum[p] + acc;
            }
        }
        if (w == 0U) {
            float sq = 0.0F;
#pragma unroll
            for (unsigned k = 0; k < chunk_k; ++k)
                if (k < k_count) sq = sq + xv[k] * xv[k];
            sq = butterfly(sq);
            if (l == 0U) sq_sum = sq_sum + sq;
        }
    }

    if (l == 0U) {
#pragma unroll
        for (unsigned p = 0; p < kPasses; ++p) {
            const unsigned m = p * kFusedDotWaves + w;
            if (m < mix_rows<NextS>) s_d[m] = d_sum[p];
        }
        if (w == 0U) s_d[mix_rows<NextS>] = sq_sum;
    }
    __threadfence_block();
    __syncthreads();

    if (threadIdx.x < wave) {
        const float d = (threadIdx.x < mix_waves<NextS>) ? s_d[threadIdx.x] : 0.0F;
        mix_final_from_dots_wave<NextS, Epsilon>(d, next_base, next_scale, flat, next_iters, next_hc_eps,
                                                 next_mix_eps, next_mixes, row, s_pre);
    }
    __syncthreads();

    collapse_rms_norm_row<NextS, CollapseStore, Norm, Hidden, NormStore>(
        sums, stream_out + std::size_t{row} * flat, s_pre, gain, rms_eps, row, output, norm_store);
}

// Fused HC boundary with NormTraits + optional NormStore (e.g. ops::a8::NormStore):
// honors STRIX_HIP_FUSED_HC (falls back to enqueue_expand + enqueue_mix_collapse_rms when disabled), and uses the
// gfx1151 MALL crossover between 2-kernel (decode/verify) and 1-kernel (wide prefill).
template <Spec ExpandS, Spec NextS, Store CollapseStore, class Norm, unsigned Hidden,
          MixEpsilon Epsilon = MixEpsilon::inside_sqrt, class MPrev, class MNext, class Sub = SubSum,
          bool Packed = false, class NormStore = ops::norm::NoStore>
hipError_t enqueue_expand_mix_collapse_rms(
    Sub sub, const float* residual, const MPrev* prev_mixes, const FnElem<NextS>* next_fn,
    const float* next_base, const float* next_scale, unsigned rows, unsigned next_iters, float next_hc_eps,
    float next_mix_eps, const typename Norm::Scale* gain, float rms_eps, float* stream_out, float* next_partial,
    MNext* next_mixes, float* output, hipStream_t s, NormStore norm_store = {}) {
    if constexpr (ExpandS.comb == Comb::sinkhorn) {
        if (stream_out == residual) return hipErrorInvalidValue;
    }
    if (!hip_fused_hc_enabled()) {
        if (const auto status = enqueue_expand<ExpandS, MPrev, Sub, Packed>(sub, residual, prev_mixes, rows, Hidden,
                                                                            stream_out, s);
            status != hipSuccess) return status;
        return enqueue_mix_collapse_rms<NextS, CollapseStore, Norm, Hidden, Epsilon, MNext, NormStore>(
            stream_out, next_fn, next_base, next_scale, rows, next_iters, next_hc_eps, next_mix_eps, gain, rms_eps,
            next_mixes, next_partial, output, s, norm_store);
    }
    const std::size_t stream_bytes = static_cast<std::size_t>(rows) * ExpandS.streams * Hidden * sizeof(float);
    if (mix_rows<NextS> <= kFusedDotWaves && stream_bytes >= (std::size_t{16} << 20U)) {
        hipLaunchKernelGGL(
            (expand_mix_collapse_rms_norm_kernel<ExpandS, NextS, CollapseStore, Norm, Hidden, Epsilon, MPrev, MNext,
                                                 Sub, Packed, NormStore>),
            dim3(rows), dim3(256), 0, s, sub, residual, prev_mixes, next_fn, next_base, next_scale, next_iters,
            next_hc_eps, next_mix_eps, gain, rms_eps, stream_out, next_mixes, output, norm_store);
        return hipGetLastError();
    }
    if (const auto status = enqueue_expand_mix_partial<ExpandS, NextS, MPrev, Sub, Packed>(
            sub, residual, prev_mixes, next_fn, rows, Hidden, stream_out, next_partial, s);
        status != hipSuccess) return status;
    hipLaunchKernelGGL((mix_collapse_rms_kernel<NextS, CollapseStore, Norm, Hidden, Epsilon, MNext, NormStore>),
                       dim3(rows), dim3(256), 0, s, stream_out, next_partial, next_base, next_scale, next_iters,
                       next_hc_eps, next_mix_eps, gain, rms_eps, next_mixes, output, norm_store);
    return hipGetLastError();
}

}  // namespace strix::core::hc
#endif
