#pragma once

#include "strix/hc/hc_contract.hpp"
#include "strix/numeric/declared.hpp"

#include <cuda_runtime.h>

namespace strix::cuda::core::hc {

struct DeclaredExp {
    __device__ static float exp(float x) { return ::strix::numeric::declared_exp(x); }
};

// One full warp. Lanes 8..23 supply the RMS-scaled combination logits.
// Preserve ascending sums and the first column pass before alternating rows and columns.
template <class Math = DeclaredExp>
__device__ __forceinline__ void sinkhorn4(float m, const float* base, const float* scale,
                                          unsigned iters, float hc_eps, float* out) {
    constexpr unsigned full_mask = 0xFFFFFFFFU;
    const unsigned lane = threadIdx.x & 31U;
    // comb: lane t < 16 takes mixes[8 + t]
    const std::uint32_t t = lane & 15U, j = t / 4U, k = t % 4U;
    float cv = __shfl_sync(full_mask, m, 8U + t);
    cv = cv * scale[2] + base[8U + t];
    // row softmax: max over the row (first then ascending), exp(c - max), ascending sum, c / sum + eps
    float row[4];
    for (std::uint32_t q = 0; q < 4U; ++q) row[q] = __shfl_sync(full_mask, cv, 4U * j + q);
    float mx = row[0];
    for (std::uint32_t q = 1; q < 4U; ++q) mx = row[q] > mx ? row[q] : mx;
    cv = Math::exp(cv - mx);
    for (std::uint32_t q = 0; q < 4U; ++q) row[q] = __shfl_sync(full_mask, cv, 4U * j + q);
    float sum = 0.0F;
    for (std::uint32_t q = 0; q < 4U; ++q) sum = sum + row[q];
    cv = cv / sum + hc_eps;
    auto columns = [&] {
        float s = 0.0F;
        for (std::uint32_t q = 0; q < 4U; ++q) s = s + __shfl_sync(full_mask, cv, 4U * q + k);
        cv = cv / (s + hc_eps);
    };
    auto rows = [&] {
        float s = 0.0F;
        for (std::uint32_t q = 0; q < 4U; ++q) s = s + __shfl_sync(full_mask, cv, 4U * j + q);
        cv = cv / (s + hc_eps);
    };
    columns();
    for (std::uint32_t it = 1; it < iters; ++it) { rows(); columns(); }
    if (lane < 16U) out[8U + lane] = cv;
}

// One full warp, already projected logits in lanes 0..23. Publish the shared
// row for collapse and the global row for expansion in the packed R6 order.
template <class Form>
__device__ __forceinline__ void finish_projected4(float z, const float* base, const float* scale,
                                                  float eps, float* shared_mix, float* mix) {
    using Math = typename Form::Arithmetic;
    static_assert(Form::streams == 4 && Form::mixes == 24 && Form::iterations > 0);
    const unsigned lane = threadIdx.x & 31U;
    if (lane < 4U) shared_mix[lane] = Math::sigmoid(z * scale[0] + base[lane]) + eps;
    else if (lane < 8U) shared_mix[lane] = 2.0F * Math::sigmoid(z * scale[1] + base[lane]);
    sinkhorn4<Math>(z, base, scale, Form::iterations, eps, shared_mix);
    __syncwarp();
    if (lane < Form::mixes) mix[lane] = shared_mix[lane];
}

// One warp per row. Optionally publish pre coefficients for a same-block collapse.
// The eight-load schedule retains ascending addition order.
template <bool HasPost, bool HasComb, ::strix::hc::MixEpsilon MixEps, bool UnrollChunks = false>
__device__ __forceinline__ void finish_mix4(
    unsigned row, const float* __restrict__ partial, unsigned chunks, unsigned flat,
    const float* __restrict__ base, const float* __restrict__ scale, unsigned sinkhorn_iters,
    float pre_eps, float post_eps, float comb_eps, float post_mag, float mix_norm_eps,
    float* __restrict__ mixes, float* s_pre) {
    constexpr unsigned Streams = 4U, kWave = 32U;
    constexpr unsigned post_rows = HasPost ? Streams : 0U;
    constexpr unsigned comb_rows = (HasPost && HasComb) ? (Streams * Streams) : 0U;
    constexpr unsigned mix_rows = Streams + post_rows + comb_rows;
    constexpr unsigned mix_waves = mix_rows + 1U;
    static_assert(mix_waves <= kWave);

    const unsigned t = threadIdx.x & 31U;
    float d = 0.0F;
    if (t < mix_waves) {
        const float* p = partial + (static_cast<std::size_t>(row) * mix_waves + t) * chunks;
        if constexpr (UnrollChunks) {
            std::uint32_t c = 0;
            for (; c + 8U <= chunks; c += 8U) {  // 8 loads issued, then added in ascending order
                float v[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = p[c + k];
#pragma unroll
                for (int k = 0; k < 8; ++k) d = d + v[k];
            }
            for (; c < chunks; ++c) d = d + p[c];
        } else {
            for (unsigned c = 0; c < chunks; ++c) d = d + p[c];
        }
    }
    const float mean_square =
        __shfl_sync(0xFFFFFFFFU, d, static_cast<int>(mix_rows), static_cast<int>(kWave)) / static_cast<float>(flat);
    const float rr = ::strix::hc::mix_rms_inverse(mean_square, mix_norm_eps, MixEps);
    const float m = d * rr;
    float* o = mixes + static_cast<std::size_t>(row) * mix_rows;
    if (t < Streams) {
        const float pv = ::strix::numeric::declared_sigmoid(m * scale[0] + base[t]) + pre_eps;
        o[t] = pv;
        if (s_pre) s_pre[t] = pv;
    } else if constexpr (HasPost) {
        if (t < 2U * Streams) {
            const float sig = ::strix::numeric::declared_sigmoid(m * scale[1] + base[t]);
            const float pv = post_mag * sig;
            o[t] = (post_eps != 0.0F) ? (pv + post_eps) : pv;
        }
    }
    if constexpr (HasPost && HasComb) {
        sinkhorn4(m, base, scale, sinkhorn_iters, comb_eps, o);
    }
}

}  // namespace strix::cuda::core::hc
