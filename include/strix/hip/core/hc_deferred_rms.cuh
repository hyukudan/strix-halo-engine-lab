#pragma once

#include "core/hc_core.hpp"
#include "strix/hip/core/hc_row_reduce.cuh"
#include "strix/hip/core/hc_x16_writer.cuh"

namespace strix::hip::core::hc {

struct DeferredRead {
    const float *weights, *gain;
    float *output;
};

struct DeferredHalf {
    __device__ _Float16 operator()(float v) const { return static_cast<_Float16>(v); }
};

// Static FP32 mixes. Keep the four-column grouping and the distinct gain
// orders of the single preview and paired post-update reads. Each thread
// owns the same columns throughout, so next may alias first.output.
template<unsigned Width, unsigned N, bool Commit>
__global__ void deferred_rms_kernel(float *streams, const float *mix, const float *write,
                                    const float *pending, DeferredRead first, float eps,
                                    _Float16 *x16, const float *next_mix = nullptr,
                                    const float *next_write = nullptr, const float *next = nullptr,
                                    DeferredRead second = {}) {
    static_assert(Width % 1024 == 0);
    constexpr unsigned groups = Width / 1024;
    const unsigned row = blockIdx.x;
    const size_t base = size_t(row) * Width;
    ::strix::core::hc::HcDeferredRow<N, false> state{
        streams + base * N, Width, mix, write, pending + base};
    float v[groups][4], w[groups][4];
    float a = 0.f, b = 0.f;
    const bool paired = Commit && second.weights;
#pragma unroll
    for (unsigned g = 0; g < groups; ++g) {
        const unsigned k = (threadIdx.x + 256U * g) * 4U;
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned i = k + j;
            if constexpr (Commit) {
                const auto col = state.commit(i, {next_mix, next_write, next[base + i]});
                if (first.weights) v[g][j] = col.read(first.weights);
                if (paired) w[g][j] = col.read(second.weights);
            } else {
                v[g][j] = state.preview(i).read(first.weights);
            }
        }
#pragma unroll
        for (int j = 3; j >= 0; --j) {
            if (first.weights) a = fmaf(v[g][j], v[g][j], a);
            if (paired) b = fmaf(w[g][j], w[g][j], b);
        }
    }
    if (!first.weights) return;
    __shared__ float sa[8], sb[8];
    if (paired) reduce_row256<true>(a, b, sa, sb);
    else reduce_row256<false>(a, b, sa, nullptr);
    const float r = rsqrtf(a / float(Width) + eps);
    const float s = paired ? rsqrtf(b / float(Width) + eps) : 0.f;
#pragma unroll
    for (unsigned g = 0; g < groups; ++g) {
        const unsigned k = (threadIdx.x + 256U * g) * 4U;
        float chunk[8];
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned i = k + j;
            if constexpr (Commit) {
                first.output[base + i] = v[g][j] * r * first.gain[i];
                if (paired) second.output[base + i] = w[g][j] * s * second.gain[i];
            } else {
                chunk[j] = v[g][j] * first.gain[i] * r;
                chunk[j + 4] = __shfl_xor(chunk[j], 1, 32);
            }
        }
        if constexpr (!Commit) {
            // Adjacent float4 owners form one aligned K64 chunk.
            X16NormStore<false, _Float16, DeferredHalf> store{x16, gridDim.x, {}};
            if (!(k & 7U))
                store.bind_hc_row<Width>(row, nullptr).emit(k, [&](unsigned j) { return chunk[j]; });
        }
    }
}

} // namespace strix::hip::core::hc
