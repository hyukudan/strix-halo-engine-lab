#pragma once

// Device bodies of the loop adapter (strix/core/loop_adapter.hpp: the FP32 host reference they are checked against).
// One source for HIP and CUDA: plain FP32 arithmetic, the shared LDS halving row sum (ops/norm/row_reduction.hpp) and
// the shared pointwise launcher (core/pointwise.hpp). The low-rank projections and the adapter RMSNorm are not here:
// an engine runs them through its dense family (BF16 rows of the pack) and its RMSNorm (plain stored gain, eps 1e-5).
//
//   entry_combine_rows  x = a + gs (ns * rms(a) / rms(ns) - a) + gm * delta          (one block per row)
//   MixerCombine        x = x + kappa * x + gamma * delta                             (pointwise, per-channel gates)
//   loopcd_rows         inlier channels of m move omega (m - m_ref), rescaled to m's inlier mean square; outliers
//                       and non-thinking rows keep m (in place)                        (one block per row)
// Rows >= 1, any width (strided over the 256 lanes of a block); every buffer is [rows][width] FP32.
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

#include <cstdint>

#include "ops/norm/row_reduction.hpp"

namespace strix::core::loop_adapter_device {

inline constexpr unsigned kThreads = 256;
inline constexpr float kRmsEps = 1e-6F;       // strix::core::kAdapterRmsEps
inline constexpr float kOutlierRms = 8.0F;    // strix::core::kAdapterOutlierRms

struct EntryArgs {
    const float* anchor;      // a  [rows][width]
    const float* state_norm;  // ns [rows][width] = rmsnorm(state; norm_s)
    const float* delta;       // entry_b entry_a [ns ; na] [rows][width]
    const float* gate_state;  // tanh-folded [width]
    const float* gate_mix;    // [width]
    float* out;               // x [rows][width] (may alias delta, not anchor / state_norm)
    unsigned width;
};

static __global__ void __launch_bounds__(kThreads) entry_combine_rows(EntryArgs args) {
    __shared__ float red[kThreads];
    const std::size_t base = std::size_t{blockIdx.x} * args.width;
    const float* a = args.anchor + base;
    const float* ns = args.state_norm + base;
    float sa = 0.0F, sn = 0.0F;
    for (unsigned i = threadIdx.x; i < args.width; i += kThreads) {
        sa = sa + a[i] * a[i];
        sn = sn + ns[i] * ns[i];
    }
    sa = ops::norm::lds_halving_sum<kThreads>(red, sa);
    sn = ops::norm::lds_halving_sum<kThreads>(red, sn);
    const float w = static_cast<float>(args.width);
    const float ratio = sqrtf(sa / w + kRmsEps) / sqrtf(sn / w + kRmsEps);
    const float* d = args.delta + base;
    float* x = args.out + base;
    for (unsigned i = threadIdx.x; i < args.width; i += kThreads)
        x[i] = a[i] + args.gate_state[i] * (ns[i] * ratio - a[i]) + args.gate_mix[i] * d[i];
}

struct MixerCombine {
    float* x;
    const float* delta;
    const float* gamma;
    const float* kappa;
    unsigned width;
    template <class Index>
    __device__ void operator()(Index i) const {
        const auto c = static_cast<unsigned>(i % width);
        x[i] = x[i] + kappa[c] * x[i] + gamma[c] * delta[i];
    }
};

struct LoopCdArgs {
    float* m;                    // [rows][width], extrapolated in place
    const float* ref;            // m of the previous pass [rows][width]
    const std::uint8_t* thinking;  // wide windows: [rows] 1 = thinking row. Null selects the inline mask.
    float omega;
    unsigned width;
    std::uint64_t think_mask = 0;
};

static __global__ void __launch_bounds__(kThreads) loopcd_rows(LoopCdArgs args) {
    const unsigned row = blockIdx.x;
    if (args.omega == 0.0F) return;
    const bool active = args.thinking ? args.thinking[row] != 0U
                                      : row < 64U && ((args.think_mask >> row) & 1U) != 0U;
    if (!active) return;  // block-uniform
    __shared__ float red[kThreads];
    const std::size_t base = std::size_t{blockIdx.x} * args.width;
    float* m = args.m + base;
    const float* r = args.ref + base;
    const float w = static_cast<float>(args.width);
    float ms = 0.0F;
    for (unsigned i = threadIdx.x; i < args.width; i += kThreads) ms = ms + m[i] * m[i];
    ms = ops::norm::lds_halving_sum<kThreads>(red, ms);
    const float lim = kOutlierRms * sqrtf(ms / w + kRmsEps);
    float src = 0.0F, keep = 0.0F, count = 0.0F;
    for (unsigned i = threadIdx.x; i < args.width; i += kThreads) {
        if (fabsf(m[i]) > lim) continue;
        const float o = m[i] + args.omega * (m[i] - r[i]);
        src = src + o * o;
        keep = keep + m[i] * m[i];
        count = count + 1.0F;
    }
    src = ops::norm::lds_halving_sum<kThreads>(red, src);
    keep = ops::norm::lds_halving_sum<kThreads>(red, keep);
    count = fmaxf(ops::norm::lds_halving_sum<kThreads>(red, count), 1.0F);
    const float scale = sqrtf(keep / count + kRmsEps) / sqrtf(src / count + kRmsEps);
    for (unsigned i = threadIdx.x; i < args.width; i += kThreads)
        if (fabsf(m[i]) <= lim) m[i] = (m[i] + args.omega * (m[i] - r[i])) * scale;
}

}  // namespace strix::core::loop_adapter_device
