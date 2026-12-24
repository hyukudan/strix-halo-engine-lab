#pragma once
// Shared CUDA fused Hyper-Connection (HC) mix_partial + mix_final + collapse + RMSNorm + expand kernels.
// Direct CUDA counterpart to src/core/hc_core.hpp and src/core/hc_collapse_rms.hpp.
// Matches include/strix/hc/hc_contract.hpp and strix::hc host oracle bit-for-bit (0 ULP) when compiled with
// --fmad=false --prec-div=true --prec-sqrt=true --ftz=false.
//
// Home: shared CUDA core (src/cuda/core); model-agnostic.

#include "ops/norm/norm.hpp"
#include "strix/core/chunked_dot.hpp"
#include "strix/hc/hc_contract.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strix::cuda::core::hc {

inline constexpr std::uint32_t kHcChunk = static_cast<std::uint32_t>(::strix::core::dot_chunk);  // 640
inline constexpr std::uint32_t kHcWave = 32U;

// Mix row storage (matches strix::core::hc::MixRow<S> layout).
struct SublayerIdentityMix {
    float pre[4];
    float post[4];
};
struct SublayerSinkhornMix {
    float pre[4];
    float post[4];
    float comb[16];
};
struct HeadMix {
    float pre[4];
};

// Scratch float count needed for `partial` in enqueue_mix_collapse_rms().
[[nodiscard]] constexpr std::size_t mix_partial_floats(const ::strix::hc::Spec& spec, std::uint32_t rows) noexcept {
    const std::size_t flat = spec.flat();
    const std::size_t chunks = (flat + kHcChunk - 1U) / kHcChunk;
    return static_cast<std::size_t>(rows) * (spec.mix_rows() + 1U) * chunks;
}

// Runtime view for fused HC mix_partial + (mix_final + collapse + RMSNorm).
// Supports:
//   - streams = 4 (Hy4 iHC / DS41 mHC), hidden up to 4096 (Hy4 hidden = 3072 fits in 12 KB smem)
//   - site = Site::sublayer or Site::head
//   - comb = Comb::identity or Comb::sinkhorn
//   - fn = FnType::f32 (pass fn_f32) or FnType::f16 (pass fn_f16)
//   - store = Store::bf16 or Store::f32 (applied to collapse output before RMSNorm, matching hc_collapse_rms.hpp)
//   - norm_form = OutputForm::bf16_double (Hy4), OutputForm::bf16_once, or OutputForm::plain
struct FusedHcRmsView {
    ::strix::hc::Spec spec{};
    ::strix::hc::MixEpsilon mix_epsilon = ::strix::hc::MixEpsilon::inside_sqrt;
    ::strix::ops::norm::OutputForm norm_form = ::strix::ops::norm::OutputForm::bf16_double;
    std::uint32_t rows = 1;
    const float* stream = nullptr;         // [rows, streams * hidden]
    const float* fn_f32 = nullptr;         // [mix_rows, streams * hidden] when spec.fn == FnType::f32
    const std::uint16_t* fn_f16 = nullptr; // [mix_rows, streams * hidden] when spec.fn == FnType::f16
    const float* base = nullptr;           // [mix_rows]
    const float* scale = nullptr;          // [scale_count]
    const float* gain = nullptr;           // [hidden] FP32 RMSNorm weight (optional; nullptr = unit gain)
    float rms_eps = 1e-5F;                 // RMSNorm epsilon
    float* partial = nullptr;              // scratch [mix_partial_floats(spec, rows)]
    float* mixes = nullptr;                // [rows, mix_rows] packed (pre[4], [post[4]], [comb[16]])
    float* output = nullptr;               // [rows, hidden] normalized output
    float* collapsed_out = nullptr;        // optional [rows, hidden] collapsed row before RMSNorm
};

// Enqueues mix_partial + fused (mix_final + collapse + RMSNorm) on `cuda_stream`.
// Bitwise 0 ULP match against strix::hc::mixes + strix::hc::collapse + lane-strided 256-lane FMA LDS-halving RMSNorm.
cudaError_t enqueue_mix_collapse_rms(const FusedHcRmsView& view, cudaStream_t cuda_stream = nullptr);

// Enqueues HC expand: out[r, k, i] = store(post[k] * sub[r, i] + s),
// where s = residual[r, k, i] (Comb::identity) or sum_j comb[j, k] * residual[r, j, i] (Comb::sinkhorn).
cudaError_t enqueue_hc_expand(const ::strix::hc::Spec& spec, std::uint32_t rows,
                              const float* sub, const float* residual, const float* mixes,
                              float* out, cudaStream_t cuda_stream = nullptr);

}  // namespace strix::cuda::core::hc
