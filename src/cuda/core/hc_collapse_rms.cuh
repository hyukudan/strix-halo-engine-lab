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
//   - streams = 4 (Hy4 iHC / DS41 mHC), hidden up to 8192 (one dynamic shared float per hidden element)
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
    float* output = nullptr;               // [rows, hidden] normalized output (optional if a8_codes != nullptr)
    float* collapsed_out = nullptr;        // optional [rows, hidden] collapsed row before RMSNorm
    std::int8_t* a8_codes = nullptr;       // optional [rows, hidden] A8 g32 int8 codes (requires hidden % 32 == 0)
    float* a8_deltas = nullptr;            // optional [rows, hidden / 32] A8 g32 FP32 deltas
    std::int32_t* a8_sums = nullptr;       // optional [rows, hidden / 32] A8 g32 int32 sums
};

// Enqueues standalone HC mix_partial on `cuda_stream`, writing `view.partial` from `view.stream`.
cudaError_t enqueue_hc_mix_partial(const FusedHcRmsView& view, cudaStream_t cuda_stream = nullptr);

// Enqueues mix_partial + fused (mix_final + collapse + RMSNorm) on `cuda_stream`.
// Bitwise 0 ULP match against strix::hc::mixes + strix::hc::collapse + lane-strided 256-lane FMA LDS-halving RMSNorm.
cudaError_t enqueue_mix_collapse_rms(const FusedHcRmsView& view, cudaStream_t cuda_stream = nullptr);

// Enqueues HC expand: out[r, k, i] = store(post[k] * sub[r, i] + s),
// where s = residual[r, k, i] (Comb::identity) or sum_j comb[j, k] * residual[r, j, i] (Comb::sinkhorn).
cudaError_t enqueue_hc_expand(const ::strix::hc::Spec& spec, std::uint32_t rows,
                              const float* sub, const float* residual, const float* mixes,
                              float* out, cudaStream_t cuda_stream = nullptr);

// Runtime view for fused HC expand -> next-site mix_partial.
// Computes stream_out = hc_expand(expand_spec, sub, residual, prev_mixes) and writes it once to global memory,
// while simultaneously computing next_partial for next_spec directly from shared memory (eliminating the
// intermediate 4-stream global read between sublayers/layers).
// Supports expand_spec.site == Site::sublayer (Comb::identity or Comb::sinkhorn, Store::bf16 or Store::f32) and
// next_spec.site == Site::sublayer or Site::head (FnType::f32 or FnType::f16), streams == 4, same hidden.
// Bitwise 0 ULP match against separate enqueue_hc_expand() + enqueue_hc_mix_partial().
struct HcExpandMixPartialView {
    ::strix::hc::Spec expand_spec{};            // previous sublayer spec (streams=4, site=sublayer)
    ::strix::hc::Spec next_spec{};              // next site spec (streams=4, site=sublayer or head, same hidden)
    std::uint32_t rows = 1;
    const float* sub = nullptr;                 // [rows, hidden] sublayer output to expand
    const float* residual = nullptr;            // [rows, 4 * hidden] previous 4-stream residual
    const float* prev_mixes = nullptr;          // [rows, expand_spec.mix_rows()] previous site mixes
    const float* next_fn_f32 = nullptr;         // [next_mix_rows, 4 * hidden] when next_spec.fn == FnType::f32
    const std::uint16_t* next_fn_f16 = nullptr; // [next_mix_rows, 4 * hidden] when next_spec.fn == FnType::f16
    float* stream_out = nullptr;                // [rows, 4 * hidden] expanded 4-stream residual (written to global)
    float* next_partial = nullptr;              // [mix_partial_floats(next_spec, rows)] next site partial sums
};

// Enqueues fused hc_expand -> next-site hc_mix_partial on `cuda_stream`.
// In-place (stream_out == residual) is valid only when expand_spec.comb == Comb::identity.
cudaError_t enqueue_hc_expand_mix_partial(const HcExpandMixPartialView& view, cudaStream_t cuda_stream = nullptr);

// Convenience fused boundary: fused hc_expand_mix_partial + (mix_final + collapse + RMSNorm) in 2 launches instead of 3.
// Writes the expanded residual to `stream_out` (must equal `next_view.stream` when `next_view.stream != nullptr`),
// then finalizes next-site mixes, collapse, and RMSNorm into `next_view`.
// Bitwise 0 ULP match against separate enqueue_hc_expand() + enqueue_mix_collapse_rms().
cudaError_t enqueue_hc_expand_mix_collapse_rms(const ::strix::hc::Spec& expand_spec,
                                               const float* sub, const float* residual,
                                               const float* prev_mixes, float* stream_out,
                                               const FusedHcRmsView& next_view,
                                               cudaStream_t cuda_stream = nullptr);

}  // namespace strix::cuda::core::hc
