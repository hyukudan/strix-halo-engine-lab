#pragma once
// MoE router logits of a prefill window on the shared dense FP16 WMMA core: identity router-f16-wmma-v1. Backend-neutral
// contract (this header: no SDK); the HIP body is moe_core/hip_router_f16_wmma.hpp. Any engine whose router is an FP32
// weight matrix [experts][in] over FP32 activation rows [rows][in] binds it (Hy4: STRIX_HY4_PF_ROUTER_WMMA=1). Only the
// product changes: the engine's selection (bias, sigmoid / softmax, ties, top-k, weights) runs unchanged on the logits.
//
// Class: FAST (not the exact FP32 chains). Arithmetic contract:
//   w16[e][k] = fp16_rne(w[e][k])            converted once at load; w stays resident (the fallback reads it)
//   y[r][e]   = one FP16 WMMA chain per (16-row tile, 16-expert tile) from +0 over 16-wide k units in ascending order
//               of fp16_rne(x[r][k]) * w16[e][k] with FP32 accumulation (core/f16_dense_tall.hpp matrix form)
// Guards:
//   load : a matrix with a finite weight whose FP16 image is not finite (|w| >= kF16Overflow) is declined: the engine
//          keeps its exact router for that layer (an inf weight would flag every row of every window).
//   rows : a row with a non-finite sum (a finite |x| >= kF16Overflow rounds to inf in the A fragment) is recomputed in the
//          chain form of the exact dense rows path (lane t sums features t + kFallbackLanes i from +0, then the
//          kFallbackLanes-leaf tree; core/gemv_tree.inc), never routed on an inf / NaN logit.
// Limits (supported()): in % 128 == 0, experts % 16 == 0, rows * in * 4 < 2^32.
#include <cmath>
#include <cstdint>

namespace strix::moe_core::router_f16_wmma {
inline constexpr char kIdentity[] = "router-f16-wmma-v1";
inline constexpr unsigned kFallbackLanes = 256U, kFallbackSpan = 1024U;
// Smallest magnitude that FP16 round-to-nearest-even sends to infinity: 65504 + half an ulp (ulp 32 at 2^15).
inline constexpr float kF16Overflow = 65520.0F;

[[nodiscard]] constexpr bool supported(std::uint32_t rows, std::uint32_t in, std::uint32_t experts) {
    return rows != 0U && in != 0U && experts != 0U && in % 128U == 0U && experts % 16U == 0U &&
           std::uint64_t{rows} * in * 4U < (std::uint64_t{1} << 32U);
}
// A finite FP32 weight whose FP16 image is not finite (the load guard's per-element test).
[[nodiscard]] inline bool f16_overflows(float w) { return std::isfinite(w) && std::fabs(w) >= kF16Overflow; }
}  // namespace strix::moe_core::router_f16_wmma
