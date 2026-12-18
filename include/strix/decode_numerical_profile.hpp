#pragma once

#include "strix/fnv.hpp"

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string_view>

namespace strix {
// Arithmetic choices are independent of submission/organization defaults.
// Every alternative has a separate identity and requires model qualification.
enum class DecodeNumericalProfile {
    exact_v5,
    hc_splitk_f32_v1,
    q51_a8_down_v1,
    hc_splitk_f32_q51_a8_down_v1,
    q51_q80_a8_down_v1,
    hc_splitk_f32_q51_q80_a8_down_v1,
    hc_splitk_f32_q51_q80_a8_down_q5k_a8_gateup_v1,
    hc_deferred_norm_f32_q51_q80_a8_down_v1,
    hc_deferred_norm_f32_q51_q80_a8_down_q5k_a8_gateup_v1,
    // The q5k-a8-gateup profiles plus dense A8: every dense Q8_0 projection of the GDN,
    // QSA and shared-expert steps runs Q8_0 x per-32 int8 activations (dense-a8-q80-v1).
    hc_splitk_f32_q51_q80_a8_down_q5k_a8_gateup_dense_a8_v1,
    hc_deferred_norm_f32_q51_q80_a8_down_q5k_a8_gateup_dense_a8_v1,
    // Prefill-only (never a decode profile): the kernel plan of
    // hc-splitk-f32+q51-q80-a8-down+q5k-a8-gateup+dense-a8-v1 whose prompt launches run FP16 WMMA
    // arithmetic in the components of NumericalProfilePair::fast_components (prefill HC projections,
    // dense projections of 32..256 rows, routed MoE). Launches outside those keep the sibling's arithmetic.
    fast_prefill_f16wmma_v1,
    // Pinned selected dense K5 assets in R1/R2/R4/R8 projections only. Wide
    // prompt blocks retain their named prefill recipe. Experimental, not qualified.
    dense_trellis_g1_fp32_v1
};

inline constexpr std::string_view numerical_profile_name(DecodeNumericalProfile value) {
    switch (value) {
    case DecodeNumericalProfile::exact_v5: return "exact-v5";
    case DecodeNumericalProfile::hc_splitk_f32_v1: return "hc-splitk-f32-v1";
    case DecodeNumericalProfile::q51_a8_down_v1: return "q51-a8-down-v1";
    case DecodeNumericalProfile::hc_splitk_f32_q51_a8_down_v1: return "hc-splitk-f32+q51-a8-down-v1";
    case DecodeNumericalProfile::q51_q80_a8_down_v1: return "q51-q80-a8-down-v1";
    case DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_v1: return "hc-splitk-f32+q51-q80-a8-down-v1";
    case DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_q5k_a8_gateup_v1: return "hc-splitk-f32+q51-q80-a8-down+q5k-a8-gateup-v1";
    case DecodeNumericalProfile::hc_deferred_norm_f32_q51_q80_a8_down_v1: return "hc-deferred-norm-f32+q51-q80-a8-down-v1";
    case DecodeNumericalProfile::hc_deferred_norm_f32_q51_q80_a8_down_q5k_a8_gateup_v1: return "hc-deferred-norm-f32+q51-q80-a8-down+q5k-a8-gateup-v1";
    case DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_q5k_a8_gateup_dense_a8_v1:
        return "hc-splitk-f32+q51-q80-a8-down+q5k-a8-gateup+dense-a8-v1";
    case DecodeNumericalProfile::hc_deferred_norm_f32_q51_q80_a8_down_q5k_a8_gateup_dense_a8_v1:
        return "hc-deferred-norm-f32+q51-q80-a8-down+q5k-a8-gateup+dense-a8-v1";
    case DecodeNumericalProfile::fast_prefill_f16wmma_v1: return "fast-prefill-f16wmma-v1";
    case DecodeNumericalProfile::dense_trellis_g1_fp32_v1:
        return "hc-splitk-f32+q51-q80-a8-down+q5k-a8-gateup+dense-a8-trellis-g1-fp32-s4-v1";
    }
    return {};
}

inline constexpr std::optional<DecodeNumericalProfile> parse_decode_numerical_profile(std::string_view name) {
    for (const auto value : {DecodeNumericalProfile::exact_v5, DecodeNumericalProfile::hc_splitk_f32_v1,
             DecodeNumericalProfile::q51_a8_down_v1, DecodeNumericalProfile::hc_splitk_f32_q51_a8_down_v1,
             DecodeNumericalProfile::q51_q80_a8_down_v1, DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_v1,
             DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_q5k_a8_gateup_v1,
             DecodeNumericalProfile::hc_deferred_norm_f32_q51_q80_a8_down_v1,
             DecodeNumericalProfile::hc_deferred_norm_f32_q51_q80_a8_down_q5k_a8_gateup_v1,
             DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_q5k_a8_gateup_dense_a8_v1,
             DecodeNumericalProfile::hc_deferred_norm_f32_q51_q80_a8_down_q5k_a8_gateup_dense_a8_v1,
             DecodeNumericalProfile::fast_prefill_f16wmma_v1, DecodeNumericalProfile::dense_trellis_g1_fp32_v1})
        if (numerical_profile_name(value) == name) return value;
    return std::nullopt;
}

inline constexpr bool numerical_profile_fast_prefill(DecodeNumericalProfile value) {
    return value == DecodeNumericalProfile::fast_prefill_f16wmma_v1;
}
inline constexpr bool numerical_profile_dense_trellis(DecodeNumericalProfile value) {
    return value == DecodeNumericalProfile::dense_trellis_g1_fp32_v1;
}
// The decode profile a fast prefill profile is paired with (its kernel plan and fallback arithmetic).
inline constexpr std::optional<DecodeNumericalProfile> numerical_profile_fast_prefill_decode(DecodeNumericalProfile value) {
    if (value == DecodeNumericalProfile::fast_prefill_f16wmma_v1)
        return DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_q5k_a8_gateup_dense_a8_v1;
    return std::nullopt;
}
// Recipe predicates of a fast prefill profile are those of its decode sibling (same kernel plan).
inline constexpr bool numerical_profile_dense_a8(DecodeNumericalProfile value) {
    return value == DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_q5k_a8_gateup_dense_a8_v1 ||
        value == DecodeNumericalProfile::hc_deferred_norm_f32_q51_q80_a8_down_q5k_a8_gateup_dense_a8_v1 ||
        numerical_profile_fast_prefill(value) || numerical_profile_dense_trellis(value);
}
inline constexpr bool numerical_profile_q5k_a8_gateup(DecodeNumericalProfile value) {
    return value == DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_q5k_a8_gateup_v1 ||
        value == DecodeNumericalProfile::hc_deferred_norm_f32_q51_q80_a8_down_q5k_a8_gateup_v1 ||
        numerical_profile_dense_a8(value);
}
// (A fast prefill profile is not deferred-norm: numerical_profile_dense_a8 covers it through its sibling.)
inline constexpr bool numerical_profile_hc_deferred_norm(DecodeNumericalProfile value) {
    return value == DecodeNumericalProfile::hc_deferred_norm_f32_q51_q80_a8_down_v1 ||
        value == DecodeNumericalProfile::hc_deferred_norm_f32_q51_q80_a8_down_q5k_a8_gateup_v1 ||
        value == DecodeNumericalProfile::hc_deferred_norm_f32_q51_q80_a8_down_q5k_a8_gateup_dense_a8_v1;
}
inline constexpr bool numerical_profile_hc_splitk(DecodeNumericalProfile value) {
    return value == DecodeNumericalProfile::hc_splitk_f32_v1 ||
        value == DecodeNumericalProfile::hc_splitk_f32_q51_a8_down_v1 ||
        value == DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_v1 ||
        numerical_profile_q5k_a8_gateup(value) || numerical_profile_hc_deferred_norm(value);
}
inline constexpr bool numerical_profile_q51_a8_down(DecodeNumericalProfile value) {
    return value == DecodeNumericalProfile::q51_a8_down_v1 ||
        value == DecodeNumericalProfile::hc_splitk_f32_q51_a8_down_v1 ||
        value == DecodeNumericalProfile::q51_q80_a8_down_v1 ||
        value == DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_v1 ||
        numerical_profile_q5k_a8_gateup(value) || numerical_profile_hc_deferred_norm(value);
}
inline constexpr bool numerical_profile_q80_a8_down(DecodeNumericalProfile value) {
    return value == DecodeNumericalProfile::q51_q80_a8_down_v1 ||
        value == DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_v1 ||
        numerical_profile_q5k_a8_gateup(value) || numerical_profile_hc_deferred_norm(value);
}

// Stable 64-bit identity of a profile: FNV-1a over its canonical name. Recorded in
// goldens and receipts; the enum value is not an identity.
inline constexpr std::uint64_t numerical_profile_identity(DecodeNumericalProfile value) {
    return host_fnv::text(numerical_profile_name(value), 0xcbf29ce484222325ULL);
}

// The profile that differs from `value` only in the dense Q8_0 projections (dense A8 on/off).
// Only the q5k-a8-gateup profiles have a dense-A8 sibling.
inline constexpr std::optional<DecodeNumericalProfile> numerical_profile_dense_a8_sibling(DecodeNumericalProfile value) {
    switch (value) {
    case DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_q5k_a8_gateup_v1:
        return DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_q5k_a8_gateup_dense_a8_v1;
    case DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_q5k_a8_gateup_dense_a8_v1:
        return DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_q5k_a8_gateup_v1;
    case DecodeNumericalProfile::hc_deferred_norm_f32_q51_q80_a8_down_q5k_a8_gateup_v1:
        return DecodeNumericalProfile::hc_deferred_norm_f32_q51_q80_a8_down_q5k_a8_gateup_dense_a8_v1;
    case DecodeNumericalProfile::hc_deferred_norm_f32_q51_q80_a8_down_q5k_a8_gateup_dense_a8_v1:
        return DecodeNumericalProfile::hc_deferred_norm_f32_q51_q80_a8_down_q5k_a8_gateup_v1;
    default: return std::nullopt;
    }
}

// Components of a fast prefill profile (any non-empty subset; all by default).
inline constexpr std::uint32_t kFastPrefillHc = 1U, kFastPrefillDense = 2U, kFastPrefillMoe = 4U, kFastPrefillQsa = 8U,
    kFastPrefillRouter = 16U,
    kFastPrefillAll = kFastPrefillHc | kFastPrefillDense | kFastPrefillMoe | kFastPrefillQsa | kFastPrefillRouter;
// dense8: the dense projections as A8-G64 (int8 x int8, int32 over 64 features per scale step) instead of the FP16 form
// of `dense`; opt-in (not part of the default set) and exclusive with `dense`.
// moeroute16: candidate BF16 route-dot storage; opt-in, requires moe, outside the default set.
inline constexpr std::uint32_t kFastPrefillDense8 = 32U, kFastPrefillMoeRouteBF16 = 64U,
    kFastPrefillKnown = kFastPrefillAll | kFastPrefillDense8 | kFastPrefillMoeRouteBF16;
// moekquant: the capability prompt route's routed experts on the K-quant FP16 WMMA envelope (FAST/TURBO tier opt-in
// STRIX_QWEN_PROMPT_MOE_WMMA=1, unqualified). Rides the decode profile of that route (no fast prefill profile), so it
// is outside kFastPrefillKnown (no --prefill-fast-components spelling) and the catalog admits it on any profile.
inline constexpr std::uint32_t kFastPrefillMoeKQuant = 128U;
inline constexpr std::uint32_t kFastPrefillMoeBf16Code = 8192U;
// FP16 gate/up with compact BF16 SwiGLU rows and BF16 code-scale down.
inline constexpr std::uint32_t kFastPrefillMoeKQuantBf16Activation = 1U << 25U;
// With the bit above (STRIX_PREFILL_MOE_KQUANT_BF16_ACTIVATION=2): the compact BF16 SwiGLU rows feed the DA16 FP16 image
// and the FP16 product down instead of the BF16 code-scale down. Its own numerical identity.
inline constexpr std::uint32_t kFastPrefillMoeKQuantBf16ActivationDa16 = 1U << 26U;
// Compact BF16 raw slot dots for the K-quant prompt envelope (STRIX_QWEN_PROMPT_MOE_WMMA_BF16). Carries a separate
// numerical identity.
inline constexpr std::uint32_t kFastPrefillMoeKQuantBF16 = 1U << 17U;
inline constexpr std::uint32_t kFastPrefillCapabilityMoe = kFastPrefillMoeKQuant | kFastPrefillMoeBf16Code |
    kFastPrefillMoeKQuantBF16 | kFastPrefillMoeKQuantBf16Activation | kFastPrefillMoeKQuantBf16ActivationDa16;
// The same BF16 slot image requested through the moe_route_bf16 spelling (apps/qwen_moe_route_bf16.hpp): one bit, one identity.
inline constexpr std::uint32_t kFastPrefillMoeKQuantRoute16 = kFastPrefillMoeKQuantBF16;
inline constexpr std::uint32_t kFastPrefillPromptMoe = kFastPrefillCapabilityMoe;
// capf16: the capability prompt route's opt-in FP16 WMMA prompt arithmetic (STRIX_QWEN_CAPABILITY_PROMPT_F16),
// one bit per launcher family whose kernels admit the contract geometry: GDN in/out, QSA
// q|k|v/out and shared expert dense Q8_0 projections on the q8_rows FP16 forms (tiled / launch_dense_f16), and the HC
// fast WMMA prefill (its launcher keeps its own geometry and split-K admission). Like moekquant it rides the unsplit
// decode profile, stays outside kFastPrefillKnown and reaches the window through
// HipLauncherCatalogConfig::capability_prefill_f16, not fast_prefill_components.
inline constexpr std::uint32_t kFastPrefillCapGdn = 256U, kFastPrefillCapQsa = 512U, kFastPrefillCapShared = 1024U,
    kFastPrefillCapHc = 2048U,
    kFastPrefillCapF16 = kFastPrefillCapGdn | kFastPrefillCapQsa | kFastPrefillCapShared | kFastPrefillCapHc;
// The optional Q8 operand form qualifies the admitted WMMA families under a distinct numerical identity.
inline constexpr std::uint32_t kFastPrefillCapQ8Bf16 = 4096U;
inline constexpr std::uint32_t kFastPrefillCapHcDownI8 = 1U << 15U;
// The HC fold keeps the WMMA family and adds a separately identified schedule pending device identity.
inline constexpr std::uint32_t kFastPrefillCapHcInjectNorm = 1U << 16U;
// tail-mask32-v1 (TURBO, explicit opt-in): the dense WMMA families run a prompt tail of 8..24 rows as one masked 32-row
// WMMA launch instead of exact rows (strix/prompt_tail_plan.hpp). Its own identity; it needs an admitted FP16 family.
inline constexpr std::uint32_t kFastPrefillCapTailMask32 = 1U << 18U;
// router-bf16-wmma-v1 (FAST/TURBO explicit opt-in STRIX_QPF2K_ROUTER_WMMA=1): the capability prompt route's MoE router
// logits of the prefill tiles on the fast prefill profile's BF16 WMMA router kernels (src/hip_router_fast_prefill.inc;
// one term on the registered exact BF16 router copy, h + m terms otherwise) instead of the FP32 lane chains. Exact
// products, FP32 accumulation in K16 planes: a different summation order, so its own identity. Needs no FP16 family.
inline constexpr std::uint32_t kFastPrefillCapRouter = 1U << 27U;
inline constexpr std::uint32_t kFastPrefillCapWmma = kFastPrefillCapF16 | kFastPrefillCapQ8Bf16 | kFastPrefillCapHcDownI8 |
    kFastPrefillCapHcInjectNorm | kFastPrefillCapTailMask32 | kFastPrefillCapRouter;
// moew4a4: the routed experts of the grouped WMMA prompt MoE (moekquant) or of the fast-prefill MoE (moe) on the integer
// W4A4 body of the shared expert GEMM table (moe_core/expert_gemm_select.hpp Body::grouped_iu4a4,
// STRIX_MOE_EXPERT_GEMM=w4a4), one bit per form (rot | h128 | plain; exclusive), plus the arm bit (STRIX_MOE_W4A4_ARM: p2 =
// down on the incumbent kernel, p3 = calibrated down smoothing folded at load). Requires moekquant or moe; outside
// kFastPrefillKnown; own identity per form and arm. The calibration moments of a smoothing fold are not part of the
// identity: a receipt names their prefix.
// Bits 14, 19, 20, 22, 23: the lower bits of this word are taken by the capability families above.
inline constexpr std::uint32_t kFastPrefillMoeW4a4H128 = 1U << 14U, kFastPrefillMoeW4a4Plain = 1U << 19U, kFastPrefillMoeW4a4P2 = 1U << 20U,
    kFastPrefillMoeW4a4Rot = 1U << 22U, kFastPrefillMoeW4a4P3 = 1U << 23U,
    kFastPrefillMoeW4a4Variant = kFastPrefillMoeW4a4H128 | kFastPrefillMoeW4a4Plain | kFastPrefillMoeW4a4Rot,
    kFastPrefillMoeW4a4Arm = kFastPrefillMoeW4a4P2 | kFastPrefillMoeW4a4P3,
    kFastPrefillMoeW4a4 = kFastPrefillMoeW4a4Variant | kFastPrefillMoeW4a4Arm;
// Components the capability prompt route may carry on a non-fast profile.
// FP16 eight-head prefill attention per KV head (STRIX_PREFILL_QSA_EIGHT_HEADS): a separate prompt identity.
inline constexpr std::uint32_t kFastPrefillQsaEightHeads = 1U << 21U;
// TURBO prompt MoE on load-time H32 IQ4_NL images of the stored experts (strix/moe/h32_image.hpp): rides the K-quant
// prompt envelope (kFastPrefillMoeKQuant) with FP32 raw slot dots (no BF16 slot image); its own prompt identity.
inline constexpr std::uint32_t kFastPrefillMoeH32Image = 1U << 24U;
inline constexpr std::uint32_t kFastPrefillCapabilityRoute =
    kFastPrefillCapabilityMoe | kFastPrefillCapWmma | kFastPrefillQsaEightHeads | kFastPrefillMoeW4a4 | kFastPrefillMoeH32Image;
inline constexpr bool moe_kquant_prefill_components_admitted(std::uint32_t components) noexcept {
    constexpr auto activation = kFastPrefillMoeKQuantBf16Activation;
    return (!(components & (kFastPrefillMoeKQuantBF16 | activation)) ||
            (components & kFastPrefillMoeKQuant)) &&
           (!(components & kFastPrefillMoeKQuantBf16ActivationDa16) || (components & activation)) &&
           (!(components & activation) ||
            !(components & (kFastPrefillMoeBf16Code | kFastPrefillMoeW4a4 | kFastPrefillMoeH32Image)));
}
[[nodiscard]] constexpr bool fast_prefill_moe_w4a4_admitted(std::uint32_t components) noexcept {
    const std::uint32_t w4a4 = components & kFastPrefillMoeW4a4, variant = components & kFastPrefillMoeW4a4Variant;
    // One form, at most one arm bit, on a route that runs it: the grouped WMMA prompt MoE or the fast-prefill MoE.
    return w4a4 == 0U || ((variant & (variant - 1U)) == 0U && variant != 0U &&
                          (components & kFastPrefillMoeW4a4Arm) != kFastPrefillMoeW4a4Arm &&
                          (components & (kFastPrefillMoeKQuant | kFastPrefillMoe)) != 0U);
}

// Prefill/decode arithmetic pair. The prompt prefill may run a different (prefill) profile from
// the decode/MTP windows; decode always runs `decode`. A pair is admitted when both profiles are
// equal (the default), when they differ only in the dense Q8_0 projections, which are the only
// kernels whose prefill and decode variants share every arena, state layout and MoE/HC kernel,
// or when the prefill profile is a fast prefill profile paired with its decode sibling (same
// kernel plan and layouts; prefill-only arithmetic in `fast_components`).
struct NumericalProfilePair {
    DecodeNumericalProfile prefill = DecodeNumericalProfile::exact_v5;
    DecodeNumericalProfile decode = DecodeNumericalProfile::exact_v5;
    // Components of a fast prefill profile, or capability prompt components on the decode profile.
    std::uint32_t fast_components = 0;
    [[nodiscard]] constexpr bool split() const noexcept { return prefill != decode; }
    friend constexpr bool operator==(const NumericalProfilePair&, const NumericalProfilePair&) = default;
};
inline constexpr bool numerical_profile_pair_admitted(NumericalProfilePair pair) {
    if (numerical_profile_fast_prefill(pair.decode)) return false;
    if (!fast_prefill_moe_w4a4_admitted(pair.fast_components)) return false;
    if (numerical_profile_fast_prefill(pair.prefill))
        return numerical_profile_fast_prefill_decode(pair.prefill) == (numerical_profile_dense_trellis(pair.decode)
                ? DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_q5k_a8_gateup_dense_a8_v1 : pair.decode) && pair.fast_components != 0U &&
            (pair.fast_components & ~(kFastPrefillKnown | kFastPrefillMoeW4a4)) == 0U &&
            (!(pair.fast_components & kFastPrefillMoeRouteBF16) || (pair.fast_components & kFastPrefillMoe)) &&
            (pair.fast_components & (kFastPrefillDense | kFastPrefillDense8)) != (kFastPrefillDense | kFastPrefillDense8);
    return (pair.fast_components & ~kFastPrefillCapabilityRoute) == 0U &&
        (!(pair.fast_components & kFastPrefillCapQ8Bf16) || (pair.fast_components & kFastPrefillCapF16)) &&
        (!(pair.fast_components & kFastPrefillMoeBf16Code) || (pair.fast_components & kFastPrefillMoeKQuant)) &&
        (!(pair.fast_components & kFastPrefillCapHcDownI8) || (pair.fast_components & kFastPrefillCapHc)) &&
        (!(pair.fast_components & kFastPrefillCapHcInjectNorm) || (pair.fast_components & kFastPrefillCapHc)) &&
        moe_kquant_prefill_components_admitted(pair.fast_components) &&
        (!(pair.fast_components & kFastPrefillMoeH32Image) ||
         ((pair.fast_components & kFastPrefillMoeKQuant) && !(pair.fast_components & kFastPrefillMoeKQuantBF16))) &&
        (!(pair.fast_components & kFastPrefillCapTailMask32) || (pair.fast_components & kFastPrefillCapF16)) &&
        (!pair.split() || numerical_profile_dense_a8_sibling(pair.decode) == pair.prefill);
}
// Identity of a pair. A pure pair keeps the identity of its single profile, so records that
// predate the split (one profile) compare equal to the same profile used for both phases.
inline constexpr std::uint64_t numerical_profile_pair_identity(NumericalProfilePair pair) {
    const auto decode = numerical_profile_identity(pair.decode);
    const bool moe_kquant = (pair.fast_components & kFastPrefillMoeKQuant) != 0U;
    const std::uint32_t cap_f16 = pair.fast_components & kFastPrefillCapF16;
    const bool qsa_eight_heads = (pair.fast_components & kFastPrefillQsaEightHeads) != 0U;
    const std::uint32_t moe_w4a4 = pair.fast_components & kFastPrefillMoeW4a4;
    const bool moe_h32 = (pair.fast_components & kFastPrefillMoeH32Image) != 0U;
    const bool router_wmma = (pair.fast_components & kFastPrefillCapRouter) != 0U;
    if (!pair.split() && !moe_kquant && !cap_f16 && !qsa_eight_heads && !moe_w4a4 && !moe_h32 && !router_wmma) return decode;
    std::uint64_t hash = 0xcbf29ce484222325ULL;
    for (const std::uint64_t word : {std::uint64_t{0x50524546494c4c31ULL} /* PREFILL1 */,
             numerical_profile_identity(pair.prefill), decode})
        for (unsigned i = 0; i < 8; ++i) {
            hash ^= (word >> (8U * i)) & 0xffU;
            hash *= 0x100000001b3ULL;
        }
    // A fast prefill profile with fewer than all components (an ablation) has its own identity.
    if (numerical_profile_fast_prefill(pair.prefill) && pair.fast_components != kFastPrefillAll)
        for (const std::uint64_t word : {std::uint64_t{0x46415354434f4d50ULL} /* FASTCOMP */, std::uint64_t{pair.fast_components}})
            for (unsigned i = 0; i < 8; ++i) {
                hash ^= (word >> (8U * i)) & 0xffU;
                hash *= 0x100000001b3ULL;
            }
    // The capability prompt route's WMMA MoE (lossy vs the serial row loop, on any profile) has its own identity.
    if (moe_kquant)
        for (unsigned i = 0; i < 8; ++i) {
            hash ^= (std::uint64_t{0x3130514b454f4d50ULL} /* PMOEKQ01 */ >> (8U * i)) & 0xffU;
            hash *= 0x100000001b3ULL;
        }
    if (pair.fast_components & kFastPrefillMoeBf16Code)
        for (unsigned i = 0; i < 8; ++i) {
            hash ^= (std::uint64_t{0x31304443454f4d50ULL} /* PMOECD01 */ >> (8U * i)) & 0xffU;
            hash *= 0x100000001b3ULL;
        }
    if (qsa_eight_heads)
        for (unsigned i = 0; i < 8; ++i) {
            hash ^= (std::uint64_t{0x3130483841535150ULL} /* PQSA8H01 */ >> (8U * i)) & 0xffU;
            hash *= 0x100000001b3ULL;
        }
    // Its FP16 WMMA prompt families (capf16) too, per admitted family set; without them the identity is unchanged.
    if (cap_f16)
        for (const std::uint64_t word : {std::uint64_t{0x3136464650414350ULL} /* PCAPFF16 */, std::uint64_t{cap_f16}})
            for (unsigned i = 0; i < 8; ++i) {
                hash ^= (word >> (8U * i)) & 0xffU;
                hash *= 0x100000001b3ULL;
            }
    if (pair.fast_components & kFastPrefillCapHcInjectNorm)
        for (unsigned i = 0; i < 8; ++i) {
            hash ^= (std::uint64_t{0x31304d524f4e4348ULL} /* HCNORM01 */ >> (8U * i)) & 0xffU;
            hash *= 0x100000001b3ULL;
        }
    if (pair.fast_components & kFastPrefillCapQ8Bf16)
        for (unsigned i = 0; i < 8; ++i) {
            hash ^= (std::uint64_t{0x3132334b38465150ULL} /* PQF8K321 */ >> (8U * i)) & 0xffU;
            hash *= 0x100000001b3ULL;
        }
    if (pair.fast_components & kFastPrefillCapHcDownI8)
        for (unsigned i = 0; i < 8; ++i) {
            hash ^= (std::uint64_t{0x3132334b38414348ULL} /* HCA8K321 */ >> (8U * i)) & 0xffU;
            hash *= 0x100000001b3ULL;
        }
    if (pair.fast_components & kFastPrefillMoeKQuantBf16Activation)
        for (const char c : (pair.fast_components & kFastPrefillMoeKQuantBf16ActivationDa16)
                 ? std::string_view{"moe-kquant-bf16-activation-da16-v2"} : std::string_view{"moe-kquant-bf16-activation-v1"}) {
            hash ^= static_cast<unsigned char>(c);
            hash *= 0x100000001b3ULL;
        }
    if (pair.fast_components & kFastPrefillMoeKQuantBF16)
        for (const char c : std::string_view{"moe-kquant-bf16-v1"}) {
            hash ^= static_cast<unsigned char>(c);
            hash *= 0x100000001b3ULL;
        }
    // Older builds dropped INT8 when the paired inject/norm producer was active.
    constexpr auto folded_i8 = kFastPrefillCapHcInjectNorm | kFastPrefillCapHcDownI8;
    if ((pair.fast_components & folded_i8) == folded_i8)
        for (unsigned i = 0; i < 8; ++i) {
            hash ^= (std::uint64_t{0x3230304e38494348ULL} /* HCI8N002 */ >> (8U * i)) & 0xffU;
            hash *= 0x100000001b3ULL;
        }
    if (pair.fast_components & kFastPrefillCapTailMask32)
        for (unsigned i = 0; i < 8; ++i) {
            hash ^= (std::uint64_t{0x3132334d4c494154ULL} /* TAILM321 */ >> (8U * i)) & 0xffU;
            hash *= 0x100000001b3ULL;
        }
    // The H32 IQ4_NL expert images of the prompt MoE; without them the identity is unchanged.
    if (moe_h32)
        for (unsigned i = 0; i < 8; ++i) {
            hash ^= (std::uint64_t{0x31494d4932334850ULL} /* PH32IMI1 */ >> (8U * i)) & 0xffU;
            hash *= 0x100000001b3ULL;
        }
    // The BF16 WMMA prompt router logits; without them the identity is unchanged.
    if (router_wmma)
        for (const char c : std::string_view{"router-bf16-wmma-v1"}) {
            hash ^= static_cast<unsigned char>(c);
            hash *= 0x100000001b3ULL;
        }
    // The integer W4A4 expert body, per activation variant; without it the identity is unchanged.
    if (moe_w4a4)
        for (const std::uint64_t word : {std::uint64_t{0x3130344134574d50ULL} /* PMW4A401 */, std::uint64_t{moe_w4a4}})
            for (unsigned i = 0; i < 8; ++i) {
                hash ^= (word >> (8U * i)) & 0xffU;
                hash *= 0x100000001b3ULL;
            }
    return hash;
}
} // namespace strix
