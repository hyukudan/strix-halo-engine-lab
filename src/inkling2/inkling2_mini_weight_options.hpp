#pragma once

#include "attn_core/bf16_relative_bias_prefill.hpp"
#include "strix/serve/resident_arithmetic.hpp"
#include "strix/serve/resident_decode_step.hpp"

#include "strix/lowprec/tensor_projection.hpp"

#include "strix/weight/formats/microscaled_encode.hpp"

#include "inkling2_mini_integer_policy.hpp"
#include "core/resident_row_plan.hpp"
#include "core/sp4_mma1_rows.hpp"
#include "inkling2_mini_resident_route.hpp"
#include "moe_core/grouped_w4a4.hpp"
#include "strix/env_flags.hpp"
#include "strix/model_data/inkling2_mini.hpp"
#include "strix/profile/all_on_engaged.hpp"
#include "strix/profile/promotion_scope.hpp"
#include "strix/profiles/inkling2_mini.hpp"
#include "strix/quality/scl.hpp"
#include "strix/serve/hip_grouped_moe_default.hpp"
#include "strix/serve/resident_window_policy.hpp"
#include "strix/serve/row_budget.hpp"
#include "strix/spec/draft/draft_depth.hpp"
#include "strix/spec/selector/probe_policy.hpp"
#include "strix/weight/lowbit_pack.hpp"
#include "strix/weight/resolve.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <limits>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::inkling2 {

inline constexpr serve::ResidentDecodeStepSettings kMiniDecodeStepSettings{
    .grouped_moe = "STRIX_INK_WIDE_GROUPED_MOE", .block_scaled_moe = "STRIX_INK_MOE_BLOCK_SCALED_DECODE",
    .coda = "STRIX_MOE_EXPERTS_NVFP4", .head = "STRIX_INK_TENSOR_HEAD",
    .attention = "STRIX_INK_TENSOR_ATTENTION", .drafter = "STRIX_INK_TENSOR_DRAFT",
    .pack_queries = "STRIX_CUDA_DECODE_LANE_ROWS8", .split_attention = "STRIX_SERVE_CUDA_STEP_ATTN_SPLIT",
};

using MiniTensorWeights = profile::TensorW6Weights;

inline MiniTensorWeights mini_tensor_weights(const profile::Resolution& tier, bool hip,
                                             const profile::Lookup& source = {}) {
    namespace formats = model_data::inkling2_mini::weights::tensor_formats;
    using lowprec::tensor_weight;
    const auto incumbent = profile::resolve_tensor_weights(tier,
        {kMiniTensorHead, kMiniTensorAttention, kMiniTensorDraft, kMiniTensorW8A8, kMiniWideBf16Head},
        {tensor_weight(hip ? formats::hip::head : formats::cuda::head),
         tensor_weight(hip ? formats::hip::qkvr : formats::cuda::qkvr),
         tensor_weight(hip ? formats::hip::wo : formats::cuda::wo),
         tensor_weight(hip ? formats::hip::drafter : formats::cuda::drafter)}, hip, source);
    return profile::apply_tensor_w6(incumbent, tier, kMiniW6Head, kMiniW6Attention, kMiniW6Draft,
        kMiniTensorAttentionSchedule, {kMiniW6TiledAttention, kMiniW6DraftSplitK4, kMiniW6DraftHead, hip, kMiniW6RegisterB});
}

struct MiniWeightOptions {
    profile::Inputs tier;
    bool qualify_q8{};  // the Q8_0 qualification arm (--qualify-q8, the alias of --qualify-weights <Q8 policy>)
    bool disable_q8{};  // off switch of every compact weight storage
    // The shared policy of an explicit qualification arm (--qualify-weights KEY); nullptr: none.
    const weight::WeightLoadPolicy* qualify{};
    bool qualify_decode_only{};
    bool require_decode_pack{};  // explicit --qualify-decode-weights, never a profile default
    bool governed_sp4{};  // automatic SP4 attention + head arm (live-width routed), gated on one pack identity
    // Automatic SP4 head arm (the FAST column, sp4t): the head copy of the same governed pack beside the model, one
    // load-time instance image (no live-width routing).
    bool governed_head{};
    // The SP4 gate arm (sp4t-attn-gate) was bound by a serve preset, not set explicitly (turbo-wide binds sp4t, so
    // never there): the load checks
    // its measured band and requires its pack (mini_preset_gate_admission).
    bool preset_gate{};
};

// The shared weight policies this model binds for qualification, including the SP4T roles from STRIX_LOWBIT_PACK.
inline constexpr std::array<weight::WeightLoadPolicy, 13> kMiniQualifiablePolicies{
    kMiniWeightLoadPolicy, weight::kAttentionQ8Policy, weight::kAttentionHeadQ6Policy, weight::kAttentionQ4HeadQ6Policy,
    weight::kAttentionHeadQ4Policy, weight::kHeadQ6Policy, weight::kHeadQ4Policy, kMiniSp4HeadPolicy,
    weight::kAttentionHeadSP4TPolicy, weight::kAttentionGateHeadSP4TPolicy, weight::kAttentionSP4TPolicy,
    weight::kAttentionLocalHeadSP4TPolicy, weight::kAttentionValueHeadSP4TPolicy};

inline const weight::WeightLoadPolicy& mini_weight_load_policy(const MiniWeightOptions& options) {
    if (options.qualify == nullptr || weight::same_id(options.qualify->id, kMiniWeightLoadPolicy.id))
        return kMiniWeightLoadPolicy;
    return *options.qualify;
}

// The PR's calibrated and qualification routes used the shared FP16 tile arithmetic.
inline constexpr auto kMiniLowBitArithmetic = core::LowBitArithmetic::f16_group_scale;
inline constexpr auto& kMiniLowBitConsumers = core::kResidentLowBitTileArithmeticHip;
static_assert(kMiniCudaSp4Identity == core::kSp4Mma1Identity);

inline bool mini_cuda_sp4_qualification(const MiniWeightOptions& options) noexcept {
    return options.qualify_decode_only && options.qualify != nullptr &&
           weight::same_id(options.qualify->id, weight::kAttentionHeadSP4TPolicy.id);
}


inline bool mini_lowbit_storage(weight::FormatId f) {
    return f == weight::kQ4G64WeightStorage || f == weight::kQ6G64WeightStorage || f == weight::kSP4TWeightStorage;
}

// The shared SP4T consumer runs projections and the head.
inline std::span<const weight::ArithmeticId> mini_lowbit_consumers(weight::FormatId attention, weight::FormatId head) {
    if (attention == weight::kSP4TWeightStorage || head == weight::kSP4TWeightStorage)
        return core::kResidentSp4ArithmeticHip;
    return kMiniLowBitConsumers;
}

// The native load binds this only when the profile has timing rows. Each append then supplies the workload
// it actually launches. The same decoder supplies the key on the CLI and in a served cohort.
struct MiniLowBitTiming {
    profile::Inputs inputs;
    std::string device, product, weights;
    std::uint32_t capacity;
    // The promotion key of the same run (profile::ladder_promotion_execution): `promotion_weights` are the settings
    // without the pack token (the pack content identity is the scope's), `promotion` the run's scope. Unknown scope
    // (not wanted): no promotion row decides.
    std::string promotion_weights{};
    profile::PromotionScope promotion{};

    // The ordinary execution (its spelling is bound by the literal rows and receipts: unchanged).
    [[nodiscard]] std::string execution(profile::Phase phase, std::uint64_t context, unsigned lanes, unsigned rows,
                                        unsigned chunk, std::string_view route) const {
        return profile::ladder_execution({"hip", product, workload(phase, context, lanes, rows, chunk),
                                          weights + std::string(route)});
    }
    // The promotion key: the same workload and settings, the pack token left out, the scope spelled once from `promotion`.
    [[nodiscard]] std::string promotion_execution(profile::Phase phase, std::uint64_t context, unsigned lanes,
                                                  unsigned rows, unsigned chunk, std::string_view route) const {
        if (!promotion.known()) return {};
        return profile::ladder_promotion_execution({"hip", product, workload(phase, context, lanes, rows, chunk),
                                                    promotion_weights + std::string(route), promotion.scope()});
    }

    core::LowBitArithmetic select(profile::Phase phase, std::uint64_t context, unsigned lanes, unsigned rows,
                                  unsigned chunk, std::string_view route) const {
        auto request = inputs;
        // A receipt prices one prompt chunk or one decode pass over an already resident context.
        const auto ordinary = execution(phase, context, lanes, rows, chunk, route);
        const auto promoted = promotion_execution(phase, context, lanes, rows, chunk, route);
        request.regime = {phase, context, lanes, device, ordinary};
        request.regime.promotion_execution = promoted;
        return core::resident_lowbit_arithmetic(profile::resolve(kMiniProfile, request));
    }

private:
    [[nodiscard]] profile::JointWorkload workload(profile::Phase phase, std::uint64_t context, unsigned lanes,
                                                  unsigned rows, unsigned chunk) const {
        return {context, capacity, lanes, chunk, phase == profile::Phase::prefill ? rows : 0U,
                phase == profile::Phase::decode ? rows : 0U, 0U, phase == profile::Phase::decode ? 1U : 0U};
    }
};

// The admitted low-bit pack by its identity: " pack=<sha>" in the ordinary timing settings; the promotion key names it
// " lowbit=<sha>" (its scope field pack is the checkpoint content identity, which does not cover the admitted pack).
inline std::string mini_lowbit_pack_token(const weight::Digest256& identity, std::string_view name = "pack") {
    std::string out = " " + std::string(name) + "=";
    for (const auto byte : identity.bytes) {
        out += "0123456789abcdef"[byte >> 4U];
        out += "0123456789abcdef"[byte & 15U];
    }
    return out;
}

// Whether the run spells the promotion key (a sealed promotion row of the ladder, or STRIX_PROMOTION_KEY=1).
inline bool mini_promotion_key_wanted() {
    const char* request = strix::profile::promotion_key_request();
    return profile::promotion_key_wanted(kMiniProfile.ladder, request != nullptr ? request : "");
}

inline bool mini_tensor_promotion_key_wanted() {
    const char* request = strix::profile::promotion_key_request();
    return profile::promotion_key_wanted(kMiniTensorFormatBands, request != nullptr ? request : "");
}

// The decode-only qualification arm keeps the incumbent BF16 tensors beside the compact
// tensors. Ordinary weight qualification replaces the selected tensors.
struct MiniLowBitRows {
    bool decode_only = false;
    std::shared_ptr<const weight::LowbitPack> admitted{};
    core::LowBitArithmetic arithmetic = kMiniLowBitArithmetic;
    std::optional<MiniLowBitTiming> timing{};
    unsigned sp4_split_k_units{};
    bool inherited_pack{};
};

inline weight::WeightLoadPlan mini_lowbit_receipt_plan(
    profile::Name tier, const weight::WeightLoadScope& scope, weight::WeightLoadExtent extent,
    std::span<const weight::WeightLoadDecision> decisions = kMiniLowBitDecisions) {
    constexpr std::array formats{weight::kBf16WeightStorage, weight::kQ4G64WeightStorage};
    const auto& policy = tier == profile::Name::turbo ? kMiniTurboWeightPolicy : kMiniFastWeightPolicy;
    const bool enabled = scope.backend == weight::Backend::hip && scope.regime == kMiniWeightRegime &&
                         extent.context != 0U && extent.lanes != 0U;
    return weight::resolve_weight_load(weight::builtin_registry(), policy, {tier, scope, formats, enabled, false,
                                                                             {}, extent, {1, 1}}, decisions);
}

// STRIX_INK_LOWBIT_HEAD, in FAST or TURBO: "sp4t" selects the SP4 head arm (kMiniSp4HeadPolicy); "sp4t-attn" the SP4
// attention projections + head arm (weights.attention_head.sp4t@1, the arm of --qualify-decode-weights); "sp4t-attn-gate"
// the same arm plus the attention output gate (weights.attention_gate_head.sp4t@1); "0" leaves the weights unchanged.
// The column runs only on its measured backend. Explicit settings keep their own qualification admission.
inline constexpr weight::CalibratedPackBinding kMiniSp4AttnPack{kMiniSp4AttnPackFile, &kMiniSp4AttnPackIdentity};
inline constexpr weight::CalibratedPackBinding kMiniSp4GatePack{kMiniSp4GatePackFile, &kMiniSp4GatePackIdentity};

inline const weight::CalibratedPackBinding* mini_governed_sp4_pack(const weight::WeightLoadPolicy* policy) {
    if (!policy) return nullptr;
    if (weight::same_id(policy->id, weight::kAttentionHeadSP4TPolicy.id)) return &kMiniSp4AttnPack;
    if (weight::same_id(policy->id, weight::kAttentionGateHeadSP4TPolicy.id)) return &kMiniSp4GatePack;
    return nullptr;
}

inline bool mini_lowbit_head_explicit(const profile::Entry& entry) {
    return entry.status == profile::Status::explicit_env || entry.status == profile::Status::explicit_cli;
}
inline const weight::WeightLoadPolicy* mini_lowbit_head_policy(const profile::Resolution& tier, bool hip = true) {
    const auto* entry = tier.find(kMiniLowBitHead);
    if (entry == nullptr || entry->value == "0") return nullptr;
    const weight::WeightLoadPolicy* policy = entry->value == "sp4t"             ? &kMiniSp4HeadPolicy
                                             : entry->value == "sp4t-attn"      ? &weight::kAttentionHeadSP4TPolicy
                                             : entry->value == "sp4t-attn-gate" ? &weight::kAttentionGateHeadSP4TPolicy
                                             : entry->value == "sp4t-attn-vo"   ? &weight::kAttentionValueHeadSP4TPolicy
                                             : entry->value == "sp4t-attn-local" ? &weight::kAttentionLocalHeadSP4TPolicy
                                                                                : nullptr;
    if (policy == nullptr)
        throw std::invalid_argument(
            "STRIX_INK_LOWBIT_HEAD must be 0, sp4t, sp4t-attn, sp4t-attn-gate, sp4t-attn-vo or sp4t-attn-local");
    if (!hip && !mini_lowbit_head_explicit(*entry)) return nullptr;
    return tier.profile == profile::Name::fast || tier.profile == profile::Name::turbo ? policy : nullptr;
}
inline bool mini_lowbit_head(const profile::Resolution& tier, bool hip = true) {
    return mini_lowbit_head_policy(tier, hip) != nullptr;
}

// A weight qualification arm the user named (--qualify-q8, --qualify-weights, --qualify-decode-weights, --no-weight-q8):
// the SP4 head arm steps aside for it from the profile column and refuses it when set explicitly; the TURBO tier default
// stays unbound next to it (mini_tier_default_yields).
inline bool mini_explicit_weight_arm(const MiniWeightOptions& options) noexcept {
    return options.qualify != nullptr || options.qualify_q8 || options.disable_q8;
}

// The lever's arm is a decode-only arm (the BF16 image prefills, the SP4 copies decode). From the profile column it reads
// the governed pack beside the model and steps aside for any other requested
// weight arm; set explicitly it is a qualification arm (STRIX_LOWBIT_PACK) that combines with no other weight arm. The
// command line and the server call this one rule.
inline void apply_mini_lowbit_head(MiniWeightOptions& options, const profile::Resolution& tier, bool hip = true) {
    const auto* policy = mini_lowbit_head_policy(tier, hip);
    if (policy == nullptr) {
        // One record with --all-on: a selected SP4 head arm that this tier or backend does not take says so
        // (all_on_engaged.hpp).
        if (const auto* entry = tier.find(kMiniLowBitHead); entry != nullptr && entry->value != "0")
            (void)profile::all_on::engaged("STRIX_INK_LOWBIT_HEAD", false,
                                           hip ? "FAST and TURBO only" : "HIP gfx1151 only", std::cerr);
        return;
    }
    const bool explicit_arm = mini_lowbit_head_explicit(*tier.find(kMiniLowBitHead));
    const bool other_arm = mini_explicit_weight_arm(options);
    if (other_arm && !explicit_arm) return;
    if (other_arm) throw std::invalid_argument("STRIX_INK_LOWBIT_HEAD combines with no other weight arm");
    const weight::RoleStorage pack{policy->target, policy->head_target(), policy->gate_target(), policy->scope};
    const auto roles = profile::resolve_resident_weight_roles(mini_tensor_weights(tier, hip, options.tier.env), pack, !explicit_arm);
    if (!roles.has_compact()) {
        std::cerr << "strix-weight-roles/v1 compact " << policy->id.name << " replaced by tensor head/attention roles\n";
        return;
    }
    options.qualify = policy;
    options.qualify_decode_only = true;
    options.governed_sp4 = !explicit_arm && mini_governed_sp4_pack(policy) != nullptr;
    options.governed_head = !explicit_arm && policy == &kMiniSp4HeadPolicy;
}

// The served prompt form of a resident decoder (serve::FixedKvCohort reads it once, at its construction): emits-first
// (the final prompt token is a prefill row of the lane's last prompt chunk) where the served route lever is admitted, a
// W4A4 expert class is bound, or the calibrated decode-only image is bound; else the incumbent held-back route, which
// sends the final prompt token through decode_slots. The calibrated image therefore never meets the held-back route:
// its final prompt token is a BF16 prefill row on every served route, as on the command line, and only decode steps
// read the compact copies.
inline constexpr bool mini_served_prompt_emits_first(bool served_cli_route, bool moe_w4a4_bound,
                                                     bool calibrated_decode) noexcept {
    return served_cli_route || moe_w4a4_bound || calibrated_decode;
}

// The emits-first guard of an admitted pack: only the decode-only image has a BF16 prefill row that must serve the final
// prompt token; a full-image pack (and an unadmitted load) carries no such promise.
inline constexpr bool mini_decode_only_pack_route_ok(bool admitted, bool decode_only, bool emits_first) noexcept {
    return !(admitted && decode_only) || emits_first;
}

template <class Value>
bool parse_mini_weight_option(MiniWeightOptions& options, std::string_view argument, const Value& value,
                              bool native) {
    if (argument == "--profile") {
        const std::string_view tier(value());
        if (tier != "exact" && tier != "fast" && tier != "turbo")
            throw std::invalid_argument("--profile must be exact, fast or turbo");
        options.tier.profile = profile::parse(tier);
    } else if (native && argument == "--controller-planes") {
        options.tier.cli.emplace_back(kMiniControllerPlanes, value());
    } else if (argument == "--block-drafter") {
        options.tier.cli.emplace_back(std::string(spec::kBlockDraftLeverName), value());
    } else if (native && argument == "--qualify-q8") {
        options.qualify_decode_only = false;
        options.require_decode_pack = false;
        options.governed_sp4 = false;
        options.governed_head = false;
        options.qualify_q8 = true;
        options.qualify = &weight::kAttentionHeadQ8Policy;
    } else if (native && (argument == "--qualify-weights" || argument == "--qualify-decode-weights")) {
        options.qualify_decode_only = argument == "--qualify-decode-weights";
        options.require_decode_pack = options.qualify_decode_only;
        options.governed_sp4 = false;
        options.governed_head = false;
        const std::string_view key(value());
        options.qualify = weight::find_weight_load_policy(key, kMiniQualifiablePolicies);
        const bool strixpack = options.qualify && weight::is_strixpack_storage(options.qualify->target);
        bool bound = strixpack;
        for (const auto& binding : kMiniQualifiablePolicies)
            bound = bound || (options.qualify != nullptr && weight::same_id(binding.id, options.qualify->id));
        if (!bound) throw std::invalid_argument("--qualify-weights: unknown or unbound weight policy " + std::string(key));
        options.qualify_q8 = weight::same_id(options.qualify->id, kMiniWeightLoadPolicy.id);
        if (options.qualify_decode_only && !strixpack && !mini_lowbit_storage(options.qualify->target) &&
            !mini_lowbit_storage(options.qualify->head_target()))
            throw std::invalid_argument("--qualify-decode-weights requires low-bit attention or a low-bit head");
    } else if (native && argument == "--no-weight-q8") {
        options.disable_q8 = true;
    } else {
        return false;
    }
    return true;
}

// The independent attention arm uses the same native E4M3 body as the combined arm.
inline bool mini_prompt_fp8_attention(const profile::Resolution& tier) {
    const auto* entry = tier.find(kMiniPromptFp8);
    if (!entry || entry->value == "0") return false;
    if (entry->value != "1" && entry->value != "attn")
        throw std::invalid_argument("STRIX_INK_PREFILL_FP8 must be 0, attn or 1");
    if (tier.profile != profile::Name::fast && tier.profile != profile::Name::turbo)
        throw std::invalid_argument("STRIX_INK_PREFILL_FP8 requires FAST or TURBO");
    return entry->value == "attn";
}

inline bool mini_prompt_batch(const profile::Resolution& tier) {
    const auto* entry = tier.find(kMiniPromptBatch);
    if (!entry || entry->value == "0") return false;
    if (entry->value != "1") throw std::invalid_argument("STRIX_INK_PREFILL_BATCH must be 0 or 1");
    if (tier.profile != profile::Name::fast && tier.profile != profile::Name::turbo)
        throw std::invalid_argument("STRIX_INK_PREFILL_BATCH=1 requires FAST or TURBO");
    return true;
}

// Resolved operand class of the W4A4 expert lever (multi-row prefill chunks run NVFP4 expert layers through the shared
// grouped W4A4 class on CUDA): 0 = bf16 (off), 1 = nvfp4 (nearest@1), mse = nvfp4_mse, mse-gate-up = nvfp4_mse_gate_up,
// mse-r2-gate-up = nvfp4_mse_r2_gate_up, mse-r2 = nvfp4_mse_r2 (two-term activation rule r2@1 of moe_core/nvfp4_act_rule.hpp),
// r2 = nvfp4_r2 (two nearest@1 terms on both projections).
// Every value but 0 / 1 is a candidate of the route-flip re-qualification, not yet gated.
// iu4 = iu4_rot: the rotated integer class on HIP (moe_core/grouped_iu4a4.hpp; every expert layer, both projections;
// the TURBO cell, selected per prompt in the prefill regimes of kMiniLadder); CUDA declines it (BF16 tile).
inline moe_core::grouped_w4a4::Activations mini_moe_w4a4_class(const profile::Resolution& tier) {
    using A = moe_core::grouped_w4a4::Activations;
    const auto* entry = tier.find(kMiniMoeW4a4);
    const bool separate_attention = mini_prompt_fp8_attention(tier);
    if (const auto* fp8 = tier.find(kMiniPromptFp8); fp8 && fp8->value != "0" && !separate_attention) {
        if (!entry || entry->value == "0") return A::mxfp8;
        if (entry->value == "r2") return A::mxfp8_r2;
        throw std::invalid_argument("STRIX_INK_PREFILL_FP8=1 requires STRIX_INK_MOE_W4A4=0 or r2");
    }
    if (entry == nullptr || entry->value == "0") return A::bf16;
    if (entry->value == "1") return A::nvfp4;
    if (entry->value == "mse") return A::nvfp4_mse;
    if (entry->value == "mse-gate-up") return A::nvfp4_mse_gate_up;
    if (entry->value == "mse-r2-gate-up") return A::nvfp4_mse_r2_gate_up;
    if (entry->value == "mse-r2") return A::nvfp4_mse_r2;
    if (entry->value == "r2") return A::nvfp4_r2;
    if (entry->value == "iu4") return A::iu4_rot;
    throw std::invalid_argument("STRIX_INK_MOE_W4A4 must be 0, 1, mse, mse-gate-up, mse-r2-gate-up, mse-r2, r2 or iu4");
}

// Resolved state of the W4A4 expert lever (true: multi-row prefill chunks run NVFP4 expert layers as W4A4 on CUDA).
inline bool mini_moe_w4a4(const profile::Resolution& tier) {
    return mini_moe_w4a4_class(tier) != moe_core::grouped_w4a4::Activations::bf16;
}

// Resolved state of the prepared-attention round fold (HIP: the stage's plain BF16 rounds fold into their producers,
// same bits; on in every profile, STRIX_INK_PREPARED_ROUND_FOLD=0 keeps the separate rounds). The serial CLI and the
// server read it from the same resolution.
inline bool mini_prepared_round_fold(const profile::Resolution& tier) {
    const auto* entry = tier.find(kMiniPreparedRoundFold);
    if (entry == nullptr || entry->value == "0") return false;
    if (entry->value == "1") return true;
    throw std::invalid_argument("STRIX_INK_PREPARED_ROUND_FOLD must be 0 or 1");
}

// Resolved state of the narrow expert image lever (true: the checkpoint's MXFP8 expert layers load as NVFP4).
inline std::optional<weight::microscaled::Nvfp4ScaleSearch> mini_expert_nvfp4_policy(const profile::Resolution& tier) {
    using Search = weight::microscaled::Nvfp4ScaleSearch;
    const auto* entry = tier.find(kMiniExpertsNvfp4);
    if (entry == nullptr || entry->value == "0") return std::nullopt;
    if (entry->value == "1") return Search::mse_radius2;
    if (entry->value == "optimal21" || entry->value == kMiniCodaWidthTrial) return Search::mse_optimal21;
    throw std::invalid_argument("STRIX_MOE_EXPERTS_NVFP4 must be 0, 1, optimal21 or optimal21-width");
}

inline bool mini_expert_width_trial(const profile::Resolution& tier) {
    const auto* entry = tier.find(kMiniExpertsNvfp4);
    return entry && entry->value == kMiniCodaWidthTrial;
}

inline bool mini_experts_nvfp4(const profile::Resolution& tier) {
    return mini_expert_nvfp4_policy(tier).has_value();
}

inline bool mini_experts_sp3(const profile::Resolution& tier) {
    const auto* entry = tier.find(kMiniExpertsSp3);
    if (entry == nullptr || entry->value == "0") return false;
    if (entry->value == "1") return true;
    throw std::invalid_argument("STRIX_MOE_EXPERTS_SP3 must be 0 or 1");
}

inline bool mini_experts_affine4(const profile::Resolution& tier) {
    const auto* entry = tier.find(kMiniExpertsAffine4);
    if (entry == nullptr || entry->value == "0") return false;
    if (entry->value == "1") return true;
    throw std::invalid_argument("STRIX_MOE_EXPERTS_C1 must be 0 or 1");
}

inline std::filesystem::path mini_expert_affine4_dir(const profile::Resolution& tier, std::string_view checkpoint) {
    if (!mini_experts_affine4(tier)) return {};
    if (const char* path = envcfg::text("STRIX_MOE_EXPERTS_C1_DIR"); path && *path) return path;
    return std::filesystem::path(checkpoint).parent_path() / "coda-c1";
}

inline void require_mini_expert_consumer(const profile::Resolution& tier, bool supports_narrow_experts,
                                         bool supports_hip_images = true) {
    if (mini_experts_affine4(tier)) {
        if (tier.profile != profile::Name::fast && tier.profile != profile::Name::turbo)
            throw std::invalid_argument("STRIX_MOE_EXPERTS_C1=1 requires --profile fast or turbo");
        if (!supports_narrow_experts || !supports_hip_images)
            throw std::invalid_argument("STRIX_MOE_EXPERTS_C1=1 requires native HIP model execution");
        if (mini_experts_nvfp4(tier) || mini_experts_sp3(tier))
            throw std::invalid_argument("STRIX_MOE_EXPERTS_C1=1 conflicts with NVFP4 and SP3 expert images");
    }
    if (mini_experts_sp3(tier)) {
        if (tier.profile != profile::Name::fast && tier.profile != profile::Name::turbo)
            throw std::invalid_argument("STRIX_MOE_EXPERTS_SP3=1 requires --profile fast or turbo");
        if (!supports_narrow_experts || !supports_hip_images)
            throw std::invalid_argument("STRIX_MOE_EXPERTS_SP3=1 requires native HIP model execution");
        if (mini_experts_nvfp4(tier))
            throw std::invalid_argument("STRIX_MOE_EXPERTS_SP3=1 requires STRIX_MOE_EXPERTS_NVFP4=0");
    }
    if (!mini_experts_nvfp4(tier)) return;
    if (tier.profile == profile::Name::standard)
        throw std::invalid_argument("STRIX_MOE_EXPERTS_NVFP4 is forbidden under --profile exact");
    if (!supports_narrow_experts)
        throw std::invalid_argument("STRIX_MOE_EXPERTS_NVFP4=" + tier.find(kMiniExpertsNvfp4)->value +
                                    " requires native resident model execution");
    if (mini_expert_width_trial(tier) && (!supports_hip_images ||
        (tier.profile != profile::Name::fast && tier.profile != profile::Name::turbo)))
        throw std::invalid_argument("NVFP4 decode width trial requires HIP FAST or TURBO");
}

// Resolved state of the exact down-image lever (true: the HIP resident prefill stores the BF16 down image on the qualified
// target). 0 or absent = off.
inline bool mini_combine_image(const profile::Resolution& tier) {
    const auto* entry = tier.find(kMiniCombineImage);
    if (entry == nullptr || entry->value == "0") return false;
    if (entry->value == "1") return true;
    throw std::invalid_argument("STRIX_INK_COMBINE_IMAGE must be 0 or 1");
}

// Resolved state of the projected-bias attention lever (true: the CUDA prompt flash projects the relative bias; bitwise the
// image route). One value for the CLI, the gate and the server: every entry point reads it from the resolution.
inline bool mini_attn_projected_bias(const profile::Resolution& tier) {
    const auto* entry = tier.find(kMiniAttnProjectedBias);
    if (entry == nullptr || entry->value == "0") return false;
    if (entry->value == "1") return true;
    throw std::invalid_argument("STRIX_INK_ATTN_PROJECTED_BIAS must be 0 or 1");
}

// The observed route of the projected-bias lever, one line for both entry points (with the lever selected): the
// projected-bias appends the decoder submitted so far (0: every prompt chunk took the image route, whose bits are
// equal). The command line prints it after each prefill, the server once when it stops.
inline std::string mini_projected_bias_dispatches_line(std::uint64_t dispatches) {
    return "Inkling attn_projected_bias dispatches " + std::to_string(dispatches);
}

// Resolved state of the screened-head lever (true: CUDA greedy picks without a score row run the EXACT screened head;
// the same token and status as the full head). One value for the CLI, the gate and the server.
inline bool mini_screened_head(const profile::Resolution& tier) {
    const auto* entry = tier.find(kMiniScreenedHead);
    if (entry == nullptr || entry->value == "0") return false;
    if (entry->value == "1") return true;
    throw std::invalid_argument("STRIX_INK_SCREENED_HEAD must be 0 or 1");
}

// Resolved state of the FAST decode attention split (kMiniDecodeSplit; true: the CUDA step program binds the shared
// key-split decode schedule from the plan crossover on). One value for the CLI, the gate and the server.
inline bool mini_decode_split(const profile::Resolution& tier) {
    const auto* entry = tier.find(kMiniDecodeSplit);
    if (entry == nullptr || entry->value == "0") return false;
    if (entry->value == "1") return true;
    throw std::invalid_argument("STRIX_INKLING_DECODE_SPLIT must be 0 or 1");
}

// Resolved level of the verify rows lever (kMiniVerifyRows). 0 or absent = off: the per-row incumbent. 1: a HIP verify
// window takes the pitched rows head, one lanes attention launch set and the convolution tape. 2: level 1, and greedy
// picks whose scores nobody reads (verify windows without a sampled or observing reader, served cohorts whose groups
// declare no score read) go through the lanes form of the EXACT screened head (kMiniVerifyLanesPick).
inline constexpr unsigned kMiniVerifyLanesPick = 2U;
inline unsigned mini_verify_rows(const profile::Resolution& tier) {
    const auto* entry = tier.find(kMiniVerifyRows);
    if (entry == nullptr || entry->value == "0") return 0U;
    if (entry->value == "1") return 1U;
    if (entry->value == "2") return kMiniVerifyLanesPick;
    throw std::invalid_argument("STRIX_INK_VERIFY_ROWS must be 0, 1 or 2");
}

// The all-on record of the verify rows lever: the reason a selected level is not admitted (nullptr: admitted or not
// selected). The decoder admits it on HIP when a verify window of two or more rows exists (set_verify_rows).
inline const char* mini_verify_rows_decline(unsigned selected, unsigned admitted) noexcept {
    return selected != 0U && admitted == 0U ? "HIP verify windows of two or more rows only" : nullptr;
}

// Level 1 of the verify rows lever only shapes verify windows: a run that does not speculate stages none (the lanes
// pick of level 2 also serves cohorts, so it is not idle). nullptr: the lever has a window to shape or is not level 1.
inline const char* mini_verify_rows_idle(unsigned selected, bool speculating) noexcept {
    return selected == 1U && !speculating ? "the run does not speculate: no verify window runs" : nullptr;
}
// The record of both entry points (all_on_engaged.hpp): once per run, at its speculation decision.
inline void mini_record_verify_rows_idle(unsigned selected, bool speculating, std::ostream& out) {
    if (const char* idle = mini_verify_rows_idle(selected, speculating))
        (void)profile::all_on::engaged("STRIX_INK_VERIFY_ROWS", false, idle, out);
}

// Resolved speculation row (kMiniSpeculation): true = auto. The one default of the command line and the server; an
// explicit --speculation of either entry point wins over it.
inline bool mini_speculation(const profile::Resolution& tier) {
    const auto* entry = tier.find(kMiniSpeculation);
    if (entry == nullptr || entry->value == "off") return false;
    if (entry->value == "auto") return true;
    throw std::invalid_argument("STRIX_INK_SPECULATION must be off or auto");
}

inline bool mini_resident_sampling_tier(profile::Name tier) noexcept {
    return tier == profile::Name::fast || tier == profile::Name::turbo;
}

// The verify rows level a speculating run selects: its verify windows take the rows body (level >= 1, an exact lever);
// a run that does not speculate keeps the row's own level.
inline unsigned mini_speculation_verify_rows(unsigned verify_rows, bool speculating) noexcept {
    return speculating ? std::max(verify_rows, 1U) : verify_rows;
}

// The effective speculation of one run, the one rule of the command line and the server. `requested`: the run asks
// for speculation (an explicit --speculation / --dspark, else the row kMiniSpeculation); `explicit_request`: it came
// from the run's own flags. A backend without verify windows declines with its own reason.
struct MiniSpeculationPolicy {
    bool requested = false;
    bool explicit_request = false;
    bool admitted = false;      // this run speculates
    std::string_view reason{};  // why a requested speculation was declined (empty: nothing declined)
};

inline constexpr MiniSpeculationPolicy mini_speculation_policy(bool requested, bool explicit_request,
                                                               std::string_view backend_decline = {}) noexcept {
    MiniSpeculationPolicy policy{requested, explicit_request, requested, {}};
    if (!requested) return policy;
    if (!backend_decline.empty()) {
        policy.admitted = false;
        policy.reason = backend_decline;
    }
    return policy;
}

// The block drafter's arm of a tier under the shared per-regime selector (spec::ArmSelector), from the model data
// (models/inkling2-mini.toml [drafter.policy.block_by_default] / [drafter.policy.block_wins_ties]): by_default = the block
// drafter beside the checkpoint binds beside the MTP sidecar without being named; wins_ties = its inconclusive probe
// episodes hand it the decode. A tier without a row binds it only when named and never takes ties.
struct MiniBlockArm {
    bool by_default = false;
    bool wins_ties = false;
};

inline constexpr MiniBlockArm mini_block_arm(profile::Name tier) noexcept {
    namespace spec_data = strix::model_data::inkling2_mini::drafter::policy;
    switch (tier) {
    case profile::Name::standard: return {spec_data::block_by_default::exact, spec_data::block_wins_ties::exact};
    case profile::Name::fast: return {spec_data::block_by_default::fast, spec_data::block_wins_ties::fast};
    case profile::Name::turbo: return {spec_data::block_by_default::turbo, spec_data::block_wins_ties::turbo};
    default: return {};
    }
}

// "strix-speculation/v1 requested auto|off source row|flag effective auto|off verify_rows N[ declined <reason>]": the
// effective speculation of a run, printed alike by the command line and the server.
inline std::string mini_speculation_line(const MiniSpeculationPolicy& policy, unsigned verify_rows) {
    std::string line = "strix-speculation/v1 requested ";
    line += policy.requested ? "auto" : "off";
    line += policy.explicit_request ? " source flag" : " source row";
    line += " effective ";
    line += policy.admitted ? "auto" : "off";
    line += " verify_rows " + std::to_string(verify_rows);
    if (!policy.reason.empty()) {
        line += " declined ";
        line += policy.reason;
    }
    return line;
}

// The depth table by live lanes of a run (model data, spec::resolve_depth_by_live): the model's max_draft_by_live, or a
// named table of the TOML (STRIX_DEPTH_BY_LIVE=taper -> max_draft_by_live_taper) in FAST and TURBO. The command line and
// the server resolve and print it alike (spec::depth_by_live_line).
inline spec::DepthByLiveChoice mini_depth_by_live(profile::Name tier) {
    namespace policy = model_data::inkling2_mini::drafter::policy;
    static constexpr spec::NamedDepthTable named[] = {{"taper", policy::max_draft_by_live_taper}};
    const char* requested = envcfg::text(spec::kDepthByLiveControl);
    return spec::resolve_depth_by_live(requested ? requested : "", profile::includes_fast(tier),
                                       policy::max_draft_by_live, named);
}

// The mixed-round candidate offers the configured solo depth on each admitted lane; a named depth table
// (mini_depth_by_live, effective != model) is served as it is.
inline std::vector<std::uint32_t> mini_served_draft_by_live(bool mixed_rounds = false,
                                                            const spec::DepthByLiveChoice* depth = nullptr) {
    if (depth != nullptr && depth->effective != "model") return depth->rows;
    constexpr auto& policy = model_data::inkling2_mini::drafter::policy::max_draft_by_live;
    std::vector<std::uint32_t> rows;
    for (const auto depth_rows : policy)
        rows.push_back(static_cast<std::uint32_t>(mixed_rounds ? policy[0] : depth_rows));
    return rows;
}

// Resolved value of the served route lever (true: the server runs the command line's route, kMiniServedCliRoute).
// 0 or absent = off: the held-back served route. Read (and validated) by the server only: the command line always runs
// its own route and reports the lever as not applicable (mini_served_route_cli_line).
inline bool mini_served_cli_route(const profile::Resolution& tier) {
    const auto* entry = tier.find(kMiniServedCliRoute);
    if (entry == nullptr || entry->value == "0") return false;
    if (entry->value == "1") return true;
    throw std::invalid_argument("STRIX_INK_SERVED_CLI_ROUTE must be 0 or 1");
}

// The served route a server requests: the resolved value on every backend (the builtin runs it; an explicit 0 keeps the
// held-back route). The route's per-slot working memory (the command line's chunk instead of the 128-row held-back
// chunk) never costs a session slot: the served load's chunk ladder (mini_served_prefill_fallback_rows) keeps the held-back
// 128 rows as the smaller candidate wherever the command line's chunk would.
inline bool mini_served_route_request(const profile::Resolution& tier) { return mini_served_cli_route(tier); }

// The command line's receipt of the served route lever: the requested value as the resolution holds it (unparsed, so a
// malformed server setting never aborts the command line) and that it does not apply here.
inline std::string mini_served_route_cli_line(const profile::Resolution& tier) {
    const auto* entry = tier.find(kMiniServedCliRoute);
    const std::string_view requested = entry == nullptr ? std::string_view("0")
                                       : entry->requested.empty() ? std::string_view(entry->value)
                                                                  : std::string_view(entry->requested);
    return "strix-served-route/v1 requested " + std::string(requested) +
           " effective n/a (strix-serve only; the command line runs its own route)";
}

inline bool mini_controller_one_plane(const profile::Resolution& tier) {
    const auto* entry = tier.find(kMiniControllerPlanes);
    if (entry == nullptr || entry->value == "3") return false;
    if (entry->value != "1") throw std::invalid_argument("controller planes must be 1 or 3");
    if (tier.profile != profile::Name::fast && tier.profile != profile::Name::turbo)
        throw std::invalid_argument("one controller plane requires --profile fast or turbo");
    return true;
}

// "on", "off" or "declined" (selected, but the target does not run it): the state name of a lever in the startup lines
// (down_image, prepared_round_fold), the same text in the CLI, the gate and the server.
inline const char* mini_down_image_name(bool active, bool selected) { return active ? "on" : selected ? "declined" : "off"; }
inline const char* mini_round_fold_name(bool active, bool selected) { return mini_down_image_name(active, selected); }
// Effective verify rows level against the selected one: off, on (level 1), on+lanes-pick (level 2), declined (nothing
// admitted), on+lanes-pick-declined (level 2 selected, the decoder has no screened head: compact head or no screen).
inline const char* mini_verify_rows_name(unsigned active, unsigned selected) {
    if (active == 0U) return selected == 0U ? "off" : "declined";
    if (active >= kMiniVerifyLanesPick) return "on+lanes-pick";
    return selected >= kMiniVerifyLanesPick ? "on+lanes-pick-declined" : "on";
}
// The level a server runs of the decoder's admitted one (its startup receipt): the server stages no verify window, so
// its lanes pick screens only cohorts of two or more distinct admitted slots (the incumbent served route, and the
// served CLI route's one-pass cohorts, mini_served_pass_screened). A one-slot server runs level 1
// (on+lanes-pick-declined); a one-slot command line keeps the decoder's level (its verify windows screen through the
// lanes pick).
inline unsigned mini_served_verify_rows(unsigned active, std::size_t admitted_slots) {
    return active >= kMiniVerifyLanesPick && admitted_slots < 2U ? 1U : active;
}

// What the decoder's backend admitted of the resolved levers: the effective state every entry point reports.
struct MiniDecoderLevers {
    bool down_image = false;           // the BF16 down image route is active
    bool prepared_round_fold = false;  // the prepared-attention round fold runs
    MiniHead head{};                   // the greedy head the decoder runs (screened-head lever) and why
    unsigned verify_rows = 0U;         // verify rows level admitted (mini_verify_rows: 0 off, 1 rows, 2 rows + lanes pick)
    bool dense_a4w4 = false;           // the A4W4 dense projections run (mini_dense_a4w4 roles; HIP builds the images)
};

// The lever value as role bits: "0" / absent = none, "all", or a set of the letters q r g k v o (each at most once).
inline unsigned mini_dense_a4w4_roles(std::string_view value) {
    if (value.empty() || value == "0") return 0U;
    if (value == "all") return kMiniDenseAll;
    constexpr std::string_view letters = "qrgkvo";
    unsigned roles = 0U;
    for (const char c : value) {
        const auto at = letters.find(c);
        if (at == std::string_view::npos || (roles & (1U << at)) != 0U)
            throw std::invalid_argument("STRIX_INK_DENSE_A4W4 must be 0, all, or distinct letters of qrgkvo");
        roles |= 1U << at;
    }
    return roles;
}
inline unsigned mini_dense_a4w4(const profile::Resolution& tier) {
    const auto* entry = tier.find(kMiniDenseA4w4);
    const unsigned roles = entry == nullptr ? 0U : mini_dense_a4w4_roles(entry->value);
    if (roles != 0U && tier.profile != profile::Name::fast && tier.profile != profile::Name::turbo)
        throw std::invalid_argument("STRIX_INK_DENSE_A4W4 requires FAST or TURBO");
    return roles;
}

// Backend of this translation unit's device build, for the entry points compiled once per backend.
#if defined(__HIPCC__)
inline constexpr std::string_view kMiniBuildBackend = "hip";
#else
inline constexpr std::string_view kMiniBuildBackend = "cuda";
#endif

inline bool mini_window_programs_requested() {
    return serve::resident_window_programs_requested("STRIX_INKLING_WINDOW_PROGRAMS", kMiniBuildBackend == "hip");
}

// The one place a resident decoder takes its resolved profile levers; the serial CLI, the gate and the server all call
// it, so a lever cannot reach one entry point and not the others. Returns what the backend admitted (a lever the target
// does not run is declined, not silently reported as on).
template <class Decoder>
MiniDecoderLevers configure_mini_decoder(Decoder& decoder, moe_core::grouped_w4a4::Activations moe_w4a4,
                                         bool combine_image, bool prepared_round_fold, bool attn_projected_bias,
                                         bool screened_head, unsigned verify_rows, bool route_prune,
                                         unsigned dense_a4w4 = 0U, bool fp8_attention = false,
                                         bool block_scaled_moe_decode = false, bool expert_gemm_turbo = false,
                                         bool route_ksplit = false, bool block_scaled_moe_column = false) {
    decoder.set_route_prune(route_prune);
    decoder.set_expert_gemm_turbo(block_scaled_moe_decode && expert_gemm_turbo);
    if constexpr (requires { decoder.set_route_ksplit(route_ksplit); }) decoder.set_route_ksplit(route_ksplit);
    else if (route_ksplit) throw std::invalid_argument("STRIX_HIP_MOE_ROUTE_KSPLIT: this decoder has no fused router");
    namespace gemm = moe_core::expert_gemm;
    if (block_scaled_moe_decode && (!block_scaled_moe_column || gemm::override_from_env() == gemm::Override::fused)) {
        decoder.enable_block_scaled_moe_decode();  // explicit request: a refusal refuses the load
    } else if (block_scaled_moe_decode) {
        // For the TURBO column default, a device or build without
        // the SM120 image declines it (the decoder already recorded the strix-decline/v1 line) and keeps FAST's MoE.
        try {
            decoder.enable_block_scaled_moe_decode();
        } catch (const std::invalid_argument&) {
            decoder.set_expert_gemm_turbo(false);
        }
    }
    decoder.set_moe_w4a4(moe_w4a4);
    decoder.set_prompt_fp8_attention(fp8_attention);
    decoder.set_attention_projected_bias(attn_projected_bias);
    MiniDecoderLevers levers;
    levers.dense_a4w4 = decoder.set_dense_a4w4(dense_a4w4);
    levers.prepared_round_fold = decoder.set_prepared_round_fold(prepared_round_fold);
    levers.down_image = decoder.set_combine_image(combine_image);
    levers.verify_rows = decoder.set_verify_rows(verify_rows);
    if (const char* decline = mini_verify_rows_decline(verify_rows, levers.verify_rows)) {
        static const bool recorded = profile::all_on::engaged("STRIX_INK_VERIFY_ROWS", false, decline, std::cerr);
        (void)recorded;
    }
    levers.head = decoder.set_screened_head(screened_head);
    return levers;
}

template <class Decoder>
MiniDecoderLevers configure_mini_decoder(Decoder& decoder, const profile::Resolution& tier) {
    return configure_mini_decoder(decoder, mini_moe_w4a4_class(tier), mini_combine_image(tier),
                                  mini_prepared_round_fold(tier), mini_attn_projected_bias(tier),
                                  mini_screened_head(tier), mini_verify_rows(tier), mini_route_prune(tier),
                                  mini_dense_a4w4(tier), mini_prompt_fp8_attention(tier),
                                  mini_block_scaled_moe_decode(tier, kMiniBuildBackend),
                                  mini_expert_gemm_turbo(tier), mini_route_ksplit(tier, kMiniBuildBackend),
                                  mini_block_scaled_moe_from_column(tier));
}

// The expert operand class a run on `backend` ("hip", "cuda") executes. The NVFP4 W4A4 classes run on the CUDA backend only
// and the rotated integer class (iu4_rot) on the HIP backend only: a selected class that the backend cannot run is
// refused, never replaced by the BF16 tile under the class's name. Every entry point (generation CLI, gate, step program,
// server) admits through here before it reports or binds the class.
inline moe_core::grouped_w4a4::Activations admit_mini_moe_w4a4(moe_core::grouped_w4a4::Activations activations,
                                                                std::string_view backend) {
    using A = moe_core::grouped_w4a4::Activations;
    if (activations == A::bf16) return activations;
    if (moe_core::grouped_w4a4::uses_mxfp8(activations) && backend != "cuda")
        throw std::invalid_argument("STRIX_INK_PREFILL_FP8=1 requires CUDA sm120");
    const bool rotated = activations == A::iu4_rot;
    if (rotated ? backend != "hip" : backend != "cuda")
        throw std::invalid_argument(std::string("STRIX_INK_MOE_W4A4 selects ") +
                                    moe_core::grouped_w4a4::identity(activations) + ": the " + std::string(backend) +
                                    (rotated ? " backend has no rotated integer expert tile (HIP only)"
                                             : " backend has no grouped W4A4 tile (CUDA only)") +
                                    "; select 0 to run the BF16 tile");
    return activations;
}

// The shared expert GEMM switch (STRIX_MOE_EXPERT_GEMM=w4a4, moe_core/expert_gemm_select.hpp) on the HIP backend: the
// table's body for NVFP4 / MXFP8 banks on RDNA prefill launches is the rotated integer class, under the model's a4_policy
// recipe (Decoder::set_moe_w4a4 reads the policy when the switch is set). It selects the class wherever the model's own
// lever (STRIX_INK_MOE_W4A4) resolves to the BF16 tile; a class that lever selects is kept.
inline bool mini_table_iu4(std::string_view backend) {
    return backend == "hip" && moe_core::expert_gemm::override_from_env() == moe_core::expert_gemm::Override::w4a4;
}
inline moe_core::grouped_w4a4::Activations admit_mini_moe_w4a4(const profile::Resolution& tier, std::string_view backend) {
    if (mini_prompt_fp8_attention(tier) && backend != "cuda")
        throw std::invalid_argument("STRIX_INK_PREFILL_FP8=attn requires CUDA sm120");
    const auto selected = mini_moe_w4a4_class(tier);
    if (selected == moe_core::grouped_w4a4::Activations::bf16 && mini_table_iu4(backend))
        return admit_mini_moe_w4a4(moe_core::grouped_w4a4::Activations::iu4_rot, backend);
    return admit_mini_moe_w4a4(selected, backend);
}

// The charged re-probe episodes this backend's build runs: the model TOML's [drafter.policy.probe_loss] row for it
// (spec::resolve_probe_loss), the fixed interval where the TOML has none. mini_probe_loss: the same row for a backend
// chosen at run time (the server, compiled once for both backends).
[[nodiscard]] constexpr double mini_probe_loss(bool hip) noexcept {
    return hip ? strix::spec::kFixedReprobeInterval : model_data::inkling2_mini::drafter::policy::probe_loss::cuda;
}
inline constexpr double kMiniProbeLoss = mini_probe_loss(kMiniBuildBackend == "hip");
// models/inkling2-mini.toml [drafter.policy] probe_drafts (spec::ArmSelectorConfig::probe_drafts), every backend.
inline constexpr bool kMiniProbeDrafts = model_data::inkling2_mini::drafter::policy::probe_drafts;

// SCL defaults (off; --scl / STRIX_SCL turn it on): the model TOML's [quality.adaptive] row, one value for the command
// line and the server resolvers (quality::scl::resolve over it on both).
[[nodiscard]] inline quality::scl::Params mini_scl_defaults() {
    namespace row = model_data::inkling2_mini::quality::adaptive;
    quality::scl::Params p;
    p.tau = static_cast<float>(row::tau);
    p.tau_branch = static_cast<float>(row::tau_branch);
    p.alpha = static_cast<float>(row::alpha);
    p.plausible = static_cast<float>(row::plausible);
    p.tap_layer = static_cast<std::uint32_t>(row::tap);
    p.branches = static_cast<std::uint32_t>(row::branches);
    p.depth = static_cast<std::uint32_t>(row::depth);
    quality::scl::validate(p);
    return p;
}

// The two drafters' order under the shared selector on a backend (models/inkling2-mini.toml [drafter.policy.block_lead]):
// a backend with a row puts the block arm first (the incumbent and the fallback) and probes the MTP sidecar only while
// the block arm emits at most that many tokens per pass (spec::ArmSelector probe_max_tokens); without a row the sidecar
// is arm 0 and the block arm probes without a ceiling (HIP).
struct MiniArmOrder {
    bool block_first = false;
    double sidecar_probe_max_tokens = std::numeric_limits<double>::infinity();
};
[[nodiscard]] constexpr MiniArmOrder mini_arm_order(bool hip) noexcept {
    if (hip) return {};
    return {true, model_data::inkling2_mini::drafter::policy::block_lead::cuda};
}
// The block drafter beside the checkpoint binds by default in the tiers of [drafter.policy.block_by_default]: on HIP, and
// on a backend whose [drafter.policy.block_lead] row orders the arms (CUDA); elsewhere only when named.
[[nodiscard]] constexpr bool mini_block_by_default(profile::Name tier, bool hip) noexcept {
    return mini_block_arm(tier).by_default && (hip || mini_arm_order(hip).block_first);
}

// STRIX_MOE_TAIL, the R1 MoE tail of the packed one-row route: one read for both backends, on by default on both ("0"
// turns it off). HIP: EXACT receipt, docs/optimizations.md#inkling2-hip-bank-tail. CUDA: RTX PRO receipt 11-30 (EXACT
// ids equal, decode +1..2 % plain and with the default drafter).
inline constexpr bool kMiniMoeTailDefault = true;
inline bool mini_moe_tail_switch(bool hip_default = kMiniMoeTailDefault) {
    return strix::envcfg::flag("STRIX_MOE_TAIL", hip_default,
                               hip_default ? strix::EnvFlagMatch::exact : strix::EnvFlagMatch::first_character);
}

inline bool mini_residual_bank_batch_switch() {
    return strix::env_flag_default_on("STRIX_RESIDUAL_BANK_BATCH");
}

// A Resolution keeps a pointer to the Engine it resolved against, so the SP3 variant of `engine` (its table plus the
// SP3 qualification row) must outlive the call: one stable object per distinct engine, never a local copy.
inline const profile::Engine& mini_sp3_engine(const profile::Engine& engine) {
    static std::mutex lock;
    static std::deque<profile::Engine> pool;
    const std::lock_guard guard(lock);
    const std::span<const profile::Lever> table = engine.table.data() == kMiniHipLevers.data()
        ? std::span<const profile::Lever>(kMiniHipSp3Levers) : std::span<const profile::Lever>(kMiniSp3Levers);
    for (const auto& known : pool)
        if (known.table.data() == table.data() && known.tag == engine.tag && known.allow_env == engine.allow_env &&
            known.quality_rows == engine.quality_rows &&
            known.turbo_version == engine.turbo_version && known.variants.data() == engine.variants.data() &&
            known.variants.size() == engine.variants.size() && known.ladder.data() == engine.ladder.data() &&
            known.ladder.size() == engine.ladder.size())
            return known;
    auto& added = pool.emplace_back(engine);
    added.table = table;
    return added;
}

inline profile::Resolution resolve_mini_weight_profile(const MiniWeightOptions& options, profile::Inputs inputs,
                                                       const profile::Engine& engine = kMiniProfile) {
    if (options.qualify && weight::is_strixpack_storage(options.qualify->target)) {
        const auto entry = std::ranges::find_if(kMiniProfile.table, [&](const profile::Lever& lever) {
            return weight::id_has_key(options.qualify->id, lever.name);
        });
        if (entry != kMiniProfile.table.end()) inputs.cli.emplace_back(entry->name, entry->target);
    }
    const auto* cli = profile::last_setting(inputs.cli, kMiniExpertsSp3);
    const char* env = profile::environment(inputs.env, kMiniExpertsSp3Lever.env);
    const bool sp3 = cli ? *cli != "0" : env && std::string_view(env) != "0";
    const auto* affine_cli = profile::last_setting(inputs.cli, kMiniExpertsAffine4);
    const char* affine_env = profile::environment(inputs.env, "STRIX_MOE_EXPERTS_C1");
    const bool affine = affine_cli ? *affine_cli == "1" : affine_env && std::string_view(affine_env) == "1";
    if (sp3 || affine) {
        inputs.startup_device.clear();
        inputs.regime.startup_device = {};
    }
    const auto& backend_engine = mini_backend_profile(engine, inputs.backend);
    auto resolved = profile::resolve(sp3 ? mini_sp3_engine(backend_engine) : backend_engine, inputs);
    for (auto& entry : resolved.entries) {
        if (entry.lever && entry.lever->name == kMiniCudaSp4 && entry.value != "0" &&
            mini_lowbit_head_explicit(entry)) {
            entry.value = "0";
            entry.status = profile::Status::off;
            entry.reason = "use --qualify-decode-weights for the CUDA SP4 qualification arm";
        }
    }
    return resolved;
}

inline std::optional<weight::StrixPackLoad> admit_mini_strixpack_receipt(profile::Resolution& tier) {
    const auto load = weight::bind_strixpack_load(tier);
    if (!tier.allow_pending)
        std::erase_if(tier.entries, [](const profile::Entry& entry) {
            const auto* policy = entry.lever ? weight::find_weight_load_policy(entry.lever->name) : nullptr;
            return policy && weight::is_strixpack_storage(policy->target) && entry.reason.empty();
        });
    return load;
}

inline profile::Resolution resolve_mini_profile(const MiniWeightOptions& options, bool native_execution) {
    auto tier = resolve_mini_weight_profile(options, options.tier);
    // Native CLI (including the CUDA step program), gate and server admit the weight request before routing.
    if (const auto load = admit_mini_strixpack_receipt(tier); native_execution && load)
        load->require_loadable();
    tier.weights.require_honoured();
    // TURBO nests FAST: the Q8_0 arm is admitted wherever FAST admits it.
    if (options.qualify_q8 && ((tier.profile != profile::Name::fast && tier.profile != profile::Name::turbo) ||
                               options.disable_q8 || !native_execution))
        throw std::invalid_argument("--qualify-q8 requires --profile fast or turbo and native model execution");
    // A low-bit arm is a FAST candidate or, failing the FAST gate, a TURBO one.
    if (options.qualify != nullptr &&
        ((tier.profile != profile::Name::fast && tier.profile != profile::Name::turbo) || options.disable_q8 ||
         !native_execution))
        throw std::invalid_argument("--qualify-weights requires --profile fast or turbo and native model execution");
    if (mini_integer_selection(tier).active() && !native_execution)
        throw std::invalid_argument("Inkling 2 Mini integer projection measurement requires native execution");
    static_cast<void>(mini_moe_w4a4(tier));  // refuse a malformed or unrunnable explicit switch early
    static_cast<void>(mini_prepared_round_fold(tier));
    static_cast<void>(mini_combine_image(tier));
    static_cast<void>(mini_attn_projected_bias(tier));
    static_cast<void>(mini_screened_head(tier));
    static_cast<void>(mini_verify_rows(tier));
    static_cast<void>(mini_route_ksplit(tier, "hip"));  // the tier refusal only; the backend decline is configure's
    if (mini_route_prune(tier) && !native_execution)
        throw std::invalid_argument("STRIX_INK_ROUTE_PRUNE=1 requires native Inkling execution");
    mini_defer_vision_recipe(tier);  // image input only: re-admitted and checked by the image opener
    require_mini_expert_consumer(tier, native_execution);
    static_cast<void>(mini_controller_one_plane(tier));
    attn_core::turbo_prefill::admit_tier(tier.profile == profile::Name::turbo);
    if (core::resident_lowbit_arithmetic(tier) != kMiniLowBitArithmetic && !native_execution)
        throw std::invalid_argument("the low-bit arithmetic candidate requires native HIP execution");
    static_cast<void>(mini_lowbit_head(tier));
    spec::require_block_draft_execution(spec::block_draft_selection(tier));
    static_cast<void>(mini_dense_a4w4(tier));
    return tier;
}

// The grouped MoE FAST default is a startup ladder row (kMiniStartupLadder: HIP gfx1151). The front-end resolution
// (strix-serve options, the command line) runs before the device is bound, so that row cannot match there and the
// column stays at its builtin. Once the HIP device is bound, the resolution of the same request with the device named
// decides at load (one identity per process): the profile default binds `wide` unless an explicit route or MoE override
// is set, which declines it with the strix-decline/v1 line. An explicit setting was already resolved at the front end.
// Returns the device-bound resolution (the caller also reads its expert image cell).
inline profile::Resolution mini_bind_hip_startup_device(MiniWeightOptions& weights, std::string_view arch,
                                                        bool& wide, bool overrides, std::ostream& log) {
    if (weights.tier.backend.empty()) weights.tier.backend = "hip";
    if (!arch.empty()) weights.tier.startup_device = std::string(arch);
    auto tier = resolve_mini_weight_profile(weights, weights.tier);
    if (!wide && mini_wide_grouped_moe(tier)) {
        if (!overrides) wide = true;
        else
            serve::report_hip_grouped_decision({.grouped = false, .pretile = false, .identity = "packed-r1",
                .decline = "fast default declined: an explicit grouped decode, route prune or integer MoE override is set"},
                log);
    }
    return tier;
}

// STRIX_INK_MOE_BLOCK_SCALED_DECODE=1 set explicitly (the block-scaled MoE decode image).
inline bool mini_block_scaled_decode_requested() {
    const char* v = envcfg::text("STRIX_INK_MOE_BLOCK_SCALED_DECODE");
    return v && v[0] == '1' && v[1] == '\0';
}

// CUDA FAST under STRIX_CUDA_FAST_GROUPED_MOE=1, or unset in a regime where the fixed image wins
// (serve::ResidentArithmeticPolicy::cuda_fixed_grouped_wins over `regime`, bind_fixed_grouped_entry): the resolution's
// grouped entry becomes `all` before strix-serve or the command line reads it, so both bind one image and the receipts
// and the fingerprint name it. The regime is startup configuration (admitted speculation, configured lanes), never the
// live width. `route_ok`: no route prune, no integer MoE decode and no grouped decode flag. Returns true when the
// switch bound the fixed image (the policy's cuda_fixed_grouped fact, ResidentArithmeticPolicy::bound).
inline bool mini_bind_cuda_fixed_grouped(profile::Resolution& tier, bool cuda, bool expert_batch_decode_flag,
                                         serve::ResidentArithmeticPolicy::ServedMoeRegime regime, std::ostream& out) {
    using Policy = serve::ResidentArithmeticPolicy;
    if (!cuda || !profile::includes_fast(tier.profile)) return false;
    const bool route_ok = !expert_batch_decode_flag && !mini_route_prune(tier) &&
                          mini_integer_selection(tier).decode_moe == MiniIntegerMode::off &&
                          // A block-scaled MoE decode (explicit, review P2, or the TURBO column) keeps its own image:
                          // decline the grouped bind.
                          !mini_block_scaled_decode_requested() && !mini_block_scaled_moe_decode(tier, "cuda");
    const auto mode = Policy::cuda_fixed_grouped_mode();
    for (auto& entry : tier.entries) {
        if (!entry.lever || entry.lever->name != kMiniWideGroupedMoe) continue;
        // Unset, the regime decides only the FAST profile default; an explicit setting (1, all, 0, the decode-step
        // plan's overlay) keeps the meaning it has with the switch off.
        const bool by_default = Policy::explicit_grouped_text(entry).empty();
        const bool requested = by_default ? Policy::report_cuda_fixed_grouped(mode, regime, out)
                                          : mode == Policy::CudaFixedGroupedMode::on;
        return Policy::bound(tier.profile, false, requested).bind_fixed_grouped_entry(&entry, route_ok, out);
    }
    return false;
}

// Keep serve-only choices out of the serial receipt. The decode gates consume
// the same expert recipe as their served candidate, with a route tap. A native HIP command line keeps the
// grouped MoE switch (1 or the FAST default): it binds the same shared resolver as strix-serve. `cuda_fixed_grouped`
// (mini_bind_cuda_fixed_grouped): the command line keeps the fixed image strix-serve binds.
inline void mini_cli_decline_served_route(profile::Resolution& tier, bool register_gate = false,
                                          bool resident_step_gate = false, bool hip_grouped = false,
                                          bool cuda_fixed_grouped = false) {
    for (auto& entry : tier.entries) {
        if (!entry.lever || (entry.lever->name != kMiniServedCliRoute && entry.lever->name != kMiniWideGroupedMoe))
            continue;
        if (entry.lever->name == kMiniWideGroupedMoe &&
            ((register_gate && entry.value == "wmma") ||
             ((resident_step_gate || cuda_fixed_grouped) && entry.value == lowprec::kCudaFixedGroupedBf16Value)))
            continue;
        if (entry.lever->name == kMiniWideGroupedMoe && hip_grouped && entry.value == "1") continue;
        if (entry.value == entry.lever->builtin && entry.requested.empty()) continue;
        if (entry.requested.empty()) entry.requested = entry.value;
        entry.value = std::string(entry.lever->builtin);
        entry.status = profile::Status::off;
        entry.reason = "strix-serve only: the command line runs its own route";
    }
}

// What the ladder's timing rows need to know about the run beyond its device class: the device product identity (shared
// cost identity, MiniWeightScope::cost_device), the resident context capacity and the prefill chunk. Empty product or
// zero capacity or chunk: the execution is not known and no timing row decides (the tier below runs).
struct MiniPromptExecution {
    std::string_view product;
    std::uint64_t context = 0;
    std::uint32_t chunk = 0;
    std::string_view backend = kMiniBuildBackend;  // the backend the run executes on (host tests name another)
    // The run's promotion scope (profile::promotion_scope: pack content identity, route, ranks); null or unknown: the
    // run spells no promotion key and no sealed promotion row decides.
    const profile::PromotionScope* promotion = nullptr;
};

// Match the serial loader: the request owns its positions and a prompt shorter than the nominal chunk has one
// prompt-sized pass. A server's reservation and its workspace size are admission inputs, outside this decision.
[[nodiscard]] inline MiniPromptExecution mini_request_prompt_execution(MiniPromptExecution run, std::uint64_t tokens,
                                                                       std::uint64_t positions) {
    run.context = positions;
    if (tokens != 0U) run.chunk = static_cast<std::uint32_t>(std::min<std::uint64_t>(run.chunk, tokens));
    return run;
}

[[nodiscard]] inline profile::JointWorkload mini_prompt_workload(const MiniPromptExecution& run, std::uint64_t tokens) {
    return {tokens, std::max(run.context, tokens), 1U, run.chunk, run.chunk, 0U, 0U, 0U};
}

// The spelling of Regime::execution of one prompt (strix::profile::ladder_execution): the same function for the command
// line, the gate and the server, so a band receipt binds one reference whatever the entry point.
inline std::string mini_ladder_execution(const MiniPromptExecution& run, std::uint64_t tokens) {
    return profile::ladder_execution({run.backend, run.product, mini_prompt_workload(run, tokens)});
}

// The promotion key of the same workload (profile::ladder_promotion_execution). The capacity is request-sized: the
// command line reserves prompt + generation budget and a decode regime prices its resident positions, so a sealed row
// binds every request inside its band instead of one capacity. Empty without a known scope.
inline std::string mini_promotion_execution(const MiniPromptExecution& run, const profile::JointWorkload& workload) {
    if (run.promotion == nullptr || !run.promotion->known()) return {};
    return profile::ladder_promotion_execution({run.backend, run.product, workload, {}, run.promotion->scope()},
                                               profile::PromotionCapacity::request_sized);
}

// The profile receipt of a resolution that spelled the promotion key, one line on stderr tagged with its phase
// (tools/strix-gate/promote.py drafts a manifest entry from the promotion_reference of the lever it promotes). Printed
// only when the run asks for it (STRIX_PROMOTION_KEY=1): a sealed row spells the key on every run, not the receipt.
inline void mini_print_promotion_receipt(const profile::Resolution& resolution, profile::Phase phase) {
    const char* request = strix::profile::promotion_key_request();
    if (request == nullptr || std::string_view(request) != "1") return;
    std::cerr << "strix-profile-receipt/v1 phase=" << (phase == profile::Phase::prefill ? "prefill" : "decode") << ' '
              << resolution.json() << '\n';
}

// One scoped selection for serial CLI, the gate and each served prompt. Explicit
// selection was already validated during parsing and keeps its precedence. `receipt` (the command line's resolution)
// declines the served route lever as the command line's own resolution does. `run`: the execution the timing rows bind
// (mini_ladder_execution); default: unknown, so no ladder row decides.
inline moe_core::grouped_w4a4::Activations mini_prompt_moe(const MiniWeightOptions& options,
                                                         std::string_view device, std::uint64_t tokens,
                                                         bool print = true, profile::Resolution* receipt = nullptr,
                                                         const MiniPromptExecution& run = {}) {
    auto inputs = options.tier;
    const auto execution = mini_ladder_execution(run, tokens);
    const auto promoted = mini_promotion_execution(run, mini_prompt_workload(run, tokens));
    inputs.regime = {profile::Phase::prefill, tokens, 1, device, execution};
    inputs.regime.promotion_execution = promoted;
    auto selected = resolve_mini_weight_profile(options, inputs);
    admit_mini_strixpack_receipt(selected);
    if (mini_integer_selection(selected).prefill_moe != MiniIntegerMode::off) {
        const auto legacy = std::ranges::find_if(selected.entries, [](const profile::Entry& entry) {
            return entry.lever->name == kMiniMoeW4a4;
        });
        if (legacy != selected.entries.end() && legacy->value != legacy->lever->off) {
            legacy->value = legacy->lever->off;
            legacy->status = profile::Status::off;
            legacy->reason = "the explicit integer prefill measurement owns the expert projections";
            legacy->ladder.clear();
        }
    }
    if (!promoted.empty()) mini_print_promotion_receipt(selected, profile::Phase::prefill);
    if (print)
        for (const auto& entry : selected.entries)
            if (!entry.ladder.empty()) std::cerr << entry.ladder << '\n';
    const auto arithmetic = admit_mini_moe_w4a4(selected, run.backend);
    if (receipt) {
        mini_defer_vision_recipe(selected);
        mini_cli_decline_served_route(selected);
        *receipt = std::move(selected);
    }
    return arithmetic;
}

// Whether some prompt may select `wanted` on `device`: the tier's own resolution, or a prompt size inside one of the
// lever's ladder rows for that device. A load that may select a class with load-time operands (iu4: rotated images)
// builds them once at load instead of inside the first such prompt. `run`: as mini_prompt_moe.
inline bool mini_prompt_moe_may_select(const MiniWeightOptions& options, std::string_view device,
                                       moe_core::grouped_w4a4::Activations wanted, const MiniPromptExecution& run = {}) {
    if (mini_moe_w4a4_class(profile::resolve(kMiniProfile, options.tier)) == wanted) return true;
    if (wanted == moe_core::grouped_w4a4::Activations::iu4_rot && mini_table_iu4(run.backend))
        return true;
    // Probe at the row's effective lower edge (a narrowed band starts above min_context); a row with no usable edge
    // (ladder_min_context 0) selects nothing.
    for (const auto& row : kMiniProfile.ladder) {
        if (row.lever != kMiniMoeW4a4 || row.incumbent || row.device != device || row.phase != profile::Phase::prefill)
            continue;
        const auto edge = profile::ladder_min_context(row);
        if (edge == 0U || (run.context != 0U && edge >= run.context)) continue;
        if (mini_prompt_moe(options, device, edge, false, nullptr, run) == wanted ||
            mini_prompt_moe(options, device, edge, false, nullptr,
                            mini_request_prompt_execution(run, edge, edge + 1U)) == wanted)
            return true;
    }
    return false;
}

// The spelling of Regime::execution of one instance's decode (strix::profile::ladder_execution) over its weight extent
// (serial CLI: prompt + generated positions, one lane; server: configured context, slot cap). Unknown product, context,
// lanes or chunk: empty, and no timing row decides.
[[nodiscard]] inline profile::JointWorkload mini_decode_workload(const MiniPromptExecution& run,
                                                                 weight::WeightLoadExtent extent) {
    return {extent.context, extent.context, extent.lanes, run.chunk, 0U, extent.lanes, 0U, 0U};
}
inline std::string mini_decode_execution(const MiniPromptExecution& run, weight::WeightLoadExtent extent) {
    return profile::ladder_execution({run.backend, run.product, mini_decode_workload(run, extent)});
}

// The SP4 attention + head column (kMiniLowBitHead) in the instance's decode regime: the command line (at load: prompt +
// generated positions, one lane) and the server (configured context, slot cap) call this one rule before resolving the
// weight load. The column runs only where a decode row of kMiniLadder measured a gain (profile::apply_ladder); elsewhere
// the tier below (builtin "0"), the route line saying why. An explicit setting was applied at parsing
// (apply_mini_lowbit_head) and stands. Returns the regime's entry (mini_record_decode_entry stamps it into the receipt).
inline profile::Resolution mini_resolve_decode_weights(const MiniWeightOptions& options, std::string_view device,
                                                       weight::WeightLoadExtent extent, const MiniPromptExecution& run,
                                                       const profile::Engine& engine = kMiniProfile,
                                                       bool resident_cohort = false) {
    auto inputs = options.tier;
    const auto execution = mini_decode_execution(run, extent);
    const auto promoted = mini_promotion_execution(run, mini_decode_workload(run, extent));
    inputs.regime = {profile::Phase::decode, extent.context, extent.lanes, device, execution};
    inputs.regime.promotion_execution = promoted;
    inputs.regime.resident_cohort = resident_cohort;
    return resolve_mini_weight_profile(options, inputs, engine);
}

// Bind resident images to the same decode regime as the other resident weight choices.
inline MiniTensorWeights mini_tensor_weights(const MiniWeightOptions& options, bool hip, std::string_view device,
    weight::WeightLoadExtent extent, const MiniPromptExecution& run = {}) {
    const auto resolved = mini_resolve_decode_weights(options, device, extent, run);
    if (run.promotion != nullptr && run.promotion->known())
        mini_print_promotion_receipt(resolved, profile::Phase::decode);
    return mini_tensor_weights(resolved, hip, options.tier.env);
}

inline profile::Entry mini_decode_lowbit_head(MiniWeightOptions& options, std::string_view device,
                                              weight::WeightLoadExtent extent, const MiniPromptExecution& run,
                                              bool hip, const profile::Engine& engine = kMiniProfile,
                                              bool resident_cohort = false) {
    const auto decoded = mini_resolve_decode_weights(options, device, extent, run, engine, resident_cohort);
    if (hip || run.backend != "cuda") {
        const auto* entry = decoded.find(kMiniLowBitHead);
        if (!entry) return {};
        if (!mini_lowbit_head_explicit(*entry)) apply_mini_lowbit_head(options, decoded, hip);
        if (mini_lowbit_head_policy(decoded, hip) && options.qualify == nullptr) {
            auto effective = *entry;
            effective.requested = effective.value;
            effective.value = "0";
            effective.status = profile::Status::off;
            effective.reason = "compact roles superseded by resident tensor formats or another weight arm";
            effective.ladder.clear();
            return effective;
        }
        return *entry;
    }
    const auto* entry = decoded.find(kMiniCudaSp4);
    if (!entry) return {};

    auto selected = *entry;
    if (run.backend != "cuda" || (decoded.profile != profile::Name::fast && decoded.profile != profile::Name::turbo))
        return selected;
    if (mini_cuda_sp4_qualification(options) && options.require_decode_pack) {
        selected.value = "mma1";
        selected.status = profile::Status::unqualified;
        selected.reason = "explicit decode qualification";
        return selected;
    }
    if (selected.value != "mma1") return selected;
    if (!mini_lowbit_head_explicit(selected) && selected.status == profile::Status::set && !selected.ladder.empty() &&
        !options.qualify && !options.qualify_q8 && !options.disable_q8) {
        options.qualify = &weight::kAttentionHeadSP4TPolicy;
        options.qualify_decode_only = true;
        options.governed_sp4 = true;
    } else {
        selected.value = "0";
        selected.status = profile::Status::off;
        selected.reason = "requires a matching CUDA receipt or explicit decode qualification";
    }
    return selected;
}

// The SP4 gate arm bound by a serve preset (options.preset_gate; turbo-wide binds it on plain decode) keeps the measured band of its ladder
// row (kMiniSp4GateDecodeBand: device, decode context, lanes), which the profile never checks for an env-bound value.
// The command line (prompt + generated positions, one lane) and the server (configured context, configured slots,
// before the compact one-lane leg) call this one rule on the instance's extent after mini_decode_lowbit_head.
// Inside the band: the gate pack is required (a missing or refused pack stops the start with a named error,
// load_mini_weight_pack). Outside it, or when the arm did not apply: one strix-decline line with the band, the arm
// lowers to sp4t-attn (the TURBO column's SP4 attention + head image) and `cell` states what runs.
inline void mini_preset_gate_admission(MiniWeightOptions& options, profile::Entry& cell, std::string_view device,
                                       weight::WeightLoadExtent extent) {
    if (!options.preset_gate) return;
    const auto& band = kMiniSp4GateDecodeBand;
    std::string why;
    if (options.qualify != &weight::kAttentionGateHeadSP4TPolicy)
        why = "the gate arm was not applied (another weight arm or resident tensor roles took the matrices)";
    else if (device != band.device)
        why = "device " + std::string(device) + " is outside the band (" + std::string(band.device) + ")";
    else if (extent.lanes < band.min_lanes || extent.lanes > band.max_lanes)
        why = std::to_string(extent.lanes) + " lanes are outside the band (lanes " + std::to_string(band.min_lanes) +
              ".." + std::to_string(band.max_lanes) + ")";
    else if (extent.context < band.min_context || extent.context > band.max_context)
        why = "context " + std::to_string(extent.context) + " is outside the band (" +
              std::to_string(band.min_context) + ".." + std::to_string(band.max_context) + ")";
    if (why.empty()) {
        options.require_decode_pack = true;
        return;
    }
    options.preset_gate = false;
    const bool lowered = options.qualify == &weight::kAttentionGateHeadSP4TPolicy;
    if (lowered) options.qualify = &weight::kAttentionHeadSP4TPolicy;
    const std::string ran = lowered ? std::string("sp4t-attn") : (cell.value.empty() ? std::string("0") : cell.value);
    why = "STRIX_SERVE_PRESET=turbo-wide sp4t-attn-gate band " + std::string(band.device) + " context " +
          std::to_string(band.min_context) + ".." + std::to_string(band.max_context) + " lanes " +
          std::to_string(band.min_lanes) + ".." + std::to_string(band.max_lanes) + ": " + why + "; " + ran + " runs";
    (void)profile::record_decline({std::string(kMiniLowBitHead), std::string(band.value), ran,
                                   profile::DeclineOrigin::load,
                                   profile::decline_regime("decode", extent.context, extent.lanes, device), why},
                                  std::cerr);
    cell.requested = std::string(band.value);
    cell.value = ran;
    cell.reason = std::move(why);
}

// Both entry points price the request's prompt plus its generation budget, as one logical lane.
inline profile::Entry mini_request_lowbit_head(MiniWeightOptions& options, std::string_view device,
                                              const MiniPromptExecution& run, std::uint64_t prompt,
                                              std::uint32_t positions, bool hip,
                                              const profile::Engine& engine = kMiniProfile) {
    auto cell = mini_decode_lowbit_head(options, device, {positions, 1U},
                                        mini_request_prompt_execution(run, prompt, positions), hip, engine);
    mini_preset_gate_admission(options, cell, device, {positions, 1U});
    return cell;
}

// The CUDA decode attention split (kMiniDecodeSplit) in the instance's decode regime, the rule of the SP4 column above:
// the command line and the gate resolve it over their weight extent (prompt + generated positions, one lane); the column
// runs only where a decode row of kMiniLadder measured a gain on the device, elsewhere the tier below (builtin "0"), the
// route line saying why. An explicit setting stands. `print`: the route line on stderr.
inline bool mini_decode_split_in_regime(const MiniWeightOptions& options, std::string_view device,
                                        weight::WeightLoadExtent extent, const MiniPromptExecution& run,
                                        bool print = true, bool* explicit_out = nullptr) {
    auto inputs = options.tier;
    // Both keys outlive the resolution (Regime holds views).
    const auto execution = mini_decode_execution(run, extent);
    const auto promoted = mini_promotion_execution(run, mini_decode_workload(run, extent));
    inputs.regime = {profile::Phase::decode, extent.context, extent.lanes, device, execution};
    inputs.regime.promotion_execution = promoted;
    const auto decoded = resolve_mini_weight_profile(options, inputs);
    const auto* entry = decoded.find(kMiniDecodeSplit);
    if (explicit_out != nullptr)
        *explicit_out = entry != nullptr &&
                        (entry->status == profile::Status::explicit_env ||
                         entry->status == profile::Status::explicit_cli);
    if (print && entry != nullptr && !entry->ladder.empty())
        std::cerr << entry->ladder << '\n';
    if (!promoted.empty()) mini_print_promotion_receipt(decoded, profile::Phase::decode);
    return mini_decode_split(decoded);
}

// Plain-row decode split admission on a drafting load: an explicit STRIX_INKLING_DECODE_SPLIT=1 stands (including
// with DFlash2/DSpark and above 8,473 positions for long-context decode or qualification); the automatic unspeculated
// band row declines while a drafter is bound.
[[nodiscard]] constexpr bool mini_plain_decode_split_admitted(bool decode_split, bool explicit_split,
                                                              bool drafting) noexcept {
    return decode_split && (explicit_split || !drafting);
}

// The decode-regime decision of the SP4 head column as a recorded decline (strix/profile/decline.hpp), for the
// command line and the server alike. `requested` are the weight options before mini_decode_lowbit_head applied the
// decided cell; `decided` its entry. Empty when the column ran (or asked for nothing). Otherwise the reason names the
// ladder's route line and the residency over the instance's extent (profile::may_select): whether some request inside
// the extent could select the column. The image is decided once at load on the extent: per-request selection of a
// resident dual image is not bound on this route, so the reason says that every request runs the tier below.
inline std::optional<profile::Decline> mini_lowbit_head_decline(const MiniWeightOptions& requested,
                                                                const profile::Entry& decided, std::string_view device,
                                                                weight::WeightLoadExtent extent,
                                                                const MiniPromptExecution& run,
                                                                const profile::Engine& engine = kMiniProfile) {
    if (decided.lever == nullptr || !profile::entry_declined(decided)) return std::nullopt;
    const std::string wanted = decided.status == profile::Status::pending ? decided.target : decided.requested;
    const auto residency = profile::may_select(engine, kMiniLowBitHead, wanted, profile::Phase::decode,
        device, extent.context, extent.lanes, [&](std::uint64_t context, std::uint32_t lanes) {
            // Probes come from the extent (32-bit) or a row's band edge, never above the extent's context.
            return mini_resolve_decode_weights(requested, device, {static_cast<std::uint32_t>(context), lanes}, run, engine);
        });
    std::string reason = profile::entry_decline_reason(decided) + "; " + residency.reason;
    if (residency.resident)
        reason += "; the weight image is decided at load on the instance's extent (per-request selection of a resident "
                  "image is not bound on this route): every request runs " + decided.value;
    return profile::Decline{std::string(kMiniLowBitHead), wanted, decided.value, profile::DeclineOrigin::load,
                            profile::decline_regime("decode", extent.context, extent.lanes, device), std::move(reason)};
}

// The run's resolution (receipt, fingerprint) states the decode-regime cell that loaded, not the prompt regime's.
inline void mini_record_decode_entry(profile::Resolution& receipt, profile::Entry decoded,
                                     std::string_view pack_decline = {}, std::string_view fallback = {}) {
    if (decoded.lever == nullptr) return;
    if (!pack_decline.empty()) {
        decoded.requested = decoded.value;
        decoded.value = fallback.empty() ? decoded.lever->builtin : fallback;
        decoded.status = fallback.empty() ? profile::Status::off : profile::Status::set;
        decoded.ladder_lowered = !fallback.empty();
        decoded.reason = pack_decline;
        decoded.ladder.clear();
    }
    for (auto& recorded : receipt.entries) {
        if (recorded.lever != decoded.lever) continue;
        recorded = std::move(decoded);
        return;
    }
}

inline void mini_record_loaded_decode_entry(profile::Resolution& receipt, profile::Entry decoded,
                                            const MiniWeightOptions& options, const weight::WeightLoadPlan& plan) {
    if ((options.governed_sp4 || options.governed_head) && plan.head_storage != weight::kSP4TWeightStorage) {
        mini_record_decode_entry(receipt, std::move(decoded), plan.reason);
    } else if (options.governed_sp4 && decoded.value == "sp4t-attn-gate" &&
               plan.gate_storage != weight::kSP4TWeightStorage) {
        mini_record_decode_entry(receipt, std::move(decoded), plan.reason, "sp4t-attn");
    } else {
        mini_record_decode_entry(receipt, std::move(decoded));
    }
}

// Resolve the prompt's MoE arithmetic class and the explicit A4W4 projection selection together.
// `run`: as mini_prompt_moe. Returns the MoE class it bound.
template <class Decoder>
moe_core::grouped_w4a4::Activations mini_prompt_select(Decoder& decoder, const MiniWeightOptions& options,
                                                       std::string_view device, std::uint64_t tokens, bool print = true,
                                                       const MiniPromptExecution& run = {}) {
    profile::Resolution selected;
    const auto moe = mini_prompt_moe(options, device, tokens, print, &selected, run);
    decoder.set_moe_w4a4(moe);
    decoder.set_prompt_fp8_attention(mini_prompt_fp8_attention(selected));
    static_cast<void>(decoder.set_dense_a4w4(mini_dense_a4w4(selected)));
    return moe;
}

inline const char* mini_profile_name(profile::Name tier) {
    return tier == profile::Name::standard ? "exact" : profile::name(tier);
}

inline weight::WeightLoadPlan resolve_mini_resident_weight_load(profile::Name tier, const MiniWeightOptions& options,
                                                              const weight::WeightLoadScope& scope,
                                                              weight::WeightLoadExtent extent = {}) {
    auto inputs = options.tier;
    inputs.profile = tier;
    auto resolved = resolve_mini_weight_profile(options, std::move(inputs));
    const auto strixpack = weight::bind_strixpack_load(resolved);
    if (strixpack && strixpack->refused) {
        weight::WeightLoadPlan refused{strixpack->policy, weight::kBf16WeightStorage, profile::Status::pending,
                                       strixpack->reason()};
        refused.strixpack = strixpack;
        return refused;
    }
    constexpr std::array consumers{weight::kBf16WeightStorage, weight::kQ8WeightStorage,
                                   weight::kQ4G64WeightStorage, weight::kQ6G64WeightStorage,
                                   weight::kSP4TWeightStorage};
    constexpr std::array cuda_consumers{weight::kBf16WeightStorage, weight::kQ8WeightStorage,
                                        weight::kSP4TWeightStorage};
    const bool cuda_sp4 = mini_cuda_sp4_qualification(options) &&
        (options.governed_sp4 || options.require_decode_pack) &&
        (tier == profile::Name::fast || tier == profile::Name::turbo);
    const auto formats = scope.backend == weight::Backend::hip
        ? std::span<const weight::FormatId>(consumers)
        : std::span<const weight::FormatId>(cuda_consumers).first(cuda_sp4 ? 3U : 2U);
    const auto& policy = mini_weight_load_policy(options);
    const bool qualify = options.qualify_q8 || options.qualify != nullptr;
    // The resident image serves every request from one position and one lane up to extent.
    auto plan = weight::resolve_weight_load(weight::builtin_registry(), policy,
        {tier, scope, formats, !options.disable_q8, qualify, kMiniWeightLoadRegimes, extent, {1, 1}}, kMiniWeightLoadDecisions);
    if (qualify && (plan.storage != policy.target || plan.head_storage != policy.head_target() ||
                    plan.gate_storage != policy.gate_target()))
        throw std::invalid_argument("the qualified compact weights were not admitted on this backend");
    plan.strixpack = strixpack;
    return plan;
}

inline weight::CalibratedPackSource mini_lowbit_pack_source(const std::string& model, const MiniWeightOptions& options,
                                                            const char* supplied) {
    if (!options.qualify && !options.qualify_q8)
        return weight::CalibratedPackBinding{kMiniLowBitPackFile, &kMiniLowBitPackIdentity}.source(model, supplied);
    if (options.qualify_decode_only)
        if (const auto* binding = mini_governed_sp4_pack(options.qualify))
            return binding->source(model, supplied, options.governed_sp4);
    // The head arm (sp4t, head alone: the FAST column or STRIX_SERVE_PRESET=turbo-wide) reads the head copy of the same
    // governed SP4 pack beside the model; an explicit setting keeps STRIX_LOWBIT_PACK as its override.
    if (options.qualify_decode_only && options.qualify == &kMiniSp4HeadPolicy)
        return kMiniSp4AttnPack.source(model, supplied, options.governed_head);
    return weight::CalibratedPackBinding{}.source(model, supplied);
}

inline weight::WeightLoadPlan mini_plain_weight_fallback(profile::Name tier, const MiniWeightOptions& options,
                                                        const weight::WeightLoadScope& scope,
                                                        weight::WeightLoadExtent extent, std::string_view reason) {
    auto incumbent = options;
    incumbent.qualify = nullptr;
    incumbent.qualify_q8 = false;
    incumbent.qualify_decode_only = false;
    incumbent.governed_sp4 = false;
    incumbent.governed_head = false;
    incumbent.require_decode_pack = false;
    auto plan = resolve_mini_resident_weight_load(tier, incumbent, scope, extent);
    plan.reason = reason;
    return plan;
}

// Called after the resident image and first slot are allocated; free bytes already account for
// both BF16 and any compact copies. A calibrated load must retain the requested slot capacity.
inline void require_mini_weight_slot_capacity(std::uint32_t slots, std::uint32_t requested, bool calibrated) {
    if (calibrated && slots < requested)
        throw std::runtime_error("calibrated image cannot retain the requested slot capacity");
    if (!slots) throw std::runtime_error("Inkling KV budget holds no session slots");
}

inline std::uint32_t mini_weight_slot_capacity(std::uint64_t free, std::uint64_t total, std::uint64_t device_limit,
                                               std::uint64_t kv_limit, std::uint64_t slot_bytes,
                                               std::uint32_t requested, bool calibrated) {
    const auto slots = serve::resident_kv_slots(free, total, device_limit, kv_limit, slot_bytes, requested);
    require_mini_weight_slot_capacity(slots, requested, calibrated);
    return slots;
}

// Keep the admitted handle through staging and verification. For profile-selected weights, destroy any failed
// image before rebuilding the incumbent, and publish the fallback plan with the weights that actually loaded.
template <class Load>
auto load_mini_weight_pack(weight::WeightLoadPlan& plan, profile::Name tier, const MiniWeightOptions& options,
                           const weight::WeightLoadScope& incumbent_scope, weight::WeightLoadExtent extent,
                           const std::string& path, const weight::Digest256* measured, std::ostream& receipt, Load load,
                           const weight::CalibratedPackSource& lower = {}) {
    plan.require_loadable();
    const bool decode_only = measured || options.qualify_decode_only;
    if (path.empty() && !decode_only) return load(MiniLowBitRows{});
    const std::array sources{weight::CalibratedPackSource{path, measured}, lower};
    const auto load_pack = [&] { return weight::load_calibrated_pack(std::span(sources).first(lower.path.empty() ? 1U : 2U),
        incumbent_scope.checkpoint, options.require_decode_pack,
        [&](const auto& pack, std::size_t index) {
            if (index != 0U) {
                auto fallback = options;
                fallback.qualify = &weight::kAttentionHeadSP4TPolicy;
                plan = resolve_mini_resident_weight_load(tier, fallback, incumbent_scope, extent);
                plan.reason = "gate pack declined; FAST SP4 pack";
            }
            MiniLowBitRows rows{decode_only, pack};
            rows.inherited_pack = options.governed_sp4 || options.governed_head;
            return load(rows);
        },
        [&](const char* reason, bool retry_fast) {
            if (options.qualify == &kMiniSp4HeadPolicy)
                (void)profile::all_on::engaged("STRIX_INK_LOWBIT_HEAD", false,
                                               "no calibrated pack was admitted; incumbent weights", receipt);
            receipt << "strix-lowbit-pack/v2 declined (" << reason << "); retrying "
                    << (retry_fast ? "the FAST SP4 pack" : "incumbent weights") << '\n';
        }); };
    // The preset-bound gate arm inside its band never falls back: a missing or refused gate pack stops the start.
    auto loaded = [&] {
        if (!options.preset_gate) return load_pack();
        try {
            return load_pack();
        } catch (const std::runtime_error& error) {
            throw std::runtime_error("STRIX_SERVE_PRESET=turbo-wide requires the SP4 gate pack " +
                                     std::string(kMiniSp4GatePackFile) +
                                     " beside the checkpoint (or STRIX_LOWBIT_PACK): " + error.what());
        }
    }();
    if (loaded) return std::move(*loaded);
    plan = mini_plain_weight_fallback(tier, options, incumbent_scope, extent,
                                      "calibrated pack declined; incumbent weights");
    return load(MiniLowBitRows{});
}

} // namespace strix::inkling2
