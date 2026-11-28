#pragma once

#include "core/resident_row_plan.hpp"
#include "inkling2_mini_resident_route.hpp"
#include "moe_core/grouped_w4a4.hpp"
#include "strix/env_flags.hpp"
#include "strix/model_data/inkling2_mini.hpp"
#include "strix/profile/all_on_engaged.hpp"
#include "strix/profile/promotion_scope.hpp"
#include "strix/profiles/inkling2_mini.hpp"
#include "strix/serve/row_budget.hpp"
#include "strix/spec/probe_policy.hpp"
#include "strix/weight/lowbit_pack.hpp"
#include "strix/weight/resolve.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <limits>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::inkling2 {

struct MiniWeightOptions {
    profile::Inputs tier;
    bool qualify_q8{};  // the Q8_0 qualification arm (--qualify-q8, the alias of --qualify-weights <Q8 policy>)
    bool disable_q8{};  // off switch of every compact weight storage
    // The shared policy of an explicit qualification arm (--qualify-weights KEY); nullptr: none.
    const weight::WeightLoadPolicy* qualify{};
    bool qualify_decode_only{};
    bool require_decode_pack{};  // explicit --qualify-decode-weights, never a profile default
    bool lowbit_turbo{};  // resolved from the shared profile lever
};

// The bindings a qualification key may name: the model's Q8_0 binding (legacy id included), the shared low-bit mixes and
// the shared head-only low-bit rows (attention BF16), plus attention-only Q8_0 and the Strix pack SP4 attention + head
// row (from a calibrated pack, STRIX_LOWBIT_PACK).
inline constexpr std::array<weight::WeightLoadPolicy, 10> kMiniQualifiablePolicies{
    kMiniWeightLoadPolicy, weight::kAttentionQ8Policy, weight::kAttentionHeadQ6Policy, weight::kAttentionQ4HeadQ6Policy,
    weight::kAttentionHeadQ4Policy, weight::kHeadQ6Policy, weight::kHeadQ4Policy, kMiniSp4HeadPolicy,
    weight::kAttentionHeadSP4TPolicy, weight::kAttentionGateHeadSP4TPolicy};

inline const weight::WeightLoadPolicy& mini_weight_load_policy(const MiniWeightOptions& options) {
    if (options.qualify == nullptr || weight::same_id(options.qualify->id, kMiniWeightLoadPolicy.id))
        return kMiniWeightLoadPolicy;
    return *options.qualify;
}

// The PR's calibrated and qualification routes used the shared FP16 tile arithmetic.
inline constexpr auto kMiniLowBitArithmetic = core::LowBitArithmetic::f16_group_scale;
inline constexpr auto& kMiniLowBitConsumers = core::kResidentLowBitTileArithmeticHip;

inline bool mini_lowbit_storage(weight::FormatId f) {
    return f == weight::kQ4G64WeightStorage || f == weight::kQ6G64WeightStorage || f == weight::kSP4TWeightStorage;
}

// Consumer identity of a low-bit load: the SP4 head runs its own arithmetic (core::kResidentSp4ArithmeticHip).
inline std::span<const weight::ArithmeticId> mini_lowbit_consumers(weight::FormatId head) {
    if (head == weight::kSP4TWeightStorage) return core::kResidentSp4ArithmeticHip;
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

// The decode-only qualification arm keeps the incumbent BF16 tensors beside the compact
// tensors. Ordinary weight qualification replaces the selected tensors.
struct MiniLowBitRows {
    bool decode_only = false;
    std::shared_ptr<const weight::LowbitPack> admitted{};
    core::LowBitArithmetic arithmetic = kMiniLowBitArithmetic;
    std::optional<MiniLowBitTiming> timing{};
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

inline bool mini_lowbit_turbo(const profile::Resolution& tier) {
    const auto* entry = tier.find(kMiniLowBitTurbo);
    if (entry == nullptr || entry->value == "0") return false;
    if (entry->value != "1") throw std::invalid_argument("STRIX_INK_LOWBIT_TURBO must be 0 or 1");
    return tier.profile == profile::Name::turbo;
}

// STRIX_INK_LOWBIT_HEAD, in FAST or TURBO: "sp4t" selects the SP4 head arm (kMiniSp4HeadPolicy); "sp4t-attn" the SP4
// attention projections + head arm (weights.attention_head.sp4t@1, the arm of --qualify-decode-weights); "sp4t-attn-gate"
// the same arm plus the attention output gate (weights.attention_gate_head.sp4t@1, explicit: STRIX_LOWBIT_PACK); "0" (builtin)
// leaves the weights as they are. nullptr: no arm. The FAST column (TURBO inherits it) selects "sp4t-attn" on the backend
// its receipts were taken on (HIP gfx1151): a column value on another backend selects nothing; an explicit setting keeps
// its own admission (the server refuses a non-HIP backend with its reason).
inline bool mini_lowbit_head_explicit(const profile::Entry& entry) {
    return entry.status == profile::Status::explicit_env || entry.status == profile::Status::explicit_cli;
}
inline const weight::WeightLoadPolicy* mini_lowbit_head_policy(const profile::Resolution& tier, bool hip = true) {
    const auto* entry = tier.find(kMiniLowBitHead);
    if (entry == nullptr || entry->value == "0") return nullptr;
    const weight::WeightLoadPolicy* policy = entry->value == "sp4t"             ? &kMiniSp4HeadPolicy
                                             : entry->value == "sp4t-attn"      ? &weight::kAttentionHeadSP4TPolicy
                                             : entry->value == "sp4t-attn-gate" ? &weight::kAttentionGateHeadSP4TPolicy
                                                                                : nullptr;
    if (policy == nullptr)
        throw std::invalid_argument("STRIX_INK_LOWBIT_HEAD must be 0, sp4t, sp4t-attn or sp4t-attn-gate");
    if (!hip && !mini_lowbit_head_explicit(*entry)) return nullptr;
    return tier.profile == profile::Name::fast || tier.profile == profile::Name::turbo ? policy : nullptr;
}
inline bool mini_lowbit_head(const profile::Resolution& tier, bool hip = true) {
    return mini_lowbit_head_policy(tier, hip) != nullptr;
}

// The lever's arm is a decode-only arm (the BF16 image prefills, the SP4 copies decode). From the profile column it reads
// the governed pack beside the model (kMiniSp4AttnPackFile, pinned identity) and steps aside for any other requested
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
    const bool other_arm = options.qualify != nullptr || options.qualify_q8 || options.lowbit_turbo || options.disable_q8;
    if (other_arm && !mini_lowbit_head_explicit(*tier.find(kMiniLowBitHead))) return;
    if (other_arm) throw std::invalid_argument("STRIX_INK_LOWBIT_HEAD combines with no other weight arm");
    options.qualify = policy;
    options.qualify_decode_only = true;
}

inline bool mini_may_load_lowbit_row(profile::Name tier, const MiniWeightOptions& options,
                                    weight::Backend backend, weight::WeightLoadExtent extent) {
    return tier == profile::Name::turbo && options.lowbit_turbo && !options.disable_q8 &&
           !options.qualify && !options.qualify_q8 &&
           std::ranges::any_of(kMiniLowBitDecisions, [backend, extent](const auto& row) {
               return backend == row.scope.backend && weight::weight_load_gain_selects(row, extent) &&
                      profile::ladder_gain(row.evidence.speedup, row.evidence.noise);
           });
}

// Why a requested TURBO low-bit row does not load (empty: it may load, or it was not requested): the receipt line the
// command line and the server print before loading the incumbent weights. The bands are the decision row's evidence.
inline std::string mini_lowbit_row_decline(profile::Name tier, const MiniWeightOptions& options,
                                           weight::Backend backend, weight::WeightLoadExtent extent) {
    if (tier != profile::Name::turbo || !options.lowbit_turbo || mini_may_load_lowbit_row(tier, options, backend, extent))
        return {};
    if (options.disable_q8) return "--no-weight-q8 keeps every role BF16";
    if (options.qualify != nullptr || options.qualify_q8) return "an explicit qualification arm names its own weights";
    if (backend != weight::Backend::hip) return "measured on HIP gfx1151 only";
    if (std::ranges::none_of(kMiniLowBitDecisions, [](const auto& row) {
            return profile::ladder_gain(row.evidence.speedup, row.evidence.noise);
        }))
        return "the row's current receipt is not faster than FAST (screened BF16 head); no admission until a new receipt";
    const auto& measured = kMiniLowBitMeasuredExtent;
    if (extent.context == 0U || extent.context > measured.context)
        return "context " + std::to_string(extent.context) + " outside the measured 1.." +
               std::to_string(measured.context);
    if (extent.lanes == 0U)
        return "lanes not known (slot count left to the memory budget; --slots 1.." + std::to_string(measured.lanes) +
               " admits it)";
    if (extent.lanes > measured.lanes)
        return "lanes " + std::to_string(extent.lanes) + " above the measured " + std::to_string(measured.lanes);
    return "outside the row's measured regime";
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
        options.qualify_q8 = true;
        options.qualify = &weight::kAttentionHeadQ8Policy;
    } else if (native && (argument == "--qualify-weights" || argument == "--qualify-decode-weights")) {
        options.qualify_decode_only = argument == "--qualify-decode-weights";
        options.require_decode_pack = options.qualify_decode_only;
        const std::string_view key(value());
        options.qualify = weight::find_weight_load_policy(key, kMiniQualifiablePolicies);
        const bool strixpack = options.qualify && weight::is_strixpack_storage(options.qualify->target);
        bool bound = strixpack;
        for (const auto& binding : kMiniQualifiablePolicies)
            bound = bound || (options.qualify != nullptr && weight::same_id(binding.id, options.qualify->id));
        if (!bound) throw std::invalid_argument("--qualify-weights: unknown or unbound weight policy " + std::string(key));
        options.qualify_q8 = weight::same_id(options.qualify->id, kMiniWeightLoadPolicy.id);
        if (options.qualify_decode_only && !strixpack && !mini_lowbit_storage(options.qualify->head_target()))
            throw std::invalid_argument("--qualify-decode-weights requires a low-bit head");
    } else if (native && argument == "--no-weight-q8") {
        options.disable_q8 = true;
    } else {
        return false;
    }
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
inline bool mini_experts_nvfp4(const profile::Resolution& tier) {
    const auto* entry = tier.find(kMiniExpertsNvfp4);
    if (entry == nullptr || entry->value == "0") return false;
    if (entry->value == "1") return true;
    throw std::invalid_argument("STRIX_MOE_EXPERTS_NVFP4 must be 0 or 1");
}

inline void require_mini_expert_consumer(const profile::Resolution& tier, bool supports_narrow_experts) {
    if (!mini_experts_nvfp4(tier)) return;
    if (tier.profile == profile::Name::standard)
        throw std::invalid_argument("STRIX_MOE_EXPERTS_NVFP4=1 is forbidden under --profile exact");
    if (!supports_narrow_experts)
        throw std::invalid_argument("STRIX_MOE_EXPERTS_NVFP4=1 requires native resident model execution");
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

// The verify rows level a speculating run selects: its verify windows take the rows body (level >= 1, an exact lever);
// a run that does not speculate keeps the row's own level.
inline unsigned mini_speculation_verify_rows(unsigned verify_rows, bool speculating) noexcept {
    return speculating ? std::max(verify_rows, 1U) : verify_rows;
}

// The effective speculation of one run, the one rule of the command line and the server. `requested`: the run asks
// for speculation (an explicit --speculation / --dspark, else the row kMiniSpeculation); `explicit_request`: it came
// from the run's own flags. The calibrated low-bit TURBO row (the q4 row) and speculation never share a run: its receipt
// measured plain decode only (an explicit decode-only qualification arm verifies on its own low-bit copies and may
// speculate, apps/inkling2_mini_gpu_main.hpp). The explicit request wins: an
// explicit speculation declines the low-bit row (incumbent weights, as before); a row default yields to the requested
// low-bit row (plain decode on that target). A backend without verify windows declines with its own reason.
struct MiniSpeculationPolicy {
    bool requested = false;
    bool explicit_request = false;
    bool admitted = false;      // this run speculates
    bool lowbit = false;        // the low-bit row stays requested
    std::string_view reason{};  // why a requested speculation or low-bit row was declined (empty: nothing declined)
};

inline constexpr std::string_view kMiniSpeculationLowbitDecline = "calibrated low-bit target requested";
inline constexpr std::string_view kMiniLowbitSpeculationDecline = "speculative verification needs incumbent weights";

inline constexpr MiniSpeculationPolicy mini_speculation_policy(bool requested, bool explicit_request,
                                                               bool lowbit_requested,
                                                               std::string_view backend_decline = {}) noexcept {
    MiniSpeculationPolicy policy{requested, explicit_request, requested, lowbit_requested, {}};
    if (!requested) return policy;
    if (!backend_decline.empty()) {
        policy.admitted = false;
        policy.reason = backend_decline;
    } else if (lowbit_requested && explicit_request) {
        policy.lowbit = false;
        policy.reason = kMiniLowbitSpeculationDecline;
    } else if (lowbit_requested) {
        policy.admitted = false;
        policy.reason = kMiniSpeculationLowbitDecline;
    }
    return policy;
}

// The block drafter's arm of a tier under the shared per-regime selector (spec::ArmSelector), from the model data
// (models/inkling2-mini.toml [speculation.block_by_default] / [speculation.block_wins_ties]): by_default = the block
// drafter beside the checkpoint binds beside the MTP sidecar without being named; wins_ties = its inconclusive probe
// episodes hand it the decode. A tier without a row binds it only when named and never takes ties.
struct MiniBlockArm {
    bool by_default = false;
    bool wins_ties = false;
};

inline constexpr MiniBlockArm mini_block_arm(profile::Name tier) noexcept {
    namespace spec_data = strix::model_data::inkling2_mini::speculation;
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

// Draft rows per lane by live lanes of the served cohort (models/inkling2-mini.toml [speculation]).
inline std::vector<std::uint32_t> mini_served_draft_by_live() {
    std::vector<std::uint32_t> rows;
    for (const auto value : model_data::inkling2_mini::speculation::max_draft_by_live)
        rows.push_back(static_cast<std::uint32_t>(value));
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

// Verify window programs (CUDA, MiniResidentDecoder::set_window_programs): default on for the levers the device identity
// fixture proves (q52r: the EXACT levers, projected bias, screened or full head; timing q62), off switch
// STRIX_INKLING_WINDOW_PROGRAMS=0. The one rule of the command line (apps/inkling2_mini_gpu_main.hpp) and the server.
inline bool mini_window_programs_requested() {
    const char* value = strix::envcfg::text("STRIX_INKLING_WINDOW_PROGRAMS");
    return !(value && std::string_view(value) == "0");
}
inline bool mini_window_programs_proven(bool combine_image, bool prepared_round_fold, bool narrow_experts,
                                        bool controller_one_plane, moe_core::grouped_w4a4::Activations moe_w4a4,
                                        bool attn_projected_bias, weight::RoleStorage storage) {
    return !combine_image && !prepared_round_fold && !narrow_experts && !controller_one_plane &&
           moe_w4a4 == moe_core::grouped_w4a4::Activations::bf16 && attn_projected_bias &&
           storage.attention == weight::kBf16WeightStorage && storage.head == weight::kBf16WeightStorage;
}

// What the decoder's backend admitted of the resolved levers: the effective state every entry point reports.
struct MiniDecoderLevers {
    bool down_image = false;           // the BF16 down image route is active
    bool prepared_round_fold = false;  // the prepared-attention round fold runs
    MiniHead head{};                   // the greedy head the decoder runs (screened-head lever) and why
    unsigned verify_rows = 0U;         // verify rows level admitted (mini_verify_rows: 0 off, 1 rows, 2 rows + lanes pick)
};

// The one place a resident decoder takes its resolved profile levers; the serial CLI, the gate and the server all call
// it, so a lever cannot reach one entry point and not the others. Returns what the backend admitted (a lever the target
// does not run is declined, not silently reported as on).
template <class Decoder>
MiniDecoderLevers configure_mini_decoder(Decoder& decoder, moe_core::grouped_w4a4::Activations moe_w4a4,
                                         bool combine_image, bool prepared_round_fold, bool attn_projected_bias,
                                         bool screened_head, unsigned verify_rows) {
    decoder.set_moe_w4a4(moe_w4a4);
    decoder.set_attention_projected_bias(attn_projected_bias);
    MiniDecoderLevers levers;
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
                                  mini_screened_head(tier), mini_verify_rows(tier));
}

// The expert operand class a run on `backend` ("hip", "cuda") executes. The NVFP4 W4A4 classes run on the CUDA backend only
// and the rotated integer class (iu4_rot) on the HIP backend only: a selected class that the backend cannot run is
// refused, never replaced by the BF16 tile under the class's name. Every entry point (generation CLI, gate, step program,
// server) admits through here before it reports or binds the class.
inline moe_core::grouped_w4a4::Activations admit_mini_moe_w4a4(moe_core::grouped_w4a4::Activations activations,
                                                                std::string_view backend) {
    using A = moe_core::grouped_w4a4::Activations;
    if (activations == A::bf16) return activations;
    const bool rotated = activations == A::iu4_rot;
    if (rotated ? backend != "hip" : backend != "cuda")
        throw std::invalid_argument(std::string("STRIX_INK_MOE_W4A4 selects ") +
                                    moe_core::grouped_w4a4::identity(activations) + ": the " + std::string(backend) +
                                    (rotated ? " backend has no rotated integer expert tile (HIP only)"
                                             : " backend has no grouped W4A4 tile (CUDA only)") +
                                    "; select 0 to run the BF16 tile");
    return activations;
}

inline moe_core::grouped_w4a4::Activations admit_mini_moe_w4a4(const profile::Resolution& tier, std::string_view backend) {
    return admit_mini_moe_w4a4(mini_moe_w4a4_class(tier), backend);
}

// Backend of this translation unit's device build, for the entry points compiled once per backend.
#if defined(__HIPCC__)
inline constexpr std::string_view kMiniBuildBackend = "hip";
#else
inline constexpr std::string_view kMiniBuildBackend = "cuda";
#endif
// The charged re-probe episodes this backend's build runs: the model TOML's [speculation.probe_loss] row for it
// (spec::resolve_probe_loss), the fixed interval where the TOML has none. mini_probe_loss: the same row for a backend
// chosen at run time (the server, compiled once for both backends).
[[nodiscard]] constexpr double mini_probe_loss(bool hip) noexcept {
    return hip ? strix::spec::kFixedReprobeInterval : model_data::inkling2_mini::speculation::probe_loss::cuda;
}
inline constexpr double kMiniProbeLoss = mini_probe_loss(kMiniBuildBackend == "hip");

// The two drafters' order under the shared selector on a backend (models/inkling2-mini.toml [speculation.block_lead]):
// a backend with a row puts the block arm first (the incumbent and the fallback) and probes the MTP sidecar only while
// the block arm emits at most that many tokens per pass (spec::ArmSelector probe_max_tokens); without a row the sidecar
// is arm 0 and the block arm probes without a ceiling (HIP).
struct MiniArmOrder {
    bool block_first = false;
    double sidecar_probe_max_tokens = std::numeric_limits<double>::infinity();
};
[[nodiscard]] constexpr MiniArmOrder mini_arm_order(bool hip) noexcept {
    if (hip) return {};
    return {true, model_data::inkling2_mini::speculation::block_lead::cuda};
}
// The block drafter beside the checkpoint binds by default in the tiers of [speculation.block_by_default]: on HIP, and
// on a backend whose [speculation.block_lead] row orders the arms (CUDA); elsewhere only when named.
[[nodiscard]] constexpr bool mini_block_by_default(profile::Name tier, bool hip) noexcept {
    return mini_block_arm(tier).by_default && (hip || mini_arm_order(hip).block_first);
}

// STRIX_MOE_TAIL, the R1 MoE tail of the packed one-row route: one read for both backends, its default per backend as
// data. HIP: on (EXACT receipt, docs/optimizations.md#inkling2-hip-bank-tail; "0" turns it off). CUDA: off, an opt-in of
// the step program without a receipt (a leading '1' turns it on, as before).
inline constexpr bool kMiniMoeTailDefault = kMiniBuildBackend == "hip";
inline bool mini_moe_tail_switch() {
    return strix::envcfg::flag("STRIX_MOE_TAIL", kMiniMoeTailDefault,
                               kMiniMoeTailDefault ? strix::EnvFlagMatch::exact : strix::EnvFlagMatch::first_character);
}

inline profile::Resolution resolve_mini_weight_profile(const MiniWeightOptions& options, profile::Inputs inputs) {
    if (options.qualify && weight::is_strixpack_storage(options.qualify->target)) {
        const auto entry = std::ranges::find_if(kMiniProfile.table, [&](const profile::Lever& lever) {
            return weight::id_has_key(options.qualify->id, lever.name);
        });
        if (entry != kMiniProfile.table.end()) inputs.cli.emplace_back(entry->name, entry->target);
    }
    return profile::resolve(kMiniProfile, inputs);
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
    static_cast<void>(mini_moe_w4a4(tier));  // refuse a malformed or unrunnable explicit switch early
    static_cast<void>(mini_prepared_round_fold(tier));
    static_cast<void>(mini_combine_image(tier));
    static_cast<void>(mini_attn_projected_bias(tier));
    static_cast<void>(mini_screened_head(tier));
    static_cast<void>(mini_verify_rows(tier));
    mini_defer_vision_recipe(tier);  // image input only: re-admitted and checked by the image opener
    require_mini_expert_consumer(tier, native_execution);
    static_cast<void>(mini_controller_one_plane(tier));
    static_cast<void>(mini_lowbit_turbo(tier));
    if (core::resident_lowbit_arithmetic(tier) != kMiniLowBitArithmetic && !native_execution)
        throw std::invalid_argument("the low-bit arithmetic candidate requires native HIP execution");
    static_cast<void>(mini_lowbit_head(tier));
    spec::require_block_draft_execution(spec::block_draft_selection(tier));
    return tier;
}

// The command line's resolution never runs the served route lever (its own route is the command line's): an explicit
// request stays visible as `requested` with the reason, and its effective value is the builtin, so the native summary,
// qualification and fingerprint carry no server-only setting (mini_served_route_cli_line prints the request).
inline void mini_cli_decline_served_route(profile::Resolution& tier) {
    for (auto& entry : tier.entries) {
        if (entry.lever == nullptr || entry.lever->name != kMiniServedCliRoute) continue;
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
    if (!promoted.empty()) mini_print_promotion_receipt(selected, profile::Phase::prefill);
    if (print)
        for (const auto& entry : selected.entries)
            if (!entry.ladder.empty()) std::cerr << entry.ladder << '\n';
    const auto arithmetic = admit_mini_moe_w4a4(mini_moe_w4a4_class(selected), run.backend);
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
    // Probe at the row's effective lower edge (a narrowed band starts above min_context); a row with no usable edge
    // (ladder_min_context 0) selects nothing.
    for (const auto& row : kMiniProfile.ladder) {
        if (row.lever != kMiniMoeW4a4 || row.incumbent || row.device != device || row.phase != profile::Phase::prefill)
            continue;
        const auto edge = profile::ladder_min_context(row);
        if (edge != 0U && mini_prompt_moe(options, device, edge, false, nullptr, run) == wanted) return true;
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
inline profile::Entry mini_decode_lowbit_head(MiniWeightOptions& options, std::string_view device,
                                              weight::WeightLoadExtent extent, const MiniPromptExecution& run,
                                              bool hip) {
    auto inputs = options.tier;
    const auto execution = mini_decode_execution(run, extent);
    inputs.regime = {profile::Phase::decode, extent.context, extent.lanes, device, execution};
    const auto decoded = resolve_mini_weight_profile(options, inputs);
    const auto* entry = decoded.find(kMiniLowBitHead);
    if (entry == nullptr) return {};
    if (!mini_lowbit_head_explicit(*entry)) apply_mini_lowbit_head(options, decoded, hip);
    return *entry;
}

// The CUDA decode attention split (kMiniDecodeSplit) in the instance's decode regime, the rule of the SP4 column above:
// the command line and the gate resolve it over their weight extent (prompt + generated positions, one lane); the column
// runs only where a decode row of kMiniLadder measured a gain on the device, elsewhere the tier below (builtin "0"), the
// route line saying why. An explicit setting stands. `print`: the route line on stderr.
inline bool mini_decode_split_in_regime(const MiniWeightOptions& options, std::string_view device,
                                        weight::WeightLoadExtent extent, const MiniPromptExecution& run,
                                        bool print = true) {
    auto inputs = options.tier;
    // Both keys outlive the resolution (Regime holds views).
    const auto execution = mini_decode_execution(run, extent);
    const auto promoted = mini_promotion_execution(run, mini_decode_workload(run, extent));
    inputs.regime = {profile::Phase::decode, extent.context, extent.lanes, device, execution};
    inputs.regime.promotion_execution = promoted;
    const auto decoded = resolve_mini_weight_profile(options, inputs);
    if (const auto* entry = decoded.find(kMiniDecodeSplit); print && entry != nullptr && !entry->ladder.empty())
        std::cerr << entry->ladder << '\n';
    if (!promoted.empty()) mini_print_promotion_receipt(decoded, profile::Phase::decode);
    return mini_decode_split(decoded);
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
                                                                const MiniPromptExecution& run) {
    if (decided.lever == nullptr || !profile::entry_declined(decided)) return std::nullopt;
    const std::string wanted = decided.status == profile::Status::pending ? decided.target : decided.requested;
    const auto residency = profile::may_select(kMiniProfile, kMiniLowBitHead, wanted, profile::Phase::decode,
        device, extent.context, extent.lanes, [&](std::uint64_t context, std::uint32_t lanes) {
            auto inputs = requested.tier;
            // Probes come from the extent (32-bit) or a row's band edge, never above the extent's context.
            const auto probe_context = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(context, std::numeric_limits<std::uint32_t>::max()));
            const std::string execution = mini_decode_execution(run, weight::WeightLoadExtent{probe_context, lanes});
            inputs.regime = {profile::Phase::decode, context, lanes, device, execution};
            return resolve_mini_weight_profile(requested, std::move(inputs));
        });
    std::string reason = profile::entry_decline_reason(decided) + "; " + residency.reason;
    if (residency.resident)
        reason += "; the weight image is decided at load on the instance's extent (per-request selection of a resident "
                  "image is not bound on this route): every request runs " + decided.value;
    return profile::Decline{std::string(kMiniLowBitHead), wanted, decided.value, profile::DeclineOrigin::load,
                            profile::decline_regime("decode", extent.context, extent.lanes, device), std::move(reason)};
}

// The run's resolution (receipt, fingerprint) states the decode-regime cell that loaded, not the prompt regime's.
inline void mini_record_decode_entry(profile::Resolution& receipt, const profile::Entry& decoded) {
    if (decoded.lever == nullptr) return;
    for (auto& recorded : receipt.entries)
        if (recorded.lever == decoded.lever) recorded = decoded;
}

inline const char* mini_profile_name(profile::Name tier) {
    return tier == profile::Name::standard ? "exact" : profile::name(tier);
}

// Open once against the checkpoint identity. The same source is used for tensor validation
// and staging, which retains the shared stale-source checks.
inline std::string admit_mini_lowbit_pack(const std::string& file, const weight::Digest256& checkpoint,
                                          std::shared_ptr<const weight::LowbitPack>& admitted,
                                          const weight::Digest256* measured = nullptr) {
    admitted.reset();
    auto pack = std::make_shared<weight::LowbitPack>();
    if (const auto opened = weight::LowbitPack::open(file, checkpoint, *pack); !opened) return opened.detail;
    if (measured && !(pack->identity() == *measured)) return "pack content does not match the receipt";
    admitted = std::move(pack);
    return {};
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
    const std::span<const weight::FormatId> formats(consumers.data(), scope.backend == weight::Backend::hip ? 5U : 2U);
    const auto& policy = mini_weight_load_policy(options);
    const bool qualify = options.qualify_q8 || options.qualify != nullptr;
    if (mini_may_load_lowbit_row(tier, options, scope.backend, extent)) {
        auto candidate = mini_lowbit_receipt_plan(tier, scope, extent);
        if (mini_lowbit_storage(candidate.head_storage)) {
            candidate.strixpack = strixpack;
            return candidate;
        }
    }
    // The resident image serves every request from one position and one lane up to extent.
    auto plan = weight::resolve_weight_load(weight::builtin_registry(), policy,
        {tier, scope, formats, !options.disable_q8, qualify, kMiniWeightLoadRegimes, extent, {1, 1}}, kMiniWeightLoadDecisions);
    if (qualify && (plan.storage != policy.target || plan.head_storage != policy.head_target() ||
                    plan.gate_storage != policy.gate_target()))
        throw std::invalid_argument("the qualified compact weights were not admitted on this backend");
    plan.strixpack = strixpack;
    return plan;
}

inline MiniLowBitRows open_mini_weight_pack(const std::string& file, const weight::Digest256& checkpoint,
                                           bool decode_only, const weight::Digest256* measured = nullptr) {
    MiniLowBitRows rows{decode_only, {}};
    if (auto detail = admit_mini_lowbit_pack(file, checkpoint, rows.admitted, measured); !detail.empty())
        throw std::runtime_error("calibrated low-bit pack refused: " + detail);
    return rows;
}

inline weight::WeightLoadPlan mini_plain_weight_fallback(profile::Name tier, const MiniWeightOptions& options,
                                                        const weight::WeightLoadScope& scope,
                                                        weight::WeightLoadExtent extent, std::string_view reason) {
    auto incumbent = options;
    incumbent.qualify = nullptr;
    incumbent.qualify_q8 = false;
    incumbent.qualify_decode_only = false;
    incumbent.require_decode_pack = false;
    incumbent.lowbit_turbo = false;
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
                           const std::string& path, const weight::Digest256* measured, std::ostream& receipt, Load load) {
    plan.require_loadable();
    const bool decode_only = measured || options.qualify_decode_only;
    if (path.empty() && !decode_only) return load(MiniLowBitRows{});
    try {
        if (path.empty()) throw std::runtime_error("--qualify-decode-weights requires STRIX_LOWBIT_PACK");
        const auto rows = open_mini_weight_pack(path, incumbent_scope.checkpoint, decode_only, measured);
        auto loaded = load(rows);
        if (const auto checked = rows.admitted->verify_identity(); !checked) throw std::runtime_error(checked.detail);
        return loaded;
    } catch (const std::runtime_error& error) {
        if (options.require_decode_pack) throw;
        if (options.qualify == &kMiniSp4HeadPolicy)
            (void)profile::all_on::engaged("STRIX_INK_LOWBIT_HEAD", false,
                                           "no calibrated pack was admitted; incumbent weights", receipt);
        receipt << "strix-lowbit-pack/v2 declined (" << error.what() << "); retrying incumbent weights\n";
        plan = mini_plain_weight_fallback(tier, options, incumbent_scope, extent,
                                          "calibrated pack declined; incumbent weights");
        return load(MiniLowBitRows{});
    }
}

} // namespace strix::inkling2
