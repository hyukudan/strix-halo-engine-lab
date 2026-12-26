#pragma once
#include "minimax/dspark/minimax_auto.hpp"
#include "strix/env_flags.hpp"
#include "strix/minimax/model_assets.hpp"
#include "strix/serve/json.hpp"
#include "strix/serve/pair_lane_spec.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::minimax::serve {
inline constexpr char kLaneSpecEnv[] = "STRIX_MM_SERVE_LANE_SPEC";

inline std::string serve_draft_dir(const std::string& model, std::string directory, bool exl3, dspark::Mode mode) {
    if (!directory.empty()) return directory;
    if (exl3) return model + "/dspark";
    if (mode == dspark::Mode::off) return {};
    return assets::discover_draft_dir(model).string();
}

// Baseline mode of the served routes (STRIX_MM_BASELINE / STRIX_BASELINE): the serving defaults below keep their
// incumbent values.
template <class Env>
[[nodiscard]] bool serve_baseline(Env env) {
    return envcfg::parse_flag(env("STRIX_MM_BASELINE"), false, EnvFlagMatch::exact) ||
           envcfg::parse_flag(env("STRIX_BASELINE"), false, EnvFlagMatch::exact);
}

[[nodiscard]] inline bool serve_grouped_draft(const char* setting, bool baseline) {
    return envcfg::parse_flag(setting, !baseline, EnvFlagMatch::exact);
}

// Enable streaming tap sinks for multi-chunk prompts across all served slot counts
// (including --slots 1) unless baseline mode or STRIX_MM_SERVE_DSPARK_LONG=0 opts out.
[[nodiscard]] inline bool serve_long_prompt_contexts(const char* setting, bool baseline, std::uint32_t slots) {
    return envcfg::parse_flag(setting, !baseline && slots >= 1U, EnvFlagMatch::exact);
}

// Per-position DSpark survival confidence readback (rollback via STRIX_MM_SERVE_DSPARK_CONFIDENCE=0 or baseline).
[[nodiscard]] inline bool serve_dspark_confidence(const char* setting, bool baseline) {
    return envcfg::parse_flag(setting, !baseline, EnvFlagMatch::exact);
}

[[nodiscard]] inline bool dspark_confidence_enabled() {
    return serve_dspark_confidence(envcfg::text("STRIX_MM_SERVE_DSPARK_CONFIDENCE"),
                                   serve_baseline(envcfg::text));
}

[[nodiscard]] inline bool serve_append_sync(const char* setting, bool baseline) {
    return envcfg::parse_flag(setting, baseline, EnvFlagMatch::exact);
}

struct PairDraftPolicy {
    strix::serve::PairLaneSpecSelection lanes;
    std::uint32_t inflight = 0;
    std::uint32_t cap = 0;
    const char* cap_refusal = nullptr;
};

// Both the dry-run resolver and the pair startup bind the same switches. The cap
// reaches the existing pair handshake as part of the effective context count.
template <class Env>
[[nodiscard]] PairDraftPolicy pair_draft_policy(Env env, std::uint32_t slots, dspark::Mode mode,
                                               dspark::Prior prior, bool assets_present) {
    namespace sv = strix::serve;
    const char* inflight = env("STRIX_MM_SERVE_DSPARK_INFLIGHT");
    const bool cohort = envcfg::parse_flag(env("STRIX_MM_SERVE_COHORT"), true, EnvFlagMatch::exact);
    const bool drafter_enabled = mode == dspark::Mode::on ||
        (mode == dspark::Mode::automatic && prior != dspark::Prior::unqualified_v1);
    const char* refusal = sv::pair_drafter_refusal(slots, cohort, drafter_enabled, assets_present,
                                                 !inflight || std::string_view(inflight) != "0");
    // The shared lane-speculation regime is the serving default: an unset STRIX_SERVE_MIXED_ROUNDS speculates where the
    // pair can draft (cohort route, drafter and assets, context capacity) and keeps the legacy schedule elsewhere
    // without a decline record. STRIX_SERVE_MIXED_ROUNDS=0, STRIX_MM_SERVE_LANE_SPEC=0 or baseline mode keep legacy.
    const char* regime = env(sv::kPairLaneSpecRegimeEnv);
    const bool regime_default = (regime == nullptr || *regime == '\0') && !serve_baseline(env);
    const char* lane_value = env(kLaneSpecEnv);
    auto lanes = sv::opt_in_pair_lane_spec(kLaneSpecEnv, lane_value, regime_default ? "1" : regime, refusal);
    // A refusal is a decline of a regime the operator asked for. Under the default nobody asked: an unavailable
    // drafter or an explicit STRIX_MM_SERVE_LANE_SPEC (0, plain or 1) is the selection itself, not a decline.
    if (regime_default) lanes.refusal = nullptr;
    const auto configured = lanes.mode == sv::PairLaneSpec::legacy ? dspark::parse_inflight(inflight) :
        dspark::parse_inflight(inflight, sv::kPairLaneSpecSlots, slots);
    const auto cap = sv::pair_drafter_inflight_cap(env(sv::kDrafterInflightEnv));
    if (cap == 0U) return {lanes, configured};
    // An explicit plain arm owns the context policy. An explicit wide draft arm owns cohort selection.
    const char* cap_refusal = sv::pair_drafter_refusal(slots, cohort || lanes.mode == sv::PairLaneSpec::speculate,
        drafter_enabled && lanes.mode != sv::PairLaneSpec::plain, assets_present, configured != 0U);
    return {lanes, cap_refusal == nullptr ? std::min(cap, configured) : configured, cap, cap_refusal};
}

inline dspark::Mode dspark_mode_update(dspark::Mode current, const strix::serve::Json& body) {
    if (body.find("dspark") && body.find("dspark_mode"))
        throw std::invalid_argument("dspark and dspark_mode conflict");
    if (const auto* v = body.find("dspark")) {
        if (!v->is_bool()) throw std::invalid_argument("dspark: boolean required");
        return v->as_bool() ? dspark::Mode::on : dspark::Mode::off;
    }
    if (const auto* v = body.find("dspark_mode")) {
        if (!v->is_string()) throw std::invalid_argument("dspark_mode: off | auto | on");
        const auto& mode = v->as_string();
        if (mode != "off" && mode != "auto" && mode != "on")
            throw std::invalid_argument("dspark_mode: off | auto | on");
        return dspark::parse_mode(mode);
    }
    return current;
}
}  // namespace strix::minimax::serve
