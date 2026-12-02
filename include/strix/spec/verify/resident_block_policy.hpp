#pragma once

#include "strix/exec/draft_graph.hpp"
#include "strix/token_sampling_device.hpp"

#include <algorithm>

namespace strix::spec {

// Use the same admission before loading the drafter and at the point where
// a CLI or a served lane submits its first scored window.
[[nodiscard]] inline bool resident_block_sampling_requested(const TokenSamplingPolicy& policy,
    const TokenSamplerOptions& options, bool sampled_tier) {
    return sampled_tier && token_sampling_enabled(policy) && exec::resident_draft_verify_requested(true) &&
        !options.trace_rng && options.force_reject_row == TokenSamplerOptions::forced_rejection_off &&
        device_draft_sampling_enabled(policy);
}

// Both explicit and automatically discovered block drafters can use resident verify.
[[nodiscard]] inline bool served_block_verify_enabled(bool bound_block) {
    return bound_block && exec::resident_draft_verify_requested(true) &&
        envcfg::flag("STRIX_SERVE_BLOCK_VERIFY", true, EnvFlagMatch::exact);
}

// The cohort scheduler admits adaptive depth for wide decode batches. A
// single resident lane keeps its incumbent width unless explicitly overridden.
[[nodiscard]] inline bool served_block_adaptive_width_enabled(bool automatic_default = true) {
    enum class Mode { automatic, off, on };
    static const auto mode = [] {
        constexpr auto name = "STRIX_SERVE_BLOCK_VERIFY_ADAPTIVE_WIDTH";
        const char* raw = envcfg::lookup_unrecorded(name);
        const bool on = envcfg::parse_flag(raw, false, EnvFlagMatch::exact);
        const bool off = !envcfg::parse_flag(raw, true, EnvFlagMatch::exact);
        envcfg::record(name, raw, on ? "1" : off ? "0" : "auto");
        return on ? Mode::on : off ? Mode::off : Mode::automatic;
    }();
    return mode == Mode::on || (mode == Mode::automatic && automatic_default);
}

[[nodiscard]] inline bool served_block_screened_head_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_BLOCK_VERIFY_HEAD", true, EnvFlagMatch::exact);
    return enabled;
}

[[nodiscard]] inline unsigned served_block_verify_rows(unsigned level, bool resident_window, bool served_block,
                                                       bool incumbent_upgrade) {
    if (!resident_window || (!served_block && !incumbent_upgrade)) return level;
    return std::max(level, served_block && served_block_screened_head_enabled() ? 2U : 1U);
}

[[nodiscard]] inline bool resident_block_pass_requested(const TokenSampler* sampler, bool sampled_tier,
                                                         bool served_block = false) {
    if (!sampler) return exec::resident_draft_verify_requested(served_block);
    return resident_block_sampling_requested(sampler->policy(), sampler->options(), sampled_tier);
}

}  // namespace strix::spec
