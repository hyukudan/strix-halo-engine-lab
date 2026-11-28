#pragma once
#include "hip_decode_options.hpp"
#include "strix/moe_route_bf16.hpp"
#include "strix/serve/json.hpp"

namespace strix::decode_cli {
inline bool moe_route_bf16_profile_owned(const Options& o) {
    const auto* row = o.product_profile.find("moe_route_bf16");
    return !o.prefill_moe_route_bf16_requested.has_value() && row &&
        (row->status == qwen::profile::Status::set || row->status == qwen::profile::Status::unqualified ||
         row->status == qwen::profile::Status::provisional);
}
// BF16 route storage and pruning both need the certified DA16 merge+commit tail.
template<class Environment>
inline std::string_view moe_da16_route_refusal(const Options& o, const Environment& env, bool gsq, bool hip_fp16,
    bool allow_single_mtp = false) {
    if (!hip_fp16) return "HIP FP16 prefill required; CUDA is unsupported";
    if (gsq) return "GSQ writers are unsupported";
    const auto pair = numerical_profile_pair(o);
    if (!numerical_profile_fast_prefill(pair.prefill) || !(pair.fast_components & kFastPrefillMoe) ||
        !o.known_prefix_window || !o.known_prefix_full_rows || !o.known_prefix_expert_union ||
        o.known_prefix_prefill_rows < 16U || o.known_prefix_prefill_rows % 8U || !o.disabled_prefill_features.empty())
        return "full-row known-prefix fast FP16 MoE prefill required; decode and known-rows are unsupported";
    // Single-prompt MTP consumes the same tiled prefill owner. Route storage is
    // local to that owner; neither the predictor nor the verifier reads it.
    const bool single_mtp = allow_single_mtp &&
        (mtp_single_prompt_cli(o) || (pinned_http_single_route(o) && mtp_tiled_prompt(o) &&
            !o.prefix_cache && !o.prefix_batch_cert && o.mtp.cohort.empty() && o.mtp.copy_wide_rows.empty() &&
            !o.rtx_state_import && o.known_prefix_output_policy == KnownWindowOutputPolicy::terminal_row));
    if (((o.mtp.enabled || o.mtp.supplied || o.http_serve) && !single_mtp) || !o.mtp.cohort.empty() || o.http_batch ||
        !o.serving_prefix_files.empty() || o.serving_concurrency != 1U || o.serving_tensor_cohort_rows != 1U ||
        o.serving_prefill_rows || o.prompt_lookup || o.prefix_cache_host_bytes || o.prefix_cache_roundtrip ||
        !o.session_load.empty() || !o.session_save.empty() || o.session_tiled_suffix ||
        o.session_live_control || o.session_management_requested || !o.mtp.copy_wide_rows.empty() ||
        (single_mtp && (!o.prefix_cache_dir.empty() || !o.session_then_prompt.empty() || o.session_mtp_fixed)))
        return "MTP, nested, serving, cache and session routes are unsupported";
    for (const auto rows : o.known_prefix_ladder_tail_rows)
        if (rows < 16U || rows % 8U) return "known-rows tail writers are unsupported";
    for (const auto rows : o.known_prefix_tail_rows)
        if (rows < 16U || rows % 8U) return "known-rows tail writers are unsupported";
    if (o.rotary.mode() != RotaryMode::native && o.rotary.mode() != RotaryMode::yarn)
        return "native or YaRN rotary required";
    const auto require = [&](const char* name, std::string_view expected) {
        const auto it = env.find(name); return it == env.end() || std::string_view(it->second) == expected;
    };
    if (!require("STRIX_QPF2K_MOE_DA16", "1") || !require("STRIX_QPF2K_MOE_ROUTE", "14") ||
        !require("STRIX_QPF2K_MOE_MC", "1") || !require("STRIX_QPF2K_MOE", "0") ||
        !require("STRIX_QPF2K_MOE_SMALL", "0") || !require("STRIX_INTPREFILL_MOE_TUNE", "82"))
        return "requires DA16=1, ROUTE=14, MC=1, core=0, SMALL=0 and tune=82 (effective 80/82/88); other writers/readers unsupported";
    return {};
}

// Candidate storage arithmetic is resolved after the ordinary prefill owner, before device setup.
template<class Environment>
inline void resolve_moe_route_bf16(Options& o, const Environment& env, bool gsq, bool hip_fp16, std::string& error) {
    const auto value = [&](const char* name) -> std::string_view {
        const auto it = env.find(name); return it == env.end() ? std::string_view{} : it->second;
    };
    const auto requested = value("STRIX_QPF2K_MOE_ROUTE_BF16");
    const bool on = o.prefill_moe_route_bf16_requested.value_or(!requested.empty() && requested.front() != '0');
    o.prefill_moe_route_bf16 = false;
    auto& reason = o.prefill_moe_route_bf16_reason;
    reason = "off";
    if (!on) return;
    if (o.baseline || value("STRIX_BASELINE") == "1") {
        reason = "baseline"; return;
    }
    if (value("STRIX_QPF2K_DEFAULTS").starts_with('0')) { reason = "STRIX_QPF2K_DEFAULTS=0"; return; }
    // The MTP composition needs its own gate and throughput receipt.
    if (const auto refusal = moe_da16_route_refusal(o, env, gsq, hip_fp16,
            o.prefill_moe_route_bf16_requested == true); !refusal.empty()) {
        reason = refusal;
        error = "MoE route BF16 candidate declined: " + reason;
        return;
    }
    o.prefill_moe_route_bf16 = true;
    reason = "candidate; needs qualification; DA16 certificate 80/82/88 and ordered scalar/vector merge/commit";
}
inline void moe_route_bf16_capabilities(serve::Json& out, const Options& o) {
    out.set("prefill_moe_route_bf16", serve::Json(serve::Json::Object{
        {"supported", o.prefill_moe_route_bf16}, {"effective", o.prefill_moe_route_bf16}, {"default", false},
        {"qualification", "candidate"}, {"reason", o.prefill_moe_route_bf16_reason}}));
}
} // namespace strix::decode_cli
