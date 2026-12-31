#pragma once
#include "strix/env_flags.hpp"
#include "strix/spec/mtp/hip_mtp_device_accept.hpp"
#include <strix/weight/family.hpp>

#include "strix/ple_table.hpp"
#include "strix/gsq_a8_groups.hpp"
#include "strix/ple_paged.hpp"
#include "strix/recurrent_state_policy.hpp"
#include "strix/deploy/device.hpp"
#include "strix/device/hip_gate.hpp"
#include "strix/hip/arch.hpp"
#include "strix/deploy/footprint.hpp"
#include "qwen_yarn_memory.hpp"

#include "strix/compact_stage_images.hpp"
#include "strix/qwen_router_bf16.hpp"
#include "strix/execution_buffers.hpp"
#include "strix/qwen_onfly_i4.hpp"
#include "strix/decode_iu4_pack.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/qwen/cohort_regime_seeds.hpp"
#include "strix/spec/mtp/mtp_depth_policy.hpp"
#include "strix/hip_onfly_q6p.hpp"
#include "strix/qwen_allon.hpp"
#include "strix/weight/rot_lut_family.hpp"
#include "strix/moe_rot_lut_prompt_plan.hpp"
#include "strix/residual_precision_route.hpp"
#include "strix/profile/all_on_engaged.hpp"
#include "strix/profile/decline.hpp"
#include "strix/profile/drafter.hpp"
#include "strix/serve/prefix_mark_options.hpp"
#include "strix/family_unbound_levers.hpp"
#include <bit>
#include <iostream>
#include "strix/serve/owner_admission.hpp"
#include "hip_decode_options.hpp"
#include "qwen_tiled_prompt_plan.hpp"
#include "known_prefill_reservation.hpp"
#include "strix/model_mapping_accounting.hpp"
#include "qwen_moe_route_bf16.hpp"
#include "qwen_moe_direct_b.hpp"
#include "http_slot_capacity.hpp"
#include "qwen_prefill_external_memory.hpp"
#include "strix/known_prefix_prefill.hpp"
#include "strix/ctx_exact_memory.hpp"
#include "strix/q51_known_rows.hpp"
#include "strix/moe_prompt_pass_plan.hpp"
#include "strix/core/hc_weight_cache_plan.hpp"
#include "strix/linux_uma_observation.hpp"
#include "strix/uma_owner_inventory.hpp"
#include <map>
#include <tuple>
#ifdef __linux__
#include <unistd.h>
#endif
#include "strix/session_state_layout.hpp"
#include "strix/serve/json.hpp"
#include "strix/serve/kv_virtual_json.hpp"
#include "strix/prefill_piece_plan.hpp"
#include <fstream>
#include <iterator>
#include <set>

namespace strix::decode_cli {
using Environment = std::map<std::string, std::string>;
enum class OptionSource { explicit_value, automatic, baseline };
inline constexpr std::size_t t16k_prompt_threshold = 32768U;
struct RequestedOptions {
    Options options;
    Environment environment;
    bool permit_generation_defaults = true;
    bool paired_prefill = false;
    bool lockstep = false;
    // Optional runtime HIP gcnArchName (e.g. "gfx1151:sramecc-:xnack-"). When empty (offline inspection /
    // host tests), CohortRegimes resolution uses the compile-time target arch and marks it as assumed.
    std::string runtime_gpu_arch{};
};
struct PrefillCapabilities {
    bool a8_runtime = false;
    bool target_qualified = false;
    bool fp16_operands = false;
};
// These are simultaneous backing reservations, never RSS plus GTT. Registered
// aliases are already part of model_backing and must not be added a second time.
struct PrefillRequirements {
    std::uint64_t model_backing = 0, state_d1 = 0, serial_scratch = 0;
    std::uint64_t workspace = 0, metadata = 0, runtime_payload = 0, tails = 0;
    std::uint64_t device_base = 0;
    std::uint64_t http_slot_retained = 0, http_slot_state = 0;
    std::map<std::string, std::uint64_t> owners{},owner_caps{},owner_actuals{};
    std::map<std::string,unsigned> owner_phases{};
    std::uint64_t mtp_post_setup_peak=0;
    std::string owner_error{};
    std::map<std::string, std::uint64_t> organization{};
    std::uint64_t external_host = 0, external_device = 0;
    std::optional<RegisteredPrefillPlan> registered_plan{};
    // Per-allocation limit; workspace and tails include auxiliary payloads.
    std::uint64_t largest_arena_bytes = 0;
};
inline RegisteredPrefillEnvelope yarn_registered_prefill_envelope(const Options& o,
    const PrefillRequirements& required,const std::array<std::uint64_t,5>& peaks,
    const UmaOwnerInventory& live,std::uint64_t resident,std::uint64_t rolling,std::uint64_t credit,
    bool enforce_limits=true) {
    if (!required.registered_plan) throw std::logic_error("YaRN MTP runtime admission plan missing");
    PrefillReservationGrowth mtp{required.mtp_post_setup_peak,0};
    for (const auto* name:{"mtp_m1_keys","mtp_m1_scratch_metadata"})
        if (required.owners.contains(name)) mtp.retained=prefill_reservation_add(mtp.retained,required.owners.at(name));
    const std::optional<std::uint64_t> peak=mtp_prompt_phase_separation(o)
        ? std::optional<std::uint64_t>(*std::max_element(peaks.begin()+1,peaks.end())) : std::nullopt;
    return registered_prefill_envelope(live,resident,*required.registered_plan,peak,rolling,mtp,credit,
        enforce_limits?UmaReservationLimits{o.known_prefill_uma_budget,o.known_prefill_uma_budget}:UmaReservationLimits{});
}
// Future bridge commitments, excluding the already charged primary stack/prefill.
struct PrefillMemory {
    std::optional<std::uint64_t> available, gtt_limit, gtt_used;
    std::function<PrefillRequirements(const Options&)> estimate;
    std::function<HttpServingMemory(const Options&)> serving;
    // Present only for Linux reclaim support; host tests can supply the observation.
    std::optional<std::uint64_t> ple_reclaim_page{};
    std::optional<std::uint64_t> total{};
    // Must drop and verify with mincore. A predicted page union is never credit.
    std::function<std::uint64_t(const Options&, const Environment&)> verify_ple_credit{};
    // Optional explicit storage sizing for YaRN MTP, without mutating Options or process env.
    std::function<PrefillRequirements(const Options&, std::uint32_t)> estimate_with_score_ring{};
    std::uint64_t observation_id=0, end_steady_ns=0;
    std::optional<std::uint64_t> usable_ceiling{}, cache_available{}, gfx_target{}, resident{};
    bool cache_limits_known=false;
    // YaRN MTP only: a late observation may continue the existing tile ladder
    // before any prompt/state allocation, without retrying a larger T.
    std::uint32_t yarn_mtp_max_prefill_rows = 8192U;
    // Already resident table; post-registration observations remain raw.
    std::uint64_t yarn_registered_rotary_bytes = 0U;
    // Actual model inventory before state allocation, actual base inventory
    // afterwards. The compiler supplies the not-yet-allocated caller owners.
    std::optional<std::uint64_t> yarn_registered_base{};
    bool yarn_registered_base_complete = false;
    std::optional<std::uint64_t> yarn_registered_rolling_owner{};
    std::optional<std::uint64_t> yarn_registered_storage_step{};
    // Runtime supplies a fresh physical/GTT sample before each registered trial.
    std::function<void(PrefillMemory&)> refresh_registered{};
    device::UmaPrefillPolicy uma_policy = device::resolve_uma().prefill;
};
// Both inspection and execution validate explicit-T assets before the inspection exit.
inline void validate_http_serving_memory(const Options& o,const PrefillMemory& memory) {
    if(o.http_serve && o.mtp.enabled && o.known_prefix_prefill_rows) {
        if(!memory.serving) throw std::invalid_argument("one-slot:asset verification unavailable");
        (void)memory.serving(o);
    }
}
struct EffectiveConfig {
    RecurrentStateType recurrent_state = RecurrentStateType::f32;
    RecurrentStateCadence recurrent_state_cadence = RecurrentStateCadence::row;
    Options options;
    // Present only when an automatic eager prompt precedes a resident
    // lockstep decode graph. The original, validated graph ceilings live here.
    std::optional<Options> graph_decode;
    unsigned prefill_option_mask = 0U;
    OptimizationProfileResolution organization;
    Environment environment;
    std::map<std::string, OptionSource> sources;
    std::string reason = "not-requested";
    // Why the exact BF16 router copy is on or off (stored by initialize_prefill_config, reported as is).
    std::string router_bf16_reason = "per-tensor-bit-check";
    std::string arithmetic_fallback;
    std::string tile_fallback;
    std::string serve_prefill_notice;
    // Set when automatic base-owner admission found no fitting owner: the startup refusal, with the per-term receipt of
    // every candidate. Empty when an owner was admitted or the route was configured explicitly.
    std::string serve_prefill_refusal;
    // Present only when T16384 is tried; older/smaller-route receipts stay frozen.
    std::optional<OptionSource> t16k_policy_source;
    std::string error;
    std::uint64_t ple_reclaim_credit = 0;
    std::uint64_t ple_rolling_h = 0, ple_rolling_bound = 0, ple_rolling_cap = 0;
    std::vector<std::string> suppressed;
    bool admitted = false;
    bool gsq_owner = false;
    std::map<std::string, std::uint64_t> host_compilation;
    std::map<std::string, std::uint64_t> admission;
    // Optional image granted by the capacity plan after the admitted tile's required reservations
    // (strix/core/hc_weight_cache_plan.hpp); zero bytes when nothing was left for it.
    strix::core::hc::WeightCacheGrant hc_weight_cache{};
    QwenRouterBf16Reservation router_bf16_reservation;
    RotaryIdentity rotary_identity;
    std::shared_ptr<const strix::weight::FamilyPlans> weight_plans{};
    std::optional<session::KvVirtualPlan> virtual_kv{};
    qwen::CohortRegimeResolution cohort_regimes{};
    std::string cohort_regimes_gpu_arch{};
    bool cohort_regimes_gpu_arch_assumed = true;
};
// Inspection knows resolved arithmetic, not an executed workload or its assets.
// Native qualification callers may attach their actual compiled lineage.
inline ::strix::profile::ExecutionReceipt host_receipt(const EffectiveConfig& config,
        std::string_view prefill_lineage = {}) {
    return qwen::profile::host_receipt(numerical_profile_pair(config.options),
        config.prefill_option_mask, config.gsq_owner, prefill_lineage);
}

inline void require_bitcalc_session_route(const Options& options, bool enabled) {
    if (enabled) {
        const auto refuse = [](bool active, const char* protocol) {
            if (active) throw std::invalid_argument(std::string("STRIX_BITCALC hooks refuse ") + protocol);
        };
        refuse(!options.session_save.empty(), "--session-save");
        refuse(!options.session_load.empty(), "--session-load");
        refuse(options.session_live_control, "--session-live-control");
        refuse(options.session_management_requested, "session management (--session-cache / STRIX_SESSION_CACHE / STRIX_SESSION_DISK)");
        refuse(!options.session_then_prompt.empty(), "--session-then-prompt");
        refuse(!options.session_logits.empty(), "--session-logits");
        refuse(options.session_first_generate != 0 || options.supplied_options.contains("--session-first-generate"), "--session-first-generate");
        refuse(options.session_validate_only, "--session-validate-only");
        refuse(options.session_tiled_suffix, "--session-tiled-suffix");
        refuse(options.session_mtp_fixed, "--session-mtp-fixed");
    }
}
inline bool env_is(const Environment& env, const char* name, std::string_view value) {
    const auto it = env.find(name);
    return it != env.end() && it->second == value;
}
// Storage locations are collected for policy resolution, never rotary execution.
inline bool storage_location_environment(std::string_view name) {
    return name == "HOME" || name == "XDG_CACHE_HOME";
}
inline constexpr std::array<std::uint32_t, 7> prompt_route_ladder{8192U,4096U,2048U,1024U,256U,64U,16U};
inline prefill::TileLimit env_tile_size(const char* name, const Environment& requested) {
    const auto it = requested.find(name);
    if (it == requested.end()) return {};
    try {
        const auto limit = prefill::TileLimit::parse(it->second);
        if (!limit.allows(prompt_route_ladder.back())) throw std::invalid_argument("no supported tile fits");
        return limit;
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(std::string(name) + ": " + error.what());
    }
}
template<class Get>
inline Environment requested_prefill_environment(Get get, moe::Expansion expansion = {}) {
    Environment env;
    for (const auto& item : qpf2k::defaults)
        if (const char* value = get(item.name)) env.emplace(item.name, value);
    for (const char* name : {"STRIX_QPF2K_DEFAULTS", "STRIX_QPF2K_MOE_DEFAULTED", "STRIX_BASELINE", "STRIX_PREFILL_F16",
            "STRIX_KNOWN_PREFIX_WINDOW", "STRIX_KNOWN_PREFIX_FULL_ROWS", "STRIX_KNOWN_PREFIX_EXPERT_UNION",
            "STRIX_KNOWN_WINDOW_ROUTER_ROWS", "STRIX_KNOWN_PREFIX_PREFILL_ROWS",
            "STRIX_RTX_EXPORT_STATE", "STRIX_QRTX_STEP_DUMP", "STRIX_PROMPT_BATCH_ROWS", "STRIX_PREFILL_LOGITS_DIGEST",
            "STRIX_PREFILL_EXACT_FP16", "STRIX_QPF2K_T16K", "STRIX_QPF2K_T16K_SINGLE_PASS", "STRIX_QPF2K_CALL_COSTS", "STRIX_MODEL_COPY_ALL", "STRIX_PLE_RECLAIM_DECODE_BYTES", "STRIX_PLE_PRESTART_PROMPT", ple_paged_switch, kRecurrentStateEnv, kRecurrentStateAccumEnv,
            "STRIX_QSA_UNION_MERGE", "STRIX_QSA_SCORE_ROWS64", "STRIX_QSA_SCORE_SPLIT_LOADS", "STRIX_QSA_INDEX_BAND", "STRIX_QSA_POOL_PACKED", "STRIX_QSA_DECODE_POOL",
            "STRIX_QSA_DECODE_SELECT", "STRIX_QSA_DECODE_POOL_BF16", "STRIX_QSA_DECODE_POOL_CHECK", "STRIX_PREFILL_MOE_MERGE_VEC", "STRIX_QSA_CACHE_ONLY", "STRIX_PREFILL_FINAL_CONE", "STRIX_HOST_WAIT", "STRIX_QWEN_ROUTER_BF16", "STRIX_Q6P",
            "STRIX_QPF2K_GDN_CHUNK16", "STRIX_QPF2K_GDN_CHUNK16_MAX_ROWS", "STRIX_QPF2K_GDN_COOP_LAUNCH",
            "STRIX_QSA_DECODE_FUSED_MAXIMA", "STRIX_QSA_DECODE_ATTN_V2", "STRIX_QSA_DECODE_VALUE_V2", "STRIX_MOE_ROUTE_VALIDATE_FUSED", "STRIX_MOE_R1_GLUE_FUSE", "STRIX_MOE_R1_TAIL_FOLD", "STRIX_MOE_WAVE_AHEAD", "STRIX_QWEN_DECODE_FUSE",
            "STRIX_QPF2K_COMPACT_IMAGES", "STRIX_QPF2K_COMPACT_INPUTS", "STRIX_QSA_NORM_APPEND", "STRIX_GDN_PREFILL_BF16_WORKSPACE", "STRIX_QPF2K_INDEX_BATCH", "STRIX_EAGER_CODE_LOAD", "HIP_ENABLE_DEFERRED_LOADING", "STRIX_QPF2K_EARLY_SETUP", "STRIX_CTX_EXACT_MEMORY", "STRIX_QSA_SCORE_RING", "STRIX_QSA_SCORE_RING_ROWS", "STRIX_TERMINAL_LOGITS_ARENA",
            "STRIX_SESSION_CACHE", "STRIX_SESSION_DISK", "XDG_CACHE_HOME", "HOME",
            "STRIX_MTP_CONTROLLER", "STRIX_MTP_DRAFT_HEAD_IU4", "STRIX_MTP_SERVE_WIDE",
            "STRIX_PREFIX_BATCH_CERT", "STRIX_BATCH_CACHE_SOLO", "STRIX_QWEN_YARN_MTP", "STRIX_QWEN_YARN_HOST_RESERVE", "STRIX_PLE_ROLLING_CAP_BYTES", "STRIX_PLE_ROLLING", "STRIX_PLE_ROLLING_POSITIONS", "STRIX_PREFIX_CACHE", "STRIX_PREFIX_CACHE_RETENTION",
            "STRIX_PREFIX_CACHE_INFLIGHT", "STRIX_PREFIX_CACHE_DISK", "STRIX_PREFIX_CACHE_DURABLE", "STRIX_PREFIX_FAIR_RECLAIM_IDLE",
            "STRIX_SERVE_PREFILL", "STRIX_SERVE_ROUTE", "STRIX_SERVE_PREFILL_ORG", "STRIX_SERVE_T16K", "STRIX_SERVE_FP16_MTP", "STRIX_SERVE_COHORT_REGIMES", "STRIX_SERVE_COHORT_REGIME_COSTS", "STRIX_PLE_WARM", "STRIX_PLE_SERVE_RESERVE", "STRIX_PLE_REWARM", "STRIX_BATCH_PROMPT_SMALL", "STRIX_QPF2K_MOE_ROUTE_BF16",
            "STRIX_QPF2K_HC_RECOMPUTE_NORM", "STRIX_INTPREFILL_MOE_TUNE", "STRIX_QPF2K_MOE", "STRIX_QPF2K_MOE_SMALL", "STRIX_QPF2K_QSA_BUDGET", "STRIX_QPF2K_MOE_DIRECT_B",
            // Admission inputs of initialize_prefill_config (the shared pending admission and the union cap row).
            "STRIX_QWEN_PROFILE_ALLOW_PENDING", "STRIX_QPF2K_QSA_UNION_CAP"})
        if (const char* value = get(name)) env.emplace(name, value);
    for (const char* name : {"STRIX_TURBO_ONFLY_GROUPS", "STRIX_TURBO_ONFLY_KEEP_LAYERS", "STRIX_TURBO_ONFLY_SCALE",
            "STRIX_IU4_ROW_REDUCTION", "STRIX_IU4_R8_SINGLE_DECODE",
            "STRIX_QWEN_DECODE_IU4_PACK", "STRIX_IU4R_A8", "STRIX_IU4R_A8_EXPERTS", "STRIX_QWEN_DECODE_Q4_TAP_DIR"})
        if (const char* value = get(name)) env.emplace(name, value);
    for (const char* name : {"STRIX_BITCALC_LOGITS_OUT", "STRIX_BITCALC_FORCE_TOKENS"})
        if (get(name)) env.emplace(name, "1");
    if (expansion.active()) {
        for (const char* name : {"STRIX_MOE_ROUTES_IN", "STRIX_MOE_ROUTES_OUT", "STRIX_MOE_ROUTE_NULL",
                                 "STRIX_MOE_ROUTE_STATS", "STRIX_MOE_H32_IMAGE", "STRIX_MOE_EXPERT_GEMM"})
            if (const char* value = get(name); value && *value) env.emplace(name, value);
    }
    // OFF keeps the complete historical inspection image, including its environment map.
    for(const char* name:{"STRIX_QSA_MTP_POOL","STRIX_QSA_MTP_POOL_CHECK","STRIX_MTP_LOGITS_DIGEST","STRIX_MTP_STEP_LOGITS_DIGEST"})
        if(const char* value=get(name); value && value[0]!='0') env.emplace(name,value);
    for (const auto& option : kPrefillOptions)
        if (const char* value = get(option.env.data())) env.emplace(option.env, value);
    for (const auto key : {profile::drafter::kTapRingEnv, profile::drafter::kTapBatchEnv,
                           profile::drafter::kTapTailEnv, profile::drafter::kSurvivalFeedbackEnv})
        if (const char* value = get(key.data()); value && std::string_view(value) == "1") env.emplace(key, value);
    for (const auto* key : {serve::kPrefixIntermediateEnv, "STRIX_PREFIX_CACHE_REPLAY_TAIL"})
        if (const char* value = get(key); value && *value) env.emplace(key, value);
    if (const char* value = get("STRIX_PROMPT_TILE_MAX"); value && *value) {
        env.emplace("STRIX_PROMPT_TILE_MAX", value);
        if (!env_tile_size("STRIX_PROMPT_TILE_MAX", env).rows) env.erase("STRIX_PROMPT_TILE_MAX");
    }
    if (const char* value = get("STRIX_PREFILL_HC_DOWN_I8"); value && std::string_view(value) == "1")
        env.emplace("STRIX_PREFILL_HC_DOWN_I8", value);
    return env;
}
inline Environment requested_prefill_environment(moe::Expansion expansion = {}) {
    auto env = requested_prefill_environment([](const char* name) { return ::strix::envcfg::text(name); }, expansion);
    if (const char* value = ::strix::envcfg::text("STRIX_QWEN_HC_Q4_PACK"); value && *value)
        env.emplace("STRIX_QWEN_HC_Q4_PACK", value);
    // The shared off spellings of the switch (0 / off / false / no / none) are "no pack", not a file of that name.
    if (const char* value = ::strix::envcfg::text("STRIX_ROT_LUT_PACK");
        value && *value && !::strix::weight::rot_lut::family::pack_switch_off(value))
        env.emplace("STRIX_ROT_LUT_PACK", value);
    if (const char* value = ::strix::envcfg::text("STRIX_ROT_LUT_SOURCE"); value && *value)
        env.emplace("STRIX_ROT_LUT_SOURCE", value);
    // The shared multipliers this engine has no binding for (strix/family_unbound_levers.hpp): the resolver answers
    // them from this snapshot. Their owners record the typed reads; a set value is carried as written.
    for (const char* name : {::strix::paged_levers::kModeEnv, ::strix::paged_levers::kSinkEnv, ::strix::paged_levers::kRecentEnv,
             ::strix::spec::multipliers::kBurstEnv})
        if (const char* value = ::strix::envcfg::lookup_unrecorded(name); value && *value) env.emplace(name, value);
    return env;
}
// Launch/copy organizations only, never arithmetic. The LM-head pair schedules the virtual Q8 LM head, which is a
// numerical choice of the resolved base (the automatic decode profile sets it). A base without it (for example a
// server whose explicit MTP-window organization keeps its own decode profile) keeps its LM head, instead of
// failing "prefetch Q8 LM head requires resolved virtual Q8 LM head" at every tile (issue 758). Every base that
// carries the virtual Q8 LM head gets the same items as before.
inline void apply_measured_prompt_organization(Options& o) {
    if (o.lever_capability_applied) {
        // Capability route: only the EXACT copy organizations the decode capability admitted; the A8 items follow
        // the resolved A8 set (absent in EXACT), never forced on.
        o.q51_slot_parallel_down = o.grouped_exact_q51_down;
        o.batched_moe_activation = o.q4k_a8g32_gate_up;
        o.wave8_q8_gdn_input = true;
        o.wave8_q8_gdn_output = true;
        if (o.virtual_q8_lm_head && o.capability_wave8_lm_head) {
            o.prefetch_q8_lm_head = true;
            o.wave8_q8_lm_head = true;
        }
        o.wave8_q8_qsa_output = o.capability_wave8_qsa_output;
        return;
    }
    o.q51_slot_parallel_down = true;
    o.batched_moe_activation = true;
    o.wave8_q8_gdn_input = true;
    o.wave8_q8_gdn_output = true;
    if (o.virtual_q8_lm_head) {
        o.prefetch_q8_lm_head = true;
        o.wave8_q8_lm_head = true;
    }
    o.wave8_q8_qsa_output = true;
}
inline constexpr DecodeNumericalProfile dense_a8_profile =
    DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_q5k_a8_gateup_dense_a8_v1;
inline std::uint64_t prefill_checked_add(std::uint64_t a, std::uint64_t b) {
    if (b > UINT64_MAX - a) throw std::overflow_error("prefill reservation overflow");
    return a + b;
}
// Page-rounded file-backed (PLE table) bytes outside the registered ranges: the one calculation
// shared by automatic admission and runtime slot sizing (STRIX_PLE_SERVE_RESERVE=1).
template <class Ranges>
inline std::uint64_t file_backed_unregistered_bytes(const ModelManifest& manifest,const Ranges& ranges,
    std::uint64_t file_bytes,std::uint64_t page) {
    std::uint64_t table=0;
    for (const auto& tensor:manifest.tensors) {
        if(tensor.residency!=ResidencyPolicy::file_backed_candidate || !tensor.byte_size) continue;
        if(tensor.absolute_offset>file_bytes || tensor.byte_size>file_bytes-tensor.absolute_offset) continue;
        const auto begin=tensor.absolute_offset/page*page;
        const auto end=prefill_checked_add(tensor.absolute_offset,tensor.byte_size);
        const auto rounded=prefill_checked_add(end,page-1U)/page*page;
        auto uncovered=rounded-begin;
        for(const auto range:ranges) {
            const auto lo=std::max(begin,range.begin),hi=std::min(rounded,range.end);
            if(hi>lo) uncovered-=hi-lo;
        }
        table=prefill_checked_add(table,uncovered);
    }
    return table;
}
// Automatic native HTTP: use the same page/coalescing geometry as registration.
// Registered aliases consume UMA once and GTT once; warmed file cache is a
// separate host reservation. No RSS-plus-GTT sum is meaningful.
inline void account_http_registered_target(PrefillRequirements& result,const Options& o,
    const ModelManifest& manifest,std::uint64_t file_bytes,std::uint64_t page) {
    if (o.residency!=HipModelResidencyMode::registered_file_mapping ||
        o.model_copy_tier!=HipModelCopyTier::none || hip_model_copy_all_mode())
        throw std::invalid_argument("automatic HTTP committed backing requires registered target");
    HipModelResidencyPolicy policy;
    policy.coalesce_gap_bytes=o.coalesce_gap_bytes;
    std::uint64_t committed=0;
    const auto ranges=build_registered_residency_ranges(manifest,policy,file_bytes,page);
    for (const auto range:ranges)
        committed=prefill_checked_add(committed,range.end-range.begin);
    const auto backing=read_only_registered_mapping_accounting(
        prefill_checked_add(file_bytes,page-1U)/page*page,committed);
    result.model_backing=backing.retained_bytes;
    result.device_base=prefill_checked_add(result.device_base,backing.retained_bytes);
    result.organization["target_mapped_file_bytes"]=file_bytes;
    result.organization["target_registered_backing_bytes"]=committed;
    result.organization["target_reclaimable_mapping_bytes"]=backing.reclaimable_bytes;
    result.organization["target_file_backed_unregistered_bytes"]=file_backed_unregistered_bytes(manifest,ranges,file_bytes,page);
}
inline std::uint64_t prefill_checked_multiply(std::uint64_t a, std::uint64_t b) {
    if (b && a > UINT64_MAX / b) throw std::overflow_error("prefill reservation overflow");
    return a * b;
}
inline void account_qwen_router_bf16(PrefillRequirements& result, const ModelManifest& manifest,
    bool enabled, bool named_owners) {
    const auto router = qwen_router_bf16_reservation(manifest, enabled);
    result.runtime_payload = prefill_checked_add(result.runtime_payload,
        prefill_checked_add(router.device_bytes, router.setup_host_bytes));
    result.device_base = prefill_checked_add(result.device_base, router.device_bytes);
    if (named_owners) {
        result.owners["qwen_router_bf16"] = router.device_bytes;
        result.owners["qwen_router_bf16_setup_staging"] = router.setup_host_bytes;
        result.owner_phases["qwen_router_bf16_setup_staging"] = 1U; // setup only
    }
    result.organization["qwen_router_bf16_reserved_bytes"] = router.device_bytes;
    result.organization["qwen_router_bf16_setup_host_bytes"] = router.setup_host_bytes;
}
inline void account_qwen_onfly_i4(PrefillRequirements& result, const ModelManifest& manifest, const strix::onfly_i4::Resolved& turbo,
    bool named_owners) {
    const auto bytes = qwen_onfly_i4_reservation(manifest, turbo);
    result.runtime_payload = prefill_checked_add(result.runtime_payload, bytes);
    result.device_base = prefill_checked_add(result.device_base, bytes);
    if (named_owners && bytes) result.owners["qwen_onfly_i4"] = bytes;
    result.organization["qwen_onfly_i4_reserved_bytes"] = bytes;
}
struct PrefillNativePools {
    std::uint64_t host = 0, device = 0, mapped = 0;
    std::map<std::string, std::uint64_t> bytes;
};
// Canonical single-stream prompt route. Price cached high-water capacities and
// allocation replacement peaks, independently of reclaimable model backing.
inline PrefillNativePools prefill_native_pools(const Options& o, const ModelContract& m) {
    PrefillNativePools result;
    const auto add = prefill_checked_add, mul = prefill_checked_multiply;
    const std::uint64_t t = known_prefill_pool_rows(o.known_prefix_prefill_rows);
    const auto charge = [&](const char* name, std::uint64_t bytes, bool device = true, bool mapped = false) {
        result.bytes.emplace(name, bytes);
        auto& total = device ? result.device : result.host;
        total = add(total, bytes);
        if (mapped) result.mapped = add(result.mapped, bytes); // alias: GTT only, never a second UMA charge
    };
    charge("native_moe_a16_da16", mul(t, 2U * (2560U + 10U * 640U)));
    const auto counters = mul(2U * (t * 10U / 64U + 1024U) + t * 16U + 64U +
        514U + (t * 10U + 2047U) / 2048U * 512U, 4U);
    charge("native_moe_counters_csr", counters);
    std::uint64_t csr = q51_known_rows::prefill_scratch_bytes(o.known_prefix_prefill_rows, 512U, 10U);
    for (const auto rows : o.known_prefix_tail_rows)
        csr = add(csr, q51_known_rows::prefill_scratch_bytes(rows, 512U, 10U));
    charge("native_moe_owner_csr", mul(csr, 2U)); // full owners plus a merged partial union
    charge("native_hc_fold", mul(t, 42240U));
    charge("native_hc_lows_packs_inverse", add(mul(t, 320U * 6U + 4U * 4U), 2U * 2U * 320U * 10240U + 256U));
    charge("native_hc_norm16", mul(t, (10240U + 64U) * 2U)); // optional, conservatively reserved
    // Setup replaces one scratch allocation at a time after draining readers.
    // The largest old pool (normalized16) can coexist with its replacement.
    charge("native_setup_growth_peak", mul(t, (10240U + 64U) * 2U));
    charge("native_gdn_core16", mul(t, (6144U + 64U) * 2U));
    charge("native_shared_pre", mul(t, (640U + 64U) * 2U));
    // Two maximum-width tiled operand images; preserve each launch's <4 GiB guards.
    charge("native_dense_operands", mul(t, 2U * (10240U + 64U) * 2U));
    std::uint64_t ple_rows = o.known_prefix_prefill_rows;
    for (const auto rows : o.known_prefix_tail_rows) ple_rows = add(ple_rows, rows);
    charge("native_ple_staging", mul(ple_rows, 2U * ple_window_staging_stride(m, o.ple_paged)), false, true);
    charge("native_ple_hashes", mul(ple_rows, sizeof(PleHistoryHashResult)), false);
    charge("native_ple_projections_gates", mul(ple_rows, add(mul(m.hidden_size, m.hc_count + 1U), m.hc_count) * 4U));
    const auto conv = mul(mul(mul(m.hidden_size, m.hc_count), m.ple_conv_kernel_size - 1U), m.ngram_size * m.bytes_bf16);
    charge("native_ple_snapshots", mul(conv, o.known_prefix_tail_rows.size() + 1U));
    // Each PLE owner retains its packed slab; one replacing allocation can coexist.
    charge("native_ple_packed_peak", mul(add(ple_rows, o.known_prefix_prefill_rows), mul(m.ple_embed_dim, 4U)));
    const auto groups = known_prefill_stage_groups(o.known_prefix_prefill_rows);
    if (!m.indexer_compress_ratio) throw std::invalid_argument("prefill indexer ratio is zero");
    const auto blocks = o.context_tokens / m.indexer_compress_ratio;
    // Two fixed ring slots; retain the historical third-slab admission margin.
    charge("native_qsa_maxima_peak", mul(mul(3U * t, (blocks + 3U) / 4U), 4U));
    charge("native_qsa_tables", mul(2U * groups, 64U * 64U * 8U));
    // Includes two pinned slots plus the temporary preparation vectors. HIP asserts
    // the descriptor sum fits this per-group upper bound.
    charge("native_qsa_descriptors", mul(3U * groups, 20480U), false, true);
    charge("native_qsa_keys_ranges", mul(blocks, m.indexer_head_dim * 4U + 8U));
    // Residual packs, driver and small host vectors; replaces the old 4 GiB
    // catch-all. None of the explicitly priced pools above are paid from it.
    charge("native_residual", UINT64_C(1) << 30U);
    return result;
}
// Predict only the route's reclaim credit. Runtime still verifies the drop and
// admits allocations against the actual credit, including zero on setup failure.
inline std::optional<ple_reclaim::Config> prefill_reclaim_config(const Options& options, const ModelContract& model,
    const ModelManifest& manifest, const Environment& environment, std::optional<std::uint64_t> page) {
    if (options.ple_paged || !page || !*page) return {};
    const auto mode = environment.find("STRIX_PLE_RECLAIMABLE");
    if (mode != environment.end() && mode->second != "auto" && mode->second != "1") return {};
    const auto copy = environment.find("STRIX_MODEL_COPY_ALL");
    if (copy != environment.end() && !copy->second.empty() && copy->second[0] != '0') return {};
    HipModelResidencyPolicy policy;
    policy.copy_tier = options.model_copy_tier;
    const bool graph = options.execution.mode != DecodeExecutionMode::eager;
    policy.promote_file_backed_candidates = graph;
    const auto get = [&](const char* name) -> const char* {
        const auto it = environment.find(name);
        return it == environment.end() ? nullptr : it->second.c_str();
    };
    const bool leased_mtp = ple_mtp_lease_inactive_reason(get).empty();
    auto route_options=options;
    route_options.ple_rolling_explicit_opt_in=env_is(environment,"STRIX_PLE_ROLLING","1");
    if (!ple_reclaim_route_supported(route_options, policy, graph, leased_mtp)) return {};
    if (options.mtp.enabled && (options.tokens.size() > options.context_tokens ||
        options.generate_tokens > options.context_tokens - options.tokens.size())) return {};
    try {
        const ManifestTensor* table = nullptr;
        std::vector<ple_reclaim::Interval> registered;
        for (const auto& tensor : manifest.tensors) {
            if (tensor.residency == ResidencyPolicy::file_backed_candidate) {
                if (table || tensor.role != TensorRole::ngram_table || tensor.dimensions.size() != 2U ||
                    !ple_stored_row_bytes(tensor.ggml_type, tensor.dimensions[0])) return {};
                table = &tensor;
            } else if (tensor.placement.kind == PlacementKind::local) {
                registered.push_back({tensor.absolute_offset / *page * *page,
                    prefill_checked_add(prefill_checked_add(tensor.absolute_offset, tensor.byte_size), *page - 1U) / *page * *page});
            }
        }
        if (!table) return {};
        std::sort(registered.begin(), registered.end(), [](const auto& a, const auto& b) { return a.begin < b.begin; });
        std::vector<ple_reclaim::Interval> merged;
        for (const auto& range : registered) {
            if (!merged.empty() && range.begin <= prefill_checked_add(merged.back().end, options.coalesce_gap_bytes))
                merged.back().end = std::max(merged.back().end, range.end);
            else merged.push_back(range);
        }
        ple_reclaim::Config config;
        config.page = *page;
        // HTTP imports retain their existing prompt-wide, nonrolling contract.
        if (!options.http_serve && !options.rtx_state_import_file.empty()) {
            if (!options.rtx_state_import_position || options.rtx_state_import_position >= options.tokens.size()) return {};
            config.prompt_begin = options.rtx_state_import_position;
        }
        config.table_offset = table->absolute_offset;
        config.table_rows = table->dimensions[1];
        config.stored_row_bytes = ple_stored_row_bytes(table->ggml_type, table->dimensions[0]);
        if (!config.stored_row_bytes || config.table_rows > UINT64_MAX / config.stored_row_bytes ||
            config.stored_row_bytes * config.table_rows != table->byte_size) return {};
        config.mapping_bytes = prefill_checked_add(config.table_offset, table->byte_size);
        config.reclaim = ple_reclaim::reclaim_intervals(config.table_offset, table->byte_size, *page, std::move(merged));
        config.rolling_positions = ple_rolling_prompt_supported(route_options) && ctx_exact_memory_enabled(get,"STRIX_PLE_ROLLING") ? ple_reclaim::rolling_positions(get("STRIX_PLE_ROLLING"), get("STRIX_CTX_EXACT_MEMORY"),
            get("STRIX_PLE_ROLLING_POSITIONS")) : 0U;
        std::uint64_t reclaim_bytes = 0;
        for (const auto& r : config.reclaim) reclaim_bytes += r.end - r.begin;
        const auto interior = (config.table_offset + table->byte_size) / *page * *page -
            (config.table_offset + *page - 1U) / *page * *page;
        if (reclaim_bytes != interior) config.rolling_positions = 0;
        if (options.mtp.enabled && !config.rolling_positions) return {};
        const auto contract = build_ple_history_hash_contract(model);
        const auto allowance = environment.find("STRIX_PLE_RECLAIM_DECODE_BYTES");
        config.decode_allowance_bytes = ple_reclaim::decode_allowance(config.rolling_positions ? 0U : options.generate_tokens, 1U, contract.head_count, *page,
            allowance == environment.end() ? 0U : std::strtoull(allowance->second.c_str(), nullptr, 10));
        config.bounded_turns = options.mtp.enabled;
        if (config.rolling_positions)
            config.rolling_cap_bytes = ple_reclaim::rolling_cap_bytes(get("STRIX_PLE_ROLLING_CAP_BYTES"));
        return config;
    } catch (const std::exception&) { return {}; }
}
inline std::uint64_t prefill_reclaim_credit(const Options& options, const ModelContract& model,
    const ModelManifest& manifest, const Environment& environment, std::optional<std::uint64_t> page,
    std::uint64_t* rolling_h = nullptr, std::uint64_t* rolling_bound = nullptr, std::uint64_t* rolling_cap = nullptr) {
    if (rolling_cap) *rolling_cap = 0;
    if (rolling_h) *rolling_h = 0;
    if (rolling_bound) *rolling_bound = 0;
    try {
        const auto config = prefill_reclaim_config(options,model,manifest,environment,page);
        if (!config) return 0;
        const auto stats = ple_reclaim::plan_prompt(*config,build_ple_history_hash_contract(model),options.tokens).stats;
        if (rolling_cap && config->rolling_positions)
            *rolling_cap = ple_reclaim::rolling_budget(*config, build_ple_history_hash_contract(model).head_count).cap;
        if (rolling_h) *rolling_h = config->rolling_positions;
        if (rolling_bound && config->rolling_positions)
            *rolling_bound = prefill_checked_add(stats.admitted_bytes, config->stored_row_bytes * config->table_rows - stats.reclaimable_bytes);
        return stats.credit_bytes;
    } catch (const std::exception&) { return 0; }
}
inline void require_effective_prefill_execution(const EffectiveConfig& config) {
    if (!config.error.empty()) throw std::invalid_argument(config.error);
}
inline std::uint64_t prefill_rolling_owner_bytes(const Options& options, const ModelContract& model,
    const ModelManifest& manifest, const Environment& environment, std::optional<std::uint64_t> page) {
    const auto config = prefill_reclaim_config(options,model,manifest,environment,page);
    return config && config->rolling_positions ? ple_reclaim::planned_owner_bytes(*config,
        build_ple_history_hash_contract(model).head_count,options.tokens.size() - config->prompt_begin) : 0U;
}
// Shared CPU preflight for execution and HTTP --print-effective-config. Capacity
// requiring actual device allocations is resolved later and remains provisional.
inline void validate_effective_startup(const EffectiveConfig& config) {
    require_effective_prefill_execution(config);
    if (config.options.http_serve && !config.options.known_prefix_prefill_rows && !config.serve_prefill_refusal.empty())
        throw std::invalid_argument(config.serve_prefill_refusal);
    validate_http_serve(config.options);
    if (!config.options.rtx_state_import_file.empty() &&
        (!config.options.known_prefix_window || !config.options.known_prefix_prefill_rows))
        throw std::invalid_argument("--rtx-state-import-file requires tiled CLI prefill");
    validate_prefix_state_cache(config.options);
}
// Inspection must turn failed route admission into a plan refusal, before the
// ordinary startup validator can throw a generic missing-tiled-route error.
inline std::string deployment_startup_refusal(const EffectiveConfig& config) {
    if (!config.error.empty()) return config.error;
    try { validate_effective_startup(config); }
    catch (const std::exception& e) {
        if (config.options.http_serve && !config.options.known_prefix_prefill_rows &&
            !config.serve_prefill_notice.empty())
            return config.serve_prefill_refusal.empty() ? config.serve_prefill_notice : config.serve_prefill_refusal;
        return e.what();
    }
    return {};
}
inline void validate_effective_options(const Options& o, const ModelContract& model) {
    if (o.resolved_qsa_prefill_budget.value_or(0U) && (!model.indexer_compress_ratio ||
        *o.resolved_qsa_prefill_budget % model.indexer_compress_ratio))
        throw std::invalid_argument("STRIX_QPF2K_QSA_BUDGET must be a multiple of the indexer compression ratio");
    validate_resolved_mtp_cli(o);
    validate_resolved_prefix_roundtrip(o);
    validate_resolved_q8_weight_projection_organization(o);
    validate_resolved_hc_projection_next_tile(o);
    validate_resolved_q51_slot_parallel_down(o);
    validate_resolved_gdn_islands(o);
    validate_resolved_gdn_recurrent_layout(o);
    validate_resolved_gdn_recurrent_storage(o);
    validate_resolved_attention_kv_storage(o);
    validate_resolved_qsa_hierarchical_selection(o);
    validate_resolved_qsa_gqa(o);
    validate_resolved_known_prefix_window(o);
    validate_moe_token_cost_options(o);
    validate_resolved_prompt_lookup(o);
    validate_resolved_serving(o);
    validate_resolved_ple_cpu_helpers(o);
    validate_resolved_ple_cache(o);
    validate_resolved_device_queue_trace(o);
    validate_resolved_requested_logprobs(o, model.vocab_size);
    validate_resolved_teacher_forced_score(o, model.vocab_size);
}
// Route shape of the decode these options run, for the row decode_f32_residual. The CLI and the server describe their
// route with the same fields, so equal shapes give equal decisions (strix::residual_precision::resolve). The entry
// passes the two organisations it resolves from the numerical profile.
inline residual_precision::RouteShape residual_precision_shape(const Options& o, bool deferred_hc_norm,
                                                               bool fast_prompt_components) {
    residual_precision::RouteShape s;
    s.parallel_hyper_mix = o.parallel_hyper_mix;
    s.deferred_hc_norm = deferred_hc_norm;
    s.hc_next_tile_prefetch = o.prefetch_hc_projection_next_tile;
    s.fast_prompt_components = fast_prompt_components;
    s.known_prefix_window = o.known_prefix_window;
    s.known_prefix_prefill_rows = o.known_prefix_prefill_rows != 0U;
    s.prompt_lookup = o.prompt_lookup;
    s.http_serve = o.http_serve;
    s.http_batch_slots = ordinary_http_batch_slots(o) != 0U;
    s.mtp = o.mtp.enabled;
    s.mtp_target_windows = mtp_builds_target_windows(o);
    s.mtp_cohort = o.mtp.enabled && !o.mtp.cohort.empty();
    return s;
}
// Applies the route decision of decode_f32_residual. A declined row is recorded off in the profile receipt (its target
// keeps the requested value) and the reason is kept for the run receipt; an off row leaves every field untouched.
inline residual_precision::Decision resolve_decode_f32_residual(Options& o, bool deferred_hc_norm,
                                                                bool fast_prompt_components) {
    const auto decision = residual_precision::resolve(o.qwen_decode_f32_residual,
        residual_precision_shape(o, deferred_hc_norm, fast_prompt_components));
    if (decision.outcome == residual_precision::Outcome::off) return decision;
    o.qwen_decode_f32_residual_route = std::string(decision.route);
    o.qwen_decode_f32_residual_reason = std::string(decision.reason);
    if (decision.outcome == residual_precision::Outcome::declined) {
        o.qwen_decode_f32_residual = false;
        for (auto& entry : o.product_profile.entries)
            if (entry.lever && entry.lever->name == residual_precision::kRow) {
                entry.target = entry.value;
                entry.value = std::string(entry.lever->builtin);
                entry.status = strix::qwen::profile::Status::off;
            }
    }
    return decision;
}
// Tags of the decode levers resolved outside the numerical profile that change the target hidden bits. Appended to
// identities only when one is on, so EXACT and default identities keep their bytes.
inline std::string decode_lever_identity_tags(const Options& options) {
    std::string levers;
    for (const auto& [on, name] : {std::pair{options.q4k_a8g32_gate_up, "a8"}, std::pair{options.grouped_exact_q51_down, "q51g"},
             std::pair{options.q51_slot_parallel_down, "q51s"}, std::pair{options.hc_splitk_capability, "hcsk"},
             std::pair{options.moe_wave_pair, "wpair"},
             std::pair{options.qwen_decode_f32_residual, residual_precision::kIdentityTag.data()}})
        if (on) levers += std::string(":") + name;
    const auto& width = options.product_profile.moe_expansion;
    if (width.active()) levers += ":" + moe::expansion_kernel_tag(width.plan).substr(1);
    return levers;
}
// Cache identity includes the resolved geometry, profiles and calibration chain.
inline std::string mtp_bundle_golden_identity(const Options& options, const ModelContract& model) {
    std::string identity_text=options.mtp_bundle_synthesized;
    if (identity_text.empty()) {
        std::ifstream bundle_input(options.mtp_bundle_path,std::ios::binary);
        if (!bundle_input) throw std::runtime_error("cannot reread MTP bundle");
        identity_text.assign((std::istreambuf_iterator<char>(bundle_input)),{});
    }
    identity_text += model.rotary_identity().json()+std::to_string(options.context_tokens)+":"+
        std::to_string(numerical_profile_identity(options.numerical_profile))+":"+
        std::to_string(numerical_profile_identity(numerical_profile_pair(options).prefill));
    // FAST-identity decode levers resolved outside the numerical profile (capability TURBO: A8 gate/up, Q5_1 down
    // forms, split-K HC, paired wave rows) change the target hidden bits, so a golden dumped without them must not be
    // reused with them (that aborted with "actual completed target hidden differs"). Appended only when one is on:
    // EXACT and default identities keep their bytes and their cached goldens. The FP32 residual layout (decode_f32_residual,
    // admitted on the serial MTP verify) changes the target hidden the same way.
    if (const auto levers = decode_lever_identity_tags(options); !levers.empty()) identity_text += ":levers" + levers;
    const auto calibration_tokens=mtp_tiled_prompt(options)
        ? mtp_calibration_rows(options)+1U : options.tokens.size();
    for (std::size_t i=0;i<calibration_tokens;++i) identity_text += ":"+std::to_string(options.tokens[i]);
    return model_content_identity_hex(sha256_bytes(
        std::as_bytes(std::span<const char>(identity_text.data(),identity_text.size()))));
}
inline void select_mtp_bundle_golden(Options& options, const ModelContract& model) {
    if (options.mtp_bundle_path.empty() || !options.mtp.enabled) return;
    const auto identity=mtp_bundle_golden_identity(options,model);
    const auto shipped=std::filesystem::path(options.mtp_bundle_path).parent_path()/"goldens"/(identity+".golden");
    const auto cached=std::filesystem::is_regular_file(shipped)?shipped:mtp_golden_cache_dir()/(identity+".golden");
    // Path and pin travel together (as main pins the ensured golden): the serving pre-load check verifies the digest.
    if (std::filesystem::is_regular_file(cached)) {
        options.mtp.golden=cached.string();
        options.mtp.golden_sha256=model_content_identity_hex(sha256_file_content(cached,FileHashPolicy::cached));
    } else {
        options.mtp.golden.clear();options.mtp.golden_sha256.clear();
    }
}
// Profile-origin TURBO weights on a cohort/batching route fall back to native (onfly_i4::require_serial refuses
// those routes). Explicit weight requests still refuse. Returns true when it declined.
template <class Env>
inline bool decline_profile_lowbit_on_batching(Options& o, Env& environment) {
    auto& w = o.product_profile.weights;
    if (w.effective == strix::profile::turbo::Source::native || w.origin != "profile") return false;
    if (o.mtp.cohort.empty() && !(o.http_serve && o.http_batch)) return false;
    w.note = "profile " + w.identity() + " declined: cohort/batching route is not serial-equivalence qualified";
    w.effective = strix::profile::turbo::Source::native;
    w.effective_bits = 0;
    w.pack.clear();
    w.method.clear();
    if (o.product_profile.is_turbo())
        environment[std::string(strix::profile::turbo::kCacheNamespaceEnv)] = o.product_profile.cache_namespace();
    std::cerr << "turbo weights: TIER DOWNGRADE weights=native (" << w.note << ")" << '\n';
    return true;
}
// The TURBO+ weight source of the request (one resolver for the CLI and the server).
inline strix::onfly_i4::Resolved qwen_request_turbo_weights(const RequestedOptions& request, const EffectiveConfig& result) {
    return strix::onfly_i4::resolve(request.options.turbo_request, [&](const char* name) -> const char* {
        const auto it = result.environment.find(name);
        return it == result.environment.end() ? nullptr : it->second.c_str();
    }, result.options.product_profile.weights.effective == strix::profile::turbo::Source::onfly ? strix::onfly_i4::Source::onfly :
       result.options.product_profile.weights.effective == strix::profile::turbo::Source::converted ? strix::onfly_i4::Source::converted :
       strix::onfly_i4::Source::native, result.options.product_profile.weights.pack);
}
inline bool qwen_entry_explicit(const auto& entry) {
    return entry.status == profile::Status::explicit_env || entry.status == profile::Status::explicit_cli;
}
// A decode_iu4 column proposal outside the route it runs: the row runs its builtin, the receipt states the decline
// (pending + reason) and the exported switch is withdrawn. An explicit request never reaches here (hard refusal).
inline void decline_qwen_decode_iu4(Options& o, Environment& environment, std::string reason) {
    for (auto& entry : o.product_profile.entries) {
        if (entry.lever->name != "decode_iu4") continue;
        entry.status = qwen::profile::Status::pending;
        entry.value = std::string(entry.lever->builtin);
        entry.target = std::string(entry.lever->target);
        entry.reason = std::move(reason);
        if (!entry.ladder.empty()) entry.ladder += " / declined by route: " + entry.reason + " -> default=" + entry.value;
        environment.erase(std::string(entry.lever->env));
        strix::profile::record_decline({"decode_iu4", "1", entry.value, strix::profile::DeclineOrigin::resolver, {},
                                        entry.reason},
                                       std::cerr);
        break;
    }
    o.qwen_decode_iu4 = false;
}
// hidden_size: the model contract width (0 = not known yet). The exact BF16 router copy defaults on only off the
// Flash Next width 2560 (data/profile/all_on.json records it as a Flash Next decode loss); =1 still forces it on there.
inline EffectiveConfig initialize_prefill_config(const RequestedOptions& request, std::uint64_t hidden_size = 0) {
    EffectiveConfig result;
    result.options = request.options;
    result.environment = request.environment;
    qwen_allon::gate_long_prompt(result.options.tokens.size(),
        [&](const char* name) -> const char* {
            const auto it = result.environment.find(name);
            return it == result.environment.end() ? nullptr : it->second.c_str();
        }, [&](const char* name, const char* value) { result.environment[name] = value; });
    const bool exact_defaults = !request.options.baseline && !env_is(request.environment, "STRIX_BASELINE", "1") &&
        !(request.environment.contains("STRIX_QPF2K_DEFAULTS") && request.environment.at("STRIX_QPF2K_DEFAULTS").starts_with('0'));
    if (!exact_defaults) result.environment["STRIX_QPF2K_COMPACT_IMAGES"] = "0";
    if (!exact_defaults && result.environment.contains("STRIX_QPF2K_COMPACT_INPUTS"))
        result.environment["STRIX_QPF2K_COMPACT_INPUTS"] = "0";
    const auto enabled = [&](const char* name) {
        const auto it = request.environment.find(name);
        return it == request.environment.end() || !it->second.starts_with('0');
    };
    result.options.early_setup = exact_defaults && request.options.early_setup && enabled("STRIX_QPF2K_EARLY_SETUP");
    result.options.eager_code_load = exact_defaults && request.options.eager_code_load && enabled("STRIX_EAGER_CODE_LOAD");
    // Exact BF16 router copy (the per-tensor bf16_storage_exact check keeps every coefficient identical, so the logits
    // are bitwise): default on under the exact defaults except at the Flash Next width 2560 (all_on.json decode loss)
    // and at the 262K long-prompt boundary (qwen_allon::long_prompt_rows, 120 MiB extra), where it stays opt-in (=1);
    // STRIX_QWEN_ROUTER_BF16=0 opts out, STRIX_Q6P=0 too.
    {
        const bool forced = env_is(result.environment, "STRIX_QWEN_ROUTER_BF16", "1");
        const char* off = !exact_defaults ? (request.options.baseline || env_is(request.environment, "STRIX_BASELINE", "1") ?
                "baseline" : "organization-defaults-off") :
            !enabled("STRIX_Q6P") ? "registry-disabled" :
            !enabled("STRIX_QWEN_ROUTER_BF16") || (result.environment.contains("STRIX_QWEN_ROUTER_BF16") &&
                result.environment.at("STRIX_QWEN_ROUTER_BF16").starts_with('0')) ? "explicit-off" :
            forced ? nullptr :
            hidden_size == 2560U ? "flash-next-width-opt-in" :
            qwen_allon::long_prompt_declined("STRIX_QWEN_ROUTER_BF16", request.options.tokens.size()) ?
                "long-prompt-262k-opt-in" : nullptr;
        result.options.qwen_router_bf16 = off == nullptr;
        result.router_bf16_reason = off ? off : "per-tensor-bit-check";
    }
    {   // all-on record (first resolution in the process): the stored reason names why the copy is off
        static const bool noted = [&] {
            strix::profile::all_on::engaged("STRIX_QWEN_ROUTER_BF16", result.options.qwen_router_bf16,
                result.router_bf16_reason.c_str(), std::cerr);
            return true;
        }();
        (void)noted;
    }
    // FAST decode dense Q6P32 copies (row decode_q6p: explicit environment or a profile column). A dense Q6P32 pack
    // already supplies the copies of an emulated checkpoint, so the load-time conversion stays off beside it.
    if (const auto* row = result.options.product_profile.find("decode_q6p")) {
        const auto& tier = result.options.product_profile;
        if (!row->value.empty() && row->value != "0" && row->value != "1" && row->value != "2")
            throw std::invalid_argument("STRIX_QWEN_DECODE_Q6P expects 0, 1 (q6p32-wsq-v1 dense + head) or 2 "
                                        "(q6p32-mse-v2 dense, head Q8_0)");
        const auto admission = strix::admit_onfly_q6p(row->value == "1" || row->value == "2",
            tier.is_turbo() || tier.profile == strix::qwen::profile::Name::fast, enabled("STRIX_Q6P"),
            !result.options.dense_q6p_pack_path.empty());
        if (admission == strix::OnflyQ6pAdmission::refused)
            throw std::invalid_argument("decode_q6p (lossy Q6P32 decode copies) runs only under --profile fast|turbo; "
                                        "EXACT and quality refuse it (unset STRIX_QWEN_DECODE_Q6P)");
        result.options.qwen_decode_q6p = admission == strix::OnflyQ6pAdmission::on;
        result.options.qwen_decode_q6p_v2 = result.options.qwen_decode_q6p && row->value == "2";
    }
    // FAST decode residual precision (row decode_f32_residual): FP32 HC streams and an FP32 router input in the serial
    // decode (HipResidualPrecision). EXACT and quality keep the canonical BF16 storage and refuse an explicit request.
    if (const auto* row = result.options.product_profile.find("decode_f32_residual"); row && row->value == "1") {
        const auto& tier = result.options.product_profile;
        if (!tier.is_turbo() && tier.profile != strix::qwen::profile::Name::fast)
            throw std::invalid_argument("decode_f32_residual (FP32 residual streams and router input) runs only under "
                                        "--profile fast|turbo; EXACT and quality refuse it (unset STRIX_QWEN_DECODE_F32_RESIDUAL)");
        result.options.qwen_decode_f32_residual = true;
    }
    // TURBO+ weight source: one resolver for the CLI and the server (both build their Options through this function).
    decline_profile_lowbit_on_batching(result.options, result.environment);
    result.options.turbo = qwen_request_turbo_weights(request, result);
    auto& o = result.options;
    if (const auto* row = o.product_profile.find("decode_iu4"); row && row->value != "0") {
        const auto pack_q4 = o.product_profile.find("decode_q4");
        const auto tap = result.environment.find("STRIX_IU4_TAP_DIR");
        if (row->value != "1") throw std::invalid_argument("STRIX_QWEN_DECODE_IU4 expects 0 or 1");
        // Use the same load-time operand identity on CLI and HTTP. Preserve the batched default pending
        // qualification of the explicit cohort route.
        const bool explicit_iu4 = qwen_entry_explicit(*row);
        const bool route = (o.product_profile.is_turbo() || o.product_profile.profile == strix::profile::Name::fast) &&
            exact_defaults && enabled("STRIX_Q6P") && qwen_decode_q4_cli(o, true, explicit_iu4) &&
            !request.paired_prefill && !resident_layer_pair(o) && o.image_rows.empty() &&
            !o.turbo.active() && !o.qwen_decode_q6p &&
            !(pack_q4 && pack_q4->value == "1") && !(tap != result.environment.end() && !tap->second.empty());
        const auto served_decline = qwen_decode_iu4_served_decline(o);
        if (!route && explicit_iu4)
            throw std::invalid_argument("decode_iu4 requires FAST or TURBO native weights on eager HIP text decode "
                                        "(CLI, single HTTP or shared HTTP cohorts)" +
                                        (served_decline.empty() ? std::string() : ": " + served_decline));
        if (!route) decline_qwen_decode_iu4(o, result.environment, !served_decline.empty() ? served_decline :
            "the column runs only on eager HIP C1 text decode (CLI or the single HTTP route) with native weights "
            "(no MTP-off pair, Q6P, Q4 or tap)");
        else
            for (auto& entry : o.product_profile.entries)
                if (entry.lever->name == "decode_iu4")
                    entry.reason = qwen_iu4_http_cohort(o)
                        ? "admitted: explicit shared HTTP cohort (member projections, process-wide at load)"
                        : o.http_serve ? "admitted: served single route (http_batch 0, process-wide at load)"
                                       : "admitted: CLI route";
    }
    // The calibrated pack of the decode_iu4 row: STRIX_QWEN_DECODE_IU4_PACK, else under TURBO the pack beside the model
    // file (strix/decode_iu4_pack.hpp; the model description pins its identity, qwen_decode_iu4_turbo_pack_decline).
    const auto scope = [&](const char* name) {
        const auto it = result.environment.find(name);
        return it == result.environment.end() ? std::string() : it->second;
    };
    const auto iu4_pack = [&] {
        auto pack = scope("STRIX_QWEN_DECODE_IU4_PACK");
        if (pack.empty() && o.product_profile.is_turbo()) {
            auto sidecar = strix::lowbit::decode_iu4_pack_path(o.model_path);
            if (std::error_code ec; std::filesystem::is_regular_file(sidecar, ec)) pack = std::move(sidecar);
        }
        return pack;
    };
    // The TURBO column never falls back to the load-time RTN copies (they fail the TURBO gate); an explicit =1 without
    // a pack keeps them as before.
    if (const auto* row = o.product_profile.find("decode_iu4");
        row && row->value == "1" && !qwen_entry_explicit(*row) && iu4_pack().empty())
        decline_qwen_decode_iu4(o, result.environment, "the TURBO column runs decode_iu4 only with its calibrated pack "
            "beside the model (" + strix::lowbit::decode_iu4_pack_path(o.model_path) + "); load-time RTN copies are not "
            "TURBO-qualified");
    if (const auto* row = o.product_profile.find("decode_iu4"); row && row->value == "1") {
        o.qwen_decode_iu4 = true;
        // Fixed scale and reduction contract for the qualification arm. The incumbent onfly controls
        // apply to --turbo-weights onfly, which is independently qualified. The governed group and keep-layer
        // selections (STRIX_TURBO_ONFLY_GROUPS / _KEEP_LAYERS) scope the copies of a qualification arm; unset = every
        // dense group of every layer (the TURBO default). A scoped run carries the scope in its onfly identity.
        // A calibrated pack (strix-lowbit-calib-pack, plain or iu4r-h256 coded) replaces the load-time rounding: same
        // copies, registry and rows kernel as --turbo-weights converted, in the row's own tiers. Its content identity
        // enters the profile fingerprint, so caches never mix two packs or a pack and the RTN copies.
        const auto pack = iu4_pack();
        if (!pack.empty() && !std::filesystem::is_regular_file(pack))
            throw std::invalid_argument("decode IU4 pack is missing: " + pack);
        o.turbo = onfly_i4::resolve({scope("STRIX_TURBO_ONFLY_GROUPS"), "mse", scope("STRIX_TURBO_ONFLY_KEEP_LAYERS")},
            [](const char* name) -> const char* {
            return std::string_view(name) == "STRIX_IU4_R8_SINGLE_DECODE" ? "0" : nullptr;
        }, pack.empty() ? onfly_i4::Source::onfly : onfly_i4::Source::converted, pack);
        o.turbo.single_row = true;  // the plain one-row step reads the copies too (same canonical bits as the windows)
        if (!pack.empty()) o.product_profile.decode_iu4_pack_identity = model_content_identity_hex(pack_content_identity(pack));
    } else if (const auto it = result.environment.find("STRIX_QWEN_DECODE_IU4_PACK");
               it != result.environment.end() && !it->second.empty()) {
        throw std::invalid_argument("STRIX_QWEN_DECODE_IU4_PACK requires the decode_iu4 row (STRIX_QWEN_DECODE_IU4=1) on its "
                                    "admitted route");
    }
    if (const auto it = result.environment.find("STRIX_IU4R_A8");
        it != result.environment.end() && core::iu4r_a8::requested(it->second)) {
        if (!o.qwen_decode_iu4 || !o.turbo.converted())
            throw std::invalid_argument("STRIX_IU4R_A8 requires decode_iu4 with a calibrated H256 pack");
        o.turbo.rotated_a8 = true;
    }
    if (const auto it = result.environment.find("STRIX_IU4R_A8_EXPERTS");
        it != result.environment.end() && !it->second.empty() && it->second != "0") {
        if (it->second != "1" || !o.turbo.rotated_a8 || !o.product_profile.is_turbo() || o.http_serve ||
            o.mtp.enabled || !qwen_decode_q4_cli(o))
            throw std::invalid_argument("STRIX_IU4R_A8_EXPERTS=1 requires the calibrated A8 arm on eager TURBO --no-mtp CLI");
        o.turbo.rotated_a8_experts = true;
    }
    o.product_profile.onfly = o.turbo;
    validate_onfly_i4_routes(o);
    if (const auto* row = o.product_profile.find("decode_q4"); row && row->value == "1") {
        if (!o.product_profile.is_turbo() || !exact_defaults || !qwen_decode_q4_cli(o) ||
            !o.turbo.converted() || !o.qwen_decode_q6p)
            throw std::invalid_argument("decode_q4 requires the TURBO Q6P32 and converted GDN copies on native eager C1 CLI");
        const auto pack = qwen_decode_q4_sidecar(o.model_path);
        if (!std::filesystem::is_regular_file(pack)) throw std::invalid_argument("decode Q4 pack is missing: " + pack.string());
        o.qwen_decode_q4_pack = pack.string();
        if (o.product_profile.decode_q4_pack_identity.empty())
            o.product_profile.decode_q4_pack_identity = model_content_identity_hex(pack_content_identity(pack));
        result.environment[std::string(strix::profile::turbo::kCacheNamespaceEnv)] = o.product_profile.cache_namespace();
    }
    // TURBO LM head (row head_q4): the shared launcher splits decode cohorts into pieces that read
    // the same q4_g64 copy as the CLI. A calibrated decode pack can supply that copy instead.
    if (const auto* row = o.product_profile.find("head_q4"); row && row->value == "1") {
        if (!o.product_profile.is_turbo())
            throw std::invalid_argument("head_q4 (lossy q4_g64 LM head) runs only under --profile turbo; unset STRIX_QWEN_HEAD_Q4");
        o.qwen_head_q4 = true;
    }
    if (const auto it = request.environment.find("STRIX_MTP_DRAFT_HEAD_IU4"); it != request.environment.end()) {
        if (it->second == "0") o.mtp.draft_head_iu4 = HipMtpDraftHeadIu4::off;
        else if (it->second == "1") o.mtp.draft_head_iu4 = HipMtpDraftHeadIu4::fused;
        else if (it->second == "split") o.mtp.draft_head_iu4 = HipMtpDraftHeadIu4::split;
        else throw std::invalid_argument("STRIX_MTP_DRAFT_HEAD_IU4 expects 0, split or 1");
    }
    if (o.mtp.draft_head_iu4 != HipMtpDraftHeadIu4::off && (!o.product_profile.is_turbo() || o.baseline || !o.mtp.enabled ||
            !o.mtp.draft_chain || o.mtp.metadata_only || o.mtp.draft_exact || mtp_sampling(o.mtp) ||
            (!o.qwen_head_q4 && o.qwen_decode_q4_pack.empty())))
        throw std::invalid_argument("STRIX_MTP_DRAFT_HEAD_IU4 requires TURBO greedy MTP and a target Q4G64 head");
    if (const auto it = request.environment.find("STRIX_QWEN_HC_Q4_PACK");
        it != request.environment.end() && !it->second.empty()) {
        if ((!o.product_profile.is_turbo() && o.product_profile.profile != strix::qwen::profile::Name::fast) ||
            !exact_defaults || o.turbo.active() || !o.qwen_decode_q4_pack.empty() || o.qwen_decode_iu4 ||
            request.paired_prefill || resident_layer_pair(o) || o.rotary.mode() != RotaryMode::native ||
            o.execution.mode != DecodeExecutionMode::eager || o.numerical_profile_explicit ||
            o.session_options_requested || o.rtx_state_import || prefix_state_cache_requested(o))
            throw std::invalid_argument("STRIX_QWEN_HC_Q4_PACK requires native eager FAST or TURBO with split-K HC");
        if (!std::filesystem::is_regular_file(it->second))
            throw std::invalid_argument("HC Q4 pack is missing: " + it->second);
        o.qwen_hc_q4_only = true;
        o.qwen_decode_q4_pack = it->second;
        o.product_profile.decode_q4_pack_identity = model_content_identity_hex(pack_content_identity(it->second));
        result.environment[std::string(strix::profile::turbo::kCacheNamespaceEnv)] = o.product_profile.cache_namespace();
    }
    if (const auto it = request.environment.find("STRIX_QWEN_DECODE_Q4_TAP_DIR");
        it != request.environment.end() && !it->second.empty()) {
        if (!qwen_decode_q4_cli(o) || o.mtp.enabled || o.qwen_decode_q6p || o.turbo.active() || !o.qwen_decode_q4_pack.empty())
            throw std::invalid_argument("decode Q4 calibration needs native Q8_0 and eager single-request serial decode");
        o.qwen_decode_q4_tap = it->second;
    }
    // rot-lut pack (strix/rot_lut_manifest_plan.hpp, family sites strix/qwen_rot_lut.hpp): opt-in weights of the head,
    // the routed and shared experts and the dense decode projections. Never a default; EXACT and quality refuse it.
    // The route is the one the calibrated decode copies run on, with no other low-bit weight source beside it. The
    // pack content identity enters the profile fingerprint, so caches never mix two packs or a pack and none.
    {
        const auto pick = [&](const std::string& cli, std::string_view name) {
            if (!cli.empty()) return cli;
            const auto it = request.environment.find(std::string(name));
            return it == request.environment.end() ? std::string() : it->second;
        };
        const auto pack = pick(request.options.rot_lut_request.pack, strix::rot_lut_manifest::kPackEnv);
        const auto source = pick(request.options.rot_lut_request.source, strix::rot_lut_manifest::kSourceEnv);
        // The pack evaluation of prompt rows (strix/moe_rot_lut_prompt_plan.hpp; opt-in, unqualified): its own identity
        // in the fingerprint and the execution identity, so its prefix and session state never meets the stored-weight
        // prompt step's.
        const bool pack_prompt = env_is(request.environment, std::string(strix::moe_rot_lut_prompt::kSwitch).c_str(), "1");
        if (pack.empty()) {
            if (!source.empty()) throw std::invalid_argument("--rot-lut-source / STRIX_ROT_LUT_SOURCE requires a rot-lut pack");
            if (pack_prompt) throw std::invalid_argument("STRIX_ROT_LUT_PREFILL=1 requires a rot-lut pack");
        } else {
            if (strix::rot_lut_manifest::tier_of(strix::profile::name(o.product_profile.profile)) == strix::weight::rot_lut::Tier::exact)
                throw std::invalid_argument("a rot-lut pack changes bits: it binds only under --profile fast or turbo "
                                            "(unset --rot-lut-pack / STRIX_ROT_LUT_PACK)");
            const auto tap = result.environment.find("STRIX_IU4_TAP_DIR");
            std::string other;
            for (const auto& [on, name] : {std::pair<bool, const char*>{o.turbo.active(), "turbo weights"},
                     {o.qwen_decode_q6p, "decode_q6p"}, {o.qwen_decode_iu4, "decode_iu4"}, {o.qwen_head_q4, "head_q4"},
                     {!o.qwen_decode_q4_pack.empty(), "a decode Q4 pack"}, {!o.qwen_decode_q4_tap.empty(), "a decode Q4 tap"},
                     {tap != result.environment.end() && !tap->second.empty(), "a calibration tap"}})
                if (on) other += std::string(other.empty() ? "" : ", ") + name;
            if (!other.empty())
                throw std::invalid_argument("rot-lut pack: another low-bit weight source is on (" + other + "); turn it off");
            if (!exact_defaults || !qwen_decode_q4_cli(o, true, true) || request.paired_prefill || resident_layer_pair(o) ||
                !o.image_rows.empty())
                throw std::invalid_argument("rot-lut pack requires FAST or TURBO native weights on eager HIP text decode "
                                            "(CLI, single HTTP or shared HTTP cohorts)");
            if (!std::filesystem::is_regular_file(pack)) throw std::invalid_argument("rot-lut pack is missing: " + pack);
            if (!source.empty() && !std::filesystem::is_regular_file(source))
                throw std::invalid_argument("rot-lut source checkpoint is missing: " + source);
            o.rot_lut_pack = pack;
            o.rot_lut_source = source.empty() ? o.model_path : source;
            o.product_profile.rot_lut_pack_identity = model_content_identity_hex(pack_content_identity(pack));
            if (pack_prompt) o.product_profile.rot_lut_prompt_identity = std::string(strix::moe_rot_lut_prompt::kIdentity);
            if (o.product_profile.is_turbo())
                result.environment[std::string(strix::profile::turbo::kCacheNamespaceEnv)] = o.product_profile.cache_namespace();
        }
    }
    {   // The shared multipliers this engine does not bind (strix/family_unbound_levers.hpp), for the command line and
        // the server alike: no launcher reads the shared paged KV pool, so a bound STRIX_PAGED_KV_MODE is refused by
        // name; no arm takes the shared burst gear (STRIX_MTP_BURST_DEPTH is this engine's own), so
        // STRIX_BLOCK_DRAFT_BURST=1 is a decline record. The rot-lut pack and the paged lookup are bound above and in
        // the MTP bridge. Unset: nothing is read or written.
        static constexpr strix::family_unbound::Route route{"qwen", "hip decode", false, true, false, true, nullptr};
        const auto get = [&](const char* name) -> const char* {
            const auto it = request.environment.find(name);
            return it == request.environment.end() ? nullptr : it->second.c_str();
        };
        strix::family_unbound::record(strix::family_unbound::resolve(route, get, o.product_profile.profile,
            o.baseline || env_is(request.environment, "STRIX_BASELINE", "1")), std::cerr);
    }
    if (result.options.eager_code_load && !result.environment.contains("HIP_ENABLE_DEFERRED_LOADING"))
        result.environment["HIP_ENABLE_DEFERRED_LOADING"] = "0";
    result.prefill_option_mask = resolve_prefill_options([&](const char* name) -> const char* {
        const auto it = result.environment.find(name);
        return it == result.environment.end() ? nullptr : it->second.c_str();
    }, result.options.prefill_exact_fp16, result.options.prefill_disabled);
    if ((result.prefill_option_mask & kPrefillGdnChunkRev4) && !o.product_profile.is_turbo())
        throw std::invalid_argument("GDN C64 requires --profile turbo");
    // Every chunked GDN revision (C32 rev 2 / rev 3, C64) changes logits: EXACT keeps the exact recurrence bitwise,
    // so an explicit value under a requested EXACT (or quality) profile is refused instead of reaching the launcher's
    // active GDN bit. No --profile resolves the FAST preset (kImplicit).
    // The same rule covers every other candidate of the bit-changing registry (PLE FP16 rows, GDN gates, index
    // projections/scores, TR=8 attend): each dispatches on its mask bit alone, so EXACT admits none of them. The READY
    // hc_output_wmma bit is route-gated (live only on the FP16 WMMA prefill route, which EXACT never resolves).
    const unsigned exact_refused = result.prefill_option_mask & ~kPrefillOptionsReady;
    if (exact_refused && o.product_profile_requested &&
        *o.product_profile_requested != strix::profile::Name::fast && *o.product_profile_requested != strix::profile::Name::turbo) {
        if (exact_refused & prefill_option_bit(PrefillOption::gdn_fp16_chunk))
            throw std::invalid_argument("chunked GDN prefill (STRIX_QPF2K_GDN_FP16_CHUNK / --gdn-fp16-chunk) changes logits "
                                        "and requires --profile fast|turbo");
        std::string names;
        for (unsigned i = 0; i < kPrefillOptions.size(); ++i)
            if (exact_refused & prefill_option_bit(i))
                names += (names.empty() ? "" : ",") + std::string(kPrefillOptions[i].name);
        throw std::invalid_argument("bit-changing prefill option(s) " + names +
                                    " change logits and require --profile fast|turbo (EXACT keeps the reference bits)");
    }
    // Every candidate bit of the registry (outside kPrefillOptionsReady) that reaches the mask passes the shared explicit
    // admission of its profile row with the value that set it (strix::profile::explicit_admission): the tier cell its
    // column admits (ready or provisional, e.g. FAST C32 =1, the TURBO index and PLE incumbents) runs; any other value
    // (C32 rev 3, C64, tall pooled scores, FAST index projections and scores, PLE / gate rows outside TURBO, TR=8)
    // is an unqualified candidate and runs only under the shared pending admission, on the CLI and HTTP alike.
    const bool pending_allowed = o.product_profile_inputs.allow_pending ||
        env_is(request.environment, "STRIX_QWEN_PROFILE_ALLOW_PENDING", "1");
    const auto requested_tier = admission_tier(o);
    for (unsigned i = 0; i < kPrefillOptions.size(); ++i) {
        const auto bit = prefill_option_bit(i);
        if (!(result.prefill_option_mask & bit & kPrefillOptionsCandidates)) continue;
        const auto it = result.environment.find(std::string(kPrefillOptions[i].env));
        qwen::profile::require_explicit_admission(requested_tier, kPrefillOptions[i].name,
            it == result.environment.end() ? std::string_view("1") : std::string_view(it->second), pending_allowed,
            o.product_profile_inputs);
    }
    // The QSA union cap (an explicit draft outside READY, read by the launchers from the process environment): any
    // nonzero cap passes the same admission through its profile row.
    if (const auto cap = result.environment.find("STRIX_QPF2K_QSA_UNION_CAP");
        cap != result.environment.end() && parse_qsa_union_cap(cap->second) != 0U)
        qwen::profile::require_explicit_admission(requested_tier, "qsa_union_cap", cap->second, pending_allowed,
            o.product_profile_inputs);
    if ((result.prefill_option_mask & (kPrefillIndexScoreTall | kPrefillIndexScoreChain |
            prefill_option_bit(PrefillOption::qsa_attend_tr8))) &&
        !o.product_profile.is_turbo() && o.product_profile.profile != strix::profile::Name::fast)
        throw std::invalid_argument("tall or C-chained QSA index scores and TR=8 attend require --profile fast|turbo");
    // Automatic YaRN MTP profiles and verified bundles retain upstream arithmetic.
    // Governed candidates remain excluded until their MTP gates pass.
    if (result.options.mtp.enabled && ((!result.options.mtp_bundle_path.empty() && !result.options.mtp_native_bundle) ||
        (result.options.rotary.mode() == RotaryMode::yarn && !result.options.prefill_numerical_profile))) {
        const auto excluded = governed_mtp_prefill_exclusion(result.prefill_option_mask);
        result.options.prefill_disabled |= excluded;
        result.prefill_option_mask = normalize_prefill_options(result.prefill_option_mask & ~excluded);
        // all-on record: these FAST prefill options are not run on the MTP route
        static const bool noted = [] {
            for (const char* name : {"STRIX_PREFILL_INDEX_PROJ_WMMA", "STRIX_PREFILL_INDEX_SCORE_WMMA", "STRIX_QPF2K_GDN_FP16_CHUNK"})
                strix::profile::all_on::engaged(name, false, "MTP route keeps the upstream prefill arithmetic", std::cerr);
            return true;
        }();
        (void)noted;
    }
    result.options.resolved_prefill_option_mask = result.prefill_option_mask;
    const auto budget = result.environment.find("STRIX_QPF2K_QSA_BUDGET");
    const auto master = result.environment.find("STRIX_PREFILL_EXACT_FP16");
    result.options.resolved_qsa_prefill_budget = result.options.prefill_exact_fp16 ||
        (master != result.environment.end() && master->second == "1") ? 0U :
        parse_qsa_prefill_budget(budget == result.environment.end() ? "" : budget->second);
    {   // all-on record: the exact prefill master switch zeroes the attention budget
        static const bool noted = [&] {
            strix::profile::all_on::engaged("STRIX_QPF2K_QSA_BUDGET", result.options.resolved_qsa_prefill_budget != 0U,
                "exact prefill master switch is set", std::cerr);
            return true;
        }();
        (void)noted;
    }
    return result;
}
#include "qwen_yarn_admission.inc"

// Test proposed exports against the actual YaRN environment admission before
// touching process state. Explicit requests keep their existing refusal contract.
inline void admit_product_profile(Options& o) {
    if (o.rotary.mode() != RotaryMode::yarn) return;
    for (auto& entry : o.product_profile.entries) {
        if (entry.status != qwen::profile::Status::set && entry.status != qwen::profile::Status::unqualified &&
            entry.status != qwen::profile::Status::provisional) continue;
        Environment candidate;
        if (!entry.lever->env.empty()) candidate.emplace(entry.lever->env, entry.value);
        const auto reason = yarn_environment_refusal(candidate, o.rotary.factor());
        if (reason.empty()) continue;
        entry.status = qwen::profile::Status::pending;
        entry.target = std::string(entry.lever->target);
        entry.value = std::string(entry.lever->builtin);
        entry.reason = reason;
        if (!entry.ladder.empty()) entry.ladder += " / declined by route: " + reason + " -> default=" + entry.value;
    }
}

// Diagnostic or execution controls that keep a request on its explicit route.
inline bool explicit_execution_control(const Environment& environment) {
    for (const char* name : {"STRIX_RTX_EXPORT_STATE", "STRIX_QRTX_STEP_DUMP", "STRIX_PROMPT_BATCH_ROWS", "STRIX_PREFILL_LOGITS_DIGEST"}) {
        const auto control = environment.find(name);
        if (control != environment.end() && !control->second.empty() && control->second != "0") return true;
    }
    return false;
}
// The checkpoint content the automatic organization is qualified for (not GSQ, the validated content identity).
inline bool qualified_checkpoint_content(const ModelManifest& manifest, std::string_view verified_content) {
    return !qpf2k::has_gsq_gate(manifest) && verified_content == validated_model_content_identity;
}
// The capability prompt route (STRIX_QWEN_PROMPT_CAPABILITY, default on, 0 = off): a described Qwen contract other than the
// qualified content whose files the tiled rows families admit (qwen_lever::prompt_capability, the window planner's own
// operand rules at the contract geometry). Before the decode profile resolves (single request): from the file.
inline bool capability_prompt_candidate(const Options& o, const ModelContract& model, const gguf::FileInfo& info,
    const ModelManifest& manifest, std::string_view verified_content, bool a8_runtime) {
    if (!o.prompt_capability || qualified_checkpoint_content(manifest, verified_content) || model.is_qwen38_flash_next() ||
        qpf2k::has_gsq_gate(manifest)) return false;
    return qwen_lever::prompt_capability(model, manifest, qwen_lever::capability(model, manifest, info, a8_runtime,
        {}, o.product_profile.moe_expansion.plan)).admitted();
}
// After the decode profile resolved (server, pair ranks): the capability profile applied and admitted the prompt rows.
inline bool capability_prompt_resolved(const Options& o) noexcept {
    return o.prompt_capability && o.lever_capability_applied && o.prompt_rows_admitted;
}

inline std::uint64_t lockstep_graph_peak(const DecodeExecutionOptions& execution) {
    return prefill_checked_add(execution.graph_workspace_bytes,
        prefill_checked_add(execution.graph_executable_bytes, execution.graph_capture_peak_bytes));
}

// HipSerialGraph charges its entire retained scratch allocation to the
// workspace ceiling. The prompt already owns that same arena. Credit just
// the compiled extent, leaving allocator padding and auxiliary space charged.
inline std::uint64_t lockstep_graph_growth(const DecodeExecutionOptions& execution, std::uint64_t shared_scratch) {
    if (shared_scratch > execution.graph_workspace_bytes)
        throw std::invalid_argument("lockstep graph workspace cannot hold the prompt scratch arena");
    return lockstep_graph_peak(execution) - shared_scratch;
}

// Admission follows the resolved executor. A FAST/TURBO prompt can feed
// the same graph as EXACT. The quantized verify union still has float down.
inline void validate_lockstep_decode(const Options& o, bool replay, bool split_down) {
    const auto tier = o.product_profile.profile;
    const bool accelerated = tier == profile::Name::fast || tier == profile::Name::turbo;
    if (tier != profile::Name::standard && !accelerated)
        throw std::invalid_argument("lockstep requires EXACT, FAST or TURBO");
    const bool floating = o.moe_wave_rows && !o.q4k_a8g32_gate_up && !o.grouped_exact_q51_down &&
        !o.q51_slot_parallel_down;
    if (!o.mtp.enabled) {
        if (!replay || o.execution.mode != DecodeExecutionMode::graph || !floating || o.deferred_moe_status ||
            o.numerical_profile != DecodeNumericalProfile::exact_v5 || o.attention_kv_storage != AttentionKvStorage::bf16 ||
            o.moe_decode_dot2 || o.qsa_decode_split_k)
            throw std::invalid_argument("lockstep target-only decode requires the BF16 wave-row device graph");
        o.execution.validate(o.residency == HipModelResidencyMode::resident_copy, o.prefix_cache_roundtrip);
        return;
    }
    const bool quantized = accelerated && o.q4k_a8g32_gate_up && o.grouped_exact_q51_down && o.q51_slot_parallel_down;
    // Both union launchers require float down and exclude Q5_K A8 gate/up.
    // These arithmetic choices live in the profile, separate from the layout flags.
    const bool compatible = !numerical_profile_q51_a8_down(o.numerical_profile) &&
        !numerical_profile_q80_a8_down(o.numerical_profile) && !numerical_profile_q5k_a8_gateup(o.numerical_profile);
    if (!o.mtp.window_expert_union || !o.mtp.window_prefix || !o.deferred_moe_status ||
        !compatible || (!floating && !quantized))
        throw std::invalid_argument("lockstep needs a full floating-point or FAST/TURBO Q4_K MTP window with float down");
    if (split_down && quantized)
        throw std::invalid_argument("split down and tile balancing require a floating-point expert union");
}

// The maximum window in PairHello alone cannot distinguish a fixed R8
// owner from 2/4/8, or a tiled prompt from a memory-induced fallback.
// The link compares a fixed-size digest even if the lists have different lengths.
inline std::vector<std::uint64_t> lockstep_schedule(const Options& o, std::uint64_t prompt_execution,
    std::uint64_t prefill_identity, std::uint64_t schedule) {
    const auto& m = o.mtp;
    std::vector<std::uint64_t> words{
        prompt_execution, prefill_identity, schedule, numerical_profile_pair_identity(numerical_profile_pair(o)),
        static_cast<unsigned>(o.product_profile.profile), static_cast<unsigned>(o.attention_kv_storage),
        o.known_prefix_prefill_rows, static_cast<unsigned>(o.known_prefix_output_policy),
        m.enabled, m.window_rows, m.candidate_depth, m.window_prefix, m.window_expert_union,
        m.window_hyper_mix, m.window_qsa_rows, m.decode_policy.require_width_identity,
        m.draft_chain, m.draft_exact, m.draft_q4, static_cast<unsigned>(m.draft_head_iu4),
        m.draft_context_vocab, m.ngram_draft, m.ngram_off, m.ngram_context, m.ngram_copy_edit,
        m.ngram_lookup_first, m.ngram_wide_only, m.burst_depth, static_cast<unsigned>(m.history_copy),
        static_cast<unsigned>(m.paged_lookup), m.confidence_depth.enabled(),
        std::bit_cast<std::uint32_t>(m.confidence_depth.threshold()),
        std::bit_cast<std::uint32_t>(m.enabled ? mtp_draft_min_probability(m) : 0.0F),
        m.enabled ? spec::configured_mtp_depth_policy().fixed_depth : 0U};
    for (const auto* rows : {&o.known_prefix_tail_rows, &o.known_prefix_ladder_tail_rows,
                             &m.window_rows_set, &m.copy_wide_rows}) {
        words.push_back(rows->size());
        words.insert(words.end(), rows->begin(), rows->end());
    }
    return words;
}

inline bool automatic_prefill_runtime_admitted(const Options& o, const gguf::FileInfo& info,
    bool a8_runtime) {
    // Expanded rows use the exact BF16 chain even when A8 is disabled.
    if (o.product_profile.moe_expansion.active()) return true;
    const auto tier = lever_tier(o.product_profile.profile);
    const bool native_h32 = kNativeH32PromptRuntimeBuilt && o.prompt_capability &&
        o.prompt_moe_wmma_request == true &&
        (tier == qwen_lever::Tier::fast || tier == qwen_lever::Tier::turbo) &&
        !o.prefill_exact_fp16 && !envcfg::flag("STRIX_PREFILL_EXACT_FP16", false, EnvFlagMatch::exact) &&
        envcfg::flag("STRIX_PREFILL_FULL_MOE", true) && qwen_packs::has_h32_experts(info);
    return kquant_prompt_runtime_admitted(native_h32, a8_runtime);
}
// The plain documented MTP command: no oracle or state it writes or reads besides the independent golden (no
// golden dump, metadata-only diagnostic, RTX state import, session save/load/continuation or prefix-cache restore),
// greedy selection (no sampling option) and the default n-gram policy (no explicit --mtp-ngram-draft mode, no
// copy-wide rows). The default auto n-gram extension is part of the plain command and stays admitted.
inline bool plain_mtp_command(const Options& o) noexcept {
    const auto& m = o.mtp;
    return m.golden_dump.empty() && !m.metadata_only && !o.rtx_state_import &&
        !m.sample_options && !mtp_sampling(m) && !m.sample_timing_schedule &&
        !m.ngram_draft && !m.ngram_off && !m.ngram_context && !m.ngram_copy_edit && !m.ngram_wide_only &&
        m.copy_wide_rows.empty() && m.cohort_mode.empty() &&
        o.session_save.empty() && o.session_load.empty() && o.session_then_prompt.empty() && o.session_logits.empty() &&
        !o.session_live_control && !o.session_mtp_fixed &&
        !o.prefix_cache_host_bytes && o.prefix_cache_dir.empty() && o.prefix_cache_then_prompts.empty();
}
// The automatic route needs the same features in both entry points. An explicit tiled
// plan is handled before automatic admission and remains available with its own controls.
inline std::string_view automatic_prompt_route_disabled(const Options& options, const Environment& requested) {
    if (!options.disabled_prefill_features.empty()) return "disabled-prefill-features";
    for (const auto& entry : qpf2k::defaults)
        if (!(qpf2k::exact_prefill_items & qpf2k::bit(entry.item)) && env_is(requested, entry.name, "0"))
            return entry.name;
    if (const auto defaults = requested.find("STRIX_QPF2K_DEFAULTS"); defaults != requested.end() &&
        defaults->second.starts_with('0'))
        return "STRIX_QPF2K_DEFAULTS";
    for (const char* name : {"STRIX_PREFILL_F16", "STRIX_KNOWN_PREFIX_WINDOW", "STRIX_KNOWN_PREFIX_FULL_ROWS",
             "STRIX_KNOWN_PREFIX_EXPERT_UNION", "STRIX_KNOWN_WINDOW_ROUTER_ROWS", "STRIX_KNOWN_PREFIX_PREFILL_ROWS"})
        if (env_is(requested, name, "0")) return name;
    return {};
}

// The one prompt-prefill route rule. The single-request CLI and HTTP serving both take the tiled known-prefix
// organization, the primary tile and the prefill arithmetic from here, so the two cannot drift. The CLI passes its
// prompt. A server creates its owners before prompts arrive: it passes the largest request its context admits and
// its own constraints, and keeps its memory and slot admission around the candidates returned here.
struct PromptRouteShape {
    std::uint64_t prompt_rows = 0;      // CLI: this prompt. Server: the largest admissible request.
    bool keep_decode_profile = false;   // Server: the resolved decode arithmetic is a startup contract.
    bool t16k_allowed = true;           // Server: STRIX_SERVE_T16K=0 keeps the T8192 owner.
};
struct PromptRoute {
    std::uint32_t primary_rows = 0;
    prefill::TileLimit tile_limit;
    std::vector<std::uint32_t> faster_calls;
    std::optional<OptionSource> t16k_policy_source;
    bool t16k_single_pass = false;      // STRIX_QPF2K_T16K_SINGLE_PASS=1 selected the T16384 tile for this shape
    std::string t16k_declined;          // why T16384 is not the primary tile; empty when it is
    std::string arithmetic_fallback;    // why the automatic FP16 prefill arithmetic is not selected
};
inline constexpr std::array<std::uint32_t, 6> prompt_call_sweep{1024U, 2048U, 4096U, 8192U, 16384U, known_prefill_max_rows};
inline std::vector<prefill::MeasuredCallCost> parse_prompt_call_costs(std::string_view contents) {
    const auto table = serve::parse_json(contents);
    std::vector<prefill::MeasuredCallCost> costs;
    std::set<std::pair<std::int64_t, std::int64_t>> seen;
    const auto field = [](const serve::Json& row, const char* name) {
        const auto* value = row.find(name);
        if (!value) throw std::invalid_argument(std::string("missing prefill call cost field: ") + name);
        return value->as_int();
    };
    for (const auto& row : table.as_array()) {
        const auto prompt = field(row, "prompt_rows");
        const auto call = field(row, "call_rows");
        const auto cost = field(row, "prefill_us");
        if (std::find(prompt_call_sweep.begin(), prompt_call_sweep.end(), call) == prompt_call_sweep.end() ||
            prompt < call || cost <= 0 || !seen.emplace(prompt, call).second)
            throw std::invalid_argument("invalid or duplicate prefill call cost (prompt_rows, call_rows, prefill_us)");
        costs.push_back({static_cast<std::uint64_t>(prompt), static_cast<std::uint32_t>(call), static_cast<std::uint64_t>(cost)});
    }
    return costs;
}
inline std::vector<prefill::MeasuredCallCost> load_prompt_call_costs(const Environment& requested, bool allowed) {
    const auto path = requested.find("STRIX_QPF2K_CALL_COSTS");
    if (!allowed || path == requested.end() || requested.contains("STRIX_QPF2K_T16K")) return {};
    std::ifstream input(path->second, std::ios::binary);
    if (!input) throw std::invalid_argument("cannot open STRIX_QPF2K_CALL_COSTS");
    const std::string contents{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    try { return parse_prompt_call_costs(contents); }
    catch (const std::exception& error) {
        throw std::invalid_argument(std::string("STRIX_QPF2K_CALL_COSTS: ") + error.what());
    }
}
inline PromptRoute resolve_prompt_route(Options& candidate, const Environment& requested,
    const PrefillCapabilities& capabilities, const PromptRouteShape& shape,
    std::span<const prefill::MeasuredCallCost> call_costs = {}) {
    PromptRoute route;
    candidate.automatic_prefill = true;
    candidate.known_prefix_window = true;
    candidate.known_prefix_full_rows = true;
    // Capability route: the A8 routed-expert union is gate v2 pending for every capability pack; the EXACT capability
    // profile takes the exact union instead (prompt_grouped_moe: the q4pf-P1 grouped chain, bitwise the serial row
    // loop), and an A8 column whose prompt the K-quant FP16 envelope owns takes the envelope union (a8_envelope_union:
    // full-T envelope, declined rows on the A8 row launcher), else MoE runs its serial kernel per row. The qualified
    // route keeps its union.
    candidate.known_prefix_expert_union = !candidate.lever_capability_applied || candidate.prompt_grouped_moe;
    candidate.known_window_router_rows = true;
    // Scoring observes every row of the same prompt computation.
    candidate.known_prefix_output_policy = candidate.teacher_prompt_route
        ? KnownWindowOutputPolicy::all_rows : KnownWindowOutputPolicy::terminal_row;
    for (const auto rows : prompt_route_ladder)
        if (rows <= shape.prompt_rows) { candidate.known_prefix_prefill_rows = rows; break; }
    const bool explicit_t16k = env_is(requested, "STRIX_QPF2K_T16K", "1");
    // Opt-in single-pass T=16384 ceiling for 8192 < M <= 16384 (STRIX_QPF2K_T16K_SINGLE_PASS=1):
    // runs an 8K..16K prompt (e.g. 11,664 tokens) in one partial T16384 pass instead of 8192 + remainder,
    // still honoring STRIX_QPF2K_T16K=0, STRIX_SERVE_T16K=0, and UMA/GTT fallback to T8192. Like the other exact
    // organisation items, the baseline and STRIX_QPF2K_DEFAULTS=0 keep it off. Outside (8192, 16384] rows the
    // switch selects nothing: a larger shape keeps the automatic rule and its reservations.
    const bool organization_off = candidate.baseline || env_is(requested, "STRIX_BASELINE", "1") ||
        [&] { const auto it = requested.find("STRIX_QPF2K_DEFAULTS"); return it != requested.end() && !it->second.empty() && it->second[0] == '0'; }();
    const bool single_pass_t16k = env_is(requested, "STRIX_QPF2K_T16K_SINGLE_PASS", "1") && !organization_off &&
        !env_is(requested, "STRIX_QPF2K_T16K", "0") &&
        shape.prompt_rows > 8192U && shape.prompt_rows <= 16384U;
    if (shape.prompt_rows < 16384U && !single_pass_t16k) route.t16k_declined = "largest-request-below-16384";
    else if (!shape.t16k_allowed) route.t16k_declined = "STRIX_SERVE_T16K=0";
    else if (single_pass_t16k || explicit_t16k || (!requested.contains("STRIX_QPF2K_T16K") && shape.prompt_rows >= t16k_prompt_threshold)) {
        candidate.known_prefix_prefill_rows = 16384U;
        route.t16k_policy_source = (single_pass_t16k || explicit_t16k) ? OptionSource::explicit_value : OptionSource::automatic;
        route.t16k_single_pass = single_pass_t16k;
    } else route.t16k_declined = requested.contains("STRIX_QPF2K_T16K") ? "STRIX_QPF2K_T16K-disabled" :
        "largest-request-below-threshold-" + std::to_string(t16k_prompt_threshold);
    if (!organization_off) route.tile_limit = env_tile_size("STRIX_PROMPT_TILE_MAX", requested);
    route.primary_rows = route.tile_limit.primary(candidate.known_prefix_prefill_rows, shape.prompt_rows,
                                                   prompt_route_ladder);
    if (route.primary_rows != candidate.known_prefix_prefill_rows) {
        route.t16k_policy_source.reset();
        route.t16k_single_pass = false;
        route.t16k_declined = "STRIX_PROMPT_TILE_MAX";
        candidate.known_prefix_prefill_rows = route.primary_rows;
    }
    route.faster_calls = prefill::faster_measured_calls(call_costs, shape.prompt_rows, route.primary_rows, route.tile_limit);
    apply_measured_prompt_organization(candidate);
    if (candidate.lever_capability_applied) {
        // The dense-A8 and FP16 prompt arithmetics are admitted only at the qualified geometry (launcher catalog): the
        // capability route keeps the resolved decode arithmetic (exact_v5), so tiled == untiled bit for bit. The one
        // exception is the TURBO-class FP16 WMMA prompt arithmetic of the families whose kernels admit the contract
        // geometry (resolve_capability_profile: capability_prompt_f16; FAST/TURBO explicit opt-in), which
        // rides the same decode profile: its receipt names every family engaged or declined. Any admitted family selects
        // it, HC included (admitted only for a geometry the launcher compiles WMMA forms for; its receipt names the
        // launcher's run-time gate).
        // The FP16 eight-head prefill attention (prompt_qsa_eight_heads) is prompt arithmetic too.
        const bool f16 = (candidate.capability_prompt_f16 & kFastPrefillCapF16) != 0U ||
            candidate.prompt_qsa_eight_heads;
        route.arithmetic_fallback = f16 ? std::string() : std::string("capability-exact-prompt");
        return route;
    }
    if (!candidate.numerical_profile_explicit && !shape.keep_decode_profile) candidate.numerical_profile = dense_a8_profile;
    const bool f16_off = env_is(requested, "STRIX_PREFILL_F16", "0");
    if (candidate.prefill_numerical_profile) route.arithmetic_fallback = shape.keep_decode_profile ? "explicit-prefill-profile" : "";
    else if (f16_off) route.arithmetic_fallback = shape.keep_decode_profile ? "STRIX_PREFILL_F16=0" : "";
    else if (product_profile_prefill_f16_off(candidate))
        route.arithmetic_fallback = shape.keep_decode_profile ? "profile exact: dense-a8 reference prefill" : "";
    else if (candidate.numerical_profile != dense_a8_profile)
        route.arithmetic_fallback = shape.keep_decode_profile ? "decode-profile-not-dense-a8" : "";
    else if (!capabilities.fp16_operands) route.arithmetic_fallback = "fp16-operands-not-qualified";
    else {
        candidate.prefill_numerical_profile = DecodeNumericalProfile::fast_prefill_f16wmma_v1;
        candidate.prefill_profile_automatic = true;
    }
    return route;
}
// The single-session MTP route: MTP owned only by the documented MTP window organization
// (mtp_window_organization_option: the documented group 3-4 --mtp* options, the window kernel organization and the
// known-prefix window options; any other route-owning or low-level option excludes it), the plain MTP command
// (plain_mtp_command), no cohort, HTTP, serving prefix, prefix roundtrip, prompt lookup, scoring, recording or
// final-state validation, no diagnostic/execution control, a qualified target and checkpoint. Its declined
// resolution also takes STRIX_DISPATCH_FUSE. The resident server takes the fuse and both lean heads with its admitted
// prefill organisation instead (qpf2k::window_step_items). Every fused form is
// operand-pinned to, and fixture-checked byte for byte against, the separate launches, so the window organization
// flags do not change the result; the exclusions only keep routes whose configuration identity, diagnostics or
// qualification must not change. YaRN resolves separately; STRIX_DISPATCH_FUSE=0 (or any explicit value) wins.
inline bool single_session_mtp_route(const Options& o, const Environment& environment, const ModelManifest& manifest,
    std::string_view verified_content, const PrefillCapabilities& capabilities, bool capability_prompt = false) {
    return o.mtp.enabled && o.mtp.cohort.empty() && !o.route_owned_beyond_mtp && plain_mtp_command(o) &&
        !o.http_serve && o.serving_prefix_files.empty() && !o.prefix_cache_roundtrip &&
        !o.prompt_lookup && !o.teacher_forced_score && o.raw_recording_path.empty() && o.validation_final_state_path.empty() &&
        o.rotary.mode() != RotaryMode::yarn && !explicit_execution_control(environment) &&
        (qualified_checkpoint_content(manifest, verified_content) || capability_prompt) && capabilities.target_qualified;
}
// One organisation value, one application: the single-request route and the resident server both come here after
// their route is admitted. provenance limits the source rows this call may rewrite (an earlier application keeps its own).
inline unsigned apply_prefill_organization(EffectiveConfig& result, const Environment& requested,
    const qpf2k::Organization& policy, unsigned provenance) {
    const unsigned injected = qpf2k::apply_organization(policy, [&](const char* name) -> const char* {
        const auto it = result.environment.find(name);
        return it == result.environment.end() ? nullptr : it->second.c_str();
    }, [&](const char* name, const char* value) { result.environment.emplace(name, value); return true; });
    for (const auto& entry : qpf2k::defaults)
        if ((provenance & qpf2k::bit(entry.item)) && result.environment.contains(entry.name)) result.sources[entry.name] =
            injected & qpf2k::bit(entry.item) ? OptionSource::automatic : OptionSource::explicit_value;
    if (result.environment.contains("STRIX_QPF2K_MOE_DEFAULTED"))
        result.sources["STRIX_QPF2K_MOE_DEFAULTED"] = requested.contains("STRIX_QPF2K_MOE_DEFAULTED") ?
            OptionSource::explicit_value : OptionSource::automatic;
    return injected;
}
// Prompt and generation share the native position limit. Round the state
// extent like the CLI so HTTP can reserve capacity for a complete request.
// The capacity plan's grant for the residency HC prefill weight cache: the model's HC sites priced from its own
// dimensions, admitted against the smaller of the device and UMA room left after the required reservations.
inline strix::core::hc::WeightCacheGrant hc_weight_cache_plan_grant(const ModelContract& model,
    std::uint64_t device_left, std::uint64_t uma_left, std::uint64_t available) {
    namespace hc = strix::core::hc;
    const auto sites = hc::weight_cache_sites(model.hidden_layers);
    return hc::plan_weight_cache_grant(
        hc::weight_cache_demand(model.hidden_size, model.hc_count, model.hc_lowrank, sites, sites),
        std::min(device_left, uma_left), available);
}
inline std::uint64_t prompt_context_capacity(const ModelContract& model, std::uint64_t prompt,
                                             std::uint64_t generation) {
    const auto needed = prefill_checked_add(prompt, std::max(generation, UINT64_C(512)));
    return std::min(model.max_position_embeddings,
        std::max(UINT64_C(8192), prefill_checked_add(needed, 511U) / 512U * 512U));
}

struct PagedPleAdmission {
    bool enabled;
    bool resident_reclaim;
    unsigned inflight_ios;
};

inline PagedPleAdmission resolve_paged_ple(const RequestedOptions& request) {
    const auto paged = request.environment.find(ple_paged_switch);
    const bool explicit_paging = paged != request.environment.end() && ple_paged_from(paged->second.c_str());
    const bool reclaim_required = env_is(request.environment, "STRIX_PLE_RECLAIMABLE", "1");
    const bool resident_reclaim = request.options.http_serve && reclaim_required;
    if (resident_reclaim && paged != request.environment.end() && !explicit_paging)
        throw std::invalid_argument("resident STRIX_PLE_RECLAIMABLE=1 requires STRIX_PLE_PAGED");
    const bool enabled = explicit_paging || resident_reclaim;
    if (enabled && (request.options.execution.mode != DecodeExecutionMode::eager ||
        request.options.planned_ple_io || request.options.rotary.mode() == RotaryMode::yarn ||
        (reclaim_required && !resident_reclaim)))
        throw std::invalid_argument("paged PLE requires native eager execution without planned I/O or CLI rolling reclaim");
    if (enabled && request.options.supplied_options.contains("--ple-max-inflight-ios")) {
        const auto limit = request.options.ple_max_inflight_ios;
        if (!limit || limit > ple_paged_max_readers)
            throw std::invalid_argument("paged --ple-max-inflight-ios must be between 1 and 64");
        return {enabled,resident_reclaim,static_cast<unsigned>(limit)};
    }
    return {enabled,resident_reclaim,enabled ? ple_paged_max_readers : 0U};
}

// The TURBO column keeps the pack beside the model only when the model description pins its content identity
// ([gates] turbo_decode_iu4_packs); an explicit request keeps its own pack.
inline bool qwen_decode_iu4_unpinned(const Options& o, const ModelContract& model) {
    const auto* row = o.product_profile.find("decode_iu4");
    if (!o.qwen_decode_iu4 || row == nullptr || qwen_entry_explicit(*row) || model.name != model_data::qwen4_35b_a3b::name)
        return false;
    return std::find(model.turbo_decode_iu4_packs.begin(), model.turbo_decode_iu4_packs.end(),
                     std::string_view(o.product_profile.decode_iu4_pack_identity)) == model.turbo_decode_iu4_packs.end();
}
inline EffectiveConfig resolve_prefill_effective_config(const RequestedOptions& request,
    const ModelContract& model, const gguf::FileInfo& info, const ModelManifest& manifest,
    std::string_view verified_content, const PrefillCapabilities& capabilities, const PrefillMemory& memory) {
    const auto paging = resolve_paged_ple(request);
    const bool page_ple = paging.enabled;
    if (request.options.rotary.mode() == RotaryMode::yarn && !request.options.baseline &&
        !env_is(request.environment, "STRIX_BASELINE", "1"))
        return resolve_yarn_config(request, model, info, manifest, verified_content, capabilities, memory);
    auto result = initialize_prefill_config(request, model.hidden_size);
    if (qwen_decode_iu4_unpinned(result.options, model)) {
        decline_qwen_decode_iu4(result.options, result.environment, "the pack beside the model (identity " +
            result.options.product_profile.decode_iu4_pack_identity + ") is not a qualified decode_iu4 pack of " +
            std::string(model.name) + " ([gates] turbo_decode_iu4_packs)");
        result.options.turbo = qwen_request_turbo_weights(request, result);
        result.options.product_profile.onfly = result.options.turbo;
        result.options.product_profile.decode_iu4_pack_identity.clear();
        validate_onfly_i4_routes(result.options);
    }
    if (result.options.qwen_decode_iu4 &&
        (model.name != model_data::qwen4_35b_a3b::name ||
         qwen::profile::q8_layout(result.options.product_profile) != q8_decode::Layout::native ||
         qwen_onfly_i4_reservation(manifest, result.options.turbo) == 0U)) {
        const auto* row = result.options.product_profile.find("decode_iu4");
        if (row == nullptr || qwen_entry_explicit(*row))
            throw std::invalid_argument("decode_iu4 requires Qwen4 with eligible native Q8_0 dense projections");
        // The TURBO column on another model / layout: decline and restore the request's own weight source.
        decline_qwen_decode_iu4(result.options, result.environment, "requires Qwen4 with eligible native Q8_0 dense "
                                                                    "projections");
        result.options.turbo = qwen_request_turbo_weights(request, result);
        result.options.product_profile.onfly = result.options.turbo;
        result.options.product_profile.decode_iu4_pack_identity.clear();
        validate_onfly_i4_routes(result.options);
    }
    result.options.ple_paged = page_ple;
    if (paging.resident_reclaim) result.environment[ple_paged_switch] = "1";
    if (request.environment.contains(ple_paged_switch) || paging.resident_reclaim)
        result.sources[ple_paged_switch] = OptionSource::explicit_value;
    result.options.ple_paged_inflight_ios = paging.inflight_ios;
    result.router_bf16_reservation = qwen_router_bf16_reservation(manifest, result.options.qwen_router_bf16);
    const auto exact_environment = [&](const char* name) -> const char* {
        const auto it = request.environment.find(name);
        return it == request.environment.end() ? nullptr : it->second.c_str();
    };
    result.options.ple_rolling_explicit_opt_in = !page_ple && env_is(request.environment,"STRIX_PLE_ROLLING","1") &&
        ple_mtp_lease_inactive_reason(exact_environment).empty() &&
        !env_is(request.environment,"STRIX_PLE_RECLAIMABLE","0");
    const bool wide_switch = strix::envcfg::parse_flag(exact_environment("STRIX_MTP_SERVE_WIDE"), true);
    result.options.qsa_mtp_pool_explicit_opt_in=env_is(request.environment,"STRIX_QSA_MTP_POOL","1");
    result.gsq_owner = qpf2k::has_gsq_gate(manifest);
    if (!env_is(result.environment, "STRIX_QPF2K_T16K", "1")) result.environment.erase("STRIX_QPF2K_T16K");
    if (!env_is(result.environment, "STRIX_QPF2K_T16K_SINGLE_PASS", "1")) result.environment.erase("STRIX_QPF2K_T16K_SINGLE_PASS");
    for (const auto& name : request.options.supplied_options) result.sources[name] = OptionSource::explicit_value;
    auto& o = result.options;
    const bool baseline = o.baseline || env_is(request.environment, "STRIX_BASELINE", "1");
    if (o.rotary.mode() == RotaryMode::native && o.supplied_options.contains("--rope-yarn") &&
        result.environment.contains("STRIX_QWEN_ROPE_YARN")) {
        result.suppressed.emplace_back("STRIX_QWEN_ROPE_YARN");
        result.environment["STRIX_QWEN_ROPE_YARN"] = "off";
        result.sources["STRIX_QWEN_ROPE_YARN"] = OptionSource::explicit_value;
    }
    const auto inject = [&](const qpf2k::Organization& policy) {
        (void)apply_prefill_organization(result, request.environment, policy, ~0U);
    };
    // Baseline disables the new policy and all controlled environment items;
    // argv organization/arithmetic still goes through the historical resolver.
    o.baseline = baseline;
    if (baseline) {
        if (o.rotary.mode() == RotaryMode::yarn) {
            o.suppressed_yarn_request = "--rope-yarn=" + std::to_string(o.rotary.factor());
            o.rotary = validate_qwen_rotary_request(0,o.context_explicit,o.context_tokens,true,o.native_positions);
        }
        if (result.environment.contains("STRIX_QWEN_ROPE_YARN")) {
            result.suppressed.emplace_back("STRIX_QWEN_ROPE_YARN");
            result.environment["STRIX_QWEN_ROPE_YARN"] = "off";
            result.sources["STRIX_QWEN_ROPE_YARN"] = OptionSource::baseline;
        }
        for (const auto& entry : qpf2k::defaults) {
            if (result.environment.contains(entry.name)) result.suppressed.emplace_back(entry.name);
            result.environment[entry.name] = "0";
            result.sources[entry.name] = OptionSource::baseline;
        }
        result.environment["STRIX_QPF2K_DEFAULTS"] = "0";
        result.sources["STRIX_QPF2K_DEFAULTS"] = OptionSource::baseline;
    }
    const bool capability_prompt = capability_prompt_candidate(o, model, info, manifest, verified_content,
        capabilities.a8_runtime);
    const bool single_session_mtp = single_session_mtp_route(o, request.environment, manifest, verified_content, capabilities,
        capability_prompt);
    const auto decline = [&](std::string reason) {
        // The default drafter bundle exists only on the automatic prompt route; the caller falls back to plain decode.
        // The HTTP server owns its prompt route (serve-prefill) and runs the bundle on it: it is not declined.
        if (o.mtp_native_bundle && o.mtp.enabled && !o.known_prefix_window && !o.http_serve)
            throw std::invalid_argument("automatic prompt route declined with the drafter bundle (" + reason + ")");
        result.reason = std::move(reason);
        if (o.teacher_prompt_route) {
            result.error = "teacher prompt route not admitted: " + result.reason;
            return result;
        }
        if (!baseline) inject(qpf2k::Organization{qpf2k::historical_items |
            (single_session_mtp ? qpf2k::bit(qpf2k::Item::dispatch_fuse) : 0U), ~0U});
        if (o.prefill_profile_deferred && !o.numerical_profile_explicit && capabilities.a8_runtime) o.numerical_profile = dense_a8_profile;
        const auto schedule = result.environment.find("STRIX_QPF2K_SCHED");
        const bool injected_gsq = qpf2k::has_gsq_gate(manifest) && schedule != result.environment.end() &&
            !request.environment.contains("STRIX_QPF2K_SCHED");
        apply_default_known_prefill_tails(o, injected_gsq || schedule == result.environment.end() ? "0" : schedule->second.c_str(),
            wide_switch);
        result.organization = resolve_optimization_profile(o, model, info, manifest, verified_content,
            capabilities.a8_runtime, request.permit_generation_defaults);
        auto validation_organization = result.organization;
        apply_numerical_profile(o, model, manifest, verified_content, capabilities.a8_runtime, validation_organization);
        if (!http_prefill_pending(o)) validate_effective_options(o, model);
        if (o.known_prefix_prefill_rows) {
            auto pool_options = o;
            if (const auto group = result.environment.find("STRIX_PROMPT_BATCH_ROWS"); group != result.environment.end()) {
                const auto rows = std::strtoull(group->second.c_str(), nullptr, 10);
                if (rows > known_prefill_max_rows || (rows && rows % 8U))
                    throw std::invalid_argument("STRIX_PROMPT_BATCH_ROWS must be a multiple of 8 up to " +
                        std::to_string(known_prefill_max_rows));
                if (rows > o.known_prefix_prefill_rows) {
                    // The group owner coexists with the original main owner.
                    pool_options.known_prefix_tail_rows.push_back(o.known_prefix_prefill_rows);
                    pool_options.known_prefix_prefill_rows = static_cast<std::uint32_t>(rows);
                }
            }
            const auto pools = prefill_native_pools(pool_options, model);
            result.host_compilation.insert(pools.bytes.begin(), pools.bytes.end());
            result.host_compilation["native_host_bytes"] = pools.host;
            result.host_compilation["native_device_bytes"] = pools.device;
            result.host_compilation["native_gtt_bytes"] = prefill_checked_add(pools.device, pools.mapped);
            if (o.known_prefill_host_headroom < prefill_checked_add(pools.host, pools.device))
                result.error = "known prefill native pools exceed --known-prefix-host-headroom-bytes; required " +
                    std::to_string(prefill_checked_add(pools.host, pools.device));
        }
        if (result.reason == "prompt-exceeds-model-context")
            result.error = "Qwen auto-prefill declined: prompt-exceeds-model-context (prompt + generation exceeds " +
                std::to_string(model.max_position_embeddings) + ")";
        else if (!o.known_prefix_window && o.tokens.size() > o.context_tokens)
            result.error = "Qwen auto-prefill declined: " + result.reason + "; prompt has " + std::to_string(o.tokens.size()) +
                " tokens, exceeding serial prefill context " + std::to_string(o.context_tokens) + "; cannot use serial prefill";
        if (o.mtp.enabled)
            result.ple_reclaim_credit = prefill_reclaim_credit(o, model, manifest, result.environment,
                memory.ple_reclaim_page, &result.ple_rolling_h, &result.ple_rolling_bound, &result.ple_rolling_cap);
        return result;
    };
    if ((o.product_profile.moe_expansion.active() && !o.mtp.enabled && !o.known_prefix_window) || serial_moe_http(o))
        return decline("serial-moe-target");
    if (baseline) return decline("baseline");
    if (ctx_exact_memory_enabled(exact_environment,"STRIX_QSA_SCORE_RING"))
        (void)qsa_score_ring_rows_override(exact_environment("STRIX_QSA_SCORE_RING_ROWS"));
    // A drafter bundle found beside the model keeps the automatic prompt route: it adds exact MTP decode to it.
    const bool bundle_default = o.mtp_native_bundle && !o.route_owned_beyond_mtp;
    const bool graph_prompt = request.lockstep && !o.mtp.enabled && o.execution.mode == DecodeExecutionMode::graph &&
        o.graph_budget_only && o.residency == HipModelResidencyMode::resident_copy && capability_prompt &&
        model.name == model_data::qwen4_35b_a3b::name;
    if ((o.route_owned && !bundle_default && !graph_prompt) || o.any_low_level_flag || o.known_prefix_window || o.prompt_lookup || o.http_serve ||
        o.prefix_cache_roundtrip || !o.serving_prefix_files.empty() || ((o.mtp.supplied || o.mtp.enabled) && !bundle_default) ||
        !o.mtp.cohort.empty() || (o.teacher_forced_score && !o.teacher_prompt_route) ||
        !o.raw_recording_path.empty() || !o.validation_final_state_path.empty()) return decline("explicit-route");
    if (o.teacher_prompt_route && (env_is(request.environment, "STRIX_SERVE_PREFILL", "0") ||
        env_is(request.environment, "STRIX_SERVE_ROUTE", "0"))) return decline("served-prompt-route-disabled");
    if (explicit_execution_control(request.environment)) return decline("explicit-diagnostic-or-execution-control");
    if (!automatic_prompt_route_disabled(o, request.environment).empty()) return decline("feature-disabled");
    if (o.tokens.size() < 16U || !o.generate_tokens) return decline("prompt-not-eligible");
    if (!qualified_checkpoint_content(manifest, verified_content) && !capability_prompt)
        return decline("checkpoint-content-not-qualified");
    if (!capabilities.target_qualified) return decline("target-not-qualified");
    if (!automatic_prefill_runtime_admitted(o, info, capabilities.a8_runtime))
        return decline("a8-runtime-not-built");
    if (!o.context_explicit && (o.tokens.size() > model.max_position_embeddings ||
        o.generate_tokens > model.max_position_embeddings - static_cast<std::uint64_t>(o.tokens.size())))
        return decline("prompt-exceeds-model-context");
    if (!memory.available || !memory.gtt_limit || !memory.gtt_used || !memory.estimate)
        return decline("memory-observation-unavailable");
    const auto call_costs = load_prompt_call_costs(request.environment, !o.teacher_prompt_route);
    auto candidate = o;
    if (graph_prompt) {
        o.execution.validate(true, o.prefix_cache_roundtrip);
        // Keep the graph's resolved KV and weight policies. Only the prompt
        // uses the ordinary eager D1 owner, including its serial suffix.
        candidate.execution = {};
        candidate.route_owned = candidate.route_owned_beyond_mtp = candidate.route_owned_beyond_serve = false;
        candidate.graph_budget_only = false;
    }
    auto organization = resolve_optimization_profile(candidate, model, info, manifest, verified_content,
        capabilities.a8_runtime, false, graph_prompt);
    if (!organization.automatic_applied) return decline(organization.reason);
    if (capability_prompt && !capability_prompt_resolved(candidate)) return decline("capability-prompt-not-applied");
    // SCHED bit 256 (prompt packet) changes prompt bits: on the exact prompt arithmetic the run is refused here, never
    // declined to the serial prefill (the option check inside the candidate loop would only decline it).
    if (const auto sched = request.environment.find("STRIX_QPF2K_SCHED"); sched != request.environment.end() &&
        (std::strtoul(sched->second.c_str(), nullptr, 0) & known_prefill_sched_packet_bit) != 0UL &&
        numerical_profile_pair(candidate).fast_components == 0U) {
        auto refused = decline("prompt-packet-on-exact-arithmetic");
        refused.error = "STRIX_QPF2K_SCHED bit 256 (prompt packet) changes prompt bits; it is refused on the exact prompt "
            "arithmetic (use --profile fast or turbo, or drop bit 256)";
        return refused;
    }
    try {
        // An explicit scoring context sizes the owner as in serving. With no context override, use the
        // single-request owner; either way use the same tiled arithmetic and retain the actual tile in the receipt.
        PromptRouteShape shape{candidate.tokens.size()};
        if (candidate.teacher_prompt_route) {
            if (candidate.context_explicit) shape.prompt_rows = std::min(candidate.context_tokens, model.max_position_embeddings);
            shape.t16k_allowed = !env_is(request.environment, "STRIX_SERVE_T16K", "0");
        }
        const auto route = resolve_prompt_route(candidate, request.environment, capabilities, shape, call_costs);
        const bool explicit_t16k = route.t16k_policy_source == OptionSource::explicit_value;
        result.t16k_policy_source = route.t16k_policy_source;
        result.arithmetic_fallback = route.arithmetic_fallback;
        if (!o.context_explicit) {
            candidate.context_tokens = prompt_context_capacity(model, o.tokens.size(), o.generate_tokens);
            candidate.unqualified_context = candidate.context_tokens != 8192U;
        }
        constexpr std::uint64_t mib = 1024U * 1024U, gib = 1024U * mib;
        const auto uma = std::min(memory.uma_policy.ceiling_bytes, *memory.available) / mib * mib;
        const auto scale = [&](std::uint64_t ceiling) {
            return (uma / mib * ceiling * (gib / mib) / (memory.uma_policy.reference_bytes / mib)) * mib;
        };
        candidate.known_prefill_workspace_budget = candidate.teacher_prompt_route ? uma : scale(8U);
        candidate.known_prefill_metadata_budget = scale(1U);
        candidate.known_prefill_uma_budget = uma;
        candidate.known_prefill_host_headroom = std::max(gib, scale(4U));
        const auto primary_rows = candidate.known_prefix_prefill_rows;
        const auto primary = candidate;
        const auto arithmetic_fallback = result.arithmetic_fallback;
        auto trials = route.faster_calls;
        const auto add_trial = [&](std::uint32_t rows) {
            if (std::find(trials.begin(), trials.end(), rows) == trials.end()) trials.push_back(rows);
        };
        add_trial(primary_rows);
        if (primary_rows == 16384U) add_trial(8192U);
        if (4096U < primary_rows) add_trial(4096U);
        // The small fallback uses fewer tail owners than the measured T2048 trial.
        if (2048U < primary_rows) trials.push_back(2048U);
        std::string failed_reason = "insufficient-memory";
        for (std::size_t trial = 0; trial < trials.size(); ++trial) {
            const auto rows = trials[trial];
            const bool measured = trial < route.faster_calls.size();
            const bool wide_owner = rows >= 16384U;
            candidate = primary;
            result.arithmetic_fallback = arithmetic_fallback;
            candidate.known_prefix_prefill_rows = rows;
            if (rows == 2048U && rows != primary_rows && !measured && !candidate.teacher_prompt_route) {
                candidate.known_prefix_tail_rows = {256U,16U};
                candidate.known_prefix_ladder_tail_rows = candidate.known_prefix_tail_rows;
            }
            try {
                apply_default_known_prefill_tails(candidate, result.environment.contains("STRIX_QPF2K_SCHED") ?
                    result.environment.at("STRIX_QPF2K_SCHED").c_str() : "14", wide_switch);
                if (wide_owner) {
                    // Compile under the UMA ceiling, then replace these sizing
                    // bounds with the actual main+tail requirements below.
                    candidate.known_prefill_workspace_budget = uma;
                    candidate.known_prefill_metadata_budget = uma;
                    const auto pools = prefill_native_pools(candidate, model);
                    candidate.known_prefill_host_headroom = prefill_checked_add(pools.host, pools.device);
                }
                if (!wide_owner) {
                    const auto pools = prefill_native_pools(candidate, model);
                    candidate.known_prefill_host_headroom = std::max(candidate.known_prefill_host_headroom,
                        prefill_checked_add(pools.host, pools.device));
                }
                validate_known_prefill_options(candidate);
                validate_numerical_profile_cli(candidate);
                validate_prefill_numerical_profile_cli(candidate);
                validate_effective_options(candidate, model);
                auto validation_organization = organization;
                apply_numerical_profile(candidate, model, manifest, verified_content, capabilities.a8_runtime, validation_organization);
                PrefillRequirements required;
                try { required = memory.estimate(candidate); }
                catch (const std::exception&) {
                    if (!candidate.prefill_profile_automatic) throw;
                    candidate.prefill_numerical_profile.reset();
                    candidate.prefill_profile_automatic = false;
                    result.arithmetic_fallback = "fp16-plan-not-admitted";
                    validate_prefill_numerical_profile_cli(candidate);
                    required = memory.estimate(candidate);
                }
                settle_known_prefill_prompt_ladder(candidate);
                const auto add = prefill_checked_add;
                if (graph_prompt) {
                    const auto extra = lockstep_graph_growth(o.execution, required.serial_scratch);
                    required.runtime_payload = add(required.runtime_payload, extra);
                    required.device_base = add(required.device_base, extra);
                    required.organization["lockstep_graph_peak_bytes"] = lockstep_graph_peak(o.execution);
                    required.organization["lockstep_graph_growth_bytes"] = extra;
                }
                std::uint64_t native_gtt = 0;
                if (wide_owner) {
                    candidate.known_prefill_workspace_budget = add(required.workspace, required.tails);
                    candidate.known_prefill_metadata_budget = required.metadata;
                    const auto pools = prefill_native_pools(candidate, model);
                    native_gtt = add(pools.device, pools.mapped);
                    required.organization.insert(pools.bytes.begin(), pools.bytes.end());
                    required.organization["native_host_bytes"] = pools.host;
                    required.organization["native_device_bytes"] = pools.device;
                    required.organization["native_gtt_bytes"] = native_gtt;
                    required.organization["prefill_workspace_with_tails_bytes"] = candidate.known_prefill_workspace_budget;
                    required.organization["prefill_metadata_copies_bytes"] = required.metadata;
                }
                if (!wide_owner) {
                    const auto pools = prefill_native_pools(candidate, model);
                    native_gtt = add(pools.device, pools.mapped);
                    candidate.known_prefill_host_headroom = std::max(candidate.known_prefill_host_headroom, add(pools.host, pools.device));
                    required.organization.insert(pools.bytes.begin(), pools.bytes.end());
                    required.organization["native_host_bytes"] = pools.host;
                    required.organization["native_device_bytes"] = pools.device;
                    required.organization["native_gtt_bytes"] = native_gtt;
                }
                // Tail admission can add or withdraw a wide verifier, which changes PLE eligibility.
                std::uint64_t rolling_h = 0, rolling_bound = 0, rolling_cap = 0;
                const auto credit = prefill_reclaim_credit(candidate, model, manifest, request.environment,
                    memory.ple_reclaim_page, &rolling_h, &rolling_bound, &rolling_cap);
                auto live = UmaOwnerInventory{};
                live.reservation_upper_bound_bytes = add(required.model_backing - std::min(required.model_backing, credit),
                    add(required.state_d1, required.serial_scratch));
                const auto rolling_owner = prefill_rolling_owner_bytes(candidate,model,manifest,
                    request.environment,memory.ple_reclaim_page);
                const auto growth = add(rolling_owner, add(required.workspace,
                    add(required.metadata, add(required.tails, candidate.known_prefill_host_headroom))));
                if (!required.workspace || !required.metadata || add(required.workspace, required.tails) > candidate.known_prefill_workspace_budget ||
                    required.metadata > candidate.known_prefill_metadata_budget || *memory.gtt_used > *memory.gtt_limit ||
                    add(required.device_base, add(add(required.workspace, required.tails), native_gtt)) > *memory.gtt_limit - *memory.gtt_used)
                    throw std::runtime_error("insufficient-memory");
                if (add(add(live.reservation_upper_bound_bytes, growth), required.runtime_payload) > uma)
                    throw std::runtime_error("insufficient-memory");
                (void)plan_uma_reservation_growth(live, growth, required.runtime_payload, {uma, uma});
                // Optional image, funded last: the HC prefill weight cache takes only what the required reservations
                // above left on both the device and the UMA budget, so this tile's admission (and the T16384 -> T8192
                // fallback) does not depend on it. The launcher still checks the device's own free report.
                result.hc_weight_cache = hc_weight_cache_plan_grant(model,
                    *memory.gtt_limit - *memory.gtt_used -
                        add(required.device_base, add(add(required.workspace, required.tails), native_gtt)),
                    uma - add(add(live.reservation_upper_bound_bytes, growth), required.runtime_payload), *memory.available);
                result.ple_reclaim_credit = credit;
                result.ple_rolling_h = rolling_h;
                result.ple_rolling_bound = rolling_bound;
                result.ple_rolling_cap = rolling_cap;
                result.host_compilation = required.organization;
                for (const char* name : {"--known-prefix-window", "--known-prefix-full-rows", "--known-prefix-expert-union",
                        "--known-window-router-rows", "--known-prefix-prefill-rows", "--known-prefix-output-policy",
                        "--known-prefix-workspace-budget-bytes", "--known-prefix-host-metadata-budget-bytes",
                        "--known-prefix-uma-budget-bytes", "--known-prefix-host-headroom-bytes"})
                    result.sources[name] = OptionSource::automatic;
                for (const char* name : {"--parallel-hyper-mix", "--staged-hyper-projections",
                        "--fused-staged-hyper-mix", "--typed-fused-hyper-projections", "--prefetch-typed-hyper-rows",
                        "--prefetch-q8-hyper-output", "--lane-chain-hyper-output", "--prefetch-q8-qsa-input",
                        "--parallel-moe-router", "--wave-moe-router-topk", "--virtual-q8-gdn-input",
                        "--prefetch-q8-gdn-input", "--virtual-q8-gdn-output", "--deferred-moe-status",
                        "--prefetch-q8-shared-expert", "--q4k-a8g32-gate-up", "--grouped-exact-q51-down",
                        "--virtual-q8-lm-head", "--q51-slot-parallel-down", "--batched-moe-activation",
                        "--wave8-q8-gdn-input", "--wave8-q8-gdn-output", "--prefetch-q8-lm-head", "--wave8-q8-lm-head",
                        "--wave8-q8-qsa-output"})
                    result.sources[name] = OptionSource::automatic;
                if (!o.context_explicit) {
                    result.sources["--context"] = OptionSource::automatic;
                    if (candidate.unqualified_context) result.sources["--unqualified-context"] = OptionSource::automatic;
                }
                if (!o.numerical_profile_explicit) result.sources["--numerical-profile"] = OptionSource::automatic;
                if (candidate.prefill_profile_automatic) result.sources["--prefill-numerical-profile"] = OptionSource::automatic;
                if (rows == 2048U && rows != primary_rows && !measured)
                    result.sources["--known-prefix-tail-rows"] = OptionSource::automatic;
                if (graph_prompt) {
                    result.graph_decode.emplace(std::move(o));
                    result.graph_decode->context_tokens = candidate.context_tokens;
                    result.graph_decode->unqualified_context = candidate.unqualified_context;
                }
                result.options = std::move(candidate);
                result.organization = std::move(organization);
                if (measured) {
                    result.reason = "measured-prefill-call-cost";
                    result.t16k_policy_source.reset();
                } else result.reason = rows == 16384U ? (explicit_t16k ? "opt-in-t16k" : "automatic-t16k") : "qualified-prompt";
                result.admitted = true;
                inject(qpf2k::admitted_organization(qpf2k::PrefillOwner::single_request));
                return result;
            } catch (const std::overflow_error&) { throw; }
              catch (const KnownPrefillBudgetExceeded&) { failed_reason = "insufficient-memory"; }
              catch (const std::runtime_error&) { failed_reason = "insufficient-memory"; }
              catch (const std::exception& error) {
                  failed_reason = "candidate-not-admitted";
                  if (bundle_default || o.teacher_prompt_route || graph_prompt) failed_reason += std::string(": ") + error.what();
              }
            if (!result.tile_fallback.empty()) result.tile_fallback += ',';
            result.tile_fallback += "T" + std::to_string(rows) + ':' + failed_reason;
        }
        return decline(failed_reason);
    } catch (const std::overflow_error&) { return decline("memory-overflow"); }
      catch (const std::runtime_error&) { return decline("insufficient-memory"); }
      catch (const std::exception& error) {
          return decline(bundle_default || o.teacher_prompt_route || graph_prompt ? std::string("candidate-not-admitted: ") + error.what()
                                                                 : "candidate-not-admitted");
      }
    return result;
}
// Single admission registry: flip a serving entry only after its native exactness gate passes.
struct SessionRouteQualification { std::string_view route; bool gpu_qualified; };
inline constexpr SessionRouteQualification session_route_qualifications[] = {
    {"http-target", false}, {"http-mtp-fixed", false},
    {"http-mtp-batch", false}
};
inline std::string_view session_serving_route(const Options& o) {
    return !o.mtp.enabled ? "http-target" : o.http_batch > 1 ? "http-mtp-batch" : "http-mtp-fixed";
}
inline bool session_route_gpu_qualified(std::string_view route) {
    for (const auto& entry : session_route_qualifications)
        if (entry.route == route) return entry.gpu_qualified;
    return false;
}
// Session policy is independent of prompt auto-prefill admission. Never changes a route.
inline void resolve_legacy_session_defaults(Options& o, const ModelContract& model,
    const Environment& env, std::optional<std::uint64_t> available) {
    o.session_tiled_suffix_requested = o.session_tiled_suffix;
    o.session_mtp_fixed_requested = o.session_mtp_fixed;
    o.session_modes_suppression.clear();
    if (o.baseline || env_is(env,"STRIX_BASELINE","1")) o.session_modes_suppression="baseline";
    else if (const auto it=env.find("STRIX_QPF2K_DEFAULTS"); it!=env.end() && !it->second.empty() && it->second[0]=='0')
        o.session_modes_suppression="STRIX_QPF2K_DEFAULTS=0";
    if (!o.session_modes_suppression.empty()) {
        o.session_tiled_suffix=false;
        o.session_mtp_fixed=false;
    }
    constexpr std::uint64_t gib = UINT64_C(1) << 30;
    const auto supplied = [&](const char* flag) { return o.supplied_options.contains(flag); };
    if (!supplied("--session-cache") && env.contains("STRIX_SESSION_CACHE"))
        o.session_cache = !env_is(env, "STRIX_SESSION_CACHE", "0");
    if (!supplied("--session-disk") && env.contains("STRIX_SESSION_DISK"))
        o.session_disk = !env_is(env, "STRIX_SESSION_DISK", "0");
    if (!supplied("--session-ram-bytes")) o.session_ram_bytes = available ? std::min(8*gib, *available/10) : 0;
    if (!supplied("--session-max-parked")) o.session_max_parked = 8;
    if (o.session_dir.empty()) {
        if (env.contains("XDG_CACHE_HOME") && !env.at("XDG_CACHE_HOME").empty())
            o.session_dir = (std::filesystem::path(env.at("XDG_CACHE_HOME"))/"strix-engine/sessions").string();
        else if (env.contains("HOME") && !env.at("HOME").empty())
            o.session_dir = (std::filesystem::path(env.at("HOME"))/".cache/strix-engine/sessions").string();
    }
    o.session_management_requested = false;
    const auto off = [&](std::string reason) { o.session_cache = false; o.session_disk = false; o.session_off_reason = reason; };
    if (o.baseline || env_is(env,"STRIX_BASELINE","1")) return off("baseline");
    if (!o.session_modes_suppression.empty()) return off(o.session_modes_suppression);
    if (!o.session_cache) return off("disabled");
    if (!o.http_serve) return off("cli-save-load-explicit");
    // Explicit qualification instrumentation may exercise a draft without admitting production.
    const bool qualification = supplied("--session-mtp-fixed") && supplied("--session-tiled-suffix");
    if (!qualification && !session_route_gpu_qualified(session_serving_route(o)))
        return off("route not yet GPU-qualified: " + std::string(session_serving_route(o)));
    if (o.http_batch > 1) return off("http-batch-requires-ordinary-scheduler");
    // HTTP checkpoint ownership currently exists only on the fixed-MTP bridge.
    if (!o.mtp.enabled || !o.mtp.draft_chain ||
        !o.mtp.draft_vocab.empty() || o.mtp.draft_context_vocab || o.mtp.draft_q4 || o.mtp.sample_temperature > 0 ||
        !o.mtp.cohort.empty() || !o.mtp.copy_wide_rows.empty() || o.mtp.ngram_draft ||
        o.mtp.sample_repeats != 1 || o.mtp.metadata_only || !o.mtp.golden_dump.empty() ||
        !o.known_prefix_window || !o.known_prefix_full_rows || o.known_prefix_prefill_rows < 1024 ||
        (o.prefix_cache_block_rows && o.prefix_cache_block_rows < 1024) || o.prompt_lookup ||
        o.prefix_cache_roundtrip || o.gpu_greedy_token || o.teacher_forced_score || o.gdn_islands ||
        !o.raw_recording_path.empty() || !o.validation_final_state_path.empty() || !o.prefix_cache_then_prompts.empty() ||
        !o.generate_tokens || o.execution.mode != DecodeExecutionMode::eager ||
        o.execution.integer_head != DecodeIntegerHead::none || prefix_state_cache_requested(o) || o.rtx_state_import ||
        !o.session_save.empty() || !o.session_load.empty() || (o.session_live_control && !qualification)) return off("route-not-qualified");
    if (!available) return off("memory-observation-unavailable");
    std::uint64_t checkpoint = 0;
    try {
        SerialSessionStateLayoutRequest req; req.context_tokens=o.context_tokens; req.recurrent_storage=o.gdn_recurrent_storage;
        const auto layout=build_serial_session_state_layout(model,req);
        checkpoint=prefill_checked_add(layout.device_total_bytes,layout.host_total_bytes);
        // Predictor KV, held hidden row, frontier and envelope/lineage allowance.
        checkpoint=prefill_checked_add(checkpoint,prefill_checked_add(16U<<20,
            o.context_tokens*(model.mtp_full_attention_layers*model.kv_heads*model.head_dim*4U+16U)));
        if (checkpoint > UINT64_MAX/5 || checkpoint*5 > o.session_ram_bytes || checkpoint*5 > *available ||
            !o.session_max_parked) return off("insufficient-memory");
    } catch (const std::exception&) { return off("memory-estimate-failed"); }
    o.session_management_requested = true;
    o.session_mtp_fixed = true;
    if (!o.session_disk) { o.session_disk_off_reason="disabled"; return; }
    // The probe is operational only; it does not read or publish a checkpoint.
    try {
        if (o.session_dir.empty()) throw std::runtime_error("no cache home");
        std::filesystem::create_directories(o.session_dir);
        const auto free=std::filesystem::space(o.session_dir).available;
        if (!supplied("--session-disk-bytes")) o.session_disk_bytes=std::min(64*gib,free/4);
        if (free < checkpoint*2 || o.session_disk_bytes < checkpoint) throw std::runtime_error("space");
        const auto probe=std::filesystem::path(o.session_dir)/(".write-probe-"+
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        { std::ofstream file(probe,std::ios::binary); if (!file) throw std::runtime_error("writable"); }
        std::filesystem::remove(probe);
    } catch (const std::exception&) { o.session_disk=false; o.session_disk_off_reason="directory-unavailable-or-insufficient-space"; }
}
inline constexpr SessionRouteQualification prefix_auto_route_qualifications[] = {
    {"http-target", false}, {"http-mtp-fixed", false}, {"http-mtp-batch", false}
};
inline const char* prefix_batch_cert_mode_name(const Options& o) {
    const auto mode=o.prefix_cache_contract?prefix_batch_cert_execution_mode(o):o.prefix_batch_cert;
    return mode==1?"l0":mode==2?"capture":"l1";
}
inline bool prefix_batch_cert_active(const Options& o) {
    const auto mode=o.prefix_cache_contract?prefix_batch_cert_execution_mode(o):o.prefix_batch_cert;
    return mode && !o.baseline && ordinary_http_batch_slots(o) &&
        o.prefix_cache && o.prefix_cache_host_bytes;
}
// In-flight joining follows the prefix cache's own enablement: it is on by
// default wherever the cache is on, and armed only where concurrent producers
// and joiners share a strict-L0 certified batch route. A single-slot route has
// no concurrent producer, so the policy is inert there. It never widens the
// cache's qualified route set.
struct PrefixInflightState {
    bool requested=false, effective=false;
    std::string source, reason;
};
inline PrefixInflightState prefix_cache_inflight_state(const Options& o) {
    PrefixInflightState s{o.prefix_cache_inflight,false,o.prefix_cache_inflight_source,"armed"};
    if(o.baseline) s.reason="baseline";
    else if(!o.prefix_cache) s.reason="prefix-cache-off";
    else if(!o.prefix_cache_inflight) s.reason="off-switch";
    else if(!ordinary_http_batch_slots(o)) s.reason="single-slot-route";
    else if(!o.prefix_cache_host_bytes) s.reason="prefix-cache-inactive";
    else if(prefix_batch_cert_execution_mode(o)!=1) s.reason="batch-cert-not-strict-l0";
    else s.effective=true;
    return s;
}
inline void prefix_inflight_json(serve::Json& out,const Options& o) {
    const auto state=prefix_cache_inflight_state(o);
    out.set("inflight",serve::Json(state.effective));
    out.set("inflight_requested",serve::Json(state.requested));
    out.set("inflight_source",serve::Json(state.source));
    out.set("inflight_reason",serve::Json(state.reason));
    out.set("inflight_policy",serve::Json("strict-l0; matching-cold-full-t; ordinary-admission-only"));
}
inline void prefix_cache_capabilities(serve::Json& out,const Options& o) {
    if(o.baseline || !o.prefix_cache || !o.prefix_cache_host_bytes) return;
    serve::Json cache=serve::Json::object();
    const bool disk=o.prefix_cache_disk && !o.prefix_cache_dir.empty();
    cache.set("certified_disk",serve::Json(disk));
    cache.set("durable",serve::Json(disk && o.prefix_cache_durable));
    prefix_inflight_json(cache,o);
    out.set("prefix_cache",std::move(cache));
}
inline void prefix_batch_cert_capabilities(serve::Json& out, const Options& o) {
    if (!prefix_batch_cert_active(o)) return;
    serve::Json cert=serve::Json::object();
    cert.set("mode",serve::Json(prefix_batch_cert_mode_name(o)));
    cert.set("experimental",serve::Json(true));
    cert.set("l1_qualified",serve::Json(false));
    cert.set("automatic_qualified",serve::Json(false));
    cert.set("inflight",serve::Json(prefix_cache_inflight_state(o).effective));
    out.set("prefix_batch_certification",std::move(cert));
}
// Separate from cache-budget admission: Round 1 permits strict L0 restores only.
inline constexpr SessionRouteQualification prefix_batch_cert_route_qualifications[] = {
    {"http-mtp-batch-certified-l1", false}
};
inline void resolve_legacy_prefix_defaults(Options& o, const ModelContract& model,
    const Environment& env, std::optional<std::uint64_t> available,
    std::span<const SessionRouteQualification> qualifications = prefix_auto_route_qualifications) {
    const auto supplied = [&](const char* flag) { return o.supplied_options.contains(flag); };
    apply_prefix_cache_environment(o, [&](const char* name) -> std::optional<std::string_view> {
        const auto it = env.find(name);
        if (it != env.end()) return it->second;
        return std::nullopt;
    });
    const auto off = [&](const char* reason) {
        o.prefix_cache_source = "off"; o.prefix_cache_reason = reason;
    };
    if (!o.prefix_cache) return off("disabled");
    if (o.baseline) return off("baseline");
    if (supplied("--prefix-cache-host-bytes") || o.prefix_cache_host_bytes) {
        o.prefix_cache_source="explicit"; o.prefix_cache_reason="explicit-budget"; return;
    }
    if (!o.http_serve) return off("not-serving");
    if (o.session_management_requested) return off("sessions-admitted");
    // Reuse exactly the existing acceptance predicate; do not add a numerical route.
    auto probe = o; probe.prefix_cache_host_bytes=1;
    try { validate_prefix_state_cache(probe); } catch (const std::exception&) { return off("route-not-accepted"); }
    const auto route = session_serving_route(o);
    bool qualified = false;
    for (const auto& entry : qualifications) if (entry.route == route) qualified = entry.gpu_qualified;
    if (!qualified) {
        o.prefix_cache_source="off";
        o.prefix_cache_reason="automatic budget not yet GPU-qualified: " + std::string(route);
        return;
    }
    // TODO(R3): before qualifying a production route, re-observe after weight residency
    // and lane plans; fit prefix retained bytes AND capture peaks in the shared UMA
    // reservation, reserving host headroom. This pre-residency estimate is test-only.
    if (!available) return off("memory-observation-unavailable");
    auto budget = std::min(UINT64_C(4)<<30, *available/16);
    budget -= budget % 4096;
    try {
        SerialSessionStateLayoutRequest req; req.context_tokens=o.context_tokens; req.recurrent_storage=o.gdn_recurrent_storage;
        const auto layout=build_serial_session_state_layout(model,req);
        auto checkpoint=prefill_checked_add(layout.device_total_bytes,layout.host_total_bytes);
        if (o.mtp.enabled) checkpoint=prefill_checked_add(checkpoint,
            prefill_checked_add(16U<<20,o.context_tokens*(model.mtp_full_attention_layers*model.kv_heads*model.head_dim*4U+model.indexer_head_dim*2U+16U)));
        if (!budget || checkpoint>budget) return off("checkpoint-does-not-fit");
    } catch (const std::exception&) { return off("memory-estimate-failed"); }
    o.prefix_cache_host_bytes=budget; o.prefix_cache_source="auto"; o.prefix_cache_reason="fitted-host-budget";
}
inline constexpr std::uint64_t serve_prefill_pressure_headroom = UINT64_C(1) << 30;

inline bool try_serve_prefill_context(EffectiveConfig& result, const ModelContract& model,
    std::string_view content, const PrefillCapabilities& capabilities, const PrefillMemory& memory,
    const Environment& requested, const gguf::FileInfo& info, const ModelManifest& manifest,
    std::uint64_t context, std::string& outcome, std::span<const prefill::MeasuredCallCost> call_costs,
    bool host_pressure = false) {
    constexpr std::uint64_t gib = UINT64_C(1) << 30U;
    auto& o = result.options;
    std::string attempts;
    // Why the single-request decode profile was not adopted (last tile tried); named in a declined notice so
    // the user is not sent to low-level organization flags when one switch would do (issue 758).
    std::string adoption_declined;
    // The shared route rule, asked for the largest request this context admits. Serving adds its own
    // constraints: the resolved decode arithmetic stays, every resident slot must still fit beside a
    // wide owner, and STRIX_SERVE_T16K=0 / STRIX_SERVE_ROUTE=0 keep the earlier owner / arithmetic.
    PromptRouteShape shape;
    shape.prompt_rows = std::min(context, model.max_position_embeddings);
    shape.keep_decode_profile = true;
    shape.t16k_allowed = !env_is(requested,"STRIX_SERVE_T16K","0");
    const bool shared_route = !env_is(requested,"STRIX_SERVE_ROUTE","0");
    std::string arithmetic = "arithmetic preserved";
    const auto route = [&] {
        auto probe = o;
        probe.context_tokens = context;
        return resolve_prompt_route(probe, requested, capabilities, shape, call_costs);
    }();
    auto trials = route.faster_calls;
    const auto add_trial = [&](std::uint32_t rows) {
        if (route.tile_limit.allows(rows) && std::find(trials.begin(), trials.end(), rows) == trials.end())
            trials.push_back(rows);
    };
    if (shared_route && route.primary_rows == 16384U) add_trial(16384U);
    else if (shared_route && shape.prompt_rows >= 16384U) attempts += "T16384:" + route.t16k_declined + "; ";
    for (const auto rows : prompt_route_ladder) add_trial(rows);
    for (std::size_t trial = 0; trial < trials.size(); ++trial) {
        const auto rows = trials[trial];
        const bool measured = trial < route.faster_calls.size();
        const bool wide_owner = rows >= 16384U;
        if (rows > context || rows > model.max_position_embeddings) {
            attempts += "T" + std::to_string(rows) + ":context; "; continue;
        }
        auto candidate = o;
        candidate.context_tokens = context;
        candidate.serve_prefill_host_pressure = host_pressure;
        if (!o.context_explicit && context != 8192U) candidate.unqualified_context = true;
        std::string fp16_declined, decode_declined;
        bool decode_adopted = false, governed_mtp_exclusion = false;
        auto adopted_organization = result.organization;
        if (shared_route) {
            // A governed MTP owner (explicit sidecar) takes the automatic arithmetic without the fast prefill
            // options its gates have not passed: the exclusion verified bundles already take. The off switch
            // STRIX_SERVE_FP16_MTP=0 is read before any validation, so it never depends on the option mask.
            const auto governed_mtp = [](const Options& c) { return c.mtp.enabled && !c.mtp_native_bundle; };
            const bool governed_fp16 = !env_is(requested,"STRIX_SERVE_FP16_MTP","0");
            const auto validate_automatic_prefill = [&](Options& c) {
                try { validate_prefill_numerical_profile_cli(c); }
                catch (const std::exception&) {
                    if (!governed_mtp(c)) throw;
                    const auto excluded = governed_mtp_prefill_exclusion(result.prefill_option_mask);
                    auto governed = c;
                    governed.prefill_disabled |= excluded;
                    governed.resolved_prefill_option_mask = normalize_prefill_options(result.prefill_option_mask & ~excluded);
                    bool admitted = true;
                    try { validate_prefill_numerical_profile_cli(governed); }
                    catch (const std::exception&) { admitted = false; }
                    if (!admitted) throw; // the first refusal is the reported reason
                    c = std::move(governed);
                    governed_mtp_exclusion = true;
                }
            };
            // A server that owns no decode arithmetic takes the single-request decode profile through the same
            // rule; an explicit profile, low-level flags or a non-automatic organization keep the resolved one.
            if (!candidate.numerical_profile_explicit && candidate.numerical_profile != dense_a8_profile &&
                !candidate.prefill_numerical_profile && !candidate.any_low_level_flag) {
                try {
                    auto adopted = candidate;
                    auto organization = resolve_optimization_profile(adopted,model,info,manifest,content,
                        capabilities.a8_runtime,false);
                    if (!organization.automatic_applied) throw std::runtime_error(organization.reason);
                    auto single = shape;
                    single.keep_decode_profile = false;
                    (void)resolve_prompt_route(adopted,requested,capabilities,single);
                    validate_numerical_profile_cli(adopted);
                    // The combined decode/prefill candidate is validated with the governed exclusions applied.
                    if (adopted.prefill_profile_automatic) {
                        if (governed_mtp(adopted) && !governed_fp16) throw std::runtime_error("STRIX_SERVE_FP16_MTP=0");
                        validate_automatic_prefill(adopted);
                    }
                    auto validation = organization;
                    apply_numerical_profile(adopted,model,manifest,content,capabilities.a8_runtime,validation);
                    candidate = std::move(adopted);
                    adopted_organization = std::move(organization);
                    decode_adopted = true;
                } catch (const std::exception& error) {
                    decode_declined = error.what(); governed_mtp_exclusion = false;
                    if (decode_declined.find("context-not-qualified") != std::string::npos)
                        decode_declined += " (context " + std::to_string(candidate.context_tokens) +
                            " needs --unqualified-context)";
                    adoption_declined = decode_declined;
                }
            }
            fp16_declined = resolve_prompt_route(candidate,requested,capabilities,shape).arithmetic_fallback;
            if (!decode_declined.empty() && !fp16_declined.empty()) fp16_declined += " (" + decode_declined + ")";
            if (candidate.prefill_profile_automatic) {
                // An arithmetic the switch or the serving validators refuse falls back to the resolved one, with its reason.
                try {
                    if (governed_mtp(candidate) && !governed_fp16) throw std::runtime_error("STRIX_SERVE_FP16_MTP=0");
                    validate_automatic_prefill(candidate);
                } catch (const std::exception& first) {
                    candidate.prefill_numerical_profile.reset();
                    candidate.prefill_profile_automatic = false;
                    fp16_declined = first.what();
                }
            }
        } else {
            candidate.automatic_prefill = true;
            candidate.known_prefix_window = true;
            candidate.known_prefix_full_rows = true;
            candidate.known_prefix_expert_union = true;
            candidate.known_window_router_rows = true;
            candidate.known_prefix_output_policy = KnownWindowOutputPolicy::terminal_row;
            // Required row-invariant organizations of the tiled known-prefix route.
            candidate.q51_slot_parallel_down = true;
            candidate.wave8_q8_gdn_input = true;
            candidate.wave8_q8_gdn_output = true;
        }
        candidate.known_prefix_prefill_rows = rows;
        // The preliminary compiler bounds use observed capacity. The compiled
        // allocations and their coexistence determine the final workspace limit.
        if (!candidate.known_prefill_uma_explicit) candidate.known_prefill_uma_budget = *memory.available;
        const auto host_limit = std::min(*memory.available, candidate.known_prefill_uma_budget);
        if (wide_owner && !candidate.known_prefill_metadata_explicit)
            candidate.known_prefill_metadata_budget = host_limit;
        if (!candidate.known_prefill_metadata_explicit && !wide_owner) candidate.known_prefill_metadata_budget = gib;
        if (!candidate.known_prefill_workspace_explicit)
            candidate.known_prefill_workspace_budget = host_limit;
        if (!candidate.known_prefill_headroom_explicit)
            candidate.known_prefill_host_headroom = host_pressure ? serve_prefill_pressure_headroom : 4*gib;
        try {
            apply_default_known_prefill_tails(candidate);
            validate_known_prefill_options(candidate);
            validate_effective_options(candidate,model);
            // A larger group creates an independent arena/native owner at startup,
            // even when SMALL would not schedule it. Automatic sizing does not
            // support that organization; retry only candidates without this owner.
            if (const auto group=result.environment.find("STRIX_PROMPT_BATCH_ROWS");
                group!=result.environment.end() && !group->second.empty()) {
                const auto group_rows=parse_u64(group->second,"STRIX_PROMPT_BATCH_ROWS");
                if (group_rows > rows)
                    throw std::runtime_error("STRIX_PROMPT_BATCH_ROWS creates an unsupported extra group owner; "
                        "unset it or use an explicit tiled configuration with group workspace/metadata budgets");
            }
            const auto add = prefill_checked_add;
            if (wide_owner && !candidate.known_prefill_headroom_explicit) {
                const auto pools = prefill_native_pools(candidate,model);
                candidate.known_prefill_host_headroom = std::max(candidate.known_prefill_host_headroom,add(pools.host,pools.device));
            }
            PrefillRequirements required;
            try { required = memory.estimate(candidate); }
            catch (const std::exception& error) {
                if (!candidate.prefill_profile_automatic) throw;
                candidate.prefill_numerical_profile.reset();
                candidate.prefill_profile_automatic = false;
                fp16_declined = std::string("fp16-plan-not-admitted: ") + error.what();
                required = memory.estimate(candidate);
            }
            const auto scratch = add(required.workspace,required.tails);
            const auto arena = required.largest_arena_bytes ? required.largest_arena_bytes : required.workspace;
            if (wide_owner && !candidate.known_prefill_metadata_explicit) candidate.known_prefill_metadata_budget = required.metadata;
            // The same owner calculation admits the future bridge at runtime.
            // Missing asset evidence cannot establish even one runnable slot.
            if (candidate.mtp.enabled && !memory.serving)
                throw std::runtime_error("one-slot:verified MTP owner estimate unavailable");
            const auto serving = memory.serving ? memory.serving(candidate) : HttpServingMemory{};
            SerialSessionStateLayoutRequest state_request;
            state_request.context_tokens=candidate.context_tokens;
            state_request.recurrent_storage=candidate.gdn_recurrent_storage;
            // Contract staging is optional and fitted after the native owner is resident. The cache payload of every
            // mode is never charged here (OFF terms, below); elastic session RAM charges it once (resolve_http_session_ram).
            const auto cache_staging=qwen_http_batch_staging_reserve(candidate,model,
                build_serial_session_state_layout(model,state_request));
            const auto staging=candidate.prefix_cache_contract ? 0U : cache_staging;
            // Wide owners are admitted beside every resident slot; smaller owners keep their one-slot bound.
            const std::uint64_t slots = wide_owner ? std::max<std::uint64_t>(1U,candidate.http_batch) : 1U;
            // Same equation as the runtime capacity (strix::serve::resolve_bridge_capacity): every slot pays its
            // bridge cost and every slot after the first also pays its retained decode/state stack, in both pools.
            const auto mul = prefill_checked_multiply;
            const auto extra_stacks = mul(slots - 1U,required.http_slot_retained);
            const auto future_host = add(staging,add(serving.shared_host,add(mul(slots,serving.slot_host),extra_stacks)));
            const auto future_device = add(staging,add(serving.shared_device,add(mul(slots,serving.slot_device),extra_stacks)));
            // OFF terms only: the cache is fitted after residency from what is left (it can never lower the owner or
            // the slots), so its payload is reported in the receipt and not charged to the base owner.
            const auto growth = add(scratch,add(required.metadata,add(required.runtime_payload,
                add(future_host,candidate.known_prefill_host_headroom))));
            auto total = add(required.model_backing,add(required.state_d1,add(required.serial_scratch,add(required.external_host,growth))));
            std::uint64_t table_steady=0;
            // Only registered backing replaced the full-file estimate; reserve its uncovered cache pages.
            const auto enabled=[&](const char* name) {
                const auto it=result.environment.find(name);
                return it==result.environment.end() || it->second.empty() || it->second[0]!='0';
            };
            // Opt-in (STRIX_PLE_SERVE_RESERVE=1): on a full node it trades T8192 and slots for a resident table.
            bool table_reserved=false;
            const auto reserve=result.environment.find("STRIX_PLE_SERVE_RESERVE");
            if(!candidate.ple_paged && enabled("STRIX_PLE_WARM") && reserve!=result.environment.end() && !reserve->second.empty() && reserve->second[0]=='1')
                if(const auto table=required.organization.find("target_file_backed_unregistered_bytes");table!=required.organization.end())
                    { total=add(total,table->second); table_steady=table->second; table_reserved=true; }
            // A wide automatic owner must leave the file-backed table resident beside every requested slot:
            // without this bound one node at context 33,280 built 3 of 4 slots and re-read part of the table.
            // STRIX_QPF2K_T16K=1 asks for the owner explicitly and keeps the plain bound; so does
            // STRIX_QPF2K_T16K_SINGLE_PASS=1, but only when it is what selected this owner (route.t16k_single_pass).
            // With that switch set and a shape the automatic rule widens, the reservation stays.
            if(wide_owner && !candidate.ple_paged && !table_reserved && !env_is(requested,"STRIX_QPF2K_T16K","1") &&
                !route.t16k_single_pass)
                if(const auto table=required.organization.find("target_file_backed_unregistered_bytes");table!=required.organization.end())
                    { total=add(total,table->second); table_steady=table->second; }
            // Load peak: setup staging and the shared sidecar. The warm pass of an unreserved file-backed table only
            // reads clean, unregistered file pages (page cache, reclaimable before any OOM: admit_http_prefill_before_warm
            // runs it after this boundary), so it is not a load term; a resident table is the steady term above
            // (STRIX_PLE_SERVE_RESERVE=1 or a wide owner).
            strix::serve::OwnerFitTerms terms;
            terms.weights=add(required.model_backing,table_steady);
            terms.kv=add(required.state_d1,required.serial_scratch);
            terms.workspace=scratch; terms.metadata=required.metadata;
            terms.staging=add(required.runtime_payload,staging);
            terms.bridge=future_host-staging;
            terms.external=required.external_host; terms.headroom=candidate.known_prefill_host_headroom;
            terms.load_transient=add(required.runtime_payload,serving.shared_host);
            terms.cache_requested=candidate.prefix_cache_host_bytes;
            const auto fit = [](const char* resource, std::uint64_t need, std::uint64_t limit) {
                if (need > limit) throw std::runtime_error(std::string("memory:") + resource +
                    " needs " + std::to_string(need) + " bytes, limit " + std::to_string(limit));
            };
            if (!arena || arena > scratch || !required.metadata)
                throw std::runtime_error("plan:empty workspace or metadata estimate");
            if (candidate.known_prefill_workspace_explicit)
                fit("workspace",arena,candidate.known_prefill_workspace_budget);
            fit("metadata",required.metadata,candidate.known_prefill_metadata_budget);
            if (host_pressure) {
                // This retry addresses a host shortage. The regular margin must have failed the
                // host check, and the same owner must still fit its independent GTT and UMA caps.
                const auto regular_margin = 4*gib;
                if (candidate.known_prefill_host_headroom >= regular_margin ||
                    add(total,regular_margin-candidate.known_prefill_host_headroom) <= *memory.available)
                    throw std::runtime_error("memory:host-pressure-retry-not-applicable");
            }
            {
                const auto host_fit=strix::serve::owner_fit(terms,std::min(*memory.available,candidate.known_prefill_uma_budget));
                if (!host_fit.fits()) throw std::runtime_error(std::string("memory:") + host_fit.binding() +
                    " needs " + std::to_string(host_fit.needed()) + " bytes, limit " + std::to_string(host_fit.limit) +
                    strix::serve::format_owner_fit(terms,host_fit));
            }
            fit("GTT-used",*memory.gtt_used,*memory.gtt_limit);
            const auto gtt_limit = *memory.gtt_limit - *memory.gtt_used;
            const auto device_total = add(required.device_base,add(required.external_device,add(scratch,
                add(future_device,candidate.known_prefill_host_headroom))));
            fit("GTT-free",device_total,gtt_limit);
            // The compiler's limit is per arena. The other arenas and their
            // auxiliary allocations still occupy both pools concurrently.
            if (!candidate.known_prefill_workspace_explicit)
                candidate.known_prefill_workspace_budget =
                    std::min({scratch,host_limit-(total-arena),gtt_limit-(device_total-arena)});
            o = std::move(candidate);
            result.host_compilation = required.organization;
            result.host_compilation["serve_committed_host_peak_bytes"]=total;
            result.host_compilation["serve_prefill_external_host_bytes"]=required.external_host;
            result.host_compilation["serve_prefill_external_device_bytes"]=required.external_device;
            result.host_compilation["serve_batch_staging_bytes"]=staging;
            result.host_compilation["serve_prefix_cache_staging_reserve_bytes"]=cache_staging;
            result.host_compilation["serve_shared_host_peak_bytes"]=serving.shared_host;
            result.host_compilation["serve_shared_device_peak_bytes"]=serving.shared_device;
            result.host_compilation["serve_one_slot_host_peak_bytes"]=serving.slot_host;
            result.host_compilation["serve_one_slot_device_peak_bytes"]=serving.slot_device;
            for (const char* flag : {"--known-prefix-prefill-rows", "--known-prefix-window", "--known-prefix-full-rows",
                    "--known-prefix-expert-union", "--known-window-router-rows", "--known-prefix-output-policy",
                    "--known-prefix-workspace-budget-bytes", "--known-prefix-host-metadata-budget-bytes",
                    "--known-prefix-uma-budget-bytes", "--known-prefix-host-headroom-bytes",
                    "--q51-slot-parallel-down", "--wave8-q8-gdn-input", "--wave8-q8-gdn-output"})
                if (!o.supplied_options.contains(flag)) result.sources[flag] = OptionSource::automatic;
            if (shared_route)
                for (const char* flag : {"--batched-moe-activation", "--prefetch-q8-lm-head", "--wave8-q8-lm-head",
                        "--wave8-q8-qsa-output"})
                    if (!o.supplied_options.contains(flag)) result.sources[flag] = OptionSource::automatic;
            if (decode_adopted) {
                result.organization = std::move(adopted_organization);
                result.sources["--numerical-profile"] = OptionSource::automatic;
            }
            if (o.prefill_profile_automatic) {
                result.sources["--prefill-numerical-profile"] = OptionSource::automatic;
                arithmetic = std::string("arithmetic fp16 (automatic, same rule as the single-request route") +
                    (decode_adopted ? "; decode profile dense-a8 automatic" : "") +
                    (governed_mtp_exclusion ? "; governed MTP: hc_output_wmma, index_proj_wmma, index_score_wmma, qsa_attend_tr8, "
                        "gdn_fp16_chunk, ple_rows_f16 and gdn_gates_f16 stay off)" : ")");
                if (governed_mtp_exclusion) result.prefill_option_mask = *o.resolved_prefill_option_mask;
            } else if (!fp16_declined.empty()) arithmetic += "; automatic fp16 declined: " + fp16_declined;
            result.arithmetic_fallback = o.prefill_profile_automatic ? std::string() : fp16_declined;
            if (rows == 16384U && !measured) result.t16k_policy_source =
                (env_is(requested,"STRIX_QPF2K_T16K","1") || route.t16k_single_pass) ?
                OptionSource::explicit_value : OptionSource::automatic;
            // The admitted owner takes the same prefill organisation value as the single-request route.
            // STRIX_SERVE_PREFILL_ORG=0 (or the earlier rule, STRIX_SERVE_ROUTE=0) keeps the startup items only;
            // each item keeps its own "0" switch, and GSQ owners filter injected values in their readers.
            if (shared_route && !env_is(requested,"STRIX_SERVE_PREFILL_ORG","0")) {
                const auto policy = qpf2k::admitted_organization(qpf2k::PrefillOwner::resident_server,
                    o.http_serve && env_is(requested,"STRIX_PLE_RECLAIMABLE","1"), o.rotary.mode() != RotaryMode::yarn);
                const unsigned taken = apply_prefill_organization(result,requested,policy,policy.items);
                unsigned count = 0U;
                for (unsigned bits = taken; bits; bits &= bits - 1U) ++count;
                const auto pipe = result.environment.find("STRIX_PREFILL_PIPE");
                arithmetic += "; prefill organization shared with the single-request route (" + std::to_string(count) +
                    " items automatic, row pipeline " + (pipe == result.environment.end() ? std::string("0") : pipe->second) + ")";
                // Every default of the single-request owner this owner does not take is named with its reason.
                std::string kept;
                for (const auto& entry : qpf2k::defaults)
                    if (!((policy.items | qpf2k::historical_items) & qpf2k::bit(entry.item)) &&
                        !result.environment.contains(entry.name)) {
                        const char* reason = qpf2k::serving_exclusion_reason(entry.item);
                        kept += std::string(kept.empty() ? "" : ", ") + entry.name + " (" + (reason ? reason : "UNEXPLAINED") + ")";
                    }
                if (!kept.empty()) arithmetic += "; single-request defaults not taken: " + kept;
            } else arithmetic += "; prefill organization startup items only";
            outcome = "automatic T" + std::to_string(rows) + " context=" + std::to_string(context) +
                (route.tile_limit.rows ? " tile-max=" + std::to_string(route.tile_limit.rows) : "") +
                (host_pressure ? "; host-available pressure retry; automatic headroom 1 GiB; file-backed warm skipped" : "") +
                (measured ? "; measured-prefill-call-cost; " : "; ") + attempts + arithmetic;
            return true;
        } catch (const std::exception& error) {
            attempts += "T" + std::to_string(rows) + ":" + error.what() + "; ";
        }
    }
    outcome = std::move(attempts);
    if (!adoption_declined.empty()) outcome += "decode profile not adopted: " + adoption_declined + "; ";
    return false;
}

// HTTP prompts arrive after startup. Size a shared tiled owner against context,
// preserving the already resolved arithmetic and every explicit organization.
inline void resolve_serve_prefill(EffectiveConfig& result, const ModelContract& model,
    std::string_view content, const PrefillCapabilities& capabilities, const PrefillMemory& memory,
    const Environment& requested, const gguf::FileInfo& info, const ModelManifest& manifest) {
    auto& o = result.options;
    if (!o.http_serve || serial_moe_http(o)) return;
    const auto notice = [&](std::string reason) {
        result.serve_prefill_notice = "Qwen serve-prefill: " + std::move(reason) + "\n";
    };
    if (o.known_prefix_prefill_explicit || o.known_prefix_prefill_rows) return notice("explicit T" + std::to_string(o.known_prefix_prefill_rows));
    if (o.baseline || env_is(result.environment,"STRIX_SERVE_PREFILL","0"))
        return notice("off; explicit tiled configuration required");
    if (const auto disabled = automatic_prompt_route_disabled(o, requested); !disabled.empty())
        return notice("off (" + std::string(disabled) + "); explicit tiled configuration required");
    if (!automatic_prefill_runtime_admitted(o, info, capabilities.a8_runtime))
        return notice("route not admitted: this build lacks the Q4K A8 runtime: configure with "
            "-DSTRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME=ON");
    if (content != validated_model_content_identity && !capability_prompt_resolved(o))
        return notice("route not admitted: model content identity " + std::string(content.empty() ? "<unavailable>" : content) +
            " does not match validated identity " + std::string(validated_model_content_identity) +
            "; explicit tiled configuration required");
    if (!capabilities.target_qualified ||
        (numerical_profile_pair(o).fast_components & kFastPrefillDense8) ||
        o.rotary.mode() != RotaryMode::native || o.prompt_lookup || o.known_prefix_rows_explicit ||
        o.teacher_forced_score || o.execution.mode != DecodeExecutionMode::eager ||
        (o.known_prefix_output_policy_explicit && o.known_prefix_output_policy != KnownWindowOutputPolicy::terminal_row))
        return notice("route not admitted; explicit tiled configuration required");
    const auto copy_all = result.environment.find("STRIX_MODEL_COPY_ALL");
    if (o.residency != HipModelResidencyMode::registered_file_mapping ||
        o.model_copy_tier != HipModelCopyTier::none ||
        (copy_all != result.environment.end() && !copy_all->second.empty() && copy_all->second.front() != '0'))
        return notice("automatic T declined for target residency copy, selective copy or copy-all; explicit tiled configuration required");
    if (!memory.available || !memory.gtt_limit || !memory.gtt_used || !memory.estimate)
        return notice("memory observation unavailable; explicit tiled configuration required");
    const auto call_costs = load_prompt_call_costs(requested,
        !env_is(requested, "STRIX_SERVE_ROUTE", "0") && !env_is(requested, "STRIX_SERVE_T16K", "0"));
    // A worker keeps its admitted capacity for every request. Try 32K prompts
    // first, then smaller prompt bands and finally the legacy capacity. Each
    // candidate must pass the complete native owner and one-slot memory check.
    std::vector<std::uint64_t> contexts;
    if (o.context_explicit) contexts.push_back(o.context_tokens);
    else {
        for (const auto prompt : {32768U, 16384U, 8192U}) {
            const auto context = prompt_context_capacity(model, prompt, o.http_default_max_tokens);
            if (contexts.empty() || context != contexts.back()) contexts.push_back(context);
        }
        const auto floor = std::min(model.max_position_embeddings, UINT64_C(8192));
        if (floor != contexts.back()) contexts.push_back(floor);
    }
    std::string attempts;
    for (const auto context : contexts) {
        std::string outcome;
        bool admitted=try_serve_prefill_context(result, model, content, capabilities, memory, requested, info, manifest,
            context, outcome, call_costs);
        if (!admitted && context==8192U && !o.known_prefill_headroom_explicit && !o.deployment_spec &&
            !env_is(requested,"STRIX_PLE_SERVE_RESERVE","1") && !env_is(requested,"STRIX_PLE_WARM","1") &&
            outcome.find(":memory:host-available")!=std::string::npos) {
            std::string retry;
            admitted=try_serve_prefill_context(result, model, content, capabilities, memory, requested, info, manifest,
                context, retry, call_costs, true);
            outcome=admitted ? retry+"; normal admission: "+outcome : outcome+"pressure retry: "+retry;
        }
        if (admitted) {
            if (!o.context_explicit) {
                result.sources["--context"] = OptionSource::automatic;
                if (o.unqualified_context) result.sources["--unqualified-context"] = OptionSource::automatic;
            }
            return notice(outcome + attempts);
        }
        if (!o.context_explicit) attempts += "context=" + std::to_string(context) + " declined: ";
        attempts += outcome;
    }
    notice(attempts + "explicit tiled configuration required");
    // A decision with a receipt, not a route requirement: the degradations the engine supports (context bands
    // 32K/16K/8K unless --context is pinned, tile ladder unless a tile is pinned, one slot for a non-wide owner)
    // were all evaluated by the one shared fit on OFF terms. Precision (KV format, arithmetic) is never changed.
    result.serve_prefill_refusal = std::string("Qwen serve-prefill refused at startup: no tiled MTP owner fits; ") +
        (o.context_explicit ? "context " + std::to_string(o.context_tokens) + " is pinned (not degraded); "
                            : "context bands 32768/16384/8192 tried; ") +
        "needed vs available per term follows; the process was not started to avoid an out-of-memory during load: " + attempts;
}
// Stage A is pure: no host budget estimate, device work or directory probes.
inline std::string cache_defaults_suppression(const Options& o, const Environment& env) {
    if (o.product_profile.moe_expansion.active()) return "moe-expansion";
    if (serial_moe_http(o)) return "serial-moe-target";
    if (o.baseline || env_is(env,"STRIX_BASELINE","1")) return "baseline";
    if (const auto i=env.find("STRIX_QPF2K_DEFAULTS"); i!=env.end() && !i->second.empty() && i->second[0]=='0')
        return "defaults-suppressed";
    return {};
}
inline bool explicit_cache_configuration(const Options& o, const Environment& env) {
    // Joining and disk-publication switches are policies within the cache, not
    // a cache configuration: they never move a run off the automatic path.
    for(const auto& flag:o.supplied_options)
        if((flag.starts_with("--prefix-cache") && flag!="--prefix-cache-inflight" && flag!="--prefix-cache-disk" &&
            flag!="--prefix-cache-durable") || flag=="--prefix-batch-cert" || flag.starts_with("--session-")) return true;
    for(const auto* name:{"STRIX_PREFIX_CACHE","STRIX_PREFIX_CACHE_RETENTION","STRIX_PREFIX_CACHE_STAGING_BYTES",
            "STRIX_PREFIX_BATCH_CERT","STRIX_SESSION_CACHE","STRIX_SESSION_DISK"})
        if(env.contains(name)) return true;
    return o.prefix_cache_host_bytes || !o.prefix_cache_dir.empty() || o.prefix_cache_disk_bytes ||
        o.prefix_cache_every || o.prefix_cache_block_rows || o.prefix_batch_cert || o.session_mtp_fixed ||
        o.session_tiled_suffix || !o.session_save.empty() || !o.session_load.empty() || !o.session_dir.empty();
}
inline void resolve_session_defaults(Options& o, const ModelContract& model,
    const Environment& env, std::optional<std::uint64_t> available) {
    o.cache_activation=std::make_shared<CachePolicyActivation>(*o.cache_activation);
    auto& a=*o.cache_activation;
    a.automatic_path=!explicit_cache_configuration(o,env) && o.prefix_cache && cache_defaults_suppression(o,env).empty();
    a.prefix_requested=o.prefix_cache;
    a.session_requested=!o.supplied_options.contains("--session-cache") && env.contains("STRIX_SESSION_CACHE")
        ? !env_is(env,"STRIX_SESSION_CACHE","0") : o.session_cache;
    a.suppression=cache_defaults_suppression(o,env);
    resolve_legacy_session_defaults(o,model,env,available);
    a.session=o.session_management_requested; a.session_reason=o.session_off_reason;
}
// Full-history requests can use the adaptive runner and the same prefix proof as a CLI follow-up.
// Cache refusal does not disable the request shape or switch the drafter to the fixed diagnostic protocol.
inline bool full_history_cache_sessions(const Options& o) {
    return o.http_serve && o.prefix_cache_contract && o.cache_activation->session_requested &&
        !o.session_mtp_fixed && !o.session_live_control && !o.session_management_requested;
}
// Use the deployment resolver's capped-elastic rule without changing the
// selected HTTP route, its tile, or any explicit reservation/margin.
inline void fit_http_session_ram(Options& o, std::uint64_t mandatory, std::uint64_t budget) {
    if (!o.http_serve || !o.known_prefix_prefill_rows) return;
    const auto fitted=deploy::fit_elastic_extra(o.session_ram_bytes,mandatory,budget);
    if (o.supplied_options.contains("--session-ram-bytes")) {
        if (o.session_ram_bytes > fitted)
            throw std::invalid_argument("explicit --session-ram-bytes " + std::to_string(o.session_ram_bytes) +
                " exceeds remaining HTTP memory budget " + std::to_string(fitted) +
                " after retained reservation and margin");
    } else o.session_ram_bytes=fitted;
}
// The native ledger and explicit session cap must both fit before touching the
// reclaimable table. Keep the warm callback behind this boundary on all arms.
template <class Warm>
inline UmaReservationEstimate admit_http_prefill_before_warm(Options& o,
    const UmaOwnerInventory& live, std::uint64_t growth, std::uint64_t temporary,
    std::uint64_t mapping_credit, bool fit_session, Warm&& warm) {
    const auto reservation=plan_known_prefill_reservation(live,growth,temporary,
        {o.known_prefill_uma_budget,o.known_prefill_uma_budget},mapping_credit,0);
    if (fit_session) {
        try { fit_http_session_ram(o,reservation.setup_peak_reserved_bytes,o.known_prefill_uma_budget); }
        catch (const std::invalid_argument& error) {
            throw std::invalid_argument(std::string(error.what()) + known_prefill_reservation_ledger(live,
                growth,temporary,{o.known_prefill_uma_budget,o.known_prefill_uma_budget},mapping_credit));
        }
    }
    warm();
    return reservation;
}
inline void resolve_http_session_ram(EffectiveConfig& result, const PrefillMemory& memory) {
    auto& o=result.options;
    // Deployment fits against its complete slot inventory and its own margin.
    // Explicit tiles keep their existing no-extra-compilation preflight; their
    // actual retained ledger fits the cap at native startup instead.
    if (!result.error.empty() || !o.http_serve || !o.known_prefix_prefill_rows || o.deployment_spec ||
        !memory.available || !result.host_compilation.contains("serve_committed_host_peak_bytes")) return;
    try {
        // The base owner is admitted on OFF terms (cache ON == OFF owner); the cache is elastic memory beside the
        // session RAM, charged exactly once here by the same ledger as the runtime first-slot headroom
        // (qwen_cache_committed_charge). Staging the committed peak already holds (legacy) is not charged again.
        const auto find=[&](const char* key) {
            const auto it=result.host_compilation.find(key);
            return it==result.host_compilation.end() ? UINT64_C(0) : it->second;
        };
        const auto charge=qwen_cache_committed_charge(o,find("serve_prefix_cache_staging_reserve_bytes"));
        const auto in_peak=std::min(charge.staging,find("serve_batch_staging_bytes"));
        result.host_compilation["serve_prefix_cache_host_bytes"]=charge.payload;
        result.host_compilation["serve_prefix_cache_staging_bytes"]=charge.staging;
        fit_http_session_ram(o,prefill_checked_add(result.host_compilation.at("serve_committed_host_peak_bytes"),
            charge.total()-in_peak),std::min(*memory.available,o.known_prefill_uma_budget));
    } catch (const std::exception& e) { result.error=e.what(); }
}
// HTTP batch route restore. Capture and restore on this route need strict L0 (HipPrefixStateCacheSession::set_plan):
// an explicit host budget without --prefix-batch-cert l0 stores nothing (unchanged explicit semantics). L0 admits only
// the solo suffix class (qwen_suffix_solo_class), so the batch scheduler then runs every prompt alone: no nested prompts, no
// prompt groups, no prompt-window cohorts (scheduling only; each prompt's units and per-row arithmetic are unchanged).
// STRIX_BATCH_CACHE_SOLO=0 keeps the incumbent scheduler; its restores decline batch-suffix-not-solo.
// AUTO stays declined until a batch row is qualified (strix/qwen/cache_admission.hpp).
// Startup supplies the admitted route (zero for the single runner) before constructing runners or cache identities.
inline void resolve_batch_cache_scheduler(Options& o, const Environment& env,
    std::optional<std::uint32_t> admitted_slots=std::nullopt) {
    if(admitted_slots) o.http_batch=*admitted_slots;
    o.batch_cache_solo=false;
    o.batch_cache_l1_nest_off=false;
    if(!admitted_slots && o.http_serve && o.mtp.enabled && !o.http_batch_explicit && o.http_batch==1) {
        o.batch_cache_solo_reason="capacity-pending";return;
    }
    if(!o.http_serve || !o.mtp.enabled || o.http_batch<=1) {o.batch_cache_solo_reason="not-batch";return;}
    if(o.baseline || !cache_defaults_suppression(o,env).empty()) {o.batch_cache_solo_reason="suppressed";return;}
    auto& a=*o.cache_activation;
    // Explicit L1 (budget or contract): groups and window cohorts stay, nesting is off (outside the L1 contract; with
    // the default 2048 nest rows a T8192 suffix could never capture or restore). STRIX_BATCH_CACHE_SOLO=0 keeps it.
    const bool l1=o.prefix_cache && o.prefix_batch_cert==3 &&
        (a.automatic_path ? o.prefix_cache_contract : o.prefix_cache_host_bytes!=0);
    if(l1 && env_is(env,"STRIX_BATCH_CACHE_SOLO","0")) {o.batch_cache_solo_reason="STRIX_BATCH_CACHE_SOLO=0";return;}
    if(l1) {o.batch_cache_l1_nest_off=true; o.batch_cache_solo_reason="l1-restore-nest-off"; return;}
    if(a.automatic_path) {
        o.batch_cache_solo_reason=o.prefix_cache_contract?"contract-keeps-scheduler":"automatic-unqualified";
        return;
    }
    if(!o.prefix_cache || !o.prefix_cache_host_bytes || o.prefix_batch_cert!=1) {o.batch_cache_solo_reason="no-l0-restore";return;}
    if(env_is(env,"STRIX_BATCH_CACHE_SOLO","0")) {o.batch_cache_solo_reason="STRIX_BATCH_CACHE_SOLO=0";return;}
    o.batch_cache_solo=true; o.batch_cache_solo_reason="l0-restore";
}
inline void resolve_prefix_defaults(Options& o, const ModelContract& model,
    const Environment& env, std::optional<std::uint64_t> available,
    std::span<const SessionRouteQualification> qualifications=prefix_auto_route_qualifications) {
    o.cache_activation=std::make_shared<CachePolicyActivation>(*o.cache_activation);
    // Preserve all public fields. The new automatic decision is reported separately.
    resolve_legacy_prefix_defaults(o,model,env,available,qualifications);
    auto& a=*o.cache_activation;
    a.prefix_requested=o.prefix_cache;
    if (o.prefix_cache_contract) {
        a.automatic_path = a.suppression.empty() && o.prefix_cache;
        if (o.prefix_cache_host_bytes) a.contract_limit = o.prefix_cache_host_bytes;
        o.prefix_cache_host_bytes = 0;
        a.prefix = false;
        a.source = a.automatic_path ? "auto" : "off";
        a.reason = a.automatic_path ? "pending-post-residency" : a.suppression;
        if (!o.supplied_options.contains("--prefix-batch-cert") && !env.contains("STRIX_PREFIX_BATCH_CERT"))
            a.cert_requested = 1U;
        else
            a.cert_requested = o.prefix_batch_cert;
        a.cert_effective = 0;
        a.cert_reason = a.cert_requested ? "pending-post-residency" : "disabled";
        resolve_batch_cache_scheduler(o,env);
        return;
    }
    a.prefix=o.prefix_cache_host_bytes!=0;
    a.source=a.prefix?"explicit":o.prefix_cache_source; a.reason=o.prefix_cache_reason;
    a.cert_requested=a.automatic_path?1U:a.cert_policy_parsed?a.cert_requested:o.prefix_batch_cert;
    a.cert_effective=a.automatic_path?0U:o.prefix_batch_cert;
    a.cert_reason=!a.cert_requested?"disabled":!a.cert_effective && a.suppression=="baseline"?"baseline":"explicit";
    if(a.automatic_path) {
        a.source="auto";
        a.reason=o.http_serve?"pending-post-residency":o.prefix_cache_then_prompts.empty()?"no-reuse-route":"serial-capture-cost-unqualified";
        a.cert_reason="pending-post-residency";
    }
    resolve_batch_cache_scheduler(o,env);
}
inline serve::Json cache_activation_json(const Options& o) {
    const auto& a=*o.cache_activation;
    auto out=serve::Json::object();
    out.set("requested",serve::Json(a.prefix_requested));
    out.set("batch_cache_solo",serve::Json(o.batch_cache_solo));
    out.set("batch_cache_l1_nest_off",serve::Json(o.batch_cache_l1_nest_off));
    out.set("batch_cache_solo_reason",serve::Json(o.batch_cache_solo_reason));
    out.set("effective",a.finalized?serve::Json(a.prefix):serve::Json());
    out.set("session_requested",serve::Json(a.session_requested));
    out.set("session_effective",a.finalized?serve::Json(a.session):serve::Json());
    out.set("session_reason",serve::Json(a.session_reason));
    out.set("source",serve::Json(a.source)); out.set("reason",serve::Json(a.reason));
    out.set("suppression",serve::Json(a.suppression));
    const auto runner=a.runner==CacheRunner::pending?"pending-runner":
        a.runner==CacheRunner::cli?(o.prefix_cache_contract && o.mtp.enabled?"cli-mtp-tiled":"cli-target-tiled"):
        a.runner==CacheRunner::batch_mtp?(o.prefix_cache_contract && !o.http_serve?"cli-mtp-cohort":"http-mtp-batch"):
        a.runner==CacheRunner::single_mtp?"http-mtp-fixed":"http-target";
    out.set("runner",serve::Json(std::string(runner)));
    out.set("family",serve::Json(a.family)); out.set("evidence_id",serve::Json(a.evidence_id));
    out.set("automatic_qualified",serve::Json(a.automatic_qualified));
    // A named but unqualified long-context row declines until its device receipt exists: name the kit that produces it.
    if(!a.automatic_qualified && (a.evidence_id.find("-T8K-")!=std::string::npos || a.evidence_id.find("-T16K-")!=std::string::npos))
        out.set("qualification_kit",serve::Json("scripts/bench/qwen/long-cache-qual.sh --ctx 65536|131072|262144 (evidence "+a.evidence_id+")"));
    if (o.prefix_cache_contract) out.set("contract_admitted",serve::Json(a.contract_admitted));
    if (!a.chain_reason.empty()) out.set("chain_reason",serve::Json(a.chain_reason));
    if(a.budget_policy) {
        out.set("budget_rule",serve::Json(serve::cache_budget_rule_name(a.budget_policy->rule)));
        out.set("budget_share_pct",serve::Json(static_cast<std::uint64_t>(a.budget_policy->share_pct)));
        out.set("budget_share_cap_bytes",serve::Json(a.budget_policy->cap_bytes));
        out.set("budget_share_cap_scope",serve::Json("share-component-before-legacy-floor"));
    }
    out.set("phase",serve::Json(a.automatic_path && !a.decision_phase.empty()?a.decision_phase:(a.finalized?"post-residency":"inspection")));
    for (const auto& [name,value]: {std::pair{"B",a.B},{"S",a.S},{"H",a.H},{"F",a.F},{"E",a.E},
            {"context_off",a.context_off},{"slots_off",a.slots_off},
            {"context_admitted",a.context_admitted},{"slots_admitted",a.slots_admitted}})
        out.set(name,value?serve::Json(*value):serve::Json());
    if(a.automatic_path && a.pool_setup_ms>0) out.set("pool_setup_ms",serve::Json(a.pool_setup_ms));
    if(a.observation_age_ns) {
        for(const auto& [name,value]: {std::pair{"U",a.U},{"L",a.L},{"A",a.A},{"reserve",a.reserve}})
            out.set(name,value?serve::Json(*value):serve::Json());
        out.set("limits_consistent",serve::Json(a.limits_consistent));
        out.set("observation_age_ns",serve::Json(*a.observation_age_ns));
    }
    auto protocol=serve::Json::object();
    const bool executed=o.session_mtp_fixed && (!o.http_serve || o.session_management_requested || o.session_live_control);
    protocol.set("fixed_requested",serve::Json(o.session_mtp_fixed_requested));
    protocol.set("fixed_effective",serve::Json(executed));
    protocol.set("tiled_suffix_requested",serve::Json(o.session_tiled_suffix_requested));
    protocol.set("tiled_suffix_effective",serve::Json(o.session_tiled_suffix && (!o.http_serve || executed)));
    protocol.set("reason",serve::Json(executed?"explicit-protocol":a.session_reason));
    out.set("executed_session_protocol",std::move(protocol));
    auto cert=serve::Json::object();
    cert.set("policy",serve::Json((a.cert_requested==0?"off":a.cert_requested==1?"l0-where-eligible":a.cert_requested==2?"capture":"l1")));
    cert.set("effective",!a.finalized?serve::Json():serve::Json(!a.cert_requested?"off":a.cert_effective?
        (a.cert_effective==1?"l0":a.cert_effective==2?"capture":"l1"):"declined"));
    cert.set("reason",serve::Json(a.cert_reason));
    cert.set("l1_qualified",serve::Json(false));
    cert.set("automatic_qualified",serve::Json(a.automatic_qualified && a.cert_effective==1));
    out.set("batch_certification",std::move(cert));
    return out;
}
inline serve::Json cache_family_identity_json(const CacheFamilyIdentity& id) {
    auto out=serve::Json::object();
    out.set("mtp_contract_qualified",serve::Json(id.mtp_contract_qualified));
    out.set("model",serve::Json(id.model));
    out.set("layout",serve::Json(id.layout));
    out.set("tokenizer",serve::Json(id.tokenizer));
    out.set("sidecar",serve::Json(id.sidecar));
    out.set("golden",serve::Json(id.golden));
    out.set("replay",serve::Json(id.replay));
    out.set("build_family",serve::Json(id.build_family));
    out.set("gfx",serve::Json(id.gfx));
    out.set("numerical_contract",serve::Json(id.numerical_contract));
    out.set("kv_precision",serve::Json(id.kv_precision));
    out.set("recurrent_precision",serve::Json(id.recurrent_precision));
    out.set("prefill_profile",serve::Json(id.prefill_profile));
    out.set("decode_profile",serve::Json(id.decode_profile));
    out.set("output_policy",serve::Json(id.output_policy));
    out.set("profile_pair",serve::Json(id.profile_pair));
    auto tails=serve::Json::array();
    for(auto value:id.tails) tails.as_array().emplace_back(static_cast<double>(value));
    out.set("tails",std::move(tails));
    auto scheduler=serve::Json::object();
    scheduler.set("schedule",serve::Json(static_cast<double>(id.scheduler.schedule)));
    scheduler.set("pipe",serve::Json(static_cast<double>(id.scheduler.pipe)));
    scheduler.set("lookahead",serve::Json(static_cast<double>(id.scheduler.lookahead)));
    scheduler.set("short_rows",serve::Json(static_cast<double>(id.scheduler.short_rows)));
    scheduler.set("service_ms",serve::Json(static_cast<double>(id.scheduler.service_ms)));
    scheduler.set("prompt_share",serve::Json(static_cast<double>(id.scheduler.prompt_share)));
    scheduler.set("nest_rows",serve::Json(static_cast<double>(id.scheduler.nest_rows)));
    scheduler.set("interleave",serve::Json(static_cast<double>(id.scheduler.interleave)));
    scheduler.set("group_rows",serve::Json(static_cast<double>(id.scheduler.group_rows)));
    scheduler.set("groups",serve::Json(id.scheduler.groups));
    scheduler.set("cohort",serve::Json(id.scheduler.cohort));
    scheduler.set("small",serve::Json(id.scheduler.small));
    scheduler.set("group_owner",serve::Json(id.scheduler.group_owner));
    scheduler.set("windows",serve::Json(id.scheduler.windows));
    scheduler.set("cancel",serve::Json(id.scheduler.cancel));
    scheduler.set("priming",serve::Json(id.scheduler.priming));
    scheduler.set("worker",serve::Json(id.scheduler.worker));
    scheduler.set("tiled_start",serve::Json(id.scheduler.tiled_start));
    scheduler.set("merge",serve::Json(id.scheduler.merge));
    scheduler.set("balance",serve::Json(id.scheduler.balance));
    scheduler.set("shared",serve::Json(id.scheduler.shared));
    out.set("scheduler",std::move(scheduler));
    return out;
}
// Called only on the automatic path after the actual runner/identity is bound.
inline bool apply_automatic_cache_fit(Options& o, const CacheLateFit& observed) {
    auto& a=*o.cache_activation;
    if(!automatic_cache_work(o)) return false;
    // The one budget-rule resolution for CLI and server (default: the incumbent legacy rule).
    auto fit=observed; fit.budget_policy=serve::cache_budget_policy_from_env();
    a.budget_policy=fit.budget_policy;
    const auto result=fit.cgroup_ancestry_unproven ? CacheFitResult{0,"cgroup-ancestry-unproven"} : fit_cache_late(fit);
    a.S=fit.S; a.H=std::max(UINT64_C(4)<<30,fit.headroom); a.F=fit.F;
    if(fit.E && *fit.E<=UINT64_MAX-(UINT64_C(256)<<20)) a.E=*fit.E+(UINT64_C(256)<<20);
    a.U=fit.U; a.L=fit.L; a.A=fit.A; a.observation_age_ns=fit.age_ns;
    a.limits_consistent=fit.limits_consistent; a.reserve=cache_fit_reserve(fit);
    a.B=result.budget; a.prefix=result.budget!=0;
    a.chain_reason=result.budget?cache_chain_reason(a.chain_floor?fit.chain:0,result.budget,fit.explicit_budget.has_value()):"";
    a.reason=o.prefix_cache_reason=std::string(result.reason);
    o.prefix_cache_host_bytes=result.budget;
    if(!result.budget) decline_cache_activation(a,result.reason);
    if(a.runner==CacheRunner::batch_mtp && (a.automatic_qualified || a.contract_admitted)) {
        // AUTO admits only the qualified L0 row; the opt-in contract keeps the requested L0 or explicit L1.
        a.cert_effective=!result.budget?0U:a.contract_admitted?a.cert_requested:1U; a.cert_reason=std::string(result.reason);
    }
    return result.budget!=0;
}
// Feasibility never assigns B. Only the ready sample may fit automatic single storage.
inline bool prepare_automatic_cache_fit(Options& o, const CacheLateFit& fit, bool ready) {
    auto& a=*o.cache_activation;
    if(a.automatic_path && a.source=="auto" && a.runner==CacheRunner::single_mtp) {
        if(a.decision_phase=="post-residency-ready") return a.prefix;
        if(ready && a.reason!="pending-post-residency") return false;
        a.decision_phase=ready?"post-residency-ready":"pre-bridge-feasibility";
        if(!ready) {
            // Record this observation without fitting or assigning a budget.
            a.U=fit.U; a.L=fit.L; a.A=fit.A; a.F=fit.F; a.S=fit.S;
            a.H=std::max(UINT64_C(4)<<30,fit.headroom);
            if(fit.E && *fit.E<=UINT64_MAX-(UINT64_C(256)<<20)) a.E=*fit.E+(UINT64_C(256)<<20);
            a.reserve=cache_fit_reserve(fit); a.observation_age_ns=fit.age_ns;
            a.limits_consistent=fit.limits_consistent;
            const auto reason=cache_feasibility_decline(fit);
            if(!reason.empty()) {
                decline_cache_activation(a,reason); o.prefix_cache_reason=a.reason;
            } else { a.B.reset(); a.prefix=false; }
            return false;
        }
    }
    return apply_automatic_cache_fit(o,fit);
}
// Bind the actual runner only after OFF sizing; batch N=1 remains a batch family.
// Admission permits cache attempts on an existing owner. The request proof
// and the bound registry still decide whether a checkpoint can be restored.
inline std::string_view cache_contract_refusal(const Options& o, CacheRunner runner, unsigned cert) {
    if (runner == CacheRunner::pending || runner == CacheRunner::target)
        return "cache-runner-unavailable";
    if (o.session_management_requested || o.session_mtp_fixed || o.session_live_control ||
        !o.session_load.empty() || !o.session_save.empty() || o.rtx_state_import ||
        resident_pair_requested(o))
        return "cache-conflicting-owner";
    // L0 restores the solo suffix class; explicit L1 also restores a grouped / cohort suffix that runs the cold units
    // (qwen_l1_batch_suffix). Capture-only never restores and keeps its diagnostic route.
    if (runner == CacheRunner::batch_mtp && cert != 1 && cert != 3)
        return cert ? "cache-batch-mode-unavailable" : "batch-cert-disabled";
    if (runner == CacheRunner::cli && o.prefix_cache_then_prompts.empty() &&
        (!o.prefix_cache_disk || o.prefix_cache_dir.empty()) && o.mtp.cohort.empty())
        return "no-reuse-route";
    auto probe = o;
    probe.prefix_cache_contract = false;
    probe.prefix_cache_host_bytes = 1;
    try { validate_prefix_state_cache(probe); }
    catch (const std::invalid_argument&) { return "cache-runtime-route-unsupported"; }
    return {};
}

inline void finalize_cache_family(Options& o, CacheRunner runner, std::uint32_t slots,
    const CacheFamilyIdentity& resolved_identity={}) {
    // Compare the schedule this runner executes (STRIX_QPF2K_SCHED bit 2 is inert off the CLI cursor).
    const auto identity=effective_cache_family(resolved_identity,runner);
    auto& a=*o.cache_activation;
    a.runner=runner; a.finalized=true;
    a.context_admitted=o.context_tokens; a.slots_admitted=slots;
    // Legacy sizing may reserve explicit cache backing. It computed no OFF plan.
    a.context_off.reset(); a.slots_off.reset();
    if(!a.automatic_path) {
        a.prefix=o.prefix_cache_host_bytes!=0; a.session=o.session_management_requested;
        a.cert_effective=o.prefix_batch_cert; a.B=o.prefix_cache_host_bytes;
        return;
    }
    a.decision_phase="pre-bridge-feasibility";
    a.context_off=o.context_tokens; a.slots_off=slots;
    a.B=0; a.S=0; a.H=std::max(UINT64_C(4)<<30,o.known_prefill_host_headroom);
    a.prefix=false; a.cert_effective=0; a.session=false;
    if (o.prefix_cache_contract) {
        const auto refusal = cache_contract_refusal(o, runner, a.cert_requested);
        a.contract_admitted = refusal.empty();
        a.automatic_qualified = false;
        a.family = "request-contract-v1";
        a.session_reason = full_history_cache_sessions(o) ? "full-history-prefix-contract" : "session-owner-unavailable";
        if (!a.contract_admitted) {
            a.source = "off";
            decline_cache_activation(a, refusal);
        } else {
            // Opt-in contract binds the class grid for every runner, batch included, and the default byte budget
            // floors at one full-context chain (the fit names whether memory allowed it: chain_reason).
            if (const auto rows = contract_class_grid_rows(o.mtp.enabled, o.prefix_cache_block_rows_explicit,
                    o.known_prefix_prefill_rows, qwen_row_class_grid))
                o.prefix_cache_block_rows = rows;
            a.chain_floor = true;
        }
        return;
    }
    if(o.rotary.mode()==RotaryMode::yarn) {
        a.automatic_qualified=false; a.source="off";
        decline_cache_activation(a,"rotary-cache-unqualified");
        return;
    }
    if(runner==CacheRunner::single_mtp && (!cache_mtp_contract_qualified(o) || !identity.mtp_contract_qualified)) {
        a.automatic_qualified=false; a.source="off";
        decline_cache_activation(a,"mtp-contract-unqualified");
        return;
    }
    const CacheQualification* matched=nullptr;
    for (const auto& row:automatic_prefix_auto_route_qualifications)
        if (row.matches(runner,slots,o.context_tokens,o.known_prefix_prefill_rows,identity)) { matched=&row; break; }
    if (matched) { a.family=matched->family; a.evidence_id=matched->evidence_id; a.chain_floor=matched->chain_floor; }
    else for(const auto& row:automatic_prefix_auto_route_qualifications)
        if(row.runner==runner && slots>=row.n_min && slots<=row.n_max && o.known_prefix_prefill_rows==row.tile) {
            a.family=row.family; a.evidence_id=row.evidence_id; a.chain_floor=row.chain_floor; break; // candidate, never a permission
        }
    a.automatic_qualified=matched && matched->qualified();
    if (runner!=CacheRunner::cli && a.session_requested && o.session_modes_suppression.empty()) {
        a.session_reason=runner==CacheRunner::batch_mtp?"session-batch-owner-unqualified":
            runner==CacheRunner::target?"session-owner-unavailable":
            !o.session_mtp_fixed || !o.session_tiled_suffix?"session-numerical-contract-unqualified":"family-unqualified";
    }
    if (!a.prefix_requested || a.reason=="baseline" || a.reason=="defaults-suppressed") return;
    if (a.source=="explicit" && !a.suppression.empty()) return;
    if (runner==CacheRunner::batch_mtp) {
        const CacheQualification* cert=nullptr;
        for(const auto& row:automatic_prefix_batch_cert_route_qualifications)
            if(row.use==CacheUse::batch_l0 && row.matches(runner,slots,o.context_tokens,o.known_prefix_prefill_rows,identity)) {
                cert=&row; break;
            }
        const bool admitted=a.automatic_qualified && cert && cert->qualified() && a.cert_requested==1;
        a.cert_reason=!a.cert_requested?"disabled":admitted?"pending-post-residency":"batch-scheduler-family-unqualified";
        if(!admitted) {
            a.reason=!a.cert_requested?"batch-cert-disabled":"batch-scheduler-family-unqualified";
            a.source="off"; o.prefix_cache_host_bytes=0;
            return;
        }
        a.reason="pending-post-residency";
        return; // effective L0 is assigned only after the final shared fit
    }
    a.cert_reason=!a.cert_requested?"disabled":!a.suppression.empty()?a.suppression:
        runner==CacheRunner::cli?a.reason:"not-applicable-non-batch";
    if (a.source=="explicit") return; // late physical fit still required
    if (a.reason=="pending-post-residency" && !a.automatic_qualified) {
        a.reason=matched && matched->gpu_qualified && matched->resource_qualified && !matched->cost_qualified?
            "cost-unqualified":runner==CacheRunner::target?"route-unqualified":"family-unqualified";
        a.source="off";
    }
}
// Prepared direct-B planes (device allocations) plus their setup staging. The aggregate runtime payload carries them for the
// native admission; the YaRN estimate sums its named owners instead, so the planes are named there and charged to GTT like the
// router weight copy.
inline void charge_moe_direct_b(PrefillRequirements& r, const MoeDirectBPolicy& p) {
    if(!p.effective) return;
    const auto extra=prefill_checked_add(p.bytes,396288U);
    r.runtime_payload=prefill_checked_add(r.runtime_payload,extra);
    if(!r.owners.empty()) {
        r.owners["qwen_moe_direct_b"]=extra;
        r.device_base=prefill_checked_add(r.device_base,extra);
    }
}
inline bool moe_da16_writer_supported(const ModelContract& model, const ModelManifest& manifest) {
    const bool geometry = model.hidden_size == 2560U && model.moe_intermediate_size % 128U == 0U &&
        model.moe_intermediate_size >= 320U && model.moe_intermediate_size <= 640U &&
        model.num_experts > 0U && model.num_experts <= 512U &&
        model.num_experts_per_token > 0U && model.num_experts_per_token <= 10U;
    bool formats = true;
    for (const auto& t : manifest.tensors) {
        if (t.name.ends_with(".ffn_gate_exps.weight") || t.name.ends_with(".ffn_up_exps.weight"))
            formats = formats && (t.ggml_type == 12U || t.ggml_type == 13U);
        if (t.name.ends_with(".ffn_down_exps.weight")) formats = formats && (t.ggml_type == 7U || t.ggml_type == 8U);
    }
    return geometry && formats;
}
// GSQ owners: the GSQ FP16 WMMA down writes the BF16 slot image (Q2_0 or IQ4_NL down, top-k <= 10: the merge's chain).
inline bool moe_gsq_route_writer_supported(const ModelContract& model, const ModelManifest& manifest) {
    bool formats = true, down = false;
    for (const auto& t : manifest.tensors)
        if (t.name.ends_with(".ffn_down_exps.weight")) {
            down = true;
            formats = formats && (t.ggml_type == strix::gsq_a8::type_q2_0 || t.ggml_type == strix::gsq_a8::type_iq4_nl);
        }
    return down && formats && model.num_experts_per_token > 0U && model.num_experts_per_token <= 10U;
}
inline void resolve_moe_decode_dot2(Options& o, bool qualified_target, bool paired, std::string& error) {
    o.moe_decode_dot2 = false;
    const auto* dot2 = o.product_profile.find("moe_decode_dot2");
    if (!dot2 || dot2->value != "1" || !(profile::applied(dot2->status) ||
        dot2->status == profile::Status::explicit_env || dot2->status == profile::Status::explicit_cli)) return;
    const auto tier = o.product_profile.profile;
    o.moe_decode_dot2 = (tier == profile::Name::fast || tier == profile::Name::turbo) && !o.baseline &&
        qualified_target && o.moe_wave_rows && !o.mtp.enabled && (!o.http_serve || pinned_http_single_route(o)) &&
        !o.http_batch && o.serving_tensor_cohort_rows == 1U && o.serving_concurrency == 1U && !paired;
    if (!o.moe_decode_dot2)
        error = "STRIX_MOE_DECODE_DOT2=1 requires FAST/TURBO serial wave-row decode on a qualified target without MTP";
}
inline void resolve_qsa_decode_split_k(Options& o, bool qualified_target, bool paired, std::string& error) {
    o.qsa_decode_split_k = false;
    const auto* entry = o.product_profile.find("qsa_decode_split_k");
    if (!entry || entry->value == "0") return;
    if (entry->value != "1") {
        error = "STRIX_QSA_DECODE_SPLIT_K expects 0 or 1";
        return;
    }
    const auto tier = o.product_profile.profile;
    o.qsa_decode_split_k = (tier == profile::Name::fast || tier == profile::Name::turbo) && !o.baseline &&
        qualified_target && !paired && o.execution.mode == DecodeExecutionMode::eager &&
        (!o.http_serve || pinned_http_single_route(o)) && !o.http_batch &&
        o.serving_tensor_cohort_rows == 1U && o.serving_concurrency == 1U &&
        !o.qsa_hierarchical_selection && o.qsa_gqa_heads_per_block == 1U;
    // MTP: one-row decode and the 2/4/8-row verify windows take the head-grouped split-K (qsa-decode-split-k-v2).
    if (!o.qsa_decode_split_k)
        error = "STRIX_QSA_DECODE_SPLIT_K=1 requires FAST/TURBO eager single-request decode on a qualified target without grouped QSA";
}

// One eager target covers the prompt, decode and verification rows.
// Resolve before any route-dependent profile exports or workspace estimates.
inline void admit_moe_target(RequestedOptions& request, const ModelContract& model,
                              const gguf::FileInfo& info, const ModelManifest& manifest) {
    auto& o = request.options;
    bind_moe_expansion(o, model);
    const auto& width = o.product_profile.moe_expansion;
    if (!width.active() && !serial_moe_http(o)) return;
    if (request.paired_prefill) throw std::invalid_argument("--moe-topk cannot use paired prefill");
    const auto& env = request.environment;
    if ((!o.supplied_options.contains("--prefix-cache") && env.contains("STRIX_PREFIX_CACHE") &&
         !env_is(env, "STRIX_PREFIX_CACHE", "0")) ||
        (!o.supplied_options.contains("--session-cache") && env.contains("STRIX_SESSION_CACHE") &&
         !env_is(env, "STRIX_SESSION_CACHE", "0")))
        throw std::invalid_argument("--moe-topk requires prefix and session caches off");
    if (!width.active()) return;
    qwen_lever::validate_expansion_inputs(model, info, manifest);
    std::string missing = "expert geometry";
    if (!qwen_lever::routed_expert_triplets(model, manifest, width.plan, &missing))
        throw std::invalid_argument("--moe-topk requires an admitted router and separate gate, up and down tensors at " + missing);
    // The serial comparison runs the prompt one token at a time. Even with
    // no fast components, tiled QSA can shorten its budget and GDN can take
    // the chunked recurrence. Bind the same exact prompt on every request.
    const bool windowed = o.mtp.enabled || o.known_prefix_window;
    if (windowed) o.prefill_exact_fp16 = true;
    // Keep the user's base tier and independent levers. An incompatible
    // automatic proposal is withdrawn before publishing the profile. Never
    // silently lower an explicit request.
    for (auto& entry : o.product_profile.entries) {
        const auto name = entry.lever->name;
        const bool prompt = windowed && (name == "qsa_budget" || name == "qsa_union_cap" ||
            std::any_of(kPrefillOptions.begin(), kPrefillOptions.end(), [&](const auto& opt) { return opt.name == name; }));
        if (!prompt && name != "moe_route_prune" && name != "moe_decode_dot2" && name != "decode_f32_residual" &&
            name != "moe_route_bf16") continue;
        const auto fallback = prompt ? entry.lever->off : entry.lever->builtin;
        if (entry.value.empty() || entry.value == fallback ||
            (name == "qsa_budget" && entry.value == entry.lever->builtin)) continue;
        if (qwen_entry_explicit(entry) || entry.cli_override)
            throw std::invalid_argument("--moe-topk conflicts with " + std::string(name));
        entry.status = qwen::profile::Status::pending;
        entry.target = entry.value;
        entry.value = std::string(fallback);
        entry.reason = prompt ? "MoE verification requires serial-equivalent prompt arithmetic" :
            "MoE expansion requires unpruned BF16 reference routing and experts";
        if (!entry.ladder.empty()) entry.ladder += " / declined by route: " + entry.reason + " -> default=" + entry.value;
        request.environment.erase(std::string(entry.lever->env));
    }
    for (const char* key : {"STRIX_MOE_ROUTES_IN", "STRIX_MOE_ROUTES_OUT", "STRIX_MOE_ROUTE_NULL",
                            "STRIX_RTX_EXPORT_STATE", "STRIX_QRTX_STEP_DUMP"})
        if (const auto it = env.find(key); it != env.end() && !it->second.empty())
            throw std::invalid_argument(std::string("--moe-topk excludes capture and replay: ") + key);
    if (env_is(env, "STRIX_MOE_ROUTE_STATS", "1"))
        throw std::invalid_argument("--moe-topk excludes route capture statistics");
    for (const char* key : {"STRIX_QPF2K_MOE_ROUTE_PRUNE", "STRIX_MOE_DECODE_DOT2", "STRIX_MOE_H32_IMAGE",
                            "STRIX_MOE_EXPERT_GEMM", "STRIX_QPF2K_MOE_ROUTE_BF16", "STRIX_IU4R_A8_EXPERTS"})
        if (const auto it = env.find(key); it != env.end() && !it->second.empty() &&
            it->second != "0" && it->second != "off")
            throw std::invalid_argument(std::string("--moe-topk requires reference expert arithmetic: ") + key);
}

inline EffectiveConfig resolve_effective_config(const RequestedOptions& request,
    const ModelContract& model, const gguf::FileInfo& info, const ModelManifest& manifest,
    std::string_view content, const PrefillCapabilities& capabilities, const PrefillMemory& memory) {
    // Stage proposals locally. Route admission needs resolved prefill/serving
    // options and model writers; no candidate reaches process switch readers yet.
    auto proposed = request;
    admit_moe_target(proposed, model, info, manifest);
    admit_product_profile(proposed.options);
    const auto h32 = proposed.environment.find("STRIX_MOE_H32_IMAGE");
    const auto tap = proposed.environment.find("STRIX_IU4_TAP_DIR");
    const bool h32_requested = h32 != proposed.environment.end() && !h32->second.empty() && h32->second.front() == '1';
    const bool tap_requested = tap != proposed.environment.end() && !tap->second.empty();
    // Candidates whose quality gate is pending stay outside public resolution: they run only under the shared pending
    // admission (--allow-pending / STRIX_QWEN_PROFILE_ALLOW_PENDING=1), as gate and timing runs need them.
    const bool pending_allowed = proposed.options.product_profile_inputs.allow_pending ||
        env_is(proposed.environment, "STRIX_QWEN_PROFILE_ALLOW_PENDING", "1");
    {   // The H32 images and the W4A4 / fused expert body of the request's environment (HTTP startup and CLI alike).
        const auto gemm = proposed.environment.find("STRIX_MOE_EXPERT_GEMM");
        require_prompt_moe_switch_tier(proposed.options, h32_requested ? "1" : nullptr,
            gemm == proposed.environment.end() ? nullptr : gemm->second.c_str(), pending_allowed);
    }
    for (auto& entry : proposed.options.product_profile.entries) {
        if (entry.lever->name != "moe_kquant_bf16_activation" || (entry.value != "1" && entry.value != "2") ||
            (!h32_requested && !tap_requested && pending_allowed)) continue;
        entry.status = qwen::profile::Status::pending;
        entry.value = std::string(entry.lever->builtin);
        entry.target = std::string(entry.lever->target);
        entry.reason = h32_requested ? "H32 expert image requested" : tap_requested ? "FP32 activation calibration requested"
                                                                                    : "gate v2 pending (--allow-pending runs it)";
    }
    const bool rstate_baseline = proposed.options.baseline || env_is(proposed.environment, "STRIX_BASELINE", "1");
    const auto rstate_env_it = proposed.environment.find(kRecurrentStateEnv);
    const auto rstate_accum_it = proposed.environment.find(kRecurrentStateAccumEnv);
    const char* raw_rstate = rstate_env_it == proposed.environment.end()
        ? (model.recurrent_state != RecurrentStateType::f32 ? recurrent_state_type_name(model.recurrent_state) : nullptr)
        : rstate_env_it->second.c_str();
    const char* raw_rstate_accum = rstate_accum_it == proposed.environment.end()
        ? (model.recurrent_state_cadence != RecurrentStateCadence::row ? recurrent_state_cadence_name(model.recurrent_state_cadence) : nullptr)
        : rstate_accum_it->second.c_str();
    const auto rstate_policy = recurrent_state_policy_for_tier(
        proposed.options.product_profile.profile, rstate_baseline, raw_rstate, raw_rstate_accum);
    auto resolved_model = model;
    resolved_model.recurrent_state = rstate_policy.type;
    resolved_model.recurrent_state_cadence = rstate_policy.cadence;
    if (const auto* prune = proposed.options.product_profile.find("moe_route_prune");
        prune && prune->status == qwen::profile::Status::pending)
        proposed.environment.erase(std::string(prune->lever->env));
    qwen::profile::propose_exports(proposed.options.product_profile, [&](const char* key, const char* value) {
        if (!qwen::profile::metadata_environment(key)) proposed.environment[key] = value;
        return true;
    });
    auto charged_memory=memory;
    if(memory.estimate && env_is(proposed.environment,"STRIX_QPF2K_MOE_DIRECT_B","1"))charged_memory.estimate=[&](const Options& options) {
        auto r=memory.estimate(options);
        const auto p=moe_direct_b_policy(options,proposed.environment,manifest,capabilities.fp16_operands);
        charge_moe_direct_b(r,p);
        return r;
    };
    // Integer W4A4 expert images (STRIX_MOE_EXPERT_GEMM=w4a4): charged whenever requested (an upper bound when the route
    // later declines the body), as a named device owner like the direct-B planes.
    if(charged_memory.estimate && env_is(proposed.environment,"STRIX_MOE_EXPERT_GEMM","w4a4"))
        charged_memory.estimate=[inner=charged_memory.estimate,&manifest](const Options& options) {
            auto r=inner(options);
            const auto extra=strix::moe_w4a4::plan(manifest,prompt_moe_w4a4_plan_request(options)).bytes;
            if(!extra) return r;
            r.runtime_payload=prefill_checked_add(r.runtime_payload,extra);
            if(!r.owners.empty()) {
                r.owners["moe_w4a4_images"]=extra;
                r.device_base=prefill_checked_add(r.device_base,extra);
            }
            return r;
        };
    // Grouped WMMA K-quant prompt envelope: its pass scratch (strix/moe_prompt_pass_plan.hpp envelope_layout) at the pass
    // the call reaches, FP32 slots (the upper bound of the BF16 slot image). A named device owner like the W4A4 images.
    if(charged_memory.estimate) {
        const auto pass_it=proposed.environment.find("STRIX_MOE_PROMPT_PASS_ROWS");
        const unsigned pass_rows=strix::moe_prompt_pass::rows_for_name(
            pass_it==proposed.environment.end()?std::string_view{}:std::string_view(pass_it->second));
        charged_memory.estimate=[inner=charged_memory.estimate,&model,pass_rows](const Options& options) {
            auto r=inner(options);
            const auto top_k = moe::execution_top_k(options.product_profile.moe_expansion.plan,
                                                    model.num_experts_per_token, model.num_experts);
            if(!options.prompt_moe_wmma||options.known_prefix_prefill_rows<16U||
               options.known_prefix_prefill_rows>strix::known_prefill_max_rows||!model.num_experts||model.num_experts>512U||
               !top_k||top_k>moe::kMaxExpandedTopK||model.hidden_size>65536U||
               model.moe_intermediate_size>65536U)
                return r;
            const auto extra=strix::moe_prompt_pass::envelope_scratch_bytes(options.known_prefix_prefill_rows,pass_rows,
                static_cast<unsigned>(model.hidden_size),static_cast<unsigned>(model.moe_intermediate_size),
                static_cast<unsigned>(model.num_experts),static_cast<unsigned>(top_k));
            r.runtime_payload=prefill_checked_add(r.runtime_payload,extra);
            if(!r.owners.empty()) {
                r.owners["moe_kquant_prompt_pass"]=extra;
                r.device_base=prefill_checked_add(r.device_base,extra);
            }
            return r;
        };
    }
    auto result=resolve_prefill_effective_config(proposed,resolved_model,info,manifest,content,capabilities,charged_memory);
    result.recurrent_state=resolved_model.recurrent_state;
    result.recurrent_state_cadence=resolved_model.recurrent_state_cadence;
    resolve_serve_prefill(result,resolved_model,content,capabilities,memory,proposed.environment,info,manifest);
    resolve_session_defaults(result.options,resolved_model,request.environment,memory.available);
    resolve_prefix_defaults(result.options,resolved_model,request.environment,memory.available);
    resolve_http_session_ram(result,memory);
    auto& o = result.options;
    for (auto& entry : o.product_profile.entries) {
        const auto name = entry.lever->name;
        if (entry.value != "1" && !(entry.value == "2" && name == "moe_kquant_bf16_activation")) continue;
        const bool moe_declined = name == "moe_bf16_code" && !(o.prompt_moe_components & kFastPrefillMoeBf16Code);
        const bool activation_declined = name == "moe_kquant_bf16_activation" &&
            !(o.prompt_moe_components & kFastPrefillMoeKQuantBf16Activation);
        const bool q8_declined = name == "q8_bf16" && !(o.capability_prompt_f16 & kFastPrefillCapQ8Bf16);
        if (!moe_declined && !activation_declined && !q8_declined) continue;
        entry.status = qwen::profile::Status::pending;
        entry.value = std::string(entry.lever->builtin);
        entry.target = std::string(entry.lever->target);
        entry.reason = moe_declined ? "requires FAST/TURBO K-quant grouped WMMA prompt with the prefill master enabled" :
            activation_declined ? "requires TURBO K-quant WMMA prefill with FP16 gate/up and the prefill master enabled" :
            "requires an admitted FAST/TURBO Q8 WMMA prompt family with the prefill master enabled";
    }
    // A profile proposal may fall back to builtin storage. Explicit requests
    // retain the hard-refusal contract, including native CLI precedence.
    const bool profile_route = moe_route_bf16_profile_owned(o);
    std::string route_error;
    resolve_moe_route_bf16(o, result.environment, result.gsq_owner, capabilities.fp16_operands, route_error);
    if (o.prefill_moe_route_bf16 && !(result.gsq_owner ? moe_gsq_route_writer_supported(model, manifest) :
                                                         moe_da16_writer_supported(model, manifest))) {
        o.prefill_moe_route_bf16 = false;
        o.prefill_moe_route_bf16_reason = result.gsq_owner ? "unsupported GSQ down writer format" :
                                                             "unsupported DA16 geometry or writer format";
        route_error = "MoE route BF16 candidate declined: " + o.prefill_moe_route_bf16_reason;
    }
    // The capability prompt route's K-quant envelope has its own writer/merge pair for the same storage request.
    const bool kquant_route16 = resolve_moe_kquant_route16(o, result.environment, manifest);
    if (kquant_route16 || (o.prompt_moe_w4a4 && o.prompt_capability)) route_error.clear();  // W4A4 owns the prompt MoE
    {   // H32 IQ4_NL expert images of the prompt MoE (TURBO, explicit until its gate): after the BF16 slot request, which it
        // clears on this route.
        const auto it = result.environment.find("STRIX_MOE_H32_IMAGE");
        const bool requested = it != result.environment.end() && !it->second.empty() && it->second.front() == '1';
        const auto receipt = resolve_prompt_moe_h32(o, manifest, requested);
        if (requested) {
            static const bool noted = [&] { std::cerr << "prompt MoE:" << receipt << '\n'; return true; }();
            (void)noted;
        }
    }
    {   // all-on record: BF16 route storage (and with it I8) needs the certified DA16 merge+commit tail
        static const bool noted = [&] {
            strix::profile::all_on::engaged("STRIX_QPF2K_MOE_ROUTE_BF16", o.prefill_moe_route_bf16 || kquant_route16,
                o.prefill_moe_route_bf16_reason, std::cerr);
            strix::profile::all_on::engaged("STRIX_PREFILL_MOE_ROUTE_I8", o.prefill_moe_route_bf16,
                "needs MoE route BF16 storage", std::cerr);
            return true;
        }();
        (void)noted;
    }
    if (profile_route && !o.prefill_moe_route_bf16 && !kquant_route16) {
        for (auto& entry : o.product_profile.entries) if (entry.lever->name == "moe_route_bf16") {
            entry.status = qwen::profile::Status::pending;
            entry.target = std::string(entry.lever->target);
            entry.value = std::string(entry.lever->builtin);
            entry.reason = o.prefill_moe_route_bf16_reason;
            if (!entry.ladder.empty()) entry.ladder += " / declined by route: " + entry.reason + " -> default=" + entry.value;
            result.environment.erase(std::string(entry.lever->env));
        }
    } else if (!route_error.empty()) result.error = std::move(route_error);
    for (auto& entry : o.product_profile.entries) {
        if (entry.lever->name != "moe_route_prune") continue;
        if (!profile::applied(entry.status)) {
            static const bool noted = [&] {
                strix::profile::all_on::engaged("STRIX_QPF2K_MOE_ROUTE_PRUNE", false,
                    entry.reason.empty() ? "not applied by the product profile" : entry.reason, std::cerr);
                return true;
            }();
            (void)noted;
            continue;
        }
        // An explicit request still reaches the launcher's existing hard checks.
        std::string_view refusal = moe_da16_route_refusal(o, result.environment, result.gsq_owner, capabilities.fp16_operands);
        if (request.paired_prefill) refusal = "pair prefill is unsupported";
        else if (o.prefill_exact_fp16 || (result.environment.contains("STRIX_PREFILL_EXACT_FP16") &&
                 result.environment.at("STRIX_PREFILL_EXACT_FP16") == "1"))
            refusal = "prefill-exact-fp16 disables route pruning";
        else if (refusal.empty() && !moe_da16_writer_supported(model, manifest))
            refusal = "unsupported DA16 geometry or writer format";
        else if (refusal.empty() && (!env_is(result.environment, "STRIX_QPF2K_MOE_MC", "1") ||
                 !env_is(result.environment, "STRIX_QPF2K_MOE_DA16", "1") ||
                 !env_is(result.environment, "STRIX_QPF2K_MOE_ROUTE", "14")))
            refusal = "certified DA16 merge+commit schedule is inactive";
        if (refusal.empty()) break;
        {
            static const bool noted = [&] {
                strix::profile::all_on::engaged("STRIX_QPF2K_MOE_ROUTE_PRUNE", false, refusal, std::cerr);
                return true;
            }();
            (void)noted;
        }
        entry.status = qwen::profile::Status::pending;
        entry.target = entry.requested;
        entry.value = entry.lever->builtin;
        entry.reason = refusal;
        entry.ladder += " / declined by route: " + entry.reason + " -> default=" + entry.value;
        entry.ladder_lowered = true;
        result.environment.erase(std::string(entry.lever->env));
        result.environment[std::string(profile::turbo::kCacheNamespaceEnv)] = o.product_profile.cache_namespace();
        break;
    }
    const bool partitioned = request.paired_prefill || request.lockstep;
    resolve_moe_decode_dot2(o, capabilities.target_qualified, partitioned, result.error);
    if (result.error.empty()) resolve_qsa_decode_split_k(o, capabilities.target_qualified, partitioned, result.error);
    if (request.lockstep && request.options.execution.mode == DecodeExecutionMode::graph) {
        auto& schedule = result.graph_decode ? *result.graph_decode : o;
        // Graph aggregate status replaces eager D1. Never select eager-only
        // arithmetic for the device-input executor, including on FAST/TURBO.
        schedule.prompt_capability = false;
        auto graph_profile = resolve_capability_profile(schedule, model, info, manifest,
            qwen_lever::Mode::exact, capabilities.a8_runtime, false);
        schedule.deferred_moe_status = false;
        if (!graph_profile.automatic_applied || !schedule.moe_wave_rows)
            throw std::invalid_argument("graph did not admit exact expert wave rows");
        if (!result.graph_decode) result.organization = std::move(graph_profile);
    }
    const auto direct=moe_direct_b_policy(o,result.environment,manifest,capabilities.fp16_operands);
    o.prefill_moe_direct_b_requested=direct.requested;
    o.prefill_moe_direct_b=direct.effective;
    o.prefill_moe_direct_b_reason=direct.reason;
    o.prefill_moe_direct_b_bytes=direct.effective?direct.bytes:0;
    // The integer W4A4 expert body on the fast-prefill MoE of the qualified route (the capability route resolved its own
    // in resolve_capability_profile): same switch, same plan, same loader.
    if(o.prompt_moe_w4a4_request&&!o.prompt_capability) {
        const auto pair=numerical_profile_pair(o);
        const bool fast_moe=numerical_profile_fast_prefill(pair.prefill)&&(pair.fast_components&kFastPrefillMoe)!=0U&&
            o.known_prefix_window&&o.known_prefix_full_rows&&!o.prefill_moe_route_bf16&&capabilities.fp16_operands;
        const auto receipt=resolve_prompt_moe_w4a4(o,manifest,fast_moe,"no-fast-prefill-moe");
        static const bool noted=[&]{std::cerr<<"fast-prefill MoE:"<<receipt<<"\n";return true;}();
        (void)noted;
    }
    // The deferred MTP levers default OFF under YaRN: publish the run's rotary mode before any of them is read.
    strix::spec::MtpRotaryInput::publish(o.rotary.mode() == RotaryMode::yarn);
    {   // all-on record (one process-once site per lever)
        static const bool noted = [&] {
            strix::profile::all_on::engaged("STRIX_QPF2K_MOE_DIRECT_B", direct.effective, direct.reason, std::cerr);
            strix::profile::all_on::engaged("STRIX_MTP_DEVICE_HANDOFF", o.mtp.enabled, "no MTP route", std::cerr);
            static_cast<void>(hip_mtp_continuation_enabled());
            strix::profile::all_on::engaged("STRIX_MTP_SAMPLED_ACCEPT", o.http_serve || (o.mtp.enabled && o.mtp.sample_temperature > 0.0),
                o.mtp.enabled ? "greedy decoding has no sampled acceptance" : "no MTP route", std::cerr);
            return true;
        }();
        (void)noted;
    }
    if (o.product_profile.moe_expansion.active() &&
        (o.numerical_profile != DecodeNumericalProfile::exact_v5 || numerical_profile_pair(o).split() ||
         numerical_profile_pair(o).fast_components ||
         o.q4k_a8g32_gate_up || o.grouped_exact_q51_down || o.q51_slot_parallel_down ||
         o.moe_decode_dot2 || o.moe_h32_stage || o.qwen_decode_f32_residual || o.prefill_moe_route_bf16 ||
         !o.rot_lut_pack.empty() || o.turbo.rotated_a8_experts || o.prefix_cache_host_bytes || o.session_management_requested))
        throw std::invalid_argument("--moe-topk final route is incompatible with the BF16 target");
    if (o.product_profile.moe_expansion.active()) {
        // Use the ordinary allocator's checked geometry. The optional shared
        // gate is independent of the selected routed weights.
        ExecutionBufferRequest buffers;
        buffers.moe_expansion = o.product_profile.moe_expansion.plan;
        buffers.parallel_moe_router = o.parallel_moe_router;
        buffers.moe_route_validation = o.parallel_moe_router;
        buffers.moe_wave_rows = o.moe_wave_rows;
        const auto plan = build_serial_execution_buffer_plan(model, buffers);
        o.product_profile.moe_expansion.workspace = {
            plan.route_index_bytes, plan.route_weight_bytes, plan.router_workspace_bytes, plan.mlp_intermediate_bytes,
            o.wave_moe_router_topk ? "wave" : o.ranked_moe_router_topk ? "ranked" :
                o.parallel_moe_router ? "parallel" : "serial", o.moe_wave_rows};
    }
    if (!result.error.empty()) result.admitted = false;
    if (o.http_serve && !o.baseline && o.prefix_cache && o.prefix_cache_host_bytes &&
        !o.prefix_cache_block_rows_explicit && o.known_prefix_prefill_rows >= 1024 &&
        o.known_prefix_prefill_rows % 1024 == 0) {
        // The single tiled-MTP route also keeps the row-class checkpoint at a prompt's class end
        // (qwen_row_class_point), which must sit on the cache grid: its unit is the 128-row class grid
        // (every 1024 and full-T boundary stays on it). STRIX_PREFIX_CACHE_ROW_CLASS=0 keeps 1024.
        o.prefix_cache_block_rows = legacy_budget_block_rows(o.http_batch, o.prefix_cache_contract, o.mtp.enabled,
            env_is(result.environment, "STRIX_PREFIX_CACHE_ROW_CLASS", "0"), qwen_row_class_grid);
        result.sources["--prefix-cache-block-rows"] = OptionSource::automatic;
    }
    {
        const auto mode_it = result.environment.find("STRIX_SERVE_COHORT_REGIMES");
        const auto costs_it = result.environment.find("STRIX_SERVE_COHORT_REGIME_COSTS");
        const std::string_view mode_env = mode_it == result.environment.end()
            ? std::string_view{} : std::string_view(mode_it->second);
        const std::string_view costs_env = costs_it == result.environment.end()
            ? std::string_view{} : std::string_view(costs_it->second);
        // Offline effective-config inspection does not open a HIP device: when no runtime device name was queried,
        // fall back to the compile-time target arch and record that it is assumed (serving passes runner.gpu_arch()).
        const bool has_runtime_arch = !request.runtime_gpu_arch.empty();
        const std::string_view resolved_arch = has_runtime_arch
            ? qwen::normalize_gpu_arch(request.runtime_gpu_arch)
            : std::string_view(hip::arch::Tuning::value.name);
        result.virtual_kv = session::plan_sparse_decode_kv(
            o.virtual_kv, resolved_arch == "gfx1151", o.context_tokens, model.full_attention_layers,
            model.indexer_compress_ratio, model.indexer_budget, model.kv_heads * model.head_dim * 4U);
        result.cohort_regimes_gpu_arch = std::string(resolved_arch);
        result.cohort_regimes_gpu_arch_assumed = !has_runtime_arch;
        result.cohort_regimes = qwen::resolve_cohort_regimes(
            o.baseline || env_is(result.environment, "STRIX_BASELINE", "1"),
            model.name, o.product_profile.profile, mode_env, costs_env, resolved_arch);
    }
    return result;
}
// Only the initial cgroup namespace and a hierarchy-root mount expose all ancestors.
// Linux include/linux/proc_ns.h: PROC_CGROUP_INIT_INO = 0xEFFFFFFB (4026531835).
// PID 1 namespace equality is insufficient: PID 1 can itself be in a container.
inline void intersect_cache_cgroup_limits(PrefillMemory& result, const std::string& groups,
    const std::filesystem::path& root, std::string_view mountinfo={},
    std::string_view self_namespace={}) {
    result.cache_limits_known=false;
    if(self_namespace!="cgroup:[4026531835]") return;
    std::istringstream group_lines(groups); std::string line, membership;
    while(std::getline(group_lines,line)) {
        const auto first=line.find(':');
        const auto second=first==std::string::npos?first:line.find(':',first+1);
        if(second==std::string::npos) return;
        const auto controllers=","+line.substr(first+1,second-first-1)+",";
        if(controllers.find(",memory,")!=std::string::npos) return; // v1 owns memory, including hybrid
        if(line.starts_with("0::/")) {
            if(!membership.empty()) return;
            membership=line.substr(3);
        }
    }
    if(membership.empty()) return;
    std::string mount_root;
    std::istringstream mounts{std::string(mountinfo)};
    while(std::getline(mounts,line)) {
        const auto separator=line.find(" - cgroup2 ");
        if(separator==std::string::npos) continue;
        std::istringstream fields(line.substr(0,separator));
        std::string id,parent,device,mapped,point;
        if(!(fields>>id>>parent>>device>>mapped>>point)) return;
        if(point!="/sys/fs/cgroup") continue;
        if(!mount_root.empty()) return;
        mount_root=mapped;
    }
    if(mount_root!="/") return; // subtree mounts conceal possibly limiting parents
    const auto safe=[](const std::filesystem::path& path) {
        for(const auto& part:path) if(part=="." || part=="..") return false;
        return true;
    };
    if(!safe(membership)) return;
    const auto relative=membership.substr(1);
    auto path=root/relative;
    if(relative.empty()) path=root;
    for(;;) {
        if(path==root) {
            std::error_code error1,error2;
            const bool has_limit=std::filesystem::exists(path/"memory.max",error1);
            const bool has_current=std::filesystem::exists(path/"memory.current",error2);
            if(has_limit || has_current || error1 || error2) return;
            break; // the global root has no memory controller files
        }
        const auto [limit,status]=read_linux_uma_text(path/"memory.max");
        const auto [current,current_status]=read_linux_uma_text(path/"memory.current");
        if(status!=LinuxUmaReadStatus::read || current_status!=LinuxUmaReadStatus::read) return;
        try {
            const auto token=[](const std::string& value) { return value.substr(0,value.find_first_of("\r\n \t")); };
            const auto used=parse_u64(token(current),"cgroup memory.current");
            if(token(limit)!="max") {
                const auto maximum=parse_u64(token(limit),"cgroup memory.max");
                if(used>maximum || !result.usable_ceiling) return;
                result.usable_ceiling=std::min(*result.usable_ceiling,maximum);
                if(result.cache_available) result.cache_available=std::min(*result.cache_available,maximum-used);
            }
        } catch(const std::exception&) { return; }
        if(path==root) break;
        path=path.parent_path();
    }
    result.cache_limits_known=true;
}
// Bind the independent host and GTT readings to the same runtime selection. Inspection can
// query an existing binding, but never initializes HIP or infers qualification from a profile.
inline void bind_prefill_observation(PrefillMemory& result, PrefillCapabilities& capabilities,
                                     const deploy::DeviceFacts& facts, const device::Bound* bound) {
    const auto view = device::resolve_uma(bound ? bound->budget : device::MemoryBudget{},
                                          result.total, result.available, facts.gtt_total_bytes);
    result.total = view.host_total;
    result.available = view.host_available;
    if (result.usable_ceiling) result.usable_ceiling = std::min(result.usable_ceiling, result.total);
    if (result.cache_available) result.cache_available = std::min(result.cache_available, result.available);
    result.uma_policy = view.prefill;
    result.gtt_limit = view.aperture;
    result.gtt_used = facts.gtt_used_bytes;
    result.gfx_target = facts.gfx_target_version;
    capabilities.target_qualified = facts.unified && !facts.source.starts_with("test-memory-override") &&
        device::qualified_hip_uma(bound, facts.gfx_target, 0);
    capabilities.fp16_operands = capabilities.target_qualified;
}

// Read sysfs only when one unambiguously selected KFD GPU is visible. Ambiguous
// visibility is unknown capacity and declines; HIP is never initialized here.
inline PrefillMemory observe_prefill_memory(PrefillCapabilities& capabilities, bool cache_limits=false) {
    PrefillMemory result;
    capabilities.target_qualified = capabilities.fp16_operands = false;
    (void)cache_limits;
    const auto observed = observe_linux_uma_memory();
    if (observed.memory.observation_identity) {
        result.available = observed.memory.mem_available_bytes;
        result.total = observed.memory.mem_total_bytes;
        result.observation_id=observed.memory.observation_identity;
        result.end_steady_ns=observed.begin_steady_ns;
        result.usable_ceiling=result.total; result.cache_available=result.available;
        if(result.total && result.available && *result.available<=*result.total) result.resident=*result.total-*result.available;
    }
#ifdef __linux__
    if(cache_limits) {
    // Cache admission must intersect cgroup limits. Unknown v1/delegated layouts
    // decline cache admission; they do not change incumbent context/slot sizing.
    const auto [groups,group_status]=read_linux_uma_text("/proc/self/cgroup");
    const auto [mounts,mount_status]=read_linux_uma_text("/proc/self/mountinfo");
    std::error_code self_error;
    const auto self_ns=std::filesystem::read_symlink("/proc/self/ns/cgroup",self_error);
    if(group_status==LinuxUmaReadStatus::read && mount_status==LinuxUmaReadStatus::read)
        intersect_cache_cgroup_limits(result,groups,"/sys/fs/cgroup",mounts,
            self_error?"":self_ns.string());
    }
    const auto page = ::sysconf(_SC_PAGESIZE);
    if (page > 0) result.ple_reclaim_page = static_cast<std::uint64_t>(page);
    const auto* bound = device::hip_bound();
    if (!bound)
        for (const char* name : {"HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"})
            if (const char* value = strix::envcfg::lookup_unrecorded(name); value && *value) {
                bind_prefill_observation(result, capabilities, {}, nullptr);
                return result;
            }
    bind_prefill_observation(result, capabilities, deploy::probe_device(), bound);
#endif
    return result;
}
inline std::string effective_config_route_notice(const EffectiveConfig& config) {
    if (!config.options.suppressed_yarn_request.empty())
        return "Qwen baseline: suppressed YaRN request (" + config.options.suppressed_yarn_request + "); rotary=native\n";
    if (config.options.rotary.mode() == RotaryMode::yarn && config.admitted)
        return "Qwen experimental YaRN: factor=" + std::to_string(config.options.rotary.factor()) +
            " context=" + std::to_string(config.options.context_tokens) + " T=" +
            std::to_string(config.options.known_prefix_prefill_rows) + "; qualification=experimental; verified PLE credit=" +
            std::to_string(config.ple_reclaim_credit) + " bytes\n";
    const auto prefix = !config.options.baseline && (config.options.http_serve || config.options.prefix_cache_reason == "disabled") && config.options.prefix_cache_source == "off"
        ? "prefix cache: off (" + config.options.prefix_cache_reason + ")\n" : std::string{};
    const auto session = (config.options.http_serve || config.options.supplied_options.contains("--http-serve") ||
        config.options.supplied_options.contains("--session-cache")) && !config.options.session_cache
        ? "session cache: off (" + config.options.session_off_reason + ")\n" : std::string{};
    if (!session.empty() || !prefix.empty()) return session + prefix;
    if (config.admitted) {
        std::string line = "Qwen auto-prefill: automatic T" + std::to_string(config.options.known_prefix_prefill_rows) +
            " context=" + std::to_string(config.options.context_tokens);
        line += "; reason=" + config.reason;
        if (const auto limit = env_tile_size("STRIX_PROMPT_TILE_MAX", config.environment); limit.rows)
            line += "; tile-max=" + std::to_string(limit.rows);
        if (config.t16k_policy_source)
            line += "; T16384 policy=" + std::string(*config.t16k_policy_source == OptionSource::automatic ? "automatic" : "explicit") +
                " threshold=" + std::to_string(t16k_prompt_threshold);
        if (!config.tile_fallback.empty()) line += "; " + config.tile_fallback;
        if (config.options.context_tokens > 8192U)
            line += "; unqualified-context (beyond qualified 8192; " +
                std::string(config.sources.contains("--unqualified-context") &&
                    config.sources.at("--unqualified-context") == OptionSource::automatic ? "automatic" : "explicit") + ")";
        if (!config.arithmetic_fallback.empty()) line += "; " + config.arithmetic_fallback + "; using dense-A8 tiled prefill";
        return line + "\n";
    }
    if (!config.error.empty()) return config.error + '\n';
    // The single-session MTP route keeps its explicit prefill and takes the automatic window dispatch fusion.
    if (config.reason == "explicit-route" && config.sources.contains("STRIX_DISPATCH_FUSE") &&
        config.sources.at("STRIX_DISPATCH_FUSE") == OptionSource::automatic)
        return "Qwen MTP route: STRIX_DISPATCH_FUSE=1 (automatic; STRIX_DISPATCH_FUSE=0 keeps the separate window launches)\n";
    if (config.reason == "baseline" || config.reason == "explicit-route") return {};
    return "Qwen auto-prefill declined: " + config.reason + "; using serial prefill\n";
}
inline std::string effective_config_notice(const EffectiveConfig& config) {
    const auto budget = config.options.resolved_qsa_prefill_budget.value_or(0U);
    const auto witness = budget ? "Qwen prefill QSA budget: ranked_slots=" + std::to_string(budget) +
        " local_tail=unchanged decode_verify=unchanged identity=" +
        prefill_identity_name(config.prefill_option_mask, budget) + "; qualification=in-progress\n" : std::string{};
    return witness + effective_config_route_notice(config);
}
inline std::vector<std::string> effective_prefill_argv(const Options& o) {
    std::vector<std::string> args{"--context", std::to_string(o.context_tokens)};
    if (const auto* row = o.product_profile.find("q8_decode_layout"))
        args.insert(args.end(), {"--q8-decode-layout", row->value});
    if (o.rotary.mode() == RotaryMode::yarn) args.insert(args.end(), {"--rope-yarn",std::to_string(o.rotary.factor())});
    if (o.prefill_exact_fp16) args.emplace_back("--prefill-exact-fp16");
    for (unsigned i = 0; i < kPrefillOptions.size(); ++i)
        if (o.prefill_disabled & prefill_option_bit(i)) args.insert(args.end(), {"--prefill-disable", std::string(kPrefillOptions[i].name)});
    if (o.unqualified_context) args.emplace_back("--unqualified-context");
    args.insert(args.end(), {"--execution-mode", o.execution.mode == DecodeExecutionMode::eager ? "eager" : "graph",
        "--residency", o.residency == HipModelResidencyMode::registered_file_mapping ? "register" : "copy",
        "--generate", std::to_string(o.generate_tokens)});
    if (o.parallel_hyper_mix) args.emplace_back("--parallel-hyper-mix");
    if (o.staged_hyper_projections) args.emplace_back("--staged-hyper-projections");
    if (o.fused_staged_hyper_mix) args.emplace_back("--fused-staged-hyper-mix");
    if (o.typed_hyper_projection) args.emplace_back("--typed-fused-hyper-projections");
    if (o.prefetch_typed_hyper_rows) args.emplace_back("--prefetch-typed-hyper-rows");
    if (o.prefetch_q8_hyper_output) args.emplace_back("--prefetch-q8-hyper-output");
    if (o.lane_chain_hyper_output) args.emplace_back("--lane-chain-hyper-output");
    if (o.prefetch_q8_qsa_input) args.emplace_back("--prefetch-q8-qsa-input");
    // Cache identity: caches never mix native and TURBO+ onfly weights (decode projections differ numerically).
    if (o.turbo.active()) args.insert(args.end(), {"--turbo-weights-identity", o.turbo.identity()});
    // Caches never mix the canonical and the FP32 residual layout (decode_f32_residual changes decode bits); absent when off.
    if (o.qwen_decode_f32_residual)
        args.insert(args.end(), {"--residual-precision-identity", std::string(residual_precision::kIdentity)});
    if (o.parallel_moe_router) args.emplace_back("--parallel-moe-router");
    if (o.wave_moe_router_topk) args.emplace_back("--wave-moe-router-topk");
    if (o.virtual_q8_gdn_input) args.emplace_back("--virtual-q8-gdn-input");
    if (o.prefetch_q8_gdn_input) args.emplace_back("--prefetch-q8-gdn-input");
    if (o.virtual_q8_gdn_output) args.emplace_back("--virtual-q8-gdn-output");
    if (o.deferred_moe_status) args.emplace_back("--deferred-moe-status");
    if (o.prefetch_q8_shared_expert) args.emplace_back("--prefetch-q8-shared-expert");
    if (o.q4k_a8g32_gate_up) args.emplace_back("--q4k-a8g32-gate-up");
    if (o.grouped_exact_q51_down) args.emplace_back("--grouped-exact-q51-down");
    if (o.virtual_q8_lm_head) args.emplace_back("--virtual-q8-lm-head");
    if (o.q51_slot_parallel_down) args.emplace_back("--q51-slot-parallel-down");
    if (o.batched_moe_activation) args.emplace_back("--batched-moe-activation");
    if (o.wave8_q8_gdn_input) args.emplace_back("--wave8-q8-gdn-input");
    if (o.wave8_q8_gdn_output) args.emplace_back("--wave8-q8-gdn-output");
    if (o.prefetch_q8_lm_head) args.emplace_back("--prefetch-q8-lm-head");
    if (o.wave8_q8_lm_head) args.emplace_back("--wave8-q8-lm-head");
    if (o.wave8_q8_qsa_output) args.emplace_back("--wave8-q8-qsa-output");
    if (o.prepared_eager) args.emplace_back("--prepared-eager");
    if (o.moe_shared_overlap) args.emplace_back("--moe-shared-overlap");
    if (o.gdn_islands) args.emplace_back("--gdn-islands");
    if (o.baseline) args.emplace_back("--baseline");
    args.insert(args.end(), {"--optimization-profile", o.optimization_profile == OptimizationProfile::automatic ? "auto" : "manual",
        "--numerical-profile", std::string(numerical_profile_name(o.numerical_profile))});
    if (o.known_prefix_window) args.emplace_back("--known-prefix-window");
    if (o.known_prefix_full_rows) args.emplace_back("--known-prefix-full-rows");
    if (o.known_prefix_rows_explicit) args.insert(args.end(), {"--known-prefix-rows", std::to_string(o.known_prefix_rows)});
    if (o.known_prefix_prefill_rows) args.insert(args.end(), {
        "--known-prefix-workspace-budget-bytes", std::to_string(o.known_prefill_workspace_budget),
        "--known-prefix-host-metadata-budget-bytes", std::to_string(o.known_prefill_metadata_budget),
        "--known-prefix-uma-budget-bytes", std::to_string(o.known_prefill_uma_budget),
        "--known-prefix-host-headroom-bytes", std::to_string(o.known_prefill_host_headroom),
        "--known-prefix-output-policy", o.known_prefix_output_policy == KnownWindowOutputPolicy::terminal_row ? "terminal-row" :
            o.known_prefix_output_policy == KnownWindowOutputPolicy::all_rows ? "all-rows" : "state-only"});
    if (o.known_prefix_window && !o.known_prefix_prefill_rows) args.insert(args.end(), {"--known-prefix-output-policy",
        o.known_prefix_output_policy == KnownWindowOutputPolicy::terminal_row ? "terminal-row" :
        o.known_prefix_output_policy == KnownWindowOutputPolicy::state_only ? "state-only" : "all-rows"});
    if (o.supplied_options.contains("--known-prefix-tail-rows") ||
        (o.automatic_prefill && o.known_prefix_ladder_tail_rows == std::vector<std::uint32_t>{256U,16U})) {
        std::string tails = o.known_prefix_tail_rows_off ? "none" : "";
        for (const auto rows : o.known_prefix_tail_rows) { if (!tails.empty()) tails += ','; tails += std::to_string(rows); }
        args.insert(args.end(), {"--known-prefix-tail-rows", std::move(tails)});
    }
    if (o.known_prefix_expert_union) args.emplace_back("--known-prefix-expert-union");
    if (o.known_window_router_rows) args.emplace_back("--known-window-router-rows");
    if (o.known_prefix_prefill_rows) args.insert(args.end(), {"--known-prefix-prefill-rows", std::to_string(o.known_prefix_prefill_rows)});
    if (o.prefill_numerical_profile) args.insert(args.end(), {"--prefill-numerical-profile", std::string(numerical_profile_name(*o.prefill_numerical_profile))});
    return args;
}
inline std::string yarn_json_error(std::string_view value) {
    std::ostringstream out;
    constexpr char hex[] = "0123456789abcdef";
    for (const char c : value) {
        const auto ch = static_cast<unsigned char>(c);
        if (ch == '"' || ch == '\\') out << '\\' << static_cast<char>(ch);
        else if (ch < 32U) out << "\\u00" << hex[ch >> 4U] << hex[ch & 15U];
        else out << static_cast<char>(ch);
    }
    return out.str();
}
inline serve::Json session_modes_json(const Options& o) {
    auto modes=serve::Json::object();
    for (const auto& [name,requested,effective] : {
        std::tuple{"tiled_suffix",o.session_tiled_suffix_requested,o.session_tiled_suffix},
        std::tuple{"mtp_fixed",o.session_mtp_fixed_requested,o.session_mtp_fixed}}) {
        auto mode=serve::Json::object();
        mode.set("requested",serve::Json(requested)); mode.set("effective",serve::Json(effective));
        mode.set("suppression",serve::Json(o.session_modes_suppression));
        mode.set("bit_changing",serve::Json(true));
        mode.set("qualification",serve::Json("draft-native-equality-unqualified"));
        modes.set(name,std::move(mode));
    }
    return modes;
}
inline std::string yarn_mtp_storage_receipt(const EffectiveConfig& config) {
    if (config.options.rotary.mode() != RotaryMode::yarn || !config.options.mtp.enabled ||
        !config.admission.contains("storage_ladder_step")) return {};
    std::string out = "\"yarn_mtp_storage\":{\n";
    bool first = true;
    for (const char* name : {"storage_ladder_step", "ple_rolling_positions", "ple_rolling_cap_bytes",
            "qsa_score_ring_rows", "prefill_pipe", "window_capacity_rows"})
    {
        out += (first ? "" : ",") + std::string("\"") + name + "\":" + std::to_string(config.admission.at(name));
        first = false;
    }
    for (const auto& [name,bytes]:config.admission)
        if (name.starts_with("refused_step_") || name.starts_with("registered_physical_"))
            out += ",\""+name+"\":"+std::to_string(bytes);
    out += ",\"tile_fallback\":"+serve::Json(config.tile_fallback).dump();
    return out + "},\n\"storage_ladder_step\":" + std::to_string(config.admission.at("storage_ladder_step")) + ",\n";
}
inline std::string effective_config_json(const EffectiveConfig& config) {
    const auto& o = config.options;
    std::ostringstream out;
    // Inspection status is separate from native identity serialization (zero bytes).
    if (o.rotary.mode() == strix::RotaryMode::yarn)
        out << "{\"rotary\":" << (config.rotary_identity.descriptor().mode() == RotaryMode::yarn ?
            config.rotary_identity.json() : o.rotary.json()) << ',';
    else out << "{\"rotary\":" << o.rotary.json(o.native_positions) << ',';
    out << "\"weight_plans\":" << serve::Json(strix::weight::family_plan_notice(config.weight_plans)).dump() << ',';
    if (o.moe_request.given()) out << "\"moe_expansion\":" << o.product_profile.moe_expansion.json().dump() << ',';
    out << "\"profile\":" << o.product_profile.json() << ',';
    out << "\"gdn_recurrent_state\":\"" << recurrent_state_type_name(config.recurrent_state) << "\",";
    out << "\"ple_paged_inflight_ios\":" << o.ple_paged_inflight_ios << ',';
    out << "\"q8_decode_layout\":\"" << q8_weight_projection_organization::decode_layout_name(qwen::profile::q8_layout(o.product_profile))
        << "\",\"q8_planes4_tensors\":" << o.q8_planes4_tensors << ',';
    if (config.virtual_kv)
        out << "\"virtual_kv\":" << serve::virtual_kv_json(*config.virtual_kv).dump() << ',';
    out << "\"kv\":" << o.kv.json() << ',';
    if (o.qwen_hc_q4_only)
        out << "\"hc_q4_pack_identity\":\"" << o.product_profile.decode_q4_pack_identity << "\",";
    if (!o.rot_lut_pack.empty())
        out << "\"rot_lut_pack\":{\"identity\":\"" << o.product_profile.rot_lut_pack_identity << "\",\"source\":\""
            << (o.rot_lut_source == o.model_path ? "model" : "checkpoint") << "\""
            << (o.product_profile.rot_lut_prompt_identity.empty() ? std::string() :
                ",\"prefill\":\"" + o.product_profile.rot_lut_prompt_identity + "\"")
            << "},";
    if (o.mtp.ngram_lookup_first) out << "\"mtp_ngram_draft_mode\":\"first\",";
    if (o.mtp.decode_policy.proposal_vocabulary_rows || o.mtp.decode_policy.confidence_cut) {
        out << "\"mtp_decode_policy\":{\"vocabulary_rows\":" << o.mtp.decode_policy.proposal_vocabulary_rows
            << ",\"quant\":\"" << (o.mtp.decode_policy.proposal_q4_0 ? "q4_0" : "native")
            << "\",\"confidence_cut\":" << o.mtp.decode_policy.confidence_cut.value_or(0.0F)
            << ",\"group_by_depth\":" << (o.mtp.decode_policy.group_by_depth ? "true" : "false") << "},";
    }
    if (o.mtp.confidence_depth.enabled())
        out << "\"mtp_confidence_cut\":" << *o.mtp.confidence_cut << ",\"mtp_confidence_max_candidates\":"
            << spec::MtpConfidenceDepth::max_candidates << ',';
    if (o.mtp.copy_wide_auto || !o.mtp.copy_wide_rows.empty() || !o.mtp.copy_wide_reason.empty()) {
        // The CLI and the server resolve the same sizes; the server uses them only while one request is live
        // (mtp_wide_copy_rows_effective, STRIX_MTP_SERVE_WIDE=0 turns them off there). "default": the served default
        // (apply_mtp_copy_wide_default), with its withdrawal reason when the resolved prompt route has no wide tail.
        std::string sizes;
        for (const auto rows : o.mtp.copy_wide_rows) sizes += (sizes.empty() ? "" : ",") + std::to_string(rows);
        const bool by_default = o.mtp.copy_wide_default || (!o.mtp.copy_wide_explicit && o.mtp.copy_wide_rows.empty());
        out << "\"mtp_copy_wide\":{\"requested\":\"" << (by_default ? "default" : o.mtp.copy_wide_auto ? "auto" : "explicit")
            << "\",\"rows\":\"" << sizes << "\",\"serve\":\"lone request\",\"reason\":"
            << serve::Json(o.mtp.copy_wide_reason.empty() ? std::string("explicit sizes") : o.mtp.copy_wide_reason).dump() << "},";
    }
    if (!o.suppressed_yarn_request.empty())
        out << "\"suppressed_yarn_request\":\"" << yarn_json_error(o.suppressed_yarn_request) << "\",";
    // YaRN preflight can verify a drop before device setup. Native inspection
    // retains its historical predicted-only serialization.
    out << yarn_mtp_storage_receipt(config);
    if (config.ple_rolling_h) {
        out << "\"ple_mode\":\"rolling\",\"ple_rolling_positions\":" << config.ple_rolling_h
            << ",\"ple_rolling_bound_bytes\":" << config.ple_rolling_bound
            << ",\"ple_rolling_cap_bytes\":" << config.ple_rolling_cap
            << ",\"ple_verified_credit_bytes\":" << (o.rotary.mode()==RotaryMode::yarn?config.ple_reclaim_credit:0U)
            << ",\"ple_credit_verification\":\"" << (o.rotary.mode()==RotaryMode::yarn && config.ple_reclaim_credit?"verified-pre-device-drop":"runtime-setup-required") << "\",";
    }
    if (o.rotary.mode() == RotaryMode::yarn) {
        out << "\"yarn_decode_route\":{\"requested\":\"" << (o.mtp.enabled?"mtp":"serial")
            << "\",\"effective\":\"" << (config.admitted?(o.mtp.enabled?"mtp":"serial"):"refused")
            << "\",\"source\":" << serve::Json(o.yarn_decode_source).dump()
            << ",\"gpu_qualified\":false,\"contract_version\":1,\"capacity\":" << o.context_tokens
            << ",\"verifier_requires_serial_rows\":true,\"predictor_position\":\"hidden-source\"},";
        if(o.mtp.enabled) out << "\"yarn_mtp_assets\":{\"target_content\":\"" << o.mtp.target_content
            << "\",\"sidecar_sha256\":\"" << o.mtp.sidecar_sha256 << "\",\"golden_sha256\":\"" << o.mtp.golden_sha256
            << "\",\"golden\":" << serve::Json(!o.mtp_bundle_path.empty() && o.mtp.golden.empty()?"pending-self-generation":o.mtp.golden).dump()
            << ",\"draft_chain\":" << (o.mtp.draft_chain?"true":"false") << ",\"draft_q4\":" << (o.mtp.draft_q4?"true":"false") << "},";
        out << "\"admission\":{";
        bool first = true;
        for (const auto& [name, bytes] : config.admission) {
            out << (first ? "" : ",") << '"' << name << "\":" << bytes;
            first = false;
        }
        out << "},";
    }
    // Default on: the record states the requested mode, admission and reason, including an explicit off.
    out << "\"mtp_history_copy\":" << mtp_history_copy_policy(o).dump() << ',';
    // Opt-in draft sources: reported when requested, so a configuration without them prints the same text as before.
    if (o.mtp.paged_lookup == lookup::PagedLookupMode::on)
        out << "\"mtp_paged_lookup\":" << mtp_paged_lookup_policy(o).dump() << ',';
    if (o.mtp.burst_depth || o.mtp.burst_feedback.requested)
        out << "\"mtp_burst_depth\":" << mtp_burst_depth_policy(o).dump() << ',';
    if (!o.mtp.block_drafter.empty()) out << "\"block_drafter_file\":" << mtp_block_drafter_policy(o).dump() << ',';
    // Inspection knows the requests. Only the live adapter can admit a window, a physical saving and a width cut.
    if (!o.dflash_directory.empty()) {
        const auto schedule = profile::drafter::post_mix_schedule(o.product_profile.profile, o.baseline,
            [&](const char* name) -> const char* {
                const auto it = config.environment.find(name);
                return it == config.environment.end() ? nullptr : it->second.c_str();
            });
        auto requests = serve::Json::object();
        requests.set("tap_ring", serve::Json(schedule.ring_requested));
        requests.set("tap_batch", serve::Json(schedule.batch_requested));
        requests.set("tap_tail", serve::Json(schedule.tail_requested));
        requests.set("survival_feedback", serve::Json(schedule.feedback_requested));
        requests.set("admission", serve::Json(o.baseline ? "baseline" : "runtime-admission-required"));
        out << "\"dflash_schedule_requests\":" << requests.dump() << ',';
    }
    out << "\"measurement\":{\"logits_capture\":"
        << (config.environment.contains("STRIX_BITCALC_LOGITS_OUT") ? "true" : "false")
        << ",\"forced_tokens\":"
        << (config.environment.contains("STRIX_BITCALC_FORCE_TOKENS") ? "true" : "false") << "},";
    // HTTP batch slots own one pool each (charged per slot); startup admission still decides (stderr qsa-mtp-pool line).
    if(qsa_mtp_pool_route(o,config.gsq_owner)) {
        const auto plan=mtp_qsa_pool_plan(o.context_tokens);
        out << "\"qsa_mtp_pool\":{\"requested\":true,\"effective\":\"runtime-admission-required\",\"route\":\""
            << (!o.http_serve?"cli":o.http_batch?"http-batch":"http-single") << "\",\"source\":\""
            << (o.qsa_mtp_pool_explicit_opt_in?"STRIX_QSA_MTP_POOL=1":"default")
            << "\",\"format\":\"bf16\",\"entries\":13,\"key_bytes\":"
            << plan.key_bytes << ",\"scratch_bytes\":" << plan.scratch_bytes << ",\"metadata_bytes\":" << plan.metadata_bytes << ",\"reserved_bytes\":" << plan.reserved_bytes << "},";
    }
    serve::Json session=serve::Json::object();
    session.set("numerical_modes",session_modes_json(o));
    session.set("policy",serve::Json("qualified-serving-routes-only"));
    session.set("cli_operations",serve::Json("explicit-save-load"));
    session.set("enabled",serve::Json(o.session_cache));
    if (o.prefix_cache_contract) session.set("full_history_prefix",serve::Json(full_history_cache_sessions(o)));
    session.set("disk",serve::Json(o.session_disk));
    session.set("ram_bytes",serve::Json(o.session_ram_bytes));
    session.set("max_parked",serve::Json(o.session_max_parked));
    session.set("disk_bytes",serve::Json(o.session_disk_bytes));
    session.set("dir",serve::Json(o.session_dir));
    session.set("reason",serve::Json(o.session_off_reason));
    session.set("disk_reason",serve::Json(o.session_disk_off_reason));
    serve::Json prefix=serve::Json::object();
    prefix.set("enabled",serve::Json(o.prefix_cache_host_bytes != 0));
    prefix.set("source",serve::Json(o.prefix_cache_source));
    prefix.set("budget",serve::Json(o.prefix_cache_host_bytes));
    prefix.set("retention",serve::Json(o.prefix_cache_retention));
    prefix.set("reason",serve::Json(o.prefix_cache_reason));
    if (o.http_serve && config.environment.contains("STRIX_PREFIX_CACHE_REPLAY_TAIL")) {
        const auto it = config.environment.find(serve::kPrefixIntermediateEnv);
        const bool bounded = it != config.environment.end() && serve::parse_prefix_intermediate_limit(it->second) != 0U;
        prefix.set("replay_tail_requested", serve::Json(config.environment.at("STRIX_PREFIX_CACHE_REPLAY_TAIL")));
        prefix.set("replay_admission", serve::Json(bounded ? "runtime-admission-required" : "no-intermediate-budget"));
    }
    const bool disk=o.prefix_cache && o.prefix_cache_host_bytes && o.prefix_cache_disk && !o.prefix_cache_dir.empty();
    prefix.set("disk",serve::Json(disk));
    prefix.set("certified_disk",serve::Json(disk && !o.baseline));
    prefix.set("durable",serve::Json(disk && o.prefix_cache_durable && !o.baseline));
    prefix_inflight_json(prefix,o);
    prefix.set("serial_certificate",serve::Json("full-t-v1; whole-prompt-cursor; synchronous-snapshot"));
    prefix.set("serial_declines",serve::Json("serial-async-capture-unsupported,serial-lookup-disabled-or-short,serial-certificate-missing-or-incompatible,serial-plan-unsupported,serial-no-certified-checkpoint,serial-producer-plan-mismatch,serial-cursor-continuation-unsupported,serial-checkpoint-preflight,serial-capture-unit-unsupported,serial-capture-boundary-unsupported,serial-capture-metadata-mismatch"));
    if(prefix_batch_cert_active(o)) {
        prefix.set("batch_cert_mode",serve::Json(prefix_batch_cert_mode_name(o)));
        prefix.set("batch_l1_qualified",serve::Json(false));
    }
    if (!o.baseline) out << "\"prefix_cache\":" << prefix.dump() << ",";
    out << "\"cache_policy\":" << cache_activation_json(o).dump() << ",";
    // STRIX_QWEN_ALLON composition profile (include/strix/qwen_allon.hpp); absent unless the switch is set.
    if (const auto allon = qwen_allon::json([&](const char* name) -> const char* {
            const auto it = config.environment.find(name);
            return it == config.environment.end() ? strix::envcfg::lookup_unrecorded(name) : it->second.c_str();
        }, o.tokens.size()); !allon.empty()) out << "\"allon\":" << allon << ",";
    out << prefill_identity_fields(config.prefill_option_mask, o.resolved_qsa_prefill_budget.value_or(0U)) << ",";
    out << "\"session_cache\":" << session.dump() << ",\"http_slots\":{";
    out << "\"mode\":\"" << (o.http_batch_explicit ? (o.http_batch_cap ? "cap" : "single") : "auto")
        << "\",\"cap\":" << o.http_batch_cap << ",\"slots\":";
    if (o.http_serve && o.http_batch) out << "null"; else out << 1;
    out << ",\"route\":\"" << (o.http_batch ? "batch" : "single")
        << "\",\"reason\":\"" << o.http_slot_reason << "\"},";
    // The rolling block above already carries the cap while rolling is active.
    if (config.ple_rolling_cap && !config.ple_rolling_h) out << "\"ple_rolling_cap_bytes\":" << config.ple_rolling_cap << ',';
    if (o.http_serve) out << "\"serve_prefill_notice\":" << serve::Json(config.serve_prefill_notice).dump() << ',';
    out << "\"admitted\":" << (config.admitted ? "true" : "false") << ",\"reason\":\"" << config.reason
        << "\",\"tile_fallback\":" << serve::Json(config.tile_fallback).dump()
        << ",\"error\":\"" << (o.rotary.mode() == RotaryMode::yarn ? yarn_json_error(config.error) : config.error)
        << "\",\"ple_reclaim_credit_bytes\":" << config.ple_reclaim_credit
        << ",\"arithmetic_fallback\":\"" << config.arithmetic_fallback
        << "\",\"longer_context_qualified\":" << (o.context_tokens > 8192U ? "false" : "null")
        << ",\"context\":" << o.context_tokens << ",\"T\":" << o.known_prefix_prefill_rows
        << ",\"serve_automatic_prefill\":" << (o.http_serve && o.automatic_prefill ? "true" : "false")
        << ",\"prefix_cache_block_rows\":" << o.prefix_cache_block_rows
        << ",\"batch_prompt_small\":" << ((config.environment.contains("STRIX_BATCH_PROMPT_SMALL") &&
            config.environment.at("STRIX_BATCH_PROMPT_SMALL").starts_with('1')) ? "true" : "false")
        << ",\"decode_profile\":\"" << numerical_profile_name(o.numerical_profile)
        << "\",\"prefill_profile\":\"" << numerical_profile_name(numerical_profile_pair(o).prefill) << "\",\"numerical_profile_pair_identity\":" << numerical_profile_pair_identity(numerical_profile_pair(o))
        << (o.prefill_moe_direct_b_requested ? ",\"prefill_moe_direct_b\":"+moe_direct_b_json(true,o.prefill_moe_direct_b,
            o.prefill_moe_direct_b_reason,o.prefill_moe_direct_b_bytes) : std::string{})
        << (o.prompt_moe_w4a4_request ? ",\"prompt_moe_w4a4\":"+serve::Json(o.prompt_moe_w4a4_receipt).dump() : std::string{})
        << (o.prompt_moe_h32_receipt.empty() ? std::string{} : ",\"prompt_moe_h32\":"+serve::Json(o.prompt_moe_h32_receipt).dump())
        << (o.moe_decode_dot2 ? ",\"moe_decode_dot2\":true" : "")
        << (o.qsa_decode_split_k ? ",\"qsa_decode_split_k\":true" : "")
        << ",\"prefill_moe_route_bf16\":" << (o.prefill_moe_route_bf16 ? "true" : "false")
        << ",\"prefill_storage_identity\":" << ((numerical_profile_pair(o).fast_components & kFastPrefillMoe) ?
            serve::Json(moe_prefill_storage_name(o.prefill_moe_route_bf16)).dump() : "null")
        << ",\"prefill_storage_identity_hash\":" << ((numerical_profile_pair(o).fast_components & kFastPrefillMoe) ?
            std::to_string(moe_prefill_storage_identity(o.prefill_moe_route_bf16)) : "null")
        << ",\"prefill_moe_route_bf16_reason\":" << serve::Json(o.prefill_moe_route_bf16_reason).dump()
        << ",\"prompt_moe_kquant_route16\":"
        << ((o.prompt_moe_components & kFastPrefillMoeKQuantRoute16) ? "true" : "false")
        << ",\"prefill_fast_components\":" << numerical_profile_pair(o).fast_components
        << ",\"tails\":[";
    for (std::size_t i = 0; i < o.known_prefix_tail_rows.size(); ++i) out << (i ? "," : "") << o.known_prefix_tail_rows[i];
    out << "],\"budgets\":[" << o.known_prefill_workspace_budget << ',' << o.known_prefill_metadata_budget << ','
        << o.known_prefill_uma_budget << ',' << o.known_prefill_host_headroom << "],\"environment\":{";
    bool first = true;
    for (const auto& [name,value] : config.environment) {
        if (name == "STRIX_BITCALC_LOGITS_OUT" || name == "STRIX_BITCALC_FORCE_TOKENS") continue;
        if (!config.ple_rolling_cap && name == "STRIX_PLE_ROLLING_CAP_BYTES") continue;
        if (!config.ple_rolling_h && (name == "STRIX_PLE_ROLLING" ||
            name == "STRIX_PLE_ROLLING_POSITIONS" || name == "STRIX_PLE_ROLLING_CAP_BYTES")) continue;
        // Values are externally supplied strings, so quote every control byte.
        const auto quote = [](std::string_view text) {
            std::ostringstream escaped;
            constexpr char hex[] = "0123456789abcdef";
            for (const char raw : text) {
                const auto ch = static_cast<unsigned char>(raw);
                if (ch == '"' || ch == '\\') escaped << '\\' << static_cast<char>(ch);
                else if (ch < 32U) escaped << "\\u00" << hex[ch >> 4U] << hex[ch & 15U];
                else escaped << static_cast<char>(ch);
            }
            return escaped.str();
        };
        out << (first ? "" : ",") << '"' << quote(name) << "\":{\"value\":\"" << quote(value) << "\",\"source\":\"";
        const auto it = config.sources.find(name);
        out << (it == config.sources.end() || it->second == OptionSource::explicit_value ? "explicit" :
            it->second == OptionSource::baseline ? "baseline" : "automatic") << "\"}";
        first = false;
    }
    out << "},\"gsq_filtered_defaults\":[";
    bool first_filtered = true;
    if (config.gsq_owner) for (const auto& entry : qpf2k::defaults) {
        const auto source = config.sources.find(entry.name);
        if (source == config.sources.end() || source->second != OptionSource::automatic) continue;
        out << (first_filtered ? "" : ",") << '"' << entry.name << '"'; first_filtered = false;
    }
    out << "],\"argv\":[";
    bool first_arg = true;
    for (const auto& arg : effective_prefill_argv(o)) { out << (first_arg ? "" : ",") << '"' << arg << '"'; first_arg = false; }
    out << "],\"organization\":\"" << config.organization.selected << "\",\"configured_tails\":[";
    for (std::size_t i = 0; i < o.known_prefix_ladder_tail_rows.size(); ++i) out << (i ? "," : "") << o.known_prefix_ladder_tail_rows[i];
    out << "],\"suppressed\":[";
    for (std::size_t i = 0; i < config.suppressed.size(); ++i) out << (i ? "," : "") << '"' << config.suppressed[i] << '"';
    out << "],\"option_sources\":{";
    bool first_source = true;
    for (const auto& [name,source] : config.sources) {
        if (!name.starts_with("--") || qwen::profile::policy_option(name)) continue;
        out << (first_source ? "" : ",") << '"' << name << "\":\"" <<
            (source == OptionSource::automatic ? "automatic" : source == OptionSource::baseline ? "baseline" : "explicit") << '"';
        first_source = false;
    }
    out << "},\"host_compilation\":{";
    bool first_field = true;
    for (const auto& [name,value] : config.host_compilation) {
        out << (first_field ? "" : ",") << '"' << name << "\":" << value; first_field = false;
    }
    // Resolved code-default long-context items (the requested values stay in "environment"): enabled, and when off the
    // suppression (baseline, gsq, STRIX_QPF2K_DEFAULTS=0, explicit-off, or the excluded decode route). The union merge
    // and the 64-row scorer apply from 49,152 and 65,536 blocks.
    const auto item = [&](const char* name, const char* why, bool comma) {
        out << '"' << name << "\":{\"enabled\":" << (why ? "false" : "true") << ",\"suppression\":";
        if (why) out << '"' << why << '"'; else out << "null";
        out << '}' << (comma ? "," : "");
    };
    const auto pool_off = qsa_decode_pool_route_suppression(o, config.gsq_owner);
    const auto select_off = pool_off ? pool_off : qpf2k::long_context_item_suppression("STRIX_QSA_DECODE_SELECT", config.gsq_owner);
    const auto bf16_off = pool_off ? pool_off : qpf2k::long_context_item_suppression("STRIX_QSA_DECODE_POOL_BF16", config.gsq_owner);
    out << "},\"long_context_items\":{";
    item("STRIX_QWEN_DECODE_FUSE", qpf2k::decode_fuse_suppression([&](const char* name) -> const char* {
        const auto it = config.environment.find(name);
        return it == config.environment.end() ? nullptr : it->second.c_str();
    }, o.baseline, config.gsq_owner), true);
    item("STRIX_QSA_UNION_MERGE", qpf2k::long_context_item_suppression("STRIX_QSA_UNION_MERGE", config.gsq_owner), true);
    item("STRIX_QSA_SCORE_ROWS64", qpf2k::long_context_item_suppression("STRIX_QSA_SCORE_ROWS64", config.gsq_owner), true);
    item("STRIX_QSA_SCORE_SPLIT_LOADS", qpf2k::long_context_item_suppression("STRIX_QSA_SCORE_SPLIT_LOADS", config.gsq_owner), true);
    item("STRIX_QSA_DECODE_POOL", pool_off, true);
    item("STRIX_QSA_DECODE_SELECT", select_off, true);
    item("STRIX_QSA_DECODE_POOL_BF16", bf16_off, true);
    item("STRIX_QSA_CACHE_ONLY", qpf2k::long_context_item_suppression("STRIX_QSA_CACHE_ONLY", config.gsq_owner), true);
    item("STRIX_PREFILL_FINAL_CONE", qpf2k::long_context_item_suppression("STRIX_PREFILL_FINAL_CONE", config.gsq_owner), true);
    // Chunk-16 GDN core: enabled = auto by call length (or "1": every eligible call); same suppressions.
    item("STRIX_QPF2K_GDN_CHUNK16", qpf2k::long_context_item_suppression("STRIX_QPF2K_GDN_CHUNK16", config.gsq_owner), true);
    item("STRIX_PREFILL_MOE_MERGE_VEC", qpf2k::long_context_item_suppression("STRIX_PREFILL_MOE_MERGE_VEC", config.gsq_owner), false);
    const auto band = config.environment.find("STRIX_QSA_INDEX_BAND");
    out << "},\"qsa_index_band\":{\"requested\":"
        << (band != config.environment.end() && !band->second.empty() && band->second[0] != '0' ? "true" : "false")
        << ",\"read_once_per_process\":true,\"identity\":\"exact-selected-set\"";
    out << "},\"gdn_core_launch\":{\"requested\":";
    const auto coop = config.environment.find("STRIX_QPF2K_GDN_COOP_LAUNCH");
    if (coop != config.environment.end()) out << serve::Json(coop->second).dump();
    else out << "null";
    out << ",\"effective\":\"" << (coop != config.environment.end() && !coop->second.empty() && coop->second[0] == '1' ? "cooperative" : "plain")
        << "\",\"read_once_per_process\":true}";
    out << ",\"qsa_decode_pool_key_bytes\":" << (pool_off ? 0U : qsa_decode_pool_key_bytes(o, config.gsq_owner));
    if (const auto limit = env_tile_size("STRIX_PROMPT_TILE_MAX", config.environment); limit.rows)
        out << ",\"prompt_tile_limit\":{\"identity\":\"prompt-tile-max@1\",\"rows\":" << limit.rows
            << ",\"automatic\":" << (o.automatic_prefill ? "true" : "false") << '}';
    if (config.t16k_policy_source)
        out << ",\"t16k_policy\":{\"source\":\"" << (*config.t16k_policy_source == OptionSource::automatic ? "automatic" : "explicit")
            << "\",\"threshold_tokens\":" << t16k_prompt_threshold << '}';
    const auto index_batch = qpf2k::index_batch_enabled([&](const char* name) -> const char* {
        const auto it = config.environment.find(name);
        return it == config.environment.end() ? nullptr : it->second.c_str();
    }, o.baseline || env_is(config.environment, "STRIX_BASELINE", "1"), config.gsq_owner);
    out << ",\"compact_stage_images_requested\":" << (compact_stage_images_requested(config.environment.contains("STRIX_QPF2K_COMPACT_IMAGES") ?
        config.environment.at("STRIX_QPF2K_COMPACT_IMAGES").c_str() : nullptr) ? "true" : "false");
    if (const auto it = config.environment.find("STRIX_QPF2K_COMPACT_INPUTS");
        it != config.environment.end() && compact_qsa_inputs_requested(it->second.c_str()))
        out << ",\"compact_qsa_inputs_requested\":true,\"compact_qsa_inputs_admission\":\""
            << compact_prefill_admission_name(compact_prefill_admission(true)) << '"';
    out << ",\"qwen_router_bf16\":{\"enabled\":" << (o.qwen_router_bf16 ? "true" : "false")
        << ",\"source\":\"" << (o.baseline || env_is(config.environment,"STRIX_BASELINE","1") ? "baseline" :
            config.environment.contains("STRIX_QWEN_ROUTER_BF16") ? "explicit" : "default")
        << "\",\"reason\":\"" << config.router_bf16_reason
        << "\",\"reserved_device_bytes\":" << config.router_bf16_reservation.device_bytes
        << ",\"setup_host_bytes\":" << config.router_bf16_reservation.setup_host_bytes
        << ",\"qualification\":\"per-tensor-bit-check\",\"phase\":\"pending-model-load\"}";
    out << ",\"turbo_weights\":{\"source\":\"" << (o.turbo.active() ? "onfly" : "native") << "\",\"bits\":" << o.turbo.bits
        << ",\"identity\":\"" << (o.turbo.active() ? o.turbo.identity() : std::string("native")) << "\",\"groups\":\""
        << (o.turbo.active() ? strix::onfly_i4::groups_text(o.turbo.groups) : std::string("none")) << "\",\"scale_rule\":\""
        << strix::onfly_i4::scale_rule_name(o.turbo.scale_rule) << "\",\"scope\":\""
        << (o.turbo.active() ? std::string(strix::onfly_i4::kScopeNote) : std::string("native packs")) << "\""
        << ",\"row_decode\":{\"requested\":\"" << core::iu4_rows::single_decode_policy_name(o.turbo.row_decode.requested)
        << "\",\"effective\":\"" << core::iu4_rows::single_decode_policy_name(o.turbo.row_decode.effective)
        << "\",\"enabled\":" << (o.turbo.row_decode.effective == core::iu4_rows::SingleDecodePolicy::split ? "false" : "true")
        << ",\"reason\":\"" << o.turbo.row_decode.reason
        << "\",\"automatic_scope\":\"rows7-8-k6144-n2560\",\"device_requirement\":\"" << hip::arch::Tuning::value.name
        << "-wave" << hip::arch::Tuning::value.wave_size << "\""
        << ",\"phase\":\"" << (o.turbo.row_decode.effective == core::iu4_rows::SingleDecodePolicy::automatic ?
            "pending-device-and-shape" : "resolved") << "\"}"
        << ",\"row_reduction\":{\"requested\":\"" << core::iu4_rows::row_reduction_name(o.turbo.row_reduction.requested)
        << "\",\"effective\":\"" << (o.turbo.row_reduction.active ? core::iu4_rows::row_reduction_name(o.turbo.row_reduction.effective) : "native")
        << "\",\"contract\":\"" << (o.turbo.row_reduction.active ? core::iu4_rows::row_reduction_contract(o.turbo.row_reduction.effective) : "native")
        << "\",\"quality_gate_pending\":" << (o.turbo.row_reduction.effective == core::iu4_rows::RowReduction::canonical ? "true" : "false")
        << ",\"scope\":\"IU4 G64/G96 reductions; native weights unchanged\"}}";
    out << ",\"hc_lowband_policy\":" << (config.environment.contains("STRIX_QPF2K_HC_LOWBAND") ?
        std::strtoul(config.environment.at("STRIX_QPF2K_HC_LOWBAND").c_str(), nullptr, 0) : 0U);
    out << ",\"hc_lowband_route\":\"exact-fp16-output-only\"";
    out << ",\"index_batch\":" << (index_batch ? "true" : "false");
    if (config.environment.contains("STRIX_SERVE_COHORT_REGIMES") ||
        config.environment.contains("STRIX_SERVE_COHORT_REGIME_COSTS") ||
        config.cohort_regimes.regimes.enabled()) {
        out << ",\"cohort_regimes\":{\"mode\":" << serve::Json(std::string(config.cohort_regimes.mode)).dump()
            << ",\"costs_source\":" << serve::Json(std::string(config.cohort_regimes.costs_source)).dump()
            << ",\"gpu_arch\":" << serve::Json(config.cohort_regimes_gpu_arch).dump()
            << ",\"gpu_arch_source\":"
            << serve::Json(std::string(config.cohort_regimes_gpu_arch_assumed ? "compile-time-assumed" : "runtime")).dump()
            << ",\"selected\":" << (config.cohort_regimes.regimes.enabled() ? "true" : "false")
            << ",\"map\":" << serve::Json(qwen::format_cohort_regime_summary(config.cohort_regimes.regimes)).dump() << '}';
    }
    out << ",\"early_setup\":" << (o.early_setup ? "true" : "false")
        << ",\"eager_code_load\":" << (o.eager_code_load ? "true" : "false")
        << ",\"hip_enable_deferred_loading\":";
    if (const auto it = config.environment.find("HIP_ENABLE_DEFERRED_LOADING"); it != config.environment.end())
        out << serve::Json(it->second).dump();
    else out << "null";
    out << "}\n";
    return out.str();
}
} // namespace strix::decode_cli
