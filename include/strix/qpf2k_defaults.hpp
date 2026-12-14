#pragma once

#include "strix/core/profile_defaults.hpp"
#include "strix/env_flags.hpp"
#include "strix/gsq_a8_groups.hpp"
#include "strix/model_manifest.hpp"
#include "strix/levers.hpp"

#include "strix/profile/all_on_engaged.hpp"

#include <array>
#include <iostream>
#include <cstdlib>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

namespace strix::qpf2k {

enum class Item : unsigned {
    sched, dense, gdn, gdn_gates_batch, qsa, qsa_mask,
    hc, hc_mask, hc_output3, hc_output3_band, moe_da16, moe_route, ple_reclaim, dense_rows, pipe, attend_batch, score_park,
    norm_group, index_rows, cohort_lean, rows_lean, dispatch_fuse, score_rows, ple_batch, shared_pre, moe_mc, moe_hdr,
    moe_xor64, hc_lowband,
};
// The common policy row carries values; Qwen retains per-owner admission and
// default provenance. name remains the historical environment/receipt key.
struct Default : ::strix::profile::DefaultItem {
    Item item;
    constexpr Default(Item key, const char* environment_name, const char* default_value)
        : DefaultItem{environment_name, environment_name, default_value, "0", environment_name}, item(key) {}
};
inline constexpr std::array defaults{
    Default{Item::sched, "STRIX_QPF2K_SCHED", "14"},
    Default{Item::dense, "STRIX_QPF2K_DENSE", "1"},
    Default{Item::gdn, "STRIX_QPF2K_GDN", "1"},
    Default{Item::gdn_gates_batch, "STRIX_QPF2K_GDN_GATES_BATCH", "1"},
    Default{Item::qsa, "STRIX_QPF2K_QSA", "1"},
    Default{Item::qsa_mask, "STRIX_QPF2K_QSA_MASK", "0x2257"},
    Default{Item::hc, "STRIX_QPF2K_HC", "1"},
    Default{Item::hc_mask, "STRIX_QPF2K_HC_MASK", "14"},
    Default{Item::hc_output3, "STRIX_QPF2K_HC_OUTPUT3", "1"},
    Default{Item::hc_output3_band, "STRIX_QPF2K_HC_OUTPUT3_BAND", "16"},
    Default{Item::moe_da16, "STRIX_QPF2K_MOE_DA16", "1"},
    Default{Item::moe_route, "STRIX_QPF2K_MOE_ROUTE", "14"},
    Default{Item::ple_reclaim, "STRIX_PLE_RECLAIMABLE", "auto"},
    Default{Item::dense_rows, "STRIX_INTPREFILL_DENSE_ROWS", "512"},
    Default{Item::pipe, "STRIX_PREFILL_PIPE", "255"},
    Default{Item::attend_batch, "STRIX_QSA_ATTEND_BATCH", "1"},
    Default{Item::score_park, "STRIX_QSA_SCORE_PARK", "1"},
    Default{Item::norm_group, "STRIX_QSA_NORM_GROUP", "1"},
    Default{Item::index_rows, "STRIX_QSA_INDEX_ROWS", "1"},
    Default{Item::cohort_lean, "STRIX_LM_HEAD_COHORT_LEAN", "1"},
    Default{Item::rows_lean, "STRIX_LM_HEAD_ROWS_LEAN", "2"},
    Default{Item::dispatch_fuse, "STRIX_DISPATCH_FUSE", "1"},
    Default{Item::score_rows, "STRIX_QPF2K_SCORE_ROWS", "auto"},
    Default{Item::ple_batch, "STRIX_PREFILL_PLE_BATCH", "1"},
    Default{Item::shared_pre, "STRIX_QPF2K_SHARED_PRE", "1"},
    Default{Item::moe_mc, "STRIX_QPF2K_MOE_MC", "1"},
    Default{Item::moe_hdr, "STRIX_QPF2K_MOE_HDR", "1"},
    Default{Item::moe_xor64, "STRIX_QPF2K_MOE_XOR64", "1"},
    Default{Item::hc_lowband, "STRIX_QPF2K_HC_LOWBAND", "3"},
};
static_assert(defaults.size() < 32U);
constexpr unsigned bit(Item item) noexcept { return 1U << static_cast<unsigned>(item); }

// Only automatic values are excluded from GSQ execution. Keep parsed environment values
// immutable, and filter AFTER their lazy cache: owners/threads may alternate models.
inline unsigned defaulted_items = 0U;
inline bool baseline = false;
inline thread_local bool gsq_model = false;
inline bool suppressed(Item item, bool gsq = gsq_model) noexcept {
    return baseline || (gsq && (defaulted_items & bit(item)) != 0U);
}
// STRIX_QPF2K_SCHED bit 2 (a headless tiled block ends without its host fence; the next block of the owner runs its
// completion checks) executes only on the main CLI known-prompt cursor (KnownPromptChunkRequest::schedule_extensions).
// Elsewhere (MTP bridge, HTTP serving, cohorts) it is inert: a route compares and records the schedule it actually
// runs, so the default 14 is 12 there, and an explicit 14 is too.
inline constexpr std::uint64_t sched_defer_bit = 2U;
constexpr std::uint64_t effective_sched(std::uint64_t value, bool defers) noexcept {
    return defers ? value : value & ~sched_defer_bit;
}
// A deferred block is never a prefix-cache save/resume boundary. With a CLI prefix-state cache and a DEFAULTED
// schedule, bit 2 is dropped for the run (the cache keeps its boundaries); an explicit value keeps its meaning.
inline bool cli_sched_defers(bool prefix_cache) noexcept {
    return !(prefix_cache && (defaulted_items & bit(Item::sched)) != 0U);
}
// Code-default exact long-context items (STRIX_QSA_UNION_MERGE, STRIX_QSA_SCORE_ROWS64, STRIX_QSA_DECODE_POOL,
// STRIX_QSA_DECODE_SELECT, STRIX_QSA_DECODE_POOL_BF16, STRIX_PREFILL_MOE_MERGE_VEC): on unless their variable is "0", the baseline is requested, STRIX_QPF2K_DEFAULTS=0, or the
// model is a GSQ checkpoint (the same exclusions as the injected defaults above).
// Why such an item is off (reported by --print-effective-config), or null when it is on.
inline const char* long_context_item_suppression(const char* name, bool gsq = gsq_model) noexcept {
    if (baseline) return "baseline";
    if (gsq) return "gsq";
    if (const char* d = ::strix::levers::raw("STRIX_QPF2K_DEFAULTS"); d && d[0] == '0') return "STRIX_QPF2K_DEFAULTS=0";
    if (const char* v = strix::envcfg::lookup_unrecorded(name); v && v[0] == '0') return "explicit-off";
    return nullptr;
}
inline bool long_context_item_enabled(const char* name, bool gsq = gsq_model) noexcept {
    return !long_context_item_suppression(name, gsq);
}
// R1 GDN launch organization. Share the resolver's immutable environment view
// with the launcher policy; a false result always restores the original sequence.
// Code default ON (same tokens, one launch instead of three per GDN layer: plain one-row decode
// 41.60 -> 41.37 ms per step in a strict ABAB of 3 pairs); STRIX_QWEN_DECODE_FUSE=0 restores the sequence.
template<class Get>
inline const char* decode_fuse_suppression(Get get, bool base, bool gsq) noexcept {
    if (base || (get("STRIX_BASELINE") && std::string_view(get("STRIX_BASELINE")) == "1")) return "baseline";
    if (gsq) return "gsq";
    if (const char* v = get("STRIX_QPF2K_DEFAULTS"); v && v[0] == '0') return "STRIX_QPF2K_DEFAULTS=0";
    if (const char* v = get("STRIX_QWEN_DECODE_FUSE"); v && v[0] == '0' && !v[1]) return "explicit-off";
    return nullptr;
}
inline bool decode_fuse_enabled() noexcept {
    const char* why = decode_fuse_suppression([](const char* name) { return strix::envcfg::lookup_unrecorded(name); }, baseline, gsq_model);
    // All-on record: the first suppression of the process is reported once.
    if (why != nullptr) {
        static const bool noted = [why] {
            strix::profile::all_on::engaged("STRIX_QWEN_DECODE_FUSE", false, why, std::cerr);
            return true;
        }();
        (void)noted;
    }
    return why == nullptr;
}
// GDN one-row decode step, F9 trait `wave` (src/ops/recur/gated_delta_lane_tree.hpp): the two key trees in registers
// and a residue butterfly instead of the LDS halving tree and its 17 barriers; same pairs, grouping and rounding, so the
// same state and core bits (EXACT schedule change). Code default ON: the same-build no-model device check
// (scripts/bench/gdn/gdn_step_bench.hip, gfx1151, 32 value / 16 key heads) gave bitwise equal state and core over 8
// chained steps and 30.94 -> 29.24 us per call over 30 DRAM-resident states (8 interleaved rounds, no overlap),
// 12.49 -> 11.07 us cache-resident. STRIX_GDN_STEP_WAVE=0 keeps the block form; baseline and STRIX_QPF2K_DEFAULTS=0 too.
inline constexpr bool kGdnStepWaveDefault = true;
template<class Get>
inline const char* gdn_step_wave_suppression(Get get, bool base, bool code_default = kGdnStepWaveDefault) noexcept {
    if (base || (get("STRIX_BASELINE") && std::string_view(get("STRIX_BASELINE")) == "1")) return "baseline";
    if (const char* v = get("STRIX_QPF2K_DEFAULTS"); v && v[0] == '0') return "STRIX_QPF2K_DEFAULTS=0";
    if (const char* v = get("STRIX_GDN_STEP_WAVE"); v && !v[1] && (v[0] == '0' || v[0] == '1'))
        return v[0] == '0' ? "explicit-off" : nullptr;
    return code_default ? nullptr : "code-default-off";
}
inline bool gdn_step_wave_enabled() noexcept {
    const char* why = gdn_step_wave_suppression([](const char* name) { return strix::envcfg::lookup_unrecorded(name); }, baseline);
    if (why != nullptr && std::string_view(why) != "code-default-off") {
        static const bool noted = [why] {
            strix::profile::all_on::engaged("STRIX_GDN_STEP_WAVE", false, why, std::cerr);
            return true;
        }();
        (void)noted;
    }
    return why == nullptr;
}
// Exact cross-group projection batching adds no rotary arithmetic.
template<class Get>
inline bool index_batch_enabled(Get get, bool base, bool gsq) {
    if (base || gsq) return false;
    if (get("STRIX_QPF2K_QSA_INDEX_SHAPE")) return false;
    for (const char* name : {"STRIX_QPF2K_INDEX_ROWS", "STRIX_QSA_INDEX_ROWS"})
        if (const char* value = get(name); value && value[0] == '0') return false;
    if (const char* mask = get("STRIX_QPF2K_QSA_MASK"); mask && (std::strtoul(mask, nullptr, 0) & 0x100U)) return false;
    for (const char* name : {"STRIX_QPF2K_DEFAULTS", "STRIX_QPF2K_INDEX_BATCH"})
        if (const char* value = get(name); value && value[0] == '0') return false;
    return true;
}
inline const char* raw(const char* name) noexcept;
inline bool index_batch_enabled() {
    return index_batch_enabled(raw, baseline, gsq_model);
}
// Once-read launch policy for verify scoring, PLE warming and HC norm storage.
inline bool window_attn_v2_switch(const char* setting, const char* master, bool base) {
    const auto off = [](const char* v) {
        return v && (std::string_view(v) == "0" || std::string_view(v) == "off" || std::string_view(v) == "false");
    };
    return !base && !off(setting) && !(master && master[0] == '0');
}

inline bool ple_window_warm_switch(const char* setting, const char* master, const char* base) {
    if (setting != nullptr) return std::string_view(setting) != "0";
    return !(master && master[0] == '0') && !(base && std::string_view(base) == "1");
}

constexpr unsigned hc_recompute_norm_mode(const char* setting) noexcept {
    return !setting || !setting[0] ? 2U : setting[0] != '0' ? 1U : 0U;
}

constexpr bool hc_recompute_norm_enabled(unsigned mode, bool wmma_output) noexcept {
    return mode == 1U || (mode == 2U && wmma_output);
}

class ModelScope {
public:
    explicit ModelScope(bool gsq) noexcept : previous_(gsq_model) { gsq_model = gsq; }
    ~ModelScope() { gsq_model = previous_; }
    ModelScope(const ModelScope&) = delete;
    ModelScope& operator=(const ModelScope&) = delete;
private:
    bool previous_;
};
inline bool has_gsq_gate(const ModelManifest& manifest) noexcept {
    for (const auto& tensor : manifest.tensors)
        if (tensor.name.ends_with(".ffn_gate_exps.weight") && gsq_a8::gate_type(tensor.ggml_type)) return true;
    return false;
}

// Shared by startup and the host regression test; put returns true only for an
// actually injected value. QSA/HC masks retain the parent-dependent old defaults.
template<class Get, class Put>
unsigned initialize(Get get, Put put, unsigned allowed = ~0U) {
    if (baseline) return 0U;
    if (const char* b = get("STRIX_BASELINE"); b && b[0] == '1' && b[1] == '\0') return 0U;
    if (const char* d = get("STRIX_QPF2K_DEFAULTS"); d && d[0] == '0') return 0U;
    unsigned injected = 0U;
    for (const auto& entry : defaults) {
        if (!(allowed & bit(entry.item))) continue;
        if (entry.item == Item::qsa_mask && !(injected & bit(Item::qsa))) continue;
        if (entry.item == Item::hc_mask && !(injected & bit(Item::hc))) continue;
        const auto value = ::strix::profile::resolve_default(entry, false, [&](const char* key) { return get(key); });
        if (value.source == ::strix::profile::DefaultSource::on && put(entry.name, value.value.c_str()))
            injected |= bit(entry.item);
    }
    const unsigned moe = ((injected & bit(Item::moe_da16)) ? 1U : 0U) |
        ((injected & bit(Item::moe_route)) ? 2U : 0U);
    if (moe && !get("STRIX_QPF2K_MOE_DEFAULTED"))
        put("STRIX_QPF2K_MOE_DEFAULTED", moe == 3U ? "3" : moe == 1U ? "1" : "2");
    return injected;
}
// The historical set is restricted to known-input tiled kernels/scheduling:
// SCHED selects tile/tail owners; DENSE batches tiled projections; GDN,
// GATES_BATCH groups tiled recurrence/gates; QSA/MASK select tiled
// attention; HC/MASK/OUTPUT3/BAND select tiled hyper-mix; MOE_DA16/ROUTE
// select tiled expert work. Each reader filters injected values per GSQ owner.
inline constexpr unsigned historical_items = bit(Item::moe_route) * 2U - 1U;
// Exact prefill alternatives keep admission when explicitly disabled one at a time.
inline constexpr unsigned exact_prefill_items = bit(Item::score_rows) | bit(Item::ple_batch) |
    bit(Item::shared_pre) | bit(Item::moe_mc) | bit(Item::moe_hdr) | bit(Item::moe_xor64) | bit(Item::hc_lowband);
// L1 has its own registered-mapping, single-session tiled admission (including
// serving/MTP/cohort exclusions). Other new wrapper items are decoder-only:
// PIPE also affects MTP priming; COHORT_LEAN affects active serving heads;
// DISPATCH_FUSE affects verification windows. Do not inject those at startup.
// DENSE_ROWS, ATTEND_BATCH, SCORE_PARK, NORM_GROUP, INDEX_ROWS and ROWS_LEAN
// are also deferred to decoder admission so non-decoder clients keep old defaults.
// SCORE_ROWS, PLE_BATCH, SHARED_PRE, MOE_MC, MOE_HDR and MOE_XOR64 share those prefill
// launchers (including serving/MTP priming); defer them too, preserving fixture defaults.
// HC_LOWBAND also waits for decoder admission; its route guard retains unsupported layouts.
inline constexpr unsigned startup_items = historical_items | bit(Item::ple_reclaim);
// The admitted prefill organisation is ONE policy value: the exact launch/layout items a tiled prompt owner takes
// after its route is admitted (row-loop and tap-copy batching, attention stage batching, table batching, expert
// header/merge policies). Same arithmetic per element; only launches, copies and scheduling change. The
// single-request owner and the resident server both apply it through apply_organization, so one cannot drift.
inline constexpr unsigned prefill_organization_items = bit(Item::pipe) | bit(Item::attend_batch) |
    bit(Item::score_park) | bit(Item::norm_group) | bit(Item::index_rows) | bit(Item::score_rows) |
    bit(Item::ple_batch) | bit(Item::shared_pre) | bit(Item::moe_mc) | bit(Item::moe_hdr) | bit(Item::moe_xor64) |
    bit(Item::dense_rows) | bit(Item::hc_lowband);
// The decoder's window-step organisation: the lean verify-window and cohort heads and the dispatch fuse. Every
// form writes the bytes of the launches it replaces (each logit, each folded step), so the resident server takes
// them with its admitted prefill organisation, as the single-request owner does. A policy request keeps its MTP
// window under the fuse (known_window_policy_selection_admitted). Each item keeps its own "0" switch.
inline constexpr unsigned window_step_items = bit(Item::cohort_lean) | bit(Item::rows_lean) | bit(Item::dispatch_fuse);
// The resident owner takes the current row-pipeline bits of the single-request cursor. With bits 2|16 only, the
// per-block binding/scope validation (bit 8) and the per-row view lookups (bit 128) ran on the host inside the block
// and the device waited for them: 0.4 s of an 8,192-row block, measured on both entry points with the same mask.
// Future bits require serving lifecycle/cancellation/capacity/concurrency qualification.
inline constexpr unsigned serving_pipe_mask = 0xffU;

enum class PrefillConstruction { startup, on_demand };

// Only pre-listen construction may eagerly admit the full tile. Lazy slots keep
// request-time admission, including partial/tail geometry. Admission may poison
// its owner on failure: propagate before the caller publishes the slot.
template<class Owner, class Session, class Handoff>
bool prepare_first_block_admission(bool early_setup, PrefillConstruction construction,
    Owner& owner, const Session& live, Handoff&& hand_off) {
    if (!early_setup || construction == PrefillConstruction::on_demand || live.next_position != 0)
        return false;
    auto setup_session = live;
    hand_off(setup_session);
    return owner.prepare_prefill_geometry(setup_session);
}
// The single-request owner's startup first-block admission (CLI, before the generation request timer): which request
// takes it and, when declined, the first condition that keeps the admission inside the first block. The first prompt
// dispatch pays three cold costs: code-object loading (eager by default: strix/device/eager_code_load.hpp), the row
// pools (reserved when the tiled owner is built, every route) and this immutable admission. The tiled capability prompt
// route takes the same owner as the qualified route, so this one rule covers both. No kernel is launched and no
// memory is reserved by the admission; it runs at most once per owner (prepare_first_block_admission).
struct StartupFirstBlockRequest {
    bool early_setup = false;            // options.early_setup (STRIX_QPF2K_EARLY_SETUP / --no-early-setup)
    bool tiled_owner = false;            // a compiled tiled prefill plan and its owner exist
    bool mtp = false, http_serve = false, session_cache = false, prefix_state = false, rtx_state = false;
    bool request_timing = false;         // the generation request is timed (no recording / oracle mode)
    std::uint64_t prompt_rows = 0, tile_rows = 0, next_position = 0;
};
// Empty when the startup admission is taken; else the reason it stays in the first block.
constexpr std::string_view startup_first_block_decline(const StartupFirstBlockRequest& r) noexcept {
    if (!r.early_setup) return "early-setup-off";
    if (!r.tiled_owner) return "no-tiled-owner";
    if (r.mtp) return "mtp";
    if (r.http_serve) return "http-serve";
    if (r.session_cache) return "session-cache";
    if (r.prefix_state) return "prefix-state";
    if (r.rtx_state) return "rtx-state";
    if (r.prompt_rows < r.tile_rows) return "prompt-shorter-than-tile";
    if (r.next_position != 0U) return "session-not-at-start";
    if (!r.request_timing) return "untimed-request";
    return {};
}
enum class PrefillOwner : unsigned { single_request, resident_server };
struct Organization {
    unsigned items = 0U;      // defaults this owner may take
    unsigned pipe_mask = ~0U; // bits of the default row-pipeline mask this owner takes
};
// Resident reclamation is admitted through the paged file owner. window_steps = false keeps the resident owner
// without the decoder's window-step organisation (YaRN: its rotary route resolves the window separately).
constexpr Organization admitted_organization(PrefillOwner owner, bool paged_reclaim = false,
                                             bool window_steps = true) noexcept {
    return owner == PrefillOwner::single_request ? Organization{~0U, ~0U}
        : Organization{prefill_organization_items | (window_steps ? window_step_items : 0U) |
                       (paged_reclaim ? bit(Item::ple_reclaim) : 0U), serving_pipe_mask};
}
// Every default the single-request owner takes and the resident server does not, with the reason serving requires
// it. An item without a reason here is an unexplained difference: the parity host test fails on it.
constexpr const char* serving_exclusion_reason(Item item) noexcept {
    switch (item) {
    case Item::ple_reclaim: return "resident reclamation requires explicit paging admission";
    case Item::cohort_lean: case Item::rows_lean: case Item::dispatch_fuse:
        return "window-step organisation is not taken on the YaRN rotary route";
    default: return nullptr;
    }
}
// Applies one admitted organisation. Explicit values (including every "0" off control), the baseline and
// STRIX_QPF2K_DEFAULTS=0 keep their meaning: initialize never overrides them.
template<class Get, class Put>
unsigned apply_organization(const Organization& policy, Get get, Put put) {
    return initialize(get, [&](const char* name, const char* value) {
        if (std::string_view(name) != "STRIX_PREFILL_PIPE" || policy.pipe_mask == ~0U) return put(name, value);
        const auto mask = static_cast<unsigned>(std::strtoul(value, nullptr, 0)) & policy.pipe_mask;
        return mask != 0U && put(name, std::to_string(mask).c_str());
    }, policy.items);
}
// The startup and effective-config resolvers bind the selected values for the
// runtime owner. Callers still use the public environment switches as inputs.
inline constexpr std::string_view moe_defaulted_name = "STRIX_QPF2K_MOE_DEFAULTED";

struct ResolvedLevers {
    ::strix::levers::LeverSet values;
    unsigned defaulted = 0U;
    bool baseline = false;
};

inline bool owns_setting(std::string_view name) noexcept {
    if (name == moe_defaulted_name) return true;
    for (const auto& entry : defaults)
        if (name == entry.name) return true;
    return false;
}

template <class Get>
ResolvedLevers resolve_startup(Get get) {
    ResolvedLevers selected;
    for (const auto& entry : defaults)
        if (const char* value = get(entry.name))
            selected.values.set(entry.name, value, ::strix::levers::Source::environment);
    if (const char* value = get(moe_defaulted_name.data()))
        selected.values.set(std::string(moe_defaulted_name), value, ::strix::levers::Source::environment);
    selected.defaulted = initialize(get, [&](const char* name, const char* value) {
        selected.values.set(name, value, ::strix::levers::Source::adapter);
        return true;
    }, startup_items);
    return selected;
}

// The binding is installed during startup before worker threads exist.
// A serial retry restores the previous binding after the request owner drains.
inline const ResolvedLevers* resolved_levers = nullptr;

class ResolvedLeversScope {
public:
    explicit ResolvedLeversScope(const ResolvedLevers& selected) noexcept
        : previous_(resolved_levers), old_defaulted_(defaulted_items), old_baseline_(baseline) {
        resolved_levers = &selected;
        defaulted_items = selected.defaulted;
        baseline = selected.baseline;
    }
    ~ResolvedLeversScope() {
        resolved_levers = previous_;
        defaulted_items = old_defaulted_;
        baseline = old_baseline_;
    }
    ResolvedLeversScope(const ResolvedLeversScope&) = delete;
    ResolvedLeversScope& operator=(const ResolvedLeversScope&) = delete;

private:
    const ResolvedLevers* previous_;
    unsigned old_defaulted_;
    bool old_baseline_;
};

inline const char* raw(const char* name) noexcept {
    if (const auto* request_value = ::strix::levers::request_raw(name)) return request_value;
    if (resolved_levers)
        if (const auto* entry = resolved_levers->values.get(name))
            return entry->value.c_str();
    return ::strix::levers::raw(name);
}

inline void record(const char* name, std::string value) {
    const char* requested = ::strix::envcfg::lookup_unrecorded(name);
    ::strix::envcfg::record(name, requested, std::move(value));
}

inline bool flag(const char* name, bool fallback, EnvFlagMatch match = EnvFlagMatch::first_character) {
    const bool enabled = ::strix::envcfg::parse_flag(raw(name), fallback, match);
    record(name, enabled ? "1" : "0");
    return enabled;
}

inline int integer(const char* name, int fallback) {
    const char* value = raw(name);
    const int selected = value ? std::atoi(value) : fallback;
    record(name, std::to_string(selected));
    return selected;
}

} // namespace strix::qpf2k
