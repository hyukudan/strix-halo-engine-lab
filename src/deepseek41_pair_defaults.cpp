#include "strix/env_flags.hpp"
#include "strix/ds41_fast_profile.hpp"
#include "strix/ds41_expert_tp.hpp"
#include "strix/ds41_decode_xport.hpp"
#include "strix/ds41_hybrid_rot_lut.hpp"
#include "strix/family_unbound_levers.hpp"
#include <map>
#include "strix/deepseek41_pair_defaults.hpp"
#include "strix/deepseek41_pair_profile_table.hpp"
#include "strix/deepseek41_prefill.hpp"
#include "strix/deepseek41_serve_cache_policy.hpp"
#include "strix/deepseek41_serve_sched.hpp"
#include "strix/ds41_checkpoint_revision.hpp"
#include "strix/ds41_prefill.hpp"
#include "strix/device/profiles.hpp"
#include "strix/host_memory.hpp"
#include "strix/spec/draft/speculation_default.hpp"
#include "strix/serve/decode_route.hpp"
#include "strix/serve/prefill_group.hpp"
#include "strix/model_data/deepseek_v4_1_flash.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <string_view>
#include <system_error>
#include <chrono>
#include <stdexcept>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <fstream>
#include <limits>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <sstream>
#include <system_error>

namespace strix::deepseek41::pair_defaults {
namespace {

bool set(const char* v) { return v != nullptr && *v != 0; }
bool zero(const char* v) { return v != nullptr && v[0] == '0' && v[1] == 0; }
bool has(const std::vector<std::string>& args, const char* flag) { return std::find(args.begin(), args.end(), flag) != args.end(); }

// The value of the last `flag VALUE` pair, or "".
std::string last_value(const std::vector<std::string>& args, const char* flag) {
    std::string v;
    for (std::size_t i = 0; i + 1 < args.size(); ++i)
        if (args[i] == flag) v = args[i + 1];
    return v;
}

// MODEL.gguf: the first argument (the documented form), else the first .gguf that is not a flag's value.
std::string model_path(const std::vector<std::string>& args) {
    if (!args.empty() && !args[0].empty() && args[0][0] != '-') return args[0];
    for (std::size_t i = 0; i < args.size(); ++i) {
        const auto& s = args[i];
        if (s.size() > 5 && s.ends_with(".gguf") && s[0] != '-' && (i == 0 || args[i - 1].rfind("--", 0) != 0)) return s;
    }
    return {};
}

std::string parent_dir(const std::string& path) {
    const auto p = std::filesystem::path(path).parent_path().generic_string();
    return p.empty() ? std::string(".") : p;
}

// Sole admission allowlist: add a route only after its complete native GPU gate passes.
// Empty deliberately: CPU evidence does not qualify any TP2 session route.
constexpr std::array<std::string_view, 0> gpu_qualified_session_routes{};

// Resolve serving optimizations after the production route is known. One-shot rank
// save/load remains explicit; enabling this cache never selects a different producer.
void resolve_sessions(App app, Resolved& r, const Getenv& env, const Probe& probe, bool baseline) {
    auto& c = r.session;
    const auto value = [&](const char* flag, const char* variable, const std::string& fallback) {
        const auto cli = last_value(r.args, flag);
        if (!cli.empty()) return cli;
        const char* e = env(variable);
        return set(e) ? std::string(e) : fallback;
    };
    bool invalid_budget = false;
    const auto number = [&](const std::string& v, std::uint64_t fallback = 0) -> std::uint64_t {
        try {
            if (!v.empty() && v.find_first_not_of("0123456789") == std::string::npos)
                return std::stoull(v);
        } catch (const std::exception&) {}
        invalid_budget = true;
        return fallback;
    };
    const auto toggle = [](const std::string& v) {
        return v != "0" && v != "off" && v != "false";
    };
    const bool requested = toggle(value("--session-cache", "STRIX_SESSION_CACHE", "on"));
    const bool want_disk = toggle(value("--session-disk", "STRIX_SESSION_DISK", "on"));
    const auto available = [&]() -> std::uint64_t {
        try { return probe.available_memory ? probe.available_memory() : 0; }
        catch (const std::exception&) { return 0; }
    }();
    // The pool never takes the shared host floor (unchanged while MemAvailable >= 10/9 of the floor).
    const auto usable = [&]() -> std::uint64_t {
        try { return probe.usable_memory ? probe.usable_memory() : UINT64_MAX; }
        catch (const std::exception&) { return 0; }
    }();
    const auto default_ram = std::min<std::uint64_t>({8ULL << 30U, available / 10U, usable});
    c.ram_bytes = number(value("--session-ram-bytes", "STRIX_SESSION_RAM_BYTES",
        std::to_string(default_ram)), default_ram);
    const auto legacy_mb = last_value(r.args, "--session-cache-mb");
    if (!legacy_mb.empty() && last_value(r.args, "--session-ram-bytes").empty()) {
        const auto mb = number(legacy_mb);
        if (mb > (1ULL << 20U)) invalid_budget = true;
        else c.ram_bytes = mb << 20U;
    }
    c.max_parked = number(value("--session-max-parked", "STRIX_SESSION_MAX_PARKED", "8"), 8);
    std::string base;
    if (set(env("XDG_CACHE_HOME"))) base = env("XDG_CACHE_HOME");
    else if (set(env("HOME"))) base = std::string(env("HOME")) + "/.cache";
    else if (set(env("USERPROFILE"))) base = std::string(env("USERPROFILE")) + "/.cache";
    c.directory = value("--session-dir", "STRIX_SESSION_DIR", base.empty() ? "" : base + "/strix-engine/sessions");
    if (!last_value(r.args, "--session-cache-dir").empty() && last_value(r.args, "--session-dir").empty())
        c.directory = last_value(r.args, "--session-cache-dir");
    const auto disk_budget = value("--session-disk-bytes", "STRIX_SESSION_DISK_BYTES", "");
    c.disk_bytes = disk_budget.empty() ? 0 : number(disk_budget);
    std::string effective_draft;
    for (std::size_t i = 0; i < r.args.size(); ++i) {
        if (r.args[i] == "--no-dspark" || strix::session::speculation_opt_out_argument(r.args[i])) effective_draft.clear();
        else if (r.args[i] == "--dspark" && i + 1 < r.args.size()) effective_draft = r.args[++i];
    }
    const std::string route = !effective_draft.empty() ? "tp2-http-batch-dspark" : "tp2-http-target";
    const bool qualified = std::find(gpu_qualified_session_routes.begin(), gpu_qualified_session_routes.end(), route) != gpu_qualified_session_routes.end();
    if (baseline) c.reason = "baseline switch";
    else if (!requested) c.reason = "off switch";
    else if (app != App::serve) c.reason = "one-shot commands remain explicit";
    else if (!qualified) c.reason = "route not yet GPU-qualified: " + route;
    else if (!effective_draft.empty())
        c.reason = "batch DSpark has no qualified session adapter; sequential R1 rank sessions only";
    else if (!last_value(r.args, "--hetero-listen").empty() || last_value(r.args, "--transport") == "single" ||
             (!last_value(r.args, "--layers").empty() && last_value(r.args, "--layers") != "40"))
        c.reason = "requires whole TP2 ranks";
    else if (invalid_budget) c.reason = "invalid session budget";
    else {
        const auto context = last_value(r.args, "--context");
        const auto n = context.empty() ? 4096ULL : number(context);
        // Conservative per-rank envelope plus export/validation and slot-state headroom.
        const auto one = n > (1ULL << 32U) ? std::numeric_limits<std::uint64_t>::max() : (16ULL << 20U) + n * 2048ULL;
        if (invalid_budget || !c.max_parked || c.max_parked > std::numeric_limits<std::uint32_t>::max() || c.ram_bytes < one || available < one || c.ram_bytes > available / 2U)
            c.reason = "insufficient available memory or parked-session budget";
        else {
            c.enabled = true;
            if (want_disk) {
                const auto free = [&]() -> std::uint64_t {
                    try { return !c.directory.empty() && probe.writable_space ? probe.writable_space(c.directory) : 0; }
                    catch (const std::exception&) { return 0; }
                }();
                if (disk_budget.empty()) c.disk_bytes = std::min<std::uint64_t>(64ULL << 30U, free / 4U);
                c.disk = free >= 2U * one && c.disk_bytes >= 2U * one;
                if (!c.disk) r.notices.emplace_back("session disk: off (directory unavailable or insufficient space)");
            }
        }
    }
    // Consume common controls here so every app accepts the off switches.
    std::vector<std::string> kept;
    for (std::size_t i = 0; i < r.args.size(); ++i) {
        const auto& a = r.args[i];
        const bool common = a == "--session-cache" || a == "--session-disk" || (a == "--session-ram-bytes" && app != App::rank) ||
            a == "--session-max-parked" || a == "--session-dir" || a == "--session-disk-bytes";
        const bool legacy = app == App::serve && (a == "--session-cache-mb" || a == "--session-cache-dir");
        const bool rank_off = app == App::rank && (baseline || !requested) && a.starts_with("--session-");
        if (rank_off && (a == "--session-dspark" || a == "--session-validate-only" || a == "--session-hash-only")) continue;
        if (common || legacy || rank_off) {
            if (++i >= r.args.size()) throw std::invalid_argument(a + " needs a value");
        } else kept.push_back(a);
    }
    r.args = std::move(kept);
    if (app == App::serve) {
        if (c.enabled) {
            r.args.insert(r.args.end(), {"--session-ram-bytes", std::to_string(c.ram_bytes),
                "--session-max-parked", std::to_string(c.max_parked),
                "--session-disk-bytes", std::to_string(c.disk ? c.disk_bytes : 0)});
            if (c.disk) r.args.insert(r.args.end(), {"--session-cache-dir", c.directory});
        } else r.notices.push_back("session cache: off (" + c.reason + ")");
    }
}

}  // namespace

bool serve_sessions_requested(std::span<const std::string> args, const char* setting) {
    bool requested = set(setting) && std::string_view(setting) != "off" &&
                     std::string_view(setting) != "false" && !zero(setting);
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--session-cache" && i + 1U < args.size()) {
            const auto& value = args[++i];
            requested = value != "off" && value != "false" && value != "0";
        } else if (args[i].starts_with("--session-")) {
            return true;
        }
    }
    return requested;
}

strix::serve::PrefillGroupPolicy serve_prefill_group_policy(bool cohort, const Getenv& env) {
    using strix::serve::PrefillGroupPolicy;
    const auto text = [&](const char* key) {
        const char* value = env(key);
        return value ? std::string(value) : std::string{};
    };
    const auto limit = text("STRIX_DS41_SERVE_SCHED_MIN_ROWS");
    const auto short_rows = limit.empty() ? sched::Options{}.min_rows : static_cast<std::uint32_t>(std::stoul(limit));
    const auto policy = PrefillGroupPolicy::from_env(text, PrefillGroupPolicy::Mode::automatic, short_rows);
    return cohort ? policy.sized_to_pass(PrefillOptions{}.chunk_rows) : policy;
}

const char* app_name(App app) {
    switch (app) {
    case App::rank: return "strix-deepseek41-rank";
    case App::batch: return "strix-deepseek41-batch";
    case App::prefill: return "strix-deepseek41-prefill";
    case App::serve: return "strix-deepseek41-serve";
    }
    return "?";
}

const strix::profile::Engine& profile_engine() {
    static const strix::profile::Engine engine{.tag = "deepseek41-pair", .allow_env = "STRIX_DS41_PROFILE_ALLOW_PENDING",
                                              .table = profile_table, .quality_rows = false, .turbo_version = "ds41-turbo-v1",
                                              .weight_caps = {}, .variants = {}, .ladder = ladder_rows};
    return engine;
}

namespace {
bool pending_d1(const strix::profile::Resolution& startup, const PrefillOptions& o, std::uint64_t tokens) {
    if (!startup.allow_pending || (startup.profile != strix::profile::Name::fast && !startup.is_turbo())) return false;
    for (const auto& band : pending_d1_r512)
        if (o.world == band.world && tokens >= band.first && tokens <= band.last) return true;
    return false;
}

std::string& profile_json_storage() {
    static std::string json;
    return json;
}
std::optional<strix::profile::Resolution>& profile_storage() {
    static std::optional<strix::profile::Resolution> resolution;
    return resolution;
}
}  // namespace

const std::string& profile_json() { return profile_json_storage(); }

const strix::profile::Resolution& profile_resolution() {
    auto& r = profile_storage();
    if (!r) r = strix::profile::resolve(profile_engine(), {});  // no Effective (tests): the default resolution
    return *r;
}

const strix::profile::Resolution& use_profile(strix::profile::Name tier) {
    strix::profile::Inputs inputs;
    inputs.profile = tier;
    auto& r = profile_storage();
    r = strix::profile::resolve(profile_engine(), inputs);
    profile_json_storage() = r->json();
    return *r;
}

namespace {
// A startup entry switched off or set explicitly leaves the band rows (their receipts measured the resolved tier alone).
bool startup_explicit(const strix::profile::Resolution& startup) {
    namespace p = strix::profile;
    return std::any_of(startup.entries.begin(), startup.entries.end(), [](const p::Entry& entry) {
        if (entry.lever->name == "prompt_q8_f16" && entry.value == "0") return false;
        return entry.status == p::Status::off || entry.status == p::Status::explicit_env ||
               entry.status == p::Status::explicit_cli;
    });
}
}  // namespace

bool promotion_key_wanted(const char* request) {
    return strix::profile::promotion_key_wanted(ladder_rows, request != nullptr ? request : "");
}

PromptBand whole_prompt_band(const strix::profile::Resolution& startup) {
    namespace p = strix::profile;
    if ((startup.profile != p::Name::fast && !startup.is_turbo()) || startup_explicit(startup)) return {};
    PromptBand band;
    for (const auto& row : ladder_rows) {
        if (row.lever != std::string_view("d1_prefill") || row.value != std::string_view("1") || row.tier != p::Name::fast ||
            row.phase != p::Phase::prefill)
            continue;
        const auto lo = static_cast<std::uint32_t>(row.min_context), hi = static_cast<std::uint32_t>(row.max_context);
        band.min = band.max == 0U ? lo : std::min(band.min, lo);
        band.max = std::max(band.max, hi);
    }
    return band;
}

PrefillExecutions prefill_executions(const PrefillOptions& o, std::uint64_t prompt_tokens, std::uint32_t lanes,
                                    std::string_view device_product) {
    namespace p = strix::profile;
    // The settings carry no pack / route / ranks: the promotion key spells those from the run's scope.
    const std::string settings = (o.world == 1U ? "single," : "ds41-1017-q2,usb4-host-pair,ep,tp-attention,") +
            std::string(o.world == 2U && o.row_split ? "row-split," : "no-row-split,") +
            (o.cone ? "cone," : "no-cone,") + "head" + std::to_string(o.quality_head_rows) +
            ",window8,attention-lanes4," + (o.moe_chunk_rows == 0U ? "moe-chunk-auto" : "moe-chunk-auto4096");
    const p::JointWorkload workload{prompt_tokens, o.max_positions, lanes, o.chunk_rows,
                                    o.max_rows == 0U ? o.max_positions : o.max_rows};
    const auto capacity = o.promotion.route == "cli" && o.max_rows == 0U && o.max_positions == prompt_tokens
        ? p::PromotionCapacity::prompt_sized : p::PromotionCapacity::fixed;
    // The promotion key beside the ordinary execution (empty: the run did not read its scope, so no sealed promotion
    // row decides). The ordinary spelling is the one the literal rows and receipts bind through.
    return {p::ladder_execution({"hip", device_product, workload, settings}),
            o.promotion.known() ? p::ladder_promotion_execution({"hip", device_product, workload, settings, o.promotion.scope()}, capacity)
                                : std::string{}};
}

std::string prefill_profile_decline(const strix::profile::Resolution& startup, const PrefillOptions& o,
    std::uint64_t prompt_tokens, std::string_view device_product, bool measured_reference) {
    // Both measured executions bind the band receipts: the pair CLI / serve request (row split, exact cone, head1) and
    // the quality arms (no row split, no cone, head64). The execution key spells which one ran. The capacity geometry
    // (max_positions >= prompt, max_rows, the drafter seed) is not a term: the band rows bind the prompt, the lanes
    // and the device, and the seed is decided against the resolved replay bound below. options.trace is not a term
    // either: it only downloads router ids, index sets, row hashes and tail rows after each layer's arithmetic (the
    // same bits), so the quality runner's traced voted arm keeps the route it scores.
    const std::pair<bool, const char*> terms[] = {
        {!measured_reference, "outside the measured execution route"},
        {!device::hip_receipt_profile_matches("strix-halo-128", device_product), "device product"},
        {o.world != 2U && !(o.world == 1U && o.rank == 0U && pending_d1(startup, o, prompt_tokens)), "world"},
        {o.world == 2U && !o.tp_attention, "tp-attention off"},
        {o.stream_experts, "stream-experts"}, {o.first_layer != 0U || o.layers != 40U, "layers"},
        {prompt_tokens > o.max_positions, "prompt above max_positions"},
        {o.chunk_rows != 1024U, "chunk_rows != 1024"}, {o.window_rows != 8U, "window_rows != 8"},
        {o.attention_lanes != 4U, "attention_lanes != 4"},
        {o.moe_chunk_rows != 0U && o.moe_chunk_rows != 4096U, "moe_chunk_rows"},
        {!o.engram_direct_io, "engram direct I/O off"}, {o.fp16_dense, "explicit fp16 dense"},
        {o.prompt_q8_f16, "explicit prompt Q8 FP16"},
        {o.bf16_attention, "explicit bf16 attention"}, {o.fast_attention, "explicit fast attention"},
        {o.fast_dense, "explicit fast dense"}, {o.fast_moe, "explicit fast moe"}, {o.fast_engram, "explicit fast engram"},
        {o.fast_shared, "explicit fast shared"}, {o.fast_moe_f16, "explicit fast moe f16"}, {o.fast_i4 > 0, "explicit fast i4"},
        {o.null_ulp_layer >= 0, "null-ulp diagnostic"},
        {o.approx_layer_first != 0U || o.approx_layer_end != PrefillOptions{}.approx_layer_end, "approx layer range"},
        {o.decoder_replay_rows != 0U, "explicit decoder replay"},
        {startup_explicit(startup), "explicit or switched-off startup profile entry"}};
    for (const auto& [fail, name] : terms)
        if (fail) return name;
    return {};
}

std::optional<strix::profile::Resolution> resolve_prefill_profile(const strix::profile::Resolution& startup,
    const PrefillOptions& o, std::uint64_t prompt_tokens, std::uint32_t lanes, std::string_view device_product,
    bool measured_reference) {
    namespace p = strix::profile;
    if (!prefill_profile_decline(startup, o, prompt_tokens, device_product, measured_reference).empty()) return std::nullopt;

    if (o.world == 1U && lanes != 1U) return std::nullopt;
    const auto [execution, promotion] = prefill_executions(o, prompt_tokens, lanes, device_product);
    p::Inputs inputs;
    inputs.profile = startup.profile;
    inputs.env = [](const char*) -> const char* { return nullptr; };
    // --allow-pending (the capture of a band that is not sealed yet): an unmeasured FAST cell runs as a benchmark opt-in and
    // TURBO decoder_replay=256 is judged (its promotion_reference is reported); nothing changes without the switch.
    inputs.allow_pending = startup.allow_pending;
    inputs.regime = {p::Phase::prefill, prompt_tokens, lanes, "gfx1151", execution};
    inputs.regime.promotion_execution = promotion;
    // Only explicit benchmark bands may run these FAST cells outside
    // their receipts. Keep entries alive for the lifetime of the resolution.
    static constexpr auto routed_trial = [] {
        auto table = profile_table;
        for (auto& row : table)
            if (row.name == std::string_view("d1_prefill") || row.name == std::string_view("decoder_replay"))
                row.runnable[static_cast<unsigned>(p::Name::fast)] = true;
        return table;
    }();
    // Resolution::json retains a pointer to the engine as well as its rows.
    static const auto trial_engine = [] {
        auto engine = profile_engine();
        engine.table = routed_trial;
        return engine;
    }();
    // Never use pair evidence for a single rank, even at the pair's measured lengths.
    static const auto single_trial = [] {
        auto engine = trial_engine;
        engine.tag = "deepseek41-single";
        engine.ladder = {};
        return engine;
    }();
    const bool overlay_trial = startup.allow_pending && (startup.profile == p::Name::fast || startup.is_turbo()) &&
        prompt_tokens >= 2048U && prompt_tokens <= 12288U &&
        std::any_of(o.hybrid_layers.begin(), o.hybrid_layers.end(), [](bool on) { return on; });
    const bool trial = lanes == 1U && (pending_d1(startup, o, prompt_tokens) || overlay_trial);
    const auto& engine = o.world == 1U ? single_trial : (trial ? trial_engine : profile_engine());
    auto out = p::resolve(engine, inputs);
    // A drafter seed rides on the bounded replay when the band sets one (its rows above the cut, seed <= R). Without a
    // replay row the seed widens the exact cone by its rows in the captured last layers: D1 keeps its composition and
    // the request keeps D1 (declining it ran the whole prompt on the exact route, served FAST = EXACT at 32K).
    // A seed wider than the band's R cannot ride on the bounded replay (the run refuses draft_rows > R): only the
    // replay lever declines, to the no-replay-row composition above (D1 alone, its own qualified ladder rows), and the
    // receipt states it; declining the whole profile ran the prompt on the exact route.
    if (const auto* d1 = out.find("d1_prefill"); o.draft_rows != 0U && d1 != nullptr && d1->value == "1") {
        const auto bound = resolved_replay_rows(out);
        if (bound != 0U && o.draft_rows > bound)
            for (auto& entry : out.entries)
                if (entry.lever != nullptr && entry.lever->name == std::string_view("decoder_replay")) {
                    if (entry.requested.empty()) entry.requested = entry.value;
                    entry.value = "0";
                    // the route line is the decline's reason; the R cell's references are not claimed by this run
                    entry.ladder = "drafter seed of " + std::to_string(o.draft_rows) + " rows exceeds R = " +
                                   std::to_string(bound) + ": D1 keeps the seed in its exact cone";
                    entry.ladder_lowered = true;
                    entry.ladder_reference.clear();
                    entry.promotion_reference.clear();
                }
    }
    if (const auto* d1 = out.find("d1_prefill"); d1 && d1->value == "1") {
        // Explicit drafts participate in the receipt and paired fingerprint only on D1.
        static constexpr p::Lever arms{"d1_draft_arms", {}, {}, {}, "", p::Kind::bit_changing,
                                       {}, {}, {}, "", "unqualified draft"};
        if (auto id = strix::ds41::fast_profile::draft_arms().identity(); !id.empty())
            out.entries.push_back({&arms, std::move(id), p::Status::unqualified, {}, false, "explicit draft arms"});
    }
    return out;
}

std::uint32_t replay_rows_from_value(std::string_view value) {
    if (value.empty() || value == "0") return 0U;
    std::uint32_t rows = 0;
    const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), rows);
    // The run's own rule (hip_deepseek41_prefill.hip): a multiple of the 128-row attention window, at least the
    // smallest qualified bound. A value the run cannot execute is a table defect, never a silent "off".
    if (ec != std::errc{} || end != value.data() + value.size() || rows % 128U != 0U ||
        rows < ::strix::ds41::bounded_replay_min_rows)
        throw std::invalid_argument("ds41-decoder-replay-bounded-v1: decoder_replay = '" + std::string(value) +
                                    "' is not a bound the run executes (0, or a multiple of 128 of at least " +
                                    std::to_string(::strix::ds41::bounded_replay_min_rows) + ")");
    return rows;
}

std::uint32_t resolved_replay_rows(const strix::profile::Resolution& resolution) {
    const auto* replay = resolution.find("decoder_replay");
    return replay == nullptr ? 0U : replay_rows_from_value(replay->value);
}

const std::vector<std::pair<std::string, std::string>>& baseline_off_items() {
    // 2026-10-25 release: D1 shared expert as grouped SwiGLU pairs. 2026-10-26 release: D1b fused shared
    // down, prefill MoE form 7, exact dense selector, attention window fold / live chunks / f16 tile, serve warm-up
    // and the DSpark cost calibration that follows it.
    static const auto items = [] {
        std::vector<std::pair<std::string, std::string>> out;
        for (const auto& row : default_items()) out.emplace_back(row.env, row.off);
        return out;
    }();
    return items;
}

std::span<const strix::profile::DefaultItem> default_items() {
    static constexpr strix::profile::DefaultItem items[] = {
        {"shared_grouped", "STRIX_DS41_SHARED_GROUPED", "", "0", ""},
        {"shared_down_fused", "STRIX_DS41_SHARED_DOWN_FUSED", "", "0", ""},
        {"moe_prefill", "STRIX_DS41_MOE_PREFILL", "", "0", ""},
        {"dense_select", "STRIX_DS41_DENSE_SELECT", "", "0", ""},
        {"attn_window_fold", "STRIX_DS41_ATTN_WINDOW_FOLD", "", "0", ""},
        {"attn_live_chunks", "STRIX_DS41_ATTN_LIVE_CHUNKS", "", "0", ""},
        {"attn_tile_f16", "STRIX_DS41_ATTN_TILE_F16", "", "0", ""},
        {"serve_warm", "STRIX_DS41_SERVE_WARM", "", "0", ""},
        {"dspark_calib", "STRIX_DS41_DSPARK_CALIB", "", "0", ""},
        // 2026-12-14 DSpark drafter (served ids unchanged, the target verifies every drafted row): candidate-chain
        // admission on the device and the shortlist draft head, both on by default with one rank.
        {"dspark_markov_device_gate", "STRIX_DS41_DSPARK_MARKOV_DEVICE_GATE", "", "0", ""},
        {"dspark_shortlist", "STRIX_DS41_DSPARK_SHORTLIST", "", "0", ""},
        // 2026-11-14 DS41 prefill schedule (bitwise): window drain arm 1 (ABAB -239 ms at 11,594, -85 at 2,952)
        {"window_drain", "STRIX_DS41_PREFILL_WINDOW_DRAIN", "", "0", ""},
        // 2026-11-14 DS41 prefill schedule (bitwise): one MoE window per pass, cap 8192 (ABAB -218 ms at 11,594, hashes equal)
        {"moe_pass_window", "STRIX_DS41_PREFILL_MOE_PASS_WINDOW", "", "0", ""},
        {"decode_xport", "STRIX_DS41_DECODE_XPORT", "", "0", ""},
        // Bitwise schedules on by default: the attention A8 hand-off of the decode forwards (o_a / o_b inputs written by
        // their producers) and the joint routed-MoE pass of layers with at most STRIX_DS41_PREFILL_JOINT_LAYER_ROWS rows.
        {"attn_a8", "STRIX_DS41_ATTN_A8", "", "0", ""},
        {"prefill_joint_layer", "STRIX_DS41_PREFILL_JOINT_LAYER", "", "0", ""},
        // Served cold prompts: optional agent checkpoints deferred when the whole-prompt prefill is admitted.
        {"defer_unshared_snapshots", "STRIX_SERVE_DEFER_UNSHARED_PREFILL_SNAPSHOTS", "", "0", ""},
    };
    return items;
}

strix::profile::ExecutionReceipt host_receipt(App app, const Resolved& resolved,
                                             strix::profile::NumericalIdentity identity) {
    strix::profile::ExecutionReceipt out;
    out.engine = "deepseek41-pair";
    out.implementation = app_name(app);
    out.identity = std::move(identity);
    if (resolved.profile)
        out.digests.emplace_back("profile_fingerprint", strix::profile::hex_identity(resolved.profile->fingerprint()));
    return out;
}

Resolved resolve(App app, const std::vector<std::string>& in, const Getenv& inherited_env, const Probe& probe, const Build& build,
                 const ::strix::session::kv_precision::Request& kv_request,
                 std::optional<strix::profile::Name> implicit_profile) {
    Resolved r;
    // The preset-enabled serving boundary consumes this switch; legacy measurement callers keep it for their parser.
    const bool baseline_cli = implicit_profile && has(in, "--baseline");
    std::string pack;
    const auto* pack_env = strix::weight::hybrid_rot_lut::kPackEnv;
    const Getenv raw_env = [&](const char* name) -> const char* {
        if (!pack.empty() && std::string_view(name) == pack_env) return pack.c_str();
        if (baseline_cli && std::string_view(name) == "STRIX_DS41_BASELINE") return "1";
        return inherited_env(name);
    };
    std::vector<std::string> user;
    for (std::size_t i = 0; i < in.size(); ++i) {
        const auto& a = in[i];
        if (app == App::serve && a == "--rot-lut-pack") {
            if (!pack.empty() || ++i == in.size() || in[i].empty() || in[i].starts_with("--"))
                throw std::invalid_argument("--rot-lut-pack requires one pack path");
            pack = in[i];
            if (const auto* prior = inherited_env(pack_env); set(prior) && prior != pack)
                throw std::invalid_argument("--rot-lut-pack conflicts with STRIX_HYBRID_ROT_LUT_PACK");
        }
        else if (a == "--print-effective-config") r.print_only = true;
        else if (baseline_cli && a == "--baseline") {}
        else user.push_back(a);
    }
    // Product profile first: its switches are environment for everything below (an explicit one wins).
    strix::profile::Inputs profile_inputs;
    // Startup resolves explicit switches. D1 waits for the actual prompt and effective execution.
    profile_inputs.regime = strix::profile::startup_prefill_regime();
    // Only the explicit legacy switch expands at startup. D1 is resolved atomically on the actual prompt.
    namespace fp = strix::fast_profile;
    const auto& bundle = strix::ds41::fast_profile::kBundle;
    strix::profile::take_options(profile_engine(), user, profile_inputs);
    // No profile word: the entry point's preset (Effective passes the model's presets.default for the serve). The
    // baseline switch keeps the exact tier; an explicit word, '--profile exact' included, is never replaced.
    if (const char* base = raw_env("STRIX_DS41_BASELINE");
        implicit_profile && !profile_inputs.profile && !(set(base) && !zero(base))) {
        profile_inputs.profile = implicit_profile;
        r.notices.push_back(std::string("deepseek41 defaults: no --profile: the ") + std::string(strix::profile::name(*implicit_profile)) +
                            " preset (--profile exact or STRIX_DS41_BASELINE=1 keeps the exact tier)");
    }
    auto fast_env = fp::expand(bundle, raw_env);
    if (const char* value = raw_env("STRIX_DS41_FAST_DENSE_MIN_ROWS");
        fp::set(value) || fp::switch_on(raw_env(bundle.env)) || fp::switch_on(raw_env("STRIX_DS41_FAST_DENSE")))
        fast_env.emplace("STRIX_DS41_FAST_DENSE_MIN_ROWS", std::to_string(
            strix::ds41::fast_profile::dense_min_rows_value(value)));
    // The explicit Engram lever (not a bundle member): canonical value exported when set, like the members.
    if (const auto& e = strix::ds41::fast_profile::kEngram; fp::set(raw_env(e.env))) fast_env.emplace(e.env, fp::canonical(e, raw_env(e.env)));
    if (const auto& e = strix::ds41::fast_profile::kShared; fp::set(raw_env(e.env))) fast_env.emplace(e.env, fp::canonical(e, raw_env(e.env)));
    if (const auto& e = strix::ds41::fast_profile::kMoeF16; fp::set(raw_env(e.env))) fast_env.emplace(e.env, fp::canonical(e, raw_env(e.env)));
    // Canonicalize the relaxed-MoE companion OFF for explicit IU4. An explicit FAST_MOE or bundle switch still wins
    // and is subject to the prefix namespace's incompatibility check.
    if (const auto* i4 = raw_env("STRIX_DS41_FAST_I4"); i4 && std::string_view(i4) == "1" &&
        !fp::set(raw_env(bundle.env)) && !fp::set(raw_env("STRIX_DS41_FAST_MOE")))
        fast_env.insert_or_assign("STRIX_DS41_FAST_MOE", "0");
    profile_inputs.env = fp::lookup(fast_env, raw_env);
    r.profile = strix::profile::resolve(profile_engine(), profile_inputs);
    const auto& prompt_f16 = r.profile->find("prompt_q8_f16")->value;
    if (prompt_f16 != "0" && prompt_f16 != "1")
        throw std::invalid_argument("STRIX_DS41_PROMPT_Q8_F16 expects 0 or 1");
    if (prompt_f16 == "1" && r.profile->profile != strix::profile::Name::fast && !r.profile->is_turbo())
        throw std::invalid_argument("STRIX_DS41_PROMPT_Q8_F16 requires --profile fast or turbo");
    r.kv = strix::session::kv_precision::resolve(r.profile->profile, kv_request, kKvCaps);
    const auto profile_env = strix::profile::exports(*r.profile, fast_env);
    r.set_env = profile_env;
    if (!pack.empty()) r.set_env.emplace_back(pack_env, pack);
    if (baseline_cli) r.set_env.emplace_back("STRIX_DS41_BASELINE", "1");
    if (auto extra = strix::profile::profile_args(*r.profile); !extra.empty())
        user.insert(user.begin() + (!user.empty() && !user[0].empty() && user[0][0] != '-' ? 1 : 0), extra.begin(), extra.end());
    for (auto& n : r.profile->notices()) r.notices.push_back(std::move(n));
    const Getenv env = [&](const char* name) -> const char* {
        for (const auto& [k, v] : profile_env) if (k == name) return v.c_str();
        const char* value = raw_env(name);
        // The transport selector treats empty as automatic; baseline must also
        // export its rollback over an inherited empty value.
        if (name == strix::ds41::decode_xport_lever.env && !set(value)) return nullptr;
        return value;
    };
    const auto put = [&](const char* name, std::string value) {
        if (env(name) == nullptr) r.set_env.emplace_back(name, std::move(value));
    };
    const auto notice = [&](const std::string& s) { r.notices.push_back(std::string("deepseek41 defaults: ") + s); };
    const bool baseline = set(env("STRIX_DS41_BASELINE")) && !zero(env("STRIX_DS41_BASELINE"));
    {   // Hybrid sidecar overlay (STRIX_HYBRID_ROT_LUT_PACK, strix/weight/hybrid_rot_lut_overlay.hpp): opt-in, off when
        // unset. The shared resolver with this run's tier, for one rank and for the pair alike; the device forward opens
        // the pack and gates it with the tier exported here (its load writes the decline record of a refused tier).
        namespace hy = strix::weight::hybrid_rot_lut;
        const hy::Resolution hybrid = hy::resolve(strix::ds41::hybrid_rot_lut::kRoutedFamily, env, r.profile->profile, baseline);
        if (!hybrid.tier_export.empty()) put(hy::kTierEnv, hybrid.tier_export);
        if (hybrid.request.on() || hybrid.decline) {
            const char* dense6 = env("STRIX_DS41_ROT_LUT_DENSE6");
            const auto family = strix::ds41::hybrid_rot_lut::batch_family(
                app == App::serve && dense6 && std::string_view(dense6) == "1" &&
                !set(env("STRIX_DS41_TRELLIS")) && !set(env("STRIX_DS41_TRELLIS_MIX")), hybrid.request.tier);
            notice(hy::describe(family, hybrid));
        }
    }
    {   // The shared family multipliers this engine does not bind (strix/family_unbound_levers.hpp): a set
        // STRIX_PAGED_KV_MODE or STRIX_ROT_LUT_PACK is refused by name here, for the rank and the server alike; a set
        // STRIX_BLOCK_DRAFT_BURST or STRIX_PAGED_TRIGRAM_LOOKUP is a decline the process side records.
        static constexpr strix::family_unbound::Route route{"deepseek41", "device forward", false, false, false, false,
                                                             strix::weight::hybrid_rot_lut::kPackEnv};
        r.declines = strix::family_unbound::resolve(route, env, r.profile->profile, baseline).declines;
    }
    bool automatic_cohort = false;
    if (app == App::serve) {
        const auto route = last_value(user, "--serve-route");
        if (last_value(user, "--prefill-path") != "rows") {
            const auto* decode = env("STRIX_DS41_EXPERT_TP");
            const auto* prompt = env("STRIX_DS41_PREFILL_EXPERT_TP");
            const bool default_tp = !baseline && r.profile &&
                (r.profile->profile == strix::profile::Name::fast || r.profile->is_turbo());
            const bool decode_tp = set(decode) ? (*decode == '1') : default_tp;
            (void)ds41::expert_tp::prefill_mode(decode_tp, prompt ? prompt : "", true, false);
        }
        if ((route == "cohort" || route == "auto") && (has(user, "--prefix-cache-dir") || has(user, "--prefix-cache-disk-mb")))
            throw std::invalid_argument("--prefix-cache-dir and --prefix-cache-disk-mb require --serve-route native");
        const bool cache_special = last_value(user, "--cache-profile") == "agent" ||
            has(user, "--prefix-cache-dir") || has(user, "--prefix-cache-disk-mb") ||
            has(user, "--prefix-before-tail") || has(user, "--prefix-inrun-snapshots") ||
            has(user, "--prefix-session-snapshots");
        const auto pool = last_value(user, "--pool-positions");
        const auto frames = last_value(user, "--import-frames");
        bool hybrid_proposer = false;
        for (const auto& arg : user) {
            if (arg == "--hybrid-proposer") hybrid_proposer = true;
            if (arg == "--no-hybrid-proposer") hybrid_proposer = false;
        }
        const bool native_features = hybrid_proposer || has(user, "--native-experts") ||
            last_value(user, "--prefill-path") == "rows" ||
            has(user, "--vision") || has(user, "--hetero-listen") ||
            has(user, "--prompt-rows") || has(user, "--import-parked") || has(user, "--import-timeout-ms") ||
            (!frames.empty() && frames != "0") || (!pool.empty() && pool != "0") ||
            cache_special || serve_sessions_requested(user, env("STRIX_SESSION_CACHE"));
        automatic_cohort = !has(user, "--serve-route") && !baseline && !native_features;
        // Keep space for anchors and draft rows in one physical pass even when
        // DSpark is off. An explicit width still selects the A/B control.
        const bool cohort = route == serve::decode_route_name(serve::DecodeRoute::cohort) ||
            route == serve::decode_route_name(serve::DecodeRoute::automatic) || automatic_cohort;
        if (cohort) put("STRIX_DS41_BATCH_ROWS16", "1");
        r.serve_prefill_group = serve_prefill_group_policy(cohort, env).describe();
    }
    {
        // The engine reads the variable after the app applied set_env: STRIX_DS41_BASELINE=1 puts the communicator there.
        const char* value = env(strix::ds41::decode_xport_lever.env.data());
        const auto xport = strix::ds41::decode_xport_choice(baseline && !set(value) ? "0" : value);
        r.decode_xport = std::string(strix::ds41::decode_xport_name(xport.on)) + " (" +
                         (baseline && !set(value) ? "baseline" : strix::lever::origin_name(xport.origin)) + ")";
    }
    if (baseline) {
        strix::profile::for_each_default(default_items(), true, env, [&](const auto& row, const auto& value) {
            if (value.source == strix::profile::DefaultSource::baseline) put(row.env, value.value);
        });
        r.packs = {"overlay source=baseline reason=STRIX_DS41_BASELINE skips pack discovery",
                   "trellis source=baseline reason=STRIX_DS41_BASELINE skips pack discovery"};
        r.args = std::move(user);
        resolve_sessions(app, r, env, probe, true);
        return r;
    }

    // Discover the optional CB4 overlay independently of the paired trellis mix-B packs.
    const auto model = model_path(user);
    const char* packs_env = env("STRIX_DS41_PACKS");
    std::vector<std::string> roots;
    if (set(packs_env) && !zero(packs_env)) roots.emplace_back(packs_env);
    else if (!model.empty()) roots = {parent_dir(model) + "/packs", parent_dir(model)};
    const auto find = [&](const std::string& name, bool directory) -> std::string {
        for (const auto& root : roots) {
            const auto p = root + "/" + name;
            if (directory ? probe.dir(p) : probe.file(p)) return p;
        }
        return {};
    };
    const char* overlay_env = env("STRIX_DS41_OVERLAY");
    const char* trellis_env = env("STRIX_DS41_TRELLIS");
    if (zero(overlay_env)) r.unset_env.emplace_back("STRIX_DS41_OVERLAY");
    if (zero(trellis_env)) r.unset_env.emplace_back("STRIX_DS41_TRELLIS");
    if (zero(env("STRIX_DS41_TRELLIS_MIX"))) r.unset_env.emplace_back("STRIX_DS41_TRELLIS_MIX");
    const bool want_trellis = app != App::prefill;
    const std::string model_rev = (!model.empty() && probe.gguf_source_revision) ? probe.gguf_source_revision(model) : std::string();
    const std::string eff_model_rev = !model_rev.empty() ? model_rev : infer_source_revision_from_filename(model);
    const bool model_is_1214 = eff_model_rev == strix::deepseek41::pinned_source_revision_1214;
    if (set(overlay_env) && !zero(overlay_env)) {
        const auto file = std::filesystem::path(overlay_env).filename().string();
        if (file == "c-lm4-1214.gguf" || file == "c-nl4-1214.gguf" || file == "c-cb4-1214.gguf")
            notice("explicit 4.5 bpw overlay " + file + " tier=" + std::string(strix::profile::name(r.profile->profile)) +
                   " unqualified (gate_v2 pending)");
    }
    bool packed_dense = (set(overlay_env) && !zero(overlay_env)) ||
                        (want_trellis && set(trellis_env) && !zero(trellis_env));
    bool revision_mismatch = false;
    if (!zero(packs_env)) {
        const bool overlay_auto = !set(overlay_env);
        const bool trellis_auto = want_trellis && !set(trellis_env) && build.trellis_dense_r1;
        std::string overlay, overlay_name, overlay_declined, trellis_declined;
        if (overlay_auto) {
            std::vector<const char*> overlay_candidates;
            if (model_is_1214) {
                overlay_candidates.push_back("c-u6-1214.gguf");
            }
            overlay_candidates.push_back("c-u6.gguf");
            for (const char* cand : overlay_candidates) {
                const auto path = find(cand, false);
                if (path.empty()) continue;
                if (!model.empty()) {
                    const std::string ov_rev = probe.gguf_source_revision ? probe.gguf_source_revision(path) : std::string();
                    if (!pack_matches_base_revision(model_rev, model, ov_rev, path)) {
                        if (overlay_declined.empty()) overlay_declined = path;
                        continue;
                    }
                }
                overlay = path;
                overlay_name = cand;
                overlay_declined.clear();
                break;
            }
            if (overlay.empty() && !overlay_declined.empty())
                notice("optional overlay pack declined (" + overlay_declined + " does not match model checkpoint revision)");
        }
        auto k4 = trellis_auto ? find("ours-K4", true) : std::string();
        auto k5 = trellis_auto ? find("ours-K5", true) : std::string();
        if (!k4.empty() && !k5.empty() && !model.empty()) {
            const std::string k4_rev = probe.trellis_source_revision ? probe.trellis_source_revision(k4) : std::string();
            const std::string k5_rev = probe.trellis_source_revision ? probe.trellis_source_revision(k5) : std::string();
            if (!pack_matches_base_revision(model_rev, model, k4_rev, k4) ||
                !pack_matches_base_revision(model_rev, model, k5_rev, k5)) {
                trellis_declined = k4 + "," + k5;
                k4.clear();
                k5.clear();
                notice("optional trellis packs declined (" + trellis_declined + " do not match model checkpoint revision)");
            }
        }
        packed_dense = packed_dense || !overlay.empty() || (!k4.empty() && !k5.empty());
        revision_mismatch = !overlay_declined.empty() || !trellis_declined.empty();
        std::string missing;
        if (overlay_auto && overlay.empty() && overlay_declined.empty()) missing += " c-u6.gguf";
        if (trellis_auto && k4.empty() && trellis_declined.empty()) missing += " ours-K4/";
        if (trellis_auto && k5.empty() && trellis_declined.empty()) missing += " ours-K5/";
        if (want_trellis && !set(trellis_env) && !zero(trellis_env) && !build.trellis_dense_r1)
            notice("trellis packs off (this build has no dense_r1 trellis library: CMake STRIX_DS41_TRELLIS_API=dense_r1)");
        if (!missing.empty()) {
            if (roots.empty()) notice("production packs off (no MODEL.gguf in the arguments)");
            else notice("optional packs missing (not found:" + missing + " in " + roots.front() + (roots.size() > 1 ? " or " + roots[1] : "") +
                        "; set STRIX_DS41_PACKS=DIR)");
        }
        if (!overlay.empty()) {
            put("STRIX_DS41_OVERLAY", overlay);
            put("STRIX_DS41_CB4", "1");
        }
        if (!k4.empty() && !k5.empty()) {
            put("STRIX_DS41_TRELLIS", k4);
            put("STRIX_DS41_TRELLIS_MIX", "head=" + k5);
            put("STRIX_DS41_TRELLIS_SITES", "all");
            put("STRIX_DS41_TRELLIS_DENSE_FULL", "1");
            put("STRIX_DS41_TRELLIS_HEADOUT", "1");
        }
        const std::string where = roots.empty() ? std::string("no MODEL.gguf in the arguments")
                                                : "not found in " + roots.front() + (roots.size() > 1 ? " or " + roots[1] : "");
        if (zero(overlay_env)) r.packs.emplace_back("overlay source=off reason=STRIX_DS41_OVERLAY=0");
        else if (!overlay_auto) r.packs.emplace_back(std::string("overlay source=explicit path=") + overlay_env);
        else if (!overlay_declined.empty())
            r.packs.emplace_back("overlay source=declined path=" + overlay_declined + " reason=checkpoint revision mismatch");
        else if (!overlay.empty())
            r.packs.emplace_back("overlay source=discovered path=" + overlay + " reason=" +
                                 (overlay_name.empty() ? std::string("c-u6.gguf") : overlay_name) + " found");
        else r.packs.emplace_back("overlay source=missing reason=c-u6.gguf " + where);
        const char* mix_env = env("STRIX_DS41_TRELLIS_MIX");
        if (!want_trellis) r.packs.emplace_back("trellis source=off reason=prefill app (EP prefill keeps the dense path)");
        else if (zero(trellis_env)) r.packs.emplace_back("trellis source=off reason=STRIX_DS41_TRELLIS=0");
        else if (set(trellis_env)) r.packs.emplace_back(std::string("trellis source=explicit path=") + trellis_env);
        else if (!build.trellis_dense_r1) r.packs.emplace_back("trellis source=off reason=build has no dense_r1 trellis library");
        else if (!trellis_declined.empty())
            r.packs.emplace_back("trellis source=declined paths=" + trellis_declined + " reason=checkpoint revision mismatch");
        else if (!k4.empty() && !k5.empty())
            r.packs.emplace_back("trellis source=discovered k4=" + k4 + " k5=" + k5 +
                                 (set(mix_env) && !zero(mix_env) ? std::string(" mix=explicit") : std::string()) +
                                 " reason=ours-K4/ and ours-K5/ found (independent of the overlay)");
        else
            r.packs.emplace_back(std::string("trellis source=missing reason=mix-B needs both ours-K4/ and ours-K5/:") +
                                 (k4.empty() ? " ours-K4/" : "") + (k5.empty() ? " ours-K5/" : "") + "; " + where);
    } else {
        r.packs = {"overlay source=off reason=STRIX_DS41_PACKS=0", "trellis source=off reason=STRIX_DS41_PACKS=0"};
    }
    if (!packed_dense && !model.empty() && (r.profile->profile == strix::profile::Name::fast || r.profile->is_turbo())) {
        const char* u6 = env("STRIX_DS41_DENSE_U6");
        std::string_view mode = u6 ? u6 : "";
        if (app == App::serve) {
            for (std::string_view arg : user) {
                if (arg == "--dense-u6-onfly") mode = "1";
                else if (arg.starts_with("--dense-u6-onfly=")) mode = arg.substr(17);
            }
        }
        if (mode.empty() || mode == "0" || mode == "off") {
            r.profile->add_decline({"dense_format", want_trellis ? "U6/trellis" : "U6", "Q8_0",
                                    strix::profile::DeclineOrigin::load, {},
                                    revision_mismatch ? "no compatible dense pack (checkpoint revision mismatch)"
                                                      : "dense packs unavailable or disabled"});
        }
    }
    if (app == App::prefill) put("STRIX_DS41_EXPERT_TP", "0");
    // Turbo prefill default only. Decode packing always requires explicit selection.
    // Respect explicit STRIX_DS41_WIRE_INT8 and STRIX_TP2_WIRE_INT8 overrides.
    if (r.profile && r.profile->is_turbo() &&
        !set(env("STRIX_DS41_WIRE_INT8")) && !set(env("STRIX_TP2_WIRE_INT8"))) {
        put("STRIX_DS41_WIRE_INT8", "1");
    }

    std::vector<std::string> def;
    const auto transport = last_value(user, "--transport");
    const bool two_ranks = !transport.empty() && transport != "single";
    // One set for every two-rank entry point (rank, batch and the server): the server's built-in values are the same, so
    // the resolved arguments and the parity gate (tests/serve_cli_parity_tests.cpp) show them for both.
    if (app == App::rank || app == App::batch || app == App::serve) {
        if (two_ranks && !has(user, "--no-tp-attention")) def.emplace_back("--tp-attention");
        if (!has(user, "--engram-mapped")) def.emplace_back("--engram-direct");
    }
    // One DSpark asset discovery for every entry point that drafts (the server; the batch tool's --mode spec): the first
    // *DRAFTER_SUFFIX next to the model, else in the first pack root, and the pruned vocabulary from the packs.
    const auto drafter_suffix = std::string(strix::model_data::deepseek_v4_1_flash::drafter::file_suffix);
    const auto find_draft = [&] {
        std::string draft;
        for (const auto& root : std::vector<std::string>{parent_dir(model), roots.empty() ? std::string() : roots.front()}) {
            if (root.empty() || !draft.empty()) continue;
            draft = select_matching_drafter(root, model, drafter_suffix, probe.list(root), model_rev,
                                            {}, probe.gguf_source_revision);
        }
        return draft;
    };
    const auto find_draft_vocab = [&] {
        const auto vocab = find("vocab", true);
        return !vocab.empty() && probe.file(vocab + "/core48k.bin") && probe.file(vocab + "/core32k.bin") ? vocab : std::string();
    };
    if (app == App::batch && last_value(user, "--mode") == "spec" && !has(user, "--draft") && !model.empty()) {
        if (::strix::envcfg::parse_flag(env("STRIX_DS41_SPEC_ARBITER"), false)) {  // the batch tool's own reading
            // copy windows only (the arbiter's own mode): no drafter is added
        } else if (strix::session::speculation_environment_off(env(strix::session::speculation_environment))) {
            notice("batch DSpark off (STRIX_MTP=0)");
        } else if (const auto draft = find_draft(); draft.empty()) {
            notice("batch DSpark off (no *" + drafter_suffix + " next to the model)");
        } else {
            def.insert(def.end(), {"--draft", draft});
            if (!has(user, "--vocab")) {
                if (const auto vocab = find_draft_vocab(); !vocab.empty()) def.insert(def.end(), {"--vocab", "auto:" + vocab});
                else notice("batch DSpark vocabulary full (no vocab/core48k.bin + core32k.bin in the packs)");
            }
        }
    }
    if (app == App::serve) {
        // --vision: its peak footprint is not in the automatic sizing's admission (the app refuses an explicit
        // --prefill-rows auto beside it), so use a conservative explicit piece by default.
        const bool vision_rows = has(user, "--vision") && !has(user, "--prefill-rows");
        const bool hetero_tail = has(user, "--hetero-listen");
        def.insert(def.end(), {"--peer-timeout", "120", "--prefill-path", hetero_tail ? "rows" : "device", "--slots", "8"});
        // Native admission distinguishes an omitted size from an explicit
        // request for late auto sizing. Keep that distinction through parsing.
        if (vision_rows || !has(user, "--native-experts"))
            def.insert(def.end(), {"--prefill-rows", vision_rows ? "512" : "auto"});
        if (vision_rows)
            notice("--vision: --prefill-rows 512 instead of auto (the vision peak footprint is outside the automatic "
                   "sizing; an explicit --prefill-rows N on both ranks chooses another piece)");
        if (has(user, "--native-experts") && !hetero_tail && last_value(user, "--prefill-path") != "rows" &&
            !has(user, "--layer-span-prefill") && !has(user, "--no-layer-span-prefill"))
            def.emplace_back("--layer-span-prefill");
        if (automatic_cohort)
            def.insert(def.end(), {"--serve-route", std::string(serve::decode_route_name(serve::DecodeRoute::automatic))});
        if (has(user, "--no-dspark") || has(user, strix::session::speculation_opt_out_flag.data()) || has(user, "--dspark") ||
            model.empty()) {
        } else if (strix::session::speculation_environment_off(env(strix::session::speculation_environment))) {
            notice("serve DSpark off (STRIX_MTP=0)");
        } else if ([&] {
            ServeCachePolicy cache;
            for (std::size_t i = 0; i < user.size(); ++i) {
                const auto& key = user[i];
                std::string_view value;
                if (ServeCachePolicy::takes_value(key)) {
                    if (++i >= user.size()) throw std::invalid_argument(key + " needs a value");
                    value = user[i];
                }
                (void)cache.parse(key, value);
            }
            return cache.prefix_session && !cache.no_session && !cache.no_cache;
        }()) {
            notice("serve DSpark off (--prefix-session-snapshots is not exact with --dspark)");
        } else if (has(user, "--native-experts") && last_value(user, "--slots") == "1" &&
                   !has(user, "--hybrid-proposer") && !has(user, "--dspark-window")) {
            notice("serve DSpark off (--native-experts with --slots 1: drafter memory evicts disk-tiered experts; pass --dspark to force)");
        } else {
            const auto draft = find_draft();
            if (draft.empty()) {
                notice("serve DSpark off (no *" + drafter_suffix + " next to the model)");
            } else {
                def.insert(def.end(), {"--dspark", draft});
                if (!has(user, "--dspark-vocab")) {
                    if (const auto vocab = find_draft_vocab(); !vocab.empty()) def.insert(def.end(), {"--dspark-vocab", "auto:" + vocab});
                    else notice("serve DSpark vocabulary full (no vocab/core48k.bin + core32k.bin in the packs)");
                }
            }
        }
    }
    // MODEL first (the documented form), the defaults, then the rest of the user's arguments (theirs win).
    if (!user.empty() && !user[0].empty() && user[0][0] != '-') {
        r.args.push_back(user[0]);
        r.args.insert(r.args.end(), def.begin(), def.end());
        r.args.insert(r.args.end(), user.begin() + 1, user.end());
    } else {
        r.args = def;
        r.args.insert(r.args.end(), user.begin(), user.end());
    }
    resolve_sessions(app, r, env, probe, false);
    return r;
}

std::string describe(App app, const Resolved& r) {
    std::ostringstream o;
    o << "app " << app_name(app) << '\n';
    if (r.profile) o << r.profile->describe();
    o << strix::weight::family_plan_notice(r.weight_plans);
    for (const auto& [k, v] : r.set_env) o << "env " << k << '=' << v << '\n';
    for (const auto& k : r.unset_env) o << "unset " << k << '\n';
    for (const auto& a : r.args) o << "arg " << a << '\n';
    for (const auto& p : r.packs) o << "packs " << p << '\n';
    o << "decode_xport " << r.decode_xport << '\n';
    o << r.serve_prefill_group;
    o << "session cache " << (r.session.enabled ? "on" : "off") << "\n"
      << "session ram_bytes " << r.session.ram_bytes << "\n"
      << "session max_parked " << r.session.max_parked << "\n"
      << "session disk " << (r.session.disk ? "on" : "off") << "\n"
      << "session disk_bytes " << r.session.disk_bytes << "\n"
      << "session directory " << r.session.directory << "\n"
      << "session reason " << r.session.reason << "\n";
    for (const auto& n : r.notices) o << "notice " << n << '\n';
    for (const auto& d : r.declines) o << "decline " << strix::profile::decline_line(d) << '\n';
    return o.str();
}

DsparkSettings resolve_dspark_settings() {
    const char* raw = ::strix::envcfg::text("STRIX_DS41_COPY_ROWS");
    const bool copy_rows8 = raw != nullptr && std::strcmp(raw, "8") == 0;  // anything else: six rows
    // Report the row count rather than the raw text.
    ::strix::envcfg::record("STRIX_DS41_COPY_ROWS", raw, copy_rows8 ? "8" : "6");
    return {copy_rows8, ::strix::envcfg::flag("STRIX_DS41_SPEC_ARBITER", false)};
}

Effective::Effective(App app, int& argc, char**& argv, const Build& build) {
    namespace kvp = ::strix::session::kv_precision;
    const auto kv_request = kvp::extract(argc, argv);
    std::vector<std::string> in(argv + 1, argv + argc);
    Probe probe;
    probe.available_memory = []() -> std::uint64_t {
#ifdef _WIN32
        MEMORYSTATUSEX status{};
        status.dwLength = sizeof(status);
        return GlobalMemoryStatusEx(&status) ? status.ullAvailPhys : 0;
#else
        return ::strix::host_memory::read_meminfo().available;
#endif
    };
#ifndef _WIN32
    probe.usable_memory = [] { return ::strix::host_memory::usable_above_floor(::strix::host_memory::read_meminfo()); };
#endif
    probe.writable_space = [](const std::string& p) -> std::uint64_t {
        std::error_code ec;
        std::filesystem::create_directories(p, ec);
        if (ec) return 0;
        // Unique probe: never truncate an existing cache or another process's probe.
        const auto test = std::filesystem::path(p) / (".probe-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        if (!std::filesystem::create_directory(test, ec) || ec) return 0;
        std::ofstream out(test / "write", std::ios::binary);
        out.put('x'); out.close();
        const bool ok = static_cast<bool>(out);
        std::filesystem::remove(test / "write", ec);
        std::filesystem::remove(test, ec);
        if (!ok || ec) return 0;
        const auto space = std::filesystem::space(p, ec);
        return ec ? 0 : space.available;
    };
    // A pack the loader could not open is not discovered (same as missing) instead of failing later at load.
    probe.file = [](const std::string& p) {
        std::error_code ec;
        return std::filesystem::is_regular_file(p, ec) && std::ifstream(p, std::ios::binary).good();
    };
    probe.dir = [](const std::string& p) { std::error_code ec; return std::filesystem::is_directory(p, ec); };
    probe.list = [](const std::string& d) {
        std::vector<std::string> out;
        std::error_code ec;
        for (std::filesystem::directory_iterator it(d, ec), end; !ec && it != end; it.increment(ec)) out.push_back(it->path().filename().string());
        return out;
    };
    probe.gguf_source_revision = [](const std::string& p) { return read_gguf_source_revision(p); };
    probe.trellis_source_revision = [](const std::string& d) { return read_trellis_dir_source_revision(d); };
    auto r = resolve(app, in, [](const char* n) { return ::strix::envcfg::lookup_unrecorded(n); }, probe, build, kv_request,
                     app == App::serve ? std::optional<strix::profile::Name>(kImplicitServeProfile) : std::nullopt);
    kvp::emit_receipt(r.kv);
    if (!r.print_only && r.profile) r.profile->weights.require_honoured();
    for (const auto& [k, v] : r.set_env) {
#ifdef _WIN32
        _putenv_s(k.c_str(), v.c_str());
#else
        const bool governed = std::any_of(profile_table.begin(), profile_table.end(),
            [&](const auto& row) { return row.env == k; });
        ::setenv(k.c_str(), v.c_str(), (governed || k == "STRIX_DS41_BASELINE" || k == strix::weight::hybrid_rot_lut::kPackEnv) ? 1 : 0);
#endif
    }
    for (const auto& k : r.unset_env) {
#ifdef _WIN32
        _putenv_s(k.c_str(), "");
#else
        ::unsetenv(k.c_str());
#endif
    }
    profile_json_storage() = r.profile ? r.profile->json() : std::string();
    profile_storage() = r.profile;
    if (r.print_only) {
        (void)resolve_dspark_settings();
        std::cout << describe(app, r) << ::strix::envcfg::describe();
        std::cout.flush();
        std::exit(0);
    }
    for (const auto& n : r.notices) std::cerr << n << '\n';
    for (const auto& d : r.profile->adapter_declines) (void)strix::profile::record_decline(d, std::cerr);
    for (const auto& d : r.declines) (void)strix::profile::record_decline(d, std::cerr);
    // Receipt line on stderr (stdout stays the app's own, e.g. --describe-json); the serve also reports it in its
    // capabilities.
    std::cerr << "profile " << profile_json_storage() << '\n';
    storage_.reserve(r.args.size() + 1U);
    storage_.emplace_back(argv[0]);
    storage_.insert(storage_.end(), r.args.begin(), r.args.end());
    for (auto& s : storage_) ptrs_.push_back(s.data());
    ptrs_.push_back(nullptr);
    argc = static_cast<int>(storage_.size());
    argv = ptrs_.data();
}

}  // namespace strix::deepseek41::pair_defaults
