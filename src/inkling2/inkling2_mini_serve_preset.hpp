#pragma once

// Inkling 2 Mini serve presets (data for the shared binder strix/profile/serve_preset.hpp). The command line
// (apps/inkling2_mini_cli.hpp) and the server (src/inkling2/inkling2_mini_serve.cpp) both bind through the one
// dispatcher below, so STRIX_SERVE_PRESET resolves identically in both.
//
// turbo-wide: the TURBO profile with the block drafter (discovered beside the checkpoint, TURBO default on HIP) at an
// adaptive depth (STRIX_SPEC_FIXED_DEPTH=0, cohort rounds keep acceptance trim through STRIX_SERVE_FIXED_DEPTH=1), its
// W6 projections and W6 shared head, the replayed speculative round and decode step, and the HIP decode levers of this
// configuration (prefill attention stays on the FAST route). HIP gfx1151 only.
//
// turbo-wide is also the low-bit image, one format per role. With its drafter, the attention projections are W6 tiled
// images (STRIX_INK_W6_TILED_ATTENTION, read by STRIX_INK_W6_REGISTER_B), so SP4 (strix.sp4t) takes only the head
// (STRIX_INK_LOWBIT_HEAD=sp4t; an SP4 attention arm would bind a second format to the attention roles, which
// profile::resolve_resident_weight_roles refuses at startup). Plain decode (drafter or speculation off) binds the
// plain set instead (kTurboWidePlainMembers): SP4 attention projections, output gate and head, no W6 attention.
// NVFP4 experts on every layer (STRIX_MOE_EXPERTS_NVFP4=optimal21: the checkpoint's MXFP8 layers are transcoded at
// load by the shared NVFP4 codec, weight/formats/microscaled_encode.hpp); K/V stays with the shared resolver (no
// preset word, see kTurboWideKv; the wide set keeps nvfp4 under TURBO on HIP). When the plain set binds the SP4 gate
// arm (kPresetGateArm), the load keeps its measured band (kMiniSp4GateDecodeBand, checked by
// mini_preset_gate_admission): outside it the instance runs sp4t-attn with a strix-decline line; inside it a missing
// gate pack refuses the start (no silent fallback).
#include "strix/profile/decline.hpp"
#include "strix/profile/serve_preset.hpp"
#include "strix/profiles/inkling2_mini.hpp"
#include "strix/serve/serve_switches.hpp"
#include "strix/session/kv_precision.hpp"

#include <array>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <optional>
#include <ostream>
#include <span>
#include <string_view>

namespace strix::inkling2 {

namespace mini_serve_preset {

namespace sp = profile::serve_preset;

inline constexpr std::array<sp::Member, 23> kTurboWideMembers{{
    // Drafter: W6 projections, W6 shared head (selector), W6 split-K schedule, one-pass top-k.
    {"draft-w6", "STRIX_DRAFT_W6", "1"},
    {"draft-w6-head", "STRIX_INK_W6_DRAFT_HEAD", "1"},
    {"draft-w6-split-k", "STRIX_INK_W6_DRAFT_SPLIT_K4", "1"},
    {"w6-tiled-split-k", "STRIX_HIP_Q6P32_TILED", "1"},
    // Register-B reads the tiled W6 attention images (profile/tensor_w6.hpp refuses it without them).
    {"w6-tiled-attention", "STRIX_INK_W6_TILED_ATTENTION", "1"},
    {"w6-register-b", "STRIX_INK_W6_REGISTER_B", "1"},
    {"draft-topk-onepass", "STRIX_DFLASH_TOPK_ONEPASS", "1"},
    // Drafter attention: split-KV window block attention (shared drafter lever; HIP TURBO only).
    {"draft-splitkv-window", profile::drafter::kSplitKvWindowEnv, "1"},
    // Depth: STRIX_SPEC_FIXED_DEPTH=0 drops the forced K = 7 everywhere, not only on the C1 chain route (gfx1151 C1
    // 2.3K: adaptive 57.57 vs fixed K=7 48.90 tok/s, +17.7 %; explicit STRIX_SPEC_FIXED_DEPTH=N still overrides).
    // Cohort rounds of every width then follow STRIX_SERVE_FIXED_DEPTH=1, which keeps the acceptance trim
    // (fixed_kv_cohort.hpp), so the cohort depth schedule changes too (C4 / C8 A/B against =7 is still pending).
    {"fixed-depth-chain", "STRIX_SPEC_FIXED_DEPTH", "0"},
    {"fixed-depth-cohort", "STRIX_SERVE_FIXED_DEPTH", "1"},
    // Full-decode graphs: the replayed speculative round and the replayed decode step (the CUDA fixed round
    // declines on HIP; replay is its HIP form).
    {"spec-replay", "STRIX_SERVE_SPECULATIVE_REPLAY", "1"},
    {"step-replay", "STRIX_DECODE_STEP_REPLAY", "1"},
    // Decode levers of this configuration.
    {"gqa-prologue", "STRIX_SERVE_PREPARED_GQA_PROLOGUE", "1"},
    {"controller-fusion", "STRIX_RESIDUAL_CONTROLLER_FUSED", "1"},
    {"residual-fusion", "STRIX_HIP_DECODE_RESIDUAL_FUSION", "1"},
    {"decode-split-fill", "STRIX_HIP_DECODE_SPLIT_FILL", "1"},
    // Verify windows: the K+1 rows of one request share K and V, so the window WMMA route (bq32) packs the rows x GQA
    // group into one query tile and reads each key tile once per window; without it every verify row runs its own
    // lane flash over the same keys (gfx1151 C8 depth 7: decode attention 31.4 -> 19.1 ms per 64-row round).
    // "1" (window) on purpose, not the lever's one-row "row" mode: verify windows are multi-row by construction.
    {"decode-wmma-window", "STRIX_HIP_DECODE_WMMA", "1"},
    {"moe-fp16", "STRIX_HIP_MOE_FP16", "1"},
    // Router: K-split stays off (explicit =1 still selects it). It is live only on visits of <= 8 rows (the fused
    // router), where it has no measured cost effect (gfx1151 C1, 8-row rounds: 48.41 / 48.58 / 54.00 ms with it vs
    // 48.01 / 48.33 / 54.18 without; 64-row C8 rounds do not run it). It changes the router weight bits of most
    // rows with the same expert picks (host count: 83 % of rows, no pick changed), so the token stream of a long
    // request leaves the unsplit one: the C1 and C8 deltas seen with it bound were round counts of those other
    // streams (C1 122 vs 108 rounds on one prompt, C8 9 rounds fewer in the two-lane tail), not router time.
    {"route-ksplit", "STRIX_HIP_MOE_ROUTE_KSPLIT", "0"},
    // Prefill: keep FAST prefill attention off the 64-row BF16 tile route by default (gfx1151 2.3K: 1,800 vs 1,490
    // tok/s; 35K silicon receipt: 1,090 -> 1,540 tok/s when turning STRIX_HIP_TURBO_PREFILL_ATTN=1 off, i.e. =1 is
    // -29 %; explicit =1 still selects it). That receipt predates the register schedule of the tile
    // (attn_core/bf16_relative_bias_prefill.hpp: DPP reductions, no scratch reloads in the key loops), which has no
    // device timing yet: the pin stays until an interleaved A/B at 2.3K and 35K shows the route ahead.
    {"prefill-attn", "STRIX_HIP_TURBO_PREFILL_ATTN", "0"},
    // Top-k fused selector of the drafter (HIP default; stated so the receipt names it).
    {"draft-topk-fused", "STRIX_HIP_DFLASH_TOPK_FUSED", "1"},
    // Low-bit image: SP4 head only (the attention roles are the W6 tiled images above: one format per role) ...
    {"sp4-head", "STRIX_INK_LOWBIT_HEAD", "sp4t"},
    // ... and NVFP4 experts on every layer (MXFP8 layers transcoded at load, optimal21 scale search).
    {"experts-nvfp4", "STRIX_MOE_EXPERTS_NVFP4", "optimal21"},
}};
// Plain decode (drafter or speculation off): SP4 attention projections, output gate and head (the gate arm,
// band-checked at load) in place of the W6 attention images. gfx1151 C1 6.4K, same binary: plain 43.4 (W6) -> 46.0
// tok/s, while the speculative round loses with SP4 attention (94.5 -> 81.1 tok/s), so only the plain set binds it.
// The SP4 projections refill their weight ring after the stage's WMMAs, and the SP4 output projection carries its round,
// post convolution, residual add and next readout (+ RMS) as one launch (both bit-equal to the separate schedule).
// sp3-short: SP3 experts (when STRIX_MOE_EXPERTS_SP3=1 selects them) decode on the short register-WMMA program with
// their own N128 image; a no-op on NVFP4 experts.
// residual-split: the one-row residual readouts / transitions on the split schedule (same bits).
inline constexpr std::array<sp::Member, 8> kTurboWidePlainMembers{{
    {"w6-tiled-attention", "STRIX_INK_W6_TILED_ATTENTION", "0"},
    {"w6-register-b", "STRIX_INK_W6_REGISTER_B", "0"},
    {"sp4-attn-gate", "STRIX_INK_LOWBIT_HEAD", "sp4t-attn-gate"},
    {"sp4-refill-after", "STRIX_HIP_SP4_REFILL_AFTER", "1"},
    {"sp4-row-tail", "STRIX_HIP_SP4_ROW_TAIL", "1"},
    {"sp3-short", "STRIX_HIP_MOE_SP3_SHORT", "1"},
    // Attention: sliding visits run 16 key splits x 8 KV heads. The E4M3 visit ring (STRIX_HIP_DECODE_FP8_RING) is
    // one-lane only and stays an explicit switch.
    {"step-splits", "STRIX_HIP_DECODE_STEP_SPLITS", "16"},
    {"residual-split", "STRIX_HIP_RESIDUAL_SPLIT", "1"},
}};
inline constexpr std::string_view kTurboWideLowBitHead = "sp4t";
// The SP4 gate arm: when a preset binds it, the load checks its measured band and requires its pack (preset_gate).
inline constexpr std::string_view kPresetGateArm = "sp4t-attn-gate";
// The preset's KV word: none. The shared resolver (session::kv_form_matrix::resolve) keeps native BF16 on this row,
// because compact KV is a capacity lever there (capacity_only: it pays only under resident memory pressure). A preset
// word "fp8" would bypass that rule as an explicit request, and at 4K C8 on gfx1151 the FP8 arm measured slower than
// native (same binary, --kv native vs fp8). An explicit --kv still selects any admitted form.
inline constexpr std::string_view kTurboWideKv = {};

// fast-wide: the FAST default execution on HIP gfx1151. Carries only target-bit-exact HIP graph/schedule levers
// (replayed speculative rounds and decode steps, adaptive chain depth + cohort acceptance trim, prologue/controller/
// residual/split-fill fusion) and FAST-admitted drafter-only levers (W6 draft weights/head/split-K, tiled Q6P32,
// one-pass & fused top-k). Leaves target arithmetic to FAST's own qualified startup ladder (BF16 attention, BQ16 decode
// WMMA window, optimal21 NVFP4 experts, BF16 head) so FAST target bits stay unchanged and TURBO nests FAST.
inline constexpr std::array<sp::Member, 14> kFastWideMembers{{
    {"draft-w6", "STRIX_DRAFT_W6", "1"},
    {"draft-w6-head", "STRIX_INK_W6_DRAFT_HEAD", "1"},
    {"draft-w6-split-k", "STRIX_INK_W6_DRAFT_SPLIT_K4", "1"},
    {"w6-tiled-split-k", "STRIX_HIP_Q6P32_TILED", "1"},
    {"draft-topk-onepass", "STRIX_DFLASH_TOPK_ONEPASS", "1"},
    {"draft-topk-fused", "STRIX_HIP_DFLASH_TOPK_FUSED", "1"},
    {"fixed-depth-chain", "STRIX_SPEC_FIXED_DEPTH", "0"},
    {"fixed-depth-cohort", "STRIX_SERVE_FIXED_DEPTH", "1"},
    {"spec-replay", "STRIX_SERVE_SPECULATIVE_REPLAY", "1"},
    {"step-replay", "STRIX_DECODE_STEP_REPLAY", "1"},
    {"gqa-prologue", "STRIX_SERVE_PREPARED_GQA_PROLOGUE", "1"},
    {"controller-fusion", "STRIX_RESIDUAL_CONTROLLER_FUSED", "1"},
    {"residual-fusion", "STRIX_HIP_DECODE_RESIDUAL_FUSION", "1"},
    {"decode-split-fill", "STRIX_HIP_DECODE_SPLIT_FILL", "1"},
}};

// Named by the preset, not carried by this build: printed on the receipt as pending, never exported.
inline constexpr std::array<std::string_view, 1> kTurboWidePending{{
    "STRIX_HIP_DECODE_PANEL_PAIRS",
}};

inline constexpr std::array<sp::Preset, 2> kPresets{{
    {.name = "turbo-wide", .tier = profile::Name::turbo, .backend = "hip", .members = kTurboWideMembers,
     .pending = kTurboWidePending, .kv = kTurboWideKv, .plain = kTurboWidePlainMembers, .tier_default = true},
    {.name = "fast-wide", .tier = profile::Name::fast, .backend = "hip", .members = kFastWideMembers,
     .pending = {}, .kv = kTurboWideKv, .plain = {}, .tier_default = true},
}};


// Writes a preset switch through the one serve-preset exporter (serve::export_switch; an explicit value stays).
inline bool export_preset_switch(const char* key, const char* value) { return serve::export_switch(key, value); }

}  // namespace mini_serve_preset

// STRIX_SERVE_PRESET values of Inkling 2 Mini. 'wide' is the switch set of strix/profiles/inkling2_mini.hpp (FAST or
// TURBO, CUDA and HIP members); 'turbo-wide' is the serve_preset table above (TURBO, HIP).
enum class MiniServePreset { none, wide, turbo_wide };

// The one dispatcher: reads STRIX_SERVE_PRESET once and names the sub-binder that owns the value. Unset, empty, "0"
// and "off" are none; any other value that neither sub-binder owns throws here (the only refusal of an unknown name).
[[nodiscard]] inline MiniServePreset mini_serve_preset_requested(const profile::Lookup& env = {}) {
    const auto wanted = profile::serve_preset::requested(env);
    if (wanted.empty() || wanted == "0" || wanted == "off") return MiniServePreset::none;
    if (wanted == kMiniServePreset.value) return MiniServePreset::wide;
    for (const auto& preset : mini_serve_preset::kPresets)
        if (preset.name == wanted) return MiniServePreset::turbo_wide;
    throw std::invalid_argument(std::string(profile::serve_preset::kEnv) + "=" + std::string(wanted) +
                                " is not a preset of this model (wide, fast-wide, turbo-wide)");
}

// The tier default refuses nothing (Preset::tier_default): an explicit weight choice that takes a role turbo-wide also
// binds leaves it unbound, with one strix-decline/v1 line, and the TURBO column runs as it did before the default. Those
// choices are a weight qualification arm (--qualify-q8, --qualify-weights, --qualify-decode-weights, --no-weight-q8;
// they combine with no SP4 head arm) and an explicit STRIX_INK_LOWBIT_HEAD arm with attention roles (sp4t-attn*: one
// format per role, turbo-wide's attention roles are its W6 tiled images). An explicit 0 or sp4t agrees with the
// preset (explicit wins per member). The command line and the server pass the same parsed weight options, so every
// resolution of one process (the serve factory resolves at validate, inspect and create) decides the same way.
inline bool mini_tier_default_yields(std::string_view backend, const std::optional<profile::Name>& tier,
                                     bool drafter_off, bool speculation_off, bool explicit_weight_arm,
                                     const profile::Lookup& env, std::ostream* log) {
    const auto& preset = mini_serve_preset::kPresets.front();
    if (!preset.tier_default || !tier || *tier != preset.tier || backend != preset.backend || drafter_off ||
        speculation_off)
        return false;
    const char* head = profile::environment(env, "STRIX_INK_LOWBIT_HEAD");
    const std::string_view head_arm = head == nullptr ? std::string_view{} : std::string_view(head);
    const bool head_roles = !head_arm.empty() && head_arm != "0" && head_arm != "sp4t";
    if (!explicit_weight_arm && !head_roles) return false;
    if (log != nullptr)
        *log << profile::decline_line({.lever = std::string(profile::serve_preset::kEnv),
                                       .requested = std::string(preset.name) + "(tier-default)",
                                       .effective = "off",
                                       .origin = profile::DeclineOrigin::conflict,
                                       .regime = {},
                                       .reason = explicit_weight_arm
                                                     ? "an explicit weight qualification arm takes the head role"
                                                     : "STRIX_INK_LOWBIT_HEAD=" + std::string(head_arm) +
                                                           " takes the attention roles of the W6 images"})
             << '\n';
    return true;
}

// The turbo-wide sub-binder (serve_preset table), called by the dispatcher right after option parsing because it
// binds the tier when none was requested. Inactive for any other value. Its members are exported to the process and
// bound into `env` (the lookup the profile and the drafter read), so both read the same values.
// `kv` is the launcher's --kv request: the preset KV word fills it when no --kv was given, so the one KV resolver
// (resolve_mini_kv) reads the same request in the command line and the server (nullptr: the word is only receipted).
inline profile::serve_preset::Binding bind_mini_turbo_wide_preset(std::string_view backend,
    std::optional<profile::Name>& tier, bool drafter_off, bool speculation_off, std::ostream* log,
    profile::Lookup& env, const profile::Export& put = mini_serve_preset::export_preset_switch,
    session::kv_precision::Request* kv = nullptr, bool explicit_weight_arm = false) {
    // turbo-wide by name, or unset: the shared binder then binds it as the TURBO default on HIP (Preset::tier_default:
    // explicit --profile turbo with the drafter admitted; gfx1151 C1 97.5 / C8 212.5 vs 48.2 / 90.8 without it).
    const auto kind = mini_serve_preset_requested(env);
    if (kind == MiniServePreset::wide || (kind == MiniServePreset::none && !profile::serve_preset::requested(env).empty()))
        return {};
    if (kind == MiniServePreset::none && mini_tier_default_yields(backend, tier, drafter_off, speculation_off,
                                                                  explicit_weight_arm, env, log))
        return {};
    namespace kvp = session::kv_precision;
    const std::string_view explicit_kv = kv == nullptr ? std::string_view{}
                                         : kv->native  ? std::string_view("native")
                                         : !kv->variant.empty() ? std::string_view(kv->variant)
                                         : kv->value   ? kvp::word(*kv->value)
                                                       : std::string_view{};
    auto binding = profile::serve_preset::bind(mini_serve_preset::kPresets,
        {.tier = tier, .backend = backend, .drafter_off = drafter_off, .speculation_off = speculation_off,
         .kv = explicit_kv},
        tier, log, env, put);
    if (kv != nullptr && binding.active() && !binding.kv.empty() && !kv->given())
        kvp::set(*kv, binding.kv, std::string(profile::serve_preset::kEnv) + "=" + std::string(binding.preset->name));
    std::map<std::string, std::string, std::less<>> bound;
    for (const auto& b : binding.levers)
        if (b.source == profile::serve_preset::Source::preset) bound.emplace(std::string(b.member.env), b.value);
    if (!bound.empty())
        env = [source = std::move(env), values = std::move(bound)](const char* key) -> const char* {
            if (const auto it = values.find(std::string_view(key)); it != values.end()) return it->second.c_str();
            return profile::environment(source, key);
        };
    return binding;
}

// The dispatcher's two call points (the same in the command line and the server):
//   option stage (before the profile default): bind_mini_serve_preset_options -> turbo-wide binds here;
//   tier stage (after the decode step plan):   bind_mini_serve_preset          -> wide binds here.
// Each stage ignores the other's value; both go through mini_serve_preset_requested(), so an unknown value throws once, at the
// option stage.
// The option stage's result: which sub-binder owns the value, and whether the SP4 gate arm came from a preset (not
// from an explicit STRIX_INK_LOWBIT_HEAD; turbo-wide binds it on plain decode only): the launcher copies it into MiniWeightOptions::preset_gate, which makes the
// load check the gate's measured band and require its pack (mini_preset_gate_admission).
struct MiniServePresetOptions {
    MiniServePreset kind = MiniServePreset::none;
    bool preset_gate = false;
};
inline MiniServePresetOptions bind_mini_serve_preset_options(std::string_view backend,
    std::optional<profile::Name>& tier, bool drafter_off, bool speculation_off, std::ostream* log,
    profile::Lookup& env, const profile::Export& put = mini_serve_preset::export_preset_switch,
    session::kv_precision::Request* kv = nullptr, bool explicit_weight_arm = false) {
    MiniServePresetOptions out{mini_serve_preset_requested(env)};
    if (out.kind == MiniServePreset::wide) return out;
    const auto binding = bind_mini_turbo_wide_preset(backend, tier, drafter_off, speculation_off, log, env, put, kv,
                                                     explicit_weight_arm);
    if (binding.active()) out.kind = MiniServePreset::turbo_wide;
    for (const auto& b : binding.levers)
        out.preset_gate |= b.source == profile::serve_preset::Source::preset && b.member.env == "STRIX_INK_LOWBIT_HEAD" &&
                           b.value == mini_serve_preset::kPresetGateArm;
    return out;
}

// Tier stage: returns whether the wide set is on (its K/V paging default); fast-wide / turbo-wide were bound at the
// option stage. Under CUDA TURBO with STRIX_SERVE_PRESET unset, kMiniServeTurboPipeline still binds as a pure-schedule
// tier default (round chaining, lagged commit, window append, prologue PDL; STRIX_SERVE_PRESET=off or
// STRIX_SERVE_TURBO_WIDE_PIPELINE=0 opts out).
[[nodiscard]] inline bool bind_mini_serve_preset(profile::Name requested_tier, std::string_view backend,
                                                 profile::Lookup& env, std::ostream* receipt = nullptr) {
    const auto kind = mini_serve_preset_requested(env);
    if (kind == MiniServePreset::wide) return bind_mini_wide_preset(requested_tier, backend, env, receipt);
    if (kind == MiniServePreset::none && profile::serve_preset::requested(env).empty() &&
        requested_tier == profile::Name::turbo && backend == "cuda")
        return bind_mini_wide_preset(requested_tier, backend, env, receipt);
    return false;
}

}  // namespace strix::inkling2
