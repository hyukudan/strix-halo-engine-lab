#pragma once
// Qwen 27B dense HIP profile binding for the decode and speculative CLIs.
// Both use the shared profile resolver with the route their native parser selected.
#include "strix/engine_profile.hpp"
#include "strix/gguf_reader.hpp"
#include "strix/profile/promotion_scope.hpp"
#include "strix/qwen35/decode_attn_core.hpp"
#include "strix/qwen35/prefill_windows.hpp"
#include "strix/session/kv_precision.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strix::qwen35::hip_profile {
namespace sp = ::strix::profile;

enum class App { decode, spec };

inline constexpr std::string_view kAllowEnv = "STRIX_QWEN35_HIP_PROFILE_ALLOW_PENDING";
inline constexpr std::string_view kExactWindow = "engine default (64-row EXACT windows, IU4)";
inline constexpr std::string_view kLayersEnv = "STRIX_DENSE_A4W4_LAYERS";
inline constexpr std::string_view kPending = "final gate v2 content-class verdict and matching timing required";
inline constexpr std::string_view kEvidence = "docs/models/qwen3.8-27b/README.md#a4w4-layer-table-hip-fast";

// The historical 8192-token gate covers one held-out text. The two settings form one
// composite candidate, available through explicit controls. Neither cell has a production grant,
// including with --allow-pending. An empty TURBO column inherits the resolved FAST route.
inline constexpr sp::Lever table[] = {
    {.name = "wide_rows", .env = "", .option = "--wide", .value = {"", "512", "", ""}, .builtin = kExactWindow,
     .kind = sp::Kind::bit_changing, .ready = {true, false, true, false}, .runnable = {true, false, true, false},
     .target = kPending, .off = "16", .source = kEvidence,
     .identity = {{{kExactWindow, "v1"}, {"512", "v1"}, {"16", "v1"}}}},
    {.name = "a4w4_layers", .env = kLayersEnv, .option = "", .value = {"", "48-63", "", ""}, .builtin = "none",
     .kind = sp::Kind::bit_changing, .ready = {true, false, true, false}, .runnable = {true, false, true, false},
     .target = kPending, .off = "none", .source = kEvidence,
     .identity = {{{"none", "v1"}, {"48-63", "v1"}}}},
    {.name = "prefill_rows", .env = "", .option = "--prefill-rows", .value = {"", "512", "", ""}, .builtin = kExactWindow,
     .kind = sp::Kind::bit_changing, .ready = {true, false, true, false}, .runnable = {true, false, true, false},
     .target = kPending, .off = "16", .source = kEvidence,
     .identity = {{{kExactWindow, "v1"}, {"512", "v1"}, {"16", "v1"}}}},
};

inline constexpr sp::Engine kDecode{"qwen35-hip-decode", kAllowEnv, std::span(table).first<2>(), false, "qwen35-hip-turbo-v1"};
inline constexpr sp::Engine kSpec{"qwen35-hip-spec", kAllowEnv, std::span(table).last<2>(), false, "qwen35-hip-turbo-v1"};

[[nodiscard]] inline constexpr const sp::Engine& engine(App app) {
    return app == App::decode ? kDecode : kSpec;
}

[[nodiscard]] inline constexpr std::string_view window_lever(App app) {
    return app == App::decode ? "wide_rows" : "prefill_rows";
}

// ---- Where the FAST cells run (decode and speculative apps) ---------------------------------------------------------
// The run outside the lever table, spelled by the app before load. Default: not known -> no FAST cell qualifies.
// Both apps prefill through the same shared plan (plan_prefill + HipEngine::forward_commit), so the gate rows and the
// band receipts below describe the same windows in either app; each app spells its own execution (Regime::execution),
// which the band rows bind as that run's own reference.
struct Scope {
    // The prompt windows run the whole model in this process: one rank, or each rank of the tensor-parallel decode
    // (--tp-rank: every rank prefills the whole prompt alone, then splits only the decode; same windows, same bits as
    // one rank). False for a prefill split across processes (layer pipeline): no row was gated or timed there.
    bool whole_model = false;
    bool iu4_pack = false;  // the dense projections are the IU4 g64 pack (gguf type 200) the gate and timing ran on
};

// The IU4 g64 pack the gate and timing ran on, read from the GGUF header (unreadable: false, no FAST cell).
[[nodiscard]] inline bool iu4_pack(const std::string& model) {
    try {
        if (model.empty()) return false;
        for (const auto& t : ::strix::gguf::read_file(model).tensors)
            if (t.ggml_type == ::strix::gguf::type_strix_iu4_g64) return true;
    } catch (const std::exception&) {
    }
    return false;
}

// The prefill regime of a run: device class (the product identity up to its first '|' or ':'), prompt tokens and the
// app's execution spelling (strix::profile::ladder_execution). Empty device product (inspection): unknown execution.
// `promotion_execution` is the promotion key of the same run (strix::profile::ladder_promotion_execution): the same
// execution plus the run scope (pack, route, ranks); empty while the scope is unknown.
struct RunRegime {
    std::string device_class, execution, promotion_execution;
    [[nodiscard]] sp::Regime regime(std::uint64_t prompt_tokens) const {
        sp::Regime out{sp::Phase::prefill, prompt_tokens, 1U, device_class, execution};
        out.promotion_execution = promotion_execution;
        return out;
    }
};
[[nodiscard]] inline RunRegime run_regime(const std::string& device_product, std::uint64_t prompt_tokens,
                                          std::uint64_t capacity, std::uint32_t generated, const std::string& settings,
                                          const sp::PromotionScope& scope = {}) {
    RunRegime out;
    out.device_class = device_product.substr(0, std::min(device_product.find('|'), device_product.find(':')));
    if (device_product.empty()) return out;
    const sp::JointWorkload workload{prompt_tokens, capacity, 1U,
        static_cast<std::uint32_t>(std::min<std::uint64_t>(prompt_tokens, 0xFFFFFFFFU)), 0U, 0U, 0U, generated};
    out.execution = sp::ladder_execution({"hip", device_product, workload, settings});
    if (scope.known()) out.promotion_execution = sp::ladder_promotion_execution({"hip", device_product, workload, settings, scope.scope()});
    return out;
}

// Quality per prompt band (shared regime ledger rows, sp::RegimeGate): gate v2, per content class (prose, code,
// structured; >= 1,024 rows each), reference EXACT --wide-exact 512 (bitwise = the 64-row EXACT windows), one-ulp null.
// Device class gfx1151, one rank, one lane, IU4 pack; the prompt logits do not depend on MTP (the drafter only observes
// the prefill windows), so the MTP mode is not part of the key. Outside every row the cell stays pending.
struct Qualified {
    std::string_view device;
    sp::RegimeGate gate;
};
inline constexpr std::string_view kGate2k =
    "gate v2 2,048 tokens: 12 held-out windows (4 prose, 4 code, 4 structured) x 512 rows, EXACT --wide-exact 512 ref, one-ulp null";
inline constexpr std::string_view kGate8k =
    "gate v2 8,192 tokens: 12 held-out windows (4 prose, 4 code, 4 structured) x 512 rows, EXACT --wide-exact 512 ref, one-ulp null";
inline constexpr std::string_view kGate24k =
    "gate v2 24,576 tokens: 3 held-out texts (1 prose, 1 code, 1 structured) x cuts 24,576 + 24,064 x 512 rows, EXACT --wide-exact 512 ref, one-ulp null";
// wide_rows 512 = the 512-row window alone (arm wide): PASS in every class of every band below. The composite
// (+ a4w4_layers 48-63, arm composite) FAILED at 2,048 (prose KL 0.210, code 0.067, structured 0.071) and at 8,192
// (prose KL 0.179, code 0.065): no A4W4 row, so its FAST cell stays pending. Above 32,768 tokens (no EXACT reference
// there yet) no row: the previous route.
inline constexpr std::string_view kGate32k =
    "gate v2 32,768 tokens: 3 held-out texts (1 prose, 1 code, 1 structured) x cuts 32,768 + 32,256 x 512 rows, EXACT 64-row windows ref, one-ulp null";
inline constexpr Qualified kQualified[] = {
    {"gfx1151", {"wide_rows", "512", 1, 2048, kGate2k}},
    {"gfx1151", {"wide_rows", "512", 2049, 8192, kGate8k}},
    {"gfx1151", {"wide_rows", "512", 8193, 24576, kGate24k}},
    {"gfx1151", {"wide_rows", "512", 24577, 32768, kGate32k}},
};

// Timing per band (shared band receipts, LadderRow::band_bound): bound per run to its own reference by the shared
// resolver, so a row decides only on a known execution, gfx1151 prefill, one lane and its band: wide_rows 512 over
// the 64-row EXACT windows (an A4W4 row would chain over the 512-row window once one passes the gate).
// Timing receipts (gfx1151, IU4 pack, one node, --no-mtp --gen 1, one binary and one id set per band, mirrored
// order, kfd evicted 0; prompt ms, EXACT one cold prefill per round, the window warm of --repeat 2, mean of 2 rounds):
inline constexpr double kWide2k = 10271.0 / 2993.0;    // 512-row window over the 64-row EXACT windows, 2,048 tokens
inline constexpr double kWide8k = 67597.0 / 12925.0;   // 8,192 tokens
inline constexpr double kWide24k = 534392.0 / 45431.0;  // 24,576 tokens (EXACT one cold run, its own turn)
// 32,768 tokens: EXACT-64 with the 3-pair row-share form on the 64-row windows (attn_row_share rows past the table;
// same bits as before, whole run 996.5 s segmented -> 301.9 s), one cold run per arm, the window warm of --repeat 2.
inline constexpr double kWide32k = 301852.0 / 62350.0;
inline constexpr double kNoise = 0.02;
inline constexpr std::string_view kTime2k = "qwen_night-tim-c1-2k8k 2,048: EXACT-64 10.27 s, wide-512 2.99 s";
inline constexpr std::string_view kTime8k = "qwen_night-tim-c1-2k8k 8,192: EXACT-64 67.60 s, wide-512 12.93 s";
inline constexpr std::string_view kTime24k = "qwen_night-tim-c2-24k(-exact) 24,576: EXACT-64 534.39 s, wide-512 45.43 s";
inline constexpr std::string_view kTime32k =
    "q27-c1-32k 32,768: EXACT-64 301.85 s (row-share 64), wide-512 62.35 s; 24,576: EXACT-64 197.56 s, default 42.67 s";
[[nodiscard]] inline constexpr sp::LadderRow band_row(std::string_view lever, std::string_view value, std::uint64_t lo,
                                                     std::uint64_t hi, double speedup, std::string_view receipt,
                                                     sp::BandEvidence evidence) {
    return {.lever = lever, .value = value, .tier = sp::Name::fast, .phase = sp::Phase::prefill, .device = "gfx1151",
            .min_context = lo, .max_context = hi, .min_lanes = 1, .max_lanes = 1, .speedup = speedup, .noise = kNoise,
            .receipt = receipt, .identity = "v1", .band_bound = true, .band_evidence = evidence};
}
// Lower edges (integration head 2019eacec5, bin 4f23e3450dd68600, one gfx1151 node, ABBA, warm ms, evicted 0): at 4 and
// 16 tokens the window ties the EXACT windows (74.7 / 74.6 ms, 99.1 / 99.1 ms: no gain), from 64 it wins (282 -> 156 ms,
// 256: 1,122 -> 377, 1,024: 4,763 -> 1,463), so the first band starts at its first winning point, 64. 2,049: 10,212 ->
// 3,024 ms; 4,096: 25,373 -> 6,290 ms; 8,193: 68,262 (one cold EXACT) -> 13,403 / 13,067 cold, so those edges hold.
// One band ladder for the window cell, spelled per app by its window lever (decode --wide: wide_rows, spec
// --prefill-rows: prefill_rows): the same windows of the same shared prefill plan.
[[nodiscard]] inline constexpr std::array<sp::LadderRow, 4> window_band_rows(std::string_view lever) {
    return {band_row(lever, "512", 1, 2048, kWide2k, kTime2k, {{64, 256, 1024, 2048}, {2048}, kGate2k, true, true}),
            band_row(lever, "512", 2049, 8192, kWide8k, kTime8k, {{2049, 4096, 8192}, {8192}, kGate8k, false}),
            band_row(lever, "512", 8193, 24576, kWide24k, kTime24k, {{8193, 24576}, {24064, 24576}, kGate24k, false}),
            band_row(lever, "512", 24577, 32768, kWide32k, kTime32k, {{24576, 32768}, {32256, 32768}, kGate32k, false})};
}
inline constexpr auto kBandRows = window_band_rows("wide_rows");
inline constexpr auto kSpecBandRows = window_band_rows("prefill_rows");

// Whether a run of `app` spells the promotion key: a sealed promotion row among its band rows, or STRIX_PROMOTION_KEY=1.
// Only then does the app read its promotion scope (strix::profile::promotion_scope()).
[[nodiscard]] inline bool promotion_key_wanted(App app) {
    const char* request = strix::profile::promotion_key_request();
    const auto rows = app == App::decode ? std::span<const sp::LadderRow>(kBandRows) : std::span<const sp::LadderRow>(kSpecBandRows);
    return sp::promotion_key_wanted(rows, request != nullptr ? request : "");
}

[[nodiscard]] inline const Qualified* qualification(std::string_view lever, std::string_view value,
                                                    const sp::Regime& regime) {
    for (const auto& q : kQualified)
        if (q.device == regime.device && sp::regime_covers(q.gate, lever, value, regime.context)) return &q;
    return nullptr;
}

// Bit 0: the window cell is qualified in this regime; bit 1: the A4W4 layer cell (only on top of the window cell).
// The gate ledger names the window arithmetic (wide_rows), which both apps run; the app does not enter the key.
[[nodiscard]] inline unsigned qualified_mask(const sp::Regime& regime, const Scope& scope) {
    if (!scope.whole_model || !scope.iu4_pack || regime.phase != sp::Phase::prefill || regime.lanes != 1 ||
        regime.execution.empty())
        return 0U;
    const auto fast = static_cast<unsigned>(sp::Name::fast);
    const bool window = qualification(table[0].name, table[0].value[fast], regime) != nullptr;
    const bool layers = window && qualification(table[1].name, table[1].value[fast], regime) != nullptr;
    return (window ? 1U : 0U) | (layers ? 2U : 0U);
}

// The app's engine with the FAST readiness of this regime and the band ladder of its window lever. Static storage:
// a Resolution keeps pointers to its engine and levers.
[[nodiscard]] inline const sp::Engine& scoped_engine(App app, unsigned mask) {
    if (mask == 0U) return engine(app);
    // decode levers: wide_rows, a4w4_layers; spec levers: a4w4_layers, prefill_rows (engine(app).levers order)
    static const auto rows = [] {
        std::array<std::array<std::array<sp::Lever, 2>, 4>, 2> out{};
        const auto fast = static_cast<unsigned>(sp::Name::fast);
        for (unsigned a = 0; a < 2U; ++a) {
            const auto levers = engine(a == 0U ? App::decode : App::spec).table;
            for (unsigned m = 0; m < 4U; ++m) {
                out[a][m] = {levers[0], levers[1]};
                for (auto& lever : out[a][m]) {
                    const bool on = lever.name == "a4w4_layers" ? (m & 2U) != 0U : (m & 1U) != 0U;
                    lever.ready[fast] = lever.runnable[fast] = on;
                }
            }
        }
        return out;
    }();
    static const auto make = [](unsigned a, unsigned m) {
        const auto& base = a == 0U ? kDecode : kSpec;
        const auto bands = a == 0U ? std::span<const sp::LadderRow>(kBandRows) : std::span<const sp::LadderRow>(kSpecBandRows);
        return sp::Engine{base.tag, kAllowEnv, std::span<const sp::Lever>(rows[a][m]), false, base.turbo_version, {}, {}, bands};
    };
    static const std::array<std::array<sp::Engine, 4>, 2> engines{{{make(0U, 0U), make(0U, 1U), make(0U, 2U), make(0U, 3U)},
                                                                   {make(1U, 0U), make(1U, 1U), make(1U, 2U), make(1U, 3U)}}};
    return engines[app == App::decode ? 0U : 1U][mask & 3U];
}

template <class NextRows>
bool take_window_flag(App app, std::string_view arg, const NextRows& next_rows, PrefillFlags& flags) {
    if (app == App::decode && (arg == "--wide" || arg == "--wide-exact")) {
        flags.width = next_rows();
        flags.exact = arg == "--wide-exact";
        return true;
    }
    if (app == App::spec && arg == "--prefill-rows") {
        flags.width = next_rows();
        return true;
    }
    if (app == App::spec && arg == "--prefill-exact") {
        flags.exact = true;
        return true;
    }
    return false;
}

// Feed the native parser's final width, exact modifier and diagnostic route to the resolver.
// This also handles ordered --wide/--wide-exact overrides and the spec app's valueless --prefill-exact.
// The window width a resolution runs: the explicit width, else the window cell the profile applied, else 0 (engine
// default windows).
[[nodiscard]] inline std::uint32_t resolved_width(App app, const sp::Resolution& resolution, const PrefillFlags& flags) {
    if (flags.width || flags.row_path()) return flags.width;
    const auto* window = resolution.find(window_lever(app));
    if (!window || !sp::applied(window->status)) return 0U;
    std::uint32_t width = 0;
    for (const char c : window->value) {
        if (c < '0' || c > '9') return 0U;
        width = width * 10U + static_cast<std::uint32_t>(c - '0');
    }
    return width;
}

// Hand the window the profile applied to the engine flags (an explicit width or row path is already there).
inline void apply_window(App app, const sp::Resolution& resolution, PrefillFlags& flags) {
    if (flags.width || flags.row_path()) return;
    if (const auto width = resolved_width(app, resolution, flags)) {
        flags.width = width;
        flags.exact = false;
    }
}

[[nodiscard]] inline sp::Resolution resolve_prefill(App app, sp::Inputs inputs, const PrefillFlags& flags,
                                                     std::uint32_t max_rows, const Scope& scope = {}) {
    const auto window = window_lever(app);
    const auto diagnostic_rows = flags.row_path() ? (flags.rows ? flags.rows : 1U) : 0U;
    inputs.cli.clear();  // the parsed width supersedes the shared option scanner's spelling
    if (flags.width || diagnostic_rows)
        inputs.cli.emplace_back(window, std::to_string(flags.width ? flags.width : diagnostic_rows));

    auto resolution = sp::resolve(scoped_engine(app, qualified_mask(inputs.regime, scope)), inputs);
    const char* master = sp::environment(inputs.env, "STRIX_DENSE_A4W4");
    const auto width = diagnostic_rows ? 0U : resolved_width(app, resolution, flags);
    const auto fast = static_cast<unsigned>(sp::Name::fast);
    for (auto& entry : resolution.entries) {
        if (entry.lever->name == window) {
            if (diagnostic_rows) entry.reason = "explicit decode row path";
            else if (flags.exact) {
                entry.status = sp::Status::explicit_cli;
                entry.target.clear();
                entry.reason = "explicit exact window";
            } else if (flags.width) entry.reason = "explicit window";
        } else {
            // The profile's A4W4 cell was gated and timed only on its own window cell (the 512-row wide window).
            const auto gated = std::find_if(std::begin(table), std::end(table),
                                            [&](const sp::Lever& l) { return l.name == window; })->value[fast];
            if (entry.status == sp::Status::set || entry.status == sp::Status::unqualified ||
                entry.status == sp::Status::provisional) {
                if (flags.exact || width == 0U || std::to_string(width) != gated ||
                    !::strix::envcfg::parse_flag(master, true)) {
                    entry.value = entry.lever->builtin;
                    entry.status = sp::Status::off;
                    entry.reason = "A4W4 layers run only with the gated 512-row window (STRIX_DENSE_A4W4=0: off)";
                }
                continue;
            }
            const bool listed = entry.status == sp::Status::explicit_env && !entry.value.empty();
            const bool wide = !flags.exact && width > max_rows;
            if (!wide || !::strix::envcfg::parse_flag(master, listed)) {
                if (entry.status == sp::Status::explicit_env) {
                    entry.value = entry.lever->builtin;
                    entry.status = sp::Status::off;
                }
            } else if (!listed && entry.status != sp::Status::off) {
                entry.value = "all";
                entry.requested = entry.value;
                entry.status = sp::Status::explicit_env;
                entry.target.clear();
            }
        }
    }
    return resolution;
}

struct Command {
    sp::Inputs inputs;
    std::vector<std::string> args;

    Command(App app, int argc, char** argv) {
        for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);
        sp::take_options(engine(app), args, inputs);
    }
};

[[nodiscard]] inline std::string effective_config(App app, const sp::Resolution& resolution,
                                                  const ::strix::session::kv_precision::Resolution* decode_kv = nullptr,
                                                  std::string_view loop_json = {}) {
    auto json = resolution.json();
    json.pop_back();
    json += ",\"device_probe\":\"skipped for inspection\"";
    const auto* window = resolution.find(window_lever(app));
    if (window && !window->reason.empty()) json += ",\"prefill_route\":" + sp::json_string(window->reason);
    if (decode_kv) json += ",\"decode_kv\":" + decode_kv->json();
    if (!loop_json.empty()) {
        json += ",\"loop\":";
        json += loop_json;
    }
    json += '}';
    return json;
}

// Complete resolution before loading weights or reading cached arithmetic switches.
inline bool finish(App app, const sp::Resolution& resolution, bool inspect,
                   const ::strix::session::kv_precision::Resolution* decode_kv = nullptr,
                   std::string_view loop_json = {}) {
    if (inspect) {
        const auto config = effective_config(app, resolution, decode_kv, loop_json);
        std::puts(config.c_str());
        return true;
    }
    sp::apply(resolution);
    if (resolution.contract().reports_quality())
        std::fprintf(stderr, "%s\n", resolution.contract().receipt_line().c_str());
    for (const auto& entry : resolution.entries) {
        if (entry.status == sp::Status::pending)
            std::fprintf(stderr, "profile %s: %s pending (%s); %s runs\n", resolution.word(),
                         std::string(entry.lever->name).c_str(), entry.target.c_str(), entry.value.c_str());
    }
    return false;
}
// KV read of the decode windows (strix/session/kv_precision.hpp, one resolver for the decode and speculative apps; the
// engine field is HipEngineOptions::decode_kv). Native BF16. `--kv int8` = the Int8G16 shadow (kv-shadow-i8g16-v1)
// read by the shared split-K decode (attn_core/split_decode.hpp). `--decode-attn split|exact` = the split-K walk over
// the BF16 cache (FP32, order-only change) or the exact walk. Tier defaults (data below; receipts: docs/optimizations.json
// rows "Qwen3.8 27B HIP FAST: decode windows ..." and "... TURBO: ... Int8G16 KV shadow ..."):
//   exact / quality fallback   the exact walk over BF16; --decode-attn split and --kv int8 are refused.
//   others  the split-K walk over BF16 (off switch --decode-attn exact).
//   fast    also the Int8G16 shadow with BF16 sink / recent tiles (kFastKv8; gate v2 PASS 2,032 rows, pooled KL 0.00004;
//           8K -1.1 %, 32K -5.1 % ms/token vs BF16 split); off switch --kv bf16 or --decode-attn split|exact.
//   turbo   also the 8-bit KV (kvp::TierDefault::eight_bit_if_supported: gfx1151 has no FP8, so the int8 shadow), off
//           switch --kv bf16 (or --kv native); --decode-attn exact without --kv also keeps BF16, with a note. TURBO
//           gate v2 PASS.
// The precision is never chosen by anything else (slots, context): the strix-kv receipt states it.
namespace kvp = ::strix::session::kv_precision;
// The 4-bit and mixed shadows use the same split-K walk. NVFP4 and K8V4 are explicit candidates.
inline constexpr kvp::Caps kKvCaps{"qwen35-hip", kvp::Precision::bf16,
                                   kvp::bit(kvp::Precision::int8) | kvp::bit(kvp::Precision::int4) |
                                       kvp::bit(kvp::Precision::nvfp4) | kvp::bit(kvp::Precision::nvfp4_rne) | kvp::bit(kvp::Precision::k8v4),
                                   {}, {},
                                   "the HIP 8-bit KV form is --kv int8 (kv-shadow-i8g16-v1, split-K decode)",
                                   "kv-shadow-i8g16-v1"};
inline constexpr bool kSplitWalkDefault = true;                                    // non-exact tiers
inline constexpr bool kFastKv8 = true;                                            // fast KV precision
inline constexpr kvp::TierDefault kTurboKv = kvp::TierDefault::eight_bit_if_supported;  // turbo KV precision
// TURBO default KV = int4 (kv-shadow-i4g16-v1, 256/256 BF16 sink / recent tiles): gate v2 TURBO PASS on the 8 held-out 8K
// windows (2,032 rows, pooled KL 0.0093, top-1 0.989, dNLL +0.0018; FAST fails two windows, KL 0.034 / 0.031 > 0.02) and
// faster than int8 on one binary (8K 71.67 -> 71.20, 32K 76.24 -> 74.32 ms/token). Off: --kv int8 | bf16 | native.
inline constexpr bool kTurboKv4 = true;
enum class DecodeWalk : std::uint8_t { tier, split, exact };  // --decode-attn (tier: the tier default)
struct KvFlags {
    kvp::Request kv;
    DecodeWalk walk = DecodeWalk::tier;
    std::optional<unsigned> bf16_tail{};
};
// Decode KV and walk options at `arg` (the value from next()); true when consumed.
template <class Next>
bool take_kv_flag(std::string_view arg, const Next& next, KvFlags& flags) {
    if (arg == kvp::kOption) {
        kvp::set(flags.kv, next());
        return true;
    }
    if (arg == "--kv-bf16-tail") {
        if (flags.bf16_tail)
            throw kvp::RequestError("--kv-bf16-tail was specified twice");
        const std::string value = next();
        unsigned tail = 0;
        const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), tail);
        if (error != std::errc{} || end != value.data() + value.size())
            throw kvp::RequestError("--kv-bf16-tail expects a nonnegative token count");
        flags.bf16_tail = tail;
        return true;
    }
    if (arg == "--decode-attn") {
        const std::string value = next();
        if (value != "split" && value != "exact") throw std::invalid_argument("--decode-attn split|exact");
        flags.walk = value == "split" ? DecodeWalk::split : DecodeWalk::exact;
        return true;
    }
    return false;
}
struct DecodeKvResolution {
    bool kv8 = false;    // read the Int8G16 shadow (HipEngineOptions::decode_kv = kv8)
    bool kv4 = false;    // read the Int4G16 shadow (decode_kv = kv4)
    bool fp4 = false;    // read the Fp4G16 shadow (decode_kv = fp4)
    bool k8v4 = false;   // Int8G16 K, Int4G16 V (decode_kv = k8v4)
    bool split = false;  // split-K walk (every shadow read implies it)
    [[nodiscard]] bool shadow() const noexcept { return kv8 || kv4 || fp4 || k8v4; }
    kvp::Resolution kv;  // receipt (kvp::emit_receipt)
    std::optional<unsigned> bf16_tail{};
};
inline DecodeKvResolution resolve_decode_kv(sp::Name requested, const KvFlags& flags, bool looped = false,
                                             const sp::Lookup& env = {}) {
    const auto tier = sp::arithmetic_base(requested);
    DecodeKvResolution r;
    // The adapter owns per-pass KV. Split-K and its shadows address physical layers only.
    // Bind the effective schedule, including explicit depth on FAST/TURBO and native depth on quality.
    if (looped) {
        if (flags.walk == DecodeWalk::split)
            throw kvp::RequestError("qwen35-hip: --loop requires --decode-attn exact, incompatible with --decode-attn split");
        if (flags.kv.value && *flags.kv.value != kKvCaps.native)
            throw kvp::RequestError("qwen35-hip: --loop requires native BF16 KV, incompatible with --kv " +
                                    std::string(kvp::word(*flags.kv.value)));
        if (flags.bf16_tail)
            throw kvp::RequestError("qwen35-hip: --loop requires exact BF16 attention, incompatible with --kv-bf16-tail");
        if (decode_attn_core::resolve_entry(tier, env).admission.requested)
            throw kvp::RequestError(std::string("qwen35-hip: --loop requires exact attention, incompatible with ") +
                                    decode_attn_core::kEnv + "=1");
        r.kv = kvp::resolve(tier, flags.kv, kKvCaps, kvp::TierDefault::resolved_by_levers);
        r.kv.note = "loop adapter: exact decode walk over per-pass BF16 KV";
        return r;
    }
    const bool exact_walk = flags.walk == DecodeWalk::exact;
    // An explicit exact walk keeps the native KV unless --kv asks otherwise (then it is a contradiction, refused below).
    r.kv = kvp::resolve(tier, flags.kv, kKvCaps, exact_walk ? kvp::TierDefault::fp8_if_supported : kTurboKv);
    if (kFastKv8 && tier == sp::Name::fast && flags.walk == DecodeWalk::tier && !flags.kv.value && !flags.kv.native) {
        r.kv.precision = kvp::Precision::int8;
        r.kv.source = kvp::Source::fast_tier;
        r.kv.form = std::string(kKvCaps.form(kvp::Precision::int8));
    }
    if (kTurboKv4 && tier == sp::Name::turbo && flags.walk == DecodeWalk::tier && !flags.kv.value && !flags.kv.native) {
        r.kv.precision = kvp::Precision::int4;
        r.kv.source = kvp::Source::tier;
        r.kv.form = std::string(kKvCaps.form(kvp::Precision::int4));
    }
    r.kv8 = r.kv.precision == kvp::Precision::int8;
    r.kv4 = r.kv.precision == kvp::Precision::int4;
    r.fp4 = r.kv.precision == kvp::Precision::nvfp4 || r.kv.precision == kvp::Precision::nvfp4_rne;
    r.k8v4 = r.kv.precision == kvp::Precision::k8v4;
    if (flags.walk == DecodeWalk::split && tier == sp::Name::standard)
        throw kvp::RequestError("qwen35-hip: --decode-attn split refused: exact requires the exact decode walk; strix-kv: " +
                                r.kv.json());
    if (exact_walk && r.shadow())
        throw kvp::RequestError("qwen35-hip: --decode-attn exact contradicts --kv " + std::string(kvp::word(r.kv.precision)) +
                                " (the shadow is read only by the split-K walk); strix-kv: " + r.kv.json());
    if (flags.bf16_tail && !r.shadow())
        throw kvp::RequestError("qwen35-hip: --kv-bf16-tail requires shadow KV on the split-K decode walk");
    r.bf16_tail = flags.bf16_tail;
    const bool tier_split = kSplitWalkDefault && tier != sp::Name::standard;
    r.split = r.shadow() || flags.walk == DecodeWalk::split || (flags.walk == DecodeWalk::tier && tier_split);
    if (exact_walk && tier == sp::Name::turbo && !flags.kv.value && !flags.kv.native)
        r.kv.note = "turbo int4 KV off: --decode-attn exact reads the BF16 cache";
    else if (r.split && r.kv.note.empty())
        r.kv.note = r.kv8 ? "split-K decode over the Int8G16 shadow"
                    : r.kv4 ? "split-K decode over the Int4G16 shadow"
                    : r.fp4 ? "split-K decode over the Fp4G16 (NVFP4 values) shadow"
                    : r.k8v4 ? "split-K decode over Int8G16 keys and Int4G16 values (candidate)"
                            : "split-K decode, BF16 cache";
    if (r.bf16_tail)
        r.kv.note += ", bf16_tail=" + std::to_string(*r.bf16_tail);
    return r;
}
}  // namespace strix::qwen35::hip_profile
