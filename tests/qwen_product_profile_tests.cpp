#include "../apps/qwen_effective_config.hpp"
#include "strix/session_state_cache.hpp"
#include "strix/known_window_cohort.hpp"
#include "strix/profiles/qwen_cuda.hpp"
#include "strix/residual_precision_route.hpp"
#include "strix/profiles/hy4.hpp"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <array>
#include <iostream>
#include <map>
#include <memory>
#include "strix/levers.hpp"
#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace pr = strix::qwen::profile;
namespace dc = strix::decode_cli;
namespace {
unsigned checks = 0;
void check(bool ok, const std::string& message) {
    ++checks;
    if (!ok) throw std::runtime_error(message);
}
template<class F> void refuses(F operation, std::string_view needle) {
    try { operation(); }
    catch (const std::invalid_argument& error) {
        check(std::string_view(error.what()).find(needle) != std::string_view::npos, "refusal explains the cause");
        return;
    }
    check(false, "expected refusal");
}
using Env = std::map<std::string, std::string>;
// Exact prefill switch every tier resolves at the incumbent (builtin) value until device identity and timing
// qualify it (its own coverage: qwen_profile_resolution_tests prefill_storage_and_append_switches). The two QSA
// switches are engine defaults (builtin 1, no profile cell) and carry no row.
bool held_at_incumbent(std::string_view name) {
    return name == "gdn_prefill_bf16_workspace" || name == "cohort_exact_batch";
}
constexpr std::size_t kHeldRows = 2U;
pr::Lookup lookup(const Env& env) {
    return [&env](const char* key) -> const char* {
        const auto it = env.find(key);
        return it == env.end() ? nullptr : it->second.c_str();
    };
}
constexpr pr::Lever synthetic[] = {
    {.name="ready", .env="STRIX_TEST_PROFILE_READY", .option="--ready", .value={"", "1", ""}, .builtin="0",
     .kind=pr::Kind::exact, .ready={true,true,true}, .runnable={true,true,true}, .target="1", .off="0", .source="host fixture", .identity = {{{"0", "v1"}, {"1", "v1"}}}},
    {.name="pending", .env="STRIX_TEST_PROFILE_PENDING", .option="--pending", .value={"", "1", ""}, .builtin="0",
     .kind=pr::Kind::bit_changing, .ready={true,false,true}, .runnable={false,true,false}, .target="candidate", .off="0", .source="host fixture", .identity = {{{"0", "v1"}, {"1", "v1"}}}},
    {.name="absent", .env="STRIX_TEST_PROFILE_ABSENT", .option="--absent", .value={"", "1", ""}, .builtin="0",
     .kind=pr::Kind::bit_changing, .ready={true,false,true}, .runnable={false,false,false}, .target="future", .off="0", .source="host fixture", .identity = {{{"0", "v1"}, {"1", "v1"}}}},
};
dc::Options parse(std::vector<std::string> args) {
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    return dc::parse_options(static_cast<int>(argv.size()), argv.data(), true);
}
void product() {
    const Env empty;
    pr::Inputs inputs{{}, lookup(empty), false};
    for (const auto tier : {pr::Name::standard, pr::Name::fast, pr::Name::turbo, pr::Name::quality}) {
        for (const char* value : {"0", "1"}) {
            const Env env{{"STRIX_QSA_DECODE_SPLIT_K", value}};
            // Heap copies: GCC 15 -Wmaybe-uninitialized misreads the by-value copy of the large Options aggregate.
            const auto cli_owner = std::make_unique<dc::Options>();
            auto& cli = *cli_owner;
            // =1 is a candidate: EXACT / quality refuse it, FAST / TURBO run it under pending admission only.
            const bool exact_tier = tier == pr::Name::standard || tier == pr::Name::quality;
            if (value[0] == '1') {
                refuses([&] { (void)pr::resolve(tier, {{}, lookup(env), false}); },
                        exact_tier ? "EXACT reference" : "qualification is pending");
                if (exact_tier) continue;
            }
            cli.product_profile = pr::resolve(tier, {{}, lookup(env), value[0] == '1'});
            const auto http_owner = std::make_unique<dc::Options>(cli);
            auto& http = *http_owner;
            http.http_serve = http.http_batch_explicit = true;
            std::string cli_error, http_error;
            dc::resolve_qsa_decode_split_k(cli, true, false, cli_error);
            dc::resolve_qsa_decode_split_k(http, true, false, http_error);
            const bool admits = value[0] == '1' && (tier == pr::Name::fast || tier == pr::Name::turbo);
            check(cli.qsa_decode_split_k == admits && http.qsa_decode_split_k == admits && cli_error == http_error,
                "QSA split-K tier and single-request CLI/HTTP parity");
            check(cli_error.empty() == (admits || value[0] == '0'), "QSA split-K opt-in requires FAST/TURBO");
            if (admits) {
                http.mtp.enabled = true;
                dc::resolve_qsa_decode_split_k(http, true, false, http_error);
                check(http.qsa_decode_split_k && http_error.empty(), "QSA split-K admits the speculative route");
            }
        }
        const auto off_owner = std::make_unique<dc::Options>();
        auto& off = *off_owner;
        off.product_profile = pr::resolve(tier, inputs);
        std::string error;
        dc::resolve_qsa_decode_split_k(off, true, false, error);
        check(!off.qsa_decode_split_k && error.empty(), "QSA split-K defaults to off");
    }
    check(pr::parse("default") == pr::Name::standard && pr::parse("fast") == pr::Name::fast &&
        pr::parse("quality") == pr::Name::quality, "three profile names");
    refuses([] { (void)pr::parse("turbbo"); }, "exact (default), fast, quality or turbo");
    for (const auto profile : {pr::Name::standard, pr::Name::fast, pr::Name::quality}) {
        for (const bool allow : {false, true}) {
            inputs.allow_pending = allow;
            const auto r = pr::resolve(profile, inputs);
            Env exported;
            pr::apply(r, [&](const char* key, const char* value) { exported[key] = value; return true; });
            const bool provisional = profile == pr::Name::fast;
            // Fast applies the runnable GDN chunk row as provisional, with or without permission.
            const bool gdn = provisional;
            // The prompt packet's FAST cell runs where its sealed promotion row decides (qwen-hip-prompt-packet-fast).
            // These inputs carry no regime, so it stays pending with one ladder notice ("unmeasured regime"); with
            // permission it runs as unqualified.
            const bool packet_runs = provisional && allow;
            check(exported.size() == (provisional ? (gdn ? (packet_runs ? 8U : 6U) : 4U) : 2U),
                "provisional runnable rows and provenance export without permission (EXACT and quality export the HC output WMMA off value)");
            check(provisional || exported.at("STRIX_PREFILL_HC_OUTPUT_WMMA") == "0", "EXACT switches the HC output WMMA off");
            if (gdn) check(exported.at("STRIX_QPF2K_GDN_FP16_CHUNK") == "1" &&
                exported.at("STRIX_QWEN_PROFILE_OWNED_gdn_fp16_chunk") == "fast:provisional:1", "fast applies the GDN chunk row without permission");
            if (provisional) {
                check(exported.at("STRIX_QPF2K_MOE_ROUTE_BF16") == "1", "fast exports BF16 storage without permission");
                check(exported.at("STRIX_QWEN_PROFILE_OWNED_moe_route_bf16") == "fast:provisional:1",
                    "fast exports distinct provisional provenance without permission");
            }
            // The served cohort union is the builtin in every tier: no profile exports it or stamps provenance for it.
            check(!exported.contains("STRIX_COHORT_EXACT_BATCH") &&
                      !exported.contains("STRIX_QWEN_PROFILE_OWNED_cohort_exact_batch"),
                  "every profile leaves the builtin cohort union in place (CLI and HTTP share the builtin)");
            check(r.qualification() == (provisional ? std::string("qualification in progress: qsa_budget,moe_route_bf16,gdn_fp16_chunk") +
                (packet_runs ? "; unqualified: prompt_packet" : "") : std::string("qualified")), "qualification names applied provisional rows");
            // FAST also lists the prompt packet (outside its sealed band here).
            check(r.entries.size() == (profile == pr::Name::fast ? 7U : 2U) + kHeldRows,
                "fast carries the product rows; EXACT and quality only the FP16 prefill off rows (plus the incumbent-held rows)");
            const auto json = strix::serve::parse_json_unique(r.json());
            check(json.find("profile")->as_string() == pr::name(profile), "JSON profile name");
            check(json.find("unqualified")->size() == (packet_runs ? 1U : 0U), "provisional is distinct from unqualified rows");
            check(json.find("provisional")->size() == (provisional ? 3U : 0U) &&
                (!provisional || json.find("provisional")->as_array()[0].as_string() == "qsa_budget"), "JSON provisional list");
            check(json.find("pending")->size() == r.entries.size() - (provisional ? 4U : 2U) - (gdn ? 1U : 0U) - (packet_runs ? 1U : 0U) - kHeldRows, "JSON pending rows");
            for (const auto& entry : r.entries) {
                if (held_at_incumbent(entry.lever->name)) {
                    check(entry.status == pr::Status::builtin && entry.value == entry.lever->builtin, "held rows keep the incumbent");
                } else if (provisional && entry.lever->name == "moe_route_bf16") {
                    check(entry.status == pr::Status::provisional && entry.value == "1", "provisional row applies");
                    const auto* row = json.find("levers")->find("moe_route_bf16");
                    check(row->find("status")->as_string() == "provisional", "JSON provisional row status");
                    check(row->find("source")->as_string() ==
                        "selected for fast ahead of its qualification receipt; qualification in progress; changes logits",
                        "JSON retains honest source text");
                } else if (provisional && entry.lever->name == "qsa_budget") {
                    check(entry.status == pr::Status::provisional && entry.value == "1536", "provisional QSA budget applies");
                } else if (entry.lever->name == "cohort_exact_batch") {
                    check(entry.status == pr::Status::builtin && entry.value == "1", "the cohort union resolves at its builtin");
                } else if (gdn && entry.lever->name == "gdn_fp16_chunk") {
                    check(entry.status == pr::Status::provisional && entry.value == "1", "provisional GDN chunk row applies");
                } else if (entry.lever->name == "prefill_f16wmma" || entry.lever->name == "hc_output_wmma") {
                    check(provisional ? entry.value == "1" && entry.status == pr::Status::builtin
                                      : entry.value == "0" && entry.status == pr::Status::set,
                          "FP16 WMMA prefill rows: FAST keeps the incumbent route, EXACT and quality run the reference");
                } else if (packet_runs && entry.lever->name == "prompt_packet") {
                    check(entry.status == pr::Status::unqualified && entry.value == "1", "pending prompt packet runs as unqualified with permission");
                } else {
                    check(entry.status == pr::Status::pending && entry.value == entry.lever->builtin, "pending keeps builtin");
                    check(!entry.target.empty(), "pending records declared target");
                }
            }
            check(r.notices().size() == (profile == pr::Name::quality ? 1U : provisional ? r.entries.size() - (packet_runs ? 3U : 1U) - kHeldRows : 0U),
                "one notice per provisional or pending row");
            unsigned provisional_notices = 0;
            for (const auto& notice : r.notices()) if (notice.find("moe_route_bf16") != std::string::npos) {
                ++provisional_notices;
                check(notice == "profile fast: moe_route_bf16 is bit-changing; qualification in progress" &&
                    notice.find('\n') == std::string::npos, "single-line provisional notice discloses bit change and qualification");
            }
            check(provisional_notices == (provisional ? 1U : 0U), "exactly one provisional notice");
        }
    }
    const auto fallback_json = pr::resolve(pr::Name::quality, inputs).json();
    check(fallback_json.find("\"profile_requested\":\"quality\"") != std::string::npos &&
          fallback_json.find("\"arithmetic_base\":\"exact\"") != std::string::npos &&
          fallback_json.find("\"effective\":false") != std::string::npos, "Qwen quality names the exact fallback");
    check(pr::resolve(pr::Name::quality, inputs).notices()[0] == "quality: no quality rows for this model, using default", "quality notice");
    check(pr::resolve(pr::Name::quality, inputs).json().find("\"note\":\"quality: no quality rows for this model, using default\"") != std::string::npos &&
        pr::resolve(pr::Name::standard, inputs).json().find("\"note\"") == std::string::npos, "quality receipt names the default it runs");
    for (const auto& lever : pr::levers()) {
        check(!lever.name.empty() && (!lever.option.empty() || !lever.env.empty() || lever.name == "prefill_f16wmma") && !lever.source.empty(), "editable table has provenance and a CLI or environment control");
        if (lever.name == "cohort_exact_batch")
            check(lever.builtin == "1" && lever.off == "0" && strix::kKnownWindowExactBatchDefault,
                  "served cohort exact batch is on by default in every tier (EXACT ids == C1 serial), =0 restores per lane");
        if (held_at_incumbent(lever.name)) {
            bool incumbent = !lever.env.empty();
            for (std::size_t c = 0; c < lever.value.size(); ++c)
                incumbent = incumbent && lever.value[c] == lever.builtin && lever.ready[c] && lever.runnable[c] && !lever.provisional[c];
            check(incumbent && lever.kind == pr::Kind::exact, "held exact rows name the incumbent in every tier");
            continue;
        }
        const bool exact_off = lever.name == "prefill_f16wmma" || lever.name == "hc_output_wmma";
        check(exact_off ? lever.value[0] == lever.off && lever.value[2] == lever.off : lever.value[0].empty() && lever.value[2].empty(),
            "default and quality leave every lever alone except the FP16 WMMA prefill rows, which they switch off");
        // FAST ready only where a sealed promotion row decides the regime (qwen-hip-prompt-packet-fast).
        const bool sealed = lever.name == "prompt_packet";
        check((exact_off ? lever.ready[1] && lever.value[1] == lever.builtin : lever.ready[1] == sealed) && lever.runnable[1] == (lever.name == "qsa_budget" || lever.name == "moe_route_bf16" || lever.name == "gdn_fp16_chunk" ||
                lever.name == "moe_route_prune" || lever.name == "decode_q6p" || lever.name == "moe_decode_dot2" ||
                lever.name == "decode_f32_residual" || lever.name == "qsa_decode_split_k" ||
                lever.name == "q8_bf16" || lever.name == "moe_bf16_code" || lever.name == "hc_inject_norm" ||
                lever.name == "hc_down_i8" || lever.name == "q8_decode_layout" || lever.name == "decode_iu4" ||
                lever.name == "index_score_wmma" || lever.name == "qsa_attend_tr8" || lever.name == "qsa_kv_f16v" || lever.name == "qsa_union_cap" ||
                lever.name == "integer_lm_head" || lever.name == "moe_h32_image" || lever.name == "moe_expert_gemm" ||
                lever.name == "moe_wmma_bf16" || lever.name == "prompt_packet" || exact_off),
            "FAST table lists runnable prefill and decode candidates: " + std::string(lever.name));
        check(!lever.provisional[0] && !lever.provisional[2] &&
            lever.provisional[1] == (lever.name == "qsa_budget" || lever.name == "moe_route_bf16" || lever.name == "gdn_fp16_chunk"),
            "fast QSA budget, MoE route storage and the GDN chunk route are provisional");
        if (lever.env.empty() || lever.value[1].empty()) continue;  // an optional lever in no profile has no fast value to export
        Env env{{std::string(lever.env), std::string(lever.value[1])}};
        inputs = {{}, lookup(env), true};
        const bool changes_bits = lever.kind == pr::Kind::bit_changing && lever.value[1] != lever.builtin &&
            !strix::profile::bit_class_member(lever.exact_reference, lever.value[1]);
        if (lever.runnable[1] && changes_bits)
            refuses([&] { (void)pr::resolve(pr::Name::standard, inputs); }, "EXACT reference");
        else if (lever.runnable[1])
            check(pr::resolve(pr::Name::standard, inputs).find(lever.name)->status == pr::Status::explicit_env, "existing env stays explicit");
        else refuses([&] { (void)pr::resolve(pr::Name::standard, inputs); }, "not in this build");
        env[std::string(lever.env)] = std::string(lever.off);
        const auto off = pr::resolve(pr::Name::fast, inputs);
        check(off.find(lever.name)->status == pr::Status::off, "explicit env off wins");
        if (lever.name == "moe_route_bf16") {
            // The provisional GDN chunk row stays applied.
            check(off.qualification() == "qualification in progress: qsa_budget,gdn_fp16_chunk; unqualified: prompt_packet", "explicit off removes MoE provisional qualification");
            unsigned writes = 0;
            pr::apply(off, [&](const char* key, const char*) {
                writes += std::string_view(key).find("MOE_ROUTE_BF16") != std::string_view::npos ||
                    std::string_view(key).ends_with("moe_route_bf16");
                return true;
            });
            check(writes == 0, "explicit env off is never overwritten");
        }
    }
}
void resolver() {
    Env env;
    pr::Inputs inputs{{}, lookup(env), false};
    env["STRIX_PREFILL_INDEX_SCORE_WMMA"] = "1";
    // EXACT refuses the bit-changing candidate; FAST runs it only under pending admission and stamps it unqualified.
    refuses([&] { (void)pr::resolve(pr::Name::standard, inputs); }, "EXACT reference");
    refuses([&] { (void)pr::resolve(pr::Name::fast, inputs); }, "qualification is pending");
    const auto explicit_index = pr::resolve(pr::Name::fast, pr::Inputs{{}, lookup(env), true});
    check(explicit_index.find("index_score_wmma")->status == pr::Status::explicit_env &&
          explicit_index.qualification().find("unqualified: index_score_wmma") != std::string::npos &&
          explicit_index.json().find("\"unqualified\":[\"index_score_wmma\",\"prompt_packet\"]") != std::string::npos,
          "explicit unqualified index arithmetic is stamped in its receipt");
    env.clear();
    // TURBO q4_g64 head: pending (tier below) until a ladder row admits it; the explicit switch runs it in TURBO.
    const auto head_default = pr::resolve(pr::Name::turbo, inputs).find("head_q4");
    check(head_default && head_default->value == "0" && head_default->status == pr::Status::pending,
          "TURBO head_q4 waits for its ladder row");
    env["STRIX_QWEN_HEAD_Q4"] = "1";
    const auto head_explicit = pr::resolve(pr::Name::turbo, inputs).find("head_q4");
    check(head_explicit && head_explicit->value == "1" && head_explicit->status == pr::Status::explicit_env,
          "explicit TURBO head_q4 runs");
    env.clear();
    auto r = pr::resolve(pr::Name::fast, inputs, synthetic);
    check(r.find("ready")->status == pr::Status::set, "ready row applies");
    check(r.find("pending")->status == pr::Status::pending && r.find("absent")->status == pr::Status::pending, "pending never refuses");
    // Ladder rule (shared benchmark contract): --allow-pending runs a runnable pending cell stamped unqualified where no
    // timing row decides the regime, and never where a matching row measured it slower or within noise.
    inputs.allow_pending = true;
    inputs.regime = {::strix::profile::Phase::prefill, 8, 1, "fixture", "fixture-exec"};
    r = pr::resolve(pr::Name::fast, inputs, synthetic);
    check(r.find("pending")->status == pr::Status::unqualified && r.find("absent")->status == pr::Status::pending,
          "allow-pending without a timing row runs the runnable cell as an unqualified benchmark");
    ::strix::profile::LadderRow timing{"pending", "1", ::strix::profile::Name::fast, ::strix::profile::Phase::prefill,
                                       "fixture", 8, 8, 1, 1, 0.90, 0.01, "host fixture"};
    const std::string pending_reference = r.find("pending")->ladder_reference;  // the execution the row is measured over
    timing.over = pending_reference;
    const std::span<const ::strix::profile::LadderRow> timed(&timing, 1);
    check(pr::resolve(pr::Name::fast, inputs, synthetic, timed).find("pending")->status == pr::Status::pending,
          "allow-pending never runs a cell measured slower");
    timing.speedup = 1.005;
    check(pr::resolve(pr::Name::fast, inputs, synthetic, timed).find("pending")->status == pr::Status::pending,
          "allow-pending never runs a cell measured within noise");
    timing.speedup = 1.1;
    r = pr::resolve(pr::Name::fast, inputs, synthetic, timed);
    check(r.find("pending")->status == pr::Status::unqualified && r.find("absent")->status == pr::Status::pending, "only runnable pending applies");
    check(r.qualification() == "unqualified: pending", "unqualified stamp names executed rows");
    auto json = strix::serve::parse_json_unique(r.json());
    check(json.find("unqualified")->as_array()[0].as_string() == "pending", "JSON unqualified list");
    check(json.find("pending")->as_array()[0].find("target")->as_string() == "future", "JSON declared target");
    pr::apply(r, [&](const char* key, const char* value) { env[key] = value; return true; });
    const auto restarted = pr::resolve(pr::Name::fast, inputs, synthetic, timed);
    check(restarted.json() == r.json(), "ready and unqualified export provenance survives re-resolution");
    env["STRIX_TEST_PROFILE_PENDING"] = "0";
    check(pr::resolve(pr::Name::fast, inputs, synthetic, timed).find("pending")->status == pr::Status::off, "changed inherited env is explicit off");
    env["STRIX_TEST_PROFILE_READY"] = "2";
    check(pr::resolve(pr::Name::fast, inputs, synthetic, timed).find("ready")->status == pr::Status::explicit_env, "explicit env beats profile");
    inputs.cli = {{"ready","0"}};
    r = pr::resolve(pr::Name::fast, inputs, synthetic, timed);
    check(r.find("ready")->status == pr::Status::off && r.find("ready")->value == "0", "CLI off beats env");
    pr::apply(r, [&](const char* key, const char* value) { env[key] = value; return true; });
    check(env.at("STRIX_TEST_PROFILE_READY") == "0", "CLI off exports over env");
    inputs.cli = {{"ready","3"}};
    r = pr::resolve(pr::Name::standard, inputs, synthetic);
    check(r.find("ready")->status == pr::Status::explicit_cli, "CLI recorded outside profile");
    pr::apply(r, [&](const char* key, const char* value) { env[key] = value; return true; });
    check(pr::resolve(pr::Name::standard, inputs, synthetic).json() == r.json(), "explicit CLI provenance survives re-resolution");
    inputs.cli.clear(); inputs.allow_pending = false; env.clear();
    env["STRIX_QWEN_PROFILE_ALLOW_PENDING"] = "1";
    check(pr::resolve(pr::Name::fast, inputs, synthetic, timed).qualification() == "unqualified: pending", "allow-pending env alias");
    env["STRIX_TEST_PROFILE_ABSENT"] = "1";
    refuses([&] { (void)pr::resolve(pr::Name::fast, inputs, synthetic, timed); }, "not in this build");
    env.clear(); inputs.cli = {{"absent","1"}};
    refuses([&] { (void)pr::resolve(pr::Name::fast, inputs, synthetic, timed); }, "not in this build");
}
void provisional_resolution() {
    constexpr pr::Lever provisional{
        .name="provisional", .env="STRIX_TEST_PROFILE_PROVISIONAL", .option="--provisional",
        .value={"", "1", ""}, .builtin="0", .kind=pr::Kind::bit_changing,
        .ready={true,false,true}, .runnable={false,true,false}, .target="candidate", .off="0",
        .source="host fixture", .provisional={false,true,false}, .identity = {{{"0", "v1"}, {"1", "v1"}}}};
    std::vector<pr::Lever> rows(std::begin(synthetic), std::end(synthetic));
    rows.push_back(provisional);
    Env env;
    pr::Inputs inputs{{}, lookup(env), true};
    // Ladder rule: both lossy cells run in the measured regime of their timing rows.
    inputs.regime = {::strix::profile::Phase::prefill, 8, 1, "fixture", "fixture-exec"};
    std::array<::strix::profile::LadderRow, 3> measured{{
        {"pending", "1", ::strix::profile::Name::fast, ::strix::profile::Phase::prefill, "fixture", 8, 8, 1, 1, 1.1, 0.01, "host fixture"},
        {"provisional", "1", ::strix::profile::Name::fast, ::strix::profile::Phase::prefill, "fixture", 8, 8, 1, 1, 1.1, 0.01,
         "host fixture (pending cell runs)"},
        {"provisional", "1", ::strix::profile::Name::fast, ::strix::profile::Phase::prefill, "fixture", 8, 8, 1, 1, 1.1, 0.01,
         "host fixture (pending cell at builtin)"}}};
    // Each row names the execution it was measured over (LadderArms::over); cells of one tier compose in table order.
    // With --allow-pending the pending cell runs before provisional, so provisional is timed over both executions.
    std::array<std::string, 3> references{};
    const auto bind = [&](bool allow, std::size_t first, std::size_t last) {
        inputs.allow_pending = allow;
        for (std::size_t pass = 0; pass < measured.size(); ++pass) {
            const auto unmeasured = pr::resolve(pr::Name::fast, inputs, rows, measured);
            for (std::size_t i = first; i < last; ++i) {
                const auto* entry = unmeasured.find(measured[i].lever);
                references[i] = entry ? entry->ladder_reference : std::string();
                measured[i].over = references[i];
            }
        }
    };
    bind(false, 2, 3);
    bind(true, 0, 2);
    const auto mixed = pr::resolve(pr::Name::fast, inputs, rows, measured);
    check(mixed.qualification() == "qualification in progress: provisional; unqualified: pending",
        "mixed qualification deterministically reports provisional then unqualified rows");
    pr::apply(mixed, [&](const char* key, const char* value) { env[key] = value; return true; });
    check(pr::resolve(pr::Name::fast, inputs, rows, measured).json() == mixed.json(), "mixed provenance survives resolution");
    env.clear(); inputs.allow_pending = false;
    const auto automatic = pr::resolve(pr::Name::fast, inputs, rows, measured);
    const std::string statuses = std::string(pr::status_name(automatic.find("provisional")->status)) + "/" +
                                 std::string(pr::status_name(automatic.find("pending")->status)) + " " +
                                 automatic.find("provisional")->ladder;
    check(automatic.find("provisional")->status == pr::Status::provisional &&
        automatic.find("pending")->status == pr::Status::pending, ("provisional does not enable pending rows: " + statuses).c_str());
    rows.back().runnable[1] = false;
    check(pr::resolve(pr::Name::fast, inputs, rows, measured).find("provisional")->status == pr::Status::pending,
        "provisional still requires runnable code");
}
void q6p_promotion() {
    namespace p = strix::profile;
    const Env empty;
    pr::Inputs in;
    in.env = lookup(empty);
    in.preset = true;
    in.regime = {p::Phase::prefill, 2048U, 1U, "gfx1151", "fixture-prefill"};
    in.regimes = pr::fast_regimes;
    in.max_prompt_tokens = 2048U;
    const std::string pack(64, 'a');
    const auto execution = [&](std::uint64_t prompt, std::string_view scope_pack) {
        return p::ladder_promotion_execution(
            {"hip", "gfx1151|fixture|cu40|mem128|clk1000|hip1|drv1",
             {prompt, 8192U, 1U, 1U, 0U, 1U, 0U, 256U}, "kv=bf16|mtp=0",
             {scope_pack, "cli", 1U}});
    };
    const auto low = execution(2048U, pack);
    in.decode_regime = p::Regime{p::Phase::decode, 2048U, 1U, "gfx1151"};
    in.decode_regime->promotion_execution = low;
    const auto baseline = pr::resolve(p::Name::turbo, in);
    const auto* off = baseline.find("decode_q6p");
    check(off && off->value == "0" && off->ladder_lowered, "a known execution alone does not promote Q6P32");
    check(off->promotion_reference.starts_with("ladder-arm/v4;exec/v1 backend=hip") &&
          off->promotion_reference.ends_with(";candidate=decode_q6p=1{q6p32-wsq-v1};tier=turbo") &&
          baseline.json().find(off->promotion_reference) != std::string::npos, "Qwen emits the native promotion key");
    const std::array sealed{p::LadderRow{.lever = "decode_q6p", .value = "1", .tier = p::Name::turbo,
        .phase = p::Phase::decode, .device = "gfx1151", .min_context = 2048U, .max_context = 4095U,
        .min_lanes = 1U, .max_lanes = 1U, .speedup = 1.10, .noise = 0.02, .receipt = "fixture",
        .over = off->promotion_reference, .identity = "q6p32-wsq-v1", .band_bound = true,
        .band_evidence = {{2048U, 4095U}, {2048U, 4095U}, "fixture"}, .promotion = "fixture"}};
    in.ladder = sealed;
    const auto on = pr::resolve(p::Name::turbo, in);
    check(on.find("decode_q6p")->value == "1" && on.find("decode_q6p")->status == p::Status::set,
          "TURBO preset applies the matching sealed Q6P32 row without an override");
    check(on.find("prefill_f16wmma")->value == baseline.find("prefill_f16wmma")->value,
          "decode promotion preserves the prefill regime");
    const auto high = execution(4095U, pack);
    in.decode_regime->context = 4095U;
    in.decode_regime->promotion_execution = high;
    check(pr::resolve(p::Name::turbo, in).find("decode_q6p")->value == "1", "the upper band edge qualifies");
    const auto next = execution(4096U, pack);
    in.decode_regime->context = 4096U;
    in.decode_regime->promotion_execution = next;
    check(pr::resolve(p::Name::turbo, in).find("decode_q6p")->value == "0", "outside the band leaves Q6P32 off");
    const auto other = execution(2048U, std::string(64, 'b'));
    in.decode_regime->context = 2048U;
    in.decode_regime->promotion_execution = other;
    check(pr::resolve(p::Name::turbo, in).find("decode_q6p")->value == "0", "another pack leaves Q6P32 off");
    in.decode_regime->promotion_execution = low;
    for (const auto tier : {p::Name::standard, p::Name::fast, p::Name::quality})
        check(!pr::resolve(tier, in).find("decode_q6p"), "other tiers do not inherit TURBO Q6P32");

    // A mixed Q4 promotion extends the already admitted Q6P32 arm and binds the candidate sidecar.
    const std::string mixed = low + "|decode-q4=" + std::string(64U, 'b');
    in.decode_q4_regime = *in.decode_regime;
    in.decode_q4_regime->promotion_execution = mixed;
    const auto mixed_baseline = pr::resolve(p::Name::turbo, in);
    const auto* q4_off = mixed_baseline.find("decode_q4");
    check(q4_off && q4_off->value == "0" && q4_off->promotion_reference.find("decode_q6p=1{q6p32-wsq-v1}") != std::string::npos,
          "a dormant Q4 row prices the incumbent Q6P32 arm");
    const std::array both{sealed.front(), p::LadderRow{.lever = "decode_q4", .value = "1", .tier = p::Name::turbo,
        .phase = p::Phase::decode, .device = "gfx1151", .min_context = 2048U, .max_context = 4095U,
        .min_lanes = 1U, .max_lanes = 1U, .speedup = 1.10, .noise = 0.02, .receipt = "fixture",
        .over = q4_off->promotion_reference, .identity = "decode-q4-g64-mixed-v1", .band_bound = true,
        .band_evidence = {{2048U, 4095U}, {2048U, 4095U}, "fixture"}, .promotion = "q4-fixture"}};
    in.ladder = both;
    check(pr::resolve(p::Name::turbo, in).find("decode_q4")->value == "1", "sealed Q4 arm selects without a flag");
    const Env opt_out{{"STRIX_QWEN_DECODE_Q4", "0"}};
    in.env = lookup(opt_out);
    check(pr::resolve(p::Name::turbo, in).find("decode_q4")->value == "0", "explicit Q4 opt-out wins");
    const Env q6_out{{"STRIX_QWEN_DECODE_Q6P", "0"}};
    in.env = lookup(q6_out);
    check(pr::resolve(p::Name::turbo, in).find("decode_q4")->value == "0", "Q6 opt-out changes the promotion denominator");
    in.env = lookup(empty);
    const std::string wrong = low + "|decode-q4=" + std::string(64U, 'c');
    in.decode_q4_regime->promotion_execution = wrong;
    check(pr::resolve(p::Name::turbo, in).find("decode_q4")->value == "0", "changing the Q4 pack invalidates the seal");
    in.decode_q4_regime.reset();
    check(pr::resolve(p::Name::turbo, in).find("decode_q4")->value == "0", "absent Q4 pack leaves Q4 off");

    // Once a node seal is present, exercise its actual reference at both band ends.
    in.ladder = {};
    for (const auto& row : pr::ladder_rows) {
        if (row.lever != "decode_q6p" || row.promotion.empty()) continue;
        const auto recorded = p::ladder_reference_execution(row.over);
        const auto start = recorded.find(" prompt=") + 8U;
        const auto end = recorded.find(" context=", start);
        check(end != recorded.npos && end > start, "sealed Q6P32 reference has a prompt coordinate");
        for (const auto prompt : {row.min_context, row.max_context}) {
            auto key = std::string(recorded);
            key.replace(start, end - start, std::to_string(prompt));
            in.regime.context = in.max_prompt_tokens = prompt;
            in.decode_regime->context = prompt;
            in.decode_regime->promotion_execution = key;
            const auto admitted = pr::resolve(p::Name::turbo, in);
            const auto* cell = admitted.find("decode_q6p");
            check(cell && cell->value == "1" && cell->status == p::Status::set &&
                  cell->ladder.find(row.promotion) != std::string::npos,
                  "shipped Q6P32 seal decides its native key at both band edges");
        }
    }
}

void cli_and_receipts() {
    const auto plain = parse({"decoder","model.gguf","1"});
    // No --profile is the TURBO preset: the cells `strix run` resolves (--profile turbo with the preset marker).
    const auto explicit_default = [] {
        std::string previous;
        if (const char* prior = strix::profile::environment({}, strix::profile::kPresetEnv)) previous = prior;
        (void)strix::profile::export_environment(strix::profile::kPresetEnv, "1");
        auto preset = parse({"decoder","model.gguf","1","--profile","turbo"});
        (void)strix::profile::export_environment(strix::profile::kPresetEnv, previous.c_str());
        return preset;
    }();
    const auto effective_bytes = [](const dc::Options& o) {
        return dc::effective_config_json(dc::resolve_effective_config({o,{}},
            strix::ModelContract::qwen38_flash_next(), {}, {}, "", {}, {}));
    };
    check(effective_bytes(plain) == effective_bytes(explicit_default), "omitted profile and the TURBO preset effective bytes are identical");
    for (const auto value : {"default","fast","quality"}) {
        const auto o = parse({"decoder","model.gguf","1","--profile",value,"--allow-pending"});
        check(o.product_profile.profile == pr::parse(value), "CLI profile parsed");
        check(!o.route_owned && !o.any_low_level_flag && o.optimization_profile == plain.optimization_profile,
            "profile selector does not claim explicit route");
        check(o.numerical_profile == plain.numerical_profile && o.prefill_numerical_profile == plain.prefill_numerical_profile &&
            o.prefill_moe_route_bf16_requested == plain.prefill_moe_route_bf16_requested,
            "product profiles preserve existing arithmetic and exact bundle");
        check(dc::effective_prefill_argv(o) == dc::effective_prefill_argv(plain), "prefix effective arguments exclude product metadata");
        const auto effective = dc::resolve_effective_config({o,{}}, strix::ModelContract::qwen38_flash_next(), {}, {}, "", {}, {});
        const auto json = strix::serve::parse_json_unique(dc::effective_config_json(effective));
        check(json.find("profile")->dump() == effective.options.product_profile.json(), "effective config profile receipt");
        // fast with --allow-pending runs the GDN chunk row: the same as plain with its switch set.
        const bool fast = std::string_view(value) == "fast";
        dc::Environment gdn_env;
        if (fast) {
            gdn_env["STRIX_QPF2K_GDN_FP16_CHUNK"] = "1";
            gdn_env["STRIX_QPF2K_QSA_BUDGET"] = "1536";
            // ... and the pending prompt packet as an unqualified row (admitted by the same --allow-pending below).
            gdn_env["STRIX_PREFILL_PROMPT_PACKET"] = "1";
        }
        // The plain run is the TURBO preset: each named tier takes its own rows.
        auto plain_tier = plain;
        plain_tier.product_profile = o.product_profile;
        plain_tier.product_profile_inputs.allow_pending = o.product_profile_inputs.allow_pending;
        auto expected = strix::serve::parse_json_unique(dc::effective_config_json(dc::resolve_effective_config({plain_tier,gdn_env}, strix::ModelContract::qwen38_flash_next(), {}, {}, "", {}, {})));
        expected.set("profile", *json.find("profile"));
        expected.set("kv", *json.find("kv"));  // the KV receipt names the tier (and turbo's note)
        if (fast) {
            const auto* row = effective.options.product_profile.find("moe_route_bf16");
            check(row->status == pr::Status::pending && row->value == "0" &&
                row->reason == effective.options.prefill_moe_route_bf16_reason,
                "unavailable backend keeps profile storage pending");
            expected.set("prefill_moe_route_bf16_reason", *json.find("prefill_moe_route_bf16_reason"));
        }
        check(expected.dump() == json.dump(), "effective config differs only by profile receipt");
    }
    check(parse({"decoder","model.gguf","1","--profile=fast"}).product_profile.profile == pr::Name::fast, "equals syntax");
    refuses([] { (void)parse({"decoder","model.gguf","1","--profile"}); }, "requires a value");
    refuses([] { (void)parse({"decoder","model.gguf","1","--profile","turbbo"}); }, "exact (default), fast, quality or turbo");
    refuses([] { (void)parse({"decoder","model.gguf","1","--profile","fast","--profile=default"}); }, "duplicate");
    check(parse({"decoder","model.gguf","1","--qsa-budget","1536"}).product_profile.find("qsa_budget")->value == "1536",
        "implemented QSA budget CLI accepted");
    check(parse({"decoder","model.gguf","1","--profile","fast","--gdn-fp16-chunk","1"}).product_profile.find("gdn_fp16_chunk")->status ==
        pr::Status::explicit_cli, "GDN chunk CLI recorded");
    check(parse({"decoder","model.gguf","1","--profile","fast","--gdn-fp16-chunk","0"}).product_profile.find("gdn_fp16_chunk")->status ==
        pr::Status::off, "GDN chunk CLI off recorded");
    check(parse({"decoder","model.gguf","1","--profile","fast","--prefill-moe-route-bf16","off"}).product_profile.find("moe_route_bf16")->status == pr::Status::off,
        "explicit CLI off recorded");
    check(pr::policy_option("--profile") && pr::policy_option("--allow-pending") && !pr::policy_option("--prefill-disable"), "only policy options excluded from identity");
}
void native_switch_and_yarn() {
    for (const auto* value : {"on", "off", "1", "0"}) for (const bool allow : {false, true}) {
        const bool on = std::string_view(value) == "on" || std::string_view(value) == "1";
        // Prompt of 8,193 tokens, above the 8,192-token regime of strix::qwen::profile::fast_regimes: the fast cells stay
        // provisional.
        std::vector<std::string> args{"decoder","model.gguf"};
        args.insert(args.end(), 8193U, "1");
        for (const auto* arg : {"--profile","fast","--prefill-moe-route-bf16",value,"--context","32768"}) args.emplace_back(arg);
        if (allow) args.push_back("--allow-pending");
        auto o = parse(std::move(args));
        const auto* row = o.product_profile.find("moe_route_bf16");
        check(o.prefill_moe_route_bf16_requested == on, "native option retains parsing");
        check(row->status == (on ? pr::Status::explicit_cli : pr::Status::off) && row->value == (on ? "1" : "0"), "native CLI wins over profile");
        unsigned writes = 0;
        pr::apply(o.product_profile, [&](const char*, const char*) { ++writes; return true; });
        // Fast also exports the provisional GDN chunk row (switch + provenance).
        // With --allow-pending the pending prompt packet also exports (switch + provenance) as an unqualified row.
        check(writes == (allow ? 6U : 4U), "native CLI retains optional field while other profile rows export");
        const std::string unqualified = std::string(on ? "moe_route_bf16" : "") + (on && allow ? "," : "") +
            (allow ? "prompt_packet" : "");
        const std::string expected = std::string("qualification in progress: qsa_budget,gdn_fp16_chunk") +
            (unqualified.empty() ? "" : "; unqualified: " + unqualified);
        check(o.product_profile.qualification() == expected,
            "the native override retains its source and stamps explicitly enabled unqualified arithmetic");
        check(o.product_profile.json().find(std::string("\"unqualified\":[") + (on ? "\"moe_route_bf16\"" : "") +
                (on && allow ? "," : "") + (allow ? "\"prompt_packet\"" : "") + "]") != std::string::npos,
            "receipt lists the explicitly enabled unqualified row");
        // The 8K ledger qualifies the automatic bundle. The explicit row still uses the table's explicit-value rule.
        std::vector<std::string> in_regime{"decoder","model.gguf","1","--profile","fast","--prefill-moe-route-bf16",value};
        if (allow) in_regime.push_back("--allow-pending");
        check(parse(std::move(in_regime)).product_profile.qualification() ==
                (on ? (allow ? "unqualified: moe_route_bf16,prompt_packet" : "unqualified: moe_route_bf16") :
                      (allow ? "unqualified: prompt_packet" : "qualified")),
            "only the explicit opt-in is unqualified inside the automatic bundle's band");
    }
    // In band the ledger qualifies the automatic prefill bundle; the served cohort union is the builtin (exact).
    check(parse({"decoder","model.gguf","1","--profile","fast"}).product_profile.qualification() == "qualified",
        "the automatic FAST bundle retains its in-band qualification");
    refuses([] { (void)parse({"decoder","model.gguf","1","--prefill-moe-route-bf16","maybe"}); }, "requires on or off");
    refuses([] { (void)parse({"decoder","model.gguf","1","--prefill-moe-route-bf16","on","--prefill-moe-route-bf16","off"}); }, "once");
    for (const auto profile : {"default", "fast", "quality"}) for (const bool allow : {false, true}) {
        // Long prompt (8,193 tokens, above the 8K FAST regime ledger): the fast rows stay provisional.
        std::vector<std::string> args{"decoder","model.gguf"};
        args.insert(args.end(), 8193U, "1");
        for (const auto* arg : {"--profile",profile,"--rope-yarn","2","--context","32768"}) args.emplace_back(arg);
        if (allow) args.push_back("--allow-pending");
        auto o = parse(std::move(args));
        dc::admit_product_profile(o);
        Env exported;
        pr::apply(o.product_profile, [&](const char* key, const char* value) { exported[key] = value; return true; });
        // The YaRN sweep skips profile metadata, as the decoder does before its admission check.
        Env execution;
        for (const auto& [key, value] : exported) if (!pr::metadata_environment(key)) execution.emplace(key, value);
        check(dc::yarn_environment_refusal(execution, 2).empty(), "profile cannot introduce YaRN refusal");
        const bool fast = std::string_view(profile) == "fast";
        // YaRN admits BF16 route storage and the GDN chunk route (no rotary sites), so fast applies them there as on native.
        auto fast_env = Env{{"STRIX_QPF2K_MOE_ROUTE_BF16", "1"}, {"STRIX_QPF2K_GDN_FP16_CHUNK", "1"}};
        if (allow) fast_env["STRIX_PREFILL_PROMPT_PACKET"] = "1";  // the pending (nonrotary) packet, unqualified
        check(fast ? execution == fast_env : execution == Env{{"STRIX_PREFILL_HC_OUTPUT_WMMA", "0"}}, "YaRN exports only admitted profile switches");
        check(!fast || exported.at("STRIX_QWEN_PROFILE_OWNED_moe_route_bf16") == "fast:provisional:1",
            "YaRN exports provisional provenance");
        check(o.product_profile.qualification() == (fast ? std::string("qualification in progress: moe_route_bf16,gdn_fp16_chunk") +
            (allow ? "; unqualified: prompt_packet" : "") : std::string("qualified")), "YaRN stamps the applied provisional row");
        if (!fast) continue;
        const auto* row = o.product_profile.find("moe_route_bf16");
        check(row && row->status == pr::Status::provisional && row->value == "1" && row->reason.empty(),
            "YaRN applies the admitted provisional row");
    }
    check(pr::metadata_environment("STRIX_QWEN_PROFILE_ALLOW_PENDING") &&
        pr::metadata_environment("STRIX_QWEN_PROFILE_OWNED_moe_route_bf16") &&
        !pr::metadata_environment("STRIX_QPF2K_MOE_ROUTE_BF16"), "YaRN sweep excludes only profile metadata");
    Env env;
    pr::Inputs inputs{{}, lookup(env), false};
    env["STRIX_QWEN_PROFILE_ALLOW_PENDING"] = "1";
    auto r = pr::resolve(pr::Name::fast, inputs);
    check(r.qualification() == "qualification in progress: qsa_budget,moe_route_bf16,gdn_fp16_chunk; unqualified: prompt_packet",
        "allow-pending alias preserves provisional status");
    pr::apply(r, [&](const char* key, const char* value) { env[key] = value; return true; });
    check(env.at("STRIX_QPF2K_GDN_FP16_CHUNK") == "1", "fast applies the GDN chunk row");
    // Drop the exported GDN chunk switch so the re-resolution below starts from the table again.
    env.erase("STRIX_QPF2K_GDN_FP16_CHUNK");
    env.erase("STRIX_QWEN_PROFILE_OWNED_gdn_fp16_chunk");
    env.erase("STRIX_PREFILL_PROMPT_PACKET");
    env.erase("STRIX_QWEN_PROFILE_OWNED_prompt_packet");
    check(env.at("STRIX_QPF2K_MOE_ROUTE_BF16") == "1", "MoE route BF16 environment exported");
    check(env.at("STRIX_QWEN_PROFILE_OWNED_moe_route_bf16") == "fast:provisional:1", "provisional provenance exported");
    env.erase("STRIX_QWEN_PROFILE_ALLOW_PENDING");
    {
        const auto again = pr::resolve(pr::Name::fast, inputs);
        const auto *a = again.find("moe_route_bf16"), *b = r.find("moe_route_bf16");
        check(a->status == b->status && a->value == b->value && again.qualification() == "qualification in progress: qsa_budget,moe_route_bf16,gdn_fp16_chunk",
            "MoE route BF16 provenance re-resolves identically");
    }
    env["STRIX_QPF2K_MOE_ROUTE_BF16"] = "0";
    check(pr::resolve(pr::Name::fast, inputs).find("moe_route_bf16")->status == pr::Status::off, "explicit off beats env allow-pending");
    inputs.cli = {{"moe_route_bf16","1"}};
    check(pr::resolve(pr::Name::fast, inputs).find("moe_route_bf16")->status == pr::Status::explicit_cli, "explicit CLI beats env off");
}
void declined_provenance() {
    Env env{{"STRIX_QPF2K_MOE_ROUTE_BF16", "1"}, {"STRIX_QWEN_PROFILE_OWNED_moe_route_bf16", "fast:provisional:1"}};
    auto options = parse({"decoder", "model.gguf", "1"});
    options.product_profile = pr::resolve(pr::Name::fast, {{}, lookup(env)});
    const auto got = dc::resolve_effective_config({options, env},
        strix::ModelContract::qwen38_flash_next(), {}, {}, "", {}, {});
    check(got.error.empty() && got.options.product_profile.find("moe_route_bf16")->status == pr::Status::pending,
        "inherited profile ownership still permits soft decline");
    const auto erase = [&](const char* key) { env.erase(key); return true; };
    pr::withdraw_declined(got.options.product_profile, lookup(env), erase);
    pr::apply(got.options.product_profile, [&](const char* key, const char* value) { env[key] = value; return true; });
    check(env.size() == 4 && env.at("STRIX_QPF2K_QSA_BUDGET") == "1536" &&
            env.count("STRIX_QWEN_PROFILE_OWNED_qsa_budget") == 1 && env.at("STRIX_QPF2K_GDN_FP16_CHUNK") == "1" &&
            env.count("STRIX_QWEN_PROFILE_OWNED_gdn_fp16_chunk") == 1 && !env.contains("STRIX_COHORT_EXACT_BATCH"),
        "declined inherited proposal and provenance are removed before runtime");
    env.erase("STRIX_QPF2K_QSA_BUDGET");
    env.erase("STRIX_QWEN_PROFILE_OWNED_qsa_budget");
    env["STRIX_QPF2K_MOE_ROUTE_BF16"] = "1";
    pr::withdraw_declined(got.options.product_profile, lookup(env), erase);
    check(env.at("STRIX_QPF2K_MOE_ROUTE_BF16") == "1", "withdrawal preserves unowned explicit environment");
    options.product_profile = pr::resolve(pr::Name::fast, {{}, lookup(env)});
    const auto explicit_request = dc::resolve_effective_config({options, env},
        strix::ModelContract::qwen38_flash_next(), {}, {}, "", {}, {});
    check(!explicit_request.error.empty(), "unowned inherited environment keeps hard refusal");
}
void identity() {
    const auto before = strix::session_numerical_config("fixture");
    check(pr::export_environment("STRIX_QWEN_PROFILE_ALLOW_PENDING", "1"), "set policy metadata");
    check(pr::export_environment("STRIX_QWEN_PROFILE_OWNED_ready", "fast:profile:1"), "set provenance metadata");
    check(strix::session_numerical_config("fixture") == before, "profile metadata has zero session identity bytes");
    check(pr::export_environment("STRIX_TEST_PROFILE_READY", "1"), "set arithmetic fixture");
    check(strix::session_numerical_config("fixture") != before, "applied arithmetic switches remain session identity-bound");
}
#ifndef _WIN32
int restart_child() {
    pr::Inputs inputs; inputs.allow_pending = true;
    // Ladder rule: the allow-pending cell runs in the regime of its timing row.
    inputs.regime = {::strix::profile::Phase::prefill, 8, 1, "fixture", "fixture-exec"};
    constexpr ::strix::profile::LadderRow timing{"pending", "1", ::strix::profile::Name::fast, ::strix::profile::Phase::prefill,
                                                 "fixture", 8, 8, 1, 1, 1.1, 0.01, "host fixture"};
    const auto r = pr::resolve(pr::Name::fast, inputs, synthetic, std::span(&timing, 1));
    pr::apply(r);
    if (!::strix::levers::raw("STRIX_TEST_PROFILE_REEXEC")) {
        if (!pr::export_environment("STRIX_TEST_PROFILE_REEXEC", "1")) return 4;
        ::execl("/proc/self/exe", "qwen-product-profile-tests", "--restart-child", nullptr);
        return 2;
    }
    check(r.find("ready")->status == pr::Status::set && r.find("pending")->status == pr::Status::unqualified,
        "actual exec retains statuses and unqualified stamp");
    return r.qualification() == "unqualified: pending" ? 0 : 3;
}
void provenance_restart() {
    const auto pid = ::fork();
    check(pid >= 0, "fork restart fixture");
    if (pid == 0) {
        ::unsetenv("STRIX_TEST_PROFILE_REEXEC");
        const int result = restart_child();
        ::_exit(result);
    }
    int status = 0;
    check(::waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0, "real re-exec is idempotent");
}
#endif
}
// decode_f32_residual route admission: one resolver for the CLI, the server and MTP (strix/residual_precision_route.hpp).
void residual_precision_routes() {
    namespace rp = strix::residual_precision;
    // Resolver: off is untouched; the serial decode and the serial MTP verify carry the layout; every organisation that
    // reads the canonical streams or decodes several rows declines with its own reason.
    rp::RouteShape serial;
    serial.parallel_hyper_mix = true;
    check(rp::resolve(false, serial).outcome == rp::Outcome::off && rp::resolve(false, serial).reason.empty(), "off row is untouched");
    check(rp::resolve(true, serial).fp32() && rp::resolve(true, serial).route == "cli-serial", "serial decode admits FP32");
    auto mtp = serial;
    mtp.mtp = true;
    check(rp::resolve(true, mtp).fp32() && rp::resolve(true, mtp).route == "cli-mtp-serial", "serial MTP verify admits FP32");
    auto http = mtp;
    http.http_serve = true;
    check(rp::resolve(true, http).outcome == rp::resolve(true, mtp).outcome && rp::resolve(true, http).route == "http-mtp-serial",
          "the same shape decides the same on the server");
    const std::pair<bool rp::RouteShape::*, std::string_view> organisations[] = {
        {&rp::RouteShape::deferred_hc_norm, "deferred HC normalisation"}, {&rp::RouteShape::hc_next_tile_prefetch, "next-tile"},
        {&rp::RouteShape::fast_prompt_components, "fast prompt"}, {&rp::RouteShape::known_prefix_window, "known-prefix window"},
        {&rp::RouteShape::known_prefix_prefill_rows, "prefill rows"}, {&rp::RouteShape::prompt_lookup, "prompt-lookup"},
        {&rp::RouteShape::http_batch_slots, "HTTP batch slots"}, {&rp::RouteShape::mtp_cohort, "MTP cohort"},
        {&rp::RouteShape::mtp_target_windows, "MTP target verify windows"}};
    for (const auto& [field, needle] : organisations) {
        auto shape = mtp;
        shape.*field = true;
        const auto decision = rp::resolve(true, shape);
        check(decision.outcome == rp::Outcome::declined && decision.reason.find(needle) != std::string_view::npos,
              "each canonical-only organisation declines with its own reason");
        shape.http_serve = true;
        check(rp::resolve(true, shape).reason == decision.reason, "CLI and server decline with the same reason");
    }
    auto mixer = serial;
    mixer.parallel_hyper_mix = false;
    check(rp::resolve(true, mixer).reason == "the serial HC mixer", "serial HC mixer keeps its earlier reason");
    auto cuda = serial;
    cuda.backend = rp::Backend::cuda;
    check(rp::resolve(true, cuda).reason.find("prefill-only") != std::string_view::npos,
          "CUDA prefill-only entry declines with its own reason");
    cuda.cuda_resident_decode = true;
    check(rp::resolve(true, cuda).fp32() && rp::resolve(true, cuda).route == "cuda-cli", "CUDA admits resident target decode");
    cuda.http_serve = cuda.http_batch_slots = cuda.mtp_target_windows = cuda.mtp_cohort = true;
    check(rp::resolve(true, cuda).fp32() && rp::resolve(true, cuda).route == "cuda-http",
          "CUDA batch and MTP verification use the same FP32 resident target windows");

    // Options binding (the entry both the command line and the server run).
    const Env on{{"STRIX_QWEN_DECODE_F32_RESIDUAL", "1"}};
    pr::Inputs in;
    in.env = lookup(on);
    // The opt-in is a candidate (FAST gate pending): refused without the shared pending admission.
    refuses([&] { (void)pr::resolve(strix::profile::Name::fast, in); }, "qualification is pending");
    in.allow_pending = true;
    const auto fast = pr::resolve(strix::profile::Name::fast, in);
    check(fast.find("decode_f32_residual") && fast.find("decode_f32_residual")->value == "1", "fast resolves the opt-in row");
    auto base = parse({"decoder","model.gguf","1"});
    base.parallel_hyper_mix = true;
    base.product_profile = fast;
    base.qwen_decode_f32_residual = true;
    const auto run = [](dc::Options o, bool deferred = false) {
        const auto decision = dc::resolve_decode_f32_residual(o, deferred, false);
        return std::pair{decision, o};
    };
    const auto [cli, cli_o] = run(base);
    check(cli.fp32() && cli_o.qwen_decode_f32_residual && cli_o.qwen_decode_f32_residual_route == "cli-serial" &&
          cli_o.qwen_decode_f32_residual_reason.empty() && cli_o.product_profile.find("decode_f32_residual")->value == "1",
          "CLI serial decode keeps the row on");
    auto mtp_o = base;
    mtp_o.mtp.enabled = true;
    check(run(mtp_o).first.fp32(), "MTP without target windows verifies serially with FP32");
    mtp_o.mtp.window_rows = 4U;
    const auto [windows, windows_o] = run(mtp_o);
    const auto* declined_row = windows_o.product_profile.find("decode_f32_residual");
    check(!windows.fp32() && !windows_o.qwen_decode_f32_residual && windows_o.qwen_decode_f32_residual_reason.find("verify windows") != std::string::npos &&
          declined_row->status == strix::profile::Status::off && declined_row->value == "0" && declined_row->target == "1",
          "MTP target windows decline and the receipt records the row off");
    auto served = mtp_o;
    served.http_serve = true;
    served.known_prefix_window = true;  // the server route always builds the known-prefix windows
    auto cli_windowed = mtp_o;
    cli_windowed.known_prefix_window = true;
    check(run(served).first.reason == run(cli_windowed).first.reason && run(served).first.reason.starts_with("the known-prefix window"),
          "the server and the CLI tiled route decline with the same reason");
    auto batch = base;
    batch.http_serve = true;
    batch.http_batch = 4U;
    check(run(batch).first.reason.find("HTTP batch slots") != std::string_view::npos, "HTTP batch slots decline");
    check(run(base, true).first.reason == "the deferred HC normalisation", "deferred HC norm declines");
    auto off = base;
    off.qwen_decode_f32_residual = false;
    const auto [none, none_o] = run(off);
    check(none.outcome == strix::residual_precision::Outcome::off && none_o.qwen_decode_f32_residual_route.empty() &&
          none_o.product_profile.find("decode_f32_residual")->value == "1", "an off flag leaves the options untouched");

    // Identities: golden tags and cache argv change only while the layout is on.
    auto plain = parse({"decoder","model.gguf","1"});
    check(dc::decode_lever_identity_tags(plain).empty(), "default golden identity keeps its bytes");
    auto tagged = plain;
    tagged.qwen_decode_f32_residual = true;
    check(dc::decode_lever_identity_tags(tagged) == ":f32r", "FP32 residual keys the MTP golden");
    const auto argv_on = dc::effective_prefill_argv(tagged);
    check(argv_on != dc::effective_prefill_argv(plain) &&
          std::find(argv_on.begin(), argv_on.end(), "fp32-residual-router-v1") != argv_on.end(),
          "the cache argv never mixes the canonical and the FP32 residual layout");

    // CUDA keeps the row opt-in in the two allowed tiers.
    const pr::Lever* cuda_row = nullptr;
    for (const auto& lever : strix::qwen::cuda_profile::levers()) if (lever.name == "decode_f32_residual") cuda_row = &lever;
    check(cuda_row && cuda_row->builtin == "0" && !cuda_row->runnable[0] && cuda_row->runnable[1] && !cuda_row->runnable[2] &&
          cuda_row->runnable[3], "the CUDA table lists decode_f32_residual as FAST/TURBO opt-in");
}
// The TURBO column reads MODEL.gguf.decode-iu4.lowbit-pack (one convention with hy4) and keeps it only when the model
// description pins the pack's content identity; an unpinned pack declines with the identity in the reason.
void decode_iu4_turbo_pack() {
    check(strix::lowbit::decode_iu4_pack_path("m.gguf") == "m.gguf.decode-iu4.lowbit-pack" &&
              strix::lowbit::decode_iu4_pack_path("m.gguf") == strix::hy4::profile::decode_iu4_pack("m.gguf"),
          "one decode_iu4 pack sidecar convention (Qwen and hy4)");
    const auto dir = std::filesystem::temp_directory_path() / ("strix-iu4-sidecar-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(dir);
    const auto model = (dir / "m.gguf").string();
    { std::ofstream(model) << "model"; std::ofstream(strix::lowbit::decode_iu4_pack_path(model)) << "pack"; }
    for (const auto& lever : pr::table)
        if (lever.name == "decode_iu4")
            check(lever.value[3] == "1" && lever.ready[3] && lever.value[1].empty() && !lever.ready[1],
                  "decode_iu4: the TURBO cell spells 1 and is ready, FAST stays opt-in");
    // The TURBO cell as a ladder timing receipt admits it (status set, value 1, not explicit).
    const auto admitted = [] {
        auto column = pr::resolve(pr::Name::turbo, {{}, lookup(Env{})});
        for (auto& entry : column.entries)
            if (entry.lever->name == "decode_iu4") { entry.value = "1"; entry.status = pr::Status::set; }
        return column;
    };
    // The admitted CLI route of the row (eager HIP C1 text decode with the native MTP bundle, as decode_iu4_opt_in).
    const auto cli_route = [&] {
        auto o = parse({"decoder", "model.gguf", "1"});
        o.mtp.enabled = o.mtp_native_bundle = o.mtp.draft_chain = o.mtp.window_prefix = true;
        o.route_owned = true;
        o.generate_tokens = 32U;
        o.product_profile = admitted();
        return o;
    };
    auto bare = cli_route();
    const auto without = dc::initialize_prefill_config({bare, {}});
    const auto* declined = without.options.product_profile.find("decode_iu4");
    check(!without.options.qwen_decode_iu4 && !without.options.turbo.active() && declined && declined->value == "0" &&
              declined->reason.find("calibrated pack beside the model") != std::string::npos,
          "the admitted TURBO cell declines without its pack beside the model (no RTN fallback)");
    auto cli = cli_route();
    cli.model_path = model;
    const auto got = dc::initialize_prefill_config({cli, {}});
    const auto identity = strix::model_content_identity_hex(strix::pack_content_identity(strix::lowbit::decode_iu4_pack_path(model)));
    check(got.options.qwen_decode_iu4 && got.options.turbo.converted() &&
              got.options.product_profile.decode_iu4_pack_identity == identity,
          "the TURBO column loads the calibrated pack beside the model");
    const auto qwen4 = strix::ModelContract::qwen4_35b_a3b();
    check(std::find(qwen4.turbo_decode_iu4_packs.begin(), qwen4.turbo_decode_iu4_packs.end(), identity) ==
              qwen4.turbo_decode_iu4_packs.end() && qwen4.turbo_decode_iu4_packs.size() == 2U &&
              qwen4.turbo_decode_iu4_gate == strix::model_data::qwen4_35b_a3b::gates::turbo_decode_iu4,
          "the Qwen4 contract pins two qualified pack identities");
    check(dc::qwen_decode_iu4_unpinned(got.options, qwen4), "a pack whose identity Qwen4 does not pin is unpinned");
    auto pinned = qwen4;
    const std::string_view ids[] = {identity};
    pinned.turbo_decode_iu4_packs = ids;
    check(!dc::qwen_decode_iu4_unpinned(got.options, pinned), "a pinned pack is kept");
    check(!dc::qwen_decode_iu4_unpinned(got.options, strix::ModelContract::qwen38_flash_next()),
          "another model is declined by the Qwen4 rule, not by the pin");
    bool threw = false;
    try {
        (void)dc::resolve_effective_config({cli, {}}, qwen4, {}, {}, "", {}, {});
    } catch (const std::invalid_argument& error) {
        threw = std::string_view(error.what()).find("decode_iu4") != std::string_view::npos;
    }
    check(!threw, "an unpinned pack never refuses the start over decode_iu4");
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}
// decode_iu4: the TURBO column runs it only with the calibrated pack beside the model (gate v2 TURBO PASS); without
// that pack it declines instead of loading the RTN copies. FAST stays opt-in. An explicit request keeps its route rules
// and the hard refusal off its route.
void decode_iu4_opt_in() {
    const Env none;
    auto options = parse({"decoder", "model.gguf", "1"});
    options.http_serve = true;
    options.http_batch = 0U;
    for (const auto tier : {pr::Name::standard, pr::Name::fast, pr::Name::turbo}) {
        const auto column = pr::resolve(tier, {{}, lookup(none)});
        const auto* row = column.find("decode_iu4");  // an unselected builtin row is omitted
        // The TURBO cell spells 1 (ready with its pack) and, as a judged cell, runs only where a ladder timing receipt
        // shows it beats FAST: none is registered, so every column resolves 0 here.
        check(row == nullptr || row->value == "0", "no column runs decode_iu4 without a ladder timing receipt");
        options.product_profile = column;
        const auto served = dc::initialize_prefill_config({options, {}});
        check(!served.options.qwen_decode_iu4 && !served.options.turbo.active() &&
                  !served.environment.contains("STRIX_QWEN_DECODE_IU4"),
              "without the pack beside the model the single HTTP route serves without decode_iu4");

    }
    // The --http-* serving options do not own a route of their own for the IU4 arm; any other option still does.
    auto http_mtp = parse({"decoder", "model.gguf", "1"});
    http_mtp.http_serve = true;
    http_mtp.mtp.enabled = http_mtp.mtp_native_bundle = http_mtp.mtp.draft_chain = http_mtp.mtp.window_prefix = true;
    http_mtp.route_owned = http_mtp.route_owned_beyond_mtp = true;
    check(dc::qwen_decode_q4_cli(http_mtp, true) && !dc::qwen_decode_q4_cli(http_mtp),
          "served single MTP route admits the IU4 arm only (decode_q4 / q6p stay CLI)");
    http_mtp.route_owned_beyond_serve = true;
    check(!dc::qwen_decode_q4_cli(http_mtp, true), "a non-HTTP route-owning option keeps the IU4 arm off");
    const Env on{{"STRIX_QWEN_DECODE_IU4", "1"}};
    refuses([&] { (void)pr::resolve(pr::Name::fast, {{}, lookup(on)}); }, "qualification is pending");
    options.product_profile = pr::resolve(pr::Name::turbo, {{}, lookup(on), true});  // the candidate under pending admission
    options.http_batch = 1U;  // batched HTTP serving: an explicit IU4 request is off its route
    refuses([&] { (void)dc::initialize_prefill_config({options, on}); }, "decode_iu4 requires");
    // Resolve the explicit value with the same native bundle and arithmetic on CLI and shared HTTP.
    http_mtp.route_owned_beyond_serve = false;
    http_mtp.product_profile = options.product_profile;
    auto cli_mtp = http_mtp;
    cli_mtp.http_serve = cli_mtp.route_owned_beyond_mtp = false;
    cli_mtp.generate_tokens = 32U;
    const auto cli_explicit = dc::initialize_prefill_config({cli_mtp, on});
    check(cli_explicit.options.qwen_decode_iu4, "explicit TURBO IU4 is loaded on CLI");
    for (const auto slots : {1U, 4U, 8U}) {
        http_mtp.http_batch = slots;
        const auto batch = dc::initialize_prefill_config({http_mtp, on});
        check(batch.options.qwen_decode_iu4 && batch.options.turbo.single_row &&
              batch.options.turbo.json() == cli_explicit.options.turbo.json(),
              "explicit shared HTTP IU4 uses the CLI load policy for every slot cap");
        check(batch.options.product_profile.find("decode_iu4")->reason.find("shared HTTP cohort") != std::string::npos,
              "explicit HTTP IU4 reports the admitted route");
    }
    http_mtp.serve_route = "private";
    refuses([&] { (void)dc::initialize_prefill_config({http_mtp, on}); }, "decode_iu4 requires");
    // Another model on the CLI route under TURBO: no decode_iu4 and no start refusal.
    auto cli = parse({"decoder", "model.gguf", "1"});
    cli.product_profile = pr::resolve(pr::Name::turbo, {{}, lookup(none)});
    bool threw = false;
    try {
        const auto got = dc::resolve_effective_config({cli, {}}, strix::ModelContract::qwen38_flash_next(), {}, {}, "", {}, {});
        check(!got.options.qwen_decode_iu4, "TURBO on another model runs without decode_iu4");
    } catch (const std::invalid_argument& error) {
        threw = std::string_view(error.what()).find("decode_iu4") != std::string_view::npos;
    }
    check(!threw, "TURBO on another model never refuses the start over decode_iu4");
    decode_iu4_turbo_pack();
}
// rot-lut pack (--rot-lut-pack / STRIX_ROT_LUT_PACK, strix/rot_lut_manifest_plan.hpp): never a default, the command
// line wins over the environment, EXACT refuses it, another low-bit weight source beside it is refused, and the pack
// content identity enters the profile fingerprint.
void rot_lut_pack_opt_in() {
    const auto dir = std::filesystem::temp_directory_path() / ("strix-rot-lut-option-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(dir);
    const auto file = [&](const char* name, std::string_view bytes) {
        const auto path = (dir / name).string();
        std::ofstream(path, std::ios::binary) << bytes;
        return path;
    };
    const auto pack_a = file("a.rotlut-pack", "pack a"), pack_b = file("b.rotlut-pack", "pack b");
    const auto source = file("source.gguf", "checkpoint");
    const Env none;
    const auto fast = pr::resolve(pr::Name::fast, {{}, lookup(none)});
    const auto with = [&](std::vector<std::string> extra, const pr::Resolution& profile) {
        std::vector<std::string> args{"decoder", "model.gguf", "1"};
        args.insert(args.end(), extra.begin(), extra.end());
        auto options = parse(args);
        options.generate_tokens = 32U;  // a decode run: the pack's route decodes tokens (as decode_iu4_opt_in)
        options.product_profile = profile;
        return options;
    };
    const auto off = dc::initialize_prefill_config({with({}, fast), {}});
    check(off.options.rot_lut_pack.empty() && off.options.rot_lut_source.empty() &&
              off.options.product_profile.rot_lut_pack_identity.empty() &&
              off.options.product_profile.fingerprint() == fast.fingerprint(),
          "no switch, no rot-lut pack and the fingerprint of the tier");
    const auto cli = dc::initialize_prefill_config({with({"--rot-lut-pack", pack_a}, fast), {}});
    check(cli.options.rot_lut_pack == pack_a && cli.options.rot_lut_source == "model.gguf" &&
              cli.options.product_profile.rot_lut_pack_identity.size() == 64U &&
              cli.options.product_profile.fingerprint() != fast.fingerprint(),
          "the command line binds the pack to the model file and changes the fingerprint");
    const auto inline_form = dc::initialize_prefill_config({with({"--rot-lut-pack=" + pack_a, "--rot-lut-source=" + source}, fast), {}});
    check(inline_form.options.rot_lut_pack == pack_a && inline_form.options.rot_lut_source == source &&
              inline_form.options.product_profile.fingerprint() == cli.options.product_profile.fingerprint(),
          "the = form reads the same pack; the source checkpoint is not part of the pack identity");
    const Env env_b{{"STRIX_ROT_LUT_PACK", pack_b}, {"STRIX_ROT_LUT_SOURCE", source}};
    const auto env = dc::initialize_prefill_config({with({}, fast), env_b});
    check(env.options.rot_lut_pack == pack_b && env.options.rot_lut_source == source &&
              env.options.product_profile.rot_lut_pack_identity != cli.options.product_profile.rot_lut_pack_identity &&
              env.options.product_profile.fingerprint() != cli.options.product_profile.fingerprint(),
          "the environment names a pack; two packs never share a fingerprint");
    const auto both = dc::initialize_prefill_config({with({"--rot-lut-pack", pack_a}, fast), env_b});
    check(both.options.rot_lut_pack == pack_a, "the command line wins over the environment");
    // The pack evaluation of prompt rows (STRIX_ROT_LUT_PREFILL, strix/moe_rot_lut_prompt_plan.hpp): opt-in, its own
    // identity in the fingerprint, refused without a pack.
    const Env prompt_on{{"STRIX_ROT_LUT_PREFILL", "1"}}, prompt_off{{"STRIX_ROT_LUT_PREFILL", "0"}};
    const auto pack_prompt = dc::initialize_prefill_config({with({"--rot-lut-pack", pack_a}, fast), prompt_on});
    check(cli.options.product_profile.rot_lut_prompt_identity.empty() &&
              pack_prompt.options.product_profile.rot_lut_prompt_identity == "moe-rotlut-f16-prompt-v1" &&
              pack_prompt.options.product_profile.rot_lut_pack_identity == cli.options.product_profile.rot_lut_pack_identity &&
              pack_prompt.options.product_profile.fingerprint() != cli.options.product_profile.fingerprint(),
          "pack prompt rows are opt-in and never share a fingerprint with stored-weight prompt rows");
    const auto pack_prompt_off = dc::initialize_prefill_config({with({"--rot-lut-pack", pack_a}, fast), prompt_off});
    check(pack_prompt_off.options.product_profile.rot_lut_prompt_identity.empty() &&
              pack_prompt_off.options.product_profile.fingerprint() == cli.options.product_profile.fingerprint(),
          "the switch off is the pack's own fingerprint");
    refuses([&] { (void)dc::initialize_prefill_config({with({}, fast), prompt_on}); }, "requires a rot-lut pack");
    const auto turbo = pr::resolve(pr::Name::turbo, {{}, lookup(none)});
    check(dc::initialize_prefill_config({with({"--rot-lut-pack", pack_a}, turbo), {}}).options.rot_lut_pack == pack_a,
          "TURBO admits the switch");
    // `standard` is the EXACT tier (--profile exact); quality is EXACT plus depth.
    for (const auto exact_tier : {pr::Name::standard, pr::Name::quality})
        refuses([&] { (void)dc::initialize_prefill_config({with({"--rot-lut-pack", pack_a}, pr::resolve(exact_tier, {{}, lookup(none)})), {}}); },
                "binds only under --profile fast or turbo");
    refuses([&] { (void)dc::initialize_prefill_config({with({"--rot-lut-source", source}, fast), {}}); }, "requires a rot-lut pack");
    refuses([&] { (void)dc::initialize_prefill_config({with({"--rot-lut-pack", (dir / "none.pack").string()}, fast), {}}); },
            "rot-lut pack is missing");
    refuses([&] { (void)dc::initialize_prefill_config(
                      {with({"--rot-lut-pack", pack_a, "--rot-lut-source", (dir / "none.gguf").string()}, fast), {}}); },
            "source checkpoint is missing");
    {
        auto batch = with({"--rot-lut-pack", pack_a}, fast);
        batch.serve_route = "private";
        batch.http_serve = true;
        batch.http_batch = 4U;
        refuses([&] { (void)dc::initialize_prefill_config({batch, {}}); }, "rot-lut pack requires");
        auto baseline = with({"--rot-lut-pack", pack_a}, fast);
        baseline.baseline = true;
        refuses([&] { (void)dc::initialize_prefill_config({baseline, {}}); }, "rot-lut pack requires");
    }
    {
        const Env tap{{"STRIX_IU4_TAP_DIR", dir.string()}};
        refuses([&] { (void)dc::initialize_prefill_config({with({"--rot-lut-pack", pack_a}, fast), tap}); },
                "another low-bit weight source is on (a calibration tap)");
    }
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}
void recurrent_state_tier_wiring() {
    const auto base_model = strix::ModelContract::qwen38_flash_next();
    const auto resolve_tier = [&](const char* tier, const dc::Environment& env = {}, bool baseline = false) {
        auto o = parse({"decoder", "model.gguf", "1", "--profile", tier});
        o.baseline = baseline;
        return dc::resolve_effective_config({o, env}, base_model, {}, {}, "", {}, {});
    };
    const auto exact = resolve_tier("exact");
    const auto quality = resolve_tier("quality");
    const auto fast = resolve_tier("fast");
    const auto turbo = resolve_tier("turbo");
    check(exact.recurrent_state == strix::RecurrentStateType::f32 &&
              exact.recurrent_state_cadence == strix::RecurrentStateCadence::row,
          "HIP EXACT keeps f32 + row recurrent state");
    check(quality.recurrent_state == strix::RecurrentStateType::f32 &&
              quality.recurrent_state_cadence == strix::RecurrentStateCadence::row,
          "HIP quality keeps f32 + row recurrent state");
    check(fast.recurrent_state == strix::RecurrentStateType::bf16 &&
              fast.recurrent_state_cadence == strix::RecurrentStateCadence::row,
          "HIP FAST promotes recurrent state to bf16 + row");
    check(turbo.recurrent_state == strix::RecurrentStateType::bf16 &&
              turbo.recurrent_state_cadence == strix::RecurrentStateCadence::window,
          "HIP TURBO promotes recurrent state to bf16 + window");
    const auto fast_f32 = resolve_tier("fast", {{strix::kRecurrentStateEnv, "f32"}});
    const auto turbo_f32 = resolve_tier("turbo", {{strix::kRecurrentStateEnv, "f32"}});
    const auto turbo_row = resolve_tier("turbo", {{strix::kRecurrentStateAccumEnv, "row"}});
    const auto fast_base = resolve_tier("fast", {}, true);
    check(fast_f32.recurrent_state == strix::RecurrentStateType::f32 &&
              fast_f32.recurrent_state_cadence == strix::RecurrentStateCadence::row,
          "HIP FAST rollback via STRIX_RECURRENT_STATE=f32");
    check(turbo_f32.recurrent_state == strix::RecurrentStateType::f32 &&
              turbo_f32.recurrent_state_cadence == strix::RecurrentStateCadence::row,
          "HIP TURBO rollback via STRIX_RECURRENT_STATE=f32");
    check(turbo_row.recurrent_state == strix::RecurrentStateType::bf16 &&
              turbo_row.recurrent_state_cadence == strix::RecurrentStateCadence::row,
          "HIP TURBO explicit row cadence override");
    check(fast_base.recurrent_state == strix::RecurrentStateType::f32 &&
              fast_base.recurrent_state_cadence == strix::RecurrentStateCadence::row,
          "HIP baseline keeps f32 + row in FAST");
    refuses([&] { (void)resolve_tier("exact", {{strix::kRecurrentStateEnv, "bf16"}}); },
            "requires a FAST or TURBO profile");
    refuses([&] { (void)resolve_tier("fast", {{strix::kRecurrentStateAccumEnv, "window"}}); },
            "requires the TURBO profile");
    // HIP YaRN admission allows explicit rollback values (f32 / row) and refuses unqualified 16-bit / window values.
    check(dc::yarn_environment_refusal({{strix::kRecurrentStateEnv, "f32"}}, 2).empty(),
          "YaRN admits STRIX_RECURRENT_STATE=f32 rollback");
    check(dc::yarn_environment_refusal({{strix::kRecurrentStateAccumEnv, "row"}}, 2).empty(),
          "YaRN admits STRIX_RECURRENT_STATE_ACCUM=row rollback");
    check(!dc::yarn_environment_refusal({{strix::kRecurrentStateEnv, "bf16"}}, 2).empty() &&
              !dc::yarn_environment_refusal({{strix::kRecurrentStateEnv, "f16"}}, 2).empty() &&
              !dc::yarn_environment_refusal({{strix::kRecurrentStateAccumEnv, "window"}}, 2).empty(),
          "YaRN refuses unqualified 16-bit recurrent state and window cadence");
}
int main(int argc, char** argv) try {
#ifndef _WIN32
    if (argc == 2 && std::string_view(argv[1]) == "--restart-child") return restart_child();
    provenance_restart();
#else
    (void)argc; (void)argv;
#endif
    product(); resolver(); provisional_resolution(); cli_and_receipts(); q6p_promotion(); native_switch_and_yarn(); declined_provenance(); identity();
    residual_precision_routes(); decode_iu4_opt_in(); rot_lut_pack_opt_in(); recurrent_state_tier_wiring();
    std::cout << checks << " profile checks passed\n";
    return 0;
} catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
