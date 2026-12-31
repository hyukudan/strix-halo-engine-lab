// Server / CLI configuration parity gate (strix/serve_cli_parity.hpp): for every family built here, the same plain
// request is resolved through the CLI entry point and through the HTTP server entry point of the family's ONE resolver;
// the test fails on any difference that is not listed below with the reason serving requires it, and on any listed
// difference that no longer exists. `--print` prints both resolved configurations side by side (the report tools use it).
#include "strix/serve_cli_parity.hpp"
#include "strix/env_arms.hpp"
#include "strix/levers.hpp"
#include "strix/profile/drafter.hpp"
#include "strix/qwen35/decode_attn_core.hpp"
#include "strix/qwen35/hip_spec_defaults.hpp"

#ifdef STRIX_PARITY_SHARED_QUEUE
#include "strix/serve/engine.hpp"
#include <thread>
#endif

#include <array>
#include <span>

#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <set>
#include <optional>
#include <string>
#include <stdexcept>
#include <string_view>
#include <vector>

#if defined(STRIX_PARITY_ERNIE)
#include "ernie/serve/session_service.hpp"
#endif
#if defined(STRIX_PARITY_HY4)
#include "hy4/serve/session_service.hpp"
#include "strix/hy4/profile_options.hpp"
#endif
#if defined(STRIX_PARITY_GLM)
#include "glm/load/glm_rank_defaults.hpp"
#include "glm/prefill/glm_pf_wmma.hpp"
#endif
#if defined(STRIX_PARITY_MINIMAX)
#include "minimax/engine/mm_defaults.hpp"
#include "minimax/engine/mm_profile_table.hpp"
#include "moe_core/grouped_policy.hpp"
#endif
#if defined(STRIX_PARITY_DS41)
#include "strix/deepseek41_pair_defaults.hpp"
#include "strix/deepseek41_prefill.hpp"
#include "strix/ds41_prefill.hpp"
#include "strix/ds41_engram_tp.hpp"
#include "strix/ds41_exact_flags.hpp"
#include "strix/ds41_touch_batch.hpp"
#include "strix/deepseek41_prefix_cache.hpp"
#endif
#if defined(STRIX_PARITY_GEMMA4)
#include "gemma4/engine/runtime.hpp"
#include "gemma4/exl3/format.hpp"
#include <chrono>
#include <fstream>
#endif

namespace {

namespace sp = strix::parity;
int g_failures = 0;
bool g_print = false;
bool g_require_output_parity = false;
bool g_strict_gemma = false;

void check(bool ok, const std::string& what) {
    if (ok) return;
    ++g_failures;
    std::cerr << "FAIL: " << what << "\n";
}

namespace lv = strix::levers;

template <class Resolution>
lv::LeverSet profile_levers(const Resolution& resolution) {
    lv::LeverSet set;
    for (const auto& entry : resolution.entries)
        if (entry.lever && !entry.lever->env.empty())
            set.set(std::string(entry.lever->env), entry.value);
    return set;
}

void gate_request_levers(const std::string& family, const lv::LeverSet& cli, const lv::LeverSet& server) {
    const auto differences = lv::differences(cli, server);
    check(!cli.entries.empty() && differences.empty(), family + " CLI / request levers" +
          (differences.empty() ? "" : ": " + differences.front()));
    for (const auto& entry : cli.entries) {
        const auto environment = [&entry]() -> std::optional<std::string> {
            const char* value = strix::envcfg::lookup_unrecorded(entry.name.c_str());
            return value ? std::optional<std::string>(value) : std::nullopt;
        };
        const auto process = environment();
        const lv::RequestScope scope(server, lv::RequestScope::Layer::startup);
        const char* const effective = lv::raw(entry.name.c_str());
        check(effective && effective == entry.value && environment() == process &&
              lv::request_raw(entry.name) == nullptr, family + " executes " + entry.name + " with request values");
    }
}

#ifdef STRIX_PARITY_SHARED_QUEUE
void queue_levers() {
    namespace sv = strix::serve;
    constexpr const char* key = "STRIX_BASELINE";
    const auto env = [] {
        const char* value = strix::envcfg::lookup_unrecorded(key);
        return value ? std::optional<std::string>(value) : std::nullopt;
    };
    const auto previous = env();
    sv::GenerationQueue queue;
    strix::env_arms::set_env(key, std::string("1"));
    const auto ticket = queue.submit(sv::GenerationJob{});
    check(bool(ticket), "queue accepts the lever parity request");
    if (!ticket) {
        strix::env_arms::set_env(key, previous);
        return;
    }
    strix::env_arms::set_env(key, std::string("0"));

    class Engine final : public sv::GenerationEngine {
    public:
        sv::GenerationStats generate(sv::GenerationJob& job) override {
            const auto* entry = job.levers ? job.levers->get("STRIX_BASELINE") : nullptr;
            const auto* value = lv::raw("STRIX_BASELINE");
            const auto* process = strix::envcfg::lookup_unrecorded("STRIX_BASELINE");
            scoped = entry && entry->value == "1" && value && std::string_view(value) == "1" &&
                     process && std::string_view(process) == "0" &&
                     lv::request_raw("STRIX_BASELINE") == nullptr;
            return {};
        }
        [[nodiscard]] std::uint64_t context_tokens() const override { return 4096; }
        bool scoped = false;
    } engine;
    std::thread worker([&] { queue.run(engine, [&](const sv::GenerationStats&) { queue.shutdown(); }); });
    worker.join();
    const auto after = env();
    strix::env_arms::set_env(key, previous);
    check(engine.scoped && after == std::optional<std::string>("0"), "queued generation binds startup values on its worker");
}
#endif

void gate(const std::string& family, const sp::Config& cli, const sp::Config& server, std::span<const sp::Allowed> allowed) {
    const auto report = sp::compare(cli, server, allowed, g_require_output_parity);
    if (g_print) {
        std::cout << "== " << family << ": " << cli.size() << " cli keys, " << server.size() << " server keys, "
                  << report.explained.size() << " serving-only, " << report.unexplained.size() << " unexplained\n";
        for (const auto& [k, v] : cli) {
            const auto it = server.find(k);
            std::cout << family << " " << k << " cli=" << v << " server=" << (it == server.end() ? std::string(sp::kAbsent) : it->second) << "\n";
        }
        for (const auto& [k, v] : server)
            if (!cli.contains(k)) std::cout << family << " " << k << " cli=" << sp::kAbsent << " server=" << v << "\n";
    }
    if (!report.ok() || g_print) std::cerr << sp::text(family, report);
    check(report.ok(), family + ": server and CLI resolve the same request to different values");
}

struct RecordSwitch {
    const char* name;
    std::string_view default_value;
    const char* alternative;
};

// Compare with literal expected values from the qualified configuration. A
// parity comparison alone would pass if both entry points regressed together.
template <class Resolve>
void record_switches(std::string_view family, std::span<const RecordSwitch> switches, Resolve&& resolve) {
    const auto unset = [](const char*) -> const char* { return nullptr; };
    for (const auto& control : switches) {
        const auto overridden = [&](const char* name) -> const char* {
            return std::string_view(name) == control.name ? control.alternative : nullptr;
        };
        for (const bool explicit_value : {false, true}) {
            const auto [cli, server] = explicit_value
                ? resolve(control.name, overridden)
                : resolve(control.name, unset);
            const auto expected = explicit_value ? std::string_view(control.alternative) : control.default_value;
            check(cli == expected && server == expected,
                  std::string(family) + " " + control.name + (explicit_value ? " override" : " default") +
                  ": expected " + std::string(expected) + ", CLI=" + cli + ", server=" + server);
        }
    }
}

void helper_tests() {
    const sp::Config a{{"x", "1"}, {"y", "2"}, {"only_cli", "c"}}, b{{"x", "1"}, {"y", "3"}, {"only_server", "s"}};
    const sp::Allowed none[] = {{"unused", "never differs"}};
    auto r = sp::compare(a, a, {});
    check(r.ok() && r.explained.empty(), "identical configurations pass");
    r = sp::compare(a, b, {});
    check(!r.ok() && r.unexplained.size() == 3U, "three unexplained differences");
    const sp::Allowed all[] = {{"y", "serving reason"}, {"only_*", "entry point only"}};
    r = sp::compare(a, b, all);
    check(r.ok() && r.explained.size() == 3U && r.explained[0].reason == "entry point only", "allowances with reasons");
    r = sp::compare(a, a, none);
    check(!r.ok() && r.stale.size() == 1U, "an allowance that no longer differs fails");
    const sp::Allowed no_reason[] = {{"y", ""}};
    r = sp::compare(a, b, no_reason);
    check(!r.ok(), "an allowance without a reason does not count");
    r = sp::compare(a, b, all, true);
    check(!r.ok() && r.unexplained.size() == 3U && r.stale.empty(), "strict parity refuses historical allowances");
    const sp::Config meta_cli{{"entry", "cli"}}, meta_server{{"entry", "http"}};
    const sp::Allowed metadata[] = {{"entry", "receipt label", "not read by execution"}};
    check(sp::compare(meta_cli, meta_server, metadata, true).ok(), "strict parity permits proven metadata");
    const sp::Allowed wildcard[] = {{"*", "scheduler", "some routes tested"}};
    check(!sp::compare(a, b, wildcard, true).ok(), "strict parity refuses wildcard evidence");
    const auto l = sp::from_lines("a=1\nb=2 (auto)\r\nnote\n\n");
    check(l.size() == 3U && l.at("a") == "1" && l.at("b") == "2 (auto)" && l.at("line.0") == "note", "from_lines");
    const std::vector<std::string> args{"--rank", "0", "--tp", "--rows", "8", "16"};
    const auto g = sp::from_args(args);
    check(g.size() == 3U && g.at("arg:--rank") == "0" && g.at("arg:--tp").empty() && g.at("arg:--rows") == "8 16", "from_args");
    check(sp::text("f", sp::compare(a, b, {})).find("f UNEXPLAINED y cli=2 server=3") != std::string::npos, "report text");
}

// Shared block-drafter levers (strix/profile/drafter.hpp): the CLI and the server construct the drafter with the
// resolved tier and read the split-KV window switch through the one resolver; an explicit 1 outside TURBO refuses.
void drafter() {
    namespace pd = strix::profile::drafter;
    using strix::profile::Name;
    for (const Name tier : {Name::standard, Name::fast, Name::quality, Name::turbo})
        for (const bool burst : {true, false}) {
            const auto settings = [tier, burst](const strix::profile::Lookup& env) {
                const auto v = pd::mtp_feedback(tier, false, burst, env);
                return sp::Config{{std::string(pd::kMtpFeedbackEnv), v.requested ? "1" : "0"},
                                  {"eligible", v.eligible ? "1" : "0"}};
            };
            const auto cli = settings([](const char* key) { return pd::kMtpFeedbackEnv == key ? "1" : nullptr; });
            const auto server = settings([&cli](const char* key) { return cli.at(key).c_str(); });
            gate("drafter", cli, server, {});
            check(cli.at("eligible") == (burst && (tier == Name::fast || tier == Name::turbo) ? "1" : "0"),
                  "native feedback stays within the burst policy");
        }
    for (const Name tier : {Name::standard, Name::fast, Name::quality, Name::turbo})
        for (const auto key : {pd::kTapRingEnv, pd::kTapBatchEnv, pd::kTapTailEnv, pd::kSurvivalFeedbackEnv}) {
            const auto settings = [tier](const strix::profile::Lookup& env) {
                const auto schedule = pd::post_mix_schedule(tier, false, env);
                return sp::Config{{std::string(pd::kTapRingEnv), schedule.use_ring() ? "1" : "0"},
                                  {std::string(pd::kTapBatchEnv), schedule.use_batch() ? "1" : "0"},
                                  {std::string(pd::kTapTailEnv), schedule.use_tail() ? "1" : "0"},
                                  {std::string(pd::kSurvivalFeedbackEnv), schedule.use_feedback() ? "1" : "0"}};
            };
            const auto cli = settings([key](const char* name) { return name == key ? "1" : nullptr; });
            const auto server = settings([&cli](const char* name) { return cli.at(name).c_str(); });
            gate("drafter", cli, server, {});
            check(cli.at(std::string(key)) == "1", "post-mix switch survives the server export");
        }
    for (const bool hip : {true, false})
    for (const char* value : {static_cast<const char*>(nullptr), "0", "1"})
        for (const Name tier : {Name::standard, Name::fast, Name::quality, Name::turbo}) {
            const strix::profile::Lookup env = [value](const char* key) -> const char* {
                return std::string_view(key) == pd::kSplitKvWindowEnv ? value : nullptr;
            };
            const auto resolved = [&]() -> std::string {
                try { return pd::split_kv_window(tier, hip, env) ? "1" : "0"; }
                catch (const std::invalid_argument& e) { return std::string("refused: ") + e.what(); }
            };
            const sp::Config cli{{std::string(pd::kSplitKvWindow), resolved()}};
            const sp::Config server{{std::string(pd::kSplitKvWindow), resolved()}};
            gate("drafter", cli, server, {});
            const bool on = value && std::string_view(value) == "1";
            const std::string want = !on ? "0"
                : tier != Name::turbo ? "refused: STRIX_DRAFT_SPLITKV_WINDOW=1 requires the TURBO profile"
                : hip ? "1" : "refused: " + std::string(pd::kSplitKvWindowBackendRefusal);
            check(cli.at(std::string(pd::kSplitKvWindow)) == want,
                  "drafter: split-KV window resolves to " + want + " (" + strix::profile::name(tier) + (hip ? ", hip" : ", other backend") + ")");
        }
}

void qwen27() {
    namespace q = strix::qwen35;
    const auto plan = [](std::string_view request, const char* env, bool has_layer) {
        q::HipDenseSpecArgs args;
        if (request == "--no-mtp")
            check(q::parse_hip_dense_spec_arg("--no-mtp", [] { return "unused"; }, args), "Qwen 27B opt-out is parsed");
        else if (!request.empty())
            check(q::parse_hip_dense_spec_arg("--mtp", [request] { return std::string(request); }, args),
                  "Qwen 27B MTP source is parsed");
        return q::resolve_hip_dense_spec("target.gguf", args, false, [has_layer](const auto&) { return has_layer; }, env);
    };
    for (const bool complete : {false, true}) {
        const auto automatic = plan("", nullptr, complete);
        check(!automatic.speculation_off && automatic.mtp_source == (complete ? "target.gguf" : ""),
              "Qwen 27B: embedded MTP when present, lookup-only otherwise");
        const auto sidecar = plan("draft.gguf", nullptr, complete);
        check(!sidecar.speculation_off && sidecar.mtp_source == "draft.gguf",
              "Qwen 27B: named MTP source wins over auto");
        const auto cli = plan("--no-mtp", nullptr, complete);
        const auto server = plan("", "0", complete);
        const auto values = [](const q::HipDenseSpecPlan& resolved) -> sp::Config {
            return {{"mtp_source", resolved.mtp_source}, {"lookup", resolved.speculation_off ? "0" : "1"}};
        };
        gate("qwen27/hip/opt-out", values(cli), values(server), {});
        check(cli.speculation_off && server.mtp_source.empty() &&
              plan("draft.gguf", "0", complete).speculation_off && plan("none", nullptr, complete).speculation_off,
              "Qwen 27B: an explicit or environment opt-out disables lookup and MTP");
    }
    // Full-attention decode on the shared prepared BF16 core: the CLI (decode / spec with FAST,
    // cohort without a profile) and the HTTP server (no profile) resolve STRIX_QWEN35_DECODE_ATTN_CORE through the same
    // shared lever row; only an explicit EXACT / quality CLI profile refuses it.
    for (const char* raw : {static_cast<const char*>(nullptr), "0", "1", "true"}) {
        const strix::profile::Lookup env = [raw](const char* key) -> const char* {
            return std::string_view(key) == q::decode_attn_core::kEnv ? raw : nullptr;
        };
        const auto value = [](const q::decode_attn_core::Resolved& r) -> sp::Config {
            return {{"decode_attn_core", r.admission.on ? "1" : "0"}};
        };
        const auto cli = q::decode_attn_core::resolve_entry(strix::profile::Name::fast, env);
        const auto server = q::decode_attn_core::resolve_entry(std::nullopt, env);
        gate("qwen27/hip/decode-attn-core", value(cli), value(server), {});
        const auto levers = [](const q::decode_attn_core::Resolved& r) -> lv::LeverSet {
            return {{{std::string(q::decode_attn_core::kEnv), r.admission.on ? "1" : "0"}}};
        };
        gate_request_levers("qwen27", levers(cli), levers(server));
        const bool on = raw && (std::string_view(raw) == "1" || std::string_view(raw) == "true");
        check(cli.admission.on == on && server.admission.on == on, "Qwen decode attention core: 1 and true turn it on");
        const auto exact = q::decode_attn_core::resolve_entry(strix::profile::Name::standard, env);
        check(!exact.admission.on && (exact.admission.refused != nullptr) == on,
              "Qwen decode attention core: EXACT stays on dense_decode (refused when requested)");
        check(q::decode_attn_core::resolve_entry(strix::profile::Name::turbo, env).admission.on == on,
              "Qwen decode attention core: TURBO admits as FAST");
    }
    q::HipDenseSpecArgs pair;
    const auto packed = q::resolve_hip_dense_layer_spec("target.gguf", pair, false, nullptr);
    check(!packed.speculation_off && packed.mtp_source.empty(), "Qwen 27B packed pair default uses context drafts");
    check(q::resolve_hip_dense_layer_spec("target.gguf", pair, false, "0").speculation_off,
          "Qwen 27B packed pair honours the CLI environment opt-out");
    pair.mtp = "off";
    check(q::resolve_hip_dense_layer_spec("target.gguf", pair, false, nullptr).speculation_off,
          "Qwen 27B packed pair honours --mtp off");
    pair.mtp = "drafter.gguf";
    bool refused = false;
    try { (void)q::resolve_hip_dense_layer_spec("target.gguf", pair, false, nullptr); }
    catch (const std::invalid_argument&) { refused = true; }
    check(refused, "Qwen 27B packed pair refuses a model drafter it cannot execute");
}

#if defined(STRIX_PARITY_ERNIE)
void ernie() {
    namespace e = strix::ernie::serve_engine;
    namespace ep = strix::ernie::pair;
    for (const auto* tier : {"exact", "fast", "turbo"}) {
        std::vector<std::string> args{"--model", "LOCAL", "--rank", "0", "--ctx", "8192",
                                      "--window-costs", "2048:1,4096:1", "--draft", "auto", "--profile", tier};
        if (std::string_view(tier) == "turbo") args.insert(args.end(), {"--expert-pack", "expert.pack"});
        ep::Settings cli;
        auto rank_args = args;
        ep::resolve_profile(rank_args, cli);  // the rank's order: the shared profile resolver, then the rank options
        for (std::size_t i = 0; i < rank_args.size(); ++i)
            check(ep::take_pair_option(rank_args, i, cli), "ERNIE rank accepts a shared launch option");
        ep::resolve_settings(cli);
        const auto srv = e::parse_options(args);
        ep::resolve_settings(srv.pair);
        gate_request_levers("ernie", profile_levers(cli.product), profile_levers(srv.pair.product));
        for (const auto prompt : {2048U, 4096U, 8190U}) {
            const auto values = [prompt](const ep::Settings& p) -> sp::Config {
                return {{"profile", std::string(strix::profile::name(p.product.profile))}, {"context", std::to_string(p.context)},
                        {"prefill_window", std::to_string(ep::prompt_window(p, prompt))},
                        {"draft", p.draft}, {"expert_pack", p.expert_pack}};
            };
            gate(std::string("ernie/hip/pair/") + tier, values(cli), values(srv.pair), {});
        }
    }
}
#endif

#if defined(STRIX_PARITY_HY4)
void hy4() {
    namespace h = strix::hy4;
    namespace hp = h::profile;
    for (const auto* tier : {"", "exact", "fast", "turbo"}) {
        std::vector<std::string> args{"--prompt-rows", "2048", "--head-q8=0"};
        if (*tier != '\0') args.insert(args.end(), {"--profile", tier});
        auto rank_args = args;
        h::apply_model_preset(rank_args);
        ::strix::profile::Inputs cli;
        const auto rank_overrides = h::take_profile_options(rank_args, cli);
        auto http = h::serve::parse_options(args);
        check(rank_args.empty(), "Hy4's profile parser consumes the native flags");
        for (const bool with_pack : {false, true}) {
            const auto environment = [with_pack](const char* key) -> const char* {
                return with_pack && std::string_view(key) == "STRIX_HY4_DECODE_IU4" ? "attn_gate" : nullptr;
            };
            cli.env = http.profile.env = environment;
            const hp::Regime regime{hp::Device::gfx1151, hp::Topology::one_node, 2048U};
            const auto rank = hp::resolve(regime, cli);
            const auto server = hp::resolve(regime, http.profile);
            gate_request_levers("hy4", profile_levers(rank->resolution), profile_levers(server->resolution));
            const auto values = [](const hp::Resolved& r, const h::ProfileOverrides& overrides) -> sp::Config {
                const auto load = h::forward_profile(r.resolution);
                return {{"rows", std::to_string(overrides.prompt_rows.value_or(load.prompt_rows.value_or(0U)))},
                        {"head_q8", overrides.head_q8.value_or(load.head_q8.value_or(false)) ? "1" : "0"},
                        {"decode_iu4", load.decode_iu4}};
            };
            const auto native = values(*rank, rank_overrides);
            const auto served = values(*server, {http.prompt_rows, http.head_q8});
            gate(std::string("hy4/hip/one/") + tier, native, served, {});
            check(served.at("rows") == "2048" && served.at("head_q8") == "0" &&
                  served.at("decode_iu4") == (with_pack ? "attn_gate" : ""),
                  "Hy4 keeps typed CLI settings and the same explicit IU4 override");
        }
    }
}
#endif

#if defined(STRIX_PARITY_GLM)
// GLM: strix-glm5-rank and strix-glm5-serve call rd::scan / rd::resolve; the server forwards its rank options through
// rd::resolve_serve, including normal decode and startup adjustment (apps/glm_serve_main.cpp).
void glm() {
    namespace rd = strix::glm::rank_defaults;
    {
        const lv::LeverSet startup{{{"STRIX_GLM_PF_KDA_WMMA", "0"}, {"STRIX_GLM_PF_WMMA", "1"}}};
        const lv::RequestScope scope(startup, lv::RequestScope::Layer::startup);
        check(strix::glm::pf::wmma_x::configured() && !strix::glm::pf::wmma_x::profile_enabled() &&
              !strix::glm::pf::kda_wmma::enabled(), "GLM keeps explicit KDA opt-out with startup WMMA");
    }
    const rd::EnvGet none = [](const char*) -> const char* { return nullptr; };
    const std::vector<std::string> request{"--world", "2"};
    // Nothing is allowed to differ: max-rows auto is admitted at load by the same function on both entry points
    // (apps/glm_auto_rows.hpp), so the server resolves the CLI's 8192-row candidate and its admission line.
    const std::span<const sp::Allowed> allowed{};
    // "value (source)": the gate compares the value; the source label names the entry point's path to it.
    const auto values = [](sp::Config c) {
        for (auto& [k, v] : c)
            if (const auto at = v.rfind(" ("); at != std::string::npos && !v.empty() && v.back() == ')') v.erase(at);
        return c;
    };
    for (const char* profile : {"", "exact", "fast", "turbo", "quality"})
    for (const bool complete : {false, true}) for (const bool opt_out : {false, true}) {
        auto profile_request = request;
        if (*profile != '\0') profile_request.insert(profile_request.end(), {"--profile", profile});
        rd::ModelFacts facts;
        facts.mtp_present = facts.mtp_complete = complete;
        facts.reason = complete ? "complete" : "missing mtp.safetensors";
        auto cli_args = profile_request;
        cli_args.insert(cli_args.end(), {"--decode", "64"});
        if (opt_out) cli_args.push_back("--no-mtp");
        const auto cli = rd::resolve(rd::scan(rd::with_model_preset(cli_args, none)), none, facts);
        const auto server = rd::resolve_serve(rd::with_model_preset(profile_request, none), !opt_out, none, facts);
        if (*profile == '\0')
            check(cli.product->profile == strix::profile::Name::turbo && server.product->profile == strix::profile::Name::turbo,
                  "GLM rank and serve apply the TURBO preset when no tier is given");
        const std::string expected = complete && !opt_out ? "1" : "0";
        check(cli.mtp_spec.value == expected && server.mtp_spec.value == expected &&
              cli.mtp.value == expected && server.mtp.value == expected && server.prefill == "gemv",
              "GLM complete/missing assets and opt-out select intended MTP/prefill route");
        // Resolved LeverSet parity (strix/levers.hpp): what apply_env publishes for the CLI and for the server.
        const auto lever_set = [](const rd::Effective& e) {
            strix::levers::LeverSet set;
            rd::apply_env(e, [&](const char* k, const char* v) { set.set_if_absent(k, v); });
            return set;
        };
        const auto cli_set = lever_set(cli), server_set = lever_set(server);
        gate_request_levers(std::string("glm/") + profile, cli_set, server_set);
        const std::string_view expected_wmma = "0";  // no device or prompt known
        for (const auto* lever : {"pf_wmma", "mla_wmma", "kda_wmma", "attn_wmma"}) {
            const auto* cli_cell = cli.product->find(lever);
            const auto* serve_cell = server.product->find(lever);
            check(cli_cell && serve_cell && cli_cell->value == expected_wmma && serve_cell->value == expected_wmma,
                  "GLM rank and serve apply the same WMMA route for " + std::string(profile) + ": " + lever);
        }
        gate("glm", values(sp::from_lines(rd::print(cli))), values(sp::from_lines(rd::print(server))), allowed);
        gate("glm+profile-receipt", {{"profile", cli.product->json()}}, {{"profile", server.product->json()}}, {});
    }
    const rd::EnvGet hc_wmma = [](const char* key) -> const char* {
        return std::string_view(key) == "STRIX_GLM_PF_HC_WMMA" ? "1" : nullptr;
    };
    const rd::EnvGet hc_wmma_off = [](const char* key) -> const char* {
        return std::string_view(key) == "STRIX_GLM_PF_HC_WMMA" ? "0" : nullptr;
    };
    const auto hc_env = [](const char* wmma, const char* bank) {
        return rd::EnvGet([wmma, bank](const char* key) -> const char* {
            const std::string_view k = key;
            if (k == "STRIX_GLM_PF_HC_WMMA") return wmma;
            if (k == "STRIX_GLM_PF_HC_BANK") return bank;
            return nullptr;
        });
    };
    const rd::EnvGet hc_bank = hc_env("1", "1");
    const rd::EnvGet hc_bank_off = hc_env("1", "0");
    const rd::EnvGet hc_bank_only = hc_env(nullptr, "1");
    const rd::EnvGet hc_bank_bad = hc_env("1", "2");
    for (const char* profile : {"fast", "turbo"}) {
        const std::vector<std::string> args{"--profile", profile, "--prefill", "gemv"};
        auto cli_args = args;
        cli_args.insert(cli_args.end(), {"--decode", "64"});
        const auto cli = rd::resolve(rd::scan(cli_args), hc_wmma);
        const auto server = rd::resolve_serve(args, true, hc_wmma);
        check(cli.prefill_hc_wmma && server.prefill_hc_wmma &&
                  rd::print(cli).find(rd::kHcWmmaIdentity) != std::string::npos,
              "GLM resolves and reports the explicit mHC projection on both entry points");
        gate("glm+hc-wmma", values(sp::from_lines(rd::print(cli))), values(sp::from_lines(rd::print(server))), allowed);
        const auto off = rd::resolve(rd::scan(cli_args), hc_wmma_off);
        const auto unset = rd::resolve(rd::scan(cli_args), none);
        check(!off.prefill_hc_wmma && !unset.prefill_hc_wmma && rd::print(off) == rd::print(unset),
              "GLM explicit mHC off restores incumbent identity");
        check(!rd::measured_prefill_switches(cli, hc_wmma),
              "GLM mHC opt-in does not inherit the qualified prefill composition");
        // Resident FP16 coefficient bank: residency of the same projection, resolved alike on both entry points.
        const auto bank_cli = rd::resolve(rd::scan(cli_args), hc_bank);
        const auto bank_server = rd::resolve_serve(args, true, hc_bank);
        check(bank_cli.prefill_hc_bank && bank_server.prefill_hc_bank && bank_cli.prefill_hc_wmma &&
                  rd::print(bank_cli).find(strix::hc::coeff_bank::kResidencyIdentity) != std::string::npos &&
                  rd::print(bank_cli).find(rd::kHcWmmaIdentity) != std::string::npos,
              "GLM resolves and reports the mHC coefficient bank on both entry points");
        gate("glm+hc-bank", values(sp::from_lines(rd::print(bank_cli))), values(sp::from_lines(rd::print(bank_server))), allowed);
        const auto bank_off = rd::resolve(rd::scan(cli_args), hc_bank_off);
        check(!bank_off.prefill_hc_bank && bank_off.prefill_hc_wmma && rd::print(bank_off) == rd::print(cli),
              "GLM bank off restores the narrowing source with the same projection identity");
        bool bank_refused = false;
        try { (void)rd::resolve(rd::scan(cli_args), hc_bank_only); }
        catch (const std::invalid_argument&) { bank_refused = true; }
        check(bank_refused, "GLM bank without the mHC projection is refused");
        bank_refused = false;
        try { (void)rd::resolve(rd::scan(cli_args), hc_bank_bad); }
        catch (const std::invalid_argument&) { bank_refused = true; }
        check(bank_refused, "GLM bank accepts only 0 or 1");
    }
    for (const auto& args : {std::vector<std::string>{"--profile", "exact", "--prefill", "gemv"},
                             std::vector<std::string>{"--profile", "quality", "--prefill", "gemv"},
                             std::vector<std::string>{"--prefill", "gemv"},
                             std::vector<std::string>{"--profile", "fast", "--prefill", "ref"},
                             std::vector<std::string>{"--profile", "turbo", "--prefill", "gemv", "--baseline"}}) {
        bool refused = false;
        try { (void)rd::resolve(rd::scan(args), hc_wmma); }
        catch (const std::invalid_argument&) { refused = true; }
        check(refused, "GLM mHC WMMA declines mismatched identities");
    }
    // The measured pair executions and each unmatched axis use the same product resolver: the TURBO literal rows
    // (8,108 / 31,258 tokens, capacity 36,864, 64 generated) and the FAST band rows (1,024..2,048 and 2,049..8,192 tokens, any capacity,
    // bound to the run's own execution). TURBO nests FAST inside the band. EXACT never selects the bundle.
    rd::ModelFacts complete;
    complete.mtp_present = complete.mtp_complete = true;
    // Exact pair decode and prefill share these startup settings. The dense-row
    // default is v4 on this tree, which supersedes the v3 receipt's old default.
    static constexpr RecordSwitch exact_pair[] = {
        {"STRIX_GLM_PF_IN_TOKEN", "1", "0"},
        {"STRIX_DIST_CRC_PARALLEL", "1", "0"},
        {"STRIX_DIST_HOST_CRC_OVERLAP", "1", "0"},
        {"STRIX_DIST_HOST_CHUNK_BYTES", "1048576", "0"},
        {"STRIX_GLM_R1B_DENSE", "7", "2"},
        {"STRIX_GLM_R1B_HC", "4", "1"},
        {"STRIX_GLM_TIERB", "fused", "lib"},
        {"STRIX_GLM_BOUNDARY", "1", "0"},
        {"STRIX_GLM_XB_PUBLISH", "1", "0"},
        {"STRIX_GLM_MAX_ROWS_AUTO", "1", "0"},
        {"STRIX_GLM_PF_EXACTMOE_PLAN", "device", "host"},
        {"STRIX_GLM_PF_EXACTMOE_V", "auto", "7"},
        {"STRIX_GLM_PF_EXACTMOE_V", "auto", "11"},
        {"STRIX_GLM_PF_EXACTMOE_V", "auto", "10"},
        {"STRIX_GLM_PF_EXACTMOE_V", "auto", "3"},
        {"STRIX_GLM_PF_EXACTMOE_V", "auto", "1"},
        {"STRIX_GLM_PF_EXACT_X", "auto", "2"},
        {"STRIX_GLM_PF_EXACT_X", "auto", "0"},
        {"STRIX_GLM_PF_MLA_GEMM", "3", "2"},
        {"STRIX_GLM_PF_MLA_GEMM", "3", "1"},
        {"STRIX_GLM_PF_DENSE_ROWS", "4", "1"},
        {"STRIX_GLM_PF_DENSE_ROWS", "4", "3"},
        {"STRIX_DIST_ASYNC_START", "1", "0"},
        {"STRIX_GLM_PF_PIPELINE", "2", "1"},
        {"STRIX_GLM_SPEC_KDA_TREE", "2", "1"},
        {"STRIX_GLM_SPEC_XCH", "xfer", "comm"},
        {"STRIX_SPEC_ARBITER", "1", "0"},
        {"STRIX_GLM_PF_HC_FUSE", "1", "0"},
        {"STRIX_GLM_PF_MIXNORM", "1", "0"},
        {"STRIX_GLM_PF_STAGED", "1", "0"},
        {"STRIX_GLM_HC_NORM", "1", "0"},
        {"STRIX_GLM_HC_SITE", "1", "0"},
        {"STRIX_GLM_STEP_FLAG", "1", "0"},
        {"STRIX_GLM_PF_MTP_TRIM", "1", "0"},
    };
    const std::vector<std::string> exact_args{"--world", "2", "--profile", "exact"};
    record_switches("GLM exact pair", exact_pair, [&](const char* key, const rd::EnvGet& env) {
        const auto rank = rd::resolve(rd::scan(rd::serve_request_args(exact_args, true)), env, complete);
        const auto serve = rd::resolve_serve(exact_args, true, env, complete);
        return std::pair{rank.env.at(key).value, serve.env.at(key).value};
    });
    const auto verify_args = [&](const std::vector<std::string>& args, std::string_view identity,
                                 std::string_view prefill, std::string_view mtp) {
        auto rank_args = args;
        rank_args.insert(rank_args.end(), {"--decode", "64"});
        const auto rank = rd::resolve(rd::scan(rank_args), none, complete);
        const auto serve = rd::resolve_serve(args, true, none, complete);
        for (const auto* resolved : {&rank, &serve})
            check(resolved->identity.value == identity && resolved->prefill == prefill &&
                  resolved->mtp_spec.value == mtp, "GLM exact pair identity, prefill and MTP switches");
    };
    verify_args(exact_args, "r1b", "gemv", "1");
    verify_args({"--world", "2", "--profile", "exact", "--identity", "r1"}, "r1", "gemv", "1");
    verify_args({"--world", "2", "--profile", "exact", "--prefill", "ref"}, "r1b", "ref", "1");
    verify_args({"--world", "2", "--profile", "exact", "--no-mtp"}, "r1b", "gemv", "0");
    const auto prose_work = rd::serve_prefill_work(true, true, 362, 36864, 8192, 128, false, "usb4-host-2x1x40");
    const auto prose = rd::resolve_serve({"--world", "2", "--profile", "fast"}, true, none, complete, prose_work);
    check(prose.identity.value == "r1b" && prose.prefill == "gemv" && prose.product->find("pf_wmma")->value == "0" &&
              prose.mtp_spec.value == "1" && prose.kmax == 3 && prose.adaptive && prose.decode_xch.value == "xfer" &&
              prose.env.at("STRIX_GLM_SPEC_XCH").value == "xfer" && prose.env.at("STRIX_SPEC_ARBITER").value == "1",
          "GLM FAST served prose uses exact prefill arithmetic and the adaptive R1b MTP decode plan");
    const auto verify_profile = [&](const char* profile, const rd::PrefillWork& work, const rd::EnvGet& env, bool on) {
        namespace wmma = strix::glm::pf::wmma_x;
        const std::vector<std::string> args{"--world", "2", "--profile", profile};
        const auto cli_args = rd::scan(rd::serve_request_args(args, true));
        const auto cli = rd::resolve(cli_args, env, complete, work);
        const auto serve = rd::resolve_serve(args, true, env, complete, work);
        for (const auto* lever : {"pf_wmma", "mla_wmma", "kda_wmma", "attn_wmma"}) {
            const auto* a = cli.product->find(lever);
            const auto* b = serve.product->find(lever);
            check(a && b && a->value == (on ? "1" : "0") && b->value == a->value,
                  std::string("GLM measured/fallback arithmetic agrees (") + profile + " prompt " +
                      std::to_string(work.prompt) + ", capacity " + std::to_string(work.capacity) +
                      ", rows " + std::to_string(work.rows) + ", lanes " + std::to_string(work.lanes) +
                      ", pair ready " + (work.pair_ready ? "1" : "0") +
                      ", routed scratch " + (work.routed_scratch ? "1" : "0") + ") for " + lever +
                      ": expected " + (on ? "1" : "0") + ", CLI " + (a ? a->value : "missing") +
                      ", serve " + (b ? b->value : "missing"));
        }
        const auto* cli_cell = cli.product->find("pf_wmma");
        const auto* server_cell = serve.product->find("pf_wmma");
        const bool cli_selected = cli_cell && cli_cell->value == "1";
        const bool server_selected = server_cell && server_cell->value == "1";
        const auto* key = "STRIX_GLM_PF_WMMA";
        const auto process_value = [key]() -> std::optional<std::string> {
            if (const char* value = strix::envcfg::lookup_unrecorded(key)) return std::string(value);
            return std::nullopt;
        };
        const auto before = process_value();
        bool cli_scoped = false;
        {
            const wmma::ProfileScope scope(cli_selected);
            cli_scoped = wmma::profile_enabled();
        }
        const auto& server_levers = wmma::request_levers(server_selected);
        {
            const strix::levers::RequestScope scope(server_levers);
            check(wmma::profile_enabled() == on && wmma::profile_enabled() == cli_scoped,
                  "GLM prompt submission sees the same admitted WMMA value");
            check(process_value() == before, "GLM prompt submission leaves the process environment alone");
        }
        check(strix::levers::request_raw(key) == nullptr, "GLM prompt scope restores the worker's request context");
        const auto printed = rd::print(cli);
        const bool fast_row = printed.find(" fast=1 applies x1.370 noise 0.100 (GLM pair 8K FAST bundle") != std::string::npos;
        check(fast_row == (on && work.prompt >= 2049 && work.prompt <= 8192),  // TURBO nests the FAST cell in the band
              std::string("GLM FAST band row named in the route line (") + profile + " prompt " + std::to_string(work.prompt) + ")");
        const bool short_row = printed.find("(GLM pair 1K-2K FAST bundle") != std::string::npos;
        check(short_row == (on && work.prompt >= 1024 && work.prompt <= 2048),  // the short band row, 1,024..2,048
              std::string("GLM short FAST band row named in the route line (") + profile + " prompt " + std::to_string(work.prompt) + ")");
        gate("glm", values(sp::from_lines(printed)), values(sp::from_lines(rd::print(serve))), allowed);
        gate("glm+measured-receipt", {{"profile", cli.product->json()}}, {{"profile", serve.product->json()}}, {});
    };
    const auto verify = [&](const rd::PrefillWork& work, const rd::EnvGet& env, bool on) {
        verify_profile("turbo", work, env, on);
    };
    verify({true, 8108, 36864, 8192, 1, 64}, none, true);
    verify({true, 31258, 36864, 8192, 1, 64}, none, true);
    verify({false, 8108, 36864, 8192, 1, 64}, none, false);
    verify({true, 4096, 36864, 8192, 1, 64}, none, true);    // FAST band
    verify({true, 8109, 36864, 8192, 1, 64}, none, true);    // FAST band
    verify({true, 2048, 36864, 8192, 1, 64}, none, true);    // short FAST band (1,024..2,048)
    verify({true, 1023, 36864, 8192, 1, 64}, none, false);
    verify({true, 8193, 36864, 8192, 1, 64}, none, false);
    verify({true, 31258, 32768, 8192, 1, 64}, none, false);  // literal TURBO key: capacity
    verify({true, 31259, 36864, 8192, 1, 64}, none, false);
    verify({true, 8108, 36864, 4096, 1, 64}, none, false);
    verify({true, 8108, 36864, 8192, 2, 64}, none, false);
    verify({true, 8108, 36864, 8192, 1, 64}, [](const char* key) -> const char* {
        return std::string_view(key) == "STRIX_GLM_PF_KDA_WMMA" ? "0" : nullptr;
    }, false);
    verify({true, 8108, 36864, 8192, 1, 64}, [](const char* key) -> const char* {
        return std::string_view(key) == "STRIX_GLM_PF_ATTN_WMMA_T" ? "32" : nullptr;
    }, false);
    // The record's FAST lower edge is 2,049 tokens. Each arithmetic
    // override invalidates the qualified bundle, on both entry points.
    for (const auto* key : {"STRIX_GLM_PF_WMMA", "STRIX_GLM_PF_MLA_WMMA",
                            "STRIX_GLM_PF_KDA_WMMA", "STRIX_GLM_PF_ATTN_WMMA",
                            "STRIX_GLM_PF_WMMA_SHARED128", "STRIX_GLM_PF_MLA_GEMM_HEADS",
                            "STRIX_GLM_PF_MLA_QT16"}) {
        const rd::EnvGet off = [key](const char* name) -> const char* {
            return std::string_view(name) == key ? "0" : nullptr;
        };
        for (const auto prompt : {2049ULL, 8192ULL})
            verify_profile("fast", {true, prompt, 36864, 8192, 1, 64}, off, false);
    }
    // FAST: the band row alone decides the prompt (capacity and generated are not keys of a band receipt).
    for (const std::uint64_t prompt : {1024ULL, 2048ULL, 2049ULL, 4096ULL, 8108ULL, 8192ULL})
        for (const std::uint64_t capacity : {16384ULL, 36864ULL})
            verify_profile("fast", {true, prompt, capacity, 8192, 1, 512}, none, true);
    for (const std::uint64_t prompt : {1ULL, 128ULL, 512ULL, 1023ULL, 8193ULL, 31258ULL})  // 32K stays TURBO
        verify_profile("fast", {true, prompt, 36864, 8192, 1, 64}, none, false);
    verify_profile("fast", {false, 8192, 36864, 8192, 1, 64}, none, false);  // pair not voted ready
    verify_profile("fast", {true, 8192, 36864, 4096, 1, 64}, none, false);   // unmeasured chunk
    // Historical short and 8K bands cover the measured chunk only, even when a caller constructs PrefillWork directly.
    for (const char* profile : {"fast", "turbo"})
        for (const unsigned rows : {1024U, 4096U, 16384U})
            for (const std::uint64_t prompt : {2048ULL, 8192ULL})
                verify_profile(profile, {true, prompt, 36864, rows, 1, 64}, none, false);
    verify_profile("fast", {true, 8192, 36864, 8192, 2, 64}, none, false);   // two lanes
    verify_profile("fast", {true, 8192, 36864, 8192, 1, 64}, [](const char* key) -> const char* {
        return std::string_view(key) == "STRIX_GLM_PF_WMMA" ? "0" : nullptr;
    }, false);                                                                 // explicit off wins
    for (const char* profile : {"exact", "quality"})
        verify_profile(profile, {true, 8192, 36864, 8192, 1, 64}, none, false);
    // Exercise the live entry points' work construction. A fresh served prompt
    // has one active lane even when the server holds a multi-slot arena.
    const std::vector<std::string> c1_args{"--world", "2", "--profile", "fast"};
    const auto c1_rank = rd::scan(rd::serve_request_args(c1_args, true));
    const auto c1_server = rd::scan(rd::serve_request_args({"--world", "2", "--profile", "fast", "--slots", "8"}, true));
    const auto c1_cli_config = rd::resolve(c1_rank, none, complete);
    const auto c1_serve_config = rd::resolve(c1_server, none, complete);
    const auto cli_prompt = rd::single_lane_prefill(true, 8192, 16384, 8192, 64);
    const auto serve_prompt = rd::serve_prefill_work(true, true, 8192, 16384, 8192, 64, true);
    check(rd::select_prefill_wmma(c1_rank, c1_cli_config, none, cli_prompt) &&
          rd::select_prefill_wmma(c1_server, c1_serve_config, none, serve_prompt),
          "GLM live FAST selection matches for one CLI request and a fresh served request in an eight-slot arena");
    for (const auto& declined : {rd::serve_prefill_work(false, true, 8192, 16384, 8192, 64, true),
                                 rd::serve_prefill_work(true, false, 8192, 16384, 8192, 64, true),
                                 rd::serve_prefill_work(true, true, 8192, 16384, 4096, 64, true)})
        check(!rd::select_prefill_wmma(c1_server, c1_serve_config, none, declined),
              "GLM serve declines the live FAST row without pair agreement, a fresh whole prompt and its measured chunk");
    // USB4 layout 2bq through the host route: CLI and serve resolve the same FAST band row on its own execution key.
    check(rd::select_prefill_wmma(c1_rank, c1_cli_config, none, rd::single_lane_prefill(true, 8192, 16384, 8192, 64, true, "usb4-host-2x1x40")) &&
          rd::select_prefill_wmma(c1_server, c1_serve_config, none, rd::serve_prefill_work(true, true, 8192, 16384, 8192, 64, true, "usb4-host-2x1x40")),
          "GLM FAST band row: CLI == serve on the measured 2bq host layout");
    const auto c1_turbo = rd::scan(rd::serve_request_args({"--world", "2", "--profile", "turbo"}, true));
    const auto c1_turbo_config = rd::resolve(c1_turbo, none, complete);
    check(!rd::select_prefill_wmma(c1_turbo, c1_turbo_config, none,
              rd::serve_prefill_work(true, true, 31258, 36864, 8192, 64, true)),
          "GLM serve does not select the CLI-only 32K TURBO receipt");
    // Plain-only (--mtp-spec 0): CLI and serve match inside the FAST band and both decline the literal MTP 32K receipt.
    const auto c1_plain_rank = rd::scan(rd::serve_request_args({"--world", "2", "--profile", "turbo", "--mtp-spec", "0"}, true));
    const auto c1_plain_cli = rd::resolve(c1_plain_rank, none, complete);
    const auto c1_plain_srv = rd::scan(rd::serve_request_args({"--world", "2", "--profile", "turbo", "--mtp-spec", "0"}, true));
    const auto c1_plain_serve = rd::resolve(c1_plain_srv, none, complete);
    check(rd::cli_measured_prefill_admitted(true, true, c1_cli_config, true, true, true) &&
          rd::cli_measured_prefill_admitted(true, false, c1_plain_cli, true, true, true) &&
          !rd::cli_measured_prefill_admitted(true, false, c1_cli_config, true, true, true),
          "CLI admission accepts MTP and plain-only states, and declines a post-resolve MTP fallback");
    check(rd::select_prefill_wmma(c1_plain_rank, c1_plain_cli, none, cli_prompt) &&
          rd::select_prefill_wmma(c1_plain_srv, c1_plain_serve, none, serve_prompt),
          "GLM plain-only TURBO selection matches between CLI and serve inside the FAST band");
    check(!rd::select_prefill_wmma(c1_plain_rank, c1_plain_cli, none,
              rd::single_lane_prefill(true, 31258, 36864, 8192, 64)) &&
          !rd::select_prefill_wmma(c1_plain_srv, c1_plain_serve, none,
              rd::serve_prefill_work(true, true, 31258, 36864, 8192, 64, true)),
          "GLM plain-only TURBO declines the literal MTP 32K receipt on both CLI and serve");
    // The served prompt gate is the FAST band row's own upper edge (data), not a literal: today 8,192.
    static_assert(rd::kPrefillBandMaxPrompt == 8192, "GLM FAST pf_wmma band edge (gate v2 windows of 8,192 tokens)");
    const auto at_edge = rd::serve_prefill_work(true, true, rd::kPrefillBandMaxPrompt, 36864, 8192, 64, true);
    const auto above_edge = rd::serve_prefill_work(true, true, rd::kPrefillBandMaxPrompt + 1, 36864, 8192, 64, true);
    check(at_edge.pair_ready && !at_edge.promotion_only && above_edge.pair_ready && above_edge.promotion_only &&
              rd::select_prefill_wmma(c1_server, c1_serve_config, none, at_edge) &&
              !rd::select_prefill_wmma(c1_server, c1_serve_config, none, above_edge),
          "GLM serve without a promotion scope uses the measured FAST band edge");
    const strix::profile::PromotionScope long_scope{
        "gfx1151|AMD Radeon 8060S Graphics|cu40|mem137438953472|clk2900000|hip70000000|drv70000000",
        std::string(64, 'a'), "serve", 2};
    const auto long_prompt = rd::serve_prefill_work(true, true, 31258, 36864, 8192, 64, true,
                                                    rd::kMeasuredPrefillLayouts[0], long_scope);
    const auto scoped_product = rd::resolve_product(c1_turbo, none, false, long_prompt);
    const auto* scoped_cell = scoped_product->find("pf_wmma");
    check(long_prompt.pair_ready && scoped_cell->ladder_reference.empty() &&
          scoped_cell->promotion_reference.find("|route=serve|ranks=2") != std::string::npos &&
          !rd::select_prefill_wmma(c1_turbo, c1_turbo_config, none, long_prompt),
          "GLM served 32K captures its own promotion key without admitting the old CLI literal");
    const auto promoted_rows = [&] {
        auto row = rd::product_ladder_rows[0];
        row.promotion = "fixture-serve-32k";
        row.receipt = row.promotion;
        row.band_evidence = {{31258}, {31258}, "fixture quality evidence"};
        row.identity = "v1";
        row.band_bound = true;
        row.over = scoped_cell->promotion_reference;
        return std::array{rd::product_ladder_rows[1], rd::product_ladder_rows[2], row};
    }();
    namespace p = strix::profile;
    auto promoted_engine = rd::product_profile_engine;
    promoted_engine.ladder = promoted_rows;
    // The promotion key spells the capacity `context=request`: the row sealed from the 36,864-position capture
    // decides the same prompt in any slot that holds it.
    const auto promoted_at = [&](std::uint64_t capacity) {
        auto run = long_prompt;
        run.capacity = capacity;
        auto promoted_inputs = c1_turbo.product;
        promoted_inputs.env = none;
        const auto promoted_execution = rd::prefill_promotion_execution(run, rd::kTurboPrefillSettings);
        promoted_inputs.regime = {p::Phase::prefill, 31258, 1, rd::kTurboPrefillDevice};
        promoted_inputs.regime.promotion_execution = promoted_execution;
        return promoted_execution.find(" context=request ") != std::string::npos &&
            p::resolve(promoted_engine, promoted_inputs).find("pf_wmma")->value == "1";
    };
    check(promoted_at(36864) && promoted_at(65536) && promoted_at(200000),
          "GLM served key admits a matching sealed row through the shared ladder at any capacity");
    // Provisional long band (kLongPrefill*): --allow-pending opens the bundle per prompt as the unqualified benchmark
    // arm (the FAST cell; TURBO nests it) on both entry points, whatever the slot capacity; without it the exact cores run.
    for (const char* profile : {"fast", "turbo"})
    for (const std::uint64_t prompt : {8193ULL, 16384ULL, 32768ULL, 65536ULL, 131072ULL})
        for (const std::uint64_t capacity : {135168ULL, 200000ULL}) {
            const auto pending_request = rd::scan(rd::serve_request_args({"--world", "2", "--profile", profile, "--allow-pending"}, true));
            const auto pending_config = rd::resolve(pending_request, none, complete);
            const auto cli_work = rd::single_lane_prefill(true, prompt, capacity, 8192, 64);
            const auto serve_work = rd::serve_prefill_work(true, true, prompt, capacity, 8192, 64, true);
            const auto cli_cell = rd::resolve_product(pending_request, none, false, cli_work);
            const auto serve_cell = rd::resolve_product(pending_request, none, false, serve_work);
            check(rd::select_prefill_wmma(pending_request, pending_config, none, cli_work) &&
                      rd::select_prefill_wmma(pending_request, pending_config, none, serve_work) &&
                      cli_cell->find("pf_wmma")->status == p::Status::unqualified &&
                      serve_cell->find("pf_wmma")->status == p::Status::unqualified,
                  std::string("GLM provisional long band: CLI == serve under --allow-pending (") + profile + " prompt " +
                      std::to_string(prompt) + ", capacity " + std::to_string(capacity) + ")");
            check(!rd::select_prefill_wmma(c1_rank, c1_cli_config, none, cli_work) &&
                      !rd::select_prefill_wmma(c1_server, c1_serve_config, none, serve_work) &&
                      !rd::select_prefill_wmma(pending_request, pending_config, none,
                                               rd::serve_prefill_work(true, false, prompt, capacity, 8192, 64, true)),
                  "GLM provisional long band stays on the exact cores without --allow-pending and for a continuation");
        }
    const auto continuation = rd::serve_prefill_work(true, false, 31258, 36864, 8192, 64, true,
                                                     rd::kMeasuredPrefillLayouts[0], long_scope);
    check(!continuation.pair_ready && !rd::select_prefill_wmma(c1_turbo, c1_turbo_config, none, continuation),
          "GLM served scope does not make a continuation eligible for whole-prompt prefill");
    // The pair vote probes 8K at the admitted chunk before the HTTP request is
    // known. A smaller arena must not disable later long or wider benchmark runs.
    for (const char* profile : {"fast", "turbo"}) {
        const auto shape_request = rd::scan(rd::serve_request_args({"--world","2","--profile",profile,"--allow-pending"},true));
        const auto config = rd::resolve(shape_request,none,complete);
        for (const auto chunk : {512U,4096U,8192U}) {
            const auto probe = rd::serve_prefill_work(true,true,rd::kPrefillProbePrompt,65536,chunk,64,true);
            const bool ready = rd::select_prefill_wmma(shape_request,config,none,probe);
            for (const auto length : {16384U,32768U}) for (const auto lanes : {1U,2U,8U}) {
                const auto served = rd::serve_prefill_work(ready,true,length,65536,chunk,64,true,
                                                            rd::kMeasuredPrefillLayouts[0],{},lanes);
                const rd::PrefillWork rank{ready,length,65536,chunk,lanes,64,true};
                check(rd::select_prefill_wmma(shape_request,config,none,served) &&
                          rd::select_prefill_wmma(shape_request,config,none,rank) &&
                          rd::resolve_product(shape_request,none,false,served)->find("pf_wmma")->status == p::Status::unqualified,
                      "GLM CLI and HTTP admit the same unqualified benchmark shape after the startup vote");
            }
        }
    }
    // Scratch storage (full arena vs routed) is spelled in the execution key: the band row binds either (the gate and
    // the FAST timing ran on the full arena), the TURBO literal key names routed scratch only.
    verify_profile("fast", {true, 8192, 8448, 8192, 1, 64, false}, none, true);
    verify_profile("turbo", {true, 8192, 8448, 8192, 1, 64, false}, none, true);
    verify_profile("turbo", {true, 31258, 36864, 8192, 1, 64, false}, none, false);
    // Sampled MTP (row serve_sampled_mtp): both entry points resolve and admit it in rd::resolve, so the same request
    // gives the same route, the same receipt line and the same refusals (the command line reports it inapplicable).
    for (const char* profile : {"exact", "fast", "turbo", "quality"})
    for (const char* route : {"0", "coupled", "rejection"}) {
        const rd::EnvGet env = [route](const char* k) -> const char* {
            return std::string(k) == "STRIX_GLM_SERVE_SAMPLED_MTP" ? route : nullptr;
        };
        auto profile_request = request;
        profile_request.insert(profile_request.end(), {"--profile", profile});
        auto cli_args = profile_request;
        cli_args.insert(cli_args.end(), {"--decode", "64"});
        std::string cli_error, server_error;
        std::optional<rd::Effective> cli, server;
        try { cli = rd::resolve(rd::scan(cli_args), env); } catch (const std::invalid_argument& e) { cli_error = e.what(); }
        try { server = rd::resolve_serve(profile_request, true, env); } catch (const std::invalid_argument& e) { server_error = e.what(); }
        const bool admitted = std::string(route) != "rejection" || std::string(profile) == "fast" || std::string(profile) == "turbo";
        check(cli_error == server_error && admitted == cli_error.empty(), "GLM sampled MTP: same admission on CLI and server");
        if (!cli || !server) continue;
        // The receipt line is what both entry points print (and the server hashes into its hello); read it back.
        const auto receipt = [](const rd::Effective& e) {
            const auto s = rd::print(e);
            const auto at = s.find("effective serve-sampled-mtp=");
            return at == std::string::npos ? std::string() : s.substr(at, s.find('\n', at) - at);
        };
        const std::string want = std::string("effective serve-sampled-mtp=") + (std::string(route) == "0" ? "off" : route) + " (";
        check(receipt(*cli) == receipt(*server) && receipt(*server).rfind(want, 0) == 0 &&
              receipt(*cli).find("inapplicable") != std::string::npos,
              "GLM sampled MTP: same resolved route on CLI and server, in the receipt");
        gate("glm", values(sp::from_lines(rd::print(*cli))), values(sp::from_lines(rd::print(*server))), allowed);
    }
}
#endif

#if defined(STRIX_PARITY_MINIMAX)
// MiniMax: strix-minimax-rank and strix-minimax-serve call defaults::print_or_apply(app, ...) = parse_cli + effective_config.
void minimax() {
    namespace md = strix::minimax::defaults;
    const md::Lookup none = [](const char*) -> const char* { return nullptr; };
    const auto cli = sp::from_lines(md::effective_config(md::parse_cli("rank", {}), none));
    const auto server = sp::from_lines(md::effective_config(md::parse_cli("serve", {}), none));
    static constexpr sp::Allowed allowed[] = {
        {"app", "the entry point's own name", "effective_config receipt label, not an execution value"},
        {"session_reason", "explanation of the session_cache row (quotes the app and transport names)", "effective_config explanation only"},
        // Both entry points default to the host exchange (usb4-auto); on it the server admits its session cache across
        // requests (serve/usb4-auto is the gated session route), which a one-shot CLI run does not have.
        {"session_cache", "server session cache across requests on the gated host route; one-shot CLI keeps no session",
         "tools/minimax/session_cache_gate.sh on serve/usb4-auto: automatic and explicit ON output == OFF output"},
        {"serve.*", "scheduler / speculation policy between concurrent requests; no CLI counterpart"},
        // One host-path table (mm_defaults host_defaults()), two columns:
        {"host.STRIX_DIST_USB4_TIMEOUT_MS", "transport only: a request fails within a minute when the peer is gone"},
        {"host.STRIX_DIST_WAIT_TIMEOUT_MS", "transport only: a request fails within a minute when the peer is gone"},
        {"host.STRIX_DIST_USB4_TIMEOUT_MS.serving_reason", "the reason line exists on the server only"},
        {"host.STRIX_DIST_WAIT_TIMEOUT_MS.serving_reason", "the reason line exists on the server only"},
        // EXCEPTION for the user: exact prefill MoE table ring (1K -0.5 %), qualified with one engine owner only.
        {"host.STRIX_MM_PF_TABLE_RING", "not qualified with several sessions sharing the engine"},
        {"host.STRIX_MM_PF_TABLE_RING.serving_reason", "the reason line exists on the server only"},
    };
    gate("minimax", cli, server, allowed);
    // MSA mode 10 is the current qualified exact default. The earlier
    // receipt modes are still individually selectable.
    static constexpr RecordSwitch exact_pair[] = {
        {"STRIX_MM_INDEX_CONC", "1", "0"},
        {"STRIX_MMX_CRC", "deferred", "1"},
        {"STRIX_MM_XB_WAIT", "1", "0"},
        {"STRIX_MM_XB_INPLACE", "1", "0"},
        {"STRIX_MM_XB_PUBLISH", "1", "0"},
        {"STRIX_MM_XB_POSTILP", "2", "0"},
        {"STRIX_MM_XB_WARM", "8", "0"},
        {"STRIX_MM_XB_WARM_O", "8", "0"},
        {"STRIX_MMX_MOE_TIGHT_GRID", "1", "0"},
        {"STRIX_MMX_MOE_PIPE", "2", "0"},
        {"STRIX_MMX_LINEAR_V11", "1", "0"},
        {"STRIX_MM_MARKOV", "cand", "full"},
        {"STRIX_MM_MARKOV_C", "4096", "1024"},
        {"STRIX_MM_MARKOV_H", "8192", "2048"},
        {"STRIX_MM_MARKOV_TOPC", "v2", "v1"},
        {"STRIX_MM_PF_MSA_BATCH", "1", "0"},
        {"STRIX_MM_PF_ATTEND4", "1", "0"},
        {"STRIX_MM_PF_ROUTER_BATCH", "1", "0"},
        {"STRIX_MMX_PREFILL_MTFIT", "1", "0"},
        {"STRIX_MM_PF_MSA_REWORK", "10", "8"},
        {"STRIX_MM_PF_MSA_REWORK", "10", "7"},
        {"STRIX_MM_PF_MSA_REWORK", "10", "6"},
        {"STRIX_MM_PF_MSA_REWORK", "10", "5"},
        {"STRIX_MM_PF_MSA_REWORK", "10", "3"},
        {"STRIX_MM_PF_MSA_REWORK", "10", "0"},
        {"STRIX_MMX_PREFILL_PIPE_TAIL", "1", "0"},
        {"STRIX_MMX_PREFILL_GATHER_TOK", "1", "0"},
        {"STRIX_MM_PF_DENSE_QKV", "1", "0"},
        {"STRIX_MM_PF_ROUTER_ROWS", "32", "8"},
        {"STRIX_MM_PF_ROUTER_ROWS", "32", "4"},
        {"STRIX_MM_PF_MSA_SCRATCH_MB", "1152", "512"},
        {"STRIX_MM_PF_DENSE_O", "1", "0"},
        {"STRIX_MMX_MOE_GU_INTERLEAVE", "1", "0"},
        {"STRIX_MMX_MOE_SINGLE", "1", "0"},
        {"STRIX_MM_PF_IDX_TILE", "1", "0"},
        {"STRIX_MM_PF_IDX_ROWS", "64", "32"},
        {"STRIX_MM_PF_TX_UNCACHED", "1", "0"},
        {"STRIX_DIST_CRC_PARALLEL", "1", "0"},
        {"STRIX_DIST_HOST_CRC_OVERLAP", "1", "0"},
        {"STRIX_DIST_HOST_CHUNK_BYTES", "1048576", "0"},
        {"STRIX_MM_PF_ASYNC_START", "1", "0"},
        {"STRIX_MM_PF_LATE_SRC_FENCE", "1", "0"},
    };
    for (const auto* tier : {"exact", "fast", "turbo"}) {
        const auto rank_args = md::parse_cli("rank", {});
        const auto serve_args = md::parse_cli("serve", {});
        record_switches(std::string("MiniMax pair ") + tier, exact_pair,
            [&](const char* key, const md::Lookup& input) {
                const md::Lookup env = [&](const char* name) -> const char* {
                    return std::string_view(name) == md::kProductProfileEnv ? tier : input(name);
                };
                const auto rank = sp::from_lines(md::effective_config(rank_args, env));
                const auto serve = sp::from_lines(md::effective_config(serve_args, env));
                return std::pair{rank.at(key), serve.at(key)};
            });
    }
    const auto packed = strix::moe_core::packed_decode_enabled;
    check(packed(nullptr) && packed("0x1") && !packed("0") && !packed("4"),
          "MiniMax pair packed MoE defaults on and bit 0 alone controls it");
    static constexpr RecordSwitch exchange[] = {{"STRIX_MM_XFER", "on", "load"},
                                                   {"STRIX_MM_XFER", "on", "off"}};
    record_switches("MiniMax pair decode exchange", exchange, [&](const char*, const md::Lookup& env) {
        const auto rank = sp::from_lines(md::effective_config(md::parse_cli("rank", {}), env));
        const auto serve = sp::from_lines(md::effective_config(md::parse_cli("serve", {}), env));
        return std::pair{rank.at("decode_exchange"), serve.at("decode_exchange")};
    });
    check(cli.at("transport") == "usb4-auto" && server.at("transport") == "usb4-auto",
          "MiniMax pair defaults to the recorded USB4 host route");
    const md::Lookup ring_off = [](const char* name) -> const char* {
        return std::string_view(name) == "STRIX_MM_PF_TABLE_RING" ? "0" : nullptr;
    };
    check(cli.at("host.STRIX_MM_PF_TABLE_RING") == "1" && server.at("host.STRIX_MM_PF_TABLE_RING") == "unset" &&
          sp::from_lines(md::effective_config(md::parse_cli("rank", {}), ring_off)).at("host.STRIX_MM_PF_TABLE_RING") == "0",
          "MiniMax pair uses the qualified table ring only in rank and its switch disables it");

    static constexpr RecordSwitch serving[] = {
        {"STRIX_MM_LOOKUP", "1", "0"},
        {"STRIX_MM_SERVE_DSPARK", "auto", "0"},
        {"STRIX_MM_SERVE_SCHED", "interleave", "off"},
        {"STRIX_MM_SERVE_SERVICE_MS", "250", "0"},
        {"STRIX_MM_SERVE_SHORT_FIRST", "1", "0"},
        {"STRIX_MM_SERVE_NEST", "1", "0"},
    };
    for (const auto& control : serving) {
        const md::Lookup env = [&](const char* name) -> const char* {
            return std::string_view(name) == control.name ? control.alternative : nullptr;
        };
        const auto overridden = sp::from_lines(md::effective_config(md::parse_cli("serve", {}), env));
        check(server.at(control.name) == control.default_value && overridden.at(control.name) == control.alternative,
              std::string("MiniMax serving-only switch ") + control.name);
    }

    check(cli.at("transport_capabilities") == "127" && server.at("transport_capabilities") == "127",
          "MiniMax rank and serve default to the shared negotiated USB4 capability mask");
    for (const auto* setting : {"none", "", "0"}) {
        const md::Lookup caps_off = [setting](const char* key) -> const char* {
            return std::string_view(key) == "STRIX_MM_USB4_CAPS" ? setting : nullptr;
        };
        check(md::transport_capabilities("usb4-auto", caps_off) == 0U,
              "MiniMax USB4 capabilities retain explicit opt-outs");
    }
    for (const auto* key : {"STRIX_MM_BASELINE", "STRIX_BASELINE"}) {
        const md::Lookup baseline_caps = [key](const char* name) -> const char* {
            return std::string_view(name) == key ? "1" : nullptr;
        };
        check(md::transport_capabilities("usb4-auto", baseline_caps) == 0U,
              "MiniMax baseline restores the capability-free pairing");
    }
    const md::Lookup caps = [](const char* key) -> const char* {
        return std::string_view(key) == "STRIX_MM_USB4_CAPS" ? "streams,joint" : nullptr;
    };
    for (const auto* transport : {"usb4-auto", "usb4gpu", "usb4-gpu"}) {
        const auto c = sp::from_lines(md::effective_config(md::parse_cli("rank", {"model", "0", transport, "out"}), caps));
        const auto s = sp::from_lines(md::effective_config(md::parse_cli("serve", {"model", "--transport", transport}), caps));
        check(c.at("transport_capabilities") == "3" && s.at("transport_capabilities") == "3",
              "MiniMax rank and serve publish the same explicit USB4 capability mask");
    }
    for (const auto* transport : {"usb4:/dev/stream", "tcp-listen:3000"}) {
        bool refused = false;
        try { (void)md::transport_capabilities(transport, caps); }
        catch (const std::invalid_argument&) { refused = true; }
        check(refused, "MiniMax capabilities require a transport with startup capability agreement");
    }
    // FAST prefill profile rows (mm_profile_table.hpp): every row is printed by both entry points and resolves the
    // same with the bundle on, with an explicit OFF beating it, and on the FAST_I4 format (member not selected); the
    // same through the product word alone (STRIX_MM_PRODUCT_PROFILE=fast, as print_or_apply exports '--profile fast').
    const std::string word = md::kProductProfileEnv;
    for (const auto& keys : {std::map<std::string, std::string>{{word, "fast"}},
                             std::map<std::string, std::string>{{word, "fast"}, {"STRIX_MM_FAST_PREFILL", "0"}},
                             std::map<std::string, std::string>{{word, "fast"}, {"STRIX_MMX_MODEL_FORMAT", "fast_i4"}}}) {
        const md::Lookup env = [&keys](const char* k) -> const char* {
            const auto it = keys.find(k);
            return it == keys.end() ? nullptr : it->second.c_str();
        };
        const auto c = sp::from_lines(md::effective_config(md::parse_cli("rank", {}), env));
        const auto s = sp::from_lines(md::effective_config(md::parse_cli("serve", {}), env));
        const auto levers = [](const sp::Config& config) {
            lv::LeverSet set;
            for (const auto& [key, value] : config)
                if (key.starts_with("STRIX_")) set.set(key, value);
            return set;
        };
        gate_request_levers("minimax", levers(c), levers(s));
        const bool selected = keys.size() == 1U;
        const auto profile_line = [](const auto& lines) {
            const auto it = lines.find("prefill.fast_profile");
            return it == lines.end() ? std::string("absent") : it->second;
        };
        check(profile_line(c) == (selected ? "mm-fast-pf-v2" : "off") && profile_line(s) == profile_line(c),
              "minimax: --profile fast word: prefill.fast_profile=" + profile_line(c) + " (rank) / " + profile_line(s) + " (serve)");
        gate("minimax+word", c, s, allowed);
    }
    for (const auto& keys : {std::map<std::string, std::string>{{"STRIX_MM_FAST_PREFILL", "1"}},
                             std::map<std::string, std::string>{{"STRIX_MM_FAST_PREFILL", "1"}, {"STRIX_MM_PF_MSA_FLASH", "0"}},
                             std::map<std::string, std::string>{{"STRIX_MM_FAST_PREFILL", "1"}, {"STRIX_MMX_MODEL_FORMAT", "fast_i4"}},
                             std::map<std::string, std::string>{{"STRIX_MM_PF_MSA_FLASH", "2"}, {"STRIX_MM_PF_MSA_FLASH_LAYERS", "50-59"}}}) {
        const md::Lookup env = [&keys](const char* k) -> const char* {
            const auto it = keys.find(k);
            return it == keys.end() ? nullptr : it->second.c_str();
        };
        const auto c = sp::from_lines(md::effective_config(md::parse_cli("rank", {}), env));
        const auto s = sp::from_lines(md::effective_config(md::parse_cli("serve", {}), env));
        for (const auto& row : md::profile_table)
            check(c.count(std::string(row.env)) == 1 && s.count(std::string(row.env)) == 1,
                  "minimax: profile row " + std::string(row.env) + " printed by both entry points");
        for (const char* k : {"prefill.fast_profile", "prefill.fast_policies", "prefill.identity", "profile_fingerprint"})
            check(c.count(k) == 1 && s.count(k) == 1, std::string("minimax: ") + k + " printed by both entry points");
        gate("minimax+fast", c, s, allowed);
    }
    for (const auto* tier : {"exact", "fast", "turbo"}) {
        const md::Lookup env = [tier](const char* key) -> const char* {
            const std::string_view name(key);
            if (name == md::kProductProfileEnv) return tier;
            if (name == "STRIX_MM_PF_TABLE_RING") return "0";
            return nullptr;
        };
        for (const auto* transport : {"usb4-auto", "usb4gpu"}) {
            const auto profile_config = [&](const md::Cli& args) {
                const auto all = sp::from_lines(md::effective_config(args, env));
                sp::Config levers{{"transport", all.at("transport")},
                                  {"host.STRIX_MM_PF_TABLE_RING", all.at("host.STRIX_MM_PF_TABLE_RING")},
                                  {"profile_fingerprint", all.at("profile_fingerprint")}};
                for (const auto& row : md::profile_table)
                    levers.emplace(row.env, all.at(std::string(row.env)));
                for (const auto& [key, value] : all)
                    if (key.starts_with("prefill.") || key.starts_with("profile.")) levers.emplace(key, value);
                return levers;
            };
            const auto rank = profile_config(md::parse_cli("rank", {"model", "0", transport, "output"}));
            const auto serve = profile_config(md::parse_cli("serve", {"model", "--transport", transport}));
            check(serve.at("transport") == transport && serve.at("host.STRIX_MM_PF_TABLE_RING") == "0",
                  "MiniMax explicit transport and ring settings reach serving");
            gate(std::string("minimax+explicit+") + tier + '+' + transport, rank, serve, {});
        }
    }
}
#endif

#if defined(STRIX_PARITY_DS41)
// DeepSeek41 pair: every app calls pair_defaults::resolve(App, ...) (Effective in the process).
void ds41() {
    namespace pd = strix::deepseek41::pair_defaults;
    const std::string model = "/md/ds41.gguf";
    const std::set<std::string> files{model}, dirs{"/md"};
    pd::Probe probe;
    probe.available_memory = [] { return std::uint64_t{64} << 30U; };
    probe.writable_space = [](const std::string&) { return std::uint64_t{512} << 30U; };
    probe.file = [&](const std::string& f) { return files.count(f) != 0; };
    probe.dir = [&](const std::string& d) { return dirs.count(d) != 0; };
    probe.list = [](const std::string&) { return std::vector<std::string>{}; };
    // These launch selections are read by both DeepSeek decode forwards.
    // Bump the same environment generation used for resident run switches.
    namespace decode = strix::ds41;
    const auto check_reader = [](const char* key, auto&& arm) {
        const char* raw = std::getenv(key);
        const auto saved = raw ? std::optional<std::string>(raw) : std::nullopt;
        const auto set = [key](const std::optional<std::string>& value) {
            strix::env_arms::set_env(key, value);
            strix::lever_environment_changed();
        };
        set(std::nullopt);
        arm(set);
        set(saved);
    };
    for (const auto& [key, enabled] : std::initializer_list<std::pair<const char*, bool (*)()>>{
             {"STRIX_DS41_TOUCH_BATCH", decode::touch_batch},
             {"STRIX_DS41_TRELLIS_ROW_VIEWS", decode::trellis_row_views},
             {"STRIX_DS41_NORM_ILP", decode::norm_ilp},
             {"STRIX_DS41_R1FUSE_ROUTES", decode::r1fuse_routes},
             {"STRIX_DS41_COMPRESS_FAST", decode::compress_fast_default},
             {"STRIX_DS41_IDX_CAND_FILTER", decode::idx_cand_filter_default},
             {"STRIX_DS41_IDX_DIRECT", decode::idx_direct_default},
             {"STRIX_DS41_ATTN_SEG_HPW", decode::attn_seg_hpw_default},
             {"STRIX_DS41_ATTN_LDS_SWIZZLE", decode::attn_lds_swizzle_default},
             {"STRIX_DS41_F16_PAIR", decode::f16_pair_default},
             {"STRIX_DS41_ROUTES_FAST", decode::routes_fast_default},
             {"STRIX_DS41_ENGRAM_FROM_LEAD", decode::engram_from_lead_default},
             {"STRIX_DS41_ENGRAM_READY", decode::engram_ready_default},
             {"STRIX_DS41_BATCH_SEGMENTS", decode::batch_segments_default},
             {"STRIX_DS41_PREFILL_O_A8_FUSED", decode::prefill_o_a8_fused_default},
             {"STRIX_DS41_PREFILL_HC_COLLAPSE", decode::prefill_hc_collapse_default},
             {"STRIX_DS41_DEFER_DECODER", decode::defer_decoder_default},
             {"STRIX_DS41_ENGRAM_SPLIT_READ", decode::engram_split_read_default},
             {"STRIX_DS41_ENGRAM_LOOKAHEAD", decode::engram_lookahead_default},
             {"STRIX_DS41_FAST_MOE_ORDER", decode::fast_moe_order_default},
             {"STRIX_DS41_TRELLIS_QAKV_PAIR", decode::trellis_qakv_pair_default},
             {"STRIX_DS41_ENGRAM_PAYLOAD_CACHE", decode::engram_payload_cache_default}}) {
        check_reader(key, [&](const auto& set) {
            check(enabled(), std::string(key) + " record default");
            set("0");
            check(!enabled(), std::string(key) + " explicit off");
        });
    }
    check_reader("STRIX_DS41_ENGRAM_TP", [&](const auto& set) {
        check(decode::engram_tp(1U) && decode::engram_tp(8U) && !decode::engram_tp(9U),
              "DeepSeek Engram TP record covers decode and short verify windows");
        set("r1");
        check(decode::engram_tp(1U) && !decode::engram_tp(2U), "DeepSeek Engram TP r1 restricts the route");
        set("0");
        check(!decode::engram_tp(1U) && !decode::engram_tp(8U), "DeepSeek Engram TP explicit off");
    });
    check(decode::prefetch_bytes(nullptr, decode::PrefetchPath::decode) == (2U << 20U) && decode::prefetch_bytes("0", decode::PrefetchPath::decode) == 0U,
          "DeepSeek single-row decode prefetch uses its recorded 2 MiB or explicit off");
    check(decode::prefetch_bytes(nullptr, decode::PrefetchPath::batch) == (24U << 20U) && decode::prefetch_bytes("0", decode::PrefetchPath::batch) == 0U,
          "DeepSeek batch decode prefetch uses its recorded 24 MiB or explicit off");
    check(decode::decode_attention_lean(nullptr) == 3U && decode::decode_attention_lean("0") == 0U,
          "DeepSeek exact attention selects lean mode 3 or explicit mode 0");
    for (const char* key : {"STRIX_DS41_LATE_HC_LAYERS", "STRIX_DS41_PREFILL_FINAL_KV"}) {
        const auto defaults = decode::exact_layer_switch(key, nullptr);
        const auto off = decode::exact_layer_switch(key, "none");
        const auto selected = decode::exact_layer_switch(key, "0,39");
        check(defaults[0] && defaults[39] && !off[0] && !off[39] &&
              selected[0] && selected[39] && !selected[1], std::string("DeepSeek layer switch ") + key);
    }
    const auto config = [&](pd::App app, const char* profile) {
        const auto r = pd::resolve(app, {model, "--rank", "0", "--transport", "usb4auto", "--profile", profile},
                                   [](const char*) -> const char* { return nullptr; }, probe, pd::Build{true});
        auto c = sp::from_args(std::span<const std::string>(r.args).subspan(1));
        for (const auto& [k, v] : r.set_env) c["env:" + k] = v;
        for (const auto& k : r.unset_env) c["env:" + k] = "<unset>";
        c["session.enabled"] = r.session.enabled ? "1" : "0";
        c["session.disk"] = r.session.disk ? "1" : "0";
        if (r.profile) {
            c["profile"] = std::string(strix::profile::name(r.profile->profile));
            c["profile.fingerprint"] = strix::profile::hex_identity(r.profile->fingerprint());
            c["profile.receipt"] = r.profile->json();
            for (const auto& entry : r.profile->entries)
                if (entry.lever) c["profile." + std::string(entry.lever->name)] = entry.value;
        }
        return c;
    };
    static constexpr sp::Allowed allowed[] = {
        {"arg:--peer-timeout", "serving waits for the peer rank; the CLI starts both ranks together"},
        {"arg:--slots", "request slots exist on the server only"},
        {"arg:--prefill-path", "the server prefills prompts on the device batch path; the CLI's prompt goes through its decode windows"},
        {"arg:--prefill-rows", "row budget of the server's device prefill path (auto)"},
        {"arg:--serve-route", "the HTTP entry point runs the shared cohort scheduler"},
        {"env:STRIX_DS41_BATCH_ROWS16", "the cohort reserves verify rows beside concurrent decode anchors"},
    };
    namespace pr = strix::profile;
    for (const char* profile : {"exact", "fast", "turbo", "quality"})
        gate(std::string("ds41+") + profile, config(pd::App::rank, profile), config(pd::App::serve, profile), allowed);
    const char* marker = pr::environment({}, pr::kPresetEnv);
    const auto previous = marker ? std::optional<std::string>(marker) : std::nullopt;
    for (const char* profile : {"exact", "fast", "turbo"}) {
        const auto native = config(pd::App::rank, profile);
        check(pr::export_environment(pr::kPresetEnv, "1"), "enable DeepSeek model preset marker");
        const auto preset = config(pd::App::serve, profile);
        strix::env_arms::set_env(pr::kPresetEnv, previous);
        gate(std::string("ds41+preset+") + profile, native, preset, allowed);
        check(preset.at("arg:--slots") == "8", "ds41: serve uses the resolved eight slots");
    }
    {
        pd::Probe with_draft = probe;
        with_draft.list = [](const std::string& dir) {
            if (dir != "/md") return std::vector<std::string>{};
            return std::vector<std::string>{"z-DSpark-MXFP4.gguf", "a-DSpark-MXFP4.gguf", "unrelated.gguf"};
        };
        const auto draft_args = [&](pd::App app, bool opt_out, bool explicit_draft = false, const char* profile = "fast") {
            std::vector<std::string> args{model, "--rank", "0", "--transport", "usb4auto", "--profile", profile};
            if (opt_out) args.emplace_back("--no-dspark");
            if (explicit_draft) args.insert(args.end(), {"--dspark", "/md/z-DSpark-MXFP4.gguf"});
            const auto resolved = pd::resolve(app, args, [](const char*) -> const char* { return nullptr; },
                                              with_draft, pd::Build{true});
            auto options = sp::from_args(std::span<const std::string>(resolved.args).subspan(1));
            for (const auto& [key, value] : resolved.set_env) options["env:" + key] = value;
            return options;
        };
        for (const char* profile : {"exact", "fast", "turbo"}) {
            const auto served = draft_args(pd::App::serve, false, false, profile);
            check(served.at("arg:--serve-route") == "auto",
                  "ds41: text serving resolves the route from the live requests without a route flag");
            const auto draft = served.find("arg:--dspark");
            check(draft != served.end() && draft->second == "/md/a-DSpark-MXFP4.gguf",
                  std::string("ds41: cohort discovers the first eligible draft under ") + profile);
            const auto off = draft_args(pd::App::serve, true, false, profile);
            check(!off.contains("arg:--dspark"),
                  std::string("ds41: the cohort opt-out suppresses discovery under ") + profile);
            check(served.at("env:STRIX_DS41_BATCH_ROWS16") == "1" && off.at("env:STRIX_DS41_BATCH_ROWS16") == "1",
                  "ds41: the default cohort has the same 16-row budget with or without DSpark");
        }
        check(!draft_args(pd::App::rank, false).contains("arg:--dspark"),
              "ds41: automatic DSpark discovery applies only to serve");
        const auto explicit_cli = draft_args(pd::App::rank, false, true);
        const auto explicit_server = draft_args(pd::App::serve, false, true);
        const auto draft_option = [](const sp::Config& options) {
            const auto it = options.find("arg:--dspark");
            return sp::Config{{"draft", it == options.end() ? "" : it->second}};
        };
        gate("ds41/explicit-draft", draft_option(explicit_cli), draft_option(explicit_server), {});
        check(draft_option(explicit_server).at("draft") == "/md/z-DSpark-MXFP4.gguf",
              "ds41: explicit draft takes precedence over a discoverable draft");
    }
    namespace ds = strix::deepseek41;
    ds::PrefillOptions measured;
    measured.world = 2;
    measured.max_positions = 8192;
    measured.moe_chunk_rows = 4096;
    measured.row_split = false;
    measured.cone = false;
    measured.quality_head_rows = 64;
    std::uint32_t lanes = 1;
    const auto request = [&](pd::App app, const char* rank, std::uint64_t prompt) {
        const auto startup = pd::resolve(app, {model, "--rank", rank,
            "--transport", app == pd::App::prefill ? "usb4-auto" : "usb4auto", "--profile", "turbo"},
            [](const char*) -> const char* { return nullptr; }, probe, pd::Build{true});
        const auto result = pd::resolve_prefill_profile(*startup.profile, measured, prompt, lanes,
                                                       "gfx1151|AMD Radeon 8060S Graphics|fixture", true).value_or(*startup.profile);
        return std::pair{profile_levers(result), sp::Config{{"d1_prefill", result.find("d1_prefill")->value},
                          {"decoder_replay", result.find("decoder_replay")->value},
                          {"fingerprint", pr::hex_identity(result.fingerprint())}}};
    };
    measured.max_positions = 32768;
    for (const auto prompt : {4095U, 8128U, 8193U, 32768U, 32769U}) {
        const auto [cli_levers, cli] = request(pd::App::prefill, "0", prompt);
        const auto [server_levers, server] = request(pd::App::serve, "1", prompt);
        gate("ds41+prompt+" + std::to_string(prompt), cli, server, {});
        gate_request_levers("ds41+prompt+" + std::to_string(prompt), cli_levers, server_levers);
        const bool banded = prompt >= 4096U && prompt <= 32768U, replay = prompt >= 8128U && prompt <= 8192U;
        check(cli.at("d1_prefill") == (banded ? "1" : "0") && cli.at("decoder_replay") == (replay ? "512" : "0"),
              "ds41: both ranks use D1 inside the measured bands, R512 only in 8,128..8,192");
    }
    // The default server (eight slots, session RAM, no disk tier) sends a fresh whole text prompt to the same device
    // admission as the CLI; the slot count is not a scope. Pieces, image rows and disk tiers keep the previous route.
    check(pd::served_full_prompt(0U, 8128U, 8128U, false, false), "ds41: an eight-slot server enters the CLI admission");
    check(!pd::served_full_prompt(0U, 4096U, 8128U, false, false), "ds41: a cut piece keeps the previous route");
    check(!pd::served_full_prompt(256U, 8128U, 8128U, false, false), "ds41: a continuation keeps the previous route");
    check(!pd::served_full_prompt(0U, 8128U, 8128U, true, false), "ds41: image rows keep the previous route");
    check(!pd::served_full_prompt(0U, 8128U, 8128U, false, true), "ds41: a disk tier keeps the previous route");
    // The live lane count reaches the band rows (max_lanes 1): a pass of two sequences declines on both entries.
    lanes = 2;
    for (const auto prompt : {8128U, 32768U}) {
        const auto [cli_levers, cli] = request(pd::App::prefill, "0", prompt);
        const auto [server_levers, server] = request(pd::App::serve, "1", prompt);
        gate("ds41+lanes2+" + std::to_string(prompt), cli, server, {});
        gate_request_levers("ds41+lanes2+" + std::to_string(prompt), cli_levers, server_levers);
        check(cli.at("d1_prefill") == "0" && cli.at("decoder_replay") == "0", "ds41: two lanes leave the measured bands");
    }
    lanes = 1;

    // The options each entry really builds. The pair CLI (apps/deepseek41_prefill_main.cpp options()): positions =
    // the prompt, no row cap, no drafter seed. The default server (slot_prefill_options): positions = --context, rows =
    // the auto capacity, and DSpark's 128-row seed. Same request -> same D1 / replay cells (the seed rides on the
    // replay: plan_bounded_replay computes the same rows for any seed <= R). The FAST R512 row applies in
    // 8,128..8,192. Seeded server requests outside that range still use D1 with the seed in the exact cone.
    const auto cells = [&](const ds::PrefillOptions& o, const char* rank, std::uint64_t prompt, pd::App app,
                           const char* profile) -> sp::Config {
        const auto startup = pd::resolve(app, {model, "--rank", rank,
            "--transport", app == pd::App::prefill ? "usb4-auto" : "usb4auto", "--profile", profile},
            [](const char*) -> const char* { return nullptr; }, probe, pd::Build{true});
        const auto result = pd::resolve_prefill_profile(*startup.profile, o, prompt, 1U,
                                                       "gfx1151|AMD Radeon 8060S Graphics|fixture", true);
        if (!result) return {{"d1_prefill", "declined"}, {"decoder_replay", "declined"}};
        // the bound the served admission and the seed rule take (pd::resolved_replay_rows) is the resolved cell's value
        const auto value = std::string(result->find("decoder_replay")->value);
        if (pd::resolved_replay_rows(*result) != (value == "0" ? 0U : static_cast<std::uint32_t>(std::stoul(value))))
            return {{"d1_prefill", "replay bound mismatch"}, {"decoder_replay", value}};
        return {{"d1_prefill", result->find("d1_prefill")->value}, {"decoder_replay", result->find("decoder_replay")->value},
                {"profile.receipt", result->json()}};
    };
    for (const char* profile : {"exact", "fast", "turbo"})
        for (const auto prompt : {128U, 512U, 1024U, 2048U, 4096U, 7994U, 8128U, 8192U, 32768U}) {
            ds::PrefillOptions cli_o;  // the CLI defaults (row split, cone, head 1, window 8, chunk 1024, lanes 4)
            cli_o.world = 2;
            cli_o.max_positions = prompt;
            ds::PrefillOptions serve_o;
            serve_o.world = 2;
            serve_o.max_positions = 36864;
            serve_o.max_rows = 32768;
            serve_o.draft_rows = 128;
            const auto cli = cells(cli_o, "0", prompt, pd::App::prefill, profile);
            const auto server = cells(serve_o, "1", prompt, pd::App::serve, profile);
            const bool fast = std::string_view(profile) != "exact", banded = fast && prompt >= 4096U;
            const bool replay = banded && prompt >= 8128U && prompt <= 8192U;
            // Without a replay row (8,193..32,768) the seed widens the cone and the seeded server keeps the CLI's D1.
            gate(std::string("ds41+request+") + profile + "+" + std::to_string(prompt), cli, server, {});
            check(server.at("d1_prefill") == (banded ? "1" : "0") && server.at("decoder_replay") == (replay ? "512" : "0"),
                  std::string("ds41: the seeded server request resolves the CLI cells (") + profile + ", " + std::to_string(prompt) + ")");
        }
    {
        ds::PrefillOptions seeded;
        seeded.world = 2;
        seeded.max_positions = 36864;
        seeded.draft_rows = 513;  // a seed wider than R: the bounded plan refuses it, so only the replay declines
        {
            const auto wide = cells(seeded, "0", 8192U, pd::App::serve, "fast");
            check(wide.at("d1_prefill") == "1" && wide.at("decoder_replay") == "0",
                  "ds41: a seed wider than the replay bound keeps D1 without the replay");
            check(wide.at("profile.receipt").find("exceeds R = 512") != std::string::npos,
                  "ds41: the receipt states the replay decline of a seed wider than R");
        }
        // Where the band has no replay row (8,193..32,768) the seed does not decline, whatever its width.
        for (const std::uint32_t seed : {128U, 513U}) {
            seeded.draft_rows = seed;
            const auto fast32k = cells(seeded, "0", 32768U, pd::App::serve, "fast");
            check(fast32k.at("d1_prefill") == "1" && fast32k.at("decoder_replay") == "0",
                  "ds41: a seed of " + std::to_string(seed) + " rows keeps D1 in the FAST 32K band (no replay row)");
        }
        // The seed bound is the resolved R (512 in the FAST 8K band), not the smallest qualified bound (256).
        for (const std::uint32_t seed : {255U, 256U, 257U, 384U, 512U}) {
            seeded.draft_rows = seed;
            const auto fast8k = cells(seeded, "0", 8192U, pd::App::serve, "fast");
            check(fast8k.at("d1_prefill") == "1" && fast8k.at("decoder_replay") == "512",
                  "ds41: a seed of " + std::to_string(seed) + " rows <= R = 512 rides on the FAST replay");
        }
        // The reader takes only bounds the run executes: 0 (off) or a multiple of 128 of at least the qualified floor.
        check(pd::replay_rows_from_value("0") == 0U && pd::replay_rows_from_value("") == 0U &&
                  pd::replay_rows_from_value("256") == 256U && pd::replay_rows_from_value("512") == 512U &&
                  pd::replay_rows_from_value("1024") == 1024U,
              "ds41: the replay reader returns the executable bounds");
        for (const char* bad : {"128", "300", "-256", "512x", "fast"}) {
            bool refused = false;
            try {
                static_cast<void>(pd::replay_rows_from_value(bad));
            } catch (const std::invalid_argument& e) {
                refused = std::string_view(e.what()).find("ds41-decoder-replay-bounded-v1") != std::string_view::npos;
            }
            check(refused, std::string("ds41: the replay reader refuses a bound the run cannot execute: ") + bad);
        }
        for (const std::uint64_t total : {std::uint64_t{8192}, std::uint64_t{32768}}) {
            strix::ds41::SuffixReplayGeometry g0, g1;
            g0.draft_rows = 0;
            g1.draft_rows = 128;
            const auto a = strix::ds41::plan_bounded_replay(g0, 0U, total, 512U);
            const auto b = strix::ds41::plan_bounded_replay(g1, 0U, total, 512U);
            bool same = a.replay_row_layers == b.replay_row_layers && a.layers.size() == b.layers.size();
            for (std::size_t i = 0; same && i < a.layers.size(); ++i)
                same = a.layers[i].out_begin == b.layers[i].out_begin && a.layers[i].kv_begin == b.layers[i].kv_begin;
            check(same, "ds41: the bounded replay computes the same rows with and without the 128-row seed");
        }
    }
    // D1 and replay have separate runtime switches. Explicit requests use
    // the startup cells even at the measured 8K and 32K prompt sizes.
    for (const auto* tier : {"fast", "turbo"}) {
        for (const auto prompt : {8192U, 32768U}) {
            for (const auto& [key, value, d1, replay] : {
                     std::array<const char*, 4>{"STRIX_DS41_FAST_PREFILL", "0", "0", "0"},
                     std::array<const char*, 4>{"STRIX_DS41_DECODER_REPLAY", "0", "0", "0"},
                     std::array<const char*, 4>{"STRIX_DS41_DECODER_REPLAY", "256", "0", "256"}}) {
                const auto env = [&](const char* name) -> const char* {
                    return std::string_view(name) == key ? value : nullptr;
                };
                const auto resolve = [&](pd::App app, const char* rank) {
                    const auto startup = pd::resolve(app, {model, "--rank", rank, "--transport",
                        app == pd::App::prefill ? "usb4-auto" : "usb4auto", "--profile", tier},
                        env, probe, pd::Build{true});
                    const auto admitted = pd::resolve_prefill_profile(*startup.profile, measured, prompt, 1U,
                                                                     "gfx1151|AMD Radeon 8060S Graphics|fixture", true);
                    check(!admitted, std::string("DeepSeek explicit switch bypasses auto admission: ") + key);
                    const auto& profile = startup.profile.value();
                    return sp::Config{{"d1_prefill", profile.find("d1_prefill")->value},
                                      {"decoder_replay", profile.find("decoder_replay")->value}};
                };
                const auto cli = resolve(pd::App::prefill, "0");
                const auto server = resolve(pd::App::serve, "1");
                gate(std::string("DeepSeek ") + tier + " " + key + "=" + value, cli, server, {});
                check(cli.at("d1_prefill") == d1 && cli.at("decoder_replay") == replay,
                      std::string("DeepSeek explicit record arm: ") + key + "=" + value);
            }
        }
    }
    // The served piece plan: a fresh prompt in the tier's band runs as one piece when the prefill holds it; everything
    // else keeps the default pieces unless a complete D1 prefix plan can be pinned.
    {
        const auto band = [&](const char* profile) {
            return pd::whole_prompt_band(*pd::resolve(pd::App::serve, {model, "--rank", "0", "--transport", "usb4auto",
                "--profile", profile}, [](const char*) -> const char* { return nullptr; }, probe, pd::Build{true}).profile);
        };
        const auto fast = band("fast"), turbo = band("turbo"), exact = band("exact");
        check(fast.min == 4096U && fast.max == 32768U && turbo.min == fast.min && turbo.max == fast.max && exact.max == 0U,
              "ds41: the whole-prompt band is the D1 rows' [4096, 32768] in FAST and TURBO, none in EXACT");
        check(pd::whole_prompt_capacity(fast, 36864U) == 32768U && pd::whole_prompt_capacity(fast, 16384U) == 16384U &&
              pd::whole_prompt_capacity(exact, 36864U) == 0U, "ds41: the band's capacity request is bounded by the context");
        check(pd::served_piece_rows(16384U, 32768U, 32768U, fast, 0U, false, false, false) == 32768U,
              "ds41: a fresh 32,768-token FAST prompt is one piece (the CLI execution)");
        check(pd::served_piece_rows(16384U, 32768U, 32768U, exact, 0U, false, false, false) == 16384U,
              "ds41: EXACT keeps the measured 16,384-row pieces");
        check(pd::served_piece_rows(16384U, 16384U, 32768U, fast, 0U, false, false, false) == 16384U,
              "ds41: a prefill that cannot hold the prompt keeps the pieces");
        check(pd::served_piece_rows(16384U, 32768U, 32768U, fast, 0U, false, false, true) == 16384U &&
              pd::served_piece_rows(16384U, 32768U, 32768U, fast, 0U, false, true, false) == 16384U &&
              pd::served_piece_rows(16384U, 32768U, 32768U, fast, 0U, true, false, false) == 16384U &&
              pd::served_piece_rows(16384U, 32768U, 32768U, fast, 512U, false, false, false) == 16384U,
              "ds41: unpinned capture, disk, image and continuation keep the pieces");
        check(pd::served_piece_rows(16384U, 32768U, 40000U, fast, 0U, false, false, false) == 16384U &&
              pd::served_piece_rows(16384U, 32768U, 8192U, fast, 0U, false, false, false) == 16384U,
              "ds41: outside the band, and inside one piece already, nothing changes");
        for (const auto tier : {fast, turbo}) {
            for (const auto resume : {0U, 4096U, 28672U}) {
                const auto pinned = pd::served_d1_prefix(tier, 30975U, 32768U, 256U, true, 0U, false);
                const auto rows = pd::served_piece_rows(16384U, 32768U, 30975U, tier, resume, false, true, true, pinned);
                const auto plan = ds::select_prefix_prefill_plan(resume, resume, 30975U, 256U, rows, 9U, true, true, false, 0U, 8200U);
                const auto bypass = ds::select_prefix_prefill_plan(resume, resume, 30975U, 256U, rows, 9U, false, true, false, 0U, 8200U);
                const ds::PrefillPrefix prefix{256U, resume};
                check(bypass.ends == std::vector<std::uint32_t>{30975U} && bypass.points.empty(),
                      "ds41: host pressure can decline capture without cutting a D1 suffix at an absolute block boundary");
                check(pinned && plan.ends == std::vector<std::uint32_t>{30975U} && !plan.points.empty() &&
                      plan.points.back() == 30720U && prefix.aligned(30975U, 32768U, 8U, plan.points),
                      "ds41: cold, disk and short-tail D1 use one aligned run and keep interior checkpoints");
                check((resume >= 8192U || plan.points.front() == 8192U) &&
                      pd::served_full_prompt(resume, plan.ends.back(), 30975U, false, true, pinned) &&
                      !pd::served_route_decline(resume, plan.ends.back(), 30975U, tier, false, true, false, pinned),
                      "ds41: stable prefix rounds down and the whole length controls admission after a hit");
            }
        }
        check(!pd::served_d1_prefix(exact, 30975U, 32768U, 256U, true, 0U, false) &&
              !pd::served_d1_prefix(fast, 30975U, 30975U, 256U, true, 0U, false) &&
              !pd::served_d1_prefix(fast, 30975U, 16384U, 256U, true, 0U, false) &&
              !pd::served_d1_prefix(fast, 30975U, 32768U, 256U, true, 0U, true) &&
              !pd::served_d1_prefix(fast, 30975U, 32768U, 256U, true, 512U, false) &&
              !pd::served_d1_prefix(fast, 30975U, 32768U, 256U, false, 0U, false),
              "ds41: EXACT, capacity, parked sessions and forced cuts exclude D1 cache admission");
        // the served 32K prompt (30,975 tokens): the piece rows round up to 8 and the default plan is ONE piece to the end
        const auto rows = pd::served_piece_rows(16384U, 32768U, 30975U, fast, 0U, false, false, false);
        const auto plan = ds::select_prefix_prefill_plan(0U, 0U, 30975U, 1024U, rows, 9U, false, false, false, 0U, 0U);
        check(rows == 30976U && plan.ends == std::vector<std::uint32_t>{30975U} && plan.points.empty(),
              "ds41: an unaligned whole prompt is one piece (rows rounded to 8, plan_prefill_pieces accepts them)");
        check(pd::served_piece_rows(16384U, 32768U, 32767U, fast, 0U, false, false, false) == 32768U &&
              pd::served_piece_rows(16384U, 30968U, 30975U, fast, 0U, false, false, false) == 16384U,
              "ds41: the rounded piece must still fit the capacity");
    }

}
#endif

#if defined(STRIX_PARITY_GEMMA4)
// Gemma: strix-gemma4-decode calls parse_options, strix-gemma4-serve calls prepare_serve = parse_options + the serve
// additions (src/gemma4/engine/runtime.cpp). Same request words through both; every option and profile entry compared.
void gemma() {
    namespace e = strix::gemma4::engine;
    const auto isolated = [](auto&& resolve) {
        // Both native executables export the selected profile to the process. Start each arm with the
        // same environment so an exported CLI lever does not turn into an explicit HTTP override.
        struct ProfileEnvironment {
            // An unset switch is restored as unset: on POSIX an empty value would stay defined and count as an
            // explicit (and refused) setting at the next resolution.
            std::vector<std::pair<std::string, std::optional<std::string>>> saved;
            ProfileEnvironment() {
                for (const auto& lever : strix::gemma4::profile::levers()) {
                    if (lever.env.empty()) continue;
                    const std::string key(lever.env);
                    const char* raw = strix::profile::environment({}, key);
                    saved.emplace_back(key, raw ? std::optional<std::string>(raw) : std::nullopt);
                }
            }
            ~ProfileEnvironment() {
                for (const auto& [key, value] : saved) strix::env_arms::set_env(key, value);
            }
        } environment;
        return resolve();
    };
    const auto config = [](const e::Options& o) {
        sp::Config c;
        c["model"] = o.model.generic_string();
        c["rope"] = o.rope.generic_string();
        c["backend"] = o.backend;
        c["threads"] = std::to_string(o.threads);
        c["streams"] = std::to_string(o.streams);
        c["request.max_tokens"] = std::to_string(o.request.max_tokens);
        std::string stops;
        for (const auto id : o.request.stop_ids) stops += std::to_string(id) + ",";
        c["request.stop_ids"] = stops;
        c["request.temperature"] = std::to_string(o.request.sampling.temperature);
        c["request.top_p"] = std::to_string(o.request.sampling.top_p);
        c["request.top_k"] = std::to_string(o.request.sampling.top_k);
        c["request.seed"] = std::to_string(o.request.sampling.seed);
        c["request.dflash"] = std::to_string(static_cast<int>(o.request.dflash));
        c["request.draft_k"] = std::to_string(o.request.draft_k);
        c["draft"] = o.draft.generic_string();
        c["draft_mtp"] = o.draft_mtp.generic_string();
        c["profile"] = std::to_string(static_cast<int>(o.profile.name));
        c["profile.app"] = std::to_string(static_cast<unsigned>(o.profile.app));
        c["profile.receipt"] = o.profile.json();
        for (const auto& entry : o.profile.entries)
            if (entry.lever) c["profile." + std::string(entry.lever->name)] = entry.value;
        return c;
    };
    std::vector<std::string> words{"x", "--model", "/m/model.gguf", "--rope-tables", "/m/rope"};
    std::vector<char*> argv;
    for (auto& w : words) argv.push_back(w.data());
    const auto cli = isolated([&] { return config(e::parse_options(static_cast<int>(argv.size()), argv.data())); });
    const auto served = isolated([&] { return e::prepare_serve(static_cast<int>(argv.size()), argv.data()); });
    check(!served.exit_code, "gemma: prepare_serve accepts the CLI's request words");
    gate("gemma", cli, config(served.options), {});
    check(served.deployment_slots == 0U, "gemma: automatic HTTP capacity stays with the scheduler");

    // M5 changes FP32 reduction order at eight streams. Exercise omitted and explicit widths.
    for (const unsigned width : {0U, 1U, 8U}) {
        auto pack_words = words;
        pack_words.insert(pack_words.end(), {"--exl3-arm", "/m/M5", "--profile", "quality"});
        if (width) pack_words.insert(pack_words.end(), {"--streams", std::to_string(width)});
        std::vector<char*> pack_argv;
        for (auto& word : pack_words) pack_argv.push_back(word.data());
        const auto native = isolated([&] { return e::parse_options(static_cast<int>(pack_argv.size()), pack_argv.data()); });
        const auto server = isolated([&] { return e::prepare_serve(static_cast<int>(pack_argv.size()), pack_argv.data()); });
        const auto cli_core = strix::gemma4::exl3::auto_version("M5", native.streams);
        const auto http_core = strix::gemma4::exl3::auto_version("M5", server.options.streams);
        gate("gemma/M5", config(native), config(server.options), {});
        check(cli_core == (width == 8U ? 3U : 1U) && http_core == cli_core && server.deployment_slots == width,
              "gemma: M5 arithmetic follows CLI stream selection independently of automatic HTTP capacity");
    }

    for (const std::string model_name : {"gemma-4-e4b-it", "nemotron-3.5-bolt-e4b"})
    for (const std::string tier : {"exact", "fast", "turbo"}) {
        std::vector<std::string> tier_words = words;
        tier_words[2] = "/m/" + model_name + ".gguf";
        tier_words.insert(tier_words.end(), {"--profile", tier, "--context", "8192", "--draft", "off"});
        std::vector<char*> tier_argv;
        for (auto& word : tier_words) tier_argv.push_back(word.data());
        const auto native = isolated([&] { return e::parse_options(static_cast<int>(tier_argv.size()), tier_argv.data()); });
        const auto server = isolated([&] { return e::prepare_serve(static_cast<int>(tier_argv.size()), tier_argv.data()); });
        check(!server.exit_code, "gemma: serve accepts " + tier);
        check(server.deployment_slots == 0U && native.deployment_context == 8192U &&
              server.options.deployment_context == native.deployment_context,
              model_name + " " + tier + ": the HTTP scheduler owns capacity and both runtimes see the same context");
        check(native.profile.name == strix::profile::parse(tier), "gemma: native tier survives parsing");
        const auto* identity = native.profile.find("decode_identity");
        check(identity && identity->value == (tier == "exact" ? "g4-v1" : "g4-a8-v1"),
              "gemma: " + tier + " resolves its decode identity");
        const auto* attention = native.profile.find("decode_attention");
        check(attention && attention->value == "exact", "gemma: " + tier + " keeps qualified exact decode attention");
        gate(model_name + "/" + tier, config(native), config(server.options), {});
        gate_request_levers(model_name + "/" + tier, profile_levers(native.profile), profile_levers(server.options.profile));
    }

    namespace fs = std::filesystem;
    const auto model = fs::temp_directory_path() /
        ("strix-gemma4-draft-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto drafter = model / "drafter-mtp";
    fs::create_directories(drafter);
    const auto expect_drafter = [&](const std::string& tier, const fs::path& model_path, const fs::path& expected) {
        std::vector<std::string> args{"x", "--model", model_path.string(), "--rope-tables", "rope", "--profile", tier};
        std::vector<char*> pointers;
        for (auto& arg : args) pointers.push_back(arg.data());
        const auto options = isolated([&] { return e::parse_options(static_cast<int>(pointers.size()), pointers.data()); });
        const auto server = isolated([&] { return e::prepare_serve(static_cast<int>(pointers.size()), pointers.data()); });
        check(!server.exit_code && options.draft_mtp == expected && server.options.draft_mtp == expected,
              "gemma " + tier + ": discover only a drafter with its weights file");
    };
    for (const auto* tier : {"exact", "fast", "turbo"}) expect_drafter(tier, model / "target.gguf", {});
    std::ofstream(drafter / "model.safetensors").put('x');
    for (const auto* tier : {"exact", "fast", "turbo"}) expect_drafter(tier, model / "target.gguf", drafter);
    fs::remove(drafter / "model.safetensors");
    fs::remove(drafter);
    fs::remove(model);
}
#endif

}  // namespace

int main(int argc, char** argv) {
    std::set<std::string_view> expected;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--print") g_print = true;
        else if (arg == "--require-output-parity") g_require_output_parity = true;
        else if (arg == "--strict-gemma") g_strict_gemma = true;
        else if (arg.starts_with("--expect-family=")) expected.emplace(arg.substr(16));
        else {
            std::cerr << "FAIL: unknown parity argument " << arg << "\n";
            return 1;
        }
    }
    try {
        helper_tests();
#ifdef STRIX_PARITY_SHARED_QUEUE
        queue_levers();
#endif
        if (g_strict_gemma) {
#if defined(STRIX_PARITY_GEMMA4)
            g_require_output_parity = true;
            gemma();
#else
            check(false, "Gemma resolver is required for strict parity");
#endif
            return g_failures ? 1 : 0;
        }
        std::cout << "included: drafter (shared block-drafter levers)\n";
        drafter();
        std::cout << "included: qwen27 (HIP drafter source and opt-out)\n";
        qwen27();
        expected.erase("qwen27");
#if defined(STRIX_PARITY_ERNIE)
        std::cout << "included: ernie (HIP pair)\n";
        ernie();
        expected.erase("ernie");
#endif
#if defined(STRIX_PARITY_HY4)
        std::cout << "included: hy4 (HIP one-node)\n";
        hy4();
        expected.erase("hy4");
#endif
#if defined(STRIX_PARITY_GLM)
        std::cout << "included: glm (exact/fast/turbo/quality; complete/missing MTP assets, default/opt-out)\n";
        glm();
        expected.erase("glm");
#else
        std::cout << "skipped: glm (resolver not linked)\n";
#endif
#if defined(STRIX_PARITY_MINIMAX)
        std::cout << "included: minimax\n";
        minimax();
        expected.erase("minimax");
#else
        std::cout << "skipped: minimax (resolver not linked)\n";
#endif
#if defined(STRIX_PARITY_DS41)
        std::cout << "included: ds41\n";
        ds41();
        expected.erase("ds41");
#else
        std::cout << "skipped: ds41 (resolver not linked)\n";
#endif
#if defined(STRIX_PARITY_GEMMA4)
        std::cout << "included: gemma\n";
        gemma();
        expected.erase("gemma");
#else
        std::cout << "skipped: gemma (strix_gemma4_engine not built)\n";
#endif
        for (const auto family : expected) check(false, "expected parity resolver missing: " + std::string(family));
        std::cout << "qwen: strix-qwen-effective-config-tests (serve / CLI parity case)\n";
    } catch (const std::exception& e) {
        std::cerr << "FAIL: exception: " << e.what() << "\n";
        return 1;
    }
    if (g_failures) std::cerr << g_failures << " failure(s)\n";
    else std::cout << "serve/cli parity: ok\n";
    return g_failures ? 1 : 0;
}
