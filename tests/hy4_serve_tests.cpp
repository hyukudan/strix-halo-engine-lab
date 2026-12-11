// Hy4-flash serve binding (host only, no device): the strix-serve shell selects the hy4_flash factory (--list-models,
// --inspect, --family-inspect, --print-effective-config, create refused without a device binding); ONE RESOLVER parity
// (the CLI's parse of an argv and the serve shell's family arguments give byte-identical effective configs); the request
// path through the shared ApiService (reasoning_effort no_think turns thinking off for the output parse, prompt bytes equal
// the CLI render); a tool-call round trip through the bound renderer and parser; GGUF family admission.
#include "hy4/hy4_speculation.hpp"
#include "hy4/serve/session_service.hpp"
#include "strix/hy4/profile_options.hpp"
#include "strix/env_arms.hpp"
#include "strix/profile/decline.hpp"
#include "strix/profiles/hy4.hpp"
#include "strix/model_family_registry.hpp"
#include "strix/serve/engine.hpp"
#include "strix/session/kv_form_matrix.hpp"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace sv = strix::serve;
namespace h = strix::hy4::serve;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

struct Invocation { int code; std::string out, error; };
Invocation invoke(std::vector<std::string> args, const sv::ServiceFactories& factories) {
    std::vector<char*> pointers;
    for (auto& s : args) pointers.push_back(s.data());
    std::ostringstream out, error;
    const int code = sv::run(static_cast<int>(pointers.size()), pointers.data(), factories, out, error);
    return {code, out.str(), error.str()};
}

void write(const std::filesystem::path& p, const std::string& text) {
    std::ofstream f(p, std::ios::binary);
    f << text;
    check(bool(f), "write " + p.string());
}

// One id per byte: the decoded prompt is the rendered text byte for byte.
struct ByteTokenizer final : sv::ApiTokenizer {
    std::vector<std::uint32_t> encode(std::string_view text, bool) const override {
        std::vector<std::uint32_t> ids;
        for (const char c : text) ids.push_back(static_cast<unsigned char>(c));
        return ids;
    }
    std::string decode(std::span<const std::uint32_t> ids, bool = false) const override {
        std::string text;
        for (const auto id : ids) text.push_back(static_cast<char>(id));
        return text;
    }
    std::string token_bytes(std::uint32_t id) const override { return std::string(1, static_cast<char>(id)); }
    std::size_t vocab_size() const override { return 256; }
    std::uint32_t find(std::string_view) const override { return 0; }
};

const char* kTools =
    R"([{"type":"function","function":{"name":"get_weather","description":"Weather of a city","parameters":{"type":"object",)"
    R"("properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}])";

void mixed_round_binding() {
    namespace env = strix::env_arms;
    auto& declines = strix::profile::process_declines();
    const auto arms = env::parse("off:STRIX_SERVE_MIXED_ROUNDS=0+STRIX_SERVE_MIXED_ROW_COST=0+"
        "STRIX_HY4_ROUND_PROPOSER=0;on:STRIX_SERVE_MIXED_ROUNDS=1+STRIX_SERVE_MIXED_ROW_COST=1+"
        "STRIX_HY4_ROUND_PROPOSER=1;family:STRIX_HY4_LANE_SPEC=0+STRIX_SERVE_LANE_SPEC_MAX_LIVE=4");
    env::apply(arms, arms.arms[2]);
    for (std::size_t i = 0; i < 3U; ++i) env::set_env(arms.arms[0].kv[i].first, std::nullopt);
    const auto schedule = h::layer_pair_schedule({}, true, 8U);
    sv::validate_prompt_pieces(schedule, {1U, 0U}, schedule.prompt_slice);
    check(schedule.prompt_slice == 8U && schedule.prompt_slice_decoding == 0U &&
              schedule.forward_prompts && schedule.burst_admission,
          "the paired producer's ordinary eight-row pass is a valid unsplit prompt binding");
    const auto windowed = h::layer_pair_schedule({}, false, 8192U);
    sv::validate_prompt_pieces(windowed, {}, windowed.prompt_slice);
    check(windowed.prompt_slice == 8192U && windowed.prompt_slice_decoding == 0U,
          "the pair's prompt windows take a whole prompt as one lone piece (the one-node slot serve's rule)");
    const h::PackFacts mtp{.next_token_block = true};
    const std::vector<std::string> args{"--slots", "8", "--profile", "exact"};
    const auto baseline = h::effective_config(h::parse_options(args), mtp).dump();
    env::apply(arms, arms.arms[0]);
    check(h::effective_config(h::parse_options(args), mtp).dump() == baseline,
          "mixed rounds off has byte-identical Hy4 config");
    env::apply(arms, arms.arms[1]);
    const auto options = h::parse_options(args);
    sv::CohortConfig incumbent;
    incumbent.lane_speculation.enabled = true;
    incumbent.max_draft = 7U;
    auto config = incumbent;
    declines.clear();
    check(options.lane_speculation &&
              sv::bind_served_mixed_rounds(config, options.mixed_rounds, options.slots, false) &&
              config.lane_speculation.batch_verify && config.price_mixed_rows &&
              sv::max_draft_for_live(config, 4U) == 7U && sv::max_draft_for_live(config, 8U) == 0U,
          "Hy4 admits shared mixed row pricing and batched MTP in the supported live regime");
    config = incumbent;
    check(!sv::bind_served_mixed_rounds(config, options.mixed_rounds, options.slots, true,
              nullptr, "hy4-mtp-weights-unavailable") && !config.price_mixed_rows,
          "missing MTP and EXACT timing policy decline independently");
    config = incumbent;
    check(!sv::bind_served_mixed_rounds(config, options.mixed_rounds, options.slots, true,
              "hy4-layer-pair-no-drafter") && !config.lane_speculation.batch_verify,
          "Hy4 pair refusal keeps the incumbent verification geometry");
    const auto rows = declines.snapshot();
    check(std::ranges::any_of(rows, [](const auto& row) { return row.reason == "hy4-layer-pair-no-drafter"; }) &&
              std::ranges::any_of(rows, [](const auto& row) { return row.reason == "hy4-mtp-weights-unavailable"; }),
          "both Hy4 capability refusals are published");
    env::restore(arms);
    declines.clear();
}

void option_tests() {
    const std::vector<std::string> args{"--gguf", "p.gguf", "--ctx", "8192", "--max-tokens", "512", "--model-id", "hy"};
    const auto o = h::parse_options(args);
    check(o.gguf == "p.gguf" && o.ctx == 8192U && o.ctx_given && o.max_tokens == 512U && o.model_id == "hy", "options parsed");
    const auto refused = [](std::vector<std::string> a) {
        try { (void)h::parse_options(a); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    check(refused({"--bogus"}), "unknown option refused");
    check(refused({"--ctx"}), "missing value refused");
    check(refused({"--max-tokens", "0"}), "zero max tokens refused");
    check(refused({"--ctx", "-1"}), "negative ctx refused");
    using Args = std::vector<std::string>;
    for (const auto* tier : {"exact", "default", "quality", "fast", "turbo"}) {
        for (auto preset_args : {Args{"--profile", tier}, Args{std::string("--profile=") + tier}}) {
            const auto explicit_args = preset_args;
            strix::hy4::apply_model_preset(preset_args);
            check(preset_args == explicit_args, "the launch boundary preserves every explicit tier spelling");
        }
    }
    for (auto preset_args : {Args{"--gate-ref"}, Args{"--teacher", "tokens.u32"}}) {
        const auto reference_args = preset_args;
        strix::hy4::apply_model_preset(preset_args);
        check(preset_args == reference_args, "reference capture retains its BASE tier");
    }
    check(h::parse_options(Args{"--baseline"}).profile.profile == strix::profile::Name::standard &&
              h::parse_options(Args{"--baseline", "--profile", "turbo"}).profile.profile == strix::profile::Name::turbo,
          "baseline keeps exact unless the launch explicitly selects a tier");
    check(o.dfly.empty(), "automatic DFly2 discovery without --dfly");
    check(h::parse_options(std::vector<std::string>{"--dfly", "beside"}).dfly == "beside", "--dfly beside parsed");
    check(h::parse_options(std::vector<std::string>{"--dfly", "d.safetensors"}).dfly == "d.safetensors", "--dfly FILE parsed");
    check(h::parse_options(std::vector<std::string>{"--dfly", "off"}).dfly == "off", "--dfly off parsed");
    check(refused({"--dfly"}), "--dfly without a value refused");
    check(refused({"--dfly", ""}), "--dfly with an empty value refused");
    check(o.slots == 1U && !o.slots_given, "one slot is the default");
    check(refused({"--slots", "0"}), "zero slots refused");
    check(refused({"--slots", "9"}), "resident slots cannot exceed the physical forward width");
    check(refused({"--slots", "4", "--dfly", "beside"}), "DFly2 requires a serial slot");
    const auto multi = h::parse_options(std::vector<std::string>{"--slots", "4", "--dfly", "off"});
    check(multi.slots == 4U && multi.slots_given, "explicit slots with DFly2 off");
    const auto pair = h::parse_options(std::vector<std::string>{
        "--slots", "8", "--pair-cut", "21", "--rank", "0", "--prompt-u32", "prompt.u32", "--profile", "exact"});
    check(pair.slots == 8U && pair.pair_rank == 0U && pair.prompt_u32 == "prompt.u32",
          "raw CLI accepts the same packed pair plan as HTTP");
    check(refused({"--ctx", "12k"}), "malformed number refused");
    // Layer pair: EXACT keeps the verify rows and its inputs; FAST / TURBO reach the prompt windows the loader binds
    // (profile pair_prompt_rows) with the exact head recorded in the resolution.
    const auto head_setting = [](const h::Options& options) {
        const auto* value = strix::profile::last_setting(options.profile.cli, "head_q8");
        return value == nullptr ? std::string("unset") : *value;
    };
    check(pair.profile.profile == strix::profile::Name::standard && head_setting(pair) == "unset" && !pair.prompt_rows,
          "the EXACT layer pair keeps its inputs (no recorded override)");
    check(refused({"--slots", "8", "--pair-cut", "21", "--rank", "0", "--profile", "exact", "--prompt-rows", "2048"}),
          "the EXACT layer pair refuses prompt windows");
    // No tier word is the model preset (FAST, models/hy4-flash.toml presets.default), as `strix run` resolves it.
    const auto preset_pair = h::parse_options(std::vector<std::string>{
        "--slots", "8", "--pair-cut", "21", "--rank", "0", "--prompt-rows", "2048"});
    check(preset_pair.profile.profile == strix::profile::Name::fast && preset_pair.prompt_rows == 2048U &&
              head_setting(preset_pair) == "0",
          "the layer pair without a tier word resolves the FAST preset: prompt windows with the exact head");
    check(h::parse_options(std::vector<std::string>{}).profile.profile == strix::profile::Name::fast &&
              h::parse_options(std::vector<std::string>{"--profile=exact"}).profile.profile == strix::profile::Name::standard,
          "an omitted tier is the FAST preset and an explicit tier is kept");
    for (const char* tier : {"fast", "turbo"}) {
        const auto windows = h::parse_options(std::vector<std::string>{
            "--slots", "8", "--pair-cut", "21", "--rank", "1", "--profile", tier, "--prompt-rows", "2048"});
        check(windows.prompt_rows == 2048U && head_setting(windows) == "0" &&
                  strix::hy4::profile::pair_prompt_rows(*windows.profile.profile, *windows.prompt_rows, false, true) == 2048U,
              "the FAST / TURBO layer pair admits an explicit prompt window with the exact head");
        const auto verify_rows = h::parse_options(std::vector<std::string>{
            "--slots", "2", "--pair-cut", "21", "--rank", "0", "--profile", tier});
        check(!verify_rows.prompt_rows && head_setting(verify_rows) == "0",
              "the FAST / TURBO layer pair default keeps the verify rows and the exact head");
        check(refused({"--slots", "8", "--pair-cut", "21", "--rank", "0", "--profile", tier, "--head-q8", "1"}),
              "the layer pair refuses the Q8 head copy by name");
        const auto exact_head = h::parse_options(std::vector<std::string>{
            "--slots", "8", "--pair-cut", "21", "--rank", "0", "--profile", tier, "--head-q8", "0"});
        check(exact_head.head_q8 == false && head_setting(exact_head) == "0", "an explicit exact head is accepted on the pair");
    }
    check(refused({"--slots", "1", "--pair-cut", "21", "--rank", "0", "--profile", "fast"}) &&
              refused({"--slots", "8", "--pair-cut", "21", "--profile", "fast"}) &&
              refused({"--slots", "8", "--pair-cut", "21", "--rank", "0", "--profile", "quality"}),
          "the layer pair keeps its slot, rank and tier requirements");
    // Tensor pair: one slot in every tier; the tier, the prompt window and the head copy are the one-node cells (as the
    // native rank's --tp-rank); decode is the exact speculative default with the drafters on rank 0.
    const auto tp_exact = h::parse_options(std::vector<std::string>{"--tp2", "--rank", "0", "--profile", "exact"});
    check(tp_exact.tensor_pair && tp_exact.profile.profile == strix::profile::Name::standard && !tp_exact.prompt_rows &&
              !tp_exact.head_q8,
          "the EXACT tensor pair keeps the EXACT inputs");
    check(h::parse_options(std::vector<std::string>{"--tp2", "--rank", "0"}).profile.profile == strix::profile::Name::fast,
          "the tensor pair without a tier word resolves the FAST preset");
    const auto tp_fast = h::parse_options(std::vector<std::string>{
        "--tp2", "--rank", "1", "--profile", "fast", "--prompt-rows", "4096", "--head-q8", "1", "--dfly", "off"});
    check(tp_fast.tensor_pair && tp_fast.profile.profile == strix::profile::Name::fast && tp_fast.prompt_rows == 4096U &&
              tp_fast.head_q8 == true && tp_fast.slots == 1U,
          "the tensor pair admits FAST, a prompt window and the head copy");
    check(h::parse_options(std::vector<std::string>{"--tp2", "--rank", "0", "--profile", "turbo"}).profile.profile ==
              strix::profile::Name::turbo, "the tensor pair admits TURBO");
    check(refused({"--tp2", "--rank", "0", "--profile", "fast", "--slots", "2"}) &&
              refused({"--tp2", "--profile", "fast"}) &&
              refused({"--tp2", "--rank", "0", "--profile", "fast", "--prefix-cache-mb", "64"}) &&
              refused({"--tp2", "--rank", "0", "--pair-cut", "21"}) &&
              refused({"--tp2", "--rank", "0", "--profile", "quality"}),
          "the tensor pair keeps one slot, its rank and no retention");
    check(h::parse_options(std::vector<std::string>{"--tp2", "--rank", "0", "--dfly", "beside"}).dfly == "beside" &&
              h::parse_options(std::vector<std::string>{"--tp2", "--rank", "1", "--dfly", "beside"}).tensor_pair,
          "the tensor pair admits DFly2 (it drafts on rank 0; rank 1 replays the verify rows)");
    {
        namespace env = strix::env_arms;
        const auto saved_mtp = [] {
            const char* v = std::getenv(strix::session::speculation_environment);
            return v ? std::optional<std::string>(v) : std::nullopt;
        }();
        const auto saved_tp = [] {
            const char* v = std::getenv("STRIX_HY4_TP_SERVE_SPEC");
            return v ? std::optional<std::string>(v) : std::nullopt;
        }();
        env::set_env(strix::session::speculation_environment, std::nullopt);
        env::set_env("STRIX_HY4_TP_SERVE_SPEC", std::nullopt);
        const h::PackFacts facts{.context_length = 8192U, .next_token_block = true};
        const auto spec_of = [&facts](const h::Options& tp) { return *h::effective_config(tp, facts).find("speculation"); };
        const auto enabled = [&](const h::Options& tp) { return spec_of(tp).find("enabled")->as_bool(); };
        const auto source = [&](const h::Options& tp) { return spec_of(tp).find("source")->dump(); };
        const auto exact = h::effective_config(tp_exact, facts);
        const auto fast = h::effective_config(tp_fast, facts);
        check(exact.find("profile")->dump() != fast.find("profile")->dump(), "the tensor pair's FAST resolution is its own");
        // MTP on: both tiers, both ranks, the native rank's default decision (MTP block, lookup, drafter rank 0).
        for (const auto* rank : {"0", "1"})
            for (const auto* tier : {"exact", "fast", "turbo"}) {
                const auto tp = h::parse_options(std::vector<std::string>{"--tp2", "--rank", rank, "--profile", tier});
                const auto spec = spec_of(tp);
                check(tp.tp_speculation && enabled(tp) && source(tp) == "\"default\"" &&
                          spec.find("mtp")->as_bool() && spec.find("lookup")->as_bool() &&
                          spec.find("drafter_rank")->dump() == "0" && !spec.find("sampled_drafts")->as_bool() &&
                          spec.find("tp_switch")->find("value")->as_bool() &&
                          h::served_speculation(tp, facts).enabled,
                      std::string("the served tensor pair speculates with MTP by default (rank ") + rank + ", " + tier + ")");
            }
        // --no-mtp: plain tensor lane, the shared CLI opt-out source (the ids of plain greedy decode).
        for (const auto* rank : {"0", "1"}) {
            const auto tp = h::parse_options(std::vector<std::string>{"--tp2", "--rank", rank, "--no-mtp"});
            check(!enabled(tp) && source(tp) == "\"cli-opt-out\"" && !spec_of(tp).find("mtp")->as_bool() &&
                      !h::served_speculation(tp, facts).enabled,
                  std::string("--tp2 --no-mtp decodes plain (rank ") + rank + ")");
        }
        check(!h::effective_config(h::parse_options(std::vector<std::string>{"--slots", "1"}), facts)
                   .find("speculation")->find("drafter_rank"),
              "the one-node effective configuration keeps its incumbent speculation keys");
        // STRIX_MTP=0: every whole-model route off, the tensor pair included.
        env::set_env(strix::session::speculation_environment, std::string("0"));
        {
            const auto tp = h::parse_options(std::vector<std::string>{"--tp2", "--rank", "0"});
            check(!enabled(tp) && source(tp) == "\"env-opt-out\"", "STRIX_MTP=0 turns the tensor pair's speculation off");
        }
        env::set_env(strix::session::speculation_environment, std::nullopt);
        // STRIX_HY4_TP_SERVE_SPEC=0: the tensor pair's own rollback; one node keeps its default.
        env::set_env("STRIX_HY4_TP_SERVE_SPEC", std::string("0"));
        {
            const auto tp = h::parse_options(std::vector<std::string>{"--tp2", "--rank", "0"});
            const auto spec = spec_of(tp);
            check(!tp.tp_speculation && !enabled(tp) && source(tp) == "\"tp-serve-opt-out\"" &&
                      !spec.find("tp_switch")->find("value")->as_bool() &&
                      spec.find("tp_switch")->find("origin")->dump() == "\"env STRIX_HY4_TP_SERVE_SPEC\"",
                  "STRIX_HY4_TP_SERVE_SPEC=0 restores the plain tensor lane and names its origin");
            const auto one = h::parse_options(std::vector<std::string>{});
            check(one.tp_speculation && enabled(one) && source(one) == "\"default\"",
                  "STRIX_HY4_TP_SERVE_SPEC leaves the one-node route on its default");
            const auto layer = h::parse_options(std::vector<std::string>{"--slots", "8", "--pair-cut", "21", "--rank", "0"});
            check(!enabled(layer), "the layer pair holds no whole model and stays without a model drafter");
        }
        env::set_env("STRIX_HY4_TP_SERVE_SPEC", saved_tp);
        env::set_env(strix::session::speculation_environment, saved_mtp);
    }
    // One node: no lane retention binding; the refusal names the flag.
    const auto refusal = [](std::vector<std::string> a) -> std::string {
        try { (void)h::parse_options(a); } catch (const std::invalid_argument& error) { return error.what(); }
        return {};
    };
    check(refusal({"--prefix-cache-mb", "64"}).find("--prefix-cache-mb") != std::string::npos &&
              refusal({"--sessions"}).find("layer pair only") != std::string::npos &&
              refusal({"--rank", "0"}).find("pair flags require") != std::string::npos,
          "one-node retention and pair flags are refused by name");
    // Slots above one: the server's regime declines pf_mha (one sequence's halo rows) instead of failing at load.
    {
        const h::PackFacts facts{.context_length = 4096U, .next_token_block = true};
        const auto config = h::effective_config(
            h::parse_options(std::vector<std::string>{"--slots", "4", "--profile", "fast", "--dfly", "off"}), facts);
        check(config.find("profile_declines") != nullptr &&
                  config.dump().find("slots share one forward") != std::string::npos,
              "FAST with several slots reports the declined pf_mha cell");
        check(h::effective_config(h::parse_options(std::vector<std::string>{"--profile", "fast"}), facts)
                      .find("profile_declines") == nullptr &&
                  h::effective_config(h::parse_options(std::vector<std::string>{"--slots", "4", "--profile", "exact"}), facts)
                      .find("profile_declines") == nullptr,
              "one slot and EXACT keep the incumbent effective configuration document");
    }
}

void shell_tests(const std::filesystem::path& root) {
    namespace hy = strix::hy4;
    using strix::spec::DrafterSource;
    const auto checkpoint = root / "pack.gguf";
    const auto block_file = root / hy::draft_data::block_sidecar;
    check(hy::resolve_block_drafter({}, checkpoint, true).source == DrafterSource::absent, "absent sidecar");
    std::filesystem::create_directories(block_file.parent_path());
    write(block_file, "discovery fixture");
    const auto automatic = hy::resolve_block_drafter({}, checkpoint, true);
    check(automatic.source == DrafterSource::beside_model && automatic.path == block_file.string(), "DFly2 default discovery");
    check(hy::resolve_block_drafter("beside", checkpoint, true).path == automatic.path, "DFly2 explicit discovery");
    check(hy::resolve_block_drafter("off", checkpoint, true).source == DrafterSource::off, "DFly2 off");
    check(hy::resolve_block_drafter("named", checkpoint, true).path == "named", "DFly2 explicit file wins");
    check(!hy::resolve_block_drafter({}, checkpoint, false).enabled(), "master opt-out skips discovery");
    std::filesystem::create_directories(root / "models");
    write(root / "models" / "registry.toml",
          "schema = \"strix-registry/v1\"\n\n[models.hy4_flash]\nname = \"hy4-flash\"\ndescription = \"models/hy4-flash.toml\"\n"
          "family = \"hy4_flash\"\ncmake = \"\"\nprofile_tag = \"hy4\"\nallow_pending_env = \"\"\ndefaults = []\napps = []\nadapter = []\n");
    write(root / "models" / "hy4-flash.toml", "name = \"hy4-flash\"\nschema = \"strix-model/v1\"\n");
    sv::ServiceFactories factories;
    h::install_session_service(factories);
    const std::string r = root.string();

    const auto list = invoke({"serve", "--registry-root", r, "--list-models"}, factories);
    check(list.code == 0 && list.out.find("hy4_flash\thy4-flash\thy4_flash\tbuilt") != std::string::npos, "list-models: " + list.out + list.error);
    const auto inspect = invoke({"serve", "--registry-root", r, "--model", "hy4_flash", "--inspect"}, factories);
    check(inspect.code == 0 && inspect.out == "hy4_flash\thy4-flash\thy4_flash\tmodels/hy4-flash.toml\tbuilt\n", "inspect: " + inspect.out + inspect.error);
    const auto family = invoke({"serve", "--registry-root", r, "--model", "hy4_flash", "--family-inspect", "--", "--max-tokens", "512"}, factories);
    check(family.code == 0 && family.out.find("models/hy4-flash.toml") != std::string::npos &&
              family.out.find("\"max_tokens\":{\"value\":512,\"origin\":\"cli\"}") != std::string::npos &&
              family.out.find("\"serve_only\"") != std::string::npos,
          "family-inspect: " + family.out + family.error);
    const auto help = invoke({"serve", "--registry-root", r, "--model", "hy4_flash", "--", "--help"}, factories);
    check(help.code == 0 && help.out == h::usage(), "family --help");
    const auto bad = invoke({"serve", "--registry-root", r, "--model", "hy4_flash", "--", "--bogus"}, factories);
    check(bad.code == 2 && bad.error.find("unknown hy4_flash option: --bogus") != std::string::npos, "bad option: " + bad.error);
    const auto nopack = invoke({"serve", "--registry-root", r, "--model", "hy4_flash"}, factories);
    check(nopack.code == 2 && nopack.error.find("requires --gguf") != std::string::npos, "serve without pack: " + nopack.error);
    const auto missing = invoke({"serve", "--registry-root", r, "--model", "hy4_flash", "--", "--gguf", (root / "absent.gguf").string()}, factories);
    check(missing.code == 2, "absent pack refused before device work");

    namespace kvf = strix::session::kv_forms;
    namespace kvp = strix::session::kv_precision;
    for (auto args : std::vector<std::vector<std::string>>{
             {}, {"--profile", "fast", "--kv=native"}, {"--kv", "bf16", "--profile=turbo"}}) {
        std::vector<std::string> argv{"serve", "--registry-root", r, "--model", "hy4_flash", "--",
                                      "--print-effective-config"};
        argv.insert(argv.end(), args.begin(), args.end());
        const auto served = invoke(argv, factories);
        check(served.code == 0, "native KV accepted by serve: " + served.error);
        const auto config = sv::parse_json(served.out);
        const auto* kv = config.find("kv");

        const auto options = h::parse_options(args);
        sv::ApiConfig api;
        h::bind_api(api, options, h::read_pack_facts(options));
        auto capabilities = sv::Json::object();
        api.capabilities_extra(capabilities);
        const auto* advertised = capabilities.find("kv");

        strix::hy4::apply_model_preset(args);  // the native rank's argument boundary
        args.insert(args.begin(), "strix-hy4-rank");
        std::vector<char*> rank_argv;
        for (auto& arg : args) rank_argv.push_back(arg.data());
        int argc = static_cast<int>(rank_argv.size());
        const auto request = kvp::extract(argc, rank_argv.data());
        const auto rank = kvf::resolve(kvf::Engine::hy4, kvf::Backend::hip, kvp::scan_tier(argc, rank_argv.data()), request);
        const auto expected = sv::parse_json(rank.json()).dump();
        check(kv && kv->dump() == expected && advertised && advertised->dump() == expected,
              "KV effective config and capabilities agree with the rank resolver");
    }
    for (const auto* form : {"fp8", "int4", "nvfp4"}) {
        const auto refused = invoke({"serve", "--registry-root", r, "--model", "hy4_flash", "--",
                                     "--profile", "turbo", "--kv", form, "--print-effective-config"}, factories);
        // Table forms (int4, nvfp4) name their matrix state; fp8 is not a table form, so the shared refusal names the
        // missing path instead (kv_form_matrix.hpp kForms / refusal_note).
        const std::string_view reason = std::string_view(form) == "fp8" ? "no fp8 KV path" : "contract";
        check(refused.code == 2 && refused.error.find(reason) != std::string::npos &&
                  refused.error.find("\"precision\":\"bf16\"") != std::string::npos,
              std::string("serve refuses unsupported KV form ") + form + ": " + refused.error);
    }

    // ONE RESOLVER: the CLI's parse of the argv and the serve shell's family arguments end with the same bytes.
    for (const auto& args : std::vector<std::vector<std::string>>{
             {}, {"--ctx", "8192", "--max-tokens", "512", "--model-id", "hy"}, {"--model-id", "hy", "--max-tokens", "512", "--ctx", "8192"}}) {
        const auto o = h::parse_options(args);
        const auto cli = h::effective_config(o, h::read_pack_facts(o)).dump() + "\n";
        std::vector<std::string> argv{"serve", "--registry-root", r, "--model", "hy4_flash", "--"};
        argv.insert(argv.end(), args.begin(), args.end());
        argv.emplace_back("--print-effective-config");
        const auto served = invoke(argv, factories);
        check(served.code == 0 && served.out == cli, "CLI = serve effective config: " + served.out + " vs " + cli);
    }
    for (const auto* tier : {"", "exact", "fast", "turbo"}) {
        namespace hp = strix::hy4::profile;
        std::vector<std::string> switches{"--prompt-rows", "2048", "--prompt-rows=0", "--head-q8=0"};
        if (*tier != '\0') switches.insert(switches.end(), {"--profile", tier});
        auto rank_args = switches;
        strix::hy4::apply_model_preset(rank_args);
        strix::profile::Inputs rank;
        const auto native_overrides = strix::hy4::take_profile_options(rank_args, rank);
        check(rank_args.empty() && native_overrides.prompt_rows == 0U && native_overrides.head_q8 == false,
              "native parser preserves explicit off and the last prompt width");
        const auto native = hp::resolve({hp::Device::unknown, hp::Topology::one_node, 8192}, rank);
        std::vector<std::string> argv{"serve", "--registry-root", r, "--model", "hy4_flash", "--", "--ctx", "8192",
                                      "--print-effective-config"};
        argv.insert(argv.end(), switches.begin(), switches.end());
        const auto served = invoke(argv, factories);
        check(served.code == 0, "serve profile inspection: " + served.out + served.error);
        if (served.code == 0) {
            const auto config = sv::parse_json(served.out);
            const auto* resolved = config.find("profile");
            check(resolved && resolved->dump() == sv::parse_json(native->resolution.json()).dump(),
                  "native rank and serve resolve the same tier and equals-spelled overrides without a device");
        }
    }
    {
        namespace hp = strix::hy4::profile;
        namespace sp = strix::profile;
        const hp::Regime regime{hp::Device::gfx1151, hp::Topology::one_node, 8192};
        for (const auto tier : {sp::Name::standard, sp::Name::fast, sp::Name::turbo}) {
            sp::Inputs inputs;
            inputs.profile = tier;
            inputs.env = [](const char*) -> const char* { return nullptr; };
            check(!strix::hy4::forward_profile(hp::resolve(regime, inputs)->resolution).moe_route_bf16,
                  "unqualified compact MoE slot image leaves the incumbent selected");
            inputs.env = [](const char* name) -> const char* {
                return std::string_view(name) == "STRIX_HY4_MOE_ROUTE_BF16" ? "1" : nullptr;
            };
            check(strix::hy4::forward_profile(hp::resolve(regime, inputs)->resolution).moe_route_bf16 ==
                      (tier != sp::Name::standard), "explicit compact MoE slot image is FAST/TURBO only");
        }
        sp::Inputs dense;
        dense.profile = sp::Name::fast;
        dense.env = [](const char* name) -> const char* {
            return std::string_view(name) == "STRIX_HY4_PROMPT_Q8_F16" ? "1" : nullptr;
        };
        const auto candidate = hp::resolve(regime, dense);
        const auto loaded = strix::hy4::forward_profile(candidate->resolution);
        check(loaded.prompt_q8_f16 && loaded.prompt_rows == 4096U, "explicit tiled Q8 chooses the shared window preset");
        dense.cli.emplace_back("prompt_rows", "2048");
        check(strix::hy4::forward_profile(hp::resolve(regime, dense)->resolution).prompt_rows == 2048U,
              "explicit window wins over the Q8 candidate schedule");
        {
            auto pair_inputs = dense;
            pair_inputs.cli.clear();
            const auto pair = hp::resolve({hp::Device::gfx1151, hp::Topology::pair, 8192}, pair_inputs);
            const auto pair_loaded = strix::hy4::forward_profile(pair->resolution);
            check(pair_loaded.prompt_q8_f16 && pair_loaded.prompt_rows == 4096U,
                  "the layer pair admits the tiled Q8 candidate with the shared window preset");
            check(hp::pair_prompt_rows(pair->resolution.profile, 4096U, true, false) == 4096U,
                  "the tiled Q8 candidate takes the layer pair's prompt windows");
        }
        check(hp::pair_prompt_rows(sp::Name::standard, 4096U, false, true) == 0U &&
                  hp::pair_prompt_rows(sp::Name::standard, 4096U, true, true) == 0U,
              "EXACT keeps the layer pair's verify rows (even with an explicit window)");
        check(hp::pair_prompt_rows(sp::Name::fast, 4096U, false, false) == 0U &&
                  hp::pair_prompt_rows(sp::Name::turbo, 4096U, false, false) == 0U,
              "the FAST / TURBO default keeps the layer pair's verify rows");
        check(hp::pair_prompt_rows(sp::Name::fast, 2048U, false, true) == 2048U &&
                  hp::pair_prompt_rows(sp::Name::turbo, 4096U, true, false) == 4096U,
              "an explicit window or the tiled Q8 candidate selects the pair's prompt windows in FAST / TURBO");
        auto tensor = regime;
        tensor.tensor_split = true;
        try {
            (void)hp::resolve(tensor, dense);
            check(false, "TP ranks (CLI --tp-rank and server --tp2) refuse the tiled Q8 candidate in the resolver");
        } catch (const std::invalid_argument&) {}
        {
            sp::Inputs plain;
            plain.profile = sp::Name::fast;
            check(hp::resolve(tensor, plain)->resolution.fingerprint() == hp::resolve(regime, plain)->resolution.fingerprint(),
                  "the TP flag leaves the incumbent FAST resolution unchanged");
        }
        dense.profile = sp::Name::standard;
        try {
            (void)hp::resolve(regime, dense);
            check(false, "EXACT refuses the tiled Q8 arithmetic");
        } catch (const std::invalid_argument&) {}
    }
    for (const auto& switches : std::vector<std::vector<std::string>>{
             {"--head-q8", "10"}, {"--prompt-rows", "2048x"}, {"--prompt-rows", "4294967296"}}) {
        std::vector<std::string> argv{"serve", "--registry-root", r, "--model", "hy4_flash", "--", "--ctx", "8192",
                                      "--print-effective-config"};
        argv.insert(argv.end(), switches.begin(), switches.end());
        const auto served = invoke(argv, factories);
        auto rank_args = switches;
        strix::profile::Inputs rank;
        std::string rank_error;
        try { (void)strix::hy4::take_profile_options(rank_args, rank); }
        catch (const std::invalid_argument& error) { rank_error = error.what(); }
        check(served.code == 2 && !rank_error.empty() && served.error.find(rank_error) != std::string::npos,
              "native rank and serve refuse malformed explicit profile overrides with the same diagnostic");
    }
    // Exact speculative decode: one declaration, the shared default resolver decides for every tier.
    {
        strix::hy4::SpeculationRun run;
        run.block_in_pack = true;
        check(strix::hy4::speculation(run).enabled && strix::hy4::speculation(run).source == "default", "Hy4 MTP is the default with the block");
        run.whole_model = false;
        check(!strix::hy4::speculation(run).enabled && strix::hy4::speculation(run).source == "unavailable", "Hy4 layer split has no block");
        run.whole_model = true;
        run.block_in_pack = false;
        check(strix::hy4::speculation(run).enabled, "Hy4 pack without the block retains lookup");
        run.block_in_pack = true;
        run.no_mtp = true;
        check(strix::hy4::speculation(run).source == "cli-opt-out", "Hy4 --no-mtp");
        run.no_mtp = false;
        run.environment = "0";
        check(strix::hy4::speculation(run).source == "env-opt-out", "Hy4 STRIX_MTP=0");
        run.environment = nullptr;
        run.per_step_route = true;
        check(!strix::hy4::speculation(run).enabled && strix::hy4::speculation(run).source == "explicit-route",
                "Hy4 per-step logits keep the plain steps");
        run.explicit_mtp = true;
        check(strix::hy4::speculation(run).enabled && strix::hy4::speculation(run).source == "explicit", "Hy4 --mtp wins over the per-step route");
    }
    {  // the decode route: the native rank's shared speculation decision (pack facts: the block ships in the pack)
        h::PackFacts with_block;
        with_block.next_token_block = true;
        for (const bool no_mtp : {false, true}) {
            const auto o = h::parse_options(no_mtp ? std::vector<std::string>{"--no-mtp"} : std::vector<std::string>{});
            const auto config = h::effective_config(o, with_block);
            const auto* spec = config.find("speculation");
            strix::hy4::SpeculationRun run;
            run.block_in_pack = true;
            run.no_mtp = no_mtp;
            run.environment = std::getenv(strix::session::speculation_environment);
            const auto native = strix::hy4::speculation(run);
            check(spec && spec->find("enabled") && spec->find("source") &&
                      spec->find("enabled")->dump() == sv::Json(native.enabled).dump() &&
                      spec->find("source")->dump() == sv::Json(std::string(native.source)).dump(),
                  "serve reports the native speculation decision");
        }
        const auto lookup = h::effective_config(h::parse_options(std::vector<std::string>{}), {});
        const auto* none = lookup.find("speculation");
        check(none && none->find("mtp") && none->find("mtp")->dump() == "false",
              "header inspection never reports MTP without an MTP block");
    }
    const auto a = h::effective_config(h::parse_options(std::vector<std::string>{"--ctx", "8192", "--max-tokens", "512"}), {}).dump();
    const auto b = h::effective_config(h::parse_options(std::vector<std::string>{"--max-tokens", "512", "--ctx", "8192"}), {}).dump();
    check(a == b, "argument order does not change the effective config");
}

void request_tests() {
    const auto o = h::parse_options(std::vector<std::string>{"--max-tokens", "77"});
    sv::ApiConfig config;
    h::bind_api(config, o, h::read_pack_facts(o));
    check(config.default_max_tokens == 77U && config.model_id == "hy4-flash" && config.sampling_policy == "reject",
          "bound defaults reject sampling on bindings without score rows");
    check(config.stop_tokens == std::vector<std::uint32_t>{120025U} && config.tool_call_marker == "<tool_call", "bound stop/marker");
    check(config.thinking_off_efforts == std::vector<std::string>{"no_think"}, "no_think closes the reasoning block");

    sv::GenerationQueue queue;
    const auto tokenizer = std::make_shared<ByteTokenizer>();
    sv::ApiService api(config, sv::ApiTokenizerBinding(tokenizer), queue, 8192, false);
    const auto prompt = [&](const std::string& body) { return api.prepare_chat_prompt(sv::parse_json(body)); };
    const std::string user = R"("messages":[{"role":"user","content":"hi"}])";
    const auto render = [](std::optional<std::string> effort, std::optional<bool> thinking) {
        sv::ChatTemplateInput in;
        in.messages = sv::parse_json(R"([{"role":"user","content":"hi"}])");
        in.reasoning_effort = std::move(effort);
        in.enable_thinking = thinking;
        return sv::render_hy4_chat(in);
    };
    {
        const auto p = prompt("{" + user + R"(,"reasoning_effort":"no_think"})");
        check(!p.thinking, "no_think: thinking off for the parse");
        check(tokenizer->decode(p.tokens) == render("no_think", false), "no_think prompt = CLI render");
    }
    {
        const auto p = prompt("{" + user + R"(,"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"no_think"}})");
        check(!p.thinking, "no_think wins over enable_thinking true (the template closes the block)");
    }
    {
        const auto p = prompt("{" + user + R"(,"reasoning_effort":"max"})");
        check(p.thinking && tokenizer->decode(p.tokens) == render("max", std::nullopt), "max: thinking on, prompt = CLI render");
    }
    {
        const auto p = prompt("{" + user + "}");
        check(p.thinking && tokenizer->decode(p.tokens) == render(std::nullopt, std::nullopt), "default high: prompt = CLI render");
        check(tokenizer->decode(p.tokens).find("reasoning_effort:high") != std::string::npos, "default effort high rendered");
    }
    {
        const auto p = prompt("{" + user + R"(,"reasoning_effort":"none"})");
        check(!p.thinking && tokenizer->decode(p.tokens) == render(std::nullopt, false), "none = no_think");
    }
    {  // Other families leave thinking_off_efforts empty: the shared layer keeps its previous behaviour.
        sv::ApiConfig plain = config;
        plain.thinking_off_efforts.clear();
        sv::GenerationQueue q2;
        sv::ApiService other(plain, sv::ApiTokenizerBinding(tokenizer), q2, 8192, false);
        check(other.prepare_chat_prompt(sv::parse_json("{" + user + R"(,"reasoning_effort":"no_think"})")).thinking,
              "empty thinking_off_efforts: unchanged behaviour");
    }
    {  // Tool-call round trip: an assistant call rendered by the bound renderer parses back through the bound parser.
        sv::ChatTemplateInput in;
        in.tools = sv::parse_json(kTools);
        in.add_generation_prompt = false;
        in.messages = sv::parse_json(
            R"([{"role":"user","content":"Weather in Paris?"},{"role":"assistant","reasoning_content":"need the tool","content":"Checking.",)"
            R"("tool_calls":[{"type":"function","function":{"name":"get_weather","arguments":{"city":"Paris","days":2}}}]}])");
        const auto text = config.chat_renderer(in);
        const std::string mid = "<\xef\xbd\x9chy_middle:opensource\xef\xbd\x9c>", end = "<\xef\xbd\x9chy_end:opensource\xef\xbd\x9c>",
                          open = "<think:opensource>";
        const auto at = text.rfind("assistant" + mid);
        const auto stop = text.rfind(end);
        check(at != std::string::npos && stop != std::string::npos && stop > at, "assistant turn rendered");
        if (at != std::string::npos && stop != std::string::npos && stop > at) {
            auto generated = text.substr(at + 9 + mid.size(), stop - at - 9 - mid.size());
            check(generated.rfind(open, 0) == 0, "assistant turn opens the reasoning block");
            generated.erase(0, open.size());
            const auto out = config.output_parser(generated, true, in.tools);
            check(out.reasoning == "need the tool" && out.content == "Checking.", "round trip reasoning/content: " + out.reasoning + "|" + out.content);
            check(out.tool_calls.size() == 1U, "round trip one call");
            if (out.tool_calls.size() == 1U) {
                const auto& call = out.tool_calls.as_array()[0];
                check(call.find("name")->as_string() == "get_weather", "round trip name");
                const auto* args = call.find("arguments");
                check(args && args->find("city")->as_string() == "Paris" && args->find("days")->as_double() == 2.0, "round trip arguments");
            }
        }
    }
}

void placement_tests(const std::filesystem::path& root) {
    namespace md = strix::profile::multi_device;
    const auto model = strix::model_description::load((root / "models/hy4-flash.toml").string());
    const auto policy = md::parse_policy(model);
    strix::device::Topology devices;
    devices.nodes.resize(2);
    for (std::uint32_t rank = 0; rank < 2; ++rank) {
        auto& node = devices.nodes[rank];
        node.id = node.host = "fake" + std::to_string(rank);
        node.rank = rank;
        node.arch = "gfx1151";
        node.memory_gbytes_ps = 200;
    }
    devices.links.push_back({"link", 0, 1, "usb4", 4.0, 30.0, 0.0, "usb4", true, true});
    md::BandReceipt receipt{"fake-identity", "hy4-flash", "hy4_tp_mtp_decode", strix::device::topology_id(devices),
        "usb4auto/channel", "test-layout", "gfx1151", 2048, 2048, 128, 512, 300, 300, 1.5, 1.3, 0.02};
    const auto query = strix::hy4::pair_query(devices, strix::profile::Name::fast, 277, 2048, 300, "usb4auto",
                                             "gfx1151", "test-layout", &receipt);
    const auto verify = [&](const md::Query& q, md::Form want) {
        const auto native = strix::hy4::resolve_pair_placement(model, q);
        const auto served = h::placement_config(model, q);
        check(native.form == want && native.json(policy, q).dump() == served.dump(), "CLI and serve placement parity");
    };
    verify(query, md::Form::tensor);
    check(!md::select(policy, query).ladder_reference.empty(), "TP has a bound execution key");
    auto changed = query;
    changed.phase = md::Phase::prefill;
    verify(changed, md::Form::layers);
    changed = query;
    changed.tier = strix::profile::Name::standard;
    verify(changed, md::Form::layers);
    changed = query;
    changed.tier = strix::profile::Name::turbo;
    verify(changed, md::Form::tensor);
    changed = query;
    // FAST / TURBO decode without a winning receipt: the pair_decode_fast regime (whole-model TP, measured on the pair).
    changed.execution.receipt = nullptr;
    verify(changed, md::Form::tensor);
    changed = query;
    changed.execution.pair = "different-pair";
    verify(changed, md::Form::tensor);
    changed = query;
    changed.execution.link = "usb4auto/staged";
    verify(changed, md::Form::tensor);
    changed = query;
    changed.execution.layout = "different-layout";
    verify(changed, md::Form::tensor);
    changed = query;
    changed.execution.context = 4096;
    verify(changed, md::Form::tensor);
    changed = query;
    changed.prompt_rows = 513;
    verify(changed, md::Form::tensor);
    changed = query;
    changed.execution.decode_tokens = 16;
    verify(changed, md::Form::tensor);
    changed = query;
    changed.devices = 1;
    verify(changed, md::Form::single);
    receipt.speedup = 1.01;
    verify(query, md::Form::tensor);
    receipt.speedup = 1.5;
    receipt.single_speedup = 0.95;
    verify(query, md::Form::tensor);
}

void admission_tests() {
    h::register_family();
    h::register_family();  // idempotent
    const auto* family = strix::find_model_family(h::kArchitecture);
    check(family && family->name == h::kFamily, "hy_v4_flash admitted by hy4_flash");
    if (family) {
        bool refused = false;
        try { family->validate(strix::gguf::FileInfo{}); } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "metadata without the hy_v4_flash keys refused");
        check(family->reader_limits().max_retained_array_elements > 0U, "reader keeps the per-layer arrays the resolver reads");
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const auto root = std::filesystem::temp_directory_path() / "strix-hy4-serve-tests";
        std::error_code ignored;
        std::filesystem::remove_all(root, ignored);
        check(argc == 2, "source fixture root passed");
        if (argc == 2) placement_tests(argv[1]);
        option_tests();
        mixed_round_binding();
        shell_tests(root);
        request_tests();
        admission_tests();
        std::filesystem::remove_all(root, ignored);
    } catch (const std::exception& e) {
        std::cerr << "FAIL: exception " << e.what() << '\n';
        return 1;
    }
    if (failures) return 1;
    std::cout << "hy4_serve_tests PASS\n";
    return 0;
}
