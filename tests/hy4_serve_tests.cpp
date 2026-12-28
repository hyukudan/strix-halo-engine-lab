// Hy4-flash serve binding (host only, no device): the strix-serve shell selects the hy4_flash factory (--list-models,
// --inspect, --family-inspect, --print-effective-config, create refused without a device binding); ONE RESOLVER parity
// (the CLI's parse of an argv and the serve shell's family arguments give byte-identical effective configs); the request
// path through the shared ApiService (reasoning_effort no_think turns thinking off for the output parse, prompt bytes equal
// the CLI render); a tool-call round trip through the bound renderer and parser; GGUF family admission.
#include "hy4/hy4_speculation.hpp"
#include "hy4/serve/session_service.hpp"
#ifdef STRIX_HY4_SERVE_VISION
#include "hy4/serve/hy4_serve_vision.hpp"
#endif
#include "strix/hy4/profile_options.hpp"
#include "strix/env_arms.hpp"
#include "strix/gguf_reader.hpp"
#include "strix/profile/decline.hpp"
#include "strix/profiles/hy4.hpp"
#include "strix/model_family_registry.hpp"
#include "strix/serve/engine.hpp"
#include "hy4/serve/lane_request.hpp"
#include "strix/pair/handshake.hpp"
#include "strix/pair/link_mux.hpp"
#include "strix/pair/window_ring.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/logit_transform_selection.hpp"
#include "strix/serve/replicated_cohort.hpp"
#include "strix/serve/serial_session_service.hpp"
#include "strix/token_sampling.hpp"
#include "strix/session/kv_form_matrix.hpp"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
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
    for (const auto* count : {"9", "16", "32", "64"}) {
        const auto plain = h::parse_options(std::vector<std::string>{"--slots", count, "--no-mtp"});
        const auto plan = h::served_decode(plain, mtp);
        const auto document = h::effective_config(plain, mtp);
        const auto& spec = *document.find("speculation");
        check(plan.wide_cohort && !plan.mtp && !plan.speculation.enabled && plan.verify_rows >= plain.slots &&
                  spec.find("verify_round_rows")->as_int() == plan.verify_rows && !spec.find("shared_row_cost")->as_bool(),
              "turning off mixed drafts preserves all admitted anchors and declines draft pricing");
    }
    try {
        (void)h::parse_options(std::vector<std::string>{"--slots", "65", "--no-mtp"});
        check(false, "mixed rounds refuse slots above kMaxServeSlots (64)");
    } catch (const std::invalid_argument&) {}
    for (const auto* count : {"16", "32", "64"}) {
        const auto pair_wide = h::parse_options(std::vector<std::string>{"--pair-cut", "21", "--rank", "0", "--slots", count});
        const auto pair_plan = h::served_decode(pair_wide, mtp);
        check(pair_plan.wide_cohort && !pair_plan.mtp && !pair_plan.speculation.enabled && pair_plan.verify_rows == pair_wide.slots,
              "layer pair admits wide cohort slots up to kMaxServeSlots under mixed rounds");
    }
    try {
        (void)h::parse_options(std::vector<std::string>{"--pair-cut", "21", "--rank", "0", "--slots", "65"});
        check(false, "layer pair refuses slots above kMaxServeSlots (64)");
    } catch (const std::invalid_argument&) {}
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
    check(o.model_id_given && o.max_tokens_given, "explicit service settings retained");
    check(refused({"--pair-port", "0"}) && refused({"--pair-port", "65536"}), "pair port must fit and be nonzero");
    check(refused({"--prompt-u32", ""}) && refused({"--model-id", ""}), "empty prompt path and model id refused");
    check(refused({"--pair-cut", "0"}) && refused({"--prefix-cache-mb", "-1"}), "invalid pair capacity refused");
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
    check(h::parse_options(std::vector<std::string>{"--slots", "4", "--dfly", "beside"}).dfly == "beside" &&
              h::parse_options(std::vector<std::string>{"--slots", "4", "--dfly", "shard"}).dfly == "shard",
          "DFly2 depends on active lanes, not reserved slots");
    check(refused({"--slots", "4", "--pair-cut", "12", "--rank", "0", "--dfly", "beside"}),
          "a layer split still has no whole-model drafter");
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
    // TP2 prefill route: auto default (window ring when >= 2 full windows), explicit CLI override, env override, refusal without --tp2.
    {
        namespace env = strix::env_arms;
        const auto saved_route = [] {
            const char* v = std::getenv("STRIX_HY4_TP_PREFILL_ROUTE");
            return v ? std::optional<std::string>(v) : std::nullopt;
        }();
        env::set_env("STRIX_HY4_TP_PREFILL_ROUTE", std::nullopt);
        const h::PackFacts facts{.context_length = 8192U, .next_token_block = true};
        const auto tp_auto = h::parse_options(std::vector<std::string>{"--tp2", "--rank", "0"});
        check(tp_auto.prefill_route == "auto" && !tp_auto.prefill_route_given && !tp_auto.prefill_route_from_env,
              "TP2 defaults prefill_route to auto");
        const auto cfg_auto = h::effective_config(tp_auto, facts);
        const auto* pr_auto = cfg_auto.find("values")->find("prefill_route");
        check(pr_auto && pr_auto->find("value")->as_string() == "auto" && pr_auto->find("origin")->as_string() == "builtin",
              "TP2 effective_config reports builtin auto prefill_route");
        for (const auto* r : {"auto", "one", "stages", "ring"}) {
            const auto tp_r = h::parse_options(std::vector<std::string>{"--tp2", "--rank", "1", "--prefill-route", r});
            check(tp_r.prefill_route == r && tp_r.prefill_route_given, std::string("--tp2 --prefill-route ") + r);
            const auto cfg_r = h::effective_config(tp_r, facts);
            const auto* pr = cfg_r.find("values")->find("prefill_route");
            check(pr && pr->find("value")->as_string() == r && pr->find("origin")->as_string() == "cli",
                  std::string("TP2 effective_config reports cli prefill_route ") + r);
        }
        check(refused({"--tp2", "--rank", "0", "--prefill-route", "bogus"}), "invalid --prefill-route refused");
        check(refused({"--prefill-route", "ring"}), "--prefill-route requires --tp2");
        env::set_env("STRIX_HY4_TP_PREFILL_ROUTE", std::string("one"));
        const auto tp_env = h::parse_options(std::vector<std::string>{"--tp2", "--rank", "0"});
        check(tp_env.prefill_route == "one" && !tp_env.prefill_route_given && tp_env.prefill_route_from_env,
              "STRIX_HY4_TP_PREFILL_ROUTE overrides default route");
        const auto cfg_env = h::effective_config(tp_env, facts);
        const auto* pr_env = cfg_env.find("values")->find("prefill_route");
        check(pr_env && pr_env->find("value")->as_string() == "one" &&
                  pr_env->find("origin")->as_string() == "env STRIX_HY4_TP_PREFILL_ROUTE",
              "effective_config records env origin for STRIX_HY4_TP_PREFILL_ROUTE");
        const auto tp_cli_wins = h::parse_options(std::vector<std::string>{"--tp2", "--rank", "0", "--prefill-route", "ring"});
        check(tp_cli_wins.prefill_route == "ring" && tp_cli_wins.prefill_route_given && !tp_cli_wins.prefill_route_from_env,
              "explicit --prefill-route beats STRIX_HY4_TP_PREFILL_ROUTE");
        env::set_env("STRIX_HY4_TP_PREFILL_ROUTE", std::string("invalid"));
        check(refused({"--tp2", "--rank", "0"}), "invalid STRIX_HY4_TP_PREFILL_ROUTE refused under --tp2");
        env::set_env("STRIX_HY4_TP_PREFILL_ROUTE", saved_route);
    }
    // TP2 DeviceExchange opt-in (STRIX_HY4_TP_DEVICE_EXCHANGE): default off preserves incumbent behavior;
    // opt-in allows --transport usb4gpu for A/B with STRIX_TP_CHANNEL=0 and STRIX_DIST_ROUTE_HOST_MAX_BYTES=0.
    {
        namespace env = strix::env_arms;
        const auto saved_de = [] {
            const char* v = strix::envcfg::lookup_unrecorded("STRIX_HY4_TP_DEVICE_EXCHANGE");
            return v ? std::optional<std::string>(v) : std::nullopt;
        }();
        env::set_env("STRIX_HY4_TP_DEVICE_EXCHANGE", std::nullopt);
        const h::PackFacts facts{.context_length = 8192U, .next_token_block = true};
        const auto tp_off = h::parse_options(std::vector<std::string>{"--tp2", "--rank", "0"});
        check(!tp_off.tp_device_exchange, "TP2 DeviceExchange defaults to off");
        const auto cfg_off = h::effective_config(tp_off, facts);
        const auto* de_off = cfg_off.find("values")->find("device_exchange");
        check(de_off && !de_off->find("value")->as_bool() && de_off->find("origin")->as_string() == "builtin",
              "TP2 effective_config reports builtin off device_exchange");
        check(refused({"--tp2", "--rank", "0", "--transport", "usb4gpu"}),
              "--tp2 --transport usb4gpu refused without STRIX_HY4_TP_DEVICE_EXCHANGE=1");
        check(refused({"--slots", "8", "--pair-cut", "21", "--rank", "0", "--transport", "usb4gpu"}),
              "--pair-cut refuses --transport usb4gpu");
        env::set_env("STRIX_HY4_TP_DEVICE_EXCHANGE", std::string("1"));
        const auto tp_on = h::parse_options(std::vector<std::string>{"--tp2", "--rank", "0"});
        check(tp_on.tp_device_exchange && tp_on.transport.empty(), "STRIX_HY4_TP_DEVICE_EXCHANGE=1 enables DeviceExchange");
        const auto tp_gpu = h::parse_options(std::vector<std::string>{"--tp2", "--rank", "1", "--transport", "usb4gpu"});
        check(tp_gpu.tp_device_exchange && tp_gpu.transport == "usb4gpu",
              "STRIX_HY4_TP_DEVICE_EXCHANGE=1 admits --transport usb4gpu");
        const auto cfg_on = h::effective_config(tp_gpu, facts);
        const auto* de_on = cfg_on.find("values")->find("device_exchange");
        check(de_on && de_on->find("value")->as_bool() &&
                  de_on->find("origin")->as_string() == "env STRIX_HY4_TP_DEVICE_EXCHANGE",
              "TP2 effective_config reports env STRIX_HY4_TP_DEVICE_EXCHANGE when enabled");
        check(refused({"--slots", "8", "--pair-cut", "21", "--rank", "0", "--transport", "usb4gpu"}),
              "--pair-cut still refuses --transport usb4gpu even with STRIX_HY4_TP_DEVICE_EXCHANGE=1");
        env::set_env("STRIX_HY4_TP_DEVICE_EXCHANGE", saved_de);
    }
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
                const auto plan = h::served_decode(tp, facts);
                check(plan.tensor_contract() == 3U && plan.load_mtp() == (tp.pair_rank == 0U) &&
                          spec.find("mtp_resident")->as_bool() == plan.load_mtp(),
                      "the HTTP tensor ranks agree on verification and only rank 0 loads the MTP block");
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
            check(h::served_decode(tp, facts).tensor_contract() == 0U && !h::served_decode(tp, facts).load_mtp(),
                  "plain tensor verification has no resident MTP block on either rank");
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
    // Dual-role TP2 (--cluster-group / --cluster-leader-url): full TURBO + DFly2/MTP drafters on BOTH ranks,
    // tp_ep2_active() refusal via ClusterReplicaPlan::complete(), and strict CLI validation.
    {
        check(refused({"--cluster-group", "hy4-tp2"}), "--cluster-group refused without --tp2");
        check(refused({"--tp2", "--rank", "0", "--cluster-group", ""}), "empty --cluster-group refused");
        check(refused({"--tp2", "--rank", "1", "--cluster-group", "hy4-tp2"}),
              "--cluster-group on rank 1 requires --cluster-leader-url");
        check(refused({"--tp2", "--rank", "0", "--cluster-group", "hy4-tp2", "--cluster-leader-url", "http://127.0.0.1:8080"}),
              "--cluster-leader-url refused on rank 0");
        check(refused({"--tp2", "--rank", "1", "--cluster-group", "hy4-tp2", "--cluster-leader-url", "ftp://127.0.0.1:8080"}),
              "invalid --cluster-leader-url scheme refused");

        const h::PackFacts facts{.context_length = 8192U, .next_token_block = true};
        const auto r0 = h::parse_options(std::vector<std::string>{
            "--tp2", "--rank", "0", "--profile", "turbo", "--cluster-group", "hy4-tp2"});
        const auto r1 = h::parse_options(std::vector<std::string>{
            "--tp2", "--rank", "1", "--profile", "turbo", "--cluster-group", "hy4-tp2",
            "--cluster-leader-url", "http://10.0.0.1:8080"});
        const auto d0 = h::served_decode(r0, facts);
        const auto d1 = h::served_decode(r1, facts);
        check(d0.drafts_here && d1.drafts_here && d0.load_mtp() && d1.load_mtp(),
              "dual-role --tp2 loads full MTP + DFly2 drafters on BOTH rank 0 and rank 1");
        const auto cfg1 = h::effective_config(r1, facts);
        const auto* spec1 = cfg1.find("speculation");
        check(spec1 && spec1->find("drafter_rank")->as_string() == "both" &&
                  spec1->find("whole_drafter_required")->as_bool() && spec1->find("mtp_resident")->as_bool(),
              "dual-role rank 1 effective_config publishes drafter_rank=both and mtp_resident=true");
        check(cfg1.find("values")->find("cluster_group")->find("value")->as_string() == "hy4-tp2",
              "dual-role effective_config publishes cluster_group");

        // Guard ClusterReplicaPlan::complete() cleanly against tp_ep2_active().
        const auto plan_ok = h::hy4_tp_replica_plan(0x11ULL, 0x22ULL, /*tp_ep2_active=*/false);
        const auto plan_ep2 = h::hy4_tp_replica_plan(0x11ULL, 0x22ULL, /*tp_ep2_active=*/true);
        check(plan_ok.complete() && plan_ok.whole_weights, "full weights replica plan is complete");
        check(!plan_ep2.whole_weights && !plan_ep2.complete(),
              "tp_ep2_active() marks ClusterReplicaPlan incomplete (refuses dual-role)");
        check(h::hy4_tp_whole_drafter(true, true, true, true, true),
              "whole_drafter admits full MTP + DFly2 on both ranks");
        check(!h::hy4_tp_whole_drafter(true, true, false, true, true),
              "whole_drafter refuses missing MTP when expected");
        check(!h::hy4_tp_whole_drafter(true, true, true, true, false),
              "whole_drafter refuses missing DFly2 when expected");
        check(h::hy4_tp_whole_drafter(false, false, false, false, false),
              "whole_drafter admits plain decode when speculation is off");
    }
    // One node: lane retention (--prefix-cache-mb / --sessions) is supported; pair flags stay refused by name.
    const auto refusal = [](std::vector<std::string> a) -> std::string {
        try { (void)h::parse_options(a); } catch (const std::invalid_argument& error) { return error.what(); }
        return {};
    };
    {
        const auto one_cache = h::parse_options(std::vector<std::string>{"--prefix-cache-mb", "64"});
        check(one_cache.prefix_cache_mb == 64U && !one_cache.sessions && one_cache.slots == 1U,
              "one-node --prefix-cache-mb accepted with 1 slot");
        const auto one_sessions = h::parse_options(std::vector<std::string>{"--slots", "4", "--prefix-cache-mb", "128", "--sessions"});
        check(one_sessions.prefix_cache_mb == 128U && one_sessions.sessions && one_sessions.slots == 4U,
              "one-node --prefix-cache-mb --sessions accepted with multiple slots");
        const h::PackFacts facts{.context_length = 4096U, .next_token_block = true};
        const auto cfg_cache = h::effective_config(one_cache, facts);
        const auto* vals = cfg_cache.find("values");
        check(vals && vals->find("prefix_cache_mb") && vals->find("prefix_cache_mb")->find("value")->as_int() == 64 &&
                  vals->find("prefix_cache_mb")->find("origin")->as_string() == "cli" &&
                  vals->find("sessions") && !vals->find("sessions")->find("value")->as_bool(),
              "one-node effective_config reports prefix_cache_mb and sessions");
        const auto cfg_plain = h::effective_config(h::parse_options(std::vector<std::string>{}), facts);
        check(cfg_plain.find("values")->find("prefix_cache_mb") == nullptr,
              "one-node effective_config omits prefix_cache_mb when retention is off");
    }
    check(refusal({"--sessions"}).find("--sessions requires --prefix-cache-mb") != std::string::npos &&
              refusal({"--prefix-cache-mb", "0", "--sessions"}).find("--sessions requires --prefix-cache-mb") != std::string::npos &&
              refusal({"--rank", "0"}).find("pair flags require") != std::string::npos,
          "one-node --sessions without budget and pair flags are refused by name");
    // --vision: accepted on one node, refused when empty or with --pair-cut / --tp2; omitted keeps text effective_config identical.
    {
        const auto vis = h::parse_options(std::vector<std::string>{"--vision", "path/to/vit"});
        check(vis.vision == "path/to/vit", "--vision PATH parsed");
        check(refusal({"--vision"}).find("missing") != std::string::npos || refused({"--vision"}), "--vision missing value refused");
        check(refusal({"--vision", ""}).find("--vision") != std::string::npos, "--vision empty value refused");
        check(refusal({"--vision", "v", "--tp2", "--rank", "0"}).find("--vision requires one-node") != std::string::npos,
              "--vision refused with --tp2");
        check(refusal({"--vision", "v", "--pair-cut", "21", "--rank", "0", "--slots", "2"}).find("--vision requires one-node") != std::string::npos,
              "--vision refused with --pair-cut");
        const h::PackFacts facts{.context_length = 4096U, .next_token_block = true};
        const auto cfg_vis = h::effective_config(vis, facts);
        const auto* v_entry = cfg_vis.find("values")->find("vision");
        check(v_entry && v_entry->find("value")->as_string() == "path/to/vit" &&
                  v_entry->find("origin")->as_string() == "cli",
              "effective_config records --vision when set");
        const auto cfg_text = h::effective_config(h::parse_options(std::vector<std::string>{}), facts);
        check(cfg_text.find("values")->find("vision") == nullptr,
              "effective_config omits vision key when --vision is unset (text-only unchanged)");
    }
    // Slots above one: pf_mha is supported directly on each slot's latent ring, so no pf_mha decline is emitted.
    {
        const h::PackFacts facts{.context_length = 4096U, .next_token_block = true};
        const auto config = h::effective_config(
            h::parse_options(std::vector<std::string>{"--slots", "4", "--profile", "fast", "--dfly", "off"}), facts);
        check(config.find("profile_declines") == nullptr,
              "FAST with several slots enables pf_mha without a prefill decline");
        check(h::effective_config(h::parse_options(std::vector<std::string>{"--profile", "fast"}), facts)
                      .find("profile_declines") == nullptr &&
                  h::effective_config(h::parse_options(std::vector<std::string>{"--slots", "4", "--profile", "exact"}), facts)
                      .find("profile_declines") == nullptr,
              "one slot and EXACT keep the incumbent effective configuration document");
    }
}

void pack_stop_tests() {
    namespace gg = strix::gguf;
    gg::FileInfo info;
    info.metadata.resize(3);
    info.metadata[0].key = "general.architecture";
    info.metadata[0].string_value = h::kArchitecture;
    info.metadata[1].key = "tokenizer.chat_template";
    info.metadata[1].string_value = "set HYTK = 'opensource' reasoning_effort not in ['high']";
    auto& eos = info.metadata[2];
    eos.key = "tokenizer.ggml.eos_token_id";
    const auto admitted = [&] {
        try { return h::pack_facts({}, info).dialect_from_pack; }
        catch (const std::invalid_argument&) { return false; }
        catch (const std::out_of_range&) { return false; }
    };
    eos.type = gg::ValueType::int32;
    eos.signed_value = 120025;
    check(admitted(), "signed template EOS");
    eos.signed_value = 42;
    check(!admitted(), "wrong signed EOS");
    eos.signed_value = -1;
    check(!admitted(), "negative EOS");
    eos.signed_value.reset();
    eos.type = gg::ValueType::uint32;
    eos.unsigned_value = 120025U;
    check(admitted(), "unsigned template EOS");
    eos.unsigned_value = 42U;
    check(!admitted(), "wrong unsigned EOS");
    eos.type = gg::ValueType::uint64;
    eos.unsigned_value = (1ULL << 32U) + 120025U;
    check(!admitted(), "oversized EOS cannot wrap to a valid stop");

    // Model TOML default_context validation against pack facts.context_length (identical to --ctx) and CLI precedence.
    eos.type = gg::ValueType::uint32;
    eos.unsigned_value = 120025U;
    info.metadata.resize(4);
    info.metadata[3].key = std::string(h::kArchitecture) + ".context_length";
    info.metadata[3].type = gg::ValueType::uint64;
    info.metadata[3].unsigned_value = 65536U;
    {
        h::Options omitted;
        const auto pf = h::pack_facts(omitted, info);
        check(pf.context_length == 65536U && h::effective_context(omitted, pf) == 65536U,
              "omitted default_context keeps pack context_length");
        const auto cfg = h::effective_config(omitted, pf);
        check(cfg.find("values")->find("ctx")->find("value")->as_int() == 65536 &&
                  cfg.find("values")->find("ctx")->find("origin")->as_string() == "pack",
              "omitted default_context reports pack origin");

        h::Options model_dc;
        model_dc.default_context = 32768U;
        const auto pf_dc = h::pack_facts(model_dc, info);
        check(h::effective_context(model_dc, pf_dc) == 32768U,
              "valid default_context applies when --ctx is omitted");
        const auto cfg_dc = h::effective_config(model_dc, pf_dc);
        check(cfg_dc.find("values")->find("ctx")->find("value")->as_int() == 32768 &&
                  cfg_dc.find("values")->find("ctx")->find("origin")->as_string() == "model",
              "valid default_context reports model origin");

        h::Options cli_override = h::parse_options(std::vector<std::string>{"--ctx", "8192"});
        cli_override.default_context = 32768U;
        const auto pf_cli = h::pack_facts(cli_override, info);
        check(h::effective_context(cli_override, pf_cli) == 8192U,
              "explicit --ctx overrides default_context");
        const auto cfg_cli = h::effective_config(cli_override, pf_cli);
        check(cfg_cli.find("values")->find("ctx")->find("value")->as_int() == 8192 &&
                  cfg_cli.find("values")->find("ctx")->find("origin")->as_string() == "cli",
              "explicit --ctx reports cli origin");

        h::Options cli_zero = h::parse_options(std::vector<std::string>{"--ctx", "0"});
        cli_zero.default_context = 32768U;
        const auto pf_zero = h::pack_facts(cli_zero, info);
        check(h::effective_context(cli_zero, pf_zero) == 65536U,
              "explicit --ctx 0 restores pack context_length over default_context");
        const auto cfg_zero = h::effective_config(cli_zero, pf_zero);
        check(cfg_zero.find("values")->find("ctx")->find("value")->as_int() == 65536 &&
                  cfg_zero.find("values")->find("ctx")->find("origin")->as_string() == "pack",
              "explicit --ctx 0 reports pack origin");

        h::Options too_large;
        too_large.default_context = 131072U;
        bool rejected = false;
        try { (void)h::pack_facts(too_large, info); }
        catch (const std::invalid_argument& e) {
            rejected = std::string(e.what()).find("default_context 131072 exceeds the pack's context_length 65536") !=
                       std::string::npos;
        }
        check(rejected, "default_context exceeding pack context_length is rejected identically to --ctx");

        // Explicit --ctx within pack bounds succeeds even if model default_context exceeds pack context_length.
        h::Options cli_saves = h::parse_options(std::vector<std::string>{"--ctx", "16384"});
        cli_saves.default_context = 131072U;
        check(h::effective_context(cli_saves, h::pack_facts(cli_saves, info)) == 16384U,
              "explicit --ctx wins over an oversized default_context");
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
    {
        const auto v41_policy = hy::block_drafter_policy("hy4.1-flash");
        check(!v41_policy.block && v41_policy.block_sidecar == "official/model-00132-of-00132.safetensors",
              "hy4.1-flash block policy disables auto DFly2 and points to v4.1 shard");
        const auto v41_file = root / v41_policy.block_sidecar;
        std::filesystem::create_directories(v41_file.parent_path());
        write(v41_file, "v4.1 discovery fixture");
        check(!hy::resolve_block_drafter({}, checkpoint, true, v41_policy).enabled() &&
                  hy::resolve_block_drafter({}, checkpoint, true, v41_policy).source == DrafterSource::not_requested,
              "hy4.1-flash block=false suppresses auto DFly2 discovery");
        check(!hy::resolve_block_drafter("beside", checkpoint, true, v41_policy).enabled(),
              "hy4.1-flash block=false suppresses beside discovery");
        check(hy::resolve_block_drafter("named", checkpoint, true, v41_policy).path == "named",
              "hy4.1-flash explicit DFly2 path still passed to loader for validation");
        const auto desc_policy = hy::block_drafter_policy(strix::model_description::parse(
            "name = \"custom-alias\"\n[drafter.policy]\nblock = false\nblock_sidecar = \"custom/shard.safetensors\"\n"));
        check(!desc_policy.block && desc_policy.block_sidecar == "custom/shard.safetensors",
              "block_drafter_policy reads [drafter.policy] directly from ModelDescription");
        const auto int4_policy = hy::block_drafter_policy("hy4.1-flash-int4");
        check(int4_policy.block && int4_policy.block_sidecar == "model-00132-of-00132.safetensors",
              "hy4.1-flash-int4 block policy enables auto DFly2 and points to local shard-132");
        const auto int4_dir = root / "hf_int4_ckpt";
        std::filesystem::create_directories(int4_dir);
        const auto int4_shard = int4_dir / int4_policy.block_sidecar;
        write(int4_shard, "v4.1 int4 discovery fixture");
        const auto int4_auto = hy::resolve_block_drafter({}, int4_dir, true, int4_policy);
        check(int4_auto.enabled() && int4_auto.source == DrafterSource::beside_model &&
                  std::filesystem::path(int4_auto.path) == int4_shard,
              "hy4.1-flash-int4 auto-discovers model-00132-of-00132.safetensors inside HF checkpoint dir");
        check(hy::resolve_block_drafter("off", int4_dir, true, int4_policy).source == DrafterSource::off,
              "hy4.1-flash-int4 rollback via --dfly off");
    }
    {
        const h::PackFacts facts{.context_length = 4096U, .next_token_block = true};
        auto slots = h::parse_options(std::vector<std::string>{"--gguf", checkpoint.string(), "--slots", "4", "--profile", "fast"});
        const auto mixed = h::effective_config(slots, facts);
        const auto& spec = *mixed.find("speculation");
        check(spec.find("block_source")->as_string() == "beside-model" && spec.find("block_max_live")->as_int() == 1 &&
                  mixed.find("profile_declines")->size() == 1 && mixed.dump().find(hy::dfly_live_decline) != std::string::npos,
              "discovered block records only its conditional multi-lane decline (pf_mha is enabled across slots)");
        slots.dfly = "off";
        check(h::effective_config(slots, facts).dump().find(hy::dfly_live_decline) == std::string::npos,
              "explicit block opt-out is not a live-width decline");
        slots.dfly.clear();
        slots.no_mtp = true;
        check(h::effective_config(slots, facts).dump().find("block_max_live") == std::string::npos,
              "master opt-out disables multi-slot discovery");
    }
    std::filesystem::create_directories(root / "models");
    write(root / "models" / "registry.toml",
          "schema = \"strix-registry/v1\"\n\n[models.hy4_flash]\nname = \"hy4-flash\"\ndescription = \"models/hy4-flash.toml\"\n"
          "family = \"hy4_flash\"\ncmake = \"\"\nprofile_tag = \"hy4\"\nallow_pending_env = \"\"\ndefaults = []\napps = []\nadapter = []\n\n"
          "[models.hy4_1_flash]\nname = \"hy4.1-flash\"\ndescription = \"models/hy4.1-flash.toml\"\n"
          "family = \"hy4_flash\"\ncmake = \"\"\nselect = \"exact\"\nprofile_tag = \"hy4\"\nallow_pending_env = \"\"\ndefaults = []\napps = []\nadapter = []\n");
    write(root / "models" / "hy4-flash.toml", "name = \"hy4-flash\"\nschema = \"strix-model/v1\"\n");
    write(root / "models" / "hy4.1-flash.toml", "name = \"hy4.1-flash\"\nschema = \"strix-model/v1\"\n");
    sv::ServiceFactories factories;
    h::install_session_service(factories);
    const std::string r = root.string();

    const auto list = invoke({"serve", "--registry-root", r, "--list-models"}, factories);
    check(list.code == 0 && list.out.find("hy4_flash\thy4-flash\thy4_flash\tbuilt") != std::string::npos &&
              list.out.find("hy4_1_flash\thy4.1-flash\thy4_flash\tbuilt") != std::string::npos,
          "list-models: " + list.out + list.error);
    const auto inspect = invoke({"serve", "--registry-root", r, "--model", "hy4_flash", "--inspect"}, factories);
    check(inspect.code == 0 && inspect.out == "hy4_flash\thy4-flash\thy4_flash\tmodels/hy4-flash.toml\tbuilt\n", "inspect: " + inspect.out + inspect.error);
    const auto inspect41 = invoke({"serve", "--registry-root", r, "--model", "hy4_1_flash", "--inspect"}, factories);
    check(inspect41.code == 0 && inspect41.out == "hy4_1_flash\thy4.1-flash\thy4_flash\tmodels/hy4.1-flash.toml\tbuilt\n",
          "inspect hy4.1-flash: " + inspect41.out + inspect41.error);
    const auto family41 = invoke({"serve", "--registry-root", r, "--model", "hy4_1_flash", "--family-inspect"}, factories);
    check(family41.code == 0 && family41.out.find("models/hy4.1-flash.toml") != std::string::npos &&
              family41.out.find("\"model_id\":{\"value\":\"hy4.1-flash\",\"origin\":\"builtin\"}") != std::string::npos,
          "family-inspect hy4.1-flash: " + family41.out + family41.error);
    const auto override41 = invoke({"serve", "--registry-root", r, "--model", "hy4_1_flash", "--",
                                    "--model-id", "custom-hy41", "--print-effective-config"}, factories);
    check(override41.code == 0 &&
              override41.out.find("\"model_id\":{\"value\":\"custom-hy41\",\"origin\":\"cli\"}") != std::string::npos,
          "model-id override hy4.1-flash: " + override41.out + override41.error);
    {
        // Model TOML default_context through strix-serve shell:
        // omitted keeps incumbent (0 / unresolved), valid applies when --ctx omitted, --ctx overrides, invalid rejected.
        const auto dc_root = root / "default_ctx_fixture";
        std::filesystem::create_directories(dc_root / "models");
        write(dc_root / "models" / "registry.toml",
              "schema = \"strix-registry/v1\"\n\n[models.hy4_dc]\nname = \"hy4-dc\"\n"
              "description = \"models/hy4-dc.toml\"\nfamily = \"hy4_flash\"\ncmake = \"\"\n"
              "profile_tag = \"hy4\"\nallow_pending_env = \"\"\ndefaults = []\napps = []\nadapter = []\n");
        const std::string dr = dc_root.string();

        write(dc_root / "models" / "hy4-dc.toml",
              "schema = \"strix-model/v1\"\nname = \"hy4-dc\"\n");
        const auto omitted = invoke({"serve", "--registry-root", dr, "--model", "hy4_dc", "--",
                                     "--print-effective-config"}, factories);
        check(omitted.code == 0 &&
                  omitted.out.find("\"ctx\":{\"value\":0,\"origin\":\"unresolved\"}") != std::string::npos,
              "omitted default_context keeps incumbent serve config: " + omitted.out + omitted.error);

        write(dc_root / "models" / "hy4-dc.toml",
              "schema = \"strix-model/v1\"\nname = \"hy4-dc\"\ndefault_context = 32768\n");
        const auto applied = invoke({"serve", "--registry-root", dr, "--model", "hy4_dc", "--",
                                     "--print-effective-config"}, factories);
        check(applied.code == 0 &&
                  applied.out.find("\"ctx\":{\"value\":32768,\"origin\":\"model\"}") != std::string::npos,
              "valid default_context applies when --ctx omitted: " + applied.out + applied.error);

        const auto overridden = invoke({"serve", "--registry-root", dr, "--model", "hy4_dc", "--",
                                        "--ctx", "8192", "--print-effective-config"}, factories);
        check(overridden.code == 0 &&
                  overridden.out.find("\"ctx\":{\"value\":8192,\"origin\":\"cli\"}") != std::string::npos,
              "explicit --ctx overrides TOML default_context: " + overridden.out + overridden.error);

        for (const auto* bad_line : {"default_context = 0\n", "default_context = -1\n",
                                     "default_context = \"8192\"\n", "default_context = 4096.0\n",
                                     "default_context = true\n"}) {
            write(dc_root / "models" / "hy4-dc.toml",
                  std::string("schema = \"strix-model/v1\"\nname = \"hy4-dc\"\n") + bad_line);
            const auto bad_res = invoke({"serve", "--registry-root", dr, "--model", "hy4_dc", "--",
                                         "--print-effective-config"}, factories);
            check(bad_res.code == 2 &&
                      bad_res.error.find("default_context must be a positive integer") != std::string::npos,
                  std::string("strix-serve rejects invalid ") + bad_line + ": " + bad_res.error);
        }
    }
    {
        // Even with --model-id overridden to an arbitrary alias and a v4.0 sidecar beside the pack,
        // the registry-derived hy4.1-flash policy (block=false) suppresses auto DFly2 discovery.
        auto opt = h::parse_options(std::vector<std::string>{"--gguf", checkpoint.string(), "--model-id", "otro"});
        opt.block_drafter_policy_enabled = false;
        opt.block_drafter_policy_sidecar = "official/model-00132-of-00132.safetensors";
        const auto cfg = h::effective_config(opt, h::PackFacts{.context_length = 4096U, .next_token_block = true});
        check(cfg.find("speculation")->find("block_source")->as_string() == "not-requested",
              "registry-derived block=false policy ignores --model-id alias");
    }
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
            // router-f16-wmma-v1: off unless named, and only FAST / TURBO run it (EXACT refuses or ignores it).
            inputs.env = [](const char*) -> const char* { return nullptr; };
            check(!strix::hy4::forward_profile(hp::resolve(regime, inputs)->resolution).pf_router_wmma,
                  "unqualified prompt router WMMA leaves the exact router selected");
            inputs.env = [](const char* name) -> const char* {
                return std::string_view(name) == "STRIX_HY4_PF_ROUTER_WMMA" ? "1" : nullptr;
            };
            const auto router = hp::resolve(regime, inputs);
            if (tier == sp::Name::standard)
                check(!router || !strix::hy4::forward_profile(router->resolution).pf_router_wmma,
                      "EXACT never runs the prompt router WMMA");
            else
                check(router && strix::hy4::forward_profile(router->resolution).pf_router_wmma,
                      "explicit prompt router WMMA runs under FAST/TURBO");
            // pf_w4a4_int4 and pf_router_bf16_hilo: opt-in in FAST/TURBO, refused in EXACT.
            for (const auto& [lever_name, env_key] : std::array<std::pair<const char*, const char*>, 2>{
                     {{"pf_w4a4_int4", "STRIX_HY4_PF_W4A4_INT4"},
                      {"pf_router_bf16_hilo", "STRIX_HY4_PF_ROUTER_BF16_HILO"}}}) {
                inputs.env = [](const char*) -> const char* { return nullptr; };
                const auto base_res = hp::resolve(regime, inputs);
                const auto* base_entry = base_res->find(lever_name);
                check(base_entry && base_entry->value == "0" && base_entry->status == sp::Status::builtin,
                      std::string(lever_name) + " defaults to builtin 0 when unset");
                inputs.env = [env_key](const char* name) -> const char* {
                    return std::string_view(name) == env_key ? "1" : nullptr;
                };
                if (tier == sp::Name::standard) {
                    bool refused_exact = false;
                    try {
                        (void)hp::resolve(regime, inputs);
                    } catch (const std::invalid_argument&) {
                        refused_exact = true;
                    }
                    check(refused_exact, std::string(env_key) + "=1 is refused in EXACT");
                    inputs.env = [env_key](const char* name) -> const char* {
                        return std::string_view(name) == env_key ? "0" : nullptr;
                    };
                    const auto off_res = hp::resolve(regime, inputs);
                    check(off_res && off_res->find(lever_name)->value == "0",
                          std::string(env_key) + "=0 is accepted in EXACT");
                } else {
                    const auto opt_res = hp::resolve(regime, inputs);
                    check(opt_res && opt_res->find(lever_name)->value == "1" &&
                              opt_res->resolution.fingerprint() != base_res->resolution.fingerprint(),
                          std::string(env_key) + "=1 is admitted in FAST/TURBO and updates fingerprint");
                }
                inputs.env = [env_key](const char* name) -> const char* {
                    return std::string_view(name) == env_key ? "bogus" : nullptr;
                };
                bool refused_bad = false;
                try {
                    (void)hp::resolve(regime, inputs);
                } catch (const std::invalid_argument&) {
                    refused_bad = true;
                }
                check(refused_bad, std::string(env_key) + "=bogus throws invalid_argument");
            }
        }
        // TP2 exchange_hello prefill contract bits (W4A4, W4A4_RULE, HILO): non-overlapping & fail-closed on mismatch.
        {
            const auto off_bits = hp::tp_prefill_hello_bits(false, nullptr, false);
            const auto w4_amax = hp::tp_prefill_hello_bits(true, "amax", false);
            const auto w4_clip = hp::tp_prefill_hello_bits(true, "mse_clip", false);
            const auto w4_s16 = hp::tp_prefill_hello_bits(true, "mse_s16", false);
            const auto hilo_on = hp::tp_prefill_hello_bits(false, nullptr, true);
            const auto both_on = hp::tp_prefill_hello_bits(true, "mse_clip", true);
            check(off_bits == 0ULL && (w4_amax & 0x1FFFULL) == 0ULL && (w4_clip & 0x1FFFULL) == 0ULL &&
                      (w4_s16 & 0x1FFFULL) == 0ULL && (hilo_on & 0x1FFFULL) == 0ULL,
                  "TP2 prefill hello bits sit above legacy contract[8] bits 0..12");
            check(w4_amax != off_bits && w4_amax != w4_clip && w4_clip != w4_s16 && w4_amax != w4_s16 &&
                      hilo_on != off_bits && both_on == (w4_clip | hilo_on),
                  "TP2 prefill hello bits uniquely encode W4A4, W4A4_RULE, and HILO");
            bool bad_rule = false;
            try {
                (void)hp::tp_prefill_hello_bits(true, "invalid_rule", false);
            } catch (const std::invalid_argument&) {
                bad_rule = true;
            }
            check(bad_rule, "invalid STRIX_HY4_PF_W4A4_RULE is rejected");

            const auto exchange_bits = [](std::uint64_t r0_bits, std::uint64_t r1_bits) -> bool {
                strix::pair::PairHello h0{};
                strix::pair::PairHello h1{};
                h0.protocol = 0x48345431U;
                h0.rank = 0U;
                h1.protocol = 0x48345431U;
                h1.rank = 1U;
                h0.contract[8] = r0_bits;
                h1.contract[8] = r1_bits;
                try {
                    (void)strix::pair::exchange_hello(h0, [&](std::span<const std::byte>, std::span<std::byte> in) {
                        std::memcpy(in.data(), &h1, sizeof(h1));
                    });
                    return true;
                } catch (const std::exception&) {
                    return false;
                }
            };
            check(exchange_bits(both_on, both_on), "matching TP2 W4A4+rule+HILO hello bits succeed");
            check(!exchange_bits(w4_amax, off_bits), "mismatched TP2 W4A4 bit is refused by exchange_hello");
            check(!exchange_bits(w4_amax, w4_clip), "mismatched TP2 W4A4_RULE (amax vs mse_clip) is refused");
            check(!exchange_bits(w4_clip, w4_s16), "mismatched TP2 W4A4_RULE (mse_clip vs mse_s16) is refused");
            check(!exchange_bits(hilo_on, off_bits), "mismatched TP2 HILO bit is refused by exchange_hello");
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
        check(hp::pair_prompt_rows(sp::Name::fast, 4096U, false, false) == 4096U &&
                  hp::pair_prompt_rows(sp::Name::turbo, 4096U, false, false) == 4096U,
              "FAST / TURBO enable the layer pair's prompt windows by default");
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

// Publish one byte per token so both multibyte text and every marker cross
// delivery boundaries. Exercise the actual serial owner and HTTP parser.
struct ScriptEngine final : sv::GenerationEngine {
    explicit ScriptEngine(std::string suffix, bool samples, bool transforms = false, bool budget = false)
        : suffix_(std::move(suffix)), samples_(samples), transforms_(transforms), budget_(budget) {}
    std::uint64_t context_tokens() const override { return 8192U; }
    bool supports_sampling() const override { return samples_; }
    bool supports_logit_transforms() const override { return transforms_; }
    bool supports_sampled_transforms() const override { return samples_ && transforms_; }
    bool supports_thinking_budget() const override { return budget_; }
    bool supports_sampled_thinking_budget() const override { return samples_ && budget_; }
    std::vector<std::string> constraint_execution_routes() const override {
        return transforms_ || budget_ ? std::vector<std::string>{"serial-host"} : std::vector<std::string>{};
    }
    sv::GenerationStats generate(sv::GenerationJob& job) override {
        const auto prompt = ByteTokenizer{}.decode(job.prompt);
        const auto tag = [&](const char* name) { return "<" + std::string(name) + suffix_ + ">"; };
        std::string text;
        if (prompt.find("reasoning_effort:no_think") == std::string::npos)
            text = "  caf\xc3\xa9 \xe6\x9d\xb1 \n\t  " + tag("/think") + "\n ";
        text += "Done \xf0\x9f\x8c\x8d!";
        if (prompt.find("TOOL") != std::string::npos)
            text += " \n  " + tag("tool_calls") + tag("tool_call") + "get_weather" + tag("arg_key") +
                    "city" + tag("/arg_key") + tag("arg_value") + "Paris" + tag("/arg_value") +
                    tag("/tool_call") + tag("/tool_calls");
        sv::GenerationStats stats;
        stats.prompt_tokens = job.prompt.size();
        if (job.sampling.temperature > 0) {
            if (!samples_ || job.sampling.seed != 42U) throw std::logic_error("wrong serial sampling policy");
            stats.sampling = "sampling-v1";
        }
        if (job.on_admitted) job.on_admitted();
        for (const char c : text) {
            const std::uint32_t token = static_cast<unsigned char>(c);
            if (!job.on_tokens(std::span(&token, 1))) break;
            ++stats.generated_tokens;
        }
        stats.finish = "stop";
        if (job.constraint && (job.constraint->thinking || job.constraint->transform.active())) {
            sv::ConstraintVerdict verdict;
            verdict.status = "complete";
            verdict.accepting = true;
            verdict.execution = "serial-host";
            verdict.profile_rows = stats.generated_tokens;
            stats.constraint = std::move(verdict);
        }
        return stats;
    }
    std::string suffix_;
    bool samples_;
    bool transforms_ = false;
    bool budget_ = false;
};

struct Capture final : sv::HttpResponseWriter {
    using Headers = std::vector<std::pair<std::string, std::string>>;
    int status = 0;
    std::string body;
    void send(int code, std::string_view, std::string_view data, const Headers&) override { status = code; body = data; }
    bool begin_stream(int code, std::string_view, const Headers&) override { status = code; return true; }
    bool write(std::string_view data) override { body += data; return true; }
    void end_stream() override {}
    bool client_gone() const override { return false; }
};

std::pair<std::string, std::string> stream_text(const std::string& stream) {
    std::string reason, answer, line;
    std::istringstream input(stream);
    while (std::getline(input, line)) {
        if (!line.starts_with("data: ") || line == "data: [DONE]") continue;
        const auto event = sv::parse_json(line.substr(6U));
        check(!event.find("error"), "no SSE error event");
        if (const auto* choices = event.find("choices"); choices && choices->size()) {
            const auto* delta = choices->as_array().front().find("delta");
            if (!delta) continue;
            if (const auto* r = delta->find("reasoning_content")) reason += r->as_string();
            if (const auto* a = delta->find("content"); a && a->is_string()) answer += a->as_string();
        } else if (const auto* delta = event.find("delta")) {
            const auto type = event.find("type")->as_string();
            if (type == "response.reasoning_text.delta") reason += delta->as_string();
            if (type == "response.output_text.delta") answer += delta->as_string();
            if (type == "content_block_delta") {
                if (const auto* r = delta->find("thinking")) reason += r->as_string();
                if (const auto* a = delta->find("text")) answer += a->as_string();
            }
        }
    }
    return {reason, answer};
}

void streaming_tests() {
    const auto options = h::parse_options(std::vector<std::string>{"--max-tokens", "512"});
    const std::string user = R"("messages":[{"role":"user","content":"Hi"}])";
    const std::string chat = "/v1/chat/completions";
    const std::string reason = "caf\xc3\xa9 \xe6\x9d\xb1", answer = "Done \xf0\x9f\x8c\x8d!";
    for (const auto* suffix : {":opensource", ":pack-42", ""}) {
        const bool samples = *suffix != '\0';
        h::PackFacts facts;
        if (samples) facts.dialect.suffix = suffix;
        sv::ApiConfig config;
        h::bind_api(config, options, facts);
        check(config.reasoning_end_marker == "</think" + facts.dialect.suffix + ">", "dialect end marker");
        sv::SerialSessionService service(config, std::make_shared<ByteTokenizer>(),
                                         std::make_unique<ScriptEngine>(facts.dialect.suffix, samples));
        std::jthread owner([&](std::stop_token stop) {
            const std::stop_callback shutdown(stop, [&] { service.runtime().shutdown(); });
            service.runtime().run();
        });
        const auto call = [&](const std::string& path, const std::string& fields, int status = 200) {
            sv::HttpRequest request;
            request.method = fields.empty() ? "GET" : "POST";
            request.target = request.path = path;
            request.headers.emplace_back("content-type", "application/json");
            if (!fields.empty()) request.body = "{" + fields + "}";
            Capture response;
            service.handle(request, response);
            check(response.status == status, path + " expected HTTP " + std::to_string(status) + " got " +
                      std::to_string(response.status) + " " + response.body.substr(0, 256));
            return response.body;
        };
        const auto caps = sv::parse_json(call("/v1/capabilities", ""));
        check(caps.find("sampling")->find("sample")->as_bool() == samples && !caps.find("logit_transforms"),
              "serial HTTP advertises the native sampler and refuses unsupported transforms");
        const auto response = call(chat, user + R"(,"temperature":0.8,"seed":42)", samples ? 200 : 400);
        call(chat, user + R"(,"logit_bias":{"3":2})", 400);
        if (!samples) continue;
        const auto buffered = sv::parse_json(response);
        const auto& message = *buffered.find("choices")->as_array().front().find("message");
        check(message.find("reasoning_content")->as_string() == reason && message.find("content")->as_string() == answer,
              "buffered serial request preserves typed reasoning and UTF-8 content");
        const auto streamed = [&](const std::string& path, const std::string& fields, bool thinking = true) {
            const auto body = call(path, fields + R"(,"stream":true)");
            const auto [r, a] = stream_text(body);
            check(r == (thinking ? reason : "") && a == answer, path + " streamed fields match buffered output: " + r + "|" + a);
            return body;
        };
        streamed(chat, user + R"(,"temperature":0.8,"seed":42)");
        streamed(chat, user + R"(,"reasoning_effort":"no_think")", false);
        streamed("/v1/responses", R"("input":"Hi")");
        streamed("/v1/messages", user + R"(,"max_tokens":512,"thinking":{"type":"enabled"})");
        const auto tools = std::string(R"("messages":[{"role":"user","content":"TOOL"}],"tools":)") + kTools;
        const auto tool_stream = streamed(chat, tools);
        check(tool_stream.find("get_weather") != std::string::npos && tool_stream.find("Paris") != std::string::npos &&
                  tool_stream.find("<tool_call") == std::string::npos, "the tool frame stays out of text deltas");
    }
    // Verify --slots 1 serial engine advertising logit_transforms + thinking_budget accepts penalties and
    // thinking-budget-v1 with HY4's dialect closing marker without HTTP 400.
    {
        struct MarkerTokenizer final : sv::ApiTokenizer {
            std::string marker;
            explicit MarkerTokenizer(std::string m) : marker(std::move(m)) {}
            std::vector<std::uint32_t> encode(std::string_view text, bool) const override {
                std::vector<std::uint32_t> out;
                for (const char c : text) out.push_back(static_cast<unsigned char>(c));
                return out;
            }
            std::string decode(std::span<const std::uint32_t> ids, bool = false) const override {
                std::string out;
                for (const auto id : ids) {
                    if (id == 300U) out += marker;
                    else if (id < 256U) out.push_back(static_cast<char>(id));
                }
                return out;
            }
            std::string token_bytes(std::uint32_t id) const override {
                if (id == 300U) return marker;
                if (id < 256U) return std::string(1U, static_cast<char>(id));
                return {};
            }
            std::size_t vocab_size() const override { return 120832U; }
            std::uint32_t eos_token() const override { return 120025U; }
            TokenType type(std::uint32_t id) const override {
                return (id == 300U || id == eos_token()) ? TokenType::control : TokenType::normal;
            }
            std::uint32_t find(std::string_view text) const override {
                if (text == marker) return 300U;
                if (text.size() == 1U) return static_cast<unsigned char>(text[0]);
                return eos_token();
            }
        };
        const auto serial_options = h::parse_options({});
        h::PackFacts facts;
        facts.dialect.suffix = ":opensource";
        sv::ApiConfig config;
        h::bind_api(config, serial_options, facts);
        sv::SerialSessionService service(config, std::make_shared<MarkerTokenizer>(config.reasoning_end_marker),
                                         std::make_unique<ScriptEngine>(facts.dialect.suffix, true, true, true));
        std::jthread owner([&](std::stop_token stop) {
            const std::stop_callback shutdown(stop, [&] { service.runtime().shutdown(); });
            service.runtime().run();
        });
        const auto call = [&](const std::string& path, const std::string& fields, int status = 200) {
            sv::HttpRequest request;
            request.method = fields.empty() ? "GET" : "POST";
            request.target = request.path = path;
            request.headers.emplace_back("content-type", "application/json");
            if (!fields.empty()) request.body = "{" + fields + "}";
            Capture response;
            service.handle(request, response);
            check(response.status == status, path + " expected HTTP " + std::to_string(status) + " got " +
                      std::to_string(response.status) + " " + response.body.substr(0, 256));
            return response.body;
        };
        const auto caps = sv::parse_json(call("/v1/capabilities", ""));
        check(caps.find("penalties")->as_bool() && caps.find("logit_bias")->as_bool() &&
                  caps.find("thinking_budget")->as_bool() &&
                  caps.find("thinking_budget_policy")->as_string() == "thinking-budget-v1" &&
                  caps.find("sampling")->find("sampled_transforms")->as_bool() &&
                  caps.find("sampling")->find("sampled_thinking_budget")->as_bool(),
              "serial --slots 1 capabilities advertise penalties, logit_bias, and thinking-budget-v1 with HY4 marker");
        (void)call(chat, user + R"(,"repetition_penalty":1.1,"presence_penalty":0.2,"frequency_penalty":0.1)", 200);
        (void)call(chat, user + R"(,"temperature":0.8,"seed":42,"repetition_penalty":1.1,"thinking_policy":"thinking-budget-v1","thinking_budget_tokens":64)", 200);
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

// ---- the --tp2 Lane's request lifecycle (hip_session.cpp Lane over lane_request.hpp) ----

// In-memory two-rank transport: whole messages, in order, per direction (tests/replicated_cohort_tests.cpp's form).
struct Wire {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::vector<std::byte>> q[2];
    bool aborted = false;
    std::string why;
};
class QueueTransport final : public strix::dist::Transport {
public:
    QueueTransport(std::shared_ptr<Wire> wire, int rank) : wire_(std::move(wire)), rank_(rank) {}
    void send(std::span<const std::byte> message) override {
        std::lock_guard lock(wire_->m);
        if (wire_->aborted) throw std::runtime_error("link aborted: " + wire_->why);
        wire_->q[1 - rank_].emplace_back(message.begin(), message.end());
        wire_->cv.notify_all();
    }
    void receive(std::span<std::byte> message) override {
        std::unique_lock lock(wire_->m);
        wire_->cv.wait(lock, [&] { return wire_->aborted || !wire_->q[rank_].empty(); });
        if (wire_->q[rank_].empty()) throw std::runtime_error("link aborted: " + wire_->why);
        auto got = std::move(wire_->q[rank_].front());
        wire_->q[rank_].pop_front();
        if (got.size() != message.size()) throw std::runtime_error("message size mismatch");
        std::memcpy(message.data(), got.data(), got.size());
    }
    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override {
        send(out);
        receive(in);
    }
    std::string name() const override { return "test-queue"; }
    bool supports_peer_abort() const noexcept override { return true; }
    void abort(const std::string& why) override {
        std::lock_guard lock(wire_->m);
        if (!wire_->aborted) wire_->why = why;
        wire_->aborted = true;
        wire_->cv.notify_all();
    }
    [[nodiscard]] bool aborted() {
        std::lock_guard lock(wire_->m);
        return wire_->aborted;
    }

private:
    std::shared_ptr<Wire> wire_;
    int rank_;
};

constexpr std::uint32_t kLaneVocab = 23, kLaneRows = 4, kLaneContext = 64;

// Deterministic scores of the next id after `ctx`: one clear maximum, the rest spread so a sampled draw usually differs.
std::vector<float> lane_logits(const std::vector<std::uint32_t>& ctx) {
    const std::uint32_t a = ctx.empty() ? 0U : ctx.back();
    const auto n = static_cast<std::uint32_t>(ctx.size());
    std::vector<float> out(kLaneVocab);
    for (std::uint32_t i = 0; i < kLaneVocab; ++i)
        out[i] = static_cast<float>((a * 7U + n * 3U + i * 5U) % 11U) * 0.25F;
    out[(a * 5U + 1U + n) % kLaneVocab] = 4.0F;
    return out;
}
std::uint32_t lane_argmax(const std::vector<std::uint32_t>& ctx) {
    const auto l = lane_logits(ctx);
    return static_cast<std::uint32_t>(std::ranges::max_element(l) - l.begin());
}
std::string join_ids(std::span<const std::uint32_t> v) {
    std::string out;
    for (const auto x : v) out += std::to_string(x) + ',';
    return out;
}

// The Hy4 TP Lane's protocol on a fake forward: the same LaneRequest / prompt_anchor / speculative_window the HIP Lane
// binds, one whole-model lane per rank. Every forward and commit is logged: under ReplicatedCohort the lead and the
// follower must log the same sequence (they are collectives on the device).
class FakeTpLane final : public sv::CohortBackend {
public:
    std::uint32_t lanes() const override { return 1U; }
    std::uint32_t rows_per_forward() const override { return kLaneRows; }
    std::uint32_t max_positions() const override { return kLaneContext; }
    bool prefill_emits_first() const override { return true; }
    bool supports_final_logits() const override { return true; }
    bool samples_on_device() const override { return true; }
    std::uint32_t prefill_top(std::uint32_t) override { return anchor_; }
    std::uint32_t max_window(std::uint32_t) const override {
        return h::speculative_window(ctx_.size(), kLaneRows, kLaneContext);
    }
    void bind_sampler(std::uint32_t, const std::shared_ptr<strix::TokenSampler>& sampler) override {
        request_.bind_sampler(sampler);
    }
    void bind_score_selection(std::uint32_t) override { request_.bind_score_selection(); }
    void prefill(std::uint32_t, std::span<const std::uint32_t> tokens, bool first) override {
        const auto selection = request_.take_prompt();
        if (!first) throw std::logic_error("whole prompts only");
        if (on_prefill) on_prefill();
        pending_ = false;
        verified_ = false;
        ctx_.assign(tokens.begin(), tokens.end());
        scores_ = lane_logits(ctx_);
        request_.remember(selection, scores_);
        score_reads.push_back(!request_.prompt_logits().empty());
        target_only.push_back(selection.target_only());
        anchor_ = h::prompt_anchor(scores_, selection.sampler.get(), tokens.size());
        anchors.push_back(anchor_);
        log.push_back("P:" + join_ids(tokens));
    }
    void verify(std::span<const sv::CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        if (groups.size() != 1U) throw std::logic_error("one verify group");
        if (pending_) throw std::logic_error("forward_rows before commit_rows of the previous pass");
        pending_ = true;
        verified_ = true;
        window_.assign(tokens.begin(), tokens.end());
        auto c = ctx_;
        for (std::size_t r = 0; r < tokens.size(); ++r) {
            c.push_back(tokens[r]);
            top[r] = lane_argmax(c);
        }
        scores_ = lane_logits(c);
        log.push_back("V:" + join_ids(tokens));
    }
    std::span<const float> read_final_logits(std::uint32_t) override {
        return verified_ ? std::span<const float>(scores_) : request_.prompt_logits();
    }
    std::uint32_t sample_final(std::uint32_t lane, strix::TokenSampler& sampler, std::uint64_t position) override {
        return sampler.decide(read_final_logits(lane), position, nullptr).token;
    }
    void commit(std::span<const std::uint32_t> keep) override {
        if (!pending_) throw std::logic_error("commit without a pass");
        ctx_.insert(ctx_.end(), window_.begin(), window_.begin() + keep.front());
        pending_ = false;
        log.push_back("C:" + std::to_string(keep.front()));
    }
    void discard_verify() override {
        pending_ = false;
        log.push_back("D");
    }
    void release(std::uint32_t) override {
        request_.release();
        verified_ = false;
        pending_ = false;
        log.push_back("R");
    }

    std::vector<std::string> log;
    std::vector<std::uint32_t> anchors;
    std::vector<bool> score_reads, target_only;
    std::function<void()> on_prefill;

private:
    h::LaneRequest request_;
    std::vector<std::uint32_t> ctx_, window_;
    std::vector<float> scores_;
    std::uint32_t anchor_ = 0;
    bool pending_ = false, verified_ = false;
};

sv::CohortRequest lane_request(std::uint64_t id, std::vector<std::uint32_t> prompt, std::uint32_t n, bool sampled) {
    sv::CohortRequest r;
    r.id = id;
    r.prompt = std::move(prompt);
    r.max_tokens = n;
    if (sampled) {
        r.sampling.temperature = 1.5F;
        r.sampling.seed = 4242U + static_cast<std::uint32_t>(id);
        r.sampler_options.request_identity = 77U + id;
    }
    return r;
}

std::vector<std::uint32_t> greedy_ids(std::vector<std::uint32_t> ctx, std::uint32_t n) {
    std::vector<std::uint32_t> out;
    while (out.size() < n) {
        out.push_back(lane_argmax(ctx));
        ctx.push_back(out.back());
    }
    return out;
}

void lane_request_tests() {
    // The binding ends with the prompt that takes it, or with the release when no prompt took it.
    h::LaneRequest request;
    strix::TokenSamplingPolicy policy;
    policy.temperature = 1.0F;
    auto sampler = std::make_shared<strix::TokenSampler>(policy);
    request.bind_sampler(sampler);
    check(request.bound(), "lane request: a sampled request binds its sampler");
    check(request.take_prompt().sampler == sampler, "lane request: the prompt takes the bound sampler");
    check(!request.take_prompt().sampler, "lane request: the next (greedy) prompt sees no sampler");
    request.bind_sampler(sampler);
    request.release();
    check(!request.bound() && !request.take_prompt().sampler, "lane request: release drops an untaken binding");
    request.bind_score_selection();
    check(request.bound() && request.take_prompt().target_only() && !request.bound(), "one-shot host selection");
    request.bind_score_selection();
    request.release();
    check(!request.take_prompt().target_only() && request.prompt_logits().empty(), "cancel before prefill drops the selector");

    // The anchor: the first maximum without a sampler, the sampler's draw at the prompt length with one.
    const std::vector<float> tie{1.0F, 3.0F, 3.0F, 0.5F};
    check(h::prompt_anchor(tie, nullptr, 4U) == 1U, "prompt anchor: the first maximum without a sampler");
    const auto scores = lane_logits({3U, 9U, 1U});
    const auto drawn = h::prompt_anchor(scores, sampler.get(), 3U);
    check(drawn == strix::sample_token_row(scores, {}, sampler->policy(), sampler->uniforms(3U, false).plain),
          "prompt anchor: the sampler's draw at the prompt length");

    // End-of-context guard: full windows while a pass and a look-ahead fit, one row (plain decode) after.
    check(h::speculative_window(0U, 8U, 64U) == 8U, "speculative window: an empty lane verifies full windows");
    check(h::speculative_window(48U, 8U, 64U) == 8U, "speculative window: the last full window");
    check(h::speculative_window(49U, 8U, 64U) == 1U, "speculative window: one row near the context end");
    check(h::speculative_window(63U, 8U, 64U) == 1U, "speculative window: one row at the last position");
}

// Sampled request, then a greedy one, on the same long-lived TP lane pair: the sampled request's sampler reaches the
// lead's lane through ReplicatedCohort::bind_sampler (its first id is the sampler's draw over the prompt's logits, which
// the lane keeps only when bound), the greedy request's first id is the first maximum on both ranks (no stale sampler
// on the lead), its ids are plain greedy decode, and the lead and the follower run the same forward / commit sequence.
void lane_lockstep_tests() {
    auto wire = std::make_shared<Wire>();
    QueueTransport t0(wire, 0), t1(wire, 1);
    FakeTpLane lead, follow;
    std::string follower_error;
    std::thread follower([&] {
        try {
            (void)sv::follow_cohort(follow, t1);
        } catch (const std::exception& e) {
            follower_error = e.what();
        }
    });
    const std::vector<std::uint32_t> sampled_prompt{3U, 9U, 1U, 7U}, greedy_prompt{5U, 2U, 8U};
    std::vector<sv::CohortResult> results;
    std::string lead_error;
    try {
        sv::ReplicatedCohort replica(lead, t0);
        sv::CohortConfig config;
        config.sampled_drafts = false;
        sv::CohortDecoder decoder(replica, config);
        decoder.set_fake_clock(1.0);
        decoder.submit(lane_request(1U, sampled_prompt, 6U, true));
        decoder.run();
        for (auto& r : decoder.take_finished()) results.push_back(std::move(r));
        decoder.submit(lane_request(2U, greedy_prompt, 12U, false));
        decoder.run();
        for (auto& r : decoder.take_finished()) results.push_back(std::move(r));
        // CohortSession transfers the sampler to the transform and clears the
        // request policy. Rank 0 still needs the scores of the very first row.
        const auto transform = [&](unsigned id, bool sample, unsigned forced) {
            auto request = lane_request(id, greedy_prompt, 5U, sample);
            sv::LogitTransform policy;
            policy.bias.emplace_back(forced, 80.0);
            request.sampling.top_k = 1U;
            auto sampler = sample ? std::make_shared<strix::TokenSampler>(request.sampling, request.sampler_options) : nullptr;
            auto selector = std::make_shared<sv::LogitTransformSelection>(policy, request.prompt, sampler);
            request.sampling = {};
            request.selection = selector;
            request.selection_reads_logits = true;
            decoder.submit(std::move(request));
            decoder.run();
            const auto done = decoder.take_finished();
            if (forced >= kLaneVocab) {
                check(done.size() == 1U && !done.front().error.empty() && done.front().ids.empty() &&
                          selector->selected() == 0U && selector->reply_counts().empty(),
                      "a refused transform publishes no tokens or penalty history");
            } else {
                check(done.size() == 1U && done.front().error.empty() && done.front().ids == std::vector<std::uint32_t>(5U, forced) &&
                          selector->selected() == 5U && selector->reply_counts().at(forced) == 5U,
                      "TP transform selects the first and all later ids, publishing each decision once");
            }
        };
        transform(3U, false, 21U);
        transform(4U, true, kLaneVocab);
        transform(5U, true, 22U);
        decoder.submit(lane_request(6U, greedy_prompt, 7U, false));
        decoder.run();
        const auto retry = decoder.take_finished();
        check(retry.size() == 1U && retry.front().ids == greedy_ids(greedy_prompt, 7U) && retry.front().error.empty(),
              "plain greedy after a refusal and a sampled transform starts with fresh state");
        replica.close();
    } catch (const std::exception& e) {  // e.g. a sampled first id read from an empty prompt row
        lead_error = e.what();
        t0.abort(lead_error);  // the follower leaves follow_cohort
    }
    follower.join();
    check(lead_error.empty(), "tp lane lockstep: the lead served the requests (" + lead_error + ")");
    check(follower_error.empty(), "tp lane lockstep: the follower ends at close (" + follower_error + ")");
    check(results.size() == 2U && results[0].error.empty() && results[1].error.empty(), "tp lane lockstep: both served");
    if (results.size() == 2U) {
        const auto sampled = lane_request(1U, sampled_prompt, 6U, true);
        const strix::TokenSampler expected(sampled.sampling, sampled.sampler_options);
        const auto draw =
            expected.decide_uncounted(lane_logits(sampled_prompt), sampled_prompt.size(), nullptr).token;
        auto serial = sampled_prompt;
        for (unsigned i = 0; i < 6U; ++i)
            serial.push_back(expected.decide_uncounted(lane_logits(serial), serial.size(), nullptr).token);
        check(results[0].ids == std::vector<std::uint32_t>(serial.end() - 6, serial.end()),
              "all fixed-seed sampled ids match the serial score-row reference");
        check(!results[0].ids.empty() && results[0].ids.front() == draw,
              "tp lane lockstep: the sampled request's first id is the sampler's draw over the prompt's logits");
        check(!lead.anchors.empty() && lead.anchors.front() == draw,
              "tp lane lockstep: the sampler reaches the lead's lane (its anchor is the same draw)");
        check(!follow.anchors.empty() && follow.anchors.front() == lane_argmax(sampled_prompt),
              "tp lane lockstep: the follower is never bound (first maximum)");
        check(results[1].ids == greedy_ids(greedy_prompt, 12U), "tp lane lockstep: greedy after sampled = plain greedy ids");
        check(!results[1].ids.empty() && results[1].ids.front() == lane_argmax(greedy_prompt),
              "tp lane lockstep: the greedy request's first id is the first maximum");
    }
    check(lead.score_reads == std::vector<bool>{true, false, true, true, true, false} &&
              lead.target_only == std::vector<bool>{false, false, true, true, true, false} &&
              follow.score_reads == std::vector<bool>(6U, false) && lead.read_final_logits(0U).empty(),
          "only a deciding sampler or transform retains prompt scores, and only through release");
    check(lead.anchors.size() == 6U && follow.anchors.size() == 6U && lead.anchors.back() == follow.anchors.back(),
          "tp lane lockstep: both ranks hold the same greedy anchor");
    check(!lead.log.empty() && lead.log == follow.log, "tp lane lockstep: the same forward / commit sequence on both ranks");
    std::size_t passes = 0;
    for (const auto& entry : lead.log) passes += entry.starts_with("V:") ? 1U : 0U;
    check(passes != 0U, "tp lane lockstep: the requests ran verify passes");
}

// A lead prefill failure after the call reached the follower (whose prefill is a collective: it waits for the lead):
// the link aborts, the follower leaves its collective at once and the request fails as a backend failure.
void lane_prefill_failure_tests() {
    auto wire = std::make_shared<Wire>();
    QueueTransport t0(wire, 0), t1(wire, 1);
    FakeTpLane lead, follow;
    lead.on_prefill = [] { throw std::runtime_error("lead drafter allocation failed"); };
    follow.on_prefill = [&] {
        std::byte unused{};
        t1.receive({&unused, 1});  // the follower's half of the prompt's gathers
    };
    std::string follower_error;
    std::thread follower([&] {
        try {
            (void)sv::follow_cohort(follow, t1);
        } catch (const std::exception& e) {
            follower_error = e.what();
        }
    });
    std::vector<sv::CohortResult> results;
    {
        sv::ReplicatedCohort replica(lead, t0);
        sv::CohortDecoder decoder(replica, sv::CohortConfig{});
        decoder.set_fake_clock(1.0);
        decoder.submit(lane_request(1U, {5U, 2U, 8U}, 4U, false));
        decoder.run();
        results = decoder.take_finished();
        replica.close();
    }
    follower.join();
    check(t0.aborted(), "tp lane prefill failure: the lead aborts the link");
    check(follower_error == "link aborted: lead drafter allocation failed",
          "tp lane prefill failure: the follower leaves its collective (" + follower_error + ")");
    check(results.size() == 1U && !results.front().error.empty(), "tp lane prefill failure: the request fails");
}

// End-to-end TP2 served ring prefill + mid-prefill cancellation over the SAME transport shared by ReplicatedCohort:
// exercises ReplicatedCohort::prefill_request -> CohortPrefillScope::cancelled -> LinkMux -> ring::prefill.
class FakeRingTpLane final : public sv::CohortBackend {
public:
    FakeRingTpLane(strix::dist::Transport& link, unsigned rank, std::uint32_t win_rows, std::uint32_t layers)
        : link_(link), rank_(rank), win_rows_(win_rows), layers_(layers) {}
    std::uint32_t lanes() const override { return 1U; }
    std::uint32_t rows_per_forward() const override { return kLaneRows; }
    std::uint32_t max_positions() const override { return kLaneContext; }
    bool prefill_emits_first() const override { return true; }
    bool supports_final_logits() const override { return true; }
    bool samples_on_device() const override { return true; }
    std::uint32_t prefill_top(std::uint32_t) override { return anchor_; }
    std::uint32_t max_window(std::uint32_t) const override {
        return h::speculative_window(ctx_.size(), kLaneRows, kLaneContext);
    }
    void bind_sampler(std::uint32_t, const std::shared_ptr<strix::TokenSampler>& sampler) override {
        request_.bind_sampler(sampler);
    }
    void bind_score_selection(std::uint32_t) override { request_.bind_score_selection(); }
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        prefill_impl(lane, tokens, first, nullptr);
    }
    void prefill_request(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first,
                         const sv::CohortPrefillScope& scope) override {
        prefill_impl(lane, tokens, first, scope.cancelled);
    }
    void verify(std::span<const sv::CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        if (groups.size() != 1U || pending_) throw std::logic_error("invalid verify state");
        pending_ = true;
        verified_ = true;
        window_.assign(tokens.begin(), tokens.end());
        auto c = ctx_;
        for (std::size_t r = 0; r < tokens.size(); ++r) {
            c.push_back(tokens[r]);
            top[r] = lane_argmax(c);
        }
        scores_ = lane_logits(c);
        log.push_back("V:" + join_ids(tokens));
    }
    std::span<const float> read_final_logits(std::uint32_t) override {
        return verified_ ? std::span<const float>(scores_) : request_.prompt_logits();
    }
    std::uint32_t sample_final(std::uint32_t lane, strix::TokenSampler& sampler, std::uint64_t position) override {
        return sampler.decide(read_final_logits(lane), position, nullptr).token;
    }
    void commit(std::span<const std::uint32_t> keep) override {
        if (!pending_) throw std::logic_error("commit without verify");
        ctx_.insert(ctx_.end(), window_.begin(), window_.begin() + keep.front());
        pending_ = false;
        log.push_back("C:" + std::to_string(keep.front()));
    }
    void discard_verify() override { pending_ = false; }
    void release(std::uint32_t) override {
        request_.release();
        verified_ = false;
        pending_ = false;
        log.push_back("R");
    }

    std::vector<std::string> log;
    std::uint32_t ring_runs = 0, ring_cancels = 0, one_runs = 0;
    std::function<void(std::size_t, std::uint32_t)> on_ring_layer;

private:
    void prefill_impl(std::uint32_t, std::span<const std::uint32_t> tokens, bool first,
                      const std::function<bool()>* cancelled) {
        namespace layers_ns = strix::pair::layers;
        namespace ring = strix::pair::ring;
        const auto selection = request_.take_prompt();
        if (!first) throw std::logic_error("whole prompts only");
        pending_ = false;
        verified_ = false;
        const auto ws = layers_ns::windows(tokens.size(), win_rows_);
        if (ws.size() >= 2U) {
            const std::uint64_t identity = layers_ns::fnv(14695981039346656037ULL, tokens);
            std::vector<std::uint32_t> cache(tokens.size(), 0U);
            ring::Ops ops;
            ops.run = [&](std::size_t k, const layers_ns::Window& w, std::uint32_t l) {
                if (on_ring_layer) on_ring_layer(k, l);
                for (std::uint32_t i = 0; i < w.rows; ++i) cache[w.start + i] = tokens[w.start + i] ^ (l + 1U);
            };
            ops.bytes = [](const layers_ns::Window& w, std::uint32_t) { return std::size_t{w.rows} * sizeof(std::uint32_t); };
            ops.save = [&](const layers_ns::Window& w, std::uint32_t, std::span<std::byte> out) {
                std::memcpy(out.data(), cache.data() + w.start, out.size());
            };
            ops.load = [&](const layers_ns::Window& w, std::uint32_t, std::span<const std::byte> in) {
                std::memcpy(cache.data() + w.start, in.data(), in.size());
            };
            if (cancelled && *cancelled) ops.cancelled = *cancelled;
            ring::Stats rs;
            {
                strix::pair::LinkMux mux(
                    [this](std::span<const std::byte> d) { link_.send(d); },
                    [this](std::span<std::byte> d) { link_.receive(d); },
                    [this](const std::string& why) { link_.abort(why); }, 1U, std::size_t{128});
                const ring::Link lk{[&mux](std::span<const std::byte> d) { mux.send(0U, d); },
                                    [&mux](std::span<std::byte> d) { mux.receive(0U, d); },
                                    [&mux](const std::string& why) { mux.abort(why); }};
                rs = ring::prefill(ws, layers_, rank_, identity, lk, ops, 2U);
                mux.close();
            }
            if (rs.cancelled) {
                ++ring_cancels;
                ctx_.clear();
                scores_.clear();
                anchor_ = 0U;
                log.push_back("P:CANCEL");
                return;
            }
            // Verify every token's cache row arrived intact from both ranks.
            for (std::size_t i = 0; i < tokens.size(); ++i)
                if (cache[i] != (tokens[i] ^ layers_)) throw std::runtime_error("ring cache mismatch");
            ++ring_runs;
        } else {
            ++one_runs;
        }
        ctx_.assign(tokens.begin(), tokens.end());
        scores_ = lane_logits(ctx_);
        request_.remember(selection, scores_);
        anchor_ = h::prompt_anchor(scores_, selection.sampler.get(), tokens.size());
        log.push_back("P:" + join_ids(tokens));
    }

    strix::dist::Transport& link_;
    unsigned rank_;
    std::uint32_t win_rows_, layers_;
    h::LaneRequest request_;
    std::vector<std::uint32_t> ctx_, window_;
    std::vector<float> scores_;
    std::uint32_t anchor_ = 0;
    bool pending_ = false, verified_ = false;
};

void lane_ring_prefill_and_cancel_tests() {
    auto wire = std::make_shared<Wire>();
    QueueTransport t0(wire, 0), t1(wire, 1);
    FakeRingTpLane lead(t0, 0U, 4U, 4U), follow(t1, 1U, 4U, 4U);
    std::string follower_error;
    std::thread follower([&] {
        try {
            (void)sv::follow_cohort(follow, t1);
        } catch (const std::exception& e) {
            follower_error = e.what();
        }
    });
    const std::vector<std::uint32_t> long_prompt1{1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U, 10U};  // 3 windows of 4
    const std::vector<std::uint32_t> long_prompt2{11U, 12U, 13U, 14U, 15U, 16U, 17U, 18U};   // 2 windows of 4
    const std::vector<std::uint32_t> short_prompt{4U, 7U, 2U};                               // 1 window -> Route::one
    std::vector<sv::CohortResult> results;
    std::string lead_error;
    try {
        sv::ReplicatedCohort replica(lead, t0);
        sv::CohortConfig config;
        config.sampled_drafts = false;
        sv::CohortDecoder decoder(replica, config);
        decoder.set_fake_clock(1.0);

        // 1. Normal ring prefill + decode
        decoder.submit(lane_request(1U, long_prompt1, 5U, false));
        decoder.run();
        for (auto& r : decoder.take_finished()) results.push_back(std::move(r));

        // 2. Mid-prefill cancellation inside ring::prefill on rank 0 (transport must stay alive!)
        std::atomic<bool> cancel_flag{false};
        lead.on_ring_layer = [&](std::size_t, std::uint32_t l) {
            if (l == 1U) cancel_flag.store(true, std::memory_order_relaxed);
        };
        auto req_cancel = lane_request(2U, long_prompt2, 5U, false);
        req_cancel.cancelled = [&cancel_flag] { return cancel_flag.load(std::memory_order_relaxed); };
        decoder.submit(std::move(req_cancel));
        decoder.run();
        lead.on_ring_layer = nullptr;
        for (auto& r : decoder.take_finished()) results.push_back(std::move(r));

        // 3. Full ring prefill immediately after mid-prefill cancellation on the SAME pair link
        decoder.submit(lane_request(3U, long_prompt2, 6U, false));
        decoder.run();
        for (auto& r : decoder.take_finished()) results.push_back(std::move(r));

        // 4. Short prompt falls back to Route::one on the same TP lane
        decoder.submit(lane_request(4U, short_prompt, 4U, false));
        decoder.run();
        for (auto& r : decoder.take_finished()) results.push_back(std::move(r));

        // 5. Sampled request over ring prefill matches serial fixed-seed sampler
        decoder.submit(lane_request(5U, long_prompt1, 5U, true));
        decoder.run();
        for (auto& r : decoder.take_finished()) results.push_back(std::move(r));

        replica.close();
    } catch (const std::exception& e) {
        lead_error = e.what();
        t0.abort(lead_error);
    }
    follower.join();
    check(lead_error.empty(), "tp ring serve: lead succeeded (" + lead_error + ")");
    check(follower_error.empty(), "tp ring serve: follower ended cleanly (" + follower_error + ")");
    check(!t0.aborted(), "tp ring serve: mid-prefill cancellation kept shared transport alive");
    check(lead.ring_runs == 3U && follow.ring_runs == 3U, "tp ring serve: both ranks ran 3 ring prefills");
    check(lead.ring_cancels == 1U && follow.ring_cancels == 1U, "tp ring serve: both ranks cancelled 1 ring prefill cleanly");
    check(lead.one_runs == 1U && follow.one_runs == 1U, "tp ring serve: both ranks ran 1 fallback one-node prefill");
    check(lead.log == follow.log, "tp ring serve: lead and follower stayed in exact lockstep across ring + cancel + reuse");
    check(results.size() == 5U, "tp ring serve: all 5 requests completed");
    if (results.size() == 5U) {
        check(results[0].error.empty() && results[0].ids == greedy_ids(long_prompt1, 5U),
              "tp ring serve: request 1 ring prefill matches single-node greedy");
        check(results[1].error.empty() && results[1].cancelled && results[1].finish == "cancelled" && results[1].ids.empty(),
              "tp ring serve: request 2 cancelled mid-prefill cleanly with no tokens emitted");
        check(results[2].error.empty() && results[2].ids == greedy_ids(long_prompt2, 6U),
              "tp ring serve: request 3 after cancel matches single-node greedy");
        check(results[3].error.empty() && results[3].ids == greedy_ids(short_prompt, 4U),
              "tp ring serve: request 4 short prompt matches single-node greedy");
        const auto sampled_req = lane_request(5U, long_prompt1, 5U, true);
        const strix::TokenSampler expected(sampled_req.sampling, sampled_req.sampler_options);
        auto serial = long_prompt1;
        for (unsigned i = 0; i < 5U; ++i)
            serial.push_back(expected.decide_uncounted(lane_logits(serial), serial.size(), nullptr).token);
        check(results[4].error.empty() && results[4].ids == std::vector<std::uint32_t>(serial.end() - 5, serial.end()),
              "tp ring serve: request 5 sampled ring prefill matches serial fixed-seed sampler");
    }
}
class FakeRetainingBackend final : public sv::CohortBackend {
public:
    static constexpr std::uint32_t kVocab = 256U, kCtx = 2048U;
    explicit FakeRetainingBackend(std::uint32_t lanes) : lanes_(lanes), hist_(lanes), scores_(kVocab, 0.0F) {}
    std::uint32_t lanes() const override { return lanes_; }
    std::uint32_t rows_per_forward() const override { return 8U; }
    std::uint32_t max_positions() const override { return kCtx; }
    bool prefill_emits_first() const override { return true; }
    bool supports_final_logits() const override { return true; }
    bool lane_state_supported() const override { return true; }
    bool decode_rows_reusable() const override { return true; }
    std::uint32_t prefill_top(std::uint32_t lane) override { return top_of(hist_.at(lane)); }
    std::span<const float> read_final_logits(std::uint32_t lane) override {
        std::ranges::fill(scores_, 0.0F);
        scores_[top_of(hist_.at(lane))] = 4.0F;
        return scores_;
    }
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        auto& h = hist_.at(lane);
        if (first) h.clear();
        h.insert(h.end(), tokens.begin(), tokens.end());
        prefill_tokens += tokens.size();
    }
    void verify(std::span<const sv::CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        pending_.assign(groups.begin(), groups.end());
        saved_.clear();
        std::size_t off = 0;
        for (const auto& g : groups) {
            auto& h = hist_.at(g.lane);
            saved_.push_back(h.size());
            for (std::uint32_t r = 0; r < g.rows; ++r) {
                h.push_back(tokens[off]);
                top[off] = top_of(h);
                ++off;
            }
        }
    }
    void commit(std::span<const std::uint32_t> keep) override {
        for (std::size_t i = 0; i < pending_.size(); ++i)
            hist_.at(pending_[i].lane).resize(saved_[i] + keep[i]);
        pending_.clear();
        saved_.clear();
    }
    void release(std::uint32_t lane) override { hist_.at(lane).clear(); }
    strix::session::RankState capture_lane(std::uint32_t lane, std::uint64_t rows, LaneStatePurpose) override {
        const auto& h = hist_.at(lane);
        if (h.size() != rows) throw std::invalid_argument("fake capture frontier mismatch");
        auto snap = std::make_shared<std::vector<std::uint32_t>>(h);
        ++captures;
        return {snap, snap->size() * sizeof(std::uint32_t)};
    }
    bool restore_lane(std::uint32_t lane, const strix::session::RankState& state, std::uint64_t rows) override {
        const auto* snap = static_cast<const std::vector<std::uint32_t>*>(state.owner.get());
        if (!snap || snap->size() != rows) return false;
        hist_.at(lane) = *snap;
        ++restores;
        restored_rows += rows;
        return true;
    }
    static std::uint32_t top_of(const std::vector<std::uint32_t>& h) {
        std::uint64_t x = 1469598103934665603ULL;
        for (const auto t : h) x = (x ^ t) * 1099511628211ULL;
        return static_cast<std::uint32_t>('a' + (x % 26U));
    }
    std::uint64_t prefill_tokens = 0, captures = 0, restores = 0, restored_rows = 0;
private:
    std::uint32_t lanes_;
    std::vector<std::vector<std::uint32_t>> hist_;
    std::vector<sv::CohortGroup> pending_;
    std::vector<std::size_t> saved_;
    std::vector<float> scores_;
};

void one_node_retention_service_tests() {
    auto backend = std::make_shared<FakeRetainingBackend>(2U);
    sv::ServiceFactories factories;
    h::install_session_service(factories, [backend](const h::Options& opts, const h::PackFacts&) {
        h::SessionAssets assets;
        assets.tokenizer = std::make_shared<ByteTokenizer>();
        assets.owner = backend;
        assets.cohort = backend.get();
        assets.cohort_config.prompt_slice = FakeRetainingBackend::kCtx;
        assets.cohort_config.context_draft = false;
        assets.cohort_config.max_draft = 0U;
        assets.context_tokens = FakeRetainingBackend::kCtx;
        assets.vocab = FakeRetainingBackend::kVocab;
        if (opts.prefix_cache_mb != 0U) {
            assets.retention.identity = {"test-model", "test-profile", "hy4-fake-slots-v1", 1U};
            assets.retention.policy.max_entries = 16U;
            assets.retention.policy.max_bytes = std::uint64_t{opts.prefix_cache_mb} << 20U;
            assets.retention_topology = "one-node";
            if (opts.sessions)
                assets.max_session_state_bytes = std::uint64_t{FakeRetainingBackend::kCtx} * sizeof(std::uint32_t);
        }
        return assets;
    });

    const auto root = std::filesystem::temp_directory_path() / "strix-hy4-ret-svc";
    std::error_code ignored;
    std::filesystem::create_directories(root, ignored);
    const auto pack_path = root / "dummy.gguf";
    {
        std::vector<std::uint8_t> g;
        auto put = [&](const void* p, std::size_t n) {
            const auto* b = static_cast<const std::uint8_t*>(p);
            g.insert(g.end(), b, b + n);
        };
        auto put_u32 = [&](std::uint32_t v) { put(&v, 4); };
        auto put_u64 = [&](std::uint64_t v) { put(&v, 8); };
        auto put_str = [&](std::string_view s) { put_u64(s.size()); put(s.data(), s.size()); };
        put("GGUF", 4);
        put_u32(3U);
        put_u64(0U);
        put_u64(2U);
        put_str("general.architecture"); put_u32(8U); put_str(h::kArchitecture);
        put_str("tokenizer.chat_template"); put_u32(8U); put_str("set HYTK = 'opensource' reasoning_effort not in ['high']");
        g.resize((g.size() + 31U) & ~std::size_t{31U}, 0U);
        std::ofstream f(pack_path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(g.data()), static_cast<std::streamsize>(g.size()));
    }

    sv::ServiceSelection sel;
    sel.model.id = "hy4_flash";
    sel.model.name = "hy4-flash";
    sel.arguments = {"--gguf", pack_path.string(), "--slots", "2", "--prefix-cache-mb", "16", "--sessions"};
    const auto* factory = factories.find(h::kFamily);
    check(factory != nullptr, "hy4_flash factory installed");
    if (!factory) return;
    factory->validate(sel);
    auto service = factory->create(sel);
    std::thread owner([&] { service->runtime().run(); });

    const auto post_completion = [&](const std::string& prompt, std::uint32_t max_tokens,
                                     const std::string& session_id = {}) {
        sv::Json body = sv::Json::object();
        body.set("model", sv::Json("hy4-flash"));
        body.set("prompt", sv::Json(prompt));
        body.set("max_tokens", sv::Json(std::uint64_t{max_tokens}));
        body.set("temperature", sv::Json(0.0));
        if (!session_id.empty()) body.set("session_id", sv::Json(session_id));
        sv::HttpRequest req;
        req.method = "POST";
        req.path = "/v1/completions";
        req.body = body.dump();
        Capture out;
        service->handle(req, out);
        check(out.status == 200, "one-node retention HTTP status 200 (got " + std::to_string(out.status) + ": " + out.body + ")");
        const auto json = sv::parse_json(out.body);
        const auto* choices = json.find("choices");
        if (!choices || choices->size() == 0U) return std::string{};
        const auto* text = choices->as_array()[0].find("text");
        return text ? text->as_string() : std::string{};
    };

    // Prompt > 512 tokens: 600-token prefix, then 600 + 80 token continuation!
    std::string prefix(600U, 'A');
    for (std::size_t i = 0; i < prefix.size(); ++i) prefix[i] = static_cast<char>('A' + (i % 26U));
    std::string extended = prefix;
    for (std::size_t i = 0; i < 80U; ++i) extended.push_back(static_cast<char>('0' + (i % 10U)));

    const auto out1 = post_completion(prefix, 6U);
    const auto prefill_after_1 = backend->prefill_tokens;
    const auto out2 = post_completion(extended, 6U);
    const auto prefill_delta_2 = backend->prefill_tokens - prefill_after_1;

    // Cold reference for `extended`.
    std::vector<std::uint32_t> ref_hist;
    for (const char c : extended) ref_hist.push_back(static_cast<unsigned char>(c));
    std::string expected_out2;
    for (std::uint32_t i = 0; i < 6U; ++i) {
        const auto next = FakeRetainingBackend::top_of(ref_hist);
        expected_out2.push_back(static_cast<char>(next));
        ref_hist.push_back(next);
    }
    check(out1.size() == 6U && out2 == expected_out2,
          "one-node retention service: restored + continued (>512 tokens) matches full prompt");
    check(backend->captures >= 1U && backend->restores >= 1U && backend->restored_rows >= 600U && prefill_delta_2 == 80U,
          "one-node retention service: restored 600-token prefix and prefilled only the 80-token suffix");

    // Named session turn persistence: turn 1 + turn 2 sharing the completed turn state.
    const auto restores_before_sess = backend->restores;
    const auto turn1 = post_completion(prefix, 4U, "conv-hy4-1");
    std::string turn2_prompt = prefix + turn1 + "followup-msg";
    const auto prefill_before_t2 = backend->prefill_tokens;
    const auto turn2 = post_completion(turn2_prompt, 4U, "conv-hy4-1");
    const auto prefill_delta_t2 = backend->prefill_tokens - prefill_before_t2;
    check(backend->restores > restores_before_sess && prefill_delta_t2 < turn2_prompt.size() && turn2.size() == 4U,
          "one-node retention service: named session (--sessions) restored completed turn");

    service->runtime().shutdown();
    owner.join();
    std::filesystem::remove_all(root, ignored);
}

#ifdef STRIX_HY4_SERVE_VISION
std::string base64_encode(std::string_view in) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((in.size() + 2U) / 3U) * 4U);
    for (std::size_t i = 0; i < in.size(); i += 3U) {
        const std::uint32_t a = static_cast<unsigned char>(in[i]);
        const std::uint32_t b = i + 1U < in.size() ? static_cast<unsigned char>(in[i + 1U]) : 0U;
        const std::uint32_t c = i + 2U < in.size() ? static_cast<unsigned char>(in[i + 2U]) : 0U;
        const std::uint32_t t = (a << 16U) | (b << 8U) | c;
        out.push_back(kTab[(t >> 18U) & 63U]);
        out.push_back(kTab[(t >> 12U) & 63U]);
        out.push_back(i + 1U < in.size() ? kTab[(t >> 6U) & 63U] : '=');
        out.push_back(i + 2U < in.size() ? kTab[t & 63U] : '=');
    }
    return out;
}

void served_vision_bind_api_tests() {
    struct TinyVitSource final : strix::vision::WeightSource {
        struct Entry { std::vector<float> data; std::size_t rows = 0, cols = 0; };
        std::map<std::string, Entry, std::less<>> map;
        void add(const std::string& name, std::size_t rows, std::size_t cols, float base) {
            Entry e{std::vector<float>(rows * cols, base), rows, cols};
            map.emplace(name, std::move(e));
        }
        bool has(std::string_view name) const override { return map.find(name) != map.end(); }
        strix::vision::Tensor tensor(std::string_view name) override {
            auto it = map.find(name);
            if (it == map.end()) throw std::out_of_range(std::string(name));
            return {it->second.data.data(), strix::vision::Tensor::Type::f32, it->second.rows, it->second.cols};
        }
    };

    strix::hy4::VisionConfig vcfg;
    vcfg.layers = 1; vcfg.width = 16; vcfg.heads = 2; vcfg.kv_heads = 2; vcfg.mlp_width = 32;
    vcfg.out_hidden = 24; vcfg.text_hidden = 24; vcfg.vocab_size = 120832;
    vcfg.patch = 4; vcfg.merge = 2; vcfg.min_image_size = 8; vcfg.max_image_size = 16;
    vcfg.max_image_tokens = 4; vcfg.default_pos_grid = 4;

    auto src = std::make_unique<TinyVitSource>();
    const std::size_t W = vcfg.width, M = vcfg.mlp_width, MD = vcfg.merged_width(), O = vcfg.out_hidden, H = 32;
    src->add("vit.embeddings.patch_embedding.weight", W, 3U * 16U, 0.04F);
    src->add("vit.embeddings.patch_embedding.bias", W, 1, 0.0F);
    src->add("vit.embeddings.position_embedding.weight", 16U, W, 0.01F);
    src->add("vit.layers.0.input_layernorm.weight", W, 1, 1.0F);
    src->add("vit.layers.0.input_layernorm.bias", W, 1, 0.0F);
    src->add("vit.layers.0.post_attention_layernorm.weight", W, 1, 1.0F);
    src->add("vit.layers.0.post_attention_layernorm.bias", W, 1, 0.0F);
    for (const char* qkv : {"q_proj", "k_proj", "v_proj", "o_proj"}) {
        src->add(std::string("vit.layers.0.self_attn.") + qkv + ".weight", W, W, 0.02F);
        src->add(std::string("vit.layers.0.self_attn.") + qkv + ".bias", W, 1, 0.0F);
    }
    src->add("vit.layers.0.mlp.dense_h_to_4h.weight", M, W, 0.02F);
    src->add("vit.layers.0.mlp.dense_h_to_4h.bias", M, 1, 0.0F);
    src->add("vit.layers.0.mlp.dense_4h_to_h.weight", W, M, 0.02F);
    src->add("vit.layers.0.mlp.dense_4h_to_h.bias", W, 1, 0.0F);
    src->add("vit.perceive.norm.weight", MD, 1, 1.0F);
    src->add("vit.perceive.proj.0.weight", H, MD, 0.03F);
    src->add("vit.perceive.proj.0.bias", H, 1, 0.0F);
    src->add("vit.perceive.proj.2.weight", O, H, 0.03F);
    src->add("vit.perceive.proj.2.bias", O, 1, 0.0F);
    src->add("vit.perceive.image_newline", O, 1, 0.1F);

    // Tokenizer that recognizes the 3 Hy4 image special tokens plus byte tokens for ASCII/UTF-8 text.
    struct VisionByteTokenizer final : sv::ApiTokenizer {
        std::vector<std::uint32_t> encode(std::string_view text, bool) const override {
            struct Tok { std::string_view s; std::uint32_t id; };
            const Tok specials[] = {
                {h::kImageStartText, strix::hy4::kImageStartToken},
                {h::kImageText, strix::hy4::kImageToken},
                {h::kImageEndText, strix::hy4::kImageEndToken},
            };
            std::vector<std::uint32_t> ids;
            for (std::size_t i = 0; i < text.size();) {
                bool matched = false;
                for (const auto& sp : specials) {
                    if (text.substr(i).starts_with(sp.s)) {
                        ids.push_back(sp.id);
                        i += sp.s.size();
                        matched = true;
                        break;
                    }
                }
                if (!matched) ids.push_back(static_cast<unsigned char>(text[i++]));
            }
            return ids;
        }
        std::string decode(std::span<const std::uint32_t> ids, bool = false) const override {
            std::string out;
            for (auto id : ids) {
                if (id < 256U) out.push_back(static_cast<char>(id));
            }
            return out;
        }
        std::string token_bytes(std::uint32_t id) const override {
            return id < 256U ? std::string(1U, static_cast<char>(id)) : std::string{};
        }
        std::size_t vocab_size() const override { return 120832U; }
        std::uint32_t find(std::string_view) const override { return 0U; }
    };

    auto tok = std::make_shared<VisionByteTokenizer>();
    auto stack = h::make_vision_stack(
        vcfg, std::move(src), std::string(64, 'v'),
        [tok](const std::string& s) { return tok->encode(s, true); }, {});
    check(stack && stack->bridge, "vision stack created for bind_api test");

    // Read PNG fixture and build data URL.
    const std::filesystem::path fixture = std::filesystem::path(STRIX_VISION_FIXTURE_DIR) / "rgb_noise.png";
    std::ifstream pin(fixture, std::ios::binary);
    const std::string png_bytes((std::istreambuf_iterator<char>(pin)), std::istreambuf_iterator<char>());
    check(!png_bytes.empty(), "vision PNG fixture readable");
    const std::string data_url = "data:image/png;base64," + base64_encode(png_bytes);

    // Mock GenerationEngine capturing job.prompt & job.embeds and validating PromptEmbeds resolution.
    struct VisionInspectEngine final : sv::GenerationEngine {
        h::PromptEmbeds pe;
        std::uint64_t seen_image_jobs = 0, seen_text_jobs = 0;
        std::vector<std::uint32_t> last_text_prompt;
        std::size_t last_image_rows = 0;
        std::size_t last_mrope_until = 0;
        explicit VisionInspectEngine(const strix::hy4::VisionConfig& c) : pe(c) {}
        std::uint64_t context_tokens() const override { return 4096U; }
        bool supports_embed_rows() const override { return true; }
        sv::GenerationStats generate(sv::GenerationJob& job) override {
            if (job.embeds) {
                ++seen_image_jobs;
                const auto plan = pe.plan(job.prompt, job.embeds, context_tokens());
                if (plan.empty() || plan.spans.size() != 1U)
                    throw std::logic_error("expected single image span in planned prompt");
                last_image_rows = plan.image_rows();
                last_mrope_until = static_cast<std::size_t>(plan.override_until(4U));
            } else {
                ++seen_text_jobs;
                if (h::PromptEmbeds::holds_virtual_ids(job.prompt))
                    throw std::logic_error("text-only job carried virtual embed id");
                last_text_prompt = job.prompt;
            }
            sv::GenerationStats st;
            st.prompt_tokens = job.prompt.size();
            if (job.on_admitted) job.on_admitted();
            for (const char c : std::string("</think:opensource>ok")) {
                const std::uint32_t id = static_cast<unsigned char>(c);
                if (!job.on_tokens(std::span(&id, 1))) break;
                ++st.generated_tokens;
            }
            st.finish = "stop";
            return st;
        }
    };

    const auto opts = h::parse_options(std::vector<std::string>{"--vision", "synthetic"});
    h::PackFacts facts;
    sv::ApiConfig api_cfg;
    h::bind_api(api_cfg, opts, facts, stack->bridge, stack->encoder->arithmetic());
    check(api_cfg.vision.adapters.size() == 1U, "bind_api installs vision adapter");

    auto eng_owned = std::make_unique<VisionInspectEngine>(vcfg);
    auto* eng = eng_owned.get();
    sv::SerialSessionService service(api_cfg, tok, std::move(eng_owned));
    std::jthread owner([&](std::stop_token stop) {
        const std::stop_callback shutdown(stop, [&] { service.runtime().shutdown(); });
        service.runtime().run();
    });

    const auto call = [&](const std::string& path, const std::string& body, int want = 200) {
        sv::HttpRequest req;
        req.method = body.empty() ? "GET" : "POST";
        req.target = req.path = path;
        req.headers.emplace_back("content-type", "application/json");
        req.body = body;
        Capture cap;
        service.handle(req, cap);
        check(cap.status == want, path + " expected HTTP " + std::to_string(want) + " got " +
                  std::to_string(cap.status) + ": " + cap.body.substr(0, 256));
        return cap.body;
    };

    // 1. /v1/capabilities advertises vision + media.
    const auto caps = sv::parse_json(call("/v1/capabilities", ""));
    check(caps.find("vision") && caps.find("vision")->find("enabled")->as_bool() &&
              caps.find("vision")->find("arithmetic")->as_string() == "vision-ref-f32",
          "capabilities advertise Hy4 vision arithmetic");

    // 2. Multimodal /v1/chat/completions with base64 PNG image_url part.
    const std::string mm_body =
        R"({"model":"hy4-flash","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":")" +
        data_url + R"("}},{"type":"text","text":"Describe."}]}]})";
    const auto mm_resp = sv::parse_json(call("/v1/chat/completions", mm_body));
    check(eng->seen_image_jobs == 1U && eng->last_image_rows > 0U && eng->last_mrope_until >= eng->last_image_rows,
          "multimodal chat completion resolved image rows and M-RoPE override boundary");
    check(mm_resp.find("choices")->as_array()[0].find("message")->find("content")->as_string() == "ok",
          "multimodal chat completion returned assistant reply");

    // 3. Text-only /v1/chat/completions on the SAME vision-enabled service produces identical tokens to non-vision.
    const std::string txt_body = R"({"model":"hy4-flash","messages":[{"role":"user","content":"Hello"}]})";
    (void)call("/v1/chat/completions", txt_body);
    check(eng->seen_text_jobs == 1U, "text-only request bypassed embed path on vision service");
    sv::ApiConfig plain_cfg;
    h::bind_api(plain_cfg, h::parse_options({}), facts);
    sv::GenerationQueue plain_q;
    sv::ApiService plain_api(plain_cfg, sv::ApiTokenizerBinding(tok), plain_q, 4096U, false);
    const auto plain_prompt = plain_api.prepare_chat_prompt(sv::parse_json(txt_body));
    check(eng->last_text_prompt == plain_prompt.tokens,
          "text-only prompt tokens on vision-enabled service are bit-identical to non-vision service");

    // 4. CohortService multimodal + text-only round trip via install_session_service (validates hooks.embed_rows,
    //    hooks.validate accepting virtual IDs when job.embeds is set, prepare_embeds, and bind_lane_embeds).
    {
        constexpr std::uint32_t kCohortVocab = 120832U;
        constexpr std::uint32_t kCohortCtx = 4096U;
        struct VisionFakeCohort final : sv::CohortBackend {
            enum : std::uint32_t { kVocab = 120832U, kCtx = 4096U };
            std::uint64_t image_binds = 0, text_binds = 0;
            std::vector<std::uint32_t> last_prompt;
            std::vector<float> scores = std::vector<float>(kVocab, 0.0F);
            std::uint32_t lanes() const override { return 2U; }
            std::uint32_t rows_per_forward() const override { return 8U; }
            std::uint32_t max_positions() const override { return kCtx; }
            bool prefill_emits_first() const override { return true; }
            bool supports_final_logits() const override { return true; }
            bool supports_embed_rows() const override { return true; }
            void bind_lane_embeds(std::uint32_t, std::shared_ptr<const strix::session::EmbedTable> table) override {
                if (table) ++image_binds;
                else ++text_binds;
            }
            std::uint32_t prefill_top(std::uint32_t) override { return sv::hy4_stop_tokens[0]; }
            std::span<const float> read_final_logits(std::uint32_t) override {
                scores[sv::hy4_stop_tokens[0]] = 5.0F;
                return scores;
            }
            void prefill(std::uint32_t, std::span<const std::uint32_t> tokens, bool first) override {
                if (first) last_prompt.assign(tokens.begin(), tokens.end());
                else last_prompt.insert(last_prompt.end(), tokens.begin(), tokens.end());
            }
            void verify(std::span<const sv::CohortGroup>, std::span<const std::uint32_t>,
                        std::span<std::uint32_t> top) override {
                std::ranges::fill(top, sv::hy4_stop_tokens[0]);
            }
            void commit(std::span<const std::uint32_t>) override {}
            void release(std::uint32_t) override {}
        };
        auto cohort_backend = std::make_shared<VisionFakeCohort>();
        std::uint64_t prepared_images = 0;
        sv::ServiceFactories factories;
        h::install_session_service(factories, [&](const h::Options&, const h::PackFacts&) {
            h::SessionAssets assets;
            assets.tokenizer = tok;
            assets.owner = cohort_backend;
            assets.cohort = cohort_backend.get();
            assets.cohort_config.prompt_slice = kCohortCtx;
            assets.cohort_config.context_draft = false;
            assets.cohort_config.max_draft = 0U;
            assets.context_tokens = kCohortCtx;
            assets.vocab = kCohortVocab;
            assets.vision_adapter = stack->bridge;
            assets.vision_arithmetic = stack->encoder->arithmetic();
            assets.prepare_embeds = [pe = h::PromptEmbeds(vcfg), &prepared_images](
                                        const sv::GenerationJob& job, sv::CohortRequest& req) {
                if (!job.embeds) return;
                auto plan = pe.plan(job.prompt, job.embeds, kCohortCtx);
                req.embeds = job.embeds;
                req.prompt = std::move(plan.tokens);
                ++prepared_images;
            };
            return assets;
        });

        const auto croot = std::filesystem::temp_directory_path() / "strix-hy4-vis-cohort-svc";
        std::error_code ec;
        std::filesystem::create_directories(croot, ec);
        const auto pack_path = croot / "dummy.gguf";
        {
            std::vector<std::uint8_t> g;
            auto put = [&](const void* p, std::size_t n) {
                const auto* b = static_cast<const std::uint8_t*>(p);
                g.insert(g.end(), b, b + n);
            };
            auto put_u32 = [&](std::uint32_t v) { put(&v, 4); };
            auto put_u64 = [&](std::uint64_t v) { put(&v, 8); };
            auto put_str = [&](std::string_view s) { put_u64(s.size()); put(s.data(), s.size()); };
            put("GGUF", 4); put_u32(3U); put_u64(0U); put_u64(2U);
            put_str("general.architecture"); put_u32(8U); put_str(h::kArchitecture);
            put_str("tokenizer.chat_template"); put_u32(8U); put_str("set HYTK = ':opensource' reasoning_effort not in ['high']");
            g.resize((g.size() + 31U) & ~std::size_t{31U}, 0U);
            std::ofstream f(pack_path, std::ios::binary);
            f.write(reinterpret_cast<const char*>(g.data()), static_cast<std::streamsize>(g.size()));
        }
        sv::ServiceSelection sel;
        sel.model.id = "hy4_flash";
        sel.model.name = "hy4-flash";
        sel.arguments = {"--gguf", pack_path.string(), "--slots", "2", "--max-tokens", "64", "--vision", "synthetic"};
        const auto* factory = factories.find(h::kFamily);
        factory->validate(sel);
        auto csvc = factory->create(sel);
        std::thread cowner([&] { csvc->runtime().run(); });
        const auto ccall = [&](const std::string& path, const std::string& body) {
            sv::HttpRequest req;
            req.method = body.empty() ? "GET" : "POST";
            req.target = req.path = path;
            req.headers.emplace_back("content-type", "application/json");
            req.body = body;
            Capture cap;
            csvc->handle(req, cap);
            check(cap.status == 200, "cohort vision " + path + " expected HTTP 200 got " +
                      std::to_string(cap.status) + ": " + cap.body.substr(0, 256));
            return cap.body;
        };
        (void)ccall("/v1/chat/completions", mm_body);
        check(prepared_images == 1U && cohort_backend->image_binds == 1U &&
                  !h::PromptEmbeds::holds_virtual_ids(cohort_backend->last_prompt),
              "CohortService vision request resolved virtual IDs to vocab IDs and bound lane embeds");
        (void)ccall("/v1/chat/completions", txt_body);
        check(cohort_backend->text_binds >= 1U && cohort_backend->last_prompt == plain_prompt.tokens,
              "CohortService text-only request after image request keeps bit-identical prompt tokens");
        csvc->runtime().shutdown();
        cowner.join();
        std::filesystem::remove_all(croot, ec);
    }
}
#endif

}  // namespace

int main(int argc, char** argv) {
    try {
        const auto root = std::filesystem::temp_directory_path() / "strix-hy4-serve-tests";
        std::error_code ignored;
        std::filesystem::remove_all(root, ignored);
        check(argc == 2, "source fixture root passed");
        if (argc == 2) placement_tests(argv[1]);
        option_tests();
        pack_stop_tests();
        mixed_round_binding();
        shell_tests(root);
        request_tests();
        streaming_tests();
        admission_tests();
        lane_request_tests();
        lane_lockstep_tests();
        lane_prefill_failure_tests();
        lane_ring_prefill_and_cancel_tests();
        one_node_retention_service_tests();
#ifdef STRIX_HY4_SERVE_VISION
        served_vision_bind_api_tests();
#endif
        std::filesystem::remove_all(root, ignored);
    } catch (const std::exception& e) {
        std::cerr << "FAIL: exception " << e.what() << '\n';
        return 1;
    }
    if (failures) return 1;
    std::cout << "hy4_serve_tests PASS\n";
    return 0;
}
