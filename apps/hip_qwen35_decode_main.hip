// strix-hip-qwen35-decode: Qwen3.8-27B (qwen35 dense) decode on one HIP device or a tensor pair over strix::qwen35::HipEngine.
// Prompt goes through the engine's resolved forward_commit windows (shared plan: strix/qwen35/prefill_windows.hpp; logits
// on the last window only; --rows / --dump-logits / --tf-rows keep their diagnostic row paths), then greedy decode:
// exact MTP speculation (shared BlockDrafter + MtpChain, verify windows bitwise equal to one row per step) when the
// shared resolver finds an MTP layer
// (hip_spec_defaults.hpp: --mtp auto|off|FILE, --draft-rows on|off), else one row per step. --dump-logits keeps one row per step.
// Home: specific = app glue; engine in include/strix/qwen35/hip_engine.hpp, kernels shared.
#include "strix/weight/prefill_allocation.hpp"
#include "strix/pair/wire_mode.hpp"
#include "strix/qwen35/decode_attn_core.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "strix/device/topology.hpp"
#include "strix/dist/open_transport.hpp"
#include "strix/device/set.hpp"
#include "strix/pair/layer_pipeline.hpp"
#include "strix/pair/link.hpp"
#include "strix/pair/link_mux.hpp"
#include "strix/pair/planner.hpp"
#include "strix/pair/split_plan.hpp"
#include "strix/pair/window_ring.hpp"
#include "strix/pair/loop_adapter.hpp"
#include "strix/pair/tp_inputs.hpp"
#include "strix/qwen35/hip_engine.hpp"
#include "strix/qwen35/pair_plan.hpp"
#include "strix/qwen35/hip_loop_cli.hpp"
#include "../tools/bench/pair_clock.hpp"
#include "strix/cli/generation_args.hpp"
#include "strix/qwen35/hip_loop_pair.hpp"
#include "strix/serial_request.hpp"
#include "strix/serve/bpe_tokenizer.hpp"
#include "strix/serve/sampling_cli.hpp"
#include "strix/serve/serial_selection.hpp"
#include "strix/serve/stop_tokens.hpp"
#include "strix/qwen35/prefill_windows.hpp"
#include "strix/profiles/qwen_dense_hip.hpp"
#include "strix/qwen35/hip_spec_defaults.hpp"
#include "strix/session/state_image.hpp"
#include "strix/spec/verify/engine_target.hpp"
#include "strix/spec/verify/pair_round.hpp"
#include "strix/spec/selector/declared_arms.hpp"
#include "strix/model_data/qwen3_8_27b.hpp"
#include "../src/core/dense_linear.hpp"
#include "../src/core/dense_linear_iu4.hpp"
#include "../src/xport/hip_pipe_staging.hpp"
#include "../src/xport/tp_gather_hip.hpp"
#include "strix/env_flags.hpp"
#include "strix/spec/draft/fixed_depth.hpp"
#include "strix/gguf_reader.hpp"
#include "device/hip_cost_identity.hpp"

namespace {
using strix::bench::sysfs_clock;
int sysfs_busy() {
    for (int c = 0; c < 4; ++c) {
        std::ifstream f("/sys/class/drm/card" + std::to_string(c) + "/device/gpu_busy_percent");
        int v;
        if (f >> v) return v;
    }
    return -1;
}
std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> r;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ','))
        if (!t.empty()) {
            const auto id = strix::core::parse_u32(t);
            if (id > 0x7FFFFFFFU) throw std::invalid_argument("token ID exceeds signed index range");
            r.push_back(static_cast<int>(id));
        }
    return r;
}
}  // namespace

int main(int argc, char** argv) try {
    // --tp-pair accepts the server link spelling. The existing --tp-rank /
    // --tp-transport route remains available, including its topology rates.
    constexpr auto pair_prefix = "STRIX_QWEN35_DECODE";
    const auto has_flag = [&](std::string_view key) {
        return std::ranges::any_of(std::span(argv + 1, std::size_t(argc - 1)), [&](const char* a) { return key == a; });
    };
    const bool pair_cli = has_flag("--tp-pair");
    const bool explicit_link = has_flag("--tp-transport");
    if (pair_cli && explicit_link && (has_flag("--transport") || has_flag("--peer") || has_flag("--pair-port")))
        throw std::invalid_argument("choose --tp-transport or the --transport/--peer/--pair-port spelling");
    char rank_flag[] = "--rank";
    if (pair_cli)
        for (int i = 1; i < argc; ++i)
            if (std::string_view(argv[i]) == "--tp-rank") argv[i] = rank_flag;
    const auto kept = pair_cli ? strix::pair::strip_flags(argc, argv, pair_prefix) : std::vector<char*>{};
    const auto topo_cli = pair_cli ? strix::device::kept_topology_command_line()
                                   : strix::device::take_topology_command_line(argc, argv);
    using namespace strix::qwen35;
    const hip_profile::Command command(hip_profile::App::decode, argc, argv);
    const auto& args = command.args;
    bool inspect = false;
    std::string model, dump, ids_arg = "1";
    HipDenseSpecArgs spec_args;  // the family's shared speculation flags (hip_dense_spec_costs.hpp)
    bool duplex_state = false;
    std::vector<strix::pair::layers::WindowCost> split_costs;
    PrefillFlags pf;  // prompt windows: engine defaults unless a width / row path is asked (prefill_windows.hpp)
    unsigned gen = 16, maxpos = 0, repeat = 1;
    // Stop ids (one sorted set): --stop-token ID[,ID...] (may repeat) or --stop-on-eos (the tokenizer EOS plus the
    // ChatML turn-end markers of the model's vocabulary; explicit ids take precedence). Neither: a fixed token budget
    // (benchmarks never stop early).
    strix::serve::StopTokenCli stop_options;
    std::string deploy;         // --deploy FILE|auto: shared tp2 admission before any device owner
    bool deploy_check = false;  // --deploy-check: print the plan only
    int tp_rank = pair_cli ? static_cast<int>(strix::pair::env_rank(pair_prefix)) : -1;
    std::uint16_t pair_port = 29650U;
    std::string tp_spec = "usb4auto";
    std::vector<double> tp_rates;  // --tp-rates override, GB/s per rank; default: the topology declaration (shares follow the ratio)
    strix::plan::PairDevices tp_devices{};
    double tp_trip_us = 0.0;       // --tp-trip-us override of the measured trip latency; 0 = measured at start-up
    double tp_gap_us = -1.0;       // --tp-gap-us: measured host gap per join of the staged route (a receipt value); < 0 = unknown
    bool tp_force = false;
    std::string state_in, state_out;  // --state-in / --state-out: prompt state image (strix/session/state_image.hpp)
    // Looped depth: --loop, --loop-spec, --loop-adapter, --loop-think (strix/serve/loop_cli.hpp, shared with the server).
    strix::serve::LoopCliArgs loop_args;
    hip_profile::KvFlags kv_flags;  // --kv / --decode-attn (hip_profile::resolve_decode_kv)
    strix::serve::SamplingCli sampling{strix::serve::SamplingCli::Penalties::executed};
    const strix::cli::GenerationArgs generation{model, ids_arg, gen, pf.rows, maxpos, inspect, "--gen"};
    for (std::size_t i = 0; i < args.size(); ++i) {
        const auto& a = args[i];
        const auto next = strix::cli::value_after(args, i, strix::cli::MissingValue::missing);
        if (generation.read(a, next) || stop_options.read(a, next) || sampling.read(a, next)) continue;
        if (hip_profile::take_window_flag(hip_profile::App::decode, a, [&] { return strix::core::parse_u32(next()); }, pf)) {}
        else if (hip_profile::take_kv_flag(a, next, kv_flags)) {}
        else if (a == "--tp-duplex-state") duplex_state = true;
        else if (a == "--tp-window-us") {
            const std::string_view times = next();
            const auto comma = times.find(',');
            if (comma == times.npos) throw std::invalid_argument("--tp-window-us expects US512,US256");
            const auto wide_us = strix::core::parse_u32(times.substr(0, comma));
            const auto narrow_us = strix::core::parse_u32(times.substr(comma + 1U));
            if (!wide_us || !narrow_us) throw std::invalid_argument("--tp-window-us needs positive stage times");
            split_costs = {{512U, wide_us / 1000.0}, {256U, narrow_us / 1000.0}};
        }
        else if (a == "--dump-logits") { dump = next(); pf.dump = true; }
        else if (a == "--dump-window") pf.dump_window = true;  // wide path with --dump-logits: every row of the last wide window
        else if (a == "--tf-rows") pf.tf_rows = strix::core::parse_u32(next());  // wide path: the last N prompt tokens as <= 16-row windows (row path)
        else if (a == "--iu4-reference") strix::core::dense_iu4::set_reference(true);  // exactness gate: dequantised-pack reference form
        else if (a == "--repeat") repeat = std::max(1U, strix::core::parse_u32(next()));  // prefills per process (reset between): first = cold, last = warm
        else if (parse_hip_dense_spec_arg(a, next, spec_args)) {}  // --mtp, --draft-rows, --draft-pack, --spec-costs
        // Exact tensor-parallel decode over 2 ranks (HipEngine::enable_tp): each rank loads the model and prefills alone
        // (replicated, same bits), then decodes its column / head shares; ids == the one-rank ids. Rates = measured
        // per-rank read speed (column shares). Native TP selects on both ranks. A looped pair selects on rank 0.
        else if (a == "--tp-pair") {}
        else if (a == "--tp-rank") {
            const auto rank = strix::core::parse_u32(next());
            if (rank > 1U || tp_rank >= 0) throw std::invalid_argument("expected one --tp-rank 0|1");
            tp_rank = static_cast<int>(rank);
        } else if (a == "--pair-port" && pair_cli) {
            const auto port = strix::core::parse_u32(next());
            if (!port || port > 65535U) throw std::invalid_argument("--pair-port expects 1..65535");
            pair_port = static_cast<std::uint16_t>(port);
        }
        else if (a == "--deploy") deploy = next();
        else if (a == "--deploy-check") deploy_check = true;
        else if (a == "--tp-transport") tp_spec = next();  // usb4auto (default) | tcp-listen:PORT | tcp-connect:HOST:PORT
        else if (a == "--tp-rates") tp_rates = strix::pair::tp::parse_pair_rates(next());
        // Placement: the shared split plan (strix/pair/split_plan.hpp) of the group step (bytes / declared read rate x
        // share + trips x the trip cost measured at start-up over the gather form, strix/pair/tp_inputs.hpp) against the
        // best single rank; decode stays on one node when the group does not win, unless --tp-force.
        else if (a == "--tp-trip-us") {
            tp_trip_us = std::stod(next());
            if (!std::isfinite(tp_trip_us) || tp_trip_us < 0.0) throw std::invalid_argument("--tp-trip-us must be finite and >= 0");
        }
        // The staged route returns to the host inside every gather: its host gap per join (wake-up + relaunch) is priced
        // only when measured (e.g. a previous run's in-step link counters); unknown refuses the split (planner rule).
        else if (a == "--tp-gap-us") {
            tp_gap_us = std::stod(next());
            if (!std::isfinite(tp_gap_us) || tp_gap_us < 0.0) throw std::invalid_argument("--tp-gap-us must be finite and >= 0");
        }
        else if (a == "--tp-force") tp_force = true;
        // Long references in bounded turns: --state-out FILE writes every layer's state after the prompt; --state-in FILE
        // imports it and prefills only the prompt past its positions (same ids required). Bytes cross unchanged and the
        // windows are batch-invariant in EXACT, so the continued run is the uninterrupted one. One rank, no MTP, one pass.
        else if (a == "--state-in") state_in = next();
        else if (a == "--state-out") state_out = next();
        else if (loop_args.read(a, next)) {}
        else throw std::invalid_argument("unknown flag " + a);
    }
    // The profile resolves for this run (before load): prompt length, device class and product, the IU4 pack, one rank.
    if (!ids_arg.empty() && ids_arg[0] == '@') {  // long prompts exceed the per-argument limit of the OS
        std::ifstream f(ids_arg.substr(1));
        if (!f) throw std::invalid_argument("cannot read " + ids_arg.substr(1));
        ids_arg.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        while (!ids_arg.empty() && std::isspace(static_cast<unsigned char>(ids_arg.back()))) ids_arg.pop_back();
    }
    const auto row_rule = sampling.row_rule();
    const bool samples = row_rule.sampled();
    const auto prompt = parse_ids(ids_arg);
    // Looped depth: one resolver with the launchers (strix/profile/loop.hpp); this engine executes a depth != native
    // only with the adapter loaded on each rank. Native state images cannot describe the extra visits.
    // --profile, else STRIX_PROFILE: the one reader of both entry points (strix/serve/loop_cli.hpp).
    auto profile_inputs = command.inputs;
    profile_inputs.profile = strix::serve::loop_cli_tier(profile_inputs.profile);
    // Load the tokenizer only for automatic thinking markers.
    std::shared_ptr<const strix::serve::BpeTokenizer> tokenizer;
    const auto vocabulary = [&]() -> const strix::serve::BpeTokenizer& {
        if (model.empty()) throw std::invalid_argument("the model's vocabulary requires --model GGUF");
        if (!tokenizer) tokenizer = strix::serve::BpeTokenizer::load_gguf(model);
        return *tokenizer;
    };
    const auto loop_setup = strix::serve::resolve_loop_cli(loop_args, profile_inputs.profile, [&](std::string_view text) {
        try {
            return vocabulary().find(text);
        } catch (const std::exception&) {
            return UINT32_MAX;  // no readable vocabulary (an inspection without the model): the ids stay unbound
        }
    });
    const auto& loop = loop_setup.decision;
    const bool looped = loop_setup.looped();
    const bool report_loop = loop_setup.reported();
    if (tp_rank > 1) throw std::invalid_argument("tensor pair requires rank 0 or 1");
    if ((duplex_state || !split_costs.empty()) && (looped || tp_rank < 0))
        throw std::invalid_argument("--tp-duplex-state and --tp-window-us require a native tensor pair");
    if (!split_costs.empty() && (pf.width || pf.rows))
        throw std::invalid_argument("--tp-window-us requires automatic prefill width");
    const bool loop_pair = looped && tp_rank >= 0;
    if (loop_pair && strix::core::dense_iu4::reference_flag())
        throw std::invalid_argument("--loop --tp-pair requires the IU4 column kernels, incompatible with --iu4-reference");
    if (looped && (!state_in.empty() || !state_out.empty()))
        throw std::invalid_argument("--loop: no --state-in / --state-out (the state image holds the stock layers)");
    if (looped && (!deploy.empty() || deploy_check))
        throw std::invalid_argument("--loop: --deploy inventories only native state");
    // Explicit IDs take precedence over the tokenizer's end markers. Resolve the set before device setup.
    const auto stop_tokens = stop_options.resolve([&] {
        if (model.empty()) throw std::invalid_argument("--stop-on-eos requires --model GGUF");
        // Embedding rows define the vocabulary even when the GGUF has no BPE encoder.
        const auto vocab = strix::qwen35::config_from_gguf(strix::gguf::read_file(model)).vocab;
        return strix::serve::gguf_chatml_stop_tokens(model, vocab);
    });
    const auto stops = [&](std::uint32_t id) { return strix::serve::is_stop_token(stop_tokens, id); };
    // Token penalties (strix/token_penalties.hpp): the penalized row is decided on the host from the target logits,
    // one row per step (no drafts: a draft verified against the unpenalized target would not be the request's token).
    const auto penalties = sampling.penalties();
    const bool penalized = penalties.active();
    const bool host_rows = samples || penalized;
    const bool full_logits = host_rows || !dump.empty();
    // Bound a full verify window even with uneven vocabulary shares. Use the same
    // capacity for deployment admission and the live gather.
    const auto gather_capacity = [full_logits](unsigned vocab) {
        return full_logits ? std::size_t{HipEngine::max_rows()} * vocab * sizeof(float) : (2U << 20);
    };
    if (penalized && repeat > 1U) throw std::invalid_argument("--repeat: token penalties follow one reply (use one pass)");
    // The prefill regime (shared with the speculative app, hip_profile::run_regime): device product, prompt, capacity and
    // settings; unreadable GGUF header: no IU4 pack, no FAST cell (the load below reports it).
    const std::string device_product = inspect ? std::string{} : strix::device::hip_cost_device_identity();
    const bool iu4_pack = !inspect && hip_profile::iu4_pack(model);
    const auto loop_spec = looped ? resolve_hip_loop_spec(loop_setup, model, spec_args, !dump.empty() || penalized, iu4_pack)
                                  : HipDenseSpecPlan{};
    const std::uint64_t capacity = maxpos ? std::uint64_t{maxpos} : prompt.size() + gen + HipEngine::max_rows();
    const std::string settings = "mtp=" + std::string(spec_args.no_mtp || strix::session::speculation_environment_requested_off() ? "off" : spec_args.mtp) + "|tp=" + (tp_rank < 0 ? "off" : "on");
    // The promotion scope (pack content identity, route, ranks): read once, only when this run spells the promotion key.
    // The tensor-parallel decode names two ranks; every rank still prefills the whole prompt alone.
    const bool promotion_wanted = !inspect && hip_profile::promotion_key_wanted(hip_profile::App::decode);
    const auto promotion = strix::profile::promotion_scope(promotion_wanted, device_product, model, "cli", tp_rank < 0 ? 1U : 2U);
    const auto prefill_run = hip_profile::run_regime(device_product, prompt.size(), capacity, gen, settings, promotion);
    profile_inputs.regime = prefill_run.regime(prompt.size());
    if (tp_rank >= 0 && (kv_flags.bf16_tail || kv_flags.kv.value == strix::session::kv_precision::Precision::k8v4))
        throw std::invalid_argument("--kv-bf16-tail and --kv k8v4 require single-device split-K decode");
    // --tp-rank splits only the decode: every rank prefills the whole prompt alone first (enable_tp after the prompt).
    // The tier, the prompt windows and the decode KV / walk resolve through the one resolver of both entry points
    // (strix/qwen35/hip_loop_cli.hpp): a looped depth admits and refuses here exactly what the server does.
    auto arithmetic = strix::qwen35::resolve_hip_loop_arithmetic(loop_setup, profile_inputs, pf, kv_flags, {true, iu4_pack});
    auto& profile = arithmetic.prefill;
    const auto& decode_kv = arithmetic.decode_kv;
    const auto loop_json = report_loop ? hip_loop_receipt(loop_setup, arithmetic, loop_spec, loop_pair).dump() : std::string{};
    const bool inspect_kv = report_loop || profile.quality_fallback() || kv_flags.kv.given() || kv_flags.bf16_tail ||
                            kv_flags.walk != hip_profile::DecodeWalk::tier;
    if (hip_profile::finish(hip_profile::App::decode, profile, inspect, inspect_kv ? &decode_kv.kv : nullptr, loop_json))
        return 0;
    if (report_loop) std::printf("loop-plan %s\n", loop_json.c_str());
    hip_profile::apply_window(hip_profile::App::decode, profile, pf);  // the window the profile applied runs
    strix::session::kv_precision::emit_receipt(decode_kv.kv, stdout);
    // Looped TP uses the leader's windows. Native TP independently selects with identical fixed prices.
    if (tp_rank >= 0) {
        if (!loop_pair) spec_args.costs = hip_dense_tp_cost_mode(spec_args);
        // Read rate per rank: --tp-rates, else the topology declaration (memory_gbytes_ps of both nodes), else refused.
        std::vector<double> declared;
        if (!topo_cli.path.empty() || !strix::device::read_topology_environment().path.empty()) {
            const auto topo = strix::device::start_topology(topo_cli, tp_rank);
            tp_devices = strix::plan::rank_devices(&topo);
            if (topo.size() == 2U) for (const auto& nd : topo.nodes) declared.push_back(nd.memory_gbytes_ps);
        }
        const auto rr = strix::pair::tp::rank_rates(tp_rates, declared, 2U);
        tp_rates = rr.gbytes_ps;
        for (std::size_t rank = 0; rank < tp_devices.size(); ++rank)
            tp_devices[rank].memory_gbytes_ps = tp_rates[rank];
        std::printf("tp rates: %.1f, %.1f GB/s (%s)\n", tp_rates[0], tp_rates[1], rr.source.c_str());
    }
    if (model.empty() || pf.rows > HipEngine::max_rows())
        throw std::invalid_argument("usage: --model GGUF [--prompt-ids 1,2,3] [--gen N] [--stop-token ID[,ID...]] [--stop-on-eos] "
                                    "[--temperature T] [--top-p P] [--top-k K] [--min-p P] [--seed N] "
                                    "[--presence-penalty X] [--frequency-penalty X] [--repetition-penalty X] "
                                    "[--loop off|N|auto] [--loop-spec MODEL.toml] [--loop-adapter FILE] [--loop-think OPEN,CLOSE|off] "
                                    "[--tp-pair --rank 0|1 --tp-rates G0,G1 [--transport usb4auto|tcp --peer HOST --pair-port N]] "
                                    "[--rows 1..16 (row-path diagnostic)] [--dump-logits FILE] [--iu4-reference] [--mtp auto|off|F] [--draft-rows on|off] [--draft-pack F1,F2] [--spec-costs calibrated|table|learned] [--wide N | --wide-exact N | --tp-window-us US512,US256] [--tp-duplex-state] [--tf-rows N] [--dump-window] [--kv native|bf16|int8|int4|nvfp4|k8v4] [--kv-bf16-tail N] [--max-pos N] [--repeat N]; --prompt-ids @FILE reads the list from FILE");
    if (prompt.empty()) throw std::invalid_argument("empty prompt");
    strix::core::require_capacity(prompt.size(), gen, 0xFFFFFFFFULL);
    const auto required = prompt.size() + gen;
    if (!maxpos) maxpos = static_cast<unsigned>(required) + HipEngine::max_rows();  // + one verify window (speculation)
    strix::core::require_capacity(0, required, maxpos);
    // Deployment (strix/deploy/layer_pair.hpp): tp2 = the whole model and state on both ranks plus the gather's two slots
    // (make_tpg capacity), on the shared planner before any device owner.
    if (deploy_check && deploy.empty()) throw std::invalid_argument("--deploy-check needs --deploy FILE|auto");
    if (!deploy.empty()) {
        const auto dinfo = strix::gguf::read_file(model);
        const auto dcfg = strix::qwen35::config_from_gguf(dinfo);
        auto dspec = strix::deploy::load_spec(deploy);
        if (!strix::deploy::pinned(dspec, "context")) dspec.context = maxpos;
        if (dspec.topology == "auto") dspec.topology = "tp2";
        auto inv = strix::qwen35::pair_plan::deploy_inventory(dcfg,
            strix::qwen35::pair_plan::layer_table(dinfo.tensors, dcfg.layers), HipEngine::max_rows(), {"tp2"},
            tp_spec.rfind("tcp", 0) == 0 ? "tcp" : tp_spec);
        inv.tp_gather_bytes = 2U * gather_capacity(dcfg.vocab);
        const auto plan = strix::deploy::resolve_layer_pair(dspec,
            strix::deploy::inspection_devices(dspec, tp_rank > 0 ? 1U : 0U, strix::deploy::probe_device()), inv);
        std::printf("%s\n", plan.to_json().c_str());
        if (deploy_check) return plan.refused ? 1 : 0;
        strix::deploy::require_plan(plan);
    }

    HipEngineOptions opt;
    opt.profile = profile.base_profile();
    opt.loop_adapter = looped;
    if (!looped) opt.prefill_allocation = strix::weight::PrefillAllocation::eligible(profile.base_profile());
    opt.decode_attn_core = !looped && strix::qwen35::decode_attn_core::resolve(profile.base_profile());
    opt.max_positions = maxpos;
    opt.kv_bf16_tail = decode_kv.bf16_tail;
    opt.decode_kv = decode_kv.k8v4 ? strix::qwen35::DecodeKv::k8v4
                    : decode_kv.kv8 ? strix::qwen35::DecodeKv::kv8 : decode_kv.kv4 ? strix::qwen35::DecodeKv::kv4
                    : decode_kv.fp4 ? (decode_kv.kv.precision == strix::session::kv_precision::Precision::nvfp4_rne
                            ? strix::qwen35::DecodeKv::fp4_rne : strix::qwen35::DecodeKv::fp4) : decode_kv.split ? strix::qwen35::DecodeKv::split
                                                                     : strix::qwen35::DecodeKv::exact;
    apply_prefill_flags(pf, HipEngine::max_rows(), opt);
    const auto t_load0 = std::chrono::steady_clock::now();
    auto E = HipEngine::from_gguf(model, opt);
    const unsigned V = E->vocab();
    if (!stop_tokens.empty() && stop_tokens.back() >= V) throw std::invalid_argument("stop token ID outside vocabulary");
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    std::printf("load time %.1f s\n", load_s);
    HipLoopLoad loaded;
    if (looped) {
        loaded = strix::qwen35::load_hip_loop(*E, loop_setup, loop_args, model);
        std::printf("%s\n", loaded.engine_line.c_str());
        std::printf("loop: --loop %s -> %u passes (%s), schedule %s, adapter %s (%.1f s), thinking rows %s\n",
                    loop.value.word.c_str(), loop.passes, loop.reason.c_str(), loop.plan.order().c_str(),
                    loaded.adapter.c_str(), loaded.seconds, loop_setup.think_source.c_str());
        if (const auto warning = loop_setup.startup_warning(); !warning.empty()) std::fprintf(stderr, "%s\n", warning.c_str());
    } else if (report_loop) {
        std::printf("loop: --loop %s -> native depth %u (%s)\n", loop.value.word.c_str(), loop.passes, loop.reason.c_str());
    }
    std::vector<std::uint32_t> uprompt(prompt.begin(), prompt.end());
    std::unique_ptr<strix::xport::tp_gather::HipPairGather> tpg;
    // Experimental split-only schedule. Costs are measured stage times on this deployment.
    auto split_width = E->prefill_rows();
    if (split_width == 512U && !split_costs.empty())
        split_width = strix::pair::layers::two_stage_window_rows(uprompt.size(), split_costs);
    std::optional<strix::dist::OpenedTransport> tp_opened;
    std::optional<strix::dist::PairAbortOnUnwind> tp_abort;
    const bool channel = tp_rank >= 0 && strix::envcfg::flag("STRIX_TP_CHANNEL", true);
    if (tp_rank >= 0) {
        const auto rank = static_cast<std::uint32_t>(tp_rank);
        tp_opened.emplace(pair_cli && !explicit_link ? strix::pair::open_device_link(rank, pair_prefix, pair_port)
                                                    : strix::dist::open_pair(tp_spec, rank));
        if (!tp_opened->receipt.empty()) std::printf("tp transport: %s\n", tp_opened->receipt.c_str());
        // Both protocols start with a hello. A native peer must never start its layer
        // pipeline while the other rank is executing a replicated looped prompt.
        auto& link = *tp_opened->host;
        const strix::dist::PairAbortOnUnwind abort(&link, rank);
        auto hello = E->pair_hello(looped ? 0x51334C44U : 0x51335444U, rank);
        hello.context = maxpos;
        if (looped) {
            hello.model_sha256 = hip_loop_assets(model, loaded, loop_spec).bytes;
            bind_hip_loop_pair(hello, loop_setup, arithmetic,
                               {tp_rates, E->prefill_rows(), opt.wide_exact, channel, full_logits, !loop_spec.speculation_off});
        } else {
            hello.contract = {
                std::bit_cast<std::uint64_t>(tp_rates[0]), std::bit_cast<std::uint64_t>(tp_rates[1]),
                strix::envcfg::flag("STRIX_TP_F16_GATHER", true),
                strix::envcfg::flag("STRIX_TP_PREFILL_SPLIT", true),
                strix::envcfg::flag("STRIX_QWEN27_PF_WINDOW_RING", false),
                E->prefill_rows(),
                strix::envcfg::flag("STRIX_TP_SPLIT_DRAFT", true),
                strix::spec::draft::forced_fixed_depth(), strix::spec::draft::fixed_depth_priced(),
                strix::spec::draft::fixed_depth()};
            hello.profile = profile.fingerprint();
            if (duplex_state || !split_costs.empty())
                hello.profile = strix::pair::layers::fnv(hello.profile, "split-v1|" + std::to_string(split_width) +
                                                         (duplex_state ? "|duplex" : "|serial"));
            hello.model_sha256 = strix::sha256_file_content(model).bytes;
        }
        // Both protocols bind the prompt, stop set and generation policy before prefill.
        const auto sampling_policy = sampling.policy();
        bind_hip_loop_request(hello, {uprompt, stop_tokens, sampling_policy, penalties, pf, gen, repeat,
                                      tp_force, tp_trip_us, tp_gap_us, looped ? loop_spec.costs : spec_args.costs});
        constexpr std::string_view native_fields[] = {
            "rank 0 rate", "rank 1 rate", "FP16 gather", "split prefill", "window ring", "prefill rows",
            "split draft", "forced depth", "priced depth", "fixed depth"};
        (void)strix::pair::exchange_hello(hello, [&](auto out, auto in) { link.exchange(out, in); },
                                         looped ? std::span<const std::string_view>{} : std::span(native_fields));
    }
    const auto make_tpg = [&] {
        const std::size_t cap = gather_capacity(V);
        tpg = std::make_unique<strix::xport::tp_gather::HipPairGather>(std::move(*tp_opened), std::uint32_t(tp_rank), cap,
                                                                       static_cast<hipStream_t>(E->stream_handle()), channel);
        tp_opened.reset();
        if (loop_pair) tp_abort.emplace(&tpg->host_transport(), static_cast<unsigned>(tp_rank));
    };
    // Cover a leader-only predictor load failure with the same peer abort as
    // the verify loop. Looped prompts never use the native layer pipeline.
    if (loop_pair) make_tpg();
    std::uint64_t control_step = 0;
    const auto agree = [&](std::uint32_t mine, const char* field) {
        if (!loop_pair) return;
        std::uint32_t peer = 0;
        tpg->exchange_control(&mine, &peer, sizeof(mine), control_step++);
        if (mine != peer) throw strix::pair::ProtocolError(std::string("looped TP disagrees on ") + field);
    };
    // Speculation: one shared resolver (hip_spec_defaults.hpp). --dump-logits needs every position's logits: one row per step.
    auto plan = looped ? loop_spec : resolve_hip_dense_spec(model, spec_args, !dump.empty() || penalized);
    std::unique_ptr<HipMtpChain> chain;
    std::unique_ptr<strix::spec::DraftRows> drows;
    if (!plan.mtp_source.empty() && (!loop_pair || tp_rank == 0)) {
        if (looped) E->load_loop_mtp(plan.mtp_source, loop_setup.spec);
        else E->load_mtp(plan.mtp_source);
        chain = std::make_unique<HipMtpChain>(*E, false, HipEngine::mtp_max_rows());
        if (tp_rank < 0 || loop_pair)
            chain->set_kv_catchup(strix::envcfg::flag("STRIX_QWEN35_MTP_KV_CATCHUP", true));
        chain->set_device_feed(plan.device_feed);  // --chain-feed (shared spec flags)
        if (plan.draft_rows && (!looped || E->supports_draft_rows()))
            drows = std::make_unique<strix::spec::DraftRows>(hip_dense_draft_rows_config(V, plan));
    }
    std::printf("spec: %s (mtp %s%s%s), draft rows %s, chain feed %s\n", chain ? "mtp" : "off", plan.mtp_reason.c_str(),
                plan.mtp_source.empty() ? "" : " ", plan.mtp_source.c_str(), drows ? "subset" : "full",
                chain && chain->device_feed() ? "device" : "host");
    std::vector<float> dumped;
    strix::serve::SerialRowSelection selection(row_rule, penalties, uprompt, V);
    if (penalized)
        std::printf("token penalties: presence %g frequency %g repetition %g (logit-transform-v1; host rows, speculation off)\n",
                    penalties.presence, penalties.frequency, penalties.repetition);
    const auto sample_row = [&](HipRowsOut row, unsigned index, std::uint64_t position) {
        if (!row.logits) throw std::logic_error("host-selected decode requires target logits");
        row.logits += std::size_t(index) * V;
        return selection.select(position,
            [&](strix::TokenSampler& sampler, std::uint64_t pos, std::uint32_t& id) {
                return E->sample_logits_rows(row, sampler, pos, std::span(&id, 1));
            },
            [&](std::span<float> logits) { E->read_logits(row, 1U, logits.data()); });
    };
    std::uint32_t top[HipEngine::max_rows()];
    auto forward = [&](unsigned n, const int* ids) {
        std::uint32_t t[HipEngine::max_rows()];
        for (unsigned i = 0; i < n; ++i) t[i] = std::uint32_t(ids[i]);
        const auto o = E->forward_commit(t, n, dump.empty() ? LogitRows::last : LogitRows::all);
        E->read_top(o, dump.empty() ? 1U : n, top);
        if (!dump.empty()) {
            const auto at = dumped.size();
            dumped.resize(at + std::size_t(n) * V);
            E->read_logits(o, n, dumped.data() + at);
        }
        return o;
    };
    // Prompt windows (shared plan, prefill_windows.hpp): chunked by the width the engine resolved, logits only where the
    // plan asks (the last window; every row on the diagnostic dump paths).
    // State image (--state-in / --state-out): the shared codec (strix/session/state_image.hpp, published with
    // session/checkpoint_io.hpp), one region "layers" = HipEngine::export_state of every layer; the layout key binds the
    // model file, geometry and the resolved prompt windows, the token history binds the prompt prefix.
    namespace si = strix::session::state_image;
    std::size_t resumed = 0;  // prompt positions imported from --state-in (the windows below start there)
    const auto& state_cf = E->config();
    const std::string state_layout = "qwen35-hip-state v1 model_bytes=" + std::to_string(std::filesystem::file_size(model)) +
                                     " layers=" + std::to_string(state_cf.layers) + " hidden=" + std::to_string(state_cf.hidden) +
                                     " prefill_rows=" + std::to_string(E->prefill_rows()) + " exact=" + (opt.wide_exact ? "1" : "0");
    if (!state_in.empty() || !state_out.empty()) {
        if (tp_rank >= 0 || chain || repeat > 1U || pf.row_path())
            throw std::invalid_argument("--state-in / --state-out: one rank, --no-mtp, one pass, window path");
    }
    if (!state_in.empty()) {
        const auto image = si::load(state_in, state_layout);
        if (image.tokens.size() != image.position || image.position == 0 || image.position >= uprompt.size() ||
            !std::equal(image.tokens.begin(), image.tokens.end(), uprompt.begin()))
            throw std::invalid_argument("--state-in: the image's tokens are not a strict prefix of the prompt");
        if (image.regions.size() != 1U || image.regions[0].name != "layers")
            throw std::runtime_error("--state-in: the image holds no 'layers' region");
        resumed = static_cast<std::size_t>(image.position);
        E->bench_seek(static_cast<std::uint32_t>(resumed));  // committed = the image's positions (the state size follows)
        const auto& bytes = image.regions[0].bytes;
        if (bytes.size() != E->state_bytes(0, state_cf.layers))
            throw std::runtime_error("--state-in: the 'layers' region differs from this engine's state at the image's positions");
        E->import_state(0, state_cf.layers, static_cast<std::uint32_t>(resumed), bytes.data());
        std::printf("state in: %s, %zu positions, %zu bytes\n", state_in.c_str(), resumed, bytes.size());
    }
    const PrefillPlan pplan = plan_prefill(pf, prompt.size() - resumed, E->prefill_rows(), HipEngine::max_rows());
    std::size_t logit_windows = 0;
    for (const auto& w : pplan.windows) logit_windows += w.tops() ? 1U : 0U;
    std::printf("prefill windows: requested %s, resolved %u rows, %s path, %zu windows, logits on %zu\n",
                pplan.requested ? std::to_string(pplan.requested).c_str() : "engine default", pplan.width,
                pplan.row_path ? "row (diagnostic)" : "forward_commit", pplan.windows.size(), logit_windows);
    std::vector<std::uint32_t> ptop(std::max(E->prefill_rows(), HipEngine::max_rows()));
    std::uint32_t first_top = 0;  // the selected token after the prompt
    double pf_ms = 0.0;
    // Opt-in context-parallel window ring prefill (strix/pair/window_ring.hpp, default off until hardware-gated):
    // window k runs on rank k % 2 through every layer; layer state rows cross between windows (full GDN state + conv
    // history for recurrent layers, window K/V rows for attention layers). Every window runs the exact one-node kernels
    // on the one-node inputs, so state and first token are bitwise equal to one-node prefill.
    const bool pf_window_ring = strix::envcfg::flag("STRIX_QWEN27_PF_WINDOW_RING", false);
    const bool ring_prefill = pf_window_ring && !looped && tp_opened && tp_rates.size() == 2U && repeat == 1U && resumed == 0U &&
                              state_out.empty() && dump.empty() && !pplan.row_path && pf.tf_rows == 0U && E->config().layers >= 2U &&
                              strix::pair::ring::admits(uprompt.size(), E->prefill_rows()) &&
                              pplan.windows.size() == strix::pair::layers::windows(uprompt.size(), E->prefill_rows()).size();
    if (pf_window_ring && !ring_prefill) {
        std::fprintf(stderr, "qwen35: STRIX_QWEN27_PF_WINDOW_RING=1 ignored (requires world=2 pair, single non-looped pass, "
                             "no dump/state-out/row-path, and >= 2 prefill windows of %u rows for %zu tokens)\n",
                     E->prefill_rows(), uprompt.size());
    }
    // Layer-split prefill of the tensor-parallel pair (shared layer pipeline, strix/pair/layer_pipeline.hpp): stage 0 runs
    // the leading layers, stage 1 the rest, window by window over the pair link (a flow shop: the wall is ~(W + 1) / 2 window
    // times instead of W), then every layer's state is handed to the other rank and the head stage returns the final
    // trunk rows the MTP chain reads. Each layer range runs the same launches as the whole range, so the state, the first
    // token and the drafter feed are the replicated prefill's, bit for bit. STRIX_TP_PREFILL_SPLIT=0 keeps the replicated one.
    const bool split_prefill = !ring_prefill && tp_opened &&
                               !strix::pair::layers::tp_prefill_split_refusal(strix::envcfg::flag("STRIX_TP_PREFILL_SPLIT", true),
                                                                            looped, E->config().layers, true) &&
                               repeat == 1U && resumed == 0U && state_out.empty() && dump.empty() && !pplan.row_path && pf.tf_rows == 0U &&
                               strix::pair::layers::pipeline_prefill_wins(pplan.windows.size()) &&
                               pplan.windows.size() == strix::pair::layers::windows(uprompt.size(), E->prefill_rows()).size();
    if (tp_opened && !ring_prefill && !split_prefill) make_tpg();
    if (ring_prefill) {
        namespace layers = strix::pair::layers;
        namespace ring = strix::pair::ring;
        const std::uint32_t L = E->config().layers, width = E->prefill_rows();
        const unsigned rank = static_cast<unsigned>(tp_rank);
        const auto wins = layers::windows(uprompt.size(), width);
        const std::size_t last = wins.size() - 1U;
        const std::size_t row_bytes = E->hidden_row_bytes();
        const auto stream = static_cast<hipStream_t>(E->stream_handle());
        const auto hk = [](hipError_t e, const char* what) { if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e)); };
        auto* host = tp_opened->host.get();
        const std::uint64_t identity = layers::fnv(layers::fnv(14695981039346656037ULL,
            "qwen35-tp-ring|" + std::to_string(std::filesystem::file_size(model)) + "|" + std::to_string(L) + "|" + std::to_string(width)),
            std::span<const std::uint32_t>(uprompt));
        E->reset();
        if (chain) chain->reset();
        E->sync();
        const auto t_pf0 = std::chrono::steady_clock::now();
        std::vector<std::byte> tail_store;
        if (chain) tail_store.resize(uprompt.size() * row_bytes);
        ring::Ops ops;
        ops.run = [&](std::size_t k, const layers::Window& w, std::uint32_t l) {
            if (l == 0U) E->bench_seek(w.start);
            const bool is_last_win = k == last;
            const bool is_last_layer = l + 1U == L;
            const auto want = (is_last_win && is_last_layer) ? LogitRows::last : LogitRows::none;
            const auto o = E->forward_range(l, l + 1U, l == 0U ? uprompt.data() + w.start : nullptr, w.rows, want);
            if (!is_last_layer) return;
            if (is_last_win) {
                if (host_rows) first_top = sample_row(o, 0U, uprompt.size());
                else E->read_top(o, 1, &first_top);
            }
            if (chain) {
                hk(hipMemcpyAsync(tail_store.data() + std::size_t(w.start) * row_bytes, o.hidden_post,
                                  std::size_t(w.rows) * row_bytes, hipMemcpyDeviceToHost, stream), "ring tail rows copy");
                E->sync();
            }
        };
        ops.bytes = [&](const layers::Window& w, std::uint32_t l) {
            return E->state_row_bytes(l, w.start, w.start + w.rows);
        };
        ops.save = [&](const layers::Window& w, std::uint32_t l, std::span<std::byte> out) {
            E->export_state_rows(l, w.start, w.start + w.rows, out.data());
        };
        ops.load = [&](const layers::Window& w, std::uint32_t l, std::span<const std::byte> in) {
            E->import_state_rows(l, w.start, w.start + w.rows, in.data());
        };
        std::size_t max_ring_bytes = 0U;
        for (std::uint32_t l = 0; l < L; ++l) {
            max_ring_bytes = std::max(max_ring_bytes, E->state_row_bytes(l, wins.front().start, wins.front().start + wins.front().rows));
            if (wins.back().rows != wins.front().rows)
                max_ring_bytes = std::max(max_ring_bytes, E->state_row_bytes(l, wins.back().start, wins.back().start + wins.back().rows));
        }
        ops.allocator.allocate = [&hk](std::size_t bytes) -> std::byte* {
            void* ptr = nullptr;
            hk(hipHostMalloc(&ptr, bytes, hipHostMallocDefault), "window ring pinned slab alloc");
            return static_cast<std::byte*>(ptr);
        };
        ops.allocator.deallocate = [](std::byte* ptr) {
            if (ptr != nullptr) (void)hipHostFree(ptr);
        };
        ops.allocator.min_slab_bytes = max_ring_bytes;
        ring::Stats rs;
        {
            strix::pair::LinkMux mux([host](std::span<const std::byte> d) { host->send(d); },
                                     [host](std::span<std::byte> d) { host->receive(d); },
                                     [host](const std::string& why) { host->abort(why); },
                                     1U, std::size_t{16} << 20U);
            const ring::Link lk{[&mux](std::span<const std::byte> d) { mux.send(0U, d); },
                                [&mux](std::span<std::byte> d) { mux.receive(0U, d); },
                                [&mux](const std::string& why) { mux.abort(why); }};
            rs = ring::prefill(wins, L, rank, identity, lk, ops, 16U);
            mux.close();
        }
        const double ring_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
        E->bench_seek(static_cast<std::uint32_t>(uprompt.size()));
        if (rank == ring::owner(last)) host->send(std::as_bytes(std::span(&first_top, 1U)));
        else host->receive(std::as_writable_bytes(std::span(&first_top, 1U)));
        double observe_ms = 0.0;
        if (chain) {
            const auto send_own = [&] {
                for (std::size_t k = rank; k < wins.size(); k += 2U)
                    host->send(std::span<const std::byte>(tail_store.data() + std::size_t(wins[k].start) * row_bytes,
                                                          std::size_t(wins[k].rows) * row_bytes));
            };
            const auto recv_peer = [&] {
                for (std::size_t k = 1U - rank; k < wins.size(); k += 2U)
                    host->receive(std::span<std::byte>(tail_store.data() + std::size_t(wins[k].start) * row_bytes,
                                                       std::size_t(wins[k].rows) * row_bytes));
            };
            if (rank == 0U) { send_own(); recv_peer(); }
            else { recv_peer(); send_own(); }
            float* dev = nullptr;
            hk(hipMalloc(&dev, std::size_t(width) * row_bytes), "ring tail rows buffer");
            const auto o0 = std::chrono::steady_clock::now();
            for (const auto& w : wins) {
                hk(hipMemcpyAsync(dev, tail_store.data() + std::size_t(w.start) * row_bytes,
                                  std::size_t(w.rows) * row_bytes, hipMemcpyHostToDevice, stream), "ring tail rows upload");
                HipRowsOut rows;
                rows.hidden_post = dev;
                rows.hidden_pre = dev;
                const bool last_w = std::size_t(w.start) + w.rows == uprompt.size();
                chain->observe_prefill(rows, w.rows, uprompt.data() + w.start, last_w ? first_top : uprompt[w.start + w.rows]);
                E->sync();
            }
            observe_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - o0).count();
            hk(hipFree(dev), "ring tail rows buffer free");
        }
        E->sync();
        pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
        std::printf("prefill window ring: rank %u, %zu windows (here %zu) of %u rows: ring %.1f ms (run %.1f, wait %.1f, "
                    "load %.1f, save %.1f, send-wait %.1f; sent %.1f MB, recv %.1f MB), chain feed %.1f ms, total %.1f ms = %.1f tok/s\n",
                    rank, wins.size(), rs.windows_here, width, ring_ms, rs.run_ms, rs.wait_ms, rs.load_ms, rs.save_ms,
                    rs.send_wait_ms, double(rs.sent) / 1e6, double(rs.received) / 1e6, observe_ms, pf_ms,
                    double(prompt.size()) * 1000.0 / pf_ms);
        make_tpg();
    }
    if (split_prefill) {
        namespace layers = strix::pair::layers;
        const std::uint32_t L = E->config().layers, width = split_width;
        const auto place = layers::pair_placement(L, std::uint32_t(tp_rank), strix::plan::uniform_rank_cut(L), tp_devices);
        const auto wins = layers::windows(uprompt.size(), width);
        const std::size_t row_bytes = E->hidden_row_bytes();
        const auto stream = static_cast<hipStream_t>(E->stream_handle());
        const auto hk = [](hipError_t e, const char* what) { if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e)); };
        auto* host = tp_opened->host.get();
        layers::Link peer;
        peer.send = [host](std::span<const std::byte> b) { host->send(b); };
        peer.receive = [host](std::span<std::byte> b) { host->receive(b); };
        const layers::Link* up = place.embeds() ? nullptr : &peer;
        const layers::Link* down = place.head() ? nullptr : &peer;
        const std::uint64_t identity = layers::fnv(layers::fnv(14695981039346656037ULL,
            "qwen35-tp-split|" + std::to_string(std::filesystem::file_size(model)) + "|" + std::to_string(L) + "|" + std::to_string(width)),
            std::span<const std::uint32_t>(uprompt));
        if (chain) chain->reset();
        E->set_stage(place.first(), place.last());
        E->sync();
        layers::line_barrier(up, down);   // both ranks start the timed phase together
        const auto t_pf0 = std::chrono::steady_clock::now();
        std::vector<std::byte> tail_store;   // head stage: the final trunk rows (post-norm) of every window, for stage 0's chain
        if (chain && place.head()) tail_store.resize(uprompt.size() * row_bytes);
        const auto observe = [&](const HipRowsOut& rows, const layers::Window& w) {
            const bool last = std::size_t(w.start) + w.rows == uprompt.size();
            chain->observe_prefill(rows, w.rows, uprompt.data() + w.start, last ? first_top : uprompt[w.start + w.rows]);
        };
        HipRowsOut o;
        layers::StageOps ops;
        ops.row_bytes = row_bytes;
        ops.forward = [&](std::span<const std::uint32_t> tok, const layers::Window& w, bool head) {
            o = E->forward_range(place.first(), place.last(), tok.data(), w.rows, head ? LogitRows::last : LogitRows::none);
            if (!place.head()) return;
            if (head) {
                if (host_rows) first_top = sample_row(o, 0U, uprompt.size());
                else E->read_top(o, 1, &first_top);
            }
            if (!chain) return;
            observe(o, w);
            hk(hipMemcpyAsync(tail_store.data() + std::size_t(w.start) * row_bytes, o.hidden_post, std::size_t(w.rows) * row_bytes,
                              hipMemcpyDeviceToHost, stream), "tail rows copy");
        };
        ops.seam = [&](strix::pair::PipeFrame& f, bool save, std::size_t bytes) { f.staging->copy(save, 0, E->hidden_rows(), bytes); };
        ops.fence = [&] { E->sync(); };
        const auto make_pipe = [&](unsigned role, std::uint32_t at) {
            strix::pair::PipeOptions po;
            po.validate = layers::validator(identity, wins.size(), at, width, row_bytes);
            po.profile_label = "q35-tp-prefill-split";
            po.delivery_verified = strix::pair::agreed_delivery_verified(*host);  // negotiated, both ranks the same
            return std::make_unique<strix::pair::Pipe>(role, wins.size(),
                [host](std::span<const std::byte> d) { host->send(d); }, [host](std::span<std::byte> d) { host->receive(d); },
                [host] { host->abort("qwen35 tp prefill split stopped"); }, std::move(po),
                [&] { return strix::pair::make_hip_pipe_staging(std::size_t(width) * row_bytes, [stream] { return stream; }); });
        };
        auto pin = up ? make_pipe(1U, place.first()) : nullptr;
        auto pout = down ? make_pipe(0U, place.last()) : nullptr;
        const auto st = layers::prefill(place, uprompt, width, identity, pin.get(), pout.get(), ops);
        E->sync();
        pin.reset();
        pout.reset();
        const double stage_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
        layers::line_barrier(up, down);   // before the first non-pipe byte: both stages have left their pipes
        const auto ms_since_pf = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count(); };
        const double barrier_at = ms_since_pf();
        // state hand-off: every layer to the other rank (both directions), the first token with it
        layers::RelayOps rops;
        rops.save = [&](std::uint32_t layer) {
            std::vector<std::byte> img(E->state_bytes(layer, layer + 1U));
            E->export_state(layer, layer + 1U, img.data());
            return img;
        };
        // Receiver-side length guard of the shared relay: the exact bytes of one layer of this engine's state at the
        // committed prompt, checked against each header before its payload is allocated or read.
        rops.layer_bytes = [&](std::uint32_t layer) { return std::uint64_t{E->state_bytes(layer, layer + 1U)}; };
        rops.load = [&](std::uint32_t layer, std::span<const std::byte> img) {
            E->import_state(layer, layer + 1U, E->committed(), img.data());
        };
        rops.checksum = [](std::span<const std::byte> img) { return strix::dist::crc32c(img); };
        std::printf("prefill split state: %s, window %u rows\n", duplex_state ? "duplex" : "serial", width);
        const auto rs = [&] {
            if (!duplex_state) return layers::share_state(place, first_top, up, down, rops);
            const strix::dist::PairAbortOnUnwind abort(host, place.stage);
            return layers::share_state_duplex(place, first_top, peer, rops,
                [host](auto tx, auto rx) { host->exchange(tx, rx); });
        }();
        first_top = rs.token;
        const double handoff_at = ms_since_pf();
        std::uint64_t tail_bytes = 0;
        double observe_ms = 0.0;   // stage 0: chain feed + upload of the returned rows (the rest of the tail time is waiting for the head)
        if (chain) {   // stage 0 feeds its chain from the rows the head computed
            float* dev = nullptr;
            if (!place.head()) hk(hipMalloc(&dev, std::size_t(width) * row_bytes), "tail rows buffer");
            layers::TailOps tail;
            tail.row_bytes = row_bytes;
            tail.checksum = [](std::span<const std::byte> img) { return strix::dist::crc32c(img); };
            tail.save = [&](std::uint32_t w, std::span<std::byte> out) { std::memcpy(out.data(), tail_store.data() + std::size_t(wins[w].start) * row_bytes, out.size()); };
            tail.load = [&](std::uint32_t, const layers::Window& w, std::span<const std::byte> in) {
                hk(hipMemcpyAsync(dev, in.data(), in.size(), hipMemcpyHostToDevice, stream), "tail rows upload");
                HipRowsOut rows;
                rows.hidden_post = dev;
                rows.hidden_pre = dev;
                const auto o0 = std::chrono::steady_clock::now();
                observe(rows, w);
                E->sync();   // the chain's copy of the rows is enqueued before the buffer is reused
                observe_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - o0).count();
            };
            tail_bytes = layers::return_rows(place, uprompt.size(), width, up, down, tail);
            if (dev) hk(hipFree(dev), "tail rows buffer free");
        }
        E->sync();
        E->set_stage(0U, L);
        pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
        std::printf("prefill layer split: stage %u layers [%u, %u) of %u, %zu windows of %u rows: stages %.1f ms (seam wait %.1f, seal %.1f), "
                    "state hand-off %.1f MB in %llu layer messages %.1f ms (%llu resends), tail rows %.1f MB, total %.1f ms = %.1f tok/s; marks: barrier %.1f, hand-off done %.1f ms, chain feed of the returned rows %.1f ms\n",
                    place.stage, place.first(), place.last(), L, wins.size(), width, stage_ms, st.wait_ms, st.seal_ms,
                    double(rs.bytes) / 1e6, static_cast<unsigned long long>(rs.messages), rs.ms, static_cast<unsigned long long>(rs.resends), double(tail_bytes) / 1e6, pf_ms,
                    double(prompt.size()) * 1000.0 / pf_ms, barrier_at, handoff_at, observe_ms);
        make_tpg();
    }
    for (unsigned pass = 0; pass < ((ring_prefill || split_prefill) ? 0U : repeat); ++pass) {
    if (pass) { E->reset(); dumped.clear(); }
    if (chain) chain->reset();
    const auto t_pf0 = std::chrono::steady_clock::now();
    for (const auto& w : pplan.windows) {
        const auto o = E->forward_prefill(uprompt.data() + resumed + w.at, w.rows, w.want);
        const bool last = resumed + w.at + w.rows == prompt.size();
        if (const unsigned m = w.tops()) {
            // A window of more rows than the decode window returns every row's logits but only the last row's argmax
            // (engine: the all-rows head of a wide window); read what it returns.
            const unsigned tops = m > HipEngine::max_rows() ? 1U : m;
            if (host_rows && last) first_top = sample_row(o, m - 1U, uprompt.size());
            else {
                E->read_top(o, tops, ptop.data());
                first_top = ptop[tops - 1U];
            }
            if (!dump.empty()) {
                const auto at = dumped.size();
                dumped.resize(at + std::size_t(m) * V);
                E->read_logits(o, m, dumped.data() + at);
            }
        }
        if (chain) chain->observe_prefill(o, w.rows, uprompt.data() + resumed + w.at,
                                         last ? first_top : uprompt[resumed + w.at + w.rows]);
    }
    pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
    if (repeat > 1U)
        std::printf("prefill %u/%u (%s): %zu tokens %.1f ms = %.1f tok/s\n", pass + 1U, repeat,
                    pass == 0U ? "cold" : pass + 1U == repeat ? "warm" : "mid", prompt.size(), pf_ms, double(prompt.size()) * 1000.0 / pf_ms);
    }
    // The first reply token enters the penalty history once, after every prefill route: a layer-split rank that received
    // it from the head rank records the same token as the rank that selected it.
    agree(first_top, "the prompt selection");
    selection.accept(first_top);
    if (opt.prefill_liveness)
        std::printf("prefill liveness: trunk K/V-only windows %llu\n",
                    static_cast<unsigned long long>(E->prefill_kv_only_windows()));
    if (resumed) std::printf("prompt %zu tokens (state in at %zu: %zu prefilled): %.1f ms\n", prompt.size(), resumed, prompt.size() - resumed, pf_ms);
    else std::printf("prompt %zu tokens: %.1f ms\n", prompt.size(), pf_ms);
    if (!state_out.empty()) {
        E->sync();
        si::Image image;
        image.layout = state_layout;
        image.position = uprompt.size();
        image.tokens = uprompt;
        image.regions.push_back({"layers", std::vector<std::byte>(E->state_bytes(0, state_cf.layers))});
        E->export_state(0, state_cf.layers, image.regions[0].bytes.data());
        si::save(state_out, image);
        std::printf("state out: %s, %zu positions, %zu bytes\n", state_out.c_str(), prompt.size(), image.regions[0].bytes.size());
    }
    std::vector<std::uint32_t> generated;
    // TP placement, decided once from measurements by the shared planner (strix/pair/planner.hpp): the one-node pass is
    // measured now on both ranks (each holds the whole pack; timed windows, discarded), agreed max; the stage model's
    // residual over it (launches, host gaps) is priced as fixed work on every rank (split::with_measured_single); the trip
    // is the start-up probe of the route the decode runs (chained gathers, the step's form), agreed by both ranks. A losing
    // plan keeps both ranks decoding one node (the same ids); --tp-force runs the split anyway.
    bool tp_on = false;
    double tp_pred_ms = 0.0;
    if (tp_rank >= 0) {
        namespace psp = strix::pair::split;
        namespace ppl = strix::pair::planner;
        // One decode pass as split stages (strix/pair/split_plan.hpp): weights + recurrent state + KV read once, every
        // projection split by column shares, 4 all-gathers per layer + the argmax pick (exact joins).
        strix::pair::tp::LoopTraffic traffic;
        if (looped) {
            traffic = E->loop_tp_traffic(full_logits);
        } else {
            const auto& cf = E->config();
            const double pass_bytes = double(E->weight_bytes()) + double(E->state_bytes_per_pass()) +
                                      double(E->kv_bytes_per_position()) * double(E->committed());
            traffic.gather_row = (8.0 * cf.hidden + 2.0 * (double(cf.heads) * cf.head_dim + cf.intermediate)) / 4.0;
            traffic.stages = psp::uniform_layers(cf.layers, pass_bytes / double(cf.layers), 1024U, 4U, traffic.gather_row, 1U);
        }
        auto& [stages, gather_row] = traffic;
        std::vector<double> bpms;
        for (const double g : tp_rates) bpms.push_back(g * 1e6);  // GB/s -> bytes/ms
        const double one_ms = tpg->agree_max(hip_dense_measure_pass(*E, first_top));
        const auto cal = psp::with_measured_single(stages, psp::Pass{}, *std::min_element(bpms.begin(), bpms.end()), one_ms);
        const auto lc = tpg->measure_link(std::uint64_t(gather_row));
        const auto trip = strix::pair::tp::trip_cost(lc, tp_trip_us);
        std::printf("tp calibration: one node pass %.1f ms measured (timed windows, agreed max), stage model %.1f ms, fixed residual %.1f ms\n",
                    one_ms, cal.model_ms, cal.fixed_ms);
        std::printf("tp link cost: %s; trip %.1f us%s, %s\n", lc.describe().c_str(), trip.latency_ms * 1000.0,
                    tp_trip_us > 0.0 ? " (--tp-trip-us)" : " (measured)", tpg->link().route_label().c_str());
        // The probe is the step's join form (gathers enqueued back to back behind work, no host wait): the in-token class.
        auto set = strix::device::rank_set(bpms, strix::device::FactSource::declared, "tp");
        strix::dist::LinkCost tc = lc;
        tc.latency_us = trip.latency_ms * 1000.0;
        strix::device::set_measured(set, 0U, 1U, strix::device::GapClass::in_token, tc);
        ppl::Costs pc;
        pc.set = &set;
        pc.route = tpg->link().route_for(std::uint64_t(gather_row));  // the route the step's gathers take
        if (tp_gap_us >= 0.0) {
            pc.gap_measured[static_cast<std::size_t>(strix::pair::GatherRoute::staged)] = true;
            pc.segment_gap_us[static_cast<std::size_t>(strix::pair::GatherRoute::staged)] = tp_gap_us;
        }
        ppl::Request rq;
        rq.regime = ppl::Regime::decode_plain;  // the plain pass decides (verify windows scale the same split)
        rq.forced = tp_force;
        rq.force = ppl::Form::tensor;
        const auto tp_plan = ppl::plan(stages, pc, rq);
        std::printf("%s\n", tp_plan.line.c_str());
        for (const auto& l : ppl::refusal_lines(tp_plan)) std::printf("%s\n", l.c_str());
        tp_on = tp_plan.chosen.form == ppl::Form::tensor;
        agree(tp_on, "decode placement");
        tp_pred_ms = tp_plan.all[static_cast<std::size_t>(ppl::Form::tensor)].ms;
        std::printf("tp placement: one rank %.1f ms/pass, %zu ranks %.1f ms/pass -> %s\n", tp_plan.single_ms, tp_rates.size(), tp_pred_ms,
                    tp_on ? (tp_force ? "decode on all ranks (forced)" : "decode on all ranks") : "decode stays on one node (both ranks)");
        if (tp_on) {
            E->enable_tp(std::uint32_t(tp_rank), tp_rates,
                         HipEngine::TpGather{&tpg->link(), &strix::xport::tp_gather::HipPairGather::Link::fn,
                                             &strix::xport::tp_gather::HipPairGather::Link::hint},
                         full_logits);
            std::printf("%s\n", E->tp_receipt().c_str());
        }
    }

    // Speculation costs of this device (hip_spec_defaults.hpp hip_dense_measure_costs): after the prompt, before the decode
    // clock starts; discarded windows, the committed state is untouched.
    const bool scalar_x = strix::core::dense_iu4::scalar_x();
    HipDenseCosts costs = hip_dense_table_costs(scalar_x);
    const bool native_pair = tp_rank >= 0 && !loop_pair;
    const bool room = maxpos - E->committed() >= HipEngine::max_rows();
    const bool tp_calibrate = native_pair && plan.costs == HipDenseCostMode::calibrated && !plan.speculation_off;
    if (native_pair) {
        // Check before entering any optional verify gathers, including when placement kept both ranks local.
        const std::uint32_t mine = (tp_calibrate ? 1U : 0U) |
                                   (chain ? 2U : 0U) | (room ? 4U : 0U) | (tp_on ? 8U : 0U) | (scalar_x ? 16U : 0U);
        std::uint32_t peer = 0;
        tpg->exchange_control(&mine, &peer, sizeof(mine), control_step++);
        if (mine != peer) throw strix::pair::ProtocolError("TP ranks disagree on speculation calibration settings");
    }
    if (chain || tp_calibrate || (loop_pair && !plan.speculation_off)) {
        const auto tc = std::chrono::steady_clock::now();
        if (room) {
            costs = hip_dense_measure_costs(*E, plan.costs, scalar_x, first_top);
            if (tp_calibrate)
                costs = hip_dense_tp_agree_costs(costs, scalar_x, [&](double ms) { return tpg->agree_max(ms); });
        }
        std::printf("spec costs: %s (%s), %.0f ms\n", hip_dense_cost_mode_name(plan.costs),
                    costs.source == HipDenseCostSource::calibrated ? (native_pair ? "rank maximum" : "measured on this device")
                    : plan.costs == HipDenseCostMode::table ? "compiled table"
                                                                      : "compiled table, FALLBACK",
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count());
    }

    std::atomic<bool> run{true};
    std::atomic<long> clk_sum{0}, clk_n{0}, busy_sum{0};
    std::string last_clk;
    std::thread sampler([&] {
        while (run) {
            last_clk = sysfs_clock();
            clk_sum += std::atol(last_clk.c_str() + last_clk.find(' ') + 1);
            ++clk_n;
            busy_sum += std::max(0, sysfs_busy());
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    });
    // A failed exchange (peer rank lost) throws out of the decode below: the sampler must be stopped and joined while
    // unwinding, or ~thread on a joinable thread calls std::terminate before main's catch prints the published reason.
    struct SamplerJoin {
        std::atomic<bool>& run;
        std::thread& thread;
        ~SamplerJoin() {
            run = false;
            if (thread.joinable()) thread.join();
        }
    } sampler_join{run, sampler};
    std::uint64_t steps = 0, accepted = 0;
    std::string spec_lines;  // k histogram + strix-spec-stats (per-depth offered / accepted, verify walls per rows)
    const bool speculative = !plan.speculation_off && state_in.empty() && state_out.empty();
    const auto start_committed = E->committed();
    const bool pipelined = gen > 1U && stop_tokens.empty() && !speculative && !host_rows && dump.empty() && state_in.empty() && state_out.empty() && !pplan.row_path &&
        E->supports_pipelined_decode() && strix::envcfg::flag("STRIX_RESIDENT_DECODE", false);
    const auto t0 = std::chrono::steady_clock::now();
    namespace sp = strix::spec;
    const auto round_exchange = [&](const std::uint8_t* mine, std::uint8_t* peer) {
        tpg->exchange_control(mine, peer, sp::pair_round::kMessageBytes, control_step++);
    };
    const auto position_of_target = [&] { return std::uint64_t{E->committed()}; };
    if (speculative && loop_pair && tp_rank == 1) {
        // Only the leader selects windows and runs the calibrated sidecar. The peer
        // receives the exact same inputs and prefix commits, including stop truncation.
        sp::EngineVerifyTarget<HipEngine> target(*E);
        const auto follow = sp::pair_round::pair_follow(target, round_exchange, position_of_target, nullptr, &generated);
        steps = follow.passes;
        accepted = follow.committed - steps;
    } else if (speculative) {  // every proposed token is verified against the target
        std::vector<std::uint32_t> out;
        out.reserve(std::max(gen, 1U));
        out.push_back(first_top);
        if (drows) {  // the subset is chosen by the prompt first: its share of the head is the draft price (fixed costs)
            drows->begin(uprompt);
            drows->admit(std::span<const std::uint32_t>(out.data(), 1));
        }
        const double head_fraction = drows ? double(drows->rows()) / double(V) : 1.0;
        auto bc = hip_dense_block_config(plan, head_fraction, costs);
        if (loop_pair) {
            bc.max_block = std::min(bc.max_block, sp::pair_round::kMaxRows);
            bc.chain_max_k = std::min(bc.chain_max_k, bc.max_block - 1U);
        }
        sp::BlockSetup setup;
        setup.max_rows = bc.max_block;
        setup.tune = [&](sp::BlockConfig& config) { config = bc; };
        setup.seed = [&](sp::BlockDrafter& drafter) { hip_dense_seed_verify(drafter, bc.max_block, bc.fixed_costs, costs); };
        sp::DeclaredArms drafters(strix::model_data::qwen3_8_27b::drafter::arms, setup,
            [&](std::string_view name) -> sp::ChainDrafter* { return name == "mtp" ? chain.get() : nullptr; }, tp_on);
        auto& selector = drafters.selector();
        std::printf("spec config: costs %s (%s), verify ms r1 %.1f r2 %.1f r3 %.1f r4 %.1f r8 %.1f r16 %.1f (iu4 scalar_x %d), "
                    "draft flush %.2f step %.2f ms (head %.1f %%), chain cap %u, max block %u, sources copy%s%s, context cost %s\n",
                    hip_dense_cost_mode_name(plan.costs), costs.source == HipDenseCostSource::calibrated ? "calibrated" : "table",
                    hip_dense_verify_ms(costs, 1), hip_dense_verify_ms(costs, 2), hip_dense_verify_ms(costs, 3),
                    hip_dense_verify_ms(costs, 4), hip_dense_verify_ms(costs, 8), hip_dense_verify_ms(costs, 16), int(scalar_x),
                    bc.chain_seed_flush_ms, bc.chain_seed_step_ms, 100.0 * head_fraction, bc.chain_max_k, bc.max_block,
                    bc.chain ? ",chain" : "", bc.hybrid ? ",hybrid" : "", sp::context_cost_name(selector.drafter(0).arbiter().config()).c_str());
        selector.commit(uprompt);
        selector.commit(std::span<const std::uint32_t>(out.data(), 1));
        std::uint64_t k_hist[HipEngine::max_rows()] = {};  // drafts verified per step
        E->set_draft_rows(drows.get());
        sp::EngineVerifyTarget<HipEngine> target(*E);
        if (auto* device_sampler = selection.device_sampler()) target.bind_device_sampler(device_sampler);
        if (chain) target.set_observer([&](const HipRowsOut& o, std::uint32_t r) { chain->observe_verify(o, r); });
        std::optional<sp::pair_round::PairVerifyLeader> leader;
        if (loop_pair) leader.emplace(target, round_exchange, position_of_target);
        sp::VerifyTarget& verifier = leader ? static_cast<sp::VerifyTarget&>(*leader) : target;
        sp::BlockSpeculator spec(selector, verifier, row_rule);
        spec.start(out[0]);
        while (out.size() < gen && !stops(out.back())) {
            sp::StepParams p;
            p.remaining = gen - std::uint32_t(out.size());
            p.max_rows = bc.max_block;
            p.context = E->committed();
            p.stop_tokens = stop_tokens;  // truncate accepted drafts at a stop, before target commit
            const auto r = spec.step(out, p);
            if (r.emitted == 0) break;
            ++steps;
            accepted += r.accepted;
            ++k_hist[std::min<std::uint32_t>(r.proposed, HipEngine::max_rows() - 1U)];
            if (drows) drows->admit(std::span<const std::uint32_t>(out.data() + out.size() - r.emitted, r.emitted));
        }
        if (leader) leader->finish(out);
        E->set_draft_rows(nullptr);
        generated = std::move(out);
        std::string hist;
        for (std::uint32_t k = 0; k < HipEngine::max_rows(); ++k)
            if (k_hist[k]) hist += " " + std::to_string(k) + ":" + std::to_string(k_hist[k]);
        spec_lines = "k hist (drafts verified: steps):" + hist + "\n";
        for (std::size_t arm = 0; arm < selector.size(); ++arm)
            spec_lines += selector.stats(arm).name + ": " + selector.drafter(arm).stats().line() + "\n";
    } else if (pipelined) {
        generated = E->decode_pipelined(first_top, std::max(gen, 1U));
    } else {
        const std::span<const std::uint32_t> stop_set(stop_tokens);
        const strix::SerialTokenContinuationRequest request{
            first_top, start_committed, V, maxpos, std::max(gen, 1U), stop_set.empty() ? 0U : stop_set.front(),
            !stop_set.empty(), stop_set.subspan(std::min<std::size_t>(1U, stop_set.size()))};
        generated = strix::execute_serial_token_continuation(request, [&](std::uint32_t input, std::uint64_t position) {
            const auto id = static_cast<int>(input);
            const auto row = forward(1, &id);
            const auto selected = host_rows ? sample_row(row, 0U, position + 1U) : top[0];
            agree(selected, "a decode selection");
            selection.accept(selected);
            return selected;
        }).generated_tokens;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    run = false;
    sampler.join();
    if (tpg) tpg->finish();  // the channel's last gathers are checked before any result is printed
    std::printf("decode host loop: %s\n", speculative ? "speculative" : pipelined ? "resident" : "scalar");
    if (samples) std::puts("sampling-v1: target rows use position-keyed coupled draws");
    if (looped) {
        // The rows the extrapolation ran on: a prompt that closes its thinking block leaves none during decode.
        const auto account = loop_setup.account(uprompt, generated);
        std::printf("loop thinking rows: prompt %llu, generated %llu of %zu fed (inside after prompt %d, omega %g, ids %s)\n",
                    static_cast<unsigned long long>(account.prompt), static_cast<unsigned long long>(account.generated),
                    generated.empty() ? std::size_t{0} : generated.size() - 1U, int(account.inside_after_prompt),
                    loop_setup.omega, loop_setup.think_source.c_str());
        if (const auto warning = loop_setup.account_warning(account); !warning.empty())
            std::fprintf(stderr, "%s\n", warning.c_str());
    }
    if (chain)
        std::printf("mtp catch-up: K/V-only chunks %llu\n", static_cast<unsigned long long>(chain->kv_calls()));
    std::printf("generated:");
    for (const auto t : generated) std::printf(" %u", t);
    std::printf("\n");
    if (steps)
        std::printf("spec: %zu tokens in %llu steps, E %.2f tokens/step (accepted drafts %llu), %.2f ms/step%s\n", generated.size() - 1U,
                    (unsigned long long)steps, double(generated.size() - 1U) / double(steps), (unsigned long long)accepted,
                    ms / double(steps), drows ? (", " + drows->describe()).c_str() : "");
    std::fputs(spec_lines.c_str(), stdout);
    if (generated.size() > 1U) {
        const auto emitted_steps = generated.size() - 1U;  // the first selection came from prefill
        const double per = ms / double(emitted_steps);
        const double mean_context = double(start_committed) + 0.5 * double(emitted_steps - 1U);
        const double bytes = double(E->weight_bytes()) + double(E->state_bytes_per_pass()) +
                             double(E->kv_bytes_per_position()) * mean_context;
        const double pass = steps ? ms / double(steps) : per;  // trunk passes: one per token, or one verify window per step
        std::printf("decode: %.2f ms/token, %.2f tok/s, %.1f GB/s, bytes/pass %.2f GB\n", per, 1000.0 / per,
                    bytes / pass / 1e6, bytes / 1e9);
        std::printf("gpu: sclk avg %ld MHz (last: %s), busy avg %ld %%\n", clk_n ? clk_sum / clk_n : 0L, last_clk.c_str(),
                    clk_n ? busy_sum / clk_n : 0L);
        if (tp_on) {
            const double passes = steps ? double(steps) : double(generated.size() - 1U);
            // link = host time in the exchange call (staged: producer tail + copy + wire; device routes: enqueue only);
            // rest = everything else of the pass wall.
            const auto& tl = tpg->link();
            const double n = double(tl.calls());
            std::printf("tp link: %llu gathers, %.1f per pass, route %s, link %.2f ms/pass (%.1f us/gather), rest %.2f ms/pass\n",
                        (unsigned long long)tl.calls(), n / passes, tl.route_label().c_str(),
                        tl.link_ms() / passes, n > 0.0 ? tl.link_ms() * 1000.0 / n : 0.0, (ms - tl.link_ms()) / passes);
            // the planner's prediction is per plain pass: compared only when every step is one token (no speculation)
            if (!steps) std::printf("plan_check: form=tensor pred_ms=%.1f measured_ms=%.1f err=%+.1f %%\n", tp_pred_ms, per, 100.0 * (tp_pred_ms - per) / per);
        }
    }
    if (!dump.empty()) {
        std::ofstream f(dump, std::ios::binary);
        f.write(reinterpret_cast<const char*>(dumped.data()), std::streamsize(dumped.size() * 4U));
        std::printf("dumped %zu positions x %u to %s\n", dumped.size() / V, V, dump.c_str());
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
