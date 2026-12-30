#pragma once

// Looped depth of the Qwen dense HIP engine: the family adapter over the shared loop command line
// (strix/serve/loop_cli.hpp: options, tier reader, depth resolver, receipt, thinking-row account). Only what this
// engine owns lives here, for both of its entry points (strix-hip-qwen35-decode and strix-hip-qwen35-serve):
//   - resolve_hip_loop_arithmetic: the one resolver of the tier, the prompt windows and the decode KV / walk a run
//     executes, so both entry points admit and refuse the same arithmetic before an engine is built;
//   - admit_hip_loop_serve: the server routes a looped depth cannot serve;
//   - load_hip_loop: the adapter load into HipEngine.
#include "strix/core/loop_adapter_file.hpp"
#include "strix/profile/model_preset.hpp"
#include "strix/profiles/qwen_dense_hip.hpp"
#include "strix/qwen35/hip_spec_defaults.hpp"
#include "strix/qwen35/hip_engine.hpp"
#include "strix/serve/loop_cli.hpp"

#include <chrono>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::qwen35 {

// The arithmetic of one run: the prompt-window resolution of the shared profile resolver and the decode KV / walk.
struct HipLoopArithmetic {
    profile::Resolution prefill;
    hip_profile::DecodeKvResolution decode_kv;
};

// Only native schedules may consume qualified native prefill defaults. FAST at changed
// depth admits an explicit wide window. Per-pass KV defaults to the exact walk.
[[nodiscard]] inline HipLoopArithmetic resolve_hip_loop_arithmetic(const serve::LoopCliSetup& setup, profile::Inputs inputs,
                                                                   const PrefillFlags& prefill,
                                                                   const hip_profile::KvFlags& kv,
                                                                   const hip_profile::Scope& scope = {}) {
    const bool looped = setup.looped();
    const bool quality = inputs.profile == profile::Name::quality;
    if (looped && quality && setup.description && setup.description->find("presets.quality"))
        inputs.profile = profile::resolve_model_preset(*setup.description, profile::Name::quality, "hip").levers;
    HipLoopArithmetic out{hip_profile::resolve_prefill(hip_profile::App::decode, inputs, prefill, HipEngine::max_rows(),
                                                       looped ? hip_profile::Scope{} : scope), {}};
    if (setup.reported()) {
        using Depth = profile::ProfileContract::Depth;
        out.prefill.depth = looped ? Depth::adapter : Depth::native;
    }
    if (looped) {
        if (quality) out.prefill.projected_quality = true;
        const auto base = out.prefill.base_profile();
        if (base != profile::Name::standard && base != profile::Name::fast)
            throw std::invalid_argument("qwen35-hip: --loop requires exact or fast arithmetic, incompatible with turbo");
        const auto width = hip_profile::resolved_width(hip_profile::App::decode, out.prefill, prefill);
        if (!prefill.row_path() && !prefill.exact && width > HipEngine::max_rows()) {
            if (base == profile::Name::standard)
                throw std::invalid_argument("qwen35-hip: --loop requires the exact prompt windows, incompatible with the " +
                                            std::to_string(width) + "-row window (use --wide-exact N or --profile fast)");
            const char* emulation = profile::environment(inputs.env, "STRIX_DENSE_FAST4_EMU");
            if (emulation && *emulation && std::string_view(emulation) != "0")
                throw std::invalid_argument("qwen35-hip: --loop wide prefill is incompatible with STRIX_DENSE_FAST4_EMU");
        }
        for (const auto& entry : out.prefill.entries)
            if (entry.lever->env == hip_profile::kLayersEnv && entry.status != profile::Status::off &&
                entry.value != entry.lever->builtin)
                throw std::invalid_argument(std::string("qwen35-hip: --loop cannot bind the physical layer list ") + std::string(hip_profile::kLayersEnv));
    }
    out.decode_kv = hip_profile::resolve_decode_kv(out.prefill.base_profile(), kv, looped, inputs.env);
    return out;
}

// Use the dense speculation opt-outs and draft-head policy. At changed depth only
// the declared, depth-matched predictor is eligible, on both the CLI and the server.
template <class Exists>
[[nodiscard]] HipDenseSpecPlan resolve_hip_loop_spec(const serve::LoopCliSetup& setup, const std::string& model,
                                                    HipDenseSpecArgs args, bool plain, bool iu4, Exists&& exists,
                                                    const char* env) {
    const auto no_embedded = [](const std::string&) { return false; };
    auto plan = resolve_hip_dense_spec(model, args, plain, no_embedded, env);
    if (plan.speculation_off) return plan;
    const auto draft = serve::resolve_loop_drafter(setup, model, args.mtp, exists);
    args.mtp = draft.path.empty() ? "off" : draft.path;
    args.draft_rows = args.draft_rows && iu4;
    plan = resolve_hip_dense_spec(model, args, false, no_embedded, env);
    plan.mtp_reason = draft.reason;
    return plan;
}
[[nodiscard]] inline HipDenseSpecPlan resolve_hip_loop_spec(const serve::LoopCliSetup& setup, const std::string& model,
                                                            const HipDenseSpecArgs& args, bool plain, bool iu4) {
    return resolve_hip_loop_spec(setup, model, args, plain, iu4,
                                 [](const auto& path) { return std::filesystem::is_regular_file(path); },
                                 envcfg::lookup_unrecorded(session::speculation_environment));
}

[[nodiscard]] inline serve::Json hip_loop_receipt(const serve::LoopCliSetup& setup, const HipLoopArithmetic& arithmetic,
                                                  const HipDenseSpecPlan& spec, bool tensor_pair) {
    auto out = setup.receipt(arithmetic.decode_kv.split ? "split" : "exact");
    if (setup.looped()) {
        if (tensor_pair && arithmetic.decode_kv.split)
            throw std::invalid_argument("looped TP requires exact attention and native BF16 KV");
        out.set("kv_precision", std::string(hip_profile::kvp::word(arithmetic.decode_kv.kv.precision)));
        out.set("arithmetic_base", arithmetic.prefill.contract().base_word());
        out.set("placement_requested", tensor_pair ? "tp-pair" : "single");
        out.set("state_slots", serve::Json(std::uint64_t{setup.decision.plan.state_slots()}));
        out.set("speculation", spec.speculation_off ? "off" : "mtp+context");
        out.set("drafter_source", spec.mtp_reason);
    }
    return out;
}

// TP splits the decode of one logical lane. A layer seam or packed slots
// would require a different state binding.
struct HipLoopServeAsk {
    bool layer_pair = false, tensor_pair = false;
    unsigned slots = 1U;
    bool packed_rows = false, group_rows = false, prefix_cache = false, sessions = false;
    std::optional<profile::Name> tier = {};
};
inline void admit_hip_loop_serve(const serve::LoopCliSetup& setup, const HipLoopServeAsk& ask) {
    if (!setup.looped()) {
        if (ask.tier == profile::Name::quality)
            throw std::invalid_argument("--profile quality requires --loop-spec MODEL.toml and a non-native --loop depth");
        if (ask.tier && *ask.tier != profile::Name::standard &&
            *ask.tier != profile::Name::fast && *ask.tier != profile::Name::turbo)
            throw std::invalid_argument("native HIP serving supports --profile exact, fast or turbo");
        return;
    }
    const char* refused = nullptr;
    if (ask.layer_pair) refused = "--pair-cut";
    else if (ask.slots != 1U) refused = "--slots other than 1";
    else if (ask.packed_rows) refused = "--packed-rows";
    else if (ask.group_rows) refused = "--group-rows";
    else if (ask.prefix_cache) refused = "--prefix-cache-mb";
    else if (ask.sessions) refused = "--sessions";
    if (refused) {
        const char* route = ask.tensor_pair ? "--loop --tp-pair" : "--loop";
        throw std::invalid_argument(std::string(route) + " serves one serial lane: it cannot honor " + refused);
    }
}

struct HipLoopLoad {
    std::string engine_line;  // the engine's own receipt of the loaded depth
    std::string adapter;      // the sidecar that was read
    double seconds = 0.0;
};

// Loads the adapter of a looped setup into the engine (before load_mtp / enable_tp on each rank). The engine's GDN
// kernels read value heads in tiled order (value head j -> key head j % key heads).
[[nodiscard]] inline HipLoopLoad load_hip_loop(HipEngine& engine, const serve::LoopCliSetup& setup,
                                              const serve::LoopCliArgs& args, const std::string& model) {
    if (!setup.looped()) throw std::logic_error("load_hip_loop: the native depth has no adapter");
    const auto& config = engine.config();
    const core::ValueHeadOrder order{config.gdn_key_heads, config.gdn_value_heads, config.gdn_key_dim,
                                     config.gdn_value_dim, true};
    HipLoopLoad out;
    out.adapter = !args.adapter.empty()
                      ? args.adapter
                      : (std::filesystem::path(model).parent_path() / setup.spec.adapter).string();
    setup.think.validate(config.vocab);
    const auto start = std::chrono::steady_clock::now();
    const auto pack = core::load_loop_adapter_pack(out.adapter, setup.decision.plan, setup.spec, config.hidden, order);
    out.engine_line = engine.load_loop_adapter(setup.decision.plan, pack, setup.think);
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return out;
}

}  // namespace strix::qwen35
