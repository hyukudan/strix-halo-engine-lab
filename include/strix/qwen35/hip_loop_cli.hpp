#pragma once

// Looped depth of the Qwen dense HIP engine: the family adapter over the shared loop command line
// (strix/serve/loop_cli.hpp: options, tier reader, depth resolver, receipt, thinking-row account). Only what this
// engine owns lives here, for both of its entry points (strix-hip-qwen35-decode and strix-hip-qwen35-serve):
//   - resolve_hip_loop_arithmetic: the one resolver of the tier, the prompt windows and the decode KV / walk a run
//     executes, so both entry points admit and refuse the same arithmetic before an engine is built;
//   - admit_hip_loop_serve: the server routes a looped depth cannot serve;
//   - load_hip_loop: the adapter load into HipEngine.
#include "strix/core/loop_adapter_file.hpp"
#include "strix/profiles/qwen_dense_hip.hpp"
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

// The one arithmetic resolver of both entry points, called before the engine is built. `inputs.profile` is the tier
// serve::loop_cli_tier read (--profile, else STRIX_PROFILE; unset: the EXACT default of this engine); `prefill` and
// `kv` are the entry point's own flags (the server has none: defaults).
//
// Native depth: the incumbent resolution, unchanged (resolve_prefill, then resolve_decode_kv on its base tier).
// Looped depth: the depth adapter runs on the EXACT arithmetic of this engine, on the command line and on the server
// alike, and a setting that would change it is refused by name, never accepted and dropped:
//   - a tier whose arithmetic base is not EXACT (fast, turbo), whether spelled --profile or STRIX_PROFILE;
//   - a bit-changing prompt window (--wide N or a tier window cell) and the A4W4 layer set;
//   - split attention, a shadow KV precision, a BF16 tail and STRIX_QWEN35_DECODE_ATTN_CORE=1 (resolve_decode_kv).
// Throws std::invalid_argument (kv_precision::RequestError for the KV refusals).
[[nodiscard]] inline HipLoopArithmetic resolve_hip_loop_arithmetic(bool looped, const profile::Inputs& inputs,
                                                                   const PrefillFlags& prefill,
                                                                   const hip_profile::KvFlags& kv,
                                                                   const hip_profile::Scope& scope = {}) {
    HipLoopArithmetic out{hip_profile::resolve_prefill(hip_profile::App::decode, inputs, prefill, HipEngine::max_rows(), scope),
                          {}};
    if (looped) {
        const auto requested = inputs.profile.value_or(profile::Name::standard);
        if (out.prefill.base_profile() != profile::Name::standard)
            throw std::invalid_argument(std::string("qwen35-hip: --loop requires the exact arithmetic base, incompatible "
                                                    "with profile ") + profile::name(requested) +
                                        " (--profile or STRIX_PROFILE; use exact or quality)");
        const auto width = hip_profile::resolved_width(hip_profile::App::decode, out.prefill, prefill);
        if (!prefill.row_path() && !prefill.exact && width > HipEngine::max_rows())
            throw std::invalid_argument("qwen35-hip: --loop requires the exact prompt windows, incompatible with the " +
                                        std::to_string(width) + "-row window (use --wide-exact N)");
        for (const auto& entry : out.prefill.entries)
            if (entry.lever->env == hip_profile::kLayersEnv && entry.status != profile::Status::off &&
                entry.value != entry.lever->builtin)
                throw std::invalid_argument(std::string("qwen35-hip: --loop requires the exact prompt windows, incompatible "
                                                        "with ") + std::string(hip_profile::kLayersEnv));
    }
    out.decode_kv = hip_profile::resolve_decode_kv(out.prefill.base_profile(), kv, looped, inputs.env);
    return out;
}

// What a server was asked for besides the depth. A looped depth serves one serial lane on the engine's EXACT
// arithmetic with drafts off, so a setting that route cannot honor is refused by name before the model loads: it is
// never accepted and dropped. `mtp` is the --mtp word as read ("auto", "off", "none" or an asset path).
struct HipLoopServeAsk {
    bool pair = false, slots = false, packed_rows = false, group_rows = false, prefix_cache = false, sessions = false;
    std::string_view mtp = "auto";
};
inline void admit_hip_loop_serve(const serve::LoopCliSetup& setup, const HipLoopServeAsk& ask) {
    if (!setup.looped()) return;
    const char* refused = nullptr;
    if (ask.pair) refused = "a pair route (--pair-cut, --tp-pair)";
    else if (ask.slots) refused = "--slots";
    else if (ask.packed_rows) refused = "--packed-rows";
    else if (ask.group_rows) refused = "--group-rows";
    else if (ask.prefix_cache) refused = "--prefix-cache-mb";
    else if (ask.sessions) refused = "--sessions";
    if (refused)
        throw std::invalid_argument(std::string("--loop serves one serial lane without drafts: it cannot honor ") + refused);
    serve::require_loop_cli_no_drafter(setup, ask.mtp);  // the rule of the decode command line
}

struct HipLoopLoad {
    std::string engine_line;  // the engine's own receipt of the loaded depth
    std::string adapter;      // the sidecar that was read
    double seconds = 0.0;
};

// Loads the adapter of a looped setup into the engine (before load_mtp / enable_tp; one rank). The engine's GDN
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
