#pragma once

// Looped depth on a command line (--loop, strix/profile/loop.hpp): one option reader, tier reader, resolver, receipt
// and thinking-row account for every entry point of an engine that executes a depth through the shared depth adapter
// (strix/core/loop_adapter.hpp), so its decode command line and its server run the same schedule, adapter and
// extrapolation rows from the same flags and environment. Engine-neutral: a family adds only its adapter load and
// the admission of its own routes (for example strix/qwen35/hip_loop_cli.hpp).
//
//   --loop off|N|auto          depth (env STRIX_LOOP), over the [loop] section of --loop-spec MODEL.toml
//   --loop-spec MODEL.toml     the model specification that declares the loop range and its adapter
//   --loop-adapter FILE        adapter sidecar (default: the [loop.adapter] file beside the model)
//   --loop-think OPEN,CLOSE    token ids of the thinking block: the extrapolation (omega) runs on its rows.
//                              Unset: the ids of <think> and </think> in the model's vocabulary when the adapter
//                              extrapolates; `off`: no thinking rows (no extrapolation).
#include "strix/core/loop_adapter.hpp"
#include "strix/core/loop_spec.hpp"
#include "strix/engine_profile.hpp"
#include "strix/env_flags.hpp"
#include "strix/model_description.hpp"
#include "strix/profile/loop.hpp"
#include "strix/serve/json.hpp"

#include <charconv>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <variant>

namespace strix::serve {

struct LoopCliArgs {
    std::string loop, spec, adapter, think;

    template <class Next>
    bool read(std::string_view flag, Next&& next) {
        if (flag == "--loop") {
            loop = std::string(next());
            (void)profile::loop::parse_value_text(loop);
        } else if (flag == "--loop-spec") {
            spec = std::string(next());
            if (spec.empty()) throw std::invalid_argument("--loop-spec requires a file");
        } else if (flag == "--loop-adapter") {
            adapter = std::string(next());
            if (adapter.empty()) throw std::invalid_argument("--loop-adapter requires a file");
        } else if (flag == "--loop-think") {
            think = std::string(next());
            if (think.empty()) throw std::invalid_argument("--loop-think requires OPEN,CLOSE or off");
        } else {
            return false;
        }
        return true;
    }
    [[nodiscard]] bool any() const noexcept { return !loop.empty() || !spec.empty() || !adapter.empty() || !think.empty(); }
};

// The id of the vocabulary token with exactly this text; UINT32_MAX when absent or when no vocabulary can be read
// (an inspection without a model). Asked only when the thinking ids must be found.
using LoopTokenLookup = std::function<std::uint32_t(std::string_view)>;

struct LoopCliSetup {
    std::optional<model_description::ModelDescription> description;
    core::LoopSpec spec;
    profile::loop::Decision decision;
    core::ThinkingRows think;
    // How the thinking ids were decided: "option" (--loop-think OPEN,CLOSE), "vocabulary" (<think> / </think> of
    // the model), "off" (--loop-think off), "absent" (the vocabulary has no such markers), "unused" (no extrapolation).
    std::string think_source = "unused";
    double omega = 0.0;  // the adapter's extrapolation weight at this depth (0: none)

    [[nodiscard]] bool looped() const { return decision.changes_schedule(); }
    [[nodiscard]] bool reported() const { return description.has_value() || decision.reported(); }
    [[nodiscard]] bool extrapolates() const { return omega != 0.0 && think.enabled(); }

    [[nodiscard]] Json receipt(std::string_view decode_walk) const {
        auto out = decision.json();
        out.set("decode_walk", Json(std::string(decode_walk)));
        out.set("omega", omega);
        out.set("think_open", think.enabled() ? Json(std::uint64_t{think.open}) : Json(nullptr));
        out.set("think_close", think.enabled() ? Json(std::uint64_t{think.close}) : Json(nullptr));
        out.set("think_source", Json(think_source));
        out.set("extrapolation_active", extrapolates());
        if (looped()) out.set("speculation", "off: depth adapter");
        return out;
    }

    // One line when the adapter extrapolates at this depth but no thinking rows are bound; empty otherwise.
    [[nodiscard]] std::string startup_warning() const {
        if (omega == 0.0 || think.enabled()) return {};
        char text[224];
        std::snprintf(text, sizeof text,
                      "loop: warning: extrapolation omega %.3g is inactive: no thinking rows (%s); "
                      "pass --loop-think OPEN,CLOSE",
                      omega, think_source == "off" ? "--loop-think off"
                                                   : "the vocabulary has no <think> / </think> tokens");
        return text;
    }

    // The thinking rows of one finished request (core::account_thinking_rows). `prompt`: the prompt rows the engine
    // ran (a request cancelled inside its prompt passes the executed prefix, not the whole prompt).
    [[nodiscard]] core::ThinkingRowAccount account(std::span<const std::uint32_t> prompt,
                                                   std::span<const std::uint32_t> generated) const {
        return core::account_thinking_rows(think, prompt, generated);
    }
    [[nodiscard]] Json account_json(const core::ThinkingRowAccount& account) const {
        Json out = Json::object();
        out.set("omega", omega);
        out.set("prompt_rows", Json(account.prompt));
        out.set("generated_rows", Json(account.generated));
        out.set("fed_rows", Json(account.fed));
        out.set("emitted_tokens", Json(account.emitted));
        out.set("inside_after_prompt", account.inside_after_prompt);
        return out;
    }
    // One line when the extrapolation was bound and ran on no generated row; empty otherwise.
    [[nodiscard]] std::string account_warning(const core::ThinkingRowAccount& account) const {
        if (!extrapolates() || account.generated != 0U) return {};
        char text[352];
        if (account.fed == 0U) {
            // No generated id was fed back: no decode row ran, so nothing is known about how the reply treats its
            // thinking block. A request without any token (cancelled or failed before its first selection) is not
            // a reply that ended at its first token.
            std::snprintf(text, sizeof text,
                          "loop: warning: extrapolation omega %.3g ran on 0 generated rows: no generated token was fed "
                          "back (%s; thinking block %s after the prompt)",
                          omega,
                          account.emitted == 0U ? "the request produced no token" : "the reply ended at its first token",
                          account.inside_after_prompt ? "open" : "closed");
            return text;
        }
        std::snprintf(text, sizeof text,
                      "loop: warning: extrapolation omega %.3g ran on 0 generated rows: %s. Leave the thinking block "
                      "open at the end of the prompt (token %u without token %u) for it to run during decode",
                      omega,
                      account.inside_after_prompt ? "the reply closed the thinking block with its first token"
                      : account.prompt != 0U      ? "the prompt closed its thinking block before decode"
                                                  : "no thinking block was open during decode",
                      think.open, think.close);
        return text;
    }
};

// The tier of a run for every entry point: --profile when given, else STRIX_PROFILE, else unset (the model's default
// tier). One reader, so a decode command line and a server resolve the same depth and the same arithmetic base from
// the same flags and environment. Throws std::invalid_argument on an unknown STRIX_PROFILE word.
[[nodiscard]] inline std::optional<profile::Name> loop_cli_tier(std::optional<profile::Name> option) {
    if (option) return option;
    if (const char* tier = envcfg::text("STRIX_PROFILE"); tier && *tier) return profile::parse(tier);
    return std::nullopt;
}

// Resolves the depth (one resolver with the launchers), the requirements of the shared depth adapter and the
// thinking ids. `option_tier`: the run's --profile (unset: STRIX_PROFILE, then the model's default; loop_cli_tier).
// Throws std::invalid_argument on a refused setting.
[[nodiscard]] inline LoopCliSetup resolve_loop_cli(const LoopCliArgs& args, std::optional<profile::Name> option_tier,
                                                  const LoopTokenLookup& lookup) {
    LoopCliSetup out;
    const auto tier = loop_cli_tier(option_tier);
    if (!args.spec.empty()) {
        out.description = model_description::load(args.spec);
        out.spec = core::loop_spec(*out.description);
    }
    try {
        out.decision = profile::loop::launch(out.description ? &*out.description : nullptr, tier, args.loop);
    } catch (const std::invalid_argument& error) {
        if (out.description) throw;
        throw std::invalid_argument(std::string(error.what()) + " (use --loop-spec MODEL.toml for loop settings)");
    }
    if (!out.description && out.decision.value.word == "auto" &&
        out.decision.value.origin != lever::ValueOrigin::profile)
        throw std::invalid_argument("--loop auto needs --loop-spec MODEL.toml");
    if (out.decision.plan.selective()) throw std::invalid_argument("--loop: the depth adapter requires fixed exit");
    if (!out.looped()) {
        if (!args.adapter.empty() || !args.think.empty())
            throw std::invalid_argument("--loop-adapter and --loop-think require --loop-spec and a non-native loop depth");
        return out;
    }
    const auto& plan = out.decision.plan;
    if (out.spec.adapter.empty()) throw std::invalid_argument("--loop: the [loop] section declares no adapter");
    if (!plan.looped() || plan.first == 0U || plan.kv != core::LoopKv::per_pass ||
        plan.state != core::LoopState::per_pass || plan.exit != core::LoopExit::fixed)
        throw std::invalid_argument("--loop: the depth adapter requires a range after layer 0, per-pass KV/state and fixed exit");
    out.omega = out.decision.passes >= out.spec.adapter_omega_min_passes ? out.spec.adapter_omega : 0.0;

    std::uint32_t vocab = 0x7FFFFFFFU;
    if (const auto* entry = out.description->find("dims.vocab")) {
        if (const auto* size = std::get_if<std::int64_t>(&entry->data); size && *size > 0 && *size <= 0x7FFFFFFF)
            vocab = static_cast<std::uint32_t>(*size);
    }
    if (args.think == "off") {
        out.think_source = "off";
    } else if (!args.think.empty()) {
        const auto id = [](std::string_view text, std::uint32_t& value) {
            const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
            return !text.empty() && parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size();
        };
        const std::string_view text = args.think;
        const auto comma = text.find(',');
        if (comma == std::string_view::npos || !id(text.substr(0, comma), out.think.open) ||
            !id(text.substr(comma + 1U), out.think.close))
            throw std::invalid_argument("--loop-think OPEN,CLOSE (two token ids) or off");
        // 4294967295 is the unbound sentinel of ThinkingRows, never a token id: explicit ids must bind the rows
        // (two sentinels would pass validate() as "disabled" and be reported as an option that set nothing).
        if (!out.think.enabled())
            throw std::invalid_argument("--loop-think OPEN,CLOSE requires two token ids of the vocabulary "
                                        "(4294967295 is not a token id; use off for no thinking rows)");
        out.think.validate(vocab);
        out.think_source = "option";
    } else if (out.omega != 0.0) {
        // Not given: the model's own thinking markers, so the extrapolation the adapter was trained with is bound.
        if (lookup) out.think = core::thinking_rows_from_vocabulary(lookup, vocab);
        out.think_source = out.think.enabled() ? "vocabulary" : "absent";
    }
    return out;
}

// The route resolver handles master opt-outs before asking for a sidecar. An explicit
// path is checked even during inspection. Auto never falls back to the embedded drafter.
struct LoopDrafter {
    std::string path, reason;
};
template <class Exists>
[[nodiscard]] LoopDrafter resolve_loop_drafter(const LoopCliSetup& setup, const std::string& model,
                                               std::string_view mtp, Exists&& exists) {
    if (!setup.looped()) throw std::logic_error("loop drafter requested for a native schedule");
    if (mtp == "off" || mtp == "none") return {{}, "off"};
    const auto passes = setup.decision.passes;
    if (!mtp.empty() && mtp != "auto") {
        setup.spec.require_drafter(passes, std::filesystem::path(mtp).filename().string());
        return {std::string(mtp), "loop-file"};
    }
    if (setup.spec.drafter.empty() || !setup.spec.drafter_covers(passes)) return {{}, "loop-depth-uncovered"};
    const auto file = std::filesystem::path(model).parent_path() / setup.spec.drafter;
    if (model.empty() || !exists(file)) return {{}, "loop-sidecar-absent"};
    return {file.string(), "loop-sidecar"};
}

// A looped depth runs target-only: the drafter is calibrated per depth, so no draft asset is bound. `mtp` is the
// --mtp word as read: "auto" (or empty), "off" and "none" are what the depth runs; an asset path is refused by name on every
// entry point, never accepted and dropped. Throws std::invalid_argument.
[[nodiscard]] constexpr bool loop_cli_drafter_word(std::string_view mtp) noexcept {
    return mtp.empty() || mtp == "auto" || mtp == "off" || mtp == "none";
}
inline void require_loop_cli_no_drafter(const LoopCliSetup& setup, std::string_view mtp) {
    if (setup.looped() && !loop_cli_drafter_word(mtp))
        throw std::invalid_argument("--loop runs without drafts: it cannot honor --mtp FILE (the drafter is calibrated "
                                    "per depth; use --mtp off or omit it)");
}

}  // namespace strix::serve
