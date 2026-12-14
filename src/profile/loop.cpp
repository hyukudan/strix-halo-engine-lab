#include "strix/profile/loop.hpp"
#include "strix/profile/model_preset.hpp"

#include <cstdlib>

#include <stdexcept>
#include <string>

namespace strix::profile::loop {

serve::Json Decision::json() const {
    serve::Json out = serve::Json::Object{{"value", value.word}, {"origin", lever::value_origin_name(value.origin)},
        {"passes", static_cast<std::uint64_t>(passes)}, {"native", static_cast<std::uint64_t>(native)},
        {"reason", reason}};
    if (plan.looped()) {
        out.set("order", plan.order());
        out.set("kv", core::loop_kv_name(plan.kv));
        out.set("gdn_state", core::loop_state_name(plan.state));
        out.set("exit_rule", core::loop_exit_name(plan.exit));
    }
    if (exit_value.origin != lever::ValueOrigin::builtin || plan.selective()) {
        out.set("exit", exit_value.word);
        if (plan.selective()) out.set("exit_threshold", plan.exit_threshold);
    }
    return out;
}

void Decision::report(serve::Json& config) const {
    if (!reported()) return;
    config.set("loop", json());
    if (changes_schedule() || plan.selective()) {
        const ProfileContract contract{Name::quality, Name::standard, ProfileContract::Depth::unbound};
        config.set("quality", serve::parse_json(contract.quality_json()));
    }
}

Decision resolve(const core::LoopSpec& spec, Name tier, const char* option, const char* env,
                 std::string_view profile_cell) {
    // The preset cell belongs to the quality profile only; another tier never reads it.
    Decision d;
    // Only a model with a loop can supply a default pass count. A width-only
    // quality request leaves the depth control at its builtin value.
    const std::string_view cell = tier != Name::quality ? std::string_view{} :
        profile_cell.empty() && spec.declared ? "auto" : profile_cell;
    d.value = lever::resolve_value(kLever, option, env, cell);
    d.native = spec.declared ? spec.passes_native : 1U;
    if (d.value.numeric) {
        if (!spec.declared && d.value.number != 1U)
            throw std::invalid_argument(std::string(kOption) + " " + d.value.word +
                                        ": the model declares no [loop] section (only off or 1)");
        d.passes = static_cast<unsigned>(d.value.number);
        d.reason = "explicit depth";
    } else if (d.value.word == "auto" && tier == Name::quality && spec.declared) {
        d.passes = spec.passes_default;
        d.reason = "quality profile: loop.passes_default";
    } else {
        d.passes = d.native;
        d.reason = d.value.word == "auto" ? (spec.declared ? "auto outside the quality profile: native depth"
                                                           : "auto: the model declares no [loop] section")
                                          : "off: native depth";
    }
    if (spec.declared && !spec.adapter.empty() && d.passes != d.native && d.passes > 1U) d.reason += " (loop adapter)";
    d.plan = spec.plan(d.passes);   // range and passes_max checks
    return d;
}

Decision resolve(const model_description::ModelDescription& description, Name tier, const char* option,
                 const char* env, std::string_view profile_cell) {
    return resolve(core::loop_spec(description), tier, option, env, profile_cell);
}

void resolve_exit(Decision& d, const core::LoopSpec& spec, const char* option, const char* env) {
    d.exit_value = lever::resolve_value(kExitLever, option, env);
    if (d.exit_value.word != "on") return;
    try {
        d.plan = spec.plan(d.passes, true);
    } catch (const std::invalid_argument& e) {
        throw std::invalid_argument(std::string(kExitOption) + " on: " + e.what());
    }
    d.reason += " + selective exit";
}
Decision from_environment(const core::LoopSpec& spec, Name tier, std::string_view profile_cell) {
    const char* raw = envcfg::lookup_unrecorded(kEnv);
    Decision d = resolve(spec, tier, nullptr, raw, profile_cell);
    envcfg::record(kEnv, raw != nullptr && *raw != '\0' ? raw : nullptr, std::to_string(d.passes));
    const char* exit_raw = envcfg::lookup_unrecorded(kExitEnv);
    resolve_exit(d, spec, nullptr, exit_raw);
    envcfg::record(kExitEnv, exit_raw != nullptr && *exit_raw != '\0' ? exit_raw : nullptr, d.exit_value.word.c_str());
    return d;
}

Decision launch(const model_description::ModelDescription* description, std::optional<Name> tier,
                std::string_view option, std::string_view exit_option) {
    const std::string text(option), exit_text(exit_option);
    const char* option_text = text.empty() ? nullptr : text.c_str();
    const char* exit_option_text = exit_text.empty() ? nullptr : exit_text.c_str();
    const char* env = envcfg::lookup_unrecorded(kEnv);
    const char* exit_env = envcfg::lookup_unrecorded(kExitEnv);
    const core::LoopSpec spec = description ? core::loop_spec(*description) : core::LoopSpec{};
    Decision d;
    if (!description) {
        d = resolve(spec, tier.value_or(Name::standard), option_text, env);
    } else {
        const Name resolved = tier ? *tier : model_default_tier(*description);
        std::string_view cell;
        if (const auto* value = description->find("presets.quality.loop"))
            if (const auto* word = std::get_if<std::string>(&value->data)) cell = *word;
        d = resolve(spec, resolved, option_text, env, cell);
    }
    resolve_exit(d, spec, exit_option_text, exit_env);
    return d;
}

void admit(const Decision& decision) {
    if (decision.plan.selective())
        throw std::invalid_argument(std::string(kExitOption) + " on: no engine executes selective exit in this build");
    if (!decision.changes_schedule()) return;
    // The refusal is the launcher's: it forwards no depth adapter. The Qwen 27B HIP engine executes a declared depth
    // from its native entry point (apps/hip_qwen35_decode_main.hip, strix/serve/loop_cli.hpp).
    throw std::invalid_argument(std::string(kOption) + " " + decision.value.word + " selects " +
                                std::to_string(decision.passes) + " passes (native " + std::to_string(decision.native) +
                                "): the common launchers (strix run, strix serve, strix-serve) have no run-time loop "
                                "depth binding in this build; the native entry point that executes it is "
                                "strix-hip-qwen35-decode --loop N --loop-spec MODEL.toml --loop-adapter FILE");
}

}  // namespace strix::profile::loop
