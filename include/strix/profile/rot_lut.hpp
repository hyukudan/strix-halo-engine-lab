#pragma once

#include "strix/levers.hpp"
#include "strix/profile/model_preset.hpp"
#include "strix/weight/hybrid_rot_lut_overlay.hpp"
#include "strix/weight/rot_lut_family.hpp"
#include "strix/weight/rot_lut_binding.hpp"

namespace strix::profile::rot_lut {

inline bool option(std::string_view arg) {
    return arg == "--rot-lut" || arg == "--rot-lut-pack" ||
           arg.starts_with("--rot-lut=") || arg.starts_with("--rot-lut-pack=");
}

template<class Next>
void take(std::string& request, std::string_view arg, Next next) {
    if (!request.empty()) throw std::invalid_argument("duplicate --rot-lut / --rot-lut-pack");
    const auto eq = arg.find('=');
    request = eq == arg.npos ? next() : std::string(arg.substr(eq + 1));
    if (request.empty() || request.starts_with("--"))
        throw std::invalid_argument("--rot-lut requires auto|off|PATH");
}

// Keep the engine's existing startup readers and restore the caller's environment on return.
class Scope {
    struct Saved { const char* key; std::optional<std::string> value; };
    std::vector<Saved> saved_;

    void put(const char* key, const std::string& value) {
        const auto* previous = levers::raw(key);
        if (!previous && value.empty()) return;
        saved_.push_back({key, previous ? std::optional<std::string>(previous) : std::nullopt});
        if (!levers::export_environment(key, value.c_str()))
            throw std::runtime_error(std::string("cannot set ") + key);
    }

public:
    Scope() = default;
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() {
        for (auto it = saved_.rbegin(); it != saved_.rend(); ++it) {
#ifndef _WIN32
            if (!it->value) { (void)::unsetenv(it->key); continue; }
#endif
            (void)levers::export_environment(it->key, it->value ? it->value->c_str() : "");
        }
    }

    void apply(std::string pack, std::string_view family, const std::string& asset,
               std::optional<Name> tier, const model_description::ModelDescription* description,
               const std::vector<std::string>& args, std::ostream& log) {
        if (pack.empty()) return;
        if (std::ranges::any_of(args, option)) throw std::invalid_argument("duplicate --rot-lut / --rot-lut-pack");
        namespace hybrid = weight::hybrid_rot_lut;
        namespace regular = weight::rot_lut::family;
        const bool overlay = family == "deepseek41" || family == "glm5" || family == "minimax";
        // Manifest and hybrid loaders take concrete paths. Family loaders own their own discovery.
        if (pack == "auto" && (overlay || family == "qwen" || family == "qwen35")) {
            if (!tier && description && description->find("presets")) tier = model_default_tier(*description);
            const auto found = regular::discover_sibling_pack(asset, tier.value_or(Name::fast), log, {}, family);
            pack = found.found() ? found.pack : "off";
            if (overlay && found.found() && found.checkpoint && !levers::raw(hybrid::kCheckpointEnv))
                put(hybrid::kCheckpointEnv, weight::rot_lut::hex(*found.checkpoint));
        }
        const bool off = regular::pack_switch_off(pack);
        put(regular::kPackEnv, overlay ? "" : off ? "off" : pack);
        put(hybrid::kPackEnv, overlay && !off ? pack : "");
        if (!overlay || off) {
            for (auto key : {hybrid::kCheckpointEnv, hybrid::kPackIdEnv, hybrid::kRolesEnv,
                             hybrid::kWideEnv, hybrid::kExactOptInEnv, hybrid::kRoutedEnv})
                put(key, "");
        }
        if (off && family == "qwen") {
            put("STRIX_ROT_LUT_SOURCE", "");
            put("STRIX_ROT_LUT_PREFILL", "");
        }
    }
};

} // namespace strix::profile::rot_lut
