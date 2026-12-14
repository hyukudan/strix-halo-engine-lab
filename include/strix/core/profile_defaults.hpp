#pragma once

#include "strix/env_flags.hpp"

#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace strix::profile {

using Lookup = std::function<const char*(const char*)>;
inline const char* environment(const Lookup& env, std::string_view key) {
    const std::string k(key);
    if (env) return env(k.c_str());
    return envcfg::lookup_unrecorded(k.c_str());
}

// Shared defaults row; adapters retain application-specific admission and exports.
enum class DefaultEvidence { unspecified, incumbent, policy, pending };
struct DefaultItem {
    const char* name;
    const char* env;
    const char* on;
    const char* off;
    const char* receipt;
    bool app_sets = true;
    bool in_baseline = true;
    DefaultEvidence evidence = DefaultEvidence::unspecified;
};
enum class DefaultSource { on, baseline, env, cli };
struct DefaultValue {
    std::string value;
    DefaultSource source = DefaultSource::on;
};
inline DefaultValue resolve_default(const DefaultItem& row, bool baseline, const Lookup& env,
                                    std::optional<std::string_view> cli = std::nullopt) {
    if (cli) return {std::string(*cli), DefaultSource::cli};
    if (const char* value = environment(env, row.env))
        return {value, DefaultSource::env};
    if (baseline && row.in_baseline) return {row.off, DefaultSource::baseline};
    return {row.on, DefaultSource::on};
}
template <class Visit>
void for_each_default(std::span<const DefaultItem> rows, bool baseline, const Lookup& env, Visit&& visit) {
    for (const auto& row : rows) visit(row, resolve_default(row, baseline, env));
}

}  // namespace strix::profile
