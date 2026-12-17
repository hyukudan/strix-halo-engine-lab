#pragma once
#include "strix/core/profile_name.hpp"
#include "strix/env_flags.hpp"
#include <algorithm>
#include <optional>
#include <string_view>

namespace strix::serve {
inline bool thinking_guard_enabled(profile::Name tier, const char* baseline) noexcept {
    return (tier == profile::Name::fast || tier == profile::Name::turbo) &&
           (!baseline || !*baseline || *baseline == '0');
}

struct ThinkGuardPolicy {
    bool span_dry = false;
    bool answer_tail = false;
    bool paragraph_loop = false;
};

inline ThinkGuardPolicy thinking_guard_policy() {
    static const bool v3 = envcfg::flag("STRIX_THINK_LOOP_GUARD_V3", false, EnvFlagMatch::exact);
    return {v3, v3, v3};
}

struct ReasoningEffort { std::string_view word; unsigned level; };
inline constexpr ReasoningEffort reasoning_efforts[] = {
    {"none", 0}, {"minimal", 25}, {"low", 50}, {"medium", 62},
    {"high", 75}, {"xhigh", 75}, {"max", 100}
};

inline std::optional<unsigned> effort_level(std::string_view value) noexcept {
    for (const auto& item : reasoning_efforts)
        if (item.word == value) return item.level;
    if (value.empty() || value.size() > 3) return {};
    unsigned level = 0;
    for (char c : value) {
        if (c < '0' || c > '9') return {};
        level = level * 10 + static_cast<unsigned>(c - '0');
    }
    if (!level || level > 100) return {};
    return level;
}

inline unsigned effort_budget(unsigned limit, unsigned effort, unsigned requested = 0) noexcept {
    if (!effort) return 0;
    const auto reserve = std::min(limit / 2, std::clamp(limit / 4, 256U, 2048U));
    const auto nominal = effort <= 30 ? 1536U : effort <= 55 ? 3072U : effort <= 80 ? 8192U : 24576U;
    return std::min(requested ? requested : nominal, limit - reserve);
}
} // namespace strix::serve
