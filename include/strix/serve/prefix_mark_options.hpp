#pragma once

#include "strix/env_arms.hpp"
#include "strix/env_flags.hpp"

#include <charconv>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::serve {

inline constexpr std::string_view kPrefixIntermediateOption = "--prefix-cache-intermediate-limit";
inline constexpr char kPrefixIntermediateEnv[] = "STRIX_PREFIX_CACHE_INTERMEDIATE_LIMIT";

// Server-level scheduling hint. Only a positive intermediate budget can spend space on a replay mark.
// Read once for the renderer and capture owners, before doing any work for a bounded prompt.
[[nodiscard]] inline std::uint64_t prefix_replay_tail() {
    static const auto tokens = envcfg::number<std::uint64_t>("STRIX_PREFIX_CACHE_REPLAY_TAIL", 0U);
    return tokens;
}

[[nodiscard]] inline std::uint64_t parse_prefix_intermediate_limit(std::string_view value) {
    if (value.empty()) throw std::invalid_argument("--prefix-cache-intermediate-limit requires a non-negative integer");
    std::uint64_t n = 0;
    const auto* end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, n);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument("--prefix-cache-intermediate-limit requires a non-negative integer");
    return n;
}

[[nodiscard]] inline std::optional<std::uint64_t> prefix_intermediate_limit() {
    const auto* value = envcfg::lookup_unrecorded(kPrefixIntermediateEnv);
    if (!value || !*value) return {};
    return parse_prefix_intermediate_limit(value);
}

// Scope the explicit serve option around in-process construction or a native
// child launch. Both consume the same startup option regardless of family.
class PrefixIntermediateScope {
public:
    explicit PrefixIntermediateScope(std::optional<std::uint64_t> limit) : active_(limit.has_value()) {
        if (!active_) return;
        if (const auto* value = envcfg::lookup_unrecorded(kPrefixIntermediateEnv)) previous_ = value;
        env_arms::set_env(kPrefixIntermediateEnv, std::to_string(*limit));
    }
    PrefixIntermediateScope(const PrefixIntermediateScope&) = delete;
    PrefixIntermediateScope& operator=(const PrefixIntermediateScope&) = delete;
    ~PrefixIntermediateScope() {
        if (active_) env_arms::set_env(kPrefixIntermediateEnv, previous_);
    }
private:
    bool active_;
    std::optional<std::string> previous_;
};

} // namespace strix::serve
