#pragma once

#include "strix/core/parse_number.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::cli {

// Cursor adapters for the argv and preset-expanded forms. Reading an option
// value advances the caller's index exactly once, including for an empty word.
enum class MissingValue { needs, missing };

[[noreturn]] inline void missing_value(std::string_view flag, MissingValue mode) {
    if (mode == MissingValue::needs) throw std::invalid_argument(std::string(flag) + " needs a value");
    throw std::invalid_argument("missing value for " + std::string(flag));
}

inline auto value_after(std::span<const std::string> args, std::size_t& i, MissingValue mode = MissingValue::needs) {
    return [args, &i, mode, flag = std::string_view(args[i])]() -> const std::string& {
        if (i + 1U >= args.size()) missing_value(flag, mode);
        return args[++i];
    };
}

// A caller passing the value to a string-only converter can request ownership.
template<class Value = std::string_view>
inline auto value_after(int argc, char** argv, int& i, MissingValue mode = MissingValue::needs) {
    return [argc, argv, &i, mode, flag = std::string_view(argv[i])]() -> Value {
        if (i + 1 >= argc) missing_value(flag, mode);
        return argv[++i];
    };
}

template<class T>
[[nodiscard]] T option_number(std::string_view flag, std::string_view text) {
    const auto n = core::parse_number<T>(text);
    if (!n) throw std::invalid_argument("invalid " + std::string(flag));
    return *n;
}

template<class T = std::uint32_t>
[[nodiscard]] T positive_option(std::string_view flag, std::string_view text, T maximum = std::numeric_limits<T>::max()) {
    const auto n = option_number<T>(flag, text);
    if (n <= 0 || n > maximum) throw std::invalid_argument("invalid " + std::string(flag));
    return n;
}

[[nodiscard]] inline bool on_off(std::string_view flag, std::string_view value) {
    if (value == "on") return true;
    if (value == "off") return false;
    throw std::invalid_argument(std::string(flag) + " needs on or off");
}

} // namespace strix::cli
