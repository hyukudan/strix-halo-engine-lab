#pragma once

#include <charconv>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <system_error>

namespace strix::core {

// Parse at the destination width. No whitespace, trailing junk, or narrowing
// of oversized unsigned operands. Callers retain their own range diagnostics.
template<class T>
[[nodiscard]] std::optional<T> parse_number(std::string_view text) {
    if (text.empty()) return std::nullopt;
    T value{};
    const auto* end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end) return std::nullopt;
    return value;
}

[[nodiscard]] inline std::uint32_t parse_u32(std::string_view text) {
    const auto n = parse_number<std::uint32_t>(text);
    if (!n) throw std::invalid_argument("expected an unsigned 32-bit decimal integer");
    return *n;
}

} // namespace strix::core
