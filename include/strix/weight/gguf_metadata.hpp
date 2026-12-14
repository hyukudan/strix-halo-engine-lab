#pragma once

#include "strix/gguf_reader.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace strix::weight {

// Check the stored width before narrowing. A signed scalar, including a
// positive one, is not an unsigned field. Families admitting either type
// keep their signed branch separate.
[[nodiscard]] inline std::optional<std::uint32_t> gguf_u32(const gguf::MetadataEntry* field,
        std::uint32_t minimum = 0, std::uint32_t maximum = UINT32_MAX) noexcept {
    if (!field || !field->unsigned_value) return std::nullopt;
    const auto value = *field->unsigned_value;
    if (value < minimum || value > maximum) return std::nullopt;
    return static_cast<std::uint32_t>(value);
}

// View of a parsed header. No coercion from strings, booleans or arrays.
// The caller owns the header and decides which fields are mandatory.
struct GgufMetadata {
    const gguf::FileInfo& file;

    [[nodiscard]] std::optional<std::string_view> text(const std::string& key) const {
        const auto* field = file.find_metadata(key);
        if (!field || !field->string_value) return std::nullopt;
        return *field->string_value;
    }
    [[nodiscard]] bool architecture_is(std::string_view expected) const {
        return text("general.architecture") == expected;
    }
    [[nodiscard]] std::optional<std::uint64_t> unsigned_value(const std::string& key) const {
        const auto* field = file.find_metadata(key);
        return field ? field->unsigned_value : std::nullopt;
    }
    [[nodiscard]] std::optional<double> real(const std::string& key) const {
        const auto* field = file.find_metadata(key);
        return field ? field->floating_value : std::nullopt;
    }
};

// For fields explicitly admitting both signednesses and floats.
[[nodiscard]] inline std::optional<double> gguf_number(const gguf::MetadataEntry* field) noexcept {
    if (!field) return std::nullopt;
    if (field->unsigned_value) return static_cast<double>(*field->unsigned_value);
    if (field->signed_value) return static_cast<double>(*field->signed_value);
    return field->floating_value;
}

} // namespace strix::weight
