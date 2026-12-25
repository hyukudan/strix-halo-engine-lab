#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace strix::model_description {

// Dependency-free TOML subset: bare/dotted keys, tables, inline tables, arrays,
// single-line basic/literal strings, decimal int64/double and booleans. Unsupported
// syntax is an error. Schema, required fields and model semantics belong to adapters.
struct Value {
    using Array = std::vector<Value>;
    using Table = std::map<std::string, Value, std::less<>>;
    using Data = std::variant<std::int64_t, double, bool, std::string, Array, Table>;
    Data data;
    friend bool operator==(const Value&, const Value&) = default;
};

struct ModelDescription {
    Value::Table fields;
    // Bare-key dotted path; nullptr for an absent path or a non-table parent.
    [[nodiscard]] const Value* find(std::string_view path) const noexcept;
};

// Model launch metadata is consumed by the launcher (and [speculation] by the generated model data of the serving step
// rows). Family validators still validate every field of their compiled tensor and arithmetic contracts.
[[nodiscard]] constexpr bool is_launch_metadata(std::string_view root_key) noexcept {
    return root_key == "tierstream" || root_key == "presets" || root_key == "weights" || root_key == "drafter" || root_key == "speculation" ||
           root_key == "multi_device" || root_key == "catalogue" || root_key == "exec" || root_key == "sampling" ||
           root_key == "default_context";
}

// Optional serving default context length (root `default_context = <positive int>`).
// Returns std::nullopt when absent; throws std::invalid_argument on 0, negative, or non-integer values.
[[nodiscard]] std::optional<std::uint64_t> default_context(const ModelDescription& description);

// Throws std::invalid_argument (with line/column) for malformed, duplicate or
// unsupported input. load additionally throws std::runtime_error for I/O errors.
// Root array tables opt in to repeated [[name]] headers with fields relative to each row.
enum class TableSyntax { standard, root_array_tables };
[[nodiscard]] ModelDescription parse(std::string_view text, TableSyntax syntax = TableSyntax::standard);
[[nodiscard]] ModelDescription load(const std::string& path, TableSyntax syntax = TableSyntax::standard);

} // namespace strix::model_description
