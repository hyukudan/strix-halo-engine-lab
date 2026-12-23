#pragma once
// Host-only JSON adapter over strix::serve::parse_json_unique, shared with metadata-only probes.
#include "strix/serve/json.hpp"
#include <cstddef>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>
namespace strix::glm::engine::detail {
struct Json;
using JsonObj = std::map<std::string, Json>;
using JsonArr = std::vector<Json>;
struct Json {
    std::variant<std::nullptr_t, double, std::string, JsonArr, JsonObj> v;
    const JsonObj& obj() const { return std::get<JsonObj>(v); }
    const JsonArr& arr() const { return std::get<JsonArr>(v); }
    const std::string& str() const { return std::get<std::string>(v); }
    double num() const { return std::get<double>(v); }
};

inline Json from_serve_json(const serve::Json& src) {
    switch (src.kind()) {
    case serve::Json::Kind::null: return {nullptr};
    case serve::Json::Kind::boolean: return {src.as_bool() ? 1.0 : 0.0};
    case serve::Json::Kind::number: return {src.as_double()};
    case serve::Json::Kind::string: return {src.as_string()};
    case serve::Json::Kind::array: {
        JsonArr out;
        out.reserve(src.as_array().size());
        for (const auto& item : src.as_array()) out.push_back(from_serve_json(item));
        return {std::move(out)};
    }
    case serve::Json::Kind::object: {
        JsonObj out;
        for (const auto& [key, value] : src.as_object()) out.emplace(key, from_serve_json(value));
        return {std::move(out)};
    }
    }
    throw std::runtime_error("json: unknown kind");
}

inline Json parse_json(const char* begin, const char* end) {
    if (end < begin || (begin != end && (!begin || !end))) throw std::runtime_error("json: range");
    const std::string_view text = begin == end ? std::string_view{} : std::string_view(begin, static_cast<std::size_t>(end - begin));
    return from_serve_json(serve::parse_json_unique(text));
}
}  // namespace strix::glm::engine::detail
