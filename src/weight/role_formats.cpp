#include "strix/weight/levers.hpp"

#include "strix/model_description.hpp"

#include <algorithm>

namespace strix::weight {
namespace {

struct RoleKey {
    Role role;
    std::string_view key;
    std::string_view family{};
};

constexpr RoleKey kRoleKeys[]{
    {Role::embedding, "embedding"}, {Role::head, "head"},
    {Role::attention_q, "attention_q", "attention"}, {Role::attention_k, "attention_k", "attention"},
    {Role::attention_v, "attention_v", "attention"}, {Role::attention_o, "attention_o", "attention"},
    {Role::dense_gate, "dense_gate", "dense"}, {Role::dense_up, "dense_up", "dense"},
    {Role::dense_down, "dense_down", "dense"}, {Role::expert_gate, "expert_gate", "experts"},
    {Role::expert_up, "expert_up", "experts"}, {Role::expert_down, "expert_down", "experts"},
    {Role::router, "router"}, {Role::norm, "norm"}, {Role::bias, "bias"},
    {Role::lookup_row, "lookup_row"}, {Role::auxiliary, "auxiliary"},
};

bool valid_role_key(std::string_view key) {
    return key == "drafter" || std::ranges::any_of(kRoleKeys, [&](const RoleKey& entry) {
        return key == entry.key || (!entry.family.empty() && key == entry.family);
    });
}

}  // namespace

bool is_weight_format_name(std::string_view name) {
    if (name.empty()) return false;
    if (name == "fractional_q4") return true;
    for (const auto& format : builtin_registry().formats) {
        const auto id = format.id.name;
        if (name == id || name == format.wire_schema || id_has_key(format.id, name)) return true;
        for (const std::string_view prefix : {"plain.", "gguf.", "image.", "nvidia.", "strix."})
            if (id.starts_with(prefix) && name == id.substr(prefix.size())) return true;
        if (name == "mxfp8" && id == "block.mxfp8.e4m3-e8m0.g32") return true;
        // The family adapter determines the exact storage layout from the tensor.
        if ((name == "exl3" && id.starts_with("exl3.")) || (name == "iu4" && id.starts_with("gguf.iu4_"))) return true;
    }
    return false;
}

RoleFormats role_formats(const model_description::Value& value) {
    using model_description::Value;
    const auto* table = std::get_if<Value::Table>(&value.data);
    if (!table) throw std::invalid_argument("weights.role: expected a table");
    RoleFormats result;
    for (const auto& [key, field] : *table) {
        const auto path = "weights.role." + key;
        if (!valid_role_key(key)) throw std::invalid_argument(path + ": unknown role");
        auto& names = result.formats_[key];
        const auto append = [&](const Value& item) {
            const auto* name = std::get_if<std::string>(&item.data);
            if (!name) throw std::invalid_argument(path + ": expected a weight format name");
            if (!is_weight_format_name(*name)) throw std::invalid_argument(path + ": unknown weight format '" + *name + "'");
            if (std::ranges::find(names, *name) != names.end())
                throw std::invalid_argument(path + ": duplicate weight format '" + *name + "'");
            names.push_back(*name);
        };
        if (const auto* list = std::get_if<Value::Array>(&field.data)) {
            if (list->empty()) throw std::invalid_argument(path + ": empty format list");
            for (const auto& item : *list) append(item);
        } else {
            append(field);
        }
    }
    return result;
}

std::span<const std::string> RoleFormats::find(std::string_view key) const {
    const auto entry = formats_.find(key);
    return entry == formats_.end() ? std::span<const std::string>{} : std::span<const std::string>{entry->second};
}

std::span<const std::string> RoleFormats::for_role(Role role) const {
    const auto key = std::ranges::find(kRoleKeys, role, &RoleKey::role);
    if (key == std::end(kRoleKeys)) return {};
    auto exact = find(key->key);
    return exact.empty() ? find(key->family) : exact;
}

std::string RoleFormats::to_toml() const {
    std::string text = "[weights.role]\n";
    for (const auto& [key, formats] : formats_) {
        text += key + " = ";
        if (formats.size() > 1) text += '[';
        for (std::size_t i = 0; i < formats.size(); ++i) {
            if (i != 0) text += ", ";
            text += '"' + formats[i] + '"';
        }
        if (formats.size() > 1) text += ']';
        text += '\n';
    }
    return text;
}

}  // namespace strix::weight
