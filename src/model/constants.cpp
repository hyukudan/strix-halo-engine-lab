#include "constants_profiles.hpp"

#include "strix/core/loop_spec.hpp"
#include "strix/engine_profile.hpp"
#include "strix/pair/partition_spec.hpp"
#include "strix/lowprec/a4_policy.hpp"
#include "strix/profile/moe_prefill.hpp"
#include "strix/session/ring_plan.hpp"
#include "strix/weight/levers.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

namespace strix::model {
namespace {

using model_description::Value;

[[noreturn]] void bad_field(std::string_view field, std::string_view reason) {
    throw std::invalid_argument(std::string(field) + ": " + std::string(reason));
}

template<class T>
const T& expect(const Value& value, std::string_view field, std::string_view type) {
    if (const auto* item = std::get_if<T>(&value.data)) return *item;
    bad_field(field, "expected " + std::string(type));
}

bool one_of(std::string_view name, std::initializer_list<std::string_view> names) {
    return std::ranges::find(names, name) != names.end();
}

void known_fields(const Value::Table& table, const std::string& path,
                  std::initializer_list<std::string_view> keys) {
    for (const auto& [key, value] : table) {
        if (!one_of(key, keys)) bad_field(path + "." + key, "unknown field");
    }
}

std::int64_t count(const Value& value, const std::string& field, std::int64_t minimum = 1) {
    const auto number = expect<std::int64_t>(value, field, "an integer");
    if (number < minimum || number > std::numeric_limits<std::uint32_t>::max())
        bad_field(field, "integer out of range");
    return number;
}

const Value& required(const Value::Table& table, std::string_view key, const std::string& path) {
    const auto item = table.find(key);
    if (item == table.end()) bad_field(path + "." + std::string(key), "missing field");
    return item->second;
}

void validate_format(const Value& value, const std::string& field) {
    const auto& name = expect<std::string>(value, field, "a weight format name");
    if (!weight::is_weight_format_name(name)) bad_field(field, "unknown weight format '" + name + "'");
}

void validate_drafter(const Value::Table& table) {
    const std::string path = "drafter";
    known_fields(table, path, {"kind", "block", "taps", "layers", "windows", "rank", "head_screen", "weights",
                               "max_window", "rollback", "arms", "asset_dir", "inflight", "lookup", "lookup_tokens",
                               "file_suffix", "policy", "decode", "target_layer_ids", "mask_token_id"});
    const auto& kind = expect<std::string>(required(table, "kind", path), "drafter.kind", "a drafter kind");
    if (!one_of(kind, {"chain", "block", "lookup", "table", "model"}))
        bad_field("drafter.kind", "unknown drafter kind '" + kind + "'");
    if (kind == "block") (void)required(table, "block", path);
    for (const auto& [key, value] : table) {
        const auto field = path + "." + key;
        if (one_of(key, {"block", "layers", "rank", "max_window"})) {
            (void)count(value, field);
        } else if (key == "mask_token_id") {
            (void)count(value, field, 0);
        } else if (key == "policy" || key == "decode") {
            // decode: per-regime greedy decode candidates (solo, shared), read by the MTP decode policy.
            (void)expect<Value::Table>(value, field, key == "policy" ? "a policy table" : "a decode regime table");
        } else if (key == "asset_dir") {
            const auto& dir = expect<std::string>(value, field, "a directory name");
            if (dir.empty() || dir == "." || dir == ".." || dir.find_first_of("/\\:") != std::string::npos)
                bad_field(field, "expected one directory name relative to the checkpoint");
        } else if (key == "file_suffix") {
            const auto& suffix = expect<std::string>(value, field, "a filename suffix");
            if (suffix.empty() || suffix.find_first_of("/\\:") != std::string::npos)
                bad_field(field, "expected a nonempty filename suffix");
        } else if (key == "inflight") {
            (void)count(value, field, 0);
        } else if (key == "lookup") {
            (void)expect<bool>(value, field, "a boolean");
        } else if (key == "lookup_tokens") {
            (void)count(value, field, 64);
        } else if (key == "taps" || key == "windows" || key == "target_layer_ids") {
            const auto& items = expect<Value::Array>(value, field, "an array");
            const bool named = key == "taps" && !items.empty() && std::holds_alternative<std::string>(items.front().data);
            for (const auto& item : items) {
                if (named) {
                    if (expect<std::string>(item, field, "a tap name").empty()) bad_field(field, "empty tap name");
                } else (void)count(item, field, 0);
            }
        } else if (key == "arms") {
            const auto& items = expect<Value::Array>(value, field, "an array");
            if (items.empty()) bad_field(field, "empty arm list");
            std::set<std::string_view> seen;
            for (const auto& item : items) {
                const auto& arm = expect<std::string>(item, field, "a drafter arm name");
                if (!one_of(arm, {"mtp", "block", "dspark", "lookup", "dflash"})) bad_field(field, "unknown arm '" + arm + "'");
                if (!seen.insert(arm).second) bad_field(field, "duplicate arm '" + arm + "'");
            }
        } else if (key == "weights") {
            validate_format(value, field);
        } else if (key == "rollback") {
            const auto& mode = expect<std::string>(value, field, "a rollback mode");
            try {
                (void)session::parse_rollback_mode(mode);
            } catch (const std::invalid_argument&) {
                bad_field(field, "unknown rollback mode '" + mode + "'");
            }
        } else if (key == "head_screen") {
            if (expect<std::string>(value, field, "a head screen name").empty()) bad_field(field, "empty head screen name");
        }
    }
}

void validate_weight_roles(const Value::Table& table) {
    const std::string path = "weights.format";
    known_fields(table, path, {"attention", "head", "dense", "experts", "drafter"});
    for (const auto& [role, value] : table) {
        const auto field = path + "." + role;
        if (const auto* formats = std::get_if<Value::Array>(&value.data)) {
            if (formats->empty()) bad_field(field, "empty format list");
            for (const auto& format : *formats) validate_format(format, field);
        } else {
            validate_format(value, field);
        }
    }
}

void validate_fusion(const Value::Table& table) {
    const std::string path = "fusion";
    known_fields(table, path, {"groups"});
    const auto& groups = expect<Value::Array>(required(table, "groups", path), "fusion.groups", "an array");
    // Names for the shared projection groups and the prepared-GQA epilogue.
    constexpr std::array<std::string_view, 3> registry{"qkv", "gate_up", "conv4.clip.kv_append"};
    std::set<std::string_view> seen;
    for (const auto& value : groups) {
        const auto& group = expect<std::string>(value, "fusion.groups", "a fusion group name");
        if (std::ranges::find(registry, group) == registry.end())
            bad_field("fusion.groups", "unknown fusion group '" + group + "'");
        if (!seen.insert(group).second) bad_field("fusion.groups", "duplicate fusion group '" + group + "'");
    }
}

void validate_schedule(const Value::Table& table, const model_description::ModelDescription& description) {
    const std::string path = "schedule";
    known_fields(table, path, {"order", "core_first", "core_last", "core_passes", "residual_block_layers"});
    if (const auto order = table.find("order"); order != table.end())
        (void)expect<std::string>(order->second, "schedule.order", "a layer order expression");
    if (const auto block = table.find("residual_block_layers"); block != table.end())
        (void)count(block->second, "schedule.residual_block_layers");
    if (!table.contains("core_first") && !table.contains("core_last") && !table.contains("core_passes")) return;
    const auto* layers = description.find("dims.layers");
    if (!layers) bad_field("dims.layers", "required with loop dimensions");
    const auto physical = count(*layers, "dims.layers");
    const auto first = count(required(table, "core_first", path), "schedule.core_first", 0);
    const auto last = count(required(table, "core_last", path), "schedule.core_last");
    const auto passes = count(required(table, "core_passes", path), "schedule.core_passes");
    if (last <= first || last > physical) bad_field("schedule.core_last", "invalid exclusive loop bound");
    const auto visits = static_cast<std::uint64_t>(physical) +
        static_cast<std::uint64_t>(last - first) * static_cast<std::uint64_t>(passes - 1);
    if (visits > std::numeric_limits<std::uint32_t>::max()) bad_field("schedule.core_passes", "too many logical visits");
}

void project_profiles(Value& value, std::string_view model, std::span<const std::string_view> lever_names) {
    (void)expect<Value::Table>(value, "profile", "a table");
    auto& table = std::get<Value::Table>(value.data);
    const auto known_lever = [&](std::string_view key) {
        return std::ranges::find(lever_names, key) != lever_names.end();
    };
    for (const auto& [section, cells] : table) {
        const auto path = "profile." + section;
        // profile.fast / profile.turbo: tier columns keyed by lever. Any other section is one lever's row
        // (profile.<lever>: tier cells and the lever's own string attributes such as identity), emitted as is.
        const bool tier = one_of(section, {"fast", "turbo"});
        if (!tier && !known_lever(section)) bad_field(path, "unknown profile lever for " + std::string(model));
        for (const auto& [key, cell] : expect<Value::Table>(cells, path, "a table")) {
            const auto field = path + "." + key;
            if (tier && !known_lever(key)) bad_field(field, "unknown profile lever for " + std::string(model));
            (void)expect<std::string>(cell, field, "a profile cell string");
        }
    }
    const auto fast = table.find("fast");
    if (fast == table.end()) return;
    auto& turbo = std::get<Value::Table>(table.try_emplace("turbo", Value{Value::Table{}}).first->second.data);
    constexpr auto fast_column = static_cast<unsigned>(profile::Name::fast);
    constexpr auto turbo_column = static_cast<unsigned>(profile::Name::turbo);
    for (const auto& [key, cell] : std::get<Value::Table>(fast->second.data)) {
        const auto override = turbo.find(key);
        profile::Lever row{};
        row.value[fast_column] = std::get<std::string>(cell.data);
        if (override != turbo.end()) row.value[turbo_column] = std::get<std::string>(override->second.data);
        if (profile::value_column(row, profile::Name::turbo) == fast_column) turbo.insert_or_assign(key, cell);
    }
}

void validate_moe_prefill(const Value& value) {
    const std::string path = "moe.prefill_operands";
    const auto& rows = expect<Value::Array>(value, path, "an array of operand bands");
    if (rows.empty()) bad_field(path, "no operand bands");
    std::vector<profile::moe_prefill::Band> seen;
    for (const auto& entry : rows) {
        const auto& row = expect<Value::Table>(entry, path, "a band table");
        known_fields(row, path, {"id", "device", "operand", "first", "last"});
        const auto text = [&](const char* key) -> const std::string& {
            return expect<std::string>(required(row, key, path), path + "." + key, "a string");
        };
        const auto n = [&](const char* key) {
            return static_cast<std::uint64_t>(count(required(row, key, path), path + "." + key, 2));
        };
        const auto& id = text("id");
        const auto& device = text("device");
        const auto operand = profile::moe_prefill::parse_operand(text("operand"));
        const auto first = n("first");
        const auto last = n("last");
        if (id.empty() || id.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-") != id.npos)
            bad_field(path + ".id", "expected a lowercase promotion ID");
        if (device.empty() || device.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") != device.npos)
            bad_field(path + ".device", "expected a device class");
        if (operand == profile::moe_prefill::Operand::incumbent) bad_field(path + ".operand", "unknown operand");
        if (last < first) bad_field(path + ".last", "upper edge precedes lower edge");
        for (const auto& other : seen) {
            if (other.id == id) bad_field(path + ".id", "duplicate band ID");
            if (other.device == device && other.operand == operand && other.first <= last && first <= other.last)
                bad_field(path, "overlapping bands of the same operand and device");
        }
        seen.push_back({id, device, operand, first, last});
    }
}

// [moe.a4_policy]: the W4A4 expert activation recipe (strix/lowprec/a4_policy.hpp). Every key is checked here so that
// the generated constants always project into a valid lowprec::a4::Policy.
void validate_a4_policy(const Value& value) {
    const std::string path = "moe.a4_policy";
    const auto& table = expect<Value::Table>(value, path, "a table");
    known_fields(table, path, {"rotation", "group", "weight", "smooth_gate_up", "smooth_down", "smooth_alpha",
                               "a8_layers", "evidence"});
    for (const char* key : {"rotation", "group"}) {
        const auto& v = required(table, key, path);
        const auto& list = expect<Value::Array>(v, path + "." + key, "[gate_up, down]");
        if (list.size() != 2U) bad_field(path + "." + key, "expected [gate_up, down]");
        for (const auto& item : list) {
            const auto n = expect<std::int64_t>(item, path + "." + key, "an integer");
            if (std::string_view(key) == "rotation" ? !lowprec::a4::valid_rotation(n) : !lowprec::a4::valid_group(n))
                bad_field(path + "." + key, std::string_view(key) == "rotation" ? "expected 0, 32, 64 or 128"
                                                                                  : "expected 16, 32 or 64");
        }
    }
    lowprec::a4::WeightRule rule{};
    if (!lowprec::a4::parse_weight(expect<std::string>(required(table, "weight", path), path + ".weight", "a string"),
                                   rule))
        bad_field(path + ".weight", "expected amax or mse_clip");
    for (const char* key : {"smooth_gate_up", "smooth_down"}) {
        lowprec::a4::Smooth smooth{};
        if (!lowprec::a4::parse_smooth(expect<std::string>(required(table, key, path), path + "." + key, "a string"),
                                       smooth))
            bad_field(path + "." + key, "expected off or calibrated");
    }
    if (const auto alpha = table.find("smooth_alpha"); alpha != table.end()) {
        const auto a = expect<double>(alpha->second, path + ".smooth_alpha", "a real");
        if (!(a > 0.0 && a < 1.0)) bad_field(path + ".smooth_alpha", "expected 0 < alpha < 1");
    }
    if (const auto layers = table.find("a8_layers"); layers != table.end()) {
        const auto& list = expect<Value::Array>(layers->second, path + ".a8_layers", "an array of words");
        if (list.size() > lowprec::a4::kMaxFallbacks) bad_field(path + ".a8_layers", "too many fallback ranges");
        for (const auto& item : list) {
            lowprec::a4::LayerFallback f{};
            if (!lowprec::a4::parse_fallback(expect<std::string>(item, path + ".a8_layers", "a string"), f))
                bad_field(path + ".a8_layers", "expected L[-M]:gate_up|down|all");
        }
    }
}

void validate_and_project(model_description::ModelDescription& description, std::string_view model,
                          std::span<const std::string_view> lever_names) {
    (void)model_description::default_context(description);
    (void)pair::partition::declared_spec(description);
    if (const auto* drafter = description.find("drafter"))
        validate_drafter(expect<Value::Table>(*drafter, "drafter", "a table"));
    if (const auto* weights = description.find("weights"))
        (void)expect<Value::Table>(*weights, "weights", "a table");
    if (const auto* formats = description.find("weights.format"))
        validate_weight_roles(expect<Value::Table>(*formats, "weights.format", "a table"));
    if (const auto* roles = description.find("weights.role")) (void)weight::role_formats(*roles);
    if (const auto* fusion = description.find("fusion"))
        validate_fusion(expect<Value::Table>(*fusion, "fusion", "a table"));
    if (const auto* schedule = description.find("schedule"))
        validate_schedule(expect<Value::Table>(*schedule, "schedule", "a table"), description);
    // [loop]: the run-time loop plan (strix/core/loop_plan.hpp); the legacy [schedule] core_* keys stay readable
    // during the migration but never together with it.
    if (description.find("loop")) {
        if (description.find("schedule.core_first") || description.find("schedule.core_last") ||
            description.find("schedule.core_passes"))
            bad_field("schedule.core_first", "legacy loop keys conflict with [loop]");
        (void)core::loop_spec(description);
    }
    if (const auto* prefill = description.find("moe.prefill_operands")) validate_moe_prefill(*prefill);
    if (const auto* a4 = description.find("moe.a4_policy")) validate_a4_policy(*a4);
    if (auto found = description.fields.find("profile"); found != description.fields.end())
        project_profiles(found->second, model, lever_names);
}

constexpr std::string_view kReserved[] = {
    "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor", "bool", "break", "case", "catch",
    "char", "char8_t", "char16_t", "char32_t", "class", "compl", "concept", "const", "consteval", "constexpr",
    "constinit", "const_cast", "continue", "co_await", "co_return", "co_yield", "decltype", "default", "delete",
    "do", "double", "dynamic_cast", "else", "enum", "explicit", "export", "extern", "false", "float", "for",
    "friend", "goto", "if", "inline", "int", "long", "mutable", "namespace", "new", "noexcept", "not", "not_eq",
    "nullptr", "operator", "or", "or_eq", "private", "protected", "public", "register", "reinterpret_cast",
    "requires", "return", "short", "signed", "sizeof", "static", "static_assert", "static_cast", "struct",
    "switch", "template", "this", "thread_local", "throw", "true", "try", "typedef", "typeid", "typename",
    "union", "unsigned", "using", "virtual", "void", "volatile", "wchar_t", "while", "xor", "xor_eq",
    // common predefined macros that would silently rewrite a name
    "major", "minor", "linux", "unix", "i386", "NULL", "EOF", "assert", "errno", "stdin", "stdout", "stderr"};

std::string cxx_name(std::string_view key) {
    std::string out;
    out.reserve(key.size() + 2);
    for (const char c : key) {
        const bool word = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
        out.push_back(word ? c : '_');
    }
    if (out.empty() || (out.front() >= '0' && out.front() <= '9')) out.insert(out.begin(), 'k');
    for (const auto reserved : kReserved)
        if (out == reserved) return out + '_';
    return out;
}

std::string integer_literal(std::int64_t v) {
    if (v == std::numeric_limits<std::int64_t>::min()) return "(-9223372036854775807 - 1)";
    return std::to_string(v);
}

std::string real_literal(double v) {
    std::array<char, 64> hex{};
    std::array<char, 64> dec{};
    const auto h = std::to_chars(hex.data(), hex.data() + hex.size(), v, std::chars_format::hex);
    const auto d = std::to_chars(dec.data(), dec.data() + dec.size(), v);
    if (h.ec != std::errc{} || d.ec != std::errc{}) throw std::runtime_error("cannot format a model real");
    std::string_view hv(hex.data(), static_cast<std::size_t>(h.ptr - hex.data()));
    std::string out;
    if (!hv.empty() && hv.front() == '-') { out = "-"; hv.remove_prefix(1); }
    out += "0x";
    out += hv;
    out += " /* ";
    out.append(dec.data(), d.ptr);
    out += " */";
    return out;
}

std::string string_literal(std::string_view s) {
    std::string out = "\"";
    for (const char c : s) {
        const auto u = static_cast<unsigned char>(c);
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else if (u < 0x20U || u == 0x7fU) {
            std::array<char, 8> esc{};
            std::snprintf(esc.data(), esc.size(), "\\%03o", static_cast<unsigned>(u));
            out += esc.data();
        } else out.push_back(c);
    }
    return out + "\"";
}

// Element type and literal of a scalar; empty type for tables / arrays.
std::pair<std::string_view, std::string> scalar(const Value& v) {
    if (const auto* i = std::get_if<std::int64_t>(&v.data)) return {"std::int64_t", integer_literal(*i)};
    if (const auto* r = std::get_if<double>(&v.data)) return {"double", real_literal(*r)};
    if (const auto* b = std::get_if<bool>(&v.data)) return {"bool", *b ? "true" : "false"};
    if (const auto* s = std::get_if<std::string>(&v.data)) return {"std::string_view", string_literal(*s)};
    return {{}, {}};
}

// `type name[] = {a, b, ...};` wrapped at 116 columns.
std::string scalar_array(const std::string& indent, std::string_view type, const std::string& name,
                         const std::vector<std::string>& items) {
    std::string line = indent + "inline constexpr " + std::string(type) + " " + name + "[] = {";
    std::string body;
    std::size_t column = line.size();
    for (std::size_t i = 0; i < items.size(); ++i) {
        std::string piece = items[i] + (i + 1 < items.size() ? ", " : "");
        if (column + piece.size() > 116) {
            if (!body.empty()) body.pop_back();  // space after the previous item's comma
            body += "\n" + indent + "    ";
            column = indent.size() + 4;
        }
        body += piece;
        column += piece.size();
    }
    return line + body + "};\n";
}

// An array of tables whose tables all carry the same keys, each key a scalar of one type in every row, is emitted
// structure-of-arrays: `namespace <key> { count; <field>[]...; }`. Anything else (mixed rows, nested tables, a field
// called `count`) is left to the caller, which writes the "no constant" comment.
bool emit_columns(std::string& out, const Value::Array& array, const std::string& name, const std::string& indent) {
    const auto* first = std::get_if<Value::Table>(&array.front().data);
    if (!first || first->empty() || first->find("count") != first->end()) return false;
    std::vector<std::pair<std::string, std::pair<std::string_view, std::vector<std::string>>>> columns;
    for (const auto& entry : *first) columns.push_back({entry.first, {scalar(entry.second).first, {}}});
    for (const auto& item : array) {
        const auto* row = std::get_if<Value::Table>(&item.data);
        if (!row || row->size() != columns.size()) return false;
        std::size_t c = 0;
        for (const auto& [key, value] : *row) {
            auto [type, literal] = scalar(value);
            if (type.empty() || key != columns[c].first || type != columns[c].second.first) return false;
            columns[c++].second.second.push_back(std::move(literal));
        }
    }
    out += indent + "namespace " + name + " {\n";
    out += indent + "inline constexpr std::size_t count = " + std::to_string(array.size()) + ";\n";
    for (const auto& [key, column] : columns) out += scalar_array(indent, column.first, cxx_name(key), column.second);
    out += indent + "} // namespace " + name + "\n";
    return true;
}

void emit_table(std::string& out, const Value::Table& table, const std::string& indent) {
    for (const auto& [key, value] : table) {
        const auto name = cxx_name(key);
        if (const auto* sub = std::get_if<Value::Table>(&value.data)) {
            out += indent + "namespace " + name + " {\n";
            emit_table(out, *sub, indent);
            out += indent + "} // namespace " + name + "\n";
            continue;
        }
        if (const auto* array = std::get_if<Value::Array>(&value.data)) {
            if (array->empty()) { out += indent + "// " + key + ": empty array (no constant)\n"; continue; }
            if (emit_columns(out, *array, name, indent)) continue;
            std::string_view type;
            std::vector<std::string> items;
            bool uniform = true;
            for (const auto& item : *array) {
                auto [t, literal] = scalar(item);
                if (t.empty() || (!type.empty() && t != type)) { uniform = false; break; }
                type = t;
                items.push_back(std::move(literal));
            }
            if (!uniform) { out += indent + "// " + key + ": array of tables or mixed array (no constant)\n"; continue; }
            out += scalar_array(indent, type, name, items);
            continue;
        }
        const auto [type, literal] = scalar(value);
        out += indent + "inline constexpr " + std::string(type) + " " + name + " = " + literal + ";\n";
    }
}

} // namespace

std::string identifier(std::string_view model_name) { return cxx_name(model_name); }

std::string emit_constants(const model_description::ModelDescription& description,
                           std::string_view source_path) {
    return emit_constants(description, source_path, {});
}

std::string emit_constants(const model_description::ModelDescription& description,
                           std::string_view source_path, std::span<const std::string_view> lever_names) {
    const auto* name = description.find("name");
    const auto* text = name ? std::get_if<std::string>(&name->data) : nullptr;
    if (!text || text->empty()) throw std::invalid_argument(std::string(source_path) + ": name is missing");
    const auto ident = identifier(*text);
    std::string out;
    const auto source = std::string(source_path);
    auto projected = description;
    try {
        validate_and_project(projected, *text, lever_names);
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(source + ": " + error.what());
    }
    out += "// Generated by strix-model-gen from " + source + ". Do not edit: edit the TOML, then run\n";
    out += "// strix-model-gen --write " + source + " include/strix/model_data/" + ident + ".hpp " + source + "\n";
    out += "// strix-model-constants-tests fails when this header and the TOML disagree. Engines bind these values\n";
    out += "// with strix/model/bind.hpp.\n";
    std::string body;
    emit_table(body, projected.fields, "");
    if (projected.find("weights.role") && !projected.find("weights.format"))
        body += "namespace weights { namespace format = role; }\n";
    out += "#pragma once\n\n";
    if (body.find("std::size_t") != std::string::npos) out += "#include <cstddef>\n";  // structure-of-arrays counts
    out += "#include <cstdint>\n#include <string_view>\n\n";
    out += "namespace strix::model_data::" + ident + " {\n\n";
    out += body;
    out += "\n} // namespace strix::model_data::" + ident + "\n";
    return out;
}

} // namespace strix::model
