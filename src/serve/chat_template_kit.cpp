#include "strix/serve/chat_template_kit.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <string>

namespace strix::serve::chat_kit {

void raise(const std::string& message) { throw ChatTemplateError(message); }

bool truthy(const Json* v) {
    if (!v || v->is_null()) return false;
    if (v->is_bool()) return v->as_bool();
    if (v->is_number()) return v->as_double() != 0.0;
    if (v->is_string()) return !v->as_string().empty();
    return v->size() > 0U;
}

std::string py_str(const Json* v, const char* what) {
    if (!v) return {};
    switch (v->kind()) {
    case Json::Kind::null: return "None";
    case Json::Kind::boolean: return v->as_bool() ? "True" : "False";
    case Json::Kind::number: return v->number_source();
    case Json::Kind::string: return v->as_string();
    default: raise(std::string("Unexpected ") + what + " type (an object or array printed as text).");
    }
}

const Json& tool_spec(const Json& tool) {
    const auto* function = tool.find("function");
    if (!function) return tool;
    if (!function->is_object()) raise("A tool's function must be an object.");
    return *function;
}

std::string tool_to_json(const Json& tool) {
    if (!tool.is_object()) raise("Every tool must be an object.");
    std::string out = "{";
    bool first = true;
    for (const auto& [key, value] : tool.as_object()) {
        if (key == "defer_loading" || key == "strict") continue;
        if (!first) out += ", ";
        first = false;
        out += "\"" + key + "\": " + value.dump_spaced();
    }
    return out + "}";
}

Json call_arguments(const Json& call, const std::string& name) {
    const auto* arguments = call.find("arguments");
    if (arguments && arguments->is_object()) return *arguments;
    if (arguments && arguments->is_string()) {
        if (strip(arguments->as_string()).empty()) return Json::object();
        Json parsed;
        try { parsed = parse_request_json(arguments->as_string()); }
        catch (const JsonError&) { raise("Tool call arguments for function \"" + name + "\" are not valid JSON."); }
        if (!parsed.is_object()) raise("Tool call arguments for function \"" + name + "\" must be a JSON object.");
        return parsed;
    }
    raise("Tool call arguments for function \"" + name + "\" must be an object/mapping or a JSON string.");
}

std::string python_float(double value) {
    if (!std::isfinite(value)) raise("Expected a finite JSON number.");
    std::array<char, 32> buffer{};
    const auto scientific = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value,
                                          std::chars_format::scientific);
    if (scientific.ec != std::errc{}) raise("Could not format a JSON number.");
    const std::string_view text(buffer.data(), scientific.ptr);
    const auto e = text.find('e');
    int exponent{};
    const auto parsed = std::from_chars(buffer.data() + e + 2U, scientific.ptr, exponent);
    if (parsed.ec != std::errc{}) raise("Could not format a JSON number exponent.");
    if (text[e + 1U] == '-') exponent = -exponent;
    if (exponent < -4 || exponent >= 16) return std::string(text);
    const auto fixed = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value, std::chars_format::fixed);
    if (fixed.ec != std::errc{}) raise("Could not format a JSON number.");
    std::string result(buffer.data(), fixed.ptr);
    if (result.find('.') == std::string::npos) result += ".0";
    return result;
}

namespace {

Json json_for_template(const Json& value, JsonKeyOrder order) {
    const auto nested_order = order == JsonKeyOrder::recursive ? order : JsonKeyOrder::preserve;
    if (value.is_object()) {
        Json::Object members;
        members.reserve(value.size());
        for (const auto& [key, item] : value.as_object())
            members.emplace_back(key, json_for_template(item, nested_order));
        if (order != JsonKeyOrder::preserve)
            std::ranges::sort(members, {}, &Json::Member::first);
        return Json(std::move(members));
    }
    if (value.is_array()) {
        Json::Array items;
        items.reserve(value.size());
        for (const auto& item : value.as_array()) items.push_back(json_for_template(item, nested_order));
        return Json(std::move(items));
    }
    if (value.is_number()) {
        const auto& number = value.number_source();
        if (number.find_first_of(".eE") != std::string::npos)
            return Json::number_text(python_float(value.as_double()));
        if (number == "-0") return Json(0);
    }
    return value;
}

// As parse_assistant_output: the schema of one parameter of a request tool.
const Json* parameter_schema(const Json& tools, const std::string& function, const std::string& parameter) {
    if (!tools.is_array()) return nullptr;
    for (const auto& tool : tools.as_array()) {
        const auto* spec = tool.find("function");
        if (!spec) spec = &tool;
        const auto* name = spec->find("name");
        if (!name || !name->is_string() || name->as_string() != function) continue;
        const auto* parameters = spec->find("parameters");
        if (!parameters) parameters = spec->find("input_schema");
        const auto* properties = parameters ? parameters->find("properties") : nullptr;
        return properties ? properties->find(parameter) : nullptr;
    }
    return nullptr;
}

// Strings (or no schema) stay text; other types are parsed as JSON when they parse, else kept as text.
Json typed_value(const std::string& text, const Json* schema) {
    const auto* type = schema ? schema->find("type") : nullptr;
    const bool string_type = !type || (type->is_string() && type->as_string() == "string");
    if (string_type) return Json(text);
    try { return parse_json(text); } catch (const JsonError&) { return Json(text); }
}

}  // namespace

std::string compact_json(const Json& value, JsonKeyOrder order) {
    return json_for_template(value, order).dump();
}

std::string spaced_json(const Json& value, JsonKeyOrder order) {
    return json_for_template(value, order).dump_spaced();
}

AssistantOutput parse_kv_tool_output(const std::string& text, bool reasoning_open, const KvToolGrammar& g, const Json& tools) {
    AssistantOutput out;
    out.tool_calls = Json::array();  // also when the reply ends inside the thinking block
    std::string rest = text;
    if (reasoning_open) {
        const auto end = text.find(g.think_end);
        if (end == std::string::npos) { out.reasoning = strip(text); return out; }
        out.reasoning = strip(text.substr(0, end));
        out.reasoning_complete = true;
        rest = text.substr(end + g.think_end.size());
    }
    const auto first_call = rest.find(g.call_start);
    auto content_end = first_call;
    if (!g.calls_start.empty()) content_end = std::min(content_end, rest.find(g.calls_start));
    out.content = strip(content_end == std::string::npos ? rest : rest.substr(0, content_end));
    for (auto at = first_call; at != std::string::npos; at = rest.find(g.call_start, at)) {
        const auto begin = at + g.call_start.size();
        const auto close = rest.find(g.call_end, begin);
        const auto block = rest.substr(begin, close == std::string::npos ? std::string::npos : close - begin);
        at = close == std::string::npos ? rest.size() : close + g.call_end.size();
        if (close == std::string::npos) out.unfinished_call = true;
        const auto name = strip(block.substr(0, block.find(g.key_start)));
        if (name.empty()) continue;
        Json arguments = Json::object();
        for (auto p = block.find(g.key_start); p != std::string::npos; p = block.find(g.key_start, p)) {
            const auto key_end = block.find(g.key_end, p);
            if (key_end == std::string::npos) break;
            const auto key = strip(block.substr(p + g.key_start.size(), key_end - p - g.key_start.size()));
            const auto value_at = block.find(g.value_start, key_end);
            if (value_at == std::string::npos ||
                !strip(block.substr(key_end + g.key_end.size(), value_at - key_end - g.key_end.size())).empty())
                break;
            const auto value_begin = value_at + g.value_start.size();
            const auto value_end = block.find(g.value_end, value_begin);
            const auto value = block.substr(value_begin, value_end == std::string::npos ? std::string::npos : value_end - value_begin);
            arguments.set(key, typed_value(value, parameter_schema(tools, name, key)));
            p = value_end == std::string::npos ? block.size() : value_end + g.value_end.size();
        }
        Json call = Json::object();
        call.set("name", Json(name));
        call.set("arguments", std::move(arguments));
        out.tool_calls.push(std::move(call));
        out.call_complete.push_back(close != std::string::npos);
    }
    return out;
}

namespace {
// Find matching NS</tag> accounting for nested NS<tag> elements.
std::size_t find_matching_close(std::string_view body, std::size_t from, std::string_view open_tok, std::string_view close_tok) {
    std::size_t depth = 1;
    std::size_t pos = from;
    while (pos < body.size()) {
        const auto next_open = body.find(open_tok, pos);
        const auto next_close = body.find(close_tok, pos);
        if (next_close == std::string_view::npos) return std::string_view::npos;
        if (next_open != std::string_view::npos && next_open < next_close) {
            ++depth;
            pos = next_open + open_tok.size();
        } else {
            if (--depth == 0) return next_close;
            pos = next_close + close_tok.size();
        }
    }
    return std::string_view::npos;
}

Json parse_xml_value(std::string_view body, std::string_view ns, const Json* schema, unsigned depth = 0) {
    if (depth >= 32U) return typed_value(std::string(body), schema);
    const std::string tag_prefix = std::string(ns) + '<';
    std::vector<std::pair<std::string, std::string_view>> children;
    std::size_t pos = 0;
    while (pos < body.size()) {
        while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\n' || body[pos] == '\r' || body[pos] == '\t')) ++pos;
        if (pos >= body.size()) break;
        if (body.compare(pos, tag_prefix.size(), tag_prefix) != 0) {
            children.clear();
            break;
        }
        const auto name_start = pos + tag_prefix.size();
        if (name_start >= body.size() || body[name_start] == '/') {
            children.clear();
            break;
        }
        const auto gt = body.find('>', name_start);
        if (gt == std::string_view::npos || gt == name_start) {
            children.clear();
            break;
        }
        const std::string tag(body.substr(name_start, gt - name_start));
        const std::string open_tok = tag_prefix + tag + '>';
        const std::string close_tok = tag_prefix + '/' + tag + '>';
        const auto content_start = gt + 1U;
        const auto close_at = find_matching_close(body, content_start, open_tok, close_tok);
        if (close_at == std::string_view::npos) {
            children.emplace_back(tag, body.substr(content_start));
            pos = body.size();
            break;
        }
        children.emplace_back(tag, body.substr(content_start, close_at - content_start));
        pos = close_at + close_tok.size();
    }
    if (children.empty()) return typed_value(std::string(body), schema);
    bool all_items = true;
    for (const auto& [tag, _] : children) all_items = all_items && tag == "item";
    if (all_items) {
        const Json* item_schema = schema ? schema->find("items") : nullptr;
        Json arr = Json::array();
        for (const auto& [_, inner] : children) arr.push(parse_xml_value(inner, ns, item_schema, depth + 1U));
        return arr;
    }
    const Json* props = schema ? schema->find("properties") : nullptr;
    Json obj = Json::object();
    for (const auto& [tag, inner] : children)
        obj.set(tag, parse_xml_value(inner, ns, props ? props->find(tag) : nullptr, depth + 1U));
    return obj;
}
}  // namespace

AssistantOutput parse_namespaced_xml_output(const std::string& text, bool reasoning_open,
                                            std::string_view think_begin, std::string_view think_end,
                                            std::string_view ns, const Json& tools) {
    AssistantOutput out;
    out.tool_calls = Json::array();
    std::string rest;
    const auto close = text.find(think_end);
    if (close != std::string::npos) {
        const auto open = text.find(think_begin);
        const auto begin = (open == std::string::npos || open > close) ? 0U : open + think_begin.size();
        out.reasoning = text.substr(begin, close - begin);
        out.reasoning_complete = true;
        rest = text.substr(close + think_end.size());
        while (!rest.empty() && (rest.front() == '\n' || rest.front() == ' ')) rest.erase(rest.begin());
    } else if (const auto open = text.find(think_begin); open != std::string::npos) {
        out.reasoning = text.substr(open + think_begin.size());
        out.content = strip(text.substr(0, open));
        return out;
    } else if (reasoning_open) {
        out.reasoning = text;
        return out;
    } else {
        rest = text;
    }
    const std::string tc_open = std::string(ns) + "<tool_call>";
    const std::string tc_close = std::string(ns) + "</tool_call>";
    const std::string inv_open = std::string(ns) + "<invoke ";
    const std::string inv_close = std::string(ns) + "</invoke>";
    const auto first_tc = rest.find(tc_open);
    if (first_tc == std::string::npos) {
        out.content = std::move(rest);
        return out;
    }
    out.content = rest.substr(0, first_tc);
    while (!out.content.empty() && (out.content.back() == '\n' || out.content.back() == ' ')) out.content.pop_back();
    const std::string_view rest_view(rest);
    for (std::size_t at = first_tc; at != std::string_view::npos; at = rest_view.find(tc_open, at)) {
        const auto block_start = at + tc_open.size();
        const auto block_end = rest_view.find(tc_close, block_start);
        const auto block = rest_view.substr(block_start, block_end == std::string_view::npos ? std::string_view::npos : block_end - block_start);
        if (block_end == std::string_view::npos) out.unfinished_call = true;
        at = block_end == std::string_view::npos ? rest_view.size() : block_end + tc_close.size();
        for (std::size_t p = block.find(inv_open); p != std::string_view::npos; p = block.find(inv_open, p)) {
            const auto hdr_start = p + inv_open.size();
            const auto hdr_end = block.find('>', hdr_start);
            if (hdr_end == std::string_view::npos) {
                out.unfinished_call = true;
                break;
            }
            const auto hdr = block.substr(hdr_start, hdr_end - hdr_start);
            std::string name;
            if (const auto na = hdr.find("name="); na != std::string_view::npos && na + 6U <= hdr.size()) {
                const char quote = hdr[na + 5U];
                if (quote == '"' || quote == '\'') {
                    const auto qend = hdr.find(quote, na + 6U);
                    if (qend != std::string_view::npos) name = std::string(hdr.substr(na + 6U, qend - (na + 6U)));
                }
            }
            const auto body_start = hdr_end + 1U;
            const auto inv_end = block.find(inv_close, body_start);
            const bool closed = inv_end != std::string_view::npos;
            if (!closed) out.unfinished_call = true;
            const auto body = block.substr(body_start, closed ? inv_end - body_start : std::string_view::npos);
            p = closed ? inv_end + inv_close.size() : block.size();
            if (name.empty()) continue;
            Json arguments = Json::object();
            const std::string tag_prefix = std::string(ns) + '<';
            std::size_t q = 0;
            while (q < body.size()) {
                const auto next_tag = body.find(tag_prefix, q);
                if (next_tag == std::string_view::npos) break;
                const auto kstart = next_tag + tag_prefix.size();
                if (kstart >= body.size() || body[kstart] == '/') break;
                const auto gt = body.find('>', kstart);
                if (gt == std::string_view::npos || gt == kstart) break;
                const std::string key(body.substr(kstart, gt - kstart));
                const std::string open_tok = tag_prefix + key + '>';
                const std::string close_tok = tag_prefix + '/' + key + '>';
                const auto vstart = gt + 1U;
                const auto vend = find_matching_close(body, vstart, open_tok, close_tok);
                const auto inner = body.substr(vstart, vend == std::string_view::npos ? std::string_view::npos : vend - vstart);
                arguments.set(key, parse_xml_value(inner, ns, parameter_schema(tools, name, key)));
                q = vend == std::string_view::npos ? body.size() : vend + close_tok.size();
            }
            Json call = Json::object();
            call.set("name", Json(name));
            call.set("arguments", std::move(arguments));
            out.tool_calls.push(std::move(call));
            out.call_complete.push_back(closed);
        }
    }
    return out;
}

}  // namespace strix::serve::chat_kit
