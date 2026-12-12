#pragma once

#include "strix/engine_profile.hpp"

#include <functional>
#include <span>
#include <string>
#include <string_view>

namespace strix::profile::multi_option {

// The first matching spelling owns the argument. An option whose value is
// another lever's flag must consume it before that lever examines the argv.
template<class Lever>
[[nodiscard]] bool takes_value(std::string_view flag, std::span<const Lever> table) {
    for (const auto& lever : table)
        for (const auto& option : lever.options)
            if (!option.flag.empty() && option.flag == flag) return option.value == "*";
    return false;
}

template<class Lever>
[[nodiscard]] std::string switches(const Lever& lever) {
    std::string result;
    const auto append = [&](std::string_view word) {
        if (word.empty()) return;
        if (!result.empty()) result += ' ';
        result += word;
    };
    for (const auto& option : lever.options) append(option.flag);
    append(lever.env);
    return result;
}

// These receipts hash the wire bytes. Retain the long form for every control
// character (including newline and tab) and the original field order.
inline void escape(std::string& out, std::string_view text) {
    out += '"';
    for (const char c : text) {
        if (c == '"' || c == '\\') { out += '\\'; out += c; }
        else if (static_cast<unsigned char>(c) < 0x20U) {
            constexpr char digits[] = "0123456789abcdef";
            out += "\\u00"; out += digits[(c >> 4) & 15]; out += digits[c & 15];
        } else out += c;
    }
    out += '"';
}

// Each adapter retains its profile, application, status and kind enums and
// their spelling functions. Resolution, precedence and eligibility stay with
// the resolver. The renderer only projects the resolved entries.
template<class Resolution>
[[nodiscard]] std::string json(const Resolution& resolution,
                               const std::function<std::string(std::string_view)>& effective,
                               std::string_view quality_note = {}) {
    const bool quality = resolution.name == decltype(resolution.name)::quality;
    std::string out = "{\"profile\":";
    escape(out, name(resolution.name));
    if (quality) out += ProfileContract{Name::quality, Name::standard}.fields();
    out += ",\"app\":";
    escape(out, app_name(resolution.app));
    out += ",\"qualification\":";
    escape(out, resolution.qualification());
    out += resolution.allow_pending ? ",\"allow_pending\":true" : ",\"allow_pending\":false";
    if (quality && !quality_note.empty()) {
        out += ",\"note\":";
        escape(out, quality_note);
    }
    out += ",\"levers\":{";
    std::string pending, unqualified;
    bool first = true;
    for (const auto& entry : resolution.entries) {
        if (!first) out += ',';
        first = false;
        const auto& lever = *entry.lever;
        escape(out, lever.name);
        out += ":{\"value\":";
        escape(out, entry.value);
        out += ",\"status\":";
        escape(out, status_name(entry.status));
        if (!entry.wanted.empty()) {
            out += ",\"wanted\":";
            escape(out, entry.wanted);
        }
        if (effective) {
            const auto value = effective(lever.name);
            if (!value.empty()) {
                out += ",\"effective\":";
                escape(out, value);
            }
        }
        out += ",\"switch\":";
        escape(out, switches(lever));
        out += ",\"kind\":";
        escape(out, kind_name(lever.kind));
        out += ",\"source\":";
        escape(out, lever.source);
        if (!entry.ladder.empty()) {
            out += ",\"ladder\":";
            escape(out, entry.ladder);
        }
        out += '}';
        const bool waiting = entry.status == decltype(entry.status)::pending;
        if (waiting || profile::qualification_status(entry, "off") == Status::unqualified) {
            auto& list = waiting ? pending : unqualified;
            if (!list.empty()) list += ',';
            escape(list, lever.name);
        }
    }
    return out + "},\"pending\":[" + pending + "],\"unqualified\":[" + unqualified + "]}";
}

} // namespace strix::profile::multi_option
