#pragma once

#include "strix/spec/lookup/history_copy.hpp"
#include "strix/serve/json.hpp"

#include <array>
#include <charconv>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>

namespace strix::lookup {

// A block boundary is an out-of-band sentinel: no window is built across it,
// so even UINT32_MAX is an ordinary token. A chain can resume in another
// block only through a complete overlapping anchor. Newest occurrence wins.
class CopyChain {
    using Key = std::array<std::uint32_t, 4>;
    struct Hash {
        std::size_t operator()(const Key& key) const noexcept {
            std::size_t h = 0;
            for (auto id : key) h = (h ^ id) * 16777619U;
            return h;
        }
    };
    std::unordered_map<Key, std::uint32_t, Hash> next_;

public:
    void add_block(std::span<const std::uint32_t> ids) {
        for (std::size_t i = 4; i < ids.size(); ++i)
            next_[{ids[i - 4], ids[i - 3], ids[i - 2], ids[i - 1]}] = ids[i];
    }

    // Query includes pending. Never write speculative ids back into the index.
    [[nodiscard]] HistoryCopyProposal propose(std::span<const std::uint32_t> query,
                                             std::uint32_t room = max_draft) const {
        HistoryCopyProposal out;
        Key key{};
        if (query.size() < key.size()) return out;
        std::copy_n(query.end() - 4, 4, key.begin());
        while (out.count < std::min(room, max_draft)) {
            const auto it = next_.find(key);
            if (it == next_.end()) break;
            out.tokens[out.count++] = it->second;
            key = {key[1], key[2], key[3], it->second};
        }
        return out;
    }
};

namespace copy_detail {
struct Line {
    std::uint64_t number;
    std::string_view body;
};

inline std::optional<Line> numbered(std::string_view line) {
    const auto start = line.find_first_not_of(" \t");
    if (start == line.npos) return {};
    std::uint64_t number{};
    const auto end = line.data() + line.size();
    auto [p, ec] = std::from_chars(line.data() + start, end, number);
    if (ec != std::errc{}) return {};
    while (p != end && *p == ' ') ++p;
    if (std::string_view(p, end).starts_with("\xe2\x86\x92")) {
        p += 3;
        if (p != end && *p == ' ') ++p;
        return Line{number, std::string_view(p, end)};
    }
    if (p == end || (*p != ':' && *p != '|' && *p != '\t')) return {};
    const bool tab = *p++ == '\t';
    if (!tab && p != end && *p == ' ') ++p; // consume one gutter space only
    return Line{number, std::string_view(p, end)};
}

// Emit qualifying runs independently, preserving indentation and line endings.
template<class Emit>
void runs(std::string_view text, Emit emit) {
    const auto source = text;
    std::size_t kept = 0, start = 0, offset = 0;
    std::string body;
    std::size_t count = 0;
    std::uint64_t last = 0;
    const auto flush = [&] {
        if (count >= 3) {
            if (start > kept) emit(source.substr(kept, start - kept));
            emit(body);
            kept = offset;
        }
        body.clear();
        count = 0;
    };
    while (!text.empty()) {
        const auto nl = text.find('\n');
        const auto line = text.substr(0, nl == text.npos ? text.size() : nl + 1);
        text.remove_prefix(line.size());
        const auto row = numbered(line);
        if (!row || last == std::numeric_limits<std::uint64_t>::max() || row->number != last + 1)
            flush();
        if (row) {
            if (!count) start = offset;
            last = row->number;
            ++count;
            body += row->body;
        }
        offset += line.size();
    }
    flush();
    if (kept && kept < source.size()) emit(source.substr(kept));
}

template<class Emit>
void strings(const serve::Json& value, const Emit& emit) {
    if (value.is_string()) emit(value.as_string());
    if (value.is_array())
        for (const auto& item : value.as_array()) strings(item, emit);
    if (value.is_object())
        for (const auto& member : value.as_object()) strings(member.second, emit);
}
} // namespace copy_detail

// Request-local. Select the destination spelling at probe time. Pass the
// model's ordinary text encoder (without BOS/EOS or special-token expansion).
// Original always keeps committed ids, even for noncanonical tokenizations.
struct CopyViews {
    // Use literal for source files that are themselves JSON or contain escapes.
    enum class Input { detect, literal };
    CopyChain original, plain, escaped;

    // A longer continuation wins. Prefer de-numbered text on ties.
    [[nodiscard]] HistoryCopyProposal propose(std::span<const std::uint32_t> query,
                                              std::uint32_t room) const {
        auto best = plain.propose(query, room);
        for (const auto* chain : {&original, &escaped}) {
            const auto candidate = chain->propose(query, room);
            if (candidate.count > best.count) best = candidate;
        }
        return best;
    }

    template<class Encode>
    void add_block(std::span<const std::uint32_t> ids, std::string_view text, Encode&& encode,
                   Input input = Input::detect) {
        original.add_block(ids);
        bool converted = false;
        const auto escape = [&](std::string_view source) {
            std::string quoted;
            serve::append_json_string(quoted, source);
            escaped.add_block(encode(std::string_view(quoted).substr(1, quoted.size() - 2)));
        };
        const auto transformed = [&](std::string_view source) {
            converted = true;
            plain.add_block(encode(source));
            escape(source);
        };
        copy_detail::runs(text, transformed);
        if (converted) return;

        // Decode complete tool documents or bare escaped string interiors.
        // Keep wrappers out of the decoded index, even at matching suffixes.
        const auto first = text.find_first_not_of(" \r\n\t");
        std::optional<serve::Json> parsed;
        if (input == Input::detect && first != text.npos &&
            std::string_view("{[\"").find(text[first]) != text.npos) {
            try {
                parsed = serve::parse_json_unique(text);
            } catch (const serve::JsonError&) {
                // An escaped source fragment may itself begin with a brace.
            }
        }
        if (input == Input::detect && !parsed && text.find('\\') != text.npos) {
            try {
                parsed = serve::parse_json_unique("\"" + std::string(text) + "\"");
            } catch (const serve::JsonError&) {
                // Invalid escape: retain the source literally.
            }
        }
        if (parsed) {
            copy_detail::strings(*parsed, [&](std::string_view source) {
                bool numbered = false;
                copy_detail::runs(source, [&](std::string_view run) {
                    numbered = true;
                    transformed(run);
                });
                if (!numbered) transformed(source);
            });
        }
        if (!converted) {
            plain.add_block(ids);
            escape(text);
        }
    }
};

} // namespace strix::lookup
