#pragma once

#include "strix/serve/chat_template.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::serve {

// Observe the append-only text after the reasoning/content split. Only delimiters are recognized
// here. The ordinary parser supplies every name, schema conversion and serialized argument value.
// A duplicate parameter can replace an earlier value up to the closing tag.
class ToolCallStream {
public:
    static constexpr std::string_view identity = "tool-frame-deltas@1";
    static constexpr std::string_view marker = "<tool_call>";
    struct Part {
        std::size_t index;
        std::optional<std::string> name;  // send the ID and type exactly once, with the name
        std::string arguments;            // empty until the frame closes or the final parse settles it
    };

    // Returned views expire at the next push or finish. Each scan resumes at the first possible
    // partial delimiter, even for an incomplete function tag split across many tokens.
    [[nodiscard]] std::span<const Part> push(std::string_view text, const Json& tools) {
        if (finished_ || text.size() < seen_) throw std::logic_error("tool stream is not append-only");
        seen_ = text.size();
        const auto first = parts_.size();
        for (;;) {
            if (frame_ == npos) {
                frame_ = find(text, marker, next_);
                if (frame_ == npos) break;
                next_ = function_ = frame_ + marker.size();
                name_begin_ = npos;
            }
            const auto close = find(text, end_marker, next_);
            if (close != npos) {
                const auto end = close + end_marker.size();
                publish(text.substr(frame_, end - frame_), tools, true);
                frame_ = npos;
                next_ = end;
                continue;
            }
            if (!pending_) {
                if (name_begin_ == npos) {
                    const auto tag = find(text, function_marker, function_);
                    if (tag == npos) break;
                    name_begin_ = tag + function_marker.size();
                }
                const auto end = text.find('>', name_begin_);
                if (end == npos) name_begin_ = text.size();
                else publish(text.substr(frame_, end + 1U - frame_), tools, false);
            }
            break;
        }
        return std::span<const Part>(parts_).subspan(first);
    }

    // Reconcile exactly once with the complete assistant parse, including a possible budget or
    // stop cut inside a call. A mismatch cannot be repaired by publishing the name a second time.
    [[nodiscard]] std::optional<std::span<const Part>> finish(const Json& calls) {
        if (finished_) return std::nullopt;
        finished_ = true;
        if (!calls.is_array() || calls.size() < completed_ + (pending_ ? 1U : 0U)) return std::nullopt;
        for (const auto& call : calls.as_array()) {
            const auto* name = call.find("name");
            const auto* args = call.find("arguments");
            if (!name || !name->is_string() || !args || !args->is_object()) return std::nullopt;
        }
        for (const auto& part : parts_) {
            const auto& call = calls.as_array()[part.index];
            if (part.name && *part.name != call.find("name")->as_string()) return std::nullopt;
            if (!part.arguments.empty() && part.arguments != call.find("arguments")->dump()) return std::nullopt;
        }
        const auto first = parts_.size();
        while (completed_ < calls.size()) add(calls.as_array()[completed_], true);
        return std::span<const Part>(parts_).subspan(first);
    }

    [[nodiscard]] std::size_t completed() const noexcept { return completed_; }
    [[nodiscard]] std::size_t early_names() const noexcept { return early_names_; }

private:
    static constexpr auto npos = std::string_view::npos;
    static constexpr std::string_view end_marker = "</tool_call>";
    static constexpr std::string_view function_marker = "<function=";
    std::size_t seen_ = 0, next_ = 0, frame_ = npos, function_ = 0, name_begin_ = npos;
    std::size_t completed_ = 0, early_names_ = 0;
    bool pending_ = false, finished_ = false;
    std::vector<Part> parts_;

    static std::size_t find(std::string_view text, std::string_view tag, std::size_t& from) {
        const auto pos = text.find(tag, from);
        if (pos == npos && text.size() >= tag.size()) from = std::max(from, text.size() - tag.size() + 1U);
        return pos;
    }
    void publish(std::string_view frame, const Json& tools, bool closed) {
        const auto parsed = parse_assistant_output(std::string(frame), false, tools);
        if (parsed.tool_calls.size()) add(parsed.tool_calls.as_array().front(), closed);
    }
    void add(const Json& call, bool closed) {
        Part part{completed_, std::nullopt, {}};
        if (!pending_) part.name = call.find("name")->as_string();
        if (closed) {
            part.arguments = call.find("arguments")->dump();
            ++completed_;
        } else ++early_names_;
        pending_ = !closed;
        parts_.push_back(std::move(part));
    }
};

}  // namespace strix::serve
