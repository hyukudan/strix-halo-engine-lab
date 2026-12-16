#pragma once

#include "strix/serve/bpe_tokenizer.hpp"
#include "strix/serve/engine.hpp"
#include "strix/serve/reasoning_effort.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace strix::serve {

// The end-thinking marker a thinking budget forces as one control (or user-defined) token that is not a
// stop token. One predicate for the API's policy check and for every engine that advertises thinking budgets
// (`Tokenizer`: BpeTokenizer or the API's tokenizer view: find / vocab_size / token_bytes / type).
template <class Tokenizer>
[[nodiscard]] bool thinking_closure_usable(const Tokenizer& tokenizer, std::span<const std::uint32_t> stops,
                                            std::string_view marker = "</think>") {
    const auto id = tokenizer.find(marker);
    return id < tokenizer.vocab_size() && tokenizer.token_bytes(id) == marker &&
        (tokenizer.type(id) == BpeTokenizer::TokenType::control || tokenizer.type(id) == BpeTokenizer::TokenType::user_defined) &&
        std::find(stops.begin(), stops.end(), id) == stops.end();
}

template<class Tokenizer>
inline std::vector<std::uint32_t> thinking_closure(const Tokenizer& tokenizer, std::uint32_t end,
                                                   std::string_view suffix) {
    std::vector<std::uint32_t> ids{end};
    if (!suffix.empty()) {
        const auto tokens = tokenizer.encode(suffix, false);
        ids.insert(ids.end(), tokens.begin(), tokens.end());
    }
    return ids;
}

// The same reasoning frontier for a constrained answer and an ordinary cohort answer. Each
// selection transaction advances its own copy until the target commits the selected prefix.
struct ThinkingState {
    bool reasoning = false;
    bool terminal = false;
    std::uint32_t reasoning_tokens = 0;
    std::vector<std::uint32_t> forced_ids{};

    [[nodiscard]] std::optional<std::uint32_t> forced_token(const ConstraintSpec& spec) const {
        if (!reasoning || !spec.thinking || reasoning_tokens < spec.thinking->reasoning_limit) return std::nullopt;
        return spec.thinking->closure_ids.at(forced_ids.size());
    }

    void advance(const ConstraintSpec& spec, std::uint32_t id, bool forced) {
        if (std::ranges::find(spec.eos_ids, id) != spec.eos_ids.end()) terminal = true;
        else if (reasoning) {
            if (forced) {
                forced_ids.push_back(id);
                if (forced_ids.size() == spec.thinking->closure_ids.size()) reasoning = false;
            } else if (spec.end_thinking_id == id) reasoning = false;
            else ++reasoning_tokens;
        }
    }

    void describe(ConstraintVerdict& v, std::string_view finish, bool answer_complete) const {
        v.reasoning_tokens = reasoning_tokens;
        v.forced_ids = forced_ids;
        v.closure = forced_ids.empty() ? "natural" : "forced";
        v.phase = reasoning ? "reasoning" : "answer";
        v.accepting = !reasoning && answer_complete;
        v.status = "incomplete";
        if (finish == "constraint_failure" || finish == "execution_failure") { v.status = "failed"; v.reason = finish; }
        else if (finish == "cancelled" || finish == "context") v.reason = finish;
        else if (terminal && reasoning) v.reason = "reasoning_eos";
        else if (terminal && v.accepting) v.status = "complete";
        else v.reason = "max_output_tokens";
    }
};

}  // namespace strix::serve
