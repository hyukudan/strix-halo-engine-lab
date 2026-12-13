#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strix {

// Token penalties of identity `logit-transform-v1`: one definition for the command lines and the HTTP request
// fields (presence_penalty, frequency_penalty, repetition_penalty). Applied in place to the FP32 logits of the row
// that selects the next token, before greedy selection or the sampling transform (temperature and filters):
//   1. repetition != 1: every token id seen in the prompt or the reply, once per id:
//        logit = logit > 0 ? logit / repetition : logit * repetition      (a negative logit moves further down)
//   2. every reply token id with count c >= 1:  logit -= presence;  logit -= frequency * c
// The neutral values (0, 0, 1) apply nothing: a caller that tests active() first keeps its unpenalized route and its
// bits. Repetition rounds its FP64 result to FP32. Presence and frequency * count are narrowed
// to FP32 before their separate FP32 subtractions.
struct TokenPenalties {
    double presence = 0.0, frequency = 0.0, repetition = 1.0;
    [[nodiscard]] constexpr bool active() const noexcept {
        return presence != 0.0 || frequency != 0.0 || repetition != 1.0;
    }
};

inline constexpr double kMaxTokenPenalty = 2.0;  // presence and frequency: [-2, 2]
inline constexpr double kMinRepetitionPenalty = 0.1, kMaxRepetitionPenalty = 10.0;

[[nodiscard]] constexpr bool token_additive_penalty_valid(double value) noexcept {
    return value >= -kMaxTokenPenalty && value <= kMaxTokenPenalty;  // false for NaN
}
[[nodiscard]] constexpr bool token_repetition_penalty_valid(double value) noexcept {
    return value >= kMinRepetitionPenalty && value <= kMaxRepetitionPenalty;
}
// Throws std::invalid_argument naming the first field outside its range.
inline void validate_token_penalties(const TokenPenalties& p) {
    if (!token_additive_penalty_valid(p.presence)) throw std::invalid_argument("presence penalty outside [-2, 2]");
    if (!token_additive_penalty_valid(p.frequency)) throw std::invalid_argument("frequency penalty outside [-2, 2]");
    if (!token_repetition_penalty_valid(p.repetition))
        throw std::invalid_argument("repetition penalty outside [0.1, 10]");
}

// Occurrences of each reply token id (ids that never occurred are absent).
using TokenCounts = std::unordered_map<std::uint32_t, std::uint64_t>;

namespace penalty_detail {
inline void deduplicate(std::vector<std::uint32_t>& ids) {
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
}

// One small overlay per speculative window. The committed map remains untouched until publication.
using Counts = std::pair<std::uint32_t, std::uint64_t>;
}  // namespace penalty_detail

// The prompt is immutable. Repetition visits each distinct prompt ID once,
// followed by the reply and staged IDs outside that set. IDs act on independent logits.
// Keep the original length for sampler positions, including repeated tokens.
// Staged IDs are distinct and their counts are occurrences in addition to the reply.
class TokenPenaltyPlan {
public:
    TokenPenaltyPlan() = default;
    TokenPenaltyPlan(TokenPenalties penalties, std::span<const std::uint32_t> prompt)
        : penalties_(penalties), prompt_size_(prompt.size()) {
        validate_token_penalties(penalties_);
        if (penalties_.repetition == 1.0) return;
        repeated_.assign(prompt.begin(), prompt.end());
        penalty_detail::deduplicate(repeated_);
    }
    [[nodiscard]] const TokenPenalties& penalties() const noexcept { return penalties_; }
    [[nodiscard]] std::size_t prompt_size() const noexcept { return prompt_size_; }

    void apply(std::span<float> row, const TokenCounts& reply,
               std::span<const penalty_detail::Counts> staged = {}) const {
        const auto& p = penalties_;
        if (p.repetition != 1.0) {
            // Validate the whole union before touching the first logit.
            if (!repeated_.empty() && repeated_.back() >= row.size())
                throw std::out_of_range("token penalty outside vocabulary");
            for (const auto& entry : reply)
                if (entry.first >= row.size()) throw std::out_of_range("token penalty outside vocabulary");
            for (const auto& entry : staged)
                if (entry.first >= row.size()) throw std::out_of_range("token penalty outside vocabulary");
            const auto repeat = [&](std::uint32_t id) {
                auto& v = row[id];
                v = static_cast<float>(v > 0 ? v / p.repetition : v * p.repetition);
            };
            for (const auto token : repeated_) repeat(token);
            for (const auto& entry : reply)
                if (!std::ranges::binary_search(repeated_, entry.first)) repeat(entry.first);
            for (const auto& entry : staged)
                if (!std::ranges::binary_search(repeated_, entry.first) && !reply.contains(entry.first))
                    repeat(entry.first);
        }
        if (p.presence == 0.0 && p.frequency == 0.0) return;
        const auto subtract = [&](std::uint32_t token, std::uint64_t count) {
            if (token >= row.size()) throw std::out_of_range("token penalty outside vocabulary");
            auto& logit = row[token];
            logit -= static_cast<float>(p.presence);
            logit -= static_cast<float>(p.frequency * static_cast<double>(count));
        };
        for (const auto& [token, count] : reply) {
            const auto extra =
                std::find_if(staged.begin(), staged.end(), [token](auto entry) { return entry.first == token; });
            subtract(token, count + (extra == staged.end() ? 0U : extra->second));
        }
        for (const auto& [token, count] : staged)
            if (!reply.contains(token)) subtract(token, count);
    }

private:
    TokenPenalties penalties_;
    std::size_t prompt_size_ = 0;
    std::vector<std::uint32_t> repeated_;
};

// One-shot callers. Repeated selection owns a single plan per request.
inline void apply_token_penalties(std::span<float> row, const TokenPenalties& p,
                                  std::span<const std::uint32_t> prompt_ids, const TokenCounts& reply_counts,
                                  std::span<const penalty_detail::Counts> staged = {}) {
    TokenPenaltyPlan(p, prompt_ids).apply(row, reply_counts, staged);
}

// A serial owner records accepted reply tokens only for an active penalty.
// Some standard libraries allocate buckets and a sentinel even for an empty map.
class TokenPenaltyHistory {
public:
    TokenPenaltyHistory() = default;
    TokenPenaltyHistory(const TokenPenalties& penalties, std::span<const std::uint32_t> prompt)
        : plan_(penalties, prompt) {
        if (active()) reply_.emplace();
    }
    [[nodiscard]] bool active() const noexcept { return penalties().active(); }
    [[nodiscard]] const TokenPenalties& penalties() const noexcept { return plan_.penalties(); }
    [[nodiscard]] const TokenCounts& reply_counts() const noexcept { return reply_ ? *reply_ : empty_reply_; }
    [[nodiscard]] std::uint64_t reply_tokens() const noexcept { return accepted_; }
    void apply(std::span<float> row) const {
        if (reply_) plan_.apply(row, *reply_);
    }
    void accept(std::uint32_t token) {
        if (reply_) ++(*reply_)[token];
        ++accepted_;
    }

private:
    TokenPenaltyPlan plan_;
    inline static const TokenCounts empty_reply_{};
    std::optional<TokenCounts> reply_;
    std::uint64_t accepted_ = 0;
};

}  // namespace strix
