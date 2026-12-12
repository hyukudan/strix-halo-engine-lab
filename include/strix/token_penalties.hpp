#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace strix {

// Token penalties of identity `logit-transform-v1`: one definition for the command lines and the HTTP request
// fields (presence_penalty, frequency_penalty, repetition_penalty). Applied in place to the FP32 logits of the row
// that selects the next token, before greedy selection or the sampling transform (temperature and filters):
//   1. repetition != 1: every token id seen in the prompt or the reply, once per id:
//        logit = logit > 0 ? logit / repetition : logit * repetition      (a negative logit moves further down)
//   2. every reply token id with count c >= 1:  logit -= presence;  logit -= frequency * c
// The neutral values (0, 0, 1) apply nothing: a caller that tests active() first keeps its unpenalized route and its
// bits. The arithmetic is FP64 per operation, rounded to FP32 after each step.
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

// Applies the penalties to `row` (entry i = token id i). Throws std::out_of_range for an id outside the row.
inline void apply_token_penalties(std::span<float> row, const TokenPenalties& p,
                                  std::span<const std::uint32_t> prompt_ids, const TokenCounts& reply_counts) {
    if (p.repetition != 1.0) {
        std::vector<bool> seen(row.size(), false);
        for (const auto token : prompt_ids) seen.at(token) = true;
        for (const auto& entry : reply_counts) seen.at(entry.first) = true;
        for (std::size_t i = 0; i < row.size(); ++i)
            if (seen[i]) row[i] = static_cast<float>(row[i] > 0 ? row[i] / p.repetition : row[i] * p.repetition);
    }
    if (p.presence == 0.0 && p.frequency == 0.0) return;
    for (const auto& [token, count] : reply_counts) {
        if (token >= row.size()) throw std::out_of_range("token penalty outside vocabulary");
        auto& logit = row[token];
        logit -= static_cast<float>(p.presence);
        logit -= static_cast<float>(p.frequency * static_cast<double>(count));
    }
}

// The history of one request for a serial owner: the prompt, then every accepted reply token in order. A neutral
// request keeps no history: the prompt is copied only when a penalty is active.
class TokenPenaltyHistory {
public:
    TokenPenaltyHistory() = default;
    TokenPenaltyHistory(const TokenPenalties& penalties, std::span<const std::uint32_t> prompt) : penalties_(penalties) {
        validate_token_penalties(penalties_);
        if (penalties_.active()) history_.emplace().prompt.assign(prompt.begin(), prompt.end());
    }
    [[nodiscard]] bool active() const noexcept { return penalties_.active(); }
    [[nodiscard]] const TokenPenalties& penalties() const noexcept { return penalties_; }
    [[nodiscard]] const TokenCounts& reply_counts() const noexcept { return history_ ? history_->reply : empty_reply_; }
    [[nodiscard]] std::uint64_t reply_tokens() const noexcept { return accepted_; }
    void apply(std::span<float> row) const {
        if (history_) apply_token_penalties(row, penalties_, history_->prompt, history_->reply);
    }
    void accept(std::uint32_t token) {
        ++accepted_;
        if (history_) ++history_->reply[token];
    }

private:
    // Even an empty unordered_map can allocate on construction. Keep neutral
    // requests allocation-free and share the read-only empty view.
    struct History {
        std::vector<std::uint32_t> prompt;
        TokenCounts reply;
    };
    inline static const TokenCounts empty_reply_{};
    TokenPenalties penalties_{};
    std::optional<History> history_;
    std::uint64_t accepted_ = 0;
};

}  // namespace strix
