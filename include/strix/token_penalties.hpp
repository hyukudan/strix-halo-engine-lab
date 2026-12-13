#pragma once

#include <algorithm>
#include <cstddef>
#include <optional>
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

// A caller can supply unordered, repeated prompt IDs. Validate the entire union before changing a
// logit and visit only touched IDs. Retain the bitmap per worker, never per vocabulary per request.
struct Membership {
    std::vector<bool> seen;
    std::vector<std::uint32_t> ids;

    void start(std::size_t size) {
        for (auto id : ids) seen[id] = false;
        ids.clear();
        if (seen.size() < size) seen.resize(size);
    }
    void add(std::uint32_t id, std::size_t size) {
        if (id >= size) throw std::out_of_range("token penalty outside vocabulary");
        if (!seen[id]) {
            ids.push_back(id);
            seen[id] = true;
        }
    }
};
}  // namespace penalty_detail

// Applies the penalties to row[token]. Staged IDs are distinct and counts are additional occurrences.
inline void apply_token_penalties(std::span<float> row, const TokenPenalties& p,
                                  std::span<const std::uint32_t> prompt_ids, const TokenCounts& reply_counts,
                                  std::span<const penalty_detail::Counts> staged = {}) {
    if (p.repetition != 1.0) {
        thread_local penalty_detail::Membership members;
        members.start(row.size());
        for (const auto token : prompt_ids) members.add(token, row.size());
        for (const auto& entry : reply_counts) members.add(entry.first, row.size());
        for (const auto& entry : staged) members.add(entry.first, row.size());
        for (const auto token : members.ids) {
            auto& logit = row[token];
            logit = static_cast<float>(logit > 0 ? logit / p.repetition : logit * p.repetition);
        }
    }
    if (p.presence == 0.0 && p.frequency == 0.0) return;
    const auto subtract = [&](std::uint32_t token, std::uint64_t count) {
        if (token >= row.size()) throw std::out_of_range("token penalty outside vocabulary");
        auto& logit = row[token];
        logit -= static_cast<float>(p.presence);
        logit -= static_cast<float>(p.frequency * static_cast<double>(count));
    };
    for (const auto& [token, count] : reply_counts) {
        const auto extra = std::find_if(staged.begin(), staged.end(), [token](auto entry) { return entry.first == token; });
        subtract(token, count + (extra == staged.end() ? 0U : extra->second));
    }
    for (const auto& [token, count] : staged)
        if (!reply_counts.contains(token)) subtract(token, count);
}

// The history of one request for a serial owner: the prompt, then every accepted reply token in order. A neutral
// request keeps no history: the prompt is copied only when a penalty is active.
class TokenPenaltyHistory {
public:
    TokenPenaltyHistory() = default;
    TokenPenaltyHistory(const TokenPenalties& penalties, std::span<const std::uint32_t> prompt) : penalties_(penalties) {
        validate_token_penalties(penalties_);
        if (active()) reply_.emplace();
        if (penalties_.repetition != 1.0) {
            prompt_.assign(prompt.begin(), prompt.end());
            penalty_detail::deduplicate(prompt_);
        }
    }
    [[nodiscard]] bool active() const noexcept { return penalties_.active(); }
    [[nodiscard]] const TokenPenalties& penalties() const noexcept { return penalties_; }
    [[nodiscard]] const TokenCounts& reply_counts() const noexcept { return reply_ ? *reply_ : empty_reply_; }
    [[nodiscard]] std::uint64_t reply_tokens() const noexcept { return accepted_; }
    void apply(std::span<float> row) const {
        if (active()) apply_token_penalties(row, penalties_, prompt_, *reply_);
    }
    void accept(std::uint32_t token) {
        if (active()) ++(*reply_)[token];
        ++accepted_;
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
    std::vector<std::uint32_t> prompt_;
    // Some standard libraries allocate buckets and a sentinel even for an empty map.
    inline static const TokenCounts empty_reply_{};
    std::optional<TokenCounts> reply_;
    std::uint64_t accepted_ = 0;
};

}  // namespace strix
