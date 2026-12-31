#pragma once

#include "strix/spec/copy_ngram_proposer.hpp"

#include <array>
#include <bitset>
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::serve {

// Scheduler-owned, one history per physical slot. Reset before reassigning a
// request. Append committed prompt and target tokens, including the current
// decode token, exactly once. Target verification belongs to the decoder.
class MultislotNgramSpec {
    using History = spec::CopyNgramProposer;

public:
    using Token = History::Token;
    static constexpr std::size_t max_slots = 32;

    struct Lane {
        std::size_t slot{};
        std::size_t row{};  // packed current token, followed by draft if present
        std::optional<Token> draft{};

        [[nodiscard]] std::size_t verify_width() const noexcept { return draft ? 2 : 1; }
    };

    struct Batch {
        std::array<Lane, max_slots> lanes{};
        std::size_t count{};
        std::size_t verify_rows{};

        [[nodiscard]] std::size_t max_width() const noexcept {
            return count == 0 ? 0 : (verify_rows == count ? 1 : 2);
        }
    };

    MultislotNgramSpec(std::size_t slots, std::size_t capacity, std::size_t minimum = 3)
        : capacity_(capacity), minimum_(minimum) {
        if (!slots || slots > max_slots || minimum < 3 || minimum > 32 || capacity <= minimum)
            throw std::invalid_argument("invalid slot count or copy-ngram history dimensions");
        histories_.reserve(slots);
        for (std::size_t i = 0; i < slots; ++i) histories_.emplace_back(capacity);
    }

    void reset(std::size_t slot) { histories_.at(slot) = History(capacity_); }
    void append(std::size_t slot, Token token) { histories_.at(slot).append(token); }

    // Peek only. The caller can discard or replan any batch without rollback.
    [[nodiscard]] std::optional<Token> propose(std::size_t slot) {
        auto& history = histories_.at(slot);
        const auto draft = history.propose(1, minimum_);
        if (!draft.count) return std::nullopt;
        history.resolve(0);
        return draft.tokens[0];
    }

    // Preserve scheduler order even for sparse or compacted active sets.
    [[nodiscard]] Batch plan(std::span<const std::size_t> active) {
        Batch batch;
        std::bitset<max_slots> seen;
        for (const auto slot : active) {
            if (seen.test(slot)) throw std::invalid_argument("duplicate active slot");
            seen.set(slot);
            const Lane lane{slot, batch.verify_rows, propose(slot)};
            batch.lanes[batch.count++] = lane;
            batch.verify_rows += lane.verify_width();
        }
        return batch;
    }

private:
    std::size_t capacity_;
    std::size_t minimum_;
    std::vector<History> histories_;
};

} // namespace strix::serve
