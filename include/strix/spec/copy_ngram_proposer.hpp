#pragma once

#include "strix/spec/draft_shortlist.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::spec {

// Single-session history, including the latest target token. Absolute end
// positions distinguish stale index links from reused physical ring slots.
class CopyNgramProposer {
public:
    using Token = std::uint32_t;
    struct Draft {
        std::array<Token, 4> tokens{};
        std::size_t count{};
        std::size_t match{};
        std::size_t distance{};
    };

    explicit CopyNgramProposer(std::size_t capacity) : ring_(capacity), heads_(capacity) {
        if (capacity < 4) throw std::invalid_argument("copy history needs at least four slots");
    }

    [[nodiscard]] std::size_t cursor() const noexcept { return end_; }

    void append(Token token) {
        if (pending_.count) throw std::logic_error("resolve the draft before appending");
        if (end_ == std::numeric_limits<std::size_t>::max()) throw std::overflow_error("copy cursor exhausted");
        Slot& slot = ring_[end_ % ring_.size()];
        slot.token = token;
        ++end_;
        if (end_ >= 3) {
            auto& head = heads_[bucket(end_)];
            slot.previous = head;
            head = end_;
        }
    }

    // Stage without touching the ring. Hash collisions only add comparisons.
    // Prefer the nearest occurrence on ties. A short period can repeat within K.
    [[nodiscard]] Draft propose(std::size_t k, std::size_t minimum = 3) {
        if (pending_.count) throw std::logic_error("unresolved copy draft");
        if (k == 0 || k > 4 || minimum < 3 || minimum > 32)
            throw std::invalid_argument("expected K in [1,4] and suffix in [3,32]");
        const auto retained = end_ < ring_.size() ? end_ : ring_.size();
        if (retained <= minimum) return {};
        const auto first = end_ - retained;
        Draft best;
        for (auto pos = at(end_ - 1).previous; pos >= first + minimum; pos = at(pos - 1).previous) {
            std::size_t length = 0;
            while (length < 32 && length < pos - first &&
                   at(pos - length - 1).token == at(end_ - length - 1).token)
                ++length;
            if (length >= minimum && length > best.match) {
                best.match = length;
                best.distance = end_ - pos;
                if (length == 32) break;
            }
        }
        if (best.match) {
            best.count = k;
            for (std::size_t i = 0; i < k; ++i)
                best.tokens[i] = at(end_ - best.distance + i % best.distance).token;
        }
        pending_ = best;
        return best;
    }

    // resolve(0) cancels. Append any target correction separately.
    void resolve(std::size_t accepted) {
        if (accepted > pending_.count) throw std::out_of_range("invalid accepted prefix");
        if (accepted > std::numeric_limits<std::size_t>::max() - end_)
            throw std::overflow_error("copy cursor exhausted");
        pending_.count = 0;
        for (std::size_t i = 0; i < accepted; ++i) append(pending_.tokens[i]);
    }

private:
    struct Slot {
        Token token{};
        std::size_t previous{};
    };
    [[nodiscard]] const Slot& at(std::size_t index) const noexcept { return ring_[index % ring_.size()]; }
    [[nodiscard]] std::size_t bucket(std::size_t end) const noexcept {
        std::size_t h = 0;
        for (auto i = end - 3; i < end; ++i) h = h * 16777619U + at(i).token;
        return h % heads_.size();
    }

    std::vector<Slot> ring_;
    std::vector<std::size_t> heads_;
    std::size_t end_{};
    Draft pending_{};
};

// Take one distinct id per ranked chunk per round, skipping duplicates.
// The budget is an upper bound when the union contains fewer distinct ids.
[[nodiscard]] inline DraftShortlist merge_interleaved_shortlist(
    std::span<const std::span<const std::uint32_t>> chunks, std::size_t vocab, std::size_t budget) {
    if (!budget || budget > vocab || vocab > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
        throw std::invalid_argument("invalid shortlist dimensions");
    std::vector<bool> seen(vocab);
    std::vector<std::size_t> next(chunks.size());
    std::vector<std::uint32_t> ids;
    ids.reserve(budget);
    while (ids.size() < budget) {
        const auto before = ids.size();
        for (std::size_t i = 0; i < chunks.size() && ids.size() < budget; ++i) {
            while (next[i] < chunks[i].size()) {
                const auto id = chunks[i][next[i]++];
                if (id >= vocab) throw std::out_of_range("chunk id outside vocabulary");
                if (seen[id]) continue;
                seen[id] = true;
                ids.push_back(id);
                break;
            }
        }
        if (ids.size() == before) break;
    }
    return build_draft_shortlist_from_ranked_ids(ids, vocab);
}

} // namespace strix::spec
