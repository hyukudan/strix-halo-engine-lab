#pragma once

#include "strix/spec/lookup/copy_views.hpp"

namespace strix::lookup {

struct UncoupledCopyConfig {
    std::uint32_t min_match = 4;
    std::uint32_t max_len = 15;
    std::uint32_t capacity = IndexConfig{}.capacity;
    std::uint32_t short_max_len = max_draft;
};

struct UncoupledCopyProposal {
    std::array<std::uint32_t, 15> tokens{};
    std::uint32_t count = 0;
    std::uint32_t matched = 0;
    bool skip_drafter = false;
};

// One stream. The shared hashed ring probes through the 3-gram level even
// for long prompts. Only exact backward extension can qualify a short key.
// As in HistoryCopyLedger, pending is outside committed history.
class UncoupledCopy {
public:
    explicit UncoupledCopy(UncoupledCopyConfig config = {}) : config_(config) {
        if (config.min_match < 3 || config.min_match > 16 || config.capacity < history_copy_capacity)
            throw std::invalid_argument("copy requires min_match 3..16 and capacity >= 2048");
        history_ = make_ngram_index({config.capacity, 16});
    }

    // Prompt or externally verified tokens, excluding the next pending token.
    void append(std::span<const std::uint32_t> input) {
        if (active_) throw std::logic_error("copy verification outstanding");
        for (auto token : input) history_->append(token);
    }

    [[nodiscard]] const Index& history() const noexcept { return *history_; }
    [[nodiscard]] const HistoryCopyStats& stats() const noexcept { return stats_; }

    // Room excludes the pending row. A hit replaces the neural draft entirely.
    // On a miss the caller owns the ordinary cycle and appends its result.
    [[nodiscard]] UncoupledCopyProposal propose(std::uint32_t pending, std::uint32_t room,
                                               std::span<const std::uint32_t> stops = {},
                                               const CopyViews* views = nullptr) {
        if (active_) throw std::logic_error("copy verification outstanding");
        room = std::min(room, config_.max_len);
        if (!room) {
            ++stats_.no_room;
            return {};
        }
        ++stats_.probes;
        const auto match = history_->longest(std::span(&pending, 1), 3, 0);
        UncoupledCopyProposal out;
        if (views && match.length < 16 && history_->tokens() - history_->oldest() >= 3) {
            const auto end = history_->tokens();
            const std::array key{history_->at(end - 3), history_->at(end - 2), history_->at(end - 1), pending};
            const auto chain = views->propose(key, std::min(room, 15U));
            if (chain.count) {
                out.matched = 4;
                out.count = chain.count;
                std::copy_n(chain.tokens, chain.count, out.tokens.begin());
            }
        }
        if (!out.count) {
            if (match.length < config_.min_match) return {};

            // Keep the entire source and its continuation before the query.
            if (match.distance <= match.length) return {};
            room = std::min(room, match.length >= 16 ? 15U : std::min(max_draft, config_.short_max_len));
            const auto limit = std::min<std::uint64_t>(room, match.distance - match.length);
            out.matched = match.length;
            out.count = static_cast<std::uint32_t>(history_->continuation(
                match.source_end, {}, std::span(out.tokens).first(static_cast<std::size_t>(limit))));
        }
        for (std::uint32_t i = 0; i < out.count; ++i) {
            if (std::find(stops.begin(), stops.end(), out.tokens[i]) != stops.end()) {
                out.count = i + 1;
                break;
            }
        }
        if (!out.count) return {};
        out.skip_drafter = true;
        pending_ = pending;
        draft_ = out;
        active_ = true;
        ++stats_.hits;
        stats_.proposed += out.count;
        return out;
    }

    // The correction (bonus on full acceptance) becomes the next pending
    // token. Never append it here or append the rejected suffix.
    [[nodiscard]] std::uint32_t commit(std::uint32_t accepted, std::uint32_t correction) {
        if (!active_ || accepted > draft_.count) throw std::logic_error("invalid copy commit");
        history_->append(pending_);
        for (std::uint32_t i = 0; i < accepted; ++i) history_->append(draft_.tokens[i]);
        stats_.verified += std::min(accepted + 1U, draft_.count);
        stats_.accepted += accepted;
        active_ = false;
        return correction;
    }

    void rollback() noexcept {
        if (active_) ++stats_.cancelled;
        active_ = false;
    }

private:
    UncoupledCopyConfig config_;
    std::unique_ptr<Index> history_;
    HistoryCopyStats stats_;
    UncoupledCopyProposal draft_;
    std::uint32_t pending_ = 0;
    bool active_ = false;
};

} // namespace strix::lookup
