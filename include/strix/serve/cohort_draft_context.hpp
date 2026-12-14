#pragma once

#include "strix/env_flags.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::serve {

[[nodiscard]] inline bool defer_wide_draft_context_enabled() {
    return envcfg::flag("STRIX_SERVE_DEFER_WIDE_DRAFT_CONTEXT", false, EnvFlagMatch::exact);
}

struct DraftContextPolicy {
    std::uint32_t max_live = 0;
    std::uint32_t rows_per_slot = 0;
    const char* reason = "off";

    // `sampled` is the pair's sampled-window capability, not a lane property. The tape defers only inside a greedy
    // one-row decode pass (a round with no score reader: every lane in it commits the target's greedy pick), and a
    // scored or verify pass settles each of its lanes' tapes before it runs, so a sampled lane never holds a deferred
    // row. The capability therefore admits the tape for its greedy lanes ("admitted-greedy-lanes") instead of
    // declining it for every lane.
    [[nodiscard]] static constexpr DraftContextPolicy resolve(
        std::uint32_t regime, bool pair, bool regime_drafts, bool sampled,
        std::uint32_t slots, std::uint64_t context, std::size_t row_bytes) noexcept {
        if (regime == 0U) return {};
        if (!pair) return {0U, 0U, "pair-required"};
        if (!regime_drafts) return {0U, 0U, "regime-drafter-required"};
        if (slots <= regime) return {0U, 0U, "slot-cap-within-draft-regime"};
        constexpr std::size_t budget = 32U * 1024U * 1024U;
        const auto rows = row_bytes == 0U ? 0U : std::min<std::uint64_t>(context, budget / row_bytes / slots);
        if (rows == 0U) return {0U, 0U, "draft-context-capacity"};
        return {regime, static_cast<std::uint32_t>(rows), sampled ? "admitted-greedy-lanes" : "admitted"};
    }

    [[nodiscard]] constexpr bool defers(std::size_t live) const noexcept {
        return rows_per_slot != 0U && live > max_live;
    }
};

inline void report_draft_context(DraftContextPolicy policy) {
    std::fprintf(stderr, "strix-draft-context/v1 max_live=%u rows_per_slot=%u reason=%s\n",
                 policy.max_live, policy.rows_per_slot, policy.reason);
}

// The binding gives each slot a bounded strip of hidden rows, on the same
// stream as the target and drafter. Keep successor tokens and the contiguous
// position interval here. A later proposal must settle that interval first.
class DraftContextTape {
public:
    DraftContextTape(std::uint32_t slots, DraftContextPolicy policy) : policy_(policy), slots_(slots) {
        for (auto& slot : slots_) slot.tokens.reserve(policy_.rows_per_slot);
    }

    ~DraftContextTape() { report(); }

    template<class Replay>
    bool begin(std::uint32_t live_lanes, std::span<const std::uint32_t> window, Replay replay) {
        const bool wider = policy_.defers(live_lanes);
        if (wider && std::ranges::all_of(window, [&](auto slot) {
                return slots_.at(slot).tokens.size() < policy_.rows_per_slot;
            })) return true;
        if (wider)
            std::fprintf(stderr, "strix-draft-context/v1 live=%u reason=deferred-context-full\n", live_lanes);
        for (const auto slot : window) settle(slot, replay);
        return false;
    }

    [[nodiscard]] bool pending(std::uint32_t slot) const { return !slots_.at(slot).tokens.empty(); }

    template<class Capture>
    void append(std::uint32_t slot, std::uint64_t position, std::uint32_t successor, Capture capture) {
        auto& lane = slots_.at(slot);
        if (lane.tokens.size() == policy_.rows_per_slot ||
            (!lane.tokens.empty() && lane.first + lane.tokens.size() != position))
            throw std::logic_error("deferred draft context: invalid capture frontier");
        capture(offset(slot) + lane.tokens.size());
        if (lane.tokens.empty()) lane.first = position;
        lane.tokens.push_back(successor);
        ++deferred_;
    }

    template<class Replay>
    void settle(std::uint32_t slot, Replay replay) {
        auto& lane = slots_.at(slot);
        if (lane.tokens.empty()) return;
        replay(slot, offset(slot), lane.first, std::span<const std::uint32_t>(lane.tokens));
        replayed_ += lane.tokens.size();
        lane.tokens.clear();
    }

    void drop(std::uint32_t slot) {
        auto& tokens = slots_.at(slot).tokens;
        dropped_ += tokens.size();
        tokens.clear();
    }

    void report() const {
        std::fprintf(stderr, "strix-draft-context/v1 deferred_rows=%llu reseed_rows=%llu discarded_rows=%llu\n",
                     static_cast<unsigned long long>(deferred_), static_cast<unsigned long long>(replayed_),
                     static_cast<unsigned long long>(dropped_));
    }

private:
    struct Slot {
        std::uint64_t first = 0;
        std::vector<std::uint32_t> tokens;
    };
    [[nodiscard]] std::size_t offset(std::uint32_t slot) const noexcept {
        return std::size_t{slot} * policy_.rows_per_slot;
    }

    DraftContextPolicy policy_;
    std::vector<Slot> slots_;
    std::uint64_t deferred_ = 0, replayed_ = 0, dropped_ = 0;
};

}  // namespace strix::serve
