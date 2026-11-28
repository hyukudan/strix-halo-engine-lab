#pragma once

#include "strix/serve/cohort_decode.hpp"
#include "strix/session/slot_rows.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

namespace strix::serve {

// Binds a rectangular or ragged slot engine to the shared scheduler. A forward
// appends the leading prompt groups and stages the remaining groups until commit.
// The engine owns all state and supplies the scores in packed row order.
template <class Engine>
class PackedSlotCohort final : public CohortBackend {
public:
    PackedSlotCohort(Engine& engine, std::uint32_t slots, std::uint32_t row_limit, std::uint32_t context)
        : engine_(engine), slots_(slots), row_limit_(row_limit), context_(context),
          starts_(slots, kAbsent), widths_(slots), picks_(row_limit), logits_(engine.vocab()) {
        if (slots == 0 || slots > row_limit || context == 0)
            throw std::invalid_argument("invalid packed cohort geometry");
        groups_.reserve(slots);
        ids_.reserve(row_limit);
        engine_.configure_slots(slots);
    }

    [[nodiscard]] std::uint32_t lanes() const override { return slots_; }
    [[nodiscard]] std::uint32_t rows_per_forward() const override { return row_limit_; }
    [[nodiscard]] std::uint32_t max_batch_verify_rows() const override { return row_limit_; }
    [[nodiscard]] std::uint32_t max_positions() const override { return context_; }
    [[nodiscard]] bool prefill_emits_first() const override { return true; }
    [[nodiscard]] bool supports_final_logits() const override { return true; }
    [[nodiscard]] bool reads_window_rows() const override { return true; }
    [[nodiscard]] ForwardPromptRows forward_prompt_rows() const override {
        return {row_limit_, 0, 0, context_};
    }
    [[nodiscard]] PrefillGroupCapacity prompt_group_capacity() const override {
        return {.members = slots_, .rows = row_limit_, .member_rows = row_limit_,
                .windows = slots_, .local_rows = row_limit_, .window_rows = row_limit_};
    }

    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        const CohortPrompt prompt{lane, tokens, first};
        prefill_group(std::span(&prompt, 1));
    }

    void prefill_group(std::span<const CohortPrompt> prompts) override {
        verify_with_prompts(prompts, {}, {}, {});
    }

    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        verify_with_prompts({}, groups, tokens, top);
    }

    void verify_with_prompts(std::span<const CohortPrompt> prompts, std::span<const CohortGroup> groups,
                             std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top) override {
        groups_.clear();
        ids_.clear();
        packed_rows_ = 0;
        std::ranges::fill(starts_, kAbsent);
        for (const auto& prompt : prompts) {
            if (prompt.tokens.size() > row_limit_)
                throw std::invalid_argument("packed cohort prompt exceeds the forward");
            append(prompt.lane, static_cast<std::uint32_t>(prompt.tokens.size()));
            ids_.insert(ids_.end(), prompt.tokens.begin(), prompt.tokens.end());
        }
        const auto prompt_rows = ids_.size();
        std::size_t decode_rows = 0;
        for (const auto& group : groups) {
            append(group.lane, group.rows);
            decode_rows += group.rows;
        }
        if (decode_rows != tokens.size() || tokens.size() != top.size() || groups_.empty())
            throw std::invalid_argument("packed cohort tokens do not match the groups");
        ids_.insert(ids_.end(), tokens.begin(), tokens.end());
        for (const auto& prompt : prompts)
            if (prompt.first) engine_.reset_slot(prompt.lane);
        engine_.forward_slots(groups_, ids_, static_cast<std::uint32_t>(prompts.size()),
                              std::span(picks_).first(ids_.size()));
        std::ranges::copy(std::span(picks_).subspan(prompt_rows, decode_rows), top.begin());
    }

    std::uint32_t prefill_top(std::uint32_t lane) override {
        return picks_[row(lane, widths_.at(lane) - 1U)];
    }
    std::span<const float> read_final_logits(std::uint32_t lane) override {
        return read_row_logits(lane, widths_.at(lane) - 1U);
    }
    std::span<const float> read_row_logits(std::uint32_t lane, std::uint32_t offset) override {
        engine_.read_slot_logits(row(lane, offset), logits_);
        return logits_;
    }

    void commit(std::span<const std::uint32_t> keep) override { engine_.commit_slots(keep); }
    void release(std::uint32_t lane) override {
        starts_.at(lane) = kAbsent;
        engine_.release_slot(lane);
    }

private:
    static constexpr auto kAbsent = std::numeric_limits<std::uint32_t>::max();
    Engine& engine_;
    std::uint32_t slots_, row_limit_, context_;
    std::vector<std::uint32_t> starts_, widths_, picks_, ids_;
    std::vector<float> logits_;
    std::vector<session::SlotRows> groups_;
    std::uint32_t packed_rows_ = 0;

    void append(std::uint32_t lane, std::uint32_t rows) {
        if (lane >= slots_ || starts_[lane] != kAbsent || rows == 0 || rows > row_limit_ - packed_rows_)
            throw std::invalid_argument("invalid packed cohort group");
        starts_[lane] = packed_rows_;
        widths_[lane] = rows;
        packed_rows_ += rows;
        groups_.push_back({lane, rows});
    }

    [[nodiscard]] std::uint32_t row(std::uint32_t lane, std::uint32_t offset) const {
        const auto start = starts_.at(lane);
        if (start == kAbsent || offset >= widths_[lane])
            throw std::logic_error("packed cohort score row is unavailable");
        return start + offset;
    }
};

}  // namespace strix::serve
