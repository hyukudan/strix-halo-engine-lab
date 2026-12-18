#pragma once

#include "strix/session/slot_rows.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace strix::serve {

// Phases::committed_rows (optional, default false): the engine commits a decode window whole when it runs (its
// state has no deferred rows to drop). Such a slot serves target-only schedules
// (CohortConfig::max_draft 0): one decode row per step through Engine::forward_commit; a row the owner then drops
// (keep 0: its request ends) leaves the slot unusable until the next reset.
template <class Phases>
inline constexpr bool serial_slot_commits_rows = requires { requires Phases::committed_rows; };

// Expose one contiguous native state to PackedSlotCohort. The cohort owns
// scheduling and presents eager prompt pieces and staged decode windows.
template <class Engine, class Phases>
class SerialSlot {
    static constexpr bool kCommitted = serial_slot_commits_rows<Phases>;

public:
    SerialSlot(Engine& engine, Phases phases) : engine_(engine), phases_(phases) {}

    [[nodiscard]] std::uint32_t vocab() const { return engine_.vocab(); }

    // One resident draft cache follows this lane. Expose the committed / staged
    // hidden rows to the same draft observer that consumes packed forwards.
    [[nodiscard]] Engine& serial_engine() { return engine_; }
    [[nodiscard]] const typename Engine::Rows& slot_rows() const { return rows_; }

    void configure_slots(std::uint32_t slots) const {
        if (slots != 1U) throw std::invalid_argument("serial slot requires exactly one lane");
    }

    void reset_slot(std::uint32_t lane) {
        require_lane(lane);
        phases_.begin_prompt(engine_);
        phase_ = Phase::prompt;
        pending_ = 0;
        score_count_ = 0;
        dropped_ = false;
    }

    void release_slot(std::uint32_t lane) {
        require_lane(lane);
        if constexpr (kCommitted) {
            if (pending_) dropped_ = true;
        } else {
            if (pending_) engine_.commit(0);
        }
        phase_ = Phase::idle;
        pending_ = 0;
        score_count_ = 0;
    }

    void set_serial_score_demand(bool read) {
        if constexpr (requires { phases_.score_demand(engine_, read); }) phases_.score_demand(engine_, read);
    }

    void forward_slots(std::span<const session::SlotRows> groups, std::span<const std::uint32_t> tokens,
                       std::uint32_t eager, std::span<std::uint32_t> top) {
        if (groups.size() != 1U || groups.front().slot != 0U || groups.front().rows != tokens.size() ||
            tokens.empty() || top.size() != tokens.size() || eager > 1U)
            throw std::invalid_argument("invalid serial slot forward");
        if (phase_ == Phase::idle || pending_ || dropped_ || (eager && phase_ != Phase::prompt))
            throw std::logic_error("serial slot forward outside its phase");

        const auto count = groups.front().rows;
        using Logits = typename Engine::LogitRows;
        score_count_ = 0;
        if (eager) {
            rows_ = engine_.forward_prefill(tokens.data(), count, Logits::last);
            engine_.read_top(rows_, 1U, top.data() + count - 1U);
            first_score_ = count - 1U;
            score_count_ = 1U;
            return;
        }

        if (phase_ == Phase::prompt) {
            phases_.begin_decode(engine_);
            phase_ = Phase::decode;
        }
        if constexpr (kCommitted) {
            if (count != 1U) throw std::invalid_argument("a committed serial slot decodes one row per step");
            rows_ = engine_.forward_commit(tokens.data(), count, Logits::last);
        } else {
            rows_ = engine_.forward_rows(tokens.data(), count, Logits::all);
        }
        pending_ = count;
        engine_.read_top(rows_, count, top.data());
        phases_.finish_decode();
        first_score_ = 0;
        score_count_ = count;
    }

    void commit_slots(std::span<const std::uint32_t> keep) {
        if (keep.size() != 1U || pending_ == 0U || keep.front() > pending_)
            throw std::invalid_argument("invalid serial slot commit");
        if constexpr (kCommitted) {
            dropped_ = keep.front() != pending_;  // the engine already holds the row
        } else {
            engine_.commit(keep.front());
        }
        pending_ = 0;
        score_count_ = 0;
    }

    void read_slot_logits(std::uint32_t row, std::span<float> out) const {
        if (row < first_score_ || row - first_score_ >= score_count_ || out.size() != vocab())
            throw std::invalid_argument("serial slot score row is unavailable");
        auto source = rows_;
        if (!source.logits) {
            if constexpr (requires { phases_.recover_scores(engine_, source, score_count_); })
                phases_.recover_scores(engine_, source, score_count_);
            if (!source.logits) throw std::invalid_argument("serial slot score row is unavailable");
        }
        source.logits += std::size_t{row - first_score_} * vocab();
        engine_.read_logits(source, 1U, out.data());
    }

private:
    static void require_lane(std::uint32_t lane) {
        if (lane != 0U) throw std::out_of_range("invalid serial slot lane");
    }

    enum class Phase { idle, prompt, decode };
    Engine& engine_;
    Phases phases_;
    typename Engine::Rows rows_{};
    Phase phase_ = Phase::idle;
    std::uint32_t pending_ = 0;
    std::uint32_t first_score_ = 0;
    std::uint32_t score_count_ = 0;
    bool dropped_ = false;  // committed rows only: the engine holds a row its owner dropped
};

}  // namespace strix::serve
