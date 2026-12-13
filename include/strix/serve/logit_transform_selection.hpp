#pragma once

#include "strix/serve/engine.hpp"
#include "strix/serve/greedy_row_selection.hpp"
#include "strix/serve/json_constraint.hpp"
#include "strix/serve/thinking_budget.hpp"
#include "strix/spec/verify/mtp_selection_transaction.hpp"
#include "strix/token_sampling.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::serve {

// Apply logit-transform-v1 to a final logits row in place before selection: the shared token penalties
// (strix/token_penalties.hpp: repetition over prompt and reply ids, presence and frequency over the reply), then
// logit_bias. Throws ConstraintError when the transformed row is not finite.
inline void apply_logit_transform(std::span<float> row, const LogitTransform& t,
                                  std::span<const std::uint32_t> prompt_ids, const TokenCounts& reply_counts,
                                  std::span<const penalty_detail::Counts> staged = {}) {
    apply_token_penalties(row, t.penalties(), prompt_ids, reply_counts, staged);
    for (const auto& [token, bias] : t.bias) {
        if (token >= row.size()) throw std::out_of_range("logit transform token outside vocabulary");
        row[token] += static_cast<float>(bias);
    }
    for (const auto value : row)
        if (!std::isfinite(value)) throw ConstraintError("nonfinite transformed logits");
}

// Host row selection for a logit transform and/or a thinking budget. An unforced row selects the lowest-id
// maximum at temperature 0 or uses the request's sampler at the absolute token position. A forced closure
// advances that position and the penalty history without drawing from the sampler.
// Rows selected since reset() see the ids selected before them; nothing is committed until the sealed receipt is
// published, so a discarded attempt leaves the reply counts and the sampler's statistics as they were. Publication
// runs after the backend commit and never allocates (seal() stages it), so it cannot fail or publish part of a window.
class LogitTransformSelection final : public MtpSelectionTransaction {
public:
    LogitTransformSelection(LogitTransform transform, std::vector<std::uint32_t> prompt,
                            std::shared_ptr<TokenSampler> sampler = {})
        : transform_(std::move(transform)), prompt_size_(prompt.size()), sampler_(std::move(sampler)),
          state_(std::make_shared<State>()) {
        validate_token_penalties(transform_.penalties());
        if (transform_.repetition != 1.0) {
            prompt_ = std::move(prompt);
            penalty_detail::deduplicate(prompt_);
        }
    }

    // Thinking-only requests do not copy the prompt into their ConstraintSpec. Their draws still
    // start at the full prompt length, including any expanded media rows.
    LogitTransformSelection(const std::shared_ptr<const ConstraintSpec>& spec, std::size_t prompt_size,
                            std::shared_ptr<TokenSampler> sampler)
        : LogitTransformSelection(spec->transform, spec->prompt_ids, std::move(sampler)) {
        if (spec->prompt_ids.empty()) prompt_size_ = prompt_size;
        if (spec->thinking) {
            thinking_ = spec;
            state_->thinking.reasoning = spec->starts_in_reasoning;
        }
    }

    void reset() override { discard(); }
    void discard() noexcept override { staged_.clear(); trial_live_ = false; }

    std::uint32_t select(std::span<const float> row) override try {
        if (transform_.active()) {
            row_.assign(row.begin(), row.end());
            // Fold only the window's earlier decisions, without cloning the committed reply.
            overlay_.clear();
            if (transform_.penalties().active()) {
                for (const auto& pick : staged_) {
                    const auto id = pick.decision.token;
                    const auto it = std::find_if(overlay_.begin(), overlay_.end(), [&](auto entry) { return entry.first == id; });
                    if (it == overlay_.end()) overlay_.emplace_back(id, 1U);
                    else ++it->second;
                }
            }
            apply_logit_transform(row_, transform_, prompt_, state_->reply, overlay_);
            row = row_;
        }
        std::optional<std::uint32_t> forced;
        if (thinking_) {
            if (!trial_live_) { trial_ = state_->thinking; trial_live_ = true; }
            if (trial_.terminal) throw MtpSelectionError("selection after constraint termination");
            forced = trial_.forced_token(*thinking_);
        }
        TokenDecision decision;
        if (forced) {
            if (*forced >= row.size()) throw MtpSelectionError("thinking closure token outside vocabulary");
            if (!transform_.active())
                for (const auto value : row) if (!std::isfinite(value)) throw MtpSelectionError("nonfinite target logits");
            decision.token = *forced;
        } else if (sampler_) {
            const auto position = prompt_size_ + state_->selected + staged_.size();
            decision = sampler_->decide_uncounted(row, position, nullptr);
        } else {
            decision.token = select_greedy_row(static_cast<std::uint32_t>(row.size()), row);
        }
        if (thinking_) trial_.advance(*thinking_, decision.token, forced.has_value());
        staged_.push_back({decision, forced.has_value()});
        return decision.token;
    } catch (const MtpSelectionError&) {
        throw;
    } catch (const std::exception& error) {
        // A policy refusal of this request (an id outside the row, a non-finite transformed row): never fatal to the owner.
        throw MtpSelectionError(error.what());
    }

    // Stage directly in the receipt. Moving a vector during seal can allocate
    // an iterator proxy in a noexcept constructor on checked STL builds.
    // Finish all fallible work before the backend commit, then transfer just
    // the owning pointer. Only the newest sealed receipt may publish.
    std::unique_ptr<MtpSelectionReceipt> seal() override try {
        return std::make_unique<Receipt>(state_, sampler_, std::exchange(staged_, {}), std::move(trial_),
                                         std::exchange(trial_live_, false));
    } catch (const std::bad_alloc&) {
        discard();
        throw MtpSelectionError("logit transform selection: no host memory to seal the window");
    }

    [[nodiscard]] bool sampled() const noexcept override { return sampler_ != nullptr; }
    [[nodiscard]] std::uint64_t selected() const noexcept { return state_->selected; }
    [[nodiscard]] const TokenCounts& reply_counts() const noexcept { return state_->reply; }

    // The terminal verdict of the request (`finish`: the request's finish reason; `failed`: it ended with an error).
    [[nodiscard]] ConstraintVerdict verdict(std::string_view finish, bool failed, bool drafted = false) const {
        ConstraintVerdict v;
        v.execution = drafted ? "mtp-host" : "serial-host";
        v.profile_rows = state_->selected;
        if (thinking_) {
            state_->thinking.describe(v, failed ? "execution_failure" : finish, true);
            return v;
        }
        v.accepting = true;
        if (failed) {
            v.status = "failed";
            v.reason = "execution_failure";
        } else if (finish == "stop") {
            v.status = "complete";
        } else {
            v.status = "incomplete";
            v.reason = finish == "cancelled" || finish == "context" ? finish : "max_output_tokens";
        }
        return v;
    }

private:
    struct State {
        TokenCounts reply;
        ThinkingState thinking;
        std::uint64_t selected = 0;
        std::uint64_t sealed = 0;  // receipts sealed so far: the newest is the only one that may publish
    };
    struct Pick {
        TokenDecision decision;
        bool forced_control;
    };
    class Receipt final : public MtpSelectionReceipt {
    public:
        Receipt(std::shared_ptr<State> state, std::shared_ptr<TokenSampler> sampler)
            : state_(std::move(state)), sampler_(std::move(sampler)) {}
        std::vector<TokenDecision>& rows() noexcept { return rows_; }
        // Stages the publication: a pointer to the count of every row whose token the reply already holds, a
        // detached node for every new token, and the reply's buckets grown for them (unobservable when the receipt
        // is dropped: no entry is added). May throw std::bad_alloc; it changes nothing the selection reads.
        Receipt(std::shared_ptr<State> state, std::shared_ptr<TokenSampler> sampler, std::vector<Pick> rows,
                ThinkingState thinking, bool has_thinking)
            : state_(std::move(state)), sampler_(std::move(sampler)), rows_(std::move(rows)), thinking_(std::move(thinking)),
              has_thinking_(has_thinking) {
            known_.reserve(rows_.size());
            for (const auto& pick : rows_) {
                const auto id = pick.decision.token;
                if (const auto held = state_->reply.find(id); held != state_->reply.end())
                    known_.push_back(&held->second);  // element addresses survive a rehash
                else
                    ++fresh_[id];
            }
            if (!fresh_.empty()) state_->reply.reserve(state_->reply.size() + fresh_.size());
            epoch_ = ++state_->sealed;
        }
        // Only the latest seal owns the reserved capacity. Replaying a receipt or publishing a superseded
        // attempt must be a no-op, including when no memory is available for an exception.
        void publish() noexcept override {
            if (published_ || epoch_ != state_->sealed) return;
            published_ = true;
            for (auto* count : known_) ++*count;
            state_->reply.merge(fresh_);  // splices the staged nodes into the reserved buckets
            state_->selected += rows_.size();
            if (has_thinking_) state_->thinking = std::move(thinking_);
            if (sampler_)
                for (const auto& pick : rows_) if (!pick.forced_control) sampler_->count(pick.decision);
        }
        [[nodiscard]] std::size_t size() const noexcept override { return rows_.size(); }

    private:
        std::shared_ptr<State> state_;
        std::shared_ptr<TokenSampler> sampler_;
        std::vector<Pick> rows_;
        // A plain state + flag (not std::optional): GCC 15 flags an optional<ThinkingState> as maybe-uninitialized.
        ThinkingState thinking_;
        bool has_thinking_;
        std::vector<std::uint64_t*> known_;  // one per row whose token the reply held at seal
        TokenCounts fresh_;                  // the window's counts of tokens new to the reply
        std::uint64_t epoch_ = 0;
        bool published_ = false;
    };
    static_assert(noexcept(std::declval<Receipt&>().publish()));

    Receipt& pending() {
        if (!pending_) pending_ = std::make_unique<Receipt>(state_, sampler_);
        return *pending_;
    }

    LogitTransform transform_;
    std::size_t prompt_size_;  // absolute draw positions include every original prompt ID
    std::vector<std::uint32_t> prompt_;
    std::vector<penalty_detail::Counts> overlay_;
    std::shared_ptr<TokenSampler> sampler_;
    std::shared_ptr<State> state_;
    std::shared_ptr<const ConstraintSpec> thinking_;
    ThinkingState trial_;      // the window's reasoning frontier, live since the first select() after reset()
    bool trial_live_ = false;  // a flag, not std::optional: GCC 15 -O2 flags optional<ThinkingState> maybe-uninitialized
    std::vector<Pick> staged_;
    std::vector<float> row_;
};

}  // namespace strix::serve
