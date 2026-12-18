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

// Apply logit-transform-v1 before selection. Repetition and the two
// additive penalties precede the ordered bias entries. Reject nonfinite rows.
inline void apply_indexed_logit_transform(std::span<float> row, const TokenPenaltyPlan& plan,
                                          std::span<const std::pair<std::uint32_t, double>> bias,
                                          const TokenCounts& reply_counts,
                                          std::span<const penalty_detail::Counts> staged = {}) {
    plan.apply(row, reply_counts, staged);
    for (const auto& [token, delta] : bias) {
        if (token >= row.size()) throw std::out_of_range("logit transform token outside vocabulary");
        row[token] += static_cast<float>(delta);
    }
    for (const auto value : row)
        if (!std::isfinite(value)) throw ConstraintError("nonfinite transformed logits");
}

inline void apply_logit_transform(std::span<float> row, const LogitTransform& t,
                                  std::span<const std::uint32_t> prompt_ids, const TokenCounts& reply_counts,
                                  std::span<const penalty_detail::Counts> staged = {}) {
    apply_indexed_logit_transform(row, TokenPenaltyPlan(t.penalties(), prompt_ids), t.bias, reply_counts, staged);
}

// Host row selection for a logit transform and/or a thinking budget. An unforced row selects the lowest-id
// maximum at temperature 0 or uses the request's sampler at the absolute token position. A forced closure
// advances that position and the penalty history without drawing from the sampler.
// Rows selected since reset() see the ids selected before them; nothing is committed until the sealed receipt is
// published, so a discarded attempt leaves the reply counts and the sampler's statistics as they were. Publication
// runs after the backend commit and never allocates (seal() stages it), so it cannot fail or publish part of a window.
class LogitTransformSelection final : public MtpSelectionTransaction {
public:
    LogitTransformSelection(LogitTransform transform, const std::vector<std::uint32_t>& prompt,
                            std::shared_ptr<TokenSampler> sampler = {})
        : transform_(std::move(transform)), prompt_size_(prompt.size()), plan_(transform_.penalties(), prompt),
          sampler_(std::move(sampler)), state_(std::make_shared<State>()) {}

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
            apply_indexed_logit_transform(row_, plan_, transform_.bias, state_->reply, overlay_);
            row = row_;
        }
        std::optional<std::uint32_t> forced;
        if (thinking_) {
            if (!trial_live_) { trial_ = state_->thinking; trial_live_ = true; }
            if (trial_.terminal) throw MtpSelectionError("selection after constraint termination");
            forced = trial_.forced_token(*thinking_);
        }
        const bool budget_forced = forced.has_value();
        if (sampler_ && sampler_->history) {
            if (staged_.empty()) preview_ = sampler_->history->preview();
            if (preview_ && !forced) {
                const auto patch = preview_->patch();
                if (patch.force != UINT32_MAX) forced = patch.force;
                else if (patch.size) {
                    if (!transform_.active()) row_.assign(row.begin(), row.end());
                    apply_logit_patch(row_, patch);
                    row = row_;
                }
            }
        }
        TokenDecision decision;
        if (forced) {
            if (*forced >= row.size()) throw MtpSelectionError("thinking closure token outside vocabulary");
            if (!transform_.active())
                for (const auto value : row) if (!std::isfinite(value)) throw MtpSelectionError("nonfinite target logits");
            decision.token = *forced;
        } else if (sampler_) {
            const auto position = prompt_size_ + state_->selected + staged_.size();
            decision = sampler_->decide_patched(row, position, nullptr);
        } else {
            decision.token = select_greedy_row(static_cast<std::uint32_t>(row.size()), row);
        }
        if (thinking_) trial_.advance(*thinking_, decision.token, budget_forced);
        if (preview_) preview_->commit(decision.token);
        staged_.push_back({decision, forced.has_value()});
        return decision.token;
    } catch (const MtpSelectionError&) {
        throw;
    } catch (const std::exception& error) {
        // A policy refusal of this request (an id outside the row, a non-finite transformed row): never fatal to the owner.
        throw MtpSelectionError(error.what());
    }

    // Seals the staged rows. Every allocation the publication needs is made here, before the backend commits the
    // rows: an allocation failure is a refusal of this request (MtpSelectionError, nothing staged, nothing committed)
    // and Receipt::publish() after the commit cannot fail. Only the newest sealed receipt may be published.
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
                for (const auto& pick : rows_) {
                    if (!pick.forced_control) sampler_->count(pick.decision);
                    else if (sampler_->history) sampler_->history->commit(pick.decision.token);
                }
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

    LogitTransform transform_;
    std::size_t prompt_size_;  // absolute draw positions include every original prompt ID
    TokenPenaltyPlan plan_;      // validated penalties and the distinct prompt IDs
    std::vector<penalty_detail::Counts> overlay_;
    std::shared_ptr<TokenSampler> sampler_;
    std::shared_ptr<State> state_;
    std::shared_ptr<const ConstraintSpec> thinking_;
    ThinkingState trial_;      // the window's reasoning frontier, live since the first select() after reset()
    bool trial_live_ = false;  // a flag, not std::optional: GCC 15 -O2 flags optional<ThinkingState> maybe-uninitialized
    std::unique_ptr<SamplingHistory> preview_;
    std::vector<Pick> staged_;
    std::vector<float> row_;
};

}  // namespace strix::serve
