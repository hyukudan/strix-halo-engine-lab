#pragma once

#include "strix/serve/engine.hpp"
#include "strix/serve/greedy_row_selection.hpp"
#include "strix/serve/json_constraint.hpp"
#include "strix/spec/verify/mtp_selection_transaction.hpp"
#include "strix/token_sampling.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::serve {

// Apply logit-transform-v1 before selection. Repetition and the two
// additive penalties precede the ordered bias entries. Reject nonfinite rows.
inline void apply_indexed_logit_transform(std::span<float> row, const TokenPenaltyPlan& plan,
                                          std::span<const std::pair<std::uint32_t, double>> bias,
                                          const TokenCounts& reply_counts) {
    plan.apply(row, reply_counts);
    for (const auto& [token, delta] : bias) {
        if (token >= row.size()) throw std::out_of_range("logit transform token outside vocabulary");
        row[token] += static_cast<float>(delta);
    }
    for (const auto value : row)
        if (!std::isfinite(value)) throw ConstraintError("nonfinite transformed logits");
}

inline void apply_logit_transform(std::span<float> row, const LogitTransform& t,
                                  std::span<const std::uint32_t> prompt_ids, const TokenCounts& reply_counts) {
    apply_indexed_logit_transform(row, TokenPenaltyPlan(t.penalties(), prompt_ids), t.bias, reply_counts);
}

// The selection of a request whose only policy is its logit transform (penalties, logit_bias), for an owner that
// reads each row's final logits (CohortRequest::selection with selection_reads_logits): the transformed row decides
// the token, by the lowest-id maximum at temperature 0 or by the request's sampler (sampling-v1 over the
// transformed logits, drawn at the absolute position of the selected token: prompt ids + reply ids before it).
// Rows selected since reset() see the ids selected before them; nothing is committed until the sealed receipt is
// published, so a discarded attempt leaves the reply counts and the sampler's statistics as they were. Publication
// runs after the backend commit and never allocates (seal() stages it), so it cannot fail or publish part of a window.
class LogitTransformSelection final : public MtpSelectionTransaction {
public:
    LogitTransformSelection(LogitTransform transform, const std::vector<std::uint32_t>& prompt,
                            std::shared_ptr<TokenSampler> sampler = {})
        : plan_(transform.penalties(), prompt), bias_(std::move(transform.bias)), sampler_(std::move(sampler)),
          state_(std::make_shared<State>()) {}

    void reset() override { staged_.clear(); }
    void discard() noexcept override { staged_.clear(); }

    std::uint32_t select(std::span<const float> row) override try {
        row_.assign(row.begin(), row.end());
        std::optional<TokenCounts> branch;
        if (!staged_.empty()) {
            branch.emplace(state_->reply);
            for (const auto& decision : staged_) ++(*branch)[decision.token];
        }
        apply_indexed_logit_transform(row_, plan_, bias_, branch ? *branch : state_->reply);
        TokenDecision decision;
        if (sampler_) {
            const auto position = plan_.prompt_size() + state_->selected + staged_.size();
            decision = sampler_->decide_uncounted(row_, position, nullptr);
        } else {
            decision.token = select_greedy_row(static_cast<std::uint32_t>(row_.size()), row_);
        }
        staged_.push_back(decision);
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
        return std::make_unique<Receipt>(state_, sampler_, std::exchange(staged_, {}));
    } catch (const std::bad_alloc&) {
        staged_.clear();
        throw MtpSelectionError("logit transform selection: no host memory to seal the window");
    }

    [[nodiscard]] bool sampled() const noexcept { return sampler_ != nullptr; }
    [[nodiscard]] std::uint64_t selected() const noexcept { return state_->selected; }
    [[nodiscard]] const TokenCounts& reply_counts() const noexcept { return state_->reply; }

    // The terminal verdict of the request (`finish`: the request's finish reason; `failed`: it ended with an error).
    [[nodiscard]] ConstraintVerdict verdict(const std::string& finish, bool failed) const {
        ConstraintVerdict v;
        v.execution = "serial-host";
        v.accepting = true;
        v.profile_rows = state_->selected;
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
        std::uint64_t selected = 0;
        std::uint64_t sealed = 0;  // receipts sealed so far: the newest is the only one that may publish
    };
    class Receipt final : public MtpSelectionReceipt {
    public:
        // Stages the publication: a pointer to the count of every row whose token the reply already holds, a
        // detached node for every new token, and the reply's buckets grown for them (unobservable when the receipt
        // is dropped: no entry is added). May throw std::bad_alloc; it changes nothing the selection reads.
        Receipt(std::shared_ptr<State> state, std::shared_ptr<TokenSampler> sampler, std::vector<TokenDecision> rows)
            : state_(std::move(state)), sampler_(std::move(sampler)), rows_(std::move(rows)) {
            known_.reserve(rows_.size());
            for (const auto& decision : rows_) {
                if (const auto held = state_->reply.find(decision.token); held != state_->reply.end())
                    known_.push_back(&held->second);  // element addresses survive a rehash
                else
                    ++fresh_[decision.token];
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
            if (sampler_)
                for (const auto& decision : rows_) sampler_->count(decision);
        }
        [[nodiscard]] std::size_t size() const noexcept override { return rows_.size(); }

    private:
        std::shared_ptr<State> state_;
        std::shared_ptr<TokenSampler> sampler_;
        std::vector<TokenDecision> rows_;
        std::vector<std::uint64_t*> known_;  // one per row whose token the reply held at seal
        TokenCounts fresh_;                  // the window's counts of tokens new to the reply
        std::uint64_t epoch_ = 0;
        bool published_ = false;
    };
    static_assert(noexcept(std::declval<Receipt&>().publish()));

    TokenPenaltyPlan plan_;
    std::vector<std::pair<std::uint32_t, double>> bias_;
    std::shared_ptr<TokenSampler> sampler_;
    std::shared_ptr<State> state_;
    std::vector<TokenDecision> staged_;
    std::vector<float> row_;
};

}  // namespace strix::serve
