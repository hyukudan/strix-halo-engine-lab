#pragma once

// Qwen Flash (HIP MTP engine) binding of the shared multi-request decoder (strix/serve/cohort_decode.hpp): the HIP twin
// of src/qwen35/cuda/cohort_backend.hpp. Scheduling, admission and acceptance belong to serve::CohortDecoder; this file
// only maps the decoder's lane calls onto the engine's slots (the MtpBatchRunner lane API):
// - prefill: the slot's whole tiled prompt; the first id is the prompt's own last-row prediction (prefill_emits_first).
// - propose_round / propose: the engine's cohort draft phase (hip_mtp_greedy_cohort_draft), one open cycle per lane.
// - verify: HipMtpWindowVerifier::forward_cohort over the owner chunks of strix::cohort_chunk_plan (each lane's rows on
//   the smallest 2/4/8-row prefix owner; padding rows are never read); top = the target selections of the real rows.
// - commit: commit_cohort keeps the decoder's rows, then finish_cycle publishes them to the lane's drafter.
// Every window row is its serial row's arithmetic (the engine's window invariant), so each request's ids equal its
// lone run whatever shares the pass.

#include "hip_mtp_decode_bridge.hpp"
#include "strix/cohort_small_plan.hpp"
#include "strix/cohort_step_plan.hpp"
#include "strix/hip_mtp_greedy_runtime.hpp"
#include "strix/hip_mtp_window_verifier.hpp"
#include "strix/serve/packed_slot_cohort.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::decode_cli {

class HipMtpCohortBackend final : public serve::CohortBackend {
    // The Flash binding supplies existing prompt, draft and selection hooks.
    // PackedSlotCohort owns row packing and the pending decode transaction.
    struct PackedSlots {
        HipMtpCohortBackend& binding;
        void configure_slots(std::uint32_t slots) {
            if (slots != binding.lanes_) throw std::logic_error("HIP packed slot count differs from the runner");
        }
        std::uint32_t vocab() const { return static_cast<std::uint32_t>(binding.runner_.vocabulary()); }
        void reset_slot(std::uint32_t) { throw std::logic_error("HIP Flash prompts use the tiled prompt pass"); }
        void release_slot(std::uint32_t slot) { binding.release(slot); }
        bool aborts_slot_windows() const { return true; }
        void forward_slots(std::span<const session::SlotRows> slots, std::span<const std::uint32_t> tokens,
                           std::uint32_t eager, std::span<std::uint32_t> top) {
            binding.forward_slots(slots, tokens, eager, top);
        }
        void commit_slots(std::span<const std::uint32_t> keep) { binding.commit_slots(keep); }
    };
public:
    static constexpr std::uint32_t kOwnerRows = 8;  // the largest prefix owner: one lane's window at most
    static constexpr std::uint32_t kWideRows = 2U * kCohortWideMaxSessions;
    static constexpr std::uint32_t kWideMinLanes = 5U;
    // Draft rows per lane by live lanes (serve::CohortConfig::max_draft_by_live): a round of at most
    // max(cohort_priced_rows(), 2 * lanes) rows (one 16-row cohort step by default; STRIX_COHORT_ROWS=32 = the joint
    // cycle's budget) on owners of at most 8 rows (strix::cohort_draft_rows_by_live), planned in cohort steps like the
    // joint cycle (plan_pass). The decoder buys rows by price inside it.
    [[nodiscard]] static std::vector<std::uint32_t> draft_rows_by_live(std::uint32_t lanes, bool wide_verify) {
        auto rows = cohort_draft_rows_by_live(std::max(cohort_priced_rows(), 2U * lanes), kOwnerRows, lanes);
        if (!wide_verify) return rows;
        for (std::uint32_t live = kWideMinLanes; live <= lanes; ++live) {
            const auto width = std::min(live, kCohortWideMaxSessions);
            const auto budget = std::max(cohort_priced_rows(), 2U * width);
            rows[live - 1U] = cohort_draft_rows_for_width(budget, kOwnerRows, width);
        }
        return rows;
    }

    // The request's constraint (the HTTP layer's per-request MtpConstraintRow over the same ConstraintSelection as the
    // decoder's selection transaction), by request id; null = the request is not served with an in-pass selection.
    using ConstraintOf = std::function<std::shared_ptr<MtpConstraintRow>(std::uint64_t request_id)>;
    HipMtpCohortBackend(MtpBatchRunner& runner, std::uint32_t max_positions, bool wide_verify, ConstraintOf constraint_of = {})
        : constraint_of_(std::move(constraint_of)), runner_(runner), lanes_(static_cast<std::uint32_t>(runner.slots())), max_positions_(max_positions),
          wide_verify_(wide_verify), state_(lanes_) {
        if (lanes_ == 0U || max_positions_ < kOwnerRows) throw std::invalid_argument("cohort backend: slots and context");
        runner_.use_external_scheduler();
        if (strix::envcfg::flag("STRIX_HIP_PACKED_SLOTS", false))
            packed_.emplace(packed_slots_, lanes_, rows_per_forward(), max_positions_);
    }
    HipMtpCohortBackend(const HipMtpCohortBackend&) = delete;
    HipMtpCohortBackend& operator=(const HipMtpCohortBackend&) = delete;

    [[nodiscard]] std::uint32_t lanes() const override { return lanes_; }
    [[nodiscard]] std::uint32_t rows_per_forward() const override {
        return wide_verify_ ? std::min(kWideRows, rows_per_round()) : rows_per_round();
    }
    [[nodiscard]] std::uint32_t rows_per_round() const override { return kOwnerRows * lanes_; }
    [[nodiscard]] serve::CohortVerifyWork verify_work() const override { return verify_work_; }
    [[nodiscard]] std::uint32_t max_positions() const override { return max_positions_; }
    [[nodiscard]] std::uint32_t max_window(std::uint32_t lane) const override {
        const auto& slot = runner_.lane(lane);
        return slot.window ? std::min<std::uint32_t>(kOwnerRows, slot.window->logical_rows()) : 1U;
    }

    [[nodiscard]] bool prefill_emits_first() const override { return true; }
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        const auto held = first ? 0U : state_.at(lane).prompt.size();
        prefill_scoped(lane, tokens, first, held + tokens.size());
    }
    // The tiled prompt reads the whole prompt in one run: slices are collected until the last one.
    void prefill_scoped(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first,
                        std::uint64_t prompt_tokens) override {
        auto& st = state_.at(lane);
        if (first) {
            st.prompt.clear();
            st.open = false;
        }
        st.prompt.insert(st.prompt.end(), tokens.begin(), tokens.end());
        if (st.prompt.size() < prompt_tokens) return;
        if (st.prompt.size() != prompt_tokens) throw std::logic_error("cohort backend: prompt slices exceed the prompt");
        if (trace()) std::fprintf(stderr, "cohort backend: lane %u prompt %zu rows\n", lane, st.prompt.size());
        try {
            runner_.lane_prompt(lane, st.prompt, st.sampler, st.constraint);
        } catch (...) {
            report("prefill");
            throw;
        }
        lane_ready(lane);
    }
    // Grouped whole prompts (serve::plan_prefill_group): the runner's own prompt groups (segmented tiled blocks and
    // serial-suffix window cohorts, MtpBatchRunner::lane_prompt_group); every member's bits equal its lone prompt.
    [[nodiscard]] serve::PrefillGroupCapacity prompt_group_capacity() const override {
        if (!runner_.prompt_groups_on() && !runner_.prompt_cohort_on()) {
            auto capacity = CohortBackend::prompt_group_capacity();
            capacity.reason = "qwen-prompt-group-and-window-off";
            return capacity;
        }
        serve::PrefillGroupCapacity c;
        c.members = lanes_;
        c.reason = "hip-mtp-runner-groups";
        return c;
    }
    void prefill_group(std::span<const serve::CohortPrompt> members) override {
        std::vector<std::size_t> indices;
        std::vector<std::span<const std::uint32_t>> prompts;
        for (const auto& m : members) {
            auto& st = state_.at(m.lane);
            if (!m.first) throw std::logic_error("cohort backend: a grouped prompt must be whole");
            st.prompt.assign(m.tokens.begin(), m.tokens.end());
            st.open = false;
            indices.push_back(m.lane);
        }
        std::vector<std::shared_ptr<TokenSampler>> samplers;
        std::vector<std::shared_ptr<MtpConstraintRow>> constraints;
        for (const auto i : indices) {
            prompts.emplace_back(state_[i].prompt);
            samplers.push_back(state_[i].sampler);
            constraints.push_back(state_[i].constraint);
        }
        if (trace()) std::fprintf(stderr, "cohort backend: prompt group of %zu lanes\n", indices.size());
        guarded("prefill_group", [&] { runner_.lane_prompt_group(indices, prompts, samplers, constraints); });
        for (const auto i : indices) lane_ready(static_cast<std::uint32_t>(i));
    }
    [[nodiscard]] std::uint32_t prefill_top(std::uint32_t lane) override {
        return runner_.lane(lane).pending.predicted_token();
    }

    // Sampled requests (serve::CohortBackend::bind_sampler): the decoder's sampler becomes the slot's request sampler,
    // as the batched route's own admission sets it. The engine then draws on the device exactly as that route does:
    // the prompt's final row through the tiled prompt's final sampler, every verify window through the window
    // verifier's sampled selection (all rows at once, the coupled stopping rule, drafted distributions), counting each
    // decision once on this sampler. sample_final / sample_row hand the decoder those ids; they never draw again.
    void bind_sampler(std::uint32_t lane, const std::shared_ptr<TokenSampler>& sampler) override {
        state_.at(lane).sampler = sampler;
    }
    // Constrained requests (serve::CohortBackend::bind_selection): as on the batched route, the prompt's final row
    // selects through the request's MtpConstraintRow (committed with the prompt) and every verify window runs the
    // decoder's transaction inside the pass (HipMtpCohortVerifyRequest::transaction: reset, expect, row selection on
    // the device's logits, decided prefix); commit seals it and the receipt is published once the rows are committed.
    bool bind_selection(std::uint32_t lane, std::uint64_t request_id,
                        const std::shared_ptr<MtpSelectionTransaction>& selection) override {
        auto& st = state_.at(lane);
        st.constraint = constraint_of_ ? constraint_of_(request_id) : nullptr;
        st.selection = st.constraint ? selection : nullptr;
        return st.constraint != nullptr;
    }
    [[nodiscard]] PassSelection pass_selection(std::uint32_t lane) override {
        const auto& st = state_.at(lane);
        if (!st.selection || !step_) throw std::logic_error("cohort backend: a pass selection outside its window");
        return {st.selected, st.refusal};
    }
    [[nodiscard]] bool samples_on_device() const override { return true; }
    [[nodiscard]] bool reads_window_rows() const override { return true; }
    std::uint32_t sample_final(std::uint32_t lane, TokenSampler& sampler, std::uint64_t position) override {
        const auto& st = state_.at(lane);
        if (st.sampler.get() != &sampler) throw std::logic_error("cohort backend: a sample of a lane without its sampler");
        if (!step_) return prefill_top(lane);  // the prompt's final row, drawn by the tiled prompt
        return sample_row(lane, 0U, sampler, position);
    }
    std::uint32_t sample_row(std::uint32_t lane, std::uint32_t row, TokenSampler& sampler, std::uint64_t) override {
        const auto& st = state_.at(lane);
        if (st.sampler.get() != &sampler || !step_) throw std::logic_error("cohort backend: a window sample outside its window");
        if (row >= st.decided.size()) throw std::logic_error("cohort backend: a window row the device sampling did not decide");
        return st.decided[row];
    }

    [[nodiscard]] bool device_drafts() const override { return true; }
    void propose_round(std::span<const serve::CohortProposal> lanes) override {
        guarded("propose_round", [&] {
            std::vector<Open> open;
            for (const auto& p : lanes) open.push_back({p.lane, p.room});
            draft(open);
        });
    }
    void propose(std::uint32_t lane, std::uint32_t room, std::vector<std::uint32_t>& tokens,
                 std::vector<double>& probability) override {
        auto& st = state_.at(lane);
        if (!st.open) guarded("propose", [&] {
            const Open one[1] = {{lane, room}};
            draft(one);
        });
        const auto n = std::min<std::size_t>(room, st.drafts.size());
        tokens.assign(st.drafts.begin(), st.drafts.begin() + static_cast<std::ptrdiff_t>(n));
        probability.assign(st.probabilities.begin(),
                           st.probabilities.begin() + static_cast<std::ptrdiff_t>(std::min(n, st.probabilities.size())));
    }

    void verify(std::span<const serve::CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        if (step_) throw std::logic_error("cohort backend: verify while a window is pending");
        verify_work_ = {};
        if (packed_ && packed_admitted(groups)) {
            packed_->verify(groups, tokens, top);
            packed_pending_ = true;
        } else {
            groups_.assign(groups.begin(), groups.end());
            forward_round(tokens, top, false);
        }
    }

    void commit(std::span<const std::uint32_t> accept) override {
        if (!packed_pending_) {
            commit_round(accept, false);
            return;
        }
        try {
            packed_->commit(accept);
            packed_pending_ = false;
        } catch (...) {
            packed_pending_ = false;
            packed_.reset();
            throw;
        }
    }

    [[nodiscard]] bool aborts_verify_lanes() const override { return packed_pending_; }
    void discard_verify() override {
        if (!packed_pending_) return;
        try {
            packed_->discard_verify();
            packed_pending_ = false;
        } catch (...) {
            packed_pending_ = false;
            packed_.reset();
            throw;
        }
    }

private:
    bool packed_admitted(std::span<const serve::CohortGroup> groups) const {
        return !groups.empty() && std::ranges::all_of(groups, [&](const auto& group) {
            const auto& state = state_.at(group.lane);
            if (state.sampler || state.selection) return false;
            return cohort_owner_rows(group.rows, [&](std::uint32_t rows) {
                return fits(group.lane, rows, true);
            }) != 0U;
        });
    }

    void forward_slots(std::span<const session::SlotRows> slots, std::span<const std::uint32_t> tokens,
                       std::uint32_t eager, std::span<std::uint32_t> top) {
        if (eager != 0U) throw std::logic_error("HIP Flash prompts use the tiled prompt pass");
        groups_.clear();
        for (const auto& slot : slots) groups_.push_back({slot.slot, slot.rows});
        forward_round(tokens, top, true);
        if (!packed_receipt_ && std::ranges::any_of(chunks_, [](std::size_t n) { return n > 1U; })) {
            std::fprintf(stderr, "cohort backend: packed slot forward/commit active groups=%zu\n", slots.size());
            packed_receipt_ = true;
        }
    }

    void commit_slots(std::span<const std::uint32_t> keep) { commit_round(keep, true); }

    void forward_round(std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top, bool packed) {
        const bool wide = wide_verify_ && groups_.size() >= kWideMinLanes;
        try {
            std::vector<Open> closed;
            for (const auto& g : groups_)
                if (!state_.at(g.lane).open) closed.push_back({g.lane, 0U});
            if (!closed.empty()) draft(closed);
            step_ = true;
            first_row_.assign(groups_.size(), 0U);
            solo_.clear();
            solo_.resize(groups_.size());
            std::vector<std::size_t> shared;  // the groups of the shared pass, with their prefix owners
            std::vector<std::uint32_t> owners;
            std::size_t off = 0;
            for (std::size_t i = 0; i < groups_.size(); ++i) {
                const auto& g = groups_[i];
                auto& slot = runner_.lane(g.lane);
                auto& st = state_[g.lane];
                if (g.rows == 0U || off + g.rows > tokens.size() || tokens[off] != slot.pending.predicted_token())
                    throw std::logic_error("cohort backend: a verify group does not start at the lane's pending token");
                // The decoder's draft rows are a prefix of the lane's drafts. The window runs on the drafts, on the
                // smallest 2/4/8-row owner that holds the decoder's rows: rows past them are computed, never read or kept.
                const auto first = tokens.begin() + static_cast<std::ptrdiff_t>(off + 1U);
                if (g.rows - 1U > st.drafts.size() ||
                    !std::equal(first, first + static_cast<std::ptrdiff_t>(g.rows - 1U), st.drafts.begin()))
                    throw std::logic_error("cohort backend: the verify rows are not the lane's drafts");
                st.decided.clear();
                st.selected = 0;
                st.refusal.clear();
                // Every lane's window carries all its drafts (rows past the decoder's are computed, never kept), as
                // the private route's cohort window does. A sampled window's decoder keeps a prefix of the decided
                // rows; a constrained window keeps every row its selection decides (the sealed receipt covers
                // them), so its selection decides at most the decoder's rows (selection_rows, plan_pass).
                const auto width = packed ? static_cast<std::size_t>(g.rows - 1U) : st.drafts.size();
                st.candidates.assign(st.drafts.begin(), st.drafts.begin() + static_cast<std::ptrdiff_t>(width));
                st.candidate_p.clear();
                if (st.probabilities.size() == st.drafts.size())
                    st.candidate_p.assign(st.probabilities.begin(),
                                          st.probabilities.begin() + static_cast<std::ptrdiff_t>(width));
                first_row_[i] = static_cast<std::uint32_t>(off);
                off += g.rows;
                // An exact R2 owner can carry the pending row of a plain greedy lane.
                // Its second input is padding and the scheduler can only keep row zero.
                std::uint32_t owner = 0;
                if (!packed && st.candidates.empty()) {
                    if (!wide || st.sampler || st.selection || !fits_pending(g.lane)) continue;
                    owner = 2U;
                } else {
                    owner = cohort_owner_rows(g.rows, [&](std::uint32_t rows) { return fits(g.lane, rows, packed); });
                }
                if (owner == 0U)
                    throw std::runtime_error("cohort backend: lane " + std::to_string(g.lane) + " window of " +
                                             std::to_string(g.rows) + " rows fits no prefix owner");
                shared.push_back(i);
                owners.push_back(owner);
            }
            // One-row lanes that cannot fit a physical prefix owner use the serial verifier.
            std::size_t next_shared = 0;
            for (std::size_t i = 0; !packed && i < groups_.size(); ++i) {
                if (next_shared < shared.size() && shared[next_shared] == i) {
                    ++next_shared;
                    continue;
                }
                const auto lane = groups_[i].lane;
                auto& slot = runner_.lane(lane);
                auto& r = *slot.greedy;
                auto& st = state_[lane];
                auto verified = r.window_verifier()->verify(r.target_session(), r.target_dispatcher(), slot.pending, {},
                                                            max_positions_, {}, {}, {}, {}, st.selection.get());
                ++verify_work_.passes;
                ++verify_work_.physical_rows;
                verify_work_.max_pass_rows = std::max(verify_work_.max_pass_rows, 1U);
                if (st.selection) {
                    // a lone constrained row: decided, or refused by the policy (no row)
                    st.selected = static_cast<std::uint32_t>(verified.emitted_tokens.size());
                    if (st.selected > 1U) throw std::logic_error("cohort backend: a lone pending row decided more than one row");
                    if (verified.selection_failure) st.refusal = *verified.selection_failure;
                    if (st.selected != 0U) top[first_row_[i]] = verified.emitted_tokens.front();
                    solo_[i].emplace(std::move(verified));
                    continue;
                }
                if (verified.emitted_tokens.size() != 1U)
                    throw std::logic_error("cohort backend: a lone pending row did not decide exactly one row");
                top[first_row_[i]] = verified.emitted_tokens.front();
                if (state_[lane].sampler) state_[lane].decided.assign(1U, verified.emitted_tokens.front());
                solo_[i].emplace(std::move(verified));
            }
            requests_.clear();
            request_group_.clear();
            primaries_.clear();
            primary_owners_.clear();
            chunks_.clear();
            pass_chunks_.clear();
            if (shared.empty()) return;
            plan_pass(shared, owners, wide, packed);
            if (trace()) {
                std::fprintf(stderr, "cohort backend: pass lanes %zu forwards %zu chunks %zu solo %zu\n",
                             requests_.size(), std::max(pass_chunks_.size(), std::size_t{1}), chunks_.size(),
                             groups_.size() - shared.size());
            }
            pass_ = HipMtpWindowVerifier::forward_cohort(requests_, primaries_, chunks_, pass_chunks_);
            for (std::size_t a = 0; a < requests_.size(); ++a) {
                const auto i = request_group_[a];
                const auto selected = HipMtpWindowVerifier::selected(*pass_, a);
                auto& st = state_[groups_[i].lane];
                if (st.sampler) {
                    // device sampling decides a prefix (it stops after a rejected draft); the decoder asks no further
                    if (selected.empty()) throw std::logic_error("cohort backend: a sampled window decided no row");
                    const auto n = std::min<std::size_t>(selected.size(), groups_[i].rows);
                    st.decided.assign(selected.begin(), selected.begin() + static_cast<std::ptrdiff_t>(n));
                    std::copy_n(st.decided.begin(), n, top.begin() + first_row_[i]);
                    continue;
                }
                if (st.selection) {
                    // the selection's decided prefix (rows after a corrected draft are not decided), or its refusal
                    if (selected.size() > groups_[i].rows)
                        throw std::logic_error("cohort backend: a constrained window decided past its output limit");
                    st.selected = static_cast<std::uint32_t>(selected.size());
                    if (const auto failure = HipMtpWindowVerifier::selection_failure(*pass_, a)) st.refusal = *failure;
                    std::copy_n(selected.begin(), st.selected, top.begin() + first_row_[i]);
                    continue;
                }
                if (selected.size() < groups_[i].rows) throw std::logic_error("cohort backend: undecided window rows");
                std::copy_n(selected.begin(), groups_[i].rows, top.begin() + first_row_[i]);
            }
        } catch (...) {
            report("verify");
            abandon();
            throw;
        }
    }

    void commit_round(std::span<const std::uint32_t> accept, bool packed) {
        if (!step_ || accept.size() != groups_.size()) throw std::logic_error("cohort backend: commit without its window");
        try {
            if (pass_) {
                std::vector<std::uint32_t> keep(requests_.size());
                for (std::size_t a = 0; a < requests_.size(); ++a) {
                    const auto i = request_group_[a];
                    const auto& st = state_[groups_[i].lane];
                    keep[a] = packed ? accept[i] :
                        (st.selection ? std::min(accept[i], st.selected)
                                      : std::clamp<std::uint32_t>(accept[i], 1U, groups_[i].rows));
                }
                auto verified = HipMtpWindowVerifier::commit_cohort(std::move(pass_), keep);
                std::vector<std::uint32_t> last(requests_.size(), 0U);
                members_.clear();
                for (std::size_t a = 0; a < requests_.size(); ++a) {
                    const auto lane = groups_[request_group_[a]].lane;
                    auto& slot = runner_.lane(lane);
                    if (!verified[a].emitted_tokens.empty()) last[a] = verified[a].emitted_tokens.back();
                    members_.push_back({slot.greedy.get(), &slot.pending, 0U, max_positions_, {}, lane, nullptr});
                }
                // One finish phase for the pass: the lanes drafted as one packed cohort settle together.
                auto results = hip_mtp_greedy_cohort_finish(members_, std::move(verified));
                for (std::size_t a = 0; a < requests_.size(); ++a)
                    publish(groups_[request_group_[a]].lane, std::move(results[a]), last[a]);
            }
            for (std::size_t i = 0; i < groups_.size(); ++i) {
                if (!solo_[i]) continue;
                if (accept[i] != 1U) throw std::logic_error("cohort backend: a lone pending row keeps exactly one row");
                const auto lane = groups_[i].lane;
                const auto last = solo_[i]->emitted_tokens.empty() ? 0U : solo_[i]->emitted_tokens.back();
                auto& slot = runner_.lane(lane);
                publish(lane, slot.greedy->finish_cycle(slot.pending, std::move(*solo_[i]), max_positions_, {}), last);
            }
            solo_.clear();
            step_ = false;
        } catch (...) {
            report("commit");
            abandon();
            throw;
        }
    }

public:
    void release(std::uint32_t lane) override {
        auto& st = state_.at(lane);
        st.open = false;  // an open draft cycle ends with the request's greedy runtime
        st.prompt.clear();
        st.sampler.reset();
        st.decided.clear();
        st.distributions.clear();
        st.constraint.reset();
        st.selection.reset();
        st.selected = 0;
        st.refusal.clear();
        if (trace()) std::fprintf(stderr, "cohort backend: lane %u release\n", lane);
        runner_.lane_release(lane);
    }

private:
    struct Open {
        std::uint32_t lane = 0, room = 0;
    };
    struct Lane {
        std::vector<std::uint32_t> prompt;          // slices collected until the whole prompt
        bool open = false;                          // a draft cycle is open (drafted, not yet verified)
        std::vector<std::uint32_t> drafts;          // the cycle's drafted candidates
        std::vector<float> probabilities;           // their draft probabilities
        std::vector<std::uint32_t> candidates;      // the rows the decoder verifies (a prefix of drafts)
        std::vector<float> candidate_p;
        std::vector<TokenDraft> distributions;      // a sampled lane's draft distributions (one per draft)
        std::shared_ptr<TokenSampler> sampler;      // the decoder's sampler of a sampled request (bind_sampler)
        std::vector<std::uint32_t> decided;         // ids the last verify sampled on the device (sampled lanes)
        std::shared_ptr<MtpConstraintRow> constraint;         // the request's prompt-row selection (bind_selection)
        std::shared_ptr<MtpSelectionTransaction> selection;  // the decoder's window selection, run in the pass
        std::uint32_t selected = 0;                 // rows the last verify's selection decided
        std::string refusal;                        // its refusal (no row decided)
    };

    // The pass plan of the shared lanes (group index, prefix-owner rows), as the engine's budget cohorts plan one
    // group (hip_mtp_greedy_runtime.hip budget_cohorts): a pass of at most 8 rows runs the default small plan
    // (cohort_chunk_plan); a wider pass bins the lanes into cohort steps of cohort_step_rows() rows (16 by default,
    // strix::cohort_step_plan, rows descending), each chunk of two or more on an idle 8-row owner, any other chunk alone.
    void plan_pass(const std::vector<std::size_t>& shared, const std::vector<std::uint32_t>& owners, bool wide, bool packed) {
        const auto add = [&](std::size_t k, std::uint32_t rows) {
            const auto i = shared[k];
            const auto lane = groups_[i].lane;
            auto& slot = runner_.lane(lane);
            auto& st = state_[lane];
            auto& r = *slot.greedy;
            const auto distributions = st.sampler ? std::span<const TokenDraft>(st.distributions).first(st.candidates.size())
                                                  : std::span<const TokenDraft>{};
            // a constrained window decides (and keeps) at most the decoder's rows (selection_rows)
            requests_.push_back({r.window_verifier(), &r.target_session(), &slot.pending, st.candidates,
                                 st.candidate_p, max_positions_, {}, rows, distributions, st.selection.get(),
                                 st.selection ? groups_[i].rows : 0U,
                                 wide && !st.sampler && !st.selection ? groups_[i].rows : 0U, packed ? groups_[i].rows : 0U});
            request_group_.push_back(i);
        };
        const auto alone = [&](std::size_t k, std::uint32_t rows) {
            primaries_.push_back(nullptr);
            chunks_.push_back(1U);
            add(k, rows);
        };
        // Lanes in stable descending window order, then the private route's budget groups (shared plan).
        std::vector<std::size_t> order(shared.size());
        for (std::size_t k = 0; k < order.size(); ++k) order[k] = k;
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return owners[a] > owners[b]; });
        std::vector<std::uint32_t> rows;
        for (const auto k : order) rows.push_back(owners[k]);
        const auto budget = wide ? kWideRows : std::max(cohort_joint_rows(), 2U * static_cast<std::uint32_t>(shared.size()));
        std::uint32_t shared_rows = 0;
        for (const auto& group : cohort_budget_groups(rows, budget)) {
            std::vector<std::size_t> g;  // indices into shared
            std::vector<std::uint32_t> g_rows;
            std::uint32_t total = 0;
            for (const auto j : group) {
                g.push_back(order[j]);
                g_rows.push_back(rows[j]);
                total += rows[j];
            }
            const auto first_chunk = chunks_.size();
            if (!wide && cohort_default_small_group(total, cohort_small_default())) {
                small_plan(shared, g, g_rows, packed, add);
            } else if (g.size() == 1U) {
                alone(g[0], g_rows[0]);
            } else {
                const auto steps = cohort_step_chunks<HipKnownPrefixWindow>(
                    g_rows, cohort_step_rows(), kOwnerRows, [&](std::size_t k, std::uint32_t n) {
                        return runner_.lane(groups_[shared[g[k]]].lane).greedy->window_verifier()->owner_with_rows(n);
                    });
                for (const auto& step : steps) {
                    if (step.primary) {
                        primaries_.push_back(step.primary.get());
                        primary_owners_.push_back(step.primary);
                        chunks_.push_back(step.members.size());
                        for (const auto j : step.members) add(g[j], g_rows[j]);
                        continue;
                    }
                    for (const auto j : step.members) alone(g[j], g_rows[j]);
                }
            }
            if (wide) pass_chunks_.push_back(chunks_.size() - first_chunk);
            shared_rows += total;
            if (wide) verify_work_.max_pass_rows = std::max(verify_work_.max_pass_rows, total);
        }
        if (!wide) verify_work_.max_pass_rows = std::max(verify_work_.max_pass_rows, shared_rows);
        verify_work_.physical_rows += shared_rows;
        verify_work_.passes += static_cast<std::uint32_t>(wide ? pass_chunks_.size() : 1U);
    }
    // The default small plan of one group of at most 8 rows (cohort_chunk_plan, owner chunks of 2/4/8 rows).
    template <class Add>
    void small_plan(const std::vector<std::size_t>& shared, const std::vector<std::size_t>& g,
                    const std::vector<std::uint32_t>& g_rows, bool packed, const Add& add) {
        const auto plan = cohort_chunk_plan(g_rows, [&](std::size_t k, std::uint32_t rows) {
            return fits(groups_[shared[g[k]]].lane, rows, packed);
        });
        const auto first = requests_.size();
        for (const auto& q : plan.requests) add(g[q.lane], q.rows);
        std::size_t at = first;
        for (const auto chunk : plan.chunks) {
            HipKnownPrefixWindow* primary = nullptr;
            if (chunk > 1U) {
                std::uint32_t rows = 0;
                for (std::size_t k = 0; k < chunk; ++k) rows += requests_[at + k].rows;
                for (std::size_t k = 0; k < chunk && !primary; ++k)
                    if (requests_[at + k].rows != rows)
                        if (auto owner = requests_[at + k].verifier->owner_with_rows(rows)) {
                            primary = owner.get();
                            primary_owners_.push_back(std::move(owner));
                        }
                if (!primary) throw std::runtime_error("cohort backend: no idle owner of a chunk's total rows");
            }
            primaries_.push_back(primary);
            chunks_.push_back(chunk);
            at += chunk;
        }
    }
    [[nodiscard]] bool fits(std::uint32_t lane, std::uint32_t rows, bool packed) const {
        const auto& slot = runner_.lane(lane);
        const auto* verifier = slot.greedy ? slot.greedy->window_verifier() : nullptr;
        if (!verifier) return false;
        const auto& session = slot.greedy->target_session();
        return packed ? verifier->cohort_slot_fits(session, rows, max_positions_)
                      : verifier->cohort_fits(session, rows, state_[lane].candidates.size(), max_positions_);
    }
    [[nodiscard]] bool fits_pending(std::uint32_t lane) const {
        const auto& slot = runner_.lane(lane);
        const auto* verifier = slot.greedy ? slot.greedy->window_verifier() : nullptr;
        // Fit the physical R2 owner with one placeholder candidate. No
        // proposal or second output is exposed to the cohort decoder.
        return verifier && verifier->cohort_fits(slot.greedy->target_session(), 2U, 1U, max_positions_) &&
               verifier->owner_with_rows(2U)->policy_selection_admitted();
    }

    // One cohort draft phase for these lanes: each opens a cycle with at most `room` drafts.
    void draft(std::span<const Open> lanes) {
        members_.clear();
        std::uint32_t cap = 1;
        for (const auto& o : lanes) {
            auto& slot = runner_.lane(o.lane);
            if (!slot.greedy || !slot.pending.valid())
                throw std::logic_error("cohort backend: draft on lane " + std::to_string(o.lane) + " without a request (greedy " +
                                       std::to_string(slot.greedy != nullptr) + ", pending " + std::to_string(slot.pending.valid()) +
                                       ", active " + std::to_string(slot.active) + ", prompt " +
                                       std::to_string(state_.at(o.lane).prompt.size()) + ")");
            if (state_.at(o.lane).open) continue;
            const auto room = std::min<std::uint32_t>(o.room, max_window(o.lane) - 1U);
            members_.push_back({slot.greedy.get(), &slot.pending, room, max_positions_, {}, o.lane, nullptr});
            cap = std::max(cap, room + 1U);
        }
        if (members_.empty()) return;
        const auto open = hip_mtp_greedy_cohort_draft(members_, cap);
        for (std::size_t m = 0; m < members_.size(); ++m) {
            auto& st = state_[members_[m].slot];
            const auto* r = members_[m].runtime;
            st.open = open[m];
            const auto drafted = r->drafted_candidates();
            const auto p = r->drafted_probabilities();
            auto n = std::min<std::size_t>(drafted.size(), members_[m].maximum_candidates);
            if (st.sampler) {
                // a sampled window verifies drafts with their distributions only (none without sampled speculation)
                const auto d = r->drafted_distributions();
                n = std::min(n, d.size());
                st.distributions.assign(d.begin(), d.begin() + static_cast<std::ptrdiff_t>(n));
            }
            st.drafts.assign(drafted.begin(), drafted.begin() + static_cast<std::ptrdiff_t>(n));
            st.probabilities.assign(p.begin(), p.begin() + static_cast<std::ptrdiff_t>(std::min(n, p.size())));
            if (!st.open) throw std::logic_error("cohort backend: a lane's cycle did not open (EOS pending)");
        }
    }

    [[nodiscard]] static bool trace() {
        static const bool on = strix::envcfg::flag("STRIX_COHORT_TRACE_STEPS", false);
        return on;
    }
    template <class F>
    static void guarded(const char* phase, F&& body) {
        try {
            body();
        } catch (...) {
            report(phase);
            throw;
        }
    }
    // One stderr line per failed engine phase (the serve loop ends on the exception; this keeps its reason).
    static void report(const char* phase) noexcept {
        try {
            throw;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "cohort backend: %s failed: %s\n", phase, e.what());
        } catch (...) {
            std::fprintf(stderr, "cohort backend: %s failed\n", phase);
        }
    }
    // A verified window's end: the lane's next pending row (its predicted token = the last kept id). A constrained
    // window's sealed receipt is published here, once its rows are committed (the batched route's apply()); a refused
    // window kept no row and its pending row is unchanged.
    void publish(std::uint32_t lane, HipMtpGreedyCycleResult result, std::uint32_t last) {
        auto& slot = runner_.lane(lane);
        state_[lane].open = false;
        if (result.selection_receipt) {
            result.selection_receipt->publish();
            result.selection_receipt.reset();
        }
        const bool kept = !result.emitted_tokens.empty();
        slot.pending = std::move(result.final_target);
        if (!slot.pending.valid() || (kept && slot.pending.predicted_token() != last))
            throw std::logic_error("cohort backend: the published pending row differs from the kept selection");
    }
    // After a lane's prompt: the request runs on the greedy MTP runtime (a constrained request whose selection
    // route is not the MTP window, e.g. --http-selection-mtp off, has none and is refused here).
    void lane_ready(std::uint32_t lane) const {
        if (runner_.lane(lane).greedy) return;
        if (state_.at(lane).constraint)
            throw std::invalid_argument("--serve-route cohort: this constraint's selection route is not the MTP window");
        throw std::logic_error("cohort backend: the lane has no greedy MTP runtime");
    }
    // A failed step: the pending window (if any) fails its verifiers; every open cycle of the step's lanes fails.
    void abandon() noexcept {
        pass_.reset();
        solo_.clear();
        step_ = false;
        for (const auto& g : groups_) {
            if (g.lane >= state_.size()) continue;
            auto& st = state_[g.lane];
            if (!st.open) continue;
            st.open = false;
            if (auto& greedy = runner_.lane(g.lane).greedy) greedy->fail_cycle();
        }
    }

    ConstraintOf constraint_of_;
    MtpBatchRunner& runner_;
    std::uint32_t lanes_;
    std::uint32_t max_positions_;
    bool wide_verify_;
    std::vector<Lane> state_;
    std::vector<serve::CohortGroup> groups_;
    std::vector<std::uint32_t> first_row_;
    std::vector<HipMtpGreedyCohortMember> members_;
    std::vector<HipMtpCohortVerifyRequest> requests_;
    std::vector<std::size_t> request_group_;
    std::vector<HipKnownPrefixWindow*> primaries_;
    std::vector<std::shared_ptr<HipKnownPrefixWindow>> primary_owners_;
    std::vector<std::size_t> chunks_;
    std::vector<std::size_t> pass_chunks_;
    serve::CohortVerifyWork verify_work_;
    std::shared_ptr<HipMtpWindowVerifier::CohortPass> pass_;
    std::vector<std::optional<HipMtpVerifiedTargetRows>> solo_;  // lanes without drafts, verified alone
    bool step_ = false;                                         // a verify waits for its commit
    PackedSlots packed_slots_{*this};
    std::optional<serve::PackedSlotCohort<PackedSlots>> packed_;
    bool packed_pending_ = false;
    bool packed_receipt_ = false;
};

}  // namespace strix::decode_cli
