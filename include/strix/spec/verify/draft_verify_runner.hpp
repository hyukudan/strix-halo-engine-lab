#pragma once

#include "strix/spec/draft/draft_runner.hpp"
#include "strix/exec/verify_program.hpp"
#include "strix/session/ring_plan.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strix::session {

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_DRAFT_VERIFY_HD __host__ __device__
#else
#define STRIX_DRAFT_VERIFY_HD
#endif

// A taped prefix keeps the final history_size floats of checkpoint ++ tape.
[[nodiscard]] STRIX_DRAFT_VERIFY_HD constexpr float resident_history_value(
    const float* checkpoint, const float* tape, std::size_t history_size,
    unsigned channels, unsigned keep, std::size_t index) noexcept {
    const auto source = index + std::size_t{keep} * channels;
    return source < history_size ? checkpoint[source] : tape[source - history_size];
}

struct ResidentVerifyPick {
    std::uint32_t token = exec::kStepNoParent;
    bool accepted = false;    // Acceptance of the draft conditioning the next row.
    bool stop = false;
};

// Each decided row retains its input. The last output remains pending at the
// new frontier. The caller owns the checkpoint until it publishes that prefix.
template <class PickAt>
STRIX_DRAFT_VERIFY_HD constexpr void decide_resident_verify_into(
    const exec::ResidentDraftVerifyInput& input, const ResidentVerifyMetadata& metadata,
    exec::ResidentDraftVerifyOutput& out, PickAt pick_at) noexcept {
    const auto reset = [&] {
        out.lease = input.lease;
        out.frontier = input.frontier;
        for (auto& id : out.ids) id = 0U;
        out.keep = out.proposed = out.accepted = 0U;
        out.status = exec::ResidentDraftVerifyStatus::invalid;
        out.stop = false;
    };
    reset();
    if (!exec::same_resident_pass(input.lease, metadata.lease) ||
        metadata.step.row[0].position != input.frontier || metadata.step.row[0].token != input.anchor)
        return;
    const auto width = metadata.step.h.rows;
    const auto mask = metadata.step.h.valid_mask;
    if (width == 0U || width > exec::kResidentDraftVerifyRows || mask == 0U ||
        (mask & (mask + 1U)) != 0U || mask >= (std::uint32_t{1} << width))
        return;
    std::uint32_t valid = 0U;
    while (exec::step_row_valid(metadata.step, valid)) ++valid;
    if (valid == 0U || valid > exec::resident_draft_verify_room(input) ||
        mask != (std::uint32_t{1} << valid) - 1U)
        return;
    const auto proposed = valid - 1U;
    out.proposed = proposed;
    for (std::uint32_t i = 0; i < valid; ++i) {
        const auto pick = pick_at(i);
        const bool has_draft = i < proposed;
        if (pick.token == exec::kStepNoParent ||
            (pick.accepted && (!has_draft || pick.token != metadata.step.row[i + 1U].token))) {
            reset();
            return;
        }
        out.ids[i] = pick.token;
        out.keep = i + 1U;
        // Every preceding pick accepted the next draft.
        out.accepted = i + static_cast<std::uint32_t>(pick.accepted);
        if (pick.stop || exec::resident_draft_verify_stops(input, pick.token)) {
            out.status = exec::ResidentDraftVerifyStatus::stopped;
            out.stop = true;
            return;
        }
        if (!pick.accepted) break;
    }
    out.status = exec::ResidentDraftVerifyStatus::decided;
}

[[nodiscard]] STRIX_DRAFT_VERIFY_HD constexpr exec::ResidentDraftVerifyOutput decide_resident_verify(
    const exec::ResidentDraftVerifyInput& input, const ResidentVerifyMetadata& metadata,
    const ResidentVerifyPick* picks) noexcept {
    if (!picks) return {.lease = input.lease, .frontier = input.frontier};
    exec::ResidentDraftVerifyOutput out{};
    decide_resident_verify_into(input, metadata, out, [picks](std::uint32_t row) { return picks[row]; });
    return out;
}

// Apply only after the state owner has committed `keep` on its checkpoint.
// A host stop rule may confirm a shorter prefix, including zero on cancellation.
[[nodiscard]] STRIX_DRAFT_VERIFY_HD constexpr bool resident_verify_can_commit(
    const exec::ResidentDraftVerifyOutput& out, exec::ResidentDraftVerifyLease lease,
    std::uint32_t frontier, std::uint32_t keep) noexcept {
    return exec::same_resident_pass(out.lease, lease) && out.frontier == frontier &&
           (out.status == exec::ResidentDraftVerifyStatus::decided ||
            out.status == exec::ResidentDraftVerifyStatus::stopped) &&
           out.keep <= exec::kResidentDraftVerifyRows && keep <= out.keep && frontier <= UINT32_MAX - keep;
}

[[nodiscard]] STRIX_DRAFT_VERIFY_HD constexpr bool publish_resident_verify(
    exec::ResidentDraftVerifyOutput& out, exec::ResidentDraftVerifyLease lease,
    std::uint32_t frontier, std::uint32_t keep, bool host_stop = false) noexcept {
    if (!resident_verify_can_commit(out, lease, frontier, keep)) return false;
    out.stop = host_stop || (out.stop && keep == out.keep);
    out.keep = keep;
    if (out.accepted > keep) out.accepted = keep;
    out.frontier += keep;
    for (auto i = keep; i < exec::kResidentDraftVerifyRows; ++i) out.ids[i] = 0U;
    out.status = exec::ResidentDraftVerifyStatus::committed;
    return true;
}

#undef STRIX_DRAFT_VERIFY_HD

// The caller checkpoints before submission and drains submitted work before
// observation or restoration. A failed restore or an ambiguous commit retires
// the transaction; only a verified restore allows a one-row fallback.
class ResidentVerifyTransaction {
public:
    enum class State : std::uint8_t { prepared, submitted, observed, committed, restored, retired };

    explicit ResidentVerifyTransaction(exec::ResidentDraftVerifyInput input) : input_(input) {
        if (exec::resident_draft_verify_room(input) == 0U)
            throw std::invalid_argument("resident verify transaction has no room");
    }
    ResidentVerifyTransaction(const ResidentVerifyTransaction&) = delete;
    ResidentVerifyTransaction& operator=(const ResidentVerifyTransaction&) = delete;

    void submit() {
        if (state_ != State::prepared) throw std::logic_error("resident verify already submitted");
        state_ = State::submitted;
    }

    [[nodiscard]] bool observe(const exec::ResidentDraftVerifyOutput& out) noexcept {
        if (state_ != State::submitted || !resident_verify_can_commit(out, input_.lease, input_.frontier, out.keep) ||
            out.keep == 0U || out.keep > exec::resident_draft_verify_room(input_) || out.accepted > out.keep ||
            out.proposed >= exec::kResidentDraftVerifyRows || out.accepted > out.proposed ||
            out.keep > out.accepted + 1U || out.stop != (out.status == exec::ResidentDraftVerifyStatus::stopped))
            return false;
        output_ = out;
        state_ = State::observed;
        return true;
    }

    template <class Commit>
    const exec::ResidentDraftVerifyOutput& commit(std::uint32_t keep, bool stop, Commit&& apply) {
        if (state_ != State::observed || !resident_verify_can_commit(output_, input_.lease, input_.frontier, keep))
            throw std::logic_error("resident verify commit is not an observed prefix");
        // If apply throws its publication state is unknown.
        state_ = State::retired;
        std::invoke(std::forward<Commit>(apply), keep);
        (void)publish_resident_verify(output_, input_.lease, input_.frontier, keep, stop);
        state_ = State::committed;
        return output_;
    }

    template <class Restore>
    void restore(Restore&& apply) {
        if (state_ != State::submitted && state_ != State::observed)
            throw std::logic_error("resident verify has no outstanding checkpoint");
        state_ = State::retired;
        std::invoke(std::forward<Restore>(apply));
        state_ = State::restored;
    }

    [[nodiscard]] State state() const noexcept { return state_; }

private:
    exec::ResidentDraftVerifyInput input_;
    exec::ResidentDraftVerifyOutput output_{};
    State state_ = State::prepared;
};

class VerifyWindowPlan {
public:
    static constexpr std::uint32_t max_width = exec::kResidentDraftVerifyRows;

    explicit VerifyWindowPlan(const RingPlan& ring, exec::ProgramKey target_key = {},
                              exec::VerifyFamily family = exec::VerifyFamily::dense);

    [[nodiscard]] std::span<const std::uint32_t> widths() const noexcept { return widths_; }
    // Finite warm set for exec::Compiler::warm(). Bucket 0 is reserved for
    // fixed-grid programs, so these keys use 1 + spec::context_bin(frontier).
    [[nodiscard]] std::span<const exec::ProgramKey> keys() const noexcept { return keys_; }
    [[nodiscard]] const exec::ProgramKey& key(std::uint32_t width, std::uint64_t frontier) const;
    [[nodiscard]] std::uint32_t row_limit(std::uint64_t frontier, std::uint32_t max_rows) const noexcept;

    [[nodiscard]] exec::StepBlock describe(std::uint32_t width, std::uint64_t frontier, std::uint32_t slot,
                                           std::uint32_t anchor, std::span<const std::uint32_t> drafts) const;

private:
    std::vector<std::uint32_t> widths_;
    std::vector<exec::ProgramKey> keys_;
};

struct DraftVerifyStep {
    spec::Decision decision{.rows = 0};
    std::array<exec::RowOut, VerifyWindowPlan::max_width> picks{};
    std::uint32_t kept = 0;
    bool stopped = false;

    [[nodiscard]] std::span<const exec::RowOut> committed_picks() const noexcept {
        return std::span(picks).first(kept);
    }
};

namespace detail {

[[nodiscard]] spec::Arbiter chance_arbiter(const VerifyWindowPlan& plan, spec::ChanceWindowTables tables);
void draft_confident_block(exec::DraftRunner& draft, std::uint32_t anchor, std::uint64_t frontier,
                           std::uint32_t k, std::vector<std::uint32_t>& ids, std::vector<float>& confidence);
void accept_verify(DraftVerifyStep& result, std::span<const std::uint32_t> drafts,
                   std::span<std::uint32_t> emitted);

}  // namespace detail

// CPU reference for one serialized greedy lane. The ring may contain a
// committed prompt. The anchor is the next input at ring.committed().
template <class WindowRow, class ConvolutionRow>
class DraftVerifyRunner {
public:
    using Ring = PositionRingReference<WindowRow, ConvolutionRow>;
    // Read committed state from the ring and earlier rows from the pending
    // outputs. Write one pick per physical row and one state image per valid
    // row. A stop pick ends publication at that row. Padding must be masked.
    using Verify = std::function<void(const exec::Program&, const exec::StepBlock&, const Ring&,
                                      std::span<exec::RowOut>, std::span<WindowRow>, std::span<ConvolutionRow>)>;

    DraftVerifyRunner(Ring& ring, std::uint32_t anchor, std::uint32_t slot, exec::DraftRunner& draft,
                      exec::Compiler& target, spec::ChanceWindowTables tables, Verify verify,
                      exec::ProgramKey target_key = {}, exec::VerifyFamily family = exec::VerifyFamily::dense)
        : ring_(ring), anchor_(anchor), slot_(slot), draft_(draft), target_(target), plan_(ring.plan(), target_key, family),
          arbiter_(detail::chance_arbiter(plan_, std::move(tables))), verify_(std::move(verify)) {
        if (!verify_ || draft_.declaration().kind != spec::DraftKind::block ||
            draft_.declaration().confidence.empty() || anchor_ == spec::kNoToken)
            throw std::invalid_argument("draft verify requires a target, an anchor and a confident P1 block");
    }

    DraftVerifyRunner(const DraftVerifyRunner&) = delete;
    DraftVerifyRunner& operator=(const DraftVerifyRunner&) = delete;

    [[nodiscard]] const VerifyWindowPlan& plan() const noexcept { return plan_; }

    [[nodiscard]] DraftVerifyStep step(std::uint32_t remaining, std::uint32_t max_rows = VerifyWindowPlan::max_width) {
        if (stopped_) return {.stopped = true};
        const auto frontier = ring_.committed();
        const auto limit = plan_.row_limit(frontier, max_rows);
        if (remaining == 0 || limit == 0) return {};
        if (ring_.staged_rows() != 0) throw std::logic_error("draft verify requires an idle target ring");

        draft_.start(anchor_, frontier);
        std::vector<std::uint32_t> proposals;
        std::vector<float> confidence;
        const auto depth = (remaining < limit ? remaining : limit) - 1U;
        detail::draft_confident_block(draft_, anchor_, frontier, depth, proposals, confidence);
        DraftVerifyStep result;
        spec::StepInput input{};
        input.remaining = remaining;
        input.max_rows = limit;
        input.context = frontier;
        input.model_confidence = confidence;
        result.decision = arbiter_.decide(input);
        const auto drafts = std::span(proposals).first(result.decision.k);
        const auto width = result.decision.rows;
        const auto desc = plan_.describe(width, frontier, slot_, anchor_, drafts);
        const auto& program = target_.get(plan_.key(width, frontier));
        const auto valid = drafts.size() + 1;
        std::array<WindowRow, VerifyWindowPlan::max_width> window{};
        std::array<ConvolutionRow, VerifyWindowPlan::max_width> convolution{};
        const auto window_rows = std::span(window).first(valid);
        const auto convolution_rows = std::span(convolution).first(valid);
        auto picks = std::span(result.picks).first(width);
        for (auto& pick : picks) pick = {spec::kNoToken, 0.0F, 0.0F, exec::RowStatus::masked};
        verify_(program, desc, ring_, picks, window_rows, convolution_rows);

        std::array<std::uint32_t, VerifyWindowPlan::max_width> emitted{};
        detail::accept_verify(result, drafts, emitted);
        const auto kept_ids = std::span(emitted).first(result.kept);
        ring_.stage(window_rows, convolution_rows);
        try {
            // P1 may need to catch up its own state. If it fails, the target's
            // old live range remains published and the same anchor can retry.
            draft_.accept(kept_ids);
        } catch (...) {
            ring_.rollback_staged();
            throw;
        }
        ring_.commit_staged(result.kept);
        anchor_ = kept_ids.back();
        stopped_ = result.stopped;
        arbiter_.observe({.source = result.decision.source, .proposed = result.decision.k,
                          .accepted = result.kept - 1U, .rows = width, .context = frontier}, kept_ids);
        return result;
    }

private:
    Ring& ring_;
    std::uint32_t anchor_;
    std::uint32_t slot_;
    exec::DraftRunner& draft_;
    exec::Compiler& target_;
    const VerifyWindowPlan plan_;
    spec::Arbiter arbiter_;
    Verify verify_;
    bool stopped_ = false;
};

}  // namespace strix::session
