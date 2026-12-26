#pragma once

#include "strix/spec/device_accept.hpp"
#include "strix/recur/slot_commit.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"

#include <array>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_WINDOW_ACCEPT_HD __host__ __device__
#else
#define STRIX_WINDOW_ACCEPT_HD
#endif

namespace strix::spec {

struct DeviceWindowAcceptPlan {
    std::uint64_t next_position = 0;
    std::uint32_t next_input = 0;
    std::uint32_t accepted = 0;
    GdnRowSpanControl commit;
    bool terminal = true;
};

// Use after prefix resolution, before committing the pending input.
// first_position is the absolute target draw position of verify row zero.
template<unsigned M, class FullRow>
STRIX_WINDOW_ACCEPT_HD constexpr DeviceAcceptSlot resolve_window_bonus(
    std::uint32_t accepted, std::uint32_t round, const BonusSummary<M>* rows,
    BonusPolicy policy, std::uint64_t key, std::uint64_t first_position, FullRow full) {
    const double u = policy.sampled ? speculation_rng_detail::uniform(
        key, first_position + accepted, SpeculationRandomDrawClass::serial_target) : 0.0;
    const auto token = deferred_bonus(rows, accepted, policy, u, full);
    return {accepted, token, token, round};
}

// A prepared row contains the final positive probabilities in reference
// order. For policies with side effects or rejection, the incumbent decision
// must already have run and its result is authoritative.
struct PreparedBonusRow {
    const std::uint32_t* tokens;
    const double* probabilities;
    std::uint32_t count;
    std::uint32_t selection;
};

struct PreparedBonusFallback {
    const PreparedBonusRow* rows;
    BonusPolicy policy;

    STRIX_WINDOW_ACCEPT_HD constexpr std::uint32_t operator()(std::uint32_t k, double u) const {
        const auto& row = rows[k];
        if (!row.count || !policy.sampled || policy.masked || policy.penalties || policy.logprobs || policy.residual)
            return row.selection;
        double cumulative = 0;
        for (std::uint32_t j = 0; j < row.count; ++j) {
            cumulative += row.probabilities[j];
            if (u < cumulative) return row.tokens[j];
        }
        return row.tokens[row.count - 1];
    }
};

template<unsigned M>
STRIX_WINDOW_ACCEPT_HD constexpr void capture_bonus_row_into(
    PreparedBonusRow row, BonusPolicy policy, BonusSummary<M>& summary) {
    summary = {};
    if (!policy.eligible()) return;
    if (!policy.sampled) summary.capture_argmax(row.selection);
    else for (std::uint32_t j = 0; j < row.count; ++j)
        summary.observe(row.tokens[j], row.probabilities[j]);
}

template<unsigned M>
STRIX_WINDOW_ACCEPT_HD constexpr BonusSummary<M> capture_bonus_row(
    PreparedBonusRow row, BonusPolicy policy) {
    BonusSummary<M> summary{};
    capture_bonus_row_into(row, policy, summary);
    return summary;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
// Standalone adapter for already prepared verify distributions. Launch
// one thread per row, including the final row without a draft.
template<unsigned M>
__global__ void capture_bonus_kernel(const PreparedBonusRow* rows, BonusPolicy policy,
                                     BonusSummary<M>* summaries, std::uint32_t count) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) capture_bonus_row_into(rows[i], policy, summaries[i]);
}

// One thread per window. Producers can instead call observe directly in
// their verify walk and resolve_window_bonus inside the acceptance kernel.
template<unsigned M>
__global__ void resolve_bonus_kernel(const std::uint32_t* accepted, std::uint32_t round,
    const BonusSummary<M>* summaries, const PreparedBonusRow* rows, BonusPolicy policy,
    std::uint64_t key, std::uint64_t position, DeviceAcceptSlot* output) {
    if (blockIdx.x == 0 && threadIdx.x == 0)
        *output = resolve_window_bonus(*accepted, round, summaries, policy, key, position,
                                      PreparedBonusFallback{rows, policy});
}

// Bind once per window. Both launches use the same policy and stream.
// The caller owns storage through resolution and checks launch errors.
template<unsigned M, class Stream>
struct DeferredBonusWindow {
    const PreparedBonusRow* rows;
    BonusSummary<M>* summaries;
    Stream stream;
    BonusPolicy policy;

    DeferredBonusWindow(const PreparedBonusRow* prepared, BonusSummary<M>* scratch,
                        Stream queue, BonusPolicy request)
        : rows(prepared), summaries(scratch), stream(queue), policy(request) {
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
        policy.enabled = deferred_bonus_enabled() && summaries;
#endif
    }

    void capture(std::uint32_t count) const {
        if (policy.eligible() && count)
            capture_bonus_kernel<M><<<(count + 31U) / 32U, 32, 0, stream>>>(rows, policy, summaries, count);
    }

    void resolve(const std::uint32_t* accepted, std::uint32_t round, std::uint64_t key,
                 std::uint64_t position, DeviceAcceptSlot* output) const {
        resolve_bonus_kernel<M><<<1, 1, 0, stream>>>(accepted, round, summaries, rows, policy, key, position, output);
    }
};
#endif

// Select's first member is the draft ID, its second is the target ID. It
// must supply target[keep-1] even when that row has no matching draft input.
template<class Select>
STRIX_WINDOW_ACCEPT_HD constexpr DeviceWindowAcceptPlan plan_device_window_accept(
    std::uint64_t position, std::size_t drafts, std::uint32_t rows, std::uint32_t budget,
    bool prior_terminal, GdnRowSpanControl previous, Select select, DeviceWindowStops stop) {
    const auto limit = rows < budget ? rows : budget;
    const auto keep = prior_terminal ? 0U : static_cast<std::uint32_t>(
        greedy_verified_row_count(drafts, limit, select, stop));
    DeviceWindowAcceptPlan plan;
    plan.next_position = position + keep;
    plan.commit = recur::commit_gdn_slot_prefix(previous, keep);
    if (keep != 0U) {
        plan.accepted = keep - 1U;
        plan.next_input = select(keep - 1U).second;
        plan.terminal = keep == budget || stop(plan.next_input);
    }
    return plan;
}

// The outer scheduler can truncate or discard a prepared prefix. Its
// shorter commit takes precedence and invalidates the device continuation.
constexpr bool can_use_device_window_seed(const DeviceWindowAcceptPlan& plan, std::uint32_t keep) noexcept {
    return keep != 0U && keep == plan.commit.pending_rows && !plan.terminal;
}

// A position in the target session refers to the pending input; the MTP
// cache row for that input is at the preceding position.
struct MtpContinuationPacket {
    DeviceWindowAcceptPlan plan;
    std::uint64_t epoch = 0;
    std::uint64_t predictor_position = 0;
};

// Each lane owns its reply span, recurrent bank and advancing frontier.
// The same operation serves a standalone window and one lane of a cohort.
template<class Select>
STRIX_WINDOW_ACCEPT_HD constexpr MtpContinuationPacket plan_device_window_packet(
    std::uint64_t position, std::uint64_t epoch, std::uint32_t pending,
    std::size_t drafts, std::uint32_t rows, std::uint32_t budget,
    GdnRowSpanControl previous, Select select, DeviceWindowStops stop) {
    const auto plan = plan_device_window_accept(position, drafts, rows, budget,
        stop(pending), previous, select, stop);
    return {plan, epoch, plan.next_position - static_cast<std::uint64_t>(plan.next_position != 0U)};
}

struct MtpContinuationRead {
    const MtpContinuationPacket* packet = nullptr;
    std::uint64_t epoch = 0;
    std::uint32_t token = 0;
    GdnRowSpanControl commit{};
};

STRIX_WINDOW_ACCEPT_HD constexpr bool mtp_continuation_matches(
    MtpContinuationRead next, std::uint64_t predictor_position) noexcept {
    return next.packet && next.epoch != 0U && next.packet->epoch == next.epoch &&
        !next.packet->plan.terminal && next.commit.pending_rows != 0U &&
        next.packet->plan.commit.pending_rows == next.commit.pending_rows &&
        next.packet->plan.commit.pending_slot == next.commit.pending_slot &&
        next.packet->predictor_position == predictor_position &&
        next.packet->plan.next_position != 0U && next.packet->plan.next_position - 1U == predictor_position &&
        next.packet->plan.next_input == next.token;
}

constexpr bool mtp_continuation_agrees(const MtpContinuationPacket& actual,
    const MtpContinuationPacket& expected, bool check_bank) noexcept {
    return actual.epoch == expected.epoch && actual.predictor_position == expected.predictor_position &&
        actual.plan.next_position == expected.plan.next_position && actual.plan.next_input == expected.plan.next_input &&
        actual.plan.accepted == expected.plan.accepted && actual.plan.terminal == expected.plan.terminal &&
        actual.plan.commit.pending_rows == expected.plan.commit.pending_rows &&
        (!check_bank || actual.plan.commit.pending_slot == expected.plan.commit.pending_slot);
}

// Two slots per session, spanning window shapes. A busy slot is still held by
// a device reader or by feedback awaiting collection. Epoch 0 is reserved.
class MtpContinuationEpochs {
public:
    struct Reservation { std::size_t slot; std::uint64_t epoch; };

    [[nodiscard]] constexpr Reservation reserve(const std::array<bool, 2>& busy) noexcept {
        for (std::size_t n = 0; n < busy.size(); ++n) {
            const auto idx = (next_slot_ + n) % busy.size();
            if (!busy[idx]) {
                if (++epoch_ == 0U) ++epoch_;
                next_slot_ = (idx + 1U) % busy.size();
                return {idx, epoch_};
            }
        }
        return {0U, 0U};
    }

    explicit constexpr MtpContinuationEpochs(std::uint64_t epoch = 0) : epoch_(epoch) {}

private:
    std::uint64_t epoch_;
    std::size_t next_slot_ = 0;
};

} // namespace strix::spec

#undef STRIX_WINDOW_ACCEPT_HD
