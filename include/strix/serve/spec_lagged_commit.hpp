#pragma once

// Lagged commit of the served speculative round (STRIX_SPEC_LAGGED_COMMIT, EXACT, default off).
//
// Round N's reply (picks, device greedy prefixes) lands in one of two pinned reply slots. With the switch on, the
// host may enqueue round N+1 from the device-resident next inputs before it reads round N, and reads round N only
// afterwards. Committed token ids stay bitwise those of the synchronous path: the device prefix is the same accept
// decision, and a lane the host later finds stopped inside round N has its round N+1 window cancelled (keep 0)
// through CohortBackend::commit_or_abort, which only a backend with aborts_verify_lanes() accepts.
//
// LaggedCommitGate decides, before the next round is enqueued, whether the unread round may stay in flight. It
// blocks (reads synchronously) when: the lag bound is reached, a stop can fire in the window and the backend
// cannot cancel the overrun, max-tokens ends inside the window, cohort membership changes, an error is pending,
// or the device path does not cover the round. This file is backend-neutral and host-testable.

#include "strix/attn/decode_plan.hpp"
#include "strix/env_flags.hpp"
#include "strix/exec/device_epoch.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace strix::serve {

// Input id of a lagged round's row whose value the device resolves from the unread round before it (the anchor at
// committed + keep_N and the draft rows of the device ring). The host never commits it: the round's resolved inputs
// replace it when the round is read (CohortBackend::resident_round_inputs).
inline constexpr std::uint32_t kLagPlaceholderId = 0xFFFFFFFFU;

inline bool spec_lagged_commit_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SPEC_LAGGED_COMMIT", false, EnvFlagMatch::exact);
    return enabled;
}

// Startup admission is profile independent. Round-specific rollback, budget
// and membership checks still belong to decide() after admission.
[[nodiscard]] constexpr const char* lagged_commit_decline(bool drafts, bool lane_spec,
                                                           bool resident_greedy) noexcept {
    if (!drafts) return "drafts-disabled";
    if (lane_spec) return "lane-speculation";
    if (!resident_greedy) return "resident-continuation-unavailable";
    return nullptr;
}

enum class LagBlock : unsigned { none, lag_bound, stop_window, max_tokens, membership, error, uncovered, band_edge };
inline constexpr unsigned kLagBlockCount = static_cast<unsigned>(LagBlock::band_edge) + 1U;

[[nodiscard]] constexpr const char* lag_block_name(LagBlock block) noexcept {
    switch (block) {
    case LagBlock::none: return "none";
    case LagBlock::lag_bound: return "lag_bound";
    case LagBlock::stop_window: return "stop_window";
    case LagBlock::max_tokens: return "max_tokens";
    case LagBlock::membership: return "membership";
    case LagBlock::error: return "error";
    case LagBlock::uncovered: return "uncovered";
    case LagBlock::band_edge: return "band_edge";
    }
    return "unknown";
}

// What the host knows about the cohort when it is about to enqueue the next round.
struct LagRoundView {
    bool covered = false;              // the device prepared the next round's inputs (accepted, bonus, draft input)
    bool error = false;                // a failed decision or submission is pending
    bool membership_changes = false;   // an admit or evict happens before the next round
    bool stop_tokens = false;          // some lane has EOS / stop ids that can fire on any token
    bool rollback = false;             // the backend cancels whole verify windows (aborts_verify_lanes)
    // A stop only the host can see (a stop string) can fire in the window. The device then commits the epoch
    // in flight before the host can cancel it, so lagging needs overrun_rollback: the backend truncates
    // position / KV and resumes from the preserved recurrent bank (LaneEpochContinuation::resume_after_rollback).
    // A backend without that leaves overrun_rollback false and the gate blocks.
    bool host_stops = false;
    bool overrun_rollback = false;
    unsigned min_tokens_left = ~0U;    // smallest remaining max-tokens budget over the lanes (committed view)
    unsigned window_rows = 0U;         // rows one round can commit per lane (draft + bonus)
    bool plan_by_band = false;         // the backend's attention plan / graph key reads the host context band
    unsigned plan_last_key = 0U;       // max over lanes of the committed attention end (exclusive)
};

// The attention plan of a round is a function of attn::DecodeRequestShape, whose only position-dependent input is
// last_key (max exclusive end over lanes) through context_band(). With `unread` rounds in flight, each lane's end
// for the next round lies in [committed_end, committed_end + (unread + 1) * window_rows]; context_band is monotone,
// so if the band of the lower and the upper bound of the max agree, every keep (0..window per unread round and
// lane) yields the same band, graph key, key bound and plan as the host upper bound.
[[nodiscard]] constexpr unsigned lag_plan_upper_key(unsigned committed_last_key, unsigned unread,
                                                    unsigned window_rows) noexcept {
    const auto span = std::uint64_t{unread + 1U} * window_rows;
    const auto end = std::uint64_t{committed_last_key} + span;
    return end > UINT32_MAX ? UINT32_MAX : static_cast<unsigned>(end);
}

[[nodiscard]] constexpr bool lag_plan_band_stable(unsigned committed_last_key, unsigned unread,
                                                  unsigned window_rows) noexcept {
    attn::DecodeRequestShape lo, hi;
    lo.last_key = committed_last_key;
    hi.last_key = lag_plan_upper_key(committed_last_key, unread, window_rows);
    return committed_last_key != 0U && lo.context_band() == hi.context_band();
}

// The reply waits of one synchronous resident round on this thread (P3a: a read counts as a fence wait only when
// the host really blocked). begin() before the round; wait_reply() notes each read; blocked() is true when a read
// blocked or none was noted (a backend that does not report counts as waited).
class ResidentReplyWaits {
public:
    void begin() noexcept {
        seen_ = false;
        blocked_ = false;
    }
    void note(bool blocked) noexcept {
        seen_ = true;
        blocked_ = blocked_ || blocked;
    }
    [[nodiscard]] bool blocked() const noexcept { return !seen_ || blocked_; }

private:
    bool seen_ = false, blocked_ = false;
};

[[nodiscard]] inline ResidentReplyWaits& resident_reply_waits() noexcept {
    static thread_local ResidentReplyWaits waits;
    return waits;
}

class LaggedCommitGate {
public:
    static constexpr unsigned kSlots = 2U;  // double-buffered reply slots

    // lag_bound: consecutive lagged rounds before one synchronous read (bounds host/device drift).
    explicit LaggedCommitGate(bool enabled, unsigned lag_bound = 64U) noexcept : enabled_(enabled), bound_(lag_bound) {}

    // Decision for the round that is enqueued next while unread() rounds are in flight.
    [[nodiscard]] LagBlock decide(const LagRoundView& view) const noexcept {
        if (!enabled_ || bound_ == 0U || !view.covered) return LagBlock::uncovered;
        if (view.error) return LagBlock::error;
        if (view.membership_changes) return LagBlock::membership;
        if (unread_ >= kSlots || streak_ >= bound_) return LagBlock::lag_bound;
        // The unread rounds can end a budget, which would make the next round an overrun.
        if (view.min_tokens_left <= unread_ * view.window_rows) return LagBlock::max_tokens;
        if (view.stop_tokens && !view.rollback) return LagBlock::stop_window;
        if (view.host_stops && !view.overrun_rollback) return LagBlock::stop_window;
        if (view.plan_by_band && !lag_plan_band_stable(view.plan_last_key, unread_, view.window_rows))
            return LagBlock::band_edge;
        return LagBlock::none;
    }

    // A round was enqueued into the free reply slot.
    unsigned enqueued() {
        if (unread_ >= kSlots) throw std::logic_error("lagged commit: no free reply slot");
        const unsigned slot = head_;
        head_ = (head_ + 1U) % kSlots;
        ++unread_;
        return slot;
    }

    // The oldest unread round was read; `blocked` is true when the host waited on its fence.
    unsigned consumed(bool blocked) {
        if (unread_ == 0U) throw std::logic_error("lagged commit: no reply in flight");
        const unsigned slot = (head_ + kSlots - unread_) % kSlots;
        --unread_;
        ++rounds_;
        if (blocked) {
            ++fence_waits_;
            streak_ = 0U;
        } else {
            ++streak_;
        }
        return slot;
    }

    // A failed submission or read dropped every unread round.
    void drop_unread() noexcept {
        unread_ = 0U;
        streak_ = 0U;
    }

    [[nodiscard]] unsigned unread() const noexcept { return unread_; }
    // The reply slot the next enqueued() returns.
    [[nodiscard]] unsigned next_slot() const noexcept { return head_; }
    [[nodiscard]] bool enabled() const noexcept { return enabled_; }
    [[nodiscard]] std::uint64_t rounds() const noexcept { return rounds_; }
    [[nodiscard]] std::uint64_t fence_waits() const noexcept { return fence_waits_; }

private:
    bool enabled_;
    unsigned bound_;
    unsigned head_ = 0U, unread_ = 0U, streak_ = 0U;
    std::uint64_t rounds_ = 0U, fence_waits_ = 0U;
};

// ---- Lane speculation over the device epoch packet pair (strix/exec/device_epoch.hpp) ----
//
// A lone speculating lane's round is one device epoch: its verify window (the anchor row, then the draft rows,
// each the child of the row before) is the packet of epoch t in slot t & 1. The two packet slots are the two
// reply slots of LaggedCommitGate, so the gate's rule "a slot is rewritten only after its round was read" is the
// packet rule "an epoch's inputs are written only after the completion of the slot's previous epoch was read".
//
// Synchronous epoch: the host writes its committed position and token ids. Continuation (lagged) epoch: the host
// does not know what the unread epoch keeps, so every row carries kLagPlaceholderId under
// device_epoch_device_inputs and the device resolves token id, position and ring cursor from the carry the
// unread epoch leaves in its own slot (never from anything stored into the slot the host is writing); the
// positions and the ring cursor the host writes are then its bounds (highest reachable position, cursor of the
// last epoch it read), which is what the range checks and the plan band need. Committed ids are read from the
// completion and the output ring only, in epoch order, so they are the synchronous ones.
//
// Overruns. An epoch in flight behind one that must not be continued is an overrun. There are two kinds:
//
//   - Device-known (the epoch before it committed a stop id, or prepared no continuation): that epoch left no
//     carry, so the overrun resolves no input, executes no row and keeps nothing. Its result is `cancelled`
//     with keep == 0 and overrun_rows == 0; a completion that reports rows is an error. Position, KV and the
//     output ring did not move and the recurrent state is the same state, but it changed bank: the row-less
//     epoch is a zero-row commit into the other bank like every epoch (exec/device_epoch.hpp, "Recurrent
//     bank"). The caller continues or ends the lane as it would have synchronously, and its next epoch reads
//     the bank after one more flip. prepare() refuses a continuation behind such an epoch: there is nothing
//     to continue from.
//
//   - Host-cancelled (cancel_in_flight(): a stop string or a client cancel the device cannot see): the device
//     had a carry and ran the epoch, so it may have committed rows: the output ring advanced, KV rows were
//     written past the last epoch the host kept and the recurrent state was committed into the other bank. This is a result, not
//     an error: `cancelled` with keep == 0, overrun_rows == what the device committed, and ring_begin /
//     ring_end naming the ring entries the host discards (the ring cursor is not rewound; those entries are
//     dead). The class then holds a pending LaneEpochRollback and refuses every prepare() until the caller
//     either
//       * calls resume_after_rollback() (no epoch unread, rollback().bank_valid): the caller truncates the
//         lane's position and KV by rollback().rows, back to the committed end of the last epoch it kept
//         (where the synchronous path stands), and the next epoch must be synchronous and read
//         rollback().bank, the recurrent bank the first committing overrun epoch read, which that epoch did
//         not write (it committed into the other bank), so it still holds the state at that end; or
//       * restores the lane from its own checkpoint, drains the device and calls resync(ring). This is the
//         only way out when bank_valid is false: a second cancelled epoch ran after one that committed rows
//         and wrote into the preserved bank.
//     A host that reads and examines each epoch before it launches another has at most one epoch in flight
//     when it cancels, so bank_valid holds. A lane with host-side stops may lag only on a backend that
//     implements this (LagRoundView::overrun_rollback); otherwise the gate blocks and no overrun exists.
//
// Errors. A result with `error` set (or a prepare()/consume() refusal for a pending fault) leaves the lane
// faulted: the gate already advanced, so nothing but resync() may follow.
static_assert(kLagPlaceholderId == exec::kDeviceEpochDeviceInput);
static_assert(LaggedCommitGate::kSlots == exec::kDeviceEpochSlots);

// One lane's verify window for the next epoch, as the host sees it.
struct LaneEpochWindow {
    std::uint32_t lane = 0;
    std::uint64_t committed_end = 0;            // host-committed position of the anchor row
    std::uint32_t rows = 0;                     // anchor + drafts
    std::uint32_t window_rows = 0;              // rows one epoch can commit (LagRoundView::window_rows)
    std::span<const std::uint32_t> tokens;      // host ids of the rows; unused by a continuation epoch
};

struct LaneEpochLaunch {
    std::uint64_t epoch = 0;
    std::uint32_t slot = 0, width = 0;
    bool continuation = false;
    exec::DeviceEpochGraphKey graph;
};

struct LaneEpochResult {
    std::uint64_t epoch = 0;
    std::uint32_t slot = 0;
    std::uint32_t keep = 0;                     // rows the lane commits (accepted_rows); 0 for an overrun
    // Output ring range of this epoch: the committed ids, or for a host-cancelled overrun the entries to discard.
    std::uint64_t ring_begin = 0, ring_end = 0;
    bool stopped = false;                       // a committed row selected a stop id
    bool cancelled = false;                     // overrun (device-known or host-cancelled): keep is 0
    std::uint32_t overrun_rows = 0;             // rows a host-cancelled overrun committed on the device
    bool continues = false;                     // the device prepared the next epoch's inputs
    const char* error = nullptr;                // completion inconsistency; only resync() may follow
};

// What a host cancel left to undo (see "Overruns" above). `required` stays set until resume_after_rollback()
// or resync().
struct LaneEpochRollback {
    bool required = false;                      // a host-cancelled overrun committed rows
    bool bank_valid = false;                    // `bank` still holds the recurrent state before the overrun
    std::uint32_t bank = 0;                     // recurrent bank parity the next synchronous epoch must read
    std::uint64_t rows = 0;                     // rows to truncate from the lane's position and KV
    std::uint64_t ring_begin = 0, ring_end = 0; // discarded output ring entries
};

class LaneEpochContinuation {
public:
    explicit LaneEpochContinuation(bool enabled, unsigned lag_bound = 64U, std::uint64_t execution_identity = 0U) noexcept
        : gate_(enabled, lag_bound), identity_(execution_identity) {}

    [[nodiscard]] LagBlock decide(const LagRoundView& view) const noexcept { return gate_.decide(view); }
    [[nodiscard]] unsigned unread() const noexcept { return gate_.unread(); }
    [[nodiscard]] std::uint64_t next_epoch() const noexcept { return epoch_; }
    [[nodiscard]] std::uint64_t ring() const noexcept { return ring_; }
    [[nodiscard]] const LaggedCommitGate& gate() const noexcept { return gate_; }
    // The epoch in flight (if any) is an overrun; a continuation behind it is refused.
    [[nodiscard]] bool cancelling() const noexcept { return cancel_next_; }
    [[nodiscard]] bool faulted() const noexcept { return faulted_; }
    [[nodiscard]] const LaneEpochRollback& rollback() const noexcept { return rollback_; }

    // Write the inputs of the next epoch into its slot. `continuation` is the caller's decide() == none with one
    // epoch unread; a synchronous epoch requires none unread. `selectors.flags` and `output_ring_seq` are set
    // here. The bank parity is the caller's to state and alternates per launched epoch, kept rows or not: an
    // epoch must read the bank the epoch launched before it committed into, which is checked here (after a
    // rollback: the preserved bank; after resync() or before the first epoch: the caller's choice). The pair
    // must have been zeroed by exec::init_device_epoch_pair before this lane's epoch 0. Returns the refusal
    // or the packet error (nothing may be launched) or nullptr.
    [[nodiscard]] const char* prepare(exec::DeviceEpochPair& pair, const LaneEpochWindow& window,
                                      exec::DeviceEpochSelectors selectors, const exec::DeviceEpochLimits& limits,
                                      bool continuation) noexcept {
        prepared_ = false;
        if (faulted_) return "lane epoch failed and needs a resync";
        if (gate_.unread() >= LaggedCommitGate::kSlots) return "lane epoch slot still holds an unread epoch";
        if (continuation ? gate_.unread() == 0U : gate_.unread() != 0U)
            return continuation ? "lane epoch continuation has no epoch in flight"
                                : "synchronous lane epoch with an epoch in flight";
        // The epoch in flight is an overrun: it keeps nothing and leaves no carry to continue from.
        if (continuation && cancel_next_) return "lane epoch continuation behind a cancelled epoch";
        if (rollback_.required) return "lane epoch rollback is pending";
        if (resume_bank_required_ && selectors.gdn_bank_parity != resume_bank_)
            return "lane epoch after a rollback must read the preserved bank";
        if (!resume_bank_required_ && state_bank_known_ && selectors.gdn_bank_parity != state_bank_)
            return "lane epoch must read the bank the epoch before it committed into";
        if (window.rows == 0U || window.rows > exec::kDeviceEpochMaxRows) return "lane epoch window rows are invalid";
        if (!continuation && window.tokens.size() != window.rows) return "lane epoch window ids differ from its rows";
        if (epoch_ == 0U)
            for (const auto& slot : pair.slot)
                if (slot.completion.sequence != 0U || slot.carry.sequence != 0U)
                    return "lane epoch pair was not initialised";
        std::uint32_t lanes[exec::kDeviceEpochMaxRows]{};
        std::uint64_t positions[exec::kDeviceEpochMaxRows]{};
        std::uint32_t tokens[exec::kDeviceEpochMaxRows]{};
        std::uint8_t parents[exec::kDeviceEpochMaxRows]{};
        // Highest anchor position the unread epochs can leave: each commits at most window_rows.
        const auto base = window.committed_end + std::uint64_t{gate_.unread()} * window.window_rows;
        for (std::uint32_t r = 0; r < window.rows; ++r) {
            lanes[r] = window.lane;
            positions[r] = base + r;
            tokens[r] = continuation ? kLagPlaceholderId : window.tokens[r];
            parents[r] = r == 0U ? exec::kDeviceEpochNoParent : static_cast<std::uint8_t>(r - 1U);
        }
        selectors.flags = continuation ? static_cast<std::uint32_t>(exec::device_epoch_device_inputs) : 0U;
        selectors.output_ring_seq = ring_;
        const auto slot = exec::device_epoch_slot(epoch_);
        const exec::DeviceEpochRows rows{{lanes, window.rows}, {positions, window.rows}, {tokens, window.rows},
                                         {parents, window.rows}};
        if (const auto* error = exec::write_device_epoch_packet(pair.slot[slot], epoch_, rows, selectors, limits))
            return error;
        prepared_ = true;
        continuation_ = continuation;
        return nullptr;
    }

    // The prepared epoch was enqueued. The graph is the (width, slot) member of the execution's epoch graphs.
    LaneEpochLaunch launched(const exec::DeviceEpochPair& pair) {
        if (!prepared_) throw std::logic_error("lane epoch: launch without a prepared packet");
        const auto slot = exec::device_epoch_slot(epoch_);
        // Checked before the gate advances, so a refusal leaves the lane as it was.
        if (gate_.next_slot() != slot) throw std::logic_error("lane epoch: reply slot differs from the epoch slot");
        (void)gate_.enqueued();
        prepared_ = false;
        resume_bank_required_ = false;
        const auto& packet = pair.slot[slot];
        // Every epoch commits into the other bank (a zero-row commit too): the next one reads that bank.
        state_bank_ = packet.header.gdn_bank_parity ^ 1U;
        state_bank_known_ = true;
        LaneEpochLaunch launch{epoch_, slot, packet.header.width, continuation_,
                               exec::device_epoch_graph_key(identity_, packet)};
        ++epoch_;
        return launch;
    }

    // Epoch number of the oldest unread epoch (unread() != 0).
    [[nodiscard]] std::uint64_t oldest() const noexcept { return epoch_ - gate_.unread(); }

    // True when the oldest unread epoch stored its completion: a non-blocking acquire probe of the device
    // section, safe to poll. It lets the host skip the epoch's fence wait; it never replaces the fence.
    [[nodiscard]] bool ready(const exec::DeviceEpochPair& pair) const noexcept {
        return gate_.unread() != 0U &&
               exec::device_epoch_completion_visible(pair.slot[exec::device_epoch_slot(oldest())], oldest());
    }

    // Read the oldest unread epoch; `blocked` is true when the host waited on its fence. Epochs are read in
    // order, so the ring cursor before this epoch is the one after the epoch read last.
    LaneEpochResult consume(const exec::DeviceEpochPair& pair, bool blocked) {
        if (gate_.unread() == 0U) throw std::logic_error("lane epoch: no epoch in flight");
        LaneEpochResult result;
        result.epoch = oldest();
        result.slot = exec::device_epoch_slot(result.epoch);
        if (faulted_) {
            result.error = "lane epoch failed and needs a resync";
            return result;
        }
        const auto& packet = pair.slot[result.slot];
        exec::DeviceEpochCompletion record{};
        exec::DeviceEpochCarry carry{};
        auto header = packet.header;
        header.output_ring_seq = ring_;  // a continuation epoch stated the host's bound
        if (header.epoch != result.epoch) result.error = "lane epoch slot holds another epoch";
        else if (!exec::read_device_epoch_completion(packet, result.epoch, record, &carry))
            result.error = "lane epoch completion is not visible";
        else if ((result.error = exec::device_epoch_completion_error(header, record)) == nullptr)
            result.error = exec::device_epoch_carry_completion_error(record, carry);
        if (gate_.consumed(blocked) != result.slot && result.error == nullptr)
            result.error = "lane epoch reply slot differs from the epoch slot";
        result.cancelled = cancel_next_;
        if (result.error == nullptr && result.cancelled && !host_cancel_ && record.accepted_rows != 0U)
            result.error = "lane epoch overrun committed rows";  // it had no carry: the device broke the contract
        if (result.error != nullptr) {
            faulted_ = true;
            return result;
        }
        result.ring_begin = ring_;
        result.ring_end = record.output_ring_seq;
        ring_ = record.output_ring_seq;
        if (result.cancelled) {
            result.overrun_rows = record.accepted_rows;
            if (record.accepted_rows != 0U) {
                if (!rollback_.required) {
                    // The first committing overrun: the bank it read is untouched (it wrote the other one).
                    rollback_ = LaneEpochRollback{true, true, header.gdn_bank_parity, 0U, result.ring_begin, 0U};
                } else {
                    rollback_.bank_valid = false;
                }
                rollback_.rows += record.accepted_rows;
                rollback_.ring_end = result.ring_end;
            } else if (rollback_.required) {
                // A zero-row commit still stores the state into the other bank, which is the preserved one.
                rollback_.bank_valid = false;
            }
        } else {
            result.keep = record.accepted_rows;
            result.stopped = record.stop_rows != 0U;
            result.continues = record.next_active_rows != 0U && !result.stopped;
        }
        // An epoch already in flight behind one that did not continue is an overrun; behind a host cancel it
        // stays a host-cancelled one.
        cancel_next_ = gate_.unread() != 0U && !result.continues;
        host_cancel_ = host_cancel_ && cancel_next_;
        return result;
    }

    // The host found a stop the device did not report (a stop string, a client cancel) in what it has read:
    // every epoch in flight is a host-cancelled overrun (see "Overruns"). With none in flight this is a no-op:
    // a synchronous epoch that was already read is not undone here.
    void cancel_in_flight() noexcept {
        cancel_next_ = gate_.unread() != 0U;
        host_cancel_ = cancel_next_;
    }

    // The caller truncated the lane's position and KV by rollback().rows. Valid with no epoch unread and a
    // preserved bank; the returned record names the bank the next (synchronous) epoch must read, which
    // prepare() then enforces. Throws otherwise: the caller restores its checkpoint and calls resync().
    LaneEpochRollback resume_after_rollback() {
        if (faulted_ || !rollback_.required || gate_.unread() != 0U)
            throw std::logic_error("lane epoch: no completed rollback to resume from");
        if (!rollback_.bank_valid) throw std::logic_error("lane epoch: the rollback bank was overwritten");
        const auto done = rollback_;
        rollback_ = {};
        resume_bank_ = done.bank;
        resume_bank_required_ = true;
        return done;
    }

    // A failed submission or read, or a rollback the bank cannot serve: every unread epoch is dropped and the
    // pending cancel, rollback and fault are cleared. The device must be drained (and the lane's state
    // restored by its owner) before the next prepare(); epoch numbering continues (the gate keeps its head),
    // so the next epoch still owns slot epoch & 1. `ring` is the cursor the drained device holds.
    void resync(std::uint64_t ring) noexcept {
        gate_.drop_unread();
        prepared_ = false;
        cancel_next_ = false;
        host_cancel_ = false;
        faulted_ = false;
        resume_bank_required_ = false;
        state_bank_known_ = false;  // the owner restored the state: it names the bank of the next epoch
        rollback_ = {};
        ring_ = ring;
    }

private:
    LaggedCommitGate gate_;
    std::uint64_t identity_;
    std::uint64_t epoch_ = 0U, ring_ = 0U;
    bool prepared_ = false, continuation_ = false, cancel_next_ = false, host_cancel_ = false, faulted_ = false;
    bool resume_bank_required_ = false, state_bank_known_ = false;
    std::uint32_t resume_bank_ = 0U, state_bank_ = 0U;
    LaneEpochRollback rollback_;
};

}  // namespace strix::serve
