#pragma once

#include "strix/deepseek41_batch_forward.hpp"
#include "strix/pair/control_channel.hpp"

#include <algorithm>
#include <iterator>

namespace strix::deepseek41::serve_control {

enum class Command : std::uint32_t { step = 2, heartbeat = 3, shutdown = 4, prefill = 5, import_state = 6, prefill_unit = 7, quiesce = 8,
    session = 9,
    prefill_group = 10  // several short prompts as ONE group pass (STRIX_SERVE_PREFILL_GROUP): see device_prefill_group
};
struct Control {
    std::uint32_t magic = 0x32425344U;  // "DSB2"
    std::uint32_t command = 0;
    std::uint64_t round = 0;
    std::uint32_t rows = 0, resets = 0;  // resets: bit s = reset slot s before the step
    BatchRow row[BatchForward::max_rows]{};
    // The previous protocol used this space for the startup hello; preserve the operation offsets.
    std::uint64_t ack_round = strix::pair::kNoRound;
    std::uint32_t rank = 0;
    std::uint32_t reserved_hello[9]{};
    // KV pool: rank 0's reserve/release operations since the last step, in order (op = kind << 30 | slot << 24 |
    // positions; kind 1 release, 2 reserve), replayed by rank 1 before the step
    std::uint32_t reserved_pool = 0, ops = 0;
    std::uint32_t op[63]{};  // 63: the block keeps 512 bytes with the scheduler fields
    // prefill: slot, prompt tokens (they follow in exchanges of kTokensPerMessage), the cache's resume boundary, shared
    // boundary and key as rank 0 found them, flags (bit 0: plan the capture boundaries)
    std::uint32_t pslot = 0, plen = 0, presume = 0, pshared = 0, pflags = 0;  // step: plen tags speculative verification, pflags is the low 32 bits of the sampled row mask
    std::uint32_t commits = 0;  // DSpark windows: the count of commit[] below
    std::uint32_t pbudget = 0;  // STRIX_DS41_SERVE_SCHED=interleave: the prefill_unit budget
    std::uint64_t pkey = 0;
    std::uint32_t reserved_prefill[3]{};  // step: [0] is the high 32 bits of the sampled row mask; prefill: [1] is ephemeral_prefix in cache blocks
    std::uint32_t pend = 0;  // STRIX_DS41_SERVE_SCHED=interleave: the prefill_unit end row; step: prompt-lookup window slots
    std::uint64_t prefix_bytes = 0;  // prefill_group: sampled members by index
    // Session snapshots (step/prefill/heartbeat: snaps = slots whose state at a
    // block boundary rank 0 inserted after the last step, inserted by rank 1 before anything else)
    std::uint64_t cache_writes = 0;  // prefill or session: bit 0; prefill_group: one bit per member
    std::uint32_t reserved_prefix_flags = 0, snaps = 0;
    std::uint64_t reserved_prefix_ns = 0;
    // import_state: the slot in pslot, the state's byte count in prefix_bytes, its digest in pkey (the bytes follow in
    // messages of kImportChunk bytes; the pool operations come first). Rank 1's reply of the next round carries the
    // digest it imported in pkey.
    // DSpark windows: the commits of rank 0's last step that dropped rows (slot << 16 | kept), applied by rank 1 before
    // anything else of this round (their count, commits, sits above)
    std::uint32_t commit[BatchForward::max_rows]{};
    // STRIX_DS41_SERVE_SCHED=interleave (pend, pbudget above): a prefill command with pflags bit 2 starts a PrefillTask;
    // prefill_unit runs its next unit up to row pend with budget pbudget (pflags bit 3: abort the task instead; bit 4:
    // completion in the boundary acknowledgement, with rows in presume and unit position in pbudget).
    // Extension only exchanged for steps with >8 rows; the original 512-byte block
    // and all of its field offsets are retained for smaller steps.
    BatchRow extra_rows[BatchForward::extended_max_rows - BatchForward::max_rows]{};
};
using Frame = pair::ControlFrame<512>;
inline constexpr std::size_t kControlFields = offsetof(Control, extra_rows);
static_assert(kControlFields == 512U);

inline void set_sampled_mask(Control& c, std::uint64_t mask) noexcept {
    c.pflags = static_cast<std::uint32_t>(mask & 0xffffffffULL);
    c.reserved_prefill[0] = static_cast<std::uint32_t>(mask >> 32U);
}
[[nodiscard]] inline std::uint64_t sampled_mask(const Control& c) noexcept {
    return static_cast<std::uint64_t>(c.pflags) | (static_cast<std::uint64_t>(c.reserved_prefill[0]) << 32U);
}

// Rows of the extension exchange at an agreed step row limit: the rows past max_rows up to the limit, so a limit of
// qualified_max_rows keeps its 8-row (64-byte) extension whatever extended_max_rows is.
[[nodiscard]] constexpr std::size_t extension_rows(std::uint32_t row_limit) noexcept {
    return row_limit <= BatchForward::max_rows ? 0U : std::min(row_limit, BatchForward::extended_max_rows) - BatchForward::max_rows;
}
static_assert(extension_rows(BatchForward::qualified_max_rows) * sizeof(BatchRow) == 64U);
static_assert(extension_rows(BatchForward::extended_max_rows) == std::size(Control{}.extra_rows));

template<class Wire>
Frame::Block exchange_frame(Control out, const pair::Lockstep& lock, Wire&& wire) {
    pair::ControlChannel::stamp(out, lock.header());
    return Frame::exchange(Frame::encode<kControlFields>(out), wire);
}

template<class Wire>
Control accept_frame(const Control& out, const Frame::Block& received, std::uint32_t row_limit,
                     pair::Lockstep& lock, Wire&& wire) {
    auto in = Frame::decode<Control, kControlFields>(received);
    pair::check_control_magic(out.magic, in.magic);  // DSB2 identifies the wire version
    pair::ControlChannel::accept(lock, pair::ControlChannel::header(in), [&] {
        if (in.command == 1U || in.command > static_cast<std::uint32_t>(Command::prefill_group))
            throw pair::ProtocolError("control channel: unknown command");
        if (in.commits > std::size(in.commit) || in.ops > std::size(in.op))
            throw pair::ProtocolError("control channel: too many commits or pool operations");
        const auto rows = std::max(out.rows, in.rows);
        if (rows > BatchForward::extended_max_rows || rows > row_limit)
            throw pair::ProtocolError("control channel: step row limit differs");
        if (rows > BatchForward::max_rows) {
            const std::size_t extra = extension_rows(row_limit);
            wire(std::as_bytes(std::span(out.extra_rows).first(extra)), std::as_writable_bytes(std::span(in.extra_rows).first(extra)));
        }
    });
    return in;
}

}  // namespace strix::deepseek41::serve_control
