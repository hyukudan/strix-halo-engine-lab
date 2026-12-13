// Deferred prompt MTP rows (shared speculative layer, host-only policy, model- and backend-agnostic). Bound today by the
// CUDA Qwen engine (Config::defer_prompt_mtp, src/cuda/models/qwen/qwen_prefill_driver.cu); host test
// tests/qwen_mtp_defer_tests.cpp. Any engine whose prompt prefill also launches MTP predictor rows can bind it.
//
// The MTP predictor rows of a prompt only feed draft chains: the first token is the verify of the pending token, which
// does not depend on them. So the last prefill block of a prompt may record its MTP call instead of launching it, and
// the call runs later with the same arguments (same bits). The call reads the engine set's block buffers (the block's
// last-layer rows and the next tokens), so it must run before anything rewrites them, and before anything reads the rows
// it writes. It is discarded when the session's rows are replaced or freed.
#pragma once

#include "strix/env_flags.hpp"

#include <cstdint>

namespace strix::spec::mtp_defer {

// The full-prompt schedule is qualified separately from existing final-block
// deferral. Keep resident staging bounded and keep the incumbent on refusal.
inline constexpr std::uint64_t prompt_staging_bytes = 128ULL * 1024U * 1024U;
inline bool decode_phase_priming() {
    return envcfg::flag("STRIX_DRAFT_DEFER_PRIME", false);
}
constexpr bool prompt_staging_fits(std::uint64_t rows, std::uint64_t row_bytes) noexcept {
    return row_bytes && rows <= prompt_staging_bytes / row_bytes;
}

// Rows of the tap buffer: decode windows write rows [0, window_rows); prefill blocks write theirs after them, so no
// window overwrites a block's rows. The buffer holds window_rows + block capacity rows.
constexpr std::uint64_t block_tap_first_row(std::uint32_t window_rows) noexcept { return window_rows; }
constexpr std::uint64_t tap_rows(std::uint32_t window_rows, std::uint32_t block_rows) noexcept {
    return std::uint64_t{window_rows} + block_rows;
}

enum class Use {
    engine_block,  // a prefill block on the engine set (prefill_chunk, run): rewrites the block buffers
    async_block,   // an overlapped prefill chunk (its own block buffers): rewrites only that session's state
    read_rows,     // draft, draft_cohort, row export, snapshot capture of the session: reads its MTP rows
    replace_rows,  // import, snapshot restore, resize, destroy of the session: its rows are replaced or freed
    window,        // a verify window or commit: writes tap rows [0, window_rows) and rows after the prompt only
};

enum class Action { none, settle, drop };

// pending: a record exists; same: it is the session `use` acts on; fresh: the use restarts that session's state
// (prefill from position 0). reads_block: the record includes the last block's call, which reads the engine set's block
// buffers; a record of stashed calls only (stash_block) reads the stash, which the next block of the SAME prompt does not
// rewrite, so that block keeps it pending. Any other session's engine block settles it (one stash, one owner).
constexpr Action on_use(bool pending, bool same, Use use, bool fresh = false, bool reads_block = true) noexcept {
    if (!pending) return Action::none;
    switch (use) {
    case Use::engine_block: return same && fresh ? Action::drop : same && !reads_block ? Action::none : Action::settle;
    case Use::async_block: return !same ? Action::none : fresh ? Action::drop : Action::settle;  // before its set swaps in
    case Use::read_rows: return same ? Action::settle : Action::none;
    case Use::replace_rows: return same ? Action::drop : Action::none;
    case Use::window: return Action::none;
    }
    return Action::settle;  // unreachable: an unknown use keeps the rows correct
}

// The block that completes the prompt is deferred in place: its call reads the block buffers, intact until the next block.
constexpr bool defer_block(bool enabled, std::uint64_t first, std::uint32_t rows, std::uint64_t position) noexcept {
    return enabled && first + rows == position;
}

// Engines whose last block's rows are launched by their caller later (the HIP bridge: the CLI single-request path) keep the
// deferral to the plain case: the completing block (defer_block), no prefix cache that would capture the primed rows, no
// batch or state export that reads them, and no earlier block's priming still in flight (the order of the calls never changes).
constexpr bool defer_final_priming(bool enabled, std::uint64_t first, std::uint32_t rows, std::uint64_t position, bool has_cache,
                                   bool batch, bool export_state, bool earlier_priming_in_flight) noexcept {
    return defer_block(enabled, first, rows, position) && rows > 0 && !has_cache && !batch && !export_state && !earlier_priming_in_flight;
}

// Tail stash scope (the HIP bridge's STRIX_MTP_PRIME_TAIL_STASH): which in-flight predictor chain a finishing tail unit may
// stay behind instead of waiting for it. A stashed unit's rows are primed later as one synchronous chain, so the stash
// only pays when the chain it hides is much longer than the stash itself.
//   off          0: every unit waits for the previous unit's rows (the incumbent).
//   single_pass  1 (default): only the chain of a prompt whose block part ran as ONE unit of the block owner (a single
//                pass: one chain as long as the prompt, which the first tail unit cannot hide).
//   last_block   2: also the chain of the last block-owner unit of a multi-block prompt.
// Never a unit of the block owner itself (a T block or a partial / merged block on it): such a unit is as long as a chain
// and its rows must keep building behind the units that follow it. Receipt (Qwen4-35B-A3B, 11,664 tokens, gfx1151): a
// row-count-only rule stashed the 3,328-row partial block of the two-block prompt and primed 3,392 rows synchronously.
enum class TailStash : std::uint8_t { off = 0, single_pass = 1, last_block = 2 };
constexpr TailStash tail_stash_mode(int value) noexcept {
    return value <= 0 ? TailStash::off : value == 1 ? TailStash::single_pass : TailStash::last_block;
}
// unit_on_block_owner: the finishing unit ran on the block (T) owner. chain_on_block_owner: the in-flight chain was
// submitted by a unit of the block owner. block_owner_units: units of the block owner this prompt has run so far.
constexpr bool tail_stash_admit(TailStash mode, bool unit_on_block_owner, bool chain_on_block_owner,
                                std::uint64_t block_owner_units) noexcept {
    if (mode == TailStash::off || unit_on_block_owner || !chain_on_block_owner) return false;
    return mode == TailStash::last_block || block_owner_units == 1U;
}

// The predictor frontier invariant of a prompt: the source rows primed so far plus the rows still deferred (each source row
// is followed by its successor token) reach the last prompt position. Checked at the end of the prompt, before any draft.
constexpr bool prompt_frontier_reached(std::uint64_t primed_frontier, std::uint64_t deferred_rows, std::uint64_t position) noexcept {
    return primed_frontier + deferred_rows + 1U == position;
}

// Chains that buffer the hidden rows of the prompt (spec::MtpChain: a ring of positions flushed into the MTP cache when it
// is full or before the first draft) defer the whole prompt by sizing the ring to it: no flush runs inside the prefill, the
// one before the first draft covers the prompt. The ring is a multiple of `grid` (the chain's widest MTP call), so the calls of
// that flush are the calls the forced flushes would have made (same chunk grid, same bits). 0 growth when the prompt does not
// fit `max_bytes` of float rows: the incumbent ring.
constexpr std::uint32_t prompt_ring_rows(std::uint64_t prompt_rows, std::uint32_t hidden, std::uint64_t max_bytes,
                                         std::uint32_t incumbent, std::uint32_t grid) noexcept {
    if (grid == 0 || hidden == 0 || incumbent % grid != 0 || prompt_rows > UINT32_MAX) return incumbent;
    const std::uint64_t need = (prompt_rows + grid - 1U) / grid * grid;
    return need > incumbent && need <= UINT32_MAX && need <= max_bytes / 4U / hidden ? static_cast<std::uint32_t>(need) : incumbent;
}

// An earlier prompt block (first + rows < position) is deferred through the stash: its tap rows and next tokens are copied
// out of the block buffers (which the next block rewrites) to stash rows [stashed, stashed + pairs), and its call runs later
// with those copies and otherwise identical arguments (same rows, positions and inputs: the same MTP bits). Calls settle in
// block order (stashed calls first, then the last block's). A block whose pairs do not fit after the calls already stashed
// is not stashed: the caller settles the stash first and launches inline, so the order of the calls never changes.
constexpr bool stash_block(bool enabled, std::uint64_t first, std::uint32_t rows, std::uint64_t position, std::uint64_t stashed,
                           std::uint32_t pairs, std::uint64_t stash_rows) noexcept {
    return enabled && pairs > 0 && first + rows < position && stashed <= stash_rows && pairs <= stash_rows - stashed;
}

// Stash rows for every non-final block of a prompt of `position` positions started at `first` with blocks of at most
// `block_rows`: the pairs before the last block, at most position - first - 1. 0 when the prompt is one block.
constexpr std::uint64_t stash_rows_for(std::uint64_t first, std::uint64_t position, std::uint32_t block_rows) noexcept {
    return position > first + block_rows ? position - first - 1U : 0U;
}

// Bytes of `rows` stash rows: the wide tap row (BF16) and the next token.
constexpr std::uint64_t stash_bytes(std::uint64_t rows, std::uint32_t wide) noexcept {
    return rows * (std::uint64_t{wide} * 2U + 4U);
}

}  // namespace strix::spec::mtp_defer
