#pragma once

// Pass plan of the routed-expert prompt rows on the grouped FP16 WMMA K-quant envelope (host-pure, no device code).
//
// The envelope runs a prompt step's rows in passes. Each pass builds one CSR over its rows x top_k assignments and
// launches the gate/up and down tiles over at most experts + ceil(assignments / tile_rows) tile batches; each tile
// decodes its expert's weight columns once. The tile is 128 rows when assignments >= 96 x experts, else 64 rows
// (wide_tile). With 256 experts and top_k 8, a 2048-row pass stays below that threshold: 64-row tiles, 512 batches per
// 2048 rows, and every pass streams the whole expert weight set again. A 4096-row pass takes the 128-row tile: 512
// batches per 4096 rows, so the tile batches (weight decodes) per row and the weight passes halve; the padded-row
// bound per row stays the same (16 per row on both).
//
// The per-row arithmetic does not depend on the pass: each row's routed sum is its own slots in ascending order (FP32,
// one BF16 rounding), and a WMMA tile's K order does not depend on the row's position in the tile. The pass size is
// meant as a schedule, not a numerics lever; that the 64-row and 128-row tiles give the same bits at this geometry is
// a device check (2048 vs 4096 logits), not assumed.
//
// Every pass >= 4096 rows at 256 experts / top-8 is already on the 128-row tile, so a longer pass changes only how
// often the expert weight set is streamed: an 8K call runs one pass instead of two, a 16K call one instead of four
// (prompt_tile_bound: 1024 -> 768 and 2048 -> 1280 tile batches). The pass never exceeds the call: a serving step that
// shares the forward with decoding lanes is already cut to its decode-gap rows upstream (serve::gap_bounded_rows), so
// the pass follows the call there and only a solo prompt call reaches the 16384-row cap. The scratch grows with the
// pass (envelope_layout below, charged by the effective config): ~114 KB per row with FP32 slots at H 2048 / I 512.
//
// STRIX_MOE_PROMPT_PASS_ROWS = 2048 | 4096 | 8192 | 16384 | 32768 (unset/empty: 16384). 2048 is the first fixed
// schedule, 4096 the previous default.

#include "strix/moe_route_bf16.hpp"
#include "strix/q51_known_rows.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace strix::moe_prompt_pass {

inline constexpr unsigned kChoices[] = {2048U, 4096U, 8192U, 16384U, 32768U};
inline constexpr unsigned kDefaultChoice = 3U;  // 16384
inline constexpr unsigned kJoinSlack = 15U;     // a remainder under 16 rows joins the previous pass

[[nodiscard]] constexpr unsigned rows_for_choice(unsigned choice) noexcept {
    return choice < sizeof(kChoices) / sizeof(kChoices[0]) ? kChoices[choice] : kChoices[kDefaultChoice];
}
// The rows of a STRIX_MOE_PROMPT_PASS_ROWS spelling, as envcfg::choice reads it: a listed choice = its rows, anything
// else (empty, unlisted) = the default.
[[nodiscard]] constexpr unsigned rows_for_name(std::string_view name) noexcept {
    for (const unsigned rows : kChoices) {
        unsigned value = 0U;
        bool digits = !name.empty() && name.front() != '0';
        for (const char c : name) {
            if (c < '0' || c > '9' || value > 100000U) { digits = false; break; }
            value = value * 10U + static_cast<unsigned>(c - '0');
        }
        if (digits && value == rows) return rows;
    }
    return kChoices[kDefaultChoice];
}

// Rows of the pass that starts with `left` rows still to run.
[[nodiscard]] constexpr unsigned next_pass(unsigned left, unsigned pass_rows) noexcept {
    return left <= pass_rows + kJoinSlack ? left : pass_rows;
}

// Largest pass a prompt of `rows` rows runs (the scratch is sized for it): a joined tail adds up to 15 rows, rounded
// to the 8-row step of the rows contract.
[[nodiscard]] constexpr unsigned reserved_rows(unsigned rows, unsigned pass_rows) noexcept {
    const unsigned padded = (rows + 7U) / 8U * 8U;
    const unsigned cap = pass_rows + kJoinSlack + 1U;
    return padded < cap ? padded : cap;
}

[[nodiscard]] constexpr unsigned pass_count(unsigned rows, unsigned pass_rows) noexcept {
    unsigned n = 0U;
    for (unsigned r0 = 0U; r0 < rows; ++n) r0 += next_pass(rows - r0, pass_rows);
    return n;
}

// The envelope's tile choice: the 128-row tile once a pass averages >= 96 assignments per expert, else 64 rows.
[[nodiscard]] constexpr bool wide_tile(unsigned rows, unsigned top_k, unsigned experts) noexcept {
    return std::uint64_t{rows} * top_k >= 96ULL * experts;
}
[[nodiscard]] constexpr unsigned tile_rows(unsigned rows, unsigned top_k, unsigned experts) noexcept {
    return wide_tile(rows, top_k, experts) ? 128U : 64U;
}

// Keep a short BF16 code tile for tails. A full pass can amortize the large
// tile's weight loads once it averages at least half a tile per expert.
[[nodiscard]] constexpr unsigned code_tile_rows(unsigned rows, unsigned top_k, unsigned experts) noexcept {
    return rows >= 4096U && experts != 0U && std::uint64_t{rows} * top_k >= 64ULL * experts ? 128U : 32U;
}

// At least one worker per output tile. Each worker walks disjoint CSR batches.
[[nodiscard]] constexpr unsigned persistent_batch_workers(unsigned batches, unsigned column_tiles, unsigned processors) noexcept {
    if (!column_tiles || !processors) return batches;
    const auto workers = (std::uint64_t{processors} + column_tiles - 1U) / column_tiles;
    return workers < batches ? static_cast<unsigned>(workers) : batches;
}

// Tile batches the gate/up and down launches cover for one pass (the grid bound, before empty tiles exit).
[[nodiscard]] constexpr std::uint64_t tile_bound(unsigned rows, unsigned top_k, unsigned experts) noexcept {
    const unsigned tile = tile_rows(rows, top_k, experts);
    const std::uint64_t assignments = std::uint64_t{rows} * top_k;
    const std::uint64_t bound = experts + (assignments + tile - 1U) / tile;
    return assignments < bound ? assignments : bound;
}

// Sum of tile_bound over the passes of a prompt.
[[nodiscard]] constexpr std::uint64_t prompt_tile_bound(unsigned rows, unsigned pass_rows, unsigned top_k,
    unsigned experts) noexcept {
    std::uint64_t total = 0U;
    for (unsigned r0 = 0U; r0 < rows;) {
        const unsigned n = next_pass(rows - r0, pass_rows);
        total += tile_bound(n, top_k, experts);
        r0 += n;
    }
    return total;
}

// Owned scratch of one envelope pass of `rows` rows (the device adapter carves it; the effective config charges it):
// BF16->I8 codes, deltas and sums of the input, status words, the gate/up output, the clear rows, the down codes,
// deltas and sums, the routed slot image (FP32, or BF16 with compact slots) and the pass CSR. Offsets 256-byte aligned.
struct EnvelopeLayout {
    std::size_t codes, deltas, sums, status, output, clear, down_codes, down_deltas, down_sums, rawdots, csr, bytes;
};
[[nodiscard]] inline EnvelopeLayout envelope_layout(unsigned rows, unsigned hidden, unsigned inter, unsigned experts,
    unsigned top_k, bool compact_rawdots = false, bool compact_activation = false) {
    const auto align = [](std::size_t n) { return (n + 255U) / 256U * 256U; };
    const std::size_t R = rows, H = hidden, I = inter, K = top_k;
    EnvelopeLayout l{};
    std::size_t at = 0;
    const auto take = [&](std::size_t n) { const std::size_t p = at; at += align(n); return p; };
    l.codes = take(R * H); l.deltas = take(R * (H / 32U) * 4U); l.sums = take(R * (H / 32U) * 4U); l.status = take(R * 256U);
    l.output = take(R * K * I * (compact_activation ? 2U : 8U)); l.clear = take(R * H * 4U);
    l.down_codes = take(R * K * I); l.down_deltas = take(R * K * (I / 32U) * 4U); l.down_sums = take(R * K * (I / 32U) * 4U);
    l.rawdots = take(R * static_cast<std::size_t>(moe_route_row_bytes(hidden, top_k, compact_rawdots)));
    l.csr = take(static_cast<std::size_t>(q51_known_rows::scratch_layout(rows, experts, top_k, true).bytes));
    l.bytes = at;
    return l;
}
// Words of each row's clear row the pass prologue zeroes. The clear rows are the accumulation rows of the A8 merge
// outside this envelope (its merge kernels and the fused Core-512 tail write and re-read them). A pass of this envelope
// never reads them: the caller merges the slot dots into the output rows (deferred or not), and so do the W4A4 body
// (a down_a4 image) and the rot-lut pack pass that run in its place. Every call whose down bank is a K-quant type
// (GGML Q4_K 12, Q5_K 13, Q6_K 14) or that runs the rot-lut pack reaches only those passes (enqueue_prefill dispatches
// K-quant down to the envelope before any other organization), so its prologue skips the fill: H x 4 bytes per row,
// 128 MiB of writes per 16384-row pass at H 2048. Bitwise: no kernel reads the skipped words. Any other down type keeps
// the fill (a caller that could reach the non-envelope schedule).
[[nodiscard]] constexpr unsigned prologue_clear_words(unsigned hidden, unsigned down_type, bool rot_lut) noexcept {
    const bool envelope_only = rot_lut || down_type == 12U || down_type == 13U || down_type == 14U;
    return envelope_only ? 0U : hidden;
}
// Scratch a call of `call_rows` rows reserves at the pass `pass_rows` (reserved_rows of the call).
[[nodiscard]] inline std::size_t envelope_scratch_bytes(unsigned call_rows, unsigned pass_rows, unsigned hidden,
    unsigned inter, unsigned experts, unsigned top_k, bool compact_rawdots = false) {
    return envelope_layout(reserved_rows(call_rows, pass_rows), hidden, inter, experts, top_k, compact_rawdots).bytes;
}

}  // namespace strix::moe_prompt_pass
