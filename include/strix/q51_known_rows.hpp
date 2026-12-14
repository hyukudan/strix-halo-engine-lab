#pragma once

#include "strix/execution_memory.hpp"
#include "strix/known_prefill_limits.hpp"
#include "strix/moe/slot_capacity.hpp"
#include "strix/cohort_step_plan.hpp"
#include "strix/env_flags.hpp"
#include <cstdint>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string_view>

namespace strix::q51_known_rows {
inline constexpr std::string_view organization_identity =
    "q51-known-rows-csr-v1:row-slot-stable:virtual256:ordered-slot-fma";
// Last submitted eligible group only. This is GPU-produced metadata, not a
// traffic/timing counter. The owner may copy it explicitly at its existing
// completion boundary; host return from launch does not make it readable.
// Histograms use index n-1 for n=1..8 (unique source rows/expert and batch size).
struct Summary {
    std::uint32_t status = 0, touched = 0, batches = 0, assignments = 0;
    std::uint32_t duplicate_assignments = 0, maximum_assignments = 0, logical_rows = 0, version = 1;
    std::uint32_t rows_per_expert_histogram[8]{};
    std::uint32_t batch_size_histogram[8]{};
    std::uint32_t reserved[8]{};
};
static_assert(sizeof(Summary) == 128U);
static_assert(offsetof(Summary, status) == 0U && offsetof(Summary, batch_size_histogram) == 64U);
// All counts are bounded before arithmetic. Offsets index uint32 payloads;
// the host MoeGroupingPlan uses uint64 offsets with the same CSR semantics.
struct ScratchLayout {
    std::uint64_t header = 0, offsets = 0, touched = 0, rows = 0, slots = 0;
    std::uint64_t batch_experts = 0, batch_begins = 0, bytes = 0;
    std::uint64_t tables = 0;  // wide cohort unions only (0 = none): row_table_columns pointer columns of `rows` entries
};
// Decode unions: verify windows of 2/4/8 rows and cohort unions of several sessions' windows. Up to
// kCohortNarrowRows rows the kernels take their per-row tables by value; a wider union (up to
// kCohortOperatorMaxRows) keeps them as pointer columns in the workspace (the same kernels read them there).
inline constexpr std::uint32_t decode_max_rows = kCohortOperatorMaxRows;
inline constexpr std::uint32_t row_table_columns = 32U;
[[nodiscard]] constexpr bool row_tables_in_workspace(std::uint32_t rows) noexcept { return rows > kCohortNarrowRows; }
[[nodiscard]] constexpr std::uint64_t row_table_bytes(std::uint32_t rows) noexcept {
    return static_cast<std::uint64_t>(rows) * row_table_columns * sizeof(std::uint64_t);
}
// Known-prompt prefill: one CSR over all T rows of a step (T a multiple of 8).
inline constexpr std::uint32_t prefill_max_rows = known_prefill_max_rows;
// The storage layout is linear in assignments. The A8 decode producer has
// a smaller capacity than exact unions and the K-quant prompt envelope.
inline constexpr std::uint32_t prefill_max_top_k = moe::kMaxExpandedTopK;
inline constexpr std::uint32_t a8_decode_max_top_k = moe::kMaxA8WindowTopK;
namespace detail {
[[nodiscard]] inline ScratchLayout checked_layout(std::uint32_t rows,
    std::uint32_t experts, std::uint32_t top_k, bool prefill) {
    // Windows: 2, 4 or 8 rows; cohort unions of several sessions' windows: up to decode_max_rows rows.
    if ((prefill ? rows < 16U || rows % 8U || rows > prefill_max_rows : rows < 2U || rows > decode_max_rows) ||
        !experts || experts > 512U || !top_k || top_k > moe::kMaxExpandedTopK || top_k > experts)
        throw std::invalid_argument("Q5_1 known rows CSR geometry is invalid");
    const auto align = [](std::uint64_t n) { return (n + 255U) / 256U * 256U; };
    ScratchLayout out;
    out.offsets = 256U;
    out.touched = out.offsets + align(4ULL * (experts + 1U));
    out.rows = out.touched + align(4ULL * experts);
    out.slots = out.rows + align(4ULL * rows * top_k);
    out.batch_experts = out.slots + align(4ULL * rows * top_k);
    out.batch_begins = out.batch_experts + align(4ULL * rows * top_k);
    out.bytes = out.batch_begins + align(4ULL * (rows * top_k + 1U));
    if (!prefill && row_tables_in_workspace(rows)) {
        out.tables = out.bytes;
        out.bytes = out.tables + align(row_table_bytes(rows));
    }
    return out;
}
}  // namespace detail
[[nodiscard]] inline ScratchLayout scratch_layout(std::uint32_t rows,
    std::uint32_t experts, std::uint32_t top_k, bool prefill = false) {
    if (!prefill && top_k > a8_decode_max_top_k)
        throw std::invalid_argument("Q5_1 A8 decode CSR admits at most 10 routed slots");
    return detail::checked_layout(rows, experts, top_k, prefill);
}
[[nodiscard]] inline std::uint64_t required_scratch_bytes(std::uint32_t rows,
    std::uint32_t experts, std::uint32_t top_k) {
    return detail::checked_layout(rows, experts, top_k, false).bytes;
}
// q4mtp-moe exact routed rows (no A8) inside the same window workspace: Summary at 0, status word, per-expert counts
// (reused as the fill cursor), offsets (experts + 1) and the (row, slot) pair lists. Always within scratch_layout's
// bytes (it holds the counts, offsets and more than one pair-sized array), checked by the launcher and the host test.
struct ExactUnionLayout { std::uint64_t status = 0, counts = 0, offsets = 0, pairs = 0, bytes = 0; };
[[nodiscard]] inline ExactUnionLayout exact_union_layout(std::uint32_t rows, std::uint32_t experts, std::uint32_t top_k) {
    (void)required_scratch_bytes(rows, experts, top_k);
    ExactUnionLayout out;
    out.status = sizeof(Summary);
    out.counts = 256U;
    out.offsets = out.counts + 4ULL * experts;
    out.pairs = out.offsets + 4ULL * (experts + 1U);
    out.bytes = out.pairs + 4ULL * rows * top_k;
    return out;
}
[[nodiscard]] inline std::uint64_t prefill_scratch_bytes(std::uint32_t rows,
    std::uint32_t experts, std::uint32_t top_k) {
    return scratch_layout(rows, experts, top_k, true).bytes;
}
// Native full-prefill allocation predicate and retained inventory. The runtime
// keeps one independent workspace for every partial row count encountered.
// Bound all accepted CSR row counts (16..T, step 8), without assuming a workload
// or scheduler policy. Rows below 16 cannot pass scratch_layout validation.
inline bool prefill_csr_enabled(bool full_moe, bool expert_union, bool a8_q51,
    bool a8_q80, std::uint32_t rows) {
    return full_moe && expert_union && (a8_q51 || a8_q80) && rows%8U==0U;
}
// Step scope of the A8 envelope union (CompiledKnownPrefixPrefill::a8_envelope_union). The K-quant FP16 WMMA envelope
// pays per touched expert, so a prompt step of few rows (one or two rows per expert) runs slower on it than on the
// serial A8 row launcher it replaces; served short prompts lost throughput to it. A step below min_rows is declined
// to that launcher (the A8 column's own per-row bits); min_rows 0 keeps every step on the envelope. The scoped value
// keeps the envelope for steps of more than 64 rows.
inline constexpr std::uint32_t a8_envelope_scoped_min_rows = 65U;
[[nodiscard]] constexpr bool a8_envelope_step_in_scope(std::uint32_t rows, std::uint32_t min_rows) noexcept {
    return rows >= min_rows;
}
// STRIX_PROMPT_A8_ENVELOPE_MIN_ROWS: unset or <= 0 = every step (the incumbent), 1 = the scoped value, any larger
// value = that many rows (bounded by the largest prompt step, so the envelope can also be withdrawn entirely).
// Full-T prompt steps are whole multiples of 8 rows (16..prefill_max_rows), so a value that is not a multiple of 8
// acts as the next multiple of 8: 65 (the scoped value) keeps steps of 72 rows and more.
[[nodiscard]] constexpr std::uint32_t a8_envelope_min_rows(int value) noexcept {
    if (value <= 0) return 0U;
    if (value == 1) return a8_envelope_scoped_min_rows;
    return static_cast<std::uint32_t>(value) > prefill_max_rows ? prefill_max_rows + 1U : static_cast<std::uint32_t>(value);
}
static_assert(a8_envelope_step_in_scope(8U, a8_envelope_min_rows(0)) && !a8_envelope_step_in_scope(64U, a8_envelope_min_rows(1)) &&
              a8_envelope_step_in_scope(72U, a8_envelope_min_rows(1)) && !a8_envelope_step_in_scope(prefill_max_rows, a8_envelope_min_rows(1 << 30)),
              "the scoped A8 envelope keeps steps of more than 64 rows only");
// The one reader of STRIX_PROMPT_A8_ENVELOPE_MIN_ROWS (read once per process). The known prefill plan records it
// (CompiledKnownPrefixPrefill::a8_envelope_min_rows, part of the numerical identity), the route receipt reports it and
// the launcher enforces the plan's value, so all three name the form that runs.
[[nodiscard]] inline std::uint32_t a8_envelope_min_rows_requested() {
    static const std::uint32_t value = a8_envelope_min_rows(envcfg::integer("STRIX_PROMPT_A8_ENVELOPE_MIN_ROWS", 0));
    return value;
}
struct PrefillCsrInventory { std::uint64_t fixed=0, variants=0; };
inline PrefillCsrInventory prefill_csr_inventory(std::uint32_t rows,
    std::uint32_t experts, std::uint32_t top_k) {
    PrefillCsrInventory out{prefill_scratch_bytes(rows,experts,top_k),0};
    for (std::uint32_t n=16;n<rows;n+=8U)
        out.variants+=prefill_scratch_bytes(n,experts,top_k);
    return out;
}
// An exclusive allocation, never a slice of window scratch/state/weights/D1.
// The actual native window owner creates and leases this allocation. This
// strong owner retains it; its independent generation identifies rebinding.
// No call is complete until its stream has quiesced, including on exceptions.
struct Workspace {
    ExecutionMemoryBinding memory;
    std::shared_ptr<const void> owner;
};
} // namespace strix::q51_known_rows
