#pragma once

#include <cstdint>

namespace strix::moe {

// Decode window CSR only. A 32-row window with top-10 has at most 320
// assignments and at most 512 experts. Zero is a valid one-assignment batch.
struct RoutedWindowBatch {
    std::uint32_t expert;
    std::uint32_t begin;
    std::uint32_t count;
};

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_ROUTED_BATCH_HD __host__ __device__
#else
#define STRIX_ROUTED_BATCH_HD
#endif

[[nodiscard]] STRIX_ROUTED_BATCH_HD constexpr std::uint32_t pack_routed_window_batch(RoutedWindowBatch batch) noexcept {
    return batch.expert | (batch.begin << 9U) | ((batch.count - 1U) << 18U);
}

[[nodiscard]] STRIX_ROUTED_BATCH_HD constexpr RoutedWindowBatch unpack_routed_window_batch(std::uint32_t word) noexcept {
    return {word & 511U, (word >> 9U) & 511U, (word >> 18U) + 1U};
}

// A block of a routed window projection owns rows [first_row, ...) of one CSR batch. It has work only when the batch is
// live (batch < live_batches; the prologue writes 0 on failure) and first_row lies inside it. A dead block stores nothing
// in either order of its tests, so it may return before scanning the per-row status words; the failure publisher and
// every live block still scan before any store. The down grid holds ceil(rows/G) row groups per possible batch, so
// most blocks are dead (about 90 % at 16 rows) and the early test removes their status scans.
[[nodiscard]] STRIX_ROUTED_BATCH_HD constexpr bool routed_window_block_live(std::uint32_t batch, std::uint32_t live_batches,
    std::uint32_t first_row, std::uint32_t batch_end) noexcept {
    return batch < live_batches && first_row < batch_end;
}

[[nodiscard]] constexpr bool routed_window_single_read_supported(std::uint32_t rows, bool float_down,
    bool wmma) noexcept {
    return float_down && !wmma && (rows == 8U || rows == 16U || rows == 32U);
}

// A single-read batch of one assignment (an expert routed by one row of the round) needs no staged copy: every
// thread reads its own operands of that row from the row's storage and keeps its results in registers, so the
// block has no barrier. The operands, the expressions and their order are the staged form's, so every stored
// bit is too.
[[nodiscard]] STRIX_ROUTED_BATCH_HD constexpr bool routed_window_singleton(std::uint32_t batch_count) noexcept {
    return batch_count == 1U;
}

// The union workspace of a routed known-rows step and the rows that use it. One window's rows and its workspace
// carry one execution identity. The rows of a cohort union belong to the windows of several sessions and the
// workspace belongs to the owner that enqueues it, which need not be the session of row 0: there only the
// workspace's generation and extent are bound (each row is still bound to its own memory).
[[nodiscard]] constexpr bool routed_window_workspace_identity_admitted(bool cohort_union,
    std::uint64_t workspace_identity, std::uint64_t first_row_identity) noexcept {
    return cohort_union || workspace_identity == first_row_identity;
}

#undef STRIX_ROUTED_BATCH_HD

} // namespace strix::moe
