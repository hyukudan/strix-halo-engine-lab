#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace strix::exec {

// Index by persistent caller slot. An empty optional is idle, zero is a live
// empty prefix. Submit a fresh snapshot after each decode step: clear EOS
// slots and install refill lengths before planning. KV ownership never moves.
struct RaggedBatchPlan {
    static constexpr std::size_t capacity = 64;
    static constexpr std::size_t idle = capacity;
    using Prefix = std::optional<std::uint32_t>;

    struct Bucket {
        std::size_t first_row;
        std::size_t rows;
        std::uint32_t max_prefix;
    };

    std::size_t row_count = 0;
    std::size_t bucket_count = 0;
    std::array<std::size_t, capacity> row_to_slot{};
    std::array<std::size_t, capacity> slot_to_row{};
    std::array<Bucket, capacity> buckets{};
};

// One packed MoE input across all buckets. Only attention uses the bucket
// boundaries. For fixed width, grouping longest first minimizes the sum of
// padded prefix lengths and puts any partial tile on the shortest contexts.
inline std::optional<RaggedBatchPlan> plan_ragged_batch(
    std::span<const RaggedBatchPlan::Prefix> slots, std::size_t tile_rows) {
    using Plan = RaggedBatchPlan;
    if (slots.empty() || slots.size() > Plan::capacity || !tile_rows || tile_rows > Plan::capacity)
        return std::nullopt;

    Plan plan;
    plan.slot_to_row.fill(Plan::idle);
    for (std::size_t slot = 0; slot < slots.size(); ++slot) {
        if (slots[slot]) plan.row_to_slot[plan.row_count++] = slot;
    }
    auto rows = std::span(plan.row_to_slot).first(plan.row_count);
    std::sort(rows.begin(), rows.end(), [slots](std::size_t a, std::size_t b) {
        return slots[a] == slots[b] ? a < b : slots[a] > slots[b];
    });
    for (std::size_t row = 0; row < rows.size(); ++row) {
        plan.slot_to_row[rows[row]] = row;
        if (row % tile_rows == 0) {
            plan.buckets[plan.bucket_count++] =
                {row, (std::min)(tile_rows, rows.size() - row), *slots[rows[row]]};
        }
    }
    return plan;
}

} // namespace strix::exec
