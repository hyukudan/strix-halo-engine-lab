#pragma once

#include "moe_core/grouped_policy.hpp"

#include <algorithm>
#include <array>
#include <cstdint>

namespace strix::moe_core {

// The router maps y < count to a routed slot and y == count to the shared slot.
// Only a standalone gate/up launch whose shared work is already complete can
// drop the last y. Down and the combined pipeline keep their full slot domain.
struct DecodeGridRows {
    unsigned slots;
    unsigned standalone_gate_up;
};

[[nodiscard]] constexpr DecodeGridRows decode_grid_rows(unsigned rows, unsigned top_k, unsigned capacity,
                                                        bool active_only, bool skip_shared_gate_up) {
    const auto routed = active_only
        ? static_cast<unsigned>(std::min<std::uint64_t>(capacity, std::uint64_t{top_k} * std::max(rows, 1U)))
        : capacity;
    return {routed + 1U, routed + (skip_shared_gate_up ? 0U : 1U)};
}

// Device-planned grouped projections. Each token contributes PairsPerRow
// assignments (including the shared group). Each expert may be partitioned
// into separate groups by its segment-local split class.
template <unsigned Experts, unsigned PairsPerRow, unsigned GateUpX, unsigned DownX>
class GroupedQueueGrids {
public:
    using Grids = std::array<unsigned, 16>;

    // Cache one complete plan per owner. The same workspace shape can be
    // rebound to adaptive order after loading or between engine instances.
    template <class Adaptive>
    [[nodiscard]] Grids plan(unsigned rows, unsigned classes, unsigned segments, GroupedSplitContract order,
                             bool trim, Adaptive adaptive) {
        const std::array key{rows, classes, segments, order.gate.splits, order.up.splits, order.down.splits,
                             order.version, unsigned(trim)};
        if (key == key_) return grids_;
        Grids grids = adaptive(rows, classes, segments);
        if (trim && order.gate.splits == 1U && order.up.splits == 1U && order.down.splits == 1U) {
            const std::uint64_t pairs = std::uint64_t{rows} * PairsPerRow;
            const std::uint64_t groups = std::uint64_t{classes} * Experts + 1U;
            for (unsigned c = 0; c < 8U; ++c) {
                // A 16-row tail class needs at least 16*c + 1 rows, at
                // most once per group. Class 7 also holds the main tiles:
                // 113 * (n/128 + [n%128 >= 113]) <= n for each group.
                const auto tiles = pairs / (16U * c + 1U);
                const auto units = c == 7U ? tiles : std::min(groups, tiles);
                cap(grids[c], units, GateUpX);
                cap(grids[8U + c], units, DownX);
            }
        }
        grids_ = grids;
        key_ = key;
        return grids;
    }

private:
    // Preserve narrower incumbent bounds (including unreachable queues).
    // Compare before multiplying, and never submit a zero-sized grid.
    static void cap(unsigned& blocks, std::uint64_t units, unsigned width) {
        if (units <= blocks / width) blocks = std::max(1U, static_cast<unsigned>(units) * width);
    }
    static_assert(Experts && PairsPerRow && GateUpX && DownX);
    std::array<unsigned, 8> key_{};
    Grids grids_{};
};

}  // namespace strix::moe_core
