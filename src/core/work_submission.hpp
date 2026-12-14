#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

namespace strix::core {

enum class WeightCopyQueues : unsigned { single = 1U, dual = 2U };

constexpr WeightCopyQueues resolve_weight_copy_queues(bool requested, bool target, int async_engines) {
    return requested && target && async_engines >= 2 ? WeightCopyQueues::dual : WeightCopyQueues::single;
}

// Tickets are numbered from one. All copies of one ticket share one queue,
// which makes its completion event sufficient to publish or reuse the staging.
constexpr unsigned weight_copy_lane(WeightCopyQueues queues, std::uint64_t ticket) {
    return static_cast<unsigned>((ticket - 1U) % static_cast<unsigned>(queues));
}

// Conservative enclosing range for all destinations of a ticket. A hole
// can add a dependency, but no two overlapping writes can run out of order.
struct WeightCopyRange {
    std::uintptr_t first = std::numeric_limits<std::uintptr_t>::max();
    std::uintptr_t end = 0;

    constexpr bool include(std::uintptr_t address, std::uint64_t bytes) {
        if (bytes > std::numeric_limits<std::uintptr_t>::max() - address) return false;
        if (bytes != 0U) {
            first = std::min(first, address);
            end = std::max(end, address + static_cast<std::uintptr_t>(bytes));
        }
        return true;
    }

    [[nodiscard]] constexpr bool overlaps(WeightCopyRange other) const {
        return first < other.end && other.first < end;
    }
};

// Resident block budget of the bounded MoE grid (STRIX_HIP_MOE_BOUNDED_GRID, gfx1151 only): four CTAs per workgroup
// processor, i.e. two per compute unit (gfx1151: 20 WGPs -> 80 blocks). An admission budget, not an occupancy
// estimate. The unit is the WGP: the budget this path has always launched with.
inline constexpr unsigned kBoundedGridCtasPerWgp = 4U;
constexpr unsigned bounded_grid_resident_blocks(unsigned workgroup_processors) {
    return kBoundedGridCtasPerWgp * workgroup_processors;
}

// The alternative MoE launch keeps each column panel and row slice in its
// original CTA coordinates and only caps the z dimension.
constexpr unsigned bounded_tile_grid(unsigned capacity, unsigned panels, unsigned slices, unsigned resident_blocks) {
    const auto blocks_per_tile = std::uint64_t{panels} * slices;
    if (blocks_per_tile == 0U || resident_blocks == 0U) return capacity;
    const auto tiles = (resident_blocks + blocks_per_tile - 1U) / blocks_per_tile;
    return std::min(capacity, static_cast<unsigned>(tiles));
}

}  // namespace strix::core
