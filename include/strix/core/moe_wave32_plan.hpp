#pragma once

#include <optional>

namespace strix::core::moe_wave32 {

// Host scheduling model for a tile of independent output rows sharing one
// activation vector. Counts describe dot issue slots, not reduction waves,
// occupancy or DRAM transactions. No kernel selection or device admission.
enum class Layout { row, halves, quarters };

struct Assignment {
    unsigned row;
    unsigned block;
    unsigned source_lane; // broadcast this lane's activation within the wave
    constexpr unsigned logical_lane() const { return block % 32; }
};

class Plan {
    unsigned blocks_;
    unsigned rows_;
    unsigned width_;

    constexpr Plan(unsigned blocks, unsigned rows, unsigned width)
        : blocks_(blocks), rows_(rows), width_(width) {}

public:
    // One wave per round. Each subgroup owns one row and walks contiguous
    // stripes. A short last tile masks whole subgroups, never wraps rows.
    static constexpr std::optional<Plan> make(unsigned k, unsigned remaining, Layout layout) {
        if (!remaining || !k || k % 32) return std::nullopt;
        unsigned width = 0;
        switch (layout) {
        case Layout::row: width = 32; break;
        case Layout::halves: width = 16; break;
        case Layout::quarters: width = 8; break;
        default: return std::nullopt;
        }
        const unsigned capacity = 32 / width;
        return Plan(k / 32, remaining < capacity ? remaining : capacity, width);
    }

    constexpr unsigned rows() const { return rows_; }
    constexpr unsigned rounds() const { return (blocks_ + width_ - 1) / width_; }
    constexpr unsigned dot_slots() const { return rounds() * 32; }
    constexpr unsigned active_slots() const { return rows_ * blocks_; }
    constexpr unsigned activation_blocks() const { return blocks_; }

    // Visit rounds in order. Accumulate from +0 into [row][logical_lane],
    // never into a single physical-lane sum. Each logical lane sees b,b+32,...
    // in order. Gather the 32 partials per row (including untouched +0)
    // before XOR 16,8,4,2,1. A subgroup sum would change the tree.
    constexpr std::optional<Assignment> at(unsigned round, unsigned lane) const {
        if (round >= rounds() || lane >= rows_ * width_) return std::nullopt;
        const unsigned source = lane % width_;
        const unsigned block = round * width_ + source;
        if (block >= blocks_) return std::nullopt;
        return Assignment{lane / width_, block, source};
    }
};

} // namespace strix::core::moe_wave32
