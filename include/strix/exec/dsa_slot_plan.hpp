#pragma once

#include <algorithm>
#include <limits>

namespace strix::exec {

// Slot-major inputs already form a contiguous projection batch when every
// query needs selection. Never compact a mixed batch across cache boundaries.
struct DsaSlotPlan {
    unsigned width;
    unsigned projection_rows; // zero keeps the per-slot schedule
    unsigned top_k;

    constexpr unsigned row(unsigned slot, unsigned token) const { return slot * width + token; }
    constexpr unsigned slot_of(unsigned packed) const { return packed / width; }
    constexpr unsigned token_of(unsigned packed) const { return packed % width; }
    constexpr unsigned first_selected(unsigned used) const {
        return used >= top_k ? 0U : std::min(width, top_k - used);
    }
    constexpr bool valid() const { return width != 0; }
};

template<class Slots>
constexpr DsaSlotPlan plan_dsa_slots(const Slots &slots, unsigned width, unsigned capacity,
                                     unsigned top_k, unsigned min_slots, bool enabled) {
    if (!width || slots.empty() || slots.size() > std::numeric_limits<unsigned>::max() / width)
        return {};
    DsaSlotPlan plan{width, 0, top_k};
    bool eligible = enabled && slots.size() >= min_slots;
    for (const auto &slot : slots) {
        if (slot.used > capacity || width > capacity - slot.used) return {};
        if (plan.first_selected(slot.used) != 0) eligible = false;
    }
    if (eligible) plan.projection_rows = static_cast<unsigned>(slots.size()) * width;
    return plan;
}

} // namespace strix::exec
