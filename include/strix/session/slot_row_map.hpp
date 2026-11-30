#pragma once
// Row map of a multi-slot batch for kernels that walk every group in ONE launch (instead of one launch per group).
// A batch is the slot book's plan (strix/session/slot_book.hpp): group g = rows [row0, row0 + rows) of the batch, at
// positions pos0.. of slot `slot`. The map gives every row its group, its position in its slot and the first row of its
// slot in a slot-major cache (slot s owns cache rows [s * stride, (s + 1) * stride)). A kernel that reads row r's operands
// through the map gets exactly what the lone slot window gives row r, so row r's bits do not depend on the batch.
// Plain data (trivially copyable, fixed size): device code receives it by value as a kernel argument.
// Home: shared (session); backend-neutral.
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include "strix/session/slot_book.hpp"

namespace strix::session {

inline constexpr std::uint32_t kRowMapRows = 16U;  // rows of one batch (= the decode window budget); groups <= rows

struct RowSlotMap {
    std::uint32_t rows = 0, groups = 0;
    std::uint32_t pos[kRowMapRows] = {};         // row r: its position in its slot
    std::uint32_t cache_row0[kRowMapRows] = {};  // row r: slot-major cache row of its slot's position 0
    std::uint32_t group_of[kRowMapRows] = {};    // row r: its group
    std::uint32_t row0[kRowMapRows] = {};        // group g: first batch row
    std::uint32_t count[kRowMapRows] = {};       // group g: rows
    std::uint32_t slot[kRowMapRows] = {};        // group g: slot
};
static_assert(std::is_trivially_copyable_v<RowSlotMap>);

// The map of a planned batch. `stride` = cache rows per slot (the slot capacity); `slots` = slots of the cache.
// Groups must be the book's layout: consecutive, non-empty, in row order, one per slot, inside the capacity, and every
// cache row (slots * stride) addressable as an unsigned 32-bit row index.
inline RowSlotMap make_row_slot_map(const SlotBook::Group* groups, std::size_t n_groups, std::uint32_t slots,
                                    std::uint32_t stride) {
    if (groups == nullptr || n_groups == 0U || n_groups > kRowMapRows) throw std::invalid_argument("row slot map: 1..16 groups");
    if (slots == 0U || stride == 0U || std::uint64_t(slots) * stride > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("row slot map: slots * stride must fit 32-bit cache rows");
    RowSlotMap m;
    for (std::size_t gi = 0; gi < n_groups; ++gi) {
        const auto& g = groups[gi];
        if (g.slot >= slots) throw std::invalid_argument("row slot map: slot out of range or repeated");
        // At most 16 groups: reuse the fixed-size group table, without allocating by cache capacity.
        for (std::uint32_t prev = 0; prev < m.groups; ++prev)
            if (m.slot[prev] == g.slot) throw std::invalid_argument("row slot map: slot out of range or repeated");
        if (g.rows == 0U || g.row0 != m.rows || g.rows > kRowMapRows - m.rows)
            throw std::invalid_argument("row slot map: groups must be consecutive non-empty rows, 16 in total at most");
        if (std::uint64_t(g.pos0) + g.rows > stride) throw std::invalid_argument("row slot map: rows past the slot capacity");
        m.row0[m.groups] = g.row0;
        m.count[m.groups] = g.rows;
        m.slot[m.groups] = g.slot;
        for (std::uint32_t i = 0; i < g.rows; ++i) {
            m.pos[m.rows] = g.pos0 + i;
            m.cache_row0[m.rows] = g.slot * stride;
            m.group_of[m.rows] = m.groups;
            ++m.rows;
        }
        ++m.groups;
    }
    return m;
}
inline RowSlotMap make_row_slot_map(const std::vector<SlotBook::Group>& plan, std::uint32_t slots, std::uint32_t stride) {
    return make_row_slot_map(plan.data(), plan.size(), slots, stride);
}

}  // namespace strix::session
