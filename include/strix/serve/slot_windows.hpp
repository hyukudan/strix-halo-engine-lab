#pragma once
// Shared slot-window contract of the cohort layer (serve::FixedKvCohort decoders).
// A decoder that stages several lanes' windows in one pass (stage_slot_rows / commit_slot_rows) or runs one decode
// row per lane (decode_slots) checks the same geometry: every slot in range, each window 1..max_window rows, no slot
// twice in one pass, the rows matching the tokens and the picks, 1..max_rows rows per pass, and per commit one kept
// count per window of at most its rows. These checks live here once; an engine decoder keeps only its own state
// checks (live slot, capacity) and its device hooks. Host bookkeeping only: no ids or device state depend on it.
#include "strix/session/slot_rows.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::serve {

struct SlotWindowLimits {
    std::uint32_t slots = 0;       // valid slots are 0 .. slots - 1
    std::uint32_t max_window = 1;  // rows of one lane's window
    std::uint32_t max_rows = 1;    // rows of one pass over all lanes
};

namespace slot_windows_detail {
[[noreturn]] inline void refuse(std::string_view who, const char* what) {
    std::string message(who);
    message += ": ";
    message += what;
    throw std::invalid_argument(message);
}
}  // namespace slot_windows_detail

inline void check_slot_index(std::string_view who, std::uint32_t slot, std::uint32_t slots) {
    if (slot < slots) return;
    std::string message(who);
    message += ": slot out of range";
    throw std::out_of_range(message);
}

// The windows of one mixed pass; returns the pass's rows (the sum of the windows' rows).
inline std::size_t check_slot_windows(std::string_view who, std::span<const session::SlotRows> lanes,
                                      std::size_t tokens, std::size_t top, SlotWindowLimits limits) {
    std::size_t rows = 0;
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        check_slot_index(who, lanes[i].slot, limits.slots);
        if (lanes[i].rows == 0U || lanes[i].rows > limits.max_window)
            slot_windows_detail::refuse(who, "a window of 1..max_slot_window() rows");
        for (std::size_t j = 0; j < i; ++j)
            if (lanes[j].slot == lanes[i].slot) slot_windows_detail::refuse(who, "two windows of one slot");
        rows += lanes[i].rows;
    }
    if (rows == 0U || rows != tokens || rows != top || rows > limits.max_rows)
        slot_windows_detail::refuse(who, "staged rows do not match the windows");
    return rows;
}

// Keep each lane's window intact and in order when one logical round
// needs several physical forwards. The caller validates the whole round first.
template <class Run>
void for_each_slot_pass(std::span<const session::SlotRows> windows, std::uint32_t physical_rows, Run&& run) {
    std::size_t first = 0, offset = 0;
    while (first < windows.size()) {
        std::size_t end = first, rows = 0;
        while (end < windows.size() && rows + windows[end].rows <= physical_rows)
            rows += windows[end++].rows;
        if (end == first) throw std::logic_error("slot window exceeds the physical pass");
        run(first, end - first, offset, rows);
        first = end;
        offset += rows;
    }
}

// One decode row per lane.
inline void check_slot_decode(std::string_view who, std::span<const std::uint32_t> slots, std::size_t tokens,
                              std::size_t top, SlotWindowLimits limits) {
    if (slots.empty() || slots.size() != tokens || slots.size() != top || slots.size() > limits.max_rows)
        slot_windows_detail::refuse(who, "decode rows do not match the lanes");
    for (std::size_t i = 0; i < slots.size(); ++i) {
        check_slot_index(who, slots[i], limits.slots);
        for (std::size_t j = 0; j < i; ++j)
            if (slots[j] == slots[i]) slot_windows_detail::refuse(who, "two decode rows of one slot");
    }
}

// Validate every lane before the backend publishes any state. The bound can
// be the number of decided rows when a physical owner contains padding.
template <class Available>
inline void check_slot_keeps(std::string_view who, std::size_t groups,
                             std::span<const std::uint32_t> keep, Available available) {
    if (keep.size() != groups) slot_windows_detail::refuse(who, "one kept count per staged window");
    for (std::size_t i = 0; i < groups; ++i)
        if (keep[i] > available(i)) slot_windows_detail::refuse(who, "kept rows past the window");
}

inline void check_slot_keeps(std::string_view who, std::span<const session::SlotRows> lanes,
                             std::span<const std::uint32_t> keep) {
    check_slot_keeps(who, lanes.size(), keep, [&](std::size_t i) { return lanes[i].rows; });
}

// Publish only committed prefixes from one retained physical pass. Validate the
// complete decision first. A rejected or cancelled tail still occupies rows in
// the image, so the next window starts after the full staged span.
template <class Publish>
void for_each_kept_slot(std::string_view who, std::span<const session::SlotRows> lanes,
                        std::span<const std::uint32_t> keep, Publish&& publish) {
    check_slot_keeps(who, lanes, keep);
    std::size_t offset = 0;
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        if (keep[i]) publish(lanes[i].slot, offset, keep[i]);
        offset += lanes[i].rows;
    }
}

}  // namespace strix::serve
