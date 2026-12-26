#pragma once
#include <cstdint>

namespace strix::tier {

// Replace the conservative floor whenever every live deferred owner
// (prefill scratch, and drafter when drafting) has been priced.
constexpr std::uint64_t deferred_reserve(bool drafting, bool prefill_priced, bool drafter_priced,
                                         std::uint64_t pending, std::uint64_t headroom,
                                         std::uint64_t floor) {
    const bool priced = prefill_priced && (!drafting || drafter_priced);
    return priced ? pending + headroom : floor;
}

// When native prefill defers its row scratch into TierStream's transient arena
// lease, only the non-leased persistent budget (context-scaled + fixed) needs to
// be reserved outside the TierStream arena.
constexpr std::uint64_t prefill_pending_bytes(std::uint64_t full_bytes, std::uint64_t row_bytes,
                                              bool transient_lease) {
    return transient_lease && full_bytes >= row_bytes ? full_bytes - row_bytes : full_bytes;
}

// Borrow the immutable base image: the full matrix on world == 1, or this rank's
// TP2 vocabulary slice on world == 2 when the drafter runs the full split head
// (no shortlist or extra-row gathers). A transformed target must keep the drafter's
// own upload even when its byte count coincides.
constexpr bool borrow_base_rows(unsigned world, bool transformed, std::uint64_t resident,
                                std::uint64_t required, bool split_head = false) {
    if (transformed || resident == 0 || required == 0) return false;
    if (world == 1) return resident == required;
    return world == 2 && split_head && resident == required;
}

constexpr bool guard_drafts(unsigned slots, unsigned decoding, bool prompt, bool fixed, bool file_lru) {
    return slots == 1 && decoding == 1 && !prompt && !fixed && file_lru;
}

}  // namespace strix::tier
