#pragma once
#include <cstdint>

namespace strix::tier {

// Only a fully priced prefill-only plan can replace the conservative floor.
// An unpriced drafter can still be live when prefill scratch is committed.
constexpr std::uint64_t deferred_reserve(bool drafting, bool prefill_only, std::uint64_t pending,
                                         std::uint64_t headroom, std::uint64_t floor) {
    return !drafting && prefill_only ? pending + headroom : floor;
}

// Only borrow the immutable base image. A sliced or transformed target
// must keep the drafter's own upload even when its byte count coincides.
constexpr bool borrow_base_rows(unsigned world, bool transformed, std::uint64_t resident, std::uint64_t required) {
    return world == 1 && !transformed && resident != 0 && resident == required;
}

constexpr bool guard_drafts(unsigned slots, unsigned decoding, bool prompt, bool fixed, bool file_lru) {
    return slots == 1 && decoding == 1 && !prompt && !fixed && file_lru;
}

}  // namespace strix::tier
