#pragma once

#include <cstdint>
#if !defined(__HIPCC__)
#include <bit>
#endif

namespace strix::core {

// One wave owns a list. Every lane participates in every scan, including
// zero-filled lanes in the final group. Scan returns the inclusive prefix
// and broadcasts the last lane's prefix as the group total.
struct MaskPrefix {
    unsigned inclusive, total;
};

template <class Scan>
#if defined(__HIPCC__)
__device__
#endif
inline void compact_mask_lane(const std::uint32_t* mask, unsigned tiles, unsigned first, unsigned carry,
    std::int32_t* entries, unsigned lane, Scan scan) {
    const unsigned words = (tiles + 31U) / 32U;
    for (unsigned base = 0; base < words; base += 32U) {
        const unsigned w = base + lane;
        unsigned bits = w < words ? mask[w] : 0U;
        if (w + 1U == words && tiles % 32U) bits &= (1U << (tiles % 32U)) - 1U;
#if defined(__HIPCC__)
        const unsigned count = static_cast<unsigned>(__builtin_popcount(bits));
#else
        const unsigned count = static_cast<unsigned>(std::popcount(bits));
#endif
        const MaskPrefix prefix = scan(count, lane);
        unsigned pos = carry + (prefix.inclusive - count);
        carry += prefix.total;
        while (bits) {
#if defined(__HIPCC__)
            const unsigned b = static_cast<unsigned>(__builtin_ctz(bits));
#else
            const unsigned b = static_cast<unsigned>(std::countr_zero(bits));
#endif
            entries[pos++] = static_cast<std::int32_t>(first + 32U * w + b);
            bits &= bits - 1U;
        }
    }
}

}  // namespace strix::core
