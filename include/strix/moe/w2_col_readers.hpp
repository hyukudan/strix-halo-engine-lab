#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_W2_HD __host__ __device__
#else
#define STRIX_W2_HD
#endif

namespace strix::moe {

// Stable, strictly increasing union indices per expert, padded to capacity.
// slot_to_list maps slots to compact expert rows (null means one row per slot).
// Matching slots must name the same union. Count > capacity signals overflow.
struct NzView {
    const std::uint16_t* idx = nullptr;
    const std::uint16_t* count = nullptr;
    const unsigned* slot_to_list = nullptr;
    unsigned capacity = 0;
};

// Consume one 32-column group at a time, retaining the original shuffle lanes.
// A missing or overflowing list scans all activations, as does a dense union.
struct W2NzCursor {
    const std::uint16_t* next = nullptr;
    unsigned remaining = 0;

    template<bool List>
    STRIX_W2_HD static W2NzCursor begin(NzView nz, unsigned slot, std::size_t mid) {
        if constexpr (List) {
            if (nz.idx && nz.count && mid <= 65535U) {
                const auto row = nz.slot_to_list ? nz.slot_to_list[slot] : slot;
                const unsigned n = nz.count[row];
                if (n <= nz.capacity && n < mid)
                    return {nz.idx + std::size_t(row) * nz.capacity, n};
            }
        }
        return {};
    }

    STRIX_W2_HD unsigned mask(std::size_t k) {
        if (!next) return ~0U;
        unsigned bits = 0;
        while (remaining && *next < k + 32) {
            const unsigned j = *next++;
            --remaining;
            if (j >= k) bits |= 1U << (j - k);
        }
        return bits;
    }
};

// planes starts immediately after codes, in transpose or validated pack_s2 order.
template<bool S2>
STRIX_W2_HD inline std::uint8_t w2_scale(const std::uint8_t* planes, std::size_t experts,
    std::size_t groups, std::size_t width, std::size_t e, std::size_t g, std::size_t d) {
    if constexpr (!S2) return planes[(e * groups + g) * width + d];
    const unsigned base = planes[e * width + d];
    const auto rows = (groups + 3) / 4;
    const auto* delta = planes + experts * width;
    const auto* column = delta + e * rows * width + d;
    if (base != 255)
        return static_cast<std::uint8_t>(base + ((column[(g / 4) * width] >> (2 * (g % 4))) & 3U));
    std::uint32_t ordinal = 0;
    for (unsigned i = 0; i < 4; ++i)
        ordinal |= std::uint32_t(column[i * width]) << (8 * i);
    return delta[experts * rows * width + std::size_t(ordinal) * groups + g];
}

} // namespace strix::moe

#undef STRIX_W2_HD
