#pragma once

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_VAR16_HD __host__ __device__
#else
#define STRIX_VAR16_HD
#endif

namespace strix::moe::var16 {

inline constexpr unsigned fragment = 16;
inline constexpr unsigned max_rows = 7 * fragment;

struct Tile {
    unsigned expert, first, rows;

    STRIX_VAR16_HD constexpr unsigned fragments() const {
        return (rows + fragment - 1) / fragment;
    }
};

// Each nonempty expert contributes at most one partial tile.
STRIX_VAR16_HD constexpr unsigned capacity(unsigned experts, unsigned slots) {
    return experts + slots / max_rows;
}

STRIX_VAR16_HD constexpr Tile next(unsigned expert, unsigned first, unsigned end) {
    const unsigned left = end - first;
    return {expert, first, left < max_rows ? left : max_rows};
}

} // namespace strix::moe::var16

#undef STRIX_VAR16_HD
