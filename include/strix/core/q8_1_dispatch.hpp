#pragma once

#include <cstdint>
#include <limits>

namespace strix::core::act_q8_1 {

enum class Route { exact, t3, t4 };

struct Buffer {
    std::uintptr_t address;
    std::uint64_t bytes;

    constexpr bool fits(std::uint64_t required, unsigned alignment) const noexcept {
        return address && address % alignment == 0 && bytes >= required &&
               required <= (std::numeric_limits<std::uintptr_t>::max)() - address;
    }
};

struct CompactTile {
    unsigned tokens, k, rows, wave_size;
    Buffer weights, input, codes, scales, output;
    bool prequantized = false;
};

// Candidate selection only. The caller owns numerical admission, non-aliasing
// and validation of the independent exact path. No padded token rows.
[[nodiscard]] constexpr Route select_iu4_g64(const CompactTile& tile) noexcept {
    const std::uint64_t t = tile.tokens, k = tile.k, rows = tile.rows;
    if ((t != 3 && t != 4) || tile.wave_size != 32 || !rows || !k || k % 64)
        return Route::exact;

    // Bound unsigned thread indices for the 8-wave matmul and quantizer.
    constexpr auto limit = (std::numeric_limits<std::uint32_t>::max)();
    const auto elements = t * k;
    if (rows > limit / 32 || elements > limit) return Route::exact;

    // IU4 SoA has one FP16 scale after every 64 codes in aggregate.
    if (!tile.weights.fits(rows * (k / 2 + k / 64 * 2), 16) ||
        !tile.codes.fits(elements, 16) || !tile.scales.fits(elements / 64 * 4, 4) ||
        !tile.output.fits(t * rows * 4, 4) ||
        (!tile.prequantized && !tile.input.fits(elements * 4, 8)))
        return Route::exact;
    return t == 3 ? Route::t3 : Route::t4;
}

} // namespace strix::core::act_q8_1
