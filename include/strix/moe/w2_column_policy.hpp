#pragma once

#include <bit>
#include <cstdint>
#include <span>

namespace strix::moe {

// CPU counterpart of a wave32 ballot. Only +/-0 are inactive, even with
// subnormals. Arithmetic identity requires finite decoded weights and inputs,
// round-to-nearest, gradual underflow and separate multiply/add in column order.
[[nodiscard]] constexpr std::uint32_t w2_activity(std::span<const float, 32> block) noexcept {
    std::uint32_t mask = 0;
    for (unsigned i = 0; i < 32; ++i)
        if (std::bit_cast<std::uint32_t>(block[i]) & 0x7fffffffU)
            mask |= std::uint32_t{1} << i;
    return mask;
}

template<class Visit>
constexpr void visit_w2_columns(std::uint32_t mask, Visit visit) {
    while (mask) {
        visit(static_cast<unsigned>(std::countr_zero(mask)));
        mask &= mask - 1U;
    }
}

struct W2BlockReads {
    std::uint64_t dense, skipped_path;
    constexpr std::uint64_t saved() const noexcept { return dense - skipped_path; }
};

// Logical weight bytes per MXFP4 block across all output rows. Each
// active column reads a nibble per row. A live block reads its scales once.
// Excludes activation loads, cache effects and transaction rounding.
[[nodiscard]] constexpr W2BlockReads w2_block_reads(std::uint32_t mask, unsigned rows) noexcept {
    const std::uint64_t width = rows;
    if (!rows || rows % 2) return {};
    return {17 * width, mask ? width + (width / 2) * static_cast<unsigned>(std::popcount(mask)) : 0};
}

} // namespace strix::moe
