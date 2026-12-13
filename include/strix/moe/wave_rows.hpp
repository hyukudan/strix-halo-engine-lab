#pragma once

#include "strix/moe/h32.hpp"

namespace strix::moe_core {

// Native GGML kind masks for the shared wave-rows launcher. H32 is a separate basis and requires a complete triplet.
[[nodiscard]] constexpr bool moe_wave_rows_kinds(std::uint32_t gate_mask, std::uint32_t up_mask,
    std::uint32_t down_mask) noexcept {
    constexpr std::uint32_t gate_up_set = (1U << 12U) | (1U << 13U) | (1U << 8U) | (1U << 20U);
    constexpr std::uint32_t down_set = gate_up_set | (1U << 7U) | (1U << 14U);
    return gate_mask != 0U && gate_mask == up_mask && (gate_mask & gate_up_set) == gate_mask && down_mask != 0U &&
        (down_mask & down_set) == down_mask;
}
[[nodiscard]] constexpr bool moe_wave_rows_triplet(std::uint32_t gate, std::uint32_t up, std::uint32_t down) noexcept {
    if (h32::paired(gate, up, down)) return true;
    return gate < 32U && up < 32U && down < 32U && moe_wave_rows_kinds(1U << gate, 1U << up, 1U << down);
}

// The expanded target binds the same stored weights for serial, grouped prompt
// and wave-row verification. Neither H32 nor IQ4_NL is in that contract.
[[nodiscard]] constexpr bool moe_expanded_triplet(std::uint32_t gate, std::uint32_t up, std::uint32_t down) noexcept {
    return (gate == 8U || gate == 12U || gate == 13U) && down != 20U && moe_wave_rows_triplet(gate, up, down);
}

// Eight output waves stage one native packed weight row each. Reserve at most 24 KiB of LDS
// for the staged union, including any down-projection dot scratch already allocated by the block.
[[nodiscard]] constexpr unsigned moe_exact_cohort_weight_tile_bytes(unsigned active_rows, unsigned output_width,
    unsigned packed_row_bytes, unsigned dot_bytes = 0U) noexcept {
    constexpr unsigned max_lds = 24U * 1024U;
    constexpr unsigned output_tile = 8U;
    if (active_rows < 16U || active_rows > 32U || !output_width || output_width % output_tile ||
        !packed_row_bytes || packed_row_bytes % 4U || dot_bytes > max_lds ||
        packed_row_bytes > (max_lds - dot_bytes) / output_tile) return 0U;
    return output_tile * packed_row_bytes;
}

} // namespace strix::moe_core
