#pragma once

#include <cstdint>
#include <limits>

namespace strix {

// Zero means the table type or width cannot be used by a PLE gather.
[[nodiscard]] constexpr std::uint64_t ple_stored_row_bytes(
    std::uint32_t type, std::uint64_t width) noexcept {
    if (type == 30U && width <= std::numeric_limits<std::uint64_t>::max() / 2U)
        return width * 2U;
    if (width % 32U != 0U) return 0;
    if (type == 20U) return width / 32U * 18U;
    if (type == 7U) return width / 32U * 24U;
    if (type == 8U && width / 32U <= std::numeric_limits<std::uint64_t>::max() / 34U)
        return width / 32U * 34U;
    return 0;
}

// Stored row bytes of the table formats the resident (device-gathered, graph-captured) PLE path
// decodes on the device; zero refuses the format there. BF16 rows are copied; Q8_0 rows decode as
// fp16 scale x int8 and Q5_1 rows as fp16 scale x 5-bit code + fp16 minimum, in FP32 with BF16
// round-to-nearest-even. IQ4_NL uses the shared nonlinear codebook and the same rounding.
// A refused format keeps the file-backed host lookup (eager) and captured execution refuses it.
[[nodiscard]] constexpr std::uint64_t ple_resident_row_bytes(
    std::uint32_t type, std::uint64_t width) noexcept {
    return type == 30U || type == 8U || type == 7U || type == 20U ? ple_stored_row_bytes(type, width) : 0;
}

}  // namespace strix
