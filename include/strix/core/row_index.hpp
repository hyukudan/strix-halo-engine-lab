#pragma once

#include <cstdint>
#include <stdexcept>

namespace strix::core::rows {

// Exact coordinates for a flattened launch with an invariant row width. Plan once on the host.
// Only the local element index is 32 bit. The base position, pitches and addresses retain their own widths.
class RowIndex32 {
public:
    struct Coordinates {
        std::uint32_t row, column;
    };

    [[nodiscard]] static constexpr std::uint32_t max_rows(std::uint32_t width) noexcept {
        return width ? UINT32_MAX / width : 0U;
    }

    constexpr RowIndex32(std::uint32_t width, std::uint64_t elements) : width_(width), scale_(max_rows(width)) {
        if (!width || elements > UINT32_MAX) throw std::invalid_argument("row index: invalid width or launch extent");
    }

    // Let B = 2^32 and m = floor((B - 1) / w). Then 1 <= B - m*w <= w, so for i < B
    // the approximation i*m/B is below i/w by at most i/B < 1. Its high word therefore
    // needs at most one correction. Both q*w and the uncorrected remainder fit in 32 bits.
    [[nodiscard]]
#if defined(__HIPCC__) || defined(__CUDACC__)
    __host__ __device__
#endif
    constexpr Coordinates operator()(std::uint32_t i) const noexcept {
        const auto q = static_cast<std::uint32_t>((std::uint64_t{i} * scale_) >> 32U);
        const auto r = i - q * width_;
        return r >= width_ ? Coordinates{q + 1U, r - width_} : Coordinates{q, r};
    }

private:
    std::uint32_t width_, scale_;
};

}  // namespace strix::core::rows
