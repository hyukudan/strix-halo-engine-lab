#pragma once

#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include "strix/weight/formats/scalar_float.hpp"

namespace strix::lowprec {
constexpr std::uint8_t high_even_code(std::uint8_t pair, std::uint64_t k) {
    return static_cast<std::uint8_t>((k & 1) ? pair & 15 : pair >> 4);
}

inline float decode_high_even(std::uint8_t pair, std::uint64_t k, std::uint8_t block, float secondary) {
    if (block > 0x7e || !(secondary > 0) || !std::isfinite(secondary))
        throw std::invalid_argument("invalid NVFP4 scale");
    namespace fp = weight::scalar_float;
    return (fp::e2m1(high_even_code(pair, k)) * fp::e4m3(block)) * secondary;
}

// Scalar reference for [expert, row, column]. Dense matrices have one expert.
// Scale values are checked on access. This view does not admit device launches.
struct Nvfp4HighEvenView {
    using Size = std::uint64_t;
    Size experts, rows, columns;
    std::span<const std::uint8_t> codes, scales;
    std::span<const float> secondary;

    bool valid_layout() const {
        if (!experts || !rows || !columns || rows % 128 || columns % 128 ||
            experts > UINT64_MAX / rows || experts * rows > UINT64_MAX / (columns / 2))
            return false;
        const Size bytes = experts * rows * (columns / 2);
        return codes.size() == bytes && scales.size() == bytes / 8 && secondary.size() == experts &&
               reinterpret_cast<std::uintptr_t>(codes.data()) % 16 == 0 &&
               reinterpret_cast<std::uintptr_t>(scales.data()) % 16 == 0;
    }

    float at(Size e, Size n, Size k) const {
        if (!valid_layout())
            throw std::invalid_argument("invalid NVFP4 layout");
        if (e >= experts || n >= rows || k >= columns)
            throw std::out_of_range("NVFP4 coordinate");
        const Size code = (e * rows + n) * (columns / 2) + k / 2;
        // cuBLAS 1D block scaling, 128 rows by four groups per tile.
        const Size stride = columns / 16;
        const Size g = k / 16;
        const Size tile = (n / 128) * (stride / 4) + g / 4;
        const Size scale = e * rows * stride + tile * 512 +
                           (n % 32) * 16 + (n % 128 / 32) * 4 + g % 4;
        return decode_high_even(codes[code], k, scales[scale], secondary[e]);
    }
};
} // namespace strix::lowprec
