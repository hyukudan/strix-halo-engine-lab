#pragma once

#include "strix/numeric/f16_bits.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <stdexcept>

namespace strix::weight {

inline float half_round(float x) {
    using namespace numeric::f16_bits;
    return f16_bits_to_f32(f32_to_f16_bits(x));
}

// Reference arithmetic for finite inputs under the default nearest-even mode.
inline float dynamic_int8(std::span<const float> input, std::span<std::int8_t> codes) {
    if (input.empty() || codes.size() != input.size()) throw std::invalid_argument("activation row size");
    float peak = 0;
    for (const float v : input) peak = std::max(peak,std::abs(v));
    const float scale = half_round(std::max(peak / 127.F,0x1p-24F));
    for (std::size_t i = 0; i < input.size(); ++i)
        codes[i] = static_cast<std::int8_t>(std::clamp(std::nearbyint(input[i] / scale),-127.F,127.F));
    return scale;
}

struct FractionalKV {
    std::array<std::uint8_t,16> packed{};
    std::uint16_t scale{}, offset{};

    static FractionalKV encode(std::span<const float,32> group) {
        using namespace numeric::f16_bits;
        const auto [low,high] = std::minmax_element(group.begin(),group.end());
        const float span = *high > *low ? *high - *low : std::abs(*high);
        FractionalKV result;
        result.scale = f32_to_f16_bits(std::max(span / 15.F,0x1p-24F));
        const float s = f16_bits_to_f32(result.scale);
        result.offset = f32_to_f16_bits(*low / s);
        const float o = f16_bits_to_f32(result.offset);
        for (unsigned i = 0; i < group.size(); ++i) {
            const auto code = static_cast<unsigned>(std::clamp(std::nearbyint(group[i] / s - o),0.F,15.F));
            result.packed[i/2] |= static_cast<std::uint8_t>(code << (4 * (i%2)));
        }
        return result;
    }

    float decode(unsigned i) const {
        using namespace numeric::f16_bits;
        const unsigned q = (packed.at(i/2) >> (4 * (i%2))) & 15;
        return (static_cast<float>(q) + f16_bits_to_f32(offset)) * f16_bits_to_f32(scale);
    }
};
} // namespace strix::weight
