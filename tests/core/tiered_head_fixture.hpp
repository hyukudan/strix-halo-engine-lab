#pragma once

#include "core/tiered_head_math.hpp"

#include <random>
#include <stdexcept>
#include <vector>

namespace tiered_head_test {

namespace th = strix::core::tiered_head;
namespace sf = strix::weight::scalar_float;
using th::Format;
using th::Order;
using Bytes = std::vector<std::uint8_t>;

inline void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

inline void put(std::uint8_t* p, std::uint16_t bits) {
    p[0] = static_cast<std::uint8_t>(bits);
    p[1] = static_cast<std::uint8_t>(bits >> 8U);
}
inline void set(Bytes& w, unsigned width, unsigned token, unsigned k, float value) {
    put(w.data() + (std::size_t{token} * width + k) * 2U, sf::bf16_encode(value));
}

inline Bytes random_weights(th::Shape s, std::mt19937& rng) {
    Bytes w(s.rows * s.row_bytes, 0x7fU);
    for (unsigned id = 0; id < s.rows; ++id) {
        auto* row = w.data() + id * s.row_bytes;
        for (unsigned j = 0; j < th::native_bytes(s.format, s.width); ++j)
            row[j] = static_cast<std::uint8_t>(rng());
        if (s.format == Format::bf16 || s.format == Format::f16) {
            for (unsigned j = 0; j < s.width; ++j) {
                const float value = static_cast<float>(static_cast<int>(rng() % 8192U) - 4096) / 4096.0F;
                std::uint16_t h{};
                if (s.format == Format::bf16) h = sf::bf16_encode(value);
                else require(strix::weight::ieee_half::encode_finite(value, h), "finite half");
                put(row + 2U * j, h);
            }
        } else if (s.format == Format::q8_0) {
            for (unsigned b = 0; b < s.width / 32U; ++b) put(row + b * 34U, b % 3U ? 0x2100U : 0x9900U);
        } else {
            for (unsigned b = 0; b < s.width / 256U; ++b) {
                put(row + b * 144U, 0x1501U);
                put(row + b * 144U + 2U, 0x2111U);
            }
        }
    }
    return w;
}

}  // namespace tiered_head_test
