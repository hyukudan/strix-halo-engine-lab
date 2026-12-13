#pragma once

#include "cpu/weight/rot_lut.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace strix::cpu::detail {

namespace rl = weight::rot_lut;

// Decode a weight group once for up to four input rows. The integer dots
// are independent. The group and tile FP32 folds remain in ascending order.
template <unsigned Bits, class Decoder>
void rot_lut_rows(const rl::PackMatrix& w, const rl::ActivationPack& a, std::span<float> out) {
    using S = rl::Storage<Bits>;
    rl::Header<Bits> header;
    if (const char* why = rl::Header<Bits>::read(w.header, header); *why) throw std::invalid_argument(why);
    const auto blocks = w.columns / rl::kTile;
    if (!rl::admits(w.columns) || w.rows == 0 || w.header.size() != S::header_bytes ||
        w.row_scales.size() != std::size_t{w.rows} * 4U || w.tiles.size() != S::row_bytes(w.columns) * w.rows ||
        a.columns != w.columns || a.rows == 0 || a.rows > 64 || a.codes.size() != a.rows * a.columns ||
        a.scales.size() != a.rows * blocks || out.size() != a.rows * w.rows)
        throw std::invalid_argument("CPU rot-lut: invalid matrix or activation layout");
    for (std::size_t n = 0; n < w.rows; ++n)
        if (!std::isfinite(w.row_scale(n))) throw std::invalid_argument("CPU rot-lut: non-finite row scale");

    std::array<std::int8_t, 64> levels{};
    for (unsigned i = 0; i < (1U << Bits); ++i) levels[i] = static_cast<std::int8_t>(header.level(i));
    const Decoder decoder(levels.data());
    for (std::size_t m = 0; m < a.rows; m += 4) {
        const auto count = std::min<std::size_t>(4, a.rows - m);
        for (std::size_t n = 0; n < w.rows; ++n) {
            const float scale = w.row_scale(n);
            float acc[4]{};
            for (std::size_t b = 0; b < blocks; ++b) {
                const auto* tile = w.tiles.data() + (n * blocks + b) * S::tile_bytes;
                float sum[4]{};
                for (unsigned g = 0; g < rl::kGroups; ++g) {
                    const auto group = decoder.template load<Bits>(tile, g);
                    const unsigned tier = S::tier(tile, g);
                    for (std::size_t r = 0; r < count; ++r) {
                        const auto* x = a.codes.data() + (m + r) * a.columns + b * rl::kTile + g * rl::kGroup;
                        sum[r] = rl::fold_group(tier, decoder.dot(group, x), sum[r]);
                    }
                }
                for (std::size_t r = 0; r < count; ++r)
                    acc[r] = rl::fold_tile(sum[r], scale, a.scales[(m + r) * blocks + b], acc[r]);
            }
            for (std::size_t r = 0; r < count; ++r) out[(m + r) * w.rows + n] = acc[r];
        }
    }
}

template <class Decoder>
void rot_lut_product(const rl::PackMatrix& w, const rl::ActivationPack& a, std::span<float> out) {
    if (w.bits == 4) return rot_lut_rows<4, Decoder>(w, a, out);
    if (w.bits == 6) return rot_lut_rows<6, Decoder>(w, a, out);
    throw std::invalid_argument("CPU rot-lut: unsupported bit width");
}

}  // namespace strix::cpu::detail
