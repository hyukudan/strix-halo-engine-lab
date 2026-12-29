#pragma once

// CPU draft h64-combined-v1. Keep the tiered payload (including optional
// residuals), replace its alignment padding with packed sign IDs, then
// align the complete matrix to 128 bytes. Shape and mode are out of band.
#include "strix/weight/rot_lut_adaptive_rot.hpp"
#include "strix/weight/rot_lut_h64_tiered.hpp"

namespace strix::weight::rot_lut::h64::combined {
constexpr Layout layout(std::size_t rows, std::size_t columns, bool extra = false) {
    auto l = h64::layout(rows, columns, extra);
    l.base += (l.weights / 64 + 1) / 2;
    l.bytes = (l.base + l.residual + 127) / 128 * 128;
    return l;
}

namespace detail {
// D0 * Did before the incumbent transform gives H * Did. The same
// involution after decode restores the original basis. Absolute residual
// ordering and BF16 truncation both commute with these sign changes.
inline void flip(std::span<float> x, unsigned id) {
    const auto mask = adaptive::signs[0] ^ adaptive::signs[id];
    for (unsigned i = 0; i < 64; ++i)
        if ((mask >> i) & 1U) x[i] = -x[i];
}

// Exhaustive joint search on the shared scale grid. Keep ID zero on ties.
// The tiered encoder repeats the winning fit to write its canonical bytes.
inline unsigned select(const Group& x, float rms) {
    unsigned winner = 0;
    double best = std::numeric_limits<double>::infinity();
    std::array<Byte, 20> scratch{};
    for (unsigned id = 0; id < adaptive::signs.size(); ++id) {
        const auto rotated = adaptive::rotate(x, id);
        for (unsigned t = 0; t < 16; ++t) {
            const double loss = h64::detail::fit(rotated, h64::detail::scale(rms, t), scratch);
            if (loss < best) {
                best = loss;
                winner = id;
            }
        }
    }
    return winner;
}
} // namespace detail

inline std::vector<Byte> encode(std::span<const float> input, std::size_t rows,
                                std::size_t columns, bool extra = false) {
    const auto l = layout(rows, columns, extra);
    h64::detail::check(input.size() == l.weights);
    std::vector<float> work(input.begin(), input.end());
    std::vector<Byte> ids((l.weights / 64 + 1) / 2);
    for (std::size_t start = 0; start < input.size();) {
        const auto n = std::min<std::size_t>(40 * 64, input.size() - start);
        double energy = 0;
        for (float v : input.subspan(start, n)) {
            h64::detail::check(std::isfinite(v) && std::abs(v) <= std::numeric_limits<float>::max() / 1024);
            energy += double(v) * v;
        }
        const float rms = static_cast<float>(std::sqrt(energy / static_cast<double>(n)));
        for (std::size_t offset = 0; offset < n; offset += 64) {
            const auto g = (start + offset) / 64;
            Group x{};
            std::copy_n(input.data() + g * 64, 64, x.data());
            const unsigned id = rms ? detail::select(x, rms) : 0;
            ids[g / 2] |= static_cast<Byte>(id << (4 * (g % 2)));
            detail::flip(std::span<float>(work).subspan(g * 64, 64), id);
        }
        start += n;
    }
    auto data = h64::encode(work, rows, columns, extra);
    data.resize(l.bytes);
    std::copy(ids.begin(), ids.end(), data.data() + l.base + l.residual - ids.size());
    return data;
}

inline std::vector<float> decode(std::span<const Byte> data, std::size_t rows,
                                 std::size_t columns, bool extra = false) {
    const auto l = layout(rows, columns, extra);
    const auto plain = h64::layout(rows, columns, extra);
    h64::detail::check(data.size() == l.bytes);
    for (auto v : data.subspan(l.base + l.residual)) h64::detail::check(!v);
    const auto ids = data.subspan(plain.base + plain.residual, l.base - plain.base);
    if ((l.weights / 64) % 2) h64::detail::check(ids.back() < 16);
    std::vector<Byte> payload(plain.bytes);
    std::copy_n(data.data(), plain.base + plain.residual, payload.data());
    auto out = h64::decode(payload, rows, columns, extra);
    for (std::size_t g = 0; g < l.weights / 64; ++g)
        detail::flip(std::span<float>(out).subspan(g * 64, 64), (ids[g / 2] >> (4 * (g % 2))) & 15U);
    return out;
}
} // namespace strix::weight::rot_lut::h64::combined
