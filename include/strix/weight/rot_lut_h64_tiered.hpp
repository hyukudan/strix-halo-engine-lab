#pragma once

// CPU experiment rot-lut-h64-tiered-v1. One contiguous matrix, row-major H64 groups.
// Each block of g <= 40 groups (only last may be short) stores:
//   4 B shared RMS (IEEE binary32 LE), ceil(g/2) B tier indices (low nibble first),
//   g * 20 B pair codes (32 five-bit codes per group, LSB first, rot-lut275 order).
// Tier 0 is zero, 1..15 multiply RMS by 2^((tier-8)/4). No group crosses a row.
// Optional trailing plane per 200 groups: 16 records of LE16 local weight index
// and LE16 truncated BF16 additive error in original basis (0.04 bpw). Short
// tails keep ceil(weights/800) records. Whole matrix slot zero-padded to 128 B.
// Shape and residual mode come from the caller. No runtime binding.
#include "strix/core/rot_lut275.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::weight::rot_lut::h64 {
namespace lut = strix::core::rot_lut275;
using Byte = std::uint8_t;
using Group = std::array<float, 64>;
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);

struct Layout {
    std::size_t weights, base, residual, bytes;
    constexpr double bpw() const { return 8.0 * static_cast<double>(bytes) / static_cast<double>(weights); }
};

constexpr Layout layout(std::size_t rows, std::size_t columns, bool extra = false) {
    if (!rows || !columns || columns % 64 || rows > SIZE_MAX / columns)
        throw std::invalid_argument("invalid H64 shape");
    const auto n = rows * columns;
    const auto g = n / 64;
    const auto base = 20 * g + (g + 1) / 2 + 4 * ((g + 39) / 40);
    const auto residual = extra ? 4 * (1 + (n - 1) / 800) : 0;
    return {n, base, residual, (base + residual + 127) / 128 * 128};
}

namespace detail {
inline void check(bool valid) {
    if (!valid) throw std::invalid_argument("invalid H64 image or weight");
}
inline float scale(float rms, unsigned tier) {
    return tier ? rms * std::exp2((static_cast<float>(tier) - 8.F) * .25F) : 0.F;
}
inline double fit(const Group& x, float s, std::array<Byte, 20>& codes) {
    codes.fill(0);
    double error = 0;
    for (unsigned p = 0; p < 32; ++p) {
        const unsigned i = 8 * (p / 4) + p % 4;
        double best = std::numeric_limits<double>::infinity();
        unsigned code = 0;
        for (unsigned c = 0; c < 32; ++c) {
            const double a = x[i] - double(s) * lut::kUnit * lut::level_x(c);
            const double b = x[i + 4] - double(s) * lut::kUnit * lut::level_y(c);
            const double e = a * a + b * b;
            if (e < best) {
                best = e;
                code = c;
            }
        }
        error += best;
        for (unsigned k = 0; k < 5; ++k) {
            const unsigned bit = 5 * p + k;
            codes[bit / 8] |= static_cast<Byte>(((code >> k) & 1U) << (bit % 8));
        }
    }
    return error;
}

inline std::vector<float> unpack(const Layout& l, std::span<const Byte> data) {
    check(data.size() == l.bytes);
    for (auto b : data.subspan(l.base + l.residual)) check(!b);
    std::vector<float> out(l.weights);
    std::size_t pos = 0;
    for (std::size_t start = 0; start < l.weights;) {
        const auto count = std::min<std::size_t>(40, (l.weights - start) / 64);
        std::uint32_t bits = 0;
        for (unsigned j = 0; j < 4; ++j) bits |= std::uint32_t(data[pos++]) << (8 * j);
        const float rms = std::bit_cast<float>(bits);
        check(std::isfinite(rms) && !std::signbit(rms));
        const auto tags = data.subspan(pos, (count + 1) / 2);
        pos += tags.size();
        if (count % 2) check(tags.back() < 16);
        for (std::size_t g = 0; g < count; ++g) {
            const unsigned tier = (tags[g / 2] >> (4 * (g % 2))) & 15U;
            check(!tier || rms > 0);
            const float s = scale(rms, tier) * lut::kUnit;
            Group x{};
            for (unsigned p = 0; p < 32; ++p) {
                unsigned c = 0;
                for (unsigned k = 0; k < 5; ++k) {
                    const unsigned bit = 5 * p + k;
                    c |= ((data[pos + bit / 8] >> (bit % 8)) & 1U) << k;
                }
                check(tier || !c);
                const unsigned i = 8 * (p / 4) + p % 4;
                x[i] = s * static_cast<float>(lut::level_x(c));
                x[i + 4] = s * static_cast<float>(lut::level_y(c));
            }
            pos += 20;
            lut::inverse(x);
            for (float v : x) {
                check(std::isfinite(v));
                out[start++] = v;
            }
        }
    }
    check(pos == l.base);
    for (std::size_t start = 0; l.residual && start < l.weights;) {
        const auto n = std::min<std::size_t>(12800, l.weights - start);
        std::size_t next = 0;
        for (std::size_t j = 0; j < n; j += 800) {
            const std::size_t i = data[pos] + 256U * data[pos + 1];
            check(i >= next && i < n);
            next = i + 1;
            const auto bits = (std::uint32_t(data[pos + 2]) << 16) | (std::uint32_t(data[pos + 3]) << 24);
            out[start + i] += std::bit_cast<float>(bits);
            check(std::isfinite(out[start + i]));
            pos += 4;
        }
        start += n;
    }
    return out;
}
} // namespace detail

inline std::vector<float> decode(std::span<const Byte> data, std::size_t rows, std::size_t columns,
                                 bool extra = false) {
    return detail::unpack(layout(rows, columns, extra), data);
}

inline std::vector<Byte> encode(std::span<const float> input, std::size_t rows, std::size_t columns,
                                bool extra = false, bool adaptive = true) {
    const auto l = layout(rows, columns, extra);
    detail::check(input.size() == l.weights);
    std::vector<Byte> data(l.bytes);
    std::size_t pos = 0;
    for (std::size_t start = 0; start < input.size();) {
        const auto count = std::min<std::size_t>(40, (input.size() - start) / 64);
        double energy = 0;
        for (float v : input.subspan(start, count * 64)) {
            detail::check(std::isfinite(v) && std::abs(v) <= std::numeric_limits<float>::max() / 1024);
            energy += double(v) * v;
        }
        const float rms = static_cast<float>(std::sqrt(energy / static_cast<double>(count * 64)));
        for (unsigned j = 0; j < 4; ++j)
            data[pos++] = static_cast<Byte>(std::bit_cast<std::uint32_t>(rms) >> (8 * j));
        const auto tags = pos;
        pos += (count + 1) / 2;
        for (std::size_t g = 0; g < count; ++g) {
            Group x{};
            std::copy_n(input.data() + start, 64, x.data());
            start += 64;
            lut::rotate(x);
            double best = std::numeric_limits<double>::infinity();
            unsigned tier = 0;
            for (unsigned t = 0; t < 16; ++t) {
                if (t && (!rms || (!adaptive && t != 8))) continue;
                std::array<Byte, 20> codes{};
                const double e = detail::fit(x, detail::scale(rms, t), codes);
                if (e < best) {
                    best = e;
                    tier = t;
                    std::copy(codes.begin(), codes.end(), data.data() + pos);
                }
            }
            data[tags + g / 2] |= static_cast<Byte>(tier << (4 * (g % 2)));
            pos += 20;
        }
    }
    detail::check(pos == l.base);
    if (!extra) return data;
    const auto plain = layout(rows, columns);
    const auto y = detail::unpack(plain, std::span<const Byte>(data).first(plain.bytes));
    for (std::size_t start = 0; start < input.size();) {
        const auto n = std::min<std::size_t>(12800, input.size() - start);
        std::vector<unsigned> idx(n);
        std::iota(idx.begin(), idx.end(), 0U);
        const auto delta = [&](unsigned i) { return input[start + i] - y[start + i]; };
        const auto end = idx.begin() + static_cast<std::ptrdiff_t>((n + 799) / 800);
        std::partial_sort(idx.begin(), end, idx.end(), [&](unsigned a, unsigned b) {
            const float u = std::abs(delta(a)), v = std::abs(delta(b));
            return u == v ? a < b : u > v;
        });
        std::sort(idx.begin(), end);
        for (auto it = idx.begin(); it != end; ++it) {
            const auto bits = std::bit_cast<std::uint32_t>(delta(*it));
            data[pos++] = static_cast<Byte>(*it);
            data[pos++] = static_cast<Byte>(*it >> 8);
            data[pos++] = static_cast<Byte>(bits >> 16);
            data[pos++] = static_cast<Byte>(bits >> 24);
        }
        start += n;
    }
    detail::check(pos == l.base + l.residual);
    return data;
}
} // namespace strix::weight::rot_lut::h64
