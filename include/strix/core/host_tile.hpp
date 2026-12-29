#pragma once

#include "strix/attn/hybrid_rope.hpp"
#include <array>
#include <limits>

namespace strix::core::host_tile {
using std::size_t;

// Broadcast each weight across independent rows. The reduction order within
// each lane stays left-to-right even when the compiler vectorizes the lanes.
template<size_t Rows>
inline std::array<float, Rows> dots(const float* x, size_t stride, const float* w, size_t n) {
    std::array<float, Rows> sums{};
    for (size_t j = 0; j < n; ++j)
        for (size_t i = 0; i < Rows; ++i)
            sums[i] += x[i*stride+j] * w[j];
    return sums;
}

template<size_t Rows>
inline void linear(const float* x, const float* w, float* y, size_t in, size_t out, bool add) {
    for (size_t j = 0; j < out; ++j) {
        const auto sums = dots<Rows>(x, in, w+j*in, in);
        for (size_t i = 0; i < Rows; ++i) {
            if (add) y[i*out+j] += sums[i];
            else y[i*out+j] = sums[i];
        }
    }
}

// K4 has four queries and six context rows. Single-row input projections
// instead tile across output channels, with a scalar tail.
inline void linear(const float* x, const float* w, float* y, size_t rows,
                   size_t in, size_t out, bool add = false) {
    if (rows == 4) return linear<4>(x, w, y, in, out, add);
    if (rows == 6) return linear<6>(x, w, y, in, out, add);
    for (size_t i = 0; i < rows; ++i) {
        size_t j = 0;
        for (; j+4 <= out; j += 4) {
            const auto sums = dots<4>(w+j*in, in, x+i*in, in);
            for (size_t a = 0; a < 4; ++a) {
                if (add) y[i*out+j+a] += sums[a];
                else y[i*out+j+a] = sums[a];
            }
        }
        linear<1>(x+i*in, w+j*in, y+i*out+j, in, out-j, add);
    }
}

template<size_t Rows>
inline void reverse_projection(const float* x, const float* w, float* y, size_t d, size_t r) {
    std::fill_n(y, Rows*r, 0.f);
    for (size_t a = 0; a < d; ++a)
        for (size_t i = 0; i < Rows; ++i)
            for (size_t b = 0; b < r; ++b)
                y[i*r+b] += x[i*d+a] * w[a*r+b];
}

template<size_t Rows>
inline void rmsnorm(const float* x, const float* weight, float* y, size_t d) {
    std::array<float, Rows> sums{};
    for (size_t j = 0; j < d; ++j)
        for (size_t i = 0; i < Rows; ++i)
            sums[i] += x[i*d+j] * x[i*d+j];
    for (size_t i = 0; i < Rows; ++i) {
        const float inv = 1.f / std::sqrt(sums[i] / static_cast<float>(d)
                                        + std::numeric_limits<float>::epsilon());
        for (size_t j = 0; j < d; ++j) y[i*d+j] = x[i*d+j] * inv * weight[j];
    }
}

// One position, contiguous heads, split-half pairing.
inline bool rope(std::span<float> x, std::span<const float> c, std::span<const float> s) {
    const auto half = c.size();
    if (!half || half != s.size() || x.size() % 2 || (x.size()/2) % half) return false;
    for (size_t h = 0; h < x.size(); h += 2*half)
        for (size_t j = 0; j < half; ++j)
            attn::rope_pair(x[h+j], x[h+half+j], c[j], s[j], false);
    return true;
}

// Full snapshot attention. Tile across queries and stream contiguous V rows.
template<size_t Queries, size_t Context>
inline bool attention(const float* q, const float* k, const float* v, float* y,
                      size_t d, size_t heads) {
    if (!heads || !d || d % heads) return false;
    const auto width = d / heads;
    const float scale = std::sqrt(static_cast<float>(width));
    for (size_t h = 0; h < d; h += width) {
        std::array<std::array<float, Queries>, Context> scores;
        for (size_t j = 0; j < Context; ++j)
            scores[j] = dots<Queries>(q+h, d, k+j*d+h, width);
        for (size_t i = 0; i < Queries; ++i) {
            float peak = std::numeric_limits<float>::lowest();
            for (auto& row : scores) {
                row[i] /= scale;
                peak = std::max(peak, row[i]);
            }
            float sum = 0;
            for (auto& row : scores) {
                row[i] = std::exp(row[i] - peak);
                sum += row[i];
            }
            auto* dst = y+i*d+h;
            std::fill_n(dst, width, 0.f);
            for (size_t j = 0; j < Context; ++j) {
                const float p = scores[j][i] / sum;
                for (size_t a = 0; a < width; ++a) dst[a] += p * v[j*d+h+a];
            }
        }
    }
    return true;
}
} // namespace strix::core::host_tile
