#pragma once
#include "strix/weight/formats/microscaled.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>
namespace strix::moe::latent {
using Row = std::span<const float>;
using Bytes = std::span<const std::uint8_t>;
using Vector = std::vector<float>;
struct Contract {
    unsigned dim, latent, hidden, experts, top_k;
    float scale, eps, clamp;
};
struct Matrix {
    Bytes packed, scales;
    // Planar block-32, consecutive low/high nibbles.
    Vector apply(Row x, std::size_t rows) const {
        if (x.empty() || x.size() % 32 || rows > SIZE_MAX / x.size() ||
            packed.size() != rows * x.size() / 2 || scales.size() != packed.size() / 16)
            throw std::invalid_argument("MXFP4 shape");
        Vector y(rows), decoded(x.size());
        for (std::size_t r = 0; r < rows; ++r) {
            weight::microscaled::decode_mxfp4_row(packed.subspan(r * x.size() / 2, x.size() / 2),
                                                  scales.subspan(r * x.size() / 32, x.size() / 32), decoded);
            y[r] = std::inner_product(x.begin(), x.end(), decoded.begin(), 0.f);
        }
        return y;
    }
};
struct Expert {
    Matrix w1, w2;
};
struct Weights {
    Row gate, bias, up, norm, down, shared1, shared2;
    std::span<const Expert> experts;
};
inline Vector project(Row matrix, Row x, std::size_t rows) {
    if (x.empty() || rows > SIZE_MAX / x.size() || matrix.size() != rows * x.size())
        throw std::invalid_argument("projection shape");
    Vector y(rows);
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t j = 0; j < x.size(); ++j)
            y[r] += matrix[r * x.size() + j] * x[j];
    return y;
}
// Shortcut is the already normalized pos1 reader output. Empty disables it for draft heads.
inline Vector forward(Contract c, const Weights &w, Row x, Row shortcut = {}) {
    if (!c.dim || !c.latent || !c.hidden || !c.top_k || c.top_k > c.experts || !(c.eps > 0) ||
        !(c.scale > 0) || c.clamp < 0 || x.size() != c.dim || w.bias.size() != c.experts ||
        w.experts.size() != c.experts || w.norm.size() != c.latent ||
        (!shortcut.empty() && shortcut.size() != x.size()))
        throw std::invalid_argument("latent contract");
    Row routed = shortcut.empty() ? x : shortcut;
    auto logits = project(w.gate, routed, c.experts);
    Vector keys(c.experts);
    std::vector<unsigned> order(c.experts);
    std::iota(order.begin(), order.end(), 0U);
    for (unsigned i : order) {
        keys[i] = logits[i] + w.bias[i];
        if (!std::isfinite(keys[i]))
            throw std::invalid_argument("router logit");
    }
    std::partial_sort(order.begin(), order.begin() + c.top_k, order.end(), [&](unsigned a, unsigned b) {
        return keys[a] == keys[b] ? a < b : keys[a] > keys[b];
    });
    order.resize(c.top_k);
    // Log-sigmoid avoids losing all mass for large negative logits.
    for (auto i : order)
        logits[i] = std::min(logits[i], 0.f) - std::log1p(std::exp(-std::abs(logits[i])));
    float sum = 0, peak = logits[order.front()];
    for (auto i : order)
        peak = std::max(peak, logits[i]);
    for (auto i : order) {
        logits[i] = std::exp(logits[i] - peak);
        sum += logits[i];
    }
    auto z = project(w.up, routed, c.latent);
    auto activate = [&](Vector &y) {
        for (float &a : y) {
            a = std::max(0.f, a);
            if (c.clamp > 0)
                a = c.clamp * std::tanh(a / c.clamp);
            a *= a;
        }
    };
    Vector mixed(c.latent);
    for (auto i : order) {
        auto h = w.experts[i].w1.apply(z, c.hidden);
        activate(h);
        auto y = w.experts[i].w2.apply(h, c.latent);
        for (unsigned j = 0; j < c.latent; ++j)
            mixed[j] += c.scale * (logits[i] / sum) * y[j];
    }
    float rms = std::sqrt(
        std::inner_product(mixed.begin(), mixed.end(), mixed.begin(), 0.f) / static_cast<float>(c.latent) + c.eps);
    for (unsigned j = 0; j < c.latent; ++j)
        mixed[j] *= w.norm[j] / rms;
    auto out = project(w.down, mixed, c.dim);
    auto shared = project(w.shared1, x, c.hidden);
    activate(shared);
    auto add = project(w.shared2, shared, c.dim);
    for (unsigned j = 0; j < c.dim; ++j)
        out[j] += add[j];
    return out;
}
} // namespace strix::moe::latent
