#pragma once

#include "cpu/core/backend.hpp"

#include <cmath>

namespace strix::cpu::detail {

// Vector lanes correspond to adjacent virtual lanes, never successive elements of one
// chain. Each chain is ascending, with exactly one FMA per input. The tree is unchanged.
template<class Ops>
void rmsnorm(const float* x, const float* w, unsigned n, float eps, float* y, unsigned rows) {
    constexpr auto width = Ops::width;
    const auto lanes = NormTraits::lanes(n);
    const auto mask = lanes - 1U;  // 128 or 256 lanes, both multiples of the vector width
    for (unsigned row = 0; row < rows; ++row) {
        const auto* xr = x + static_cast<std::size_t>(row) * n;
        auto* yr = y + static_cast<std::size_t>(row) * n;
        alignas(64) float partial[256]{};
        std::size_t i = 0;
        for (; i + width <= n; i += width) {
            auto* p = partial + (i & mask);
            const auto v = Ops::load(xr + i);
            Ops::store(p, Ops::fma(v, v, Ops::load(p)));
        }
        for (; i < n; ++i) partial[i & mask] = std::fma(xr[i], xr[i], partial[i & mask]);
        for (unsigned h = lanes / 2; h; h /= 2)
            for (unsigned lane = 0; lane < h; ++lane) partial[lane] += partial[lane + h];
        const float r = 1.0F / std::sqrt(partial[0] / static_cast<float>(n) + eps);
        const auto inverse = Ops::broadcast(r);
        i = 0;
        for (; i + width <= n; i += width) {
            const auto scaled = Ops::mul(Ops::load(xr + i), inverse);
            Ops::store(yr + i, w ? Ops::mul(scaled, Ops::load(w + i)) : scaled);
        }
        for (; i < n; ++i) yr[i] = w ? (xr[i] * r) * w[i] : xr[i] * r;
    }
}

}  // namespace strix::cpu::detail
