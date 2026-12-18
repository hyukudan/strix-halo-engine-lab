#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::ds41 {

// The full and rank-sliced native layouts have the same layer costs. Apportion
// each admitted tier separately, retaining the seed's order within each layer.
inline std::vector<std::uint32_t> native_tier_order(std::span<const std::uint32_t> seed,
                                                  unsigned width, unsigned resident, unsigned pinned) {
    constexpr unsigned layers = 40;
    const auto weight = [](unsigned l) { return l < 2 ? 165U : l < 15 ? 130U : l < 38 ? 100U : 115U; };
    const unsigned keys = layers * width;
    if ((width != 384 && width != 192) || resident > keys || pinned > keys - resident)
        throw std::invalid_argument("invalid native expert tier sizes");
    std::array<std::vector<unsigned>, layers> ranked;
    std::vector<bool> seen(keys);
    const auto add = [&](unsigned key) {
        if (key < keys && !seen[key]) {
            ranked[key / width].push_back(key);
            seen[key] = true;
        }
    };
    for (auto key : seed) add(key);
    for (unsigned key = 0; key < keys; ++key) add(key);
    std::vector<std::uint32_t> order;
    order.reserve(keys);
    std::array<unsigned, layers> used{};
    for (unsigned count : {resident, pinned, keys - resident - pinned}) {
        std::array<unsigned, layers> allocated{};
        for (unsigned i = 0; i < count; ++i) {
            unsigned best = layers;
            for (unsigned l = 0; l < layers; ++l) {
                if (used[l] == width) continue;
                if (best == layers || weight(l) * (1 + allocated[best]) > weight(best) * (1 + allocated[l]))
                    best = l;
            }
            order.push_back(ranked[best][used[best]++]);
            ++allocated[best];
        }
    }
    return order;
}

}  // namespace strix::ds41
