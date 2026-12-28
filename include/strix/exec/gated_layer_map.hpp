#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace strix::exec {

template <class GatedIndexFn>
std::vector<int> build_gated_to_layer_map(size_t num_layers, GatedIndexFn&& gated_index) {
    std::vector<int> layer_of(num_layers, -1);
    for (size_t layer = 0; layer < num_layers; ++layer) {
        const int index = gated_index(static_cast<unsigned>(layer));
        if (index >= 0 && static_cast<size_t>(index) < num_layers)
            layer_of[static_cast<size_t>(index)] = static_cast<int>(layer);
    }
    return layer_of;
}

template <class OutInt = size_t, class Key>
std::vector<OutInt> map_gated_units_to_layers(std::span<const Key> keys,
                                              std::span<const int> layer_of,
                                              unsigned units) {
    std::vector<OutInt> out;
    out.reserve(keys.size());
    for (const auto& key : keys) {
        if (key.gated >= 0 && static_cast<size_t>(key.gated) < layer_of.size() &&
            layer_of[static_cast<size_t>(key.gated)] >= 0 &&
            static_cast<uint32_t>(key.unit) < units) {
            out.push_back(static_cast<OutInt>(layer_of[static_cast<size_t>(key.gated)]) *
                              static_cast<OutInt>(units) +
                          static_cast<OutInt>(static_cast<uint32_t>(key.unit)));
        }
    }
    return out;
}

}  // namespace strix::exec
