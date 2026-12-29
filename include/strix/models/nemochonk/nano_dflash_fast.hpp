#pragma once

#include "strix/core/host_tile.hpp"
#include "strix/models/nemochonk/nano_dflash_gpu.cuh"
#include "strix/models/nemochonk/nano_dflash_runtime.hpp"

namespace strix::models::nemochonk::nano_dflash::fast {
namespace tile = ::strix::core::host_tile;
using tile::rope; // Optional primitive only. K4 exports have no rotary stage.

using tile::linear;

inline void rmsnorm(const float* x, const float* w, float* y, std::size_t rows, std::size_t d) {
    if (rows == 4) return tile::rmsnorm<4>(x, w, y, d);
    gpu::rmsnorm(x, w, y, rows, d);
}

inline bool attention(const float* q, const float* k, const float* v, float* y, std::size_t d) {
    return tile::attention<4, 6>(q, k, v, y, d, Header::heads);
}

// Reuse the dead FF buffer for all four reverse projections. Stream each
// vocabulary row once, retaining first-index ties and atomic ID publication.
inline bool head(DFlashView v, const float* slots, float* ff, std::uint32_t* ids) {
    const auto r = v.rank ? v.rank : v.d;
    if (!v.vocab || (v.rank && r > 4*v.d)) return false;
    if (v.rank) {
        tile::reverse_projection<4>(slots, v.weights+v.up, ff, v.d, r);
        slots = ff;
    }
    gpu::Greedy best[4]{};
    for (std::size_t j = 0; j < v.vocab; ++j) {
        const auto scores = tile::dots<4>(slots, r, v.weights+v.embedding+j*r, r);
        for (std::size_t i = 0; i < 4; ++i)
            if (!best[i].consider(scores[i], j)) return false;
    }
    for (std::size_t i = 0; i < 4; ++i) ids[i] = best[i].winner;
    return true;
}
} // namespace strix::models::nemochonk::nano_dflash::fast
