#pragma once

#include "strix/models/nemochonk/nano_dflash_runtime.hpp"
#include "strix/models/nemochonk/nano_dflash_gpu.cuh"

namespace strix::models::nemochonk::nano_dflash {

// Scalar bring-up path. One host caller or device thread per independent
// block. Rebind both view pointers before device use. All buffers are disjoint.
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_DFLASH_CALL __host__ __device__ inline
#else
#define STRIX_DFLASH_CALL inline
#endif

STRIX_DFLASH_CALL std::size_t k4_workspace(const DFlashView& v) {
    // Six input rows, slots, Q, K, V, attention, expanded FF and projection temp.
    return 46 * v.d + (v.taps > v.rank ? v.taps : v.rank);
}

// Supply v.taps flattened features in tap order and room for four IDs.
STRIX_DFLASH_CALL bool draft_k4(DFlashView v, const float* taps, std::uint32_t anchor,
                                 float* work, std::size_t capacity, std::uint32_t* ids) {
    if (v.k != 4 || anchor >= v.vocab || !taps || !work || !ids || capacity < k4_workspace(v))
        return false;
    const auto d = v.d;
    const auto* w = v.weights;
    const auto* embedding = w + v.embedding;
    auto* slots = work + 6*d;
    auto* q = slots + 4*d;
    auto* keys = q + 4*d;
    auto* values = keys + 6*d;
    auto* attn = values + 6*d;
    auto* ff = attn + 4*d;
    auto* tmp = ff + 16*d;

    gpu::rmsnorm(taps, w + v.fuse_norm, tmp, 1, v.taps);
    gpu::linear(tmp, w + v.fuse, work, 1, v.taps, d);
    gpu::rmsnorm(work, w + v.target_norm, work, 1, d);
    const auto* token = embedding + anchor * (v.rank ? v.rank : d);
    if (v.rank) {
        gpu::linear(token, w + v.up, work + d, 1, v.rank, d);
        token = work + d;
    }
    gpu::rmsnorm(token, w + v.anchor_norm, work + d, 1, d);
    for (std::size_t i = 0; i < 4*d; ++i) slots[i] = w[v.slots + i];

    for (std::size_t l = 0; l < v.depth; ++l) {
        const auto& layer = v.layers[l];
        auto* normalized = work + 2*d;
        gpu::rmsnorm(slots, w + layer.norm, normalized, 4, d);
        const auto* proj = w + layer.qkv;
        gpu::linear(normalized, proj, q, 4, d, d);
        gpu::linear(work, proj + d*d, keys, 6, d, d);
        gpu::linear(work, proj + 2*d*d, values, 6, d, d);
        if (!gpu::attention(q, keys, values, attn, 4, d)) return false;
        gpu::linear(attn, w + layer.out, slots, 4, d, d, true);
        gpu::rmsnorm(slots, w + layer.ff_norm, normalized, 4, d);
        gpu::linear(normalized, w + layer.expand, ff, 4, d, 4*d);
        gpu::silu(ff, 16*d);
        gpu::linear(ff, w + layer.contract, slots, 4, 4*d, d, true);
    }
    gpu::rmsnorm(slots, w + v.final_norm, slots, 4, d);
    std::uint32_t result[4];
    for (std::size_t i = 0; i < 4; ++i)
        if (!gpu::output_head(slots + i*d, w + v.up, embedding, d, v.rank, v.vocab,
                              tmp, result[i])) return false;
    for (std::size_t i = 0; i < 4; ++i) ids[i] = result[i];
    return true;
}

#undef STRIX_DFLASH_CALL
} // namespace strix::models::nemochonk::nano_dflash
