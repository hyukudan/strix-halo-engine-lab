#pragma once

#include "strix/models/nemochonk/nano_dflash_runtime.hpp"
#include "strix/models/nemochonk/nano_dflash_fast.hpp"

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
template<bool HostTiled>
STRIX_DFLASH_CALL bool run_k4(DFlashView v, const float* taps, std::uint32_t anchor,
                                 float* work, std::size_t capacity, std::uint32_t* ids) {
    if (v.k != 4 || anchor >= v.vocab || !taps || !work || !ids || capacity < k4_workspace(v))
        return false;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    constexpr bool Tiled = false;
#else
    constexpr bool Tiled = HostTiled;
#endif
    const auto linear = [](const float* x, const float* w, float* y, std::size_t rows,
                           std::size_t in, std::size_t out, bool add = false) {
        if constexpr (Tiled) fast::linear(x, w, y, rows, in, out, add);
        else gpu::linear(x, w, y, rows, in, out, add);
    };
    const auto norm = [](const float* x, const float* w, float* y, std::size_t rows, std::size_t width) {
        if constexpr (Tiled) fast::rmsnorm(x, w, y, rows, width);
        else gpu::rmsnorm(x, w, y, rows, width);
    };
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

    norm(taps, w + v.fuse_norm, tmp, 1, v.taps);
    linear(tmp, w + v.fuse, work, 1, v.taps, d);
    norm(work, w + v.target_norm, work, 1, d);
    const auto* token = embedding + anchor * (v.rank ? v.rank : d);
    if (v.rank) {
        linear(token, w + v.up, work + d, 1, v.rank, d);
        token = work + d;
    }
    norm(token, w + v.anchor_norm, work + d, 1, d);
    for (std::size_t i = 0; i < 4*d; ++i) slots[i] = w[v.slots + i];

    for (std::size_t l = 0; l < v.depth; ++l) {
        const auto& layer = v.layers[l];
        auto* normalized = work + 2*d;
        norm(slots, w + layer.norm, normalized, 4, d);
        const auto* proj = w + layer.qkv;
        linear(normalized, proj, q, 4, d, d);
        linear(work, proj + d*d, keys, 6, d, d);
        linear(work, proj + 2*d*d, values, 6, d, d);
        if constexpr (Tiled) {
            if (!fast::attention(q, keys, values, attn, d)) return false;
        } else if (!gpu::attention(q, keys, values, attn, 4, d)) return false;
        linear(attn, w + layer.out, slots, 4, d, d, true);
        norm(slots, w + layer.ff_norm, normalized, 4, d);
        linear(normalized, w + layer.expand, ff, 4, d, 4*d);
        gpu::silu(ff, 16*d);
        linear(ff, w + layer.contract, slots, 4, 4*d, d, true);
    }
    norm(slots, w + v.final_norm, slots, 4, d);
    if constexpr (Tiled) {
        if (v.rank <= 4*d) return fast::head(v, slots, ff, ids);
    }
    std::uint32_t result[4];
    for (std::size_t i = 0; i < 4; ++i)
        if (!gpu::output_head(slots + i*d, w + v.up, embedding, d, v.rank, v.vocab,
                              tmp, result[i])) return false;
    for (std::size_t i = 0; i < 4; ++i) ids[i] = result[i];
    return true;
}

STRIX_DFLASH_CALL bool draft_k4(DFlashView v, const float* taps, std::uint32_t anchor,
                                 float* work, std::size_t capacity, std::uint32_t* ids) {
    return run_k4<false>(v, taps, anchor, work, capacity, ids);
}

inline bool draft_k4_fast(DFlashView v, const float* taps, std::uint32_t anchor,
                          float* work, std::size_t capacity, std::uint32_t* ids) {
    return run_k4<true>(v, taps, anchor, work, capacity, ids);
}

#undef STRIX_DFLASH_CALL
} // namespace strix::models::nemochonk::nano_dflash
