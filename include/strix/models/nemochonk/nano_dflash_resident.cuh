#pragma once

#ifdef __HIPCC__
#include "strix/spec/eagle3_gru_draft_hip.cuh"
#else
#include "strix/spec/eagle3_gru_draft_cuda.cuh"
#endif
#include "strix/models/nemochonk/nano_dflash_runtime.hpp"
#include "strix/models/nemochonk/nano_dflash_gpu.cuh"
#include "strix/spec/draft_project.cuh"

namespace strix::models::nemochonk::nano_dflash {
// The immutable layer offsets drive graph construction. Only device addresses
// enter kernels, including the pending token, taps and four output IDs.
template<template<class> class Buffer>
struct ResidentK4 {
    using Head = spec::eagle3_gru::Workspace;
    DFlashView v;
    std::vector<DFlashLayer> layers;
    Buffer<float> arena, scratch;
    Buffer<Head> head{1};

    explicit ResidentK4(const DFlashRuntime& model)
        : v(model.view()), layers(v.layers, v.layers + v.depth), arena(model.weights()),
          scratch(46 * v.d + std::max(v.taps, v.rank)) {
        if (v.k != 4 || v.taps != spec::eagle3_gru::taps || v.vocab != spec::eagle3_gru::vocab ||
            v.d > UINT32_MAX / 16 || v.rank > 4 * v.d)
            throw std::invalid_argument("Nano device draft requires K4 and rank <= 4 * width");
        v.weights = arena.p;
        v.layers = nullptr;
    }

    void propose(const float* taps, const unsigned* token, unsigned* ids, spec::eagle3_gru::detail::Stream stream) {
        using spec::draft_project;
        const unsigned d = unsigned(v.d), r = v.rank ? unsigned(v.rank) : d;
        const auto* w = v.weights;
        const auto* embedding = w + v.embedding;
        auto* work = scratch.p;
        auto* norm = work + 2*d;
        auto* slots = work + 6*d;
        auto* q = slots + 4*d;
        auto* keys = q + 4*d;
        auto* values = keys + 6*d;
        auto* attn = values + 6*d;
        auto* ff = attn + 4*d;
        auto* tmp = ff + 16*d;
        gpu::normalize_rows<<<1,256,0,stream>>>(taps, w + v.fuse_norm, tmp, v.taps);
        draft_project<><<<d/4,128,0,stream>>>(tmp, w + v.fuse, work, unsigned(v.taps), d);
        gpu::normalize_rows<<<1,256,0,stream>>>(work, w + v.target_norm, work, d);
        gpu::init_slots<<<(4*d+255)/256,256,0,stream>>>(w + v.slots, slots, 4*d, embedding, token, tmp, v.rank);
        if (v.rank) draft_project<><<<d/4,128,0,stream>>>(tmp, w + v.up, work + d, r, d);
        gpu::normalize_rows<<<1,256,0,stream>>>(v.rank ? work + d : embedding, w + v.anchor_norm,
                                               work + d, d, v.rank ? nullptr : token);
        for (const auto& layer : layers) {
            gpu::normalize_rows<<<4,256,0,stream>>>(slots, w + layer.norm, norm, d);
            const auto* proj = w + layer.qkv;
            draft_project<><<<dim3(d/4,4),128,0,stream>>>(norm, proj, q, d, d);
            draft_project<><<<dim3(d/4,6),128,0,stream>>>(work, proj + v.d*d, keys, d, d);
            draft_project<><<<dim3(d/4,6),128,0,stream>>>(work, proj + 2*v.d*d, values, d, d);
            gpu::attend_k4<<<1,32,0,stream>>>(q, keys, values, attn, d);
            draft_project<false,true><<<dim3(d/4,4),128,0,stream>>>(attn, w + layer.out, slots, d, d);
            gpu::normalize_rows<<<4,256,0,stream>>>(slots, w + layer.ff_norm, norm, d);
            draft_project<><<<dim3(d,4),128,0,stream>>>(norm, w + layer.expand, ff, d, 4*d);
            gpu::activate<<<(16*d+255)/256,256,0,stream>>>(ff, 16*d);
            draft_project<false,true><<<dim3(d/4,4),128,0,stream>>>(ff, w + layer.contract, slots, 4*d, d);
        }
        gpu::normalize_rows<<<4,256,0,stream>>>(slots, w + v.final_norm, slots, d);
        if (v.rank) draft_project<true><<<dim3((r+3)/4,4),128,0,stream>>>(slots, w + v.up, ff, d, r);
        constexpr unsigned vocab = spec::eagle3_gru::vocab;
        for (unsigned i = 0; i < 4; ++i) {
            const auto* row = (v.rank ? ff : slots) + i*r;
            draft_project<><<<vocab/4,128,0,stream>>>(row, embedding, head.p->logits, r, vocab);
            auto* id = reinterpret_cast<int*>(ids + i);
            spec::eagle3_gru::detail::argmax<false><<<vocab/256,256,0,stream>>>(head.p, id);
            spec::eagle3_gru::detail::argmax<true><<<1,256,0,stream>>>(head.p, id);
        }
    }
};
} // namespace strix::models::nemochonk::nano_dflash
