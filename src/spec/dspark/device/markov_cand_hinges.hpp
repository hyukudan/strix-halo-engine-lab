#pragma once
// Score epilogue of the DSpark candidate Markov chain (markov_cand_kernels.hpp NoEpilogue trait) for a drafter whose full
// readout is scores = hinges(z + B(W2 . e)): the Markov bias stored BF16-rounded by the shared row sweep
// (core/dense_linear.hpp store_tight_rows_bf16, attn::group_indexer::bf16_round) and the LinearQuadraticHinges
// vocabulary activation applied to the sum (core::row_transforms::LogitHinges, the same functor and the same operation
// order as core::enqueue_logit_hinges). ERNIE 5.5 binds it today; any engine with a hinged head reuses it.
#include "core/row_transforms.hpp"
#include "strix/attn/group_indexer.hpp"
#include "strix/core/logit_epilogue.hpp"

namespace strix::dspark::markov_cand {

struct HingesEpilogue {
    ::strix::core::row_transforms::LogitHinges hinges;  // row unused: score() applies the functor to one register value

    __device__ __forceinline__ float bias(float v) const { return ::strix::attn::group_indexer::bf16_round(v); }
    __device__ __forceinline__ float score(float v) const {
        float x = v;
        ::strix::core::row_transforms::LogitHinges h = hinges;
        h.row = &x;
        h(0U);
        return x;
    }
};

// The epilogue of a LinearQuadraticHinges policy (preserve_mask as the full readout passes it).
inline HingesEpilogue hinges_epilogue(const ::strix::core::LinearQuadraticHinges& p, bool preserve_mask) {
    const auto& t = p.thresholds;
    const auto& g = p.gains;
    return HingesEpilogue{{nullptr, t[0], t[1], t[2], t[3], g[0], g[1], g[2], g[3], preserve_mask}};
}

}  // namespace strix::dspark::markov_cand
