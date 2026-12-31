#pragma once
#include "strix/moe/route_lane.hpp"

namespace strix::moe::route512 {

// One 32-lane group per row, n <= 512. Stage only the winning ids.
// Keep the serial log-sigmoid normalization in selection order.
template<bool ScoreBias, bool Stage = false>
__device__ __forceinline__ void cached_row(const float *logits, const float *bias, unsigned n, unsigned k,
                                          unsigned *ids, float *weights, unsigned lane, float neg_inf,
                                          unsigned *staged = nullptr) {
    float lv[16];
    strix::moe::RouteLane16 list;
    float peak = neg_inf;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        const unsigned i = lane + unsigned(t) * 32U;
        if (i < n) {
            lv[t] = logits[i];
            list.scores[t] = strix::moe::route512::ranking_key<ScoreBias>(lv[t], bias[i]);
        } else {
            lv[t] = neg_inf;
            list.scores[t] = neg_inf;
        }
    }
    auto head = list.maximum(lane, neg_inf);
    for (unsigned j = 0; j < k; ++j) {
        // Shuffle copies only. Other lanes retain their local maxima.
        float best_val = head.score;
        unsigned best_idx = head.id;
#ifdef __HIPCC__
        for (int d = 16; d > 0; d >>= 1) {
            const float ov = __shfl_down(best_val, d, 32);
            const unsigned oi = __shfl_down(best_idx, d, 32);
            if (ov > best_val || (ov == best_val && oi < best_idx)) { best_val = ov; best_idx = oi; }
        }
        best_idx = __shfl(best_idx, 0, 32);
#else
        for (int d = 16; d > 0; d >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffU, best_val, d);
            const unsigned oi = __shfl_down_sync(0xffffffffU, best_idx, d);
            if (ov > best_val || (ov == best_val && oi < best_idx)) { best_val = ov; best_idx = oi; }
        }
        best_idx = __shfl_sync(0xffffffffU, best_idx, 0);
#endif
        float a_lane = 0.f;
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            if (lane + unsigned(t) * 32U == best_idx) {
                a_lane = lv[t];
            }
        }
#ifdef __HIPCC__
        float a = __shfl(a_lane, int(best_idx & 31U), 32);
#else
        float a = __shfl_sync(0xffffffffU, a_lane, int(best_idx & 31U));
#endif
        if (lane == 0) {
            ids[j] = best_idx;
            if constexpr (Stage) staged[j] = best_idx;
            a = fminf(a, 0.f) - log1pf(expf(-fabsf(a)));
            weights[j] = a;
            peak = fmaxf(peak, a);
        }
        if (j + 1U < k) list.refresh(head, lane, best_idx, neg_inf);
    }
    if (lane == 0) {
        float sum = 0.f;
        for (unsigned j = 0; j < k; ++j) { const float e = expf(weights[j] - peak); weights[j] = e; sum += e; }
        for (unsigned j = 0; j < k; ++j) weights[j] /= sum;
    }
}

} // namespace strix::moe::route512
