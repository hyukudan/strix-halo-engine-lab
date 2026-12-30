#pragma once
#include <cmath>

namespace strix::moe {

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_ROUTE_INLINE __host__ __device__ __forceinline__
#else
#define STRIX_ROUTE_INLINE inline
#endif

namespace route512 {
// Bias affects selection only. Mixing always uses the original logits.
template<bool ScoreBias>
STRIX_ROUTE_INLINE float ranking_key(float logit, float bias) {
    if constexpr (ScoreBias) return 1.0f / (1.0f + expf(-logit)) + bias;
    else return logit + bias;
}
} // namespace route512

// One lane of a 32-lane striped router. Constant subscripts keep the list
// scalarizable even when the winning expert changes on every round.
struct RouteLane16 {
    struct Head { float score; unsigned id; };
    float scores[16];

    template<unsigned First = 0, unsigned Count = 16>
    STRIX_ROUTE_INLINE Head maximum(unsigned lane, float neg_inf) const {
        if constexpr (Count == 1) {
            // The serial scan ignores NaNs and starts at (-inf, 0).
            const float s = scores[First];
            return s > neg_inf ? Head{s, lane + First * 32U} : Head{neg_inf, 0};
        } else {
            const auto left = maximum<First, Count / 2>(lane, neg_inf);
            const auto right = maximum<First + Count / 2, Count / 2>(lane, neg_inf);
            // All real IDs in the left subtree precede those on the right.
            return right.score > left.score ? right : left;
        }
    }

    STRIX_ROUTE_INLINE void refresh(Head &head, unsigned lane, unsigned winner, float neg_inf) {
        if ((winner & 31U) != lane) return;
#if defined(__CUDACC__) || defined(__HIPCC__)
#pragma unroll
#endif
        for (unsigned t = 0; t < 16; ++t)
            if (lane + t * 32U == winner) scores[t] = neg_inf;
        head = maximum(lane, neg_inf);
    }
};

#undef STRIX_ROUTE_INLINE
} // namespace strix::moe
