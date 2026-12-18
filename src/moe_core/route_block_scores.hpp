#pragma once

#include "route.hpp"
#include <type_traits>
#include "strix/moe/router_logit_projection.hpp"

namespace strix::moe_core {
namespace detail {

template <class View>
struct BlockRoutePolicy {
    static constexpr unsigned threads = 256, max_top_k = 16;
    const View& view;
    const float* scores;
    const float* biased;
    std::uint32_t* ids;
    float* weights;
    __device__ unsigned get_experts() const { return view.experts; }
    __device__ unsigned get_top_k() const { return view.top_k; }
    __device__ float score(unsigned e) const { return scores[e]; }
    __device__ void seed(unsigned t, unsigned k, const unsigned* chosen, float& value, unsigned& out_index) const {
        float v = 0.0F;
        unsigned index = view.experts;
        for (unsigned e = t; e < view.experts; e += threads) {
            bool taken = false;
            for (unsigned j = 0; j < k; ++j) taken = taken || chosen[j] == e;
            if (taken) continue;
            if (index == view.experts || biased[e] > v) { v = biased[e]; index = e; }
        }
        value = v;
        out_index = index;
    }
    __device__ void write(unsigned r, unsigned k, unsigned id, float denominator) const {
        const float s = scores[id];
        ids[r * view.top_k + k] = id;
        weights[r * view.top_k + k] = (view.top_k > 1U ? s / denominator : s) * view.route_scale;
    }
};

}  // namespace detail

// One block per row. The bias affects selection, and weights use the
// unbiased scores in selection order.
template <class View, class Score = void>
static __global__ __launch_bounds__(256) void route_block_scores_kernel(View view) {
    using Policy = detail::BlockRoutePolicy<View>;
    __shared__ float biased[1024];
    const unsigned r = blockIdx.x, t = threadIdx.x;
    auto* scores = view.scores + static_cast<unsigned long long>(r) * view.experts;
    const float* bias = moe::route_row_bias(view.image_rows, r, view.bias_image, view.bias);
    for (unsigned e = t; e < view.experts; e += Policy::threads) {
        if constexpr (!std::is_void_v<Score>) scores[e] = Score{}(scores[e]);
        biased[e] = scores[e] + bias[e];
    }
    __syncthreads();
    route_block_topk(Policy{view, scores, biased, view.ids, view.weights}, r, t);
}

}  // namespace strix::moe_core
