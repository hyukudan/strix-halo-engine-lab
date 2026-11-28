#include "route_select_ordered.cuh"
#include "reduce.cuh"

namespace strix::cuda::core {
namespace {

constexpr unsigned full_mask = 0xffffffffU;
constexpr std::uint32_t kMaxExpertsPerLane = ordered_route_experts_per_lane;

// One warp per row. Expert e = lane + 32 t. Step k: f = first untaken expert; if its key is NaN it is taken (nothing
// compares greater), else the largest non-NaN untaken key, lowest id on ties: the sequential reference's choice.
__global__ void router_select_kernel(const float* __restrict__ scores, std::uint32_t experts, const float* __restrict__ bias,
                                     const float* __restrict__ bias_image, const std::uint8_t* __restrict__ image_rows,
                                     std::uint32_t top_k, float route_scale, std::uint32_t* __restrict__ ids,
                                     float* __restrict__ weights) {
    const std::uint32_t r = blockIdx.x, lane = threadIdx.x;
    const float* s = scores + std::size_t{r} * experts;
    const float* b = image_rows && image_rows[r] ? bias_image : bias;
    float key[kMaxExpertsPerLane];
    std::uint32_t taken = 0;
#pragma unroll
    for (std::uint32_t t = 0; t < kMaxExpertsPerLane; ++t) {
        const std::uint32_t e = lane + 32U * t;
        key[t] = e < experts ? s[e] + b[e] : 0.0F;
    }
    std::uint32_t chosen[32];
    for (std::uint32_t k = 0; k < top_k; ++k) {
        std::uint32_t first = 0xffffffffU, best_i = 0xffffffffU;
        float first_v = 0.0F, best_v = -INFINITY;
        bool have = false;
#pragma unroll
        for (std::uint32_t t = 0; t < kMaxExpertsPerLane; ++t) {
            const std::uint32_t e = lane + 32U * t;
            if (e >= experts || (taken >> t) & 1U) continue;
            if (first == 0xffffffffU) { first = e; first_v = key[t]; }
            if (key[t] != key[t]) continue;
            if (!have || better(key[t], e, best_v, best_i)) { best_v = key[t]; best_i = e; have = true; }
        }
        // warp: the lowest first index (with its key), and the best non-NaN candidate
        for (unsigned d = 16U; d; d >>= 1U) {
            const std::uint32_t of = __shfl_xor_sync(full_mask, first, d);
            const float ofv = __shfl_xor_sync(full_mask, first_v, d);
            if (of < first) { first = of; first_v = ofv; }
            const std::uint32_t oi = __shfl_xor_sync(full_mask, best_i, d);
            const float ov = __shfl_xor_sync(full_mask, best_v, d);
            const bool oh = __shfl_xor_sync(full_mask, have ? 1 : 0, d) != 0;
            if (oh && (!have || better(ov, oi, best_v, best_i))) { best_v = ov; best_i = oi; have = true; }
        }
        const std::uint32_t pick = first_v != first_v || !have ? first : best_i;
        chosen[k] = pick;
        if (pick % 32U == lane) taken |= 1U << (pick / 32U);
    }
    if (lane == 0) {
        float sum = 0.0F;
        for (std::uint32_t k = 0; k < top_k; ++k) sum = sum + s[chosen[k]];
        const float denominator = sum + 1e-20F;
        for (std::uint32_t k = 0; k < top_k; ++k) {
            const float sc = s[chosen[k]];
            ids[std::size_t{r} * top_k + k] = chosen[k];
            weights[std::size_t{r} * top_k + k] = (top_k > 1U ? sc / denominator : sc) * route_scale;
        }
    }
}

}  // namespace

cudaError_t launch_ordered_route_select(std::uint32_t rows, const float* scores, std::uint32_t experts,
                                       const float* bias, const float* bias_image, const std::uint8_t* image_rows,
                                       std::uint32_t top_k, float route_scale, std::uint32_t* ids, float* weights,
                                       cudaStream_t stream) {
    router_select_kernel<<<rows, 32, 0, stream>>>(scores, experts, bias, bias_image, image_rows, top_k, route_scale,
                                                   ids, weights);
    return cudaGetLastError();
}

}  // namespace strix::cuda::core
