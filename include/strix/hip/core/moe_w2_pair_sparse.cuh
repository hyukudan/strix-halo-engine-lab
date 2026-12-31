#pragma once

#include <strix/hip/core/moe_w2_pair_packed.cuh>
#include <strix/core/moe_wave32_gemv.cuh>

namespace strix::moe {
#if defined(__HIPCC__)
// Non-routed case. One expert per launch, 1D grid. Supply mid/32 unsigned masks in dynamic LDS.
// Each output tile builds its own union once, shared by all output lanes.
template<unsigned M, bool Routed = false, class... Route>
__global__ void w2_pair_sparse_kernel(const std::uint8_t* codes, const std::uint8_t* exps,
                                     const float* x, float* y, std::size_t mid,
                                     std::size_t width, unsigned cutoff = 12,
                                     const unsigned* ids = nullptr, Route... route) {
    if constexpr (Routed) {
        packed_down(codes, exps, x, y, unsigned(mid), unsigned(width), ids, route...);
        return;
    }
    extern __shared__ unsigned masks[];
    for (std::size_t b = threadIdx.x; b < mid/32; b += blockDim.x)
        masks[b] = w2_pair_mask<M>(x + b*32, mid, cutoff);
    __syncthreads();
    const auto r = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (r >= width) return;
    float sum[M] = {};
    for (std::size_t b = 0; b < mid/32; ++b) {
        const unsigned mask = masks[b];
        if (!mask) continue;
        const auto* p = codes + b*16*width + r;
        const auto e = exps[b*width+r];
        if (mask == 0xffffU)
            w2_pair_detail::block<M,true>(p,width,e,x+b*32,mid,mask,sum);
        else
            w2_pair_detail::block<M,false>(p,width,e,x+b*32,mid,mask,sum);
    }
    for (unsigned m = 0; m < M; ++m) y[m*width+r] = sum[m];
}

// Compact ranks vary by producer. Expand once per launch, independent of rank order.
static __global__ void w2_pair_mates_kernel(W2PairMasks route, unsigned slots) {
    const unsigned u = threadIdx.x;
    if (u < *route.count)
        w2_pair_detail::emit_pair_mates(route.masks + u * route.words, route.words, slots, route.mates);
}

// Keep the capture-stable slot grid. Only leaders perform weight reads,
// with no host count download, extra allocation or cross-CTA communication.
static __global__ void w2_pair_grouped_kernel(const std::uint8_t* codes, const std::uint8_t* exps,
                                              const float* x, float* y, unsigned mid, unsigned width,
                                              const unsigned* ids, unsigned slots, unsigned experts,
                                              const unsigned* mates) {
    const unsigned slot = blockIdx.y;
    if (ids[slot] >= experts) {
        if (threadIdx.x < w2_pair_detail::tile_rows)
            y[std::size_t(slot)*width + blockIdx.x*w2_pair_detail::tile_rows + threadIdx.x] = 0.f;
        return;
    }
    const unsigned mate = mates ? mates[slot] : w2_pair_detail::pair_mate(ids, slots, slot);
    if (mate == slot) return;
    if (mate == slots)
        packed_down(codes, exps, x, y, mid, width, ids);
    else
        w2_pair_detail::routed_four_impl<PairDot32, 2, true>(codes, exps, x, y, mid, width, ids, mate);
}

// Local IDs and unweighted outputs only. Sharded projections retain their launch.
inline bool try_launch_w2_pair_grouped(W2PairPolicy policy, const std::uint8_t* codes,
                                       const std::uint8_t* exps, const float* x, float* y,
                                       unsigned mid, unsigned width, const unsigned* ids,
                                       unsigned slots, unsigned experts, hipStream_t stream,
                                       hipError_t& status, W2PairMasks route = {}) {
    if (!policy.enabled || !experts || !x || !y || !w2_pair_detail::admits_pairs(slots) ||
        !w2_pair_detail::admit_routed(codes, exps, mid, width, ids, slots)) return false;
    const bool masked = route.masks && route.count && route.mates && route.words * 64U >= slots;
    if (masked) {
        w2_pair_mates_kernel<<<1, 160, 0, stream>>>(route, slots);
        status = hipGetLastError();
        if (status != hipSuccess) return true;
    }
    const dim3 grid(width / w2_pair_detail::tile_rows, slots);
    w2_pair_grouped_kernel<<<grid, 32 * w2_pair_detail::waves, 0, stream>>>(
        codes, exps, x, y, mid, width, ids, slots, experts, masked ? route.mates : nullptr);
    status = hipGetLastError();
    return true;
}

// False means the caller should retain the incumbent route. A submitted
// launch reports its HIP status separately and must never be replayed on error.
template<unsigned M, bool Routed = false, class... Route>
inline bool try_launch_w2_pair_sparse(W2PairPolicy policy, const std::uint8_t* codes, const std::uint8_t* exps,
                                      const float* x, float* y, unsigned mid, unsigned width,
                                      std::size_t available_lds, hipStream_t stream,
                                      hipError_t& status, unsigned cutoff = 12,
                                      const unsigned* ids = nullptr, unsigned slots = 1,
                                      Route... route) {
    if (!policy.enabled) return false;
    if constexpr (sizeof...(Route)) {
        static_assert(Routed && sizeof...(Route) == 1);
        if (!(route.count && ...)) return false;
    }
    constexpr unsigned threads = Routed ? 32 * w2_pair_detail::waves : 128;
    const auto scratch = Routed ? 0U : (mid / 32U) * sizeof(unsigned);
    if (!codes || !exps || !x || !y || !mid || mid % 32U ||
        !width || cutoff > 16 || scratch > available_lds)
        return false;
    if constexpr (Routed) {
        slots = w2_pair_slots(M, slots);
        if (!w2_pair_detail::admit_routed(codes, exps, mid, width, ids, slots)) return false;
    }
    constexpr unsigned rows = Routed ? w2_pair_detail::tile_rows : threads;
    const unsigned tiles = 1U + (width - 1U) / rows;
    w2_pair_sparse_kernel<M, Routed><<<dim3(tiles, Routed ? slots : 1), threads, scratch, stream>>>(
        codes, exps, x, y, mid, width, cutoff, ids, route...);
    status = hipGetLastError();
    return true;
}
#endif
} // namespace strix::moe
