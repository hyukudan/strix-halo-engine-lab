#pragma once

#include "strix/hip_argmax_core.hpp"

namespace strix::argmax {

// Head pick on the shared first-max core (include/strix/hip_argmax_core.hpp): integer key = the CPU finite comparison,
// lowest index on ties, fixed tree. A non-finite logit never wins; a row that saw one (or has no finite value) writes id 0
// (a valid id: a feed slot may embed it) and stores its status in *status (host-mapped, written by failing rows only), which
// the consumer reports as an error. Finite rows use the same IDs as float first-max.
static __device__ __forceinline__ void pick_store(const argmax::Partial& best, int id, int* out, unsigned* status) {
    const unsigned st = argmax::status(best);
    out[blockIdx.x] = st ? 0 : id;
    if (st) {
        *status = st;
        __threadfence_system();
    }
}
static __device__ __forceinline__ argmax::Partial pick_row(const float* row, unsigned count) {
    __shared__ argmax::Partial lanes[1024];
    auto best = argmax::empty();
    for (unsigned i = threadIdx.x; i < count; i += 1024U) best = argmax::choose(best, argmax::load(row[i], i));
    return argmax::block_argmax<1024>(lanes, threadIdx.x, best);
}
[[maybe_unused]] static __global__ void mapped_status_kernel(const float* logits, unsigned vocab, int* out, unsigned* status) {
    const auto best = pick_row(logits + std::size_t(blockIdx.x) * vocab, vocab);
    if (threadIdx.x == 0) pick_store(best, int(best.token), out, status);
}
// Draft-only subset head: the same pick over the first `count` compact rows (row stride `stride`), then compact row -> token
// id through the slot table (slot -> source group of `group` ids).
[[maybe_unused]] static __global__ void subset_mapped_status_kernel(const float* logits, unsigned count, unsigned stride, const std::uint32_t* map,
                                        unsigned group, int* out, unsigned* status) {
    const auto best = pick_row(logits + std::size_t(blockIdx.x) * stride, count);
    if (threadIdx.x == 0) {
        const unsigned r = best.token;
        pick_store(best, best.valid ? int(map[r / group] * group + r % group) : 0, out, status);
    }
}

}  // namespace strix::argmax
