#pragma once
// Tiled two-pass head selection with ordered FP comparisons. The caller owns
// finite checking and binds the result layout (a float value and an unsigned id).
// NaNs are skipped, infinities retain their order, and the lower id wins a tie.
// Include from a HIP translation unit after the runtime declarations.
#include "strix/head_argmax.hpp"
#include "strix/hip/arch.hpp"

namespace strix::argmax::ordered {

template <class Candidate>
__global__ void candidate_kernel(const float* x, unsigned vocabulary, Candidate* candidates) {
    if (threadIdx.x != 0)
        return;
    const auto row = blockIdx.y, begin = blockIdx.x * 256U, end = min(vocabulary, begin + 256U);
    Candidate a{__uint_as_float(0xff800000U), UINT32_MAX};
    for (auto i = begin; i < end; ++i) {
        const float v = x[std::size_t(row) * vocabulary + i];
        if (head_argmax::ordered_better(v, i, a.value, a.id))
            a = {v, i};
    }
    candidates[std::size_t(row) * gridDim.x + blockIdx.x] = a;
}
template <class Candidate>
__global__ void merge_kernel(const Candidate* candidates, unsigned count, Candidate* result) {
    if (threadIdx.x != 0)
        return;
    Candidate a{__uint_as_float(0xff800000U), UINT32_MAX};
    for (unsigned i = 0; i < count; ++i) {
        const auto b = candidates[std::size_t(blockIdx.x) * count + i];
        if (head_argmax::ordered_better(b.value, b.id, a.value, a.id))
            a = b;
    }
    result[blockIdx.x] = a;
}
// (value, id) under ordered_better() is a total order on non-NaN values with distinct
// ids, and NaN never wins, so any reduction tree selects the same candidate as
// the ordered scan.
static __device__ void keep_better(float& value, unsigned& id, float other, unsigned other_id) {
    if (head_argmax::ordered_better(other, other_id, value, id)) {
        value = other;
        id = other_id;
    }
}
template <class Candidate>
__device__ void block_select(float value, unsigned id, Candidate* out) {
    // unmeasured-pending-mi350p: same 256-thread block, four wave winners instead of eight.
#if defined(STRIX_GFX950_WAVE64_ARGMAX) && STRIX_GFX950_WAVE64_ARGMAX
    constexpr bool native = hip::arch::kCompileTarget == hip::arch::Target::Gfx950;
#else
    constexpr bool native = false;
#endif
    constexpr unsigned width = native ? hip::arch::kGfx950.wave_size : 32U;
    constexpr unsigned waves = native ? hip::arch::waves_per_block(hip::arch::Target::Gfx950, 256U) : 8U;
    if constexpr (native) {
        if (blockDim.x != 256U) __builtin_trap();
    }
    __shared__ float values[waves];
    __shared__ unsigned ids[waves];
    for (unsigned d = width / 2U; d; d >>= 1U)
        keep_better(value, id, __shfl_down(value, d, width), unsigned(__shfl_down(int(id), d, width)));
    if (threadIdx.x % width == 0) {
        values[threadIdx.x / width] = value;
        ids[threadIdx.x / width] = id;
    }
    __syncthreads();
    if constexpr (native) {
        static_assert(waves == 4U && waves <= width);
        if (threadIdx.x < waves) {
            value = values[threadIdx.x];
            id = ids[threadIdx.x];
#pragma unroll
            for (unsigned d = waves / 2U; d; d >>= 1U)
                keep_better(value, id, __shfl_down(value, d, waves), unsigned(__shfl_down(int(id), d, waves)));
            if (threadIdx.x == 0)
                *out = {value, id};
        }
    } else {
        if (threadIdx.x == 0) {
            for (unsigned w = 1; w < blockDim.x / width; ++w)
                keep_better(value, id, values[w], ids[w]);
            *out = {value, id};
        }
    }
}
template <class Candidate>
__global__ void block_candidate_kernel(const float* x, unsigned vocabulary, Candidate* candidates) {
    const auto row = blockIdx.y, begin = blockIdx.x * 2048U;
    float value = __uint_as_float(0xff800000U);
    unsigned id = UINT32_MAX;
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        const auto i = begin + threadIdx.x + 256U * j;
        if (i < vocabulary)
            keep_better(value, id, x[std::size_t(row) * vocabulary + i], i);
    }
    block_select(value, id, candidates + std::size_t(row) * gridDim.x + blockIdx.x);
}
template <class Candidate>
__global__ void block_merge_kernel(const Candidate* candidates, unsigned count, Candidate* result) {
    float value = __uint_as_float(0xff800000U);
    unsigned id = UINT32_MAX;
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x) {
        const auto c = candidates[std::size_t(blockIdx.x) * count + i];
        keep_better(value, id, c.value, c.id);
    }
    block_select(value, id, result + blockIdx.x);
}
}  // namespace strix::argmax::ordered
