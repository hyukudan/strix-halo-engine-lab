#pragma once
// F4 form "eager selected softmax": the middle pass of a three-pass (scores, softmax, values) decode over a selected
// key list. One block of Threads lanes per head row of `scores` (blockIdx.x = head); the row holds `count` scores at
// scores[head * stride + i]. The pass rewrites each score as its rounded probability in place.
//
// Contract (bits depend on exactly this; host emulation and rule in eager_softmax_rule.hpp):
//   - lane l takes i = l, l + Threads, ... < count: the maximum by fmaxf from -infinity, then (after the maximum's
//     tree) the sum of expf(s_i - maximum) in ascending i from +0.0F;
//   - both trees preserve the exact halving-tree pairing over Threads lanes, level h = Threads/2 .. 1, lane l < h
//     combining value[l] with value[l + h] (fmaxf for the maximum, `+=` for the sum); known HIP wave targets
//     (gfx1151/RDNA wave32, gfx950/CDNA wave64 via strix/hip/arch.hpp and strix/hip_arch_caps.hpp) fold the cross-wave
//     levels into wave 0 registers and finish the intra-wave levels with __shfl_down (0 barriers for single-wave
//     blocks, 2 barriers per tree for multi-wave blocks), failing closed to the full LDS tree on unknown targets;
//   - for bounded row counts (selected_count <= kDefaultMaxCachedExp * Threads), expf(s_i - maximum) is cached in
//     per-lane registers across the sum and writeback passes instead of being recomputed;
//   - probability_i = round(expf(s_i - maximum) / denominator);
//   - a non-finite maximum, or a denominator that is not finite or <= 0, makes lane 0 call fail() and the block
//     returns without writing, when checks() is true.
// Policy `Control` (the only thing an engine supplies; every member is called uniformly by the whole block):
//   bool count(std::uint32_t& count) const;  graph-captured launches update count; false rejects the launch
//   bool checks() const;                     finite checks on
//   void fail() const;                       report a non-finite row (lane 0 only)
//   float round(float) const;                rounding of the stored probability (the query dtype of the engine)
// Publish: each rounded probability is also stored, unchanged, to published[i] when published is not null.
// LDS: the caller owns `scratch` (Threads floats), so each kernel keeps its LDS layout.
// Home: shared (attn_core): no model names; Threads is a template parameter.
#include <cstdint>

#include <hip/hip_runtime.h>

#include "strix/hip/arch.hpp"
#include "strix/hip_arch_caps.hpp"

namespace strix::attn_core::eager_softmax {

namespace detail {

inline constexpr std::uint32_t kDefaultMaxCachedExp = 16U;

constexpr unsigned compile_wave_width() {
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    constexpr unsigned arch_wave = strix::hip::arch::caps(strix::hip::arch::kCompileTarget).wave_size;
    constexpr unsigned target_wave =
        arch_wave != 0U ? arch_wave : static_cast<unsigned>(STRIX_HIP_TARGET_WAVE_SIZE);
#if defined(__AMDGCN_WAVEFRONT_SIZE)
    return (target_wave != 0U && target_wave == static_cast<unsigned>(__AMDGCN_WAVEFRONT_SIZE)) ? target_wave : 0U;
#else
    return target_wave;
#endif
#else
    return 0U;
#endif
}

constexpr bool uses_wave_local_tree(unsigned threads, unsigned wave_width) {
    return wave_width > 0U && (wave_width & (wave_width - 1U)) == 0U &&
           (threads <= wave_width || (threads % wave_width == 0U && threads / wave_width <= 32U));
}

// Exact halving-tree reduction matching eager_softmax_rule.hpp bit-for-bit.
// When uses_wave_local_tree(Threads, WaveWidth) is true:
//   - Threads <= WaveWidth: single-wave __shfl_down halving + __shfl broadcast (0 barriers, 0 LDS).
//   - Threads > WaveWidth: waves 1..Waves-1 stage to scratch[WaveWidth..Threads-1]; wave 0 folds the
//     upper halving levels in registers (tree[0..Waves/2-1]) and finishes levels WaveWidth/2..1 via
//     __shfl_down, broadcasting via scratch[0]. Because scratch[0] is disjoint from
//     scratch[WaveWidth..Threads-1], back-to-back calls need no extra reuse barrier between them.
template <unsigned Threads, unsigned WaveWidth, class Combine>
__device__ __forceinline__ float block_halving_reduce(float* scratch, std::uint32_t lane, float value,
                                                      Combine combine) {
    if constexpr (!uses_wave_local_tree(Threads, WaveWidth)) {
        scratch[lane] = value;
        __syncthreads();
        for (std::uint32_t stride = Threads / 2U; stride > 0U; stride >>= 1U) {
            if (lane < stride) {
                scratch[lane] = combine(scratch[lane], scratch[lane + stride]);
            }
            __syncthreads();
        }
        return scratch[0];
    } else if constexpr (Threads <= WaveWidth) {
        float acc = value;
#pragma unroll
        for (std::uint32_t stride = Threads / 2U; stride > 0U; stride >>= 1U) {
            const float peer = __shfl_down(acc, stride, static_cast<int>(WaveWidth));
            if (lane < stride) acc = combine(acc, peer);
        }
        return __shfl(acc, 0, static_cast<int>(WaveWidth));
    } else {
        if (lane >= WaveWidth) {
            scratch[lane] = value;
        }
        __syncthreads();
        if (lane < WaveWidth) {
            constexpr std::uint32_t kHalfWaves = (Threads / WaveWidth) / 2U;
            float tree[kHalfWaves];
            tree[0] = combine(value, scratch[lane + kHalfWaves * WaveWidth]);
#pragma unroll
            for (std::uint32_t w = 1U; w < kHalfWaves; ++w) {
                tree[w] = combine(scratch[lane + w * WaveWidth], scratch[lane + (w + kHalfWaves) * WaveWidth]);
            }
#pragma unroll
            for (std::uint32_t s = kHalfWaves / 2U; s > 0U; s >>= 1U) {
#pragma unroll
                for (std::uint32_t w = 0U; w < s; ++w) {
                    tree[w] = combine(tree[w], tree[w + s]);
                }
            }
            float acc = tree[0];
#pragma unroll
            for (std::uint32_t stride = WaveWidth / 2U; stride > 0U; stride >>= 1U) {
                const float peer = __shfl_down(acc, stride, static_cast<int>(WaveWidth));
                if (lane < stride) acc = combine(acc, peer);
            }
            if (lane == 0U) {
                scratch[0] = acc;
            }
        }
        __syncthreads();
        return scratch[0];
    }
}

template <unsigned Threads, bool Publish, unsigned WaveWidth, std::uint32_t MaxCachedExp, class Control>
__device__ __forceinline__ void softmax_row_impl(float* scratch, float* scores, std::uint32_t selected_count,
                                                 std::uint32_t maximum_selected, const Control& control,
                                                 float* published) {
    static_assert(Threads >= 1U && (Threads & (Threads - 1U)) == 0U, "eager_softmax: Threads must be a power of two");
    if (!control.count(selected_count)) return;
    const auto head = static_cast<std::uint32_t>(blockIdx.x);
    const auto lane = static_cast<std::uint32_t>(threadIdx.x);
    const auto row_base = static_cast<std::uint64_t>(head) * maximum_selected;

    float local_max = -INFINITY;
    for (std::uint32_t index = lane; index < selected_count; index += Threads) {
        local_max = fmaxf(local_max, scores[row_base + index]);
    }
    const float maximum =
        block_halving_reduce<Threads, WaveWidth>(scratch, lane, local_max, [](float a, float b) {
            return fmaxf(a, b);
        });
    if (control.checks() && !isfinite(maximum)) {
        if (lane == 0U) control.fail();
        return;
    }
    // Preserve the reduced maximum in each lane before reusing scratch[0] in the
    // full-LDS fallback (the wave-local path keeps scratch[0] disjoint from wave staging).
    if constexpr (!uses_wave_local_tree(Threads, WaveWidth)) {
        __syncthreads();
    }

    constexpr bool kCanCache =
        MaxCachedExp > 0U && static_cast<std::uint64_t>(MaxCachedExp) * Threads <= 0xffffffffULL;
    constexpr std::uint32_t kCacheLimit =
        kCanCache ? static_cast<std::uint32_t>(static_cast<std::uint64_t>(MaxCachedExp) * Threads) : 0U;
    const bool use_cache = kCanCache && selected_count <= kCacheLimit;

    float cached_exp[kCanCache ? MaxCachedExp : 1U];
    float local_sum = 0.0F;
    if (use_cache) {
        if constexpr (kCanCache) {
#pragma unroll
            for (std::uint32_t step = 0U; step < MaxCachedExp; ++step) {
                const std::uint32_t index = lane + step * Threads;
                if (index >= selected_count) break;
                const float e = expf(scores[row_base + index] - maximum);
                cached_exp[step] = e;
                local_sum += e;
            }
        }
    } else {
        for (std::uint32_t index = lane; index < selected_count; index += Threads) {
            local_sum += expf(scores[row_base + index] - maximum);
        }
    }

    const float denominator =
        block_halving_reduce<Threads, WaveWidth>(scratch, lane, local_sum, [](float a, float b) {
            return a + b;
        });
    if (control.checks() && (!isfinite(denominator) || denominator <= 0.0F)) {
        if (lane == 0U) control.fail();
        return;
    }

    if (use_cache) {
        if constexpr (kCanCache) {
#pragma unroll
            for (std::uint32_t step = 0U; step < MaxCachedExp; ++step) {
                const std::uint32_t index = lane + step * Threads;
                if (index >= selected_count) break;
                const float probability = control.round(cached_exp[step] / denominator);
                scores[row_base + index] = probability;
                if constexpr (Publish) {
                    if (published != nullptr) published[index] = probability;
                }
            }
        }
    } else {
        for (std::uint32_t index = lane; index < selected_count; index += Threads) {
            const float probability = control.round(expf(scores[row_base + index] - maximum) / denominator);
            scores[row_base + index] = probability;
            if constexpr (Publish) {
                if (published != nullptr) published[index] = probability;
            }
        }
    }
}

}  // namespace detail

template <unsigned Threads, bool Publish = false, class Control>
__device__ __forceinline__ void softmax_row(float* scratch, float* scores, std::uint32_t selected_count,
                                            std::uint32_t maximum_selected, const Control& control,
                                            float* published = nullptr) {
    detail::softmax_row_impl<Threads, Publish, detail::compile_wave_width(), detail::kDefaultMaxCachedExp>(
        scratch, scores, selected_count, maximum_selected, control, published);
}

}  // namespace strix::attn_core::eager_softmax
