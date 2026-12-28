#pragma once

// Slot-major expert output, with a separate validation launch before any row
// commits. One feature owner visits the slots in route order, even when two
// slots name the same expert. The activation and HC stream stores have distinct
// rounding contracts on nonfinite inputs.
#include "strix/moe_slot_merge.hpp"

#include <cmath>
#include <cstdint>
#include <type_traits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_ORDERED_HD __host__ __device__ __forceinline__
#else
#define STRIX_ORDERED_HD inline
#endif

namespace strix::moe_slot_merge {

STRIX_ORDERED_HD float multiply_add(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
    return __fmaf_rn(a, b, c);
#elif defined(__HIP_DEVICE_COMPILE__)
    return __builtin_fmaf(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

template<unsigned Slots, unsigned Hidden, class Word>
STRIX_ORDERED_HD float ordered_sum(const float* weights, const Word* dots, unsigned feature) {
    static_assert(std::is_same_v<Word, float> || std::is_same_v<Word, std::uint16_t>);
    float sum = 0.0F;
#if defined(__CUDACC__) || defined(__HIPCC__)
#pragma unroll
#endif
    for (unsigned slot = 0; slot < Slots; ++slot) {
        if constexpr (std::is_same_v<Word, float>)
            sum = multiply_add(weights[slot], dots[slot * Hidden + feature], sum);
        else
            sum = multiply_add(weights[slot], numeric::bf16_bits::bf16_to_float(dots[std::uint64_t{slot} * Hidden + feature]), sum);
    }
    return sum;
}

// No CTA publishes when any row failed. HC still sees the previous image.
STRIX_ORDERED_HD std::uint16_t commit_word(bool failed, const float* accumulation, std::uint16_t& routed) {
    if (failed) return routed;
    const auto word = numeric::bf16_bits::float_to_bf16(*accumulation);
    routed = word;
    return word;
}

// HC arithmetic canonicalizes generated NaNs before the BF16 conversion.
STRIX_ORDERED_HD std::uint16_t hc_word(float x) {
    return x != x ? std::uint16_t{0x7fc0U} : numeric::bf16_bits::float_to_bf16(x);
}

struct CommitInjection {
    const std::uint16_t* shared;
    const std::uint16_t* hyper;
    const float* weights;
    std::uint16_t* output;

    // Contiguous, distinct images of the entire block. Keep padded rows in
    // the same domain as the merge. A window can have a separate stream join,
    // a sticky failure, a shorter routed pass or an FP32 residual.
    static constexpr bool admits(unsigned rows, unsigned padded, bool window, bool tiered, bool bf16_slots, bool observed) {
        return rows && rows == padded && !window && !tiered && !bf16_slots && !observed;
    }

    // Opt-in decode window admission: requires full routed pass (rows == padded), non-tiered, FP32 route slots,
    // BF16 residual (not FP32), and unobserved. Caller must synchronize any side stream producing `shared` before
    // commit_inject_kernel launches (e.g., via cudaStreamWaitEvent on the main stream).
    static constexpr bool admits_window(unsigned rows, unsigned padded, bool tiered, bool bf16_slots, bool f32_residual,
                                        bool observed) {
        return rows && rows == padded && !tiered && !bf16_slots && !f32_residual && !observed;
    }

    template<unsigned Hidden, unsigned Streams>
    STRIX_ORDERED_HD void inject(unsigned row, unsigned feature, std::uint16_t routed) const {
        using numeric::bf16_bits::bf16_to_float;
        const std::uint64_t base = std::uint64_t{row} * Streams;
        const float a = bf16_to_float(shared[std::uint64_t{row} * Hidden + feature]);
        const float b = bf16_to_float(routed);
#if defined(__CUDA_ARCH__)
        const float sum = __fadd_rn(a, b);
#else
        const float sum = a + b;
#endif
        const float value = bf16_to_float(hc_word(sum));
#if defined(__CUDACC__) || defined(__HIPCC__)
#pragma unroll
#endif
        for (unsigned s = 0; s < Streams; ++s) {
            const auto i = (base + s) * Hidden + feature;
            output[i] = hc_word(multiply_add(value, weights[base + s], bf16_to_float(hyper[i])));
        }
    }
};

} // namespace strix::moe_slot_merge

#undef STRIX_ORDERED_HD
