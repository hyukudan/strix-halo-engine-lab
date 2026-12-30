#pragma once

#include <cstddef>
#include <cstdint>

namespace strix::core::iu4a4_dense {

#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr std::size_t step_index(unsigned b, unsigned n, unsigned outputs) {
    return ((std::size_t(b) * (outputs / 16U) + n / 16U) * 2U + (n % 2U)) * 8U + (n % 16U) / 2U;
}

namespace detail {
// Two 128-input blocks per wave step. Bound the unrolled register array
// without changing which wave owns a block or the order of its arithmetic.
inline constexpr unsigned kCompactSteps = 2U;  // Eight waves cover up to 4096 inputs.
inline constexpr unsigned kShortSteps = 8U;
inline constexpr unsigned kFullSteps = 12U;
constexpr unsigned quantise_steps(unsigned inputs, unsigned waves) {
    if (waves == 8U && inputs <= waves * kCompactSteps * 256U) return kCompactSteps;
    return inputs <= waves * kShortSteps * 256U ? kShortSteps : kFullSteps;
}
}  // namespace detail

#ifndef STRIX_HIP_IU4A4_GROUP64
#define STRIX_HIP_IU4A4_GROUP64 0
#endif

struct Act {  // codes [in/16][mp/16][16][8] bytes (pack_byte(k, m, mp)); u [in/128][mp]; base [mp]
    std::uint8_t* codes;
    // One word per row/block. Group g occupies byte g, unused high bytes are zero.
    std::uint32_t* u;
    float* base;
    unsigned rows, in;
};

// Reuse-quantized-X helper: tracks the exact (x, rows, in, group_a, clip) activation image stored in an Act buffer
// so multiple dense GEMMs sharing the same input tensor quantise X once on the same stream.
// Including group_a and clip prevents cross-size (G32 vs G64) or cross-clip (1.0f vs 0.9f) reuse.
// Callers must invalidate() whenever x's contents may be modified in place or the buffer is reused.
struct ActCacheKey {
    const float* x = nullptr;
    unsigned rows = 0U;
    unsigned in = 0U;
    unsigned group_a = STRIX_HIP_IU4A4_GROUP64 ? 64U : 32U;
    float clip = 1.0f;
    bool valid = false;

    bool matches(const float* x_ptr, unsigned r, unsigned k,
                 unsigned g = STRIX_HIP_IU4A4_GROUP64 ? 64U : 32U, float c = 1.0f) const noexcept {
        return valid && x == x_ptr && rows == r && in == k && group_a == g && clip == c;
    }
    void set(const float* x_ptr, unsigned r, unsigned k,
             unsigned g = STRIX_HIP_IU4A4_GROUP64 ? 64U : 32U, float c = 1.0f) noexcept {
        x = x_ptr;
        rows = r;
        in = k;
        group_a = g;
        clip = c;
        valid = true;
    }
    void invalidate() noexcept {
        x = nullptr;
        rows = 0U;
        in = 0U;
        group_a = STRIX_HIP_IU4A4_GROUP64 ? 64U : 32U;
        clip = 1.0f;
        valid = false;
    }
};

}  // namespace strix::core::iu4a4_dense
