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

struct Act {  // codes [in/16][mp/16][16][8] bytes (pack_byte(k, m, mp)); u [in/128][mp]; base [mp]
    std::uint8_t* codes;
    // One word per row/block. Group g occupies byte g, unused high bytes are zero.
    std::uint32_t* u;
    float* base;
    unsigned rows, in;
};

}  // namespace strix::core::iu4a4_dense
