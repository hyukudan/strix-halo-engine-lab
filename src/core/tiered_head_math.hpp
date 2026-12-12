#pragma once

#include "strix/core/tiered_head_plan.hpp"
#include "strix/weight/formats/ggml_exact.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_TIER_HD __host__ __device__ inline
#else
#define STRIX_TIER_HD inline
#endif

namespace strix::core::tiered_head::detail {

namespace sf = weight::scalar_float;

// Every finite BF16, in numerical order, including both zeros. A softcap
// binding checks every adjacent pair with its own implementation of tanh.
inline constexpr unsigned finite_bf16 = 2U * 0x7f80U;
STRIX_TIER_HD float cap_operand(unsigned i) {
    return sf::u2f((i < 0x7f80U ? 0xff7fU - i : i - 0x7f80U) << 16U);
}

// The envelope also bounds unscaled Q8 partials, squares, FWHT intermediates
// and every product before cancellation. Inspect bits even on FTZ devices.
STRIX_TIER_HD bool admitted(float v) noexcept {
    const unsigned bits = sf::f2u(v) & 0x7fffffffU;
    return bits == 0U || (bits >= sf::f2u(0x1p-32F) && bits <= sf::f2u(0x1p32F));
}

// A weight never enters the FP32 norm reduction. Allow the small tail of
// a large dense head while keeping even a cold scale times A8 scale normal.
inline bool admitted_weight(float w) noexcept {
    const auto bits = sf::f2u(w) & 0x7fffffffU;
    return bits == 0U || (bits >= sf::f2u(0x1p-60F) && bits <= sf::f2u(0x1p32F));
}

template <Format F>
STRIX_TIER_HD float decode(const std::uint8_t* row, unsigned k) noexcept {
    namespace gg = weight::ggml_exact;
    if constexpr (F == Format::bf16) return sf::u2f(unsigned(gg::load16(row + 2U * k)) << 16U);
    if constexpr (F == Format::f16) return weight::ieee_half::decode(gg::load16(row + 2U * k));
    if constexpr (F == Format::q8_0) return gg::q8_0_value(row + (k / 32U) * 34U, k % 32U);
    if constexpr (F == Format::q4_k) return gg::q4_k_value(row + (k / 256U) * 144U, k % 256U);
}

// Offsets from the beginning of a tier. A mask bit contributes +/- 2^plane.
// The eight hot levels are -7, -5, ..., 7. The cold levels are -1, 1.
STRIX_TIER_HD std::size_t mask_offset(unsigned rows, unsigned row, unsigned bits, unsigned g, unsigned bit) {
    return ((std::size_t{g / 4U} * bits + bit) * rows + row) * 4U + g % 4U;
}
STRIX_TIER_HD float scale_value(std::uint16_t bits) { return sf::u2f(unsigned(bits) << 16U); }

struct Activation {
    unsigned masks[8];  // signed two's-complement A8 bit planes
    int sum;
    float scale;
};
struct Norms { float x, error; };

template <class Popcount>
STRIX_TIER_HD int sign_dot(unsigned mask, const Activation& a, Popcount popcount) {
    int selected = -128 * popcount(mask & a.masks[7]);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (unsigned b = 0; b < 7U; ++b) selected += (1 << b) * popcount(mask & a.masks[b]);
    return 2 * selected - a.sum;
}

// All tolerances are outward error terms. In particular no statistical
// projection factor or assumed distribution of activation directions enters.
STRIX_TIER_HD float margin(Radius r, Norms n) {
    return (r.weight * n.x + r.activation * n.error) * 1.00001F + 0x1p-90F;
}

// The native raw top-k and the sampler's normalized offset order need
// different comparisons. Even two distinct FP32 logits can tie after the
// sampler subtracts a large maximum. Never drop an equality at either cut.
STRIX_TIER_HD Reason decide(Filter f, float upper, float best, float kth, unsigned count, unsigned rows) {
    if (count == rows) return Reason::certified;
    if (!(upper < best)) return Reason::overlap;
    if (f.temperature == 0.0F)
        return f.top_k <= count && upper < kth ? Reason::certified : Reason::overlap;
    const double tail = (static_cast<double>(upper) - best) / f.temperature;
    if (tail < f.cutoff) return Reason::certified;
    if (f.top_k && f.top_k <= count && tail < (static_cast<double>(kth) - best) / f.temperature)
        return Reason::certified;
    return Reason::sampling_tail;
}

}  // namespace strix::core::tiered_head::detail

#undef STRIX_TIER_HD
