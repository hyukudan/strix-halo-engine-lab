#pragma once

#include "strix/weight/formats/ieee_half.hpp"

#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_GGML_EXACT_HD __host__ __device__
#else
#define STRIX_GGML_EXACT_HD
#endif

namespace strix::weight::ggml_exact {

STRIX_GGML_EXACT_HD inline std::uint16_t load16(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(p[0] | (std::uint32_t(p[1]) << 8U));
}

// Original packed blocks, little endian: Q8_0=34/32, Q5_1=24/32, Q4_K=144/256, Q6_K=210/256 bytes/values.
// For each complete block below, bounded integer coefficients times finite
// binary16 scales fit FP32. Every nonfinite scale yields nonfinite products
// even for a zero coefficient. Validate the fields once at image admission.
STRIX_GGML_EXACT_HD inline bool q8_0_finite(const std::uint8_t* b) {
    return (load16(b) & 0x7c00U) != 0x7c00U;
}
STRIX_GGML_EXACT_HD inline bool q4_k_finite(const std::uint8_t* b) {
    return (load16(b) & 0x7c00U) != 0x7c00U && (load16(b + 2) & 0x7c00U) != 0x7c00U;
}
STRIX_GGML_EXACT_HD inline bool q6_k_finite(const std::uint8_t* b) {
    return (load16(b + 208) & 0x7c00U) != 0x7c00U;
}
STRIX_GGML_EXACT_HD inline float q8_0_value(const std::uint8_t* b, std::uint32_t i) {
    const int q = b[2U + i] < 128U ? b[2U + i] : int(b[2U + i]) - 256;
    return ieee_half::decode(load16(b)) * float(q);
}
// Q5_1=24/32 bytes/values: fp16 scale, fp16 minimum, 32 high bits, 16 bytes of low nibbles. Value i is
// scale * code + minimum with code in [0, 31]. The product of a 5-bit code and an fp16 value is exact in
// FP32, so a fused multiply-add and a separate multiply and add round to the same bits.
STRIX_GGML_EXACT_HD inline bool q5_1_finite(const std::uint8_t* b) {
    return (load16(b) & 0x7c00U) != 0x7c00U && (load16(b + 2) & 0x7c00U) != 0x7c00U;
}
STRIX_GGML_EXACT_HD inline float q5_1_value(const std::uint8_t* b, std::uint32_t i) {
    const std::uint32_t high = b[4] | (std::uint32_t(b[5]) << 8U) | (std::uint32_t(b[6]) << 16U) | (std::uint32_t(b[7]) << 24U);
    const std::uint32_t nibbles = b[8U + i % 16U];
    const std::uint32_t code = ((i < 16U ? nibbles : nibbles >> 4U) & 0x0fU) | (((high >> i) & 1U) << 4U);
    return float(code) * ieee_half::decode(load16(b)) + ieee_half::decode(load16(b + 2));
}
STRIX_GGML_EXACT_HD inline float q4_k_value(const std::uint8_t* b, std::uint32_t i) {
    const auto j = i / 32U;
    const auto* s = b + 4;
    const int scale = j < 4U ? s[j] & 63 : (s[j + 4U] & 15) | ((s[j - 4U] >> 6U) << 4U);
    const int minimum = j < 4U ? s[j + 4U] & 63 : (s[j + 4U] >> 4U) | ((s[j] >> 6U) << 4U);
    const auto qbyte = b[16U + (i / 64U) * 32U + i % 32U];
    const int q = (qbyte >> ((j & 1U) * 4U)) & 15;
    return ieee_half::decode(load16(b)) * float(scale * q) - ieee_half::decode(load16(b + 2)) * float(minimum);
}
STRIX_GGML_EXACT_HD inline float q6_k_value(const std::uint8_t* b, std::uint32_t i) {
    const auto half = i / 128U, quarter = (i % 128U) / 32U, l = i % 32U;
    const auto low = b[half * 64U + l + (quarter & 1U) * 32U];
    const auto high = b[128U + half * 32U + l];
    const int q = ((low >> (quarter >= 2U ? 4U : 0U)) & 15) | (((high >> (2U * quarter)) & 3) << 4);
    const auto raw = b[192U + i / 16U];
    const int s = raw < 128U ? raw : int(raw) - 256;
    return ieee_half::decode(load16(b + 208)) * float(s * (q - 32));
}

} // namespace strix::weight::ggml_exact

#undef STRIX_GGML_EXACT_HD
