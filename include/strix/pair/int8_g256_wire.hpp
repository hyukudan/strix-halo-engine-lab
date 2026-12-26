#pragma once
// Group-256 symmetric INT8 + FP16-scale wire contract for tensor-parallel joins (host/device neutral, SDK-free).
//
// Layout matches strix::dist::pack_int8_g256 / sum_mapped_int8_g256 (mapped_reduction_hip.hpp) bit-for-bit whenever
// `elems` is a multiple of 256, and handles arbitrary `elems` by zero-padding the final partial group:
//   groups     = (elems + 255) / 256
//   payload    = groups * 64 uint32_t words (4 signed INT8 values packed little-endian per word)
//   scales     = groups IEEE-754 binary16 values immediately after the payload (0x1p-24F floor; padded to 4 B when odd)
//   wire_words = groups * 64 + (groups + 1) / 2   (uint32_t words, 4 B each)
//
// Default policy: STRIX_TP2_WIRE_INT8 (exact match) opts into INT8_G256; when unset/empty it defaults to `turbo`
// (false outside turbo so exact BF16/FP32 parity is never broken).
#include "strix/env_flags.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace strix::pair::int8_g256_wire {

inline constexpr std::size_t kGroupElems = 256U;
inline constexpr std::size_t kWordsPerGroup = 64U;
inline constexpr std::size_t kSlotAlignBytes = 16U;
inline constexpr std::size_t kSlotAlignWords = kSlotAlignBytes / sizeof(std::uint32_t);
inline constexpr float kMinScale = 0x1p-24F;
inline constexpr float kMaxScale = 65504.0F;  // max finite IEEE-754 binary16 (0x7BFF); prevents +inf scale -> 0*inf NaN

enum class WireFormat : std::uint8_t { fp32 = 0, bf16 = 1, f16 = 2, int8_g256 = 3 };

[[nodiscard]] constexpr std::size_t groups(std::size_t elems) noexcept {
    return elems == 0U ? 0U : (elems + kGroupElems - 1U) / kGroupElems;
}

[[nodiscard]] constexpr std::size_t wire_words(std::size_t elems) noexcept {
    const std::size_t g = groups(elems);
    return g * kWordsPerGroup + (g + 1U) / 2U;
}

[[nodiscard]] constexpr std::size_t wire_bytes(std::size_t elems) noexcept {
    return wire_words(elems) * sizeof(std::uint32_t);
}

// 16-byte aligned buffer slot stride for [2][slot] exchange buffers so both rank 0 and rank 1
// slots satisfy float4/DMA 16B alignment while transmitting only exact `wire_bytes(elems)` bytes.
[[nodiscard]] constexpr std::size_t aligned_slot_words(std::size_t elems) noexcept {
    return (wire_words(elems) + kSlotAlignWords - 1U) & ~(kSlotAlignWords - 1U);
}

[[nodiscard]] constexpr std::size_t aligned_slot_bytes(std::size_t elems) noexcept {
    return aligned_slot_words(elems) * sizeof(std::uint32_t);
}

[[nodiscard]] constexpr std::size_t rows_elems(std::uint32_t rows, std::size_t hidden) noexcept {
    return std::size_t{rows} * hidden;
}

[[nodiscard]] constexpr std::size_t scale_offset_words(std::size_t g) noexcept {
    return g * kWordsPerGroup;
}

// Shared opt-in knob for TP2 INT8_G256 wire compression.
// Unset/empty follows `turbo` (default false outside turbo so exact BF16/FP32 parity stays intact).
[[nodiscard]] inline bool int8_wire_enabled(bool turbo = false) {
    return envcfg::flag("STRIX_TP2_WIRE_INT8", turbo, EnvFlagMatch::exact);
}

// Shared compact decode wire policy (STRIX_TP2_DECODE_COMPACT_WIRE=fp32|bf16|int8).
// Unset/empty resolves to caller `default_fmt` (fp32 by default; BF16-baseline callers pass WireFormat::bf16);
// unknown values fail closed with std::invalid_argument.
inline constexpr const char* kDecodeCompactWireEnv = "STRIX_TP2_DECODE_COMPACT_WIRE";

[[nodiscard]] constexpr const char* wire_format_name(WireFormat fmt) noexcept {
    switch (fmt) {
    case WireFormat::fp32: return "fp32";
    case WireFormat::bf16: return "bf16";
    case WireFormat::f16: return "f16";
    case WireFormat::int8_g256: return "int8_g256";
    }
    return "unknown";
}

[[nodiscard]] inline WireFormat parse_decode_compact_wire(const char* raw,
                                                          WireFormat default_fmt = WireFormat::fp32) {
    if (raw == nullptr || raw[0] == '\0') return default_fmt;
    const std::string_view v(raw);
    if (v == "fp32" || v == "f32") return WireFormat::fp32;
    if (v == "bf16") return WireFormat::bf16;
    if (v == "int8" || v == "int8_g256") return WireFormat::int8_g256;
    detail::env_reject(kDecodeCompactWireEnv, raw, "expected fp32, bf16, or int8");
}

[[nodiscard]] inline WireFormat decode_compact_wire_mode(WireFormat default_fmt = WireFormat::fp32) {
    return parse_decode_compact_wire(envcfg::text("STRIX_TP2_DECODE_COMPACT_WIRE"), default_fmt);
}

// 2-bit startup-handshake code for compact decode wire negotiation:
//   0 = fp32 (default / older peers), 1 = bf16, 2 = int8_g256.
// Symmetric negotiation picks the safer common precision min(mine, peer), so
// fp32 on either rank (or an older peer sending 0) forces fp32 on both ranks,
// (bf16, int8) downgrades to bf16, and ranks never mismatch.
[[nodiscard]] constexpr std::uint32_t encode_decode_compact_wire(WireFormat fmt) noexcept {
    switch (fmt) {
    case WireFormat::bf16: return 1U;
    case WireFormat::int8_g256: return 2U;
    default: return 0U;
    }
}

[[nodiscard]] constexpr WireFormat decode_decode_compact_wire(std::uint32_t code) noexcept {
    switch (code) {
    case 1U: return WireFormat::bf16;
    case 2U: return WireFormat::int8_g256;
    default: return WireFormat::fp32;
    }
}

[[nodiscard]] constexpr WireFormat negotiate_decode_compact_wire(WireFormat mine, WireFormat peer) noexcept {
    const std::uint32_t a = encode_decode_compact_wire(mine);
    const std::uint32_t b = encode_decode_compact_wire(peer);
    return decode_decode_compact_wire(a < b ? a : b);
}

// Effective compact wire format for an `elems`-element reduction given alignment constraints:
// INT8_G256 requires 256-element groups; packed BF16 requires 512-element blocks.
[[nodiscard]] constexpr WireFormat resolve_aligned_wire(WireFormat requested, std::size_t elems) noexcept {
    if (elems == 0U) return WireFormat::fp32;
    if (requested == WireFormat::int8_g256 && (elems % kGroupElems) == 0U) return WireFormat::int8_g256;
    if (requested == WireFormat::bf16 && (elems % 512U) == 0U) return WireFormat::bf16;
    return WireFormat::fp32;
}

// Effective decode wire format for a host-framed reduction of `elems` elements:
// transfers smaller than `min_compact_elems` stay FP32; INT8_G256 requires 256-element groups
// (downgrading to BF16 when unaligned); BF16 requires >= `min_compact_elems`.
[[nodiscard]] constexpr WireFormat resolve_decode_wire(WireFormat requested, std::size_t elems,
                                                       std::size_t min_compact_elems = 1024U) noexcept {
    if (elems == 0U || elems < min_compact_elems) return WireFormat::fp32;
    if (requested == WireFormat::int8_g256) {
        return (elems % kGroupElems) == 0U ? WireFormat::int8_g256 : WireFormat::bf16;
    }
    if (requested == WireFormat::bf16) return WireFormat::bf16;
    return WireFormat::fp32;
}

// Exact wire payload bytes for a given format and element count.
[[nodiscard]] constexpr std::size_t wire_payload_bytes(WireFormat fmt, std::size_t elems) noexcept {
    switch (fmt) {
    case WireFormat::int8_g256: return wire_bytes(elems);
    case WireFormat::bf16:
    case WireFormat::f16: return elems * sizeof(std::uint16_t);
    case WireFormat::fp32: return elems * sizeof(float);
    }
    return elems * sizeof(float);
}

// Wire payload size in 32-bit float words (for MappedReduction::submit) for an aligned compact format.
[[nodiscard]] constexpr std::size_t wire_floats(WireFormat fmt, std::size_t elems) noexcept {
    if (fmt == WireFormat::int8_g256) return wire_words(elems);
    if (fmt == WireFormat::bf16) return elems / 2U;
    return elems;
}

// Pure C++ IEEE-754 binary32 <-> binary16 conversion (round-to-nearest-even) for host reference and tests.
[[nodiscard]] inline std::uint16_t f32_to_f16_bits(float x) noexcept {
    std::uint32_t b = 0;
    std::memcpy(&b, &x, sizeof(b));
    const std::uint32_t sign = (b >> 16U) & 0x8000U;
    const std::int32_t exp = static_cast<std::int32_t>((b >> 23U) & 0xFFU) - 127 + 15;
    std::uint32_t mant = b & 0x007FFFFFU;
    if (exp <= 0) {
        if (exp < -10) return static_cast<std::uint16_t>(sign);
        mant |= 0x00800000U;
        const unsigned shift = static_cast<unsigned>(14 - exp);
        std::uint32_t half = mant >> shift;
        const std::uint32_t rem = mant & ((1U << shift) - 1U);
        const std::uint32_t mid = 1U << (shift - 1U);
        if (rem > mid || (rem == mid && (half & 1U) != 0U)) ++half;
        return static_cast<std::uint16_t>(sign | half);
    }
    if (exp >= 31) {
        if (exp == 128 + 15 && mant != 0U) return static_cast<std::uint16_t>(sign | 0x7E00U);
        return static_cast<std::uint16_t>(sign | 0x7C00U);
    }
    std::uint32_t half = static_cast<std::uint32_t>(exp) << 10U;
    const std::uint32_t round_bits = mant & 0x1FFFU;
    mant >>= 13U;
    if (round_bits > 0x1000U || (round_bits == 0x1000U && (mant & 1U) != 0U)) ++mant;
    return static_cast<std::uint16_t>(sign | (half + mant));
}

[[nodiscard]] inline float f16_bits_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = (std::uint32_t{h} & 0x8000U) << 16U;
    std::uint32_t exp = (std::uint32_t{h} >> 10U) & 0x1FU;
    std::uint32_t mant = std::uint32_t{h} & 0x03FFU;
    std::uint32_t b = 0;
    if (exp == 0U) {
        if (mant == 0U) {
            b = sign;
        } else {
            exp = 1U;
            while ((mant & 0x0400U) == 0U) {
                mant <<= 1U;
                --exp;
            }
            mant &= 0x03FFU;
            b = sign | ((exp + 127U - 15U) << 23U) | (mant << 13U);
        }
    } else if (exp == 31U) {
        b = sign | 0x7F800000U | (mant << 13U);
    } else {
        b = sign | ((exp + 127U - 15U) << 23U) | (mant << 13U);
    }
    float out = 0.0F;
    std::memcpy(&out, &b, sizeof(out));
    return out;
}

// Host reference packer matching strix::dist::pack_int8_g256 (plus zero-padded tail for n % 256 != 0).
inline void pack_ref(const float* src, std::size_t n, std::uint32_t* dst) noexcept {
    const std::size_t g_count = groups(n);
    auto* scales = reinterpret_cast<std::uint16_t*>(dst + scale_offset_words(g_count));
    for (std::size_t g = 0; g < g_count; ++g) {
        const std::size_t base = g * kGroupElems;
        float gmax = 0.0F;
        for (std::size_t i = 0; i < kGroupElems && base + i < n; ++i)
            gmax = std::fmax(gmax, std::fabs(src[base + i]));
        const float raw_scale = (gmax <= kMaxScale * 127.0F) ? (gmax / 127.0F) : kMaxScale;
        const float clamped_scale = std::fmin(kMaxScale, std::fmax(raw_scale, kMinScale));
        const std::uint16_t hs = f32_to_f16_bits(clamped_scale);
        const float inv = 1.0F / f16_bits_to_f32(hs);
        scales[g] = hs;
        if (g + 1U == g_count && (g_count & 1U) != 0U) scales[g_count] = 0U;
        for (std::size_t w = 0; w < kWordsPerGroup; ++w) {
            std::uint32_t packed = 0U;
            for (std::size_t lane = 0; lane < 4U; ++lane) {
                const std::size_t idx = base + w * 4U + lane;
                const float x = idx < n ? src[idx] : 0.0F;
                const float clamped = std::fmin(127.0F, std::fmax(-127.0F, x * inv));
                const int q = static_cast<int>(std::nearbyint(clamped));
                packed |= static_cast<std::uint32_t>(static_cast<unsigned char>(static_cast<signed char>(q))) << (lane * 8U);
            }
            dst[g * kWordsPerGroup + w] = packed;
        }
    }
}

[[nodiscard]] inline float decode_at_ref(const std::uint32_t* wire, std::size_t g_count, std::size_t i) noexcept {
    const std::size_t g = i / kGroupElems;
    const std::uint32_t word = wire[i / 4U];
    const unsigned shift = static_cast<unsigned>(i & 3U) * 8U;
    const float q = static_cast<float>(static_cast<signed char>((word >> shift) & 0xFFU));
    const auto* scales = reinterpret_cast<const std::uint16_t*>(wire + scale_offset_words(g_count));
    return f16_bits_to_f32(scales[g]) * q;
}

// Host reference placer matching bf16_wire::place_ref, reading INT8_G256 slots of `slot_words` uint32_t words each.
inline void place_ref(const std::uint32_t* wire, std::size_t slot_words, std::size_t g_count, std::size_t at,
                      std::size_t pitch, std::size_t count, std::uint32_t rows, float* full, std::size_t cols) noexcept {
    for (std::size_t q = 0; q < 2U; ++q)
        for (std::uint32_t r = 0; r < rows; ++r)
            for (std::size_t j = 0; j < count; ++j)
                full[std::size_t{r} * cols + q * count + j] =
                    decode_at_ref(wire + q * slot_words, g_count, at + std::size_t{r} * pitch + j);
}

// Host reference AllReduce sum matching dist::sum_mapped_int8_g256 and xport::int8_g256_wire::sum_tail_kernel
// bit-for-bit: decodes rank-0 and rank-1 INT8_G256 slots, sums in FP32, and rounds to BF16.
// Bounds-checked to `n` elements (safe for [R, hidden] R=1..8 and arbitrary non-256-multiple widths).
inline void sum_ref(const std::uint32_t* local, const std::uint32_t* remote, std::size_t n, float* dst) noexcept {
    if (n == 0U) return;
    const std::size_t g_count = groups(n);
    const auto* l_scales = reinterpret_cast<const std::uint16_t*>(local + scale_offset_words(g_count));
    const auto* r_scales = reinterpret_cast<const std::uint16_t*>(remote + scale_offset_words(g_count));
    for (std::size_t g = 0; g < g_count; ++g) {
        const float ls = f16_bits_to_f32(l_scales[g]);
        const float rs = f16_bits_to_f32(r_scales[g]);
        const std::size_t base = g * kGroupElems;
        const std::size_t end = std::min(base + kGroupElems, n);
        for (std::size_t i = base; i < end; ++i) {
            const std::uint32_t lw = local[i / 4U];
            const std::uint32_t rw = remote[i / 4U];
            const unsigned shift = static_cast<unsigned>(i & 3U) * 8U;
            const float lv = static_cast<float>(static_cast<signed char>((lw >> shift) & 0xFFU));
            const float rv = static_cast<float>(static_cast<signed char>((rw >> shift) & 0xFFU));
            dst[i] = strix::weight::scalar_float::bf16_round(ls * lv + rs * rv);
        }
    }
}

}  // namespace strix::pair::int8_g256_wire
