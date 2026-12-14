#pragma once
// Contracts rot-lut4-g32-v1 and rot-lut6-g32-v1: rotated, non-uniform, micro-tiered low-bit rows. Backend-neutral rule
// and host reference; device bodies live in the backend's shared home and reproduce the reference operation for
// operation (HIP: core/lowprec_hip/rot_lut4_g32_kernels.hpp).
//
// Basis. The rows hold W' = W R^T with R the block-256 rotation of core/iu4r.hpp (iu4r-h256-v1); the consumer rotates
// every 256-block of its input once (y = W x = W' (R x)). K is a positive multiple of 256.
//
// Value. weight(row, j) = s_row * 2^(-t_g / 4) * level(code_j), with
//   level(code)  the signed table level: code = sign << (Bits - 1) | index, level = (sign ? -1 : 1) * table[index];
//                the table holds 2^(Bits - 1) strictly increasing int8 magnitudes in [1, 127] (no zero level);
//   t_g          a 4-bit quarter-octave tier per 32 elements (tier_value below: exact FP32 bits, 1 down to 2^-3.75);
//   s_row        one FP32 scale per output row.
//
// Storage ("wave-striped"): a row is K / 256 tiles and a tile is one 32-lane wave of work, every field 4-byte aligned.
//   lut4 tile (132 B): 32 LE words, word l = elements 8 l .. 8 l + 7 (element j in nibble j % 8), then one tier word
//                      (nibble g = tier of elements 32 g .. 32 g + 31).            132 * 8 / 256 = 4.125 bit / weight
//   lut6 tile (196 B): 32 LE words holding the low 4 bits of every code as above, 32 LE half-words (half-word l = the
//                      high 2 bits of elements 8 l .. 8 l + 7, element j at bit 2 (j % 8)), then the tier word.
//                                                                                   196 * 8 / 256 = 6.125 bit / weight
// With the FP32 row scale: 4.141 (K = 2048) / 4.188 (K = 512) and 6.141 / 6.188 bit per weight.
// Per-tensor header (8 + 2^(Bits - 1) B): version u8 | bits u8 | log2 tier group u8 (5) | flags u8 (0) |
// log2 tile u8 (8) | 3 zero bytes | table i8 x levels.
//
// Integer evaluation (the M = 1 .. 64 identity). The rotated input block is coded as signed A8 with one FP32 scale per
// 256-block (pack_activation_block; the iu4r-h256-a8 rule). For an output and an input row, per tile:
//   d_g      = sum over the 32 elements of group g of level * a8                   (int32, exact, any order)
//   tile_sum = fma(tier(t_7), float(d_7), ... fma(tier(t_0), float(d_0), +0) ...)  (FP32, g ascending)
//   acc      = fma(tile_sum, s_row * act_scale, acc)                               (FP32, tiles ascending, acc = +0)
// Every schedule that keeps these FP32 operations in this order is bitwise equal, whatever forms the integer dots
// (a 4-byte dot per lane, or a 16 x 16 x 16 integer tensor step): fold_tile below is the single statement of it.
//
// FP16 evaluation (large M, its own identity): weights come from the 256-entry table
//   fp16_lut[t << Bits | code] = fp16(float(level(code)) * tier_value(t))          (one FP32 product, RNE to FP16)
// against rotated FP16 input rows: acc = wmma(a, b, acc) over the K16 steps in ascending K from acc = +0, then one
// FP32 product by s_row, whatever number of waves shares the decoded weights.
// Model-agnostic. Home: shared (backend-neutral contract).
#include "strix/weight/formats/ieee_half.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_ROT_LUT_HD __host__ __device__ __forceinline__
#else
#define STRIX_ROT_LUT_HD inline
#endif

namespace strix::weight::rot_lut {

inline constexpr std::string_view kLut4Identity = "rot-lut4-g32-v1";
inline constexpr std::string_view kLut6Identity = "rot-lut6-g32-v1";
inline constexpr std::uint8_t kVersion = 1;
inline constexpr unsigned kTile = 256U, kGroup = 32U, kGroups = kTile / kGroup, kLanes = 32U, kTiers = 16U;
inline constexpr float kActivationCodeMax = 127.0F;

constexpr bool admits(std::size_t k) noexcept { return k != 0U && k % kTile == 0U; }

// 2^(-t / 4) as FP32 bits: the correctly rounded 2^(-f / 4), f = t % 4 (0x3f800000, 0x3f5744fd, 0x3f3504f3,
// 0x3f1837f0), with the exponent lowered by t / 4 (exact). Written without a select so that a device evaluates it as
// straight-line integer code: the three masks are the XOR differences between the four images.
STRIX_ROT_LUT_HD constexpr std::uint32_t tier_bits(unsigned t) noexcept {
    const std::uint32_t b0 = 0U - (t & 1U), b1 = 0U - ((t >> 1U) & 1U);
    const std::uint32_t frac = 0x3f800000U ^ (b0 & 0x00d744fdU) ^ (b1 & 0x00b504f3U) ^ (b0 & b1 & 0x00fa77feU);
    return frac - (((t >> 2U) & 3U) << 23U);
}
static_assert(tier_bits(0U) == 0x3f800000U && tier_bits(1U) == 0x3f5744fdU && tier_bits(2U) == 0x3f3504f3U &&
              tier_bits(3U) == 0x3f1837f0U && tier_bits(4U) == 0x3f000000U && tier_bits(15U) == 0x3d9837f0U);
template <class To, class From>
STRIX_ROT_LUT_HD constexpr To bit_cast_hd(const From& value) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
    return std::bit_cast<To>(value);
#else
    return __builtin_bit_cast(To, value);
#endif
}
STRIX_ROT_LUT_HD constexpr float tier_value(unsigned t) noexcept { return bit_cast_hd<float>(tier_bits(t)); }

template <unsigned Bits>
struct Storage {
    static_assert(Bits == 4U || Bits == 6U);
    static constexpr unsigned bits = Bits;
    static constexpr unsigned levels = 1U << (Bits - 1U);
    static constexpr unsigned sign_bit = levels, index_mask = levels - 1U;
    static constexpr std::uint32_t low_bytes = kTile / 2U;                        // 4-bit plane
    static constexpr std::uint32_t high_bytes = Bits == 6U ? kTile / 4U : 0U;     // 2-bit plane
    static constexpr std::uint32_t tier_offset = low_bytes + high_bytes;
    static constexpr std::uint32_t tile_bytes = tier_offset + 4U;
    static constexpr unsigned header_bytes = 8U + levels;

    STRIX_ROT_LUT_HD static constexpr std::uint64_t row_bytes(std::uint64_t width) noexcept {
        return width / kTile * tile_bytes;
    }
    // Bits per weight of an n x k matrix, row scales included (the header is per tensor).
    static constexpr double bits_per_weight(std::uint64_t width) noexcept {
        return (static_cast<double>(row_bytes(width)) * 8.0 + 32.0) / static_cast<double>(width);
    }
    STRIX_ROT_LUT_HD static unsigned code(const std::uint8_t* tile, unsigned j) noexcept {
        const unsigned low = (tile[j / 2U] >> ((j % 2U) * 4U)) & 15U;
        if constexpr (Bits == 4U) return low;
        else return low | (((tile[low_bytes + j / 4U] >> ((j % 4U) * 2U)) & 3U) << 4U);
    }
    static void set_code(std::uint8_t* tile, unsigned j, unsigned c) noexcept {
        auto& low = tile[j / 2U];
        const unsigned shift = (j % 2U) * 4U;
        low = static_cast<std::uint8_t>((low & ~(15U << shift)) | ((c & 15U) << shift));
        if constexpr (Bits == 6U) {
            auto& high = tile[low_bytes + j / 4U];
            const unsigned hs = (j % 4U) * 2U;
            high = static_cast<std::uint8_t>((high & ~(3U << hs)) | (((c >> 4U) & 3U) << hs));
        }
    }
    STRIX_ROT_LUT_HD static unsigned tier(const std::uint8_t* tile, unsigned g) noexcept {
        return (tile[tier_offset + g / 2U] >> ((g % 2U) * 4U)) & 15U;
    }
    static void set_tier(std::uint8_t* tile, unsigned g, unsigned t) noexcept {
        auto& b = tile[tier_offset + g / 2U];
        const unsigned shift = (g % 2U) * 4U;
        b = static_cast<std::uint8_t>((b & ~(15U << shift)) | ((t & 15U) << shift));
    }
};
using Lut4Storage = Storage<4>;
using Lut6Storage = Storage<6>;
static_assert(Lut4Storage::tile_bytes == 132U && Lut6Storage::tile_bytes == 196U);

// The plan's default 16-level table (a near-Gaussian companding grid); the calibrator fits one per tensor.
inline constexpr std::array<std::int8_t, 8> kDefaultLut4Table{7, 22, 37, 53, 70, 88, 107, 127};

template <unsigned Bits>
struct Header {
    using S = Storage<Bits>;
    std::uint8_t version = kVersion, flags = 0;
    std::array<std::int8_t, S::levels> table{};

    [[nodiscard]] constexpr int level(unsigned code) const noexcept {
        const int m = table[code & S::index_mask];
        return (code & S::sign_bit) != 0U ? -m : m;
    }
    void write(std::uint8_t* out) const noexcept {
        out[0] = version;
        out[1] = static_cast<std::uint8_t>(Bits);
        out[2] = 5U;
        out[3] = flags;
        out[4] = 8U;
        out[5] = out[6] = out[7] = 0U;
        for (unsigned i = 0; i < S::levels; ++i) out[8U + i] = static_cast<std::uint8_t>(table[i]);
    }
    // Empty string = valid; otherwise the first violated rule.
    [[nodiscard]] constexpr const char* invalid() const noexcept {
        if (version != kVersion) return "unknown version";
        if (flags != 0U) return "unknown flag";
        for (unsigned i = 0; i < S::levels; ++i) {
            if (table[i] < 1) return "table magnitude outside [1, 127]";
            if (i > 0U && table[i] <= table[i - 1U]) return "table not strictly increasing";
        }
        return "";
    }
    // Leave out unchanged on failure.
    static const char* read(std::span<const std::uint8_t> in, Header& out) noexcept {
        if (in.size() < S::header_bytes) return "short rot-lut header";
        if (in[1] != Bits) return "rot-lut header/storage bit-width mismatch";
        if (in[2] != 5U || in[4] != 8U) return "rot-lut tier group must be 32 and the tile 256";
        if (in[5] != 0U || in[6] != 0U || in[7] != 0U) return "reserved bytes not zero";
        Header h;
        h.version = in[0];
        h.flags = in[3];
        for (unsigned i = 0; i < S::levels; ++i) h.table[i] = static_cast<std::int8_t>(in[8U + i]);
        if (const char* why = h.invalid(); *why != '\0') return why;
        out = h;
        return "";
    }
};
using Lut4Header = Header<4>;
using Lut6Header = Header<6>;

// Device decode: byte selects over 16-entry codebooks.
//
// byte_select(hi, lo, s) is the 32-bit byte permute of the AMD targets (v_perm_b32): result byte j is chosen by
// selector byte j of s from the 64-bit hi:lo: 0 .. 7 = that source byte, 8 .. 11 = 0xff when source byte 1 / 3 / 5 / 7
// is negative and 0x00 otherwise (the sign extension of the four 16-bit halves), 12 = 0x00, 13 and above = 0xff.
// byte_select_model is the host statement of that rule and the one place it is written; the device parity fixture
// probes the instruction against it for every selector 0 .. 15 before any kernel result is compared.
inline constexpr std::array<unsigned, 4> kSignExtendByte{1U, 3U, 5U, 7U};
constexpr std::uint32_t byte_select_model(std::uint32_t hi, std::uint32_t lo, std::uint32_t s) noexcept {
    const std::uint64_t src = (std::uint64_t{hi} << 32U) | lo;
    std::uint32_t out = 0;
    for (unsigned j = 0; j < 32U; j += 8U) {
        const std::uint32_t sel = (s >> j) & 255U;
        std::uint32_t byte = 0xffU;
        if (sel < 8U) byte = static_cast<std::uint32_t>((src >> (8U * sel)) & 255U);
        else if (sel < 12U) byte = ((src >> (8U * kSignExtendByte[sel - 8U] + 7U)) & 1U) != 0U ? 0xffU : 0U;
        else if (sel == 12U) byte = 0U;
        out |= byte << j;
    }
    return out;
}
STRIX_ROT_LUT_HD std::uint32_t byte_select(std::uint32_t hi, std::uint32_t lo, std::uint32_t s) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(hi, lo, s);
#else
    return byte_select_model(hi, lo, s);
#endif
}

// Sixteen arbitrary bytes addressed by a nibble in two byte selects and one XOR, with no mask and no arithmetic on
// the result: value(n) = select(a, n) ^ select(b, n ^ 8). For n < 8 the first select reads entry n and the second
// lands on a selector 8 .. 15, whose result depends only on b (a sign fill, 0x00 or 0xff); for n >= 8 the roles swap.
// The stored bytes are the wanted values with that known byte already XORed in, so the XOR of the two selects is the
// value itself. A signed level table therefore needs no sign step: the negative levels are entries like any other.
struct Codebook16 {
    std::uint32_t a_lo, a_hi, b_lo, b_hi;
};
constexpr std::uint32_t codebook16_value(const Codebook16& c, unsigned n) noexcept {
    return (byte_select_model(c.a_hi, c.a_lo, n) ^ byte_select_model(c.b_hi, c.b_lo, n ^ 8U)) & 255U;
}
constexpr Codebook16 codebook16(const std::array<std::uint8_t, 16>& value) {
    std::array<std::uint8_t, 8> a{}, b{};
    const auto pack = [&a, &b] {
        Codebook16 c{};
        for (unsigned i = 0; i < 4U; ++i) {
            c.a_lo |= std::uint32_t{a[i]} << (8U * i);
            c.a_hi |= std::uint32_t{a[4U + i]} << (8U * i);
            c.b_lo |= std::uint32_t{b[i]} << (8U * i);
            c.b_hi |= std::uint32_t{b[4U + i]} << (8U * i);
        }
        return c;
    };
    // An entry depends on the signs of at most four entries of the other half and the chain ends at the entries whose
    // partner selector is 12 .. 15; repeating the substitution reaches the fixed point in a few rounds.
    for (unsigned i = 0; i < 8U; ++i) {
        a[i] = value[i];
        b[i] = value[8U + i];
    }
    for (unsigned round = 0; round < 16U; ++round) {
        const Codebook16 c = pack();
        for (unsigned i = 0; i < 8U; ++i) {
            a[i] = static_cast<std::uint8_t>(value[i] ^ (byte_select_model(c.b_hi, c.b_lo, i + 8U) & 255U));
            b[i] = static_cast<std::uint8_t>(value[8U + i] ^ (byte_select_model(c.a_hi, c.a_lo, i + 8U) & 255U));
        }
    }
    const Codebook16 c = pack();
    for (unsigned n = 0; n < 16U; ++n)
        if (codebook16_value(c, n) != value[n]) throw std::logic_error("rot-lut: 16-entry codebook has no byte-select image");
    return c;
}
// Four nibbles (one per byte of n, each 0 .. 15) -> their four codebook bytes.
STRIX_ROT_LUT_HD std::uint32_t codebook16_select(const Codebook16& c, std::uint32_t n) noexcept {
    return byte_select(c.a_hi, c.a_lo, n) ^ byte_select(c.b_hi, c.b_lo, n ^ 0x08080808U);
}

// Device tables. lut4: the sixteen signed levels, entry = code. lut6: the 32 magnitudes as two codebooks (index 0 ..
// 15 and 16 .. 31); bit 4 of the index picks one and the code sign is applied inside the byte.
struct Lut4Table {
    Codebook16 level;
};
struct Lut6Table {
    Codebook16 low, high;
};
constexpr Lut4Table lut4_table(const Lut4Header& h) {
    std::array<std::uint8_t, 16> v{};
    for (unsigned code = 0; code < 16U; ++code) v[code] = static_cast<std::uint8_t>(h.level(code));
    return {codebook16(v)};
}
constexpr Lut6Table lut6_table(const Lut6Header& h) {
    std::array<std::uint8_t, 16> low{}, high{};
    for (unsigned i = 0; i < 16U; ++i) {
        low[i] = static_cast<std::uint8_t>(h.table[i]);
        high[i] = static_cast<std::uint8_t>(h.table[16U + i]);
    }
    return {codebook16(low), codebook16(high)};
}
template <unsigned Bits>
struct DeviceTableOf;
template <>
struct DeviceTableOf<4> {
    using type = Lut4Table;
};
template <>
struct DeviceTableOf<6> {
    using type = Lut6Table;
};
template <unsigned Bits>
using DeviceTable = typename DeviceTableOf<Bits>::type;
constexpr Lut4Table device_table(const Lut4Header& h) { return lut4_table(h); }
constexpr Lut6Table device_table(const Lut6Header& h) { return lut6_table(h); }

// Signed level bytes of the eight codes of one word: byte i of even / odd = level of element 2 i / 2 i + 1 (the
// packing of core::iu4r_a8::ActivationWords).
struct LevelWords {
    std::uint32_t even, odd;
};
// lut4: w = the code word. Eleven integer operations for eight weights: two masks, one shift, and per plane one
// constant XOR, two byte selects and the merging XOR.
STRIX_ROT_LUT_HD LevelWords decode8(std::uint32_t w, const Lut4Table& t) noexcept {
    constexpr std::uint32_t kNibble = 0x0f0f0f0fU;
    return {codebook16_select(t.level, w & kNibble), codebook16_select(t.level, (w >> 4U) & kNibble)};
}
// lut6: w = the low nibbles, high = the 16-bit word of high code bits (element j at bits 2 j, 2 j + 1). The nibble
// reads both magnitude codebooks; code bit 4 picks one through a 0x00 / 0xff byte mask (selectors 12 / 13), and the
// sign (code bit 5) is applied without leaving the byte: level = (m ^ mask) + sign = 256 - m (m >= 1, so the add
// never carries into the next byte).
STRIX_ROT_LUT_HD LevelWords decode8(std::uint32_t w, std::uint32_t high, const Lut6Table& t) noexcept {
    constexpr std::uint32_t kNibble = 0x0f0f0f0fU, kOne = 0x01010101U, kPad = 0x0c0c0c0cU;
    std::uint32_t x = (high | (high << 8U)) & 0x00ff00ffU;
    x = (x | (x << 4U)) & kNibble;  // byte i = high bits of elements 2 i (bits 0, 1) and 2 i + 1 (bits 2, 3)
    const auto plane = [&t](std::uint32_t n, std::uint32_t upper, std::uint32_t sign) {
        const std::uint32_t pick = byte_select(0U, 0U, upper | kPad), negate = byte_select(0U, 0U, sign | kPad);
        const std::uint32_t m = (codebook16_select(t.high, n) & pick) | (codebook16_select(t.low, n) & ~pick);
        return (m ^ negate) + sign;
    };
    return {plane(w & kNibble, x & kOne, (x >> 1U) & kOne), plane((w >> 4U) & kNibble, (x >> 2U) & kOne, (x >> 3U) & kOne)};
}
// The level words of word `lane` of a tile (elements 8 lane .. 8 lane + 7); load reads one little-endian 32-bit word.
template <class Load32>
STRIX_ROT_LUT_HD LevelWords decode_tile_word(const std::uint8_t* tile, unsigned lane, const Lut4Table& t, Load32 load) noexcept {
    return decode8(load(tile + 4U * lane), t);
}
template <class Load32>
STRIX_ROT_LUT_HD LevelWords decode_tile_word(const std::uint8_t* tile, unsigned lane, const Lut6Table& t, Load32 load) noexcept {
    // One aligned word of the high plane holds the half-words of lanes lane & ~1 and lane | 1.
    const std::uint32_t pair = load(tile + Lut6Storage::low_bytes + 4U * (lane / 2U));
    return decode8(load(tile + 4U * lane), (pair >> (16U * (lane % 2U))) & 0xffffU, t);
}
// The same level words for word 4 g + i of K32 group g, from the storage of the group already read: low = the four
// code words of the group (the 16 bytes at 16 g) and, lut6, high = the two words of its high plane (the 8 bytes at
// low_bytes + 8 g). A schedule in which every lane works on the same group reads the group once this way; the result
// equals decode_tile_word(tile, 4 g + i, ...).
STRIX_ROT_LUT_HD LevelWords decode_group_word(const std::uint32_t* low, const std::uint32_t*, unsigned i, const Lut4Table& t) noexcept {
    return decode8(low[i], t);
}
STRIX_ROT_LUT_HD LevelWords decode_group_word(const std::uint32_t* low, const std::uint32_t* high, unsigned i, const Lut6Table& t) noexcept {
    return decode8(low[i], (high[i / 2U] >> (16U * (i % 2U))) & 0xffffU, t);
}

// The two FP32 steps of the integer identity (see the file comment). Both are explicit fused multiply-adds.
STRIX_ROT_LUT_HD float fold_group(unsigned tier, int group_dot, float tile_sum) noexcept {
    return __builtin_fmaf(tier_value(tier), static_cast<float>(group_dot), tile_sum);
}
STRIX_ROT_LUT_HD float fold_tile(float tile_sum, float row_scale, float activation_scale, float acc) noexcept {
    return __builtin_fmaf(tile_sum, row_scale * activation_scale, acc);
}

// ---------------------------------------------------------------------------------------------------------------------
// Host side: image, activation coding and the reference evaluations (host functions on every backend).

// One packed matrix: n rows of K / 256 tiles and n row scales.
template <unsigned Bits>
struct Image {
    using S = Storage<Bits>;
    Header<Bits> header;
    std::uint32_t rows = 0, columns = 0;
    std::vector<float> row_scale;        // rows
    std::vector<std::uint8_t> tiles;     // rows * S::row_bytes(columns)

    Image() = default;
    Image(const Header<Bits>& h, std::size_t n, std::size_t k) : header(h) {
        if (*h.invalid() != '\0') throw std::invalid_argument(std::string("rot-lut: ") + h.invalid());
        if (n == 0U || n > 0xffffffffU || k > 0xffffffffU || !admits(k))
            throw std::invalid_argument("rot-lut: rows > 0 and K a positive multiple of 256");
        rows = static_cast<std::uint32_t>(n);
        columns = static_cast<std::uint32_t>(k);
        row_scale.assign(n, 0.0F);
        tiles.assign(n * S::row_bytes(k), 0U);
    }
    [[nodiscard]] std::size_t row_bytes() const noexcept { return static_cast<std::size_t>(S::row_bytes(columns)); }
    [[nodiscard]] std::uint8_t* tile(std::size_t row, std::size_t t) noexcept {
        return tiles.data() + row * row_bytes() + t * S::tile_bytes;
    }
    [[nodiscard]] const std::uint8_t* tile(std::size_t row, std::size_t t) const noexcept {
        return tiles.data() + row * row_bytes() + t * S::tile_bytes;
    }
    [[nodiscard]] unsigned code(std::size_t row, std::size_t j) const noexcept {
        return S::code(tile(row, j / kTile), static_cast<unsigned>(j % kTile));
    }
    [[nodiscard]] unsigned tier(std::size_t row, std::size_t j) const noexcept {
        return S::tier(tile(row, j / kTile), static_cast<unsigned>(j % kTile / kGroup));
    }
    // The stored weight in the rotated basis: FP32, (s_row * tier) * level, the product order of the evaluations.
    [[nodiscard]] float value(std::size_t row, std::size_t j) const noexcept {
        return row_scale[row] * tier_value(tier(row, j)) * static_cast<float>(header.level(code(row, j)));
    }
    void dequantise_row(std::size_t row, float* out) const noexcept {
        for (std::size_t j = 0; j < columns; ++j) out[j] = value(row, j);
    }

    // File image: "RLG32v1\0" | header | rows u32 | columns u32 | row scales (FP32 LE) | tiles.
    static constexpr std::array<char, 8> kMagic{'R', 'L', 'G', '3', '2', 'v', '1', '\0'};
    [[nodiscard]] std::vector<std::uint8_t> serialise() const {
        std::vector<std::uint8_t> out(kMagic.size() + S::header_bytes + 8U + row_scale.size() * 4U + tiles.size());
        std::uint8_t* p = out.data();
        for (const char c : kMagic) *p++ = static_cast<std::uint8_t>(c);
        header.write(p);
        p += S::header_bytes;
        const auto put32 = [&p](std::uint32_t v) {
            for (unsigned i = 0; i < 4U; ++i) *p++ = static_cast<std::uint8_t>(v >> (8U * i));
        };
        put32(rows);
        put32(columns);
        for (const float s : row_scale) put32(bit_cast_hd<std::uint32_t>(s));
        for (const std::uint8_t b : tiles) *p++ = b;
        return out;
    }
    // Empty string = parsed; otherwise the reason. Leaves out unchanged on failure.
    static const char* parse(std::span<const std::uint8_t> in, Image& out) {
        const std::size_t fixed = kMagic.size() + S::header_bytes + 8U;
        if (in.size() < fixed) return "short rot-lut image";
        for (std::size_t i = 0; i < kMagic.size(); ++i)
            if (in[i] != static_cast<std::uint8_t>(kMagic[i])) return "not a rot-lut image";
        Header<Bits> h;
        if (const char* why = Header<Bits>::read(in.subspan(kMagic.size()), h); *why != '\0') return why;
        const std::uint8_t* p = in.data() + kMagic.size() + S::header_bytes;
        const auto get32 = [&p] {
            std::uint32_t v = 0;
            for (unsigned i = 0; i < 4U; ++i) v |= std::uint32_t{*p++} << (8U * i);
            return v;
        };
        const std::uint32_t n = get32(), k = get32();
        if (n == 0U || !admits(k)) return "rot-lut image shape not admitted";
        const std::uint64_t payload = std::uint64_t{n} * 4U + std::uint64_t{n} * S::row_bytes(k);
        if (in.size() - fixed != payload) return "rot-lut image size does not match its shape";
        Image image(h, n, k);
        for (auto& s : image.row_scale) {
            s = bit_cast_hd<float>(get32());
            if (!std::isfinite(s)) return "rot-lut row scale not finite";
        }
        for (auto& b : image.tiles) b = *p++;
        out = std::move(image);
        return "";
    }
};
using Lut4Image = Image<4>;
using Lut6Image = Image<6>;

// Signed A8 codes and the scale of one rotated 256-block: the host statement of core::iu4r::quantize_lane8 (same FP32
// operations). A non-finite input gives a NaN scale and zero codes.
inline float pack_activation_block(const float* rotated, std::int8_t* codes) noexcept {
    // The Windows HUGE_VALF macro uses an overflowing conversion under nvcc.
    constexpr float invalid_peak = std::numeric_limits<float>::infinity();
    float peak = 0.0F;
    for (unsigned j = 0; j < kTile; ++j)
        peak = std::fmax(peak, std::isfinite(rotated[j]) ? std::fabs(rotated[j]) : invalid_peak);
    for (unsigned j = 0; j < kTile; ++j) codes[j] = 0;
    if (!std::isfinite(peak)) return std::nanf("");
    const float scale = peak / kActivationCodeMax;
    if (peak == 0.0F) return scale;
    const bool reciprocal_safe = peak >= 0x1p-119F;
    const float inv = reciprocal_safe ? kActivationCodeMax / peak : 0.0F;
    for (unsigned j = 0; j < kTile; ++j) {
        const float code = reciprocal_safe ? rotated[j] * inv : (rotated[j] / peak) * kActivationCodeMax;
        codes[j] = static_cast<std::int8_t>(std::nearbyint(std::fmin(127.0F, std::fmax(-127.0F, code))));
    }
    return scale;
}

// A8 image of already rotated input rows: codes rows x K (natural element order) and scales rows x K / 256.
struct ActivationPack {
    std::size_t rows = 0, columns = 0;
    std::vector<std::int8_t> codes;
    std::vector<float> scales;
};
inline ActivationPack pack_activations(const float* rotated, std::size_t rows, std::size_t k) {
    if (!admits(k)) throw std::invalid_argument("rot-lut: K must be a positive multiple of 256");
    ActivationPack pack{rows, k, std::vector<std::int8_t>(rows * k), std::vector<float>(rows * (k / kTile))};
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t b = 0; b < k / kTile; ++b)
            pack.scales[r * (k / kTile) + b] =
                pack_activation_block(rotated + r * k + b * kTile, pack.codes.data() + r * k + b * kTile);
    return pack;
}

namespace detail {
// The device's signed 4-byte dot (no clamp).
constexpr int dot4(std::uint32_t a, std::uint32_t b) noexcept {
    int sum = 0;
    for (unsigned i = 0; i < 4U; ++i)
        sum += static_cast<int>(static_cast<std::int8_t>(a >> (8U * i))) * static_cast<int>(static_cast<std::int8_t>(b >> (8U * i)));
    return sum;
}
constexpr std::uint32_t load32(const std::uint8_t* p) noexcept {
    return std::uint32_t{p[0]} | (std::uint32_t{p[1]} << 8U) | (std::uint32_t{p[2]} << 16U) | (std::uint32_t{p[3]} << 24U);
}
}  // namespace detail

// Reference of the lane schedule (small M): per tile, lane l decodes its word with decode8 and takes two 4-byte dots
// against the even / odd activation bytes; four lanes make a group. One output, one input row.
template <unsigned Bits>
inline float reference_dot_lanes(const Image<Bits>& w, std::size_t row, const ActivationPack& a, std::size_t input_row) {
    if (a.columns != w.columns) throw std::invalid_argument("rot-lut: activation width");
    const auto table = device_table(w.header);
    const std::size_t blocks = w.columns / kTile;
    float acc = 0.0F;
    for (std::size_t t = 0; t < blocks; ++t) {
        const std::uint8_t* tile = w.tile(row, t);
        const std::int8_t* codes = a.codes.data() + input_row * a.columns + t * kTile;
        float tile_sum = 0.0F;
        for (unsigned g = 0; g < kGroups; ++g) {
            int dot = 0;
            for (unsigned lane = 4U * g; lane < 4U * g + 4U; ++lane) {
                const auto levels = decode_tile_word(tile, lane, table, detail::load32);
                std::uint32_t even = 0, odd = 0;
                for (unsigned i = 0; i < 4U; ++i) {
                    even |= std::uint32_t{static_cast<std::uint8_t>(codes[lane * 8U + 2U * i])} << (8U * i);
                    odd |= std::uint32_t{static_cast<std::uint8_t>(codes[lane * 8U + 2U * i + 1U])} << (8U * i);
                }
                dot += detail::dot4(levels.even, even) + detail::dot4(levels.odd, odd);
            }
            tile_sum = fold_group(Storage<Bits>::tier(tile, g), dot, tile_sum);
        }
        acc = fold_tile(tile_sum, w.row_scale[row], a.scales[input_row * blocks + t], acc);
    }
    return acc;
}

// Reference of the tensor schedule (M = 5 .. 64): a 16 x 16 output tile (input rows m0 .., outputs n0 ..) whose group
// sums are two K16 integer steps, every element through the header's level table. out is 16 x 16 row-major
// (input row, output); elements outside the matrix are left untouched. Any bit width.
template <unsigned Bits>
inline void reference_tile16(const Image<Bits>& w, std::size_t n0, const ActivationPack& a, std::size_t m0, float* out) {
    using S = Storage<Bits>;
    if (a.columns != w.columns) throw std::invalid_argument("rot-lut: activation width");
    const std::size_t blocks = w.columns / kTile;
    for (std::size_t m = m0; m < std::min<std::size_t>(m0 + 16U, a.rows); ++m)
        for (std::size_t n = n0; n < std::min<std::size_t>(n0 + 16U, w.rows); ++n) {
            float acc = 0.0F;
            for (std::size_t t = 0; t < blocks; ++t) {
                const std::uint8_t* tile = w.tile(n, t);
                const std::int8_t* codes = a.codes.data() + m * a.columns + t * kTile;
                float tile_sum = 0.0F;
                for (unsigned g = 0; g < kGroups; ++g) {
                    int sum = 0;
                    for (unsigned step = 0; step < 2U; ++step) {
                        int k16 = 0;
                        for (unsigned j = g * kGroup + step * 16U; j < g * kGroup + step * 16U + 16U; ++j)
                            k16 += w.header.level(S::code(tile, j)) * static_cast<int>(codes[j]);
                        sum += k16;
                    }
                    tile_sum = fold_group(S::tier(tile, g), sum, tile_sum);
                }
                acc = fold_tile(tile_sum, w.row_scale[n], a.scales[m * blocks + t], acc);
            }
            out[(m - m0) * 16U + (n - n0)] = acc;
        }
}

// FP16 weight table of the large-M evaluation: entry t << Bits | code (512 B for lut4, 2 KB for lut6).
template <unsigned Bits>
inline std::array<std::uint16_t, kTiers << Bits> fp16_lut(const Header<Bits>& h) {
    std::array<std::uint16_t, kTiers << Bits> lut{};
    for (unsigned t = 0; t < kTiers; ++t)
        for (unsigned code = 0; code < (1U << Bits); ++code)
            if (!ieee_half::encode_finite(static_cast<float>(h.level(code)) * tier_value(t), lut[(t << Bits) | code]))
                throw std::logic_error("rot-lut: FP16 table entry out of range");
    return lut;
}

// FP16 image of rotated input rows (RNE); throws when a value does not fit FP16.
inline std::vector<std::uint16_t> pack_activations_fp16(const float* rotated, std::size_t rows, std::size_t k) {
    std::vector<std::uint16_t> out(rows * k);
    for (std::size_t i = 0; i < rows * k; ++i)
        if (!ieee_half::encode_finite(rotated[i], out[i])) throw std::range_error("rot-lut: input outside FP16");
    return out;
}

// Reference of the FP16 evaluation with the sum in double (the device sums FP32 inside the tensor instruction in an
// order this contract does not fix, so a device compares to this within a bound, not bitwise).
template <unsigned Bits>
inline double reference_dot_fp16(const Image<Bits>& w, std::size_t row, const std::uint16_t* a16) {
    const auto lut = fp16_lut(w.header);
    double sum = 0.0;
    for (std::size_t j = 0; j < w.columns; ++j)
        sum += static_cast<double>(ieee_half::decode(lut[(w.tier(row, j) << Bits) | w.code(row, j)])) *
               static_cast<double>(ieee_half::decode(a16[j]));
    return sum * static_cast<double>(w.row_scale[row]);
}

}  // namespace strix::weight::rot_lut

#undef STRIX_ROT_LUT_HD
