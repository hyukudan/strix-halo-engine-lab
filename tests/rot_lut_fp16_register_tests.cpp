// Host tests: strix/weight/formats/rot_lut_fp16_register.hpp. The FP16 weight operand of rot-lut4-g32-v1 /
// rot-lut6-g32-v1 formed in registers (byte-select decode, FP32 product by the tier, RNE to FP16) against the
// (tier, code) FP16 table the no-model kernel reads from LDS (weight::rot_lut::fp16_lut): every entry of both widths
// (16 x 16 = 256 and 16 x 64 = 1,024), at every element position of a stored word, for the default table, boundary
// tables and random tables; then whole random tiles in the table kernel's read order (16 K16 fragments per tile), and
// negative controls that a wrong rounding, a wrong tier or a wrong element order must fail.
#include "strix/weight/formats/rot_lut_fp16_register.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <random>
#include <set>
#include <vector>

namespace {

namespace rl = strix::weight::rot_lut;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

std::uint16_t half_of(const rl::Fp16Word8& word, unsigned j) {
    return static_cast<std::uint16_t>(word.w[j / 2U] >> (16U * (j % 2U)));
}

// A header with a random strictly increasing table in [1, 127].
template <unsigned Bits>
rl::Header<Bits> random_header(std::mt19937& rng) {
    std::array<int, 127> pool{};
    for (int i = 0; i < 127; ++i) pool[static_cast<std::size_t>(i)] = i + 1;
    std::shuffle(pool.begin(), pool.end(), rng);
    std::sort(pool.begin(), pool.begin() + rl::Storage<Bits>::levels);
    rl::Header<Bits> h;
    for (unsigned i = 0; i < rl::Storage<Bits>::levels; ++i) h.table[i] = static_cast<std::int8_t>(pool[i]);
    return h;
}
template <unsigned Bits>
std::vector<rl::Header<Bits>> headers(std::mt19937& rng) {
    using S = rl::Storage<Bits>;
    std::vector<rl::Header<Bits>> out;
    rl::Header<Bits> low, high, spread;
    for (unsigned i = 0; i < S::levels; ++i) {
        low.table[i] = static_cast<std::int8_t>(1U + i);                                   // 1 .. levels
        high.table[i] = static_cast<std::int8_t>(128U - S::levels + i);                    // .. 127
        spread.table[i] = static_cast<std::int8_t>(1U + i * (126U / (S::levels - 1U)));     // 1 .. 127 (lut4) / 125 (lut6)
    }
    out.push_back(low);
    out.push_back(high);
    out.push_back(spread);
    if constexpr (Bits == 4U) {
        rl::Lut4Header plan_default;
        plan_default.table = rl::kDefaultLut4Table;
        out.push_back(plan_default);
    }
    for (unsigned i = 0; i < 64U; ++i) out.push_back(random_header<Bits>(rng));
    for (const auto& h : out) check(*h.invalid() == '\0', "test header is valid");
    return out;
}

// The decode of one stored word: low = the code nibbles, high = the 16 high code bits (lut6; element j at bits 2 j).
rl::LevelWords decode_word(std::uint32_t low, std::uint32_t, const rl::Lut4Table& table) { return rl::decode8(low, table); }
rl::LevelWords decode_word(std::uint32_t low, std::uint32_t high, const rl::Lut6Table& table) {
    return rl::decode8(low, high & 0xffffU, table);
}
template <unsigned Bits>
unsigned word_code(std::uint32_t low, std::uint32_t high, unsigned j) {
    const unsigned nibble = (low >> (4U * j)) & 15U;
    if constexpr (Bits == 4U) return nibble;
    else return nibble | (((high >> (2U * j)) & 3U) << 4U);
}

// Every (tier, code) entry at every element position, the other seven elements of the word random.
template <unsigned Bits>
void every_entry(std::mt19937& rng) {
    constexpr unsigned kCodes = 1U << Bits, kEntries = rl::kTiers << Bits;
    static_assert(kEntries == (Bits == 4U ? 256U : 1024U));
    std::size_t compared = 0, mismatched = 0;
    for (const auto& header : headers<Bits>(rng)) {
        const auto lut = rl::fp16_lut(header);
        const auto table = rl::device_table(header);
        std::set<unsigned> seen;
        for (unsigned t = 0; t < rl::kTiers; ++t)
            for (unsigned code = 0; code < kCodes; ++code)
                for (unsigned j = 0; j < 8U; ++j) {
                    std::uint32_t low = static_cast<std::uint32_t>(rng()), high = static_cast<std::uint32_t>(rng()) & 0xffffU;
                    low = (low & ~(15U << (4U * j))) | ((code & 15U) << (4U * j));
                    high = (high & ~(3U << (2U * j))) | (((code >> 4U) & 3U) << (2U * j));
                    const auto word = rl::fp16_word8(decode_word(low, high, table), rl::tier_value(t));
                    for (unsigned k = 0; k < 8U; ++k) {
                        const unsigned entry = (t << Bits) | word_code<Bits>(low, high, k);
                        ++compared;
                        if (half_of(word, k) != lut[entry]) ++mismatched;
                        if (k == j) seen.insert(entry);
                    }
                    // The scalar statement of one entry (what fp16_word8 applies per byte).
                    if (rl::fp16_weight_bits(header.level(code), rl::tier_value(t)) != lut[(t << Bits) | code]) ++mismatched;
                }
        check(seen.size() == kEntries, "every (tier, code) entry of the table was the probed element");
    }
    check(mismatched == 0U, Bits == 4U ? "lut4: register FP16 operand == LDS table, all 256 entries"
                                       : "lut6: register FP16 operand == LDS table, all 1,024 entries");
    std::printf("rot-lut%u fp16 register: %u entries x 8 positions per table, %zu halves compared, %zu mismatched\n", Bits,
                kEntries, compared, mismatched);
}

// Whole tiles in the table kernel's order: fragment (step) = 16 values of ascending K, each one table read at
// tier(step / 2) << Bits | code (core::rot_lut_g32::f16_fragment), against the register form of the same K32 group.
template <unsigned Bits>
void whole_tiles(std::mt19937& rng) {
    using S = rl::Storage<Bits>;
    std::size_t mismatched = 0;
    for (unsigned round = 0; round < 32U; ++round) {
        const auto header = random_header<Bits>(rng);
        const auto lut = rl::fp16_lut(header);
        const auto table = rl::device_table(header);
        std::array<std::uint8_t, S::tile_bytes> tile{};
        for (auto& b : tile) b = static_cast<std::uint8_t>(rng());
        const auto load = [&tile](unsigned offset) { return rl::detail::load32(tile.data() + offset); };
        for (unsigned step = 0; step < 16U; ++step) {
            const unsigned g = step / 2U, tier = S::tier(tile.data(), g);
            // The group's storage as a grouped tile holds it: four low words and (lut6) two words of the high plane.
            const std::uint32_t low[4] = {load(16U * g), load(16U * g + 4U), load(16U * g + 8U), load(16U * g + 12U)};
            std::uint32_t high[2] = {0U, 0U};
            if constexpr (Bits == 6U) {
                high[0] = load(S::low_bytes + 8U * g);
                high[1] = load(S::low_bytes + 8U * g + 4U);
            }
            for (unsigned half = 0; half < 2U; ++half) {
                const unsigned i = 2U * (step % 2U) + half;  // word of the group
                const auto word = rl::fp16_group_word(low, high, i, tier, table);
                for (unsigned k = 0; k < 8U; ++k) {
                    const unsigned element = 32U * g + 8U * i + k;
                    const std::uint16_t want = lut[(tier << Bits) | S::code(tile.data(), element)];
                    if (half_of(word, k) != want) ++mismatched;
                }
            }
        }
    }
    check(mismatched == 0U, "whole tiles: register fragments == table fragments");
}

// The target's own conversion where the host compiler has one (IEEE RNE, the device's convert instruction).
template <unsigned Bits>
void native_half(std::mt19937& rng) {
#if defined(__FLT16_MANT_DIG__) && !defined(_MSC_VER)
    std::size_t mismatched = 0;
    for (const auto& header : headers<Bits>(rng)) {
        const auto lut = rl::fp16_lut(header);
        for (unsigned t = 0; t < rl::kTiers; ++t)
            for (unsigned code = 0; code < (1U << Bits); ++code) {
                const volatile float product = static_cast<float>(header.level(code)) * rl::tier_value(t);
                const _Float16 h = static_cast<_Float16>(product);
                if (__builtin_bit_cast(std::uint16_t, h) != lut[(t << Bits) | code]) ++mismatched;
            }
    }
    check(mismatched == 0U, "compiler FP32 -> FP16 conversion == table rounding");
#else
    (void)rng;
#endif
}

// Deliberately wrong reconstructions must be caught by the same comparison.
void negative_controls() {
    rl::Lut4Header header;
    header.table = rl::kDefaultLut4Table;
    const auto lut = rl::fp16_lut(header);
    const auto table = rl::device_table(header);
    std::size_t truncated = 0, wrong_tier = 0, swapped = 0;
    for (unsigned t = 0; t < rl::kTiers; ++t)
        for (unsigned code = 0; code < 16U; ++code) {
            const float value = static_cast<float>(header.level(code)) * rl::tier_value(t);
            // Round toward zero: the RNE result, minus one when it rounded away from zero.
            std::uint16_t rne = 0;
            (void)strix::weight::ieee_half::encode_finite(value, rne);
            const float back = strix::weight::ieee_half::decode(rne);
            const std::uint16_t toward_zero = (back < 0.0F ? -back : back) > (value < 0.0F ? -value : value)
                ? static_cast<std::uint16_t>(rne - 1U) : rne;
            if (toward_zero != lut[(t << 4U) | code]) ++truncated;
            if (rl::fp16_weight_bits(header.level(code), rl::tier_value((t + 1U) & 15U)) != lut[(t << 4U) | code]) ++wrong_tier;
        }
    // Even / odd planes exchanged: element 2 i takes the level of element 2 i + 1.
    const std::uint32_t word = 0x76543210U;
    const auto levels = rl::decode8(word, table);
    const auto wrong = rl::fp16_word8(rl::LevelWords{levels.odd, levels.even}, rl::tier_value(0U));
    for (unsigned k = 0; k < 8U; ++k)
        if (half_of(wrong, k) != lut[(word >> (4U * k)) & 15U]) ++swapped;
    check(truncated != 0U, "negative control: truncation differs from the table somewhere");
    check(wrong_tier == 256U, "negative control: a wrong tier differs on every entry");
    check(swapped == 8U, "negative control: exchanged element order differs on every element");
}

}  // namespace

int main() {
    std::mt19937 rng(20261213U);
    every_entry<4>(rng);
    every_entry<6>(rng);
    whole_tiles<4>(rng);
    whole_tiles<6>(rng);
    native_half<4>(rng);
    native_half<6>(rng);
    negative_controls();
    if (failures == 0) std::printf("rot_lut_fp16_register_tests: all passed\n");
    return failures == 0 ? 0 : 1;
}
