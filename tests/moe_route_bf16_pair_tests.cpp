// Packed BF16 slot writes of the WMMA down epilogues (strix/moe_route_bf16.hpp, moe_route_bf16_store_pair) and the
// paired merge load (moe_route_bf16_load_pair): the half-wave lane model of the l ^ 1 exchange must store the same BF16
// bits at the same slot columns as the two 16-bit stores per lane it replaces, cover the 32-column group exactly once
// with aligned words, and the ordered merge must read the same values from the packed words.
#include "strix/moe_route_bf16.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
std::uint32_t lcg(std::uint32_t& s) {
    s = s * 1664525U + 1013904223U;
    return s;
}
float widen(std::uint16_t bits) { return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U); }
std::uint16_t round_bf16(float x) { return strix::moe_route_bf16_bits(std::bit_cast<std::uint32_t>(x)); }

constexpr unsigned kGroup = 32U;
// The 16-bit stores: lane l writes column l (low) and column l + 16 (high).
std::array<std::uint16_t, kGroup> scalar_image(const std::array<float, 16>& low, const std::array<float, 16>& high) {
    std::array<std::uint16_t, kGroup> out{};
    for (unsigned l = 0; l < 16U; ++l) {
        out[l] = round_bf16(low[l]);
        out[l + 16U] = round_bf16(high[l]);
    }
    return out;
}
// The pair rule, lane by lane: send, exchange with l ^ 1 (quad_perm [1,0,3,2]), pack, one little-endian word store.
std::array<std::uint16_t, kGroup> pair_image(const std::array<float, 16>& low, const std::array<float, 16>& high,
    std::array<unsigned, kGroup>& writes, bool& aligned) {
    std::array<std::uint16_t, kGroup> out{};
    std::array<std::uint16_t, 16> lo{}, hi{}, send{};
    for (unsigned l = 0; l < 16U; ++l) {
        lo[l] = round_bf16(low[l]);
        hi[l] = round_bf16(high[l]);
        send[l] = strix::moe_route_bf16_pair_send(l, lo[l], hi[l]);
    }
    for (unsigned l = 0; l < 16U; ++l) {
        const std::uint32_t word = strix::moe_route_bf16_pair_word(l, lo[l], hi[l], send[l ^ 1U]);
        const unsigned column = strix::moe_route_bf16_pair_column(l);
        if (column % 2U != 0U || column + 1U >= kGroup) {
            aligned = false;
            continue;
        }
        std::memcpy(&out[column], &word, sizeof(word));  // the device's dword store (little-endian, as gfx11)
        ++writes[column];
        ++writes[column + 1U];
    }
    return out;
}
}  // namespace

int main() {
    std::vector<float> specials{0.0F, -0.0F, 1.0F, -1.0F, 1.00390625F /* BF16 tie, even */, 1.01171875F /* tie, odd */,
        std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(), std::bit_cast<float>(0x7f800001U) /* signalling NaN */,
        std::numeric_limits<float>::denorm_min(), std::numeric_limits<float>::max(), 3.0e38F, -6.5e-39F};

    // 1. Same bits at the same columns, every column written once, aligned words, over random and special dots.
    std::uint32_t seed = 12345U;
    bool same = true, once = true, aligned = true;
    for (unsigned trial = 0; trial < 20000U; ++trial) {
        std::array<float, 16> low{}, high{};
        for (unsigned l = 0; l < 16U; ++l) {
            const auto pick = [&]() -> float {
                const std::uint32_t r = lcg(seed);
                if (r % 7U == 0U) return specials[lcg(seed) % specials.size()];
                return std::bit_cast<float>(lcg(seed));  // any bit pattern, NaNs included
            };
            low[l] = pick();
            high[l] = pick();
        }
        std::array<unsigned, kGroup> writes{};
        const auto ref = scalar_image(low, high);
        const auto got = pair_image(low, high, writes, aligned);
        if (ref != got) same = false;
        for (const unsigned w : writes)
            if (w != 1U) once = false;
    }
    expect(same, "the pair rule stores the 16-bit stores' BF16 bits at the same slot columns");
    expect(once, "the 16 packed words cover the 32-column group exactly once");
    expect(aligned, "every packed word starts at an even column (4-byte aligned with an even group)");

    // 2. One store instruction per half-wave writes 64 contiguous bytes: the lanes' word columns are a permutation of
    // the 16 even columns 0..30.
    std::array<bool, 16> hit{};
    bool permutation = true;
    for (unsigned l = 0; l < 16U; ++l) {
        const unsigned column = strix::moe_route_bf16_pair_column(l);
        if (column % 2U != 0U || column / 2U >= 16U || hit[column / 2U]) permutation = false;
        else hit[column / 2U] = true;
    }
    expect(permutation, "lane word columns are the 16 even columns of the group (one 64-byte row segment)");

    // 3. The paired merge load: element c of an even pair is the low half of the little-endian word.
    bool load_same = true;
    for (unsigned trial = 0; trial < 4096U; ++trial) {
        const std::array<std::uint16_t, 2> pair{static_cast<std::uint16_t>(lcg(seed)), static_cast<std::uint16_t>(lcg(seed))};
        std::uint32_t word = 0U;
        std::memcpy(&word, pair.data(), sizeof(word));
        const float a = std::bit_cast<float>(word << 16U), b = std::bit_cast<float>(word & 0xffff0000U);
        if (std::bit_cast<std::uint32_t>(a) != std::bit_cast<std::uint32_t>(widen(pair[0])) ||
            std::bit_cast<std::uint32_t>(b) != std::bit_cast<std::uint32_t>(widen(pair[1])) ||
            strix::moe_route_bf16_pair_half(word, 0U) != pair[0] || strix::moe_route_bf16_pair_half(word, 1U) != pair[1])
            load_same = false;
    }
    expect(load_same, "the 32-bit pair load widens the same values as two 16-bit loads");

    // 4. The ordered merge over a packed image: out = BF16(fmaf chain over k ascending of w_k * slot_k) reads identical
    // operands from the pair-stored image and the 16-bit-stored image (top_k 8, hidden 64 = two groups per slot).
    constexpr unsigned top_k = 8U, hidden = 64U;
    bool merge_same = true;
    for (unsigned trial = 0; trial < 500U; ++trial) {
        std::vector<std::uint16_t> ref(top_k * hidden), got(top_k * hidden);
        for (unsigned k = 0; k < top_k; ++k)
            for (unsigned g = 0; g < hidden / kGroup; ++g) {
                std::array<float, 16> low{}, high{};
                for (unsigned l = 0; l < 16U; ++l) {
                    low[l] = static_cast<float>(static_cast<int>(lcg(seed) % 20001U) - 10000) * 1.0e-3F;
                    high[l] = static_cast<float>(static_cast<int>(lcg(seed) % 20001U) - 10000) * 1.0e-3F;
                }
                std::array<unsigned, kGroup> writes{};
                bool ok = true;
                const auto r = scalar_image(low, high), p = pair_image(low, high, writes, ok);
                std::memcpy(&ref[k * hidden + g * kGroup], r.data(), sizeof(r));
                std::memcpy(&got[k * hidden + g * kGroup], p.data(), sizeof(p));
            }
        std::array<float, top_k> w{};
        for (auto& x : w) x = static_cast<float>(lcg(seed) % 1000U) * 1.0e-3F;
        for (unsigned p = 0; 2U * p < hidden; ++p) {
            float a0 = 0.0F, b0 = 0.0F, a1 = 0.0F, b1 = 0.0F;
            for (unsigned k = 0; k < top_k; ++k) {
                const std::uint16_t* slot = &ref[k * hidden + 2U * p];
                a0 = std::fma(w[k], widen(slot[0]), a0);
                b0 = std::fma(w[k], widen(slot[1]), b0);
                std::uint32_t word = 0U;
                std::memcpy(&word, &got[k * hidden + 2U * p], sizeof(word));
                a1 = std::fma(w[k], std::bit_cast<float>(word << 16U), a1);
                b1 = std::fma(w[k], std::bit_cast<float>(word & 0xffff0000U), b1);
            }
            if (round_bf16(a0) != round_bf16(a1) || round_bf16(b0) != round_bf16(b1)) merge_same = false;
        }
    }
    expect(merge_same, "the ordered merge of the packed image equals the merge of the 16-bit image");

    // 5. The slot image stays half the FP32 row (the traffic the lever removes).
    expect(strix::moe_route_row_bytes(2048U, 8U, true) * 2U == strix::moe_route_row_bytes(2048U, 8U, false),
        "BF16 slot rows are half the FP32 rows");

    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::puts("moe_route_bf16_pair_tests: ok");
    return 0;
}
