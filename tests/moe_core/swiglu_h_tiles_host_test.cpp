// Host checks of moe_core/swiglu_h_tiles.hpp, the rules of the f16x gate/up SwiGLU epilogue
// (moe_core/hip_moe_f16x_project_body.inc) and of the DA16 image writer (moe_core/hip_moe_da16_image_writer.inc).
//
// 1. max |h| (EXACT): the LDS table (one word per column group and row, combined by unsigned max, then one global
//    atomicMax per row and tile) publishes the same word as one global atomicMax per group, for every arrival order,
//    including zeros, subnormals, infinities and NaN partials. Negative control: an FP32 fmax combine differs.
// 2. f16_scale_exponent equals the HIP f16_exponent rule (frexpf, clamp to [-120, 120]) on every exponent boundary and
//    on random bit patterns.
// 3. FP16 h (FAST): FP16 of h * 2^e_t per 128-column tile, restored and rounded at the row scale, equals the direct
//    FP16 of h * 2^e_row wherever the direct word is a normal FP16, and is within one subnormal step below it, on
//    serving shapes (I = 512, four tiles). Negative control: dropping the tile exponent fails the check.
#include "moe_core/swiglu_h_tiles.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace {

namespace sh = strix::moe_core::swiglu_h;

int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

std::uint32_t bits(float v) { return std::bit_cast<std::uint32_t>(v); }
float from_bits(std::uint32_t b) { return std::bit_cast<float>(b); }

// IEEE binary16 round to nearest even (the device's static_cast<_Float16>).
std::uint16_t f32_to_f16(float f) {
    const std::uint32_t x = bits(f);
    const std::uint32_t sign = (x >> 16U) & 0x8000U;
    const std::uint32_t ax = x & 0x7fffffffU;
    if (ax > 0x7f800000U) return static_cast<std::uint16_t>(sign | 0x7e00U);
    if (ax >= 0x477ff000U) return static_cast<std::uint16_t>(sign | 0x7c00U);  // >= 65520: infinity
    const int e = static_cast<int>(ax >> 23U);
    if (e < 102) return static_cast<std::uint16_t>(sign);  // < 2^-25: zero
    const std::uint32_t m = (ax & 0x7fffffU) | 0x800000U;
    const unsigned shift = e >= 113 ? 13U : static_cast<unsigned>(126 - e);
    std::uint32_t q = m >> shift;
    const std::uint32_t rem = m & ((1U << shift) - 1U), half = 1U << (shift - 1U);
    if (rem > half || (rem == half && (q & 1U) != 0U)) ++q;
    const std::uint32_t h = e >= 113 ? (static_cast<std::uint32_t>(e - 113) << 10U) + q : q;
    return static_cast<std::uint16_t>(sign | h);
}

float f16_to_f32(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16U;
    const std::uint32_t e = (h >> 10U) & 31U, m = h & 1023U;
    if (e == 31U) return from_bits(sign | 0x7f800000U | (m << 13U));
    if (e != 0U) return from_bits(sign | ((e + 112U) << 23U) | (m << 13U));
    const float v = static_cast<float>(m) * 0x1p-24F;  // exact
    return sign != 0U ? -v : v;
}

// The HIP f16_exponent (src/hip_moe_q4k_a8_known_rows.hip), on the host.
int f16_exponent_reference(float peak) {
    if (!(peak > 0.0F) || !std::isfinite(peak)) return 0;
    int e = 0;
    (void)std::frexp(peak, &e);
    return std::min(120, std::max(-120, 14 - e));
}

// One 16-lane group of the body: the xor butterfly fmaxf over |h| (strides 8, 4, 2, 1), lane 0's word.
std::uint32_t group_word(const float* h) {
    float m[16];
    for (unsigned i = 0; i < 16U; ++i) m[i] = std::fabs(h[i]);
    for (unsigned stride = 8U; stride != 0U; stride /= 2U) {
        float next[16];
        for (unsigned i = 0; i < 16U; ++i) next[i] = std::fmax(m[i], m[i ^ stride]);
        std::copy(next, next + 16, m);
    }
    return bits(m[0]);
}

float special(std::mt19937& rng) {
    switch (rng() % 12U) {
    case 0: return 0.0F;
    case 1: return -0.0F;
    case 2: return from_bits(static_cast<std::uint32_t>(rng()) & 0x007fffffU);  // subnormal
    case 3: return std::numeric_limits<float>::infinity();
    case 4: return -std::numeric_limits<float>::infinity();
    case 5: return std::numeric_limits<float>::quiet_NaN();
    default: {
        std::normal_distribution<float> n(0.0F, 1.0F);
        return n(rng) * std::ldexp(1.0F, static_cast<int>(rng() % 40U) - 20);
    }
    }
}

// Part A on one tile shape: Batch rows, Groups column groups of 16 per tile, Tiles tiles of one batch.
template<unsigned Groups, unsigned Batch>
void check_max_table(unsigned tiles, std::mt19937& rng, bool specials) {
    using Table = sh::MaxPartials<Groups, Batch>;
    static_assert(Table::words == Groups * Batch);
    // index() is a bijection onto [0, words).
    std::vector<int> hit(Table::words, 0);
    for (unsigned g = 0; g < Groups; ++g)
        for (unsigned a = 0; a < Batch; ++a) ++hit[Table::index(g, a)];
    expect(std::all_of(hit.begin(), hit.end(), [](int n) { return n == 1; }), "max table index is a bijection");

    std::normal_distribution<float> n(0.0F, 1.0F);
    for (unsigned trial = 0; trial < 40U; ++trial) {
        const unsigned count = 1U + static_cast<unsigned>(rng() % Batch);
        const unsigned columns = tiles * Groups * 16U;
        std::vector<float> h(static_cast<std::size_t>(count) * columns);
        for (auto& v : h) v = specials && rng() % 8U == 0U ? special(rng) : n(rng) * std::ldexp(1.0F, static_cast<int>(rng() % 16U) - 8);
        std::vector<std::uint32_t> initial(count);
        for (auto& w : initial) w = rng() % 4U == 0U ? (static_cast<std::uint32_t>(rng()) & 0x7fffffffU) : 0U;
        // Per group partial words of every (tile, group, row).
        const auto word_of = [&](unsigned tile, unsigned g, unsigned a) {
            return group_word(&h[static_cast<std::size_t>(a) * columns + (tile * Groups + g) * 16U]);
        };
        // Base: one global atomicMax per (tile, group, row), in a random arrival order.
        std::vector<unsigned> order(tiles * Groups * count);
        for (unsigned k = 0; k < order.size(); ++k) order[k] = k;
        std::shuffle(order.begin(), order.end(), rng);
        std::vector<std::uint32_t> base = initial;
        for (const unsigned k : order) {
            const unsigned a = k % count, g = (k / count) % Groups, tile = k / (count * Groups);
            base[a] = sh::max_word(base[a], word_of(tile, g, a));
        }
        // LDS table: per tile, plain stores into the table, then one atomicMax per row; tiles in a random order.
        std::vector<unsigned> tile_order(tiles);
        for (unsigned k = 0; k < tiles; ++k) tile_order[k] = k;
        std::shuffle(tile_order.begin(), tile_order.end(), rng);
        std::vector<std::uint32_t> lds = initial;
        std::vector<std::uint32_t> table(Table::words, 0xdeadbeefU);  // stale stage bytes: never read for a live row
        for (const unsigned tile : tile_order) {
            for (unsigned g = 0; g < Groups; ++g)
                for (unsigned a = 0; a < count; ++a) table[Table::index(g, a)] = word_of(tile, g, a);
            for (unsigned a = 0; a < count; ++a) {
                lds[a] = sh::max_word(lds[a], Table::reduce(table.data(), a));
            }
        }
        expect(lds == base, "LDS max table publishes the per-group atomicMax word");
        if (specials && trial == 0U) {
            // Force a NaN partial in one group of row 0 next to finite ones: the FP32 combine must differ.
            std::vector<std::uint32_t> t2(Table::words, 0U);
            t2[Table::index(0U, 0U)] = bits(1.0F);
            t2[Table::index(Groups - 1U, 0U)] = 0x7fc00000U;
            float f = 0.0F;
            for (unsigned g = 0; g < Groups; ++g) f = std::fmax(f, from_bits(t2[Table::index(g, 0U)]));
            expect(Table::reduce(t2.data(), 0U) == 0x7fc00000U && bits(f) != 0x7fc00000U,
                "negative control: an FP32 fmax combine loses the NaN word");
        }
    }
}

void check_exponent_rule(std::mt19937& rng) {
    unsigned mismatches = 0;
    const auto probe = [&](std::uint32_t b) {
        const float f = from_bits(b);
        if (sh::f16_scale_exponent(b) != f16_exponent_reference(f)) ++mismatches;
    };
    for (std::uint32_t e = 0; e < 256U; ++e)
        for (const std::uint32_t m : {0U, 1U, 2U, 0x3fffffU, 0x400000U, 0x7ffffeU, 0x7fffffU})
            for (const std::uint32_t s : {0U, 0x80000000U}) probe(s | (e << 23U) | m);
    for (unsigned top = 0; top < 23U; ++top) probe(1U << top);
    for (unsigned k = 0; k < 4000000U; ++k) probe(static_cast<std::uint32_t>(rng()));
    expect(mismatches == 0U, "f16_scale_exponent equals the frexpf rule");
    expect(sh::pow2(-120) == std::ldexp(1.0F, -120) && sh::pow2(120) == std::ldexp(1.0F, 120) && sh::pow2(0) == 1.0F,
        "pow2 builds 2^e");
}

void check_f16_conversion() {
    unsigned bad = 0;
    for (std::uint32_t h = 0; h < 0x10000U; ++h) {
        const auto v = static_cast<std::uint16_t>(h);
        const std::uint32_t e = (h >> 10U) & 31U;
        if (e == 31U && (h & 1023U) != 0U) continue;  // NaN payloads
        if (f32_to_f16(f16_to_f32(v)) != v) ++bad;
        // The midpoint to the next magnitude rounds to the even one.
        if ((h & 0x7fffU) < 0x7bffU) {
            const auto next = static_cast<std::uint16_t>(h + 1U);
            const double mid = (static_cast<double>(f16_to_f32(v)) + static_cast<double>(f16_to_f32(next))) / 2.0;
            const auto r = f32_to_f16(static_cast<float>(mid));
            if (r != ((h & 1U) == 0U ? v : next)) ++bad;
        }
    }
    expect(bad == 0U, "host binary16 conversion round trips and ties to even");
}

struct H16Stats { unsigned long long words = 0, normal_mismatch = 0, subnormal_mismatch = 0, over_one_step = 0, overflow = 0; };

// One (row, slot) of I = outputs columns in tiles of tile_outputs: the image words of the EXACT writer (FP32 h) and of
// the FP16 h form. drop_tile_exponent: negative control (FP16 of the unscaled h).
void h16_row(const std::vector<float>& h, unsigned tile_outputs, bool drop_tile_exponent, H16Stats& st) {
    const auto outputs = static_cast<unsigned>(h.size());
    std::uint32_t row_word = 0;
    std::vector<std::uint32_t> tile_word(outputs / tile_outputs, 0U);
    for (unsigned c = 0; c < outputs; ++c) {
        row_word = sh::max_word(row_word, bits(std::fabs(h[c])));
        tile_word[c / tile_outputs] = sh::max_word(tile_word[c / tile_outputs], bits(std::fabs(h[c])));
    }
    const int e_row = sh::f16_scale_exponent(row_word);
    for (unsigned t = 0; t < tile_word.size(); ++t)
        if (tile_word[t] != 0U) expect(sh::f16_scale_exponent(tile_word[t]) >= e_row, "tile exponent >= row exponent");
    const float scale = sh::pow2(e_row);
    for (unsigned c = 0; c < outputs; ++c) {
        const int e_t = drop_tile_exponent ? 0 : sh::f16_scale_exponent(tile_word[c / tile_outputs]);
        const std::uint16_t direct = f32_to_f16(h[c] * scale);                       // EXACT image word
        const std::uint16_t stored = f32_to_f16(h[c] * sh::pow2(e_t));              // gate/up FP16 h
        if ((stored & 0x7c00U) == 0x7c00U) ++st.overflow;
        const std::uint16_t image = f32_to_f16((f16_to_f32(stored) * sh::pow2(-e_t)) * scale);  // writer
        ++st.words;
        if (image == direct) continue;
        const bool normal = (direct & 0x7c00U) != 0U;
        (normal ? st.normal_mismatch : st.subnormal_mismatch) += 1U;
        const int steps = std::abs(static_cast<int>(image & 0x7fffU) - static_cast<int>(direct & 0x7fffU));
        if (steps > 1 || ((image ^ direct) & 0x8000U) != 0U) ++st.over_one_step;
    }
}

std::vector<float> serving_row(std::mt19937& rng, unsigned outputs, unsigned tile_outputs) {
    // SwiGLU-like magnitudes: g, u normal; per tile a different spread (1e-6 .. 1e3), some zero columns and tiny tails.
    std::normal_distribution<float> n(0.0F, 1.0F);
    std::vector<float> h(outputs);
    for (unsigned t = 0; t < outputs / tile_outputs; ++t) {
        const float spread = std::ldexp(1.0F, static_cast<int>(rng() % 30U) - 20);
        for (unsigned c = t * tile_outputs; c < (t + 1U) * tile_outputs; ++c) {
            const float g = n(rng) * 3.0F, u = n(rng);
            float v = (g / (1.0F + std::exp(-g))) * u * spread;
            const unsigned pick = static_cast<unsigned>(rng() % 64U);
            if (pick == 0U) v = 0.0F;
            else if (pick == 1U) v *= 0x1p-30F;  // deep tail: below the FP16 normal range at the row scale
            h[c] = v;
        }
    }
    return h;
}

void check_h16(std::mt19937& rng) {
    constexpr unsigned outputs = 512U, tile_outputs = 128U;  // Qwen4 I = 512; tunes 80 / 82: 128 h columns per tile
    expect(sh::h16_fits(outputs, tile_outputs), "FP16 h fits the FP32 h rows at I = 512");
    // The FP16 words take FP32 words [0, outputs/2), the exponents follow and stay inside the slot's 2 * outputs words.
    expect(sh::h16_exponent_word(outputs, 0U) == outputs / 2U &&
        sh::h16_exponent_word(outputs, outputs / tile_outputs - 1U) < 2U * outputs, "FP16 h layout");
    expect(!sh::h16_fits(500U, 128U) && !sh::h16_fits(512U, 0U), "FP16 h refuses a partial tile");
    H16Stats st;
    for (unsigned row = 0; row < 20000U; ++row) h16_row(serving_row(rng, outputs, tile_outputs), tile_outputs, false, st);
    std::printf("FP16 h: %llu words, %llu normal mismatches, %llu subnormal mismatches (<= 1 step: %s), %llu overflows\n",
        st.words, st.normal_mismatch, st.subnormal_mismatch, st.over_one_step == 0U ? "yes" : "no", st.overflow);
    expect(st.normal_mismatch == 0U, "FP16 h image equals the EXACT image on every normal FP16 word");
    expect(st.over_one_step == 0U, "FP16 h image is within one subnormal step");
    expect(st.overflow == 0U, "tile-scaled FP16 h never overflows");
    expect(st.subnormal_mismatch > 0U, "the deep-tail columns reach the double-rounding range (fixture is sensitive)");
    // Negative control: without the tile exponent the check must fail (overflow or lost precision on normal words).
    H16Stats neg;
    for (unsigned row = 0; row < 2000U; ++row) h16_row(serving_row(rng, outputs, tile_outputs), tile_outputs, true, neg);
    expect(neg.normal_mismatch > 0U || neg.overflow > 0U, "negative control: dropping the tile exponent is detected");
}

}  // namespace

int main() {
    std::mt19937 rng(0x5a1f16U);
    check_max_table<8U, 128U>(4U, rng, true);   // tune 82: 128 rows, 8 groups, I = 512 -> 4 tiles
    check_max_table<8U, 64U>(4U, rng, true);    // tune 80
    check_max_table<4U, 256U>(8U, rng, false);  // core2 wide form: 256 rows, 128 columns
    check_exponent_rule(rng);
    check_f16_conversion();
    check_h16(rng);
    if (failures != 0) {
        std::fprintf(stderr, "swiglu_h_tiles_host_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("swiglu_h_tiles_host_test: ok\n");
    return 0;
}
