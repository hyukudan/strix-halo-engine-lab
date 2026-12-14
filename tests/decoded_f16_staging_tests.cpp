// Host contract of core/decoded_f16_staging.hpp: the FP16 operand and the FP32 group multiplier of the weight_decode
// row images re-express the image's weights exactly (e4m3_b128: the real product e4m3(q) x s; mxfp4_b32: the row
// sweep's FP32 decode bit for bit), and fits_decoded follows the image block rules.
#include "core/decoded_f16_staging.hpp"
#include "core/f16_tile_gemm_rows.hpp"
#include "core/microscaled_f16_panel.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

namespace df = strix::core::decoded_f16;
namespace sf = strix::weight::scalar_float;
namespace wd = strix::core::weight_decode;

int failures = 0;
void expect(bool ok, const char* what, unsigned a = 0U, unsigned b = 0U) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s (%u, %u)\n", what, a, b);
    }
}

// FP16 has an 11-bit significand, normals down to 2^-14 and subnormals in steps of 2^-24 (portable: no _Float16 on MSVC).
bool exact_fp16(float v) {
    if (v == 0.0F) return true;
    if (!std::isfinite(v) || std::fabs(v) > 65504.0F) return false;
    int e = 0;
    (void)std::frexp(std::fabs(v), &e);  // |v| = m 2^e, m in [0.5, 1)
    const double units = std::ldexp(double(std::fabs(v)), -std::max(e - 11, -24));
    return units == std::floor(units);
}

void e4m3_operands() {
    const float scales[] = {1.0F, 0.0F, -0.0F, 3.0517578125e-05F, 7.3e-3F, 1.2345678e-4F, 0.3333333F, 2.5e-38F,
                            1.0e-41F, 6.0e35F};
    for (unsigned code = 0; code < 256U; ++code) {
        const auto q = static_cast<std::uint8_t>(code);
        const float operand = df::e4m3_operand(q);
        if (sf::e4m3_is_nan(q)) {
            expect(std::isnan(operand), "e4m3 NaN code stages NaN", code);
            continue;
        }
        expect(operand * 256.0F == sf::e4m3(q), "e4m3 operand = value x 2^-8", code);
        expect(std::signbit(operand) == std::signbit(sf::e4m3(q)), "e4m3 operand sign", code);
        expect(exact_fp16(operand), "e4m3 operand exact in FP16", code);
        for (unsigned i = 0; i < sizeof scales / sizeof scales[0]; ++i) {
            const double staged = double(operand) * double(df::e4m3_b128_multiplier(scales[i]));
            expect(staged == double(sf::e4m3(q)) * double(scales[i]), "e4m3 operand x multiplier = e4m3(q) x s", code, i);
        }
    }
    // Multiplier = s x 2^8 exactly below 2^120 (the documented limit).
    expect(std::isinf(df::e4m3_b128_multiplier(std::ldexp(1.0F, 121))), "e4m3 multiplier overflow beyond 2^120");
    expect(df::e4m3_b128_multiplier(std::ldexp(1.5F, 119)) == std::ldexp(1.5F, 127), "e4m3 multiplier at 2^119");
}

void mxfp4_operands() {
    // The device stages e2m1(nibble) as FP16 (microscaled_f16::e2m1_pairs); the multiplier is the E8M0 value.
    for (unsigned nibble = 0; nibble < 16U; ++nibble) {
        const float value = sf::e2m1(static_cast<std::uint8_t>(nibble));
        expect(exact_fp16(value), "e2m1 value exact in FP16", nibble);
        for (unsigned e = 0; e < 255U; ++e) {
            const float m = df::mxfp4_b32_multiplier(static_cast<std::uint8_t>(e));
            const float sweep = value * sf::e8m0(static_cast<std::uint8_t>(e));  // decode_mxfp4_row's FP32 product
            if (std::isinf(sweep))  // e2m1 x 2^(e-127) beyond FP32: the sweep decodes inf, the staged real is out of range too
                expect(std::fabs(double(value) * double(m)) > double(std::numeric_limits<float>::max()),
                       "mxfp4 overflow edge", nibble, e);
            else
                expect(double(value) * double(m) == double(sweep), "mxfp4 operand x multiplier = FP32 decode", nibble, e);
        }
    }
    expect(std::isnan(df::mxfp4_b32_multiplier(0xFFU)), "E8M0 0xff multiplier is NaN");
}

void limits() {
    expect(df::fits_decoded(wd::Format::e4m3_b128, 4096U, 128U), "e4m3 4096 inputs fit");
    expect(!df::fits_decoded(wd::Format::e4m3_b128, 4064U, 128U), "e4m3 needs whole 128 blocks");
    expect(df::fits_decoded(wd::Format::mxfp4_b32, 2048U, 8192U), "mxfp4 2048 inputs fit");
    expect(df::fits_decoded(wd::Format::mxfp4_b32, 2080U, 1U), "mxfp4 whole 32 blocks fit");
    expect(!df::fits_decoded(wd::Format::mxfp4_b32, 2050U, 1U), "mxfp4 needs whole 32 blocks");
    expect(!df::fits_decoded(wd::Format::bf16, 4096U, 1U), "bf16 has no decoded staging");
    expect(!df::fits_decoded(wd::Format::mxfp4_b32, 0U, 1U), "zero inputs refused");
    expect(!df::fits_decoded(wd::Format::e4m3_b128, 1U << 17U, 1U << 13U), "rows x inputs x 4 < 2^32");
    static_assert(!df::use_decoded_tile(false, 128U) && !df::use_decoded_tile(true, 16U) && df::use_decoded_tile(true, 17U));
    static_assert(df::use_decoded_tile(true, 65535U * 128U) && !df::use_decoded_tile(true, 65535U * 128U + 1U));
    static_assert(df::kStaged<wd::Format::e4m3_b128> && df::kStaged<wd::Format::mxfp4_b32>);
    static_assert(!df::kStaged<wd::Format::q8_0>);
    static_assert(df::Block<wd::Format::e4m3_b128>::bytes * 32U == wd::row_bytes(wd::Format::e4m3_b128, 4096U));
    static_assert(df::Block<wd::Format::mxfp4_b32>::bytes * 64U == wd::row_bytes(wd::Format::mxfp4_b32, 2048U));
}

void panel_operands() {
    namespace panel = strix::core::microscaled_f16::panel;
    // The high nibble is element 2j. Exercise each packed byte in every position.
    for (unsigned b = 0; b < 256; ++b) {
        const unsigned exponent = (b >> 3U) & 15U, m = b & 7U;
        const float v = exponent == 0 ? std::ldexp(float(m), -9) : std::ldexp(float(8U + m), int(exponent) - 10);
        const float ref = b & 128U ? -v : v;
        const std::uint16_t bits = panel::raw_e4m3_bits(b);
        const float a = (bits & 32767U) ? std::ldexp(float(1024U + (bits & 1023U)), int((bits >> 10U) & 31U) - 25) : 0;
        const float got = bits & 32768U ? -a : a;
        expect(std::bit_cast<unsigned>(ref) == std::bit_cast<unsigned>(got), "raw signed E4M3", b);
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned word = panel::high_first(b << (8U * j));
            expect(word == (((b >> 4) | ((b & 15U) << 4U)) << (8U * j)), "nibble order", b, j);
        }
        for (unsigned c = 0; c < 16; ++c)
            expect(exact_fp16(got * sf::e2m1(static_cast<std::uint8_t>(c))), "full FP16 product", b, c);
    }
    using strix::core::f16_tile_gemm::panel::lds_offset;
    for (unsigned half = 0; half < 2; ++half) {
        unsigned banks = 0;
        for (unsigned row = 0; row < 256; ++row) {
            const unsigned off = lds_offset<true>(row, half);
            expect(off / 16 == row && off % 8 == 0 && off != lds_offset<true>(row, 1 - half), "LDS row", row, half);
            const unsigned bank = (off / 8) % 8;
            banks |= 1U << bank;
            if (row % 8 == 7) {
                expect(banks == 255, "LDS bank groups", row, half);
                banks = 0;
            }
        }
    }
}

void grouped_raster() {
    using Raster = strix::core::f16_tile_gemm::rows::GroupedRaster;
    for (unsigned rows : {1U, 1797U, 4096U, 4097U, 8192U, 149224U})
        for (unsigned bm : {128U, 256U})
            for (unsigned cols : {1U, 2U, 3U, 4U, 8U, 24U, 48U, 128U})
                for (bool grouped : {false, true}) {
                    const unsigned blocks = (rows + bm - 1) / bm;
                    const auto grid = Raster::grid(blocks, cols, grouped && rows > 4096);
                    std::vector<unsigned> counts(blocks * cols);
                    for (unsigned y = 0; y < grid.y; ++y)
                        for (unsigned x = 0; x < grid.x; ++x) {
                            const unsigned m = grid.y == 1 ? x % blocks : Raster::row(x, y);
                            const unsigned n = grid.y == 1 ? x / blocks : Raster::col(x);
                            expect(n < cols, "raster column", n, cols);
                            if (m < blocks && n < cols) ++counts[m * cols + n];
                        }
                    expect(std::all_of(counts.begin(), counts.end(), [](unsigned n) { return n == 1; }),
                           "exactly one CTA per output tile", blocks, cols);
                }
}

}  // namespace

int main() {
    grouped_raster();
    panel_operands();
    e4m3_operands();
    mxfp4_operands();
    limits();
    if (failures != 0) {
        std::fprintf(stderr, "decoded_f16_staging: %d failures\n", failures);
        return 1;
    }
    std::printf("decoded_f16_staging: PASS\n");
    return 0;
}
