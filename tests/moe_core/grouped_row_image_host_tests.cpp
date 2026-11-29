// Host contract of the MXFP4 row-image operand (core/mxfp4_rows_operand.hpp) and of the row maps of the grouped row-image
// expert GEMM (moe_core/grouped_row_image.hpp):
//   1. every (scale byte, code byte) pair: the operand's BF16 word is the BF16 encode of the row sweep's FP32 weight
//      e2m1(code) x e8m0(scale), and equals that weight exactly (NaN stays NaN);
//   2. tiles read from a row image packed by pack_mxfp4_row_blocks decode to decode_mxfp4_row of the split planes;
//   3. gather / scatter row maps of a hand-built expert-major plan, and the shape admission.
#include "core/mxfp4_rows_operand.hpp"
#include "moe_core/grouped_row_image.hpp"
#include "strix/weight/formats/microscaled.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <vector>

namespace {

namespace sf = strix::weight::scalar_float;
using strix::core::Mxfp4RowsOperand;
namespace gri = strix::moe_core::grouped_row_image;

int failures = 0;
void expect(bool ok, const char* what, unsigned a = 0, unsigned b = 0) {
    if (ok) return;
    ++failures;
    if (failures < 20) std::printf("FAIL %s (%u, %u)\n", what, a, b);
}

float bf16_value(std::uint32_t half) { return sf::u2f(half << 16U); }

void exhaustive_words() {
    // One 32-column row: block 0 holds the scale under test; the tile k = 0 reads code bytes 0..7.
    std::vector<std::uint8_t> row(17U, 0U);
    const Mxfp4RowsOperand op{row.data(), 17U};
    unsigned checked = 0;
    for (unsigned scale = 0; scale < 256U; ++scale) {
        for (unsigned code = 0; code < 256U; ++code) {
            row[0] = static_cast<std::uint8_t>(scale);
            for (unsigned i = 1; i < 17U; ++i) row[i] = static_cast<std::uint8_t>(code);
            const auto tile = op.load_tile16(0U, 0U);
            std::uint32_t words[8];
            op.decode_bf16(tile, words);
            for (unsigned p = 0; p < 8U; ++p) {
                for (unsigned h = 0; h < 2U; ++h) {
                    const std::uint32_t got = (words[p] >> (16U * h)) & 0xFFFFU;
                    const auto nibble = static_cast<std::uint8_t>(h == 0U ? code & 0x0FU : code >> 4U);
                    const float sweep = sf::e2m1(nibble) * sf::e8m0(static_cast<std::uint8_t>(scale));
                    if (std::isnan(sweep)) {
                        expect(std::isnan(bf16_value(got)), "nan stays nan", scale, code);
                    } else {
                        expect(got == sf::bf16_encode(sweep), "word = bf16_encode(sweep weight)", scale, code);
                        expect(sf::f2u(bf16_value(got)) == sf::f2u(sweep), "word = sweep weight exactly", scale, code);
                    }
                    ++checked;
                }
            }
        }
    }
    std::printf("exhaustive words: %u values checked\n", checked);
}

void packed_rows() {
    constexpr unsigned kRows = 3U, kInputs = 128U, kBlocks = kInputs / 32U;
    std::uint32_t state = 12345U;
    const auto next = [&state] { return state = state * 1664525U + 1013904223U; };
    std::vector<std::uint8_t> image(std::size_t{kRows} * Mxfp4RowsOperand::row_image_bytes(kInputs));
    std::vector<float> want(std::size_t{kRows} * kInputs);
    for (unsigned r = 0; r < kRows; ++r) {
        std::vector<std::uint8_t> codes(kInputs / 2U), scales(kBlocks);
        for (auto& c : codes) c = static_cast<std::uint8_t>(next() >> 24U);
        for (auto& s : scales) s = static_cast<std::uint8_t>(100U + (next() >> 24U) % 50U);
        const auto bytes = Mxfp4RowsOperand::row_image_bytes(kInputs);
        strix::weight::microscaled::pack_mxfp4_row_blocks(codes, scales,
                                                          std::span(image).subspan(std::size_t{r} * bytes, bytes));
        strix::weight::microscaled::decode_mxfp4_row(codes, scales,
                                                     std::span(want).subspan(std::size_t{r} * kInputs, kInputs));
    }
    const Mxfp4RowsOperand op{image.data(), Mxfp4RowsOperand::row_image_bytes(kInputs)};
    for (unsigned r = 0; r < kRows; ++r)
        for (unsigned k = 0; k < kInputs; k += 16U) {
            std::uint32_t words[8];
            op.decode_bf16(op.load_tile16(r, k), words);
            for (unsigned i = 0; i < 16U; ++i) {
                const float w = want[std::size_t{r} * kInputs + k + i];
                const float got = bf16_value((words[i / 2U] >> (16U * (i % 2U))) & 0xFFFFU);
                expect(sf::f2u(got) == sf::f2u(w), "tile of packed row = decode_mxfp4_row", r, k + i);
            }
        }
}

void row_maps() {
    // 4 token rows, top-2, 3 experts. Route: row0 {0, 2}, row1 {0, 1}, row2 {2, 0}, row3 {1, 2}.
    // Expert-major assignments: e0: (0,0) (1,0) (2,1); e1: (1,1) (3,0); e2: (0,1) (2,0) (3,1). cap 2.
    const std::uint32_t offsets[] = {0, 3, 5, 8};
    const std::uint32_t rows[] = {0, 1, 2, 1, 3, 0, 2, 3};
    const std::uint32_t slots[] = {0, 0, 1, 1, 0, 1, 0, 1};
    const std::uint32_t experts[] = {0, 0, 1, 2, 2};
    const std::uint32_t begins[] = {0, 2, 3, 5, 7, 8};
    const unsigned cap = 2U, top_k = 2U;
    const unsigned tile_rows[] = {2, 1, 2, 2, 1};
    for (unsigned t = 0; t < 5U; ++t) {
        for (unsigned r = 0; r < 3U; ++r) {
            gri::RowPair g{}, s{};
            const bool live = gri::tile_row(gri::Side::gather, offsets, experts, begins, rows, slots, top_k, cap, t, r, g);
            const bool live_s = gri::tile_row(gri::Side::scatter, offsets, experts, begins, rows, slots, top_k, cap, t, r, s);
            expect(live == (r < tile_rows[t]) && live_s == live, "tile rows", t, r);
            if (!live) continue;
            const unsigned a = begins[t] + r;
            expect(g.a == rows[a] && g.out == a, "gather: token row in, plan row out", t, r);
            expect(s.a == a && s.out == std::size_t{rows[a]} * top_k + slots[a], "scatter: plan row in, flat slot out", t, r);
        }
    }
    // Every flat slot is written exactly once by the scatter side.
    std::vector<unsigned> hits(8U, 0U);
    for (unsigned t = 0; t < 5U; ++t)
        for (unsigned r = 0; r < 2U; ++r) {
            gri::RowPair s{};
            if (gri::tile_row(gri::Side::scatter, offsets, experts, begins, rows, slots, top_k, cap, t, r, s)) ++hits[s.out];
        }
    for (unsigned f = 0; f < 8U; ++f) expect(hits[f] == 1U, "flat slot written once", f);

    gri::Args a{};
    a.inputs = 2048U, a.outputs = 2048U, a.top_k = 10U, a.projections = 2U, a.cap = 256U, a.tile_bound = 832U;
    a.row_bytes = 2048U / 32U * 17U;
    expect(gri::fits(a), "fits: ERNIE expert shape");
    a.row_bytes = 2048U / 2U;
    expect(!gri::fits(a), "fits: refuses a non-row-image stride");
    a.row_bytes = 2048U / 32U * 17U, a.outputs = 2000U;
    expect(!gri::fits(a), "fits: refuses outputs % 128");
    a.outputs = 2048U, a.tile_bound = 40000U;
    expect(!gri::fits(a), "fits: refuses a z grid over 65535");
    expect(!gri::use_grouped_tile(false, 81920U, 512U), "rule: EXACT stays on the sweep");
    expect(!gri::use_grouped_tile(true, 1280U, 512U), "rule: 128-row piece (2.5 rows / expert) stays on the sweep");
    expect(gri::use_grouped_tile(true, 81920U, 512U), "rule: 8192-row piece (160 rows / expert) runs the tile");
}

}  // namespace

int main() {
    exhaustive_words();
    packed_rows();
    row_maps();
    std::printf("%s grouped_row_image_host_tests (%d failures)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
