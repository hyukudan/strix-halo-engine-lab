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
    // One 32-column row: block 0 holds the scale under test; test both halves (k = 0 and k = 16)
    // with distinct code bytes per slot so cross-lane/cross-byte permute bugs cannot hide.
    std::vector<std::uint8_t> row(17U, 0U);
    const Mxfp4RowsOperand op{row.data(), 17U};
    Mxfp4RowsOperand::ScaleCache cache{};
    unsigned checked = 0;
    for (unsigned scale = 0; scale < 256U; ++scale) {
        row[0] = static_cast<std::uint8_t>(scale);
        for (unsigned base = 0; base < 256U; ++base) {
            for (unsigned i = 0; i < 16U; ++i) {
                row[1U + i] = static_cast<std::uint8_t>((base + i * 17U) & 0xFFU);
            }
            const auto tile0 = op.load_tile16(0U, 0U);
            const auto tile1 = op.load_tile16(0U, 16U);
            const auto blk = op.load_block32(0U, 0U);
            expect(blk.scale == tile0.scale && blk.scale == tile1.scale, "block32 scale matches halves", scale, base);
            expect(blk.tile16(0U).lo == tile0.lo && blk.tile16(0U).hi == tile0.hi, "block32 half 0 matches tile16", scale, base);
            expect(blk.tile16(1U).lo == tile1.lo && blk.tile16(1U).hi == tile1.hi, "block32 half 1 matches tile16", scale, base);

            std::uint32_t words0[8], words1[8], ref0[8], ref1[8], blk_words[16], cached0[8], cached1[8], cached_blk[16];
            op.decode_bf16(tile0, words0);
            op.decode_bf16(tile1, words1);
            Mxfp4RowsOperand::decode_bf16_scalar(tile0, ref0);
            Mxfp4RowsOperand::decode_bf16_scalar(tile1, ref1);
            op.decode_bf16(blk, blk_words);
            cache.decode_bf16(tile0, cached0);
            cache.decode_bf16(tile1, cached1);
            cache.decode_bf16(blk, cached_blk);

            for (unsigned p = 0; p < 8U; ++p) {
                expect(words0[p] == ref0[p], "0-ULP bit-exact decode_bf16 half0 vs scalar", scale, base * 8U + p);
                expect(words1[p] == ref1[p], "0-ULP bit-exact decode_bf16 half1 vs scalar", scale, base * 8U + p);
                expect(blk_words[p] == ref0[p], "0-ULP bit-exact block32 half0 vs scalar", scale, base * 8U + p);
                expect(blk_words[p + 8U] == ref1[p], "0-ULP bit-exact block32 half1 vs scalar", scale, base * 8U + p);
                expect(cached0[p] == ref0[p], "0-ULP bit-exact ScaleCache half0 vs scalar", scale, base * 8U + p);
                expect(cached1[p] == ref1[p], "0-ULP bit-exact ScaleCache half1 vs scalar", scale, base * 8U + p);
                expect(cached_blk[p] == ref0[p] && cached_blk[p + 8U] == ref1[p],
                       "0-ULP bit-exact ScaleCache block32 vs scalar", scale, base * 8U + p);
                for (unsigned half = 0; half < 2U; ++half) {
                    const std::uint8_t code = row[1U + half * 8U + p];
                    const std::uint32_t packed = half == 0U ? words0[p] : words1[p];
                    for (unsigned h = 0; h < 2U; ++h) {
                        const std::uint32_t got = (packed >> (16U * h)) & 0xFFFFU;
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
    }
    std::printf("exhaustive words: %u values checked (0-ULP bit-exact)\n", checked);
}

void edge_cases_and_specials() {
    // Explicit verification of +/-0, E8M0=0 & E8M0=1 subnormals, E8M0=2/127/252 normals,
    // E8M0=253/254 infinities, and E8M0=255 NaN across all 16 E2M1 nibbles packed in one Tile16.
    std::vector<std::uint8_t> row(17U, 0U);
    for (unsigned p = 0; p < 8U; ++p) row[1U + p] = static_cast<std::uint8_t>((2U * p) | ((2U * p + 1U) << 4U));
    const Mxfp4RowsOperand op{row.data(), 17U};

    const auto decode_all16 = [&](std::uint8_t scale, std::uint16_t (&out)[16]) {
        row[0] = scale;
        const auto tile = op.load_tile16(0U, 0U);
        std::uint32_t words[8], ref[8];
        op.decode_bf16(tile, words);
        Mxfp4RowsOperand::decode_bf16_scalar(tile, ref);
        for (unsigned p = 0; p < 8U; ++p) {
            expect(words[p] == ref[p], "special scale bit-exact vs scalar", scale, p);
            out[2U * p] = static_cast<std::uint16_t>(words[p] & 0xFFFFU);
            out[2U * p + 1U] = static_cast<std::uint16_t>(words[p] >> 16U);
        }
    };

    // +/-0 must preserve exact BF16 sign bit (0x0000 and 0x8000) across every finite E8M0 scale.
    for (unsigned s = 0; s < 255U; ++s) {
        std::uint16_t v[16];
        decode_all16(static_cast<std::uint8_t>(s), v);
        expect(v[0] == 0x0000U, "+0 stays +0.0 BF16", s, v[0]);
        expect(v[8] == 0x8000U, "-0 stays -0.0 BF16", s, v[8]);
    }

    // E8M0 = 0 (2^-127): nibbles 1,2,3 (and 9,10,11) are exact BF16 subnormals; 4..7 are normals.
    {
        std::uint16_t v[16];
        decode_all16(0U, v);
        constexpr std::uint16_t want[8] = {0x0000U, 0x0020U, 0x0040U, 0x0060U, 0x0080U, 0x00C0U, 0x0100U, 0x0140U};
        for (unsigned m = 0; m < 8U; ++m) {
            expect(v[m] == want[m], "scale 0 positive exact", m, v[m]);
            expect(v[m + 8U] == static_cast<std::uint16_t>(want[m] | 0x8000U), "scale 0 negative exact", m, v[m + 8U]);
        }
    }

    // E8M0 = 1 (2^-126): nibble 1 (0.5 * 2^-126 = 2^-127 -> 0x0040) and nibble 9 (-0x0040 -> 0x8040) are subnormal.
    {
        std::uint16_t v[16];
        decode_all16(1U, v);
        constexpr std::uint16_t want[8] = {0x0000U, 0x0040U, 0x0080U, 0x00C0U, 0x0100U, 0x0140U, 0x0180U, 0x01C0U};
        for (unsigned m = 0; m < 8U; ++m) {
            expect(v[m] == want[m], "scale 1 positive exact", m, v[m]);
            expect(v[m + 8U] == static_cast<std::uint16_t>(want[m] | 0x8000U), "scale 1 negative exact", m, v[m + 8U]);
        }
    }

    // E8M0 = 253 (2^126): nibbles 6,7 overflow to +inf (0x7F80), nibbles 14,15 to -inf (0xFF80).
    {
        std::uint16_t v[16];
        decode_all16(253U, v);
        expect(v[5] == 0x7F40U && v[6] == 0x7F80U && v[7] == 0x7F80U, "scale 253 +inf boundary", v[6], v[7]);
        expect(v[13] == 0xFF40U && v[14] == 0xFF80U && v[15] == 0xFF80U, "scale 253 -inf boundary", v[14], v[15]);
    }

    // E8M0 = 254 (2^127): nibbles 4..7 overflow to +inf, nibbles 12..15 to -inf.
    {
        std::uint16_t v[16];
        decode_all16(254U, v);
        expect(v[3] == 0x7F40U && v[4] == 0x7F80U && v[7] == 0x7F80U, "scale 254 +inf boundary", v[4], v[7]);
        expect(v[11] == 0xFF40U && v[12] == 0xFF80U && v[15] == 0xFF80U, "scale 254 -inf boundary", v[12], v[15]);
    }

    // E8M0 = 255 (qNaN): every nibble stays NaN and matches scalar bit-for-bit.
    {
        std::uint16_t v[16];
        decode_all16(255U, v);
        for (unsigned c = 0; c < 16U; ++c) expect(std::isnan(bf16_value(v[c])), "scale 255 NaN", c, v[c]);
    }
}

void multi_row_group_scale_reuse() {
    // Multi-row group exercising Block32 and ScaleCache across repeated scales, varying scales,
    // edge scales (0, 1, 2, 127, 252, 253, 254, 255), and multiple 32-element blocks per row.
    constexpr unsigned kRows = 16U, kInputs = 256U, kBlocks = kInputs / 32U;
    constexpr std::uint8_t kEdgeScales[8] = {0U, 1U, 2U, 127U, 127U, 252U, 253U, 254U};
    std::uint32_t state = 0x5EED1234U;
    const auto next = [&state] { return state = state * 1664525U + 1013904223U; };
    const std::size_t row_bytes = Mxfp4RowsOperand::row_image_bytes(kInputs);
    std::vector<std::uint8_t> image(std::size_t{kRows} * row_bytes);

    for (unsigned r = 0; r < kRows; ++r) {
        std::vector<std::uint8_t> codes(kInputs / 2U), scales(kBlocks);
        for (auto& c : codes) c = static_cast<std::uint8_t>(next() >> 24U);
        for (unsigned b = 0; b < kBlocks; ++b) {
            if (r < 4U) {
                scales[b] = kEdgeScales[b];  // repeated across rows 0..3
            } else if (r == 4U && b == 3U) {
                scales[b] = 255U;  // NaN block embedded in a multi-row group
            } else if (r % 2U == 0U) {
                scales[b] = 120U;  // constant across the entire row (max cache reuse)
            } else {
                scales[b] = static_cast<std::uint8_t>(next() >> 24U);
            }
        }
        strix::weight::microscaled::pack_mxfp4_row_blocks(
            codes, scales, std::span(image).subspan(std::size_t{r} * row_bytes, row_bytes));
    }

    const Mxfp4RowsOperand op{image.data(), row_bytes};
    Mxfp4RowsOperand::ScaleCache tile_cache{}, block_cache{};
    for (unsigned r = 0; r < kRows; ++r) {
        for (unsigned k = 0; k < kInputs; k += 32U) {
            const auto b = op.load_block32(r, k);
            const auto t0 = op.load_tile16(r, k);
            const auto t1 = op.load_tile16(r, k + 16U);
            std::uint32_t blk_direct[16], blk_cached[16], c0[8], c1[8], ref0[8], ref1[8];
            op.decode_bf16(b, blk_direct);
            block_cache.decode_bf16(b, blk_cached);
            tile_cache.decode_bf16(t0, c0);
            tile_cache.decode_bf16(t1, c1);
            Mxfp4RowsOperand::decode_bf16_scalar(t0, ref0);
            Mxfp4RowsOperand::decode_bf16_scalar(t1, ref1);
            for (unsigned p = 0; p < 8U; ++p) {
                expect(blk_direct[p] == ref0[p] && blk_direct[p + 8U] == ref1[p],
                       "multi-row Block32 bit-exact vs scalar", r, k + p * 2U);
                expect(blk_cached[p] == ref0[p] && blk_cached[p + 8U] == ref1[p],
                       "multi-row ScaleCache Block32 bit-exact vs scalar", r, k + p * 2U);
                expect(c0[p] == ref0[p] && c1[p] == ref1[p],
                       "multi-row ScaleCache Tile16 bit-exact vs scalar", r, k + p * 2U);
            }
        }
    }
    static_assert(Mxfp4RowsOperand::kDecodeArch == strix::core::mxfp4_detail::DecodeArch::portable);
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
    edge_cases_and_specials();
    multi_row_group_scale_reuse();
    packed_rows();
    row_maps();
    std::printf("%s grouped_row_image_host_tests (%d failures)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
