#include "strix/moe/mxfp4_soa.hpp"
#include "strix/spec/draft_shortlist.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

template <typename Fn>
bool throws_invalid_argument(Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

void test_mxfp4_soa_roundtrip(std::size_t rows, std::size_t cols, std::uint32_t seed) {
    const auto layout = strix::moe::make_mxfp4_soa_layout(rows, cols);
    expect(layout.valid(), "layout valid");
    expect(layout.codes_plane_16b_aligned(), "codes plane offset & stride are 16B aligned");
    expect(layout.vram_overhead_bytes() == 0, "zero extra VRAM overhead");
    expect(strix::moe::mxfp4_soa_extra_vram_bytes(rows, cols) == 0, "extra VRAM helper is 0");
    expect(strix::moe::mxfp4_b17_bytes(rows, cols) == strix::moe::mxfp4_soa_total_bytes(rows, cols),
           "b17 bytes equal soa total bytes");
    expect(strix::moe::mxfp4_soa_codes_offset(rows, cols) == 0, "codes offset is 0");
    expect((strix::moe::mxfp4_soa_scales_offset(rows, cols) % strix::moe::kMxfp4SoaAlignment) == 0,
           "scales offset is 16B aligned");
    expect((strix::moe::mxfp4_soa_codes_row_stride(cols) % strix::moe::kMxfp4SoaAlignment) == 0,
           "codes row stride is 16B aligned");

    std::mt19937 rng(seed);
    std::vector<std::uint8_t> b17(layout.b17_bytes);
    for (std::size_t i = 0; i < b17.size(); ++i) {
        b17[i] = static_cast<std::uint8_t>(rng() & 0xFFU);
    }

    // Separate planes roundtrip.
    alignas(16) std::uint8_t stack_probe = 0;
    (void)stack_probe;
    std::vector<std::uint8_t> codes(layout.codes_bytes);
    std::vector<std::uint8_t> scales(layout.scales_bytes);
    std::vector<std::uint8_t> repacked(layout.b17_bytes);
    strix::moe::split_b17_to_soa(b17, codes, scales, rows, cols);
    strix::moe::repack_soa_to_b17(codes, scales, repacked, rows, cols);
    expect(repacked == b17, "separate-plane b17 -> MXFP4_SOA -> b17 bit-exact roundtrip");

    // Verify first and last block fields explicitly.
    expect(scales[0] == b17[0], "first block scale matches b17[0]");
    expect(std::memcmp(codes.data(), b17.data() + 1, 16) == 0, "first block codes match b17[1..16]");
    const std::size_t last_b = layout.total_blocks - 1;
    expect(scales[last_b] == b17[last_b * 17], "last block scale matches");
    expect(std::memcmp(codes.data() + last_b * 16, b17.data() + last_b * 17 + 1, 16) == 0,
           "last block codes match");

    // Single contiguous SOA buffer roundtrip + view helpers.
    std::vector<std::uint8_t> soa(layout.total_bytes);
    std::vector<std::uint8_t> repacked2(layout.b17_bytes);
    strix::moe::split_b17_to_soa(b17, soa, rows, cols);
    const auto view = strix::moe::make_mxfp4_soa_view(soa, rows, cols);
    expect(view.codes == soa.data(), "view codes pointer matches start");
    expect(view.scales == soa.data() + layout.codes_bytes, "view scales pointer matches offset");
    strix::moe::repack_soa_to_b17(soa, repacked2, rows, cols);
    expect(repacked2 == b17, "single-buffer b17 -> MXFP4_SOA -> b17 bit-exact roundtrip");

    // Dequant consistency between b17 and SOA on sampled blocks (including finite E8M0 scales).
    std::vector<float> ref_b17(32), ref_soa(32);
    for (std::size_t b = 0; b < layout.total_blocks; b += (layout.total_blocks / 16 + 1)) {
        const std::uint8_t scale = static_cast<std::uint8_t>((b * 37) % 254); // avoid 255 NaN
        std::uint8_t blk_b17[17];
        std::memcpy(blk_b17, b17.data() + b * 17, 17);
        blk_b17[0] = scale;
        strix::moe::dequant_mxfp4_b17_block_fp32(blk_b17, ref_b17);
        strix::moe::dequant_mxfp4_soa_block_fp32(codes.data() + b * 16, scale, ref_soa);
        for (std::size_t e = 0; e < 32; ++e) {
            expect(std::bit_cast<std::uint32_t>(ref_b17[e]) == std::bit_cast<std::uint32_t>(ref_soa[e]),
                   "dequant b17 matches dequant SOA bit-for-bit");
        }
    }
}

void test_mxfp4_soa_alignment_and_errors() {
    expect(strix::moe::mxfp4_align_up(0) == 0, "align_up(0) == 0");
    expect(strix::moe::mxfp4_align_up(1) == 16, "align_up(1) == 16");
    expect(strix::moe::mxfp4_align_up(16) == 16, "align_up(16) == 16");
    expect(strix::moe::mxfp4_align_up(17) == 32, "align_up(17) == 32");

    alignas(16) std::uint8_t aligned_buf[32]{};
    expect(strix::moe::mxfp4_is_aligned(aligned_buf, 16), "aligned_buf is 16B aligned");
    expect(!strix::moe::mxfp4_is_aligned(aligned_buf + 1, 16), "aligned_buf + 1 is not 16B aligned");

    // Verify E2M1 table extremes & E8M0 NaN.
    expect(strix::moe::e2m1_nibble_to_fp32(0x00) == 0.0F, "e2m1 +0");
    expect(strix::moe::e2m1_nibble_to_fp32(0x07) == 6.0F, "e2m1 +6");
    expect(strix::moe::e2m1_nibble_to_fp32(0x0F) == -6.0F, "e2m1 -6");
    expect(strix::moe::e8m0_to_fp32(127) == 1.0F, "e8m0(127) == 1.0");
    expect(std::isnan(strix::moe::e8m0_to_fp32(255)), "e8m0(255) is NaN");

    // Error handling.
    expect(throws_invalid_argument([] { (void)strix::moe::make_mxfp4_soa_layout(0, 32); }),
           "reject rows == 0");
    expect(throws_invalid_argument([] { (void)strix::moe::make_mxfp4_soa_layout(4, 30); }),
           "reject cols % 32 != 0");
    expect(throws_invalid_argument([] {
               std::vector<std::uint8_t> b17(16), codes(16), scales(1);
               strix::moe::split_b17_to_soa(b17, codes, scales, 1, 32);
           }),
           "reject short b17 buffer");
    expect(throws_invalid_argument([] {
               std::vector<std::uint8_t> b17(17), codes(15), scales(1);
               strix::moe::split_b17_to_soa(b17, codes, scales, 1, 32);
           }),
           "reject short codes buffer");
    expect(throws_invalid_argument([] {
               std::vector<std::uint8_t> b17(17), codes(16), scales(0);
               strix::moe::split_b17_to_soa(b17, codes, scales, 1, 32);
           }),
           "reject short scales buffer");
    expect(throws_invalid_argument([] {
               std::vector<std::uint8_t> soa(16), b17(17);
               strix::moe::repack_soa_to_b17(soa, b17, 1, 32);
           }),
           "reject short soa buffer");
}

void test_draft_shortlist() {
    // Deterministic ranking & tie-breaking:
    // id:    0  1  2  3  4  5  6  7
    // freq: 10 50 50  0 20 20 50  5
    // Expected top-5 order: 1 (50), 2 (50), 6 (50), 4 (20), 5 (20)
    const std::vector<std::uint64_t> freqs = {10, 50, 50, 0, 20, 20, 50, 5};
    const auto sl = strix::spec::build_draft_shortlist_from_frequencies(freqs, 5);
    expect(sl.valid(), "shortlist valid");
    expect(sl.top_k == 5 && sl.vocab_size == 8, "shortlist dimensions");

    const std::vector<std::uint32_t> expected = {1, 2, 6, 4, 5};
    expect(sl.shortlist_to_vocab == expected, "deterministic top-K & tie-breaking order");

    for (std::int32_t i = 0; i < 5; ++i) {
        const std::int32_t vid = sl.to_vocab(i);
        expect(vid == static_cast<std::int32_t>(expected[i]), "to_vocab matches expected");
        expect(sl.to_shortlist(vid) == i, "to_shortlist roundtrips");
        expect(sl.contains_vocab(vid), "contains_vocab true for member");
    }
    expect(sl.to_shortlist(0) == -1 && !sl.contains_vocab(0), "excluded token maps to -1");
    expect(sl.to_shortlist(3) == -1 && sl.to_shortlist(7) == -1, "excluded tokens map to -1");
    expect(sl.to_vocab(-1) == -1 && sl.to_vocab(5) == -1, "out-of-bounds to_vocab returns -1");
    expect(sl.to_shortlist(-1) == -1 && sl.to_shortlist(8) == -1,
           "out-of-bounds to_shortlist returns -1");

    // 8x reduction sanity check (K=32768 out of V=262144).
    const std::vector<std::uint32_t> ranked_small = {7, 2, 0};
    const auto sl_explicit = strix::spec::build_draft_shortlist_from_ranked_ids(ranked_small, 8);
    expect(sl_explicit.valid(), "explicit ranked shortlist valid");
    expect(sl_explicit.to_vocab(0) == 7 && sl_explicit.to_shortlist(7) == 0, "explicit id 7");
    expect(sl_explicit.to_vocab(1) == 2 && sl_explicit.to_shortlist(2) == 1, "explicit id 2");
    expect(sl_explicit.to_vocab(2) == 0 && sl_explicit.to_shortlist(0) == 2, "explicit id 0");
    expect(sl_explicit.to_shortlist(1) == -1, "non-member is -1");

    // Row gather byte-exactness.
    constexpr std::size_t row_bytes = 24;
    std::vector<std::uint8_t> src(8 * row_bytes);
    for (std::size_t r = 0; r < 8; ++r) {
        for (std::size_t c = 0; c < row_bytes; ++c) {
            src[r * row_bytes + c] = static_cast<std::uint8_t>((r * 31 + c * 7) & 0xFFU);
        }
    }
    const auto gathered = strix::spec::gather_draft_head_rows(sl, src, row_bytes);
    expect(gathered.size() == sl.top_k * row_bytes, "gathered buffer size matches");
    for (std::size_t i = 0; i < sl.top_k; ++i) {
        const std::size_t vid = sl.shortlist_to_vocab[i];
        expect(std::memcmp(gathered.data() + i * row_bytes, src.data() + vid * row_bytes, row_bytes) == 0,
               "gathered row is byte-exact copy of vocab row");
    }

    // 8x head-read reduction formula check.
    strix::spec::DraftShortlist big_meta;
    big_meta.top_k = 32768;
    big_meta.vocab_size = 262144;
    expect(big_meta.head_read_reduction() == 8.0, "32768/262144 is 8x reduction");

    // Malformed input rejections.
    expect(throws_invalid_argument([] {
               const std::vector<std::uint64_t> empty;
               (void)strix::spec::build_draft_shortlist_from_frequencies(empty, 1);
           }),
           "reject empty frequencies");
    expect(throws_invalid_argument([&] {
               (void)strix::spec::build_draft_shortlist_from_frequencies(freqs, 0);
           }),
           "reject top_k == 0");
    expect(throws_invalid_argument([&] {
               (void)strix::spec::build_draft_shortlist_from_frequencies(freqs, 9);
           }),
           "reject top_k > vocab_size");
    expect(throws_invalid_argument([] {
               const std::vector<std::uint32_t> dup = {1, 2, 1};
               (void)strix::spec::build_draft_shortlist_from_ranked_ids(dup, 8);
           }),
           "reject duplicate vocab ids");
    expect(throws_invalid_argument([] {
               const std::vector<std::uint32_t> oob = {1, 8};
               (void)strix::spec::build_draft_shortlist_from_ranked_ids(oob, 8);
           }),
           "reject out-of-range vocab id");
    expect(throws_invalid_argument([&] {
               (void)strix::spec::gather_draft_head_rows(sl, src, 0);
           }),
           "reject row_bytes == 0");
    expect(throws_invalid_argument([&] {
               std::vector<std::uint8_t> dst(sl.top_k * row_bytes - 1);
               strix::spec::gather_draft_head_rows(sl, src, row_bytes, dst);
           }),
           "reject short dst_matrix");
    expect(throws_invalid_argument([&] {
               std::vector<std::uint8_t> bad_src(src.size() - 1);
               (void)strix::spec::gather_draft_head_rows(sl, bad_src, row_bytes);
           }),
           "reject short src_matrix");
}

} // namespace

int main() {
    test_mxfp4_soa_roundtrip(1, 32, 1);
    test_mxfp4_soa_roundtrip(17, 128, 2);
    test_mxfp4_soa_roundtrip(768, 4096, 3);   // NemoChonk-Nano shape
    test_mxfp4_soa_roundtrip(1536, 7168, 4);  // Flash-422B shape
    test_mxfp4_soa_alignment_and_errors();
    test_draft_shortlist();

    if (g_failures != 0) {
        std::fprintf(stderr, "mxfp4_soa_shortlist_tests: %d FAILURES\n", g_failures);
        return 1;
    }
    std::puts("mxfp4_soa_shortlist_tests: PASS");
    return 0;
}
