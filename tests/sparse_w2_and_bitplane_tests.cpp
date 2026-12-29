#ifdef NDEBUG
#undef NDEBUG // Keep the contract checks active in Release builds.
#endif

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "strix/moe/bitplane_w1.hpp"
#include "strix/moe/mxfp4_soa.hpp"
#include "strix/moe/sparse_w2.hpp"

namespace {

using namespace strix::moe;

void test_w2_col_layout() {
    const W2ColLayout layout = make_w2_col_layout(/*num_experts=*/2, /*out_rows=*/64, /*in_cols=*/64);
    assert(layout.valid());
    assert(layout.codes_plane_16b_aligned());
    assert(layout.extra_code_vram_bytes() == 0);
    assert(layout.expert_codes_bytes == 64 * (64 / 32) * kMxfp4CodeBytesPerBlock);
    assert(layout.expert_scales_bytes == 64 * (64 / 32));
    assert(layout.total_codes_bytes == 2 * layout.expert_codes_bytes);
    assert(layout.total_scales_bytes == 2 * layout.expert_scales_bytes);
    assert(layout.total_bytes == layout.total_codes_bytes + layout.total_scales_bytes);
    assert(layout.col_codes_offset(1, 0) == layout.expert_codes_offset(1));
    assert(layout.col_scales_offset(1, 0) == layout.expert_scales_offset(1));

    // Rectangular valid shape: still 16B-aligned with zero extra code VRAM.
    const W2ColLayout rect = make_w2_col_layout(/*num_experts=*/4, /*out_rows=*/96, /*in_cols=*/128);
    assert(rect.valid());
    assert(rect.codes_plane_16b_aligned());
    assert(rect.extra_code_vram_bytes() == 0);

    // Invalid shape (not a multiple of 32) must throw.
    bool threw = false;
    try {
        (void)make_w2_col_layout(1, 30, 64);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}

void test_nz_mask_helpers() {
    assert(mask_words(0) == 0);
    assert(mask_words(1) == 1);
    assert(mask_words(32) == 1);
    assert(mask_words(33) == 2);
    assert(mask_words(64) == 2);

    constexpr std::size_t kNMid = 50; // exercises full word + 18-bit tail
    const std::size_t n_words = mask_words(kNMid);
    assert(n_words == 2);

    std::vector<std::uint32_t> a(n_words, 0);
    std::vector<std::uint32_t> b(n_words, 0);

    assert(count_active(a.data(), kNMid) == 0);
    assert(!is_active(a.data(), 0));

    set_active(a.data(), 0);
    set_active(a.data(), 31);
    set_active(a.data(), 32);
    set_active(a.data(), 49);
    assert(is_active(a.data(), 0));
    assert(is_active(a.data(), 31));
    assert(is_active(a.data(), 32));
    assert(is_active(a.data(), 49));
    assert(!is_active(a.data(), 1));
    assert(!is_active(a.data(), 48));
    assert(count_active(a.data(), kNMid) == 4);

    // Setting an already-active bit is idempotent.
    set_active(a.data(), 31);
    assert(count_active(a.data(), kNMid) == 4);

    // Out-of-range tail bits must not be counted by count_active.
    a[1] |= (std::uint32_t{1} << 25U);
    assert(count_active(a.data(), kNMid) == 4);

    set_active(b.data(), 5);
    set_active(b.data(), 31); // overlap with a
    set_active(b.data(), 40);
    assert(count_active(b.data(), kNMid) == 3);

    union_mask(a.data(), b.data(), n_words);
    assert(is_active(a.data(), 5));
    assert(is_active(a.data(), 40));
    assert(count_active(a.data(), kNMid) == 6);
}

void test_transpose_mxfp4_row_to_col_round_trip() {
    constexpr std::size_t kE = 2;
    constexpr std::size_t kOut = 64;
    constexpr std::size_t kIn = 96;

    const W2ColLayout layout = make_w2_col_layout(kE, kOut, kIn);
    assert(layout.valid());

    // Every row and column block reaches 6 at unit scale. Mixed scales can be lossy.
    assert(e8m0_from_absmax(6.0F) == 127U);
    assert(e8m0_from_absmax(std::nextafter(6.0F, 7.0F)) == 128U);
    constexpr std::array<float, 8> kPosMag = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};

    std::vector<std::uint8_t> row_codes(layout.total_codes_bytes, 0);
    std::vector<std::uint8_t> row_scales(layout.total_scales_bytes, 127U);
    std::vector<std::uint8_t> col_codes(layout.total_codes_bytes, 0);
    std::vector<std::uint8_t> col_scales(layout.total_scales_bytes, 0);
    std::vector<std::uint8_t> rt_codes(layout.total_codes_bytes, 0);
    std::vector<std::uint8_t> rt_scales(layout.total_scales_bytes, 0);

    const std::size_t row_blocks = layout.row_layout.blocks_per_row;
    const std::size_t col_blocks = layout.col_layout.blocks_per_row;

    for (std::size_t e = 0; e < kE; ++e) {
        std::uint8_t* codes = row_codes.data() + e * layout.expert_codes_bytes;
        for (std::size_t r = 0; r < kOut; ++r) {
            for (std::size_t kb = 0; kb < row_blocks; ++kb) {
                float blk[kMxfp4BlockElements]{};
                for (std::size_t j = 0; j < kMxfp4BlockElements; ++j) {
                    const std::size_t k = kb * kMxfp4BlockElements + j;
                    const float mag = kPosMag[(e * 5 + r * 3 + k) % kPosMag.size()];
                    const float sign = ((e + r + k) & 1U) ? -1.0F : 1.0F;
                    blk[j] = sign * mag;
                }
                const std::size_t blk_idx = r * row_blocks + kb;
                quant_mxfp4_soa_block_fp32(
                    blk,
                    codes + blk_idx * kMxfp4CodeBytesPerBlock,
                    row_scales[e * layout.expert_scales_bytes + blk_idx]);
            }
        }
    }

    // Forward transpose: row -> col.
    transpose_mxfp4_row_to_col(row_codes, row_scales, col_codes, col_scales, layout);

    // Verify every element in col matches the transposed element in row.
    for (std::size_t e = 0; e < kE; ++e) {
        const std::uint8_t* rc = row_codes.data() + e * layout.expert_codes_bytes;
        const std::uint8_t* rs = row_scales.data() + e * layout.expert_scales_bytes;
        const std::uint8_t* cc = col_codes.data() + e * layout.expert_codes_bytes;
        const std::uint8_t* cs = col_scales.data() + e * layout.expert_scales_bytes;

        for (std::size_t r = 0; r < kOut; ++r) {
            for (std::size_t k = 0; k < kIn; ++k) {
                const std::size_t r_blk = r * row_blocks + (k / kMxfp4BlockElements);
                const std::size_t r_in = k % kMxfp4BlockElements;
                const std::uint8_t r_packed = rc[r_blk * kMxfp4CodeBytesPerBlock + (r_in >> 1U)];
                const std::uint8_t r_nib =
                    static_cast<std::uint8_t>((r_packed >> ((r_in & 1U) * 4U)) & 0x0FU);
                const float r_val = e2m1_nibble_to_fp32(r_nib) * e8m0_to_fp32(rs[r_blk]);

                const std::size_t c_blk = k * col_blocks + (r / kMxfp4BlockElements);
                const std::size_t c_in = r % kMxfp4BlockElements;
                const std::uint8_t c_packed = cc[c_blk * kMxfp4CodeBytesPerBlock + (c_in >> 1U)];
                const std::uint8_t c_nib =
                    static_cast<std::uint8_t>((c_packed >> ((c_in & 1U) * 4U)) & 0x0FU);
                const float c_val = e2m1_nibble_to_fp32(c_nib) * e8m0_to_fp32(cs[c_blk]);

                assert(std::fabs(r_val - c_val) <= 1e-6F);
            }
        }
    }

    // Round-trip transpose: col -> row.
    transpose_mxfp4_row_to_col(col_codes, col_scales, rt_codes, rt_scales, make_w2_col_layout(kE, kIn, kOut));
    assert(rt_scales == row_scales);

    // Every dequantized value must match exactly, and every nibble must match verbatim except
    // for negative-zero (0x08) canonicalizing to positive-zero (0x00) during re-quantization.
    for (std::size_t i = 0; i < layout.total_codes_bytes; ++i) {
        for (const unsigned shift : {0U, 4U}) {
            const std::uint8_t row_nib = static_cast<std::uint8_t>((row_codes[i] >> shift) & 0x0FU);
            const std::uint8_t rt_nib = static_cast<std::uint8_t>((rt_codes[i] >> shift) & 0x0FU);
            assert(rt_nib == row_nib || (row_nib == 0x08U && rt_nib == 0x00U));
            assert(std::fabs(e2m1_nibble_to_fp32(row_nib) - e2m1_nibble_to_fp32(rt_nib)) <= 1e-6F);
        }
    }

    // Once canonicalized with uniform scale, a further round-trip is byte-for-byte exact.
    std::vector<std::uint8_t> rt_col_codes(layout.total_codes_bytes, 0);
    std::vector<std::uint8_t> rt_col_scales(layout.total_scales_bytes, 0);
    transpose_mxfp4_row_to_col(rt_codes, rt_scales, rt_col_codes, rt_col_scales, layout);
    assert(rt_col_codes == col_codes);
    assert(rt_col_scales == col_scales);
}

void test_bitplane_bijection_all_nibbles() {
    // Test every single E2M1 nibble value (0..15) in both low and high nibble positions.
    for (std::uint8_t n = 0; n < 16; ++n) {
        std::array<std::uint8_t, kMxfp4CodeBytesPerBlock> src{};
        for (std::size_t i = 0; i < kMxfp4CodeBytesPerBlock; ++i) {
            const std::uint8_t lo = static_cast<std::uint8_t>((n + i) & 0x0FU);
            const std::uint8_t hi = static_cast<std::uint8_t>((n + i + 7U) & 0x0FU);
            src[i] = static_cast<std::uint8_t>(lo | (hi << 4U));
        }

        const Mxfp4BitplaneBlock bp = split_mxfp4_block_to_bitplanes(src);
        std::array<std::uint8_t, kMxfp4CodeBytesPerBlock> dst{};
        reconstruct_mxfp4_block_from_bitplanes(bp, dst);
        assert(dst == src);
    }

    // Also test uniform blocks for each nibble value 0..15.
    for (std::uint8_t n = 0; n < 16; ++n) {
        std::array<std::uint8_t, kMxfp4CodeBytesPerBlock> src{};
        src.fill(static_cast<std::uint8_t>(n | (n << 4U)));
        const Mxfp4BitplaneBlock bp = split_mxfp4_block_to_bitplanes(src);
        std::array<std::uint8_t, kMxfp4CodeBytesPerBlock> dst{};
        reconstruct_mxfp4_block_from_bitplanes(bp, dst);
        assert(dst == src);
    }
}

void test_bitplane_w1_block_bound_soundness() {
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> scale_dist(115, 138); // 2^-12 .. 2^11
    std::uniform_real_distribution<float> x_dist(-4.0F, 4.0F);

    constexpr int kTrials = 2000;
    for (int t = 0; t < kTrials; ++t) {
        std::array<std::uint8_t, kMxfp4CodeBytesPerBlock> codes{};
        for (auto& b : codes) {
            b = static_cast<std::uint8_t>(byte_dist(rng));
        }
        const std::uint8_t scale_byte = static_cast<std::uint8_t>(scale_dist(rng));

        float x32[kMxfp4BlockElements]{};
        for (float& x : x32) {
            x = x_dist(rng);
        }

        // Compare the skip decision against the shared SOA reference.
        std::array<float, kMxfp4BlockElements> weights{};
        dequant_mxfp4_soa_block_fp32(codes.data(), scale_byte, weights);
        float y_true = 0.0F;
        for (std::size_t e = 0; e < kMxfp4BlockElements; ++e) {
            y_true += weights[e] * x32[e];
        }

        const Mxfp4BitplaneBlock bp = split_mxfp4_block_to_bitplanes(codes);
        const BitplaneW1Bound bnd = bitplane_w1_block_bound(bp, scale_byte, x32);
        assert(!bitplane_w1_should_skip(bnd.y_coarse, bnd.err_bound, 0.0F) || y_true <= 0.0F);

        // Allow tiny FP32 rounding slack proportional to the bound magnitude.
        const float tol = 1e-5F * (1.0F + std::fabs(bnd.y_coarse) + bnd.err_bound);
        assert(bnd.err_bound >= 0.0F);
        assert(y_true <= bnd.y_coarse + kBitplaneConfExact * bnd.err_bound);
        assert(y_true >= bnd.y_coarse - kBitplaneConfExact * bnd.err_bound);

        // If threshold is strictly above the upper bound, exact skip must return true.
        assert(bitplane_w1_should_skip(bnd.y_coarse, bnd.err_bound,
                                       bnd.y_coarse + bnd.err_bound + tol,
                                       kBitplaneConfExact));
    }
}

} // namespace

int main() {
    test_w2_col_layout();
    test_nz_mask_helpers();
    test_transpose_mxfp4_row_to_col_round_trip();
    test_bitplane_bijection_all_nibbles();
    test_bitplane_w1_block_bound_soundness();
    std::puts("sparse_w2_and_bitplane_tests: ALL PASSED");
    return 0;
}
