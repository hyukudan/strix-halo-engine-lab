// Focused CPU tests verifying that rot-lut225-h64-pair-v1 accepts GLM-5.4's exact matrix shapes,
// TP2 rank-split halves, 256-expert bank geometry, tile/window slicing, and host codec/GEMV round-trips.
#include "strix/core/rot_lut225.hpp"
#include "strix/core/rot_lut225_launch.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace rl = strix::core::rot_lut225;

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& msg) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::cerr << "FAIL: " << msg << '\n';
    }
}

struct Glm54ShapeCase {
    const char* name;
    rl::Shape shape;
    unsigned expected_lanes;
};

constexpr Glm54ShapeCase kGlm54Shapes[] = {
    // Full dense / MLA / FFN / MoE projections
    {"expert_down (6144x2048)", rl::Shape{6144, 2048, 1}, 32},
    {"q_a_proj (2048x6144)", rl::Shape{2048, 6144, 1}, 32},
    {"kv_a_proj_with_mqa (576x6144)", rl::Shape{576, 6144, 1}, 32},
    {"dense_down_proj (6144x12288)", rl::Shape{6144, 12288, 1}, 32},
    {"expert_gate_up_single (2048x6144)", rl::Shape{2048, 6144, 1}, 32},
    {"expert_gate_up_bank256 (256x2048x6144)", rl::Shape{2048, 6144, 256}, 32},
    {"expert_down_bank256 (256x6144x2048)", rl::Shape{6144, 2048, 256}, 32},
    // TP2 rank-split halves (row-sharded and column-sharded)
    {"tp2_row_half_expert_down (3072x2048)", rl::Shape{3072, 2048, 1}, 32},
    {"tp2_row_half_q_a_or_expert (1024x6144)", rl::Shape{1024, 6144, 1}, 32},
    {"tp2_col_half_expert_down (6144x1024)", rl::Shape{6144, 1024, 1}, 16},
    {"tp2_col_half_q_a_or_expert (2048x3072)", rl::Shape{2048, 3072, 1}, 16},
    {"tp2_col_half_kv_a (576x3072)", rl::Shape{576, 3072, 1}, 16},
    {"tp2_col_half_dense_down (6144x6144)", rl::Shape{6144, 6144, 1}, 32},
    {"tp2_expert_gate_up_bank128 (128x2048x6144)", rl::Shape{2048, 6144, 128}, 32},
    {"tp2_expert_down_bank128 (128x6144x2048)", rl::Shape{6144, 2048, 128}, 32},
};

void test_shape_acceptance_and_plans() {
    for (const auto& tc : kGlm54Shapes) {
        const auto s = tc.shape;
        const std::size_t expected_weights =
            std::size_t{s.experts} * std::size_t{s.rows} * std::size_t{s.columns};
        const std::size_t expected_bytes = (expected_weights / rl::kTileWeights) * rl::kTileBytes;

        check(s.columns % rl::kGroup == 0, std::string(tc.name) + ": columns divisible by 64");
        check(s.lanes() == tc.expected_lanes, std::string(tc.name) + ": expected lanes");
        check(s.rows % (rl::kLanes / s.lanes()) == 0, std::string(tc.name) + ": rows divisible by rows-per-tile");
        check(s.weights() == expected_weights, std::string(tc.name) + ": weights() matches exact product");
        check(s.bytes() == expected_bytes && expected_bytes > 0, std::string(tc.name) + ": bytes() matches 2.25 bpw");
        check(s.tiles_per_expert() * rl::kTileWeights == std::uint64_t{s.rows} * s.columns,
              std::string(tc.name) + ": tiles_per_expert exact");

        // Verify launch plan acceptance: dense (top_k=0) for single-expert matrices, routed top-8 for expert banks.
        if (s.experts == 1U) {
            check(bool(rl::plan(s, 1U)), std::string(tc.name) + ": dense plan R=1");
            check(bool(rl::plan(s, rl::kMaxInputs)), std::string(tc.name) + ": dense plan R=16");
        } else {
            check(bool(rl::plan(s, 1U, 8U, false, true)), std::string(tc.name) + ": routed top-8 plan R=1");
            check(bool(rl::plan(s, 4U, 8U, true, true)), std::string(tc.name) + ": routed top-8 slot-input plan R=4");
        }
    }

    // Negative cases: unaligned columns or rows must be rejected.
    check(rl::Shape{6144, 2000, 1}.weights() == 0, "rejects columns not divisible by 64");
    check(rl::Shape{6144, 2000, 1}.bytes() == 0, "rejects unaligned bytes()");
    check(rl::Shape{575, 3072, 1}.weights() == 0, "rejects odd rows when lanes=16 (2 rows/tile)");
    check(!bool(rl::plan(rl::Shape{6144, 2000, 1}, 1U)), "plan rejects unaligned shape");
}

std::vector<float> make_weights(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, 0.02F);
    std::vector<float> w(n);
    for (float& v : w) v = dist(rng);
    return w;
}

void verify_codec_roundtrip(const char* label, rl::Shape shape, unsigned seed) {
    const auto w = make_weights(shape.weights(), seed);
    const auto image = rl::pack(shape, w);
    check(image.size() * rl::kTileBytes == shape.bytes(), std::string(label) + ": packed byte size");
    const auto raw = rl::bytes(image);
    check(rl::valid_tile(shape, raw.first(rl::kTileBytes)), std::string(label) + ": valid_tile");
    const auto view = rl::View::open(raw);
    check(view.shape() == shape, std::string(label) + ": View::open shape round-trip");

    std::vector<float> unpacked(shape.weights());
    view.unpack(unpacked);

    // Verify FP32 and A8 GEMV against dense reference on the decoded weights.
    constexpr unsigned kInputs = 2;
    const auto x = make_weights(std::size_t{kInputs} * shape.columns, seed + 100U);
    std::vector<float> y_fp32(std::size_t{kInputs} * shape.rows);
    std::vector<float> y_a8(std::size_t{kInputs} * shape.rows);
    std::vector<std::int8_t> codes(x.size());
    std::vector<float> steps(x.size() / rl::kGroup);
    rl::stage_a8(x, shape.columns, codes, steps);

    rl::gemv(view, x, kInputs, y_fp32, 0U);
    rl::gemv_a8(view, codes, steps, kInputs, y_a8, 0U);

    double worst_fp32 = 0.0;
    double worst_a8 = 0.0;
    double max_ref = 0.0;
    for (unsigned r = 0; r < kInputs; ++r) {
        for (unsigned n = 0; n < shape.rows; ++n) {
            double acc = 0.0;
            const float* row = unpacked.data() + std::size_t{n} * shape.columns;
            const float* xr = x.data() + std::size_t{r} * shape.columns;
            for (unsigned k = 0; k < shape.columns; ++k) {
                acc += static_cast<double>(row[k]) * static_cast<double>(xr[k]);
            }
            worst_fp32 = std::max(worst_fp32, std::fabs(acc - static_cast<double>(y_fp32[r * shape.rows + n])));
            worst_a8 = std::max(worst_a8, std::fabs(acc - static_cast<double>(y_a8[r * shape.rows + n])));
            max_ref = std::max(max_ref, std::fabs(acc));
        }
    }
    check(worst_fp32 < 2e-5 * max_ref + 1e-6, std::string(label) + ": FP32 gemv matches decoded dense");
    check(worst_a8 < 0.02 * max_ref + 1e-5, std::string(label) + ": A8 gemv_a8 within 8-bit input tolerance");
}

void test_codec_and_tp2_window_roundtrip() {
    // Representative GLM-5.4 column widths (2048, 6144, 12288) with compact row counts for fast CPU execution,
    // plus full-size kv_a_proj_with_mqa (576x6144) and TP2 window extraction.
    verify_codec_roundtrip("glm54_kv_a_576x6144", rl::Shape{576, 6144, 1}, 5401U);
    verify_codec_roundtrip("glm54_expert_down_slice_64x2048", rl::Shape{64, 2048, 1}, 5402U);
    verify_codec_roundtrip("glm54_dense_down_slice_32x12288", rl::Shape{32, 12288, 1}, 5403U);
    verify_codec_roundtrip("glm54_tp2_col_half_64x1024", rl::Shape{64, 1024, 1}, 5404U);
    verify_codec_roundtrip("glm54_tp2_col_half_64x3072", rl::Shape{64, 3072, 1}, 5405U);

    // Verify TP2 row-split and column-split window extraction on GLM-5.4 widths (6144 -> 3072, 2048 -> 1024).
    const rl::Shape full_row_tile{64, 2048, 2};
    const auto full_w = make_weights(full_row_tile.weights(), 5410U);
    const auto full_img = rl::pack(full_row_tile, full_w);
    const auto full_view = rl::View::open(rl::bytes(full_img));

    // Row-split half (32 rows x 2048 cols) and column-split half (64 rows x 1024 cols = 16 groups).
    check(rl::window_fits(full_row_tile, 1U, 32U, 32U, 0U, 32U), "TP2 row-half window fits");
    check(rl::window_fits(full_row_tile, 0U, 0U, 64U, 16U, 16U), "TP2 col-half window fits");

    const rl::Shape col_half{64, 1024, 1};
    std::vector<std::uint8_t> half_bytes(col_half.bytes());
    rl::window(full_view, 1U, 0U, 64U, 16U, 16U, col_half, half_bytes);
    const auto half_view = rl::View::open(half_bytes);
    check(half_view.shape() == col_half, "TP2 col-half window opens cleanly");
    bool groups_exact = true;
    for (unsigned r = 0; r < col_half.rows; ++r) {
        for (unsigned g = 0; g < col_half.groups(); ++g) {
            const auto got = half_view.group(0U, r, g);
            const auto exp = full_view.group(1U, r, 16U + g);
            groups_exact = groups_exact && (got.words == exp.words) && (got.scale == exp.scale);
        }
    }
    check(groups_exact, "TP2 col-half window preserves exact codes and scales");

    // Verify full 256-expert bank window_fits for TP2 expert-rank and row-split geometry (no giant allocation).
    const rl::Shape full_expert_down{6144, 2048, 256};
    const rl::Shape full_expert_gate{2048, 6144, 256};
    check(rl::window_fits(full_expert_down, 255U, 3072U, 3072U, 0U, 32U),
          "256-expert 6144x2048 TP2 row-half (3072x2048) window_fits");
    check(rl::window_fits(full_expert_gate, 255U, 1024U, 1024U, 0U, 96U),
          "256-expert 2048x6144 TP2 row-half (1024x6144) window_fits");
    check(!rl::window_fits(full_expert_down, 256U, 0U, 3072U, 0U, 32U),
          "256-expert out-of-range expert index rejected");
}

}  // namespace

int main() {
    try {
        test_shape_acceptance_and_plans();
        test_codec_and_tp2_window_roundtrip();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "glm54_rot_lut225_shape_tests: unexpected exception: %s\n", e.what());
        return 1;
    }
    std::printf("glm54_rot_lut225_shape_tests: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
