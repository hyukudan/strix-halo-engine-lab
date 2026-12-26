// Host unit tests for shared Wave32 small-M tall-GEMM tile planning (src/core/f16_dense_tall_plan.hpp)
// and shared cost-aware MoE TP/EP overlap partitioning (include/strix/moe/overlap_partition.hpp).

#include "core/f16_dense_tall_plan.hpp"
#include "strix/moe/overlap_partition.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <vector>

namespace tall = strix::core::f16_dense_tall;
namespace moe = strix::moe;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg, unsigned a = 0U, unsigned b = 0U) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s (a=%u, b=%u)\n", msg, a, b);
        ++g_failures;
    }
}

void test_cta_geometry_legality() {
    // Wave32 staging law: 32 * waves >= 16 * tc, tc in {1, 2, 4, 8, 16}, waves in [1, 32].
    check(!tall::legal_cta_geometry(0U, 1U), "0 waves must be rejected");
    check(!tall::legal_cta_geometry(33U, 1U), "33 waves (>1024 threads) must be rejected");
    check(!tall::legal_cta_geometry(4U, 3U), "unsupported TC=3 must be rejected");
    check(!tall::legal_cta_geometry(4U, 6U), "unsupported TC=6 must be rejected");

    // 1 wave (32 threads): TC=1,2 legal; TC>=4 illegal
    check(tall::legal_cta_geometry(1U, 1U), "W=1 TC=1 legal");
    check(tall::legal_cta_geometry(1U, 2U), "W=1 TC=2 legal");
    check(!tall::legal_cta_geometry(1U, 4U), "W=1 TC=4 illegal (64 > 32)");

    // 3 waves (96 threads, 48 rows): TC=1,2,4 legal; TC=8,16 ILLEGAL (no illegal 3-wave staging!)
    check(tall::legal_cta_geometry(3U, 1U), "W=3 TC=1 legal");
    check(tall::legal_cta_geometry(3U, 2U), "W=3 TC=2 legal");
    check(tall::legal_cta_geometry(3U, 4U), "W=3 TC=4 legal (64 <= 96)");
    check(!tall::legal_cta_geometry(3U, 8U), "W=3 TC=8 illegal (128 > 96)");
    check(!tall::legal_cta_geometry(3U, 16U), "W=3 TC=16 illegal (256 > 96)");

    // 5 waves (160 threads, 80 rows) and 6 waves (192 threads, 96 rows): TC<=8 legal; TC=16 illegal
    check(tall::legal_cta_geometry(5U, 4U), "W=5 TC=4 legal");
    check(tall::legal_cta_geometry(5U, 8U), "W=5 TC=8 legal (128 <= 160)");
    check(!tall::legal_cta_geometry(5U, 16U), "W=5 TC=16 illegal (256 > 160)");
    check(tall::legal_cta_geometry(6U, 8U), "W=6 TC=8 legal (128 <= 192)");
    check(!tall::legal_cta_geometry(6U, 16U), "W=6 TC=16 illegal (256 > 192)");

    // 8 and 16 waves: all TC up to 16 legal
    check(tall::legal_cta_geometry(8U, 16U), "W=8 TC=16 legal");
    check(tall::legal_cta_geometry(16U, 16U), "W=16 TC=16 legal");
}

void test_small_m_tile_plans() {
    // Exhaustive legality & exact tile coverage sweep over rows 1..300 and tiles 1..448
    for (unsigned rows : {1U, 9U, 16U, 17U, 32U, 33U, 40U, 48U, 49U, 64U, 65U, 72U, 80U, 81U, 96U, 97U, 112U, 128U, 129U, 200U, 255U, 256U, 300U}) {
        for (unsigned tiles : {1U, 2U, 3U, 4U, 5U, 7U, 8U, 13U, 16U, 31U, 64U, 96U, 160U, 168U, 224U, 256U, 448U}) {
            const auto pl = tall::plan_small_m(tiles, rows);
            check(pl.waves >= 1U && pl.gx >= 1U, "non-empty waves/gx", rows, tiles);
            check(pl.gx * 16U * pl.waves >= rows, "row grid covers all rows", rows, tiles);
            check(tall::legal_cta_geometry(pl.waves, pl.full_tc), "full_tc legal for waves", pl.waves, pl.full_tc);
            const unsigned covered_full = pl.full_blocks * pl.full_tc;
            check(covered_full <= tiles, "full launch does not exceed tiles", covered_full, tiles);
            if (pl.tail_blocks > 0U) {
                check(tall::legal_cta_geometry(pl.waves, pl.tail_tc), "tail_tc legal for waves", pl.waves, pl.tail_tc);
                check(pl.tail_tile0 == covered_full, "tail starts right after full launch", pl.tail_tile0, covered_full);
                const unsigned covered_total = covered_full + pl.tail_blocks * pl.tail_tc;
                check(covered_total >= tiles && covered_total < tiles + pl.tail_tc, "exact tail coverage", covered_total, tiles);
            } else {
                check(covered_full == tiles, "full launch covers all tiles when no tail", covered_full, tiles);
            }
            // Single-pass weight reuse for M <= 128
            if (rows <= 128U) {
                check(pl.gx == 1U, "single weight pass for M <= 128", rows, pl.gx);
            }
        }
    }

    // Key small-M regression points:
    // 1. M=40 (in 33..48): W=3 (48 rows, 0 idle waves vs 25% idle at W=4), TC=4
    {
        const auto w1 = tall::plan_small_m(448U, 40U);
        const auto w2 = tall::plan_small_m(96U, 40U);
        check(w1.waves == 3U && w1.full_tc == 4U && w1.full_blocks == 112U && w1.tail_blocks == 0U, "M=40 W1", w1.waves, w1.full_tc);
        check(w2.waves == 3U && w2.full_tc == 4U && w2.full_blocks == 24U && w2.tail_blocks == 0U, "M=40 W2", w2.waves, w2.full_tc);
    }
    // 2. M=80 (in 65..80): W=5 (80 rows, 0 idle waves vs 37.5% idle at W=8/128 rows!)
    //    W1 (448 tiles) -> TC=8 (56 CTAs); W2 (96 tiles) -> TC=4 (24 CTAs vs 6 at TC=16!)
    {
        const auto w1 = tall::plan_small_m(448U, 80U);
        const auto w2 = tall::plan_small_m(96U, 80U);
        check(w1.waves == 5U && w1.full_tc == 8U && w1.full_blocks == 56U && w1.tail_blocks == 0U, "M=80 W1", w1.waves, w1.full_tc);
        check(w2.waves == 5U && w2.full_tc == 4U && w2.full_blocks == 24U && w2.tail_blocks == 0U, "M=80 W2", w2.waves, w2.full_tc);
    }
    // 3. M=96 (in 81..96): W=6 (96 rows, 0 idle waves vs 25% idle at W=8/128 rows)
    {
        const auto w1 = tall::plan_small_m(168U, 96U);  // odd multiple of 128 compact hidden (2688)
        const auto w2 = tall::plan_small_m(96U, 96U);
        check(w1.waves == 6U && w1.full_tc == 8U && w1.full_blocks == 21U && w1.tail_blocks == 0U, "M=96 compact W1 no tail", w1.waves, w1.full_tc);
        check(w2.waves == 6U && w2.full_tc == 4U && w2.full_blocks == 24U && w2.tail_blocks == 0U, "M=96 W2", w2.waves, w2.full_tc);
    }
    // 4. M=12 (in 9..16): W=1 (16 rows, 0 idle waves vs 50% idle at W=2), TC=2 (48 CTAs on W2!)
    {
        const auto w2 = tall::plan_small_m(96U, 12U);
        check(w2.waves == 1U && w2.full_tc == 2U && w2.full_blocks == 48U && w2.tail_blocks == 0U, "M=12 W2", w2.waves, w2.full_tc);
    }
    // 5. M=120 (in 97..128): W=8, narrow W2 steps down from TC=16 (6 CTAs) to TC=4 (24 CTAs)
    {
        const auto w1 = tall::plan_small_m(448U, 120U);
        const auto w2 = tall::plan_small_m(96U, 120U);
        check(w1.waves == 8U && w1.full_tc == 16U && w1.full_blocks == 28U && w1.tail_blocks == 0U, "M=120 W1", w1.waves, w1.full_tc);
        check(w2.waves == 8U && w2.full_tc == 4U && w2.full_blocks == 24U && w2.tail_blocks == 0U, "M=120 W2", w2.waves, w2.full_tc);
    }
}

void test_cost_overlap_partition() {
    const moe::ExpertCostModel model{};
    check(moe::estimate_expert_cost(0U, 7168U, model) == 0U, "0 tokens -> 0 cost");
    check(moe::estimate_expert_cost(32U, 0U, model) == 0U, "0 active_hidden -> 0 cost");
    check(moe::estimate_expert_cost(16U, 7168U, model) < moe::estimate_expert_cost(80U, 7168U, model),
          "cost increases with tokens");
    check(moe::estimate_expert_cost(40U, 2048U, model) < moe::estimate_expert_cost(40U, 7168U, model),
          "cost increases with active_hidden");
    // Weight-pass step: 128 tokens = 1 pass, 140 tokens = 2 passes
    check(moe::expert_weight_passes(128U) == 1U, "128 tokens -> 1 weight pass");
    check(moe::expert_weight_passes(140U) == 2U, "140 tokens -> 2 weight passes");

    // Skewed diverse routing: 64 experts with 16 tokens vs 16 experts with 64 tokens
    // Equal raw tokens (1024 vs 1024), but left 64 experts stream 4x more weight matrices!
    std::vector<std::uint64_t> skewed(80U, 0U);
    for (unsigned i = 0U; i < 64U; ++i) skewed[i] = moe::estimate_expert_cost(16U, 7168U, model);
    for (unsigned i = 64U; i < 80U; ++i) skewed[i] = moe::estimate_expert_cost(64U, 7168U, model);
    const auto sp = moe::partition_two_way_cost(skewed);
    check(sp.split_index > 40U && sp.split_index < 50U, "skewed split moves left of raw-token cut 64", sp.split_index, 64U);
    const std::uint64_t diff = sp.left_cost >= sp.right_cost ? (sp.left_cost - sp.right_cost) : (sp.right_cost - sp.left_cost);
    check(diff * 20U < sp.total_cost, "skewed split achieves <5% imbalance");

    // Variable compact alive_counts: 32 wide experts (5120) + 32 narrow experts (2048), same 40 tokens each
    std::vector<std::uint64_t> compact(64U, 0U);
    for (unsigned i = 0U; i < 32U; ++i) compact[i] = moe::estimate_expert_cost(40U, 5120U, model);
    for (unsigned i = 32U; i < 64U; ++i) compact[i] = moe::estimate_expert_cost(40U, 2048U, model);
    const auto csp = moe::partition_two_way_cost(compact);
    check(csp.split_index >= 20U && csp.split_index <= 25U, "compact split accounts for alive_counts", csp.split_index, 32U);
    const std::uint64_t cdiff = csp.left_cost >= csp.right_cost ? (csp.left_cost - csp.right_cost) : (csp.right_cost - csp.left_cost);
    check(cdiff * 15U < csp.total_cost, "compact split achieves tight balance");

    // Overshoot avoidance: [980, 500, 520] -> total 2000, split at index 1 gives 980 vs 1020 (diff=40)
    // instead of index 2 giving 1480 vs 520 (diff=960)
    const std::array<std::uint64_t, 3> over{980U, 500U, 520U};
    const auto osp = moe::partition_two_way_cost(over);
    check(osp.split_index == 1U && osp.left_cost == 980U && osp.right_cost == 1020U,
          "overshoot avoided", osp.split_index, unsigned(osp.left_cost));

    // Edge cases: empty, all-zero, single active expert
    const auto empty_sp = moe::partition_two_way_cost({});
    check(empty_sp.split_index == 0U && empty_sp.total_cost == 0U, "empty split");
    const std::array<std::uint64_t, 4> zeros{0U, 0U, 0U, 0U};
    const auto zero_sp = moe::partition_two_way_cost(zeros);
    check(zero_sp.split_index == 0U && zero_sp.total_cost == 0U, "all-zero split");
    const std::array<std::uint64_t, 4> one{0U, 0U, 500U, 0U};
    const auto one_sp = moe::partition_two_way_cost(one);
    check(one_sp.split_index == 3U && one_sp.left_cost == 500U && one_sp.right_cost == 0U, "single active expert");

    // Overflow-safe chunk target monotonicity
    const std::uint64_t big = 1ULL << 50;
    std::uint64_t prev = 0U;
    for (std::size_t c = 0U; c < 8U; ++c) {
        const std::uint64_t t = moe::cost_chunk_target(big, c, 8U);
        check(t > prev && t <= big, "monotonic overflow-safe chunk target", unsigned(c), 8U);
        prev = t;
    }
    check(prev == big, "final chunk target equals range_cost");
}

}  // namespace

int main() {
    test_cta_geometry_legality();
    test_small_m_tile_plans();
    test_cost_overlap_partition();
    if (g_failures != 0) {
        std::fprintf(stderr, "f16_dense_tall_smallm_plan_tests: %d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("f16_dense_tall_smallm_plan_tests: ok");
    return 0;
}
