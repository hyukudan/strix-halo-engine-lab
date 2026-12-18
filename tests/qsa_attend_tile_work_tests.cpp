// Work model of the batched eight-head QSA prefill attend per tile height (strix::QsaAttendTileWork,
// include/strix/qsa_prefill_stage_plan.hpp): the eight-row tile (qsa_attend_tr8) runs every chunk of the union of its
// eight rows on four wave pairs, the two four-row tiles of the same rows run their own unions on two wave pairs each.
// Checked here: the geometry matches the launched forms, the half masks recover the half-height unions from the union
// pairs the device builds (the counts STRIX_QPF2K_QSA_UNION_STATS reports), and over random selections the eight-row
// tile never runs fewer compute steps than the two four-row tiles and never saves more than half of the chunk fetches.
#include "strix/qsa_prefill_stage_plan.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; }
}
using Work = strix::QsaAttendTileWork;
using Selection = std::vector<std::set<unsigned>>;  // per row: selected block IDs

// The union pairs union_body writes for rows [r0, r0 + rows): ascending block, membership bit r of row r0 + r.
std::map<unsigned, unsigned> union_pairs(const Selection& rows, unsigned r0, unsigned n) {
    std::map<unsigned, unsigned> pairs;
    for (unsigned r = 0; r < n; ++r)
        for (const unsigned b : rows[r0 + r]) pairs[b] |= 1U << r;
    return pairs;
}
unsigned union_size(const Selection& rows, unsigned r0, unsigned n) {
    return static_cast<unsigned>(union_pairs(rows, r0, n).size());
}

// Selections shaped like the QSA prefill rows of one eight-row tile: the sink block, a local window ending at the row's
// own block, and top-k blocks drawn from a pool shared by the tile (probability `shared`) or private to the row.
Selection qsa_like(std::mt19937& rng, unsigned first_token, unsigned topk, unsigned window, double shared) {
    Selection rows(8);
    const unsigned blocks = (first_token + 8U + 3U) / 4U;
    std::uniform_int_distribution<unsigned> any(0U, blocks - 1U);
    std::vector<unsigned> pool(topk);
    for (auto& b : pool) b = any(rng);
    std::bernoulli_distribution from_pool(shared);
    std::uniform_int_distribution<unsigned> pick(0U, topk - 1U);
    for (unsigned r = 0; r < 8U; ++r) {
        const unsigned own = (first_token + r) / 4U;
        auto& s = rows[r];
        s.insert(0U);
        for (unsigned w = 0; w < window && w <= own; ++w) s.insert(own - w);
        // Bounded draws (the pool may hold no block at or before this row's own); the rest from the row's prefix.
        std::uniform_int_distribution<unsigned> prefix(0U, own);
        for (unsigned draw = 0; draw < 4U * topk && s.size() < topk + window + 1U; ++draw) {
            const unsigned b = from_pool(rng) ? pool[pick(rng)] : any(rng);
            if (b <= own) s.insert(b);
        }
        while (s.size() < topk + window + 1U && s.size() < own + 1U) s.insert(prefix(rng));
    }
    return rows;
}

void geometry() {
    using EightRow = strix::QsaAttendEightRowTile;
    check(Work::wave_pairs(EightRow::rows) == EightRow::wave_groups, "TR=8 wave pairs are the launched G=4");
    check(Work::wave_pairs(4U) == 2U, "TR=4 eight-head wave pairs are the launched G=2");
    for (const unsigned rows : {4U, 8U})
        check(Work::wave_pairs(rows) * 16U == 8U * rows, "wave pairs x 16 columns cover 8 heads x rows once");
    check(Work::chunks(0U) == 0U && Work::chunks(1U) == 1U && Work::chunks(4U) == 1U && Work::chunks(5U) == 2U,
        "a chunk is four union blocks, the last one padded");
    check(Work::half_mask(8U, false) == 0x0FU && Work::half_mask(8U, true) == 0xF0U, "eight-row halves are rows 0-3, 4-7");
    check(Work::half_mask(4U, false) == 0x3U && Work::half_mask(4U, true) == 0xCU, "four-row halves are rows 0-1, 2-3");
    check((Work::half_mask(8U, false) | Work::half_mask(8U, true)) == 0xFFU &&
        (Work::half_mask(8U, false) & Work::half_mask(8U, true)) == 0U, "the halves partition the tile's rows");
    // Closed forms: identical halves cost no extra compute and halve the fetches; disjoint halves double the compute.
    check(Work::compute_ratio(8U, 512U, 512U, 512U) == 1.0 && Work::fetch_ratio(512U, 512U, 512U) == 0.5,
        "identical halves: same compute, half the chunk fetches");
    check(Work::compute_ratio(8U, 1024U, 512U, 512U) == 2.0 && Work::fetch_ratio(1024U, 512U, 512U) == 1.0,
        "disjoint halves: twice the compute, the same chunk fetches");
    check(Work::compute_steps(8U, 640U) == 4ULL * 160ULL && Work::compute_steps(4U, 512U) == 2ULL * 128ULL,
        "compute steps are wave pairs x chunks");
}

// The half masks over the device's union pairs give the half-height tiles' own unions (union_stats_add).
void half_unions_from_pairs(std::mt19937& rng) {
    for (unsigned trial = 0; trial < 200U; ++trial) {
        const auto rows = qsa_like(rng, 64U + 37U * trial, 64U + trial % 128U, 8U, 0.1 * (trial % 10U));
        for (const unsigned tr : {4U, 8U}) {
            const auto pairs = union_pairs(rows, 0U, tr);
            unsigned lower = 0U, upper = 0U;
            for (const auto& [block, bits] : pairs) {
                (void)block;
                lower += (bits & Work::half_mask(tr, false)) != 0U ? 1U : 0U;
                upper += (bits & Work::half_mask(tr, true)) != 0U ? 1U : 0U;
            }
            check(lower == union_size(rows, 0U, tr / 2U) && upper == union_size(rows, tr / 2U, tr / 2U),
                "half masks recover the half-height unions");
        }
    }
}

// Over random selections: TR=8 compute >= the two TR=4 tiles' compute, and its fetches are in [1/2, 1] of theirs.
void eight_rows_never_compute_less(std::mt19937& rng) {
    double worst_fetch = 1.0, best_compute = 2.0;
    for (unsigned trial = 0; trial < 2000U; ++trial) {
        const double shared = static_cast<double>(trial % 11U) / 10.0;
        const auto rows = qsa_like(rng, 4U * (trial % 2048U) + 8U * (trial / 2048U), 16U + trial % 500U, trial % 33U, shared);
        const unsigned u8 = union_size(rows, 0U, 8U), ua = union_size(rows, 0U, 4U), ub = union_size(rows, 4U, 4U);
        check(u8 >= std::max(ua, ub) && u8 <= ua + ub, "the eight-row union lies between its halves' max and sum");
        const unsigned long long tr8 = Work::compute_steps(8U, u8);
        const unsigned long long tr4 = Work::compute_steps(4U, ua) + Work::compute_steps(4U, ub);
        check(tr8 >= tr4, "TR=8 never runs fewer compute steps than the two TR=4 tiles");
        check(Work::compute_ratio(8U, u8, ua, ub) == static_cast<double>(tr8) / static_cast<double>(tr4),
            "compute_ratio is TR=8 steps over TR=4 steps");
        const double fetch = Work::fetch_ratio(u8, ua, ub);
        check(fetch >= 0.5 && fetch <= 1.0, "TR=8 saves at most half of the chunk fetches");
        check(Work::compute_ratio(8U, u8, ua, ub) <= 2.0 * fetch + 1e-12 && Work::compute_ratio(8U, u8, ua, ub) >= 2.0 * fetch - 1e-12,
            "eight-head form: compute ratio = 2 x fetch ratio");
        worst_fetch = std::min(worst_fetch, fetch);
        best_compute = std::min(best_compute, Work::compute_ratio(8U, u8, ua, ub));
    }
    check(best_compute >= 1.0 && worst_fetch >= 0.5, "bounds over the sweep");
    std::printf("tile work sweep: min TR=8/TR=4 compute ratio %.4f, min fetch ratio %.4f\n", best_compute, worst_fetch);
}
}  // namespace

int main() {
    std::mt19937 rng(0x5eedU);
    geometry();
    half_unions_from_pairs(rng);
    eight_rows_never_compute_less(rng);
    if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    std::printf("qsa attend tile work tests passed\n");
    return 0;
}
