#include "core/tp_join.hpp"
#include "core/tp_join_sum.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace {

template <std::size_t N>
bool same_bits(const std::array<float, N>& actual, const std::array<float, N>& expected) {
    for (std::size_t i = 0; i < N; ++i) {
        if (std::bit_cast<std::uint32_t>(actual[i]) != std::bit_cast<std::uint32_t>(expected[i])) {
            std::fprintf(stderr, "TP join differs at output index %zu\n", i);
            return false;
        }
    }
    return true;
}

// Reference single-node finite first-max over a full row (same contract as strix::argmax / enqueue_hip_greedy_rows_device).
strix::core::tp_join::FinitePickResult reference_finite_argmax(const float* row, std::uint32_t vocab) {
    using namespace strix::core::tp_join;
    FinitePick best = finite_pick_empty();
    for (std::uint32_t i = 0U; i < vocab; ++i) {
        best = finite_pick_merge(best, finite_pick_load(row[i], i));
    }
    const std::uint32_t status = best.bad | (best.valid ? 0U : 2U);
    return FinitePickResult{status != 0U ? 0U : best.token, status};
}

// Host simulation of tp_pick_block_finite's 1024-lane strided loop + 512..1 tree reduction + encode_finite_pick.
void simulate_tp_pick_rows_finite(const float* logits, std::uint32_t rows, std::uint32_t count, std::uint32_t stride,
                                  std::uint32_t index0, float* pick_out) {
    using namespace strix::core::tp_join;
    std::array<FinitePick, 1024> shared{};
    for (std::uint32_t r = 0U; r < rows; ++r) {
        const float* row_logits = logits + std::size_t{r} * stride;
        for (std::uint32_t lane = 0U; lane < 1024U; ++lane) {
            FinitePick best = finite_pick_empty();
            for (std::uint32_t i = lane; i < count; i += 1024U) {
                best = finite_pick_merge(best, finite_pick_load(row_logits[i], index0 + i));
            }
            shared[lane] = best;
        }
        for (std::uint32_t s = 512U; s > 0U; s >>= 1U) {
            for (std::uint32_t lane = 0U; lane < s; ++lane) {
                shared[lane] = finite_pick_merge(shared[lane], shared[lane + s]);
            }
        }
        encode_finite_pick(shared[0], pick_out + std::size_t{2U} * r);
    }
}

bool check_split_row_pair(const std::vector<float>& full_row, std::uint32_t split_at, const char* label) {
    using namespace strix::core::tp_join;
    const auto vocab = static_cast<std::uint32_t>(full_row.size());
    const std::uint32_t c0 = split_at;
    const std::uint32_t c1 = vocab - split_at;
    std::array<float, 4> picks{};
    simulate_tp_pick_rows_finite(full_row.data(), 1U, c0, c0, 0U, picks.data());
    simulate_tp_pick_rows_finite(full_row.data() + c0, 1U, c1, c1, c0, picks.data() + 2U);
    const FinitePickResult got = join_finite_picks_row(picks.data(), 2U, 2U, 0U);
    const FinitePickResult want = reference_finite_argmax(full_row.data(), vocab);
    if (got.token != want.token || got.status != want.status) {
        std::fprintf(stderr, "FAIL %s: got {token=%u, status=%u} want {token=%u, status=%u}\n",
                     label, got.token, got.status, want.token, want.status);
        return false;
    }
    return true;
}

bool check_finite_split_argmax() {
    using namespace strix::core::tp_join;
    bool ok = true;

    const float pos_zero = 0.0F;
    const float neg_zero = -0.0F;
    const float sub_pos1 = std::bit_cast<float>(std::uint32_t{0x00000001U});
    const float sub_pos2 = std::bit_cast<float>(std::uint32_t{0x00000002U});
    const float sub_neg1 = std::bit_cast<float>(std::uint32_t{0x80000001U});
    const float sub_neg2 = std::bit_cast<float>(std::uint32_t{0x80000002U});
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float snan = std::bit_cast<float>(std::uint32_t{0x7fa00001U});
    const float neg_nan = std::bit_cast<float>(std::uint32_t{0xffc00001U});
    const float pos_inf = std::numeric_limits<float>::infinity();
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float lowest = std::numeric_limits<float>::lowest();

    // Basic winner on rank 0 / rank 1
    {
        std::vector<float> row(4096U, -5.0F);
        row[123U] = 7.25F;
        row[3000U] = 7.0F;
        ok = check_split_row_pair(row, 2048U, "rank0 winner") && ok;
        row[3000U] = 7.5F;
        ok = check_split_row_pair(row, 2048U, "rank1 winner") && ok;
    }

    // Ties within rank 0, within rank 1, and across ranks (lowest global id wins)
    {
        std::vector<float> row(4096U, -10.0F);
        row[100U] = 3.5F;
        row[1500U] = 3.5F;
        ok = check_split_row_pair(row, 2048U, "tie within rank0") && ok;
        row[100U] = -10.0F;
        row[1500U] = -10.0F;
        row[2100U] = 3.5F;
        row[4000U] = 3.5F;
        ok = check_split_row_pair(row, 2048U, "tie within rank1") && ok;
        row[1999U] = 3.5F;
        ok = check_split_row_pair(row, 2048U, "tie across ranks") && ok;
    }

    // -0.0f vs +0.0f ties in both directions (both zeros map to one key -> lowest id wins)
    {
        std::vector<float> row(4096U, -1.0F);
        row[50U] = neg_zero;
        row[2500U] = pos_zero;
        ok = check_split_row_pair(row, 2048U, "neg_zero rank0 vs pos_zero rank1") && ok;
        row[50U] = pos_zero;
        row[2500U] = neg_zero;
        ok = check_split_row_pair(row, 2048U, "pos_zero rank0 vs neg_zero rank1") && ok;
    }

    // Subnormal ordering across ranks (immune to FTZ)
    {
        std::vector<float> row(4096U, pos_zero);
        row[3001U] = sub_pos1;
        ok = check_split_row_pair(row, 2048U, "sub_pos1 beats pos_zero") && ok;
        row[17U] = sub_pos2;
        ok = check_split_row_pair(row, 2048U, "sub_pos2 beats sub_pos1") && ok;

        std::vector<float> neg_row(4096U, sub_neg2);
        neg_row[2700U] = sub_neg1;
        ok = check_split_row_pair(neg_row, 2048U, "sub_neg1 beats sub_neg2") && ok;
        neg_row[19U] = neg_zero;
        ok = check_split_row_pair(neg_row, 2048U, "neg_zero beats sub_neg1") && ok;
    }

    // All -FLT_MAX -> lowest id 0 wins with status 0
    {
        std::vector<float> row(4096U, lowest);
        ok = check_split_row_pair(row, 2048U, "all -FLT_MAX") && ok;
    }

    // NaN / +Inf / -Inf handling on rank 0, rank 1, both, and all-nonfinite
    {
        for (const float bad : {qnan, snan, neg_nan, pos_inf, neg_inf}) {
            std::vector<float> r0_bad(4096U, 1.0F);
            r0_bad[777U] = bad;
            ok = check_split_row_pair(r0_bad, 2048U, "nonfinite rank0 only") && ok;

            std::vector<float> r1_bad(4096U, 1.0F);
            r1_bad[3333U] = bad;
            ok = check_split_row_pair(r1_bad, 2048U, "nonfinite rank1 only") && ok;

            std::vector<float> both_bad(4096U, 1.0F);
            both_bad[10U] = bad;
            both_bad[4095U] = bad;
            ok = check_split_row_pair(both_bad, 2048U, "nonfinite both ranks mixed") && ok;
        }
        std::vector<float> all_nan(4096U, qnan);
        ok = check_split_row_pair(all_nan, 2048U, "all NaN -> status 3") && ok;
        // Rank 0 all NaN, rank 1 finite -> status 1 (bad + valid)
        std::vector<float> half_nan(4096U, 2.0F);
        for (std::size_t i = 0; i < 2048U; ++i) half_nan[i] = qnan;
        ok = check_split_row_pair(half_nan, 2048U, "rank0 all NaN rank1 finite -> status 1") && ok;
    }

    // Empty slices (count == 0 on one rank or both)
    {
        std::vector<float> empty_row;
        ok = check_split_row_pair(empty_row, 0U, "both ranks empty -> status 2") && ok;
        std::vector<float> one_side{1.0F, 4.0F, 2.0F};
        ok = check_split_row_pair(one_side, 0U, "rank0 empty rank1 finite") && ok;
        ok = check_split_row_pair(one_side, 3U, "rank0 finite rank1 empty") && ok;
    }

    // Multi-row R = 1..8 packed TP2 gather (4 * R floats, rank_stride = 2 * R) with mixed cases + randomized fuzz
    std::mt19937 rng(0x485934U);
    std::uniform_real_distribution<float> dist(-4.0F, 4.0F);
    for (std::uint32_t R = 1U; R <= 8U; ++R) {
        constexpr std::uint32_t vocab = 4096U;
        constexpr std::uint32_t half = vocab / 2U;
        std::vector<float> full(std::size_t{R} * vocab);
        std::vector<float> rank0(std::size_t{R} * half), rank1(std::size_t{R} * half);
        for (std::uint32_t r = 0U; r < R; ++r) {
            float* row = full.data() + std::size_t{r} * vocab;
            for (std::uint32_t j = 0U; j < vocab; ++j) row[j] = dist(rng);
            // Plant diverse per-row cases
            if (r == 1U) {  // cross-rank tie
                row[12U] = 9.0F;
                row[half + 5U] = 9.0F;
            } else if (r == 2U) {  // NaN on rank 1 only
                row[half + 1234U] = qnan;
            } else if (r == 3U) {  // +Inf on rank 0 only
                row[1025U] = pos_inf;
            } else if (r == 4U) {  // -0.0 / +0.0 tie across ranks
                for (std::uint32_t j = 0U; j < vocab; ++j) row[j] = -1.0F;
                row[half - 1U] = neg_zero;
                row[half] = pos_zero;
            } else if (r == 5U) {  // subnormal winner on rank 1
                for (std::uint32_t j = 0U; j < vocab; ++j) row[j] = pos_zero;
                row[half + 777U] = sub_pos1;
            } else if (r == 6U) {  // all NaN
                for (std::uint32_t j = 0U; j < vocab; ++j) row[j] = neg_nan;
            }
            for (std::uint32_t j = 0U; j < half; ++j) {
                rank0[std::size_t{r} * half + j] = row[j];
                rank1[std::size_t{r} * half + j] = row[half + j];
            }
        }
        // Simulate TP2 tp.pick gather buffer [2][2 * R]
        std::vector<float> tp_pick(std::size_t{4U} * R, 0.0F);
        simulate_tp_pick_rows_finite(rank0.data(), R, half, half, 0U, tp_pick.data());
        simulate_tp_pick_rows_finite(rank1.data(), R, half, half, half, tp_pick.data() + std::size_t{2U} * R);
        for (std::uint32_t r = 0U; r < R; ++r) {
            const FinitePickResult got = join_finite_picks_row(tp_pick.data(), 2U, 2U * R, r);
            const FinitePickResult want = reference_finite_argmax(full.data() + std::size_t{r} * vocab, vocab);
            if (got.token != want.token || got.status != want.status) {
                std::fprintf(stderr, "FAIL multi-row R=%u row=%u: got {%u, %u} want {%u, %u}\n",
                             R, r, got.token, got.status, want.token, want.status);
                ok = false;
            }
        }
    }

    return ok;
}

}  // namespace

int main() {
    using namespace strix::core::tp_join;
    constexpr std::uint32_t rows = 2, cols = 3, width = 7, col0 = 2;
    constexpr std::uint32_t count = rows * cols;
    const std::array<float, count> a{1.0F, -0.0F, 0x1p24F, -2.0F, 3.0F, 0.0F};
    const std::array<float, count> b{0x1p-24F, -0.0F, -0x1p24F, 5.0F, -0x1p-22F, -0.0F};

    std::array<float, count + 1> flat{};
    flat.fill(17.0F);
    auto flat_ref = flat;
    for (std::uint32_t i = 0; i <= count; ++i) {
        if (i < count) flat_ref[i] = a[i] + b[i];
        join_sum_at(a.data(), b.data(), flat.data(), i, Sum{count});
    }

    std::array<float, rows * width> chunk{};
    chunk.fill(17.0F);
    auto chunk_ref = chunk;
    for (std::uint32_t i = 0; i <= count; ++i) {
        if (i < rows * cols) chunk_ref[std::size_t{i / cols} * width + col0 + i % cols] = a[i] + b[i];
        join_sum_at(a.data(), b.data(), chunk.data(), i, SumColumns{rows, cols, col0, width});
    }
    // Pack / place of a column slice: the index the private Engram / staged-ready copies used,
    // full[(i / half) * stride + first + i % half], for every element and one past the end (guard).
    bool slices = true;
    const std::array<std::array<std::uint32_t, 4>, 4> shapes{{{1, 1, 0, 1}, {3, 4, 4, 8}, {5, 3, 0, 7}, {2, 7, 9, 16}}};
    for (const auto& s : shapes) {
        const std::uint32_t r = s[0], half = s[1], first = s[2], stride = s[3];
        std::array<float, 128> full{}, packed{}, back{}, back_ref{};
        for (std::size_t k = 0; k < full.size(); ++k) full[k] = static_cast<float>(k) * 0.5F - 3.0F;
        packed.fill(-1.0F);
        back.fill(17.0F);
        back_ref.fill(17.0F);
        for (std::uint32_t i = 0; i <= r * half; ++i) {
            pack_at(full.data(), packed.data(), i, Columns{r, half, first, stride});
            place_at(full.data(), back.data(), i, Columns{r, half, first, stride});
        }
        for (std::uint32_t i = 0; i < r * half; ++i) {
            const std::size_t at = std::size_t{i / half} * stride + first + i % half;
            back_ref[at] = full[i];
            if (std::bit_cast<std::uint32_t>(packed[i]) != std::bit_cast<std::uint32_t>(full[at])) slices = false;
        }
        if (std::bit_cast<std::uint32_t>(packed[r * half]) != std::bit_cast<std::uint32_t>(-1.0F)) slices = false;  // guard
        if (!same_bits(back, back_ref)) slices = false;
    }
    if (!slices) std::fprintf(stderr, "TP pack / place differs from the slice index\n");
    const bool split_ok = check_finite_split_argmax();
    return same_bits(flat, flat_ref) && same_bits(chunk, chunk_ref) && slices && split_ok ? 0 : 1;
}
