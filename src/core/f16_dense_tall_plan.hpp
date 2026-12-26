#pragma once
// Shared Wave32 small-M CTA geometry and column-tile planner for f16_dense_tall::core<TC>.
// SDK-free pure host/constexpr policy: enforces legal stager thread counts (32 * waves >= 16 * tc)
// and chooses tight row-wave counts (16/32/48/64/80/96/128/256 rows per CTA) plus CU-filling
// column-tile widths so small-M launches avoid idle row-wave padding and narrow-N CU starvation.

#include <cstdint>

namespace strix::core::f16_dense_tall {

// Legal Wave32 CTA staging check for core<TC>:
//   - waves in [1, 32] (Wave32 blockDim.x = 32 * waves <= 1024)
//   - tc in {1, 2, 4, 8, 16}
//   - 32 * waves >= 16 * tc (every output column in the CTA has a dedicated stager thread)
[[nodiscard]] constexpr bool legal_cta_geometry(unsigned waves, unsigned tc) noexcept {
    return waves >= 1U && waves <= 32U &&
           (tc == 1U || tc == 2U || tc == 4U || tc == 8U || tc == 16U) &&
           (32U * waves >= 16U * tc);
}

// Widest supported column-tile width legal for `waves` Wave32 waves.
[[nodiscard]] constexpr unsigned max_legal_tc_for_waves(unsigned waves) noexcept {
    if (waves >= 8U) return 16U;
    if (waves >= 4U) return 8U;
    if (waves >= 2U) return 4U;
    if (waves >= 1U) return 2U;
    return 0U;
}

// Tight Wave32 row-wave count for small-M dense GEMMs (BM = 16 * waves rows/CTA):
// keeps single-pass weight streaming (gx == 1) for M <= 128 while removing dead
// row-wave padding at M in [1..16], [33..48], [65..80], and [81..96].
[[nodiscard]] constexpr unsigned small_m_waves(unsigned rows) noexcept {
    if (rows <= 16U) return 1U;
    if (rows <= 32U) return 2U;
    if (rows <= 48U) return 3U;
    if (rows <= 64U) return 4U;
    if (rows <= 80U) return 5U;
    if (rows <= 96U) return 6U;
    if (rows >= 256U) return 16U;
    return 8U;
}

// Legacy wave count selector (2 / 4 / 8 / 16 waves = 32 / 64 / 128 / 256 rows).
[[nodiscard]] constexpr unsigned default_m_waves(unsigned rows) noexcept {
    if (rows <= 32U) return 2U;
    if (rows <= 64U) return 4U;
    if (rows >= 256U) return 16U;
    return 8U;
}

struct SmallMTilePlan {
    unsigned waves = 0U;        // Wave32 waves per CTA (BM = 16 * waves rows)
    unsigned gx = 0U;           // row blocks = ceil(rows / (16 * waves))
    unsigned full_tc = 0U;      // column-tile width of main launch (0 if none)
    unsigned full_blocks = 0U;  // grid.x (column blocks) of main launch
    unsigned tail_tc = 0U;      // column-tile width of remainder launch (0 if none)
    unsigned tail_blocks = 0U;  // grid.x (column blocks) of remainder launch
    unsigned tail_tile0 = 0U;   // starting column tile index of remainder launch
};

// Plan (waves, gx, full_tc, tail_tc) for a matrix of `rows` x (16 * `tiles`) outputs.
//   max_tc      : caller's upper bound on TC (e.g. LDS limit; clamped to legal staging width)
//   target_ctas : minimum desired total CTAs (col_blocks * gx) before shrinking TC down toward 4
[[nodiscard]] constexpr SmallMTilePlan plan_small_m(
    unsigned tiles, unsigned rows, unsigned max_tc = 16U, unsigned target_ctas = 16U) noexcept {
    SmallMTilePlan p{};
    if (tiles == 0U || rows == 0U || max_tc == 0U) return p;

    p.waves = small_m_waves(rows);
    const unsigned bm = 16U * p.waves;
    p.gx = (rows + bm - 1U) / bm;

    // Largest supported TC respecting both caller's max_tc and CTA stager count (32 * waves >= 16 * tc).
    const unsigned stage_cap = max_legal_tc_for_waves(p.waves);
    const unsigned raw_cap = max_tc < stage_cap ? max_tc : stage_cap;
    unsigned cap_tc = 1U;
    if (raw_cap >= 16U) cap_tc = 16U;
    else if (raw_cap >= 8U) cap_tc = 8U;
    else if (raw_cap >= 4U) cap_tc = 4U;
    else if (raw_cap >= 2U) cap_tc = 2U;

    unsigned tc = cap_tc;
    // Avoid CU starvation on narrow output widths when gx is small: step TC down (16 -> 8 -> 4)
    // while keeping tc >= 4 so A-fragment reuse remains strong when cap_tc >= 4.
    while (tc > 4U && (tiles / tc) * p.gx < target_ctas) {
        tc >>= 1U;
    }
    // Never choose full_tc wider than total available tiles.
    while (tc > 1U && tiles < tc) {
        tc >>= 1U;
    }

    p.full_tc = tc;
    p.full_blocks = tiles / tc;
    const unsigned rest = tiles % tc;
    if (rest == 0U) return p;

    p.tail_tile0 = p.full_blocks * tc;
    // Choose a tight remainder width <= min(cap_tc, tc / 2) to minimize dead column tiles.
    unsigned ttc = (rest <= 2U) ? 1U : ((rows <= 256U || rest <= 5U) ? 2U : 4U);
    while (ttc > cap_tc || (tc > 1U && ttc >= tc)) {
        ttc >>= 1U;
    }
    if (ttc == 0U) ttc = 1U;
    p.tail_tc = ttc;
    p.tail_blocks = (rest + ttc - 1U) / ttc;
    return p;
}

}  // namespace strix::core::f16_dense_tall
