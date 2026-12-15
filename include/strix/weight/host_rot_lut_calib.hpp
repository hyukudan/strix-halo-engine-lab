#pragma once
// Calibrated packing into the rotated micro-tiered rows of strix/weight/formats/rot_lut_g32.hpp (rot-lut4-g32-v1 /
// rot-lut6-g32-v1), host only, any model. Everything here works in the rotated basis: the caller passes W' = W R^T
// (core::iu4r::rotate_rows on the weight rows) and the second moments of the rotated inputs H' = R H R^T
// (core::iu4r::rotate_moments), straight from the BF16 source weights; no intermediate quantised copy is read.
//
// Pieces, each usable alone:
//   fit_table                 the per-tensor level table: a generalised-Gaussian Lloyd-Max grid whose shape matches the
//                             kurtosis of the group-normalised weights, then least-squares level updates on sampled
//                             rows (512 by default, spread evenly over the rows ordered by norm), weighted by the
//                             input energies diag(H') when they are given.
//   verified_inverse_factor   damped H', its upper factor U (H'^-1 = U^T U) and the checked identity
//                             max |U^T U H' - I| < 1e-5 (throws otherwise: a transposed or ill-conditioned factor never
//                             reaches the coder). An input that never fired (zero diagonal) takes the mean diagonal
//                             of the inputs that did, so it neither vanishes nor raises the damping of the others.
//   quantise                  per row: (S) the start scale, the best of scale_points values from peak / top level
//                             down to 2^-1/2 of it under the diagonal-weighted nearest-level error (a smaller scale
//                             clips the peak and tightens the grid of every group); (A) error-fed coding in ascending
//                             K through U (each input's rounding error is fed forward to the inputs not yet coded),
//                             the tier of a group chosen when the group is reached; the nearest-level coding at the
//                             same scale and at peak / top level are coded too and the start is the one with the
//                             least output error (rtn_guard: the result is never worse than plain nearest-level
//                             coding); (B) the closed-form H'-weighted refit of the row scale and the joint refit of
//                             every group: for each of the sixteen tiers the group's 32 codes are picked again
//                             against the output error and the exact change of the error decides; (C) coordinate
//                             descent sweeps in descending input energy, each step accepted only when it lowers the
//                             output error. (B) and (C) alternate cd_sweeps times and the output error never rises
//                             from one stage to the next (RowTrace records it). The joint refit takes the larger
//                             first step but its stages can settle above those of the refit that keeps the codes, so
//                             the row runs both from the same start and keeps the lower one (frozen_guard: no row
//                             ends above the code-keeping refit; the stages of a row cost twice).
//   RoutedConeMoments         per-expert moments of a routed bank, weighted by the squared gate, shrunk towards the
//                             bank's pooled moments: H_e = n / (n + tau) H~_e + tau / (n + tau) H~_pool + damp I, with
//                             H~ scaled to a unit mean diagonal. Any bank (gate, up or down) feeds it its own inputs.
//   iso_var_factor            the row-scale correction (w^T H w / q^T H q)^(alpha / 2) restoring the output variance
//                             of a coded row (the vocabulary head); iso_var_head applies it within
//                             [kIsoVarMin, kIsoVarMax], so a row whose energies are poorly estimated moves its logit
//                             by a bounded factor.
//   stream_routed_bank        the same moments for a bank too large to hold at once: expert windows sized from a byte
//                             budget that also reserves the inverse factor's working set, the calibration rows replayed
//                             once per window (each replay checked against the first by row count and checksum), one
//                             shrunk matrix alive at a time.
// Without moments the coder runs with H' = I (nearest level, refit of scales and tiers under the plain squared error).
// The result never depends on the thread count nor on the instruction set: the element-wise loops (axpy forms) run as
// separate multiply and add on 2, 4 or 8 doubles at a time, every reduction keeps its sequential order, and no
// multiply-add is fused. STRIX_ROT_LUT_CALIB_SCALAR selects the plain loops instead of the dispatched ones.
// Contraction. Every sum below chooses stored bytes, so a fused multiply-add would change the image wherever the target
// has one (x86-64-v3, -march=native, aarch64). The body of this header turns contraction off itself (Clang:
// STDC FP_CONTRACT OFF, honoured unless the build passes -ffp-contract=fast; GCC: optimize("fp-contract=off")) and holds
// no sum inside a standard algorithm, whose body would follow the flags of its own header. core::gptq::cholesky_lower
// (core/iu4_gptq.hpp) is outside that scope: every target that includes this header builds with -ffp-contract=off
// (/fp:strict under MSVC), and the strix-rot-lut-calib-fma-hash test compares the image of a build with FMA available
// against the baseline one.
#include "core/iu4_gptq.hpp"
#include "strix/weight/formats/rot_lut_g32.hpp"
#include "strix/weight/host_lowbit_gptq.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__clang__)
#pragma float_control(push)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif

namespace strix::weight::rot_lut::calib {

using lowbit::gptq::detail::parallel_for;

inline constexpr double kIdentityBound = 1.0e-5;
inline constexpr double kDefaultDamp = 0.005;
inline constexpr double kIsoVarAlpha = 0.75;
// Bounds of the row-scale correction iso_var_head applies.
inline constexpr double kIsoVarMin = 0.98, kIsoVarMax = 1.12;
// Start scales of a row, as factors of peak / top level: 2^(-i / 16), i = 0 .. 8 (a quarter of a tier step apart, down
// to half an octave of clipping). Literals, so the stored bytes do not depend on a library's power function.
inline constexpr unsigned kMaxScalePoints = 9U;
inline constexpr double kScaleSteps[kMaxScalePoints] = {1.0,
                                                        0.9576032806985737,
                                                        0.9170040432046712,
                                                        0.8781260801866497,
                                                        0.8408964152537145,
                                                        0.8052451659746271,
                                                        0.7711054127039704,
                                                        0.7384130729697497,
                                                        0.7071067811865476};
inline constexpr std::size_t kTableSampleRows = 512U;

// Shrinkage strength of a routed bank by input width (rows of the bank's own input that count as much as the pool).
constexpr double cone_tau(std::size_t k) noexcept { return k >= 2048U ? 512.0 : 128.0; }

// ---------------------------------------------------------------------------------------------------------------------
// Moments.

namespace detail {

// y[j] += a * x[j], j < n: a separate multiply and add per element (never fused), so any vector width gives the same
// bits; x and y must not overlap. GNU-compatible compilers build the loop with the vectoriser on and contraction off
// (at -O2 the cheap cost model would otherwise leave an out-of-line loop of unknown trip count scalar), and on x86-64
// ELF with ifunc also for AVX2 and AVX-512F, the CPU picking the widest at load.
#if !defined(STRIX_ROT_LUT_CALIB_SCALAR) && defined(__GNUC__)
#if defined(__x86_64__) && defined(__linux__) && defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__) && defined(__has_attribute)
#if __has_attribute(target_clones)
#define STRIX_ROT_LUT_CALIB_CLONES 1
#endif
#endif
#if defined(STRIX_ROT_LUT_CALIB_CLONES) && defined(__clang__)
#define STRIX_ROT_LUT_CALIB_KERNEL __attribute__((target_clones("avx512f", "avx2", "default")))  // never inlined
#elif defined(STRIX_ROT_LUT_CALIB_CLONES)
#define STRIX_ROT_LUT_CALIB_KERNEL     __attribute__((noinline, target_clones("avx512f", "avx2", "default"), optimize("O3", "fp-contract=off")))
#elif defined(__clang__)
#define STRIX_ROT_LUT_CALIB_KERNEL __attribute__((noinline))
#else
#define STRIX_ROT_LUT_CALIB_KERNEL __attribute__((noinline, optimize("O3", "fp-contract=off")))
#endif
STRIX_ROT_LUT_CALIB_KERNEL inline void axpy(double a, const double* __restrict x, double* __restrict y, std::size_t n) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    for (std::size_t j = 0; j < n; ++j) y[j] += a * x[j];
}
#undef STRIX_ROT_LUT_CALIB_KERNEL
#ifdef STRIX_ROT_LUT_CALIB_CLONES
inline constexpr const char* kKernelVariant = "target_clones(avx512f,avx2,default)";
#else
inline constexpr const char* kKernelVariant = "vectorised";
#endif
#else
inline void axpy(double a, const double* x, double* y, std::size_t n) noexcept {
    for (std::size_t j = 0; j < n; ++j) y[j] += a * x[j];
}
inline constexpr const char* kKernelVariant = "scalar";
#endif

// Row i of a lower triangle starts at tri(i) in the packed layout and at i * k in the full one.
constexpr std::size_t tri(std::size_t i) noexcept { return i * (i + 1U) / 2U; }

// h += weight * x x^T over the lower triangle; row(i) is the start of row i of h, xd the row converted to double.
template <class RowStart>
inline void accumulate_lower(const double* xd, std::size_t k, double weight, double* h, const RowStart& row) noexcept {
    for (std::size_t i = 0; i < k; ++i) {
        const double a = weight * xd[i];
        if (a == 0.0) continue;
        axpy(a, xd, h + row(i), i + 1U);
    }
}

inline void widen(const float* x, std::size_t k, std::vector<double>& xd) {
    xd.resize(k);
    for (std::size_t j = 0; j < k; ++j) xd[j] = static_cast<double>(x[j]);
}

}  // namespace detail

// Name of the element-wise kernel build in use: "scalar", "vectorised" (one build) or the dispatched clones.
[[nodiscard]] constexpr const char* kernel_variant() noexcept { return detail::kKernelVariant; }

// h += weight * x x^T (lower triangle, k x k row-major).
inline void accumulate_weighted(const float* x, std::size_t k, double weight, std::vector<double>& h) {
    if (h.size() != k * k) h.assign(k * k, 0.0);
    std::vector<double> xd;
    detail::widen(x, k, xd);
    detail::accumulate_lower(xd.data(), k, weight, h.data(), [k](std::size_t i) { return i * k; });
}
// The same into a packed lower triangle (k (k + 1) / 2 entries, row i at i (i + 1) / 2); identical sums per entry.
inline void accumulate_weighted_packed(const float* x, std::size_t k, double weight, std::vector<double>& h) {
    if (h.size() != detail::tri(k)) h.assign(detail::tri(k), 0.0);
    std::vector<double> xd;
    detail::widen(x, k, xd);
    detail::accumulate_lower(xd.data(), k, weight, h.data(), [](std::size_t i) { return detail::tri(i); });
}

// Weight of a final hidden row for the vocabulary head: 1 - sum p^2 over the output distribution.
inline double softmax_uncertainty(const float* probabilities, std::size_t n) noexcept {
    double sum = 0.0;
    for (std::size_t v = 0; v < n; ++v) sum += static_cast<double>(probabilities[v]) * static_cast<double>(probabilities[v]);
    return std::max(0.0, 1.0 - sum);
}

struct Factor {
    std::size_t k = 0;
    std::vector<double> h;                   // damped moments, full and symmetric (in group_order when non-empty)
    std::vector<double> u;                   // upper, h^-1 = u^T u
    std::vector<std::uint8_t> dead;          // inputs with a zero diagonal before damping (given the live mean diagonal)
    std::vector<std::uint32_t> group_order;  // optional block-64 act_order: solver block g -> original group group_order[g]
    double identity_error = 0.0;             // max |u^T u h - I|
};

// Bytes verified_inverse_factor holds at its peak besides the k x k moments it is passed (moved in): three more k x k
// matrices (the damped copy kept in Factor::h, L^-1 and the inverse while L is alive; later Factor::h, the inverse /
// Factor::u and the check product), one k row of the check per thread and the k per-row maxima.
constexpr std::uint64_t inverse_factor_bytes(std::size_t k, unsigned threads = 1U) noexcept {
    const std::uint64_t kk = static_cast<std::uint64_t>(k);
    return (3U * kk * kk + (static_cast<std::uint64_t>(threads == 0U ? 1U : threads) + 1U) * kk) * sizeof(double);
}

// h: k x k with the lower triangle filled. damp is relative to the mean diagonal (0 for moments already damped).
// An input whose diagonal is zero never fired in the calibration rows: it takes the mean diagonal of the inputs that
// did (1 when none did), so the mean the damping is relative to is that of the live inputs. A constant in its place
// would set the damping of every live input by the scale of that constant instead of by the data.
inline Factor verified_inverse_factor(std::vector<double> h, std::size_t k, double damp = kDefaultDamp, unsigned threads = 1U,
                                      double bound = kIdentityBound) {
    if (k == 0U || h.size() != k * k) throw std::invalid_argument("rot-lut calib: moments must be K x K");
    Factor f;
    f.k = k;
    f.dead.assign(k, 0U);
    double live_sum = 0.0;
    std::size_t live = 0;
    for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t j = 0; j < i; ++j) h[j * k + i] = h[i * k + j];
        if (h[i * k + i] == 0.0) {
            f.dead[i] = 1U;
        } else {
            live_sum += h[i * k + i];
            ++live;
        }
    }
    const double mean = live != 0U ? live_sum / static_cast<double>(live) : 1.0;
    for (std::size_t i = 0; i < k; ++i) {
        if (f.dead[i]) h[i * k + i] = mean;
        h[i * k + i] += damp * mean;
    }
    f.h = h;
    core::gptq::cholesky_lower(h, k, threads);  // h = L L^T
    // Column c of L^-1 (rows >= c), contiguous; then h^-1[i][j] = sum over p >= max(i, j) of Linv[p][i] Linv[p][j].
    // Both run four sums at a time per task (independent chains in flight), each its own sequential sum in ascending p:
    // column c of L^-1 is y[i] = -(sum over c <= p < i of L[i][p] y[p]) / L[i][i].
    std::vector<double> li(k * k, 0.0), hinv(k * k, 0.0);
    parallel_for((k + 3U) / 4U, threads, [&](std::size_t task) {
        const std::size_t c0 = task * 4U, n = std::min<std::size_t>(4U, k - c0);
        double* y[4] = {};
        for (std::size_t m = 0; m < n; ++m) {
            y[m] = li.data() + (c0 + m) * k;
            y[m][c0 + m] = 1.0 / h[(c0 + m) * k + c0 + m];
        }
        for (std::size_t i = c0 + 1U; i < k; ++i) {
            const double* row = h.data() + i * k;
            const std::size_t above = std::min(n, i - c0);  // columns c0 .. c0 + above - 1 are above row i
            double acc[4] = {0.0, 0.0, 0.0, 0.0};
            const std::size_t joint = c0 + above - 1U;  // the first term every column above row i has
            for (std::size_t p = c0; p < joint; ++p)
                for (std::size_t m = 0; m <= p - c0; ++m) acc[m] += row[p] * y[m][p];
            if (above == 4U) {
                double a0 = acc[0], a1 = acc[1], a2 = acc[2], a3 = acc[3];
                for (std::size_t p = joint; p < i; ++p) {
                    const double r = row[p];
                    a0 += r * y[0][p];
                    a1 += r * y[1][p];
                    a2 += r * y[2][p];
                    a3 += r * y[3][p];
                }
                acc[0] = a0;
                acc[1] = a1;
                acc[2] = a2;
                acc[3] = a3;
            } else {
                for (std::size_t p = joint; p < i; ++p)
                    for (std::size_t m = 0; m < above; ++m) acc[m] += row[p] * y[m][p];
            }
            for (std::size_t m = 0; m < above; ++m) y[m][i] = -acc[m] / row[i];
        }
    });
    // h^-1[i][j] for j <= i (row i is written by task i only; the upper half is filled below).
    parallel_for(k, threads, [&](std::size_t i) {
        const double* ci = li.data() + i * k;
        std::size_t j = 0;
        for (; j + 4U <= i + 1U; j += 4U) {
            const double *c0 = li.data() + j * k, *c1 = c0 + k, *c2 = c1 + k, *c3 = c2 + k;
            double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
            for (std::size_t p = i; p < k; ++p) {
                const double x = ci[p];
                a0 += x * c0[p];
                a1 += x * c1[p];
                a2 += x * c2[p];
                a3 += x * c3[p];
            }
            hinv[i * k + j] = a0;
            hinv[i * k + j + 1U] = a1;
            hinv[i * k + j + 2U] = a2;
            hinv[i * k + j + 3U] = a3;
        }
        for (; j <= i; ++j) {
            const double* cj = li.data() + j * k;
            double acc = 0.0;
            for (std::size_t p = i; p < k; ++p) acc += ci[p] * cj[p];
            hinv[i * k + j] = acc;
        }
    });
    // L and L^-1 are not read again: free them before U and the check allocate (inverse_factor_bytes is this peak).
    std::vector<double>().swap(li);
    std::vector<double>().swap(h);
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j < i; ++j) hinv[j * k + i] = hinv[i * k + j];
    core::gptq::cholesky_lower(hinv, k, threads);  // h^-1 = M M^T, U = M^T
    f.u.assign(k * k, 0.0);
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = i; j < k; ++j) f.u[i * k + j] = hinv[j * k + i];
    std::vector<double>().swap(hinv);
    // The check: T = U h (row p = sum over q >= p of U[p][q] h[q]), then row i of U^T T = sum over p <= i of U[p][i] T[p],
    // each element a sequential sum (ascending q, ascending p). A task takes kRows rows and walks the columns in kRows
    // chunks of k / kRows, so every row of h or T it reads serves kRows rows while the chunk stays in cache; the terms
    // of an element and their order are those of one whole-row axpy per term. The maxima are taken chunk by chunk.
    const std::size_t rows_per_task = k % 16U == 0U ? 16U : 1U, chunk = k / rows_per_task, tasks = k / rows_per_task;
    std::vector<double> t(k * k, 0.0), worst(k, 0.0);
    parallel_for(tasks, threads, [&](std::size_t task) {
        const std::size_t p0 = task * rows_per_task, p1 = p0 + rows_per_task;
        for (std::size_t c0 = 0; c0 < k; c0 += chunk)
            for (std::size_t q = p0; q < k; ++q) {
                const double* hq = f.h.data() + q * k + c0;
                for (std::size_t p = p0; p < p1 && p <= q; ++p) detail::axpy(f.u[p * k + q], hq, t.data() + p * k + c0, chunk);
            }
    });
    parallel_for(tasks, threads, [&](std::size_t task) {
        const std::size_t i0 = task * rows_per_task, i1 = i0 + rows_per_task;
        std::vector<double> rows(rows_per_task * chunk);  // rows i0..i1 of U^T T, columns c0..c0 + chunk
        for (std::size_t c0 = 0; c0 < k; c0 += chunk) {
            std::fill(rows.begin(), rows.end(), 0.0);
            for (std::size_t p = 0; p < i1; ++p) {
                const double* tp = t.data() + p * k + c0;
                for (std::size_t i = std::max(i0, p); i < i1; ++i) detail::axpy(f.u[p * k + i], tp, rows.data() + (i - i0) * chunk, chunk);
            }
            for (std::size_t i = i0; i < i1; ++i) {
                double* row = rows.data() + (i - i0) * chunk;
                if (i >= c0 && i < c0 + chunk) row[i - c0] -= 1.0;
                double m = worst[i];
                for (std::size_t c = 0; c < chunk; ++c) m = std::max(m, std::isfinite(row[c]) ? std::fabs(row[c]) : HUGE_VAL);
                worst[i] = m;
            }
        }
    });
    f.identity_error = *std::max_element(worst.begin(), worst.end());
    if (!(f.identity_error < bound))
        throw std::runtime_error("rot-lut calib: inverse factor fails |U^T U H - I| < bound (" +
                                 std::to_string(f.identity_error) + "); raise damp");
    return f;
}

// Fast verified inverse factor via Reverse-Cholesky + deterministic 32-probe Rademacher check:
//   P H P = L~ L~^T  (one lower Cholesky, K^3/6 MACs)
//   U = P L~^-1 P    (one lower triangular inversion, K^3/6 MACs; U upper, U^T U = H^-1)
//   max_{r < 32, i < K} |(U^T (U (H z_r)) - z_r)_i| < bound  (O(K^2) Freivalds check, deterministic SplitMix64 probes)
// Total work is K^3/3 MACs + O(K^2) vs ~5/3 K^3 MACs in verified_inverse_factor (~5x-8x faster at K = 5120).
// Mathematically identical to verified_inverse_factor (unique SPD Cholesky factor U); differs only by ~1e-13 FP64
// rounding and stays bitwise deterministic across thread counts and ISAs (contraction off).
inline Factor verified_inverse_factor_reverse(std::vector<double> h, std::size_t k, double damp = kDefaultDamp, unsigned threads = 1U,
                                              double bound = kIdentityBound) {
    if (k == 0U || h.size() != k * k) throw std::invalid_argument("rot-lut calib: moments must be K x K");
    Factor f;
    f.k = k;
    f.dead.assign(k, 0U);
    double live_sum = 0.0;
    std::size_t live = 0;
    for (std::size_t i = 0; i < k; ++i) {
        if (h[i * k + i] == 0.0) {
            f.dead[i] = 1U;
        } else {
            live_sum += h[i * k + i];
            ++live;
        }
    }
    parallel_for(k, threads, [&](std::size_t i) {
        for (std::size_t j = 0; j < i; ++j) h[j * k + i] = h[i * k + j];
    });
    const double mean = live != 0U ? live_sum / static_cast<double>(live) : 1.0;
    for (std::size_t i = 0; i < k; ++i) {
        if (f.dead[i]) h[i * k + i] = mean;
        h[i * k + i] += damp * mean;
    }
    f.h = std::move(h);
    // Reverse order: hr(i, j) = H(k - 1 - i, k - 1 - j) for lower triangle j <= i.
    std::vector<double> hr(k * k, 0.0);
    parallel_for(k, threads, [&](std::size_t i) {
        const double* src = f.h.data() + (k - 1U - i) * k;
        double* dst = hr.data() + i * k;
        for (std::size_t j = 0; j <= i; ++j) dst[j] = src[k - 1U - j];
    });
    core::gptq::cholesky_lower(hr, k, threads);  // P H P = L~ L~^T
    // Forward substitution: column c of L~^-1 (rows >= c), contiguous, four columns per task.
    std::vector<double> li(k * k, 0.0);
    parallel_for((k + 3U) / 4U, threads, [&](std::size_t task) {
        const std::size_t c0 = task * 4U, n = std::min<std::size_t>(4U, k - c0);
        double* y[4] = {};
        for (std::size_t m = 0; m < n; ++m) {
            y[m] = li.data() + (c0 + m) * k;
            y[m][c0 + m] = 1.0 / hr[(c0 + m) * k + c0 + m];
        }
        for (std::size_t i = c0 + 1U; i < k; ++i) {
            const double* row = hr.data() + i * k;
            const std::size_t above = std::min(n, i - c0);
            double acc[4] = {0.0, 0.0, 0.0, 0.0};
            const std::size_t joint = c0 + above - 1U;
            for (std::size_t p = c0; p < joint; ++p)
                for (std::size_t m = 0; m <= p - c0; ++m) acc[m] += row[p] * y[m][p];
            if (above == 4U) {
                double a0 = acc[0], a1 = acc[1], a2 = acc[2], a3 = acc[3];
                for (std::size_t p = joint; p < i; ++p) {
                    const double r = row[p];
                    a0 += r * y[0][p];
                    a1 += r * y[1][p];
                    a2 += r * y[2][p];
                    a3 += r * y[3][p];
                }
                acc[0] = a0;
                acc[1] = a1;
                acc[2] = a2;
                acc[3] = a3;
            } else {
                for (std::size_t p = joint; p < i; ++p)
                    for (std::size_t m = 0; m < above; ++m) acc[m] += row[p] * y[m][p];
            }
            for (std::size_t m = 0; m < above; ++m) y[m][i] = -acc[m] / row[i];
        }
    });
    std::vector<double>().swap(hr);
    // U = P L~^-1 P (upper triangular): U[i][j] = L~^-1[k - 1 - i][k - 1 - j] = li[(k - 1 - j) * k + (k - 1 - i)] for j >= i.
    f.u.assign(k * k, 0.0);
    parallel_for(k, threads, [&](std::size_t i) {
        double* ui = f.u.data() + i * k;
        const std::size_t ri = k - 1U - i;
        for (std::size_t j = i; j < k; ++j) ui[j] = li[(k - 1U - j) * k + ri];
    });
    std::vector<double>().swap(li);
    // Deterministic 32-probe Rademacher verification of U^T (U (H Z)) - Z in O(K^2):
    // Z, W, Y, V are k x 32 row-major, so H and U are each streamed once across all 32 probes.
    constexpr std::size_t kProbes = 32U;
    std::vector<double> z(k * kProbes), w(k * kProbes, 0.0), y(k * kProbes, 0.0);
    std::uint64_t state = 0x517cc1b727220a95ULL ^ static_cast<std::uint64_t>(k);
    for (std::size_t i = 0; i < k; ++i) {
        std::uint64_t x = (state += 0x9e3779b97f4a7c15ULL);
        x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
        x ^= x >> 31U;
        for (std::size_t r = 0; r < kProbes; ++r) z[i * kProbes + r] = ((x >> r) & 1ULL) ? 1.0 : -1.0;
    }
    // W = H Z
    parallel_for(k, threads, [&](std::size_t i) {
        const double* hi = f.h.data() + i * k;
        double* wi = w.data() + i * kProbes;
        for (std::size_t j = 0; j < k; ++j) detail::axpy(hi[j], z.data() + j * kProbes, wi, kProbes);
    });
    // Y = U W (U upper)
    parallel_for(k, threads, [&](std::size_t p) {
        const double* up = f.u.data() + p * k;
        double* yp = y.data() + p * kProbes;
        for (std::size_t q = p; q < k; ++q) detail::axpy(up[q], w.data() + q * kProbes, yp, kProbes);
    });
    // V = U^T Y and max |V - Z| (V[i] = sum_{p <= i} U[p][i] Y[p]), tiled by 64 columns so U is read sequentially by row.
    constexpr std::size_t kColChunk = 64U;
    std::vector<double> worst(k, 0.0);
    parallel_for((k + kColChunk - 1U) / kColChunk, threads, [&](std::size_t task) {
        const std::size_t i0 = task * kColChunk, i1 = std::min(k, i0 + kColChunk);
        std::vector<double> v((i1 - i0) * kProbes, 0.0);
        for (std::size_t p = 0; p < i1; ++p) {
            const double* up = f.u.data() + p * k;
            const double* yp = y.data() + p * kProbes;
            for (std::size_t i = std::max(i0, p); i < i1; ++i)
                detail::axpy(up[i], yp, v.data() + (i - i0) * kProbes, kProbes);
        }
        for (std::size_t i = i0; i < i1; ++i) {
            const double* vi = v.data() + (i - i0) * kProbes;
            const double* zi = z.data() + i * kProbes;
            double m = 0.0;
            for (std::size_t r = 0; r < kProbes; ++r) {
                const double d = vi[r] - zi[r];
                m = std::max(m, std::isfinite(d) ? std::fabs(d) : HUGE_VAL);
            }
            worst[i] = m;
        }
    });
    f.identity_error = *std::max_element(worst.begin(), worst.end());
    if (!(f.identity_error < bound))
        throw std::runtime_error("rot-lut calib: inverse factor fails |U^T U H - I| < bound (" +
                                 std::to_string(f.identity_error) + "); raise damp");
    return f;
}

// Shrinkage target for a routed expert's moments:
//   pooled        shrink toward the bank's pooled input moments (w1/gate and w3/up, which share the residual basis);
//   own_diagonal  Ledoit-Wolf shrinkage toward the expert's own diagonal diag(H_e) with isotropic fallback for dead
//                 neurons and unseen experts (w2/down_proj, whose SwiGLU hidden coordinates are unrelated across experts).
enum class ConeTarget : unsigned { pooled = 0, own_diagonal = 1 };

namespace detail {
// The shrunk, damped moments of one expert: own(i, j) and pool(i, j) read the lower triangles (j <= i) of the expert's
// raw squared-gate moments (not read when has_own is false) and of the bank's pooled moments; effective_rows is the
// Kish effective sample size n_eff = (sum g^2)^2 / (sum g^4) (or raw row count when gates are unavailable). Full,
// symmetric, unit mean diagonal before the damp term. One statement for every layout of the two inputs.
template <class Own, class Pool>
inline std::vector<double> shrink_cone(std::size_t k, bool has_own, double effective_rows, const Own& own, const Pool& pool,
                                       double tau, double damp) {
    if (!(tau >= 0.0) || !(damp >= 0.0)) throw std::invalid_argument("rot-lut calib: tau and damp must be >= 0");
    double pool_sum = 0.0, own_sum = 0.0;
    for (std::size_t i = 0; i < k; ++i) pool_sum += pool(i, i);
    const double pool_mean = pool_sum / static_cast<double>(k);
    if (!(pool_mean > 0.0)) throw std::runtime_error("rot-lut calib: routed bank pooled moments are zero");
    if (has_own)
        for (std::size_t i = 0; i < k; ++i) own_sum += own(i, i);
    const double raw_mean = has_own ? own_sum / static_cast<double>(k) : 0.0;
    const double n = (raw_mean > 0.0 && effective_rows > 0.0) ? effective_rows : 0.0;
    const double share = n + tau > 0.0 ? n / (n + tau) : 0.0;
    const double a = raw_mean > 0.0 ? share / raw_mean : 0.0, b = (1.0 - share) / pool_mean;
    std::vector<double> h(k * k);
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j <= i; ++j) {
            const double v = (a != 0.0 ? a * own(i, j) : 0.0) + b * pool(i, j);
            h[i * k + j] = h[j * k + i] = v;
        }
    for (std::size_t i = 0; i < k; ++i) h[i * k + i] += damp;
    return h;
}

// Ledoit-Wolf shrinkage of an expert's own moments toward its own diagonal diag(H_e):
//   H~_e = alpha * (H_e / live_mean) + (1 - alpha) * (diag(H_e) / live_mean) + damp * I,  alpha = n_eff / (n_eff + tau)
// Dead neurons (zero diagonal) receive 1.0 + damp with zero off-diagonals; an unseen expert receives (1.0 + damp) * I.
template <class Own>
inline std::vector<double> shrink_cone_own_diagonal(std::size_t k, bool has_own, double effective_rows, const Own& own,
                                                    double tau, double damp) {
    if (!(tau >= 0.0) || !(damp >= 0.0)) throw std::invalid_argument("rot-lut calib: tau and damp must be >= 0");
    std::vector<double> h(k * k, 0.0);
    double live_sum = 0.0;
    std::size_t live = 0;
    if (has_own) {
        for (std::size_t i = 0; i < k; ++i) {
            const double d = own(i, i);
            if (d > 0.0) {
                live_sum += d;
                ++live;
            }
        }
    }
    if (live == 0U) {
        for (std::size_t i = 0; i < k; ++i) h[i * k + i] = 1.0 + damp;
        return h;
    }
    const double live_mean = live_sum / static_cast<double>(live);
    const double n = effective_rows > 0.0 ? effective_rows : 0.0;
    const double alpha = n + tau > 0.0 ? n / (n + tau) : 0.0;
    const double off_scale = alpha / live_mean;
    for (std::size_t i = 0; i < k; ++i) {
        const double di = own(i, i);
        h[i * k + i] = (di > 0.0 ? di / live_mean : 1.0) + damp;
        if (off_scale != 0.0 && di > 0.0) {
            for (std::size_t j = 0; j < i; ++j) {
                const double v = own(j, j) > 0.0 ? off_scale * own(i, j) : 0.0;
                h[i * k + j] = h[j * k + i] = v;
            }
        }
    }
    return h;
}
}  // namespace detail

// Shrinkage from full k x k moments with an explicit Kish effective sample size `effective_rows` (for ConeTarget::own_diagonal,
// `pooled` is ignored and may be empty). Pass the result to verified_inverse_factor with damp = 0.
inline std::vector<double> shrink_cone_moments_effective(const std::vector<double>& own, double effective_rows,
                                                         const std::vector<double>& pooled, std::size_t k, double tau,
                                                         double damp = kDefaultDamp, ConeTarget target = ConeTarget::pooled) {
    if (k == 0U || (!own.empty() && own.size() != k * k) || (target == ConeTarget::pooled && pooled.size() != k * k))
        throw std::invalid_argument("rot-lut calib: cone moments must be K x K");
    if (target == ConeTarget::own_diagonal)
        return detail::shrink_cone_own_diagonal(
            k, !own.empty(), effective_rows, [&own, k](std::size_t i, std::size_t j) { return own[i * k + j]; }, tau, damp);
    return detail::shrink_cone(
        k, !own.empty(), effective_rows, [&own, k](std::size_t i, std::size_t j) { return own[i * k + j]; },
        [&pooled, k](std::size_t i, std::size_t j) { return pooled[i * k + j]; }, tau, damp);
}

// The same shrinkage from packed float32 lower-triangle moments (width * (width + 1) / 2 elements, row-major j <= i,
// the layout of calib::MomentLayout::packed_lower) with an explicit Kish effective sample size `effective_rows`.
// Bit-identical to shrink_cone_moments_effective on widened full K x K double matrices, without allocating them.
inline std::vector<double> shrink_cone_moments_packed(std::span<const float> own_packed, double effective_rows,
                                                      std::span<const float> pooled_packed, std::size_t k, double tau,
                                                      double damp = kDefaultDamp, ConeTarget target = ConeTarget::pooled) {
    const std::size_t packed = k * (k + 1U) / 2U;
    if (k == 0U || (!own_packed.empty() && own_packed.size() != packed) ||
        (target == ConeTarget::pooled && pooled_packed.size() != packed))
        throw std::invalid_argument("rot-lut calib: packed cone moments must have K*(K+1)/2 elements");
    const auto read_own = [own_packed](std::size_t i, std::size_t j) {
        return static_cast<double>(own_packed[i * (i + 1U) / 2U + j]);
    };
    if (target == ConeTarget::own_diagonal)
        return detail::shrink_cone_own_diagonal(k, !own_packed.empty(), effective_rows, read_own, tau, damp);
    const auto read_pool = [pooled_packed](std::size_t i, std::size_t j) {
        return static_cast<double>(pooled_packed[i * (i + 1U) / 2U + j]);
    };
    return detail::shrink_cone(k, !own_packed.empty(), effective_rows, read_own, read_pool, tau, damp);
}

// The same shrinkage from moments accumulated as full k x k matrices (the layout of a statistics file) using raw `rows`.
inline std::vector<double> shrink_cone_moments(const std::vector<double>& own, std::uint64_t rows, const std::vector<double>& pooled,
                                               std::size_t k, double tau, double damp = kDefaultDamp,
                                               ConeTarget target = ConeTarget::pooled) {
    return shrink_cone_moments_effective(own, static_cast<double>(rows), pooled, k, tau, damp, target);
}

// Per-expert squared-gate moments of one routed bank with shrinkage towards the bank's pooled moments. Raw and pooled
// moments are packed lower triangles allocated on the first row (an expert that gets none holds nothing). Only the
// experts of the current window [first, first + count) are kept; the default window is the whole bank.
class RoutedConeMoments {
public:
    RoutedConeMoments(std::size_t experts, std::size_t k) : RoutedConeMoments(experts, k, 0U, experts) {}
    RoutedConeMoments(std::size_t experts, std::size_t k, std::size_t first, std::size_t count) : k_(k), experts_(experts) {
        if (experts == 0U || k == 0U) throw std::invalid_argument("rot-lut calib: empty routed bank");
        set_window(first, count);
    }
    [[nodiscard]] std::size_t experts() const noexcept { return experts_; }
    [[nodiscard]] std::size_t width() const noexcept { return k_; }
    [[nodiscard]] std::size_t window_first() const noexcept { return first_; }
    [[nodiscard]] std::size_t window_count() const noexcept { return raw_.size(); }
    // Rows routed to `expert` inside the current window; 0 for an expert outside it.
    [[nodiscard]] std::uint64_t rows(std::size_t expert) const {
        if (expert >= experts_) throw std::out_of_range("rot-lut calib: expert");
        return in_window(expert) ? count_[expert - first_] : 0U;
    }
    // Kish effective sample size n_eff = (sum g^2)^2 / (sum g^4) <= rows for `expert` inside the current window.
    [[nodiscard]] double effective_rows(std::size_t expert) const {
        if (expert >= experts_) throw std::out_of_range("rot-lut calib: expert");
        if (!in_window(expert)) return 0.0;
        const std::size_t slot = expert - first_;
        const double s1 = sum_w_[slot], s2 = sum_w2_[slot];
        return s2 > 0.0 ? (s1 * s1) / s2 : 0.0;
    }
    [[nodiscard]] double sum_w(std::size_t expert) const {
        if (expert >= experts_) throw std::out_of_range("rot-lut calib: expert");
        return in_window(expert) ? sum_w_[expert - first_] : 0.0;
    }
    [[nodiscard]] double sum_w2(std::size_t expert) const {
        if (expert >= experts_) throw std::out_of_range("rot-lut calib: expert");
        return in_window(expert) ? sum_w2_[expert - first_] : 0.0;
    }
    [[nodiscard]] std::span<const double> raw_packed(std::size_t expert) const {
        require_window(expert);
        if (released_[expert - first_]) throw std::logic_error("rot-lut calib: expert already released");
        return raw_[expert - first_];
    }
    [[nodiscard]] std::span<const double> pooled_packed() const noexcept { return pooled_; }
    [[nodiscard]] std::uint64_t pooled_rows() const noexcept { return pooled_rows_; }
    [[nodiscard]] bool pooled_sealed() const noexcept { return sealed_; }

    // Moves the window: frees every raw matrix, zeroes the row counts and seals the pooled moments (the first window
    // sees the whole row stream once; replays for later windows must not count the pool again).
    void set_window(std::size_t first, std::size_t count) {
        if (count == 0U || first > experts_ || count > experts_ - first) throw std::invalid_argument("rot-lut calib: expert window");
        if (!raw_.empty()) sealed_ = true;
        first_ = first;
        raw_.assign(count, {});
        count_.assign(count, 0U);
        sum_w_.assign(count, 0.0);
        sum_w2_.assign(count, 0.0);
        released_.assign(count, 0U);
    }
    // One input row of the bank, whoever it was routed to (the pool every expert borrows from). Ignored once sealed.
    void add_pooled(const float* x) {
        if (sealed_) return;
        accumulate_weighted_packed(x, k_, 1.0, pooled_);
        ++pooled_rows_;
    }
    // One row routed to `expert` with router weight `gate`: gate^2 x x^T. An expert outside the window gets nothing: no
    // count, no storage. An expert index beyond the bank throws.
    void add_routed(std::size_t expert, double gate, const float* x) {
        if (expert >= experts_) throw std::out_of_range("rot-lut calib: expert");
        if (!in_window(expert)) return;
        const std::size_t slot = expert - first_;
        if (released_[slot]) throw std::logic_error("rot-lut calib: expert already released");
        const double w = gate * gate;
        accumulate_weighted_packed(x, k_, w, raw_[slot]);
        ++count_[slot];
        sum_w_[slot] += w;
        sum_w2_[slot] += w * w;
    }
    // Frees the raw moments of a coded expert; shrunk(expert) throws afterwards.
    void release(std::size_t expert) {
        require_window(expert);
        std::vector<double>().swap(raw_[expert - first_]);
        released_[expert - first_] = 1U;
    }
    // Shrunk, damped moments of one expert in the window using Kish n_eff: full, symmetric, unit mean diagonal before
    // the damp term. Use ConeTarget::own_diagonal for down_proj/w2 banks whose hidden coordinates are per-expert.
    [[nodiscard]] std::vector<double> shrunk(std::size_t expert, double tau, double damp = kDefaultDamp,
                                             ConeTarget target = ConeTarget::pooled) const {
        require_window(expert);
        if (released_[expert - first_]) throw std::logic_error("rot-lut calib: expert already released");
        const auto& raw = raw_[expert - first_];
        const double neff = effective_rows(expert);
        if (target == ConeTarget::own_diagonal)
            return detail::shrink_cone_own_diagonal(
                k_, !raw.empty(), neff, [&raw](std::size_t i, std::size_t j) { return raw[detail::tri(i) + j]; }, tau, damp);
        if (pooled_rows_ == 0U) throw std::runtime_error("rot-lut calib: routed bank without pooled rows");
        return detail::shrink_cone(
            k_, !raw.empty(), neff, [&raw](std::size_t i, std::size_t j) { return raw[detail::tri(i) + j]; },
            [this](std::size_t i, std::size_t j) { return pooled_[detail::tri(i) + j]; }, tau, damp);
    }

private:
    [[nodiscard]] bool in_window(std::size_t expert) const noexcept { return expert >= first_ && expert - first_ < raw_.size(); }
    void require_window(std::size_t expert) const {
        if (!in_window(expert)) throw std::out_of_range("rot-lut calib: expert outside the window");
    }

    std::size_t k_, experts_, first_ = 0;
    std::vector<std::vector<double>> raw_;  // packed lower triangles of the window, empty until a row arrives
    std::vector<std::uint64_t> count_;
    std::vector<double> sum_w_, sum_w2_;  // sum(g^2) and sum(g^4) for Kish n_eff
    std::vector<std::uint8_t> released_;
    std::vector<double> pooled_;  // packed
    std::uint64_t pooled_rows_ = 0;
    bool sealed_ = false;
};

// Memory plan of a windowed bank calibration, in bytes of the matrices it holds: the pooled moments, `window` raw
// matrices (all packed), the full k x k matrix shrunk() returns, one widened input row, and the working set of the
// consumer's verified_inverse_factor on that matrix (inverse_factor_bytes with `threads`, the matrix passed on by move).
// The coder that runs on the factor afterwards is the caller's to budget. The all-at-once layout of the previous
// version held `experts` full matrices plus a full pooled one: 256 experts at K = 2048 is 8.6 GB.
struct BankWindowPlan {
    std::size_t window = 0;        // experts per pass; 0 when the budget cannot hold the pool and one expert
    std::size_t passes = 0;        // ceil(experts / window)
    std::uint64_t peak_bytes = 0;  // accounted peak for that window
};
constexpr std::uint64_t packed_moment_bytes(std::size_t k) noexcept {
    return static_cast<std::uint64_t>(k) * (static_cast<std::uint64_t>(k) + 1U) / 2U * sizeof(double);
}
constexpr std::uint64_t whole_bank_bytes(std::size_t experts, std::size_t k) noexcept {
    return (static_cast<std::uint64_t>(experts) + 1U) * static_cast<std::uint64_t>(k) * k * sizeof(double);
}
// Bytes held besides the window: pooled moments, the full matrix shrunk() returns, one widened row, the inverse factor.
constexpr std::uint64_t bank_fixed_bytes(std::size_t k, unsigned threads = 1U) noexcept {
    return packed_moment_bytes(k) + static_cast<std::uint64_t>(k) * k * sizeof(double) + k * sizeof(double) +
           inverse_factor_bytes(k, threads);
}
// Smallest budget that holds the pool and one expert.
constexpr std::uint64_t min_bank_budget(std::size_t k, unsigned threads = 1U) noexcept {
    return bank_fixed_bytes(k, threads) + packed_moment_bytes(k);
}
constexpr BankWindowPlan plan_bank_window(std::size_t experts, std::size_t k, std::uint64_t budget_bytes, unsigned threads = 1U) noexcept {
    const std::uint64_t packed = packed_moment_bytes(k), fixed = bank_fixed_bytes(k, threads);
    if (experts == 0U || k == 0U || budget_bytes < min_bank_budget(k, threads)) return {};
    const std::uint64_t fit = (budget_bytes - fixed) / packed;
    const std::size_t window = fit >= experts ? experts : static_cast<std::size_t>(fit);
    return {window, (experts + window - 1U) / window, fixed + window * packed};
}

// What stream_routed_bank did: passes over the row stream, experts per pass, accounted peak bytes (plan_bank_window),
// and the rows and checksum of the stream every pass replayed (BankRowSink).
struct BankStreamStats {
    std::size_t passes = 0, window = 0;
    std::uint64_t peak_bytes = 0;
    std::uint64_t replay_rows = 0, replay_checksum = 0;
};

// Receives the calibration rows of one pass, and keeps their count and a checksum of the whole stream (kind, expert,
// gate and row bits, in order) so a replay that differs from the first pass is seen instead of mixing two streams.
class BankRowSink {
public:
    explicit BankRowSink(RoutedConeMoments& bank) noexcept : bank_(bank) {}
    void pooled(const float* x) {
        mix(0U);
        mix_row(x);
        ++rows_;
        bank_.add_pooled(x);
    }
    void routed(std::size_t expert, double gate, const float* x) {
        mix(1U);
        mix(static_cast<std::uint64_t>(expert));
        std::uint64_t g = 0;
        std::memcpy(&g, &gate, sizeof g);
        mix(g);
        mix_row(x);
        ++rows_;
        bank_.add_routed(expert, gate, x);
    }
    [[nodiscard]] std::uint64_t rows() const noexcept { return rows_; }  // pooled and routed calls of this pass
    [[nodiscard]] std::uint64_t checksum() const noexcept { return hash_; }

private:
    void mix(std::uint64_t word) noexcept { hash_ = (hash_ ^ word) * 0x100000001b3ULL; }  // FNV-1a over 64-bit words
    void mix_row(const float* x) noexcept {
        for (std::size_t j = 0; j < bank_.width(); ++j) {
            std::uint32_t bits = 0;
            std::memcpy(&bits, x + j, sizeof bits);
            mix(bits);
        }
    }

    RoutedConeMoments& bank_;
    std::uint64_t rows_ = 0, hash_ = 0xcbf29ce484222325ULL;
};

// Calibrates a routed bank in bounded memory. replay(sink) pushes the whole calibration row stream (sink.pooled(x),
// sink.routed(expert, gate, x)) in the same order every time it is called; it is called once per window, ceil(experts /
// window) times. consume(expert, std::vector<double>&& shrunk) is called once per expert in ascending order with the
// matrix RoutedConeMoments::shrunk returns, which is bit-identical to the all-at-once object's; the budget reserves the
// working set of verified_inverse_factor on it with factor_threads threads. Throws when the budget cannot hold the pool
// and one expert, and when a replay differs from the first pass in row count or checksum (before consuming any expert
// of that pass).
template <class Replay, class Consume>
inline BankStreamStats stream_routed_bank(std::size_t experts, std::size_t k, std::uint64_t budget_bytes, Replay&& replay,
                                          Consume&& consume, double tau, double damp = kDefaultDamp, unsigned factor_threads = 1U,
                                          ConeTarget target = ConeTarget::pooled) {
    if (experts == 0U || k == 0U) throw std::invalid_argument("rot-lut calib: empty routed bank");
    const BankWindowPlan plan = plan_bank_window(experts, k, budget_bytes, factor_threads);
    if (plan.window == 0U)
        throw std::invalid_argument("rot-lut calib: budget of " + std::to_string(budget_bytes) +
                                    " bytes cannot hold the pooled moments, one expert and its inverse factor (" +
                                    std::to_string(min_bank_budget(k, factor_threads)) + " needed)");
    RoutedConeMoments bank(experts, k, 0U, plan.window);
    std::uint64_t rows = 0, checksum = 0;
    for (std::size_t first = 0; first < experts; first += plan.window) {
        const std::size_t count = std::min(plan.window, experts - first);
        if (first != 0U) bank.set_window(first, count);
        BankRowSink sink(bank);
        replay(sink);
        if (first == 0U) {
            rows = sink.rows();
            checksum = sink.checksum();
        } else if (sink.rows() != rows || sink.checksum() != checksum) {
            throw std::runtime_error("rot-lut calib: the replay for experts from " + std::to_string(first) + " pushed " +
                                     std::to_string(sink.rows()) + " rows (checksum differs: " +
                                     (sink.checksum() != checksum ? "yes" : "no") + ") against " + std::to_string(rows) +
                                     " in the first pass; replay must repeat the same stream");
        }
        for (std::size_t e = first; e < first + count; ++e) {
            consume(e, bank.shrunk(e, tau, damp, target));
            bank.release(e);
        }
    }
    return {plan.passes, plan.window, plan.peak_bytes, rows, checksum};
}

// ---------------------------------------------------------------------------------------------------------------------
// Levels.

namespace detail {

// c ? a : b by bit masks, so that the choice is never a branch.
inline double select(bool c, double a, double b) noexcept {
    const std::uint64_t mask = std::uint64_t{0} - static_cast<std::uint64_t>(c);
    return std::bit_cast<double>((std::bit_cast<std::uint64_t>(a) & mask) | (std::bit_cast<std::uint64_t>(b) & ~mask));
}

// The signed levels of a table in ascending order with their codes.
template <unsigned Bits>
struct Levels {
    using S = Storage<Bits>;
    static constexpr unsigned count = 2U * S::levels;
    std::array<double, count> value{};
    std::array<std::uint8_t, count> code{};

    explicit Levels(const Header<Bits>& h) {
        for (unsigned i = 0; i < S::levels; ++i) {
            value[S::levels - 1U - i] = -static_cast<double>(h.table[i]);
            code[S::levels - 1U - i] = static_cast<std::uint8_t>(S::sign_bit | i);
            value[S::levels + i] = static_cast<double>(h.table[i]);
            code[S::levels + i] = static_cast<std::uint8_t>(i);
        }
        for (unsigned c = 0; c < kCells; ++c) {
            const double centre = (static_cast<double>(c) - 511.5) * 0.5;
            near_cell[c] = static_cast<std::uint8_t>(nearest(centre));
            below_cell[c] = static_cast<std::uint8_t>(below(centre));
        }
        for (unsigned u = 0; u < kUnits; ++u) below_unit[u] = static_cast<std::uint8_t>(below(static_cast<double>(u) - 256.0));
    }
    // Largest index whose level is <= x, clamped to [0, count - 2]: x lies between it and the next (or outside both).
    [[nodiscard]] unsigned below(double x) const noexcept {
        unsigned lo = 0, hi = count - 1U;
        while (hi - lo > 1U) {
            const unsigned mid = (lo + hi) / 2U;
            if (value[mid] <= x) lo = mid;
            else hi = mid;
        }
        return lo;
    }
    [[nodiscard]] unsigned nearest(double x) const noexcept {
        const unsigned lo = below(x);
        return x - value[lo] <= value[lo + 1U] - x ? lo : lo + 1U;
    }

    // Exact fast forms of nearest(x / s), below(y / s) and below(q), equal to those calls for every input (no division
    // and no search on the common path). Every level is an integer in [-127, 127] (Header), so the answer of below()
    // changes only where its argument crosses an integer, and that of nearest() only within 2^-44 of a multiple of 1/2
    // (the midpoints; the rounding of its two differences, both below 2^9, moves the decision by no more than that).
    // The quotient is formed as x * r with r = 1 / s rounded: within 3 * 2^-53 of x / s relative, under 2^-42 for
    // |x / s| < 256, far inside the 2^-16 margin kept from every edge of its half-unit cell, whose answer is precomputed
    // at the cell centre. A quotient inside the margin, or NaN, takes the original division and search; beyond +-255
    // every level and midpoint lies on one side of it. below_floor reads the unit cell [floor(q), floor(q) + 1).
    static constexpr unsigned kCells = 1024U, kUnits = 512U;
    static constexpr double kEdge = 0x1p-16;
    std::array<std::uint8_t, kCells> near_cell{}, below_cell{};  // cell c: 2 q in [c - 512, c - 511)
    std::array<std::uint8_t, kUnits> below_unit{};               // unit u: q in [u - 256, u - 255)

    [[nodiscard]] unsigned nearest_quotient(double x, double s, double r) const noexcept {
        const std::uint32_t c = cell(x * r);
        return c != kNoCell ? near_cell[c] : nearest(x / s);
    }
    [[nodiscard]] unsigned below_quotient(double y, double s, double r) const noexcept {
        const std::uint32_t c = cell(y * r);
        return c != kNoCell ? below_cell[c] : below(y / s);
    }
    // Half-unit cell of an approximate quotient q, or kNoCell when q is NaN or within the margin of a cell edge. q is
    // clamped to +-255.75, the centres of the end cells, whose answers are those of every quotient beyond +-255.
    static constexpr std::uint32_t kNoCell = 0xffffffffU;
    [[nodiscard]] static std::uint32_t cell(double q) noexcept {
        constexpr double kClamp = 255.75;
        if (q != q) return kNoCell;
        const double low = q > -kClamp ? q : -kClamp;
        const double t = 2.0 * (low < kClamp ? low : kClamp) + 512.0;
        const auto c = static_cast<std::uint32_t>(t);
        const double f = t - static_cast<double>(c);
        return f > kEdge && f < 1.0 - kEdge ? c : kNoCell;
    }
    [[nodiscard]] unsigned below_floor(double q) const noexcept {
        if (q >= -256.0 && q < 256.0) {
            int c = static_cast<int>(q);
            if (static_cast<double>(c) > q) --c;
            return below_unit[static_cast<unsigned>(c + 256)];
        }
        return below(q);
    }
};
static_assert(Storage<6>::levels * 2U <= 255U, "level indices fit the cell tables");

inline double generalised_gaussian_kurtosis(double beta) noexcept {
    return std::exp(std::lgamma(5.0 / beta) + std::lgamma(1.0 / beta) - 2.0 * std::lgamma(3.0 / beta));
}
// Shape whose kurtosis is the given one (2 = Gaussian, 1 = Laplacian), within [0.7, 4].
inline double shape_for_kurtosis(double kurtosis) noexcept {
    double lo = 0.7, hi = 4.0;
    if (!(kurtosis < generalised_gaussian_kurtosis(lo))) return lo;
    if (!(kurtosis > generalised_gaussian_kurtosis(hi))) return hi;
    for (unsigned i = 0; i < 60U; ++i) {
        const double mid = 0.5 * (lo + hi);
        if (generalised_gaussian_kurtosis(mid) > kurtosis) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}
// Lloyd-Max magnitudes of the density exp(-x^beta), x >= 0 (arbitrary unit).
inline std::vector<double> lloyd_max_magnitudes(double beta, unsigned levels) {
    constexpr unsigned kGrid = 8192U;
    const double top = std::pow(36.0, 1.0 / beta), step = top / kGrid;
    std::vector<double> x(kGrid), p(kGrid), c(levels);
    for (unsigned i = 0; i < kGrid; ++i) {
        x[i] = (i + 0.5) * step;
        p[i] = std::exp(-std::pow(x[i], beta));
    }
    const double start = std::pow(6.0, 1.0 / beta);
    for (unsigned l = 0; l < levels; ++l) c[l] = start * (l + 0.5) / levels;
    for (unsigned it = 0; it < 400U; ++it) {
        unsigned l = 0;
        double num = 0.0, den = 0.0;
        std::vector<double> next = c;
        for (unsigned i = 0; i < kGrid; ++i) {
            while (l + 1U < levels && x[i] > 0.5 * (c[l] + c[l + 1U])) {
                if (den > 0.0) next[l] = num / den;
                num = den = 0.0;
                ++l;
            }
            num += x[i] * p[i];
            den += p[i];
        }
        if (den > 0.0) next[l] = num / den;
        c = std::move(next);
    }
    return c;
}
// Real magnitudes -> strictly increasing int8 with the largest at 127.
template <unsigned Bits>
inline Header<Bits> integer_table(const std::vector<double>& magnitudes) {
    Header<Bits> h;
    const double top = *std::max_element(magnitudes.begin(), magnitudes.end());
    if (!(top > 0.0)) throw std::invalid_argument("rot-lut calib: empty level table");
    int previous = 0;
    for (unsigned i = 0; i < Storage<Bits>::levels; ++i) {
        const int room = 127 - static_cast<int>(Storage<Bits>::levels - 1U - i);
        const int v = std::clamp(static_cast<int>(std::lround(127.0 * magnitudes[i] / top)), previous + 1, room);
        h.table[i] = static_cast<std::int8_t>(v);
        previous = v;
    }
    return h;
}

}  // namespace detail

// ---------------------------------------------------------------------------------------------------------------------
// Row coder.

struct Options {
    bool feedback = true;        // (A) needs a Factor
    bool refit = true;           // (B)
    unsigned cd_sweeps = 3U;     // (C), each preceded by (B)
    bool joint_tiers = true;     // (B) re-picks a group's codes for every candidate tier; false: the codes stay
    unsigned scale_points = kMaxScalePoints;  // (S) start scales tried, 1 .. kMaxScalePoints; 1 = peak / top level
    bool rtn_guard = true;       // (A) starts from the nearest-level coding when its output error is the lower one
    bool frozen_guard = true;    // (B) with joint_tiers: the row is also refitted with the codes kept, the lower one stays
};

// Output error (q - w)^T H (q - w) of one row after each stage: after the coding pass, then after every refit and
// every descent sweep in turn. Never increasing. Under frozen_guard the stages are those of the refit the row kept.
struct RowTrace {
    std::vector<double> error;
};

namespace detail {

template <unsigned Bits>
class RowCoder {
    using S = Storage<Bits>;

public:
    // h: full k x k (factor->h) or null with `diagonal` (k entries; null = identity).
    RowCoder(const Header<Bits>& header, std::size_t k, const Factor* factor, const double* diagonal,
             const std::vector<std::uint32_t>& order, const Options& options)
        : levels_(header), k_(k), factor_(factor), diagonal_(diagonal), order_(order), options_(options),
          w_(k), work_(k), level_(k), error_(k), g_(k), a_(k), ha_(k), kept_g_(k), start_g_(k), index_(k), tier_(k / kGroup),
          kept_index_(k), kept_tier_(k / kGroup), start_index_(k), start_tier_(k / kGroup), hint_(k / kGroup) {
        if (options.scale_points == 0U || options.scale_points > kMaxScalePoints)
            throw std::invalid_argument("rot-lut calib: scale_points must be 1 .. 9");
        // A tier's sum may stop once it can no longer win only when no term is negative (weights >= 0, not NaN).
        for (std::size_t j = 0; j < k && prune_; ++j) prune_ = weight(j) >= 0.0;
    }

    void run(const float* source, std::uint8_t* tiles, float& row_scale, RowTrace* trace) {
        double peak = 0.0;
        for (std::size_t j = 0; j < k_; ++j) {
            w_[j] = static_cast<double>(source[j]);
            if (!std::isfinite(w_[j])) throw std::invalid_argument("rot-lut calib: non-finite weight");
            peak = std::max(peak, std::fabs(w_[j]));
        }
        const auto full_scale = static_cast<float>(peak / levels_.value[Levels<Bits>::count - 1U]);
        scale_ = full_scale;
        if (trace) trace->error.clear();
        if (peak == 0.0 || !(scale_ > 0.0F)) {  // an all-zero (or underflowing) row: scale 0 codes every weight as 0
            scale_ = 0.0F;
            std::fill(index_.begin(), index_.end(), static_cast<std::uint8_t>(S::levels));
            std::fill(tier_.begin(), tier_.end(), std::uint8_t{0});
        } else {
            const bool feedback = options_.feedback && factor_ != nullptr;
            // First tier tried per group (speed only, never the result): the smallest scale that keeps the group's
            // peak at or under the top level.
            for (std::size_t g = 0; g < k_ / kGroup; ++g) {
                double group_peak = 0.0;
                for (std::size_t j = g * kGroup; j < (g + 1U) * kGroup; ++j) group_peak = std::max(group_peak, std::fabs(w_[j]));
                unsigned t = 0;
                while (t + 1U < kTiers && static_cast<double>(tier_value(t + 1U)) * peak >= group_peak) ++t;
                hint_[g] = static_cast<std::uint8_t>(t);
            }
            scale_ = start_scale(full_scale);
            const float start = scale_;
            code_pass(feedback);
            gradient();
            if (options_.rtn_guard) {
                // The nearest-level coding at the start scale (when the pass above fed errors forward) and at
                // peak / top level (when the search moved the scale): whichever has the least output error is the
                // start, so nothing below can end above plain nearest-level coding.
                if (feedback) keep_better_nearest(start);
                if (start != full_scale) keep_better_nearest(full_scale);
            }
            if (trace) trace->error.push_back(error());
            if (options_.refit && options_.joint_tiers && options_.frozen_guard) {
                // Both refits descend from the same start and neither path bounds the other: the joint refit takes
                // the larger first step and can settle where the code-keeping one still descends. The row keeps the
                // joint result unless the code-keeping stages end strictly lower, so no row ends above either.
                start_index_ = index_;
                start_tier_ = tier_;
                start_g_ = g_;
                const float start_scale_value = scale_;
                const double start_energy = energy_;
                RowTrace joint_trace, frozen_trace;
                stages(true, trace ? &joint_trace : nullptr);
                gradient();  // the energy from the codes, not the running sum of the accepted changes
                kept_index_ = index_;
                kept_tier_ = tier_;
                const float joint_scale = scale_;
                const double joint_energy = energy_;
                index_ = start_index_;
                tier_ = start_tier_;
                g_ = start_g_;
                scale_ = start_scale_value;
                energy_ = start_energy;
                stages(false, trace ? &frozen_trace : nullptr);
                gradient();
                const bool frozen_wins = energy_ < joint_energy;
                if (!frozen_wins) {
                    index_.swap(kept_index_);
                    tier_.swap(kept_tier_);
                    scale_ = joint_scale;
                    energy_ = joint_energy;
                }
                if (trace) {
                    const auto& taken = frozen_wins ? frozen_trace.error : joint_trace.error;
                    trace->error.insert(trace->error.end(), taken.begin(), taken.end());
                }
            } else {
                stages(options_.joint_tiers, trace);
            }
        }
        row_scale = scale_;
        for (std::size_t j = 0; j < k_; ++j)
            S::set_code(tiles + j / kTile * S::tile_bytes, static_cast<unsigned>(j % kTile), levels_.code[index_[j]]);
        for (std::size_t g = 0; g < k_ / kGroup; ++g)
            S::set_tier(tiles + g / kGroups * S::tile_bytes, static_cast<unsigned>(g % kGroups), tier_[g]);
    }

private:
    // (B) and (C) in turn from the current state; `joint` selects the tier refit of (B).
    void stages(bool joint, RowTrace* trace) {
        for (unsigned sweep = 0; sweep < options_.cd_sweeps || (sweep == 0U && options_.refit); ++sweep) {
            if (options_.refit) {
                refit_scale();
                if (joint) refit_tiers();
                else refit_tiers_frozen();
                refit_scale();
                gradient();
                if (trace) trace->error.push_back(error());
            }
            if (sweep < options_.cd_sweeps) {
                descend();
                if (trace) trace->error.push_back(error());
            }
        }
    }
    [[nodiscard]] double weight(std::size_t j) const noexcept {
        return factor_ ? factor_->h[j * k_ + j] : diagonal_ ? diagonal_[j] : 1.0;
    }
    [[nodiscard]] double sigma(std::size_t group) const noexcept {
        return static_cast<double>(scale_) * static_cast<double>(tier_value(tier_[group]));
    }
    // y += a * H[i] (a row of the symmetric moments), element-wise.
    void axpy_row(double a, std::size_t i, std::vector<double>& y) const noexcept {
        if (factor_) {
            axpy(a, factor_->h.data() + i * k_, y.data(), k_);
        } else {
            y[i] += a * weight(i);
        }
    }
    // sigma_[t] = scale * tier_value(t) (the products sigma() and the tier searches form) and inverse_[t] = 1 / sigma_[t]
    // for the row scale `scale`; recomputed only when the scale changes.
    void tier_scales(double scale) noexcept {
        if (scale == sigma_base_) return;
        sigma_base_ = scale;
        for (unsigned t = 0; t < kTiers; ++t) {
            sigma_[t] = scale * static_cast<double>(tier_value(t));
            inverse_[t] = 1.0 / sigma_[t];
        }
    }
    // Tier of a group for the given (error-updated) values under row scale `scale`: least diagonal-weighted error of
    // the nearest levels, ties to the larger scale (the smaller tier). error (optional) receives that least error.
    // Every tier's error is the sequential sum over the group's 32 elements; the group's hint tier is summed first and
    // another tier stops once its running sum can no longer win (no term is negative, so a sum never decreases): the
    // same tier and error as summing all sixteen in ascending order and keeping a strictly lower one.
    [[nodiscard]] std::uint8_t choose_tier(const double* values, std::size_t first, double scale, double* error = nullptr) noexcept {
        tier_scales(scale);
        const std::size_t group = first / kGroup;
        const unsigned hint = hint_[group];
        double best = HUGE_VAL;
        unsigned tier = 0;
        double e = 0.0;
        for (std::size_t j = first; j < first + kGroup; ++j) {
            const double d = values[j] - sigma_[hint] * levels_.value[levels_.nearest_quotient(values[j], sigma_[hint], inverse_[hint])];
            e += weight(j) * d * d;
        }
        if (e < best) {
            best = e;
            tier = hint;
        }
        // The other fifteen side by side, each its own sum; every four elements a tier that can no longer beat the
        // hint (its sum above it, or equal with a larger tier) leaves. The rest are complete sums, taken in ascending order.
        std::array<double, kTiers> sum{};
        std::array<std::uint8_t, kTiers> live{};
        unsigned count = 0;
        for (unsigned t = 0; t < kTiers; ++t)
            if (t != hint) live[count++] = static_cast<std::uint8_t>(t);
        for (std::size_t j = first; j < first + kGroup && count != 0U; ++j) {
            const double x = values[j], wj = weight(j);
            for (unsigned i = 0; i < count; ++i) {
                const unsigned t = live[i];
                const double d = x - sigma_[t] * levels_.value[levels_.nearest_quotient(x, sigma_[t], inverse_[t])];
                sum[t] += wj * d * d;
            }
            if (prune_ && (j - first) % 4U == 3U) {
                unsigned kept = 0;
                for (unsigned i = 0; i < count; ++i) {
                    const unsigned t = live[i];
                    if (!(sum[t] > best || (sum[t] == best && t > tier))) live[kept++] = static_cast<std::uint8_t>(t);
                }
                count = kept;
            }
        }
        for (unsigned i = 0; i < count; ++i) {
            const unsigned t = live[i];
            if (sum[t] < best || (sum[t] == best && t < tier)) {
                best = sum[t];
                tier = t;
            }
        }
        hint_[group] = static_cast<std::uint8_t>(tier);
        if (error) *error = best;
        return static_cast<std::uint8_t>(tier);
    }
    // (S): the start scale. Every candidate is judged by the diagonal-weighted error of nearest-level coding with the
    // best tier per group; the largest scale wins a tie. A scale below peak / top level clips the largest weights to
    // the top level and moves the grid of every group by a fraction of a tier step.
    [[nodiscard]] float start_scale(float full_scale) noexcept {
        float best_scale = full_scale;
        double best = HUGE_VAL;
        for (unsigned i = 0; i < options_.scale_points; ++i) {
            const auto candidate = static_cast<float>(static_cast<double>(full_scale) * kScaleSteps[i]);
            if (!(candidate > 0.0F)) break;
            double total = 0.0;
            for (std::size_t first = 0; first < k_; first += kGroup) {
                double e = 0.0;
                (void)choose_tier(w_.data(), first, static_cast<double>(candidate), &e);
                total += e;
            }
            if (total < best) {
                best = total;
                best_scale = candidate;
            }
        }
        return best_scale;
    }
    // Codes the row again with nearest levels at `scale`; the state before the call comes back unless the new coding
    // has the strictly lower output error.
    void keep_better_nearest(float scale) {
        kept_index_ = index_;
        kept_tier_ = tier_;
        kept_g_ = g_;
        const float kept_scale = scale_;
        const double kept_energy = energy_;
        scale_ = scale;
        code_pass(false);
        gradient();
        if (energy_ < kept_energy) return;
        index_.swap(kept_index_);
        tier_.swap(kept_tier_);
        g_.swap(kept_g_);
        scale_ = kept_scale;
        energy_ = kept_energy;
    }
    // (A): ascending K; with feedback the rounding error of each column moves onto the columns not coded yet.
    void code_pass(bool feedback) {
        work_ = w_;
        for (std::size_t i = 0; i < k_; ++i) {
            if (i % kGroup == 0U) tier_[i / kGroup] = choose_tier(work_.data(), i, static_cast<double>(scale_));
            const unsigned t = tier_[i / kGroup];
            const double s = sigma_[t];  // sigma(i / kGroup): choose_tier set the products for scale_
            index_[i] = static_cast<std::uint8_t>(levels_.nearest_quotient(work_[i], s, inverse_[t]));
            if (!feedback) continue;
            const double* ui = factor_->u.data() + i * k_;
            const double err = (work_[i] - s * levels_.value[index_[i]]) / ui[i];
            axpy(-err, ui + i + 1U, work_.data() + i + 1U, k_ - i - 1U);  // y - e x is y + (-e) x in IEEE
        }
    }
    // error_ = q - w and g_ = H error_ for the current codes, tiers and scale.
    void gradient() {
        std::fill(g_.begin(), g_.end(), 0.0);
        for (std::size_t j = 0; j < k_; ++j) {
            level_[j] = levels_.value[index_[j]];
            error_[j] = sigma(j / kGroup) * level_[j] - w_[j];
        }
        for (std::size_t j = 0; j < k_; ++j)
            if (error_[j] != 0.0) axpy_row(error_[j], j, g_);
        // Sequential, as std::inner_product, but under this header's contraction setting.
        double energy = 0.0;
        for (std::size_t j = 0; j < k_; ++j) energy += error_[j] * g_[j];
        energy_ = energy;
    }
    [[nodiscard]] double error() const noexcept { return std::max(0.0, energy_); }

    // (B) scale: q = s a, a = tier * level. E(s) = const - 2 s (a^T H w) + s^2 (a^T H a).
    void refit_scale() {
        std::fill(ha_.begin(), ha_.end(), 0.0);
        for (std::size_t j = 0; j < k_; ++j) {
            a_[j] = static_cast<double>(tier_value(tier_[j / kGroup])) * levels_.value[index_[j]];
            axpy_row(a_[j], j, ha_);
        }
        // H w = H (s a) - g
        double b = 0.0, c = 0.0;
        const double s = static_cast<double>(scale_);
        for (std::size_t j = 0; j < k_; ++j) {
            b += a_[j] * (s * ha_[j] - g_[j]);
            c += a_[j] * ha_[j];
        }
        if (!(c > 0.0) || !(b > 0.0)) return;
        const auto next = static_cast<float>(b / c);
        const double n = static_cast<double>(next);
        if (!(next > 0.0F) || !std::isfinite(next)) return;
        const double delta = (n * n - s * s) * c - 2.0 * (n - s) * b;
        if (!(delta < 0.0)) return;
        axpy(n - s, ha_.data(), g_.data(), k_);
        energy_ += delta;
        scale_ = next;
    }
    // (B) tiers. Joint: for every candidate tier of a group the 32 codes are picked again, in ascending K, each one
    // the level that lowers the output error most given the codes already picked (the two levels around the
    // unconstrained optimum of that coordinate; the error is a parabola in it, so one of them is the best level).
    // A coordinate step by delta changes the error by 2 delta r + delta^2 H_jj with r the current gradient of that
    // coordinate, so the sum over the group is the exact change of the output error for that tier and those codes.
    // The current tier is tried first (there the steps can only lower the error) and another tier replaces it only
    // when strictly lower: the group never ends above where it started.
    void refit_tiers() {
        const double s = static_cast<double>(scale_);
        if (!(s > 0.0)) return;
        tier_scales(s);
        if (!factor_) {
            refit_tiers_diagonal(s);
            return;
        }
        std::array<double, kGroup * kGroup> block{};  // H over the group, row a at kGroup a
        std::array<double, kGroup> r{}, q0{}, delta{}, best_delta{};
        std::array<std::uint8_t, kGroup> pick{}, best_pick{};
        for (std::size_t g = 0; g < k_ / kGroup; ++g) {
            const std::size_t first = g * kGroup;
            const double current = s * static_cast<double>(tier_value(tier_[g]));
            for (unsigned a = 0; a < kGroup; ++a) q0[a] = current * levels_.value[index_[first + a]];
            if (factor_)
                for (unsigned a = 0; a < kGroup; ++a)
                    for (unsigned b = 0; b < kGroup; ++b) block[a * kGroup + b] = factor_->h[(first + a) * k_ + first + b];
            double best = 0.0;
            bool found = false;
            std::uint8_t best_tier = tier_[g];
            for (unsigned n = 0; n < kTiers; ++n) {
                const unsigned t = n == 0U ? tier_[g] : n <= tier_[g] ? n - 1U : n;
                const double sig = sigma_[t], inverse = inverse_[t];  // s * tier_value(t)
                for (unsigned a = 0; a < kGroup; ++a) r[a] = g_[first + a];
                double change = 0.0;
                for (unsigned a = 0; a < kGroup; ++a) {
                    const std::size_t j = first + a;
                    const double hjj = weight(j);
                    unsigned choice = 0;
                    double step = 0.0, step_change = HUGE_VAL;
                    if (hjj > 0.0) {
                        // r / 1 is r exactly: the plain squared error skips the division.
                        const double target = q0[a] - (hjj == 1.0 ? r[a] : r[a] / hjj);
                        const unsigned lo = levels_.below_quotient(target, sig, inverse);
                        for (unsigned candidate = lo; candidate <= lo + 1U; ++candidate) {
                            const double d = sig * levels_.value[candidate] - q0[a];
                            const double c = 2.0 * d * r[a] + d * d * hjj;
                            if (c < step_change) {
                                step_change = c;
                                step = d;
                                choice = candidate;
                            }
                        }
                    } else {  // an input without energy: the nearest level of the weight itself
                        choice = levels_.nearest_quotient(w_[j], sig, inverse);
                        step = sig * levels_.value[choice] - q0[a];
                        step_change = 2.0 * step * r[a];
                    }
                    pick[a] = static_cast<std::uint8_t>(choice);
                    delta[a] = step;
                    change += step_change;
                    if (factor_ && step != 0.0)
                        for (unsigned b = a + 1U; b < kGroup; ++b) r[b] += step * block[a * kGroup + b];
                }
                if (change < best) {
                    best = change;
                    best_tier = static_cast<std::uint8_t>(t);
                    best_pick = pick;
                    best_delta = delta;
                    found = true;
                }
            }
            if (!found) continue;
            for (unsigned a = 0; a < kGroup; ++a) {
                if (best_delta[a] != 0.0) axpy_row(best_delta[a], first + a, g_);
                index_[first + a] = best_pick[a];
            }
            tier_[g] = best_tier;
            energy_ += best;
        }
    }
    // refit_tiers without moments (H diagonal): a coordinate's step never moves the gradient of another, so the picks
    // of a tier do not depend on each other and every tier's change is formed side by side, coordinate by coordinate.
    // Each change is still the sum over the group in ascending K, every pick the same two-candidate choice, and the
    // tier is chosen in the same order: the codes, tiers and error of refit_tiers' loop.
    void refit_tiers_diagonal(double s) {
        std::array<std::array<double, kGroup>, kTiers> delta{};
        std::array<std::array<std::uint8_t, kGroup>, kTiers> pick{};
        std::array<double, kTiers> change{};
        for (std::size_t g = 0; g < k_ / kGroup; ++g) {
            const std::size_t first = g * kGroup;
            const double current = s * static_cast<double>(tier_value(tier_[g]));
            change.fill(0.0);
            for (unsigned a = 0; a < kGroup; ++a) {
                const std::size_t j = first + a;
                const double q0 = current * levels_.value[index_[j]], r = g_[j], hjj = weight(j);
                if (hjj > 0.0) {
                    const double target = q0 - (hjj == 1.0 ? r : r / hjj);
                    for (unsigned t = 0; t < kTiers; ++t) {
                        const double sig = sigma_[t];
                        const unsigned lo = levels_.below_quotient(target, sig, inverse_[t]);
                        const double d0 = sig * levels_.value[lo] - q0, d1 = sig * levels_.value[lo + 1U] - q0;
                        const double c0 = 2.0 * d0 * r + d0 * d0 * hjj, c1 = 2.0 * d1 * r + d1 * d1 * hjj;
                        // lo when its change is below HUGE_VAL, then lo + 1 when strictly below that (a select by
                        // masks: the outcome is data, and a branch on it is mispredicted half the time).
                        if (c0 < HUGE_VAL) {
                            const bool hi = c1 < c0;
                            pick[t][a] = static_cast<std::uint8_t>(lo + static_cast<unsigned>(hi));
                            delta[t][a] = select(hi, d1, d0);
                            change[t] += select(hi, c1, c0);
                        } else {
                            const bool hi = c1 < HUGE_VAL;
                            pick[t][a] = static_cast<std::uint8_t>(hi ? lo + 1U : 0U);
                            delta[t][a] = hi ? d1 : 0.0;
                            change[t] += hi ? c1 : HUGE_VAL;
                        }
                    }
                } else {  // an input without energy: the nearest level of the weight itself
                    for (unsigned t = 0; t < kTiers; ++t) {
                        const double sig = sigma_[t];
                        const unsigned choice = levels_.nearest_quotient(w_[j], sig, inverse_[t]);
                        const double step = sig * levels_.value[choice] - q0;
                        pick[t][a] = static_cast<std::uint8_t>(choice);
                        delta[t][a] = step;
                        change[t] += 2.0 * step * r;
                    }
                }
            }
            double best = 0.0;
            bool found = false;
            unsigned best_tier = tier_[g];
            for (unsigned n = 0; n < kTiers; ++n) {
                const unsigned t = n == 0U ? tier_[g] : n <= tier_[g] ? n - 1U : n;
                if (change[t] < best) {
                    best = change[t];
                    best_tier = t;
                    found = true;
                }
            }
            if (!found) continue;
            for (unsigned a = 0; a < kGroup; ++a) {
                if (delta[best_tier][a] != 0.0) axpy_row(delta[best_tier][a], first + a, g_);
                index_[first + a] = pick[best_tier][a];
            }
            tier_[g] = static_cast<std::uint8_t>(best_tier);
            energy_ += best;
        }
    }
    // (B) tiers with the codes kept: for one group with levels u, E(alpha) = const + 2 s alpha u^T H r +
    // s^2 alpha^2 u^T H u, r the error without the group. All sixteen tiers are evaluated; the current one stays unless
    // another is strictly lower.
    void refit_tiers_frozen() {
        const double s = static_cast<double>(scale_);
        for (std::size_t g = 0; g < k_ / kGroup; ++g) {
            const std::size_t first = g * kGroup;
            // Without moments H is diagonal: ha_ is zero outside the group and the update below adds step * +0 there,
            // which leaves every entry of g_ as it is (g_ never holds -0: it starts at +0 and only ever has values
            // added to it, and a round-to-nearest sum is -0 only when both terms are). Both stay within the group.
            const std::size_t span = factor_ ? k_ : kGroup, base = factor_ ? 0U : first;
            std::fill(ha_.begin() + static_cast<std::ptrdiff_t>(base), ha_.begin() + static_cast<std::ptrdiff_t>(base + span), 0.0);
            for (std::size_t j = first; j < first + kGroup; ++j) axpy_row(levels_.value[index_[j]], j, ha_);
            const double current = static_cast<double>(tier_value(tier_[g]));
            double p = 0.0, c = 0.0;
            for (std::size_t j = first; j < first + kGroup; ++j) {
                const double u = levels_.value[index_[j]];
                p += u * (g_[j] - s * current * ha_[j]);
                c += u * ha_[j];
            }
            const auto cost = [&](double alpha) { return 2.0 * s * alpha * p + s * s * alpha * alpha * c; };
            double best = cost(current);
            std::uint8_t tier = tier_[g];
            for (unsigned t = 0; t < kTiers; ++t) {
                const double e = cost(static_cast<double>(tier_value(t)));
                if (e < best) {
                    best = e;
                    tier = static_cast<std::uint8_t>(t);
                }
            }
            if (tier == tier_[g]) continue;
            const double step = s * (static_cast<double>(tier_value(tier)) - current);
            axpy(step, ha_.data() + base, g_.data() + base, span);
            energy_ += best - cost(current);
            tier_[g] = tier;
        }
    }
    // (C): one sweep in descending input energy. Moving coordinate i by delta changes the error by
    // 2 delta g_i + delta^2 H_ii; the best level is one of the two around the unconstrained optimum.
    void descend() {
        for (const std::uint32_t i : order_) {
            const double s = sigma(i / kGroup), hii = weight(i);
            if (!(s > 0.0) || !(hii > 0.0)) continue;
            const double here = levels_.value[index_[i]];
            const unsigned lo = levels_.below_floor(here - g_[i] / (hii * s));
            double best = 0.0;
            unsigned pick = index_[i];
            for (unsigned candidate = lo; candidate <= lo + 1U; ++candidate) {
                const double delta = s * (levels_.value[candidate] - here);
                const double change = 2.0 * delta * g_[i] + delta * delta * hii;
                if (change < best) {
                    best = change;
                    pick = candidate;
                }
            }
            if (pick == index_[i]) continue;
            axpy_row(s * (levels_.value[pick] - here), i, g_);
            energy_ += best;
            index_[i] = static_cast<std::uint8_t>(pick);
        }
    }

    Levels<Bits> levels_;
    std::size_t k_;
    const Factor* factor_;
    const double* diagonal_;
    const std::vector<std::uint32_t>& order_;
    Options options_;
    std::vector<double> w_, work_, level_, error_, g_, a_, ha_, kept_g_, start_g_;
    std::vector<std::uint8_t> index_, tier_, kept_index_, kept_tier_, start_index_, start_tier_, hint_;
    std::array<double, kTiers> sigma_{}, inverse_{};
    double sigma_base_ = std::numeric_limits<double>::quiet_NaN();  // the scale of sigma_ (NaN: none yet)
    float scale_ = 0.0F;
    double energy_ = 0.0;
    bool prune_ = true;
};

}  // namespace detail

// Rows of w_rot (n x k, rotated basis) -> image. factor: the verified factor of the rotated moments, or null to code
// under `diagonal` (k input energies, or null for the plain squared error). traces (optional) receives one per row.
template <unsigned Bits>
inline Image<Bits> quantise(const float* w_rot, std::size_t n, std::size_t k, const Header<Bits>& header,
                            const Factor* factor = nullptr, const double* diagonal = nullptr, const Options& options = {},
                            unsigned threads = 1U, std::vector<RowTrace>* traces = nullptr) {
    if (!w_rot) throw std::invalid_argument("rot-lut calib: no weights");
    if (factor && factor->k != k) throw std::invalid_argument("rot-lut calib: factor width");
    Image<Bits> image(header, n, k);
    std::vector<std::uint32_t> order(k);
    std::iota(order.begin(), order.end(), 0U);
    const auto energy = [&](std::uint32_t j) { return factor ? factor->h[j * k + j] : diagonal ? diagonal[j] : 1.0; };
    std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) { return energy(a) > energy(b); });
    if (traces) traces->assign(n, {});
    const unsigned nt = static_cast<unsigned>(std::max<std::size_t>(1U, std::min<std::size_t>(threads, n)));
    parallel_for(nt, nt, [&](std::size_t slice) {
        detail::RowCoder<Bits> coder(header, k, factor, diagonal, order, options);
        for (std::size_t row = slice; row < n; row += nt)
            coder.run(w_rot + row * k, image.tile(row, 0), image.row_scale[row], traces ? &(*traces)[row] : nullptr);
    });
    return image;
}

// (q - w)^T H (q - w) of one row; h full k x k symmetric, or null for the plain squared error.
inline double output_error(const float* w, const float* q, std::size_t k, const double* h) {
    std::vector<double> e(k);
    for (std::size_t j = 0; j < k; ++j) e[j] = static_cast<double>(q[j]) - static_cast<double>(w[j]);
    double sum = 0.0;
    for (std::size_t i = 0; i < k; ++i) {
        if (!h) {
            sum += e[i] * e[i];
            continue;
        }
        double acc = 0.0;
        for (std::size_t j = 0; j < k; ++j) acc += h[i * k + j] * e[j];
        sum += e[i] * acc;
    }
    return sum;
}

// Level table for a tensor. Start: the Lloyd-Max grid of the generalised Gaussian whose kurtosis is that of the
// weights divided by the RMS of their 32-group. Then `iterations` rounds of: code sampled rows, replace every magnitude
// by its least-squares value, renormalise to 127. The table with the least error wins.
// Sample: every row when there are at most sample_rows, otherwise sample_rows rows spread evenly over the rows ordered
// by their norm (ties in row order), so small and large rows are represented as they occur and a fixed stride cannot
// land on a periodic structure of the matrix. diagonal (optional, k input energies, diag(H') of the rotated moments):
// the rows are coded and the levels fitted under that weighting, i.e. under the diagonal of the output error the
// coder minimises; null = the plain squared error. The result does not depend on threads.
template <unsigned Bits>
inline Header<Bits> fit_table(const float* w_rot, std::size_t n, std::size_t k, unsigned iterations = 6U,
                              std::size_t sample_rows = kTableSampleRows, const double* diagonal = nullptr, unsigned threads = 1U) {
    using S = Storage<Bits>;
    if (!w_rot || n == 0U || !admits(k)) throw std::invalid_argument("rot-lut calib: table fit needs n x k rows, K % 256 == 0");
    if (sample_rows == 0U) throw std::invalid_argument("rot-lut calib: table fit needs at least one sample row");
    std::vector<std::size_t> chosen;
    if (n <= sample_rows) {
        chosen.resize(n);
        std::iota(chosen.begin(), chosen.end(), std::size_t{0});
    } else {
        std::vector<double> norm(n, 0.0);
        parallel_for(n, threads, [&](std::size_t r) {
            double sum = 0.0;
            for (std::size_t j = 0; j < k; ++j) sum += static_cast<double>(w_rot[r * k + j]) * static_cast<double>(w_rot[r * k + j]);
            norm[r] = sum;
        });
        std::vector<std::size_t> order(n);
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::stable_sort(order.begin(), order.end(), [&norm](std::size_t x, std::size_t y) { return norm[x] < norm[y]; });
        // The middle of each of sample_rows equal strata of the order; then back to row order.
        for (std::size_t i = 0; i < sample_rows; ++i) chosen.push_back(order[(2U * i + 1U) * n / (2U * sample_rows)]);
        std::sort(chosen.begin(), chosen.end());
    }
    std::vector<float> rows;
    rows.reserve(chosen.size() * k);
    for (const std::size_t r : chosen) rows.insert(rows.end(), w_rot + r * k, w_rot + (r + 1U) * k);
    const std::size_t count = chosen.size();
    double m2 = 0.0, m4 = 0.0, used = 0.0;
    for (std::size_t first = 0; first < rows.size(); first += kGroup) {
        double energy = 0.0;
        for (std::size_t j = first; j < first + kGroup; ++j) energy += static_cast<double>(rows[j]) * static_cast<double>(rows[j]);
        if (!(energy > 0.0)) continue;
        const double inv = static_cast<double>(kGroup) / energy;
        for (std::size_t j = first; j < first + kGroup; ++j) {
            const double x2 = static_cast<double>(rows[j]) * static_cast<double>(rows[j]) * inv;
            m2 += x2;
            m4 += x2 * x2;
        }
        used += kGroup;
    }
    if (!(used > 0.0) || !(m2 > 0.0)) return detail::integer_table<Bits>(detail::lloyd_max_magnitudes(2.0, S::levels));
    const double kurtosis = (m4 / used) / ((m2 / used) * (m2 / used));
    auto header = detail::integer_table<Bits>(detail::lloyd_max_magnitudes(detail::shape_for_kurtosis(kurtosis), S::levels));
    Header<Bits> best = header;
    double best_error = HUGE_VAL;
    Options options;
    options.feedback = false;
    options.cd_sweeps = 1U;
    options.frozen_guard = false;  // the levels are fitted on the joint coding alone, as before the guard
    // Each pass overwrites every row. Reuse the scratch and retain the serial merge order.
    std::vector<std::array<double, S::levels>> row_num(count), row_den(count);
    std::vector<double> row_error(count), magnitudes(S::levels);
    for (unsigned it = 0; it <= iterations; ++it) {
        const auto image = quantise<Bits>(rows.data(), count, k, header, nullptr, diagonal, options, threads);
        parallel_for(count, threads, [&](std::size_t r) {
            std::array<double, S::levels> num{}, den{};
            double error = 0.0;
            for (std::size_t j = 0; j < k; ++j) {
                const unsigned code = image.code(r, j);
                const double s = static_cast<double>(image.row_scale[r]) * static_cast<double>(tier_value(image.tier(r, j)));
                const double w = static_cast<double>(rows[r * k + j]);
                const double d = s * static_cast<double>(header.level(code)) - w;
                const double weight = diagonal ? diagonal[j] : 1.0;
                error += weight * d * d;
                num[code & S::index_mask] += weight * std::fabs(w) * s;
                den[code & S::index_mask] += weight * s * s;
            }
            row_num[r] = num;
            row_den[r] = den;
            row_error[r] = error;
        });
        std::array<double, S::levels> num{}, den{};
        double error = 0.0;
        for (std::size_t r = 0; r < count; ++r) {
            error += row_error[r];
            for (unsigned i = 0; i < S::levels; ++i) {
                num[i] += row_num[r][i];
                den[i] += row_den[r][i];
            }
        }
        if (error < best_error) {
            best_error = error;
            best = header;
        }
        for (unsigned i = 0; i < S::levels; ++i)
            magnitudes[i] = den[i] > 0.0 ? num[i] / den[i] : static_cast<double>(header.table[i]);
        const auto next = detail::integer_table<Bits>(magnitudes);
        if (next.table == header.table) break;
        header = next;
    }
    return best;
}

// Row-scale correction restoring the output variance of a coded row: (w^T H w / q^T H q)^(alpha / 2). h as in
// output_error. 1 when either energy is zero.
inline double iso_var_factor(const float* w, const float* q, std::size_t k, const double* h, double alpha = kIsoVarAlpha) {
    const std::vector<float> zero(k, 0.0F);
    const double ew = output_error(zero.data(), w, k, h), eq = output_error(zero.data(), q, k, h);
    if (!(ew > 0.0) || !(eq > 0.0)) return 1.0;
    return std::pow(ew / eq, 0.5 * alpha);
}
// Applies iso_var_factor, limited to [low, high], to every row scale of an image of w_rot. Returns the mean applied
// factor. The limits bound what one row can do to its logit: the two energies of a rarely used row are estimated from
// few calibration rows, and an unbounded factor there moves the output distribution more than the coding error it
// was meant to correct. The coder's own scale refit already minimises the output error, so the correction is small on
// a well-estimated row (the mean factor says how often the limits bind when it sits at one of them).
template <unsigned Bits>
inline double iso_var_head(Image<Bits>& image, const float* w_rot, const double* h, double alpha = kIsoVarAlpha,
                           unsigned threads = 1U, double low = kIsoVarMin, double high = kIsoVarMax) {
    if (!(low > 0.0) || !(low <= 1.0) || !(high >= 1.0)) throw std::invalid_argument("rot-lut calib: iso-var limits must hold 1");
    const std::size_t n = image.rows, k = image.columns;
    std::vector<double> factors(n, 1.0);
    parallel_for(n, threads, [&](std::size_t row) {
        std::vector<float> q(k);
        image.dequantise_row(row, q.data());
        factors[row] = std::min(high, std::max(low, iso_var_factor(w_rot + row * k, q.data(), k, h, alpha)));
        image.row_scale[row] = static_cast<float>(static_cast<double>(image.row_scale[row]) * factors[row]);
    });
    return std::accumulate(factors.begin(), factors.end(), 0.0) / static_cast<double>(n);
}

}  // namespace strix::weight::rot_lut::calib

#if defined(__clang__)
#pragma float_control(pop)
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
