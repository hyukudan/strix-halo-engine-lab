#pragma once
// Calibrated coding into the H64 pair formats (strix/core/rot_lut_pair.hpp: rot-lut325-h64-pair-v1,
// rot-lut275-h64-pair-v1), host only, any model. The plain coder of those formats minimises |w - q|^2 group by
// group; this one minimises the output error (w - q) H (w - q)^T of a row under the second moments H of the matrix's
// input, with the same stored bytes layout, codebook and decoder. Everything here works in the rotated basis of the
// format: the caller passes W' = W R^T (rot_lut_pair::rotate on every group of 64 columns) and the verified factor of
// H' = R H R^T (rotate_moments, then calib::verified_inverse_factor: damped H', its upper factor U with
// H'^-1 = U^T U).
//
// Per row, with G = K / 64 groups:
//   (P) the plain code of every group (the format's quantize_rotated), kept as the control;
//   (A) feedback: groups in ascending K. Group B is coded against its target t_B, which carries the errors of the
//       groups before it: the plain code of t_B is the start, then a descent under the metric of the block,
//       M_B = (U_BB^T U_BB)^-1 (the loss of the residual r = t_B - q_B once the groups after it compensate it is
//       r M_B r^T), and the residual is fed forward, t_F -= (r U_BB^-1) U_BF. The row starts from (A) or from (P),
//       whichever has the lower output error (the result is never above the plain coder's);
//   (C) cd_sweeps descent sweeps over the groups under H' itself: group g moves against the gradient (H' e)_g and the
//       block H'_gg, every step accepted only when it lowers the output error; a sweep that changes nothing ends them.
// The descent of one group is exact in the quadratic it is given: every pair tries each of the format's pair codes
// (signs included) against the change of the loss, and with `refit` the group scale moves to the stored value
// closest to its least-squares optimum s + (c . g) / (c M c). Options::feedback, refit and cd_sweeps are the same
// words as the G32 coder's (host_rot_lut_calib.hpp); its table, tier and start-scale options do not apply here.
// The result never depends on the thread count: rows are independent, every sum keeps its order, no multiply-add is
// fused (the long updates are calib::detail::axpy).
// Home: shared (host packing).
#include "strix/core/rot_lut_pair.hpp"
#include "strix/weight/formats/ieee_half.hpp"
#include "strix/weight/host_rot_lut_calib.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#if defined(__clang__)
#pragma float_control(push)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif

namespace strix::weight::rot_lut::pair_calib {

namespace pair = core::rot_lut_pair;
inline constexpr std::size_t kBlock = pair::kGroup;

// H' = R H R^T for the block rotation of the pair formats. h: k x k, full (both triangles), k a multiple of 64.
// Threaded row pass + L1-tiled 64x64 column pass; bitwise identical to the single-threaded scalar loop.
inline void rotate_moments(std::vector<double>& h, std::size_t k, unsigned threads = 1U) {
    if (k == 0U || k % kBlock != 0U || h.size() != k * k) throw std::invalid_argument("rot-lut pair calib: moments must be K x K, K % 64 == 0");
    calib::parallel_for(k, threads, [&](std::size_t i) {
        double* row = h.data() + i * k;
        for (std::size_t j = 0; j < k; j += kBlock) pair::rotate64(std::span<double, kBlock>(row + j, kBlock));
    });
    const std::size_t col_tiles = k / kBlock;
    calib::parallel_for(col_tiles, threads, [&](std::size_t tj) {
        const std::size_t j0 = tj * kBlock;
        std::array<double, kBlock * kBlock> tile;
        for (std::size_t i0 = 0; i0 < k; i0 += kBlock) {
            for (std::size_t r = 0; r < kBlock; ++r) {
                const double* src = h.data() + (i0 + r) * k + j0;
                for (std::size_t c = 0; c < kBlock; ++c) tile[c * kBlock + r] = src[c];
            }
            for (std::size_t c = 0; c < kBlock; ++c)
                pair::rotate64(std::span<double, kBlock>(tile.data() + c * kBlock, kBlock));
            for (std::size_t r = 0; r < kBlock; ++r) {
                double* dst = h.data() + (i0 + r) * k + j0;
                for (std::size_t c = 0; c < kBlock; ++c) dst[c] = tile[c * kBlock + r];
            }
        }
    });
}

// The verified inverse factor of an input's moments in the pair basis. moments: k x k with the lower triangle filled
// (the layout of a statistics file), source basis. damp: relative to the mean diagonal, 0 for damped moments.
// When act_order is true, the K / 64 blocks are sorted by descending tr(H'_gg) before Reverse-Cholesky so the highest-
// energy blocks propagate their error forward while the lowest-energy blocks land last (zero inference format change:
// code_row permutes w into solver order and unpermutes the encoded groups back to original column order).
inline calib::Factor make_factor(std::vector<double> moments, std::size_t k, double damp, unsigned threads = 1U, bool act_order = true) {
    if (k == 0U || k % kBlock != 0U || moments.size() != k * k)
        throw std::invalid_argument("rot-lut pair calib: moments must be full, width x width, width % 64 == 0");
    calib::parallel_for(k, threads, [&](std::size_t i) {
        for (std::size_t j = 0; j < i; ++j) moments[j * k + i] = moments[i * k + j];
    });
    rotate_moments(moments, k, threads);
    std::vector<std::uint32_t> order;
    if (act_order) {
        const std::size_t groups = k / kBlock;
        std::vector<double> traces(groups, 0.0);
        for (std::size_t b = 0; b < groups; ++b) {
            double tr = 0.0;
            for (std::size_t i = 0; i < kBlock; ++i) tr += moments[(b * kBlock + i) * k + b * kBlock + i];
            traces[b] = tr;
        }
        order.resize(groups);
        for (std::size_t b = 0; b < groups; ++b) order[b] = static_cast<std::uint32_t>(b);
        std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) { return traces[a] > traces[b]; });
        bool identity = true;
        for (std::size_t g = 0; g < groups; ++g)
            if (order[g] != g) {
                identity = false;
                break;
            }
        if (identity) {
            order.clear();
        } else {
            std::vector<double> permuted(k * k);
            calib::parallel_for(groups, threads, [&](std::size_t g1) {
                const std::size_t s1 = std::size_t{order[g1]} * kBlock;
                for (std::size_t g2 = 0; g2 < groups; ++g2) {
                    const std::size_t s2 = std::size_t{order[g2]} * kBlock;
                    for (std::size_t r = 0; r < kBlock; ++r)
                        std::copy_n(moments.data() + (s1 + r) * k + s2, kBlock, permuted.data() + (g1 * kBlock + r) * k + g2 * kBlock);
                }
            });
            moments.swap(permuted);
        }
    }
    calib::Factor factor = calib::verified_inverse_factor_reverse(std::move(moments), k, damp, threads);
    factor.group_order = std::move(order);
    return factor;
}

// Per group of a factor: V = U_BB^-1 (upper) and the block metric M = V V^T, both 64 x 64 row-major.
struct BlockMetrics {
    std::size_t groups = 0;
    std::vector<double> v, m;
};
inline BlockMetrics block_metrics(const calib::Factor& factor, unsigned threads = 1U) {
    const std::size_t k = factor.k, groups = k / kBlock;
    BlockMetrics out;
    out.groups = groups;
    out.v.assign(groups * kBlock * kBlock, 0.0);
    out.m.assign(groups * kBlock * kBlock, 0.0);
    calib::parallel_for(groups, threads, [&](std::size_t g) {
        const double* u = factor.u.data() + g * kBlock * k + g * kBlock;  // U_BB(i, j) = u[i * k + j]
        double* v = out.v.data() + g * kBlock * kBlock;
        // Column j of the inverse of an upper triangle by back substitution.
        for (std::size_t j = 0; j < kBlock; ++j) {
            v[j * kBlock + j] = 1.0 / u[j * k + j];
            for (std::size_t i = j; i-- > 0U;) {
                double acc = 0.0;
                for (std::size_t p = i + 1U; p <= j; ++p) acc += u[i * k + p] * v[p * kBlock + j];
                v[i * kBlock + j] = -acc / u[i * k + i];
            }
        }
        double* m = out.m.data() + g * kBlock * kBlock;
        for (std::size_t i = 0; i < kBlock; ++i)
            for (std::size_t j = 0; j <= i; ++j) {
                double acc = 0.0;
                for (std::size_t p = i; p < kBlock; ++p) acc += v[i * kBlock + p] * v[j * kBlock + p];
                m[i * kBlock + j] = acc;
                m[j * kBlock + i] = acc;
            }
    });
    return out;
}

namespace detail {

inline double scale_value(std::uint16_t bits) noexcept {
    return static_cast<double>(ieee_half::decode(bits) * pair::kUnit);  // the decoder's FP32 product
}

// The signed levels of a group's pairs in coefficient order.
template <class P>
inline void levels(const pair::Pairs& pairs, double* c) noexcept {
    for (unsigned strip = 0; strip < 8U; ++strip)
        for (unsigned j = 0; j < 4U; ++j) {
            const unsigned code = pairs.code[4U * strip + j];
            c[8U * strip + j] = static_cast<double>(P::level_x(code));
            c[8U * strip + j + 4U] = static_cast<double>(P::level_y(code));
        }
}

// Descent of one group in the quadratic r M r^T, r = target - scale * levels. g = M r on entry and on return; r, g and
// pairs are updated. m: 64 x 64 symmetric. Returns the change of the loss (<= 0).
template <class P>
inline double descend(pair::Pairs& pairs, double* r, double* g, const double* m, bool refit) noexcept {
    constexpr unsigned kRounds = 4U;
    double total = 0.0;
    std::array<double, kBlock> c, mc;
    for (unsigned round = 0; round < kRounds; ++round) {
        bool changed = false;
        const double s = scale_value(pairs.scale);
        if (s > 0.0) {
            for (unsigned p = 0; p < pair::kPairs; ++p) {
                const unsigned ix = 8U * (p / 4U) + p % 4U, iy = ix + 4U;
                const unsigned current = pairs.code[p];
                const double lx = P::level_x(current), ly = P::level_y(current);
                const double gx = g[ix], gy = g[iy];
                const double mxx = m[ix * kBlock + ix], mxy = m[ix * kBlock + iy], myy = m[iy * kBlock + iy];
                double best = 0.0, best_dx = 0.0, best_dy = 0.0;
                unsigned chosen = current;
                for (unsigned code = 0; code < P::kPairCodes; ++code) {
                    const double dx = s * (lx - static_cast<double>(P::level_x(code)));
                    const double dy = s * (ly - static_cast<double>(P::level_y(code)));
                    const double delta = 2.0 * (dx * gx + dy * gy) + (dx * dx) * mxx + 2.0 * (dx * dy) * mxy + (dy * dy) * myy;
                    if (delta < best) {
                        best = delta;
                        best_dx = dx;
                        best_dy = dy;
                        chosen = code;
                    }
                }
                if (chosen == current) continue;
                pairs.code[p] = static_cast<std::uint8_t>(chosen);
                r[ix] += best_dx;
                r[iy] += best_dy;
                calib::detail::axpy(best_dx, m + ix * kBlock, g, kBlock);
                calib::detail::axpy(best_dy, m + iy * kBlock, g, kBlock);
                total += best;
                changed = true;
            }
        }
        if (refit) {
            levels<P>(pairs, c.data());
            double cmc = 0.0, cg = 0.0;
            for (std::size_t i = 0; i < kBlock; ++i) {
                double acc = 0.0;
                const double* row = m + i * kBlock;
                for (std::size_t j = 0; j < kBlock; ++j) acc += row[j] * c[j];
                mc[i] = acc;
            }
            for (std::size_t i = 0; i < kBlock; ++i) {
                cmc += c[i] * mc[i];
                cg += c[i] * g[i];
            }
            std::uint16_t bits = 0;
            if (cmc > 0.0) {
                const double optimum = s + cg / cmc;
                if (optimum > 0.0 && pair::encode_scale(optimum / static_cast<double>(pair::kUnit), bits) && bits != 0U &&
                    bits != pairs.scale) {
                    const double ds = s - scale_value(bits);
                    const double delta = 2.0 * ds * cg + (ds * ds) * cmc;
                    if (delta < 0.0) {
                        calib::detail::axpy(ds, c.data(), r, kBlock);
                        calib::detail::axpy(ds, mc.data(), g, kBlock);
                        pairs.scale = bits;
                        total += delta;
                        changed = true;
                    }
                }
            }
        }
        if (!changed) break;
    }
    return total;
}

// Multi-scale seed for one feedback group under the exact block metric M_g: evaluates plain[g], the unweighted
// Euclidean target seed (when finite), and 2x2-metric-optimal pair codings at up to 6 deduplicated scales (plain,
// Euclidean, and weighted-RMS * {2^-1/2, 2^-1/4, 1, 2^+1/4}), keeping the candidate with the lowest exact r^T M_g r.
// Outputs chosen `best_pairs`, `r = target - q`, and `gradient = M_g r`.
inline constexpr double kFeedbackScaleFactors[4] = {
    0.7071067811865476,  // 2^(-1/2)
    0.8408964152537145,  // 2^(-1/4)
    1.0,
    1.1892071150027210,  // 2^(+1/4)
};

template <class P>
inline void seed_feedback_group(const double* target, const pair::Pairs& plain_group, const double* m, pair::Pairs& best_pairs,
                                double* best_r, double* best_g) noexcept {
    std::array<float, kBlock> start;
    bool finite = true;
    for (std::size_t i = 0; i < kBlock; ++i) {
        start[i] = static_cast<float>(target[i]);
        finite = finite && std::isfinite(start[i]);
    }
    const auto eval_candidate = [&](const pair::Pairs& cand, double* r, double* g) noexcept {
        std::array<double, kBlock> c;
        levels<P>(cand, c.data());
        const double s = scale_value(cand.scale);
        for (std::size_t i = 0; i < kBlock; ++i) r[i] = target[i] - s * c[i];
        double loss = 0.0;
        for (std::size_t i = 0; i < kBlock; ++i) {
            double acc = 0.0;
            const double* row = m + i * kBlock;
            for (std::size_t j = 0; j < kBlock; ++j) acc += row[j] * r[j];
            g[i] = acc;
            loss += r[i] * acc;
        }
        return loss;
    };
    best_pairs = plain_group;
    double best_loss = eval_candidate(best_pairs, best_r, best_g);
    if (!finite) return;

    std::array<double, kBlock> cand_r, cand_g;
    std::array<std::uint16_t, 6> scales{};
    unsigned scale_count = 0U;
    const auto add_scale = [&](std::uint16_t bits) noexcept {
        if (bits == 0U) return;
        for (unsigned k = 0U; k < scale_count; ++k)
            if (scales[k] == bits) return;
        if (scale_count < scales.size()) scales[scale_count++] = bits;
    };
    add_scale(plain_group.scale);

    // Unweighted Euclidean target seed (kept if it lowers r^T M_g r).
    try {
        const pair::Pairs euc = P::decode(P::quantize_rotated(start));
        add_scale(euc.scale);
        const double euc_loss = eval_candidate(euc, cand_r.data(), cand_g.data());
        if (euc_loss < best_loss) {
            best_loss = euc_loss;
            best_pairs = euc;
            std::copy(cand_r.begin(), cand_r.end(), best_r);
            std::copy(cand_g.begin(), cand_g.end(), best_g);
        }
    } catch (const std::overflow_error&) {
    }

    // M_g-diagonal weighted RMS scale candidates: immune to spikes in low-curvature directions of M_g.
    double w_energy = 0.0, d_sum = 0.0;
    for (std::size_t i = 0; i < kBlock; ++i) {
        const double di = m[i * kBlock + i];
        w_energy += di * (target[i] * target[i]);
        d_sum += di;
    }
    if (d_sum > 0.0 && w_energy > 0.0) {
        const double base = std::sqrt(w_energy / d_sum) * P::kSeedRms;
        for (const double f : kFeedbackScaleFactors) {
            std::uint16_t bits = 0U;
            if (pair::encode_scale(base * f, bits)) add_scale(bits);
        }
    }

    // For each deduplicated scale, pick every pair's optimal code under its 2x2 block of M_g, then score exact r^T M_g r.
    for (unsigned si = 0U; si < scale_count; ++si) {
        const std::uint16_t bits = scales[si];
        const double s = scale_value(bits);
        pair::Pairs cand{};
        cand.scale = bits;
        for (unsigned p = 0U; p < pair::kPairs; ++p) {
            const unsigned ix = 8U * (p / 4U) + p % 4U, iy = ix + 4U;
            const double tx = target[ix], ty = target[iy];
            const double mxx = m[ix * kBlock + ix], mxy = m[ix * kBlock + iy], myy = m[iy * kBlock + iy];
            double best_q = std::numeric_limits<double>::infinity();
            unsigned best_code = 0U;
            for (unsigned code = 0U; code < P::kPairCodes; ++code) {
                const double ex = tx - s * static_cast<double>(P::level_x(code));
                const double ey = ty - s * static_cast<double>(P::level_y(code));
                const double q = (ex * ex) * mxx + 2.0 * (ex * ey) * mxy + (ey * ey) * myy;
                if (q < best_q) {
                    best_q = q;
                    best_code = code;
                }
            }
            cand.code[p] = static_cast<std::uint8_t>(best_code);
        }
        const double loss = eval_candidate(cand, cand_r.data(), cand_g.data());
        if (loss < best_loss) {
            best_loss = loss;
            best_pairs = cand;
            std::copy(cand_r.begin(), cand_r.end(), best_r);
            std::copy(cand_g.begin(), cand_g.end(), best_g);
        }
    }
}

}  // namespace detail

struct RowResult {
    double weight_error = 0.0, weight_energy = 0.0;  // |q - w|^2 and |w|^2 (rotated basis)
    double output_error = 0.0, output_energy = 0.0;  // the same under H'
    double plain_output_error = 0.0;                 // of the plain code (P)
};

// One row. w: K rotated weights. groups: K / 64 coded groups of the format P (out).
// P supplies Group, kPairCodes, level_x, level_y, quantize_rotated, encode and decode (pair_calib::Format325, ...).
template <class P>
inline RowResult code_row(const float* w, const calib::Factor& factor, const BlockMetrics& metrics, const calib::Options& options,
                          typename P::Group* groups) {
    const std::size_t k = factor.k, count = k / kBlock;
    const bool ordered = !factor.group_order.empty();
    if (ordered && factor.group_order.size() != count)
        throw std::invalid_argument("rot-lut pair calib: group_order size");
    std::vector<float> w_ordered;
    const float* wr = w;
    if (ordered) {
        w_ordered.resize(k);
        for (std::size_t g = 0; g < count; ++g)
            std::copy_n(w + std::size_t{factor.group_order[g]} * kBlock, kBlock, w_ordered.data() + g * kBlock);
        wr = w_ordered.data();
    }
    const double* h = factor.h.data();
    std::vector<pair::Pairs> plain(count), coded;
    for (std::size_t g = 0; g < count; ++g)
        plain[g] = P::decode(P::quantize_rotated(std::span<const float, kBlock>(wr + g * kBlock, kBlock)));

    std::vector<double> e(k), he(k);
    // e = w - q and H' e for a coding; returns e H' e^T.
    const auto residual = [&](const std::vector<pair::Pairs>& code) {
        std::array<double, kBlock> c;
        for (std::size_t g = 0; g < count; ++g) {
            detail::levels<P>(code[g], c.data());
            const double s = detail::scale_value(code[g].scale);
            for (std::size_t i = 0; i < kBlock; ++i) e[g * kBlock + i] = static_cast<double>(wr[g * kBlock + i]) - s * c[i];
        }
        double loss = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
            double acc = 0.0;
            const double* row = h + i * k;
            for (std::size_t j = 0; j < k; ++j) acc += row[j] * e[j];
            he[i] = acc;
            loss += e[i] * acc;
        }
        return loss;
    };

    RowResult out;
    double loss = residual(plain);
    out.plain_output_error = loss;
    coded = plain;
    if (options.feedback) {
        std::vector<pair::Pairs> fed(count);
        std::vector<double> t(k);
        for (std::size_t j = 0; j < k; ++j) t[j] = static_cast<double>(wr[j]);
        std::array<double, kBlock> r, gradient, fed_forward;
        for (std::size_t g = 0; g < count; ++g) {
            const double* target = t.data() + g * kBlock;
            const double* m = metrics.m.data() + g * kBlock * kBlock;
            detail::seed_feedback_group<P>(target, plain[g], m, fed[g], r.data(), gradient.data());
            (void)detail::descend<P>(fed[g], r.data(), gradient.data(), m, options.refit);
            if (g + 1U == count) break;
            // fed_forward = r V (V upper), then t_F -= fed_forward U_BF.
            const double* v = metrics.v.data() + g * kBlock * kBlock;
            for (std::size_t j = 0; j < kBlock; ++j) {
                double acc = 0.0;
                for (std::size_t i = 0; i <= j; ++i) acc += r[i] * v[i * kBlock + j];
                fed_forward[j] = acc;
            }
            const std::size_t next = (g + 1U) * kBlock;
            for (std::size_t i = 0; i < kBlock; ++i)
                calib::detail::axpy(-fed_forward[i], factor.u.data() + (g * kBlock + i) * k + next, t.data() + next, k - next);
        }
        const double fed_loss = residual(fed);
        if (fed_loss < loss) {
            loss = fed_loss;
            coded = std::move(fed);
        } else {
            loss = residual(coded);  // e and H' e of the plain start
        }
    }
    for (unsigned sweep = 0; sweep < options.cd_sweeps; ++sweep) {
        bool changed = false;
        std::array<double, kBlock> r, gradient, block;
        for (std::size_t g = 0; g < count; ++g) {
            for (std::size_t i = 0; i < kBlock; ++i) {
                r[i] = e[g * kBlock + i];
                gradient[i] = he[g * kBlock + i];
            }
            // The diagonal block H'_gg, contiguous.
            std::array<double, kBlock * kBlock> m;
            for (std::size_t i = 0; i < kBlock; ++i)
                for (std::size_t j = 0; j < kBlock; ++j) m[i * kBlock + j] = h[(g * kBlock + i) * k + g * kBlock + j];
            const double delta = detail::descend<P>(coded[g], r.data(), gradient.data(), m.data(), options.refit);
            if (!(delta < 0.0)) continue;
            for (std::size_t i = 0; i < kBlock; ++i) {
                block[i] = r[i] - e[g * kBlock + i];
                e[g * kBlock + i] = r[i];
            }
            for (std::size_t i = 0; i < kBlock; ++i)
                if (block[i] != 0.0) calib::detail::axpy(block[i], h + (g * kBlock + i) * k, he.data(), k);
            loss += delta;
            changed = true;
        }
        if (!changed) break;
    }
    // The errors of what is stored, from the codes themselves.
    out.output_error = residual(coded);
    for (std::size_t j = 0; j < k; ++j) {
        out.weight_error += e[j] * e[j];
        out.weight_energy += static_cast<double>(wr[j]) * static_cast<double>(wr[j]);
    }
    for (std::size_t i = 0; i < k; ++i) {
        double acc = 0.0;
        const double* row = h + i * k;
        for (std::size_t j = 0; j < k; ++j) acc += row[j] * static_cast<double>(wr[j]);
        out.output_energy += static_cast<double>(wr[i]) * acc;
    }
    for (std::size_t g = 0; g < count; ++g) {
        const std::size_t dst = ordered ? std::size_t{factor.group_order[g]} : g;
        groups[dst] = P::encode(coded[g]);
    }
    return out;
}

struct MatrixResult {
    double weight_error = 0.0, weight_energy = 0.0, output_error = 0.0, output_energy = 0.0, plain_output_error = 0.0;
};

// Rows of w_rot (n x k, rotated basis) -> n * k / 64 groups in [row, group] order.
template <class P>
inline std::vector<typename P::Group> code_rows(const float* w_rot, std::size_t n, const calib::Factor& factor,
                                                const calib::Options& options, unsigned threads, MatrixResult* result = nullptr) {
    const std::size_t k = factor.k, count = k / kBlock;
    if (n == 0U || k == 0U || k % kBlock != 0U || factor.h.size() != k * k || factor.u.size() != k * k)
        throw std::invalid_argument("rot-lut pair calib: rows > 0 and a factor of a width that is a multiple of 64");
    for (std::size_t i = 0; i < n * k; ++i)
        if (!std::isfinite(w_rot[i])) throw std::invalid_argument("rot-lut pair calib: non-finite weight");
    const BlockMetrics metrics = options.feedback ? block_metrics(factor, threads) : BlockMetrics{};
    std::vector<typename P::Group> groups(n * count);
    std::vector<RowResult> rows(n);
    calib::parallel_for(n, threads, [&](std::size_t row) {
        rows[row] = code_row<P>(w_rot + row * k, factor, metrics, options, groups.data() + row * count);
    });
    if (result) {
        *result = {};
        for (const auto& r : rows) {  // in row order: the sums do not depend on the thread count
            result->weight_error += r.weight_error;
            result->weight_energy += r.weight_energy;
            result->output_error += r.output_error;
            result->output_energy += r.output_energy;
            result->plain_output_error += r.plain_output_error;
        }
    }
    return groups;
}

}  // namespace strix::weight::rot_lut::pair_calib

#if defined(__clang__)
#pragma float_control(pop)
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
