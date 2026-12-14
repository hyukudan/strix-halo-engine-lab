#pragma once

// The plain search of the H64 pair formats as one host/device source (strix/core/rot_lut_pair.hpp). The host bodies
// (src/core/rot_lut_pair_body.hpp) and the device coders (src/core/rot_lut_pair_coder.hip) both instantiate it, so the
// device payload is the host payload by construction: the same rule for one pair at one scale (pair_term), the same
// FP64 scale search, seeds, four refinement steps and tie rules (search), the same order of every FP64 sum. Every
// including target compiles without floating-point contraction (strix-weight: /fp:strict or -ffp-contract=off; the
// HIP coder: -ffp-contract=off).
//
// A format trait F visible on both sides supplies (rot_lut325::PairCodebook):
//   Shape, Group, kTileBytes, kScaleOffset, kMagic, kName
//   level_x(code), level_y(code), nearest(a, b, scale), with_signs(code, x_negative, y_negative)
//   kSeedRms, kSeedPeak, kSeedFlat, kSeedTail
//   encode(Pairs) -> Group, store(tile, lane, group)
//
// search() runs over a group policy G that owns the 64 rotated coefficients and the trial and best codes:
//   bool stats(double& energy, double& peak)  false for a nonfinite coefficient; otherwise energy = the sum of v * v
//                                             over the coefficients in ascending order from 0, peak = max |v|
//   void evaluate(double scale, double& dot, unsigned& norm)
//                                             pair_term of every pair p at this scale into the trial codes; dot = the
//                                             sum of the dot terms in ascending pair order from 0, norm = the sum of
//                                             the norm terms
//   void keep(bool zero)                      best codes := trial codes, or the zero codes when zero
// Serial (below) is the host policy; the HIP coder's policy spreads one group over 32 lanes, one pair per lane, and
// forms the same ordered sums across the lanes.
// Home: shared (backend-neutral format and host reference).
#include "strix/core/rot_lut_pair.hpp"
#include "strix/weight/formats/ieee_half.hpp"

#include <cmath>
#include <cstdint>
#include <limits>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_RPAIR_FIT_HD __host__ __device__
#else
#define STRIX_RPAIR_FIT_HD
#endif

namespace strix::core::rot_lut_pair::fit {

// rot_lut_pair::encode_scale: round to the closest nonnegative binary16 with three zero mantissa bits, comparing
// the unrounded target to the midpoint to avoid double rounding. False above the largest such value or for NaN.
STRIX_RPAIR_FIT_HD inline bool encode_scale(double target, std::uint16_t& bits) {
    namespace half = weight::ieee_half;
    std::uint16_t h{};
    if (target > static_cast<double>(half::decode(0x7bf8U)) || !half::encode_finite(static_cast<float>(target), h)) return false;
    bits = static_cast<std::uint16_t>(h & 0x7ff8U);
    if (bits != 0x7bf8U) {
        const auto next = static_cast<std::uint16_t>(bits + 8U);
        const double mid = 0.5 * (static_cast<double>(half::decode(bits)) + static_cast<double>(half::decode(next)));
        if (target > mid || (target == mid && (bits & 8U))) bits = next;
    }
    return true;
}

// The four tag bits of a lane field: nibble `lane` of (magic, rows, columns, experts).
STRIX_RPAIR_FIT_HD constexpr unsigned lane_tag(unsigned magic, unsigned rows, unsigned columns, unsigned experts, unsigned lane) {
    const unsigned word = lane < 8U ? magic : lane < 16U ? rows : lane < 24U ? columns : experts;
    return (word >> (4U * (lane % 8U))) & 15U;
}

// Pair p = 4 * strip + j of a group holds the coefficients first(p) = 8 * strip + j and first(p) + 4.
STRIX_RPAIR_FIT_HD constexpr unsigned first(unsigned p) { return 8U * (p / 4U) + p % 4U; }

// One pair (u, v) at one scale: its code byte (signs included), |level|^2 and (|u|, |v|) . level in FP64.
struct PairTerm {
    unsigned code;
    unsigned norm;
    double dot;
};
template <class F>
STRIX_RPAIR_FIT_HD inline PairTerm pair_term(float u, float v, double scale) {
    const double a = std::abs(u), b = std::abs(v);
    const unsigned code = F::nearest(a, b, scale);
    const int lx = F::level_x(code), ly = F::level_y(code);
    return {F::with_signs(code, u < 0, v < 0) & 0xffU, static_cast<unsigned>(lx * lx + ly * ly), a * lx + b * ly};
}

enum class Status : int { ok = 0, nonfinite = 1, overflow = 2 };

// rot_lut_pair Body::quantize_rotated without the throw, over the group policy G. ok with the best codes in G and
// their scale in `scale` (0 with the zero codes for a zero group), nonfinite for a nonfinite rotated coefficient,
// overflow when no seed has a finite binary16 scale: the error starts at +infinity, so a group whose every seed
// leaves the finite range keeps an infinite error and is reported, never coded as zero.
template <class F, class G>
STRIX_RPAIR_FIT_HD Status search(G& group, std::uint16_t& scale) {
    double energy = 0, peak = 0;
    if (!group.stats(energy, peak)) return Status::nonfinite;
    scale = 0;
    group.keep(true);
    if (energy == 0) return Status::ok;
    double error = std::numeric_limits<double>::infinity();
    // Up to four alternations of nearest codes and the least-squares scale rounded to the stored grid; the least
    // squared error is kept (the earlier code on ties, including the canonical all-zero group).
    const auto refine = [&](double target) {
        std::uint16_t previous = 0xffffU;
        for (unsigned iter = 0; iter < 4U; ++iter) {
            std::uint16_t trial{};
            if (!encode_scale(target, trial) || trial == previous) break;
            previous = trial;
            const double s = weight::ieee_half::decode(trial) * kUnit;  // FP32 product, then widened
            double dot = 0;
            unsigned norm = 0;
            group.evaluate(s, dot, norm);
            // Squared error minus the constant input energy.
            const double e = s * (s * norm - 2 * dot);
            if (e < error) {
                error = e;
                scale = trial;
                group.keep(trial == 0U);
            }
            target = dot / (norm * static_cast<double>(kUnit));
        }
    };
    const double rms = std::sqrt(energy / kGroup);
    refine(rms * F::kSeedRms);
    refine(peak * F::kSeedPeak);
    // A flat magnitude vector (e.g. an isolated spike) has a dedicated
    // diagonal code. Otherwise seed a wider grid for the tails.
    refine(rms * (peak < 1.5 * rms ? F::kSeedFlat : F::kSeedTail));
    return std::isfinite(error) ? Status::ok : Status::overflow;
}

// The host group policy: the 64 rotated coefficients in order, the codes four to a word.
template <class F>
struct Serial {
    const float* x;
    std::uint32_t trial[kPairs / 4U]{}, best[kPairs / 4U]{};

    bool stats(double& energy, double& peak) const {
        for (unsigned i = 0; i < kGroup; ++i) {
            const double v = x[i];
            if (!std::isfinite(v)) return false;
            energy += v * v;
            peak = peak < std::abs(v) ? std::abs(v) : peak;  // std::max(peak, |v|): |v| is never NaN here
        }
        return true;
    }
    void evaluate(double scale, double& dot, unsigned& norm) {
        for (unsigned p = 0; p < kPairs; ++p) {
            if (p % 4U == 0U) trial[p / 4U] = 0;
            const PairTerm t = pair_term<F>(x[first(p)], x[first(p) + 4U], scale);
            norm += t.norm;
            dot += t.dot;
            trial[p / 4U] |= t.code << (8U * (p % 4U));
        }
    }
    void keep(bool zero) {
        for (unsigned w = 0; w < kPairs / 4U; ++w) best[w] = zero ? 0U : trial[w];
    }
};

// The plain search of one rotated group on the host: ok with its codes in `out`.
template <class F>
Status search(const float* x, Pairs& out) {
    Serial<F> group{x};
    out = Pairs{};
    const Status status = search<F>(group, out.scale);
    if (status != Status::ok) return status;
    for (unsigned p = 0; p < kPairs; ++p) out.code[p] = static_cast<std::uint8_t>(group.best[p / 4U] >> (8U * (p % 4U)));
    return status;
}

// The decoded value of one coefficient of a pair before the inverse rotation, exactly as the format's
// unpack_rotated: FP32 (binary16 scale * 1/64) times the level.
STRIX_RPAIR_FIT_HD inline float decoded(float scale, int level) { return scale * static_cast<float>(level); }

// The squared coding error and the energy of one group in FP64, in ascending column order. A matrix's relative
// weight error adds them over the groups of each row in order, then over the rows in order, divided likewise; host
// and device add them in that order, so both report the same bits.
struct GroupError {
    double error = 0, energy = 0;
};
inline GroupError group_error(const float* source, const float* decoded_source) {
    GroupError out;
    for (unsigned i = 0; i < kGroup; ++i) {
        const double w = source[i], d = static_cast<double>(decoded_source[i]) - w;
        out.error += d * d;
        out.energy += w * w;
    }
    return out;
}

}  // namespace strix::core::rot_lut_pair::fit

#undef STRIX_RPAIR_FIT_HD
