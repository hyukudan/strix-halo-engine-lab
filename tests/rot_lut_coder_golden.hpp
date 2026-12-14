#pragma once
// Golden fixtures of the rot-lut row coder (strix/weight/host_rot_lut_calib.hpp): deterministic inputs whose coded
// bytes are pinned by digest, so a change of the coder's code that is meant to keep its bytes (a faster search, a new
// loop order) is checked against the bytes of the coder it replaces. The inputs come from a counter-based generator
// and exact IEEE operations only (no standard distribution, whose sequence differs between libraries), so the digests
// are the same on every compiler, library, instruction set and thread count. Each case covers the plain squared
// error, diagonal energies with dead inputs, or a full verified factor; weights with exact midpoint ties, zero rows,
// heavy tails or rows over thirty octaves; and the coder options that select a different path.
// Digest: FNV-1a 64 of the fitted table, the tiles, the row scales, every row trace and (iso-var cases) the head image.
#include "core/iu4_gptq.hpp"
#include "strix/weight/host_rot_lut_calib.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace rot_lut_golden {

namespace rl = strix::weight::rot_lut;
namespace calib = strix::weight::rot_lut::calib;

struct Fnv {
    std::uint64_t h = 1469598103934665603ULL;
    void bytes(const void* p, std::size_t n) {
        const auto* b = static_cast<const std::uint8_t*>(p);
        for (std::size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ULL;
    }
};

struct SplitMix {
    std::uint64_t state;
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31U);
    }
    double uniform() { return static_cast<double>(next() >> 11U) * 0x1p-53; }
    double bell() { return uniform() + uniform() + uniform() + uniform() - 2.0; }  // Irwin-Hall, variance 1/3
};

// kind 0 bell-shaped, 1 heavy tails, 2 half-integer grid (exact midpoint quotients), 3 coarse grid with zeros and zero
// rows, 4 rows over thirty octaves.
inline std::vector<float> weights(unsigned kind, std::size_t n, std::size_t k, SplitMix& g) {
    std::vector<float> w(n * k);
    for (std::size_t r = 0; r < n; ++r)
        for (std::size_t j = 0; j < k; ++j) {
            const double b = g.bell();
            double v = 0.0;
            switch (kind) {
                case 0: v = 0.02 * b; break;
                case 1: v = 0.01 * b * (g.uniform() < 0.02 ? 9.0 : 1.0); break;
                case 2: v = 0.5 * std::nearbyint(12.0 * b); break;
                case 3: v = (r % 5U == 0U || j % 7U == 0U) ? 0.0 : 0.125 * std::nearbyint(5.0 * b); break;
                default: v = std::ldexp(b, static_cast<int>(r % 30U) - 15); break;
            }
            w[r * k + j] = static_cast<float>(v);
        }
    return w;
}

struct Case {
    unsigned bits, kind, n, k, mode, variant;  // mode 0 plain, 1 diagonal, 2 factor
};

inline calib::Options options_of(unsigned variant) {
    calib::Options o;
    switch (variant) {
        case 1: o.feedback = false; o.cd_sweeps = 1U; o.frozen_guard = false; break;
        case 2: o.joint_tiers = false; break;
        case 3: o.scale_points = 1U; o.rtn_guard = false; break;
        case 4: o.cd_sweeps = 0U; break;
        default: break;
    }
    return o;
}

template <unsigned Bits>
std::uint64_t digest(const Case& c, unsigned threads) {
    SplitMix g{0x5eedULL + 1000003ULL * c.kind + 7919ULL * c.n + 131ULL * c.k + 17ULL * c.mode + c.variant + 97ULL * Bits};
    const auto w = weights(c.kind, c.n, c.k, g);
    Fnv f;
    calib::Factor factor;
    std::vector<double> diagonal;
    const calib::Factor* fp = nullptr;
    if (c.mode == 1U) {
        diagonal.resize(c.k);
        for (std::size_t j = 0; j < c.k; ++j) diagonal[j] = j % 11U == 0U ? 0.0 : 0.25 + 2.0 * g.uniform();
    } else if (c.mode == 2U) {
        const std::size_t rows = 2U * c.k + 32U;
        std::vector<float> x(rows * c.k);
        for (std::size_t r = 0; r < rows; ++r)
            for (std::size_t j = 0; j < c.k; ++j) x[r * c.k + j] = static_cast<float>(g.bell() * (1.0 + static_cast<double>(j % 13U)));
        std::vector<double> h;
        strix::core::gptq::accumulate_hessian(x.data(), rows, c.k, h);
        factor = calib::verified_inverse_factor(std::move(h), c.k, calib::kDefaultDamp, threads);
        fp = &factor;
        diagonal.resize(c.k);
        for (std::size_t j = 0; j < c.k; ++j) diagonal[j] = factor.h[j * c.k + j];
    }
    const double* dp = diagonal.empty() ? nullptr : diagonal.data();
    const auto header = calib::fit_table<Bits>(w.data(), c.n, c.k, 6U, calib::kTableSampleRows, dp, threads);
    f.bytes(header.table.data(), header.table.size());
    std::vector<calib::RowTrace> traces;
    auto image = calib::quantise<Bits>(w.data(), c.n, c.k, header, fp, c.mode == 1U ? dp : nullptr, options_of(c.variant), threads, &traces);
    f.bytes(image.tiles.data(), image.tiles.size());
    f.bytes(image.row_scale.data(), image.row_scale.size() * sizeof(float));
    for (const auto& t : traces) f.bytes(t.error.data(), t.error.size() * sizeof(double));
    if (c.mode == 2U && c.variant == 0U) {
        const double mean = calib::iso_var_head(image, w.data(), factor.h.data(), calib::kIsoVarAlpha, threads);
        f.bytes(&mean, sizeof mean);
        f.bytes(image.row_scale.data(), image.row_scale.size() * sizeof(float));
    }
    return f.h;
}

inline std::uint64_t run(const Case& c, unsigned threads) { return c.bits == 4U ? digest<4>(c, threads) : digest<6>(c, threads); }

// Every case: both widths, five weight kinds; 24 x 256 under every mode and variant, 12 x 512 (two tiles per row)
// plain and diagonal, and 530 x 256 (the table fit samples 512 of the rows ordered by norm) plain.
inline std::vector<Case> cases() {
    std::vector<Case> out;
    for (unsigned bits : {4U, 6U})
        for (unsigned kind = 0; kind < 5U; ++kind) {
            for (unsigned mode = 0; mode < 3U; ++mode)
                for (unsigned variant = 0; variant < 5U; ++variant) out.push_back({bits, kind, 24U, 256U, mode, variant});
            for (unsigned mode = 0; mode < 2U; ++mode)
                for (unsigned variant : {0U, 2U}) out.push_back({bits, kind, 12U, 512U, mode, variant});
            if (kind == 0U || kind == 3U) out.push_back({bits, kind, 530U, 256U, 0U, 0U});
        }
    return out;
}

}  // namespace rot_lut_golden
