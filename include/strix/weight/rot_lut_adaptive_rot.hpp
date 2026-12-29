#pragma once

// CPU experiment adaptive-h64-275-v1. One logical four-bit side ID per H64
// group (0.0625 bpw if packed). The existing lane tags remain reserved.
// A consumer sharing rotated activations across rows must also share the ID.
#include "strix/core/rot_lut275.hpp"
#include "strix/core/rot_lut_pair_fit.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace strix::weight::rot_lut::adaptive {
namespace lut = strix::core::rot_lut275;
namespace fit = strix::core::rot_lut_pair::fit;
using Block = std::array<float, lut::kGroup>;
using Book = lut::PairCodebook;

struct Encoded {
    lut::Pairs pairs{};
    unsigned id{};
};

// Stable xorshift masks, composed with the incumbent diagonal at compile time.
inline constexpr auto signs = [] {
    std::array<std::uint64_t, 16> table{};
    for (unsigned i = 0; i < 64; ++i)
        if (lut::negative(i)) table[0] |= std::uint64_t{1} << i;
    std::uint64_t state = 0x935e12bc7a46d801ULL;
    for (unsigned j = 1; j < table.size(); ++j) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        table[j] = table[0] ^ state;
    }
    return table;
}();

inline void diagonal(Block& x, unsigned id) {
    if (id >= signs.size()) throw std::invalid_argument("adaptive H64 sign ID");
    const auto mask = signs[id];
    for (unsigned i = 0; i < x.size(); ++i)
        if ((mask >> i) & 1U) x[i] = -x[i];
}

inline Block rotate(Block x, unsigned id) {
    diagonal(x, id);
    lut::fwht64(x);
    return x;
}

inline Block inverse(Block x, unsigned id) {
    lut::fwht64(x);
    diagonal(x, id);
    return x;
}

inline Block decode(const Encoded& data) {
    const auto& q = data.pairs;
    if (q.scale > 0x7bf8U || (q.scale & 7U)) throw std::invalid_argument("adaptive H64 scale");
    const float s = ieee_half::decode(q.scale) * lut::kUnit;
    Block y{};
    for (unsigned p = 0; p < q.code.size(); ++p) {
        const auto c = q.code[p];
        if (c >= lut::kPairCodes || (!q.scale && c)) throw std::invalid_argument("adaptive H64 code");
        y[fit::first(p)] = fit::decoded(s, lut::level_x(c));
        y[fit::first(p) + 4] = fit::decoded(s, lut::level_y(c));
    }
    return inverse(y, data.id);
}

inline Encoded encode(const Block& x) {
    double energy = 0, peak = 0;
    for (double v : x) {
        if (!std::isfinite(v)) throw std::invalid_argument("nonfinite H64 weight");
        energy += v * v;
        peak = std::max(peak, std::abs(v));
    }
    if (!energy) return {};
    const double rms = std::sqrt(energy / x.size());
    const bool spike = peak >= 4 * rms;

    // At fixed energy, minimizing sum(y^4) minimizes variance of y^2.
    // Shortlist four balanced alternatives. Always score ID zero first.
    std::array<Block, signs.size()> rotated{};
    std::array<std::pair<double, unsigned>, signs.size() - 1> rank{};
    for (unsigned id = 0; id < signs.size(); ++id) {
        rotated[id] = rotate(x, id);
        double fourth = 0;
        for (double v : rotated[id]) fourth += v * v * v * v;
        if (!std::isfinite(fourth)) throw std::overflow_error("H64 rotation overflow");
        if (id) rank[id - 1] = {fourth, id};
    }
    std::partial_sort(rank.begin(), rank.begin() + 4, rank.end());
    Encoded best{};
    double loss = std::numeric_limits<double>::infinity();
    const auto score = [&](const Encoded& trial) {
        const auto y = decode(trial);
        const double e = fit::group_error(x.data(), y.data()).error;
        if (e < loss) {
            best = trial;
            loss = e;
        }
    };
    for (unsigned j = 0; j <= 4; ++j) {
        const unsigned id = j ? rank[j - 1].second : 0;
        const auto& y = rotated[id];
        Encoded trial{{}, id};
        if (fit::search<Book>(y.data(), trial.pairs) != fit::Status::ok) continue;
        score(trial);
        // A spike spreads to magnitude peak/8. Probe scales around its
        // diagonal level, reassigning pairs on the actual binary16 grid.
        if (spike) {
            for (int step = -4; step <= 4; ++step) {
                const double target = peak / 8 * Book::kSeedFlat * (1 + step / 16.0);
                if (!fit::encode_scale(target, trial.pairs.scale) || !trial.pairs.scale) continue;
                const double s = ieee_half::decode(trial.pairs.scale) * lut::kUnit;
                for (unsigned p = 0; p < trial.pairs.code.size(); ++p) {
                    const unsigned i = fit::first(p);
                    trial.pairs.code[p] = static_cast<std::uint8_t>(fit::pair_term<Book>(y[i], y[i + 4], s).code);
                }
                score(trial);
            }
        }
    }
    if (!std::isfinite(loss)) throw std::overflow_error("adaptive H64 scale overflow");
    return best;
}
}  // namespace strix::weight::rot_lut::adaptive
