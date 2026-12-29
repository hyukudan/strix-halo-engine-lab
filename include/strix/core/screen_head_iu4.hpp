#pragma once
#include "strix/core/screen_head_iu4.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::core::screen_head_iu4 {
template<unsigned N, class Read>
inline Stats rotate(Read read, Plane<N> &plane) {
    double mag[N], sum = 0, squares = 0, error = 0;
    plane = {};
    for (unsigned i = 0; i < N; i += 2) {
        const double a = read(i), b = read(i + 1);
        for (unsigned j = i; j < i + 2; ++j) {
            const double v = j == i ? a + b : a - b;
            if (!std::isfinite(v)) throw std::invalid_argument("nonfinite IU4 operand");
            if (v >= 0) plane.bits[j / 32] |= 1U << (j % 32);
            mag[j] = std::abs(v);
            sum += mag[j];
            squares += v * v;
        }
    }
    const double mean = sum / N;
    for (double m : mag) error += (m - mean) * (m - mean);
    return {mean, std::sqrt(squares), std::sqrt(error)};
}

struct Options {
    unsigned survivors = 256, candidates = 32;
    double margin = 0;
    bool greedy = true;
};
struct Result {
    unsigned id = 0;
    double score = -std::numeric_limits<double>::infinity();
    bool exhaustive = false;
    std::vector<unsigned> survivors, candidates;
};

// Host reference policy. Borrow immutable G64 planes for the lifetime of
// the index. The reference score is a serial binary64 dot, independent of
// any binding's reduction order. Only unfiltered greedy admits screening.
template<unsigned Width>
class ScreenHeadFor {
    MatrixFor<Width> weights;
    std::vector<Plane<prefix>> first;
    std::vector<Plane<Width - prefix>> last;
    std::vector<Stats> a, b;

    static void prune(std::vector<Entry> &pool, unsigned count, double &excluded,
                      std::vector<unsigned> &ids) {
        const auto end = pool.begin() + std::min<std::size_t>(pool.size(), count);
        std::partial_sort(pool.begin(), end, pool.end(), [](Entry l, Entry r) {
            return l.rank == r.rank ? l.id < r.id : l.rank > r.rank;
        });
        for (auto it = end; it != pool.end(); ++it) excluded = std::max(excluded, it->bound);
        pool.erase(end, pool.end());
        for (auto e : pool) ids.push_back(e.id);
    }

public:
    ScreenHeadFor(std::span<const std::uint8_t> codes, std::span<const std::uint16_t> scales)
        : weights{codes.data(), scales.data()} {
        const auto n = codes.size() / (Width / 2);
        if (!n || n > std::numeric_limits<unsigned>::max() || codes.size() % (Width / 2) ||
            scales.size() != n * (Width / 64)) throw std::invalid_argument("IU4 shape");
        first.resize(n);
        last.resize(n);
        a.resize(n);
        b.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            a[i] = rotate([&](unsigned j) { return weights(i * Width + j); }, first[i]);
            b[i] = rotate([&](unsigned j) { return weights(i * Width + prefix + j); }, last[i]);
        }
    }

    std::vector<Result> run(std::span<const float> x, Options opt = {}) const {
        if (x.empty() || x.size() % Width || x.size() > Width * max_rows ||
            !opt.candidates || opt.candidates > opt.survivors ||
            !std::isfinite(opt.margin) || opt.margin < 0) throw std::invalid_argument("IU4 batch or policy");
        const auto rows = static_cast<unsigned>(x.size() / Width);
        std::vector<Result> result(rows);
        std::array<Query<prefix>, max_rows> p;
        std::array<Query<Width - prefix>, max_rows> q;
        std::array<std::vector<Entry>, max_rows> pools;
        for (unsigned t = 0; t < rows; ++t) {
            const auto in = x.data() + t * Width;
            p[t].stats = rotate([&](unsigned j) { return in[j]; }, p[t].signs);
            q[t].stats = rotate([&](unsigned j) { return in[prefix + j]; }, q[t].signs);
            if (opt.greedy) pools[t].reserve(first.size());
        }
        if (opt.greedy) {
            for (unsigned i = 0; i < first.size(); ++i) {
                Entry entries[max_rows];
                screen_prefix(i, first[i], a[i], b[i].norm, p.data(), q.data(), rows, entries);
                for (unsigned t = 0; t < rows; ++t) pools[t].push_back(entries[t]);
            }
        }
        for (unsigned t = 0; t < rows; ++t) {
            auto &r = result[t];
            auto &pool = pools[t];
            double excluded = r.score, second = r.score;
            auto visit = [&](unsigned id) {
                const double y = weights.score(id, x.data() + t * Width);
                if (y > r.score || (y == r.score && id < r.id)) {
                    second = r.score;
                    r.score = y;
                    r.id = id;
                } else second = std::max(second, y);
            };
            if (opt.greedy) {
                prune(pool, opt.survivors, excluded, r.survivors);
                for (auto &e : pool) refine(e, last[e.id], b[e.id], q[t]);
                prune(pool, opt.candidates, excluded, r.candidates);
                for (unsigned id : r.candidates) visit(id);
            }
            if (needs_scan(opt.greedy, r.score, second, excluded, opt.margin)) {
                r.exhaustive = true;
                r.score = -std::numeric_limits<double>::infinity();
                for (unsigned i = 0; i < first.size(); ++i) visit(i);
            }
        }
        return result;
    }
};
using ScreenHead = ScreenHeadFor<width>;
} // namespace strix::core::screen_head_iu4
