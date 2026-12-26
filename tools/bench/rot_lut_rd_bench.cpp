// From repository root: g++ -std=c++20 -O3 -ffp-contract=off -Iinclude -Isrc tools/bench/rot_lut_rd_bench.cpp src/core/rot_lut_pair.cpp -o rdbench
// Synthetic host screen only. Count dense matrix streams, excluding common external
// shape and codec selection. No learned tables, alignment gaps or per-tile headers.
#include "core/trellis_scalar.hpp"
#include "strix/core/rot_lut225.hpp"
#include "strix/core/rot_lut275.hpp"
#include "strix/core/rot_lut325.hpp"
#include "strix/core/rot_lut_pair_fit.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
namespace rp = strix::core::rot_lut_pair;
namespace tr = strix::core::trellis;
using Vec = std::vector<float>;
constexpr unsigned rows = 32, cols = 4096, count = rows * cols, tiles = count / 256;
constexpr unsigned row_bytes = rows * sizeof(float);
static_assert(sizeof(float) == 4 && cols % 128 == 0);

double square(double x) { return x * x; }
float rms(const float* x) {
    return static_cast<float>(std::sqrt(std::inner_product(x, x + cols, x, 0.0) / cols));
}

struct Score {
    double mse{}, weighted{}, db{};
};
struct Sample {
    Vec w, rotated, activity;
    Score score(Vec y) const {
        double err = 0, weighted = 0, energy = 0;
        for (unsigned i = 0; i < count; i += 64)
            rp::inverse(std::span<float, 64>(y.data() + i, 64));
        for (unsigned i = 0; i < count; ++i) {
            double e = square(double(y[i]) - w[i]);
            err += e;
            weighted += activity[i % cols] * e;
            energy += square(w[i]);
        }
        return {err / count, weighted / (rows * std::accumulate(activity.begin(), activity.end(), 0.0)),
                10 * std::log10(energy / err)};
    }
};

// Fixed-scale trials reuse the incumbent nearest-pair rule. Tier t multiplies
// the row step by 2^((t-5)/4). Search row steps on a log grid around RMS.
template<class F>
Vec h64(const Vec& x, unsigned field) {
    Vec y(count);
    for (unsigned r = 0; r < count; r += cols) {
        const double seed = rms(&x[r]) * F::kSeedRms * rp::kUnit;
        double best = INFINITY;
        Vec trial(cols);
        const int radius = field == 16 ? 0 : 16;
        for (int j = -radius; j <= radius; ++j) {
            const float base = static_cast<float>(seed * std::exp2(j / 16.0));
            double loss = 0;
            for (unsigned g = 0; g < cols; g += 64) {
                const float* p = &x[r + g];
                rp::Pairs codes{};
                float step = base;
                if (field == 16) {
                    if (rp::fit::search<F>(p, codes) != rp::fit::Status::ok)
                        throw std::runtime_error("scale search failed");
                    step = strix::weight::ieee_half::decode(codes.scale) * rp::kUnit;
                } else {
                    double minimum = INFINITY;
                    for (int t = 0; t < (field ? 16 : 1); ++t) {
                        float s = field ? base * std::exp2(float(t - 5) * 0.25F) : base;
                        rp::fit::Serial<F> group{p};
                        double dot = 0;
                        unsigned norm = 0;
                        group.evaluate(s, dot, norm);
                        double cost = square(s) * norm - 2 * s * dot;
                        if (cost >= minimum) continue;
                        minimum = cost;
                        step = s;
                        for (unsigned k = 0; k < 32; ++k)
                            codes.code[k] = static_cast<std::uint8_t>(group.trial[k / 4] >> (8 * (k % 4)));
                    }
                }
                for (unsigned k = 0; k < 32; ++k) {
                    unsigned a = g + rp::fit::first(k);
                    trial[a] = step * float(F::level_x(codes.code[k]));
                    trial[a + 4] = step * float(F::level_y(codes.code[k]));
                }
                for (unsigned k = 0; k < 64; ++k) loss += square(double(trial[g + k]) - p[k]);
            }
            if (loss < best) {
                best = loss;
                std::copy(trial.begin(), trial.end(), y.begin() + r);
            }
        }
    }
    return y;
}

using Tile = std::array<float, 256>;
// Benchmark-only approximate beam encoder. Repeat the first 64 symbols
// and choose the least-error closed ring among the 65 possible seams.
Tile encode(const Tile& x, unsigned bits) {
    static const auto book = [] {
        Vec b(65536);
        for (unsigned i = 0; i < b.size(); ++i) b[i] = tr::mul1_value(i);
        return b;
    }();
    constexpr unsigned beam = 64;
    struct Node { float cost; unsigned state, parent; };
    std::array<Node, beam> prev{};
    std::array<Node, beam * 16> next;
    std::array<std::array<Node, beam>, 320> history;
    unsigned n = 1;
    auto less = [](Node a, Node b) { return a.cost < b.cost; };
    for (unsigned p = 0; p < history.size(); ++p) {
        unsigned m = 0;
        for (unsigned i = 0; i < n; ++i) {
            for (unsigned j = 0; j < (1U << bits); ++j) {
                unsigned state = ((prev[i].state << bits) | j) & 65535U;
                float d = x[p % 256] - book[state];
                next[m++] = {prev[i].cost + d * d, state, i};
            }
        }
        n = std::min(m, beam);
        if (m > n) std::nth_element(next.begin(), next.begin() + n, next.begin() + m, less);
        std::copy_n(next.begin(), n, prev.begin());
        history[p] = prev;
    }
    unsigned idx = static_cast<unsigned>(std::min_element(prev.begin(), prev.end(), less) - prev.begin());
    std::array<unsigned, 320> path{};
    for (unsigned p = 320; p-- > 0;) {
        Node node = history[p][idx];
        idx = node.parent;
        path[p] = node.state;
    }
    double best = INFINITY;
    unsigned seam = 0;
    for (unsigned start = 0; start <= 64; ++start) {
        unsigned state = path[start + 255];
        double error = 0;
        for (unsigned p = start; p < start + 256; ++p) {
            state = ((state << bits) | (path[p] & ((1U << bits) - 1))) & 65535U;
            error += square(double(x[p % 256]) - book[state]);
        }
        if (error < best) {
            best = error;
            seam = start;
        }
    }
    std::array<std::uint32_t, 32> ring{};
    for (unsigned p = 0; p < 256; ++p) {
        unsigned state = path[p < seam ? p + 256 : p];
        for (unsigned b = 0; b < bits; ++b) {
            unsigned pos = (p + 1) * bits - 1 - b;
            ring[pos / 32] |= ((state >> b) & 1U) << (31 - pos % 32);
        }
    }
    Tile y{};
    double actual = 0;
    for (unsigned p = 0; p < 256; ++p) {
        y[p] = book[tr::Format::state(ring.data(), int(bits), p)];
        actual += square(double(x[p]) - y[p]);
    }
    if (std::abs(actual - best) > 1e-8) throw std::runtime_error("ring mismatch");
    return y;
}

struct Trellis {
    const Vec& x;
    std::array<Vec, 4> cache;
    explicit Trellis(const Vec& input) : x(input) {}
    Vec match(unsigned bytes) {
        // Distribute whole bits deterministically in input-tile-major order.
        // Widths are recoverable from stream length and shape alone.
        unsigned units = (bytes - row_bytes) / 32, used = row_bytes;
        Vec y(count);
        for (unsigned t = 0; t < tiles; ++t) {
            unsigned bits = (t + 1) * units / tiles - t * units / tiles;
            used += unsigned(tr::Format::tile_bytes(int(bits)));
            Vec& decoded = cache.at(bits - 1);
            if (decoded.empty()) decoded.resize(count, NAN);
            unsigned origin = (t % (rows / 16)) * 16 * cols + t / (rows / 16) * 16;
            if (std::isnan(decoded[origin])) {
                Tile data{};
                for (unsigned n = 0; n < 16; ++n) {
                    float scale = rms(&x[(origin / cols + n) * cols]);
                    for (unsigned k = 0; k < 16; ++k)
                        data[tr::Format::position(k,n)] = x[origin + n * cols + k] / scale;
                }
                Tile out = encode(data, bits);
                for (unsigned n = 0; n < 16; ++n) {
                    float scale = rms(&x[(origin / cols + n) * cols]);
                    for (unsigned k = 0; k < 16; ++k)
                        decoded[origin + n * cols + k] = out[tr::Format::position(k,n)] * scale;
                }
            }
            for (unsigned n = 0; n < 16; ++n)
                std::copy_n(&decoded[origin + n * cols], 16, &y[origin + n * cols]);
        }
        if (used != bytes) throw std::runtime_error("unmatched budget");
        return y;
    }
};

template<class F>
void report(const Sample& s, Trellis& trellis) {
    constexpr unsigned incumbent = F::kTileBytes * (count / rp::kTileWeights);
    constexpr unsigned payload = incumbent - count / 64 * 2;
    const Score ref = s.score(h64<F>(s.rotated, 16));
    const Score tier = s.score(h64<F>(s.rotated, 4));
    const Score row = s.score(h64<F>(s.rotated, 0));
    auto pair = [&](const char* name, unsigned bytes, Score h) {
        Score tc = s.score(trellis.match(bytes));
        auto print = [&](const char* label, Score a) {
            std::printf("%-7s %5u %.7f %.7f %.7f %7.3f %+7.3f %+7.3f %+7.3f",
                        label, bytes, 8.0 * bytes / count, a.mse, a.weighted, a.db,
                        a.db - ref.db, a.db - tier.db, a.db - row.db);
        };
        print(name, h);
        std::puts("");
        print("mul1", tc);
        std::printf(" %+7.3f %s\n", tc.db - h.db, tc.db - h.db >= 0.5 ? "GO" : "STOP");
    };
    pair("H64", incumbent, ref);
    pair("tier4", payload + row_bytes + count / 128, tier);
    pair("row", payload + row_bytes, row);
}
} // namespace

int main() {
    std::mt19937 gen(50);
    std::normal_distribution<float> normal;
    Sample s{Vec(count), {}, Vec(cols)};
    for (float& a : s.activity) a = std::exp(normal(gen)); // synthetic diagonal E[x^2]
    for (float& w : s.w) w = normal(gen);
    for (bool heavy : {false, true}) {
        if (heavy) for (float& w : s.w) if (gen() % 100 == 0) w *= 12;
        s.rotated = s.w;
        for (unsigned i = 0; i < count; i += 64)
            rp::rotate(std::span<float, 64>(&s.rotated[i], 64));
        Trellis tc(s.rotated);
        std::puts(heavy ? "Outliers" : "Gaussian");
        std::puts("codec   bytes bpw       MSE       actMSE     SNR    dH64   dtier    drow  dmatch");
        report<strix::core::rot_lut325::PairCodebook>(s, tc);
        report<strix::core::rot_lut275::PairCodebook>(s, tc);
        report<strix::core::rot_lut225::PairCodebook>(s, tc);
    }
}
