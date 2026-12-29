#include "strix/core/screen_head_rot.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

using namespace strix::core::screen_head_rot;
using Vec = std::array<float, width>;

int main() {
    static_assert(!fallback(limit) && fallback(limit + 1));
    constexpr unsigned n = 8192;
    std::mt19937 rng(43);
    std::normal_distribution<float> gaussian;
    Vec x{}, tmp{}, w{}, winner{};
    for (float &v : x) v = gaussian(rng);
    const auto norm2 = [](const Vec &a) { return std::inner_product(a.begin(), a.end(), a.begin(), 0.f); };
    const float norm = std::sqrt(norm2(x));
    Vec y = x;
    rotate(y.data(), tmp.data(), 0, 1, [] {});
    if (std::abs(norm2(y) / norm2(x) - 1.f) > 1e-5f) return 1;
    float peak = 0;
    for (float v : y) peak = std::max(peak, std::abs(v));
    const float step = peak / 15;
    unsigned planes[96][5]{};
    for (unsigned i = 0; i < width; ++i) {
        const unsigned q = unsigned(quantize(y[i], step, i ^ mix(std::bit_cast<unsigned>(norm))));
        for (unsigned p = 0; p < 5; ++p) planes[i/32][p] |= ((q >> p) & 1U) << (i%32);
    }

    struct Row { float score, f[2], dot[2], upper[2]; };
    std::vector<Row> data(n);
    Envelope env[2]{};
    float residual_sum = 0;
    // Equalized, zero-mean population. Plant a strong winner and a duplicate
    // in the same shard to exercise the incumbent's lowest-ID tie rule.
    for (unsigned r = 0; r < n; ++r) {
        for (float &v : w) v = gaussian(rng);
        if (r == 43) {
            float shift = (12.f * norm - std::inner_product(w.begin(), w.end(), x.begin(), 0.f)) / norm2(x);
            for (unsigned i = 0; i < width; ++i) w[i] += shift * x[i];
            winner = w;
        }
        if (r == 91) w = winner;
        Row &row = data[r];
        row.score = std::inner_product(w.begin(), w.end(), x.begin(), 0.f);
        rotate(w.data(), tmp.data(), 0, 1, [] {});
        const float sq = norm2(w);
        float l1 = 0;
        int dot = 0;
        for (unsigned j = 0; j < 96; ++j) {
            unsigned bits = 0;
            for (unsigned b = 0; b < 32; ++b) {
                float v = w[j*32+b];
                l1 += std::abs(v);
                bits |= unsigned(v >= 0) << b;
            }
            for (unsigned p = 0; p < 5; ++p) {
                unsigned q = planes[j][p];
                dot += plane_weight(p) * (2 * std::popcount(bits & q) - std::popcount(q));
            }
            if (j != 63 && j != 95) continue;
            const unsigned k = unsigned(j == 95);
            const Envelope e = residual(sq,l1,k ? width : prefix);
            env[k].a = std::max(env[k].a,e.a);
            env[k].b = std::max(env[k].b,e.b);
            row.f[k] = sq / l1;
            row.dot[k] = float(dot) * step;
            if (k) residual_sum += e.a / std::sqrt(float(width));
        }
    }
    unsigned reference = 0, selected = 0;
    float cut = -INFINITY;
    for (unsigned base = 0; base < n; base += 1024) {
        unsigned probe = base;
        for (unsigned r = base; r < base + 1024; ++r) {
            Row &row = data[r];
            for (unsigned k = 0; k < 2; ++k)
                row.upper[k] = row.f[k] * (row.dot[k] + env[k].allowance(norm,step));
            if (row.upper[0] > data[probe].upper[0]) probe = r;
            if (row.score > data[reference].score) reference = r;
        }
        cut = std::max(cut,data[probe].score);
    }
    unsigned kept = 0;
    for (unsigned r = n; r-- > 0;) {
        if (data[r].upper[0] < cut || data[r].upper[1] < cut) continue;
        if (!kept || data[r].score >= data[selected].score) selected = r;
        ++kept;
    }
    const float sw = residual_sum / n;
    std::printf("s_w=%.4f kept=%u/%u full=%u screened=%u\n",sw,kept,n,reference,selected);
    return !(std::abs(sw - 0.61f) < 0.02f && kept >= 2 && kept*100 < n &&
             selected == reference && reference == 43);
}
