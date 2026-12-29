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

static void set_sigma(const char *value) {
    constexpr auto key = "STRIX_NANO_SCREEN_HEAD_ROT_SIGMA";
#ifdef _WIN32
    if (_putenv_s(key, value)) std::abort();
#else
    if (*value ? setenv(key, value, 1) : unsetenv(key)) std::abort();
#endif
}

static bool check_rescore(unsigned kept, bool invalid) {
    // Reverse survivor order and tie the last row with an earlier fallback pass.
    const auto score = [](unsigned r) {
        if (r == 2 * limit - 1 || r == rows - 1) return 2.f;
        return r == 17 || r == limit - 1 ? 1.f : -1.f;
    };
    Winner result{-INFINITY, 0};
    unsigned visited = 0;
    for (unsigned block = 0; block < partials; ++block) {
        Winner group{-INFINITY, 0};
        for (unsigned wave = 0; wave < waves; ++wave) {
            const unsigned i = block * waves + wave;
            if (fallback(kept, invalid)) {
                for (unsigned r = i; r < rows; r += partials * waves) {
                    group = best(group, {score(r), r});
                    ++visited;
                }
            } else if (i < kept) {
                const unsigned r = kept - 1 - i;
                group = best(group, {score(r), r});
                ++visited;
            }
        }
        result = best(result, group);
    }
    const bool dense = invalid || kept > limit;
    return visited == (dense ? rows : kept) && result.id == (dense ? 2 * limit - 1 : 17U) &&
           result.score == (dense ? 2.f : 1.f);
}

int main() {
    static_assert(partials == 8192 && partials * waves == limit && rows == 4 * limit);
    if (!check_rescore(limit, false) || !check_rescore(limit + 1, false) ||
        !check_rescore(0, true)) return 1;
    static_assert(!fallback(39296) && fallback(157665) && fallback(0, true));
    set_sigma("");
    const float baseline = configured_sigma();
    set_sigma("8.33");
    const float tighter = configured_sigma();
    if (baseline != 9.42f || tighter != 8.33f) return 1;
    set_sigma("9.42");
    if (configured_sigma() != baseline) return 1;
    for (const char *bad : {"8.32", "9.43", "nan", "inf", "8.33x", "0"}) {
        set_sigma(bad);
        try {
            (void)configured_sigma();
            return 1;
        } catch (const std::invalid_argument &) {}
    }
    set_sigma("");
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
    std::vector<unsigned> tail(n * 32);
    std::vector<int> tail_dot(n);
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
            if (j >= 64) tail[offset(r,j-64,32)] = bits;
            for (unsigned p = 0; p < 5; ++p) {
                unsigned q = planes[j][p];
                dot += plane_weight(p) * (2 * std::popcount(bits & q) - std::popcount(q));
            }
            if (j != 63 && j != 95) continue;
            const unsigned k = unsigned(j == 95);
            tail_dot[r] = k ? dot - tail_dot[r] : dot;
            const Envelope e = residual(sq,l1,k ? width : prefix);
            env[k].a = std::max(env[k].a,e.a);
            env[k].b = std::max(env[k].b,e.b);
            row.f[k] = sq / l1;
            row.dot[k] = float(dot) * step;
            if (k) residual_sum += e.a / std::sqrt(float(width));
        }
    }
    // Read each contiguous row independently of the encoder's offset helper.
    for (unsigned r = n; r-- > 0;) {
        int dot = 0;
        for (unsigned j = 0; j < 32; ++j) {
            if (offset(r,j,32) != r*32+j) return 1;
            const unsigned bits = tail[r*32+j];
            for (unsigned p = 0; p < 5; ++p) {
                const unsigned q = planes[64+j][p];
                dot += plane_weight(p) * (2 * std::popcount(bits & q) - std::popcount(q));
            }
        }
        if (dot != tail_dot[r]) return 1;
    }
    if (!(env[0].allowance(norm,step,tighter) < env[0].allowance(norm,step,baseline))) return 1;
    unsigned previous = n;
    for (float sigma : {baseline, tighter}) {
        unsigned reference = 0;
        Winner selected{-INFINITY, 0};
        float cut = -INFINITY;
        for (unsigned base = 0; base < n; base += 1024) {
            unsigned probe = base;
            for (unsigned r = base; r < base + 1024; ++r) {
                Row &row = data[r];
                for (unsigned k = 0; k < 2; ++k)
                    row.upper[k] = row.f[k] * (row.dot[k] + env[k].allowance(norm,step,sigma));
                if (row.upper[0] > data[probe].upper[0]) probe = r;
                if (row.score > data[reference].score) reference = r;
            }
            selected = best(selected, {data[probe].score, probe});
            cut = selected.score;
        }
        unsigned kept = 0;
        for (unsigned r = n; r-- > 0;) {
            if (data[r].upper[0] < cut || data[r].upper[1] < cut) continue;
            selected = best(selected, {data[r].score, r});
            ++kept;
        }
        const float sw = residual_sum / n;
        std::printf("sigma=%.2f s_w=%.4f kept=%u/%u full=%u screened=%u\n",sigma,sw,kept,n,reference,selected.id);
        if (std::abs(sw - 0.61f) >= 0.02f || kept < 2 || kept*100 >= n ||
            kept > previous || selected.id != reference || reference != 43 ||
            std::bit_cast<unsigned>(selected.score) != std::bit_cast<unsigned>(data[reference].score))
            return 1;
        previous = kept;
    }
}
