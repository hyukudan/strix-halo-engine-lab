#include "strix/moe/route_combine_512.cuh"

#include "strix/model_data/nemochonk_flash_422b.hpp"
#include "strix/model_data/nemochonk_nano_95b.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>

namespace {
static_assert(strix::model_data::nemochonk_flash_422b::params::moe::router_bias_space == "logit");
static_assert(strix::model_data::nemochonk_nano_95b::params::moe::router_bias_space == "score");

using Lane = strix::moe::RouteLane16;
constexpr float empty = -std::numeric_limits<float>::infinity();
using Row = std::array<float, 512>;
using Picks = std::array<unsigned, 10>;

auto weights(const Row &logits, const Picks &ids, unsigned k) {
    std::array<float, 10> w{};
    float peak = empty;
    for (unsigned j = 0; j < k; ++j) {
        const float x = logits[ids[j]];
        w[j] = std::fmin(x, 0.f) - std::log1p(std::exp(-std::fabs(x)));
        peak = std::fmax(peak, w[j]);
    }
    float sum = 0;
    for (unsigned j = 0; j < k; ++j) {
        w[j] = std::exp(w[j] - peak);
        sum += w[j];
    }
    for (unsigned j = 0; j < k; ++j) w[j] /= sum;
    return w;
}

namespace rc = strix::moe::route512;

// Simulate the simultaneous shuffle stages using snapshots of all lanes.
template<bool ScoreBias>
bool multiwave(const Row &x, const Row &bias, const Picks &expected) {
    std::array<rc::Pick, 512> lists{};
    for (unsigned i = 0; i < 512; ++i) lists[i] = rc::candidate(rc::ranking_key<ScoreBias>(x[i], bias[i]), i);
    for (unsigned span = 2; span <= 32; span *= 2) {
        for (unsigned d = span / 2; d; d >>= 1) {
            const auto prior = lists;
            for (unsigned i = 0; i < 512; ++i)
                lists[i] = rc::exchange(prior[i], prior[i ^ d], i % 32, span, d);
        }
    }
    unsigned cursor[16]{};
    Picks ids{};
    for (unsigned j = 0; j < 10; ++j) {
        std::array<rc::Pick, 16> heads{};
        for (unsigned g = 0; g < 16; ++g) heads[g] = lists[g * 32 + cursor[g]];
        for (unsigned d = 8; d; d >>= 1) {
            const auto prior = heads;
            for (unsigned g = 0; g < 16; ++g)
                if (rc::before(prior[g ^ d], prior[g])) heads[g] = prior[g ^ d];
        }
        ids[j] = heads[0].id;
        ++cursor[ids[j] / 32];
    }
    std::array<float, 10> actual{};
    for (unsigned j = 0; j < 10; ++j) actual[j] = rc::log_sigmoid(x[ids[j]]);
    const auto read = [&](unsigned j) { return actual[j]; };
    const float peak = rc::ordered_peak(read);
    for (float &v : actual) v = std::exp(v - peak);
    const float sum = rc::ordered_sum(read);
    for (float &v : actual) v /= sum;
    const auto ref = weights(x, expected, 10);
    for (unsigned j = 0; j < 10; ++j)
        if (std::bit_cast<unsigned>(actual[j]) != std::bit_cast<unsigned>(ref[j])) return false;
    return ids == expected;
}

float block_sum(std::array<float, 256> values) {
    const auto wave = [](float *v) {
        for (unsigned d = 16; d; d >>= 1)
            for (unsigned i = 0; i < d; ++i) v[i] += v[i + d];
        return v[0];
    };
    float partial[32]{};
    for (unsigned i = 0; i < 8; ++i) partial[i] = wave(values.data() + i * 32);
    return wave(partial);
}

bool combine_parity(std::mt19937 &rng, const unsigned *map, unsigned row) {
    const unsigned first = row * 10;
    std::uniform_real_distribution<float> sample(-4.f, 4.f);
    float slots[4 * 7680], gain[768], w[40], ref[768]{}, out[768]{};
    for (float &v : slots) v = sample(rng);
    for (float &v : gain) v = sample(rng);
    for (float &v : w) v = std::fabs(sample(rng)) / 20.f;
    const float scale = sample(rng);
    std::array<float, 256> ss{}, retained{};
    rc::Triple acc[256];
    for (unsigned t = 0; t < 256; ++t) {
        for (unsigned j = t; j < 768; j += 256) {
            for (unsigned i = 0; i < 10; ++i)
                ref[j] += scale * w[first + i] * slots[(map ? map[first + i] : first + i) * 768 + j];
            ss[t] += ref[j] * ref[j];
        }
        acc[t] = rc::combine(slots + t, map, w, scale, row);
        retained[t] = acc[t].squares();
        if (std::bit_cast<unsigned>(ss[t]) != std::bit_cast<unsigned>(retained[t])) return false;
    }
    const float inv = 1.f / std::sqrt(block_sum(ss) / 768.f + 1.e-6f);
    const float actual = 1.f / std::sqrt(block_sum(retained) / 768.f + 1.e-6f);
    for (unsigned t = 0; t < 256; ++t) acc[t].store(out + t, gain + t, actual);
    for (unsigned j = 0; j < 768; ++j)
        if (std::bit_cast<unsigned>(ref[j] * gain[j] * inv) != std::bit_cast<unsigned>(out[j])) return false;
    return true;
}

template<bool ScoreBias>
bool check(const Row &logits, const Row &bias, unsigned n, unsigned k) {
    Lane lanes[32];
    Lane::Head heads[32];
    Row ref;
    for (unsigned i = 0; i < 512; ++i) {
        const float base = ScoreBias ? 1.f / (1.f + std::exp(-logits[i])) : logits[i];
        ref[i] = i < n ? base + bias[i] : empty;
        lanes[i % 32].scores[i / 32] = i < n ? rc::ranking_key<ScoreBias>(logits[i], bias[i]) : empty;
    }
    for (unsigned l = 0; l < 32; ++l) heads[l] = lanes[l].maximum(l, empty);

    Picks expected{}, actual{};
    for (unsigned j = 0; j < k; ++j) {
        Lane::Head best{empty, 0};
        for (unsigned l = 0; l < 32; ++l) {
            Lane::Head scan{empty, 0};
            for (unsigned i = l; i < n; i += 32)
                if (ref[i] > scan.score) scan = {ref[i], i};
            if (heads[l].id != scan.id ||
                std::bit_cast<unsigned>(heads[l].score) != std::bit_cast<unsigned>(scan.score))
                return false;
            if (scan.score > best.score || (scan.score == best.score && scan.id < best.id))
                best = scan;
        }
        expected[j] = best.id;
        ref[best.id] = empty;

        auto wave = std::to_array(heads);
        for (unsigned d = 16; d; d >>= 1)
            for (unsigned l = 0; l < d; ++l) {
                const auto other = wave[l + d];
                if (other.score > wave[l].score ||
                    (other.score == wave[l].score && other.id < wave[l].id))
                    wave[l] = other;
            }
        actual[j] = wave[0].id;
        if (j + 1 < k)
            for (unsigned l = 0; l < 32; ++l)
                lanes[l].refresh(heads[l], l, actual[j], empty);
    }
    const auto a = weights(logits, actual, k);
    const auto b = weights(logits, expected, k);
    for (unsigned j = 0; j < k; ++j)
        if (std::bit_cast<unsigned>(a[j]) != std::bit_cast<unsigned>(b[j])) return false;
    return actual == expected && (n != 512 || k != 10 || multiwave<ScoreBias>(logits, bias, expected));
}
} // namespace

int main() {
    // Logit picks expert 0, while Score picks expert 1.
    if (!(rc::ranking_key<false>(2.f, 0.f) > rc::ranking_key<false>(1.f, .2f)) ||
        !(rc::ranking_key<true>(2.f, 0.f) < rc::ranking_key<true>(1.f, .2f)))
        return 1;
    std::mt19937 rng(1151);
    std::uniform_real_distribution<float> sample(-40.f, 40.f);
    for (unsigned v = 0; v < 4096; ++v) {
        const unsigned n = v < 2048 ? 512U : 1U + v % 512U;
        Row x{}, b{};
        for (unsigned i = 0; i < n; ++i) {
            x[i] = sample(rng);
            b[i] = sample(rng);
            switch (v % 16) {
            case 0: b[i] = -x[i]; break; // ties with different raw weights
            case 1: x[i] = -std::fabs(x[i]); b[i] = 0; break;
            case 2: b[i] = i % 32 == (v / 16) % 32 ? 100.f : 0.f; break;
            case 3: b[i] = std::floor(x[i]) - x[i]; break;
            case 4: if (i % 7 == 1) b[i] = std::numeric_limits<float>::quiet_NaN(); break;
            case 5: b[i] = empty; break;
            case 6: x[i] = b[i] = i % 2 ? -0.f : 0.f; break;
            case 7: b[i] = i / 32 == (v / 16) % 16 ? 100.f : 0.f; break; // ten winners in one wave
            default: break;
            }
        }
        const unsigned k = std::min(n, 10U);
        if (!check<false>(x, b, n, k) || !check<true>(x, b, n, k)) {
            std::fprintf(stderr, "route mismatch vector %u n=%u\n", v, n);
            return 1;
        }
    }
    std::array<unsigned, 40> map{};
    for (unsigned i = 0; i < 128; ++i) {
        const unsigned rows = 1 + i % 4;
        const unsigned row = (i / 4) % rows;
        for (unsigned j = 0; j < rows * 10; ++j) map[j] = j;
        std::shuffle(map.begin(), map.begin() + rows * 10, rng);
        if (!combine_parity(rng, nullptr, row) || !combine_parity(rng, map.data(), row)) {
            std::fprintf(stderr, "combine mismatch vector %u\n", i);
            return 1;
        }
    }
    std::puts("4096 route vectors each for Logit and Score and 256 combine vectors passed");
}
