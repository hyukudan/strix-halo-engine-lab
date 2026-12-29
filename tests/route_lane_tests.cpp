#include "strix/moe/route_lane.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>

namespace {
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

bool check(const Row &logits, const Row &bias, unsigned n, unsigned k) {
    Lane lanes[32];
    Lane::Head heads[32];
    Row ref;
    for (unsigned i = 0; i < 512; ++i) {
        ref[i] = i < n ? logits[i] + bias[i] : empty;
        lanes[i % 32].scores[i / 32] = ref[i];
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
    return actual == expected;
}
} // namespace

int main() {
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
            default: break;
            }
        }
        if (!check(x, b, n, std::min(n, 10U))) {
            std::fprintf(stderr, "route mismatch vector %u n=%u\n", v, n);
            return 1;
        }
    }
    std::puts("4096 route vectors passed");
}
