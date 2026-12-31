// CPU schedule oracle for the four-tap decode ring and the two independent
// 32-lane reductions. Compile with strict floating point and no contraction.
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>

namespace {
using Row = std::array<float, 4>;
using Head = std::array<float, 64>;

void same(float a, float b) {
    if (std::bit_cast<std::uint32_t>(a) != std::bit_cast<std::uint32_t>(b))
        throw std::runtime_error("GDP FP32 bit mismatch");
}

void history(std::mt19937 &rng) {
    std::uniform_real_distribution<float> sample(-4.f, 4.f);
    for (unsigned length = 1; length <= 65; ++length) {
        Row ref{-0.f, 0.f, sample(rng), sample(rng)};
        Row ring = ref;
        const Row weights{sample(rng), sample(rng), sample(rng), sample(rng)};
        unsigned phase = 0;
        for (unsigned step = 0; step < 3 * length; ++step) {
            const float cur = step % 7 == 0 ? -0.f : sample(rng);
            ref = {ref[1], ref[2], ref[3], cur};
            float expected = 0.f, actual = 0.f;
            for (unsigned t = 0; t < 4; ++t) {
                expected = std::fma(ref[t], weights[t], expected);
                const float v = t == 3 ? cur : ring[(phase + t + 1) & 3U];
                actual = std::fma(v, weights[t], actual);
            }
            same(expected, actual);
            ring[phase] = cur;
            phase = (phase + 1) & 3U;
            if ((step + 1) % length == 0) {
                Row snapshot{};
                for (unsigned t = 0; t < 4; ++t) {
                    snapshot[t] = ring[(phase + t) & 3U];
                    same(snapshot[t], ref[t]);
                }
                // Restore a canonical snapshot, then resume decode.
                ring = snapshot;
                phase = 0;
            }
        }
    }
}

void norm(const Head &y, const Head &gain, float eps) {
    // Reference: evaluate just the two lane-zero trees.
    Head squares{};
    for (unsigned j = 0; j < 64; ++j) squares[j] = y[j] * y[j];
    for (unsigned base : {0U, 32U})
        for (unsigned d = 16; d; d >>= 1)
            for (unsigned j = 0; j < d; ++j)
                squares[base + j] += squares[base + j + d];
    const float ref = squares[0] + squares[32];

    // One wave, with a pair of accumulators in each lane.
    std::array<std::array<float, 2>, 32> acc{};
    for (unsigned i = 0; i < 32; ++i)
        acc[i] = {y[i] * y[i], y[i + 32] * y[i + 32]};
    for (unsigned d = 16; d; d >>= 1) {
        const auto prev = acc;
        for (unsigned i = 0; i < 32; ++i)
            for (unsigned k = 0; k < 2; ++k)
                acc[i][k] += prev[i ^ d][k];
    }
    const float total = acc[0][0] + acc[0][1];
    same(ref, total);
    const float denom = std::sqrt(total / 64.f + eps);
    for (unsigned j = 0; j < 64; ++j)
        same(y[j] * gain[j] / std::sqrt(ref / 64.f + eps), y[j] * gain[j] / denom);
}
} // namespace

int main() {
    std::mt19937 rng(1151);
    history(rng);
    std::uniform_real_distribution<float> sample(-3.f, 3.f);
    Head y{}, gain{};
    for (float &g : gain) g = sample(rng);
    using F = std::numeric_limits<float>;
    for (float eps : {1e-6f, 1e-5f, F::min()}) {
        for (float v : {0.f, -0.f, F::denorm_min(), F::min(), F::max(), F::infinity(), F::quiet_NaN()}) {
            y.fill(-0.f);
            y[31] = v;
            y[32] = -v;
            norm(y, gain, eps);
        }
        for (unsigned n = 0; n < 4096; ++n) {
            for (float &v : y) v = std::ldexp(sample(rng), int(rng() % 120) - 70);
            norm(y, gain, eps);
        }
    }
    std::puts("GDP ring snapshots and Wave32 RMSNorm: FP32 bit equality passed");
}
