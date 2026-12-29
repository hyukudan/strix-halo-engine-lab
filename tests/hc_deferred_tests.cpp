#include "core/hc_core.hpp"

#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
using namespace strix::core::hc;

void check(float actual, float expected) {
    if (std::bit_cast<unsigned>(actual) != std::bit_cast<unsigned>(expected)) {
        std::fprintf(stderr, "HC mismatch %a vs %a\n", actual, expected);
        std::abort();
    }
}

template <unsigned N, bool Fused>
void run(unsigned h) {
    std::mt19937 rng(17 + h);
    auto sample = [&]() { return static_cast<float>(rng() % 20001U) / 10000.F - 1.F; };
    std::vector<float> state(N * h);
    for (float& x : state) x = sample();
    auto eager = state;
    for (unsigned layer = 0; layer < 9; ++layer) {
        float mix[2][N * N], write[2][N], weights[3][N];
        for (auto& m : mix)
            for (float& x : m) x = sample();
        for (auto& w : write)
            for (float& x : w) x = sample();
        for (auto& w : weights)
            for (float& x : w) x = sample();

        // Eager reference materializes each write before any collapse.
        auto update = [&](unsigned j, unsigned step, float value) {
            float old[N];
            for (unsigned c = 0; c < N; ++c) old[c] = eager[c * h + j];
            for (unsigned r = 0; r < N; ++r) {
                float sum = write[step][r] * value;
                for (unsigned c = 0; c < N; ++c) {
                    const float m = mix[step][r * N + c];
                    sum = Fused ? std::fma(m, old[c], sum) : sum + m * old[c];
                }
                eager[r * h + j] = sum;
            }
        };
        auto read = [&](unsigned j, const float* w) {
            float sum = 0.F;
            for (unsigned r = 0; r < N; ++r) {
                const float v = eager[r * h + j];
                if constexpr (Fused) sum = std::fma(w[r], v, sum);
                else sum = r == 0 ? w[r] * v : sum + w[r] * v;
            }
            return sum;
        };
        const auto before = state;
        std::vector<float> pending(h), next(h);
        for (unsigned j = 0; j < h; ++j) {
            pending[j] = sample();
            update(j, 0, pending[j]);
            const HcWriteReadDeferred<N, Fused> first(state.data() + j, h, {mix[0], write[0], pending[j]});
            check(first.read(weights[0]), read(j, weights[0]));
            check(first.read(weights[1]), read(j, weights[1]));
            next[j] = sample() + sample();
        }
        for (unsigned i = 0; i < N * h; ++i) check(state[i], before[i]);
        for (unsigned j = 0; j < h; ++j) {
            update(j, 1, next[j]);
            const HcWrite2Read<N, Fused> second(state.data() + j, h, {mix[0], write[0], pending[j]},
                                               {mix[1], write[1], next[j]});
            check(second.read(weights[2]), read(j, weights[2]));
        }
        for (unsigned i = 0; i < N * h; ++i) check(state[i], eager[i]);
    }
}
} // namespace

int main() {
    for (unsigned h : {1U, 2U, 3U, 255U, 256U, 257U, 3072U, 3075U}) {
        run<1, false>(h);
        run<2, true>(h);
        run<3, false>(h);
        run<3, true>(h);
        run<4, false>(h);
        run<8, true>(h);
    }
}
