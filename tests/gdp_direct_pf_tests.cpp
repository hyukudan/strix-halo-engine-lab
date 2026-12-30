#include "strix/hip/core/gdp_direct_pf.cuh"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strix::hip::core::gdp_direct;

// Serial token order with the incumbent 32-lane float4 reduction tree.
static float dot(const float *s, const float *x) {
    float partial[32];
    for (int i = 0; i < 32; ++i) {
        const int end = 4 * i + 3;
        float p = x[end] * s[end];
        for (int j = end - 1; j >= end - 3; --j) p = std::fma(x[j], s[j], p);
        partial[i] = p;
    }
    for (int d = 16; d; d /= 2)
        for (int i = 0; i < d; ++i) partial[i] += partial[i + d];
    return partial[0];
}

template <class X> static bool check(unsigned tokens, std::vector<float> &results, float scale = 1.f) {
    constexpr unsigned heads = 2, head = 1;
    std::mt19937 rng(52);
    auto sample = [&] { return (float(rng() % 2049U) - 1024.f) / 8192.f; };
    std::vector<float> x(tokens * heads * 704), beta(tokens * heads * 3), retain(tokens * heads);
    for (auto &a : x) a = sample() * scale;
    std::vector<X> stored(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) stored[i] = static_cast<X>(x[i]);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = float(stored[i]);
    for (auto &a : beta) a = 0.5f + sample();
    for (auto &a : retain) a = 0.85f + sample();
    float state[64][128];
    Row<8> rows[64];
    for (int v = 0; v < 64; ++v)
        for (int k = 0; k < 128; ++k) rows[v].s[k / 4 % 8][k / 32][k % 4] = state[v][k] = sample();

    std::vector<float> gate(tokens * heads * 64);
    for (auto &a : gate) a = sample();
    Prefetch<64, 256> pending[256];
    auto fetch = [&](unsigned first) {
        for (unsigned i = 0; i < 256; ++i)
            pending[i].fetch(stored.data(), beta.data(), retain.data(), first, std::min(8U, tokens - first), i, heads,
                             head, 0, gate.data());
    };
    fetch(0);
    Stage stage{};
    for (unsigned first = 0; first < tokens; first += 8) {
        for (unsigned i = 0; i < 256; ++i) pending[i].publish(stage, i);
        if (first + 8 < tokens)
            fetch(first + 8);
        // Compare both production layouts, including gate and clamped tail slots.
        for (unsigned half = 0; half < 2; ++half) {
            Tile<32> split{};
            for (unsigned i = 0; i < 128; ++i) {
                Prefetch<32> part{};
                part.fetch(stored.data(), beta.data(), retain.data(), first, std::min(8U, tokens - first),
                           i, heads, head, half * 32, gate.data());
                part.publish(split, i);
            }
            if (std::memcmp(stage.qk, split.qk, sizeof(split.qk)) ||
                std::memcmp(stage.coef, split.coef, sizeof(split.coef))) return false;
            for (unsigned t = 0; t < 8; ++t)
                for (unsigned a = 0; a < 4; ++a)
                    if (std::memcmp(stage.value[t][a] + half * 8, split.value[t][a],
                                    sizeof(split.value[t][a]))) return false;
        }
        for (unsigned t = first; t < std::min(tokens, first + 8); ++t) {
            const unsigned h = t * heads + head;
            const float *q = x.data() + h * 704;
            for (int v = 0; v < 64; ++v) {
                auto &s = state[v];
                for (auto &a : s) a *= retain[h];
                for (unsigned r = 0; r < 3; ++r) {
                    const float *key = q + 128 * (r + 1);
                    const float d = (q[512 + r * 64 + unsigned(v)] - dot(s, key)) * beta[h * 3 + r];
                    for (int k = 0; k < 128; ++k) s[k] = std::fma(key[k], d, s[k]);
                }
                const float y = rows[v].step(stage, int(t - first), v, 0);
                results.push_back(y);
                if (std::bit_cast<unsigned>(y) != std::bit_cast<unsigned>(dot(s, q)))
                    return false;
                for (int k = 0; k < 128; ++k)
                    if (std::bit_cast<unsigned>(s[k]) !=
                        std::bit_cast<unsigned>(rows[v].s[k / 4 % 8][k / 32][k % 4]))
                        return false;
            }
        }
    }
    for (auto &row : state)
        for (float a : row) results.push_back(a);
    return true;
}

int main() {
    for (unsigned t : {1U, 7U, 8U, 9U, 17U, 32U, 64U}) {
        std::vector<float> baseline;
        if (!check<float>(t, baseline)) {
            std::fprintf(stderr, "GDP recurrence mismatch T=%u\n", t);
            return 1;
        }
#ifdef __FLT16_MANT_DIG__
        std::vector<float> rounded;
        // Original samples are exactly representable in half. Exercise rounding too.
        constexpr float scale = 0.98765f;
        baseline.clear();
        if (!check<float>(t, baseline, scale) || !check<_Float16>(t, rounded, scale)) return 1;
        float output_error = 0, state_error = 0;
        for (std::size_t i = 0; i < baseline.size(); ++i) {
            float &error = i < t * 64 ? output_error : state_error;
            const float diff = std::abs(baseline[i] - rounded[i]);
            if (!std::isfinite(diff)) return 1;
            error = std::max(error, diff);
        }
        std::printf("T=%u FP16 max abs output=%g state=%g\n", t, output_error, state_error);
        if (output_error == 0 || state_error == 0 || output_error > 0.0002f || state_error > 0.0002f) return 1;
#endif
        std::printf("GDP bitwise CPU parity T=%u\n", t);
    }
}
