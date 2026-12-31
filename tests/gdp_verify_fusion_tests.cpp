#include "strix/core/gdp_verify_fusion_plan.hpp"
#include "strix/weight/formats/ieee_half.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

namespace {
using namespace strix::core::gdp_verify;
namespace half = strix::weight::ieee_half;
constexpr unsigned W = 704, H = W * 4, M = 64 * 128;
static_assert(!make_plan(0, 12) && !make_plan(9, 24) && !make_plan(2, 16));
static_assert(!make_plan(4, 24, UINT32_MAX) && !make_plan(2, 12, 0, UINT32_MAX));

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::abort(); } } while (false)

template<class S> S store(float x) {
    if constexpr (std::is_same_v<S, float>) {
        return x;
    } else {
        std::uint16_t bits{};
        CHECK(half::encode_finite(x, bits));
        return bits;
    }
}
float load(float x) { return x; }
float load(std::uint16_t x) { return half::decode(x); }

template<class S> void equal_bits(const S* a, const S* b, unsigned count) {
    CHECK(std::memcmp(a, b, count * sizeof(S)) == 0);
}

struct Input {
    std::array<float, 128> q;
    std::array<float, 384> k;
    std::array<float, 192> v;
    float dt, beta[3], gate[64];

    float channel(unsigned i) const {
        if (i < 128) return q[i];
        if (i < 512) return k[i - 128];
        return v[i - 512];
    }
};

float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

// Scalar arithmetic shared by both schedules. Unit norm weights, log A
// and decay bias zero. Round recurrent storage at each token boundary.
template<class S>
void evaluate(const Input& in, const float* hist, S* mem, float* out) {
    float x[W];
    constexpr float taps[] = {0.25f, -0.5f, 0.125f, 0.75f};
    for (unsigned c = 0; c < W; ++c) {
        float a = 0;
        for (unsigned j = 0; j < 4; ++j) a = std::fma(hist[c * 4 + j], taps[j], a);
        x[c] = a * sigmoid(a);
    }
    for (unsigned b = 0; b < 512; b += 128) {
        float ss = 0;
        for (unsigned i = b; i < b + 128; ++i) ss += x[i] * x[i];
        const float scale = 1.f / std::sqrt(ss + 1e-6f);
        for (unsigned i = b; i < b + 128; ++i) x[i] *= scale;
    }
    const float retain = std::exp(-std::log1p(std::exp(in.dt)));
    float norm = 0;
    for (unsigned v = 0; v < 64; ++v) {
        float s[128];
        for (unsigned i = 0; i < 128; ++i) s[i] = load(mem[v * 128 + i]) * retain;
        for (unsigned r = 0; r < 3; ++r) {
            const float* k = x + (r + 1) * 128;
            float dot = 0;
            for (unsigned i = 0; i < 128; ++i) dot += s[i] * k[i];
            const float d = (x[512 + r * 64 + v] - dot) * sigmoid(in.beta[r]);
            for (unsigned i = 0; i < 128; ++i) s[i] = std::fma(k[i], d, s[i]);
        }
        float y = 0;
        for (unsigned i = 0; i < 128; ++i) {
            y += s[i] * x[i];
            mem[v * 128 + i] = store<S>(s[i]);
        }
        out[v] = y / std::sqrt(128.f) * in.gate[v] * sigmoid(in.gate[v]);
        norm += out[v] * out[v];
    }
    for (unsigned v = 0; v < 64; ++v) out[v] /= std::sqrt(norm / 64.f + 1e-6f);
}

template<class S> struct State {
    std::vector<float> hist, output;
    std::vector<S> mem;
    explicit State(unsigned heads) : hist(heads * H), output(heads * 64), mem(heads * M) {}

    void serial(const Input* row, unsigned heads) {
        for (unsigned h = 0; h < heads; ++h) {
            float* p = hist.data() + h * H;
            for (unsigned c = 0; c < W; ++c) {
                float* a = p + c * 4;
                a[0] = a[1];
                a[1] = a[2];
                a[2] = a[3];
                a[3] = row[h].channel(c);
            }
            evaluate(row[h], p, mem.data() + h * M, output.data() + h * 64);
        }
    }

    void check(const State& other, unsigned heads) const {
        equal_bits(hist.data(), other.hist.data(), heads * H);
        equal_bits(mem.data(), other.mem.data(), heads * M);
        equal_bits(output.data(), other.output.data(), heads * 64);
    }
};

template<class S> void run(Plan p, unsigned mode) {
    const unsigned n = p.heads, t = p.tokens;
    CHECK(p.history_stride == H * n + 7 && p.memory_stride == M * n + 13);
    std::mt19937 rng(173U + mode);
    auto sample = [&]() { return static_cast<float>(rng() % 2001) / 1000.f - 1.f; };
    State<S> initial(n);
    if (mode) {
        for (float& x : initial.hist) x = mode == 1 ? 0.375f : sample();
        for (S& x : initial.mem) x = store<S>(mode == 1 ? -0.125f : sample());
    }
    std::vector<Input> rows((t + 1) * n);
    for (auto& row : rows) {
        for (auto& x : row.q) x = sample();
        for (auto& x : row.k) x = sample();
        for (auto& x : row.v) x = sample();
        for (auto& x : row.beta) x = sample();
        for (auto& x : row.gate) x = sample();
        row.dt = sample();
    }

    constexpr float guard = -1234.f;
    std::vector<float> hist(t * p.history_stride, guard), out(t * n * 64);
    std::vector<S> mem(t * p.memory_stride, store<S>(guard));
    State<S> live = initial;
    // Head-major verify. Gather each causal window directly from the
    // initial history and input rows, independently of the serial shift.
    for (unsigned h = 0; h < n; ++h) {
        S* s = live.mem.data() + h * M;
        for (unsigned u = 0; u < t; ++u) {
            float* dst = hist.data() + u * p.history_stride + h * H;
            for (unsigned c = 0; c < W; ++c) {
                for (unsigned j = 0; j < 4; ++j) {
                    const unsigned pos = u + j + 1;
                    dst[c * 4 + j] = pos < 4 ? initial.hist[h * H + c * 4 + pos]
                                              : rows[(pos - 4) * n + h].channel(c);
                }
            }
            evaluate(rows[u * n + h], dst, s, out.data() + (u * n + h) * 64);
            if (u + 1 < t) std::copy_n(s, M, mem.data() + u * p.memory_stride + h * M);
            else std::copy_n(dst, H, live.hist.data() + h * H);
        }
    }
    std::copy_n(out.data() + (t - 1) * n * 64, n * 64, live.output.data());
    State<S> serial = initial;
    for (unsigned u = 0; u < t; ++u) {
        serial.serial(rows.data() + u * n, n);
        equal_bits(serial.output.data(), out.data() + u * n * 64, n * 64);
        const float* a = hist.data() + u * p.history_stride;
        const S* b = mem.data() + u * p.memory_stride;
        equal_bits(a, serial.hist.data(), n * H);
        if (u + 1 < t) equal_bits(b, serial.mem.data(), n * M);
        for (unsigned i = n * H; i < p.history_stride; ++i) CHECK(a[i] == guard);
        for (unsigned i = u + 1 < t ? n * M : 0; i < p.memory_stride; ++i)
            CHECK(b[i] == store<S>(guard));

        const auto prefix = p.prefix(u);
        CHECK(prefix.has_value() == (t >= 2 && t <= 4));
        if (!prefix) continue;
        CHECK(prefix->committed == u + 1);
        CHECK(prefix->restore_slot.has_value() == (u + 1 < t));
        State<S> restored = live, expected = serial;
        if (prefix->restore_slot) {
            const unsigned slot = *prefix->restore_slot;
            CHECK(slot == u);
            std::copy_n(hist.data() + slot * p.history_stride, n * H, restored.hist.data());
            std::copy_n(mem.data() + slot * p.memory_stride, n * M, restored.mem.data());
        }
        equal_bits(restored.hist.data(), serial.hist.data(), n * H);
        equal_bits(restored.mem.data(), serial.mem.data(), n * M);
        restored.serial(rows.data() + t * n, n);
        expected.serial(rows.data() + t * n, n);
        restored.check(expected, n);
    }
    live.check(serial, n);
}

} // namespace

int main() {
    for (unsigned heads : {12U, 24U}) {
        for (unsigned t = 1; t <= 8; ++t) {
            const auto plan = make_plan(t, heads, 7, 13);
            CHECK(plan && !plan->prefix(t));
            const auto counts = plan->launches(32);
            CHECK(counts.before == 192 && counts.after == (t == 1 ? 192U : 96U));
            CHECK(counts.saved() == (t == 1 ? 0U : 96U));
            for (unsigned mode = 0; mode < 3; ++mode) {
                run<float>(*plan, mode);
                run<std::uint16_t>(*plan, mode);
            }
        }
    }
    std::puts("GDP verify: 96 host cases passed");
}
