#include "strix/hip/core/gdp_decode_fused.cuh"
#include <array>
#include <bit>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
namespace gd = strix::hip::core::gdp_decode;
using Wave = std::array<float, 32>;
struct Quad {
    float x, y, z, w;
};

void same(float a, float b, const char *what) {
    if (std::bit_cast<unsigned>(a) != std::bit_cast<unsigned>(b))
        throw std::runtime_error(what);
}

// Compare lane zero of the full shuffle against a shrinking reduction.
float reduce(Wave x, bool fused) {
    for (unsigned d = 16; d; d >>= 1) {
        const auto prev = x;
        for (unsigned l = 0; l < (fused ? 32U : d); ++l)
            x[l] += prev[l ^ d];
    }
    return x[0];
}

void run(unsigned seed, bool ring) {
    constexpr unsigned H = 3;
    std::mt19937 rng(seed);
    auto random = [&](unsigned n) {
        std::vector<float> x(n);
        for (float &v : x)
            v = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
        return x;
    };
    auto taps = random(H * 704 * 4), history = random(H * 704 * 4), ref = history;
    auto state = random(H * 8192), expected = state, gain = random(H * 64);
    auto bias = random(H), log_a = random(H);
    unsigned phase[H][7]{};
    for (unsigned step = 0; step < 9; ++step) {
        auto q = random(H * 128), k = random(H * 384), v = random(H * 192);
        auto beta = random(H * 3), decay = random(H), gate = random(H * 64);
        decay[0] = 100.f;
        gd::Inputs a{q.data(),     k.data(),    v.data(),    taps.data(), beta.data(), decay.data(),
                     log_a.data(), bias.data(), gate.data(), gain.data(), H,           1e-5f};
        for (unsigned h = 0; h < H; ++h) {
            gd::Scratch s{}, ref_s{};
            gd::gates(a, s, h);
            const float dt = decay[h] + bias[h];
            ref_s.retain = expf(fmaxf(-20.f, -expf(log_a[h]) * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt))))));
            same(s.retain, ref_s.retain, "retain");
            for (unsigned r = 0; r < 3; ++r) {
                ref_s.beta[r] = 1.f / (1.f + expf(-beta[r * H + h]));
                same(s.beta[r], ref_s.beta[r], "beta");
            }
            for (unsigned i = 0; i < 704; ++i) {
                const unsigned seg = i < 512 ? i / 128 : 4 + (i - 512) / 64;
                const unsigned d = i < 512 ? i % 128 : i % 64;
                const unsigned off = i < 128   ? h * 128 + i
                                     : i < 512 ? ((i - 128) / 128 * H + h) * 128 + d
                                               : ((i - 512) / 64 * H + h) * 64 + d;
                const unsigned src = off + (i < 128 ? 0 : i < 512 ? H * 128 : H * 512);
                const unsigned p = (h * 704 + i) * 4;
                for (unsigned t = 0; t < 3; ++t)
                    ref[p + t] = ref[p + t + 1];
                ref[p + 3] = i < 128 ? q[off] : i < 512 ? k[off] : v[off];
                float z = 0.f;
                const unsigned slot = phase[h][seg];
                s.x[i] = gd::channel(a, history.data(), h, seg, d, slot, ring);
                for (unsigned t = 0; t < 4; ++t) {
                    same(history[p + (ring ? (slot + 1 + t) % 4 : t)], ref[p + t], "history");
                    z = fmaf(ref[p + t], taps[src * 4 + t], z);
                }
                ref_s.x[i] = z / (1.f + expf(-z));
                same(s.x[i], ref_s.x[i], "conv");
            }
            if (ring)
                for (auto &slot : phase[h])
                    slot = (slot + 1) % 4;
            float output[64]{};
            for (bool fused : {false, true}) {
                auto &buf = fused ? s : ref_s;
                auto &mem = fused ? state : expected;
                for (unsigned base = 0; base < 512; base += 128) {
                    Wave ss{};
                    for (unsigned j = 0; j < 128; ++j) {
                        float x = buf.x[base + j];
                        ss[j % 32] = fmaf(x, x, ss[j % 32]);
                    }
                    const float inv =
                        fused ? gd::l2_scale(reduce(ss, true)) : 1.f / sqrtf(reduce(ss, false) + 1e-6f);
                    for (unsigned j = 0; j < 128; ++j)
                        buf.x[base + j] *= inv;
                }
                for (unsigned n = 0; n < 64; ++n) {
                    const unsigned j = fused ? (n % 8) * 8 + n / 8 : n;
                    const unsigned b = h * 64 + j;
                    float *row = mem.data() + b * 128;
                    for (unsigned i = 0; i < 128; ++i)
                        row[i] *= buf.retain;
                    for (unsigned r = 0; r < 4; ++r) {
                        const float *x = buf.x + ((r + 1) % 4) * 128;
                        Wave dots{};
                        for (unsigned l = 0; l < 32; ++l) {
                            const unsigned i = l * 4;
                            if (fused) {
                                dots[l] = gd::dot(x + i, Quad{row[i], row[i + 1], row[i + 2], row[i + 3]});
                            } else {
                                dots[l] = x[i + 3] * row[i + 3];
                                for (unsigned t : {2U, 1U, 0U})
                                    dots[l] = fmaf(x[i + t], row[i + t], dots[l]);
                            }
                        }
                        const float sum = reduce(dots, fused);
                        if (r == 3) {
                            buf.y[j] = fused ? gd::gated(sum, gate[b])
                                             : sum * (1.f / sqrtf(128.f)) * (gate[b] / (1.f + expf(-gate[b])));
                        } else if (fused) {
                            for (unsigned i = 0; i < 128; i += 4) {
                                Quad u{row[i], row[i + 1], row[i + 2], row[i + 3]};
                                gd::reflect(u, x + i, s.x[512 + r * 64 + j], sum, s.beta[r]);
                                row[i] = u.x;
                                row[i + 1] = u.y;
                                row[i + 2] = u.z;
                                row[i + 3] = u.w;
                            }
                        } else {
                            const float delta = (buf.x[512 + r * 64 + j] - sum) * buf.beta[r];
                            for (unsigned i = 0; i < 128; ++i)
                                row[i] = fmaf(x[i], delta, row[i]);
                        }
                    }
                }
                Wave lo{}, hi{};
                for (unsigned i = 0; i < 32; ++i) {
                    lo[i] = buf.y[i] * buf.y[i];
                    hi[i] = buf.y[i + 32] * buf.y[i + 32];
                }
                const float total = reduce(lo, fused) + reduce(hi, fused);
                const float denom = fused ? gd::rms_denom(total, a.rms_eps) : sqrtf(total / 64.f + a.rms_eps);
                for (unsigned i = 0; i < 64; ++i) {
                    const float val = buf.y[i] * gain[h * 64 + i] / denom;
                    if (fused)
                        same(val, output[i], "RMSNorm");
                    else
                        output[i] = val;
                }
            }
        }
        for (unsigned i = 0; i < H * 8192; ++i)
            same(state[i], expected[i], "state");
    }
}
} // namespace

int main() {
    for (unsigned seed : {1U, 71U, 12345U})
        for (bool ring : {false, true})
            run(seed, ring);
    std::puts("GDP fused CPU parity passed");
}
