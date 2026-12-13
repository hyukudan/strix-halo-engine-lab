#include "attn_core/declared_order_reference.hpp"
#include "cpu/core/gdn_reference.hpp"

#include <array>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using Floats = std::vector<float>;

void fill(Floats& x, std::mt19937& rng) {
    for (auto& f : x) f = static_cast<float>(static_cast<int>(rng() & 65535U) - 32768) / 262144.0F;
}

void equal_bits(const Floats& a, const Floats& b, const char* message) {
    if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)))
        throw std::runtime_error(message);
}

// One serial channel, with explicit rounding at each product.
float multiply(float a, float b) {
    volatile float result = a * b;
    return result;
}

void check_gdn(unsigned keys, unsigned width, std::mt19937& rng) {
    Floats q(keys), k(keys), v(width), state(keys * width), out(width), expected(width);
    fill(state, rng);
    auto reference = state;
    for (unsigned step = 0; step < 65; ++step) {
        fill(q, rng);
        fill(k, rng);
        fill(v, rng);
        const float log_decay = -0.003F * static_cast<float>(step % 5);
        const float decay = std::exp(log_decay), beta = 0.839F;
        for (unsigned j = 0; j < width; ++j) {
            float prediction = 0;
            for (unsigned i = 0; i < keys; ++i) {
                auto& s = reference[i * width + j];
                s = multiply(s, decay);
                prediction += multiply(s, k[i]);
            }
            const float delta = multiply(v[j] - prediction, beta);
            float result = 0;
            for (unsigned i = 0; i < keys; ++i) {
                auto& s = reference[i * width + j];
                s += multiply(k[i], delta);
                result += multiply(s, q[i]);
            }
            expected[j] = result;
        }
        auto& dst = step % 2 ? out : v;
        strix::cpu::gdn_reference(q, k, v, log_decay, beta, state, dst);
        equal_bits(dst, expected, "GDN output bits");
        equal_bits(state, reference, "GDN state bits");
    }
}

void check_attention(unsigned keys, unsigned width, std::mt19937& rng) {
    Floats scores(keys), values(keys * width), out(width), expected(width);
    fill(scores, rng);
    fill(values, rng);
    constexpr float sink = -0.752F, scale = 23.75F;
    const auto value = [&](std::size_t i) { return std::span(values).subspan(i * width, width); };
    strix::attn_core::declared_order::sink_head(
        out, keys, sink, scale, [&](std::size_t i) { return scores[i]; }, value);

    using strix::numeric::declared_exp;
    constexpr float low = -std::numeric_limits<float>::infinity();
    for (unsigned d = 0; d < width; ++d) {
        std::array<float, 8> maxima{}, sums{}, numerators{};
        float largest = low;
        for (unsigned w = 0; w < 8; ++w) {
            maxima[w] = low;
            for (unsigned i = w; i < keys; i += 8) {
                const auto score = multiply(scores[i], scale);
                const auto next = std::max(maxima[w], score);
                const auto correction = declared_exp(maxima[w] - next);
                const auto probability = declared_exp(score - next);
                sums[w] = multiply(sums[w], correction) + probability;
                numerators[w] = multiply(numerators[w], correction) + multiply(probability, value(i)[d]);
                maxima[w] = next;
            }
            largest = std::max(largest, maxima[w]);
        }
        largest = std::max(largest, sink);
        float total = declared_exp(sink - largest), numerator = 0;
        for (unsigned w = 0; w < 8; ++w) {
            const float f = maxima[w] == low ? 0.0F : declared_exp(maxima[w] - largest);
            total += multiply(sums[w], f);
            numerator += multiply(numerators[w], f);
        }
        expected[d] = numerator / total;
    }
    equal_bits(out, expected, "attention wave merge bits");
}
}  // namespace

int main() {
    try {
        std::mt19937 rng(24927);
        for (const auto width : {1U, 3U, 4U, 15U, 16U, 17U, 31U, 65U, 127U, 128U, 129U, 256U}) {
            for (const auto keys : {1U, 17U, 128U}) check_gdn(keys, width, rng);
            for (const auto keys : {0U, 1U, 7U, 8U, 9U, 31U, 128U, 257U}) check_attention(keys, width, rng);
        }
        std::puts("PASS GDN state and attention channel order");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
