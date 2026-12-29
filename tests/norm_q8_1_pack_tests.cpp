#include "strix/core/norm_q8_1_pack.hpp"

#include <bit>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

namespace {
using strix::core::norm_q8_1_pack;
using Warp = std::array<float, 32>;

float shuffle_sum(Warp lanes) {
    for (unsigned mask = 16; mask; mask >>= 1) {
        const auto previous = lanes;
        for (unsigned i = 0; i < 32; ++i)
            lanes[i] += previous[i ^ mask];
    }
    return lanes[0];
}

void check(const std::vector<float>& x, const std::vector<float>& gain, float eps) {
    const auto k = gain.size();
    std::vector<float> normalized(x.size());
    for (std::size_t row = 0; row < x.size(); row += k) {
        Warp totals{};
        for (unsigned w = 0; w < 8; ++w) {
            Warp lanes{};
            for (unsigned lane = 0; lane < 32; ++lane)
                for (std::size_t i = 4 * (w * 32 + lane); i < k; i += 1024)
                    for (unsigned j = 0; j < 4; ++j) {
                        const float a = x[row + i + j];
                        lanes[lane] = std::fma(a, a, lanes[lane]);
                    }
            totals[w] = shuffle_sum(lanes);
        }
        const float inv = 1.0f / std::sqrt(shuffle_sum(totals) / static_cast<float>(k) + eps);
        for (std::size_t i = 0; i < k; ++i)
            normalized[row + i] = (x[row + i] * gain[i]) * inv;
    }

    std::vector<std::int8_t> q(x.size(), -128);
    std::vector<float> scales(x.size() / 64, -1.0f);
    if (!norm_q8_1_pack(x, gain, eps, q, scales)) std::abort();
    for (std::size_t g = 0; g < scales.size(); ++g) {
        const float* p = normalized.data() + 64 * g;
        float peak = 0;
        for (unsigned j = 0; j < 64; ++j) peak = std::fmax(peak, std::fabs(p[j]));
        const float scale = peak * (1.0f / 127.0f);
        if (std::bit_cast<unsigned>(scale) != std::bit_cast<unsigned>(scales[g])) {
            std::cerr << "Scale mismatch at group " << g << '\n';
            std::exit(1);
        }
        const float multiplier = peak == 0 ? 0 : 127.0f / peak;
        for (unsigned j = 0; j < 64; ++j) {
            const float v = std::isinf(multiplier) ? 127.0f * (p[j] / peak) : p[j] * multiplier;
            int expected = static_cast<int>(std::floor(v));
            const float fraction = v - static_cast<float>(expected);
            if (fraction > 0.5f || (fraction == 0.5f && expected % 2)) ++expected;
            if (q[64 * g + j] != std::clamp(expected, -127, 127)) {
                std::cerr << "Code mismatch at group " << g << " offset " << j << '\n';
                std::exit(1);
            }
        }
    }
}
} // namespace

int main() {
    constexpr unsigned width = 3072;
    std::vector<float> gain(width);
    for (unsigned i = 0; i < width; ++i)
        gain[i] = static_cast<float>(static_cast<int>(i % 71) - 35) / 19.0f;
    for (unsigned rows : {1U, 4U, 8U, 16U, 32U}) {
        std::vector<float> x(rows * width);
        check(x, gain, 1e-5f);
        for (float magnitude : {std::numeric_limits<float>::denorm_min(), 0.013f, 1e14f, 1e30f}) {
            for (std::size_t i = 0; i < x.size(); ++i)
                x[i] = static_cast<float>(static_cast<int>((i * 37) % 257) - 128) * magnitude;
            check(x, gain, 1e-5f);
        }
    }
    // One zero among 63 unit entries. Choose epsilon for exactly unit inverse RMS.
    std::vector<float> x(64, 1.0f), weights(64, 0.5f);
    weights[0] = 127.0f;
    weights[1] = -1.5f;
    weights[2] = 2.5f;
    weights[3] = -0.5f;
    x.back() = 0;
    check(x, weights, 1.0f / 64);
    std::vector<std::int8_t> q(64);
    std::vector<float> scales(1);
    if (norm_q8_1_pack(x, weights, 0, q, scales) ||
        norm_q8_1_pack(x, weights, 1, q, {}) ||
        norm_q8_1_pack(x, {}, 1, q, scales)) return 1;
}
