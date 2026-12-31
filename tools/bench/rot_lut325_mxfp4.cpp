// CPU only. Link src/core/{rot_lut325,rot_lut_pair}.cpp with C++20 and -Iinclude -Isrc.
#include "strix/core/rot_lut325.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
namespace rl = strix::core::rot_lut325;
namespace fp = strix::weight::scalar_float;

// Simulate GGUF B17, where the high nibbles hold the second half of a block.
void round_b17(std::span<float, 32> x) {
    float peak = 0;
    for (float v : x) peak = std::max(peak, std::abs(v));
    const auto exponent = static_cast<std::uint8_t>(peak ? std::ilogb(peak) - 2 + 127 : 127);
    const float scale = fp::e8m0(exponent);
    std::array<std::uint8_t, 17> block{exponent};
    for (unsigned i = 0; i < 16; ++i)
        block[i + 1] = static_cast<std::uint8_t>(fp::e2m1_encode_scaled(x[i], scale) |
                                                (fp::e2m1_encode_scaled(x[i + 16], scale) << 4));
    for (unsigned i = 0; i < 32; ++i) {
        const auto code = (block[1 + i % 16] >> (4 * (i / 16))) & 15U;
        x[i] = fp::e2m1(static_cast<std::uint8_t>(code)) * fp::e8m0(block[0]);
    }
}

void probe(rl::Shape s, bool heavy) {
    if (!s.weights()) throw std::runtime_error("invalid bank");
    std::mt19937 rng(325);
    std::normal_distribution<float> normal;
    std::student_t_distribution<float> tail(3);
    std::vector<float> x(s.weights()), y(x.size());
    for (float& v : x) v = 0.02F * (heavy ? tail(rng) / std::sqrt(3.F) : normal(rng));
    for (std::size_t i = 0; i < x.size(); i += 32)
        round_b17(std::span<float, 32>(x.data() + i, 32));
    const auto image = rl::pack(s, x);
    const auto data = rl::bytes(image);
    if (data.size() != s.bytes() || data.size() != x.size() / 64 * 26)
        throw std::runtime_error("unexpected image size");
    rl::View::open(data).unpack(y);
    double xx = 0, yy = 0, xy = 0, error = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double a = x[i], b = y[i];
        xx += a * a;
        yy += b * b;
        xy += a * b;
        error += (a - b) * (a - b);
    }
    if (!(xx > 0 && yy > 0 && std::isfinite(error))) throw std::runtime_error("invalid result");
    std::printf("%ux%u %s %zu %zu %.7f %.5f %.3f %.6f\n", s.rows, s.columns,
                heavy ? "t3" : "normal", x.size() / 32 * 17, data.size(),
                std::sqrt(error / static_cast<double>(x.size())), std::sqrt(error / xx),
                10 * std::log10(xx / error), xy / std::sqrt(xx * yy));
    std::fflush(stdout);
}
}  // namespace

int main() {
    std::puts("NxK source B17_bytes rot_bytes RMSE relative_L2 SQNR_dB cosine");
    for (rl::Shape s : {rl::Shape{4096, 768}, {768, 4096}, {7168, 1536}, {1536, 7168}})
        for (bool heavy : {false, true}) probe(s, heavy);
}
