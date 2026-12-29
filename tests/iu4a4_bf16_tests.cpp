#include "core/iu4a4_rot.hpp"

#include <bit>
#include <cmath>
#include <cstdio>
#include <random>

namespace rot = strix::core::iu4a4_rot;
namespace fly = strix::core::onfly;
using Rule = rot::WeightRule;
constexpr unsigned K = rot::kBlock;
using Pack = std::uint8_t[16 * K / 2];

bool edges() {
    Pack codes{};
    std::uint16_t w[K]{};
    for (unsigned bits : {0U, 1U, 0x8001U, 0x7f7fU, 0xff7fU}) {
        w[0] = static_cast<std::uint16_t>(bits);
        const float s = rot::requantise_bf16(w, 0, 0, 16, codes, Rule::mse_s16);
        if (!std::isfinite(s) || s == 0 || (bits == 0 && s != 1)) return false;
        const double target = fly::bf16_bits_to_f32(w[0]) / std::sqrt(double(K));
        for (unsigned i = 0; i < K; ++i)
            if (std::abs(double(s) * rot::pack_code(codes, i, 0, 16) - target) > std::abs(target) * 0.001)
                return false;
    }
    // A negative impulse rotates to equal negative values. Both /7 and /8
    // reconstruct exactly, so the first candidate must win.
    w[0] = 0xbf80U;
    float impulse[K]{-1.0f};
    strix::core::a4_tiles::fwht128(impulse);
    const float first = -impulse[0] / 7.0f;
    if (first * -7.0f != impulse[0] ||
        rot::requantise_bf16(w, 0, 0, 16, codes, Rule::mse_s16) != first) return false;
    for (auto& x : w) x = 0x7f7fU;
    const float s = rot::requantise_bf16(w, 0, 0, 16, codes, Rule::mse_s16);
    return std::isfinite(s) && double(s) * rot::pack_code(codes, 0, 0, 16) > 0;
}

bool measure(const char* name, unsigned kind) {
    std::mt19937 rng(108);
    std::normal_distribution<float> normal;
    std::exponential_distribution<float> exponential;
    double energy = 0, error[3]{};
    for (unsigned block = 0; block < 512; ++block) {
        std::uint16_t w[K]{}, scales[2]{};
        float v[K]{};
        Pack g64{}, image[3]{};
        for (unsigned i = 0; i < K; ++i) {
            float x = normal(rng);
            if (kind == 1) x = exponential(rng) - exponential(rng);
            if (kind == 2 && i == 0) x *= 12;
            if (kind == 3) x = 0;
            if (kind == 4 && i > 0) x += 0.5f * v[i - 1];
            const auto u = std::bit_cast<std::uint32_t>(x);
            w[i] = static_cast<std::uint16_t>((u + 0x7fffU + ((u >> 16) & 1U)) >> 16);
            v[i] = fly::bf16_bits_to_f32(w[i]);
        }
        for (unsigned g = 0; g < 2; ++g) {
            int q[64];
            scales[g] = fly::quantise_group(v + 64 * g, strix::core::iu4_scale_rule_mse, q);
            for (unsigned j = 0; j < 64; ++j) rot::put_code(g64, 64 * g + j, 0, 16, q[j]);
        }
        const float step[] = {
            rot::requantise_codes(g64, scales, K, 16, 0, 0, image[0]),
            rot::requantise_bf16(w, 0, 0, 16, image[1]),
            rot::requantise_bf16(w, 0, 0, 16, image[2], Rule::mse_s16)};
        strix::core::a4_tiles::fwht128(v);
        float peak = 0;
        for (float x : v) if (std::abs(x) > peak) peak = std::abs(x);
        float errors[rot::weight_candidates(Rule::mse_s16)]{};
        for (unsigned c = 0; c < rot::weight_candidates(Rule::mse_s16); ++c)
            errors[c] = rot::candidate_error<-8>(v, rot::weight_candidate(peak, c, Rule::mse_s16));
        if (step[2] != rot::pick_step(peak, errors, Rule::mse_s16)) return false;
        for (unsigned i = 0; i < K; ++i) {
            energy += double(v[i]) * v[i];
            for (unsigned a = 0; a < 3; ++a) {
                const double d = v[i] - double(step[a]) * rot::pack_code(image[a], i, 0, 16);
                error[a] += d * d;
            }
        }
    }
    std::printf("%s (g64-amax, BF16-amax, BF16-s16)", name);
    for (double e : error)
        std::printf("  MSE %.7g rel-L2 %.5f", e / (512 * K), energy ? std::sqrt(e / energy) : 0);
    std::puts("");
    if (kind == 4 && error[2] > 0.14 * 0.14 * energy) return false;
    return energy ? error[2] < error[1] && error[2] < error[0] : error[2] == 0;
}

int main() {
    return edges() && measure("Gaussian", 0) && measure("Laplace", 1) &&
           measure("outlier", 2) && measure("zero", 3) && measure("AR(1)", 4) ? 0 : 1;
}
