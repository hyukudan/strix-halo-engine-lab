// core::ordered_fp and the ordered operation set of the causal convolution (causal_conv::OrderedOps): on the host the
// ordered forms are the plain FP32 operations, so the ordered taps, sums and epilogue have the bits of the incumbent
// ones for finite, infinite, signed-zero and subnormal operands; NaN stays NaN. (The device forms keep the source
// operand order in the machine code; the device fixture compares NaN payloads.)
#include "core/short_convolution.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace {
namespace core = strix::core;
namespace cc = strix::core::causal_conv;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

bool same_bits(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

constexpr std::array<float, 12> kValues{0.0F, -0.0F, 1.0F, -3.25F, 1.0e-40F, -1.0e-40F, 3.0e38F, -3.0e38F,
                                        std::numeric_limits<float>::infinity(),
                                        -std::numeric_limits<float>::infinity(),
                                        std::numeric_limits<float>::quiet_NaN(), 0.1F};

void operations_match_plain() {
    for (const float a : kValues) {
        for (const float b : kValues) {
            check(same_bits(core::ordered_fp::add(a, b), a + b), "ordered add != plain add");
            check(same_bits(core::ordered_fp::mul(a, b), a * b), "ordered mul != plain mul");
            check(same_bits(cc::OrderedOps::add(a, b), cc::IncumbentOps::add(a, b)), "OrderedOps add");
            check(same_bits(cc::OrderedOps::mul(a, b), cc::IncumbentOps::mul(a, b)), "OrderedOps mul");
        }
    }
}

void taps_and_epilogue_match_incumbent() {
    std::uint32_t state = 0x9E3779B9U;
    const auto next = [&] {
        state = state * 1664525U + 1013904223U;
        return static_cast<float>(static_cast<std::int32_t>(state >> 8U) - (1 << 23)) / static_cast<float>(1 << 20);
    };
    const core::ShortConvolution plan{8U, 4U, 0U, 1.0F, 3.0F};
    for (unsigned trial = 0; trial < 512; ++trial) {
        std::array<float, 4> samples{}, weights{};
        for (auto& v : samples) v = trial % 7U == 0U ? kValues[(trial / 7U) % kValues.size()] : next();
        for (auto& v : weights) v = next();
        const auto sample = [&](unsigned lag) { return samples[lag]; };
        const auto weight = [&](unsigned lag) { return weights[lag]; };
        const float incumbent = cc::weighted_taps<true>(4U, sample, weight);
        const float ordered = cc::weighted_taps<true, false, cc::OrderedOps>(4U, sample, weight);
        check(same_bits(incumbent, ordered), "ordered taps != incumbent taps");
        const float first = cc::weighted_taps<true, true>(4U, sample, weight);
        check(same_bits(first, cc::weighted_taps<true, true, cc::OrderedOps>(4U, sample, weight)), "first product");
        const float input = samples[0];
        check(same_bits(cc::epilogue(plan, incumbent, input), cc::epilogue<cc::OrderedOps>(plan, ordered, input)),
              "ordered epilogue != incumbent epilogue");
    }
}

}  // namespace

int main() {
    try {
        operations_match_plain();
        taps_and_epilogue_match_incumbent();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::puts("ordered_fp_test: PASS");
    return 0;
}
