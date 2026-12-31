#include "h3/gemm/ref.hpp"
#include "strix/core/gated_residual.hpp"

#include <cstdio>
#include <random>
#include <vector>

namespace {
using namespace strix::h3::gemm;

bool check(std::uint32_t rows, std::uint32_t cols) {
    std::mt19937 rng(173);
    std::uniform_real_distribution<float> sample(-4.0F, 4.0F);
    const auto count = rows * cols;
    std::vector<std::uint16_t> x(count), gate(3 * cols), o(count);
    std::vector<std::uint32_t> map(rows);
    for (auto& v : x) v = f32_to_bf16(sample(rng));
    for (std::uint32_t r = 0; r < rows; ++r) map[r] = (r * 2 + 1) % 3;
    auto reference = x;
    const strix::core::GatedResidual residual{map.data(), gate.data()};
    for (int pass = 0; pass < 2; ++pass) {
        for (auto& v : gate) v = f32_to_bf16(sample(rng));
        gate[cols] = f32_to_bf16(-1.0F);
        gate[0] = 0;
        for (std::uint32_t i = 0; i < count; ++i) {
            // Cancellation at a halfway tie detects omission of the BF16 boundary.
            const float value = i == 0 ? 1.00390625F : i % 7 == 0 ? 0.0F : sample(rng);
            if (i == 0 && pass == 0) reference[i] = x[i] = f32_to_bf16(1.0F);
            o[i] = f32_to_bf16(value);
            residual.store<true>(x[i], epilogue(1, value, 1.0F), i / cols, i % cols, cols);
        }
        for (std::uint32_t r = 0; r < rows; ++r) {
            for (std::uint32_t c = 0; c < cols; ++c) {
                const auto i = r * cols + c;
                const float product = bf16_to_f32(o[i]) * bf16_to_f32(gate[map[r] * cols + c]);
                reference[i] = f32_to_bf16(bf16_to_f32(reference[i]) + product);
                if (reference[i] != x[i]) {
                    std::fprintf(stderr, "pass %d row %u col %u mismatch\n", pass, r, c);
                    return false;
                }
            }
        }
    }
    return true;
}
}  // namespace

int main() {
    return check(1, 1) && check(17, 33) && check(129, 257) && check(5, 5376) ? 0 : 1;
}
