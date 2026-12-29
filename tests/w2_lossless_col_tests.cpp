#include <strix/moe/w2_lossless_col.hpp>

#include <bit>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace strix::moe;

static void check(bool ok, const char* message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

int main() {
    // Five blocks allow exactly 80% zeros. Six outputs exercise non-block-aligned rows.
    constexpr std::size_t experts = 3, mid = 160, out = 6;
    const W2LosslessColLayout layout(experts, mid, out);
    const auto soa = make_mxfp4_soa_layout(experts * out, mid);
    check(layout.codes_bytes == soa.codes_bytes && layout.scales_bytes == soa.scales_bytes &&
          layout.total_bytes == soa.total_bytes, "plane sizes differ");

    std::mt19937 rng(173);
    std::vector<std::uint8_t> source(soa.total_bytes);
    auto src = make_mxfp4_soa_mutable_view(source, soa.rows, mid);
    for (auto& byte : source) {
        byte = static_cast<std::uint8_t>(rng());
    }
    for (std::size_t i = 0; i < soa.scales_bytes; ++i) {
        src.scales[i] = static_cast<std::uint8_t>(115 + rng() % 24);
    }
    // Isolate a negative subnormal result in row zero, with both signed zero codes.
    for (std::size_t j = 0; j < mid / 2; ++j) {
        src.codes[j] = 0x80;
    }
    src.codes[0] = 0x89;
    src.scales[0] = 0;

    const auto col = transpose_w2_lossless_col(layout, source);
    check(col.size() == source.size(), "allocation size differs");
    for (std::size_t e = 0; e < experts; ++e) {
        for (std::size_t r = 0; r < out; ++r) {
            const auto row = e * out + r;
            for (std::size_t k = 0; k < mid; ++k) {
                const auto a = src.codes[row * (mid / 2) + k / 2];
                const auto b = col[(e * mid + k) * (out / 2) + r / 2];
                check(((a >> (4 * (k % 2))) & 15) == ((b >> (4 * (r % 2))) & 15), "code changed");
                check(src.scales[row * (mid / 32) + k / 32] ==
                      col[soa.codes_bytes + (e * (mid / 32) + k / 32) * out + r], "scale changed");
            }
        }
    }

    std::vector<float> x(mid), weights(mid);
    for (const int zeros : {0, 80, 100}) {
        for (std::size_t k = 0; k < mid; ++k) {
            const bool skip = zeros == 100 || (zeros == 80 && k % 5 != 0);
            x[k] = skip ? (k % 2 ? -0.0F : 0.0F) : 1.0F + static_cast<float>(rng() % 999) / 999.0F;
        }
        if (zeros != 100) {
            x[0] = 1.0F;
        }
        for (std::size_t e = 0; e < experts; ++e) {
            const auto y = sparse_w2_lossless_col_dot(layout, col, e, x);
            check(y.size() == out, "wrong output size");
            for (std::size_t r = 0; r < out; ++r) {
                const auto row = e * out + r;
                dequant_mxfp4_soa_row_fp32({src.codes + row * (mid / 2), mid / 2},
                                           {src.scales + row * (mid / 32), mid / 32}, weights);
                float dense = 0.0F;
                for (std::size_t k = 0; k < mid; ++k) {
                    dense += weights[k] * x[k];
                }
                check(std::bit_cast<std::uint32_t>(dense) == std::bit_cast<std::uint32_t>(y[r]),
                      "dense and sparse dot bits differ");
                if (row == 0) {
                    check(dense == (zeros == 100 ? 0.0F : -0x1p-128F), "subnormal lost");
                }
            }
        }
        std::cout << zeros << "% zeros: all dots bit-exact\n";
    }
}
