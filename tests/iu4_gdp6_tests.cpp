#include "strix/core/iu4_gdp6.cuh"

#include <bit>
#include <cstdio>
#include <random>
#include <vector>

namespace {
using namespace strix::core::iu4_gdp6;

// Inputs are bounded dyadics, so the intermediate product plus sum is exact
// in float before the single binary16 rounding.
struct HostFma {
    __half2 operator()(__half2 a, __half2 b, __half2 c) const {
        const auto w = __half22float2(a), x = __half22float2(b), s = __half22float2(c);
        return __float22half2_rn({w.x * x.x + s.x, w.y * x.y + s.y});
    }
};

template<int BM, bool FP32 = false>
bool check(unsigned k) {
    constexpr unsigned rows = 6;
    std::mt19937 rng(103 + k);
    std::vector<uint4> storage((rows * (k / 2 + k / 32) + 15) / 16);
    auto *w = reinterpret_cast<std::uint8_t *>(storage.data());
    for (unsigned i = 0; i < rows * k / 2; ++i) w[i] = static_cast<std::uint8_t>(rng());
    auto *sc = reinterpret_cast<std::uint16_t *>(w + rows * k / 2);
    for (unsigned i = 0; i < rows * k / 64; ++i)
        sc[i] = static_cast<std::uint16_t>(0x1800 + rng() % 8192);
    std::vector<float> x(BM * k);
    for (auto &v : x) v = static_cast<float>(static_cast<int>(rng() % 1025) - 512) / 256.f;
    std::vector<__half2> staged(BM * k / 32 * 17);
    for (unsigned i = 0; i < BM * k; i += 2)
        staged[i / 32 * 17 + i % 32 / 2] = __floats2half2_rn(x[i], x[i + 1]);

    if constexpr (FP32)
        for (auto &v : x) v /= 1.37f; // Exercise rounding inside the four-term FP32 dots.

    for (unsigned row = 0; row < rows; row += 2) {
        float got[32][2][BM]{};
        for (unsigned lane = 0; lane < 32; ++lane)
            if constexpr (FP32)
                lane_dot_fp32<BM>({w, nullptr, rows}, row, k, lane, x.data(), got[lane]);
            else
                lane_dot<BM>({w, nullptr, rows}, row, k, lane, staged.data(), got[lane], HostFma{});
        for (unsigned r = row; r < row + 2; ++r) {
            for (unsigned m = 0; m < BM; ++m) {
                float ref[32]{};
                for (unsigned base = 0; base < k; base += 32) {
                    auto weight = [&](unsigned t) {
                        const unsigned byte = w[(r * k + base + t) / 2];
                        const int q = static_cast<int>((byte >> (4 * (t % 2))) & 15);
                        return static_cast<float>(q >= 8 ? q - 16 : q);
                    };
                    const auto *input = x.data() + m * k + base;
                    float g = 0.f;
                    if constexpr (FP32) {
                        auto dot = [&](unsigned t) {
                            float v = weight(t + 3) * input[t + 3];
                            for (unsigned i = 3; i > 0; --i)
                                v = std::fma(weight(t + i - 1), input[t + i - 1], v);
                            return v;
                        };
                        for (unsigned t = 0; t < 32; t += 8) g += dot(t) + dot(t + 4);
                    } else {
                        float acc[2]{};
                        for (unsigned t = 0; t < 32; ++t) {
                            auto &v = acc[t % 2];
                            v = __half2float(__float2half_rn(weight(t) * input[t] + v));
                        }
                        g = acc[0] + acc[1];
                    }
                    const float d = __half2float(__ushort_as_half(sc[(r * k + base) / 64]));
                    auto &s = ref[base / 32 % 32];
                    s = std::fma(d, g, s);
                }
                // Compare every lane before the unchanged XOR tree, then lane zero.
                for (unsigned stride = 32; stride; stride /= 2) {
                    for (unsigned i = 0; i < stride; ++i) {
                        auto &v = got[i][r - row][m];
                        if (stride < 32) {
                            v += got[i + stride][r - row][m];
                            ref[i] += ref[i + stride];
                        }
                        if (std::bit_cast<unsigned>(v) != std::bit_cast<unsigned>(ref[i])) {
                            std::printf("Mismatch BM=%d k=%u row=%u m=%u lane=%u stride=%u\n",
                                        BM, k, r, m, i, stride);
                            return false;
                        }
                    }
                }
            }
        }
    }
    return true;
}
} // namespace

int main() {
    for (unsigned k : {64U, 1088U, 3072U, 6144U})
        if (!check<1>(k) || !check<4>(k) || !check<1, true>(k) || !check<4, true>(k)) return 1;
    std::puts("IU4 GDP6 CPU parity passed, half2 and FP32, BM=1 and BM=4");
}
