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

template<int BM>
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

    for (unsigned row = 0; row < rows; row += 2) {
        float got[32][2][BM]{};
        for (unsigned lane = 0; lane < 32; ++lane)
            lane_dot<BM>({w, nullptr, rows}, row, k, lane, staged.data(), got[lane], HostFma{});
        for (unsigned r = row; r < row + 2; ++r) {
            for (unsigned m = 0; m < BM; ++m) {
                float ref[32]{};
                for (unsigned base = 0; base < k; base += 32) {
                    float acc[2]{};
                    for (unsigned t = 0; t < 32; ++t) {
                        const unsigned byte = w[(r * k + base + t) / 2];
                        const int q = static_cast<int>((byte >> (4 * (t % 2))) & 15);
                        const float weight = static_cast<float>(q >= 8 ? q - 16 : q);
                        auto &s = acc[t % 2];
                        s = __half2float(__float2half_rn(weight * x[m * k + base + t] + s));
                    }
                    const float d = __half2float(__ushort_as_half(sc[(r * k + base) / 64]));
                    auto &s = ref[base / 32 % 32];
                    s = std::fma(d, acc[0] + acc[1], s);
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
        if (!check<1>(k) || !check<4>(k)) return 1;
    std::puts("IU4 GDP6 CPU parity passed, BM=1 and BM=4");
}
