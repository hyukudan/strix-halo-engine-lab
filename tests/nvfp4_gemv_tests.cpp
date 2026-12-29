#include "strix/core/nvfp4_gemv.cuh"
#include "strix/lowprec/nvfp4_high_even_view.hpp"
#include <array>
#include <iostream>

namespace nv = strix::core::nvfp4;

template<unsigned K>
bool check() {
    constexpr unsigned rows = 256;
    alignas(16) std::array<std::uint8_t, rows * K / 2> codes{};
    alignas(16) std::array<std::uint8_t, rows * K / 16> scales{};
    std::array<float, K> x{};
    constexpr std::array global{0.375F};
    // Dyadic inputs keep every partial sum exact in either reduction order.
    for (unsigned i = 0; i < codes.size(); ++i)
        codes[i] = static_cast<std::uint8_t>(i * 73 + i / 17);
    for (unsigned i = 0; i < scales.size(); ++i)
        scales[i] = static_cast<std::uint8_t>((i * 19 + i / 31) % 57);
    for (unsigned i = 0; i < K; ++i)
        x[i] = static_cast<float>(static_cast<int>(i % 7) - 3);

    const strix::lowprec::Nvfp4HighEvenView ref{1, rows, K, codes, scales, global};
    nv::Matrix a{codes.data(), scales.data(), global[0], rows, K};
    if (!a.valid() || !ref.valid_layout()) return false;
    for (unsigned r = 0; r < rows; ++r) {
        float expected = 0;
        for (unsigned k = 0; k < K; ++k)
            expected = std::fma(ref.at(0, r, k), x[k], expected);
        std::array<float, nv::threads> sums{};
        for (unsigned i = 0; i < sums.size(); ++i)
            sums[i] = nv::partial(a, x.data(), r, i);
        for (unsigned s = nv::threads / 2; s; s /= 2)
            for (unsigned i = 0; i < s; ++i) sums[i] += sums[i + s];
        if (sums[0] != expected) {
            std::cerr << "K=" << K << " row=" << r << " expected " << expected
                      << " got " << sums[0] << '\n';
            return false;
        }
    }
    a.columns = K - 1;
    if (a.valid()) return false;
    a.columns = K;
    a.global = 0;
    return !a.valid();
}

int main() {
    return check<128>() && check<512>() && check<2048>() ? 0 : 1;
}
