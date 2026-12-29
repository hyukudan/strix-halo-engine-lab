#include <strix/moe/w2_pair_reader.hpp>
#include "../src/moe_core/b17_lane_reader.cuh"

#include <cstdio>
#include <memory>

int main() {
    // Leave untouched pages uninitialized. Populate every corner before reading
    // so an alias between two corners cannot pass a write-then-read check.
    constexpr unsigned n = 512 * 128 * 768;
    auto planes = std::make_unique_for_overwrite<std::uint8_t[]>(17 * n);
    alignas(4) std::uint8_t rows[4][128 * 17]{};
    for (unsigned i = 0; i < 8; ++i) {
        const unsigned u = (i >> 2) * 511 * 128 + (i & 1) * 127;
        const unsigned r = ((i >> 1) & 1) * 767;
        auto *raw = rows[i >> 1] + (i & 1) * 127 * 17;
        for (unsigned j = 0; j < 17; ++j)
            raw[j] = static_cast<std::uint8_t>(193 + 37 * j + 19 * i);
        planes[16 * n + u * 768 + r] = raw[0];
        for (unsigned j = 0; j < 16; ++j)
            planes[(16 * u + j) * 768 + r] = raw[j + 1];
    }
    for (unsigned i = 0; i < 8; ++i) {
        const unsigned e = (i >> 2) * 511, r = ((i >> 1) & 1) * 767, b = (i & 1) * 127;
        strix::moe_core::q8_1::B17LaneReader ref{rows[i >> 1], 128, false, true};
        const auto x = ref.take(b);
        const auto y = strix::moe::W2PairReader{planes.get(), e, r}.take(b);
        if (x.scale != y.scale || x.w0 != y.w0 || x.w1 != y.w1 || x.w2 != y.w2 || x.w3 != y.w3) {
            std::fprintf(stderr, "W2 mismatch e=%u r=%u b=%u\n", e, r, b);
            return 1;
        }
    }
}
