#include "attn_core/v_strip.hpp"

#include <array>
#include <cstdio>
#include <vector>

using Strip = strix::attn_core::VStrip;

static bool check(unsigned keys, unsigned heads) {
    constexpr unsigned dim = 128;
    const unsigned inner = heads * dim, pitch = (keys + 7U) & ~7U;
    std::vector<std::uint16_t> packed(keys * 3U * inner);
    for (unsigned i = 0; i < packed.size(); ++i)
        packed[i] = static_cast<std::uint16_t>(i * 40503U + i / 65536U);
    // Include signed zero and NaN payloads; compare storage bits throughout.
    packed[2U * inner] = 0x8000;
    packed[2U * inner + 1U] = 0x7fc1;
    std::vector<std::uint16_t> ref(inner * pitch + 16U, 0), actual = ref;
    for (unsigned h = 0; h < heads; ++h)
        for (unsigned d = 0; d < dim; ++d)
            for (unsigned r = 0; r < keys; ++r)
                ref[(h * dim + d) * pitch + r] = packed[r * 3U * inner + 2U * inner + h * dim + d];

    std::array<std::uint16_t, Strip::elements> strip{};
    for (unsigned row = 0; row < ((keys + 255U) & ~255U); row += 16U) {
        for (unsigned col = 2U * inner; col < 3U * inner; col += 64U) {
            for (unsigned lane = 0; lane < 32U; ++lane)
                for (unsigned u = 0; u < 4U; ++u)
                    for (unsigned e = 0; e < 8U; ++e) {
                        const unsigned r = row + 2U * e + lane / 16U;
                        const unsigned c = col + 16U * u + lane % 16U;
                        strip[Strip::fragment_slot(lane, u, e)] =
                            r < keys ? packed[r * 3U * inner + c] : std::uint16_t{0xdead};
                    }
            for (unsigned lane = 0; lane < 32U; ++lane)
                Strip::drain(strip.data(), lane, row, col - 2U * inner, keys, actual.data(), pitch);
        }
    }
    return actual == ref;
}

int main() {
    for (unsigned heads : {1U, 3U, 56U})
        for (unsigned keys : {1U, 7U, 8U, 15U, 16U, 127U, 128U, 257U})
            if (!check(keys, heads)) {
                std::fprintf(stderr, "V transpose mismatch: heads=%u keys=%u\n", heads, keys);
                return 1;
            }
}
