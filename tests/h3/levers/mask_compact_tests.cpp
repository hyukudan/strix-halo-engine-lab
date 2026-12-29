#include "core/mask_compact.hpp"

#include <bit>
#include <cstdio>
#include <vector>

namespace {
bool check(unsigned tiles, unsigned pattern) {
    constexpr unsigned first = 73, offset = 5;
    const unsigned words = (tiles + 31U) / 32U;
    std::vector<unsigned> raw(words);
    for (unsigned w = 0; w < words; ++w) {
        if (pattern == 1) raw[w] = ~0U;
        if (pattern == 2) raw[w] = 0x9e3779b9U * (w + 1U);
        if (pattern == 3) raw[w] = 1U << (w % 32U);
    }
    if (pattern == 4) raw.back() = 1U << ((tiles - 1U) % 32U);
    if (pattern == 5 && words > 64U) raw[0] = raw[64] = 0x80000001U;
    auto valid = raw;
    if (tiles % 32U) valid.back() &= ~0U >> (32U - tiles % 32U);
    std::vector<std::int32_t> expected(offset + words * 32U + 1U, -1), actual = expected;
    // Original quadratic placement with an independent low-to-high bit walk.
    for (unsigned w = 0; w < words; ++w) {
        unsigned pos = offset;
        for (unsigned k = 0; k < w; ++k) pos += static_cast<unsigned>(std::popcount(valid[k]));
        for (unsigned b = 0; b < 32U; ++b)
            if (valid[w] & (1U << b)) expected[pos++] = static_cast<std::int32_t>(first + w * 32U + b);
    }

    // Emulate only the wave collective. Run the production lane loop in
    // reverse lane order so output order cannot depend on scheduling.
    bool ok = true;
    for (unsigned lane = 32; lane-- > 0;) {
        unsigned base = 0;
        auto scan = [&](unsigned count, unsigned id) {
            unsigned total = 0, inclusive = 0;
            for (unsigned i = 0; i < 32U; ++i) {
                const unsigned n = base + i < words ? static_cast<unsigned>(std::popcount(valid[base + i])) : 0U;
                total += n;
                if (i == id) {
                    ok = ok && count == n;
                    inclusive = total;
                }
            }
            base += 32U;
            return strix::core::MaskPrefix{inclusive, total};
        };
        strix::core::compact_mask_lane(raw.data(), tiles, first, offset, actual.data(), lane, scan);
        ok = ok && base == ((words + 31U) / 32U) * 32U;
    }
    return ok && actual == expected;
}
}  // namespace

int main() {
    for (unsigned tiles : {1U, 31U, 32U, 33U, 1023U, 1024U, 1025U, 2048U, 2081U, 4099U})
        for (unsigned pattern = 0; pattern < 6U; ++pattern)
            if (!check(tiles, pattern)) {
                std::printf("mask compaction failed tiles=%u pattern=%u\n", tiles, pattern);
                return 1;
            }
    std::puts("mask compaction passed 60 cases");
}
