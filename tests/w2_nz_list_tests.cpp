#include <strix/moe/w2_nz_list.hpp>

#include <array>
#include <bit>
#include <cstdlib>
#include <vector>

using namespace strix::moe;

static void check(bool ok) {
    if (!ok) std::abort();
}

static void exercise(unsigned m, unsigned capacity, unsigned dense_at, bool fallback) {
    constexpr unsigned mid = 99, words = 4;
    const unsigned slots = 2 * m + 1;
    std::vector<unsigned> map(slots, ~0U);
    std::vector<std::uint32_t> masks(slots * words, ~0U);
    std::array<std::array<bool, mid>, 2> expected{};
    for (unsigned s = 0; s < slots - 1; ++s) {
        const unsigned row = s % 2;
        map[s] = row;
        auto* p = masks.data() + s * words;
        p[0] = p[1] = p[2] = 0;
        p[3] = ~7U; // Poison tail padding.
        for (unsigned j : {31U + row, 98U - row, 2 * (s / 2) + row}) {
            p[j / 32] |= 1U << (j % 32);
            expected[row][j] = true;
        }
    }
    std::vector<std::uint16_t> idx(2 * capacity + 1, 1234);
    std::uint16_t count[2]{77, 77};
    auto view = build_nz_union_list({masks.data(), map.data(), slots, 2, mid,
                                     idx.data(), count, capacity, dense_at});
    check(idx.back() == 1234);
    for (unsigned row = 0; row < 2; ++row) {
        unsigned n = 0;
        for (unsigned j = 0; j < mid; ++j)
            if (expected[row][j]) {
                if (!fallback) check(idx[row * capacity + n] == j);
                ++n;
            }
        check(count[row] == (fallback ? mid : n));
    }
    for (unsigned s = 0; s < slots - 1; ++s) {
        auto cursor = W2NzCursor::begin<true>(view, s, mid);
        check((cursor.next == nullptr) == fallback);
        float full = 0, listed = 0;
        for (unsigned k = 0; k < mid; k += 32) {
            const unsigned bits = cursor.mask(k);
            for (unsigned j = k; j < k + 32 && j < mid; ++j) {
                const unsigned bit = 1U << (j % 32);
                check(bool(bits & bit) == (fallback || expected[map[s]][j]));
                if (!(masks[s * words + k / 32] & bit)) continue;
                const float term = 1.0F / static_cast<float>(j + 1);
                full += term;
                if (bits & bit) listed += term;
            }
        }
        check(std::bit_cast<unsigned>(full) == std::bit_cast<unsigned>(listed));
    }
}

int main() {
    for (unsigned m : {1U, 2U, 4U, 8U, 16U, 31U, 32U}) {
        exercise(m, 99, 0, false);
        exercise(m, m + 2, m + 3, false);
        exercise(m, m + 1, 0, true);
        exercise(m, 99, m + 2, true);
        exercise(m, 0, 0, true);
    }
    exercise(33, 99, 0, true);
    std::uint32_t masks[]{0, ~0U};
    std::uint16_t idx[64]{}, count[]{42, 42};
    NzUnionArgs args{masks, nullptr, 2, 2, 32, idx, count, 32};
    for (unsigned pass = 0; pass < 2; ++pass) {
        auto view = build_nz_union_list(args);
        for (unsigned s = 0; s < 2; ++s) {
            auto cursor = W2NzCursor::begin<true>(view, s, 32);
            check(count[s] == (masks[s] ? 32U : 0U));
            check(cursor.mask(0) == masks[s]);
            masks[s] = ~masks[s];
        }
    }
}
