#include "strix/core/moe_hit_tiles.hpp"

#include <array>
#include <bitset>
#include <cstdlib>
#include <iostream>

namespace {
using Counts = std::array<unsigned, 3>; // 4, 8, 16
constexpr unsigned top_k = 10;

void check(unsigned tokens, const char* name, Counts expected, auto expert_for) {
    std::array<std::bitset<320>, 160> masks{};
    const unsigned slots = tokens * top_k;
    for (unsigned s = 0; s < slots; ++s) masks.at(expert_for(s)).set(s);

    const auto require = [&](bool ok, const char* what) {
        if (!ok) {
            std::cerr << name << " C=" << tokens << " failed " << what << '\n';
            std::exit(EXIT_FAILURE);
        }
    };
    Counts counts{};
    std::bitset<320> seen;
    for (unsigned e = 0; e < masks.size(); ++e) {
        const auto& mask = masks[e];
        unsigned cursor = 0;
        unsigned consumed = 0;
        strix::core::dispatch_moe_hit_tiles(static_cast<unsigned>(mask.count()),
            [&]<int Width>(unsigned first, unsigned live) {
                static_assert(Width == 4 || Width == 8 || Width == 16);
                ++counts[Width == 4 ? 0 : Width == 8 ? 1 : 2];
                require(first == consumed && live > 0 && live <= Width, "tile range");
                require(Width == 4 || live > Width / 2, "smallest fitting bucket");
                require(live == 16 || first + live == mask.count(), "full nonfinal tile");
                for (unsigned i = 0; i < live; ++i) {
                    while (cursor < slots && !mask.test(cursor)) ++cursor;
                    require(cursor < slots && expert_for(cursor) == e, "expert ownership");
                    require(!seen.test(cursor), "duplicate slot");
                    seen.set(cursor++);
                }
                consumed += live;
            });
        require(consumed == mask.count(), "expert coverage");
    }
    require(seen.count() == slots, "slot coverage");
    require(counts == expected, "bucket counts");
}
} // namespace

int main() {
    struct Case {
        unsigned tokens;
        Counts sparse, skewed, dense;
    };
    constexpr Case cases[] = {
        {1,  {10, 0, 0}, {10, 0, 0}, {10, 0, 0}},
        {4,  {40, 0, 0}, {30, 0, 0}, {10, 0, 0}},
        {8,  {58, 0, 0}, {44, 2, 0}, {0, 10, 0}},
        {16, {58, 0, 0}, {72, 4, 2}, {0, 0, 10}},
        {32, {0, 58, 0}, {128, 8, 8}, {0, 0, 20}},
    };
    for (const auto& c : cases) {
        check(c.tokens, "sparse", c.sparse, [](unsigned s) { return s % 58U; });
        check(c.tokens, "dense", c.dense, [](unsigned s) { return s % top_k; });
        check(c.tokens, "skewed", c.skewed, [](unsigned s) {
            const unsigned t = s / top_k, k = s % top_k;
            if (k < 2) return k;
            if (k < 4) return k + 2 * (t % 2);
            if (k < 6) return k + 2 + 2 * (t % 4);
            return k + 8 + 4 * t;
        });
    }
    // Split one route between experts with 16 + tail and 16 - tail hits.
    struct TailCase { unsigned hits; Counts expected; };
    constexpr TailCase tails[] = {
        {1, {1, 0, 20}}, {4, {1, 0, 20}}, {5, {0, 1, 20}},
        {8, {0, 2, 19}}, {9, {0, 1, 20}}, {15, {1, 0, 20}},
    };
    for (const auto& c : tails) {
        check(32, "tail", c.expected, [tail = c.hits](unsigned s) {
            return s % top_k == 0 && s / top_k >= 16 + tail ? 10U : s % top_k;
        });
    }
}
