#include <strix/core/ep2_graph_cache_key.hpp>

#include <cstdio>
#include <type_traits>

namespace {
using Key = strix::core::Ep2GraphCacheKey;
using strix::core::Ep2GraphCacheTable;
static_assert(strix::core::kEpMaxGraphT == 8U);
static_assert(strix::core::can_capture_multislot_round(1U));
static_assert(!strix::core::can_capture_multislot_round(2U));
static_assert(!strix::core::can_capture_multislot_round(0U));
static_assert(std::is_trivially_copyable_v<Key>);

constexpr int check(unsigned mode) {
    using Table = Ep2GraphCacheTable<8>;
    Table table;
    const Key base{3U, 0U, 1U, mode, false, 0U, false};
    constexpr unsigned widths[]{3U, 1U, 2U, 4U, 5U, 6U, 7U, 8U};
    for (std::size_t i = 0; i < 8; ++i) {
        auto key = base;
        key.t = widths[i];
        if (table.find(key) != Table::npos || table.insert(key) != i ||
            table.find(key) != i) return __LINE__;
    }

    constexpr unsigned rejected[]{0U, 9U, 257U, ~0U};
    for (unsigned t : rejected) {
        auto key = base;
        key.t = t;
        if (key.valid() || table.insert(key) != Table::npos ||
            table.find(key) != Table::npos) return __LINE__;
    }
    auto invalid = base;
    invalid.rank = 2U;
    if (table.insert(invalid) != Table::npos) return __LINE__;
    invalid = base;
    invalid.active_c = 0U;
    if (table.insert(invalid) != Table::npos) return __LINE__;

    Key variants[]{base, base, base, base, base, base, base, base, base, base};
    variants[0].rank = 1U;
    variants[1].active_c = 2U;
    variants[2].mode ^= 1U;
    variants[3].fp16_state = true;
    variants[4].buffer_epoch = 1ULL << 40;
    variants[5].router_q8_flag = true;
    variants[6].snapshot_mode = 1;
    variants[7].snapshot_mode = 2;
    variants[8].buffer_binding = 0x1000;
    variants[9].buffer_binding = 0x2000;
    for (const auto& key : variants) {
        if (key == base || table.find(key) != Table::npos) return __LINE__;
        Ep2GraphCacheTable<1> single;
        if (single.insert(base) != 0 || single.insert(key) != 0 ||
            single.find(base) != single.npos || single.find(key) != 0) return __LINE__;
    }

    if (table.insert(base) != 0) return __LINE__;
    for (std::size_t i = 0; i < 10; ++i) {
        const auto slot = i % 8;
        auto victim = base;
        victim.t = widths[slot];
        if (i >= 8) victim = variants[i - 8];
        if (table.find(victim) != slot || table.insert(variants[i]) != slot ||
            table.find(victim) != Table::npos || table.find(variants[i]) != slot)
            return __LINE__;
    }
    table.clear();
    for (const auto& key : variants) {
        if (table.find(key) != Table::npos) return __LINE__;
    }
    return table.insert(base) == 0 ? 0 : __LINE__;
}
static_assert(check(0U) == 0);
} // namespace

int main(int argc, char**) {
    const int line = check(static_cast<unsigned>(argc));
    if (line != 0) {
        std::printf("EP2 graph cache failure at line %d\n", line);
        return 1;
    }
    std::puts("EP2 graph cache tests passed");
    return 0;
}
