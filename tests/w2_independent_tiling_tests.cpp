#include "strix/moe/w2_independent_tiling.hpp"

#include <cstdio>

namespace {
using namespace strix::moe::independent_tiling;
using strix::moe::w2_independent_tiling;

constexpr Device sm120a{188, 128ull << 20}, gfx1151{40, 32ull << 20};
constexpr Count balanced[]{16, 16, 16, 16}, skewed[]{61, 0, 2, 1};
constexpr Tile tiles[]{
    {16, 64, 32, 1}, {16, 64, 32, 2}, {16, 128, 32, 1}, {16, 128, 32, 2},
    {64, 64, 32, 1}, {64, 64, 32, 2}, {64, 128, 32, 1}, {64, 128, 32, 2}
};
constexpr Problem nano{768, 4096, balanced, 4, sm120a};
constexpr auto plan = w2_independent_tiling(nano, tiles, 8);
static_assert(plan.status == Status::ok);
static_assert(plan.w1.weight_bytes == 4 * 4096 * 24 * 17 * 2);
static_assert(plan.w1.activation_bytes == 64 * 768 * 32 * 2);
static_assert(plan.w1.store_bytes == 64 * 4096 * 2 && !plan.w1.reduction_bytes);
static_assert(plan.w2.weight_bytes == 4 * 768 * 128 * 17);
static_assert(plan.w2.reduction_bytes == 64 * 768 * 2 * 4 * 2);
static_assert(plan.w2.waves == 1 && plan.w2.slots == 188);
static_assert(detail::less(UINT64_MAX - 2, UINT64_MAX - 1, UINT64_MAX - 1, UINT64_MAX));
static_assert(!detail::less(UINT64_MAX - 1, UINT64_MAX, UINT64_MAX - 2, UINT64_MAX - 1));
static_assert(!detail::less(5, 7, 10, 14));

constexpr bool winner(const Score& s, Count m, Count n, Count split, Count blocks,
                      Count bytes, Count num, Count den = 1) {
    return s.tile.bm == m && s.tile.bn == n && s.tile.bk == 32 &&
           s.tile.split_k == split && s.blocks == blocks && s.bytes == bytes &&
           s.numerator == num && s.denominator == den;
}

#define CHECK(expr) do { if (!(expr)) { std::printf("FAIL line %d: %s\n", __LINE__, #expr); return false; } } while (false)

bool search() {
    Tile order[9]{};
    for (unsigned shift = 0; shift < 8; ++shift) {
        for (unsigned j = 0; j < 9; ++j) order[j] = tiles[(shift + 8 - j) % 8];
        Problem p = nano;
        auto x = w2_independent_tiling(p, order, 9);
        CHECK(x.status == Status::ok);
        CHECK(winner(x.w1, 16, 128, 1, 128, 17039360, 25026560));
        CHECK(winner(x.w2, 16, 64, 2, 96, 13860864, 27144192));
        p.rows = skewed;
        x = w2_independent_tiling(p, order, 9);
        CHECK(winner(x.w1, 64, 128, 1, 96, 13697024, 80470016, 3));
        CHECK(winner(x.w2, 16, 64, 2, 144, 17203200, 67379200, 3));
        p.device = gfx1151;
        x = w2_independent_tiling(p, order, 9);
        CHECK(winner(x.w1, 64, 128, 1, 96, 13697024, 17121280));
        CHECK(winner(x.w2, 64, 128, 2, 36, 9043968, 30146560, 3));
        p.rows = balanced;
        x = w2_independent_tiling(p, order, 9);
        CHECK(winner(x.w1, 16, 128, 1, 128, 17039360, 21299200));
        CHECK(x.w1.waves == 4 && x.w1.slots == 160);
        CHECK(winner(x.w2, 16, 128, 1, 24, 9928704, 16547840));
    }
    return true;
}

bool accounting() {
    Problem p = nano;
    p.w1_reads = 1;
    const auto single = w2_independent_tiling(p, tiles, 1);
    const auto fused = w2_independent_tiling(nano, tiles, 1);
    CHECK(single.status == Status::ok && fused.status == Status::ok);
    CHECK(single.w1.weight_bytes * 2 == fused.w1.weight_bytes);
    CHECK(single.w1.bytes + single.w1.weight_bytes == fused.w1.bytes);
    CHECK(single.w2.bytes == fused.w2.bytes);
    const Tile panels[]{{16, 64, 32, 1}, {16, 64, 64, 1}};
    p.device.l2_bytes = 188 * (16 * 32 * 2 + 64 * 17);
    auto x = w2_independent_tiling(p, panels, 2);
    CHECK(x.w1.wave_fits_l2 && x.w1.tile.bk == 32);
    p.device.l2_bytes *= 2;
    x = w2_independent_tiling(p, panels, 2);
    CHECK(x.w1.wave_fits_l2 && x.w1.tile.bk == 64);
    const Count tail[]{3, 0, 5};
    const Tile split{4, 5, 2, 2};
    p = Problem{7, 9, tail, 3, gfx1151, 2, 1, 2};
    x = w2_independent_tiling(p, &split, 1);
    CHECK(x.status == Status::ok && x.w1.blocks == 12);
    CHECK(x.w1.bytes == 3*9*7*2*2 + 8*7*2*2 + 8*9*2 + 8*9*2*2*4*2);
    CHECK(x.w2.bytes == 3*7*9*2 + 8*9*2*2 + 8*7*2 + 8*7*2*4*2);
    return true;
}

bool refusal() {
    constexpr auto invalid = Status::invalid_problem;
    CHECK(w2_independent_tiling(nano, nullptr, 1).status == invalid);
    CHECK(w2_independent_tiling(nano, tiles, 0).status == invalid);
    Problem p = nano;
    const auto status = [&p]() { return w2_independent_tiling(p, tiles, 1).status; };
    p.rows = nullptr;
    CHECK(status() == invalid);
    const Count empty[]{0, 0, 0, 0};
    p.rows = empty;
    CHECK(status() == invalid);
    p = nano;
    Count* fields[]{&p.hidden, &p.intermediate, &p.experts, &p.device.units,
                    &p.device.l2_bytes, &p.w1_reads, &p.block_elements, &p.block_bytes,
                    &p.input_bytes, &p.output_bytes, &p.partial_bytes};
    for (auto field : fields) {
        *field = 0;
        CHECK(status() == invalid);
        p = nano;
    }
    p.hidden = 769;
    CHECK(status() == invalid);
    const Tile bad[]{{0,1,32,1}, {1,0,32,1}, {1,1,0,1}, {1,1,31,1},
                     {1,1,32,0}, {1,1,32,25}};
    for (auto t : bad) {
        const Tile list[]{tiles[0], t};
        const auto x = w2_independent_tiling(nano, list, 2);
        CHECK(x.status == Status::invalid_tile && !x.w1.bytes && !x.w2.bytes);
    }
    const Count huge[]{UINT64_MAX, 1, 0, 0};
    p = nano;
    p.rows = huge;
    CHECK(status() == Status::overflow);
    p = nano;
    p.intermediate = UINT64_MAX - 31;
    CHECK(status() == Status::overflow);
    p = nano;
    p.partial_bytes = UINT64_MAX;
    CHECK(w2_independent_tiling(p, tiles, 2).status == Status::overflow);
    p = nano;
    p.device.units = UINT64_MAX;
    CHECK(status() == Status::overflow);
    const Tile oversized{UINT64_MAX, 1, 32, 1};
    CHECK(w2_independent_tiling(nano, &oversized, 1).status == Status::overflow);
    const Count one[]{1};
    const Tile unit{1,1,1,1};
    p = Problem{1,1,one,1,{1,1},1,1,1,1,UINT64_MAX-2};
    CHECK(w2_independent_tiling(p, &unit, 1).w1.bytes == UINT64_MAX);
    ++p.output_bytes;
    CHECK(w2_independent_tiling(p, &unit, 1).status == Status::overflow);
    return true;
}
} // namespace

int main() {
    if (!search() || !accounting() || !refusal()) return 1;
    std::puts("w2_independent_tiling_tests PASS");
    return 0;
}
