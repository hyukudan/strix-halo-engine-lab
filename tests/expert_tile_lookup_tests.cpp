#include <strix/moe/expert_tile_lookup.hpp>

#include <cstdio>
#include <cstdlib>

namespace {
using namespace strix::moe;
using R = TileReason;
using T = TileTarget;
using P = TileProjection;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::abort(); } } while (false)

constexpr std::uint32_t sample[] = {0, 0, 65};
static_assert(ExpertTileGrid(64, sample, 3).lookup(2).start == 64);
static_assert(!expert_tile_lookup(48).valid);
static_assert(select_expert_tile(T::gfx1151, P::w1_gate_up, 90).m == 32);

void sizes() {
    for (unsigned m = 0; m <= 65535; ++m) {
        const auto tile = expert_tile_lookup(m);
        const bool supported = m == 8 || m == 16 || m == 32 || m == 64 || m == 128;
        CHECK(tile.valid == supported);
        if (supported) {
            CHECK(tile.reason == R::ok && tile.m == m && tile.shift < 8 && (1U << tile.shift) == m);
        } else {
            CHECK(tile.reason == R::unsupported_m && tile.m == 0);
            CHECK(ExpertTileGrid(m, sample, 3).lookup(0).reason == R::unsupported_m);
        }
    }
    CHECK(!expert_tile_lookup(UINT32_MAX).valid);
    CHECK(!expert_tile_lookup((1ULL << 32) + 32).valid);
    CHECK(!expert_tile_lookup(UINT64_MAX).valid);
}

void policy(T target, unsigned w1_cap, unsigned w2_cap) {
    for (unsigned rows = 1; rows <= 257; ++rows) {
        const auto up = select_expert_tile(target, P::w1_gate_up, rows);
        const auto down = select_expert_tile(target, P::w2_down, rows);
        const unsigned cover = rows <= 8 ? 8 : rows <= 16 ? 16 : rows <= 32 ? 32 : rows <= 64 ? 64 : 128;
        CHECK(up.valid && up.m == (cover < w1_cap ? cover : w1_cap));
        CHECK(down.valid && down.m == (cover < w2_cap ? cover : w2_cap));
        CHECK((up.m != down.m) == (rows > w1_cap));
    }
    CHECK(select_expert_tile(target, P::w1_gate_up, UINT64_MAX).m == w1_cap);
    CHECK(select_expert_tile(target, P::w2_down, UINT64_MAX).m == w2_cap);
    CHECK(select_expert_tile(target, P::w2_down, 0).reason == R::empty_shape);
    CHECK(select_expert_tile(target, static_cast<P>(99), 1).reason == R::unknown_projection);
}

void coverage(unsigned m) {
    // All pairs of lengths through two full tiles plus a tail, separated by an empty expert.
    for (unsigned a = 0; a <= 2 * m + 1; ++a) {
        for (unsigned b = 0; b <= 2 * m + 1; ++b) {
            const std::uint32_t offsets[] = {0, a, a, a + b};
            const ExpertTileGrid grid(m, offsets, 4);
            CHECK(grid.reason() == R::ok && grid.size() == 3 + (a + b + m - 1) / m);
            unsigned next = 0;
            for (unsigned i = 0; i < grid.size(); ++i) {
                const auto hit = grid.lookup(i);
                if (!hit.valid) {
                    CHECK(hit.reason == R::padding);
                    continue;
                }
                CHECK(hit.reason == R::ok && hit.start == next);
                CHECK(hit.expert == (next < a ? 0U : 2U));
                const auto limit = next < a ? a : a + b;
                CHECK(hit.end == (next + m < limit ? next + m : limit));
                CHECK(hit.end > next);
                next = hit.end;
            }
            CHECK(next == a + b);
            CHECK(grid.lookup(grid.size()).reason == R::out_of_range);
        }
    }
    const std::uint32_t large[] = {0, UINT32_MAX - 1, UINT32_MAX};
    const ExpertTileGrid grid(m, large, 3);
    CHECK(grid.size() == 2 + UINT32_MAX / m + 1);
    const auto tail = grid.lookup(grid.size() - 3);
    CHECK(tail.valid && tail.start == UINT32_MAX - m + 1 && tail.end == UINT32_MAX - 1);
    const auto last = grid.lookup(grid.size() - 2);
    CHECK(last.valid && last.start == UINT32_MAX - 1 && last.end == UINT32_MAX);
    CHECK(grid.lookup(grid.size() - 1).reason == R::padding);
    CHECK(grid.lookup(UINT64_MAX).reason == R::out_of_range);
}
} // namespace

int main() {
    sizes();
    policy(T::sm_120a, 64, 128);
    policy(T::gfx1151, 32, 64);
    CHECK(select_expert_tile(static_cast<T>(99), P::w2_down, 1).reason == R::unknown_target);
    for (unsigned m = 8; m <= 128; m *= 2) coverage(m);
    const std::uint32_t bad[] = {0, 4, 3, 5};
    CHECK(ExpertTileGrid(16, nullptr, 2).reason() == R::bad_offsets);
    CHECK(ExpertTileGrid(16, bad, 0).reason() == R::bad_offsets);
    CHECK(ExpertTileGrid(16, bad, 1).reason() == R::bad_offsets);
    CHECK(ExpertTileGrid(16, bad + 2, 2).reason() == R::bad_offsets);
    CHECK(ExpertTileGrid(16, bad, 4).lookup(0).reason == R::bad_offsets);
    CHECK(ExpertTileGrid(16, bad, UINT64_MAX).lookup(0).reason == R::overflow);
    std::puts("PASS: tile sizes, independent policies, grid coverage, boundaries and overflow");
}
