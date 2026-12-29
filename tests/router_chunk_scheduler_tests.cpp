#include <strix/moe/router_chunk_scheduler.hpp>

#include <climits>
#include <cstdio>

using Schedule = strix::moe::RouterChunkScheduler;
constexpr std::uint64_t mib = 1ULL << 20;
constexpr Schedule tail{6145};
static_assert(tail.router_count() == 2 && tail.up_proj_count(1) == 2);
static_assert(tail.up_proj(1, 1).begin == 6144 && tail.up_proj(1, 1).count == 1);
static_assert(!Schedule{0}.valid() && !Schedule{1, 4, 0}.valid());
static_assert(tail.estimate_l2(128 * mib, 8192, 16384).peak_bytes == 64 * mib);

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return false; } } while (false)

static bool coverage(Schedule s) {
    CHECK(s.valid());
    int cursor = 0;
    for (int i = 0; i < s.router_count(); ++i) {
        const auto r = s.router(i);
        CHECK(r.begin == cursor && r.begin % s.router_width == 0);
        CHECK(r.count > 0 && r.count <= s.router_width);
        CHECK(r.count == s.router_width || r.begin + r.count == s.tokens);
        for (int j = 0; j < s.up_proj_count(i); ++j) {
            const auto u = s.up_proj(i, j);
            CHECK(u.begin == cursor && u.begin % s.up_proj_width == 0);
            CHECK(u.count > 0 && u.count <= s.up_proj_width);
            cursor += u.count;
            CHECK(cursor <= r.begin + r.count);
            CHECK(u.count == s.up_proj_width || cursor == s.tokens);
        }
        CHECK(cursor == r.begin + r.count);
        CHECK(!s.up_proj(i, -1).count && !s.up_proj(i, s.up_proj_count(i)).count);
    }
    CHECK(cursor == s.tokens);
    CHECK(!s.router(-1).count && !s.router(s.router_count()).count);
    CHECK(!s.up_proj_count(INT_MAX) && !s.up_proj(-1, 0).count && !s.up_proj(0, INT_MAX).count);
    return true;
}

static bool tests() {
    for (int n = 1; n <= 65536; ++n) CHECK(coverage({n}));
    constexpr Schedule custom[] = {{65536, 1, 1}, {65536, 65536, 1}, {65536, 65536, 65536},
                                   {127, 21, 7}, {125, 21, 7}, {126, 21, 7}, {1, 9, 3}};
    for (auto s : custom) CHECK(coverage(s));
    constexpr Schedule bad[] = {{INT_MIN}, {0}, {65537}, {INT_MAX}, {1, 0, 1}, {1, -1, 1},
                                {2, 65537, 1}, {1, 2, 0}, {1, 2, -1}, {1, 2, 3}, {9, 7, 2}};
    for (auto s : bad) {
        CHECK(!s.valid() && !s.router_count() && !s.router(0).count);
        CHECK(!s.up_proj_count(0) && !s.up_proj(0, 0).count);
        CHECK(!s.estimate_l2(mib, 1, 1).valid);
    }
    const auto large = tail.estimate_l2(128 * mib, 8192, 16384);
    const auto small = tail.estimate_l2(32 * mib, 8192, 16384);
    CHECK(large.valid && large.fits && small.valid && !small.fits);
    CHECK(small.peak_bytes == large.peak_bytes);
    CHECK(tail.estimate_l2(64 * mib, 8192, 16384).fits);
    CHECK(!tail.estimate_l2(64 * mib, 8192, 16384, 1).fits);
    CHECK(Schedule{17}.estimate_l2(90, 2, 3, 5).peak_bytes == 90);
    CHECK(Schedule{2049}.estimate_l2(8193, 1, 3).fits);
    CHECK(!tail.estimate_l2(0, 1, 1).valid && !tail.estimate_l2(mib, 0, 0).valid);
    CHECK(!tail.estimate_l2(UINT64_MAX, 1, 0, UINT64_MAX).valid);
    CHECK(tail.estimate_l2(UINT64_MAX, 1, 0, UINT64_MAX - 4096).fits);
    constexpr Schedule wide{65536, 65536, 65536};
    CHECK(wide.estimate_l2(UINT64_MAX, UINT32_MAX, UINT32_MAX).peak_bytes == 131072ULL * UINT32_MAX);
    return true;
}

int main() {
    if (!tests()) return 1;
    std::puts("PASS router_chunk_scheduler (all 65536 default lengths, custom grids, invalid inputs, L2)");
    return 0;
}
