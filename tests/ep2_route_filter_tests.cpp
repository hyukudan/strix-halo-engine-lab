#include <strix/moe/ep2_route_filter.hpp>

#include <cstdio>

namespace {
using strix::moe::ep2_route_filter;
constexpr auto invalid = strix::moe::ep2_invalid_id;

constexpr int mixed[] = {7, 11, -1, 8, 11, 12, 9, 8};
constexpr auto ep = ep2_route_filter(mixed, 8, 8, 4);
constexpr auto tp = ep2_route_filter(mixed, 8, 8, 4, 2048);
static_assert(ep.ok && ep.local_inter_width == 4096 && ep.local_count == 5);
static_assert(tp.ok && tp.local_inter_width == 2048 && tp.unique_count == 3);
static_assert(ep.unique_ids[0] == 3 && ep.unique_ids[1] == 0 && ep.unique_ids[2] == 1);
static_assert(ep.compact_ids[2] == 3 && ep.compact_ids[4] == 0);
static_assert(!ep.owned[2] && ep.local_ids[2] == invalid && ep.local_ids[5] == invalid);
static_assert([] {
    for (std::size_t i = 0; i < 8; ++i)
        if (ep.owned[i] != tp.owned[i] || ep.local_ids[i] != tp.local_ids[i] ||
            ep.compact_ids[i] != tp.compact_ids[i] || ep.unique_ids[i] != tp.unique_ids[i])
            return false;
    return ep.local_count == tp.local_count && ep.unique_count == tp.unique_count;
}());

constexpr unsigned edge[] = {invalid, invalid - 1, 0, invalid - 2};
constexpr auto high = ep2_route_filter(edge, 4, invalid - 2, 2);
static_assert(high.ok && high.local_count == 2 && high.local_ids[0] == invalid &&
              high.local_ids[1] == 1 && high.local_ids[3] == 0);
constexpr std::int64_t wide[] = {-1, -2, 0x100000001LL, 1};
static_assert(ep2_route_filter(wide, 4, 0, 2).local_count == 1);
static_assert(ep2_route_filter(wide, 4, invalid - 2, 2).local_count == 0);

constexpr bool rejected(const strix::moe::Ep2Routes<4>& r) {
    for (std::size_t i = 0; i < 4; ++i)
        if (r.owned[i] || r.local_ids[i] != invalid || r.compact_ids[i] != invalid ||
            r.unique_ids[i] != invalid)
            return false;
    return !r.ok && r.local_count == 0 && r.unique_count == 0;
}
static_assert(rejected(ep2_route_filter(edge, 5, 0, 1)));
static_assert(rejected(ep2_route_filter(edge, 4, invalid - 2, 3)));
static_assert(rejected(ep2_route_filter(edge, 4, 0, 1, 0)));

constexpr auto bypass = ep2_route_filter(mixed, 8, 8, 4, 2048, {12});
static_assert(bypass.ok && bypass.local_count == 6 && bypass.unique_count == 4 &&
              bypass.local_ids[0] == 7 && bypass.local_ids[1] == 11 &&
              bypass.local_ids[2] == invalid && bypass.local_ids[5] == invalid &&
              bypass.compact_ids[3] == 11 && bypass.unique_ids[3] == 9);
static_assert(!ep2_route_filter(mixed, 8, 8, 4, 2048, {11}).ok);
static_assert(ep2_route_filter(wide, 4, 1, 1, 2048, {2}).local_count == 1);

// Exhaust four slots over {-1, 0, ..., 5}, including fully local distinct
// permutations, fully remote windows, and duplicates across token boundaries.
bool check(const int (&ids)[4], std::size_t slots, unsigned start, unsigned count) {
    const auto r = ep2_route_filter(ids, slots, start, count);
    if (!r.ok)
        return false;
    bool seen[4]{};
    std::size_t n = 0, u = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        unsigned expected = invalid;
        for (unsigned j = 0; j < count; ++j)
            if (i < slots && ids[i] == static_cast<int>(start + j))
                expected = j;
        if (r.owned[i] != (expected != invalid) || r.local_ids[i] != expected)
            return false;
        if (expected == invalid)
            continue;
        if (r.compact_ids[n++] != expected)
            return false;
        if (!seen[expected] && r.unique_ids[u++] != expected)
            return false;
        seen[expected] = true;
    }
    if (r.local_count != n || r.unique_count != u)
        return false;
    for (; n < 4; ++n)
        if (r.compact_ids[n] != invalid)
            return false;
    for (; u < 4; ++u)
        if (r.unique_ids[u] != invalid)
            return false;
    return true;
}
}  // namespace

int main() {
    constexpr unsigned cases = 7 * 7 * 7 * 7 * 5 * 3 * 5;
    for (unsigned index = 0; index < cases; ++index) {
        unsigned digits = index;
        int ids[4]{};
        for (int& id : ids) {
            id = static_cast<int>(digits % 7) - 1;
            digits /= 7;
        }
        const unsigned slots = digits % 5;
        const unsigned start = digits / 5 % 3;
        const unsigned count = digits / 15;
        if (!check(ids, slots, start, count)) {
            std::fprintf(stderr, "FAIL index=%u slots=%u start=%u count=%u\n",
                         index, slots, start, count);
            return 1;
        }
    }
    std::printf("PASS ep2_route_filter (%u cases)\n", cases);
}
