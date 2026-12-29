#include <strix/moe/expert_group_schedule.hpp>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <new>

static unsigned allocations = 0;
void* operator new(std::size_t n) {
    ++allocations;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc{};
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {
using namespace strix::moe::expert_group;
#define CHECK(...) do { if (!(__VA_ARGS__)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #__VA_ARGS__); std::abort(); } } while (false)

void exhaustive() {
    Index input[7]{}, scratch[3]{}, slots[24]{}, inverse[7]{};
    Bucket buckets[3]{};
    Index cases = 0;
    for (Index n = 0, ways = 1; n <= 7; ++n, ways *= 3) {
        for (Index code = 0; code < ways; ++code) {
            Index counts[3]{};
            Index digits = code;
            for (Index i = 0; i < n; ++i) {
                input[i] = digits % 3;
                digits /= 3;
                ++counts[input[i]];
            }
            const std::span<const Index> ids(input, n);
            for (Index multiple : std::array<Index, 4>{1, 2, 3, 8}) {
                Schedule s{};
                CHECK(build(ids, scratch, buckets, slots, inverse, s, multiple));
                CHECK(verify(ids, s));
                // Histogram alone determines metadata for every permutation.
                Index pos = 0, active = 0;
                for (Index size = n; size; --size) {
                    for (Index id = 0; id < 3; ++id) {
                        if (counts[id] != size) continue;
                        const Index start = pos;
                        for (Index i = 0; i < n; ++i) {
                            if (ids[i] != id) continue;
                            CHECK(pos < s.slots.size() && s.slots[pos] == i);
                            CHECK(s.inverse[i] == pos);
                            ++pos;
                        }
                        while (pos % multiple) {
                            CHECK(pos < s.slots.size() && s.slots[pos] == padding);
                            ++pos;
                        }
                        CHECK(active < s.buckets.size());
                        CHECK(s.buckets[active] == Bucket{id, start, size, pos - start});
                        ++active;
                    }
                }
                CHECK(active == s.buckets.size() && pos == s.slots.size());
                ++cases;
            }
        }
    }
    CHECK(cases == 13120);
}

void bounds() {
    Index ids[]{1, 0, 1}, scratch[]{77, 77, 77}, slots[]{77, 77, 77, 77, 77};
    Index inverse[]{77, 77, 77, 77};
    Bucket buckets[3]{{9,9,9,9},{9,9,9,9},{9,9,9,9}};
    Schedule s{};
    const auto attempt = [&](Index e, Index b, Index p, Index i, Index m) {
        return build(ids, {scratch,e}, {buckets,b}, {slots,p}, {inverse,i}, s, m);
    };
    CHECK(!attempt(1,2,4,3,2));
    CHECK(!attempt(2,1,4,3,2));
    CHECK(!attempt(2,2,3,3,2));
    CHECK(!attempt(2,2,4,2,2));
    CHECK(!attempt(2,2,4,3,0));
    CHECK(!attempt(2,2,4,3,padding));
    ids[2] = padding;
    CHECK(!attempt(2,2,4,3,2));
    ids[2] = 1;
    for (auto v : slots) CHECK(v == 77);
    for (auto v : inverse) CHECK(v == 77);
    for (auto b : buckets) CHECK(b == Bucket{9,9,9,9});
    CHECK(s.buckets.empty() && attempt(2,2,4,3,2));
    CHECK(scratch[2] == 77 && slots[4] == 77 && inverse[3] == 77);
    CHECK(buckets[2] == Bucket{9,9,9,9} && verify(ids,s));
    slots[3] = 1;
    CHECK(!verify(ids,s));
    slots[3] = padding;
    inverse[0] = 1;
    CHECK(!verify(ids,s));
    slots[0] = 2; slots[1] = 0; inverse[2] = 0;
    CHECK(!verify(ids,s)); // consistent inverse, unstable order
    CHECK(attempt(2,2,4,3,2));
    slots[0] = padding;
    CHECK(!verify(ids,s));
    slots[0] = 0;
    buckets[1].begin = padding;
    CHECK(!verify(ids,s));
    buckets[1].begin = 2;
    buckets[1].padded_size = padding;
    CHECK(!verify(ids,s));
    buckets[1].padded_size = 2;
    buckets[1].expert = ids[1] = 1;
    CHECK(!verify(ids,s)); // repeated expert
    CHECK(build({}, {}, {}, {}, {}, s) && verify({},s));
}

void tiles() {
    // gfx1151 and illustrative sm_120a unit budgets, supplied by caller.
    static_assert(select_tile(40,32,16,4096,1536) == Tile{16,64,32,1});
    CHECK(select_tile(40,32,1,1536,4096) == Tile{1,32,32,1});
    CHECK(select_tile(40,32,17,4096,1536) == Tile{16,128,32,1});
    CHECK(select_tile(170,32,8,4096,2048) == Tile{8,32,32,1});
    CHECK(select_tile(170,32,8,4096,2048,4) == Tile{8,32,32,2});
    CHECK(select_tile(170,32,64,4096,2048) == Tile{16,64,32,1});
    CHECK(select_tile(40,64,3,5,7,8) == Tile{3,5,7,1});
    CHECK(select_tile(40,32,2,32,33,8).split_k == 2);
    CHECK(select_tile(40,32,2,32,4096,3).split_k == 3);
    CHECK(select_tile(padding,32,padding,padding,padding).bn == 128);
    CHECK(select_tile(0,32,1,1,1) == Tile{});
    CHECK(select_tile(1,16,1,1,1) == Tile{});
    CHECK(select_tile(1,32,0,1,1) == Tile{});
    CHECK(select_tile(1,32,1,0,1) == Tile{});
    CHECK(select_tile(1,32,1,1,0) == Tile{});
    CHECK(select_tile(1,32,1,1,1,0) == Tile{});
    for (Index m = 1; m <= 16; ++m)
        for (Index n = 1; n <= 8192; ++n) {
            const auto t = select_tile(40,32,m,n,1024);
            CHECK(t.bm == m && t.split_k == 1);
            CHECK(t.bn <= n && (t.bn <= 32 || (n+t.bn-1)/t.bn >= 40));
            CHECK(t.bn == n || t.bn == 128 || (n+2*t.bn-1)/(2*t.bn) < 40);
        }
}
} // namespace

int main() {
    const auto before = allocations;
    exhaustive();
    bounds();
    tiles();
    CHECK(allocations == before);
    std::puts("PASS: 13120 grouping cases, bounds, integrity, tiles, zero allocations");
}
