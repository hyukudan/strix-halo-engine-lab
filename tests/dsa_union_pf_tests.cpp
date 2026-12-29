#include "strix/hip/core/dsa_union_pf.cuh"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <vector>

using namespace strix::hip::core::dsa;

static void check(bool valid) {
    if (!valid) std::abort();
}

static void verify(const std::vector<unsigned>& ids, unsigned stride, unsigned rows,
                   const unsigned* counts = nullptr) {
    UnionWorkspace scratch;
    const unsigned capacity = 4 * stride;
    const unsigned groups = (rows + 3) / 4;
    std::vector<unsigned> keys(groups * capacity, 99);
    std::vector<std::uint8_t> masks(groups * capacity, 255);
    for (unsigned g = 0; g < groups; ++g) {
        std::map<unsigned, unsigned> expected;
        for (unsigned r = 4 * g; r < std::min(rows, 4 * g + 4); ++r)
            for (unsigned j = 0; j < (counts ? counts[r] : stride); ++j)
                expected[ids[r * stride + j]] |= 1U << (r % 4);
        const auto result = union_prefill_group(g, ids.data(), counts, rows, stride,
                                               keys.data(), masks.data(), capacity, scratch);
        check(result.status == UnionStatus::ok && result.count == expected.size());
        unsigned i = g * capacity;
        for (const auto& [key, mask] : expected) {
            check(keys[i] == key && masks[i] == mask);
            ++i;
        }
        for (; i < (g + 1) * capacity; ++i) check(keys[i] == 99 && masks[i] == 255);
    }
}

int main() {
    const std::vector<unsigned> ids{
        7, 0, 7, 2, 1,  2, 0, 2, 9, 9,  7, 1, 3, 5, 0,  0, 2, 3, 4, 7,
        UINT32_MAX, 8, 8, 1, 1,  1, 4, 0, 4, 4,  8, 4, 4, 4, 0};
    const unsigned counts[]{5, 0, 4, 5, 3, 4, 2};
    for (unsigned rows = 4; rows <= 7; ++rows) verify(ids, 5, rows, counts);
    verify(ids, 5, 7);
    verify({0, 0, 1, 1, 1, 2, 2, 3}, 2, 4);
    std::vector<unsigned> full(8192);
    for (unsigned i = 0; i < full.size(); ++i) full[i] = i;
    verify(full, 2048, 4);
    for (auto& key : full) key %= 2048;
    verify(full, 2048, 4);

    UnionWorkspace scratch;
    unsigned keys[]{11, 12, 13, 14};
    std::uint8_t masks[]{21, 22, 23, 24};
    auto run = [&](unsigned count, unsigned capacity) {
        return union_group(ids.data(), &count, 1, 5, keys, masks, capacity, scratch);
    };
    check(run(6, 4).status == UnionStatus::invalid);
    check(run(0, 0).status == UnionStatus::ok);
    const auto result = run(5, 3);
    check(result.status == UnionStatus::overflow && result.count == 4);
    for (unsigned i = 0; i < 4; ++i) check(keys[i] == 11 + i && masks[i] == 21 + i);
    check(run(5, 4).status == UnionStatus::ok);
}
