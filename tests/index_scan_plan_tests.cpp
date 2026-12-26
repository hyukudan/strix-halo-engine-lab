// strix/attn/index_scan_plan.hpp: the cache-aware tile of a scalar index-score scan (DS41 STRIX_DS41_IDX_SCAN_TILE).
//
//  1. admission: unknown device facts, a key set resident in the cache, a grid below the occupancy floor and a call
//     without rows to fill a wider group all keep the incumbent tile (short prompts take today's launch);
//  2. the long-context plans and their traffic model (a 128-row window over 32,768 keys: key reads 35.7 -> 8.9 MB);
//  3. every planned tile is an admitted kernel form (rows in {8, 16, 32}, keys in {1, 2}, rows x keys <= 32);
//  4. a replay of the kernels' grids, scan bounds and store conditions over ascending and unordered positions, ratios
//     4 and 128, with and without candidate masks: every tile stores exactly the incumbent's (row, key) set, each pair
//     once, and computes it from that pair's operands only, so the score buffer holds the same bits;
//  5. negative control: a scan end from the group's first row instead of its largest count drops stores.
#include "strix/attn/index_scan_plan.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <utility>
#include <vector>

namespace {
namespace scan = strix::attn::index_scan;

int failures = 0;
void check(bool ok, const char* why) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", why);
    ++failures;
}

constexpr unsigned kThreads = 256U, kBaseRows = 8U, kKeyBytes = 68U, kQueryBytes = 4736U;
constexpr scan::DeviceFacts kDevice{2U << 20U, 40U};  // an example declaration (test data, not a compiled-in device)

scan::ScanShape shape(unsigned rows, std::uint64_t keys) { return {rows, keys, kKeyBytes, kQueryBytes}; }

void admission() {
    check(scan::plan(shape(128, 32768), scan::DeviceFacts{}, kBaseRows, kThreads) == scan::Tile{8, 1}, "unknown facts: incumbent");
    check(scan::plan(shape(128, 32768), scan::DeviceFacts{2U << 20U, 0U}, kBaseRows, kThreads) == scan::Tile{8, 1}, "unknown units: incumbent");
    // 16K and 32K positions at ratio 4 (4,096 / 8,192 keys) stay resident in 2 MiB: today's launch
    check(scan::plan(shape(128, 4096), kDevice, kBaseRows, kThreads) == scan::Tile{8, 1}, "16K resident: incumbent");
    check(scan::plan(shape(128, 8192), kDevice, kBaseRows, kThreads) == scan::Tile{8, 1}, "32K resident: incumbent");
    check(scan::resident(shape(8, 15420), kDevice) && !scan::resident(shape(8, 15421), kDevice), "residency edge at half the cache");
    // decode-sized calls: one row at 128K keeps the grid at its 128 blocks (the two-key form would be 64 < 80)
    check(scan::plan(shape(1, 32768), kDevice, kBaseRows, kThreads) == scan::Tile{8, 1}, "1 row 128K: occupancy floor");
    check(scan::plan(shape(0, 32768), kDevice, kBaseRows, kThreads) == scan::Tile{8, 1}, "no rows");
    check(scan::plan(shape(8, 0), kDevice, kBaseRows, kThreads) == scan::Tile{8, 1}, "no keys");
}

void long_context() {
    // 128K positions, ratio 4: a 128-row window takes row groups of 32 (the two-key form exceeds the score words)
    const auto s = shape(128, 32768);
    const auto t = scan::plan(s, kDevice, kBaseRows, kThreads);
    check(t == scan::Tile{32, 1}, "128 rows 128K: 32 x 1");
    check(scan::key_traffic(s, scan::Tile{8, 1}) == 35651584U && scan::key_traffic(s, t) == 8912896U, "key traffic 35.7 -> 8.9 MB");
    check(scan::query_traffic(s, scan::Tile{8, 1}, kThreads) == 77594624U && scan::query_traffic(s, t, kThreads) == 77594624U,
          "query traffic unchanged with one key per thread");
    // a long call of 8 rows (no wider row group to fill): two keys per thread
    check(scan::plan(shape(8, 65536), kDevice, kBaseRows, kThreads) == scan::Tile{8, 2}, "8 rows 256K: 8 x 2");
    check(scan::query_traffic(shape(8, 65536), scan::Tile{8, 2}, kThreads) * 2U ==
              scan::query_traffic(shape(8, 65536), scan::Tile{8, 1}, kThreads), "two keys halve the query reads");
    check(scan::plan(shape(16, 65536), kDevice, kBaseRows, kThreads) == scan::Tile{16, 2}, "16 rows 256K: 16 x 2");
    check(scan::plan(shape(256, 262144), kDevice, kBaseRows, kThreads) == scan::Tile{32, 1}, "256 rows 1M: 32 x 1");
    // a small device: the floor (2 x 64 blocks) stops the widening: 40 key blocks x 4 groups = 160 takes 16 rows,
    // x 2 groups = 80 refuses 32 rows, and the two-key form (20 x 4 = 80) is refused too
    check(scan::plan(shape(64, 10240), scan::DeviceFacts{256U << 10U, 64U}, kBaseRows, kThreads) == scan::Tile{16, 1},
          "occupancy floor stops the widening");
}

bool admitted_form(scan::Tile t) {
    return (t.rows == 8U || t.rows == 16U || t.rows == 32U) && (t.keys == 1U || t.keys == 2U) && t.rows * t.keys <= scan::kMaxScoreWords;
}

void forms() {
    for (unsigned rows : {1U, 3U, 8U, 9U, 16U, 31U, 64U, 128U, 256U})
        for (std::uint64_t keys : {1ULL, 255ULL, 4096ULL, 16000ULL, 32768ULL, 65536ULL, 262144ULL})
            for (unsigned units : {1U, 20U, 40U, 128U}) {
                const auto t = scan::plan(shape(rows, keys), scan::DeviceFacts{1U << 20U, units}, kBaseRows, kThreads);
                check(admitted_form(t), "plan returns an admitted kernel form");
            }
}

// ---- replay of the kernels' work assignment ----
struct Call {
    unsigned rows, ratio;
    std::uint32_t max_count;
    std::vector<std::uint64_t> pos;
    std::vector<std::vector<bool>> cand;  // per row, per block; empty: no filter
    unsigned block_size = 64;
};
using Stores = std::map<std::pair<unsigned, std::uint64_t>, int>;  // (row, key) -> times stored

bool wanted(const Call& c, unsigned r, std::uint64_t t) {
    return t < (c.pos[r] + 1U) / c.ratio && (c.cand.empty() || c.cand[r][t / c.block_size]);
}

// index_scores_body: grid (ceil(max_count / 256), ceil(rows / 8)), one key per thread
Stores incumbent(const Call& c) {
    Stores out;
    for (std::uint64_t bx = 0; bx < (c.max_count + 255U) / 256U; ++bx)
        for (unsigned by = 0; by < (c.rows + kBaseRows - 1U) / kBaseRows; ++by)
            for (unsigned tid = 0; tid < kThreads; ++tid) {
                const std::uint64_t t = bx * 256U + tid;
                if (t >= c.max_count) continue;
                const unsigned r0 = by * kBaseRows, nr = c.rows - r0 < kBaseRows ? c.rows - r0 : kBaseRows;
                for (unsigned r = r0; r < r0 + nr; ++r)
                    if (!c.cand.empty() ? wanted(c, r, t) : t < (c.pos[r] + 1U) / c.ratio) ++out[{r, t}];
            }
    return out;
}

// index_scores_tiled_body<Rows, Keys>; `wrong_end` replaces the group's largest count by its first row's
Stores tiled(const Call& c, scan::Tile tile, bool wrong_end = false) {
    Stores out;
    const std::uint64_t per_block = std::uint64_t{kThreads} * tile.keys;
    for (std::uint64_t bx = 0; bx < (c.max_count + per_block - 1U) / per_block; ++bx)
        for (unsigned by = 0; by < (c.rows + tile.rows - 1U) / tile.rows; ++by) {
            const unsigned r0 = by * tile.rows, nr = c.rows - r0 < tile.rows ? c.rows - r0 : tile.rows;
            const std::uint64_t first = bx * per_block;
            std::uint64_t end = scan::batch_scan_end(c.pos.data(), r0, nr, c.ratio, c.max_count);
            if (wrong_end) end = scan::batch_scan_end(c.pos.data(), r0, 1U, c.ratio, c.max_count);
            if (first >= end) continue;
            for (unsigned tid = 0; tid < kThreads; ++tid)
                for (unsigned k = 0; k < tile.keys; ++k) {
                    const std::uint64_t t = first + k * 256U + tid;
                    bool live = t < end;
                    if (live && !c.cand.empty()) {
                        bool any = false;
                        for (unsigned r = r0; r < r0 + nr && !any; ++r) any = wanted(c, r, t);
                        live = any;
                    }
                    if (!live) continue;
                    for (unsigned r = r0; r < r0 + nr; ++r) {
                        // a skipped row (count does not reach the block) must never be one that stores here
                        if (!scan::row_reaches((c.pos[r] + 1U) / c.ratio, first)) {
                            if (wanted(c, r, t)) ++out[{r, ~std::uint64_t{0}}];  // marks a lost store
                            continue;
                        }
                        if (wanted(c, r, t)) ++out[{r, t}];
                    }
                }
        }
    return out;
}

Call make_call(std::mt19937& rng, unsigned rows, unsigned ratio, std::uint64_t pos0, bool ascending, bool filter) {
    Call c{rows, ratio, 0, {}, {}};
    for (unsigned r = 0; r < rows; ++r) c.pos.push_back(pos0 + r);
    if (!ascending) std::shuffle(c.pos.begin(), c.pos.end(), rng);
    std::uint64_t most = 0;
    for (auto p : c.pos) most = (p + 1U) / ratio > most ? (p + 1U) / ratio : most;
    c.max_count = static_cast<std::uint32_t>(most);
    if (filter) {
        std::bernoulli_distribution keep(0.3);
        const std::uint64_t blocks = (most + c.block_size - 1U) / c.block_size;
        c.cand.assign(rows, std::vector<bool>(blocks));
        for (auto& row : c.cand)
            for (std::size_t b = 0; b < row.size(); ++b) row[b] = keep(rng);
    }
    return c;
}

void replay() {
    std::mt19937 rng(20261217U);
    const scan::Tile forms_list[] = {{8, 1}, {8, 2}, {16, 1}, {16, 2}, {32, 1}};
    unsigned calls = 0;
    for (unsigned ratio : {4U, 128U})
        for (unsigned rows : {1U, 7U, 8U, 13U, 40U, 128U})
            for (std::uint64_t pos0 : {0ULL, 1000ULL, 5000ULL, 40000ULL})
                for (bool asc : {true, false})
                    for (bool filter : {false, true}) {
                        const Call c = make_call(rng, rows, ratio, pos0, asc, filter);
                        if (c.max_count == 0U) continue;
                        const Stores ref = incumbent(c);
                        for (auto& [key, n] : ref) check(n == 1, "incumbent stores each pair once");
                        for (const auto tile : forms_list) {
                            const Stores got = tiled(c, tile);
                            check(got == ref, "tile stores exactly the incumbent's (row, key) pairs, once each");
                        }
                        ++calls;
                    }
    check(calls >= 150U, "replayed the call grid");
}

void negative_control() {
    // unordered rows: the first row of a group has the smallest count, a later row reaches further
    Call c{8, 4, 0, {}, {}};
    for (unsigned r = 0; r < 8; ++r) c.pos.push_back(4000U + 300U * r);
    c.max_count = static_cast<std::uint32_t>((c.pos.back() + 1U) / 4U);
    check(tiled(c, scan::Tile{8, 1}, true) != incumbent(c), "negative control: a first-row scan end drops stores");
}

}  // namespace

int main() {
    admission();
    long_context();
    forms();
    replay();
    negative_control();
    if (failures != 0) return 1;
    std::printf("index_scan_plan tests passed\n");
    return 0;
}
