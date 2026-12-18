// CPU tests of the deepseek41 prefill's context-scaled buffer statements (strix/ds41_prefill_budget.hpp).
//  1. Candidate slots: the device prefill indexes the candidate table by a rank's LOCAL window number. The window table
//     of a pass is rebuilt here as the prefill builds it (a member's windows numbered from its own first, owner k % 2 of
//     a split pass, every window of an unsplit one) and every local window number must be below candidate_slots, for
//     solo runs on both sides of the split threshold, both ranks, the unsplit route and group passes.
//  2. Group admission: a pass the row and member budgets admit never has more windows than slots, so the slot count
//     never decides (the table of a slot per window of the run decided nothing either).
//  3. Sizes: bit rows against the byte table at 64K / 128K / 256K / 1M positions.
#include "strix/ds41_prefill_budget.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace pb = strix::ds41::prefill_budget;
namespace bits = strix::attn::candidate_bits;

namespace {

int failures = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            ++failures;                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                        \
    } while (false)

// Local windows of `rank` for a pass over members of seg_rows rows (the prefill's window table).
std::size_t local_windows(const std::vector<std::size_t>& seg_rows, std::size_t w, bool split, unsigned rank) {
    std::size_t mine = 0;
    for (const std::size_t rows : seg_rows)
        for (std::size_t j = 0; j * w < rows; ++j)
            if (!split || j % 2U == rank) ++mine;
    return mine;
}

void test_solo_slots() {
    for (const std::size_t w : {1U, 4U, 8U, 16U})
        for (const std::size_t max_rows : {64U, 1024U, 4096U, 16384U})
            for (const std::size_t split_min : {1U, 9U, 64U, 100000U}) {
                const std::size_t total = pb::run_rows(max_rows, 1U << 20U, w);
                const std::size_t full = total / w + 1U;
                CHECK(pb::candidate_slots(total, w, split_min, false) == full);  // unsplit route: the table as it was
                const std::size_t slots = pb::candidate_slots(total, w, split_min, true);
                CHECK(slots <= full);
                for (std::size_t rows = 1; rows <= total; rows += rows < 80U ? 1U : 257U)
                    for (const unsigned rank : {0U, 1U}) {
                        const bool split = rows >= split_min;
                        CHECK(local_windows({rows}, w, split, rank) < slots);  // the spare slot stays
                        CHECK(local_windows({rows}, w, split, rank) < full);
                    }
                for (const unsigned rank : {0U, 1U}) CHECK(local_windows({total}, w, total >= split_min, rank) < slots);
            }
    // the default split threshold at the normal piece: about half the windows of the run
    constexpr std::size_t total = pb::run_rows(16384U, 1U << 20U, 8U);
    static_assert(total == 16416U);
    static_assert(pb::candidate_slots(total, 8U, 9U, false) == 2053U);
    static_assert(pb::candidate_slots(total, 8U, 9U, true) == 1027U);
}

void test_group_slots(std::mt19937& rng) {
    for (const std::size_t w : {4U, 8U})
        for (const std::size_t max_rows : {64U, 1024U, 16384U})
            for (const std::size_t chunk : {256U, 1024U})
                for (const std::size_t members : {2U, 8U, 32U})
                    for (const std::size_t member_rows : {7U, 64U, 300U})
                        for (const bool row_split : {false, true}) {
                            const std::size_t total = pb::run_rows(max_rows, 1U << 17U, w);
                            const std::size_t cap = std::min(chunk, max_rows);
                            const std::size_t slots = pb::candidate_slots(total, w, 9U, row_split, cap, members);
                            const std::size_t full = total / w + 1U;
                            CHECK(slots <= full);
                            // the bound of any admitted pass (rows <= cap, members <= group_members): never below the
                            // old table's decision
                            CHECK(slots >= std::min(full, cap / w + members));
                            for (int trial = 0; trial < 50; ++trial) {
                                std::vector<std::size_t> seg;
                                std::size_t rows = 0, windows = 0;
                                std::uniform_int_distribution<std::size_t> pick(1U, member_rows);
                                while (seg.size() < members) {
                                    const std::size_t r = pick(rng);
                                    if (rows + r > cap) break;
                                    seg.push_back(r);
                                    rows += r;
                                    windows += (r + w - 1U) / w;
                                }
                                if (seg.size() < 2U) continue;
                                // the admission's window test (windows <= capacity.windows) agrees with the old table
                                CHECK((windows <= slots) == (windows <= full));
                                if (windows > slots) continue;
                                for (const bool split : {false, true})
                                    for (const unsigned rank : {0U, 1U}) CHECK(local_windows(seg, w, split && row_split, rank) <= slots);
                                // run_group refuses windows > slots, so the largest local window number is below slots
                                CHECK(local_windows(seg, w, false, 0U) == windows);
                            }
                        }
}

void test_sizes() {
    const std::size_t w = 8U, max_rows = 16384U;
    for (const std::size_t context : {65536U, 131072U, 262144U, 1048576U}) {
        const std::size_t total = pb::run_rows(max_rows, context, w), positions = pb::cache_positions(context, w);
        const auto unsplit = pb::candidate_table(total, positions, w, 9U, false);
        const auto split = pb::candidate_table(total, positions, w, 9U, true);
        const std::uint64_t legacy = pb::legacy_candidate_bytes(total, positions, w);
        // a row holds a bit for every block of the longest count
        CHECK(unsplit.window_words == w * bits::words(positions / 8U + 1U));
        CHECK(unsplit.window_words * 32U >= w * (positions / 8U + 1U));
        CHECK(unsplit.slots == total / w + 1U && split.slots == 1027U);
        // the bit rows are an eighth of the byte table up to the word rounding, the local slots halve them again
        CHECK(unsplit.bytes() * 8U >= legacy && unsplit.bytes() * 8U <= legacy + legacy / 256U);
        CHECK(split.bytes() * 2U <= unsplit.bytes() + unsplit.bytes() / 512U);
        std::printf("context %7zu: candidate table %8.1f MiB (bytes, slot per window) -> %7.1f MiB (bits) -> %7.1f MiB (bits, one rank's windows)\n",
                    context, static_cast<double>(legacy) / 1048576.0, static_cast<double>(unsplit.bytes()) / 1048576.0,
                    static_cast<double>(split.bytes()) / 1048576.0);
    }
    const std::size_t total = pb::run_rows(max_rows, 1048576U, w), positions = pb::cache_positions(1048576U, w);
    CHECK(pb::legacy_candidate_bytes(total, positions, w) > (std::uint64_t{2000} << 20U));        // about 2.0 GiB
    CHECK(pb::candidate_table(total, positions, w, 9U, false).bytes() < (std::uint64_t{260} << 20U));
    CHECK(pb::candidate_table(total, positions, w, 9U, true).bytes() < (std::uint64_t{130} << 20U));
}

// 4. Rows without the row split (world 1): the residual streams hold every row again, 352 KiB per row instead of the
//    split's 272 KiB; the pair's default statement is unchanged (its measured coefficient and totals).
void test_unsplit_rows() {
    CHECK(pb::row_scratch_bytes(true) == (std::uint64_t{272} << 10U));
    CHECK(pb::row_scratch_bytes(false) == (std::uint64_t{352} << 10U));
    for (const std::uint32_t rows : {2048U, 4096U, 8192U, 16384U}) {
        pb::PieceShape pair{.capacity_rows = rows, .context = 131072U};
        pb::PieceShape one = pair;
        one.row_split = false;
        const auto bp = pb::piece_budget(pair), b1 = pb::piece_budget(one);
        const std::uint64_t total_rows = pb::run_rows(rows, 131072U, 8U);
        CHECK(bp.rows == total_rows * (std::uint64_t{272} << 10U));  // the pair's statement as before
        CHECK(b1.rows == total_rows * (std::uint64_t{352} << 10U));
        CHECK(b1.rows - bp.rows == total_rows * (std::uint64_t{80} << 10U));
        CHECK(b1.caches == bp.caches && b1.lanes == bp.lanes && b1.fixed == bp.fixed);
        CHECK(b1.candidates >= bp.candidates);  // every window of the run on the one rank
        std::printf("rows %5u: pair (split) %.2f GiB, world 1 (unsplit) %.2f GiB\n", rows, static_cast<double>(bp.total()) / 1073741824.0,
                    static_cast<double>(b1.total()) / 1073741824.0);
    }
    // 8,192 rows at a 131,072-position context: the unsplit statement is at least 4 GiB (the split one stated ~3.4 GiB)
    pb::PieceShape eight{.capacity_rows = 8192U, .context = 131072U, .row_split = false};
    CHECK(pb::piece_budget(eight).total() > (std::uint64_t{4} << 30U));
}

}  // namespace

int main() {
    std::mt19937 rng(20261214U);
    test_solo_slots();
    test_group_slots(rng);
    test_sizes();
    test_unsplit_rows();
    if (failures != 0) {
        std::fprintf(stderr, "ds41 prefill budget tests: %d failure(s)\n", failures);
        return 1;
    }
    std::puts("ds41 prefill budget tests: ok");
    return 0;
}
