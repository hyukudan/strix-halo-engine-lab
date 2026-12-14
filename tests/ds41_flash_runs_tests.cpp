// strix/ds41_flash_runs.hpp: the DS41 prefill's flash calls per run of a chunk's windows read and write, for every row,
// the bytes the per-window calls did. The window table is the prefill's (hip_deepseek41_prefill.hip: windows of W rows
// per member, the last one partial, the row split giving window j to rank j % 2, local rows counted per rank), the
// chunk walk is the prefill's (chunks of C local rows; a group pass: one chunk), and a row's addresses are the view's
// (q / q16 / o: local row from the chunk's first row; pos / RoPE: local row; index list and count: member row from the
// member's first local row; ring and mirrors: the member's; partial: call-relative, used by the same row only).
//  1. every row of every chunk is in exactly one run, runs in window order, a run inside one chunk and one member;
//  2. every row's addresses through its run's view == through its window's view;
//  3. a run's rows fit the chunk-sized partial (rows <= C): its row i < C owns partial slot i, one row per slot;
//  4. negative controls that must fail: merging across members, and a run keeping the LAST window's view as its base.
#include "strix/ds41_flash_runs.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
namespace fr = strix::ds41::flash_runs;

int failures = 0;
void check(bool ok, const char* why) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", why);
    ++failures;
}

struct Win { std::uint32_t seg = 0, row0 = 0, rows = 0, owner = 0, lrow0 = 0, pos0 = 0; };
struct Table {
    std::vector<Win> wins;
    std::vector<std::uint32_t> mine;           // this rank's windows in local order
    std::vector<std::uint32_t> seg_lbase;      // this rank's first local row per member
    std::uint32_t local_rows = 0;
};
// the prefill's window table (hip_deepseek41_prefill.hip, "The window table replaces wi * W arithmetic")
Table make_table(const std::vector<std::uint32_t>& seg_rows, std::uint32_t W, bool split, std::uint32_t me, bool group) {
    Table t;
    std::uint32_t lcount[2] = {0, 0}, row0 = 0;
    for (std::uint32_t sg = 0; sg < seg_rows.size(); ++sg) {
        t.seg_lbase.push_back(lcount[me]);
        for (std::uint32_t j = 0; j * W < seg_rows[sg]; ++j) {
            Win w;
            w.seg = sg;
            w.row0 = row0 + j * W;
            w.rows = seg_rows[sg] - j * W < W ? seg_rows[sg] - j * W : W;
            w.pos0 = (group ? 0U : 777U) + j * W;
            w.owner = split ? j % 2U : me;
            w.lrow0 = lcount[w.owner];
            lcount[w.owner] += w.rows;
            t.wins.push_back(w);
        }
        row0 += seg_rows[sg];
    }
    for (std::uint32_t k = 0; k < t.wins.size(); ++k)
        if (t.wins[k].owner == me) t.mine.push_back(k);
    t.local_rows = lcount[me];
    return t;
}
// a row's addresses through a view whose first row is local row `base` of member `seg` in the chunk starting at r0
struct Addr {
    std::uint64_t q, pos, idx, member;
    bool operator==(const Addr&) const = default;
};
constexpr std::uint64_t kQL = 64U * 512U, kTopK = 512U;
Addr address(std::uint32_t seg, std::uint32_t base, std::uint32_t row, std::uint32_t r0, const Table& t) {
    const std::uint32_t i = row - base;  // the work-group's row in the call
    return Addr{std::uint64_t{base - r0} * kQL + std::uint64_t{i} * kQL, std::uint64_t{base} + i,
                std::uint64_t{base - t.seg_lbase[seg]} * kTopK + std::uint64_t{i} * kTopK, seg};
}

struct Outcome {
    bool covered = true, addresses = true, fits = true, in_member = true;
};
// Walk the chunks as the prefill does; Merge: the planner under test (0: append, 1: across members, 2: last view base)
template <int Merge>
Outcome walk(const Table& t, std::uint32_t W, std::uint32_t C, bool group, unsigned& runs_total, unsigned& windows_total) {
    Outcome o;
    const std::uint32_t Tn = t.local_rows;
    for (std::uint32_t r0 = 0; r0 < Tn; r0 += C) {
        const std::uint32_t n = C < Tn - r0 ? C : Tn - r0;
        std::vector<fr::Run> runs;
        std::vector<std::uint32_t> view_base, view_seg;  // the view a run launches with (its first window's)
        std::vector<int> seen(n, 0);
        std::vector<Addr> want(n);
        for (std::size_t jw = group ? 0U : r0 / W; jw < t.mine.size() && t.wins[t.mine[jw]].lrow0 < r0 + n; ++jw) {
            const Win& w = t.wins[t.mine[jw]];
            for (std::uint32_t r = w.lrow0; r < w.lrow0 + w.rows; ++r) want[r - r0] = address(w.seg, w.lrow0, r, r0, t);
            ++windows_total;
            bool started;
            if constexpr (Merge == 1) {  // control: ignores the member
                started = runs.empty() || runs.back().row0 + runs.back().rows != w.lrow0;
                if (started) runs.push_back(fr::Run{w.seg, w.lrow0, w.rows, static_cast<std::uint32_t>(jw)});
                else runs.back().rows += w.rows;
            } else {
                started = fr::append(runs, w.seg, w.lrow0, w.rows, static_cast<std::uint32_t>(jw));
            }
            if (started) {
                view_base.push_back(w.lrow0);
                view_seg.push_back(w.seg);
            } else if constexpr (Merge == 2) {  // control: the run keeps the last window's view
                view_base.back() = w.lrow0;
            }
        }
        runs_total += static_cast<unsigned>(runs.size());
        std::uint32_t expect_row = r0;
        for (std::size_t k = 0; k < runs.size(); ++k) {
            const fr::Run& run = runs[k];
            o.fits = o.fits && run.rows <= C;
            o.covered = o.covered && run.row0 == expect_row;
            expect_row = run.row0 + run.rows;
            for (std::uint32_t r = run.row0; r < run.row0 + run.rows; ++r) {
                if (r < r0 || r >= r0 + n) {
                    o.covered = false;
                    continue;
                }
                ++seen[r - r0];
                const Addr got = address(view_seg[k], view_base[k], r, r0, t);
                // the member owning row r (the window's) must be the run's
                o.addresses = o.addresses && got == want[r - r0];
            }
        }
        for (int x : seen) o.covered = o.covered && x == 1;
        for (std::size_t k = 0; k < runs.size(); ++k) o.in_member = o.in_member && runs[k].seg == view_seg[k];
    }
    return o;
}

}  // namespace

int main() {
    struct Case { std::vector<std::uint32_t> seg_rows; std::uint32_t W, C; bool split, group; };
    const std::vector<Case> cases = {
        {{32500U}, 8U, 1024U, true, false},                  // the measured row: 32.5K, two ranks, row split
        {{32500U}, 8U, 1024U, false, false},                 // one rank
        {{4096U}, 64U, 1024U, true, false},
        {{1000U}, 8U, 256U, false, false},                   // a partial last window and chunk
        {{37U, 200U, 9U, 64U}, 8U, 1024U, false, true},      // a group pass: members with partial windows, one chunk
        {{37U, 200U, 9U, 64U}, 8U, 1024U, true, true},
        {{8U, 8U, 8U}, 8U, 1024U, false, true},              // members of exactly one window: one run each
    };
    unsigned runs = 0, windows = 0, c1r = 0, c1w = 0, c2r = 0, c2w = 0;
    bool control_members = false, control_base = false;
    for (const auto& c : cases)
        for (std::uint32_t me = 0; me < (c.split ? 2U : 1U); ++me) {
            const Table t = make_table(c.seg_rows, c.W, c.split, me, c.group);
            const Outcome o = walk<0>(t, c.W, c.C, c.group, runs, windows);
            check(o.covered, "1: every row of every chunk in exactly one run, in window order");
            check(o.in_member, "1: a run inside one member");
            check(o.addresses, "2: a row's addresses through its run == through its window");
            check(o.fits, "3: a run fits the chunk-sized partial");
            const Outcome m1 = walk<1>(t, c.W, c.C, c.group, c1r, c1w);
            const Outcome m2 = walk<2>(t, c.W, c.C, c.group, c2r, c2w);
            control_members = control_members || !m1.addresses;
            control_base = control_base || !m2.addresses;
        }
    check(control_members, "4: merging across members changes a row's addresses (control)");
    check(control_base, "4: a run based at its last window changes a row's addresses (control)");
    // the measured shape: 32.5K rows, W 8, rank 0 of the split: ~2,032 windows per layer -> one run per chunk
    {
        const Table t = make_table({32500U}, 8U, true, 0U, false);
        unsigned r = 0, w = 0;
        (void)walk<0>(t, 8U, 1024U, false, r, w);
        std::printf("32.5K rows, W 8, rank 0: %u windows -> %u flash calls per layer\n", w, r);
        check(r == (t.local_rows + 1023U) / 1024U, "the measured shape: one flash call per chunk");
    }
    std::printf("ds41 flash runs: %u windows in %u runs, controls %d%d\n", windows, runs, control_members ? 1 : 0, control_base ? 1 : 0);
    if (failures != 0) {
        std::fprintf(stderr, "%d failures\n", failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
