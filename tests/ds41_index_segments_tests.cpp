// strix/ds41_index_segments.hpp: the DS41 prefill indexer of a chunk's windows in segment launches (opt-in schedule).
//
// The model replays the two schedules of a chunk over the lane scratches. A scratch (index scores, quantised queries,
// select keys of one lane) is modelled as the window that last wrote it; a launch that reads a scratch must find its own
// window there. The per-window schedule is one stream per lane (query preparation, scores, selection of a window in
// stream order); the segment schedule is one stream for all groups, each group one launch per kernel over its members.
//  1. every window of the chunk is in exactly one group, in window order, with the scratch lane of the per-window rule;
//  2. no two members of a group share a lane, and a group has at most min(lanes, 4) members (<= the launcher's 8);
//  3. every launch finds its own window in its scratch, on both schedules, and each window gets the launches its kind
//     takes on the per-window schedule (empty: none, direct: the direct selection, scored: preparation, scores,
//     selection): the dispatch is kept;
//  4. admission: both score forms require the switch and at least two lanes;
//  5. the launch counts of a chunk (256 windows of 8 rows, 4 lanes): 768 -> 192;
//  6. negative control: a group of lanes + 1 windows shares a scratch and a launch reads another window's rows.
#include "strix/ds41_index_segments.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
namespace seg = strix::ds41::index_segments;
using seg::Kind;

int failures = 0;
void check(bool ok, const char* why) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", why);
    ++failures;
}

struct Lcg {
    std::uint64_t s;
    std::uint32_t next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(s >> 33U);
    }
};

inline constexpr std::uint64_t kNone = ~std::uint64_t{0};
struct Scratch {
    std::uint64_t qprep = kNone, scores = kNone;
};
struct Done {
    bool prepared = false, scored = false, selected = false, direct = false;
    bool operator==(const Done&) const = default;
};
struct Replay {
    std::vector<Done> done;
    std::uint64_t launches = 0;
    bool clean = true;  // every read found its own window
};

// The launches of the windows `members` (chunk window numbers) as one group: every query preparation, then every scores
// grid, then the selections (attn::hip::enqueue_index_scores_segments / enqueue_select_segments), and the direct
// selections. A group of one is the per-window call.
void run_group(const std::vector<std::uint64_t>& members, const std::vector<Kind>& kinds, std::uint64_t first, std::uint32_t lanes,
               std::vector<Scratch>& scratch, Replay& out) {
    bool any_direct = false, any_scored = false;
    for (const auto j : members) {
        any_direct = any_direct || kinds[j - first] == Kind::direct;
        any_scored = any_scored || kinds[j - first] == Kind::scored;
    }
    if (any_direct) {
        ++out.launches;
        for (const auto j : members)
            if (kinds[j - first] == Kind::direct) out.done[j - first].direct = true;
    }
    if (!any_scored) return;
    out.launches += 3U;
    for (const auto j : members)
        if (kinds[j - first] == Kind::scored) {
            scratch[seg::lane_of(j, lanes)].qprep = j;
            out.done[j - first].prepared = true;
        }
    for (const auto j : members)
        if (kinds[j - first] == Kind::scored) {
            Scratch& sc = scratch[seg::lane_of(j, lanes)];
            out.clean = out.clean && sc.qprep == j;
            sc.scores = j;
            out.done[j - first].scored = true;
        }
    for (const auto j : members)
        if (kinds[j - first] == Kind::scored) {
            out.clean = out.clean && scratch[seg::lane_of(j, lanes)].scores == j;
            out.done[j - first].selected = true;
        }
}

Replay per_window(const std::vector<Kind>& kinds, std::uint64_t first, std::uint32_t lanes) {
    Replay r;
    r.done.resize(kinds.size());
    std::vector<Scratch> scratch(lanes);
    // a lane's stream runs its windows in order; the lanes do not share scratch, so their interleaving is free
    for (std::uint64_t j = first; j < first + kinds.size(); ++j) run_group({j}, kinds, first, lanes, scratch, r);
    return r;
}

// group_of: windows per group (the header's rule, or the negative control's)
Replay segmented(const std::vector<Kind>& kinds, std::uint64_t first, std::uint32_t lanes, std::uint32_t group_of, bool use_header,
                 std::vector<std::vector<std::uint64_t>>* groups_out = nullptr) {
    Replay r;
    r.done.resize(kinds.size());
    std::vector<Scratch> scratch(lanes);
    const std::uint64_t end = first + kinds.size();
    std::vector<std::uint64_t> members;
    for (std::uint64_t j = first; j < end; ++j) {
        members.push_back(j);
        const bool close = use_header ? seg::closes_group(j, first, end, lanes) : (j + 1U == end || members.size() == group_of);
        if (!close) continue;
        run_group(members, kinds, first, lanes, scratch, r);
        if (groups_out != nullptr) groups_out->push_back(members);
        members.clear();
    }
    check(members.empty(), "the chunk's last window closes its group");
    return r;
}
}  // namespace

int main() {
    Lcg g{20261214U};
    // 1, 2, 3: lanes 1..16, a chunk that starts at any window number, every mix of kinds
    for (std::uint32_t lanes = 1; lanes <= 16U; ++lanes)
        for (std::uint64_t first = 0; first < 6U; ++first)
            for (std::uint32_t n = 1; n <= 41U; n += (n < 10U ? 1U : 7U)) {
                std::vector<Kind> kinds(n);
                for (auto& k : kinds) k = static_cast<Kind>(g.next() % 3U);
                std::vector<std::vector<std::uint64_t>> groups;
                const Replay a = per_window(kinds, first, lanes);
                const Replay b = segmented(kinds, first, lanes, seg::group_windows(lanes), true, &groups);
                check(a.clean && b.clean, "a launch read another window's scratch rows");
                check(a.done == b.done, "a window's launches differ from its per-window dispatch");
                std::uint64_t expect = first;
                for (const auto& grp : groups) {
                    check(!grp.empty() && grp.size() <= seg::group_windows(lanes) && grp.size() <= 8U, "group size");
                    std::vector<bool> used(lanes, false);
                    for (const auto j : grp) {
                        check(j == expect, "windows out of order or repeated");
                        ++expect;
                        const std::uint32_t lane = seg::lane_of(j, lanes);
                        check(lane == j % lanes && !used[lane], "two members of a group share a lane scratch");
                        used[lane] = true;
                    }
                }
                check(expect == first + n, "a window is in no group");
                for (std::uint32_t i = 0; i < n; ++i) {
                    const Done want{kinds[i] == Kind::scored, kinds[i] == Kind::scored, kinds[i] == Kind::scored, kinds[i] == Kind::direct};
                    check(b.done[i] == want, "a window's kind is not kept");
                }
                check(b.launches <= a.launches, "more launches than per window");
            }
    // the per-window dispatch
    check(seg::kind_of(0U, 512U, true) == Kind::empty && seg::kind_of(0U, 512U, false) == Kind::empty, "no entry: empty");
    check(seg::kind_of(1U, 512U, true) == Kind::direct && seg::kind_of(512U, 512U, true) == Kind::direct, "count <= top-k: direct");
    check(seg::kind_of(513U, 512U, true) == Kind::scored && seg::kind_of(512U, 512U, false) == Kind::scored, "else scored");
    // 4: admission
    check(seg::admitted(true, 4U) && seg::admitted(true, 16U), "scalar and BF16 can group");
    check(!seg::admitted(false, 4U) && !seg::admitted(true, 1U) && !seg::admitted(true, 0U),
          "requires switch and distinct scratch lanes");

    // Flatten unequal grids as in SegmentBatch, then replay each block's local tile walk.
    unsigned first = 0;
    for (unsigned count : {0U, 1U, 128U, 129U, 2049U}) {
        for (unsigned rows : {0U, 1U, 4U, 7U, 8U}) {
            const auto grid = seg::wmma_grid<128, 4>(count, rows, [](unsigned n) { return n < 16U ? n : 16U; });
            const unsigned tiles = (count + 127U) / 128U;
            const unsigned blocks = grid.split * grid.groups;
            check(blocks == (tiles < 16U ? tiles : 16U) * ((rows + 3U) / 4U), "WMMA grid size");
            std::vector<unsigned> visits(rows * tiles);
            for (unsigned b = first; b < first + blocks; ++b) {
                const unsigned group = (b - first) / grid.split;
                for (unsigned t = (b - first) % grid.split; t < tiles; t += grid.split)
                    for (unsigned r = group * 4U; r < rows && r < group * 4U + 4U; ++r)
                        ++visits[r * tiles + t];
            }
            for (unsigned n : visits) check(n == 1U, "each row and key tile visited once");
            first += blocks;
        }
    }
    static_assert(seg::group_windows(1U) == 1U && seg::group_windows(3U) == 3U && seg::group_windows(4U) == 4U && seg::group_windows(16U) == 4U);
    static_assert(seg::kMaxGroupWindows <= 8U, "at most attn::hip::kMaxSegments views per call");
    // 5: a chunk of 2048 rows in windows of 8 with 4 lanes, every window scored
    {
        const std::vector<Kind> kinds(256U, Kind::scored);
        const Replay a = per_window(kinds, 0U, 4U), b = segmented(kinds, 0U, 4U, 4U, true);
        check(a.launches == 768U && b.launches == 192U, "launch counts of a 256-window chunk");
        std::printf("ds41 index segments: 256 scored windows, 4 lanes: %llu -> %llu launches\n",
                    static_cast<unsigned long long>(a.launches), static_cast<unsigned long long>(b.launches));
    }
    // 6: negative control: lanes + 1 windows in a group share a scratch
    {
        const std::vector<Kind> kinds(10U, Kind::scored);
        const Replay bad = segmented(kinds, 0U, 4U, 5U, false);
        check(!bad.clean, "negative control: an oversized group must read another window's rows");
    }
    if (failures == 0) std::printf("ds41 index segments: ok\n");
    return failures == 0 ? 0 : 1;
}
