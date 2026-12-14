// Host invariants of the batch decode split planner (strix/attn/decode_split_fill.hpp, STRIX_HIP_DECODE_SPLIT_FILL):
// planner values, the OFF partition equals the incumbent rule bit for bit, and every ON partition covers the key
// tiles of its position exactly once with the incumbent share and tail rules.
#include "attn_core/cohort_decode_tiles.hpp"
#include "attn_core/prepared_bf16_lanes_plan.hpp"
#include "strix/attn/decode_split_fill.hpp"
#include "strix/hip/arch.hpp"

#include <cstdio>

namespace dense = strix::attn_core::dense;
namespace fill = strix::attn::split_fill;

namespace {

int failures = 0;

void check(bool ok, const char* what, unsigned a = 0U, unsigned b = 0U, unsigned c = 0U) {
    if (!ok) {
        if (failures < 20) std::printf("FAIL %s (%u %u %u)\n", what, a, b, c);
        ++failures;
    }
}

// The incumbent rule restated: one split per 128 visible keys, at most 16; ceil(tiles / splits) share.
dense::DecodeKeyPartition incumbent(unsigned position, unsigned window) {
    const unsigned lo = window == 0U || position + 1U <= window ? 0U : position + 1U - window;
    const unsigned keys = position - lo + 1U;
    unsigned splits = (keys + 127U) / 128U;
    splits = splits < 16U ? splits : 16U;
    const unsigned begin = lo / 16U, end = position / 16U + 1U;
    return {begin, end, (end - begin + splits - 1U) / splits, splits};
}

// The device split rule of packed_decode::split_tiles and flash_body (share stride, clamped to the end).
struct Tiles {
    unsigned begin, end;
};
Tiles split_tiles(const dense::DecodeKeyPartition& p, unsigned split) {
    if (split >= p.splits) return {p.end, p.end};
    return {split == 0U ? p.begin : p.split_end(split - 1U), p.split_end(split)};
}

}  // namespace

int main() {
    // Planner values at 40 CUs, 8 KV heads, 2 programs per CU (Inkling-2-Mini on gfx1151).
    check(fill::fill_splits(1U, 8U, 40U) == 10U, "C1 fill 10");
    check(fill::fill_splits(2U, 8U, 40U) == 5U, "C2 fill 5");
    check(fill::fill_splits(4U, 8U, 40U) == 2U, "C4 fill 2");
    check(fill::fill_splits(8U, 8U, 40U) == 1U, "C8 fill 1");
    check(fill::fill_splits(64U, 8U, 40U) == 1U, "C64 fill 1");
    check(fill::fill_splits(1U, 1U, 40U) == 16U, "workspace cap 16");
    check(fill::fill_splits(0U, 8U, 40U) == 10U, "no live request counts as one");
    check(fill::fill_splits(1U, 8U, 0U) == 0U, "no compute units: off");
    check(fill::fill_splits(1U, 8U, 40U, 3U) == 15U, "three programs per CU: 15");
    // gfx1151 reports 20 WGPs (40 CUs). The HIP binding budgets in the reported count (split_fill_budget_units), so
    // the device launch holds 2 programs per WGP: C1 fill 5. The table above is the per-CU reading of the same part.
    constexpr auto strix_halo = strix::hip::arch::processor_units_from("gfx1151", 20U);
    check(strix_halo.reported == 20U && strix_halo.workgroup_processors == 20U && strix_halo.compute_units == 40U,
          "gfx1151: 20 WGPs = 40 CUs");
    check(fill::fill_splits(1U, 8U, strix_halo.reported) == 5U, "HIP binding C1 fill 5 (per WGP)");
    check(fill::fill_splits(2U, 8U, strix_halo.reported) == 2U, "HIP binding C2 fill 2 (per WGP)");
    check(fill::fill_splits(1U, 8U, strix_halo.compute_units) == 10U, "per-CU reading C1 fill 10");
    // C1 full layer: the fill at long context, short prefixes capped by their tiles.
    check(dense::lane_key_splits(4095U, 0U, 10U) == 10U, "C1 full 4096 keys: 10");
    check(dense::lane_key_splits(100U, 0U, 10U) == 7U, "C1 full 101 keys: 7 tiles");
    check(dense::lane_key_splits(0U, 0U, 10U) == 1U, "C1 one key: 1");
    // C1 local layer (window 1024): 64 or 65 tiles, never fewer than the fill.
    check(dense::lane_key_splits(4095U, 1024U, 10U) == 10U, "C1 local 4096: 10");
    check(dense::lane_key_splits(4100U, 1024U, 10U) == 10U, "C1 local unaligned: 10");
    check(dense::lane_key_splits(4095U, 1024U, 0U) == 8U, "C1 local incumbent: 8");
    check(dense::lane_key_splits(4095U, 0U, 0U) == 16U, "C1 full incumbent: 16");

    for (const unsigned window : {0U, 1024U}) {
        for (unsigned position = 0U; position <= 4096U; ++position) {
            // OFF: the incumbent partition, field by field.
            const auto off = dense::decode_key_partition(position, window);
            const auto off0 = dense::decode_key_partition(position, window, 0U);
            const auto ref = incumbent(position, window);
            check(off.begin == ref.begin && off.end == ref.end && off.share == ref.share && off.splits == ref.splits,
                  "OFF partition == incumbent", position, window);
            check(off0.begin == off.begin && off0.end == off.end && off0.share == off.share &&
                  off0.splits == off.splits, "fill 0 == default", position, window);
            check(dense::lane_key_splits(position, window) == ref.splits &&
                  dense::lane_key_splits(position, window, 0U) == ref.splits &&
                  dense::lane_key_splits(position, window) == dense::small_row_key_splits(position, 1U, window),
                  "OFF lane splits == incumbent", position, window);

            // ON: every fill covers the same tiles exactly once.
            for (unsigned f = 1U; f <= 16U; ++f) {
                const auto on = dense::decode_key_partition(position, window, f);
                const unsigned tiles = on.end - on.begin;
                const unsigned want = f < tiles ? f : tiles;
                check(on.begin == ref.begin && on.end == ref.end, "ON same tile range", position, window, f);
                check(on.splits == (want < 16U ? want : 16U) && on.splits >= 1U && on.splits <= dense::kKeySplitMaxChunks,
                      "ON splits = min(fill, tiles, 16)", position, window, f);
                check(on.share == (tiles + on.splits - 1U) / on.splits && on.share >= 1U, "ON share", position, window, f);
                check(dense::lane_key_splits(position, window, f) == on.splits, "ON lane splits", position, window, f);
                unsigned next = on.begin, nonempty = 0U;
                bool tail = false;
                for (unsigned split = 0U; split < on.splits; ++split) {
                    const auto t = split_tiles(on, split);
                    check(t.begin == next && t.begin <= t.end, "ON contiguous", position, f, split);
                    if (t.begin == t.end) {
                        tail = true;
                    } else {
                        check(!tail, "ON empty splits only at the tail", position, f, split);
                        ++nonempty;
                    }
                    next = t.end;
                }
                check(next == on.end, "ON covers every tile", position, window, f);
                check(nonempty == on.nonempty_splits(), "ON nonempty count", position, window, f);
                check(nonempty >= 1U, "ON split 0 nonempty", position, window, f);
                const auto beyond = split_tiles(on, on.splits);
                check(beyond.begin == on.end && beyond.end == on.end, "ON blocks above splits own nothing", position, f);
            }
        }
    }
    // Fixed identity on + fill requested: the planner is refused and every row keeps its own-row partition.
    check(dense::lane_split_fill_bound(10U, 0U) == 10U, "identity off keeps the fill");
    check(dense::lane_split_fill_bound(10U, dense::kKeySplitTargetKeys) == 0U, "fixed identity refuses the fill");
    check(dense::lane_split_fill_bound(10U, 64U) == 0U, "fixed on + fill requested -> incumbent splits");
    for (unsigned position : {0U, 100U, 1023U, 4095U, 70000U}) {
        for (unsigned window : {0U, 1024U}) {
            const unsigned bound = dense::lane_split_fill_bound(10U, dense::kKeySplitTargetKeys);
            check(dense::lane_key_splits(position, window, bound) == dense::small_row_key_splits(position, 1U, window),
                  "fixed identity: lane splits = small_row_key_splits", position, window);
            check(dense::lane_key_splits(position, window, bound) == incumbent(position, window).splits,
                  "fixed identity: own-row splits", position, window);
        }
    }
    // Sequence route (C1 verify window): grid depth = max row plan, each row capped by its own tiles; fill 0 = incumbent.
    check(dense::sequence_lane_key_splits(4090U, 6U, 0U, 10U) == 10U, "C1 verify 6 rows at 4K: 10");
    check(dense::sequence_lane_key_splits(60U, 6U, 0U, 10U) == 5U, "C1 verify short prefix: tiles of last row");
    check(dense::sequence_lane_key_splits(4090U, 6U, 1024U, 10U) == 10U, "C1 verify local layer: 10");
    for (unsigned first : {0U, 127U, 1000U, 4090U})
        check(dense::sequence_lane_key_splits(first, 6U, 0U, 0U) == dense::lane_key_splits(first + 5U, 0U),
              "sequence fill 0 = incumbent last row", first);
    // Sequence route guard: one live request only (C1); C8 groups and an unknown count keep the incumbent rule.
    check(fill::sequence_route_admits(1U), "sequence route: C1 admitted");
    check(!fill::sequence_route_admits(0U), "sequence route: unknown count refused");
    check(!fill::sequence_route_admits(2U), "sequence route: C2 refused");
    check(!fill::sequence_route_admits(8U), "sequence route: C8 groups refused");
    // Graph replay plan = eager plan: the captured grid (capture-time fill) covers every replayed position, and each
    // replayed row's split count and partition are the eager one-row plan of its live position.
    for (unsigned f : {1U, 5U, 10U, 16U}) {
        const unsigned grid = dense::replay_lane_key_splits(f);
        for (unsigned window : {0U, 1024U}) {
            for (unsigned position = 0U; position < 9000U; position += 7U) {
                const unsigned eager = dense::sequence_lane_key_splits(position, 1U, window, f);
                check(dense::lane_key_splits(position, window, f) == eager, "replay row splits = eager", position, window, f);
                check(eager <= grid, "replay grid covers the eager plan", position, window, f);
                const auto a = dense::decode_key_partition(position, window, f);
                check(a.splits == eager, "replay partition = eager", position, window, f);
            }
        }
    }
    check(dense::replay_lane_key_splits(0U) == 1U, "replay off: one split");
    check(dense::lane_split_fill_bound(10U) == 10U, "default slot: identity off");
    dense::configure_fixed_identity_partition();
    check(dense::lane_split_fill_bound(10U) == 0U, "configured fixed identity refuses the fill");
    if (failures != 0) {
        std::printf("%d failures\n", failures);
        return 1;
    }
    std::printf("decode split fill tests passed\n");
    return 0;
}
