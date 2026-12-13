#pragma once
// ERNIE 5.5 rank-local step graphs: the plan a HIP binding follows to record a rank's decode / verify layers once per
// launch topology and replay them (shared serve::ForwardGraphs / exec::WidthGraphLru), and why a step is not recorded.
// Host only (no HIP): the device rank and its CPU test both read it.
//
// Why ERNIE records nothing today (receipt: graphs.{plain,speculative_round,decode_full_step} = 0 on the pair):
//   1. Positions are host scalars. AttentionLayer::rows(x, n, position, ...) passes `position` by value into the rope
//      table offsets (positions_ + pos), the cache row offset of the KV store, the index key / query kernels, the sparse
//      select and the dense-decode Params. A graph recorded at one position replays that position only.
//   2. The kernel sequence itself depends on the position (the launch topology below): an HCA layer pools a compressor
//      group in the step that closes it (pos + n crosses a multiple of kPoolRows), and an MLA layer takes the dense list
//      below idx::kDenseRows, splits a step that crosses it, and adds the indexer scan above it.
//   3. Nothing in RankForward / HipRank owned a graph cache or a recorded stream region. Now bound: HipRank runs every
//      step through StepGraphCache (step_graph_cache.hpp, HIP backend step_graph_hip.hpp) on both pair ranks and one node.
// The plan: record every eligible step (stream capture of RankForward::layers / grouped_layers on the rank's stream; the
// embed upload, the seam copy and the head stay outside, the head synchronises for its screened ids) and update the
// executable cached under the step's topology key in place (hipGraphExecUpdate), then launch it once. The per-step
// arguments (positions, slot caches, row pointers) travel in the update, so no kernel changes and no bit changes: EXACT
// keeps every bit by construction (the same kernels with the same arguments in the same stream order). A topology the
// key does not separate makes the update fail; the binder then instantiates afresh (a recapture), never replays stale
// arguments. Making positions device-resident (one position word per row read by the kernels) would turn the update
// into a pure replay; that is a shared attn_core change (decode_qkv_post, dense_decode, compressor_pool take host
// positions) and lands in its own PR first.
#include "strix/ernie/inventory.hpp"
#include "strix/ernie/pair_session.hpp"
#include "ernie/hip/index_geometry.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <string_view>

namespace strix::ernie::device::graph {

// The MLA phase of an attention group: dense list (every row below idx::kDenseRows), a step that crosses the bound
// (AttentionLayer::rows splits it into a dense and a sparse launch), or sparse (indexer scan + selected list).
enum class MlaPhase : std::uint8_t { dense, split, sparse };

struct GroupShape {
    std::uint32_t rows = 0U;
    bool closes_pool = false;    // an HCA compressor group closes inside the step (pool + norm + rope + store kernels)
    MlaPhase mla = MlaPhase::dense;
    bool operator==(const GroupShape&) const = default;
};

inline constexpr std::size_t kMaxGroups = pair::kServeSlots;
// Executables a cohort binder keeps: an eight-lane staggered decode stream has ~40 round topologies (which lane closes a
// compressor group x which lanes are past the dense bound; tests/ernie_step_graph_plan_tests.cpp), well past the shared
// default of exec::kWidthGraphCacheEntries.
inline constexpr std::size_t kCohortExecutables = 64U;

// The launch topology of one rank step: equal keys record the same kernels in the same order with the same grids
// (the arguments may differ). The shared launch epoch (serve::launch_epoch) is part of it: a knob that changes recorded
// launches invalidates every executable.
struct StepKey {
    std::uint32_t first_layer = 0U, last_layer = 0U;
    std::uint32_t rows = 0U;
    bool separate_ffn = false;
    bool taps = false;  // the drafter's tap kernels are recorded after the tap layers
    std::uint64_t epoch = 0U;
    std::uint32_t groups = 0U;
    std::array<GroupShape, kMaxGroups> shapes{};
    bool operator==(const StepKey&) const = default;
};

// Why a step is not recorded (the step then runs its incumbent launches, unchanged).
enum class Decline : std::uint8_t {
    none,
    disabled,      // the shared forward-graph switch is off (STRIX_SERVE_FORWARD_GRAPHS=0)
    prompt,        // a prompt window or a group wider than one verify window: launch-bound, not worth a graph
    clock,         // a StepClock records events between launches
    probe,         // native-rank probes run host callbacks between layers
    host_taps,     // STRIX_ERNIE_DSPARK_HOST_TAPS downloads and synchronises inside the step
    debug,         // attention snapshots (STRIX_ERNIE_ATT debug) read rows back
    groups,        // more attention groups than the key holds
    taps_state,    // the drafter's tap observer gave no checkpoint of its host cursors (a refused capture could not rewind)
    count
};
inline constexpr std::array<std::string_view, static_cast<std::size_t>(Decline::count)> decline_names{
    "none", "disabled", "prompt", "clock", "probe", "host_taps", "debug", "groups", "taps_state"};

// One attention group of the step: rows at consecutive positions from pos0 on one slot (session::SlotBook::Group).
struct GroupRows {
    std::uint32_t slot = 0U, pos0 = 0U, rows = 0U;
};

struct StepInput {
    std::uint32_t first_layer = 0U, last_layer = 0U;
    std::span<const GroupRows> groups;
    bool separate_ffn = false;
    bool taps = false;
    bool host_taps = false;
    bool taps_checkpoint = true;   // the tap observer can save / restore its host cursors (RankForward::DraftCheckpoint)
    bool clock = false;
    bool probe = false;
    bool debug = false;
    bool enabled = true;           // serve::forward_graphs_enabled()
    std::uint64_t epoch = 0U;      // serve::launch_epoch()
    std::uint32_t max_group_rows = pair::kVerifyRows;
};

struct StepPlan {
    Decline decline = Decline::none;
    StepKey key{};
    [[nodiscard]] bool records() const noexcept { return decline == Decline::none; }
};

// Layers of [first, last) with a compressor (HCA, compress ratio == kPoolRows) and with MLA attention.
[[nodiscard]] constexpr bool pools_in(std::uint32_t first, std::uint32_t last) noexcept {
    for (auto layer = first; layer < last && layer < kLayerCount; ++layer)
        if (data::attention::compress_ratios[layer] == static_cast<std::int64_t>(pair::kPoolRows)) return true;
    return false;
}
[[nodiscard]] constexpr bool mla_in(std::uint32_t first, std::uint32_t last) noexcept {
    for (auto layer = first; layer < last && layer < kLayerCount; ++layer)
        if (layer_is_mla(layer)) return true;
    return false;
}

// The dense bound is a compressor-group boundary: a decode or verify step (inside one group, pair::verify_room) is dense or
// sparse, never split; the split is a prompt topology.
static_assert(idx::kDenseRows % pair::kPoolRows == 0U);

[[nodiscard]] constexpr bool closes_pool(std::uint32_t pos0, std::uint32_t rows) noexcept {
    return (pos0 + rows) / pair::kPoolRows != pos0 / pair::kPoolRows;
}
[[nodiscard]] constexpr MlaPhase mla_phase(std::uint32_t pos0, std::uint32_t rows) noexcept {
    if (pos0 + rows <= idx::kDenseRows) return MlaPhase::dense;
    return pos0 < idx::kDenseRows ? MlaPhase::split : MlaPhase::sparse;
}

[[nodiscard]] constexpr StepPlan plan_step(const StepInput& in) noexcept {
    StepPlan plan;
    const auto decline = [&](Decline why) {
        plan.decline = why;
        return plan;
    };
    if (!in.enabled) return decline(Decline::disabled);
    if (in.clock) return decline(Decline::clock);
    if (in.probe) return decline(Decline::probe);
    if (in.debug) return decline(Decline::debug);
    if (in.taps && in.host_taps) return decline(Decline::host_taps);
    if (in.taps && !in.taps_checkpoint) return decline(Decline::taps_state);
    if (in.groups.empty()) return decline(Decline::prompt);
    if (in.groups.size() > kMaxGroups) return decline(Decline::groups);
    const bool pools = pools_in(in.first_layer, in.last_layer), mla = mla_in(in.first_layer, in.last_layer);
    auto& key = plan.key;
    key.first_layer = in.first_layer;
    key.last_layer = in.last_layer;
    key.separate_ffn = in.separate_ffn;
    key.taps = in.taps;
    key.epoch = in.epoch;
    key.groups = static_cast<std::uint32_t>(in.groups.size());
    for (std::size_t i = 0; i < in.groups.size(); ++i) {
        const auto& g = in.groups[i];
        if (g.rows == 0U || g.rows > in.max_group_rows) return decline(Decline::prompt);
        key.rows += g.rows;
        key.shapes[i] = {g.rows, pools && closes_pool(g.pos0, g.rows), mla ? mla_phase(g.pos0, g.rows) : MlaPhase::dense};
    }
    return plan;
}

}  // namespace strix::ernie::device::graph
