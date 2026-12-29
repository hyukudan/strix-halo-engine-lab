#pragma once
// DS41 prefill, opt-in schedule STRIX_DS41_PREFILL_INDEX_SEGMENTS: the indexer of a chunk's windows in segment launches.
//
// The prefill walks a chunk's windows (PrefillOptions::window_rows rows each, 8 by default). Window j of the chunk takes
// the scratch of lane j % lanes (index scores, quantised queries, select keys) and, per window, launches on that lane's
// stream: the query preparation, the scores, the selection (one launch, or slices and a merge), or the direct selection
// when every position is selected. The decode batch step already runs the same work of several requests in one launch
// per kernel (attn::hip::enqueue_*_segments: the per-call view, checks and grid of every segment, each block running the
// call's own body).
//
// With the schedule on, consecutive windows are taken in groups of at most min(lanes, kMaxGroupWindows): the windows of
// a group have different lanes, so each keeps the scratch it has today and no two segments of a launch share scratch
// rows. A group is one launch per kernel instead of one per window. Every group of the chunk goes to ONE stream in
// window order (two groups reuse the same scratch, so they must not overlap), and the lanes wait for the last group
// before their attention launches read the index lists. That changes which launches overlap, which is why the schedule
// is opt-in until a device comparison; the views, kernels bodies and per-block work are the per-window calls', so the
// index lists are the same bits.
//
// Scalar and BF16 scores use separate launches. Each BF16 segment retains its own split and row groups.
#include <cstdint>

namespace strix::ds41::index_segments {

// The audit's bound: the four lane scratches of the default prefill (PrefillOptions::attention_lanes = 4), and half of
// attn::hip::kMaxSegments.
inline constexpr std::uint32_t kMaxGroupWindows = 4U;

// What a window's indexer step launches (the per-window dispatch, unchanged by the grouping).
enum class Kind : std::uint8_t {
    empty,   // no compressed entry yet: the counts are zeroed
    direct,  // every position is selected (count <= top-k with STRIX_DS41_IDX_DIRECT): no scores
    scored,  // query preparation, scores, selection
};

[[nodiscard]] constexpr Kind kind_of(std::uint32_t count, std::uint32_t topk, bool index_direct) noexcept {
    if (count == 0U) return Kind::empty;
    return count <= topk && index_direct ? Kind::direct : Kind::scored;
}

// Windows per group (1: every window alone, i.e. nothing to group).
[[nodiscard]] constexpr std::uint32_t group_windows(std::uint32_t lanes) noexcept {
    return lanes < kMaxGroupWindows ? lanes : kMaxGroupWindows;
}

[[nodiscard]] constexpr bool admitted(bool lever, std::uint32_t lanes) noexcept {
    return lever && group_windows(lanes) >= 2U;
}

struct ScoreGrid { unsigned split, groups; };

template <unsigned Keys, unsigned Waves, class Split>
[[nodiscard]] constexpr ScoreGrid wmma_grid(unsigned count, unsigned rows, Split split) {
    if (!count || !rows) return {0U, 0U};
    return {split(1U + (count - 1U) / Keys), 1U + (rows - 1U) / Waves};
}

// The scratch lane of chunk window j (the per-window rule, kept).
[[nodiscard]] constexpr std::uint32_t lane_of(std::uint64_t window, std::uint32_t lanes) noexcept {
    return static_cast<std::uint32_t>(window % lanes);
}

// Window j closes its group: the group is full, or j is the chunk's last window. `first` is the chunk's first window.
[[nodiscard]] constexpr bool closes_group(std::uint64_t window, std::uint64_t first, std::uint64_t end, std::uint32_t lanes) noexcept {
    return window + 1U == end || (window - first + 1U) % group_windows(lanes) == 0U;
}

}  // namespace strix::ds41::index_segments
