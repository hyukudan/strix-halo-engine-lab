#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

// The decode glue of one prepared GQA visit as ONE grouped launch (backend neutral part: the plan and the data).
//
// enqueue_prepared_gqa runs, after the projections of a one-row decode visit, these dependent stages (every stage
// element-wise or per head, on buffers that are disjoint from each other):
//   key convolution -> key clip          (per KV head: the convolution of a head's channels, then its clip)
//   value convolution -> value RMS       (per KV head)
//   query clip                           (per query head)
//   relative clip -> relative logits     (per query head; the logits image only when the flash does not project them)
//   sinks round                          (per query head)
// Each head chain is independent of every other, so one block per (stage, head) runs the SAME per-element function
// of the separate launch (shared bodies, not copies) in the same order inside its own block: the launches the
// incumbent enqueues for them (kIncumbentLaunches, the image form) become one. A backend opts in with
// decode_glue_admitted() / decode_glue() (src/attn_core/prepared_gqa_glue_hip.hpp for HIP); every other backend keeps
// the stage-by-stage sequence unchanged.
namespace strix::attn_core {

struct PreparedGqaGlueArgs {
    bool full{};                          // full-attention visit: dynamic taps, position scaled clips
    bool relative_image{};                // produce relative_logits (the flash does not project the bias)
    unsigned position{};                  // absolute position of the row
    float* query{};                       // [QueryHeads][HeadWidth], clipped in place
    const std::uint16_t* query_gain{};
    const float* raw_keys{};              // [KvWidth]
    const float* raw_values{};
    const float* dynamic_keys{};          // [KvHeads][ConvTaps], full visits
    const float* dynamic_values{};
    const float* key_convolution{};       // [lag][channel]
    const float* value_convolution{};
    float* key_history{};                 // [ConvTaps - 1][KvWidth]
    float* value_history{};
    float* key{};                         // [KvWidth]
    float* value{};
    float* relative_features{};           // [QueryHeads][RelativeWidth], clipped in place
    const std::uint16_t* relative_gain{};
    const std::uint16_t* relative_bias{}; // [RelativeWidth][RelativeExtent]
    float* relative_logits{};             // [QueryHeads][RelativeExtent] (relative_image)
    float* sinks{};                       // [QueryHeads], rounded in place
    unsigned* failure{};                  // non-null: the checked logits and sinks rounds
    float value_rms_epsilon{};            // the engine's RMS epsilon of the value heads
};

// One block per (role, head); blocks of a role are consecutive in this order.
enum class PreparedGqaGlueRole : unsigned { query_clip, key_chain, value_chain, relative_chain };

struct PreparedGqaGlueRoleBlock {
    PreparedGqaGlueRole role;
    unsigned head;
};

template <class Shape>
struct PreparedGqaGluePlan {
    static constexpr unsigned kThreads = 128U;  // one block: a head's channels (<= 128) and the 128-lane clip tree
    static constexpr unsigned kQueryBlocks = Shape::kQueryHeads;
    static constexpr unsigned kKeyBlocks = Shape::kKvHeads;
    static constexpr unsigned kValueBlocks = Shape::kKvHeads;
    static constexpr unsigned kRelativeBlocks = Shape::kQueryHeads;
    static constexpr unsigned kBlocks = kQueryBlocks + kKeyBlocks + kValueBlocks + kRelativeBlocks;
    // Launches the stage-by-stage sequence makes for the same work in a one-row decode visit that folds its rounds:
    // key conv, value conv, query clip, key clip, value RMS, relative clip, relative logits, sinks round.
    static constexpr unsigned kIncumbentLaunches = 8U;
    static constexpr unsigned kIncumbentLaunchesWithoutImage = 7U;
    static constexpr unsigned kLaunches = 1U;

    static_assert(Shape::kHeadWidth <= kThreads && Shape::kRelativeWidth <= 32U);
    static_assert(Shape::kKvWidth == Shape::kKvHeads * Shape::kHeadWidth);
    static_assert(Shape::kQueryWidth == Shape::kQueryHeads * Shape::kHeadWidth);

    static constexpr PreparedGqaGlueRoleBlock block(unsigned index) {
        if (index < kQueryBlocks) return {PreparedGqaGlueRole::query_clip, index};
        index -= kQueryBlocks;
        if (index < kKeyBlocks) return {PreparedGqaGlueRole::key_chain, index};
        index -= kKeyBlocks;
        if (index < kValueBlocks) return {PreparedGqaGlueRole::value_chain, index};
        return {PreparedGqaGlueRole::relative_chain, index - kValueBlocks};
    }
    static constexpr unsigned launches_saved(bool relative_image) {
        return (relative_image ? kIncumbentLaunches : kIncumbentLaunchesWithoutImage) - kLaunches;
    }
};

}  // namespace strix::attn_core
