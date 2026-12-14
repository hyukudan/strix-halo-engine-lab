#pragma once

// ERNIE DSpark over several lanes in one drafter pass (draft_lanes): the lane form of the shared block binding
// (strix/spec/dspark/dspark_block_forward.hpp, BlockForwardBinding::forward + markov_readout). Each lane keeps its own
// committed frontier, its own draft rings (the device slot of the lane) and its own Markov chain; only the block rows of
// the lanes share the passes of the drafter layers, the head and the Markov bias projection.
//
// Per lane, in request order, exactly what the one-lane proposal does: the anchor must be the lane's committed frontier,
// the block must fit the ring positions, the pending context rows are projected into the lane's rings (flush), the block
// ids are [anchor, fill...]. Then up to Device::pass_lanes() lanes run one block pass (run_lanes), and the Markov
// readout reads row j of every lane that still wants a proposal in ONE select_lanes call, prev = that lane's pick of
// row j - 1 (the anchor for the first row). A lane's proposals are therefore the one-lane proposals whenever every
// operator of the pass keeps a row's bits independent of the other rows (the EXACT row sweeps the device binds; the
// caller admits the lane form only there). Exactness of the served ids never depends on it: the target verifies every
// proposed row and emits its own greedy picks.
//
// A Device supplies:
//   unsigned pass_lanes() const;                                   // lanes one run_lanes call takes (>= 1)
//   void select_slot(unsigned slot);                               // the lane whose rings append_context writes
//   void append_context(unsigned first, unsigned rows);            // (through the lane's BlockForwardBinding::flush)
//   void run_lanes(std::span<const LaneBlock> lanes);              // one block pass over the lanes' rows
//   void select_lanes(std::span<const unsigned> blocks, unsigned row, std::span<const std::uint32_t> prev,
//                     std::span<std::uint32_t> out);               // Markov readout of row `row` of those blocks
// and optionally the whole readout of a pass in one call (the device candidate chain, DsparkDevice::chain_lanes):
//   bool chain_lanes(std::span<const unsigned> blocks, std::span<const unsigned> rows, std::span<const unsigned> depth,
//                    std::span<const std::uint32_t> anchors, std::span<std::uint32_t> out, std::span<std::uint8_t> admitted);
// false: nothing ran (every lane is read row by row); admitted[i] = 0: lane i alone is read row by row (select_lanes
// over the same pass), so a refused chain gives that lane the full readout's proposals.

#include "strix/spec/block/block_parallel.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::ernie::dspark_lanes {

// One lane of a run_lanes pass.
struct LaneBlock {
    unsigned slot = 0;                    // the device slot (draft rings) of the lane
    std::span<const std::uint32_t> ids;   // the block input ids: [anchor, fill...] (policy.block rows)
    unsigned anchor_position = 0;         // target position of the anchor row (= the lane's committed rows)
    std::span<const float> anchor_row;    // the anchor's embedding row (empty: the device's own embedder)
};

// One lane of a proposal round.
struct LaneRequest {
    unsigned slot = 0;
    std::uint32_t anchor = 0;             // last emitted token
    unsigned position = 0;                // its target position (must be the lane's committed frontier)
    std::span<const float> anchor_row;
    std::span<std::uint32_t> ids;         // out: ids.size() proposals (0 = nothing to draft for this lane)
};

// Reusable host buffers of forward_lanes (no allocation once warm).
struct Scratch {
    std::vector<std::uint32_t> ids, row, chain, prev, picks;
    std::vector<LaneBlock> blocks;
    std::vector<unsigned> order, live;
    // chain_lanes of one pass: the lanes' blocks, depths, anchors, the proposal rows, the picks and the admissions.
    std::vector<unsigned> chain_blocks, chain_depth, chain_rows;
    std::vector<std::uint32_t> chain_anchor, chain_out;
    std::vector<std::uint8_t> chain_ok;
};

// The device reads a whole pass's Markov readout in one call (chain_lanes).
template <class Device>
concept ChainLanes = requires(Device& d, std::span<const unsigned> u, std::span<const std::uint32_t> a,
                              std::span<std::uint32_t> o, std::span<std::uint8_t> ok) {
    { d.chain_lanes(u, u, u, a, o, ok) } -> std::convertible_to<bool>;
};

// The number of block passes forward_lanes runs for `lanes` drafting lanes at `pass_lanes` lanes per pass.
[[nodiscard]] constexpr std::size_t passes(std::size_t lanes, unsigned pass_lanes) noexcept {
    return pass_lanes == 0U ? 0U : (lanes + pass_lanes - 1U) / pass_lanes;
}

// BindingFor: unsigned slot -> the lane's BlockForwardBinding<Device>& (committed_rows, can_draft, flush).
template <class Device, class BindingFor>
void forward_lanes(Device& device, const spec::BlockPolicy& policy, std::span<const LaneRequest> lanes,
                   BindingFor&& binding_for, Scratch& scratch) {
    const auto block = policy.block;
    const auto max_k = spec::max_drafts(policy, 0U);
    scratch.order.clear();
    for (unsigned i = 0; i < lanes.size(); ++i) {
        const auto& lane = lanes[i];
        for (unsigned j = 0; j < i; ++j)
            if (lanes[j].slot == lane.slot) throw std::invalid_argument("dspark lanes: one request per slot");
        if (lane.ids.empty()) continue;  // the one-lane draft of k = 0 runs no pass either
        if (lane.ids.size() > max_k) throw std::logic_error("ernie draft: wrong proposal width");
        const auto& binding = binding_for(lane.slot);
        if (lane.position != binding.committed_rows())
            throw std::logic_error("dspark: anchor is not the committed frontier");
        if (!binding.can_draft(lane.position)) throw std::logic_error("dspark: block past the ring positions");
        scratch.order.push_back(i);
    }
    if (scratch.order.empty()) return;
    // The lane's pending context rows into its own rings, before any block pass reads them.
    for (const auto i : scratch.order) {
        device.select_slot(lanes[i].slot);
        binding_for(lanes[i].slot).flush();
    }
    const unsigned per_pass = std::max(device.pass_lanes(), 1U);
    scratch.ids.assign(scratch.order.size() * std::size_t{block}, 0U);
    for (std::size_t n = 0; n < scratch.order.size(); ++n) {
        const auto& lane = lanes[scratch.order[n]];
        spec::block_ids(policy, lane.anchor, {}, static_cast<std::uint32_t>(lane.ids.size()), scratch.row);
        if (scratch.row.size() != block) throw std::logic_error("dspark lanes: block rows");
        std::ranges::copy(scratch.row, scratch.ids.begin() + static_cast<std::ptrdiff_t>(n * block));
    }
    for (std::size_t first = 0; first < scratch.order.size(); first += per_pass) {
        const auto count = std::min<std::size_t>(per_pass, scratch.order.size() - first);
        scratch.blocks.clear();
        std::uint32_t depth = 0;
        for (std::size_t b = 0; b < count; ++b) {
            const auto& lane = lanes[scratch.order[first + b]];
            scratch.blocks.push_back({lane.slot, std::span<const std::uint32_t>(scratch.ids).subspan((first + b) * block, block),
                                      lane.position, lane.anchor_row});
            depth = std::max(depth, static_cast<std::uint32_t>(lane.ids.size()));
        }
        device.run_lanes(std::span<const LaneBlock>(scratch.blocks));
        // The whole readout of the pass on the device when the device offers it: an admitted lane's ids are final.
        scratch.chain_ok.assign(count, 0U);
        if constexpr (ChainLanes<Device>) {
            scratch.chain_blocks.clear();
            scratch.chain_depth.clear();
            scratch.chain_anchor.clear();
            scratch.chain_rows.clear();
            for (unsigned b = 0; b < count; ++b) {
                const auto& lane = lanes[scratch.order[first + b]];
                scratch.chain_blocks.push_back(b);
                scratch.chain_depth.push_back(static_cast<unsigned>(lane.ids.size()));
                scratch.chain_anchor.push_back(lane.anchor);
            }
            for (std::uint32_t j = 0; j < depth; ++j) scratch.chain_rows.push_back(spec::proposal_row(policy, j));
            std::size_t total = 0;
            for (const auto d : scratch.chain_depth) total += d;
            scratch.chain_out.assign(total, 0U);
            if (device.chain_lanes(std::span<const unsigned>(scratch.chain_blocks), std::span<const unsigned>(scratch.chain_rows),
                                   std::span<const unsigned>(scratch.chain_depth),
                                   std::span<const std::uint32_t>(scratch.chain_anchor), std::span<std::uint32_t>(scratch.chain_out),
                                   std::span<std::uint8_t>(scratch.chain_ok))) {
                std::size_t at = 0;
                for (unsigned b = 0; b < count; ++b) {
                    const auto& lane = lanes[scratch.order[first + b]];
                    if (scratch.chain_ok[b] != 0U)
                        std::copy_n(scratch.chain_out.begin() + static_cast<std::ptrdiff_t>(at), lane.ids.size(), lane.ids.begin());
                    at += lane.ids.size();
                }
            } else {
                scratch.chain_ok.assign(count, 0U);
            }
        }
        // Markov readout, row by row across the pass: lane b reads proposal_row(j) with prev = its own pick of j - 1.
        scratch.chain.resize(count);  // the last pick of each lane of the pass (the anchor before row 0)
        for (std::size_t b = 0; b < count; ++b) scratch.chain[b] = lanes[scratch.order[first + b]].anchor;
        for (std::uint32_t j = 0; j < depth; ++j) {
            scratch.live.clear();
            scratch.prev.clear();
            for (unsigned b = 0; b < count; ++b) {
                if (scratch.chain_ok[b] != 0U) continue;  // read by the device chain
                if (lanes[scratch.order[first + b]].ids.size() <= j) continue;
                scratch.live.push_back(b);
                scratch.prev.push_back(scratch.chain[b]);
            }
            if (scratch.live.empty()) break;  // every remaining lane was read by the device chain (rows only shrink)
            scratch.picks.assign(scratch.live.size(), 0U);
            device.select_lanes(std::span<const unsigned>(scratch.live), spec::proposal_row(policy, j),
                                std::span<const std::uint32_t>(scratch.prev), std::span<std::uint32_t>(scratch.picks));
            for (std::size_t m = 0; m < scratch.live.size(); ++m) {
                const auto b = scratch.live[m];
                lanes[scratch.order[first + b]].ids[j] = scratch.picks[m];
                scratch.chain[b] = scratch.picks[m];
            }
        }
    }
}

}  // namespace strix::ernie::dspark_lanes
