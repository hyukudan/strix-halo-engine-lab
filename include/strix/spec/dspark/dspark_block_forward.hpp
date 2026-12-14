#pragma once

// DSpark block drafter, backend-neutral binding of the shared block-draft trait (spec::BlockForward), for every engine
// whose DSpark reads post-layer target taps (ERNIE today; the model data is the engine's spec declaration, e.g.
// strix/ernie/draft.hpp). The propose / verify / accept loop is the shared spec::ParallelBlockDrafter + BlockDrafter +
// BlockSpeculator. This header holds only:
//   - the tap reference (a_j = BF16(mean of the S streams of the residual after a tap layer), summed in stream order in
//     FP32): the CPU contract of the device tap kernel (src/dspark_common/tap_mean_device.hpp);
//   - the committed-context frontier: taps STAY ON THE DEVICE, written per verified row at its position slot; a row
//     enters the draft rings only at the next pass (deferred: a decode on another arm pays the tap mean, never the
//     projection), in position order;
//   - the block pass order (anchor + fill rows, one pass, Markov readout row by row, prev = the previous pick).
// A Device supplies the arithmetic:
//   void append_context(unsigned first_position, unsigned rows);   // project its tap slots [first, first+rows) into the rings
//   void run_block(std::span<const std::uint32_t> ids, unsigned anchor_position);   // one pass over the block
//   std::uint32_t select(unsigned row, std::uint32_t prev);   // Markov bias of prev + base logits of `row`, device argmax
// and optionally the whole readout on the device (a candidate chain, e.g. ERNIE STRIX_ERNIE_DSPARK_MARKOV_CAND):
//   bool markov_chain(std::uint32_t anchor, std::span<const unsigned> rows, std::vector<std::uint32_t>& out);
// (false: not run or refused; the rows are then read one by one with select, the incumbent readout).
// Exactness never depends on any of it: the target verifies every proposed row and emits only its own greedy picks.

#include "strix/spec/block/block_parallel.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::spec::dspark {

// a_j for one row: the S streams of the residual [S][hidden], summed in stream order in FP32, divided by S, BF16.
inline void tap_mean_bf16(std::span<const float> streams, unsigned stream_count, std::span<float> out) {
    const std::size_t hidden = out.size();
    if (stream_count == 0U || streams.size() != std::size_t{stream_count} * hidden)
        throw std::invalid_argument("dspark tap: row shape");
    for (std::size_t i = 0; i < hidden; ++i) {
        float sum = streams[i];
        for (unsigned s = 1; s < stream_count; ++s) sum += streams[std::size_t{s} * hidden + i];
        out[i] = weight::scalar_float::bf16_round(sum / static_cast<float>(stream_count));
    }
}

// The Markov readout order of the contract: row j is read after row j-1 chose; prev starts as the anchor.
template <class Select>
inline void markov_readout(std::uint32_t anchor, std::span<const unsigned> rows, Select&& select,
                           std::vector<std::uint32_t>& out) {
    out.clear();
    std::uint32_t prev = anchor;
    for (const unsigned row : rows) {
        prev = select(row, prev);
        out.push_back(prev);
    }
}

template <class Device>
class BlockForwardBinding final : public BlockForward {
public:
    BlockForwardBinding(Device& device, const BlockPolicy& policy, unsigned positions)
        : device_(device), policy_(policy), positions_(positions) {}

    // The target committed rows [first_position, first_position + rows); their taps are already in the device's
    // position slots. Rows must follow the committed ones; they reach the draft rings at the next pass.
    void committed(unsigned rows, unsigned first_position) {
        if (first_position != committed_ + pending_rows_) throw std::logic_error("dspark committed: rows out of order");
        if (std::uint64_t{first_position} + rows > positions_) throw std::logic_error("dspark committed: past the tap slots");
        pending_rows_ += rows;
    }
    // A new request whose drafter context starts at first_position (rows before it are never attended: e.g. a prompt
    // longer than the drafter's sliding window).
    void reset(unsigned first_position = 0) {
        pending_rows_ = 0;
        committed_ = first_position;
    }
    // Project the pending rows now (a bounded tap store: the adapter calls it before its slots could be reused).
    void flush() {
        if (pending_rows_ == 0U) return;
        device_.append_context(committed_, pending_rows_);
        committed_ += pending_rows_;
        pending_rows_ = 0;
    }
    [[nodiscard]] unsigned committed_rows() const { return committed_ + pending_rows_; }
    [[nodiscard]] unsigned pending_rows() const { return pending_rows_; }
    // A pass needs its context and block rows inside the ring positions the device holds.
    [[nodiscard]] bool can_draft(std::uint64_t anchor_position) const { return anchor_position + policy_.block <= positions_; }

    void forward(const BlockRequest& req, std::vector<std::uint32_t>& proposals, std::vector<float>& confidence) override {
        confidence.clear();
        if (req.anchor_pos != committed_ + pending_rows_) throw std::logic_error("dspark: anchor is not the committed frontier");
        if (!can_draft(req.anchor_pos)) throw std::logic_error("dspark: block past the ring positions");
        flush();
        device_.run_block(req.ids, static_cast<unsigned>(req.anchor_pos));
        rows_.clear();
        for (std::uint32_t j = 0; j < req.k; ++j) rows_.push_back(proposal_row(policy_, j));
        if constexpr (requires(Device& d, std::span<const unsigned> r, std::vector<std::uint32_t>& o) {
                          { d.markov_chain(std::uint32_t{}, r, o) } -> std::convertible_to<bool>;
                      }) {
            if (!rows_.empty() && device_.markov_chain(req.ids[0], rows_, proposals)) return;
        }
        markov_readout(req.ids[0], rows_, [&](unsigned row, std::uint32_t prev) { return device_.select(row, prev); },
                       proposals);
    }
    void accept(std::span<const std::uint32_t>) override {}  // the rings follow committed(), not the emitted ids

private:
    Device& device_;
    BlockPolicy policy_;
    unsigned positions_;
    unsigned pending_rows_ = 0, committed_ = 0;
    std::vector<unsigned> rows_;
};

}  // namespace strix::spec::dspark
