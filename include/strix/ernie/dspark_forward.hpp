#pragma once

// ERNIE 5.5 Flash Preview DSpark drafter: the backend-neutral binding of the shared block-draft trait. The model data is
// ernie/draft.hpp (dspark_declaration, dspark_block_policy); the propose / verify / accept loop is the shared
// spec::ParallelBlockDrafter + spec::BlockDrafter + spec::BlockSpeculator. This header holds only what is neither:
//   - the target taps (a_j = B(mean of the four streams) after layers 40/41/42, concatenated per committed row),
//   - the committed-context bookkeeping (a row enters the draft rings once the verify committed it, in position order),
//   - the block pass order (anchor + noise rows, one pass, Markov readout row by row, prev = the previous pick).
// A Device supplies the arithmetic (see ernie/hip/dspark_device.hpp):
//   void append_context(std::span<const float> taps, unsigned rows, unsigned first_position);  // taps [rows][3][4096]
//   void run_block(std::span<const std::uint32_t> ids, unsigned anchor_position);             // one pass over the block
//   std::uint32_t select(unsigned row, std::uint32_t prev);   // Markov bias of prev + base logits of `row`, MultiMax, pick
// Exactness never depends on any of it: the target verifies every proposed row and emits only its own greedy picks.

#include "strix/spec/block_parallel.hpp"
#include "strix/spec/greedy_prefix.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::ernie::dspark {

inline constexpr unsigned kHidden = 4096U, kStreams = 4U, kTaps = 3U, kTapWidth = kTaps * kHidden;

// a_j for one row: the four streams of the post-FFN residual, summed in stream order in FP32, divided by 4, BF16.
inline void tap_mean_bf16(std::span<const float> streams, std::span<float> out) {
    if (streams.size() != std::size_t{kStreams} * kHidden || out.size() != kHidden)
        throw std::invalid_argument("dspark tap: row shape");
    for (unsigned i = 0; i < kHidden; ++i) {
        float sum = streams[i];
        for (unsigned s = 1; s < kStreams; ++s) sum += streams[std::size_t{s} * kHidden + i];
        out[i] = weight::scalar_float::bf16_round(sum / 4.0F);
    }
}

// The shared decision of a verify: the longest prefix of the proposals equal to the target's greedy picks (picks[i] is the
// target's token after verify row i; row 0 is the anchor), then the first nonmatching pick (or the bonus pick).
inline std::vector<std::uint32_t> emitted_after_verify(std::span<const std::uint32_t> proposals,
                                                       std::span<const std::uint32_t> picks) {
    if (picks.size() != proposals.size() + 1U) throw std::invalid_argument("dspark verify: picks per row");
    const auto accepted = spec::greedy_matching_prefix(proposals, picks);
    std::vector<std::uint32_t> out(proposals.begin(), proposals.begin() + static_cast<std::ptrdiff_t>(accepted));
    out.push_back(picks[accepted]);
    return out;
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
class BlockForwardBinding final : public spec::BlockForward {
public:
    BlockForwardBinding(Device& device, const spec::BlockPolicy& policy, unsigned positions)
        : device_(device), policy_(policy), positions_(positions) {}

    // The target committed rows [first_position, first_position + rows): taps [rows][3][4096] (a_0 | a_1 | a_2 per row).
    // Rows must follow the already committed ones; they reach the draft rings at the next pass.
    void committed(std::span<const float> taps, unsigned rows, unsigned first_position) {
        if (taps.size() != std::size_t{rows} * kTapWidth) throw std::invalid_argument("dspark committed: tap shape");
        if (first_position != committed_ + pending_rows_) throw std::logic_error("dspark committed: rows out of order");
        pending_.insert(pending_.end(), taps.begin(), taps.end());
        pending_rows_ += rows;
    }
    void reset() {
        pending_.clear();
        pending_rows_ = 0;
        committed_ = 0;
    }
    [[nodiscard]] unsigned committed_rows() const { return committed_ + pending_rows_; }
    // A pass needs its context and block rows inside the ring positions the device holds.
    [[nodiscard]] bool can_draft(std::uint64_t anchor_position) const { return anchor_position + policy_.block <= positions_; }

    void forward(const spec::BlockRequest& req, std::vector<std::uint32_t>& proposals,
                 std::vector<float>& confidence) override {
        confidence.clear();
        if (req.anchor_pos != committed_ + pending_rows_) throw std::logic_error("dspark: anchor is not the committed frontier");
        if (!can_draft(req.anchor_pos)) throw std::logic_error("dspark: block past the ring positions");
        if (pending_rows_ != 0U) {
            device_.append_context(pending_, pending_rows_, committed_);
            committed_ += pending_rows_;
            pending_.clear();
            pending_rows_ = 0;
        }
        device_.run_block(req.ids, static_cast<unsigned>(req.anchor_pos));
        rows_.clear();
        for (std::uint32_t j = 0; j < req.k; ++j) rows_.push_back(spec::proposal_row(policy_, j));
        markov_readout(req.ids[0], rows_, [&](unsigned row, std::uint32_t prev) { return device_.select(row, prev); },
                       proposals);
    }
    void accept(std::span<const std::uint32_t>) override {}  // the rings follow committed(), not the emitted ids

private:
    Device& device_;
    spec::BlockPolicy policy_;
    unsigned positions_;
    std::vector<float> pending_;
    unsigned pending_rows_ = 0, committed_ = 0;
    std::vector<unsigned> rows_;
};

// The controller binding: ParallelBlockDrafter (k steps cost one pass) behind a guard that declines a block past the ring
// positions (the caller then verifies a plain row), the ChainDrafter the shared BlockDrafter prices and calls.
template <class Device>
class GuardedChain final : public spec::ChainDrafter {
public:
    GuardedChain(const spec::BlockPolicy& policy, BlockForwardBinding<Device>& binding)
        : binding_(binding), controller_(policy, binding) {}
    void start(std::uint32_t anchor, std::uint64_t anchor_position) { controller_.start(anchor, anchor_position); }
    void draft(std::span<const std::uint32_t> prefix, std::uint32_t k, std::vector<std::uint32_t>& out) override {
        if (!binding_.can_draft(controller_.anchor_pos())) {
            out.clear();
            return;
        }
        controller_.draft(prefix, k, out);
    }
    void accept(std::span<const std::uint32_t> emitted) override { controller_.accept(emitted); }
    [[nodiscard]] std::uint64_t passes() const { return controller_.passes(); }

private:
    BlockForwardBinding<Device>& binding_;
    spec::ParallelBlockDrafter controller_;
};

}  // namespace strix::ernie::dspark
