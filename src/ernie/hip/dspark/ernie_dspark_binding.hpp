#pragma once
// ERNIE DSpark on rank 1, in the one DSpark home (src/dspark_common): the follower hooks of the pair protocol bound to the
// shared strix/spec/dspark_block_forward.hpp. The taps STAY ON THE DEVICE: the observer of the target forward writes the
// BF16 stream mean of each tap layer into the drafter's position slots (one kernel per tap layer, no download, no fence);
// a commit only moves the frontier; the projection into the draft rings runs at the next proposal, so a decode on another
// arm pays the tap kernels only. The observer detaches when DSpark cannot draft any more (past its ring positions) or
// when the lead retires the arm (set_live(false): the frontier is then stale and the arm stays off for the request).
// draft_lanes (lane_pass, the served drafted rounds): the proposals of several lanes of one round in shared block passes
// (lane_hook, strix/ernie/dspark_lanes.hpp over DsparkDevice::run_lanes / select_lanes); every lane keeps its own
// frontier, rings and Markov chain, and its proposals are the one-lane proposals (the device's row sweeps keep a row's
// bits independent of the pass). STRIX_ERNIE_DSPARK_LANES=0 (resolved by the service) restores one pass per lane.
#include "ernie/hip/dspark/ernie_dspark_device.hpp"
#include "ernie/hip/rank_device.hpp"
#include "strix/env_flags.hpp"
#include "strix/ernie/dspark_lanes.hpp"
#include "strix/spec/dspark/dspark_block_forward.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace strix::ernie::device {

// The rank that owns the model taps and the DSpark weights: rank 1 of the layer cut (HipRank; rank 0 supplies an anchor
// embedding), or rank 0 of the tensor-parallel pair (TpRank with the whole head; every tap layer runs on both ranks).
// Rank: head() (nullptr = no drafter here), weights(), stream(), observe_draft(RankForward::Observer).
template <class Rank>
class RankDsparkBinding {
    static constexpr auto kPositions = model::narrow<unsigned>(draft_data::drafter::policy::context_positions);
    static constexpr auto kWindow = model::narrow<unsigned>(draft_data::attention::sliding_window);

public:
    using Binding = spec::dspark::BlockForwardBinding<DsparkDevice>;

    // lane_pass: the device takes the blocks of up to `slots` lanes in one pass (lane_hook); false keeps the one-lane
    // buffers and lane_hook() empty.
    RankDsparkBinding(Rank& rank, std::string_view mode, unsigned slots = 1U, bool lane_pass = false) : rank_(rank) {
        if (rank.head() == nullptr || (mode != "auto" && mode != dspark_declaration.id)) return;
        const auto& missing = rank.weights().inventory().missing_known;
        if (!rank.weights().has(std::string(dspark_declaration.tensors) + "feature_projection.weight") ||
            std::ranges::any_of(missing, [](std::string_view name) {
                return name.starts_with(dspark_declaration.tensors) && name != dspark_declaration.confidence;
            })) {
            std::fprintf(stderr, "ernie draft dspark unavailable: incomplete checkpoint tensors\n");
            return;
        }
        noise_.resize(kHidden);
        device_ = std::make_unique<DsparkDevice>(rank.weights(), [this](std::uint32_t id, std::span<float> out) {
            const auto row = id == dspark_declaration.noise_token ? std::span<const float>(noise_) : embedding_;
            std::ranges::copy(row, out.begin());
        }, kPositions, dspark_declaration.noise_token, rank.stream(), slots, lane_pass ? slots : 1U);
        lanes_.reserve(slots);
        for (unsigned lane = 0; lane < slots; ++lane)
            lanes_.emplace_back(*device_);
        check(hipStreamSynchronize(rank.stream()), "draft load sync");
    }
    ~RankDsparkBinding() {
        clear_observer();
    }

    pair::FollowerDraft hooks(unsigned lane = 0U) {
        if (lane >= lanes_.size()) return {};
        return {
            [this, lane](std::uint32_t prompt) {
                auto& state = lanes_[lane];
                state.first = prompt > kWindow ? prompt - kWindow : 0U;
                state.binding.reset(state.first);
                state.write = 0;
                state.live = prompt != 0U && state.binding.can_draft(prompt);
                if (state.live) attach();
                else detach(lane);
                return state.live;
            },
            [this, lane](std::uint32_t position, std::uint32_t keep) {
                auto& state = lanes_[lane];
                if (!state.live) return;
                // Tap writes are tentative until keep. A discarded window must
                // overwrite the very same rows on the next verify.
                if (keep == 0U) {
                    state.write = position;
                    return;
                }
                if (!state.binding.can_draft(std::uint64_t{position} + keep)) {
                    detach(lane);
                    return;
                }
                const auto end = position + keep, from = std::max(position, state.binding.committed_rows());
                if (end > from) state.binding.committed(end - from, from);
                // Project the pending rows before a later window can overwrite their tap slots.
                if (state.binding.pending_rows() >= DsparkDevice::kTapRing / 2U) {
                    device_->select_slot(lane);
                    state.binding.flush();
                }
                state.write = end;
            },
            [this, lane](std::span<const float> embedding, std::uint32_t anchor, std::uint32_t position,
                         std::span<std::uint32_t> ids) {
                auto& state = lanes_[lane];
                if (!state.live) throw std::logic_error("ernie draft: proposal after the drafter was retired");
                device_->select_slot(lane);
                embedding_ = embedding.first(kHidden);
                if (embedding.size() == 2U * kHidden) std::ranges::copy(embedding.last(kHidden), noise_.begin());
                spec::ParallelBlockDrafter drafter(dspark_block_policy, state.binding);
                drafter.start(anchor, position);
                std::vector<std::uint32_t> proposals;
                drafter.draft({}, static_cast<std::uint32_t>(ids.size()), proposals);
                if (proposals.size() != ids.size()) throw std::logic_error("ernie draft: wrong proposal width");
                std::ranges::copy(proposals, ids.begin());
                embedding_ = {};
            },
            [this, lane](bool live) { if (!live) detach(lane); },
            // A lane resumed at `base` (pair prefix reuse): the forward revisits only rows [base, prompt). The drafter
            // reads the last kWindow rows' taps, so it starts when they all lie in the suffix; else it stays off.
            [this, lane](std::uint32_t prompt, std::uint32_t base) {
                auto& state = lanes_[lane];
                state.first = prompt > kWindow ? prompt - kWindow : 0U;
                state.binding.reset(state.first);
                state.write = base;  // the taps of the suffix rows land at their absolute positions (write_taps)
                state.live = prompt != 0U && base <= state.first && state.binding.can_draft(prompt);
                if (state.live) attach();
                else detach(lane);
                return state.live;
            },
        };
    }

    std::vector<pair::FollowerDraft> slot_hooks() {
        std::vector<pair::FollowerDraft> drafts;
        drafts.reserve(lanes_.size());
        for (unsigned i = 0; i < lanes_.size(); ++i) drafts.push_back(hooks(i));
        return drafts;
    }

    // The proposals of several lanes of one round in shared block passes (empty: no drafter, one slot, or one lane per
    // pass). Each entry is what hooks(lane).propose receives; the anchor rows replace the per-lane embedding swap.
    [[nodiscard]] pair::FollowerDraftLanes lane_hook() {
        if (!device_ || lanes_.size() < 2U || device_->pass_lanes() < 2U) return {};
        return [this](std::span<const pair::DraftLane> lanes) { propose_lanes(lanes); };
    }
    void propose_lanes(std::span<const pair::DraftLane> lanes) {
        requests_.clear();
        for (const auto& lane : lanes) {
            if (lane.lane >= lanes_.size()) throw std::logic_error("ernie draft: proposal for a lane without a drafter");
            if (!lanes_[lane.lane].live) throw std::logic_error("ernie draft: proposal after the drafter was retired");
            if (lane.embedding.size() != kHidden && lane.embedding.size() != 2U * kHidden)
                throw std::logic_error("ernie draft: anchor embedding width");
            if (lane.embedding.size() == 2U * kHidden) std::ranges::copy(lane.embedding.last(kHidden), noise_.begin());
            requests_.push_back({lane.lane, lane.anchor, lane.position, lane.embedding.first(kHidden), lane.ids});
        }
        dspark_lanes::forward_lanes(*device_, dspark_block_policy, std::span<const dspark_lanes::LaneRequest>(requests_),
                                    [this](unsigned slot) -> Binding& { return lanes_[slot].binding; }, lane_scratch_);
    }

private:
    struct Lane {
        explicit Lane(DsparkDevice& device) : binding(device, dspark_block_policy, kPositions) {}
        Binding binding;
        unsigned write = 0, first = 0;
        bool live = false;
    };

    void write_taps(unsigned lane, unsigned layer, const float* block, unsigned rows) {
        auto& state = lanes_[lane];
        if (!state.live || std::uint64_t{state.write} + rows > kPositions) return;
        const auto tap = std::ranges::find(dspark_taps, static_cast<std::int32_t>(layer));
        if (tap == dspark_taps.end()) return;
        const unsigned skip = state.first > state.write ? std::min(rows, state.first - state.write) : 0U;
        const auto index = static_cast<unsigned>(tap - dspark_taps.begin());
        if (skip < rows && host_taps_) {
            const unsigned n = rows - skip;
            streams_.resize(std::size_t{n} * kFlat);
            host_.resize(std::size_t{n} * kHidden);
            check(hipMemcpyAsync(streams_.data(), block + std::size_t{skip} * kFlat, streams_.size() * sizeof(float),
                                 hipMemcpyDeviceToHost, rank_.stream()), "draft tap download");
            check(hipStreamSynchronize(rank_.stream()), "draft tap sync");
            for (unsigned r = 0; r < n; ++r)
                spec::dspark::tap_mean_bf16(std::span<const float>(streams_).subspan(std::size_t{r} * kFlat, kFlat),
                                            kStreams, std::span<float>(host_).subspan(std::size_t{r} * kHidden, kHidden));
            device_->upload_taps(index, host_, n, state.write + skip, lane);
        } else if (skip < rows) {
            device_->write_taps(index, block + std::size_t{skip} * kFlat, rows - skip, state.write + skip, lane);
        }
        if (layer == static_cast<unsigned>(dspark_taps.back())) state.write += rows;
    }
    // The tap cursors around a recorded rank step (HipRank step graphs): a refused capture ran write_taps on the host
    // only, so its eager rerun must start from the same cursors.
    void save_cursors() {
        saved_writes_.resize(lanes_.size());
        for (std::size_t i = 0; i < lanes_.size(); ++i) saved_writes_[i] = lanes_[i].write;
    }
    void restore_cursors() {
        if (saved_writes_.size() != lanes_.size()) return;
        for (std::size_t i = 0; i < lanes_.size(); ++i) lanes_[i].write = saved_writes_[i];
    }
    void attach() {
        if (observing_) return;
        if constexpr (requires { rank_.checkpoint_drafts(RankForward::DraftCheckpoint{}); })
            rank_.checkpoint_drafts({[this] { save_cursors(); }, [this] { restore_cursors(); }});
        if constexpr (requires { rank_.observe_slot_drafts(RankForward::SlotObserver{}); }) {
            if (lanes_.size() > 1U) {
                rank_.observe_slot_drafts([this](unsigned lane, unsigned layer, const float*, const float* block,
                                                 unsigned rows) { write_taps(lane, layer, block, rows); });
                observing_ = true;
                return;
            }
        }
        rank_.observe_draft([this](unsigned layer, const float*, const float* block, unsigned rows) {
            write_taps(0U, layer, block, rows);
        });
        observing_ = true;
    }
    void clear_observer() {
        if (!observing_) return;
        if constexpr (requires { rank_.checkpoint_drafts(RankForward::DraftCheckpoint{}); })
            rank_.checkpoint_drafts({});
        if constexpr (requires { rank_.observe_slot_drafts(RankForward::SlotObserver{}); })
            rank_.observe_slot_drafts({});
        rank_.observe_draft({});
        observing_ = false;
    }
    void detach(unsigned lane) {
        lanes_[lane].live = false;
        if (std::ranges::none_of(lanes_, &Lane::live)) clear_observer();
    }

    Rank& rank_;
    std::unique_ptr<DsparkDevice> device_;
    std::vector<Lane> lanes_;
    bool observing_ = false;
    std::span<const float> embedding_;
    std::vector<float> noise_, streams_, host_;
    std::vector<unsigned> saved_writes_;  // save_cursors()
    std::vector<dspark_lanes::LaneRequest> requests_;
    dspark_lanes::Scratch lane_scratch_;
    bool host_taps_ = ::strix::envcfg::flag("STRIX_ERNIE_DSPARK_HOST_TAPS", false);
};
using DsparkBinding = RankDsparkBinding<HipRank>;

}  // namespace strix::ernie::device
