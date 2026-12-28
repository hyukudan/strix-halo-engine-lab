#pragma once

#include "core/cohort_greedy_prefix.hpp"
#include "serve/resident_async_decode.hpp"
#include "serve/speculative_graph.hpp"
#include "spec/lane/resident_block_replies.hpp"
#include "strix/serve/async_decode.hpp"
#include "strix/serve/cohort_pass_limits.hpp"
#include "strix/serve/spec_lagged_commit.hpp"
#include "strix/serve/spec_reply_slots.hpp"
#include "strix/exec/step_lanes.hpp"
#include "strix/exec/width_graph_lru.hpp"
#include "strix/serve/forward_graphs.hpp"
#include "strix/serve/speculative_replay.hpp"
#include "strix/spec/round_frontier.hpp"
#include "strix/spec/round_receipt.hpp"
#include "strix/spec/verify/draft_verify_runner.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strix::serve {

// Mapped input is read only before the round's reply event. Captured copies
// target pinned memory and keep the same addresses over the lifetime of a bucket.
template <class T>
class SpeculativeRoundHostBuffer {
public:
    explicit SpeculativeRoundHostBuffer(std::size_t count) : size_(count) {
        void* host{};
        void* mapped{};
#if defined(__HIPCC__)
        device::native::check(hipHostMalloc(&host, count * sizeof(T), hipHostMallocMapped | hipHostMallocCoherent),
                              "allocate round staging");
#else
        device::native::check(cudaHostAlloc(&host, count * sizeof(T), cudaHostAllocMapped), "allocate round staging");
#endif
        host_ = static_cast<T*>(host);
        std::uninitialized_default_construct_n(host_, size_);
        try {
#if defined(__HIPCC__)
            device::native::check(hipHostGetDevicePointer(&mapped, host, 0), "map round staging");
#else
            device::native::check(cudaHostGetDevicePointer(&mapped, host, 0), "map round staging");
#endif
            device_ = static_cast<T*>(mapped);
        } catch (...) {
            free();
            throw;
        }
    }

    ~SpeculativeRoundHostBuffer() { free(); }
    SpeculativeRoundHostBuffer(const SpeculativeRoundHostBuffer&) = delete;
    SpeculativeRoundHostBuffer& operator=(const SpeculativeRoundHostBuffer&) = delete;

    [[nodiscard]] std::span<T> host() const noexcept { return {host_, size_}; }
    [[nodiscard]] T* device() const noexcept { return device_; }

private:
    void free() noexcept {
#if defined(__HIPCC__)
        (void)hipHostFree(host_);
#else
        (void)cudaFreeHost(host_);
#endif
    }

    std::size_t size_;
    T* host_{};
    T* device_{};
};

// STRIX_SPEC_LAGGED_COMMIT: the inputs of serve::ApplyDraftRingRows for one table in mapped pinned memory with fixed
// addresses (a captured graph may read them): lane row starts, slots, grants and the per-lane fallback flags. The
// host stages a plan before the round's submission; the device writes fallback[], which the host reads once the
// round's reply was read (the apply precedes the round's target pass and its reply event on the same stream).
class DraftRingRowsStage {
public:
    explicit DraftRingRowsStage(std::size_t lanes)
        : starts_(lanes + 1U), slots_(lanes), grants_(lanes), fallback_(lanes), capacity_(lanes) {}

    // Plans `lanes` (rows in table order from row 0) under `grants`. False: the plan does not fit.
    [[nodiscard]] bool stage(std::span<const session::SlotRows> lanes, std::span<const spec::DraftRingGrant> grants) {
        lanes_ = 0U;
        if (lanes.size() != grants.size() || lanes.size() > capacity_) return false;
        std::uint32_t row = 0U;
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            starts_.host()[i] = row;
            slots_.host()[i] = lanes[i].slot;
            grants_.host()[i] = grants[i];
            fallback_.host()[i] = 1U;
            row += lanes[i].rows;
        }
        starts_.host()[lanes.size()] = row;
        lanes_ = static_cast<unsigned>(lanes.size());
        return true;
    }

    // ClearDraftRingFallback + ApplyDraftRingRows over the staged lanes on `stream` (eager or under capture).
    void enqueue(exec::CohortTableRow* table, unsigned capacity, const spec::DraftRingView& ring,
                 device::native::Stream stream) const {
        enqueue_draft_ring_rows(ApplyDraftRingRows{table, starts_.device(), slots_.device(), grants_.device(), ring,
                                                   fallback_.device(), lanes_, capacity}, stream);
    }

    [[nodiscard]] unsigned lanes() const noexcept { return lanes_; }
    // Valid after the round's reply was read: 1 = the lane kept its planned rows.
    [[nodiscard]] std::span<const std::uint32_t> fallback() const noexcept { return fallback_.host().first(lanes_); }
    // A pass that did not run the apply (eager): every lane falls back.
    void mark_all_fallback() noexcept { std::ranges::fill(fallback_.host().first(lanes_), 1U); }

private:
    SpeculativeRoundHostBuffer<std::uint32_t> starts_;
    SpeculativeRoundHostBuffer<std::uint32_t> slots_;
    SpeculativeRoundHostBuffer<spec::DraftRingGrant> grants_;
    SpeculativeRoundHostBuffer<std::uint32_t> fallback_;
    std::size_t capacity_;
    unsigned lanes_ = 0U;
};

template <class Picks>
struct AdvanceRoundDrafts {
    const spec::RoundDraftSeed* seeds;
    const std::uint32_t* keep;
    const std::uint32_t* stops;
    const std::uint32_t* offsets;
    Picks picks;
    spec::RoundDraftNext* next;
    unsigned vocabulary;
    const std::uint32_t* usable;

    __device__ void operator()(std::size_t lane) const {
        const auto& seed = seeds[lane];
        if (seed.width == 0U) {
            next[lane] = {{}, {}, seed.slot};
            return;
        }
        const auto accepted = usable && usable[seed.window] != seed.width ? 0U : keep[seed.window];
        const auto id = accepted > 0U && accepted <= seed.width
            ? picks(seed.row + accepted - 1U) : vocabulary;
        bool stopped = false;
        for (auto i = offsets[seed.window]; i < offsets[seed.window + 1U]; ++i) stopped = stopped || id == stops[i];
        next[lane] = spec::advance_round_draft(seed, accepted, id, stopped, vocabulary);
    }
};

struct RoundHistoryRegion {
    float* destination;
    const float* checkpoint;
    const float* tape;
    unsigned rows;
    unsigned width;
};

struct RoundHistoryView {
    const RoundHistoryRegion* regions;
    std::size_t stride;
    std::size_t count;

    [[nodiscard]] std::size_t elements() const noexcept { return stride * count; }
};

struct RepairTapedHistory {
    RoundHistoryView view;
    unsigned keep;
};

__device__ inline void repair_taped_history(const RoundHistoryRegion* regions, std::size_t stride,
                                            unsigned keep, std::size_t i) {
    const auto& region = regions[i / stride];
    const auto n = std::size_t{region.rows} * region.width;
    const auto element = i % stride;
    if (element < n)
        region.destination[element] = session::resident_history_value(
            region.checkpoint, region.tape, n, region.width, keep, element);
}

struct RepairRoundHistory {
    const RoundHistoryRegion* regions;
    std::size_t stride;
    const core::GreedyPrefixPass* windows;
    const std::uint32_t* keeps;
    unsigned lane;

    __device__ void operator()(std::size_t i) const {
        const auto keep = keeps[lane];
        if (keep == 0U || keep >= windows->rows[lane + 1U] - windows->rows[lane]) return;
        repair_taped_history(regions, stride, keep, i);
    }
};

struct RepairCommittedHistories {
    const RepairTapedHistory* lanes;
    std::size_t elements_per_lane;

    __device__ void operator()(std::size_t i) const {
        const auto& lane = lanes[i / elements_per_lane];
        const auto element = i % elements_per_lane;
        if (element < lane.view.stride * lane.view.count)
            repair_taped_history(lane.view.regions, lane.view.stride, lane.keep, element);
    }
};

struct RepairRoundHistories {
    const RoundHistoryView* history;
    std::size_t elements_per_lane;
    const core::GreedyPrefixPass* windows;
    const std::uint32_t* keeps;

    __device__ void operator()(std::size_t i) const {
        const auto lane = static_cast<unsigned>(i / elements_per_lane);
        const auto element = i % elements_per_lane;
        const auto view = history[lane];
        if (view.stride == 0U || element / view.stride >= view.count) return;
        RepairRoundHistory{view.regions, view.stride, windows, keeps, lane}(element);
    }
};

// The tape and checkpoint addresses are bound per slot, independent of the
// round's moving positions and keep counts.
class SpeculativeRoundHistory {
public:
    SpeculativeRoundHistory(std::span<const RoundHistoryRegion> regions, device::native::Stream stream)
        : staging_(regions.size()), device_(regions.size()) {
        std::ranges::copy(regions, staging_.host().begin());
        for (const auto& region : regions) stride_ = std::max(stride_, std::size_t{region.rows} * region.width);
        device::native::copy(device_.data(), staging_.host().data(), regions.size_bytes(),
                             device::native::host_to_device, stream);
    }

    void enqueue(unsigned lane, const core::CohortGreedyPrefix& prefix, device::native::Stream stream) const {
        if (stride_ == 0U) return;
        device::native::check(core::pointwise::resident_elements(stride_ * device_.span().size(),
            RepairRoundHistory{device_.data(), stride_, prefix.device_batch(), prefix.device_keeps(), lane}, stream),
            "repair speculative round history");
    }

    [[nodiscard]] RoundHistoryView view() const noexcept {
        return {device_.data(), stride_, device_.span().size()};
    }

private:
    SpeculativeRoundHostBuffer<RoundHistoryRegion> staging_;
    device::native::Buffer<RoundHistoryRegion> device_;
    std::size_t stride_ = 0U;
};

struct ResidentRoundInputs {
    const spec::RoundDraftTake* take_by_slot;
    const spec::RoundDraftNext* frontiers;
    const spec::resident_block_detail::Pick* picks;
    unsigned stride;
    unsigned vocabulary;
    std::size_t next_lanes = 0U;
    bool reuses_prepared = false;
    const spec::resident_block_detail::Pick* foreground_picks = nullptr;
    bool operator==(const ResidentRoundInputs&) const = default;
};

struct PreparedRoundTokens {
    spec::RoundFrontier frontier;
    unsigned usable;
    std::uint32_t ids[exec::kResidentDraftVerifyRows];
};

// Run after the current round's next proposal. The anchor is the target's
// last accepted pick; the tail is the contiguous valid proposal prefix.
struct PackRoundTokens {
    ResidentRoundInputs inputs;
    PreparedRoundTokens* prepared;

    __device__ void operator()(std::size_t lane) const {
        auto& next = prepared[lane];
        next.frontier = inputs.frontiers[lane].frontier;
        next.usable = 0U;
        if (!next.frontier.ready || next.frontier.anchor >= inputs.vocabulary) return;
        next.ids[next.usable++] = next.frontier.anchor;
        const auto* picks = inputs.picks + lane * inputs.stride;
        unsigned limit = next.frontier.depth < inputs.stride ? next.frontier.depth : inputs.stride;
        if (limit >= exec::kResidentDraftVerifyRows) limit = exec::kResidentDraftVerifyRows - 1U;
        for (unsigned i = 0U; i < limit; ++i) {
            if (picks[i].failure != 0U || picks[i].token >= inputs.vocabulary) break;
            next.ids[next.usable++] = picks[i].token;
        }
    }
};

struct ApplyResidentRoundInputs {
    ResidentRoundInputs inputs;
    exec::CohortTableRow* table;
    const core::GreedyPrefixPass* windows;
    std::uint32_t* usable;
    const PreparedRoundTokens* prepared;
    std::size_t capacity;

    __device__ void operator()(std::size_t lane) const {
        if (lane >= windows->active_lanes) {
            usable[lane] = 0U;
            return;
        }
        const auto start = windows->rows[lane];
        const auto depth = windows->rows[lane + 1U] - start - 1U;
        unsigned used = 0U;
        if (depth != 0U) {
            const auto& take = inputs.take_by_slot[table[start].slot];
            const bool foreground = inputs.foreground_picks && !take.use_prepared;
            if (depth <= inputs.stride && depth <= take.expected.depth &&
                (foreground || !inputs.frontiers || spec::matches_round_draft(inputs.frontiers[take.index].frontier, take.expected, depth)) &&
                table[start].position == take.expected.position && table[start].token == take.expected.anchor) {
                if (prepared && take.use_prepared && take.index < capacity && depth < exec::kResidentDraftVerifyRows) {
                    const auto& ready = prepared[take.index];
                    if (ready.usable != 0U && spec::matches_round_draft(ready.frontier, take.expected, depth)) {
                        const auto count = ready.usable < depth + 1U ? ready.usable : depth + 1U;
                        for (unsigned row = 0U; row < count; ++row) table[start + row].token = ready.ids[row];
                        usable[lane] = count;
                        return;
                    }
                }
                const auto* picks = (foreground ? inputs.foreground_picks : inputs.picks) +
                    std::size_t{take.index} * inputs.stride;
                for (; used < depth; ++used) {
                    const auto& pick = picks[used];
                    if (pick.failure != 0U || pick.token >= inputs.vocabulary) break;
                    table[start + used + 1U].token = pick.token;
                }
            }
        }
        // Unfilled rows still carry valid anchor placeholders. They are
        // tentative and cannot extend the committed prefix.
        usable[lane] = used + 1U;
    }
};

class SpeculativeRoundDraft {
public:
    virtual ~SpeculativeRoundDraft() = default;
    // A nonzero value identifies the launch bindings for this whole round.
    virtual std::uint64_t prepare(std::span<const session::SlotRows>, std::span<const std::uint32_t>, bool resident,
                                  unsigned wide_lanes) = 0;
    [[nodiscard]] virtual bool supports_wide_verify() const { return false; }
    // The round just prepared is a chained round whose successor binds no slot (strix/serve/round_chain.hpp): its
    // history repair is staged through the device view table, so its program replays across lane-set changes.
    [[nodiscard]] virtual bool stages_slot_free_round() const { return false; }
    [[nodiscard]] virtual ResidentRoundInputs resident_inputs() const = 0;
    [[nodiscard]] virtual ResidentRoundInputs enqueue_sampled_inputs() { return {}; }
    virtual void finish_sampled_inputs(std::span<const session::SlotRows>, std::span<const std::uint32_t>) noexcept {}
    virtual void enqueue(const core::CohortGreedyPrefix&, const core::ResidentGreedy&, bool resident) = 0;
    virtual void enqueue_draft(bool capturing, bool resident) = 0;
    virtual void submitted(bool resident) noexcept = 0;
    virtual void observe_wide_reply(std::span<const unsigned>, std::span<const unsigned>,
                                    std::span<const unsigned>, std::span<const std::span<const unsigned>>) {}
    virtual void finish_resident_inputs(std::span<const session::SlotRows>, std::span<const std::uint32_t>,
                                        bool consumed) = 0;
    // STRIX_SPEC_LAGGED_COMMIT: checks the drafter's device input ring against the reply read for this round
    // (strix/spec/draft_input_ring.hpp); returns the lanes dropped from the ring. Drafters without a ring: 0.
    virtual unsigned reconcile_resident_inputs(std::span<const unsigned>, std::span<const unsigned>,
                                               std::span<const unsigned>, std::span<const std::span<const unsigned>>) {
        return 0U;
    }
    // STRIX_SPEC_LAGGED_COMMIT: the drafter's input ring once its newest round was reconciled (host view), and the
    // round lookahead seeded from it (strix/spec/draft_input_ring.hpp). Drafters without a ring: nullopt / 0.
    [[nodiscard]] virtual std::optional<spec::DraftRingView> reconciled_draft_ring() const { return std::nullopt; }
    // The device view of the same ring (serve::ApplyDraftRingRows): no reconcile needed. Drafters without a ring: nullopt.
    [[nodiscard]] virtual std::optional<spec::DraftRingView> device_draft_ring() const { return std::nullopt; }
    [[nodiscard]] virtual std::uint64_t prepare_from_draft_ring(std::span<const session::SlotRows>,
                                                                std::span<const std::uint32_t>, bool, unsigned = 0U) {
        return 0U;
    }
};

struct CollectRoundStatus {
    const unsigned* flags;
    unsigned* status;
    __device__ void operator()(std::size_t row) const {
        if (flags[row] != 0U) atomicOr(status, 1U);
    }
};

struct SnapshotChainedRound {
    SnapshotDecodePicks<core::ResidentGreedy::DevicePicks> picks;
    const unsigned* keep;
    const unsigned* usable;
    unsigned* prefixes;
    unsigned lanes;
    const core::GreedyPrefixPass* live;

    __device__ void operator()(std::size_t row) const {
        if (!live || row < live->active_rows) picks(row);
        if (row < lanes && (!live || row < live->active_lanes)) {
            prefixes[row] = keep[row];
            prefixes[lanes + row] = usable[row];
        }
    }
};

#if defined(__CUDACC__) && !defined(__HIPCC__)
// Pack the reply's boolean failure word with the token snapshot. The first
// block reduces the flags and overwrites status on every replay.
template <class Snapshot>
__global__ void snapshot_round_reply(Snapshot snapshot, unsigned rows, const unsigned* flags,
                                     std::size_t flag_count, unsigned* status, bool overlap) {
    cuda_core::resident_tail::enter_if(overlap);
    if (blockIdx.x == 0U) {
        bool failed = false;
        for (std::size_t i = threadIdx.x; i < flag_count; i += blockDim.x)
            failed |= flags[i] != 0U;
        const auto any_failure = __syncthreads_or(failed);
        if (threadIdx.x == 0U) *status = static_cast<unsigned>(any_failure != 0);
    }
    const auto row = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (row < rows) snapshot(row);
}
#endif

template <class Snapshot>
auto enqueue_round_reply(Snapshot snapshot, unsigned rows, std::span<const unsigned> flags, unsigned* status,
                         device::native::Stream stream) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    constexpr unsigned threads = 128U;
    const unsigned blocks = rows == 0U ? 1U : 1U + (rows - 1U) / threads;
    return cuda_core::resident_tail::launch_step(snapshot_round_reply<Snapshot>, blocks, threads, 0, stream,
                                               snapshot, rows, flags.data(), flags.size(), status);
#else
    device::native::clear(status, sizeof(unsigned), stream);
    if (!flags.empty()) {
        const auto rc = core::pointwise::resident_elements(flags.size(), CollectRoundStatus{flags.data(), status}, stream);
        if (rc != core::pointwise::Status{}) return rc;
    }
    return core::pointwise::resident_elements(rows, snapshot, stream);
#endif
}

[[nodiscard]] inline bool speculative_bucket_graph_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_SPECULATIVE_BUCKET_GRAPH", true, EnvFlagMatch::exact);
    return enabled;
}

// The bucket selects the forward executable. The native route and tape stride
// must match its capture. Slot membership and live row count are table data.
struct SpeculativeForwardBinding {
    std::uint64_t arithmetic;
    unsigned kind;
    unsigned cohort_width;
    unsigned tape_rows;
    std::uint64_t attention_shape = 0U;
    bool band_pick = false;
    bool operator==(const SpeculativeForwardBinding&) const = default;
};

#if defined(__HIPCC__)
struct SpeculativeFullStepBinding {
    SpeculativeForwardBinding target;
    exec::CohortProgramKey continuation;
    ResidentRoundInputs inputs;
    const float* scores;
    std::size_t history_work;
    bool repair_tapes;
    bool operator==(const SpeculativeFullStepBinding&) const = default;
};
#endif

struct SpeculativeContinuationBinding {
    SpeculativeForwardBinding forward;
    exec::CohortProgramKey continuation;

    bool operator==(const SpeculativeContinuationBinding&) const = default;
};

struct SpeculativeWideStepBinding {
    unsigned width;
    std::uint64_t arithmetic;
    unsigned tape_rows;
    bool band_pick = false;
    bool operator==(const SpeculativeWideStepBinding&) const = default;
};

class SpeculativeRoundGraph {
    struct Bucket {
        unsigned rows;
        exec::CohortProgramKey key;
        bool resident;
        std::optional<SpeculativeForwardBinding> chained_binding;
        std::uint64_t launch_epoch;
        device::native::StepGraph graph;
    };

    struct ForwardBucket {
        std::optional<SpeculativeForwardBinding> binding;
        device::native::StepGraph graph;
        std::optional<exec::CohortProgramKey> continuation_binding;
        device::native::StepGraph continuation;
#if defined(__HIPCC__)
        std::optional<SpeculativeFullStepBinding> full_step_binding;
        device::native::StepGraph full_step;
        bool full_step_failed;

        ForwardBucket() noexcept : full_step_failed(false) {}
#endif
    };

public:
    struct Submission {
        bool launched;
        bool captured;
        bool eager_target = false;
        bool continuation_captured = false;
        bool full_step = false;
        bool chained = false;
        std::optional<SpeculativeReplayResult> wide_result{};
    };

    struct ChainedReply {
        unsigned lanes;
        SpeculativeForwardBinding binding;
    };

    enum class Phase : unsigned {
        foreground_begin, foreground_end, verify_begin, accept_begin, successor_begin, successor_end, count
    };

    SpeculativeRoundGraph(device::native::Stream stream, unsigned capacity, bool chain_candidate = false,
                          bool async_reply = decode_advance_enabled())
        : stream_(stream), table_(capacity), staging_(capacity), status_(1U), host_status_(1U) {
        reply_.reserve();
        if (async_reply || chain_candidate) {
            try {
                auto native = std::make_unique<NativeReply>(capacity, chain_candidate);
                device::native::clear(native->prepared.data(), native->prepared.span().size_bytes(), stream_);
                native_reply_ = std::move(native);
            } catch (const std::exception&) {
                // Use the incumbent epilogue if optional reply storage is unavailable.
            }
        }
        // STRIX_SPEC_LAGGED_COMMIT: a second reply slot (pinned reply + copy event + pinned table staging) lets
        // round N+1 be submitted while round N's reply is outstanding. Off: one slot, the incumbent protocol.
        if (native_reply_ && spec_lagged_commit_enabled()) {
            try {
                auto stage = std::make_unique<ReplyStage>(native_reply_->device.span().size());
                auto table = std::make_unique<SpeculativeRoundHostBuffer<exec::CohortTableRow>>(capacity);
                native_reply_->stages[1] = std::move(stage);
                staging_alt_ = std::move(table);
                slots_ = ReplySlotRing{2U};
                histories_.disable_zero_copy();
            } catch (const std::exception&) {
                // One slot: the lagged path reads synchronously.
            }
        }
        if (native_reply_ && chain_candidate && spec::round_receipt_enabled()) {
            try {
                auto phases = std::make_unique<PhaseEvents>();
                for (auto& event : *phases) event.reserve(true);
                phases_ = std::move(phases);
            } catch (const std::exception&) {
                // Receipt timers are optional. The completion event is unchanged.
            }
        }
    }

    ~SpeculativeRoundGraph() {
        discard_reply();
        try { device::native::synchronize(stream_); } catch (...) {}
    }

    [[nodiscard]] bool native_reply() const noexcept { return native_reply_ != nullptr; }
    // A chained reply also returns two words per lane: storage sized for it.
    [[nodiscard]] bool chained_reply() const noexcept {
        return native_reply_ &&
            native_reply_->device.span().size() >= NativeReply::reply_capacity(table_.span().size(), true);
    }
    [[nodiscard]] const exec::CohortTableRow* device_table() const noexcept { return table_.data(); }
    [[nodiscard]] const PreparedRoundTokens* prepared_tokens() const noexcept { return native_reply_->prepared.data(); }

    // Reply slots (native reply only). reply_slots() is 2 with STRIX_SPEC_LAGGED_COMMIT and 1 otherwise;
    // last_reply_slot() is the slot the latest launched submission's reply went to.
    [[nodiscard]] unsigned reply_slots() const noexcept { return slots_.count(); }
    [[nodiscard]] unsigned last_reply_slot() const noexcept { return slots_.last_submitted(); }
    [[nodiscard]] const ReplySlotRing& reply_ring() const noexcept { return slots_; }

    // STRIX_SPEC_LAGGED_COMMIT, lagged prepare: the next submission's table rows are rewritten on the device from the
    // drafter's ring (DraftRingRowsStage::enqueue) right after the table upload and before the target pass. One
    // submission only; the stage must outlive it.
    void arm_draft_ring_rows(const DraftRingRowsStage& stage, const spec::DraftRingView& ring) noexcept {
        ring_rows_ = &stage;
        ring_view_ = ring;
    }
    void disarm_draft_ring_rows() noexcept { ring_rows_ = nullptr; }

    template <class Work>
    Submission submit(std::span<const exec::CohortTableRow> rows, const exec::CohortProgramKey& key,
                      bool resident, unsigned reply_rows, Work&& work,
                      std::optional<ChainedReply> chained = {}) {
        const unsigned reply_lanes = chained ? chained->lanes : 0U;
        if (reply_lanes > reply_rows || (chained && (!native_reply_ || !resident || reply_lanes == 0U)))
            throw std::invalid_argument("invalid chained speculative reply");
        prepare_submission(rows, key.width, reply_rows, reply_lanes);
        const auto width = key.width;
        auto& bucket = select_bucket(width, key, resident,
                                     chained ? std::optional(chained->binding) : std::nullopt);
        if (bucket.key != key) {
            bucket.graph.reset();
            bucket.key = key;
        }
        const auto before = bucket.graph.instantiations();
        const exec::GraphRouteScope route(exec::GraphRoute::speculative_round);
        const bool ran = bucket.graph.try_launch_resident(stream_, width, [&] {
            work(table_.data(), bucket.graph.capturing());
        }, static_cast<unsigned>(table_.span().size()));
        if (!ran) device::native::synchronize(stream_);
        else submit_native_reply();
        return {.launched = ran, .captured = ran && bucket.graph.instantiations() != before,
                .chained = ran && chained.has_value()};
    }

#if defined(__HIPCC__)
    template <class Stage, class Work>
    Submission submit_full_step(std::span<const exec::CohortTableRow> rows, unsigned reply_rows,
                                const SpeculativeFullStepBinding& binding, Stage&& stage, Work&& work) {
        const auto width = static_cast<unsigned>(rows.size());
        auto& bucket = forward_bucket(width);
        const bool host_fed = binding.continuation.arena_epoch == 0U;
        const char* route_name = host_fed ? "speculative-host" :
            binding.continuation.epilogue == exec::CohortEpilogue::sampled ? "speculative-sampled" : "speculative";
        // Cold host-fed work may precede the resident continuation at the same
        // width. Install the resident binding when it first becomes available.
        if (bucket.full_step_binding && bucket.full_step_binding != binding) {
            if (host_fed || bucket.full_step_binding->continuation.arena_epoch != 0U) {
                full_step_receipt_.decline(route_name, exec::FullStepDecline::binding_mismatch, width);
                return {};
            }
            bucket.full_step.reset();
            bucket.full_step_failed = false;
        }
        if (bucket.full_step_failed) {
            full_step_receipt_.decline(route_name, exec::FullStepDecline::capture_unavailable, width);
            return {};
        }
        stage();
        prepare_submission(rows, width, reply_rows);
        bucket.full_step_binding = binding;
        const auto captures = bucket.full_step.instantiations();
        const auto nodes = bucket.full_step.submissions().nodes;
        const exec::GraphRouteScope route(host_fed ? exec::GraphRoute::speculative_host_full_step :
                                                    exec::GraphRoute::speculative_full_step);
        if (!bucket.full_step.try_launch_resident(stream_, width, [&] {
                work(table_.data(), bucket.full_step.capturing());
            }, static_cast<unsigned>(table_.span().size()))) {
            // The fallback may immediately reuse the pinned table source.
            bucket.full_step_failed = true;
            device::native::synchronize(stream_);
            full_step_receipt_.decline(route_name, exec::FullStepDecline::capture_unavailable, width);
            return {};
        }
        submit_native_reply();
        const bool captured = bucket.full_step.instantiations() != captures;
        trace_continuation("speculative_full_step", {binding.target, binding.continuation},
                           captured ? "capture:new-key" : "replay");
        if (captured)
            HipFullStepReceipt::capture(route_name, width, reply_rows, bucket.full_step.submissions().nodes - nodes);
        return {.launched = true, .captured = captured, .full_step = true};
    }
#endif

    template <class Work>
    Submission submit_wide(std::span<const exec::CohortTableRow> rows,
                           const SpeculativeWideStepBinding& binding, Work&& work) {
        const auto width = binding.width;
        const auto capacity_lanes = width / WideVerifyPlan::lane_rows;
        prepare_submission(rows, width, width, capacity_lanes);
        wide_steps_.reset(serve::launch_epoch());
        const exec::GraphRouteScope route(exec::GraphRoute::speculative_round);
        const auto result = wide_steps_.submit_bound(binding, [](const auto& a, const auto& b) {
                return a.width == b.width;
            }, [&](auto& graph) {
                return graph.try_launch_resident(stream_, width, [&] {
                    work(table_.data(), graph.capturing());
                }, static_cast<unsigned>(table_.span().size()));
            });
        const bool eager = !speculative_replay_launched(result);
        if (eager) work(table_.data(), false);
        submit_native_reply();
        return {.launched = true, .captured = result == SpeculativeReplayResult::capture,
                .eager_target = eager, .chained = true, .wide_result = result};
    }

    template <class Before, class Forward, class Finish, class Draft>
    Submission submit_bucket(std::span<const exec::CohortTableRow> rows, const SpeculativeForwardBinding& binding,
                             unsigned reply_rows, std::optional<exec::CohortProgramKey> continuation_binding,
                             Before&& before, Forward&& forward, Finish&& finish, Draft&& draft) {
        const auto width = static_cast<unsigned>(rows.size());
        prepare_submission(rows, width, reply_rows);
        const bool indirect = continuation_binding && is_indirect_draft_shape(continuation_binding->arena_epoch);
        auto& target = forward_bucket(width);
        const auto capacity = static_cast<unsigned>(table_.span().size());
        const auto complete = [&](bool capturing) {
            finish(table_.data(), capturing);
            draft(capturing);
        };
        if (!target.binding) target.binding = binding;
        before(table_.data());
        const auto captures = target.graph.instantiations();
        const bool compatible = target.binding == binding;
        if (!compatible) {
            // Keep the installed bucket when another native route uses its
            // width. The lane directory works for the eager submission too.
            forward(table_.data());
        } else {
            const exec::GraphRouteScope route(exec::GraphRoute::speculative_target);
            if (!target.graph.try_launch_resident(stream_, width, [&] { forward(table_.data()); }, capacity)) {
                device::native::synchronize(stream_);
                if (continuation_binding)
                    trace_continuation("speculative_continuation", {binding, *continuation_binding}, "eager:target-unavailable");
                return {};
            }
        }
        if (indirect) {
            const SpeculativeContinuationBinding key{binding, *continuation_binding};
            indirect_continuations_.reset(serve::launch_epoch());  // the epoch forward_bucket() just applied
            const exec::GraphRouteScope route(exec::GraphRoute::speculative_continuation);
            const auto result = indirect_continuations_.submit(*continuation_binding, [&](auto& graph) {
                return graph.try_launch_resident(stream_, width, [&] { complete(graph.capturing()); }, capacity);
            });
            trace_continuation("speculative_continuation", key, speculative_replay_result(result));
            // ladder=0: this key names live target geometry, not a bounded ladder.
            if (indirect_continuations_.receipt_due())
                print_speculative_replay_receipt("speculative_continuation", indirect_continuations_.counts(), 0U,
                                                 indirect_continuations_.limit());
            if (speculative_replay_launched(result)) {
                submit_native_reply();
                return {true, target.graph.instantiations() != captures, !compatible,
                        result == SpeculativeReplayResult::capture};
            }
        }
        // A full bucket can retain its first compatible head and draft. A
        // change in live geometry runs the exact continuation without evicting
        // the program or recording another graph for this width.
        const auto initial_continuations = target.continuation.instantiations();
        if (!indirect && compatible && continuation_binding && reply_rows == width) {
            if (!target.continuation_binding) target.continuation_binding = continuation_binding;
            const exec::GraphRouteScope route(exec::GraphRoute::speculative_continuation);
            if (target.continuation_binding == continuation_binding &&
                target.continuation.try_launch_resident(stream_, width, [&] {
                    complete(target.continuation.capturing());
                }, capacity)) {
                submit_native_reply();
                const bool captured = target.continuation.instantiations() != initial_continuations;
                trace_continuation("speculative_continuation", {binding, *continuation_binding},
                                   captured ? "capture:legacy-key" : "replay");
                return {true, target.graph.instantiations() != captures, false, captured};
            }
        }
        if (!indirect) {
            if (continuation_binding) {
                const char* reason = !compatible ? "eager:target-binding" : reply_rows != width ? "eager:legacy-padding"
                    : target.continuation_binding != continuation_binding ? "eager:legacy-key-mismatch" : "eager:key-unavailable";
                trace_continuation("speculative_continuation", {binding, *continuation_binding}, reason);
            } else if (speculative_replay_trace()) {
                std::fprintf(stderr,
                    "strix-speculative-replay/v1 route=speculative_continuation width=%u rows=%u result=eager:no-binding\n",
                    width, reply_rows);
            }
        }
        finish(table_.data(), false);
        submit_native_reply();
        draft(false);
        return {true, target.graph.instantiations() != captures, !compatible};
    }

    void reserve_history() { (void)histories_.device_data(); }

    // Optional staging (HIP full-step replay, CUDA chained rounds): a refused reservation is remembered and the
    // caller keeps its per-slot repair.
    [[nodiscard]] bool try_reserve_history() noexcept {
        if (history_unavailable_) return false;
        try {
            reserve_history();
            return true;
        } catch (const std::exception&) {
#if defined(__HIPCC__)
            (void)hipGetLastError();
#else
            (void)cudaGetLastError();
#endif
            histories_.reset();
            history_unavailable_ = true;
            return false;
        }
    }

    void stage_history(std::span<const RoundHistoryView> views, std::size_t capacity = 0U) {
        if (capacity == 0U) capacity = views.size();
        if (views.size() > capacity || capacity > table_.span().size())
            throw std::invalid_argument("speculative history exceeds capacity");
        auto* const end = std::ranges::copy(views, histories_.staging()).out;
        std::fill_n(end, capacity - views.size(), RoundHistoryView{});
        histories_.enqueue(stream_, capacity);
    }

    void enqueue_history(const core::CohortGreedyPrefix& prefix, std::size_t lanes, std::size_t elements_per_lane) {
        if (elements_per_lane == 0U) return;
        device::native::check(core::pointwise::resident_elements(lanes * elements_per_lane,
            RepairRoundHistories{histories_.device_data(), elements_per_lane, prefix.device_batch(),
                prefix.device_keeps()}, stream_), "repair speculative round history batch");
    }

    void enqueue_resident_inputs(const ResidentRoundInputs& inputs, exec::CohortTableRow* table,
                                 const core::CohortGreedyPrefix& prefix, std::size_t lanes) {
        const auto prepared = native_reply_ ? native_reply_->prepared.span() : std::span<PreparedRoundTokens>{};
        device::native::check(core::pointwise::resident_elements(lanes,
            ApplyResidentRoundInputs{inputs, table, prefix.device_batch(), prefix.device_usable(),
                                    prepared.data(), prepared.size()}, stream_),
            "apply resident round proposals");
    }

    void prepare_next_inputs(const ResidentRoundInputs& inputs) {
        if (!native_reply_ || inputs.next_lanes == 0U || !inputs.frontiers) return;
        if (inputs.next_lanes > native_reply_->prepared.span().size())
            throw std::logic_error("too many prepared draft windows");
        device::native::check(core::pointwise::resident_elements(inputs.next_lanes,
            PackRoundTokens{inputs, native_reply_->prepared.data()}, stream_), "prepare next target inputs");
    }

    void enqueue_reply(std::span<const unsigned> flags, bool capturing, core::ResidentGreedy::DevicePicks picks,
                       unsigned rows, const core::CohortGreedyPrefix* prefix = nullptr, unsigned lanes = 0U,
                       bool padded = false) {
        auto* status = native_reply_ ? native_reply_->device.data() : status_.data();
        if (prefix) {
            device::native::check(enqueue_round_reply(SnapshotChainedRound{
                {picks, status + 1U}, prefix->device_keeps(), prefix->device_usable(), status + 1U + rows, lanes,
                padded ? prefix->device_batch() : nullptr}, rows, flags, status, stream_),
                "snapshot chained speculative reply");
            return;
        }
        if (native_reply_) {
            device::native::check(enqueue_round_reply(
                SnapshotDecodePicks<core::ResidentGreedy::DevicePicks>{picks, status + 1U}, rows, flags, status, stream_),
                "snapshot speculative target picks");
        } else {
            device::native::clear(status, sizeof(unsigned), stream_);
            if (!flags.empty())
                device::native::check(core::pointwise::resident_elements(flags.size(), CollectRoundStatus{flags.data(), status},
                                     stream_), "collect speculative round status");
            device::native::copy(host_status_.host().data(), status, sizeof(unsigned),
                                 device::native::device_to_host, stream_);
        }
        signal_reply(capturing);
    }

    void signal_reply(bool capturing) { reply_.record(stream_, capturing); }

    [[nodiscard]] bool times_phases() const noexcept { return phases_ != nullptr; }

    void mark_phase(Phase phase, bool capturing = false) {
        if (phases_) phases_->at(static_cast<unsigned>(phase)).record(stream_, capturing);
    }

    [[nodiscard]] std::optional<spec::RoundDeviceTimes> phase_times() const noexcept {
        if (!phases_) return std::nullopt;
        const auto elapsed = [&](Phase begin, Phase end) {
            return (*phases_)[static_cast<unsigned>(end)].elapsed_ms_since((*phases_)[static_cast<unsigned>(begin)]);
        };
        const auto foreground = elapsed(Phase::foreground_begin, Phase::foreground_end);
        const auto verify = elapsed(Phase::verify_begin, Phase::accept_begin);
        const auto repair = elapsed(Phase::accept_begin, Phase::successor_begin);
        const auto successor = elapsed(Phase::successor_begin, Phase::successor_end);
        if (!foreground || !verify || !repair || !successor) return std::nullopt;
        return spec::RoundDeviceTimes{*foreground + *successor, *verify, *repair, foreground, successor};
    }

    void read_chained_prefixes(std::span<const session::SlotRows> groups, std::span<const unsigned> top,
                              std::span<unsigned> accepted, std::span<unsigned> keep,
                              std::span<unsigned> usable, unsigned wide_bucket = 0U) const {
        const auto rows = wide_bucket == 0U ? top.size() : wide_bucket;
        const auto lanes = wide_bucket == 0U ? groups.size() : wide_bucket / WideVerifyPlan::lane_rows;
        const auto prefix = reply_host(slots_.readable_last()).subspan(1U + rows, 2U * lanes);
        std::ranges::copy(prefix.first(groups.size()), keep.begin());
        std::ranges::copy(prefix.subspan(lanes, groups.size()), usable.begin());
        core::CohortGreedyPrefix::restore_resident_inputs(groups, top, accepted, keep, usable);
    }

    void discard_reply() noexcept {
        if (!native_reply_) return;
        for (auto& stage : native_reply_->stages)
            if (stage) stage->copy.drain();
        slots_.drop_all();
    }

    // STRIX_SPEC_LAGGED_COMMIT: the reply fence is queried first and the host blocks only when the copy has not
    // landed; each read is counted (spec_fence_waits_per_round). Off: the synchronous wait, as before.
    // With two slots this reads the oldest outstanding reply and collects any slot read before it.
    [[nodiscard]] unsigned wait_reply() {
        const bool lagged = spec_lagged_commit_enabled();
        if (native_reply_) {
            if (slots_.count() > 1U) {
                slots_.collect_read();
                const auto slot = slots_.oldest_pending();
                if (slot == ReplySlotRing::kNone) throw std::logic_error("no speculative reply in flight");
                return wait_reply(slot);
            }
            auto& stage = *native_reply_->stages[0];
            const bool landed = lagged && stage.copy.poll();
            if (!landed) stage.copy.wait();
            if (slots_.state(0U) == ReplySlotRing::State::pending) (void)slots_.mark_read(0U, !landed);
            CohortHostTimingScope::note_spec_round(!landed);
            resident_reply_waits().note(!landed);
            return stage.host.host().front();
        }
        const bool landed = lagged && reply_.ready();
        if (!landed) reply_.wait();
        CohortHostTimingScope::note_spec_round(!landed);
        resident_reply_waits().note(!landed);
        return host_status_.host().front();
    }

    // Collect side of the lagged commit (native reply). Query first; block only when the copy has not landed.
    // A slot is counted once, on its first read, as a fence wait only when the host blocked.
    [[nodiscard]] unsigned wait_reply(unsigned slot) {
        auto& stage = reply_stage(slot);
        if (slots_.state(slot) == ReplySlotRing::State::pending) {
            const bool landed = stage.copy.poll();
            if (!landed) stage.copy.wait();
            note_read(slot, !landed);
        } else if (slots_.state(slot) != ReplySlotRing::State::read) {
            throw std::logic_error("speculative reply slot not submitted");
        }
        return stage.host.host().front();
    }

    // Non-blocking: true when the slot's reply landed (then it is read, not a fence wait).
    [[nodiscard]] bool reply_ready(unsigned slot) {
        auto& stage = reply_stage(slot);
        const auto state = slots_.state(slot);
        if (state == ReplySlotRing::State::read) return true;
        if (state != ReplySlotRing::State::pending || !stage.copy.poll()) return false;
        note_read(slot, false);
        return true;
    }

    // The host is done with the slot's picks and prefixes; the slot may take a later round.
    void collect_reply(unsigned slot) { slots_.collect(slot); }

    // Slot-less pick: the last read slot. With two slots it is a std::logic_error once that slot was collected (a
    // later no-arg wait_reply() frees it before reading the next); a lagged reader uses pick(row, slot).
    [[nodiscard]] unsigned pick(unsigned row) const {
        return reply_host(slots_.readable_last())[std::size_t{row} + 1U];
    }

    [[nodiscard]] unsigned pick(unsigned row, unsigned slot) const {
        if (slots_.state(slot) != ReplySlotRing::State::read) throw std::logic_error("speculative reply slot not read");
        return reply_host(slot)[std::size_t{row} + 1U];
    }

private:
    static void trace_continuation(const char* route, const SpeculativeContinuationBinding& binding, const char* result) {
        if (!speculative_replay_trace()) return;
        const auto& key = binding.continuation;
        std::fprintf(stderr,
            "strix-speculative-replay/v1 route=%s width=%u lanes=%llu cohort=%u rows=%llu history=%u tape=%u "
            "arithmetic=%llx epilogue=%u format=%llx draft=%llx epoch=%llu result=%s\n",
            route, key.width, static_cast<unsigned long long>(key.layout >> 32U), binding.forward.cohort_width,
            static_cast<unsigned long long>(key.profile >> 32U), static_cast<unsigned>(key.profile), binding.forward.tape_rows,
            static_cast<unsigned long long>(binding.forward.arithmetic), static_cast<unsigned>(key.epilogue),
            static_cast<unsigned long long>(key.format), static_cast<unsigned long long>(key.arena_epoch),
            static_cast<unsigned long long>(serve::launch_epoch()), result);
    }

    ForwardBucket& forward_bucket(unsigned width) {
        const auto epoch = serve::launch_epoch();
        if (epoch != launch_epoch_) {
            forwards_.clear();
            launch_epoch_ = epoch;
        }
        return forwards_.touch(width);
    }

    // A chained reply also returns two words per lane for the next round.
    void prepare_submission(std::span<const exec::CohortTableRow> rows, unsigned width, unsigned reply_rows,
                            unsigned reply_lanes = 0U) {
        if (rows.empty() || rows.size() > table_.span().size() || rows.size() != width)
            throw std::invalid_argument("invalid speculative round bucket");
        if (reply_rows == 0U || reply_rows > width) throw std::invalid_argument("invalid speculative reply extent");
        if (native_reply_) {
            native_reply_->words = 1U + std::size_t{reply_rows} + 2U * std::size_t{reply_lanes};
            if (reply_lanes != 0U && native_reply_->words > native_reply_->device.span().size())
                throw std::invalid_argument("speculative reply exceeds capacity");
        }
        // The table staging of the slot this round's reply takes (free: its previous H2D copy has run).
        auto& staging = native_reply_ && slots_.next() == 1U ? *staging_alt_ : staging_;
        std::ranges::copy(rows, staging.host().begin());
        device::native::copy(table_.data(), staging.host().data(), rows.size_bytes(),
                             device::native::host_to_device, stream_);
        if (const auto* ring_rows = std::exchange(ring_rows_, nullptr))
            ring_rows->enqueue(table_.data(), static_cast<unsigned>(rows.size()), ring_view_, stream_);
    }

    // One reply slot: pinned host reply + its copy stream and event.
    struct ReplyStage {
        explicit ReplyStage(std::size_t words_capacity) : host(words_capacity) {}
        SpeculativeRoundHostBuffer<unsigned> host;
        SpeculativeReplyCopy copy;
        std::size_t words = 0U;
    };

    void submit_native_reply() {
        if (!native_reply_) return;
        auto& reply = *native_reply_;
        const auto words = reply.words;
        const unsigned slot = slots_.submit();
        auto& stage = *reply.stages[slot];
        stage.words = words;
        try {
            stage.copy.submit(reply_, [&](auto transfer) {
                device::native::copy(stage.host.host().data(), reply.device.data(),
                                     words * sizeof(unsigned), device::native::device_to_host, transfer);
            });
            // Two slots: the next round rewrites the shared device reply only after this copy read it.
            if (slots_.count() > 1U) stage.copy.enqueue_ready_wait(stream_);
        } catch (...) {
            discard_reply();
            throw;
        }
    }

    [[nodiscard]] std::span<unsigned> reply_host(unsigned slot) const noexcept {
        return native_reply_->stages[slot]->host.host();
    }

    ReplyStage& reply_stage(unsigned slot) {
        if (!native_reply_ || slot >= slots_.count()) throw std::out_of_range("speculative reply slot");
        return *native_reply_->stages[slot];
    }

    void note_read(unsigned slot, bool blocked) {
        if (!slots_.mark_read(slot, blocked)) return;
        CohortHostTimingScope::note_spec_round(blocked);
        resident_reply_waits().note(blocked);
    }

    struct NativeReply {
        explicit NativeReply(std::size_t capacity, bool chained)
            : device(reply_capacity(capacity, chained)), prepared(capacity) {
            stages[0] = std::make_unique<ReplyStage>(device.span().size());
        }

        [[nodiscard]] static std::size_t reply_capacity(std::size_t capacity, bool chained) noexcept {
            return 1U + capacity * (chained ? 3U : 1U);
        }

        device::native::Buffer<unsigned> device;
        device::native::Buffer<PreparedRoundTokens> prepared;
        std::array<std::unique_ptr<ReplyStage>, ReplySlotRing::kMaxSlots> stages;
        std::size_t words = 0U;
    };

    Bucket& select_bucket(unsigned rows, const exec::CohortProgramKey& key, bool resident,
                          std::optional<SpeculativeForwardBinding> chained_binding) {
        const auto epoch = chained_binding ? serve::launch_epoch() : 0U;
        const auto found = std::ranges::find_if(buckets_, [&](const auto& entry) {
            return entry->resident == resident && entry->rows == rows && entry->chained_binding == chained_binding &&
                   entry->launch_epoch == epoch && (!resident || entry->key == key);
        });
        if (found != buckets_.end()) {
            if (!resident) return **found;
            std::rotate(found, found + 1, buckets_.end());
            return *buckets_.back();
        }
        // Bounded reuse across recurrent K and active-width changes.
        constexpr std::ptrdiff_t resident_capacity = 8;
        const auto same_mode = [resident](const auto& entry) { return entry->resident == resident; };
        if (resident && std::ranges::count_if(buckets_, same_mode) == resident_capacity)
            buckets_.erase(std::ranges::find_if(buckets_, same_mode));
        auto bucket = std::unique_ptr<Bucket>(new Bucket{rows, key, resident, chained_binding, epoch, {}});
        buckets_.push_back(std::move(bucket));
        return *buckets_.back();
    }

    device::native::Stream stream_;
    device::native::Buffer<exec::CohortTableRow> table_;
    SpeculativeRoundHostBuffer<exec::CohortTableRow> staging_;
    device::native::Buffer<unsigned> status_;
    SpeculativeRoundHostBuffer<unsigned> host_status_;
    SpeculativeReplyFence reply_;
    ForwardGraphInput<RoundHistoryView> histories_{table_.span().size()};
    exec::WidthGraphLru<unsigned, ForwardBucket, 16U> forwards_;
    SpeculativeReplayCache<exec::CohortProgramKey, device::native::StepGraph, 16U> indirect_continuations_;
    SpeculativeReplayCache<SpeculativeWideStepBinding, device::native::StepGraph, 9U> wide_steps_;
    std::uint64_t launch_epoch_ = 0U;
#if defined(__HIPCC__)
    HipFullStepReceipt full_step_receipt_;
#endif
    bool history_unavailable_ = false;
    using PhaseEvents = std::array<SpeculativeReplyFence, static_cast<unsigned>(Phase::count)>;
    std::unique_ptr<PhaseEvents> phases_;
    std::unique_ptr<NativeReply> native_reply_;
    std::unique_ptr<SpeculativeRoundHostBuffer<exec::CohortTableRow>> staging_alt_;
    ReplySlotRing slots_{1U};
    std::vector<std::unique_ptr<Bucket>> buckets_;
    const DraftRingRowsStage* ring_rows_ = nullptr;
    spec::DraftRingView ring_view_{};
};

}  // namespace strix::serve
