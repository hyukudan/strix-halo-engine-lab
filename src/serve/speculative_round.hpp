#pragma once

#include "core/cohort_greedy_prefix.hpp"
#include "serve/resident_async_decode.hpp"
#include "serve/speculative_graph.hpp"
#include "spec/lane/resident_block_replies.hpp"
#include "strix/serve/async_decode.hpp"
#include "strix/exec/step_lanes.hpp"
#include "strix/exec/width_graph_lru.hpp"
#include "strix/serve/forward_graphs.hpp"
#include "strix/spec/round_frontier.hpp"
#include "strix/spec/verify/draft_verify_runner.hpp"

#include <algorithm>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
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
        device::native::check(core::pointwise::elements(stride_ * device_.span().size(),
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
        const auto start = windows->rows[lane];
        const auto depth = windows->rows[lane + 1U] - start - 1U;
        unsigned used = 0U;
        if (depth != 0U) {
            const auto& take = inputs.take_by_slot[table[start].slot];
            if (depth <= inputs.stride && depth <= take.expected.depth &&
                (!inputs.frontiers || spec::matches_round_draft(inputs.frontiers[take.index].frontier, take.expected, depth)) &&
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
                const auto* picks = inputs.picks + std::size_t{take.index} * inputs.stride;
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
    virtual std::uint64_t prepare(std::span<const session::SlotRows>, std::span<const std::uint32_t>, bool resident) = 0;
    [[nodiscard]] virtual ResidentRoundInputs resident_inputs() const = 0;
    [[nodiscard]] virtual ResidentRoundInputs enqueue_sampled_inputs() { return {}; }
    virtual void finish_sampled_inputs(std::span<const session::SlotRows>, std::span<const std::uint32_t>) noexcept {}
    virtual void enqueue(const core::CohortGreedyPrefix&, const core::ResidentGreedy&, bool resident) = 0;
    virtual void enqueue_draft(bool capturing, bool resident) = 0;
    virtual void submitted(bool resident) noexcept = 0;
    virtual void finish_resident_inputs(std::span<const session::SlotRows>, std::span<const std::uint32_t>,
                                        bool consumed) = 0;
};

struct CollectRoundStatus {
    const unsigned* flags;
    unsigned* status;
    __device__ void operator()(std::size_t row) const {
        if (flags[row] != 0U) atomicOr(status, 1U);
    }
};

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
    bool operator==(const SpeculativeForwardBinding&) const = default;
};

class SpeculativeRoundGraph {
    struct Bucket {
        unsigned rows;
        exec::CohortProgramKey key;
        bool resident;
        device::native::StepGraph graph;
    };

    struct ForwardBucket {
        std::optional<SpeculativeForwardBinding> binding;
        device::native::StepGraph graph;
        std::optional<exec::CohortProgramKey> continuation_binding;
        device::native::StepGraph continuation;
#if defined(__HIPCC__)
        struct FullStepBinding {
            SpeculativeForwardBinding target;
            exec::CohortProgramKey continuation;
            bool operator==(const FullStepBinding&) const = default;
        };
        std::optional<FullStepBinding> full_step_binding;
        device::native::StepGraph full_step;
#endif
    };

public:
    struct Submission {
        bool launched;
        bool captured;
        bool eager_target = false;
        bool continuation_captured = false;
        std::uint64_t full_step_nodes = 0U;
    };

    SpeculativeRoundGraph(device::native::Stream stream, unsigned capacity)
        : stream_(stream), table_(capacity), staging_(capacity), status_(1U), host_status_(1U) {
        reply_.reserve();
        if (decode_advance_enabled()) {
            try {
                auto native = std::make_unique<NativeReply>(capacity);
                device::native::clear(native->prepared.data(), native->prepared.span().size_bytes(), stream_);
                native_reply_ = std::move(native);
            } catch (const std::exception&) {
                // Use the incumbent epilogue if optional reply storage is unavailable.
            }
        }
    }

    ~SpeculativeRoundGraph() {
        discard_reply();
        try { device::native::synchronize(stream_); } catch (...) {}
    }

    [[nodiscard]] bool native_reply() const noexcept { return native_reply_ != nullptr; }
    [[nodiscard]] const exec::CohortTableRow* device_table() const noexcept { return table_.data(); }
    [[nodiscard]] const PreparedRoundTokens* prepared_tokens() const noexcept { return native_reply_->prepared.data(); }

    template <class Work>
    Submission submit(std::span<const exec::CohortTableRow> rows, const exec::CohortProgramKey& key,
                      bool resident, unsigned reply_rows, Work&& work) {
        upload(rows, key.width);
        const auto width = static_cast<unsigned>(rows.size());
        if (reply_rows == 0U || reply_rows > width) throw std::invalid_argument("invalid speculative reply extent");
        if (native_reply_) native_reply_->words = std::size_t{reply_rows} + 1U;
        auto& bucket = select_bucket(width, key, resident);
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
        return {ran, ran && bucket.graph.instantiations() != before};
    }

    template <class Before, class Forward, class Finish, class Draft>
    Submission submit_bucket(std::span<const exec::CohortTableRow> rows, const SpeculativeForwardBinding& binding,
                             unsigned reply_rows, std::optional<exec::CohortProgramKey> continuation_binding,
                             Before&& before, Forward&& forward, Finish&& finish, Draft&& draft) {
        const auto epoch = serve::launch_epoch();
        if (epoch != launch_epoch_) {
            forwards_.clear();
            launch_epoch_ = epoch;
        }
        const auto width = static_cast<unsigned>(rows.size());
        upload(rows, width);
        if (reply_rows == 0U || reply_rows > width) throw std::invalid_argument("invalid speculative reply extent");
        if (native_reply_) native_reply_->words = std::size_t{reply_rows} + 1U;
        auto& target = forwards_.touch(width);
        const auto capacity = static_cast<unsigned>(table_.span().size());
        const auto complete = [&](bool capturing) {
            finish(table_.data(), capturing);
            draft(capturing);
        };
#if defined(__HIPCC__)
        if (continuation_binding && hip_full_step_graph_enabled()) {
            const ForwardBucket::FullStepBinding full_binding{binding, *continuation_binding};
            if (!target.full_step_binding) target.full_step_binding = full_binding;
            // Metadata in the table can move. A different head extent or draft
            // binding still changes native launches. Preserve the installed graph
            // and use the split path for an incompatible round at the same width.
            if (target.full_step_binding == full_binding) {
                const auto captures = target.full_step.instantiations();
                const auto nodes = target.full_step.submissions().nodes;
                const exec::GraphRouteScope route(exec::GraphRoute::speculative_full_step);
                if (target.full_step.try_launch_resident(stream_, width, [&] {
                        before(table_.data());
                        forward(table_.data());
                        complete(target.full_step.capturing());
                    }, capacity)) {
                    submit_native_reply();
                    return {.launched = true, .captured = target.full_step.instantiations() != captures,
                            .full_step_nodes = target.full_step.submissions().nodes - nodes};
                }
            }
        }
#endif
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
                return {};
            }
        }
        // A full bucket can retain its first compatible head and draft. A
        // change in live geometry runs the exact continuation without evicting
        // the program or recording another graph for this width.
        const auto initial_continuations = target.continuation.instantiations();
        if (compatible && continuation_binding && reply_rows == width) {
            if (!target.continuation_binding) target.continuation_binding = continuation_binding;
            const exec::GraphRouteScope route(exec::GraphRoute::speculative_continuation);
            if (target.continuation_binding == continuation_binding &&
                target.continuation.try_launch_resident(stream_, width, [&] {
                    complete(target.continuation.capturing());
                }, capacity)) {
                submit_native_reply();
                return {true, target.graph.instantiations() != captures, false,
                    target.continuation.instantiations() != initial_continuations};
            }
        }
        finish(table_.data(), false);
        submit_native_reply();
        draft(false);
        return {true, target.graph.instantiations() != captures, !compatible};
    }

    void reserve_history() { (void)histories_.device_data(); }

    void stage_history(std::span<const RoundHistoryView> views) {
        if (views.size() > table_.span().size()) throw std::invalid_argument("speculative history exceeds capacity");
        std::ranges::copy(views, histories_.staging());
        histories_.enqueue(stream_, views.size());
    }

    void enqueue_history(const core::CohortGreedyPrefix& prefix, std::size_t lanes, std::size_t elements_per_lane) {
        if (elements_per_lane == 0U) return;
        device::native::check(core::pointwise::elements(lanes * elements_per_lane,
            RepairRoundHistories{histories_.device_data(), elements_per_lane, prefix.device_batch(),
                prefix.device_keeps()}, stream_), "repair speculative round history batch");
    }

    void enqueue_resident_inputs(const ResidentRoundInputs& inputs, exec::CohortTableRow* table,
                                 const core::CohortGreedyPrefix& prefix, std::size_t lanes) {
        const auto prepared = native_reply_ ? native_reply_->prepared.span() : std::span<PreparedRoundTokens>{};
        device::native::check(core::pointwise::elements(lanes,
            ApplyResidentRoundInputs{inputs, table, prefix.device_batch(), prefix.device_usable(),
                                    prepared.data(), prepared.size()}, stream_),
            "apply resident round proposals");
    }

    void prepare_next_inputs(const ResidentRoundInputs& inputs) {
        if (!native_reply_ || inputs.next_lanes == 0U || !inputs.frontiers) return;
        if (inputs.next_lanes > native_reply_->prepared.span().size())
            throw std::logic_error("too many prepared draft windows");
        device::native::check(core::pointwise::elements(inputs.next_lanes,
            PackRoundTokens{inputs, native_reply_->prepared.data()}, stream_), "prepare next target inputs");
    }

    void enqueue_reply(std::span<const unsigned> flags, bool capturing, core::ResidentGreedy::DevicePicks picks,
                       unsigned rows) {
        auto* status = native_reply_ ? native_reply_->device.data() : status_.data();
        device::native::clear(status, sizeof(unsigned), stream_);
        if (!flags.empty())
            device::native::check(core::pointwise::elements(flags.size(), CollectRoundStatus{flags.data(), status},
                                 stream_), "collect speculative round status");
        if (native_reply_) {
            device::native::check(core::pointwise::elements(rows,
                SnapshotDecodePicks<core::ResidentGreedy::DevicePicks>{picks, status + 1U}, stream_),
                "snapshot speculative target picks");
        } else {
            device::native::copy(host_status_.host().data(), status, sizeof(unsigned),
                                 device::native::device_to_host, stream_);
        }
        reply_.record(stream_, capturing);
    }

    void discard_reply() noexcept {
        if (native_reply_) native_reply_->copy.drain();
    }

    [[nodiscard]] unsigned wait_reply() {
        if (native_reply_) {
            native_reply_->copy.wait();
            return native_reply_->host.host().front();
        }
        reply_.wait();
        return host_status_.host().front();
    }

    [[nodiscard]] unsigned pick(unsigned row) const noexcept {
        return native_reply_->host.host()[std::size_t{row} + 1U];
    }

private:
    void upload(std::span<const exec::CohortTableRow> rows, unsigned width) {
        if (rows.empty() || rows.size() > table_.span().size() || rows.size() != width)
            throw std::invalid_argument("invalid speculative round bucket");
        std::ranges::copy(rows, staging_.host().begin());
        device::native::copy(table_.data(), staging_.host().data(), rows.size_bytes(),
                             device::native::host_to_device, stream_);
    }

    void submit_native_reply() {
        if (!native_reply_) return;
        auto& reply = *native_reply_;
        const auto words = reply.words;
        reply.copy.submit(reply_, [&](auto transfer) {
            device::native::copy(reply.host.host().data(), reply.device.data(),
                                 words * sizeof(unsigned), device::native::device_to_host, transfer);
        });
    }

    struct NativeReply {
        explicit NativeReply(std::size_t capacity) : device(capacity + 1U), host(capacity + 1U), prepared(capacity) {}

        device::native::Buffer<unsigned> device;
        SpeculativeRoundHostBuffer<unsigned> host;
        device::native::Buffer<PreparedRoundTokens> prepared;
        SpeculativeReplyCopy copy;
        std::size_t words = 0U;
    };

    Bucket& select_bucket(unsigned rows, const exec::CohortProgramKey& key, bool resident) {
        const auto found = std::ranges::find_if(buckets_, [&](const auto& entry) {
            return entry->resident == resident && entry->rows == rows && (!resident || entry->key == key);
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
        auto bucket = std::unique_ptr<Bucket>(new Bucket{rows, key, resident, {}});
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
    std::uint64_t launch_epoch_ = 0U;
    std::unique_ptr<NativeReply> native_reply_;
    std::vector<std::unique_ptr<Bucket>> buckets_;
};

}  // namespace strix::serve
