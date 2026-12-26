#pragma once

// One captured multi-request decode program per program WIDTH, replayed over one device step block.
//
// The program of width W reads every per-request operand (id, position, slot) from the device
// StepBlock returned by block() and every per-session state address through a slot directory
// (strix/exec/step_lanes.hpp, strix/state/lane_view.hpp), so it is captured once and replayed for any request set of width W:
// one descriptor upload and one graph launch per step.
// A width whose capture fails stays eager until reset(); the caller then runs its eager path.

#if defined(__HIPCC__) || defined(__CUDACC__)

#include "strix/device/runtime.hpp"
#include "strix/exec/descriptor.hpp"
#include "strix/exec/graph_runner.hpp"
#include "strix/exec/keyed_width_graphs.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstring>
#include <type_traits>

#if defined(__HIPCC__)
#define STRIX_WIDTH_RT(name) hip##name
#else
#define STRIX_WIDTH_RT(name) cuda##name
#endif

namespace strix::exec {

template <bool Table>
class WidthStepStorage {
public:
    using DeviceRow = std::conditional_t<Table, CohortTableRow, StepBlock>;
    using Input = std::conditional_t<Table, CohortTableSubmission, StepBlock>;
    using Stream = device::native::Stream;

    explicit WidthStepStorage(std::uint32_t capacity = 1U) : capacity_(capacity), input_(capacity) {}

    // Stable for the lifetime of the serial owner.
    [[nodiscard]] DeviceRow* block() { return input_.device_data(); }

    // The owner must retire submissions and invalidate programs using this address first.
    void release_input() noexcept { input_.reset(); }

    // Set on an unused owner. The serial owner may then replay after enqueueing
    // an update directly into block(), without reusing the pinned input.
    void use_external_upload() noexcept {
        external_upload_ = true;
        input_.disable_zero_copy();
    }

    // Eager lane submission uses the same descriptor address as captured work.
    void upload(Stream stream, const Input& input) {
        stage(input);
        enqueue_upload(stream, input);
    }

protected:
    void stage(const Input& input) {
        (void)block();
        if constexpr (Table) {
            if (input.rows.size() > capacity_ || input.rows.empty() || input.rows.size() != input.header.width)
                throw std::invalid_argument("graph table upload exceeds reserved capacity");
            std::memcpy(input_.staging(), input.rows.data(), input.rows.size_bytes());
        } else {
            if (input.h.rows == 0U || input.h.rows > kStepMaxRows)
                throw std::invalid_argument("graph step upload exceeds descriptor capacity");
            std::memcpy(input_.staging(), &input, step_block_bytes(input.h.rows));
        }
    }

    void enqueue_upload(Stream stream, const Input& input) {
        if constexpr (Table) input_.enqueue(stream, input.rows.size());
        else input_.enqueue_bytes(stream, step_block_bytes(input.h.rows));
    }

    std::uint32_t capacity_;
    bool external_upload_ = false;

private:
    serve::ForwardGraphInput<DeviceRow> input_;
};

template <class Binding, bool Table = false, bool ScoreVariant = false>
class BoundWidthStepGraphs : public WidthStepStorage<Table> {
public:
    static constexpr auto kProgramWidths = Table ? kCohortTableMaxRows : kStepMaskRows;
    using Policy = BasicWidthReplayPolicy<kProgramWidths * (ScoreVariant ? 2U : 1U)>;
    using typename WidthStepStorage<Table>::DeviceRow;
    using typename WidthStepStorage<Table>::Input;
    using typename WidthStepStorage<Table>::Stream;

    explicit BoundWidthStepGraphs(GraphRows layout = GraphRows::cohort) requires (!Table) : runner_(layout) {}
    explicit BoundWidthStepGraphs(const StreamGraphPrograms& programs) requires (!Table) : runner_(programs) {}
    explicit BoundWidthStepGraphs(std::uint32_t capacity) requires Table : WidthStepStorage<Table>(capacity) {
        if (capacity == 0U || capacity > kProgramWidths) throw std::invalid_argument("invalid graph table capacity");
    }
    ~BoundWidthStepGraphs() { invalidate(); }

    // Replay (or capture once, then replay) the program of width input.h.rows. False: nothing ran
    // (graphs off, unstable layout, or this width declined) and the caller runs the step eagerly. A
    // graph launch error has uncertain submission state and propagates. The serial owner drains the
    // stream (which also retires the staging copy) before the next call.
    template <class Work>
    bool try_launch(Stream stream, bool enabled, bool stable_layout, const Input& input,
                    Work&& work, const Binding& binding = {}, bool scored = false) {
        const auto offset = variant_offset(scored);
        last_launch_ = Policy::kWidths;
        const auto capture = [&] {
            if (!this->external_upload_) this->enqueue_upload(stream, input);
            work();
        };
        if constexpr (Table) {
            if (input.header.width > this->capacity_) return false;
            if (!runner_.run_table(*this, stream, enabled, stable_layout, input, binding, capture, offset)) return false;
            submissions_.submitted(nodes_for_key(binding.width + offset), input.header.active_rows);
        } else {
            if (input.h.rows > kProgramWidths ||
                !runner_.run(*this, stream, enabled, stable_layout, input, binding, capture, offset)) return false;
            submissions_.submitted(nodes_for_key(input.h.rows + offset), step_active_rows(input));
        }
        return true;
    }

    // Uses the immutable stream program table passed at construction. A nonrectangular
    // group layout or an unlisted shape declines before capture, upload or launch.
    template <class Work>
    bool try_launch_for_streams(Stream stream, bool enabled, bool stable_layout, const StepBlock& input,
                                std::uint32_t active_streams, Work&& work, const Binding& binding = {}) requires (!Table) {
        last_launch_ = Policy::kWidths;
        const auto capture = [&] {
            if (!this->external_upload_) this->enqueue_upload(stream, input);
            work();
        };
        if (!runner_.run_for_streams(*this, stream, enabled, stable_layout, input, binding, capture, active_streams))
            return false;
        submissions_.submitted(nodes_for_key(active_streams), step_active_rows(input));
        return true;
    }

    [[nodiscard]] bool capturing() const noexcept { return capturing_; }
    [[nodiscard]] unsigned instantiations() const noexcept { return instantiations_; }
    [[nodiscard]] const StepGraphSubmissions& submissions() const noexcept { return submissions_; }
    // Kernel/copy/memset nodes of the installed program of `width`; 0 when none is installed.
    [[nodiscard]] std::size_t nodes(std::uint32_t width, bool scored = false) const noexcept {
        if (runner_.uses_stream_programs() || width == 0U || width > kProgramWidths) return 0U;
        return nodes_for_key(width + variant_offset(scored));
    }
    [[nodiscard]] std::size_t nodes_for_streams(std::uint32_t active_streams) const noexcept {
        return runner_.rows_per_stream(active_streams) ? nodes_for_key(active_streams) : 0U;
    }
    [[nodiscard]] const Policy& policy() const noexcept { return runner_.policy(); }

    [[nodiscard]] bool failed(std::uint32_t width, bool scored = false) const noexcept {
        return width != 0U && width <= kProgramWidths && policy().failed(width + variant_offset(scored));
    }

    void erase(std::uint32_t width, bool scored = false) noexcept {
        if (width == 0U || width > kProgramWidths) return;
        last_launch_ = Policy::kWidths;
        runner_.erase(*this, width + variant_offset(scored));
    }

    void replay_device_descriptor(Stream stream, unsigned rows) {
        if (!this->external_upload_ || last_launch_ >= Policy::kWidths)
            throw std::logic_error("width graph has no editable replay descriptor");
        graphs_[last_launch_].launch(stream);
        submissions_.submitted(graphs_[last_launch_].nodes(), rows);
    }

    void invalidate() noexcept { last_launch_ = Policy::kWidths; runner_.invalidate(*this); }
    void reset() noexcept { last_launch_ = Policy::kWidths; runner_.reset(*this); }

private:
    [[nodiscard]] static constexpr std::uint32_t variant_offset(bool scored) noexcept {
        return ScoreVariant && scored ? kProgramWidths : 0U;
    }

    friend class StepGraphRunner<Binding, Policy>;

    void publish(Stream stream, const Input& input) {
        this->stage(input);
        if (this->external_upload_) this->enqueue_upload(stream, input);
    }

    [[nodiscard]] std::size_t nodes_for_key(std::uint32_t width) const noexcept {
        const auto at = Policy::index(width);
        return at < Policy::kWidths ? graphs_[at].nodes() : 0U;
    }

    void launch(Stream stream, std::uint32_t at) {
        graphs_[at].launch(stream);
        last_launch_ = at;
    }

    template <class Work>
    bool capture(Stream stream, std::uint32_t at, Work& work) {
        try {
            (void)this->block();
        } catch (...) {
            return false;
        }
        if (!graphs_[at].record(stream, capturing_, work)) {
            (void)STRIX_WIDTH_RT(GetLastError)();
            return false;
        }
        ++instantiations_;
        return true;
    }

    void discard(std::uint32_t at) noexcept { graphs_[at].reset(); }

    StepGraphRunner<Binding, Policy> runner_;
    std::array<serve::ForwardGraph, Policy::kWidths> graphs_{};
    bool capturing_{};
    unsigned instantiations_{};
    std::uint32_t last_launch_ = Policy::kWidths;
    StepGraphSubmissions submissions_;
};

// Same fixed-size descriptor for every width and key. Only executable handles
// are retained per key. The serial caller retires submissions before reusing it.
template <class Binding, std::size_t Capacity>
class KeyedWidthStepGraphs : public WidthStepStorage<false> {
public:
    explicit KeyedWidthStepGraphs(GraphRows layout = GraphRows::cohort, std::size_t limit = Capacity)
        : layout_(layout), graphs_(1U, false, limit) {}

    // A transport-aware outer graph owns the program key and launch.
    // Share this cache's fixed input and the ordinary live-prefix upload.
    template <class Submit, class Work>
    void submit_external(Stream stream, const StepBlock& input, Submit&& submit, Work&& work) {
        validate_graph_rows(input, layout_);
        this->stage(input);
        submit([&] {
            this->enqueue_upload(stream, input);
            work();
        });
    }

    template <class Work>
    bool try_launch(Stream stream, bool enabled, bool stable, const StepBlock& input,
                    Work&& work, const Binding& binding, bool allow_capture = true) {
        last_program_ = nullptr;
        if (!enabled || !stable) return false;
        validate_graph_rows(input, layout_);
        const auto kind = layout_ == GraphRows::inclusive_window ? WidthGraphKind::verify :
            layout_ == GraphRows::single ? WidthGraphKind::decode : WidthGraphKind::cohort;
        const Key key{{kind, input.h.rows, kind == WidthGraphKind::cohort ? input.h.rows : 1U}, binding};
        // A budgeted replay may only use an installed graph. A miss cannot
        // allocate a descriptor, record a graph or evict a prepared binding.
        if (!allow_capture && graphs_.nodes([&](const Key& candidate) { return candidate == key; }) == 0U)
            return false;
        try {
            (void)block();
        } catch (...) {
            return false;
        }
        auto* programs = graphs_.programs(key);
        if (!programs || !graphs_.try_launch(*programs, 0U, stream, [&] {
                if (!this->external_upload_) this->enqueue_upload(stream, input);
                work();
            }, [&] {
                this->stage(input);
                if (this->external_upload_) this->enqueue_upload(stream, input);
                return true;
            })) return false;
        last_program_ = programs;
        last_epoch_ = key.epoch;
        last_width_ = input.h.rows;
        submissions_.submitted(nodes(input.h.rows), step_active_rows(input));
        return true;
    }

    [[nodiscard]] bool capturing() const noexcept { return graphs_.capturing(); }
    [[nodiscard]] unsigned instantiations() const noexcept { return graphs_.instantiations(); }
    [[nodiscard]] const StepGraphSubmissions& submissions() const noexcept { return submissions_; }
    [[nodiscard]] std::size_t nodes(std::uint32_t width) const noexcept {
        return graphs_.nodes([width](const Key& key) { return key.shape.rows == width; });
    }
    void replay_device_descriptor(Stream stream, unsigned rows) {
        if (!this->external_upload_ || !last_program_ || last_epoch_ != serve::launch_epoch())
            throw std::logic_error("keyed graph has no editable replay descriptor");
        if (!graphs_.try_launch(*last_program_, 0U, stream, [] {}, [] { return true; }))
            throw std::logic_error("keyed graph lost its replay program");
        submissions_.submitted(nodes(last_width_), rows);
    }

    // A logical round may visit several cache entries over the same block.
    // Retain their keys, never pointers into the evictable program cache.
    [[nodiscard]] std::size_t device_replay_nodes(unsigned width, const Binding& binding) const noexcept {
        if (!this->external_upload_ || layout_ != GraphRows::cohort) return 0U;
        const Key key{{WidthGraphKind::cohort, width, width}, binding};
        return graphs_.nodes([&](const Key& candidate) { return candidate == key; });
    }

    void replay_device_descriptor(Stream stream, unsigned rows, unsigned width, const Binding& binding) {
        const auto count = device_replay_nodes(width, binding);
        if (count == 0U || !graphs_.replay_cached(Key{{WidthGraphKind::cohort, width, width}, binding}, stream))
            throw std::logic_error("keyed graph lost its split decode replay program");
        submissions_.submitted(count, rows);
    }

    void invalidate() noexcept { last_program_ = nullptr; graphs_.clear(); }
    void reset() noexcept { invalidate(); }
    void reset_limit(std::size_t limit) noexcept {
        last_program_ = nullptr;
        graphs_.reset_limit(limit);
    }
    void resize_limit(std::size_t limit) noexcept {
        last_program_ = nullptr;
        graphs_.resize_limit(limit);
    }
    // Drop only the programs bound to matching bindings (e.g. one evicted slot's buffers); the rest stay installed.
    template <class Predicate>
    std::size_t invalidate_if(Predicate matches) noexcept {
        last_program_ = nullptr;
        return graphs_.erase_if([&](const Key& key) { return matches(key.binding); });
    }

private:
    struct Key {
        WidthGraphShape shape;
        Binding binding;
        std::uint64_t epoch = serve::launch_epoch();
        bool operator==(const Key&) const = default;
    };

    GraphRows layout_;
    KeyedWidthGraphs<Key, Capacity> graphs_;
    typename KeyedWidthGraphs<Key, Capacity>::Programs* last_program_ = nullptr;
    unsigned last_width_ = 0U;
    std::uint64_t last_epoch_ = 0;
    StepGraphSubmissions submissions_;
};

using WidthStepGraphs = BoundWidthStepGraphs<IndirectGraphBinding>;
using CohortTableGraphs = BoundWidthStepGraphs<CohortProgramKey, true>;

}  // namespace strix::exec

#undef STRIX_WIDTH_RT
#endif
