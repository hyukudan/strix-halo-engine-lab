#pragma once

#include "strix/exec/graph_submission.hpp"
#include "strix/exec/step_lanes.hpp"
#include "strix/exec/width_replay.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace strix::exec {

enum class GraphMode { automatic, eager, graph };
enum class GraphDraftMode { target_only, speculative };

struct GraphPolicy {
    std::string_view backend;
    std::string_view arch;
    std::uint32_t concurrency;
    GraphDraftMode draft_mode;
    bool incumbent_enabled;
    GraphMode requested = GraphMode::automatic;
    bool veto = false;

    // Collect once before applying presets. Share the veto across stages and ranks.
    constexpr bool consume_veto(std::string_view arg) noexcept {
        if (arg != "--no-graph" && arg != "--no-graphs") return false;
        veto = true;
        return true;
    }
};

struct GraphDecision {
    GraphMode requested;
    GraphMode effective;
    std::string_view reason;

    [[nodiscard]] constexpr bool enabled() const noexcept { return effective == GraphMode::graph; }
};

// Resolve decode preference only. Capture stability and admission remain runner checks.
[[nodiscard]] constexpr GraphDecision resolve_graph_mode(const GraphPolicy& policy) noexcept {
    const auto requested = policy.requested;
    if (policy.veto) return {requested, GraphMode::eager, "explicit-graph-veto"};
    if (requested != GraphMode::automatic) return {requested, requested, "explicit-mode"};
    if (policy.backend == "hip" && policy.arch == "gfx1151" && policy.concurrency == 1U) {
        if (policy.draft_mode == GraphDraftMode::target_only)
            return {requested, GraphMode::eager, "hip-gfx1151-c1-target-eager"};
        if (policy.draft_mode == GraphDraftMode::speculative)
            return {requested, GraphMode::eager, "hip-gfx1151-c1-speculative-eager"};
    }
    return {requested, policy.incumbent_enabled ? GraphMode::graph : GraphMode::eager, "incumbent-default"};
}

enum class GraphRows { cohort, single, inclusive_window };

// Captured device arguments can only name a different request via the uploaded block.
// Refuse a half-initialized mask before a kernel can read id zero or skip a state write.
inline void validate_graph_rows(const StepBlock& block, GraphRows layout = GraphRows::cohort) {
    if (block.h.rows == 0U || block.h.rows > kStepMaxRows)
        throw std::invalid_argument("invalid graph descriptor width");
    if (block.h.stop_count > kStepMaxStops || (block.h.stop_count && !step_stop_address(block.h)))
        throw std::invalid_argument("invalid graph stop table");
    if (layout == GraphRows::single && block.h.rows != 1U)
        throw std::invalid_argument("single-row graph requires one row");
    if (layout == GraphRows::inclusive_window && block.h.rows > kStepMaskRows)
        throw std::invalid_argument("inclusive verify window exceeds its ancestor mask");
    std::uint32_t valid = 0;
    for (std::uint32_t i = 0; i < block.h.rows; ++i) {
        const auto bit = step_mask_bit(i);
        const auto& row = block.row[i];
        if (row.flags & step_valid) valid |= bit;
        if (layout == GraphRows::inclusive_window &&
            (row.flags != step_valid || row.slot != block.row[0].slot ||
             row.position != std::uint64_t{block.row[0].position} + i ||
             row.parent != (i == 0U ? kStepNoParent : i - 1U) || row.ancestors != ((bit - 1U) | bit)))
            throw std::invalid_argument("invalid inclusive verify window");
    }
    if (valid != block.h.valid_mask || (block.h.feed_mask & ~valid) != 0U)
        throw std::invalid_argument("inconsistent graph descriptor masks");
}

// A binding contains only the owner's capture-time dependencies. Device-read values belong
// in the StepBlock. A fully indirect owner with stable allocations needs no additional key.
struct IndirectGraphBinding {
    bool operator==(const IndirectGraphBinding&) const = default;
};

// A qualified rectangular program for each active stream count. Entry B - 1 is the number
// of consecutive rows of each stream, including its anchor. A zero entry has no program.
struct StreamGraphPrograms {
    std::array<std::uint32_t, kStepMaskRows> rows_per_stream{};
};

// One serial owner per program family and stream. A runtime records work with capture(),
// instantiates and inspects the candidate, publishes new input, then launches it.
// The serial owner retires staging reads before submitting again. Only a pre-launch decline
// may fall back to eager work; an uncertain submission is never retried here.
template <class Binding = IndirectGraphBinding, class ReplayPolicy = WidthReplayPolicy>
class StepGraphRunner {
public:
    explicit StepGraphRunner(GraphRows layout = GraphRows::cohort) : layout_(layout) {}
    explicit StepGraphRunner(const StreamGraphPrograms& programs) : stream_programs_(programs) {
        for (std::uint32_t streams = 1; streams <= kStepMaskRows; ++streams) {
            if (programs.rows_per_stream[streams - 1U] > kStepMaskRows / streams)
                throw std::invalid_argument("stream graph program exceeds the descriptor width");
        }
    }

    template <class Runtime, class Stream, class Work>
    bool run(Runtime& runtime, Stream stream, bool enabled, bool stable, const StepBlock& block,
             const Binding& binding, Work& work, std::uint32_t variant_offset = 0U) {
        if (stream_programs_ || ReplayPolicy::index(block.h.rows) >= ReplayPolicy::kWidths) return false;
        if (enabled && stable) validate_graph_rows(block, layout_);
        return run_program(runtime, stream, enabled, stable, block, binding, work, block.h.rows + variant_offset);
    }

    template <class Runtime, class Stream, class Work>
    bool run_for_streams(Runtime& runtime, Stream stream, bool enabled, bool stable, const StepBlock& block,
                         const Binding& binding, Work& work, std::uint32_t active_streams) {
        const auto rows = rows_per_stream(active_streams);
        if (rows == 0U || block.h.rows != active_streams * rows) return false;
        if (enabled && stable) {
            validate_graph_rows(block);
            // A shorter window or a different grouping does not fit the recorded launch.
            for (std::uint32_t base = 0; base < block.h.rows; base += rows) {
                const auto& first = block.row[base];
                for (std::uint32_t other = 0; other < base; other += rows) {
                    if (block.row[other].slot == first.slot) return false;
                }
                for (std::uint32_t i = 0; i < rows; ++i) {
                    const auto& row = block.row[base + i];
                    if (!step_row_valid(block, base + i) || row.slot != first.slot ||
                        row.position != std::uint64_t{first.position} + i)
                        return false;
                }
            }
        }
        return run_program(runtime, stream, enabled, stable, block, binding, work, active_streams);
    }

    template <class Runtime, class Stream, class Work>
    bool run_table(Runtime& runtime, Stream stream, bool enabled, bool stable, const CohortTableSubmission& table,
                   const Binding& binding, Work& work, std::uint32_t variant_offset = 0U) {
        if (stream_programs_ || table.header.width != binding.width ||
            ReplayPolicy::index(binding.width) >= ReplayPolicy::kWidths)
            return false;
        if (enabled && stable &&
            (table.header.version != kCohortTableVersion || table.header.width != table.rows.size() ||
             table.header.active_rows == 0U || table.header.active_rows > table.header.width ||
             table.header.windows == 0U || table.header.windows > table.header.active_rows))
            throw std::invalid_argument("invalid cohort graph table");
        return run_program(runtime, stream, enabled, stable, table, binding, work, binding.width + variant_offset);
    }

    [[nodiscard]] bool uses_stream_programs() const noexcept { return stream_programs_.has_value(); }

    [[nodiscard]] std::uint32_t rows_per_stream(std::uint32_t active_streams) const noexcept {
        const auto at = ReplayPolicy::index(active_streams);
        return stream_programs_ && at < ReplayPolicy::kWidths ? stream_programs_->rows_per_stream[at] : 0U;
    }

    template <class Runtime>
    void invalidate(Runtime& runtime) noexcept {
        for (std::uint32_t i = 0; i < ReplayPolicy::kWidths; ++i) runtime.discard(i);
        policy_.invalidate();
    }

    template <class Runtime>
    void reset(Runtime& runtime) noexcept {
        invalidate(runtime);
        bindings_ = {};
        policy_.reset();
    }

    template <class Runtime>
    void erase(Runtime& runtime, std::uint32_t key) noexcept {
        if (const auto at = ReplayPolicy::index(key); at < ReplayPolicy::kWidths) {
            runtime.discard(at);
            bindings_[at].reset();
            policy_.invalidate_width(key);
        }
    }

    // The replay policy is indexed by physical width in width mode and by active streams in stream mode.
    [[nodiscard]] const ReplayPolicy& policy() const noexcept { return policy_; }

private:
    template <class Runtime, class Stream, class Work, class Input>
    bool run_program(Runtime& runtime, Stream stream, bool enabled, bool stable, const Input& block,
                     const Binding& binding, Work& work, std::uint32_t key) {
        const auto at = ReplayPolicy::index(key);
        if (at >= ReplayPolicy::kWidths) return false;
        if (bindings_[at] && *bindings_[at] != binding) {
            runtime.discard(at);
            policy_.invalidate_width(key);
            bindings_[at].reset();
        }
        const auto action = policy_.select(enabled, key, stable);
        if (action == WidthReplayAction::eager) {
            runtime.discard(at);
            return false;
        }
        return submit_graph(action == WidthReplayAction::capture, [&] {
            bindings_[at] = binding;
            if (!runtime.capture(stream, at, work)) return false;
            policy_.captured(key);
            return true;
        }, [&] {
            runtime.publish(stream, block);
            return true;
        }, [&] { runtime.launch(stream, at); }, [&] {
            runtime.discard(at);
            policy_.fail(key);
        });
    }

    GraphRows layout_ = GraphRows::cohort;
    std::optional<StreamGraphPrograms> stream_programs_;
    ReplayPolicy policy_;
    std::array<std::optional<Binding>, ReplayPolicy::kWidths> bindings_{};
};

}  // namespace strix::exec
