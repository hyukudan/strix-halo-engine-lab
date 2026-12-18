#pragma once

#include "core/resident_row_plan.hpp"
#include "serve/paged_attention_device.hpp"
#include "serve/resident_prefill_programs.hpp"
#include "strix/device/profiles.hpp"
#include "strix/device/runtime.hpp"
#include "strix/exec/width_graphs.hpp"
#include "strix/serve/step_family_timer_device.hpp"
#include "strix/serve/step_stage_clock.hpp"
#include "strix/serve/async_decode.hpp"
#include "strix/serve/device_decode_readback.hpp"
#include "strix/serve/forward_graphs.hpp"
#include "strix/serve/resident_append_kind.hpp"
#include "strix/serve/resident_dense_policy.hpp"
#include "strix/serve/resident_lanes.hpp"
#include "strix/serve/resident_window_policy.hpp"
#include "strix/session/kv_row_append.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace strix::serve {

// Owns replay descriptors, graph programs and completion for a serial native
// forward. The model binds route selection, stage launches and status words.
template <class Model>
class ResidentForwardPrograms {
public:
    ResidentForwardPrograms(Model& model, device::native::Stream stream, bool step_graphs);

    // The low-level constructor keeps its legacy default. Product bindings
    // resolve automatic replay at startup.
    static constexpr bool default_step_graphs =
#if defined(__HIPCC__)
        false;
#else
        true;
#endif

    [[nodiscard]] static bool resolve_step_graphs(bool resident_requested = false,
                                                  [[maybe_unused]] kv::Form form = kv::Form::bf16,
                                                  [[maybe_unused]] bool paged_window_supported = false) {
#if defined(__HIPCC__)
        return resolve_hip_resident_step_replay(resident_requested, form, paged_window_supported);
#else
        return resident_requested || default_step_graphs;
#endif
    }

    [[nodiscard]] bool step_graphs() const noexcept { return step_graphs_; }
    void invalidate_step_graph() noexcept { graph_.invalidate(); invalidate_pair(); }
    [[nodiscard]] bool pair_graphs() const noexcept { return bool(pair_); }
#if defined(__HIPCC__)
    // A dedicated serial owner. The wire is external and must outlive the
    // binding. Uploads retire at the ordinary decode or verify reply.
    template <class Graph>
    void bind_pair_graph(Graph& graph, std::size_t messages) {
        if (pair_ || !step_graphs_ || !messages || !admits_resident_window() || prewarmed_windows_only_)
            throw std::invalid_argument("pair replay requires a stable serial forward");
        abandon_capture();
        pair_ = std::make_unique<PairPrograms>();
        pair_->submit = [&graph, messages](std::uint64_t key, unsigned rows, const std::function<void()>& work) {
            graph.run(key, rows, messages, work);
        };
        pair_->clear = [&graph] { graph.clear(); };
    }
    void unbind_pair_graph() noexcept {
        invalidate_pair();
        pair_.reset();
    }
#endif
    [[nodiscard]] const auto& active_cohort_lanes() const noexcept { return cohort_lanes_; }
    [[nodiscard]] const auto* active_window_lanes() const noexcept { return window_lanes_; }
#if !defined(__HIPCC__)
    void set_decode_attention_planning(bool enabled) noexcept { decode_attention_planning_ = enabled; }
#endif

    [[nodiscard]] attn::DecodeRequestShape attention_request_shape(
        [[maybe_unused]] std::span<const exec::CohortWindow> windows) const noexcept {
        attn::DecodeRequestShape shape{};
#if !defined(__HIPCC__)
        if (decode_attention_planning_)
            for (const auto& window : windows) shape.add(window.rows, window.position);
#endif
        return shape.graph_key() != 0U ? shape : attn::DecodeRequestShape{};
    }

    void clear_paged_attention() noexcept { paged_attention_.clear(); }
    [[nodiscard]] auto& paged_attention() noexcept { return paged_attention_; }

    // Eager attention uses the current host-known page mapping. Captured
    // stages resolve slots and positions through their device descriptors.
    template <class Group>
    void prepare_paged_attention(std::span<const Group> groups, ResidentAppendKind kind, bool one_row_body,
                                 unsigned rows, unsigned capacity) {
        if (groups.empty() || !groups.front().state->plan().paged() ||
            (!prefill_.capturing() && capture_position()) || cohort_capturing()
#if !defined(__HIPCC__)
            || cohort_lanes_
#endif
        ) {
            clear_paged_attention();
            return;
        }
        using enum AttentionPhase;
        const auto phase = kind == ResidentAppendKind::prefill ? prefill :
                           kind == ResidentAppendKind::verify ? verify : decode;
        const bool pack = rows > 1U && (one_row_body ||
            std::ranges::all_of(groups, [](const auto& group) { return group.chunk.rows == 1U; }));
        if (prefill_.capturing()) {
            // Inline lane images may upload or bind current page allocations.
            // The multi-row path below uses the physical slot's live device
            // directory, with no affine run tied to an allocator generation.
            if (pack) throw std::logic_error("packed page metadata in resident prefill capture");
            clear_paged_attention();
            return;
        }
        paged_attention_.prepare(groups, phase, pack, capacity, stream_);
    }

    [[nodiscard]] ResidentPrefillPrograms::Pass prefill_pass(unsigned rows, unsigned members,
                                                           const char* model, bool active = true,
                                                           const char* segment = "forward") {
        return {prefill_, stream_, rows, members, model, active &&
            (resident_prefill_graph() || resident_prefill_pinned() ||
             resident_prefill_receipt() || resident_prefill_events()), segment};
    }

    [[nodiscard]] bool prefill_active() const noexcept { return prefill_.active(); }
    [[nodiscard]] std::uint64_t prefill_graph_replays() const noexcept { return prefill_.replays(); }

    [[nodiscard]] std::optional<unsigned> prefill_program_format() const noexcept {
        if (!prefill_.active() || !resident_prefill_graph() || !model_.host_taps_off() || !model_.stable_weights())
            return std::nullopt;
        return model_.prefill_program_format();
    }

    template <class Work>
    void run_prefill_body(const ResidentPrefillProgramKey* key, const std::uint32_t* positions, Work&& work) {
        prefill_.run(stream_, key, positions, std::forward<Work>(work));
    }

    [[nodiscard]] const std::uint32_t* prefill_capture_position(unsigned offset = 0U) const noexcept {
        return prefill_.capture_position(offset);
    }

    void set_step_token(std::optional<unsigned> token) { step_token_ = token; }
    void reset_step_graph() noexcept;
    void select_expert_image(bool alternate) noexcept {
        alternate_experts_ = alternate;
        reset_decode_graphs();
    }


    void invalidate_width_graphs() noexcept;

    void invalidate_window_graphs() noexcept { window_graphs_.invalidate(); invalidate_pair(); }
    // Cohort-width programs only (cohort, wide, mixed): window programs stay installed.
    void invalidate_cohort_width_graphs() noexcept;
    // Window programs of the matching bindings only (one evicted lane's history/tape/taps); the other slots keep their
    // prewarmed windows. Without a keyed window cache every window program is dropped.
    template <class Predicate>
    std::size_t invalidate_window_graphs_if([[maybe_unused]] Predicate matches) noexcept {
#if defined(__HIPCC__)
        invalidate_pair();
        return window_graphs_.invalidate_if(matches);
#else
        window_graphs_.invalidate();
        return 0U;
#endif
    }
    void release_window_graphs() noexcept {
        invalidate_window_graphs();
        window_graphs_.release_input();
        prewarmed_windows_only_ = false;
    }
#if defined(__HIPCC__)
    // Keep the command-line cache at its original limit. A budgeted server
    // may use a second set of entries for physical bindings outside slot 0.
    void configure_window_prewarm(bool extra_slots) noexcept {
        const auto limit = (extra_slots ? 2U : 1U) * exec::kWidthGraphCacheEntries;
        if (retain_ && model_.stable_weights() && model_.host_taps_off()) {
            window_graphs_.resize_limit(limit);  // the retained programs bind the existing descriptor
        } else {
            window_graphs_.reset_limit(limit);
            window_graphs_.release_input();
        }
        prewarmed_windows_only_ = false;
    }
#endif
    // Served HIP replays only the bindings priced in the startup slot budget.
    void use_prewarmed_window_graphs() noexcept { prewarmed_windows_only_ = true; }
    // A lazy slot's first growth captures its planned keys outside any decode step, then closes capture again.
    void allow_window_capture(bool on) noexcept {
        if (on) window_capture_suspended_ = std::exchange(prewarmed_windows_only_, false);
        else prewarmed_windows_only_ = std::exchange(window_capture_suspended_, false) || prewarmed_windows_only_;
    }
    [[nodiscard]] const auto& step_graph() const noexcept { return graph_; }
    [[nodiscard]] bool step_replayed() const noexcept { return step_replayed_; }

    [[nodiscard]] exec::StepBlock* cohort_block() { return cohort_graphs_.block(); }
    void set_cohort_step_graphs(bool enabled) noexcept { cohort_step_graphs_ = enabled; }
    [[nodiscard]] bool cohort_step_graphs() const noexcept { return cohort_step_graphs_; }
    [[nodiscard]] bool decode_overlap_bound() const noexcept { return decode_overlap_ != nullptr; }
    [[nodiscard]] bool cohort_lanes_active() const noexcept { return cohort_lanes_.has_value(); }
    [[nodiscard]] bool cohort_capturing() const noexcept {
        return speculative_round_lanes_ || cohort_graphs_.capturing() ||
               (wide_cohort_graphs_ && wide_cohort_graphs_->capturing()) || (mixed_graphs_ && mixed_graphs_->capturing());
    }
    [[nodiscard]] const exec::CohortTableRow* captured_cohort_table() const noexcept {
        return cohort_lanes_ ? cohort_lanes_->table : nullptr;
    }

    [[nodiscard]] bool admits_draft_graph() const { return model_.host_taps_off() && model_.stable_weights(); }

    [[nodiscard]] bool admits_speculative_round() const {
        return admits_draft_graph() && forward_graphs_enabled();
    }

    template <class Work>
    void with_speculative_round_lanes(ResidentCohortLanes lanes, Work&& work) {
        struct Exit {
            ResidentForwardPrograms& backend;
            ~Exit() { backend.speculative_round_lanes_ = false; backend.cohort_lanes_.reset(); }
        } exit{*this};
        cohort_lanes_ = lanes;
        speculative_round_lanes_ = true;
        work();
    }

    template <class Wait>
    void finish_speculative_round(Wait&& wait) {
        if (decode_overlap_) decode_overlap_->prepare_next();
        const auto status = wait();
        model_.validate_finish(std::span<const unsigned>(&status, 1U), 0U);
    }

#if defined(__HIPCC__)
    // Eager lanes run one router call over the cohort rows: a statistics-only route tap keeps them (lane_taps_off).
    [[nodiscard]] bool admits_eager_lanes() const { return model_.lane_taps_off(); }

    template <class Work>
    void run_eager_lanes(const exec::StepBlock& block, const ResidentCohortLanes& lanes, Work&& work) {
        cohort_graphs_.upload(stream_, block);
        struct ClearLanes {
            std::optional<ResidentCohortLanes>& active;
            ~ClearLanes() { active.reset(); }
        } clear{cohort_lanes_};
        cohort_lanes_ = lanes;
        work();
    }
#endif
    // Cohort decode programs: one captured graph per program width over one device step block. While a
    // program is captured the backend is in lane mode: every lane-stateful stage (K/V and post convolutions,
    // position-scaled clips, cache store + attention) is one launch over the lanes, reading each lane's slot,
    // position and id from the step block (no host position or slot address is baked into the graph).
    [[nodiscard]] const auto& cohort_graphs() const noexcept { return cohort_graphs_; }

    // The host route of a chunk whose device work replays (the captured start_chunk also clears the flags).
    template <class Graphs, class Submission, class MakeLanes, class Work>
    bool try_bound_cohort_graph(Graphs& graphs, bool enabled, const Submission& block, MakeLanes make_lanes,
                                Work& work, const exec::CohortProgramKey& key,
                                bool full_step = false, bool scored = false) {
        // No retained binding may cross a launch-policy change, including
        // scored and table programs indexed by width on other backends.
        if (retain_ && cohort_epoch_ != launch_epoch()) {
            invalidate_cohort_width_graphs();
            cohort_epoch_ = launch_epoch();
        }
        const exec::GraphRouteScope route(full_step ? exec::GraphRoute::decode_full_step :
            key.step == exec::CohortStepClass::mixed ? exec::GraphRoute::mixed :
            std::is_same_v<typename Graphs::DeviceRow, exec::CohortTableRow>
                ? exec::GraphRoute::cohort_wide : exec::GraphRoute::cohort);
        const auto capture = [&] {
            struct Leave {
                std::optional<ResidentCohortLanes>& active;
                ~Leave() { active.reset(); }
            } leave{cohort_lanes_};
            cohort_lanes_ = make_lanes();
            model_.clear_flags();
            work();
        };
#if defined(__HIPCC__)
        (void)scored;
        return graphs.try_launch(stream_, enabled && cohort_step_graphs_, model_.host_taps_off(), block, capture, key);
#else
        return graphs.try_launch(stream_, enabled && cohort_step_graphs_, model_.host_taps_off(), block, capture, key, scored);
#endif
    }

    [[nodiscard]] auto& decode_cohort_graphs() noexcept { return cohort_graphs_; }

#if defined(__HIPCC__)
    using WideCohortGraphs = exec::CohortTableGraphs;
#else
    using WideCohortGraphs = exec::BoundWidthStepGraphs<exec::CohortProgramKey, true, true>;
#endif
    [[nodiscard]] auto& wide_cohort_graphs(unsigned capacity) {
        if (!wide_cohort_graphs_) {
            wide_cohort_graphs_ = std::make_unique<WideCohortGraphs>(capacity);
            if (decode_advance_enabled()) wide_cohort_graphs_->use_external_upload();
        }
        return *wide_cohort_graphs_;
    }

#if !defined(__HIPCC__)
    void drop_warm_cohort_program(unsigned width, unsigned largest_retained) noexcept {
        if (width > exec::kStepMaskRows) {
            if (largest_retained <= exec::kStepMaskRows) wide_cohort_graphs_.reset();
            else wide_cohort_graphs_->erase(width);
        } else {
            cohort_graphs_.erase(width);
            if (largest_retained == 0U) {
                cohort_graphs_.release_input();
                graph_.release_input();
            }
        }
    }
#endif

    [[nodiscard]] const auto* wide_cohort_programs() const noexcept { return wide_cohort_graphs_.get(); }
    [[nodiscard]] const auto* mixed_programs() const noexcept { return mixed_graphs_.get(); }

    [[nodiscard]] auto& mixed_graphs(unsigned capacity) {
        if (!mixed_graphs_) mixed_graphs_ = std::make_unique<exec::CohortTableGraphs>(capacity);
        return *mixed_graphs_;
    }

    [[nodiscard]] const session::StepDescriptor* capture_descriptor() const noexcept {
        if (pair_ && pair_->recording) return pair_->recording;
        return graph_.capture_descriptor();
    }

    // Device position of the first row of the chunk being captured (the one-row step's descriptor, or the first row of a
    // captured verify window); null when the chunk runs eagerly. Row r of the chunk is at *position + r.
    [[nodiscard]] const std::uint32_t* capture_position() const noexcept {
        if (const auto* step = capture_descriptor()) return &step->position;
        if (window_lanes_) return window_position_;
        return prefill_capture_position();
    }

    // Verify window program: the K rows of one staged verify window of one sequence (StepBlock row r = the window's row r:
    // its id, position first + r and the sequence's slot), captured once per K and replayed for any position. Inside the
    // capture the attention store + flash run the device-resolved lanes form (every lane at its own position on the
    // sequence's caches: the bind_lane / flash_body of the eager lanes launch, so the same bits), the position-scaled
    // clips and the draft tap store read *capture_position() + row, the embedding reads the ids from the block; every
    // other stage is position-free (fixed addresses). The decoder sets the program around its staged verify append.
    // KV addresses used through the slot directory can vary per replay. The serial convolution,
    // tape copies, tap plane and choice of head remain physical operands of a captured window.
    struct WindowBinding {
        ResidentWindowGeometry geometry;
        const float* history;
        const float* tape;
        const std::uint16_t* taps;
        unsigned tape_rows;
        unsigned pick_rows;
        bool lanes_screened;
        bool screened;
        bool taped{};
        ResidentCompactWeights compact{};
        core::LowBitArithmetic arithmetic{};
        bool alternate_experts{};
#if !defined(__HIPCC__)
        unsigned attention_context_band{};
#endif
        bool operator==(const WindowBinding&) const = default;
    };
    [[nodiscard]] bool admits_resident_window() const noexcept {
        return model_.host_taps_off() && model_.stable_weights();
    }
    using ResidentWindowSubmit = std::function<void(const std::function<void()>&)>;
    struct WindowProgram {
        WindowBinding binding;
        exec::StepBlock block;
        ResidentCohortLanes lanes;
        exec::StepBlock* resident_block = nullptr;
        const ResidentWindowSubmit* resident_submit = nullptr;
        const std::function<void()>* resident_finish = nullptr;
        bool resident_checkpoint = false;
        bool pack_dense = false;
    };
    void set_window_program(const WindowProgram* program) noexcept {
        window_program_ = program;
        window_replayed_ = false;
    }
    [[nodiscard]] exec::StepBlock* window_block() {
        return window_program_ && window_program_->resident_block ? window_program_->resident_block : window_graphs_.block();
    }
    [[nodiscard]] bool captures_window_checkpoint() const noexcept {
        return window_program_ && window_program_->resident_checkpoint;
    }
    [[nodiscard]] bool window_capturing() const noexcept { return window_lanes_ != nullptr; }
    [[nodiscard]] bool window_replayed() const noexcept { return window_replayed_; }

    [[nodiscard]] bool packs_resident_verify_dense() const noexcept {
        return window_lanes_ && window_program_ && window_program_->pack_dense;
    }
#if !defined(__HIPCC__)
    [[nodiscard]] const device::Profile* resident_verify_dense_profile() const noexcept {
        return resident_verify_profile_.units != 0U ? &resident_verify_profile_ : nullptr;
    }
#endif
    // Window programs that ran so far (monotonic): window_replayed() is cleared with the program when the append ends,
    // so a reader after the append (the identity fixture) counts runs here.
    [[nodiscard]] std::uint64_t window_runs() const noexcept { return window_runs_; }
    [[nodiscard]] const auto& window_graphs() const noexcept { return window_graphs_; }

    // session::RowAppendState::append offers a taped staged window here (after its eager checkpoints). False: nothing
    // ran (no program set, graphs off, a host tap, or this width declined); the work then runs eagerly.
    template <class Work>
    bool try_window_graph(session::KvAppendChunk chunk, Work& work, bool taped) {
        window_replayed_ = false;
        const auto decline = [](exec::WindowDecline reason) {
            exec::record_window_decline(reason);
            return false;
        };
        if (!step_graphs_ && (!window_program_ || !window_program_->resident_submit))
            return decline(exec::WindowDecline::replay_off);
        if (!window_program_) return decline(exec::WindowDecline::no_binding);
        if (window_program_->block.h.rows != chunk.rows) return decline(exec::WindowDecline::row_mismatch);
        if (!admits_resident_window() || !model_.admits_window_rows(chunk.rows, taped))
            return decline(exec::WindowDecline::unsupported);
        const auto& program = *window_program_;
#if !defined(__HIPCC__)
        if (program.pack_dense && resident_verify_profile_.units == 0U) {
            int units = 0;
            device::native::check(cudaDeviceGetAttribute(&units, cudaDevAttrMultiProcessorCount,
                                  device::native::current_device()), "query resident verify SM count");
            resident_verify_profile_.units = static_cast<unsigned>(std::max(units, 0));
        }
#endif
        // The host route of the replayed window (finish reads its flags); the capture's start_chunk sets the same one.
        model_.prepare_route(chunk.rows, ResidentAppendKind::verify);
#if !defined(__HIPCC__)
        attn::DecodeRequestShape attention_requests{};
        if (decode_attention_planning_) {
            // An external draft graph owns its capture key. Size that plan to
            // the registered cache extent and let the device trim the splits.
            if (program.resident_submit) attention_requests.add(chunk.rows);
            else attention_requests.add(chunk.rows, chunk.first_position);
        }
#endif
        const auto enqueue = [&] {
            auto lanes = program.lanes;
            auto* block = window_block();
            lanes.lanes = exec::step_lane_view(block, lanes.lanes.entries, lanes.lanes.slots, chunk.rows);
#if !defined(__HIPCC__)
            if (decode_attention_planning_) {
                lanes.attention_requests = attention_requests;
                // The device draft may shorten its valid prefix or clear the
                // entire window while the verify program keeps its width.
                lanes.attention_full_window = program.resident_block == nullptr;
            }
#endif
            struct Leave {
                const ResidentCohortLanes*& active;
                ~Leave() { active = nullptr; }
            } leave{window_lanes_};
            window_position_ = &block->row[0].position;
            window_lanes_ = &lanes;
            model_.clear_flags();
            work();
        };
        if (program.resident_submit) {
            (*program.resident_submit)(enqueue);
            exec::record_window_admission();
            return true;
        }
        auto binding = program.binding;
        binding.taped = taped;
        binding.alternate_experts = alternate_experts_;
#if !defined(__HIPCC__)
        if (attention_requests.graph_key() != 0U) binding.attention_context_band = attention_requests.context_band();
#endif
        const exec::GraphRouteScope route(exec::GraphRoute::window);
#if defined(__HIPCC__)
        binding.compact = model_.compact_weight_format();
        if (binding.compact != ResidentCompactWeights::incumbent)
            binding.arithmetic = model_.lowbit_arithmetic();
        bool ran = true;
        if (pair_) {
            auto& bindings = pair_->windows;
            const auto it = std::find(bindings.begin(), bindings.end(), binding);
            const auto key = 1U + static_cast<std::uint64_t>(it - bindings.begin());
            if (it == bindings.end()) bindings.push_back(binding);
            window_graphs_.submit_external(stream_, program.block, [&](const auto& record) {
                pair_->submit(key, chunk.rows, record);
            }, enqueue);
        } else {
            ran = window_graphs_.try_launch(stream_, true, true, program.block, enqueue, binding,
                                            !prewarmed_windows_only_);
        }
#else
        const bool ran = window_graphs_.try_launch(stream_, true, true, program.block, enqueue, binding);
#endif
        window_replayed_ = ran;
        window_runs_ += ran ? 1U : 0U;
        if (!ran) return decline(exec::WindowDecline::unavailable);
        exec::record_window_admission();
        return true;
    }

    template <class Work>
    bool try_step_graph(session::KvAppendChunk chunk, Work& work) {
        // Layout and workspace addresses are fixed for this backend's lifetime. A route tap and the
        // order-null gate perform host-synchronous reads and writes.
        // An append that is not the one-row decode step (a prompt chunk, the kept rows a partial verify commit replays)
        // runs eagerly and leaves the captured step as it is: it binds no other address, and every setting a capture
        // depends on drops the graph where it changes (levers, low-bit arithmetic, the screened head, slot resets).
        // Without this, every verify replay of a drafting run made the next plain step capture again.
        step_replayed_ = false;
        if (!step_token_) {
            model_.clear_flags();
            return false;
        }
        if (retain_ && scalar_epoch_ != launch_epoch()) {
            graph_.invalidate();
            scalar_epoch_ = launch_epoch();
        }
        model_.prepare_route(chunk.rows, ResidentAppendKind::decode);
        // The scalar append body starts the chunk and clears status before
        // embedding. Replay that prologue once per token.
#if defined(__HIPCC__)
        // A host-driven step publishes its descriptor in the graph. A
        // device-side successor publishes directly to the live descriptor.
        const bool capture_upload = step_advance_ == nullptr;
#else
        constexpr bool capture_upload = false;
#endif
#if defined(__HIPCC__)
        const bool full_step = hip_full_step_graph_enabled();
        const auto captures = graph_.instantiations();
        const auto nodes = graph_.submissions().nodes;
#else
        constexpr bool full_step = false;
#endif
        const exec::GraphRouteScope route(full_step ? exec::GraphRoute::decode_full_step : exec::GraphRoute::plain);
        if (pair_) {
            if (chunk.rows != 1U || step_advance_ || !admits_resident_window())
                throw std::logic_error("invalid paired scalar replay");
            const auto* descriptor = pair_->step.device_data();
            *pair_->step.staging() = {chunk.first_position, *step_token_};
            pair_->submit(0U, chunk.rows, [&] {
                struct Leave {
                    const session::StepDescriptor*& active;
                    ~Leave() { active = nullptr; }
                } leave{pair_->recording};
                pair_->recording = descriptor;
                pair_->step.enqueue(stream_, 1U);
                work();
            });
            step_replayed_ = true;
            return true;
        }
        if (graph_.try_launch(stream_, step_graphs_, chunk.rows, true, model_.host_taps_off(),
                              {chunk.first_position, *step_token_}, work, capture_upload)) {
#if defined(__HIPCC__)
            if (full_step && graph_.instantiations() != captures)
                HipFullStepReceipt::capture("decode", chunk.rows, chunk.rows, graph_.submissions().nodes - nodes);
            else if (!full_step)
                scalar_full_step_receipt_.decline("decode", exec::FullStepDecline::forward_graphs_off, chunk.rows);
#endif
            step_replayed_ = true;
            return true;
        }
#if defined(__HIPCC__)
        using enum exec::FullStepDecline;
        scalar_full_step_receipt_.decline("decode", !full_step ? forward_graphs_off :
            !step_graphs_ || !model_.host_taps_off() ? route_unavailable : capture_unavailable, chunk.rows);
#endif
        model_.clear_flags();
        return false;
    }

    bool abandon_capture() noexcept;
    // Only a plain prompt may preserve the scalar program. Head, slot,
    // arithmetic and workspace changes still invalidate unconditionally.
    void begin_prompt() {
        if (!retain_ || !model_.stable_weights() || !model_.host_taps_off() || scalar_epoch_ != launch_epoch())
            graph_.invalidate();
    }
    // The verify window programs are position-free like the cohort
    // programs (row positions and the slot come from the step block, every other address is fixed for this backend's
    // lifetime), so they stay captured across requests; a change of levers, head form or low-bit arithmetic still drops
    // them through abandon_capture / reset_step_graph.
    bool abandon_step_capture() noexcept {
        // The paired step, like the verify programs, reads a live descriptor.
        // Its external binding remains fixed until explicitly invalidated.
        graph_.invalidate();
        return false;
    }

    // Decode expert form this backend was built with (packed one-row form or the grouped tile kernel).
    void with_decode_overlap(serve::DecodeOverlap& overlap, const serve::DecodeOverlap::Forward& forward);

    [[nodiscard]] serve::DeviceSideStream& side_stream() noexcept { return decode_readback_.side_stream(); }

    [[nodiscard]] bool has_decode_overlap() const noexcept { return decode_overlap_ != nullptr; }

    [[nodiscard]] bool advances_greedy() const {
#if defined(__HIPCC__)
        if (!hip_resident_decode_advance_enabled()) return false;
#endif
        return decode_overlap_ && decode_overlap_->advances_greedy() && model_.stable_weights();
    }

    // Only the one-row append uses the implicit finish hook. The packed decode
    // path has an explicit completion callback at its append transaction.
    using Advance = std::function<bool()>;
    void set_step_advance(const Advance* advance) noexcept { step_advance_ = advance; }
    [[nodiscard]] auto* step_replay_descriptor() noexcept { return graph_.replay_descriptor(); }
    void replay_device_step() { graph_.replay_device_descriptor(stream_, 1U); }

    [[nodiscard]] std::size_t decode_status_capacity() { return model_.status_capacity() + 1U; }

    template <class Work>
    void publish_and_advance(Work&& work) {
        const std::span<const unsigned> flags = model_.active_flags();
        work(flags, model_.auxiliary_status());
    }

    void validate_decode_status(std::span<const unsigned> flags, unsigned auxiliary) {
        model_.validate_finish(flags, auxiliary);
    }

    void prepare_overlap() noexcept {
        if (decode_overlap_) decode_overlap_->prepare_next();
    }

    void finish();

    // The head reads the final hidden rows and owns its own reply/status.
    // Layer flags can travel while that independent epilogue runs.
    template <class Head>
    void finish_after(Head head) {
        if constexpr (std::is_same_v<Head, DeviceDecodeReadback::NoMainWork>) {
            if (const auto* advance = std::exchange(step_advance_, nullptr); advance && (*advance)()) return;
        }
        step_stage(StepStage::head, stream_);  // head and status reply (budget clock only)
        step_family(StepFamily::head, stream_);
        if (window_program_ && window_program_->resident_finish) {
            head();
            (*window_program_->resident_finish)();
            return;
        }
        const auto status = model_.active_flags();
        const auto active = status.size();
        if (decode_overlap_) {
            const auto* auxiliary = model_.auxiliary_status();
            decode_readback_.submit(stream_, active + (auxiliary != nullptr),
                [&](auto staging, auto copy) {
                    copy(staging.first(active), status.data());
                    if (auxiliary) copy(staging.last(1U), auxiliary);
                }, head, [&] { prefill_.mark_status(); });
            decode_overlap_->prepare_next();
            const auto reply = decode_readback_.receive();
            model_.validate_finish(reply.first(active), auxiliary ? reply.back() : 0U);
            return;
        }
        head();
        if (prefill_.active() && resident_prefill_pinned()) {
            const auto* auxiliary = model_.auxiliary_status();
            if (decode_readback_.reserve(model_.status_capacity() + 1U)) {
                decode_readback_.submit(stream_, active + (auxiliary != nullptr), [&](auto staging, auto copy) {
                    copy(staging.first(active), status.data());
                    if (auxiliary) copy(staging.last(1U), auxiliary);
                }, DeviceDecodeReadback::NoMainWork{}, [&] { prefill_.mark_status(); });
                const auto reply = decode_readback_.receive();
                model_.validate_finish(reply.first(active), auxiliary ? reply.back() : 0U);
                return;
            }
        }
        std::array<unsigned, Model::inline_status_words> storage{};
        if (active > storage.size() && host_flags_.size() < active) host_flags_.resize(active);
        const auto flags = active > storage.size() ? std::span<unsigned>(host_flags_).first(active) : std::span<unsigned>(storage).first(active);
        device::native::copy(flags.data(), status.data(), flags.size_bytes(), device::native::device_to_host, stream_);
        unsigned auxiliary_failure = 0U;
        if (const auto* auxiliary = model_.auxiliary_status())
            device::native::copy(&auxiliary_failure, auxiliary, sizeof(auxiliary_failure),
                                 device::native::device_to_host, stream_);
        prefill_.mark_status();
        device::native::synchronize(stream_);
        model_.validate_finish(flags, auxiliary_failure);
    }

    template <class T>
    void copy(std::span<const T> input, std::span<T> output) {
        if (input.size() != output.size()) throw std::invalid_argument("resident forward: incompatible copy rows");
        if (input.data() == output.data()) return;
        device::native::copy(output.data(), input.data(), input.size_bytes(), device::native::device_to_device, stream_);
    }

private:
    void reset_decode_graphs() noexcept;

    struct PairPrograms {
        ForwardGraphInput<session::StepDescriptor> step;
        const session::StepDescriptor* recording = nullptr;
        std::vector<WindowBinding> windows;
        std::function<void(std::uint64_t, unsigned, const std::function<void()>&)> submit;
        std::function<void()> clear;
    };
    void invalidate_pair() noexcept {
        if (!pair_) return;
        pair_->clear();
        pair_->windows.clear();
    }

    std::unique_ptr<PairPrograms> pair_;
    Model& model_;
    device::native::Stream stream_;
    bool step_graphs_;
    bool retain_ = retain_forward_graphs();
    std::uint64_t scalar_epoch_ = launch_epoch();
    std::uint64_t cohort_epoch_ = launch_epoch();
    bool cohort_step_graphs_ = false;
    bool alternate_experts_ = false;
    std::optional<unsigned> step_token_;
    std::vector<unsigned> host_flags_;
    DeviceDecodeReadback decode_readback_;
    ResidentPrefillPrograms prefill_;
    ResidentPagedAttention paged_attention_;
    DecodeOverlap* decode_overlap_ = nullptr;
    const Advance* step_advance_ = nullptr;
#if defined(__HIPCC__)
    exec::KeyedWidthStepGraphs<exec::CohortProgramKey, exec::kWidthGraphCacheEntries> cohort_graphs_;
#else
    exec::BoundWidthStepGraphs<exec::CohortProgramKey, false, true> cohort_graphs_;
#endif
    std::unique_ptr<WideCohortGraphs> wide_cohort_graphs_;
    std::unique_ptr<exec::CohortTableGraphs> mixed_graphs_;
    std::optional<ResidentCohortLanes> cohort_lanes_;  // set while a cohort is captured or submitted eagerly
    bool speculative_round_lanes_ = false;
#if defined(__HIPCC__)
    exec::KeyedWidthStepGraphs<WindowBinding, 2U * exec::kWidthGraphCacheEntries> window_graphs_{
        exec::GraphRows::inclusive_window, exec::kWidthGraphCacheEntries};
#else
    exec::BoundWidthStepGraphs<WindowBinding> window_graphs_{exec::GraphRows::inclusive_window};
#endif
    const WindowProgram* window_program_{};        // set by the decoder around a staged verify append
    bool prewarmed_windows_only_{};
    bool window_capture_suspended_{};
#if !defined(__HIPCC__)
    device::Profile resident_verify_profile_{};
#if !defined(__HIPCC__)
    bool decode_attention_planning_ = false;
#endif
#endif
    const ResidentCohortLanes* window_lanes_{};        // set while a verify window program is captured
    const std::uint32_t* window_position_{};       // device position of the window's first row
    bool window_replayed_{};
    std::uint64_t window_runs_{};
    device::native::StepGraph graph_;
#if defined(__HIPCC__)
    HipFullStepReceipt scalar_full_step_receipt_;
#endif
    bool step_replayed_{};
};

}  // namespace strix::serve
