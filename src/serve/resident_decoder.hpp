#pragma once

#if defined(__HIPCC__)
#include "strix/serve/step_family_timer_device.hpp"
#include "strix/hip_token_sampling_device.hpp"
#else
#include "strix/cuda/token_sampling_device.hpp"
#endif
#include "strix/serve/device_sampled_windows.hpp"
#include "strix/serve/mixed_verify.hpp"
#include "strix/serve/paged_prefix.hpp"
#include "strix/serve/resident_dense_policy.hpp"
#include "strix/serve/resident_lowbit_calibration.hpp"
#include "strix/serve/resident_decode_step.hpp"
#include "serve/resident_async_decode.hpp"
#include "serve/resident_forward_programs.hpp"
#include "strix/serve/mixed_forward.hpp"
#include "serve/resident_upload.hpp"
#include "strix/serve/resident_kv.hpp"
#include "strix/serve/resident_lane_pool.hpp"
#include "serve/resident_head.hpp"
#include "serve/resident_attention_split.hpp"
#include "strix/weight/formats/microscaled_encode.hpp"
#include "strix/engine_profile.hpp"

#include "core/resident_greedy.hpp"
#include "core/cohort_greedy_prefix.hpp"
#include "moe_core/grouped_w4a4.hpp"
#include "strix/lowprec/expert_batch_decode.hpp"
#include "strix/profile/decline.hpp"
#include "strix/weight/levers.hpp"
#include "serve/speculative_round.hpp"
#include "serve/speculative_target_preview.hpp"
#include "serve/resident_sampled_round.hpp"

#if defined(__HIPCC__)
#include "core/gemv_rows.hpp"
#include "core/hip_screened_head.hpp"
#include "core/lowprec_hip/q6p32.hpp"
#include "moe_core/microscaled_r1.hpp"
#include "serve/resident_dense_rows.hpp"
#include "strix/serve/packed_head_width.hpp"
#else
#include "cuda/core/head_argmax.cuh"
#include "cuda/core/head_screened.cuh"
#endif

#include "strix/exec/cohort_programs.hpp"
#include "strix/head_argmax.hpp"
#include "strix/logit_rows.hpp"
#include "strix/quality/scl.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/cohort_pass_limits.hpp"
#include "strix/serve/cycle_receipt.hpp"
#include "strix/serve/proposal_depth.hpp"
#include "strix/serve/prefill_group.hpp"
#include "strix/exec/verify_program.hpp"
#include "strix/session/kv.hpp"
#include "strix/session/slot_rows.hpp"
#include "strix/spec/dflash/packed_projector.hpp"
#include "strix/spec/dflash/shortlist_head.hpp"
#include "strix/spec/round_receipt.hpp"
#include "strix/spec/verify/resident_block_policy.hpp"

#if !defined(__HIPCC__)
#include "cuda/core/step_inputs.cuh"
#include "strix/core/rows.hpp"
#endif

#include <algorithm>
#include <array>
#include <filesystem>
#include <functional>
#include <bitset>
#include <cmath>
#include <cstdio>
#include <bit>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace strix::moe { class RouteTap; }
namespace strix::session { struct EmbedSplice; }
namespace strix::weight::calib { class MomentSet; }

namespace strix::spec {
template <class Decoder> class ResidentDFlashTarget;
template <class Decoder> class ResidentDSparkTarget;
}  // namespace strix::spec

namespace strix::serve {

namespace resident_detail {

#if defined(__HIPCC__)
using NativeSampler = HipTokenSamplerDevice;
#else
using NativeSampler = CudaTokenSamplerDevice;
#endif

struct PinnedLogitsDeleter {
    void operator()(float* address) const noexcept {
#if defined(__HIPCC__)
        (void)hipHostFree(address);
#else
        (void)cudaFreeHost(address);
#endif
    }
};
}  // namespace resident_detail

// One unpadded token stream, bound to the selected device and stream for its
// lifetime. All checkpoint tensors and live cache slots stay on the device.
// The owner is serial. Calls return after the stream and state commit finish.
template <class Binding>
class ResidentDecoder {
    using Model = Binding;
    using Backend = typename Model::Backend;
    using Programs = typename Backend::Programs;
    using WindowProgram = typename Programs::WindowProgram;
    using SessionPlan = typename Model::SessionPlan;
    using AppendState = session::KvStore::RowAppendState<SessionPlan>;
    using AppendGroup = typename AppendState::AppendGroup;
    using Forward = typename Model::Forward;
    using ForwardWorkspace = typename Model::ForwardWorkspace;
    using TapPlan = typename Model::TapPlan;
    using HeadReason = typename Model::HeadReason;
    using WeightPlan = typename Model::WeightPlan;
    using Weights = typename Model::Weights;
    using TargetTensorWeights = typename Model::TargetTensorWeights;
    using LowBitTiming = typename Model::LowBitTiming;
    using ConstRows = std::span<const float>;
    using MutableRows = std::span<float>;

    struct Top2Read {
        const quality::scl::Params& policy;
        std::span<float> scores;
        quality::scl::Top2 top{};
    };

public:
    using ModelBinding = Binding;  // the model the shared binders of this decoder read constants from
    using HeadSelection = typename Model::HeadSelection;
    using LowBitRows = typename Model::LowBitRows;
    using TensorFormats = typename Model::TensorFormats;
    using IntegerSelection = typename Model::IntegerSelection;
#if defined(__HIPCC__)
    using DenseProjection = typename Model::DenseProjection;
    using AttentionProjectedPolicy = typename Model::AttentionProjectedPolicy;
#endif
    static constexpr unsigned kMaxVerifyRows = Model::max_verify_rows;
#if defined(__HIPCC__)
    // Rows of one packed cohort decode pass (served route lever, decode_slots_served): the HIP dense rows family keeps
    // its one-row body up to gemv_rows::max_rows rows and runs the tile GEMM past it.
    static constexpr unsigned kCohortPassRows = core::gemv_rows::max_rows;
    static_assert(kCohortPassRows <= moe_core::microscaled_r1::kMaxLaunchRows);
    static constexpr unsigned kMixedVerifyPassLimit = kCohortPassRows;
    static constexpr unsigned kMixedVerifyWidePassLimit = exec::kCohortTableMaxRows;
#else
    static constexpr unsigned kMixedVerifyPassLimit = std::min(cuda_core::kMaxShortRows, exec::kStepMaskRows);
    static constexpr unsigned kMixedVerifyWidePassLimit = exec::kCohortTableMaxRows;
#endif
    // Multi-row score buffers (cohort lanes, verify rows) start every row on the shared head pitch.
    static constexpr std::size_t kLogitPitch = resident_logit_pitch(Backend::kBackendHip, Model::hidden_width,
                                                                    Model::output_vocabulary, Model::vocabulary);
    static_assert(kLogitPitch >= Model::output_vocabulary &&
                  kLogitPitch * sizeof(float) % ::strix::head::kLogitRowAlignmentBytes == 0U,
                  "every score row starts on the shared head alignment");
    using Rows = std::span<const unsigned>;
    // all: the window's picks; scores: some reader (EngineVerifyTarget's observer, sampled verification) also reads its
    // rows' final scores. Only the verify rows lever's level 2 tells them apart (a lanes screened pick writes no scores).
    enum class LogitRows { all, scores };
    // The resident EXACT screened greedy head of this backend (same plan, core/screened_head_plan.hpp).
#if defined(__HIPCC__)
    using Screen = core::hip_screened_head::ResidentScreen;
#else
    using Screen = ::strix::cuda::core::head_screened::ResidentScreen;
#endif

    // tail_rows: prefill() lets its final chunk take up to tail_rows rows beyond max_chunk_rows when that keeps the
    // bits of the greedy schedule (Model::prefill_tail_rows: the tail takes the same route forms in both schedules and
    // the enlarged chunk passes the device admission); otherwise the tail is dropped and the greedy chunks run. The
    // device chunk capacity is max_chunk_rows + the admitted tail. Only the HIP routes are qualified; CUDA keeps
    // greedy chunks.
    // The served route runs the same policy as the command line. It interprets tail_rows as a capacity
    // and lets each call absorb its actual remainder within the model's admitted row sizes
    // (call_tail_rows; CUDA: none), and HIP cohorts run packed passes (decode_slots_served; a packed CUDA decoder runs
    // packed cohort rows on either route). Without it every path is the incumbent one.
    ResidentDecoder(const std::string& checkpoint, unsigned max_positions, unsigned max_chunk_rows,
                        bool packed_decode = false, bool step_graphs = Backend::default_step_graphs,
                        weight::RoleStorage storage = {}, unsigned verify_rows = 0U,
                        bool capture_draft_taps = false, unsigned decode_rows = 1U, unsigned tail_rows = 0U,
                        bool narrow_experts = false, bool controller_one_plane = false, bool served_route = false,
                        LowBitRows lowbit = {}, unsigned slot_capacity = 0U,
                        bool wide_verify = false, bool explicit_packed_cohort = false,
                        kv::Form kv_form = kv::Form::bf16, unsigned kv_host_tail_rows = 0U, bool sp3_experts = false,
                        unsigned cold_layers = 0U, unsigned mixed_verify_rows = 0U, bool paged_kv = false,
                        TensorFormats tensor_formats = {},
                        weight::microscaled::Nvfp4ScaleSearch narrow_policy = weight::microscaled::Nvfp4ScaleSearch::mse_radius2,
                        const std::filesystem::path& affine_dir = {}, bool resident_draft_window = false,
                        bool wide_serve = false, bool keep_checkpoint_experts = false,
                        ResidentHeadScreenPolicy head_screen_policy = {});

    ~ResidentDecoder();

    // Screened-head lever (mini_screened_head), set once after construction through configure_mini_decoder (or the
    // CUDA step program's load). CUDA: selected -> the EXACT screened head (cuda/core/head_screened.cuh) over the BF16
    // head is built now; a compact (Q8_0) head or a plane that cannot be built keeps the full head. Greedy picks that
    // return no score row then run it, including greedy verify and cohort batches that fit the screen.
    // Scored requests can use the full head. HIP keeps its own binding (built with the decoder unless
    // STRIX_SCREENED_HEAD=0) and ignores the lever. Returns the effective head and reports it.
    HeadSelection set_screened_head(bool selected) {
#if defined(__HIPCC__)
        static_cast<void>(selected);
#else
        backend_.programs().abandon_capture();
        backend_.programs().invalidate_width_graphs();
        screened_graph_ = false;
        screen_.reset();
        if (selected && head_policy().fixed_int8())
            profile::record_decline({"head-packed-screen", "on", "off", profile::DeclineOrigin::conflict,
                std::string(head_policy().fixed_identity()), "the screen and the fixed tensor head accumulate differently"},
                std::cerr);
        head_ = Model::select_head(selected && !head_policy().fixed_int8() &&
                                   (!uses_packed_screen_weights() || admit_packed_candidate_head()),
                                   [&] { return build_screen(); });
#endif
        std::cerr << Model::log_name << " head " << Model::head_field(head_);
        if (head_.screened && screen_) {
            std::cerr << " plane_mib " << (screen_->device_bytes() >> 20U);
            if (const auto* tiered = screen_->tiered()) {
                const auto& layout = tiered->image().layout;
                std::cerr << " greedy_plane " << core::tiered_head::identity << " hot_rows " << layout.hot
                          << " shortlist " << layout.shortlist;
            }
#if defined(__HIPCC__)
            else if (!uses_packed_screen_weights()) std::cerr << " plane_bits " << screen_->plane_bits();
#endif
            if (uses_packed_screen_weights())
                std::cerr << " candidate_format " << tensor_weights_->head->matrix().storage.name
                          << " identity " << core::screened_head_plan::kPackedCandidateIdentity;
#if defined(__HIPCC__)
            if (has_w6_head()) std::cerr << " screen_lane_limit " << packed_head_screen_lane_limit();
#endif
        }
        std::cerr << '\n';
        return head_;
    }
    [[nodiscard]] HeadSelection head() const noexcept { return head_; }
    // The slot budget can reclaim an optional plane before serving. HIP's
    // incumbent BF16 binding retains its existing allocation policy.
    [[nodiscard]] std::uint64_t screen_device_bytes() const noexcept {
        return screen_ && (head_.reason == HeadReason::lever || packed_head_screen_active()) ? screen_->device_bytes() : 0U;
    }
    void release_screen() {
        if (screen_device_bytes() == 0U) return;
        backend_.programs().abandon_capture();
        backend_.programs().invalidate_width_graphs();
        screened_graph_ = false;
        screen_.reset();
        head_ = {false, HeadReason::kv_slot};
        std::cerr << Model::log_name << " head " << Model::head_field(head_) << '\n';
    }
#if defined(__HIPCC__)
    // A vocabulary head evaluated from images this decoder does not own (a bound rot-lut family pack,
    // serve/resident_rot_lut_head.hpp). `project` enqueues the raw FP32 products of `rows` input rows
    // [rows][hidden_width] against the head rows [0, outputs): out[row * outputs + id]; the decoder keeps its own
    // epilogue (the BF16 boundary and softcap of core::enqueue_bf16_head_softcap) and row pitch. Every head
    // projection of the decoder then runs it (project_tensor_head is the one dispatch of the full-score routes): the
    // screened plane and the low-bit rescore read the stored head, so both are released and every pick takes the
    // full scores. Its own numerical identity (`identity`), never the incumbent's; opt-in, bound once at load before
    // a drafter or a program records the head.
    struct HeadOverlay {
        std::function<hipError_t(const float* input, unsigned rows, unsigned outputs, float* out, hipStream_t stream)>
            project;
        std::string identity;
    };
    void bind_head_overlay(HeadOverlay overlay) {
        if (!overlay.project || overlay.identity.empty())
            throw std::invalid_argument("resident decoder: a head overlay needs its launch and its identity");
        backend_.programs().abandon_capture();
        backend_.programs().invalidate_width_graphs();
        screened_graph_ = false;
        screen_.reset();
        rescore_.reset();
        // The lanes picks screen through the plane just released (admit_lanes_pick needs it from here on).
        verify_lanes_pick_ = false;
        served_lanes_pick_ = false;
        head_ = {false, HeadReason::hip_binding};
        head_overlay_.emplace(std::move(overlay));
        std::cerr << Model::log_name << " head " << Model::head_field(head_) << " overlay " << head_overlay_->identity
                  << '\n';
    }
    // Empty: the decoder's own head.
    [[nodiscard]] std::string_view head_overlay_identity() const noexcept {
        return head_overlay_ ? std::string_view(head_overlay_->identity) : std::string_view{};
    }
#endif
    // Block-drafter bindings the target lends its drafters (spec::ResidentDFlashTarget reads them, so the command
    // line and every served lane binding get the same ones): optional images of the drafter's projection matrices
    // (strix/spec/dflash/packed_projector.hpp; kept here, so they outlive every drafter of this target) and the
    // model's shortlist head policy (strix/spec/dflash/shortlist_head.hpp; an unset geometry leaves
    // STRIX_DFLASH_SHORTLIST_HEAD refused). Bound once at load, before a drafter is built.
    struct DraftBindings {
        std::shared_ptr<spec::dflash::PackedProjector> projector;
        spec::dflash::shortlist::Geometry shortlist{};
        spec::dflash::shortlist::PressureConfig pressure{};
        bool shortlist_default = false;  // the model's [drafter.policy.block_shortlist] default_on
    };
    void bind_draft(DraftBindings bindings) noexcept { draft_bindings_ = std::move(bindings); }
    [[nodiscard]] const DraftBindings& draft_bindings() const noexcept { return draft_bindings_; }

    // Greedy picks that ran screened so far (both routes; the CUDA step program counts its screened steps here).
    [[nodiscard]] std::uint64_t screened_picks() const noexcept { return screened_picks_; }
    // Explicit reporting only, outside graph capture and after the last requested step.
    [[nodiscard]] core::tiered_head::Stats tiered_head_stats() const {
        return screen_ && screen_->tiered() ? screen_->tiered()->stats(stream_.get()) : core::tiered_head::Stats{};
    }
    // Verify rows level 2: multi-row picks that ran through the lanes screened head (cohorts and verify windows), and the
    // most rows one such pick screens (0 when the lanes pick is not admitted); wider ones keep the full head.
    [[nodiscard]] std::uint64_t lanes_picks() const noexcept { return lanes_picks_; }
    [[nodiscard]] unsigned lanes_pick_capacity() const noexcept {
#if defined(__HIPCC__)
        return verify_lanes_pick_ ? verify_screen_lanes() : 0U;
#else
        return 0U;
#endif
    }

    // Return the token after the last prompt input. Only that row goes through
    // the output projection. If a later chunk fails after an earlier one
    // committed, retire the session so a retry cannot append the prefix twice.
    [[nodiscard]] unsigned prefill(std::span<const unsigned> prompt, std::span<float> logits = {}) {
        backend_.programs().begin_prompt();
        return append_prefill(slots_.front()->state(), prompt, true, logits);
    }

    // Natural SCL decisions only. Supply one vocabulary row of scratch.
    // decide(result, policy) == keep leaves it untouched. Otherwise it holds
    // the same scores as a full read, before any tap or verifier can reuse them.
    [[nodiscard]] quality::scl::Top2 prefill_top2(std::span<const unsigned> prompt,
            const quality::scl::Params& policy, std::span<float> scores) {
        return append_top2(prompt, ResidentAppendKind::prefill, policy, scores);
    }
    [[nodiscard]] quality::scl::Top2 decode_top2(unsigned token,
            const quality::scl::Params& policy, std::span<float> scores) {
        return append_top2({&token, 1U}, ResidentAppendKind::decode, policy, scores);
    }

    // Pair prefill stage on a visit cut (via strix/pair/first_token.hpp
    // prefill_relay): contiguous appends run visits [first, last) only. A stage after the first finds its window's seam
    // images (the model seam at the first visit) in seam_arena(); a stage before the last leaves them there and projects no head.
    // Each window is the one-node chunk (layers::windows with prefill_tail_for), so every visit sees the same rows.
    void set_visit_range(unsigned first, unsigned last) {
        if (first >= last || last > Model::visits) throw std::invalid_argument("resident decoder: invalid visit range");
        visit_first_ = first;
        visit_last_ = last;
    }
    [[nodiscard]] unsigned prefill_tail_for(std::size_t prompt) const noexcept {
        return served_cli_route_ ? call_tail_rows(prompt) : tail_rows_;
    }
    [[nodiscard]] unsigned prefill_window(std::span<const unsigned> ids, bool pick) {
        backend_.programs().abandon_step_capture();
        auto& state = slots_.front()->state();
        validate_inputs(state, ids, {});
        if (pick && visit_last_ != Model::visits) throw std::logic_error("resident decoder: only the last stage picks");
        return append(state, ids, pick, {});
    }
    // One device running the next stage of the same window (self-cut identity): the frontier steps back over it.
    void reopen_window(unsigned rows) {
        if (visit_last_ == Model::visits) throw std::logic_error("resident decoder: the last stage ends the window");
        slots_.front()->state().reopen_last(rows);
    }
    // Pair window ring: advance the frontier past peer-owned window rows loaded via import_visit_rows.
    void advance_window(unsigned rows) {
        slots_.front()->state().advance_frontier(rows);
    }
    // Device arena of the activation images (image i of a window of `rows` rows at i * rows * Model::hidden_width floats).
    [[nodiscard]] float* seam_arena() noexcept { return activations_.span().data(); }
    void synchronize() { device::native::synchronize(stream_.get()); }
    [[nodiscard]] auto stream() { return stream_.get(); }
    [[nodiscard]] unsigned committed() { return slots_.front()->state().committed(); }
    // One visit's persistent state (session::visit_state_regions at the committed frontier) to / from host bytes.
    [[nodiscard]] std::uint64_t visit_state_bytes(unsigned visit, bool live_ring_only = true) {
        if (layout_.paged() && !live_ring_only) throw std::invalid_argument("paged KV exports only live state");
        return session::visit_state_bytes(layout_, Model::schedule().at(visit), committed(), live_ring_only);
    }
    void export_visit_state(unsigned visit, std::span<std::byte> out, bool live_ring_only = true) {
        move_visit_state(visit, out.data(), out.size(), true, live_ring_only);
    }
    void import_visit_state(unsigned visit, std::span<const std::byte> in, bool live_ring_only = true) {
        move_visit_state(visit, const_cast<std::byte*>(in.data()), in.size(), false, live_ring_only);
    }
    // One visit's handoff state for window [p0, p1) (pair window ring: KV slot spans + full convolution histories).
    [[nodiscard]] std::uint64_t visit_state_row_bytes(unsigned visit, std::uint64_t p0, std::uint64_t p1) {
        return session::visit_state_row_bytes(layout_, Model::schedule().at(visit), p0, p1);
    }
    void export_visit_rows(unsigned visit, std::uint64_t p0, std::uint64_t p1, std::span<std::byte> out) {
        move_visit_rows(visit, p0, p1, out.data(), out.size(), true);
    }
    void import_visit_rows(unsigned visit, std::uint64_t p0, std::uint64_t p1, std::span<const std::byte> in) {
        move_visit_rows(visit, p0, p1, const_cast<std::byte*>(in.data()), in.size(), false);
    }
    // Self-cut identity: every KV slot of the visit (the whole ring / cache, not only the exported rows) and every
    // history row become NaN bf16 / FP32 images, so a read of a slot the relay does not carry shows as a difference.
    void poison_visit_state(unsigned visit) {
        if (layout_.paged()) throw std::logic_error("full-cache poison requires linear KV");
        const auto& layout = layout_.visit(Model::schedule().at(visit));
        auto& slot = *slots_.front();
        const auto planes = slot.planes();
        const auto history = slot.history();
        const std::size_t kv = std::size_t(layout.kv_elements());
        const std::vector<std::uint16_t> nan_kv(kv, std::uint16_t{0xffffU});
        device::native::copy(planes.keys.data() + layout.kv_offset, nan_kv.data(), kv * sizeof(std::uint16_t), device::native::host_to_device, stream_.get());
        device::native::copy(planes.values.data() + layout.kv_offset, nan_kv.data(), kv * sizeof(std::uint16_t), device::native::host_to_device, stream_.get());
        for (std::size_t s = 0; s < layout.convolution_offsets.size(); ++s) {
            const std::vector<float> nan_rows(std::size_t(layout.convolution_elements(s)), std::numeric_limits<float>::quiet_NaN());
            device::native::copy(history.data() + layout.convolution_offsets[s], nan_rows.data(), nan_rows.size() * sizeof(float),
                           device::native::host_to_device, stream_.get());
            device::native::synchronize(stream_.get());
        }
        device::native::synchronize(stream_.get());
    }

    // Prefill whose `splice` rows (e.g. the projected rows of an image) replace the looked-up rows. They pass
    // embed_norm like the token rows: the checkpoint keeps the table and proj_out rows unit-norm and puts the
    // channel profile only in the embed_norm gain. Text rows keep their arithmetic; an empty splice is prefill().
    [[nodiscard]] unsigned prefill_spliced(std::span<const unsigned> prompt, const session::EmbedSplice& splice,
                                   std::span<float> logits = {});
    // The same supplied-row arithmetic on an independent serving slot and bounded prompt piece.
    [[nodiscard]] unsigned prefill_slot_spliced(unsigned slot, std::span<const unsigned> ids, bool first, bool final,
                                               const session::EmbedSplice& splice);
    [[nodiscard]] static constexpr unsigned embed_width() noexcept { return Model::hidden_width; }

#if defined(__HIPCC__)
    // Eager or transport-owned greedy decode and verify. A producer writes native replies
    // on the decoder stream before the ordinary commit fence.
    using EagerHead = std::function<void(const float*, unsigned, HipGreedyRowsReply*, hipStream_t)>;
    void set_eager_head(EagerHead head) {
        if (head && (backend_.programs().step_graphs() || window_programs()) && !backend_.programs().pair_graphs())
            throw std::logic_error("external head requires eager or paired programs");
        if (backend_.programs().pair_graphs()) backend_.programs().invalidate_step_graph();
        eager_head_ = std::move(head);
    }
#endif
    // External stateless head on a dedicated eager session. The returned device
    // row remains valid until the next append. Never replay a graph with a bound head.
    [[nodiscard]] std::span<const float> decode_hidden(unsigned token) {
        if (backend_.programs().step_graphs() || visit_first_ != 0U || visit_last_ != Model::visits)
            throw std::logic_error("external head requires full eager decode");
        auto& state = slots_.front()->state();
        const std::span<const unsigned> ids{&token, 1U};
        validate_inputs(state, ids, {});
        (void)append(state, ids, false, {}, ResidentAppendKind::decode);
        return last_hidden_rows(1U);
    }

    [[nodiscard]] unsigned decode(unsigned token, std::span<float> logits = {}) try {
        auto& state = slots_.front()->state();
        const std::span<const unsigned> ids{&token, 1U};
        validate_inputs(state, ids, logits);
        return append(state, ids, true, logits, ResidentAppendKind::decode);
    } catch (...) {
        backend_.programs().abandon_capture();
        throw;
    }

    // Independent serving lanes. Slot 0 is also the single-session slot used by
    // prefill/decode/verify above. The opt-in mixed route adds bounded tap planes to its other slots.
    [[nodiscard]] std::uint64_t slot_bytes() const {
        const auto tap_bytes = TapPlan::elements(cohort_tap_rows_) * sizeof(std::uint16_t);
        const auto draft_bytes = cohort_tap_rows_ == 0U ? 0U : cohort_drafter_bytes_;
        return layout_.device_kv_bytes() + layout_.convolution_bytes() +
               slot_tape_elements() * sizeof(float) + tap_bytes + draft_bytes;
    }
    // slot zero's KV directory, state and taps already exist at admission.
    // Its mixed rollback scratch and per-lane drafter ring are still lazy.
    [[nodiscard]] serve::ResidentSlotFootprint slot_footprint(bool mixed) const {
        auto footprint = layout_footprint(layout_);
        const auto tape = std::max(convolution_tape_.span().size_bytes(),
                                   conv_tape_ ? conv_tape_->span().size_bytes() : 0U);
        const auto tap_bytes = TapPlan::elements(cohort_tap_rows_) * sizeof(std::uint16_t);
        footprint.first_resident += std::min(slot_tape_elements() * sizeof(float), std::uint64_t{tape}) +
                                    std::min(tap_bytes, draft_taps_.span().size_bytes());
        footprint.bytes = slot_bytes();
        footprint.draft_bytes = tap_bytes + cohort_drafter_bytes_;
        footprint.draft_slots = cohort_draft_slots_;
        if (mixed)
            footprint.bytes += layout_.convolution_bytes() +
                Model::kv_checkpoint_elements() * sizeof(std::uint16_t);
        return footprint;
    }

    [[nodiscard]] std::uint64_t slot_host_kv_bytes() const { return layout_.host_kv_bytes(); }
    // Predict the slot footprint of a held-back chunk before allocating its workspace or verify tapes.
    [[nodiscard]] static serve::ResidentSlotFootprint held_back_slot_footprint(
        unsigned max_positions, unsigned chunk, unsigned lane_rows, kv::Form form,
        unsigned kv_host_tail_rows, bool paged_kv, bool wide) {
        const auto rows = std::max(Backend::checked_chunk_rows(chunk),
                                   Backend::checked_chunk_rows(lane_rows));
        const SessionPlan layout(max_positions, rows, Model::kv_form(form, kv_host_tail_rows, paged_kv),
                                          kv_host_tail_rows, paged_kv ? Model::head_width : 0U,
                                          serve_ring_capacity(wide, kv_host_tail_rows),
                                          paged_kv ? resident_page_rows(true, form, true) : attn::kv_grouped_rows::page_rows);
        return layout_footprint(layout);
    }

    void allocate_slots(unsigned slots);
    void configure_served_slots(unsigned slots);
    void set_resident_device_budget(std::uint64_t bytes) noexcept { resident_device_budget_ = bytes; }
    [[nodiscard]] bool lazy_served_slots() const noexcept { return lazy_served_slots_; }
    // Idle release (lazy only, STRIX_SERVE_KV_RELEASE_IDLE, default on with lazy): release_slot only marks a lane
    // idle; due_idle_slots lists the backed lanes idle for the hold (never slot 0, never a live lane, keep_warm kept)
    // and evict_idle_slots returns them in one batch (one sync, one directory publish, the evicted lanes' window
    // programs only). next_idle_release: when the next held lane becomes due (none: nothing to wait for).
    // `loaded` (some lane live): the loaded hold applies (STRIX_SERVE_KV_LAZY_DEFER; equal to the hold when off).
    [[nodiscard]] std::vector<std::uint32_t> due_idle_slots(std::chrono::steady_clock::time_point now,
                                                            bool loaded = false) const;
    [[nodiscard]] std::optional<std::chrono::steady_clock::time_point> next_idle_release() const {
        if (!release_idle_slots_) return std::nullopt;
        return idle_lanes_.next_due(resident_slots_);
    }
    unsigned evict_idle_slots(std::span<const std::uint32_t> slots, bool loaded = false);
    // strix-lazy-memory/v1: backed lanes and device memory at a named phase (GTT is read from the same snapshot).
    void report_lazy_memory(std::string_view phase) const;
    void report_slot_memory(std::string_view event, unsigned slot = 0U) const;
    // Lazy served slots (STRIX_SERVE_KV_LAZY=1). The cohort prepares a lane before it publishes the request
    // (prepare_served_slot throws ResidentKvCapacityError / DeviceAllocationError for that request only), grows a
    // whole admission wave at once (grow_served_slots: one directory publish, stops at the first lane that does not
    // fit) and returns the startup calibration's lanes (evict_startup_slots). No-ops on eager slots.
    void prepare_served_slot(unsigned slot) { ensure_slot(slot); }
    // Deferred growth (STRIX_SERVE_KV_LAZY_DEFER, default off): admission prefers backed lanes (lazy_defer), and a
    // lane still being prepared by the worker is reported pending (the cohort requeues while anything runs).
    [[nodiscard]] bool lazy_defer() const noexcept { return lazy_defer_; }
    [[nodiscard]] bool lane_pending(unsigned slot);
    [[nodiscard]] const LazyLaneCost& lazy_cost() const noexcept { return lazy_cost_; }
    [[nodiscard]] bool served_slot_backed(unsigned slot) const noexcept {
        return lazy_served_slots_ && slots_.get_if(slot) != nullptr;
    }
    // Lazy slots the startup calibration backed (slot 0 and the kept warm lanes excluded): the lanes
    // evict_startup_slots will return.
    [[nodiscard]] bool startup_slot_evictable(unsigned slot) const noexcept {
        return lazy_served_slots_ && !staged_window_ && slot != 0U && slot < slots_.size() &&
            slots_.get_if(slot) != nullptr && !startup_lane_kept(slot, idle_lanes_.policy().keep_warm);
    }
    unsigned grow_served_slots(std::span<const std::uint32_t> free_lanes, std::uint32_t queued);
    unsigned evict_startup_slots();
    // Background backfill (lazy only, STRIX_SERVE_KV_LAZY_BACKFILL, default on with lazy; lazy_backfill_wave): between
    // forwards, install a finished batch and start the next wave while `live` lanes keep >= 3/4 of the backed lanes busy.
    void backfill_served_slots(std::uint32_t live);
    // Owner thread, between forwards: wait for and install an in-flight backfill batch (CohortBackend::
    // settle_background_lanes; a failed pass's retry then runs with one allocator). Returns the lanes installed.
    unsigned settle_backfilled_slots() {
        if (!backfill_.in_flight()) return 0U;
        const auto start = std::chrono::steady_clock::now();
        const auto installed = adopt_backfilled_slots(true);
        lazy_cost_.backfill_wait_ms += elapsed_ms(start);
        return installed;
    }

    [[nodiscard]] unsigned paged_kv_block_rows() const {
        return layout_.paged() ? layout_.page_groups().front().block_rows : 0U;
    }

    [[nodiscard]] bool supports_kv_recompute() const {
        return layout_.paged() && layout_.kv_form() == kv::Form::bf16 &&
            layout_.host_kv_elements_per_plane() == 0U && !calibrated_decode_;
    }

    // The calibrated image is used only for the admitted decode regime.
    // Ordinary prompt pieces and incumbent wide decode can use their own KV paths.
    void bind_decode_only_weight_routes() noexcept { decode_only_weight_routes_ = true; }

    // The loader identifies a compact image that supports only the group-scale
    // reduction. Its timing lookup cannot select a different eligible form.
    // Returns whether the image was bound, so the loader's route and receipt follow the decoder's decision.
    [[nodiscard]] bool bind_fixed_decode_weight_image() {
        fixed_decode_weight_image_ = calibrated_decode_ &&
            backend_.lowbit_arithmetic() == core::LowBitArithmetic::f16_group_scale &&
            backend_.lowbit_applies(ResidentAppendKind::decode, 1U) &&
            backend_.lowbit_applies(ResidentAppendKind::verify, max_verify_rows());
        if (fixed_decode_weight_image_) lowbit_timing_.reset();
        return fixed_decode_weight_image_;
    }

    [[nodiscard]] bool incumbent_decode_weight_route() const {
        return decode_only_weight_routes_ && !backend_.lowbit_applies(ResidentAppendKind::decode, 1U);
    }

    [[nodiscard]] bool supports_decode_independent_prompt_kv() const {
        return decode_only_weight_routes_ && layout_.kv_form() == kv::Form::bf16 &&
            layout_.host_kv_elements_per_plane() == 0U &&
            paged_kv_block_rows() == attn::kv_grouped_rows::prefix_page_rows;
    }

    void release_slot(unsigned slot);

    void set_cohort_draft_taps(unsigned rows, std::uint64_t drafter_bytes = 0U,
                               unsigned draft_slots = std::numeric_limits<unsigned>::max()) {
        if (slots_.size() > 1U) throw std::logic_error("set per-slot taps before allocating slots");
        cohort_tap_rows_ = rows;
        cohort_drafter_bytes_ = rows == 0U ? 0U : drafter_bytes;
        cohort_draft_slots_ = rows == 0U ? 0U : std::clamp(draft_slots, 1U, slot_capacity_);
    }

    [[nodiscard]] unsigned cohort_draft_slots() const noexcept { return cohort_draft_slots_; }
    [[nodiscard]] unsigned cohort_draft_tap_rows() const noexcept { return cohort_tap_rows_; }

    void bind_speculative_round(serve::SpeculativeRoundDraft* binding) {
        if (!binding) {
            speculative_round_graph_.reset();
            speculative_round_histories_.clear();
        }
        speculative_round_draft_ = binding;
    }

    [[nodiscard]] bool prefers_device_greedy_prefix() const noexcept {
        return speculative_round_draft_ && serve::speculative_graph_lookahead_enabled();
    }


    [[nodiscard]] bool admits_resident_round_inputs(std::size_t stop_ids) const {
        return !speculative_round_allocation_failed_ && !resident_round_launch_failed_ &&
               stop_ids <= core::GreedyPrefixPass::max_stops && admits_speculative_round();
    }

    [[nodiscard]] bool admits_resident_sampled() const {
        return samples_windows_in_round() && !resident_sampled_launch_failed_ && admits_resident_round_inputs(0U);
    }

    [[nodiscard]] bool cohort_draft_ready(unsigned slot, std::uint64_t position) const {
        if (cohort_tap_rows_ == 0U || position == 0U || position > cohort_tap_rows_ || slot >= cohort_draft_slots_)
            return false;
        auto* owner = slots_.get_if(slot);
        const auto* state = owner ? owner->active_state() : nullptr;
        return state && !state->poisoned() && state->committed() == position &&
               (slot != 0U || slot0_taps_complete());
    }

    [[nodiscard]] std::uint64_t slot_prefix_bytes(unsigned slot, std::uint64_t rows) {
        auto* owner = slots_.get_if(slot);
        const auto* state = owner ? owner->active_state() : nullptr;
        if (layout_.kv_form() != kv::Form::bf16 ||
            ((lowbit_timing_ || calibrated_decode_) && !supports_decode_independent_prompt_kv()) ||
            !state || state->poisoned() || state->staged() || rows == 0U ||
            rows % attn::kv_grouped_rows::prefix_page_rows != 0U || rows != state->committed())
            return 0U;
        const auto bytes = owner->retained_page_bytes(static_cast<unsigned>(rows));
        if (bytes == 0U) return 0U;
        return session::add_cache_bytes(bytes, session::add_cache_bytes(sizeof(PrefixImage),
            owner->history().size_bytes() + prefix_taps(slot, static_cast<unsigned>(rows)).size_bytes()));
    }

    [[nodiscard]] std::unique_ptr<const CohortPrefixImage> capture_slot_prefix(unsigned slot, std::uint64_t rows) {
        if (slot_prefix_bytes(slot, rows) == 0U) return {};
        const auto frontier = static_cast<unsigned>(rows);
        auto& owner = *slots_.at(slot);
        const auto history = std::as_bytes(owner.history());
        const auto taps = std::as_bytes(prefix_taps(slot, frontier));
        auto image = std::make_unique<PrefixImage>(this, frontier, owner.capture_pages(frontier),
                                                   history.size() + taps.size());
        transfer_checkpoint([&] {
            auto* const dst = image->mutable_state.span().data();
            const auto stream = stream_.get();
            if (!history.empty())
                device::native::copy(dst, history.data(), history.size(), device::native::device_to_device, stream);
            if (!taps.empty())
                device::native::copy(dst + history.size(), taps.data(), taps.size(), device::native::device_to_device, stream);
        });
        return image;
    }

    bool restore_slot_prefix(unsigned slot, std::uint64_t rows, const CohortPrefixImage& saved) {
        const auto* image = dynamic_cast<const PrefixImage*>(&saved);
        if (!image || image->owner != this || image->frontier != rows) return false;
        ensure_slot(slot);
        auto& owner = *slots_.at(slot);
        const auto history = std::as_writable_bytes(owner.history());
        const auto taps = std::as_writable_bytes(prefix_taps(slot, image->frontier, false));
        if (history.size() + taps.size() > image->mutable_state.span().size()) return false;
        reset_slot(slot);
        owner.restore_pages(image->pages, image->frontier);
        transfer_checkpoint([&] {
            const auto* const src = image->mutable_state.span().data();
            const auto stream = stream_.get();
            if (!history.empty())
                device::native::copy(history.data(), src, history.size(), device::native::device_to_device, stream);
            if (!taps.empty())
                device::native::copy(taps.data(), src + history.size(), taps.size(), device::native::device_to_device, stream);
        });
        owner.state().adopt_checkpoint(image->frontier);
        last_logit_rows_ = 0U;
        return true;
    }

    [[nodiscard]] bool supports_fork_slot() const {
        return layout_.paged() && layout_.kv_form() == kv::Form::bf16 &&
            layout_.host_kv_elements_per_plane() == 0U &&
            paged_kv_block_rows() == attn::kv_grouped_rows::prefix_page_rows &&
            (!(lowbit_timing_ || calibrated_decode_) || supports_decode_independent_prompt_kv());
    }

    bool fork_slot(unsigned src, unsigned dst, std::uint64_t rows) {
        if (src == dst || src >= slots_.size() || dst >= slots_.size() || rows == 0U || !supports_fork_slot())
            return false;
        auto image = capture_slot_prefix(src, rows);
        if (!image) return false;
        return restore_slot_prefix(dst, rows, *image);
    }

    [[nodiscard]] std::uint64_t slot_checkpoint_bytes(unsigned slot, std::uint64_t rows) {
        auto* owner = slots_.get_if(slot);
        const auto* state = owner ? owner->active_state() : nullptr;
        if (!state || state->poisoned() || state->staged() || rows == 0U || rows > state->committed())
            return 0U;
        std::uint64_t bytes = 1U;  // slot-0 tap completeness, the tap rows themselves are append-only
        owner->visit_checkpoint_regions(static_cast<unsigned>(rows), [&](std::span<std::byte> region) {
            bytes += region.size();
        });
        return bytes;
    }

    [[nodiscard]] std::vector<std::uint8_t> capture_slot_checkpoint(unsigned slot, std::uint64_t rows) {
        const auto bytes = slot_checkpoint_bytes(slot, rows);
        if (bytes == 0U || slots_.at(slot)->state().committed() != rows) return {};
        std::vector<std::uint8_t> image(session::cache_buffer_elements<std::uint8_t>(bytes));
        image.front() = slot == 0U && slot0_taps_complete() ? 1U : 0U;
        transfer_slot_checkpoint(slot, static_cast<unsigned>(rows), [&](std::span<std::byte> region, std::size_t offset) {
            device::native::copy(image.data() + offset, region.data(), region.size(), device::native::device_to_host, stream_.get());
        });
        return image;
    }

    bool restore_slot_checkpoint(unsigned slot, std::uint64_t rows, std::span<const std::uint8_t> image) {
        if (image.empty() || image.size() != slot_checkpoint_bytes(slot, rows)) return false;
        transfer_slot_checkpoint(slot, static_cast<unsigned>(rows), [&](std::span<std::byte> region, std::size_t offset) {
            device::native::copy(region.data(), image.data() + offset, region.size(), device::native::host_to_device, stream_.get());
        });
        slots_.at(slot)->state().rewind_checkpoint(static_cast<unsigned>(rows));
        if (slot == 0U) {
            ++slot0_sequence_;
            slot0_taps_stale_ = image.front() == 0U;
        } else if (cohort_tap_rows_ != 0U) {
            ++slot_sequences_.at(slot);
        }
        last_logit_rows_ = 0U;
        return true;
    }

    // Served verify windows (serve::FixedKvCohort): set once after construction and configure_mini_decoder, before
    // the slots are allocated. On, a served lane's group may carry drafts: the window is staged on the lane's slot with
    // the command line's verify arithmetic (append, ResidentAppendKind::verify: every row on its one-row decode body), and
    // under the verify rows lever every slot binds its own convolution tape (a partial commit is copies, no replay).
    // One window is staged at a time (the decoder's one checkpoint workspace). Off: one row per lane, as before.
    // Declined (returns false) where the window rows would not run the one-row decode's target arithmetic (backend
    // lowbit_applies: a dual BF16 / low-bit image decodes and verifies on the low-bit copies, so it keeps its windows).
    bool set_slot_windows(bool enabled) {
        if (slots_.size() > 1U) throw std::logic_error("set slot windows before allocating slots");
        const bool same_target = backend_.lowbit_applies(ResidentAppendKind::decode, 1U) ==
                                 backend_.lowbit_applies(ResidentAppendKind::verify, max_verify_rows());
        slot_windows_ = enabled && max_verify_rows() > 1U && same_target;
        if (slot_windows_) {
            // The window's score and pick scratch exists before the slots are budgeted (the KV slot count reads the
            // free memory after it), not at the first window.
            if (!verify_logits_) verify_logits_.emplace(std::size_t{max_verify_rows()} * kLogitPitch);
            if (!verify_greedy_) verify_greedy_.emplace(max_verify_rows(), Model::output_vocabulary);
        } else {
            backend_.programs().invalidate_window_graphs();
            verify_greedy_.reset();  // a server without windows never stages one (the single-session route is not served)
            verify_logits_.reset();
        }
        return slot_windows_;
    }
    [[nodiscard]] std::uint32_t max_slot_window() const { return slot_windows_ ? max_verify_rows() : 1U; }
    // The staged window shares the slot appends' history checkpoint (session/kv_row_append.hpp): an eager one-row
    // append on another slot would overwrite it, so a window runs alone (serve::FixedKvCohort refuses a mixed verify).
    [[nodiscard]] bool slot_window_alone() const noexcept { return true; }

    void stage_slot_window(std::uint32_t slot, std::span<const std::uint32_t> ids, std::span<std::uint32_t> top,
                           bool reads_scores = false) {
        if (!slot_windows_ || ids.size() < 2U || ids.size() > max_verify_rows() || top.size() != ids.size())
            throw std::invalid_argument("invalid resident served verify window");
        // The staged slot is tracked here: an idle slot holds no state to ask (device ticket t1 try 2).
        if (staged_window_) throw std::logic_error("resident served verify: one staged window at a time");
        auto& state = slots_.at(slot)->state();
        validate_inputs(state, ids, {});
        last_logit_rows_ = 0U;  // the window's score rows are not a decode_slots window
        const auto picks = std::span(verify_top_).first(ids.size());
        (void)append(state, ids, true, {}, ResidentAppendKind::verify, picks, nullptr, reads_scores);
        staged_window_ = slot;
        staged_window_score_rows_ = reads_scores ? static_cast<unsigned>(ids.size()) : 0U;
        std::ranges::copy(picks, top.begin());
    }

    void read_slot_window_logits(std::uint32_t slot, std::uint32_t row, std::span<float> output) {
        if (output.size() != Model::output_vocabulary)
            throw std::logic_error("resident decoder: invalid verify logits destination");
        read_score_row(window_score_address(slot, row), output);
    }

    void set_sampling_profile(profile::Name tier) {
        device_cdf_rows_ = Backend::kBackendHip || resident_device_cdf_candidate(tier);
        // HIP decides one-row sampled turns with the device CDF in every tier, so its coupled windows keep each
        // request's sampled tokens and are admitted by default under FAST and TURBO (sampled_windows_admission).
        const auto windows = sampled_windows_admission(tier, Backend::kBackendHip);
        device_cdf_windows_ = windows.enabled();
        device_rejection_windows_ = windows.rejection();
        std::fprintf(stderr, "strix-sampled-windows/v1 engine=%s mode=%s reason=%s\n", Model::short_name,
                     windows.name(), windows.reason);
    }
    [[nodiscard]] bool samples_windows_in_round() const noexcept { return device_cdf_windows_; }
    [[nodiscard]] bool samples_rejection_windows() const noexcept { return device_rejection_windows_; }
    [[nodiscard]] bool mixed_window_sampling_enabled() const noexcept { return samples_windows_in_round(); }
    [[nodiscard]] std::uint32_t max_mixed_score_rows() const noexcept {
        return mixed_window_scores_ ? mixed_window_score_rows_ : max_mixed_rows();
    }

    void reserve_mixed_window_scores() {
        const auto rows = std::min(max_mixed_round_rows(), spec::sampled_window_batch_max_rows);
        if (mixed_window_scores_ || !samples_windows_in_round() || rows <= max_mixed_rows()) return;
        try {
            mixed_window_scores_.emplace(std::size_t{rows} * kLogitPitch);
            mixed_window_score_rows_ = rows;
        } catch (const std::runtime_error& ex) {
            std::fprintf(stderr, "%s sampled windows: retain one physical pass (%s)\n", Model::short_name, ex.what());
        }
    }

    void sample_slot_windows(std::span<serve::CohortSampleWindow> windows, bool mixed) {
        if (!samples_windows_in_round()) return;
        if (mixed) materialize_scores();
        const auto* scores = mixed ? active_slot_scores() : verify_logits_->data();
        const auto rows = mixed ? last_logit_rows_ : staged_window_score_rows_;
        window_sampler_.template sample<std::logic_error>(windows, rows, [&](std::uint32_t row) {
            return scores + ::strix::head::logit_row_offset(row, kLogitPitch);
        }, kLogitPitch, Model::output_vocabulary, spec::sampled_window_max_rows, device_rejection_windows_, stream_.get(),
           "invalid resident sampled window score row");
    }

    std::uint32_t sample_slot_window_row(std::uint32_t slot, std::uint32_t row, TokenSampler& sampler,
                                         std::uint64_t position) {
        const auto* logits = window_score_address(slot, row);
        const bool cdf = device_cdf_windows_ && !sampler.rng_digest() &&
            sampler.options().force_reject_row == TokenSamplerOptions::forced_rejection_off;
        return sample_score_row(logits, sampler, position, cdf);
    }

    // Keeps the window's leading `keep` rows (0 discards it); `ids` are the staged window's tokens.
    void commit_slot_window(std::uint32_t slot, std::span<const std::uint32_t> ids, std::uint32_t keep);

    // Mixed verify pass (serve::FixedKvCohort kMixed): the windows (and one-row greedy lanes) of several slots staged in
    // packed passes of at most mixed_verify_rows_ rows, each lane whole inside one pass. A pass is ONE session::stage_batch
    // over its lanes (each lane its own checkpoint images, so each keeps its own prefix at commit) and one packed forward
    // (run_batch: every row on the cohort decode body, each lane's attention and convolutions on its own state), so the
    // dense and expert weights are read once per pass for every lane's rows. Lane bits = its lone window's (the cohort
    // decode's row invariance). HIP only binds this pass with the packed decode body.
    // Reserve the shared table program for cohort verification. This uses
    // the packed target pass and its slot directory independently of the
    // singleton resident block verifier.
    [[nodiscard]] bool bind_cohort_window_program() {
        if (!mixed_graphs_enabled_ || !backend_.programs().cohort_step_graphs() ||
            !cohort_policy_.enabled || max_mixed_rows() < 2U || slot_directory_.span().empty() ||
            !kv_windows_supported()) return false;
        try {
            (void)backend_.programs().mixed_graphs(mixed_verify_rows_).block();
            return true;
        } catch (const std::runtime_error& error) {
            cohort_window_program_declined_ = true;
            profile::record_decline({"STRIX_INKLING_MIXED_PROGRAM", "1", "eager",
                profile::DeclineOrigin::backend, Model::short_name, error.what()}, std::cerr);
            return false;
        }
    }

    [[nodiscard]] std::uint32_t max_mixed_rows() const noexcept {
#if defined(__HIPCC__)
        return slot_windows_ && backend_.packed_decode() ? mixed_verify_rows_ : 0U;
#else
        return slot_windows_ ? mixed_verify_rows_ : 0U;
#endif
    }
    [[nodiscard]] std::uint32_t max_mixed_round_rows() const noexcept {
        if (!backend_.packed_decode() || max_mixed_rows() == 0U) return max_mixed_rows();
        const auto window = std::min(max_slot_window(), max_mixed_rows());
        return std::max(max_mixed_rows(), serve::cohort_window_rows(slot_capacity_, window, exec::kStepMaxRows));
    }
    [[nodiscard]] bool mixed_slot_scores_supported() const noexcept {
#if defined(__HIPCC__)
        return max_mixed_rows() > 1U;
#else
        return samples_windows_in_round() && max_mixed_rows() > 1U;
#endif
    }
    [[nodiscard]] serve::CohortVerifyWork mixed_slot_work() const noexcept { return mixed_slot_work_; }

    // `lanes`: the configured slot count (startup configuration, never the live width).
    void bind_mixed_verify_profile(profile::Name tier, unsigned lanes = 1U) {
        cheap_mixed_verify_ = cheap_mixed_verify(tier);
        serve::bind_wide_mixed_graphs_default(tier);
        wide_mixed_graphs_ = serve::wide_mixed_graphs_enabled();
        bind_history_repair(tier, lanes);
    }
    // The convolution history rebuild of a partial commit (resolve_fused_history_repair). The command line binds it
    // alone: it shares the server's resolver and commit route, so both take the same rebuild for the same request.
    void bind_history_repair(profile::Name tier, unsigned lanes = 1U) {
        const auto repair = resolve_fused_history_repair(tier, lanes);
        fused_history_repair_ = repair.on;
        std::fprintf(stderr, "strix-history-repair/v2 model=%s fused=%u origin=%s lanes=%u cheap_mixed_verify=%u\n",
                     Model::short_name, unsigned{fused_history_repair_}, repair.origin, lanes,
                     unsigned{cheap_mixed_verify_});
    }
    void stage_slot_rows(std::span<const ::strix::session::SlotRows> lanes, std::span<const std::uint32_t> tokens,
                         std::span<std::uint32_t> top, bool reads_scores = false,
                         std::span<const std::span<const std::uint32_t>> stops = {}, std::span<std::uint32_t> keep = {}) {
        stage_mixed_slots(lanes, tokens, top, reads_scores, stops, keep);
    }

    void stage_slot_rows_with_score_readers(std::span<const ::strix::session::SlotRows> lanes,
        std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top,
        std::span<const std::uint8_t> score_readers, std::span<const std::span<const std::uint32_t>> stops,
        std::span<std::uint32_t> keep) requires (!Backend::kBackendHip) {
        if (score_readers.size() != lanes.size()) throw std::invalid_argument("invalid mixed score reader set");
        const bool any_reader = std::ranges::any_of(score_readers, [](auto read) { return read != 0U; });
        // Only a fixed tensor head guarantees one output body for score readers and greedy lanes.
        stage_mixed_slots(lanes, tokens, top, any_reader, stops, keep, {}, {},
                          head_policy().fixed_int8() ? score_readers : std::span<const std::uint8_t>{});
    }

    void stage_resident_slot_rows(std::span<const ::strix::session::SlotRows> lanes, std::span<std::uint32_t> tokens,
                                  std::span<std::uint32_t> top, std::span<const std::span<const std::uint32_t>> stops,
                                  std::span<std::uint32_t> keep, std::span<std::uint32_t> usable) {
        stage_mixed_slots(lanes, tokens, top, false, stops, keep, usable, tokens);
    }

    // Lagged resident round (STRIX_SPEC_LAGGED_COMMIT, serve::FixedKvCohort kLaggedStage): with lag, the round is
    // staged on each slot's lag slot over its uncommitted head (session::RowAppendState append(..., lag = true)), at
    // the head's full-acceptance frontier, with checkpoints of its own. The ring restores the lagged window whenever
    // the head keeps fewer rows, so the frontier is the only position the lagged rows can be committed at. The lagged
    // round verifies the cohort's tokens as given (no device-chained draft, no preview): keep and usable are the
    // guaranteed row, and its reply is read inside the pass. Without lag: the call above.
    void stage_resident_slot_rows(std::span<const ::strix::session::SlotRows> lanes, std::span<std::uint32_t> tokens,
                                  std::span<std::uint32_t> top, std::span<const std::span<const std::uint32_t>> stops,
                                  std::span<std::uint32_t> keep, std::span<std::uint32_t> usable, bool lag) {
        if (!lag) {
            stage_mixed_slots(lanes, tokens, top, false, stops, keep, usable, tokens);
            return;
        }
        if (std::ranges::any_of(lanes, [&](const auto& lane) {
                const auto& state = slots_.at(lane.slot)->state();
                return !state.staged() || state.lagged() || state.overrun();
            }))
            throw std::logic_error("resident decoder: a lagged round needs a staged head on every lane");
        stage_lag_ = true;
        try {
            stage_mixed_slots(lanes, tokens, top, false, stops, keep, usable, tokens);
        } catch (...) {
            stage_lag_ = false;
            lag_ring_round_ = false;
            lag_ring_device_ = false;
            throw;
        }
        stage_lag_ = false;
        lag_ring_round_ = false;
        if (std::exchange(lag_ring_device_, false)) resolve_lagged_ring_fallback(lanes.size(), keep, usable);
    }

    // Lagged round N+1 from the drafter's input ring (STRIX_SPEC_LAGGED_COMMIT, EXACT; host form of
    // serve::ApplyDraftRingRows). For each planned window, takes the ring's newest entry of the slot when it is ready,
    // its lease matches `expected` and its chain covers the window: tokens = bonus + chained drafts, start =
    // spec::draft_ring_window_start(entry) (the entry's own frontier; the same before and after N's head commits). Writes `tokens` (sum of rows) and
    // `starts` (one per lane) and returns true when every lane is covered; false = the round stays synchronous
    // (stage_resident_slot_rows(..., lag) with host tokens). `ring` is the drafter's reconciled host view
    // (RoundProposer::reconciled_draft_ring()).
    [[nodiscard]] bool lagged_round_inputs_from_ring(std::span<const ::strix::session::SlotRows> lanes,
                                                     const spec::DraftRingView& ring,
                                                     std::span<const spec::RoundFrontier> expected,
                                                     std::span<std::uint32_t> tokens,
                                                     std::span<std::uint32_t> starts) const {
        if (expected.size() != lanes.size() || starts.size() != lanes.size()) return false;
        std::size_t at = 0U;
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto& lane = lanes[i];
            if (at + lane.rows > tokens.size()) return false;
            auto* out = tokens.data() + at;
            std::uint32_t first = 0U;
            const bool covered = spec::apply_draft_ring_window(ring, lane.slot, expected[i], lane.rows,
                [&](unsigned row, std::uint32_t token, std::uint32_t position) {
                    out[row] = token;
                    if (row == 0U) first = position;
                });
            if (!covered || !layout_.admits_sequence(first, lane.rows)) return false;
            starts[i] = first;
            at += lane.rows;
        }
        return at == tokens.size();
    }

    // Device-positioned lag (serve::FixedKvCohort kPositionedLag): after the head's commit, true while the slot holds
    // a staged window (the lagged window promoted under a full keep); false for an overrun stub (keep 0 only).
    [[nodiscard]] bool slot_lag_kept(std::uint32_t slot) const {
        const auto& state = slots_.at(slot)->state();
        return state.staged() && !state.overrun();
    }

    // STRIX_SPEC_LAGGED_COMMIT on the CUDA resident backend: round N+1 may be submitted before round N is committed
    // (serve::FixedKvCohort submits it over the staged head and collects the deferred reply later).
    [[nodiscard]] bool lags_resident_rounds() const noexcept {
#if defined(__HIPCC__)
        return false;
#else
        return spec_lagged_commit_enabled() && speculative_round_draft_ != nullptr;
#endif
    }

    // Lagged round N+1 inputs from the drafter's reconciled ring (round N read, not committed). Fills `tokens` (the
    // planned windows) when every lane is covered; `at_head_frontier` is then true when every window starts at its
    // head's full-acceptance frontier (committed + staged rows), the only position a lagged window may take, and the
    // next lagged stage is seeded from the ring. False: no ring inputs (the caller's synchronous form).
    [[nodiscard]] bool lagged_ring_inputs(std::span<const ::strix::session::SlotRows> lanes,
                                          std::span<std::uint32_t> tokens, bool& at_head_frontier) {
        lag_ring_round_ = false;
        lag_ring_device_ = false;
        at_head_frontier = false;
        if (!speculative_round_draft_) return false;
        const auto ring = speculative_round_draft_->reconciled_draft_ring();
        if (!ring) return lagged_device_ring_inputs(lanes, at_head_frontier);
        lag_ring_expected_.clear();
        lag_ring_starts_.assign(lanes.size(), 0U);
        for (const auto& lane : lanes) {
            const auto* entry = spec::newest_draft_ring_entry(*ring, lane.slot);
            if (entry == nullptr) return false;
            // The lease is checked against the target's sequence and the drafter's reconciled frontier by
            // prepare_from_draft_ring.
            lag_ring_expected_.push_back(entry->next.frontier);
        }
        if (!lagged_round_inputs_from_ring(lanes, *ring, lag_ring_expected_, tokens, lag_ring_starts_)) return false;
        at_head_frontier = true;
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto& state = slots_.at(lanes[i].slot)->state();
            // One position convention: the ring start is the entry's frontier, which is the head's start + keep_N
            // while the head is staged and the committed rows once it committed.
            const auto* entry = spec::newest_draft_ring_entry(*ring, lanes[i].slot);
            if (!spec::draft_ring_start_matches(*entry, static_cast<std::uint32_t>(state.committed()), !state.staged()))
                throw std::logic_error("lagged commit: the draft ring start differs from the lane's committed rows");
            at_head_frontier = at_head_frontier && lag_ring_starts_[i] == state.committed() + state.staged_rows();
        }
        lag_ring_round_ = at_head_frontier;
        // The ring-seeded round goes through the speculative graph with up to two rounds in flight (two reply
        // slots): its stages alternate, so a stage is rewritten only after the round two submissions back was read.
        if (lag_ring_round_) {
            lag_ring_parity_ ^= 1U;
            lag_ring_stage_ = 1U + lag_ring_parity_;
            if (!stage_lagged_ring_grants(lanes)) lag_ring_stage_ = kNoLagRingStage;
        }
        return true;
    }

    // Device-planned lagged round N+1 (no host reconcile of round N): the windows are planned at each head's
    // full-acceptance frontier (committed + staged rows) and verified as given; the device rewrites their rows from the
    // drafter's ring before the target pass (serve::ApplyDraftRingRows inside the mixed program, start = committed +
    // device keep_N through spec::draft_ring_window_start). `tokens` stay the caller's placeholders on the host. A lane
    // the device cannot build is resolved after the pass (resolve_lagged_ring_fallback), never before it.
    [[nodiscard]] bool lagged_device_ring_inputs(std::span<const ::strix::session::SlotRows> lanes,
                                                 bool& at_head_frontier) {
#if defined(__HIPCC__)
        (void)lanes;
        (void)at_head_frontier;
        return false;
#else
        if (!lags_resident_rounds() || lanes.empty() || !speculative_round_draft_->device_draft_ring()) return false;
        lag_ring_starts_.assign(lanes.size(), 0U);
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto& state = slots_.at(lanes[i].slot)->state();
            if (!state.staged() || state.lagged() || state.overrun()) return false;
            const auto start = std::uint64_t{state.committed()} + state.staged_rows();
            if (start > UINT32_MAX || !layout_.admits_sequence(static_cast<std::uint32_t>(start), lanes[i].rows))
                return false;
            lag_ring_starts_[i] = static_cast<std::uint32_t>(start);
        }
        lag_ring_stage_ = 0U;  // the device-planned round reads its reply inside the pass: one stage suffices
        if (!stage_lagged_ring_grants(lanes)) return false;
        lag_ring_device_ = true;
        at_head_frontier = true;
        return true;
#endif
    }

    // Per-lane fallback of the last device-planned lagged round (1 = the lane kept its placeholder rows; its keep and
    // usable were reported as 0). Empty when the last lagged round was not device-planned.
    [[nodiscard]] std::span<const std::uint32_t> lagged_ring_fallback() const noexcept { return lag_ring_fallback_; }

    // Backend contract (serve::SubmitsResidentGreedyAhead, strix/serve/resident_async_decode.hpp): with round N
    // submitted and its reply deferred, builds and submits round N+1 over N's staged heads from the device ring, then
    // collects N (`collect()`). Without device lag (switch off, HIP, no drafter ring, a lane without a staged head)
    // collect() runs first and false returns: the caller commits N and runs N+1 synchronously.
    template <class Collect>
    bool submit_resident_greedy_ahead(std::span<const ::strix::session::SlotRows> lanes,
                                      std::span<std::uint32_t> tokens, std::span<std::uint32_t> top,
                                      std::span<const std::span<const std::uint32_t>> stops,
                                      std::span<std::uint32_t> keep, std::span<std::uint32_t> usable,
                                      Collect&& collect) {
        bool at_head_frontier = false;
        if (!lagged_device_ring_inputs(lanes, at_head_frontier)) {
            collect();
            return false;
        }
        try {
            stage_resident_slot_rows(lanes, tokens, top, stops, keep, usable, true);
        } catch (...) {
            collect();
            throw;
        }
        collect();
        return true;
    }

    // Deferred reply of the last resident round (defer_resident_reply). collect_deferred_reply() queries the slot's
    // fence first, blocks only when the copy has not landed, reads picks and prefixes from that slot, runs the rest
    // of the pass and frees the slot. Returns whether the host blocked. A failed read retires the round's lanes.
    void defer_resident_reply(bool on) noexcept { defer_reply_ = on; }
    [[nodiscard]] bool deferred_reply_pending() const noexcept { return deferred_reply_.has_value(); }
    bool collect_deferred_reply() {
        if (!deferred_reply_) return false;
        auto round = std::move(*deferred_reply_);
        deferred_reply_.reset();
        bool blocked = true;
        try {
#if !defined(__HIPCC__)
            auto& graph = *speculative_round_graph_;
            backend_.programs().finish_speculative_round([&] {
                const bool landed = graph.reply_ready(round.slot);
                blocked = !landed;
                return graph.wait_reply(round.slot);
            });
            round.tail(true);
            graph.collect_reply(round.slot);
#endif
        } catch (...) {
            for (const auto& lane : round.lanes)
                if (auto* state = slots_.at(lane.slot)->active_state()) state->poison();
            discard_deferred_reply();
            throw;
        }
        return blocked;
    }
    void discard_deferred_reply() noexcept {
        deferred_reply_.reset();
        lag_ring_round_ = false;
#if !defined(__HIPCC__)
        if (speculative_round_graph_) speculative_round_graph_->discard_reply();
#endif
    }

    // Rolls back each lane's lagged window (keep 0) while its head stays staged.
    void abort_lagged_slot_rows(std::span<const ::strix::session::SlotRows> lanes) {
        for (const auto& lane : lanes) {
            auto& state = slots_.at(lane.slot)->state();
            if (state.lagged()) state.abort_lagged(backend_.programs());
        }
    }

    void stage_wide_slot_rows(std::span<const ::strix::session::SlotRows> lanes, std::span<std::uint32_t> tokens,
                              std::span<std::uint32_t> top, std::span<const std::span<const std::uint32_t>> stops,
                              std::span<std::uint32_t> keep, std::span<std::uint32_t> usable,
                              std::span<const std::uint8_t> score_readers) {
        if (wide_verify_plan().rows == 0U || score_readers.size() != lanes.size())
            throw std::logic_error("wide resident verify: invalid score reader set");
        stage_mixed_slots(lanes, tokens, top, true, stops, keep, usable, tokens, score_readers);
    }

    void stage_resident_sampled_slot_rows(std::span<const ::strix::session::SlotRows> lanes, std::span<std::uint32_t> tokens,
                                         std::span<std::uint32_t> top,
                                         std::span<const std::span<const std::uint32_t>> stops,
                                         std::span<std::uint32_t> usable) {
        stage_mixed_slots(lanes, tokens, top, true, stops, {}, usable, tokens);
    }

private:
    void stage_mixed_slots(std::span<const ::strix::session::SlotRows> lanes, std::span<const std::uint32_t> tokens,
                           std::span<std::uint32_t> top, bool reads_scores,
                           std::span<const std::span<const std::uint32_t>> stops, std::span<std::uint32_t> keep,
                           std::span<std::uint32_t> usable = {}, std::span<std::uint32_t> accepted = {},
                           std::span<const std::uint8_t> score_readers = {});
public:
    void commit_slot_rows(std::span<const ::strix::session::SlotRows> lanes, std::span<const std::uint32_t> tokens,
                          std::span<const std::uint32_t> keep);

    // Served prompt route (serve::FixedKvCohort reads it once, at its construction): emits-first (prefill_slot_first)
    // where the decoder was built with the served route lever, or while a W4A4 expert
    // class is bound (the final prompt token is then a prefill row on both entry points, so a served lane quantises
    // exactly the prompt rows of the command line); else the incumbent held-back route (prefill_slot).
    // A calibrated decode-only image (the TURBO low-bit row) takes the same form: the final prompt token is a BF16
    // prefill row on both entry points, never a compact decode row on the server alone (Model::served_prompt_emits_first).
    [[nodiscard]] bool prefill_emits_first() const noexcept {
        return Model::served_prompt_emits_first(served_cli_route_, backend_.moe_w4a4_bound(), calibrated_decode_);
    }
    // The decode expert form this decoder was built with (packed or grouped), for receipts and fixtures.
    [[nodiscard]] bool packed_decode() const noexcept { return backend_.packed_decode(); }

    // FixedKvCohort leases the decoder's one workspace. A prompt call may
    // span multiple physical chunks, each using the same scratch. Slots own
    // their KV, convolution history and verify tapes.
    [[nodiscard]] unsigned prefill_scratch_capacity() const noexcept {
        return prefill_rows_ + tail_rows_;
    }
    [[nodiscard]] std::size_t prefill_scratch_rows(std::size_t tokens) const noexcept {
        return std::min(tokens, std::size_t{prefill_rows_ + tail_rows_});
    }
    [[nodiscard]] bool prefill_scratch_ready() const {
        // Successful prefills already synchronize before committing. This
        // fence also covers failure after queueing work, such as a slot reset
        // followed by a validation failure before the first chunk ran.
        device::native::synchronize(stream_.get());
        return true;
    }

    // Held-back served prefill (the incumbent served route): a lane's prompt rows by greedy chunks with no score row; the
    // cohort holds back the last prompt token and decodes it as the lane's first decode row.
    void prefill_slot(unsigned slot, std::span<const unsigned> ids, bool first) {
        if (first) reset_slot(slot);
        auto& state = slots_.at(slot)->state();
        validate_inputs(state, ids, {});
        (void)state.append_sequence(ids, [&](std::span<const unsigned> chunk, bool) {
            return append(state, chunk, false, {});
        }, prefill_rows_);
    }

    // Emits-first served prefill (the served route lever): a lane's prompt rows by the same chunks and per-call tail rule
    // as prefill() (the command line), the first id from the final row of the call's last chunk; its score row is
    // read_slot_logits(0) (materialized on the first read when the pick was screened). The cohort issues a whole prompt
    // as calls of whole chunks, or, beside a decoding lane, as pieces cut inside those chunks by prefill_piece_rule()
    // only, so a lane's prompt bits never depend on other lanes.
    [[nodiscard]] unsigned prefill_slot_first(unsigned slot, std::span<const unsigned> ids, bool first) {
        return prefill_slot_piece(slot, ids, first, true);
    }

    [[nodiscard]] unsigned prefill_slot_piece(unsigned slot, std::span<const unsigned> ids, bool first, bool final) {
        if (first) reset_slot(slot);
        const bool project = final || !served_cli_route_;
        last_logit_rows_ = 0U;
        const auto token = append_prefill(slots_.at(slot)->state(), ids, project);
        last_logit_rows_ = project ? 1U : 0U;
        return token;
    }
    // Prompt windows (serve::CohortConfig::mixed_windows): a fresh sequence with nothing committed, as
    // prefill_slot_piece(first = true) starts one; the prompt rows then follow as kept verify windows.
    void begin_prompt_window(unsigned slot) { reset_slot(slot); }
    // Which lanes of the next staged mixed verify hold prompt-window rows (serve::FixedKvCohort, one staging call;
    // empty spans clear). Their append groups carry the role, so a backend keeps its prompt-row route for them.
    void mark_prompt_windows(std::span<const ::strix::session::SlotRows> lanes, std::span<const std::uint8_t> roles) {
        prompt_window_slots_.clear();
        if (roles.size() != lanes.size()) throw std::invalid_argument("resident decoder: invalid prompt window roles");
        for (std::size_t i = 0; i < lanes.size(); ++i)
            if (roles[i] != 0U) prompt_window_slots_.push_back(lanes[i].slot);
    }

    // Phase programs (co_forward_limits) run the prompt pieces on the prefill program and the decode rows on the verify
    // program, so each phase keeps the weight image (head included) its solo program reads. The phases may differ:
    // a fixed low-bit decode head beside the BF16 prompt head is one identity per phase. Co-forward binds where each
    // phase reads one image for every row count and cohort width it can carry, so the schedule (which pieces and
    // which decode widths share an iteration) cannot move a row onto another image. A low-bit timing table needs no
    // refusal: each phase pass selects its arithmetic from its own phase, live lanes and rows, as the solo pass does
    // (the fused co-forward pass had one mixed shape).
    void set_co_forward(bool enabled, [[maybe_unused]] bool stage_programs = false) {
        const auto images = co_forward_phase_images();
        co_forward_enabled_ = enabled && served_cli_route_ && !weights_.has_alternate_experts() &&
            !tensor_formats_.attention_policy().retain_bf16() &&
            decode_rows_ > 1U && prefill_rows_ > 1U && kv_windows_supported() && !backend_.integer_prefill() &&
            images.has_value();
        co_forward_images_ = images.value_or(CoForwardPhaseImages{});
#if defined(__HIPCC__)
        stage_programs_enabled_ = co_forward_enabled_ && stage_programs;
#endif
    }

#if defined(__HIPCC__)
    [[nodiscard]] const char* stage_program_refusal(std::span<const serve::CohortPrompt> prompts,
                                                   std::span<const serve::CohortGroup> target, std::size_t rows) const;
    [[nodiscard]] bool admits_staged_programs(std::span<const serve::CohortPrompt> prompts,
                                             std::span<const serve::CohortGroup> target, std::size_t rows) const {
        const auto* reason = stage_program_refusal(prompts, target, rows);
        if (reason && stage_programs_enabled_ && !prompts.empty() && !target.empty() &&
            env_flag_default_off("STRIX_SERVE_RECEIPT"))
            std::fprintf(stderr, "strix-mixed-forward/v1 program=phases reason=%s\n", reason);
        return reason == nullptr;
    }
    bool forward_slots_mixed(const serve::MixedForwardBatch& batch, std::span<unsigned> tops);
#endif

    [[nodiscard]] serve::ForwardPromptRows co_forward_limits() const noexcept {
        if (!co_forward_enabled_) return {};
        return {.rows = prefill_rows_ + tail_rows_, .lane_rows = prefill_rows_ + tail_rows_,
                .prompt_rows = std::numeric_limits<unsigned>::max(),
                .co_forward_rows = prefill_rows_ + tail_rows_ + std::max(decode_rows_, mixed_verify_rows_),
                .members = decode_rows_, .decode_windows = true,
#if defined(__HIPCC__)
                .unified_verify_rows = stage_programs_enabled_ ? std::max(decode_rows_, mixed_verify_rows_) : 0U,
#endif
                .phase_programs = true,
                .prefill_compact = co_forward_images_.prefill, .decode_compact = co_forward_images_.decode};
    }

    // The per-phase image identity of the phase programs, or none when a phase's image depends on its row count or
    // cohort width (a dual BF16 / low-bit image inside its narrow band: the schedule would pick the image).
    struct CoForwardPhaseImages {
        bool prefill = false;
        bool decode = false;
    };
    [[nodiscard]] std::optional<CoForwardPhaseImages> co_forward_phase_images() const noexcept {
        const auto compact = [this](ResidentAppendKind kind, unsigned rows, unsigned width = 0U) {
            return backend_.lowbit_applies(kind, rows, width);
        };
        const CoForwardPhaseImages images{compact(ResidentAppendKind::prefill, prefill_rows_),
                                          compact(ResidentAppendKind::decode, 1U)};
        // Prompt pieces span 1 .. prefill + tail rows; decode rows span one row, a verify window and the cohort width.
        // The compact pass admits a row interval from one, so its two ends decide every count between them. Under
        // resident_compact_weight_pass only a dual image's cohort decode width can fail; the other ends guard
        // backends whose own policy differs.
        const bool prefill_fixed = compact(ResidentAppendKind::prefill, 1U) == images.prefill &&
            compact(ResidentAppendKind::prefill, prefill_rows_ + tail_rows_) == images.prefill;
        const bool decode_fixed = compact(ResidentAppendKind::verify, max_verify_rows()) == images.decode &&
            compact(ResidentAppendKind::decode, 1U, decode_rows_) == images.decode &&
            compact(ResidentAppendKind::verify, std::max(decode_rows_, mixed_verify_rows_)) == images.decode;
        if (!prefill_fixed || !decode_fixed) return std::nullopt;
        return images;
    }

    [[nodiscard]] bool co_forward_prompt_eligible(const serve::CohortPrefillScope& scope) const {
        if (!co_forward_enabled_) return false;
        const auto arithmetic = group_arithmetic(scope.prompt_rows, scope.positions);
        return !arithmetic.integer_class && !arithmetic.fp8_attention;
    }

    [[nodiscard]] bool can_group_co_forward_piece(std::size_t rows) const noexcept {
        return !sliced_prefill_group_ && rows > std::max(Model::group_solo_rows, prefill_piece_rule().short_rows) &&
            rows <= prefill_rows_;
    }

    void prefill_group_chunks(std::span<const serve::CohortPrompt> chunks, std::span<unsigned> tops,
                              bool whole_group = false);

    [[nodiscard]] std::uint64_t prefill_graph_replays() const noexcept {
        return backend_.programs().prefill_graph_replays();
    }

    // Grouped emits-first prefill (serve::FixedKvCohort::prefill_group, serve::plan_prefill_group): whole waiting prompts
    // run their layers as ONE work, so every dense matrix and routed expert is read once for all members' rows.
    //  - A member is exactly one solo call chunk (rows <= the call chunk, no tail rule splits it) and has more than
    //    Model::group_solo_rows rows (its solo pass takes the tile body, as the group's pass does).
    //  - Members are packed whole, in order, into passes of at most one call chunk; each pass is
    //    one packed forward (the decode lanes' append_batch) of kind prefill. Each member's attention stage runs as its own
    //    solo chunk (Backend::attention_batch), its convolution histories and KV rows are its own, and its
    //    first id comes from the one-row head of its last row, the head its solo call's last chunk runs (screened pick
    //    where that one is screened, else the full softcap head + greedy), read after the pass completed.
    //  - Score row r of the call is member r's last row (read_slot_logits(r)); a screened pick defers it like a lone pick.
    //  - The pass uses the solo BF16 operand class and expert bank. A bank with a row-invariant repacked
    //    expert route can use the same pass for explicit identity qualification. Prefill records the taps
    //    on every bound plane.
    // Both routes keep integer prompts on their solo pass. The sliced experiment also
    // keeps distinct supported projection identities in distinct groups.
    void bind_prompt_group_arithmetic(std::function<PrefillGroupArithmetic(std::uint64_t, std::uint64_t)> rule) {
        prompt_group_arithmetic_ = std::move(rule);
    }
    void set_sliced_prefill_group(bool selected) noexcept { sliced_prefill_group_ = selected; }
    void set_packed_group_projections(bool selected) noexcept { packed_group_projections_ = selected; }

    [[nodiscard]] auto prefill_group_expert_operands(moe_core::grouped_w4a4::Activations requested) const noexcept {
        return !sliced_prefill_group_ && repacked_prefill_groups_
            ? backend_.prompt_expert_operands(requested) : requested;
    }

    [[nodiscard]] std::uint32_t prefill_route_class(std::uint64_t rows, std::uint64_t positions = 0U) const {
        const auto shape = rows <= Model::group_solo_rows ? kGroupSoloShape : 0U;
        return resident_prefill_group_route(shape, sliced_prefill_group_, group_arithmetic(rows, positions));
    }

    // Binding: the shared draft-tap default (group_taps_default_refused); one explicit switch overrides it.
    void bind_group_tap_default() {
        group_taps_switch_ = group_taps_switch();
        group_taps_bound_ = true;
    }

    [[nodiscard]] bool group_refuses_draft_taps() const noexcept {
        return group_taps_default_refused(group_taps_switch_, group_taps_bound_, sliced_prefill_group_);
    }

    [[nodiscard]] serve::PrefillGroupCapacity prefill_group_capacity() const noexcept {
        serve::PrefillGroupCapacity capacity;
        if (const char* why = group_refusal()) return PrefillGroupCapacity::refused(why);
        const unsigned members = sliced_prefill_group_ ? std::min(decode_rows_, prefill_rows_) : decode_rows_;
        capacity.members = members;
        capacity.passes = sliced_prefill_group_ ? members : Model::group_passes;
        capacity.rows = std::uint64_t{capacity.passes} * prefill_rows_;
        capacity.member_rows = prefill_rows_;
        capacity.rejected_class_mask = kResidentGroupRejected;
        capacity.route_refusal = resident_prefill_group_route_refusal;
        capacity.reason = sliced_prefill_group_ ? "sliced-prefill-rows" : "bf16-tile-rows";
        const bool repacked = !sliced_prefill_group_ && repacked_prefill_groups_;
        if (repacked) capacity.reason = "nvfp4-expert-bf16-rows";
        capacity.fast = sliced_prefill_group_ || repacked;
        // The NVFP4 expert BF16-rows group is qualified: native prompt-group fixtures (--nvfp4/--coda/--iu4-fallback,
        // route) give members identical to solo and served FAST ids equal GROUP 0 in every cell,
        // so the default auto grouping takes it without an explicit request (STRIX_SERVE_PREFILL_GROUP=0 turns it off).
        capacity.group_requires_request = false;
        // The arena holds one physical pass whenever all member rows fit in it.
        capacity.max_rows_per_pass = prefill_rows_;
        capacity.max_members_per_pass = members;
        if (!sliced_prefill_group_ && prefill_rows_ / 2U > Model::group_solo_rows) {
            capacity.burst_rows = prefill_rows_;
            capacity.burst_requires_admission = true;
        }
        return capacity;
    }
    void prefill_group_first(std::span<const unsigned> slots, std::span<const std::span<const unsigned>> prompts,
                             std::span<unsigned> tops);
    // Admitted tail capacity (serve::CohortBackend::prompt_tail_rows), the cut rule of served pieces and the first
    // chunk of one prefill call (prompt_piece_rule / prompt_call_chunk).
    [[nodiscard]] unsigned prefill_tail_rows() const noexcept { return tail_rows_; }
    // Pieces cut on the command line's route and on the held-back route of a chunk-invariant backend (CUDA,
    // Model::prefill_piece_rule); never while a bit-changing prefill row is bound (a W4A4 expert class, a calibrated or
    // narrow expert image): those prompts run whole calls.
    [[nodiscard]] serve::PromptPieceRule prefill_piece_rule() const noexcept {
#if defined(__HIPCC__)
        constexpr bool hip = true;
#else
        constexpr bool hip = false;
#endif
        if (!served_cli_route_ && (prefill_emits_first() || weight_plan_.repacked_prompt_experts())) return {};
        return Model::prefill_piece_rule(hip, served_cli_route_);
    }
    // The prompt chunk this decoder was built with (its row-scaled workspaces and KV rings hold it).
    [[nodiscard]] unsigned prefill_chunk_rows() const noexcept { return prefill_rows_; }
    [[nodiscard]] std::uint64_t prefill_call_chunk_rows(std::uint64_t rows) const noexcept {
        if (!served_cli_route_) return rows;  // the incumbent route: one call is one slice
        return Model::call_first_chunk(rows, prefill_rows_, call_tail_rows(static_cast<std::size_t>(rows)));
    }

    // Both backends replay verify windows: the window fixture reads the programs' capture and run counters.
    [[nodiscard]] Backend& step_program_backend() noexcept { return backend_; }
    // Both backends: the HIP wide MoE round receipt reads the bound expert formats.
    [[nodiscard]] const Weights& step_program_weights() const noexcept { return weights_; }
    // Both backends: the CUDA step programs and the HIP TOML spec walk (src/exec/hip_inkling2_walk.hpp) bind these.
    [[nodiscard]] AppendState& step_program_state() noexcept { return slots_.front()->state(); }
    [[nodiscard]] ForwardWorkspace step_program_workspace() noexcept {
        return workspace();
    }
    [[nodiscard]] std::span<float> step_program_embeddings() noexcept { return embeddings_.span().first(Model::hidden_width); }
    [[nodiscard]] std::span<float> step_program_hidden() noexcept { return hidden_.span().first(Model::hidden_width); }

    // The owner supplies the startup A/B setting. The loaded decoder supplies
    // the effective KV placement, graph support and the verify route.
    void set_window_programs(bool enabled) noexcept {
        window_programs_ = enabled;
        if (!enabled) {
            backend_.programs().release_window_graphs();
            window_program_bytes_ = 0U;
        }
    }
    [[nodiscard]] bool window_programs() const noexcept {
        return window_programs_decline() == serve::ResidentWindowDecline::none;
    }
    // The first declining term of the shared admission (serve/resident_window_policy.hpp). A lone HIP served window
    // replays beside the independent cohort step cache; a CUDA chain does so only under STRIX_SERVE_CHAIN_WINDOWS.
    [[nodiscard]] serve::ResidentWindowDecline window_programs_decline() const noexcept {
        static const bool chain_beside_cohort = serve::chain_windows_beside_cohort_requested();
        const auto& programs = backend_.programs();
        serve::ResidentWindowAdmission in{};
        in.hip = Backend::kBackendHip;
        in.requested = window_programs_;
        in.slot_windows = slot_windows_;
        in.chain_beside_cohort = chain_beside_cohort;
        in.slots = static_cast<unsigned>(slots_.size());
        in.cohort_step_graphs = programs.cohort_step_graphs();
        in.cohort_enabled = cohort_policy_.enabled;
        in.step_graphs = programs.step_graphs();
        in.stable = programs.admits_resident_window();
        in.kv_windows = kv_windows_supported();
        in.tape_rows = tape_rows_;
#if defined(__HIPCC__)
        // set_verify_rows binds the served tape independently of the
        // constructor's resident-drafter tape reservation.
        in.verify_rows = verify_rows_;
#else
        in.paged = layout_.paged();
        in.integer_projection = window_integer_projection_;
#endif
        return serve::resident_window_admission(in);
    }

    // Capture the supported taped widths on the empty first slot. A budgeted
    // HIP server can also prewarm a bounded set of other empty slot bindings.
    unsigned prewarm_window_programs(bool allow_allocation_fallback = false, bool extra_slots = false);
    [[nodiscard]] exec::CohortProgramPreparation prewarm_cohort_programs(
        unsigned lanes, const std::function<bool(std::uint64_t)>& budget);
    // Startup prewarm of the wide mixed verify graphs (STRIX_SERVE_WIDE_MIXED_GRAPHS=1, CUDA): synthetic rounds on
    // 2..lanes empty slots, 8 rows each (anchor + 7 drafts) at position 0, one capture per padded width class above
    // the verify rows; the slots are reset afterwards. Only the short-context band of the graph key is warmed.
    // nullopt: the flag is off (no receipt fields, incumbent startup).
    struct MixedProgramPreparation {
        std::vector<std::uint32_t> buckets;
        unsigned captures = 0U;
        double ms = 0.0;
        const char* reason = "none";
    };
    [[nodiscard]] std::optional<MixedProgramPreparation> prewarm_mixed_programs(
        unsigned lanes, const std::function<bool(std::uint64_t)>& budget);
    [[nodiscard]] bool multi_slot_window_programs() const noexcept {
        return Backend::kBackendHip && slot_windows_ && slots_.size() > 1U &&
               slot_tape_elements() != 0U;
    }
    [[nodiscard]] std::uint64_t window_program_bytes() const noexcept { return window_program_bytes_; }
    [[nodiscard]] unsigned window_program_captures() const noexcept {
        return backend_.programs().window_graphs().instantiations();
    }
    // The final hidden rows of the last append (device rows, the head inputs) and the DSpark tap plane (device, every
    // position): read-only views for the window program identity fixture.
    [[nodiscard]] std::span<const float> last_hidden_rows(unsigned rows) const {
        return hidden_.span().first(std::size_t{rows} * Model::hidden_width);
    }
    [[nodiscard]] std::span<const std::uint16_t> draft_tap_plane() const noexcept { return draft_taps_.span(); }
#if !defined(__HIPCC__)
    [[nodiscard]] std::span<float> step_program_logits() noexcept { return logits_.span().first(Model::output_vocabulary); }
    [[nodiscard]] core::ResidentGreedy& step_program_greedy() noexcept { return greedy_; }
    // The lever's screened head (nullptr: the full head) and the count of a step the program picked through it.
    [[nodiscard]] const Screen* step_program_screen() const noexcept {
        return head_.reason == HeadReason::lever && screen_ ? &*screen_ : nullptr;
    }
    void step_program_screened_pick() { note_screened_pick(); }
#endif
    // HIP TOML spec walk runner (tests/exec/spec_decode.hip): the one decode row's embedding, its full softcap head and
    // greedy pick exactly as append() runs them for a decode row that returns its score row (no screened head). No
    // production path calls these.
    void step_program_embed(unsigned token) {
        embed(std::span<const unsigned>(&token, 1U), embeddings_.span().first(Model::hidden_width), 1U,
              ResidentAppendKind::decode);
    }
    void step_program_head(const float* final_row) {
        const auto row_scores = logits_.span().subspan(::strix::head::logit_row_offset(0U, kLogitPitch),
                                                       Model::output_vocabulary);
        project_head(final_row, row_scores, true);
        greedy_.enqueue(row_scores, stream_.get(), true);
    }
    [[nodiscard]] std::span<float> step_program_scores() noexcept { return logits_.span().first(Model::output_vocabulary); }
    [[nodiscard]] unsigned step_program_pick() { return checked_token(greedy_, 0U); }

    void with_decode_overlap(serve::DecodeOverlap& overlap, const serve::DecodeOverlap::Forward& forward) {
        backend_.programs().with_decode_overlap(overlap, forward);
    }

    // FixedKvCohort calls this before operations that may change the live
    // slot set or borrow the forward workspace.
    void discard_plain_decode_advance() {
        if (async_decode_.pending()) {
            ++plain_advance_discarded_;
            trace_decode_advance("discard", async_decode_.rows().size(), decode_advance_work_);
        }
        try {
            async_decode_.discard(stream_.get());
        } catch (...) {
            for (const auto& row : async_decode_.rows())
                if (auto* state = slots_[row.slot]->active_state()) state->poison();
            throw;
        }
        decode_advance_replay_ = {};
        decode_advance_work_ = {};
    }

    void discard_mixed_decode_advance() { discard_mixed_preview(); }

    void discard_decode_advance() {
        if (speculative_round_graph_) speculative_round_graph_->discard_reply();
        discard_plain_decode_advance();
        discard_resident_preview();
        discard_mixed_preview();
    }

    // One forward for all lanes. Every row keeps single-row decode arithmetic,
    // so a lane matches its own decode() stream. With DSpark tap capture on, a lone lane steps on its own (slot 0
    // records its taps); two or more lanes keep the one grouped forward, which stores no taps, so a slot-0 row decoded
    // inside it leaves slot 0's plane short of its frontier (taps_skip_group: slot0_taps_complete() false until the
    // slot's next sequence; the lane then drafts without the model). Stepping lanes one at a time to keep the taps
    // would cost every live lane a whole forward (C8: 8 one-row passes per round instead of one).
    // reads_scores (CohortGroup's contract, default true = read): some lane may read its final scores (read_slot_logits)
    // after this call. Only the verify rows lever's level 2 uses it: lanes whose scores nobody reads pick through the
    // lanes form of the screened head (verify_lanes_pick_), an announced read keeps the full head.
    void decode_slots(std::span<const unsigned> slots, std::span<const unsigned> ids, std::span<unsigned> top,
                      bool reads_scores = true, std::span<const std::uint8_t> score_readers = {});

    void decode_slots_with_score_readers(std::span<const unsigned> slots, std::span<const unsigned> ids,
        std::span<unsigned> top, std::span<const std::uint8_t> score_readers) requires (!Backend::kBackendHip) {
        if (score_readers.size() != slots.size()) throw std::invalid_argument("invalid decode score reader set");
        decode_slots(slots, ids, top, false, score_readers);
    }

#if defined(__HIPCC__)
    // Served route lever only (decoder built with served_route; HIP): packed decode in balanced passes of at most
    // kCohortPassRows lanes, every dense row on its one-row body and the pitched rows head (project_head_rows), so a
    // lane's bits do not depend on the cohort width. The whole cohort is checked before the first pass writes;
    // serve::run_cohort_passes copies the input ids before any pass (ids and top may overlap) and publishes the picks
    // only after every pass finished: a pass that throws retires every lane of the cohort and top stays untouched.
    void decode_slots_served(std::span<const unsigned> slots, std::span<const unsigned> ids, std::span<unsigned> top,
                             bool reads_scores);
#endif

    [[nodiscard]] serve::CohortVerifyWork decode_slot_work() const noexcept { return decode_slot_work_; }
#if !defined(__HIPCC__)
    // Effective cohort program policy and the programs installed so far (receipts / effective config).
    [[nodiscard]] const exec::CohortProgramPolicy& cohort_programs() const noexcept { return cohort_policy_; }
    [[nodiscard]] const auto& cohort_graphs() const noexcept { return backend_.programs().cohort_graphs(); }
    // A cohort program of this width (padded or exact rows) has completed at least one replay (the stderr receipt's bit).
    [[nodiscard]] bool cohort_replay_completed(unsigned width) const noexcept {
        return width != 0U && width <= exec::kCohortTableMaxRows &&
               (reported_cohort_replays_.test(width - 1U) || reported_padded_cohort_replays_.test(width - 1U));
    }
    // Completed cohort program replays so far, padded (fewer lanes than the program width) or full-width: a caller reads
    // it before and after a run to witness that THIS run replayed, in the mode its lane count implies.
    [[nodiscard]] std::uint64_t cohort_replay_count(bool padded) const noexcept {
        return padded ? padded_cohort_replays_ : full_cohort_replays_;
    }
#endif

    // Final-row scores of the last decode_slots() call, exactly as the greedy pick saw them (after the
    // output softcap). Lane `row` follows the slot order of that call. Valid until the next decode_slots().
    // With DSpark taps captured, lanes outside a cohort program step one at a time (each overwrites the score row), so
    // several lanes' rows are readable only where every decode width runs a cohort program (CUDA, programs on: one
    // forward per width; a lone lane keeps its own row).
    [[nodiscard]] bool final_logits_supported() const {
        if (draft_taps_.span().empty()) return true;
#if !defined(__HIPCC__)
        if (layout_.paged()) return true;  // the eager grouped forward keeps its packed score rows
        for (unsigned lanes = 2; lanes <= decode_rows_; ++lanes)
            if (cohort_policy_.decode_width(lanes, decode_rows_) == 0U) return false;
        return true;
#else
        // Packed serving keeps all lane scores even when slot 0 captures drafter taps.
        return backend_.packed_decode() && (served_cli_route_ || explicit_packed_cohort_);
#endif
    }
    [[nodiscard]] std::uint32_t logit_width() const { return Model::output_vocabulary; }
    // The last pick was screened and its score row waits for the first score read (materialize_scores): a greedy
    // caller that never reads scores never pays the full head projection.
    [[nodiscard]] bool scores_deferred() const noexcept { return pending_scores_.rows != 0U; }
    void read_slot_logits(std::uint32_t row, std::span<float> output) {
        materialize_scores();
        if (row >= last_logit_rows_ || output.size() != Model::output_vocabulary)
            throw std::logic_error("resident decoder: no final logits for that decode lane");
        read_score_row(active_slot_scores() + ::strix::head::logit_row_offset(row, kLogitPitch), output);
    }

    [[nodiscard]] bool samples_on_device() const noexcept { return device_cdf_rows_; }
    [[nodiscard]] bool samples_policy_on_device(const TokenSamplingPolicy& policy) const {
        return device_token_sampling_enabled(policy) &&
            (samples_on_device() || samples_windows_in_round() || resident_device_single_support(policy));
    }

#if defined(__HIPCC__)
    std::uint32_t decode_sampled(std::uint32_t token, TokenSampler& sampler, std::uint64_t position) {
        (void)append(slots_.front()->state(), std::span<const unsigned>(&token, 1), true, {}, ResidentAppendKind::decode, {}, nullptr, true);
        last_logit_rows_ = 1U;
        return sample_slot_row(0U, sampler, position);
    }
#endif

    std::uint32_t sample_slot_row(std::uint32_t row, TokenSampler& sampler, std::uint64_t position) {
        materialize_scores();
        if (row >= last_logit_rows_) throw std::logic_error("resident decoder: invalid sample row");
        const auto* logits = active_slot_scores() + ::strix::head::logit_row_offset(row, kLogitPitch);
        return sample_score_row(logits, sampler, position, device_cdf_rows_);
    }

    [[nodiscard]] bool samples_in_round() const {
        static const bool enabled = envcfg::flag("STRIX_SERVE_BATCH_SAMPLE_ROWS", true);
        return enabled && (device_cdf_rows_ ? !batch_sample_rows_declined_ : resident_device_exact_sampling_enabled());
    }

    void sample_slot_rows(std::span<CohortSample> samples) {
        materialize_scores();
        if (std::ranges::any_of(samples, [&](const auto& sample) {
                return sample.lane >= last_logit_rows_ || !sample.sampler;
            })) throw std::logic_error("resident decoder: invalid round sample row");
        if (!device_cdf_rows_) {
            sample_single_support_rows(samples);
            return;
        }
        std::array<DeviceSampleRow, device_sample_max_rows> scores{};
        std::array<DeviceSampleGroup, device_sample_max_rows> groups{};
        std::array<CohortSample*, device_sample_max_rows> pending{};
        for (std::size_t first = 0U; first < samples.size(); first += groups.size()) {
            std::size_t count = 0U;
            for (auto& sample : samples.subspan(first, std::min(groups.size(), samples.size() - first))) {
                if (!device_token_sampling_enabled(sample.sampler->policy()) || sample.sampler->rng_digest()) {
                    sample.token = sample_slot_row(sample.lane, *sample.sampler, sample.position);
                    continue;
                }
                scores[count] = device_score(active_slot_scores() + ::strix::head::logit_row_offset(sample.lane, kLogitPitch),
                                             sample.position);
                groups[count] = {sample.sampler, std::span(&scores[count], 1U)};
                pending[count++] = &sample;
            }
            resident_detail::NativeSampler* batch = nullptr;
            if (count > 1U && !batch_sample_rows_declined_) {
                try {
                    batch = &window_sampler_.device(Model::output_vocabulary, spec::sampled_window_max_rows);
                } catch (const std::runtime_error&) {
                    batch_sample_rows_declined_ = true;
                }
            }
            if (!batch) {
                for (auto* sample : std::span(pending).first(count))
                    sample->token = sample_slot_row(sample->lane, *sample->sampler, sample->position);
                continue;
            }
            const auto decisions = batch->decide(std::span(groups).first(count), stream_.get());
            for (std::size_t row = 0; row < count; ++row) {
                auto& sample = *pending[row];
                sample.sampler->count(decisions[row]);
                sample.token = decisions[row].token;
            }
        }
    }

    // Read-only view of one lane's device state for state digests (tests, receipts): its cache plan, K and V
    // planes, recurrent histories and committed frontier. Slots never move; the view holds no copy.
    struct SlotView {
        const SessionPlan& plan;
        session::KvRowPlanes kv;
        std::span<const float> history;
        unsigned committed;
    };
    [[nodiscard]] SlotView slot_view(unsigned slot) {
        discard_decode_advance();
        auto& owner = *slots_.at(slot);
        return {layout_, owner.planes(), owner.history(), owner.state().committed()};
    }

    [[nodiscard]] unsigned max_verify_rows() const { return std::min(max_rows_, verify_limit_); }
    // The DSpark tap rows are valid only up to the slot-0 frontier. A partial
    // verify commit replays the kept positions into the same slots.
    [[nodiscard]] std::span<const std::uint16_t> committed_taps() const {
        if (draft_taps_.span().empty()) return {};
        const auto& state = slots_.front()->state();
        if (state.poisoned()) throw std::logic_error("invalid resident resident tap frontier");
        return draft_taps_.span().first(TapPlan::elements(state.committed()));
    }
    // Every committed slot-0 row has its DSpark tap (taps captured and no slot-0 row decoded inside a grouped forward
    // or a cohort program since the slot's sequence started): the model drafter's input is complete.
    [[nodiscard]] bool slot0_taps_complete() const noexcept { return !draft_taps_.span().empty() && !slot0_taps_stale_; }
    // Sequences slot 0 has started (reset_slot(0)): a model drafter reading slot 0's taps restarts its context on a change.
    [[nodiscard]] std::uint64_t slot0_sequence() const noexcept { return slot0_sequence_; }

    [[nodiscard]] bool admits_resident_draft_verify() const {
#if defined(__HIPCC__)
        if (!verify_rows_) return false;
        constexpr bool cuda = false;
#else
        constexpr bool cuda = true;
#endif
        bool row_split = false;
        if constexpr (cuda && requires { backend_.resident_paged_row_split(); })
            row_split = backend_.resident_paged_row_split();
        if (!resident_draft_graph_kv_supported(layout_.kv_form(), layout_.paged(),
                                               layout_.host_kv_elements_per_plane() != 0U, cuda, row_split)) return false;
        return (resident_draft_window_ || backend_.programs().step_graphs()) && backend_.programs().admits_resident_window() && tape_rows_ >= 2U &&
               !slot_directory_.span().empty() && slot0_taps_complete();
    }

    [[nodiscard]] exec::ResidentDraftVerifyLease resident_draft_lease(std::uint64_t pass) const {
        return {slot0_sequence(), pass, 0U};
    }

    [[nodiscard]] std::span<const unsigned> resident_verify_flags() { return backend_.resident_verify_flags(); }

    [[nodiscard]] device::native::Stream resident_draft_stream() const { return stream_.get(); }
    [[nodiscard]] std::uint64_t resident_draft_identity() const {
        const auto format = backend_.compact_weight_format();
        return (static_cast<std::uint64_t>(backend_.lowbit_arithmetic()) << 1U) |
               static_cast<std::uint64_t>(format == ResidentCompactWeights::all);
    }

    [[nodiscard]] unsigned resident_draft_context() const { return cohort_context_; }

    [[nodiscard]] bool admits_resident_draft_width(unsigned first, unsigned width) {
        auto& state = slots_.front()->state();
        return width >= 2U && width <= max_verify_rows() && first == state.committed() &&
               state.admits_resident_tape({first, width}, history_backup_.span(), kv_backup_.span());
    }

    [[nodiscard]] bool admits_resident_width_pricing(unsigned first, unsigned width) const {
        const bool compact = backend_.lowbit_applies(ResidentAppendKind::decode, 1U);
        for (unsigned rows = 2U; rows <= width; rows *= 2U)
            if (backend_.lowbit_applies(ResidentAppendKind::verify, rows) != compact) return false;
        if (!compact || !lowbit_timing_) return true;
        const auto plain = resolve_lowbit_arithmetic(ResidentAppendKind::decode, std::uint64_t{first} + 1U,
                                                     {.live_lanes = 1U, .physical_rows = 1U});
        for (unsigned rows = 2U; rows <= width; rows *= 2U)
            if (resolve_lowbit_arithmetic(ResidentAppendKind::verify, 0U,
                                          {.live_lanes = 1U, .physical_rows = rows}) != plain) return false;
        return true;
    }

    // Check room and rollback safety at the furthest start the accepted
    // prefix can select, including a full-width acceptance.
    [[nodiscard]] bool admits_resident_preview(unsigned first, unsigned width) {
        if (!preview_kv_is_preallocated() || first >= cohort_context_ || width > (cohort_context_ - first) / 2U) return false;
        auto& state = slots_.front()->state();
        return state.admits_resident_tape({first + width, width}, history_backup_.span(), kv_backup_.span());
    }

    [[nodiscard]] bool resident_preview_pending() const noexcept { return resident_preview_; }

    void mark_resident_preview() noexcept {
        resident_preview_ = true;
        ++solo_preview_submitted_;
    }

    void adopt_resident_preview(unsigned first, unsigned width) {
        if (!resident_preview_) throw std::logic_error("resident preview has no target state");
        slots_.front()->state().adopt_resident_tape({first, width}, history_backup_.span());
        resident_preview_ = false;
        ++solo_preview_used_;
        exec::record_advance_use(exec::AdvanceRoute::solo_verify);
    }

    void discard_resident_preview() {
        if (!std::exchange(resident_preview_, false)) return;
        auto& slot = *slots_.front();
        const auto history = slot.history();
        try {
            device::native::copy(history.data(), history_backup_.data(), history.size_bytes(),
                                 device::native::device_to_device, stream_.get());
            device::native::synchronize(stream_.get());
        } catch (...) {
            if (auto* state = slot.active_state()) state->poison();
            throw;
        }
    }

    template <class Pass, class Submit>
    void stage_resident_draft(Pass& pass, Submit&& submit, unsigned first, unsigned width,
                              session::ResidentVerifyTransaction& transaction, bool served_block) {
        auto& state = slots_.front()->state();
        pending_scores_ = {};
        last_logit_rows_ = 0U;
        select_lowbit_arithmetic(ResidentAppendKind::verify, 0U, {.live_lanes = 1U, .physical_rows = width});
        const auto elements = std::size_t{width} * Model::hidden_width;
        const auto embeddings = embeddings_.span().first(elements);
        const auto ws = workspace(&state);
        pass.bind_history(state, ws.convolution_checkpoint);
        const std::array<unsigned, exec::kResidentDraftVerifyRows> placeholder{};
        const bool can_screen = spec::served_block_screened_head_enabled() && pass.greedy_head() && screen_ &&
            !screen_replaced_by_compact(ResidentAppendKind::verify, width) && head_policy().screen_matches(width);
#if defined(__HIPCC__)
        const bool screened = resident_screened_rows(can_screen && served_block && verify_lanes_pick_,
                                                     false, width, verify_screen_lanes());
#else
        const bool screened = resident_screened_rows(can_screen && head_.reason == HeadReason::lever,
                                                     false, width, screen_ ? screen_->max_lanes() : 0U);
#endif
        pass.use_forward_picks(screened);
        auto program = window_program(state, std::span(placeholder).first(width), width, screened, false);
        if (!program) throw std::logic_error("resident verify window has no device binding");
        const typename Programs::ResidentWindowSubmit enqueue = std::forward<Submit>(submit);
        const std::function<void()> wait = [&] { pass.wait(); };
        program->resident_block = pass.target_step();
        program->resident_submit = &enqueue;
        program->resident_finish = &wait;
        program->resident_checkpoint = pass.captures_io();
        program->pack_dense = served_block && resident_block_verify_dense_enabled();
        backend_.programs().set_window_program(&*program);
        struct ClearWindow {
            Programs& programs;
            ~ClearWindow() { programs.set_window_program(nullptr); }
        } clear_window{backend_.programs()};

        Forward forward(backend_, state, ws);
        forward.set_visits(visit_first_, visit_last_);
        const auto scores = pass.logits();
        transaction.submit();
        forward.append({first, width}, embeddings, hidden_.span().first(elements),
            [&](session::KvAppendChunk, ConstRows rows) {
                if (screened) {
                    enqueue_screened_rows(rows.data(), width, *pass.greedy_head(), Backend::kBackendHip);
                    return;
                }
#if defined(__HIPCC__)
                project_head_rows(rows.data(), width, scores);
#else
                project_resident_verify_head(rows.data(), width, scores);
#endif
            }, [&] {
                if (!transaction.observe(pass.reply()))
                    throw std::runtime_error("invalid device resident draft verify reply");
            }, [&] {
                if (!backend_.programs().window_capturing())
                    throw std::logic_error("resident verify requires device window metadata");
                embed({}, embeddings, width, ResidentAppendKind::verify);
            }, [&] { pass.enqueue_reply(); }, true);
    }

    void publish_resident_draft(unsigned keep) { slots_.front()->state().publish_resident_tape(keep); }

    void retire_resident_draft() noexcept {
        resident_preview_ = false;
        if (auto* state = slots_.front()->active_state()) {
            state->poison();
            state->drain_or_poison([&] { device::native::synchronize(stream_.get()); });
        }
    }

    // EngineVerifyTarget binding. All replies are validated before exposing the
    // staged rows. A caller may also request the raw scores for every row.
    Rows forward_rows(const unsigned* ids, unsigned rows, LogitRows read, std::span<float> logits = {});

    void read_top(Rows top, unsigned rows, unsigned* output) {
        if (!slots_.front()->state().staged() || top.data() != verify_top_.data() || top.size() != rows)
            throw std::logic_error("invalid resident resident verify reply");
        std::ranges::copy(top, output);
    }

    // A one-row verify window (a speculator serial step) is the plain decode step, committed at once. A drafting run may
    // bind a plain-row route (set_plain_row_route: the CUDA step program over this decoder's own state, recording the
    // DSpark taps): it takes the step unless the low-bit rows apply to it.
    [[nodiscard]] unsigned decode_committed_row(unsigned token, std::span<float> logits) {
        if (plain_row_ && (backend_.cuda_sp4_decode_bound() || !backend_.lowbit_applies(ResidentAppendKind::decode, 1U))) return plain_row_(token, logits);
        return decode(token, logits);
    }
    using PlainRowRoute = std::function<unsigned(unsigned, std::span<float>)>;
    void set_plain_row_route(PlainRowRoute route) { plain_row_ = std::move(route); }
    [[nodiscard]] bool plain_row_route() const noexcept { return static_cast<bool>(plain_row_); }
    // decode_committed_row takes the plain-row route (not a calibrated low-bit decode row).
    [[nodiscard]] bool plain_row_applies() const noexcept {
        return plain_row_ && (backend_.cuda_sp4_decode_bound() || !backend_.lowbit_applies(ResidentAppendKind::decode, 1U));
    }

    // A taped partial commit rebuilds its convolution histories with the served mixed commit's one-launch repair
    // when the resolver binds it (fused_history_repair_); otherwise, or with no repair image, by per-stream copies.
    void commit(unsigned rows) {
        auto& state = slots_.front()->state();
        if (!fused_history_repair_) {
            state.commit_staged(backend_.programs(), rows, [&](unsigned keep) {
                (void)append(state, std::span<const unsigned>(verify_ids_).first(keep), keep == 1U, {}, ResidentAppendKind::verify);
            });
            return;
        }
        static_assert(std::is_same_v<unsigned, std::uint32_t>, "verify ids are the staged prefix tokens");
        const std::array<typename AppendState::StagedPrefix, 1> prefix{{
            {&state, std::span<const std::uint32_t>(verify_ids_.data(), state.staged_rows()), rows}}};
        AppendState::commit_staged_batch(backend_.programs(), std::span(prefix),
            [&](AppendState& staged, std::span<const std::uint32_t> kept) {
                (void)append(staged, kept, kept.size() == 1U, {}, ResidentAppendKind::verify);
            }, [&](auto prefixes) { return enqueue_mixed_history_repair(prefixes); });
    }

    // Forward and prefix commit already wait before publishing results.
    void sync() const noexcept {}

    // Scored windows (spec::EngineVerifyTarget::verify_scored): forward_rows writes every row's host scores and commit(0)
    // discards the whole staged window (KvStore::RowAppendState::commit_staged, keep 0: no replay).
    [[nodiscard]] static unsigned scored_vocab() noexcept { return Model::output_vocabulary; }

    // SCL contrast tap (strix/quality/scl_decode.hpp): head scores of the draft tap plane's row `visit` (a logical visit
    // the plane records, TapPlan; not the final row) at slot 0's last committed position, early-exited as the
    // final row is (RMS norm with norm.weight, then the softcapped head). The plane is recorded by every decode route
    // (resident step, step graph, plain-row program), so the keep path does no extra work. False without the plane or for
    // a visit it does not record. Reads committed rows only; the session state is unchanged.
    bool tap_scores(unsigned visit, std::span<float> host);

    void reset_gate_session() {
        backend_.programs().reset_step_graph();
        reset_slot(0U);
        device::native::synchronize(stream_.get());
    }

    // An empty context for a new request in the same load, with a fresh load's bits: the load's own reset (slot 0's
    // committed and staged rows, histories cleared, a new tap sequence; the step graph recaptured on next use).
    // Positions, chunk capacity, levers and the tap scale cache are unchanged.
    void rewind() {
        if (!backend_.programs().pair_graphs()) return reset_gate_session();
        // One fixed pair binding across requests, with a new state frontier.
        reset_slot(0U);
        device::native::synchronize(stream_.get());
    }

    void set_request_expert_weights(bool alternate) noexcept {
        if (backend_.select_expert_image(alternate)) backend_.programs().select_expert_image(alternate);
    }

    void set_gate_route_tap(moe::RouteTap* tap) { backend_.set_gate_route_tap(tap); }
    void set_calibration_moments(weight::calib::MomentSet* moments) { backend_.set_calibration_moments(moments); }
    void set_expert_calibration(weight::calib::MomentSet* moments) { backend_.set_expert_calibration(moments); }
    void set_calibration_window(std::optional<std::size_t> window) { backend_.set_calibration_window(window); }
    void set_gate_order_null(bool enabled) { backend_.set_gate_order_null(enabled); }
    // Served held-back route (CUDA): every prefill row on the grouped tile (Backend::keep_prefill_grouped);
    // set once after construction, before any append. The command line never sets it.
    void keep_prefill_grouped() noexcept { backend_.keep_prefill_grouped(); }
    // Resolved prepared-attention round fold; set once after construction. True when the fold
    // runs (admitted on the qualified HIP target; declined elsewhere, CUDA included).
    bool set_prepared_round_fold(bool selected) { return backend_.set_prepared_round_fold(selected); }
    void set_route_prune(bool selected) { backend_.set_route_prune(selected); }
    void set_route_ksplit(bool selected) { backend_.set_route_ksplit(selected); }
    // Resolved operand class of the FAST W4A4 expert lever (BF16 disables it); set once after
    // construction. No bool form: a bool would drop the class and run nearest@1 for mse / mse-gate-up.
    void set_moe_w4a4(moe_core::grouped_w4a4::Activations activations) { backend_.set_moe_w4a4(activations); }
    void set_wide_served_rows(bool enabled) noexcept {
        wide_served_rows_ = enabled;
        backend_.set_wide_served_rows(enabled);
    }

    void bind_live_cohort_tiles(LiveCohortTiles tiles) noexcept { live_cohort_tiles_ = tiles; }
    void bind_wide_verify(WideVerifyPlan plan, bool grouped_target, bool row_split, bool hip_fixed) {
        if (plan.rows == 0U) return;
        const bool shaped = serve::FixedSpecRound::shape_guard();
        const char* reason = !grouped_target ? "resident grouped MoE must include verify"
            : Backend::kBackendHip && !hip_fixed ? "HIP requires the fixed FAST resident arithmetic"
            : !Backend::kBackendHip && !row_split ? "CUDA requires admitted resident row-split attention"
            : !Backend::kBackendHip && shaped && !decode_step_.allows_shaped_round()
                ? "CUDA shaped round requires graphs and drafting"
            : !Backend::kBackendHip && shaped && (!has_tensor_head() || head_policy().short_int8 ||
                !head_policy().supports_wide_round(true))
                ? "CUDA shaped round requires a fixed or all-rows INT8 tensor head"
            : !Backend::kBackendHip && !shaped &&
                (!has_tensor_head() || head_policy().short_int8 || !head_policy().supports_wide_round(false) ||
                 !decode_step_.wide_verify_identity(true))
                ? "CUDA requires the fixed resident step and a fixed tensor head"
            : nullptr;
        if (reason) {
            decline_wide_verify(reason);
            return;
        }
        wide_verify_ = {std::bit_floor(std::min(plan.rows, mixed_verify_rows_))};
    }

    [[nodiscard]] std::uint64_t wide_verify_target_row_bytes() const noexcept {
        return activations_.span().size_bytes() + embeddings_.span().size_bytes() + hidden_.span().size_bytes() +
               logits_.span().size_bytes() + token_ids_.span().size_bytes();
    }

    static void decline_wide_verify(const char* reason) {
        WideVerifyPlan::decline(reason, Model::model_id);
    }

    [[nodiscard]] WideVerifyPlan configured_wide_verify() const noexcept { return wide_verify_; }
    [[nodiscard]] WideVerifyPlan wide_verify_plan() const {
        if (wide_verify_.rows == 0U) return {};
        if (speculative_round_draft_ && speculative_round_draft_->supports_wide_verify() &&
            !cohort_window_program_declined_ && max_mixed_rows() > 1U && admits_speculative_round())
            return {wide_verify_.rows, cohort_tap_rows_};
        decline_wide_verify("resident verify window, DFlash, or graph unavailable");
        return {};
    }

    [[nodiscard]] unsigned limit_verify_rows(unsigned live, unsigned offered) const {
        if (const auto plan = wide_verify_plan(); plan.rows != 0U && live > 1U && live <= WideVerifyPlan::max_lanes)
            return plan.limit(live, offered);
        const bool chained = live > 1U && chained_speculative_round_enabled();
        return live_cohort_tiles_.verify_rows(live, chained ? std::min(offered, max_mixed_rows()) : offered, chained);
    }

    void set_wide_expert_batch_decode(lowprec::ExpertBatchDecodeCapability caps, std::uint64_t kv_reserve_bytes = 0U) {
        backend_.set_wide_expert_batch_decode(caps, kv_reserve_bytes, resident_device_budget_);
    }
    [[nodiscard]] auto hip_moe_receipt() const { return backend_.hip_moe_receipt(); }
    // Profile tier of the shared expert GEMM table (TURBO column of the block-scaled decode image); set before the image.
    void set_expert_gemm_turbo(bool turbo)
        requires requires(Backend& backend) { backend.set_expert_gemm_turbo(turbo); }
    {
        backend_.set_expert_gemm_turbo(turbo);
    }
    void enable_block_scaled_moe_decode()
        requires requires(Backend& backend) { backend.enable_block_scaled_moe_decode(); }
    {
        const auto record_failure = [](std::string reason) {
            profile::record_decline({std::string(lowprec::kBlockScaledDecodeIdentity), "on", "failed",
                profile::DeclineOrigin::load, {}, std::move(reason)}, std::cerr);
        };
        try {
            backend_.enable_block_scaled_moe_decode();
        } catch (const std::exception& error) {
            const char* message = error.what();
            record_failure(*message ? message : "resident expert bank admission failed");
            throw;
        } catch (...) {
            record_failure("unknown exception during resident expert bank admission");
            throw;
        }
    }
    void set_prompt_fp8_attention(bool selected) { backend_.set_prompt_fp8_attention(selected); }
    void bind_decode_step(ResidentDecodeStepPlan plan) {
        decode_step_ = plan;
        cohort_policy_ = plan.programs(cohort_policy_);
        if constexpr (requires { backend_.bind_narrow_decode_expert_tiles(false); })
            backend_.bind_narrow_decode_expert_tiles(plan.block_scaled());
    }

    // Bind the numerical policy before any resident programs are captured.
    ResidentDensePolicy bind_dense_profile(profile::Name tier,
                                           std::span<const profile::DecodeWidthBand> cuda_bands = {},
                                           std::string_view device = {},
                                           ResidentArithmeticPolicy arithmetic = {}) {
        dense_policy_ = ResidentDensePolicy::for_resident_width(Model::integer_tier(tier), Backend::kBackendHip,
            std::max({decode_rows_, mixed_verify_rows_, max_verify_rows()}), cuda_bands, device);
#if defined(__HIPCC__)
        if (dense_policy_.hip_fixed_wmma() && !core::fma_rows::bf16_rows_gfx1151()) {
            profile::record_decline({ResidentDensePolicy::candidate_control, "on", "off", profile::DeclineOrigin::backend,
                "HIP", "the fixed BF16 row schedule requires gfx1151"}, std::cerr);
            dense_policy_.candidate = false;
        }
        if (!core::fma_rows::bf16_rows_gfx1151()) dense_policy_.wide_fixed_wmma = false;
        // The BF16 head and its screen keep the tight-row reduction at every row count (width-independent up to the
        // cohort table); the fixed WMMA identity covers the dense projections only.
#endif
        dense_policy_.cuda_controller = decode_step_.controller_band(dense_policy_.cuda_controller);
        dense_policy_.bind_arithmetic(arithmetic, std::cerr);
        backend_.bind_dense_policy(dense_policy_);
        return dense_policy_;
    }

    void set_integer_projection(IntegerSelection selection, profile::Name tier) {
        if constexpr (requires { backend_.bind_route_fold(Model::integer_tier(tier)); })
            backend_.bind_route_fold(Model::integer_tier(tier));
        if (!selection.active()) return;
        backend_.set_integer_projection(selection, Model::integer_tier(tier));
#if !defined(__HIPCC__)
        window_integer_projection_ = true;
        backend_.programs().invalidate_window_graphs();
#endif
    }
    // Resolved exact down-image lever; set once after construction. True when the image route is
    // active (HIP, qualified target); every entry point that resolves the profile passes the resolved state.
    bool set_combine_image(bool selected) { return backend_.set_combine_image(selected); }
#if !defined(__HIPCC__)  // the CUDA packed paged split (the HIP backends have no such knob)
    void set_packed_paged_attention_split(bool selected) {
        if (selected && decode_step_.attention) {
            profile::record_decline({std::string(kPackedPagedAttentionSplit), "packed-paged", "off",
                profile::DeclineOrigin::conflict, "CUDA resident step", "the resident attention member requires row split"},
                std::cerr);
            selected = false;
        }
        backend_.set_packed_paged_attention_split(selected);
    }
#endif
    // Resolved projected-bias attention lever; set once after construction.
    void set_attention_projected_bias(bool enabled) {
        backend_.set_attention_projected_bias(enabled && !layout_.paged() && kv_windows_supported());
    }
    // Resolved verify rows level; set once after construction, before any append.
    // Admitted on HIP when verify windows of two or more rows exist: a window's score rows take the pitched rows head
    // (project_head_rows), its attention one lanes launch set, and slot 0 records the convolution inputs of a staged
    // window (the shared session tape), so a partial commit rebuilds the histories by copies instead of replaying the
    // kept rows. Declined on CUDA (0): every window keeps the per-row incumbent. Level 2 adds the
    // lanes pick (verify_lanes_pick_): admitted on HIP when the BF16 screened head exists and its lanes form screens two
    // or more rows on this device; otherwise the effective level stays 1. Returns the effective level.
    unsigned set_verify_rows(unsigned level) {
#if defined(__HIPCC__)
        const bool effective = (level != 0U || verify_limit_ > kMaxVerifyRows) && max_verify_rows() > 1U;
        const bool lanes_pick = effective && level >= 2U && admit_lanes_pick();
        verify_lanes_pick_ = lanes_pick;
        // Served route (decode_slots_served): its cohort passes pick through the lanes form whenever the decoder has
        // its BF16 screen (the HIP binding of the screened head, on unless STRIX_SCREENED_HEAD=0), as the CUDA cohort
        // does; this lever (verify rows) governs verify windows only.
        served_lanes_pick_ = (served_cli_route_ || explicit_packed_cohort_) && (lanes_pick || admit_lanes_pick());
#else
        static_cast<void>(level);
        const bool effective = false;
        const bool lanes_pick = false;
#endif
        const auto admitted = effective ? (lanes_pick ? 2U : 1U) : 0U;
        if (effective == verify_rows_) return admitted;
        auto& slot = *slots_.front();
        if (effective) {
            if (!conv_tape_)
                conv_tape_.emplace(static_cast<std::size_t>(max_verify_rows() * slot.convolution_row_elements()));
            slot.bind_convolution_tape(conv_tape_->span(), max_verify_rows());
        } else {
            slot.bind_convolution_tape({}, 0U);
        }
        backend_.set_verify_lanes(effective);
        verify_rows_ = effective;
        return admitted;
    }
    [[nodiscard]] std::uint64_t projected_attention_dispatches() const { return backend_.projected_attention_dispatches(); }
    // Resolved A4W4 dense lever (mini_dense_a4w4 role bits; 0 = off): multi-row HIP prefill chunks run the covered
    // attention projections on their rotated images. True when active (HIP builds the images; CUDA declines).
    bool set_dense_a4w4(unsigned roles) { return backend_.set_dense_a4w4(roles); }
    [[nodiscard]] std::uint64_t gate_null_applications() const { return backend_.gate_null_applications(); }

    [[nodiscard]] bool packed_head_screen_active() const noexcept {
        return head_.screened && screen_ && uses_packed_screen_weights();
    }

    // Decode-gate observer, called immediately after a scored teacher row.
    [[nodiscard]] unsigned gate_packed_head_pick() {
        if (!packed_head_screen_active())
            throw std::logic_error("packed head screen is unavailable for the decode gate");
        enqueue_screened_rows(hidden_.data(), 1U, greedy_);
        device::native::synchronize(stream_.get());
        return greedy_.token(0U);
    }

    void prefill_gate_rows(std::span<const unsigned> prompt, std::span<float> logits);

private:
    [[nodiscard]] static constexpr session::VisitRingCapacity serve_ring_capacity(bool wide,
                                                                                unsigned host_tail_rows) {
        return wide && host_tail_rows == 0U ? session::VisitRingCapacity::dense_append
                                            : session::VisitRingCapacity::power_of_two;
    }

    [[nodiscard]] static serve::ResidentSlotFootprint layout_footprint(const SessionPlan& layout) {
        const auto full = layout.device_kv_bytes() + layout.convolution_bytes();
        const auto resident = layout.paged() ? layout.page_entries() * sizeof(std::uintptr_t) +
            layout.convolution_bytes() : full;
        return {full, resident};
    }

    friend class spec::ResidentDFlashTarget<ResidentDecoder>;
    friend class spec::ResidentDSparkTarget<ResidentDecoder>;

    [[nodiscard]] bool kv_windows_supported() const {
        return resident_kv_windows_supported(layout_.kv_form(), layout_.paged(),
                                             layout_.host_kv_elements_per_plane() != 0U);
    }

    [[nodiscard]] bool replayable_kv() const {
#if defined(__HIPCC__)
        // OFF retains the incumbent BF16 paged single-step and cohort replay.
        if (layout_.kv_form() == kv::Form::bf16 && layout_.host_kv_elements_per_plane() == 0U) return true;
#endif
        return kv_windows_supported();
    }

#if defined(__HIPCC__)
    using Slot = session::ResidentRowSlot<SessionPlan, device::native::Buffer>;
#else
    using Slot = session::ResidentRowSlot<SessionPlan, device::native::Buffer, device::native::MappedHostBuffer>;
#endif

    struct PrefixImage final : CohortPrefixImage {
        PrefixImage(const ResidentDecoder* decoder, unsigned rows, typename Slot::PageSnapshot saved,
                    std::size_t bytes)
            : owner(decoder), frontier(rows), pages(std::move(saved)), mutable_state(bytes) {}
        const ResidentDecoder* owner;
        unsigned frontier;
        typename Slot::PageSnapshot pages;
        device::native::Buffer<std::uint8_t> mutable_state;
    };

    std::span<std::uint16_t> prefix_taps(unsigned slot, unsigned rows, bool require_complete = true) {
        if (require_complete && slot == 0U && !slot0_taps_complete()) return {};
        const auto taps = slot == 0U ? draft_taps_.span() : group_draft_taps(slot);
        return taps.first(std::min(taps.size(), TapPlan::elements(rows)));
    }

    template <class Transfer>
    void transfer_checkpoint(Transfer transfer) {
        try {
            transfer();
            backend_.programs().finish();
        } catch (...) {
            try { backend_.programs().finish(); } catch (...) {}
            throw;
        }
    }

    static const void* key_lane_base(const session::KvRowPlanes& planes) {
        return planes.page_table ? static_cast<const void*>(planes.page_table) : planes.keys.data();
    }

    // Directory entry of every allocated slot (KV or page table, histories): the state::StateTable layout the
    // cohort programs read. Slots never move, so programs stay valid when slots are added.
    void publish_slot_directory();

    [[nodiscard]] ResidentCohortLanes cohort_lanes(unsigned slot, std::uint32_t width,
                                              const exec::CohortTableRow* table = nullptr,
                                              const exec::StepBlock* step = nullptr) {
        auto& owner = *slots_.at(slot);
        const auto planes = owner.planes();
        const auto view = table ? exec::cohort_table_lane_view(table, slot_directory_.data(), slot_capacity_, width)
                                : exec::step_lane_view(step ? step : backend_.programs().cohort_block(), slot_directory_.data(),
                                                       slot_capacity_, width);
        return {.lanes = view,
                .base = {reinterpret_cast<std::uintptr_t>(key_lane_base(planes)),
                         reinterpret_cast<std::uintptr_t>(planes.values.data()),
                         reinterpret_cast<std::uintptr_t>(owner.history().data())},
                .table = table};
    }

#if defined(__HIPCC__)
    struct HipCohortHead {
        exec::CohortEpilogue epilogue;
        unsigned score_row;
        bool device_only;
    };

    template <class Work, class BindReplay = std::nullptr_t>
    unsigned submit_hip_cohort(std::span<const unsigned> slots, std::span<const unsigned> ids,
                               std::span<const AppendGroup> groups, ResidentAppendKind kind,
                               unsigned cohort_width, unsigned capacity, Work&& work, BindReplay bind_replay = nullptr,
                               const HipCohortHead* head = nullptr) {
        const auto rows = static_cast<unsigned>(slots.size());
        const bool stable = hip_eager_lanes_ && rows > 1U && backend_.programs().admits_eager_lanes();
        const bool full_step = head && hip_full_step_graph_enabled();
        if (head && !full_step)
            decode_full_step_receipt_.decline("cohort", exec::FullStepDecline::forward_graphs_off, rows);
        if (!stable) {
            if (full_step) decode_full_step_receipt_.decline("cohort", exec::FullStepDecline::route_unavailable, rows);
            work(rows, false);
            ++decode_slot_work_.eager;
            return rows;
        }

        cohort_lanes_.clear();
        for (unsigned row = 0; row < rows; ++row)
            cohort_lanes_.push_back({slots[row], groups[row].state->committed(), ids[row]});
        const auto slot_count = static_cast<std::uint32_t>(slots_.size());
        auto width = cohort_policy_.decode_width(rows, capacity);
        width = live_cohort_tiles_.program_rows(rows, capacity, width,
                                                cohort_policy_.widths == exec::CohortWidthMode::classes);
        width = dense_policy_.graph_width(rows, width);
        if (kind == ResidentAppendKind::verify && width > kMaxVerifyRows) width = rows;
        const auto plain_lanes = [&](unsigned physical, const exec::CohortTableRow* table = nullptr) {
            auto view = cohort_lanes(slots.front(), physical, table);
            view.independent_queries = true;
            return view;
        };
        bool ran = false;
        if (width != 0U && backend_.programs().cohort_step_graphs()) {
            backend_.prepare_route(width, kind, cohort_width);
            const bool incumbent_head = head && cohort_policy_.capture_unpadded_output(rows, width);
            const auto launch = [&](auto& graphs, const auto& input) {
                const auto before = graphs.instantiations();
                const auto bind = [&] {
                    if constexpr (std::is_same_v<std::remove_cvref_t<decltype(input)>, exec::CohortTableSubmission>)
                        return plain_lanes(width, graphs.block());
                    else
                        return plain_lanes(width);
                };
                const auto submit = [&](bool whole, bool capture_head) -> std::optional<exec::CohortProgramKey> {
                    // The head reads only the live prefix of the resident hidden buffer.
                    const auto score_layout = capture_head ? std::uint64_t{head->score_row} << 32U : 0U;
                    const exec::CohortProgramKey key{.width = width, .step = exec::CohortStepClass::decode,
                        .epilogue = capture_head ? head->epilogue : exec::CohortEpilogue::picks,
                        .layout = score_layout | (whole ? std::uint64_t{rows} << 8U : 0U) |
                                  static_cast<std::uint64_t>(kind),
                        .format = whole ? resident_draft_identity() :
                                          static_cast<std::uint64_t>(backend_.compact_weight_format()),
                        .profile = (whole ? std::uint64_t{cohort_width} << 1U : 0U) |
                                   static_cast<std::uint64_t>(capture_head && head->device_only),
                        .capture_output = capture_head};
                    const auto program = [&] { work(width, capture_head); };
                    if (!backend_.programs().try_bound_cohort_graph(graphs, true, input, bind, program, key, whole))
                        return std::nullopt;
                    return key;
                };
                auto submitted = full_step ? submit(true, true) : std::nullopt;
                if (full_step) {
                    if (!submitted) {
                        decode_full_step_receipt_.decline("cohort", exec::FullStepDecline::capture_unavailable, width);
                    } else if (graphs.instantiations() != before) {
                        HipFullStepReceipt::capture("cohort", width, rows, graphs.nodes(width));
                    }
                }
                // The narrow cache keeps a distinct key for the incumbent
                // fallback. The wide cache retains one binding per width.
                if (!submitted && (!full_step || width <= exec::kStepMaskRows))
                    submitted = submit(false, !full_step && incumbent_head);
                if (submitted) {
                    ran = true;
                    if (graphs.instantiations() != before) ++decode_slot_work_.captures;
                    else ++decode_slot_work_.replays;
                    if constexpr (!std::is_same_v<BindReplay, std::nullptr_t>)
                        bind_replay(graphs, width, submitted->capture_output, *submitted);
                }
            };
            if (width > exec::kStepMaskRows) {
                cohort_table_.resize(width);
                const auto input = exec::fill_cohort_decode_table(cohort_table_, cohort_lanes_, slot_count,
                                                                 cohort_context_);
                auto& graphs = backend_.programs().wide_cohort_graphs(decode_rows_);
                launch(graphs, input);
            } else {
                const auto input = exec::make_cohort_step(cohort_lanes_, width, slot_count, cohort_context_);
                launch(backend_.programs().decode_cohort_graphs(), input);
            }
        } else if (full_step) {
            decode_full_step_receipt_.decline("cohort", exec::FullStepDecline::route_unavailable, rows);
        }
        if (!ran) {
            const auto eager = [&] { work(rows, false); };
            if (live_cohort_tiles_.eager_lane_rows(rows)) {
                const auto input = exec::make_cohort_step(cohort_lanes_, rows, slot_count, cohort_context_);
                backend_.programs().run_eager_lanes(input, plain_lanes(rows), eager);
                if (rows > exec::kStepMaskRows) decode_slot_work_.h2d_bytes += exec::step_block_bytes(rows);
            } else {
                eager();
            }
            ++decode_slot_work_.eager;
        }
        if ((served_cli_route_ || explicit_packed_cohort_) && served_lane_passes_++ == 0U)
            std::cerr << Model::short_name << " HIP served cohort lanes rows=" << rows << '\n';
        return ran ? width : rows;
    }

    struct HipSplitDecodePass {
        unsigned first = 0U, rows = 0U;
        ResidentAppendKind kind{};
        exec::CohortProgramKey key{};
        std::function<void()> head;
    };

    void replay_hip_split_decode(unsigned lanes);
#endif

#if !defined(__HIPCC__)
    // Split a wide logical round using the existing one-pass body. Save full score rows in logical lane order.
    void decode_split_slots(std::span<const unsigned> slots, std::span<const unsigned> ids, std::span<unsigned> top);
#endif

    [[nodiscard]] unsigned taped_window_program_limit(const AppendState& state) const {
        constexpr auto lane_rows = std::min<unsigned>(attn::lanes::kMaxPreparedBf16Lanes, exec::kStepMaxRows);
        return resident_taped_window_limit(max_verify_rows(), state.convolution_tape_rows(), cohort_context_, lane_rows);
    }

    // The window program of a staged verify window on `state`: block row r = (id r, position committed + r, the
    // state's slot), every row valid (each stores its own KV row on the sequence's caches). Empty when the window is
    // outside the lanes form (one row, more rows than a lanes launch) or its slot has no directory entry.
    [[nodiscard]] std::optional<WindowProgram> window_program(const AppendState& state,
                                                              std::span<const unsigned> ids, unsigned pick_rows,
                                                              bool lanes_screened, bool screened) {
        const auto rows = static_cast<std::uint32_t>(ids.size());
        if (slot_directory_.span().empty() || rows > attn::lanes::kMaxPreparedBf16Lanes || rows > exec::kStepMaxRows)
            return std::nullopt;
        std::uint32_t slot = 0;
        while (slot < slots_.size() && slots_[slot]->active_state() != &state) ++slot;
        if (slot >= slots_.size()) return std::nullopt;
        // The resident convolution and head are bound at the exact physical width.
        const auto key = exec::verify_program_key({}, rows);
        WindowProgram program{};
        program.block = exec::verify_program_step(key, ids, state.committed(), slot,
                                                session::LinearVerifyRows::inclusive_valid);
        auto& owner = *slots_[slot];
        program.binding = {{layout_.kv_form(), paged_kv_block_rows(), visit_first_, visit_last_, launch_epoch()},
                           owner.history().data(), state.convolution_tape_data(), workspace(&state).draft_taps.data(),
                           state.convolution_tape_rows(), pick_rows, lanes_screened, screened};
        const auto planes = owner.planes();
        program.lanes.lanes.entries = slot_directory_.data();
        program.lanes.lanes.slots = slot_capacity_;
        program.lanes.base = {reinterpret_cast<std::uintptr_t>(key_lane_base(planes)),
                              reinterpret_cast<std::uintptr_t>(planes.values.data()),
                              reinterpret_cast<std::uintptr_t>(owner.history().data())};
        return program;
    }

#if !defined(__HIPCC__)
    // The device descriptor supplies each embedding ID. Padding reads ID 0.
    void embed_lanes(MutableRows output, unsigned rows, ResidentAppendKind kind,
                     const exec::StepBlock* block = nullptr, const exec::CohortTableRow* row_table = nullptr,
                     unsigned cohort_width = 0U, unsigned live_rows = 0U);

    // One cohort decode step through the program of `width` (R = slots.size() <= width lanes; rows past R
    // are padding that repeats lane 0 and writes no state). The head runs on the R real rows.
    // Output capture is available for unpadded programs. When the program declines, the
    // same transaction runs the incumbent eager forward for the R lanes. Each lane's bits are those of its
    // eager row (lane stages: shared EXACT lane forms; row-wise stages: batch invariant).
    void decode_cohort(std::span<const unsigned> slots, std::span<const unsigned> ids, std::span<unsigned> top,
                       std::uint32_t width, bool reads_scores, bool warming = false);
#endif

    template <class Transfer>
    void transfer_slot_checkpoint(unsigned slot, unsigned rows, Transfer transfer) {
        std::size_t offset = 1U;
        transfer_checkpoint([&] {
            slots_.at(slot)->visit_checkpoint_regions(rows, [&](std::span<std::byte> region) {
                transfer(region, offset);
                offset += region.size();
            });
        });
    }

    void reset_slot(unsigned slot) {
        ensure_slot(slot);
        if (slot == 0U) {  // a fresh sequence: its taps are written from row 0
            slot0_taps_stale_ = false;
            ++slot0_sequence_;
        } else if (cohort_tap_rows_ != 0U) {
            ++slot_sequences_.at(slot);
        }
        // KV visibility is determined by the fresh frontier. No old row is read.
        slots_.at(slot)->reset([&](std::span<float> history) {
            device::native::clear(history.data(), history.size_bytes(), stream_.get());
        });
    }

    enum class GroupTapCapture { disabled, cohort, prefill };

    [[nodiscard]] ForwardWorkspace workspace(const AppendState* state = nullptr,
                                              GroupTapCapture group_taps = GroupTapCapture::cohort) {
        const auto taps = state ? bound_draft_taps(state) : std::span<std::uint16_t>{};
        ForwardWorkspace work{activations_.span(), history_backup_.span(), kv_backup_.span(),
            taps, !taps.empty() && taps.data() != draft_taps_.data()};
        if ((group_taps != GroupTapCapture::disabled && cohort_tap_rows_ != 0U) ||
            (group_taps == GroupTapCapture::prefill && !draft_taps_.span().empty())) {
            work.tap_owner = this;
            work.resolve_taps = [](void* owner, const AppendState* member) {
                return static_cast<ResidentDecoder*>(owner)->bound_draft_taps(member);
            };
        }
        return work;
    }

    [[nodiscard]] core::LowBitArithmetic resolve_lowbit_arithmetic(ResidentAppendKind kind, std::uint64_t context,
                                                                  ResidentLowBitShape shape) const {
        const auto phase = kind == ResidentAppendKind::prefill ? profile::Phase::prefill : profile::Phase::decode;
        const std::string route = " packed=" + std::to_string(backend_.packed_decode()) +
            " tail=" + std::to_string(tail_rows_) + " served=" + std::to_string(served_cli_route_) +
            " graphs=" + std::to_string(backend_.programs().step_graphs());
        return lowbit_timing_->select(phase, context, shape.live_lanes, shape.physical_rows, prefill_rows_, route);
    }

    // A selector for a decode-only pack has no effect on a BF16 pass.
    [[nodiscard]] bool has_incumbent_weight_timing() const {
        return lowbit_timing_ && !decode_only_weight_routes_;
    }

    void select_lowbit_arithmetic(ResidentAppendKind kind, std::uint64_t context, ResidentLowBitShape shape) {
        if (lowbit_timing_ && (!decode_only_weight_routes_ || backend_.lowbit_applies(kind, shape.physical_rows)))
            backend_.set_lowbit_arithmetic(resolve_lowbit_arithmetic(kind, context, shape));
    }

    void select_lowbit_cohort(std::span<const AppendGroup> groups, ResidentLowBitShape shape) {
        if (!lowbit_timing_ || incumbent_decode_weight_route()) return;
        const auto context = groups.front().state->committed();
        const bool uniform = std::ranges::all_of(groups, [context](const auto& group) {
            return group.state->committed() == context;
        });
        backend_.set_lowbit_arithmetic(resolve_lowbit_arithmetic(ResidentAppendKind::decode, uniform ? context + 1U : 0U, shape));
    }

    [[nodiscard]] static unsigned checked_pick(unsigned selected) {
        if (selected >= Model::output_vocabulary) throw std::runtime_error("resident decoder: non-finite output logits");
        return selected;
    }

    [[nodiscard]] static unsigned checked_token(const core::ResidentGreedy& greedy, std::size_t row) {
        return checked_pick(greedy.token(row));
    }

    // The speculative verify preview still requires linear resident BF16.
    [[nodiscard]] bool preview_kv_is_preallocated() const {
        return !layout_.paged() && layout_.kv_form() == kv::Form::bf16 &&
            layout_.host_kv_elements_per_plane() == 0U;
    }

    [[nodiscard]] bool decode_advance_position(unsigned position) const {
        if (!layout_.admits(position, 1U)) return false;
        const session::KvAppendChunk chunk{position, 1U};
        for (const auto visit : SessionPlan::visits())
            if (session::overwrites_committed_row(layout_.visit(visit), chunk)) return false;
        return true;
    }

    // The append transaction owns the frontier. Page reservations only make
    // the write destinations private and available in stream order.
    [[nodiscard]] bool reserve_decode_advance_pages(std::span<const ResidentAsyncDecode::Row> rows,
                                                    unsigned lead, bool current = false) {
        if (!layout_.paged()) return true;
        try {
            for (const auto& row : rows) {
                const auto position = current ? row.position - 1U : row.position + lead;
                slots_[row.slot]->reserve_append_pages({position, 1U});
            }
        } catch (const DeviceAllocationError&) {
            return false;
        } catch (const std::bad_alloc&) {
            return false;
        }
        return true;
    }

    [[nodiscard]] bool reserve_decode_advance(std::span<const unsigned> slots, bool incumbent = false,
                                              unsigned passes = 1U) {
        const auto form = layout_.kv_form();
        const bool hip_paged = Backend::kBackendHip && layout_.paged() &&
            (form == kv::Form::bf16 || form == kv::Form::int8_token || form == kv::Form::int4_g16) && replayable_kv();
        const bool cuda_paged = decode_step_.async && !Backend::kBackendHip && layout_.paged() &&
            form == kv::Form::bf16 && replayable_kv();
        const bool extended = passes > 1U || hip_paged;
        const bool stable_image = fixed_decode_weight_image_ ||
            (decode_only_weight_routes_ ? incumbent : !calibrated_decode_);
        if (!decode_step_.async_output(backend_.programs().advances_greedy()) ||
            (!preview_kv_is_preallocated() && !hip_paged && !cuda_paged) ||
            (extended && !extended_decode_advance_enabled()) ||
            !stable_image || has_incumbent_weight_timing() ||
            !draft_taps_.span().empty() || cohort_tap_rows_ != 0U || speculative_round_draft_) return false;
        async_rows_.clear();
        for (const auto slot : slots) {
            auto& owner = *slots_.at(slot);
            const auto position = owner.state().committed() + 1U;
            if (!decode_advance_position(position)) return false;
            async_rows_.push_back({slot, position, owner.history()});
        }
        // The current append must fit for every lane before any optional
        // successor storage can consume the remaining capacity.
        if (!reserve_decode_advance_pages(async_rows_, 0U, true)) return false;
        if (!async_decode_.reserve(async_rows_, backend_.programs().decode_status_capacity(), passes)) return false;
        try {
            greedy_.reserve_device_only();
        } catch (const std::exception&) {
            return false;
        }
        return reserve_decode_advance_pages(async_rows_, 0U);
    }

    // The current pick-only reply needs neither history snapshots nor a
    // valid successor position. Reuse the mailbox even when forward advance
    // is declined (e.g. at the output limit or with model taps retained).
    [[nodiscard]] bool reserve_decode_reply(std::span<const unsigned> slots) {
        if (!host_pipeline_enabled() || slots.size() < 2U || !backend_.programs().has_decode_overlap())
            return false;
        async_rows_.clear();
        for (const auto slot : slots) async_rows_.push_back({slot, 0U, {}});
        if (!async_decode_.reserve(async_rows_, backend_.programs().decode_status_capacity())) return false;
        try {
            greedy_.reserve_device_only();
        } catch (const std::exception&) {
            return false;
        }
        return true;
    }

    enum class DecodeAdvance { current, submit, roll };
    using DecodeAdvanceInput = AdvanceDecodeRows<core::ResidentGreedy::DevicePicks>;

    template <class Replay>
    void submit_decode_advance(DecodeAdvanceInput input, Replay replay, unsigned width = 1U) {
        decode_advance_work_ = {.physical_rows = width, .passes = 1U, .replays = 1U,
                                .max_pass_rows = width};
        input.active_rows = static_cast<unsigned>(async_decode_.rows().size());
        decode_advance_replay_ = [this, input, replay, width] {
            device::native::check(core::pointwise::elements(width, input, stream_.get()),
                                  "prepare device decode rows");
            replay();
            backend_.programs().prepare_overlap();
        };
        queue_decode_reply(DecodeAdvance::submit);
    }

    void trace_decode_advance(const char* event, std::size_t slots, const CohortVerifyWork& work) const {
        static const bool trace = envcfg::flag("STRIX_DECODE_ADVANCE_TRACE", false);
        if (!trace) return;
        std::fprintf(stderr, "strix-decode-advance-live/v1 model=%s event=%s kv=%.*s paged=%u slots=%zu "
                     "passes=%u physical_rows=%u max_pass_rows=%u replays=%u submit=%llu use=%llu discard=%llu\n",
                     Model::model_id, event, static_cast<int>(kv::name(layout_.kv_form()).size()),
                     kv::name(layout_.kv_form()).data(), static_cast<unsigned>(layout_.paged()), slots,
                     work.passes, work.physical_rows, work.max_pass_rows, work.replays,
                     plain_advance_submitted_, plain_advance_used_, plain_advance_discarded_);
    }

    void queue_decode_reply(DecodeAdvance action) {
        backend_.programs().publish_and_advance([&](auto flags, const unsigned* auxiliary) {
            const auto validate = [&](std::span<const unsigned> status, unsigned failure) {
                backend_.programs().validate_decode_status(status, failure);
            };
            const auto picks = greedy_.device_picks(false);
            switch (action) {
                case DecodeAdvance::current:
                    async_decode_.read_current(stream_.get(), picks, flags, auxiliary,
                                               [this] { backend_.programs().prepare_overlap(); }, validate);
                    break;
                case DecodeAdvance::submit:
                    async_decode_.submit(stream_.get(), picks, flags, auxiliary, decode_advance_replay_, validate);
                    break;
                case DecodeAdvance::roll:
                    async_decode_.advance(stream_.get(), picks, flags, auxiliary, decode_advance_replay_, validate);
                    break;
            }
        });
        try {
            for (const auto pick : async_decode_.current_tokens()) (void)checked_pick(pick);
        } catch (...) {
            discard_plain_decode_advance();
            throw;
        }
        if (action != DecodeAdvance::current) {
            ++plain_advance_submitted_;
            trace_decode_advance("submit", async_decode_.rows().size(), decode_advance_work_);
        }
    }

    bool consume_decode_advance(std::span<const unsigned> slots, std::span<const unsigned> ids, std::span<unsigned> top) {
        if (!async_decode_.matches(slots, ids)) return false;
        groups_.clear();
        for (const auto& row : async_decode_.rows()) {
            auto& state = slots_[row.slot]->state();
            if (state.committed() != row.position) return false;
            groups_.push_back({&state, {row.position, 1U}});
        }
        // Only this append transaction publishes the successor. A changed
        // schedule discards it before using the workspace or slot histories.
        bool roll = decode_advance_replay_ && backend_.programs().advances_greedy() &&
            std::ranges::all_of(async_decode_.rows(), [&](const auto& row) {
                return decode_advance_position(row.position + 1U);
            });
        try {
            AppendState::append_batch(groups_, [&] {
                if (!async_decode_.pending()) return;
                if (std::exchange(roll, false)) {
                    queue_decode_reply(DecodeAdvance::roll);
                    std::ranges::copy(async_decode_.current_tokens(), top.begin());
                } else {
                    async_decode_.receive(top, [&](std::span<const unsigned> status, unsigned failure) {
                        backend_.programs().validate_decode_status(status, failure);
                    });
                    decode_advance_replay_ = {};
                }
            }, [&] {
                if (std::exchange(roll, false)) roll = reserve_decode_advance_pages(async_decode_.rows(), 1U);
            }, [&] {
                for (const auto pick : top) (void)checked_pick(pick);
            });
        } catch (...) {
            discard_plain_decode_advance();
            throw;
        }
        pending_scores_ = {};
        last_logit_rows_ = 0U;
#if !defined(__HIPCC__)
        split_score_rows_ = 0U;
#endif
        decode_slot_work_ = decode_advance_work_;
        decode_slot_work_.d2h_bytes = top.size_bytes();
        ++plain_advance_used_;
        exec::record_advance_use(exec::AdvanceRoute::plain);
        trace_decode_advance("use", slots.size(), decode_slot_work_);
        if (!async_decode_.pending()) decode_advance_work_ = {};
        return true;
    }

    template <class Work>
    void run_prefill_body(std::span<const AppendGroup> groups, unsigned rows, bool grouped,
                          const std::uint32_t* positions, Work&& work) {
        auto& programs = backend_.programs();
        const auto format = programs.prefill_program_format();
        if (!format || rows < 2U || rows > kResidentPrefillGraphMaxRows ||
            groups.size() > kResidentPrefillGraphMaxMembers || layout_.host_kv_elements_per_plane() != 0U) {
            programs.run_prefill_body(nullptr, nullptr, std::forward<Work>(work));
            return;
        }
        ResidentPrefillProgramKey key{
            .rows = rows, .members = static_cast<unsigned>(groups.size()),
            .kv_form = static_cast<unsigned>(layout_.kv_form()),
            .first_visit = grouped ? 0U : visit_first_, .last_visit = grouped ? Model::visits : visit_last_,
            .format = *format, .grouped = grouped, .live_positions = positions != nullptr};
        for (std::size_t i = 0; i < groups.size(); ++i) {
            const auto& group = groups[i];
            const auto taps = bound_draft_taps(group.state);
            key.lanes[i] = {group.state, taps.data(), taps.size(),
                            positions ? 0U : group.chunk.first_position, group.chunk.rows};
        }
        programs.run_prefill_body(&key, positions, std::forward<Work>(work));
    }

    void embed(std::span<const unsigned> ids, MutableRows output, unsigned rows, ResidentAppendKind kind,
               unsigned decode_cohort_width = 0U, std::optional<unsigned> prefill_position = {});

    // Provided rows of one chunk: staged on the device, widened over the looked-up rows, then normalized with
    // the embed_norm gain (the same RMS launch the HIP token rows take). Prefill only: never inside a capture.
    void splice_rows(const session::EmbedSplice& splice, MutableRows embeddings);


    void validate_inputs(const AppendState& state, std::span<const unsigned> tokens,
                         std::span<float> logits) const {
        if (state.poisoned()) throw std::runtime_error("resident decoder: device session is invalid");
        if (state.staged()) throw std::logic_error("resident decoder: commit the staged verify rows first");
        if (!layout_.admits_sequence(state.committed(), tokens.size()))
            throw std::invalid_argument("resident decoder: input tokens exceed the session context");
        if (!logits.empty() && logits.size() != Model::output_vocabulary)
            throw std::invalid_argument("resident decoder: logits output must hold one vocabulary row");
        if (std::ranges::any_of(tokens, [](unsigned id) { return id >= Model::vocabulary; }))
            throw std::out_of_range("token id exceeds the resident vocabulary");
    }

    [[nodiscard]] bool has_tensor_head() const noexcept { return tensor_weights_ && tensor_weights_->head; }
    // No tensor images, or every bound image gives a row its bits at every call height up to rows.
    [[nodiscard]] bool tensor_images_rows_invariant(unsigned rows) const noexcept {
        return !tensor_weights_ || tensor_weights_->prompt_group_rows_invariant(rows);
    }

    [[nodiscard]] const ResidentHeadPolicy& head_policy() const noexcept { return head_policy_; }

    [[nodiscard]] bool tensor_head_preferred(unsigned rows) const noexcept {
        return head_policy().choose(rows) != ResidentHeadChoice::incumbent;
    }

    [[nodiscard]] bool uses_packed_screen_weights() const noexcept {
        return head_policy().packed_screen();
    }

#if defined(__HIPCC__)
    [[nodiscard]] bool has_w6_head() const noexcept {
        return has_tensor_head() && tensor_weights_->head->format() == lowprec::TensorWeight::w6_group32;
    }
#endif

    [[nodiscard]] bool admit_packed_candidate_head() const noexcept {
        return head_policy().packed_screen() && packed_candidate_head_enabled() && !tensor_formats_.head_activation8() &&
            supports_packed_candidate_head(tensor_weights_->head->format());
    }

    [[nodiscard]] bool screen_replaced_by_compact(ResidentAppendKind kind, unsigned forward_rows) const noexcept {
        return !uses_packed_screen_weights() && weights_.compact_head_bound() &&
            backend_.compact_weight_format(kind, forward_rows) == ResidentCompactWeights::all;
    }

    [[nodiscard]] bool screen_matches(ResidentAppendKind kind, unsigned rows) const noexcept {
        return head_screen_policy_.screen_matches(screen_replaced_by_compact(kind, rows), tensor_head_preferred(rows),
                                           uses_packed_screen_weights());
    }

    [[nodiscard]] bool tensor_head_w8a8(unsigned rows) const noexcept {
        const auto choice = head_policy().choose(rows);
        return choice == ResidentHeadChoice::w8a8 ||
            (choice == ResidentHeadChoice::tensor &&
             tensor_weights_->head->activation(rows) != lowprec::TensorActivation::bf16);
    }

    void note_resident_head(ResidentHeadPath path, unsigned rows, unsigned batches,
                            const char* activation = "") {
#if defined(__HIPCC__)
        const unsigned min_rows = has_w6_head() ? 1U : kLegacyResidentScreenRows + 1U;
#else
        constexpr unsigned min_rows = 1U;
#endif
        if (rows < min_rows || rows > exec::kCohortTableMaxRows || !resident_head_receipt_enabled())
            return;
        const auto index = static_cast<std::size_t>(path);
        auto& seen = reported_head_rows_[index];
        if (seen.test(rows - 1U)) return;
        seen.set(rows - 1U);
        std::fprintf(stderr, "strix-resident-head/v1 model=%s backend=%s path=%s rows=%u batches=%u%s\n",
                     Model::short_name, Model::backend_kind.data(), kResidentHeadPaths[index], rows, batches, activation);
    }

    bool project_tensor_head(const float* input, unsigned rows, std::span<float> output,
                             unsigned pitch, bool softcap, bool report = true, bool allow_short_w8a8 = true) {
#if defined(__HIPCC__)
        if (head_overlay_) {
            // The overlay head: `pitch` consecutive head rows per input row (the pad outputs of a pitched row are
            // stored vocabulary rows nobody reads, as in the incumbent pitched head), then the decoder's epilogue.
            // A score span that ends at the last row's live outputs takes that row at the live width.
            const auto elements = ::strix::head::logit_rows_elements(rows, Model::output_vocabulary, pitch);
            if (rows == 0U || pitch < Model::output_vocabulary || output.size() < elements)
                throw std::invalid_argument("invalid overlay head output extent");
            const bool padded = output.size() >= std::size_t{rows} * pitch;
            const unsigned whole = padded ? rows : rows - 1U;
            float* const last = output.data() + std::size_t{whole} * pitch;
            const auto stream = stream_.get();
            if (whole != 0U) backend_.check(head_overlay_->project(input, whole, pitch, output.data(), stream));
            if (!padded)
                backend_.check(head_overlay_->project(input + std::size_t{whole} * Model::hidden_width, 1U,
                                                      Model::output_vocabulary, last, stream));
            if (softcap) {
                if (whole != 0U)
                    backend_.check(core::enqueue_bf16_head_softcap(whole, pitch, output.data(), Model::logit_softcap, stream));
                if (!padded)
                    backend_.check(core::enqueue_bf16_head_softcap(1U, Model::output_vocabulary, last, Model::logit_softcap,
                                                                   stream));
            }
            if (report && softcap) note_resident_head(ResidentHeadPath::tensor, rows, 1U, " activation=a8 overlay=1");
            return true;
        }
#endif
        if (head_policy().choose(rows, allow_short_w8a8) == ResidentHeadChoice::incumbent) return false;
        const bool short_w8a8 = allow_short_w8a8 && head_policy().short_w8a8(rows);
        if (output.size() < ::strix::head::logit_rows_elements(rows, Model::output_vocabulary, pitch))
            throw std::invalid_argument("invalid tensor head output extent");
        lowprec::resident_projection::Image::Dispatch dispatch;
        const bool trace = softcap && report && resident_head_receipt_enabled();
        backend_.check(tensor_weights_->head->project(input, rows, output.data(), pitch,
            softcap ? lowprec::TensorEpilogue::bf16_softcap : lowprec::TensorEpilogue::raw,
            tensor_weights_->workspaces->head, stream_.get(), Model::logit_softcap, short_w8a8,
            trace ? &dispatch : nullptr));
        if (trace) {
            const auto activation = short_w8a8
                ? lowprec::TensorActivation::int8_row : tensor_weights_->head->activation(rows);
            const auto path = dispatch.row_weight_band_batches == 0U ? ResidentHeadPath::tensor :
                dispatch.row_weight_band_batches == dispatch.batches ? ResidentHeadPath::row_weight_band :
                ResidentHeadPath::tensor_mixed_band;
            note_resident_head(path, rows, dispatch.batches, short_w8a8 ? " activation=w8a8-short" :
                activation == lowprec::TensorActivation::bf16 ? " activation=bf16" : " activation=a8");
        }
        return true;
    }

    // A pick-only verify and a mixed cohort use the same device head output.
    // STRIX_STEP_FAMILY_TIMER: every LM head projection (all paths: cohort scores, verify head, single row, screened
    // rows) opens `head` and closes into `head_readout`, so head = projection kernels only and head_readout_stamps
    // per round = head projections per round, except in the per-row fallback, where the nested spans stamp
    // head_readout once per row plus once (launch counts cover captured nodes only; eager launches count 0).
    template <class S>
    struct HeadFamilySpan {
        S stream;
        explicit HeadFamilySpan(S s) noexcept : stream(s) { serve::step_family(serve::StepFamily::head, s); }
        ~HeadFamilySpan() { serve::step_family(serve::StepFamily::head_readout, stream); }
    };

    void enqueue_screened_rows(const float* input, unsigned rows, core::ResidentGreedy& greedy,
                              bool readback = true) {
        const HeadFamilySpan<decltype(stream_.get())> head_span(stream_.get());
#if defined(__HIPCC__)
        greedy.enqueue_produced_rows(rows, [&](HipGreedyRowsReply* replies) {
            return screen_->enqueue_lanes(input, rows, Model::hidden_width, replies, stream_.get(),
                                          resident_batched_head_enabled());
        }, readback);
        if (has_w6_head()) note_resident_head(ResidentHeadPath::screened, rows, 1U);
#else
        greedy.enqueue_produced_rows(rows, [&](std::uint32_t* tokens) {
            return screen_->enqueue(input, ::strix::cuda::core::head_argmax::EmitIndexOrNone{tokens},
                                    stream_.get(), rows, Model::hidden_width);
        }, stream_.get(), readback);
        note_resident_head(ResidentHeadPath::screened, rows, resident_head_batches(rows, screen_->max_lanes()));
#endif
    }

    [[nodiscard]] bool wide_bf16_head(unsigned rows) const noexcept {
        return tensor_formats_.wide_bf16_head && rows > kResidentWideHeadRows && padded_bf16_head(rows);
    }

    // STRIX_HEAD_PAD_NARROW: the same padded MMA head for 2..kResidentWideHeadRows rows (one row stays FP32).
    [[nodiscard]] bool narrow_padded_head(unsigned rows) const noexcept {
        return tensor_formats_.pad_narrow_head && rows >= 2U && rows <= kResidentWideHeadRows &&
            padded_bf16_head(rows);
    }

    // Either padded MMA head (wide lever or pad-narrow switch) serves these rows.
    [[nodiscard]] bool padded_mma_head(unsigned rows) const noexcept {
        return wide_bf16_head(rows) || narrow_padded_head(rows);
    }

    [[nodiscard]] bool padded_bf16_head(unsigned rows) const noexcept {
        return !Backend::kBackendHip && rows <= exec::kCohortTableMaxRows && kLogitPitch > Model::output_vocabulary &&
            kLogitPitch == resident_cuda_mma_head_outputs(Model::hidden_width, Model::output_vocabulary,
                                                          Model::vocabulary) &&
            !tensor_head_preferred(rows) && !(weights_.compact_head_bound() && backend_.lowbit_chunk()) &&
            resident_batched_head_enabled();
    }

    bool try_project_batched_head(const float* input, unsigned rows, std::span<float> scores) {
#if defined(__HIPCC__)
        // The established HIP cohort paths already project pitched rows. Switch only the wide per-row callers.
        if (rows <= kCohortPassRows || !resident_batched_head_enabled()) return false;
        project_head_rows(input, rows, scores);
#else
        if (rows <= 1U || !resident_batched_head_enabled()) return false;
        constexpr auto pitch = static_cast<unsigned>(kLogitPitch);
        if (project_tensor_head(input, rows, scores, pitch, true)) return true;
        if (weights_.compact_head_bound() && backend_.lowbit_chunk()) {
            backend_.check(enqueue_cuda_resident_compact_head(weights_.compact_head(), Model::output_vocabulary,
                pitch, input, rows, scores, Model::logit_softcap, stream_.get(), backend_.lowbit_arithmetic()));
            note_resident_head(ResidentHeadPath::compact, rows, 1U);
        } else {
            const bool fits = rows <= scores.size() / pitch;
            const bool wide = wide_bf16_head(rows) && fits;
            const bool narrow = narrow_padded_head(rows) && fits;
            backend_.check(enqueue_cuda_resident_bf16_head(input, rows,
                {Model::hidden_width, Model::vocabulary, Model::output_vocabulary, Model::logit_softcap},
                pitch, Model::unembed(weights_).data(), scores, stream_.get(), wide, narrow));
            note_resident_head(wide ? ResidentHeadPath::wide_bf16 :
                               narrow ? ResidentHeadPath::narrow_bf16 : ResidentHeadPath::bf16, rows, 1U);
        }
#endif
        return true;
    }

#if defined(__HIPCC__)
    // Softcapped score rows of `rows` consecutive cohort lanes (decode_slots_served, served route lever only) at the
    // decoder's one row pitch: row r lands at logit_row_offset(r, kLogitPitch) for any row count. A BF16 head with more
    // than one row goes through the shared pitched rows head (core::enqueue_bf16_softcap_head_rows): up to
    // gemv_rows::max_rows rows a launch read the head once and keep every row on its one-row body (same chunk order and
    // wave sum), so the bits of the per-row launch; the pad outputs of a row are stored vocabulary rows nobody picks or
    // reads. A compact Q8_0 head takes the shared Q8_0 form of the same contract
    // (core::enqueue_resident_q8_softcap_head_rows). A single row takes the one-row head.
    void project_head_rows(const float* input, unsigned rows, std::span<float> scores);
#else
    void project_cuda_cohort_scores(const float* input, unsigned rows, std::span<float> logits, bool tensor_batch);
#endif

#if !defined(__HIPCC__)
    void project_resident_verify_head(const float* input, unsigned rows, std::span<float> scores);
    void prepare_banded_head();
    [[nodiscard]] bool admit_banded_head_pick(unsigned rows, std::size_t scratch_bytes) const;
    bool try_pick_banded_head(const float* input, unsigned rows, std::span<float> scratch,
                              core::ResidentGreedy& greedy, bool readback);
#endif

    // `rows` consecutive input rows (rows > 1 only without the softcap) into rows x vocabulary scores.
    void project_head(const float* input, std::span<float> row_scores, bool softcap, unsigned rows = 1U,
                      unsigned score_rows = 0U);

    void reserve_staged_logits(std::size_t elements) {
        if (elements <= staged_logits_size_) return;
        void* address{};
#if defined(__HIPCC__)
        device::native::check(hipHostMalloc(&address, elements * sizeof(float)), "allocate resident logits reply");
#else
        device::native::check(cudaMallocHost(&address, elements * sizeof(float)), "allocate resident logits reply");
#endif
        staged_logits_.reset(static_cast<float*>(address));
        staged_logits_size_ = elements;
    }

    [[nodiscard]] quality::scl::Top2 append_top2(std::span<const unsigned> ids, ResidentAppendKind kind,
            const quality::scl::Params& policy, std::span<float> scores);
    [[nodiscard]] unsigned append(AppendState& state, std::span<const unsigned> ids, bool pick_next,
                                  std::span<float> host_logits, ResidentAppendKind kind = ResidentAppendKind::prefill,
                                  std::span<unsigned> verify_top = {}, const session::EmbedSplice* splice = nullptr,
                                  bool scores_read = false, std::span<float> gate_head_scores = {},
                                  Top2Read* top2 = nullptr);

    // Counts a greedy pick that ran screened; the lever's first one is reported once (the route ran, not only built).
    void note_screened_pick() {
        if (screened_picks_++ == 0U && (head_.reason == HeadReason::lever || has_tensor_head()))
            std::cerr << Model::log_name << " head screened first pick\n";
    }

    void bind_screen(unsigned lanes) {
        if (uses_packed_screen_weights()) {
            const auto& image = *tensor_weights_->head;
            screen_.emplace(packed_candidate_rows(image.matrix(), image.format()), Model::output_vocabulary,
                            Model::hidden_width, Model::logit_softcap, stream_.get(), lanes);
        } else {
#if defined(__HIPCC__)
            const unsigned bits = core::screened_head_plan::plane_bits();
#else
            const unsigned bits = 8U;  // the CUDA binding keeps the measured 8-bit plane
#endif
            screen_.emplace(Model::unembed(weights_).data(), Model::output_vocabulary, Model::hidden_width,
                            Model::logit_softcap, stream_.get(), bits, lanes);
        }
    }

    bool build_screen(unsigned lanes) {
#if !defined(__HIPCC__)
        if (!uses_packed_screen_weights() && weights_.compact_head_bound() && !weights_.bf16_bound()) return false;
#endif
        try {
            bind_screen(lanes);
        } catch (const std::exception& error) {
#if defined(__HIPCC__)
            if (!has_tensor_head()) throw;
            static_cast<void>(hipGetLastError());
#else
            static_cast<void>(cudaGetLastError());
#endif
            screen_.reset();
            std::cerr << Model::log_name << " head screened plane not built: " << error.what() << '\n';
            return false;
        }
        if (screen_->usable()) return true;
        screen_.reset();
        if (uses_packed_screen_weights()) {
            std::cerr << Model::log_name << " head packed screen declined: unsupported shape or plane\n";
            profile::record_decline({"head-packed-screen", "on", "full head", profile::DeclineOrigin::backend, {},
                                     "unsupported shape or plane"}, std::cerr);
        }
        return false;
    }

#if !defined(__HIPCC__)
    bool build_screen() {
        return build_screen(std::min(Model::screen_lanes(max_verify_rows(), decode_rows_),
                                    resident_screen_capacity(core::screened_head_plan::kMaxLanes)));
    }
#endif

    // The score rows a screened pick skipped (the one-row pick, or a level-2 lanes pick of a cohort): recomputed on the
    // first score read (read_slot_logits, e.g. a sampled served lane) from the head inputs that pick used (still in
    // hidden_: no forward ran since), with the same arithmetic and pitch as the unscreened pick.
    // The descriptor stays until every row is projected: a projection that throws leaves it pending, so a retried read
    // recomputes the rows from the same inputs instead of reading the score rows of an earlier step.
    void materialize_scores() {
        if (pending_scores_.rows == 0U) return;
        const auto pending = pending_scores_;
        const auto scores = std::span<float>(pending.scores, std::size_t{pending.rows} * kLogitPitch);
#if !defined(__HIPCC__)
        if (head_policy().retain_bf16() || head_policy().fixed_int8()) {
            project_cuda_cohort_scores(pending.input, pending.rows, scores, true);
            pending_scores_ = {};
            return;
        }
#endif
        if (!try_project_batched_head(pending.input, pending.rows, scores)) {
            for (unsigned row = 0; row < pending.rows; ++row)
                project_head(pending.input + std::size_t{row} * Model::hidden_width,
                             scores.subspan(::strix::head::logit_row_offset(row, kLogitPitch), Model::output_vocabulary),
                             true, 1U, pending.rows);
        }
        pending_scores_ = {};
    }

    // Before an operation overwrites hidden_ (the head inputs of a deferred pick): score rows that stay readable after it
    // (last_logit_rows_ still describes them: a multi-row verify writes its scores to verify_logits_, a prompt chunk
    // writes none) are materialized first, so a late read_slot_logits gets this step's bits exactly as with eager scores;
    // rows the operation itself rewrites (one deferred row and a one-row pick into row 0) or no longer describes
    // (last_logit_rows_ == 0) are dropped. The one-row screened pick followed by the next one-row pick never projects.
    void settle_pending_scores(bool rewrites_row0) {
        if (pending_scores_.rows == 0U) return;
        if (last_logit_rows_ == 0U || (rewrites_row0 && pending_scores_.rows == 1U)) {
            pending_scores_ = {};
            return;
        }
        materialize_scores();
    }

#if defined(__HIPCC__)
    // Verify rows level 2: rebuild the screened head with as many lanes as one pass-1 group holds on this device (the
    // plane is read once for all of them, screened_head_plan::pass1_lanes against the shared memory of the device the
    // screen launches on); the served route sizes it for its cohort width (Model::screen_lanes: its pass-1 groups read the
    // plane rows together). Declined (the one-row screen kept) without a screened head or with fewer than two lanes.
    bool admit_lanes_pick() {
        if (!screen_) return false;
        const auto native_capacity = resident_screen_capacity(core::screened_head_plan::kMaxLanes);
        const auto capacity = has_w6_head()
            ? packed_head_screen_capacity(native_capacity, packed_head_screen_lane_limit()) : native_capacity;
        if (capacity < 2U) return false;
        int device = 0;
        device::native::check(hipGetDevice(&device), "query the resident head device");
        const auto group = core::hip_screened_head::pass1_lanes(Model::hidden_width, kMaxVerifyRows, device);
        const auto cohort = resident_batched_head_enabled() && wide_served_rows_
            ? decode_rows_ : std::min(decode_rows_, kCohortPassRows);
        const auto lanes = Model::screen_lanes(served_cli_route_ || explicit_packed_cohort_, served_head_wide_, group,
                                             cohort, capacity);
        if (lanes < 2U) return false;
        if (!screen_->reserve_lanes(lanes) &&
            (lanes <= kCohortPassRows || !screen_->reserve_lanes(kCohortPassRows)))
            return false;
        screen_group_lanes_ = std::min(group, screen_->max_lanes());
        return true;
    }

    // Rows a verify window (or the incumbent cohort body) screens through the lanes pick: one pass-1 group, as before the
    // served screen was sized for the cohort width.
    [[nodiscard]] unsigned verify_screen_lanes() const noexcept {
        return screen_ ? std::min(screen_->max_lanes(), screen_group_lanes_) : 0U;
    }
#endif

    // Why grouped prompt prefill is off for this decoder (nullptr: it may group); see prefill_group_first.
    [[nodiscard]] PrefillGroupArithmetic group_arithmetic(std::uint64_t rows, std::uint64_t positions) const {
        return prompt_group_arithmetic_ ? prompt_group_arithmetic_(rows, positions) : PrefillGroupArithmetic{};
    }

    [[nodiscard]] const char* group_refusal(bool request_bound = false) const noexcept {
        return prefill_group_refusal({
            .emits_first_route = served_cli_route_ && prefill_emits_first(),
            .decode_rows = decode_rows_,
            // A decode-only image never serves a prompt pass, so its decode selector cannot change a prompt chunk
            // (compact_prompt_weights below still refuses an image that does).
            .lowbit_timing = has_incumbent_weight_timing() && !calibrated_decode_,
            .compact_prompt_weights = backend_.lowbit_applies(ResidentAppendKind::prefill, Model::group_solo_rows + 1U),
            .integer_class = backend_.integer_prefill(),
            .narrow_expert_image = !sliced_prefill_group_ && weight_plan_.repacked_prompt_experts(),
            .narrow_expert_rows_invariant = repacked_prefill_groups_,
            .draft_taps = group_refuses_draft_taps() && (!draft_taps_.span().empty() || cohort_tap_rows_ != 0U),
            .iu4 = backend_.prefill_iu4_selected(),
            .w4a4 = backend_.moe_w4a4_bound(),
            .a4w4 = backend_.dense_a4w4_selected(),
            // These three images can be rebound per request. While planning,
            // classify the prospective candidate instead of the previous image.
            .request_arithmetic_pending = !request_bound && static_cast<bool>(prompt_group_arithmetic_),
        });
    }

    void move_visit_state(unsigned visit, std::byte* host, std::size_t bytes, bool save, bool live_ring_only);
    void move_visit_rows(unsigned visit, std::uint64_t p0, std::uint64_t p1, std::byte* host, std::size_t bytes, bool save);

    unsigned append_prefill(AppendState& state, std::span<const unsigned> prompt, bool project_final,
                            std::span<float> logits = {}, Top2Read* top2 = nullptr) {
        validate_inputs(state, prompt, logits);
        return state.append_sequence(prompt, [&](std::span<const unsigned> chunk, bool last) {
            const bool project = last && project_final;
            return append(state, chunk, project, project ? logits : std::span<float>{},
                          ResidentAppendKind::prefill, {}, nullptr, false, {}, project ? top2 : nullptr);
        }, prefill_rows_, served_cli_route_ ? call_tail_rows(prompt.size()) : tail_rows_);
    }

    unsigned append_provided_rows(AppendState& state, std::span<const unsigned> ids,
                                   const session::EmbedSplice& splice, bool project, unsigned tail,
                                   std::span<float> logits = {});

    // Tail rows one prefill call of `rows` rows absorbs (Model::call_tail_rows within the admitted capacity).
    [[nodiscard]] unsigned call_tail_rows(std::size_t rows) const noexcept {
#if defined(__HIPCC__)
        return Model::call_tail_rows(rows, prefill_rows_, tail_rows_,
                                   [](unsigned enlarged) { return Backend::admits_chunk_rows(enlarged); });
#else
        (void)rows;
        return 0U;
#endif
    }

    static unsigned admitted_tail_rows(unsigned chunk_rows, unsigned tail_rows) noexcept {
#if defined(__HIPCC__)
        if (tail_rows == 0U) return 0U;
        return Model::prefill_tail_rows(chunk_rows, tail_rows, Backend::admits_chunk_rows(chunk_rows + tail_rows));
#else
        (void)chunk_rows;
        (void)tail_rows;
        return 0U;
#endif
    }

    // Served route lever: the tail capacity a reusable served decoder reserves (the largest admitted tail up to
    // tail_rows); each prefill call then absorbs its actual remainder within it (call_tail_rows).
    static unsigned admitted_tail_capacity(unsigned chunk_rows, unsigned tail_rows) noexcept {
#if defined(__HIPCC__)
        return Model::admitted_tail_capacity(chunk_rows, tail_rows,
                                           [](unsigned enlarged) { return Backend::admits_chunk_rows(enlarged); });
#else
        (void)chunk_rows;
        (void)tail_rows;
        return 0U;
#endif
    }

    // The served route lever is admitted on both backends (Model::served_prefill_emits_first).
    static constexpr bool admits_served_route(bool requested) noexcept {
#if defined(__HIPCC__)
        return Model::served_prefill_emits_first(true, requested);
#else
        return Model::served_prefill_emits_first(false, requested);
#endif
    }

    unsigned prefill_rows_, tail_rows_, decode_rows_, mixed_verify_rows_, slot_capacity_, verify_limit_, max_rows_;
    bool wide_serve_ = false;
    SessionPlan layout_;
    const bool resident_draft_window_;
    const ResidentHeadPolicy head_policy_;
    WeightPlan weight_plan_;
    device::native::StreamOwner stream_;
    typename Model::WeightStorage weight_storage_;
    device::native::Buffer<float> activations_, history_backup_;
    unsigned visit_first_ = 0U, visit_last_ = Model::visits;   // set_visit_range (pair prefill stage)
    device::native::Buffer<std::uint16_t> kv_backup_;
    device::native::Buffer<float> embeddings_, hidden_, logits_;
    std::optional<device::native::Buffer<std::uint16_t>> splice_staging_;  // allocated by the first provided-rows prefill
    device::native::Buffer<std::uint16_t> draft_taps_;
    // SCL contrast tap (tap_scores): norm.weight on the host, the early-exit row and its head scores (first use).
    std::vector<float> tap_scale_;
    std::optional<device::native::Buffer<float>> tap_row_, tap_logits_;
    unsigned tape_rows_;
    device::native::Buffer<float> convolution_tape_;
    device::native::Buffer<std::uint32_t> token_ids_;
    std::optional<ResidentUpload<std::uint32_t>> prefill_token_upload_;
    std::vector<std::uint32_t> prefill_input_;
    bool prefill_token_upload_attempted_{};
    Weights weights_;
#if defined(__HIPCC__)
    // Keep borrowed proposal-head views valid for the lifetime of the drafter.
    std::unique_ptr<lowprec::hip_backend::w6::ResidentImage> selector_w6_head_;
    std::unique_ptr<lowprec::hip_backend::w6::ResidentImage> selector_w6_tiled_head_;
#endif
    ResidentHeadScreenPolicy head_screen_policy_;
    TensorFormats tensor_formats_{};
    std::unique_ptr<TargetTensorWeights> tensor_weights_;
    std::array<std::bitset<exec::kCohortTableMaxRows>, kResidentHeadPaths.size()> reported_head_rows_{};
    Backend backend_;
    std::optional<LowBitTiming> lowbit_timing_;
    ResidentLanePool<Slot> slots_;
    void ensure_slot(unsigned slot);
    bool allocate_slot(unsigned slot);
    [[nodiscard]] bool lazy_slot_fits(unsigned slot, std::string_view origin,
                                      std::uint64_t pool_limit = std::numeric_limits<std::uint64_t>::max());
    bool lane_decline_reported_ = false;  // one decline line per pressure episode
    void evict_slot(unsigned slot);
    void prewarm_grown_slot_windows(std::span<const std::uint32_t> slots);
    bool lazy_served_slots_ = false;
    bool release_idle_slots_ = false;
    IdleLaneHold idle_lanes_;
    void evict_slot_batch(std::span<const std::uint32_t> slots);
    bool slot_directory_dirty_ = false;
    unsigned resident_slots_ = 0U;
    std::uint64_t resident_device_budget_ = 0U;
    std::vector<AppendGroup> groups_;
    std::vector<unsigned> pass_ids_;    // decode_slots input snapshot
    std::vector<unsigned> pass_picks_;  // decode_slots picks, published after the last pass
    bool co_forward_enabled_ = false;
    CoForwardPhaseImages co_forward_images_{};
#if defined(__HIPCC__)
    bool stage_programs_enabled_ = false;
#endif
    std::optional<device::native::Buffer<float>> group_heads_;  // the last row of each member of the last prompt group
    int group_taps_switch_ = group_taps_switch();
    bool group_taps_bound_ = false;     // unbound residents keep refusing draft taps
    bool served_cli_route_;             // served route lever, fixed at construction (admits_served_route)
    [[maybe_unused]] bool explicit_packed_cohort_;  // HIP decode form independent of prefill
    bool repacked_prefill_groups_ = false;
    std::function<PrefillGroupArithmetic(std::uint64_t, std::uint64_t)> prompt_group_arithmetic_;
    bool sliced_prefill_group_ = false;
    bool packed_group_projections_ = false;
    bool calibrated_decode_;            // calibrated decode-only image bound (BF16 prefill rows, compact decode rows)
    bool decode_only_weight_routes_ = false;
    bool fixed_decode_weight_image_ = false;
#if defined(__HIPCC__)
    EagerHead eager_head_;
#endif
    core::ResidentGreedy greedy_;
    std::optional<core::ResidentGreedyTop2> greedy_top2_;
    CohortVerifyWork decode_advance_work_{};
    unsigned long long plain_advance_submitted_ = 0U, plain_advance_used_ = 0U, plain_advance_discarded_ = 0U;
    ResidentAsyncDecode async_decode_;
    std::vector<ResidentAsyncDecode::Row> async_rows_;
    std::function<void()> decode_advance_replay_;
#if defined(__HIPCC__)
    std::vector<HipSplitDecodePass> hip_split_decode_passes_;
    std::unique_ptr<device::native::Buffer<exec::StepBlock>> hip_split_decode_blocks_;
#endif
    std::optional<core::CohortGreedyPrefix> mixed_greedy_prefix_;
    std::optional<device::native::Buffer<float>> verify_logits_;
    std::optional<core::ResidentGreedy> verify_greedy_;
    // Verify rows lever (set_verify_rows): effective state and slot 0's convolution tape.
    bool verify_rows_{false};
    std::optional<device::native::Buffer<float>> conv_tape_;
    // Served verify windows (set_slot_windows) and the convolution tapes of slots 1.. (slot 0 binds conv_tape_).
    bool slot_windows_{false};
    std::optional<std::uint32_t> staged_window_;  // the slot holding the one staged served window
    unsigned staged_window_score_rows_ = 0U;
    bool device_cdf_rows_ = Backend::kBackendHip;
    bool device_cdf_windows_ = false;
    bool device_rejection_windows_ = false;
    bool batch_sample_rows_declined_ = false;
    DeviceWindowSampler<resident_detail::NativeSampler> window_sampler_;
    std::optional<device::native::Buffer<float>> mixed_window_scores_;
    std::uint32_t mixed_window_score_rows_ = 0U;
    bool retained_mixed_scores_ = false;
    struct MixedScoreWindow {
        session::SlotRows lane;
        unsigned offset;
    };
    std::vector<MixedScoreWindow> mixed_score_windows_;
    std::unique_ptr<resident_detail::NativeSampler> token_sampler_;
    std::vector<float> sampling_host_;

    [[nodiscard]] static DeviceSampleRow device_score(const float* logits, std::uint64_t position) {
        return {{{}, reinterpret_cast<std::uintptr_t>(logits),
                 std::uint64_t{Model::output_vocabulary} * sizeof(float), 0U}, position};
    }

    [[nodiscard]] const float* window_score_address(std::uint32_t slot, std::uint32_t row) {
        for (const auto& window : mixed_score_windows_) {
            if (window.lane.slot == slot && row < window.lane.rows) {
                materialize_scores();
                const auto packed_row = window.offset + row;
                if (packed_row >= last_logit_rows_)
                    throw std::logic_error("resident decoder: no packed scores for that verify row");
                return active_slot_scores() + ::strix::head::logit_row_offset(packed_row, kLogitPitch);
            }
        }
        if (staged_window_ != slot || row >= staged_window_score_rows_)
            throw std::logic_error("resident decoder: no scores for that verify row");
        return verify_logits_->data() + ::strix::head::logit_row_offset(row, kLogitPitch);
    }

    void read_score_row(const float* logits, std::span<float> output) {
        reserve_staged_logits(Model::output_vocabulary);
        device::native::copy(staged_logits_.get(), logits, output.size_bytes(), device::native::device_to_host, stream_.get());
        device::native::synchronize(stream_.get());
        std::ranges::copy(std::span(staged_logits_.get(), output.size()), output.begin());
    }

    std::uint32_t sample_score_row(const float* logits, TokenSampler& sampler, std::uint64_t position, bool cdf) {
        if (cdf && device_token_sampling_enabled(sampler.policy())) {
            if (!token_sampler_)
                token_sampler_ = std::make_unique<resident_detail::NativeSampler>(Model::output_vocabulary, 1U);
            const auto score = device_score(logits, position);
            const auto decision = token_sampler_->decide(sampler, std::span(&score, 1U), stream_.get()).front();
            sampler.count(decision);
            return decision.token;
        }
        if (resident_device_single_support(sampler.policy())) {
            greedy_.enqueue_rows(std::span(logits, Model::output_vocabulary), 1U, kLogitPitch, stream_.get());
            device::native::synchronize(stream_.get());
            return count_single_support(sampler, position, 0U);
        }
        sampling_host_.resize(Model::output_vocabulary);
        read_score_row(logits, sampling_host_);
        return sampler.decide(sampling_host_, position, nullptr).token;
    }
    std::uint32_t count_single_support(TokenSampler& sampler, std::uint64_t position, std::size_t reply_row) {
        const auto token = checked_token(greedy_, reply_row);
        (void)sampler.uniforms(position, false);
        sampler.count(TokenDecision{token});
        return token;
    }

    void sample_single_support_rows(std::span<CohortSample> samples) {
        const auto capacity = std::max(decode_rows_, mixed_verify_rows_);
        while (!samples.empty()) {
            auto& first = samples.front();
            if (!resident_device_single_support(first.sampler->policy())) {
                first.token = sample_slot_row(first.lane, *first.sampler, first.position);
                samples = samples.subspan(1U);
                continue;
            }

            // A pitched contiguous run can share the native argmax without
            // gathering or moving vocabulary-sized rows.
            std::uint32_t count = 1U;
            const auto limit = std::min<std::size_t>(samples.size(), capacity);
            while (count < limit && samples[count].lane == first.lane + count &&
                   resident_device_single_support(samples[count].sampler->policy()))
                ++count;
            const auto* logits = active_slot_scores() + ::strix::head::logit_row_offset(first.lane, kLogitPitch);
            const auto elements = ::strix::head::logit_rows_elements(count, Model::output_vocabulary, kLogitPitch);
            greedy_.enqueue_rows(std::span(logits, elements), count, kLogitPitch, stream_.get());
            device::native::synchronize(stream_.get());
            for (std::uint32_t row = 0U; row < count; ++row) {
                auto& sample = samples[row];
                sample.token = count_single_support(*sample.sampler, sample.position, row);
            }
            samples = samples.subspan(count);
        }
    }

    // Eager serving keeps the original packed tape. Lazy lanes need their
    // own owners so a grow never moves an already published tape address.
    std::unique_ptr<device::native::Buffer<float>> eager_slot_tapes_;
    std::vector<std::unique_ptr<device::native::Buffer<float>>> slot_tapes_;
    void bind_eager_slot_tapes();

    [[nodiscard]] std::uint64_t slot_tape_elements() const {
        // Model::serve_slot_tapes reads its setting only for served windows, as before.
        const ServedSlotTapes in{slot_windows_, slot_windows_ && Model::serve_slot_tapes(), verify_rows_,
            verify_limit_ > kMaxVerifyRows, wide_verify_.rows != 0U, tape_rows_, max_verify_rows(),
            !Backend::kBackendHip};
        return served_slot_tapes(in) ? std::uint64_t{max_verify_rows()} * layout_.convolution_row_elements() : 0U;
    }

    // Head inputs and pitched score rows of the last pick that skipped its scores (materialize_scores).
    struct PendingScores {
        const float* input = nullptr;
        unsigned rows = 0U;
        float* scores = nullptr;
    } pending_scores_;
    std::optional<Screen> screen_;
#if defined(__HIPCC__)
    // Rescore of the decode-only low-bit head's score rows (set at construction; empty: the scores stay as computed).
    std::optional<core::hip_screened_head::ResidentRescore> rescore_;
    std::optional<HeadOverlay> head_overlay_;  // bind_head_overlay
    void rescore_head_scores(const float* input, unsigned rows, float* scores, unsigned pitch) {
        if (rescore_) backend_.check(rescore_->enqueue(input, rows, Model::hidden_width, scores, pitch, stream_.get()));
    }
#endif
    DraftBindings draft_bindings_{};  // bind_draft
    PlainRowRoute plain_row_;  // set_plain_row_route: the speculator's one-row steps (empty: this decoder's decode)
    unsigned cohort_tap_rows_ = 0U;
    unsigned cohort_draft_slots_ = 0U;
    std::uint64_t cohort_drafter_bytes_ = 0U;
    std::vector<std::unique_ptr<device::native::Buffer<std::uint16_t>>> slot_draft_taps_;
    std::vector<std::uint64_t> slot_sequences_;

    [[nodiscard]] std::span<std::uint16_t> bound_draft_taps(const AppendState* state) {
        if (state == slots_.front()->active_state()) return draft_taps_.span();
        for (std::size_t slot = 1U; slot <= slot_draft_taps_.size(); ++slot) {
            auto* owner = slots_.get_if(slot);
            if (owner && slot_draft_taps_[slot - 1U] && state == owner->active_state())
                return slot_draft_taps_[slot - 1U]->span();
        }
        return {};
    }
    [[nodiscard]] std::span<std::uint16_t> group_draft_taps(unsigned slot) {
        if (slot >= cohort_draft_slots_) return {};
        if (slot == 0U) return draft_taps_.span();
        const auto& taps = slot_draft_taps_.at(slot - 1U);
        return taps ? taps->span() : std::span<std::uint16_t>{};
    }
    [[nodiscard]] std::span<const std::uint16_t> cohort_committed_taps(unsigned slot, unsigned position) {
        if (!cohort_draft_ready(slot, position)) return {};
        return group_draft_taps(slot).first(TapPlan::elements(position));
    }
    [[nodiscard]] std::uint64_t cohort_tap_sequence(unsigned slot) const {
        return slot == 0U ? slot0_sequence_ : slot_sequences_.at(slot);
    }

    bool slot0_taps_stale_{false};  // a slot-0 row ran in a grouped forward (no tap store) since the slot's reset
    std::uint64_t slot0_sequence_{0};  // reset_slot(0) calls (slot0_sequence)
    void stage_cohort_group(unsigned slot, AppendState& state, ::strix::session::KvAppendChunk chunk) {
        // A lagged window keeps its own checkpoints: the head's are live until the head commits.
        auto& histories = stage_lag_ ? mixed_lag_history_ : mixed_history_;
        auto& kvs = stage_lag_ ? mixed_lag_kv_ : mixed_kv_;
        if (histories.size() < slot_capacity_) {
            histories.resize(slot_capacity_);
            kvs.resize(slot_capacity_);
        }
        auto& history = histories.at(slot);
        auto& kv = kvs.at(slot);
        if (!history)
            history = std::make_unique<device::native::Buffer<float>>(session::cache_buffer_elements<float>(layout_.convolution_elements()));
        if (!kv) kv = std::make_unique<device::native::Buffer<std::uint16_t>>(Model::kv_checkpoint_elements());
        staged_groups_.push_back({&state, chunk, history->span(), kv->span(), stage_lag_});
    }

    [[nodiscard]] const float* active_slot_scores() const {
        if (retained_mixed_scores_) return mixed_window_scores_->data();
#if !defined(__HIPCC__)
        if (split_score_rows_ != 0U && split_score_rows_ == last_logit_rows_) return split_scores_.data();
#endif
        return logits_.data();
    }

    void mixed_pass(std::span<const ::strix::session::SlotRows> lanes, std::span<const std::uint32_t> ids,
                    std::span<std::uint32_t> top, [[maybe_unused]] bool reads_scores,
                    std::span<const std::span<const std::uint32_t>> stops, std::span<std::uint32_t> keep,
                    std::span<float> retained_scores, bool whole_round,
                    std::span<std::uint32_t> usable, std::span<std::uint32_t> accepted);

    [[nodiscard]] std::uint32_t mixed_program_width(std::span<const ::strix::session::SlotRows> lanes, unsigned rows,
                                                    [[maybe_unused]] ResidentAppendKind kind,
                                                    bool resident = false) const {
        if (cohort_window_program_declined_ || !mixed_graphs_enabled_ || !backend_.programs().cohort_step_graphs() ||
            !cohort_policy_.enabled || lanes.size() < 2U || slot_directory_.span().empty() || !kv_windows_supported()) return 0U;
        if (cheap_mixed_verify_) return serve::forward_graph_width(rows, mixed_verify_rows_, false);
        if (live_cohort_tiles_.enabled) {
            const auto admitted = cohort_policy_.decode_width(rows, mixed_verify_rows_);
            return live_cohort_tiles_.program_rows(rows, mixed_verify_rows_, admitted,
                                                  cohort_policy_.widths == exec::CohortWidthMode::classes);
        }
        if (cohort_policy_.widths != exec::CohortWidthMode::exact) {
            auto capacity = mixed_verify_rows_;
#if !defined(__HIPCC__)
            capacity = serve::mixed_graph_capacity(kind == ResidentAppendKind::verify, capacity, kMaxVerifyRows,
                                                   wide_mixed_graphs_);
#endif
            if (serve::dense_verify_buckets_enabled()) {
                const auto padded = serve::padded_verify_width(rows, capacity);
#if !defined(__HIPCC__)
                // A wide verify pass keeps its ladder rung (48..512): one graph per rung instead of one capture per
                // live row count (102 captures and 1-1.6 s cycles at C64, t60-r1 R1ON.err). The caller keeps the
                // rung only inside the live rows' arithmetic band (dense_policy_.graph_width).
                if (kind == ResidentAppendKind::verify && rows > kMaxVerifyRows && wide_mixed_graphs_)
                    return padded;
#endif
                return cohort_policy_.limit_padding(rows, padded);
            }

            static const bool pad_depth = serve::dynamic_draft_depth_enabled();
            if (!resident && pad_depth) {
                const auto worst_case = serve::cohort_verify_rows(static_cast<std::uint32_t>(lanes.size()),
                                                                 max_slot_window(), capacity);
                const auto width = exec::CohortProgramPolicy::class_width(std::max(rows, worst_case), capacity);
                if (width != 0U) return cohort_policy_.limit_padding(rows, width);
            }
        }
        const auto width = cohort_policy_.decode_width(rows, mixed_verify_rows_);
#if !defined(__HIPCC__)
        if (width > kMaxVerifyRows && kind == ResidentAppendKind::verify && !wide_mixed_graphs_)
            return rows;
#endif
        return width;
    }

    template <class Forward>
    bool mixed_program(std::span<const ::strix::session::SlotRows> lanes, std::uint32_t width, ResidentAppendKind kind,
                       Forward& forward, exec::CohortTableGraphs& graphs, bool store_taps) {
        const auto taped = describe_mixed_windows(lanes);
        cohort_table_.resize(width);
        const auto table = exec::fill_cohort_window_table(cohort_table_, mixed_windows_, pass_ids_,
            static_cast<std::uint32_t>(slots_.size()), cohort_context_);
        backend_.prepare_route(width, kind, 0U, static_cast<unsigned>(pass_ids_.size()));
        const auto attention_requests = backend_.programs().attention_request_shape(mixed_windows_);
        // STRIX_SPEC_LAGGED_COMMIT device-planned lagged round: the program first rewrites its rows from the drafter's
        // ring (serve::ApplyDraftRingRows over the uploaded table). Off: the key and the program are the incumbent's.
        const auto ring = stage_lag_ && lag_ring_device_ && speculative_round_draft_
            ? speculative_round_draft_->device_draft_ring() : std::nullopt;
        const exec::CohortProgramKey key{.width = width, .step = exec::CohortStepClass::mixed,
            .epilogue = exec::CohortEpilogue::scores,
            .layout = (static_cast<std::uint64_t>(kind) * 2U + unsigned{taped < lanes.size()}) |
                      (static_cast<std::uint64_t>(!store_taps) << 32U) |
                      (static_cast<std::uint64_t>(ring.has_value()) << 33U),
            .format = static_cast<std::uint64_t>(backend_.compact_weight_format()),
            .attention_shape = attention_requests.graph_key()};
        const auto program = [&] {
            if (ring) lag_ring_rows_[0]->enqueue(graphs.block(), width, *ring, stream_.get());
            run_mixed_program(forward, width, kind, 0U, graphs.block());
        };
        const auto bind = [&] {
            auto view = cohort_lanes(lanes.front().slot, width, graphs.block());
            view.attention_requests = attention_requests;
            if (taped < lanes.size()) {
                view.tape_group = taped;
                view.tape_base = reinterpret_cast<std::uintptr_t>(groups_[taped].state->convolution_tape_data());
            }
            return view;
        };
        const bool launched = backend_.programs().try_bound_cohort_graph(graphs, true, table, bind, program, key);
        lag_ring_applied_ = launched && ring.has_value();
        return launched;
    }

    std::uint64_t mixed_graphed_ = 0;

    std::size_t describe_mixed_windows(std::span<const ::strix::session::SlotRows> lanes) {
        mixed_windows_.clear();
        std::size_t taped = lanes.size();
        bool refresh_directory = false;
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto& state = *groups_[i].state;
            // The directory must name the tape this lane records into (tapes are rebound when slots are added).
            const auto* tape = state.convolution_tape_data();
            const auto& entry = slot_directory_host_.at(std::size_t{kResidentLaneTape} * slot_capacity_ + lanes[i].slot);
            const bool records = state.taping_rows() != 0U;
            if (records) {
                refresh_directory |= !tape || entry.base != reinterpret_cast<std::uint64_t>(tape);
                taped = std::min(taped, i);
            }
            mixed_windows_.push_back({lanes[i].slot, groups_[i].chunk.first_position, lanes[i].rows, records});
        }
        if (refresh_directory) publish_slot_directory();
        return taped;
    }

    [[nodiscard]] bool admits_speculative_target_graph() const {
        return backend_.programs().admits_speculative_round() && !slot_directory_.span().empty() &&
               backend_.programs().cohort_step_graphs() && cohort_policy_.enabled && replayable_kv();
    }

    [[nodiscard]] bool admits_speculative_round() const {
        return prefers_device_greedy_prefix() && admits_speculative_target_graph();
    }

    [[nodiscard]] bool chained_speculative_round_enabled() const {
        return (live_cohort_tiles_.chained_spec_round || wide_verify_plan().rows != 0U) &&
            !resident_round_launch_failed_ && !speculative_round_allocation_failed_ && admits_speculative_round();
    }

    [[nodiscard]] bool stages_speculative_bucket() const {
        // Preserve the incumbent split route. The HIP full-step program can
        // also use the paged lane directory, which supplies the per-slot KV
        // page table. Quantized codes and scales are offsets within each page.
        return speculative_bucket_graph_enabled() && !layout_.paged() && layout_.kv_form() == kv::Form::bf16 &&
               layout_.host_kv_elements_per_plane() == 0U;
    }

    template <class Forward>
    void run_mixed_program(Forward& forward, unsigned width, ResidentAppendKind kind, unsigned cohort_width,
                           const exec::CohortTableRow* table, bool wide = false) {
        padded_groups_.assign(groups_.begin(), groups_.end());
        for (auto rows = static_cast<std::uint32_t>(pass_ids_.size()); rows < width; ++rows)
            padded_groups_.push_back({groups_.front().state, {groups_.front().chunk.first_position, 1U}});
        const auto elements = std::size_t{width} * Model::hidden_width;
        const auto embeddings = embeddings_.span().first(elements);
        forward.run_batch(padded_groups_, width, embeddings, hidden_.span().first(elements), [&] {
#if defined(__HIPCC__)
            (void)table;
            (void)wide;
            embed(pass_ids_, embeddings, width, kind, cohort_width);
#else
            embed_lanes(embeddings, width, kind, nullptr, table, cohort_width,
                        wide ? width : static_cast<unsigned>(pass_ids_.size()));
#endif
        });
    }

    bool prepare_speculative_histories(std::span<const ::strix::session::SlotRows> lanes, bool wide, bool slot_free);
    bool bind_round_history(unsigned slot, const AppendState& state, std::span<const float> checkpoint);
    bool enqueue_mixed_history_repair(std::span<const typename AppendState::StagedPrefix> prefixes);

    template <class Forward, class Output>
    serve::SpeculativeRoundGraph::Submission submit_speculative_round(
        std::span<const ::strix::session::SlotRows> lanes, std::span<const std::uint32_t> ids,
        unsigned width, ResidentAppendKind kind, unsigned cohort_width, bool screened, bool wide, bool band_pick,
        std::uint64_t draft_key, bool repair_tapes, bool resident, const ResidentRoundInputs& sampled_inputs,
        [[maybe_unused]] const float* score_data, Forward&& forward, Output&& output) {
        if (width > exec::kCohortTableMaxRows) return {};
        backend_.prepare_route(width, kind, cohort_width, wide ? width : static_cast<unsigned>(ids.size()));
        const auto taped = describe_mixed_windows(lanes);
        const bool records = taped < lanes.size();
        speculative_round_table_.resize(width);
        const auto submission = exec::fill_cohort_window_table(speculative_round_table_, mixed_windows_, ids,
            static_cast<unsigned>(slots_.size()), cohort_context_);
        auto attention_requests = backend_.programs().attention_request_shape(mixed_windows_);
        const auto rows = static_cast<unsigned>(ids.size());
        const auto active_lanes = static_cast<unsigned>(lanes.size());
        const auto launch_lanes = wide ? width / WideVerifyPlan::lane_rows : active_lanes;
        // Wide uses the fixed row-split plan. The table still defines every
        // actual query window and visible KV use during replay.
        if (wide) attention_requests = {};
        const auto tape_base = records ? reinterpret_cast<std::uintptr_t>(groups_[taped].state->convolution_tape_data()) : 0U;
        const auto enqueue_target = [&](const exec::CohortTableRow* table) {
            auto lane_view = cohort_lanes(lanes.front().slot, width, table);
            lane_view.attention_requests = attention_requests;
            if (records) {
                lane_view.tape_group = taped;
                lane_view.tape_base = tape_base;
            }
            backend_.programs().with_speculative_round_lanes(lane_view, [&] { forward(table); });
        };
        auto* const tail = draft_key != 0U ? speculative_round_draft_ : nullptr;
        const bool native_reply = speculative_round_graph_->native_reply();
        const bool sampled = sampled_inputs.picks != nullptr;
        // STRIX_STEP_FAMILY_TIMER (a static load when off): other = verify inputs and target embedding up to the first
        // layer stamp (closes `setup`), sampler = acceptance (greedy prefix, histories, reply, frontier advance),
        // drafter = the successor draft.
        const auto enqueue_inputs = [&](auto* table) {
            serve::step_family(serve::StepFamily::other, stream_.get());
            if (resident)
                speculative_round_graph_->enqueue_resident_inputs(sampled ? sampled_inputs : tail->resident_inputs(),
                                                                 table, *mixed_greedy_prefix_, launch_lanes);
        };
        const auto enqueue_reply = [&](bool capturing) {
            if (sampled) sampled_input_reply_->enqueue(speculative_round_graph_->device_table(), rows, stream_.get());
            else if (tail) tail->enqueue(*mixed_greedy_prefix_, greedy_, resident);
            speculative_round_graph_->enqueue_reply(backend_.resident_verify_flags(), capturing, greedy_.device_picks(), rows);
        };
        const auto enqueue_draft = [&](bool capturing) {
            if (!tail || sampled) return;
            serve::step_family(serve::StepFamily::drafter, stream_.get());
            tail->enqueue_draft(capturing, resident);
            if (resident) speculative_round_graph_->prepare_next_inputs(tail->resident_inputs());
        };
        const auto epilogue = screened ? exec::CohortEpilogue::picks : exec::CohortEpilogue::scores;
        const auto format = (static_cast<std::uint64_t>(sampled) << 3U) |
                            (static_cast<std::uint64_t>(resident) << 2U) |
                            static_cast<std::uint64_t>(backend_.compact_weight_format());
        const exec::CohortProgramKey key{.width = width, .step = exec::CohortStepClass::mixed,
            .epilogue = epilogue,
            .layout = (static_cast<std::uint64_t>(lanes.size()) << 32U) | taped,
            // A slot-free chained round stages its history views per launch: no slot epoch in its key, but a
            // reserved epoch value so it never shares a key with a round that repairs nothing (epoch 0).
            .format = ((repair_tapes ? (speculative_round_slot_free_ ? kSlotFreeHistoryEpoch
                                                                    : speculative_round_history_epoch_) : 0U) << 4U) |
                      format,
            .profile = (static_cast<std::uint64_t>(band_pick) << 63U) |
                       (static_cast<std::uint64_t>(backend_.lowbit_arithmetic()) << 40U) |
                       (static_cast<std::uint64_t>(kind) << 32U) |
                       (static_cast<std::uint64_t>(ids.size()) << 16U) | cohort_width,
            .arena_epoch = draft_key, .capture_output = true, .attention_shape = attention_requests.graph_key()};
        const auto tape_rows = records ? groups_[taped].state->convolution_tape_rows() : 0U;
        const serve::SpeculativeForwardBinding binding{
            resident_draft_identity(), static_cast<unsigned>(kind), cohort_width, tape_rows,
            attention_requests.graph_key(), band_pick};
        // The chained reply stages and repairs its own histories.
        const bool stage_histories = wide || stages_speculative_bucket() || speculative_round_slot_free_;
        const auto stage_chain_history = [&] {
            std::size_t history_work = 0U;
            if (repair_tapes && stage_histories) {
                speculative_round_graph_->stage_history(speculative_round_history_views_, launch_lanes);
                for (const auto& history : speculative_round_history_views_)
                    history_work = std::max(history_work, history.elements());
            }
            return history_work;
        };
        const auto repair_history = [&](std::size_t history_work) {
            if (!repair_tapes) return;
            if (stage_histories) {
                speculative_round_graph_->enqueue_history(*mixed_greedy_prefix_, launch_lanes, history_work);
            } else {
                for (unsigned i = 0U; i < lanes.size(); ++i)
                    speculative_round_histories_[lanes[i].slot].plan->enqueue(i, *mixed_greedy_prefix_, stream_.get());
            }
        };
        // The chained round writes two successor words per lane: it needs the
        // chained reply storage, not only a native reply.
        const bool chained_reply = speculative_round_graph_->chained_reply();
        if (tail && resident && !sampled && chained_reply && repair_tapes && chained_speculative_round_enabled() &&
            tail->resident_inputs().next_lanes != 0U) {
            using Phase = SpeculativeRoundGraph::Phase;
            const auto history_work = stage_chain_history();
            const auto round = [&](auto* table, bool capturing) {
                    const auto mark = [&](Phase phase) { speculative_round_graph_->mark_phase(phase, capturing); };
                    mark(Phase::verify_begin);
                    enqueue_inputs(table);
                    enqueue_target(table);
                    output(table, true, false, wide);
                    mark(Phase::accept_begin);
                    serve::step_family(serve::StepFamily::sampler, stream_.get());
                    mixed_greedy_prefix_->enqueue(launch_lanes, greedy_, stream_.get(), table);
                    repair_history(history_work);
                    speculative_round_graph_->enqueue_reply(backend_.resident_verify_flags(), capturing,
                        greedy_.device_picks(), wide ? width : rows, &*mixed_greedy_prefix_, launch_lanes, wide);
                    mark(Phase::successor_begin);
                    tail->enqueue(*mixed_greedy_prefix_, greedy_, true);
                    // The lookahead has latched the prefix metadata. Let the
                    // copy stream return this reply while the successor drafts.
                    const bool timed = speculative_round_graph_->times_phases();
                    if (!timed) speculative_round_graph_->signal_reply(capturing);
                    enqueue_draft(capturing);
                    mark(Phase::successor_end);
                    if (timed) speculative_round_graph_->signal_reply(capturing);
            };
            if (wide) {
                if (!is_indirect_draft_shape(draft_key) || tail->resident_inputs().next_lanes != launch_lanes)
                    throw std::logic_error("invalid padded speculative draft binding");
                // Only an already enabled controller extends to the wide
                // panels, and only while recording or executing this round.
                const bool panels = width > kCudaControllerMaxRows &&
                    dense_policy_.cuda_controller == ResidentCudaControllerBand::all;
                struct RestoreDense {
                    Backend& backend;
                    const ResidentDensePolicy& policy;
                    bool bound;
                    ~RestoreDense() { if (bound) backend.bind_dense_policy(policy); }
                } restore{backend_, dense_policy_, panels};
                if (panels) {
                    auto policy = dense_policy_;
                    policy.cuda_controller = ResidentCudaControllerBand::verify_to512;
                    backend_.bind_dense_policy(policy);
                }
                auto submitted = speculative_round_graph_->submit_wide(submission.rows, {width, binding.arithmetic, tape_rows, band_pick}, round);
                // One engaged receipt per bucket: the padded chained round ran (missing=none).
                const auto bucket_bit = std::uint64_t{1} << (static_cast<unsigned>(std::bit_width(width)) & 63U);
                if (submitted.launched && (wide_round_engaged_ & bucket_bit) == 0U) {
                    wide_round_engaged_ |= bucket_bit;
                    std::fprintf(stderr, "strix-wide-verify-round/v1 model=%s bucket=%u lanes=%u missing=none engaged=1 "
                                 "native_reply=%d chained_storage=%d tape_staging=%d\n", Model::model_id, width,
                                 active_lanes, native_reply ? 1 : 0, chained_reply ? 1 : 0, repair_tapes ? 1 : 0);
                }
                return submitted;
            }
            const auto submitted = speculative_round_graph_->submit(submission.rows, key, true, rows, round,
                SpeculativeRoundGraph::ChainedReply{active_lanes, binding});
            if (submitted.launched && layout_.kv_form() != kv::Form::bf16 && spec::round_receipt_enabled()) {
                const auto form = kv::name(layout_.kv_form());
                std::fprintf(stderr, "strix-quantized-kv-chain/v1 form=%.*s lanes=%u submitted=1\n",
                             static_cast<int>(form.size()), form.data(), active_lanes);
            }
            return submitted;
        }
        if (wide) {
            const WideRoundInputs inputs{tail != nullptr, resident, !sampled, chained_reply, repair_tapes,
                admits_speculative_round(), !resident_round_launch_failed_, !speculative_round_allocation_failed_,
                live_cohort_tiles_.chained_spec_round || wide_verify_.rows != 0U,
                tail != nullptr && tail->resident_inputs().next_lanes != 0U};
            wide_round_missing_ = wide_round_missing(inputs);
            if (wide_round_missing_ != wide_round_reported_) {
                wide_round_reported_ = wide_round_missing_;
                std::fprintf(stderr, "strix-wide-verify-round/v1 model=%s bucket=%u lanes=%u missing=%s native_reply=%d "
                             "chained_storage=%d tape_staging=%d\n", Model::model_id, width, active_lanes,
                             wide_round_missing_ ? wide_round_missing_ : "none", native_reply ? 1 : 0,
                             chained_reply ? 1 : 0, repair_tapes ? 1 : 0);
            }
            decline_wide_verify("padded chained reply or tape staging unavailable");
            return {};
        }
        // The provisional target owns its own device table. The epilogue
        // reads the current lane geometry after that target has been queued.
        bool submit_preview = false;
        if (resident && repair_tapes && native_reply &&
            tail->resident_inputs().next_lanes == lanes.size() && reserve_mixed_preview(lanes)) {
            submit_preview = mixed_preview_->record(width, binding, mixed_greedy_prefix_->host_batch(),
                [&] { enqueue_target(mixed_preview_->table()); });
        }
        const auto finish_preview = [&](serve::SpeculativeRoundGraph::Submission submitted) {
            if (submitted.launched && submit_preview) {
                mixed_preview_->submit(speculative_round_graph_->device_table(), mixed_greedy_prefix_->device_keeps(),
                                       speculative_round_graph_->prepared_tokens(), greedy_.device_picks(false), rows, [&] {
                    output(nullptr, true, false);
                    mixed_preview_->enqueue_reply(greedy_.device_picks(), backend_.resident_verify_flags(), rows, lanes.size());
                });
                ++mixed_preview_submitted_;
            }
            return submitted;
        };
        const bool staged_bucket = stages_speculative_bucket();
#if defined(__HIPCC__)
        const bool history_ready = !repair_tapes || speculative_round_history_views_.size() == lanes.size();
        const bool try_full_step = hip_full_step_graph_enabled() && history_ready;
        if (hip_full_step_graph_enabled() && !history_ready)
            mixed_full_step_receipt_.decline("speculative", exec::FullStepDecline::history_staging_unavailable, width);
#else
        constexpr bool try_full_step = false;
#endif
        std::size_t history_work = 0U;
        const bool slot_free = speculative_round_slot_free_ && !staged_bucket;
        if (repair_tapes && (staged_bucket || try_full_step || slot_free))
            for (const auto& history : speculative_round_history_views_)
                history_work = std::max(history_work, history.elements());
        const auto stage_history = [&] {
            if (repair_tapes) speculative_round_graph_->stage_history(speculative_round_history_views_);
        };
        const auto finish = [&](const auto* table, bool capturing, bool staged_history) {
            output(resident ? table : nullptr, native_reply);
            serve::step_family(serve::StepFamily::sampler, stream_.get());
            if (repair_tapes) {
                if (staged_history) {
                    speculative_round_graph_->enqueue_history(*mixed_greedy_prefix_, lanes.size(), history_work);
                } else {
                    for (unsigned i = 0U; i < lanes.size(); ++i)
                        speculative_round_histories_[lanes[i].slot].plan->enqueue(i, *mixed_greedy_prefix_, stream_.get());
                }
            }
            enqueue_reply(capturing);
        };
        const auto dispatch = [&](auto* table, bool capturing, bool staged_history) {
            enqueue_inputs(table);
            enqueue_target(table);
            finish(table, capturing, staged_history);
            enqueue_draft(capturing);
        };
#if defined(__HIPCC__)
        if (try_full_step) {
            auto inputs = resident && !sampled ? tail->resident_inputs() : sampled_inputs;
            inputs.reuses_prepared = false;  // the take table selects prepared proposals at replay time
            auto continuation = key;
            continuation.format = format;  // the history directory is staged for every launch
            if (sampled) continuation.epilogue = exec::CohortEpilogue::sampled;
            const serve::SpeculativeFullStepBinding full_binding{
                binding, continuation, inputs, screened ? nullptr : score_data, history_work, repair_tapes};
            const auto submitted = speculative_round_graph_->submit_full_step(submission.rows, rows, full_binding, stage_history,
                [&](auto* table, bool capturing) { dispatch(table, capturing, true); });
            if (submitted.launched) return finish_preview(submitted);
        }
#endif
        // A host-fed round only uses this owner for full-step capture. Its
        // incumbent fallback is the ordinary target program and head.
        if (!tail) return {};
        if (staged_bucket) {
            stage_history();
            std::optional<exec::CohortProgramKey> continuation_binding;
            if (!sampled) {
                continuation_binding = exec::CohortProgramKey{.width = width, .step = exec::CohortStepClass::mixed,
                    .epilogue = epilogue, .layout = (static_cast<std::uint64_t>(lanes.size()) << 32U) | cohort_width,
                    .format = (resident_draft_identity() << 8U) | (static_cast<std::uint64_t>(resident) << 4U) |
                              static_cast<std::uint64_t>(kind),
                    .profile = (static_cast<std::uint64_t>(rows) << 32U) | history_work,
                    .arena_epoch = draft_key, .capture_output = true};
            }
            return finish_preview(speculative_round_graph_->submit_bucket(submission.rows, binding, rows,
                continuation_binding, enqueue_inputs, enqueue_target,
                [&](const auto* table, bool capturing) { finish(table, capturing, true); }, enqueue_draft));
        }
        // A slot-free chained round stages its history views before the launch (one program per lane count).
        if (slot_free) stage_history();
        return finish_preview(speculative_round_graph_->submit(submission.rows, key, resident, rows,
            [&](auto* table, bool capturing) { dispatch(table, capturing, slot_free); }));
    }

    [[nodiscard]] bool reserve_mixed_preview(std::span<const ::strix::session::SlotRows> lanes) {
        if (!preview_kv_is_preallocated() || mixed_preview_unavailable_) return false;
        mixed_preview_rows_.clear();
        for (const auto& lane : lanes) {
            auto& owner = *slots_[lane.slot];
            auto& state = owner.state();
            const auto position = state.committed();
            if (position >= cohort_context_ || lane.rows > (cohort_context_ - position) / 2U) return false;
            const session::KvAppendChunk furthest{position + lane.rows, lane.rows};
            for (const auto visit : SessionPlan::visits())
                if (session::overwrites_committed_row(layout_.visit(visit), furthest)) return false;
            mixed_preview_rows_.push_back({lane.slot, position, lane.rows, 0U, owner.history()});
        }
        try {
            if (!mixed_preview_)
                mixed_preview_ = std::make_unique<SpeculativeTargetPreview>(stream_.get(), max_mixed_rows());
            return mixed_preview_->reserve(mixed_preview_rows_);
        } catch (const std::exception&) {
            mixed_preview_unavailable_ = true;
            return false;
        }
    }

    void discard_mixed_preview() {
        if (!mixed_preview_ || !mixed_preview_->pending()) return;
        try {
            mixed_preview_->discard();
        } catch (...) {
            for (const auto& row : mixed_preview_->rows())
                if (auto* state = slots_[row.slot]->active_state()) state->poison();
            throw;
        }
    }

    bool consume_mixed_preview(std::span<const ::strix::session::SlotRows> lanes, std::span<const unsigned> ids,
                               std::span<unsigned> picks, std::span<const std::span<const unsigned>> stops,
                               std::span<unsigned> keep, std::span<unsigned> usable, std::span<unsigned> accepted) {
        const auto expected = mixed_preview_->rows();
        if (expected.size() != lanes.size() || !speculative_round_draft_->resident_inputs().reuses_prepared ||
            !mixed_preview_->matches_stops(stops)) return false;
        std::size_t base = 0U;
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto& row = expected[i];
            if (lanes[i].slot != row.slot || lanes[i].rows != row.width || ids[base] != row.anchor ||
                slots_[row.slot]->state().committed() != row.position) return false;
            base += row.width;
        }
        if (!mixed_preview_->read(picks, keep, usable)) return false;
        for (const auto pick : picks)
            if (pick >= Model::output_vocabulary) return false;
        // Prevalidate the lane leases and checkpoints before publishing the group.
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto& row = expected[i];
            auto& state = slots_[row.slot]->state();
            const session::KvAppendChunk chunk{row.position, row.width};
            state.require_append(chunk);
            if (!state.admits_resident_tape(chunk, mixed_preview_->checkpoint(i), {})) return false;
        }
        speculative_round_draft_->finish_resident_inputs(lanes, usable, true);
        base = 0U;
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto& row = expected[i];
            slots_[row.slot]->state().adopt_resident_tape({row.position, row.width}, mixed_preview_->checkpoint(i));
            std::ranges::copy(picks.subspan(base, keep[i] - 1U), accepted.begin() + static_cast<std::ptrdiff_t>(base + 1U));
            base += row.width;
        }
        mixed_preview_->publish();
        ++mixed_preview_used_;
        exec::record_advance_use(exec::AdvanceRoute::mixed_verify);
        return true;
    }

    std::vector<exec::CohortWindow> mixed_windows_;
    std::vector<unsigned> prompt_window_slots_;  // mark_prompt_windows: slots staging prompt-window rows
    std::vector<exec::CohortTableRow> speculative_round_table_;
    struct RoundHistoryBinding {
        const float* tape = nullptr;
        const float* checkpoint = nullptr;
        std::unique_ptr<serve::SpeculativeRoundHistory> plan;
    };
    std::vector<RoundHistoryBinding> speculative_round_histories_;
    std::vector<serve::RoundHistoryView> speculative_round_history_views_;
    std::vector<std::uint32_t> speculative_round_history_slots_, speculative_round_keeps_;
    std::uint64_t speculative_round_history_epoch_ = 0U;
    // The speculative round being submitted is a slot-free chained round (SpeculativeRoundDraft::stages_slot_free_round):
    // its history repair is staged through the device view table and its program key names no slot epoch.
    bool speculative_round_slot_free_ = false;
    static constexpr std::uint64_t kSlotFreeHistoryEpoch = ~std::uint64_t{0} >> 5U;
    bool speculative_round_allocation_failed_ = false;
    bool cheap_mixed_verify_ = false;
    bool wide_mixed_graphs_ = false;  // STRIX_SERVE_WIDE_MIXED_GRAPHS read once at bind_mixed_verify_profile
    bool fused_history_repair_ = false;
    bool mixed_history_repair_unavailable_ = false;
    std::optional<serve::SpeculativeRoundHostBuffer<serve::RepairTapedHistory>> mixed_repair_host_;
    std::optional<device::native::Buffer<serve::RepairTapedHistory>> mixed_repair_device_;
    bool resident_round_launch_failed_ = false;
    // First absent sub-condition of the last padded round that fell back,
    // and the last one printed (one receipt line per change).
    const char* wide_round_missing_ = nullptr;
    const char* wide_round_reported_ = nullptr;
    std::vector<serve::FixedRoundLane> shape_lanes_;  // STRIX_SERVE_FIXED_ROUND=shape capture scratch
    std::uint64_t wide_round_engaged_ = 0U;
    bool resident_sampled_launch_failed_ = false;
    std::optional<ResidentSampleInputReply> sampled_input_reply_;
#if defined(__HIPCC__)
    HipFullStepReceipt mixed_full_step_receipt_;
    HipFullStepReceipt decode_full_step_receipt_;
    bool host_fed_full_step_allocation_failed_ = false;
#endif
    std::optional<serve::SpeculativeRoundGraph> speculative_round_graph_;
    std::unique_ptr<SpeculativeTargetPreview> mixed_preview_;
    std::vector<SpeculativeTargetPreview::Row> mixed_preview_rows_;
    bool mixed_preview_unavailable_ = false;
    unsigned long long mixed_preview_submitted_ = 0U, mixed_preview_used_ = 0U;
    serve::SpeculativeRoundDraft* speculative_round_draft_ = nullptr;
    std::uint64_t speculative_round_launches_ = 0U;
#if !defined(__HIPCC__)
    static bool mixed_screened_head_enabled() {
        static const bool on = Model::mixed_screened_head();
        return on;
    }
#endif
    serve::CohortVerifyWork mixed_slot_work_{};
    std::vector<typename AppendState::StagedGroup> staged_groups_;
    std::vector<typename AppendState::StagedPrefix> mixed_prefixes_;
    std::vector<std::unique_ptr<device::native::Buffer<float>>> mixed_history_;
    std::vector<std::unique_ptr<device::native::Buffer<std::uint16_t>>> mixed_kv_;
    // Checkpoints of lagged windows (stage_resident_slot_rows(..., lag)); stage_lag_ marks the lagged stage.
    std::vector<std::unique_ptr<device::native::Buffer<float>>> mixed_lag_history_;
    std::vector<std::unique_ptr<device::native::Buffer<std::uint16_t>>> mixed_lag_kv_;
    bool stage_lag_ = false;
    // STRIX_SPEC_LAGGED_COMMIT: ring-seeded lagged round (lagged_ring_inputs) and the deferred reply of a round.
    bool lag_ring_round_ = false;
    bool defer_reply_ = false;
    std::vector<spec::RoundFrontier> lag_ring_expected_;
    std::vector<std::uint32_t> lag_ring_starts_;
    // Device-planned lagged round (lagged_device_ring_inputs): grants, the apply's inputs and its fallback per lane.
    bool lag_ring_device_ = false;
    bool lag_ring_applied_ = false;
    std::vector<spec::DraftRingGrant> lag_ring_grants_;
    // [0] device-planned mixed round, [1 + reply slot] ring-seeded speculative round.
    static constexpr unsigned kNoLagRingStage = 3U;
    std::array<std::optional<serve::DraftRingRowsStage>, 3U> lag_ring_rows_;
    unsigned lag_ring_stage_ = kNoLagRingStage;
    unsigned lag_ring_parity_ = 0U;
    [[nodiscard]] serve::DraftRingRowsStage* lag_ring_stage() noexcept {
        return lag_ring_stage_ < lag_ring_rows_.size() && lag_ring_rows_[lag_ring_stage_] ? &*lag_ring_rows_[lag_ring_stage_]
                                                                                          : nullptr;
    }
    std::vector<std::uint32_t> lag_ring_fallback_;

    bool stage_lagged_ring_grants(std::span<const ::strix::session::SlotRows> lanes) {
        lag_ring_grants_.clear();
        for (std::size_t i = 0; i < lanes.size(); ++i)
            lag_ring_grants_.push_back(spec::make_draft_ring_grant(cohort_tap_sequence(lanes[i].slot),
                                                                   lag_ring_starts_[i], lanes[i].rows));
        auto& stage = lag_ring_rows_.at(lag_ring_stage_);
        if (!stage) stage.emplace(exec::kCohortTableMaxRows);
        return stage->stage(lanes, lag_ring_grants_);
    }

    // After the device-planned lagged pass read its reply: a lane whose rows the device did not build verified
    // placeholders, so it reports keep = usable = 0 (nothing of its lagged window is committed).
    void resolve_lagged_ring_fallback(std::size_t lanes, std::span<std::uint32_t> keep, std::span<std::uint32_t> usable) {
        auto& stage = *lag_ring_rows_[0];
        if (!std::exchange(lag_ring_applied_, false)) stage.mark_all_fallback();
        const auto fallback = stage.fallback();
        lag_ring_fallback_.assign(fallback.begin(), fallback.end());
        for (std::size_t i = 0; i < lanes && i < lag_ring_fallback_.size(); ++i) {
            if (lag_ring_fallback_[i] == 0U) continue;
            if (i < keep.size()) keep[i] = 0U;
            if (i < usable.size()) usable[i] = 0U;
        }
    }
    struct DeferredReply {
        unsigned slot = 0U;
        std::vector<::strix::session::SlotRows> lanes;
        std::function<void(bool)> tail;
    };
    std::optional<DeferredReply> deferred_reply_;
    std::uint64_t mixed_passes_ = 0, mixed_calls_ = 0, mixed_rows_ = 0, mixed_lanes_ = 0, mixed_screened_ = 0;
    void taps_skip_group(std::span<const unsigned> slots) noexcept {
        if (cohort_tap_rows_ == 0U && !draft_taps_.span().empty() &&
            std::ranges::find(slots, 0U) != slots.end()) slot0_taps_stale_ = true;
    }
    bool window_programs_ = false;
    std::uint64_t window_program_bytes_ = 0U;  // device memory charged by the startup warm-up
    // Lazy slots: the widest row count of the load-time warm-up and the bytes priced for the extra-slot keys that
    // are captured when each slot first grows (bytes per slot-0 capture x planned keys: arithmetic, receipted).
    unsigned window_prewarm_rows_ = 0U;
    std::uint64_t window_extra_reserve_ = 0U;
#if !defined(__HIPCC__)
    bool window_integer_projection_{false};
#endif
#if defined(__HIPCC__)
    bool served_lanes_pick_{false};  // served cohort passes may pick through the lanes screen (set_verify_rows)
    bool verify_lanes_pick_{false};  // verify rows level 2 admitted (set_verify_rows): lanes screened picks
    unsigned screen_group_lanes_{0};  // lanes one pass-1 group stages (admit_lanes_pick): the verify windows' cap
    // Served cohort head (Model::screen_lanes): the screen sized for the cohort width (default on);
    // If disabled, wider served passes use the pitched rows head.
    const bool served_head_wide_{Model::served_head_wide()};
#endif
    bool wide_served_rows_ = false;
    bool screened_graph_{false};
    bool device_picks_graph_ = false;
    bool top2_graph_ = false;
    bool resident_preview_ = false;
    unsigned long long solo_preview_submitted_ = 0U, solo_preview_used_ = 0U;
    HeadSelection head_{};                  // the effective greedy head (set_screened_head / release_screen)
    std::uint64_t screened_picks_{};  // greedy picks that ran screened (note_screened_pick)
    std::uint64_t lanes_picks_{};     // multi-row picks through the lanes screened head (lanes_picks)
    std::uint64_t served_lane_passes_{};  // served cohort passes run in lane mode (mini_served_pass_lanes)
    std::uint64_t served_screened_passes_{};  // served passes picked by the screened lanes head
    std::array<unsigned, Model::wide_verify_rows> verify_ids_{}, verify_top_{};
    std::unique_ptr<float, resident_detail::PinnedLogitsDeleter> staged_logits_;
    std::size_t staged_logits_size_{};
    unsigned last_logit_rows_{};
    unsigned cohort_context_{};
    std::vector<state::SlotEntry> slot_directory_host_;
#if defined(__HIPCC__)
    // Cohort lane mode (EXACT: each lane keeps its one-row step bits), on by default for the served passes and the
    // incumbent cohort body; if disabled, those stages launch per lane.
    const bool hip_eager_lanes_{Model::hip_eager_lanes()};
    device::native::Buffer<state::SlotEntry> slot_directory_{(hip_eager_lanes_ || backend_.programs().step_graphs() || resident_draft_window_) ?
        std::size_t{kResidentLaneStates} * slot_capacity_ : 0U};
#else
    device::native::Buffer<state::SlotEntry> slot_directory_{std::size_t{kResidentLaneStates} * slot_capacity_};
#endif
    std::optional<ResidentUpload<state::SlotEntry>> slot_directory_upload_;
    std::vector<exec::CohortLane> cohort_lanes_;
    serve::CohortVerifyWork decode_slot_work_{};
    exec::CohortProgramPolicy cohort_policy_{exec::resolve_cohort_programs(backend_.packed_decode())};
    ResidentDensePolicy dense_policy_{};
    WideVerifyPlan wide_verify_;
    LiveCohortTiles live_cohort_tiles_{};
    ResidentDecodeStepPlan decode_step_{};
    // Packed decode and wide serving replay the mixed pass by default.
    bool cohort_window_program_declined_ = false;
    const bool mixed_graphs_enabled_{serve::mixed_forward_graphs_enabled(backend_.packed_decode() || wide_serve_)};
    std::vector<exec::CohortTableRow> cohort_table_;
    std::vector<AppendGroup> padded_groups_;
#if !defined(__HIPCC__)
    device::native::Buffer<float> split_scores_{slot_capacity_ > decode_rows_ ? std::size_t{slot_capacity_} * kLogitPitch : 0U};
    unsigned split_score_rows_ = 0U;
    device::native::Buffer<std::uint32_t> lane_ids_{std::max({exec::kStepMaskRows, decode_rows_, mixed_verify_rows_})};
    device::native::Buffer<std::uint32_t> lane_anchor_{1U};
    std::bitset<exec::kCohortTableMaxRows> reported_cohort_replays_;
    std::bitset<exec::kCohortTableMaxRows> reported_padded_cohort_replays_;
    std::uint64_t full_cohort_replays_ = 0;
    std::uint64_t padded_cohort_replays_ = 0;
#endif
    // Background lane backfill (lazy only). Declared last: destroyed first, so the worker is joined while every member
    // it reads (layout_) is alive; prepared lanes it did not hand over are freed on the destroying (owner) thread.
    struct BackfilledLane {
        std::uint32_t slot = 0U;
        std::unique_ptr<Slot> owner;
        std::unique_ptr<device::native::Buffer<std::uint16_t>> taps;
        std::unique_ptr<device::native::Buffer<float>> tape;
    };
    bool lazy_backfill_ = false;
    bool lazy_defer_ = false;           // STRIX_SERVE_KV_LAZY_DEFER
    std::uint32_t served_live_ = 0U;    // live width before this step's admission (backfill_served_slots)
    LazyLaneCost lazy_cost_;            // strix-lazy-cost/v1
    static double elapsed_ms(std::chrono::steady_clock::time_point start) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
    void start_lane_backfill(std::vector<std::uint32_t> lanes, std::uint32_t live, std::string_view origin);
    bool backfill_error_reported_ = false;
    BackfillHysteresis backfill_hysteresis_;  // no re-backfill of a wave the idle hold just returned
    unsigned adopt_backfilled_slots(bool wait);
    LaneBackfill<BackfilledLane> backfill_;
};

}  // namespace strix::serve
