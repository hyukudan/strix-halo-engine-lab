#pragma once

#if defined(__HIPCC__)
#include "strix/hip_token_sampling_device.hpp"
#else
#include "strix/cuda/token_sampling_device.hpp"
#endif
#include "strix/serve/device_sampled_windows.hpp"
#include "strix/serve/mixed_verify.hpp"
#include "strix/serve/paged_prefix.hpp"
#include "strix/serve/resident_dense_policy.hpp"
#include "serve/resident_async_decode.hpp"
#include "serve/resident_forward_programs.hpp"
#include "strix/serve/resident_kv.hpp"
#include "serve/resident_head.hpp"
#include "strix/weight/formats/microscaled_encode.hpp"
#include "strix/engine_profile.hpp"

#include "core/resident_greedy.hpp"
#include "core/cohort_greedy_prefix.hpp"
#include "moe_core/grouped_w4a4.hpp"
#include "strix/lowprec/grouped_decode.hpp"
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
#include "strix/serve/packed_head_width.hpp"
#else
#include "cuda/core/head_argmax.cuh"
#include "cuda/core/head_screened.cuh"
#endif

#include "strix/exec/cohort_programs.hpp"
#include "strix/head_argmax.hpp"
#include "strix/logit_rows.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/cohort_pass_limits.hpp"
#include "strix/serve/cycle_receipt.hpp"
#include "strix/serve/proposal_depth.hpp"
#include "strix/serve/prefill_group.hpp"
#include "strix/exec/verify_program.hpp"
#include "strix/session/kv.hpp"
#include "strix/session/slot_rows.hpp"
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
    using GroupFacts = typename Model::GroupFacts;
    using WeightPlan = typename Model::WeightPlan;
    using Weights = typename Model::Weights;
    using TargetTensorWeights = typename Model::TargetTensorWeights;
    using LowBitTiming = typename Model::LowBitTiming;
    using ConstRows = std::span<const float>;
    using MutableRows = std::span<float>;

public:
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
                        bool wide_serve = false, bool keep_checkpoint_experts = false);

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
        head_ = Model::select_head(selected && (!has_tensor_head() || admit_packed_candidate_head()), [&] { return build_screen(); });
#endif
        std::cerr << Model::log_name << " head " << Model::head_field(head_);
        if (head_.screened && screen_) {
            std::cerr << " plane_mib " << (screen_->device_bytes() >> 20U);
            if (has_tensor_head())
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
    // Greedy picks that ran screened so far (both routes; the CUDA step program counts its screened steps here).
    [[nodiscard]] std::uint64_t screened_picks() const noexcept { return screened_picks_; }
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
        backend_.programs().abandon_step_capture();  // the verify window programs stay (prewarm_window_programs)
        return append_prefill(slots_.front()->state(), prompt, true, logits);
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

    [[nodiscard]] bool incumbent_decode_weight_route() const {
        return decode_only_weight_routes_ && !backend_.lowbit_applies(ResidentAppendKind::decode, 1U);
    }

    [[nodiscard]] bool supports_decode_independent_prompt_kv() const {
        return decode_only_weight_routes_ && layout_.kv_form() == kv::Form::bf16 &&
            layout_.host_kv_elements_per_plane() == 0U &&
            paged_kv_block_rows() == attn::kv_grouped_rows::prefix_page_rows;
    }

    void release_slot(unsigned slot) {
        // The cohort calls this after retiring any pending window on the slot.
        if (layout_.paged()) slots_.at(slot)->release_pages();
    }

    void set_cohort_draft_taps(unsigned rows, std::uint64_t drafter_bytes = 0U) {
        if (slots_.size() > 1U) throw std::logic_error("set per-slot taps before allocating slots");
        cohort_tap_rows_ = rows;
        cohort_drafter_bytes_ = drafter_bytes;
    }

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
        if (cohort_tap_rows_ == 0U || position == 0U || position > cohort_tap_rows_ || slot >= slots_.size())
            return false;
        const auto* state = slots_[slot]->active_state();
        return state && !state->poisoned() && state->committed() == position &&
               (slot != 0U || slot0_taps_complete());
    }

    [[nodiscard]] std::uint64_t slot_prefix_bytes(unsigned slot, std::uint64_t rows) {
        auto& owner = *slots_.at(slot);
        const auto* state = owner.active_state();
        if (layout_.kv_form() != kv::Form::bf16 ||
            ((lowbit_timing_ || calibrated_decode_) && !supports_decode_independent_prompt_kv()) ||
            !state || state->poisoned() || state->staged() || rows == 0U ||
            rows % attn::kv_grouped_rows::prefix_page_rows != 0U || rows != state->committed())
            return 0U;
        const auto bytes = owner.retained_page_bytes(static_cast<unsigned>(rows));
        if (bytes == 0U) return 0U;
        return session::add_cache_bytes(bytes, session::add_cache_bytes(sizeof(PrefixImage),
            owner.history().size_bytes() + prefix_taps(slot, static_cast<unsigned>(rows)).size_bytes()));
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

    [[nodiscard]] std::uint64_t slot_checkpoint_bytes(unsigned slot, std::uint64_t rows) {
        auto& owner = *slots_.at(slot);
        const auto* state = owner.active_state();
        if (!state || state->poisoned() || state->staged() || rows == 0U || rows > state->committed())
            return 0U;
        std::uint64_t bytes = 1U;  // slot-0 tap completeness, the tap rows themselves are append-only
        owner.visit_checkpoint_regions(static_cast<unsigned>(rows), [&](std::span<std::byte> region) {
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
        device_cdf_windows_ = device_sampled_windows_candidate(tier);
    }
    [[nodiscard]] bool samples_windows_in_round() const noexcept { return device_cdf_windows_; }
    [[nodiscard]] bool samples_rejection_windows() const noexcept { return samples_windows_in_round(); }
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
        }, kLogitPitch, Model::output_vocabulary, spec::sampled_window_max_rows, true, stream_.get(),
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

    void bind_mixed_verify_profile(profile::Name tier) { cheap_mixed_verify_ = cheap_mixed_verify(tier); }
    void stage_slot_rows(std::span<const ::strix::session::SlotRows> lanes, std::span<const std::uint32_t> tokens,
                         std::span<std::uint32_t> top, bool reads_scores = false,
                         std::span<const std::span<const std::uint32_t>> stops = {}, std::span<std::uint32_t> keep = {}) {
        stage_mixed_slots(lanes, tokens, top, reads_scores, stops, keep);
    }

    void stage_resident_slot_rows(std::span<const ::strix::session::SlotRows> lanes, std::span<std::uint32_t> tokens,
                                  std::span<std::uint32_t> top, std::span<const std::span<const std::uint32_t>> stops,
                                  std::span<std::uint32_t> keep, std::span<std::uint32_t> usable) {
        stage_mixed_slots(lanes, tokens, top, false, stops, keep, usable, tokens);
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
                           std::span<std::uint32_t> usable = {}, std::span<std::uint32_t> accepted = {});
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
        return std::max(prefill_rows_ + tail_rows_, co_forward_capacity());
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
    void set_co_forward(bool enabled) {
        // A shared forward uses one expert bank for its prompt and decode rows.
        co_forward_enabled_ = enabled && served_cli_route_ && !weights_.has_alternate_experts() &&
            decode_rows_ > 1U && prefill_rows_ > 1U && kv_windows_supported() && !lowbit_timing_ && !backend_.integer_prefill() &&
            !backend_.lowbit_applies(ResidentAppendKind::decode, 1U) &&
            !backend_.lowbit_applies(ResidentAppendKind::prefill, prefill_rows_);
        co_forward_decode_first_ = co_forward_enabled_ && serve::unified_token_budget_enabled();
    }

    [[nodiscard]] unsigned co_forward_capacity() const noexcept {
        if (!co_forward_enabled_) return 0U;
        return wide_serve_ && co_forward_decode_first_
            ? std::max({prefill_rows_, decode_rows_, mixed_verify_rows_}) : prefill_rows_;
    }

    [[nodiscard]] serve::ForwardPromptRows co_forward_limits() const noexcept {
        if (!co_forward_enabled_) return {};
        // A rejected draft must restore the exact prefix evaluated by this pass.
        // Taped history and the append ring let a partial commit keep it by copies.
        const auto window = co_forward_decode_first_ && slot_tape_elements() != 0U
            ? std::min(max_slot_window(), tape_rows_) : 0U;
        return {.rows = co_forward_capacity(), .lane_rows = prefill_rows_,
                .prompt_rows = std::numeric_limits<unsigned>::max(), .co_forward_rows = co_forward_capacity(),
                .members = decode_rows_, .decode_windows = false,
                .unified_verify_rows = window > 1U ? std::max(decode_rows_, mixed_verify_rows_) : 0U,
                .unified_window_rows = window, .decode_first = co_forward_decode_first_};
    }

    [[nodiscard]] bool co_forward_prompt_eligible(const serve::CohortPrefillScope& scope) const {
        return co_forward_enabled_ && (!prompt_integer_rows_ || !prompt_integer_rows_(scope.prompt_rows, scope.positions));
    }

    // One resident prefill-form layer walk. The shared binding supplies the flat
    // order and score rows. Decode windows stay staged; prompt chunks commit in
    // the same transaction. The prefill arithmetic is a FAST/TURBO candidate.
    void forward_slots_with_prompts(std::span<const serve::CohortForwardMember> members,
                                    std::span<unsigned> picks, std::size_t staged_members);

    // Grouped emits-first prefill (serve::FixedKvCohort::prefill_group, serve::plan_prefill_group): whole waiting prompts
    // run their layers as ONE work, so every dense matrix and routed expert is read once for all members' rows.
    //  - A member is exactly one solo call chunk (rows <= the call chunk, no tail rule splits it) and has more than
    //    Model::group_solo_rows rows (its solo pass takes the tile body, as the group's pass does); route class 1 = alone.
    //  - Members are packed whole, in order, into passes of at most one call chunk (Model::group_pass_members); each pass is
    //    one packed forward (the decode lanes' append_batch) of kind prefill. Each member's attention stage runs as its own
    //    solo chunk (Backend::attention_batch), its convolution histories and KV rows are its own, and its
    //    first id comes from the one-row head of its last row, the head its solo call's last chunk runs (screened pick
    //    where that one is screened, else the full softcap head + greedy), read after the pass completed.
    //  - Score row r of the call is member r's last row (read_slot_logits(r)); a screened pick defers it like a lone pick.
    //  - Refused (capacity members 0) wherever a prompt row is not the EXACT BF16 row of the solo call: a per-chunk low-bit
    //    arithmetic choice, compact prompt weights, the integer prefill class, a narrow expert image, DSpark taps, the
    //    held-back route (Model::group_refusal; the same rule on HIP and CUDA).
    // The incumbent route runs an integer prefill prompt alone (route class 2). The experimental sliced route admits
    // same-arithmetic prompts, including W4A4/IU4A4, into shared passes. Every member keeps its own state and final head row.
    void set_prompt_integer_rows(std::function<bool(std::uint64_t, std::uint64_t)> rule) {
        prompt_integer_rows_ = std::move(rule);
    }
    void set_sliced_prefill_group(bool selected,
        std::function<std::uint32_t(std::uint64_t, std::uint64_t)> arithmetic = {}) {
        sliced_prefill_group_ = selected;
        sliced_prefill_arithmetic_ = std::move(arithmetic);
    }
    [[nodiscard]] std::uint32_t prefill_route_class(std::uint64_t rows, std::uint64_t positions = 0U) const {
        const auto shape = Model::group_route_class(rows);
        if (sliced_prefill_group_ && sliced_prefill_arithmetic_)
            return shape | (sliced_prefill_arithmetic_(rows, positions) << 2U);
        return shape | (prompt_integer_rows_ && prompt_integer_rows_(rows, positions) ? 2U : 0U);
    }
    void set_group_refuse_draft_taps(bool refuse) noexcept { group_refuse_draft_taps_ = refuse; }

    [[nodiscard]] serve::PrefillGroupCapacity prefill_group_capacity() const noexcept {
        serve::PrefillGroupCapacity capacity;
        if (const char* why = group_refusal()) {
            capacity.members = 0U;
            capacity.reason = why;
            return capacity;
        }
        const unsigned members = sliced_prefill_group_ ? std::min(decode_rows_, prefill_rows_) : decode_rows_;
        capacity.members = members;
        capacity.passes = sliced_prefill_group_ ? members : Model::group_passes;
        capacity.rows = std::uint64_t{capacity.passes} * prefill_rows_;
        capacity.member_rows = prefill_rows_;
        capacity.rejected_class_mask = sliced_prefill_group_ ? 1U : 1U | 2U;
        capacity.reason = sliced_prefill_group_ ? "sliced-prefill-rows" : "bf16-tile-rows";
        capacity.fast = sliced_prefill_group_;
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
#if !defined(__HIPCC__)
    [[nodiscard]] AppendState& step_program_state() noexcept { return slots_.front()->state(); }
    [[nodiscard]] ForwardWorkspace step_program_workspace() noexcept {
        return workspace();
    }
    [[nodiscard]] std::span<float> step_program_embeddings() noexcept { return embeddings_.span().first(Model::hidden_width); }
    [[nodiscard]] std::span<float> step_program_hidden() noexcept { return hidden_.span().first(Model::hidden_width); }
#endif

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
        const auto& programs = backend_.programs();
        // A lone HIP served window can replay beside the independent cohort
        // step cache. The existing CUDA admission still prefers cohort steps.
        if ((!Backend::kBackendHip || !slot_windows_) && slots_.size() > 1U &&
            programs.cohort_step_graphs() && cohort_policy_.enabled) return false;
        const bool available = window_programs_ && programs.step_graphs() && programs.admits_resident_window() &&
                               kv_windows_supported();
#if defined(__HIPCC__)
        // set_verify_rows binds the served tape independently of the
        // constructor's resident-drafter tape reservation.
        return available && verify_rows_ && (slot_windows_ || tape_rows_ > 1U);
#else
        // The CUDA taped program is qualified on device-resident linear BF16 KV.
        return available && !layout_.paged() && !window_integer_projection_ && tape_rows_ > 1U;
#endif
    }

    // Capture the supported taped widths on the empty first slot. A budgeted
    // HIP server can also prewarm a bounded set of other empty slot bindings.
    unsigned prewarm_window_programs(bool allow_allocation_fallback = false, bool extra_slots = false);
    [[nodiscard]] bool multi_slot_window_programs() const noexcept {
        return Backend::kBackendHip && slot_windows_ && slots_.size() > 1U &&
               slots_[1]->convolution_tape_data();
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
                      bool reads_scores = true);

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
        if (!resident_draft_graph_kv_supported(layout_.kv_form(), layout_.paged(),
                                               layout_.host_kv_elements_per_plane() != 0U, cuda)) return false;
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
        return (static_cast<std::uint64_t>(format == ResidentCompactWeights::sp4_dense) << 32U) |
               (static_cast<std::uint64_t>(backend_.lowbit_arithmetic()) << 1U) |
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
        const auto plain = resolve_lowbit_arithmetic(ResidentAppendKind::decode, std::uint64_t{first} + 1U, 1U, 1U);
        for (unsigned rows = 2U; rows <= width; rows *= 2U)
            if (resolve_lowbit_arithmetic(ResidentAppendKind::verify, 0U, 1U, rows) != plain) return false;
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
        select_lowbit_arithmetic(ResidentAppendKind::verify, 0U, 1U, width);
        const auto elements = std::size_t{width} * Model::hidden_width;
        const auto embeddings = embeddings_.span().first(elements);
        const auto ws = workspace(&state);
        pass.bind_history(state, ws.convolution_checkpoint);
        const std::array<unsigned, exec::kResidentDraftVerifyRows> placeholder{};
        const bool can_screen = spec::served_block_screened_head_enabled() && pass.greedy_head() && screen_ &&
            !screen_replaced_by_compact(ResidentAppendKind::verify, width);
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

    void commit(unsigned rows) {
        auto& state = slots_.front()->state();
        state.commit_staged(backend_.programs(), rows, [&](unsigned keep) {
            (void)append(state, std::span<const unsigned>(verify_ids_).first(keep), keep == 1U, {}, ResidentAppendKind::verify);
        });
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
    void rewind() { reset_gate_session(); }

    void set_request_expert_weights(bool alternate) noexcept {
        if (backend_.select_expert_image(alternate)) backend_.programs().select_expert_image(alternate);
    }

    void set_request_compact_weights(ResidentCompactWeights format) noexcept {
        backend_.set_request_compact_weights(format);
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
    // Resolved operand class of the FAST W4A4 expert lever (BF16 disables it); set once after
    // construction. No bool form: a bool would drop the class and run nearest@1 for mse / mse-gate-up.
    void set_moe_w4a4(moe_core::grouped_w4a4::Activations activations) { backend_.set_moe_w4a4(activations); }
    void set_wide_served_rows(bool enabled) noexcept {
        wide_served_rows_ = enabled;
        backend_.set_wide_served_rows(enabled);
    }

    void set_wide_grouped_decode(lowprec::GroupedDecodeCapability caps) { backend_.set_wide_grouped_decode(caps); }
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
    // Bind the numerical policy before any resident programs are captured.
    ResidentDensePolicy bind_dense_profile(profile::Name tier,
                                           std::span<const profile::DecodeWidthBand> cuda_bands = {},
                                           std::string_view device = {}) {
        constexpr unsigned minimum = Backend::kBackendHip ? ResidentDensePolicy::short_rows + 1U
                                                          : kCudaControllerMinRows;
        if (std::max({decode_rows_, mixed_verify_rows_, max_verify_rows()}) < minimum)
            return {};
        dense_policy_ = ResidentDensePolicy::from_env(Model::integer_tier(tier), Backend::kBackendHip, cuda_bands, device);
        backend_.bind_dense_policy(dense_policy_);
        return dense_policy_;
    }

    void set_integer_projection(IntegerSelection selection, profile::Name tier) {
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
        return head_.screened && screen_ && has_tensor_head();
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
        if (!stable) {
            work(rows, false);
            ++decode_slot_work_.eager;
            return rows;
        }

        cohort_lanes_.clear();
        for (unsigned row = 0; row < rows; ++row)
            cohort_lanes_.push_back({slots[row], groups[row].state->committed(), ids[row]});
        const auto slot_count = static_cast<std::uint32_t>(slots_.size());
        auto width = dense_policy_.graph_width(rows, cohort_policy_.decode_width(rows, capacity));
        if (kind == ResidentAppendKind::verify && width > kMaxVerifyRows) width = rows;
        bool ran = false;
        if (width != 0U && backend_.programs().cohort_step_graphs()) {
            backend_.prepare_route(width, kind, cohort_width);
            const bool capture_head = head && cohort_policy_.capture_unpadded_output(rows, width);
            // A split pass writes into its logical slice of the stable score arena.
            const auto score_layout = capture_head ? std::uint64_t{head->score_row} << 32U : 0U;
            const exec::CohortProgramKey key{.width = width, .step = exec::CohortStepClass::decode,
                .epilogue = capture_head ? head->epilogue : exec::CohortEpilogue::picks,
                .layout = score_layout | static_cast<std::uint64_t>(kind),
                .format = static_cast<std::uint64_t>(backend_.compact_weight_format()),
                .profile = static_cast<std::uint64_t>(capture_head && head->device_only), .capture_output = capture_head};
            const auto launch = [&](auto& graphs, const auto& input) {
                const auto before = graphs.instantiations();
                const auto program = [&] { work(width, capture_head); };
                const auto bind = [&] {
                    if constexpr (std::is_same_v<std::remove_cvref_t<decltype(input)>, exec::CohortTableSubmission>)
                        return cohort_lanes(slots.front(), width, graphs.block());
                    else
                        return cohort_lanes(slots.front(), width);
                };
                ran = backend_.programs().try_bound_cohort_graph(graphs, true, input, bind, program, key);
                if (ran) {
                    if (graphs.instantiations() != before) ++decode_slot_work_.captures;
                    else ++decode_slot_work_.replays;
                    if constexpr (!std::is_same_v<BindReplay, std::nullptr_t>)
                        bind_replay(graphs, width, capture_head, key);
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
        }
        if (!ran) {
            const auto eager = [&] { work(rows, false); };
            if (rows <= exec::kStepMaskRows) {
                const auto input = exec::make_cohort_step(cohort_lanes_, rows, slot_count, cohort_context_);
                backend_.programs().run_eager_lanes(input, cohort_lanes(slots.front(), rows), eager);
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
                     const exec::StepBlock* block = nullptr, const exec::CohortTableRow* row_table = nullptr, unsigned cohort_width = 0U);

    // One cohort decode step through the program of `width` (R = slots.size() <= width lanes; rows past R
    // are padding that repeats lane 0 and writes no state). The head runs on the R real rows.
    // Output capture is available for unpadded programs. When the program declines, the
    // same transaction runs the incumbent eager forward for the R lanes. Each lane's bits are those of its
    // eager row (lane stages: shared EXACT lane forms; row-wise stages: batch invariant).
    void decode_cohort(std::span<const unsigned> slots, std::span<const unsigned> ids, std::span<unsigned> top,
                       std::uint32_t width, bool reads_scores);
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

    [[nodiscard]] ForwardWorkspace workspace(const AppendState* state = nullptr, bool group_taps = true) {
        const auto taps = state ? bound_draft_taps(state) : std::span<std::uint16_t>{};
        ForwardWorkspace work{activations_.span(), history_backup_.span(), kv_backup_.span(),
            taps, !taps.empty() && taps.data() != draft_taps_.data()};
        if (group_taps && cohort_tap_rows_ != 0U) {
            work.tap_owner = this;
            work.resolve_taps = [](void* owner, const AppendState* member) {
                return static_cast<ResidentDecoder*>(owner)->bound_draft_taps(member);
            };
        }
        return work;
    }

    [[nodiscard]] core::LowBitArithmetic resolve_lowbit_arithmetic(ResidentAppendKind kind, std::uint64_t context,
                                                                  unsigned lanes, unsigned rows) const {
        const auto phase = kind == ResidentAppendKind::prefill ? profile::Phase::prefill : profile::Phase::decode;
        const std::string route = " packed=" + std::to_string(backend_.packed_decode()) +
            " tail=" + std::to_string(tail_rows_) + " served=" + std::to_string(served_cli_route_) +
            " graphs=" + std::to_string(backend_.programs().step_graphs());
        return lowbit_timing_->select(phase, context, lanes, rows, prefill_rows_, route);
    }

    // A selector for a decode-only pack has no effect on a BF16 pass.
    [[nodiscard]] bool has_incumbent_weight_timing() const {
        return lowbit_timing_ && !decode_only_weight_routes_;
    }

    void select_lowbit_arithmetic(ResidentAppendKind kind, std::uint64_t context, unsigned lanes, unsigned rows) {
        if (lowbit_timing_ && (!decode_only_weight_routes_ || backend_.lowbit_applies(kind, rows)))
            backend_.set_lowbit_arithmetic(resolve_lowbit_arithmetic(kind, context, lanes, rows));
    }

    void select_lowbit_cohort(std::span<const AppendGroup> groups, unsigned lanes) {
        if (!lowbit_timing_ || incumbent_decode_weight_route()) return;
        const auto context = groups.front().state->committed();
        const bool uniform = std::ranges::all_of(groups, [context](const auto& group) {
            return group.state->committed() == context;
        });
        backend_.set_lowbit_arithmetic(resolve_lowbit_arithmetic(ResidentAppendKind::decode,
            uniform ? context + 1U : 0U, lanes, static_cast<unsigned>(groups.size())));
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
        const bool extended = passes > 1U || hip_paged;
        const bool stable_image = decode_only_weight_routes_ ? incumbent : !calibrated_decode_;
        if (!backend_.programs().advances_greedy() || (!preview_kv_is_preallocated() && !hip_paged) ||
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

    void embed(std::span<const unsigned> ids, MutableRows output, unsigned rows, ResidentAppendKind kind,
               unsigned decode_cohort_width = 0U);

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

#if defined(__HIPCC__)
    [[nodiscard]] bool has_w6_head() const noexcept {
        return has_tensor_head() && tensor_weights_->head->format() == lowprec::TensorWeight::w6_group32;
    }
#endif

    [[nodiscard]] bool admit_packed_candidate_head() const noexcept {
        return has_tensor_head() && packed_candidate_head_enabled() && !tensor_formats_.head_activation8() &&
            supports_packed_candidate_head(tensor_weights_->head->format());
    }

    // An alternative attention image can coexist with a packed head. Only a
    // change of the head itself disqualifies its screen.
    [[nodiscard]] bool screen_replaced_by_compact(ResidentAppendKind kind, unsigned rows) const noexcept {
        return !has_tensor_head() && backend_.compact_weight_format(kind, rows) == ResidentCompactWeights::all;
    }

    [[nodiscard]] bool tensor_head_w8a8(unsigned rows) const noexcept {
        return has_tensor_head() && tensor_weights_->head->activation(rows) != lowprec::TensorActivation::bf16;
    }

    void note_resident_head(ResidentHeadPath path, unsigned rows, unsigned batches) {
#if defined(__HIPCC__)
        const unsigned min_rows = has_w6_head() ? 1U : kLegacyResidentScreenRows + 1U;
#else
        constexpr unsigned min_rows = kLegacyResidentScreenRows + 1U;
#endif
        if (rows < min_rows || rows > exec::kCohortTableMaxRows || !resident_head_receipt_enabled())
            return;
        const auto index = static_cast<std::size_t>(path);
        auto& seen = reported_head_rows_[index];
        if (seen.test(rows - 1U)) return;
        seen.set(rows - 1U);
        std::fprintf(stderr, "strix-resident-head/v1 model=%s backend=%s path=%s rows=%u batches=%u\n",
                     Model::short_name, Model::backend_kind.data(), kResidentHeadPaths[index], rows, batches);
    }

    bool project_tensor_head(const float* input, unsigned rows, std::span<float> output,
                             unsigned pitch, bool softcap) {
        if (!has_tensor_head()) return false;
        if (output.size() < ::strix::head::logit_rows_elements(rows, Model::output_vocabulary, pitch))
            throw std::invalid_argument("invalid tensor head output extent");
        backend_.check(tensor_weights_->head->project(input, rows, output.data(), pitch,
            softcap ? lowprec::TensorEpilogue::bf16_softcap : lowprec::TensorEpilogue::raw,
            *tensor_weights_->workspace, stream_.get(), Model::logit_softcap));
        if (softcap)
            note_resident_head(ResidentHeadPath::tensor, rows, resident_head_batches(
                rows, lowprec::tensor_projection_chunk_rows(tensor_weights_->head->activation(rows))));
        return true;
    }

    // A pick-only verify and a mixed cohort use the same device head output.
    void enqueue_screened_rows(const float* input, unsigned rows, core::ResidentGreedy& greedy,
                              bool readback = true) {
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
#endif
    }

    [[nodiscard]] bool wide_bf16_head(unsigned rows) const noexcept {
        return !Backend::kBackendHip && tensor_formats_.wide_bf16_head && rows > kResidentWideHeadRows &&
            rows <= exec::kCohortTableMaxRows && kLogitPitch > Model::output_vocabulary &&
            kLogitPitch == resident_cuda_mma_head_outputs(Model::hidden_width, Model::output_vocabulary,
                                                          Model::vocabulary) &&
            !has_tensor_head() && !(weights_.compact_head_bound() && backend_.lowbit_chunk()) &&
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
            const bool wide = wide_bf16_head(rows) && rows <= scores.size() / pitch;
            backend_.check(enqueue_cuda_resident_bf16_head(input, rows,
                {Model::hidden_width, Model::vocabulary, Model::output_vocabulary, Model::logit_softcap},
                pitch, Model::unembed(weights_).data(), scores, stream_.get(), wide));
            note_resident_head(wide ? ResidentHeadPath::wide_bf16 : ResidentHeadPath::bf16, rows, 1U);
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
#endif

    // `rows` consecutive input rows (rows > 1 only without the softcap) into rows x vocabulary scores.
    void project_head(const float* input, std::span<float> row_scores, bool softcap, unsigned rows = 1U);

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

    [[nodiscard]] unsigned append(AppendState& state, std::span<const unsigned> ids, bool pick_next,
                                  std::span<float> host_logits, ResidentAppendKind kind = ResidentAppendKind::prefill,
                                  std::span<unsigned> verify_top = {}, const session::EmbedSplice* splice = nullptr,
                                  bool scores_read = false, std::span<float> gate_head_scores = {});

    // Counts a greedy pick that ran screened; the lever's first one is reported once (the route ran, not only built).
    void note_screened_pick() {
        if (screened_picks_++ == 0U && (head_.reason == HeadReason::lever || has_tensor_head()))
            std::cerr << Model::log_name << " head screened first pick\n";
    }

    void bind_screen(unsigned lanes) {
        if (has_tensor_head()) {
            const auto& image = *tensor_weights_->head;
            screen_.emplace(packed_candidate_rows(image.matrix(), image.format()), Model::output_vocabulary,
                            Model::hidden_width, Model::logit_softcap, stream_.get(), lanes);
        } else {
            screen_.emplace(Model::unembed(weights_).data(), Model::output_vocabulary, Model::hidden_width,
                            Model::logit_softcap, stream_.get(), 8U, lanes);
        }
    }

    bool build_screen(unsigned lanes) {
#if !defined(__HIPCC__)
        if (weights_.compact() && !has_tensor_head()) return false;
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
        if (has_tensor_head()) {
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
        if (!try_project_batched_head(pending.input, pending.rows, scores)) {
            for (unsigned row = 0; row < pending.rows; ++row)
                project_head(pending.input + std::size_t{row} * Model::hidden_width,
                             scores.subspan(::strix::head::logit_row_offset(row, kLogitPitch), Model::output_vocabulary), true);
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
    [[nodiscard]] const char* group_refusal() const noexcept {
        GroupFacts facts;
        facts.emits_first_route = served_cli_route_ && prefill_emits_first();
        facts.decode_rows = decode_rows_;
        facts.lowbit_timing = has_incumbent_weight_timing();
        facts.compact_prompt_weights = backend_.lowbit_applies(ResidentAppendKind::prefill, Model::group_solo_rows + 1U);
        // Static integer projections are load-wide. Request-scoped classes are checked per candidate.
        facts.integer_class = backend_.integer_prefill() || (!sliced_prefill_group_ && !prompt_integer_rows_ &&
            (backend_.prefill_iu4_selected() || backend_.moe_w4a4_bound() || backend_.dense_a4w4_selected()));
        facts.narrow_expert_image = !sliced_prefill_group_ && weight_plan_.repacked_prompt_experts();
        facts.draft_taps = !draft_taps_.span().empty() &&
            (group_refuse_draft_taps_ ? *group_refuse_draft_taps_ : Model::refuse_group_taps());
        return Model::group_refusal(facts);
    }

    void move_visit_state(unsigned visit, std::byte* host, std::size_t bytes, bool save, bool live_ring_only);

    unsigned append_prefill(AppendState& state, std::span<const unsigned> prompt, bool project_final,
                            std::span<float> logits = {}) {
        validate_inputs(state, prompt, logits);
        return state.append_sequence(prompt, [&](std::span<const unsigned> chunk, bool last) {
            const bool project = last && project_final;
            return append(state, chunk, project, project ? logits : std::span<float>{});
        }, prefill_rows_, served_cli_route_ ? call_tail_rows(prompt.size()) : tail_rows_);
    }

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
#if !defined(__HIPCC__)
    device::native::Buffer<std::uint32_t> token_ids_;
#endif
    Weights weights_;
#if defined(__HIPCC__)
    // One immutable target image for consumers of the raw proposal head.
    std::unique_ptr<lowprec::hip_backend::w6::ResidentImage> selector_w6_head_;
#endif
    TensorFormats tensor_formats_{};
    std::unique_ptr<TargetTensorWeights> tensor_weights_;
    std::array<std::bitset<exec::kCohortTableMaxRows>, kResidentHeadPaths.size()> reported_head_rows_{};
    Backend backend_;
    std::optional<LowBitTiming> lowbit_timing_;
    std::vector<std::unique_ptr<Slot>> slots_;
    std::vector<AppendGroup> groups_;
    std::vector<unsigned> pass_ids_;    // decode_slots input snapshot
    std::vector<unsigned> pass_picks_;  // decode_slots picks, published after the last pass
    bool co_forward_enabled_ = false;
    bool co_forward_decode_first_ = false;
    std::vector<std::size_t> co_forward_picks_;
    std::optional<device::native::Buffer<float>> group_heads_;  // the last row of each member of the last prompt group
    std::optional<bool> group_refuse_draft_taps_;  // resolved at HIP server load
    bool served_cli_route_;             // served route lever, fixed at construction (admits_served_route)
    [[maybe_unused]] bool explicit_packed_cohort_;  // HIP decode form independent of prefill
    std::function<bool(std::uint64_t, std::uint64_t)> prompt_integer_rows_;
    std::function<std::uint32_t(std::uint64_t, std::uint64_t)> sliced_prefill_arithmetic_;
    bool sliced_prefill_group_ = false;  // set_prompt_integer_rows (empty: no integer class)
    bool calibrated_decode_;            // calibrated decode-only image bound (BF16 prefill rows, compact decode rows)
    bool decode_only_weight_routes_ = false;
    core::ResidentGreedy greedy_;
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
    bool batch_sample_rows_declined_ = false;
    DeviceWindowSampler<resident_detail::NativeSampler> window_sampler_;
    std::optional<device::native::Buffer<float>> mixed_window_scores_;
    std::uint32_t mixed_window_score_rows_ = 0U;
    bool retained_mixed_scores_ = false;
    std::vector<session::SlotRows> mixed_score_windows_;
    std::unique_ptr<resident_detail::NativeSampler> token_sampler_;
    std::vector<float> sampling_host_;

    [[nodiscard]] static DeviceSampleRow device_score(const float* logits, std::uint64_t position) {
        return {{{}, reinterpret_cast<std::uintptr_t>(logits),
                 std::uint64_t{Model::output_vocabulary} * sizeof(float), 0U}, position};
    }

    [[nodiscard]] const float* window_score_address(std::uint32_t slot, std::uint32_t row) {
        unsigned offset = 0U;
        for (const auto& window : mixed_score_windows_) {
            if (window.slot == slot && row < window.rows) {
                materialize_scores();
                if (offset + row >= last_logit_rows_)
                    throw std::logic_error("resident decoder: no packed scores for that verify row");
                return active_slot_scores() + ::strix::head::logit_row_offset(offset + row, kLogitPitch);
            }
            offset += window.rows;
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

    std::unique_ptr<device::native::Buffer<float>> slot_tapes_;

    [[nodiscard]] std::uint64_t slot_tape_elements() const {
        const bool taped = verify_rows_ || (verify_limit_ > kMaxVerifyRows && tape_rows_ != 0U);
        return slot_windows_ && taped && Model::serve_slot_tapes()
            ? std::uint64_t{max_verify_rows()} * layout_.convolution_row_elements() : 0U;
    }

    // Under served windows and the verify rows lever, every slot past slot 0 binds its own tape (slot 0: set_verify_rows).
    void bind_slot_tapes();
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
    void rescore_head_scores(const float* input, unsigned rows, float* scores, unsigned pitch) {
        if (rescore_) backend_.check(rescore_->enqueue(input, rows, Model::hidden_width, scores, pitch, stream_.get()));
    }
#endif
    PlainRowRoute plain_row_;  // set_plain_row_route: the speculator's one-row steps (empty: this decoder's decode)
    unsigned cohort_tap_rows_ = 0U;
    std::uint64_t cohort_drafter_bytes_ = 0U;
    std::vector<std::unique_ptr<device::native::Buffer<std::uint16_t>>> slot_draft_taps_;
    std::vector<std::uint64_t> slot_sequences_;

    [[nodiscard]] std::span<std::uint16_t> bound_draft_taps(const AppendState* state) {
        if (state == slots_.front()->active_state()) return draft_taps_.span();
        for (std::size_t slot = 1U; slot <= slot_draft_taps_.size(); ++slot)
            if (state == slots_[slot]->active_state()) return slot_draft_taps_[slot - 1U]->span();
        return {};
    }
    [[nodiscard]] std::span<std::uint16_t> group_draft_taps(unsigned slot) {
        if (cohort_tap_rows_ == 0U) return {};
        return slot == 0U ? draft_taps_.span() : slot_draft_taps_.at(slot - 1U)->span();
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
        if (mixed_history_.size() < slot_capacity_) {
            mixed_history_.resize(slot_capacity_);
            mixed_kv_.resize(slot_capacity_);
        }
        auto& history = mixed_history_.at(slot);
        auto& kv = mixed_kv_.at(slot);
        if (!history)
            history = std::make_unique<device::native::Buffer<float>>(session::cache_buffer_elements<float>(layout_.convolution_elements()));
        if (!kv) kv = std::make_unique<device::native::Buffer<std::uint16_t>>(Model::kv_checkpoint_elements());
        staged_groups_.push_back({&state, chunk, history->span(), kv->span()});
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
        if (!mixed_graphs_enabled_ || !backend_.programs().cohort_step_graphs() ||
            !cohort_policy_.enabled || lanes.size() < 2U || slot_directory_.span().empty() || !kv_windows_supported()) return 0U;
        if (cheap_mixed_verify_) return serve::forward_graph_width(rows, mixed_verify_rows_, false);
        if (cohort_policy_.widths != exec::CohortWidthMode::exact) {
            auto capacity = mixed_verify_rows_;
#if !defined(__HIPCC__)
            if (kind == ResidentAppendKind::verify) capacity = std::min(capacity, kMaxVerifyRows);
#endif
            if (serve::dense_verify_buckets_enabled())
                return cohort_policy_.limit_padding(rows, serve::padded_verify_width(rows, capacity));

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
        if (width > kMaxVerifyRows && kind == ResidentAppendKind::verify) return rows;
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
        backend_.prepare_route(width, kind);
        const exec::CohortProgramKey key{.width = width, .step = exec::CohortStepClass::mixed,
            .epilogue = exec::CohortEpilogue::scores,
            .layout = (static_cast<std::uint64_t>(kind) * 2U + unsigned{taped < lanes.size()}) |
                      (static_cast<std::uint64_t>(!store_taps) << 32U),
            .format = static_cast<std::uint64_t>(backend_.compact_weight_format())};
        const auto program = [&] { run_mixed_program(forward, width, kind, 0U, graphs.block()); };
        const auto bind = [&] {
            auto view = cohort_lanes(lanes.front().slot, width, graphs.block());
            if (taped < lanes.size()) {
                view.tape_group = taped;
                view.tape_base = reinterpret_cast<std::uintptr_t>(groups_[taped].state->convolution_tape_data());
            }
            return view;
        };
        return backend_.programs().try_bound_cohort_graph(graphs, true, table, bind, program, key);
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
            mixed_windows_.push_back({lanes[i].slot, state.committed(), lanes[i].rows, records});
        }
        if (refresh_directory) publish_slot_directory();
        return taped;
    }

    [[nodiscard]] bool admits_speculative_round() const {
        return prefers_device_greedy_prefix() && backend_.programs().admits_speculative_round() && !slot_directory_.span().empty() &&
               backend_.programs().cohort_step_graphs() && cohort_policy_.enabled && replayable_kv();
    }

    [[nodiscard]] bool stages_speculative_bucket() const {
        // The fixed forward uses the lane directory for all KV and history
        // accesses. Eager page metadata remains on its existing capture route.
        return speculative_bucket_graph_enabled() && !layout_.paged() && layout_.kv_form() == kv::Form::bf16 &&
               layout_.host_kv_elements_per_plane() == 0U;
    }

    template <class Forward>
    void run_mixed_program(Forward& forward, unsigned width, ResidentAppendKind kind, unsigned cohort_width,
                           const exec::CohortTableRow* table) {
        padded_groups_.assign(groups_.begin(), groups_.end());
        for (auto rows = static_cast<std::uint32_t>(pass_ids_.size()); rows < width; ++rows)
            padded_groups_.push_back({groups_.front().state, {groups_.front().chunk.first_position, 1U}});
        const auto elements = std::size_t{width} * Model::hidden_width;
        const auto embeddings = embeddings_.span().first(elements);
        forward.run_batch(padded_groups_, width, embeddings, hidden_.span().first(elements), [&] {
#if defined(__HIPCC__)
            (void)table;
            embed(pass_ids_, embeddings, width, kind, cohort_width);
#else
            embed_lanes(embeddings, width, kind, nullptr, table, cohort_width);
#endif
        });
    }

    bool prepare_speculative_histories(std::span<const ::strix::session::SlotRows> lanes);
    bool bind_round_history(unsigned slot, const AppendState& state, std::span<const float> checkpoint);
    bool enqueue_mixed_history_repair(std::span<const typename AppendState::StagedPrefix> prefixes);

    template <class Forward, class Output>
    serve::SpeculativeRoundGraph::Submission submit_speculative_round(
        std::span<const ::strix::session::SlotRows> lanes, std::span<const std::uint32_t> ids,
        unsigned width, ResidentAppendKind kind, unsigned cohort_width, bool screened,
        std::uint64_t draft_key, bool repair_tapes, bool resident, const ResidentRoundInputs& sampled_inputs,
        Forward&& forward, Output&& output) {
        if (width > exec::kCohortTableMaxRows) return {};
        backend_.prepare_route(width, kind, cohort_width);
        const auto taped = describe_mixed_windows(lanes);
        const bool records = taped < lanes.size();
        speculative_round_table_.resize(width);
        const auto submission = exec::fill_cohort_window_table(speculative_round_table_, mixed_windows_, ids,
            static_cast<unsigned>(slots_.size()), cohort_context_);
        const auto rows = static_cast<unsigned>(ids.size());
        const auto tape_base = records ? reinterpret_cast<std::uintptr_t>(groups_[taped].state->convolution_tape_data()) : 0U;
        const auto enqueue_target = [&](const exec::CohortTableRow* table) {
            auto lane_view = cohort_lanes(lanes.front().slot, width, table);
            if (records) {
                lane_view.tape_group = taped;
                lane_view.tape_base = tape_base;
            }
            backend_.programs().with_speculative_round_lanes(lane_view, [&] { forward(table); });
        };
        auto& tail = *speculative_round_draft_;
        const bool native_reply = speculative_round_graph_->native_reply();
        const bool sampled = sampled_inputs.picks != nullptr;
        const auto enqueue_inputs = [&](auto* table) {
            if (resident)
                speculative_round_graph_->enqueue_resident_inputs(sampled ? sampled_inputs : tail.resident_inputs(),
                                                                 table, *mixed_greedy_prefix_, lanes.size());
        };
        const auto enqueue_reply = [&](bool capturing) {
            if (sampled) sampled_input_reply_->enqueue(speculative_round_graph_->device_table(), rows, stream_.get());
            else tail.enqueue(*mixed_greedy_prefix_, greedy_, resident);
            speculative_round_graph_->enqueue_reply(backend_.resident_verify_flags(), capturing, greedy_.device_picks(), rows);
        };
        const auto enqueue_draft = [&](bool capturing) {
            if (sampled) return;
            tail.enqueue_draft(capturing, resident);
            if (resident) speculative_round_graph_->prepare_next_inputs(tail.resident_inputs());
        };
        const auto epilogue = screened ? exec::CohortEpilogue::picks : exec::CohortEpilogue::scores;
        const exec::CohortProgramKey key{.width = width, .step = exec::CohortStepClass::mixed,
            .epilogue = epilogue,
            .layout = (static_cast<std::uint64_t>(lanes.size()) << 32U) | taped,
            .format = ((repair_tapes ? speculative_round_history_epoch_ : 0U) << 4U) |
                      (static_cast<std::uint64_t>(sampled_inputs.picks != nullptr) << 3U) |
                      (static_cast<std::uint64_t>(resident) << 2U) |
                      static_cast<std::uint64_t>(backend_.compact_weight_format()),
            .profile = (static_cast<std::uint64_t>(kind) << 32U) |
                       (static_cast<std::uint64_t>(ids.size()) << 16U) | cohort_width,
            .arena_epoch = draft_key, .capture_output = true};
        const auto tape_rows = records ? groups_[taped].state->convolution_tape_rows() : 0U;
        const serve::SpeculativeForwardBinding binding{
            resident_draft_identity(), static_cast<unsigned>(kind), cohort_width, tape_rows};
        // The provisional target owns its own device table. The epilogue
        // reads the current lane geometry after that target has been queued.
        bool submit_preview = false;
        if (resident && repair_tapes && native_reply &&
            tail.resident_inputs().next_lanes == lanes.size() && reserve_mixed_preview(lanes)) {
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
        if (stages_speculative_bucket()) {
            std::size_t history_work = 0U;
            if (repair_tapes) {
                speculative_round_graph_->stage_history(speculative_round_history_views_);
                for (const auto& history : speculative_round_history_views_)
                    history_work = std::max(history_work, history.elements());
            }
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
                continuation_binding, enqueue_inputs, enqueue_target, [&](const auto* table, bool capturing) {
                    output(resident ? table : nullptr, native_reply);
                    if (repair_tapes)
                        speculative_round_graph_->enqueue_history(*mixed_greedy_prefix_, lanes.size(), history_work);
                    enqueue_reply(capturing);
                }, enqueue_draft));
        }
        return finish_preview(speculative_round_graph_->submit(submission.rows, key, resident, rows,
            [&](auto* table, bool capturing) {
                enqueue_inputs(table);
                enqueue_target(table);
                output(resident ? table : nullptr, native_reply);
                if (repair_tapes)
                    for (unsigned i = 0U; i < lanes.size(); ++i)
                        speculative_round_histories_[lanes[i].slot].plan->enqueue(i, *mixed_greedy_prefix_, stream_.get());
                enqueue_reply(capturing);
                enqueue_draft(capturing);
            }));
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
    bool speculative_round_allocation_failed_ = false;
    bool cheap_mixed_verify_ = false;
    bool mixed_history_repair_unavailable_ = false;
    std::optional<serve::SpeculativeRoundHostBuffer<serve::RepairTapedHistory>> mixed_repair_host_;
    std::optional<device::native::Buffer<serve::RepairTapedHistory>> mixed_repair_device_;
    bool resident_round_launch_failed_ = false;
    bool resident_sampled_launch_failed_ = false;
    std::optional<ResidentSampleInputReply> sampled_input_reply_;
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
    std::uint64_t mixed_passes_ = 0, mixed_calls_ = 0, mixed_rows_ = 0, mixed_lanes_ = 0, mixed_screened_ = 0;
    void taps_skip_group(std::span<const unsigned> slots) noexcept {
        if (cohort_tap_rows_ == 0U && !draft_taps_.span().empty() &&
            std::ranges::find(slots, 0U) != slots.end()) slot0_taps_stale_ = true;
    }
    bool window_programs_ = false;
    std::uint64_t window_program_bytes_ = 0U;  // device memory charged by the startup warm-up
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
    // Packed decode and wide serving replay the mixed pass by default.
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
};

}  // namespace strix::serve
