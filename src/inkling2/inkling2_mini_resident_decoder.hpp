#pragma once

#include "inkling2_mini_dspark_cache.hpp"

#include "core/resident_greedy.hpp"
#include "core/weight_slice_loader.hpp"
#include "inkling2_mini_resident_backend.hpp"
#include "inkling2_mini_schedule.hpp"
#include "inkling2_mini_weight_options.hpp"
#include "strix/numeric/bf16_bits.hpp"
#include "strix/profiles/inkling2_mini.hpp"

#if defined(__HIPCC__)
#include "core/gemv_rows.hpp"
#include "core/hip_screened_head.hpp"
#include "core/lowprec_hip/q6p32.hpp"
#include "core/hip_weight_uploader.hpp"
#else
#include "cuda/core/head_argmax.cuh"
#include "cuda/core/head_screened.cuh"
#include "cuda/core/weight_uploader.hpp"
#endif

#include "strix/exec/cohort_programs.hpp"
#include "strix/head_argmax.hpp"
#include "strix/logit_rows.hpp"
#include "strix/serve/cohort_passes.hpp"
#include "strix/serve/cycle_receipt.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"
#include "strix/serve/prefill_group.hpp"
#include "strix/session/embed_splice_device.hpp"
#include "strix/exec/verify_program.hpp"
#include "strix/session/slot_rows.hpp"

#if !defined(__HIPCC__)
#include "cuda/core/step_inputs.cuh"
#endif

#include <algorithm>
#include <array>
#include <functional>
#include <bitset>
#include <chrono>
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
#include <type_traits>
#include <vector>

namespace strix::inkling2 {

namespace detail {

struct MiniPinnedLogitsDeleter {
    void operator()(float* address) const noexcept {
#if defined(__HIPCC__)
        (void)hipHostFree(address);
#else
        (void)cudaFreeHost(address);
#endif
    }
};
}  // namespace detail

// The resident upload of the Mini text weights into `storage` (plan.bytes() long) and the views bound over it: the one
// the decoder runs, shared with the operand-class fixture so that nothing in it is a second copy. On CUDA the staged
// attention tensors are then certified (the declaration the attention linears read) through the shared bounded scan:
// in chunks, no host copy of a whole tensor; no scan scratch leaves the certificate empty (three planes) and the load
// complete. The HIP load path is unchanged.
[[nodiscard]] inline MiniResidentWeights upload_mini_resident_weights(const MiniResidentWeightPlan& plan,
                                                                      std::span<std::uint8_t> storage,
                                                                      [[maybe_unused]] mini_gpu::Stream stream,
                                                                      std::span<const std::uint8_t> cold = {}) {
#if defined(__HIPCC__)
    core::HipWeightUploader uploader;
#else
    strix::cuda::core::WeightUploader uploader;
#endif
    core::WeightSliceLoader loader(uploader, {});
    auto weights = MiniResidentWeights::bind(plan, storage, {}, cold);
    loader.load_resident(plan.slices(), storage);
#if !defined(__HIPCC__)
    core::Bf16StagedScan scan;
    weights.certify_attention(scan, [&](std::span<const std::uint16_t> staged, std::span<std::uint16_t> host) {
        mini_gpu::copy(host.data(), staged.data(), staged.size_bytes(), mini_gpu::device_to_host, stream);
        mini_gpu::synchronize(stream);
    });
#endif
    return weights;
}

// One unpadded token stream, bound to the selected device and stream for its
// lifetime. All checkpoint tensors and live cache slots stay on the device.
// The owner is serial. Calls return after the stream and state commit finish.
class MiniResidentDecoder {
public:
    static constexpr unsigned kMaxVerifyRows = kMiniMaxVerifyRows;
#if defined(__HIPCC__)
    // Rows of one packed cohort decode pass (served route lever, decode_slots_served): the HIP dense rows family keeps
    // its one-row body up to gemv_rows::max_rows rows and runs the tile GEMM past it.
    static constexpr unsigned kCohortPassRows = core::gemv_rows::max_rows;
    static_assert(kCohortPassRows <= moe_core::microscaled_r1::kMaxLaunchRows);
#endif
    // Multi-row score buffers (cohort lanes, verify rows) start every row on the shared head pitch.
    static constexpr std::size_t kLogitPitch = ::strix::head::logit_row_pitch(kOutputVocabulary);
    static_assert(kLogitPitch >= kOutputVocabulary &&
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
    // bits of the greedy schedule (mini_prefill_tail_rows: the tail takes the same route forms in both schedules and
    // the enlarged chunk passes the device admission); otherwise the tail is dropped and the greedy chunks run. The
    // device chunk capacity is max_chunk_rows + the admitted tail. Only the HIP routes are qualified; CUDA keeps
    // greedy chunks.
    // served_route (the served route lever, kMiniServedCliRoute; both backends admit it): the decoder of a server that
    // runs the command line's route. Only then tail_rows is a capacity (the largest admitted tail up to
    // it, admitted_tail_capacity) from which each served or command-line call absorbs its actual remainder
    // (call_tail_rows; CUDA: none), and HIP cohorts run packed passes (decode_slots_served; a packed CUDA decoder runs
    // packed cohort rows on either route). Without it every path is the incumbent one.
    MiniResidentDecoder(const std::string& checkpoint, unsigned max_positions, unsigned max_chunk_rows,
                        bool packed_decode = false, bool step_graphs = MiniResidentBackend::default_step_graphs,
                        weight::RoleStorage storage = {}, unsigned verify_rows = 0U,
                        bool capture_draft_taps = false, unsigned decode_rows = 1U, unsigned tail_rows = 0U,
                        bool narrow_experts = false, bool controller_one_plane = false, bool served_route = false,
                        MiniLowBitRows lowbit = {}, unsigned slot_capacity = 0U,
                        bool wide_verify = false, bool explicit_packed_cohort = false,
                        kv::Form kv_form = kv::Form::bf16, unsigned kv_host_tail_rows = 0U, bool sp3_experts = false,
                        unsigned cold_layers = 0U)
        : prefill_rows_(MiniResidentBackend::checked_chunk_rows(max_chunk_rows)),
          tail_rows_((admits_served_route(served_route) ? admitted_tail_capacity : admitted_tail_rows)(
              prefill_rows_, tail_rows <= std::numeric_limits<unsigned>::max() - prefill_rows_
                  ? tail_rows : throw std::invalid_argument("Inkling 2 Mini: invalid prefill tail"))),
          decode_rows_(MiniResidentBackend::checked_chunk_rows(decode_rows)),
          slot_capacity_(std::max(decode_rows_, slot_capacity)),
          verify_limit_(mini_verify_limit(wide_verify, packed_decode)),
          max_rows_(std::max({MiniResidentBackend::checked_chunk_rows(prefill_rows_ + tail_rows_),
                              wide_verify ? verify_limit_ : std::min(verify_limit_, verify_rows), decode_rows_})),
          layout_(max_positions, max_rows_, resident_kv_form(kv_form, kv_host_tail_rows), kv_host_tail_rows),
          weight_plan_(read_plan(checkpoint, storage, lowbit, narrow_experts, sp3_experts, cold_layers)),
          weight_storage_(weight_plan_.bytes()), narrow_storage_(weight_plan_.narrow_bytes()),
          cold_storage_(weight_plan_.cold_bytes()),
          activations_(mini_resident_activation_elements(max_rows_)),
          history_backup_(session::cache_buffer_elements<float>(layout_.convolution_elements())),
          kv_backup_(mini_resident_max_kv_checkpoint_elements()), embeddings_(std::size_t{max_rows_} * kHiddenWidth),
          hidden_(embeddings_.span().size()), logits_(std::size_t{decode_rows_} * kLogitPitch),
          draft_taps_(capture_draft_taps ? MiniDSparkTapPlan::elements(max_positions) : 0U),
          tape_rows_(std::min(verify_limit_, verify_rows) > 1U ? std::min(verify_limit_, verify_rows) : 0U),
          convolution_tape_(std::size_t{tape_rows_} * layout_.convolution_row_elements()),
#if !defined(__HIPCC__)
          token_ids_(max_rows_),
#endif
          weights_(upload_weights(controller_one_plane, lowbit)),
          backend_(weights_, max_rows_, stream_.get(), packed_decode, step_graphs && !eager_kv() && cold_layers == 0U,
                   admits_served_route(served_route) || explicit_packed_cohort, lowbit.arithmetic, verify_limit_,
                   cold_layers ? std::function<void(unsigned)>{[this](unsigned layer) { load_cold_experts(layer); }}
                               : std::function<void(unsigned)>{}),
          lowbit_timing_(std::move(lowbit.timing)), served_cli_route_(admits_served_route(served_route)),
          explicit_packed_cohort_(explicit_packed_cohort),
          calibrated_decode_(lowbit.admitted != nullptr && lowbit.decode_only), greedy_(decode_rows_, kOutputVocabulary) {
#if defined(__HIPCC__)
        // EXACT screened greedy head (core/hip_screened_head.hpp) over the BF16 head: same token and status as the
        // full head. A compact head keeps its own full head.
        if ((!weights_.compact_head_bound() || weights_.bf16_bound()) && core::hip_screened_head::enabled())
            emplace_screen(1U);
        head_ = {screen_.has_value(), MiniHeadReason::hip_binding};
#endif
#if !defined(__HIPCC__)
        if (eager_kv()) cohort_policy_.enabled = false;
#endif
        cohort_context_ = max_positions;
        allocate_slots(1U);
        // A staged verify window records the input rows of every convolution stream, so a partial commit rebuilds
        // the histories by copies instead of replaying the kept rows (session::RowAppendState convolution tape).
        if (tape_rows_ != 0U) slots_.front()->bind_convolution_tape(convolution_tape_.span(), tape_rows_);
        reset_gate_session();
    }

    ~MiniResidentDecoder() {
#if defined(__HIPCC__)
        if (envcfg::flag("STRIX_DECODE_GRAPH_STATS", false)) {
            const auto report = [](const char* route, const auto& graph) {
                const auto& work = graph.submissions();
                std::fprintf(stderr, "strix-decode-graph/v1 model=inkling2-mini route=%s enabled=%d "
                             "captures=%u host_graph_launches=%llu graph_nodes=%llu graph_rows=%llu "
                             "host_graph_launches_per_graph_row=%.6f\n",
                             route, 1, graph.instantiations(), static_cast<unsigned long long>(work.launches),
                             static_cast<unsigned long long>(work.nodes), static_cast<unsigned long long>(work.rows),
                             work.rows ? static_cast<double>(work.launches) / static_cast<double>(work.rows) : 0.0);
            };
            if (backend_.step_graphs()) {
                report("plain", backend_.step_graph());
                report("verify", backend_.window_graphs());
                report("cohort", backend_.cohort_graphs());
            } else {
                std::fprintf(stderr, "strix-decode-graph/v1 model=inkling2-mini enabled=0\n");
            }
        }
#endif
        backend_.abandon_capture();
        backend_.invalidate_width_graphs();
        // The run's witness of the lever's screened route (0: no greedy pick ran screened).
        if (head_.reason == MiniHeadReason::lever) std::cerr << "inkling2 head screened picks " << screened_picks_ << '\n';
    }

    // Screened-head lever (mini_screened_head), set once after construction through configure_mini_decoder (or the
    // CUDA step program's load). CUDA: selected -> the EXACT screened head (cuda/core/head_screened.cuh) over the BF16
    // head is built now; a compact (Q8_0) head or a plane that cannot be built keeps the full head. Greedy picks that
    // return no score row then run it; host logits, score reads (materialized on the first read), verify rows and
    // cohort programs keep the full head. HIP keeps its own binding (built with the decoder unless
    // STRIX_SCREENED_HEAD=0) and ignores the lever. Returns the effective head; prints the "inkling2 head" line.
    MiniHead set_screened_head(bool selected) {
#if defined(__HIPCC__)
        static_cast<void>(selected);
#else
        backend_.abandon_capture();
        backend_.invalidate_width_graphs();
        screened_graph_ = false;
        screen_.reset();
        head_ = mini_select_head(selected, [&] { return build_screen(); });
#endif
        std::cerr << "inkling2 head " << mini_head_field(head_);
        if (head_.screened && screen_) std::cerr << " plane_mib " << (screen_->device_bytes() >> 20U);
        std::cerr << '\n';
        return head_;
    }
    [[nodiscard]] MiniHead head() const noexcept { return head_; }
    // Device bytes of the plane the lever built (0: none; HIP's own binding is not the lever's and reports 0), for the
    // served slot budget (mini_serve_kv_slots): the plane stays only when it costs no KV slot.
    [[nodiscard]] std::uint64_t screen_device_bytes() const noexcept {
        return head_.reason == MiniHeadReason::lever && screen_ ? screen_->device_bytes() : 0U;
    }
    // Frees the lever's plane before the first served pick (the full head picks the same tokens).
    void release_screen() {
        if (head_.reason != MiniHeadReason::lever) return;
        backend_.abandon_capture();
        backend_.invalidate_width_graphs();
        screened_graph_ = false;
        screen_.reset();
        head_ = {false, MiniHeadReason::kv_slot};
        std::cerr << "inkling2 head " << mini_head_field(head_) << '\n';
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
        backend_.abandon_step_capture();  // the verify window programs stay (prewarm_window_programs)
        return append_prefill(slots_.front()->state(), prompt, true, logits);
    }

    // Pair prefill stage on a visit cut (apps/inkling2_mini_pair_main.hip over strix/pair/first_token.hpp
    // prefill_relay): contiguous appends run visits [first, last) only. A stage after the first finds its window's seam
    // images (mini_seam_layout(first)) in seam_arena(); a stage before the last leaves them there and projects no head.
    // Each window is the one-node chunk (layers::windows with prefill_tail_for), so every visit sees the same rows.
    void set_visit_range(unsigned first, unsigned last) {
        if (first >= last || last > kLogicalVisits) throw std::invalid_argument("Inkling 2 Mini: invalid visit range");
        visit_first_ = first;
        visit_last_ = last;
    }
    [[nodiscard]] unsigned prefill_tail_for(std::size_t prompt) const noexcept {
        return served_cli_route_ ? call_tail_rows(prompt) : tail_rows_;
    }
    [[nodiscard]] unsigned prefill_window(std::span<const unsigned> ids, bool pick) {
        backend_.abandon_step_capture();
        auto& state = slots_.front()->state();
        validate_inputs(state, ids, {});
        if (pick && visit_last_ != kLogicalVisits) throw std::logic_error("Inkling 2 Mini: only the last stage picks");
        return append(state, ids, pick, {});
    }
    // One device running the next stage of the same window (self-cut identity): the frontier steps back over it.
    void reopen_window(unsigned rows) {
        if (visit_last_ == kLogicalVisits) throw std::logic_error("Inkling 2 Mini: the last stage ends the window");
        slots_.front()->state().reopen_last(rows);
    }
    // Device arena of the activation images (image i of a window of `rows` rows at i * rows * kHiddenWidth floats).
    [[nodiscard]] float* seam_arena() noexcept { return activations_.span().data(); }
    void synchronize() { mini_gpu::synchronize(stream_.get()); }
    [[nodiscard]] auto stream() { return stream_.get(); }
    [[nodiscard]] unsigned committed() { return slots_.front()->state().committed(); }
    // One visit's persistent state (session::visit_state_regions at the committed frontier) to / from host bytes.
    [[nodiscard]] std::uint64_t visit_state_bytes(unsigned visit, bool live_ring_only = true) {
        return session::visit_state_bytes(layout_, mini_schedule().at(visit), committed(), live_ring_only);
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
        const auto& layout = layout_.visit(mini_schedule().at(visit));
        auto& slot = *slots_.front();
        const auto planes = slot.planes();
        const auto history = slot.history();
        const std::size_t kv = std::size_t(layout.kv_elements());
        const std::vector<std::uint16_t> nan_kv(kv, std::uint16_t{0xffffU});
        mini_gpu::copy(planes.keys.data() + layout.kv_offset, nan_kv.data(), kv * sizeof(std::uint16_t), mini_gpu::host_to_device, stream_.get());
        mini_gpu::copy(planes.values.data() + layout.kv_offset, nan_kv.data(), kv * sizeof(std::uint16_t), mini_gpu::host_to_device, stream_.get());
        for (std::size_t s = 0; s < layout.convolution_offsets.size(); ++s) {
            const std::vector<float> nan_rows(std::size_t(layout.convolution_elements(s)), std::numeric_limits<float>::quiet_NaN());
            mini_gpu::copy(history.data() + layout.convolution_offsets[s], nan_rows.data(), nan_rows.size() * sizeof(float),
                           mini_gpu::host_to_device, stream_.get());
            mini_gpu::synchronize(stream_.get());
        }
        mini_gpu::synchronize(stream_.get());
    }

    // Prefill whose `splice` rows (e.g. the projected rows of an image) replace the looked-up rows. They pass
    // embed_norm like the token rows: the checkpoint keeps the table and proj_out rows unit-norm and puts the
    // channel profile only in the embed_norm gain. Text rows keep their arithmetic; an empty splice is prefill().
    [[nodiscard]] unsigned prefill_spliced(std::span<const unsigned> prompt, const session::EmbedSplice& splice,
                                   std::span<float> logits = {}) {
        if (splice.empty()) return prefill(prompt, logits);
        backend_.abandon_step_capture();
        auto& state = slots_.front()->state();
        validate_inputs(state, prompt, logits);
        splice.validate(prompt.size(), kHiddenWidth);
        if (splice.format != session::EmbedRowFormat::bf16)
            throw std::invalid_argument("Inkling 2 Mini: provided rows must be BF16");
        return state.append_sequence(prompt, [&](std::span<const unsigned> chunk, bool last) {
            // The chunk's first prompt row from the chunk itself, not from what the session committed so far.
            const auto first = static_cast<std::uint64_t>(chunk.data() - prompt.data());
            const auto part = splice.slice(first, first + chunk.size());
            return append(state, chunk, last, last ? logits : std::span<float>{}, MiniAppendKind::prefill, {}, &part);
        }, prefill_rows_, served_cli_route_ ? call_tail_rows(prompt.size()) : tail_rows_);
    }

    [[nodiscard]] unsigned decode(unsigned token, std::span<float> logits = {}) try {
        auto& state = slots_.front()->state();
        const std::span<const unsigned> ids{&token, 1U};
        validate_inputs(state, ids, logits);
        return append(state, ids, true, logits, MiniAppendKind::decode);
    } catch (...) {
        backend_.abandon_capture();
        throw;
    }

    // Independent serving lanes. Slot 0 is also the single-session slot used by
    // prefill/decode/verify above. The opt-in mixed route adds bounded tap planes to its other slots.
    [[nodiscard]] std::uint64_t slot_bytes() const {
        const auto tap_bytes = MiniDSparkTapPlan::elements(cohort_tap_rows_) * sizeof(std::uint16_t);
        const auto draft_bytes = cohort_tap_rows_ == 0U ? 0U :
            mini_dspark_context_bytes(cohort_tap_rows_);
        return layout_.device_kv_bytes() + layout_.convolution_bytes() +
               slot_tape_elements() * sizeof(float) + tap_bytes + draft_bytes;
    }
    [[nodiscard]] std::uint64_t slot_host_kv_bytes() const { return layout_.host_kv_bytes(); }
    // slot_bytes() of a decoder built for the held-back served route (no tail, no verify rows, so no slot tapes) at
    // `chunk` prefill rows and `decode_rows` lanes, before it is built (the served chunk ladder's host bound).
    [[nodiscard]] static std::uint64_t held_back_slot_bytes(unsigned max_positions, unsigned chunk,
                                                           unsigned decode_rows, kv::Form form = kv::Form::bf16,
                                                           unsigned kv_host_tail_rows = 0U) {
        const auto rows = std::max(MiniResidentBackend::checked_chunk_rows(chunk),
                                   MiniResidentBackend::checked_chunk_rows(decode_rows));
        const MiniSessionStatePlan layout(max_positions, rows, resident_kv_form(form, kv_host_tail_rows),
                                          kv_host_tail_rows);
        return layout.device_kv_bytes() + layout.convolution_bytes();
    }

    void allocate_slots(unsigned slots) {
        if (slots == 0U || slots > slot_capacity_) throw std::invalid_argument("invalid Mini slot count");
        slots_.reserve(slots);
        while (slots_.size() < slots) slots_.push_back(std::make_unique<Slot>(layout_));
        while (cohort_tap_rows_ != 0U && slot_draft_taps_.size() + 1U < slots_.size())
            slot_draft_taps_.push_back(std::make_unique<mini_gpu::Buffer<std::uint16_t>>(
                MiniDSparkTapPlan::elements(cohort_tap_rows_)));
        if (cohort_tap_rows_ != 0U) slot_sequences_.resize(slots_.size());
        bind_slot_tapes();
        if (!slot_directory_.span().empty()) publish_slot_directory();
    }

    void set_cohort_draft_taps(unsigned rows) {
        if (slots_.size() > 1U) throw std::logic_error("set per-slot taps before allocating slots");
        cohort_tap_rows_ = rows;
    }

    [[nodiscard]] unsigned cohort_draft_tap_rows() const noexcept { return cohort_tap_rows_; }

    [[nodiscard]] bool cohort_draft_ready(unsigned slot, std::uint64_t position) const {
        if (cohort_tap_rows_ == 0U || position == 0U || position > cohort_tap_rows_ || slot >= slots_.size())
            return false;
        const auto* state = slots_[slot]->active_state();
        return state && !state->poisoned() && state->committed() == position &&
               (slot != 0U || slot0_taps_complete());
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
            mini_gpu::copy(image.data() + offset, region.data(), region.size(), mini_gpu::device_to_host, stream_.get());
        });
        return image;
    }

    bool restore_slot_checkpoint(unsigned slot, std::uint64_t rows, std::span<const std::uint8_t> image) {
        if (image.empty() || image.size() != slot_checkpoint_bytes(slot, rows)) return false;
        transfer_slot_checkpoint(slot, static_cast<unsigned>(rows), [&](std::span<std::byte> region, std::size_t offset) {
            mini_gpu::copy(region.data(), image.data() + offset, region.size(), mini_gpu::host_to_device, stream_.get());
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
    // the command line's verify arithmetic (append, MiniAppendKind::verify: every row on its one-row decode body), and
    // under the verify rows lever every slot binds its own convolution tape (a partial commit is copies, no replay).
    // One window is staged at a time (the decoder's one checkpoint workspace). Off: one row per lane, as before.
    // Declined (returns false) where the window rows would not run the one-row decode's target arithmetic (backend
    // lowbit_applies: a dual BF16 / low-bit image decodes and verifies on the low-bit copies, so it keeps its windows).
    bool set_slot_windows(bool enabled) {
        if (slots_.size() > 1U) throw std::logic_error("set slot windows before allocating slots");
        const bool same_target = backend_.lowbit_applies(MiniAppendKind::decode, 1U) ==
                                 backend_.lowbit_applies(MiniAppendKind::verify, max_verify_rows());
        slot_windows_ = enabled && max_verify_rows() > 1U && same_target;
        if (slot_windows_) {
            // The window's score and pick scratch exists before the slots are budgeted (the KV slot count reads the
            // free memory after it), not at the first window.
            if (!verify_logits_) verify_logits_.emplace(std::size_t{max_verify_rows()} * kLogitPitch);
            if (!verify_greedy_) verify_greedy_.emplace(max_verify_rows(), kOutputVocabulary);
        } else {
            backend_.invalidate_window_graphs();
            verify_greedy_.reset();  // a server without windows never stages one (the single-session route is not served)
            verify_logits_.reset();
        }
        return slot_windows_;
    }
    [[nodiscard]] std::uint32_t max_slot_window() const { return slot_windows_ ? max_verify_rows() : 1U; }
    // The staged window shares the slot appends' history checkpoint (session/kv_row_append.hpp): an eager one-row
    // append on another slot would overwrite it, so a window runs alone (serve::FixedKvCohort refuses a mixed verify).
    [[nodiscard]] bool slot_window_alone() const noexcept { return true; }

    void stage_slot_window(std::uint32_t slot, std::span<const std::uint32_t> ids, std::span<std::uint32_t> top) {
        if (!slot_windows_ || ids.size() < 2U || ids.size() > max_verify_rows() || top.size() != ids.size())
            throw std::invalid_argument("invalid Mini served verify window");
        // The staged slot is tracked here: an idle slot holds no state to ask (device ticket t1 try 2).
        if (staged_window_) throw std::logic_error("Mini served verify: one staged window at a time");
        auto& state = slots_.at(slot)->state();
        validate_inputs(state, ids, {});
        last_logit_rows_ = 0U;  // the window's score rows are not a decode_slots window
        const auto picks = std::span(verify_top_).first(ids.size());
        (void)append(state, ids, true, {}, MiniAppendKind::verify, picks);
        staged_window_ = slot;
        std::ranges::copy(picks, top.begin());
    }

    // Keeps the window's leading `keep` rows (0 discards it); `ids` are the staged window's tokens.
    void commit_slot_window(std::uint32_t slot, std::span<const std::uint32_t> ids, std::uint32_t keep) {
        auto& state = slots_.at(slot)->state();
        if (staged_window_ != slot || !state.staged() || keep > ids.size())
            throw std::logic_error("invalid Mini served verify commit");
        staged_window_.reset();
        state.commit_staged(backend_, keep, [&](unsigned kept) {
            (void)append(state, ids.first(kept), kept == 1U, {}, MiniAppendKind::verify);
        });
    }

    // Mixed verify pass (serve::FixedKvCohort kMixed): the windows (and one-row greedy lanes) of several slots staged in
    // packed passes of at most decode_rows_ rows, each lane whole inside one pass. A pass is ONE session::stage_batch
    // over its lanes (each lane its own checkpoint images, so each keeps its own prefix at commit) and one packed forward
    // (run_batch: every row on the cohort decode body, each lane's attention and convolutions on its own state), so the
    // dense and expert weights are read once per pass for every lane's rows. Lane bits = its lone window's (the cohort
    // decode's row invariance). HIP only binds this pass with the packed decode body.
    [[nodiscard]] std::uint32_t max_mixed_rows() const noexcept {
#if defined(__HIPCC__)
        // The packed verify body keeps the one-row dense order up to this
        // width. Wider explicit slot counts keep plain split rounds.
        return slot_windows_ && backend_.packed_decode() && decode_rows_ <= kCohortPassRows ? decode_rows_ : 0U;
#else
        return slot_windows_ ? std::max(decode_rows_, slot_capacity_) : 0U;
#endif
    }
    [[nodiscard]] bool mixed_slot_scores_supported() const noexcept {
#if defined(__HIPCC__)
        return max_mixed_rows() > 1U;
#else
        return false;
#endif
    }
    [[nodiscard]] serve::CohortVerifyWork mixed_slot_work() const noexcept { return mixed_slot_work_; }
    void stage_slot_rows(std::span<const ::strix::session::SlotRows> lanes, std::span<const std::uint32_t> tokens,
                         std::span<std::uint32_t> top, bool reads_scores = false) {
        std::size_t total = 0;
        for (const auto& lane : lanes) {
            if (lane.rows == 0U || lane.rows > max_slot_window()) throw std::invalid_argument("invalid Mini mixed lane");
            total += lane.rows;
        }
        if (!slot_windows_ || lanes.empty() || total != tokens.size() || top.size() != total || total > max_mixed_rows())
            throw std::invalid_argument("invalid Mini mixed verify");
        if (reads_scores && !mixed_slot_scores_supported())
            throw std::invalid_argument("Mini mixed verify cannot retain score rows");
        if (staged_window_) throw std::logic_error("Mini mixed verify: a window is staged");
        last_logit_rows_ = 0U;
        settle_pending_scores(false);
        pending_scores_ = {};
        if (mixed_history_.size() < slot_capacity_) {
            mixed_history_.resize(slot_capacity_);
            mixed_kv_.resize(slot_capacity_);
        }
        ++mixed_calls_;
        mixed_rows_ += total;
        mixed_lanes_ += lanes.size();
        if (mixed_calls_ == 1U || mixed_calls_ % 64U == 0U)
            std::fprintf(stderr, "Inkling mixed pass calls=%llu lanes=%llu rows=%llu passes=%llu\n",
                         static_cast<unsigned long long>(mixed_calls_), static_cast<unsigned long long>(mixed_lanes_),
                         static_cast<unsigned long long>(mixed_rows_), static_cast<unsigned long long>(mixed_passes_));
        mixed_slot_work_ = {};
        std::size_t lane = 0, row = 0;
        try {
            while (lane < lanes.size()) {
                std::size_t end = lane, rows = 0;
                while (end < lanes.size() && rows + lanes[end].rows <= decode_rows_) rows += lanes[end++].rows;
                if (end == lane) throw std::logic_error("Mini mixed window exceeds the physical pass");
                mixed_pass(lanes.subspan(lane, end - lane), tokens.subspan(row, rows), top.subspan(row, rows),
                           reads_scores);
                lane = end;
                row += rows;
            }
        } catch (...) {
            try {
                commit_slot_rows(lanes, tokens, std::vector<std::uint32_t>(lanes.size()));
            } catch (...) {
                for (const auto& group : lanes)
                    if (auto* state = slots_.at(group.slot)->active_state()) state->poison();
            }
            throw;
        }
        if (reads_scores) last_logit_rows_ = static_cast<unsigned>(total);
    }
    void commit_slot_rows(std::span<const ::strix::session::SlotRows> lanes, std::span<const std::uint32_t> tokens,
                          std::span<const std::uint32_t> keep) {
        if (keep.size() != lanes.size()) throw std::logic_error("invalid Mini mixed commit");
        std::size_t row = 0;
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto ids = tokens.subspan(row, lanes[i].rows);
            row += lanes[i].rows;
            auto& state = slots_.at(lanes[i].slot)->state();
            if (!state.staged()) continue;  // a pass that failed retired its lanes (poisoned): nothing staged
            if (keep[i] > ids.size()) throw std::logic_error("invalid Mini mixed commit");
            state.commit_staged(backend_, keep[i], [&](unsigned kept) {
                (void)append(state, ids.first(kept), kept == 1U, {}, MiniAppendKind::verify);
            });
        }
    }

    // Served prompt route (serve::FixedKvCohort reads it once, at its construction): emits-first (prefill_slot_first)
    // where the decoder was built with the served route lever, or while a W4A4 expert
    // class is bound (the final prompt token is then a prefill row on both entry points, so a served lane quantises
    // exactly the prompt rows of the command line); else the incumbent held-back route (prefill_slot).
    // A calibrated decode-only image (the TURBO low-bit row) takes the same form: the final prompt token is a BF16
    // prefill row on both entry points, never a compact decode row on the server alone (mini_served_prompt_emits_first).
    [[nodiscard]] bool prefill_emits_first() const noexcept {
        return mini_served_prompt_emits_first(served_cli_route_, backend_.moe_w4a4_bound(), calibrated_decode_);
    }
    // The decode expert form this decoder was built with (packed or grouped), for receipts and fixtures.
    [[nodiscard]] bool packed_decode() const noexcept { return backend_.packed_decode(); }

    // FixedKvCohort leases the decoder's one workspace. A prompt call may
    // span multiple physical chunks, each using the same scratch. Slots own
    // their KV, convolution history and verify tapes.
    [[nodiscard]] unsigned prefill_scratch_capacity() const noexcept { return prefill_rows_ + tail_rows_; }
    [[nodiscard]] std::size_t prefill_scratch_rows(std::size_t tokens) const noexcept {
        return std::min(tokens, std::size_t{prefill_scratch_capacity()});
    }
    [[nodiscard]] bool prefill_scratch_ready() const {
        // Successful prefills already synchronize before committing. This
        // fence also covers failure after queueing work, such as a slot reset
        // followed by a validation failure before the first chunk ran.
        mini_gpu::synchronize(stream_.get());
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
    // Grouped emits-first prefill (serve::FixedKvCohort::prefill_group, serve::plan_prefill_group): whole waiting prompts
    // run their layers as ONE work, so every dense matrix and routed expert is read once for all members' rows.
    //  - A member is exactly one solo call chunk (rows <= the call chunk, no tail rule splits it) and has more than
    //    kMiniGroupSoloRows rows (its solo pass takes the tile body, as the group's pass does); route class 1 = alone.
    //  - Members are packed whole, in order, into passes of at most one call chunk (mini_group_pass_members); each pass is
    //    one packed forward (the decode lanes' append_batch) of kind prefill. Each member's attention stage runs as its own
    //    solo chunk (MiniResidentBackend::attention_batch), its convolution histories and KV rows are its own, and its
    //    first id comes from the one-row head of its last row, the head its solo call's last chunk runs (screened pick
    //    where that one is screened, else the full softcap head + greedy), read after the pass completed.
    //  - Score row r of the call is member r's last row (read_slot_logits(r)); a screened pick defers it like a lone pick.
    //  - Refused (capacity members 0) wherever a prompt row is not the EXACT BF16 row of the solo call: a per-chunk low-bit
    //    arithmetic choice, compact prompt weights, the integer prefill class, a narrow expert image, DSpark taps, the
    //    held-back route (mini_group_refusal; the same rule on HIP and CUDA).
    // Route class 2: a whole prompt of `rows` rows whose served prompt policy selects the integer prefill class (TURBO
    // inside its band). Its solo call runs that class, so it is never grouped (rejected_class_mask): a group member is
    // always an EXACT BF16 row, and the policy each member applies before the group call cannot turn the class on.
    void set_prompt_integer_rows(std::function<bool(std::uint64_t, std::uint64_t)> rule) {
        prompt_integer_rows_ = std::move(rule);
    }
    [[nodiscard]] std::uint32_t prefill_route_class(std::uint64_t rows, std::uint64_t positions = 0U) const {
        return mini_group_route_class(rows) | (prompt_integer_rows_ && prompt_integer_rows_(rows, positions) ? 2U : 0U);
    }
    void set_group_refuse_draft_taps(bool refuse) noexcept { group_refuse_draft_taps_ = refuse; }

    [[nodiscard]] serve::PrefillGroupCapacity prefill_group_capacity() const noexcept {
        serve::PrefillGroupCapacity capacity;
        if (const char* why = group_refusal()) {
            capacity.members = 0U;
            capacity.reason = why;
            return capacity;
        }
        capacity.members = decode_rows_;
        capacity.rows = std::uint64_t{kMiniGroupPasses} * prefill_rows_;
        capacity.member_rows = prefill_rows_;
        capacity.rejected_class_mask = 1U | 2U;  // mini_group_route_class: alone only; 2: the integer prefill class
        capacity.passes = kMiniGroupPasses;
        capacity.reason = "bf16-tile-rows";
        return capacity;
    }
    void prefill_group_first(std::span<const unsigned> slots, std::span<const std::span<const unsigned>> prompts,
                             std::span<unsigned> tops) {
        if (const char* why = group_refusal())
            throw std::logic_error(std::string("Inkling 2 Mini: grouped prefill refused: ") + why);
        if (backend_.prefill_iu4_selected() || backend_.moe_w4a4_bound() || backend_.dense_a4w4_selected())
            throw std::logic_error("Inkling 2 Mini: grouped prefill requires the BF16 prompt route");
        const std::size_t members = slots.size();
        if (members < 2U || members != prompts.size() || members != tops.size() || members > decode_rows_)
            throw std::invalid_argument("Inkling 2 Mini: invalid prompt group size");
        std::vector<std::size_t> rows(members);
        for (std::size_t m = 0; m < members; ++m) {
            rows[m] = prompts[m].size();
            if (rows[m] <= kMiniGroupSoloRows || rows[m] > prefill_rows_)
                throw std::logic_error("Inkling 2 Mini: a group member must be one solo chunk of more than the tight rows");
            if (std::ranges::find(slots.first(m), slots[m]) != slots.begin() + static_cast<std::ptrdiff_t>(m))
                throw std::invalid_argument("Inkling 2 Mini: duplicate slot in a prompt group");
        }
        const auto passes = mini_group_pass_members(rows, prefill_rows_);
        for (std::size_t m = 0; m < members; ++m) {
            reset_slot(slots[m]);
            validate_inputs(slots_.at(slots[m])->state(), prompts[m], {});
        }
        // The grouped passes store no DSpark taps: a slot-0 member's plane stays short for this sequence (the lone lane
        // then drafts lookup-only); a group means several live lanes, where no lane speculates.
        taps_skip_group(slots);
        last_logit_rows_ = 0U;
        pending_scores_ = {};  // every forward below rewrites hidden_ (a lone prefill drops it the same way)
        if (!group_heads_) group_heads_.emplace(std::size_t{decode_rows_} * kHiddenWidth);
        backend_.set_step_token(std::nullopt);
        // The prompt head is the lone prefill's: pick_next on the call's last row, no host scores, kind prefill.
        const bool screened = !backend_.lowbit_applies(MiniAppendKind::prefill, kMiniGroupSoloRows + 1U) &&
            mini_screened_pick(head_.reason, screen_.has_value(), MiniAppendKind::prefill, true, false, false);
        std::size_t first = 0;
        for (const auto count : passes) {
            groups_.clear();
            pass_ids_.clear();
            unsigned total = 0;
            for (std::size_t m = first; m < first + count; ++m) {
                auto& state = slots_.at(slots[m])->state();
                groups_.push_back({&state, {state.committed(), static_cast<unsigned>(rows[m])}});
                pass_ids_.insert(pass_ids_.end(), prompts[m].begin(), prompts[m].end());
                total += static_cast<unsigned>(rows[m]);
            }
            const auto embeddings = embeddings_.span().first(std::size_t{total} * kHiddenWidth);
            const auto hidden = hidden_.span().first(embeddings.size());
            try {
                MiniResidentForward forward(backend_, workspace());
                forward.append_batch(groups_, total, embeddings, hidden, [&] {
                    embed(pass_ids_, embeddings, total, MiniAppendKind::prefill);
                }, [](MiniConstRows) {}, [] {});
            } catch (...) {
                backend_.abandon_capture();
                throw;
            }
            std::size_t at = 0;
            for (std::size_t m = first; m < first + count; ++m) {
                at += rows[m];
                const float* input = hidden_.data() + (at - 1U) * kHiddenWidth;
                mini_gpu::copy(group_heads_->data() + m * kHiddenWidth, input, std::size_t{kHiddenWidth} * sizeof(float),
                               mini_gpu::device_to_device, stream_.get());
                if (screened) {
#if defined(__HIPCC__)
                    greedy_.enqueue_produced([&](HipGreedyRowsReply* reply) {
                        backend_.check(screen_->enqueue(input, reply, stream_.get()));
                    });
#else
                    greedy_.enqueue_produced([&](std::uint32_t* device_token) {
                        return screen_->enqueue(input, ::strix::cuda::core::head_argmax::EmitIndexOrNone{device_token},
                                                stream_.get());
                    }, stream_.get());
#endif
                    note_screened_pick();
                } else {
                    const auto row_scores = logits_.span().subspan(
                        ::strix::head::logit_row_offset(static_cast<unsigned>(m), kLogitPitch), kOutputVocabulary);
                    project_head(input, row_scores, true);
                    greedy_.enqueue(row_scores, stream_.get());
                }
                mini_gpu::synchronize(stream_.get());
                tops[m] = checked_token(greedy_, 0U);
            }
            first += count;
        }
        last_logit_rows_ = static_cast<unsigned>(members);
        if (screened) pending_scores_ = {group_heads_->data(), static_cast<unsigned>(members), logits_.data()};
    }
    // Admitted tail capacity (serve::CohortBackend::prompt_tail_rows), the cut rule of served pieces and the first
    // chunk of one prefill call (prompt_piece_rule / prompt_call_chunk).
    [[nodiscard]] unsigned prefill_tail_rows() const noexcept { return tail_rows_; }
    // Pieces cut on the command line's route and on the held-back route of a chunk-invariant backend (CUDA,
    // mini_prefill_piece_rule); never while a bit-changing prefill row is bound (a W4A4 expert class, a calibrated or
    // narrow expert image): those prompts run whole calls.
    [[nodiscard]] serve::PromptPieceRule prefill_piece_rule() const noexcept {
#if defined(__HIPCC__)
        constexpr bool hip = true;
#else
        constexpr bool hip = false;
#endif
        if (!served_cli_route_ && (prefill_emits_first() || weight_plan_.narrow_bytes() != 0U)) return {};
        return mini_prefill_piece_rule(hip, served_cli_route_);
    }
    // The prompt chunk this decoder was built with (its row-scaled workspaces and KV rings hold it).
    [[nodiscard]] unsigned prefill_chunk_rows() const noexcept { return prefill_rows_; }
    [[nodiscard]] std::uint64_t prefill_call_chunk_rows(std::uint64_t rows) const noexcept {
        if (!served_cli_route_) return rows;  // the incumbent route: one call is one slice
        return mini_call_first_chunk(rows, prefill_rows_, call_tail_rows(static_cast<std::size_t>(rows)));
    }

#if !defined(__HIPCC__)
    [[nodiscard]] MiniResidentBackend& step_program_backend() noexcept { return backend_; }
    [[nodiscard]] const MiniResidentWeights& step_program_weights() const noexcept { return weights_; }
    [[nodiscard]] MiniResidentSessionState& step_program_state() noexcept { return slots_.front()->state(); }
    [[nodiscard]] MiniResidentForwardWorkspace step_program_workspace() noexcept {
        return workspace();
    }
    [[nodiscard]] std::span<float> step_program_embeddings() noexcept { return embeddings_.span().first(kHiddenWidth); }
    [[nodiscard]] std::span<float> step_program_hidden() noexcept { return hidden_.span().first(kHiddenWidth); }
    // Verify window programs (MiniResidentBackend::try_window_graph): the device identity fixture
    // (tests/inkling2/mini_window_program_device_fixture.hpp, q52r) proves every stage of the captured window equal to
    // the eager verify pass for the EXACT levers; the owner (the CUDA CLI) turns them on for that profile. Off, every
    // staged verify window runs eagerly.
    void set_window_programs(bool enabled) noexcept { window_programs_ = enabled && !eager_kv(); }
    [[nodiscard]] bool window_programs() const noexcept { return window_programs_; }
    // Capture the verify window program of every width 2..max_verify_rows() before the first request (load time, slot 0
    // empty): the first window of a width otherwise captures inside the timed decode (+18..+28 ms per width on the RTX
    // PRO, q53), and those one-time walls steered the arbiter's probe episodes (the q53 / q60 collapses, the q62 prose
    // deficit). Each width runs one staged window of token 0 at position 0 through the program route, then the slot is
    // reset (fresh frontier, histories cleared; the prompt overwrites the rows and taps it wrote). The head form is
    // settled first as the greedy one-row decode step would settle it, so that step does not drop the programs again.
    // Returns the number of widths captured (0: programs off, graphs off, or not at load).
    unsigned prewarm_window_programs() {
#if !defined(__HIPCC__)
        auto& state = slots_.front()->state();
        if (!window_programs_ || !backend_.step_graphs() || state.committed() != 0U || state.staged()) return 0U;
        const bool screened = !backend_.lowbit_applies(MiniAppendKind::decode, 1U) &&
            mini_screened_pick(head_.reason, screen_.has_value(), MiniAppendKind::decode, true, false, false);
        if (screened != screened_graph_) {
            backend_.abandon_capture();
            screened_graph_ = screened;
        }
        const auto before = backend_.window_graphs().instantiations();
        const std::array<unsigned, kMiniWideVerifyRows> ids{};
        for (unsigned rows = 2U; rows <= max_verify_rows(); ++rows) {
            (void)forward_rows(ids.data(), rows, LogitRows::all);
            reset_slot(0U);
        }
        mini_gpu::synchronize(stream_.get());
        return backend_.window_graphs().instantiations() - before;
#else
        return 0U;
#endif
    }
    // Verify window programs captured over this decoder's lifetime (prewarm included): a count that does not grow during
    // a timed decode shows that no capture wall entered it.
    [[nodiscard]] unsigned window_program_captures() const noexcept {
#if !defined(__HIPCC__)
        return backend_.window_graphs().instantiations();
#else
        return 0U;
#endif
    }
    // The final hidden rows of the last append (device rows, the head inputs) and the DSpark tap plane (device, every
    // position): read-only views for the window program identity fixture.
    [[nodiscard]] std::span<const float> last_hidden_rows(unsigned rows) const {
        return hidden_.span().first(std::size_t{rows} * kHiddenWidth);
    }
    [[nodiscard]] std::span<const std::uint16_t> draft_tap_plane() const noexcept { return draft_taps_.span(); }
    [[nodiscard]] std::span<float> step_program_logits() noexcept { return logits_.span().first(kOutputVocabulary); }
    [[nodiscard]] core::ResidentGreedy& step_program_greedy() noexcept { return greedy_; }
    // The lever's screened head (nullptr: the full head) and the count of a step the program picked through it.
    [[nodiscard]] const Screen* step_program_screen() const noexcept {
        return head_.reason == MiniHeadReason::lever && screen_ ? &*screen_ : nullptr;
    }
    void step_program_screened_pick() { note_screened_pick(); }
#endif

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
                      bool reads_scores = true) {
        decode_slot_work_ = {};
#if !defined(__HIPCC__)
        split_score_rows_ = 0U;
        if (slots.size() > decode_rows_ && slot_capacity_ > decode_rows_) {
            decode_split_slots(slots, ids, top);
            return;
        }
#endif
#if defined(__HIPCC__)
        // The explicit form shares the packed passes without changing prompt admission.
        if (served_cli_route_ || explicit_packed_cohort_) {
            decode_slots_served(slots, ids, top, reads_scores);
            return;
        }
#endif
        if (slots.empty() || slots.size() != ids.size() || slots.size() != top.size() || slots.size() > decode_rows_)
            throw std::invalid_argument("Inkling 2 Mini: invalid decode batch size");

        decode_slot_work_.physical_rows = decode_slot_work_.max_pass_rows = static_cast<unsigned>(slots.size());
        decode_slot_work_.passes = 1U;
#if !defined(__HIPCC__)
        decode_slot_work_.eager = 1U;
#endif
        last_logit_rows_ = 0U;
        pending_scores_ = {};  // every forward below rewrites hidden_
        groups_.clear();
        for (std::size_t row = 0; row < slots.size(); ++row) {
            auto& state = slots_.at(slots[row])->state();
            validate_inputs(state, ids.subspan(row, 1U), {});
            groups_.push_back({&state, {state.committed(), 1U}});
        }
#if !defined(__HIPCC__)
        // A cohort decode program per width (captured once, replayed for any slots and positions). The lone
        // slot-0 lane keeps its one-row step graph. The program stores no DSpark taps: with taps captured, a slot-0
        // row decoded inside it leaves slot 0's tap plane short of its frontier (slot0_taps_complete() false until
        // the slot's next sequence), so the cohort keeps its programs and slot 0 drafts without the model afterwards.
        if (!(slots.size() == 1U && slots.front() == 0U)) {
            const auto width = cohort_policy_.width(static_cast<std::uint32_t>(slots.size()), decode_rows_);
            if (width != 0U) {
                taps_skip_group(slots);
                decode_cohort(slots, ids, top, width, reads_scores);
                return;
            }
        }
#endif
        if (groups_.size() == 1U) {
            top[0] = append(*groups_[0].state, ids.first(1U), true, {}, MiniAppendKind::decode, {}, nullptr, reads_scores);
            last_logit_rows_ = 1U;  // the head scores of a lone lane stay in row 0
            return;
        }
        taps_skip_group(slots);

        const auto rows = static_cast<unsigned>(ids.size());
        const auto embeddings = embeddings_.span().first(ids.size() * kHiddenWidth);
        const auto hidden = hidden_.span().first(embeddings.size());
        const auto logits = logits_.span().first(::strix::head::logit_rows_elements(rows, kOutputVocabulary, kLogitPitch));
        // Verify routing gives each packed row the decode MoE and attention arithmetic.
        const auto kind = rows <= kMaxVerifyRows ? MiniAppendKind::verify : MiniAppendKind::decode;
        // Verify rows level 2: lanes whose scores nobody reads pick through the lanes form of the EXACT screened head
        // (one plane read for the cohort, each lane with its one-row token and status). Their score rows are recomputed
        // on a read all the same (materialize_scores): the lanes' head inputs stay in hidden_.
#if defined(__HIPCC__)
        // Cohort weights follow decode admission even when the packed kernels use verify geometry.
        const bool lanes_screened = !backend_.lowbit_applies(MiniAppendKind::decode, rows) &&
                                    verify_lanes_pick_ && !reads_scores && rows > 1U && rows <= verify_screen_lanes();
#endif
        select_lowbit_cohort(groups_, rows);
        MiniResidentForward forward(backend_, workspace());
        const auto batch = [&] {
            forward.append_batch(groups_, rows, embeddings, hidden, [&] {
                embed(ids, embeddings, rows, kind, rows);
            }, [&](MiniConstRows output) {
#if defined(__HIPCC__)
                if (lanes_screened) {
                    greedy_.enqueue_produced_rows(rows, [&](HipGreedyRowsReply* replies) {
                        return screen_->enqueue_lanes(output.data(), rows, kHiddenWidth, replies, stream_.get());
                    });
                    return;
                }
#endif
                for (unsigned row = 0; row < rows; ++row)
                    project_head(output.data() + std::size_t{row} * kHiddenWidth,
                                 logits.subspan(::strix::head::logit_row_offset(row, kLogitPitch), kOutputVocabulary), true);
                greedy_.enqueue_rows(logits, rows, kLogitPitch, stream_.get());
            }, [&] {
                for (std::size_t row = 0; row < top.size(); ++row) (void)checked_token(greedy_, row);
            }, [&](auto& work) {
#if defined(__HIPCC__)
                submit_hip_cohort(slots, ids, groups_, kind, rows, work);
#else
                work();
#endif
            });
        };
        batch();
        for (std::size_t row = 0; row < top.size(); ++row) top[row] = greedy_.token(row);
#if defined(__HIPCC__)
        if (lanes_screened) {
            pending_scores_ = {hidden_.data(), rows, logits.data()};
            ++lanes_picks_;
        }
#endif
        last_logit_rows_ = rows;
    }

#if defined(__HIPCC__)
    // Served route lever only (decoder built with served_route; HIP): packed decode in balanced passes of at most
    // kCohortPassRows lanes, every dense row on its one-row body and the pitched rows head (project_head_rows), so a
    // lane's bits do not depend on the cohort width. The whole cohort is checked before the first pass writes;
    // serve::run_cohort_passes copies the input ids before any pass (ids and top may overlap) and publishes the picks
    // only after every pass finished: a pass that throws retires every lane of the cohort and top stays untouched.
    void decode_slots_served(std::span<const unsigned> slots, std::span<const unsigned> ids, std::span<unsigned> top,
                             bool reads_scores) {
        if (slots.empty() || slots.size() != ids.size() || slots.size() != top.size() || slots.size() > decode_rows_)
            throw std::invalid_argument("Inkling 2 Mini: invalid decode batch size");

        last_logit_rows_ = 0U;
        pending_scores_ = {};  // every forward below rewrites hidden_
        groups_.clear();
        for (std::size_t row = 0; row < slots.size(); ++row) {
            auto& state = slots_.at(slots[row])->state();
            validate_inputs(state, ids.subspan(row, 1U), {});
            groups_.push_back({&state, {state.committed(), 1U}});
        }
        if (groups_.size() == 1U) {
            top[0] = append(*groups_[0].state, ids, true, {}, MiniAppendKind::decode, {}, nullptr, reads_scores);
            last_logit_rows_ = 1U;  // the head scores of a lone lane stay in row 0
            decode_slot_work_.physical_rows = decode_slot_work_.max_pass_rows = decode_slot_work_.passes = 1U;
            return;
        }
        taps_skip_group(slots);  // the grouped passes store no taps (decode_slots)

        // Lane r's head scores land at logit row r for any pass split.
        const auto lanes = static_cast<unsigned>(ids.size());
        MiniResidentSessionState::require_batch(groups_);
        bool screened = false;
        ::strix::serve::run_cohort_passes(ids, top, mini_cohort_pass_cap(backend_.packed_decode(), kCohortPassRows),
                                          pass_ids_, pass_picks_,
                                          [&](unsigned first, unsigned rows, std::span<const unsigned> pass_ids,
                                              std::span<unsigned> picks) {
            const auto embeddings = embeddings_.span().first(std::size_t{rows} * kHiddenWidth);
            const auto hidden = hidden_.span().first(embeddings.size());
            const auto scores = logits_.span().subspan(::strix::head::logit_row_offset(first, kLogitPitch));
            const auto logits = scores.first(::strix::head::logit_rows_elements(rows, kOutputVocabulary, kLogitPitch));
            // Verify routing gives each packed row the decode MoE and attention arithmetic.
            const auto kind = rows <= kMaxVerifyRows ? MiniAppendKind::verify : MiniAppendKind::decode;
            const auto groups = std::span<const MiniResidentAppendGroup>(groups_).subspan(first, rows);
            select_lowbit_cohort(groups, lanes);
            // Head (mini_served_pass_screened): a one-pass cohort whose scores nobody reads picks through the lanes
            // form of the EXACT screened head; its score rows are recomputed on a read (pending_scores_ below).
            screened = mini_served_pass_screened(served_lanes_pick_, reads_scores,
                                                 backend_.lowbit_applies(MiniAppendKind::decode, rows), rows, lanes,
                                                 screen_ ? screen_->max_lanes() : 0U);
            MiniResidentForward forward(backend_, workspace());
            const auto pass = [&] {
                forward.append_batch(groups, rows,
                                     embeddings, hidden, [&] {
                    embed(pass_ids, embeddings, rows, kind, lanes);
                }, [&](MiniConstRows output) {
                    if (screened) {
                        greedy_.enqueue_produced_rows(rows, [&](HipGreedyRowsReply* replies) {
                            return screen_->enqueue_lanes(output.data(), rows, kHiddenWidth, replies, stream_.get());
                        });
                        return;
                    }
                    project_head_rows(output.data(), rows, scores.first(std::size_t{rows} * kLogitPitch));
                    greedy_.enqueue_rows(logits, rows, kLogitPitch, stream_.get());
                }, [&] {
                    for (unsigned row = 0; row < rows; ++row) (void)checked_token(greedy_, row);
                }, [&](auto& work) {
                    submit_hip_cohort(slots.subspan(first, rows), pass_ids, groups, kind, lanes, work);
                });
            };
            pass();
            decode_slot_work_.physical_rows += rows;
            decode_slot_work_.max_pass_rows = std::max(decode_slot_work_.max_pass_rows, rows);
            ++decode_slot_work_.passes;
            for (unsigned row = 0; row < rows; ++row) picks[row] = greedy_.token(row);
        }, [&] {
            for (const auto& group : groups_) group.state->poison();
            last_logit_rows_ = 0U;
        });
        if (screened) {
            // The one pass's head inputs stay in hidden_ until the next forward (materialize_scores reads them).
            pending_scores_ = {hidden_.data(), lanes, logits_.data()};
            ++lanes_picks_;
            if (served_screened_passes_++ == 0U)
                std::cerr << "Inkling HIP served cohort head screened lanes=" << lanes << '\n';
        }
        last_logit_rows_ = lanes;
    }
#endif

    [[nodiscard]] serve::CohortVerifyWork decode_slot_work() const noexcept { return decode_slot_work_; }
#if !defined(__HIPCC__)
    // Effective cohort program policy and the programs installed so far (receipts / effective config).
    [[nodiscard]] const exec::CohortProgramPolicy& cohort_programs() const noexcept { return cohort_policy_; }
    [[nodiscard]] const auto& cohort_graphs() const noexcept { return backend_.cohort_graphs(); }
    // A cohort program of this width (padded or exact rows) has completed at least one replay (the stderr receipt's bit).
    [[nodiscard]] bool cohort_replay_completed(unsigned width) const noexcept {
        return width != 0U && width <= exec::kStepMaxRows &&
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
        for (unsigned lanes = 2; lanes <= decode_rows_; ++lanes)
            if (cohort_policy_.width(lanes, decode_rows_) == 0U) return false;
        return true;
#else
        // Packed serving keeps all lane scores even when slot 0 captures drafter taps.
        return backend_.packed_decode() && (served_cli_route_ || explicit_packed_cohort_);
#endif
    }
    [[nodiscard]] std::uint32_t logit_width() const { return kOutputVocabulary; }
    // The last pick was screened and its score row waits for the first score read (materialize_scores): a greedy
    // caller that never reads scores never pays the full head projection.
    [[nodiscard]] bool scores_deferred() const noexcept { return pending_scores_.rows != 0U; }
    void read_slot_logits(std::uint32_t row, std::span<float> output) {
        materialize_scores();
        if (row >= last_logit_rows_ || output.size() != kOutputVocabulary)
            throw std::logic_error("Inkling 2 Mini: no final logits for that decode lane");
        reserve_staged_logits(kOutputVocabulary);
        const float* scores = logits_.data();
#if !defined(__HIPCC__)
        if (split_score_rows_ != 0U && split_score_rows_ == last_logit_rows_) scores = split_scores_.data();
#endif
        mini_gpu::copy(staged_logits_.get(), scores + ::strix::head::logit_row_offset(row, kLogitPitch),
                       std::size_t{kOutputVocabulary} * sizeof(float), mini_gpu::device_to_host, stream_.get());
        mini_gpu::synchronize(stream_.get());
        std::copy_n(staged_logits_.get(), kOutputVocabulary, output.data());
    }

    // Read-only view of one lane's device state for state digests (tests, receipts): its cache plan, K and V
    // planes, recurrent histories and committed frontier. Slots never move; the view holds no copy.
    struct SlotView {
        const MiniSessionStatePlan& plan;
        session::KvRowPlanes kv;
        std::span<const float> history;
        unsigned committed;
    };
    [[nodiscard]] SlotView slot_view(unsigned slot) {
        auto& owner = *slots_.at(slot);
        return {layout_, owner.planes(), owner.history(), owner.state().committed()};
    }

    [[nodiscard]] unsigned max_verify_rows() const { return std::min(max_rows_, verify_limit_); }
    // The DSpark tap rows are valid only up to the slot-0 frontier. A partial
    // verify commit replays the kept positions into the same slots.
    [[nodiscard]] std::span<const std::uint16_t> committed_taps() const {
        if (draft_taps_.span().empty()) return {};
        const auto& state = slots_.front()->state();
        if (state.poisoned()) throw std::logic_error("invalid Mini resident tap frontier");
        return draft_taps_.span().first(MiniDSparkTapPlan::elements(state.committed()));
    }
    // Every committed slot-0 row has its DSpark tap (taps captured and no slot-0 row decoded inside a grouped forward
    // or a cohort program since the slot's sequence started): the model drafter's input is complete.
    [[nodiscard]] bool slot0_taps_complete() const noexcept { return !draft_taps_.span().empty() && !slot0_taps_stale_; }
    // Sequences slot 0 has started (reset_slot(0)): a model drafter reading slot 0's taps restarts its context on a change.
    [[nodiscard]] std::uint64_t slot0_sequence() const noexcept { return slot0_sequence_; }

    // EngineVerifyTarget binding. All replies are validated before exposing the
    // staged rows. A caller may also request the raw scores for every row.
    Rows forward_rows(const unsigned* ids, unsigned rows, LogitRows read, std::span<float> logits = {}) {
        if (rows == 0U || rows > max_verify_rows())
            throw std::invalid_argument("invalid Mini resident verify width");
        auto& state = slots_.front()->state();
        const Rows input{ids, rows};
        validate_inputs(state, input, {});
        if (!logits.empty() && logits.size() != std::size_t{rows} * kOutputVocabulary)
            throw std::invalid_argument("invalid Mini verify logits shape");
        auto top = std::span(verify_top_).first(rows);
        (void)append(state, input, true, logits, MiniAppendKind::verify, top, nullptr, read == LogitRows::scores);
        std::ranges::copy(input, verify_ids_.begin());
        return top;
    }

    void read_top(Rows top, unsigned rows, unsigned* output) {
        if (!slots_.front()->state().staged() || top.data() != verify_top_.data() || top.size() != rows)
            throw std::logic_error("invalid Mini resident verify reply");
        std::ranges::copy(top, output);
    }

    // A one-row verify window (a speculator serial step) is the plain decode step, committed at once. A drafting run may
    // bind a plain-row route (set_plain_row_route: the CUDA step program over this decoder's own state, recording the
    // DSpark taps): it takes the step unless the low-bit rows apply to it.
    [[nodiscard]] unsigned decode_committed_row(unsigned token, std::span<float> logits) {
        if (plain_row_ && (backend_.cuda_sp4_decode_bound() || !backend_.lowbit_applies(MiniAppendKind::decode, 1U))) return plain_row_(token, logits);
        return decode(token, logits);
    }
    using PlainRowRoute = std::function<unsigned(unsigned, std::span<float>)>;
    void set_plain_row_route(PlainRowRoute route) { plain_row_ = std::move(route); }
    [[nodiscard]] bool plain_row_route() const noexcept { return static_cast<bool>(plain_row_); }
    // decode_committed_row takes the plain-row route (not a calibrated low-bit decode row).
    [[nodiscard]] bool plain_row_applies() const noexcept {
        return plain_row_ && (backend_.cuda_sp4_decode_bound() || !backend_.lowbit_applies(MiniAppendKind::decode, 1U));
    }

    void commit(unsigned rows) {
        auto& state = slots_.front()->state();
        state.commit_staged(backend_, rows, [&](unsigned keep) {
            (void)append(state, std::span(verify_ids_).first(keep), keep == 1U, {}, MiniAppendKind::verify);
        });
    }

    // Forward and prefix commit already wait before publishing results.
    void sync() const noexcept {}

    // Scored windows (spec::EngineVerifyTarget::verify_scored): forward_rows writes every row's host scores and commit(0)
    // discards the whole staged window (KvStore::RowAppendState::commit_staged, keep 0: no replay).
    [[nodiscard]] static unsigned scored_vocab() noexcept { return kOutputVocabulary; }

    // SCL contrast tap (strix/quality/scl_decode.hpp): head scores of the draft tap plane's row `visit` (a logical visit
    // the plane records, MiniDSparkTapPlan; not the final row) at slot 0's last committed position, early-exited as the
    // final row is (RMS norm with norm.weight, then the softcapped head). The plane is recorded by every decode route
    // (resident step, step graph, plain-row program), so the keep path does no extra work. False without the plane or for
    // a visit it does not record. Reads committed rows only; the session state is unchanged.
    bool tap_scores(unsigned visit, std::span<float> host) {
        const auto tap = MiniDSparkTapPlan::index(visit);
        auto& state = slots_.front()->state();
        if (tap == MiniDSparkTapPlan::count || visit == kLogicalVisits || draft_taps_.span().empty() ||
            state.committed() == 0U || state.staged())
            return false;
        if (host.size() != kOutputVocabulary) throw std::invalid_argument("invalid Mini tap scores shape");
        const auto stream = stream_.get();
        const auto row = draft_taps_.span().subspan(
            MiniDSparkTapPlan::elements(state.committed() - 1U) + std::size_t{tap} * kHiddenWidth, kHiddenWidth);
        std::array<std::uint16_t, kHiddenWidth> bits{};
        mini_gpu::copy(bits.data(), row.data(), row.size_bytes(), mini_gpu::device_to_host, stream);
        if (tap_scale_.empty()) {
            std::array<std::uint16_t, kHiddenWidth> scale{};
            mini_gpu::copy(scale.data(), weights_.bf16("norm.weight").data(), sizeof(scale), mini_gpu::device_to_host,
                           stream);
            mini_gpu::synchronize(stream);
            tap_scale_.resize(kHiddenWidth);
            for (unsigned i = 0; i < kHiddenWidth; ++i) tap_scale_[i] = numeric::bf16_bits::bf16_to_float(scale[i]);
            tap_row_.emplace(kHiddenWidth);
            tap_logits_.emplace(kOutputVocabulary);
        }
        mini_gpu::synchronize(stream);
        std::array<float, kHiddenWidth> x{};
        double square = 0.0;
        for (unsigned i = 0; i < kHiddenWidth; ++i) {
            x[i] = numeric::bf16_bits::bf16_to_float(bits[i]);
            square += static_cast<double>(x[i]) * static_cast<double>(x[i]);
        }
        const auto inverse = static_cast<float>(1.0 / std::sqrt(square / kHiddenWidth + 1e-6));
        for (unsigned i = 0; i < kHiddenWidth; ++i) x[i] = (x[i] * inverse) * tap_scale_[i];
        mini_gpu::copy(tap_row_->data(), x.data(), sizeof(x), mini_gpu::host_to_device, stream);
        project_head(tap_row_->data(), tap_logits_->span(), true);
        mini_gpu::copy(host.data(), tap_logits_->data(), host.size_bytes(), mini_gpu::device_to_host, stream);
        mini_gpu::synchronize(stream);
        return true;
    }

    void reset_gate_session() {
        backend_.reset_step_graph();
        reset_slot(0U);
        mini_gpu::synchronize(stream_.get());
    }

    // An empty context for a new request in the same load, with a fresh load's bits: the load's own reset (slot 0's
    // committed and staged rows, histories cleared, a new tap sequence; the step graph recaptured on next use).
    // Positions, chunk capacity, levers and the tap scale cache are unchanged.
    void rewind() { reset_gate_session(); }

    void set_request_compact_weights(bool enabled) noexcept { backend_.set_request_compact_weights(enabled); }
    void set_gate_route_tap(moe::RouteTap* tap) { backend_.set_gate_route_tap(tap); }
    void set_calibration_moments(weight::calib::MomentSet* moments) { backend_.set_calibration_moments(moments); }
    void set_calibration_window(std::optional<std::size_t> window) { backend_.set_calibration_window(window); }
    void set_gate_order_null(bool enabled) { backend_.set_gate_order_null(enabled); }
    // Served held-back route (CUDA): every prefill row on the grouped tile (MiniResidentBackend::keep_prefill_grouped);
    // set once after construction, before any append. The command line never sets it.
    void keep_prefill_grouped() noexcept { backend_.keep_prefill_grouped(); }
    // Resolved prepared-attention round fold (mini_prepared_round_fold); set once after construction. True when the fold
    // runs (admitted on the qualified HIP target; declined elsewhere, CUDA included).
    bool set_prepared_round_fold(bool selected) { return backend_.set_prepared_round_fold(selected); }
    void set_route_prune(bool selected) { backend_.set_route_prune(selected); }
    // Resolved operand class of the FAST W4A4 expert lever (mini_moe_w4a4_class; bf16 = off); set once after
    // construction. No bool form: a bool would drop the class and run nearest@1 for mse / mse-gate-up.
    void set_moe_w4a4(moe_core::grouped_w4a4::Activations activations) { backend_.set_moe_w4a4(activations); }
    void set_integer_projection(MiniIntegerSelection selection, profile::Name tier) {
        if (!selection.active()) return;
        backend_.set_integer_projection(selection, mini_integer_tier(tier));
    }
    // Resolved exact down-image lever (mini_combine_image); set once after construction. True when the image route is
    // active (HIP, qualified target); every entry point that resolves the profile passes the resolved state.
    bool set_combine_image(bool selected) { return backend_.set_combine_image(selected); }
    // Resolved projected-bias attention lever (mini_attn_projected_bias); set once after construction.
    void set_attention_projected_bias(bool enabled) {
        backend_.set_attention_projected_bias(enabled && !eager_kv());
    }
    // Resolved verify rows lever (mini_verify_rows, kMiniVerifyRows); set once after construction, before any append.
    // Admitted on HIP when verify windows of two or more rows exist: a window's score rows take the pitched rows head
    // (project_head_rows), its attention one lanes launch set, and slot 0 records the convolution inputs of a staged
    // window (the shared session tape), so a partial commit rebuilds the histories by copies instead of replaying the
    // kept rows. Declined on CUDA (0): every window keeps the per-row incumbent. Level 2 (kMiniVerifyLanesPick) adds the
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

    void prefill_gate_rows(std::span<const unsigned> prompt, std::span<float> logits) {
        backend_.abandon_capture();
        settle_pending_scores(false);
        auto& state = slots_.front()->state();
        validate_inputs(state, prompt, {});
        const auto rows = logits.size() / kOutputVocabulary;
        if (rows == 0U || rows > prompt.size() || logits.size() % kOutputVocabulary != 0U)
            throw std::invalid_argument("invalid Mini prefill gate head shape");
        const auto start = state.committed();
        const auto first_tail_row = prompt.size() - rows;
        (void)state.append_sequence(prompt, [&](std::span<const unsigned> chunk, bool /*last*/) {
            const auto first = std::size_t{state.committed() - start};
            const auto end = first + chunk.size();
            if (end <= first_tail_row) return append(state, chunk, false, {});
            const auto offset = std::max(first, first_tail_row) - first_tail_row;
            const auto count = end - std::max(first, first_tail_row);
            return append(state, chunk, false, logits.subspan(offset * kOutputVocabulary, count * kOutputVocabulary));
        }, prefill_rows_);
    }

private:
    friend class MiniResidentDSpark;
    friend class MiniDFlashTarget;
    [[nodiscard]] bool eager_kv() const {
        return layout_.kv_form() != kv::Form::bf16 || layout_.host_kv_elements_per_plane() != 0U;
    }

    static kv::Form resident_kv_form(kv::Form form, [[maybe_unused]] unsigned kv_host_tail_rows) {
#if defined(__HIPCC__)
        require_mini_kv_host_tail(kv_host_tail_rows, "hip");
        if (form != kv::Form::bf16) throw std::invalid_argument("Inkling HIP requires BF16 KV");
#endif
        return form;
    }

#if defined(__HIPCC__)
    using Slot = session::ResidentRowSlot<MiniSessionStatePlan, mini_gpu::Buffer>;
#else
    using Slot = session::ResidentRowSlot<MiniSessionStatePlan, mini_gpu::Buffer, mini_gpu::MappedHostBuffer>;
#endif

    // Directory entry of every allocated slot (K plane, V plane, histories): the state::StateTable layout the
    // cohort programs read. Slots never move, so programs stay valid when slots are added.
    void publish_slot_directory() {
        slot_directory_host_.assign(std::size_t{kMiniLaneStates} * slot_capacity_, state::SlotEntry{});
        for (std::size_t slot = 0; slot < slots_.size(); ++slot) {
            const auto planes = slots_[slot]->planes();
            const auto entry = [&](std::uint32_t lane_state, const void* base, unsigned capacity) {
                slot_directory_host_[std::size_t{lane_state} * slot_capacity_ + slot] = {
                    reinterpret_cast<std::uint64_t>(base), 0U, 0U, capacity, 0U};
            };
            entry(kMiniLaneKeys, planes.keys.data(), cohort_context_);
            entry(kMiniLaneValues, planes.values.data(), cohort_context_);
            entry(kMiniLaneHistory, slots_[slot]->history().data(), cohort_context_);
            const auto taps = group_draft_taps(static_cast<unsigned>(slot));
            if (!taps.empty())
                entry(kMiniLaneDraftTaps, taps.data(), static_cast<unsigned>(taps.size() / MiniDSparkTapPlan::width));
            // The slot's convolution tape (staged windows of a mixed step record their inputs there); 0 = none bound.
            if (const auto* tape = slots_[slot]->convolution_tape_data()) entry(kMiniLaneTape, tape, cohort_context_);
        }
        mini_gpu::copy(slot_directory_.data(), slot_directory_host_.data(),
                       slot_directory_host_.size() * sizeof(state::SlotEntry), mini_gpu::host_to_device, stream_.get());
        mini_gpu::synchronize(stream_.get());
    }

    [[nodiscard]] MiniCohortLanes cohort_lanes(unsigned slot, std::uint32_t width) {
        auto& owner = *slots_.at(slot);
        const auto planes = owner.planes();
        return {exec::step_lane_view(backend_.cohort_block(), slot_directory_.data(), slot_capacity_, width),
                {reinterpret_cast<std::uintptr_t>(planes.keys.data()), reinterpret_cast<std::uintptr_t>(planes.values.data()),
                 reinterpret_cast<std::uintptr_t>(owner.history().data())}};
    }

#if defined(__HIPCC__)
    template <class Work>
    void submit_hip_cohort(std::span<const unsigned> slots, std::span<const unsigned> ids,
                           std::span<const MiniResidentAppendGroup> groups, MiniAppendKind kind, unsigned cohort_width,
                           Work& work) {
        const auto rows = static_cast<unsigned>(slots.size());
        if (!mini_served_pass_lanes(hip_eager_lanes_, rows, backend_.admits_eager_lanes())) {
            work();
            ++decode_slot_work_.eager;
            return;
        }
        cohort_lanes_.clear();
        for (unsigned row = 0; row < rows; ++row)
            cohort_lanes_.push_back({slots[row], groups[row].state->committed(), ids[row]});
        const auto block = exec::make_cohort_step(cohort_lanes_, rows, static_cast<std::uint32_t>(slots_.size()),
                                                  cohort_context_);
        const auto make_lanes = [&] { return cohort_lanes(slots.front(), rows); };
        backend_.prepare_route(rows, kind, cohort_width);
        // A pass's physical width and the enclosing cohort width both enter route selection.
        // The head and its output offsets are bound after this graph.
        const exec::CohortProgramKey key{.width = rows, .step = exec::CohortStepClass::decode,
            .layout = cohort_width, .format = static_cast<std::uint64_t>(backend_.lowbit_chunk())};
        const auto captures = backend_.cohort_graphs().instantiations();
        if (!backend_.try_cohort_graph(hip_cohort_graphs_, block, make_lanes, work, key)) {
            backend_.run_eager_lanes(block, make_lanes(), work);
            ++decode_slot_work_.eager;
        } else if (backend_.cohort_graphs().instantiations() != captures) {
            ++decode_slot_work_.captures;
        } else {
            ++decode_slot_work_.replays;
        }
        if ((served_cli_route_ || explicit_packed_cohort_) && served_lane_passes_++ == 0U)
            std::cerr << "Inkling HIP served cohort lanes rows=" << rows << '\n';
    }
#endif

#if !defined(__HIPCC__)
    // Split a wide logical round using the existing one-pass body. Save full score rows in logical lane order.
    void decode_split_slots(std::span<const unsigned> slots, std::span<const unsigned> ids, std::span<unsigned> top) {
        if (slots.size() > slot_capacity_ || slots.size() != ids.size() || slots.size() != top.size())
            throw std::invalid_argument("invalid split cohort dimensions");
        for (std::size_t i = 0; i < slots.size(); ++i) {
            if (std::ranges::find(slots.first(i), slots[i]) != slots.first(i).end())
                throw std::invalid_argument("duplicate slot in split cohort");
            validate_inputs(slots_.at(slots[i])->state(), ids.subspan(i, 1U), {});
        }
        serve::CohortVerifyWork total_work;
        ::strix::serve::run_cohort_passes(ids, top, decode_rows_, pass_ids_, pass_picks_,
            [&](unsigned first, unsigned rows, std::span<const unsigned> pass_ids, std::span<unsigned> picks) {
                decode_slots(slots.subspan(first, rows), pass_ids, picks, true);
                total_work.physical_rows += decode_slot_work_.physical_rows;
                total_work.passes += decode_slot_work_.passes;
                total_work.captures += decode_slot_work_.captures;
                total_work.replays += decode_slot_work_.replays;
                total_work.eager += decode_slot_work_.eager;
                total_work.max_pass_rows = std::max(total_work.max_pass_rows, decode_slot_work_.max_pass_rows);
                total_work.h2d_bytes += decode_slot_work_.h2d_bytes;
                total_work.d2h_bytes += decode_slot_work_.d2h_bytes;
                total_work.d2d_bytes += std::size_t{rows} * kLogitPitch * sizeof(float);
                mini_gpu::copy(split_scores_.data() + ::strix::head::logit_row_offset(first, kLogitPitch),
                               logits_.data(), std::size_t{rows} * kLogitPitch * sizeof(float),
                               mini_gpu::device_to_device, stream_.get());
                mini_gpu::synchronize(stream_.get());
            }, [&] {
                for (const auto slot : slots) slots_[slot]->state().poison();
                last_logit_rows_ = 0U;
            });
        decode_slot_work_ = total_work;
        last_logit_rows_ = split_score_rows_ = static_cast<unsigned>(slots.size());
    }
#endif

    // The window program of a staged verify window on `state`: block row r = (id r, position committed + r, the
    // state's slot), every row valid (each stores its own KV row on the sequence's caches). Empty when the window is
    // outside the lanes form (one row, more rows than a lanes launch) or its slot has no directory entry.
    [[nodiscard]] std::optional<MiniResidentBackend::WindowProgram> window_program(const MiniResidentSessionState& state,
                                                                                std::span<const unsigned> ids,
                                                                                unsigned pick_rows, bool lanes_screened,
                                                                                bool screened) {
        const auto rows = static_cast<std::uint32_t>(ids.size());
        if (slot_directory_.span().empty() || rows > attn::lanes::kMaxPreparedBf16Lanes || rows > exec::kStepMaxRows)
            return std::nullopt;
        std::uint32_t slot = 0;
        while (slot < slots_.size() && slots_[slot]->active_state() != &state) ++slot;
        if (slot >= slots_.size()) return std::nullopt;
        // The resident convolution and head are bound at the exact physical width.
        const auto key = exec::verify_program_key({}, rows);
        MiniResidentBackend::WindowProgram program{};
        program.block = exec::verify_program_step(key, ids, state.committed(), slot,
                                                session::LinearVerifyRows::inclusive_valid);
        auto& owner = *slots_[slot];
        program.binding = {owner.history().data(), state.convolution_tape_data(), workspace(&state).draft_taps.data(),
                           state.convolution_tape_rows(), pick_rows, lanes_screened, screened, false, false};
        const auto planes = owner.planes();
        program.lanes.lanes.entries = slot_directory_.data();
        program.lanes.lanes.slots = slot_capacity_;
        program.lanes.base = {reinterpret_cast<std::uintptr_t>(planes.keys.data()),
                              reinterpret_cast<std::uintptr_t>(planes.values.data()),
                              reinterpret_cast<std::uintptr_t>(owner.history().data())};
        return program;
    }

#if !defined(__HIPCC__)
    // Embedding of a cohort program: the ids come from the device step block (padded rows read id 0).
    void embed_lanes(MiniMutableRows output, unsigned rows, MiniAppendKind kind, const exec::StepBlock* block = nullptr) {
        const auto table = weights_.bf16("embed.weight");
        const auto gain = weights_.bf16("embed_norm.weight");
        backend_.start_chunk(rows, kind);
        backend_.check(cuda::core::step_inputs::enqueue(block ? block : backend_.cohort_block(),
            cuda::core::step_inputs::Linear{{lane_anchor_.data(), lane_ids_.data()}}, stream_.get()));
        backend_.check(enqueue_mini_cuda_embeddings(table.data(), gain.data(), lane_ids_.data(), output.data(), rows,
                                                    stream_.get()));
    }

    // One cohort decode step through the program of `width` (R = slots.size() <= width lanes; rows past R
    // are padding that repeats lane 0 and writes no state). The head runs on the R real rows.
    // Output capture is available for unpadded programs. When the program declines, the
    // same transaction runs the incumbent eager forward for the R lanes. Each lane's bits are those of its
    // eager row (lane stages: shared EXACT lane forms; row-wise stages: batch invariant).
    void decode_cohort(std::span<const unsigned> slots, std::span<const unsigned> ids, std::span<unsigned> top,
                       std::uint32_t width, bool reads_scores) {
        const auto rows = static_cast<unsigned>(slots.size());
        pending_scores_ = {};  // the cohort rewrites hidden_ and every score row it describes (last_logit_rows_)
        // Verify routing gives each packed row the decode MoE and attention arithmetic.
        const auto kind_of = [](unsigned count) {
            return count <= kMaxVerifyRows ? MiniAppendKind::verify : MiniAppendKind::decode;
        };
        backend_.prepare_route(width, kind_of(width));
        // A cohort whose scores nobody reads picks every lane through the lanes form of the EXACT screened head when the
        // screened-head lever built its plane (cuda/core/head_screened.cuh: lane l is bitwise the R=1 head of its row, the
        // incumbent full-head token and status): the plane is read once for the cohort instead of the full BF16 head
        // (0.92 GB) once per lane. The score rows stay deferred (pending_scores_) and are projected from hidden_ only on a
        // read (materialize_scores), as after the one-row screened pick. A compact head keeps its own full head.
        const bool lanes_screened = mini_cohort_lanes_screened(
            reads_scores, screen_.has_value(), head_.reason, rows, screen_ ? screen_->max_lanes() : 0U,
            backend_.cuda_sp4_decode_bound() || (weights_.compact_head_bound() && backend_.lowbit_chunk()));
        cohort_lanes_.clear();
        for (unsigned row = 0; row < rows; ++row)
            cohort_lanes_.push_back({slots[row], groups_[row].state->committed(), ids[row]});
        const auto block = exec::make_cohort_step(cohort_lanes_, width, static_cast<std::uint32_t>(slots_.size()),
                                                  cohort_context_);
        const auto logits = logits_.span().first(::strix::head::logit_rows_elements(rows, kOutputVocabulary, kLogitPitch));
        MiniResidentForward forward(backend_, workspace());
        const auto& graphs = backend_.cohort_graphs();
        const bool capture_output = cohort_policy_.capture_output && rows == width;
        const auto epilogue = capture_output && lanes_screened ? exec::CohortEpilogue::picks
                                                             : exec::CohortEpilogue::scores;
        const exec::CohortProgramKey key{.width = width, .step = exec::CohortStepClass::decode,
            .epilogue = epilogue, .format = static_cast<std::uint64_t>(backend_.lowbit_chunk()),
            .capture_output = capture_output};
        const auto output = [&] {
            if (lanes_screened) {
                greedy_.enqueue_produced_rows(rows, [&](std::uint32_t* device_tokens) {
                    return screen_->enqueue(hidden_.data(),
                        ::strix::cuda::core::head_argmax::EmitIndexOrNone{device_tokens}, stream_.get(), rows,
                        kHiddenWidth);
                }, stream_.get());
                return;
            }
            for (unsigned row = 0; row < rows; ++row)
                project_head(hidden_.data() + std::size_t{row} * kHiddenWidth,
                             logits.subspan(::strix::head::logit_row_offset(row, kLogitPitch), kOutputVocabulary), true);
            greedy_.enqueue_rows(logits, rows, kLogitPitch, stream_.get());
        };
        const auto captures_before = graphs.instantiations();
        const bool had_failed = graphs.policy().failed(width);
        bool launched = false;
        MiniResidentSessionState::append_batch(groups_, [&] { backend_.finish(); }, [&] {
            const auto program_rows = std::size_t{width} * kHiddenWidth;
            const auto program = [&] {
                padded_groups_.assign(groups_.begin(), groups_.end());
                padded_groups_.resize(width, groups_.front());
                forward.run_batch(padded_groups_, width, embeddings_.span().first(program_rows),
                                  hidden_.span().first(program_rows), [&] {
                    embed_lanes(embeddings_.span().first(program_rows), width, kind_of(width));
                });
                if (capture_output) output();
            };
            launched = backend_.try_cohort_graph(cohort_policy_.enabled, block, [&] {
                return cohort_lanes(slots.front(), width);
            }, program, key);
            if (!launched) {
                if (!had_failed && graphs.policy().failed(width))
                    std::fprintf(stderr, "Inkling CUDA cohort width=%u capture=declined fallback=eager\n", width);
                const auto eager_rows = std::size_t{rows} * kHiddenWidth;
                forward.run_batch(groups_, rows, embeddings_.span().first(eager_rows), hidden_.span().first(eager_rows),
                                  [&] { embed(ids, embeddings_.span().first(eager_rows), rows, kind_of(rows)); });
            }
            if (!launched || !capture_output) output();
            else greedy_.replayed(rows);
        }, [&] {
            for (std::size_t row = 0; row < top.size(); ++row) (void)checked_token(greedy_, row);
        });
        if (lanes_screened) {
            pending_scores_ = {hidden_.data(), rows, logits.data()};
            if (lanes_picks_++ == 0U)
                std::fprintf(stderr, "Inkling CUDA cohort head screened lanes=%u max_lanes=%u\n", rows,
                             screen_->max_lanes());
        }
        const bool replayed = launched && graphs.instantiations() == captures_before;
        const auto pass_rows = launched ? width : rows;
        decode_slot_work_ = {pass_rows, 1U, launched && !replayed ? 1U : 0U, replayed ? 1U : 0U,
                             launched ? 0U : 1U, launched ? sizeof(exec::StepBlock) : 0U,
                             std::size_t{rows} * sizeof(std::uint32_t), 0U, pass_rows};
        if (replayed) {
            ++(rows < width ? padded_cohort_replays_ : full_cohort_replays_);
            auto& reported = rows < width ? reported_padded_cohort_replays_ : reported_cohort_replays_;
            if (!reported.test(width - 1U)) {
                reported.set(width - 1U);
                std::fprintf(stderr, "Inkling CUDA cohort width=%u replay=complete rows=%u nodes=%zu\n",
                             width, rows, graphs.nodes(width));
            }
        }
        for (std::size_t row = 0; row < top.size(); ++row) top[row] = greedy_.token(row);
        last_logit_rows_ = rows;
    }
#endif

    template <class Transfer>
    void transfer_slot_checkpoint(unsigned slot, unsigned rows, Transfer transfer) {
        std::size_t offset = 1U;
        try {
            slots_.at(slot)->visit_checkpoint_regions(rows, [&](std::span<std::byte> region) {
                transfer(region, offset);
                offset += region.size();
            });
            backend_.finish();
        } catch (...) {
            // Prior copies may still borrow the image after an enqueue error.
            try { backend_.finish(); } catch (...) {}
            throw;
        }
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
            mini_gpu::clear(history.data(), history.size_bytes(), stream_.get());
        });
    }

    [[nodiscard]] MiniResidentForwardWorkspace workspace(const MiniResidentSessionState* state = nullptr) {
        const auto taps = state ? bound_draft_taps(state) : std::span<std::uint16_t>{};
        MiniResidentForwardWorkspace work{activations_.span(), history_backup_.span(), kv_backup_.span(),
            taps, !taps.empty() && taps.data() != draft_taps_.data()};
        if (cohort_tap_rows_ != 0U) {
            work.tap_owner = this;
            work.resolve_taps = [](void* owner, const MiniResidentSessionState* member) {
                return static_cast<MiniResidentDecoder*>(owner)->bound_draft_taps(member);
            };
        }
        return work;
    }

    void select_lowbit_arithmetic(MiniAppendKind kind, std::uint64_t context, unsigned lanes, unsigned rows) {
        if (!lowbit_timing_) return;
        const auto phase = kind == MiniAppendKind::prefill ? profile::Phase::prefill : profile::Phase::decode;
        const std::string route = " packed=" + std::to_string(backend_.packed_decode()) +
            " tail=" + std::to_string(tail_rows_) + " served=" + std::to_string(served_cli_route_) +
            " graphs=" + std::to_string(backend_.step_graphs());
        backend_.set_lowbit_arithmetic(lowbit_timing_->select(phase, context, lanes, rows, prefill_rows_, route));
    }

    void select_lowbit_cohort(std::span<const MiniResidentAppendGroup> groups, unsigned lanes) {
        if (!lowbit_timing_) return;
        const auto context = groups.front().state->committed();
        const bool uniform = std::ranges::all_of(groups, [context](const auto& group) {
            return group.state->committed() == context;
        });
        select_lowbit_arithmetic(MiniAppendKind::decode, uniform ? context + 1U : 0U,
                                 lanes, static_cast<unsigned>(groups.size()));
    }

    [[nodiscard]] static unsigned checked_token(const core::ResidentGreedy& greedy, std::size_t row) {
        const auto selected = greedy.token(row);
        if (selected >= kOutputVocabulary) throw std::runtime_error("Inkling 2 Mini: non-finite output logits");
        return selected;
    }

    void embed(std::span<const unsigned> ids, MiniMutableRows output, unsigned rows, MiniAppendKind kind,
               unsigned decode_cohort_width = 0U) {
        const auto table = weights_.bf16("embed.weight");
        const auto gain = weights_.bf16("embed_norm.weight");
        // During a step-graph capture the token comes from the device descriptor.
        const auto* step = backend_.capture_descriptor();
        backend_.start_chunk(rows, kind, decode_cohort_width);
#if defined(__HIPCC__)
        if (backend_.window_capturing() || backend_.cohort_graphs().capturing()) {
            auto* block = backend_.window_capturing() ? backend_.window_block() : backend_.cohort_block();
            backend_.check(core::enqueue_hip_bf16_embedding_step<kHiddenWidth>(table.data(), block, output.data(),
                                                                              rows, stream_.get()));
        } else if (step) {
            core::enqueue_hip_bf16_embedding_device_row(table, kVocabulary, kHiddenWidth, &step->token,
                                                        output, stream_.get());
        } else {
            enqueue_mini_hip_embeddings(table, ids, output, stream_.get());
        }
        backend_.rms(output.data(), gain.data(), output.data(), rows);
#else
        if (backend_.window_capturing()) {
            // A captured verify window reads its ids from the window block (row r = the window's id r).
            backend_.check(cuda::core::step_inputs::enqueue(backend_.window_block(),
                cuda::core::step_inputs::Linear{{lane_anchor_.data(), lane_ids_.data()}}, stream_.get()));
            backend_.check(enqueue_mini_cuda_embeddings(table.data(), gain.data(), lane_ids_.data(), output.data(), rows,
                                                        stream_.get()));
            return;
        }
        if (!step) {
            // The caller's token span can be pageable.
            mini_gpu::copy(token_ids_.data(), ids.data(), ids.size_bytes(), mini_gpu::host_to_device, stream_.get());
        }
        backend_.check(enqueue_mini_cuda_embeddings(table.data(), gain.data(),
            step ? &step->token : token_ids_.data(), output.data(), rows, stream_.get()));
#endif
    }

    // Provided rows of one chunk: staged on the device, widened over the looked-up rows, then normalized with
    // the embed_norm gain (the same RMS launch the HIP token rows take). Prefill only: never inside a capture.
    void splice_rows(const session::EmbedSplice& splice, MiniMutableRows embeddings) {
        if (backend_.capture_descriptor()) throw std::logic_error("Inkling 2 Mini: provided rows inside a step capture");
        const auto gain = weights_.bf16("embed_norm.weight");
        const auto total = splice.rows();
        if (!splice_staging_) splice_staging_.emplace(std::size_t{max_rows_} * kHiddenWidth);
        if (total > max_rows_ || embeddings.size() < total * kHiddenWidth)
            throw std::invalid_argument("Inkling 2 Mini: provided rows exceed the chunk");
        std::size_t staged = 0;
        for (const auto& segment : splice.segments) {
            auto* device = splice_staging_->data() + staged * kHiddenWidth;
            mini_gpu::copy(device, segment.data, std::size_t{segment.rows} * kHiddenWidth * sizeof(std::uint16_t),
                           mini_gpu::host_to_device, stream_.get());
            session::enqueue_embed_splice(embeddings.data(), 1U, device, kHiddenWidth, splice.format, segment.run_row,
                                          segment.rows, stream_.get());
            auto* rows = embeddings.data() + std::size_t{segment.run_row} * kHiddenWidth;
            backend_.rms(rows, gain.data(), rows, segment.rows);
            staged += segment.rows;
        }
    }

    [[nodiscard]] static MiniResidentWeightPlan read_plan(const std::string& path, weight::RoleStorage storage,
                                                          const MiniLowBitRows& lowbit, bool narrow_experts,
                                                          bool sp3_experts, unsigned cold_layers) {
#if !defined(__HIPCC__)
        if (sp3_experts) throw std::invalid_argument("Inkling 2 Mini: SP3 expert decode requires HIP");
#endif
        MiniTextWeights source;
        const auto status = source.open(path);
        if (!status) throw std::runtime_error(status.detail);
        const auto* pack = lowbit.admitted.get();
        auto plan = MiniResidentWeightPlan::make(source, storage, MiniResidentBackend::resident_row_pitch_rule(),
                                                 narrow_experts, pack, lowbit.decode_only,
                                                 weight::microscaled::Nvfp4ScaleSearch::mse_radius2, sp3_experts, cold_layers);
        if (pack) {
            std::cerr << "strix-lowbit-pack/v2 calibrated identity " << hex_prefix(pack->identity(), 32U)
                      << " matrices " << plan.prepacked() << '/' << pack->entries().size();
            if (lowbit.decode_only) std::cerr << " image bf16+lowbit decode widths 1,8,16 (prefill bf16)";
            std::cerr << '\n';
        }
        return plan;
    }

    [[nodiscard]] static std::string hex_prefix(const weight::Digest256& digest, std::size_t bytes = 8U) {
        std::string out;
        for (std::size_t i = 0; i < bytes && i < digest.bytes.size(); ++i) {
            out += "0123456789abcdef"[digest.bytes[i] >> 4U];
            out += "0123456789abcdef"[digest.bytes[i] & 15U];
        }
        return out;
    }

    void load_cold_experts(unsigned layer) {
#if !defined(__HIPCC__)
        const auto& plan = weight_plan_.cold_layer(layer);
        if (!plan || cold_loaded_ == layer) return;
        // All previous visits have finished reading the shared expert arena.
        mini_gpu::synchronize(stream_.get());
        cold_loaded_.reset();
        cuda::core::WeightUploader uploader;
        core::WeightSliceLoader loader(uploader, {});
        loader.load_resident(*plan, cold_storage_.span());
        cold_loaded_ = layer;
#else
        static_cast<void>(layer);
#endif
    }

    [[nodiscard]] MiniResidentWeights upload_weights(bool controller_one_plane, [[maybe_unused]] const MiniLowBitRows& lowbit) {
        auto weights = upload_mini_resident_weights(weight_plan_, weight_storage_.span(), stream_.get(), cold_storage_.span());
#if defined(__HIPCC__)
        static_cast<void>(controller_one_plane);
        const bool ladder_candidate = lowbit.timing && std::ranges::any_of(kMiniProfile.ladder, [](const auto& row) {
            return row.lever == weight::kLowBitFoldedScaleLever.name &&
                   row.value == weight::kLowBitFoldedScaleLever.target;
        });
        if (lowbit.arithmetic == core::LowBitArithmetic::f16_folded_scale || ladder_candidate) {
            weights.certify_folded_scale([&](std::span<const std::uint8_t> staged, std::span<std::uint8_t> host) {
                mini_gpu::copy(host.data(), staged.data(), staged.size_bytes(), mini_gpu::device_to_host, stream_.get());
                mini_gpu::synchronize(stream_.get());
            }, [](unsigned layer, unsigned role, std::string_view reason) {
                std::cerr << "strix-lowbit-folded-scale/v1 "
                          << (layer == kPhysicalLayers ? "head" : "layer=" + std::to_string(layer) +
                              " projection=" + std::to_string(role))
                          << " declined: " << reason << "; f16_group_scale\n";
            });
        }
#else
        // CUDA certifies the staged controller weights rather than re-reading the checkpoint.
        if (controller_one_plane)
            weights.certify_controller([&](std::span<const std::uint16_t> staged, std::span<std::uint16_t> host) {
                mini_gpu::copy(host.data(), staged.data(), staged.size_bytes(), mini_gpu::device_to_host, stream_.get());
                mini_gpu::synchronize(stream_.get());
            });
#endif
        if (weight_plan_.narrow_experts()) upload_narrow_experts(weights);
        if (weight_plan_.sp3_experts()) upload_sp3_experts(weights);
        return weights;
    }

    // Narrow expert image: each MXFP8 slab of the checkpoint is transcoded to NVFP4 on the host (shared
    // weight/formats/microscaled_encode.hpp), copied into narrow_storage_ and bound; the receipt line states the
    // transcode error against the checkpoint values and its cost.
    void upload_narrow_experts(MiniResidentWeights& weights) {
        namespace ms = weight::microscaled;
        const auto start = std::chrono::steady_clock::now();
        ms::PackError total;
        unsigned slabs = 0;
        for (unsigned layer = 0; layer < kPhysicalLayers; ++layer) {
            if (!MiniResidentWeightPlan::narrowed(layer)) continue;
            for (const auto projection : {MiniExpertProjection::gate_up, MiniExpertProjection::down}) {
                ms::Nvfp4Slab slab;
                if (const auto status = ms::transcode_slab_to_nvfp4(weight_plan_.expert_slab(layer, projection), slab);
                    !status)
                    throw std::runtime_error("Inkling 2 Mini: narrow expert transcode: " + status.detail);
                const auto range = weight_plan_.narrow_range(layer, projection);
                auto* codes = narrow_storage_.data() + range.codes;
                auto* scales = narrow_storage_.data() + range.scales;
                mini_gpu::copy(codes, slab.codes.data(), slab.codes.size(), mini_gpu::host_to_device, stream_.get());
                mini_gpu::copy(scales, slab.scales.data(), slab.scales.size(), mini_gpu::host_to_device, stream_.get());
                mini_gpu::synchronize(stream_.get());  // the host bytes end with this scope
                weights.attach_narrow(layer, projection, slab, {codes, slab.codes.size()}, {scales, slab.scales.size()});
                total.sse += slab.error.sse;
                total.energy += slab.error.energy;
                total.max_abs = std::max(total.max_abs, slab.error.max_abs);
                ++slabs;
            }
        }
        const auto ms_elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        std::cerr << "strix-experts-nvfp4 slabs " << slabs << " relative_rms " << total.relative() << " max_abs "
                  << total.max_abs << " bytes " << weight_plan_.narrow_bytes() << " transcode_ms " << ms_elapsed << '\n';
    }

    void upload_sp3_experts(MiniResidentWeights& weights) {
        namespace sp = moe_core::grouped_strixpack;
        const auto start = std::chrono::steady_clock::now();
        unsigned sites = 0U;
        for (unsigned layer = 0; layer < kPhysicalLayers; ++layer) {
            for (const auto projection : {MiniExpertProjection::gate_up, MiniExpertProjection::down}) {
                const auto& source = weight_plan_.expert_slab(layer, projection);
                const auto slab = sp::repack_sp3_site(source);
                auto resident = narrow_storage_.span().subspan(weight_plan_.narrow_range(layer, projection).codes,
                                                                slab.site.bytes);
                mini_gpu::copy(resident.data(), slab.bytes.data(), slab.bytes.size(), mini_gpu::host_to_device,
                               stream_.get());
                mini_gpu::synchronize(stream_.get());
                weights.attach_sp3(layer, projection, slab.site, slab.bases, resident);
                ++sites;
            }
        }
        const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        std::cerr << "strix-experts-sp3/v1 sites " << sites << " bytes " << weight_plan_.narrow_bytes()
                  << " transcode_ms " << elapsed << '\n';
    }

    void validate_inputs(const MiniResidentSessionState& state, std::span<const unsigned> tokens,
                         std::span<float> logits) const {
        if (state.poisoned()) throw std::runtime_error("Inkling 2 Mini: device session is invalid");
        if (state.staged()) throw std::logic_error("Inkling 2 Mini: commit the staged verify rows first");
        if (!layout_.admits_sequence(state.committed(), tokens.size()))
            throw std::invalid_argument("Inkling 2 Mini: input tokens exceed the session context");
        if (!logits.empty() && logits.size() != kOutputVocabulary)
            throw std::invalid_argument("Inkling 2 Mini: logits output must hold one vocabulary row");
        if (std::ranges::any_of(tokens, [](unsigned id) { return id >= kVocabulary; }))
            throw std::out_of_range("token id exceeds the Mini vocabulary");
    }

#if defined(__HIPCC__)
    // Softcapped score rows of `rows` consecutive cohort lanes (decode_slots_served, served route lever only) at the
    // decoder's one row pitch: row r lands at logit_row_offset(r, kLogitPitch) for any row count. A BF16 head with more
    // than one row goes through the shared pitched rows head (core::enqueue_bf16_softcap_head_rows): up to
    // gemv_rows::max_rows rows a launch read the head once and keep every row on its one-row body (same chunk order and
    // wave sum), so the bits of the per-row launch; the pad outputs of a row are stored vocabulary rows nobody picks or
    // reads. A compact Q8_0 head takes the shared Q8_0 form of the same contract
    // (core::enqueue_resident_q8_softcap_head_rows). A single row takes the one-row head.
    void project_head_rows(const float* input, unsigned rows, std::span<float> scores) {
        if (rows == 0U || scores.size() / kLogitPitch < rows)
            throw std::invalid_argument("Inkling 2 Mini: head rows exceed the score rows");
        static_assert(kLogitPitch <= kVocabulary);
        if (weights_.compact_head_bound() && backend_.lowbit_chunk() && rows > 1U) {
            backend_.check(core::enqueue_resident_q8_softcap_head_rows(
                weights_.compact_head(), kOutputVocabulary, static_cast<unsigned>(kLogitPitch), input, rows,
                scores.first(std::size_t{rows} * kLogitPitch), kLogitSoftcap, stream_.get(), backend_.lowbit_arithmetic()));
            return;
        }
        if (rows > 1U) {
            const auto matrix = weights_.bf16("unembed.weight");
            backend_.check(core::enqueue_bf16_softcap_head_rows(
                rows, core::gemv_rows::max_rows, {kHiddenWidth, kVocabulary, kOutputVocabulary, kLogitSoftcap},
                static_cast<unsigned>(kLogitPitch), matrix, scores, stream_.get(),
                [&](unsigned first, unsigned launch, std::span<const MiniHipDenseProjection> projections) {
                    return enqueue_mini_hip_dense_rows(input + std::size_t{first} * kHiddenWidth, kHiddenWidth, launch,
                                                       projections, stream_.get());
                }));
            return;
        }
        project_head(input, scores.first(kOutputVocabulary), true);
    }
#endif

    // `rows` consecutive input rows (rows > 1 only without the softcap) into rows x vocabulary scores.
    void project_head(const float* input, std::span<float> row_scores, bool softcap, unsigned rows = 1U) {
        const auto stream = stream_.get();
        if (rows == 0U || (softcap && rows != 1U) || row_scores.size() / kOutputVocabulary < rows)
            throw std::invalid_argument("invalid head projection rows");
        if (weights_.compact_head_bound() && backend_.lowbit_chunk()) {
            const auto& head = weights_.compact_head();
            if (softcap)
                backend_.check(core::enqueue_resident_q8_softcap_head(head, kOutputVocabulary, input, 1U,
                                                                     row_scores, kLogitSoftcap, stream, backend_.lowbit_arithmetic()));
            else
                backend_.check(core::enqueue_resident_q8_rows(head, kOutputVocabulary, input, rows,
                                                             row_scores.data(), stream
#if !defined(__HIPCC__)
                                                             , nullptr
#endif
                                                             , backend_.lowbit_arithmetic()));
            return;
        }
        const auto matrix = weights_.bf16("unembed.weight");
        if (!softcap) {
            const std::array project{core::Bf16RowProjection{matrix.data(), kOutputVocabulary, row_scores.data()}};
#if defined(__HIPCC__)
            backend_.check(enqueue_mini_hip_dense_rows(input, kHiddenWidth, rows, project, stream));
#else
            backend_.check(enqueue_mini_cuda_dense_rows(input, kHiddenWidth, rows, project, stream));
#endif
            return;
        }
#if defined(__HIPCC__)
        backend_.check(enqueue_mini_hip_head(input, 1U, matrix, row_scores, stream));
#else
        backend_.check(enqueue_mini_cuda_logits(matrix.data(), input, row_scores.data(), 1U, stream));
#endif
    }

    void reserve_staged_logits(std::size_t elements) {
        if (elements <= staged_logits_size_) return;
        void* address{};
#if defined(__HIPCC__)
        mini_gpu::check(hipHostMalloc(&address, elements * sizeof(float)), "allocate Mini logits reply");
#else
        mini_gpu::check(cudaMallocHost(&address, elements * sizeof(float)), "allocate Mini logits reply");
#endif
        staged_logits_.reset(static_cast<float*>(address));
        staged_logits_size_ = elements;
    }

    [[nodiscard]] unsigned append(MiniResidentSessionState& state, std::span<const unsigned> ids, bool pick_next,
                                  std::span<float> host_logits, MiniAppendKind kind = MiniAppendKind::prefill,
                                  std::span<unsigned> verify_top = {}, const session::EmbedSplice* splice = nullptr,
                                  bool scores_read = false) {
        static_assert(std::is_same_v<unsigned, std::uint32_t>);
        const auto rows = static_cast<unsigned>(ids.size());
        const auto elements = ids.size() * kHiddenWidth;
        const auto embeddings = embeddings_.span().first(elements);
        reserve_staged_logits(host_logits.size());
        settle_pending_scores(pick_next && verify_top.size() <= 1U);
        const auto context = kind == MiniAppendKind::verify ? 0U : state.committed() + rows;
        select_lowbit_arithmetic(kind, context, 1U, rows);
        const bool multi_pick = verify_top.size() > 1U;
        if (multi_pick && !verify_greedy_) {
            if (!verify_logits_) verify_logits_.emplace(std::size_t{max_verify_rows()} * kLogitPitch);
            verify_greedy_.emplace(max_verify_rows(), kOutputVocabulary);
        }
        auto& greedy = multi_pick ? *verify_greedy_ : greedy_;
        auto token = head_argmax::kNone;
        // The one-row decode step of the single session replays from a device step descriptor; its DSpark tap store
        // takes the row from the descriptor too (store_draft_tap), so a drafting run's plain step is the same graph.
        // The other slots bind slot-dependent addresses, so they stay eager.
        const bool decode_step = kind == MiniAppendKind::decode && rows == 1U && &state == slots_.front()->active_state();
        // A calibrated decode uses its admitted head for both single and lanes picks.
        const bool lowbit = backend_.lowbit_applies(kind, rows);
        // The single-pick screened head is HIP's own binding or the CUDA lever (CUDA verify rows stay full).
        // A captured step graph replays the head it captured, so a change of head drops the graph for recapture.
        bool need_scores = !host_logits.empty();
#if defined(__HIPCC__)
        // Level 2 keeps the full single-row head for announced score reads and screens unread verify windows in lanes.
        need_scores = need_scores || (verify_lanes_pick_ && scores_read);
        const bool lanes_screened = !lowbit && verify_lanes_pick_ && pick_next && multi_pick && !need_scores &&
                                    verify_top.size() <= verify_screen_lanes();
#else
        // A CUDA verify window whose scores nobody reads (no host rows, no announced read) picks every row through the
        // lanes form of the EXACT screened head (cuda/core/head_screened.cuh: lane l is the R=1 head of its row, the
        // incumbent full-head token and status): the plane is read once for the window instead of the full BF16 head
        // (0.92 GB) once per row. Under the screened-head lever only, like the one-row pick.
        const bool lanes_screened = !lowbit && pick_next && multi_pick && !need_scores && !scores_read && screen_ &&
                                    head_.reason == MiniHeadReason::lever && verify_top.size() <= screen_->max_lanes();
#endif
        const bool screened = !lowbit &&
            mini_screened_pick(head_.reason, screen_.has_value(), kind, pick_next, multi_pick, need_scores);
        if (decode_step && screened != screened_graph_) {
#if defined(__HIPCC__)
            backend_.abandon_step_capture();
#else
            backend_.abandon_capture();
#endif
            screened_graph_ = screened;
        }
        // The verify program binds its head form. A HIP window can export raw
        // scores after replay, so the graph never binds the resizable host buffer.
        std::optional<MiniResidentBackend::WindowProgram> window;
        if (kind == MiniAppendKind::verify && !verify_top.empty() && backend_.step_graphs() &&
#if defined(__HIPCC__)
            (rows == 1U || verify_rows_)
#else
            host_logits.empty() && !scores_read && window_programs_ && multi_pick && !lowbit
#endif
        ) {
            window = window_program(state, ids, static_cast<unsigned>(verify_top.size()), lanes_screened, screened);
            if (window) window->binding.compact = lowbit;
        }
        struct ClearWindow {
            MiniResidentBackend& backend;
            ~ClearWindow() { backend.set_window_program(nullptr); }
        } clear_window{backend_};
        backend_.set_window_program(window ? &*window : nullptr);
        try {
            backend_.set_step_token(decode_step ? std::optional<unsigned>{ids.front()} : std::nullopt);
            MiniResidentForward forward(backend_, state, workspace(&state));
            forward.set_visits(visit_first_, visit_last_);
            forward.append({state.committed(), rows}, embeddings, hidden_.span().first(elements),
                [&](MiniResidentChunk, MiniConstRows hidden) {
                    if (!pick_next && host_logits.empty()) return;
                    const auto head_rows = !verify_top.empty() ? verify_top.size() :
                        (pick_next ? std::size_t{1} : host_logits.size() / kOutputVocabulary);
                    const auto tail = hidden.last(head_rows * kHiddenWidth);
                    const auto scores = multi_pick ? verify_logits_->span() : logits_.span();
                    // Use the single-row head for every score row. A wide dense
                    // dispatch can select different arithmetic on the same device.
                    // Verify rows lever (HIP): the decoder's one pitched rows head projects every row of the window in
                    // one launch set, each row on its one-row body (project_head_rows; served cohort lanes bind the
                    // same head). A one-row window and the single pick stay in the loop below.
                    bool rows_head = false;
#if defined(__HIPCC__)
                    if (lanes_screened) {
                        greedy.enqueue_produced_rows(static_cast<unsigned>(head_rows), [&](HipGreedyRowsReply* replies) {
                            return screen_->enqueue_lanes(tail.data(), static_cast<unsigned>(head_rows), kHiddenWidth,
                                                          replies, stream_.get());
                        });
                        return;
                    }
                    if (verify_rows_ && multi_pick) {
                        project_head_rows(tail.data(), static_cast<unsigned>(head_rows), scores);
                        rows_head = true;
                    }
#else
                    if (lanes_screened) {
                        greedy.enqueue_produced_rows(static_cast<unsigned>(head_rows), [&](std::uint32_t* device_tokens) {
                            return screen_->enqueue(tail.data(),
                                ::strix::cuda::core::head_argmax::EmitIndexOrNone{device_tokens}, stream_.get(),
                                static_cast<unsigned>(head_rows), kHiddenWidth);
                        }, stream_.get());
                        return;
                    }
#endif
                    for (std::size_t row = 0; row < head_rows; ++row) {
                        const auto* input = tail.data() + row * kHiddenWidth;
                        if (screened) {
#if defined(__HIPCC__)
                            greedy.enqueue_produced([&](HipGreedyRowsReply* reply) {
                                backend_.check(screen_->enqueue(input, reply, stream_.get()));
                            });
#else
                            greedy.enqueue_produced([&](std::uint32_t* device_token) {
                                return screen_->enqueue(input,
                                    ::strix::cuda::core::head_argmax::EmitIndexOrNone{device_token}, stream_.get());
                            }, stream_.get());
#endif
                            continue;
                        }
                        const auto row_scores = scores.subspan(
                            ::strix::head::logit_row_offset(multi_pick ? static_cast<unsigned>(row) : 0U, kLogitPitch), kOutputVocabulary);
                        if (!rows_head) project_head(input, row_scores, true);
                        if (pick_next && !multi_pick) greedy.enqueue(row_scores, stream_.get());
                        if (!decode_step && !window && !host_logits.empty())
                            mini_gpu::copy(staged_logits_.get() + row * kOutputVocabulary, row_scores.data(),
                                           row_scores.size_bytes(), mini_gpu::device_to_host, stream_.get());
                    }
                    if (multi_pick) {
                        const auto picked = static_cast<unsigned>(head_rows);
                        greedy.enqueue_rows(scores.first(::strix::head::logit_rows_elements(picked, kOutputVocabulary, kLogitPitch)), picked,
                                            kLogitPitch, stream_.get());
                    }
                },
                [&] {
                    if (!pick_next) return;
                    // A replayed window program re-ran the captured picks and their pinned reply copy.
                    if (backend_.window_replayed()) greedy.replayed(static_cast<unsigned>(verify_top.size()));
                    if (decode_step && backend_.step_replayed()) greedy.replayed(1U);
                    if (verify_top.empty()) token = checked_token(greedy, 0U);
                    else for (std::size_t row = 0; row < verify_top.size(); ++row)
                        verify_top[row] = checked_token(greedy, row);
                }, [&] {
                    embed(ids, embeddings, rows, kind);
                    if (splice && !splice->empty()) splice_rows(*splice, embeddings);
                }, [&] {
                    // The optional host reply buffer can grow between calls.
                    if (host_logits.empty() || (!window && !decode_step)) return;
                    const auto scores = multi_pick ? verify_logits_->span() : logits_.span();
                    const auto score_rows = host_logits.size() / kOutputVocabulary;
                    for (std::size_t row = 0; row < score_rows; ++row) {
                        const auto offset = ::strix::head::logit_row_offset(static_cast<unsigned>(row), kLogitPitch);
                        mini_gpu::copy(staged_logits_.get() + row * kOutputVocabulary, scores.data() + offset,
                                       std::size_t{kOutputVocabulary} * sizeof(float),
                                       mini_gpu::device_to_host, stream_.get());
                    }
                }, !verify_top.empty());
        } catch (...) {
            backend_.abandon_capture();
            state.drain_or_poison([&] { mini_gpu::synchronize(stream_.get()); });
            throw;
        }
        if (!host_logits.empty()) std::copy_n(staged_logits_.get(), host_logits.size(), host_logits.data());
        if (screened) {
            // The screened pick skipped the score row; a later score read recomputes it from this head input.
            pending_scores_ = {hidden_.data() + elements - kHiddenWidth, 1U, logits_.data()};
            note_screened_pick();
        }
#if defined(__HIPCC__)
        if (lanes_screened) ++lanes_picks_;
#endif
        return token;
    }

    // Counts a greedy pick that ran screened; the lever's first one is reported once (the route ran, not only built).
    void note_screened_pick() {
        if (screened_picks_++ == 0U && head_.reason == MiniHeadReason::lever)
            std::cerr << "inkling2 head screened first pick\n";
    }

#if !defined(__HIPCC__)
    // The lever's plane over the BF16 head (true: built and usable). A compact (Q8_0) head has its own full head; a
    // plane that cannot be built (e.g. no device memory left for it) keeps the full head and says why.
    bool build_screen() {
        if (weights_.compact()) return false;
        try {
            // Scratch for a whole verify window (the lanes pick of append) and a whole cohort pass (decode_cohort, one
            // row per slot); the one-row pick uses lane 0.
            screen_.emplace(weights_.bf16("unembed.weight").data(), kOutputVocabulary, kHiddenWidth, kLogitSoftcap,
                            stream_.get(), 8U, mini_screen_lanes(max_verify_rows(), decode_rows_));
        } catch (const std::exception& error) {
            screen_.reset();
            static_cast<void>(cudaGetLastError());
            std::cerr << "inkling2 head screened plane not built: " << error.what() << '\n';
            return false;
        }
        if (screen_->usable()) return true;
        screen_.reset();
        return false;
    }
#endif

    // The score rows a screened pick skipped (the one-row pick, or a level-2 lanes pick of a cohort): recomputed on the
    // first score read (read_slot_logits, e.g. a sampled served lane) from the head inputs that pick used (still in
    // hidden_: no forward ran since), through the same per-row project_head the unscreened pick runs at the same pitched
    // rows, so the reader gets the scores of this step, never those of an earlier one.
    // The descriptor stays until every row is projected: a projection that throws leaves it pending, so a retried read
    // recomputes the rows from the same inputs instead of reading the score rows of an earlier step.
    void materialize_scores() {
        if (pending_scores_.rows == 0U) return;
        const auto pending = pending_scores_;
        for (unsigned row = 0; row < pending.rows; ++row)
            project_head(pending.input + std::size_t{row} * kHiddenWidth,
                         std::span<float>(pending.scores + ::strix::head::logit_row_offset(row, kLogitPitch),
                                          kOutputVocabulary), true);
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
    // The BF16 EXACT screened head, its scratch sized for `lanes` rows per enqueue_lanes call (1: the one-row pick).
    void emplace_screen(unsigned lanes) {
        screen_.reset();
        screen_.emplace(weights_.bf16("unembed.weight").data(), kOutputVocabulary, kHiddenWidth, kLogitSoftcap,
                        stream_.get(), 8U, lanes);
        if (!screen_->usable()) screen_.reset();
        head_.screened = screen_.has_value();
    }

    // Verify rows level 2: rebuild the screened head with as many lanes as one pass-1 group holds on this device (the
    // plane is read once for all of them, screened_head_plan::pass1_lanes against the shared memory of the device the
    // screen launches on); the served route sizes it for its cohort width (mini_screen_lanes: its pass-1 groups read the
    // plane rows together). Declined (the one-row screen kept) without a screened head or with fewer than two lanes.
    bool admit_lanes_pick() {
        if (!screen_) return false;
        int device = 0;
        mini_gpu::check(hipGetDevice(&device), "query the Mini head device");
        const auto group = core::hip_screened_head::pass1_lanes(kHiddenWidth, kMaxVerifyRows, device);
        const auto lanes = mini_screen_lanes(served_cli_route_ || explicit_packed_cohort_, served_head_wide_, group,
                                             std::min(decode_rows_, kCohortPassRows), core::screened_head_plan::kMaxLanes);
        if (lanes < 2U) return false;
        emplace_screen(lanes);
        if (screen_) {
            screen_group_lanes_ = std::min(group, lanes);
            return true;
        }
        emplace_screen(1U);
        return false;
    }

    // Rows a verify window (or the incumbent cohort body) screens through the lanes pick: one pass-1 group, as before the
    // served screen was sized for the cohort width.
    [[nodiscard]] unsigned verify_screen_lanes() const noexcept {
        return screen_ ? std::min(screen_->max_lanes(), screen_group_lanes_) : 0U;
    }
#endif

    // Why grouped prompt prefill is off for this decoder (nullptr: it may group); see prefill_group_first.
    [[nodiscard]] const char* group_refusal() const noexcept {
        MiniGroupFacts facts;
        facts.emits_first_route = served_cli_route_ && prefill_emits_first();
        facts.decode_rows = decode_rows_;
        facts.lowbit_timing = static_cast<bool>(lowbit_timing_);
        facts.compact_prompt_weights = backend_.lowbit_applies(MiniAppendKind::prefill, kMiniGroupSoloRows + 1U);
        // Static integer projections are load-wide. Request-scoped classes are checked per candidate.
        facts.integer_class = backend_.integer_prefill() || (!prompt_integer_rows_ &&
            (backend_.prefill_iu4_selected() || backend_.moe_w4a4_bound() || backend_.dense_a4w4_selected()));
        facts.narrow_expert_image = weight_plan_.narrow_bytes() != 0U;
        facts.draft_taps = !draft_taps_.span().empty() &&
            (group_refuse_draft_taps_ ? *group_refuse_draft_taps_ : envcfg::flag("STRIX_INKLING_GROUP_TAPS_REFUSE", true));
        return mini_group_refusal(facts);
    }

    void move_visit_state(unsigned visit, std::byte* host, std::size_t bytes, bool save, bool live_ring_only) {
        const auto regions = session::visit_state_regions(layout_, mini_schedule().at(visit), committed(), live_ring_only);
        auto& slot = *slots_.front();
        const auto planes = slot.planes();
        const auto history = slot.history();
        std::size_t at = 0;
        for (const auto& r : regions) {
            void* device = r.plane == session::VisitStatePlane::keys ? static_cast<void*>(planes.keys.data() + r.offset)
                : r.plane == session::VisitStatePlane::values ? static_cast<void*>(planes.values.data() + r.offset)
                : static_cast<void*>(history.data() + r.offset);
            const auto n = static_cast<std::size_t>(r.bytes());
            if (at + n > bytes) throw std::invalid_argument("Inkling 2 Mini: visit state buffer too small");
            if (save) mini_gpu::copy(host + at, device, n, mini_gpu::device_to_host, stream_.get());
            else mini_gpu::copy(device, host + at, n, mini_gpu::host_to_device, stream_.get());
            at += n;
        }
        if (at != bytes) throw std::invalid_argument("Inkling 2 Mini: visit state bytes differ from the layout");
        mini_gpu::synchronize(stream_.get());
    }

    unsigned append_prefill(MiniResidentSessionState& state, std::span<const unsigned> prompt, bool project_final,
                            std::span<float> logits = {}) {
        validate_inputs(state, prompt, logits);
        return state.append_sequence(prompt, [&](std::span<const unsigned> chunk, bool last) {
            const bool project = last && project_final;
            return append(state, chunk, project, project ? logits : std::span<float>{});
        }, prefill_rows_, served_cli_route_ ? call_tail_rows(prompt.size()) : tail_rows_);
    }

    // Tail rows one prefill call of `rows` rows absorbs (mini_call_tail_rows within the admitted capacity).
    [[nodiscard]] unsigned call_tail_rows(std::size_t rows) const noexcept {
#if defined(__HIPCC__)
        return mini_call_tail_rows(rows, prefill_rows_, tail_rows_,
                                   [](unsigned enlarged) { return MiniResidentBackend::admits_chunk_rows(enlarged); });
#else
        (void)rows;
        return 0U;
#endif
    }

    static unsigned admitted_tail_rows(unsigned chunk_rows, unsigned tail_rows) noexcept {
#if defined(__HIPCC__)
        if (tail_rows == 0U) return 0U;
        return mini_prefill_tail_rows(chunk_rows, tail_rows, MiniResidentBackend::admits_chunk_rows(chunk_rows + tail_rows));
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
        return mini_admitted_tail_capacity(chunk_rows, tail_rows,
                                           [](unsigned enlarged) { return MiniResidentBackend::admits_chunk_rows(enlarged); });
#else
        (void)chunk_rows;
        (void)tail_rows;
        return 0U;
#endif
    }

    // The served route lever is admitted on both backends (mini_served_prefill_emits_first).
    static constexpr bool admits_served_route(bool requested) noexcept {
#if defined(__HIPCC__)
        return mini_served_prefill_emits_first(true, requested);
#else
        return mini_served_prefill_emits_first(false, requested);
#endif
    }

    unsigned prefill_rows_, tail_rows_, decode_rows_, slot_capacity_, verify_limit_, max_rows_;
    MiniSessionStatePlan layout_;
    MiniResidentWeightPlan weight_plan_;
    mini_gpu::StreamOwner stream_;
    mini_gpu::Buffer<std::uint8_t> weight_storage_;
    mini_gpu::Buffer<std::uint8_t> narrow_storage_;
    mini_gpu::Buffer<std::uint8_t> cold_storage_;
    std::optional<unsigned> cold_loaded_;  // narrow expert image (empty without the lever)
    mini_gpu::Buffer<float> activations_, history_backup_;
    unsigned visit_first_ = 0U, visit_last_ = kLogicalVisits;   // set_visit_range (pair prefill stage)
    mini_gpu::Buffer<std::uint16_t> kv_backup_;
    mini_gpu::Buffer<float> embeddings_, hidden_, logits_;
    std::optional<mini_gpu::Buffer<std::uint16_t>> splice_staging_;  // allocated by the first provided-rows prefill
    mini_gpu::Buffer<std::uint16_t> draft_taps_;
    // SCL contrast tap (tap_scores): norm.weight on the host, the early-exit row and its head scores (first use).
    std::vector<float> tap_scale_;
    std::optional<mini_gpu::Buffer<float>> tap_row_, tap_logits_;
    unsigned tape_rows_;
    mini_gpu::Buffer<float> convolution_tape_;
#if !defined(__HIPCC__)
    mini_gpu::Buffer<std::uint32_t> token_ids_;
#endif
    MiniResidentWeights weights_;
#if defined(__HIPCC__)
    // One immutable target image for consumers of the raw proposal head.
    std::unique_ptr<lowprec::hip_backend::w6::ResidentImage> selector_w6_head_;
#endif
    MiniResidentBackend backend_;
    std::optional<MiniLowBitTiming> lowbit_timing_;
    std::vector<std::unique_ptr<Slot>> slots_;
    std::vector<MiniResidentAppendGroup> groups_;
    std::vector<unsigned> pass_ids_;    // decode_slots input snapshot
    std::vector<unsigned> pass_picks_;  // decode_slots picks, published after the last pass
    std::optional<mini_gpu::Buffer<float>> group_heads_;  // the last row of each member of the last prompt group
    std::optional<bool> group_refuse_draft_taps_;  // resolved at HIP server load
    bool served_cli_route_;             // served route lever, fixed at construction (admits_served_route)
    [[maybe_unused]] bool explicit_packed_cohort_;  // HIP decode form independent of prefill
    std::function<bool(std::uint64_t, std::uint64_t)> prompt_integer_rows_;  // set_prompt_integer_rows (empty: no integer class)
    bool calibrated_decode_;            // calibrated decode-only image bound (BF16 prefill rows, compact decode rows)
    core::ResidentGreedy greedy_;
    std::optional<mini_gpu::Buffer<float>> verify_logits_;
    std::optional<core::ResidentGreedy> verify_greedy_;
    // Verify rows lever (set_verify_rows): effective state and slot 0's convolution tape.
    bool verify_rows_{false};
    std::optional<mini_gpu::Buffer<float>> conv_tape_;
    // Served verify windows (set_slot_windows) and the convolution tapes of slots 1.. (slot 0 binds conv_tape_).
    bool slot_windows_{false};
    std::optional<std::uint32_t> staged_window_;  // the slot holding the one staged served window
    std::unique_ptr<mini_gpu::Buffer<float>> slot_tapes_;

    [[nodiscard]] std::uint64_t slot_tape_elements() const {
        const bool taped = verify_rows_ || (verify_limit_ > kMaxVerifyRows && tape_rows_ != 0U);
        return slot_windows_ && taped && envcfg::flag("STRIX_INKLING_SERVE_SLOT_TAPES", true)
            ? std::uint64_t{max_verify_rows()} * layout_.convolution_row_elements() : 0U;
    }

    // Under served windows and the verify rows lever, every slot past slot 0 binds its own tape (slot 0: set_verify_rows).
    void bind_slot_tapes() {
        const auto per_slot = static_cast<std::size_t>(slot_tape_elements());
        if (per_slot == 0U || slots_.size() < 2U) return;
        const auto needed = per_slot * (slots_.size() - 1U);
        for (std::size_t slot = 1; slot < slots_.size(); ++slot)
            if (const auto* state = slots_[slot]->active_state(); state && state->staged())
                throw std::logic_error("bind resident slot tapes outside a staged append");
        std::unique_ptr<mini_gpu::Buffer<float>> replacement;
        if (!slot_tapes_ || slot_tapes_->span().size() < needed) {
            replacement = std::make_unique<mini_gpu::Buffer<float>>(needed);
            backend_.invalidate_window_graphs();
        }
        auto& tape = replacement ? *replacement : *slot_tapes_;
        for (std::size_t slot = 1; slot < slots_.size(); ++slot)
            slots_[slot]->bind_convolution_tape(tape.span().subspan((slot - 1U) * per_slot, per_slot),
                                                max_verify_rows());
        if (replacement) slot_tapes_ = std::move(replacement);
    }
    // Head inputs and pitched score rows of the last pick that skipped its scores (materialize_scores).
    struct PendingScores {
        const float* input = nullptr;
        unsigned rows = 0U;
        float* scores = nullptr;
    } pending_scores_;
    std::optional<Screen> screen_;
    PlainRowRoute plain_row_;  // set_plain_row_route: the speculator's one-row steps (empty: this decoder's decode)
    unsigned cohort_tap_rows_ = 0U;
    std::vector<std::unique_ptr<mini_gpu::Buffer<std::uint16_t>>> slot_draft_taps_;
    std::vector<std::uint64_t> slot_sequences_;

    [[nodiscard]] std::span<std::uint16_t> bound_draft_taps(const MiniResidentSessionState* state) {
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
        return group_draft_taps(slot).first(MiniDSparkTapPlan::elements(position));
    }
    [[nodiscard]] std::uint64_t cohort_tap_sequence(unsigned slot) const {
        return slot == 0U ? slot0_sequence_ : slot_sequences_.at(slot);
    }

    bool slot0_taps_stale_{false};  // a slot-0 row ran in a grouped forward (no tap store) since the slot's reset
    std::uint64_t slot0_sequence_{0};  // reset_slot(0) calls (slot0_sequence)
    void mixed_pass(std::span<const ::strix::session::SlotRows> lanes, std::span<const std::uint32_t> ids,
                    std::span<std::uint32_t> top, [[maybe_unused]] bool reads_scores) {
        const auto rows = static_cast<unsigned>(ids.size());
        staged_groups_.clear();
        groups_.clear();
        std::size_t at = 0;
        bool includes_slot0 = false;
        for (const auto& lane : lanes) {
            auto& state = slots_.at(lane.slot)->state();
            validate_inputs(state, ids.subspan(at, lane.rows), {});
            at += lane.rows;
            auto& history = mixed_history_.at(lane.slot);
            auto& kv = mixed_kv_.at(lane.slot);
            if (!history) history = std::make_unique<mini_gpu::Buffer<float>>(session::cache_buffer_elements<float>(layout_.convolution_elements()));
            if (!kv) kv = std::make_unique<mini_gpu::Buffer<std::uint16_t>>(mini_resident_max_kv_checkpoint_elements());
            const ::strix::session::KvAppendChunk chunk{state.committed(), lane.rows};
            staged_groups_.push_back({&state, chunk, history->span(), kv->span()});
            groups_.push_back({&state, chunk});
            includes_slot0 = includes_slot0 || lane.slot == 0U;
        }
        if (includes_slot0 && cohort_tap_rows_ == 0U && !draft_taps_.span().empty()) slot0_taps_stale_ = true;
        const auto embeddings = embeddings_.span().first(std::size_t{rows} * kHiddenWidth);
        const auto hidden = hidden_.span().first(embeddings.size());
        const auto logits = logits_.span().first(::strix::head::logit_rows_elements(rows, kOutputVocabulary, kLogitPitch));
#if defined(__HIPCC__)
        // The aggregate may exceed the solo verify width. Every query still
        // needs the solo verify attention geometry.
        constexpr auto kind = MiniAppendKind::verify;
#else
        const auto kind = rows <= kMaxVerifyRows ? MiniAppendKind::verify : MiniAppendKind::decode;
#endif
        pass_ids_.assign(ids.begin(), ids.end());
        select_lowbit_cohort(groups_, rows);
#if defined(__HIPCC__)
        const bool lanes_screened = mini_served_pass_screened(served_lanes_pick_, reads_scores,
            backend_.lowbit_applies(MiniAppendKind::decode, rows), rows, rows, screen_ ? screen_->max_lanes() : 0U);
#else
        const bool lanes_screened = mixed_screened_head_enabled() && mini_cohort_lanes_screened(
            false, screen_.has_value(), head_.reason, rows, screen_ ? screen_->max_lanes() : 0U,
            weights_.compact_head_bound() && backend_.lowbit_chunk());
#endif
        MiniResidentForward forward(backend_, workspace());
#if !defined(__HIPCC__)
        // Mixed program (mixed_kernel): the pass replays the captured cohort program of its row width with the lanes'
        // windows in the step block (exec::make_cohort_window_step): the lane kernels attend and convolve each window
        // causally (state::lane_continues_window) and a staged window records its convolution tape on the device, so a
        // partial commit stays copies. Declined (or off): the eager packed forward below.
        const auto width = mixed_program_width(lanes, rows);
        if (width != 0U) backend_.prepare_route(width, kind_of_rows(width));
        bool graphed = false;
        const auto captures_before = backend_.mixed_graphs().instantiations();
        const bool failed_before = width != 0U && backend_.mixed_graphs().policy().failed(width);
#else
        constexpr unsigned width = 0U;
        constexpr bool graphed = false;
#endif
        MiniResidentSessionState::stage_batch(backend_, std::span<const MiniResidentSessionState::StagedGroup>(staged_groups_), [&] {
#if !defined(__HIPCC__)
            if (width != 0U) graphed = mixed_program(lanes, width, forward);
#endif
            if (!graphed) {
                forward.run_batch(groups_, rows, embeddings, hidden, [&] {
                    embed(pass_ids_, embeddings, rows, kind, rows);
                });
            }
            // Batched head (mixed_graph): the mixed pass's picks are read as tokens only (the shared decoder accepts on
            // ids), so every row picks through the lanes form of the EXACT screened head (one plane read for the pass,
            // each row bitwise its one-row token, as decode_cohort) instead of one full BF16 head read per row.
            if (lanes_screened) {
#if defined(__HIPCC__)
                greedy_.enqueue_produced_rows(rows, [&](HipGreedyRowsReply* replies) {
                    return screen_->enqueue_lanes(hidden.data(), rows, kHiddenWidth, replies, stream_.get());
                });
#else
                greedy_.enqueue_produced_rows(rows, [&](std::uint32_t* device_tokens) {
                    return screen_->enqueue(hidden.data(),
                        ::strix::cuda::core::head_argmax::EmitIndexOrNone{device_tokens}, stream_.get(), rows,
                        kHiddenWidth);
                }, stream_.get());
#endif
                return;
            }
#if defined(__HIPCC__)
            project_head_rows(hidden.data(), rows, logits_.span().first(std::size_t{rows} * kLogitPitch));
#else
            for (unsigned r = 0; r < rows; ++r)
                project_head(hidden.data() + std::size_t{r} * kHiddenWidth,
                             logits.subspan(::strix::head::logit_row_offset(r, kLogitPitch), kOutputVocabulary), true);
#endif
            greedy_.enqueue_rows(logits, rows, kLogitPitch, stream_.get());
        }, [&] {
            for (unsigned r = 0; r < rows; ++r) (void)checked_token(greedy_, r);
        });
        for (unsigned r = 0; r < rows; ++r) top[r] = greedy_.token(r);
        if (lanes_screened) {
            pending_scores_ = {hidden.data(), rows, logits.data()};  // a score read projects from hidden_ (materialize)
            ++mixed_screened_;
        }
        const auto physical_rows = graphed ? width : rows;
        mixed_slot_work_.physical_rows += physical_rows;
        mixed_slot_work_.max_pass_rows = std::max(mixed_slot_work_.max_pass_rows, physical_rows);
        ++mixed_slot_work_.passes;
        if (!graphed) ++mixed_slot_work_.eager;
        ++mixed_passes_;
#if !defined(__HIPCC__)
        const bool capture_failed = width != 0U && !failed_before && backend_.mixed_graphs().policy().failed(width);
        if (capture_failed || captures_before != backend_.mixed_graphs().instantiations()) ++mixed_slot_work_.captures;
        else if (graphed) ++mixed_slot_work_.replays;
        if (graphed && mixed_graphed_++ == 0U)
            std::fprintf(stderr, "Inkling CUDA mixed program width=%u rows=%u lanes=%zu\n", width, rows, lanes.size());
#endif
    }
#if !defined(__HIPCC__)
    static MiniAppendKind kind_of_rows(unsigned count) {
        return count <= kMaxVerifyRows ? MiniAppendKind::verify : MiniAppendKind::decode;
    }
    // STRIX_INKLING_MIXED_PROGRAM=1 (opt-in, default off): the mixed pass replays one cohort program per width; off, it
    // keeps the eager packed forward (byte-identical to the incumbent pass).
    static bool mixed_program_enabled() {
        static const bool on = serve::mixed_program_enabled();
        return on;
    }
    // The program width of a mixed pass, 0 = eager: two or more lanes (one lane is the window program's), the rows of a
    // step block, programs on and the slot directory published.
    [[nodiscard]] std::uint32_t mixed_program_width(std::span<const ::strix::session::SlotRows> lanes, unsigned rows) const {
        if (!mixed_program_enabled() || !cohort_policy_.enabled || lanes.size() < 2U || rows > exec::kStepMaxRows ||
            slot_directory_.span().empty())
            return 0U;
        return cohort_policy_.width(rows, decode_rows_);
    }
    // Replays (or captures) the mixed program of `width` over groups_ (the staged lanes); false = not replayed, run eager.
    template <class Forward>
    bool mixed_program(std::span<const ::strix::session::SlotRows> lanes, std::uint32_t width, Forward& forward) {
        mixed_windows_.clear();
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto& state = *groups_[i].state;
            // The directory must name the tape this lane records into (tapes are rebound when slots are added).
            const auto* tape = state.convolution_tape_data();
            const auto& entry = slot_directory_host_.at(std::size_t{kMiniLaneTape} * slot_capacity_ + lanes[i].slot);
            if (state.taping_rows() != 0U && (!tape || entry.base != reinterpret_cast<std::uint64_t>(tape)))
                publish_slot_directory();
            mixed_windows_.push_back({lanes[i].slot, state.committed(), lanes[i].rows, state.taping_rows() != 0U});
        }
        const auto block = exec::make_cohort_window_step(mixed_windows_, pass_ids_, width,
                                                         static_cast<std::uint32_t>(slots_.size()), cohort_context_);
        const auto program_rows = std::size_t{width} * kHiddenWidth;
        const exec::CohortProgramKey key{.width = width, .step = exec::CohortStepClass::mixed,
            .epilogue = exec::CohortEpilogue::scores, .format = static_cast<std::uint64_t>(backend_.lowbit_chunk())};
        auto* device_block = backend_.mixed_block();
        auto program = [&] {
            padded_groups_.assign(groups_.begin(), groups_.end());
            for (auto rows = static_cast<std::uint32_t>(pass_ids_.size()); rows < width; ++rows)
                padded_groups_.push_back({groups_.front().state, {groups_.front().chunk.first_position, 1U}});
            forward.run_batch(padded_groups_, width, embeddings_.span().first(program_rows),
                              hidden_.span().first(program_rows), [&] {
                embed_lanes(embeddings_.span().first(program_rows), width, kind_of_rows(width), device_block);
            });
        };
        const bool had_failed = backend_.mixed_graphs().policy().failed(width);
        const bool ran = backend_.try_mixed_graph(true, block, [&] {
            auto lanes_view = cohort_lanes(lanes.front().slot, width);
            lanes_view.lanes = exec::step_lane_view(device_block, slot_directory_.data(), slot_capacity_, width);
            lanes_view.tape_groups = static_cast<std::uint32_t>(lanes.size());
            for (std::size_t i = 0; i < lanes.size(); ++i)
                lanes_view.tape_base[i] = reinterpret_cast<std::uintptr_t>(groups_[i].state->convolution_tape_data());
            return lanes_view;
        }, program, key);
        if (!ran && !had_failed && backend_.mixed_graphs().policy().failed(width))
            std::fprintf(stderr, "Inkling CUDA mixed program width=%u capture=failed fallback=eager\n", width);
        return ran;
    }
    std::vector<exec::CohortWindow> mixed_windows_;
    std::uint64_t mixed_graphed_ = 0;
    // STRIX_INKLING_MIXED_SCREENED_HEAD=0: the mixed pass keeps one full head per row (A/B switch).
    static bool mixed_screened_head_enabled() {
        static const bool on = envcfg::flag("STRIX_INKLING_MIXED_SCREENED_HEAD", true);
        return on;
    }
#endif
    serve::CohortVerifyWork mixed_slot_work_{};
    std::vector<MiniResidentSessionState::StagedGroup> staged_groups_;
    std::vector<std::unique_ptr<mini_gpu::Buffer<float>>> mixed_history_;
    std::vector<std::unique_ptr<mini_gpu::Buffer<std::uint16_t>>> mixed_kv_;
    std::uint64_t mixed_passes_ = 0, mixed_calls_ = 0, mixed_rows_ = 0, mixed_lanes_ = 0, mixed_screened_ = 0;
    void taps_skip_group(std::span<const unsigned> slots) noexcept {
        if (cohort_tap_rows_ == 0U && !draft_taps_.span().empty() &&
            std::ranges::find(slots, 0U) != slots.end()) slot0_taps_stale_ = true;
    }
#if !defined(__HIPCC__)
    bool window_programs_{false};  // set_window_programs: the owner decides (the CUDA CLI: on for the EXACT levers)
#endif
#if defined(__HIPCC__)
    bool served_lanes_pick_{false};  // served cohort passes may pick through the lanes screen (set_verify_rows)
    bool verify_lanes_pick_{false};  // verify rows level 2 admitted (set_verify_rows): lanes screened picks
    unsigned screen_group_lanes_{0};  // lanes one pass-1 group stages (admit_lanes_pick): the verify windows' cap
    // Served cohort head (mini_screen_lanes): the screen sized for the cohort width (default on);
    // STRIX_INKLING_SERVED_HEAD_WIDE=0 keeps it at one pass-1 group (wider served passes take the pitched rows head).
    const bool served_head_wide_{strix::envcfg::flag("STRIX_INKLING_SERVED_HEAD_WIDE", true)};
#endif
    bool screened_graph_{false};
    MiniHead head_{};                  // the effective greedy head (set_screened_head / release_screen)
    std::uint64_t screened_picks_{};  // greedy picks that ran screened (note_screened_pick)
    std::uint64_t lanes_picks_{};     // multi-row picks through the lanes screened head (lanes_picks)
    std::uint64_t served_lane_passes_{};  // served cohort passes run in lane mode (mini_served_pass_lanes)
    std::uint64_t served_screened_passes_{};  // served passes picked by the screened lanes head
    std::array<unsigned, kMiniWideVerifyRows> verify_ids_{}, verify_top_{};
    std::unique_ptr<float, detail::MiniPinnedLogitsDeleter> staged_logits_;
    std::size_t staged_logits_size_{};
    unsigned last_logit_rows_{};
    unsigned cohort_context_{};
    std::vector<state::SlotEntry> slot_directory_host_;
#if defined(__HIPCC__)
    // Cohort lane mode (EXACT: each lane keeps its one-row step bits), on by default for the served passes and the
    // incumbent cohort body; STRIX_INKLING_HIP_LANES=0 keeps one launch per lane for those stages.
    const bool hip_eager_lanes_{strix::envcfg::flag("STRIX_INKLING_HIP_LANES", true)};
    const bool hip_cohort_graphs_{strix::envcfg::flag("STRIX_COHORT_GRAPHS", true)};
    mini_gpu::Buffer<state::SlotEntry> slot_directory_{(hip_eager_lanes_ || backend_.step_graphs()) ?
        std::size_t{kMiniLaneStates} * slot_capacity_ : 0U};
#else
    mini_gpu::Buffer<state::SlotEntry> slot_directory_{std::size_t{kMiniLaneStates} * slot_capacity_};
#endif
    std::vector<exec::CohortLane> cohort_lanes_;
    serve::CohortVerifyWork decode_slot_work_{};
#if !defined(__HIPCC__)
    mini_gpu::Buffer<float> split_scores_{slot_capacity_ > decode_rows_ ? std::size_t{slot_capacity_} * kLogitPitch : 0U};
    unsigned split_score_rows_ = 0U;
    exec::CohortProgramPolicy cohort_policy_{exec::resolve_cohort_programs()};
    mini_gpu::Buffer<std::uint32_t> lane_ids_{exec::kStepMaxRows};
    mini_gpu::Buffer<std::uint32_t> lane_anchor_{1U};
    std::vector<MiniResidentAppendGroup> padded_groups_;
    std::bitset<exec::kStepMaxRows> reported_cohort_replays_;
    std::bitset<exec::kStepMaxRows> reported_padded_cohort_replays_;
    std::uint64_t full_cohort_replays_ = 0;
    std::uint64_t padded_cohort_replays_ = 0;
#endif
};

}  // namespace strix::inkling2
