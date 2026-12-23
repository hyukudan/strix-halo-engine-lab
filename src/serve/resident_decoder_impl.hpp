#pragma once

#include "serve/resident_decoder.hpp"
#include "strix/serve/cohort_passes.hpp"
#include "strix/serve/prefill_group_rows.hpp"
#include "strix/serve/startup_phases.hpp"
#include "core/lowprec_resident_projection.hpp"
#include "strix/serve/step_family_timer_device.hpp"
#include "core/resident_q8_rows.hpp"
#include "strix/attn/prepared_lanes.hpp"
#include "strix/profile/decline.hpp"
#include "strix/session/embed_splice_device.hpp"
#include "strix/numeric/bf16_bits.hpp"

#include <chrono>
#include <numeric>

namespace strix::serve {

// The resident runtime's native backend: HIP when compiled by hipcc, CUDA otherwise (as admits_resident_draft_verify).
#if defined(__HIPCC__)
inline constexpr bool kResidentKvCuda = false;
#else
inline constexpr bool kResidentKvCuda = true;
#endif

template <class Binding>
ResidentDecoder<Binding>::ResidentDecoder(const std::string& checkpoint, unsigned max_positions, unsigned max_chunk_rows,
                    bool packed_decode, bool step_graphs,
                    weight::RoleStorage storage, unsigned verify_rows,
                    bool capture_draft_taps, unsigned decode_rows, unsigned tail_rows,
                    bool narrow_experts, bool controller_one_plane, bool served_route,
                    LowBitRows lowbit, unsigned slot_capacity,
                    bool wide_verify, bool explicit_packed_cohort,
                    kv::Form kv_form, unsigned kv_host_tail_rows, bool sp3_experts,
                    unsigned cold_layers, unsigned mixed_verify_rows, bool paged_kv,
                    TensorFormats tensor_formats,
                    weight::microscaled::Nvfp4ScaleSearch narrow_policy,
                    const std::filesystem::path& affine_dir, bool resident_draft_window,
                    bool wide_serve, bool keep_checkpoint_experts, ResidentHeadScreenPolicy head_screen_policy)
    : prefill_rows_(Backend::checked_chunk_rows(max_chunk_rows)),
      tail_rows_((admits_served_route(served_route) ? admitted_tail_capacity : admitted_tail_rows)(
          prefill_rows_, tail_rows <= std::numeric_limits<unsigned>::max() - prefill_rows_
              ? tail_rows : throw std::invalid_argument("resident decoder: invalid prefill tail"))),
      decode_rows_(Backend::checked_chunk_rows(decode_rows)),
      mixed_verify_rows_(std::max(std::min(decode_rows_, kMixedVerifyPassLimit),
                                  std::min(mixed_verify_rows, kMixedVerifyWidePassLimit))),
      slot_capacity_(std::max(decode_rows_, slot_capacity)),
      verify_limit_(Model::verify_limit(wide_verify, packed_decode)),
      max_rows_(std::max({Backend::checked_chunk_rows(prefill_rows_ + tail_rows_),
                          wide_verify ? verify_limit_ : std::min(verify_limit_, verify_rows),
                          decode_rows_, mixed_verify_rows_})),
      wide_serve_(wide_serve),
      layout_(max_positions, wide_serve_ ? std::min(max_positions, std::max(prefill_rows_ + tail_rows_, verify_limit_))
                                         : max_rows_,
              admit_resident_kv_form(Model::kv_form(kv_form, kv_host_tail_rows, paged_kv), paged_kv, kResidentKvCuda),
              kv_host_tail_rows, paged_kv ? Model::head_width : 0U, serve_ring_capacity(wide_serve_, kv_host_tail_rows),
              paged_kv ? resident_page_rows(true, kv_form, slot_capacity != 0U) : attn::kv_grouped_rows::page_rows),
      resident_draft_window_(resident_draft_window && kv_windows_supported() && cold_layers == 0U),
      head_policy_(tensor_formats.head_policy()),
      weight_plan_(measure_startup("weights_open_plan", [&] {
          return Model::read_weight_plan(checkpoint, storage, lowbit, narrow_experts, sp3_experts,
                                         cold_layers, tensor_formats, head_policy_, narrow_policy, affine_dir,
                                         keep_checkpoint_experts);
      })),
      weight_storage_(weight_plan_),
      activations_(Model::activation_elements(max_rows_)),
      history_backup_(session::cache_buffer_elements<float>(layout_.convolution_elements())),
      kv_backup_(Model::kv_checkpoint_elements()), embeddings_(std::size_t{max_rows_} * Model::hidden_width),
      hidden_(embeddings_.span().size()), logits_(std::size_t{std::max(decode_rows_, mixed_verify_rows_)} * kLogitPitch),
      draft_taps_(capture_draft_taps ? TapPlan::elements(max_positions) : 0U),
      tape_rows_(std::min(verify_limit_, verify_rows) > 1U ? std::min(verify_limit_, verify_rows) : 0U),
      convolution_tape_(std::size_t{tape_rows_} * layout_.convolution_row_elements()),
#if defined(__HIPCC__)
      token_ids_(resident_prefill_pinned() ? max_rows_ : 0U),
#else
      token_ids_(max_rows_ + (layout_.paged() && resident_prefill_live_positions() ?
                              std::min(max_rows_, kResidentPrefillGraphMaxRows) : 0U)),
#endif
      weights_(measure_startup("weights_upload", [&] {
          return weight_storage_.upload(stream_.get(), controller_one_plane, lowbit,
              tensor_formats.attention_policy().replaces_bf16());
      })),
      head_screen_policy_(head_screen_policy), tensor_formats_(tensor_formats),
      tensor_weights_(tensor_formats.target() ? measure_startup("weights_projection_images", [&] {
          return std::make_unique<TargetTensorWeights>(checkpoint, tensor_formats, head_policy_,
                                                       lowprec::kTensorProjectionMaxRows, max_rows_, stream_.get());
      }) : nullptr),
      backend_(weights_, max_rows_, stream_.get(), packed_decode, step_graphs && replayable_kv() && cold_layers == 0U,
               admits_served_route(served_route) || explicit_packed_cohort, lowbit.arithmetic, verify_limit_,
               cold_layers ? std::function<void(unsigned)>{[this](unsigned layer) {
                   weight_storage_.load_cold_experts(stream_.get(), layer);
               }} : std::function<void(unsigned)>{}),
      lowbit_timing_(std::move(lowbit.timing)), served_cli_route_(admits_served_route(served_route)),
      explicit_packed_cohort_(explicit_packed_cohort),
      calibrated_decode_(lowbit.admitted != nullptr && lowbit.decode_only &&
                         (weights_.compact() || weights_.compact_head_bound())),
      greedy_(std::max(decode_rows_, mixed_verify_rows_), Model::output_vocabulary) {
    backend_.programs().set_cohort_step_graphs(replayable_kv() && cold_layers == 0U &&
        cohort_policy_.capture_enabled(step_graphs, Backend::kBackendHip && decode_rows_ > 1U));
    if (tensor_formats.attention())
        backend_.bind_tensor_weights(*tensor_weights_, tensor_formats.attention_policy());
    // Tensor images join the group only when each is height-invariant up to the prefill pass rows (a member's rows
    // then get their solo bits inside the group call); otherwise the NVFP4 expert group stays refused.
    if (weight_plan_.repacked_prompt_experts() && tensor_images_rows_invariant(max_rows_))
        repacked_prefill_groups_ = backend_.supports_repacked_prefill_groups();
#if defined(__HIPCC__)
    const bool screenable = has_tensor_head() ? admit_packed_candidate_head() :
        (!weights_.compact_head_bound() || weights_.bf16_bound());
    if (screenable && core::hip_screened_head::enabled()) {
        if (head_screen_policy_.require_matching_screen && has_tensor_head() &&
            !screen_matches(ResidentAppendKind::decode, 1U)) {
            profile::record_decline({"STRIX_RESIDENT_PACKED_HEAD_SCREEN", "on", "off", profile::DeclineOrigin::load,
                "served HIP head", "screen rescore and tensor head use different reductions"}, std::cerr);
        } else {
            build_screen(1U);
        }
    }
    head_ = {screen_.has_value(), HeadReason::hip_binding};
    // FAST: the decode-only low-bit head keeps its BF16 rows resident, so its score rows take the exact BF16 rows
    // of their largest scores (core::hip_screened_head::ResidentRescore; STRIX_HEAD_RESCORE=0: the SP4 scores).
    if (weights_.compact_head_bound() && weights_.bf16_bound() && core::screened_head_plan::rescore_enabled()) {
        rescore_.emplace(Model::unembed(weights_).data(), Model::output_vocabulary, Model::hidden_width, Model::logit_softcap,
                         std::min(decode_rows_, core::screened_head_plan::kMaxRescoreLanes));
        if (!rescore_->usable()) rescore_.reset();
        if (rescore_)
            std::cerr << Model::log_name << " head rescore k " << core::screened_head_plan::kRescoreResidentK << " lanes "
                      << rescore_->max_lanes() << " scratch_kib " << (rescore_->device_bytes() >> 10U) << '\n';
    }
#endif
#if !defined(__HIPCC__)
    if (!replayable_kv()) cohort_policy_.enabled = false;
    if (head_policy().retain_bf16())
        measure_startup("head_prepare", [&] { prepare_banded_head(); });
#endif
    cohort_context_ = max_positions;
    // Lazy ON admits slot 0 through the lane fit check; OFF allocates it exactly as the eager incumbent.
    if (device::served_kv_lazy() && slot_capacity != 0U && !layout_.paged() && layout_.kv_form() == kv::Form::bf16) {
        slots_.resize(1U);
        ensure_slot(0U);
    } else {
        allocate_slots(1U);
    }
    // A staged verify window records the input rows of every convolution stream, so a partial commit rebuilds
    // the histories by copies instead of replaying the kept rows (session::RowAppendState convolution tape).
    if (tape_rows_ != 0U) slots_.front()->bind_convolution_tape(convolution_tape_.span(), tape_rows_);
    reset_gate_session();
}

template <class Binding>
ResidentDecoder<Binding>::~ResidentDecoder() {
    try { discard_decode_advance(); } catch (...) {}
    if (envcfg::flag("STRIX_DECODE_GRAPH_STATS", false)) {
        std::fprintf(stderr,
            "strix-decode-advance/v1 model=%s plain_submit=%llu plain_use=%llu plain_discard=%llu "
            "solo_verify_submit=%llu solo_verify_use=%llu mixed_verify_submit=%llu mixed_verify_use=%llu\n",
            Model::model_id, plain_advance_submitted_, plain_advance_used_, plain_advance_discarded_,
            solo_preview_submitted_, solo_preview_used_, mixed_preview_submitted_, mixed_preview_used_);
        const auto report = [](const char* route, const auto& graph) {
            const auto& work = graph.submissions();
            std::fprintf(stderr, "strix-decode-graph/v1 model=%s route=%s enabled=1 "
                         "captures=%u host_graph_launches=%llu graph_nodes=%llu graph_rows=%llu "
                         "host_graph_launches_per_graph_row=%.6f\n",
                         Model::model_id, route, graph.instantiations(), static_cast<unsigned long long>(work.launches),
                         static_cast<unsigned long long>(work.nodes), static_cast<unsigned long long>(work.rows),
                         work.rows ? static_cast<double>(work.launches) / static_cast<double>(work.rows) : 0.0);
        };
        if (backend_.programs().step_graphs()) {
            report("plain", backend_.programs().step_graph());
            report("verify", backend_.programs().window_graphs());
        }
        if (backend_.programs().cohort_step_graphs() && cohort_policy_.enabled) {
            report("cohort", backend_.programs().cohort_graphs());
            if (const auto* programs = backend_.programs().wide_cohort_programs()) report("cohort-wide", *programs);
            if (const auto* programs = backend_.programs().mixed_programs()) report("mixed", *programs);
        } else if (!backend_.programs().step_graphs()) {
            std::fprintf(stderr, "strix-decode-graph/v1 model=%s enabled=0\n", Model::model_id);
        }
    }
    backend_.programs().abandon_capture();
    backend_.programs().invalidate_width_graphs();
    // The run's witness of the lever's screened route (0: no greedy pick ran screened).
    if (head_.reason == HeadReason::lever) std::cerr << Model::log_name << " head screened picks " << screened_picks_ << '\n';
}

template <class Binding>
unsigned ResidentDecoder<Binding>::prefill_spliced(std::span<const unsigned> prompt, const session::EmbedSplice& splice,
                               std::span<float> logits) {
    if (splice.empty()) return prefill(prompt, logits);
    return append_provided_rows(slots_.front()->state(), prompt, splice, true,
                                served_cli_route_ ? call_tail_rows(prompt.size()) : tail_rows_, logits);
}

template <class Binding>
unsigned ResidentDecoder<Binding>::append_provided_rows(AppendState& state, std::span<const unsigned> ids,
                                                       const session::EmbedSplice& splice, bool project, unsigned tail,
                                                       std::span<float> logits) {
    validate_inputs(state, ids, logits);
    splice.validate(ids.size(), Model::hidden_width);
    if (splice.format != session::EmbedRowFormat::bf16)
        throw std::invalid_argument("resident decoder: provided rows must be BF16");
    backend_.programs().abandon_step_capture();
    return state.append_sequence(ids, [&](std::span<const unsigned> chunk, bool last) {
        const auto begin = static_cast<std::uint64_t>(chunk.data() - ids.data());
        const auto part = splice.slice(begin, begin + chunk.size());
        return append(state, chunk, last && project, last && project ? logits : std::span<float>{},
                      ResidentAppendKind::prefill, {}, &part);
    }, prefill_rows_, tail);
}

template <class Binding>
unsigned ResidentDecoder<Binding>::prefill_slot_spliced(unsigned slot, std::span<const unsigned> ids,
                                                       bool first, bool final, const session::EmbedSplice& splice) {
    if (splice.empty()) {
        if (prefill_emits_first()) return prefill_slot_piece(slot, ids, first, final);
        prefill_slot(slot, ids, first);
        return 0U;
    }
    if (first) reset_slot(slot);
    const bool project = prefill_emits_first() && (final || !served_cli_route_);
    const auto tail = prefill_emits_first() ? (served_cli_route_ ? call_tail_rows(ids.size()) : tail_rows_) : 0U;
    last_logit_rows_ = 0U;
    const auto token = append_provided_rows(slots_.at(slot)->state(), ids, splice, project, tail);
    last_logit_rows_ = project ? 1U : 0U;
    return token;
}

template <class Binding>
void ResidentDecoder<Binding>::allocate_slots(unsigned slots) {
    if (slots == 0U || slots > slot_capacity_ || slots < slots_.size())
        throw std::invalid_argument("invalid resident slot count");
    slots_.resize(slots);
    if (lazy_served_slots_) slot_tapes_.resize(slots - 1U);
    slot_draft_taps_.resize(std::min(slots, std::max(1U, cohort_draft_slots_)) - 1U);
    if (cohort_tap_rows_ != 0U) slot_sequences_.resize(slots);
    const auto initial = lazy_served_slots_ ? 1U : slots;
    for (unsigned slot = 0U; slot < initial; ++slot) allocate_slot(slot);
    if (!lazy_served_slots_) bind_eager_slot_tapes();
    if (!slot_directory_.span().empty()) publish_slot_directory();
}

template <class Binding>
void ResidentDecoder<Binding>::configure_served_slots(unsigned slots) {
    // Default OFF until the memory/ids/speed ticket passes: the eager incumbent is unchanged.
    lazy_served_slots_ = Backend::kBackendHip && !layout_.paged() && layout_.kv_form() == kv::Form::bf16 &&
        device::served_kv_lazy();
    // Idle release is the lazy default (memory only, ids unchanged): a lane idle for the hold is returned, keeping
    // keep_warm backed lanes. STRIX_SERVE_KV_RELEASE_IDLE=0 keeps the high-water mark for the process life.
    release_idle_slots_ = lazy_served_slots_ && envcfg::flag("STRIX_SERVE_KV_RELEASE_IDLE", true);
    // Backfill is the lazy default (allocation timing only, ids unchanged): see lazy_backfill_wave.
    lazy_backfill_ = lazy_served_slots_ && envcfg::flag("STRIX_SERVE_KV_LAZY_BACKFILL", true, EnvFlagMatch::exact);
    // Deferred growth (default OFF until its ticket passes; residency and admission timing only, ids unchanged):
    // bursts back their lanes on the worker while backed lanes run, admission prefers backed lanes, and the idle
    // hold under load is loaded_hold (first_backed_free_lane, defer_lazy_growth, IdleLanePolicy::loaded_hold).
    lazy_defer_ = lazy_backfill_ && envcfg::flag("STRIX_SERVE_KV_LAZY_DEFER", false, EnvFlagMatch::exact);
    const auto loaded_hold = lazy_defer_
        ? envcfg::number<unsigned>("STRIX_SERVE_KV_RELEASE_LOADED_MS", 300000U, 0U, 86400000U) : 0U;
    if (lazy_served_slots_)
        std::cerr << "strix-lazy-lanes/v1 event=config backfill=" << (lazy_backfill_ ? "on" : "off")
                  << " origin=" << (envcfg::text("STRIX_SERVE_KV_LAZY_BACKFILL") ? "env" : "default")
                  << " defer=" << (lazy_defer_ ? "on" : "off")
                  << " defer_origin=" << (envcfg::text("STRIX_SERVE_KV_LAZY_DEFER") ? "env" : "default")
                  << " loaded_hold_ms=" << loaded_hold << '\n';
    idle_lanes_.configure(slots, {std::chrono::milliseconds(
        envcfg::number<unsigned>("STRIX_SERVE_KV_IDLE_RELEASE_MS", 30000U, 0U, 3600000U)),
        envcfg::number<std::uint32_t>("STRIX_SERVE_KV_IDLE_KEEP", 8U, 1U, 4096U),
        std::chrono::milliseconds(loaded_hold)});
    allocate_slots(slots);
    report_slot_memory("startup");
    // rf_lazy5: back the idle floor (startup_lane_kept) on the backfill worker right after load, off every request's
    // path. A cached calibration grows no lane, so without this the first burst allocated and faulted in its lanes
    // inside admission. Owner-side growth waits for this batch (one allocator at a time); ids unchanged.
    if (lazy_backfill_) {
        std::vector<std::uint32_t> warm;
        for (std::uint32_t slot = 1U; slot < slots_.size(); ++slot)
            if (startup_lane_kept(slot, idle_lanes_.policy().keep_warm) && !slots_.get_if(slot)) warm.push_back(slot);
        if (!warm.empty()) start_lane_backfill(std::move(warm), 0U, "startup");
    }
}

template <class Binding>
bool ResidentDecoder<Binding>::allocate_slot(unsigned slot) {
    const auto allocated = slots_.ensure(slot, [&] {
        typename Slot::PageCopy copy;
        if (paged_kv_block_rows() == attn::kv_grouped_rows::prefix_page_rows) {
            copy = [this](std::span<const std::uint8_t> source, std::span<std::uint8_t> target) {
                transfer_checkpoint([&] {
                    device::native::copy(target.data(), source.data(), source.size_bytes(),
                                         device::native::device_to_device, stream_.get());
                });
            };
        }
        typename Slot::PageUpload upload;
        if (layout_.paged()) {
            auto staging = std::make_shared<ResidentUpload<std::uintptr_t>>(layout_.page_entries(), stream_.get());
            upload = [staging = std::move(staging)](std::span<const std::uintptr_t> host,
                                                   std::span<std::uintptr_t> device) {
                staging->publish(host, device.data());
            };
        }
        auto owner = std::make_unique<Slot>(layout_, std::move(upload), std::move(copy), resident_prefill_pinned());
        if (slot != 0U) {
            std::unique_ptr<device::native::Buffer<std::uint16_t>> taps;
            std::unique_ptr<device::native::Buffer<float>> tape;
            if (slot < cohort_draft_slots_)
                taps = std::make_unique<device::native::Buffer<std::uint16_t>>(TapPlan::elements(cohort_tap_rows_));
            const auto elements = slot_tape_elements();
            if (lazy_served_slots_ && elements != 0U) {
                tape = std::make_unique<device::native::Buffer<float>>(session::cache_buffer_elements<float>(elements));
                owner->bind_convolution_tape(tape->span(), max_verify_rows());
            }
            if (taps) slot_draft_taps_.at(slot - 1U) = std::move(taps);
            if (tape) slot_tapes_.at(slot - 1U) = std::move(tape);
        }
        return owner;
    });
    if (allocated) {
        ++resident_slots_;
        slot_directory_dirty_ = !slot_directory_.span().empty();
    }
    return allocated;
}

template <class Binding>
void ResidentDecoder<Binding>::bind_eager_slot_tapes() {
    const auto per_slot = session::cache_buffer_elements<float>(slot_tape_elements());
    if (per_slot == 0U || slots_.size() < 2U) return;
    if (per_slot > std::numeric_limits<std::size_t>::max() / (slots_.size() - 1U))
        throw std::invalid_argument("resident slot tape size overflows");
    const auto needed = per_slot * (slots_.size() - 1U);
    for (std::size_t slot = 1U; slot < slots_.size(); ++slot)
        if (const auto* state = slots_[slot]->active_state(); state && state->staged())
            throw std::logic_error("bind resident slot tapes outside a staged append");
    std::unique_ptr<device::native::Buffer<float>> replacement;
    if (!eager_slot_tapes_ || eager_slot_tapes_->span().size() < needed) {
        replacement = std::make_unique<device::native::Buffer<float>>(needed);
        backend_.programs().invalidate_window_graphs();
    }
    auto& tape = replacement ? *replacement : *eager_slot_tapes_;
    for (std::size_t slot = 1U; slot < slots_.size(); ++slot)
        slots_[slot]->bind_convolution_tape(tape.span().subspan((slot - 1U) * per_slot, per_slot),
                                            max_verify_rows());
    // An admitted wide plan stages every lane's history tape; the tapes exist before any round capture.
    if (replacement && wide_verify_.rows != 0U)
        std::fprintf(stderr, "strix-wide-verify-tapes/v1 model=%s slots_taped=%zu rows=%u bytes_per_slot=%llu\n",
                     Model::model_id, slots_.size() - 1U, max_verify_rows(),
                     static_cast<unsigned long long>(per_slot * sizeof(float)));
    // CUDA served windows tape every slot (cohort_pass_limits.hpp served_slot_tapes): a partial commit is copies.
    else if (replacement && !Backend::kBackendHip)
        std::fprintf(stderr, "strix-served-slot-tapes/v1 model=%s slots_taped=%zu rows=%u bytes_per_slot=%llu\n",
                     Model::model_id, slots_.size() - 1U, max_verify_rows(),
                     static_cast<unsigned long long>(per_slot * sizeof(float)));
    if (replacement) eager_slot_tapes_ = std::move(replacement);
}

template <class Binding>
bool ResidentDecoder<Binding>::lazy_slot_fits(unsigned slot, std::string_view origin, std::uint64_t pool_limit) {
    auto memory = device::native::memory_info();
    memory.free = static_cast<std::size_t>(std::min<std::uint64_t>(memory.free, pool_limit));
    const auto free = resident_device_free(memory.free, memory.total, resident_device_budget_);
    const auto needed = slot_footprint(slot_windows_).bytes_for_slot(slot);
    // Slot 0 is the server itself: its load is admitted by the slot plan, not by the host floor.
    const bool floored = slot != 0U && memory.host_available.has_value();
    if (resident_lane_fits(free, memory.free, needed, floored)) {
        lane_decline_reported_ = false;
        return true;
    }
    if (std::exchange(lane_decline_reported_, true)) return false;
    profile::record_decline({"STRIX_SERVE_KV_LAZY", "on", "lane-declined", profile::DeclineOrigin::backend,
        "slot=" + std::to_string(slot) + " " + std::string(origin), "resident lane needs " + std::to_string(needed) +
            " B, free " + std::to_string(free) + " B before headroom, host floor " +
            std::to_string(floored ? kResidentHostFloor : 0U) + " B"}, std::cerr);
    return false;
}

template <class Binding>
void ResidentDecoder<Binding>::ensure_slot(unsigned slot) {
    if (slot >= slots_.size()) throw std::out_of_range("resident slot outside admitted capacity");
    // A finished backfill batch is installed first; an unfinished one is waited for before this lane is allocated here
    // (its lanes are already under way, and one allocator at a time keeps the free-memory figure exact).
    if (backfill_.in_flight()) {
        const bool wait = !slots_.get_if(slot);
        const auto start = std::chrono::steady_clock::now();
        (void)adopt_backfilled_slots(wait);
        if (wait) lazy_cost_.backfill_wait_ms += elapsed_ms(start);
    }
    // Claimed after the adoption: adopted lanes are held as idle, and this one is admitted (never an idle candidate).
    idle_lanes_.claimed(slot);
    bool allocated = false;
    const auto grow_start = std::chrono::steady_clock::now();
    if (!slots_.get_if(slot)) {
        if (!lazy_slot_fits(slot, "prepare"))
            throw ResidentKvCapacityError("insufficient free memory for resident lane " + std::to_string(slot));
        try {
            allocated = allocate_slot(slot);
        } catch (const DeviceAllocationError& error) {
            profile::record_decline({"STRIX_SERVE_KV_LAZY", "on", "lane-declined", profile::DeclineOrigin::memory,
                "slot=" + std::to_string(slot), error.what()}, std::cerr);
            throw;
        }
    }
    if (slot_directory_dirty_) publish_slot_directory();
    if (allocated && slot != 0U) {
        report_slot_memory("grow", slot);
        const std::array<std::uint32_t, 1> one{slot};
        prewarm_grown_slot_windows(one);
        ++lazy_cost_.owner_grow_lanes;
        lazy_cost_.owner_grow_ms += elapsed_ms(grow_start);
    }
}

template <class Binding>
bool ResidentDecoder<Binding>::lane_pending(unsigned slot) {
    // Deferred growth only: the lane is not backed yet and a backfill batch is still preparing lanes. While anything
    // runs the cohort requeues the request instead of waiting for the batch on the owner thread.
    if (!lazy_defer_ || slot >= slots_.size() || slots_.get_if(slot)) return false;
    if (backfill_.in_flight()) (void)adopt_backfilled_slots(false);
    const bool pending = backfill_.in_flight() && !slots_.get_if(slot);
    if (pending) ++lazy_cost_.pending_lanes;
    return pending;
}

template <class Binding>
unsigned ResidentDecoder<Binding>::grow_served_slots(std::span<const std::uint32_t> free_lanes, std::uint32_t queued) {
    if (!lazy_served_slots_ || queued == 0U || free_lanes.empty()) return 0U;
    std::uint32_t backed_free = 0U;
    std::vector<std::uint32_t> unbacked;
    const auto count = [&] {
        backed_free = 0U;
        unbacked.clear();
        for (const auto lane : free_lanes) {
            if (lane >= slots_.size()) continue;
            if (slots_.get_if(lane)) ++backed_free;
            else unbacked.push_back(lane);
        }
    };
    count();
    const auto wanted = std::min<std::uint32_t>(queued, static_cast<std::uint32_t>(free_lanes.size()));
    // Install a finished backfill batch; wait for an unfinished one only when this wave must grow (its lanes are
    // already under way; one allocator at a time keeps the free-memory figure exact).
    // Deferred growth never waits here: finished lanes are installed, the batch keeps running.
    // A step that will not defer (deferral off, or defer_lazy_growth declines) grows on the owner thread: it must wait
    // for the in-flight batch first (review P2: one allocator at a time, no lane charged twice).
    const auto pre_demand = wanted > backed_free ? wanted - backed_free : 0U;
    const bool will_defer = lazy_defer_ && defer_lazy_growth(pre_demand, served_live_, backed_free);
    if (backfill_.in_flight() && adopt_backfilled_slots(wanted > backed_free && !will_defer) != 0U) count();
    const auto demand = wanted > backed_free ? wanted - backed_free : 0U;
    const auto wave = lazy_growth_wave(demand, resident_slots_, static_cast<std::uint32_t>(unbacked.size()));
    if (lazy_defer_ && defer_lazy_growth(demand, served_live_, backed_free)) {
        // The same wave, prepared on the worker; the requests beyond the backed lanes wait queued (lane_pending).
        if (!backfill_.in_flight() && wave != 0U) {
            unbacked.resize(wave);
            backfill_hysteresis_.started(served_live_);
            start_lane_backfill(std::move(unbacked), served_live_, "burst");
            ++lazy_cost_.deferred_waves;
        }
        return 0U;
    }
    const auto grow_start = std::chrono::steady_clock::now();
    std::vector<std::uint32_t> grown;
    grown.reserve(wave);
    // The free figure may lag the allocations of this wave (and their drafter contexts are bound later): charge every
    // granted lane against the figure read before the wave as well.
    std::uint64_t pool = wave == 0U ? 0U : device::native::memory_info().free;
    for (std::uint32_t i = 0U; i < wave; ++i) {
        // Stop at the first lane that does not fit: the admission's own prepare_served_slot then decides that
        // request alone (requeue or fail), never a member of a running forward.
        if (!lazy_slot_fits(unbacked[i], "wave", pool)) break;
        try {
            if (allocate_slot(unbacked[i])) grown.push_back(unbacked[i]);
            pool -= std::min(pool, slot_footprint(slot_windows_).bytes_for_slot(unbacked[i]));
        } catch (const DeviceAllocationError& error) {
            profile::record_decline({"STRIX_SERVE_KV_LAZY", "on", "lane-declined", profile::DeclineOrigin::memory,
                "slot=" + std::to_string(unbacked[i]) + " wave", error.what()}, std::cerr);
            break;
        }
    }
    if (grown.empty()) return 0U;
    if (slot_directory_dirty_) publish_slot_directory();  // one publish for the whole wave
    std::cerr << "strix-resident-grow/v1 queued=" << queued << " demand=" << demand << " wave=" << wave
              << " grown=" << grown.size() << " backed=" << resident_slots_ << '\n';
    for (const auto slot : grown) report_slot_memory("grow", slot);
    prewarm_grown_slot_windows(grown);
    lazy_cost_.owner_grow_lanes += grown.size();
    lazy_cost_.owner_grow_ms += elapsed_ms(grow_start);
    // Geometric surplus may never be admitted: hold it like a released lane (prepare_served_slot claims it).
    if (release_idle_slots_)
        for (const auto slot : grown) idle_lanes_.released(slot, std::chrono::steady_clock::now());
    return static_cast<unsigned>(grown.size());
}

template <class Binding>
unsigned ResidentDecoder<Binding>::adopt_backfilled_slots(bool wait) {
    // Owner thread, between forwards. A lane backed meanwhile (an admission that did not wait) drops its copy here.
    auto ready = backfill_.take(wait);
    bool partial = false;
    if (backfill_.in_flight()) {
        // Not finished (and not waited for). Deferred growth installs the lanes finished so far; otherwise the worker
        // still owns its state until the whole batch is done.
        if (!lazy_defer_) return 0U;
        ready = backfill_.take_ready();
        if (ready.empty()) return 0U;
        partial = true;
    }
    if (!partial && !backfill_.error().empty() && !std::exchange(backfill_error_reported_, true))
        std::fprintf(stderr, "strix-lazy-lanes/v1 event=backfill-failed error=%s\n", backfill_.error().c_str());
    std::vector<std::uint32_t> adopted;
    for (auto& lane : ready) {
        if (!lane.owner || lane.slot == 0U || lane.slot >= slots_.size() || slots_.get_if(lane.slot)) continue;
        if (lane.tape) lane.owner->bind_convolution_tape(lane.tape->span(), max_verify_rows());
        (void)slots_.ensure(lane.slot, [&] { return std::move(lane.owner); });
        if (lane.taps) slot_draft_taps_.at(lane.slot - 1U) = std::move(lane.taps);
        if (lane.tape) slot_tapes_.at(lane.slot - 1U) = std::move(lane.tape);
        ++resident_slots_;
        adopted.push_back(lane.slot);
    }
    ready.clear();  // dropped duplicates are freed here, on the owner thread
    if (adopted.empty()) return 0U;
    slot_directory_dirty_ = !slot_directory_.span().empty();
    if (slot_directory_dirty_) publish_slot_directory();  // one publish for the whole batch
    std::cerr << "strix-lazy-lanes/v1 event=backfill-adopted lanes=" << adopted.size() << " backed=" << resident_slots_
              << (partial ? " partial=1" : "") << '\n';
    lazy_cost_.backfill_lanes += adopted.size();
    if (partial) ++lazy_cost_.partial_adopts;
    std::cerr << lazy_cost_line(lazy_cost_, "backfill-adopted");
    report_slot_memory("backfill", static_cast<unsigned>(adopted.size()));
    prewarm_grown_slot_windows(adopted);
    // Not admitted yet: held like released lanes (prepare_served_slot claims them; unused ones return after the hold).
    if (release_idle_slots_)
        for (const auto slot : adopted) idle_lanes_.released(slot, std::chrono::steady_clock::now());
    return static_cast<unsigned>(adopted.size());
}

template <class Binding>
void ResidentDecoder<Binding>::backfill_served_slots(std::uint32_t live) {
    served_live_ = live;  // the live width before this step's admission (defer_lazy_growth)
    if (!lazy_backfill_ || staged_window_) return;
    if (backfill_.in_flight()) {
        backfill_hysteresis_.observe(live);
        // Deferred growth installs finished lanes every step (partial); otherwise only a finished batch.
        if (lazy_defer_ || backfill_.finished()) (void)adopt_backfilled_slots(false);
        if (backfill_.in_flight()) return;
    }
    if (!backfill_hysteresis_.allows(live)) return;
    std::vector<std::uint32_t> unbacked;
    for (std::uint32_t slot = 1U; slot < slots_.size(); ++slot)
        if (!slots_.get_if(slot)) unbacked.push_back(slot);
    const auto wave = lazy_backfill_wave(live, resident_slots_, static_cast<std::uint32_t>(unbacked.size()));
    if (wave == 0U) return;
    backfill_hysteresis_.started(live);
    unbacked.resize(wave);
    start_lane_backfill(std::move(unbacked), live, {});
}

template <class Binding>
void ResidentDecoder<Binding>::start_lane_backfill(std::vector<std::uint32_t> unbacked, std::uint32_t live,
                                                   std::string_view origin) {
    const auto wave = static_cast<std::uint32_t>(unbacked.size());
    // Everything the worker reads is captured here by value (layout_ is fixed after configuration and outlives the
    // worker: backfill_ is the decoder's last member). The worker allocates only; the owner installs between forwards.
    std::vector<std::uint64_t> needed;
    needed.reserve(wave);
    for (const auto slot : unbacked) needed.push_back(slot_footprint(slot_windows_).bytes_for_slot(slot));
    const auto budget = resident_device_budget_;
    const bool pinned = resident_prefill_pinned();
    const auto draft_slots = cohort_draft_slots_;
    const auto tap_elements = TapPlan::elements(cohort_tap_rows_);
    const auto tape_elements = slot_tape_elements();
    const int device = device::native::current_device();
    const auto* plan = &layout_;
    auto pool = std::make_shared<std::uint64_t>(device::native::memory_info().free);
    auto lanes = unbacked;
    backfill_.start(std::move(unbacked), [=](std::uint32_t slot) -> std::optional<BackfilledLane> {
        device::native::select(device);
        const auto index = static_cast<std::size_t>(std::ranges::find(lanes, slot) - lanes.begin());
        if (index >= needed.size()) return std::nullopt;
        // lazy_slot_fits' rule against the figure read before the batch, charged per granted lane.
        auto memory = device::native::memory_info();
        memory.free = static_cast<std::size_t>(std::min<std::uint64_t>(memory.free, *pool));
        const auto free = resident_device_free(memory.free, memory.total, budget);
        if (!resident_lane_fits(free, memory.free, needed[index], memory.host_available.has_value()))
            return std::nullopt;
        BackfilledLane lane;
        lane.slot = slot;
        lane.owner = std::make_unique<Slot>(*plan, typename Slot::PageUpload{}, typename Slot::PageCopy{}, pinned);
        if (slot < draft_slots) lane.taps = std::make_unique<device::native::Buffer<std::uint16_t>>(tap_elements);
        if (tape_elements != 0U)
            lane.tape = std::make_unique<device::native::Buffer<float>>(session::cache_buffer_elements<float>(tape_elements));
        *pool -= std::min(*pool, needed[index]);
        return lane;
    });
    std::cerr << "strix-lazy-lanes/v1 event=backfill-start lanes=" << wave << " live=" << live
              << " backed=" << resident_slots_;
    if (!origin.empty()) std::cerr << " origin=" << origin;
    std::cerr << '\n';
}

template <class Binding>
void ResidentDecoder<Binding>::evict_slot(unsigned slot) {
    slots_.evict(slot);
    slot_tapes_.at(slot - 1U).reset();
    if (slot < cohort_draft_slots_) slot_draft_taps_.at(slot - 1U).reset();
    if (slot < mixed_history_.size()) {
        mixed_history_[slot].reset();
        mixed_kv_[slot].reset();
    }
    --resident_slots_;
    idle_lanes_.claimed(slot);
}

template <class Binding>
void ResidentDecoder<Binding>::release_slot(unsigned slot) {
    // Slot zero anchors the singleton decoder, drafter and startup programs.
    // Other slots may be evicted only after the cohort has settled their work.
    auto* owner = slots_.get_if(slot);
    if (!owner) return;
    if (layout_.paged()) owner->release_pages();
    // Idle release: mark only. The lane stays backed through the hold, so a returning burst reuses it without a
    // stall; the cohort returns due lanes in one batch between forwards (evict_idle_slots).
    if (release_idle_slots_ && slot != 0U) idle_lanes_.released(slot, std::chrono::steady_clock::now());
}

template <class Binding>
std::vector<std::uint32_t> ResidentDecoder<Binding>::due_idle_slots(std::chrono::steady_clock::time_point now,
                                                                   bool loaded) const {
    if (!release_idle_slots_ || staged_window_) return {};
    auto due = idle_lanes_.due(now, resident_slots_, loaded);
    std::erase_if(due, [&](std::uint32_t slot) { return slot >= slots_.size() || !slots_.get_if(slot); });
    return due;
}

template <class Binding>
void ResidentDecoder<Binding>::evict_slot_batch(std::span<const std::uint32_t> slots) {
    // One stream drain, one directory publish. Only the evicted lanes' window programs are dropped (their bindings
    // name the freed history): slot 0 and the other backed lanes keep their prewarmed windows, so nothing is
    // captured again inside a decode step. Cohort-width programs are dropped once (they bind lane buffers).
    discard_decode_advance();
    synchronize();
    std::vector<const void*> histories;
    histories.reserve(slots.size());
    for (const auto slot : slots)
        if (auto* owner = slots_.get_if(slot)) histories.push_back(owner->history().data());
    const auto windows = backend_.programs().invalidate_window_graphs_if([&](const auto& binding) {
        return std::ranges::find(histories, static_cast<const void*>(binding.history)) != histories.end();
    });
    backend_.programs().invalidate_cohort_width_graphs();
    speculative_round_graph_.reset();
    speculative_round_histories_.clear();
    speculative_round_history_slots_.clear();
    for (const auto slot : slots)
        if (slots_.get_if(slot)) evict_slot(slot);
    if (!slot_directory_.span().empty()) {
        slot_directory_dirty_ = true;
        publish_slot_directory();
    }
    std::cerr << "strix-lazy-windows/v1 event=evict lanes=" << slots.size() << " window_programs_dropped=" << windows
              << '\n';
}

template <class Binding>
void ResidentDecoder<Binding>::report_lazy_memory(std::string_view phase) const {
    if (!lazy_served_slots_) return;
    const auto memory = device::native::memory_info();
    constexpr double mib = 1024.0 * 1024.0;
    std::cerr << "strix-lazy-memory/v1 phase=" << phase << " backed=" << resident_slots_ << " capacity=" << slots_.size()
              << " idle_release=" << release_idle_slots_ << " hold_ms=" << idle_lanes_.policy().hold.count()
              << " keep_warm=" << idle_lanes_.policy().keep_warm
              << " device_free_mib=" << static_cast<double>(memory.device_free) / mib
              << " free_mib=" << static_cast<double>(memory.free) / mib
              << " total_mib=" << static_cast<double>(memory.total) / mib << '\n';
}

template <class Binding>
unsigned ResidentDecoder<Binding>::evict_idle_slots(std::span<const std::uint32_t> slots, bool loaded) {
    if (!release_idle_slots_ || staged_window_ || slots.empty()) return 0U;
    std::vector<std::uint32_t> backed;
    for (const auto slot : slots)
        if (slot != 0U && slot < slots_.size() && slots_.get_if(slot) && idle_lanes_.idle(slot)) backed.push_back(slot);
    if (backed.empty()) return 0U;
    const auto start = std::chrono::steady_clock::now();
    evict_slot_batch(backed);
    lazy_cost_.evict_ms += elapsed_ms(start);
    ++(loaded ? lazy_cost_.evict_batches_loaded : lazy_cost_.evict_batches_quiet);
    lazy_cost_.evict_lanes += backed.size();
    std::cerr << lazy_cost_line(lazy_cost_, loaded ? "idle-release-loaded" : "idle-release");
    report_slot_memory("idle-release", static_cast<unsigned>(backed.size()));
    if (lazy_backfill_) {
        backfill_hysteresis_.idle_released(resident_slots_);
        std::cerr << "strix-lazy-lanes/v1 event=backfill-hold ceiling=" << backfill_hysteresis_.ceiling()
                  << " backed=" << resident_slots_ << '\n';
    }
    return static_cast<unsigned>(backed.size());
}

template <class Binding>
unsigned ResidentDecoder<Binding>::evict_startup_slots() {
    // The startup calibration priced every width on real lanes (a profile run); give their memory back so the
    // server keeps slot 0 and the idle floor (startup_lane_kept) until real demand. The cohort calls this with no live
    // lane.
    if (!lazy_served_slots_ || staged_window_) return 0U;
    std::vector<std::uint32_t> grown;
    unsigned kept = 0U;
    for (unsigned slot = 1U; slot < slots_.size(); ++slot) {
        if (!slots_.get_if(slot)) continue;
        if (startup_slot_evictable(slot)) grown.push_back(slot);
        else ++kept;
    }
    std::cerr << "strix-lazy-lanes/v1 event=startup-keep kept=" << kept << " keep_warm="
              << idle_lanes_.policy().keep_warm << '\n';
    if (grown.empty()) return 0U;
    const auto evicted = static_cast<unsigned>(grown.size());
    evict_slot_batch(grown);
    report_slot_memory("startup-evict", evicted);
    // Startup only (no live lane): re-run the load-time window plan as before (it resets the window cache to the
    // load-time budget and captures slot 0's keys). Idle releases never get here: they keep the other windows.
    if (slot_windows_ && window_programs()) {
        auto& state = slots_.front()->state();
        if (!state.staged() && state.committed() != 0U) reset_slot(0U);
        const auto captures = prewarm_window_programs(true, window_prewarm_rows_ != 0U);
        std::cerr << "strix-window-prewarm/v1 event=startup-evict captures=" << captures
                  << " bytes=" << window_program_bytes_ << '\n';
    }
    return evicted;
}

template <class Binding>
void ResidentDecoder<Binding>::prewarm_grown_slot_windows([[maybe_unused]] std::span<const std::uint32_t> slots) {
#if defined(__HIPCC__)
    if (!lazy_served_slots_ || window_prewarm_rows_ < 2U || !window_programs() || slots.empty()) return;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> keys;
    for (const auto& key : extra_window_prewarm_plan(static_cast<std::uint32_t>(slots_.size()), window_prewarm_rows_,
                                                     static_cast<std::uint32_t>(exec::kWidthGraphCacheEntries)))
        if (std::ranges::find(slots, key.first) != slots.end()) keys.push_back(key);
    if (keys.empty()) return;
    if (staged_window_) {
        profile::record_decline({"serve-verify-window-prewarm", "on", "grow-deferred", profile::DeclineOrigin::backend,
            "slot=" + std::to_string(keys.front().first), "a served window is staged; this slot's windows run eager"},
            std::cerr);
        return;
    }
    // Outside any forward: the admission wave owns the stream (the lookahead is recomputed, bits unchanged).
    discard_decode_advance();
    synchronize();
    const auto before = window_program_captures();
    const auto free_before = device::native::memory_info().device_free;
    const std::array<unsigned, Model::wide_verify_rows> ids{};
    std::array<unsigned, Model::wide_verify_rows> picks{};
    // Optional work: any runtime failure (allocation, capture, graph instantiation, directory copy) declines the
    // prewarm only. Capture is always turned off again and the slot being warmed is reset; logic errors propagate
    // (after the same restore).
    std::optional<std::uint32_t> active;
    const auto restore = [&]() noexcept {
        try {
            backend_.programs().allow_window_capture(false);
        } catch (...) {}
        try {
            if (staged_window_) {
                active = *staged_window_;
                staged_window_.reset();
            }
            if (active) reset_slot(*active);
            synchronize();
        } catch (...) {}
    };
    backend_.programs().allow_window_capture(true);
    try {
        for (const auto& [slot, rows] : keys) {
            auto* owner = slots_.get_if(slot);
            if (!owner || !owner->convolution_tape_data()) continue;
            active = slot;
            if (!owner->active_state()) reset_slot(slot);
            if (rows > taped_window_program_limit(owner->state())) {
                active.reset();
                continue;
            }
            const auto input = std::span(ids).first(rows);
            stage_slot_window(slot, input, std::span(picks).first(rows));
            commit_slot_window(slot, input, 0U);
            reset_slot(slot);
            active.reset();
        }
        synchronize();
    } catch (const std::runtime_error& error) {
        restore();
        const bool memory = dynamic_cast<const DeviceAllocationError*>(&error) != nullptr;
        profile::record_decline({"serve-verify-window-prewarm", "on", "grow-failed",
            memory ? profile::DeclineOrigin::memory : profile::DeclineOrigin::backend,
            "slot=" + std::to_string(keys.front().first), error.what()}, std::cerr);
        return;
    } catch (...) {
        restore();
        throw;
    }
    backend_.programs().allow_window_capture(false);
    const auto free_after = device::native::memory_info().device_free;
    std::cerr << "strix-window-prewarm/v1 event=grow slot=" << keys.front().first << " keys=" << keys.size()
              << " captures=" << (window_program_captures() - before)
              << " bytes=" << (free_before > free_after ? free_before - free_after : 0U)
              << " reserved=" << window_extra_reserve_ << '\n';
#endif
}

template <class Binding>
void ResidentDecoder<Binding>::report_slot_memory(std::string_view event, unsigned slot) const {
    // Paged KV has its own page and prefix accounting.
    if (layout_.paged()) return;
    const auto admitted = slots_.size();
    const auto draft_slots = std::min<std::size_t>(admitted, cohort_draft_slots_);
    const auto kv = layout_.device_kv_bytes();
    const auto history = layout_.convolution_bytes();
    const auto tape = slot_tape_elements() * sizeof(float);
    const auto tap = TapPlan::elements(cohort_tap_rows_) * sizeof(std::uint16_t);
    const auto slot0_tape = convolution_tape_.span().size_bytes() +
                            (conv_tape_ ? conv_tape_->span().size_bytes() : 0U);
    const auto tapes = slot0_tape + tape * (resident_slots_ - 1U);
    const auto committed_taps = draft_taps_.span().size_bytes() +
        tap * static_cast<std::uint64_t>(std::ranges::count_if(slot_draft_taps_, [](const auto& buf) { return bool(buf); }));
    const auto rollback = history + Model::kv_checkpoint_elements() * sizeof(std::uint16_t);
    const auto rollback_backed = static_cast<std::uint64_t>(std::ranges::count_if(mixed_history_,
        [](const auto& buf) { return bool(buf); })) * history +
        static_cast<std::uint64_t>(std::ranges::count_if(mixed_kv_, [](const auto& buf) { return bool(buf); })) *
            Model::kv_checkpoint_elements() * sizeof(std::uint16_t);
    const auto reserved_tapes = slot0_tape + tape * (admitted - 1U);
    const auto reserved_taps = draft_taps_.span().size_bytes() + tap * (draft_slots == 0U ? 0U : draft_slots - 1U);
    std::cerr << "strix-resident-slots/v1 event=" << event << " slot=" << slot
              << " capacity=" << admitted << " backed=" << resident_slots_ << " draft_slots=" << draft_slots
              << " lazy=" << lazy_served_slots_ << " idle_release=" << release_idle_slots_
              << " kv_reserved=" << kv * admitted << " kv_used=" << kv * resident_slots_
              << " history_reserved=" << history * admitted << " history_used=" << history * resident_slots_
              << " tape_reserved=" << reserved_tapes << " tape_used=" << tapes
              << " tap_reserved=" << reserved_taps << " tap_used=" << committed_taps
              << " rollback_reserved=" << (slot_windows_ ? rollback * admitted : 0U)
              << " rollback_used=" << rollback_backed << '\n';
}

template <class Binding>
void ResidentDecoder<Binding>::commit_slot_window(std::uint32_t slot, std::span<const std::uint32_t> ids, std::uint32_t keep) {
    auto& state = slots_.at(slot)->state();
    if (staged_window_ != slot || !state.staged() || keep > ids.size())
        throw std::logic_error("invalid resident served verify commit");
    staged_window_.reset();
    state.commit_staged(backend_.programs(), keep, [&](unsigned kept) {
        (void)append(state, ids.first(kept), kept == 1U, {}, ResidentAppendKind::verify);
    });
}

template <class Binding>
void ResidentDecoder<Binding>::stage_mixed_slots(std::span<const ::strix::session::SlotRows> lanes, std::span<const std::uint32_t> tokens,
                       std::span<std::uint32_t> top, bool reads_scores,
                       std::span<const std::span<const std::uint32_t>> stops, std::span<std::uint32_t> keep,
                       std::span<std::uint32_t> usable, std::span<std::uint32_t> accepted,
                       std::span<const std::uint8_t> score_readers) {
    std::size_t total = 0;
    for (const auto& lane : lanes) {
        if (lane.rows == 0U || lane.rows > max_slot_window()) throw std::invalid_argument("invalid resident mixed lane");
        total += lane.rows;
    }
    if (!slot_windows_ || lanes.empty() || total != tokens.size() || top.size() != total ||
        total > max_mixed_round_rows())
        throw std::invalid_argument("invalid resident mixed verify");
    const bool wide_score_readers = !usable.empty() && !keep.empty() && !score_readers.empty();
    if (reads_scores && !wide_score_readers && (!mixed_slot_scores_supported() || total > max_mixed_score_rows()))
        throw std::invalid_argument("resident mixed verify cannot retain score rows");
    const bool resident_sampled = reads_scores && !usable.empty() && keep.empty();
    if ((!stops.empty() || !keep.empty()) &&
        (stops.size() != lanes.size() || (!resident_sampled && ((reads_scores && usable.empty()) || keep.size() != lanes.size()))))
        throw std::invalid_argument("resident mixed verify needs one stop set and prefix per lane");
    if (!usable.empty() && (!speculative_round_draft_ || usable.size() != lanes.size() ||
                            accepted.size() != tokens.size() || total > max_mixed_rows() ||
                            (resident_sampled && !admits_resident_sampled())))
        throw std::invalid_argument("invalid resident draft round");
    if (staged_window_) throw std::logic_error("resident mixed verify: a window is staged");
    speculative_round_keeps_.clear();
    last_logit_rows_ = 0U;
#if !defined(__HIPCC__)
    split_score_rows_ = 0U;
#endif
    mixed_score_windows_.clear();
    retained_mixed_scores_ = reads_scores && total > max_mixed_rows();
    if (reads_scores && (wide_score_readers || samples_windows_in_round())) {
        unsigned offset = 0U;
        for (std::size_t i = 0U; i < lanes.size(); ++i) {
            if (score_readers.empty() || score_readers[i] != 0U)
                mixed_score_windows_.push_back({lanes[i], offset});
            offset += lanes[i].rows;
        }
    }
    settle_pending_scores(false);
    pending_scores_ = {};
    ++mixed_calls_;
    mixed_rows_ += total;
    mixed_lanes_ += lanes.size();
    if (mixed_calls_ == 1U || mixed_calls_ % 64U == 0U)
        std::fprintf(stderr, "%s mixed pass calls=%llu lanes=%llu rows=%llu passes=%llu\n", Model::short_name,
                     static_cast<unsigned long long>(mixed_calls_), static_cast<unsigned long long>(mixed_lanes_),
                     static_cast<unsigned long long>(mixed_rows_), static_cast<unsigned long long>(mixed_passes_));
    mixed_slot_work_ = {};
    const auto pass_rows = max_mixed_rows();
    std::size_t lane = 0, row = 0;
    try {
        while (lane < lanes.size()) {
            std::size_t end = lane, rows = 0;
            while (end < lanes.size() && rows + lanes[end].rows <= pass_rows) rows += lanes[end++].rows;
            if (end == lane) throw std::logic_error("resident mixed window exceeds the physical pass");
            auto scores = retained_mixed_scores_
                ? mixed_window_scores_->span().subspan(row * kLogitPitch, rows * kLogitPitch)
                : std::span<float>{};
            const bool pass_reads_scores = score_readers.empty() ? reads_scores :
                std::ranges::any_of(score_readers.subspan(lane, end - lane), [](auto read) { return read != 0U; });
            mixed_pass(lanes.subspan(lane, end - lane), tokens.subspan(row, rows), top.subspan(row, rows),
                       pass_reads_scores, stops.empty() ? stops : stops.subspan(lane, end - lane),
                       keep.empty() ? keep : keep.subspan(lane, end - lane), scores,
                       lane == 0U && end == lanes.size(), usable, accepted);
            lane = end;
            row += rows;
        }
    } catch (...) {
        if (resident_sampled) {
            try { device::native::synchronize(stream_.get()); } catch (...) {}
            speculative_round_draft_->finish_sampled_inputs(lanes, {});
        }
        try {
            // A lagged stage unwinds only its own windows: the heads stay staged for their commit.
            if (stage_lag_) abort_lagged_slot_rows(lanes);
            else commit_slot_rows(lanes, tokens, std::vector<std::uint32_t>(lanes.size()));
        } catch (...) {
            for (const auto& group : lanes)
                if (auto* state = slots_.at(group.slot)->active_state()) state->poison();
        }
        throw;
    }
    if (reads_scores) last_logit_rows_ = static_cast<unsigned>(total);
}

template <class Binding>
void ResidentDecoder<Binding>::commit_slot_rows(std::span<const ::strix::session::SlotRows> lanes, std::span<const std::uint32_t> tokens,
                      std::span<const std::uint32_t> keep) {
    if (keep.size() != lanes.size()) throw std::logic_error("invalid resident mixed commit");
    mixed_score_windows_.clear();
    retained_mixed_scores_ = false;
    const bool tape_ready = speculative_round_keeps_.size() == lanes.size();
    if (mixed_preview_ && mixed_preview_->pending() &&
        (!tape_ready || !std::ranges::equal(keep, speculative_round_keeps_))) discard_mixed_preview();
    std::size_t row = 0;
    mixed_prefixes_.clear();
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        const auto ids = tokens.subspan(row, lanes[i].rows);
        row += lanes[i].rows;
        auto& state = slots_.at(lanes[i].slot)->state();
        if (!state.staged()) continue;  // a pass that failed retired its lanes (poisoned): nothing staged
        if (keep[i] > ids.size()) throw std::logic_error("invalid resident mixed commit");
        mixed_prefixes_.push_back({&state, ids, keep[i]});
    }
    if (tape_ready && mixed_prefixes_.size() == lanes.size()) {
        for (std::size_t i = 0U; i < keep.size(); ++i)
            if (keep[i] != 0U && keep[i] == speculative_round_keeps_[i])
                mixed_prefixes_[i].state->publish_resident_tape(keep[i]);
        std::erase_if(mixed_prefixes_, [](const auto& prefix) { return !prefix.state->staged(); });
    }
    speculative_round_keeps_.clear();
    AppendState::commit_staged_batch(backend_.programs(), mixed_prefixes_,
        [&](AppendState& state, std::span<const std::uint32_t> kept) {
            (void)append(state, kept, kept.size() == 1U, {}, ResidentAppendKind::verify);
        }, [&](auto prefixes) {
            return fused_history_repair_ && enqueue_mixed_history_repair(prefixes);
        });
}

#if defined(__HIPCC__)
template <class Binding>
const char* ResidentDecoder<Binding>::stage_program_refusal(std::span<const serve::CohortPrompt> prompts,
    std::span<const serve::CohortGroup> target, std::size_t rows) const {
    if (!stage_programs_enabled_ || prompts.empty() || target.empty()) return "phase-programs";
    if (!backend_.stage_programs_supported() || backend_.programs().decode_overlap_bound() || async_decode_.pending() ||
        resident_prefill_graph() || backend_.integer_prefill() || backend_.moe_w4a4_bound() || sliced_prefill_group_ ||
        visit_first_ != 0U || visit_last_ != Model::visits || stage_lag_)
        return "live-program-binding";
    const bool staged = rows != target.size();
    const bool packed = target.size() > 1U;
    if (std::ranges::any_of(target, &serve::CohortGroup::prompt_window)) return "prompt-window";
    if (staged && (rows > mixed_verify_rows_ || (packed && mixed_graphs_enabled_ && backend_.programs().cohort_step_graphs())))
        return "verify-program-geometry";
    if (!staged && packed) {
        const auto limit = wide_served_rows_ ? decode_rows_ : kCohortPassRows;
        if (rows > Model::cohort_pass_cap(backend_.packed_decode(), limit) ||
            (hip_eager_lanes_ && (backend_.programs().cohort_step_graphs() ||
                                  live_cohort_tiles_.eager_lane_rows(static_cast<unsigned>(rows)))))
            return "decode-program-geometry";
    }
    if (!packed && (staged ? window_programs() : backend_.programs().step_graphs())) return "single-replay";
    if (!backend_.stage_program_rows_supported(static_cast<unsigned>(rows))) return "controller-bank-scratch";
    std::size_t scores = rows;
    for (const auto& member : prompts) {
        const auto piece = static_cast<unsigned>(member.tokens.size());
        if (!co_forward_prompt_eligible({member.prompt_rows, member.positions, member.final}) ||
            (piece > prefill_rows_ && Model::call_first_chunk(piece, prefill_rows_, call_tail_rows(piece)) != piece) ||
            !backend_.stage_program_rows_supported(piece)) return "prompt-program-geometry";
        rows += piece;
        scores += member.final ? 1U : 0U;
    }
    return rows <= max_rows_ && scores <= std::max(decode_rows_, mixed_verify_rows_) ? nullptr : "resident-arena";
}

template <class Binding>
bool ResidentDecoder<Binding>::forward_slots_mixed(const serve::MixedForwardBatch& batch, std::span<unsigned> tops) {
    struct Program {
        ResidentAppendKind kind;
        unsigned width;
        unsigned first_score;
        unsigned scores;
        bool reads_scores;
        core::LowBitArithmetic arithmetic{};
    };
    const auto initial_arithmetic = backend_.lowbit_arithmetic();
    const auto members = batch.members();
    const auto targets = static_cast<std::size_t>(std::ranges::find(members, serve::ForwardRowRole::prompt,
        &serve::CohortForwardMember::role) - members.begin());
    if (targets == 0U || targets == members.size()) throw std::invalid_argument("resident mixed forward needs both roles");
    const bool staged = batch.staged_members() != 0U;
    const bool packed = targets > 1U;
    const auto rows = static_cast<unsigned>(batch.rows().size());
    const auto score_rows = std::ranges::count_if(batch.rows(), [](const auto& row) {
        return row.score != serve::MixedForwardRow::no_score;
    });
    if (rows > max_rows_ || static_cast<std::size_t>(score_rows) != tops.size() ||
        tops.size() > logits_.span().size() / kLogitPitch || (staged && batch.staged_members() != targets))
        throw std::invalid_argument("resident mixed forward: invalid program or score extent");
    std::vector<AppendGroup> append_groups;
    std::vector<Program> passes;
    std::vector<typename Forward::StageProgram> stages;
    std::vector<unsigned> ids;
    std::vector<unsigned> picks(tops.size());
    append_groups.reserve(members.size());
    passes.reserve(1U + members.size() - targets);
    stages.reserve(passes.capacity());
    ids.reserve(rows);
    staged_groups_.clear();
    const auto flags_per_program = backend_.stage_program_flag_capacity();
    device::native::Buffer<unsigned> flags((1U + members.size() - targets) * flags_per_program);
    // Validate all token and context extents before resetting any new slot.
    for (const auto& member : members) {
        if (member.first) {
            if (!layout_.admits_sequence(0U, member.tokens.size()) ||
                std::ranges::any_of(member.tokens, [](unsigned id) { return id >= Model::vocabulary; }))
                throw std::invalid_argument("resident mixed forward: invalid fresh prompt");
            ensure_slot(member.lane);
        } else validate_inputs(slots_.at(member.lane)->state(), member.tokens, {});
    }
    settle_pending_scores(false);
    retained_mixed_scores_ = false;
    last_logit_rows_ = 0U;
    backend_.programs().set_step_token(std::nullopt);
    for (const auto& member : members) {
        if (member.first) reset_slot(member.lane);
        auto& state = slots_.at(member.lane)->state();
        const session::KvAppendChunk chunk{state.committed(), static_cast<unsigned>(member.tokens.size())};
        append_groups.push_back({&state, chunk});
        stage_cohort_group(member.lane, state, chunk);
        staged_groups_.back().publish = !staged || member.role == serve::ForwardRowRole::prompt;
        ids.insert(ids.end(), member.tokens.begin(), member.tokens.end());
    }
    const auto groups = std::span<const AppendGroup>(append_groups);
    unsigned at = 0U, score = 0U;
    std::size_t activation_offset = 0U;
    const auto add = [&](std::span<const AppendGroup> program_groups, unsigned count, Program pass, bool batched) {
        auto work = batched ? workspace(nullptr, staged ? GroupTapCapture::cohort : GroupTapCapture::disabled) :
                              workspace(program_groups.front().state);
        const auto elements = Model::activation_elements(count);
        work.activations = activations_.span().subspan(activation_offset, elements);
        stages.push_back({at, count, program_groups, work, batched});
        pass.arithmetic = initial_arithmetic;
        const auto position = program_groups.front().chunk.first_position;
        if (lowbit_timing_) {
            if (batched && !incumbent_decode_weight_route()) {
                const bool uniform = std::ranges::all_of(program_groups, [position](const auto& group) {
                    return group.chunk.first_position == position;
                });
                pass.arithmetic = resolve_lowbit_arithmetic(ResidentAppendKind::decode, uniform ? position + 1U : 0U,
                    {static_cast<unsigned>(program_groups.size()), count});
            } else if (!batched && (!decode_only_weight_routes_ || backend_.lowbit_applies(pass.kind, count))) {
                pass.arithmetic = resolve_lowbit_arithmetic(pass.kind,
                    pass.kind == ResidentAppendKind::verify ? 0U : position + count, {1U, count});
            }
        }
        passes.push_back(pass);
        at += count;
        activation_offset += elements;
    };
    unsigned target_rows = 0U;
    bool target_scores = false;
    for (const auto& member : members.first(targets)) {
        target_rows += static_cast<unsigned>(member.tokens.size());
        target_scores = target_scores || member.reads_scores;
    }
    const auto kind = staged ? (packed ? dense_policy_.arithmetic.mixed_kind(ResidentAppendKind::verify) :
                                         ResidentAppendKind::verify) :
        (packed && target_rows <= kMaxVerifyRows ? ResidentAppendKind::verify : ResidentAppendKind::decode);
    const auto width = packed ? target_rows : 0U;
    add(groups.first(targets), target_rows, {kind, width, score, target_rows, target_scores}, packed);
    score += target_rows;
    for (std::size_t i = targets; i < members.size(); ++i) {
        const auto& member = members[i];
        add(groups.subspan(i, 1U), static_cast<unsigned>(member.tokens.size()),
            {ResidentAppendKind::prefill, 0U, score, member.scores, member.reads_scores}, false);
        score += member.scores;
    }
    const bool slot0_taps_skipped = packed && (!staged || cohort_tap_rows_ == 0U) && !draft_taps_.span().empty() &&
        std::ranges::find(members.first(targets), 0U, &serve::CohortForwardMember::lane) != members.first(targets).end();
    const auto elements = std::size_t{rows} * Model::hidden_width;
    const auto embeddings = embeddings_.span().first(elements);
    const auto hidden = hidden_.span().first(elements);
    const auto bind_flags = [&](unsigned index) {
        backend_.bind_stage_program_flags(flags.span().subspan(index * flags_per_program, flags_per_program));
    };
    const auto bind = [&](unsigned index) {
        bind_flags(index);
        backend_.bind_stage_program_arithmetic(passes[index].arithmetic);
        backend_.prepare_route(stages[index].rows, passes[index].kind, passes[index].width);
    };
    struct Clear {
        Backend& backend;
        core::LowBitArithmetic arithmetic;
        ~Clear() {
            backend.bind_stage_program_flags({});
            backend.bind_stage_program_arithmetic(arithmetic);
        }
    } clear{backend_, initial_arithmetic};
    const auto finish = [&] { device::native::synchronize(stream_.get()); };
    const auto score_program = [&](unsigned index, std::span<const unsigned> physical_rows) {
        const auto& stage = stages[index];
        const auto& pass = passes[index];
        const auto* input = hidden.data() + std::size_t{physical_rows.front()} * Model::hidden_width;
        auto scores = logits_.span().subspan(::strix::head::logit_row_offset(pass.first_score, kLogitPitch),
                                              std::size_t{pass.scores} * kLogitPitch);
        const bool screened = pass.scores == 1U && screen_ && screen_matches(pass.kind, stage.rows) &&
            head_policy().screen_matches(1U) && !(pass.reads_scores && tensor_head_preferred(1U));
        const bool lanes_screened = pass.scores > 1U && stage.packed &&
            Model::served_pass_screened(served_lanes_pick_ && head_policy().screen_matches(pass.scores),
                pass.reads_scores, !screen_matches(ResidentAppendKind::decode, pass.scores),
                pass.scores, pass.scores, screen_ ? screen_->max_lanes() : 0U);
        const bool verify_screened = pass.scores > 1U && !stage.packed && !pass.reads_scores && verify_lanes_pick_ &&
            screen_matches(pass.kind, stage.rows) && head_policy().screen_matches(pass.scores) && pass.scores <= verify_screen_lanes();
        if (screened) {
            greedy_.enqueue_produced([&](HipGreedyRowsReply* reply) {
                backend_.check(screen_->enqueue(input, reply, stream_.get()));
            });
        } else if (lanes_screened || verify_screened) {
            enqueue_screened_rows(input, pass.scores, greedy_);
        }
        if (pass.scores == 1U) project_head(input, scores.first(Model::output_vocabulary), true);
        else if (stage.packed || verify_rows_) project_head_rows(input, pass.scores, scores);
        else if (!try_project_batched_head(input, pass.scores, scores) &&
            !project_tensor_head(input, pass.scores, scores, static_cast<unsigned>(kLogitPitch), true)) {
            for (unsigned row = 0U; row < pass.scores; ++row)
                project_head(input + std::size_t{row} * Model::hidden_width,
                    scores.subspan(std::size_t{row} * kLogitPitch, Model::output_vocabulary), true, 1U, pass.scores);
        }
        if (!screened && !lanes_screened && !verify_screened)
            greedy_.enqueue_rows(scores, pass.scores, kLogitPitch, stream_.get());
        backend_.programs().finish();
        for (unsigned row = 0U; row < pass.scores; ++row)
            picks[pass.first_score + row] = checked_token(greedy_, row);
    };
    const auto work = [&] {
        for (unsigned index = 0U; index < stages.size(); ++index) {
            const auto& stage = stages[index];
            const auto& pass = passes[index];
            bind(index);
            embed(std::span(ids).subspan(stage.first_row, stage.rows),
                  embeddings.subspan(std::size_t{stage.first_row} * Model::hidden_width,
                                     std::size_t{stage.rows} * Model::hidden_width),
                  stage.rows, pass.kind, pass.width);
        }
        Forward forward(backend_, workspace());
        forward.run_stage_programs(batch, stages, embeddings, hidden, bind, score_program);
        for (unsigned index = 0U; index < stages.size(); ++index) {
            if (passes[index].scores != 0U) continue;
            bind(index);
            backend_.programs().finish();
        }
    };
    try {
        AppendState::stage_batch(backend_.programs(), staged_groups_, work, [] {}, {}, finish, finish);
    } catch (const std::runtime_error&) {
        if (std::ranges::any_of(groups, [](const auto& group) { return group.state->poisoned(); })) throw;
        if (env_flag_default_off("STRIX_SERVE_RECEIPT"))
            std::fprintf(stderr, "strix-mixed-forward/v1 program=phases reason=restored-stage-failure\n");
        return false;
    }
    if (slot0_taps_skipped) slot0_taps_stale_ = true;
    std::ranges::copy(picks, tops.begin());
    last_logit_rows_ = score;
    static const bool trace = env_flag_default_off("STRIX_SERVE_RECEIPT");
    if (trace) std::fprintf(stderr, "strix-mixed-forward/v1 program=stages rows=%u target=%u prompts=%zu staged=%u "
                            "prefill_compact=%u decode_compact=%u\n", rows, target_rows, members.size() - targets,
                            unsigned{staged}, unsigned{co_forward_images_.prefill}, unsigned{co_forward_images_.decode});
    return true;
}
#endif

template <class Binding>
void ResidentDecoder<Binding>::prefill_group_first(std::span<const unsigned> slots,
    std::span<const std::span<const unsigned>> prompts, std::span<unsigned> tops) {
    if (slots.size() != prompts.size()) throw std::invalid_argument("resident decoder: invalid prompt group size");
    std::vector<serve::CohortPrompt> members;
    members.reserve(slots.size());
    for (std::size_t i = 0; i < slots.size(); ++i) members.push_back({slots[i], prompts[i]});
    prefill_group_chunks(members, tops, true);
}

template <class Binding>
void ResidentDecoder<Binding>::prefill_group_chunks(std::span<const serve::CohortPrompt> chunks,
                                                   std::span<unsigned> tops, bool whole_group) {
    if (const char* why = group_refusal(true)) {
        report_prefill_group_refusal(why);
        throw std::logic_error(std::string("resident decoder: grouped prefill refused: ") + why);
    }
    const std::size_t members = chunks.size();
    const auto scored = static_cast<std::size_t>(std::ranges::count_if(chunks, &serve::CohortPrompt::final));
    if (members < 2U || scored != tops.size() || members > decode_rows_)
        throw std::invalid_argument("resident decoder: invalid prompt group size");
    std::vector<unsigned> rows(members), score_rows(members);
    unsigned next_score = 0U;
    for (std::size_t m = 0; m < members; ++m) {
        const auto& chunk = chunks[m];
        const auto length = chunk.tokens.size();
        if (length <= Model::group_solo_rows || length > prefill_rows_ ||
            (!whole_group && !can_group_co_forward_piece(length))) {
            report_prefill_group_refusal(length <= Model::group_solo_rows ? "tight-prefill-rows" : "member-row-capacity");
            throw std::logic_error("resident decoder: a group member must be one solo chunk of more than the tight rows");
        }
        rows[m] = static_cast<unsigned>(length);
        if (chunk.final) score_rows[m] = next_score++;
        if (std::ranges::find(chunks.first(m), chunk.lane, &serve::CohortPrompt::lane) != chunks.first(m).end())
            throw std::invalid_argument("resident decoder: duplicate slot in a prompt group");
    }
    // A cut of a whole pass width keeps each member in one pass on the incumbent route.
    unsigned alignment = prefill_rows_;
    if (sliced_prefill_group_) {
#if defined(__HIPCC__)
        constexpr auto tile_rows = attn_core::dense::positions_per_block<AttentionProjectedPolicy>();
        alignment = std::min(tile_rows, prefill_rows_);
#else
        alignment = 1U;
#endif
    }
    const auto passes = plan_prefill_group_rows(rows, prefill_rows_, alignment);
    if (!whole_group && passes.size() != 1U)
        throw std::invalid_argument("resident decoder: co-forward prompt group exceeds its pass");
    for (const auto& chunk : chunks) {
        if (chunk.first) reset_slot(chunk.lane);
        validate_inputs(slots_.at(chunk.lane)->state(), chunk.tokens, {});
    }
    last_logit_rows_ = 0U;
#if !defined(__HIPCC__)
    split_score_rows_ = 0U;
#endif
    pending_scores_ = {};  // every forward below rewrites hidden_ (a lone prefill drops it the same way)
    backend_.programs().set_step_token(std::nullopt);
    // The prompt head is the lone prefill's: pick_next on the call's last row, no host scores, kind prefill.
    const auto heads = static_cast<unsigned>(scored);
    const bool screened = screen_matches(ResidentAppendKind::prefill, Model::group_solo_rows + 1U) &&
        resident_screened_pick(screen_.has_value() && head_policy().screen_matches(1U, head_policy().short_w8a8(heads)),
                               true, false, false);
    const bool pinned = resident_prefill_pinned();
    const bool batch_screened = whole_group && (sliced_prefill_group_ || pinned) && screened &&
        head_policy().screen_matches(heads) && scored <= screen_->max_lanes();
#if defined(__HIPCC__)
    // Collect each prompt's final activation, then project the full W6 head over the group.
    const bool batch_full = whole_group && !batch_screened && has_w6_head() &&
                            heads > packed_head_screen_capacity(heads, packed_head_screen_lane_limit());
#else
    const auto policy = head_policy();
    const bool batch_full = tensor_head_preferred(heads) &&
        (policy.retain_bf16() || (heads > 1U && policy.fixed_int8()));
#endif
    const bool batch_reply = pinned && whole_group && !screened && !batch_full;
    if (scored != 0U && !batch_reply && !group_heads_) group_heads_.emplace(std::size_t{decode_rows_} * Model::hidden_width);
    std::size_t shared_passes = 0U, slices = 0U;
    for (const auto& pass : passes) {
        shared_passes += pass.size() > 1U ? 1U : 0U;
        slices += pass.size();
        groups_.clear();
        pass_ids_.clear();
        unsigned total = 0;
        for (const auto& slice : pass) {
            auto& state = slots_.at(chunks[slice.member].lane)->state();
            groups_.push_back({&state, {state.committed(), slice.rows}});
            const auto ids = chunks[slice.member].tokens.subspan(slice.offset, slice.rows);
            pass_ids_.insert(pass_ids_.end(), ids.begin(), ids.end());
            total += slice.rows;
        }
        const auto embeddings = embeddings_.span().first(std::size_t{total} * Model::hidden_width);
        const auto hidden = hidden_.span().first(embeddings.size());
        auto scope = backend_.programs().prefill_pass(total, static_cast<unsigned>(pass.size()), Model::model_id);
        const bool packed_group = packed_group_projections_ && repacked_prefill_groups_ && pass.size() > 1U;
        backend_.set_packed_prompt_projections(sliced_prefill_group_ || packed_group);
        try {
            // A whole-prompt pass shares one expert CSR across the concatenated
            // rows. Each stateful stage still receives the member's own chunk.
            Forward forward(backend_, workspace(nullptr, GroupTapCapture::prefill));
            forward.append_batch(groups_, total, embeddings, hidden, [] {}, [](ConstRows) {}, [] {},
                [&](const auto& work) {
                    embed(pass_ids_, embeddings, total, ResidentAppendKind::prefill);
                    run_prefill_body(groups_, total, true, nullptr, work);
                });
        } catch (...) {
            backend_.set_packed_prompt_projections(false);
            backend_.programs().abandon_capture();
            throw;
        }
        backend_.set_packed_prompt_projections(false);
        std::size_t at = 0;
        for (const auto& slice : pass) {
            at += slice.rows;
            const auto member = slice.member;
            if (!chunks[member].final || slice.offset + slice.rows != rows[member]) continue;
            const auto m = score_rows[member];
            const float* input = hidden_.data() + (at - 1U) * Model::hidden_width;
            if (!batch_reply)
                device::native::copy(group_heads_->data() + m * Model::hidden_width, input, std::size_t{Model::hidden_width} * sizeof(float),
                                     device::native::device_to_device, stream_.get());
            if (batch_screened || batch_full) continue;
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
                    ::strix::head::logit_row_offset(static_cast<unsigned>(m), kLogitPitch), Model::output_vocabulary);
                project_head(input, row_scores, true, 1U, heads);
                if (batch_reply) continue;
                greedy_.enqueue(row_scores, stream_.get());
            }
            device::native::synchronize(stream_.get());
            tops[m] = checked_token(greedy_, 0U);
        }
    }
    if (batch_screened || batch_full || batch_reply) {
        auto scope = backend_.programs().prefill_pass(heads, heads, Model::model_id, true, "group-head");
        scope.mark(ResidentPrefillEvents::forward_end);
        if (batch_reply) {
            greedy_.enqueue_rows(logits_.span(), heads, kLogitPitch, stream_.get());
        } else {
#if defined(__HIPCC__)
            if (batch_screened) {
                enqueue_screened_rows(group_heads_->data(), heads, greedy_);
            } else {
                const auto scores = logits_.span().first(std::size_t{heads} * kLogitPitch);
                project_head_rows(group_heads_->data(), heads, scores);
                greedy_.enqueue_rows(scores, heads, kLogitPitch, stream_.get());
            }
#else
            if (batch_screened) {
                enqueue_screened_rows(group_heads_->data(), heads, greedy_);
            } else {
                const auto scores = logits_.span().first(std::size_t{heads} * kLogitPitch);
                project_cuda_cohort_scores(group_heads_->data(), heads, scores, true);
                greedy_.enqueue_rows(scores, heads, kLogitPitch, stream_.get());
            }
#endif
        }
        scope.mark(ResidentPrefillEvents::status_end);
        device::native::synchronize(stream_.get());
        for (std::size_t m = 0; m < members; ++m) {
            tops[m] = checked_token(greedy_, m);
            if (batch_screened) note_screened_pick();
        }
    }
    if (sliced_prefill_group_)
        std::cerr << Model::log_name << " prefill_batch members=" << members << " passes=" << passes.size()
                  << " shared_passes=" << shared_passes << " row_budget=" << prefill_rows_
                  << " slices=" << slices << '\n';
    last_logit_rows_ = heads;
    if (screened && !batch_full && heads != 0U) pending_scores_ = {group_heads_->data(), heads, logits_.data()};
}

template <class Binding>
unsigned ResidentDecoder<Binding>::prewarm_window_programs(bool allow_allocation_fallback, bool extra_slots) {
    if (!window_programs()) return 0U;
    auto& state = slots_.front()->state();
    if (state.committed() != 0U || state.staged() || state.poisoned() || staged_window_) return 0U;
    auto max_rows = taped_window_program_limit(state);
    if (max_rows < 2U) return 0U;
    const bool budgeted_hip = Backend::kBackendHip && slot_windows_ && allow_allocation_fallback;
    const bool warm_extra_slots = budgeted_hip && extra_slots && multi_slot_window_programs();
    if (budgeted_hip)
        max_rows = std::min(max_rows, static_cast<unsigned>(exec::kWidthGraphCacheEntries) + 1U);
    const auto before = window_program_captures();
    const std::array<unsigned, Model::wide_verify_rows> ids{};
    std::array<unsigned, Model::wide_verify_rows> picks{};
    unsigned active_rows = 0U, active_slot = 0U;
    const auto record_failure = [&](std::string reason) {
        profile::record_decline({"serve-verify-window-prewarm", "on", "failed", profile::DeclineOrigin::backend,
            "slot=" + std::to_string(active_slot) + " rows=" + std::to_string(active_rows), std::move(reason)}, std::cerr);
    };
    synchronize();
#if defined(__HIPCC__)
    if (budgeted_hip) {
        backend_.programs().configure_window_prewarm(warm_extra_slots);
        window_program_bytes_ = 0U;
    }
#endif
    const auto free_before = device::native::memory_info().device_free;
    const auto warm_served_window = [&](unsigned slot, unsigned rows) {
        active_slot = slot;
        active_rows = rows;
        // The real served greedy route binds its physical tape, history and taps.
        const auto input = std::span(ids).first(rows);
        stage_slot_window(slot, input, std::span(picks).first(rows));
        commit_slot_window(slot, input, 0U);
        reset_slot(slot);
    };
    try {
        for (unsigned rows = 2U; rows <= max_rows; ++rows) {
#if !defined(__HIPCC__)
            if (backend_.lowbit_applies(ResidentAppendKind::verify, rows)) continue;
#endif
            if (budgeted_hip) {
                warm_served_window(0U, rows);
            } else {
                active_rows = rows;
                (void)forward_rows(ids.data(), rows, LogitRows::all);
                reset_slot(0U);
            }
        }
        if (warm_extra_slots) {
            // Keep the first slot's widths and use the extra entries for the
            // narrowest windows across the other slots first.
            auto remaining = exec::kWidthGraphCacheEntries;
            for (unsigned rows = 2U; rows <= max_rows && remaining != 0U; ++rows) {
                for (unsigned slot = 1U; slot < slots_.size() && remaining != 0U; ++slot) {
                    auto* owner = slots_.get_if(slot);
                    if (!owner || !owner->convolution_tape_data()) continue;
                    if (const auto* bound = owner->active_state();
                        bound && (bound->committed() != 0U || bound->staged() || bound->poisoned())) continue;
                    active_slot = slot;
                    active_rows = rows;
                    if (!owner->active_state()) reset_slot(slot);
                    if (rows > taped_window_program_limit(owner->state())) continue;
                    --remaining;
                    warm_served_window(slot, rows);
                }
            }
        }
        synchronize();
    } catch (const DeviceAllocationError& error) {
        record_failure(error.what());
        if (!allow_allocation_fallback) throw;
        synchronize();
        set_window_programs(false);
        if (staged_window_ == active_slot) staged_window_.reset();
        reset_slot(active_slot);
        synchronize();
        return 0U;
    } catch (const std::exception& error) {
        const char* message = error.what();
        record_failure(*message ? message : "device verification failed");
        throw;
    } catch (...) {
        record_failure("unknown exception during device verification");
        throw;
    }
    const auto free_after = device::native::memory_info().device_free;
    if (free_before > free_after) window_program_bytes_ += free_before - free_after;
    window_prewarm_rows_ = 0U;
    window_extra_reserve_ = 0U;
    if constexpr (Backend::kBackendHip) if (warm_extra_slots && lazy_served_slots_) {  // HIP-only (C4127 on CUDA hosts)
        // The extra-slot keys of unbacked slots are captured at their first growth (prewarm_grown_slot_windows):
        // price them now so the load plan keeps their bytes, and replay only warmed keys in service.
        const auto plan = extra_window_prewarm_plan(static_cast<std::uint32_t>(slots_.size()), max_rows,
                                                    static_cast<std::uint32_t>(exec::kWidthGraphCacheEntries));
        const auto pending = static_cast<std::uint64_t>(std::ranges::count_if(plan, [&](const auto& key) {
            return slots_.get_if(key.first) == nullptr;
        }));
        const auto warmed = window_program_captures() - before;
        window_prewarm_rows_ = max_rows;
        if (warmed != 0U) window_extra_reserve_ = (window_program_bytes_ + warmed - 1U) / warmed * pending;
        window_program_bytes_ += window_extra_reserve_;
        std::cerr << "strix-window-prewarm/v1 event=load lazy=1 captures=" << warmed << " pending_keys=" << pending
                  << " reserved=" << window_extra_reserve_ << '\n';
    }
    // Served HIP never captures a window inside a decode step (eager and lazy slots alike).
    if (budgeted_hip) backend_.programs().use_prewarmed_window_graphs();
    // No budgeted key was evicted: the two loops are bounded by the cache limits.
    return window_program_captures() - before;
}

#if !defined(__HIPCC__)
namespace {
struct CohortWarmupCaptureDeclined {};
}
#endif

template <class Binding>
exec::CohortProgramPreparation ResidentDecoder<Binding>::prewarm_cohort_programs(
    unsigned lanes, const std::function<bool(std::uint64_t)>& budget) {
#if defined(__HIPCC__)
    (void)lanes;
    (void)budget;
    return {};
#else
    exec::CohortProgramPreparation warmed;
    const auto start = std::chrono::steady_clock::now();
    const auto last = cohort_policy_.last_warm_bucket(lanes, decode_rows_);
    if (last == 0U || !backend_.programs().cohort_step_graphs() ||
        calibrated_decode_ || has_incumbent_weight_timing()) {
        warmed.decline = "resident route does not admit fixed cohort programs";
        return warmed;
    }
    if (!budget(0U)) {
        warmed.decline = "resident slot or prefix capacity";
        return warmed;
    }

    // Only the startup owner calls this on an unused decoder. No scheduler or prefix store
    // sees the synthetic token. Rebuild the slot (including its page table) after each launch.
    const unsigned slot = 0U, token = 0U;
    const std::span slots(&slot, 1U), ids(&token, 1U);
    auto& owner = *slots_.front();
    const auto& state = owner.state();
    if (state.committed() != 0U || state.staged() || state.poisoned() || staged_window_ || async_decode_.pending())
        throw std::logic_error("cohort prewarm requires an empty startup slot");
    synchronize();
    const auto baseline = device::native::memory_info().free;
    const auto initial_advance = plain_advance_submitted_;
    const auto bytes_used = [&] {
        const auto free = device::native::memory_info().free;
        return baseline - std::min(baseline, free);
    };
    const auto reset = [&] {
        discard_decode_advance();
        synchronize();
        groups_.clear();
        padded_groups_.clear();
        pending_scores_ = {};
        last_logit_rows_ = 0U;
        reset_slot(slot);
        synchronize();
        // Allocation failure during this synthetic attempt must not disable later lazy advance.
        if (async_decode_.disabled()) async_decode_ = {};
    };
    const auto drop = [&](unsigned width) {
        const auto retained = warmed.count == 0U ? 0U : warmed.buckets[warmed.count - 1U];
        backend_.programs().drop_warm_cohort_program(width, retained);
        if (retained == 0U) {
            async_decode_ = {};
            warmed.scalar_captures = 0U;
        }
    };
    for (unsigned width = 1U;; width = std::min(2U * width, last)) {
        unsigned pick;
        try {
            auto prepare_next = []() noexcept {};
            const bool advance = decode_step_.async_output(decode_advance_enabled());
            if (width == 1U && backend_.programs().step_graphs()) {
                const auto before = backend_.programs().step_graph().instantiations();
                DecodeOverlap overlap(prepare_next, advance);
                with_decode_overlap(overlap, [&] { decode_slots(slots, ids, std::span(&pick, 1U), false); });
                warmed.scalar_captures = backend_.programs().step_graph().instantiations() - before;
                reset();
            }
            auto& lane_state = owner.state();
            groups_.push_back({&lane_state, {lane_state.committed(), 1U}});
            DecodeOverlap overlap(prepare_next, advance);
            with_decode_overlap(overlap, [&] {
                decode_cohort(slots, ids, std::span(&pick, 1U), width, false, true);
            });
        } catch (const CohortWarmupCaptureDeclined&) {
            warmed.decline = "could not capture the cohort bucket";
        } catch (const DeviceAllocationError&) {
            warmed.decline = "device allocation failed";
        } catch (const std::bad_alloc&) {
            warmed.decline = "allocation failed";
        }
        reset();
        if (warmed.decline || !budget(bytes_used())) {
            if (!warmed.decline) warmed.decline = "resident slot or prefix capacity";
            drop(width);
            // Driver allocations can be released at a different granularity than an executable.
            while (warmed.count != 0U && !budget(bytes_used()))
                drop(warmed.buckets[--warmed.count]);
            break;
        }
        warmed.buckets[warmed.count++] = width;
        if (width == last) break;
    }
    decode_slot_work_ = {};
    warmed.bytes = bytes_used();
    warmed.advance_replays = plain_advance_submitted_ - initial_advance;
    warmed.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return warmed;
#endif
}

template <class Binding>
std::optional<typename ResidentDecoder<Binding>::MixedProgramPreparation>
ResidentDecoder<Binding>::prewarm_mixed_programs(unsigned lanes, const std::function<bool(std::uint64_t)>& budget) {
#if defined(__HIPCC__)
    (void)lanes;
    (void)budget;
    return std::nullopt;
#else
    if (!serve::wide_mixed_graphs_enabled()) return std::nullopt;
    MixedProgramPreparation warmed;
    const auto start = std::chrono::steady_clock::now();
    const auto finish = [&](const char* reason) {
        warmed.reason = reason;
        warmed.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        return std::optional<MixedProgramPreparation>{warmed};
    };
    // Anchor + 7 drafts per lane, bounded by the slot window.
    const auto lane_rows = std::min<std::uint32_t>(8U, max_slot_window());
    const auto count = static_cast<std::uint32_t>(std::min<std::size_t>(lanes, slots_.size()));
    if (!mixed_graphs_enabled_ || !backend_.programs().cohort_step_graphs() || !cohort_policy_.enabled ||
        !slot_windows_ || count < 2U || 2U * lane_rows <= kMaxVerifyRows || max_mixed_rows() <= kMaxVerifyRows)
        return finish("no-wide-route");
    if (!budget(0U)) return finish("capacity");
    if (staged_window_ || async_decode_.pending()) return finish("slots-busy");
    // Only the startup owner calls this on unused slots: no scheduler or prefix store sees the synthetic rows.
    auto& graphs = backend_.programs().mixed_graphs(mixed_verify_rows_);
    synchronize();
    const auto baseline = device::native::memory_info().free;
    const auto bytes_used = [&] { return baseline - std::min(baseline, device::native::memory_info().free); };
    std::vector<::strix::session::SlotRows> round;
    std::vector<std::uint32_t> tokens, top, keep;
    const char* reason = "none";
    for (std::uint32_t n = 2U; n <= count; ++n) {
        const auto rows = n * lane_rows;
        if (rows > max_mixed_rows()) break;  // one physical pass per round: its width class is the one captured
        round.clear();
        for (std::uint32_t slot = 0U; slot < n; ++slot) round.push_back({slot, lane_rows});
        tokens.assign(rows, 0U);
        top.assign(rows, 0U);
        keep.assign(n, 0U);
        const auto before = graphs.instantiations();
        std::uint32_t width = 0U;
        try {
            if (const auto* decline = serve::prepare_mixed_prewarm_slots(slots_, n,
                    [this](unsigned slot) { reset_slot(slot); })) {
                reason = decline;
                break;
            }
            stage_mixed_slots(round, tokens, top, false, {}, {}, {}, {}, {});
            width = mixed_slot_work_.max_pass_rows;
            commit_slot_rows(round, tokens, keep);
        } catch (const DeviceAllocationError&) {
            reason = "device-allocation";
        } catch (const std::bad_alloc&) {
            reason = "allocation";
        }
        discard_mixed_preview();
        synchronize();
        groups_.clear();
        staged_groups_.clear();
        pending_scores_ = {};
        last_logit_rows_ = 0U;
        for (std::uint32_t slot = 0U; slot < n; ++slot) reset_slot(slot);
        synchronize();
        const auto added = graphs.instantiations() - before;
        if (added != 0U && !budget(bytes_used())) {
            graphs.erase(width);
            reason = "capacity";
        }
        if (std::string_view(reason) != "none") break;
        if (added != 0U && width > kMaxVerifyRows) {
            warmed.buckets.push_back(width);
            warmed.captures += added;
        }
    }
    mixed_slot_work_ = {};
    return finish(reason);
#endif
}

template <class Binding>
void ResidentDecoder<Binding>::decode_slots(std::span<const unsigned> slots, std::span<const unsigned> ids, std::span<unsigned> top,
                  bool reads_scores, std::span<const std::uint8_t> score_readers) {
    // Outstanding readers prevent an unconsumed output from being advanced on the shared stream.
    const bool any_reader = reads_scores || std::ranges::any_of(score_readers, [](auto read) { return read != 0U; });
    decode_slot_work_ = {};
    discard_resident_preview();
    discard_mixed_preview();
    if (async_decode_.pending()) {
        if (!any_reader && top.size() == slots.size() && consume_decode_advance(slots, ids, top)) return;
        discard_decode_advance();
    }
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
        decode_slots_served(slots, ids, top, any_reader);
        if (!async_decode_.pending()) trace_decode_advance("synchronous", slots.size(), decode_slot_work_);
        return;
    }
#endif
    if (slots.empty() || slots.size() != ids.size() || slots.size() != top.size() || slots.size() > decode_rows_)
        throw std::invalid_argument("resident decoder: invalid decode batch size");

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
        const auto rows = static_cast<std::uint32_t>(slots.size());
        const auto width = dense_policy_.graph_width(rows, cohort_policy_.decode_width(rows, decode_rows_));
        if (width != 0U) {
            taps_skip_group(slots);
            decode_cohort(slots, ids, top, width, any_reader);
            return;
        }
    }
#endif
    if (groups_.size() == 1U) {
        top[0] = append(*groups_[0].state, ids.first(1U), true, {}, ResidentAppendKind::decode, {}, nullptr, any_reader);
        last_logit_rows_ = async_decode_.pending() ? 0U : 1U;
        return;
    }
    taps_skip_group(slots);

    const auto rows = static_cast<unsigned>(ids.size());
    const auto embeddings = embeddings_.span().first(ids.size() * Model::hidden_width);
    const auto hidden = hidden_.span().first(embeddings.size());
    const auto logits = logits_.span().first(std::size_t{rows} * kLogitPitch);
    // Verify routing gives each packed row the decode MoE and attention arithmetic.
    const auto kind = rows <= kMaxVerifyRows ? ResidentAppendKind::verify : ResidentAppendKind::decode;
    // Verify rows level 2: lanes whose scores nobody reads pick through the lanes form of the EXACT screened head
    // (one plane read for the cohort, each lane with its one-row token and status). Their score rows are recomputed
    // on a read all the same (materialize_scores): the lanes' head inputs stay in hidden_.
#if defined(__HIPCC__)
    // Cohort weights follow decode admission even when the packed kernels use verify geometry.
    const bool lanes_screened = screen_matches(ResidentAppendKind::decode, rows) &&
                                head_policy().screen_matches(rows) && verify_lanes_pick_ && !any_reader && rows > 1U && rows <= verify_screen_lanes();
#endif
#if !defined(__HIPCC__)
    bool band_picked = false;
#endif
    select_lowbit_cohort(groups_, {.live_lanes = rows, .physical_rows = rows});
    Forward forward(backend_, workspace());
    const auto batch = [&] {
        forward.template append_batch<true>(groups_, rows, embeddings, hidden, [&] {
            embed(ids, embeddings, rows, kind, rows);
        }, [&](ConstRows output) {
#if defined(__HIPCC__)
            if (lanes_screened) {
                greedy_.enqueue_produced_rows(rows, [&](HipGreedyRowsReply* replies) {
                    return screen_->enqueue_lanes(output.data(), rows, Model::hidden_width, replies, stream_.get(),
                                                  resident_batched_head_enabled());
                });
                return;
            }
            if (!try_project_batched_head(output.data(), rows, logits) &&
                !project_tensor_head(output.data(), rows, logits, static_cast<unsigned>(kLogitPitch), true))
                for (unsigned row = 0; row < rows; ++row)
                    project_head(output.data() + std::size_t{row} * Model::hidden_width,
                                 logits.subspan(::strix::head::logit_row_offset(row, kLogitPitch), Model::output_vocabulary), true);
#else
            band_picked = !any_reader && try_pick_banded_head(output.data(), rows, logits, greedy_, true);
            if (band_picked) return;
            project_cuda_cohort_scores(output.data(), rows, logits, true);
#endif
            greedy_.enqueue_rows(logits, rows, kLogitPitch, stream_.get());
        }, [&] {
            for (std::size_t row = 0; row < top.size(); ++row) (void)checked_token(greedy_, row);
        }, [&](auto& work) {
#if defined(__HIPCC__)
            submit_hip_cohort(slots, ids, groups_, kind, rows, rows, [&](unsigned, bool) { work(); });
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
        if (has_w6_head()) note_resident_head(ResidentHeadPath::screened, rows, 1U);
    }
#else
    if (band_picked) pending_scores_ = {hidden_.data(), rows, logits.data()};
#endif
    last_logit_rows_ = rows;
}

#if defined(__HIPCC__)
template <class Binding>
void ResidentDecoder<Binding>::replay_hip_split_decode(unsigned lanes) {
    auto& graphs = backend_.programs().decode_cohort_graphs();
    auto* const block = graphs.block();
    for (unsigned index = 0; index < hip_split_decode_passes_.size(); ++index) {
        const auto& pass = hip_split_decode_passes_[index];
        const auto width = pass.key.width;
        backend_.prepare_route(width, pass.kind, lanes);
        device::native::check(core::pointwise::elements(width,
            AdvanceSavedDecodeRows<ResidentAsyncDecode::PackedPicks>{async_decode_.pass_picks(pass.first), block,
                hip_split_decode_blocks_->data() + index, Model::output_vocabulary, pass.rows},
            stream_.get()), "prepare split device decode rows");
        graphs.replay_device_descriptor(stream_.get(), pass.rows, width, pass.key);
        if (pass.head) pass.head();
        backend_.programs().publish_and_advance([&](auto flags, const unsigned* auxiliary) {
            async_decode_.record_pass(stream_.get(), index, pass.first, pass.rows, greedy_.device_picks(false),
                                      flags, auxiliary);
        });
    }
    backend_.programs().prepare_overlap();
}

template <class Binding>
void ResidentDecoder<Binding>::decode_slots_served(std::span<const unsigned> slots, std::span<const unsigned> ids, std::span<unsigned> top,
                         bool reads_scores) {
    if (slots.empty() || slots.size() != ids.size() || slots.size() != top.size() || slots.size() > decode_rows_)
        throw std::invalid_argument("resident decoder: invalid decode batch size");

    last_logit_rows_ = 0U;
    pending_scores_ = {};  // every forward below rewrites hidden_
    groups_.clear();
    if (slots.size() == 1U) {
        // A single row uses its step replay without building a cohort descriptor.
        auto& state = slots_.at(slots.front())->state();
        validate_inputs(state, ids, {});
        top[0] = append(state, ids, true, {}, ResidentAppendKind::decode, {}, nullptr, reads_scores);
        last_logit_rows_ = async_decode_.pending() ? 0U : 1U;
        decode_slot_work_.physical_rows = decode_slot_work_.max_pass_rows = decode_slot_work_.passes = 1U;
        return;
    }
    for (std::size_t row = 0; row < slots.size(); ++row) {
        auto& state = slots_.at(slots[row])->state();
        validate_inputs(state, ids.subspan(row, 1U), {});
        groups_.push_back({&state, {state.committed(), 1U}});
    }
    taps_skip_group(slots);  // the grouped passes store no taps (decode_slots)

    // Lane r's head scores land at logit row r for any pass split.
    const auto lanes = static_cast<unsigned>(ids.size());
    AppendState::require_batch(groups_);
    bool screened = false;
    const auto limit = wide_served_rows_ ? decode_rows_ : kCohortPassRows;
    const auto cap = Model::cohort_pass_cap(backend_.packed_decode(), limit);
    const auto plan = plan_cohort_passes(lanes, cap);
    const auto kind_of = [](unsigned rows) {
        return rows <= kMaxVerifyRows ? ResidentAppendKind::verify : ResidentAppendKind::decode;
    };
    const auto capacity_of = [&](unsigned rows) {
        return backend_.packed_decode() && rows <= kCohortPassRows ? std::min(decode_rows_, kCohortPassRows) : rows;
    };
    bool split_advance = !reads_scores && plan.count > 1U && plan.base > 1U && extended_decode_advance_enabled() &&
        capacity_of(plan.rows(0U)) <= exec::kStepMaskRows && hip_eager_lanes_ &&
        backend_.programs().admits_eager_lanes() && backend_.programs().cohort_step_graphs();
    if (split_advance) {
        bool incumbent = true;
        for (unsigned pass = 0; pass < plan.count; ++pass) {
            const auto rows = plan.rows(pass);
            incumbent &= !backend_.lowbit_applies(kind_of(rows), rows, lanes);
        }
        split_advance = reserve_decode_advance(slots, incumbent, plan.count);
    }
    if (split_advance) {
        try {
            if (!hip_split_decode_blocks_ || hip_split_decode_blocks_->span().size() < plan.count)
                hip_split_decode_blocks_ = std::make_unique<device::native::Buffer<exec::StepBlock>>(plan.count);
            hip_split_decode_passes_.assign(plan.count, {});
        } catch (const std::exception&) {
            split_advance = false;
        }
    }

    const auto run_pass = [&](unsigned first, unsigned rows, std::span<const unsigned> pass_ids,
                              std::span<unsigned> picks, HipSplitDecodePass* split = nullptr, unsigned index = 0U) {
        const auto embeddings = embeddings_.span().first(std::size_t{rows} * Model::hidden_width);
        const auto hidden = hidden_.span().first(embeddings.size());
        const auto scores = logits_.span().subspan(::strix::head::logit_row_offset(first, kLogitPitch));
        const auto logits = scores.first(::strix::head::logit_rows_elements(rows, Model::output_vocabulary, kLogitPitch));
        // Verify routing gives each packed row the decode MoE and attention arithmetic.
        const auto kind = kind_of(rows);
        const auto groups = std::span<const AppendGroup>(groups_).subspan(first, rows);
        select_lowbit_cohort(groups, {.live_lanes = lanes, .physical_rows = rows});
        // Head (Model::served_pass_screened): a one-pass cohort whose scores nobody reads picks through the lanes
        // form of the EXACT screened head; its score rows are recomputed on a read (pending_scores_ below).
        screened = Model::served_pass_screened(served_lanes_pick_ && head_policy().screen_matches(rows), reads_scores,
                                             !screen_matches(ResidentAppendKind::decode, rows), rows, lanes,
                                             screen_ ? screen_->max_lanes() : 0U);
        Forward forward(backend_, workspace());
        auto physical_rows = rows;
        // Short passes can reuse width classes. A wide candidate may reuse the
        // tile of the live rows when the graph policy allows classes.
        const auto replay_capacity = live_cohort_tiles_.enabled
            ? std::min(decode_rows_, LiveCohortTiles::ceiling(rows))
            : capacity_of(rows);
        const auto pass_slots = slots.subspan(first, rows);
        const bool incumbent_cohort = !backend_.lowbit_applies(kind, rows, lanes);
        const bool can_advance = split || (!reads_scores && rows == lanes &&
            backend_.programs().cohort_step_graphs() && reserve_decode_advance(pass_slots, incumbent_cohort));
        const bool current_reply = !can_advance && !reads_scores && rows == lanes && reserve_decode_reply(pass_slots);
        const bool batched_reply = can_advance || current_reply;
        bool head_due = false;
        bool head_captured = false;
        CohortDecodeReplay replay;
        const auto output = [this, screened, rows, hidden, scores, logits, batched_reply] {
            if (screened) {
                greedy_.enqueue_produced_rows(rows, [&](HipGreedyRowsReply* replies) {
                    return screen_->enqueue_lanes(hidden.data(), rows, Model::hidden_width, replies, stream_.get(),
                                                  resident_batched_head_enabled());
                }, !batched_reply);
                return;
            }
            project_head_rows(hidden.data(), rows, scores.first(std::size_t{rows} * kLogitPitch));
            greedy_.enqueue_rows(logits, rows, kLogitPitch, stream_.get(), !batched_reply);
        };
        const auto finish = [&] {
            const bool run_head = std::exchange(head_due, false);
            const auto next = std::exchange(replay, {});
            if (next.launch) {
                if (run_head) output();
                submit_decode_advance(
                    {greedy_.device_picks(false), next.block, next.table, nullptr, Model::output_vocabulary},
                    [this, next, rows, run_head, output] {
                        next.launch(next.graph, stream_.get(), rows);
                        if (run_head) output();
                    }, physical_rows);
            } else if ((run_head && can_advance) || current_reply) {
                if (run_head) output();
                queue_decode_reply(DecodeAdvance::current);
            } else if (run_head) {
                backend_.programs().finish_after(output);
            } else {
                backend_.programs().finish();
            }
        };
        const auto work = [&] {
            const HipCohortHead head{
                screened ? exec::CohortEpilogue::picks : exec::CohortEpilogue::scores, first, batched_reply};
            physical_rows = submit_hip_cohort(pass_slots, pass_ids, groups, kind, lanes, replay_capacity,
                                             [&](unsigned width, bool capture_head) {
                if (width == rows) {
                    forward.run_batch(groups, rows, embeddings, hidden, [&] {
                        embed(pass_ids, embeddings, rows, kind, lanes);
                    });
                    if (capture_head) output();
                    return;
                }
                padded_groups_.assign(groups.begin(), groups.end());
                padded_groups_.resize(width, groups.front());
                const auto elements = std::size_t{width} * Model::hidden_width;
                const auto padded_embeddings = embeddings_.span().first(elements);
                forward.run_batch(padded_groups_, width, padded_embeddings, hidden_.span().first(elements),
                    [&] { embed(pass_ids, padded_embeddings, width, kind, lanes); });
                if (capture_head) output();
            }, [&](auto& graphs, unsigned width, bool capture_head, const auto& key) {
                head_captured = capture_head;
                if (!split && can_advance) replay.bind(graphs);
                if constexpr (std::is_same_v<typename std::remove_reference_t<decltype(graphs)>::DeviceRow, exec::StepBlock>) {
                    if (split) {
                        *split = {first, rows, kind, key, {}};
                        device::native::copy(hip_split_decode_blocks_->data() + index, graphs.block(),
                                             exec::step_block_bytes(width), device::native::device_to_device, stream_.get());
                    }
                }
            }, &head);
            head_due = !head_captured;
            if (head_captured && !batched_reply) greedy_.replayed(rows);
        };
        if (split) {
            work();
            if (head_due) {
                output();
                split->head = output;
            }
            backend_.programs().publish_and_advance([&](auto flags, const unsigned* auxiliary) {
                async_decode_.record_pass(stream_.get(), index, first, rows, greedy_.device_picks(false), flags, auxiliary);
            });
        } else {
            AppendState::append_batch(groups, finish, work, [&] {
                if (!batched_reply)
                    for (unsigned row = 0; row < rows; ++row) (void)checked_token(greedy_, row);
            });
            if (batched_reply) std::ranges::copy(async_decode_.current_tokens(), picks.begin());
            else for (unsigned row = 0; row < rows; ++row) picks[row] = greedy_.token(row);
        }
        decode_slot_work_.physical_rows += physical_rows;
        decode_slot_work_.max_pass_rows = std::max(decode_slot_work_.max_pass_rows, physical_rows);
        ++decode_slot_work_.passes;
    };
    if (split_advance) {
        bool assembled = false;
        AppendState::append_batch(groups_, [&] {
            if (!std::exchange(assembled, false)) {
                device::native::synchronize(stream_.get());
                return;
            }
            const auto& graphs = backend_.programs().decode_cohort_graphs();
            if (std::ranges::all_of(hip_split_decode_passes_, [&](const auto& pass) {
                    return pass.key.width != 0U && graphs.device_replay_nodes(pass.key.width, pass.key) != 0U;
                })) {
                decode_advance_work_ = {.physical_rows = decode_slot_work_.physical_rows, .passes = plan.count,
                    .replays = plan.count, .max_pass_rows = decode_slot_work_.max_pass_rows};
                decode_advance_replay_ = [this, lanes] { replay_hip_split_decode(lanes); };
                queue_decode_reply(DecodeAdvance::submit);
            } else {
                queue_decode_reply(DecodeAdvance::current);
            }
        }, [&] {
            for (unsigned pass = 0; pass < plan.count; ++pass) {
                const auto first = plan.first(pass);
                const auto rows = plan.rows(pass);
                // Only the initial host-driven round stages descriptors. The
                // pinned staging slot must retire before the next upload.
                if (pass != 0U) device::native::synchronize(stream_.get());
                run_pass(first, rows, ids.subspan(first, rows), {}, &hip_split_decode_passes_[pass], pass);
            }
            assembled = true;
        }, [] {});
        std::ranges::copy(async_decode_.current_tokens(), top.begin());
    } else {
        ::strix::serve::run_cohort_passes(ids, top, cap, pass_ids_, pass_picks_,
            [&](unsigned first, unsigned rows, std::span<const unsigned> pass_ids, std::span<unsigned> picks) {
                run_pass(first, rows, pass_ids, picks);
            }, [&] {
                for (const auto& group : groups_) group.state->poison();
                last_logit_rows_ = 0U;
            });
    }
    if (screened) {
        // The one pass's head inputs stay in hidden_ until the next forward (materialize_scores reads them).
        if (!async_decode_.pending()) pending_scores_ = {hidden_.data(), lanes, logits_.data()};
        ++lanes_picks_;
        note_resident_head(ResidentHeadPath::screened, lanes, 1U);
        if (served_screened_passes_++ == 0U)
            std::cerr << Model::short_name << " HIP served cohort head screened lanes=" << lanes << '\n';
    }
    last_logit_rows_ = async_decode_.pending() ? 0U : lanes;
}
#endif

template <class Binding>
auto ResidentDecoder<Binding>::forward_rows(const unsigned* ids, unsigned rows, LogitRows read, std::span<float> logits) -> Rows {
    if (rows == 0U || rows > max_verify_rows())
        throw std::invalid_argument("invalid resident resident verify width");
    auto& state = slots_.front()->state();
    const Rows input{ids, rows};
    validate_inputs(state, input, {});
    if (!logits.empty() && logits.size() != std::size_t{rows} * Model::output_vocabulary)
        throw std::invalid_argument("invalid resident verify logits shape");
    auto top = std::span(verify_top_).first(rows);
    (void)append(state, input, true, logits, ResidentAppendKind::verify, top, nullptr, read == LogitRows::scores);
    std::ranges::copy(input, verify_ids_.begin());
    return top;
}

template <class Binding>
bool ResidentDecoder<Binding>::tap_scores(unsigned visit, std::span<float> host) {
    const auto tap = TapPlan::index(visit);
    auto& state = slots_.front()->state();
    if (tap == TapPlan::count || visit == Model::visits || draft_taps_.span().empty() ||
        state.committed() == 0U || state.staged())
        return false;
    if (host.size() != Model::output_vocabulary) throw std::invalid_argument("invalid resident tap scores shape");
    const auto stream = stream_.get();
    const auto row = draft_taps_.span().subspan(
        TapPlan::elements(state.committed() - 1U) + std::size_t{tap} * Model::hidden_width, Model::hidden_width);
    std::array<std::uint16_t, Model::hidden_width> bits{};
    device::native::copy(bits.data(), row.data(), row.size_bytes(), device::native::device_to_host, stream);
    if (tap_scale_.empty()) {
        std::array<std::uint16_t, Model::hidden_width> scale{};
        device::native::copy(scale.data(), Model::norm(weights_).data(), sizeof(scale), device::native::device_to_host,
                       stream);
        device::native::synchronize(stream);
        tap_scale_.resize(Model::hidden_width);
        for (unsigned i = 0; i < Model::hidden_width; ++i) tap_scale_[i] = numeric::bf16_bits::bf16_to_float(scale[i]);
        tap_row_.emplace(Model::hidden_width);
        tap_logits_.emplace(Model::output_vocabulary);
    }
    device::native::synchronize(stream);
    std::array<float, Model::hidden_width> x{};
    double square = 0.0;
    for (unsigned i = 0; i < Model::hidden_width; ++i) {
        x[i] = numeric::bf16_bits::bf16_to_float(bits[i]);
        square += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
    const auto inverse = static_cast<float>(1.0 / std::sqrt(square / Model::hidden_width + 1e-6));
    for (unsigned i = 0; i < Model::hidden_width; ++i) x[i] = (x[i] * inverse) * tap_scale_[i];
    device::native::copy(tap_row_->data(), x.data(), sizeof(x), device::native::host_to_device, stream);
    project_head(tap_row_->data(), tap_logits_->span(), true);
    device::native::copy(host.data(), tap_logits_->data(), host.size_bytes(), device::native::device_to_host, stream);
    device::native::synchronize(stream);
    return true;
}

template <class Binding>
void ResidentDecoder<Binding>::prefill_gate_rows(std::span<const unsigned> prompt, std::span<float> logits) {
    backend_.programs().abandon_capture();
    settle_pending_scores(false);
    auto& state = slots_.front()->state();
    validate_inputs(state, prompt, {});
    const auto rows = logits.size() / Model::output_vocabulary;
    if (rows == 0U || rows > prompt.size() || logits.size() % Model::output_vocabulary != 0U)
        throw std::invalid_argument("invalid resident prefill gate head shape");
    const auto start = state.committed();
    const auto first_tail_row = prompt.size() - rows;
    const auto score_rows = static_cast<unsigned>(std::min<std::size_t>(prefill_rows_, rows));
    // Capture the candidate's padded MMA arithmetic (wide lever or STRIX_HEAD_PAD_NARROW) on held-out
    // teacher-forced rows.
    const auto tensor_rows = head_policy().retain_bf16()
        ? std::min(score_rows, head_policy().workspace_rows(score_rows)) : score_rows;
    const auto scratch_rows = std::max(
        (head_policy().fixed_int8() || tensor_head_w8a8(tensor_rows)) ? tensor_rows : 0U,
                                      padded_mma_head(score_rows) ? score_rows : 0U);
    device::native::Buffer<float> wide_scores(std::size_t{scratch_rows} * kLogitPitch);
    (void)state.append_sequence(prompt, [&](std::span<const unsigned> chunk, bool /*last*/) {
        const auto first = std::size_t{state.committed() - start};
        const auto end = first + chunk.size();
        if (end <= first_tail_row) return append(state, chunk, false, {});
        const auto offset = std::max(first, first_tail_row) - first_tail_row;
        const auto count = end - std::max(first, first_tail_row);
        return append(state, chunk, false,
                      logits.subspan(offset * Model::output_vocabulary, count * Model::output_vocabulary),
                      ResidentAppendKind::prefill, {}, nullptr, false, wide_scores.span());
    }, prefill_rows_);
}

template <class Binding>
void ResidentDecoder<Binding>::publish_slot_directory() {
    slot_directory_host_.assign(std::size_t{kResidentLaneStates} * slot_capacity_, state::SlotEntry{});
    for (std::size_t slot = 0; slot < slots_.size(); ++slot) {
        auto* const owner = slots_.get_if(slot);
        if (!owner) continue;
        const auto planes = owner->planes();
        const auto entry = [&](std::uint32_t lane_state, const void* base, unsigned capacity) {
            slot_directory_host_[std::size_t{lane_state} * slot_capacity_ + slot] = {
                reinterpret_cast<std::uint64_t>(base), 0U, 0U, capacity, 0U};
        };
        entry(kResidentLaneKeys, key_lane_base(planes), cohort_context_);
        entry(kResidentLaneValues, planes.values.data(), cohort_context_);
        entry(kResidentLaneHistory, owner->history().data(), cohort_context_);
        const auto taps = group_draft_taps(static_cast<unsigned>(slot));
        if (!taps.empty())
            entry(kResidentLaneDraftTaps, taps.data(), static_cast<unsigned>(taps.size() / TapPlan::width));
        // The slot's convolution tape (staged windows of a mixed step record their inputs there); 0 = none bound.
        if (const auto* tape = owner->convolution_tape_data()) entry(kResidentLaneTape, tape, cohort_context_);
    }
    if (layout_.paged()) {
        if (!slot_directory_upload_) slot_directory_upload_.emplace(slot_directory_.span().size(), stream_.get());
        slot_directory_upload_->publish(slot_directory_host_, slot_directory_.data());
        slot_directory_dirty_ = false;
        return;
    }
    device::native::copy(slot_directory_.data(), slot_directory_host_.data(),
                   slot_directory_host_.size() * sizeof(state::SlotEntry), device::native::host_to_device, stream_.get());
    device::native::synchronize(stream_.get());
    slot_directory_dirty_ = false;
}

#if !defined(__HIPCC__)
template <class Binding>
void ResidentDecoder<Binding>::decode_split_slots(std::span<const unsigned> slots, std::span<const unsigned> ids, std::span<unsigned> top) {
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
            device::native::copy(split_scores_.data() + ::strix::head::logit_row_offset(first, kLogitPitch),
                           logits_.data(), std::size_t{rows} * kLogitPitch * sizeof(float),
                           device::native::device_to_device, stream_.get());
            // Same-stream ordering protects logits_ from the next pass. Let its host
            // setup overlap this copy. Retire the last copy before publishing any picks.
            if (first + rows == slots.size()) device::native::synchronize(stream_.get());
        }, [&] {
            for (const auto slot : slots) slots_[slot]->state().poison();
            last_logit_rows_ = 0U;
        });
    decode_slot_work_ = total_work;
    last_logit_rows_ = split_score_rows_ = static_cast<unsigned>(slots.size());
}
#endif

#if !defined(__HIPCC__)
template <class Binding>
void ResidentDecoder<Binding>::embed_lanes(MutableRows output, unsigned rows, ResidentAppendKind kind,
                 const exec::StepBlock* block, const exec::CohortTableRow* row_table, unsigned cohort_width,
                 unsigned live_rows) {
    const auto table = Model::embed(weights_);
    const auto gain = Model::embed_norm(weights_);
    backend_.start_chunk(rows, kind, cohort_width, live_rows);
    if (row_table) {
        backend_.check(cuda::core::step_inputs::enqueue_cohort_tokens(row_table, rows, lane_ids_.span(), stream_.get()));
    } else {
        backend_.check(cuda::core::step_inputs::enqueue(block ? block : backend_.programs().cohort_block(),
            cuda::core::step_inputs::Linear{{lane_anchor_.data(), lane_ids_.data(), lane_ids_.span().size()}},
            rows, stream_.get()));
    }
    backend_.check(Model::embed_cuda(table.data(), gain.data(), lane_ids_.data(), output.data(), rows,
                                                stream_.get()));
}
#endif

#if !defined(__HIPCC__)
template <class Binding>
void ResidentDecoder<Binding>::decode_cohort(std::span<const unsigned> slots, std::span<const unsigned> ids, std::span<unsigned> top,
                   std::uint32_t width, bool reads_scores, bool warming) {
    const auto rows = static_cast<unsigned>(slots.size());
    pending_scores_ = {};  // the cohort rewrites hidden_ and every score row it describes (last_logit_rows_)
    // Verify routing gives each packed row the decode MoE and attention arithmetic.
    const auto kind_of = [](unsigned count) {
        return count <= kMaxVerifyRows ? ResidentAppendKind::verify : ResidentAppendKind::decode;
    };
    backend_.prepare_route(width, kind_of(width), 0U, rows);
    // A cohort whose scores nobody reads picks every lane through the lanes form of the EXACT screened head when the
    // screened-head lever built its plane (cuda/core/head_screened.cuh: lane l is bitwise the R=1 head of its row, the
    // incumbent full-head token and status): the plane is read once for the cohort instead of the full BF16 head
    // once per lane. The score rows stay deferred (pending_scores_) and are projected from hidden_ only on a
    // read (materialize_scores), as after the one-row screened pick. A compact head keeps its own full head;
    // a padded MMA head (wide or pad-narrow) projects the cohort instead.
    const bool compact_head = weights_.compact_head_bound() &&
        (backend_.cuda_sp4_decode_bound() || backend_.lowbit_chunk());
    const bool lanes_screened = resident_screened_rows(
        screen_ && head_.reason == HeadReason::lever && !compact_head && !padded_mma_head(rows) &&
            head_policy().screen_matches(rows) &&
            !(resident_batched_head_enabled() && head_policy().prefers_batched_bf16(rows)),
        reads_scores, rows, exec::kCohortTableMaxRows);
    cohort_lanes_.clear();
    for (unsigned row = 0; row < rows; ++row)
        cohort_lanes_.push_back({slots[row], groups_[row].state->committed(), ids[row]});
    const auto logits = logits_.span().first(std::size_t{rows} * kLogitPitch);
    Forward forward(backend_, workspace());
    const bool can_advance = !reads_scores && reserve_decode_advance(slots, !backend_.lowbit_chunk());
    const bool batched_reply = can_advance || (!reads_scores && reserve_decode_reply(slots));
    const bool may_screen = screen_ && head_.reason == HeadReason::lever;
    const bool padded_tensor_head = tensor_head_w8a8(width) &&
        !(cohort_policy_.stable_decode_epilogue ? may_screen : lanes_screened);
    auto graph_policy = cohort_policy_;
    // Keep forward replay when padding would cross the head activation boundary. Score the live rows afterwards.
    if (head_policy().short_w8a8(rows) != head_policy().short_w8a8(width))
        graph_policy.capture_output = false;
    assert(warming || !padded_tensor_head || rows == width || !graph_policy.stable_decode_epilogue ||
           !graph_policy.capture_output || !graph_policy.capture_padded_output || tensor_head_w8a8(rows));
    const auto key = graph_policy.decode_key(rows, width, padded_tensor_head, lanes_screened, reads_scores,
                                             backend_.lowbit_chunk(), batched_reply);
    const bool capture_output = key.capture_output;
    const bool device_graph_reply = capture_output && decode_step_.graphs;
    const bool score_variant = cohort_policy_.stable_decode_epilogue && reads_scores;
    const auto enqueue_output = [this, lanes_screened](unsigned rows_to_score, bool readback) {
        if (lanes_screened) {
            greedy_.enqueue_produced_rows(rows_to_score, [&](std::uint32_t* device_tokens) {
                for (unsigned first = 0U; first < rows_to_score; first += screen_->max_lanes()) {
                    const auto status = screen_->enqueue(hidden_.data() + std::size_t{first} * Model::hidden_width,
                        ::strix::cuda::core::head_argmax::EmitIndexOrNone{device_tokens + first}, stream_.get(),
                        std::min(rows_to_score - first, screen_->max_lanes()), Model::hidden_width);
                    if (status != cudaSuccess) return status;
                }
                return cudaSuccess;
            }, stream_.get(), readback);
            return;
        }
        const auto scores = logits_.span().first(std::size_t{rows_to_score} * kLogitPitch);
        project_cuda_cohort_scores(hidden_.data(), rows_to_score, scores, decode_step_.head);
        greedy_.enqueue_rows(scores, rows_to_score, kLogitPitch, stream_.get(), readback);
    };
    const auto output = [enqueue_output, rows, batched_reply] { enqueue_output(rows, !batched_reply); };
    const auto read_picks = [&] {
        device::native::copy(greedy_.step_program_reply(), greedy_.step_program_device_token(),
            std::size_t{rows} * sizeof(std::uint32_t), device::native::device_to_host, stream_.get());
    };
    bool launched = false, replayed = false, dedicated_reply = false;
    std::size_t graph_nodes = 0U, descriptor_bytes = 0U;
    const auto submit = [&](auto& graphs, const auto& input) {
        using Input = std::remove_cvref_t<decltype(input)>;
        const auto table = [&]() -> const exec::CohortTableRow* {
            if constexpr (std::is_same_v<Input, exec::CohortTableSubmission>) return graphs.block();
            return nullptr;
        };
        const auto captures = graphs.instantiations();
        const bool had_failed = graphs.failed(width, score_variant);
        bool head_due = false;
        AppendState::append_batch(groups_, [&] {
            if (batched_reply && (launched || head_due) && !dedicated_reply) {
                dedicated_reply = true;
                const bool run_head = std::exchange(head_due, false);
                if (run_head) output();
                if (launched && can_advance) {
                    CohortDecodeReplay replay;
                    replay.bind(graphs);
                    submit_decode_advance(
                        {greedy_.device_picks(false), replay.block, replay.table, nullptr, Model::output_vocabulary},
                        [this, replay, rows, run_head, output] {
                            replay.launch(replay.graph, stream_.get(), rows);
                            if (run_head) output();
                        }, width);
                } else {
                    queue_decode_reply(DecodeAdvance::current);
                }
                return;
            }
            if (std::exchange(head_due, false)) backend_.programs().finish_after(output);
            else if (launched && device_graph_reply) backend_.programs().finish_after(read_picks);
            else backend_.programs().finish();
        }, [&] {
            const auto program_rows = std::size_t{width} * Model::hidden_width;
            const auto program = [&] {
                padded_groups_.assign(groups_.begin(), groups_.end());
                padded_groups_.resize(width, groups_.front());
                forward.run_batch(padded_groups_, width, embeddings_.span().first(program_rows),
                                  hidden_.span().first(program_rows), [&] {
                    embed_lanes(embeddings_.span().first(program_rows), width, kind_of(width), nullptr, table(), 0U, rows);
                });
                if (device_graph_reply) enqueue_output(width, false);
                else if (capture_output) output();
            };
            launched = backend_.programs().try_bound_cohort_graph(graphs, cohort_policy_.enabled, input, [&] {
                return cohort_lanes(slots.front(), width, table());
            }, program, key, false, score_variant);
            if (!launched) {
                if (warming) throw CohortWarmupCaptureDeclined{};
                if (!had_failed && graphs.failed(width, score_variant)) {
                    profile::record_decline({"serve-cohort-graph", "capture", "eager", profile::DeclineOrigin::backend,
                        "model=" + std::string(Model::model_id) + " width=" + std::to_string(width),
                        "could not capture the forward program"}, std::cerr);
                    std::fprintf(stderr, "%s CUDA cohort width=%u capture=declined fallback=eager\n",
                                 Model::short_name, width);
                }
                const auto eager_rows = std::size_t{rows} * Model::hidden_width;
                forward.run_batch(groups_, rows, embeddings_.span().first(eager_rows), hidden_.span().first(eager_rows),
                                  [&] { embed(ids, embeddings_.span().first(eager_rows), rows, kind_of(rows)); });
            }
            if (!launched || !capture_output) head_due = true;
            else greedy_.replayed(rows);
        }, [&] {
            if (!dedicated_reply)
                for (std::size_t row = 0; row < top.size(); ++row) (void)checked_token(greedy_, row);
        });
        if (launched) {
            replayed = graphs.instantiations() == captures;
            graph_nodes = graphs.nodes(width, score_variant);
            if constexpr (std::is_same_v<Input, exec::CohortTableSubmission>)
                descriptor_bytes = input.rows.size_bytes();
            else
                descriptor_bytes = exec::step_block_bytes(input.h.rows);
        }
    };
    const auto slots_used = static_cast<std::uint32_t>(slots_.size());
    if (width > exec::kStepMaskRows) {
        cohort_table_.resize(width);
        const auto table = exec::fill_cohort_decode_table(cohort_table_, cohort_lanes_, slots_used,
                                                          cohort_context_);
        submit(backend_.programs().wide_cohort_graphs(decode_rows_), table);
    } else {
        const auto block = exec::make_cohort_step(cohort_lanes_, width, slots_used, cohort_context_);
        submit(backend_.programs().decode_cohort_graphs(), block);
    }
    if (lanes_screened) {
        pending_scores_ = {hidden_.data(), rows, logits.data()};
        note_resident_head(ResidentHeadPath::screened, rows, resident_head_batches(rows, screen_->max_lanes()));
        if (lanes_picks_++ == 0U)
            std::fprintf(stderr, "%s CUDA cohort head screened lanes=%u max_lanes=%u scope=first-pass\n", Model::short_name, rows,
                         screen_->max_lanes());
    }
    const auto pass_rows = launched ? width : rows;
    decode_slot_work_ = {pass_rows, 1U, launched && !replayed ? 1U : 0U, replayed ? 1U : 0U,
                         launched ? 0U : 1U, descriptor_bytes,
                         std::size_t{rows} * sizeof(std::uint32_t), 0U, pass_rows};
    if (replayed) {
        ++(rows < width ? padded_cohort_replays_ : full_cohort_replays_);
        auto& reported = rows < width ? reported_padded_cohort_replays_ : reported_cohort_replays_;
        if (!reported.test(width - 1U)) {
            reported.set(width - 1U);
            std::fprintf(stderr, "%s CUDA cohort width=%u replay=complete rows=%u nodes=%zu\n", Model::short_name,
                         width, rows, graph_nodes);
        }
    }
    if (dedicated_reply) std::ranges::copy(async_decode_.current_tokens(), top.begin());
    else for (std::size_t row = 0; row < top.size(); ++row) top[row] = greedy_.token(row);
    last_logit_rows_ = async_decode_.pending() ? 0U : rows;
    if (async_decode_.pending()) pending_scores_ = {};
}
#endif

template <class Binding>
void ResidentDecoder<Binding>::embed(std::span<const unsigned> ids, MutableRows output, unsigned rows, ResidentAppendKind kind,
           unsigned decode_cohort_width, std::optional<unsigned> prefill_position) {
    const auto table = Model::embed(weights_);
    const auto gain = Model::embed_norm(weights_);
    // During a step-graph capture the token comes from the device descriptor.
    const auto* step = backend_.programs().capture_descriptor();
    backend_.start_chunk(rows, kind, decode_cohort_width);
    bool staged_ids = false;
    if (kind == ResidentAppendKind::prefill && backend_.programs().prefill_active() && resident_prefill_pinned()) {
        if (!std::exchange(prefill_token_upload_attempted_, true)) {
            try {
                prefill_token_upload_.emplace(token_ids_.span().size(), stream_.get());
            } catch (const std::runtime_error&) {
                // Allocation refusal leaves the usual embedding submission available.
                (void)device::native::take_last_error();
            }
        }
        if (prefill_position) {
            prefill_input_.resize(ids.size() * 2U);
            std::ranges::copy(ids, prefill_input_.begin());
            auto positions = std::span(prefill_input_).subspan(ids.size());
            std::iota(positions.begin(), positions.end(), *prefill_position);
            ids = prefill_input_;
        }
        if (prefill_token_upload_) {
            prefill_token_upload_->publish(ids, token_ids_.data());
            staged_ids = true;
        }
    }
#if defined(__HIPCC__)
    // The gather as the embedding norm's prologue (one launch) where the backend admits it.
    const auto fill_norm = [&](const auto& fill) {
        if constexpr (requires { backend_.try_fill_rms(fill, gain.data(), output.data(), rows); })
            return backend_.try_fill_rms(fill, gain.data(), output.data(), rows);
        else
            return false;
    };
    if (const auto* row_table = backend_.programs().captured_cohort_table()) {
        if (fill_norm(core::Bf16EmbeddingStepFill<std::remove_cvref_t<decltype(*row_table)>>{table.data(), row_table}))
            return;
        backend_.check(core::enqueue_hip_bf16_embedding_step<Model::hidden_width>(table.data(), row_table, output.data(),
                                                                          rows, stream_.get()));
    } else if (backend_.programs().window_capturing() || backend_.programs().cohort_capturing()) {
        auto* block = backend_.programs().window_capturing() ? backend_.programs().window_block() : backend_.programs().cohort_block();
        if (fill_norm(core::Bf16EmbeddingStepFill<std::remove_cvref_t<decltype(*block)>>{table.data(), block})) return;
        backend_.check(core::enqueue_hip_bf16_embedding_step<Model::hidden_width>(table.data(), block, output.data(),
                                                                          rows, stream_.get()));
    } else if (step) {
        if (rows == 1U && fill_norm(core::Bf16EmbeddingDeviceRowFill{table.data(), &step->token, Model::vocabulary}))
            return;
        core::enqueue_hip_bf16_embedding_device_row(table, Model::vocabulary, Model::hidden_width, &step->token,
                                                    output, stream_.get());
    } else if (staged_ids) {
        backend_.check(core::enqueue_hip_bf16_embedding_device_rows<Model::hidden_width>(
            table.data(), token_ids_.data(), output.data(), rows, stream_.get()));
    } else {
        Model::embed_hip(table, ids, output, stream_.get());
    }
    backend_.rms(output.data(), gain.data(), output.data(), rows);
#else
    if (backend_.programs().window_capturing()) {
        // A captured verify window reads its ids from the window block (row r = the window's id r).
        backend_.check(cuda::core::step_inputs::enqueue(backend_.programs().window_block(),
            cuda::core::step_inputs::Linear{{lane_anchor_.data(), lane_ids_.data(), lane_ids_.span().size()}},
            rows, stream_.get()));
        backend_.check(Model::embed_cuda(table.data(), gain.data(), lane_ids_.data(), output.data(), rows,
                                                    stream_.get()));
        return;
    }
    if (!step && !staged_ids) {
        // The caller's token span can be pageable.
        device::native::copy(token_ids_.data(), ids.data(), ids.size_bytes(), device::native::host_to_device, stream_.get());
    }
    backend_.check(Model::embed_cuda(table.data(), gain.data(),
        step ? &step->token : token_ids_.data(), output.data(), rows, stream_.get()));
#endif
}

template <class Binding>
void ResidentDecoder<Binding>::splice_rows(const session::EmbedSplice& splice, MutableRows embeddings) {
    if (backend_.programs().capture_descriptor()) throw std::logic_error("resident decoder: provided rows inside a step capture");
    const auto gain = Model::embed_norm(weights_);
    const auto total = splice.rows();
    if (!splice_staging_) splice_staging_.emplace(std::size_t{max_rows_} * Model::hidden_width);
    if (total > max_rows_ || embeddings.size() < total * Model::hidden_width)
        throw std::invalid_argument("resident decoder: provided rows exceed the chunk");
    std::size_t staged = 0;
    for (const auto& segment : splice.segments) {
        auto* device = splice_staging_->data() + staged * Model::hidden_width;
        device::native::copy(device, segment.data, std::size_t{segment.rows} * Model::hidden_width * sizeof(std::uint16_t),
                       device::native::host_to_device, stream_.get());
        session::enqueue_embed_splice(embeddings.data(), 1U, device, Model::hidden_width, splice.format, segment.run_row,
                                      segment.rows, stream_.get());
        auto* rows = embeddings.data() + std::size_t{segment.run_row} * Model::hidden_width;
        backend_.rms(rows, gain.data(), rows, segment.rows);
        staged += segment.rows;
    }
}

#if defined(__HIPCC__)
template <class Binding>
void ResidentDecoder<Binding>::project_head_rows(const float* input, unsigned rows, std::span<float> scores) {
    const HeadFamilySpan<decltype(stream_.get())> head_span(stream_.get());
    if (rows == 0U || scores.size() / kLogitPitch < rows)
        throw std::invalid_argument("resident decoder: head rows exceed the score rows");
    if (project_tensor_head(input, rows, scores, static_cast<unsigned>(kLogitPitch), true)) return;
    static_assert(kLogitPitch <= Model::vocabulary);
    if (weights_.compact_head_bound() && backend_.compact_weight_format() == ResidentCompactWeights::all && rows > 1U) {
        backend_.check(core::enqueue_resident_q8_softcap_head_rows(
            weights_.compact_head(), Model::output_vocabulary, static_cast<unsigned>(kLogitPitch), input, rows,
            scores.first(std::size_t{rows} * kLogitPitch), Model::logit_softcap, stream_.get(), backend_.lowbit_arithmetic()));
        rescore_head_scores(input, rows, scores.data(), static_cast<unsigned>(kLogitPitch));
        return;
    }
    if (rows > 1U) {
        const auto matrix = Model::unembed(weights_);
        const bool wide = resident_batched_head_enabled() &&
                          rows > kLegacyResidentScreenRows && rows <= exec::kCohortTableMaxRows;
        const unsigned batch = wide ? rows : core::gemv_rows::max_rows;
        backend_.check(core::enqueue_bf16_softcap_head_rows(
            rows, batch, {Model::hidden_width, Model::vocabulary, Model::output_vocabulary, Model::logit_softcap},
            static_cast<unsigned>(kLogitPitch), matrix, scores, stream_.get(),
            [&](unsigned first, unsigned launch, std::span<const DenseProjection> projections) {
                // The wide verify geometry keeps the tight-row reduction for each activation.
                return Model::dense_rows_hip(input + std::size_t{first} * Model::hidden_width, Model::hidden_width, launch,
                                             projections, stream_.get(), wide);
            }));
        note_resident_head(ResidentHeadPath::bf16, rows, resident_head_batches(rows, batch));
        return;
    }
    project_head(input, scores.first(Model::output_vocabulary), true);
}
#endif

#if !defined(__HIPCC__)
template <class Binding>
bool ResidentDecoder<Binding>::admit_banded_head_pick(unsigned rows, std::size_t scratch_bytes) const {
    return resident_head_band_pick_enabled() && head_policy().fixed_int8() &&
        head_policy().choose(rows) == ResidentHeadChoice::w8a8 &&
        tensor_weights_->head->outputs() == Model::output_vocabulary &&
        tensor_weights_->head->admit_band_pick(rows, scratch_bytes, tensor_weights_->workspaces->head);
}

template <class Binding>
bool ResidentDecoder<Binding>::try_pick_banded_head(const float* input, unsigned rows, std::span<float> scratch,
                                                    core::ResidentGreedy& greedy, bool readback) {
    if (!admit_banded_head_pick(rows, scratch.size_bytes())) return false;
    const auto& image = *tensor_weights_->head;
    auto& work = tensor_weights_->workspaces->head;
    const auto stream = stream_.get();
    {
        const HeadFamilySpan<decltype(stream_.get())> span(stream);
        backend_.check(image.project_band_pick(input, rows, scratch, work, stream, Model::logit_softcap));
    }
    namespace argmax = ::strix::cuda::core::head_argmax;
    auto* partial = reinterpret_cast<::strix::head_argmax::Pick*>(scratch.data());
    constexpr auto tiles = static_cast<unsigned>(lowprec::tensor_w8a8_band_pick_chunks(Model::output_vocabulary));
    greedy.enqueue_produced_rows(rows, [&](std::uint32_t* tokens) {
        const argmax::EmitIndexOrNone emit{tokens};
        return serve::resident_tail_overlap_enabled()
            ? argmax::pick_tile_partials<argmax::Launch::resident>(partial, rows, tiles, emit, stream)
            : argmax::pick_tile_partials(partial, rows, tiles, emit, stream);
    }, stream, readback);
    note_resident_head(ResidentHeadPath::row_weight_band_pick, rows, 1U, " activation=a8");
    return true;
}

template <class Binding>
void ResidentDecoder<Binding>::prepare_banded_head() {
    // Prime the scored BF16 route and the two tensor epilogues independently
    // of which projection the server's ordinary warm-up happens to exercise.
    constexpr auto tensor_rows = lowprec::kTensorW8A16MaxRows + 1U;
    constexpr auto pitch = static_cast<unsigned>(kLogitPitch);
    device::native::Buffer<float> inputs(std::size_t{tensor_rows} * Model::hidden_width);
    device::native::Buffer<float> scores(std::size_t{tensor_rows} * pitch);
    device::native::clear(inputs.data(), inputs.span().size_bytes(), stream_.get());
    reserve_staged_logits(Model::output_vocabulary);
    backend_.check(Model::logits_cuda(Model::unembed(weights_).data(), inputs.data(), scores.data(), 1U, stream_.get()));
    (void)project_tensor_head(inputs.data(), tensor_rows, scores.span(), pitch, false, false);
    (void)project_tensor_head(inputs.data(), tensor_rows, scores.span(), pitch, true, false);
    if (admit_banded_head_pick(tensor_rows, scores.span().size_bytes()))
        backend_.check(tensor_weights_->head->project_band_pick(inputs.data(), tensor_rows, scores.span(),
            tensor_weights_->workspaces->head, stream_.get(), Model::logit_softcap));
    device::native::synchronize(stream_.get());
}

template <class Binding>
void ResidentDecoder<Binding>::project_cuda_cohort_scores(const float* input, unsigned rows, std::span<float> logits,
                                                         bool tensor_batch) {
    const HeadFamilySpan<decltype(stream_.get())> head_span(stream_.get());
    if (try_project_batched_head(input, rows, logits)) return;
    const bool packed_head = tensor_head_preferred(rows);
    if (packed_head && (head_policy().fixed_int8() || tensor_batch || tensor_head_w8a8(rows) ||
                        lowprec::resident_projection::reuse_row_weights()) &&
        project_tensor_head(input, rows, logits, static_cast<unsigned>(kLogitPitch), true)) return;
    static const bool batch_bf16_head = env_flag_default_off("STRIX_CUDA_COHORT_HEAD_ROWS");
    // A non-tile-aligned vocabulary uses the same FP32 reduction in the
    // single-row dispatcher and the pitched rows launch.
    if (batch_bf16_head && Model::output_vocabulary % core::rows::kTileOut != 0U &&
        rows > 1U && !packed_head &&
        !(weights_.compact_head_bound() && backend_.lowbit_chunk())) {
        const auto matrix = Model::unembed(weights_);
        backend_.check(cuda_core::dense_bf16_fp32_softcap_rows(matrix.data(), input, logits.data(),
            Model::hidden_width, Model::output_vocabulary, rows, static_cast<unsigned>(kLogitPitch), Model::logit_softcap, stream_.get()));
        note_resident_head(ResidentHeadPath::bf16, rows, 1U);
        return;
    }
    for (unsigned row = 0; row < rows; ++row)
        project_head(input + std::size_t{row} * Model::hidden_width,
                     logits.subspan(::strix::head::logit_row_offset(row, kLogitPitch), Model::output_vocabulary), true, 1U, rows);
    note_resident_head(ResidentHeadPath::per_row, rows, rows);
}
#endif

#if !defined(__HIPCC__)
template <class Binding>
void ResidentDecoder<Binding>::project_resident_verify_head(const float* input, unsigned rows, std::span<float> scores) {
    const HeadFamilySpan<decltype(stream_.get())> head_span(stream_.get());
    if (try_project_batched_head(input, rows, scores)) return;
    static const bool batch = envcfg::flag("STRIX_RESIDENT_VERIFY_HEAD_ROWS", false, EnvFlagMatch::exact);
    if (tensor_head_preferred(rows) && (head_policy().fixed_int8() || decode_step_.head || batch ||
                                       tensor_head_w8a8(rows) || lowprec::resident_projection::reuse_row_weights()) &&
        project_tensor_head(input, rows, scores, static_cast<unsigned>(kLogitPitch), true)) return;
    if (batch) {
        if (!(weights_.compact_head_bound() && backend_.lowbit_chunk())) {
            // The live vocabulary refuses MMA3 and the single-row head
            // already uses the FP32 dot. Every valid output keeps that order.
            static_assert(Model::output_vocabulary % 16U != 0U && kLogitPitch <= Model::vocabulary);
            static_assert(exec::kResidentDraftVerifyRows <= 8U);
            const auto matrix = Model::unembed(weights_);
            backend_.check(cuda_core::dense_bf16_fp32_softcap_rows(matrix.data(), input, scores.data(),
                Model::hidden_width, static_cast<unsigned>(kLogitPitch), rows, static_cast<unsigned>(kLogitPitch), Model::logit_softcap,
                stream_.get()));
            return;
        }
    }
    for (unsigned row = 0U; row < rows; ++row)
        project_head(input + std::size_t{row} * Model::hidden_width,
                     scores.subspan(row * kLogitPitch, Model::output_vocabulary), true, 1U, rows);
}
#endif

template <class Binding>
void ResidentDecoder<Binding>::project_head(const float* input, std::span<float> row_scores, bool softcap,
                                            unsigned rows, unsigned score_rows) {
    const HeadFamilySpan<decltype(stream_.get())> head_span(stream_.get());
    const auto stream = stream_.get();
    if (rows == 0U || (softcap && rows != 1U) || row_scores.size() / Model::output_vocabulary < rows)
        throw std::invalid_argument("invalid head projection rows");
    // A wide score pass can fall back to individual launches. Keep its original score height for the short override.
    const bool allow_short_w8a8 = score_rows == 0U || head_policy().short_w8a8(score_rows);
    if (project_tensor_head(input, rows, row_scores, Model::output_vocabulary, softcap, true, allow_short_w8a8)) return;
    if (weights_.compact_head_bound() && backend_.compact_weight_format() == ResidentCompactWeights::all) {
        const auto& head = weights_.compact_head();
        if (softcap) {
            backend_.check(core::enqueue_resident_q8_softcap_head(head, Model::output_vocabulary, input, 1U,
                                                                 row_scores, Model::logit_softcap, stream, backend_.lowbit_arithmetic()));
#if defined(__HIPCC__)
            rescore_head_scores(input, 1U, row_scores.data(), Model::output_vocabulary);
#endif
        } else
            backend_.check(core::enqueue_resident_q8_rows(head, Model::output_vocabulary, input, rows,
                                                         row_scores.data(), stream
#if !defined(__HIPCC__)
                                                         , nullptr
#endif
                                                         , backend_.lowbit_arithmetic()));
        return;
    }
    const auto matrix = Model::unembed(weights_);
    if (!softcap) {
        const std::array project{core::Bf16RowProjection{matrix.data(), Model::output_vocabulary, row_scores.data()}};
#if defined(__HIPCC__)
        backend_.check(Model::dense_rows_hip(input, Model::hidden_width, rows, project, stream));
#else
        backend_.check(Model::dense_rows_cuda(input, Model::hidden_width, rows, project, stream));
#endif
        return;
    }
#if defined(__HIPCC__)
    backend_.check(Model::head_hip(input, 1U, matrix, row_scores, stream));
#else
    backend_.check(Model::logits_cuda(matrix.data(), input, row_scores.data(), 1U, stream));
    note_resident_head(ResidentHeadPath::bf16, 1U, 1U);
#endif
}

template <class Binding>
quality::scl::Top2 ResidentDecoder<Binding>::append_top2(std::span<const unsigned> ids, ResidentAppendKind kind,
        const quality::scl::Params& policy, std::span<float> scores) try {
    if (!policy.on || ids.empty() || scores.size() != Model::output_vocabulary)
        throw std::invalid_argument("resident decoder: top2 requires active SCL, inputs and one score row");
    quality::scl::validate(policy);
    // As decode_slots: a pending async advance (or preview) owns the stream and
    // the step graph. Drop it before a top2 step changes either.
    discard_decode_advance();
    auto& state = slots_.front()->state();
    Top2Read read{policy, scores};
    if (!greedy_top2_) greedy_top2_.emplace(Model::output_vocabulary);
    greedy_top2_->begin_read();
    if (kind == ResidentAppendKind::prefill) {
        backend_.programs().abandon_step_capture();
        (void)append_prefill(state, ids, true, {}, &read);
    } else {
        validate_inputs(state, ids, {});
        (void)append(state, ids, true, {}, kind, {}, nullptr, true, {}, &read);
    }
    return read.top;
} catch (...) {
    backend_.programs().abandon_capture();
    throw;
}

template <class Binding>
unsigned ResidentDecoder<Binding>::append(AppendState& state, std::span<const unsigned> ids, bool pick_next,
                              std::span<float> host_logits, ResidentAppendKind kind,
                              std::span<unsigned> verify_top, const session::EmbedSplice* splice,
                              bool scores_read, std::span<float> gate_head_scores, Top2Read* top2) {
    static_assert(std::is_same_v<unsigned, std::uint32_t>);
    const auto rows = static_cast<unsigned>(ids.size());
    const bool prefill = kind == ResidentAppendKind::prefill;
    auto prefill_scope = backend_.programs().prefill_pass(rows, 1U, Model::model_id, prefill);
    const bool live_positions = prefill && layout_.paged() && !splice &&
        rows > 1U && rows <= kResidentPrefillGraphMaxRows && resident_prefill_live_positions();
    const auto elements = ids.size() * Model::hidden_width;
    const auto embeddings = embeddings_.span().first(elements);
    reserve_staged_logits(host_logits.size());
    settle_pending_scores(pick_next && verify_top.size() <= 1U);
    const auto context = kind == ResidentAppendKind::verify ? 0U : state.committed() + rows;
    select_lowbit_arithmetic(kind, context, {.live_lanes = 1U, .physical_rows = rows});
    const bool multi_pick = verify_top.size() > 1U;
    const auto head_rows = !verify_top.empty() ? static_cast<unsigned>(verify_top.size()) :
        (pick_next ? 1U : static_cast<unsigned>(host_logits.size() / Model::output_vocabulary));
    if (multi_pick && !verify_greedy_) {
        if (!verify_logits_) verify_logits_.emplace(std::size_t{max_verify_rows()} * kLogitPitch);
        verify_greedy_.emplace(max_verify_rows(), Model::output_vocabulary);
    }
    auto& greedy = multi_pick ? *verify_greedy_ : greedy_;
    auto token = head_argmax::kNone;
    // The one-row decode step of the single session replays from a device step descriptor; its DSpark tap store
    // takes the row from the descriptor too (store_draft_tap), so a drafting run's plain step is the same graph.
    // The other slots bind slot-dependent addresses, so they stay eager.
    const bool decode_step = kind == ResidentAppendKind::decode && rows == 1U && &state == slots_.front()->active_state();
    // A calibrated decode uses its admitted head for both single and lanes picks.
    const bool lowbit = backend_.lowbit_applies(kind, rows);
    const bool matching_screen = screen_matches(kind, rows);
    // A captured step graph replays its bound head. A change of head drops the graph for recapture.
#if defined(__HIPCC__)
    bool need_scores = top2 || !host_logits.empty() || (tensor_head_preferred(head_rows) && scores_read);
    // Level 2 keeps the full single-row head for announced score reads and screens unread verify windows in lanes.
    need_scores = need_scores || (verify_lanes_pick_ && scores_read);
    const bool lanes_screened = resident_screened_rows(
        matching_screen && verify_lanes_pick_ && pick_next && multi_pick && head_policy().screen_matches(head_rows),
        need_scores, static_cast<unsigned>(verify_top.size()), verify_screen_lanes());
#else
    // A CUDA verify window whose scores nobody reads (no host rows, no announced read) picks every row through the
    // lanes form of the EXACT screened head (cuda/core/head_screened.cuh: lane l is the R=1 head of its row, the
    // incumbent full-head token and status): the plane is read once for the window instead of the full BF16 head
    // once per row. Under the screened-head lever only, like the one-row pick.
    const bool need_scores = top2 || !host_logits.empty() ||
        (scores_read && (tensor_head_preferred(head_rows) || kind == ResidentAppendKind::verify));
    const bool lanes_screened = resident_screened_rows(
        matching_screen && pick_next && multi_pick && screen_ && head_.reason == HeadReason::lever &&
            head_policy().screen_matches(head_rows),
        need_scores || scores_read, head_rows, screen_ ? screen_->max_lanes() : 0U);
#endif
    const bool screened = resident_screened_pick(matching_screen && screen_ && head_policy().screen_matches(head_rows),
                                                 pick_next, multi_pick, need_scores);
    const unsigned slot0 = 0U;
    const bool device_only = decode_step && pick_next && verify_top.empty() && host_logits.empty() && !scores_read && !top2 &&
        backend_.programs().step_graphs() && !backend_.programs().pair_graphs() &&
        reserve_decode_advance(std::span<const unsigned>(&slot0, 1U), !lowbit);
    if (decode_step && (screened != screened_graph_ || device_only != device_picks_graph_ ||
                        (top2 != nullptr) != top2_graph_)) {
        backend_.programs().abandon_step_capture();
        screened_graph_ = screened;
        device_picks_graph_ = device_only;
        top2_graph_ = top2 != nullptr;
    }
    // The verify program binds its head form. A HIP window can export raw
    // scores after replay, so the graph never binds the resizable host buffer.
    std::optional<WindowProgram> window;
    if (kind == ResidentAppendKind::verify && rows > 1U && !verify_top.empty() && window_programs() &&
#if defined(__HIPCC__)
        rows <= taped_window_program_limit(state)
#else
        host_logits.empty() && !scores_read && multi_pick && !lowbit && rows <= taped_window_program_limit(state)
#endif
    ) {
        window = window_program(state, ids, static_cast<unsigned>(verify_top.size()), lanes_screened, screened);
    }
    struct ClearWindow {
        Programs& programs;
        ~ClearWindow() { programs.set_window_program(nullptr); }
    } clear_window{backend_.programs()};
    backend_.programs().set_window_program(window ? &*window : nullptr);
    std::optional<typename Programs::Advance> advance;
    if (device_only) {
        advance.emplace([this] {
            auto* descriptor = backend_.programs().step_replay_descriptor();
            if (backend_.programs().step_replayed() && descriptor) {
                submit_decode_advance({greedy_.device_picks(false), nullptr, nullptr, descriptor, Model::output_vocabulary},
                                      [this] { backend_.programs().replay_device_step(); });
            } else {
                queue_decode_reply(DecodeAdvance::current);
            }
            return true;
        });
        backend_.programs().set_step_advance(&*advance);
    }
    struct ClearAdvance {
        Programs& programs;
        ~ClearAdvance() { programs.set_step_advance(nullptr); }
    } clear_advance{backend_.programs()};
    try {
        backend_.programs().set_step_token(decode_step ? std::optional<unsigned>{ids.front()} : std::nullopt);
        Forward forward(backend_, state, workspace(&state));
        forward.set_visits(visit_first_, visit_last_);
        forward.append({state.committed(), rows}, embeddings, hidden_.span().first(elements),
            [&](session::KvAppendChunk, ConstRows hidden) {
                if (!pick_next && host_logits.empty()) return;
                const auto tail = hidden.last(std::size_t{head_rows} * Model::hidden_width);
                if (!gate_head_scores.empty() &&
                    (((head_policy().fixed_int8() || tensor_head_w8a8(head_rows)) && project_tensor_head(tail.data(), head_rows, gate_head_scores,
                                                                    static_cast<unsigned>(kLogitPitch), true)) ||
                     (padded_mma_head(head_rows) && try_project_batched_head(tail.data(), head_rows, gate_head_scores)))) {
                    for (std::size_t row = 0U; row < head_rows; ++row)
                        device::native::copy(staged_logits_.get() + row * Model::output_vocabulary,
                            gate_head_scores.data() + row * kLogitPitch, Model::output_vocabulary * sizeof(float),
                            device::native::device_to_host, stream_.get());
                    return;
                }
                const auto scores = multi_pick ? verify_logits_->span() : logits_.span();
                // Batch scored verify windows on the single-row arithmetic. A single pick stays in the loop below.
                bool rows_head = false;
#if defined(__HIPCC__)
                if (eager_head_ && !prefill && pick_next && !scores_read && !need_scores) {
                    if (device_only || ((window || backend_.programs().step_graphs()) && !backend_.programs().pair_graphs()))
                        throw std::logic_error("external head cannot replay a local program");
                    greedy.enqueue_produced_rows(head_rows, [&](HipGreedyRowsReply* replies) {
                        eager_head_(tail.data(), head_rows, replies, stream_.get());
                    });
                    return;
                }
                if (lanes_screened) {
                    greedy.enqueue_produced_rows(static_cast<unsigned>(head_rows), [&](HipGreedyRowsReply* replies) {
                        return screen_->enqueue_lanes(tail.data(), static_cast<unsigned>(head_rows), Model::hidden_width,
                                                      replies, stream_.get(), resident_batched_head_enabled());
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
                            static_cast<unsigned>(head_rows), Model::hidden_width);
                    }, stream_.get());
                    return;
                }
#endif
                if (multi_pick && !rows_head) {
                    rows_head = try_project_batched_head(tail.data(), head_rows, scores) ||
                        project_tensor_head(tail.data(), head_rows, scores, static_cast<unsigned>(kLogitPitch), true);
                }
                for (std::size_t row = 0; row < head_rows; ++row) {
                    const auto* input = tail.data() + row * Model::hidden_width;
                    if (screened) {
#if defined(__HIPCC__)
                        greedy.enqueue_produced([&](HipGreedyRowsReply* reply) {
                            backend_.check(screen_->enqueue(input, reply, stream_.get()));
                        }, !device_only);
#else
                        greedy.enqueue_produced([&](std::uint32_t* device_token) {
                            return screen_->enqueue(input,
                                ::strix::cuda::core::head_argmax::EmitIndexOrNone{device_token}, stream_.get());
                        }, stream_.get(), !device_only);
#endif
                        continue;
                    }
                    const auto row_scores = scores.subspan(
                        ::strix::head::logit_row_offset(multi_pick ? static_cast<unsigned>(row) : 0U, kLogitPitch), Model::output_vocabulary);
                    if (!rows_head) project_head(input, row_scores, true, 1U, head_rows);
                    if (top2) greedy_top2_->enqueue(row_scores, stream_.get());
                    else if (pick_next && !multi_pick) greedy.enqueue(row_scores, stream_.get(), !device_only);
                    if (!decode_step && !window && !host_logits.empty())
                        device::native::copy(staged_logits_.get() + row * Model::output_vocabulary, row_scores.data(),
                                       row_scores.size_bytes(), device::native::device_to_host, stream_.get());
                }
                if (multi_pick) {
                    const auto picked = static_cast<unsigned>(head_rows);
                    greedy.enqueue_rows(scores.first(::strix::head::logit_rows_elements(picked, Model::output_vocabulary, kLogitPitch)), picked,
                                        kLogitPitch, stream_.get());
                }
            },
            [&] {
                if (!pick_next) return;
                if (top2) {
                    // This validation runs after the stream fence, before the
                    // append commits. Replay writes the same mapped reply.
                    const auto pick = greedy_top2_->read();
                    token = checked_pick(pick.first);
                    top2->top = {token, pick.second, pick.z1, pick.z2};
                    if (quality::scl::decide(top2->top, top2->policy) != quality::scl::Level::keep)
                        read_score_row(logits_.data(), top2->scores);
                    return;
                }
                // A replayed window program re-ran the captured picks and their pinned reply copy.
                if (backend_.programs().window_replayed()) greedy.replayed(static_cast<unsigned>(verify_top.size()));
                if (decode_step && backend_.programs().step_replayed()) greedy.replayed(1U);
                if (device_only) token = async_decode_.current_tokens().front();
                else if (verify_top.empty()) token = checked_token(greedy, 0U);
                else for (std::size_t row = 0; row < verify_top.size(); ++row)
                    verify_top[row] = checked_token(greedy, row);
            }, [&] {
                const auto position = live_positions ? std::optional{state.committed()} : std::nullopt;
                embed(ids, embeddings, rows, kind, 0U, position);
                if (splice && !splice->empty()) splice_rows(*splice, embeddings);
            }, [&] {
                // The optional host reply buffer can grow between calls.
                if (host_logits.empty() || (!window && !decode_step)) return;
                const auto scores = multi_pick ? verify_logits_->span() : logits_.span();
                const auto score_rows = host_logits.size() / Model::output_vocabulary;
                for (std::size_t row = 0; row < score_rows; ++row) {
                    const auto offset = ::strix::head::logit_row_offset(static_cast<unsigned>(row), kLogitPitch);
                    device::native::copy(staged_logits_.get() + row * Model::output_vocabulary, scores.data() + offset,
                                   std::size_t{Model::output_vocabulary} * sizeof(float),
                                   device::native::device_to_host, stream_.get());
                }
            }, !verify_top.empty(), [&](const auto& work) {
                if (!prefill || (splice && !splice->empty())) {
                    work();
                    return;
                }
                const AppendGroup group{&state, {state.committed(), rows}};
                const auto* positions = live_positions ? token_ids_.data() + rows : nullptr;
                run_prefill_body(std::span(&group, 1U), rows, false, positions, work);
            });
    } catch (...) {
        backend_.programs().abandon_capture();
        state.drain_or_poison([&] { device::native::synchronize(stream_.get()); });
        throw;
    }
    if (!host_logits.empty()) std::copy_n(staged_logits_.get(), host_logits.size(), host_logits.data());
    if (screened) {
        // The screened pick skipped the score row; a later score read recomputes it from this head input.
        if (!async_decode_.pending()) pending_scores_ = {hidden_.data() + elements - Model::hidden_width, 1U, logits_.data()};
#if !defined(__HIPCC__)
        note_resident_head(ResidentHeadPath::screened, 1U, 1U);
#endif
        note_screened_pick();
    }
#if defined(__HIPCC__)
    if (lanes_screened) ++lanes_picks_;
    if (has_w6_head() && (screened || lanes_screened))
        note_resident_head(ResidentHeadPath::screened, screened ? 1U : static_cast<unsigned>(verify_top.size()), 1U);
#else
    if (lanes_screened)
        note_resident_head(ResidentHeadPath::screened, head_rows, 1U);
#endif
    return token;
}

template <class Binding>
void ResidentDecoder<Binding>::move_visit_state(unsigned visit, std::byte* host, std::size_t bytes, bool save, bool live_ring_only) {
    if (layout_.paged() && !live_ring_only) throw std::invalid_argument("paged KV transfers only live state");
    const auto entry = Model::schedule().at(visit);
    const auto regions = session::visit_state_regions(layout_, entry, committed(), live_ring_only);
    auto& slot = *slots_.front();
    const auto planes = slot.planes();
    const auto kv = slot.state().visit(entry).kv;
    const auto history = slot.history();
    std::size_t at = 0;
    const auto move = [&](std::span<std::byte> region) {
        const auto n = region.size();
        if (n > bytes - at) throw std::invalid_argument("resident decoder: visit state buffer too small");
        if (save) device::native::copy(host + at, region.data(), n, device::native::device_to_host, stream_.get());
        else device::native::copy(region.data(), host + at, n, device::native::host_to_device, stream_.get());
        at += n;
    };
    for (const auto& region : regions) {
        if (region.plane == session::VisitStatePlane::history) {
            move(std::as_writable_bytes(history.subspan(region.offset, region.elements)));
            continue;
        }
        const bool value = region.plane == session::VisitStatePlane::values;
        if (kv.host_pages) {
            const auto& layout = layout_.visit(entry);
            const auto words = layout.kv_row_words();
            const auto start = static_cast<unsigned>((region.offset - layout.kv_offset) / words);
            session::visit_page_regions(kv.host_pages, start, region.elements / words, value,
                                         words * sizeof(std::uint16_t), move);
        } else {
            const auto plane = value ? planes.values : planes.keys;
            move(std::as_writable_bytes(plane.subspan(region.offset, region.elements)));
        }
    }
    if (at != bytes) throw std::invalid_argument("resident decoder: visit state bytes differ from the layout");
    device::native::synchronize(stream_.get());
}

template <class Binding>
void ResidentDecoder<Binding>::move_visit_rows(unsigned visit, std::uint64_t p0, std::uint64_t p1, std::byte* host,
                                               std::size_t bytes, bool save) {
    const auto entry = Model::schedule().at(visit);
    const auto regions = session::visit_state_row_regions(layout_, entry, p0, p1);
    auto& slot = *slots_.front();
    const auto planes = slot.planes();
    const auto kv = slot.state().visit(entry).kv;
    const auto history = slot.history();
    std::size_t at = 0;
    const auto move = [&](std::span<std::byte> region) {
        const auto n = region.size();
        if (n > bytes - at) throw std::invalid_argument("resident decoder: visit row buffer too small");
        if (save) device::native::copy(host + at, region.data(), n, device::native::device_to_host, stream_.get());
        else device::native::copy(region.data(), host + at, n, device::native::host_to_device, stream_.get());
        at += n;
    };
    for (const auto& region : regions) {
        if (region.plane == session::VisitStatePlane::history) {
            move(std::as_writable_bytes(history.subspan(region.offset, region.elements)));
            continue;
        }
        const bool value = region.plane == session::VisitStatePlane::values;
        if (kv.host_pages) {
            const auto& layout = layout_.visit(entry);
            const auto words = layout.kv_row_words();
            const auto start = static_cast<unsigned>((region.offset - layout.kv_offset) / words);
            session::visit_page_regions(kv.host_pages, start, region.elements / words, value,
                                         words * sizeof(std::uint16_t), move);
        } else {
            const auto plane = value ? planes.values : planes.keys;
            move(std::as_writable_bytes(plane.subspan(region.offset, region.elements)));
        }
    }
    if (at != bytes) throw std::invalid_argument("resident decoder: visit row bytes differ from the layout");
    device::native::synchronize(stream_.get());
}

template <class Binding>
void ResidentDecoder<Binding>::mixed_pass(std::span<const ::strix::session::SlotRows> lanes, std::span<const std::uint32_t> ids,
                std::span<std::uint32_t> top, [[maybe_unused]] bool reads_scores,
                std::span<const std::span<const std::uint32_t>> stops, std::span<std::uint32_t> keep,
                std::span<float> retained_scores, bool whole_round,
                std::span<std::uint32_t> usable, std::span<std::uint32_t> accepted) {
    const bool resident = !usable.empty();
    const bool resident_sampled = resident && reads_scores && keep.empty();
    const auto rows = static_cast<unsigned>(ids.size());
    static const bool trace_pass = envcfg::flag("STRIX_SERVE_STEP_TRACE", false);
    using Clock = std::chrono::steady_clock;
    const auto stamp = [] { return trace_pass ? Clock::now() : Clock::time_point{}; };
    const auto ms = [](auto duration) {
        return std::chrono::duration<double, std::milli>(duration).count();
    };
    unsigned tap_rows = 0U;
    if (cohort_tap_rows_ != 0U && (trace_pass || cheap_mixed_verify_)) {
        for (const auto& lane : lanes) {
            const auto capacity = static_cast<unsigned>(group_draft_taps(lane.slot).size() / TapPlan::width);
            const auto& lane_state = slots_.at(lane.slot)->state();
            const auto first = lane_state.committed() + (stage_lag_ ? lane_state.staged_rows() : 0U);
            tap_rows += mixed_verify_tap_rows(first, lane.rows, capacity);
        }
    }
    if (mixed_preview_ && mixed_preview_->pending()) {
        const auto start = stamp();
        if (resident && whole_round && !stage_lag_ && !chained_speculative_round_enabled() &&
            consume_mixed_preview(lanes, ids, top, stops, keep, usable, accepted)) {
            const auto width = mixed_preview_->physical_rows();
            ++mixed_slot_work_.passes;
            ++mixed_slot_work_.replays;
            mixed_slot_work_.physical_rows += width;
            mixed_slot_work_.max_pass_rows = width;
            mixed_slot_work_.d2h_bytes += (1U + ids.size() + 2U * lanes.size()) * sizeof(unsigned);
            ++mixed_passes_;
            if (trace_pass)
                std::fprintf(stderr,
                    "mixed-verify-pass round=%llu pass=%u lanes=%zu candidate=%u logical_rows=%u physical_rows=%u "
                    "tap_rows=%u prepared=1 reply_wait_ms=%.3f\n",
                    static_cast<unsigned long long>(mixed_calls_), mixed_slot_work_.passes, lanes.size(),
                    unsigned{cheap_mixed_verify_}, rows, width, tap_rows, ms(stamp() - start));
            return;
        }
        discard_mixed_preview();
    }
    bool prefix = false;
    if (!keep.empty() || resident_sampled) {
        if (!mixed_greedy_prefix_) mixed_greedy_prefix_.emplace();
        prefix = mixed_greedy_prefix_->prepare(lanes, ids, stops);
    }
    staged_groups_.clear();
    groups_.clear();
    std::size_t at = 0;
    bool includes_slot0 = false;
    for (const auto& lane : lanes) {
        auto& state = slots_.at(lane.slot)->state();
        // A lagged window starts at its head's full-acceptance frontier (the ring checks the head and the plan).
        const auto first = state.committed() + (stage_lag_ ? state.staged_rows() : 0U);
        if (stage_lag_) {
            if (state.poisoned()) throw std::runtime_error("resident decoder: device session is invalid");
            if (!layout_.admits_sequence(first, lane.rows))
                throw std::invalid_argument("resident decoder: input tokens exceed the session context");
            if (std::ranges::any_of(ids.subspan(at, lane.rows), [](unsigned id) { return id >= Model::vocabulary; }))
                throw std::out_of_range("token id exceeds the resident vocabulary");
        } else {
            validate_inputs(state, ids.subspan(at, lane.rows), {});
        }
        at += lane.rows;
        const ::strix::session::KvAppendChunk chunk{first, lane.rows};
        stage_cohort_group(lane.slot, state, chunk);
        groups_.push_back({&state, chunk, std::ranges::find(prompt_window_slots_, lane.slot) != prompt_window_slots_.end()});
        includes_slot0 = includes_slot0 || lane.slot == 0U;
    }
    if (includes_slot0 && cohort_tap_rows_ == 0U && !draft_taps_.span().empty()) slot0_taps_stale_ = true;
    const auto embeddings = embeddings_.span().first(std::size_t{rows} * Model::hidden_width);
    const auto hidden = hidden_.span().first(embeddings.size());
    const auto score_storage = retained_scores.empty() ? logits_.span() : retained_scores;
    const auto logits = score_storage.first(std::size_t{rows} * kLogitPitch);
    const auto requested_wide_bucket = resident && !resident_sampled && whole_round && !stage_lag_
        ? wide_verify_plan().lane_bucket(static_cast<unsigned>(lanes.size())) : 0U;
    auto wide_bucket = requested_wide_bucket;
    const char* wide_fallback = "eager:round-setup";
    if (wide_bucket != 0U && (!prefix || dense_policy_.graph_width(rows, wide_bucket) != wide_bucket)) {
        decline_wide_verify(!prefix ? "prefix metadata unavailable" : "padding crosses the selected dense regime");
        wide_fallback = !prefix ? "eager:prefix-metadata" : "eager:dense-regime";
        wide_bucket = 0U;
    }
    // Recheck the granted rows and the head band before submitting the padded
    // graph. A resident reservation can shrink the structural grant.
    if (wide_bucket != 0U && serve::FixedSpecRound::shape_guard()) {
        shape_lanes_.clear();
        for (const auto& lane : lanes)
            shape_lanes_.push_back({lane.slot, lane.rows == 0U ? 0U : lane.rows - 1U, true});
        serve::FixedRoundLimits limits;  // named fields (the CUDA host compiler rejects these designated initialisers)
        limits.plan_rows = wide_verify_plan().rows;
        limits.verify_budget = (std::numeric_limits<std::uint32_t>::max)();
        limits.physical_rows = max_mixed_rows();
        limits.resident_drafts = resident;
        limits.full_depth = true;
        const auto shape = serve::FixedSpecRound::capture(shape_lanes_, limits);
        if (!shape.valid() || shape.rows != wide_bucket) {
            wide_fallback = "narrow:fixed-shape";
            wide_bucket = 0U;
        } else if (!head_policy().same_nonempty_route(rows, wide_bucket)) {
            wide_fallback = "narrow:head-regime";
            wide_bucket = 0U;
        }
    }
#if defined(__HIPCC__)
    const auto width_kind = ResidentAppendKind::verify;
#else
    const auto width_kind = rows <= kMaxVerifyRows || wide_bucket != 0U
        ? ResidentAppendKind::verify : ResidentAppendKind::decode;
#endif
    const auto kind = dense_policy_.arithmetic.mixed_kind(width_kind);
    pass_ids_.assign(ids.begin(), ids.end());
#if defined(__HIPCC__)
    const bool lanes_screened = Model::served_pass_screened(served_lanes_pick_ && head_policy().screen_matches(rows), reads_scores,
        !screen_matches(ResidentAppendKind::decode, rows), rows, rows, screen_ ? screen_->max_lanes() : 0U);
#else
    const bool lanes_screened = resident_screened_rows(
        mixed_screened_head_enabled() && screen_ && head_.reason == HeadReason::lever &&
            !(weights_.compact_head_bound() && backend_.lowbit_chunk()) && head_policy().screen_matches(rows) &&
            !(resident_batched_head_enabled() && head_policy().prefers_batched_bf16(rows)),
        reads_scores, rows, screen_ ? screen_->max_lanes() : 0U);
#endif
    const auto width = wide_bucket != 0U ? wide_bucket
        : dense_policy_.graph_width(rows, mixed_program_width(lanes, rows, kind, resident));
    const auto calibration = ResidentLowBitShape::mixed_pass(lanes, rows, width);
    select_lowbit_cohort(groups_, calibration);
    const auto bucket = calibration.physical_rows;
    const auto cohort_width = width == 0U ? rows : 0U;
    auto* graphs = width == 0U ? nullptr : &backend_.programs().mixed_graphs(mixed_verify_rows_);
    const auto captures_before = graphs ? graphs->instantiations() : 0U;
    bool graphed = false;
    // STRIX_SPEC_LAGGED_COMMIT: a lagged round N+1 whose window rows came from the drafter's reconciled input ring
    // (lagged_ring_inputs) runs as a resident speculative round seeded from that ring; any other lagged round
    // verifies its tokens as given (the synchronous form, no draft).
    const bool lag_ring = stage_lag_ && lag_ring_round_;
    auto* draft = (!stage_lag_ || lag_ring) && whole_round && prefix &&
        (!reads_scores || resident_sampled || requested_wide_bucket != 0U) ? speculative_round_draft_ : nullptr;
    ResidentRoundInputs sampled_inputs{};
    std::uint64_t draft_key = 0U;
    bool repair_tapes = false;
    const bool admits_draft = draft && !speculative_round_allocation_failed_ && admits_speculative_round();
#if defined(__HIPCC__)
    const bool full_step = hip_full_step_graph_enabled() && whole_round && !speculative_round_allocation_failed_ &&
        bucket <= exec::kCohortTableMaxRows && admits_speculative_target_graph();
    // Served blocks can arrive with proposals already resolved by the host.
    // The target, head and prefix still form a complete replay in that case.
    const bool host_fed_full_step = full_step && !resident && width != 0U &&
        !host_fed_full_step_allocation_failed_;
#else
    constexpr bool host_fed_full_step = false;
#endif
    bool speculative_ready = false;
    speculative_round_slot_free_ = false;
    bool round_foreground = false;
    bool optional_host_setup = false;
    if (admits_draft || host_fed_full_step) {
        const bool chain_candidate = admits_draft && resident && !resident_sampled && chained_speculative_round_enabled();
        try {
            if (chain_candidate && !speculative_round_graph_ && bucket <= exec::kCohortTableMaxRows)
                speculative_round_graph_.emplace(stream_.get(), std::min(max_mixed_rows(), exec::kCohortTableMaxRows),
                                                 true);
            if (admits_draft && resident_sampled) {
                if (bucket <= exec::kCohortTableMaxRows) {
                    if (!sampled_input_reply_) sampled_input_reply_.emplace(exec::kCohortTableMaxRows);
                    sampled_inputs = draft->enqueue_sampled_inputs();
                    draft_key = reinterpret_cast<std::uintptr_t>(sampled_inputs.picks);
                }
            } else if (admits_draft) {
                using Phase = SpeculativeRoundGraph::Phase;
                if (chain_candidate && speculative_round_graph_)
                    speculative_round_graph_->mark_phase(Phase::foreground_begin);
                draft_key = lag_ring
                    ? draft->prepare_from_draft_ring(lanes, lag_ring_starts_, resident)
                    : draft->prepare(lanes, ids, resident, wide_bucket / WideVerifyPlan::lane_rows);
                if (wide_bucket != 0U && draft_key != 0U)
                    round_foreground = !draft->resident_inputs().reuses_prepared;
                if (chain_candidate && speculative_round_graph_)
                    speculative_round_graph_->mark_phase(Phase::foreground_end);
            }
            if ((draft_key != 0U || host_fed_full_step) && bucket <= exec::kCohortTableMaxRows) {
                optional_host_setup = draft_key == 0U;
                if (!speculative_round_graph_) {
                    // Sized from the configuration: an admitted wide plan needs the
                    // chained reply even when this first round is plain.
                    const auto storage = RoundReplyStorage::resolve(live_cohort_tiles_.chained_spec_round,
                        configured_wide_verify(), false, decode_step_.async_output(decode_advance_enabled()));
                    speculative_round_graph_.emplace(stream_.get(), std::min(max_mixed_rows(), exec::kCohortTableMaxRows),
                                                     storage.chained, storage.native);
                }
                if (speculative_round_graph_->native_reply()) greedy_.reserve_device_only();
                // A chained round whose successor binds no slot stages its history views per launch (one program
                // per lane count, strix/serve/round_chain.hpp); every other round keeps its incumbent repair.
                speculative_round_slot_free_ = draft_key != 0U && wide_bucket == 0U && !resident_sampled &&
                    draft->stages_slot_free_round();
                if (draft_key != 0U && !resident_sampled)
                    repair_tapes = prepare_speculative_histories(lanes, wide_bucket != 0U, speculative_round_slot_free_);
                speculative_ready = true;
            }
        } catch (const std::runtime_error& error) {
            if (optional_host_setup) {
#if defined(__HIPCC__)
                host_fed_full_step_allocation_failed_ = true;
#endif
            } else if (resident_sampled) {
                resident_sampled_launch_failed_ = true;
            } else {
                speculative_round_allocation_failed_ = true;
            }
            draft_key = 0U;
            profile::record_decline({"serve-speculative-round", "capture", "eager", profile::DeclineOrigin::backend,
                "model=" + std::string(Model::model_id), error.what()}, std::cerr);
            std::fprintf(stderr, "%s speculative round setup declined: %s\n", Model::short_name, error.what());
        }
    }
    if (wide_bucket != 0U && !speculative_ready)
        wide_fallback = !admits_draft ? "eager:round-not-admitted"
            : draft_key == 0U ? "eager:no-draft-prepared" : "eager:round-setup";
#if defined(__HIPCC__)
    if (hip_full_step_graph_requested() && (!speculative_ready || !hip_full_step_graph_enabled())) {
        using enum exec::FullStepDecline;
        const auto reason = !hip_full_step_graph_enabled() ? forward_graphs_off :
            !whole_round ? split_pass :
            !replayable_kv() ? kv_not_replayable :
            host_fed_full_step_allocation_failed_ && !resident ? capture_unavailable :
            !full_step || (!resident && width == 0U) ? route_unavailable : continuation_unavailable;
        mixed_full_step_receipt_.decline("speculative", reason, bucket);
    }
#endif
    // The speculative continuation can consume the just-written taps. Only
    // drop tap nodes from programs with no writable tap row or continuation.
    const bool store_taps = !cheap_mixed_verify_ || tap_rows != 0U || draft_key != 0U;
    Forward forward(backend_, workspace(nullptr, store_taps ? GroupTapCapture::cohort : GroupTapCapture::disabled));
    serve::SpeculativeRoundGraph::Submission speculative{};
    const auto output = [&](const exec::CohortTableRow* resident_table = nullptr, bool device_only = false,
                            bool decide_prefix = true, bool padded = false) {
        const auto head_rows = padded ? wide_bucket : rows;
        const auto head_input = padded ? hidden_.data() : hidden.data();
        const auto head_scores = score_storage.first(std::size_t{head_rows} * kLogitPitch);
        if (!padded && lanes_screened) {
            enqueue_screened_rows(head_input, head_rows, greedy_, !device_only);
        } else {
#if !defined(__HIPCC__)
            // The score arena is scratch only when no request in this pass reads scores.
            const bool picked = !reads_scores &&
                try_pick_banded_head(head_input, head_rows, head_scores, greedy_, !device_only);
            if (!picked) {
                project_cuda_cohort_scores(head_input, head_rows, head_scores, true);
                greedy_.enqueue_rows(head_scores, head_rows, kLogitPitch, stream_.get(), !device_only);
            }
#else
            project_head_rows(head_input, head_rows, head_scores);
            greedy_.enqueue_rows(head_scores, head_rows, kLogitPitch, stream_.get(), !device_only);
#endif
        }
        if (prefix && decide_prefix && !resident_sampled)
            mixed_greedy_prefix_->enqueue(lanes.size(), greedy_, stream_.get(), resident_table);
    };
    const auto pick = [&](unsigned row) {
        if (speculative.launched && speculative_round_graph_->native_reply()) return speculative_round_graph_->pick(row);
        return greedy_.token(row);
    };
    // STRIX_SPEC_LAGGED_COMMIT (defer_reply_): a launched whole resident greedy round on two reply slots returns
    // before its reply; collect_deferred_reply() queries the slot's fence, reads it and runs the rest of this pass.
    const bool may_defer = defer_reply_ && whole_round && resident && !resident_sampled && wide_bucket == 0U;
    bool deferred = false;
    unsigned reply_slot = 0U;
    const auto stage_start = stamp();
    Clock::time_point submitted_at, wait_start, wait_end;
    AppendState::stage_batch(backend_.programs(), std::span<const typename AppendState::StagedGroup>(staged_groups_), [&] {
        submitted_at = stamp();
        wide_round_missing_ = nullptr;
        if (speculative_ready) {
            const bool band_pick =
#if defined(__HIPCC__)
                false;
#else
                !reads_scores && (!lanes_screened || wide_bucket != 0U) &&
                admit_banded_head_pick(wide_bucket != 0U ? wide_bucket : rows, score_storage.size_bytes());
#endif
            // STRIX_SPEC_LAGGED_COMMIT lagged prepare: the ring-seeded round's table rows also come from the device
            // ring (the same tokens and starts as the host's reconciled view), after the table upload.
            auto* const ring_rows = lag_ring && draft ? lag_ring_stage() : nullptr;
            const auto device_ring = ring_rows ? draft->device_draft_ring() : std::nullopt;
            if (device_ring) speculative_round_graph_->arm_draft_ring_rows(*ring_rows, *device_ring);
            struct Disarm {
                SpeculativeRoundGraph* graph;
                ~Disarm() { graph->disarm_draft_ring_rows(); }
            } disarm{&*speculative_round_graph_};
            speculative = submit_speculative_round(lanes, ids, bucket, kind, cohort_width, lanes_screened,
                wide_bucket != 0U, band_pick, draft_key, repair_tapes, resident, sampled_inputs, logits.data(), [&](const exec::CohortTableRow* table) {
                    run_mixed_program(forward, bucket, kind, cohort_width, table, wide_bucket != 0U);
                }, output);
            if (speculative.launched) {
                greedy_.replayed(rows);
                if (draft_key != 0U && !resident_sampled) draft->submitted(resident);
                return;
            }
        }
        if (graphs) graphed = mixed_program(lanes, width, kind, forward, *graphs, store_taps);
#if !defined(__HIPCC__)
        // Receipt (once per width class): a wide mixed verify pass (STRIX_SERVE_WIDE_MIXED_GRAPHS) above the verify rows.
        if (graphs && width > kMaxVerifyRows && kind == ResidentAppendKind::verify) {
            static std::array<bool, exec::kCohortTableMaxRows + 1U> wide_seen{};
            if (auto& seen = wide_seen[std::min<std::size_t>(width, exec::kCohortTableMaxRows)]; !seen) {
                seen = true;
                std::fprintf(stderr, "strix-wide-mixed-graph/v1 rows=%u width=%u capacity=%u lanes=%zu graphed=%d "
                             "captures=%u\n", rows, static_cast<unsigned>(width), mixed_verify_rows_, lanes.size(),
                             graphed ? 1 : 0, graphs->instantiations() - captures_before);
            }
        }
#endif
        if (!graphed) {
            // Receipt (once per live row count and reason): the mixed round ran eagerly. no_width: no program width
            // (mixed_program_width / graph_width gave 0); width_refused: the width cache refused (policy width, unstable
            // layout or capture failure).
            static std::array<bool, 2U * 129U> mixed_eager_seen{};
            const unsigned reason = graphs ? 1U : 0U;
            if (auto& seen = mixed_eager_seen[reason * 129U + std::min(rows, 128U)]; !seen) {
                seen = true;
                std::fprintf(stderr, "strix-mixed-graph/v1 rows=%u width=%u kind=%u lanes=%zu speculative=%d reason=%s\n",
                             rows, static_cast<unsigned>(width), static_cast<unsigned>(kind), lanes.size(),
                             speculative_ready ? 1 : 0, reason ? "width_refused" : "no_width");
            }
            if (bucket != rows) select_lowbit_cohort(groups_, ResidentLowBitShape::mixed_pass(lanes, rows, 0U));
            forward.run_batch(groups_, rows, embeddings, hidden, [&] {
                embed(pass_ids_, embeddings, rows, kind, rows);
            });
        }
        output();
    }, [&] {
        if (!deferred)
            for (unsigned r = 0; r < rows; ++r) (void)checked_pick(pick(r));
    }, {}, [&] {
        wait_start = stamp();
        if (speculative.launched) {
            reply_slot = speculative_round_graph_->last_reply_slot();
            deferred = may_defer && speculative.chained && speculative_round_graph_->native_reply() &&
                speculative_round_graph_->reply_slots() > 1U;
            if (!deferred)
                backend_.programs().finish_speculative_round([&] { return speculative_round_graph_->wait_reply(); });
        } else {
            backend_.programs().finish();
        }
        wait_end = stamp();
    });
    // The rest of the pass reads the reply. A deferred round keeps it (by value) for collect_deferred_reply.
    auto tail = [=, this](bool lagged_read) mutable {
    const auto read = [&](unsigned row) -> unsigned {
        if (speculative.launched && speculative_round_graph_->native_reply())
            return lagged_read ? speculative_round_graph_->pick(row, reply_slot) : speculative_round_graph_->pick(row);
        return greedy_.token(row);
    };
    if (lagged_read)
        for (unsigned r = 0; r < rows; ++r) (void)checked_pick(read(r));
    for (unsigned r = 0; r < rows; ++r) top[r] = read(r);
    if (resident_sampled) {
        if (speculative.launched) {
            mixed_greedy_prefix_->read_usable(usable);
            sampled_input_reply_->read(accepted);
        } else {
            std::ranges::fill(usable, 1U);
            resident_sampled_launch_failed_ = true;
            profile::record_decline({"serve-resident-sampled-round", "on", "off", profile::DeclineOrigin::backend,
                "model=" + std::string(Model::model_id), "target graph unavailable"}, std::cerr);
        }
        speculative_round_draft_->finish_sampled_inputs(lanes, usable);
    } else if (resident) {
        if (speculative.launched) {
            if (speculative.chained) {
                speculative_round_graph_->read_chained_prefixes(lanes, top, accepted, keep, usable, wide_bucket);
                const bool prepared_miss = wide_bucket != 0U &&
                    !std::ranges::equal(lanes, usable, {}, &::strix::session::SlotRows::rows);
                mixed_slot_work_.round_foreground = round_foreground;
                mixed_slot_work_.round_frontier_miss = prepared_miss;
                if (speculative.wide_result) {
                    draft->observe_wide_reply(top, keep, usable, stops);
                    mixed_slot_work_.wide_result = speculative_replay_result(*speculative.wide_result);
                }
                mixed_slot_work_.round_device = speculative_round_graph_->phase_times();
                mixed_slot_work_.round_readbacks = 1U;
                mixed_slot_work_.round_draft_lanes = static_cast<unsigned>(draft->resident_inputs().next_lanes);
            } else {
                mixed_greedy_prefix_->read_resident(lanes, top, accepted, keep, usable);
            }
            if (repair_tapes) speculative_round_keeps_.assign(keep.begin(), keep.end());
            if (mixed_preview_ && mixed_preview_->pending()) mixed_preview_->expect(top, keep);
        } else {
            std::ranges::fill(keep, 1U);
            std::ranges::fill(usable, 1U);
            if (draft_key != 0U && requested_wide_bucket == 0U) {
                resident_round_launch_failed_ = true;
                profile::record_decline({"serve-resident-round-inputs", "on", "off", profile::DeclineOrigin::backend,
                    "model=" + std::string(Model::model_id), "target graph unavailable"}, std::cerr);
                std::fprintf(stderr, "%s resident round inputs declined: target graph unavailable\n", Model::short_name);
            }
        }
        // A lagged round prepared no draft inputs unless it was seeded from the ring: nothing to finish then.
        if ((!stage_lag_ || lag_ring) && speculative.launched && spec_lagged_commit_enabled())
            (void)speculative_round_draft_->reconcile_resident_inputs(top, keep, usable, stops);
        if (!stage_lag_ || lag_ring) speculative_round_draft_->finish_resident_inputs(lanes, usable, speculative.launched);
    } else if (prefix) {
        mixed_greedy_prefix_->read(keep);
        if (speculative.launched && repair_tapes) speculative_round_keeps_.assign(keep.begin(), keep.end());
    } else if (!keep.empty()) {
        std::size_t offset = 0U;
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto count = lanes[i].rows;
            keep[i] = serve::greedy_window_keep(ids.subspan(offset, count), top.subspan(offset, count), stops[i]);
            offset += count;
        }
    }
    if (lanes_screened && !(speculative.chained && wide_bucket != 0U)) {
        pending_scores_ = {hidden.data(), rows, logits.data()};  // a score read projects from hidden_ (materialize)
        note_resident_head(ResidentHeadPath::screened, rows, 1U);
        ++mixed_screened_;
    }
    if (requested_wide_bucket != 0U && !speculative.wide_result)
        mixed_slot_work_.wide_result = wide_round_missing_ ? wide_round_missing_ : wide_fallback;
    const auto physical_rows = graphed || speculative.launched ? bucket : rows;
    if (trace_pass) {
        std::fprintf(stderr,
            "mixed-verify-pass round=%llu pass=%u lanes=%zu candidate=%u logical_rows=%u physical_rows=%u tap_rows=%u "
            "tap_store=%u scores=%u prepared=0 staged_lanes=%zu kv_stage_submit_ms=%.3f target_submit_ms=%.3f reply_wait_ms=%.3f\n",
            static_cast<unsigned long long>(mixed_calls_), mixed_slot_work_.passes + 1U, lanes.size(),
            unsigned{cheap_mixed_verify_}, rows, physical_rows, tap_rows,
            unsigned{store_taps && cohort_tap_rows_ != 0U}, unsigned{reads_scores},
            staged_groups_.size(),
            ms(submitted_at - stage_start), ms(wait_start - submitted_at), ms(wait_end - wait_start));
    }
    mixed_slot_work_.physical_rows += physical_rows;
    mixed_slot_work_.max_pass_rows = std::max(mixed_slot_work_.max_pass_rows, physical_rows);
    ++mixed_slot_work_.passes;
    if (!graphed && !speculative.launched) ++mixed_slot_work_.eager;
    if (speculative.launched) {
        mixed_slot_work_.h2d_bytes += std::size_t{bucket} * sizeof(exec::CohortTableRow);
        if (speculative.eager_target) ++mixed_slot_work_.eager;
        else if (speculative.captured) ++mixed_slot_work_.captures;
        else ++mixed_slot_work_.replays;
        if (speculative_round_launches_++ == 0U)
            std::fprintf(stderr, "%s %s speculative round lanes=%zu rows=%u bucket=%u resident_inputs=%u sampled=%u\n",
                         Model::short_name, Model::backend_kind.data(), lanes.size(), rows, bucket, resident ? 1U : 0U,
                         resident_sampled ? 1U : 0U);
        if (stages_speculative_bucket()) {
            static const bool trace = envcfg::flag("STRIX_DECODE_GRAPH_STATS", false);
            if (trace && !speculative.full_step)
                std::fprintf(stderr, "strix-decode-graph/v1 model=%s route=speculative-bucket width=%u "
                    "lanes=%zu rows=%u forward_capture=%u continuation_capture=%u eager_target=%u\n",
                    Model::short_name, bucket, lanes.size(), rows, unsigned{speculative.captured},
                    unsigned{speculative.continuation_captured}, unsigned{speculative.eager_target});
        }
    }
    ++mixed_passes_;
    if (graphed) mixed_slot_work_.h2d_bytes += std::size_t{width} * sizeof(exec::CohortTableRow);
    const auto reply_rows = speculative.chained && wide_bucket != 0U ? wide_bucket : rows;
    const auto reply_lanes = speculative.chained && wide_bucket != 0U ? wide_bucket / WideVerifyPlan::lane_rows : lanes.size();
    mixed_slot_work_.d2h_bytes += (std::size_t{reply_rows} + (speculative.chained ? 1U + 2U * reply_lanes : 0U)) *
                                  sizeof(std::uint32_t);
    if (graphs && graphs->instantiations() != captures_before) ++mixed_slot_work_.captures;
    else if (graphed) ++mixed_slot_work_.replays;
    if (graphed && mixed_graphed_++ == 0U)
        std::fprintf(stderr, "%s %s mixed program width=%u rows=%u lanes=%zu\n", Model::short_name,
                     Backend::kBackendHip ? "HIP" : "CUDA", width, rows, lanes.size());
    };
    if (deferred) {
        // Spans point into the caller's round storage, which outlives the collect (serve::FixedKvCohort).
        deferred_reply_.emplace(DeferredReply{reply_slot, std::vector<::strix::session::SlotRows>(lanes.begin(), lanes.end()),
                                              std::move(tail)});
        return;
    }
    tail(false);
}

template <class Binding>
bool ResidentDecoder<Binding>::bind_round_history(unsigned slot, const AppendState& state,
                                                   std::span<const float> checkpoint) {
    if (speculative_round_histories_.empty()) speculative_round_histories_.resize(slot_capacity_);
    auto& history = speculative_round_histories_[slot];
    const auto* tape = state.convolution_tape_data();
    if (history.plan && history.tape == tape && history.checkpoint == checkpoint.data()) return false;
    std::vector<serve::RoundHistoryRegion> regions;
    state.visit_resident_history(checkpoint,
        [&](float* dst, const float* saved, const float* src, unsigned rows, unsigned width) {
            regions.push_back({dst, saved, src, rows, width});
        });
    history.plan = std::make_unique<serve::SpeculativeRoundHistory>(regions, stream_.get());
    history.tape = tape;
    history.checkpoint = checkpoint.data();
    return true;
}

template <class Binding>
bool ResidentDecoder<Binding>::enqueue_mixed_history_repair(
    std::span<const typename AppendState::StagedPrefix> prefixes) {
    if (mixed_history_repair_unavailable_) return false;
    std::size_t count = 0U, elements = 0U;
    try {
        for (const auto& prefix : prefixes) {
            const auto checkpoint = prefix.state->staged_history_repair(prefix.keep);
            if (checkpoint.empty()) continue;
            unsigned slot = 0U;
            for (; slot < slots_.size(); ++slot) {
                auto* owner = slots_.get_if(slot);
                if (owner && owner->active_state() == prefix.state) break;
            }
            if (slot == slots_.size()) throw std::logic_error("mixed prefix has no resident slot");
            if (!mixed_repair_host_) {
                mixed_repair_host_.emplace(slot_capacity_);
                mixed_repair_device_.emplace(slot_capacity_);
            }
            if (bind_round_history(slot, *prefix.state, checkpoint)) ++speculative_round_history_epoch_;
            const auto view = speculative_round_histories_[slot].plan->view();
            mixed_repair_host_->host()[count++] = {view, prefix.keep};
            elements = std::max(elements, view.elements());
        }
    } catch (const std::runtime_error&) {
        // The metadata allocation and upload have no resident writes. The
        // existing per-slot copies are still valid for this round.
        mixed_history_repair_unavailable_ = true;
        return false;
    }
    if (elements == 0U) return false;
    const auto repairs = mixed_repair_host_->host().first(count);
    device::native::copy(mixed_repair_device_->data(), repairs.data(), repairs.size_bytes(),
                         device::native::host_to_device, stream_.get());
    device::native::check(core::pointwise::elements(count * elements,
        serve::RepairCommittedHistories{mixed_repair_device_->data(), elements}, stream_.get()),
        "repair mixed verify histories");
    static const bool trace = envcfg::flag("STRIX_SERVE_STEP_TRACE", false);
    if (trace)
        std::fprintf(stderr, "mixed-verify-repair round=%llu lanes=%zu\n",
                     static_cast<unsigned long long>(mixed_calls_), count);
    return true;
}

template <class Binding>
bool ResidentDecoder<Binding>::prepare_speculative_histories(std::span<const ::strix::session::SlotRows> lanes,
                                                                bool wide, [[maybe_unused]] bool slot_free) {
    for (const auto& group : staged_groups_)
        if (!group.state->admits_resident_tape(group.chunk, group.history_checkpoint, group.kv_checkpoint))
            return false;
    const bool staged = stages_speculative_bucket();
    if (staged && !wide) {
        speculative_round_graph_->reserve_history();
        speculative_round_history_views_.resize(lanes.size());
    }
#if defined(__HIPCC__)
    else if (wide || hip_full_step_graph_enabled()) {
        // Paged rounds keep their existing per-slot repair if optional staging
        // cannot be reserved. A graph may still reuse the incumbent binding.
        speculative_round_history_views_.clear();
        if (speculative_round_graph_->try_reserve_history()) {
            try {
                speculative_round_history_views_.resize(lanes.size());
            } catch (const std::bad_alloc&) {
                // Leave the per-slot repair in use.
            }
        }
    }
    const bool stage_history_views = speculative_round_history_views_.size() == lanes.size();
    if (wide && !stage_history_views) return false;
#else
    if (wide) {
        speculative_round_graph_->reserve_history();
        speculative_round_history_views_.resize(lanes.size());
    } else if (slot_free && !staged) {
        // Optional staging: a refused reservation keeps the per-slot repair and the slot epoch in the program key.
        if (speculative_round_graph_->try_reserve_history()) speculative_round_history_views_.resize(lanes.size());
        else slot_free = speculative_round_slot_free_ = false;
    }
    const bool stage_history_views = staged || wide || slot_free;
#endif
    bool rebind = false;
    if (!stages_speculative_bucket()) {
        rebind = speculative_round_history_slots_.size() != lanes.size() ||
            !std::ranges::equal(lanes, speculative_round_history_slots_, {}, &::strix::session::SlotRows::slot);
        if (rebind) {
            speculative_round_history_slots_.clear();
            for (const auto& lane : lanes) speculative_round_history_slots_.push_back(lane.slot);
        }
    }
    for (std::size_t i = 0U; i < lanes.size(); ++i) {
        const auto& group = staged_groups_[i];
        const auto slot = lanes[i].slot;
        rebind |= bind_round_history(slot, *group.state, group.history_checkpoint);
        if (stage_history_views) speculative_round_history_views_[i] = speculative_round_histories_[slot].plan->view();
    }
    if (rebind && !stages_speculative_bucket()) ++speculative_round_history_epoch_;
    return true;
}

}  // namespace strix::serve
