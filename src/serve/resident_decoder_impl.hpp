#pragma once

#include "serve/resident_decoder.hpp"
#include "strix/serve/cohort_passes.hpp"
#include "strix/serve/prefill_group_rows.hpp"
#include "strix/serve/startup_phases.hpp"
#include "core/lowprec_resident_projection.hpp"
#include "core/resident_q8_rows.hpp"
#include "strix/attn/prepared_lanes.hpp"
#include "strix/profile/decline.hpp"
#include "strix/session/embed_splice_device.hpp"
#include "strix/numeric/bf16_bits.hpp"

#include <chrono>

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
                    bool wide_serve, bool keep_checkpoint_experts)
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
      weight_plan_(measure_startup("weights_open_plan", [&] {
          return Model::read_weight_plan(checkpoint, storage, lowbit, narrow_experts, sp3_experts,
                                         cold_layers, tensor_formats, narrow_policy, affine_dir,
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
#if !defined(__HIPCC__)
      token_ids_(max_rows_),
#endif
      weights_(measure_startup("weights_upload", [&] {
          return weight_storage_.upload(stream_.get(), controller_one_plane, lowbit, tensor_formats.attention());
      })),
      tensor_formats_(tensor_formats),
      tensor_weights_(tensor_formats.target() ? measure_startup("weights_projection_images", [&] {
          return std::make_unique<TargetTensorWeights>(checkpoint, tensor_formats, lowprec::kTensorProjectionMaxRows,
                                                       max_rows_, stream_.get());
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
    if (tensor_formats.attention()) backend_.bind_tensor_weights(*tensor_weights_);
#if defined(__HIPCC__)
    const bool screenable = has_tensor_head() ? admit_packed_candidate_head() :
        (!weights_.compact_head_bound() || weights_.bf16_bound());
    if (screenable && core::hip_screened_head::enabled())
        build_screen(1U);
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
#endif
    cohort_context_ = max_positions;
    allocate_slots(1U);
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
    backend_.programs().abandon_step_capture();
    auto& state = slots_.front()->state();
    validate_inputs(state, prompt, logits);
    splice.validate(prompt.size(), Model::hidden_width);
    if (splice.format != session::EmbedRowFormat::bf16)
        throw std::invalid_argument("resident decoder: provided rows must be BF16");
    return state.append_sequence(prompt, [&](std::span<const unsigned> chunk, bool last) {
        // The chunk's first prompt row from the chunk itself, not from what the session committed so far.
        const auto first = static_cast<std::uint64_t>(chunk.data() - prompt.data());
        const auto part = splice.slice(first, first + chunk.size());
        return append(state, chunk, last, last ? logits : std::span<float>{}, ResidentAppendKind::prefill, {}, &part);
    }, prefill_rows_, served_cli_route_ ? call_tail_rows(prompt.size()) : tail_rows_);
}

template <class Binding>
void ResidentDecoder<Binding>::allocate_slots(unsigned slots) {
    if (slots == 0U || slots > slot_capacity_) throw std::invalid_argument("invalid resident slot count");
    slots_.reserve(slots);
    typename Slot::PageCopy copy;
    if (paged_kv_block_rows() == attn::kv_grouped_rows::prefix_page_rows) {
        copy = [this](std::span<const std::uint8_t> source, std::span<std::uint8_t> target) {
            transfer_checkpoint([&] {
                device::native::copy(target.data(), source.data(), source.size_bytes(),
                                     device::native::device_to_device, stream_.get());
            });
        };
    }
    while (slots_.size() < slots) {
        typename Slot::PageUpload upload;
        if (layout_.paged()) {
            auto staging = std::make_shared<ResidentUpload<std::uintptr_t>>(layout_.page_entries(), stream_.get());
            upload = [staging = std::move(staging)](std::span<const std::uintptr_t> host,
                                                   std::span<std::uintptr_t> device) {
                staging->publish(host, device.data());
            };
        }
        slots_.push_back(std::make_unique<Slot>(layout_, std::move(upload), copy));
    }
    while (cohort_tap_rows_ != 0U && slot_draft_taps_.size() + 1U < slots_.size())
        slot_draft_taps_.push_back(std::make_unique<device::native::Buffer<std::uint16_t>>(
            TapPlan::elements(cohort_tap_rows_)));
    if (cohort_tap_rows_ != 0U) slot_sequences_.resize(slots_.size());
    bind_slot_tapes();
    if (!slot_directory_.span().empty()) publish_slot_directory();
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
                       std::span<std::uint32_t> usable, std::span<std::uint32_t> accepted) {
    std::size_t total = 0;
    for (const auto& lane : lanes) {
        if (lane.rows == 0U || lane.rows > max_slot_window()) throw std::invalid_argument("invalid resident mixed lane");
        total += lane.rows;
    }
    if (!slot_windows_ || lanes.empty() || total != tokens.size() || top.size() != total ||
        total > max_mixed_round_rows())
        throw std::invalid_argument("invalid resident mixed verify");
    if (reads_scores && (!mixed_slot_scores_supported() || total > max_mixed_score_rows()))
        throw std::invalid_argument("resident mixed verify cannot retain score rows");
    const bool resident_sampled = reads_scores && !usable.empty();
    if ((!stops.empty() || !keep.empty()) &&
        (stops.size() != lanes.size() || (!resident_sampled && (reads_scores || keep.size() != lanes.size()))))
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
    if (reads_scores && samples_windows_in_round()) mixed_score_windows_.assign(lanes.begin(), lanes.end());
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
            mixed_pass(lanes.subspan(lane, end - lane), tokens.subspan(row, rows), top.subspan(row, rows),
                       reads_scores, stops.empty() ? stops : stops.subspan(lane, end - lane),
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
            commit_slot_rows(lanes, tokens, std::vector<std::uint32_t>(lanes.size()));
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
            return cheap_mixed_verify_ && enqueue_mixed_history_repair(prefixes);
        });
}

template <class Binding>
void ResidentDecoder<Binding>::forward_slots_with_prompts(std::span<const serve::CohortForwardMember> members,
                                std::span<unsigned> picks, std::size_t staged_members) {
    if (!co_forward_enabled_ || members.empty() || members.size() > decode_rows_ ||
        staged_members >= members.size() || staged_window_)
        throw std::invalid_argument("resident decoder: invalid co-forward batch");
    last_logit_rows_ = 0U;
#if !defined(__HIPCC__)
    split_score_rows_ = 0U;
#endif
    pending_scores_ = {};
    groups_.clear();
    staged_groups_.clear();
    pass_ids_.clear();
    co_forward_picks_.clear();
    for (const auto& member : members) {
        if (member.first) reset_slot(member.lane);
        auto& state = slots_.at(member.lane)->state();
        validate_inputs(state, member.tokens, {});
        if (member.scores > member.tokens.size())
            throw std::invalid_argument("resident decoder: invalid co-forward score rows");
        const ::strix::session::KvAppendChunk chunk{state.committed(), static_cast<unsigned>(member.tokens.size())};
        if (groups_.size() < staged_members) {
            stage_cohort_group(member.lane, state, chunk);
            const auto& group = staged_groups_.back();
            if (chunk.rows > 1U && !state.admits_resident_tape(chunk, group.history_checkpoint, group.kv_checkpoint))
                throw std::logic_error("resident decoder: co-forward requires a copy-only staged prefix");
        }
        groups_.push_back({&state, chunk});
        pass_ids_.insert(pass_ids_.end(), member.tokens.begin(), member.tokens.end());
        for (std::size_t row = pass_ids_.size() - member.scores; row < pass_ids_.size(); ++row)
            co_forward_picks_.push_back(row);
        if (member.lane == 0U && cohort_tap_rows_ == 0U && !draft_taps_.span().empty()) slot0_taps_stale_ = true;
    }
    if (pass_ids_.size() > co_forward_capacity() || co_forward_picks_.size() != picks.size() ||
        picks.size() > std::max(decode_rows_, mixed_verify_rows_))
        throw std::invalid_argument("resident decoder: co-forward exceeds its workspaces");
    const auto rows = static_cast<unsigned>(pass_ids_.size());
    const auto scored = static_cast<unsigned>(picks.size());
    const auto embeddings = embeddings_.span().first(std::size_t{rows} * Model::hidden_width);
    const auto hidden = hidden_.span().first(embeddings.size());
    const auto scores = logits_.span().first(std::size_t{scored} * kLogitPitch);
    // Request-scoped prefill switches may have been left on by a standalone prompt.
    backend_.reset_prompt_operands_for_mixed_forward();
    backend_.programs().set_step_token(std::nullopt);
    Forward forward(backend_, workspace());
    const auto work = [&] {
        forward.run_batch(groups_, rows, embeddings, hidden, [&] {
            embed(pass_ids_, embeddings, rows, ResidentAppendKind::prefill);
        });
    };
    const auto head = [&] {
        if (scored == 0U) return;
        const bool batch_head = resident_batched_head_enabled();
#if !defined(__HIPCC__)
        // The explicit W8A8 tensor head takes the compact rows; otherwise the
        // reference arithmetic is batched when the switch allows it.
        const bool tensor_head = tensor_head_w8a8(scored);
        if (!tensor_head && (scored == 1U || !batch_head)) {
            for (std::size_t i = 0; i < co_forward_picks_.size(); ++i)
                project_head(hidden.data() + co_forward_picks_[i] * Model::hidden_width,
                             scores.subspan(i * kLogitPitch, Model::output_vocabulary), true);
            greedy_.enqueue_rows(scores, scored, kLogitPitch, stream_.get());
            return;
        }
#endif
        // Every embedding row has been consumed. Reuse its arena for the compact head input.
        const float* input = hidden.data() + co_forward_picks_.front() * Model::hidden_width;
        if (!batch_head || co_forward_picks_.back() - co_forward_picks_.front() + 1U != scored) {
            for (std::size_t first = 0U; first < scored;) {
                auto end = first + 1U;
                while (batch_head && end < scored && co_forward_picks_[end] == co_forward_picks_[end - 1U] + 1U) ++end;
                device::native::copy(embeddings_.data() + first * Model::hidden_width,
                    hidden.data() + co_forward_picks_[first] * Model::hidden_width,
                    (end - first) * Model::hidden_width * sizeof(float), device::native::device_to_device, stream_.get());
                first = end;
            }
            input = embeddings_.data();
        }
#if defined(__HIPCC__)
        project_head_rows(input, scored, scores);
#else
        if (tensor_head)
            (void)project_tensor_head(input, scored, scores, static_cast<unsigned>(kLogitPitch), true);
        else
            project_cuda_cohort_scores(input, scored, scores, true);
#endif
        greedy_.enqueue_rows(scores, scored, kLogitPitch, stream_.get());
    };
    const auto validate = [&] {
        for (std::size_t i = 0; i < picks.size(); ++i) picks[i] = checked_token(greedy_, i);
    };
    if (staged_members != 0U) {
        AppendState::stage_batch(backend_.programs(), std::span(staged_groups_), work, validate,
                                             std::span(groups_).subspan(staged_members),
                                             [&] { backend_.programs().finish_after(head); });
    } else {
        bool head_due = false;
        AppendState::append_batch(groups_, [&] {
            if (std::exchange(head_due, false)) backend_.programs().finish_after(head);
            else backend_.programs().finish();
        }, [&] {
            work();
            head_due = scored != 0U;
        }, validate);
    }
    last_logit_rows_ = scored;
}

template <class Binding>
void ResidentDecoder<Binding>::prefill_group_first(std::span<const unsigned> slots, std::span<const std::span<const unsigned>> prompts,
                         std::span<unsigned> tops) {
    if (const char* why = group_refusal())
        throw std::logic_error(std::string("resident decoder: grouped prefill refused: ") + why);
    if (backend_.prefill_iu4_selected() || backend_.moe_w4a4_bound() || backend_.dense_a4w4_selected())
        throw std::logic_error("resident decoder: grouped prefill requires the BF16 prompt route");
    const std::size_t members = slots.size();
    if (members < 2U || members != prompts.size() || members != tops.size() || members > decode_rows_)
        throw std::invalid_argument("resident decoder: invalid prompt group size");
    std::vector<std::size_t> rows(members);
    for (std::size_t m = 0; m < members; ++m) {
        rows[m] = prompts[m].size();
        if (rows[m] <= Model::group_solo_rows || rows[m] > prefill_rows_)
            throw std::logic_error("resident decoder: a group member must be one solo chunk of more than the tight rows");
        if (std::ranges::find(slots.first(m), slots[m]) != slots.begin() + static_cast<std::ptrdiff_t>(m))
            throw std::invalid_argument("resident decoder: duplicate slot in a prompt group");
    }
    std::vector<serve::PrefillGroupPass> passes;
    if (sliced_prefill_group_) {
        const std::vector<unsigned> lengths(rows.begin(), rows.end());
#if defined(__HIPCC__)
        constexpr auto tile_rows = attn_core::dense::positions_per_block<AttentionProjectedPolicy>();
        passes = serve::plan_prefill_group_rows(lengths, prefill_rows_, std::min(tile_rows, prefill_rows_));
#else
        passes = serve::plan_prefill_group_rows(lengths, prefill_rows_);
#endif
    } else {
        std::size_t first = 0U;
        for (const auto count : Model::group_pass_members(rows, prefill_rows_)) {
            auto& pass = passes.emplace_back();
            pass.reserve(count);
            for (std::size_t m = first; m < first + count; ++m)
                pass.push_back({m, 0U, static_cast<unsigned>(rows[m])});
            first += count;
        }
    }
    for (std::size_t m = 0; m < members; ++m) {
        reset_slot(slots[m]);
        validate_inputs(slots_.at(slots[m])->state(), prompts[m], {});
    }
    // The grouped passes store no DSpark taps: a slot-0 member's plane stays short for this sequence (the lone lane
    // then drafts lookup-only); a group means several live lanes, where no lane speculates.
    taps_skip_group(slots);
    last_logit_rows_ = 0U;
    pending_scores_ = {};  // every forward below rewrites hidden_ (a lone prefill drops it the same way)
    if (!group_heads_) group_heads_.emplace(std::size_t{decode_rows_} * Model::hidden_width);
    backend_.programs().set_step_token(std::nullopt);
    // The prompt head is the lone prefill's: pick_next on the call's last row, no host scores, kind prefill.
    const bool screened = !screen_replaced_by_compact(ResidentAppendKind::prefill, Model::group_solo_rows + 1U) &&
        resident_screened_pick(screen_.has_value(), true, false, false);
    const bool batch_screened = sliced_prefill_group_ && screened && members <= screen_->max_lanes();
    const auto heads = static_cast<unsigned>(members);
#if defined(__HIPCC__)
    // Collect each prompt's final activation, then project the full W6 head over the group.
    const bool batch_full = !batch_screened && has_w6_head() &&
                            heads > packed_head_screen_capacity(heads, packed_head_screen_lane_limit());
#else
    constexpr bool batch_full = false;
#endif
    std::size_t shared_passes = 0U, slices = 0U;
    for (const auto& pass : passes) {
        shared_passes += pass.size() > 1U ? 1U : 0U;
        slices += pass.size();
        groups_.clear();
        pass_ids_.clear();
        unsigned total = 0;
        for (const auto& slice : pass) {
            auto& state = slots_.at(slots[slice.member])->state();
            groups_.push_back({&state, {state.committed(), slice.rows}});
            const auto ids = prompts[slice.member].subspan(slice.offset, slice.rows);
            pass_ids_.insert(pass_ids_.end(), ids.begin(), ids.end());
            total += slice.rows;
        }
        const auto embeddings = embeddings_.span().first(std::size_t{total} * Model::hidden_width);
        const auto hidden = hidden_.span().first(embeddings.size());
        backend_.set_packed_prompt_projections(sliced_prefill_group_);
        try {
            Forward forward(backend_, workspace());
            forward.append_batch(groups_, total, embeddings, hidden, [&] {
                embed(pass_ids_, embeddings, total, ResidentAppendKind::prefill);
            }, [](ConstRows) {}, [] {});
        } catch (...) {
            backend_.set_packed_prompt_projections(false);
            backend_.programs().abandon_capture();
            throw;
        }
        backend_.set_packed_prompt_projections(false);
        std::size_t at = 0;
        for (const auto& slice : pass) {
            at += slice.rows;
            const auto m = slice.member;
            if (slice.offset + slice.rows != rows[m]) continue;
            const float* input = hidden_.data() + (at - 1U) * Model::hidden_width;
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
                project_head(input, row_scores, true);
                greedy_.enqueue(row_scores, stream_.get());
            }
            device::native::synchronize(stream_.get());
            tops[m] = checked_token(greedy_, 0U);
        }
    }
    if (batch_screened || batch_full) {
#if defined(__HIPCC__)
        if (batch_screened) {
            enqueue_screened_rows(group_heads_->data(), heads, greedy_);
        } else {
            const auto scores = logits_.span().first(std::size_t{heads} * kLogitPitch);
            project_head_rows(group_heads_->data(), heads, scores);
            greedy_.enqueue_rows(scores, heads, kLogitPitch, stream_.get());
        }
#else
        greedy_.enqueue_produced_rows(heads, [&](std::uint32_t* device_tokens) {
            return screen_->enqueue(group_heads_->data(),
                ::strix::cuda::core::head_argmax::EmitIndexOrNone{device_tokens}, stream_.get(), heads, Model::hidden_width);
        }, stream_.get());
#endif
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
    if (screened && !batch_full) pending_scores_ = {group_heads_->data(), heads, logits_.data()};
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
    const auto free_before = device::native::memory_info().free;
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
                    auto& owner = *slots_[slot];
                    if (!owner.convolution_tape_data()) continue;
                    if (const auto* bound = owner.active_state();
                        bound && (bound->committed() != 0U || bound->staged() || bound->poisoned())) continue;
                    active_slot = slot;
                    active_rows = rows;
                    if (!owner.active_state()) reset_slot(slot);
                    if (rows > taped_window_program_limit(owner.state())) continue;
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
    const auto free_after = device::native::memory_info().free;
    if (free_before > free_after) window_program_bytes_ += free_before - free_after;
    if (budgeted_hip) backend_.programs().use_prewarmed_window_graphs();
    // No budgeted key was evicted: the two loops are bounded by the cache limits.
    return window_program_captures() - before;
}

template <class Binding>
void ResidentDecoder<Binding>::decode_slots(std::span<const unsigned> slots, std::span<const unsigned> ids, std::span<unsigned> top,
                  bool reads_scores) {
    decode_slot_work_ = {};
    discard_resident_preview();
    discard_mixed_preview();
    if (async_decode_.pending()) {
        if (!reads_scores && top.size() == slots.size() && consume_decode_advance(slots, ids, top)) return;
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
        decode_slots_served(slots, ids, top, reads_scores);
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
            decode_cohort(slots, ids, top, width, reads_scores);
            return;
        }
    }
#endif
    if (groups_.size() == 1U) {
        top[0] = append(*groups_[0].state, ids.first(1U), true, {}, ResidentAppendKind::decode, {}, nullptr, reads_scores);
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
    const bool lanes_screened = !screen_replaced_by_compact(ResidentAppendKind::decode, rows) &&
                                verify_lanes_pick_ && !reads_scores && rows > 1U && rows <= verify_screen_lanes();
#endif
    select_lowbit_cohort(groups_, rows);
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
        select_lowbit_cohort(groups, lanes);
        // Head (Model::served_pass_screened): a one-pass cohort whose scores nobody reads picks through the lanes
        // form of the EXACT screened head; its score rows are recomputed on a read (pending_scores_ below).
        screened = Model::served_pass_screened(served_lanes_pick_, reads_scores,
                                             screen_replaced_by_compact(ResidentAppendKind::decode, rows), rows, lanes,
                                             screen_ ? screen_->max_lanes() : 0U);
        Forward forward(backend_, workspace());
        auto physical_rows = rows;
        // Short passes can reuse width classes. Wide packed passes use exactly
        // their live rows, without padding to the reservation or declining replay.
        const auto replay_capacity = capacity_of(rows);
        const auto pass_slots = slots.subspan(first, rows);
        const bool incumbent_cohort = !backend_.lowbit_applies(kind, rows, lanes);
        const bool can_advance = split || (!reads_scores && rows == lanes &&
            backend_.programs().cohort_step_graphs() && reserve_decode_advance(pass_slots, incumbent_cohort));
        bool head_due = false;
        bool head_captured = false;
        CohortDecodeReplay replay;
        const auto output = [this, screened, rows, hidden, scores, logits, can_advance] {
            if (screened) {
                greedy_.enqueue_produced_rows(rows, [&](HipGreedyRowsReply* replies) {
                    return screen_->enqueue_lanes(hidden.data(), rows, Model::hidden_width, replies, stream_.get(),
                                                  resident_batched_head_enabled());
                }, !can_advance);
                return;
            }
            project_head_rows(hidden.data(), rows, scores.first(std::size_t{rows} * kLogitPitch));
            greedy_.enqueue_rows(logits, rows, kLogitPitch, stream_.get(), !can_advance);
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
            } else if (run_head && can_advance) {
                output();
                queue_decode_reply(DecodeAdvance::current);
            } else if (run_head) {
                backend_.programs().finish_after(output);
            } else {
                backend_.programs().finish();
            }
        };
        const auto work = [&] {
            const HipCohortHead head{
                screened ? exec::CohortEpilogue::picks : exec::CohortEpilogue::scores, first, can_advance};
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
            if (head_captured && !can_advance) greedy_.replayed(rows);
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
                if (!can_advance)
                    for (unsigned row = 0; row < rows; ++row) (void)checked_token(greedy_, row);
            });
            if (can_advance) std::ranges::copy(async_decode_.current_tokens(), picks.begin());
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
    // Capture the candidate's wide arithmetic on held-out teacher-forced rows.
    const bool wide_scores_needed = tensor_head_w8a8(score_rows) || wide_bf16_head(score_rows);
    device::native::Buffer<float> wide_scores(wide_scores_needed ? std::size_t{score_rows} * kLogitPitch : 0U);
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
        const auto planes = slots_[slot]->planes();
        const auto entry = [&](std::uint32_t lane_state, const void* base, unsigned capacity) {
            slot_directory_host_[std::size_t{lane_state} * slot_capacity_ + slot] = {
                reinterpret_cast<std::uint64_t>(base), 0U, 0U, capacity, 0U};
        };
        entry(kResidentLaneKeys, key_lane_base(planes), cohort_context_);
        entry(kResidentLaneValues, planes.values.data(), cohort_context_);
        entry(kResidentLaneHistory, slots_[slot]->history().data(), cohort_context_);
        const auto taps = group_draft_taps(static_cast<unsigned>(slot));
        if (!taps.empty())
            entry(kResidentLaneDraftTaps, taps.data(), static_cast<unsigned>(taps.size() / TapPlan::width));
        // The slot's convolution tape (staged windows of a mixed step record their inputs there); 0 = none bound.
        if (const auto* tape = slots_[slot]->convolution_tape_data()) entry(kResidentLaneTape, tape, cohort_context_);
    }
    if (layout_.paged()) {
        if (!slot_directory_upload_) slot_directory_upload_.emplace(slot_directory_.span().size(), stream_.get());
        slot_directory_upload_->publish(slot_directory_host_, slot_directory_.data());
        return;
    }
    device::native::copy(slot_directory_.data(), slot_directory_host_.data(),
                   slot_directory_host_.size() * sizeof(state::SlotEntry), device::native::host_to_device, stream_.get());
    device::native::synchronize(stream_.get());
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
                 const exec::StepBlock* block, const exec::CohortTableRow* row_table, unsigned cohort_width) {
    const auto table = Model::embed(weights_);
    const auto gain = Model::embed_norm(weights_);
    backend_.start_chunk(rows, kind, cohort_width);
    if (row_table) {
        backend_.check(cuda::core::step_inputs::enqueue_cohort_tokens(row_table, rows, lane_ids_.data(), stream_.get()));
    } else {
        backend_.check(cuda::core::step_inputs::enqueue(block ? block : backend_.programs().cohort_block(),
            cuda::core::step_inputs::Linear{{lane_anchor_.data(), lane_ids_.data()}}, stream_.get()));
    }
    backend_.check(Model::embed_cuda(table.data(), gain.data(), lane_ids_.data(), output.data(), rows,
                                                stream_.get()));
}
#endif

#if !defined(__HIPCC__)
template <class Binding>
void ResidentDecoder<Binding>::decode_cohort(std::span<const unsigned> slots, std::span<const unsigned> ids, std::span<unsigned> top,
                   std::uint32_t width, bool reads_scores) {
    const auto rows = static_cast<unsigned>(slots.size());
    pending_scores_ = {};  // the cohort rewrites hidden_ and every score row it describes (last_logit_rows_)
    // Verify routing gives each packed row the decode MoE and attention arithmetic.
    const auto kind_of = [](unsigned count) {
        return count <= kMaxVerifyRows ? ResidentAppendKind::verify : ResidentAppendKind::decode;
    };
    backend_.prepare_route(width, kind_of(width));
    // A cohort whose scores nobody reads picks every lane through the lanes form of the EXACT screened head when the
    // screened-head lever built its plane (cuda/core/head_screened.cuh: lane l is bitwise the R=1 head of its row, the
    // incumbent full-head token and status): the plane is read once for the cohort instead of the full BF16 head
    // once per lane. The score rows stay deferred (pending_scores_) and are projected from hidden_ only on a
    // read (materialize_scores), as after the one-row screened pick. A compact head keeps its own full head.
    const bool compact_head = backend_.cuda_sp4_decode_bound() ||
        (weights_.compact_head_bound() && backend_.lowbit_chunk());
    const bool lanes_screened = resident_screened_rows(
        screen_ && head_.reason == HeadReason::lever && !compact_head && !wide_bf16_head(rows),
        reads_scores, rows, exec::kCohortTableMaxRows);
    cohort_lanes_.clear();
    for (unsigned row = 0; row < rows; ++row)
        cohort_lanes_.push_back({slots[row], groups_[row].state->committed(), ids[row]});
    const auto logits = logits_.span().first(std::size_t{rows} * kLogitPitch);
    Forward forward(backend_, workspace());
    const bool can_advance = !reads_scores && reserve_decode_advance(slots, !backend_.lowbit_chunk());
    const bool capture_output = cohort_policy_.capture_unpadded_output(rows, width);
    const auto epilogue = capture_output && lanes_screened ? exec::CohortEpilogue::picks
                                                         : exec::CohortEpilogue::scores;
    const exec::CohortProgramKey key{.width = width, .step = exec::CohortStepClass::decode,
        .epilogue = epilogue, .format = static_cast<std::uint64_t>(backend_.lowbit_chunk()),
        .profile = static_cast<std::uint64_t>(can_advance && capture_output), .capture_output = capture_output};
    const auto output = [this, lanes_screened, rows, logits, can_advance] {
        if (lanes_screened) {
            greedy_.enqueue_produced_rows(rows, [&](std::uint32_t* device_tokens) {
                for (unsigned first = 0; first < rows; first += screen_->max_lanes()) {
                    const auto status = screen_->enqueue(hidden_.data() + std::size_t{first} * Model::hidden_width,
                        ::strix::cuda::core::head_argmax::EmitIndexOrNone{device_tokens + first}, stream_.get(),
                        std::min(rows - first, screen_->max_lanes()), Model::hidden_width);
                    if (status != cudaSuccess) return status;
                }
                return cudaSuccess;
            }, stream_.get(), !can_advance);
            return;
        }
        project_cuda_cohort_scores(hidden_.data(), rows, logits, false);
        greedy_.enqueue_rows(logits, rows, kLogitPitch, stream_.get(), !can_advance);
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
        const bool had_failed = graphs.policy().failed(width);
        bool head_due = false;
        AppendState::append_batch(groups_, [&] {
            if (can_advance && (launched || head_due) && !dedicated_reply) {
                dedicated_reply = true;
                const bool run_head = std::exchange(head_due, false);
                if (run_head) output();
                if (launched) {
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
            else backend_.programs().finish();
        }, [&] {
            const auto program_rows = std::size_t{width} * Model::hidden_width;
            const auto program = [&] {
                padded_groups_.assign(groups_.begin(), groups_.end());
                padded_groups_.resize(width, groups_.front());
                forward.run_batch(padded_groups_, width, embeddings_.span().first(program_rows),
                                  hidden_.span().first(program_rows), [&] {
                    embed_lanes(embeddings_.span().first(program_rows), width, kind_of(width), nullptr, table());
                });
                if (capture_output) output();
            };
            launched = backend_.programs().try_bound_cohort_graph(graphs, cohort_policy_.enabled, input, [&] {
                return cohort_lanes(slots.front(), width, table());
            }, program, key);
            if (!launched) {
                if (!had_failed && graphs.policy().failed(width)) {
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
            graph_nodes = graphs.nodes(width);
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
            std::fprintf(stderr, "%s CUDA cohort head screened lanes=%u max_lanes=%u\n", Model::short_name, rows,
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
           unsigned decode_cohort_width) {
    const auto table = Model::embed(weights_);
    const auto gain = Model::embed_norm(weights_);
    // During a step-graph capture the token comes from the device descriptor.
    const auto* step = backend_.programs().capture_descriptor();
    backend_.start_chunk(rows, kind, decode_cohort_width);
#if defined(__HIPCC__)
    if (const auto* row_table = backend_.programs().captured_cohort_table()) {
        backend_.check(core::enqueue_hip_bf16_embedding_step<Model::hidden_width>(table.data(), row_table, output.data(),
                                                                          rows, stream_.get()));
    } else if (backend_.programs().window_capturing() || backend_.programs().cohort_capturing()) {
        auto* block = backend_.programs().window_capturing() ? backend_.programs().window_block() : backend_.programs().cohort_block();
        backend_.check(core::enqueue_hip_bf16_embedding_step<Model::hidden_width>(table.data(), block, output.data(),
                                                                          rows, stream_.get()));
    } else if (step) {
        core::enqueue_hip_bf16_embedding_device_row(table, Model::vocabulary, Model::hidden_width, &step->token,
                                                    output, stream_.get());
    } else {
        Model::embed_hip(table, ids, output, stream_.get());
    }
    backend_.rms(output.data(), gain.data(), output.data(), rows);
#else
    if (backend_.programs().window_capturing()) {
        // A captured verify window reads its ids from the window block (row r = the window's id r).
        backend_.check(cuda::core::step_inputs::enqueue(backend_.programs().window_block(),
            cuda::core::step_inputs::Linear{{lane_anchor_.data(), lane_ids_.data()}}, stream_.get()));
        backend_.check(Model::embed_cuda(table.data(), gain.data(), lane_ids_.data(), output.data(), rows,
                                                    stream_.get()));
        return;
    }
    if (!step) {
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
void ResidentDecoder<Binding>::project_cuda_cohort_scores(const float* input, unsigned rows, std::span<float> logits, bool tensor_batch) {
    if (try_project_batched_head(input, rows, logits)) return;
    const bool packed_head = has_tensor_head();
    if (packed_head && (tensor_batch || tensor_head_w8a8(rows) || lowprec::resident_projection::reuse_row_weights()) &&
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
                     logits.subspan(::strix::head::logit_row_offset(row, kLogitPitch), Model::output_vocabulary), true);
    note_resident_head(ResidentHeadPath::per_row, rows, rows);
}
#endif

#if !defined(__HIPCC__)
template <class Binding>
void ResidentDecoder<Binding>::project_resident_verify_head(const float* input, unsigned rows, std::span<float> scores) {
    if (try_project_batched_head(input, rows, scores)) return;
    static const bool batch = envcfg::flag("STRIX_RESIDENT_VERIFY_HEAD_ROWS", false, EnvFlagMatch::exact);
    if (has_tensor_head() && (batch || tensor_head_w8a8(rows) || lowprec::resident_projection::reuse_row_weights()) &&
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
                     scores.subspan(row * kLogitPitch, Model::output_vocabulary), true);
}
#endif

template <class Binding>
void ResidentDecoder<Binding>::project_head(const float* input, std::span<float> row_scores, bool softcap, unsigned rows) {
    const auto stream = stream_.get();
    if (rows == 0U || (softcap && rows != 1U) || row_scores.size() / Model::output_vocabulary < rows)
        throw std::invalid_argument("invalid head projection rows");
    if (project_tensor_head(input, rows, row_scores, Model::output_vocabulary, softcap)) return;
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
#endif
}

template <class Binding>
unsigned ResidentDecoder<Binding>::append(AppendState& state, std::span<const unsigned> ids, bool pick_next,
                              std::span<float> host_logits, ResidentAppendKind kind,
                              std::span<unsigned> verify_top, const session::EmbedSplice* splice,
                              bool scores_read, std::span<float> gate_head_scores) {
    static_assert(std::is_same_v<unsigned, std::uint32_t>);
    const auto rows = static_cast<unsigned>(ids.size());
    const auto elements = ids.size() * Model::hidden_width;
    const auto embeddings = embeddings_.span().first(elements);
    reserve_staged_logits(host_logits.size());
    settle_pending_scores(pick_next && verify_top.size() <= 1U);
    const auto context = kind == ResidentAppendKind::verify ? 0U : state.committed() + rows;
    select_lowbit_arithmetic(kind, context, 1U, rows);
    const bool multi_pick = verify_top.size() > 1U;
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
    const bool compact_head = screen_replaced_by_compact(kind, rows);
    // A captured step graph replays its bound head. A change of head drops the graph for recapture.
    bool need_scores = !host_logits.empty() || (has_tensor_head() && scores_read);
#if defined(__HIPCC__)
    // Level 2 keeps the full single-row head for announced score reads and screens unread verify windows in lanes.
    need_scores = need_scores || (verify_lanes_pick_ && scores_read);
    const bool lanes_screened = resident_screened_rows(
        !compact_head && verify_lanes_pick_ && pick_next && multi_pick,
        need_scores, static_cast<unsigned>(verify_top.size()), verify_screen_lanes());
#else
    // A CUDA verify window whose scores nobody reads (no host rows, no announced read) picks every row through the
    // lanes form of the EXACT screened head (cuda/core/head_screened.cuh: lane l is the R=1 head of its row, the
    // incumbent full-head token and status): the plane is read once for the window instead of the full BF16 head
    // once per row. Under the screened-head lever only, like the one-row pick.
    need_scores = need_scores || (kind == ResidentAppendKind::verify && scores_read);
    const bool lanes_screened = resident_screened_rows(
        !compact_head && pick_next && multi_pick && screen_ && head_.reason == HeadReason::lever,
        need_scores || scores_read, static_cast<unsigned>(verify_top.size()), screen_ ? screen_->max_lanes() : 0U);
#endif
    const bool screened = resident_screened_pick(!compact_head && screen_,
                                                 pick_next, multi_pick, need_scores);
    const unsigned slot0 = 0U;
    const bool device_only = decode_step && pick_next && verify_top.empty() && host_logits.empty() && !scores_read &&
        backend_.programs().step_graphs() && reserve_decode_advance(std::span<const unsigned>(&slot0, 1U), !lowbit);
    if (decode_step && (screened != screened_graph_ || device_only != device_picks_graph_)) {
        backend_.programs().abandon_step_capture();
        screened_graph_ = screened;
        device_picks_graph_ = device_only;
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
                const auto head_rows = !verify_top.empty() ? verify_top.size() :
                    (pick_next ? std::size_t{1} : host_logits.size() / Model::output_vocabulary);
                const auto tail = hidden.last(head_rows * Model::hidden_width);
                const auto count = static_cast<unsigned>(head_rows);
                if (!gate_head_scores.empty() &&
                    ((tensor_head_w8a8(count) && project_tensor_head(tail.data(), count, gate_head_scores,
                                                                    static_cast<unsigned>(kLogitPitch), true)) ||
                     (wide_bf16_head(count) && try_project_batched_head(tail.data(), count, gate_head_scores)))) {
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
                    rows_head = try_project_batched_head(tail.data(), count, scores) ||
                        project_tensor_head(tail.data(), count, scores, static_cast<unsigned>(kLogitPitch), true);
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
                    if (!rows_head) project_head(input, row_scores, true);
                    if (pick_next && !multi_pick) greedy.enqueue(row_scores, stream_.get(), !device_only);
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
                // A replayed window program re-ran the captured picks and their pinned reply copy.
                if (backend_.programs().window_replayed()) greedy.replayed(static_cast<unsigned>(verify_top.size()));
                if (decode_step && backend_.programs().step_replayed()) greedy.replayed(1U);
                if (device_only) token = async_decode_.current_tokens().front();
                else if (verify_top.empty()) token = checked_token(greedy, 0U);
                else for (std::size_t row = 0; row < verify_top.size(); ++row)
                    verify_top[row] = checked_token(greedy, row);
            }, [&] {
                embed(ids, embeddings, rows, kind);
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
            }, !verify_top.empty());
    } catch (...) {
        backend_.programs().abandon_capture();
        state.drain_or_poison([&] { device::native::synchronize(stream_.get()); });
        throw;
    }
    if (!host_logits.empty()) std::copy_n(staged_logits_.get(), host_logits.size(), host_logits.data());
    if (screened) {
        // The screened pick skipped the score row; a later score read recomputes it from this head input.
        if (!async_decode_.pending()) pending_scores_ = {hidden_.data() + elements - Model::hidden_width, 1U, logits_.data()};
        note_screened_pick();
    }
#if defined(__HIPCC__)
    if (lanes_screened) ++lanes_picks_;
    if (has_w6_head() && (screened || lanes_screened))
        note_resident_head(ResidentHeadPath::screened, screened ? 1U : static_cast<unsigned>(verify_top.size()), 1U);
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
void ResidentDecoder<Binding>::bind_slot_tapes() {
    const auto per_slot = static_cast<std::size_t>(slot_tape_elements());
    if (per_slot == 0U || slots_.size() < 2U) return;
    const auto needed = per_slot * (slots_.size() - 1U);
    for (std::size_t slot = 1; slot < slots_.size(); ++slot)
        if (const auto* state = slots_[slot]->active_state(); state && state->staged())
            throw std::logic_error("bind resident slot tapes outside a staged append");
    std::unique_ptr<device::native::Buffer<float>> replacement;
    if (!slot_tapes_ || slot_tapes_->span().size() < needed) {
        replacement = std::make_unique<device::native::Buffer<float>>(needed);
        backend_.programs().invalidate_window_graphs();
    }
    auto& tape = replacement ? *replacement : *slot_tapes_;
    for (std::size_t slot = 1; slot < slots_.size(); ++slot)
        slots_[slot]->bind_convolution_tape(tape.span().subspan((slot - 1U) * per_slot, per_slot),
                                            max_verify_rows());
    if (replacement) slot_tapes_ = std::move(replacement);
}

template <class Binding>
void ResidentDecoder<Binding>::mixed_pass(std::span<const ::strix::session::SlotRows> lanes, std::span<const std::uint32_t> ids,
                std::span<std::uint32_t> top, [[maybe_unused]] bool reads_scores,
                std::span<const std::span<const std::uint32_t>> stops, std::span<std::uint32_t> keep,
                std::span<float> retained_scores, bool whole_round,
                std::span<std::uint32_t> usable, std::span<std::uint32_t> accepted) {
    const bool resident = !usable.empty();
    const bool resident_sampled = resident && reads_scores;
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
            tap_rows += mixed_verify_tap_rows(slots_.at(lane.slot)->state().committed(), lane.rows, capacity);
        }
    }
    if (mixed_preview_ && mixed_preview_->pending()) {
        const auto start = stamp();
        if (resident && whole_round && consume_mixed_preview(lanes, ids, top, stops, keep, usable, accepted)) {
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
        validate_inputs(state, ids.subspan(at, lane.rows), {});
        at += lane.rows;
        const ::strix::session::KvAppendChunk chunk{state.committed(), lane.rows};
        stage_cohort_group(lane.slot, state, chunk);
        groups_.push_back({&state, chunk});
        includes_slot0 = includes_slot0 || lane.slot == 0U;
    }
    if (includes_slot0 && cohort_tap_rows_ == 0U && !draft_taps_.span().empty()) slot0_taps_stale_ = true;
    const auto embeddings = embeddings_.span().first(std::size_t{rows} * Model::hidden_width);
    const auto hidden = hidden_.span().first(embeddings.size());
    const auto score_storage = retained_scores.empty() ? logits_.span() : retained_scores;
    const auto logits = score_storage.first(std::size_t{rows} * kLogitPitch);
#if defined(__HIPCC__)
    // The aggregate may exceed the solo verify width. Every query still
    // needs the solo verify attention geometry.
    constexpr auto kind = ResidentAppendKind::verify;
#else
    const auto kind = rows <= kMaxVerifyRows ? ResidentAppendKind::verify : ResidentAppendKind::decode;
#endif
    pass_ids_.assign(ids.begin(), ids.end());
    select_lowbit_cohort(groups_, rows);
#if defined(__HIPCC__)
    const bool lanes_screened = Model::served_pass_screened(served_lanes_pick_, reads_scores,
        screen_replaced_by_compact(ResidentAppendKind::decode, rows), rows, rows, screen_ ? screen_->max_lanes() : 0U);
#else
    const bool lanes_screened = resident_screened_rows(
        mixed_screened_head_enabled() && screen_ && head_.reason == HeadReason::lever &&
            !(weights_.compact_head_bound() && backend_.lowbit_chunk()),
        reads_scores, rows, screen_ ? screen_->max_lanes() : 0U);
#endif
    const auto width = dense_policy_.graph_width(rows, mixed_program_width(lanes, rows, kind, resident));
    const auto bucket = width == 0U ? rows : width;
    const auto cohort_width = width == 0U ? rows : 0U;
    auto* graphs = width == 0U ? nullptr : &backend_.programs().mixed_graphs(mixed_verify_rows_);
    const auto captures_before = graphs ? graphs->instantiations() : 0U;
    bool graphed = false;
    auto* draft = whole_round && prefix && (!reads_scores || resident_sampled) ? speculative_round_draft_ : nullptr;
    ResidentRoundInputs sampled_inputs{};
    std::uint64_t draft_key = 0U;
    bool repair_tapes = false;
    if (draft && !speculative_round_allocation_failed_ && admits_speculative_round()) {
        try {
            if (resident_sampled) {
                if (bucket <= exec::kCohortTableMaxRows) {
                    if (!sampled_input_reply_) sampled_input_reply_.emplace(exec::kCohortTableMaxRows);
                    sampled_inputs = draft->enqueue_sampled_inputs();
                    draft_key = reinterpret_cast<std::uintptr_t>(sampled_inputs.picks);
                }
            } else {
                draft_key = draft->prepare(lanes, ids, resident);
            }
            if (draft_key != 0U && bucket <= exec::kCohortTableMaxRows) {
                if (!speculative_round_graph_)
                    speculative_round_graph_.emplace(stream_.get(), std::min(max_mixed_rows(), exec::kCohortTableMaxRows));
                if (speculative_round_graph_->native_reply()) greedy_.reserve_device_only();
                if (!resident_sampled) repair_tapes = prepare_speculative_histories(lanes);
            }
        } catch (const std::runtime_error& error) {
            if (resident_sampled) resident_sampled_launch_failed_ = true;
            else speculative_round_allocation_failed_ = true;
            draft_key = 0U;
            profile::record_decline({"serve-speculative-round", "capture", "eager", profile::DeclineOrigin::backend,
                "model=" + std::string(Model::model_id), error.what()}, std::cerr);
            std::fprintf(stderr, "%s speculative round setup declined: %s\n", Model::short_name, error.what());
        }
    }
    // The speculative continuation can consume the just-written taps. Only
    // drop tap nodes from programs with no writable tap row or continuation.
    const bool store_taps = !cheap_mixed_verify_ || tap_rows != 0U || draft_key != 0U;
    Forward forward(backend_, workspace(nullptr, store_taps));
    serve::SpeculativeRoundGraph::Submission speculative{};
    const auto output = [&](const exec::CohortTableRow* resident_table = nullptr, bool device_only = false,
                            bool decide_prefix = true) {
        // Batched head (mixed_graph): the mixed pass's picks are read as tokens only (the shared decoder accepts on
        // ids), so every row picks through the lanes form of the EXACT screened head (one plane read for the pass,
        // each row bitwise its one-row token, as decode_cohort) instead of one full BF16 head read per row.
        if (lanes_screened) {
            enqueue_screened_rows(hidden.data(), rows, greedy_, !device_only);
        } else {
#if defined(__HIPCC__)
            project_head_rows(hidden.data(), rows, logits);
#else
            project_cuda_cohort_scores(hidden.data(), rows, logits, true);
#endif
            greedy_.enqueue_rows(logits, rows, kLogitPitch, stream_.get(), !device_only);
        }
        if (prefix && decide_prefix && !resident_sampled)
            mixed_greedy_prefix_->enqueue(lanes.size(), greedy_, stream_.get(), resident_table);
    };
    const auto pick = [&](unsigned row) {
        if (speculative.launched && speculative_round_graph_->native_reply()) return speculative_round_graph_->pick(row);
        return greedy_.token(row);
    };
    const auto stage_start = stamp();
    Clock::time_point submitted_at, wait_start, wait_end;
    AppendState::stage_batch(backend_.programs(), std::span<const typename AppendState::StagedGroup>(staged_groups_), [&] {
        submitted_at = stamp();
        if (draft_key != 0U) {
            speculative = submit_speculative_round(lanes, ids, bucket, kind, cohort_width, lanes_screened,
                draft_key, repair_tapes, resident, sampled_inputs, [&](const exec::CohortTableRow* table) {
                    run_mixed_program(forward, bucket, kind, cohort_width, table);
                }, output);
            if (speculative.launched) {
                greedy_.replayed(rows);
                if (!resident_sampled) draft->submitted(resident);
                return;
            }
        }
        if (graphs) graphed = mixed_program(lanes, width, kind, forward, *graphs, store_taps);
        if (!graphed) {
            forward.run_batch(groups_, rows, embeddings, hidden, [&] {
                embed(pass_ids_, embeddings, rows, kind, rows);
            });
        }
        output();
    }, [&] {
        for (unsigned r = 0; r < rows; ++r) (void)checked_pick(pick(r));
    }, {}, [&] {
        wait_start = stamp();
        if (speculative.launched) {
            backend_.programs().finish_speculative_round([&] { return speculative_round_graph_->wait_reply(); });
        } else {
            backend_.programs().finish();
        }
        wait_end = stamp();
    });
    for (unsigned r = 0; r < rows; ++r) top[r] = pick(r);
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
            mixed_greedy_prefix_->read_resident(lanes, top, accepted, keep, usable);
            if (repair_tapes) speculative_round_keeps_.assign(keep.begin(), keep.end());
            if (mixed_preview_ && mixed_preview_->pending()) mixed_preview_->expect(top, keep);
        } else {
            std::ranges::fill(keep, 1U);
            std::ranges::fill(usable, 1U);
            if (draft_key != 0U) {
                resident_round_launch_failed_ = true;
                profile::record_decline({"serve-resident-round-inputs", "on", "off", profile::DeclineOrigin::backend,
                    "model=" + std::string(Model::model_id), "target graph unavailable"}, std::cerr);
                std::fprintf(stderr, "%s resident round inputs declined: target graph unavailable\n", Model::short_name);
            }
        }
        speculative_round_draft_->finish_resident_inputs(lanes, usable, speculative.launched);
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
    if (lanes_screened) {
        pending_scores_ = {hidden.data(), rows, logits.data()};  // a score read projects from hidden_ (materialize)
        note_resident_head(ResidentHeadPath::screened, rows, 1U);
        ++mixed_screened_;
    }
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
            if (trace && speculative.full_step_nodes != 0U)
                std::fprintf(stderr, "strix-decode-graph/v1 model=%s route=hip-full-step width=%u "
                    "lanes=%zu rows=%u nodes=%llu capture=%u resident_inputs=%u\n",
                    Model::short_name, bucket, lanes.size(), rows,
                    static_cast<unsigned long long>(speculative.full_step_nodes),
                    unsigned{speculative.captured}, unsigned{resident});
            else if (trace)
                std::fprintf(stderr, "strix-decode-graph/v1 model=%s route=speculative-bucket width=%u "
                    "lanes=%zu rows=%u forward_capture=%u continuation_capture=%u eager_target=%u\n",
                    Model::short_name, bucket, lanes.size(), rows, unsigned{speculative.captured},
                    unsigned{speculative.continuation_captured}, unsigned{speculative.eager_target});
        }
    }
    ++mixed_passes_;
    if (graphed) mixed_slot_work_.h2d_bytes += std::size_t{width} * sizeof(exec::CohortTableRow);
    mixed_slot_work_.d2h_bytes += std::size_t{rows} * sizeof(std::uint32_t);
    if (graphs && graphs->instantiations() != captures_before) ++mixed_slot_work_.captures;
    else if (graphed) ++mixed_slot_work_.replays;
    if (graphed && mixed_graphed_++ == 0U)
        std::fprintf(stderr, "%s %s mixed program width=%u rows=%u lanes=%zu\n", Model::short_name,
                     Backend::kBackendHip ? "HIP" : "CUDA", width, rows, lanes.size());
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
            const auto owner = std::ranges::find_if(slots_, [&](const auto& slot) {
                return slot->active_state() == prefix.state;
            });
            if (owner == slots_.end()) throw std::logic_error("mixed prefix has no resident slot");
            const auto slot = static_cast<unsigned>(owner - slots_.begin());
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
bool ResidentDecoder<Binding>::prepare_speculative_histories(std::span<const ::strix::session::SlotRows> lanes) {
    for (const auto& group : staged_groups_)
        if (!group.state->admits_resident_tape(group.chunk, group.history_checkpoint, group.kv_checkpoint))
            return false;
    const bool staged = stages_speculative_bucket();
    bool rebind = false;
    if (staged) {
        speculative_round_graph_->reserve_history();
        speculative_round_history_views_.resize(lanes.size());
    } else {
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
        if (staged) speculative_round_history_views_[i] = speculative_round_histories_[slot].plan->view();
    }
    if (rebind && !staged) ++speculative_round_history_epoch_;
    return true;
}

}  // namespace strix::serve
