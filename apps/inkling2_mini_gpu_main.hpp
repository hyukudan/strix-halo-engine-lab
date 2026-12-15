#pragma once

#include "inkling2_mini_cli.hpp"
#if defined(STRIX_INKLING2_MEDIA)
#include "inkling2_mini_media.hpp"
#endif
#include "strix/session/kv_form_matrix.hpp"

#include "inkling2/inkling2_mini_prefill_rows.hpp"
#include "serve/expert_calibration.hpp"
#include "inkling2/inkling2_mini_resident_model.hpp"
#if defined(STRIX_INKLING2_STEP_PROGRAM)
#include "inkling2/inkling2_mini_program_cuda.hpp"
#endif
#include "inkling2/inkling2_mini_drafters.hpp"
#include "inkling2/inkling2_mini_multipliers.hpp"
#include "inkling2/inkling2_mini_verify_cost.hpp"
#include "inkling2/inkling2_mini_draft_model.hpp"
#include "spec/verify/resident_block_pass.hpp"
#include "inkling2/inkling2_mini_weight_device.hpp"
#include "strix/env_flags.hpp"
#include "strix/profile/decline.hpp"
#include "strix/serve/inkling2_chat_input.hpp"
#include "strix/serve/scl_quality_lever.hpp"
#include "strix/session/cli_output.hpp"
#include "strix/session/kv_form_matrix.hpp"
#include "strix/session/embed_splice.hpp"
#include "strix/session/kv_form_matrix.hpp"
#include "strix/spec/draft/drafter_source.hpp"
#include "strix/spec/verify/engine_target.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>

namespace strix::inkling2::cli {

// Prefill chunk rows and tail rule: the one schedule of the command line and the server (mini_prefill_schedule in
// src/inkling2/inkling2_mini_schedule.hpp, with the STRIX_INKLING_PREFILL_TAIL switch). Its chunk is the declared rows
// per backend and profile (inkling2::mini_cli_prefill_rows); the profile's own value is applied after parsing.
#if defined(__HIPCC__)
inline constexpr bool kMiniHipSchedule = true;
#else
inline constexpr bool kMiniHipSchedule = false;
#endif

// HIP grouped MoE decode of the command line: ONE binder for generation and the gate, the same shared switch and
// pretile resolver as strix-serve (make_mini_hip_cohort), so the receipt's grouped identity is what runs.
struct CliGroupedMoeRequest {
    bool wide = false;          // tier row STRIX_INK_WIDE_GROUPED_MOE (FAST default on HIP RDNA3)
    bool register_arm = false;  // =wmma
    lowprec::HipGroupedFp16 fp16 = lowprec::HipGroupedFp16::off;
    std::string_view device;
    // CUDA: the tier and its `all` request, for the shared rule (serve::ResidentArithmeticPolicy::bind_cuda_grouped_switch).
    profile::Name profile = profile::Name::standard;
    bool cuda_fixed = false;
    bool cuda_fixed_bound = false;  // the switch / regime bound it (cli::Options::cuda_fixed_grouped_bound)
    bool step = false;          // the decode-step gate already bound its grouped capability
    bool route_ok = true;       // no MoE route override (route prune, integer MoE decode)
};

inline CliGroupedMoeRequest cli_grouped_moe_request(const profile::Resolution& tier, lowprec::HipGroupedFp16 fp16, std::string_view device,
                                                    bool cuda_fixed_bound) {
    return {.wide = mini_wide_grouped_moe(tier), .register_arm = mini_hip_register_grouped_moe(tier), .fp16 = fp16,
            .device = device, .profile = tier.profile, .cuda_fixed = mini_cuda_fixed_grouped_moe(tier),
            .cuda_fixed_bound = cuda_fixed_bound, .step = false,
            .route_ok = !mini_route_prune(tier) && mini_integer_selection(tier).decode_moe == MiniIntegerMode::off};
}

// The command line runs strix-serve's fixed CUDA FAST image (the resolution holds `all` after
// mini_bind_cuda_fixed_grouped and the command line kept it): every row goes through the resident decoder (no step
// program, no plain-row program: their MoE is packed R1), the arithmetic policy is the served one.
inline bool mini_cli_binds_fixed_grouped_moe(const profile::Resolution& tier, bool cuda_fixed_bound) {
    return !kMiniHipSchedule && mini_cuda_fixed_grouped_moe(tier) && cuda_fixed_bound;
}

inline serve::ResidentArithmeticPolicy mini_cli_arithmetic(const profile::Resolution& tier, bool cuda_fixed_bound) {
    return mini_cli_binds_fixed_grouped_moe(tier, cuda_fixed_bound)
        ? serve::ResidentArithmeticPolicy::bound(tier.profile, false, true)
                                                  : serve::ResidentArithmeticPolicy{};
}

inline lowprec::ExpertBatchDecodeCapability bind_cli_hip_moe_fp16(lowprec::ExpertBatchDecodeCapability grouped,
        lowprec::HipGroupedFp16 requested, std::string_view device) {
#if defined(__HIPCC__)
    if (requested == lowprec::HipGroupedFp16::off) return grouped;
    const auto* bound = strix::device::hip_bound();
    return lowprec::bind_hip_grouped_fp16(grouped, requested, bound ? bound->visible.arch : device, std::cerr);
#else
    (void)requested;
    (void)device;
    return grouped;
#endif
}

inline lowprec::ExpertBatchDecodeCapability bind_cli_hip_grouped_moe(MiniResidentDecoder& decoder,
        const CliGroupedMoeRequest& request, bool packed_decode) {
    lowprec::ExpertBatchDecodeCapability bound_grouped{};
#if defined(__HIPCC__)
    if (request.wide) {
        const auto* bound = device::hip_bound();
        const auto arch = bound ? bound->visible.arch : request.device;
        const auto grouped = request.register_arm ? lowprec::hip_register_decode_capability(arch)
            : lowprec::expert_batch_decode_capability(lowprec::capabilities(lowprec::device_for_gfx(arch)));
        if (request.register_arm && !grouped.register_wmma)
            throw std::invalid_argument("STRIX_INK_WIDE_GROUPED_MOE=wmma requires HIP gfx1151");
        const char* wide_text = envcfg::text(serve::kHipWideGroupedSwitch.data());
        const auto decision = serve::resolve_hip_grouped_switch(true, wide_text,
            {.backend = "hip", .grouped_device = grouped.min_rows != 0U, .packed_route = packed_decode});
        if (!decision.grouped)
            serve::report_hip_moe_default(decision, serve::kHipWideGroupedSwitch, "fast-default",
                                          profile::DeclineOrigin::backend, std::cerr);
        if (decision.grouped && grouped.min_rows == 0U)
            throw std::invalid_argument("STRIX_INK_WIDE_GROUPED_MOE requires an RDNA3 or RDNA3.5 HIP device");
        if (decision.grouped && !packed_decode)
            throw std::invalid_argument("STRIX_INK_WIDE_GROUPED_MOE requires packed HIP decode");
        if (decision.grouped) {
            // The command line's one session slot is resident before the image: nothing left to reserve.
            const auto slot = decoder.slot_bytes();
            decoder.set_wide_expert_batch_decode(grouped, serve::hip_pretile_kv_reserve(slot, slot, 1U, 0U));
        }
        std::cerr << serve::require_hip_moe_arm(decoder.hip_moe_receipt(), wide_text,
                                                serve::explicit_switch(envcfg::text(serve::kHipPretileSwitch.data())))
                  << '\n';
        if (decision.grouped) std::cerr << "Inkling grouped MoE " << grouped.identity() << '\n';
        if (decision.grouped) bound_grouped = grouped;
    }
#else
    (void)packed_decode;
    // CUDA FAST with STRIX_CUDA_FAST_GROUPED_MOE=1: the plain command line binds the same width-independent image as
    // strix-serve (serve == CLI identity). Switch off: unchanged (no grouped binding outside the decode-step gate).
    const auto arithmetic = serve::ResidentArithmeticPolicy::bound(request.profile, false, request.cuda_fixed_bound);
    if (!request.step && request.cuda_fixed && arithmetic.cuda_fixed_grouped) {
        auto grouped = arithmetic.bind_expert_batch_decode(arithmetic.bind_cuda_grouped_switch(request.wide,
            request.cuda_fixed, envcfg::text(serve::kHipWideGroupedSwitch.data()), request.route_ok,
            mini_integer::device_caps(), kMiniWideGroupedMoe, std::cerr), kMiniWideGroupedMoe, std::cerr);
        if (grouped.min_rows != 0U) {
            const auto& weights = decoder.step_program_weights();
            grouped = lowprec::bind_resident_expert_batch_decode(grouped,
                std::max({1U, decoder.max_slot_window(), decoder.max_mixed_rows()}),
                kPhysicalLayers * (weights.has_alternate_experts() ? 2U : 1U),
                [&](unsigned image) { return weights.expert_format(image % kPhysicalLayers, image >= kPhysicalLayers); },
                kMiniWideGroupedMoe, std::cerr);
        }
        if (grouped.min_rows != 0U) {
            decoder.set_wide_expert_batch_decode(grouped);
            // As strix-serve: a one-row prompt chunk or tail stays on the same tile (no packed R1 prefill row).
            if (grouped.cuda_fixed) decoder.keep_prefill_grouped();
            std::cerr << "Inkling grouped MoE " << grouped.identity() << '\n';
            bound_grouped = grouped;
        }
    }
#endif
    // TURBO FP16 trait (off by default): rebinds the bound grouped capability.
    if (const auto fp16 = bind_cli_hip_moe_fp16(bound_grouped, request.fp16, request.device); fp16.uses_hip_fp16()) {
        const auto slot = decoder.slot_bytes();
        decoder.set_wide_expert_batch_decode(fp16, serve::hip_pretile_kv_reserve(slot, slot, 1U, 0U));
        return fp16;
    }
    return bound_grouped;
}

class DeviceCliDecoder final : public serve::SerialGenerationDecoder {
public:
    DeviceCliDecoder(const serve::SerialGenerationLoad& load, bool step_graphs, weight::RoleStorage storage,
                     const char* dspark,
                     moe_core::grouped_w4a4::Activations moe_w4a4 = moe_core::grouped_w4a4::Activations::bf16,
                     bool combine_image = false, bool prepared_round_fold = false, bool narrow_experts = false,
                     bool controller_one_plane = false, bool attn_projected_bias = false, bool screened_head = false,
                     unsigned verify_rows = 0U, MiniLowBitRows lowbit = {}, bool plain_program = false,
                     const char* dflash = nullptr, bool block_wins_ties = false, bool decode_split = false,
                     MiniIntegerSelection integer = {}, profile::Name tier = profile::Name::standard,
                     unsigned dense_a4w4 = 0U, kv::Form kv_form = kv::Form::bf16, unsigned kv_host_tail_rows = 0U,
                     bool sp3_experts = false, bool route_prune = false, bool kv_paged = false,
                     MiniTensorWeights tensor_formats = {},
                     weight::microscaled::Nvfp4ScaleSearch narrow_policy = weight::microscaled::Nvfp4ScaleSearch::mse_radius2,
                     const std::filesystem::path& affine_dir = {}, bool fp8_attention = false,
                     bool block_scaled_moe_decode = false, bool block_scaled_moe_column = false,
                     bool served_block_verify = false,
                     bool expert_width_route = false, std::string_view cost_device = {},
                     CliGroupedMoeRequest grouped_moe = {}, const profile::Lookup& tier_env = {},
                     bool route_ksplit = false, std::string_view hip_decode_wmma_unset = "0",
                     spec::AdaptiveDraftPolicy adaptive_draft = {}, [[maybe_unused]] bool decode_step_attention = false,
                     const dflash_rot_lut::PackRequest& dflash_rot_lut = {}, bool decode_split_explicit = false)
        : decoder_(load.checkpoint, load.positions, load.prefill_chunk, load.packed_decode, step_graphs, storage,
                   load.verify_rows, dspark != nullptr || dflash != nullptr || load.scl, 1U, load.prefill_tail, narrow_experts, controller_one_plane, false, lowbit, 0U,
                   load.verify_rows > kMiniMaxVerifyRows &&
                       mini_verify_limit(load.packed_decode) == kMiniWideVerifyRows, false, kv_form,
                   kv_host_tail_rows, sp3_experts, 0U, 0U, kv_paged, tensor_formats,
                   narrow_policy, affine_dir, false, false, expert_width_route),
          projected_bias_(attn_projected_bias), block_wins_ties_(block_wins_ties),
          served_block_verify_(served_block_verify), tier_(tier), adaptive_draft_(std::move(adaptive_draft)) {
        if (tensor_formats.attention() && (integer.active() || dense_a4w4 != 0U))
            throw std::invalid_argument("choose one attention projection format");
        decoder_.set_integer_projection(integer, tier);
        decoder_.bind_history_repair(tier);  // one lane: the served C1 resolver and commit route
        decoder_.set_request_expert_weights(expert_width_route);
        // The fixed CUDA FAST image binds strix-serve's arithmetic policy (a width-dependent dense band declines).
        decoder_.bind_dense_profile(tier, kMiniCudaDenseBands, cost_device,
            !kMiniHipSchedule && grouped_moe.cuda_fixed
                ? serve::ResidentArithmeticPolicy::bound(tier, false, grouped_moe.cuda_fixed_bound)
                                                        : serve::ResidentArithmeticPolicy{});
        bind_cli_hip_grouped_moe(decoder_, grouped_moe, load.packed_decode);
#if defined(__HIPCC__)
        decoder_.step_program_backend().bind_hip_attention_profile(tier, {}, hip_decode_wmma_unset);
#else
        static_cast<void>(hip_decode_wmma_unset);
        if (decode_step_attention || serve::resident_cuda_decode_attention_requested(tier, tier_env)) {
            const bool supports_split = serve::resident_cuda_row_split_kv(kv_form, kv_paged, kv_host_tail_rows != 0U,
                                                                         decode_step_attention);
            const auto attention = serve::resolve_resident_cuda_decode_attention(tier, supports_split, tier_env,
                                                                                decode_step_attention, &std::cerr);
            decoder_.step_program_backend().bind_cuda_decode_attention(attention, supports_split, kv_paged,
                                                                      decoder_.max_mixed_rows(), load.positions);
            std::cerr << "strix-cuda-decode-attention/v1 scan=" << attention.identity() << '\n';
        }
#endif
        const auto levers = configure_mini_decoder(decoder_, moe_w4a4, combine_image, prepared_round_fold,
                                                   attn_projected_bias, screened_head, verify_rows, route_prune,
                                                   dense_a4w4, fp8_attention, block_scaled_moe_decode,
                                                   tier == profile::Name::turbo, route_ksplit, block_scaled_moe_column);
        std::cerr << "Inkling dense_a4w4 " << (levers.dense_a4w4 ? dense_a4w4 : 0U) << '\n';
        if (route_prune) std::cerr << "Inkling route_prune " << kMiniRoutePrune << '\n';
        require_mini_calibrated_cli_slot(lowbit, decoder_.slot_bytes());
        if (kv_host_tail_rows != 0U)
            std::cerr << "kv_placement=device+mapped-host host_tail_rows=" << kv_host_tail_rows
                      << " host_kv_bytes=" << decoder_.slot_host_kv_bytes() << '\n';
        std::cerr << "Inkling down_image " << mini_down_image_name(levers.down_image, combine_image) << '\n';
        std::cerr << "Inkling prepared_round_fold " << mini_round_fold_name(levers.prepared_round_fold, prepared_round_fold)
                  << '\n';
        std::cerr << "Inkling verify_rows " << mini_verify_rows_name(levers.verify_rows, verify_rows);
        if (load.verify_rows > 1U) std::cerr << " window_rows " << decoder_.max_verify_rows();
        std::cerr << '\n';
        // The shared engine multipliers that bind to the decoder itself, before a drafter or a program records its
        // head: STRIX_PAGED_KV_MODE is refused by name (no paged reader on this decoder), STRIX_ROT_LUT_PACK binds
        // the pack's vocabulary head on HIP (the other stage classes are declined by record), and the block drafter
        // gets its rot-lut images (--dflash-rot-lut, or the pack beside the drafter) and shortlist head rows.
        static_cast<void>(mini_require_paged_kv(tier_));
        mini_bind_rot_lut_head(decoder_,
            mini_bind_rot_lut_pack(load.checkpoint, tier_, std::cerr, kMiniBuildBackend == "hip"), std::cerr);
        mini_bind_draft(decoder_, dflash_rot_lut, dflash ? std::filesystem::path(dflash) : std::filesystem::path{}, tier,
                        std::cerr);
        if (dspark) drafter_.emplace(decoder_, load.positions, dspark);
        // The block-diffusion drafter (--dflash DIR): the shared device forward over the same tap plane.
        if (dflash) {
            dflash_ = std::make_unique<MiniResidentDFlash>(MiniDFlashTarget{decoder_}, dflash, tier,
                strix::spec::dflash::BlockSplitQualification{}, 1U, 0U, 0U, tier_env);
            std::cerr << "inkling2 drafter dflash block " << dflash_->config().block << " layers "
                      << dflash_->config().layers << " window " << dflash_->config().window << " selector top-k "
                      << dflash_->config().selector_top_k << '\n';
        }
        bind_multipliers(load);
#if defined(STRIX_INKLING2_STEP_PROGRAM)
        // The speculator's one-row steps on the CUDA step program (the program route's forms and fusion) over this
        // decoder's own state: same KV / histories / DSpark taps, so drafting passes on the resident verify windows
        // continue from it. The program binds the same loaded expert image as resident decode.
        // Default on (q54: code 132.8 tok/s, prose 0.966 x the plain step program); off switch
        // STRIX_INKLING_PLAIN_ROW_ROUTE=resident keeps every row of the verifying route on the resident decoder.
        // A verifying-route load that cannot draft (token sampling, an embeddings prompt: the shared CLI loads it with
        // speculation off) runs every decode row here too (decode() below). For an embeddings prompt this is a path the
        // program route could not run (it had no embeddings prefill); no device receipt covers it yet.
        const char* row_route = strix::envcfg::text("STRIX_INKLING_PLAIN_ROW_ROUTE");
        if (row_route && std::string_view(row_route) == "resident") plain_program = false;
        // The fold the backend runs (levers), not the request: CUDA declines the default-on fold, so the program stays.
        if (plain_program && !tensor_formats.target() && !integer.active() && !combine_image && !levers.prepared_round_fold) {
            plain_.emplace(decoder_, true, mini_latency_forms(kMiniDefaultForms));
            // The decode split's automatic band row was timed without speculation. With a drafter the split moves the
            // trajectory and the drafter's acceptance with it and measured no gain on short prompts (ink_rtx s4, block
            // drafter, 5 prompts: geometric mean 0.967x), so the automatic band keeps the tier below (EXACT bits) on its
            // one-row steps; an explicit STRIX_INKLING_DECODE_SPLIT=1 stands (e.g. long-context > 8K or qualification).
            const bool split = mini_plain_decode_split_admitted(decode_split, decode_split_explicit, dspark || dflash);
            if (decode_split && !split)
                strix::profile::record_decline({std::string(kMiniDecodeSplit), "1", "0",
                                                strix::profile::DeclineOrigin::conflict, {},
                                                "drafting load: the band row was measured without speculation"},
                                               std::cerr);
            plain_->select_decode_split(split);
            decoder_.set_plain_row_route([this](unsigned token, std::span<float> logits) {
                return plain_->decode(token, logits);
            });
        }
        std::cerr << "inkling2 plain-row route=" << (plain_ ? "program" : "resident") << '\n';
#else
        (void)plain_program;
        (void)decode_split;
        (void)decode_split_explicit;
#endif
        // Calibration statistics (off unless STRIX_CALIB_MOMENTS=FILE): the prompt's attention / output-projection /
        // head input rows accumulate into strix/weight/calib_moments.hpp second moments, written after each prefill.
        if (const char* path = strix::envcfg::text("STRIX_CALIB_MOMENTS"); path && *path) {
            calibration_path_ = path;
            calibration_.emplace();
            decoder_.set_calibration_moments(&*calibration_);
        }
        const bool window_programs_requested = mini_window_programs_requested();
        decoder_.set_window_programs(window_programs_requested);
        if (dspark || dflash) {
            const bool enabled = decoder_.window_programs();
            std::cerr << "inkling2 verify window programs "
                      << (enabled ? "on" : window_programs_requested ? "declined (resident route)" : "off");
            if (enabled) std::cerr << " prewarmed " << decoder_.prewarm_window_programs();
            std::cerr << '\n';
            if (!enabled && window_programs_requested)
                strix::profile::record_decline({"STRIX_INKLING_WINDOW_PROGRAMS", "1", "0",
                                                strix::profile::DeclineOrigin::backend, {},
                                                "resident route: loaded KV, graph or verify form not admitted"},
                                               std::cerr);
        }
        // Diagnostic (off unless STRIX_INKLING_DUMP_TAPS=FILE): at exit, the prompt ids and the committed draft tap
        // plane, the input of the offline drafter acceptance tool (apps/inkling2_mini_dflash_accept.cpp).
        if (const char* path = strix::envcfg::text("STRIX_INKLING_DUMP_TAPS"); path && *path) taps_path_ = path;
    }

    [[nodiscard]] std::uint32_t resident_paged_kv_slots() const {
        std::uint64_t device_limit = 0;
#if defined(__HIPCC__)
        if (const auto* bound = device::hip_bound()) device_limit = bound->budget.device_bytes;
#endif
        const auto memory = device::native::memory_info();
        return serve::ResidentKvBudget{device_limit, 0U, 1U}
            .plan(memory.free, memory.total, decoder_.slot_footprint(false), 0U).slots;
    }

    // Receipt of the verify window programs over the run: equal to the load line's prewarmed count when no width was
    // captured inside the decode.
    ~DeviceCliDecoder() override {
        if (decoder_.window_programs())
            std::cerr << "inkling2 verify window programs captured " << decoder_.window_program_captures() << '\n';
        resident_owner_.report(adaptive_draft_.enabled() ? "adaptive" : can_resident_dflash() ? "dflash" : "dspark");
        if (multipliers_) std::cerr << multipliers_->stats_line() << '\n';
        dump_taps();
    }
    DeviceCliDecoder(const DeviceCliDecoder&) = delete;
    DeviceCliDecoder& operator=(const DeviceCliDecoder&) = delete;

    unsigned prefill(std::span<const unsigned> ids, std::span<float> logits) override {
        // Provenance: the prompt is registered as a window before its rows are captured, every captured row counts
        // against it, and the window closes with the prefill (the packer refuses windows shared with held-out sets).
        if (calibration_) decoder_.set_calibration_window(calibration_->add_window(ids));
        if (!taps_path_.empty() || (multipliers_ && multipliers_->wants_prompt()))
            prompt_ids_.assign(ids.begin(), ids.end());
        // The shortlist head's hot-rare table follows the stream from the prompt on (a no-op while it is not bound).
        if (dflash_) dflash_->observe_prompt_tokens(0U, std::span<const std::uint32_t>(ids.data(), ids.size()));
        const auto next = decoder_.prefill(ids, logits);
        if (calibration_) {
            decoder_.set_calibration_window(std::nullopt);
            calibration_->write(calibration_path_);
            std::cerr << weight::calib::kMomentFileTag << " rows " << ids.size() << " inputs " << calibration_->inputs().size()
                      << " file " << calibration_path_ << '\n';
        }
        // With the lever selected, the observed route: projected-bias appends submitted so far (0: every chunk declined
        // or was not admissible, so the image route ran).
        if (projected_bias_)
            std::cerr << mini_projected_bias_dispatches_line(decoder_.projected_attention_dispatches()) << '\n';
        return next;
    }

    unsigned decode(unsigned token, std::span<float> logits) override {
        // The plain-row route when bound (the step program over this decoder's state), else the resident step.
        return decoder_.decode_committed_row(token, logits);
    }
#if defined(STRIX_INKLING2_STEP_PROGRAM)
    // Sampled rows on the plain-row route: the step program's full-head row sampled on the device (decode_sampled).
    [[nodiscard]] bool samples_on_device() const override {
#if defined(__HIPCC__)
        return true;
#else
        return plain_.has_value() && decoder_.plain_row_applies();
#endif
    }
    std::uint32_t decode_sampled(std::uint32_t token, TokenSampler& sampler, std::uint64_t position) override {
#if defined(__HIPCC__)
        return decoder_.decode_sampled(token, sampler, position);
#else
        return plain_->decode_sampled(token, sampler, position);
#endif
    }
#endif
    unsigned prefill_embedded(std::span<const unsigned> ids, const std::shared_ptr<const session::EmbedTable>& table,
                              std::span<float> logits) override {
        if (!table) return decoder_.prefill(ids, logits);
        const auto run = session::resolve_embed_run(ids, table, {kHiddenWidth});
        return decoder_.prefill_spliced(run.tokens, run.splice, logits);
    }

    [[nodiscard]] bool admits_resident_speculation(const TokenSampler* sampler) const override {
        if ((!dflash_ && !drafter_) || !spec::resident_block_pass_requested(sampler, mini_resident_sampling_tier(tier_),
                                                                           served_block_verify_ && can_resident_dflash()))
            return false;
        const bool admitted = (can_resident_dflash() || (drafter_ && !drafter_->failed())) &&
                              decoder_.admits_resident_draft_verify();
        if (!admitted)
            std::cerr << "strix-resident-draft/v1 effective=off reason=target-window-unavailable\n";
        return admitted;
    }

    exec::ResidentDraftVerifyOutput resident_speculation_step(std::uint32_t anchor, std::uint32_t first,
        std::uint32_t room, std::uint32_t eos, TokenSampler* sampler) override {
        // The resident device round drafts and verifies without the chain arms: the draft multipliers do not run here.
        if (multipliers_)
            multipliers_->decline_route("resident-block", "the resident device round drafts without the chain arms", std::cerr);
        return resident_owner_.step_with_drafters(decoder_, can_resident_dflash() ? dflash_.get() : nullptr,
            drafter_ ? &*drafter_ : nullptr, adaptive_draft_, anchor, first, room,
            std::span(&eos, 1U), sampler, served_block_verify_);
    }

    spec::VerifyTarget* verify_target() override { return &target_; }

    // A new request in the same load (the Q-gate runner): slot 0 and the step graph start fresh (the decoder's
    // rewind, a new slot-0 sequence), and the drafters' context restarts with the new sequence's taps: DSpark on its
    // own when start() sees the new sequence, DFlash here.
    bool rewind() override {
        decoder_.rewind();
        if (dflash_) dflash_->restart_sequence();
        prompt_ids_.clear();
        return true;
    }
    // MoE route tap of the resident decoder (the Q-gate runner's route probes run on its verify windows).
    bool set_route_tap(moe::RouteTap* tap) override {
        decoder_.set_gate_route_tap(tap);
        return true;
    }

    // SCL contrast tap: the draft tap plane's row (recorded when the load asked for SCL) early-exited through the head.
    bool scl_tap_scores(std::uint32_t layer, std::span<float> scores) override {
        return decoder_.tap_scores(layer, scores);
    }

    std::uint32_t max_verify_rows(serve::CliSpeculation) const override {
        return decoder_.max_verify_rows();
    }

    void seed_speculation(spec::BlockDrafter& drafter) const override {
        drafter.seed_verify_shape(mini_verify_shape(decoder_.max_verify_rows()));
    }

    // Both drafters bound under the shared per-regime selector, in the backend's order (mini_arm_order, model data
    // [drafter.policy.block_lead]): the MTP sidecar first (the fallback; the block arm probes without a gate, its pass
    // costs ~1 ms more), or the block arm first with the sidecar probed only while the block arm's drafts are rejected
    // (its tokens per pass at most the row's ceiling). The block arm declares wins_ties from its tier's device receipts
    // (mini_block_arm).
    std::vector<ChainArm> chain_arms(std::uint32_t anchor, std::uint32_t position) override {
        if (drafter_) drafter_->start(anchor, position);
        if (dflash_) dflash_->start(anchor, position);
        auto arms = mini_draft_arms(drafter_ ? &*drafter_ : nullptr, dflash_.get(), block_wins_ties_,
                                    kMiniBuildBackend == "hip");
        if (multipliers_) {
            multipliers_->begin(anchor, position, prompt_ids_);
            multipliers_->apply(arms, dflash_.get());
        }
        return arms;
    }

    spec::ChainDrafter* chain_drafter(std::uint32_t anchor, std::uint32_t position) override {
        spec::ChainDrafter* chain = nullptr;
        if (dflash_) {
            dflash_->start(anchor, position);
            chain = dflash_.get();
        } else if (drafter_) {
            drafter_->start(anchor, position);
            chain = &*drafter_;
        }
        if (chain == nullptr || !multipliers_) return chain;
        multipliers_->begin(anchor, position, prompt_ids_);
        return multipliers_->wrap(chain, chain == dflash_.get());
    }

private:
    // The draft multipliers of this load (inkling2_mini_multipliers.hpp), opt-in: unset, nothing is built and every
    // route is the incumbent. STRIX_BLOCK_DRAFT_BURST / STRIX_PAGED_TRIGRAM_LOOKUP decorate the chain arms of the auto
    // route. The multipliers that bind to the decoder (paged KV refusal, rot-lut pack, drafter images) are bound in
    // the constructor, before the drafters.
    void bind_multipliers(const serve::SerialGenerationLoad& load) {
        auto& owner = multipliers_.emplace(mini_multiplier_request(tier_, "cli", dflash_ ? dflash_->config().block : 0U,
            load.positions, decoder_.max_verify_rows()), std::cerr);
        if (!owner.active()) {
            multipliers_.reset();
            return;
        }
        std::cerr << owner.describe() << '\n';
        // The SCL controller asks for one draft per row through chain_drafter: it reschedules the forward.
        if (load.scl) {
            owner.decline_route("scl", "the SCL controller reschedules the forward", std::cerr);
            multipliers_.reset();
        }
    }

    // File: "INKTAPS1", u32 positions, u32 row width (taps x hidden), u32 prompt ids, u32 0, the prompt ids (u32), then
    // the BF16 tap rows [position][tap][hidden] of every committed position (the generated ids are the CLI's output).
    void dump_taps() noexcept {
        if (taps_path_.empty()) return;
        try {
            const auto taps = decoder_.committed_taps();
            if (taps.empty()) {
                std::cerr << "inkling2 taps dump: no tap plane (the draft taps are captured only with a DSpark drafter)\n";
                return;
            }
            std::vector<std::uint16_t> host(taps.size());
            mini_gpu::copy(host.data(), taps.data(), taps.size_bytes(), mini_gpu::device_to_host, nullptr);
            mini_gpu::synchronize(nullptr);
            const std::array<std::uint32_t, 4> head{static_cast<std::uint32_t>(taps.size() / MiniDSparkTapPlan::width),
                                                    MiniDSparkTapPlan::width,
                                                    static_cast<std::uint32_t>(prompt_ids_.size()), 0U};
            std::ofstream out(taps_path_, std::ios::binary);
            out.write("INKTAPS1", 8);
            out.write(reinterpret_cast<const char*>(head.data()), sizeof(head));
            out.write(reinterpret_cast<const char*>(prompt_ids_.data()),
                      static_cast<std::streamsize>(prompt_ids_.size() * sizeof(std::uint32_t)));
            out.write(reinterpret_cast<const char*>(host.data()), static_cast<std::streamsize>(host.size() * sizeof(std::uint16_t)));
            std::cerr << "inkling2 taps dump positions " << head[0] << " prompt " << head[2] << " file " << taps_path_
                      << (out ? "" : " WRITE FAILED") << '\n';
        } catch (const std::exception& e) {
            std::cerr << "inkling2 taps dump failed: " << e.what() << '\n';
        }
    }

    [[nodiscard]] bool can_resident_dflash() const { return dflash_ && !dflash_->failed(); }

    MiniResidentDecoder decoder_;
    spec::EngineVerifyTarget<MiniResidentDecoder> target_{decoder_};
    std::optional<MiniResidentDSpark> drafter_;
    std::unique_ptr<MiniResidentDFlash> dflash_;
    std::optional<spec::multipliers::DraftMultipliers> multipliers_;  // unset: both draft multipliers off
    spec::ResidentBlockOwner resident_owner_;
#if defined(STRIX_INKLING2_STEP_PROGRAM)
    std::optional<MiniCudaProgramDecoder> plain_;  // after decoder_: destroyed first (it holds the decoder)
#endif
    std::optional<weight::calib::MomentSet> calibration_;
    std::string calibration_path_;
    std::string taps_path_;
    std::vector<std::uint32_t> prompt_ids_;
    bool projected_bias_ = false;
    bool block_wins_ties_ = false;
    bool served_block_verify_ = false;
    profile::Name tier_;
    spec::AdaptiveDraftPolicy adaptive_draft_;
};

inline void bind_startup_expert_image(Options& options, std::string_view arch) {
#if defined(__HIPCC__)
    if (const auto* bound = device::hip_bound()) arch = bound->visible.arch;
#endif
    if (options.weights.tier.backend != "hip" || options.weights.tier.startup_device == arch) return;
    // The startup ladder rows decide with the device named, as strix-serve (mini_bind_hip_startup_device): the expert
    // image cell and the grouped MoE FAST default (recorded so the receipt and the binding below read what runs).
    const bool engaged = mini_wide_grouped_moe(options.tier);
    bool wide = engaged;
    const bool overrides = mini_route_prune(options.tier) ||
                           mini_integer_selection(options.tier).decode_moe != MiniIntegerMode::off;
    const auto resolved = mini_bind_hip_startup_device(options.weights, arch, wide, overrides, std::cerr);
    if (const auto* coda = resolved.find(kMiniExpertsNvfp4)) mini_record_decode_entry(options.tier, *coda);
    if (wide && !engaged)
        if (const auto* grouped = resolved.find(kMiniWideGroupedMoe)) mini_record_decode_entry(options.tier, *grouped);
    if (const auto* wmma = resolved.find(attn::HipDecodeWmma::identity)) mini_record_decode_entry(options.tier, *wmma);
}

inline void run_gate(const char* checkpoint, Options& options, std::span<const session::HeadGateWindow> windows,
                     weight::WeightLoadExtent extent, weight::WeightLoadPlan& weights,
                     const weight::WeightLoadScope& scope, std::string_view device, std::string_view product,
                     lowprec::HipGroupedFp16 hip_moe_fp16
#if defined(STRIX_INKLING2_STEP_PROGRAM)
                     , bool step_program, bool epilogue_fusion, unsigned latency_forms
#endif
) {
    namespace fs = std::filesystem;
    const auto mode = *options.gate_mode;
    const auto promotion = profile::promotion_scope(mini_tensor_promotion_key_wanted(), std::string(product),
                                                    checkpoint, "gate", 1U);
    const MiniPromptExecution tensor_run{product, extent.context, options.generation.prefill_chunk,
                                         kMiniBuildBackend, &promotion};
    auto tensor_formats = mini_tensor_weights(options.weights, kMiniHipSchedule, device, extent, tensor_run);
    if (!options.dflash && tensor_formats.w6_draft_head)
        throw std::invalid_argument("the W6 draft head gate requires --dflash DIR");
    const auto arithmetic = options.decode_step.enabled
        ? serve::ResidentArithmeticPolicy::served(options.tier.profile, kMiniHipSchedule, false,
                                                  serve::ResidentArithmeticPolicy::cuda_fixed_grouped_forced())
        : mini_cli_arithmetic(options.tier, options.cuda_fixed_grouped_bound);
    lowprec::ExpertBatchDecodeCapability step_grouped;
    if (options.decode_step.enabled) {
        const auto caps = mini_integer::device_caps();
        options.decode_step.require_native(caps.device == lowprec::Device::sm_120);
        // Head / attention arithmetic is the shared served policy (tensor_formats carries
        // head_activation / attention_activation); the step only binds the width-dependent trials.
        tensor_formats.wide_bf16_head = arithmetic.allow_width_dependent_trial(
            tensor_formats.wide_bf16_head, kMiniWideBf16Head, std::cerr);
        // The shared CUDA rule (strix-serve binds the same): `all`, or the FAST default / 1 under
        // STRIX_CUDA_FAST_GROUPED_MOE=1; switch off and no explicit setting bind nothing.
        const auto step_request = cli_grouped_moe_request(options.tier, lowprec::HipGroupedFp16::off, {}, options.cuda_fixed_grouped_bound);
        step_grouped = arithmetic.bind_expert_batch_decode(arithmetic.bind_cuda_grouped_switch(step_request.wide,
            step_request.cuda_fixed, envcfg::text(serve::kHipWideGroupedSwitch.data()), step_request.route_ok, caps,
            kMiniWideGroupedMoe, std::cerr), kMiniWideGroupedMoe, std::cerr);
#if defined(STRIX_INKLING2_STEP_PROGRAM)
        if (step_program) throw std::invalid_argument("the resident decode-step gate requires the resident decoder");
#endif
    }
    if (!options.dflash && tensor_formats.drafter != lowprec::TensorWeight::bf16) {
        const auto* draft = options.tier.find(kMiniTensorDraft);
        if (!options.decode_step.enabled && (tensor_formats.drafter != lowprec::TensorWeight::int8_row ||
            !draft || draft->status != profile::Status::set))
            throw std::invalid_argument("the tensor draft gate requires --dflash DIR");
        tensor_formats.drafter = lowprec::TensorWeight::bf16;
    }
    if (options.dflash) {
        if (const auto problem = mini_dflash_asset_problem(options.dflash); !problem.empty())
            throw std::invalid_argument("--dflash " + std::string(options.dflash) + ": " + problem);
    }
    const char* calibration = envcfg::text("STRIX_CALIB_EXPERT_MOMENTS");
    if (calibration && (mode != session::HeadGateMode::prefill || options.generation.packed_decode ||
                        options.tier.profile != profile::Name::standard || options.dflash || options.gate_order_null))
        throw std::invalid_argument("expert calibration requires an exact grouped prefill without a draft or null arm");
#if defined(STRIX_INKLING2_STEP_PROGRAM)
    if (calibration && step_program) throw std::invalid_argument("expert calibration requires the resident path (--no-step-graph)");
#endif
    const auto route_config = moe::route_tap_config_from_env();
    if (calibration && (!route_config.in_path.empty() || !route_config.out_path.empty()))
        throw std::invalid_argument("expert calibration requires free routes with route files disabled");
    if (route_config.null_on)
        throw std::invalid_argument("use --gate-order-null for the Inkling evaluation-order null");
    constexpr std::string_view case_marker = "{case}";
    const bool per_window_routes = route_config.in_path.find(case_marker) != std::string::npos ||
                                   route_config.out_path.find(case_marker) != std::string::npos;
    if (per_window_routes &&
        ((!route_config.in_path.empty() && route_config.in_path.find(case_marker) == std::string::npos) ||
         (!route_config.out_path.empty() && route_config.out_path.find(case_marker) == std::string::npos)))
        throw std::invalid_argument("use {case} in every route path for per-window evidence");
    const auto expand = [&](std::string path, const std::string& name) {
        for (auto at = path.find(case_marker); at != std::string::npos; at = path.find(case_marker, at + name.size()))
            path.replace(at, case_marker.size(), name);
        return path;
    };

    const fs::path out(options.gate_out);
    fs::create_directories(out);
    fs::create_directories(out / "log");
    const auto positions = extent.context;
    const auto prefix_positions = mode == session::HeadGateMode::decode ? positions - options.gate_rows : positions;
    const auto max_rows = std::min(options.generation.prefill_chunk, prefix_positions);
    const auto load_start = session::CliClock::now();
    MiniDecoderLevers levers;
    serve::ResidentDensePolicy step_dense;
    auto resident = load_mini_weights(checkpoint, weights, options.tier.profile, options.weights, scope, extent, "cli",
                                     [&](MiniLowBitRows lowbit) {
        bind_startup_expert_image(options, device);
        if (tensor_formats.attention() && (mini_integer_selection(options.tier).active() ||
                                           mini_dense_a4w4(options.tier) != 0U))
            throw std::invalid_argument("choose one attention projection format");
        auto decoder = std::make_unique<MiniResidentDecoder>(checkpoint, positions, max_rows, options.generation.packed_decode,
            options.step_graphs.value_or(MiniForwardBackend::resolve_step_graphs(false, mini_kv_form(options.kv))), weights.roles(),
            0U, options.dflash != nullptr, 1U, 0U, mini_experts_nvfp4(options.tier),
            mini_controller_one_plane(options.tier), false, lowbit, 0U, false, false, mini_kv_form(options.kv),
            options.kv_host_tail_rows, mini_experts_sp3(options.tier), 0U, 0U, options.kv_paged, tensor_formats,
            mini_expert_nvfp4_policy(options.tier).value_or(weight::microscaled::Nvfp4ScaleSearch::mse_radius2),
            mini_expert_affine4_dir(options.tier, checkpoint), false, false, mini_expert_width_trial(options.tier));
        decoder->set_request_expert_weights(mini_expert_width_trial(options.tier));
        if (options.decode_step.enabled) {
            decoder->bind_decode_step(options.decode_step);
            decoder->set_wide_expert_batch_decode(step_grouped);
            decoder->keep_prefill_grouped();
        }
        decoder->set_integer_projection(mini_integer_selection(options.tier), options.tier.profile);
        step_dense = decoder->bind_dense_profile(options.tier.profile, kMiniCudaDenseBands, product, arithmetic);
        auto grouped_request = cli_grouped_moe_request(options.tier, hip_moe_fp16, device, options.cuda_fixed_grouped_bound);
        grouped_request.step = options.decode_step.enabled;
        bind_cli_hip_grouped_moe(*decoder, grouped_request, options.generation.packed_decode);
#if defined(__HIPCC__)
        decoder->step_program_backend().bind_hip_attention_profile(options.tier.profile, {},
                                                                   mini_hip_decode_wmma_unset(options.tier));
#endif
        levers = configure_mini_decoder(*decoder, options.tier);
        require_mini_calibrated_cli_slot(lowbit, decoder->slot_bytes());
        return decoder;
    });
    auto& decoder = *resident;
#if !defined(__HIPCC__)
    const auto form = mini_kv_form(options.kv);
    const bool host_tail = options.kv_host_tail_rows != 0U;
    const bool row_split = serve::resident_cuda_row_split_kv(form, options.kv_paged, host_tail,
                                                            options.decode_step.attention);
    const auto attention = serve::resolve_resident_cuda_decode_attention(options.tier.profile, row_split,
        options.weights.tier.env, options.decode_step.attention, &std::cerr);
    if (options.decode_step.enabled || (mode == session::HeadGateMode::decode && attention.row_split)) {
#if defined(STRIX_INKLING2_STEP_PROGRAM)
        if (step_program) throw std::invalid_argument("row-split decode gate requires --step-graph or --no-step-graph");
#endif
        decoder.step_program_backend().bind_cuda_decode_attention(attention, row_split, options.kv_paged, 1U, positions);
    }
    const auto* expert_bank = options.tier.find(kMiniExpertsNvfp4);
    const serve::ResidentDecodeStepMembers step_members{tensor_formats, form, attention.identity(),
        mini_experts_nvfp4(options.tier) && expert_bank ? std::string_view(expert_bank->value) : "checkpoint",
        serve::controller_fusion_enabled() ? step_dense.cuda_controller : serve::ResidentCudaControllerBand::off,
        options.kv_paged, host_tail, options.generation.packed_decode,
        mini_block_scaled_moe_decode(options.tier, kMiniBuildBackend), step_grouped,
        decoder.cohort_programs().enabled && decoder.step_program_backend().programs().cohort_step_graphs(),
        false, options.dflash != nullptr, mini_expert_gemm_identity(mini_expert_gemm_turbo(options.tier))};
    if (options.decode_step.enabled) options.decode_step.report(std::cerr, step_members, "gate");
#endif
    if (calibration) {
        serve::capture_expert_windows(decoder, windows, calibration, std::cerr);
        return;
    }
    std::unique_ptr<MiniResidentDFlash> draft;
    if (options.dflash) {
        mini_bind_draft(decoder, options.dflash_rot_lut, options.dflash, options.tier.profile, std::cerr);
        draft = std::make_unique<MiniResidentDFlash>(MiniDFlashTarget{decoder}, options.dflash, options.tier.profile,
            strix::spec::dflash::BlockSplitQualification{}, 1U, 0U, 0U, options.weights.tier.env);
        std::cerr << "strix-dflash-gate/v1 scores first-proposal-preselector\n";
    }
    if (mini_route_prune(options.tier)) std::cerr << "Inkling route_prune " << kMiniRoutePrune << '\n';
    std::cerr << "Inkling down_image " << mini_down_image_name(levers.down_image, mini_combine_image(options.tier)) << '\n';
    std::cerr << "Inkling prepared_round_fold "
              << mini_round_fold_name(levers.prepared_round_fold, mini_prepared_round_fold(options.tier)) << '\n';
    std::cerr << "Inkling verify_rows " << mini_verify_rows_name(levers.verify_rows, mini_verify_rows(options.tier))
              << '\n';
#if defined(STRIX_INKLING2_STEP_PROGRAM)
    std::optional<MiniCudaProgramDecoder> program;
    if (step_program) {
        program.emplace(decoder, epilogue_fusion, mini_latency_forms(latency_forms));
        // The gate decodes with the FAST decode split of its decode regime (the windows' extent, one lane) as the CLI
        // does (route-tap steps: the host-position form).
        program->select_decode_split(mini_decode_split_in_regime(options.weights, device, extent,
            MiniPromptExecution{product, positions, static_cast<std::uint32_t>(max_rows)}));
    }
#endif
    session::write_load_timing(std::cout, load_start);
    std::vector<float> logits(std::size_t{options.gate_rows} * kOutputVocabulary);
    const bool observe_packed_head = !draft && mode == session::HeadGateMode::decode && decoder.packed_head_screen_active();
    std::vector<unsigned> screened_ids(observe_packed_head ? options.gate_rows : 0U);
#if defined(STRIX_INKLING2_STEP_PROGRAM)
    if (observe_packed_head && program)
        throw std::invalid_argument("packed-head gate requires the resident decoder");
#endif
    for (const auto& window : windows) {
        if (!kMiniProfile.ladder.empty()) {
            const auto prompt_tokens = mode == session::HeadGateMode::decode ? window.ids.size() - options.gate_rows : window.ids.size();
            mini_prompt_select(decoder, options.weights, device, prompt_tokens, true,
                               MiniPromptExecution{product, positions, static_cast<std::uint32_t>(max_rows)});
        }
        const auto dump = out / (window.name + "-" + options.gate_arm + ".f32");
        const auto ids_dump = out / (window.name + "-" + options.gate_arm + ".ids");
        const auto log = out / "log" / (window.name + "." + options.gate_arm + ".stderr");
        const auto screened_dump = out / (window.name + "-" + options.gate_arm + ".screened.ids");
        if (fs::exists(dump) || fs::exists(ids_dump) || fs::exists(log) ||
            (observe_packed_head && fs::exists(screened_dump)))
            throw std::runtime_error("gate output already exists for " + window.name);
        std::optional<moe::RouteTap> tap;
        if (per_window_routes) {
            auto config = route_config;
            config.in_path = expand(config.in_path, window.name);
            config.out_path = expand(config.out_path, window.name);
            if (!config.out_path.empty() && fs::exists(config.out_path))
                throw std::runtime_error("gate route output already exists: " + config.out_path);
            tap.emplace(std::move(config));
        }
        const auto set_tap = [&](moe::RouteTap* route_tap) {
#if defined(STRIX_INKLING2_STEP_PROGRAM)
            if (program) {
                program->set_gate_route_tap(route_tap);
                return;
            }
#endif
            decoder.set_gate_route_tap(route_tap);
        };
        set_tap(tap ? &*tap : nullptr);
        // The null arm reverses the relative-bias order on the resident route (the CLI refuses the
        // step program with it); resetting per window makes the receipt count this window only.
        if (options.gate_order_null) decoder.set_gate_order_null(true);
        if (draft)
            session::run_draft_gate_window(decoder, *draft, window.ids, options.gate_rows, kOutputVocabulary, logits);
#if defined(STRIX_INKLING2_STEP_PROGRAM)
        else if (program)
            session::run_head_gate_window(*program, window.ids, mode, options.gate_rows, kOutputVocabulary, logits);
#endif
        else
            session::run_head_gate_window(decoder, window.ids, mode, options.gate_rows, kOutputVocabulary, logits,
                [&](std::size_t row) {
                    if (observe_packed_head) screened_ids[row] = decoder.gate_packed_head_pick();
                });
        set_tap(nullptr);
        if (!std::ranges::all_of(logits, [](float value) { return std::isfinite(value); }))
            throw std::runtime_error("non-finite gate logits for " + window.name);
        session::write_logits(dump, logits);
        std::ofstream ids(ids_dump);
        for (unsigned row = 0; row < options.gate_rows; ++row) {
            const auto scores = std::span(logits).subspan(std::size_t{row} * kOutputVocabulary, kOutputVocabulary);
            ids << std::ranges::max_element(scores) - scores.begin() << '\n';
        }
        ids.close();
        if (!ids) throw std::runtime_error("could not write gate token IDs: " + ids_dump.string());
        if (observe_packed_head) {
            std::ofstream screened(screened_dump);
            for (const auto id : screened_ids) screened << id << '\n';
            screened.close();
            if (!screened) throw std::runtime_error("could not write screened gate IDs: " + screened_dump.string());
        }

        auto routes = tap ? tap->receipt() : std::string{"{\"version\":1}"};
        if (options.gate_order_null)
            routes = cli::gate_null_receipt(std::move(routes), decoder.gate_null_applications(), window.name);
        std::ofstream receipt(log);
        cli::write_gate_receipt(receipt, weights, routes);
#if !defined(__HIPCC__)
        if (options.decode_step.enabled) options.decode_step.report(receipt, step_members, "gate");
#endif
        receipt.close();
        if (!receipt) throw std::runtime_error("could not write gate route receipt: " + log.string());
    }
}

#if defined(STRIX_INKLING2_STEP_PROGRAM)
static_assert(kLatencyFormsMix == kMiniFormsMix && kLatencyFormsMoe == kMiniFormsMoe &&
              kLatencyFormsAll == kMiniFormsAll && kMiniDefaultForms == kMiniFormsCtl &&
              kLatencyFormsBatch == kMiniFormsBatch && kLatencyFormsB3 == kMiniFormsB3 &&
              kLatencyFormsCtl == kMiniFormsCtl && kLatencyFormsSite == kMiniFormsSite &&
              kLatencyFormsSiteOff == kMiniFormsSiteOff);
static_assert(std::size(kLatencyFormsSelectable) == 9U, "a new latency forms mask needs its select_mini_cuda_program case");

using MiniCudaProgramLoad = std::unique_ptr<serve::SerialGenerationDecoder> (*)(const serve::SerialGenerationLoad&,
                                                                                moe_core::grouped_w4a4::Activations, bool, bool,
                                                                                bool, bool, weight::RoleStorage,
                                                                                const MiniLowBitRows&,
                                                                                std::optional<weight::microscaled::Nvfp4ScaleSearch>, bool);

// The exact R1 latency forms are a template parameter of the loader; map the CLI mask to its instance. Every mask the
// parser can produce (kLatencyFormsSelectable) has a case; any other mask is refused instead of running with the
// incumbent leaves (0), which once made --latency-forms=site / =site-off run with every latency form off.
inline MiniCudaProgramLoad select_mini_cuda_program(bool fuse, unsigned forms) {
    const auto pick = [forms](auto fused) -> MiniCudaProgramLoad {
        constexpr bool on = decltype(fused)::value;
        switch (forms) {
        case 0U: return load_mini_cuda_program<on, 0U>;
        case kMiniFormsMix: return load_mini_cuda_program<on, kMiniFormsMix>;
        case kMiniFormsMoe: return load_mini_cuda_program<on, kMiniFormsMoe>;
        case kMiniFormsAll: return load_mini_cuda_program<on, kMiniFormsAll>;
        case kMiniFormsBatch: return load_mini_cuda_program<on, kMiniFormsBatch>;
        case kMiniFormsB3: return load_mini_cuda_program<on, kMiniFormsB3>;
        case kMiniFormsCtl: return load_mini_cuda_program<on, kMiniFormsCtl>;
        case kMiniFormsSite: return load_mini_cuda_program<on, kMiniFormsSite>;
        case kMiniFormsSiteOff: return load_mini_cuda_program<on, kMiniFormsSiteOff>;
        default:
            throw std::invalid_argument("latency forms mask " + std::to_string(forms) +
                                        " has no CUDA step program instance");
        }
    };
    return fuse ? pick(std::true_type{}) : pick(std::false_type{});
}
#endif

#if !defined(__HIPCC__)
inline void run_forced_verify(const char* checkpoint, const Options& options) {
    const auto& generation = options.generation;
    const auto rows = *options.forced_verify_rows;
    const std::span<const unsigned> ids(generation.prompt);
    if (ids.size() > kMaxContext || std::filesystem::exists(generation.logits) ||
        moe::route_tap_config_from_env().active())
        throw std::invalid_argument("--verify-rows requires a valid context, new logits path and no route tap");
    const auto prefix = ids.first(ids.size() - rows);
    const auto forced = ids.last(rows);
    MiniResidentDecoder decoder(checkpoint, static_cast<unsigned>(ids.size()),
        std::min(generation.prefill_chunk, static_cast<unsigned>(prefix.size())), true, false, {}, rows);
    (void)decoder.prefill(prefix);
    std::vector<float> logits(std::size_t{rows} * kOutputVocabulary);
    const auto staged = decoder.forward_rows(forced.data(), rows, MiniResidentDecoder::LogitRows::all, logits);
    if (options.verify_compare) {
        std::vector<unsigned> top(rows);
        decoder.read_top(staged, rows, top.data());
        decoder.reset_gate_session();
        (void)decoder.prefill(prefix);
        std::vector<float> serial(kOutputVocabulary);
        for (unsigned row = 0; row < rows; ++row) {
            const auto pick = decoder.decode(forced[row], serial);
            const auto actual = logits.data() + std::size_t{row} * kOutputVocabulary;
            if (pick != top[row] || std::memcmp(actual, serial.data(), serial.size() * sizeof(float)) != 0)
                throw std::runtime_error("Inkling forced verify differs from serial at row " + std::to_string(row));
        }
        std::cout << "Inkling forced verify: " << rows << " rows match serial logits and token picks bitwise\n";
    }
    session::write_logits(generation.logits, logits);
}
#endif

}  // namespace strix::inkling2::cli

int main(int argc, char** argv) {
    using namespace strix::inkling2;
    namespace serve = strix::serve;
#if defined(__HIPCC__)
    constexpr auto backend = "HIP";
    constexpr auto executable = "strix-inkling2-mini-hip";
    // Single-token decode runs the experts on the one-row packed GEMV (gfx1151, 128 tokens:
    // 19.7 tok/s against 16.0 tok/s on the grouped tile kernel); --expert-batch-decode keeps the tile kernel.
#else
    constexpr auto backend = "CUDA";
    constexpr auto executable = "strix-inkling2-mini-cuda";
    // RTX PRO 6000, ink_cuda_opt p3 (128 tokens): with graphs, R1 ran at 58.1 vs 43.4 tok/s short and 45.2 vs 36.6 at 4K. Eager short was 44.3 vs 34.1.
#endif
    // The one decode default of every entry point (strix-serve resolves the same flags to the same form).
    constexpr bool packed_decode_default = kMiniPackedDecodeDefault;
    if (argc < 3) {
        std::cerr << "usage: " << executable
                  << " MODEL_FILE_OR_DIR (TOKEN [TOKEN ...] | --prompt TEXT | --messages FILE) [--tokenizer FILE]"
                     " [--prefill-chunk N] [--packed-decode | --expert-batch-decode] [--generate N] [--logits FILE]"
                     " [--speculation off|auto|verify|lookup] [--dspark FILE|off] [--dflash DIR|off]"
                     " [--dflash-rot-lut PACK|off]"
                     " [--step-graph | --no-step-graph"
#if defined(STRIX_INKLING2_STEP_PROGRAM)
                     " | --step-program (default for decode)"
#endif
                     "]"
#if defined(STRIX_INKLING2_STEP_PROGRAM)
                     " [--no-epilogue-fusion] [--latency-forms[=mix|moe|batch|b3|ctl|site|site-off] | --no-latency-forms]"
#endif
                     " [--temperature T] [--top-k K] [--top-p P] [--min-p P] [--seed N]\n"
                     "       MODEL.safetensors --gate-manifest FILE --gate-out DIR --gate-arm NAME"
                     " --gate-rows N --gate-mode prefill|decode [--prefill-chunk N] [--packed-decode | --expert-batch-decode]"
#if defined(STRIX_INKLING2_STEP_PROGRAM)
                     " [--no-epilogue-fusion] [--latency-forms[=mix|moe|batch|b3|ctl|site|site-off] | --no-latency-forms]"
#endif
                     "\n"
                     "       MODEL.safetensors --prepare-expert-nvfp4-cache\n"
                     "       MODEL.safetensors --tokenize FILE [--tokenizer FILE]\n"
                     "       --profile exact|fast|turbo (default fast) [--kv native|bf16|fp8|int8|int4|nvfp4]"
                     " [--kv-host-tail ROWS] [--qualify-q8 | --no-weight-q8]\n"
                     "       --controller-planes 3|1 (default 3; 1 is a CUDA FAST/TURBO candidate)\n";
        return 2;
    }
    try {
        const auto checkpoint = strix::weight::resolve_local_checkpoint(argv[1], kMiniCheckpointLayout).string();
        if (argc == 3 && std::string_view(argv[2]) == "--prepare-expert-nvfp4-cache") {
            const char* directory = strix::envcfg::text("STRIX_MOE_EXPERTS_NVFP4_CACHE_DIR");
            if (!directory || !*directory)
                throw std::invalid_argument("--prepare-expert-nvfp4-cache requires STRIX_MOE_EXPERTS_NVFP4_CACHE_DIR");
            MiniTextWeights source;
            if (const auto status = source.open(checkpoint.c_str()); !status) throw std::runtime_error(status.detail);
            const auto plan = MiniResidentWeightPlan::make(source, {}, {}, true, nullptr, false,
                                                          strix::weight::microscaled::Nvfp4ScaleSearch::mse_optimal21);
            for (unsigned layer = 0; layer < kPhysicalLayers; ++layer) {
                if (!plan.narrowed(layer)) continue;
                for (const auto projection : {MiniExpertProjection::gate_up, MiniExpertProjection::down}) {
                    strix::weight::microscaled::Nvfp4Slab slab;
                    if (const auto status = plan.stage_narrow_cached(layer, projection, slab, directory, true); !status)
                        throw std::runtime_error(status.detail);
                    std::cout << "expert NVFP4 cache layer " << layer << " projection "
                              << (projection == MiniExpertProjection::gate_up ? "gate-up" : "down")
                              << " " << plan.narrow_pack_identity() << std::endl;
                }
            }
            return 0;
        }
        serve::SerialGenerationFamily family{
            executable, "Inkling 2 Mini", "MODEL.safetensors",
            kVocabulary, kOutputVocabulary, kMaxContext, kMiniEosToken,
            {},
            // The parse default; the profile's own value is applied after parsing (mini_cli_prefill_rows).
            mini_prefill_schedule(strix::inkling2::cli::kMiniHipSchedule, strix::profile::Name::standard).chunk, true, true,
            [](const std::string& path) {
                return serve::BpeTokenizer::load_hf_json(path, serve::inkling2_mini_tokenizer_identity);
            },
            packed_decode_default, serve::render_inkling2_chat_request, true};
        // The served schedule's resolver (STRIX_INKLING_PREFILL_TAIL=0 restores greedy chunks on both entry points).
        family.speculation_probe_loss = kMiniProbeLoss;  // models/inkling2-mini.toml [drafter.policy.probe_loss]
        family.speculation_probe_drafts = kMiniProbeDrafts;  // models/inkling2-mini.toml [drafter.policy] probe_drafts
        // SCL (off unless --scl / STRIX_SCL): models/inkling2-mini.toml [quality.adaptive], the server's same defaults.
        family.scl_defaults = mini_scl_defaults();
        family.scl_bound = true;
        // The Q-gate runner's lever (--qgate): the shared SCL lever over the same model row.
        serve::bind_scl_quality_lever(family);
#if defined(STRIX_INKLING2_MEDIA)
        family.render_media_messages = serve::render_inkling2_chat_media_request;
#endif
#if defined(STRIX_INKLING2_STEP_PROGRAM)
        std::vector<char*> arguments(argv, argv + argc);
        const auto program_options = cli::extract_step_program(arguments);
        auto options = cli::parse(static_cast<int>(arguments.size()), arguments.data(), family, kMiniBuildBackend);
#else
        auto options = cli::parse(argc, argv, family, kMiniBuildBackend);
#endif
        const auto hip_moe_fp16 = strix::lowprec::request_hip_grouped_fp16(options.tier, kMiniBuildBackend, std::cerr);
        strix::lowprec::request_hip_prefill_moe_wide(options.tier, kMiniBuildBackend, hip_moe_fp16, std::cerr);
        const auto emit_kv = [&options](const serve::ResidentKvMode& mode) {
            strix::session::kv_precision::emit_receipt(mode.precision);
            std::cerr << "kv_layout=" << serve::resident_kv_layout_name(mode.precision, mode.paged) << '\n';
            if (mode.paged || mode.precision.changes_output() || options.kv_host_tail_rows != 0U)
                std::cerr << "Inkling KV schedule=eager-resident\n";
        };
        if (!options.kv_capacity) emit_kv({options.kv, options.kv_paged});
        require_mini_expert_consumer(options.tier, true, cli::kMiniHipSchedule);
        const bool expert_width_route = mini_expert_width_trial(options.tier);
#if defined(STRIX_INKLING2_MEDIA)
        family.media = cli::mini_media_opener(options.tier, std::cerr);  // image recipe: this run's resolution
#endif
        const auto integer = mini_integer_selection(options.tier);
        const auto schedule = mini_prefill_schedule_from_env(cli::kMiniHipSchedule, options.tier.profile);
        family.prefill_tail_divisor = schedule.tail_divisor;
        if (!options.generation.prefill_chunk_explicit) {
            family.default_prefill_chunk = schedule.chunk;
            options.generation.prefill_chunk = schedule.chunk;
        }
#if !defined(__HIPCC__)
        if (options.forced_verify_rows) {
            if (integer.active()) throw std::invalid_argument("integer projection measurement uses --gate-mode decode");
            cli::run_forced_verify(checkpoint.c_str(), options);
            return 0;
        }
#endif
        // The implicit chunk's pressure fallback of this backend and profile (shared load; never an explicit chunk).
        family.prefill_chunk_fallback = mini_cli_prefill_fallback_rows(
            cli::kMiniHipSchedule ? MiniPrefillBackend::hip : MiniPrefillBackend::cuda, options.tier.profile);
        family.prefill_chunk_intermediate = mini_prefill_chunk_intermediate(cli::kMiniHipSchedule, options.tier.profile);
        // The serial CLI resolves its one lane at load using prompt + generated positions. A gate knows its
        // resident context from the manifest. The step program binds its decode image when it sees the request extent.
        struct ResolvedWeights {
            MiniWeightScope scope;
            strix::weight::WeightLoadPlan plan;
        };
        auto weight_options = options.weights;
        // The server's rule (mini_speculation_policy). A decode-only weight arm (explicit qualification) decodes and
        // verifies on its low-bit copies (backend lowbit_applies: every verify window reads them, bitwise per row across
        // row counts), so a speculating run keeps the arm's target and its speculation is not declined.
        const auto speculation_policy = mini_speculation_policy(
            options.generation.speculation != serve::CliSpeculation::off,
            options.generation.speculation_requested || options.dspark != nullptr || options.dflash != nullptr);
        if (speculation_policy.requested && !speculation_policy.admitted)
            options.generation.speculation = serve::CliSpeculation::off;
        const auto resolve_weights = [&options, &weight_options, model = checkpoint](strix::weight::WeightLoadExtent extent) {
            auto scope = mini_weight_scope(model, options.tier.profile, weight_options, extent);
            const auto plan = resolve_mini_resident_weight_load(options.tier.profile, weight_options, scope.view(), extent);
            return ResolvedWeights{std::move(scope), plan};
        };
        const auto gate_windows = options.gate_manifest
            ? strix::session::read_head_gate_manifest(options.gate_manifest, *options.gate_mode, options.gate_rows,
                                                      kMaxContext, kOutputVocabulary)
            : std::vector<strix::session::HeadGateWindow>{};
        const auto gate_extent = cli::gate_weight_extent(gate_windows);
        auto early = resolve_weights(options.gate_manifest ? gate_extent : strix::weight::WeightLoadExtent{});
        if (expert_width_route && (!kMiniCodaWidthBand.admits(options.tier.profile, early.scope.device_class, 1U, true) ||
                                   integer.active()))
            throw std::invalid_argument("NVFP4 decode width trial requires gfx1151 without integer projection overrides");
        std::optional<ResolvedWeights> loaded;
        auto& weights = early.plan;
        const bool auto_speculation = !options.gate_manifest &&
            options.generation.speculation == serve::CliSpeculation::automatic;
        const bool resident_sampling = auto_speculation && strix::spec::resident_block_sampling_requested(
            options.generation.sampling, options.generation.sampler_options, mini_resident_sampling_tier(options.tier.profile));
        const bool route_prune = mini_route_prune(options.tier);
        const bool block_scaled_moe_decode = mini_block_scaled_moe_decode(options.tier, kMiniBuildBackend);
        const bool route_ksplit = mini_route_ksplit(options.tier, kMiniBuildBackend);
        require_mini_route_prune_decode(route_prune, options.generation.packed_decode);
        bool plain_program = false;  // the verifying route's one-row steps on the CUDA step program
#if defined(STRIX_INKLING2_STEP_PROGRAM)
        const char* grouped_prepare = strix::envcfg::text("STRIX_INKLING_K1BIND");
        const bool resident_k1 = grouped_prepare && std::string_view(grouped_prepare) == "1";
        const auto tensor_formats = mini_tensor_weights(options.tier, cli::kMiniHipSchedule);
        // The fixed CUDA FAST grouped image (STRIX_CUDA_FAST_GROUPED_MOE=1): strix-serve's route, every row resident.
        const bool needs_resident = options.decode_step.enabled || block_scaled_moe_decode || (options.gate_manifest && options.dflash) ||
            (!options.gate_manifest && serve::resident_cuda_decode_attention_requested(options.tier.profile, options.weights.tier.env)) ||
            cli::mini_cli_binds_fixed_grouped_moe(options.tier, options.cuda_fixed_grouped_bound) ||
            tensor_formats.target() || (options.gate_manifest && tensor_formats.wide_bf16_head) ||
            ((options.tier.profile == strix::profile::Name::fast || options.tier.profile == strix::profile::Name::turbo) &&
             std::ranges::any_of(kMiniTensorFormatBands, [&](const auto& band) {
                 const bool w6 = options.tier.profile == strix::profile::Name::turbo &&
                     (band.lever == kMiniW6Head || band.lever == kMiniW6Attention);
                 const bool wide_head_gate = options.gate_manifest && band.lever == kMiniWideBf16Head;
                 return (band.lever == kMiniTensorHead || band.lever == kMiniTensorAttention || w6 || wide_head_gate) &&
                        band.device == early.scope.device_class;
             }));
        if (needs_resident && (program_options.requested || program_options.latency_forms_set ||
                               !program_options.epilogue_fusion))
            throw std::invalid_argument("selected options require the CUDA resident route");
        const auto route = needs_resident
            ? cli::CudaStepRoute{false, options.generation.speculation, {}, false}
            : cli::resolve_cuda_step_route(options, program_options, weights.storage, resident_k1, integer.active(),
                                             resident_sampling);
        const bool step_program = route.program;
        plain_program = route.plain_program;
        options.generation.speculation = route.speculation;
#endif
        // Resolve the same local drafter assets and route as the service.
        const auto block_arm = mini_block_arm(options.tier.profile);
        const bool block_by_default = mini_block_by_default(options.tier.profile, kMiniBuildBackend == "hip");
        const bool may_draft = options.generation.speculation == serve::CliSpeculation::automatic &&
                               !options.gate_manifest && !options.generation.tokenize_file &&
                               (!token_sampling_enabled(options.generation.sampling) || resident_sampling);
        // The shared resolver of the command line and the server (inkling2_mini_drafters.hpp).
        const auto drafters = strix::inkling2::mini_resolve_drafters(
            {.dflash = options.dflash ? std::string_view(options.dflash) : std::string_view{},
             .dflash_off = options.dflash_off,
             .dspark = options.dspark ? std::string_view(options.dspark) : std::string_view{},
             .dspark_off = options.dspark_off,
             .speculating = may_draft,
             .block_by_default = block_by_default,
             .resident_block_by_default = mini_resident_block_default(cli::kMiniHipSchedule),
             .production_tier = mini_resident_sampling_tier(options.tier.profile),
             .sidecar_for_scl = options.generation.scl.on && !options.generation.tokenize_file &&
                 !options.gate_manifest && !token_sampling_enabled(options.generation.sampling)},
            checkpoint, strix::inkling2::mini_dflash_asset_problem,
            [](const std::filesystem::path& file) {
                return strix::inkling2::MiniDSparkDeviceWeights::sidecar_problem(file.string());
            });
        if (may_draft && (drafters.block.enabled() || drafters.dspark.enabled()))
            family.adaptive_draft = mini_adaptive_draft(options.tier.profile);
        const auto& block_drafter = drafters.block;
        const auto& drafter = drafters.dspark;
        const bool served_block_verify = drafters.route.resident;
        if (mini_resident_sampling_tier(options.tier.profile))
            if (const auto warning = strix::spec::missing_block_drafter_warning(block_drafter); !warning.empty())
                std::cerr << warning << '\n';
        const bool resident_candidate = resident_sampling ||
            (auto_speculation && strix::exec::resident_draft_verify_requested(served_block_verify));
        family.sampled_speculation = resident_sampling && (block_drafter.enabled() || drafter.enabled());
        const bool speculating = options.generation.speculation != serve::CliSpeculation::off;
        mini_record_verify_rows_idle(mini_verify_rows(options.tier), speculating, std::cerr);
#if defined(STRIX_INKLING2_STEP_PROGRAM)
        if (step_program)
            family.load = [program_load = cli::select_mini_cuda_program(program_options.epilogue_fusion,
                                                                        program_options.latency_forms),
                           &options, &weight_options, &resolve_weights, &loaded, parsed_weights = weight_options,
                           device = early.scope.device_class, product = early.scope.cost_device,
                           controller_one_plane = mini_controller_one_plane(options.tier),
                           projected_bias = mini_attn_projected_bias(options.tier),
                           screened_head = mini_screened_head(options.tier)](const serve::SerialGenerationLoad& load) {
                // The promotion key (STRIX_PROMOTION_KEY=1, or a sealed promotion row of the ladder): this checkpoint's
                // pack content identity, the command-line route, one rank.
                const auto promotion = strix::profile::promotion_scope(mini_promotion_key_wanted(), product,
                                                                       load.checkpoint, "cli", 1U);
                const MiniPromptExecution run{product, load.positions, load.prefill_chunk, kMiniBuildBackend, &promotion};
                const strix::weight::WeightLoadExtent extent{load.positions, 1U};
                weight_options = parsed_weights;
                const auto selected = mini_request_lowbit_head(weight_options, device, run, load.prompt_tokens,
                                                               load.positions, false);
                if (!selected.ladder.empty()) std::cerr << selected.ladder << '\n';
                bool decode_split_explicit = false;
            const bool decode_split =
                mini_decode_split_in_regime(parsed_weights, device, extent, run, true, &decode_split_explicit);
                loaded = resolve_weights(extent);
                const auto moe = mini_prompt_moe(parsed_weights, device, load.prompt_tokens, false, &options.tier, run);
                auto decoder = load_mini_weights(load.checkpoint, loaded->plan, options.tier.profile, weight_options,
                                                loaded->scope.view(), extent, "cli", [&](const MiniLowBitRows& lowbit) {
                    return program_load(load, moe, controller_one_plane, projected_bias, screened_head, decode_split,
                                        loaded->plan.roles(), lowbit, mini_expert_nvfp4_policy(options.tier),
                                        mini_prompt_fp8_attention(options.tier));
                });
                mini_record_loaded_decode_entry(options.tier, selected, weight_options, loaded->plan);
                return decoder;
            };
        else
#endif
        family.load = [&loaded, &resolve_weights, &options, &weight_options, &emit_kv, &drafter, &block_drafter, plain_program,
                       adaptive_draft = family.adaptive_draft, block_arm, integer, resident_candidate, served_block_verify,
                       hip_moe_fp16, parsed_weights = weight_options, device = early.scope.device_class,
                       product = early.scope.cost_device,
                       combine_image = mini_combine_image(options.tier),
                       round_fold = mini_prepared_round_fold(options.tier),
                       sp3 = mini_experts_sp3(options.tier), expert_width_route,
                       controller_one_plane = mini_controller_one_plane(options.tier),
                       projected_bias = mini_attn_projected_bias(options.tier),
                       screened_head = mini_screened_head(options.tier),
                       route_prune, block_scaled_moe_decode, route_ksplit, verify_rows = mini_speculation_verify_rows(mini_verify_rows(options.tier), speculating)](
                          const serve::SerialGenerationLoad& load) {
            // The drafter loads only when this request may draft (the shared CLI's resolved mode, or SCL's lookahead
            // branches).
            const char* dspark = drafter.enabled() && (load.speculation == serve::CliSpeculation::automatic || load.scl)
                                     ? drafter.path.c_str() : nullptr;
            const char* dflash = block_drafter.enabled() && (load.speculation == serve::CliSpeculation::automatic || load.scl)
                                     ? block_drafter.path.c_str() : nullptr;
            const strix::weight::WeightLoadExtent extent{load.positions, 1U};
            // The SP4 attention + head column in this request's decode regime (same scope as serving).
            weight_options = parsed_weights;
            // The promotion key of the CUDA rows uses the same request as the program route.
            const auto promotion = strix::profile::promotion_scope(kMiniBuildBackend == "cuda"
                ? mini_promotion_key_wanted() : mini_tensor_promotion_key_wanted(), product, load.checkpoint, "cli", 1U);
            const MiniPromptExecution run{product, load.positions, load.prefill_chunk, kMiniBuildBackend, &promotion};
            const bool serial_greedy = load.speculation == serve::CliSpeculation::off && !load.scl &&
                !token_sampling_enabled(options.generation.sampling);
            const auto lowbit_head = mini_request_lowbit_head(weight_options, device, run, load.prompt_tokens,
                load.positions, kMiniWeightBackend == strix::weight::Backend::hip,
                serial_greedy ? kMiniProfile : kMiniProfileWithoutSerialGate);
            if (!lowbit_head.ladder.empty()) std::cerr << lowbit_head.ladder << '\n';
            bool decode_split_explicit = false;
            const bool decode_split =
                mini_decode_split_in_regime(parsed_weights, device, extent, run, true, &decode_split_explicit);
            loaded = resolve_weights(extent);
            const auto moe_w4a4 = mini_prompt_moe(weight_options, loaded->scope.device_class,
                                                 load.prompt_tokens, false, &options.tier,
                                                 mini_request_prompt_execution(
                                                     {loaded->scope.cost_device, 0U, load.prefill_chunk,
                                                      kMiniBuildBackend, &promotion},
                                                     load.prompt_tokens, load.positions));
            const auto draft_verify_rows = strix::spec::served_block_verify_rows(
                verify_rows, cli::kMiniHipSchedule && resident_candidate && (dflash || dspark),
                served_block_verify, options.tier.profile != strix::profile::Name::standard);
            serve::ResidentKvMode effective{options.kv, options.kv_paged};
            auto decoder = load_mini_weights(load.checkpoint, loaded->plan, options.tier.profile, weight_options,
                                              loaded->scope.view(), extent, "cli", [&](MiniLowBitRows lowbit) {
                cli::bind_startup_expert_image(options, loaded->scope.device_class);
                effective = {options.kv, options.kv_paged};
                auto admitted = serve::load_resident_kv_regime(effective, options.kv_capacity, 1U, load.positions,
                    [&](const serve::ResidentKvMode& mode, bool capacity_probe) {
                        const auto kv_form = mini_kv_form(mode.precision);
                        const auto step_graphs = options.step_graphs.value_or(
                            MiniForwardBackend::resolve_step_graphs(resident_candidate, kv_form));
                        auto candidate = std::make_unique<cli::DeviceCliDecoder>(load, step_graphs, loaded->plan.roles(),
                            dspark, moe_w4a4, combine_image, round_fold, mini_experts_nvfp4(options.tier),
                            controller_one_plane, projected_bias, screened_head, draft_verify_rows, lowbit, plain_program,
                            dflash, block_arm.wins_ties, decode_split, integer, options.tier.profile,
                            mini_dense_a4w4(options.tier), kv_form, options.kv_host_tail_rows, sp3, route_prune, mode.paged,
                            mini_tensor_weights(options.weights, cli::kMiniHipSchedule, loaded->scope.device_class, extent, run),
                            mini_expert_nvfp4_policy(options.tier).value_or(strix::weight::microscaled::Nvfp4ScaleSearch::mse_radius2),
                            mini_expert_affine4_dir(options.tier, load.checkpoint), mini_prompt_fp8_attention(options.tier),
                            block_scaled_moe_decode, block_scaled_moe_decode && mini_block_scaled_moe_from_column(options.tier),
                            served_block_verify, expert_width_route,
                            loaded->scope.cost_device,
                            cli::cli_grouped_moe_request(options.tier, hip_moe_fp16, loaded->scope.device_class,
                                options.cuda_fixed_grouped_bound), options.weights.tier.env, route_ksplit,
                            mini_hip_decode_wmma_unset(options.tier), adaptive_draft, options.decode_step.attention,
                            options.dflash_rot_lut, decode_split_explicit);
                        const auto slots = capacity_probe && mode.paged ? candidate->resident_paged_kv_slots() : 1U;
                        return serve::ChunkAdmission<std::unique_ptr<cli::DeviceCliDecoder>>{std::move(candidate), slots};
                    });
                return std::move(admitted.service);
            });
            if (options.kv_capacity) emit_kv(effective);
            mini_record_loaded_decode_entry(options.tier, lowbit_head, weight_options, loaded->plan);
            return decoder;
        };
        // The rows the decoder was loaded with once the shared load fell back (strix-prefill-chunk line): a second load
        // happens only then, and the prefill route receipt names the chunk that ran.
        unsigned loads = 0U;
        std::uint32_t fallback_chunk = 0U;
        family.load = [load = std::move(family.load), &loads, &fallback_chunk](const serve::SerialGenerationLoad& request) {
            if (loads++ != 0U) fallback_chunk = request.prefill_chunk;
            return load(request);
        };
        const auto write_profile = [&] {
            const auto& resolved = loaded ? *loaded : early;
            const auto& plan = resolved.plan;
            const auto& scope = resolved.scope;
            cli::write_run_receipt(options.tier, plan, std::cerr);
            // The admitted W4A4 class of the prompt that loaded (mini_prompt_moe), the same identity the gate prints
            // and the server reports as moe_prefill.
            if (mini_moe_w4a4(options.tier))
                std::cerr << "strix-moe-w4a4 class "
                          << strix::moe_core::grouped_w4a4::identity(mini_moe_w4a4_class(options.tier)) << '\n';
            std::cerr << "strix-prefill-route/v1 chunk " << (fallback_chunk ? fallback_chunk : options.generation.prefill_chunk)
                      << " tail_divisor " << family.prefill_tail_divisor << " first_id prefill\n";
            std::cerr << "strix-decode-route/v1 moe_decode " << mini_decode_form_name(options.generation.packed_decode)
                      << '\n';
            std::cerr << mini_served_route_cli_line(options.tier) << '\n';
            std::cerr << family.adaptive_draft.receipt() << '\n';
            std::cerr << strix::spec::depth_by_live_line(mini_depth_by_live(options.tier.profile)) << '\n';
            {
                auto shown = speculation_policy;  // the server prints the same line (mini_speculation_line)
                shown.admitted = speculating;     // after the CUDA step route, which may decline (its own line below)
                std::cerr << mini_speculation_line(shown, mini_speculation_verify_rows(mini_verify_rows(options.tier),
                                                                                         speculating))
                          << '\n';
            }
#if defined(STRIX_INKLING2_STEP_PROGRAM)
            if (!step_program)
#endif
            if (options.generation.speculation != serve::CliSpeculation::off) {
                std::cerr << strix::spec::drafter_receipt("resident", drafter) << '\n';
                std::cerr << strix::spec::drafter_receipt("resident-block", block_drafter) << '\n';
                if (block_drafter.enabled())
                    std::cerr << "DFlash singleton route "
                              << (resident_candidate ? "resident" : "chain") << '\n';
            }
#if defined(STRIX_INKLING2_STEP_PROGRAM)
            if (!route.speculation_reason.empty())
                std::cerr << "strix-speculation-route/v1 requested auto effective off ("
                          << route.speculation_reason << ")\n";
#endif
            std::cerr << "strix-weight-load-status/v1 " << strix::profile::status_name(plan.status) << " ("
                      << plan.reason << ") device " << (scope.device_class.empty() ? "-" : scope.device_class)
                      << " compiler " << (scope.compiler_id.empty() ? "-" : scope.compiler_id) << " checkpoint ";
            if (scope.checkpoint == strix::weight::Digest256{}) std::cerr << '-';
            for (std::size_t i = 0; i < 8 && !(scope.checkpoint == strix::weight::Digest256{}); ++i)
                std::cerr << "0123456789abcdef"[scope.checkpoint.bytes[i] >> 4U]
                          << "0123456789abcdef"[scope.checkpoint.bytes[i] & 15U];
            std::cerr << '\n';
            // The full scope a decision row of this load matches (digest literals for weight::digest_from_hex).
            if (!(scope.checkpoint == strix::weight::Digest256{}))
                std::cerr << strix::weight::weight_load_scope_receipt(scope.view()) << '\n';
        };
        if (options.gate_manifest) {
            cli::run_gate(checkpoint.c_str(), options, gate_windows, gate_extent, weights, early.scope.view(), early.scope.device_class,
                          early.scope.cost_device, hip_moe_fp16
#if defined(STRIX_INKLING2_STEP_PROGRAM)
                          , step_program, program_options.epilogue_fusion, program_options.latency_forms
#endif
            );
            write_profile();
            return 0;
        }
        if (options.generation.tokenize_file) cli::write_profile(options.tier, std::cerr, true);
        serve::run_serial_generation(checkpoint.c_str(), std::move(options.generation), family, std::cout, write_profile);
    } catch (const std::exception& error) {
        std::cerr << "Inkling 2 Mini " << backend << ": " << error.what() << '\n';
        return 1;
    }
    return 0;
}
