#pragma once

#include "inkling2_mini_resident_assets.hpp"
#include "inkling2_mini_schedule.hpp"
#include "serve/resident_decoder.hpp"

namespace strix::inkling2 {

struct MiniResidentModel {
    static constexpr const char* model_id = "inkling2-mini";
    static constexpr const char* log_name = "inkling2";
    static constexpr const char* short_name = "Inkling";

    using Backend = MiniForwardBackend;
    using Forward = MiniResidentForward<Backend>;
    using WeightStorage = MiniResidentWeightStorage;
    using SessionPlan = MiniSessionStatePlan;
    using TapPlan = MiniDSparkTapPlan;
    using HeadSelection = MiniHead;
    using HeadReason = MiniHeadReason;
    using GroupFacts = MiniGroupFacts;
    using LowBitRows = MiniLowBitRows;
    using LowBitTiming = MiniLowBitTiming;
    using IntegerSelection = MiniIntegerSelection;
    using ForwardWorkspace = MiniResidentForwardWorkspace;
    using Weights = MiniResidentWeights;
    using TargetTensorWeights = MiniTargetTensorWeights;
    using TensorFormats = MiniTensorWeights;
    using WeightPlan = MiniResidentWeightPlan;
#if defined(__HIPCC__)
    using DenseProjection = MiniHipDenseProjection;
    using AttentionProjectedPolicy = detail::MiniHipAttentionProjectedPolicy;
#endif

    static constexpr auto hidden_width = kHiddenWidth;
    static constexpr auto vocabulary = kVocabulary;
    static constexpr auto output_vocabulary = kOutputVocabulary;
    static constexpr auto head_width = kHeadWidth;
    static constexpr auto logit_softcap = kLogitSoftcap;
    static constexpr auto visits = kLogicalVisits;
    static constexpr auto wide_verify_rows = kMiniWideVerifyRows;
    static constexpr auto max_verify_rows = kMiniMaxVerifyRows;
    static constexpr auto group_solo_rows = kMiniGroupSoloRows;
    static constexpr auto group_passes = kMiniGroupPasses;
    static constexpr auto backend_kind = kMiniBuildBackend;

    static constexpr auto& read_weight_plan = WeightStorage::read_plan;
    static constexpr auto verify_limit(bool wide, bool packed) {
        return mini_verify_limit(wide, packed);
    }
    static constexpr auto& activation_elements = mini_resident_activation_elements;
    static constexpr auto& kv_checkpoint_elements = mini_resident_max_kv_checkpoint_elements;
    static constexpr auto& schedule = mini_schedule;
    static constexpr auto select_head(bool selected, auto&& build) {
        return mini_select_head(selected, std::forward<decltype(build)>(build));
    }
    static constexpr auto& head_field = mini_head_field;
    static constexpr auto& served_prompt_emits_first = mini_served_prompt_emits_first;
    static constexpr auto& group_route_class = mini_group_route_class;
    static constexpr auto& group_pass_members = mini_group_pass_members;
    static constexpr auto& prefill_piece_rule = mini_prefill_piece_rule;
    static constexpr auto& call_first_chunk = mini_call_first_chunk;
    static constexpr auto& cohort_pass_cap = mini_cohort_pass_cap;
    static constexpr auto& served_pass_screened = mini_served_pass_screened;
    static constexpr auto& integer_tier = mini_integer_tier;
#if defined(__HIPCC__)
    static constexpr auto& embed_hip = enqueue_mini_hip_embeddings;
    static constexpr auto& head_hip = enqueue_mini_hip_head;
    static auto dense_rows_hip(auto&&... args) {
        return enqueue_mini_hip_dense_rows(std::forward<decltype(args)>(args)...);
    }
#else
    static constexpr auto& embed_cuda = enqueue_mini_cuda_embeddings;
    static auto dense_rows_cuda(auto&&... args) {
        return enqueue_mini_cuda_dense_rows(std::forward<decltype(args)>(args)...);
    }
    static auto logits_cuda(const std::uint16_t* matrix, const float* input, float* scores,
                            unsigned rows, mini_gpu::Stream stream) {
        return enqueue_mini_cuda_logits(matrix, input, scores, rows, stream);
    }
#endif
    static constexpr auto screen_lanes(auto... args) {
        return mini_screen_lanes(args...);
    }
    static constexpr auto& group_refusal = mini_group_refusal;
    static constexpr auto call_tail_rows(std::size_t rows, unsigned chunk, unsigned capacity, auto admits) {
        return mini_call_tail_rows(rows, chunk, capacity, admits);
    }
    static constexpr auto& prefill_tail_rows = mini_prefill_tail_rows;
    static constexpr auto admitted_tail_capacity(unsigned chunk, unsigned capacity, auto admits) {
        return mini_admitted_tail_capacity(chunk, capacity, admits);
    }
    static constexpr auto& served_prefill_emits_first = mini_served_prefill_emits_first;

    static kv::Form kv_form(kv::Form form, [[maybe_unused]] unsigned kv_host_tail_rows,
                           [[maybe_unused]] bool paged) {
#if defined(__HIPCC__)
        require_mini_kv_host_tail(kv_host_tail_rows, "hip");
        if (!paged && form != kv::Form::bf16)
            throw std::invalid_argument("Inkling HIP compact KV requires the paged FP8, INT8, INT4 or NVFP4 binding");
#endif
        return form;
    }
    static auto embed(const Weights& weights) { return weights.bf16("embed.weight"); }
    static auto embed_norm(const Weights& weights) { return weights.bf16("embed_norm.weight"); }
    static auto norm(const Weights& weights) { return weights.bf16("norm.weight"); }
    static auto unembed(const Weights& weights) { return weights.bf16("unembed.weight"); }

    static constexpr float draft_embed_epsilon = 1e-6F;
    static bool dspark_row_window() { return envcfg::flag("STRIX_INK_DSPARK_ROW_WINDOW", false, EnvFlagMatch::exact); }
    static bool refuse_group_taps() { return envcfg::flag("STRIX_INKLING_GROUP_TAPS_REFUSE", true); }
    static bool serve_slot_tapes() { return envcfg::flag("STRIX_INKLING_SERVE_SLOT_TAPES", true); }
    static bool mixed_screened_head() { return envcfg::flag("STRIX_INKLING_MIXED_SCREENED_HEAD", true); }
    static bool served_head_wide() { return envcfg::flag("STRIX_INKLING_SERVED_HEAD_WIDE", true); }
    static bool hip_eager_lanes() { return envcfg::flag("STRIX_INKLING_HIP_LANES", true); }
};

using MiniResidentDecoder = serve::ResidentDecoder<MiniResidentModel>;

}  // namespace strix::inkling2

namespace strix::serve {
extern template class ResidentDecoder<inkling2::MiniResidentModel>;
}  // namespace strix::serve
