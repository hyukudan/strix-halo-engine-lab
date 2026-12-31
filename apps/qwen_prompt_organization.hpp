#pragma once
#include "qwen_effective_config.hpp"
#include "strix/hip_launcher_catalog.hpp"
#include "strix/known_prefix_prefill.hpp"
#include "strix/session_executor_handoff.hpp"
#include "strix/model_tensor_index.hpp"
#include "strix/execution_tensor_access.hpp"
#include "strix/qsa_input_prefetch.hpp"
#include "strix/shared_expert_prefetch.hpp"
#include "strix/lane_chain_hyper_output.hpp"
#include "strix/qwen_router_bf16.hpp"

namespace strix::decode_cli {
// Shared CLI/admission tensor checks, before any device allocation.
inline void validate_prompt_tensor_contract(const Options& options, const ModelContract& model,
    const ModelManifest& manifest,
    const CompiledSerialExecution& compiled, const ExecutionTensorAccessPlan& access_plan) {
    if (numerical_profile_hc_splitk(options.numerical_profile)) {
        const bool q4 = model.name == model_data::qwen4_35b_a3b::name;
        const auto canonical = q4 ? ModelContract::qwen4_35b_a3b() : ModelContract::qwen38_flash_next();
        if (model.name != canonical.name || model.hidden_layers != canonical.hidden_layers ||
            model.hidden_size != canonical.hidden_size || model.hc_count != canonical.hc_count ||
            model.hc_lowrank != canonical.hc_lowrank)
            throw std::invalid_argument("HC numerical profile requires canonical model geometry before allocation");
        const auto width = model.hidden_size * model.hc_count;
        const auto rank = model.hc_lowrank;
        const auto projection_bytes = width / 32U * 34U * rank;
        const auto inject_bytes = (q4 ? width / 32U * 34U : width * 4U) * model.hc_count;
        const auto require_hc_tensor = [&](std::uint32_t step, std::uint32_t slot,
            std::uint32_t type, std::vector<std::uint64_t> dimensions, std::uint64_t bytes) {
            const auto* access = strix::find_execution_tensor_access(access_plan, step, slot);
            if (!access || access->tensor_indices.size() != 1U || access->tensor_indices[0] >= manifest.tensors.size())
                throw std::invalid_argument("HC numerical profile requires complete canonical tensor access before allocation");
            const auto& tensor = manifest.tensors[access->tensor_indices[0]];
            if (tensor.ggml_type != type || tensor.dimensions != dimensions || tensor.byte_size != bytes)
                throw std::invalid_argument("HC numerical profile tensor format, shape or extent differs before allocation");
        };
        for (const auto& step : compiled.execution.steps) {
            if (step.op != strix::SerialOp::attn_hyper_mix && step.op != strix::SerialOp::mlp_hyper_mix &&
                step.op != strix::SerialOp::final_hyper_mix) continue;
            require_hc_tensor(step.id, 0U, 0U, {width}, width * 4U);
            require_hc_tensor(step.id, 1U, 8U, {width, rank}, projection_bytes);
            require_hc_tensor(step.id, 2U, 8U, {rank, width}, projection_bytes);
            if (step.op != strix::SerialOp::final_hyper_mix)
                require_hc_tensor(step.id, 3U, q4 ? 8U : 0U, {width, model.hc_count}, inject_bytes);
        }
    }
}
struct PromptCompilerRequests {
    ExecutionBindingRequest binding;
    ExecutionBufferRequest buffers;
    HipLauncherCatalogConfig catalog;
};

inline void bind_prompt_capability(HipLauncherCatalogConfig& catalog, const Options& options) {
    catalog.fast_prefill_components |= capability_prompt_components(options);
    if (options.prompt_moe_wmma) catalog.fast_prefill_components |= prompt_moe_w4a4_components(options);
    catalog.qsa_fast_int8 = options.qsa_fast_int8;
    catalog.capability_prefill_f16 = options.capability_prompt_f16 & kFastPrefillCapWmma;
    const auto tier = lever_tier(options.product_profile.profile);
    // Cohort-only arithmetic (in particular the A8 head) has no serial
    // counterpart. An expanded verifier must reproduce the selected target.
    catalog.product_tier_fast = !options.baseline && !options.product_profile.moe_expansion.active() &&
        (tier == qwen_lever::Tier::fast || tier == qwen_lever::Tier::turbo);
    catalog.prefill_hc_recompute_default = !options.baseline &&
        (tier == qwen_lever::Tier::fast || tier == qwen_lever::Tier::turbo) &&
        (catalog.capability_prefill_f16 & kFastPrefillCapHcInjectNorm) != 0U;
}

// The serial route buffers of one load: the fused route status word and the shared-expert gate slot behind the
// router's top-k weights. Both change the serial arena (execution_buffers.cpp), so every compile of the load takes
// them from here: the decode plan, its prefill sibling (sibling executions share one arena layout), the graph plan
// and the host planner that sizes and identifies them before HIP setup. Geometry comes from the manifest; the
// switches are the launchers' own (STRIX_MOE_ROUTE_VALIDATE_FUSED, STRIX_ROUTER_SHARED_GATE; the baseline keeps both off).
struct SerialRouteBuffers {
    bool moe_route_validation = false;
    bool shared_router_gate = false;
};
inline SerialRouteBuffers serial_route_buffers(const Options& options, const ModelManifest& manifest,
    bool moe_expansion_active) {
    SerialRouteBuffers buffers;
    buffers.moe_route_validation = (moe_expansion_active && options.parallel_moe_router) ||
        (!options.baseline && strix::envcfg::flag("STRIX_MOE_ROUTE_VALIDATE_FUSED", true));
    buffers.shared_router_gate = !options.baseline && options.parallel_moe_router &&
        strix::envcfg::flag("STRIX_ROUTER_SHARED_GATE", true) && qwen_shared_router_gate_present(manifest);
    return buffers;
}

// Host plan construction only: no launcher objects, registration or HIP calls.
// A graph request builds the separate device-input decode plan. The prompt
// itself always uses the ordinary eager plan.
inline PromptCompilerRequests prompt_compiler_requests(const Options& options,
    const ModelContract& model, const ModelManifest& manifest) {
    const bool graph_mode = options.execution.mode == DecodeExecutionMode::graph;
    const auto hc_splitk_f32 = numerical_profile_hc_splitk(options.numerical_profile);
    const auto hc_deferred_norm = numerical_profile_hc_deferred_norm(options.numerical_profile);
    const auto a8_down_q51 = numerical_profile_q51_a8_down(options.numerical_profile);
    const auto a8_down_q80 = numerical_profile_q80_a8_down(options.numerical_profile);
    const auto q5k_a8_gateup = numerical_profile_q5k_a8_gateup(options.numerical_profile);
    const auto dense_a8 = numerical_profile_dense_a8(options.numerical_profile);
    // The same plans as the decode builder (hip_decode_token_main.cpp): layer/step lists only for an enabled
    // organization. A base without --prefetch-q8-qsa-input, --prefetch-q8-shared-expert or --lane-chain-hyper-output
    // (an explicit organization) otherwise failed "... requires opt-in" in the serving memory check (issue 758).
    const auto qsa_prefetch_plan = options.prefetch_q8_qsa_input ?
        qsa_input_prefetch::build_plan(model, manifest) : qsa_input_prefetch::Plan{};
    const auto shared_prefetch_plan = options.prefetch_q8_shared_expert ?
        shared_expert_prefetch::build_plan(model, manifest) : shared_expert_prefetch::Plan{};
    const auto wave_router_admission = WaveRouterManifestAdmission::create(manifest);
    HipModelResidencyPolicy policy;
    policy.mode = options.residency;
    if (graph_mode) {
        policy.promote_file_backed_candidates = true;
        policy.coalesce_gap_bytes = options.coalesce_gap_bytes;
        policy.keep_q8_planes4 = qwen::profile::q8_layout(options.product_profile) == q8_decode::Layout::planes4;
    }
    const auto lane_chain_steps = options.lane_chain_hyper_output ?
        lane_chain_hyper_output_steps(model, manifest, policy) : std::vector<std::uint32_t>{};
    strix::ExecutionBindingRequest
        binding_request;
    binding_request.logical_rows = 1;
    binding_request.request_concurrency = 1;
    binding_request.minimum_qualification =
        strix::kernels::
            QualificationStatus::
                experimental;

    binding_request.require_graph_safe = graph_mode;
    binding_request.device_graph_inputs = graph_mode;
    strix::HipLauncherCatalogConfig catalog_config;
    catalog_config.moe_expansion = binding_request.moe_expansion = options.product_profile.moe_expansion.plan;
    catalog_config.activation = strix::HipActivationStorage::bf16;
    catalog_config.enable_device_graph_inputs = graph_mode;
    catalog_config.parallel_hyper_mix = options.parallel_hyper_mix;
    catalog_config.staged_hyper_projections = options.staged_hyper_projections;
    catalog_config.fused_staged_hyper_mix = options.fused_staged_hyper_mix;
    catalog_config.typed_hyper_projection = options.typed_hyper_projection;
    catalog_config.prefetch_typed_hyper_rows = options.prefetch_typed_hyper_rows;
    catalog_config.prefetch_hc_projection_next_tile = options.prefetch_hc_projection_next_tile;
    catalog_config.numerical_profile = options.numerical_profile;
    bind_prompt_capability(catalog_config, options);
    // The HC split-K numerical profiles, or the FAST capability lever (eager only: the split-K launcher is not graph safe).
    const bool hc_splitk_projection = hc_splitk_f32 || (options.hc_splitk_capability && !graph_mode);
    catalog_config.splitk_hyper_projection = hc_splitk_projection;
    catalog_config.splitk_hyper_rows_eager = options.hc_splitk_capability && !graph_mode;
    catalog_config.splitk_deferred_norm = hc_deferred_norm;
    catalog_config.splitk_hyper_projection_fp64 = false;
    catalog_config.arithmetic_stats = nullptr;
    binding_request.prefetch_hc_projection_next_tile = options.prefetch_hc_projection_next_tile;
    catalog_config.prefetch_q8_hyper_output = options.prefetch_q8_hyper_output;
    catalog_config.lane_chain_hyper_output=options.lane_chain_hyper_output;
    catalog_config.hc_q8_injection = options.hc_q8_injection;
    catalog_config.hc_lane_chain_projection = options.hc_lane_chain_projection && !hc_splitk_projection;
    catalog_config.moe_wave_rows = options.moe_wave_rows;
    catalog_config.moe_decode_dot2 = options.moe_decode_dot2;
    catalog_config.moe_wave_pair = options.moe_wave_pair;
    catalog_config.moe_h32_stage = options.moe_h32_stage;
    binding_request.lane_chain_hyper_output=options.lane_chain_hyper_output;
    binding_request.lane_chain_hyper_output_eligible_steps=lane_chain_steps;
    catalog_config.virtual_q8_lm_head = options.virtual_q8_lm_head;
    catalog_config.prefetch_q8_lm_head = options.prefetch_q8_lm_head;
    catalog_config.wave8_q8_lm_head = options.wave8_q8_lm_head;
    catalog_config.wave8_q8_gdn_input = options.wave8_q8_gdn_input;
    catalog_config.gdn_recurrent_layout = binding_request.gdn_recurrent_layout = options.gdn_recurrent_layout;
    catalog_config.gdn_recurrent_storage = binding_request.gdn_recurrent_storage = options.gdn_recurrent_storage;
    catalog_config.wave8_q8_gdn_output = options.wave8_q8_gdn_output;
    catalog_config.wave8_q8_qsa_output = options.wave8_q8_qsa_output;
    binding_request.prefetch_q8_lm_head = options.prefetch_q8_lm_head;
    binding_request.wave8_q8_lm_head = options.wave8_q8_lm_head;
    binding_request.wave8_q8_gdn_input = options.wave8_q8_gdn_input;
    binding_request.wave8_q8_gdn_output = options.wave8_q8_gdn_output;
    binding_request.wave8_q8_qsa_output = options.wave8_q8_qsa_output;
    catalog_config.batched_moe_activation = options.batched_moe_activation;
    binding_request.batched_moe_activation = options.batched_moe_activation;
    catalog_config.q4k_a8g32_gate_up = options.q4k_a8g32_gate_up;
    catalog_config.grouped_exact_q51_down = options.grouped_exact_q51_down;
    catalog_config.q51_slot_parallel_down = options.q51_slot_parallel_down;
    catalog_config.qsa_hierarchical_selection = options.qsa_hierarchical_selection;
    catalog_config.sparse_key_selection_stats = nullptr;
    catalog_config.qsa_gqa_heads_per_block = binding_request.qsa_gqa_heads_per_block = options.qsa_gqa_heads_per_block;
    catalog_config.qsa_gqa_stats = nullptr;
    binding_request.qsa_hierarchical_selection = options.qsa_hierarchical_selection;
    catalog_config.q4k_a8_stats = nullptr;
    binding_request.q4k_a8g32_gate_up = options.q4k_a8g32_gate_up;
    binding_request.grouped_exact_q51_down = options.grouped_exact_q51_down;
    binding_request.q51_slot_parallel_down = options.q51_slot_parallel_down;
    catalog_config.a8_down_q51 = binding_request.a8_down_q51 = a8_down_q51;
    catalog_config.a8_down_q80 = binding_request.a8_down_q80 = a8_down_q80;
    catalog_config.q5k_a8g32_gate_up = binding_request.q5k_a8g32_gate_up = q5k_a8_gateup;
    catalog_config.dense_a8 = binding_request.dense_a8 = dense_a8;
    catalog_config.deferred_moe_status = options.deferred_moe_status;
    binding_request.deferred_moe_status = options.deferred_moe_status;
    catalog_config.ranked_moe_router_topk = options.ranked_moe_router_topk;
    binding_request.ranked_moe_router_topk = options.ranked_moe_router_topk;
    catalog_config.wave_moe_router_topk = options.wave_moe_router_topk;
    catalog_config.wave_router_manifest_admission = wave_router_admission;
    binding_request.wave_moe_router_topk = options.wave_moe_router_topk;
    catalog_config.staged_moe_router_logits = options.staged_moe_router_logits;
    binding_request.staged_moe_router_logits = options.staged_moe_router_logits;
    catalog_config.parallel_moe_router = options.parallel_moe_router;
    binding_request.parallel_moe_router = options.parallel_moe_router;
    catalog_config.virtual_q8_gdn_input = options.virtual_q8_gdn_input;
    catalog_config.prefetch_q8_gdn_input = options.prefetch_q8_gdn_input;
    catalog_config.prefetch_q8_qsa_input=options.prefetch_q8_qsa_input;
    catalog_config.qsa_input_prefetch_layers=qsa_prefetch_plan.layers;
    catalog_config.qsa_input_prefetch_stats=nullptr;
    binding_request.prefetch_q8_qsa_input=options.prefetch_q8_qsa_input;
    binding_request.qsa_input_prefetch_layers=qsa_prefetch_plan.layers;
    catalog_config.prefetch_q8_shared_expert=options.prefetch_q8_shared_expert;
    catalog_config.shared_expert_prefetch_layers=shared_prefetch_plan.layers;
    catalog_config.shared_expert_prefetch_stats=nullptr;
    binding_request.prefetch_q8_shared_expert=options.prefetch_q8_shared_expert;
    binding_request.shared_expert_prefetch_layers=shared_prefetch_plan.layers;
    catalog_config.virtual_q8_gdn_output = options.virtual_q8_gdn_output;
    strix::ExecutionBufferRequest
        buffer_request;
    buffer_request.logical_rows = 1;
    buffer_request.parallel_moe_router = options.parallel_moe_router;
    buffer_request.moe_expansion = binding_request.moe_expansion;
    const auto route_buffers = serial_route_buffers(options, manifest, buffer_request.moe_expansion.active());
    buffer_request.moe_route_validation = route_buffers.moe_route_validation;
    buffer_request.shared_router_gate = route_buffers.shared_router_gate;
    buffer_request.q4k_a8g32_gate_up = options.q4k_a8g32_gate_up;
    buffer_request.grouped_exact_q51_down = options.grouped_exact_q51_down;
    buffer_request.moe_wave_rows = options.moe_wave_rows;
    buffer_request.q51_slot_parallel_down = options.q51_slot_parallel_down;
    buffer_request.a8_down_q51 = a8_down_q51;
    buffer_request.a8_down_q80 = a8_down_q80;
    buffer_request.q5k_a8g32_gate_up = q5k_a8_gateup;
    buffer_request.dense_a8 = dense_a8;
    buffer_request.qsa_hierarchical_selection = options.qsa_hierarchical_selection;
    buffer_request.qsa_gqa_heads_per_block = options.qsa_gqa_heads_per_block;
    buffer_request.qsa_split_partials = options.qsa_decode_split_k;
    buffer_request.activation_element_bytes =
        2;
    buffer_request.control_element_bytes =
        4;
    buffer_request.index_element_bytes =
        4;
    buffer_request.logit_element_bytes =
        4;
    buffer_request.mlp_intermediate_element_bytes =
        4;

    return {std::move(binding_request), std::move(buffer_request), std::move(catalog_config)};
}
} // namespace strix::decode_cli
