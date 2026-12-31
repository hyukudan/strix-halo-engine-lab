#include "strix/execution_buffers.hpp"

#include "moe_core/route_validation.hpp"

#include "strix/indexed_attention_workspace.hpp"
#include "strix/moe_q4k_a8_runtime.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"

#include "strix/ple_workspace.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace strix {
namespace {

std::uint64_t checked_add(std::uint64_t left, std::uint64_t right) {
    if (right > std::numeric_limits<std::uint64_t>::max() - left) {
        throw std::overflow_error("execution buffer addition overflow");
    }
    return left + right;
}

std::uint64_t checked_mul(std::uint64_t left, std::uint64_t right) {
    if (left != 0 &&
        right > std::numeric_limits<std::uint64_t>::max() / left) {
        throw std::overflow_error("execution buffer multiplication overflow");
    }
    return left * right;
}

std::uint64_t product(
    std::uint64_t a,
    std::uint64_t b,
    std::uint64_t c) {
    return checked_mul(checked_mul(a, b), c);
}

}  // namespace

ExecutionBufferPlan build_serial_execution_buffer_plan(
    const ModelContract& model,
    const ExecutionBufferRequest& request) {
    if (const auto error = model.validate(); !error.empty()) {
        throw std::invalid_argument(error);
    }
    if (request.logical_rows == 0 ||
        request.activation_element_bytes == 0 ||
        request.control_element_bytes == 0 ||
        request.index_element_bytes == 0 ||
        request.logit_element_bytes == 0 ||
        request.mlp_intermediate_element_bytes == 0) {
        throw std::invalid_argument(
            "execution buffer row and element sizes must be non-zero");
    }

    const auto top_k = moe::execution_top_k(request.moe_expansion, model.num_experts_per_token, model.num_experts);
    if (request.moe_expansion.active() && (!model.norm_topk_probability || request.logical_rows != 1U ||
        request.activation_element_bytes != 2U || request.index_element_bytes != 4U || request.control_element_bytes != 4U ||
        request.mlp_intermediate_element_bytes != 4U || request.q4k_a8g32_gate_up || request.fp32_router_input ||
        (request.parallel_moe_router && !request.moe_route_validation)))
        throw std::invalid_argument("MoE expansion needs one BF16 target row, FP32 slots and validated router storage");
    if(request.grouped_exact_q51_down && !request.q4k_a8g32_gate_up)
        throw std::invalid_argument("grouped exact Q5_1 down requires Q4K A8 slot workspace");
    if (request.q51_slot_parallel_down && !request.grouped_exact_q51_down)
        throw std::invalid_argument("Q5_1 slot-parallel down requires grouped Q5_1 workspace");
    if (request.q5k_a8g32_gate_up && (!request.a8_down_q51 || !request.a8_down_q80))
        throw std::invalid_argument("Q5K A8 gate/up requires both A8 down formats");
    namespace q4 = model_data::qwen4_35b_a3b;
    const bool q4_down = !request.a8_down_q80 && model.name == q4::name &&
        model.hidden_size == q4::dims::hidden && model.moe_intermediate_size == q4::moe::intermediate &&
        model.num_experts == q4::moe::experts && model.num_experts_per_token == q4::moe::top_k;
    if ((request.a8_down_q51 || request.a8_down_q80) &&
        (!request.a8_down_q51 || !request.q4k_a8g32_gate_up || !request.q51_slot_parallel_down ||
         request.logical_rows != 1 || request.activation_element_bytes != 2 ||
         (!q4_down && (model.hidden_size != 2560 || model.moe_intermediate_size != 640 ||
                       model.num_experts != 512 || model.num_experts_per_token != 10))))
        throw std::invalid_argument("A8 down workspace requires canonical one-row Q4K A8 topology");

    if ((request.stream_element_bytes != 0U && request.stream_element_bytes != 2U && request.stream_element_bytes != 4U) ||
        ((request.stream_element_bytes > request.activation_element_bytes || request.fp32_router_input) &&
         model.hc_count <= 1U))
        throw std::invalid_argument("residual precision requires 2- or 4-byte HC streams of a hyper-connection model");

    ExecutionBufferPlan plan;
    plan.logical_rows = request.logical_rows;

    plan.expanded_hidden_bytes =
        product(
            request.logical_rows,
            checked_mul(model.hidden_size, model.hc_count),
            request.stream_element_bytes ? request.stream_element_bytes : request.activation_element_bytes);

    plan.hidden_bytes =
        product(
            request.logical_rows,
            model.hidden_size,
            request.fp32_router_input ? std::max<std::uint32_t>(request.activation_element_bytes, 4U)
                                      : request.activation_element_bytes);

    plan.injection_weight_bytes =
        product(
            request.logical_rows,
            model.hc_count,
            request.control_element_bytes);

    plan.route_index_bytes =
        product(
            request.logical_rows,
            top_k,
            request.index_element_bytes);

    if (moe_core::serial_route_validation(request.moe_route_validation, request.parallel_moe_router,
            request.logical_rows, 1U) && request.index_element_bytes == sizeof(std::uint32_t))
        plan.route_index_bytes = checked_add(moe_core::route_status_offset(top_k),
            moe_core::route_status_bytes);

    plan.route_weight_bytes =
        product(
            request.logical_rows,
            top_k,
            request.control_element_bytes);

    if (request.shared_router_gate && request.logical_rows == 1U && request.parallel_moe_router &&
        request.control_element_bytes == sizeof(float))
        plan.route_weight_bytes = checked_add(plan.route_weight_bytes, sizeof(float));

    plan.logits_bytes =
        product(
            request.logical_rows,
            model.vocab_size,
            request.logit_element_bytes);

    plan.mlp_intermediate_bytes =
        product(
            request.logical_rows,
            checked_mul(
                std::max(
                    model.moe_intermediate_size,
                    model.shared_expert_intermediate_size),
                2ULL),
            request.mlp_intermediate_element_bytes);
    // Routed expert outputs accumulate across all selected experts in FP32,
    // with a device validation word, before conversion to activation storage.
    const auto routed_workspace_bytes = checked_mul(request.logical_rows,
        checked_add(checked_mul(checked_add(checked_mul(model.moe_intermediate_size, 2ULL),
                                           model.hidden_size), model.bytes_fp32), 4ULL));
    plan.mlp_intermediate_bytes = std::max(plan.mlp_intermediate_bytes, routed_workspace_bytes);
    if (request.moe_wave_rows) {
        // hip_moe_experts_launcher wave_rows_slots_offset + top_k x 2I floats (one serial row).
        const auto block = checked_add(checked_mul(checked_add(checked_mul(model.moe_intermediate_size, 2ULL),
            model.hidden_size), model.bytes_fp32), 4ULL + 15ULL) & ~15ULL;
        const auto slots = checked_mul(checked_mul(checked_mul(top_k, 2ULL),
            model.moe_intermediate_size), model.bytes_fp32);
        plan.mlp_intermediate_bytes = std::max(plan.mlp_intermediate_bytes,
            checked_mul(request.logical_rows, checked_add(block, slots)));
    }
    if (request.q4k_a8g32_gate_up) {
        if (request.logical_rows != 1 || request.control_element_bytes != 4 ||
            request.index_element_bytes != 4 || request.mlp_intermediate_element_bytes != 4 ||
            (request.activation_element_bytes != 2 && request.activation_element_bytes != 4))
            throw std::invalid_argument("Q4K A8 runtime requires C1 and typed FP32 workspace");
        const auto layout = moe_q4k_a8::build_runtime_workspace(model.hidden_size,
            model.moe_intermediate_size, model.num_experts, top_k,
            request.q51_slot_parallel_down, request.a8_down_q51 || request.a8_down_q80);
        plan.mlp_intermediate_bytes = std::max(plan.mlp_intermediate_bytes, layout.total_bytes);
    }


    const auto gdn_key_width =
        checked_mul(
            model.gdn_key_heads,
            model.gdn_key_head_dim);
    const auto gdn_value_width =
        checked_mul(
            model.gdn_value_heads,
            model.gdn_value_head_dim);
    const auto gdn_conv_width =
        checked_add(
            checked_mul(
                gdn_key_width,
                2ULL),
            gdn_value_width);
    const auto gdn_workspace_elements =
        checked_add(
            checked_add(
                gdn_conv_width,
                gdn_value_width),
            checked_add(
                checked_mul(
                    model.gdn_value_heads,
                    2ULL),
                gdn_value_width));
    plan.gdn_workspace_bytes =
        product(
            request.logical_rows,
            gdn_workspace_elements,
            model.bytes_fp32);

    const auto ple_workspace =
        build_ple_workspace_layout(
            model);
    plan.ple_workspace_bytes =
        checked_mul(
            request.logical_rows,
            ple_workspace.total_bytes);

    auto indexed_workspace =
        build_indexed_attention_workspace_layout(
            model, 256, request.qsa_hierarchical_selection, request.qsa_gqa_heads_per_block);
    if (request.qsa_split_partials) indexed_workspace = append_qsa_split_partials(indexed_workspace, model);
    plan.indexed_attention_workspace_bytes =
        checked_mul(
            request.logical_rows,
            indexed_workspace.total_bytes);
    plan.hyper_workspace_bytes = product(request.logical_rows,
        checked_add(checked_mul(model.hidden_size, model.hc_count), model.hc_lowrank), model.bytes_fp32);

    if (request.parallel_moe_router) {
        const auto raw = product(request.logical_rows, model.num_experts, sizeof(float));
        plan.router_workspace_bytes = checked_add(raw, 255ULL) & ~255ULL;
    }

    const auto attn_inject_peak =
        checked_add(
            checked_add(
                checked_mul(
                    plan.expanded_hidden_bytes,
                    plan.expanded_hidden_buffers),
                plan.hidden_bytes),
            plan.injection_weight_bytes);

    const auto moe_branch_peak =
        checked_add(
            checked_add(
                checked_add(
                    plan.expanded_hidden_bytes,
                    checked_mul(
                        plan.hidden_bytes,
                        plan.hidden_buffers)),
                plan.injection_weight_bytes),
            checked_add(
                checked_add(
                    plan.route_index_bytes,
                    plan.route_weight_bytes),
                plan.mlp_intermediate_bytes));

    const auto gdn_core_peak =
        checked_add(
            attn_inject_peak,
            plan.gdn_workspace_bytes);

    const auto ple_peak =
        checked_add(
            checked_mul(
                plan.expanded_hidden_bytes,
                2ULL),
            plan.ple_workspace_bytes);

    const auto indexed_attention_peak =
        checked_add(
            checked_add(
                checked_add(
                    plan.expanded_hidden_bytes,
                    checked_mul(
                        plan.hidden_bytes,
                        2ULL)),
                plan.injection_weight_bytes),
            plan.indexed_attention_workspace_bytes);

    plan.peak_internal_bytes =
        std::max({
            gdn_core_peak,
            moe_branch_peak,
            ple_peak,
            indexed_attention_peak,
            checked_add(attn_inject_peak, plan.hyper_workspace_bytes),
            checked_add(checked_add(checked_add(plan.expanded_hidden_bytes, plan.hidden_bytes),
                                   plan.injection_weight_bytes),
                        checked_add(checked_add(plan.route_index_bytes, plan.route_weight_bytes),
                                    plan.router_workspace_bytes)),
        });

    const auto logits_stage_peak =
        checked_add(plan.hidden_bytes, plan.logits_bytes);
    plan.peak_with_materialized_logits_bytes =
        std::max(plan.peak_internal_bytes, logits_stage_peak);

    return plan;
}

}  // namespace strix
