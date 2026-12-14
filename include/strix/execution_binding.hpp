#pragma once

#include "strix/execution_plan.hpp"
#include "strix/gdn_recurrent_layout.hpp"
#include "strix/gdn_recurrent_storage.hpp"
#include "strix/kernel_registry.hpp"
#include "strix/moe/expansion.hpp"
#include "strix/model_contract.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace strix {

struct ExecutionBindingRequest {
    std::uint32_t logical_rows = 1;
    std::uint32_t request_concurrency = 1;
    bool require_graph_safe = false;
    kernels::QualificationStatus minimum_qualification =
        kernels::QualificationStatus::oracle_matched;
    // Explicit C1 device-input graph topology; requires graph-safe selections.
    bool device_graph_inputs = false;
    bool prefetch_q8_lm_head = false;
    bool wave8_q8_lm_head = false;
    bool wave8_q8_gdn_input = false;
    bool wave8_q8_gdn_output = false;
    bool wave8_q8_qsa_output = false;
    bool parallel_moe_router = false;
    bool staged_moe_router_logits = false;
    bool ranked_moe_router_topk = false;
    bool wave_moe_router_topk = false;
    bool prefetch_q8_qsa_input = false;
    std::vector<std::uint32_t> qsa_input_prefetch_layers;
    bool q4k_a8g32_gate_up = false;
    bool batched_moe_activation = false;
    bool grouped_exact_q51_down = false;
    bool q51_slot_parallel_down = false;
    bool lane_chain_hyper_output = false;
    bool prefetch_hc_projection_next_tile = false;
    std::vector<std::uint32_t> lane_chain_hyper_output_eligible_steps;
    bool deferred_moe_status = false;
    bool prefetch_q8_shared_expert = false;
    std::vector<std::uint32_t> shared_expert_prefetch_layers;
    HipGdnRecurrentLayout gdn_recurrent_layout = HipGdnRecurrentLayout::baseline;
    bool qsa_hierarchical_selection = false;
    std::uint32_t qsa_gqa_heads_per_block = 1;
    // Borrowed only during compilation; no tuning search runs in the token loop.
    const kernels::OfflineTuningPlan* offline_tuning = nullptr;
    GdnRecurrentStorage gdn_recurrent_storage = GdnRecurrentStorage::key_value;
    bool a8_down_q51 = false;
    bool a8_down_q80 = false;
    bool q5k_a8g32_gate_up = false;
    bool dense_a8 = false;
    // Non-zero for a prefill execution whose launchers run prefill-only arithmetic over the same
    // kernel plan (fast prefill profiles): folded into the kernel-plan and execution identities.
    std::uint64_t prefill_arithmetic_identity = 0;
    moe::Expansion moe_expansion{};
};

struct ExecutionKernelBinding {
    std::uint32_t step_id = 0;
    SerialOp op = SerialOp::token_embedding;
    std::optional<kernels::OperatorFamily> family;
    std::optional<std::string> kernel_id;
    bool host_or_runtime_step = false;
    std::optional<kernels::TuningSelectionReason> tuning_selection_reason;
};

struct ExecutionBindingPlan {
    std::vector<ExecutionKernelBinding> bindings;
    std::uint32_t bound_steps = 0;
    std::uint32_t missing_steps = 0;
    std::uint32_t host_or_runtime_steps = 0;
};

[[nodiscard]] std::optional<kernels::OperatorFamily>
operator_family_for(SerialOp op) noexcept;

[[nodiscard]] kernels::ShapeClass execution_shape_for(
    const ModelContract& model,
    SerialOp op,
    const ExecutionBindingRequest& request);

[[nodiscard]] ExecutionBindingPlan bind_serial_execution_plan(
    const ModelContract& model,
    const SerialExecutionPlan& plan,
    const kernels::KernelRegistry& registry,
    const ExecutionBindingRequest& request);

}  // namespace strix
