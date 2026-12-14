#pragma once

#include "strix/model_contract.hpp"
#include "strix/moe/expansion.hpp"

#include <cstdint>

namespace strix {

struct ExecutionBufferRequest {
    std::uint32_t logical_rows = 1;
    std::uint32_t activation_element_bytes = 2;
    std::uint32_t control_element_bytes = 4;
    std::uint32_t index_element_bytes = 4;
    std::uint32_t logit_element_bytes = 4;
    std::uint32_t mlp_intermediate_element_bytes = 4;
    bool parallel_moe_router = false;
    bool q4k_a8g32_gate_up = false;
    bool grouped_exact_q51_down = false;
    // moe-wave-rows (STRIX_QWEN_LEVER_EXT): top_k x 2I FP32 slot workspace after the routed block, 16-byte aligned.
    bool moe_wave_rows = false;
    bool q51_slot_parallel_down = false;
    bool qsa_hierarchical_selection = false;
    std::uint32_t qsa_gqa_heads_per_block = 1;
    // Head-grouped QSA split-K (FAST/TURBO opt-in): each row workspace also holds the split-K partial extent.
    bool qsa_split_partials = false;
    bool a8_down_q51 = false;
    bool a8_down_q80 = false;
    bool q5k_a8g32_gate_up = false;
    bool dense_a8 = false;
    bool shared_router_gate = false;
    // HipResidualPrecision (kept last: positional initializers of the fields above stay valid): element bytes of the
    // HC streams (0 = activation_element_bytes) and the FP32 router-input slot (hidden slot 3; every hidden slot is
    // then sized for FP32 elements).
    std::uint32_t stream_element_bytes = 0;
    bool fp32_router_input = false;
    bool moe_route_validation = false;
    moe::Expansion moe_expansion{};
};

struct ExecutionBufferPlan {
    std::uint32_t logical_rows = 0;

    std::uint64_t expanded_hidden_bytes = 0;
    std::uint64_t hidden_bytes = 0;
    std::uint64_t injection_weight_bytes = 0;
    std::uint64_t route_index_bytes = 0;
    std::uint64_t route_weight_bytes = 0;
    std::uint64_t logits_bytes = 0;
    std::uint64_t mlp_intermediate_bytes = 0;
    std::uint64_t gdn_workspace_bytes = 0;
    std::uint64_t ple_workspace_bytes = 0;
    std::uint64_t indexed_attention_workspace_bytes = 0;
    std::uint64_t hyper_workspace_bytes = 0;

    std::uint32_t expanded_hidden_buffers = 2;
    std::uint32_t hidden_buffers = 3;

    std::uint64_t peak_internal_bytes = 0;
    std::uint64_t peak_with_materialized_logits_bytes = 0;
    std::uint64_t router_workspace_bytes = 0;
};

[[nodiscard]] ExecutionBufferPlan build_serial_execution_buffer_plan(
    const ModelContract& model,
    const ExecutionBufferRequest& request);

}  // namespace strix
