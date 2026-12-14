#pragma once

#include "strix/execution_arena.hpp"
#include "strix/execution_binding.hpp"
#include "strix/execution_buffers.hpp"
#include "strix/execution_io.hpp"
#include "strix/execution_memory.hpp"
#include "strix/execution_plan.hpp"
#include "strix/execution_runtime.hpp"
#include "strix/kernel_registry.hpp"
#include "strix/graph_eligibility.hpp"
#include "strix/model_contract.hpp"
#include "strix/session_state_layout.hpp"
#include "strix/session_state_memory.hpp"

#include <cstdint>

namespace strix {

struct CompiledSerialExecution {
    std::shared_ptr<const HipQwenRotaryTable> rotary_table = nullptr;
    SerialExecutionPlan execution;
    ExecutionBindingPlan bindings;
    SerialExecutionIoPlan io;
    ExecutionArenaPlan arena;

    std::uint64_t kernel_plan_identity = 0;
    std::uint64_t execution_identity = 0;

    std::uint32_t dynamic_steps = 0;
    std::uint32_t non_graph_safe_steps = 0;
    bool whole_plan_graph_safe = false;
    bool device_graph_inputs = false;
    // The indexed-attention row workspace ends with the decode split-K partial extent
    // (ExecutionBufferRequest::qsa_split_partials); packed prefill rows drop it.
    bool qsa_split_partials = false;

    std::uint32_t logical_rows = 1;
    std::uint32_t request_concurrency = 1;
    std::uint64_t vocab_size = 0;
    std::uint64_t max_position_embeddings = 0;
    moe::Expansion moe_expansion{};
};

[[nodiscard]] CompiledSerialExecution compile_serial_execution(
    const ModelContract& model,
    const kernels::KernelRegistry& registry,
    const ExecutionBindingRequest& binding_request,
    const ExecutionBufferRequest& buffer_request,
    std::uint64_t arena_alignment = 256);

[[nodiscard]] GraphCapturePlan prepare_compiled_serial_graph_capture(
    const CompiledSerialExecution& compiled, const ExecutionRuntimeResources& resources,
    const GraphDynamicArguments& arguments, const GraphMemoryRequest& memory);

[[nodiscard]] GraphEligibility assess_compiled_serial_graph_replay(
    const CompiledSerialExecution& compiled, const GraphCapturePlan& capture,
    const ExecutionRuntimeResources& resources, const GraphDynamicArguments& arguments,
    std::uint64_t position);

[[nodiscard]] EagerExecutionResult execute_compiled_serial_eager(
    const CompiledSerialExecution& compiled,
    const ExecutionRuntimeResources& resources,
    const EagerExecutionRequest& request,
    EagerExecutionDispatcher& dispatcher);

[[nodiscard]] EagerExecutionResult execute_compiled_serial_eager(
    const CompiledSerialExecution& compiled,
    const ExecutionMemoryBinding& memory,
    const SerialSessionStateLayout& session_state_layout,
    const SessionStateMemoryBinding& session_state_memory,
    const EagerExecutionRequest& request,
    EagerExecutionDispatcher& dispatcher);

}  // namespace strix
