#pragma once
#include "strix/execution_resources.hpp"
#include "strix/graph_inputs.hpp"
#include "strix/ple_device_gather.hpp"
#include "strix/ple_embedding_lookup.hpp"

namespace strix {
void validate_graph_ple_bindings(const PleHistoryHashContract&, std::uint32_t vocabulary_size,
    std::uint64_t context_tokens, const RuntimeTensorBinding& table,
    const GraphDynamicArguments&, const ExecutionMemoryBinding& status,
    const ExecutionBufferAddress& gathered, const ExecutionMemoryBinding& history_input,
    const ExecutionMemoryBinding& history_output,
    // GGML type of the resident table; its stored row bytes come from ple_resident_row_bytes
    // (BF16, Q8_0, Q5_1 and IQ4_NL are admitted). The gathered rows stay BF16 (row_bytes = head_dim * 2).
    std::uint32_t table_ggml_type = 30U,
    // Device-resident history: history_input and history_output are the same binding, advanced in
    // place by the history kernel after the gather. False keeps the two disjoint views.
    bool resident_history = false);

// PLE mode of a captured graph over an owner's resources (ple_device::graph_mode). `launcher_device_path`
// states that the bound PLE launcher captures the device gather; `model_contract` is the hash contract that
// launcher derives from the model. The table facts are read from the resources' one n-gram table.
// `host_prefix_allowed` admits ple_device::GraphMode::host_prefix where the device gather is absent.
[[nodiscard]] ple_device::GraphModeDecision assess_graph_ple_mode(const ExecutionRuntimeResources& resources,
    const PleHistoryHashContract& model_contract, bool launcher_device_path, bool host_prefix_allowed = false);

// The resources as a captured graph in device PLE mode consumes them: the same bindings without the host
// lookup members, which the captured step never reads. Graph capture and replay eligibility are assessed
// on this view; the owner's eager fallback keeps the full resources.
[[nodiscard]] ExecutionRuntimeResources graph_ple_device_view(const ExecutionRuntimeResources& resources);
}
