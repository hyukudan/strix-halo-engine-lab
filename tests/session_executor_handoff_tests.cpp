#include "strix/session_executor_handoff.hpp"
#include "strix/execution_buffers.hpp"

#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

int failures = 0;

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

template <class Work> void rejects(Work&& work, const char* message) {
    bool rejected = false;
    try { work(); } catch (const std::invalid_argument&) { rejected = true; }
    expect(rejected, message);
}

// Registry whose variants carry `prefix` in their ids: two prefixes give two executions with the
// same steps, IO and arena and different kernel bindings (arithmetic), i.e. siblings.
strix::kernels::KernelRegistry make_registry(const strix::ModelContract& model,
    const strix::ExecutionBindingRequest& request, const std::string& prefix, const std::string& route_suffix = {}) {
    strix::kernels::KernelRegistry registry;
    std::set<std::string> added;
    for (const auto& step : strix::build_serial_decode_execution_plan(model).steps) {
        const auto family = strix::operator_family_for(step.op);
        if (!family) continue;
        const auto shape = strix::execution_shape_for(model, step.op, request);
        const auto key = std::to_string(static_cast<unsigned>(*family)) + "." + std::to_string(shape.auxiliary_size);
        if (!added.insert(key).second) continue;
        strix::kernels::KernelVariant variant;
        variant.id = prefix + key + (step.op == strix::SerialOp::moe_route ? route_suffix : std::string());
        variant.family = *family;
        variant.phase = strix::kernels::ExecutionPhase::decode;
        variant.shape = shape;
        variant.wave = strix::kernels::WaveSize::wave32;
        variant.resources.workgroup_threads = 256;
        variant.numerics.input_precision = "bf16";
        variant.numerics.accumulator_precision = "fp32";
        variant.numerics.output_precision = "bf16";
        variant.numerics.row_invariant = true;
        variant.numerics.deterministic = true;
        variant.qualification = strix::kernels::QualificationStatus::oracle_matched;
        variant.graph_safe = true;
        variant.input_layout = "test";
        variant.output_layout = "test";
        variant.compiler_identity = "test";
        registry.add(variant);
    }
    return registry;
}

} // namespace

int main() {
    const auto model = strix::ModelContract::qwen38_flash_next();
    strix::ExecutionBindingRequest binding_request;
    binding_request.logical_rows = 1;
    binding_request.request_concurrency = 1;
    strix::ExecutionBufferRequest buffer_request;
    buffer_request.logical_rows = 1;
    const auto registry_a = make_registry(model, binding_request, "decode.");
    const auto registry_b = make_registry(model, binding_request, "prefill.");
    const auto decode = strix::compile_serial_execution(model, registry_a, binding_request, buffer_request, 256);
    const auto prefill = strix::compile_serial_execution(model, registry_b, binding_request, buffer_request, 256);
    const auto wide_arena = strix::compile_serial_execution(model, registry_b, binding_request, buffer_request, 512);

    expect(decode.execution_identity != prefill.execution_identity &&
           decode.kernel_plan_identity != prefill.kernel_plan_identity,
           "different kernel bindings give different execution identities");
    strix::validate_sibling_serial_executions(prefill, decode);
    strix::validate_sibling_serial_executions(decode, prefill);
    rejects([&] { strix::validate_sibling_serial_executions(decode, decode); },
        "an execution is not its own sibling");
    rejects([&] { strix::validate_sibling_serial_executions(wide_arena, decode); },
        "a different arena layout is not a sibling");
    {
        // Issue #758: the decode request carries the default-on shared router gate slot and fused route status
        // word (STRIX_ROUTER_SHARED_GATE, STRIX_MOE_ROUTE_VALIDATE_FUSED). A split prefill sibling copies that
        // request, so the pair shares one arena; a sibling that drops either field sizes the route buffers
        // differently and is refused before it could view the decode scratch.
        auto routed_binding = binding_request;
        routed_binding.parallel_moe_router = true;
        const auto routed_registry_a = make_registry(model, routed_binding, "decode.", ".parallel");
        const auto routed_registry_b = make_registry(model, routed_binding, "prefill.", ".parallel");
        auto routed = buffer_request;
        routed.parallel_moe_router = true;
        routed.shared_router_gate = true;
        routed.moe_route_validation = true;
        const auto routed_plan = strix::build_serial_execution_buffer_plan(model, routed);
        const auto top_k = static_cast<std::uint64_t>(model.num_experts_per_token);
        expect(routed_plan.route_weight_bytes == top_k * sizeof(float) + sizeof(float) &&
               routed_plan.route_index_bytes == ((top_k * sizeof(std::uint32_t) + 15U) & ~std::uint64_t{15U}) +
                   sizeof(std::uint32_t),
               "the default decode request reserves the gate slot and the route status word");
        const auto routed_decode = strix::compile_serial_execution(model, routed_registry_a, routed_binding, routed, 256);
        const auto routed_prefill = strix::compile_serial_execution(model, routed_registry_b, routed_binding, routed, 256);
        strix::validate_sibling_serial_executions(routed_prefill, routed_decode);
        strix::validate_sibling_serial_executions(routed_decode, routed_prefill);
        strix::ExecutionMemoryBinding routed_scratch;
        routed_scratch.execution_identity = routed_decode.execution_identity;
        routed_scratch.arena_base = static_cast<std::uintptr_t>(0x70000000ULL);
        routed_scratch.arena_bytes = routed_decode.arena.total_bytes;
        routed_scratch.allocation_generation = 3;
        const auto routed_view = strix::sibling_scratch_binding(routed_prefill, routed_decode, routed_scratch);
        expect(routed_view.execution_identity == routed_prefill.execution_identity &&
               routed_view.arena_base == routed_scratch.arena_base && routed_view.arena_bytes == routed_scratch.arena_bytes,
               "a gate/validation sibling views the decode scratch");
        for (const auto drop : {0, 1}) {
            auto partial = routed;
            (drop ? partial.moe_route_validation : partial.shared_router_gate) = false;
            const auto diverged = strix::compile_serial_execution(model, routed_registry_b, routed_binding, partial, 256);
            std::string reason;
            try { strix::validate_sibling_serial_executions(diverged, routed_decode); }
            catch (const std::invalid_argument& e) { reason = e.what(); }
            expect(reason == "sibling serial executions differ in arena layout",
                drop ? "a sibling without the route status word differs in arena layout"
                     : "a sibling without the shared gate slot differs in arena layout");
            rejects([&] { (void)strix::sibling_scratch_binding(diverged, routed_decode, routed_scratch); },
                "a diverged sibling cannot view the decode scratch");
        }
    }
    auto extra_step = prefill;
    extra_step.execution.steps.pop_back();
    rejects([&] { strix::validate_sibling_serial_executions(extra_step, decode); },
        "a different step list is not a sibling");
    auto other_io = prefill;
    for (auto& step : other_io.io.steps)
        if (!step.writes.empty()) { step.writes.pop_back(); break; }
    rejects([&] { strix::validate_sibling_serial_executions(other_io, decode); },
        "different buffer IO is not a sibling");
    auto other_state = prefill;
    for (auto& step : other_state.execution.steps)
        if (step.writes_state != strix::PersistentState::none) { step.writes_state = strix::PersistentState::none; break; }
    rejects([&] { strix::validate_sibling_serial_executions(other_state, decode); },
        "different persistent state access is not a sibling");

    // Runtime fixtures (shape-only; no device memory is touched).
    strix::ModelManifest manifest;
    manifest.architecture = "fixture";
    strix::ManifestTensor tensor;
    tensor.name = "token_embd.weight";
    tensor.dimensions = {64, 128};
    tensor.ggml_type = 1;
    tensor.byte_size = 16'384;
    tensor.absolute_offset = 4096;
    tensor.role = strix::TensorRole::embedding;
    tensor.placement.kind = strix::PlacementKind::local;
    manifest.tensors.push_back(tensor);
    tensor.name = "ngram.weight";
    tensor.role = strix::TensorRole::ngram_table;
    tensor.absolute_offset += tensor.byte_size;
    manifest.tensors.push_back(tensor);
    manifest.total_tensor_bytes = tensor.byte_size * 2U;
    manifest.layout_identity = strix::model_manifest_layout_identity(manifest);
    strix::ModelRuntimeBinding weights;
    weights.manifest_layout_identity = manifest.layout_identity;
    weights.model_content_identity.bytes[0] = 0x5a;
    weights.tensors.push_back(strix::RuntimeTensorBinding{0, strix::RuntimeTensorStorage::resident,
        static_cast<std::uintptr_t>(0x60000000ULL), tensor.byte_size, 7, 0});
    weights.tensors.push_back(strix::RuntimeTensorBinding{1, strix::RuntimeTensorStorage::resident,
        static_cast<std::uintptr_t>(0x61000000ULL), tensor.byte_size, 7, 0});
    strix::SerialSessionStateLayout state_layout;
    state_layout.context_tokens = 32;
    state_layout.device_alignment = 256;
    state_layout.host_alignment = 64;
    state_layout.device_total_bytes = 4096;
    state_layout.host_total_bytes = 64;
    state_layout.layout_identity = 0x5678ULL;
    strix::SessionStateMemoryBinding state_memory;
    state_memory.layout_identity = state_layout.layout_identity;
    state_memory.device_base = static_cast<std::uintptr_t>(0x71000000ULL);
    state_memory.device_bytes = state_layout.device_total_bytes;
    state_memory.device_allocation_generation = 5;
    state_memory.host_base = static_cast<std::uintptr_t>(0x72000000ULL);
    state_memory.host_bytes = state_layout.host_total_bytes;
    state_memory.host_allocation_generation = 9;
    strix::ExecutionTensorAccessPlan tensor_access;
    tensor_access.manifest_layout_identity = manifest.layout_identity;
    tensor_access.plan_identity = 0x4444ULL;

    strix::ExecutionMemoryBinding decode_scratch;
    decode_scratch.execution_identity = decode.execution_identity;
    decode_scratch.arena_base = static_cast<std::uintptr_t>(0x70000000ULL);
    decode_scratch.arena_bytes = decode.arena.total_bytes;
    decode_scratch.allocation_generation = 3;
    const auto prefill_scratch = strix::sibling_scratch_binding(prefill, decode, decode_scratch);
    expect(prefill_scratch.execution_identity == prefill.execution_identity &&
           prefill_scratch.arena_base == decode_scratch.arena_base &&
           prefill_scratch.arena_bytes == decode_scratch.arena_bytes &&
           prefill_scratch.allocation_generation == decode_scratch.allocation_generation,
           "the sibling scratch is the same arena allocation under the sibling identity");
    rejects([&] { (void)strix::sibling_scratch_binding(wide_arena, decode, decode_scratch); },
        "a non-sibling cannot view the scratch arena");
    auto foreign_scratch = decode_scratch; foreign_scratch.execution_identity = prefill.execution_identity;
    rejects([&] { (void)strix::sibling_scratch_binding(prefill, decode, foreign_scratch); },
        "the owner scratch must belong to the owner execution");

    strix::ExecutionRuntimeResources decode_resources;
    decode_resources.scratch = &decode_scratch;
    decode_resources.model_manifest = &manifest;
    decode_resources.model_weights = &weights;
    decode_resources.tensor_access = &tensor_access;
    decode_resources.session_state_layout = &state_layout;
    decode_resources.session_state_memory = &state_memory;
    auto prefill_resources = decode_resources;
    prefill_resources.scratch = &prefill_scratch;
    const auto decode_ids = strix::build_runtime_execution_identities(decode.execution_identity, decode.arena, decode_resources);
    const auto prefill_ids = strix::build_runtime_execution_identities(prefill.execution_identity, prefill.arena, prefill_resources);
    expect(decode_ids.compatibility_identity != prefill_ids.compatibility_identity,
           "sibling executors have distinct compatibility identities");

    strix::SerialSessionContext session;
    session.execution_identity = decode.execution_identity;
    session.state_layout_identity = state_layout.layout_identity;
    session.runtime_compatibility_identity = decode_ids.compatibility_identity;
    const strix::SessionExecutor to_decode{&decode, &decode_resources};
    const strix::SessionExecutor to_prefill{&prefill, &prefill_resources};

    strix::hand_off_serial_session(session, to_decode, to_prefill);
    expect(session.execution_identity == prefill.execution_identity &&
           session.runtime_compatibility_identity == prefill_ids.compatibility_identity &&
           session.next_position == 0 && session.health == strix::SerialSessionHealth::ready,
           "handoff moves only the executor identities");
    rejects([&] { strix::hand_off_serial_session(session, to_decode, to_prefill); },
        "the source executor must own the session");

    // A session with a recorded prompt keeps its lineage (and the prefill producer identity).
    session.arithmetic_lineage = strix::prepare_serial_row_lineage({}, 0, prefill.execution_identity, prefill.kernel_plan_identity);
    session.next_position = session.committed_tokens = 1;
    const auto lineage = session.arithmetic_lineage;
    strix::hand_off_serial_session(session, to_prefill, to_decode);
    expect(session.execution_identity == decode.execution_identity &&
           session.runtime_compatibility_identity == decode_ids.compatibility_identity &&
           session.arithmetic_lineage.intervals == lineage.intervals &&
           session.arithmetic_lineage.history_identity == lineage.history_identity &&
           session.arithmetic_lineage.intervals[0].numerical_plan_identity == prefill.execution_identity,
           "handoff back to decode keeps the prefill producer identity in the lineage");

    const auto unchanged = [&](const strix::SerialSessionContext& before, const char* message) {
        expect(session.execution_identity == before.execution_identity &&
               session.runtime_compatibility_identity == before.runtime_compatibility_identity, message);
    };
    auto other_access = tensor_access;
    auto other_resources = prefill_resources;
    other_resources.tensor_access = &other_access;
    auto before = session;
    rejects([&] { strix::hand_off_serial_session(session, to_decode, {&prefill, &other_resources}); },
        "executors must share one tensor access binding");
    unchanged(before, "a rejected handoff leaves the session unchanged");
    auto other_state_memory = state_memory;
    other_resources = prefill_resources;
    other_resources.session_state_memory = &other_state_memory;
    rejects([&] { strix::hand_off_serial_session(session, to_decode, {&prefill, &other_resources}); },
        "executors must share one state memory binding");
    rejects([&] { strix::hand_off_serial_session(session, to_decode, {&wide_arena, &prefill_resources}); },
        "the target executor must be a sibling");
    other_resources = prefill_resources;
    other_resources.scratch = &decode_scratch;
    rejects([&] { strix::hand_off_serial_session(session, to_decode, {&prefill, &other_resources}); },
        "the target scratch must be bound to the target execution");
    unchanged(before, "a rejected target binding leaves the session unchanged");
    rejects([&] { strix::hand_off_serial_session(session, to_decode, {nullptr, &prefill_resources}); },
        "both executors are required");
    auto tainted = session; tainted.arithmetic_lineage.tainted = true;
    rejects([&] { strix::hand_off_serial_session(tainted, to_decode, to_prefill); },
        "a tainted lineage cannot be handed off");
    auto poisoned = session; poisoned.health = strix::SerialSessionHealth::poisoned;
    rejects([&] { strix::hand_off_serial_session(poisoned, to_decode, to_prefill); },
        "a poisoned session cannot be handed off");
    auto stale = session; ++stale.runtime_compatibility_identity;
    rejects([&] { strix::hand_off_serial_session(stale, to_decode, to_prefill); },
        "a session with another compatibility identity is not owned by the source executor");

    // The eager prompt and the graph have different transient layouts and
    // PLE owners. Only the persistent state and its provenance cross over.
    auto graph_request = binding_request;
    graph_request.device_graph_inputs = graph_request.require_graph_safe = true;
    const auto graph = strix::compile_serial_execution(model, make_registry(model, graph_request, "graph."),
        graph_request, buffer_request);
    rejects([&] { strix::validate_sibling_serial_executions(prefill, graph); },
        "the sibling API remains eager only");
    const auto graph_scratch = strix::graph_scratch_after_prompt(prefill, graph, prefill_scratch);
    expect(graph_scratch.arena_base == prefill_scratch.arena_base &&
        graph_scratch.execution_identity == graph.execution_identity, "graph reuses the allocation, not the binding");
    auto oversized = graph;
    oversized.arena.total_bytes = prefill_scratch.arena_bytes + 256U;
    rejects([&] { (void)strix::graph_scratch_after_prompt(prefill, oversized, prefill_scratch); },
        "the graph scratch must fit the prompt allocation");
    rejects([&] { (void)strix::graph_scratch_after_prompt(other_state, graph, prefill_scratch); },
        "graph handoff requires the same state accesses");
    auto unsafe = graph;
    unsafe.whole_plan_graph_safe = false;
    rejects([&] { (void)strix::graph_scratch_after_prompt(prefill, unsafe, prefill_scratch); },
        "graph handoff cannot bypass graph safety");
    auto mapped = weights;
    for (auto& t : mapped.tensors) {
        t.storage = strix::RuntimeTensorStorage::file_mapped;
        t.address += 0x10000000U;
        ++t.allocation_generation;
    }
    auto prompt_weights = strix::prompt_weights_with_mapped_ple(manifest, weights, mapped);
    expect(prompt_weights.tensors[0].address == weights.tensors[0].address &&
        prompt_weights.tensors[1].address == mapped.tensors[1].address &&
        weights.tensors[1].storage == strix::RuntimeTensorStorage::resident,
        "only prompt PLE uses the mapped table, leaving resident graph weights untouched");
    ++mapped.model_content_identity.bytes[0];
    rejects([&] { (void)strix::prompt_weights_with_mapped_ple(manifest, weights, mapped); },
        "the mapped table must have the graph model's content identity");
    auto prompt_resources = prefill_resources;
    strix::PleEmbeddingLookupPrefetchState prefetch;
    strix::FileMappedPleEmbeddingLookupBackend lookup;
    prompt_resources.model_weights = &prompt_weights;
    prompt_resources.ple_embedding_lookup = &lookup;
    prompt_resources.ple_prefetch = &prefetch;
    auto graph_resources = decode_resources;
    graph_resources.scratch = &graph_scratch;
    const strix::SessionExecutor prompt_executor{&prefill, &prompt_resources}, graph_executor{&graph, &graph_resources};
    session.execution_identity = prefill.execution_identity;
    session.runtime_compatibility_identity = strix::build_runtime_execution_identities(
        prefill.execution_identity, prefill.arena, prompt_resources).compatibility_identity;
    before = session;
    const auto handoff = [&] { strix::hand_off_prompt_to_graph(session, prompt_executor, graph_executor); };
    prefetch.active = true;
    rejects(handoff, "active PLE cannot cross prompt handoff");
    prefetch.active = false;
    ++prompt_weights.tensors[0].allocation_generation;
    rejects(handoff, "graph handoff detects stale non-PLE weights");
    --prompt_weights.tensors[0].allocation_generation;
    graph_resources.session_state_memory = &other_state_memory;
    rejects(handoff, "graph handoff cannot substitute another state allocation");
    graph_resources.session_state_memory = &state_memory;
    session.committed_tokens = 0;
    rejects(handoff, "uncommitted prompt cannot cross graph handoff");
    session.committed_tokens = session.next_position;
    unchanged(before, "graph handoff refusal leaves identities unchanged");
    handoff();
    expect(session.next_position == 1 && session.committed_tokens == 1 &&
        session.execution_identity == graph.execution_identity &&
        session.runtime_compatibility_identity == strix::build_runtime_execution_identities(
            graph.execution_identity, graph.arena, graph_resources).compatibility_identity &&
        session.arithmetic_lineage.intervals == lineage.intervals &&
        session.arithmetic_lineage.history_identity == lineage.history_identity,
        "graph continues at the first unconsumed row with all producer provenance intact");
    rejects(handoff, "a completed handoff cannot replay the prompt");

    std::cout << "session executor handoff failures=" << failures << '\n';
    return failures ? 1 : 0;
}
