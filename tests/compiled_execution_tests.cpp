#include "rotary_mock.hpp"
#include "strix/prefill_identity.hpp"
#include "strix/compiled_execution.hpp"
#include "strix/rotary_descriptor.hpp"

#include <set>
#include <string>
#include <utility>

#include <iostream>
#include <stdexcept>

namespace {

int failures = 0;

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

strix::kernels::KernelVariant make_variant(
    std::string id,
    strix::kernels::OperatorFamily family,
    const strix::kernels::ShapeClass& shape,
    double measured_seconds) {
    strix::kernels::KernelVariant variant;
    variant.id = std::move(id);
    variant.family = family;
    variant.phase =
        strix::kernels::ExecutionPhase::decode;
    variant.shape = shape;
    variant.wave =
        strix::kernels::WaveSize::wave32;
    variant.resources.workgroup_threads = 256;
    variant.numerics.input_precision = "bf16";
    variant.numerics.accumulator_precision = "fp32";
    variant.numerics.output_precision = "bf16";
    variant.numerics.row_invariant = true;
    variant.numerics.deterministic = true;
    variant.qualification =
        strix::kernels::QualificationStatus::oracle_matched;
    variant.graph_safe = true;
    variant.input_layout = "test";
    variant.output_layout = "test";
    variant.compiler_identity = "test-compiler";
    variant.measured_seconds = measured_seconds;
    return variant;
}

strix::kernels::KernelRegistry make_registry(
    const strix::ModelContract& model,
    const strix::ExecutionBindingRequest& request,
    double measured_seconds = 0.0,
    std::string suffix = "") {
    strix::kernels::KernelRegistry registry;
    const auto execution =
        strix::build_serial_decode_execution_plan(model);

    std::set<std::string> added;
    for (const auto& step : execution.steps) {
        const auto family =
            strix::operator_family_for(step.op);
        if (!family.has_value()) {
            continue;
        }

        const auto shape =
            strix::execution_shape_for(
                model, step.op, request);

        const auto key =
            std::to_string(
                static_cast<unsigned>(*family)) +
            "." +
            std::to_string(shape.logical_rows) +
            "." +
            std::to_string(shape.request_concurrency) +
            "." +
            std::to_string(shape.hidden_size) +
            "." +
            std::to_string(shape.auxiliary_size);

        if (!added.insert(key).second) {
            continue;
        }

        registry.add(
            make_variant(
                "test." + key + suffix +
                    (step.op == strix::SerialOp::moe_route || step.op == strix::SerialOp::moe_experts
                        ? strix::moe::expansion_kernel_tag(request.moe_expansion) : "") +
                    (step.op == strix::SerialOp::moe_route && request.staged_moe_router_logits ? ".staged_logits" : "") +
                    (step.op == strix::SerialOp::moe_route && request.wave_moe_router_topk ? ".wave.parallel" :
                     step.op == strix::SerialOp::moe_route && request.ranked_moe_router_topk ? ".ranked.parallel" :
                     step.op == strix::SerialOp::moe_route && request.parallel_moe_router ? ".parallel" : "") +
                    (step.op == strix::SerialOp::moe_experts && request.batched_moe_activation ? ".batched-slot-activation-v1" : "") +
                    (step.op == strix::SerialOp::moe_experts && request.deferred_moe_status ? ".deferred-status-v1" : "") +
                    (step.op == strix::SerialOp::moe_experts && request.q5k_a8g32_gate_up ? ".q5k-a8g32-gateup-v1" : "") +
                    (step.op == strix::SerialOp::moe_experts && request.a8_down_q51 ? ".q51-a8g32-down-v1" : "") +
                    (step.op == strix::SerialOp::moe_experts && request.a8_down_q80 ? ".q80-a8g32-down-v1" : "") +
                    (step.op == strix::SerialOp::moe_experts && request.a8_down_q51 ? ".mixed-a8-down-v1" : "") +
                    (step.op == strix::SerialOp::moe_experts && request.grouped_exact_q51_down && !request.a8_down_q51 ? ".grouped-exact-q51-down-v1" : "") +
                    (step.op == strix::SerialOp::moe_experts && request.q4k_a8g32_gate_up ? ".q4k-a8g32-gateup-v2" : ""),
                *family,
                shape,
                measured_seconds));
    }

    return registry;
}

struct NullDispatcher final
    : strix::EagerExecutionDispatcher {
    std::uint32_t kernels = 0;
    std::uint64_t expected_identity = 0;
    std::uint32_t runtime = 0;

    void dispatch_kernel(
        const strix::ExecutionDispatchContext& context) override {
        expect(context.execution_identity == expected_identity && expected_identity != 0,
               "serial kernel dispatch carries compiled execution identity");
        ++kernels;
    }

    void dispatch_runtime_step(
        const strix::ExecutionDispatchContext& context) override {
        expect(context.execution_identity == expected_identity && expected_identity != 0,
               "serial runtime dispatch carries compiled execution identity");
        ++runtime;
    }
};

strix::PersistentState all_state() {
    using strix::PersistentState;
    return PersistentState::attention_kv |
           PersistentState::recurrent_matrix |
           PersistentState::convolution_history |
           PersistentState::sparse_index |
           PersistentState::ngram_history |
           PersistentState::position_history;
}

}  // namespace

int main() {
    expect(strix::parse_qsa_union_cap("") == 0U && strix::parse_qsa_union_cap("0") == 0U &&
        strix::parse_qsa_union_cap("1024") == 1024U && strix::parse_qsa_union_cap("4294967295") == UINT32_MAX,
        "union cap decimal parser and OFF");
    for (const auto text : {"-1", "+1", "1x", " 1", "4294967296"}) {
        bool rejected = false;
        try { (void)strix::parse_qsa_union_cap(text); } catch (const std::invalid_argument&) { rejected = true; }
        expect(rejected, "union cap rejects invalid or overflowing controls");
    }
    expect(strix::prefill_identity_name(0U, 0U, 0U) == "fp16-v1" &&
        strix::prefill_identity_hash(0U, 0U, 0U) == UINT64_C(11531825512229770990) &&
        strix::prefill_identity_hash(1U, 0U, 0U) == UINT64_C(17162327878354112617), "union cap OFF preserves identity bytes");
    expect(strix::prefill_identity_name(1U, 0U, 1024U) == "fp16-v1+hcout16+qsauc1024" &&
        strix::prefill_identity_hash(1U, 0U, 1024U) != strix::prefill_identity_hash(1U, 0U, 0U) &&
        strix::prefill_identity_hash(1U, 0U, 1024U) != strix::prefill_identity_hash(1U, 0U, 512U), "union cap binds its value into the identity");
    expect(strix::bind_prefill_option_identity(123U, 1U, 0U, 0U) != strix::bind_prefill_option_identity(123U, 1U, 0U, 1024U),
        "union cap changes inherited arithmetic/cache identity");
    const auto model =
        strix::ModelContract::qwen38_flash_next();

    strix::ExecutionBindingRequest binding_request;
    binding_request.logical_rows = 1;
    binding_request.request_concurrency = 1;

    strix::ExecutionBufferRequest buffer_request;
    buffer_request.logical_rows = 1;

    const auto registry =
        make_registry(
            model,
            binding_request);

    const auto compiled =
        strix::compile_serial_execution(
            model,
            registry,
            binding_request,
            buffer_request,
            256);

    {
        const auto qwen4 = strix::ModelContract::qwen4_35b_a3b();
        auto request = binding_request;
        auto buffers = buffer_request;
        const auto native_registry = make_registry(qwen4, request);
        const auto native = strix::compile_serial_execution(qwen4, native_registry, request, buffers);
        request.moe_expansion = strix::moe::resolve_expansion(8, 8, 256, strix::moe::NormScale::eq4);
        const auto bypass = strix::compile_serial_execution(qwen4, native_registry, request, buffers);
        expect(native.kernel_plan_identity == bypass.kernel_plan_identity &&
               native.execution_identity == bypass.execution_identity, "explicit native width preserves both identities");
        request.moe_expansion = strix::moe::resolve_expansion(8, 16, 256, strix::moe::NormScale::none);
        buffers.moe_expansion = request.moe_expansion;
        const auto plain_registry = make_registry(qwen4, request);
        const auto plain = strix::compile_serial_execution(qwen4, plain_registry, request, buffers);
        const auto rejects = [&](const auto& candidate, const auto& layout) {
            try { (void)strix::compile_serial_execution(qwen4, candidate, request, layout); }
            catch (const std::invalid_argument&) { return true; }
            return false;
        };
        expect(rejects(native_registry, buffers), "expanded slots reject a native kernel");
        expect(rejects(plain_registry, buffer_request), "expanded slots reject a native buffer");
        request.moe_expansion.scale = strix::moe::NormScale::eq4;
        buffers.moe_expansion = request.moe_expansion;
        expect(rejects(plain_registry, buffers), "Eq. 4 rejects plain kernel IDs for the same width");
        const auto scaled_registry = make_registry(qwen4, request);
        const auto scaled = strix::compile_serial_execution(qwen4, scaled_registry, request, buffers);
        expect(native.execution_identity != plain.execution_identity &&
               native.kernel_plan_identity != plain.kernel_plan_identity &&
               plain.execution_identity != scaled.execution_identity &&
               plain.kernel_plan_identity != scaled.kernel_plan_identity, "width and scaling bind both identities");
        expect(scaled.moe_expansion == request.moe_expansion && !scaled.whole_plan_graph_safe,
               "expanded target is eager even for graph-safe test kernels");
        request.require_graph_safe = true;
        expect(rejects(scaled_registry, buffers), "expanded slots reject a graph request");
    }

    auto rotary_model = model;
    std::uint64_t previous = compiled.execution_identity;
    for (auto factor : {2U, 4U}) {
        rotary_model.qwen_rotary_table = mock_rotary(factor);
        const auto plan = strix::compile_serial_execution(rotary_model, registry,
            binding_request, buffer_request, 256);
        expect(plan.execution_identity != compiled.execution_identity && plan.execution_identity != previous,
            "same shapes and kernels cannot alias native/2/4 compiled identities");
        previous = plan.execution_identity;
    }

    auto option_request = binding_request;
    option_request.prefill_arithmetic_identity = strix::bind_prefill_option_identity(42U, 0U);
    const auto plain_prefill = strix::compile_serial_execution(model, registry, option_request, buffer_request, 256);
    option_request.prefill_arithmetic_identity = strix::bind_prefill_option_identity(42U, strix::kPrefillOptionsReady);
    const auto ready_prefill = strix::compile_serial_execution(model, registry, option_request, buffer_request, 256);
    expect(plain_prefill.execution_identity != ready_prefill.execution_identity &&
        plain_prefill.kernel_plan_identity != ready_prefill.kernel_plan_identity,
        "real compiled prefill execution and kernel identities distinguish enabled sets");
    expect(compiled.bindings.missing_steps == 0,
           "compiled execution is fully bound");
    expect(compiled.kernel_plan_identity != 0 &&
               compiled.execution_identity != 0,
           "compiled execution has stable non-zero identities");
    // Captured from the pinned, pre-router implementation with this fixture.
    expect(compiled.execution_identity == 5195923158154663034ULL &&
               strix::append_rotary_identity(compiled.execution_identity, strix::RotaryDescriptor::native()) ==
                   5195923158154663034ULL &&
               compiled.kernel_plan_identity == 4048923307928001002ULL &&
               compiled.arena.total_bytes == 998400ULL,
           "default serial identities and arena retain the pre-router receipt");
    expect(compiled.arena.total_bytes > 0,
           "compiled execution contains a physical scratch arena");
    expect(!compiled.whole_plan_graph_safe,
           "full decode plan remains non-graph-safe while runtime/dynamic steps exist");
    expect(compiled.dynamic_steps > 0,
           "compiled plan counts dynamic-shape steps");

    const auto compiled_again =
        strix::compile_serial_execution(
            model,
            registry,
            binding_request,
            buffer_request,
            256);
    expect(compiled_again.kernel_plan_identity ==
               compiled.kernel_plan_identity &&
               compiled_again.execution_identity ==
                   compiled.execution_identity,
           "compiled execution identity is reproducible");

    const auto remeasured_registry =
        make_registry(
            model,
            binding_request,
            9e-6);
    const auto remeasured =
        strix::compile_serial_execution(
            model,
            remeasured_registry,
            binding_request,
            buffer_request,
            256);
    expect(remeasured.execution_identity ==
               compiled.execution_identity,
           "benchmark-time noise does not change compiled execution identity");

    const auto different_registry =
        make_registry(
            model,
            binding_request,
            0.0,
            ".alternate");
    const auto different_kernel_plan =
        strix::compile_serial_execution(
            model,
            different_registry,
            binding_request,
            buffer_request,
            256);
    expect(different_kernel_plan.execution_identity !=
               compiled.execution_identity,
           "kernel identity change invalidates compiled execution identity");

    const auto different_alignment =
        strix::compile_serial_execution(
            model,
            registry,
            binding_request,
            buffer_request,
            512);
    expect(different_alignment.execution_identity !=
               compiled.execution_identity,
           "arena layout identity participates in compiled execution identity");


    auto different_numerics_model =
        model;
    different_numerics_model.rms_norm_epsilon =
        2e-6F;
    const auto different_numerics =
        strix::compile_serial_execution(
            different_numerics_model,
            registry,
            binding_request,
            buffer_request,
            256);
    expect(
        different_numerics.execution_identity !=
            compiled.execution_identity,
        "RMS epsilon changes compiled execution identity");

    auto different_router_model =
        model;
    different_router_model.norm_topk_probability =
        !model.norm_topk_probability;
    const auto different_router_policy =
        strix::compile_serial_execution(
            different_router_model,
            registry,
            binding_request,
            buffer_request,
            256);
    expect(
        different_router_policy.execution_identity !=
            compiled.execution_identity,
        "router normalization policy changes compiled execution identity");


    auto different_qsa_model =
        model;
    different_qsa_model.indexer_budget =
        model.indexer_budget -
        model.indexer_compress_ratio;
    const auto different_qsa =
        strix::compile_serial_execution(
            different_qsa_model,
            make_registry(
                different_qsa_model,
                binding_request),
            binding_request,
            buffer_request,
            256);
    expect(
        different_qsa.execution_identity !=
            compiled.execution_identity,
        "QSA budget changes compiled execution identity");

    auto different_rope_model =
        model;
    different_rope_model.partial_rotary_factor =
        0.5F;
    const auto different_rope =
        strix::compile_serial_execution(
            different_rope_model,
            make_registry(
                different_rope_model,
                binding_request),
            binding_request,
            buffer_request,
            256);
    expect(
        different_rope.execution_identity !=
            compiled.execution_identity,
        "partial RoPE factor changes compiled execution identity");

    auto different_temporary_request =
        buffer_request;
    different_temporary_request.mlp_intermediate_element_bytes =
        2;
    const auto different_temporary =
        strix::compile_serial_execution(
            model,
            registry,
            binding_request,
            different_temporary_request,
            256);
    expect(
        different_temporary.execution_identity !=
            compiled.execution_identity,
        "MLP temporary storage contract changes compiled execution identity");


    auto different_gdn_norm_model =
        model;
    different_gdn_norm_model.gdn_qk_l2norm =
        !model.gdn_qk_l2norm;
    const auto different_gdn_norm =
        strix::compile_serial_execution(
            different_gdn_norm_model,
            make_registry(
                different_gdn_norm_model,
                binding_request),
            binding_request,
            buffer_request,
            256);
    expect(
        different_gdn_norm.execution_identity !=
            compiled.execution_identity,
        "GDN q/k normalization changes compiled execution identity");


    auto different_gdn_epsilon_model =
        model;
    different_gdn_epsilon_model.gdn_qk_l2_epsilon =
        2e-6F;
    const auto different_gdn_epsilon =
        strix::compile_serial_execution(
            different_gdn_epsilon_model,
            make_registry(
                different_gdn_epsilon_model,
                binding_request),
            binding_request,
            buffer_request,
            256);
    expect(
        different_gdn_epsilon.execution_identity !=
            compiled.execution_identity,
        "GDN q/k epsilon changes compiled execution identity");

    auto different_gdn_conv_model =
        model;
    different_gdn_conv_model.gdn_conv_silu =
        !model.gdn_conv_silu;
    const auto different_gdn_conv =
        strix::compile_serial_execution(
            different_gdn_conv_model,
            make_registry(
                different_gdn_conv_model,
                binding_request),
            binding_request,
            buffer_request,
            256);
    expect(
        different_gdn_conv.execution_identity !=
            compiled.execution_identity,
        "GDN convolution activation changes compiled execution identity");

    strix::SerialSessionStateLayoutRequest state_request;
    state_request.context_tokens = 32;
    const auto state_layout =
        strix::build_serial_session_state_layout(
            model, state_request);

    strix::SessionStateMemoryBinding state_memory;
    state_memory.layout_identity =
        state_layout.layout_identity;
    state_memory.device_base =
        static_cast<std::uintptr_t>(0x21000000ULL);
    state_memory.device_bytes =
        state_layout.device_total_bytes;
    state_memory.device_allocation_generation = 1;
    state_memory.host_base =
        static_cast<std::uintptr_t>(0x22000000ULL);
    state_memory.host_bytes =
        state_layout.host_total_bytes;
    state_memory.host_allocation_generation = 1;

    strix::ExecutionMemoryBinding memory;
    memory.execution_identity =
        compiled.execution_identity;
    memory.arena_base =
        static_cast<std::uintptr_t>(0x20000000ULL);
    memory.arena_bytes =
        compiled.arena.total_bytes;
    memory.allocation_generation = 1;

    strix::EagerExecutionRequest run;
    run.logical_rows = 1;
    run.request_concurrency = 1;
    run.state.valid = all_state();

    NullDispatcher dispatcher;
    dispatcher.expected_identity = compiled.execution_identity;
    const auto result =
        strix::execute_compiled_serial_eager(
            compiled,
            memory,
            state_layout,
            state_memory,
            run,
            dispatcher);
    expect(result.completed_steps ==
               compiled.execution.steps.size(),
           "compiled eager execution completes the frozen DAG");
    expect(dispatcher.kernels ==
               compiled.bindings.bound_steps &&
               dispatcher.runtime ==
                   compiled.bindings.host_or_runtime_steps,
           "compiled eager execution dispatches frozen kernel/runtime steps");

    auto wrong_shape = run;
    wrong_shape.logical_rows = 2;
    bool shape_rejected = false;
    try {
        NullDispatcher unused;
        static_cast<void>(
            strix::execute_compiled_serial_eager(
                compiled,
                memory,
                state_layout,
                state_memory,
                wrong_shape,
                unused));
    } catch (const std::invalid_argument&) {
        shape_rejected = true;
    }
    expect(shape_rejected,
           "compiled execution rejects runtime shape mismatch");


    auto no_sparse_request = state_request;
    no_sparse_request.include_sparse_index_candidate = false;
    const auto no_sparse_layout =
        strix::build_serial_session_state_layout(
            model, no_sparse_request);
    auto no_sparse_memory = state_memory;
    no_sparse_memory.layout_identity =
        no_sparse_layout.layout_identity;
    no_sparse_memory.device_bytes =
        no_sparse_layout.device_total_bytes;
    no_sparse_memory.host_bytes =
        no_sparse_layout.host_total_bytes;

    bool sparse_rejected = false;
    try {
        NullDispatcher unused;
        static_cast<void>(
            strix::execute_compiled_serial_eager(
                compiled,
                memory,
                no_sparse_layout,
                no_sparse_memory,
                run,
                unused));
    } catch (const std::invalid_argument&) {
        sparse_rejected = true;
    }
    expect(sparse_rejected,
           "missing sparse state is rejected before compiled dispatch");

    auto graph_request = binding_request;
    graph_request.require_graph_safe = true;
    graph_request.device_graph_inputs = true;
    const auto graph_registry = make_registry(model, graph_request);
    const auto graph_compiled = strix::compile_serial_execution(model, graph_registry, graph_request, buffer_request);
    expect(graph_compiled.whole_plan_graph_safe && graph_compiled.device_graph_inputs &&
               graph_compiled.dynamic_steps == 0 && graph_compiled.non_graph_safe_steps == 0,
           "explicit device-input topology requires graph-safe kernels and fixes maximum launch shapes");
    expect(graph_compiled.execution_identity != compiled.execution_identity,
           "device-input graph cannot reuse eager execution identity");
    graph_request.require_graph_safe = false;
    bool graph_policy_rejected = false;
    try { static_cast<void>(strix::compile_serial_execution(model, graph_registry, graph_request, buffer_request)); }
    catch (const std::invalid_argument&) { graph_policy_rejected = true; }
    expect(graph_policy_rejected, "device-input topology cannot bypass graph-safe kernel selection");

    auto router_binding = binding_request;
    auto router_buffers = buffer_request;
    router_binding.parallel_moe_router = true;
    router_buffers.parallel_moe_router = true;
    const auto router_registry = make_registry(model, router_binding);
    const auto router_compiled = strix::compile_serial_execution(model, router_registry, router_binding, router_buffers);
    expect(router_compiled.execution_identity == 2521722731646212663ULL &&
               router_compiled.kernel_plan_identity == 12954012342789894402ULL &&
               router_compiled.arena.total_bytes == 998400ULL,
           "parallel-only execution preserves fixed identity and workspace receipts");
    expect(router_compiled.execution_identity != compiled.execution_identity &&
               router_compiled.kernel_plan_identity != compiled.kernel_plan_identity,
           "parallel router invalidates serial execution and kernel identities");
    expect(router_compiled.io.router_workspace_slots == 1 && compiled.io.router_workspace_slots == 0,
           "router temporary exists only in opted-in IO");
    std::uint32_t router_uses = 0;
    for (const auto& step : router_compiled.io.steps) {
        if (step.op != strix::SerialOp::moe_route) continue;
        ++router_uses;
        expect(step.temporaries.size() == 1 &&
                   step.temporaries.front().buffer.buffer_class == strix::ExecutionBufferClass::router_workspace &&
                   strix::find_arena_allocation(router_compiled.arena, step.temporaries.front()) != nullptr,
               "every parallel router workspace use has a generation-bound arena allocation");
    }
    expect(router_uses == model.hidden_layers, "all layer routers admit a workspace generation");
    bool router_mismatch = false;
    try { static_cast<void>(strix::compile_serial_execution(model, router_registry, router_binding, buffer_request)); }
    catch (const std::invalid_argument&) { router_mismatch = true; }
    expect(router_mismatch, "serial compilation rejects router request/admission mismatch");
    router_mismatch = false;
    try { static_cast<void>(strix::compile_serial_execution(model, registry, router_binding, router_buffers)); }
    catch (const std::invalid_argument&) { router_mismatch = true; }
    expect(router_mismatch, "serial compilation rejects legacy kernel under parallel admission");
    router_mismatch = false;
    try { static_cast<void>(strix::compile_serial_execution(model, router_registry, binding_request, buffer_request)); }
    catch (const std::invalid_argument&) { router_mismatch = true; }
    expect(router_mismatch, "serial compilation rejects parallel kernel under default admission");
    router_mismatch = false;
    try { static_cast<void>(strix::build_serial_execution_arena_plan(model, router_buffers,
                                   router_compiled.execution, router_compiled.io, 8)); }
    catch (const std::invalid_argument&) { router_mismatch = true; }
    expect(router_mismatch, "arena preflight rejects insufficient parallel workspace alignment");
    auto corrupt_router_io = router_compiled.io;
    for (auto& io : corrupt_router_io.steps)
        if (io.op == strix::SerialOp::moe_route) io.temporaries.push_back(io.temporaries.front());
    router_mismatch = false;
    try { strix::validate_serial_execution_io_plan(router_compiled.execution, corrupt_router_io); }
    catch (const std::invalid_argument& error) {
        router_mismatch = std::string(error.what()).find("router workspace IO") != std::string::npos;
    }
    expect(router_mismatch, "IO preflight rejects extra router temporaries with the topology reason");
    router_mismatch = false;
    try { static_cast<void>(strix::build_serial_execution_arena_plan(model, buffer_request,
                                   router_compiled.execution, router_compiled.io)); }
    catch (const std::invalid_argument&) { router_mismatch = true; }
    expect(router_mismatch, "arena preflight rejects unrequested router IO");
    auto ranked_binding = router_binding;
    ranked_binding.ranked_moe_router_topk = true;
    const auto ranked_registry = make_registry(model, ranked_binding);
    const auto ranked_compiled = strix::compile_serial_execution(model, ranked_registry, ranked_binding, router_buffers);
    expect(ranked_compiled.execution_identity != router_compiled.execution_identity &&
               ranked_compiled.kernel_plan_identity != router_compiled.kernel_plan_identity &&
               ranked_compiled.arena.total_bytes == router_compiled.arena.total_bytes,
           "ranked router changes identities without changing workspace");
    const auto rejects_ranked = [&](const strix::kernels::KernelRegistry& candidate,
                                    const strix::ExecutionBindingRequest& request,
                                    const strix::ExecutionBufferRequest& buffers) {
        try { (void)strix::compile_serial_execution(model, candidate, request, buffers); }
        catch (const std::invalid_argument&) { return true; } return false;
    };
    expect(rejects_ranked(router_registry, ranked_binding, router_buffers), "ranked admission rejects parallel-only kernel");
    auto staged_binding = router_binding; staged_binding.staged_moe_router_logits = true;
    const auto staged_registry = make_registry(model, staged_binding);
    const auto staged_compiled = strix::compile_serial_execution(model, staged_registry, staged_binding, router_buffers);
    expect(staged_compiled.execution_identity != router_compiled.execution_identity &&
        staged_compiled.kernel_plan_identity != router_compiled.kernel_plan_identity &&
        staged_compiled.arena.total_bytes == router_compiled.arena.total_bytes,
        "staged router changes implementation identities without another workspace");
    expect(rejects_ranked(router_registry, staged_binding, router_buffers), "staged admission rejects original binding");
    expect(rejects_ranked(staged_registry, router_binding, router_buffers), "original admission rejects staged binding");
    auto invalid_staged = binding_request; invalid_staged.staged_moe_router_logits = true;
    expect(rejects_ranked(registry, invalid_staged, buffer_request), "staged logits rejects missing parallel topology");
    expect(rejects_ranked(ranked_registry, router_binding, router_buffers), "parallel-only admission rejects ranked kernel");
    auto wave_binding = router_binding; wave_binding.wave_moe_router_topk = true;
    const auto wave_registry = make_registry(model, wave_binding);
    const auto wave_compiled = strix::compile_serial_execution(model, wave_registry, wave_binding, router_buffers);
    expect(wave_compiled.execution_identity != ranked_compiled.execution_identity &&
               wave_compiled.kernel_plan_identity != ranked_compiled.kernel_plan_identity &&
               wave_compiled.arena.total_bytes == router_compiled.arena.total_bytes,
           "wave router identities differ with unchanged arena");
    expect(rejects_ranked(router_registry, wave_binding, router_buffers), "wave admission rejects parallel-only binding");
    expect(rejects_ranked(wave_registry, router_binding, router_buffers), "parallel admission rejects wave binding");
    expect(rejects_ranked(ranked_registry, wave_binding, router_buffers), "wave admission rejects ranked binding");
    auto invalid_wave = wave_binding; invalid_wave.ranked_moe_router_topk = true;
    expect(rejects_ranked(wave_registry, invalid_wave, router_buffers), "wave and ranked mutually exclude");
    invalid_wave = wave_binding; invalid_wave.parallel_moe_router = false;
    expect(rejects_ranked(wave_registry, invalid_wave, router_buffers), "wave requires parallel topology");
    auto invalid_ranked = binding_request; invalid_ranked.ranked_moe_router_topk = true;
    expect(rejects_ranked(registry, invalid_ranked, buffer_request), "ranked router rejects missing parallel topology");
    router_binding.parallel_moe_router = false;
    router_buffers.parallel_moe_router = false;
    const auto explicit_default = strix::compile_serial_execution(model, registry, router_binding, router_buffers);
    expect(explicit_default.execution_identity == compiled.execution_identity &&
               explicit_default.kernel_plan_identity == compiled.kernel_plan_identity &&
               explicit_default.arena.total_bytes == compiled.arena.total_bytes,
           "explicit disabled router preserves default execution/kernel identities and arena");

    auto q4_binding=binding_request;
    auto q4_buffers=buffer_request;
    q4_binding.q4k_a8g32_gate_up=true; q4_buffers.q4k_a8g32_gate_up=true;
    const auto q4_registry=make_registry(model,q4_binding);
    const auto q4_compiled=strix::compile_serial_execution(model,q4_registry,q4_binding,q4_buffers);
    expect(q4_compiled.execution_identity != compiled.execution_identity &&
        q4_compiled.kernel_plan_identity != compiled.kernel_plan_identity,
        "Q4K A8 opt-in gets distinct compiled and kernel identities");
    expect(rejects_ranked(q4_registry,q4_binding,buffer_request), "Q4K A8 request requires matching buffer admission");
    expect(rejects_ranked(q4_registry,binding_request,q4_buffers), "Q4K A8 buffers require matching request");
    expect(rejects_ranked(registry,q4_binding,q4_buffers), "Q4K A8 admission rejects legacy kernel");
    expect(rejects_ranked(q4_registry,binding_request,buffer_request), "legacy admission rejects Q4K A8 kernel");
    bool q4_alignment_rejected=false;
    try { (void)strix::compile_serial_execution(model,q4_registry,q4_binding,q4_buffers,128); }
    catch(const std::invalid_argument&) { q4_alignment_rejected=true; }
    expect(q4_alignment_rejected, "Q4K A8 rejects insufficient absolute arena alignment");
    auto q51_binding=q4_binding; auto q51_buffers=q4_buffers;
    q51_binding.grouped_exact_q51_down=true; q51_buffers.grouped_exact_q51_down=true;
    const auto q51_registry=make_registry(model,q51_binding);
    const auto q51_compiled=strix::compile_serial_execution(model,q51_registry,q51_binding,q51_buffers);
    expect(q51_compiled.execution_identity!=q4_compiled.execution_identity &&
        q51_compiled.kernel_plan_identity!=q4_compiled.kernel_plan_identity &&
        q51_compiled.arena.total_bytes==q4_compiled.arena.total_bytes,
        "grouped exact Q5_1 down changes identities without changing admitted scratch");
    expect(rejects_ranked(q51_registry,q51_binding,q4_buffers),"Q5_1 request requires matching buffer mode");
    expect(rejects_ranked(q51_registry,q4_binding,q51_buffers),"Q5_1 buffers require matching request mode");
    expect(rejects_ranked(q4_registry,q51_binding,q51_buffers),"Q5_1 admitted mode rejects A8-only kernel suffix");
    expect(rejects_ranked(q51_registry,q4_binding,q4_buffers),"A8-only mode rejects grouped Q5_1 kernel suffix");
    q51_binding.q4k_a8g32_gate_up=false; q51_buffers.q4k_a8g32_gate_up=false;
    expect(rejects_ranked(q51_registry,q51_binding,q51_buffers),"grouped Q5_1 rejects missing A8 slot workspace");
    q4_binding.q4k_a8g32_gate_up=false; q4_buffers.q4k_a8g32_gate_up=false;
    expect(strix::compile_serial_execution(model,registry,q4_binding,q4_buffers).execution_identity ==
        5195923158154663034ULL, "disabled Q4K A8 preserves pre-edit compiled golden");

    const auto rejects_deferred = [&](const auto& kernels,const auto& request,const auto& buffers,
                                       const char* message) {
        try {(void)strix::compile_serial_execution(model,kernels,request,buffers);}
        catch(const std::invalid_argument& error) {return std::string(error.what())==message;}
        return false;
    };
    auto deferred_binding=binding_request;
    deferred_binding.deferred_moe_status=true;
    const auto deferred_registry=make_registry(model,deferred_binding);
    const auto deferred_compiled=strix::compile_serial_execution(model,deferred_registry,deferred_binding,buffer_request);
    expect(deferred_compiled.execution_identity!=compiled.execution_identity &&
        deferred_compiled.kernel_plan_identity!=compiled.kernel_plan_identity &&
        deferred_compiled.arena.total_bytes==compiled.arena.total_bytes,
        "deferred status changes execution/kernel identity without scratch growth");
    expect(rejects_deferred(registry,deferred_binding,buffer_request,"bound deferred MoE status mode differs from request"),"deferred status rejects synchronous MoE bindings");
    expect(rejects_deferred(deferred_registry,binding_request,buffer_request,"bound deferred MoE status mode differs from request"),"default status rejects deferred MoE bindings");
    auto deferred_graph=deferred_binding;deferred_graph.require_graph_safe=true;
    expect(rejects_deferred(deferred_registry,deferred_graph,buffer_request,"deferred MoE status supports eager C1 only"),"deferred status rejects graph-safe admission");
    deferred_graph=deferred_binding;deferred_graph.device_graph_inputs=true;
    expect(rejects_deferred(deferred_registry,deferred_graph,buffer_request,"deferred MoE status supports eager C1 only"),"deferred status rejects graph dynamic inputs");
    auto deferred_rows=deferred_binding;deferred_rows.logical_rows=2;
    auto deferred_row_buffers=buffer_request;deferred_row_buffers.logical_rows=2;
    expect(rejects_deferred(deferred_registry,deferred_rows,deferred_row_buffers,"deferred MoE status supports eager C1 only"),"deferred status rejects multirow execution");
    auto deferred_concurrency=deferred_binding;deferred_concurrency.request_concurrency=2;
    expect(rejects_deferred(deferred_registry,deferred_concurrency,buffer_request,
        "deferred MoE status supports eager C1 only"),"deferred status rejects C2 execution for its own cause");
    auto deferred_q51=q51_binding;deferred_q51.q4k_a8g32_gate_up=true;deferred_q51.deferred_moe_status=true;
    auto deferred_q51_buffers=q51_buffers;deferred_q51_buffers.q4k_a8g32_gate_up=true;
    const auto deferred_q51_registry=make_registry(model,deferred_q51);
    const auto deferred_q51_compiled=strix::compile_serial_execution(model,deferred_q51_registry,deferred_q51,deferred_q51_buffers);
    expect(deferred_q51_compiled.execution_identity!=q51_compiled.execution_identity,
        "deferred marker preserves existing grouped and A8 suffix validation");

    auto batched_binding = deferred_q51;
    batched_binding.batched_moe_activation = true;
    const auto batched_registry = make_registry(model,batched_binding);
    const auto batched_compiled = strix::compile_serial_execution(model,batched_registry,batched_binding,deferred_q51_buffers);
    expect(batched_compiled.execution_identity != deferred_q51_compiled.execution_identity &&
        batched_compiled.kernel_plan_identity != deferred_q51_compiled.kernel_plan_identity &&
        batched_compiled.arena.total_bytes == deferred_q51_compiled.arena.total_bytes,
        "activation batching changes selected execution identity without changing scratch");
    expect(rejects_deferred(deferred_q51_registry,batched_binding,deferred_q51_buffers,
        "bound batched MoE activation differs from request"), "batched mode rejects unbatched launchers");
    expect(rejects_deferred(batched_registry,deferred_q51,deferred_q51_buffers,
        "bound batched MoE activation differs from request"), "unbatched mode rejects batched launchers");
    auto invalid_batch = binding_request; invalid_batch.batched_moe_activation = true;
    expect(rejects_deferred(registry,invalid_batch,buffer_request,
        "batched MoE activation requires eager C1 A8 execution"), "batching requires A8 before binding");
    invalid_batch = batched_binding; invalid_batch.require_graph_safe = true;
    expect(rejects_deferred(batched_registry,invalid_batch,deferred_q51_buffers,
        "batched MoE activation requires eager C1 A8 execution"), "batched activation rejects graphs for its own cause");
    auto down_binding = batched_binding;
    down_binding.q51_slot_parallel_down = true;
    down_binding.a8_down_q51 = true;
    auto down_buffers = deferred_q51_buffers;
    down_buffers.q51_slot_parallel_down = true;
    down_buffers.a8_down_q51 = true;
    const auto down_registry = make_registry(model, down_binding);
    const auto down_compiled = strix::compile_serial_execution(model, down_registry, down_binding, down_buffers);
    // Another buffer can dominate the lifetime-reused arena's total size.
    // Check the actual routed workspace allocations rather than total growth.
    std::size_t down_workspace_allocations = 0;
    bool down_workspace_sizes_match = true;
    for (const auto& allocation : down_compiled.arena.allocations) {
        if (allocation.use.buffer.buffer_class != strix::ExecutionBufferClass::mlp_intermediate) continue;
        ++down_workspace_allocations;
        down_workspace_sizes_match &= allocation.bytes == 176128U;
    }
    expect(down_compiled.execution_identity != batched_compiled.execution_identity &&
        down_compiled.kernel_plan_identity != batched_compiled.kernel_plan_identity &&
        down_workspace_allocations != 0 && down_workspace_sizes_match,
        "A8 down binds a new arithmetic identity and distinct workspace");
    auto wrong_down_buffers = down_buffers;
    wrong_down_buffers.a8_down_q51 = false;
    expect(rejects_deferred(down_registry,down_binding,wrong_down_buffers,
        "A8 down arithmetic differs from buffer admission"), "down numerical request cannot borrow exact workspace admission");
    auto q80_binding = down_binding;
    q80_binding.a8_down_q80 = true;
    auto q80_buffers = down_buffers;
    q80_buffers.a8_down_q80 = true;
    const auto q80_registry = make_registry(model,q80_binding);
    const auto q80_compiled = strix::compile_serial_execution(model,q80_registry,q80_binding,q80_buffers);
    expect(q80_compiled.execution_identity != down_compiled.execution_identity &&
        q80_compiled.arena.total_bytes == down_compiled.arena.total_bytes,
        "Q8 extension has its own identity while reusing quantized down storage");
    expect(rejects_deferred(down_registry,q80_binding,q80_buffers,
        "bound A8 down numerical identity differs from request"), "Q8 extension rejects Q51-only kernel identity");
    auto q5k_binding=q80_binding;
    auto q5k_buffers=q80_buffers;
    q5k_binding.q5k_a8g32_gate_up=true;
    q5k_buffers.q5k_a8g32_gate_up=true;
    const auto q5k_registry=make_registry(model,q5k_binding);
    const auto q5k_compiled=strix::compile_serial_execution(model,q5k_registry,q5k_binding,q5k_buffers);
    expect(q5k_compiled.execution_identity!=q80_compiled.execution_identity &&
        q5k_compiled.kernel_plan_identity!=q80_compiled.kernel_plan_identity &&
        q5k_compiled.arena.total_bytes==q80_compiled.arena.total_bytes,
        "Q5K gate/up has separate identities with unchanged A8 arena");
    expect(rejects_deferred(q5k_registry,q5k_binding,q80_buffers,
        "Q5K A8 gate/up differs from buffer admission"),"Q5K gate/up cannot borrow another profile admission");
    expect(rejects_deferred(q80_registry,q5k_binding,q5k_buffers,
        "bound Q5K A8 gate/up identity differs from request"),"Q5K gate/up rejects missing numerical marker");

    if (failures == 0) {
        std::cout << "compiled execution tests passed\n";
    }
    return failures == 0 ? 0 : 1;
}
