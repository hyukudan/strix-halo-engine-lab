#include "strix/execution_buffers.hpp"
#include "strix/execution_io.hpp"
#include "strix/moe_q4k_a8_runtime.hpp"

#include <cstdint>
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

}  // namespace

int main() {
    static_assert(static_cast<unsigned>(strix::ExecutionBufferClass::hyper_workspace) == 10U);
    static_assert(static_cast<unsigned>(strix::ExecutionBufferClass::router_workspace) == 11U);
    const auto model =
        strix::ModelContract::qwen38_flash_next();

    strix::ExecutionBufferRequest request;
    request.logical_rows = 1;

    const auto c1 =
        strix::build_serial_execution_buffer_plan(
            model, request);

    expect(c1.expanded_hidden_bytes ==
               4ULL * 2560ULL * 2ULL,
           "C1 expanded hidden buffer matches hc_count * hidden BF16");
    expect(c1.hidden_bytes == 2560ULL * 2ULL,
           "C1 hidden buffer matches one BF16 hidden row");
    expect(c1.injection_weight_bytes == 4ULL * 4ULL,
           "C1 injection weights use four FP32 controls");
    expect(c1.route_index_bytes == 10ULL * 4ULL &&
               c1.route_weight_bytes == 10ULL * 4ULL,
           "C1 route metadata matches top-10");
    expect(c1.logits_bytes == 248320ULL * 4ULL,
           "C1 full logits materialization is explicit");
    expect(c1.ple_workspace_bytes == 138'496ULL,
           "C1 PLE workspace uses canonical aligned layout");
    expect(c1.indexed_attention_workspace_bytes > 0 &&
               c1.indexed_attention_workspace_bytes <
                   600ULL * 1024ULL,
           "C1 indexed-attention workspace is explicit and bounded");
    expect(c1.mlp_intermediate_bytes ==
               (2ULL * 640ULL + 2560ULL) * 4ULL + 4ULL,
           "C1 MoE temporary stores gate/up, FP32 output accumulation and validation");
    {
        // moe-wave-rows: the incumbent block rounded to 16 bytes, then top_k x 2I FP32 slots (Flash Next: K 10, I 640).
        auto wave = request;
        wave.moe_wave_rows = true;
        const auto w1 = strix::build_serial_execution_buffer_plan(model, wave);
        const auto block = (((2ULL * 640ULL + 2560ULL) * 4ULL + 4ULL) + 15ULL) & ~15ULL;
        expect(w1.mlp_intermediate_bytes == block + 10ULL * 2ULL * 640ULL * 4ULL,
            "moe-wave-rows MoE temporary = aligned incumbent block + top_k x 2I FP32 slots");
        expect(block == 15'376ULL, "aligned incumbent block (15,364 -> 15,376 bytes)");
        auto wave8 = wave;
        wave8.logical_rows = 8;
        expect(strix::build_serial_execution_buffer_plan(model, wave8).mlp_intermediate_bytes ==
                   8ULL * w1.mlp_intermediate_bytes,
            "moe-wave-rows temporary scales with logical rows");
        const auto q4 = strix::ModelContract::qwen4_35b_a3b();
        {
            strix::ExecutionBufferRequest expanded;
            expanded.parallel_moe_router = expanded.moe_route_validation = expanded.shared_router_gate = true;
            expanded.moe_wave_rows = true;
            for (const auto width : {8U, 10U, 12U, 16U}) {
                expanded.moe_expansion = strix::moe::resolve_expansion(8U, width, 256U, strix::moe::NormScale::eq4);
                const auto plan = strix::build_serial_execution_buffer_plan(q4, expanded);
                expect(q4.num_experts_per_token == 8U, "MoE expansion never edits checkpoint width");
                expect(plan.route_index_bytes == ((4ULL * width + 15U) & ~15ULL) + 4ULL,
                       "expanded indices include aligned validation word");
                expect(plan.route_weight_bytes == 4ULL * (width + 1U), "expanded weights keep the shared gate after K");
                expect(plan.mlp_intermediate_bytes == 12304ULL + 4096ULL * width,
                       "wave-row storage follows execution width");
            }
            for (unsigned invalid = 0; invalid < 5U; ++invalid) {
                auto bad = expanded;
                if (invalid == 0U) bad.moe_expansion.trained_k = 10U;
                if (invalid == 1U) bad.moe_expansion.executed_k = 17U;
                if (invalid == 2U) bad.logical_rows = 2U;
                if (invalid == 3U) bad.moe_route_validation = false;
                if (invalid == 4U) bad.q4k_a8g32_gate_up = true;
                try {
                    (void)strix::build_serial_execution_buffer_plan(q4, bad);
                    expect(false, "unbound MoE storage plan must be rejected");
                } catch (const std::invalid_argument&) {}
            }
        }
        strix::ExecutionBufferRequest q4_request;
        q4_request.moe_wave_rows = true;
        expect(strix::build_serial_execution_buffer_plan(q4, q4_request).mlp_intermediate_bytes >=
                   ((((2ULL * 512ULL + 2048ULL) * 4ULL + 4ULL) + 15ULL) & ~15ULL) + 8ULL * 2ULL * 512ULL * 4ULL,
            "qwen4 moe-wave-rows temporary covers 12,304 + 32,768 bytes");
    }
    expect(c1.gdn_workspace_bytes ==
               22'624ULL * 4ULL,
           "C1 FP32 analytical GDN workspace covers qkv z a b and core");
    expect(c1.expanded_hidden_buffers == 2 &&
               c1.hidden_buffers == 3,
           "serial plan reserves ping-pong hyper state and MoE branch buffers");
    expect(c1.peak_with_materialized_logits_bytes >
               c1.peak_internal_bytes,
           "full logits can dominate internal decode scratch");

    request.logical_rows = 8;
    const auto r8 =
        strix::build_serial_execution_buffer_plan(
            model, request);
    expect(r8.expanded_hidden_bytes ==
               8ULL * c1.expanded_hidden_bytes &&
               r8.logits_bytes ==
                   8ULL * c1.logits_bytes &&
               r8.mlp_intermediate_bytes ==
                   8ULL * c1.mlp_intermediate_bytes &&
               r8.gdn_workspace_bytes ==
                   8ULL * c1.gdn_workspace_bytes,
           "buffer planner scales explicitly with logical row class");

    bool invalid = false;
    try {
        auto bad = request;
        bad.logical_rows = 0;
        static_cast<void>(
            strix::build_serial_execution_buffer_plan(
                model, bad));
    } catch (const std::invalid_argument&) {
        invalid = true;
    }
    expect(invalid,
           "zero-row execution buffer plan is rejected");

    {
        // HipResidualPrecision: FP32 HC streams double the stream buffer; the FP32 router input sizes every hidden
        // slot for FP32 elements; a model without HC streams refuses both.
        strix::ExecutionBufferRequest wide;
        wide.stream_element_bytes = 4;
        const auto streams = strix::build_serial_execution_buffer_plan(model, wide);
        expect(streams.expanded_hidden_bytes == 2ULL * c1.expanded_hidden_bytes && streams.hidden_bytes == c1.hidden_bytes,
               "FP32 streams widen only the HC stream buffer");
        wide.fp32_router_input = true;
        const auto routed = strix::build_serial_execution_buffer_plan(model, wide);
        expect(routed.hidden_bytes == 2560ULL * 4ULL && routed.expanded_hidden_bytes == streams.expanded_hidden_bytes,
               "FP32 router input sizes the hidden slots for FP32");
        auto plain = model;
        plain.hc_count = 1;
        bool refused = false;
        try { (void)strix::build_serial_execution_buffer_plan(plain, wide); } catch (const std::invalid_argument&) { refused = true; }
        expect(refused, "residual precision requires HC streams");
        strix::ExecutionBufferRequest odd;
        odd.stream_element_bytes = 3;
        refused = false;
        try { (void)strix::build_serial_execution_buffer_plan(model, odd); } catch (const std::invalid_argument&) { refused = true; }
        expect(refused, "stream element bytes are 2 or 4");
    }

    strix::ExecutionBufferRequest router_request;
    router_request.moe_route_validation = true;
    expect(strix::build_serial_execution_buffer_plan(model, router_request).route_index_bytes == 40U,
        "fused validation requires parallel router topology");
    router_request.parallel_moe_router = true;
    const auto validated = strix::build_serial_execution_buffer_plan(model, router_request);
    expect(validated.route_index_bytes == 52U && validated.route_weight_bytes == 40U,
        "C1 top-10 reserves one aligned validation word without changing weights");
    router_request.shared_router_gate = true;
    const auto combined = strix::build_serial_execution_buffer_plan(model, router_request);
    expect(combined.route_index_bytes == 52U && combined.route_weight_bytes == 44U,
        "shared gate and route validation own separate tails");
    router_request.logical_rows = 8U;
    const auto wide = strix::build_serial_execution_buffer_plan(model, router_request);
    expect(wide.route_index_bytes == 320U && wide.route_weight_bytes == 320U,
        "wide routes keep the incumbent layout");
    router_request = {};
    expect(strix::build_serial_execution_buffer_plan(model, router_request).router_workspace_bytes == 0,
           "default request admits no router workspace");
    router_request.parallel_moe_router = true;
    router_request.logical_rows = 2;
    const auto router_buffers = strix::build_serial_execution_buffer_plan(model, router_request);
    expect(router_buffers.router_workspace_bytes == 2ULL * model.num_experts * sizeof(float),
           "two-row router workspace admits every FP32 logit");
    auto tail_model = model;
    tail_model.num_experts = 33;
    expect(strix::build_serial_execution_buffer_plan(tail_model, router_request).router_workspace_bytes == 512ULL,
           "router workspace admission rounds the whole row span to 256 bytes");

    strix::ExecutionBufferRequest a8_down;
    a8_down.q4k_a8g32_gate_up = true;
    a8_down.grouped_exact_q51_down = true;
    a8_down.q51_slot_parallel_down = true;
    const auto exact_down_buffers = strix::build_serial_execution_buffer_plan(model, a8_down);
    a8_down.a8_down_q51 = true;
    const auto uniform_model = strix::ModelContract::qwen4_35b_a3b();
    const auto uniform_layout = strix::moe_q4k_a8::build_runtime_workspace(uniform_model.hidden_size,
        uniform_model.moe_intermediate_size, uniform_model.num_experts, uniform_model.num_experts_per_token, true, true);
    expect(strix::build_serial_execution_buffer_plan(uniform_model, a8_down).mlp_intermediate_bytes >=
        uniform_layout.total_bytes, "Qwen4 Q5_1 down reserves the complete A8 workspace");
    const auto quantized_down_buffers = strix::build_serial_execution_buffer_plan(model, a8_down);
    expect(quantized_down_buffers.mlp_intermediate_bytes > exact_down_buffers.mlp_intermediate_bytes,
           "down quantization reserves distinct codes scales and sums beyond exact raw dots");
    a8_down.a8_down_q80 = true;
    a8_down.q5k_a8g32_gate_up = true;
    expect(strix::build_serial_execution_buffer_plan(model, a8_down).mlp_intermediate_bytes ==
               quantized_down_buffers.mlp_intermediate_bytes,
           "Q8 extension reuses the same exclusive down workspace");
    {
        // Review P2-1: A8 and moe-wave-rows together reserve the max of both layouts (a layer without the A8 pack
        // falls through to the wave-row launches, whose slots follow the incumbent block).
        auto both = a8_down;
        both.moe_wave_rows = true;
        strix::ExecutionBufferRequest wave_only;
        wave_only.moe_wave_rows = true;
        const auto both_bytes = strix::build_serial_execution_buffer_plan(model, both).mlp_intermediate_bytes;
        const auto wave_bytes = strix::build_serial_execution_buffer_plan(model, wave_only).mlp_intermediate_bytes;
        expect(both_bytes >= quantized_down_buffers.mlp_intermediate_bytes && both_bytes >= wave_bytes &&
                   (both_bytes == quantized_down_buffers.mlp_intermediate_bytes || both_bytes == wave_bytes),
            "A8 + moe-wave-rows MoE temporary = max(A8 layout, wave-row layout)");
    }
    for (unsigned failure_case = 0; failure_case != 4; ++failure_case) {
        auto bad = a8_down;
        if (failure_case == 0) bad.a8_down_q51 = false;
        if (failure_case == 1) bad.logical_rows = 2;
        if (failure_case == 2) bad.q51_slot_parallel_down = false;
        if (failure_case == 3) bad.activation_element_bytes = 4;
        bool rejected = false;
        try { (void)strix::build_serial_execution_buffer_plan(model, bad); }
        catch (const std::invalid_argument&) { rejected = true; }
        expect(rejected, "down quantization rejects unsupported storage or topology before allocation");
    }

    if (failures == 0) {
        std::cout << "execution buffer tests passed\n";
    }
    return failures == 0 ? 0 : 1;
}
