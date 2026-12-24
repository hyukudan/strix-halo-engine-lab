#include "strix/device/graph_inspection.hpp"
#include "strix/graph_ple.hpp"
#include "strix/dist/lockstep_execution_hip.hpp"
#include "strix/dist/lockstep_witness_hip.hpp"
#include "strix/hip_generation_output.hpp"
#include "strix/hip_check.hpp"
#include "strix/hip_serial_graph.hpp"
#include "strix/hip_launch_context.hpp"
#include "strix/hip_qwen_rotary_table.hpp"
#include "strix/hip_rot_lut_binding.hpp"
#include "strix/serial_graph_split.hpp"
#include "strix/runtime_launchers.hpp"
#include "strix/dispatch_resources.hpp"
#include <hip/hip_runtime.h>
#include "strix/env_flags.hpp"
#include <array>
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix {
namespace {
using strix::hip_check;
void graph_position_prepare(const ExecutionDispatchContext& context, void*) {
    if (context.op != SerialOp::position_prepare || !hip_graph_position())
        throw std::invalid_argument("graph position bookkeeping requires device-input scope");
    // Host position history is published by the replay owner after completion.
}
constexpr std::uint64_t graph_position_identity = 0x47525048504f5331ULL;
std::atomic<std::uint64_t> next_graph_generation{1};
// Fixture only (testing::fail_next_serial_graph_capture_after_fork).
std::atomic<bool> capture_fault_after_fork{false};
std::uint64_t reserve_generation() {
    auto generation = next_graph_generation.load();
    for (;;) {
        if (!generation || generation == std::numeric_limits<std::uint64_t>::max())
            throw std::overflow_error("graph allocation generation exhausted");
        if (next_graph_generation.compare_exchange_weak(generation, generation + 1)) return generation;
    }
}
__global__ void validate_graph_logits(const float* values, std::uint32_t count, std::uint32_t* status) {
    const auto index = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count && !isfinite(values[index])) atomicOr(status, 32U);
}
bool verify_graph_invariants() {
    static const bool on = strix::envcfg::flag("STRIX_VERIFY_GRAPH_INVARIANTS", false);
    return on;
}
class CaptureDispatcher final : public EagerExecutionDispatcher {
public:
    // `overlap` (device PLE mode with STRIX_PLE_L0_OVERLAP): the device PLE gather is forked onto its
    // auxiliary stream before the first captured step and joined by the PLE step, as graph event edges.
    // `split` (host-prefix mode, strix/serial_graph_split.hpp): the steps up to and including the PLE step are
    // not recorded and not launched here; their routes are kept for the replay, which runs them eagerly.
    CaptureDispatcher(const CompiledLaunchPlan& plan, std::uint32_t vocabulary, HipPleDeviceGather* overlap = nullptr,
        const ExecutionRuntimeResources* resources = nullptr, std::span<const ExecutionStep> steps = {},
        bool split = false, HipGreedyRowsReply* reply = nullptr)
        : direct_(plan), vocabulary_(vocabulary), overlap_(overlap), resources_(resources), steps_(steps),
          recorder_(split), reply_(reply) {}
    void dispatch_kernel(const ExecutionDispatchContext& context) override {
        if (route(context, true) != serial_graph::StepRoute::captured) return;
        enter();
        auto* pair = reply_ ? dist::lockstep::ExecutionScope::checked(hip_execution_stream()) : nullptr;
        if (pair && pair->during_routed && !independent(context))
            std::exchange(pair->during_routed, {})();
        if (context.op == SerialOp::lm_head)
            dist::lockstep::LogitWitness::record(false, 1U, hip_execution_stream(),
                [&](unsigned) { return resolve_dispatch_read(context, 0); });
        if (context.op == SerialOp::lm_head && reply_) {
            auto* binding = dist::lockstep::ExecutionScope::checked(hip_execution_stream());
            if (!binding || !binding->greedy) throw std::logic_error("missing serial split greedy binding");
            const auto view = resolve_dispatch_read(context, 0);
            if (!view.address || view.bytes < 2ULL * binding->routed.width)
                throw std::invalid_argument("serial split greedy hidden row");
            const void* input = reinterpret_cast<const void*>(view.address);
            binding->greedy({&input, 1U}, reply_);
            return;
        }
        direct_.dispatch_kernel(context);
        if (pair && pair->during_routed) {
            if (context.op != SerialOp::shared_expert) throw std::logic_error("missing routed overlap");
            shared_step_ = context.step_id;
            shared_input_ = resolve_dispatch_read(context, 0);
            shared_output_ = resolve_dispatch_write(context, 0);
        }
        if (context.op == SerialOp::lm_head) {
            const auto output = resolve_dispatch_write(context, 0);
            if (output.bytes < static_cast<std::uint64_t>(vocabulary_) * 4)
                throw std::invalid_argument("graph logits output is undersized");
            if (verify_graph_invariants()) {
                hipLaunchKernelGGL(validate_graph_logits, dim3((vocabulary_ - 1U) / 256U + 1U), dim3(256),
                    0, hip_execution_stream(), reinterpret_cast<const float*>(output.address), vocabulary_, hip_graph_status());
                hip_check(hipGetLastError(), "graph logits finite validation");
            }
        }
    }
    void dispatch_runtime_step(const ExecutionDispatchContext& context) override {
        if (route(context, false) != serial_graph::StepRoute::captured) return;
        enter();
        if (reply_) {
            auto* pair = dist::lockstep::ExecutionScope::checked(hip_execution_stream());
            if (pair && pair->during_routed) std::exchange(pair->during_routed, {})();
        }
        direct_.dispatch_runtime_step(context);
    }
    [[nodiscard]] const serial_graph::HostPrefixRecorder& recorder() const noexcept { return recorder_; }
    [[nodiscard]] std::vector<serial_graph::StepRoute> take_routes() noexcept { return std::move(routes_); }
private:
    bool independent(const ExecutionDispatchContext& next) const {
        if (next.op != SerialOp::moe_experts || next.step_id != shared_step_ + 1U ||
            !next.layer || next.layer != steps_[shared_step_].layer || next.reads.empty()) return false;
        const auto input = resolve_dispatch_read(next, 0);
        if (input.address != shared_input_.address || input.bytes != shared_input_.bytes) return false;
        const auto overlaps = [](const auto& a, const auto& b) {
            return a.address <= b.address ? b.address - a.address < a.bytes : a.address - b.address < b.bytes;
        };
        const auto unsafe = [&](const auto& view) {
            return overlaps(view, shared_input_) || overlaps(view, shared_output_);
        };
        for (std::size_t j = 0; j < next.writes.size(); ++j)
            if (unsafe(resolve_dispatch_write(next, j))) return false;
        for (std::size_t j = 0; j < next.temporaries.size(); ++j)
            if (unsafe(resolve_dispatch_temporary(next, j))) return false;
        for (std::size_t j = 1; j < next.reads.size(); ++j)
            if (overlaps(resolve_dispatch_read(next, j), shared_output_)) return false;
        return true;
    }
    std::uint32_t shared_step_ = 0;
    ExecutionBufferAddress shared_input_{}, shared_output_{};
    serial_graph::StepRoute route(const ExecutionDispatchContext& context, bool kernel_step) {
        if (context.step_id >= steps_.size() || steps_[context.step_id].id != context.step_id ||
            steps_[context.step_id].op != context.op)
            throw std::logic_error("graph capture dispatched a step outside its compiled plan");
        routes_.push_back(recorder_.route(steps_[context.step_id], kernel_step));
        return routes_.back();
    }
    void enter() {
        if (entered_) return;
        entered_ = true;
        if (overlap_ && resources_) {
            overlap_->fork(*resources_);
            if (capture_fault_after_fork.exchange(false))
                throw std::runtime_error("injected serial graph capture failure after the device PLE fork");
        }
    }
    DirectLaunchDispatcher direct_;
    std::uint32_t vocabulary_;
    HipPleDeviceGather* overlap_;
    const ExecutionRuntimeResources* resources_;
    std::span<const ExecutionStep> steps_;
    serial_graph::HostPrefixRecorder recorder_;
    HipGreedyRowsReply* reply_;
    std::vector<serial_graph::StepRoute> routes_;
    bool entered_ = false;
};
}
struct HipSerialGraph::Impl {
    CompiledSerialExecution compiled;
    std::shared_ptr<HipLauncherCatalog> catalog;
    std::shared_ptr<const HipSerialGraphResources> owner;
    ExecutionLauncherRegistry launchers;
    CompiledLaunchPlan launches;
    GraphCapturePlan capture;
    HipLaunchContext scope;
    hipStream_t stream = nullptr;
    hipGraph_t graph = nullptr, abandoned_graph = nullptr;
    std::size_t pair_messages = 0;
    HipGreedyRowsReply winner{};
    hipGraphExec_t executable = nullptr;
    void* auxiliary = nullptr;
    void* auxiliary_host = nullptr;
    int device = -1;
    bool failed = false, pending = false, capturing = false;
    std::array<std::byte, 16> input{};
    std::array<std::uint32_t, 7> previous{}, next{};
    std::uint32_t status = 0, history_count = 0;
    std::uint64_t rot_lut_generation = 0U;
    std::vector<std::uint32_t> order;
    // Device PLE mode (strix/ple_device_gather.hpp): the owner keeps its host lookup as the eager fallback
    // and the captured PLE step runs on the device. The n-gram history is then one device buffer the graph
    // advances in place; `history_mirrored` says it holds the bytes of `next` (the last completed replay).
    ple_device::GraphMode ple_mode = ple_device::GraphMode::omitted;
    PleHistoryHashContract ple_contract{};
    bool history_mirrored = false;
    [[nodiscard]] bool device_ple() const noexcept { return ple_mode == ple_device::GraphMode::device; }
    // Host-prefix mode (strix/serial_graph_split.hpp): the first `prefix` steps of `order` run eagerly at every
    // token with the owner's host lookup, on this graph's stream under `prefix_scope`; the graph holds the rest.
    // `routes` is the route of every step of `order` (all captured for a whole-plan graph).
    [[nodiscard]] bool host_prefix() const noexcept { return ple_mode == ple_device::GraphMode::host_prefix; }
    std::vector<serial_graph::StepRoute> routes;
    std::size_t prefix = 0;
    HipLaunchContext prefix_scope;
    std::optional<DirectLaunchDispatcher> prefix_dispatcher;
    // The PLE mode of the owner's resources now; throws when a captured graph may not consume them.
    // A host PLE prefetch in flight is such a refusal, at capture and at every replay (current()): this graph
    // has no eager fallback of its own. Its owner must not start a host prefetch while it replays graphs and
    // must run the eager path itself for a token it prefetched. No serving owner builds this graph today.
    [[nodiscard]] ple_device::GraphMode assess_ple(const ExecutionRuntimeResources& resources) const {
        if (!resources.ple_embedding_lookup && !resources.ple_history_hash_contract && !resources.ple_prefetch)
            return ple_device::GraphMode::omitted;
        const auto decision = assess_graph_ple_mode(resources, ple_contract, catalog->ple_device_gather() != nullptr,
            serial_graph::host_prefix_enabled());
        if (decision.mode == ple_device::GraphMode::refused)
            throw std::invalid_argument(std::string("whole graph resources must omit eager host lookup/preprocessing: ") +
                decision.reason);
        return decision.mode;
    }
    // The resources as the captured graph consumes them (graph capture and replay eligibility).
    [[nodiscard]] ExecutionRuntimeResources graph_view(const ExecutionRuntimeResources& resources) const {
        return device_ple() || host_prefix() ? graph_ple_device_view(resources) : resources;
    }
    const ExecutionRuntimeResources& current() const {
        if (rot_lut_generation == 0U || rot_lut_generation != hip_rot_lut::binding_generation())
            throw std::invalid_argument("graph bound rot-lut registry changed");
        int active = -1; hip_check(hipGetDevice(&active), "graph active device");
        if (active != device) throw std::invalid_argument("graph device changed");
        const auto& resources = owner->current();
        if (assess_ple(resources) != ple_mode) throw std::invalid_argument("graph PLE mode changed");
        const auto assessment = assess_compiled_serial_graph_replay(compiled, capture, graph_view(resources), scope.arguments, 0);
        if (!assessment.candidate_eligible) throw std::invalid_argument("graph resources/bindings changed");
        return resources;
    }
    bool drain() noexcept {
        if (!stream && !auxiliary && !auxiliary_host && !graph && !executable && !abandoned_graph) return true;
        try { int active = -1; if (hipGetDevice(&active) != hipSuccess || active != device) return false;
            if (stream && hipStreamQuery(stream) != hipSuccess) return false;
            pending = false; return true;
        } catch (...) { return false; }
    }
    bool destroy() noexcept {
        if (abandoned_graph) { if (hipGraphDestroy(abandoned_graph) != hipSuccess) return false; abandoned_graph = nullptr; }
        if (executable) { if (hipGraphExecDestroy(executable) != hipSuccess) return false; executable = nullptr; }
        if (graph) { if (hipGraphDestroy(graph) != hipSuccess) return false; graph = nullptr; }
        if (auxiliary_host) {
            if (hipHostFree(auxiliary_host) != hipSuccess) return false;
            auxiliary_host = nullptr;
            auxiliary = nullptr;
        } else if (auxiliary) {
            if (hipFree(auxiliary) != hipSuccess) return false;
            auxiliary = nullptr;
        }
        if (stream) {
            // This stream's graphs are destroyed: the catalog's device PLE owner may serve another stream.
            if (auto* const ple = catalog ? catalog->ple_device_gather() : nullptr) ple->release_stream(stream);
            if (hipStreamDestroy(stream) != hipSuccess) return false; stream = nullptr;
        }
        return true;
    }
    // End a capture that failed part-way. An unjoined device PLE fork makes hipStreamEndCapture return
    // hipErrorStreamCaptureUnjoined, and an invalidated capture returns hipErrorStreamCaptureInvalidated.
    // Whether such a refused end also ended the capture is the runtime's choice and is not assumed: after
    // every end call the stream itself is asked (hipStreamIsCapturing). If it is still inside the capture
    // and a device PLE owner forked from it, the fork is joined (HipPleDeviceGather::join_failed_capture)
    // and the capture is ended once more, now as a joined one, and the stream is asked again. `capturing`
    // stays set only when the stream really is still inside a capture (or cannot be asked), which is the
    // one case where the handles must not be destroyed.
    void end_failed_capture(HipPleDeviceGather* ple) noexcept {
        if (!capturing) return;
        const auto end = [this]() noexcept {
            hipGraph_t discarded = nullptr;
            (void)hipStreamEndCapture(stream, &discarded);
            // A graph that cannot be destroyed now is kept for destroy(); a second one would be leaked.
            if (discarded && discarded != graph && hipGraphDestroy(discarded) != hipSuccess && !abandoned_graph)
                abandoned_graph = discarded;
            hipStreamCaptureStatus stream_capture{};
            return hipStreamIsCapturing(stream, &stream_capture) != hipSuccess ||
                   stream_capture != hipStreamCaptureStatusNone;
        };
        capturing = end();
        if (capturing && ple && ple->join_failed_capture(stream)) capturing = end();
    }
    ~Impl() { (void)destroy(); }
    // Host-prefix mode: admit the token before its first eager launch (replay() packs the same values again).
    // `pending` stays set until the graph launch that follows the prefix has completed.
    void begin_prefix(std::uint32_t token, std::uint64_t position) {
        const auto& resources = current();
        static_cast<void>(pack_graph_inputs(graph_input_layout(1), std::span<const std::uint32_t>(&token, 1),
            std::span<const std::uint64_t>(&position, 1), compiled.vocab_size,
            resources.session_state_layout->context_tokens));
        pending = true;
    }
    void replay(std::uint32_t token, std::uint64_t position) {
        const auto& resources = current();
        const auto packed = pack_graph_inputs(graph_input_layout(1), std::span<const std::uint32_t>(&token, 1),
            std::span<const std::uint64_t>(&position, 1), compiled.vocab_size,
            resources.session_state_layout->context_tokens);
        std::copy(packed.begin(), packed.end(), input.begin());
        const auto ngram = resolve_session_state(*resources.session_state_layout, *resources.session_state_memory,
            SessionStateComponent::ngram_history);
        const auto position_state = resolve_session_state(*resources.session_state_layout, *resources.session_state_memory,
            SessionStateComponent::position_history);
        if (ngram.storage != SessionStateStorage::host || ngram.bytes < history_count * 4ULL ||
            position_state.storage != SessionStateStorage::host || position_state.bytes < 8)
            throw std::invalid_argument("graph host bookkeeping bindings changed");
        if (history_count) std::memcpy(previous.data(), reinterpret_cast<const void*>(ngram.address), history_count * 4ULL);
        // Device-resident history: the device buffer already holds the host history when the host state is
        // still the bytes the last completed replay produced; anything else (first replay, an eager token,
        // a restore) uploads it as before.
        const bool history_resident = device_ple() && history_mirrored &&
            std::memcmp(previous.data(), next.data(), history_count * 4ULL) == 0;
        history_mirrored = false;
        pending = true;
        if (auxiliary_host) {
            auto* const aux = static_cast<std::byte*>(auxiliary_host);
            std::memcpy(aux, input.data(), input.size());
            if (history_count && !history_resident) std::memcpy(aux + 32U, previous.data(), history_count * 4ULL);
            std::atomic_thread_fence(std::memory_order_release);
        } else {
            hip_check(hipMemcpyAsync(reinterpret_cast<void*>(scope.arguments.memory.arena_base), input.data(), input.size(),
                hipMemcpyHostToDevice, stream), "graph input upload");
            if (history_count && !history_resident) hip_check(hipMemcpyAsync(reinterpret_cast<void*>(scope.ngram_input.arena_base), previous.data(),
                history_count * 4ULL, hipMemcpyHostToDevice, stream), "graph history upload");
        }
        if (pair_messages) {
            auto* pair = dist::lockstep::ExecutionScope::checked(stream);
            if (!pair || !pair->replay || host_prefix()) throw std::logic_error("missing serial lockstep graph");
            auto* reply = reinterpret_cast<HipGreedyRowsReply*>(static_cast<std::byte*>(auxiliary) + 96U);
            static_assert(sizeof(HipGreedyRowsReply) <= 16U);
            pair->replay(scope.arguments.memory.allocation_generation, 1U, pair_messages, [&] {
                // Capture the same device-input plan, replacing its terminal
                // logits with a split winner. No host prefix or host selectors.
                EagerExecutionRequest request;
                for (const auto& step : compiled.execution.steps)
                    request.state.valid = request.state.valid | step.reads_state | step.writes_state;
                request.state.generations.fill(1);
                CaptureDispatcher dispatcher(launches, scope.vocabulary_size, nullptr, &resources,
                    std::span<const ExecutionStep>(compiled.execution.steps), false, reply);
                HipLaunchScope active(scope);
                const auto result = execute_compiled_serial_eager(compiled, resources, request, dispatcher);
                if (order != result.completion_order) throw std::logic_error("split serial graph order changed");
            });
            if (!auxiliary_host)
                hip_check(hipMemcpyAsync(&winner, reply, sizeof(winner), hipMemcpyDeviceToHost, stream),
                    "split graph winner");
        } else hip_check(hipGraphLaunch(executable, stream), "whole serial graph replay");
        if (!auxiliary_host) {
            hip_check(hipMemcpyAsync(&status, reinterpret_cast<void*>(scope.status.arena_base), 4, hipMemcpyDeviceToHost, stream),
                "graph completion status");
            if (history_count) hip_check(hipMemcpyAsync(next.data(), reinterpret_cast<void*>(scope.ngram_output.arena_base),
                history_count * 4ULL, hipMemcpyDeviceToHost, stream), "graph next history");
        }
        hip_check(hipStreamSynchronize(stream), "graph replay completion");
        pending = false;
        if (auxiliary_host) {
            std::atomic_thread_fence(std::memory_order_acquire);
            const auto* const aux = static_cast<const std::byte*>(auxiliary_host);
            if (pair_messages) std::memcpy(&winner, aux + 96U, sizeof(winner));
            std::memcpy(&status, aux + 16U, 4);
            if (history_count) std::memcpy(next.data(), aux + (device_ple() ? 32U : 64U), history_count * 4ULL);
        }
        if (status != 0) throw std::runtime_error("whole graph device validation failed");
        if (pair_messages && (winner.status || winner.token >= scope.vocabulary_size))
            throw std::runtime_error("split serial graph rejected the winner");
        (void)current();
        if (history_count) std::memcpy(reinterpret_cast<void*>(ngram.address), next.data(), history_count * 4ULL);
        history_mirrored = device_ple() && history_count != 0;
        std::memcpy(reinterpret_cast<void*>(position_state.address), &position, 8);
    }
};
HipSerialGraph::HipSerialGraph(CompiledSerialExecution compiled, std::shared_ptr<HipLauncherCatalog> catalog,
    std::shared_ptr<const HipSerialGraphResources> owner, GraphMemoryRequest memory) : impl_(std::make_unique<Impl>()) {
    auto& p = *impl_;
    try {
    p.compiled = std::move(compiled); p.catalog = std::move(catalog); p.owner = std::move(owner);
    if (!p.catalog || !p.owner || !p.compiled.device_graph_inputs || !p.compiled.whole_plan_graph_safe ||
        memory.sessions != 1 || memory.shapes_per_session != 1 || memory.eligibility_classes_per_shape != 1 ||
        memory.workspace_bytes_per_instance < 112)
        throw std::invalid_argument("whole graph requires explicit C1 graph catalog, owner and auxiliary admission");
    const auto& model=p.catalog->gdn_config().model;
    require_qwen_rotary_device_payload(model.rotary_identity(),model.qwen_rotary_table.get());
    if(model.qwen_rotary_table != p.compiled.rotary_table)
        throw std::invalid_argument("whole graph catalog and compiled rotary allocation differ");
    const auto& resources = p.owner->current();
    if (!resources.session_state_layout || !resources.session_state_memory)
        throw std::invalid_argument("whole graph resources lack session state");
    // Host PLE members are admitted only in device PLE mode: the captured step then reads none of them.
    // The model's hash contract is derived once, and only for an owner that carries them.
    if (resources.ple_embedding_lookup || resources.ple_history_hash_contract || resources.ple_prefetch)
        p.ple_contract = build_ple_history_hash_contract(p.catalog->ple_launcher_config().model);
    p.ple_mode = p.assess_ple(resources);
    if (p.host_prefix()) {
        const auto& bindings = p.compiled.bindings.bindings;
        if (bindings.size() != p.compiled.execution.steps.size())
            throw std::invalid_argument("whole graph plan and bindings differ");
        if (const auto* refusal = serial_graph::host_prefix_plan_refusal(
                std::span<const ExecutionStep>(p.compiled.execution.steps),
                [&](std::size_t step) { return !bindings[step].host_or_runtime_step; }))
            throw std::invalid_argument(std::string("whole graph resources must omit eager host lookup/preprocessing: ") +
                refusal);
    }
    p.catalog->register_for_compiled_execution(p.compiled, p.launchers, &resources);
    // Catalog must register the dedicated no-host-write position implementation.
    const auto* position = p.launchers.find_runtime_launcher(SerialOp::position_prepare);
    if (!position || position->implementation_identity != graph_position_identity || position->function != &graph_position_prepare)
        throw std::invalid_argument("whole graph catalog has a host position consumer");
    p.launches = HipLauncherCatalog::compile_resident_step(p.compiled, p.launchers);
    hip_check(hipGetDevice(&p.device), "graph device");
    struct Range { std::uintptr_t base; std::uint64_t bytes; };
    const auto valid_range = [](Range range) {
        if (!range.base || !range.bytes || range.bytes > std::numeric_limits<std::uintptr_t>::max() - range.base)
            throw std::invalid_argument("graph resource address range is invalid");
    };
    const auto overlaps = [](Range a, Range b) {
        return a.base < b.base + b.bytes && b.base < a.base + a.bytes;
    };
    const auto device_binding = [&](Range range) {
        valid_range(range);
        hipPointerAttribute_t attributes{};
        hip_check(hipPointerGetAttributes(&attributes, reinterpret_cast<const void*>(range.base)), "graph resource device identity");
        if (attributes.type != hipMemoryTypeDevice || attributes.isManaged || attributes.device != p.device)
            throw std::invalid_argument("whole graph requires local owned device allocations");
        hipDeviceptr_t allocation_base{}; std::size_t allocation_bytes = 0;
        hip_check(hipMemGetAddressRange(&allocation_base, &allocation_bytes,
            reinterpret_cast<hipDeviceptr_t>(range.base)), "graph resource native extent");
        const auto base = reinterpret_cast<std::uintptr_t>(allocation_base);
        if (range.base < base || range.base - base > allocation_bytes || range.bytes > allocation_bytes - (range.base - base))
            throw std::invalid_argument("graph resource view exceeds native allocation");
    };
    if (!resources.scratch || !resources.model_weights) throw std::invalid_argument("graph lacks model/scratch bindings");
    const std::array<Range, 3> writable{{{resources.scratch->arena_base, p.compiled.arena.total_bytes},
        {resources.session_state_memory->device_base, resources.session_state_layout->device_total_bytes},
        {resources.session_state_memory->host_base, resources.session_state_layout->host_total_bytes}}};
    device_binding({resources.scratch->arena_base, resources.scratch->arena_bytes});
    device_binding({resources.session_state_memory->device_base, resources.session_state_memory->device_bytes});
    for (const auto range : writable) valid_range(range);
    for (std::size_t i = 0; i < writable.size(); ++i)
        for (std::size_t j = i + 1; j < writable.size(); ++j)
            if (overlaps(writable[i], writable[j])) throw std::invalid_argument("graph scratch and session state alias");
    if (const auto& table = p.compiled.rotary_table) {
        validate_qwen_rotary_reader(*table, nullptr);
        const Range read_only{reinterpret_cast<std::uintptr_t>(table->data()), table->descriptor().table_bytes()};
        device_binding(read_only);
        for (const auto range : writable)
            if (overlaps(read_only, range)) throw std::invalid_argument("graph rotary table aliases writable resources");
    }
    for (const auto& tensor : resources.model_weights->tensors) {
        const Range read_only{tensor.address, tensor.bytes};
        device_binding(read_only);
        for (const auto range : writable)
            if (overlaps(read_only, range)) throw std::invalid_argument("graph weights alias writable resources");
    }
    hipDeviceProp_t device_properties{}; hip_check(hipGetDeviceProperties(&device_properties, p.device), "graph device properties");
    const auto* override_arch = envcfg::lookup_unrecorded("HSA_OVERRIDE_GFX_VERSION");
    if (std::string(device_properties.gcnArchName).substr(0, 7) != "gfx1151" || (override_arch && *override_arch))
        throw std::invalid_argument("whole graph requires actual gfx1151 without architecture override");
    const bool uma_zero_copy = device_properties.integrated != 0 &&
        envcfg::flag("STRIX_SERIAL_GRAPH_UMA_ZERO_COPY", true, EnvFlagMatch::exact);
    hip_check(hipStreamCreateWithFlags(&p.stream, hipStreamNonBlocking), "graph stream create");
    std::size_t actual_bytes = 0;
    if (uma_zero_copy) {
        hip_check(hipHostMalloc(&p.auxiliary_host, 128, hipHostMallocMapped | hipHostMallocCoherent),
            "graph UMA auxiliary allocation");
        std::memset(p.auxiliary_host, 0, 128);
        hip_check(hipHostGetDevicePointer(&p.auxiliary, p.auxiliary_host, 0), "graph UMA auxiliary device view");
        hipDeviceptr_t actual_base{};
        if (hipMemGetAddressRange(&actual_base, &actual_bytes, reinterpret_cast<hipDeviceptr_t>(p.auxiliary)) != hipSuccess ||
            actual_bytes < 128) {
            (void)hipGetLastError();
            actual_bytes = 128U;
        }
    } else {
        hip_check(hipMalloc(&p.auxiliary, 128), "graph auxiliary allocation");
        hipDeviceptr_t actual_base{};
        hip_check(hipMemGetAddressRange(&actual_base, &actual_bytes, reinterpret_cast<hipDeviceptr_t>(p.auxiliary)), "graph auxiliary extent");
        if (reinterpret_cast<void*>(actual_base) != p.auxiliary || actual_bytes < 128)
            throw std::invalid_argument("graph retained scratch/auxiliary capacity exceeds admission");
    }
    hipDeviceptr_t scratch_base{}; std::size_t scratch_bytes = 0;
    hip_check(hipMemGetAddressRange(&scratch_base, &scratch_bytes,
        reinterpret_cast<hipDeviceptr_t>(resources.scratch->arena_base)), "graph retained scratch extent");
    const auto scratch_start = reinterpret_cast<std::uintptr_t>(scratch_base);
    if (resources.scratch->arena_base < scratch_start || resources.scratch->arena_base - scratch_start > scratch_bytes ||
        resources.scratch->arena_bytes > scratch_bytes - (resources.scratch->arena_base - scratch_start))
        throw std::invalid_argument("graph scratch view does not fit native allocation");
    if (actual_bytes < 128 ||
        memory.workspace_bytes_per_instance < scratch_bytes ||
        actual_bytes - 16 > memory.workspace_bytes_per_instance - scratch_bytes)
        throw std::invalid_argument("graph retained scratch/auxiliary capacity exceeds admission");
    // Bound dense and routed stages lazily grow a per-stream workspace in eager execution.
    // Reserve it before capture without executing a token; never allocate in a captured launcher.
    // This charge shares the existing explicit workspace ceiling, rather than borrowing headroom.
    p.rot_lut_generation = hip_rot_lut::binding_generation();
    if (p.rot_lut_generation == 0U) throw std::invalid_argument("graph rot-lut registry epoch exhausted");
    if (hip_rot_lut::bound_count() != 0U) {
        if (model.num_experts_per_token > hip_rot_lut::kMaxRoutedSlots)
            throw std::invalid_argument("graph rot-lut routed slots exceed binding capacity");
        const auto remaining_workspace = memory.workspace_bytes_per_instance - scratch_bytes - (actual_bytes - 16U);
        (void)hip_rot_lut::prepare_graph_workspace(p.stream, 1U,
            static_cast<unsigned>(model.num_experts_per_token), remaining_workspace);
    }
    if (p.rot_lut_generation != hip_rot_lut::binding_generation())
        throw std::invalid_argument("graph bound rot-lut registry changed during preparation");
    const auto generation = reserve_generation();
    const auto base = reinterpret_cast<std::uintptr_t>(p.auxiliary);
    p.scope.stream = p.stream; p.scope.graph_capture = true;
    p.scope.context_tokens = resources.session_state_layout->context_tokens;
    p.scope.vocabulary_size = static_cast<std::uint32_t>(p.compiled.vocab_size);
    p.scope.arguments = bind_graph_inputs(graph_input_layout(1), {p.compiled.execution_identity, base, 16, generation});
    p.scope.status = {p.compiled.execution_identity, base + 16, 4, generation};
    p.scope.ngram_input = {p.compiled.execution_identity, base + 32, 28, generation};
    // Device PLE mode advances the history in place: input and output are one binding.
    p.scope.ngram_output = p.device_ple() ? p.scope.ngram_input
                                          : ExecutionMemoryBinding{p.compiled.execution_identity, base + 64, 28, generation};
    const auto ngram = resolve_session_state(*resources.session_state_layout, *resources.session_state_memory,
        SessionStateComponent::ngram_history);
    if (ngram.bytes > 28 || ngram.bytes % 4 || !ngram.bytes) throw std::invalid_argument("graph n-gram state exceeds fixed C1 bound");
    // Host-prefix mode: the eager PLE step owns the n-gram history; the graph neither reads nor advances it.
    p.history_count = p.host_prefix() ? 0U : static_cast<std::uint32_t>(ngram.bytes / 4);
    p.capture = prepare_compiled_serial_graph_capture(p.compiled, p.graph_view(resources), p.scope.arguments, memory);
    EagerExecutionRequest request;
    for (const auto& step : p.compiled.execution.steps) request.state.valid = request.state.valid | step.reads_state | step.writes_state;
    request.state.generations.fill(1);
    // Device PLE mode binds the resident table (and empties a stale hot cache) before the capture begins.
    auto* const ple_device_owner = p.device_ple() ? p.catalog->ple_device_gather() : nullptr;
    if (ple_device_owner) ple_device_owner->prepare(resources);
    CaptureDispatcher dispatcher(p.launches, p.scope.vocabulary_size,
        ple_device_owner && ple_l0_overlap_enabled() ? ple_device_owner : nullptr, &resources,
        std::span<const ExecutionStep>(p.compiled.execution.steps), p.host_prefix());
    try {
        hip_check(hipStreamBeginCapture(p.stream, hipStreamCaptureModeThreadLocal), "serial graph capture begin"); p.capturing = true;
        { HipLaunchScope scope(p.scope);
          p.order = execute_compiled_serial_eager(p.compiled, resources, request, dispatcher).completion_order; }
        // A fork the PLE step did not join (a plan whose PLE step never reached the device branch) would
        // only surface as a generic capture-end failure: name it.
        if (ple_device_owner && ple_device_owner->forked())
            throw std::runtime_error("device PLE fork was not joined by the PLE step");
        hip_check(hipStreamEndCapture(p.stream, &p.graph), "serial graph capture end"); p.capturing = false;
        if (p.rot_lut_generation != hip_rot_lut::binding_generation())
            throw std::invalid_argument("graph bound rot-lut registry changed during capture");
        std::size_t nodes = 0; hip_check(hipGraphGetNodes(p.graph, nullptr, &nodes), "serial graph node inventory");
        if (!nodes || p.order.size() != p.compiled.execution.steps.size()) throw std::runtime_error("whole graph capture has missing work");
        p.routes = dispatcher.take_routes();
        p.prefix = dispatcher.recorder().prefix();
        if (!dispatcher.recorder().complete() || p.routes.size() != p.order.size() ||
            p.prefix + dispatcher.recorder().captured() != p.order.size() || (p.prefix != 0U) != p.host_prefix())
            throw std::runtime_error("whole graph capture did not close its host prefix at the PLE step");
        if (p.host_prefix()) {
            p.prefix_scope.stream = p.stream;
            p.prefix_dispatcher.emplace(p.launches);
        }
        hip_check(::strix::device::native::instantiate_segment_graph(&p.executable, p.graph, nullptr, nullptr, std::size_t{0}), "serial graph instantiate");
    } catch (...) {
        p.failed = true;
        // Order matters: end the capture first (joining an unjoined fork if the runtime kept the capture
        // open for it), so the auxiliary stream has left it, then let the shared owner forget the fork and
        // verify that. The owner is left either clean (usable by the
        // next graph of this catalog) or quarantined (it refuses until its stream is out of the capture).
        p.end_failed_capture(ple_device_owner);
        if (ple_device_owner) (void)ple_device_owner->reset();
        if (p.capturing || !p.drain() || !p.destroy()) (void)impl_.release();
        throw;
    }
    } catch (...) {
        if (impl_ && (!p.drain() || !p.destroy())) (void)impl_.release();
        throw;
    }
}
HipSerialGraph::~HipSerialGraph() {
    if (impl_ && (!impl_->drain() || !impl_->destroy())) (void)impl_.release();
}
void* HipSerialGraph::stream() const noexcept { return impl_->stream; }
std::uint32_t HipSerialGraph::execute_greedy(SerialSessionContext& session, std::uint32_t token,
    dist::lockstep::Execution& binding, std::size_t messages) {
    auto& p = *impl_;
    if (!messages || !binding.replay || binding.stream != p.stream || p.host_prefix())
        throw std::invalid_argument("split serial decode requires a whole device-input graph");
    dist::lockstep::ExecutionScope scope(binding);
    p.pair_messages = messages;
    try { (void)execute(session, token); }
    catch (...) { p.pair_messages = 0; binding.during_routed = {}; throw; }
    p.pair_messages = 0;
    return p.winner.token;
}
bool HipSerialGraph::failed() const noexcept { return impl_->failed; }
bool HipSerialGraph::drain() noexcept { return impl_->drain(); }
const GraphCapturePlan& HipSerialGraph::capture_plan() const noexcept { return impl_->capture; }
EagerExecutionResult HipSerialGraph::execute(SerialSessionContext& session, std::uint32_t token) {
    if (impl_->failed || impl_->pending) throw std::logic_error("whole graph is failed or retains a pending replay");
    const auto& resources = impl_->current();
    const auto eligibility = assess_compiled_serial_graph_replay(impl_->compiled, impl_->capture,
        impl_->graph_view(resources), impl_->scope.arguments, session.next_position);
    if (!eligibility.candidate_eligible) throw std::invalid_argument("whole graph replay preflight failed");
    class ReplayDispatcher final : public EagerExecutionDispatcher {
    public:
        ReplayDispatcher(Impl& impl, std::uint32_t token, std::uint64_t position) : p(impl), t(token), pos(position) {}
        void dispatch_kernel(const ExecutionDispatchContext& context) override { dispatch(context, true); }
        void dispatch_runtime_step(const ExecutionDispatchContext& context) override { dispatch(context, false); }
        void dispatch(const ExecutionDispatchContext& context, bool kernel_step) {
            if (context.execution_identity != p.compiled.execution_identity || index >= p.order.size() ||
                context.step_id != p.order[index]) throw std::logic_error("graph dispatch order differs from captured DAG");
            switch (serial_graph::replay_action(index, p.prefix)) {
            case serial_graph::ReplayAction::begin_prefix:
                p.begin_prefix(t, pos);
                eager.emplace(p.prefix_scope);
                [[fallthrough]];
            case serial_graph::ReplayAction::prefix:
                // The eager prefix: the incumbent eager launchers with host scalars, in the captured order.
                if ((p.routes[index] == serial_graph::StepRoute::eager) != kernel_step)
                    throw std::logic_error("graph prefix step kind differs from the captured route");
                if (kernel_step) p.prefix_dispatcher->dispatch_kernel(context);
                break;
            case serial_graph::ReplayAction::launch:
                eager.reset();
                p.replay(t, pos);
                break;
            case serial_graph::ReplayAction::none:
                break;
            }
            ++index;
        }
        Impl& p; std::uint32_t t; std::uint64_t pos; std::size_t index = 0;
        std::optional<HipLaunchScope> eager;
    } dispatcher(*impl_, token, session.next_position);
    try { return execute_serial_token(impl_->compiled, session, resources, token, dispatcher); }
    catch (...) { if (session.health == SerialSessionHealth::poisoned) impl_->failed = true; throw; }
}
void testing::fail_next_serial_graph_capture_after_fork() { capture_fault_after_fork.store(true); }
void testing::clear_serial_graph_capture_fault() { capture_fault_after_fork.store(false); }
// Used only by the explicit device-input catalog.
void register_hip_graph_position_launcher(ExecutionLauncherRegistry& registry) {
    registry.add_runtime_launcher(SerialOp::position_prepare,
        {"runtime.device_graph_position", graph_position_identity, &graph_position_prepare, nullptr});
}
} // namespace strix
