#include "core/hc_prefill_fold.hpp"
#include "strix/profile/decline.hpp"
#include "strix/hip_check.hpp"
#include "core/row_layout.hpp"
#include "moe_core/decode_schedule.hpp"
#include "moe_core/grouped_iu4_g64.hpp"
#include "strix/env_flags.hpp"
#include "strix/cohort_step_plan.hpp"
#include "strix/serve/cohort_passes.hpp"
#include "strix/pair/layer_pipeline.hpp"
#include "strix/qwen_prefill_pair.hpp"
#include "strix/qwen_prefill_pipe_dump.hpp"
#include "strix/dist/communicator.hpp"
#include "strix/dist/lockstep_execution_hip.hpp"
#include "strix/dist/lockstep_witness_hip.hpp"
#include "dist/lockstep_capture_hip.hpp"
#include "dist/lockstep_position_hip.hpp"
#include "strix/spec/block/window_tap.hpp"
#include <map>
#include <atomic>
#include "strix/qwen_prefill_pipeline.hpp"
#include "strix/qwen_allon.hpp"
#include "strix/batch_nested_prefill.hpp"
#include "strix/prompt_terminal_diagnostics.hpp"
#include "strix/spec/mtp/mtp_logits_dump.hpp"
#include "strix/spec/mtp/mtp_step_logits_digest.hpp"
#include "strix/hip_known_prefix_window.hpp"
#include "spec/mtp/hip/hip_mtp_window_graph.hpp"
#include "strix/hip_qwen_rotary_table.hpp"
#include "strix/hip_moe_q4k_a8_known_rows.hpp"
#include "strix/moe_rot_lut_prompt_plan.hpp"
#include "hip_hc_geometries.hpp"
#include "hip_prefill_pool.hpp"
#include "strix/device/hip_completion_wait.hpp"
#include "serve/prefill_scratch_arena.hpp"
#include "strix/dispatch_fuse.hpp"
#include "strix/qpf2k_defaults.hpp"
#include "strix/prefill_identity.hpp"
#include "strix/prefill_router_overlap.hpp"
#include "strix/moe/route_file.hpp"
#include "strix/spec/mtp/hip_mtp_target_window.hpp"
#include "strix/hip_ple_launcher.hpp"
#include "strix/levers.hpp"
#include "strix/numeric/bf16_bits.hpp"
#include "core/hip_screened_head.hpp"
#include "strix/serve/known_window_step_family.hpp"
#include "strix/serve/step_family_timer_device.hpp"
#if defined(STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME)
#include "strix/hip_moe_q4k_a8_known_rows.hpp"
#endif
#include "strix/q4k_a8_runtime.hpp"

#include "strix/deferred_moe_status.hpp"
#include "strix/hip_hyper_mix_launcher.hpp"
#include "strix/hip_gdn_launcher.hpp"
#include "strix/lane_chain_hyper_output.hpp"
#include "strix/hip_indexed_attention_launcher.hpp"
#include "strix/dispatch_resources.hpp"
#include "strix/hip_launch_context.hpp"
#include <functional>
#include "strix/core/hip_greedy_output.hpp"
#include "strix/hip_moe_route_launcher.hpp"
#include "strix/hip_setup_quiescence.hpp"
#include "strix/prepared_tensor_views.hpp"
#include "strix/known_window_cohort.hpp"
#include "strix/q6p_registry.hpp"
#include "strix/spec/mtp/hip_mtp_target_window.hpp"
#include "strix/session/cycle_pack.hpp"
#include "strix/host_phase_timing.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <tuple>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <cstdint>
#include <exception>
#include <deque>

#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// CMake route clients: strix-hip-decode-token (also HTTP serving and MTP
// cohorts through strix_serve), strix-hip-mtp-model-qualification,
// strix-hip-known-window-model-qualification,
// strix-hip-known-prompt-model-qualification, and
// strix-hip-serving-greedy-model-qualification. Keep startup defaults shared
// with any future runtime client that pulls this translation unit into its link.
#include "hip_qwen_prefill_pair_staging.hpp"

namespace {
const bool qpf2k_startup_policy = [] {
    static const auto defaults = strix::qpf2k::resolve_startup(strix::envcfg::lookup_unrecorded);
    static const strix::qpf2k::ResolvedLeversScope scope(defaults);
    // STRIX_QWEN_ALLON (include/strix/qwen_allon.hpp): fills the opt-in levers that are still unset. Unset = no effect.
    const auto get = [](const char* name) { return strix::envcfg::lookup_unrecorded(name); };
    if (strix::qwen_allon::mode(get) == strix::qwen_allon::Mode::invalid) {
        std::fprintf(stderr, "STRIX_QWEN_ALLON must be 0, 1, exact or fast\n");
        std::exit(2);
    }
    if (strix::qwen_allon::mode(get) != strix::qwen_allon::Mode::off) {
        const unsigned set = strix::qwen_allon::apply(get,
            [](const char* name, const char* value) { return ::setenv(name, value, 0) == 0; });
        std::fprintf(stderr, "qwen allon: mode=%s, %u lever variables set (explicit values win)\n",
            strix::qwen_allon::mode_name(strix::qwen_allon::mode(get)), set);
    }
    return true;
}();
} // namespace

namespace {
// STRIX_QRTX_STEP_DUMP=<file> (diagnostic, off by default): after every step of a tiled prefill block, append every row's
// read and write buffers to <file> (fixtures for the bit-identical CUDA prefill). Record, little-endian: u32 magic
// 0x31445351 (writes) or 0x31445352 (reads), u32 step id, u32 op, u32 layer (UINT32_MAX when none), u32 row, u32 buffer
// index, u32 rows, u32 kernel id length,
// u64 position, u64 bytes, the kernel id, then the bytes. Runs on the execution stream, so the copies follow the step's
// kernels; the host waits for each step's copies before writing. The values themselves are unchanged.
// R2-13: startup constants read once (were scanned per prefill block / window).
const char* qrtx_step_dump_path() {
    static const char* const path=::strix::levers::process_raw("STRIX_QRTX_STEP_DUMP");
    return path && *path ? path : nullptr;
}
const char* qwen_pf_layer_range_text() {
    static const char* const text=::strix::levers::process_raw("STRIX_QWEN_PF_LAYER_RANGE");
    return text;
}
strix::HipKnownPrefixWindow::PrefillStepObserver qrtx_step_dump_observer(strix::HipKnownPrefixWindow::PrefillStepObserver inner,
                                                                         std::uint32_t rows) {
    const char* path=qrtx_step_dump_path();
    if(!path) return inner;
    return [inner=std::move(inner),rows,path](std::size_t step,const std::function<strix::ExecutionDispatchContext(std::uint32_t)>& row) {
        if(inner) inner(step,row);
        static std::FILE* file=[path]{std::FILE* f=std::fopen(path,"ab");if(!f)throw std::runtime_error("STRIX_QRTX_STEP_DUMP cannot open");return f;}();
        static std::vector<std::uint8_t> host;
        const auto stream=strix::hip_execution_stream();
        for(std::uint32_t r=0;r<rows;++r) {
            const auto c=row(r);
            for(std::size_t k=0;k<c.reads.size()+c.writes.size();++k) {
                const bool is_read=k<c.reads.size();const std::size_t w=is_read?k:k-c.reads.size();
                const auto a=is_read?strix::resolve_dispatch_read(c,w):strix::resolve_dispatch_write(c,w);
                host.resize(static_cast<std::size_t>(a.bytes));
                if(a.bytes&&hipMemcpyAsync(host.data(),reinterpret_cast<const void*>(a.address),static_cast<std::size_t>(a.bytes),
                    hipMemcpyDeviceToHost,stream)!=hipSuccess) throw std::runtime_error("STRIX_QRTX_STEP_DUMP copy failed");
                if(hipStreamSynchronize(stream)!=hipSuccess) throw std::runtime_error("STRIX_QRTX_STEP_DUMP sync failed");
                const std::string_view id=c.kernel_id.value_or(std::string_view{});
                const std::uint32_t h[8]={is_read?0x31445352U:0x31445351U,c.step_id,static_cast<std::uint32_t>(c.op),c.layer.value_or(UINT32_MAX),r,
                    static_cast<std::uint32_t>(w),rows,static_cast<std::uint32_t>(id.size())};
                const std::uint64_t h2[2]={c.position,static_cast<std::uint64_t>(a.bytes)};
                if(std::fwrite(h,sizeof(h),1,file)!=1||std::fwrite(h2,sizeof(h2),1,file)!=1||
                   (id.size()&&std::fwrite(id.data(),1,id.size(),file)!=id.size())||
                   (a.bytes&&std::fwrite(host.data(),1,host.size(),file)!=host.size())) throw std::runtime_error("STRIX_QRTX_STEP_DUMP write failed");
            }
        }
        std::fflush(file);
    };
}
}  // namespace

namespace strix {
namespace {
struct ExecutionLease {
    bool& active;
    explicit ExecutionLease(bool& value):active(value){active=true;}
    ~ExecutionLease(){active=false;}
};

using strix::hip_check;
bool empty(const ExecutionMemoryBinding& binding) {
    return !binding.execution_identity && !binding.arena_base && !binding.arena_bytes &&
        !binding.allocation_generation;
}
bool same_layout(const SerialSessionStateLayout& a, const SerialSessionStateLayout& b) {
    if (a.layout_identity != b.layout_identity || a.context_tokens != b.context_tokens ||
        a.device_alignment != b.device_alignment || a.host_alignment != b.host_alignment ||
        a.device_total_bytes != b.device_total_bytes || a.host_total_bytes != b.host_total_bytes ||
        a.recurrent_storage != b.recurrent_storage ||
        a.allocations.size() != b.allocations.size()) return false;
    for (std::size_t i = 0; i < a.allocations.size(); ++i) {
        const auto& x = a.allocations[i]; const auto& y = b.allocations[i];
        if (x.component != y.component || x.state_flag != y.state_flag || x.storage != y.storage ||
            x.offset != y.offset || x.bytes != y.bytes || x.provisional != y.provisional) return false;
    }
    return true;
}
std::uint32_t u32(std::uint64_t value) {
    if (!value || value > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("known-window launcher shape exceeds uint32");
    return static_cast<std::uint32_t>(value);
}
ExecutionBindingRequest binding_request(const HipLauncherCatalogConfig& config) {
    ExecutionBindingRequest request;
    request.minimum_qualification = kernels::QualificationStatus::experimental;
    request.device_graph_inputs = config.enable_device_graph_inputs;
    request.moe_expansion = config.moe_expansion;
    request.prefetch_q8_lm_head = config.prefetch_q8_lm_head;
    request.wave8_q8_lm_head = config.wave8_q8_lm_head;
    request.wave8_q8_gdn_input = config.wave8_q8_gdn_input;
    request.wave8_q8_gdn_output = config.wave8_q8_gdn_output;
    request.wave8_q8_qsa_output = config.wave8_q8_qsa_output;
    request.parallel_moe_router = config.parallel_moe_router;
    request.staged_moe_router_logits = config.staged_moe_router_logits;
    request.ranked_moe_router_topk = config.ranked_moe_router_topk;
    request.wave_moe_router_topk = config.wave_moe_router_topk;
    request.prefetch_q8_qsa_input = config.prefetch_q8_qsa_input;
    request.qsa_input_prefetch_layers = config.qsa_input_prefetch_layers;
    request.q4k_a8g32_gate_up = config.q4k_a8g32_gate_up;
    request.batched_moe_activation = config.batched_moe_activation;
    request.grouped_exact_q51_down = config.grouped_exact_q51_down;
    request.q51_slot_parallel_down = config.q51_slot_parallel_down;
    request.a8_down_q51 = config.a8_down_q51;
    request.a8_down_q80 = config.a8_down_q80;
    request.q5k_a8g32_gate_up = config.q5k_a8g32_gate_up;
    request.dense_a8 = config.dense_a8;
    request.lane_chain_hyper_output = config.lane_chain_hyper_output;
    request.prefetch_hc_projection_next_tile = config.prefetch_hc_projection_next_tile;
    request.deferred_moe_status = config.deferred_moe_status;
    request.prefetch_q8_shared_expert = config.prefetch_q8_shared_expert;
    request.shared_expert_prefetch_layers = config.shared_expert_prefetch_layers;
    return request;
}
} // namespace

namespace {
__global__ __launch_bounds__(256) void screened_bf16_to_fp32_kernel(
    const std::uint16_t* __restrict__ src,
    float* __restrict__ dst, unsigned width) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < width; i += gridDim.x * blockDim.x)
        dst[i] = numeric::bf16_bits::bf16_to_float(src[i]);
}
} // namespace

struct HipKnownPrefixWindow::Impl {
    // Member order keeps all retained owners alive through destructor recovery.
    std::shared_ptr<const void> actual_owner;
    HipSetupQuiescenceGuard guard;
    CompiledKnownPrefixWindow window;
    std::optional<CompiledKnownPrefixPrefill> prefill;
    std::optional<CompiledSerialExecution> prefill_launcher_source;
    CompiledSerialExecution serial;
    ModelContract model;
    const bool serial_rows_required;
    const KnownWindowFolds allowed_folds;
    HipLauncherCatalogConfig config;
    ExecutionRuntimeResources resources;
    ExecutionMemoryBinding scratch;
    HipLaunchContext scope;
    RuntimeExecutionIdentities original_identities;
    SerialSessionStateLayout original_state_layout;
    std::unique_ptr<const PreparedTensorViews> metadata;
    std::vector<ExecutionRuntimeResources> row_resources;
    std::vector<std::unique_ptr<HipLauncherCatalog>> catalogs;
    std::vector<ExecutionLauncherRegistry> registries;
    std::vector<CompiledLaunchPlan> launch_plans;
    std::vector<const CompiledLaunchPlan*> launch_pointers;
    std::vector<std::uint64_t> position_readers;
    HipSharedExpertLauncherConfig shared_config, shared_fallback;
    HipGdnLauncherConfig gdn_config;
    HipIndexedAttentionLauncherConfig qsa_config, qsa_fallback;
    HipMoeExpertsLauncherConfig routed_config;
    HipHyperMixLauncherConfig hyper_config, hyper_fallback;
    HipLmHeadLauncherConfig head_config;
    ExecutionBufferAddress greedy_partials{};
    HipGreedyRowsReply* greedy_replies = nullptr;
    HipMoeRouteLauncherConfig route_config;
    HipElementwiseLauncherConfig elementwise_config;
    q51_known_rows::Workspace routed_workspace;
    q51_known_rows::Workspace prefill_routed_workspace; // all T rows of a prefill step (STRIX_PREFILL_FULL_MOE)
    MoeExactSerialScratch exact_serial{};
    // Partial-row CSR bindings, created at admission for each row count.
    std::map<std::uint32_t, q51_known_rows::Workspace> prefill_union_workspace;
    serve::PrefillScratchArena prefill_csr_arena;
    std::uint64_t prefill_csr_bytes = 0;
    bool lazy_prefill_csr = false;
    std::uint32_t prefill_union_rows = 0; // rows of the last full prefill union (0: T)
    std::map<std::uint32_t, q51_known_rows::Workspace> cohort_union_workspace; // wide cohort unions per row count (on first use)
    q51_known_rows::Summary pending_union_summary;
    std::uint32_t last_union_layer = 0;
    std::optional<HipKnownPrefixUnionObservation> last_union_observation;
    std::array<KnownWindowR2Entry, 3> r2_entries;
    std::vector<KnownWindowRowsEntry> rows_entries;
    std::vector<KnownWindowRowsEntry> prefill_entries;
    // Prefix acceptance: deferred GDN rows (control word in host-mapped coherent memory, so the
    // host publishes {n_keep, slot} without a copy) and per-row PLE snapshots.
    struct HipFree { void operator()(void* p) const noexcept { if (p) (void)hipFree(p); } };
    struct HipHostFree { void operator()(void* p) const noexcept { if (p) (void)hipHostFree(p); } };
    std::unique_ptr<core::hip_screened_head::ResidentScreen> screened_head;
    std::unique_ptr<void, HipFree> screened_fp32_scratch;
    unsigned screened_fp32_stride = 0;
    // Rows of any window size share the [2 slots][8 rows] layout, so owners of one
    // session may share this record (share_deferred): pending rows of one owner are
    // applied by the next window of any owner or by flush_deferred.
    struct DeferredGdn {
        std::unique_ptr<void, HipFree> retained;
        std::unique_ptr<void, HipHostFree> control;
        bool pending = false;
    };
    std::shared_ptr<DeferredGdn> gdn_deferred;
    HipGdnRowSpanConfig gdn_row_span_config;
    std::vector<ExecutionDispatchContext> gdn_commit_rows; // one row context per GDN layer (stable plan views)
    std::deque<ExecutionRuntimeResources> gdn_commit_resources; // owned copies: the window's are call-local
    std::unique_ptr<HipPleKnownWindow> ple_window;
    std::vector<const void*> preflight_memo, static_preflight_memo;
    std::vector<std::pair<const void*, std::array<std::uint64_t, 2>>> recipe_memo;
    std::vector<std::array<std::uintptr_t, 2>> preflight_slots;
    KnownWindowRowsBindingCache rows_binding_cache;
    KnownWindowRunCache run_cache; // one idle State per owner, including each cohort member
    ArenaLookupIndex arena_index; // the immutable compiled window's arena views
    // Verify windows run each layer's shared expert on a second stream next to the routed experts (see
    // detach_shared). The shared expert reads only the MoE input and writes only its output,
    // which the MoE combine reads; the owner's stream waits for it there. Its workspace is owned here,
    // since the arena may give the step's workspace to the routed kernels that now run alongside it.
    struct SharedDetach {
        hipStream_t side = nullptr;
        // Two event sets used by alternate windows: re-recording an event whose cross-stream wait of the
        // previous window may still be queued can block the host.
        std::vector<hipEvent_t> forked, joined;
        // STRIX_QPF2K_ROUTER_OVERLAP: fork / join events of a router enqueued on the side stream, used in turn (an
        // event is recorded again only two blocks of layers later).
        std::vector<hipEvent_t> route_forked, route_joined;
        std::vector<unsigned char> pending;
        std::uint32_t parity = 0;
        void* workspace = nullptr;
        std::uint64_t workspace_bytes = 0;
        // Tiled prefill (STRIX_QPF2K_SCHED bit 1): compact workspace rows of a detached T-row shared-expert step.
        void* prefill_workspace = nullptr;
        std::uint64_t prefill_workspace_bytes = 0;
        ~SharedDetach() {
            if (side) (void)hipStreamSynchronize(side);
            for (auto e : forked) if (e) (void)hipEventDestroy(e);
            for (auto e : joined) if (e) (void)hipEventDestroy(e);
            for (auto e : route_forked) if (e) (void)hipEventDestroy(e);
            for (auto e : route_joined) if (e) (void)hipEventDestroy(e);
            if (workspace) (void)hipFree(workspace);
            if (prefill_workspace) (void)hipFree(prefill_workspace);
            if (side) (void)hipStreamDestroy(side);
        }
    };
    std::unique_ptr<SharedDetach> shared_detach;
    DeferredMoeFirstError completion_status{};
    HipKnownPrefixWindow::PrefillServicePoint prefill_service;
    bool failed = false;
    std::uint32_t active_rows = 0; // execute_mtp_captured: rows in the expert union (0 = every row)
    HipKnownPrefixWindow::PrefillStepObserver prefill_observer,window_observer;
    std::function<bool(std::size_t)> prefill_observes;  // empty: the prefill observer reads every step
    // Set while a cohort executes this owner's window: its routed union ran on the cohort primary.
    bool cohort_member = false;

    Impl(CompiledKnownPrefixWindow source, CompiledSerialExecution serial_source,
        ModelContract model_source, HipLauncherCatalogConfig config_source,
        const ExecutionRuntimeResources& serial_resources, ExecutionMemoryBinding memory,
        HipLaunchContext native_scope, std::shared_ptr<const void> owner,
        q51_known_rows::Workspace union_workspace,std::optional<CompiledKnownPrefixPrefill> tiled = std::nullopt)
        : actual_owner(std::move(owner)), window(std::move(source)), serial(std::move(serial_source)),
          model(std::move(model_source)),
          serial_rows_required(!tiled && model.rotary_identity().descriptor().mode()==RotaryMode::yarn),
          allowed_folds(known_window_folds_for_route(serial_rows_required,{true,true,true})),
          config(std::move(config_source)), resources(serial_resources),
          scratch(memory), scope(native_scope), routed_workspace(std::move(union_workspace)) {
        if (serial.moe_expansion != config.moe_expansion ||
            window.geometry != KnownWindowGeometry::of(model, serial.moe_expansion))
            throw std::invalid_argument("known-window target geometry or MoE expansion differs from its catalog");
        require_qwen_rotary_device_payload(model.rotary_identity(),model.qwen_rotary_table.get());
        if(model.qwen_rotary_table) validate_qwen_rotary_reader(*model.qwen_rotary_table,scope.stream);
        scope.gsq_model = resources.model_manifest && qpf2k::has_gsq_gate(*resources.model_manifest);
        const qpf2k::ModelScope defaults_scope(scope.gsq_model);
        prefill=std::move(tiled);
        resources.qsa_pool_speculative=resources.qsa_committed_pool && !prefill;
        if (!actual_owner) throw std::invalid_argument("known-window native owner requires retained actual owners");
        if (const auto error = model.validate(); !error.empty()) throw std::invalid_argument(error);
        if (config.gdn_recurrent_storage != GdnRecurrentStorage::key_value ||
            (resources.session_state_layout && resources.session_state_layout->recurrent_storage != GdnRecurrentStorage::key_value))
            throw std::invalid_argument("known-window native owner requires key-value recurrent storage");
        if (serial.device_graph_inputs || config.enable_device_graph_inputs || serial.logical_rows != 1U ||
            serial.request_concurrency != 1U || config.activation != HipActivationStorage::bf16)
            throw std::invalid_argument("known-window native owner supports eager BF16 C1 plans only");
        validate_compiled_known_prefix_window(window, serial);
        if(serial_rows_required && !known_window_policy_selection_admitted(window,false,scope.gsq_model,{}))
            throw std::invalid_argument("YaRN verify window has no serial-row implementation; refused during setup");
        if(prefill) {
            validate_compiled_known_prefix_prefill(*prefill,serial);
            if(prefill->tile8.window_execution_identity!=window.window_execution_identity||
                prefill->tile8.window_kernel_plan_identity!=window.window_kernel_plan_identity)
                throw std::invalid_argument("known prefill owner selection tile differs");
            prefill_launcher_source=serial;
            prefill_launcher_source->execution_identity=prefill->prefill_execution_identity;
            // Launcher construction admits the complete R1 head against the one capable row.
            // Live contexts still resolve every non-head row against its own view.
            prefill_launcher_source->arena=prefill->terminal_logits_arena?prefill->arena.row_view.back():prefill->arena.row_view[0];
            prefill_launcher_source->whole_plan_graph_safe=false;
        }
        if (!resources.model_manifest || !resources.tensor_access)
            throw std::invalid_argument("known-window native owner requires manifest and tensor access resources");
        validate_known_prefix_window_formats(window, serial, *resources.model_manifest, *resources.tensor_access);
        kernels::KernelRegistry admitted;
        register_complete_hip_kernel_catalog(model, binding_request(config), config, admitted);
        for (const auto& binding : serial.bindings.bindings)
            if (!binding.host_or_runtime_step && (!binding.kernel_id || !admitted.find(*binding.kernel_id)))
                throw std::invalid_argument("known-window serial kernel is not in the configured native catalog");
        original_identities = build_runtime_execution_identities(serial.execution_identity, serial.arena, resources);
        original_state_layout = *resources.session_state_layout;
        metadata = std::make_unique<const PreparedTensorViews>(serial.execution_identity, serial.execution,
            *resources.model_manifest, *resources.model_weights, *resources.tensor_access, actual_owner);
        validate_execution_memory_binding(execution_identity(), physical_arena(), scratch);
        validate_scope();
        if (prefill) {
            // The caller constructs the largest compiled T owner before tails. The
            // device arena identifies the owner; never reserve on an unrelated device.
            hipPointerAttribute_t attributes{};
            hip_check(hipPointerGetAttributes(&attributes, reinterpret_cast<const void*>(scratch.arena_base)),
                "query prefill arena device");
            if (attributes.device != hip_prefill_device())
                throw std::invalid_argument("prefill setup requires the window's owning device");
#if defined(STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME)
            if (strix::q4k_a8_runtime_enabled()) moe_q4k_a8::known_rows::reserve_prefill_pools(prefill->logical_rows);
#endif
            // The Q8_0 injection expansion is taken by a prompt-only WMMA HC geometry alone (hc_prompt_wmma_rows).
            // The up-weight copy is taken by the FP16 WMMA HC output forms (the same condition that hands them to the
            // launcher below), so EXACT owners reserve nothing for it.
            const bool hc_prompt_wmma = hc_geometries::prompt_wmma(model.hidden_size, model.hc_count, model.hc_lowrank);
            reserve_hyper_mix_prefill_pools(prefill->logical_rows,
                hc_geometries::prompt_only_wmma(model.hidden_size, model.hc_count, model.hc_lowrank),
                hc_prompt_wmma && ((config.fast_prefill_components & kFastPrefillHc) != 0U || capability_f16(kFastPrefillCapHc)));
            reserve_indexed_attention_prefill_pools(prefill->logical_rows,
                original_state_layout.context_tokens, u32(model.indexer_compress_ratio), prefill->qsa_score_ring_workspace_bytes != 0U);
        }
        const auto launcher_rows=prefill?1U:window.logical_rows;
        row_resources.resize(launcher_rows);
        catalogs.resize(launcher_rows);
        registries.resize(launcher_rows);
        launch_plans.resize(launcher_rows);
        launch_pointers.reserve(launcher_rows);
        for (std::size_t row = 0; row < launcher_rows; ++row) {
            const auto& row_source=prefill?*prefill_launcher_source:window.row_plan[row];
            row_resources[row] = resources;
            row_resources[row].scratch = &scratch;
            catalogs[row] = std::make_unique<HipLauncherCatalog>(model, config);
            catalogs[row]->register_for_compiled_execution(row_source, registries[row], &row_resources[row]);
            if (catalogs[row]->audit(row_source, registries[row]).missing_steps)
                throw std::invalid_argument("known-window native row catalog coverage is incomplete");
            launch_plans[row] = HipLauncherCatalog::compile_resident_step(row_source, registries[row]);
            for (const auto& launcher : launch_plans[row].steps)
                if (!launcher.preflight)
                    throw std::invalid_argument("known-window native row contains a launcher without deep preflight");
            launch_pointers.push_back(&launch_plans[row]);
            const auto readers = catalogs[row]->known_window_position_readers(row_source, registries[row]);
            position_readers.insert(position_readers.end(), readers.begin(), readers.end());
        }
        std::sort(position_readers.begin(), position_readers.end());
        position_readers.erase(std::unique(position_readers.begin(), position_readers.end()), position_readers.end());
        if(!prefill) {
            std::vector<const ExecutionArenaPlan*> plans{&window.arena.physical};
            for(const auto& row:window.row_plan) plans.push_back(&row.arena);
            for(const auto& view:window.arena.row_view) plans.push_back(&view);
            arena_index=ArenaLookupIndex(plans);
        } else {
            // STRIX_PREFILL_PIPE bit 128: one persistent index for every row view of the T arena.
            const char* v=::strix::qpf2k::raw("STRIX_PREFILL_PIPE");
            if(!qpf2k::suppressed(qpf2k::Item::pipe)&&v&&(std::strtoul(v,nullptr,0)&128UL)!=0UL) arena_index=ArenaLookupIndex::uniform_views(prefill->arena.row_view);
        }
        setup_r2();
        setup_rows();
        setup_routed_union();
        if(prefill) setup_prefill_entries();
        setup_hyper_rows();
        setup_deferred();
        setup_head_rows();
        setup_router_elementwise_rows();
        // Setup only: no execution callback clears or reads this record before
        // all deep admission. Exclusive status ownership preserves zero across
        // successful calls; any exception disables the owner permanently.
        if (config.deferred_moe_status) guard.run([&] {
            hip_check(hipMemcpy(&completion_status, reinterpret_cast<const void*>(scope.deferred_moe_status.arena_base),
                sizeof(completion_status), hipMemcpyDeviceToHost), "read initial known-window deferred status");
            check_deferred_moe_status(completion_status);
        });
    }
    ~Impl() {
        guard.recover_or_fail_stop();
        // A deferred block nobody completed (no current caller leaves one): still check it; a failed check fail-stops
        // (its results were already committed to the session).
        if (deferred_pending >= 0 && !failed) {
            try { finish_deferred_completion(); }
            catch (const std::exception& e) { std::fprintf(stderr, "known prefill abandoned deferred block failed its check: %s\n", e.what()); std::terminate(); }
        } else if (deferred_pending >= 0) (void)hipEventSynchronize(deferred_events[static_cast<unsigned>(deferred_pending)]);
        for (auto e : deferred_events) if (e) (void)hipEventDestroy(e);
        if (deferred_slots) (void)hipHostFree(deferred_slots);
        if (wide_union_host) (void)hipHostFree(wide_union_host);
    }
    bool full_prefill_union() const noexcept { return prefill_csr_bytes != 0U; }

    void prepare_prefill_union() {
        if (!full_prefill_union() || prefill_routed_workspace.owner) return;
        std::shared_ptr<void> owner;
        guard.run([&] { owner = prefill_csr_arena.reserve(scope.stream, prefill_csr_bytes); });
        const auto base = reinterpret_cast<std::uintptr_t>(owner.get());
        if (base % 256U) throw std::runtime_error("known prefill routed CSR allocation is not 256-byte aligned");
        status_disjoint(base, prefill_csr_bytes);
        const auto full = prefill_csr_arena.view(routed_workspace.memory.allocation_generation,
            prefill->logical_rows, prefill->logical_rows, prefill_csr_bytes);
        prefill_routed_workspace = {{execution_identity(), full.base, full.bytes, full.generation}, std::move(owner)};
    }
    // The CSR workspace of a wide cohort union of 9..128 rows enqueued on this owner's stream.
    const q51_known_rows::Workspace& cohort_union(std::uint32_t rows) {
        auto& slot = cohort_union_workspace[rows];
        if (slot.owner) return slot;
        const auto bytes = q51_known_rows::required_scratch_bytes(rows, routed_config.expert_count, routed_config.top_k);
        void* memory = nullptr;
        guard.run([&] { hip_check(hipMalloc(&memory, bytes), "allocate known-window cohort routed CSR"); });
        std::shared_ptr<void> owner(memory, [](void* p) { if (p) (void)hipFree(p); });
        const auto base = reinterpret_cast<std::uintptr_t>(memory);
        if (base % 256U) throw std::runtime_error("known-window cohort routed CSR allocation is not 256-byte aligned");
        status_disjoint(base, bytes);
        slot = {{execution_identity(), base, bytes, routed_workspace.memory.allocation_generation ^ (static_cast<std::uint64_t>(rows) << 56U)}, owner};
        return slot;
    }
    const q51_known_rows::Workspace& prefill_union(std::uint32_t rows) {
        if (!prefill_routed_workspace.owner)
            throw std::logic_error("known prefill CSR used before reservation");
        if (rows == prefill->logical_rows) return prefill_routed_workspace;
        if (!rows || rows % 8U || rows > prefill->logical_rows)
            throw std::invalid_argument("known prefill union rows must be a multiple of 8 within T");
        auto& slot = prefill_union_workspace[rows];
        if (slot.owner) return slot;
        const auto bytes = q51_known_rows::prefill_scratch_bytes(rows, routed_config.expert_count, routed_config.top_k);
        if (lazy_prefill_csr) {
            // Deferred summary copies precede the next block on scope.stream.
            // The view shares the slab but keeps the identity of an eager slot of these rows.
            const auto view = prefill_csr_arena.view(routed_workspace.memory.allocation_generation,
                rows, prefill->logical_rows, bytes);
            slot = {{execution_identity(), view.base, view.bytes, view.generation}, prefill_routed_workspace.owner};
            return slot;
        }
        void* memory = nullptr;
        guard.run([&] { hip_check(hipMalloc(&memory, bytes), "allocate known prefill segmented routed CSR"); });
        std::shared_ptr<void> owner(memory, [](void* p) { if (p) (void)hipFree(p); });
        const auto base = reinterpret_cast<std::uintptr_t>(memory);
        if (base % 256U) throw std::runtime_error("known prefill segmented routed CSR allocation is not 256-byte aligned");
        status_disjoint(base, bytes);
        slot = {{execution_identity(), base, bytes, serve::prefill_csr_generation(
            routed_workspace.memory.allocation_generation, rows, prefill->logical_rows)}, owner};
        return slot;
    }
    std::uint64_t execution_identity() const noexcept {return prefill?prefill->prefill_execution_identity:window.window_execution_identity;}
    const ExecutionArenaPlan& physical_arena() const noexcept {return prefill?prefill->arena.physical:window.arena.physical;}
    std::uint32_t logical_rows() const noexcept {return prefill?prefill->logical_rows:window.logical_rows;}

    void status_disjoint(std::uintptr_t address, std::uint64_t bytes) const {
        if (!bytes) return;
        if (!address || bytes > std::numeric_limits<std::uintptr_t>::max() - address)
            throw std::invalid_argument("known-window deferred alias owner range is invalid");
        const auto& status = scope.deferred_moe_status;
        if (status.arena_base < address + bytes && address < status.arena_base + status.arena_bytes)
            throw std::invalid_argument("known-window deferred status aliases a retained resource");
    }
    void validate_scope() const {
        guard.require_original();
        if (scope.graph_capture || !scope.stream || scope.stream == hipStreamLegacy ||
            scope.stream == hipStreamPerThread || scope.arguments != GraphDynamicArguments{} ||
            !empty(scope.status) || !empty(scope.ngram_input) || !empty(scope.ngram_output) ||
            scope.context_tokens || scope.vocabulary_size)
            throw std::invalid_argument("known-window native owner requires empty graph bindings and one eager owned stream");
        hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
        hip_check(hipStreamIsCapturing(scope.stream, &capture), "query known-window native capture");
        if (capture != hipStreamCaptureStatusNone)
            throw std::invalid_argument("known-window native stream is being captured");
        const auto& status = scope.deferred_moe_status;
        if (!config.deferred_moe_status) {
            if (!empty(status)) throw std::invalid_argument("known-window deferred configuration/scope parity differs");
            return;
        }
        if (status.execution_identity != execution_identity() || !status.arena_base ||
            status.arena_base % alignof(std::uint64_t) || status.arena_bytes != sizeof(DeferredMoeFirstError) ||
            !status.allocation_generation || status.arena_bytes > std::numeric_limits<std::uintptr_t>::max() - status.arena_base)
            throw std::invalid_argument("known-window deferred status has stale identity, generation or extent");
        status_disjoint(scratch.arena_base, scratch.arena_bytes);
        status_disjoint(resources.scratch->arena_base, resources.scratch->arena_bytes);
        status_disjoint(resources.session_state_memory->device_base, resources.session_state_memory->device_bytes);
        status_disjoint(resources.session_state_memory->host_base, resources.session_state_memory->host_bytes);
        for (const auto& tensor : resources.model_weights->tensors)
            if (tensor.storage != RuntimeTensorStorage::remote) status_disjoint(tensor.address, tensor.bytes);
    }
    void validate_metadata() const {
        guard.require_original();
        metadata->validate_source_metadata(*resources.model_manifest, *resources.model_weights, *resources.tensor_access);
        const auto current = build_runtime_execution_identities(serial.execution_identity, serial.arena, resources);
        if (current.compatibility_identity != original_identities.compatibility_identity ||
            current.binding_identity != original_identities.binding_identity ||
            !same_layout(original_state_layout, *resources.session_state_layout))
            throw std::invalid_argument("known-window retained runtime bindings or state layout changed");
        validate_scope();
    }
    // STRIX_SHARED_DETACH=0: the shared expert stays on the owner's stream between router and routed experts.
    static bool shared_detach_enabled() {
        static const bool on = strix::envcfg::flag("STRIX_SHARED_DETACH", true);
        return on;
    }
    SharedDetach& detach_state() {
        if (shared_detach) return *shared_detach;
        auto d = std::make_unique<SharedDetach>();
        const auto layers = static_cast<std::size_t>(model.hidden_layers);
        d->forked.assign(2U * layers, nullptr); d->joined.assign(2U * layers, nullptr); d->pending.assign(layers, 0U);
        if (prefill && router_overlap_enabled()) { d->route_forked.assign(2U * layers, nullptr); d->route_joined.assign(2U * layers, nullptr); }
        // STRIX_QPF2K_SCHED bit 32 (tiled prefill owners only): the side stream at the lowest priority, so the detached
        // shared expert fills what the routed kernels leave instead of competing with them (same kernels and bits).
        // STRIX_QPF2K_SIDE_CUS=N (tiled prefill owners, 1 <= N < CU count): the side stream's queue may only use the last N
        // compute units, so the detached shared expert does not take the whole device from the routed kernels beside it
        // (placement only: same kernels, launches and bits).
        const unsigned side_cus = [] { const char* e = ::strix::levers::raw("STRIX_QPF2K_SIDE_CUS"); return e ? static_cast<unsigned>(std::strtoul(e, nullptr, 0)) : 0U; }();
        int cus = 0, device = 0;
        if (prefill && side_cus) {
            hip_check(hipGetDevice(&device), "known prefill device");
            hip_check(hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, device), "known prefill CU count");
        }
        if (prefill && side_cus && side_cus < static_cast<unsigned>(cus)) {
            std::vector<std::uint32_t> mask((static_cast<unsigned>(cus) + 31U) / 32U, 0U);
            for (unsigned cu = static_cast<unsigned>(cus) - side_cus; cu < static_cast<unsigned>(cus); ++cu) mask[cu / 32U] |= 1U << (cu % 32U);
            hip_check(hipExtStreamCreateWithCUMask(&d->side, static_cast<std::uint32_t>(mask.size()), mask.data()), "create known prefill CU-masked shared stream");
            std::fprintf(stderr, "qpf2k sched side stream CU mask: last %u of %d CUs\n", side_cus, cus);
        } else
        if (prefill && (prefill_schedule() & 32U)) {
            int least = 0, greatest = 0;
            hip_check(hipDeviceGetStreamPriorityRange(&least, &greatest), "known prefill stream priority range");
            hip_check(hipStreamCreateWithPriority(&d->side, hipStreamNonBlocking, least), "create known prefill low-priority shared stream");
        } else
        hip_check(hipStreamCreateWithFlags(&d->side, hipStreamNonBlocking), "create known-window shared stream");
        for (auto* list : {&d->forked, &d->joined, &d->route_forked, &d->route_joined})
            // Both streams are on this device: no system-scope fence (an L2 writeback per event otherwise).
            for (auto& e : *list) hip_check(hipEventCreateWithFlags(&e, hipEventDisableTiming | hipEventDisableSystemFence),
                "create known-window shared event");
        // Rows keep the arena's row stride (one row view apart), so this covers eight rows of any window.
        d->workspace_bytes = 8ULL << 20U;
        hip_check(hipMalloc(&d->workspace, d->workspace_bytes), "allocate known-window shared workspace");
        shared_detach = std::move(d);
        return *shared_detach;
    }
    bool detachable_shared(std::size_t i) const {
        const auto variant = window.r2_variant[i];
        return serial.execution.steps[i].op == SerialOp::shared_expert &&
            (variant == KnownWindowR2Variant::shared_q8_virtual256_r2_v1 ||
             variant == KnownWindowR2Variant::shared_q8_virtual256_r4_v1 || variant == KnownWindowR2Variant::shared_q8_virtual256_r8_v1);
    }
    // Before step i of a launched verify window. A shared-expert rows step is enqueued on the side stream
    // after everything queued so far on the owner's stream (the router included: forking before the router
    // also overlapped it but measured slower, the staged router needs the bandwidth itself), and the
    // layer's MoE combine waits for it. Returns true for the step this enqueued in place of the loop.
    bool detach_shared(std::size_t i, const std::vector<std::vector<ExecutionDispatchContext>>& contexts) {
        const auto& step = serial.execution.steps[i];
        if (!step.layer || *step.layer >= model.hidden_layers) return false;
        const auto layer = *step.layer;
        if (detachable_shared(i)) {
            auto& d = detach_state();
            if (d.pending[layer]) throw std::logic_error("known-window shared expert detached twice before its combine");
            const auto& rows = contexts[i];
            const auto e = layer + d.parity * d.pending.size();
            hip_check(hipEventRecord(d.forked[e], scope.stream), "record known-window shared fork");
            hip_check(hipStreamWaitEvent(d.side, d.forked[e], 0), "order known-window shared stream");
            shared_expert_known_window_rows_launch_detached(rows, shared_for(rows), d.side,
                reinterpret_cast<std::uintptr_t>(d.workspace), d.workspace_bytes);
            hip_check(hipEventRecord(d.joined[e], d.side), "record known-window shared join");
            d.pending[layer] = 1U;
            return true;
        }
        if (step.op == SerialOp::moe_combine) join_shared(layer);
        return false;
    }
    // STRIX_QPF2K_SCHED (bit mask, default 0; tiled prefill only): bit 1 = each layer's full-T shared-expert step runs on
    // the side stream next to the routed experts (forked after the router, like detach_shared for verify windows),
    // with its workspace rows in an owner-held compact buffer; the MoE combine waits for it. Same kernels, launches
    // and per-row arithmetic; only the stream and the workspace address differ.
    unsigned prefill_schedule() const {
        static const unsigned v = [] { const char* e = ::strix::qpf2k::raw("STRIX_QPF2K_SCHED"); return e ? static_cast<unsigned>(std::strtoul(e, nullptr, 0)) : 0U; }();
        return qpf2k::suppressed(qpf2k::Item::sched, scope.gsq_model) ? 0U : v;
    }
    bool prefill_schedule_step(std::size_t i, std::span<const ExecutionDispatchContext> rows) {
        const auto& step = serial.execution.steps[i];
        if (prefill_join_due) throw std::logic_error("known prefill detached step was not observed before the next step");
        settle_late_shared();
        // Router overlap: only the outstanding router's own shared-expert step, proven independent of it, is enqueued
        // beside it; every other step waits for the router first (strix/prefill_router_overlap.hpp).
        if (route_ledger.pending()) {
            namespace ro = prefill_router_overlap;
            const bool shared = step.op == SerialOp::shared_expert && !rows.empty();
            bool beside = false;
            // A shared step the observer reads keeps the serial order too (its copies follow it on the owner's stream).
            if (shared && step.layer && *step.layer == route_ledger.layer() && !(prefill_schedule() & 65U) &&
                !route_step_observed(i) &&
                rows.front().reads_state == PersistentState::none && rows.front().writes_state == PersistentState::none) {
                step_extents(rows, shared_extents);
                beside = ro::independent(route_extents, shared_extents);
            }
            if (route_ledger.before_step(step.layer, shared, beside) == ro::Action::join) join_route();
        }
        if (!prefill || !step.layer || *step.layer >= model.hidden_layers) return false;
        const auto layer = *step.layer;
        // Bit 64 (late fork): the shared step only records its rows here; the layer's routed step enqueues it at its
        // stage hook (see late_fork_enabled). A step observer reads the shared step's output right after it: bit-1 fork then.
        const bool late = late_fork_enabled() && !prefill_observed;
        // Detached with bit 1 or bit 64; late only with bit 64 and no step observer.
        if ((prefill_schedule() & 65U) && !rows.empty() && step.op == SerialOp::shared_expert &&
            prefill->tile8.r2_variant[i] == KnownWindowR2Variant::shared_q8_virtual256_r8_v1) {
            auto& d = detach_state();
            if (d.pending[layer]) throw std::logic_error("known prefill shared expert detached twice before its combine");
            const auto row_bytes = resolve_dispatch_temporary(rows[0], 0).bytes;
            const auto stride = core::physical_row_stride((row_bytes + 255U) / 256U * 256U, rows.size(), 256U);
            if (!row_bytes || stride > UINT64_MAX / rows.size()) throw std::invalid_argument("known prefill shared workspace rows overflow");
            const auto need = stride * rows.size();
            if (d.prefill_workspace_bytes < need) {
                // Once per owner (T rows): nothing of this owner is outstanding on the side stream between blocks.
                hip_check(hipStreamSynchronize(d.side), "drain known prefill shared stream");
                if (d.prefill_workspace) hip_check(hipFree(d.prefill_workspace), "free known prefill shared workspace");
                d.prefill_workspace = nullptr; d.prefill_workspace_bytes = 0;
                hip_check(hipMalloc(&d.prefill_workspace, need), "allocate known prefill shared workspace");
                d.prefill_workspace_bytes = need;
            }
            const auto e = layer + d.parity * d.pending.size();
            if (late) {
                if (late_shared_due) throw std::logic_error("known prefill late shared expert recorded twice");
                late_shared_rows.assign(rows.begin(), rows.end());
                late_shared_event = e;
                late_shared_layer = layer;
                late_shared_due = true;
                d.pending[layer] = 1U;
                ++prefill_detached_shared;
                return true;
            }
            hip_check(hipEventRecord(d.forked[e], scope.stream), "record known prefill shared fork");
            hip_check(hipStreamWaitEvent(d.side, d.forked[e], 0), "order known prefill shared stream");
            shared_expert_known_prefill_rows_launch_detached(rows, shared_for_prefill(rows), d.side,
                reinterpret_cast<std::uintptr_t>(d.prefill_workspace), d.prefill_workspace_bytes);
            // With a step observer the join is recorded after the observer's copies of this step (enqueued on the
            // side stream, see the after_step wrapper); without one, here.
            if (prefill_observed) prefill_join_due = e + 1U;
            else hip_check(hipEventRecord(d.joined[e], d.side), "record known prefill shared join");
            d.pending[layer] = 1U;
            ++prefill_detached_shared;
            return true;
        }
        if (late_shared_due) {
#if defined(STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME)
            // The layer's routed step: its enqueue forks the shared expert after the chosen stage (stage 3 at the latest).
            if (strix::q4k_a8_runtime_enabled() && step.op == SerialOp::moe_experts && layer == late_shared_layer) {
                moe_q4k_a8::known_rows::set_prefill_stage_hook(&Impl::late_shared_hook, this, late_fork_stage());
                late_shared_due = false;
                late_shared_pending = true;
                return false;
            }
#endif
            // Any other step first (or no stage hook in this build): fork here, before it.
            launch_late_shared(scope.stream);
            ++prefill_late_fallback;
        }
        // Every step after the fork other than the routed experts (the MoE combine first) runs after the shared expert.
        if (step.op != SerialOp::moe_experts) join_all_shared();
        if (step.op == SerialOp::moe_route && !rows.empty() &&
            prefill->tile8.r2_variant[i] == KnownWindowR2Variant::moe_route_rows_v1)
            return fork_route(i, layer, rows);
        return false;
    }
    // STRIX_QPF2K_ROUTER_OVERLAP=1 (default 0; tiled prefill only, EXACT schedule): a layer's full-row router step is
    // enqueued on the side stream and its shared-expert step on the owner's stream, so both run at once; the routed
    // experts wait for the router. The router's kernels, launch arguments and buffers are the serial ones (only
    // hip_execution_stream() differs during its launch), so routes and logits are the serial bytes. Admission, the
    // buffer independence proof and the join order are host policy (strix/prefill_router_overlap.hpp); a step that
    // is not admitted or not proven independent runs in the serial order. With STRIX_QPF2K_SCHED bits 1 / 64 the
    // shared expert is itself detached after the router's join (no overlap with the router).
    // Admission is per step: the block's step observer keeps the serial order only for a step it reads (the MTP tap
    // observer of the default route names the tap step alone; a step dump reads every step), and a handoff slot only
    // once a router published into it (tiled prefill rows carry none; the prefill router writes routes only, which
    // the check after its launch enforces).
    static bool router_overlap_enabled() {
        static const bool on = ::strix::qpf2k::flag("STRIX_QPF2K_ROUTER_OVERLAP", false, strix::EnvFlagMatch::exact);
        return on && !qpf2k::baseline;
    }
    // The strided families of every buffer use of a full-row step: rows r of tile 0, tile 1 and the last tile (the
    // step's launcher admits every 8-row tile one stride apart or throws). A use that is not one ascending stride
    // apart is recorded invalid, which independent() reports as a dependency.
    static void step_extents(std::span<const ExecutionDispatchContext> rows, prefill_router_overlap::StepExtents& out) {
        namespace ro = prefill_router_overlap;
        out.clear();
        if (rows.size() < 16U || rows.size() % 8U) return;
        const std::uint64_t tiles = rows.size() / 8U;
        const auto family = [&](ExecutionBufferAddress (*resolve)(const ExecutionDispatchContext&, std::size_t), std::size_t uses,
            std::vector<ro::Comb>& list) {
            for (std::size_t k = 0; k < uses; ++k)
                for (std::size_t r = 0; r < 8U; ++r) {
                    const auto a = resolve(rows[r], k), b = resolve(rows[8U + r], k), c = resolve(rows[rows.size() - 8U + r], k);
                    if (!a.bytes && !b.bytes && !c.bytes) continue;
                    list.push_back(a.bytes == b.bytes && a.bytes == c.bytes
                        ? ro::tile_comb(a.address, b.address, c.address, a.bytes, tiles) : ro::Comb{});
                }
        };
        family(&resolve_dispatch_read, rows.front().reads.size(), out.reads);
        family(&resolve_dispatch_write, rows.front().writes.size(), out.writes);
        family(&resolve_dispatch_temporary, rows.front().temporaries.size(), out.writes);
    }
    // The block's step observer reads step i's output (prefill_router_overlap::step_observed).
    bool route_step_observed(std::size_t i) const {
        return prefill_router_overlap::step_observed(prefill_observed, static_cast<bool>(route_observes),
            route_observes && route_observes(i));
    }
    static bool route_handoff_live(std::span<const ExecutionDispatchContext> rows) {
        for (const auto& row : rows)
            if (prefill_router_overlap::live_handoff(row.shared_gate, row.route_validation)) return true;
        return false;
    }
    bool fork_route(std::size_t i, std::uint32_t layer, std::span<const ExecutionDispatchContext> rows) {
        namespace ro = prefill_router_overlap;
        if (!router_overlap_enabled()) return false;
        const auto& head = rows.front();
        const auto* saved = active_hip_launch_context;
        const auto decline = ro::admit({true, route_step_observed(i) || !saved, strix::moe::RouteTap::instance().active(),
            route_handoff_live(rows),
            head.reads_state != PersistentState::none || head.writes_state != PersistentState::none, rows.size()});
        if (decline != ro::Decline::none) { ++route_declined; ++route_decline_reason[static_cast<std::size_t>(decline)]; return false; }
        step_extents(rows, route_extents);
        auto& d = detach_state();
        const auto e = route_event_next;
        route_event_next = (e + 1U) % d.route_forked.size();
        hip_check(hipEventRecord(d.route_forked[e], scope.stream), "record known prefill router fork");
        hip_check(hipStreamWaitEvent(d.side, d.route_forked[e], 0), "order known prefill router stream");
        // The router's own launch with the side stream as the execution stream.
        HipLaunchContext side = *saved;
        side.stream = d.side;
        active_hip_launch_context = &side;
        try { moe_route_known_prefill_rows_launch(rows, route_config); } catch (...) { active_hip_launch_context = saved; throw; }
        active_hip_launch_context = saved;
        hip_check(hipEventRecord(d.route_joined[e], d.side), "record known prefill router join");
        route_event = e;
        route_ledger.fork(layer);
        // The prefill router publishes no handoff (route_prefill writes routes only). A record tagged with the side
        // stream would silently change what the shared expert or the routed experts consume: fail closed instead.
        if (route_handoff_live(rows)) throw std::logic_error("router overlap: the prefill router published a handoff record");
        return true;
    }
    void join_route() {
        hip_check(hipStreamWaitEvent(scope.stream, shared_detach->route_joined[route_event], 0), "join known prefill router stream");
    }
    // A block that did not finish may have left a router on the side stream: drain it before the next block.
    void reset_route_overlap() {
        if (!route_ledger.pending()) return;
        if (shared_detach && shared_detach->side) hip_check(hipStreamSynchronize(shared_detach->side), "drain known prefill router stream");
        route_ledger.reset();
    }
    prefill_router_overlap::Ledger route_ledger;
    prefill_router_overlap::StepExtents route_extents, shared_extents;
    std::size_t route_event = 0, route_event_next = 0;
    std::uint64_t route_declined = 0;
    std::array<std::uint64_t, prefill_router_overlap::kDeclines> route_decline_reason{};  // by Decline, this owner
    std::function<bool(std::size_t)> route_observes;  // the block's step predicate (empty: its observer reads every step)
    // STRIX_QPF2K_SCHED bit 64 (tiled prefill only; the bit-1 side stream, detached launch, workspace and join): the
    // full-T shared expert is enqueued on the side stream from inside the layer's routed enqueue, right after its stage
    // STRIX_QPF2K_SIDE_FORK (1 = CSR, 2 = gate/up [default], 3 = before the merge), so it runs beside the memory-bound
    // routed down + merge instead of the WMMA-bound gate/up. Only the enqueue time differs from bit 1.
    bool late_fork_enabled() const { return (prefill_schedule() & 64U) != 0U; }
    static unsigned late_fork_stage() {
        static const unsigned v = [] { const char* e = ::strix::levers::raw("STRIX_QPF2K_SIDE_FORK");
            const auto n = e ? std::strtoul(e, nullptr, 0) : 2UL; return n >= 1UL && n <= 3UL ? static_cast<unsigned>(n) : 2U; }();
        return v;
    }
    static void late_shared_hook(void* user, hipStream_t stream) {
        auto& self = *static_cast<Impl*>(user);
        if (!self.late_shared_pending) throw std::logic_error("known prefill late shared hook fired without a pending step");
        if (stream != self.scope.stream) throw std::logic_error("known prefill late shared hook on a foreign stream");
        self.late_shared_pending = false;
        self.launch_late_shared(stream);
    }
    void launch_late_shared(hipStream_t stream) {
        auto& d = *shared_detach;
        const auto e = late_shared_event;
        const std::span<const ExecutionDispatchContext> rows(late_shared_rows);
        late_shared_due = false;
        hip_check(hipEventRecord(d.forked[e], stream), "record known prefill late shared fork");
        hip_check(hipStreamWaitEvent(d.side, d.forked[e], 0), "order known prefill late shared stream");
        shared_expert_known_prefill_rows_launch_detached(rows, shared_for_prefill(rows), d.side,
            reinterpret_cast<std::uintptr_t>(d.prefill_workspace), d.prefill_workspace_bytes);
        hip_check(hipEventRecord(d.joined[e], d.side), "record known prefill late shared join");
        late_shared_rows.clear();
        ++prefill_late_launched;
    }
    // After the routed step that armed the stage hook: every routed prefill enqueue fires it (stage 3 at the latest), so
    // an unfired hook means the routed step took a path this mode is not qualified for: fail closed.
    void settle_late_shared() {
        if (!late_shared_pending) return;
        reset_late_shared();
        throw std::logic_error("known prefill late shared expert: the routed step did not reach its stage hook");
    }
    // Drops late-fork state of a call that did not finish (an exception between record and fire).
    void reset_late_shared() {
#if defined(STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME)
        if (late_shared_pending) moe_q4k_a8::known_rows::set_prefill_stage_hook(nullptr, nullptr, 0U);
#endif
        late_shared_due = late_shared_pending = false;
        late_shared_rows.clear();
    }
    std::vector<ExecutionDispatchContext> late_shared_rows;
    std::size_t late_shared_event = 0;
    std::uint32_t late_shared_layer = 0;
    bool late_shared_due = false, late_shared_pending = false;
    std::uint64_t prefill_late_launched = 0, prefill_late_fallback = 0;
    void join_all_shared() {
        if (!shared_detach) return;
        for (std::uint32_t l = 0; l < shared_detach->pending.size(); ++l) join_shared(l);
    }
    // The observer of a detached step runs with the side stream as the execution stream (its copies follow the
    // step there), then the join is recorded.
    void prefill_observe(std::size_t i, const std::function<ExecutionDispatchContext(std::uint32_t)>& row,
        const HipKnownPrefixWindow::PrefillStepObserver& inner) {
        if (!prefill_join_due) { inner(i, row); return; }
        auto& d = *shared_detach;
        const auto e = prefill_join_due - 1U;
        prefill_join_due = 0U;
        const auto* saved = active_hip_launch_context;
        HipLaunchContext side = *saved;
        side.stream = d.side;
        active_hip_launch_context = &side;
        try { inner(i, row); } catch (...) { active_hip_launch_context = saved; throw; }
        active_hip_launch_context = saved;
        hip_check(hipEventRecord(d.joined[e], d.side), "record known prefill shared join");
    }
    std::uint64_t prefill_detached_shared = 0, prefill_join_due = 0;
    bool partial_current = false;
    std::uint32_t block_rows = 0;
    bool prefill_observed = false;
    // The owner's stream waits for the layer's detached shared expert (at its MoE combine, or before the
    // routed commit when the combine is folded into it).
    void join_shared(std::uint32_t layer) {
        if (!shared_detach || !shared_detach->pending[layer]) return;
        auto& d = *shared_detach;
        hip_check(hipStreamWaitEvent(scope.stream, d.joined[layer + d.parity * d.pending.size()], 0), "join known-window shared stream");
        d.pending[layer] = 0U;
    }
    // Window HC folds (each opt-in; see hyper_mix_known_window_rows_launch_folded):
    // STRIX_WINDOW_INJECT_NORM=1: an inject rows step followed by its HC rows step runs as inject+norm, split-K,
    //   output; STRIX_WINDOW_COMBINE_INJECT=1: a MoE-combine rows step, the MLP inject and the next HC rows step
    //   run as combine+inject+norm, split-K, output. The folded steps are recorded as completed without a launch.
    bool inject_norm_enabled() const { return allowed_folds.inject_norm && strix_window_inject_norm_enabled(); }
    bool combine_inject_enabled() const {
        if(!allowed_folds.combine_inject) return false;
        static const bool on = strix::env_flag_default_off("STRIX_WINDOW_COMBINE_INJECT", strix::EnvFlagMatch::first_character); return on;
    }
    bool commit_combine_enabled() const { return allowed_folds.commit_combine && strix_window_commit_combine_enabled(); }
    std::vector<std::size_t> folded_steps;
    bool hc_rows_step(std::size_t i) const {
        const auto op = serial.execution.steps[i].op;
        const auto v = window.r2_variant[i];
        return (op == SerialOp::attn_hyper_mix || op == SerialOp::mlp_hyper_mix || op == SerialOp::final_hyper_mix) &&
            (v == KnownWindowR2Variant::hyper_mix_rows2_v1 || v == KnownWindowR2Variant::hyper_mix_rows4_v1 ||
             v == KnownWindowR2Variant::hyper_mix_rows8_v1);
    }
    bool inject_rows_step(std::size_t i) const {
        const auto op = serial.execution.steps[i].op;
        return (op == SerialOp::attn_inject || op == SerialOp::mlp_inject) && window.r2_variant[i] == KnownWindowR2Variant::inject_rows_v1;
    }
    bool fold_window_steps(std::size_t i, const std::vector<std::vector<ExecutionDispatchContext>>& contexts) {
        if (!folded_steps.empty() && folded_steps.front() == i) { folded_steps.erase(folded_steps.begin()); return true; }
        if (!folded_steps.empty()) throw std::logic_error("known-window folded step was not reached in order");
        const auto steps = serial.execution.steps.size();
        const auto same_rows = [&](std::size_t a, std::size_t b) { return contexts[a].size() == contexts[b].size(); };
        // STRIX_WINDOW_COMMIT_COMBINE=1: the routed rows step and the MoE combine after it; the shared stream is
        // joined just before the commit.
        if (commit_combine_enabled() && serial.execution.steps[i].op == SerialOp::moe_experts && i + 1U < steps &&
            serial.execution.steps[i + 1U].op == SerialOp::moe_combine &&
            window.r2_variant[i + 1U] == KnownWindowR2Variant::moe_combine_rows_v1 && same_rows(i, i + 1U) &&
            serial.execution.steps[i].layer && (window.r2_variant[i] == KnownWindowR2Variant::routed_a8_union_rows2_v1 ||
             window.r2_variant[i] == KnownWindowR2Variant::routed_a8_union_rows4_v1 ||
             window.r2_variant[i] == KnownWindowR2Variant::routed_a8_union_rows8_v1 ||
             window.r2_variant[i] == KnownWindowR2Variant::routed_q51_union_rows2_v1 ||
             window.r2_variant[i] == KnownWindowR2Variant::routed_q51_union_rows4_v1 ||
             window.r2_variant[i] == KnownWindowR2Variant::routed_q51_union_rows8_v1)) {
            const auto combine = moe_combine_known_window_rows_views(contexts[i + 1U], elementwise_config);
            const auto n = contexts[i].size();
            const auto layer = *serial.execution.steps[i].layer;
            if (elementwise_config.activation == HipActivationStorage::bf16 &&
                moe_experts_known_window_rows_launch_combined(contexts[i], routed_config, routed_workspace,
                    std::span<const void* const>(combine.first, n), std::span<const void* const>(combine.second, n),
                    std::span<void* const>(combine.output, n), [&, layer] { join_shared(layer); }, active_rows)) {
                folded_steps = {i + 1U};
                return true;
            }
        }
        if (combine_inject_enabled() && serial.execution.steps[i].op == SerialOp::moe_combine &&
            window.r2_variant[i] == KnownWindowR2Variant::moe_combine_rows_v1 && i + 2U < steps &&
            inject_rows_step(i + 1U) && hc_rows_step(i + 2U) && same_rows(i, i + 1U) && same_rows(i, i + 2U)) {
            const auto combine = moe_combine_known_window_rows_views(contexts[i], elementwise_config);
            const auto inject = inject_known_window_rows_views(contexts[i + 1U], elementwise_config);
            if (hyper_mix_known_window_rows_launch_folded(&combine, inject, contexts[i + 2U], hyper_for(contexts[i + 2U]),
                    elementwise_config)) {
                folded_steps = {i + 1U, i + 2U};
                return true;
            }
        }
        if (inject_norm_enabled() && inject_rows_step(i) && i + 1U < steps && hc_rows_step(i + 1U) && same_rows(i, i + 1U)) {
            const auto inject = inject_known_window_rows_views(contexts[i], elementwise_config);
            if (hyper_mix_known_window_rows_launch_folded(nullptr, inject, contexts[i + 1U], hyper_for(contexts[i + 1U]),
                    elementwise_config)) {
                folded_steps = {i + 1U};
                return true;
            }
        }
        return false;
    }
    // STRIX_QPF2K_HC bits 1 / 2 (tiled prefill, full-T entries): an inject step followed by the HC step that reads its
    // streams (bit 1), or a MoE combine, the MLP inject and that HC step (bit 2), run as the folded inject + norm kernel
    // and the HC projection / output at the first step; the later steps are then recorded without a launch.
    std::vector<std::size_t> prefill_folded;
    std::unique_ptr<void, HipFree> hc_fold_workspace;
    std::uint64_t hc_fold_workspace_bytes = 0U, hc_fold_declined_bytes = UINT64_MAX;
    // A capability fold of a layer-range run (pair stage, stage emulation) keeps every folded step before this layer:
    // its workspace does not cross a seam. UINT32_MAX: the run ends with the model.
    std::uint32_t pp_fold_end = UINT32_MAX;

    float* reserve_hc_fold_workspace(std::uint64_t bytes) {
        if (hc_fold_workspace_bytes >= bytes) return static_cast<float*>(hc_fold_workspace.get());
        if (bytes >= hc_fold_declined_bytes) return nullptr;
        void* memory = nullptr;
        const auto status = hipMalloc(&memory, bytes);
        if (status == hipErrorOutOfMemory) {
            (void)hipGetLastError();
            hc_fold_declined_bytes = bytes;
            return nullptr;
        }
        hip_check(status, "allocate capability HC fold workspace");
        std::unique_ptr<void, HipFree> next(memory);
        if (hc_fold_workspace) hip_check(hipStreamSynchronize(scope.stream), "drain capability HC fold workspace");
        hc_fold_workspace = std::move(next);
        hc_fold_workspace_bytes = bytes;
        return static_cast<float*>(hc_fold_workspace.get());
    }
    std::vector<std::byte> pp_seam_bytes;
    std::vector<std::uint32_t> pp_seam_tokens;
    std::uint64_t pp_seam_position = 0;
    bool pp_seam_valid = false;
    std::optional<std::uint32_t> pp_seam_layer;
    bool pp_seam_half = false;
    void pp_seam(bool save, std::uint32_t seam_rows,
        const std::function<ExecutionDispatchContext(std::uint32_t)>& hc_context,
        const std::function<ExecutionDispatchContext(std::uint32_t)>& inject_context,
        std::span<const std::uint32_t> seam_tokens) {
        if (elementwise_config.activation != HipActivationStorage::bf16)
            throw std::invalid_argument("layer-split seam requires BF16 activations");
        // Wire row of the model contract: hidden x HC streams (Flash Next 2560 x 4 = 25,616 B).
        const auto seam_geometry = qwen_pp::SeamGeometry::of(model.hidden_size, model.hc_count);
        const auto seam_position = hc_context(0).position;
        // Whole-layer cut: the attention mix that opens the layer. Half-layer cut: the feed-forward mix after
        // the attention sub-block. Both carry the same row: four streams, the mix output, four coefficients.
        const auto seam_op = hc_context(0).op;
        if (seam_op != SerialOp::attn_hyper_mix && seam_op != SerialOp::mlp_hyper_mix)
            throw std::invalid_argument("PP seam requires a hyperconnection mix boundary");
        const bool seam_half = seam_op == SerialOp::mlp_hyper_mix;
        if (qwen_pp::pipe_context.pipe && seam_half != qwen_pp::pipe_context.half)
            throw std::logic_error("pair prefill seam is not at the negotiated cut");
        const auto seam_size = static_cast<std::size_t>(seam_rows) * seam_geometry.row_bytes();
        auto& pair_context = qwen_pp::pipe_context;
        qwen_pp::PipeFrame* pair_frame = nullptr;
        // Interleaved stages (v > 1 pair and the one-node emulation): the shared executor's seam port of the running
        // step (pair::layers::prefill / prefill_local) owns the frames, their acquire / release and their order; a stage
        // after the first loads boundary `stage - 1`, a stage before the last saves boundary `stage`.
        const auto* const pair_seams = pair_context.seams;
        if (pair_seams && (!qwen_pp::pipe_step.active || !pair_context.stage_map))
            throw std::logic_error("pair stage seam outside an interleaved step");
        if (!pair_seams && pair_context.pipe && save != (pair_context.rank == 0U))
            throw std::logic_error("pair prefill seam direction mismatch");
        const auto pair_drain_start = std::chrono::steady_clock::now();
        auto pair_wait_start = pair_drain_start;
        if (pair_context.pipe || pair_seams) {
            // Stage B: the host returns from a chunk ahead of the device. Drain the previous chunk before waiting
            // for the next frame, so the wait is true idle time and the drain is charged to this stage's work
            // (same total: both must finish before the rows are scattered). Otherwise the device tail of every
            // chunk hides inside the frame wait and stage B looks cheaper than it is.
            // The drain is charged to this frame's seam-fence span below (its timeline row is known with the frame).
            if (!save) hip_check(hipDeviceSynchronize(), "pair prefill stage drain before the frame wait");
            pair_wait_start = std::chrono::steady_clock::now();
            if (!pair_seams) pair_frame = &pair_context.pipe->acquire(pair_context.sequence);
        }
        // The seam on one frame: the two-stage pipe's, the port's (called back with it), or none (layer-split bytes).
        const auto seam_on_frame = [&] {
            // Timeline row of this frame: the chunk sequence of the two-stage pipe; at v > 1 the frame's own row in the
            // stage pipes (2q outgoing, 2q + 1 incoming, pair::Pipe::timeline_row), so the engine's seam spans and the
            // pipe's transfer spans of one frame share a row (pair_context.sequence stays 0 during a v > 1 prefill).
            const auto pair_row = pair_frame && pair_seams ? 2U * pair_frame->header[1] + (save ? 0U : 1U) : pair_context.sequence;
            if (pair_frame) {
                if (pair_context.timeline) {
                    if (!save) pair_context.timeline->add(pair_row, qwen_pp::pt_seam_fence, pair_drain_start, pair_wait_start);
                    pair_context.timeline->add_since(pair_row, qwen_pp::pt_seam_wait, pair_wait_start);
                }
                std::fprintf(stderr, "qwen-pair rank=%u chunk=%llu exposed-seam-wait-ms=%.3f gpu-drain-ms=%.3f\n", pair_context.rank,
                    static_cast<unsigned long long>(pair_seams ? qwen_pp::pipe_step.chunk : pair_context.sequence),
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pair_wait_start).count(),
                    std::chrono::duration<double, std::milli>(pair_wait_start - pair_drain_start).count());
                if (save) pair_frame->resize(seam_size);
                if (!save) {
                    const auto& header = pair_frame->header;
                    if (header[2] != seam_position || header[3] != seam_rows || header[5] != pair_context.identity ||
                        header[6] != qwen_pp::token_hash(seam_tokens) ||
                        (pair_seams && header[4] != pair_context.stage_map->cuts.at(qwen_pp::pipe_step.stage).wire()))
                        throw std::runtime_error("pair prefill seam identity, tokens, position, cut or CRC mismatch");
                    prefill_folded.clear();
                    for (std::size_t marker = 0; marker < static_cast<std::size_t>(header[7]); ++marker) {
                        const auto index = static_cast<std::size_t>(header[8U + marker]);
                        if (!prefill || index >= prefill->tile8.mode.size()) throw std::runtime_error("pair prefill folded marker outside plan");
                        prefill_folded.push_back(index);
                    }
                    pp_seam_valid = true;
                    pp_seam_position = seam_position;
                    pp_seam_layer = hc_context(0).layer;
                    pp_seam_half = seam_half;
                    pp_seam_tokens.assign(seam_tokens.begin(), seam_tokens.end());
                }
            }
            if (save) {
                pp_seam_valid = false;
                if (!pair_frame) pp_seam_bytes.resize(seam_size);
                pp_seam_tokens.assign(seam_tokens.begin(), seam_tokens.end());
                pp_seam_position = seam_position;
                pp_seam_layer = hc_context(0).layer;
                pp_seam_half = seam_half;
            } else if (!pp_seam_valid || pp_seam_layer != hc_context(0).layer || pp_seam_half != seam_half || (pair_frame ? pair_frame->payload.size() : pp_seam_bytes.size()) != seam_size || pp_seam_position != seam_position ||
                pp_seam_tokens.size() != seam_tokens.size() || !std::equal(pp_seam_tokens.begin(), pp_seam_tokens.end(), seam_tokens.begin())) {
                throw std::invalid_argument("layer-split resume requires the same owner's saved tile, tokens and position");
            }
            // Resolve every row before the fence: the dispatch contexts and the three buffer addresses of a row are
            // host arena views (no device read, no stream work), so the host builds them while the device is still
            // running the frame's kernels instead of after it has gone idle. Nothing is enqueued here; the copies
            // below stay behind the fence, in the same order on the same stream.
            const std::array<std::size_t, 3> seam_lengths{
                seam_geometry.hc_bytes(), seam_geometry.attention_bytes(), seam_geometry.coefficient_bytes()};
            std::array<std::vector<std::uintptr_t>, 3> seam_rows_at;
            for (auto& addresses : seam_rows_at) addresses.reserve(seam_rows);
            for (std::uint32_t seam_row = 0; seam_row < seam_rows; ++seam_row) {
                const auto hc_dispatch = hc_context(seam_row);
                const auto inject_dispatch = inject_context(seam_row);
                if (hc_dispatch.op != seam_op)
                    throw std::invalid_argument("PP seam requires one hyperconnection mix boundary for every row");
                const std::array<ExecutionBufferAddress, 3> seam_sources{
                    resolve_dispatch_read(hc_dispatch, 0), resolve_dispatch_write(hc_dispatch, 0),
                    resolve_dispatch_read(inject_dispatch, 2)};
                for (std::size_t seam_part = 0; seam_part < seam_sources.size(); ++seam_part) {
                    const auto& seam_source = seam_sources[seam_part];
                    if (!seam_source.address || seam_source.bytes < seam_lengths[seam_part])
                        throw std::invalid_argument("layer-split seam buffer is smaller than its wire component");
                    seam_rows_at[seam_part].push_back(seam_source.address);
                }
            }
            // Fence detached producers before packing a slot. layer-split remains synchronous;
            // pair prefill copies its immutable snapshot on the separate per-slot stream.
            auto* const pair_timeline = pair_frame ? pair_context.timeline : nullptr;
            const auto pair_fence_start = pair_timeline ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            // A pair load already drained the device before its frame wait and has queued nothing since (the incoming
            // staging stream completed in finish_receive): a second device drain here is a no-op call, skipped.
            if (save || !(pair_context.pipe || pair_seams))
                hip_check(hipDeviceSynchronize(), "layer-split seam producer fence");
            if (pair_timeline) pair_timeline->add_since(pair_row, qwen_pp::pt_seam_fence, pair_fence_start);
            const auto pair_pack_start = pair_timeline ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const auto seam_stream = hip_execution_stream();
            // Pair seam: a component whose rows sit at one constant device stride is moved with one strided copy
            // (same bytes, same order on the stream) instead of seam_rows small copies.
            const bool seam_batched = pair_frame && pair_frame->staging && seam_rows > 1U;
            if (!seam_batched) for (std::uint32_t seam_row = 0; seam_row < seam_rows; ++seam_row) {
                std::size_t seam_offset = static_cast<std::size_t>(seam_row) * seam_geometry.row_bytes();
                for (std::size_t seam_part = 0; seam_part < seam_rows_at.size(); ++seam_part) {
                    auto* seam_host = (pair_frame ? pair_frame->payload.data() : pp_seam_bytes.data()) + seam_offset;
                    auto* seam_device = reinterpret_cast<void*>(seam_rows_at[seam_part][seam_row]);
                    if (pair_frame && pair_frame->staging) pair_frame->staging->copy(save, seam_offset, seam_device, seam_lengths[seam_part]);
                    else if (save) hip_check(hipMemcpyAsync(seam_host, seam_device, seam_lengths[seam_part], hipMemcpyDeviceToHost, seam_stream), "layer-split save seam");
                    else hip_check(hipMemcpyAsync(seam_device, seam_host, seam_lengths[seam_part], hipMemcpyHostToDevice, seam_stream), "layer-split load seam");
                    seam_offset += seam_lengths[seam_part];
                }
            }
            if (seam_batched) {
                std::size_t seam_part_offset = 0;
                for (std::size_t seam_part = 0; seam_part < seam_rows_at.size(); ++seam_part) {
                    const auto& addresses = seam_rows_at[seam_part];
                    const auto length = seam_lengths[seam_part];
                    const auto stride = addresses[1] > addresses[0] ? addresses[1] - addresses[0] : std::uintptr_t{0};
                    bool uniform = stride >= length;
                    for (std::size_t row = 1; uniform && row < addresses.size(); ++row)
                        uniform = addresses[row] > addresses[row - 1U] && addresses[row] - addresses[row - 1U] == stride;
                    if (uniform) pair_frame->staging->copy_rows(save, seam_part_offset, seam_geometry.row_bytes(),
                        reinterpret_cast<void*>(addresses[0]), static_cast<std::size_t>(stride), length, addresses.size());
                    else for (std::size_t row = 0; row < addresses.size(); ++row)
                        pair_frame->staging->copy(save, row * seam_geometry.row_bytes() + seam_part_offset,
                            reinterpret_cast<void*>(addresses[row]), length);
                    seam_part_offset += length;
                }
            }
            if (pair_frame && pair_frame->staging && save) pair_frame->staging->seal(seam_size);
            else hip_check(hipStreamSynchronize(seam_stream), "layer-split seam transfer fence");
            if (pair_timeline) pair_timeline->add_since(pair_row, qwen_pp::pt_seam_pack, pair_pack_start);
            const auto seam_payload = pair_frame ? std::span<const std::byte>(pair_frame->payload) : std::span<const std::byte>(pp_seam_bytes);
            if (qwen_pp::dump_enabled()) {
                const auto pp_owner = pair_context.pipe ? (pair_context.rank == 0U ? "pair-r0" : "pair-r1") : "split";
                const auto pp_name = qwen_pp::dump_stem(pp_owner, seam_position, seam_rows) + (save ? "-save" : "-load");
                if (pair_frame && pair_frame->staging && save) for (std::size_t offset = 0; offset < seam_size; offset += qwen_pp::seam_piece_bytes)
                    pair_frame->staging->await_piece(offset);
                // Diagnostics own their bytes; never retain a transport staging view.
                const std::vector<std::byte> pp_dump_bytes(seam_payload.begin(), seam_payload.end());
                qwen_pp::dump_write(pp_name + ".seam.bin", pp_dump_bytes);
                std::string pp_metadata = "wire=2 bytes=" + std::to_string(seam_payload.size()) +
                    " fnv1a64=" + std::to_string(qwen_pp::dump_hash(pp_dump_bytes)) + " folded=";
                for (const auto pp_marker : prefill_folded) pp_metadata += std::to_string(pp_marker) + ",";
                qwen_pp::dump_text(pp_name + ".txt", pp_metadata + "\n");
            }
            if (pair_frame) {
                if (save) {
                    if (prefill_folded.size() > 32U) throw std::runtime_error("pair prefill folded marker capacity exceeded");
                    auto& header = pair_frame->header;
                    // The stage frames own [1], [41], [43], [44] (set by acquire_out); the two-stage pipe leaves them to Qwen.
                    const auto pipe_words = std::array{header[1], header[41], header[43], header[44]};
                    header.fill(0);
                    header[0] = qwen_pp::Seam::magic; header[1] = pair_context.sequence;
                    header[2] = seam_position; header[3] = seam_rows;
                    header[4] = pair_seams ? pair_context.stage_map->cuts.at(qwen_pp::pipe_step.stage + 1U).wire() :
                        pair::StageCut(pair_context.cut, pair_context.half).wire();
                    header[5] = pair_context.identity; header[6] = qwen_pp::token_hash(seam_tokens);
                    header[7] = prefill_folded.size();
                    for (std::size_t marker = 0; marker < prefill_folded.size(); ++marker)
                        header[8U + marker] = prefill_folded[marker];
                    if (pair_seams) {
                        header[1] = pipe_words[0]; header[41] = pipe_words[1]; header[43] = pipe_words[2]; header[44] = pipe_words[3];
                    } else header[41] = pair_context.pipe->count();
                    header[qwen_pp::seam_row_bytes_slot] = seam_geometry.row_bytes();
                }
                // A port frame goes back through the executor when this returns: a load after its rows are in the engine
                // (seam_stream fence above), before the step saves (no hold-and-wait).
                if (save && !pair_seams) pair_context.pipe->release(pair_context.sequence);
            }
            pp_seam_valid = save && !pair_seams;
        };
        if (pair_seams) {
            const pair::layers::StageSeamPort::Copy on_frame = [&](qwen_pp::PipeFrame& frame) { pair_frame = &frame; seam_on_frame(); };
            if (save) pair_seams->save(on_frame);
            else pair_seams->load(on_frame);
        } else seam_on_frame();
        std::fprintf(stderr, "qwen-split seam=%s rows=%u bytes-per-row=%llu position=%llu\n",
            save ? "save" : "load", seam_rows, static_cast<unsigned long long>(seam_geometry.row_bytes()),
            static_cast<unsigned long long>(seam_position));
    }

    void pp_dump_layer_input(std::size_t pp_step, std::uint32_t pp_rows,
        const std::function<ExecutionDispatchContext(std::uint32_t)>& pp_context) {
        hip_check(hipDeviceSynchronize(), "PP stage-B input dump fence");
        const bool pp_folded = std::find(prefill_folded.begin(), prefill_folded.end(), pp_step) != prefill_folded.end();
        std::array<std::uint64_t, 3> pp_hashes{14695981039346656037ULL, 14695981039346656037ULL, 14695981039346656037ULL};
        const auto pp_geometry = qwen_pp::SeamGeometry::of(model.hidden_size, model.hc_count);
        std::vector<std::byte> pp_scratch(pp_geometry.hc_bytes());
        const std::array<std::size_t, 3> pp_lengths{
            pp_geometry.hc_bytes(), pp_geometry.attention_bytes(), pp_geometry.coefficient_bytes()};
        for (std::uint32_t pp_row = 0; pp_row < pp_rows; ++pp_row) {
            const auto pp_dispatch = pp_context(pp_row);
            for (std::size_t pp_part = 0; pp_part < (pp_folded ? 3U : 1U); ++pp_part) {
                const auto pp_address = pp_part == 0U ? resolve_dispatch_read(pp_dispatch, 0) :
                    resolve_dispatch_write(pp_dispatch, pp_part - 1U);
                if (!pp_address.address || pp_address.bytes < pp_lengths[pp_part])
                    throw std::invalid_argument("PP input dump buffer too small");
                hip_check(hipMemcpy(pp_scratch.data(), reinterpret_cast<const void*>(pp_address.address),
                    pp_lengths[pp_part], hipMemcpyDeviceToHost), "PP stage-B input dump");
                pp_hashes[pp_part] = qwen_pp::dump_hash(
                    std::span<const std::byte>(pp_scratch.data(), pp_lengths[pp_part]), pp_hashes[pp_part]);
            }
        }
        const auto pp_first = pp_context(0);
        const auto pp_name = qwen_pp::dump_stem(qwen_pp::pipe_context.pipe ? "pair-r1" : "split", pp_first.position, pp_rows) +
            "-layer" + std::to_string(pp_first.layer.value()) + ".txt";
        std::string pp_record = "fnv1a64 hc=" + std::to_string(pp_hashes[0]) + " folded=" + (pp_folded ? "1" : "0");
        if (pp_folded) pp_record += " attention=" + std::to_string(pp_hashes[1]) + " coefficients=" + std::to_string(pp_hashes[2]);
        qwen_pp::dump_text(pp_name, pp_record + "\n");
    }

    bool prefill_fold(std::size_t i, const std::function<std::span<const ExecutionDispatchContext>()>& current_rows,
        const std::function<bool(std::size_t)>& full,
        const std::function<std::vector<ExecutionDispatchContext>(std::size_t)>& contexts_of, bool capability,
        bool single_device_run) {
        if (!prefill_folded.empty() && prefill_folded.front() == i) { prefill_folded.erase(prefill_folded.begin()); return true; }
        if (!prefill_folded.empty()) throw std::logic_error("known prefill folded step was not reached in order");
        // PF-2: a routed merge the MoE pass left to this combine. The folded HC prologue takes it when the combine
        // starts a full fold and the launcher admits the handoff; otherwise the combine itself takes it (merge + shared
        // add in one launch, routed row never written); only when neither can does the standalone merge run here, before
        // the combine (folded or not) reads the routed rows.
        const bool routed_pending = serial.execution.steps[i].op == SerialOp::moe_combine &&
            moe_experts_known_prefill_deferred_merge() != nullptr;
        const auto keep_routed_merge = [&](const std::string& why) {
            if (!routed_pending || !moe_experts_known_prefill_deferred_merge_flush()) return;
            moe_fused_inject.took(moe_merge::MergeTaker::standalone);
            profile::record_decline({"STRIX_QPF2K_MOE_FUSED_INJECT", "1", "standalone routed merge + folded or separate inject",
                                     profile::DeclineOrigin::backend, "", "phase=prefill " + why}, std::cerr);
        };
        // True: the combine step is done (its combined rows are enqueued by the fused merge + combine launch).
        const auto merge_into_combine = [&](const std::string& fold_why) {
            if (!routed_pending) return false;
            ElementwisePrefillViews cb{};
            const char* why = elementwise_config.activation != HipActivationStorage::bf16 ? "the combine rows are not BF16" :
                !moe_combine_known_prefill_rows_views(current_rows(), elementwise_config, cb) ? "the combine views are not uniformly strided" :
                moe_experts_known_prefill_deferred_merge_combine(cb.first, cb.first_stride, cb.second, cb.second_stride,
                    cb.output, cb.output_stride, cb.count);
            if (why) { keep_routed_merge(fold_why + "; the combine does not take them either: " + why); return false; }
            moe_fused_inject.took(moe_merge::MergeTaker::combine);
            static std::once_flag witness;
            std::call_once(witness, [&] {
                std::fprintf(stderr, "qpf2k MoE fused combine active: routed top-k merge + shared add in one launch (rows %u; no routed "
                    "row written or read; HC fold: %s)\n", cb.count, fold_why.c_str());
            });
            return true;
        };
        auto following = core::hc::prefill_fold_steps(serial.execution.steps, i,
            capability || hyper_mix_prefill_fold_enabled(true), capability || hyper_mix_prefill_fold_enabled(false), full);
        if (following && capability && pp_fold_end != UINT32_MAX) {
            const auto& folded_last = serial.execution.steps[i + following];
            if (!folded_last.layer || *folded_last.layer >= pp_fold_end) {   // would end in the next stage
                capability = false;   // only the marker-carrying env folds may cross the seam
                following = core::hc::prefill_fold_steps(serial.execution.steps, i,
                    hyper_mix_prefill_fold_enabled(true), hyper_mix_prefill_fold_enabled(false), full);
            }
        }
        if (!following) return merge_into_combine("no combine + inject + HC fold starts at this step");
        const auto rows = current_rows();
        if (!core::hc::prefill_fold_rows(rows.size())) return merge_into_combine("the row count does not fold");
        const auto hc = contexts_of(i + following);
        const auto inject = following == 2U ? contexts_of(i + 1U) : std::vector<ExecutionDispatchContext>{};
        const auto combine_rows = following == 2U ? rows : std::span<const ExecutionDispatchContext>{};
        const auto inject_rows = following == 2U ? std::span<const ExecutionDispatchContext>(inject) : rows;
        std::function<float*(std::uint64_t)> workspace;
        if (capability) workspace = [this](std::uint64_t bytes) { return reserve_hc_fold_workspace(bytes); };
        const bool private_combined_row = following == 2U && single_device_run &&
            core::hc::prefill_combined_row_is_private(serial.execution.steps, i);
        prefill_folded.reserve(following);
        bool launched = false;
        if (const auto* deferred = routed_pending && following == 2U ? moe_experts_known_prefill_deferred_merge() : nullptr) {
            // The diagnostic (STRIX_QPF2K_HC_CHECK=1) launches the standalone merge for its reference chain.
            const HcRoutedMergeHandoff handoff{*deferred, [] { (void)moe_experts_known_prefill_deferred_merge_flush(); }};
            launched = hyper_mix_known_prefill_rows_launch_folded(combine_rows, inject_rows, hc, hyper_for(hc),
                elementwise_config, workspace, private_combined_row, &handoff);
            // Publishes the step status after the prologue's merge.
            if (launched) {
                moe_experts_known_prefill_deferred_merge_fused();
                moe_fused_inject.took(moe_merge::MergeTaker::hc_prologue);
            }
        }
        if (!launched) {
            if (routed_pending) {
                // The launcher's own reason (static text) goes into the record; the combine takes the merge instead and
                // the inject + HC fold, if any, then starts at the inject step.
                const char* hc_why = hyper_mix_prefill_fold_decline_reason();
                if (merge_into_combine(std::string("the folded HC step does not take the routed rows (") +
                        (hc_why ? hc_why : "no reason reported") + ")"))
                    return true;
            }
            if (!hyper_mix_known_prefill_rows_launch_folded(combine_rows, inject_rows, hc, hyper_for(hc),
                    elementwise_config, workspace, private_combined_row)) return false;
        }
        for (std::size_t offset = 1U; offset <= following; ++offset) prefill_folded.push_back(i + offset);
        return true;
    }
    // PF-2 (STRIX_QPF2K_MOE_FUSED_INJECT=1, EXACT schedule; strix/moe_routed_merge.hpp). At a K-quant prompt routed
    // step whose routed rows only feed a full, unobserved combine of the same layer, the owner launches the step armed:
    // its one-pass call leaves the top-k merge pending. The combine's HC fold prologue (prefill_fold above) then forms
    // merge + shared add + HC inject + inverse RMS in one launch, or, where no such fold runs (the PLE layer boundary,
    // the last block's cone, an observed inject, a launcher decline), the combine forms merge + shared add in one
    // launch; either way the routed rows are never written or read. Anything else (an observed or multi-reader routed
    // step, a multi-pass step, the exact chain, an unadmitted geometry) runs the incumbent step; a pending merge that
    // neither taker admits is launched standalone before the combine.
    moe_merge::FusedInjectCounts moe_fused_inject;
    static bool prefill_moe_fused_inject_enabled() {
#if defined(STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME)
        return moe_q4k_a8::known_rows::kquant_prompt_fused_inject_enabled();
#else
        return false;
#endif
    }
    bool prefill_defer_routed_merge(std::size_t i, const std::function<std::span<const ExecutionDispatchContext>()>& current_rows,
        const std::function<bool(std::size_t)>& full) {
#if defined(STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME)
        const auto& steps = serial.execution.steps;
        if (!prefill_moe_fused_inject_enabled() || steps[i].op != SerialOp::moe_experts) return false;
        ++moe_fused_inject.routed_steps;
        const auto keep = [](const char* why) {
            profile::record_decline({"STRIX_QPF2K_MOE_FUSED_INJECT", "1", "standalone routed merge", profile::DeclineOrigin::backend, "",
                                     std::string("phase=prefill ") + why}, std::cerr);
            return false;
        };
        // The grouped full-T entry is the only routed prompt form with a separate top-k merge launch over route slots.
        if (!prefill || i >= prefill->tile8.r2_variant.size() ||
            prefill->tile8.r2_variant[i] != KnownWindowR2Variant::routed_q51_union_rows8_v1)
            return keep("the routed step is not the grouped full-T prompt entry (its A8 CSR rows keep their merge + commit tail)");
        if (!routed_config.prompt_kquant_wmma)
            return keep("the K-quant prompt envelope is not selected for this run (EXACT, or a FAST/TURBO prompt below its "
                        "auto-select bound, runs the exact grouped chain, whose down accumulates in place: no merge launch to fuse)");
        if (!prefill_folded.empty()) return keep("the routed step is inside a folded sequence");
        if (!core::hc::prefill_routed_merge_combine_step(steps, i, full))
            return keep("the routed rows have a reader other than a full, unobserved combine of their layer");
        auto armed = routed_config;
        armed.prompt_defer_routed_merge = true;
        ++moe_fused_inject.armed;
        moe_experts_known_prefill_exact_rows_launch(current_rows(), armed, routed_workspace, exact_serial);
        if (moe_experts_known_prefill_deferred_merge()) ++moe_fused_inject.deferred;
        else (void)keep("the pass kept its merge (exact chain, multi-pass step or unadmitted geometry)");
        return true;
#else
        (void)i; (void)current_rows; (void)full;
        return false;
#endif
    }
    // STRIX_HC_PERSISTENT=1 STRIX_HC_PERSISTENT_INJECT=1: an inject rows step followed by its HC rows step
    // (attn inject -> MLP mix, MLP inject -> next attention mix or the final mix) runs as one persistent HC
    // launch at the inject step; the HC step is then recorded as completed without a launch.
    static bool hc_inject_fusion_enabled() {
        return strix_hc_inject_fusion_enabled();
    }
    std::size_t fused_hc_step = SIZE_MAX;
    bool fuse_hc_inject(std::size_t i, const std::vector<std::vector<ExecutionDispatchContext>>& contexts) {
        if (fused_hc_step == i) { fused_hc_step = SIZE_MAX; return true; }
        if (fused_hc_step != SIZE_MAX) throw std::logic_error("known-window fused HC step was not reached");
        const auto& step = serial.execution.steps[i];
        if ((step.op != SerialOp::attn_inject && step.op != SerialOp::mlp_inject) ||
            window.r2_variant[i] != KnownWindowR2Variant::inject_rows_v1 || i + 1U >= serial.execution.steps.size())
            return false;
        const auto next = serial.execution.steps[i + 1U].op;
        const auto variant = window.r2_variant[i + 1U];
        if ((next != SerialOp::attn_hyper_mix && next != SerialOp::mlp_hyper_mix && next != SerialOp::final_hyper_mix) ||
            (variant != KnownWindowR2Variant::hyper_mix_rows2_v1 && variant != KnownWindowR2Variant::hyper_mix_rows4_v1 &&
             variant != KnownWindowR2Variant::hyper_mix_rows8_v1) || contexts[i].size() != contexts[i + 1U].size())
            return false;
        if (!hyper_mix_known_window_rows_launch_injected(contexts[i], elementwise_config, contexts[i + 1U],
                hyper_for(contexts[i + 1U])))
            return false;
        fused_hc_step = i + 1U;
        return true;
    }
    void require_shared_joined() {
        if (!shared_detach) return;
        if (std::any_of(shared_detach->pending.begin(), shared_detach->pending.end(), [](auto p) { return p != 0U; }))
            throw std::logic_error("known-window shared expert was detached without its combine");
        shared_detach->parity ^= 1U;
    }
    const HipSharedExpertLauncherConfig& shared_for(std::span<const ExecutionDispatchContext> rows) const {
        if (!rows[0].kernel_id) throw std::invalid_argument("known-window shared row has no serial kernel id");
        return rows[0].kernel_id->ends_with(shared_expert_prefetch::kernel_suffix) ? shared_config : shared_fallback;
    }
    const HipIndexedAttentionLauncherConfig& qsa_for(std::span<const ExecutionDispatchContext> rows) const {
        if (!rows[0].kernel_id) throw std::invalid_argument("known-window QSA row has no serial kernel id");
        return rows[0].kernel_id->ends_with(qsa_input_prefetch::kernel_suffix) ? qsa_config : qsa_fallback;
    }
    [[nodiscard]] const lowprec::PrefillProjectionSelection* prefill_projection(
        std::span<const ExecutionDispatchContext> rows) const {
        if (rows.empty() || !rows.front().layer || *rows.front().layer >= config.prefill_projections.size())
            return nullptr;
        return &config.prefill_projections[*rows.front().layer];
    }
    [[nodiscard]] HipSharedExpertLauncherConfig shared_for_prefill(std::span<const ExecutionDispatchContext> rows) const {
        auto selected = shared_for(rows.first(8U));
        if (const auto* layer = prefill_projection(rows))
            selected.dense_g64_prefill = selected.dense_a8_projections && layer->shared_expert;
        return selected;
    }
    [[nodiscard]] HipGdnLauncherConfig gdn_for_prefill(std::span<const ExecutionDispatchContext> rows) const {
        auto selected = gdn_config;
        if (const auto* layer = prefill_projection(rows)) {
            selected.dense_g64_prefill = false;
            selected.prefill_g64_in = selected.dense_a8_projections && layer->gdn_in;
            selected.prefill_g64_out = selected.dense_a8_projections && layer->gdn_out;
        }
        return selected;
    }
    [[nodiscard]] HipIndexedAttentionLauncherConfig qsa_for_prefill(std::span<const ExecutionDispatchContext> rows) const {
        auto selected = qsa_for(rows);
        if (const auto* layer = prefill_projection(rows)) {
            selected.dense_g64_prefill = false;
            selected.prefill_g64_in = selected.dense_a8_projections && layer->attention_in;
            selected.prefill_g64_out = selected.dense_a8_projections && layer->attention_out;
        }
        return selected;
    }
    [[nodiscard]] HipMoeExpertsLauncherConfig routed_for_prefill(std::span<const ExecutionDispatchContext> rows) const {
        auto selected = routed_config;
        if (const auto* policy = RequestPrefillScope::get(); policy && !policy->moe_route_bf16) {
            selected.prefill_moe_route_bf16 = false;
            selected.prompt_kquant_wmma_bf16 = false;
        }
        // A served request below the envelope's auto-select bound runs the exact grouped chain (the reserved exact
        // workspace is the one a load without the envelope uses); the W4A4 body stays only on the fast-prefill MoE.
        if (const auto* policy = RequestPrefillScope::get(); policy && !policy->moe_kquant_wmma) {
            selected.prompt_kquant_wmma = false;
            selected.prompt_kquant_wmma_bf16 = false;
            selected.prompt_moe_h32 = false;
            selected.prompt_moe_w4a4 = selected.prompt_moe_w4a4 && selected.prefill_f16wmma;
        }
        if (const auto* layer = prefill_projection(rows); layer && layer->routed_experts &&
            !selected.prefill_moe_route_bf16 && !selected.prefill_moe_route_prune.active())
            selected.prefill_f16wmma = false;
        return selected;
    }
    // A capability prompt route FP16 family (kFastPrefillCap* bit) of this owner: prefill owners only.
    [[nodiscard]] bool capability_f16(std::uint32_t bit) const noexcept {
        return prefill.has_value() && (config.capability_prefill_f16 & bit) != 0U;
    }
    void setup_r2() {
        shared_config.hidden_size = u32(model.hidden_size);
        shared_config.intermediate_size = u32(model.shared_expert_intermediate_size);
        shared_config.activation = config.activation;
        shared_config.prefetch_q8 = config.prefetch_q8_shared_expert;
        shared_config.prefetch_eligible_layers = config.shared_expert_prefetch_layers;
        shared_config.prefetch_stats = config.shared_expert_prefetch_stats;
        shared_config.dense_a8_projections = config.dense_a8;
        // Fast prefill profile (prefill catalog only): FP16 WMMA dense projections in 32..256-row prompt launches.
        // The capability prompt route's FP16 families (capability_prefill_f16) take the same launcher flags, on a
        // prefill owner only (a decode/verify window keeps its decode arithmetic).
        shared_config.capability_prompt_f16 = capability_f16(kFastPrefillCapShared);
        shared_config.prefill_q8_bf16 = shared_config.capability_prompt_f16 && capability_f16(kFastPrefillCapQ8Bf16);
        shared_config.prefill_tail_mask32 = shared_config.capability_prompt_f16 && capability_f16(kFastPrefillCapTailMask32);
        shared_config.dense_f16_prefill = (config.fast_prefill_components & kFastPrefillDense) != 0U ||
            shared_config.capability_prompt_f16;
        shared_config.dense_g64_prefill = (config.fast_prefill_components & kFastPrefillDense8) != 0U;
        shared_fallback = shared_config;
        shared_fallback.prefetch_q8 = false; shared_fallback.prefetch_eligible_layers.clear();
        gdn_config.model = model; gdn_config.activation = config.activation;
        gdn_config.virtual_q8_input_projections = config.virtual_q8_gdn_input;
        gdn_config.prefetch_q8_input_projections = config.prefetch_q8_gdn_input;
        gdn_config.wave8_q8_input_projections = config.wave8_q8_gdn_input;
        gdn_config.virtual_q8_output_projection = config.virtual_q8_gdn_output;
        gdn_config.wave8_q8_output_projection = config.wave8_q8_gdn_output;
        gdn_config.dense_a8_projections = config.dense_a8;
        gdn_config.dense_trellis_projections = numerical_profile_dense_trellis(config.numerical_profile);
        gdn_config.capability_prompt_f16 = capability_f16(kFastPrefillCapGdn);
        gdn_config.prefill_q8_bf16 = gdn_config.capability_prompt_f16 && capability_f16(kFastPrefillCapQ8Bf16);
        gdn_config.prefill_tail_mask32 = gdn_config.capability_prompt_f16 && capability_f16(kFastPrefillCapTailMask32);
        gdn_config.dense_f16_prefill = (config.fast_prefill_components & kFastPrefillDense) != 0U ||
            gdn_config.capability_prompt_f16;
        gdn_config.dense_g64_prefill = (config.fast_prefill_components & kFastPrefillDense8) != 0U;
        r2_entries[0] = {KnownWindowR2Variant::shared_q8_virtual256_r2_v1, this,
            [](std::span<const ExecutionDispatchContext, 2> rows, void* object) {
                const auto& self = *static_cast<Impl*>(object);
                shared_expert_known_window_r2_preflight(rows, self.shared_for(rows));
            },
            [](std::span<const ExecutionDispatchContext, 2> rows, void* object) {
                const auto& self = *static_cast<Impl*>(object);
                shared_expert_known_window_r2_launch(rows, self.shared_for(rows));
            }};
        r2_entries[1] = {KnownWindowR2Variant::gdn_q8_virtual256_r2_v1, this,
            [](std::span<const ExecutionDispatchContext, 2> rows, void* object) {
                gdn_known_window_r2_preflight(rows, static_cast<Impl*>(object)->gdn_config);
            },
            [](std::span<const ExecutionDispatchContext, 2> rows, void* object) {
                gdn_known_window_r2_launch(rows, static_cast<Impl*>(object)->gdn_config);
            }};
        r2_entries[2] = {KnownWindowR2Variant::gdn_q8_rows2_f32_gates_r1_v1, this,
            [](std::span<const ExecutionDispatchContext, 2> rows, void* object) {
                gdn_known_window_r2_f32_gates_preflight(rows, static_cast<Impl*>(object)->gdn_config);
            },
            [](std::span<const ExecutionDispatchContext, 2> rows, void* object) {
                gdn_known_window_r2_f32_gates_launch(rows, static_cast<Impl*>(object)->gdn_config);
            }};
    }
    void setup_prefill_entries() {
        // STRIX_PREFILL_FULL_HC=0: keep HC rows in separate 8-row launches.
        static const bool hc=strix::envcfg::flag("STRIX_PREFILL_FULL_HC", true);
        if(hc&&window.hyper_mix_rows_steps)
            prefill_entries.push_back({KnownWindowR2Variant::hyper_mix_rows8_v1,this,
                [](std::span<const ExecutionDispatchContext> rows,void* object) {
                    const auto& self=*static_cast<Impl*>(object);
                    hyper_mix_known_prefill_rows_preflight(rows,self.hyper_for(rows));
                },
                [](std::span<const ExecutionDispatchContext> rows,void* object) {
                    const auto& self=*static_cast<Impl*>(object);
                    hyper_mix_known_prefill_rows_launch(rows,self.hyper_for(rows));
                }});
        // STRIX_PREFILL_FULL_PLE=0: PLE lookups and projections per 8-row tile (each tile still chains the history).
        static const bool ple=strix::envcfg::flag("STRIX_PREFILL_FULL_PLE", true);
        if(ple&&window.ple_rows_steps)
            prefill_entries.push_back({KnownWindowR2Variant::ple_rows_host_staged_v1,this,
                [](std::span<const ExecutionDispatchContext> rows,void* object) {
                    static_cast<Impl*>(object)->ple_window->preflight(rows);
                },
                [](std::span<const ExecutionDispatchContext> rows,void* object) {
                    static_cast<Impl*>(object)->ple_window->launch(rows);
                },0,false,[](std::span<const ExecutionDispatchContext> rows,void* object,bool current) {
                    return static_cast<Impl*>(object)->ple_window->stage_serve(rows,current);
                }});
        // STRIX_PREFILL_FULL_QSA=0: keep QSA rows in 8-row tiles.
        static const bool qsa=strix::envcfg::flag("STRIX_PREFILL_FULL_QSA", true);
        if(prefill->external_qsa_score_bytes && !qsa)
            throw std::invalid_argument("compact QSA owner requires the full-prefill ring entry");
        if(qsa&&window.qsa_rows_steps)
            for(std::size_t i=0;i<window.mode.size();++i) {
                if(window.mode[i]!=KnownWindowStepMode::qsa_rows) continue;
                const auto variant=window.r2_variant[i];
                if(std::any_of(prefill_entries.begin(),prefill_entries.end(),[&](const auto& e){return e.variant==variant;})) continue;
                prefill_entries.push_back({variant,this,
                    [](std::span<const ExecutionDispatchContext> rows,void* object) {
                        const auto& self=*static_cast<Impl*>(object);
                        indexed_attention_known_prefill_rows_preflight(rows,self.qsa_for_prefill(rows));
                    },
                    [](std::span<const ExecutionDispatchContext> rows,void* object) {
                        const auto& self=*static_cast<Impl*>(object);
                        indexed_attention_known_prefill_rows_launch(rows,self.qsa_for_prefill(rows));
                    },0,true});
            }
        // STRIX_PREFILL_FULL_SHARED=0: keep the shared expert in 8-row tiles.
        static const bool shared=strix::envcfg::flag("STRIX_PREFILL_FULL_SHARED", true);
        if(shared)
            prefill_entries.push_back({KnownWindowR2Variant::shared_q8_virtual256_r8_v1,this,
                [](std::span<const ExecutionDispatchContext> rows,void* object) {
                    const auto& self=*static_cast<Impl*>(object);
                    shared_expert_known_prefill_rows_preflight(rows,self.shared_for_prefill(rows));
                },
                [](std::span<const ExecutionDispatchContext> rows,void* object) {
                    const auto& self=*static_cast<Impl*>(object);
                    shared_expert_known_prefill_rows_launch(rows,self.shared_for_prefill(rows));
                }});
        // STRIX_PREFILL_FULL_ELEMENTWISE=0: keep inject / MoE-combine rows in 8-row launches.
        static const bool elementwise=strix::envcfg::flag("STRIX_PREFILL_FULL_ELEMENTWISE", true);
        if(elementwise) {
            prefill_entries.push_back({KnownWindowR2Variant::inject_rows_v1,this,
                [](std::span<const ExecutionDispatchContext> rows,void* object) {
                    inject_known_prefill_rows_preflight(rows,static_cast<Impl*>(object)->elementwise_config);
                },
                [](std::span<const ExecutionDispatchContext> rows,void* object) {
                    inject_known_prefill_rows_launch(rows,static_cast<Impl*>(object)->elementwise_config);
                }});
            prefill_entries.push_back({KnownWindowR2Variant::moe_combine_rows_v1,this,
                [](std::span<const ExecutionDispatchContext> rows,void* object) {
                    moe_combine_known_prefill_rows_preflight(rows,static_cast<Impl*>(object)->elementwise_config);
                },
                [](std::span<const ExecutionDispatchContext> rows,void* object) {
                    moe_combine_known_prefill_rows_launch(rows,static_cast<Impl*>(object)->elementwise_config);
                }});
        }
        // STRIX_PREFILL_FULL_ROUTER=0: keep router rows in separate 8-row launches.
        static const bool router=strix::envcfg::flag("STRIX_PREFILL_FULL_ROUTER", true);
        if(router)
            prefill_entries.push_back({KnownWindowR2Variant::moe_route_rows_v1,this,
                [](std::span<const ExecutionDispatchContext> rows,void* object) {
                    moe_route_known_prefill_rows_preflight(rows,static_cast<Impl*>(object)->route_config);
                },
                [](std::span<const ExecutionDispatchContext> rows,void* object) {
                    moe_route_known_prefill_rows_launch(rows,static_cast<Impl*>(object)->route_config);
                }});
        // STRIX_PREFILL_FULL_GDN=0 / STRIX_PREFILL_FULL_MOE=0: keep that step in 8-row tiles.
        static const bool gdn=strix::envcfg::flag("STRIX_PREFILL_FULL_GDN", true);
        static const bool moe=strix::envcfg::flag("STRIX_PREFILL_FULL_MOE", true);
        const auto moe_rows = known_prefill_moe_rows(*prefill, moe, config.a8_down_q51, config.a8_down_q80,
            routed_config.prompt_kquant_wmma);
        if(moe_rows == KnownPrefillMoeRows::a8_csr) {
            prefill_csr_bytes = q51_known_rows::prefill_scratch_bytes(prefill->logical_rows,
                routed_config.expert_count, routed_config.top_k);
            static const bool lazy = envcfg::flag("STRIX_HIP_PREFILL_CSR_ARENA", false, EnvFlagMatch::exact);
            lazy_prefill_csr = lazy;
            if (!lazy_prefill_csr) prepare_prefill_union();
            prefill_entries.push_back({KnownWindowR2Variant::routed_a8_union_rows8_v1,this,
                [](std::span<const ExecutionDispatchContext> rows,void* object) {
                    auto& self=*static_cast<Impl*>(object);
                    moe_experts_known_prefill_rows_preflight(rows,self.routed_for_prefill(rows),self.routed_workspace,
                        self.prefill_union(static_cast<std::uint32_t>(rows.size())));
                },
                [](std::span<const ExecutionDispatchContext> rows,void* object) {
                    auto& self=*static_cast<Impl*>(object);
                    const auto count=static_cast<std::uint32_t>(rows.size());
                    moe_experts_known_prefill_rows_launch(rows,self.routed_for_prefill(rows),self.routed_workspace,self.prefill_union(count));
                    self.prefill_union_rows=count==self.prefill->logical_rows?0U:count;
                }});
        } else if(moe_rows == KnownPrefillMoeRows::grouped) {
            // Block-GEMV or the grouped WMMA envelope, with the last tile's completion Summary in the 8-row workspace.
            prefill_entries.push_back({KnownWindowR2Variant::routed_q51_union_rows8_v1,this,
                [](std::span<const ExecutionDispatchContext> rows,void* object) {
                    const auto& self=*static_cast<Impl*>(object);
                    moe_experts_known_prefill_exact_rows_preflight(rows,self.routed_config,self.routed_workspace,self.exact_serial);
                },
                [](std::span<const ExecutionDispatchContext> rows,void* object) {
                    const auto& self=*static_cast<Impl*>(object);
                    moe_experts_known_prefill_exact_rows_launch(rows,self.routed_config,self.routed_workspace,self.exact_serial);
                }});
        }
        if(!gdn) return;
        prefill_entries.push_back({KnownWindowR2Variant::gdn_q8_rows8_f32_gates_r1_v1,this,
            [](std::span<const ExecutionDispatchContext> rows,void* object) {
                gdn_known_prefill_rows_preflight(rows,static_cast<Impl*>(object)->gdn_for_prefill(rows));
            },
            [](std::span<const ExecutionDispatchContext> rows,void* object) {
                gdn_known_prefill_rows_launch(rows,static_cast<Impl*>(object)->gdn_for_prefill(rows));
            }});
        prefill_entries.push_back({KnownWindowR2Variant::gdn_q8_rows8_q8_gates_r1_v1,this,
            [](std::span<const ExecutionDispatchContext> rows,void* object) {
                gdn_known_prefill_rows_preflight(rows,static_cast<Impl*>(object)->gdn_for_prefill(rows),true);
            },
            [](std::span<const ExecutionDispatchContext> rows,void* object) {
                gdn_known_prefill_rows_launch(rows,static_cast<Impl*>(object)->gdn_for_prefill(rows),true);
            }});
    }
    void setup_rows() {
        rows_entries.resize(4);
        for(std::size_t i=0;i<2U;++i) {
            rows_entries[i]={i==0U ? KnownWindowR2Variant::shared_q8_virtual256_r4_v1 :
                KnownWindowR2Variant::shared_q8_virtual256_r8_v1,this,
                [](std::span<const ExecutionDispatchContext> rows,void* object) {
                    const auto& self=*static_cast<Impl*>(object);
                    shared_expert_known_window_rows_preflight(rows,self.shared_for(rows));
                },
                [](std::span<const ExecutionDispatchContext> rows,void* object) {
                    const auto& self=*static_cast<Impl*>(object);
                    shared_expert_known_window_rows_launch(rows,self.shared_for(rows));
                }};
            rows_entries[i+2U]={i==0U ? KnownWindowR2Variant::gdn_q8_rows4_f32_gates_r1_v1 :
                KnownWindowR2Variant::gdn_q8_rows8_f32_gates_r1_v1,this,
                [](std::span<const ExecutionDispatchContext> rows,void* object) {
                    gdn_known_window_rows_preflight(rows,static_cast<Impl*>(object)->gdn_config);
                },
                [](std::span<const ExecutionDispatchContext> rows,void* object) {
                    gdn_known_window_rows_launch(rows,static_cast<Impl*>(object)->gdn_config);
                }};
        }
        rows_entries.push_back({KnownWindowR2Variant::gdn_q8_rows8_q8_gates_r1_v1,this,
            [](std::span<const ExecutionDispatchContext> rows,void* object) {
                gdn_known_window_rows_preflight(rows,static_cast<Impl*>(object)->gdn_config,true);
            },
            [](std::span<const ExecutionDispatchContext> rows,void* object) {
                gdn_known_window_rows_launch(rows,static_cast<Impl*>(object)->gdn_config,true);
            }});
        if(!window.qsa_rows_steps) return;
        qsa_config.model=model; qsa_config.activation=config.activation;
        qsa_config.prefetch_q8_input=config.prefetch_q8_qsa_input;
        qsa_config.prefetch_eligible_layers=config.qsa_input_prefetch_layers;
        qsa_config.prefetch_stats=config.qsa_input_prefetch_stats;
        qsa_config.wave8_q8_output=config.wave8_q8_qsa_output;
        qsa_config.dense_a8_projections=config.dense_a8;
        qsa_config.dense_trellis_projections=numerical_profile_dense_trellis(config.numerical_profile);
        qsa_config.capability_prompt_f16=capability_f16(kFastPrefillCapQsa);
        qsa_config.prefill_q8_bf16 = qsa_config.capability_prompt_f16 && capability_f16(kFastPrefillCapQ8Bf16);
        qsa_config.dense_f16_prefill=(config.fast_prefill_components & kFastPrefillDense) != 0U ||
            qsa_config.capability_prompt_f16;
        qsa_config.dense_g64_prefill=(config.fast_prefill_components & kFastPrefillDense8) != 0U;
        qsa_config.qsa_prefill_eight_heads=(config.fast_prefill_components & kFastPrefillQsaEightHeads) != 0U &&
            model.attention_kv_storage == AttentionKvStorage::bf16;
        qsa_config.qsa_fast_prefill=(config.fast_prefill_components & kFastPrefillQsa) != 0U;
        qsa_config.qsa_fast_int8=config.qsa_fast_int8;
        if(!prefill) {
            qsa_config.committed_pool=resources.qsa_committed_pool;
            const char* pool=::strix::levers::raw("STRIX_QKERN_QSA_PERSISTENT");
            if(!qsa_config.committed_pool && pool && pool[0]=='1')
                qsa_config.window_pool=make_hip_qsa_window_pool(strix::envcfg::flag("STRIX_QSA_WINDOW_POOL_BF16",false));
        }
        if(prefill && prefill->external_qsa_score_bytes) {
            qsa_config.exact_score_owner=make_hip_qsa_exact_score_owner(model.effective_max_positions(),
                prefill->qsa_score_ring_workspace_bytes,scope.stream,scratch.allocation_generation,prefill->qsa_score_ring_rows);
        }
        qsa_fallback=qsa_config;
        qsa_fallback.prefetch_q8_input=false; qsa_fallback.prefetch_eligible_layers.clear();
        // One entry per QSA variant actually selected (layers may differ in indexer format).
        for(std::size_t i=0;i<window.mode.size();++i) {
            if(window.mode[i]!=KnownWindowStepMode::qsa_rows) continue;
            const auto variant=window.r2_variant[i];
            if(std::any_of(rows_entries.begin(),rows_entries.end(),[&](const auto& e){return e.variant==variant;})) continue;
            rows_entries.push_back({variant,this,
            [](std::span<const ExecutionDispatchContext> rows,void* object) {
                const auto& self=*static_cast<Impl*>(object);
                indexed_attention_known_window_rows_preflight(rows,self.qsa_for(rows));
            },
            [](std::span<const ExecutionDispatchContext> rows,void* object) {
                const auto& self=*static_cast<Impl*>(object);
                indexed_attention_known_window_rows_launch(rows,self.qsa_for(rows));
            }});
        }
    }
    void setup_routed_union() {
        const auto& workspace=routed_workspace.memory;
        if(!window.routed_expert_union_steps) {
            if(routed_workspace.owner || !empty(workspace))
                throw std::invalid_argument("unused known-window routed union workspace");
            return;
        }
        // Either the A8 / Q5_1 union profile or the exact grouped profile without A8 (moe_exact_window_rows_profile:
        // moe-wave-rows D1 serial chain, no A8 arithmetic configured).
        HipMoeExpertsLauncherConfig probe{};
        probe.activation=config.activation; probe.q4k_a8g32_gate_up=config.q4k_a8g32_gate_up;
        probe.q5k_a8g32_gate_up=config.q5k_a8g32_gate_up; probe.a8_down_q51=config.a8_down_q51; probe.a8_down_q80=config.a8_down_q80;
        probe.grouped_exact_q51_down=config.grouped_exact_q51_down; probe.q51_slot_parallel_down=config.q51_slot_parallel_down;
        // moe-wave-rows is the decode-step form: where the prefill plan binds the grouped workspace, the prompt rows run
        // the grouped chain (block-GEMV arithmetic, which wave rows reproduces bitwise) and the window drops wave rows.
        const bool grouped=prefill && prefill->exact_grouped_moe.chunk_rows;
        const bool window_wave_rows=config.moe_wave_rows && !grouped;
        probe.wave_rows=window_wave_rows; probe.deferred_moe_status=config.deferred_moe_status;
        const bool exact=moe_exact_window_rows_profile(probe) && (window_wave_rows || grouped);
        if (grouped && !exact)
            throw std::invalid_argument("known prefill grouped MoE workspace requires the exact block-GEMV profile");
        if((!exact && (!config.q4k_a8g32_gate_up || !config.grouped_exact_q51_down ||
            !config.q51_slot_parallel_down)) || !config.deferred_moe_status || !routed_workspace.owner ||
            workspace.execution_identity!=execution_identity() ||
            !workspace.arena_base || workspace.arena_base%256U || !workspace.allocation_generation ||
            workspace.arena_bytes!=window.routed_union_workspace_bytes() ||
            workspace.arena_bytes>std::numeric_limits<std::uintptr_t>::max()-workspace.arena_base)
            throw std::invalid_argument("known-window routed union requires its exact retained extra workspace and configured serial policy");
        status_disjoint(workspace.arena_base,workspace.arena_bytes);
        routed_config.hidden_size=u32(model.hidden_size);
        routed_config.intermediate_size=u32(model.moe_intermediate_size);
        routed_config.expert_count=u32(model.num_experts);
        routed_config.top_k=u32(window.geometry.top_k);
        routed_config.expansion=config.moe_expansion;
        routed_config.activation=config.activation;
        routed_config.q4k_a8g32_gate_up=config.q4k_a8g32_gate_up;
        routed_config.batched_slot_activation=config.batched_moe_activation;
        routed_config.grouped_exact_q51_down=config.grouped_exact_q51_down;
        routed_config.q51_slot_parallel_down=config.q51_slot_parallel_down;
        routed_config.deferred_moe_status=config.deferred_moe_status;
        routed_config.a8_down_q51=config.a8_down_q51;
        routed_config.a8_down_q80=config.a8_down_q80;
        routed_config.q5k_a8g32_gate_up=config.q5k_a8g32_gate_up;
        routed_config.wave_rows=window_wave_rows;
        routed_config.h32_stage=config.moe_h32_stage && !prefill;
        if (grouped) {
            const auto& layout = prefill->exact_grouped_moe;
            const auto offset = prefill->arena.physical.total_bytes - layout.bytes;
            const auto base = scratch.arena_base + offset;
            if (base % moe_core::exact_grouped_workspace_alignment)
                throw std::invalid_argument("known prefill grouped MoE workspace is not aligned");
            exact_serial = {base, layout.bytes, layout.chunk_rows};
        }
        // fast-prefill-f16wmma-v1 moe component: T-row prefill blocks run the routed MoE in FP16 WMMA.
        routed_config.prefill_f16wmma=(config.fast_prefill_components & kFastPrefillMoe) != 0U;
        routed_config.prefill_moe_route_bf16=(config.fast_prefill_components & kFastPrefillMoeRouteBF16) != 0U;
        routed_config.prompt_kquant_wmma=(config.fast_prefill_components & kFastPrefillMoeKQuant) != 0U;
        routed_config.a8_envelope_min_rows=prefill?prefill->a8_envelope_min_rows:0U;
        routed_config.prompt_kquant_bf16_code=(config.fast_prefill_components & kFastPrefillMoeBf16Code) != 0U;
        routed_config.prompt_kquant_bf16_activation=(config.fast_prefill_components & kFastPrefillMoeKQuantBf16Activation) != 0U;
        routed_config.prompt_kquant_bf16_activation_da16=routed_config.prompt_kquant_bf16_activation &&
            (config.fast_prefill_components & kFastPrefillMoeKQuantBf16ActivationDa16) != 0U;
        routed_config.prompt_kquant_wmma_bf16=(config.fast_prefill_components & kFastPrefillMoeKQuantBF16) != 0U;
        routed_config.prompt_moe_h32=routed_config.prompt_kquant_wmma &&
            (config.fast_prefill_components & kFastPrefillMoeH32Image) != 0U;
        // The pack prompt binding (strix/moe_rot_lut_prompt_plan.hpp; opt-in, default off): a layer of a bound rot-lut
        // pack runs its full-T prompt step from the pack on the envelope's tile, whatever the K-quant selection.
        static const bool rot_lut_prompt=strix::envcfg::flag("STRIX_ROT_LUT_PREFILL", false, strix::EnvFlagMatch::exact);
        routed_config.prompt_rot_lut=rot_lut_prompt;
#if defined(STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME)
        // Its scratch and pools for the full-T rows, reserved here under the setup guard (the steps only check them).
        // A scoped A8 envelope plan whose T is below the scope never runs the envelope: nothing to reserve.
        if((routed_config.prompt_kquant_wmma || routed_config.prompt_rot_lut) && prefill && prefill->logical_rows>=16U &&
           (routed_config.prompt_rot_lut || !prefill->a8_envelope_union || known_prefill_a8_envelope_runs(*prefill)) &&
           (routed_config.prompt_rot_lut ||
            kquant_prompt_runtime_admitted(window.h32_routed_union, strix::q4k_a8_runtime_enabled())) &&
           moe_q4k_a8::kquant_f16_geometry_supported({routed_config.hidden_size,routed_config.intermediate_size,
               routed_config.expert_count,routed_config.top_k}))
            guard.run([&] { moe_q4k_a8::known_rows::reserve_kquant_prompt(prefill->logical_rows,routed_config.hidden_size,
                routed_config.intermediate_size,routed_config.expert_count,routed_config.top_k,
                routed_config.prompt_kquant_wmma_bf16 && !config.request_scoped_moe_route_bf16,
                // Rot-lut writes FP32 slots and DA16 can fall back to FP32 h on a per-call decline.
                moe_rot_lut_prompt::reserve_compact_activation(routed_config.prompt_rot_lut,
                    routed_config.prompt_kquant_bf16_activation && !routed_config.prompt_kquant_bf16_activation_da16)); });
        // The integer W4A4 body of that step (shared expert GEMM table): its workspace for one pass of prompt rows.
        // The same body rides the fast-prefill MoE (prefill_f16wmma), whose calls carry up to the whole block of rows.
        routed_config.prompt_moe_w4a4=(routed_config.prompt_kquant_wmma||routed_config.prefill_f16wmma)&&
            (config.fast_prefill_components & kFastPrefillMoeW4a4Variant) != 0U;
        if(strix::q4k_a8_runtime_enabled() && routed_config.prompt_moe_w4a4 && prefill && prefill->logical_rows>=16U &&
           moe_core::grouped_iu4_g64::supported(routed_config.hidden_size,routed_config.intermediate_size))
            guard.run([&] { moe_q4k_a8::known_rows::reserve_prefill_w4a4(
                routed_config.prefill_f16wmma ? (prefill->logical_rows+7U)/8U*8U :
                std::min(moe_q4k_a8::known_rows::kquant_prompt_pass_rows()+16U,
                    (prefill->logical_rows+7U)/8U*8U),
                routed_config.hidden_size,routed_config.intermediate_size,routed_config.expert_count,routed_config.top_k); });
#endif
        // An inert spec (cap >= top_k) resolves off: it must not decline the K-quant envelope or re-route WMMA.
        routed_config.prefill_moe_route_prune=moe_core::route_prune_for_top_k(prefill_route_prune_active(),routed_config.top_k);
        routed_config.q4k_a8_stats=config.q4k_a8_stats;
        routed_config.q4k_a8_quiescence=std::make_shared<HipSetupQuiescenceGuard>();
        for(std::size_t i=0;i<window.mode.size();++i)
            if(window.mode[i]==KnownWindowStepMode::routed_expert_union)
                last_union_layer=serial.execution.steps[i].layer.value();
        const bool a8=config.a8_down_q51 || config.a8_down_q80;
        const auto variant=a8 ? (window.logical_rows==2U?KnownWindowR2Variant::routed_a8_union_rows2_v1:
            window.logical_rows==4U?KnownWindowR2Variant::routed_a8_union_rows4_v1:KnownWindowR2Variant::routed_a8_union_rows8_v1) :
            window.logical_rows==2U?KnownWindowR2Variant::routed_q51_union_rows2_v1:
            window.logical_rows==4U?KnownWindowR2Variant::routed_q51_union_rows4_v1:KnownWindowR2Variant::routed_q51_union_rows8_v1;
        rows_entries.push_back({variant,this,
            [](std::span<const ExecutionDispatchContext> rows,void* object) {
                const auto& self=*static_cast<Impl*>(object);
                moe_experts_known_window_rows_preflight(rows,self.routed_config,self.routed_workspace,self.exact_serial);
            },
            [](std::span<const ExecutionDispatchContext> rows,void* object) {
                const auto& self=*static_cast<Impl*>(object);
                moe_experts_known_window_rows_launch(rows,self.routed_config,self.routed_workspace,self.active_rows,self.exact_serial);
            }});
    }
    const HipHyperMixLauncherConfig& hyper_for(std::span<const ExecutionDispatchContext> rows) const {
        if (!rows[0].kernel_id) throw std::invalid_argument("known-window HC row has no serial kernel id");
        return rows[0].kernel_id->ends_with(lane_chain_hyper_output_suffix) ? hyper_config : hyper_fallback;
    }
    void setup_hyper_rows() {
        if(!window.hyper_mix_rows_steps) return;
        hyper_config.hidden_size=u32(model.hidden_size); hyper_config.hc_count=u32(model.hc_count);
        hyper_config.lowrank=u32(model.hc_lowrank); hyper_config.rms_epsilon=static_cast<float>(model.rms_norm_epsilon);
        hyper_config.activation=config.activation; hyper_config.parallel=config.parallel_hyper_mix;
        hyper_config.staged_projections=config.staged_hyper_projections; hyper_config.fused_injection=config.fused_staged_hyper_mix;
        hyper_config.typed_projection=config.typed_hyper_projection; hyper_config.prefetch_rows=config.prefetch_typed_hyper_rows;
        hyper_config.prefetch_q8_output=config.prefetch_q8_hyper_output; hyper_config.lane_chain_output=config.lane_chain_hyper_output;
        hyper_config.splitk_projection=hc_geometries::splitk_launcher(config.splitk_hyper_projection,config.splitk_hyper_rows_eager,model.hidden_size,model.hc_count,model.hc_lowrank); hyper_config.splitk_projection_fp64=config.splitk_hyper_projection_fp64;
        hyper_config.splitk_deferred_norm=config.splitk_deferred_norm;
        hyper_config.q8_injection=config.hc_q8_injection; // Q8_0 injection rows: rows_batched_typed_hyper_projection_kernel<.., 8>
        hyper_config.prefetch_hc_projection_next_tile=config.prefetch_hc_projection_next_tile;
        // The single-row binding's lane-chain projection (catalog with_ext) reaches the window rows too
        // (rows_lane_chain_projection_eligible); validate_config admits it only beside the typed form without split-K,
        // next-tile or deferred norm, which the window can enable on its own.
        hyper_config.lane_chain_projection=config.hc_lane_chain_projection && hyper_config.typed_projection &&
            !hyper_config.splitk_projection && !hyper_config.prefetch_hc_projection_next_tile &&
            !hyper_config.splitk_deferred_norm;
        hyper_config.arithmetic_stats=config.arithmetic_stats;
        // The capability route's HC bit only hands the fast WMMA forms to the launcher, which admits them by its own
        // fast-geometry list and split-K wide rows (else the generic HC path, unchanged).
        hyper_config.fast_prefill_wmma=(config.fast_prefill_components & kFastPrefillHc) != 0U ||
            capability_f16(kFastPrefillCapHc);
        // Decode cohorts take the bit-changing prompt WMMA forms only in a FAST or TURBO run (STRIX_HC_COHORT_WMMA).
        hyper_config.cohort_wmma_tier=config.product_tier_fast;
        hyper_config.prefill_q8_bf16 = capability_f16(kFastPrefillCapHc) && capability_f16(kFastPrefillCapQ8Bf16);
        hyper_config.prefill_hc_recompute_default = prefill.has_value() && config.prefill_hc_recompute_default;
        if (prefill.has_value() && hyper_config.fast_prefill_wmma) {
            HipLaunchScope launch_scope(scope);
            if (capability_f16(kFastPrefillCapHcDownI8))
                hyper_config.prefill_down_i8 = prepare_hyper_mix_down_i8(resources, hyper_config, prefill->logical_rows);
            hyper_config.prefill_weight_bank = prepare_hyper_mix_prefill_weights(resources, hyper_config, prefill->logical_rows);
        }
        hyper_fallback=hyper_config; hyper_fallback.lane_chain_output=false;
        rows_entries.push_back({window.logical_rows==2U?KnownWindowR2Variant::hyper_mix_rows2_v1:
            window.logical_rows==4U?KnownWindowR2Variant::hyper_mix_rows4_v1:KnownWindowR2Variant::hyper_mix_rows8_v1,this,
            [](std::span<const ExecutionDispatchContext> rows,void* object) {
                const auto& self=*static_cast<Impl*>(object);
                hyper_mix_known_window_rows_preflight(rows,self.hyper_for(rows));
            },
            [](std::span<const ExecutionDispatchContext> rows,void* object) {
                const auto& self=*static_cast<Impl*>(object);
                hyper_mix_known_window_rows_launch(rows,self.hyper_for(rows));
            }});
    }
    GdnRowSpanControl* gdn_control() const noexcept { return static_cast<GdnRowSpanControl*>(gdn_deferred->control.get()); }
    void bind_deferred() {
        void* device_control=nullptr;
        hip_check(hipHostGetDevicePointer(&device_control,gdn_deferred->control.get(),0),"deferred GDN control device view");
        gdn_row_span_config.retained=gdn_deferred->retained.get();
        gdn_row_span_config.control=static_cast<const GdnRowSpanControl*>(device_control);
    }
    void setup_deferred() {
        if(window.gdn_deferred_rows_steps) {
            const auto per_layer=gdn_row_span_retained_bytes(model);
            const auto bytes=per_layer*static_cast<std::uint64_t>(model.gdn_layers);
            gdn_deferred=std::make_shared<DeferredGdn>();
            void* retained=nullptr; void* control=nullptr;
            guard.run([&] {
                hip_check(hipMalloc(&retained,bytes),"allocate deferred GDN retained rows");
                gdn_deferred->retained.reset(retained);
                hip_check(hipHostMalloc(&control,sizeof(GdnRowSpanControl),hipHostMallocMapped|hipHostMallocCoherent),
                    "allocate deferred GDN control");
                gdn_deferred->control.reset(control);
            });
            *gdn_control()=GdnRowSpanControl{};
            gdn_row_span_config.gdn=gdn_config; gdn_row_span_config.retained_bytes=bytes;
            bind_deferred();
            const auto variant=window.logical_rows==2U?KnownWindowR2Variant::gdn_deferred_rows2_v1:
                window.logical_rows==4U?KnownWindowR2Variant::gdn_deferred_rows4_v1:KnownWindowR2Variant::gdn_deferred_rows8_v1;
            rows_entries.push_back({variant,this,
                [](std::span<const ExecutionDispatchContext> rows,void* object) {
                    gdn_row_span_rows_preflight(rows,static_cast<Impl*>(object)->gdn_row_span_config);
                },
                [](std::span<const ExecutionDispatchContext> rows,void* object) {
                    auto& self=*static_cast<Impl*>(object);
                    gdn_row_span_rows_launch(rows,self.gdn_row_span_config);
                    self.remember_gdn_layer(rows[0]);
                }});
        }
        if(window.ple_rows_steps) {
            ple_window=prefill ? std::make_unique<HipPleKnownWindow>(model,config.activation,prefill->logical_rows,true,&resources) :
                std::make_unique<HipPleKnownWindow>(model,config.activation,window.logical_rows);
            rows_entries.push_back({KnownWindowR2Variant::ple_rows_host_staged_v1,this,
                [](std::span<const ExecutionDispatchContext> rows,void* object) {
                    static_cast<Impl*>(object)->ple_window->preflight(rows);
                },
                [](std::span<const ExecutionDispatchContext> rows,void* object) {
                    auto& self=*static_cast<Impl*>(object);
                    if (self.pair_execution && self.pair_execution->replay && dist::lockstep::WindowFrontier::get())
                        self.ple_window->enqueue_staged_verify();
                    else self.ple_window->launch(rows,self.resident_row_tokens());
                }});
        }
    }
    void remember_gdn_layer(const ExecutionDispatchContext& row) {
        for(const auto& known:gdn_commit_rows) if(known.layer==row.layer) return;
        gdn_commit_resources.push_back(*row.resources);
        auto copy=row; copy.resources=&gdn_commit_resources.back();
        gdn_commit_rows.push_back(copy);
    }
    bool supports_empty_slot_commit() const noexcept {
        return !prefill && !ple_window && gdn_deferred &&
            window.gdn_deferred_rows_steps == model.gdn_layers;
    }
    // The forward already applied any previously kept GDN operands. Publish only
    // this window's retained prefix for the next forward or flush_deferred.
    void commit_prefix(std::uint32_t n_keep,const GdnRowSpanControl* planned) {
        if(n_keep>window.logical_rows || (n_keep==0U && !supports_empty_slot_commit()))
            throw std::invalid_argument("known-window prefix commit outside the window");
        if(gdn_deferred) {
            const auto expected=recur::commit_gdn_slot_prefix(*gdn_control(),n_keep);
            if(planned && (planned->pending_rows!=expected.pending_rows || planned->pending_slot!=expected.pending_slot))
                throw std::logic_error("MTP device acceptance GDN plan differs from the current retained bank");
            *gdn_control()=planned?*planned:expected;
            gdn_deferred->pending=n_keep!=0U;
        }
        if(ple_window) ple_window->commit(n_keep,scope.stream);
        if(n_keep==0U) invalidate_hip_qsa_window_pool(qsa_config.window_pool);
    }
    // Applies pending GDN rows to the session state before any serial GDN token.
    void flush_deferred() {
        if(!gdn_deferred || !gdn_deferred->pending) return;
        if(gdn_commit_rows.size()!=static_cast<std::size_t>(model.gdn_layers))
            throw std::logic_error("deferred GDN flush has not observed every GDN layer");
        {
            const HipLaunchScope active(scope);
            // One launch per layer, or the multi-layer persistent commit (STRIX_GDN_COMMIT_SPANS=1), same state bytes.
            gdn_row_span_commit_layers_launch({gdn_commit_rows.data(),gdn_commit_rows.size()},gdn_row_span_config);
        }
        hip_check(hipStreamSynchronize(scope.stream),"complete deferred GDN commit");
        gdn_control()->pending_rows=0; gdn_deferred->pending=false;
    }
    void discard_deferred() {
        invalidate_hip_qsa_window_pool(qsa_config.window_pool);
        if(!gdn_deferred || !gdn_deferred->pending) return;
        hip_check(hipStreamSynchronize(scope.stream),"discard deferred GDN rows fence");
        gdn_control()->pending_rows=0; gdn_deferred->pending=false;
    }
    void share_deferred(const Impl& primary) {
        if(!window.gdn_deferred_rows_steps || !primary.gdn_deferred || failed || primary.failed ||
            !gdn_commit_rows.empty() || gdn_deferred->pending ||
            gdn_row_span_config.retained_bytes!=primary.gdn_row_span_config.retained_bytes ||
            primary.resources.session_state_memory!=resources.session_state_memory)
            throw std::invalid_argument("known-window deferred sharing requires fresh deferred owners of one session");
        if(primary.gdn_deferred==gdn_deferred) return;
        gdn_deferred=primary.gdn_deferred;
        bind_deferred();
        preflight_memo.clear(); static_preflight_memo.clear(); recipe_memo.clear(); preflight_slots.clear();
        rows_binding_cache.clear();
    }
    void setup_head_rows() {
        if(!window.lm_head_rows_steps) return;
        head_config.hidden_size=u32(model.hidden_size); head_config.vocab_size=u32(model.vocab_size);
        head_config.input=config.activation; head_config.virtual_q8_wave=config.virtual_q8_lm_head;
        head_config.prefetch_q8_wave=config.prefetch_q8_lm_head; head_config.wave8_q8_wave=config.wave8_q8_lm_head;
        // STRIX_LM_HEAD_ROWS_LEAN=1|2: lean rows head (1 or 2 logits per wave) with the greedy
        // partials fused (STRIX_LM_HEAD_ROWS_GREEDY=0 keeps the separate greedy pass).
        static const std::uint32_t lean=[]{const char* v=::strix::qpf2k::raw("STRIX_LM_HEAD_ROWS_LEAN");
            return v&&(v[0]=='1'||v[0]=='2')?static_cast<std::uint32_t>(v[0]-'0'):0U;}();
        head_config.rows_lean=qpf2k::suppressed(qpf2k::Item::rows_lean)?0U:lean;
        // The A8 WMMA cohort head changes bits: only a window of a run whose resolved product tier is FAST or TURBO
        // (HipLauncherCatalogConfig::product_tier_fast, from the shared profile resolver) may admit it, and only with
        // STRIX_LM_HEAD_COHORT_A8_WMMA=1. A cohort admits the wide head only when every member agrees (cohort_wide_step).
        head_config.cohort_rows_a8_wmma=config.product_tier_fast;
        const bool tiered = core::tiered_head::resolve().enabled;
        const bool screen_allowed = !mtp_logits_digest_enabled() && !mtp_step_logits_digest_enabled() &&
                                    !mtp_logits_dump_enabled() && !prompt_terminal_digest_enabled();
        const bool screen_requested = screen_allowed && !tiered &&
                                      strix::envcfg::flag("STRIX_QWEN_PREFIX_SCREENED_LM_HEAD", false);
        if(!screened_head && screen_allowed && (config.product_tier_fast || tiered) && config.prefetch_q8_lm_head &&
            config.activation==HipActivationStorage::bf16) {
            const bool screen_on=screen_requested && core::screened_head_plan::enabled();
            if((tiered || screen_on) && resources.model_manifest && resources.model_weights) {
                for(std::size_t ti=0;ti<resources.model_manifest->tensors.size();++ti) {
                    const auto& mt=resources.model_manifest->tensors[ti];
                    if(mt.role!=TensorRole::output_head || mt.ggml_type!=8) continue;
                    if(ti>=resources.model_weights->tensors.size()) break;
                    const auto& rt=resources.model_weights->tensors[ti];
                    if(!runtime_tensor_gpu_visible(rt.storage) || rt.address==0) continue;
                    const auto q8_row_bytes=mt.byte_size/model.vocab_size;
                    const unsigned max_lanes=window.logical_rows;
                    if (tiered && (max_lanes > core::tiered_head::max_lanes ||
                        !core::hip_screened_head::tiered_prefetch_supported(reinterpret_cast<const void*>(rt.address),
                            mt.byte_size, u32(model.hidden_size), u32(model.vocab_size)))) break;
                    try {
                        auto screen=std::make_unique<core::hip_screened_head::ResidentScreen>(
                            reinterpret_cast<const std::uint8_t*>(rt.address),
                            q8_row_bytes,u32(model.vocab_size),u32(model.hidden_size),
                            0.0F,scope.stream,core::screened_head_plan::kQ8PlaneBits,max_lanes,
                            tiered ? core::tiered_head::Order::q8_prefetch8 : core::tiered_head::Order::dense16);
                        if(screen && screen->usable()) {
                            const auto fp32_bytes=std::size_t{max_lanes}*model.hidden_size*sizeof(float);
                            void* fp32_mem=nullptr;
                            hip_check(hipMalloc(&fp32_mem,fp32_bytes),"allocate screened head FP32 scratch");
                            screened_fp32_scratch.reset(fp32_mem);
                            screened_fp32_stride=u32(model.hidden_size);
                            screened_head=std::move(screen);
                        }
                    } catch(...) { (void)hipGetLastError(); }
                    break;
                }
            }
        }
        if (screen_requested)
            std::fprintf(stderr, "qwen window screened head rows=%u resident=%u\n",
                static_cast<unsigned>(window.logical_rows), screened_head ? 1U : 0U);
        const auto variant=window.logical_rows==2U?KnownWindowR2Variant::lm_head_q8_prefetch8_rows2_v1:
            window.logical_rows==4U?KnownWindowR2Variant::lm_head_q8_prefetch8_rows4_v1:KnownWindowR2Variant::lm_head_q8_prefetch8_rows8_v1;
        rows_entries.push_back({variant,this,
            [](std::span<const ExecutionDispatchContext> rows,void* object) {
                lm_head_known_window_rows_preflight(rows,static_cast<Impl*>(object)->head_config);
            },
            [](std::span<const ExecutionDispatchContext> rows,void* object) {
                const auto& self=*static_cast<Impl*>(object);
                if (!self.prefill)
                    dist::lockstep::LogitWitness::record(true, static_cast<unsigned>(rows.size()), hip_execution_stream(),
                        [&](unsigned r) { return resolve_dispatch_read(rows[r], 0); });
                if(auto* binding=dist::lockstep::ExecutionScope::checked(hip_execution_stream())) {
                    if(!self.greedy_replies || rows.size()>8U) throw std::invalid_argument("unsupported split head window");
                    std::array<const void*,8> input{};
                    for(std::size_t r=0;r<rows.size();++r) {
                        const auto row=resolve_dispatch_read(rows[r],0);
                        if(row.bytes<2ULL*binding->routed.width) throw std::invalid_argument("undersized split head row");
                        input[r]=reinterpret_cast<const void*>(row.address);
                    }
                    binding->greedy(std::span(input).first(rows.size()),self.greedy_replies);
                    return;
                }
                if(self.screened_head && self.screened_head->usable() && self.greedy_replies &&
                    self.screened_fp32_scratch) {
                    const auto stream=strix::hip_execution_stream();
                    const auto w=self.head_config.hidden_size;
                    const auto n=static_cast<unsigned>(rows.size());
                    const unsigned blk=(w+255U)/256U;
                    for(unsigned r=0;r<n;++r) {
                        const auto hid=resolve_dispatch_read(rows[r],0);
                        auto* fp32_row=static_cast<float*>(self.screened_fp32_scratch.get())+
                            std::size_t{r}*self.screened_fp32_stride;
                        hipLaunchKernelGGL(screened_bf16_to_fp32_kernel,dim3(blk),dim3(256),0,stream,
                            reinterpret_cast<const std::uint16_t*>(hid.address),fp32_row,w);
                    }
                    const auto rc=self.screened_head->enqueue_lanes(
                        static_cast<const float*>(self.screened_fp32_scratch.get()),
                        n,self.screened_fp32_stride,self.greedy_replies,stream);
                    if(rc==hipSuccess) return;
                    if (self.screened_head->tiered()) hip_check(rc, "tiered head enqueue");
                }
                static const bool fused=strix::envcfg::flag("STRIX_LM_HEAD_ROWS_GREEDY", true);
                if(self.greedy_replies && self.head_config.rows_lean && fused) {
                    lm_head_known_window_rows_launch_greedy(rows,self.head_config,self.greedy_partials,self.greedy_replies);
                    return;
                }
                const HipLmHeadGreedyRows greedy{rows,self.greedy_partials,self.greedy_replies};
                lm_head_rows_with_greedy(rows,self.head_config,
                    std::span<const HipLmHeadGreedyRows>(&greedy,self.greedy_replies?1U:0U));
            }});
    }
    void attach_greedy_rows(ExecutionBufferAddress partials,HipGreedyRowsReply* replies) {
        if(executing || failed || prefill || !window.lm_head_rows_steps || !replies ||
            partials.bytes<hip_greedy_rows_scratch_bytes(window.logical_rows,u32(model.vocab_size)))
            throw std::invalid_argument("known-window greedy rows require an idle multi-row head window and sized scratch");
        status_disjoint(partials.address,partials.bytes);
        greedy_partials=partials; greedy_replies=replies;
    }
    void setup_router_elementwise_rows() {
        route_config.hidden_size=u32(model.hidden_size); route_config.expert_count=u32(model.num_experts);
        route_config.top_k=u32(window.geometry.top_k); route_config.activation=config.activation;
        route_config.expansion=config.moe_expansion;
        route_config.normalize_selected=model.norm_topk_probability;
        route_config.parallel_projection=config.parallel_moe_router; route_config.staged_logits=config.staged_moe_router_logits;
        route_config.ranked_topk=config.ranked_moe_router_topk; route_config.wave_topk=config.wave_moe_router_topk;
        route_config.wave_manifest_admission=config.wave_router_manifest_admission;
        route_config.shared_router_gate=config.shared_router_gate;
        route_config.router_fast_prefill=(config.fast_prefill_components & kFastPrefillRouter) != 0U;
        // router-bf16-wmma-v1 (kFastPrefillCapRouter): the capability prompt route's prefill tiles take the same BF16 WMMA
        // router logits, rows-major-paired raster (both expert blocks of a row block back to back: one A read from DRAM).
        if (capability_f16(kFastPrefillCapRouter) && route_config.expansion == strix::moe::Expansion{}) {
            route_config.router_fast_prefill = true;
            route_config.router_wmma_raster = true;
        }
        elementwise_config.hidden_size=u32(model.hidden_size); elementwise_config.hc_count=u32(model.hc_count);
        elementwise_config.activation=config.activation;
        rows_entries.push_back({KnownWindowR2Variant::moe_route_rows_v1,this,
            [](std::span<const ExecutionDispatchContext> rows,void* object) {
                moe_route_known_window_rows_preflight(rows,static_cast<Impl*>(object)->route_config);
            },
            [](std::span<const ExecutionDispatchContext> rows,void* object) {
                moe_route_known_window_rows_launch(rows,static_cast<Impl*>(object)->route_config);
            }});
        rows_entries.push_back({KnownWindowR2Variant::moe_combine_rows_v1,this,
            [](std::span<const ExecutionDispatchContext> rows,void* object) {
                moe_combine_known_window_rows_preflight(rows,static_cast<Impl*>(object)->elementwise_config);
            },
            [](std::span<const ExecutionDispatchContext> rows,void* object) {
                moe_combine_known_window_rows_launch(rows,static_cast<Impl*>(object)->elementwise_config);
            }});
        rows_entries.push_back({KnownWindowR2Variant::inject_rows_v1,this,
            [](std::span<const ExecutionDispatchContext> rows,void* object) {
                inject_known_window_rows_preflight(rows,static_cast<Impl*>(object)->elementwise_config);
            },
            [](std::span<const ExecutionDispatchContext> rows,void* object) {
                inject_known_window_rows_launch(rows,static_cast<Impl*>(object)->elementwise_config);
            }});
    }
    // STRIX_QPF2K_SCHED bit 2 (tiled prefill, pf route): a headless block followed by another block of this owner ends
    // without a host fence. Its completion reads land in a pinned slot behind an event; their checks run when the next
    // block of this owner completes (after waiting for that event), before that block publishes anything. The last
    // block of a prompt always fences. One deferred block at most.
    struct DeferredCompletion {
        q51_known_rows::Summary summary{};
        DeferredMoeFirstError status{};
        std::uint32_t rows_done = 0;
    };
    DeferredCompletion* deferred_slots = nullptr;
    // Pinned host copy of a wide cohort union summary, read on this (lead) owner's stream before it completes.
    q51_known_rows::Summary* wide_union_host = nullptr;
    // STRIX_SERVE_CYCLE_PACK: the lead owner's per-cycle completion pack (created on first packed cycle).
    std::unique_ptr<session::CyclePack> cycle_pack;
    // Default release scope: a polled deferred block still takes the native wait.
    static constexpr unsigned deferred_event_flags = hipEventDisableTiming;
    std::array<hipEvent_t, 2> deferred_events{};
    int deferred_pending = -1;
    unsigned deferred_next = 0;
    bool defer_current = false;
    std::uint64_t deferred_blocks = 0, deferred_checked = 0;
    const void* completion_union_source(std::uint32_t prefill_rows_done) {
        return reinterpret_cast<const void*>(full_prefill_union()?prefill_union(prefill_rows_done).memory.arena_base:routed_workspace.memory.arena_base);
    }
    std::uint32_t completion_prefill_rows() const {
        return full_prefill_union()?(prefill_union_rows?prefill_union_rows:prefill->logical_rows):0U;
    }
    void enqueue_completion_reads(q51_known_rows::Summary* summary, DeferredMoeFirstError* status, std::uint32_t prefill_rows_done) {
        if(window.routed_expert_union_steps && !cohort_member)
            hip_check(hipMemcpyAsync(summary,completion_union_source(prefill_rows_done),
                sizeof(*summary),hipMemcpyDeviceToHost,scope.stream),"read latest routed expert union metadata");
        if (config.deferred_moe_status)
            hip_check(hipMemcpyAsync(status,
                reinterpret_cast<const void*>(scope.deferred_moe_status.arena_base), sizeof(*status),
                hipMemcpyDeviceToHost, scope.stream), "read completed known-window deferred status");
    }
    // STRIX_SERVE_CYCLE_PACK: the same completion records as enqueue_completion_reads, as slots of the cycle's pack.
    // The cycle gathers and waits once; complete() then checks these slots without its own copy and fence.
    const q51_known_rows::Summary* packed_summary = nullptr;
    const DeferredMoeFirstError* packed_status = nullptr;
    bool packed_completion = false;
    bool can_pack_completion() const { return !defer_current && deferred_pending < 0; }
    bool plan_packed_completion(session::CyclePackLayout& layout, bool member) const {
        return can_pack_completion() &&
            (!(window.routed_expert_union_steps && !member) || layout.try_add(sizeof(q51_known_rows::Summary))) &&
            (!config.deferred_moe_status || layout.try_add(sizeof(DeferredMoeFirstError)));
    }
    void stage_packed_completion(session::CyclePack& pack) {
        if(!can_pack_completion()) throw std::logic_error("packed cohort completion requires an owner without deferred blocks");
        packed_summary=nullptr;packed_status=nullptr;
        if(window.routed_expert_union_steps && !cohort_member)
            packed_summary=static_cast<const q51_known_rows::Summary*>(pack.add(completion_union_source(completion_prefill_rows()),sizeof(q51_known_rows::Summary)));
        if(config.deferred_moe_status)
            packed_status=static_cast<const DeferredMoeFirstError*>(pack.add(
                reinterpret_cast<const void*>(scope.deferred_moe_status.arena_base),sizeof(DeferredMoeFirstError)));
        packed_completion=true;
    }
    void finish_deferred_completion() {
        if (deferred_pending < 0) return;
        const auto slot = static_cast<unsigned>(deferred_pending);
        hip_check(device::hip_wait_event(deferred_events[slot], device::hip_event_visibility(deferred_event_flags)), "complete deferred known prefill block");
        deferred_pending = -1; ++deferred_checked;
        guard.require_original();
        pending_union_summary = deferred_slots[slot].summary; completion_status = deferred_slots[slot].status;
        check_completion(deferred_slots[slot].rows_done);
    }
    // STRIX_BATCH_SERVICE_MS: the eager loop retains a layer end until every native fold has closed.
    bool prefill_bundle_closed() const {
        if(!prefill_folded.empty() || !folded_steps.empty() || fused_hc_step!=SIZE_MAX || prefill_join_due) return false;
        if(shared_detach && std::any_of(shared_detach->pending.begin(),shared_detach->pending.end(),[](auto p){return p!=0U;})) return false;
#ifdef STRIX_BUILD_KNOWN_WINDOW_DIAGNOSTIC
        if(!qsa_prefill_bundle_closed()) throw std::logic_error("prefill service boundary has an open QSA batch");
#endif
        return true;
    }
    void service_boundary() {
        prefill_service(scope.stream,[&] {
            hip_check(hipStreamSynchronize(scope.stream),"drain prefill service producer");
            finish_deferred_completion();
            if(config.deferred_moe_status) {
                hip_check(hipMemcpy(&completion_status,reinterpret_cast<const void*>(scope.deferred_moe_status.arena_base),sizeof(completion_status),hipMemcpyDeviceToHost),"read service D1");
                check_deferred_moe_status(completion_status);
            }
        });
    }
    void complete() {
        guard.require_original();
        const auto prefill_rows_done=completion_prefill_rows();
        if(packed_completion) {
            // The cycle's pack already fenced this stream (one wait for all owners): check the packed records.
            packed_completion=false;defer_current=false;
            if(packed_summary) pending_union_summary=*packed_summary;
            if(packed_status) completion_status=*packed_status;
            packed_summary=nullptr;packed_status=nullptr;
            check_completion(prefill_rows_done);
            return;
        }
        const bool defer=defer_current && prefill;
        defer_current=false;
        if(defer) {
            if(!deferred_slots) {
                void* p=nullptr;
                hip_check(hipHostMalloc(&p,2U*sizeof(DeferredCompletion),hipHostMallocDefault),"allocate deferred known prefill slots");
                deferred_slots=static_cast<DeferredCompletion*>(p);
                for(auto& e:deferred_events) hip_check(hipEventCreateWithFlags(&e,deferred_event_flags),"create deferred known prefill event");
            }
            // The previous deferred block's checks first (its event precedes this block on the stream).
            finish_deferred_completion();
            const auto slot=deferred_next;deferred_next^=1U;
            deferred_slots[slot].rows_done=prefill_rows_done;
            enqueue_completion_reads(&deferred_slots[slot].summary,&deferred_slots[slot].status,prefill_rows_done);
            hip_check(hipEventRecord(deferred_events[slot],scope.stream),"record deferred known prefill completion");
            deferred_pending=static_cast<int>(slot);++deferred_blocks;
            return;
        }
        enqueue_completion_reads(&pending_union_summary,&completion_status,prefill_rows_done);
        hip_check(device::hip_wait_stream(scope.stream), "complete known-window native stream");
        guard.require_original();
        // A deferred previous block of this owner: its event precedes this block, so it is complete; check it first.
        if (deferred_pending >= 0) {
            const auto mine_summary = pending_union_summary; const auto mine_status = completion_status;
            finish_deferred_completion();
            pending_union_summary = mine_summary; completion_status = mine_status;
        }
        check_completion(prefill_rows_done);
    }
    void check_completion(std::uint32_t prefill_rows_done) {
        if (config.deferred_moe_status) check_deferred_moe_status(completion_status);
        if(full_prefill_union()) {
            // One CSR over all T rows: histogram buckets saturate at 8, batches hold <= 64 assignments.
            const auto& s=pending_union_summary;
            const auto assignments=prefill_rows_done*routed_config.top_k;
            std::uint64_t experts=0,batches=0;
            for(std::uint32_t i=0;i<8U;++i){experts+=s.rows_per_expert_histogram[i];batches+=s.batch_size_histogram[i];}
            // RoutePrune plans the kept assignments only: at least the best one of every row, at most all of them.
            const bool pruned=moe_core::route_prune_for_top_k(prefill_route_prune_active(),routed_config.top_k).active();
            const bool planned=pruned ? s.assignments>=prefill_rows_done && s.assignments<=assignments : s.assignments==assignments;
            if(s.status || s.version!=1U || s.logical_rows!=prefill_rows_done || !planned ||
                !s.touched || s.touched>assignments || s.touched>model.num_experts ||
                s.batches<s.touched || s.batches>assignments || !s.maximum_assignments ||
                s.maximum_assignments>assignments || s.duplicate_assignments>assignments ||
                experts!=s.touched || batches!=s.batches ||
                std::any_of(s.reserved,s.reserved+8U,[](auto v){return v!=0U;}))
                throw std::runtime_error("routed expert union metadata disagrees with its completed prefill");
        } else if(window.routed_expert_union_steps && !cohort_member) {
            const auto& s=pending_union_summary;
            const auto union_rows=active_rows?active_rows:window.logical_rows;
            const auto assignments=union_rows*routed_config.top_k;
            std::uint64_t experts=0,batches=0,batch_assignments=0,unique_row_assignments=0;
            for(std::uint32_t i=0;i<8U;++i) {
                experts+=s.rows_per_expert_histogram[i];
                unique_row_assignments+=static_cast<std::uint64_t>(i+1U)*s.rows_per_expert_histogram[i];
                batches+=s.batch_size_histogram[i];
                batch_assignments+=static_cast<std::uint64_t>(i+1U)*s.batch_size_histogram[i];
                if(i>=window.logical_rows && (s.rows_per_expert_histogram[i] || s.batch_size_histogram[i]))
                    throw std::runtime_error("routed expert union histogram exceeds its admitted row count");
            }
            if(s.status || s.version!=1U || s.logical_rows!=union_rows || s.assignments!=assignments ||
                !s.touched || s.touched>assignments || s.touched>model.num_experts ||
                s.batches<s.touched || s.batches>assignments || !s.maximum_assignments ||
                s.maximum_assignments>assignments || s.duplicate_assignments>assignments ||
                experts!=s.touched || batches!=s.batches || batch_assignments!=assignments ||
                unique_row_assignments+s.duplicate_assignments!=assignments ||
                std::any_of(s.reserved,s.reserved+8U,[](auto v){return v!=0U;}))
                throw std::runtime_error("routed expert union metadata disagrees with its completed window");
        }
    }
    static std::uint64_t capture_identity(std::string_view tag,std::uint64_t previous) {
        std::uint64_t hash=14695981039346656037ULL;
        for(const auto ch:tag){hash^=static_cast<unsigned char>(ch);hash*=1099511628211ULL;}
        for(unsigned shift=0;shift<64U;shift+=8U){hash^=(previous>>shift)&255U;hash*=1099511628211ULL;}
        if(!hash)throw std::logic_error("known-window capture identity is zero");return hash;
    }
    static std::uint64_t captured_recipe(KnownWindowR2Variant variant) {
        std::string_view recipe;
        switch(variant){
        case KnownWindowR2Variant::shared_q8_virtual256_r2_v1: recipe="hip-shared-known-r2-q8virtual256-3proj-f32scalar-r1act-v1";break;
        case KnownWindowR2Variant::gdn_q8_virtual256_r2_v1: recipe="hip-gdn-known-r2-5q8-staged-ordered-core-r1-v1";break;
        case KnownWindowR2Variant::gdn_q8_rows2_f32_gates_r1_v1: recipe="hip-gdn-known-r2-3q8-smallf32-r1-ordered-core-v1";break;
        case KnownWindowR2Variant::shared_q8_virtual256_r4_v1:
        case KnownWindowR2Variant::shared_q8_virtual256_r8_v1: recipe="hip-shared-known-wide-q8virtual256-3proj-f32scalar-r1act-v1";break;
        case KnownWindowR2Variant::gdn_q8_rows4_f32_gates_r1_v1:
        case KnownWindowR2Variant::gdn_q8_rows8_f32_gates_r1_v1: recipe="hip-gdn-known-wide-3q8-smallf32-r1-ordered-core-v1";break;
        case KnownWindowR2Variant::gdn_q8_rows8_q8_gates_r1_v1: recipe="hip-gdn-known-wide-5q8-r1-ordered-core-v1";break;
        case KnownWindowR2Variant::routed_q51_union_rows2_v1:
        case KnownWindowR2Variant::routed_q51_union_rows4_v1:
        case KnownWindowR2Variant::routed_q51_union_rows8_v1: recipe="hip-routed-known-q4ka8-q51-union-dot-orderedslot-v1";break;
        case KnownWindowR2Variant::routed_a8_union_rows2_v1:
        case KnownWindowR2Variant::routed_a8_union_rows4_v1:
        case KnownWindowR2Variant::routed_a8_union_rows8_v1: recipe="hip-routed-known-q4k-q5k-a8-q51-q80-a8down-union-orderedslot-v1";break;
        case KnownWindowR2Variant::hyper_mix_rows2_v1:
        case KnownWindowR2Variant::hyper_mix_rows4_v1:
        case KnownWindowR2Variant::hyper_mix_rows8_v1: recipe="hip-hc-known-rows-typed-q8-r1-ordered-v1";break;
        case KnownWindowR2Variant::qsa_q8_rows2_r1_v1:
        case KnownWindowR2Variant::qsa_q8_rows4_r1_v1:
        case KnownWindowR2Variant::qsa_q8_rows8_r1_v1: recipe="hip-qsa-known-wide-q8-append-all-r1-attend-v1";break;
        case KnownWindowR2Variant::gdn_deferred_rows2_v1:
        case KnownWindowR2Variant::gdn_deferred_rows4_v1:
        case KnownWindowR2Variant::gdn_deferred_rows8_v1: recipe="hip-gdn-row-span-deferred-commit-r1-tree-v1";break;
        case KnownWindowR2Variant::ple_rows_host_staged_v1: recipe="hip-ple-window-host-staged-conv-snapshots-v1";break;
        case KnownWindowR2Variant::qsa_q8_bf16idx_rows2_r1_v1:
        case KnownWindowR2Variant::qsa_q8_bf16idx_rows4_r1_v1:
        case KnownWindowR2Variant::qsa_q8_bf16idx_rows8_r1_v1: recipe="hip-qsa-known-wide-q8-bf16idx-append-all-r1-attend-v1";break;
        case KnownWindowR2Variant::lm_head_q8_prefetch8_rows2_v1:
        case KnownWindowR2Variant::lm_head_q8_prefetch8_rows4_v1:
        case KnownWindowR2Variant::lm_head_q8_prefetch8_rows8_v1: recipe="hip-lm-head-known-rows-q8prefetch8-r1tree-v1";break;
        case KnownWindowR2Variant::moe_route_rows_v1: recipe="hip-route-known-rows-tiled-ascending-chain-r1select-v1";break;
        case KnownWindowR2Variant::moe_combine_rows_v1: recipe="hip-moe-combine-known-rows-r1element-v1";break;
        case KnownWindowR2Variant::inject_rows_v1: recipe="hip-inject-known-rows-r1element-v1";break;
        default:throw std::invalid_argument("known-window capture has no closed native recipe");
        }
        return capture_identity(recipe,static_cast<std::uint32_t>(variant));
    }
    struct CapturedLauncher {
        CompiledStepLauncher delegate;
        HipMtpTargetWindowCapture* capture=nullptr;
    };
    static void capture_preflight(const ExecutionDispatchContext& context,void* object){
        const auto& wrapper=*static_cast<CapturedLauncher*>(object);
        wrapper.delegate.preflight(context,wrapper.delegate.user_data);wrapper.capture->preflight_row(context);
    }
    static void capture_launch(const ExecutionDispatchContext& context,void* object){
        const auto& wrapper=*static_cast<CapturedLauncher*>(object);
        wrapper.capture->preflight_row(context);
        wrapper.delegate.function(context,wrapper.delegate.user_data);
        wrapper.capture->record_row(context);
    }
    // Heap entries never move: observed launcher userdata and plan spans remain stable.
    // A weak key retains only the capture control block, never its GPU owner.
    struct PreparedCapture {
        std::weak_ptr<HipMtpTargetWindowCapture> key;
        HipMtpTargetWindowCapture* address=nullptr;
        std::vector<CompiledLaunchPlan> plans;
        std::vector<const CompiledLaunchPlan*> pointers;
        std::vector<CapturedLauncher> launchers;
        std::array<KnownWindowR2Entry,3> recorded_r2;
        std::vector<KnownWindowRowsEntry> recorded_rows;
        mutable std::map<std::pair<std::size_t, unsigned>, std::uint64_t> programs;
    };
#include "dist/lockstep_window.inc"
    std::vector<std::unique_ptr<PreparedCapture>> prepared_captures;
    bool executing=false;
    // The resident window being executed: its device drafts and, once collected, the actual input tokens.
    const HipMtpResidentDraft* active_resident=nullptr;
    std::array<std::uint32_t,8> active_resident_tokens{};
    spec::MtpResidentDraftCollection active_resident_collection;
    // The resident window's draft proposals, collected once per window (the collector is single-shot). The
    // host waits for the drafter's readiness first: a mid-window consumer (PLE) runs before the target fence.
    std::span<const std::uint32_t> resident_proposals() {
        if(!active_resident) throw std::logic_error("resident proposals outside a resident window");
        return active_resident_collection.take(active_resident->count,
            [&] {hip_check(hipEventSynchronize(active_resident->ready),"wait for MTP resident drafts");},
            [&] {return active_resident->collect();});
    }
    // Actual input tokens of the window rows for a host consumer (the PLE n-gram lookup); empty outside a
    // resident window, where the row contexts carry the actual tokens. A resident window's drafts exist only
    // on the device when the window is enqueued: the first host consumer waits for them here.
    std::span<const std::uint32_t> resident_row_tokens() {
        if(!active_resident) return {};
        const auto proposals=resident_proposals();
        const auto rows=static_cast<std::size_t>(window.logical_rows);
        if(rows<1U || rows>active_resident_tokens.size() || proposals.size()+1U<rows)
            throw std::logic_error("MTP resident window rows exceed the collected drafts");
        std::copy_n(proposals.begin(),rows-1U,active_resident_tokens.begin()+1);
        return std::span<const std::uint32_t>(active_resident_tokens).first(rows);
    }
    struct ResidentWindowFrontier {
        static constexpr std::size_t kMaxPositions = 8U;
        std::uint64_t positions[kMaxPositions];
        std::uint32_t token0;
        std::uint32_t status;
    };
    std::unique_ptr<void, HipHostFree> resident_frontier_host;
    ResidentWindowFrontier* resident_frontier_device = nullptr;
    std::uint64_t resident_frontier_generation = 0U;
    HipMtpWindowGraph resident_graph;
    std::weak_ptr<HipMtpTargetWindowCapture> resident_graph_capture;
    KnownWindowResult resident_graph_receipt;
    void ensure_resident_frontier() {
        if (resident_frontier_host) return;
        void* host = nullptr;
        hip_check(hipHostMalloc(&host, sizeof(ResidentWindowFrontier), hipHostMallocMapped | hipHostMallocCoherent),
            "allocate resident window frontier");
        resident_frontier_host.reset(host);
        *static_cast<ResidentWindowFrontier*>(host) = {};
        void* dev = nullptr;
        hip_check(hipHostGetDevicePointer(&dev, host, 0), "map resident window frontier");
        resident_frontier_device = static_cast<ResidentWindowFrontier*>(dev);
        static std::atomic<std::uint64_t> next_gen{1U};
        resident_frontier_generation = next_gen.fetch_add(1U, std::memory_order_relaxed);
    }
    void prepare_capture(const std::shared_ptr<HipMtpTargetWindowCapture>& capture) {
        if(executing)throw std::logic_error("MTP target capture preparation requires an idle known-window owner");
        // Expired entries are reclaimed only during idle setup, never on token execution.
        std::erase_if(prepared_captures,[](const auto& entry){return entry->key.expired();});
        auto entry=std::make_unique<PreparedCapture>();
        entry->key=capture;entry->address=capture.get();entry->plans=launch_plans;
        entry->launchers.resize(logical_rows());entry->pointers.reserve(logical_rows());
        entry->recorded_r2=r2_entries;entry->recorded_rows=rows_entries;
        for(auto& recipe:entry->recorded_r2)recipe.implementation_identity=captured_recipe(recipe.variant);
        for(auto& recipe:entry->recorded_rows)recipe.implementation_identity=captured_recipe(recipe.variant);
        const auto step=capture->tap_step();
        for(std::uint32_t row=0;row<logical_rows();++row){
            auto& plan=entry->plans[row];
            if(step>=plan.steps.size() || plan.steps[step].op!=SerialOp::mlp_inject ||
               window.mode[step]!=KnownWindowStepMode::r1_row_loop ||
               !plan.steps[step].function || !plan.steps[step].preflight)
                throw std::invalid_argument("MTP observed target launcher is not its actual last MLP injection");
            auto& wrapper=entry->launchers[row];wrapper.delegate=plan.steps[step];wrapper.capture=capture.get();
            plan.steps[step].function=&capture_launch;plan.steps[step].preflight=&capture_preflight;plan.steps[step].user_data=&wrapper;
            plan.steps[step].implementation_identity=capture_identity("hip-mtp-post-mlpinject-wide-observer-v1",wrapper.delegate.implementation_identity);
            plan.plan_identity=capture_identity("hip-mtp-observed-host-launch-plan-v1",plan.plan_identity);
            entry->pointers.push_back(&plan);
        }
        prepared_captures.push_back(std::move(entry));
    }
    const PreparedCapture& prepared_capture(const std::shared_ptr<HipMtpTargetWindowCapture>& capture) const {
        for(const auto& entry:prepared_captures)
            if(entry->address==capture.get() && !entry->key.owner_before(capture) &&
               !capture.owner_before(entry->key))return *entry;
        throw std::invalid_argument("MTP target capture has no prepared plans on this actual known-window owner");
    }
    // Setup-time admission of the owner's own launch plans (see preflight_admission()).
    void preflight_admission(SerialSessionContext session, std::span<const std::uint32_t> tokens, bool static_only=false) {
        if (failed || (static_only ? (!prefill || !tokens.empty()) : (prefill || tokens.size() != logical_rows())) || executing || current_hip_launch_context())
            throw std::invalid_argument("known-window setup admission requires an idle closed window owner");
        ExecutionLease execution_lease(executing);
        try {
            validate_metadata();
            const HipLaunchScope active(scope);
            KnownWindowExecutionHooks hooks;
            hooks.preflight_scope = [&] { validate_scope(); };
            hooks.preflight_plan = [&] { validate_metadata(); };
            hooks.complete = [] { throw std::logic_error("known-window setup admission never completes a window"); };
            hooks.quiesce_or_fail_stop = [&] { failed = true; guard.recover_or_fail_stop(); };
            hooks.position_reader_implementations = position_readers;
            hooks.preflight_memo=&preflight_memo;hooks.recipe_memo=&recipe_memo;hooks.preflight_slots=&preflight_slots;
            hooks.rows_binding_cache=&rows_binding_cache;
            hooks.arena_index=&arena_index;
            hooks.preflight_only = true;
            if(static_only) {
                prepare_prefill_union();
                hooks.static_preflight_only=true;
                hooks.static_preflight_memo=&static_preflight_memo;
                (void)execute_known_prefix_prefill_eager(*prefill,serial,resources,scratch,session,{},
                    launch_plans.front(),r2_entries,rows_entries,hooks,prefill_entries);
                return;
            }
            (void)execute_known_prefix_window_eager(window, serial, resources, scratch, session, tokens,
                std::span<const CompiledLaunchPlan* const>(launch_pointers), std::span<const KnownWindowR2Entry>(r2_entries),
                std::span<const KnownWindowRowsEntry>(rows_entries), hooks);
        } catch (...) { failed = true; throw; }
    }
    // ---- Cohort: the closed windows of several sessions in one stream of steps ----
    // Every member is the session's own idle closed owner (its rows, arena, captures, deferred GDN,
    // PLE snapshots and greedy replies); the primary is another idle owner whose row count equals
    // the members' total and whose routed-union workspace and stream run the steps shared by all
    // rows. All owners share one stream. Each member window is admitted exactly as on its own and
    // its row-loop, PLE, shared-expert, combine and inject steps are its own launches. The shared
    // steps (routed expert union, HC mixers, router, LM head and the projections of GDN and QSA)
    // run once for all rows; GDN recurrence and QSA attention run per session inside them.
    struct CohortMember {
        Impl* impl = nullptr;
        SerialSessionContext* session = nullptr;
        std::span<const std::uint32_t> tokens;
        std::shared_ptr<HipMtpTargetWindowCapture> capture;
        std::uint32_t active_rows = 0;
        const PreparedCapture* observed = nullptr;
        KnownWindowExecutionHooks hooks;
        std::unique_ptr<KnownWindowRun> run;
        bool begun = false, launched = false;
        // Round plan of the GDN accepted-prefix control (STRIX_COHORT_GDN_REPLAY_PLAN): one host snapshot per round.
        std::optional<GdnRowSpanControl> gdn_replay{};
    };
    static bool cohort_shared_mode(KnownWindowStepMode mode) noexcept {
        return mode == KnownWindowStepMode::routed_expert_union || mode == KnownWindowStepMode::hyper_mix_rows ||
            mode == KnownWindowStepMode::moe_route_rows || mode == KnownWindowStepMode::lm_head_rows ||
            mode == KnownWindowStepMode::gdn_deferred_rows || mode == KnownWindowStepMode::qsa_rows;
    }
    // STRIX_COHORT_SHARED=0: every step of a cohort runs per session (the same launches as alone,
    // on one stream); only the scheduling differs. STRIX_COHORT_SHARED_EXPERT=0 keeps only the
    // shared expert per session.
    static bool cohort_shared_enabled() {
        static const bool on = strix::envcfg::flag("STRIX_COHORT_SHARED", true);
        return on;
    }
    // STRIX_COHORT_SHARED_ELEMENTWISE=0: the inject and MoE-combine rows of a chunk run per session again.
    static bool cohort_shared_elementwise_enabled() {
        static const bool on = [] { const char* v = ::strix::levers::raw("STRIX_COHORT_SHARED_ELEMENTWISE"); return !v || v[0] != '0'; }();
        return on;
    }
    static bool cohort_shared_expert_enabled() {
        static const bool on = strix::envcfg::flag("STRIX_COHORT_SHARED_EXPERT", true);
        return on;
    }
    // GDN / shared-expert rows above 8 without dense A8: the exact FP32 Q8 wide forms (known_window_exact_wide_rows).
    // The registry counts are read per call (copies are registered at load).
    static bool cohort_exact_wide_rows() {
        return known_window_exact_wide_rows(::strix::q6p::q8_copy_count() != 0U || ::strix::q6p::iu4::count() != 0U ||
            ::strix::q6p::iu4::tap_active());
    }
    static bool gdn_wide_rows(const HipGdnLauncherConfig& gdn) {
        return gdn.dense_a8_projections ||
            (!gdn.dense_f16_prefill && !gdn.dense_trellis_projections && cohort_exact_wide_rows());
    }
    static bool shared_wide_rows(const HipSharedExpertLauncherConfig& shared) {
        return shared.dense_a8_projections || (!shared.dense_f16_prefill && cohort_exact_wide_rows());
    }
    // QSA over one cohort step of `total` rows: dense A8, or the exact Q8 wide form (known_window_qsa_exact_wide).
    static bool qsa_wide_rows(const HipIndexedAttentionLauncherConfig& qsa, std::size_t total) {
        return qsa.dense_a8_projections ||
            known_window_qsa_exact_wide(known_window_exact_batch_enabled(), qsa.dense_f16_prefill,
                qsa.dense_trellis_projections, total, known_window_qsa_irregular_tile_enabled() && cohort_exact_wide_rows());
    }
    // The OFF arm runs the routed experts for each slot on the same round stream.
    static bool cohort_grouped_moe_enabled() {
        static const bool on = strix::envcfg::flag("STRIX_MOE_COHORT_GROUPED", true);
        return on;
    }
    // Step i of a cohort runs once for every member's rows on the primary.
    bool cohort_step_shared(std::size_t i, std::span<CohortMember> members) const {
        if (!cohort_shared_enabled()) return false;
        const auto mode = window.mode[i];
        // The exact profile without A8 (moe_exact_window_rows_profile) runs one window's rows per launch.
        if (mode == KnownWindowStepMode::routed_expert_union &&
            (!cohort_grouped_moe_enabled() || moe_exact_window_rows_profile(routed_config))) return false;
        if (mode == KnownWindowStepMode::shared_rows) {
            if (!cohort_shared_expert_enabled()) return false;
            for (const auto& m : members) {
                const auto own = m.impl->window.mode[i];
                if ((own != KnownWindowStepMode::shared_rows && own != KnownWindowStepMode::r2_shared_q8) || !m.run->promoted_step(i) ||
                    !m.impl->detachable_shared(i)) return false;
            }
            return detachable_shared(i);
        }
        const bool elementwise = mode == KnownWindowStepMode::inject_rows || mode == KnownWindowStepMode::moe_combine_rows;
        // In-process A/B: STRIX_COHORT_AB_OFF=elementwise.
        if (elementwise ? !cohort_shared_elementwise_enabled() || known_window_cohort_feature_off("elementwise") : !cohort_shared_mode(mode))
            return false;
        for (const auto& m : members) {
            if (!m.run->wide_step(i) || m.impl->window.mode[i] != mode) return false;
            if (mode == KnownWindowStepMode::qsa_rows && m.run->rows() != 2U && m.run->rows() != 4U && m.run->rows() != 8U) return false;
        }
        return true;
    }
    // Wide cohort steps (the rows of every chunk in one pass, 9 rows up to the width band's joint rows: 32 for
    // <= 16 sessions, 128 for 64; per-row arithmetic as in the chunk)
    // are the default: cohort_step_rows() is 16 unless STRIX_COHORT_AUTO=0 or STRIX_COHORT_STEP_ROWS says otherwise.
    // With 8-row steps, STRIX_COHORT_WIDE=gdn,qsa,head,moe,combine,inject,router,hyper,shared (comma list, or
    // "all") still selects families; the list is resolved once.
    static bool cohort_wide_enabled(std::string_view family) {
        static constexpr std::array<std::string_view, 9> families{"gdn", "qsa", "head", "moe", "combine", "inject", "router", "hyper",
            "shared"};
        static const std::uint32_t listed = [] {
            if (cohort_step_rows() == 16U) return ~0U;
            const char* v = ::strix::levers::raw("STRIX_COHORT_WIDE");
            const std::string_view list(v ? v : "");
            if (list == "all") return ~0U;
            std::uint32_t mask = 0;
            for (std::size_t at = 0; at <= list.size();) {
                const auto end = std::min(list.find(',', at), list.size());
                for (std::size_t f = 0; f < families.size(); ++f) if (list.substr(at, end - at) == families[f]) mask |= 1U << f;
                at = end + 1U;
            }
            return mask;
        }();
        if (known_window_cohort_feature_off(family)) return false;
        for (std::size_t f = 0; f < families.size(); ++f) if (family == families[f]) return (listed >> f & 1U) != 0U;
        return false;
    }
    static bool cohort_wide_step(std::size_t i, std::span<CohortMember> members, bool all_chunked, bool round_union,
                                 std::uint32_t row_limit) {
        const auto mode = members[0].impl->window.mode[i];
        const bool shared=mode==KnownWindowStepMode::shared_rows || mode==KnownWindowStepMode::r2_shared_q8;
        std::uint32_t total = 0;
        for (const auto& m : members) {
            const auto own=m.impl->window.mode[i];
            if(shared) {
                if(!m.run->promoted_step(i) || (own!=KnownWindowStepMode::shared_rows && own!=KnownWindowStepMode::r2_shared_q8)) return false;
            } else if (!m.run->wide_step(i) || own != mode) return false;
            total += m.run->rows();
        }
        if (mode == KnownWindowStepMode::routed_expert_union) return round_union;
        // Sessions above the launchers' segment tables would throw mid-cohort (the 9-session stall): such a step
        // runs per chunk instead.
        if (members.size() > kCohortOperatorMaxSessions || total < 9U ||
            total > row_limit) return false;
        static const bool joint=strix::envcfg::flag("STRIX_MTP_BATCH_JOINT", false);
        switch (mode) {
        case KnownWindowStepMode::moe_route_rows:
            if(!joint && cohort_step_rows()!=16U) return false;
            for(const auto& m:members) if(!m.impl->route_config.wave_topk || m.impl->route_config.hidden_size%64U) return false;
            return cohort_wide_enabled("router");
        case KnownWindowStepMode::hyper_mix_rows:
            if(!joint && cohort_step_rows()!=16U) return false;
            // Split-K with lane-chain output (one 32-row table), or the exact R <= 8 rows (no split-K, EXACT): whole
            // sessions in 8-row window launches, each row in its R1 expression order (hyper_mix_known_window_cohort_launch).
            // The launch takes the lead's configuration, so every member must resolve the same form, including the
            // tier-gated cohort WMMA admission (fast_prefill_wmma, cohort_wmma_tier).
            for(const auto& m:members) {
                const auto& config=m.impl->hyper_for(m.run->step_rows(i));
                const auto& lead=members[0].impl->hyper_for(members[0].run->step_rows(i));
                if((config.splitk_projection && !config.lane_chain_output) || config.splitk_projection!=lead.splitk_projection ||
                    config.lane_chain_output!=lead.lane_chain_output || config.fast_prefill_wmma!=lead.fast_prefill_wmma ||
                    config.cohort_wmma_tier!=lead.cohort_wmma_tier) return false;
            }
            return cohort_wide_enabled("hyper");
        case KnownWindowStepMode::r2_shared_q8:
        case KnownWindowStepMode::shared_rows:
            if(!joint && cohort_step_rows()!=16U) return false;
            if(!cohort_shared_expert_enabled() || !cohort_wide_enabled("shared")) return false;
            for(const auto& m:members) if(!shared_wide_rows(m.impl->shared_for(m.run->step_rows(i)))) return false;
            return true;
        case KnownWindowStepMode::gdn_deferred_rows:
            // 16 / 32-row tiles: dense A8 projections or the exact Q8 wide forms (gdn_row_span_cohort_enqueue).
            for (const auto& m : members) if (!gdn_wide_rows(m.impl->gdn_row_span_config.gdn)) return false;
            return cohort_wide_enabled("gdn");
        case KnownWindowStepMode::lm_head_rows:
            // The wide head runs with the lead's head configuration: every member must admit the same cohort forms
            // (the A8 WMMA head changes bits; a member whose run is not FAST or TURBO must not receive it).
            for (const auto& m : members)
                if (m.impl->head_config.cohort_rows_a8_wmma != members[0].impl->head_config.cohort_rows_a8_wmma ||
                    m.impl->head_config.rows_lean != members[0].impl->head_config.rows_lean) return false;
            return cohort_wide_enabled("head");
        case KnownWindowStepMode::inject_rows: return cohort_wide_enabled("inject");
        case KnownWindowStepMode::moe_combine_rows:
            // Every member above admitted the independent elementwise step.
            // Count a lone tail in that same launch once all shared producers joined.
            return (all_chunked || known_window_qsa_irregular_enabled()) && cohort_wide_enabled("combine");
        case KnownWindowStepMode::qsa_rows:
            if (!cohort_wide_enabled("qsa")) return false;
            for (const auto& m : members) {
                if (m.run->rows() != 2U && m.run->rows() != 4U && m.run->rows() != 8U) return false;
                if (!qsa_wide_rows(m.impl->qsa_for(m.run->step_rows(i)), total)) return false;
            }
            return true;
        default: return false;
        }
    }
    // Whether this window's dense row families that a chunk primary runs once per chunk (cohort_step_shared) also
    // have a wide launcher (cohort_wide_step) over a cohort step wider than one owner. QSA, GDN and the shared
    // expert admit their dense A8 or exact Q8 forms. Hyper mixing has its own projection and lane-chain checks.
    // A wide step would dispatch a family with no wide form once per member (cohort_plan_step_rows).
    [[nodiscard]] bool cohort_wide_rows_complete() const {
        const char* gap = cohort_wide_rows_gap();
        // STRIX_COHORT_WIDE_LOG: the first family term that keeps the planner at the owner width (once per process).
        static std::atomic<bool> logged{false};
        if (gap && ::strix::levers::raw("STRIX_COHORT_WIDE_LOG") && !logged.exchange(true))
            std::fprintf(stderr, "cohort wide rows incomplete: %s (step plan keeps the owner width)\n", gap);
        return gap == nullptr;
    }
    // The first family term without a wide launcher over a step wider than one owner, or null when every one has it.
    [[nodiscard]] const char* cohort_wide_rows_gap() const {
        const bool exact_wide = cohort_exact_wide_rows();
        for (const auto mode : window.mode) {
            switch (mode) {
            case KnownWindowStepMode::gdn_deferred_rows:
                if (!cohort_wide_enabled("gdn")) return "gdn: not listed wide";
                if (!gdn_wide_rows(gdn_row_span_config.gdn)) {
                    if (exact_wide) return "gdn: dense F16 / trellis form";
                    if (!known_window_exact_batch_enabled()) return "gdn: exact batch off";
                    return ::strix::q6p::q8_copy_count() != 0U ? "gdn: Q6P copy of a Q8_0 tensor registered" : "gdn: IU4 copy registered or IU4 tap";
                }
                break;
            case KnownWindowStepMode::qsa_rows: {
                if (!cohort_wide_enabled("qsa")) return "qsa: not listed wide";
                const auto complete = [](const HipIndexedAttentionLauncherConfig& qsa) {
                    return qsa.dense_a8_projections || (known_window_qsa_irregular_enabled() &&
                        cohort_exact_wide_rows() && qsa_wide_rows(qsa, cohort_step_rows()));
                };
                if (!complete(qsa_config) || !complete(qsa_fallback))
                    return exact_wide ? "qsa: dense F16 / trellis form, irregular QSA off or step <= 8" : "qsa: no exact wide rows (exact batch off or lossy copy registered)";
                break;
            }
            case KnownWindowStepMode::shared_rows:
            case KnownWindowStepMode::r2_shared_q8:
                if (!cohort_shared_expert_enabled() || !cohort_wide_enabled("shared")) return "shared: cohort shared expert off";
                if (!shared_wide_rows(shared_config) || !shared_wide_rows(shared_fallback))
                    return exact_wide ? "shared: dense F16 form" : "shared: no exact wide rows (exact batch off or lossy copy registered)";
                break;
            case KnownWindowStepMode::routed_expert_union:
                // a chunk of one owner's width runs the experts on its primary; a wider step only through the round union
                if (!cohort_grouped_moe_enabled() || !cohort_wide_enabled("moe")) return "moe: grouped cohort MoE off or not listed wide";
                if (const char* moe = moe_union_gap(routed_config, routed_config)) return moe;
                break;
            case KnownWindowStepMode::hyper_mix_rows:
                // the lane-chain configuration (the one hyper_for selects for lane-chain rows): split-K needs the
                // lane-chain output; the exact rows without split-K run wide as 8-row window launches
                if (!cohort_wide_enabled("hyper")) return "hyper: not listed wide";
                if (hyper_config.splitk_projection && !hyper_config.lane_chain_output) return "hyper: split-K without lane-chain output";
                break;
            default: break;
            }
        }
        return nullptr;
    }
    // Expert rows from all chunks share one CSR, including small rounds split
    // by window shape or by the availability of an idle primary.
    // Whether a window's routed experts can join a cohort round union (cohort_round_union): null when they can, else the
    // first condition that keeps them per chunk owner (a step wider than one owner then runs them once per member).
    // The wide-step planner adds the grouped / listed-wide gate; the union of owner-width chunks does not need it.
    static const char* moe_union_gap(const HipMoeExpertsLauncherConfig& lead, const HipMoeExpertsLauncherConfig& c) {
        if (lead.top_k != c.top_k || lead.expansion != c.expansion) return "moe: target width or scaling differs";
        const bool exact = known_window_exact_batch_enabled() && moe_exact_window_rows_profile(lead);
        if (exact) {
            if (!c.wave_rows || !moe_exact_window_rows_profile(c)) return "moe: exact union needs the wave rows profile";
        } else if (lead.a8_down_q51 || lead.a8_down_q80) {
            if (!(c.a8_down_q51 || c.a8_down_q80)) return "moe: union needs the A8 down (Q5_1 / Q8_0)";
        } else if (c.a8_down_q51 || c.a8_down_q80 || !c.q4k_a8g32_gate_up || !c.grouped_exact_q51_down ||
                   !c.q51_slot_parallel_down) {
            return "moe: union needs the A8 down or the grouped WMMA Q5_1 down";
        }
        return nullptr;
    }
    static std::optional<serve::CohortRowOrder> cohort_round_union(std::span<CohortMember> members, std::size_t chunks,
                                                                 std::uint32_t row_limit) {
        if (members.size() < 2U || members.size() > kCohortOperatorMaxSessions) return {};
        const auto& lead = members.front().impl->routed_config;
        const bool exact = known_window_exact_batch_enabled() && moe_exact_window_rows_profile(lead);
        std::array<serve::CohortRowPrefix, kCohortOperatorMaxSessions> windows{};
        std::uint32_t total = 0;
        for (std::size_t k = 0; k < members.size(); ++k) {
            const auto& m = members[k];
            const auto& c = m.impl->routed_config;
            if (!m.impl->window.routed_expert_union_steps || m.impl->active_rows) return {};
            if (moe_union_gap(lead, c)) return {};
            const auto rows = m.impl->logical_rows();
            windows[k] = {rows, m.active_rows ? m.active_rows : rows};
            total += rows;
        }
        if (!moe_core::decode_cohort_union_rows(total, row_limit)) return {};
        if (!exact && !lead.a8_down_q51 && !lead.a8_down_q80 &&
            !moe_experts_known_window_q51_cohort(lead, total)) return {};
        auto order = serve::plan_cohort_row_order(std::span(windows).first(members.size()));
        // One chunk of at most eight rows keeps its primary's window form unless it holds padding rows.
        if (cohort_small_union_refused(exact, total, chunks, order.active, cohort_small_union_trim_enabled())) return {};
        return order;
    }
    // Only these segment launches are identical for wide and shared cohorts. The
    // head config belongs to the lead owner for wide, and the primary for shared.
    void launch_cohort_segment_step(std::size_t i, std::span<CohortMember> members,
        std::span<const ExecutionDispatchContext> rows = {}) {
        switch (window.mode[i]) {
        case KnownWindowStepMode::gdn_deferred_rows: {
            std::vector<HipGdnRowSpanCohortSegment> segments;
            segments.reserve(members.size());
            for (const auto& m : members)
                segments.push_back({m.run->step_rows(i), &m.impl->gdn_row_span_config, m.gdn_replay ? &*m.gdn_replay : nullptr});
            gdn_row_span_cohort_rows_launch(segments);
            for (const auto& m : members) m.impl->remember_gdn_layer(m.run->step_rows(i)[0]);
            break;
        }
        case KnownWindowStepMode::qsa_rows: {
            std::vector<HipQsaCohortSegment> segments;
            for (const auto& m : members) segments.push_back({m.run->step_rows(i), &m.impl->qsa_for(m.run->step_rows(i))});
            indexed_attention_known_window_cohort_launch(segments);
            break;
        }
        case KnownWindowStepMode::lm_head_rows: {
            std::vector<ExecutionDispatchContext> all;
            if (rows.empty()) {
                for (const auto& m : members) { const auto own = m.run->step_rows(i); all.insert(all.end(), own.begin(), own.end()); }
                rows = std::span<const ExecutionDispatchContext>(all);
            }
            // Each session's argmax rows land in its own owner's replies, read by its own capture; a session
            // without replies selects per row from its own logits (known_window_cohort_greedy_members).
            std::vector<HipLmHeadGreedyRows> greedy;
            for (const auto a : known_window_cohort_greedy_members(members,
                     [](const CohortMember& m) { return m.impl->greedy_replies != nullptr; }))
                greedy.push_back({members[a].run->step_rows(i), members[a].impl->greedy_partials, members[a].impl->greedy_replies});
            lm_head_rows_with_greedy(rows, head_config, greedy);
            break;
        }
        default: throw std::logic_error("known-window cohort step has no common segment implementation");
        }
    }
    static bool launch_cohort_wide(std::size_t i, std::span<CohortMember> members,
                                   const std::optional<serve::CohortRowOrder>& union_order) {
        const KnownWindowCohortScope cohort;
        switch (members[0].impl->window.mode[i]) {
        case KnownWindowStepMode::moe_route_rows: {
            std::vector<std::span<const ExecutionDispatchContext>> segments;
            for(const auto& m:members) segments.push_back(m.run->step_rows(i));
            moe_route_known_window_cohort_launch(segments,members[0].impl->route_config);
            break;
        }
        case KnownWindowStepMode::hyper_mix_rows: {
            std::vector<std::span<const ExecutionDispatchContext>> segments;
            for(const auto& m:members) segments.push_back(m.run->step_rows(i));
            hyper_mix_known_window_cohort_launch(segments,members[0].impl->hyper_for(segments[0]));
            break;
        }
        case KnownWindowStepMode::r2_shared_q8:
        case KnownWindowStepMode::shared_rows: {
            std::vector<std::span<const ExecutionDispatchContext>> segments;
            for(const auto& m:members) segments.push_back(m.run->step_rows(i));
            shared_expert_known_window_cohort_launch(segments,members[0].impl->shared_for(segments[0]),
                members[0].impl->scope.stream,0U,0U);
            break;
        }
        case KnownWindowStepMode::routed_expert_union: {
            auto& lead = *members[0].impl;
            const auto& config = lead.routed_config;
            const auto& first = members[0].run->step_rows(i).front();
            const auto& order = union_order.value();
            if (moe_exact_window_rows_profile(config) &&
                !moe_experts_known_window_exact_cohort_layer(first, config)) return false;
            if (moe_experts_known_window_wmma_q51_cohort(config, order.rows.size()) &&
                !moe_experts_known_window_wmma_q51_layer(first, config)) return false;
            std::vector<ExecutionDispatchContext> all;
            all.reserve(order.rows.size());
            for (const auto& row : order.rows) all.push_back(members[row.member].run->step_rows(i)[row.row]);
            moe_experts_known_window_rows_launch(all, lead.routed_config, lead.cohort_union(static_cast<std::uint32_t>(all.size())),
                static_cast<std::uint32_t>(order.active));
            break;
        }
        case KnownWindowStepMode::inject_rows:
        case KnownWindowStepMode::moe_combine_rows: {
            std::vector<std::span<const ExecutionDispatchContext>> segments;
            for (const auto& m : members) segments.push_back(m.run->step_rows(i));
            if (members[0].impl->window.mode[i] == KnownWindowStepMode::inject_rows)
                inject_known_window_cohort_rows_launch(segments, members[0].impl->elementwise_config);
            else moe_combine_known_window_cohort_rows_launch(segments, members[0].impl->elementwise_config);
            break;
        }
        case KnownWindowStepMode::gdn_deferred_rows:
        case KnownWindowStepMode::qsa_rows:
        case KnownWindowStepMode::lm_head_rows:
            members[0].impl->launch_cohort_segment_step(i, members);
            break;
        default: throw std::logic_error("known-window cohort step has no wide implementation");
        }
        return true;
    }
    std::vector<std::pair<std::vector<const void*>, std::unique_ptr<ArenaLookupIndex>>> cohort_indexes;
    const ArenaLookupIndex& cohort_index(std::span<CohortMember> members) {
        std::vector<const void*> key;
        for (const auto& m : members) key.push_back(m.impl);
        for (const auto& entry : cohort_indexes) if (entry.first == key) return *entry.second;
        std::vector<const ExecutionArenaPlan*> plans;
        for (const auto& m : members) {
            plans.push_back(&m.impl->window.arena.physical);
            for (const auto& row : m.impl->window.row_plan) plans.push_back(&row.arena);
            for (const auto& view : m.impl->window.arena.row_view) plans.push_back(&view);
        }
        cohort_indexes.emplace_back(std::move(key), std::make_unique<ArenaLookupIndex>(plans));
        return *cohort_indexes.back().second;
    }
    void launch_cohort_shared(std::size_t i, std::span<CohortMember> members) {
        std::vector<ExecutionDispatchContext> all;
        all.reserve(window.logical_rows);
        for (const auto& m : members) { const auto rows = m.run->step_rows(i); all.insert(all.end(), rows.begin(), rows.end()); }
        const std::span<const ExecutionDispatchContext> rows(all);
        const KnownWindowCohortScope cohort;
        switch (window.mode[i]) {
        case KnownWindowStepMode::shared_rows: {
            // As in one window: on the side stream after everything queued so far, joined before the
            // layer's MoE combine, with every segment's workspace rows in the
            // owner's workspace.
            std::vector<std::span<const ExecutionDispatchContext>> segments;
            for (const auto& m : members) segments.push_back(m.run->step_rows(i));
            const auto& shared = shared_for(segments[0]);
            const auto layer = *serial.execution.steps[i].layer;
            if (!shared_detach_enabled()) {
                shared_expert_known_window_cohort_launch(segments, shared, scope.stream, 0U, 0U);
                break;
            }
            auto& d = detach_state();
            if (d.pending[layer]) throw std::logic_error("known-window cohort shared expert detached twice before its combine");
            const auto e = layer + d.parity * d.pending.size();
            hip_check(hipEventRecord(d.forked[e], scope.stream), "record known-window cohort shared fork");
            hip_check(hipStreamWaitEvent(d.side, d.forked[e], 0), "order known-window cohort shared stream");
            shared_expert_known_window_cohort_launch(segments, shared, d.side, reinterpret_cast<std::uintptr_t>(d.workspace),
                d.workspace_bytes);
            hip_check(hipEventRecord(d.joined[e], d.side), "record known-window cohort shared join");
            d.pending[layer] = 1U;
            break;
        }
        case KnownWindowStepMode::routed_expert_union:
            moe_experts_known_window_rows_launch(rows, routed_config, routed_workspace, 0U, exact_serial); break;
        case KnownWindowStepMode::hyper_mix_rows:
            hyper_mix_known_window_rows_launch(rows, hyper_for(rows)); break;
        case KnownWindowStepMode::moe_route_rows:
            moe_route_known_window_rows_launch(rows, route_config); break;
        case KnownWindowStepMode::inject_rows:
        case KnownWindowStepMode::moe_combine_rows: {
            // One launch for the chunk; every session's rows stay their own admitted window (per-row arithmetic).
            std::vector<std::span<const ExecutionDispatchContext>> segments;
            for (const auto& m : members) segments.push_back(m.run->step_rows(i));
            if (window.mode[i] == KnownWindowStepMode::inject_rows) inject_known_window_cohort_rows_launch(segments, elementwise_config);
            else moe_combine_known_window_cohort_rows_launch(segments, elementwise_config);
            break;
        }
        case KnownWindowStepMode::gdn_deferred_rows:
        case KnownWindowStepMode::qsa_rows:
        case KnownWindowStepMode::lm_head_rows:
            launch_cohort_segment_step(i, members, rows);
            break;
        default: throw std::logic_error("known-window cohort step has no shared implementation");
        }
    }
    static std::vector<HipMtpTargetWindowExecution> execute_cohort(Impl& primary, std::span<CohortMember> members) {
        if (members.size() < 2U) throw std::invalid_argument("known-window cohort requires two or more sessions");
        Impl* const primaries[] = {&primary};
        const std::size_t sizes[] = {members.size()};
        return execute_cohort_chunks(primaries, sizes, members);
    }
    // Chunks of consecutive members, each either several members on its own primary (an idle owner of the
    // chunk's total rows; its shared steps run once for the chunk's rows, as in a one-chunk cohort) or a
    // lone member (null primary) whose steps are all its own launches. The chunks run step by step on one
    // stream: step i of every chunk before step i + 1 of any.
    static bool& cohort_last_wide() { thread_local bool wide = false; return wide; }
    static std::vector<HipMtpTargetWindowExecution> execute_cohort_chunks(std::span<Impl* const> primaries,
        std::span<const std::size_t> sizes, std::span<CohortMember> members, bool tiled_wide = false) {
        // A lone session is admitted (a chunk of one runs its own window, as a solo chunk beside others does).
        if (primaries.empty() || primaries.size() != sizes.size() || members.empty())
            throw std::invalid_argument("known-window cohort requires one or more sessions in one or more chunks");
        struct Chunk { Impl* primary; std::span<CohortMember> members; };
        std::vector<Chunk> chunks;
        std::size_t offset = 0;
        for (std::size_t c = 0; c < sizes.size(); ++c) {
            if (!sizes[c] || offset + sizes[c] > members.size() || (sizes[c] == 1U) != (primaries[c] == nullptr))
                throw std::invalid_argument("known-window cohort chunk needs a primary exactly when it has two or more members");
            chunks.push_back({primaries[c], members.subspan(offset, sizes[c])});
            offset += sizes[c];
        }
        if (offset != members.size()) throw std::invalid_argument("known-window cohort chunks do not cover the members");
        const auto stream = members[0].impl ? members[0].impl->scope.stream : nullptr;
        for (std::size_t a = 0; a < members.size(); ++a) {
            const auto& m = members[a];
            const auto& model = *members[0].impl;
            KnownWindowCohortMember facts;
            facts.complete = m.impl && m.session && m.capture;
            if (facts.complete) {
                facts.idle = !m.impl->failed && !m.impl->prefill && !m.impl->executing;
                facts.tokens = m.tokens.size();
                facts.logical_rows = m.impl->logical_rows();
                facts.active_rows = m.active_rows;
                facts.same_model = m.impl->scope.stream == stream &&
                    m.impl->serial.execution_identity == model.serial.execution_identity &&
                    m.impl->window.mode.size() == model.window.mode.size() &&
                    m.impl->resources.model_manifest == model.resources.model_manifest &&
                    m.impl->resources.model_weights == model.resources.model_weights;
                facts.greedy_replies = m.impl->greedy_replies != nullptr;
            }
            if (!known_window_cohort_member_admitted(facts))
                throw std::invalid_argument("known-window cohort members must be idle closed owners of one model on the primary's stream");
            for (std::size_t b = 0; b < a; ++b)
                if (members[b].impl == m.impl || members[b].session == m.session ||
                    members[b].impl->resources.session_state_memory == m.impl->resources.session_state_memory)
                    throw std::invalid_argument("known-window cohort members must be distinct sessions");
        }
        for (std::size_t c = 0; c < chunks.size(); ++c) {
            auto* primary = chunks[c].primary;
            if (!primary) continue;
            std::uint32_t total = 0;
            for (const auto& m : chunks[c].members) {
                if (m.impl == primary) throw std::invalid_argument("known-window cohort primary is one of its members");
                total += m.impl->logical_rows();
            }
            for (std::size_t o = 0; o < c; ++o) if (chunks[o].primary == primary)
                throw std::invalid_argument("known-window cohort chunks share a primary");
            for (const auto& m : members) if (m.impl == primary)
                throw std::invalid_argument("known-window cohort primary is a member of another chunk");
            const auto& model = *members[0].impl;
            if (primary->failed || primary->prefill || primary->executing || (total != primary->window.logical_rows &&
                 !(cohort_step_rows()==16U && total==16U && primary->window.logical_rows==8U)) ||
                primary->scope.stream != stream || primary->serial.execution_identity != model.serial.execution_identity ||
                primary->window.mode.size() != model.window.mode.size() ||
                primary->resources.model_manifest != model.resources.model_manifest ||
                primary->resources.model_weights != model.resources.model_weights || current_hip_launch_context())
                throw std::invalid_argument("known-window cohort primary must be an idle closed owner of the cohort's rows");
        }
        struct Tile {
            std::size_t first_chunk, end_chunk;
            std::span<CohortMember> members;
            std::optional<serve::CohortRowOrder> union_order;
            bool all_chunked;
            std::uint32_t union_rows = 0;
            const q51_known_rows::Summary* summary = nullptr;

            Impl& lead() const { return *members.front().impl; }
        };
        const auto all_chunked = [](std::span<Impl* const> owners) {
            return std::ranges::all_of(owners, [](auto* owner) { return owner != nullptr; });
        };
        Tile single{0U, chunks.size(), members, {}, all_chunked(primaries)};
        std::span<Tile> tiles(&single, 1U);
        std::vector<Tile> split;
        if (tiled_wide) {
            std::vector<std::uint32_t> row_counts;
            for (const auto& chunk : chunks) {
                std::uint32_t rows = 0U;
                for (const auto& member : chunk.members) rows += member.impl->logical_rows();
                row_counts.push_back(rows);
            }
            const auto ranges = serve::plan_cohort_operator_tiles(sizes, row_counts, members.size(),
                kCohortOperatorMaxRows);
            split.reserve(ranges.size());
            for (const auto& range : ranges)
                split.push_back({range.first_chunk, range.first_chunk + range.chunks,
                    members.subspan(range.first_member, range.members), {},
                    all_chunked(primaries.subspan(range.first_chunk, range.chunks))});
            tiles = split;
        }
        struct Leases {
            std::vector<bool*> held;
            ~Leases() { for (auto* l : held) *l = false; }
        } leases;
        for (auto& chunk : chunks) if (chunk.primary) { chunk.primary->executing = true; leases.held.push_back(&chunk.primary->executing); }
        for (auto& m : members) { m.impl->executing = true; leases.held.push_back(&m.impl->executing); }
        struct CohortFlags {
            std::span<CohortMember> members;
            ~CohortFlags() { for (auto& m : members) m.impl->cohort_member = false; }
        } flags{members};
        std::vector<char> primary_launched(chunks.size(), 0), union_ran(chunks.size(), 0);
        try {
            for (auto& chunk : chunks) if (chunk.primary) chunk.primary->validate_metadata();
            for (auto& tile : tiles) {
                const auto row_limit = tiled_wide ? kCohortOperatorMaxRows : cohort_width_limits(tile.members.size()).joint_rows;
                tile.union_order = cohort_round_union(tile.members, tile.end_chunk - tile.first_chunk, row_limit);
            }
            // The previous keep decision is final here: every GDN layer of the round reads the same slot and prefix length,
            // so plan it once per round (host snapshot passed by value) instead of once per layer on the device.
            static const bool replay_plan_enabled = strix::envcfg::flag("STRIX_COHORT_GDN_REPLAY_PLAN", false);
            const bool replay_plan = replay_plan_enabled && !known_window_cohort_feature_off("gdnreplay");
            for (auto& chunk : chunks) for (auto& m : chunk.members) {
                auto& self = *m.impl;
                m.gdn_replay.reset();
                if (self.gdn_deferred) m.gdn_replay = recur::plan_gdn_round_control(replay_plan, *self.gdn_control());
                self.validate_metadata();
                m.observed = &self.prepared_capture(m.capture);
                m.capture->begin(&self, *m.session, m.tokens);
                m.begun = true;
                auto& hooks = m.hooks;
                hooks.preflight_scope = [&self] { self.validate_scope(); };
                hooks.preflight_plan = [&self] { self.validate_metadata(); };
                auto* capture = m.capture.get();
                hooks.complete = [&self, capture] { self.complete(); capture->completed_before_publish(); };
                hooks.quiesce_or_fail_stop = [&self] {
                    self.failed = true;
                    if (self.shared_detach && self.shared_detach->side) (void)hipStreamSynchronize(self.shared_detach->side);
                    self.guard.recover_or_fail_stop();
                };
                hooks.position_reader_implementations = self.position_readers;
                hooks.record_actual_window_lineage = true;
                if (shared_detach_enabled())
                    hooks.before_step = [&self](std::size_t i, const std::vector<std::vector<ExecutionDispatchContext>>& contexts) {
                        return self.detach_shared(i, contexts);
                    };
                hooks.preflight_memo = &self.preflight_memo; hooks.recipe_memo = &self.recipe_memo;
                hooks.preflight_slots = &self.preflight_slots; hooks.arena_index = &self.arena_index;
                hooks.rows_binding_cache = &self.rows_binding_cache;
                hooks.run_cache = &self.run_cache;
                hooks.after_step=self.window_observer;
            }
            auto& lead = *members[0].impl;
            std::optional<ValidatedModelBindingScope> binding;
            if (!lead.resources.distributed_stage) binding.emplace(*lead.resources.model_manifest, *lead.resources.model_weights);
            // One lookup index over every member's plans (keyed on the first chunk's primary, or the lead member).
            auto& indexer = chunks[0].primary ? *chunks[0].primary : lead;
            const ArenaLookupScope lookups(indexer.cohort_index(members));
            for (auto& m : members) {
                auto& self = *m.impl;
                const HipLaunchScope active(self.scope);
                m.run = std::make_unique<KnownWindowRun>(self.window, self.serial, self.resources, self.scratch, *m.session,
                    m.tokens, std::span<const CompiledLaunchPlan* const>(m.observed->pointers),
                    std::span<const KnownWindowR2Entry>(m.observed->recorded_r2),
                    std::span<const KnownWindowRowsEntry>(m.observed->recorded_rows), m.hooks, true);
                m.launched = true;
            }
            const auto steps = lead.serial.execution.steps.size();
            // STRIX_COHORT_WIDE_LOG=1: per call (first 4, then every 256th) the steps run wide, shared per chunk
            // and per member, with the mode of every step that ran per member in some chunk.
            static const bool wide_log = ::strix::levers::raw("STRIX_COHORT_WIDE_LOG") != nullptr;
            static std::atomic<std::uint64_t> wide_calls{0};
            const auto call = wide_log ? wide_calls.fetch_add(1U) : 0U;
            const bool log_call = wide_log && (::strix::levers::raw("STRIX_COHORT_WIDE_LOG")[0]=='2' || call < 4U || call % 256U == 0U);
            if (log_call) {
                std::map<std::uint32_t, std::size_t> live_by_rows;
                std::uint64_t arena_bytes = 0, union_bytes = 0;
                const auto count = [&](const Impl& owner) {
                    ++live_by_rows[owner.window.logical_rows];
                    arena_bytes += owner.scratch.arena_bytes;
                    union_bytes += owner.routed_workspace.memory.arena_bytes;
                };
                for (const auto& member : members) count(*member.impl);
                std::size_t primary_count = 0;
                for (const auto& chunk : chunks) {
                    if (!chunk.primary) continue;
                    count(*chunk.primary);
                    ++primary_count;
                }
                std::fprintf(stderr, "cohort-scratch-pass members=%zu primaries=%zu leases=%zu arena_bytes=%llu union_bytes=%llu",
                    members.size(), primary_count, members.size() + primary_count,
                    static_cast<unsigned long long>(arena_bytes), static_cast<unsigned long long>(union_bytes));
                for (const auto& [row_count, lease_count] : live_by_rows)
                    std::fprintf(stderr, " r%u=%zu", row_count, lease_count);
                std::fputc('\n', stderr);
            }
            const auto observe=[](CohortMember& m,std::size_t step) {
                if(m.impl->window_observer) m.impl->window_observer(step,[&](std::uint32_t row) {
                    const auto rows=m.run->step_rows(step);
                    if(row>=rows.size()) throw std::invalid_argument("cohort observer row is outside its session");
                    return rows[row];
                });
            };
            std::uint32_t wide_count = 0, wide_moe_count = 0, wide_qsa_count = 0, shared_count = 0, own_count = 0;
            std::map<int, std::uint32_t> own_modes;
            // Diagnostics, both off by default: STRIX_STEP_FAMILY_TIMER stamps a family boundary on the lead stream (every
            // owner of the pass runs there) whenever the step family changes; the wide log adds the host time spent
            // issuing each step mode, so a pass bound by eager issue (issue ms ~ verify ms) is told apart from device work.
            using IssueClock = std::chrono::steady_clock;
            std::array<double, 32> issue_ms{};  // by step mode (KnownWindowStepMode values < 32)
            const auto issue_begin = IssueClock::now();
            auto stamped = serve::StepFamily::count;
            const bool tiled_iu4 = q6p::iu4::tiled_count() != 0U && !q6p::iu4::suspended() && !q6p::iu4::tap_active();
            // Whole-cohort forms can use a Q8/A8 projection above the IU4 width limit.
            // Keep each member's admitted operand form for these families.
            const auto member_projection = [tiled_iu4](KnownWindowStepMode mode) {
                return tiled_iu4 &&
                    (mode == KnownWindowStepMode::gdn_deferred_rows || mode == KnownWindowStepMode::qsa_rows ||
                     mode == KnownWindowStepMode::shared_rows || mode == KnownWindowStepMode::r2_shared_q8);
            };
            for (std::size_t i = 0; i < steps; ++i) {
                const auto& step = lead.serial.execution.steps[i];
                if (const auto family = serve::known_window_step_family(lead.window.mode[i]); family != stamped) {
                    serve::step_family(family, lead.scope.stream);
                    stamped = family;
                }
                const auto step_begin = log_call ? IssueClock::now() : issue_begin;
                struct IssueCharge {
                    bool on;
                    double& slot;
                    IssueClock::time_point begin;
                    ~IssueCharge() {
                        if (on) slot += std::chrono::duration<double, std::milli>(IssueClock::now() - begin).count();
                    }
                } charge{log_call, issue_ms[static_cast<std::size_t>(lead.window.mode[i]) % issue_ms.size()], step_begin};
                if (step.op == SerialOp::moe_combine && step.layer) {
                    join_cohort_combine(primaries, members, *step.layer,
                        [](CohortMember& member) -> Impl& { return *member.impl; },
                        [](Impl& owner, std::uint32_t layer) { owner.join_shared(layer); });
                }
                for (auto& tile : tiles) {
                    const bool wide_launched = [&] {
                        const auto row_limit = tiled_wide ? kCohortOperatorMaxRows :
                            cohort_width_limits(tile.members.size()).joint_rows;
                        if (member_projection(tile.lead().window.mode[i]) ||
                            (tile.end_chunk - tile.first_chunk <= 1U && cohort_step_rows() != 16U) ||
                            !cohort_wide_step(i, tile.members, tile.all_chunked, tile.union_order.has_value(), row_limit))
                            return false;
                        const HipLaunchScope active(tile.lead().scope);
                        return launch_cohort_wide(i, tile.members, tile.union_order);
                    }();
                    if (wide_launched) {
                        ++wide_count;
                        const auto mode = tile.lead().window.mode[i];
                        if (mode == KnownWindowStepMode::qsa_rows) ++wide_qsa_count;
                        if (mode == KnownWindowStepMode::routed_expert_union) {
                            ++wide_moe_count;
                            tile.union_rows = 0;
                            for (const auto& m : tile.members) {
                                m.impl->cohort_member = true;
                                tile.union_rows += m.run->rows();
                            }
                        }
                        for (auto& m : tile.members) {m.run->record_external_step(i);observe(m,i);}
                        continue;
                    }
                    for (std::size_t c = tile.first_chunk; c < tile.end_chunk; ++c) {
                        auto& chunk = chunks[c];
                        auto* primary = chunk.primary;
                        // An R8 primary leases metadata/stream only for R16. Wide launchers bind
                        // member rows; never bind 16 rows into the primary's R8 arena.
                        std::uint32_t chunk_rows = 0;
                        for (const auto& member : chunk.members) chunk_rows += member.run->rows();
                        if (primary && chunk_rows==primary->logical_rows() && !member_projection(primary->window.mode[i]) &&
                            primary->cohort_step_shared(i, chunk.members)) {
                            {
                                const HipLaunchScope active(primary->scope);
                                primary_launched[c] = 1;
                                if (primary->window.mode[i] == KnownWindowStepMode::routed_expert_union) {
                                    union_ran[c] = 1;
                                    for (const auto& m : chunk.members) m.impl->cohort_member = true;
                                }
                                primary->launch_cohort_shared(i, chunk.members);
                            }
                            for (auto& m : chunk.members) {m.run->record_external_step(i);observe(m,i);}
                            ++shared_count;
                            continue;
                        }
                        ++own_count;
                        if (log_call) ++own_modes[static_cast<int>(chunk.members[0].impl->window.mode[i])];
                        for (auto& m : chunk.members) {
                            const HipLaunchScope active(m.impl->scope);
                            if (m.impl->window.mode[i] == KnownWindowStepMode::routed_expert_union)
                                m.impl->cohort_member = false;
                            m.run->launch_step(i);
                        }
                    }
                }
            }
            cohort_last_wide() = wide_count != 0U;
            if (log_call) {
                std::uint32_t total = 0;
                for (const auto& m : members) total += m.run->rows();
                std::fprintf(stderr, "cohort call %llu: %zu chunks, %zu sessions, %u rows, %zu steps: wide %u, chunk-shared %u, own %u (modes",
                    static_cast<unsigned long long>(call), chunks.size(), members.size(), total, steps, wide_count, shared_count, own_count);
                for (const auto& [mode, n] : own_modes) std::fprintf(stderr, " %d:%u", mode, n);
                std::size_t union_active = 0, union_rows = 0;
                for (const auto& tile : tiles) if (tile.union_rows != 0U) {
                    union_active += tile.union_order->active;
                    union_rows += tile.union_rows;
                }
                std::fprintf(stderr, "), wide-moe %u, union active %zu/%zu, tiles %zu, wide-qsa %u, issue_ms %.3f (by mode",
                    wide_moe_count, union_active, union_rows, tiles.size(), wide_qsa_count,
                    std::chrono::duration<double, std::milli>(IssueClock::now() - issue_begin).count());
                for (std::size_t mode = 0; mode < issue_ms.size(); ++mode)
                    if (issue_ms[mode] > 0.0) std::fprintf(stderr, " %zu:%.3f", mode, issue_ms[mode]);
                // QSA tiles of this call by part 2 route and sessions by pool (known_window_qsa_tile_route).
                const auto qsa_census = known_window_qsa_tile_census_take();
                std::fprintf(stderr, "), qsa-routes merged-verify %u prelude-per-session %u per-session %u merged %u segments %u, "
                    "qsa-pools committed %u window %u none %u\n", qsa_census[0], qsa_census[1], qsa_census[2], qsa_census[3],
                    qsa_census[4], qsa_census[5], qsa_census[6], qsa_census[7]);
            }
            // STRIX_SERVE_CYCLE_PACK: every owner of the cycle runs on the lead stream (checked at launch), so the
            // records each owner's complete() reads with its own copy and fence are gathered by one kernel and
            // fenced once; the owners then check them in the same order as below.
            for(auto& m:members) m.capture->enqueue_device_acceptance(m.impl->gdn_row_span_config.control);
            host_phase_mark("7a cohort launch");
            const bool pack = [&] {
                if (!session::serve_cycle_pack_choice(members.size()).on) return false;
                session::CyclePackLayout layout;
                for (std::size_t c = 0; c < chunks.size(); ++c)
                    if (chunks[c].primary && !chunks[c].primary->plan_packed_completion(layout, !union_ran[c])) return false;
                for (const auto& tile : tiles)
                    if (tile.union_rows && !layout.try_add(sizeof(q51_known_rows::Summary))) return false;
                for (const auto& m : members)
                    if (!m.impl->plan_packed_completion(layout, m.impl->cohort_member)) return false;
                return true;
            }();
            if (pack) {
                if (!lead.cycle_pack) lead.cycle_pack = std::make_unique<session::CyclePack>();
                auto& cycle = *lead.cycle_pack;
                cycle.begin();
                for (std::size_t c = 0; c < chunks.size(); ++c) {
                    auto* primary = chunks[c].primary;
                    if (!primary) continue;
                    primary->cohort_member = !union_ran[c];
                    struct Reset { bool& flag; ~Reset() { flag = false; } } reset{primary->cohort_member};
                    primary->stage_packed_completion(cycle);
                }
                for (auto& tile : tiles) if (tile.union_rows)
                    tile.summary = static_cast<const q51_known_rows::Summary*>(cycle.add(
                        reinterpret_cast<const void*>(tile.lead().cohort_union(tile.union_rows).memory.arena_base),
                        sizeof(q51_known_rows::Summary)));
                for (auto& m : members) m.impl->stage_packed_completion(cycle);
                cycle.gather(lead.scope.stream);
                cycle.wait(lead.scope.stream);
            }
            for (std::size_t c = 0; c < chunks.size(); ++c) {
                auto* primary = chunks[c].primary;
                if (!primary) continue;
                primary->require_shared_joined();
                // The primary checks its D1 record and, when the union ran on it, the union summary.
                const HipLaunchScope active(primary->scope);
                primary->cohort_member = !union_ran[c];
                struct Reset { bool& flag; ~Reset() { flag = false; } } reset{primary->cohort_member};
                primary->complete();
            }
            for (auto& tile : tiles) if (tile.union_rows && !pack) {
                // All owners share the lead stream. Its completion below fences the per-tile metadata reads.
                auto& owner = tile.lead();
                if (!owner.wide_union_host) {
                    void* p = nullptr;
                    hip_check(hipHostMalloc(&p, sizeof(q51_known_rows::Summary), hipHostMallocDefault), "allocate wide cohort union summary");
                    owner.wide_union_host = static_cast<q51_known_rows::Summary*>(p);
                }
                hip_check(hipMemcpyAsync(owner.wide_union_host,
                    reinterpret_cast<const void*>(owner.cohort_union(tile.union_rows).memory.arena_base),
                    sizeof(q51_known_rows::Summary), hipMemcpyDeviceToHost, lead.scope.stream), "read wide cohort routed union metadata");
                tile.summary = owner.wide_union_host;
            }
            const bool lead_defers = lead.defer_current; // complete() clears it; a deferred lead leaves its stream running
            for (auto& m : members) {
                const HipLaunchScope active(m.impl->scope);
                m.run->complete();
                m.impl->require_shared_joined();
            }
            host_phase_mark("7b cohort completion");
            if (lead_defers && std::ranges::any_of(tiles, [](const auto& tile) { return tile.union_rows != 0U; }))
                hip_check(hipStreamSynchronize(lead.scope.stream), "complete wide cohort union read");
            for (const auto& tile : tiles) if (tile.union_rows) {
                const auto s = *tile.summary;
                const auto active = static_cast<std::uint32_t>(tile.union_order->active);
                const auto assignments = active * tile.lead().routed_config.top_k;
                if (s.status || s.version != 1U || s.logical_rows != active || s.assignments != assignments ||
                    !s.touched || s.touched > assignments || s.batches < s.touched || s.batches > assignments ||
                    s.duplicate_assignments > assignments || std::any_of(s.reserved, s.reserved + 8U, [](auto v) { return v != 0U; }))
                    throw std::runtime_error("wide cohort routed union metadata disagrees with its completed window");
            }
        } catch (...) {
            for (auto& m : members) {
                if (m.begun) m.capture->abort();
                if (m.run) m.run->fail();
                else if (m.launched || m.begun) {
                    m.impl->failed = true;
                    if (m.begun) m.impl->guard.recover_or_fail_stop();
                }
                m.impl->failed = true;
                m.impl->packed_completion = false;
            }
            for (std::size_t c = 0; c < chunks.size(); ++c) {
                if (!chunks[c].primary) continue;
                chunks[c].primary->failed = true;
                chunks[c].primary->packed_completion = false;
                if (primary_launched[c]) chunks[c].primary->guard.recover_or_fail_stop();
            }
            throw;
        }
        std::vector<HipMtpTargetWindowExecution> out(members.size());
        try {
            for (std::size_t a = 0; a < members.size(); ++a) {
                auto& m = members[a];
                out[a].execution = m.run->publish();
                out[a].batch = m.capture->seal(*m.session);
            }
        } catch (...) {
            for (auto& m : members) {
                m.capture->abort();
                m.session->health = SerialSessionHealth::poisoned; m.session->arithmetic_lineage.tainted = true;
                m.impl->failed = true; m.impl->guard.recover_or_fail_stop();
            }
            for (auto& chunk : chunks) if (chunk.primary) chunk.primary->failed = true;
            throw;
        }
        for (std::size_t c = 0; c < chunks.size(); ++c)
            if (union_ran[c]) {
                auto& primary = *chunks[c].primary;
                const auto& first = chunks[c].members[0];
                primary.last_union_observation = HipKnownPrefixUnionObservation{first.session->next_position - first.impl->logical_rows(),
                    primary.last_union_layer, primary.pending_union_summary};
            }
        return out;
    }
    KnownWindowResult execute(SerialSessionContext& session, std::span<const std::uint32_t> tokens,
        const std::function<void()>& before_publish = {},
        const std::shared_ptr<HipMtpTargetWindowCapture>& capture = {},HipMtpTargetWindowBatch* batch=nullptr,
        bool skip_head=false,const HipMtpResidentDraft* resident=nullptr,
        hipEvent_t completion_event=nullptr) {
        // STRIX_QPF2K_SCHED bit 2: any exception of this call while a previous block of this owner is still unchecked
        // poisons the session (that block's results were published before their checks) and drains the stream.
        struct PendingGuard {
            Impl& self; SerialSessionContext& session; int uncaught;
            ~PendingGuard() {
                if (std::uncaught_exceptions() > uncaught && self.deferred_pending >= 0) {
                    session.health = SerialSessionHealth::poisoned; session.arithmetic_lineage.tainted = true;
                    self.failed = true; self.deferred_pending = -1;
                    try { self.guard.recover_or_fail_stop(); } catch (...) { std::terminate(); }
                }
            }
        } pending_guard{*this, session, std::uncaught_exceptions()};
        if (failed) throw std::logic_error("known-window native owner cannot be reused after an exception");
        if (skip_head && (!prefill || capture || before_publish))
            throw std::invalid_argument("known-window headless execution is a plain tiled prefill block only");
        if(executing)throw std::logic_error("known-window native owner cannot execute recursively");
        ExecutionLease execution_lease(executing);
        bool owned_eager_scope_admitted=false,actual_window_committed=false;
        const PreparedCapture* observed=nullptr;
        // STRIX_PREFILL_TIMING=1: host milliseconds of the owner's own phases around a tiled block (stderr).
        static const bool timing=strix::envcfg::flag("STRIX_PREFILL_TIMING", false);
        auto mark=std::chrono::steady_clock::now();
        const auto lap=[&](const char* name) {
            if(!timing || !prefill) return;
            const auto now=std::chrono::steady_clock::now();
            std::fprintf(stderr,"prefill owner %-10s %8.2f ms\n",name,std::chrono::duration<double,std::milli>(now-mark).count());mark=now;
        };
        try {
            // STRIX_QPF2K_SCHED bit 4: a partial tiled block (the first rows of the T arena).
            const bool partial=partial_current;
            partial_current=false;
            if(partial ? (!prefill || capture || tokens.size()<16U || tokens.size()%8U || tokens.size()>logical_rows()) :
                    tokens.size()!=logical_rows())
                throw std::invalid_argument("known-window native input row count differs from its compiled window");
            block_rows=static_cast<std::uint32_t>(tokens.size());
            if (current_hip_launch_context())
                throw std::invalid_argument("known-window native owner cannot nest a HIP launch scope");
            validate_metadata();
            lap("metadata");
            prepare_prefill_union();
            if(capture){
                if(prefill || !batch)throw std::invalid_argument("MTP typed target capture supports closed windows only");
                observed=&prepared_capture(capture);
                capture->begin(this,session,tokens);
            }
            owned_eager_scope_admitted=true;
            auto execution_scope=scope;
            struct ActiveResident {
                Impl& self;
                ActiveResident(Impl& s,const HipMtpResidentDraft* r):self(s){
                    self.active_resident=r;self.active_resident_collection.open();}
                ~ActiveResident(){self.active_resident=nullptr;self.active_resident_collection.open();}
            } active_resident_scope(*this,resident);
            if(resident) {
                execution_scope.mtp_device_drafts=resident->tokens;
                execution_scope.mtp_window_begin=resident->position;
                execution_scope.mtp_window_rows=block_rows;
                if(block_rows>active_resident_tokens.size()) throw std::invalid_argument("MTP resident window exceeds eight rows");
                active_resident_tokens.fill(0U);active_resident_tokens[0]=tokens.front();
                hip_check(hipStreamWaitEvent(scope.stream,resident->ready,0),"join MTP resident drafts");
            }
            if (pair_execution && capture && !prefill) {
                execution_scope.mtp_window_begin = session.next_position;
                execution_scope.mtp_window_rows = block_rows;
            }
            const HipLaunchScope active(execution_scope);
            lap("scope");
            KnownWindowExecutionHooks hooks;
            // PF-2: no deferred routed merge outlives this run (a failed run abandons its rows).
            struct RoutedMergeScope {
                RoutedMergeScope() { moe_experts_known_prefill_deferred_merge_drop(); }
                ~RoutedMergeScope() { moe_experts_known_prefill_deferred_merge_drop(); }
            } routed_merge_scope;
            hooks.preflight_scope = [&] { validate_scope(); };
            hooks.preflight_plan = [&] { validate_metadata(); };
            if(prefill_service) {
                hooks.bundle_closed=[this]{return prefill_bundle_closed();};
                hooks.yield_point=[this](std::size_t){service_boundary();};
            }
            const auto moe_fused_before = moe_fused_inject;
            hooks.complete = [&, moe_fused_before] {
                if(moe_experts_known_prefill_deferred_merge())
                    throw std::logic_error("known prefill deferred routed merge was left without its HC step");
                // Execution witness (STRIX_QPF2K_MOE_FUSED_INJECT=1): who formed this block's routed merges.
                if(prefill && prefill_moe_fused_inject_enabled()) {
                    const auto n = moe_fused_inject.since(moe_fused_before);
                    if(!n.settled()) throw std::logic_error("known prefill deferred routed merges were not all formed");
                    std::fprintf(stderr,"qpf2k moe fused inject block rows %u routed_steps %llu armed %llu deferred %llu fused_hc %llu fused_combine %llu standalone %llu\n",
                        block_rows,static_cast<unsigned long long>(n.routed_steps),static_cast<unsigned long long>(n.armed),
                        static_cast<unsigned long long>(n.deferred),static_cast<unsigned long long>(n.hc_prologue),
                        static_cast<unsigned long long>(n.combine),static_cast<unsigned long long>(n.standalone));
                }
                if(capture) capture->enqueue_device_acceptance(gdn_row_span_config.control);
                if(completion_event) hip_check(hipEventRecord(completion_event,scope.stream),"record MTP target completion");
                complete();
                if(resident) {
                    const auto proposals=resident_proposals();
                    capture->set_completed_inputs(tokens.front(),proposals.first(block_rows-1U));
                }
                if(capture) capture->completed_before_publish();
                if(before_publish) before_publish();
            };
            hooks.quiesce_or_fail_stop = [&] {
                failed = true;
                if (shared_detach && shared_detach->side) (void)hipStreamSynchronize(shared_detach->side);
                guard.recover_or_fail_stop();
            };
            hooks.position_reader_implementations = position_readers;
            hooks.record_actual_window_lineage=static_cast<bool>(capture);
            fused_hc_step=SIZE_MAX;folded_steps.clear();
            const bool detach=!prefill && !pair_execution && shared_detach_enabled(),
                fuse_hc=!prefill && !pair_execution && hc_inject_fusion_enabled(),
                fold=!prefill && !pair_execution && (inject_norm_enabled() || combine_inject_enabled() || commit_combine_enabled());
            if(detach || fuse_hc || fold)
                hooks.before_step=[&,detach,fuse_hc,fold](std::size_t i,const std::vector<std::vector<ExecutionDispatchContext>>& contexts) {
                    // Folded steps first; the shared-expert join (at the MoE combine) precedes a fold started there.
                    // A window fold that already took an inject step leaves nothing for the persistent HC fusion.
                    if(fold && !folded_steps.empty() && folded_steps.front()==i) return fold_window_steps(i,contexts);
                    if(fuse_hc && fuse_hc_inject(i,contexts)) return true;
                    if(detach && detach_shared(i,contexts)) return true;
                    return fold && fold_window_steps(i,contexts);
                };
            hooks.static_preflight_memo=&static_preflight_memo;
            hooks.skip_head=skip_head;
            hooks.partial_rows=partial;
            const auto pp_native_range = qwen_pp::step_or_process_range(qwen_pf_layer_range_text(),
                static_cast<std::uint32_t>(model.hidden_layers));
            if (!pp_native_range.enabled || pp_native_range.begin == 0) {
                prefill_folded.clear();
                pp_seam_valid = false;
            }
            auto pp_profile_start = std::chrono::steady_clock::time_point{};
            if (prefill && qwen_pp::pipe_context.pipe && qwen_pp::pipe_profile_enabled()) {
                hooks.prefill_profile_boundary = [&](std::optional<std::uint32_t> layer, bool begin) {
                    // Includes detached streams; do not call complete() or publish state here.
                    hip_check(hipDeviceSynchronize(), "pair prefill layer profile fence");
                    const auto now = std::chrono::steady_clock::now();
                    if (begin) { pp_profile_start = now; return; }
                    const auto& pair = qwen_pp::pipe_context;
                    const auto name = layer ? std::to_string(*layer) : std::string("lm_head");
                    std::fprintf(stderr, "qwen-pair-profile {\"kind\":\"layer\",\"rank\":%u,\"chunk\":%llu,\"rows\":%u,\"layer\":\"%s\",\"ms\":%.9f}\n",
                        pair.rank, static_cast<unsigned long long>(pair.sequence), block_rows, name.c_str(),
                        std::chrono::duration<double, std::milli>(now - pp_profile_start).count());
                };
            }
            if (prefill && pp_native_range.enabled) {
                hooks.prefill_seam = [&](bool save, std::uint32_t seam_rows,
                    const std::function<ExecutionDispatchContext(std::uint32_t)>& hc_context,
                    const std::function<ExecutionDispatchContext(std::uint32_t)>& inject_context) {
                    pp_seam(save, seam_rows, hc_context, inject_context, tokens);
                };
                if (qwen_pp::dump_enabled() && (!qwen_pp::pipe_context.pipe || qwen_pp::pipe_context.rank == 1U))
                    hooks.prefill_layer_input = [this](std::size_t pp_step, std::uint32_t pp_rows,
                        const std::function<ExecutionDispatchContext(std::uint32_t)>& pp_context) {
                        pp_dump_layer_input(pp_step, pp_rows, pp_context);
                    };
            }
            // Rank-split seams carry folded markers for the env folds; the capability fold (bit-identical, TURBO default)
            // runs in layer-range runs too, with its folded steps kept inside the range (prefill_fold, pp_fold_end).
            pp_fold_end = pp_native_range.enabled && pp_native_range.end < model.hidden_layers ? pp_native_range.end : UINT32_MAX;
            // STRIX_QWEN_PF_PAIR_FOLD=0: the capability fold stays off inside a pair layer-range run (governed rollback of
            // the seam-boundary fold handling; single-node runs keep their capability set). Default on, same bits.
            const bool capability_hc_fold = capability_f16(kFastPrefillCapHcInjectNorm) &&
                !(pp_native_range.enabled && !strix::envcfg::flag("STRIX_QWEN_PF_PAIR_FOLD", true));
            hc_fold_declined_bytes = UINT64_MAX;
            // PF-2 installs the hook on its own: its fused combine also runs where no HC fold is selected.
            if (prefill && (capability_hc_fold || hyper_mix_prefill_fold_enabled(false) || hyper_mix_prefill_fold_enabled(true) ||
                    prefill_moe_fused_inject_enabled()))
                hooks.prefill_before_step = [this, capability_hc_fold, single_device_run = !pp_native_range.enabled](std::size_t i,
                    const std::function<std::span<const ExecutionDispatchContext>()>& rows,
                    const std::function<bool(std::size_t)>& full, const std::function<std::vector<ExecutionDispatchContext>(std::size_t)>& contexts_of) {
                    if (prefill_defer_routed_merge(i, rows, full)) return true;
                    return prefill_fold(i, rows, full, contexts_of, capability_hc_fold, single_device_run);
                };
            hooks.preflight_memo=&preflight_memo;hooks.recipe_memo=&recipe_memo;hooks.preflight_slots=&preflight_slots;
            hooks.rows_binding_cache=&rows_binding_cache;
            hooks.arena_index=&arena_index;
            if(prefill) {
                hooks.after_step=qrtx_step_dump_observer(prefill_observer,block_rows);
                // The step dump (STRIX_QRTX_STEP_DUMP) reads every step: no step predicate then.
                if(hooks.after_step&&!qrtx_step_dump_path()) hooks.after_step_observes=prefill_observes;
                // STRIX_QPF2K_SCHED: prefill schedule hook. A step observer (MTP tap copies, step dumps) of a detached step
                // runs on the side stream before that step's join is recorded (prefill_observe).
                if(prefill_schedule()||router_overlap_enabled()) {
                    prefill_observed=static_cast<bool>(hooks.after_step);prefill_join_due=0U;reset_late_shared();reset_route_overlap();
                    route_observes=hooks.after_step_observes;
                    const auto route_forks_before=route_ledger.forks(),route_overlapped_before=route_ledger.overlapped(),
                        route_serial_before=route_ledger.serial_joins(),route_declined_before=route_declined;
                    const auto route_reason_before=route_decline_reason;
                    const auto detached_before=prefill_detached_shared;
                    const auto late_before=prefill_late_launched,fallback_before=prefill_late_fallback;
                    const auto deferred_before=deferred_blocks,checked_before=deferred_checked;
                    // The step hook only when a bit can detach a step (1, 64): without them prefill_schedule_step takes no
                    // step and its joins have nothing pending, and an installed hook keeps the final-block cone to the
                    // final mix (known_prefix_prefill_runtime.cpp, STRIX_PREFILL_FINAL_CONE=2).
                    if((prefill_schedule()&65U)||router_overlap_enabled())
                        hooks.prefill_step=[this](std::size_t i,std::span<const ExecutionDispatchContext> rows){return prefill_schedule_step(i,rows);};
                    if(prefill_observed)
                        hooks.after_step=[this,inner=hooks.after_step](std::size_t i,const std::function<ExecutionDispatchContext(std::uint32_t)>& row){
                            prefill_observe(i,row,inner);};
                    hooks.complete=[&,inner=hooks.complete,detached_before,deferred_before,checked_before,late_before,fallback_before,
                            route_forks_before,route_overlapped_before,route_serial_before,route_declined_before,route_reason_before]{
                        if(prefill_join_due) throw std::logic_error("known prefill detached step left without its join");
                        settle_late_shared();
                        if(late_shared_due){launch_late_shared(scope.stream);++prefill_late_fallback;}
                        if(route_ledger.complete()==prefill_router_overlap::Action::join) join_route();
                        join_all_shared();inner();
                        // Execution witness (STRIX_QPF2K_ROUTER_OVERLAP): routers of this block on the side stream, those
                        // with their shared expert beside them, those joined in the serial order, and declined steps.
                        if(router_overlap_enabled()) {
                            // Declines by reason (prefill_router_overlap::name), e.g. " step-observer=40"; empty when none.
                            std::string route_reasons;
                            for(std::size_t reason=0;reason<route_decline_reason.size();++reason)
                                if(const auto reason_count=route_decline_reason[reason]-route_reason_before[reason])
                                    route_reasons+=std::string(" ")+prefill_router_overlap::name(static_cast<prefill_router_overlap::Decline>(reason))+"="+std::to_string(reason_count);
                            std::fprintf(stderr,"qpf2k router overlap block rows=%u forked=%llu overlapped=%llu serial=%llu declined=%llu%s\n",block_rows,
                                static_cast<unsigned long long>(route_ledger.forks()-route_forks_before),
                                static_cast<unsigned long long>(route_ledger.overlapped()-route_overlapped_before),
                                static_cast<unsigned long long>(route_ledger.serial_joins()-route_serial_before),
                                static_cast<unsigned long long>(route_declined-route_declined_before),route_reasons.c_str());
                        }
                        // Execution witness (STRIX_QPF2K_SCHED): detached shared-expert steps of this block.
                        // S2: whether this block was deferred, deferred blocks checked in its completion, still pending.
                        std::fprintf(stderr,"qpf2k sched block rows %u detached_shared %llu late %llu fallback %llu deferred %llu checked %llu pending %d\n",block_rows,
                            static_cast<unsigned long long>(prefill_detached_shared-detached_before),
                            static_cast<unsigned long long>(prefill_late_launched-late_before),
                            static_cast<unsigned long long>(prefill_late_fallback-fallback_before),
                            static_cast<unsigned long long>(deferred_blocks-deferred_before),
                            static_cast<unsigned long long>(deferred_checked-checked_before),deferred_pending>=0?1:0);
                    };
                }
            }
            // a window step observer only for windows without a tiled prefill (as 0998a0e5: never over the prefill observer)
            if(!prefill && window_observer) hooks.after_step=window_observer;
            if(!prefill) hooks.run_cache = &run_cache;
            const auto first_position=session.next_position;
            const auto execute_resident_graph=[&] {
                KnownWindowRun run(window,serial,resources,scratch,session,tokens,
                    observed->pointers,observed->recorded_r2,observed->recorded_rows,hooks);
                const auto work=[&] {for(std::size_t step=0;step<run.steps();++step)run.launch_step(step);};
                try {
                    if(pair_execution) {
                        auto& input = *static_cast<dist::lockstep::WindowInputs*>(pair_inputs.get());
                        if (tokens.empty() || tokens.size() > std::size(input.tokens))
                            throw std::invalid_argument("unsupported lockstep verify width");
                        input.position = first_position;
                        const auto live = resident ? resident_row_tokens() : tokens;
                        if (live.size() != tokens.size()) throw std::invalid_argument("resident window input count differs");
                        std::copy(live.begin(), live.end(), input.tokens);
                        if (ple_window && pair_execution->replay) {
                            for (std::size_t step = 0; step < run.steps(); ++step) {
                                if (window.mode[step] == KnownWindowStepMode::ple_rows)
                                    ple_window->stage_verify(run.step_rows(step), live);
                            }
                        }
                        hip_check(hipMemcpyAsync(pair_storage.get(), &input, sizeof(input), hipMemcpyHostToDevice,
                            scope.stream), "update retained window inputs");
                        const dist::lockstep::WindowFrontier frontier(pair_device);
                        run_pair_regions(run,*observed,*capture);
                        run.complete();
                        return run.publish();
                    }
                    const bool use_device_frontier = block_rows <= ResidentWindowFrontier::kMaxPositions;
                    if (use_device_frontier) {
                        ensure_resident_frontier();
                        auto& host_frontier = *static_cast<ResidentWindowFrontier*>(resident_frontier_host.get());
                        for (std::uint32_t r = 0; r < block_rows; ++r) host_frontier.positions[r] = first_position + r;
                        host_frontier.token0 = tokens.front();
                        host_frontier.status = 0U;
                        std::atomic_thread_fence(std::memory_order_release);
                    }
                    const spec::MtpWindowGraphKey key{block_rows,0U,
                        resources.session_state_layout->context_tokens,window.window_execution_identity,
                        window.window_kernel_plan_identity,scratch.allocation_generation,
                        {scratch.arena_base,reinterpret_cast<std::uintptr_t>(resident->tokens),
                            reinterpret_cast<std::uintptr_t>(capture.get()),
                            resources.session_state_memory->device_base,
                            current_execution_telemetry()?1U:0U},
                        use_device_frontier?spec::MtpWindowFrontierSource::device_frontier:spec::MtpWindowFrontierSource::host_scalars,
                        use_device_frontier?reinterpret_cast<std::uintptr_t>(resident_frontier_device):0U,
                        use_device_frontier?resident_frontier_generation:0U};
                    const spec::MtpWindowFrontier frontier{first_position,tokens.front(),0U};
                    const auto action=resident_graph.action(key,frontier);
                    bool used_device_frontier_graph = false;
                    if(action==spec::MtpWindowGraphAction::replay && resident_graph_capture.lock()==capture) {
                        run.replay_launch_receipt(resident_graph_receipt);
                        resident_graph.launch(scope.stream);
                        capture->mark_graph_rows(true);
                        used_device_frontier_graph = use_device_frontier;
                    } else if(action==spec::MtpWindowGraphAction::capture) {
                        auto initial_receipt=run.launch_receipt();
                        const auto capture_work = [&] {
                            if (use_device_frontier) {
                                const HipMtpWindowFrontierScope frontier_scope({
                                    resident_frontier_device->positions, &resident_frontier_device->token0,
                                    &resident_frontier_device->status, resources.session_state_layout->context_tokens,
                                    first_position, block_rows});
                                work();
                            } else work();
                        };
                        if(resident_graph.record(key,frontier,scope.stream,capture_work)) {
                            resident_graph_receipt=run.launch_receipt();
                            resident_graph_capture=capture;
                            resident_graph.launch(scope.stream);
                            used_device_frontier_graph = use_device_frontier;
                        } else {
                            run.restore_launch_receipt(std::move(initial_receipt));
                            capture->mark_graph_rows(false);
                            work();
                        }
                    } else work();
                    run.complete();
                    if (used_device_frontier_graph) {
                        std::atomic_thread_fence(std::memory_order_acquire);
                        const auto& host_frontier = *static_cast<const ResidentWindowFrontier*>(resident_frontier_host.get());
                        if (host_frontier.status != 0U)
                            throw std::runtime_error("resident window graph device validation failed");
                    }
                } catch(...) {run.fail();throw;}
                return run.publish();
            };
            const bool graph=resident && !config.moe_expansion.active() && spec::mtp_window_graph_enabled() && !hooks.before_step &&
                !hooks.after_step && !window_observer && !resources.qsa_committed_pool && !qsa_config.window_pool && !ple_window;
            const bool paired=pair_execution && capture && !prefill;
            auto result=(graph || paired) ? execute_resident_graph() : prefill ? execute_known_prefix_prefill_eager(*prefill,serial,resources,scratch,session,tokens,
                launch_plans.front(),r2_entries,rows_entries,hooks,prefill_entries) :
                execute_known_prefix_window_eager(window, serial, resources, scratch, session, tokens,
                    capture?std::span<const CompiledLaunchPlan* const>(observed->pointers):std::span<const CompiledLaunchPlan* const>(launch_pointers),
                    capture?std::span<const KnownWindowR2Entry>(observed->recorded_r2):std::span<const KnownWindowR2Entry>(r2_entries),
                    capture?std::span<const KnownWindowRowsEntry>(observed->recorded_rows):std::span<const KnownWindowRowsEntry>(rows_entries),hooks);
            actual_window_committed=true;
            lap("eager");
            require_shared_joined();
            if(capture)*batch=capture->seal(session);
            if(window.routed_expert_union_steps)
                last_union_observation=HipKnownPrefixUnionObservation{first_position+(prefill&&!full_prefill_union()?(prefill->logical_rows/8U-1U)*8U:0U),last_union_layer,pending_union_summary};
            lap("after");
            return result;
        } catch(const KnownPrefillCancelled&) {
            reset_late_shared(); // STRIX_QPF2K_SCHED bit 64: no armed stage hook of this owner survives the call
            defer_current=false;partial_current=false;prefill_service={};prefill_observer={};prefill_observes={};
            last_union_observation.reset();throw;
        } catch (...) {
            reset_late_shared();
            if(capture)capture->abort();
            if(actual_window_committed){session.health=SerialSessionHealth::poisoned;session.arithmetic_lineage.tainted=true;}
            failed = true;
            // A rejected foreign capture/scope must never be drained here.
            if(owned_eager_scope_admitted) guard.recover_or_fail_stop();
            throw;
        }
    }
    // ---- Segmented prefill: the blocks of several sessions in one run over this owner's arena ----
    // STRIX_PROMPT_BATCH_SHARED (comma list of hc, router, moe, elementwise, shared, or "all"; default
    // "hc,router,moe,elementwise"; "none" runs every step per segment): the families whose prefill step runs once
    // for the rows of every segment. Each of them computes a row from that row's input and the weights only.
    static bool segment_family_shared(std::string_view family) {
        static const std::string list = [] {
            const char* v = ::strix::levers::raw("STRIX_PROMPT_BATCH_SHARED");
            return std::string(v ? v : "hc,router,moe,elementwise");
        }();
        if (list == "all") return true;
        std::size_t at = 0;
        while (at <= list.size()) {
            const auto end = std::min(list.find(',', at), list.size());
            if (std::string_view(list).substr(at, end - at) == family) return true;
            at = end + 1U;
        }
        return false;
    }
    bool segment_shared_step(std::size_t i) const {
        switch (window.mode[i]) {
        case KnownWindowStepMode::hyper_mix_rows: return segment_family_shared("hc");
        case KnownWindowStepMode::moe_route_rows: return segment_family_shared("router");
        case KnownWindowStepMode::routed_expert_union: return full_prefill_union() && segment_family_shared("moe");
        case KnownWindowStepMode::inject_rows:
        case KnownWindowStepMode::moe_combine_rows: return segment_family_shared("elementwise");
        case KnownWindowStepMode::shared_rows: return segment_family_shared("shared");
        default: return false;
        }
    }
    struct PrefillSegment {
        Impl* own = nullptr;
        SerialSessionContext* session = nullptr;
        std::span<const std::uint32_t> tokens;
        bool head = false;
        HipKnownPrefixWindow::PrefillStepObserver observer;
    };
    [[nodiscard]] bool supports_segment(const Impl& member, std::size_t rows, bool head) const {
        return prefill && member.prefill && known_prefill_group_supports_segment(prefill->output_policy,
            prefill->logical_rows, member.prefill->output_policy, member.prefill->logical_rows, rows, head) &&
            member.serial.execution_identity == serial.execution_identity && same_model(member.resources, resources) &&
            member.config.fast_prefill_components == config.fast_prefill_components && member.config.dense_a8 == config.dense_a8 &&
            member.config.qsa_fast_int8 == config.qsa_fast_int8 &&
            member.config.capability_prefill_f16 == config.capability_prefill_f16 &&
            member.config.prefill_hc_recompute_default == config.prefill_hc_recompute_default &&
            config.prefill_projections.empty() && member.config.prefill_projections.empty();
    }
    std::vector<KnownWindowResult> execute_segments(std::span<const PrefillSegment> requests, bool stage_ple) {
        if (failed) throw std::logic_error("known-window native owner cannot be reused after an exception");
        if (executing) throw std::logic_error("known-window native owner cannot execute recursively");
        if (!prefill || requests.empty() || !known_prefill_group_supports_output(prefill->output_policy, false))
            throw std::invalid_argument("segmented prefill runs on a terminal-row or state-only tiled prefill owner");
        ExecutionLease execution_lease(executing);
        bool owned_eager_scope_admitted = false, committed = false;
        std::vector<KnownPrefillSegment> segments(requests.size());
        try {
            if (current_hip_launch_context()) throw std::invalid_argument("known-window native owner cannot nest a HIP launch scope");
            std::uint32_t total = 0;
            for (std::size_t s = 0; s < requests.size(); ++s) {
                const auto& r = requests[s];
                if (!r.own || !r.session || r.own->failed || (r.own->executing && r.own != this) ||
                    !supports_segment(*r.own, r.tokens.size(), r.head))
                    throw std::invalid_argument("segmented prefill member needs its own idle tiled owner of its rows, of this owner's execution and profile");
                if (r.own != this) r.own->validate_metadata();
                total += static_cast<std::uint32_t>(r.tokens.size());
                segments[s].session = r.session;
                segments[s].resources = &r.own->resources;
                segments[s].tokens = r.tokens;
                segments[s].head = r.head;
                segments[s].lineage_execution_identity = r.own->prefill->prefill_execution_identity;
                segments[s].lineage_kernel_plan_identity = r.own->prefill->prefill_kernel_plan_identity;
            }
            if (total > prefill->logical_rows) throw std::invalid_argument("segmented prefill rows exceed this owner's T");
            validate_metadata();
            // Reserve the CSR before launching any segment.
            prepare_prefill_union();
            if (full_prefill_union()) (void)prefill_union(total);
            owned_eager_scope_admitted = true;
            const HipLaunchScope active(scope);
            KnownWindowExecutionHooks hooks;
            hooks.preflight_scope = [&] { validate_scope(); };
            hooks.preflight_plan = [&] { validate_metadata(); };
            if(prefill_service) {
                hooks.bundle_closed=[this]{return prefill_bundle_closed();};
                hooks.yield_point=[this](std::size_t){service_boundary();};
            }
            hooks.complete = [&] { complete(); };
            hooks.quiesce_or_fail_stop = [&] {
                failed = true;
                if (shared_detach && shared_detach->side) (void)hipStreamSynchronize(shared_detach->side);
                guard.recover_or_fail_stop();
            };
            hooks.position_reader_implementations = position_readers;
            hooks.preflight_memo = &preflight_memo; hooks.recipe_memo = &recipe_memo; hooks.preflight_slots = &preflight_slots;
            hooks.rows_binding_cache = &rows_binding_cache;
            hooks.arena_index = &arena_index;
            KnownPrefillSegmentHooks segment_hooks;
            const char* stage_env=::strix::levers::raw("STRIX_PLE_PREPARED_ROWS_SERVE");
            segment_hooks.stage_ple = stage_ple && !(stage_env && stage_env[0]=='0');
            segment_hooks.shared = [this](std::size_t i) { return segment_shared_step(i); };
            if (std::any_of(requests.begin(), requests.end(), [](const auto& r) { return static_cast<bool>(r.observer); }))
                segment_hooks.after_step = [&](std::size_t step, std::size_t s, const std::function<ExecutionDispatchContext(std::uint32_t)>& row) {
                    if (requests[s].observer) requests[s].observer(step, row);
                };
            auto results = execute_known_prefix_prefill_segments_eager(*prefill, serial, scratch, segments, launch_plans.front(),
                r2_entries, rows_entries, hooks, prefill_entries, segment_hooks);
            committed = true;
            require_shared_joined();
            return results;
        } catch(const KnownPrefillCancelled&) {
            defer_current=false;partial_current=false;prefill_service={};
            last_union_observation.reset();throw;
        } catch (...) {
            if (committed)
                for (auto& g : segments) if (g.session) { g.session->health = SerialSessionHealth::poisoned; g.session->arithmetic_lineage.tainted = true; }
            failed = true;
            if (owned_eager_scope_admitted) guard.recover_or_fail_stop();
            throw;
        }
    }
};

namespace {
// Window and prompt-row owners build canonical launchers (BF16 streams, router on hidden slot 0).
HipLauncherCatalogConfig canonical_window_config(HipLauncherCatalogConfig config) {
    if (!config.residual_precision.canonical(config.activation))
        throw std::invalid_argument("known-prefix window owners keep the canonical BF16 residual streams");
    return config;
}
}  // namespace
HipKnownPrefixWindow::HipKnownPrefixWindow(CompiledKnownPrefixWindow window,
    CompiledSerialExecution serial_snapshot, ModelContract model, HipLauncherCatalogConfig config,
    const ExecutionRuntimeResources& serial_resources, ExecutionMemoryBinding window_scratch,
    HipLaunchContext scope, std::shared_ptr<const void> actual_owner,
    q51_known_rows::Workspace routed_union_workspace)
    : impl_(std::make_unique<Impl>(std::move(window), std::move(serial_snapshot), std::move(model),
          canonical_window_config(std::move(config)), serial_resources, window_scratch, scope, std::move(actual_owner),
          std::move(routed_union_workspace))) {}
HipKnownPrefixWindow::~HipKnownPrefixWindow() {
    // STRIX_QPF2K_GDN_OUT_PROLOGUE: the z side stream and events the GDN launcher created for this owner's stream are
    // drained and released before the owner's scratch (which the side stream writes) is freed. A no-op when the route
    // never ran on it; a later owner of the same stream creates its fork again on first use.
    if (impl_ && impl_->scope.stream) gdn_out_prologue_release(impl_->scope.stream);
}
HipKnownPrefixWindow::HipKnownPrefixWindow(CompiledKnownPrefixPrefill prefill,
    CompiledSerialExecution serial,ModelContract model,HipLauncherCatalogConfig config,
    const ExecutionRuntimeResources& resources,ExecutionMemoryBinding memory,HipLaunchContext scope,
    std::shared_ptr<const void> owner,q51_known_rows::Workspace workspace) {
    auto tile=prefill.tile8;
    impl_=std::make_unique<Impl>(std::move(tile),std::move(serial),std::move(model),canonical_window_config(std::move(config)),resources,memory,
        scope,std::move(owner),std::move(workspace),std::move(prefill));
}
KnownWindowResult HipKnownPrefixWindow::execute(SerialSessionContext& session, std::array<std::uint32_t, 2> tokens) {
    return impl_->execute(session, std::span<const std::uint32_t>(tokens));
}
KnownWindowResult HipKnownPrefixWindow::execute(SerialSessionContext& session, std::span<const std::uint32_t> tokens) {
    return impl_->execute(session,tokens);
}
bool HipKnownPrefixWindow::prepare_prefill_geometry(const SerialSessionContext& session) {
    if (impl_->lazy_prefill_csr && !impl_->prefill_routed_workspace.owner) return false;
    impl_->preflight_admission(session, {}, true);
    return true;
}
void HipKnownPrefixWindow::preflight_admission(const SerialSessionContext& session, std::span<const std::uint32_t> tokens) {
    impl_->preflight_admission(session, tokens);
}
KnownWindowResult HipKnownPrefixWindow::execute_without_head(SerialSessionContext& session, std::span<const std::uint32_t> tokens) {
    return impl_->execute(session,tokens,{},{},nullptr,true);
}
KnownWindowResult HipKnownPrefixWindow::execute_without_head_deferred(SerialSessionContext& session, std::span<const std::uint32_t> tokens) {
    if(!impl_->prefill || impl_->executing || impl_->failed) throw std::invalid_argument("deferred headless block requires an idle tiled prefill owner");
    struct Reset { bool& v; ~Reset(){v=false;} } reset{impl_->defer_current};
    impl_->defer_current=true;
    return impl_->execute(session,tokens,{},{},nullptr,true);
}
std::shared_ptr<const void> HipKnownPrefixWindow::producer_lifetime() const noexcept {return impl_->actual_owner;}
hipStream_t HipKnownPrefixWindow::producer_stream() const noexcept {return impl_->scope.stream;}
bool HipKnownPrefixWindow::completion_pending() const noexcept {return impl_->deferred_pending>=0;}
void HipKnownPrefixWindow::abandon_pending_completion() {
    if(impl_->deferred_pending<0) return;
    impl_->failed=true;impl_->deferred_pending=-1;
    impl_->guard.recover_or_fail_stop();
}
KnownWindowResult HipKnownPrefixWindow::execute_partial(SerialSessionContext& session, std::span<const std::uint32_t> tokens,
    bool head, bool defer) {
    if(!impl_->prefill || impl_->executing || impl_->failed) throw std::invalid_argument("partial tiled block requires an idle tiled prefill owner");
    struct Reset { bool& a; bool& b; ~Reset(){a=false;b=false;} } reset{impl_->partial_current,impl_->defer_current};
    impl_->partial_current=true;impl_->defer_current=defer&&!head;
    return impl_->execute(session,tokens,{},{},nullptr,!head);
}
void HipKnownPrefixWindow::finish_pending_completion() {
    if(impl_->executing) throw std::logic_error("deferred completion during execution");
    try {impl_->finish_deferred_completion();}
    catch(...) {impl_->failed=true;impl_->deferred_pending=-1;try{impl_->guard.recover_or_fail_stop();}catch(...){std::terminate();}throw;}
}
KnownWindowResult HipKnownPrefixWindow::execute_validated(SerialSessionContext& session,
    std::span<const std::uint32_t> tokens,const std::function<void()>& before_publish) {
    return impl_->execute(session,tokens,before_publish);
}
std::shared_ptr<HipMtpTargetWindowCapture> HipKnownPrefixWindow::prepare_mtp_target_capture(const HipMtpTargetWindowCapturePolicy& policy){
    if(impl_->failed || impl_->prefill || impl_->executing || current_hip_launch_context())throw std::invalid_argument("MTP target capture requires a live closed eager window");
    impl_->validate_metadata();
    auto capture=HipMtpTargetWindowCapture::create(impl_.get(),impl_->model,impl_->serial,impl_->window,impl_->resources,
        impl_->scratch,impl_->scope,impl_->actual_owner,policy);
    impl_->prepare_capture(capture);
    capture->use_device_greedy(impl_->greedy_replies);
    return capture;
}
HipMtpTargetWindowExecution HipKnownPrefixWindow::execute_mtp_captured(SerialSessionContext& session,std::span<const std::uint32_t> tokens,
    std::shared_ptr<HipMtpTargetWindowCapture> capture,const std::function<void()>& before_publish,std::uint32_t active_rows){
    if(!capture)throw std::invalid_argument("MTP target capture owner is absent");
    if(active_rows && (active_rows<2U || active_rows>logical_rows() || impl_->prefill))
        throw std::invalid_argument("known-window active rows must be 2..rows of a closed window");
    // Only the routed expert union reads it; without a union every row runs its experts (padding cost).
    struct ActiveRows {
        std::uint32_t& value;
        ActiveRows(std::uint32_t& v,std::uint32_t a):value(v){value=a;}
        ~ActiveRows(){value=0;}
    } scoped(impl_->active_rows,active_rows==logical_rows()?0U:active_rows);
    HipMtpTargetWindowExecution out;out.execution=impl_->execute(session,tokens,before_publish,capture,&out.batch);return out;
}
bool HipKnownPrefixWindow::supports_mtp_resident_inputs() const noexcept {
    const auto& i=*impl_;
    // PLE: every PLE step must be the window's PLE rows entry (HipPleKnownWindow). Its host n-gram lookup then
    // takes the resident window's actual tokens (resident_row_tokens: the device drafts, collected when the
    // PLE step is reached), through the same lookup, staging and history commit as a host-token window.
    bool ple_steps=false,ple_rows=true;
    for(std::size_t s=0;s<i.serial.execution.steps.size();++s)
        if(i.serial.execution.steps[s].op==SerialOp::ple) {
            ple_steps=true;
            ple_rows=ple_rows && i.window.mode[s]==KnownWindowStepMode::ple_rows;
        }
    const bool ple=ple_steps ? ple_rows && i.ple_window!=nullptr : !i.ple_window && !i.resources.ple_embedding_lookup;
    return !i.prefill && ple && !i.resources.distributed_stage && !i.window_observer && i.greedy_replies;
}
HipMtpTargetWindowExecution HipKnownPrefixWindow::execute_mtp_resident(SerialSessionContext& session,
    std::uint32_t pending,const HipMtpResidentDraft& draft,std::shared_ptr<HipMtpTargetWindowCapture> capture) {
    if(!supports_mtp_resident_inputs() || !capture || !draft.tokens || !draft.ready || !draft.collect ||
        draft.position!=session.next_position || draft.count<logical_rows()-1U || logical_rows()>8U)
        throw std::invalid_argument("MTP resident input requires an admitted closed target window");
    hipEvent_t event=nullptr;
    hip_check(hipEventCreateWithFlags(&event,hipEventDisableTiming),"create MTP target completion event");
    HipMtpTargetWindowExecution out;
    out.completion_event={event,[](void* p){(void)hipEventDestroy(static_cast<hipEvent_t>(p));}};
    // The metadata path admits the actual seed and neutral values for rows
    // whose embedding reads exclusively from device proposal slots. Capture
    // replaces the metadata with the validated actual IDs before publishing.
    const std::array<std::uint32_t,8> metadata{pending};
    out.execution=impl_->execute(session,std::span<const std::uint32_t>(metadata).first(logical_rows()),
        {},capture,&out.batch,false,&draft,event);
    return out;
}
ExecutionMemoryBinding HipKnownPrefixWindow::execution_scratch() const noexcept {return impl_->scratch;}
bool HipKnownPrefixWindow::aliases_prefill_storage(const ExecutionMemoryBinding& other) const noexcept {
    const auto overlap=[&](const ExecutionMemoryBinding& x) {return batch_storage_overlap(x,other);};
    const auto& s=*impl_;
    if(overlap(s.scratch) || overlap(s.scope.deferred_moe_status) || overlap(s.routed_workspace.memory) || overlap(s.prefill_routed_workspace.memory)) return true;
    for(const auto& entry:s.prefill_union_workspace) if(overlap(entry.second.memory)) return true;
    return false;
}
bool HipKnownPrefixWindow::aliases_prefill_storage(const HipKnownPrefixWindow& other) const noexcept {
    const auto& s=*other.impl_;
    if(aliases_prefill_storage(s.scratch) || aliases_prefill_storage(s.scope.deferred_moe_status) ||
       aliases_prefill_storage(s.routed_workspace.memory) || aliases_prefill_storage(s.prefill_routed_workspace.memory)) return true;
    for(const auto& entry:s.prefill_union_workspace) if(aliases_prefill_storage(entry.second.memory)) return true;
    return false;
}
hipStream_t HipKnownPrefixWindow::prefill_stream() const noexcept {return impl_->scope.stream;}
void HipKnownPrefixWindow::set_prefill_service_point(PrefillServicePoint point) {
    if(impl_->executing) throw std::logic_error("prefill service hook requires an idle owner");
    impl_->prefill_service=std::move(point);
}
void HipKnownPrefixWindow::reset_cancelled_prefill() {
    auto& s=*impl_;
    if(s.executing || s.failed || s.deferred_pending>=0) throw std::logic_error("cancelled prefill reset requires a drained healthy owner");
    const auto clear=[&](const q51_known_rows::Workspace& w) {
        if(w.owner) hip_check(hipMemsetAsync(reinterpret_cast<void*>(w.memory.arena_base),0,static_cast<std::size_t>(w.memory.arena_bytes),s.scope.stream),"reset private prefill union");
    };
    clear(s.prefill_routed_workspace);
    if (!s.lazy_prefill_csr)
        for (const auto& entry : s.prefill_union_workspace) clear(entry.second);
    hip_check(hipStreamSynchronize(s.scope.stream),"complete cancelled prefill reset");
    s.prefill_union_rows=0;s.last_union_observation.reset();s.pending_union_summary={};s.completion_status={};
}
bool HipKnownPrefixWindow::requires_window_verification() const noexcept {
    return impl_->pair_execution != nullptr || dist::lockstep::LogitWitness::requires_window();
}
void HipKnownPrefixWindow::bind_lockstep(dist::lockstep::Execution& binding, std::function<bool(std::size_t)> tap) {
    auto& i=*impl_;
    if(i.executing || i.failed || i.prefill || i.pair_execution || i.scope.stream!=binding.stream)
        throw std::invalid_argument("lockstep needs a fresh verify owner on the pair stream");
    void* host = nullptr;
    hip_check(hipHostMalloc(&host, sizeof(dist::lockstep::WindowInputs), hipHostMallocMapped | hipHostMallocCoherent),
        "allocate retained window inputs");
    i.pair_inputs.reset(host);
    void* device = nullptr;
    hip_check(hipMalloc(&device, sizeof(dist::lockstep::WindowInputs)), "bind retained window inputs");
    i.pair_storage.reset(device);
    void* grid = nullptr;
    hip_check(hipMalloc(&grid, dist::lockstep::WindowRecording::grid_bytes), "bind retained grid counters");
    i.pair_grid.reset(grid);
    i.pair_device = static_cast<dist::lockstep::WindowInputs*>(device);
    i.pair_execution=&binding;
    i.pair_host_tap=std::move(tap);
}
void HipKnownPrefixWindow::set_window_step_observer(PrefillStepObserver observer) {
    impl_->window_observer=std::move(observer);
}
void HipKnownPrefixWindow::set_prefill_step_observer(PrefillStepObserver observer, std::function<bool(std::size_t)> observes) {
    // Clearing is always allowed (the callers' unwind path clears after a failed block; throwing here would mask
    // the block's own exception). Clearing drops the step predicate too.
    if(!observer) { impl_->prefill_observes = {}; impl_->prefill_observer = {}; return; }
    if(!impl_->prefill || impl_->executing || impl_->failed)
        throw std::invalid_argument("prefill step observer requires an idle tiled prefill owner");
    impl_->prefill_observes=observer?std::move(observes):std::function<bool(std::size_t)>{};
    impl_->prefill_observer=std::move(observer);
}
std::vector<HipMtpTargetWindowExecution> HipKnownPrefixWindow::execute_mtp_cohort(HipKnownPrefixWindow& primary,
    std::span<const HipKnownPrefixCohortMember> members) {
    std::vector<Impl::CohortMember> owned(members.size());
    for (std::size_t m = 0; m < members.size(); ++m) {
        if (!members[m].window || !members[m].session || !members[m].capture)
            throw std::invalid_argument("known-window cohort member is incomplete");
        owned[m].impl = members[m].window->impl_.get();
        owned[m].session = members[m].session;
        owned[m].tokens = members[m].tokens;
        owned[m].capture = members[m].capture;
        owned[m].active_rows = members[m].active_rows;
    }
    return Impl::execute_cohort(*primary.impl_, owned);
}
std::vector<HipMtpTargetWindowExecution> HipKnownPrefixWindow::execute_mtp_cohort_chunks(
    std::span<HipKnownPrefixWindow* const> primaries, std::span<const std::size_t> chunk_members,
    std::span<const HipKnownPrefixCohortMember> members, bool tiled_wide) {
    std::vector<Impl::CohortMember> owned(members.size());
    for (std::size_t m = 0; m < members.size(); ++m) {
        if (!members[m].window || !members[m].session || !members[m].capture)
            throw std::invalid_argument("known-window cohort member is incomplete");
        owned[m].impl = members[m].window->impl_.get();
        owned[m].session = members[m].session;
        owned[m].tokens = members[m].tokens;
        owned[m].capture = members[m].capture;
        owned[m].active_rows = members[m].active_rows;
    }
    std::vector<Impl*> impls;
    for (auto* p : primaries) impls.push_back(p ? p->impl_.get() : nullptr);
    // STRIX_COHORT_WIDE_LOG=1: at exit, calls and mean host wall time (launch to completion) per total rows,
    // chunk count and whether any step ran wide.
    struct Timing {
        std::map<std::tuple<std::uint32_t, std::size_t, bool>, std::pair<std::uint64_t, double>> calls;
        ~Timing() {
            for (const auto& [key, value] : calls)
                std::fprintf(stderr, "cohort timing rows %u chunks %zu wide %d: %llu calls x %.3f ms\n", std::get<0>(key), std::get<1>(key),
                    std::get<2>(key) ? 1 : 0, static_cast<unsigned long long>(value.first), value.second / static_cast<double>(value.first));
        }
    };
    static const bool timed = ::strix::levers::raw("STRIX_COHORT_WIDE_LOG") != nullptr;
    const auto start = std::chrono::steady_clock::now();
    auto out = Impl::execute_cohort_chunks(impls, chunk_members, owned, tiled_wide);
    if (timed) {
        static Timing timing;
        std::uint32_t rows = 0;
        for (const auto& m : members) rows += m.window->logical_rows();
        auto& entry = timing.calls[{rows, chunk_members.size(), Impl::cohort_last_wide()}];
        ++entry.first;
        entry.second += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
    return out;
}
bool HipKnownPrefixWindow::supports_prefill_segment(const HipKnownPrefixWindow& member, std::size_t rows, bool head) const {
    return impl_->supports_segment(*member.impl_, rows, head);
}
std::vector<KnownWindowResult> HipKnownPrefixWindow::execute_prefill_segments(std::span<const PrefillSegmentRequest> members,
    bool stage_ple) {
    std::vector<Impl::PrefillSegment> owned(members.size());
    for (std::size_t s = 0; s < members.size(); ++s) {
        if (!members[s].own) throw std::invalid_argument("segmented prefill member has no own tiled owner");
        owned[s].own = members[s].own->impl_.get();
        owned[s].session = members[s].session;
        owned[s].tokens = members[s].tokens;
        owned[s].head = members[s].head;
        owned[s].observer = members[s].observer;
    }
    return impl_->execute_segments(owned,stage_ple);
}
bool HipKnownPrefixWindow::greedy_rows_available() const noexcept {
    return !impl_->prefill && impl_->window.lm_head_rows_steps!=0U;
}
void HipKnownPrefixWindow::attach_greedy_rows(ExecutionBufferAddress partials,HipGreedyRowsReply* replies) {
    impl_->attach_greedy_rows(partials,replies);
}
std::uint32_t HipKnownPrefixWindow::logical_rows() const noexcept { return impl_->logical_rows(); }
bool HipKnownPrefixWindow::supports_tiled_prefill() const noexcept {return impl_->prefill.has_value();}
RotaryIdentity HipKnownPrefixWindow::rotary_identity() const { return impl_->model.rotary_identity(); }
bool HipKnownPrefixWindow::gsq_model() const noexcept {return impl_->scope.gsq_model;}
KnownWindowOutputPolicy HipKnownPrefixWindow::output_policy() const noexcept { return impl_->prefill?impl_->prefill->output_policy:impl_->window.output_policy; }
std::optional<HipKnownPrefixUnionObservation> HipKnownPrefixWindow::latest_routed_union_observation() const noexcept {
    return impl_->failed?std::nullopt:impl_->last_union_observation;
}
std::string HipKnownPrefixWindow::arithmetic_witness() const {
    const auto& i=*impl_;
    return known_window_arithmetic_witness(i.window,i.serial_rows_required,!!i.prefill,i.scope.gsq_model,
        {i.inject_norm_enabled(),i.combine_inject_enabled(),i.commit_combine_enabled()});
}
bool HipKnownPrefixWindow::policy_selection_admitted() const noexcept {
    const auto& i=*impl_;
    // One rule (known_window_policy_selection_admitted): the dispatch-fuse folds keep the separate launches' bytes
    // and stay admitted; prefill, GSQ and the explicit combine + inject fold decline.
    return known_window_policy_selection_admitted(i.window,!!i.prefill,i.scope.gsq_model,
        {i.inject_norm_enabled(),i.combine_inject_enabled(),i.commit_combine_enabled()});
}
bool HipKnownPrefixWindow::defers_state() const noexcept {
    return impl_->window.gdn_deferred_rows_steps || impl_->window.ple_rows_steps;
}
bool HipKnownPrefixWindow::cohort_wide_rows_complete() const { return impl_->cohort_wide_rows_complete(); }
bool HipKnownPrefixWindow::supports_empty_slot_commit() const noexcept {
    return impl_->supports_empty_slot_commit();
}
GdnRowSpanControl HipKnownPrefixWindow::deferred_gdn_control() const noexcept {
    return impl_->gdn_deferred ? *impl_->gdn_control() : GdnRowSpanControl{};
}
void HipKnownPrefixWindow::commit_prefix(std::uint32_t n_keep,const GdnRowSpanControl* planned) {
    impl_->commit_prefix(n_keep,planned);
}
bool HipKnownPrefixWindow::deferred_pending() const noexcept {
    return impl_->gdn_deferred && impl_->gdn_deferred->pending;
}
void HipKnownPrefixWindow::flush_deferred() { impl_->flush_deferred(); }
void HipKnownPrefixWindow::discard_deferred() { impl_->discard_deferred(); }
void HipKnownPrefixWindow::share_deferred(const HipKnownPrefixWindow& primary) { impl_->share_deferred(*primary.impl_); }

} // namespace strix
