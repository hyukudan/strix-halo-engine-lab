#pragma once

#include "strix/moe_routed_merge.hpp"
#include "strix/execution_binding.hpp"
#include "strix/hip_runtime_launchers.hpp"
#include "strix/launch_dispatch.hpp"

#include <functional>
#include <cstdint>
#include <atomic>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// The HIP stream handle type (hipStream_t is ihipStream_t*), declared so host-only includers need no HIP header.
struct ihipStream_t;

namespace strix {

// Process scratch: reserve the largest compiled T on the owning device before launches. q8_injection: also the FP32
// expansion of a Q8_0 HC injection (taken only by a prompt-only WMMA geometry's rows; 160 KiB at the largest geometry).
// hc_up_copy: also the HC up-weight copy scratch (one image of the largest prompt HC geometry's up weights, about
// 3.5 MB at the largest), taken by owners of at least 256 rows; without it the first such prompt allocates it.
void reserve_hyper_mix_prefill_pools(std::uint32_t rows, bool q8_injection = true, bool hc_up_copy = false);

// Cold-start probe of the HC up-weight copy scratch (process totals): bytes reserved at setup, first-use allocations
// and their host time, and calls that declined the copy for lack of scratch.
struct HyperMixUpCopyScratchCounters {
    std::uint64_t setup_bytes = 0, first_use_allocations = 0, first_use_us = 0, declines = 0;
};
[[nodiscard]] HyperMixUpCopyScratchCounters hyper_mix_up_copy_scratch_counters();

inline constexpr std::string_view hc_projection_next_tile_suffix = ".prefetch-next-tile-v1";

inline constexpr std::string_view splitk_hc_fp32_numerical_identity =
    "hc-down-splitk16x640-r40-fp32-v1";
inline constexpr std::string_view splitk_hc_fp64_numerical_identity =
    "hc-down-splitk16x640-r40-fp64-oracle-v1";
inline constexpr std::string_view deferred_hc_numerical_identity =
    "hc-down-splitk16x640-r40-fp32-deferred-rms-v1";

struct HipHyperMixArithmeticStats {
    // Actual successful host enqueues; graph replays are never inferred.
    std::atomic<std::uint64_t> splitk_f32_submissions{0};
    std::atomic<std::uint64_t> deferred_norm_submissions{0};
    std::atomic<std::uint64_t> materialized_norm_submissions{0};
};

class HipHcDownBank;
class HipHcPrefillWeightBank;

struct HipHyperMixLauncherConfig {
    std::uint32_t hidden_size = 0;
    std::uint32_t hc_count = 0;
    std::uint32_t lowrank = 0;
    float rms_epsilon = 1e-6F;
    bool parallel = false;
    bool staged_projections = false;
    bool fused_injection = false;
    bool typed_projection = false;
    bool prefetch_rows = false;
    bool prefetch_q8_output = false;
    bool lane_chain_output = false;
    // STRIX_QWEN_LEVER_EXT (default all; 0 = off), both bitwise the generic staged path: q8_injection admits a Q8_0 injection
    // tensor in the typed projections (typed_projection_weight<8>, the down decode); lane_chain_projection runs each
    // projection output as one ascending lane chain (lane_chain_hyper_projection_kernel, typed only).
    bool q8_injection = false;
    bool lane_chain_projection = false;
    // Experimental integration, selected only by a diagnostic host driver.
    bool splitk_projection = false;
    bool splitk_projection_fp64 = false;
    bool splitk_deferred_norm = false;
    // Exact current-weight, eager-only raw next-tile projection pipeline.
    bool prefetch_hc_projection_next_tile = false;
    // fast-prefill-f16wmma-v1: the wide prefill rows run the FP16 WMMA projection/output kernels (prefill only).
    bool fast_prefill_wmma = false;
    // The run's resolved product tier is FAST or TURBO (HipLauncherCatalogConfig::product_tier_fast): required, beside
    // fast_prefill_wmma and STRIX_HC_COHORT_WMMA=1, before a decode cohort takes the bit-changing prompt WMMA forms.
    bool cohort_wmma_tier = false;
    bool prefill_q8_bf16 = false;
    std::shared_ptr<const HipHcDownBank> prefill_down_i8;
    std::shared_ptr<const HipHcPrefillWeightBank> prefill_weight_bank;
    HipActivationStorage activation =
        HipActivationStorage::bf16;
    // Storage of the HC streams read by this mixer when it differs from `activation` (the stored output row):
    // HipResidualPrecision::streams. Unset = `activation` (canonical kernels and bytes).
    std::optional<HipActivationStorage> stream_activation;
    // HipResidualPrecision::fp32_router_input on the MLP mixer: every output element is also stored as the FP32 value
    // it had before the `activation` rounding, into the op's router-input write (third write). Requires bf16 activation.
    bool fp32_router_copy = false;
    std::shared_ptr<HipHyperMixArithmeticStats> arithmetic_stats;
    bool prefill_hc_recompute_default = false;
};

// Called on the eager prefill owner's setup stream. Tail owners share the model's bank.
std::shared_ptr<const HipHcDownBank> prepare_hyper_mix_down_i8(const ExecutionRuntimeResources& resources,
    const HipHyperMixLauncherConfig& config, std::uint32_t rows);

// Packs HC down weights and caches HC up weights once per model residency on the eager
// prefill setup stream, within a byte budget: the capacity plan's grant (core/hc_weight_cache_plan.hpp,
// stored by the route that resolved the tile ladder), or the figure STRIX_QPF2K_HC_WEIGHT_CACHE_BYTES
// declares, which replaces it (0: no cache). Without either the per-call pack/copy runs.
// STRIX_QPF2K_HC_WEIGHT_CACHE=0, the baseline and STRIX_QPF2K_DEFAULTS=0 also restore the per-call pack/copy.
std::shared_ptr<const HipHcPrefillWeightBank> prepare_hyper_mix_prefill_weights(
    const ExecutionRuntimeResources& resources,
    const HipHyperMixLauncherConfig& config, std::uint32_t rows);

void register_hip_hyper_mix_kernel_variant(
    const ModelContract& model,
    const ExecutionBindingRequest& request,
    const HipHyperMixLauncherConfig& config,
    kernels::KernelRegistry& registry,
    kernels::QualificationStatus qualification =
        kernels::QualificationStatus::experimental);

[[nodiscard]] ExecutionLauncher
make_hip_hyper_mix_launcher(
    std::string kernel_id,
    HipHyperMixLauncherConfig* config);

// Validates every compiled mixer before the first typed launch or capture.
void preflight_typed_hyper_projection_model(const CompiledSerialExecution& compiled,
    const ExecutionRuntimeResources& resources, bool q8_injection = false);

void preflight_q8_hyper_output_model(const CompiledSerialExecution& compiled,
    const ExecutionRuntimeResources& resources, const HipHyperMixLauncherConfig& config);

void preflight_splitk_hyper_projection_model(const CompiledSerialExecution& compiled,
    const ExecutionRuntimeResources& resources, const HipHyperMixLauncherConfig& config,
    bool validate_device = true);

// Known-window rows (2..8 C1 contexts of one attn/mlp/final HC step). Each row
// produces the bytes of its serial typed prefetched Q8 launch (split-K or v8
// projection, lane-chain or Q8 batched output); HC weights are read once.
void hyper_mix_known_window_rows_preflight(std::span<const ExecutionDispatchContext> rows,
    const HipHyperMixLauncherConfig& config);
void hyper_mix_known_window_rows_launch(std::span<const ExecutionDispatchContext> rows,
    const HipHyperMixLauncherConfig& config);
// The inject rows step that produces this HC step's input, folded into the persistent HC rows launch
// (STRIX_HC_PERSISTENT=1 and STRIX_HC_PERSISTENT_INJECT=1). Both steps are admitted as their own launches
// would admit them; the streams written equal the inject launch's bytes. Returns false, with nothing
// enqueued, when the pair is not eligible (the caller then launches both steps itself).
bool hyper_mix_known_window_rows_launch_injected(std::span<const ExecutionDispatchContext> inject_rows,
    const HipElementwiseLauncherConfig& inject_config, std::span<const ExecutionDispatchContext> rows,
    const HipHyperMixLauncherConfig& config);
// The inject rows step that writes this HC step's input streams (and, with `combine`, the MoE-combine rows
// step whose output that inject reads) folded into the HC normalisation: one kernel instead of two or three,
// then the HC projection and output kernels. The views come from the elementwise steps' own admission; the
// streams, the combined rows, the HC outputs and the gates are the bytes of the separate launches (an HC
// workspace the arena aliased with a folded input moves to an owner-held buffer). Returns false, with nothing
// enqueued, when the views do not chain or alias (the caller then launches the steps itself).
bool hyper_mix_known_window_rows_launch_folded(const ElementwiseRowsViews* combine, const ElementwiseRowsViews& inject,
    std::span<const ExecutionDispatchContext> rows, const HipHyperMixLauncherConfig& config,
    const HipElementwiseLauncherConfig& elementwise);
// Number of folded window HC launches so far, for fixtures.
std::uint64_t hip_hyper_mix_testing_folded_launches();
// One-row inject + HC mix pairs taken (STRIX_HC_C1_INJECT_NORM, strix/step_fold.hpp).
std::uint64_t hip_hyper_mix_testing_c1_pair_launches();
// The owner-held HC workspace of the last folded launch ([8 rows][normalised row, low values] FP32), or null when it
// worked in the arena's own workspace, for fixtures.
const float* hip_hyper_mix_testing_folded_workspace();
// Prefill: all T rows of an HC step (T a multiple of 8, tiles one stride apart) in one launch per kernel.
void hyper_mix_known_prefill_rows_preflight(std::span<const ExecutionDispatchContext> rows,
    const HipHyperMixLauncherConfig& config);
void hyper_mix_known_window_cohort_launch(std::span<const std::span<const ExecutionDispatchContext>> segments,
    const HipHyperMixLauncherConfig& config);
// Owner-scoped workspace of the decode cohort HC WMMA step (STRIX_HC_COHORT_WMMA=1): the FP16 weight packs, the low
// image, the overflow word, the FP32 injection expansion, the low-producer receipt and the uniform-pitch staging image
// of one cohort, sized for the largest cohort round of the largest compiled WMMA geometry and allocated once at cohort
// setup. The cohort owner (the stream its windows share) holds it and releases it, after draining that stream, before
// the stream itself; HipLaunchContext::hc_cohort_wmma names it to the launcher. Prefill keeps its own process scratch,
// so a cohort round and a prompt on another stream never share device scratch or host receipts. Defined in the HC
// prefill translation unit.
class HipHcCohortWmmaWorkspace;
struct HipHcCohortWmmaWorkspaceRelease {
    void operator()(HipHcCohortWmmaWorkspace* workspace) const noexcept;
};
using HipHcCohortWmmaWorkspaceOwner = std::unique_ptr<HipHcCohortWmmaWorkspace, HipHcCohortWmmaWorkspaceRelease>;
// The lever (read once per process): cohort owners reserve the workspace only when it is requested.
[[nodiscard]] bool hc_cohort_wmma_requested();
// Device bytes of one workspace (the receipt the owner reports at setup).
[[nodiscard]] std::uint64_t hc_cohort_wmma_workspace_bytes();
// Allocates and initializes one workspace whose launches are ordered on `stream` (the cohort's shared stream).
[[nodiscard]] HipHcCohortWmmaWorkspaceOwner make_hc_cohort_wmma_workspace(ihipStream_t* stream);
void hyper_mix_known_prefill_rows_launch(std::span<const ExecutionDispatchContext> rows,
    const HipHyperMixLauncherConfig& config);
// Prefill, STRIX_QPF2K_HC bits 1 / 2 (fast prefill profile): the full-T inject rows step that writes this HC step's input
// streams (and, with combine_rows non-empty, the MoE-combine rows step whose output that inject reads) folded into the
// HC normalisation (one kernel), then the HC projection and output kernels. Streams and HC outputs match the separate
// launches. The owner may keep the combined rows private to the epilogue after proving their only consumer is the folded
// injection. The diagnostic (STRIX_QPF2K_HC_CHECK=1) materializes and compares every output. Returns false, with nothing enqueued,
// when the views are not uniformly strided, do not chain or conflict. A capability owner supplies private scratch
// when the arena's normalized workspace overlaps an input. An unavailable workspace declines the fold.
// PF-2 (STRIX_QPF2K_MOE_FUSED_INJECT=1, strix/moe_routed_merge.hpp): with routed_merge the combine's routed rows were
// left unwritten by the MoE pass and the fold forms them in its prologue (qpf2k_launch_inject_merge_norm: routed top-k
// merge + shared add + HC inject + inverse RMS in one launch, the bits of the standalone merge followed by the fold).
// Then true means the prologue ran the merge; false means nothing was enqueued (the fold does not run, or the
// descriptor is not the combine's routed view) and the caller launches the standalone merge before anything else. The
// diagnostic calls `standalone` first, so its reference launches read the incumbent routed rows.
struct HcRoutedMergeHandoff {
    moe_merge::DeferredMerge merge;
    std::function<void()> standalone;
};
bool hyper_mix_prefill_fold_enabled(bool combine);
bool hyper_mix_known_prefill_rows_launch_folded(std::span<const ExecutionDispatchContext> combine_rows,
    std::span<const ExecutionDispatchContext> inject_rows, std::span<const ExecutionDispatchContext> rows,
    const HipHyperMixLauncherConfig& config, const HipElementwiseLauncherConfig& elementwise,
    const std::function<float*(std::uint64_t)>& reserve_workspace = {}, bool private_combined_row = false,
    const HcRoutedMergeHandoff* routed_merge = nullptr);
std::uint64_t hip_hyper_mix_testing_prefill_folds();
// Why this thread's last hyper_mix_known_prefill_rows_launch_folded call returned false (static text; nullptr after a
// call that launched, or before any call). The PF-2 owner states it when the fold does not take a routed merge.
[[nodiscard]] const char* hyper_mix_prefill_fold_decline_reason() noexcept;

class HipHyperMixLauncherBundle {
public:
    explicit HipHyperMixLauncherBundle(
        HipHyperMixLauncherConfig config)
        : config_(config), fallback_config_(config) {
        fallback_config_.lane_chain_output=false;
        fallback_config_.splitk_deferred_norm=false;
    }

    HipHyperMixLauncherBundle(
        const HipHyperMixLauncherBundle&) = delete;
    HipHyperMixLauncherBundle& operator=(
        const HipHyperMixLauncherBundle&) = delete;

    void register_for_compiled_execution(
        const CompiledSerialExecution& compiled,
        ExecutionLauncherRegistry& registry,
        const ExecutionRuntimeResources* resources = nullptr,
        bool validate_device = true);

private:
    HipHyperMixLauncherConfig config_;
    HipHyperMixLauncherConfig fallback_config_;
};

// Number of persistent window HC launches so far (STRIX_HC_PERSISTENT=1), for fixtures.
std::uint64_t hip_hyper_mix_testing_persistent_launches();
// Fixtures: true runs the window HC rows (and declines the persistent inject fold) as the separate launches even
// with STRIX_HC_PERSISTENT=1, as the reference of the persistent form.
void hip_hyper_mix_testing_separate_launches(bool separate);
// Phase timestamps of the last persistent launch ([block][8], wall_clock64; STRIX_HC_PERSISTENT_TRACE).
std::vector<std::uint64_t> hip_hyper_mix_testing_persistent_trace();

}  // namespace strix
