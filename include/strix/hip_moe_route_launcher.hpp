#pragma once

#include "strix/execution_binding.hpp"
#include "strix/moe/expansion.hpp"
#include "strix/hip_runtime_launchers.hpp"
#include "strix/launch_dispatch.hpp"
#include "strix/core/mtp_draft_launchers.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <memory>
#include <span>

namespace strix::moe_core {
class SharedRouterGateBinding;
}

namespace strix {
class WaveRouterManifestAdmission;

struct HipMoeRouteLauncherConfig {
    std::uint32_t hidden_size = 0;
    std::uint32_t expert_count = 0;
    std::uint32_t top_k = 0;
    HipActivationStorage activation =
        HipActivationStorage::bf16;
    bool normalize_selected = true;
    bool parallel_projection = false;
    bool staged_logits = false;
    bool ranked_topk = false;
    bool wave_topk = false;
    std::shared_ptr<const WaveRouterManifestAdmission> wave_manifest_admission;
    // Shared-gate rows of this load's resident router owner (published after registration); null = no extra gate slot.
    std::shared_ptr<const moe_core::SharedRouterGateBinding> shared_router_gate;
    // fast-prefill-f16wmma-v1, router component: prefill tiles' logits in BF16 WMMA (hip_router_fast_prefill.inc).
    bool router_fast_prefill = false;
    // router-bf16-wmma-v1 (capability prompt route): the pre-split WMMA logits without the fused select run their
    // workgroups expert block fastest (the expert blocks of a row block back to back: its activations read from DRAM
    // once). Same logits bit for bit: only the workgroup order changes.
    bool router_wmma_raster = false;
    moe::Expansion expansion{};
};

void register_hip_moe_route_kernel_variant(
    const ModelContract& model,
    const ExecutionBindingRequest& request,
    const HipMoeRouteLauncherConfig& config,
    kernels::KernelRegistry& registry,
    kernels::QualificationStatus qualification =
        kernels::QualificationStatus::experimental);

[[nodiscard]] ExecutionLauncher
make_hip_moe_route_launcher(
    std::string kernel_id,
    HipMoeRouteLauncherConfig* config);

class HipMoeRouteLauncherBundle {
public:
    explicit HipMoeRouteLauncherBundle(
        HipMoeRouteLauncherConfig config)
        : config_(config) {}

    HipMoeRouteLauncherBundle(
        const HipMoeRouteLauncherBundle&) = delete;
    HipMoeRouteLauncherBundle& operator=(
        const HipMoeRouteLauncherBundle&) = delete;
    HipMoeRouteLauncherBundle(
        HipMoeRouteLauncherBundle&&) = delete;
    HipMoeRouteLauncherBundle& operator=(
        HipMoeRouteLauncherBundle&&) = delete;

    void register_for_compiled_execution(
        const CompiledSerialExecution& compiled,
        ExecutionLauncherRegistry& registry);

private:
    HipMoeRouteLauncherConfig config_;
};

// Known-prefix window rows: 2/4/8 C1 row views of one serial parallel router
// step. Logits read each weight tile once for all rows; every row keeps the
// serial ascending fused chain and the configured selection body, so each
// row's logits/indices/weights equal its serial launch bit for bit. Each row
// is admitted exactly as the serial launcher admits it; launch uses the
// current HIP launch stream and is capture safe.
void moe_route_known_window_rows_preflight(std::span<const ExecutionDispatchContext> rows,
    const HipMoeRouteLauncherConfig& config);
void moe_route_known_window_rows_launch(std::span<const ExecutionDispatchContext> rows,
    const HipMoeRouteLauncherConfig& config);
void moe_route_known_window_cohort_launch(std::span<const std::span<const ExecutionDispatchContext>> segments,
    const HipMoeRouteLauncherConfig& config);
// Prefill: all T rows of a router step (8-row tiles one stride apart).
void moe_route_known_prefill_rows_preflight(std::span<const ExecutionDispatchContext> rows,
    const HipMoeRouteLauncherConfig& config);
void moe_route_known_prefill_rows_launch(std::span<const ExecutionDispatchContext> rows,
    const HipMoeRouteLauncherConfig& config);
// Bit-identity self-test + bench of the prefill selection forms (STRIX_PREFILL_ROUTER_SELECT=1 wave-per-row kernel vs the
// block-per-row kernel) on generated logits (flavor 0 uniform, 1 ties, 2 NaN payloads, 3 +-Inf/+-0/denormals/max, 4 degenerate
// rows, 5 exp underflow). Returns {rows, rows differing, old us/call, new us/call} (bench only when bench_reps > 0).
// Bit-identity self-test + bench of the decode staged router logits with activations staged in LDS (STRIX_ROUTER_STAGE_ACT=1)
// vs the incumbent staged kernel: the F32 router of a staged rows geometry of width hidden_size (the five-argument form: the
// Qwen3.8 Flash Next E512 x 2560; Qwen4-35B-A3B E256 x 2048 is an opt-in geometry), rows 1/2/4/8 (BF16 activations; float
// for <= 2 rows), flavor 1 adds NaN/Inf weights and -Inf activations; flavor bit 16 takes the one-row parallel form as the
// reference instead. Returns {logits, logits differing, old us/call, new us/call} (bench when bench_reps > 0); throws for a
// width without a staged rows geometry.
std::array<double, 4> router_staged_logits_selftest(std::uint32_t rows_count, bool float_activation, std::uint32_t flavor,
    std::uint32_t seed, std::uint32_t bench_reps, std::uint32_t hidden_size);
std::array<double, 4> router_staged_logits_selftest(std::uint32_t rows_count, bool float_activation, std::uint32_t flavor,
    std::uint32_t seed, std::uint32_t bench_reps);
std::array<double, 4> router_prefill_select_selftest(std::uint32_t flavor, std::uint32_t tiles, std::uint32_t experts,
    std::uint32_t top_k, bool normalize, std::uint32_t seed, std::uint32_t bench_reps);

// Layer fixture arms use the production staged router and scalar kernel.
// Compare the incumbent wave selection with its validated serial trait.
void router_validation_fixture_select(const float* logits, std::uint32_t experts, std::uint32_t top_k,
    std::uint32_t* ids, float* selected, std::uint32_t* local, std::uint32_t* aggregate, void* stream,
    moe::Expansion expansion = {});
void router_shared_gate_fixture_step(const std::uint16_t*, const void*, bool bf16, float* logits,
    std::uint32_t width, std::uint32_t experts, std::uint32_t top_k,
    std::uint32_t* ids, float* selected, const float* extra_row, float* shared_gate);
void shared_gate_fixture_scalar(const std::uint16_t*, const float*, std::uint32_t width, float* output);
// Four-row window arms: rows contiguous BF16 hidden rows; shared_gates[r] (and logits row r) per row.
void router_shared_gate_rows_fixture_step(const std::uint16_t* hidden, std::uint32_t rows, const void* coefficients,
    bool bf16, float* logits, std::uint32_t width, std::uint32_t experts, const float* extra_row, float* shared_gates);
void shared_gate_rows_fixture_scalar(const std::uint16_t* hidden, std::uint32_t rows, const float* gate,
    std::uint32_t width, float* output);

// Native MTP entry points: declared by the speculation layer (strix/core/mtp_launchers.hpp).
}  // namespace strix
