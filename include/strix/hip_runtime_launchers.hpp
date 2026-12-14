#pragma once

#include "strix/execution_binding.hpp"
#include "strix/launch_dispatch.hpp"
#include "strix/core/mtp_draft_launchers.hpp"

#include <cstdint>
#include <span>
#include <optional>
#include <string>

namespace strix {

enum class HipActivationStorage : std::uint32_t {
    bf16 = 2,
    fp32 = 4,
};

// Residual / router-input precision of an MoE decode (shared stream/router contract). The canonical layout stores the
// residual streams and the router input in the activation format; the FP32 layout keeps the residual (HC) streams in
// FP32 and gives the router an FP32 copy of its input row (the normed hidden before the activation rounding), while the
// attention, expert and shared-expert inputs keep the activation format. Default = canonical (bytes unchanged).
struct HipResidualPrecision {
    HipActivationStorage streams = HipActivationStorage::bf16;
    bool fp32_router_input = false;
    [[nodiscard]] constexpr bool canonical(HipActivationStorage activation) const noexcept {
        return streams == activation && !fp32_router_input;
    }
    friend constexpr bool operator==(const HipResidualPrecision&, const HipResidualPrecision&) = default;
};

// Storage of the residual streams of a launcher whose optional stream field is unset: the activation format.
[[nodiscard]] constexpr HipActivationStorage hip_stream_storage(
    HipActivationStorage activation, const std::optional<HipActivationStorage>& streams) noexcept {
    return streams.value_or(activation);
}

struct HipElementwiseLauncherConfig {
    std::uint32_t hidden_size = 0;
    std::uint32_t hc_count = 0;
    HipActivationStorage activation =
        HipActivationStorage::bf16;
    // HC stream storage of expand (output) and inject (input and output streams) when it differs from `activation`
    // (HipResidualPrecision::streams). Unset = `activation`. Combine has no streams and ignores it.
    std::optional<HipActivationStorage> stream_activation;
};

void register_hip_elementwise_kernel_variants(
    const ModelContract& model,
    const ExecutionBindingRequest& request,
    const HipElementwiseLauncherConfig& config,
    kernels::KernelRegistry& registry,
    kernels::QualificationStatus qualification =
        kernels::QualificationStatus::experimental);

[[nodiscard]] std::uint64_t
hip_elementwise_launcher_identity(
    std::uint64_t operation_tag,
    const HipElementwiseLauncherConfig& config) noexcept;

[[nodiscard]] ExecutionLauncher
make_hip_hyper_expand_launcher(
    std::string kernel_id,
    HipElementwiseLauncherConfig* config);

[[nodiscard]] ExecutionLauncher
make_hip_inject_launcher(
    std::string kernel_id,
    HipElementwiseLauncherConfig* config);

[[nodiscard]] ExecutionLauncher
make_hip_moe_combine_launcher(
    std::string kernel_id,
    HipElementwiseLauncherConfig* config);

// Known-prefix window rows: 2/4/8 C1 row views of one serial inject
// (attn/mlp) or MoE-combine step in one launch. Each row is admitted as the
// serial launcher admits it and runs the same per-element arithmetic, so its
// output equals the serial launch bit for bit. Uses the current HIP stream.
void inject_known_window_rows_preflight(std::span<const ExecutionDispatchContext> rows,
    const HipElementwiseLauncherConfig& config);
void inject_known_window_rows_launch(std::span<const ExecutionDispatchContext> rows,
    const HipElementwiseLauncherConfig& config);
// The resolved views of an admitted inject (first = streams, second = hidden, weights = gates) or MoE-combine
// (first = shared, second = routed) rows call: the same admission as the launch, nothing enqueued, for a
// consumer that runs the element arithmetic inside its own kernel.
struct ElementwiseRowsViews {
    const void* first[8];
    const void* second[8];
    const float* weights[8];
    void* output[8];
    std::uint32_t count = 0;
};
ElementwiseRowsViews inject_known_window_rows_views(std::span<const ExecutionDispatchContext> rows,
    const HipElementwiseLauncherConfig& config);
// The buffers of one inject step as its one-step launcher admits them (user_data is that launcher's
// configuration), for a pair consumer that runs the inject arithmetic inside its own kernel. False (nothing
// resolved) for distinct residual stream storage.
struct HipInjectStepView {
    const HipElementwiseLauncherConfig* config = nullptr;
    const void* hyper = nullptr;
    const void* hidden = nullptr;
    const float* weights = nullptr;
    const void* output = nullptr;
};
bool hip_inject_step_view(const ExecutionDispatchContext& context, void* user_data, HipInjectStepView& view);
// The one-step inject launcher function, the key of its pair launchers (strix/step_fold.hpp).
ExecutionLaunchFunction hip_inject_launch_function() noexcept;
ElementwiseRowsViews moe_combine_known_window_rows_views(std::span<const ExecutionDispatchContext> rows,
    const HipElementwiseLauncherConfig& config);
// Prefill (STRIX_QPF2K_HC): the views of an admitted full-T inject / MoE-combine rows call (the prefill launch's
// admission, nothing enqueued) when every view is one uniform row stride apart: row r of a view at base + r * stride.
// Returns false (views unset) otherwise.
struct ElementwisePrefillViews {
    const void* first = nullptr;
    const void* second = nullptr;
    const float* weights = nullptr;
    void* output = nullptr;
    std::uint64_t first_stride = 0, second_stride = 0, weights_stride = 0, output_stride = 0;
    std::uint32_t count = 0;
};
bool inject_known_prefill_rows_views(std::span<const ExecutionDispatchContext> rows, const HipElementwiseLauncherConfig& config,
    ElementwisePrefillViews& views);
bool moe_combine_known_prefill_rows_views(std::span<const ExecutionDispatchContext> rows, const HipElementwiseLauncherConfig& config,
    ElementwisePrefillViews& views);
void moe_combine_known_window_rows_preflight(std::span<const ExecutionDispatchContext> rows,
    const HipElementwiseLauncherConfig& config);
// The inject rows of several sessions' windows (segments of 2/4/8 rows, each admitted as its window; up to
// 128 rows, kCohortOperatorMaxRows) in one pass of launches of at most 32 rows: every row's elements exactly as its
// own window's launch.
void inject_known_window_cohort_rows_launch(std::span<const std::span<const ExecutionDispatchContext>> segments,
    const HipElementwiseLauncherConfig& config);
// The same for the MoE-combine rows (shared + routed per row).
void moe_combine_known_window_cohort_rows_launch(std::span<const std::span<const ExecutionDispatchContext>> segments,
    const HipElementwiseLauncherConfig& config);
void moe_combine_known_window_rows_launch(std::span<const ExecutionDispatchContext> rows,
    const HipElementwiseLauncherConfig& config);
// Testing: the window MoE-combine rows kernel (BF16) over raw row views (first = shared, second = routed) on the
// current HIP stream; the reference of folds that compute the combine inside another kernel.
void moe_combine_known_window_testing_launch(const ElementwiseRowsViews& views, std::uint32_t hidden_size);
// Prefill: all T rows of an inject / MoE-combine step (8-row tiles one stride apart) in one launch.
void inject_known_prefill_rows_preflight(std::span<const ExecutionDispatchContext> rows,
    const HipElementwiseLauncherConfig& config);
void inject_known_prefill_rows_launch(std::span<const ExecutionDispatchContext> rows,
    const HipElementwiseLauncherConfig& config);
void moe_combine_known_prefill_rows_preflight(std::span<const ExecutionDispatchContext> rows,
    const HipElementwiseLauncherConfig& config);
void moe_combine_known_prefill_rows_launch(std::span<const ExecutionDispatchContext> rows,
    const HipElementwiseLauncherConfig& config);

class HipElementwiseLauncherBundle {
public:
    explicit HipElementwiseLauncherBundle(
        HipElementwiseLauncherConfig config)
        : config_(config) {}

    HipElementwiseLauncherBundle(
        const HipElementwiseLauncherBundle&) = delete;
    HipElementwiseLauncherBundle& operator=(
        const HipElementwiseLauncherBundle&) = delete;
    HipElementwiseLauncherBundle(
        HipElementwiseLauncherBundle&&) = delete;
    HipElementwiseLauncherBundle& operator=(
        HipElementwiseLauncherBundle&&) = delete;

    void register_for_compiled_execution(
        const CompiledSerialExecution& compiled,
        ExecutionLauncherRegistry& registry);

    [[nodiscard]] const HipElementwiseLauncherConfig&
    config() const noexcept {
        return config_;
    }

private:
    HipElementwiseLauncherConfig config_;
};

// Native MTP entry points: declared by the speculation layer (strix/core/mtp_launchers.hpp).
}  // namespace strix
