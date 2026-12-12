#pragma once

#include "strix/execution_binding.hpp"
#include "strix/hip_runtime_launchers.hpp"
#include "strix/launch_dispatch.hpp"
#include "strix/core/mtp_draft_launchers.hpp"

#include <cstdint>
#include <span>
#include <string>

namespace strix {
struct HipGreedyRowsReply;

struct HipLmHeadLauncherConfig {
    std::uint32_t hidden_size = 0;
    std::uint32_t vocab_size = 0;
    HipActivationStorage input =
        HipActivationStorage::bf16;
    bool virtual_q8_wave = false;
    // Explicit eager BF16/Q8_0 candidates; wave8 also requires prefetch.
    bool prefetch_q8_wave = false;
    bool wave8_q8_wave = false;
    // Known-window rows kernel: 0 = staged rows kernel, 1/2 = lean rows kernel with 1/2 logits
    // per wave (same per-logit arithmetic and trees; STRIX_LM_HEAD_ROWS_LEAN).
    std::uint32_t rows_lean = 0;
    // FAST / TURBO only (the tier resolver sets it; EXACT never does): cohort heads of 17..128 rows may run on the
    // shared dense Q8_0 x A8 integer tile family when STRIX_LM_HEAD_COHORT_A8_WMMA=1 (bit-changing, default off).
    bool cohort_rows_a8_wmma = false;
};

// Dense rows GEMV through the head family's weight traits, raw device pointers (no execution contract):
//   out[r * out_stride + o] = sum_k W[o][k] * x[r * x_stride + k], FP32 out, o < outputs, r < rows.
// W is [outputs][width] in GGUF type ggml_type: F32 (0), F16 (1), Q8_0 (8, width % 32 == 0) or BF16 (30). x is FP32 or BF16
// bits (input). Arithmetic = the generic head kernel (lm_head_kernel): 256 lanes stride the width, FP32 products and
// sums, LDS halving tree. rows == 1: one launch of `outputs` blocks. rows > 1: ONE launch of the rows tile
// (strix/dense_rows_tile.hpp), every (row, output) bitwise equal to its single-row launch. Users: model heads, routers,
// small F32/BF16 projections.
struct HipDenseRowsView {
    const void* x = nullptr;
    HipActivationStorage input = HipActivationStorage::bf16;
    const void* weights = nullptr;
    std::uint32_t ggml_type = 30;
    std::uint32_t width = 0, outputs = 0, rows = 1;
    std::uint32_t x_stride = 0, out_stride = 0;  // elements; 0 = width / outputs
    float* out = nullptr;
    bool row_loop = false;  // true: one single-row launch per row (off switch of the rows tile; identity reference)
    bool block_rows = false;  // true: one 256-thread block per output (lm_head_kernel): off switch of the wave form; identity reference
    // Grouped rows (rows == 1): `groups` independent [outputs][width] products in ONE launch, each output bitwise equal to
    // its own single-row launch. Group g reads the weight slice weights + s * group_weight_bytes with s = group_ids[g]
    // (device memory, read by the kernel: no host sync) or s = g without ids, its input at x + g * group_x_stride
    // (elements; 0 = one input for every group) and writes out + g * group_out_stride (0 = outputs). A slice id
    // >= group_slices writes NaN outputs (an observable failure). Users: routed experts of a BF16 block, per-head absorb.
    std::uint32_t groups = 1;
    const std::uint32_t* group_ids = nullptr;
    std::uint32_t group_slices = 0;  // number of slices behind weights (with group_ids); 0 = groups
    std::uint64_t group_weight_bytes = 0;
    std::uint32_t group_x_stride = 0, group_out_stride = 0;
    bool group_loop = false;  // true: one launch per group (off switch of the grouped launch; identity reference)
};
void launch_hip_dense_rows(const HipDenseRowsView& view, void* stream);
void register_hip_lm_head_kernel_variant(
    const ModelContract& model,
    const ExecutionBindingRequest& request,
    const HipLmHeadLauncherConfig& config,
    kernels::KernelRegistry& registry,
    kernels::QualificationStatus qualification =
        kernels::QualificationStatus::experimental);

[[nodiscard]] ExecutionLauncher
make_hip_lm_head_launcher(
    std::string kernel_id,
    HipLmHeadLauncherConfig* config);

class HipLmHeadLauncherBundle {
public:
    explicit HipLmHeadLauncherBundle(
        HipLmHeadLauncherConfig config)
        : config_(config) {}

    HipLmHeadLauncherBundle(
        const HipLmHeadLauncherBundle&) = delete;
    HipLmHeadLauncherBundle& operator=(
        const HipLmHeadLauncherBundle&) = delete;
    HipLmHeadLauncherBundle(
        HipLmHeadLauncherBundle&&) = delete;
    HipLmHeadLauncherBundle& operator=(
        HipLmHeadLauncherBundle&&) = delete;

    void register_for_compiled_execution(
        const CompiledSerialExecution& compiled,
        ExecutionLauncherRegistry& registry);

private:
    HipLmHeadLauncherConfig config_;
};

// Known-window terminal head for T=2..8 rows. Each context is the row's own R1
// head dispatch; the configured eager prefetch BF16/Q8_0 head reads every weight
// block once and keeps each row's R1 leaf/tree arithmetic, so every row's logits
// equal its R1 launch bitwise. All rows share one head tensor; outputs are disjoint.
inline constexpr std::uint32_t lm_head_window_max_rows = 8;
// Cohort windows of several sessions: up to 128 rows (kCohortOperatorMaxRows), run as one pass of
// launches of at most 16 rows (lm_head_known_window_rows_launch / lm_head_rows_with_greedy only).
inline constexpr std::uint32_t lm_head_cohort_max_rows = 128;
void lm_head_known_window_rows_preflight(std::span<const ExecutionDispatchContext> rows,
    const HipLmHeadLauncherConfig& config);
void lm_head_known_window_rows_launch(std::span<const ExecutionDispatchContext> rows,
    const HipLmHeadLauncherConfig& config);
struct HipLmHeadGreedyRows {
    std::span<const ExecutionDispatchContext> rows;
    ExecutionBufferAddress partials;
    HipGreedyRowsReply* replies;
};
// Launch the head once, then each greedy segment in order (including null replies).
// The fallback's window-size check deliberately follows the head launch.
void lm_head_rows_with_greedy(std::span<const ExecutionDispatchContext> rows,
    const HipLmHeadLauncherConfig& config, std::span<const HipLmHeadGreedyRows> greedy,
    bool window_rows_only = false);
// The same launch followed by the window greedy selection of every row: replies as from
// enqueue_hip_greedy_rows over the written logits. When the lean rows kernel applies
// (config.rows_lean, 5-8 rows) its greedy partials are computed in the head kernel and only the
// finish launch follows; otherwise this is the rows launch plus enqueue_hip_greedy_rows.
void lm_head_known_window_rows_launch_greedy(std::span<const ExecutionDispatchContext> rows,
    const HipLmHeadLauncherConfig& config, ExecutionBufferAddress partials, HipGreedyRowsReply* replies);

// Native MTP entry points: declared by the speculation layer (strix/core/mtp_launchers.hpp).
}  // namespace strix
