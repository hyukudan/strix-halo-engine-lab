#pragma once

#include "strix/moe_routed_merge.hpp"
#include "strix/execution_binding.hpp"
#include "strix/hip_runtime_launchers.hpp"
#include "strix/launch_dispatch.hpp"

#include <cstdint>
#include <string>
#include <memory>
#include "strix/moe_q4k_a8_runtime.hpp"
#include "strix/moe_route_prune.hpp"
#include "strix/q51_known_rows.hpp"
#include <functional>
#include <span>

namespace strix {
class HipSetupQuiescenceGuard;

struct HipMoeExpertsLauncherConfig {
    std::uint32_t hidden_size = 0;
    std::uint32_t intermediate_size = 0;
    std::uint32_t expert_count = 0;
    std::uint32_t top_k = 0;
    HipActivationStorage activation =
        HipActivationStorage::bf16;
    bool q4k_a8g32_gate_up = false;
    bool batched_slot_activation = false;
    bool grouped_exact_q51_down = false;
    bool q51_slot_parallel_down = false;
    bool deferred_moe_status = false;
    // STRIX_QWEN_LEVER_EXT=moe-wave-rows (default on with the capability set; 0 = off): the serial per-slot routed experts with one wave per output row
    // instead of one 256-thread block (the same 256 virtual leaves and tree, so bitwise the incumbent); gate and up in
    // one launch. Kinds outside the wave set keep the incumbent launches.
    bool wave_rows = false;
    bool decode_bf16_dot2 = false;  // FAST serial wave rows on gfx1151
    // STRIX_QWEN_MOE_WAVE_PAIR=1 (default off, read once by parse_options): with wave_rows, each wave owns two output
    // rows (one activation read per leaf, twice the weight bytes in flight); every row keeps its own chain and tree.
    bool wave_pair = false;
    bool h32_stage = false;  // FP32 H32 activation image for the wave-row chain
    std::shared_ptr<const HipSetupQuiescenceGuard> q4k_a8_quiescence;
    std::shared_ptr<moe_q4k_a8::RuntimeDispatchStats> q4k_a8_stats;
    // Explicit experimental arithmetic; defaults retain every original path.
    moe_q4k_a8::UniformQ51Binding uniform_q51{};
    bool a8_down_q51 = false;
    bool a8_down_q80 = false;
    bool q5k_a8g32_gate_up = false;
    // fast-prefill-f16wmma-v1: known-prompt prefill blocks (T rows) run the routed MoE as FP16
    // WMMA (known_rows::enqueue_prefill form 3). Serial and window rows are unaffected.
    bool prefill_f16wmma = false;
    bool prefill_moe_route_bf16 = false;
    // kFastPrefillMoeKQuant (FAST opt-in, unqualified): the full-T exact prefill rows step runs the K-quant FP16 WMMA
    // envelope (known_rows::enqueue_kquant_prompt) on the same rows, admission and status publication.
    bool prompt_kquant_wmma = false;
    // PF-2 (STRIX_QPF2K_MOE_FUSED_INJECT=1, EXACT schedule): the prefill owner armed this K-quant prompt step, whose
    // one-pass call may leave its routed merge to the folded HC inject + norm step
    // (moe_experts_known_prefill_deferred_merge). Set per step by the owner only; a step the envelope does not run, a
    // multi-pass step or an unadmitted geometry keeps its own merge launch.
    bool prompt_defer_routed_merge = false;
    // The known prefill plan's A8 envelope step scope (CompiledKnownPrefixPrefill::a8_envelope_min_rows, 0 = every
    // step): an A8 envelope union step of fewer rows runs the serial A8 launcher. The launcher refuses a value that
    // differs from the process scope (q51_known_rows::a8_envelope_min_rows_requested).
    std::uint32_t a8_envelope_min_rows = 0;
    bool prompt_kquant_bf16_code = false;
    bool prompt_kquant_bf16_activation = false;
    // kFastPrefillMoeKQuantBf16ActivationDa16 (with the bit above): the packed BF16 h feeds the DA16 FP16 product down.
    bool prompt_kquant_bf16_activation_da16 = false;
    bool prompt_kquant_wmma_bf16 = false;
    // kFastPrefillMoeW4a4 (explicit, STRIX_MOE_EXPERT_GEMM=w4a4): on that step the shared expert GEMM table may select the
    // integer W4A4 g64 body (Body::grouped_iu4a4) for a layer whose image the loader built (ModelRuntimeBinding::moe_w4a4);
    // a layer without a table row, image or class geometry keeps the K-quant envelope (decline recorded once).
    bool prompt_moe_w4a4 = false;
    // kFastPrefillMoeH32Image (TURBO, STRIX_MOE_H32_IMAGE=1): the K-quant prompt envelope of a layer with a load-time H32
    // IQ4_NL image (ModelRuntimeBinding::moe_h32) runs the shared H32 FP16 WMMA kernels on it; other layers keep theirs.
    bool prompt_moe_h32 = false;
    // STRIX_ROT_LUT_PREFILL (opt-in, default off, unqualified; strix/moe_rot_lut_prompt_plan.hpp): the full-T prompt step
    // of a layer whose three routed banks are a bound rot-lut pack runs the pack on the envelope's FP16 tile
    // (moe-rotlut-f16-prompt-v1). A layer or step it does not take keeps the stored experts (decline recorded).
    bool prompt_rot_lut = false;
    // RoutePrune (FAST, default off): the lowest-weight route assignments leave the prefill route plan (moe_route_prune.hpp).
    moe_core::RoutePrune prefill_moe_route_prune{};
    moe::Expansion expansion{};
};

// q4mtp-moe / q4pf-moe: the known-window routed rows profile without A8 (moe_experts_known_window_rows_*), bitwise the
// serial chain of every row. A layer on the moe-wave-rows chain (wave_rows and its kind set) runs EXACT grouped gate/up
// over the window's (row, slot) pairs plus the per-row moe-wave-rows down; a layer on the block-GEMV chain runs the
// q4pf-P1 grouped chain (gate/up, activation, down and the slot-ordered merge grouped by expert) in the owner's serial
// scratch (MoeExactSerialScratch), or its serial launches row by row without one. Selected when no A8 arithmetic is
// configured; the A8 / Q5_1 union profiles keep their kernels.
[[nodiscard]] inline bool moe_exact_window_rows_profile(const HipMoeExpertsLauncherConfig& c) noexcept {
    return !c.q4k_a8g32_gate_up && !c.q5k_a8g32_gate_up && !c.a8_down_q51 && !c.a8_down_q80 && !c.grouped_exact_q51_down &&
        !c.q51_slot_parallel_down && c.deferred_moe_status && c.activation == HipActivationStorage::bf16;
}
// A8 envelope union (CompiledKnownPrefixPrefill::a8_envelope_union), full-T prompt steps only: the A8 decode
// configuration that the known window's A8 union admits (Q4_K A8 gate/up, grouped Q5_1 slot-parallel down, D1, BF16
// rows, no A8 down). The K-quant FP16 WMMA envelope reads no A8 operand; a step it declines runs the serial A8 launcher
// per row (launch_moe_experts, the row loop's function and kernel id).
[[nodiscard]] inline bool moe_a8_envelope_prefill_profile(const HipMoeExpertsLauncherConfig& c) noexcept {
    return c.q4k_a8g32_gate_up && !c.q5k_a8g32_gate_up && !c.a8_down_q51 && !c.a8_down_q80 && c.grouped_exact_q51_down &&
        c.q51_slot_parallel_down && c.deferred_moe_status && c.activation == HipActivationStorage::bf16;
}
// A mixed-format checkpoint may select a different serial chain at each layer.
// A8 gate/up trial with the existing ordered FP32 Q5_1 down. The tier
// must already have admitted A8 gate/up and the slot-parallel down layout.
[[nodiscard]] bool moe_experts_known_window_wmma_q51_cohort(const HipMoeExpertsLauncherConfig&, std::size_t rows);
// A decode cohort union of this float-down profile: the WMMA form above, else the expert-grouped
// CSR body of the chunk owners (<= 32 rows) when STRIX_MOE_COHORT_UNION_CSR=1 (opt-in).
[[nodiscard]] bool moe_experts_known_window_q51_cohort(const HipMoeExpertsLauncherConfig&, std::size_t rows);
[[nodiscard]] bool moe_experts_known_window_wmma_q51_layer(const ExecutionDispatchContext&,
                                                          const HipMoeExpertsLauncherConfig&);
[[nodiscard]] bool moe_experts_known_window_exact_cohort_layer(
    const ExecutionDispatchContext& row, const HipMoeExpertsLauncherConfig& config);
// Binding of the prefill arena's retained grouped scratch slice.
struct MoeExactSerialScratch {
    std::uintptr_t base = 0;
    std::uint64_t bytes = 0;
    std::uint32_t chunk_rows = 0;
};

void register_hip_moe_experts_kernel_variant(
    const ModelContract& model,
    const ExecutionBindingRequest& request,
    const HipMoeExpertsLauncherConfig& config,
    kernels::KernelRegistry& registry,
    kernels::QualificationStatus qualification =
        kernels::QualificationStatus::experimental);

[[nodiscard]] ExecutionLauncher
make_hip_moe_experts_launcher(
    std::string kernel_id,
    HipMoeExpertsLauncherConfig* config,
    bool perform_device_setup = true);

// Test-only (Q4K A8 runtime builds): the serial A8-down glue tail on caller buffers, either fused
// (STRIX_MOE_R1_GLUE_FUSE's one launch) or as the incumbent merge, finite scan, BF16 commit and deferred
// first-error publication. record points at the 8-byte DeferredMoeFirstError; stream is a hipStream_t.
void enqueue_q4k_a8_serial_tail_for_test(bool fused, const float* rawdots, const std::uint32_t* routes,
    const float* route_weights, std::uint32_t hidden_size, std::uint32_t experts, std::uint32_t top_k,
    float* accumulation, std::uint16_t* output, std::uint32_t* status, void* record, void* stream);

// Explicit retained known-prefix window R2/R4/R8 organization, not an R1
// variant or automatic strategy. Requires the selected Q4K A8 / Q5_1
// slot-parallel layer, BF16 C1 rows and owned eager D1 scope. Quantization,
// gate/up and SiLU retain their incumbent per-row kernels. Device CSR groups
// only selected assignments; down reuses each decoded coefficient across the
// expert's rows and scatters raw dots before the original ordered slot FMA.
// Every row and the exclusive CSR owner are admitted before any enqueue.
// The caller admits session/epoch, holds exclusive allocation leases, retains
// all descriptors/owners and drains the stream before reuse or destruction.
// No host payload reads, allocation, synchronization, capture or publication.
void moe_experts_known_window_rows_preflight(
    std::span<const ExecutionDispatchContext> rows,
    const HipMoeExpertsLauncherConfig& config,
    const q51_known_rows::Workspace& workspace,
    MoeExactSerialScratch serial = {});
// active_rows (0 = every row): rows from active_rows on are left out of the expert union and get a zero
// routed output (their MoE output is the shared expert only); the caller must never accept them.
void moe_experts_known_window_rows_launch(
    std::span<const ExecutionDispatchContext> rows,
    const HipMoeExpertsLauncherConfig& config,
    const q51_known_rows::Workspace& workspace,
    std::uint32_t active_rows = 0,
    MoeExactSerialScratch serial = {});
// Known-prompt prefill, exact profile on the block-GEMV chain (q4pf-moe): all T rows (multiple of 8, >= 16) of one
// routed step through the q4pf-P1 grouped chain in `serial` (moe_exact_serial_chunk_rows rows per launch set), bitwise
// the serial launches of every row. The window's 8-row union workspace receives the completion Summary of the last
// 8 rows (the 8-row tile path's record). Same scope, ownership and alias admission as the window rows.
void moe_experts_known_prefill_exact_rows_preflight(std::span<const ExecutionDispatchContext> rows,
    const HipMoeExpertsLauncherConfig& config, const q51_known_rows::Workspace& window, MoeExactSerialScratch serial);
void moe_experts_known_prefill_exact_rows_launch(std::span<const ExecutionDispatchContext> rows,
    const HipMoeExpertsLauncherConfig& config, const q51_known_rows::Workspace& window, MoeExactSerialScratch serial);
// PF-2 routed merge handoff (strix/moe_routed_merge.hpp). After moe_experts_known_prefill_exact_rows_launch with
// prompt_defer_routed_merge, the step's merge may be pending: its routed rows are unwritten and its status unpublished.
// The owner ends it before anything reads those rows: _fused after qpf2k's folded HC prologue ran it (publishes the
// step status), _combine after the fused MoE combine ran it (below), _flush to launch the standalone merge and publish
// (the incumbent order), _drop when the run failed.
[[nodiscard]] const moe_merge::DeferredMerge* moe_experts_known_prefill_deferred_merge() noexcept;
void moe_experts_known_prefill_deferred_merge_fused();
bool moe_experts_known_prefill_deferred_merge_flush();
// The combine step takes the pending merge: one launch of routed top-k merge + shared add writes the combined rows
// (the bits of the standalone merge followed by the combine launch; src/moe_core/routed_merge_combine.inc) and the
// step status is published. The views are the combine's own (shared, routed, output; row r at base + r * stride).
// Returns nullptr when launched; otherwise the reason (static text), with nothing enqueued and the merge still pending.
[[nodiscard]] const char* moe_experts_known_prefill_deferred_merge_combine(const void* shared, std::uint64_t shared_stride,
    const void* routed, std::uint64_t routed_stride, void* combined, std::uint64_t combined_stride, std::uint32_t rows);
void moe_experts_known_prefill_deferred_merge_drop() noexcept;
// The routed rows step with the MoE-combine rows step that follows it folded into the commit
// (STRIX_WINDOW_COMMIT_COMBINE=1): `combine_*` are the combine step's admitted views (shared, routed, output),
// `before_commit` runs on the host just before the commit is enqueued (the window joins the shared-expert
// stream there). Returns false, with nothing enqueued, when the views do not chain or alias.
bool moe_experts_known_window_rows_launch_combined(std::span<const ExecutionDispatchContext> rows,
    const HipMoeExpertsLauncherConfig& config, const q51_known_rows::Workspace& workspace,
    std::span<const void* const> combine_shared, std::span<const void* const> combine_routed,
    std::span<void* const> combine_output, const std::function<void()>& before_commit, std::uint32_t active_rows = 0);
// STRIX_WINDOW_COMMIT_COMBINE against the separate launches it replaces (known_moe_rows_commit_kernel, then the window
// combine_rows_kernel) on generated rows (2560 wide) of any bits: flavor 0 finite, 1 Inf / denormal / -0 / NaN payloads
// (quiet and signalling, both signs) in the accumulation, shared and earlier routed rows, 2 BF16 rounding ties, carries
// and overflow, 3 a row quantizer status, 4 a header route failure, 5 a row with status 8, 6 / 7 the combined row in place of
// the shared / routed row, 8 a NaN in every accumulation and shared element. Compares every byte of every row view,
// the CSR header and the D1 record. Returns {words, words differing}.
std::array<double, 2> known_moe_commit_combine_selftest(std::uint32_t rows, std::uint32_t flavor, std::uint32_t seed);
// q4pf-P1 EXACT grouped routed experts (non-A8 gate/up/down) against the serial row-loop kernels on generated Qwen4
// geometry (H 2048, I 512, E 256, native or expanded Eq. 4, BF16 rows, Q4_K gate/up, down Q5_1 or K-quant), the
// grouped side in chunks of chunk_rows rows (0 = moe_core::exact_grouped_max_chunk_rows, the full-T prompt step's
// cap; 1..8192 measures another chunk plan on the same inputs). Compares every output byte. Returns {elements,
// elements differing, serial ms, grouped ms}. tile_mode: -1 = the STRIX_MOE_EXACT_TILE lever, 0 = wave form, 1 = tile trait
// (pi-exact2; geometry permitting).
std::array<double, 4> moe_exact_grouped_selftest(std::uint32_t rows, std::uint32_t down_ggml_type, std::uint32_t seed,
    std::uint32_t chunk_rows = 0U, int tile_mode = -1, std::uint32_t top_k = 8U);
// Known-prompt prefill, A8 profile: all T rows (multiple of 8) of one routed step in one
// call. Every 8-row chunk passes the window admission above (with the window's own
// 8-row workspace); each per-row view must then be row 0 plus r times one stride.
// One CSR over the T rows in `prefill` (q51_known_rows::prefill_scratch_bytes(T)), so
// each touched expert's weights are read once per batch of its assignments. Each
// (row, slot) and each row's slot merge keep the window arithmetic and order.
void moe_experts_known_prefill_rows_preflight(
    std::span<const ExecutionDispatchContext> rows,
    const HipMoeExpertsLauncherConfig& config,
    const q51_known_rows::Workspace& window, const q51_known_rows::Workspace& prefill);
void moe_experts_known_prefill_rows_launch(
    std::span<const ExecutionDispatchContext> rows,
    const HipMoeExpertsLauncherConfig& config,
    const q51_known_rows::Workspace& window, const q51_known_rows::Workspace& prefill);

class HipMoeExpertsLauncherBundle {
public:
    explicit HipMoeExpertsLauncherBundle(
        HipMoeExpertsLauncherConfig config)
        : config_(config) {}

    HipMoeExpertsLauncherBundle(
        const HipMoeExpertsLauncherBundle&) = delete;
    HipMoeExpertsLauncherBundle& operator=(
        const HipMoeExpertsLauncherBundle&) = delete;
    HipMoeExpertsLauncherBundle(
        HipMoeExpertsLauncherBundle&&) = delete;
    HipMoeExpertsLauncherBundle& operator=(
        HipMoeExpertsLauncherBundle&&) = delete;

    void register_for_compiled_execution(
        const CompiledSerialExecution& compiled,
        ExecutionLauncherRegistry& registry,
        bool perform_device_setup = true);

private:
    HipMoeExpertsLauncherConfig config_;
};

// moe-wave-rows bitwise probe (review P2-2): one random fixture per case on the current device; the wave-row
// gate+up and down chain are compared byte for byte with the incumbent per-slot block launches
// (selected_projection_kernel / selected_down_accumulate_kernel from the cleared FP32 accumulation).
namespace moe_wave_rows_probe {
struct Case {
    std::uint32_t gate_up_type = 12;  // ggml type of gate and up (Q4_K 12, Q5_K 13, Q8_0 8)
    std::uint32_t down_type = 7;      // ggml type of down (Q5_1 7, Q8_0 8, Q5_K 13, Q6_K 14)
    std::uint32_t hidden = 0;
    std::uint32_t intermediate = 0;
    std::uint32_t experts = 0;
    std::uint32_t top_k = 0;
    bool bf16_input = false;
    bool pair = false;  // STRIX_QWEN_MOE_WAVE_PAIR arm: two output rows per wave
    std::uint32_t window_rows = 0;  // zero selects the narrow window
    bool stage_h32 = false;  // STRIX_MOE_H32_DECODE_STAGE arm (H32 triplets on K32 widths): staged input and slots
};
struct Result {
    std::uint64_t gate_up_bytes = 0;
    std::uint64_t gate_up_differing_bytes = 0;
    std::uint64_t down_bytes = 0;
    std::uint64_t down_differing_bytes = 0;
    std::uint64_t window_down_bytes = 0;            // 4-row known window: down grouped by expert vs per-row serial
    std::uint64_t window_down_differing_bytes = 0;
    std::uint64_t fused_activation_bytes = 0;
    std::uint64_t fused_activation_differing_bytes = 0;
};
[[nodiscard]] Result run(const Case& c, std::uint64_t seed);
}  // namespace moe_wave_rows_probe

// Grouped rot-lut rows probe: the rot-lut weight-operand trait of the exact window union
// (src/moe_core/hip_moe_rot_lut_rows.inc) against the plain step of every row (the per-token rot-lut chain of the
// routed experts), on random banks, rows and routes on the current device. Every [gate | up] slot after the
// activation and every FP32 accumulation must agree byte for byte: one identity for a token, a window and a cohort,
// for the grouped step's fused and separate launches, and for the plain step's fused and separate gate / up /
// activation launches.
namespace moe_rot_lut_rows_probe {
struct Case {
    std::uint32_t gate_up_bits = 4;  // 4 or 6 (rot-lut4-g32-v1 / rot-lut6-g32-v1)
    std::uint32_t down_bits = 4;
    std::uint32_t hidden = 0;        // multiples of 256
    std::uint32_t intermediate = 0;
    std::uint32_t experts = 0;
    std::uint32_t top_k = 0;         // distinct experts per row
    std::uint32_t rows = 0;          // rows of the step (1 .. the cohort operator's row limit)
    bool cohort = false;             // independent row bases (the cohort address form) instead of strided rows
    std::uint32_t up_bits = 0;       // width of the up bank when it differs from the gate bank (0: gate_up_bits)
};
struct Result {
    std::uint32_t status = 0;         // the plan's status word (0 = valid routes)
    std::uint32_t touched = 0;        // touched experts of the step
    std::uint32_t maximum_pairs = 0;  // pairs of the most used expert
    std::uint64_t slot_bytes = 0;
    std::uint64_t slot_differing_bytes = 0;
    std::uint64_t output_bytes = 0;
    std::uint64_t output_differing_bytes = 0;
    // The plain step's fused gate / up / activation launch (hip_rot_lut::routed_gate_up_activation) against its three
    // separate launches (routed_gate_up, the family's activation kernel), same slots and accumulations.
    std::uint64_t unfused_slot_differing_bytes = 0;
    std::uint64_t unfused_output_differing_bytes = 0;
    // The separate launches of the grouped step (the off arm of STRIX_ROT_LUT_ROWS_FUSED: gate, up, the family's
    // activation, the row-band down) against the plain step; slot_differing_bytes / output_differing_bytes above are
    // the fused launches (gate / up / activation in one, down by touched expert, sum and commit in one).
    std::uint64_t separate_slot_differing_bytes = 0;
    std::uint64_t separate_output_differing_bytes = 0;
    // The BF16 rows of the fused sum-and-commit launch against the family's commit kernel on the separate arm.
    std::uint64_t commit_bytes = 0;
    std::uint64_t commit_differing_bytes = 0;
};
[[nodiscard]] Result run(const Case& c, std::uint64_t seed);
}  // namespace moe_rot_lut_rows_probe

}  // namespace strix
