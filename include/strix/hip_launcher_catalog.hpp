#pragma once

#include "strix/hip_embedding_launcher.hpp"
#include "strix/hip_gdn_launcher.hpp"
#include "strix/hip_hyper_mix_launcher.hpp"
#include "strix/hip_indexed_attention_launcher.hpp"
#include "strix/hip_lm_head_launcher.hpp"
#include "strix/hip_moe_route_launcher.hpp"
#include "strix/hip_ple_launcher.hpp"
#include "strix/hip_moe_experts_launcher.hpp"
#include "strix/hip_shared_expert_launcher.hpp"
#include "strix/hip_runtime_launchers.hpp"
#include "strix/launch_dispatch.hpp"
#include "strix/model_contract.hpp"
#include "strix/hc_tile_geometry.hpp"
#include "strix/lowprec/prefill_projection_selection.hpp"
#include "strix/decode_numerical_profile.hpp"
#include <memory>
#include <vector>

namespace strix::moe_core {
class SharedRouterGateBinding;
}

namespace strix {
namespace integer_projection { struct RuntimeConfig; class HipIntegerProjectionRuntimeBundle; }

struct HipLauncherCatalogConfig {
    HipActivationStorage activation =
        HipActivationStorage::bf16;
    // Residual-stream / router-input precision (FAST capability; default = canonical BF16 storage, bytes unchanged).
    HipResidualPrecision residual_precision;
    bool enable_device_graph_inputs = false;
    bool parallel_hyper_mix = false;
    bool staged_hyper_projections = false;
    bool fused_staged_hyper_mix = false;
    bool typed_hyper_projection = false;
    bool prefetch_typed_hyper_rows = false;
    bool prefetch_q8_hyper_output = false;
    bool lane_chain_hyper_output = false;
    // STRIX_QWEN_LEVER_EXT (qwen_lever::Extensions, default all, 0 = off; each bitwise its incumbent path).
    bool hc_q8_injection = false;
    bool hc_lane_chain_projection = false;
    bool moe_wave_rows = false;
    bool moe_decode_dot2 = false;
    bool moe_wave_pair = false;  // STRIX_QWEN_MOE_WAVE_PAIR: two output rows per wave-row wave
    bool moe_h32_stage = false;  // Stage native H32 decode activations in FP32
    bool prefetch_hc_projection_next_tile = false;
    bool splitk_hyper_projection = false;
    // The split-K request above comes from the eager split-K rows lever (TURBO capability, eager only): besides the
    // fast-path geometries it then admits the eager split-K rows geometries (strix/hc_split_geometry.hpp).
    bool splitk_hyper_rows_eager = false;
    bool splitk_hyper_projection_fp64 = false;
    bool virtual_q8_lm_head = false;
    bool prefetch_q8_lm_head = false;
    bool wave8_q8_lm_head = false;
    bool wave8_q8_gdn_input = false;
    bool wave8_q8_gdn_output = false;
    bool wave8_q8_qsa_output = false;
    bool parallel_moe_router = false;
    bool staged_moe_router_logits = false;
    bool virtual_q8_gdn_input = false;
    bool ranked_moe_router_topk = false;
    bool wave_moe_router_topk = false;
    std::shared_ptr<const WaveRouterManifestAdmission> wave_router_manifest_admission;
    // Set by the caller that loads the resident router owner; carried into every route launcher it registers.
    std::shared_ptr<const moe_core::SharedRouterGateBinding> shared_router_gate;
    bool prefetch_q8_gdn_input = false;
    bool q4k_a8g32_gate_up = false;
    bool batched_moe_activation = false;
    bool grouped_exact_q51_down = false;
    bool q51_slot_parallel_down = false;
    bool deferred_moe_status = false;
    std::shared_ptr<moe_q4k_a8::RuntimeDispatchStats> q4k_a8_stats;
    bool virtual_q8_gdn_output = false;
    bool prefetch_q8_qsa_input = false;
    std::vector<std::uint32_t> qsa_input_prefetch_layers;
    std::shared_ptr<qsa_input_prefetch::RuntimeDispatchStats> qsa_input_prefetch_stats;
    bool prefetch_q8_shared_expert = false;
    std::vector<std::uint32_t> shared_expert_prefetch_layers;
    std::shared_ptr<shared_expert_prefetch::RuntimeDispatchStats> shared_expert_prefetch_stats;
    HipGdnRecurrentLayout gdn_recurrent_layout = HipGdnRecurrentLayout::baseline;
    bool qsa_decode_split_k = false;
    bool qsa_hierarchical_selection = false;
    std::uint32_t qsa_gqa_heads_per_block = 1;
    std::shared_ptr<QsaHierarchicalSelectionStats> sparse_key_selection_stats;
    std::shared_ptr<QsaHierarchicalSelectionStats> qsa_gqa_stats;
    GdnRecurrentStorage gdn_recurrent_storage = GdnRecurrentStorage::key_value;
    DecodeNumericalProfile numerical_profile = DecodeNumericalProfile::exact_v5;
    moe_q4k_a8::UniformQ51Binding uniform_q51{};
    bool a8_down_q51 = false;
    bool a8_down_q80 = false;
    std::shared_ptr<HipHyperMixArithmeticStats> arithmetic_stats;
    bool q5k_a8g32_gate_up = false;
    bool splitk_deferred_norm = false;
    bool dense_a8 = false;
    // Fast prefill profile components (kFastPrefill* bits; zero for every other profile): the prefill
    // launchers' HC (hyper_mix), dense (GDN/QSA/shared expert) and routed MoE arithmetic.
    std::uint32_t fast_prefill_components = 0;
    // The run's resolved product tier (strix::profile through the Qwen lever tier) is FAST or TURBO, the tiers that
    // may change bits. EXACT and quality never set it. Opt-in bit-changing cohort forms (the A8 WMMA cohort head, the
    // HC cohort WMMA) are admitted only with it, never by inference from other components.
    bool product_tier_fast = false;
    // The fast prefill QSA component also runs on kv-int8-tok-v1 (its int8 loaders; the option resolver sets it with
    // STRIX_QSA_FAST_INT8=1 or the TURBO int8 KV default). Without it an int8 cache takes the precise prefill attention.
    bool qsa_fast_int8 = false;
    bool request_scoped_moe_route_bf16 = false;
    // Capability prompt WMMA families, operand and HC schedule (kFastPrefillCap* bits). They ride the unsplit
    // decode profile; only a known-prefix prefill owner reads them.
    std::uint32_t capability_prefill_f16 = 0;
    bool prefill_hc_recompute_default = false;
    // Empty keeps the incumbent; otherwise one entry per layer for known-prefix prefill.
    std::vector<lowprec::PrefillProjectionSelection> prefill_projections;
    // HipIndexedAttentionLauncherConfig::decode_pool for the runtime's QSA launcher (plain append-only serial decode).
    bool qsa_decode_pool = false;
    bool qsa_decode_pool_bf16 = false;
    std::shared_ptr<const weight::TensorLaunchPlans> qsa_output_weight_plans{};
    moe::Expansion moe_expansion{};
};

void register_complete_hip_kernel_catalog(
    const ModelContract& model,
    const ExecutionBindingRequest& request,
    HipLauncherCatalogConfig config,
    kernels::KernelRegistry& registry,
    const integer_projection::RuntimeConfig* alternate_lm_head = nullptr);

class HipLauncherCatalog {
public:
    HipLauncherCatalog(
        const ModelContract& model,
        HipLauncherCatalogConfig config = {},
        std::shared_ptr<integer_projection::HipIntegerProjectionRuntimeBundle> alternate_lm_head = {});

    HipLauncherCatalog(
        const HipLauncherCatalog&) = delete;
    HipLauncherCatalog& operator=(
        const HipLauncherCatalog&) = delete;
    HipLauncherCatalog(
        HipLauncherCatalog&&) = delete;
    HipLauncherCatalog& operator=(
        HipLauncherCatalog&&) = delete;

    void register_for_compiled_execution(
        const CompiledSerialExecution& compiled,
        ExecutionLauncherRegistry& registry,
        const ExecutionRuntimeResources* resources = nullptr,
        std::shared_ptr<HipGdnIslands> gdn_islands = {},
        // False constructs metadata-only descriptors: no device queries or allocations.
        bool perform_device_setup = true);

    [[nodiscard]] static CompiledLaunchPlan compile_resident_step(
        const CompiledSerialExecution& compiled, const ExecutionLauncherRegistry& registry);

    [[nodiscard]] const HipGdnLauncherConfig& gdn_config() const noexcept { return gdn_config_; }

    // The PLE launcher's bound configuration and its device PLE owner (null in the incumbent mode).
    [[nodiscard]] const HipPleLauncherConfig& ple_launcher_config() const noexcept { return ple_.config(); }
    [[nodiscard]] HipPleDeviceGather* ple_device_gather() const noexcept { return ple_.device_gather(); }

    // Derive the closed QSA position-reader set from this catalog's owned
    // configurations and actual factories, rather than trusting arbitrary
    // identities supplied by a launch plan.
    [[nodiscard]] std::vector<std::uint64_t> known_window_position_readers(
        const CompiledSerialExecution& compiled, const ExecutionLauncherRegistry& registry) const;

    [[nodiscard]] LauncherCoverage audit(
        const CompiledSerialExecution& compiled,
        const ExecutionLauncherRegistry& registry) const;

private:
    bool device_graph_inputs_ = false;
    moe::Expansion moe_expansion_{};
    bool deferred_moe_status_ = false;
    bool splitk_deferred_norm_ = false;
    hc_tile::Geometry hc_geometry_;  // HC tile geometry of the bound model (deferred-norm admission)
    std::shared_ptr<integer_projection::HipIntegerProjectionRuntimeBundle> alternate_lm_head_;
    HipElementwiseLauncherBundle elementwise_;
    HipPleLauncherBundle ple_;
    const HipGdnLauncherConfig gdn_config_;
    HipGdnLauncherBundle gdn_;
    // Append-only retention: registry userdata borrows the corresponding owner.
    std::vector<std::shared_ptr<HipGdnIslands>> gdn_island_owners_;
    HipIndexedAttentionLauncherBundle indexed_attention_;
    HipEmbeddingLauncherBundle embedding_;
    HipHyperMixLauncherBundle hyper_mix_;
    HipMoeRouteLauncherBundle moe_route_;
    HipMoeExpertsLauncherBundle moe_experts_;
    HipLmHeadLauncherBundle lm_head_;
    HipSharedExpertLauncherBundle shared_expert_;
};

}  // namespace strix
