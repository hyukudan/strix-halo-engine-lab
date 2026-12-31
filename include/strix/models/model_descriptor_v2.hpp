#pragma once

#include "strix/core/iu4a4_gdp6_admit.hpp"
#include "strix/core/screen_head_rot.hpp"
#include "strix/hip/core/dsa_selected_pf.cuh"
#include "strix/hip/core/moe_regw_pf.cuh"
#include "strix/moe/w2_pair_packed.cuh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

// Experimental Phase-3 declarative ModelGeometry + ArtifactFormats + RuntimeShape
// capability resolver (P0-1 fixes D1..D7, D9; D8 TOML codegen pending).
//
// Design rules:
//   - ModelGeometry holds architecture geometry only (checkpoint quantization lives in ArtifactFormats).
//   - Capability resolution (resolve_common_caps) is 100% pure constexpr and inspects ONLY
//     ModelGeometry, ArtifactFormats, RuntimeShape, and QualificationPolicy — NEVER model name,
//     family, or GGUF architecture string.
//   - Output separates eligible (kernel target + format + shape preconditions), qualified
//     (qualification receipt exists), and selected (active for requested ProfileTier, concurrency,
//     drafts, and policy switches). Shape fit is never conflated with enabled/selected.
//   - Every refusal carries an explicit reason string and fails closed on invalid inputs.
//
// Common-core optimizations resolved:
//   1. iu4a4_dense      - RDNA IU4xIU4 rotated W4A4 dense prefill GEMM (src/core/iu4a4_dense.hpp)
//   2. moe_regw_pf      - HIP gfx1151 wave32 MXFP4 B17 var16 register-weight MoE prefill, EP world=1 (hip/core/moe_regw_pf.cuh)
//   3. dsa_selected_pf  - HIP gfx1151 FP8-KV DSA MQA selected-key WMMA prefill, local_heads=16 (hip/core/dsa_selected_pf.cuh)
//   4. gdp6             - Fused 6-projection GDP linear attention / conv-L2 epilogue, heads in {12,20,24,40} (hip/core/gdp6_conv_l2_epilogue.cuh, core/iu4_gdp6.cuh)
//   5. screen_head_rot  - Hadamard rotated sign-sketch screened LM head, gfx1151 or sm_120, TURBO-only (core/screen_head_rot.hpp)
//   6. w2_pair_packed   - Pair-packed sparse MoE W2 exploiting ReLU/ReLU^2 zeros (moe/w2_pair_packed.cuh)
//   7. hc_row_reduce    - HIP RDNA wave32 256-thread hyper-connection row reduction (hip/core/hc_row_reduce.cuh)
//   8. route_combine_512- HIP RDNA wave32 512-expert top-10 router + 768-wide combine (moe/route_combine_512.cuh)
namespace strix::models::v2 {

enum class BackendKind : std::uint8_t {
    cpu = 0,
    hip,
    cuda,
};

enum class Backend : std::uint8_t {
    cpu = 0,
    hip_rdna3,
    hip_gfx1151,  // Strix Halo (RDNA 3.5 wave32)
    hip_rdna4,
    hip_cdna3,
    hip_cdna4,
    cuda_sm89,
    cuda_sm90,
    cuda_sm120,   // Blackwell consumer (sm_120a)
};

[[nodiscard]] constexpr BackendKind backend_kind(Backend backend) noexcept {
    switch (backend) {
        case Backend::cpu: return BackendKind::cpu;
        case Backend::hip_rdna3:
        case Backend::hip_gfx1151:
        case Backend::hip_rdna4:
        case Backend::hip_cdna3:
        case Backend::hip_cdna4: return BackendKind::hip;
        case Backend::cuda_sm89:
        case Backend::cuda_sm90:
        case Backend::cuda_sm120: return BackendKind::cuda;
    }
    return BackendKind::cpu;
}

[[nodiscard]] constexpr bool is_known_backend(Backend backend) noexcept {
    switch (backend) {
        case Backend::cpu:
        case Backend::hip_rdna3:
        case Backend::hip_gfx1151:
        case Backend::hip_rdna4:
        case Backend::hip_cdna3:
        case Backend::hip_cdna4:
        case Backend::cuda_sm89:
        case Backend::cuda_sm90:
        case Backend::cuda_sm120: return true;
    }
    return false;
}

[[nodiscard]] constexpr bool is_hip(Backend backend) noexcept {
    return backend_kind(backend) == BackendKind::hip;
}

[[nodiscard]] constexpr bool is_cuda(Backend backend) noexcept {
    return backend_kind(backend) == BackendKind::cuda;
}

[[nodiscard]] constexpr bool is_rdna_wave32(Backend backend) noexcept {
    return backend == Backend::hip_rdna3 || backend == Backend::hip_gfx1151 || backend == Backend::hip_rdna4;
}

[[nodiscard]] constexpr bool is_gfx1151(Backend backend) noexcept {
    return backend == Backend::hip_gfx1151;
}

[[nodiscard]] constexpr bool is_cuda_sm120(Backend backend) noexcept {
    return backend == Backend::cuda_sm120;
}

[[nodiscard]] constexpr bool supports_iu4_wmma(Backend backend) noexcept {
    return is_rdna_wave32(backend);
}

[[nodiscard]] constexpr std::string_view backend_name(Backend backend) noexcept {
    switch (backend) {
        case Backend::cpu: return "cpu";
        case Backend::hip_rdna3: return "hip_rdna3";
        case Backend::hip_gfx1151: return "hip_gfx1151";
        case Backend::hip_rdna4: return "hip_rdna4";
        case Backend::hip_cdna3: return "hip_cdna3";
        case Backend::hip_cdna4: return "hip_cdna4";
        case Backend::cuda_sm89: return "cuda_sm89";
        case Backend::cuda_sm90: return "cuda_sm90";
        case Backend::cuda_sm120: return "cuda_sm120";
    }
    return "unknown";
}

enum class QuantFormat : std::uint8_t {
    none = 0,
    bf16,
    f16,
    f32,
    fp8_e4m3,
    q8_0,
    q4_k,
    iq2_xxs,
    q2_k,
    iu4_g64_soa,        // Signed 4-bit group-64 SoA (codes plane + FP16 scale plane)
    mxfp4_b17,          // MXFP4 block-32 B17 (1B E8M0 exponent + 16B split-half nibbles)
    mxfp4_e8m0_planar,  // Resident planar MXFP4+E8M0 (separate nibble plane + E8M0 exponent plane)
    nvfp4,
    int4_g128,
};

[[nodiscard]] constexpr bool is_known_quant(QuantFormat q) noexcept {
    switch (q) {
        case QuantFormat::none:
        case QuantFormat::bf16:
        case QuantFormat::f16:
        case QuantFormat::f32:
        case QuantFormat::fp8_e4m3:
        case QuantFormat::q8_0:
        case QuantFormat::q4_k:
        case QuantFormat::iq2_xxs:
        case QuantFormat::q2_k:
        case QuantFormat::iu4_g64_soa:
        case QuantFormat::mxfp4_b17:
        case QuantFormat::mxfp4_e8m0_planar:
        case QuantFormat::nvfp4:
        case QuantFormat::int4_g128: return true;
    }
    return false;
}

[[nodiscard]] constexpr bool is_mxfp4_w2_pair_source(QuantFormat q) noexcept {
    return q == QuantFormat::mxfp4_b17 || q == QuantFormat::mxfp4_e8m0_planar;
}

enum class FfnActivation : std::uint8_t {
    unknown = 0,
    swiglu,        // Dense SiLU(gate) * up; non-zero across nearly all channels
    geglu,         // Dense GELU(gate) * up; non-zero across nearly all channels
    squared_relu,  // ReLU(x)^2 (optionally tanh-clamped); high exact-zero sparsity
    relu,          // ReLU(x); high exact-zero sparsity
};

[[nodiscard]] constexpr bool is_sparse_relu_activation(FfnActivation activation) noexcept {
    return activation == FfnActivation::squared_relu || activation == FfnActivation::relu;
}

enum class AttentionKind : std::uint8_t {
    none = 0,
    mha,
    mqa,
    mla,
    dsa,
    gdn,
    gdp,
    hybrid_gdp_dsa,
    hybrid_gdn_full,
};

enum class RouterScoring : std::uint8_t {
    none = 0,
    softmax,
    normalized_sigmoid,
    sqrt_softplus,
};

enum class RouterBiasSpace : std::uint8_t {
    none = 0,
    logit,
    score,
};

[[nodiscard]] constexpr std::string_view router_bias_space_name(RouterBiasSpace space) noexcept {
    switch (space) {
        case RouterBiasSpace::none: return "none";
        case RouterBiasSpace::logit: return "logit";
        case RouterBiasSpace::score: return "score";
    }
    return "unknown";
}

[[nodiscard]] constexpr RouterBiasSpace router_bias_space_from_string(std::string_view s) noexcept {
    if (s == "logit") return RouterBiasSpace::logit;
    if (s == "score") return RouterBiasSpace::score;
    return RouterBiasSpace::none;
}

enum class ProfileTier : std::uint8_t {
    exact = 0,
    fast,
    quality,
    turbo,
};

[[nodiscard]] constexpr bool is_known_tier(ProfileTier tier) noexcept {
    switch (tier) {
        case ProfileTier::exact:
        case ProfileTier::fast:
        case ProfileTier::quality:
        case ProfileTier::turbo: return true;
    }
    return false;
}

enum class CapClass : std::uint8_t {
    exact = 0,  // Bit-preserving / EXACT-compatible
    fast,       // Bit-changing FAST optimization (requires fast or turbo tier)
    turbo,      // Statistical TURBO-only optimization (requires turbo tier)
};

struct DenseGeometry {
    std::uint32_t hidden_size = 0;
    std::uint32_t intermediate_size = 0;
    std::uint32_t num_layers = 0;
    std::uint32_t vocab_size = 0;
    std::uint32_t max_position_embeddings = 0;
    FfnActivation ffn_activation = FfnActivation::unknown;
    bool tied_embeddings = false;
    std::uint32_t mtp_layers = 0;

    constexpr bool operator==(const DenseGeometry&) const noexcept = default;
};

struct AttentionGeometry {
    AttentionKind kind = AttentionKind::none;
    std::uint32_t num_heads = 0;
    std::uint32_t num_kv_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t full_attention_layers = 0;
    bool has_dsa = false;
    std::uint32_t dsa_topk = 0;
    std::uint32_t dsa_index_heads = 0;
    std::uint32_t dsa_index_head_dim = 0;
    bool dsa_fp8_kv_cache = false;
    bool dsa_fp8_indexer = false;

    constexpr bool operator==(const AttentionGeometry&) const noexcept = default;
};

struct GdpGeometry {
    bool enabled = false;
    std::uint32_t num_layers = 0;
    std::uint32_t n_qk_heads = 0;
    std::uint32_t n_v_heads = 0;
    std::uint32_t qk_head_dim = 0;
    std::uint32_t v_head_dim = 0;
    std::uint32_t conv_kernel_size = 0;
    std::uint32_t num_householder = 0;

    // Packed Q, K[H], V[H] head stride in elements for a given local head count
    // (for qk=128, v=64, H=3: 704 * local_heads).
    [[nodiscard]] constexpr std::uint32_t packed_head_stride_for(std::uint32_t local_heads) const noexcept {
        if (!enabled || local_heads == 0U) return 0U;
        const std::uint32_t per_head = qk_head_dim * (1U + num_householder) + v_head_dim * num_householder;
        return local_heads * per_head;
    }

    [[nodiscard]] constexpr std::uint32_t packed_head_stride() const noexcept {
        return packed_head_stride_for(n_qk_heads);
    }

    constexpr bool operator==(const GdpGeometry&) const noexcept = default;
};

struct GdnGeometry {
    bool enabled = false;
    std::uint32_t num_layers = 0;
    std::uint32_t key_heads = 0;
    std::uint32_t value_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t conv_kernel_size = 0;

    constexpr bool operator==(const GdnGeometry&) const noexcept = default;
};

struct MoeGeometry {
    bool enabled = false;
    std::uint32_t moe_layers = 0;
    std::uint32_t num_experts = 0;
    std::uint32_t top_k = 0;
    std::uint32_t expert_hidden_dim = 0;   // W1 output / W2 input width (mid)
    std::uint32_t expert_latent_dim = 0;   // 0 if W2 outputs model hidden_size directly
    std::uint32_t num_shared_experts = 0;
    bool shortcut_moe = false;
    bool has_load_balancing_bias = false;
    RouterScoring router_scoring = RouterScoring::none;
    RouterBiasSpace router_bias_space = RouterBiasSpace::none;

    [[nodiscard]] constexpr std::uint32_t w2_output_width(std::uint32_t model_hidden) const noexcept {
        return expert_latent_dim != 0U ? expert_latent_dim : model_hidden;
    }

    constexpr bool operator==(const MoeGeometry&) const noexcept = default;
};

struct ResidualGeometry {
    bool has_hyper_connections = false;
    std::uint32_t num_streams = 1;
    bool static_fp32_mix = false;

    constexpr bool operator==(const ResidualGeometry&) const noexcept = default;
};

// Pure architecture geometry (from model TOML / config).
// Checkpoint-specific quantization formats live separately in ArtifactFormats.
struct ModelGeometry {
    std::string_view name{};
    std::string_view family{};
    std::string_view gguf_architecture{};
    DenseGeometry dense{};
    AttentionGeometry attention{};
    GdpGeometry gdp{};
    GdnGeometry gdn{};
    MoeGeometry moe{};
    ResidualGeometry residual{};

    constexpr bool operator==(const ModelGeometry&) const noexcept = default;
};

// Per-checkpoint tensor quantization formats (built from the opened GGUF / artifact index).
struct ArtifactFormats {
    QuantFormat dense_weights = QuantFormat::bf16;
    QuantFormat expert_weights = QuantFormat::none;
    QuantFormat lm_head = QuantFormat::bf16;
    QuantFormat kv_cache = QuantFormat::bf16;

    constexpr bool operator==(const ArtifactFormats&) const noexcept = default;
};

// Runtime execution topology and profile selection controls.
struct RuntimeShape {
    Backend backend = Backend::cpu;
    std::uint32_t world_size = 1U;       // TP/EP rank count (>= 1)
    std::uint32_t ep_world_size = 0U;    // 0 => defaults to world_size
    std::uint32_t local_heads = 0U;      // 0 => derived as attention.num_heads / world_size
    std::uint32_t local_gdp_heads = 0U;  // 0 => derived as gdp.n_qk_heads / world_size
    std::uint32_t concurrency = 1U;      // active serve slots / streams (>= 1)
    std::uint32_t draft_rows = 0U;       // speculative draft rows per step
    ProfileTier tier = ProfileTier::exact;
    bool allow_pending = false;          // benchmark opt-in for runnable-but-unqualified cells
    bool external_head = false;          // true when LM head is offloaded/external

    [[nodiscard]] constexpr std::uint32_t effective_ep_world() const noexcept {
        return ep_world_size != 0U ? ep_world_size : world_size;
    }

    constexpr bool operator==(const RuntimeShape&) const noexcept = default;
};

// Qualification & policy evidence for one capability on the current model/checkpoint/target.
struct CapReceipt {
    bool qualified = false;         // Qualification receipt exists (ready == true)
    bool runnable = false;          // Implementation is runnable under allow_pending / explicit_opt_in
    bool explicit_opt_in = false;   // Explicit CLI/env opt-in (never overrides CapClass tier forbids)
    bool explicit_opt_out = false;  // Explicit CLI/env opt-out
    std::string_view evidence{};    // Receipt reference or pending target explanation

    [[nodiscard]] static constexpr CapReceipt qualified_with(std::string_view ev = "qualified") noexcept {
        return {.qualified = true, .runnable = true, .evidence = ev};
    }

    [[nodiscard]] static constexpr CapReceipt pending_runnable(std::string_view ev = "pending qualification") noexcept {
        return {.qualified = false, .runnable = true, .evidence = ev};
    }

    [[nodiscard]] static constexpr CapReceipt unqualified_blocked(std::string_view ev = "unqualified and not runnable") noexcept {
        return {.qualified = false, .runnable = false, .evidence = ev};
    }

    constexpr bool operator==(const CapReceipt&) const noexcept = default;
};

struct QualificationPolicy {
    CapReceipt iu4a4_dense{};
    CapReceipt moe_regw_pf{};
    CapReceipt dsa_selected_pf{};
    CapReceipt gdp6{};
    CapReceipt screen_head_rot{};
    CapReceipt w2_pair_packed{};
    CapReceipt hc_row_reduce{};
    CapReceipt route_combine_512{};
    CapReceipt route_top10_512{};
    CapReceipt hc_deferred_rms{};

    constexpr bool operator==(const QualificationPolicy&) const noexcept = default;
};

// Structured boolean + reason for eligible, qualified, or selected state.
struct Status {
    bool ok = false;
    std::string_view reason{};

    [[nodiscard]] constexpr explicit operator bool() const noexcept { return ok; }

    [[nodiscard]] static constexpr Status yes(std::string_view why = {}) noexcept {
        return {true, why};
    }

    [[nodiscard]] static constexpr Status no(std::string_view why) noexcept {
        return {false, why};
    }

    constexpr bool operator==(const Status&) const noexcept = default;
};

struct CapResolution {
    Status eligible{};
    Status qualified{};
    Status selected{};

    constexpr bool operator==(const CapResolution&) const noexcept = default;
};

[[nodiscard]] constexpr Status validate_geometry(const ModelGeometry& geom) noexcept {
    if (geom.name.empty()) return Status::no("geometry name must be non-empty");
    if (geom.dense.hidden_size == 0U || geom.dense.num_layers == 0U || geom.dense.vocab_size == 0U)
        return Status::no("dense geometry requires positive hidden_size, num_layers and vocab_size");
    if (geom.dense.intermediate_size == 0U)
        return Status::no("dense geometry requires positive intermediate_size");
    if (geom.dense.ffn_activation == FfnActivation::unknown)
        return Status::no("dense geometry requires a known ffn_activation");
    if (geom.attention.kind == AttentionKind::none)
        return Status::no("attention geometry requires a known kind");
    if (geom.attention.num_heads == 0U || geom.attention.num_kv_heads == 0U || geom.attention.head_dim == 0U)
        return Status::no("attention geometry requires positive num_heads, num_kv_heads and head_dim");
    if (geom.attention.num_heads % geom.attention.num_kv_heads != 0U)
        return Status::no("attention num_heads must be divisible by num_kv_heads");
    if (geom.attention.has_dsa) {
        if (geom.attention.dsa_topk == 0U || geom.attention.dsa_index_heads == 0U ||
            geom.attention.dsa_index_head_dim == 0U)
            return Status::no("DSA geometry requires positive topk, index_heads and index_head_dim");
    }
    if (geom.gdp.enabled) {
        if (geom.gdp.num_layers == 0U || geom.gdp.n_qk_heads == 0U || geom.gdp.n_v_heads == 0U ||
            geom.gdp.qk_head_dim == 0U || geom.gdp.v_head_dim == 0U ||
            geom.gdp.conv_kernel_size == 0U || geom.gdp.num_householder == 0U)
            return Status::no("GDP geometry requires positive layers, heads, head dims, conv kernel and householder count");
    }
    if (geom.gdn.enabled) {
        if (geom.gdn.num_layers == 0U || geom.gdn.key_heads == 0U || geom.gdn.value_heads == 0U ||
            geom.gdn.head_dim == 0U || geom.gdn.conv_kernel_size == 0U)
            return Status::no("GDN geometry requires positive layers, heads, head_dim and conv kernel");
    }
    if (geom.moe.enabled) {
        if (geom.moe.moe_layers == 0U || geom.moe.num_experts == 0U || geom.moe.top_k == 0U ||
            geom.moe.top_k > geom.moe.num_experts || geom.moe.expert_hidden_dim == 0U)
            return Status::no("MoE geometry requires positive moe_layers, num_experts, valid top_k and expert_hidden_dim");
    }
    if (geom.residual.has_hyper_connections) {
        if (geom.residual.num_streams <= 1U)
            return Status::no("hyper-connections require num_streams > 1");
    } else if (geom.residual.num_streams == 0U) {
        return Status::no("residual geometry requires num_streams >= 1");
    }
    return Status::yes();
}

[[nodiscard]] constexpr Status validate_formats(const ArtifactFormats& formats) noexcept {
    if (!is_known_quant(formats.dense_weights) || !is_known_quant(formats.expert_weights) ||
        !is_known_quant(formats.lm_head) || !is_known_quant(formats.kv_cache))
        return Status::no("artifact formats contain an unknown QuantFormat");
    return Status::yes();
}

[[nodiscard]] constexpr Status validate_runtime(const RuntimeShape& runtime) noexcept {
    if (!is_known_backend(runtime.backend)) return Status::no("unknown target backend");
    if (!is_known_tier(runtime.tier)) return Status::no("unknown profile tier");
    if (runtime.world_size == 0U) return Status::no("runtime world_size must be >= 1");
    if (runtime.concurrency == 0U) return Status::no("runtime concurrency must be >= 1");
    return Status::yes();
}

enum class CommonCapBit : std::uint32_t {
    iu4a4_dense       = 1U << 0,
    moe_regw_pf       = 1U << 1,
    dsa_selected_pf   = 1U << 2,
    gdp6              = 1U << 3,
    screen_head_rot   = 1U << 4,
    w2_pair_packed    = 1U << 5,
    hc_row_reduce     = 1U << 6,
    route_combine_512 = 1U << 7,
};

struct CommonCaps {
    RuntimeShape runtime{};

    // The 8 primary common-core optimizations (eligible / qualified / selected separated).
    CapResolution iu4a4_dense{};
    CapResolution moe_regw_pf{};
    CapResolution dsa_selected_pf{};
    CapResolution gdp6{};
    CapResolution screen_head_rot{};
    CapResolution w2_pair_packed{};
    CapResolution hc_row_reduce{};
    CapResolution route_combine_512{};

    // Derived sub-capabilities and resolved kernel parameters (populated when eligible).
    CapResolution route_top10_512{};
    CapResolution hc_deferred_rms{};
    std::uint32_t screen_head_rot_prefix_bits = 0;
    std::uint32_t screen_head_rot_local_rows = 0;
    std::uint32_t dsa_selected_pf_local_heads = 0;
    std::uint32_t w2_pair_width = 0;
    std::uint32_t w2_pair_mid = 0;
    std::uint32_t gdp6_local_heads = 0;
    std::uint32_t gdp6_packed_stride = 0;

    [[nodiscard]] constexpr std::uint32_t eligible_mask() const noexcept {
        std::uint32_t bits = 0U;
        if (iu4a4_dense.eligible)       bits |= static_cast<std::uint32_t>(CommonCapBit::iu4a4_dense);
        if (moe_regw_pf.eligible)       bits |= static_cast<std::uint32_t>(CommonCapBit::moe_regw_pf);
        if (dsa_selected_pf.eligible)   bits |= static_cast<std::uint32_t>(CommonCapBit::dsa_selected_pf);
        if (gdp6.eligible)              bits |= static_cast<std::uint32_t>(CommonCapBit::gdp6);
        if (screen_head_rot.eligible)   bits |= static_cast<std::uint32_t>(CommonCapBit::screen_head_rot);
        if (w2_pair_packed.eligible)    bits |= static_cast<std::uint32_t>(CommonCapBit::w2_pair_packed);
        if (hc_row_reduce.eligible)     bits |= static_cast<std::uint32_t>(CommonCapBit::hc_row_reduce);
        if (route_combine_512.eligible) bits |= static_cast<std::uint32_t>(CommonCapBit::route_combine_512);
        return bits;
    }

    [[nodiscard]] constexpr std::uint32_t qualified_mask() const noexcept {
        std::uint32_t bits = 0U;
        if (iu4a4_dense.qualified)       bits |= static_cast<std::uint32_t>(CommonCapBit::iu4a4_dense);
        if (moe_regw_pf.qualified)       bits |= static_cast<std::uint32_t>(CommonCapBit::moe_regw_pf);
        if (dsa_selected_pf.qualified)   bits |= static_cast<std::uint32_t>(CommonCapBit::dsa_selected_pf);
        if (gdp6.qualified)              bits |= static_cast<std::uint32_t>(CommonCapBit::gdp6);
        if (screen_head_rot.qualified)   bits |= static_cast<std::uint32_t>(CommonCapBit::screen_head_rot);
        if (w2_pair_packed.qualified)    bits |= static_cast<std::uint32_t>(CommonCapBit::w2_pair_packed);
        if (hc_row_reduce.qualified)     bits |= static_cast<std::uint32_t>(CommonCapBit::hc_row_reduce);
        if (route_combine_512.qualified) bits |= static_cast<std::uint32_t>(CommonCapBit::route_combine_512);
        return bits;
    }

    [[nodiscard]] constexpr std::uint32_t selected_mask() const noexcept {
        std::uint32_t bits = 0U;
        if (iu4a4_dense.selected)       bits |= static_cast<std::uint32_t>(CommonCapBit::iu4a4_dense);
        if (moe_regw_pf.selected)       bits |= static_cast<std::uint32_t>(CommonCapBit::moe_regw_pf);
        if (dsa_selected_pf.selected)   bits |= static_cast<std::uint32_t>(CommonCapBit::dsa_selected_pf);
        if (gdp6.selected)              bits |= static_cast<std::uint32_t>(CommonCapBit::gdp6);
        if (screen_head_rot.selected)   bits |= static_cast<std::uint32_t>(CommonCapBit::screen_head_rot);
        if (w2_pair_packed.selected)    bits |= static_cast<std::uint32_t>(CommonCapBit::w2_pair_packed);
        if (hc_row_reduce.selected)     bits |= static_cast<std::uint32_t>(CommonCapBit::hc_row_reduce);
        if (route_combine_512.selected) bits |= static_cast<std::uint32_t>(CommonCapBit::route_combine_512);
        return bits;
    }

    [[nodiscard]] constexpr unsigned eligible_count() const noexcept {
        return static_cast<unsigned>(bool(iu4a4_dense.eligible)) +
               static_cast<unsigned>(bool(moe_regw_pf.eligible)) +
               static_cast<unsigned>(bool(dsa_selected_pf.eligible)) +
               static_cast<unsigned>(bool(gdp6.eligible)) +
               static_cast<unsigned>(bool(screen_head_rot.eligible)) +
               static_cast<unsigned>(bool(w2_pair_packed.eligible)) +
               static_cast<unsigned>(bool(hc_row_reduce.eligible)) +
               static_cast<unsigned>(bool(route_combine_512.eligible));
    }

    [[nodiscard]] constexpr unsigned qualified_count() const noexcept {
        return static_cast<unsigned>(bool(iu4a4_dense.qualified)) +
               static_cast<unsigned>(bool(moe_regw_pf.qualified)) +
               static_cast<unsigned>(bool(dsa_selected_pf.qualified)) +
               static_cast<unsigned>(bool(gdp6.qualified)) +
               static_cast<unsigned>(bool(screen_head_rot.qualified)) +
               static_cast<unsigned>(bool(w2_pair_packed.qualified)) +
               static_cast<unsigned>(bool(hc_row_reduce.qualified)) +
               static_cast<unsigned>(bool(route_combine_512.qualified));
    }

    [[nodiscard]] constexpr unsigned selected_count() const noexcept {
        return static_cast<unsigned>(bool(iu4a4_dense.selected)) +
               static_cast<unsigned>(bool(moe_regw_pf.selected)) +
               static_cast<unsigned>(bool(dsa_selected_pf.selected)) +
               static_cast<unsigned>(bool(gdp6.selected)) +
               static_cast<unsigned>(bool(screen_head_rot.selected)) +
               static_cast<unsigned>(bool(w2_pair_packed.selected)) +
               static_cast<unsigned>(bool(hc_row_reduce.selected)) +
               static_cast<unsigned>(bool(route_combine_512.selected));
    }

    constexpr bool operator==(const CommonCaps&) const noexcept = default;
};

namespace detail {

inline constexpr std::uint32_t kIu4A4Block = 128U;
inline constexpr std::uint32_t kIu4A4MaxInputs = 131072U;

[[nodiscard]] constexpr std::uint32_t derive_local_heads(const ModelGeometry& d, const RuntimeShape& rt) noexcept {
    if (rt.local_heads != 0U) {
        return rt.local_heads <= d.attention.num_heads ? rt.local_heads : 0U;
    }
    if (d.attention.num_heads % rt.world_size != 0U) return 0U;
    return d.attention.num_heads / rt.world_size;
}

[[nodiscard]] constexpr std::uint32_t derive_local_gdp_heads(const ModelGeometry& d, const RuntimeShape& rt) noexcept {
    if (!d.gdp.enabled) return 0U;
    if (rt.local_gdp_heads != 0U) {
        return rt.local_gdp_heads <= d.gdp.n_qk_heads ? rt.local_gdp_heads : 0U;
    }
    if (d.gdp.n_qk_heads % rt.world_size != 0U) return 0U;
    return d.gdp.n_qk_heads / rt.world_size;
}

[[nodiscard]] constexpr std::uint32_t derive_local_vocab_rows(const ModelGeometry& d, const RuntimeShape& rt) noexcept {
    if (d.dense.vocab_size % rt.world_size != 0U) return 0U;
    return d.dense.vocab_size / rt.world_size;
}

[[nodiscard]] constexpr Status eligible_iu4a4_dense(
    const ModelGeometry& d, const ArtifactFormats& f, const RuntimeShape& rt) noexcept {
    if (!supports_iu4_wmma(rt.backend))
        return Status::no("iu4a4_dense requires RDNA IU4 WMMA backend (rdna3/gfx1151/rdna4)");
    if (f.dense_weights != QuantFormat::iu4_g64_soa)
        return Status::no("iu4a4_dense requires IU4_G64_SOA dense weights");
    if (d.dense.hidden_size % kIu4A4Block != 0U || d.dense.hidden_size > kIu4A4MaxInputs)
        return Status::no("iu4a4_dense requires hidden_size divisible by 128 and <= 131072");
    if (d.dense.intermediate_size % 16U != 0U || d.dense.intermediate_size > kIu4A4MaxInputs)
        return Status::no("iu4a4_dense requires intermediate_size divisible by 16 and <= 131072");
    return Status::yes();
}

[[nodiscard]] constexpr Status eligible_moe_regw_pf(
    const ModelGeometry& d, const ArtifactFormats& f, const RuntimeShape& rt) noexcept {
    if (!d.moe.enabled)
        return Status::no("moe_regw_pf requires an MoE model");
    if (!is_gfx1151(rt.backend))
        return Status::no("moe_regw_pf requires HIP gfx1151 wave32 target");
    if (f.expert_weights != QuantFormat::mxfp4_b17)
        return Status::no("moe_regw_pf requires MXFP4 B17 expert weights (planar MXFP4+E8M0 refused)");
    if (rt.effective_ep_world() != 1U)
        return Status::no("moe_regw_pf requires EP world_size == 1");
    if (d.moe.num_experts > hip::core::regw::max_experts)
        return Status::no("moe_regw_pf requires num_experts <= 65535");
    const std::uint32_t w2_out = d.moe.w2_output_width(d.dense.hidden_size);
    if (!hip::core::regw::admits(d.moe.num_experts, d.moe.expert_hidden_dim, w2_out, rt.effective_ep_world()))
        return Status::no("moe_regw_pf requires expert_hidden_dim and W2 output width divisible by 256");
    return Status::yes();
}

[[nodiscard]] constexpr Status eligible_dsa_selected_pf(
    const ModelGeometry& d, const ArtifactFormats& f, const RuntimeShape& rt) noexcept {
    if (!d.attention.has_dsa)
        return Status::no("dsa_selected_pf requires DSA sparse attention");
    if (!is_gfx1151(rt.backend))
        return Status::no("dsa_selected_pf requires HIP gfx1151 wave32 target");
    if (!d.attention.dsa_fp8_kv_cache || f.kv_cache != QuantFormat::fp8_e4m3)
        return Status::no("dsa_selected_pf requires FP8 E4M3 KV cache");
    if (d.attention.num_kv_heads != 1U)
        return Status::no("dsa_selected_pf requires MQA (num_kv_heads == 1)");
    if (d.attention.head_dim != hip::core::selected_pf::width)
        return Status::no("dsa_selected_pf requires head_dim == 256");
    const std::uint32_t local_heads = derive_local_heads(d, rt);
    if (local_heads == 0U)
        return Status::no("dsa_selected_pf requires valid local_heads (num_heads divisible by world_size)");
    if (!hip::core::selected_pf::admits(local_heads, d.attention.num_kv_heads, d.attention.head_dim))
        return Status::no("dsa_selected_pf requires local_heads == 16 (kernel is fixed at 16 heads)");
    return Status::yes();
}

[[nodiscard]] constexpr Status eligible_gdp6(
    const ModelGeometry& d, const ArtifactFormats& f, const RuntimeShape& rt) noexcept {
    if (!d.gdp.enabled)
        return Status::no("gdp6 requires GDP linear attention layers");
    if (!is_gfx1151(rt.backend) && !is_cuda(rt.backend))
        return Status::no("gdp6 requires HIP gfx1151 wave32 or CUDA backend");
    if (is_cuda(rt.backend) && f.dense_weights != QuantFormat::iu4_g64_soa)
        return Status::no("CUDA gdp6 fused projection requires IU4_G64_SOA dense weights");
    if (d.dense.hidden_size % 64U != 0U)
        return Status::no("gdp6 requires hidden_size divisible by 64");
    if (d.gdp.n_qk_heads != d.gdp.n_v_heads)
        return Status::no("gdp6 requires n_qk_heads == n_v_heads");
    if (d.gdp.qk_head_dim != 128U || d.gdp.v_head_dim != 64U)
        return Status::no("gdp6 requires qk_head_dim == 128 and v_head_dim == 64");
    if (d.gdp.num_householder != 3U || d.gdp.conv_kernel_size != core::iu4a4_gdp6::kConvKernelSize)
        return Status::no("gdp6 requires 3 Householder reflections and conv_kernel_size == 4");
    const std::uint32_t local_gdp_heads = derive_local_gdp_heads(d, rt);
    if (local_gdp_heads == 0U)
        return Status::no("gdp6 requires valid local GDP head count (n_qk_heads divisible by world_size)");
    if (!core::iu4a4_gdp6::admits(local_gdp_heads, d.gdp.qk_head_dim, d.gdp.v_head_dim,
                                    d.gdp.num_householder, d.gdp.conv_kernel_size))
        return Status::no("gdp6 requires local head count in {12, 20, 24, 40}");
    const std::uint32_t stride = d.gdp.packed_head_stride_for(local_gdp_heads);
    if (stride == 0U || stride % 704U != 0U)
        return Status::no("gdp6 requires packed head stride divisible by 704");
    return Status::yes();
}

[[nodiscard]] constexpr Status eligible_screen_head_rot(
    const ModelGeometry& d, const ArtifactFormats& f, const RuntimeShape& rt) noexcept {
    // Dense GDN binding (qwen35/screen_head_rot_bind.hpp) is gfx1151 wave32 single-rank only.
    const bool dense_gdn_binding = d.gdn.enabled && !d.moe.enabled;
    if (dense_gdn_binding) {
        if (!is_gfx1151(rt.backend))
            return Status::no("screen_head_rot requires HIP gfx1151 wave32 target for dense GDN binding");
        if (rt.world_size != 1U)
            return Status::no("screen_head_rot requires single-rank (world_size == 1) for dense GDN binding");
    } else if (!is_gfx1151(rt.backend) && !is_cuda_sm120(rt.backend)) {
        return Status::no("screen_head_rot requires HIP gfx1151 wave32 or CUDA sm_120 target");
    }
    if (f.lm_head != QuantFormat::iu4_g64_soa)
        return Status::no("screen_head_rot requires IU4_G64_SOA lm_head weights");
    const std::uint32_t width = d.dense.hidden_size;
    if (width < 64U || width % 64U != 0U)
        return Status::no("screen_head_rot requires hidden_size >= 64 and divisible by 64");
    const std::uint32_t words = width / 32U;
    if (words > core::screen_head_rot::tile)
        return Status::no("screen_head_rot requires hidden_size <= 8192 (words <= 256)");
    const std::uint32_t local_rows = derive_local_vocab_rows(d, rt);
    if (local_rows == 0U)
        return Status::no("screen_head_rot requires vocab_size divisible by world_size");
    if (local_rows % 16U != 0U)
        return Status::no("screen_head_rot TiledIu4Head requires local vocab rows divisible by 16");
    if (local_rows > 0xffffffffU / words)
        return Status::no("screen_head_rot sign table exceeds 32-bit word index");
    const std::uint32_t probes = (local_rows + 1023U) / 1024U;
    if (probes > core::screen_head_rot::partials)
        return Status::no("screen_head_rot probe count exceeds partial reduction slots");
    const std::uint32_t prefix = core::screen_head_rot::default_prefix_bits(width);
    if (!core::screen_head_rot::admits_tiled_iu4_shape(width, local_rows, prefix))
        return Status::no("screen_head_rot rejected by core::screen_head_rot::admits_tiled_iu4_shape");
    return Status::yes();
}

[[nodiscard]] constexpr Status eligible_w2_pair_packed(
    const ModelGeometry& d, const ArtifactFormats& f, const RuntimeShape& rt) noexcept {
    if (!d.moe.enabled)
        return Status::no("w2_pair_packed requires an MoE model");
    if (!is_sparse_relu_activation(d.dense.ffn_activation))
        return Status::no("w2_pair_packed requires sparse ReLU/squared_relu activation (SwiGLU/GeGLU rejected)");
    if (!is_mxfp4_w2_pair_source(f.expert_weights))
        return Status::no("w2_pair_packed requires MXFP4 B17 or planar MXFP4+E8M0 expert weights");
    if (!is_rdna_wave32(rt.backend) && !is_cuda(rt.backend))
        return Status::no("w2_pair_packed requires HIP RDNA wave32 or CUDA backend");
    if (d.moe.top_k > moe::w2_pair_detail::max_slots)
        return Status::no("w2_pair_packed requires top_k <= 65535");
    const std::uint32_t mid = d.moe.expert_hidden_dim;
    const std::uint32_t width = d.moe.w2_output_width(d.dense.hidden_size);
    if (mid % moe::w2_pair_detail::k_block != 0U ||
        (mid > moe::w2_pair_detail::max_mid_standard && mid != moe::w2_pair_detail::max_mid_wide))
        return Status::no("w2_pair_packed requires expert_hidden_dim % 32 == 0 and (<= 4096 or == 7168)");
    if (!moe::w2_pair_detail::admits_shape(mid, width, d.moe.top_k))
        return Status::no("w2_pair_packed requires W2 output width divisible by 128");
    return Status::yes();
}

[[nodiscard]] constexpr Status eligible_hc_row_reduce(
    const ModelGeometry& d, const RuntimeShape& rt) noexcept {
    if (!d.residual.has_hyper_connections || d.residual.num_streams <= 1U)
        return Status::no("hc_row_reduce requires hyper-connection multi-stream residuals");
    if (!is_rdna_wave32(rt.backend))
        return Status::no("hc_row_reduce requires HIP RDNA wave32 backend");
    if (d.dense.hidden_size % 256U != 0U)
        return Status::no("hc_row_reduce requires hidden_size divisible by 256");
    return Status::yes();
}

[[nodiscard]] constexpr Status eligible_hc_deferred_rms(
    const ModelGeometry& d, const RuntimeShape& rt) noexcept {
    if (const auto base = eligible_hc_row_reduce(d, rt); !base)
        return base;
    if (!d.residual.static_fp32_mix)
        return Status::no("hc_deferred_rms requires static FP32 hyper-connection mix weights");
    if (d.dense.hidden_size % 1024U != 0U)
        return Status::no("hc_deferred_rms requires hidden_size divisible by 1024");
    return Status::yes();
}

[[nodiscard]] constexpr Status eligible_route_top10_512(
    const ModelGeometry& d, const RuntimeShape& rt) noexcept {
    if (!d.moe.enabled)
        return Status::no("route_combine_512 requires an MoE model");
    if (!is_rdna_wave32(rt.backend))
        return Status::no("route_combine_512 requires HIP RDNA wave32 backend");
    if (d.moe.num_experts != 512U || d.moe.top_k != 10U)
        return Status::no("route_combine_512 requires exactly 512 experts and top_k == 10");
    if (d.moe.router_scoring != RouterScoring::normalized_sigmoid)
        return Status::no("route_combine_512 requires normalized_sigmoid router scoring");
    if (!d.moe.has_load_balancing_bias)
        return Status::no("route_combine_512 requires router load-balancing bias");
    return Status::yes();
}

[[nodiscard]] constexpr Status eligible_route_combine_512(
    const ModelGeometry& d, const RuntimeShape& rt) noexcept {
    if (const auto router = eligible_route_top10_512(d, rt); !router)
        return router;
    if (d.moe.w2_output_width(d.dense.hidden_size) != 768U)
        return Status::no("route_combine_512 combine768 requires MoE W2 output width == 768");
    return Status::yes();
}

[[nodiscard]] constexpr CapResolution finalize_cap(
    Status elig,
    CapClass cap_class,
    const CapReceipt& receipt,
    const RuntimeShape& rt,
    Status regime_check = Status::yes()) noexcept {
    CapResolution out{};
    out.eligible = elig;
    if (!elig) {
        out.qualified = Status::no(elig.reason);
        out.selected = Status::no(elig.reason);
        return out;
    }

    if (receipt.qualified) {
        out.qualified = Status::yes(receipt.evidence.empty() ? "qualified" : receipt.evidence);
    } else {
        out.qualified = Status::no(
            receipt.evidence.empty() ? "no qualification receipt for this capability" : receipt.evidence);
    }

    if (receipt.explicit_opt_out) {
        out.selected = Status::no("explicitly disabled by policy/switch");
        return out;
    }

    if (cap_class == CapClass::turbo && rt.tier != ProfileTier::turbo) {
        out.selected = Status::no("statistical TURBO capability cannot be selected outside ProfileTier::turbo");
        return out;
    }
    if (cap_class == CapClass::fast &&
        (rt.tier == ProfileTier::exact || rt.tier == ProfileTier::quality)) {
        out.selected = Status::no("bit-changing FAST capability cannot be selected under EXACT/QUALITY tier");
        return out;
    }
    if (!regime_check) {
        out.selected = regime_check;
        return out;
    }

    if (receipt.qualified) {
        out.selected = Status::yes(receipt.evidence.empty() ? "qualified for tier" : receipt.evidence);
    } else if ((rt.allow_pending || receipt.explicit_opt_in) && receipt.runnable) {
        out.selected = Status::yes("unqualified pending override (allow_pending/explicit_opt_in)");
    } else if (!receipt.runnable) {
        out.selected = Status::no("unqualified and not runnable in this configuration");
    } else {
        out.selected = Status::no(
            receipt.evidence.empty()
                ? "pending qualification receipt (set allow_pending for benchmark only)"
                : receipt.evidence);
    }
    return out;
}

[[nodiscard]] constexpr Status regime_dsa_selected_pf(const RuntimeShape& rt) noexcept {
    if (rt.concurrency != 1U)
        return Status::no("dsa_selected_pf requires single-stream concurrency == 1");
    return Status::yes();
}

[[nodiscard]] constexpr Status regime_screen_head_rot(
    const ModelGeometry& d, const RuntimeShape& rt) noexcept {
    if (rt.external_head)
        return Status::no("screen_head_rot requires resident (non-external) LM head");
    // Align with shipped bindings:
    // - Dense GDN binding (qwen35/screen_head_rot_bind.hpp): admits packed slots / 1..max_batch rows.
    // - MoE binding (nemochonk/nano_screen_head_bind.hpp): single-stream (concurrency == 1), drafts <= 3 (max_batch - 1).
    if (d.gdn.enabled && !d.moe.enabled) {
        const std::uint64_t pass_rows =
            std::uint64_t{rt.concurrency} * (1ULL + std::uint64_t{rt.draft_rows});
        if (pass_rows > core::screen_head_rot::max_batch)
            return Status::no("screen_head_rot pass rows exceed core::screen_head_rot::max_batch");
        return Status::yes();
    }
    if (rt.concurrency != 1U)
        return Status::no("screen_head_rot requires concurrency == 1");
    if (rt.draft_rows >= core::screen_head_rot::max_batch)
        return Status::no("screen_head_rot requires draft_rows <= 3 (max_batch - 1)");
    return Status::yes();
}

}  // namespace detail

// Pure declarative capability resolver: maps (ModelGeometry, ArtifactFormats, RuntimeShape, QualificationPolicy)
// -> CommonCaps with separate eligible / qualified / selected verdicts.
// Fails closed if geometry, formats, or runtime shape is invalid.
[[nodiscard]] constexpr CommonCaps resolve_common_caps(
    const ModelGeometry& geom,
    const ArtifactFormats& formats,
    const RuntimeShape& runtime,
    const QualificationPolicy& policy = {}) noexcept {
    CommonCaps caps{};
    caps.runtime = runtime;

    const auto fail_all = [&runtime](std::string_view reason) noexcept {
        CommonCaps c{};
        c.runtime = runtime;
        const Status no = Status::no(reason);
        const CapResolution r{no, no, no};
        c.iu4a4_dense = r;
        c.moe_regw_pf = r;
        c.dsa_selected_pf = r;
        c.gdp6 = r;
        c.screen_head_rot = r;
        c.w2_pair_packed = r;
        c.hc_row_reduce = r;
        c.route_combine_512 = r;
        c.route_top10_512 = r;
        c.hc_deferred_rms = r;
        return c;
    };

    if (const auto rt_ok = validate_runtime(runtime); !rt_ok) return fail_all(rt_ok.reason);
    if (const auto fmt_ok = validate_formats(formats); !fmt_ok) return fail_all(fmt_ok.reason);
    if (const auto geom_ok = validate_geometry(geom); !geom_ok) return fail_all(geom_ok.reason);

    caps.iu4a4_dense = detail::finalize_cap(
        detail::eligible_iu4a4_dense(geom, formats, runtime),
        CapClass::fast, policy.iu4a4_dense, runtime);
    caps.moe_regw_pf = detail::finalize_cap(
        detail::eligible_moe_regw_pf(geom, formats, runtime),
        CapClass::fast, policy.moe_regw_pf, runtime);
    caps.dsa_selected_pf = detail::finalize_cap(
        detail::eligible_dsa_selected_pf(geom, formats, runtime),
        CapClass::fast, policy.dsa_selected_pf, runtime,
        detail::regime_dsa_selected_pf(runtime));
    caps.gdp6 = detail::finalize_cap(
        detail::eligible_gdp6(geom, formats, runtime),
        CapClass::exact, policy.gdp6, runtime);
    caps.screen_head_rot = detail::finalize_cap(
        detail::eligible_screen_head_rot(geom, formats, runtime),
        CapClass::turbo, policy.screen_head_rot, runtime,
        detail::regime_screen_head_rot(geom, runtime));
    caps.w2_pair_packed = detail::finalize_cap(
        detail::eligible_w2_pair_packed(geom, formats, runtime),
        CapClass::exact, policy.w2_pair_packed, runtime);
    caps.hc_row_reduce = detail::finalize_cap(
        detail::eligible_hc_row_reduce(geom, runtime),
        CapClass::exact, policy.hc_row_reduce, runtime);
    caps.route_combine_512 = detail::finalize_cap(
        detail::eligible_route_combine_512(geom, runtime),
        CapClass::exact, policy.route_combine_512, runtime);
    caps.route_top10_512 = detail::finalize_cap(
        detail::eligible_route_top10_512(geom, runtime),
        CapClass::exact, policy.route_top10_512, runtime);
    caps.hc_deferred_rms = detail::finalize_cap(
        detail::eligible_hc_deferred_rms(geom, runtime),
        CapClass::exact, policy.hc_deferred_rms, runtime);

    if (caps.screen_head_rot.eligible) {
        caps.screen_head_rot_prefix_bits = core::screen_head_rot::default_prefix_bits(geom.dense.hidden_size);
        caps.screen_head_rot_local_rows = detail::derive_local_vocab_rows(geom, runtime);
    }
    if (caps.dsa_selected_pf.eligible) {
        caps.dsa_selected_pf_local_heads = detail::derive_local_heads(geom, runtime);
    }
    if (caps.w2_pair_packed.eligible) {
        caps.w2_pair_width = geom.moe.w2_output_width(geom.dense.hidden_size);
        caps.w2_pair_mid = geom.moe.expert_hidden_dim;
    }
    if (caps.gdp6.eligible) {
        caps.gdp6_local_heads = detail::derive_local_gdp_heads(geom, runtime);
        caps.gdp6_packed_stride = geom.gdp.packed_head_stride_for(caps.gdp6_local_heads);
    }
    return caps;
}

// ---------------------------------------------------------------------------
// Built-in declarative ModelGeometry registry entries (geometry only; no checkpoint quant!)
// ---------------------------------------------------------------------------

// NemoChonk-Nano-95B (models/nemochonk_nano_95b.toml).
inline constexpr ModelGeometry kNano95B{
    .name = "nemochonk_nano_95b",
    .family = "nemochonk",
    .gguf_architecture = "nemochonk",
    .dense = {
        .hidden_size = 3072U,
        .intermediate_size = 12288U,
        .num_layers = 40U,
        .vocab_size = 262144U,
        .max_position_embeddings = 1048576U,
        .ffn_activation = FfnActivation::squared_relu,
        .tied_embeddings = false,
        .mtp_layers = 1U,
    },
    .attention = {
        .kind = AttentionKind::hybrid_gdp_dsa,
        .num_heads = 16U,
        .num_kv_heads = 1U,
        .head_dim = 256U,
        .full_attention_layers = 8U,
        .has_dsa = true,
        .dsa_topk = 2048U,
        .dsa_index_heads = 4U,
        .dsa_index_head_dim = 128U,
        .dsa_fp8_kv_cache = true,
        .dsa_fp8_indexer = true,
    },
    .gdp = {
        .enabled = true,
        .num_layers = 32U,
        .n_qk_heads = 24U,
        .n_v_heads = 24U,
        .qk_head_dim = 128U,
        .v_head_dim = 64U,
        .conv_kernel_size = 4U,
        .num_householder = 3U,
    },
    .gdn = {},
    .moe = {
        .enabled = true,
        .moe_layers = 28U,
        .num_experts = 512U,
        .top_k = 10U,
        .expert_hidden_dim = 4096U,
        .expert_latent_dim = 768U,
        .num_shared_experts = 1U,
        .shortcut_moe = true,
        .has_load_balancing_bias = true,
        .router_scoring = RouterScoring::normalized_sigmoid,
        .router_bias_space = RouterBiasSpace::score,
    },
    .residual = {
        .has_hyper_connections = true,
        .num_streams = 3U,
        .static_fp32_mix = true,
    },
};

// NemoChonk-Flash-422B (models/nemochonk_flash_422b.toml).
inline constexpr ModelGeometry kFlash422B{
    .name = "nemochonk_flash_422b",
    .family = "nemochonk",
    .gguf_architecture = "nemochonk",
    .dense = {
        .hidden_size = 5632U,
        .intermediate_size = 22528U,
        .num_layers = 92U,
        .vocab_size = 262144U,
        .max_position_embeddings = 1048576U,
        .ffn_activation = FfnActivation::squared_relu,
        .tied_embeddings = false,
        .mtp_layers = 1U,
    },
    .attention = {
        .kind = AttentionKind::hybrid_gdp_dsa,
        .num_heads = 32U,
        .num_kv_heads = 1U,
        .head_dim = 256U,
        .full_attention_layers = 12U,
        .has_dsa = true,
        .dsa_topk = 2048U,
        .dsa_index_heads = 8U,
        .dsa_index_head_dim = 128U,
        .dsa_fp8_kv_cache = true,
        .dsa_fp8_indexer = true,
    },
    .gdp = {
        .enabled = true,
        .num_layers = 40U,
        .n_qk_heads = 40U,
        .n_v_heads = 40U,
        .qk_head_dim = 128U,
        .v_head_dim = 64U,
        .conv_kernel_size = 4U,
        .num_householder = 3U,
    },
    .gdn = {},
    .moe = {
        .enabled = true,
        .moe_layers = 36U,
        .num_experts = 512U,
        .top_k = 10U,
        .expert_hidden_dim = 7168U,
        .expert_latent_dim = 1536U,
        .num_shared_experts = 1U,
        .shortcut_moe = true,
        .has_load_balancing_bias = true,
        .router_scoring = RouterScoring::normalized_sigmoid,
        .router_bias_space = RouterBiasSpace::logit,
    },
    .residual = {
        .has_hyper_connections = true,
        .num_streams = 3U,
        .static_fp32_mix = true,
    },
};

// DeepSeek-V4.1-Flash (models/deepseek-v4.1-flash.toml).
inline constexpr ModelGeometry kDeepSeekV41{
    .name = "deepseek-v4.1-flash",
    .family = "deepseek41",
    .gguf_architecture = "deepseek41",
    .dense = {
        .hidden_size = 5120U,
        .intermediate_size = 2304U,
        .num_layers = 40U,
        .vocab_size = 129280U,
        .max_position_embeddings = 1048576U,
        .ffn_activation = FfnActivation::swiglu,
        .tied_embeddings = false,
        .mtp_layers = 3U,
    },
    .attention = {
        .kind = AttentionKind::dsa,
        .num_heads = 64U,
        .num_kv_heads = 1U,
        .head_dim = 512U,
        .full_attention_layers = 40U,
        .has_dsa = true,
        .dsa_topk = 512U,
        .dsa_index_heads = 32U,
        .dsa_index_head_dim = 128U,
        .dsa_fp8_kv_cache = true,
        .dsa_fp8_indexer = true,
    },
    .gdp = {},
    .gdn = {},
    .moe = {
        .enabled = true,
        .moe_layers = 40U,
        .num_experts = 384U,
        .top_k = 6U,
        .expert_hidden_dim = 2304U,
        .expert_latent_dim = 0U,
        .num_shared_experts = 1U,
        .shortcut_moe = false,
        .has_load_balancing_bias = false,
        .router_scoring = RouterScoring::sqrt_softplus,
    },
    .residual = {
        .has_hyper_connections = true,
        .num_streams = 4U,
        .static_fp32_mix = false,
    },
};

// Qwen3.5-27B / Qwen3.8-27B dense hybrid GDN + gated full attention (models/qwen3.8-27b.toml).
inline constexpr ModelGeometry kQwen35_27B{
    .name = "qwen3.5-27b",
    .family = "qwen35",
    .gguf_architecture = "qwen35",
    .dense = {
        .hidden_size = 5120U,
        .intermediate_size = 17408U,
        .num_layers = 64U,
        .vocab_size = 248320U,
        .max_position_embeddings = 262144U,
        .ffn_activation = FfnActivation::swiglu,
        .tied_embeddings = false,
        .mtp_layers = 1U,
    },
    .attention = {
        .kind = AttentionKind::hybrid_gdn_full,
        .num_heads = 24U,
        .num_kv_heads = 4U,
        .head_dim = 256U,
        .full_attention_layers = 16U,
        .has_dsa = false,
        .dsa_topk = 0U,
        .dsa_index_heads = 0U,
        .dsa_index_head_dim = 0U,
        .dsa_fp8_kv_cache = false,
        .dsa_fp8_indexer = false,
    },
    .gdp = {},
    .gdn = {
        .enabled = true,
        .num_layers = 48U,
        .key_heads = 16U,
        .value_heads = 48U,
        .head_dim = 128U,
        .conv_kernel_size = 4U,
    },
    .moe = {},
    .residual = {
        .has_hyper_connections = false,
        .num_streams = 1U,
        .static_fp32_mix = false,
    },
};

inline constexpr std::array<ModelGeometry, 4> kBuiltinGeometries{
    kNano95B,
    kFlash422B,
    kDeepSeekV41,
    kQwen35_27B,
};

[[nodiscard]] constexpr std::span<const ModelGeometry> builtin_geometries() noexcept {
    return kBuiltinGeometries;
}

[[nodiscard]] constexpr const ModelGeometry* find_builtin_geometry(std::string_view key) noexcept {
    for (const auto& geom : kBuiltinGeometries) {
        if (geom.name == key) return &geom;
    }
    if (key == "nano-95b") return &kBuiltinGeometries[0];
    if (key == "flash-422b") return &kBuiltinGeometries[1];
    if (key == "ds4.1" || key == "ds41") return &kBuiltinGeometries[2];
    if (key == "qwen3.8-27b" || key == "qwen35-27b") return &kBuiltinGeometries[3];
    return nullptr;
}

}  // namespace strix::models::v2
