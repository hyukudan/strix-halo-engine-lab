#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

// Phase-2 declarative ModelDescriptor v2 and common-core optimization wiring contract.
//
// Design rule:
//   - Onboarding a new model (e.g. a Kimi-3.2-Flash-style MoE) is data + registry only.
//   - Capability resolution (resolve_common_caps) is 100% pure constexpr and inspects
//     ONLY model geometry, activation/residual semantics, quantization format, and target
//     backend — NEVER model name, family, or GGUF architecture string.
//   - Every refusal carries an explicit reason string and fails closed on invalid shapes.
//
// Common optimizations wired automatically:
//   1. iu4a4_dense      - RDNA IU4xIU4 rotated W4A4 dense prefill GEMM (src/core/iu4a4_dense.hpp)
//   2. moe_regw_pf      - HIP RDNA wave32 MXFP4 B17 var16 register-weight MoE prefill (hip/core/moe_regw_pf.cuh)
//   3. dsa_selected_pf  - HIP gfx1151 FP8-KV DSA MQA selected-key WMMA prefill (hip/core/dsa_selected_pf.cuh)
//   4. gdp6             - Fused 6-projection GDP linear attention / conv-L2 epilogue (core/iu4_gdp6.cuh, hip/core/gdp6_conv_l2_epilogue.cuh)
//   5. screen_head_rot  - Hadamard rotated sign-sketch screened LM head (core/screen_head_rot.hpp)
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
    iu4_g64_soa,  // Signed 4-bit group-64 SoA (codes plane + FP16 scale plane)
    mxfp4_b17,    // MXFP4 block-32 B17 (1B E8M0 exponent + 16B split-half nibbles)
    nvfp4,
    int4_g128,
};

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

    // Packed Q, K[H], V[H] head stride in elements (for qk=128, v=64, H=3: 704 * n_qk_heads).
    [[nodiscard]] constexpr std::uint32_t packed_head_stride() const noexcept {
        if (!enabled) return 0U;
        const std::uint32_t per_head = qk_head_dim * (1U + num_householder) + v_head_dim * num_householder;
        return n_qk_heads * per_head;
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

struct QuantSpec {
    QuantFormat dense_weights = QuantFormat::bf16;
    QuantFormat expert_weights = QuantFormat::none;
    QuantFormat lm_head = QuantFormat::bf16;
    QuantFormat kv_cache = QuantFormat::bf16;

    constexpr bool operator==(const QuantSpec&) const noexcept = default;
};

struct ModelDescriptor {
    std::string_view name{};
    std::string_view family{};
    std::string_view gguf_architecture{};
    DenseGeometry dense{};
    AttentionGeometry attention{};
    GdpGeometry gdp{};
    GdnGeometry gdn{};
    MoeGeometry moe{};
    ResidualGeometry residual{};
    QuantSpec quant{};

    constexpr bool operator==(const ModelDescriptor&) const noexcept = default;
};

// Empty refusal means eligible / valid.
struct Eligibility {
    std::string_view refusal{};

    [[nodiscard]] constexpr explicit operator bool() const noexcept { return refusal.empty(); }
    [[nodiscard]] constexpr bool ok() const noexcept { return refusal.empty(); }

    constexpr bool operator==(const Eligibility&) const noexcept = default;
};

[[nodiscard]] constexpr Eligibility validate_descriptor(const ModelDescriptor& desc) noexcept {
    if (desc.name.empty()) return {"descriptor name must be non-empty"};
    if (desc.dense.hidden_size == 0U || desc.dense.num_layers == 0U || desc.dense.vocab_size == 0U)
        return {"dense geometry requires positive hidden_size, num_layers and vocab_size"};
    if (desc.dense.intermediate_size == 0U)
        return {"dense geometry requires positive intermediate_size"};
    if (desc.dense.ffn_activation == FfnActivation::unknown)
        return {"dense geometry requires a known ffn_activation"};
    if (desc.attention.kind == AttentionKind::none)
        return {"attention geometry requires a known kind"};
    if (desc.attention.num_heads == 0U || desc.attention.num_kv_heads == 0U || desc.attention.head_dim == 0U)
        return {"attention geometry requires positive num_heads, num_kv_heads and head_dim"};
    if (desc.attention.num_heads % desc.attention.num_kv_heads != 0U)
        return {"attention num_heads must be divisible by num_kv_heads"};
    if (desc.attention.has_dsa) {
        if (desc.attention.dsa_topk == 0U || desc.attention.dsa_index_heads == 0U ||
            desc.attention.dsa_index_head_dim == 0U)
            return {"DSA geometry requires positive topk, index_heads and index_head_dim"};
    }
    if (desc.gdp.enabled) {
        if (desc.gdp.num_layers == 0U || desc.gdp.n_qk_heads == 0U || desc.gdp.n_v_heads == 0U ||
            desc.gdp.qk_head_dim == 0U || desc.gdp.v_head_dim == 0U ||
            desc.gdp.conv_kernel_size == 0U || desc.gdp.num_householder == 0U)
            return {"GDP geometry requires positive layers, heads, head dims, conv kernel and householder count"};
    }
    if (desc.gdn.enabled) {
        if (desc.gdn.num_layers == 0U || desc.gdn.key_heads == 0U || desc.gdn.value_heads == 0U ||
            desc.gdn.head_dim == 0U || desc.gdn.conv_kernel_size == 0U)
            return {"GDN geometry requires positive layers, heads, head_dim and conv kernel"};
    }
    if (desc.moe.enabled) {
        if (desc.moe.moe_layers == 0U || desc.moe.num_experts == 0U || desc.moe.top_k == 0U ||
            desc.moe.top_k > desc.moe.num_experts || desc.moe.expert_hidden_dim == 0U)
            return {"MoE geometry requires positive moe_layers, num_experts, valid top_k and expert_hidden_dim"};
    }
    if (desc.residual.has_hyper_connections) {
        if (desc.residual.num_streams <= 1U)
            return {"hyper-connections require num_streams > 1"};
    } else if (desc.residual.num_streams == 0U) {
        return {"residual geometry requires num_streams >= 1"};
    }
    return {};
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
    Backend backend = Backend::cpu;

    // The 8 primary Phase-2 common-core optimizations.
    Eligibility iu4a4_dense{"not resolved"};
    Eligibility moe_regw_pf{"not resolved"};
    Eligibility dsa_selected_pf{"not resolved"};
    Eligibility gdp6{"not resolved"};
    Eligibility screen_head_rot{"not resolved"};
    Eligibility w2_pair_packed{"not resolved"};
    Eligibility hc_row_reduce{"not resolved"};
    Eligibility route_combine_512{"not resolved"};

    // Derived sub-capabilities and resolved kernel parameters.
    Eligibility route_top10_512{"not resolved"};
    Eligibility hc_deferred_rms{"not resolved"};
    std::uint32_t screen_head_rot_prefix_bits = 0;
    std::uint32_t w2_pair_width = 0;
    std::uint32_t w2_pair_mid = 0;
    std::uint32_t gdp6_packed_stride = 0;

    [[nodiscard]] constexpr std::uint32_t mask() const noexcept {
        std::uint32_t bits = 0U;
        if (iu4a4_dense)       bits |= static_cast<std::uint32_t>(CommonCapBit::iu4a4_dense);
        if (moe_regw_pf)       bits |= static_cast<std::uint32_t>(CommonCapBit::moe_regw_pf);
        if (dsa_selected_pf)   bits |= static_cast<std::uint32_t>(CommonCapBit::dsa_selected_pf);
        if (gdp6)              bits |= static_cast<std::uint32_t>(CommonCapBit::gdp6);
        if (screen_head_rot)   bits |= static_cast<std::uint32_t>(CommonCapBit::screen_head_rot);
        if (w2_pair_packed)    bits |= static_cast<std::uint32_t>(CommonCapBit::w2_pair_packed);
        if (hc_row_reduce)     bits |= static_cast<std::uint32_t>(CommonCapBit::hc_row_reduce);
        if (route_combine_512) bits |= static_cast<std::uint32_t>(CommonCapBit::route_combine_512);
        return bits;
    }

    [[nodiscard]] constexpr unsigned enabled_count() const noexcept {
        return static_cast<unsigned>(bool(iu4a4_dense)) +
               static_cast<unsigned>(bool(moe_regw_pf)) +
               static_cast<unsigned>(bool(dsa_selected_pf)) +
               static_cast<unsigned>(bool(gdp6)) +
               static_cast<unsigned>(bool(screen_head_rot)) +
               static_cast<unsigned>(bool(w2_pair_packed)) +
               static_cast<unsigned>(bool(hc_row_reduce)) +
               static_cast<unsigned>(bool(route_combine_512));
    }

    constexpr bool operator==(const CommonCaps&) const noexcept = default;
};

namespace detail {

inline constexpr std::uint32_t kIu4A4Block = 128U;
inline constexpr std::uint32_t kIu4A4MaxInputs = 131072U;
inline constexpr std::uint32_t kRotTile = 256U;
inline constexpr std::uint32_t kRotPartials = 8192U;  // limit (65536) / waves (8)
inline constexpr std::uint32_t kMaxGridY = 65535U;

[[nodiscard]] constexpr std::uint32_t default_rot_prefix_bits(std::uint32_t width) noexcept {
    if (width < 64U || (width % 32U) != 0U) return 0U;
    const std::uint32_t two_thirds = ((width * 2U) / 3U) & ~31U;
    if (two_thirds == 0U) return 32U;
    return two_thirds >= width ? width - 32U : two_thirds;
}

[[nodiscard]] constexpr Eligibility resolve_iu4a4_dense(const ModelDescriptor& d, Backend backend) noexcept {
    if (!supports_iu4_wmma(backend))
        return {"iu4a4_dense requires RDNA IU4 WMMA backend (rdna3/gfx1151/rdna4)"};
    if (d.quant.dense_weights != QuantFormat::iu4_g64_soa)
        return {"iu4a4_dense requires IU4_G64_SOA dense weights"};
    if (d.dense.hidden_size % kIu4A4Block != 0U || d.dense.hidden_size > kIu4A4MaxInputs)
        return {"iu4a4_dense requires hidden_size divisible by 128 and <= 131072"};
    if (d.dense.intermediate_size % 16U != 0U || d.dense.intermediate_size > kIu4A4MaxInputs)
        return {"iu4a4_dense requires intermediate_size divisible by 16 and <= 131072"};
    return {};
}

[[nodiscard]] constexpr Eligibility resolve_moe_regw_pf(const ModelDescriptor& d, Backend backend) noexcept {
    if (!d.moe.enabled)
        return {"moe_regw_pf requires an MoE model"};
    if (!is_rdna_wave32(backend))
        return {"moe_regw_pf requires HIP RDNA wave32 backend"};
    if (d.quant.expert_weights != QuantFormat::mxfp4_b17)
        return {"moe_regw_pf requires MXFP4 B17 expert weights"};
    if (d.moe.num_experts > kMaxGridY)
        return {"moe_regw_pf requires num_experts <= 65535"};
    const std::uint32_t w2_out = d.moe.w2_output_width(d.dense.hidden_size);
    if (d.moe.expert_hidden_dim % 256U != 0U || w2_out % 256U != 0U)
        return {"moe_regw_pf requires expert_hidden_dim and W2 output width divisible by 256"};
    return {};
}

[[nodiscard]] constexpr Eligibility resolve_dsa_selected_pf(const ModelDescriptor& d, Backend backend) noexcept {
    if (!d.attention.has_dsa)
        return {"dsa_selected_pf requires DSA sparse attention"};
    if (backend != Backend::hip_gfx1151)
        return {"dsa_selected_pf requires HIP gfx1151 wave32 target"};
    if (!d.attention.dsa_fp8_kv_cache)
        return {"dsa_selected_pf requires FP8 E4M3 KV cache"};
    if (d.attention.num_kv_heads != 1U)
        return {"dsa_selected_pf requires MQA (num_kv_heads == 1)"};
    if (d.attention.head_dim != 256U)
        return {"dsa_selected_pf requires head_dim == 256"};
    if (d.attention.num_heads % 16U != 0U)
        return {"dsa_selected_pf requires num_heads divisible by 16"};
    return {};
}

[[nodiscard]] constexpr Eligibility resolve_gdp6(const ModelDescriptor& d, Backend backend) noexcept {
    if (!d.gdp.enabled)
        return {"gdp6 requires GDP linear attention layers"};
    if (!is_rdna_wave32(backend) && !is_cuda(backend))
        return {"gdp6 requires HIP RDNA wave32 or CUDA backend"};
    if (is_cuda(backend) && d.quant.dense_weights != QuantFormat::iu4_g64_soa)
        return {"CUDA gdp6 fused projection requires IU4_G64_SOA dense weights"};
    if (d.dense.hidden_size % 64U != 0U)
        return {"gdp6 requires hidden_size divisible by 64"};
    if (d.gdp.n_qk_heads != d.gdp.n_v_heads)
        return {"gdp6 requires n_qk_heads == n_v_heads"};
    if (d.gdp.qk_head_dim != 128U || d.gdp.v_head_dim != 64U)
        return {"gdp6 requires qk_head_dim == 128 and v_head_dim == 64"};
    if (d.gdp.num_householder != 3U || d.gdp.conv_kernel_size != 4U)
        return {"gdp6 requires 3 Householder reflections and conv_kernel_size == 4"};
    if (d.gdp.packed_head_stride() == 0U || d.gdp.packed_head_stride() % 704U != 0U)
        return {"gdp6 requires packed head stride divisible by 704"};
    return {};
}

[[nodiscard]] constexpr Eligibility resolve_screen_head_rot(const ModelDescriptor& d, Backend backend) noexcept {
    if (!is_rdna_wave32(backend) && !is_cuda(backend))
        return {"screen_head_rot requires HIP RDNA wave32 or CUDA backend"};
    if (d.quant.lm_head != QuantFormat::iu4_g64_soa)
        return {"screen_head_rot requires IU4_G64_SOA lm_head weights"};
    const std::uint32_t width = d.dense.hidden_size;
    const std::uint32_t rows = d.dense.vocab_size;
    if (width < 64U || width % 64U != 0U)
        return {"screen_head_rot requires hidden_size >= 64 and divisible by 64"};
    const std::uint32_t words = width / 32U;
    if (words > kRotTile)
        return {"screen_head_rot requires hidden_size <= 8192 (words <= 256)"};
    if (rows > 0xffffffffU / words)
        return {"screen_head_rot sign table exceeds 32-bit word index"};
    const std::uint32_t probes = (rows + 1023U) / 1024U;
    if (probes > kRotPartials)
        return {"screen_head_rot probe count exceeds partial reduction slots"};
    return {};
}

[[nodiscard]] constexpr Eligibility resolve_w2_pair_packed(const ModelDescriptor& d, Backend backend) noexcept {
    if (!d.moe.enabled)
        return {"w2_pair_packed requires an MoE model"};
    if (!is_sparse_relu_activation(d.dense.ffn_activation))
        return {"w2_pair_packed requires sparse ReLU/squared_relu activation (SwiGLU/GeGLU rejected)"};
    if (d.quant.expert_weights != QuantFormat::mxfp4_b17)
        return {"w2_pair_packed requires MXFP4 B17 expert weights"};
    if (!is_rdna_wave32(backend) && !is_cuda(backend))
        return {"w2_pair_packed requires HIP RDNA wave32 or CUDA backend"};
    if (d.moe.top_k > kMaxGridY)
        return {"w2_pair_packed requires top_k <= 65535"};
    const std::uint32_t mid = d.moe.expert_hidden_dim;
    const std::uint32_t width = d.moe.w2_output_width(d.dense.hidden_size);
    if (mid % 32U != 0U || (mid > 4096U && mid != 7168U))
        return {"w2_pair_packed requires expert_hidden_dim % 32 == 0 and (<= 4096 or == 7168)"};
    if (width % 128U != 0U)
        return {"w2_pair_packed requires W2 output width divisible by 128"};
    return {};
}

[[nodiscard]] constexpr Eligibility resolve_hc_row_reduce(const ModelDescriptor& d, Backend backend) noexcept {
    if (!d.residual.has_hyper_connections || d.residual.num_streams <= 1U)
        return {"hc_row_reduce requires hyper-connection multi-stream residuals"};
    if (!is_rdna_wave32(backend))
        return {"hc_row_reduce requires HIP RDNA wave32 backend"};
    if (d.dense.hidden_size % 256U != 0U)
        return {"hc_row_reduce requires hidden_size divisible by 256"};
    return {};
}

[[nodiscard]] constexpr Eligibility resolve_hc_deferred_rms(const ModelDescriptor& d, Backend backend) noexcept {
    if (const auto base = resolve_hc_row_reduce(d, backend); !base)
        return base;
    if (!d.residual.static_fp32_mix)
        return {"hc_deferred_rms requires static FP32 hyper-connection mix weights"};
    if (d.dense.hidden_size % 1024U != 0U)
        return {"hc_deferred_rms requires hidden_size divisible by 1024"};
    return {};
}

[[nodiscard]] constexpr Eligibility resolve_route_top10_512(const ModelDescriptor& d, Backend backend) noexcept {
    if (!d.moe.enabled)
        return {"route_combine_512 requires an MoE model"};
    if (!is_rdna_wave32(backend))
        return {"route_combine_512 requires HIP RDNA wave32 backend"};
    if (d.moe.num_experts != 512U || d.moe.top_k != 10U)
        return {"route_combine_512 requires exactly 512 experts and top_k == 10"};
    if (d.moe.router_scoring != RouterScoring::normalized_sigmoid)
        return {"route_combine_512 requires normalized_sigmoid router scoring"};
    if (!d.moe.has_load_balancing_bias)
        return {"route_combine_512 requires router load-balancing bias"};
    return {};
}

[[nodiscard]] constexpr Eligibility resolve_route_combine_512(const ModelDescriptor& d, Backend backend) noexcept {
    if (const auto router = resolve_route_top10_512(d, backend); !router)
        return router;
    if (d.moe.w2_output_width(d.dense.hidden_size) != 768U)
        return {"route_combine_512 combine768 requires MoE W2 output width == 768"};
    return {};
}

}  // namespace detail

// Pure declarative capability resolver: maps (ModelDescriptor, Backend) -> CommonCaps.
// Fails closed if the descriptor or backend is invalid.
[[nodiscard]] constexpr CommonCaps resolve_common_caps(const ModelDescriptor& desc, Backend backend) noexcept {
    CommonCaps caps{};
    caps.backend = backend;

    const auto fail_all = [backend](std::string_view reason) noexcept {
        CommonCaps c{};
        c.backend = backend;
        const Eligibility e{reason};
        c.iu4a4_dense = e;
        c.moe_regw_pf = e;
        c.dsa_selected_pf = e;
        c.gdp6 = e;
        c.screen_head_rot = e;
        c.w2_pair_packed = e;
        c.hc_row_reduce = e;
        c.route_combine_512 = e;
        c.route_top10_512 = e;
        c.hc_deferred_rms = e;
        return c;
    };

    if (!is_known_backend(backend)) return fail_all("unknown target backend");
    if (const auto valid = validate_descriptor(desc); !valid) return fail_all(valid.refusal);

    caps.iu4a4_dense       = detail::resolve_iu4a4_dense(desc, backend);
    caps.moe_regw_pf       = detail::resolve_moe_regw_pf(desc, backend);
    caps.dsa_selected_pf   = detail::resolve_dsa_selected_pf(desc, backend);
    caps.gdp6              = detail::resolve_gdp6(desc, backend);
    caps.screen_head_rot   = detail::resolve_screen_head_rot(desc, backend);
    caps.w2_pair_packed    = detail::resolve_w2_pair_packed(desc, backend);
    caps.hc_row_reduce     = detail::resolve_hc_row_reduce(desc, backend);
    caps.route_combine_512 = detail::resolve_route_combine_512(desc, backend);
    caps.route_top10_512   = detail::resolve_route_top10_512(desc, backend);
    caps.hc_deferred_rms   = detail::resolve_hc_deferred_rms(desc, backend);

    if (caps.screen_head_rot) {
        caps.screen_head_rot_prefix_bits = detail::default_rot_prefix_bits(desc.dense.hidden_size);
    }
    if (caps.w2_pair_packed) {
        caps.w2_pair_width = desc.moe.w2_output_width(desc.dense.hidden_size);
        caps.w2_pair_mid = desc.moe.expert_hidden_dim;
    }
    if (caps.gdp6) {
        caps.gdp6_packed_stride = desc.gdp.packed_head_stride();
    }
    return caps;
}

[[nodiscard]] constexpr ModelDescriptor with_quant(ModelDescriptor desc, QuantSpec quant) noexcept {
    desc.quant = quant;
    return desc;
}

// ---------------------------------------------------------------------------
// Built-in declarative ModelDescriptor v2 registry entries
// ---------------------------------------------------------------------------

// NemoChonk-Nano-95B (models/nemochonk_nano_95b.toml; active IU4 dense/head + MXFP4 B17 experts).
inline constexpr ModelDescriptor kNano95B{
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
    },
    .residual = {
        .has_hyper_connections = true,
        .num_streams = 3U,
        .static_fp32_mix = true,
    },
    .quant = {
        .dense_weights = QuantFormat::iu4_g64_soa,
        .expert_weights = QuantFormat::mxfp4_b17,
        .lm_head = QuantFormat::iu4_g64_soa,
        .kv_cache = QuantFormat::fp8_e4m3,
    },
};

// NemoChonk-Flash-422B (models/nemochonk_flash_422b.toml; active IU4 dense/head + MXFP4 B17 experts).
inline constexpr ModelDescriptor kFlash422B{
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
    },
    .residual = {
        .has_hyper_connections = true,
        .num_streams = 3U,
        .static_fp32_mix = true,
    },
    .quant = {
        .dense_weights = QuantFormat::iu4_g64_soa,
        .expert_weights = QuantFormat::mxfp4_b17,
        .lm_head = QuantFormat::iu4_g64_soa,
        .kv_cache = QuantFormat::fp8_e4m3,
    },
};

// DeepSeek-V4.1-Flash (models/deepseek-v4.1-flash.toml; SwiGLU MoE, Q8_0 dense/head, IQ2_XXS experts).
inline constexpr ModelDescriptor kDeepSeekV41{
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
    .quant = {
        .dense_weights = QuantFormat::q8_0,
        .expert_weights = QuantFormat::iq2_xxs,
        .lm_head = QuantFormat::q8_0,
        .kv_cache = QuantFormat::fp8_e4m3,
    },
};

// Qwen3.5-27B / Qwen3.8-27B dense hybrid GDN + gated full attention (models/qwen3.8-27b.toml).
inline constexpr ModelDescriptor kQwen35_27B{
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
    .quant = {
        .dense_weights = QuantFormat::iu4_g64_soa,
        .expert_weights = QuantFormat::none,
        .lm_head = QuantFormat::q8_0,
        .kv_cache = QuantFormat::bf16,
    },
};

// Kimi-3.2-Flash-style MoE test fixture: pure data + registry onboarding example.
// SwiGLU MoE (384 experts, top-8, MXFP4 B17) + IU4 dense/head + FP8-KV DSA MQA.
// Automatically opts into iu4a4_dense, moe_regw_pf, dsa_selected_pf, and screen_head_rot
// while cleanly rejecting gdp6, w2_pair_packed (SwiGLU!), hc_row_reduce, and route_combine_512.
inline constexpr ModelDescriptor kKimi32FlashFixture{
    .name = "kimi-3.2-flash-fixture",
    .family = "kimi_fixture",
    .gguf_architecture = "kimi32",
    .dense = {
        .hidden_size = 4096U,
        .intermediate_size = 12288U,
        .num_layers = 61U,
        .vocab_size = 163840U,
        .max_position_embeddings = 262144U,
        .ffn_activation = FfnActivation::swiglu,
        .tied_embeddings = false,
        .mtp_layers = 1U,
    },
    .attention = {
        .kind = AttentionKind::dsa,
        .num_heads = 32U,
        .num_kv_heads = 1U,
        .head_dim = 256U,
        .full_attention_layers = 61U,
        .has_dsa = true,
        .dsa_topk = 2048U,
        .dsa_index_heads = 8U,
        .dsa_index_head_dim = 128U,
        .dsa_fp8_kv_cache = true,
        .dsa_fp8_indexer = true,
    },
    .gdp = {},
    .gdn = {},
    .moe = {
        .enabled = true,
        .moe_layers = 60U,
        .num_experts = 384U,
        .top_k = 8U,
        .expert_hidden_dim = 2048U,
        .expert_latent_dim = 0U,
        .num_shared_experts = 1U,
        .shortcut_moe = false,
        .has_load_balancing_bias = true,
        .router_scoring = RouterScoring::normalized_sigmoid,
    },
    .residual = {
        .has_hyper_connections = false,
        .num_streams = 1U,
        .static_fp32_mix = false,
    },
    .quant = {
        .dense_weights = QuantFormat::iu4_g64_soa,
        .expert_weights = QuantFormat::mxfp4_b17,
        .lm_head = QuantFormat::iu4_g64_soa,
        .kv_cache = QuantFormat::fp8_e4m3,
    },
};

inline constexpr std::array<ModelDescriptor, 5> kBuiltinDescriptors{
    kNano95B,
    kFlash422B,
    kDeepSeekV41,
    kQwen35_27B,
    kKimi32FlashFixture,
};

[[nodiscard]] constexpr std::span<const ModelDescriptor> builtin_descriptors() noexcept {
    return kBuiltinDescriptors;
}

[[nodiscard]] constexpr const ModelDescriptor* find_builtin_descriptor(std::string_view key) noexcept {
    for (const auto& desc : kBuiltinDescriptors) {
        if (desc.name == key) return &desc;
    }
    if (key == "nano-95b") return &kBuiltinDescriptors[0];
    if (key == "flash-422b") return &kBuiltinDescriptors[1];
    if (key == "ds4.1" || key == "ds41") return &kBuiltinDescriptors[2];
    if (key == "qwen3.8-27b" || key == "qwen35-27b") return &kBuiltinDescriptors[3];
    if (key == "kimi-3.2-flash") return &kBuiltinDescriptors[4];
    return nullptr;
}

}  // namespace strix::models::v2
