#pragma once
// NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (NemotronHForCausalLM, model_type = "nemotron_h"):
// Host geometry, hybrid_override_pattern parser, GGUF/config validation, and tensor plan.
// Home: host shared (family layer). Backends consume this without duplicating geometry literals.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "strix/gguf_reader.hpp"
#include "strix/model/bind.hpp"
#include "strix/model_data/nemotron_labs_cascade_3_30b_a3b.hpp"

namespace strix::nemotron_cascade3 {

namespace toml = strix::model_data::nemotron_labs_cascade_3_30b_a3b;

inline constexpr const char* kFamilyName = "nemotron_cascade3";
inline constexpr const char* kHfModelType = "nemotron_h";
inline constexpr const char* kGgufArchitecture = "nemotron_h_moe";

// Layer mixer kind parsed from hybrid_override_pattern:
//   'M' -> Mamba-2 SSM layer
//   'E' -> Unary ReLU^2 MoE layer (128 routed top-6 + 1 shared expert)
//   '*' -> NoPE GQA Attention layer (32Q / 2KV, head_dim = 128)
enum class LayerKind : std::uint8_t { mamba2, moe, attention };

struct PatternSummary {
    std::vector<LayerKind> kinds;
    std::vector<std::uint32_t> mamba_layers;
    std::vector<std::uint32_t> moe_layers;
    std::vector<std::uint32_t> attention_layers;

    [[nodiscard]] std::uint32_t mamba_count() const noexcept {
        return static_cast<std::uint32_t>(mamba_layers.size());
    }
    [[nodiscard]] std::uint32_t moe_count() const noexcept {
        return static_cast<std::uint32_t>(moe_layers.size());
    }
    [[nodiscard]] std::uint32_t attention_count() const noexcept {
        return static_cast<std::uint32_t>(attention_layers.size());
    }
    [[nodiscard]] std::uint32_t layer_count() const noexcept {
        return static_cast<std::uint32_t>(kinds.size());
    }
};

// Parses a hybrid_override_pattern string consisting strictly of 'M', 'E', and '*'.
// Throws std::invalid_argument on empty pattern, unknown character, or length != expected_layers (when non-zero).
[[nodiscard]] PatternSummary parse_hybrid_pattern(std::string_view pattern, std::uint32_t expected_layers = 0);

struct Config {
    // Backbone geometry (bound to models/nemotron-labs-cascade-3-30b-a3b.toml)
    std::uint32_t layers = model::narrow<std::uint32_t>(toml::dims::layers);
    std::uint32_t hidden = model::narrow<std::uint32_t>(toml::dims::hidden);
    std::uint32_t vocab = model::narrow<std::uint32_t>(toml::dims::vocab);
    std::uint32_t context = model::narrow<std::uint32_t>(toml::dims::context);
    float rms_eps = model::nearest_float(toml::arithmetic::rms_eps);
    bool tie_word_embeddings = toml::dims::tie_word_embeddings;
    bool residual_in_fp32 = toml::arithmetic::residual_in_fp32;
    bool rescale_prenorm_residual = toml::arithmetic::rescale_prenorm_residual;
    std::string hybrid_override_pattern{toml::graph::hybrid_override_pattern};

    // Mamba-2 SSM geometry
    std::uint32_t mamba_num_heads = model::narrow<std::uint32_t>(toml::mamba2::num_heads);
    std::uint32_t mamba_head_dim = model::narrow<std::uint32_t>(toml::mamba2::head_dim);
    std::uint32_t ssm_state_size = model::narrow<std::uint32_t>(toml::mamba2::ssm_state_size);
    std::uint32_t n_groups = model::narrow<std::uint32_t>(toml::mamba2::n_groups);
    std::uint32_t conv_kernel = model::narrow<std::uint32_t>(toml::mamba2::conv_kernel);
    bool conv_bias = toml::mamba2::conv_bias;
    bool mamba_proj_bias = toml::mamba2::proj_bias;
    bool norm_before_gate = toml::mamba2::norm_before_gate;
    std::uint32_t chunk_size = model::narrow<std::uint32_t>(toml::mamba2::chunk_size);
    float time_step_min = model::nearest_float(toml::mamba2::time_step_min);
    float time_step_max = model::nearest_float(toml::mamba2::time_step_max);
    float time_step_floor = model::nearest_float(toml::mamba2::time_step_floor);
    bool mamba_ssm_cache_f32 = (toml::mamba2::ssm_cache_dtype == "float32");

    // Unary ReLU^2 MoE geometry
    std::uint32_t n_routed_experts = model::narrow<std::uint32_t>(toml::moe::n_routed_experts);
    std::uint32_t num_experts_per_tok = model::narrow<std::uint32_t>(toml::moe::num_experts_per_tok);
    std::uint32_t n_shared_experts = model::narrow<std::uint32_t>(toml::moe::n_shared_experts);
    std::uint32_t moe_intermediate_size = model::narrow<std::uint32_t>(toml::moe::moe_intermediate_size);
    std::uint32_t shared_intermediate_size = model::narrow<std::uint32_t>(toml::moe::shared_intermediate_size);
    std::uint32_t n_group = model::narrow<std::uint32_t>(toml::moe::n_group);
    std::uint32_t topk_group = model::narrow<std::uint32_t>(toml::moe::topk_group);
    bool norm_topk_prob = toml::moe::norm_topk_prob;
    float routed_scaling_factor = model::nearest_float(toml::moe::routed_scaling_factor);

    // NoPE GQA Attention geometry
    std::uint32_t num_attention_heads = model::narrow<std::uint32_t>(toml::attention::heads);
    std::uint32_t num_key_value_heads = model::narrow<std::uint32_t>(toml::attention::kv_heads);
    std::uint32_t head_dim = model::narrow<std::uint32_t>(toml::attention::head_dim);
    std::uint32_t rotary_dim = model::narrow<std::uint32_t>(toml::attention::rope_dim);
    bool attention_bias = toml::attention::bias;
    bool qk_norm = toml::attention::qk_norm;
    bool attention_output_gate = (toml::attention::output_gate != "none");

    // Derived Mamba-2 widths
    [[nodiscard]] std::uint32_t mamba_d_inner() const noexcept { return mamba_num_heads * mamba_head_dim; }
    [[nodiscard]] std::uint32_t mamba_group_size() const noexcept {
        return n_groups ? mamba_d_inner() / n_groups : 0U;
    }
    [[nodiscard]] std::uint32_t mamba_heads_per_group() const noexcept {
        return n_groups ? mamba_num_heads / n_groups : 0U;
    }
    [[nodiscard]] std::uint32_t mamba_conv_channels() const noexcept {
        return mamba_d_inner() + 2U * n_groups * ssm_state_size;
    }
    [[nodiscard]] std::uint32_t mamba_in_proj_width() const noexcept {
        return mamba_d_inner() + mamba_conv_channels() + mamba_num_heads;
    }
    [[nodiscard]] std::uint64_t mamba_ssm_state_elements() const noexcept {
        return static_cast<std::uint64_t>(mamba_num_heads) * mamba_head_dim * ssm_state_size;
    }
    [[nodiscard]] std::uint64_t mamba_ssm_state_bytes() const noexcept {
        return mamba_ssm_state_elements() * (mamba_ssm_cache_f32 ? 4ULL : 2ULL);
    }
    [[nodiscard]] std::uint64_t mamba_conv_state_elements() const noexcept {
        return static_cast<std::uint64_t>(mamba_conv_channels()) * conv_kernel;
    }
    [[nodiscard]] std::uint64_t mamba_conv_state_bytes() const noexcept {
        return mamba_conv_state_elements() * sizeof(float);
    }
    // Replay input per token for Mamba-2 SSM state transition: (x[d_inner], B[n_groups * ssm_state_size], dt[mamba_num_heads]) in FP32.
    [[nodiscard]] std::uint32_t mamba_ssm_replay_input_floats() const noexcept {
        return mamba_d_inner() + n_groups * ssm_state_size + mamba_num_heads;
    }
    [[nodiscard]] std::uint32_t mamba_ssm_replay_input_bytes() const noexcept {
        return mamba_ssm_replay_input_floats() * static_cast<std::uint32_t>(sizeof(float));
    }
    // Replay input per token for causal conv1d ring: pre-conv xBC[conv_channels] in FP32.
    [[nodiscard]] std::uint32_t mamba_conv_replay_input_bytes() const noexcept {
        return mamba_conv_channels() * static_cast<std::uint32_t>(sizeof(float));
    }

    // Derived Attention widths
    [[nodiscard]] std::uint32_t attn_q_width() const noexcept { return num_attention_heads * head_dim; }
    [[nodiscard]] std::uint32_t attn_kv_width() const noexcept { return num_key_value_heads * head_dim; }
    [[nodiscard]] std::uint32_t attn_gqa_group() const noexcept {
        return num_key_value_heads ? num_attention_heads / num_key_value_heads : 0U;
    }

    // Layer kind lookup via hybrid_override_pattern.
    [[nodiscard]] LayerKind kind(std::uint32_t layer) const;
    [[nodiscard]] PatternSummary pattern() const { return parse_hybrid_pattern(hybrid_override_pattern, layers); }
};

// Validates all structural invariants of a Config (throws std::invalid_argument on mismatch).
void validate_config(const Config& config);

// Reads and validates nemotron_h / nemotron_h_moe metadata from a GGUF file.
[[nodiscard]] Config config_from_gguf(const gguf::FileInfo& info);

// Full family admission, used before any device or host weight allocation.
[[nodiscard]] Config validate(const gguf::FileInfo& info, std::uint32_t max_positions = 0);
void validate_backend(const Config& config, std::uint32_t max_positions);

// One required GGUF-canonical tensor. dimensions are in GGUF order: dimensions[0] is the contiguous (input) axis.
struct TensorSpec {
    std::string name;
    std::vector<std::uint64_t> dimensions;
    bool matrix = false;
};

[[nodiscard]] std::vector<TensorSpec> expected_tensors(const Config& config);
[[nodiscard]] std::vector<std::string> required_tensor_names(const Config& config);

// Registers the nemotron_cascade3 family ("nemotron_h", "nemotron_h_moe") with the global family registry (idempotent).
void register_family();

}  // namespace strix::nemotron_cascade3
