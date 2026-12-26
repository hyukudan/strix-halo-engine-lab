#pragma once

// Strongly typed configuration model and validator for zai-org/GLM-5.4
// (`model_type: "glm_loop"`, `architectures: ["GlmLoopForConditionalGeneration"]`).
//
// Pure CPU, header-only struct definitions; JSON parsing lives in
// `src/glm/glm_loop_config.cpp` using `strix::serve::Json`.

#include "strix/core/loop_plan.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace strix::glm::loop {

struct GlmLoopRopeConfig {
    std::string rope_type = "default";
    double rope_theta = 0.0;
    double partial_rotary_factor = 0.0;
    std::vector<std::uint32_t> mrope_section;
};

struct GlmLoopTextConfig {
    std::string model_type;
    std::string dtype;
    std::string hidden_act;
    bool attention_bias = false;
    double attention_dropout = 0.0;
    bool tie_word_embeddings = false;
    std::vector<std::uint32_t> eos_token_id;
    std::uint32_t pad_token_id = 0;
    std::uint32_t vocab_size = 0;
    std::uint32_t max_position_embeddings = 0;

    // Trunk dimensions
    std::uint32_t num_hidden_layers = 0;
    std::uint32_t hidden_size = 0;
    std::uint32_t intermediate_size = 0;
    std::uint32_t first_k_dense_replace = 0;
    std::uint32_t num_nextn_predict_layers = 0;
    double rms_norm_eps = 0.0;

    // Loop topology
    std::uint32_t loop_prelude_layers = 0;
    std::uint32_t loop_layers = 0;
    std::uint32_t loop_coda_layers = 0;
    std::uint32_t loop_cycles = 0;
    std::uint32_t loop_swa_window = 0;

    // MLA attention
    std::uint32_t num_attention_heads = 0;
    std::uint32_t num_key_value_heads = 0;
    std::uint32_t q_lora_rank = 0;
    std::uint32_t kv_lora_rank = 0;
    std::uint32_t qk_head_dim = 0;
    std::uint32_t qk_nope_head_dim = 0;
    std::uint32_t qk_rope_head_dim = 0;
    std::uint32_t v_head_dim = 0;

    // Indexer
    std::uint32_t index_n_heads = 0;
    std::uint32_t index_head_dim = 0;
    std::uint32_t index_topk = 0;
    bool indexer_rope_interleave = true;
    bool index_share_for_mtp_iteration = false;
    std::vector<std::string> indexer_types;

    // Per-layer schedules
    std::vector<std::string> layer_types;
    std::vector<std::string> mlp_layer_types;

    // MoE
    std::uint32_t moe_intermediate_size = 0;
    std::string moe_router_dtype;
    std::uint32_t n_group = 0;
    std::uint32_t topk_group = 0;
    std::uint32_t n_routed_experts = 0;
    std::uint32_t n_shared_experts = 0;
    std::uint32_t num_experts_per_tok = 0;
    bool norm_topk_prob = false;
    double routed_scaling_factor = 0.0;
    std::string scoring_func;
    std::string topk_method;

    // RoPE
    bool rope_interleave = true;
    GlmLoopRopeConfig rope;

    // Derived loop schedule helpers
    [[nodiscard]] std::uint32_t loop_start() const noexcept { return loop_prelude_layers; }
    [[nodiscard]] std::uint32_t loop_end() const noexcept { return loop_prelude_layers + loop_layers; }
    [[nodiscard]] std::uint64_t effective_layers() const noexcept {
        return std::uint64_t{loop_prelude_layers} +
               std::uint64_t{loop_layers} * std::uint64_t{loop_cycles} +
               std::uint64_t{loop_coda_layers};
    }
    [[nodiscard]] bool has_mtp() const noexcept { return num_nextn_predict_layers > 0; }
    [[nodiscard]] std::uint32_t mtp_layer_id() const noexcept {
        return has_mtp() ? num_hidden_layers : 0;
    }
    [[nodiscard]] strix::core::LoopPlan loop_plan(strix::core::LoopKv kv) const noexcept {
        return strix::core::LoopPlan{
            num_hidden_layers,
            loop_prelude_layers,
            loop_prelude_layers + loop_layers,
            loop_cycles,
            kv,
        };
    }
    [[nodiscard]] std::uint32_t count_indexer_type(std::string_view kind) const noexcept;
    [[nodiscard]] std::uint32_t count_mlp_layer_type(std::string_view kind) const noexcept;
};

struct GlmLoopVisionConfig {
    bool present = false;
    std::string model_type;
    std::string hidden_act;
    bool attention_bias = false;
    double attention_dropout = 0.0;
    std::uint32_t depth = 0;
    std::uint32_t hidden_size = 0;
    std::uint32_t intermediate_size = 0;
    std::uint32_t num_heads = 0;
    std::uint32_t image_size = 0;
    std::uint32_t in_channels = 0;
    std::uint32_t patch_size = 0;
    std::uint32_t temporal_patch_size = 0;
    std::uint32_t spatial_merge_size = 0;
    std::uint32_t out_hidden_size = 0;
    std::uint32_t projection_intermediate_size = 0;
    double rms_norm_eps = 0.0;
    double initializer_range = 0.0;
};

struct GlmLoopQuantConfig {
    bool present = false;
    std::string quant_method;
    std::string fmt;
    std::string scale_fmt;
    std::string activation_scheme;
    std::vector<std::uint32_t> weight_block_size;
    std::vector<std::string> modules_to_not_convert;
    [[nodiscard]] std::uint32_t modules_to_not_convert_count() const noexcept {
        return static_cast<std::uint32_t>(modules_to_not_convert.size());
    }
};

struct GlmLoopConfig {
    std::vector<std::string> architectures;
    std::string model_type;
    std::string transformers_version;
    bool tie_word_embeddings = false;
    std::vector<std::uint32_t> eos_token_id;

    // Multimodal special tokens
    std::uint32_t image_start_token_id = 0;
    std::uint32_t image_end_token_id = 0;
    std::uint32_t image_token_id = 0;
    std::uint32_t video_start_token_id = 0;
    std::uint32_t video_end_token_id = 0;
    std::uint32_t video_token_id = 0;

    GlmLoopTextConfig text;
    GlmLoopVisionConfig vision;
    GlmLoopQuantConfig quantization;
};

// Parse `config.json` text into a `GlmLoopConfig`.
// Throws `std::runtime_error` on malformed JSON or missing/mistyped required fields.
[[nodiscard]] GlmLoopConfig parse_glm_loop_config(std::string_view json_text);

// Validate cross-field invariants (loop ranges, layer schedules, MLA/RoPE/indexer/vision geometry).
// Returns an empty vector when valid, or a list of human-readable error strings otherwise.
[[nodiscard]] std::vector<std::string> validate_glm_loop_config(const GlmLoopConfig& cfg);

// Convenience: parse and validate in one step, throwing `std::runtime_error` with all errors on failure.
[[nodiscard]] GlmLoopConfig load_glm_loop_config(std::string_view json_text);

}  // namespace strix::glm::loop
