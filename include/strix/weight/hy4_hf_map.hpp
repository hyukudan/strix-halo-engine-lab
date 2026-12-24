#pragma once
// Hy4-flash / Hy4.1-flash HuggingFace safetensors -> canonical Strix (blk.*) tensor naming map.
//
// Supports both BF16 checkpoints and official compressed-tensors mixed-precision checkpoints
// (e.g. tencent/Hy4.1-flash-INT4):
//   - FP8 128x128 block-quantized attention linears (layers 1..41 linear_gate, o_proj, q_b_proj; layer 0 BF16)
//   - INT4 group-128 symmetric MoE experts in BOTH:
//       * fused rank-3 banks: model.layers.{L}.mlp.experts.gate_up_proj_packed [E, 2*inter, latent/8] + _scale
//                             model.layers.{L}.mlp.experts.down_proj_packed    [E, latent, inter/8]   + _scale
//       * per-expert rank-2:  model.layers.{L}.mlp.experts.{e}.{gate,up,down}_proj.weight_packed + .weight_scale + .weight_shape
//   - Hybrid attention (DSA 32 heads vs SWA 64 heads), compressed indexer, iHC hyper-connections,
//     Engram multi-head embeddings (0-based layers 1, 11, 21, 31 from 1-based config.json engram_layer_ids [2,12,22,32]),
//     and recognition of companion vision (vit.*) and DFly2 (model.dfly_layers.*) tensors.
#include "strix/weight/admission.hpp"
#include "strix/weight/compressed_tensors.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace strix::weight::hy4_hf {

struct Hy4HfModelConfig {
    std::uint32_t hidden_size = 3072;
    std::uint32_t vocab_size = 120832;
    std::uint32_t num_hidden_layers = 42;
    std::uint32_t first_k_dense_replace = 1;
    std::uint32_t num_attention_heads = 32;
    std::uint32_t swa_num_attention_heads = 64;
    std::uint32_t q_lora_rank = 1024;
    std::uint32_t kv_lora_rank = 512;
    std::uint32_t qk_nope_head_dim = 192;
    std::uint32_t qk_rope_head_dim = 64;
    std::uint32_t v_head_dim = 256;
    std::uint32_t intermediate_size = 13824;
    std::uint32_t n_routed_experts = 512;
    std::uint32_t n_shared_experts = 1;
    std::uint32_t moe_intermediate_size = 1536;
    std::uint32_t routed_expert_hidden_size = 1536;
    std::uint32_t hc_mult = 4;
    std::uint32_t index_n_heads = 16;
    std::uint32_t index_head_dim = 128;
    std::uint32_t index_compress_ratio = 4;
    std::uint32_t engram_n_head_per_ngram = 8;
    std::uint32_t engram_max_ngram_size = 3;
    std::uint32_t engram_n_embed_per_ngram = 768;

    std::vector<std::uint8_t> layer_is_dsa;    // [num_hidden_layers]
    std::vector<std::uint32_t> layer_heads;    // [num_hidden_layers]
    std::vector<std::uint8_t> layer_is_dense;  // [num_hidden_layers]

    // 0-based Engram layer indices (config.json engram_layer_ids are 1-based: [2, 12, 22, 32] -> [1, 11, 21, 31]).
    std::vector<std::uint32_t> engram_layers;
    // Expected row count of model.layers.{L}.engram_layer.multi_head_embedding.embedding.weight for each 0-based L.
    std::unordered_map<std::uint32_t, std::uint64_t> engram_table_rows;

    bool has_quantization_config = false;
    CompressedTensorsConfig quant_config;

    [[nodiscard]] std::uint32_t qk_head_dim() const noexcept { return qk_nope_head_dim + qk_rope_head_dim; }
    [[nodiscard]] std::uint32_t engram_total_heads() const noexcept {
        return engram_max_ngram_size > 1U ? (engram_max_ngram_size - 1U) * engram_n_head_per_ngram : 0U;
    }
    [[nodiscard]] std::uint32_t engram_head_dim() const noexcept {
        return engram_n_head_per_ngram > 0U ? engram_n_embed_per_ngram / engram_n_head_per_ngram : 0U;
    }
    [[nodiscard]] bool is_engram_layer(std::uint32_t layer) const noexcept;
    [[nodiscard]] std::uint32_t heads_at(std::uint32_t layer) const noexcept;
    [[nodiscard]] bool is_dsa_at(std::uint32_t layer) const noexcept;
    [[nodiscard]] bool is_dense_at(std::uint32_t layer) const noexcept;

    [[nodiscard]] static Hy4HfModelConfig hy41_flash_default();
};

// Parses a HuggingFace Hy4 / Hy4.1 config.json (reading text_config and optional quantization_config).
Status parse_hy4_hf_config(std::string_view config_json, Hy4HfModelConfig& out);

enum class Hy4HfRole : std::uint8_t {
    unknown = 0,
    global,
    norm,
    attention,
    hyper_connection,
    indexer,
    dense_ffn,
    router,
    latent,
    experts_fused,
    experts_per_expert,
    shared_expert,
    engram,
    vision,
    dfly,
};

enum class Hy4HfTransform : std::uint8_t {
    none = 0,
    direct,                    // 1:1 rename to canonical_name
    companion_scale,           // .weight_scale / .weight_scale_inv / _scale / _scale_inv
    companion_shape,           // .weight_shape / _shape
    mla_kv_b_split,            // kv_b_proj -> blk.{L}.attn_k_b.weight + blk.{L}.attn_v_b.weight
    experts_gate_up_split,     // fused gate_up_proj[_packed] -> blk.{L}.ffn_gate_exps.weight + blk.{L}.ffn_up_exps.weight
    experts_per_expert_slice,  // per-expert .{e}.{gate,up,down}_proj -> slice e of blk.{L}.ffn_{gate,up,down}_exps.weight
    engram_kv_concat,          // value_proj + key_projs.{0..hc-1} -> blk.{L}.engram_kv.weight
    engram_kv_bias_concat,     // value_proj.bias + key_projs.{0..hc-1}.bias -> blk.{L}.engram_kv_b.weight
    engram_gate_fold,          // norm_key.{0..hc-1} & norm_query.{0..hc-1} -> blk.{L}.engram_gate.weight
    engram_hc_scale_stack,     // unified_per_hc_scales.{0..hc-1} -> blk.{L}.engram_hc_scale.weight
    engram_lookup_norm_stack,  // lookup_per_head_norms.{0..15} -> blk.{L}.engram_lookup_norm.weight
    engram_table_concat,       // multi_head_embedding.embedding.weight -> per_layer_token_embd.weight slice
    engram_lookup_table_meta,  // lookup_table -> ple.token_map metadata
    external_vision,           // vit.* / visual.* (owned by vision adapter)
    external_dfly,             // model.dfly_layers.* (owned by hy4_dfly_map)
};

struct Hy4HfTensorMapping {
    bool matched = false;
    Hy4HfRole role = Hy4HfRole::unknown;
    Hy4HfTransform transform = Hy4HfTransform::none;
    std::string canonical_name;
    std::string secondary_canonical_name;
    std::string module_name;
    std::int32_t layer = -1;
    std::int32_t expert = -1;
    std::int32_t sub_index = -1;
    CompressedQuantScheme expected_scheme = CompressedQuantScheme::unquantized;
    CompressedScaleKind scale_kind = CompressedScaleKind::none;
    // Expected stored HF shape (row-major, outer axis first). Empty when shape is unconstrained (e.g. external vision/dfly
    // or lookup_table whose vocab length depends on tokenizer compression).
    std::vector<std::uint64_t> expected_shape;
    // Expected dtype group flags:
    bool expect_fp8 = false;
    bool expect_int4_packed = false;
    bool expect_scale = false;
    bool expect_shape_i64 = false;
    bool expect_i32 = false;
    bool expect_f32_or_float = false;
};

// Maps one HuggingFace tensor name (with or without optional "language_model." prefix) to its canonical Strix target,
// expected stored shape, and expected quantization scheme under `config`.
Hy4HfTensorMapping map_hy4_hf_tensor(const Hy4HfModelConfig& config, std::string_view hf_name);

struct Hy4HfValidationReport {
    std::size_t total_tensors = 0;
    std::size_t text_tensors = 0;
    std::size_t fp8_weights = 0;
    std::size_t fp8_scales = 0;
    std::size_t int4_fused_banks = 0;
    std::size_t int4_per_expert = 0;
    std::size_t int4_scales = 0;
    std::size_t vision_tensors = 0;
    std::size_t dfly_tensors = 0;
    std::vector<std::string> errors;

    [[nodiscard]] bool ok() const noexcept { return errors.empty(); }
};

// Validates a partial or complete set of safetensors RawTensors (e.g. one shard's TensorIndex::tensors or an entire
// PackCheckpoint::tensors()) against `config`. Verifies every tensor is claimed, shapes match, dtypes agree with
// quantization_config, and no module carries ambiguous dual scales (_scale + _scale_inv).
Hy4HfValidationReport validate_hy4_hf_tensors(const Hy4HfModelConfig& config,
                                              std::span<const RawTensor> tensors);

}  // namespace strix::weight::hy4_hf
