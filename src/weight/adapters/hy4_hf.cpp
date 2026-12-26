#include "strix/weight/hy4_hf_map.hpp"

#include "strix/serve/json.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace strix::weight::hy4_hf {
namespace {

constexpr std::size_t kMaxConfigBytes = 1024U * 1024U;
constexpr std::size_t kMaxConfigValues = 65536U;
constexpr std::uint64_t kInt4PackFactor = int4_g128::kPackFactor;
constexpr std::uint64_t kInt4GroupSize = int4_g128::kGroupSize;
constexpr std::uint64_t kFp8BlockSize = 128U;

std::uint64_t ceil_div(std::uint64_t a, std::uint64_t b) noexcept {
    return (a + b - 1U) / b;
}

bool parse_u32_token(std::string_view token, std::uint32_t& out) noexcept {
    if (token.empty()) return false;
    if (token.size() > 1U && token[0] == '0') return false;
    std::uint32_t v = 0;
    const auto [ptr, ec] = std::from_chars(token.data(), token.data() + token.size(), v);
    if (ec != std::errc{} || ptr != token.data() + token.size()) return false;
    out = v;
    return true;
}

bool parse_json_u32(const serve::Json& obj, const char* key, std::uint32_t& out) {
    const auto* v = obj.find(key);
    if (!v || v->is_null()) return false;
    if (!v->is_number()) return false;
    const auto i = v->as_int();
    if (i < 0 || i > 0x7FFFFFFFLL) return false;
    out = static_cast<std::uint32_t>(i);
    return true;
}

bool is_float_dtype(std::string_view dtype) noexcept {
    return dtype == "BF16" || dtype == "F16" || dtype == "F32";
}

bool is_fp8_dtype(std::string_view dtype) noexcept {
    return dtype == "F8_E4M3" || dtype == "F8_E4M3FN";
}

std::string blk(std::uint32_t layer, std::string_view tail) {
    return "blk." + std::to_string(layer) + "." + std::string(tail);
}

std::string shape_str(std::span<const std::uint64_t> dims) {
    std::string s = "[";
    for (std::size_t i = 0; i < dims.size(); ++i) {
        if (i > 0) s += ",";
        s += std::to_string(dims[i]);
    }
    s += "]";
    return s;
}

// Helper to finish mapping of a rank-2 linear module (weight / weight_packed / weight_scale / weight_scale_inv / weight_shape).
Hy4HfTensorMapping map_linear_2d(const Hy4HfModelConfig& config,
                                 Hy4HfRole role,
                                 std::string_view full_module_name,
                                 std::string_view suffix,
                                 std::string canonical_name,
                                 std::string secondary_canonical_name,
                                 Hy4HfTransform weight_transform,
                                 std::int32_t layer,
                                 std::int32_t expert,
                                 std::uint64_t rows,
                                 std::uint64_t cols) {
    Hy4HfTensorMapping m;
    m.role = role;
    m.canonical_name = std::move(canonical_name);
    m.secondary_canonical_name = std::move(secondary_canonical_name);
    m.module_name = std::string(full_module_name);
    m.layer = layer;
    m.expert = expert;
    if (config.has_quantization_config) {
        m.expected_scheme = classify_compressed_module(config.quant_config, full_module_name).scheme;
    }

    if (suffix == ".weight") {
        m.matched = true;
        m.transform = weight_transform;
        m.expected_shape = {rows, cols};
        if (m.expected_scheme == CompressedQuantScheme::fp8_b128x128_block) {
            m.expect_fp8 = true;
        } else if (m.expected_scheme == CompressedQuantScheme::unquantized) {
            m.expect_f32_or_float = true;
        } else {
            // INT4 pack-quantized modules use .weight_packed, not .weight: keep expected_scheme so validator flags mismatch.
            m.expect_int4_packed = true;
        }
        return m;
    }
    if (suffix == ".weight_packed") {
        m.matched = true;
        m.transform = weight_transform;
        m.expected_shape = {rows, cols / kInt4PackFactor};
        m.expect_int4_packed = true;
        return m;
    }
    if (suffix == ".weight_scale" || suffix == ".weight_scale_inv") {
        m.matched = true;
        m.transform = Hy4HfTransform::companion_scale;
        m.scale_kind = (suffix == ".weight_scale_inv") ? CompressedScaleKind::weight_scale_inv
                                                       : CompressedScaleKind::weight_scale;
        m.expect_scale = true;
        if (m.expected_scheme == CompressedQuantScheme::fp8_b128x128_block) {
            m.expected_shape = {ceil_div(rows, kFp8BlockSize), ceil_div(cols, kFp8BlockSize)};
        } else if (m.expected_scheme == CompressedQuantScheme::int4_g128_pack_quantized) {
            m.expected_shape = {rows, cols / kInt4GroupSize};
        }
        return m;
    }
    if (suffix == ".weight_shape") {
        m.matched = true;
        m.transform = Hy4HfTransform::companion_shape;
        m.expected_shape = {2U};
        m.expect_shape_i64 = true;
        return m;
    }
    return {};
}

// Splits "<module><suffix>" where suffix is one of .weight, .weight_packed, .weight_scale, .weight_scale_inv, .weight_shape.
bool split_linear_suffix(std::string_view s, std::string_view& stem, std::string_view& suffix) noexcept {
    for (const std::string_view cand :
         {std::string_view{".weight_scale_inv"}, std::string_view{".weight_packed"},
          std::string_view{".weight_scale"}, std::string_view{".weight_shape"}, std::string_view{".weight"}}) {
        if (s.ends_with(cand)) {
            stem = s.substr(0, s.size() - cand.size());
            suffix = cand;
            return true;
        }
    }
    return false;
}

}  // namespace

bool Hy4HfModelConfig::is_engram_layer(std::uint32_t layer) const noexcept {
    return std::ranges::find(engram_layers, layer) != engram_layers.end();
}

std::uint32_t Hy4HfModelConfig::heads_at(std::uint32_t layer) const noexcept {
    if (layer < layer_heads.size()) return layer_heads[layer];
    return is_dsa_at(layer) ? num_attention_heads : swa_num_attention_heads;
}

bool Hy4HfModelConfig::is_dsa_at(std::uint32_t layer) const noexcept {
    if (layer < layer_is_dsa.size()) return layer_is_dsa[layer] != 0U;
    return layer == 0U || ((layer - 1U) % 4U == 0U);
}

bool Hy4HfModelConfig::is_dense_at(std::uint32_t layer) const noexcept {
    if (layer < layer_is_dense.size()) return layer_is_dense[layer] != 0U;
    return layer < first_k_dense_replace;
}

Hy4HfModelConfig Hy4HfModelConfig::hy41_flash_default() {
    Hy4HfModelConfig c;
    c.layer_is_dsa.assign(c.num_hidden_layers, 0U);
    c.layer_heads.assign(c.num_hidden_layers, c.swa_num_attention_heads);
    c.layer_is_dense.assign(c.num_hidden_layers, 0U);
    for (std::uint32_t l = 0; l < c.num_hidden_layers; ++l) {
        const bool dsa = (l == 0U) || ((l - 1U) % 4U == 0U);
        c.layer_is_dsa[l] = dsa ? 1U : 0U;
        c.layer_heads[l] = dsa ? c.num_attention_heads : c.swa_num_attention_heads;
        c.layer_is_dense[l] = (l < c.first_k_dense_replace) ? 1U : 0U;
    }
    c.engram_layers = {1U, 11U, 21U, 31U};
    c.engram_table_rows = {
        {1U, 164994380ULL},
        {11U, 164999008ULL},
        {21U, 165004086ULL},
        {31U, 165008942ULL},
    };
    return c;
}

Status parse_hy4_hf_config(std::string_view config_json, Hy4HfModelConfig& out) {
    out = Hy4HfModelConfig{};
    try {
        const auto root = serve::parse_json_unique(config_json, kMaxConfigBytes, kMaxConfigValues);
        if (!root.is_object()) return {Error::malformed, "hy4 config.json: expected JSON object"};
        const serve::Json* tc = root.find("text_config");
        if (tc) {
            if (!tc->is_object()) return {Error::malformed, "hy4 config.json: text_config must be object"};
        } else {
            tc = &root;
        }

        parse_json_u32(*tc, "hidden_size", out.hidden_size);
        parse_json_u32(*tc, "vocab_size", out.vocab_size);
        parse_json_u32(*tc, "num_hidden_layers", out.num_hidden_layers);
        parse_json_u32(*tc, "first_k_dense_replace", out.first_k_dense_replace);
        parse_json_u32(*tc, "num_attention_heads", out.num_attention_heads);
        parse_json_u32(*tc, "swa_num_attention_heads", out.swa_num_attention_heads);
        parse_json_u32(*tc, "q_lora_rank", out.q_lora_rank);
        parse_json_u32(*tc, "kv_lora_rank", out.kv_lora_rank);
        parse_json_u32(*tc, "qk_nope_head_dim", out.qk_nope_head_dim);
        parse_json_u32(*tc, "qk_rope_head_dim", out.qk_rope_head_dim);
        parse_json_u32(*tc, "v_head_dim", out.v_head_dim);
        parse_json_u32(*tc, "intermediate_size", out.intermediate_size);
        parse_json_u32(*tc, "n_routed_experts", out.n_routed_experts);
        parse_json_u32(*tc, "n_shared_experts", out.n_shared_experts);
        parse_json_u32(*tc, "moe_intermediate_size", out.moe_intermediate_size);
        parse_json_u32(*tc, "routed_expert_hidden_size", out.routed_expert_hidden_size);
        parse_json_u32(*tc, "hc_mult", out.hc_mult);
        parse_json_u32(*tc, "index_n_heads", out.index_n_heads);
        parse_json_u32(*tc, "index_head_dim", out.index_head_dim);
        parse_json_u32(*tc, "compressed_indexer_compress_ratio", out.index_compress_ratio);
        parse_json_u32(*tc, "engram_n_head_per_ngram", out.engram_n_head_per_ngram);
        parse_json_u32(*tc, "engram_max_ngram_size", out.engram_max_ngram_size);
        parse_json_u32(*tc, "engram_n_embed_per_ngram", out.engram_n_embed_per_ngram);

        if (out.num_hidden_layers == 0U || out.num_hidden_layers > 4096U) {
            return {Error::malformed, "hy4 config.json: num_hidden_layers out of range"};
        }

        out.layer_is_dsa.assign(out.num_hidden_layers, 0U);
        out.layer_heads.assign(out.num_hidden_layers, out.num_attention_heads);
        if (const auto* lt = tc->find("layer_types"); lt && lt->is_array()) {
            if (lt->as_array().size() != out.num_hidden_layers) {
                return {Error::malformed, "hy4 config.json: layer_types length disagrees with num_hidden_layers"};
            }
            for (std::uint32_t l = 0; l < out.num_hidden_layers; ++l) {
                const auto& s = lt->as_array()[l].as_string();
                const bool dsa = (s == "deepseek_sparse_attention");
                out.layer_is_dsa[l] = dsa ? 1U : 0U;
                out.layer_heads[l] = dsa ? out.num_attention_heads : out.swa_num_attention_heads;
            }
        } else {
            for (std::uint32_t l = 0; l < out.num_hidden_layers; ++l) {
                const bool dsa = (l == 0U) || ((l - 1U) % 4U == 0U);
                out.layer_is_dsa[l] = dsa ? 1U : 0U;
                out.layer_heads[l] = dsa ? out.num_attention_heads : out.swa_num_attention_heads;
            }
        }

        out.layer_is_dense.assign(out.num_hidden_layers, 0U);
        if (const auto* mt = tc->find("mlp_layer_types"); mt && mt->is_array()) {
            if (mt->as_array().size() != out.num_hidden_layers) {
                return {Error::malformed, "hy4 config.json: mlp_layer_types length disagrees with num_hidden_layers"};
            }
            for (std::uint32_t l = 0; l < out.num_hidden_layers; ++l) {
                out.layer_is_dense[l] = (mt->as_array()[l].as_string() == "dense") ? 1U : 0U;
            }
        } else {
            for (std::uint32_t l = 0; l < out.num_hidden_layers; ++l) {
                out.layer_is_dense[l] = (l < out.first_k_dense_replace) ? 1U : 0U;
            }
        }

        // Engram layer IDs in HF config.json are 1-based (e.g. [2, 12, 22, 32]) while safetensors weights live at
        // 0-based model.layers.{id - 1}.engram_layer.*.
        if (const auto* el = tc->find("engram_layer_ids"); el && el->is_array()) {
            for (const auto& item : el->as_array()) {
                const auto id1 = item.as_int();
                if (id1 <= 0 || static_cast<std::uint64_t>(id1) > out.num_hidden_layers) {
                    return {Error::malformed, "hy4 config.json: engram_layer_ids entry out of range"};
                }
                out.engram_layers.push_back(static_cast<std::uint32_t>(id1 - 1));
            }
        }
        if (const auto* ev = tc->find("engram_layer_head_vocab_sizes"); ev && ev->is_object()) {
            for (const auto& [k, val] : ev->as_object()) {
                std::uint32_t id1 = 0;
                if (!parse_u32_token(k, id1) || id1 == 0U || id1 > out.num_hidden_layers) {
                    return {Error::malformed, "hy4 config.json: invalid engram_layer_head_vocab_sizes key " + k};
                }
                if (!val.is_array()) {
                    return {Error::malformed, "hy4 config.json: engram_layer_head_vocab_sizes entry must be array"};
                }
                std::uint64_t total_rows = 0;
                for (const auto& ngram_arr : val.as_array()) {
                    if (!ngram_arr.is_array()) {
                        return {Error::malformed, "hy4 config.json: nested engram head vocab array expected"};
                    }
                    for (const auto& sz : ngram_arr.as_array()) {
                        const auto n = sz.as_int();
                        if (n <= 0) return {Error::malformed, "hy4 config.json: non-positive engram head vocab size"};
                        total_rows += static_cast<std::uint64_t>(n);
                    }
                }
                out.engram_table_rows[id1 - 1U] = total_rows;
            }
        }

        if (const auto* qc = root.find("quantization_config"); qc && !qc->is_null()) {
            out.has_quantization_config = true;
            if (auto s = parse_compressed_tensors_config(config_json, out.quant_config); !s) return s;
        }
        return {Error::ok, {}};
    } catch (const std::exception& e) {
        return {Error::malformed, e.what()};
    }
}

Hy4HfTensorMapping map_hy4_hf_tensor(const Hy4HfModelConfig& config, std::string_view hf_name) {
    // External vision tower and DFly2 drafter tensors are recognized cleanly so multimodal / full-repo shards validate.
    if (hf_name.starts_with("vit.") || hf_name.starts_with("visual.")) {
        Hy4HfTensorMapping m;
        m.matched = true;
        m.role = Hy4HfRole::vision;
        m.transform = Hy4HfTransform::external_vision;
        m.module_name = std::string(hf_name);
        return m;
    }

    // Preserve the full original prefix for regex classification against quantization_config.
    const std::string_view full_name = hf_name;
    std::string_view stripped = hf_name;
    std::string_view lm_prefix;
    if (stripped.starts_with("language_model.")) {
        lm_prefix = "language_model.";
        stripped.remove_prefix(lm_prefix.size());
    }

    if (stripped.starts_with("model.dfly_layers.")) {
        Hy4HfTensorMapping m;
        m.matched = true;
        m.role = Hy4HfRole::dfly;
        m.transform = Hy4HfTransform::external_dfly;
        m.module_name = std::string(full_name);
        return m;
    }

    const auto make_direct = [&](Hy4HfRole role, std::string canonical, std::vector<std::uint64_t> shape,
                                 std::int32_t layer = -1, bool expect_i32 = false) {
        Hy4HfTensorMapping m;
        m.matched = true;
        m.role = role;
        m.transform = Hy4HfTransform::direct;
        m.canonical_name = std::move(canonical);
        m.module_name = std::string(full_name);
        m.layer = layer;
        m.expected_shape = std::move(shape);
        m.expect_i32 = expect_i32;
        m.expect_f32_or_float = !expect_i32;
        return m;
    };

    // Global tensors.
    if (stripped == "model.embed_tokens.weight") {
        return make_direct(Hy4HfRole::global, "token_embd.weight", {config.vocab_size, config.hidden_size});
    }
    if (stripped == "lm_head.weight") {
        return make_direct(Hy4HfRole::global, "output.weight", {config.vocab_size, config.hidden_size});
    }
    if (stripped == "model.norm.weight") {
        return make_direct(Hy4HfRole::global, "output_norm.weight", {config.hidden_size});
    }
    if (stripped == "model.hc_head.hc_head_fn") {
        return make_direct(Hy4HfRole::global, "output_hc_fn.weight",
                           {config.hc_mult, std::uint64_t{config.hc_mult} * config.hidden_size});
    }
    if (stripped == "model.hc_head.hc_head_base") {
        return make_direct(Hy4HfRole::global, "output_hc_base.weight", {config.hc_mult});
    }
    if (stripped == "model.hc_head.hc_head_scale") {
        return make_direct(Hy4HfRole::global, "output_hc_scale.weight", {1U});
    }

    // Per-layer tensors: model.layers.{L}.<tail>
    constexpr std::string_view kLayersPrefix = "model.layers.";
    if (!stripped.starts_with(kLayersPrefix)) return {};
    const auto rest = stripped.substr(kLayersPrefix.size());
    const auto dot = rest.find('.');
    if (dot == std::string_view::npos) return {};
    std::uint32_t layer = 0;
    if (!parse_u32_token(rest.substr(0, dot), layer) || layer >= config.num_hidden_layers) return {};
    const auto tail = rest.substr(dot + 1U);
    const std::string layer_mod_prefix =
        std::string(lm_prefix) + "model.layers." + std::to_string(layer) + ".";
    const std::int32_t layer_i32 = static_cast<std::int32_t>(layer);
    const std::uint64_t h = config.hidden_size;
    const std::uint64_t heads = config.heads_at(layer);

    // Layer norms.
    if (tail == "input_layernorm.weight") return make_direct(Hy4HfRole::norm, blk(layer, "attn_norm.weight"), {h}, layer_i32);
    if (tail == "post_attention_layernorm.weight") return make_direct(Hy4HfRole::norm, blk(layer, "ffn_norm.weight"), {h}, layer_i32);
    if (tail == "self_attn.q_a_layernorm.weight") return make_direct(Hy4HfRole::norm, blk(layer, "attn_q_a_norm.weight"), {config.q_lora_rank}, layer_i32);
    if (tail == "self_attn.kv_a_layernorm.weight") return make_direct(Hy4HfRole::norm, blk(layer, "attn_kv_a_norm.weight"), {config.kv_lora_rank}, layer_i32);
    if (tail == "self_attn.post_proj_norm.weight") return make_direct(Hy4HfRole::norm, blk(layer, "post_attention_norm.weight"), {h}, layer_i32);
    if (tail == "mlp.post_fc2_norm.weight" && config.is_dense_at(layer)) {
        return make_direct(Hy4HfRole::norm, blk(layer, "post_ffw_norm.weight"), {h}, layer_i32);
    }
    if (tail == "mlp.combine_output_norm.weight" && !config.is_dense_at(layer)) {
        return make_direct(Hy4HfRole::norm, blk(layer, "post_ffw_norm.weight"), {h}, layer_i32);
    }

    // Hyper-connections.
    const std::uint64_t hc_mix = std::uint64_t{2U} * config.hc_mult;
    if (tail == "hc_attn_layer.hc_pre.hc_fn") return make_direct(Hy4HfRole::hyper_connection, blk(layer, "hc_attn_fn.weight"), {hc_mix, std::uint64_t{config.hc_mult} * h}, layer_i32);
    if (tail == "hc_attn_layer.hc_pre.hc_base") return make_direct(Hy4HfRole::hyper_connection, blk(layer, "hc_attn_base.weight"), {hc_mix}, layer_i32);
    if (tail == "hc_attn_layer.hc_pre.hc_scale") return make_direct(Hy4HfRole::hyper_connection, blk(layer, "hc_attn_scale.weight"), {2U}, layer_i32);
    if (tail == "hc_mlp_layer.hc_pre.hc_fn") return make_direct(Hy4HfRole::hyper_connection, blk(layer, "hc_ffn_fn.weight"), {hc_mix, std::uint64_t{config.hc_mult} * h}, layer_i32);
    if (tail == "hc_mlp_layer.hc_pre.hc_base") return make_direct(Hy4HfRole::hyper_connection, blk(layer, "hc_ffn_base.weight"), {hc_mix}, layer_i32);
    if (tail == "hc_mlp_layer.hc_pre.hc_scale") return make_direct(Hy4HfRole::hyper_connection, blk(layer, "hc_ffn_scale.weight"), {2U}, layer_i32);

    // Attention sinks & projections.
    if (tail == "self_attn.learnable_sink_param") return make_direct(Hy4HfRole::attention, blk(layer, "attn_sinks.weight"), {heads}, layer_i32);

    if (tail.starts_with("self_attn.")) {
        // Sparse-attention compressed indexer (DSA layers only).
        constexpr std::string_view kIdx = "self_attn.compressed_indexer.";
        if (tail.starts_with(kIdx)) {
            if (!config.is_dsa_at(layer)) return {};
            const auto itail = tail.substr(kIdx.size());
            const std::uint64_t idim = config.index_head_dim;
            const std::uint64_t ih = config.index_n_heads;
            if (itail == "token_key_norm.weight") return make_direct(Hy4HfRole::indexer, blk(layer, "indexer.k_norm.weight"), {idim}, layer_i32);
            if (itail == "intra_group_ape") return make_direct(Hy4HfRole::indexer, blk(layer, "indexer_compressor_ape.weight"), {config.index_compress_ratio, idim}, layer_i32);
            if (itail == "key_norm.weight") return make_direct(Hy4HfRole::indexer, blk(layer, "indexer_compressor_norm.weight"), {idim}, layer_i32);
            if (itail == "token_key_projection.weight") return make_direct(Hy4HfRole::indexer, blk(layer, "indexer.attn_k.weight"), {idim, h}, layer_i32);
            if (itail == "query_projection.weight") return make_direct(Hy4HfRole::indexer, blk(layer, "indexer.attn_q_b.weight"), {ih * idim, config.q_lora_rank}, layer_i32);
            if (itail == "head_weight_projection.weight") return make_direct(Hy4HfRole::indexer, blk(layer, "indexer.proj.weight"), {ih, h}, layer_i32);
            if (itail == "key_gate_projection.weight") return make_direct(Hy4HfRole::indexer, blk(layer, "indexer_compressor_gate.weight"), {idim, idim}, layer_i32);
            if (itail == "key_value_projection.weight") return make_direct(Hy4HfRole::indexer, blk(layer, "indexer_compressor_value.weight"), {idim, idim}, layer_i32);
            return {};
        }

        std::string_view stem, suffix;
        if (split_linear_suffix(tail, stem, suffix)) {
            const std::string full_mod = layer_mod_prefix + std::string(stem);
            if (stem == "self_attn.q_a_proj") {
                return map_linear_2d(config, Hy4HfRole::attention, full_mod, suffix,
                                     blk(layer, "attn_q_a.weight"), {}, Hy4HfTransform::direct,
                                     layer_i32, -1, config.q_lora_rank, h);
            }
            if (stem == "self_attn.kv_a_proj_with_mqa") {
                return map_linear_2d(config, Hy4HfRole::attention, full_mod, suffix,
                                     blk(layer, "attn_kv_a_mqa.weight"), {}, Hy4HfTransform::direct,
                                     layer_i32, -1, config.kv_lora_rank + config.qk_rope_head_dim, h);
            }
            if (stem == "self_attn.q_b_proj") {
                return map_linear_2d(config, Hy4HfRole::attention, full_mod, suffix,
                                     blk(layer, "attn_q_b.weight"), {}, Hy4HfTransform::direct,
                                     layer_i32, -1, heads * config.qk_head_dim(), config.q_lora_rank);
            }
            if (stem == "self_attn.kv_b_proj") {
                return map_linear_2d(config, Hy4HfRole::attention, full_mod, suffix,
                                     blk(layer, "attn_k_b.weight"), blk(layer, "attn_v_b.weight"),
                                     Hy4HfTransform::mla_kv_b_split, layer_i32, -1,
                                     heads * (config.qk_nope_head_dim + config.v_head_dim), config.kv_lora_rank);
            }
            if (stem == "self_attn.linear_gate") {
                return map_linear_2d(config, Hy4HfRole::attention, full_mod, suffix,
                                     blk(layer, "attn_gate.weight"), {}, Hy4HfTransform::direct,
                                     layer_i32, -1, heads * config.v_head_dim, h);
            }
            if (stem == "self_attn.o_proj") {
                return map_linear_2d(config, Hy4HfRole::attention, full_mod, suffix,
                                     blk(layer, "attn_output.weight"), {}, Hy4HfTransform::direct,
                                     layer_i32, -1, h, heads * config.v_head_dim);
            }
        }
        return {};
    }

    // MLP: dense layer vs Latent MoE layers.
    if (tail.starts_with("mlp.")) {
        if (config.is_dense_at(layer)) {
            std::string_view stem, suffix;
            if (split_linear_suffix(tail, stem, suffix)) {
                const std::string full_mod = layer_mod_prefix + std::string(stem);
                if (stem == "mlp.gate_proj") {
                    return map_linear_2d(config, Hy4HfRole::dense_ffn, full_mod, suffix,
                                         blk(layer, "ffn_gate.weight"), {}, Hy4HfTransform::direct,
                                         layer_i32, -1, config.intermediate_size, h);
                }
                if (stem == "mlp.up_proj") {
                    return map_linear_2d(config, Hy4HfRole::dense_ffn, full_mod, suffix,
                                         blk(layer, "ffn_up.weight"), {}, Hy4HfTransform::direct,
                                         layer_i32, -1, config.intermediate_size, h);
                }
                if (stem == "mlp.down_proj") {
                    return map_linear_2d(config, Hy4HfRole::dense_ffn, full_mod, suffix,
                                         blk(layer, "ffn_down.weight"), {}, Hy4HfTransform::direct,
                                         layer_i32, -1, h, config.intermediate_size);
                }
            }
            return {};
        }

        // MoE router, latent bottleneck, shared experts.
        if (tail == "mlp.gate.weight") return make_direct(Hy4HfRole::router, blk(layer, "ffn_gate_inp.weight"), {config.n_routed_experts, h}, layer_i32);
        if (tail == "mlp.gate.e_score_correction_bias") return make_direct(Hy4HfRole::router, blk(layer, "exp_probs_b.bias"), {config.n_routed_experts}, layer_i32);
        if (tail == "mlp.routed_expert_down_proj.weight") return make_direct(Hy4HfRole::latent, blk(layer, "ffn_routed_down.weight"), {config.routed_expert_hidden_size, h}, layer_i32);
        if (tail == "mlp.routed_expert_up_proj.weight") return make_direct(Hy4HfRole::latent, blk(layer, "ffn_routed_up.weight"), {h, config.routed_expert_hidden_size}, layer_i32);

        const std::uint64_t shared_ff = std::uint64_t{config.moe_intermediate_size} * config.n_shared_experts;
        if (tail == "mlp.shared_experts.gate_proj.weight") return make_direct(Hy4HfRole::shared_expert, blk(layer, "ffn_gate_shexp.weight"), {shared_ff, h}, layer_i32);
        if (tail == "mlp.shared_experts.up_proj.weight") return make_direct(Hy4HfRole::shared_expert, blk(layer, "ffn_up_shexp.weight"), {shared_ff, h}, layer_i32);
        if (tail == "mlp.shared_experts.down_proj.weight") return make_direct(Hy4HfRole::shared_expert, blk(layer, "ffn_down_shexp.weight"), {h, shared_ff}, layer_i32);

        // Routed experts: BOTH fused rank-3 banks (`mlp.experts.{gate_up,down}_proj_{packed,scale,...}`)
        // and per-expert rank-2 modules (`mlp.experts.{e}.{gate,up,down}_proj.weight[_packed,_scale,_shape]`).
        constexpr std::string_view kExp = "mlp.experts.";
        if (tail.starts_with(kExp)) {
            const auto etail = tail.substr(kExp.size());
            const std::string experts_prefix = layer_mod_prefix + "mlp.experts";
            const std::uint64_t E = config.n_routed_experts;
            const std::uint64_t inter = config.moe_intermediate_size;
            const std::uint64_t latent = config.routed_expert_hidden_size;

            const auto map_fused = [&](CompressedExpertProjection proj, std::string_view proj_stem,
                                       std::string canonical, std::string secondary, Hy4HfTransform xform,
                                       std::uint64_t rows, std::uint64_t cols) -> Hy4HfTensorMapping {
                Hy4HfTensorMapping m;
                m.role = Hy4HfRole::experts_fused;
                m.canonical_name = std::move(canonical);
                m.secondary_canonical_name = std::move(secondary);
                m.module_name = experts_prefix + "." + std::string(proj_stem);
                m.layer = layer_i32;
                if (config.has_quantization_config) {
                    m.expected_scheme = classify_compressed_expert_bank(config.quant_config, experts_prefix, proj).scheme;
                }
                const auto suffix = etail.substr(proj_stem.size());
                if (suffix == "_packed") {
                    m.matched = true;
                    m.transform = xform;
                    m.expected_shape = {E, rows, cols / kInt4PackFactor};
                    m.expect_int4_packed = true;
                    return m;
                }
                if (suffix == "_scale" || suffix == "_scale_inv") {
                    m.matched = true;
                    m.transform = Hy4HfTransform::companion_scale;
                    m.scale_kind = (suffix == "_scale_inv") ? CompressedScaleKind::weight_scale_inv
                                                            : CompressedScaleKind::weight_scale;
                    m.expected_shape = {E, rows, cols / kInt4GroupSize};
                    m.expect_scale = true;
                    return m;
                }
                if (suffix == "_shape") {
                    m.matched = true;
                    m.transform = Hy4HfTransform::companion_shape;
                    m.expect_shape_i64 = true;
                    return m;
                }
                if (suffix.empty()) {
                    m.matched = true;
                    m.transform = xform;
                    m.expected_shape = {E, rows, cols};
                    m.expect_f32_or_float = true;
                    return m;
                }
                return {};
            };

            if (etail.starts_with("gate_up_proj")) {
                return map_fused(CompressedExpertProjection::gate_up_proj, "gate_up_proj",
                                 blk(layer, "ffn_gate_exps.weight"), blk(layer, "ffn_up_exps.weight"),
                                 Hy4HfTransform::experts_gate_up_split, 2U * inter, latent);
            }
            if (etail.starts_with("down_proj")) {
                return map_fused(CompressedExpertProjection::down_proj, "down_proj",
                                 blk(layer, "ffn_down_exps.weight"), {},
                                 Hy4HfTransform::direct, latent, inter);
            }

            // Per-expert rank-2: `{e}.{gate_proj|up_proj|down_proj}.{weight|weight_packed|weight_scale|weight_scale_inv|weight_shape}`.
            const auto edot = etail.find('.');
            if (edot != std::string_view::npos) {
                std::uint32_t expert_id = 0;
                if (parse_u32_token(etail.substr(0, edot), expert_id) && expert_id < config.n_routed_experts) {
                    const auto erest = etail.substr(edot + 1U);
                    std::string_view pstem, psuffix;
                    if (split_linear_suffix(erest, pstem, psuffix)) {
                        const std::string full_mod = experts_prefix + "." + std::to_string(expert_id) + "." + std::string(pstem);
                        const std::int32_t exp_i32 = static_cast<std::int32_t>(expert_id);
                        if (pstem == "gate_proj") {
                            return map_linear_2d(config, Hy4HfRole::experts_per_expert, full_mod, psuffix,
                                                 blk(layer, "ffn_gate_exps.weight"), {},
                                                 Hy4HfTransform::experts_per_expert_slice,
                                                 layer_i32, exp_i32, inter, latent);
                        }
                        if (pstem == "up_proj") {
                            return map_linear_2d(config, Hy4HfRole::experts_per_expert, full_mod, psuffix,
                                                 blk(layer, "ffn_up_exps.weight"), {},
                                                 Hy4HfTransform::experts_per_expert_slice,
                                                 layer_i32, exp_i32, inter, latent);
                        }
                        if (pstem == "down_proj") {
                            return map_linear_2d(config, Hy4HfRole::experts_per_expert, full_mod, psuffix,
                                                 blk(layer, "ffn_down_exps.weight"), {},
                                                 Hy4HfTransform::experts_per_expert_slice,
                                                 layer_i32, exp_i32, latent, inter);
                        }
                    }
                }
            }
        }
        return {};
    }

    // Engram layers (0-based layers 1, 11, 21, 31).
    constexpr std::string_view kEngram = "engram_layer.";
    if (tail.starts_with(kEngram) && config.is_engram_layer(layer)) {
        const auto ent = tail.substr(kEngram.size());
        const std::uint64_t lookup_heads = config.engram_total_heads();
        const std::uint64_t lookup_dim = config.engram_head_dim();
        const std::uint64_t engram_in = lookup_heads * lookup_dim;  // 16 * 96 = 1536

        if (ent == "value_proj.weight") {
            auto m = make_direct(Hy4HfRole::engram, blk(layer, "engram_kv.weight"), {h, engram_in}, layer_i32);
            m.transform = Hy4HfTransform::engram_kv_concat;
            m.sub_index = 0;
            return m;
        }
        if (ent == "value_proj.bias") {
            auto m = make_direct(Hy4HfRole::engram, blk(layer, "engram_kv_b.weight"), {h}, layer_i32);
            m.transform = Hy4HfTransform::engram_kv_bias_concat;
            m.sub_index = 0;
            return m;
        }
        if (ent == "unified_pre_gamma") {
            return make_direct(Hy4HfRole::engram, blk(layer, "engram_pre_gamma.weight"), {h}, layer_i32);
        }
        if (ent == "lookup_table") {
            auto m = make_direct(Hy4HfRole::engram, "ple.token_map", {}, layer_i32, /*expect_i32=*/true);
            m.transform = Hy4HfTransform::engram_lookup_table_meta;
            return m;
        }
        if (ent == "multi_head_embedding.embedding.weight") {
            std::vector<std::uint64_t> shape;
            if (const auto it = config.engram_table_rows.find(layer); it != config.engram_table_rows.end()) {
                shape = {it->second, lookup_dim};
            }
            auto m = make_direct(Hy4HfRole::engram, "per_layer_token_embd.weight", std::move(shape), layer_i32);
            m.transform = Hy4HfTransform::engram_table_concat;
            return m;
        }

        const auto indexed_engram = [&](std::string_view pfx, std::string_view sfx, std::uint32_t limit,
                                        std::string canonical, Hy4HfTransform xform,
                                        std::vector<std::uint64_t> shape, int idx_offset = 0) -> Hy4HfTensorMapping {
            if (!ent.starts_with(pfx) || !ent.ends_with(sfx)) return {};
            const auto mid = ent.substr(pfx.size(), ent.size() - pfx.size() - sfx.size());
            std::uint32_t idx = 0;
            if (!parse_u32_token(mid, idx) || idx >= limit) return {};
            auto m = make_direct(Hy4HfRole::engram, std::move(canonical), std::move(shape), layer_i32);
            m.transform = xform;
            m.sub_index = static_cast<std::int32_t>(idx) + idx_offset;
            return m;
        };

        if (auto m = indexed_engram("key_projs.", ".weight", config.hc_mult, blk(layer, "engram_kv.weight"),
                                    Hy4HfTransform::engram_kv_concat, {h, engram_in}, 1); m.matched) return m;
        if (auto m = indexed_engram("key_projs.", ".bias", config.hc_mult, blk(layer, "engram_kv_b.weight"),
                                    Hy4HfTransform::engram_kv_bias_concat, {h}, 1); m.matched) return m;
        if (auto m = indexed_engram("norm_key.", ".weight", config.hc_mult, blk(layer, "engram_gate.weight"),
                                    Hy4HfTransform::engram_gate_fold, {h}); m.matched) return m;
        if (auto m = indexed_engram("norm_query.", ".weight", config.hc_mult, blk(layer, "engram_gate.weight"),
                                    Hy4HfTransform::engram_gate_fold, {h}); m.matched) return m;
        if (auto m = indexed_engram("unified_per_hc_scales.", "", config.hc_mult, blk(layer, "engram_hc_scale.weight"),
                                    Hy4HfTransform::engram_hc_scale_stack, {h}); m.matched) return m;
        if (auto m = indexed_engram("lookup_per_head_norms.", ".weight", static_cast<std::uint32_t>(lookup_heads),
                                    blk(layer, "engram_lookup_norm.weight"),
                                    Hy4HfTransform::engram_lookup_norm_stack, {lookup_dim}); m.matched) return m;
    }

    return {};
}

Hy4HfValidationReport validate_hy4_hf_tensors(const Hy4HfModelConfig& config,
                                              std::span<const RawTensor> tensors) {
    Hy4HfValidationReport report;
    report.total_tensors = tensors.size();
    const auto add_err = [&](std::string msg) {
        if (report.errors.size() < 64U) report.errors.push_back(std::move(msg));
    };

    std::unordered_map<std::string, CompressedScaleKind> seen_scales;
    std::unordered_set<std::string> seen_names;

    for (const auto& t : tensors) {
        if (!seen_names.insert(t.name).second) {
            add_err("duplicate tensor: " + t.name);
            continue;
        }
        const auto m = map_hy4_hf_tensor(config, t.name);
        if (!m.matched) {
            add_err("unclaimed HF tensor: " + t.name);
            continue;
        }
        if (m.role == Hy4HfRole::vision) {
            ++report.vision_tensors;
            continue;
        }
        if (m.role == Hy4HfRole::dfly) {
            ++report.dfly_tensors;
            continue;
        }
        ++report.text_tensors;

        // Check shape when constrained.
        if (!m.expected_shape.empty() && t.extents != m.expected_shape) {
            add_err("shape mismatch for " + t.name + ": got " + shape_str(t.extents) +
                    ", expected " + shape_str(m.expected_shape));
        }

        // Check dtype against role & quantization scheme.
        if (m.expect_fp8) {
            if (!is_fp8_dtype(t.wire_dtype)) {
                add_err("dtype mismatch for " + t.name + ": got " + t.wire_dtype + ", expected F8_E4M3");
            } else {
                ++report.fp8_weights;
            }
        } else if (m.expect_int4_packed) {
            if (t.wire_dtype != "I32" || t.name.ends_with(".weight")) {
                add_err("dtype/name mismatch for INT4 packed tensor " + t.name + ": got " + t.wire_dtype);
            } else if (m.role == Hy4HfRole::experts_fused) {
                ++report.int4_fused_banks;
            } else {
                ++report.int4_per_expert;
            }
        } else if (m.expect_scale) {
            if (!is_float_dtype(t.wire_dtype)) {
                add_err("scale dtype mismatch for " + t.name + ": got " + t.wire_dtype + ", expected BF16/F16/F32");
            }
            if (m.expected_scheme == CompressedQuantScheme::unquantized && config.has_quantization_config) {
                add_err("unexpected scale tensor on unquantized module: " + t.name);
            }
            const auto [it, inserted] = seen_scales.emplace(m.module_name, m.scale_kind);
            if (!inserted && it->second != m.scale_kind) {
                add_err("ambiguous dual scale tensors (both scale and scale_inv) for module " + m.module_name);
            }
            if (m.expected_scheme == CompressedQuantScheme::fp8_b128x128_block) ++report.fp8_scales;
            else ++report.int4_scales;
        } else if (m.expect_shape_i64) {
            if (t.wire_dtype != "I64") {
                add_err("shape tensor dtype mismatch for " + t.name + ": got " + t.wire_dtype + ", expected I64");
            }
        } else if (m.expect_i32) {
            if (t.wire_dtype != "I32") {
                add_err("dtype mismatch for " + t.name + ": got " + t.wire_dtype + ", expected I32");
            }
        } else if (m.expect_f32_or_float) {
            if (!is_float_dtype(t.wire_dtype)) {
                add_err("dtype mismatch for " + t.name + ": got " + t.wire_dtype + ", expected BF16/F16/F32");
            }
        }
    }
    return report;
}

}  // namespace strix::weight::hy4_hf
