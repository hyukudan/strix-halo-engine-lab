#include "strix/glm/glm_loop_config.hpp"

#include "strix/serve/json.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::glm::loop {
namespace {

using strix::serve::Json;

const Json& require_field(const Json& obj, std::string_view key, std::string_view ctx) {
    if (!obj.is_object()) {
        throw std::runtime_error(std::string(ctx) + ": expected JSON object");
    }
    const Json* v = obj.find(key);
    if (!v) {
        throw std::runtime_error(std::string(ctx) + ": missing required field '" + std::string(key) + "'");
    }
    return *v;
}

std::string require_string(const Json& obj, std::string_view key, std::string_view ctx) {
    const Json& v = require_field(obj, key, ctx);
    if (!v.is_string()) {
        throw std::runtime_error(std::string(ctx) + "." + std::string(key) + ": expected string");
    }
    return v.as_string();
}

std::string optional_string(const Json& obj, std::string_view key, std::string_view ctx, std::string fallback = {}) {
    const Json* v = obj.find(key);
    if (!v || v->is_null()) return fallback;
    if (!v->is_string()) {
        throw std::runtime_error(std::string(ctx) + "." + std::string(key) + ": expected string");
    }
    return v->as_string();
}

bool require_bool(const Json& obj, std::string_view key, std::string_view ctx) {
    const Json& v = require_field(obj, key, ctx);
    if (!v.is_bool()) {
        throw std::runtime_error(std::string(ctx) + "." + std::string(key) + ": expected boolean");
    }
    return v.as_bool();
}

bool optional_bool(const Json& obj, std::string_view key, std::string_view ctx, bool fallback) {
    const Json* v = obj.find(key);
    if (!v || v->is_null()) return fallback;
    if (!v->is_bool()) {
        throw std::runtime_error(std::string(ctx) + "." + std::string(key) + ": expected boolean");
    }
    return v->as_bool();
}

std::uint32_t as_u32(const Json& v, std::string_view label) {
    if (!v.is_number()) {
        throw std::runtime_error(std::string(label) + ": expected unsigned integer");
    }
    const std::string& src = v.number_source();
    if (src.empty() || !std::all_of(src.begin(), src.end(), [](unsigned char c) { return c >= '0' && c <= '9'; })) {
        throw std::runtime_error(std::string(label) + ": expected unsigned integer, got '" + src + "'");
    }
    const std::int64_t val = v.as_int();
    if (val < 0 || val > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error(std::string(label) + ": integer out of uint32 range");
    }
    return static_cast<std::uint32_t>(val);
}

std::uint32_t require_u32(const Json& obj, std::string_view key, std::string_view ctx) {
    return as_u32(require_field(obj, key, ctx), std::string(ctx) + "." + std::string(key));
}

std::uint32_t optional_u32(const Json& obj, std::string_view key, std::string_view ctx, std::uint32_t fallback = 0) {
    const Json* v = obj.find(key);
    if (!v || v->is_null()) return fallback;
    return as_u32(*v, std::string(ctx) + "." + std::string(key));
}

double require_double(const Json& obj, std::string_view key, std::string_view ctx) {
    const Json& v = require_field(obj, key, ctx);
    if (!v.is_number()) {
        throw std::runtime_error(std::string(ctx) + "." + std::string(key) + ": expected number");
    }
    return v.as_double();
}

double optional_double(const Json& obj, std::string_view key, std::string_view ctx, double fallback = 0.0) {
    const Json* v = obj.find(key);
    if (!v || v->is_null()) return fallback;
    if (!v->is_number()) {
        throw std::runtime_error(std::string(ctx) + "." + std::string(key) + ": expected number");
    }
    return v->as_double();
}

std::vector<std::string> require_string_array(const Json& obj, std::string_view key, std::string_view ctx) {
    const Json& v = require_field(obj, key, ctx);
    if (!v.is_array()) {
        throw std::runtime_error(std::string(ctx) + "." + std::string(key) + ": expected array of strings");
    }
    std::vector<std::string> out;
    out.reserve(v.as_array().size());
    for (const Json& elem : v.as_array()) {
        if (!elem.is_string()) {
            throw std::runtime_error(std::string(ctx) + "." + std::string(key) + ": array element must be string");
        }
        out.push_back(elem.as_string());
    }
    return out;
}

std::vector<std::uint32_t> require_u32_array(const Json& obj, std::string_view key, std::string_view ctx) {
    const Json& v = require_field(obj, key, ctx);
    if (!v.is_array()) {
        throw std::runtime_error(std::string(ctx) + "." + std::string(key) + ": expected array of integers");
    }
    std::vector<std::uint32_t> out;
    out.reserve(v.as_array().size());
    const std::string label = std::string(ctx) + "." + std::string(key);
    for (const Json& elem : v.as_array()) {
        out.push_back(as_u32(elem, label));
    }
    return out;
}

std::vector<std::uint32_t> optional_u32_or_array(const Json& obj, std::string_view key, std::string_view ctx) {
    const Json* v = obj.find(key);
    if (!v || v->is_null()) return {};
    const std::string label = std::string(ctx) + "." + std::string(key);
    if (v->is_number()) return {as_u32(*v, label)};
    if (v->is_array()) {
        std::vector<std::uint32_t> out;
        out.reserve(v->as_array().size());
        for (const Json& elem : v->as_array()) {
            out.push_back(as_u32(elem, label));
        }
        return out;
    }
    throw std::runtime_error(label + ": expected integer or array of integers");
}

}  // namespace

std::uint32_t GlmLoopTextConfig::count_indexer_type(std::string_view kind) const noexcept {
    return static_cast<std::uint32_t>(std::count(indexer_types.begin(), indexer_types.end(), kind));
}

std::uint32_t GlmLoopTextConfig::count_mlp_layer_type(std::string_view kind) const noexcept {
    return static_cast<std::uint32_t>(std::count(mlp_layer_types.begin(), mlp_layer_types.end(), kind));
}

GlmLoopConfig parse_glm_loop_config(std::string_view json_text) {
    Json root;
    try {
        root = strix::serve::parse_json_unique(json_text);
    } catch (const strix::serve::JsonError& err) {
        throw std::runtime_error(std::string("glm_loop config JSON parse error: ") + err.what());
    }
    if (!root.is_object()) {
        throw std::runtime_error("glm_loop config: root must be a JSON object");
    }

    GlmLoopConfig cfg;
    cfg.architectures = require_string_array(root, "architectures", "root");
    cfg.model_type = require_string(root, "model_type", "root");
    cfg.transformers_version = optional_string(root, "transformers_version", "root");
    cfg.tie_word_embeddings = optional_bool(root, "tie_word_embeddings", "root", false);
    cfg.eos_token_id = optional_u32_or_array(root, "eos_token_id", "root");

    cfg.image_start_token_id = optional_u32(root, "image_start_token_id", "root");
    cfg.image_end_token_id = optional_u32(root, "image_end_token_id", "root");
    cfg.image_token_id = optional_u32(root, "image_token_id", "root");
    cfg.video_start_token_id = optional_u32(root, "video_start_token_id", "root");
    cfg.video_end_token_id = optional_u32(root, "video_end_token_id", "root");
    cfg.video_token_id = optional_u32(root, "video_token_id", "root");

    // text_config
    const Json& tc = require_field(root, "text_config", "root");
    auto& t = cfg.text;
    t.model_type = require_string(tc, "model_type", "text_config");
    t.dtype = optional_string(tc, "dtype", "text_config");
    t.hidden_act = optional_string(tc, "hidden_act", "text_config", "silu");
    t.attention_bias = optional_bool(tc, "attention_bias", "text_config", false);
    t.attention_dropout = optional_double(tc, "attention_dropout", "text_config", 0.0);
    t.tie_word_embeddings = optional_bool(tc, "tie_word_embeddings", "text_config", cfg.tie_word_embeddings);
    t.eos_token_id = optional_u32_or_array(tc, "eos_token_id", "text_config");
    t.pad_token_id = optional_u32(tc, "pad_token_id", "text_config");
    t.vocab_size = require_u32(tc, "vocab_size", "text_config");
    t.max_position_embeddings = require_u32(tc, "max_position_embeddings", "text_config");

    t.num_hidden_layers = require_u32(tc, "num_hidden_layers", "text_config");
    t.hidden_size = require_u32(tc, "hidden_size", "text_config");
    t.intermediate_size = require_u32(tc, "intermediate_size", "text_config");
    t.first_k_dense_replace = require_u32(tc, "first_k_dense_replace", "text_config");
    t.num_nextn_predict_layers = optional_u32(tc, "num_nextn_predict_layers", "text_config");
    t.rms_norm_eps = require_double(tc, "rms_norm_eps", "text_config");

    t.loop_prelude_layers = require_u32(tc, "loop_prelude_layers", "text_config");
    t.loop_layers = require_u32(tc, "loop_layers", "text_config");
    t.loop_coda_layers = require_u32(tc, "loop_coda_layers", "text_config");
    t.loop_cycles = require_u32(tc, "loop_cycles", "text_config");
    t.loop_swa_window = optional_u32(tc, "loop_swa_window", "text_config");

    t.num_attention_heads = require_u32(tc, "num_attention_heads", "text_config");
    t.num_key_value_heads = require_u32(tc, "num_key_value_heads", "text_config");
    t.q_lora_rank = require_u32(tc, "q_lora_rank", "text_config");
    t.kv_lora_rank = require_u32(tc, "kv_lora_rank", "text_config");
    t.qk_head_dim = require_u32(tc, "qk_head_dim", "text_config");
    t.qk_nope_head_dim = require_u32(tc, "qk_nope_head_dim", "text_config");
    t.qk_rope_head_dim = require_u32(tc, "qk_rope_head_dim", "text_config");
    t.v_head_dim = require_u32(tc, "v_head_dim", "text_config");

    t.index_n_heads = require_u32(tc, "index_n_heads", "text_config");
    t.index_head_dim = require_u32(tc, "index_head_dim", "text_config");
    t.index_topk = require_u32(tc, "index_topk", "text_config");
    t.indexer_rope_interleave = optional_bool(tc, "indexer_rope_interleave", "text_config", true);
    t.index_share_for_mtp_iteration = optional_bool(tc, "index_share_for_mtp_iteration", "text_config", false);
    t.indexer_types = require_string_array(tc, "indexer_types", "text_config");

    t.layer_types = require_string_array(tc, "layer_types", "text_config");
    t.mlp_layer_types = require_string_array(tc, "mlp_layer_types", "text_config");

    t.moe_intermediate_size = require_u32(tc, "moe_intermediate_size", "text_config");
    t.moe_router_dtype = optional_string(tc, "moe_router_dtype", "text_config");
    t.n_group = optional_u32(tc, "n_group", "text_config", 1);
    t.topk_group = optional_u32(tc, "topk_group", "text_config", 1);
    t.n_routed_experts = require_u32(tc, "n_routed_experts", "text_config");
    t.n_shared_experts = optional_u32(tc, "n_shared_experts", "text_config", 0);
    t.num_experts_per_tok = require_u32(tc, "num_experts_per_tok", "text_config");
    t.norm_topk_prob = optional_bool(tc, "norm_topk_prob", "text_config", false);
    t.routed_scaling_factor = optional_double(tc, "routed_scaling_factor", "text_config", 1.0);
    t.scoring_func = optional_string(tc, "scoring_func", "text_config");
    t.topk_method = optional_string(tc, "topk_method", "text_config");

    t.rope_interleave = optional_bool(tc, "rope_interleave", "text_config", true);
    const Json& rp = require_field(tc, "rope_parameters", "text_config");
    if (!rp.is_object()) {
        throw std::runtime_error("text_config.rope_parameters: expected object");
    }
    t.rope.rope_type = optional_string(rp, "rope_type", "text_config.rope_parameters", "default");
    t.rope.rope_theta = require_double(rp, "rope_theta", "text_config.rope_parameters");
    t.rope.partial_rotary_factor =
        optional_double(rp, "partial_rotary_factor", "text_config.rope_parameters", 1.0);
    if (const Json* m = rp.find("mrope_section"); m && !m->is_null()) {
        t.rope.mrope_section = require_u32_array(rp, "mrope_section", "text_config.rope_parameters");
    }

    // vision_config (optional in case a text-only fixture omits or nulls it, validated if present)
    if (const Json* vc = root.find("vision_config"); vc && !vc->is_null()) {
        if (!vc->is_object()) {
            throw std::runtime_error("vision_config: expected object or null");
        }
        auto& v = cfg.vision;
        v.present = true;
        v.model_type = require_string(*vc, "model_type", "vision_config");
        v.hidden_act = optional_string(*vc, "hidden_act", "vision_config", "silu");
        v.attention_bias = optional_bool(*vc, "attention_bias", "vision_config", false);
        v.attention_dropout = optional_double(*vc, "attention_dropout", "vision_config", 0.0);
        v.depth = require_u32(*vc, "depth", "vision_config");
        v.hidden_size = require_u32(*vc, "hidden_size", "vision_config");
        v.intermediate_size = require_u32(*vc, "intermediate_size", "vision_config");
        v.num_heads = require_u32(*vc, "num_heads", "vision_config");
        v.image_size = require_u32(*vc, "image_size", "vision_config");
        v.in_channels = require_u32(*vc, "in_channels", "vision_config");
        v.patch_size = require_u32(*vc, "patch_size", "vision_config");
        v.temporal_patch_size = optional_u32(*vc, "temporal_patch_size", "vision_config", 1);
        v.spatial_merge_size = optional_u32(*vc, "spatial_merge_size", "vision_config", 1);
        v.out_hidden_size = require_u32(*vc, "out_hidden_size", "vision_config");
        v.projection_intermediate_size = require_u32(*vc, "projection_intermediate_size", "vision_config");
        v.rms_norm_eps = require_double(*vc, "rms_norm_eps", "vision_config");
        v.initializer_range = optional_double(*vc, "initializer_range", "vision_config", 0.0);
    }

    // quantization_config (optional; null is treated as absent)
    if (const Json* qc = root.find("quantization_config"); qc && !qc->is_null()) {
        if (!qc->is_object()) {
            throw std::runtime_error("quantization_config: expected object or null");
        }
        auto& q = cfg.quantization;
        q.present = true;
        q.quant_method = optional_string(*qc, "quant_method", "quantization_config");
        q.fmt = optional_string(*qc, "fmt", "quantization_config");
        q.scale_fmt = optional_string(*qc, "scale_fmt", "quantization_config");
        q.activation_scheme = optional_string(*qc, "activation_scheme", "quantization_config");
        if (const Json* wb = qc->find("weight_block_size"); wb && !wb->is_null()) {
            q.weight_block_size = require_u32_array(*qc, "weight_block_size", "quantization_config");
        }
        if (const Json* skip = qc->find("modules_to_not_convert"); skip && !skip->is_null()) {
            q.modules_to_not_convert =
                require_string_array(*qc, "modules_to_not_convert", "quantization_config");
        }
    }

    return cfg;
}

std::vector<std::string> validate_glm_loop_config(const GlmLoopConfig& cfg) {
    std::vector<std::string> errors;
    auto err = [&](std::string msg) { errors.push_back(std::move(msg)); };

    if (cfg.model_type != "glm_loop") {
        err("model_type must be 'glm_loop', got '" + cfg.model_type + "'");
    }
    if (std::find(cfg.architectures.begin(), cfg.architectures.end(), "GlmLoopForConditionalGeneration") ==
        cfg.architectures.end()) {
        err("architectures must contain 'GlmLoopForConditionalGeneration'");
    }

    const auto& t = cfg.text;
    if (t.model_type != "glm_loop_text") {
        err("text_config.model_type must be 'glm_loop_text', got '" + t.model_type + "'");
    }
    if (t.num_hidden_layers == 0) err("text_config.num_hidden_layers must be > 0");
    if (t.hidden_size == 0) err("text_config.hidden_size must be > 0");
    if (t.vocab_size == 0) err("text_config.vocab_size must be > 0");
    if (t.intermediate_size == 0) err("text_config.intermediate_size must be > 0");
    if (t.rms_norm_eps <= 0.0) err("text_config.rms_norm_eps must be > 0");

    // Currently only single-layer MTP (layer id == num_hidden_layers) is supported;
    // extend this bound and mtp_layer_id() if multi-token MTP checkpoints appear.
    if (t.num_nextn_predict_layers > 1) {
        err("text_config.num_nextn_predict_layers must be <= 1, got " +
            std::to_string(t.num_nextn_predict_layers));
    }

    // Loop topology checks
    const std::uint64_t seg_sum =
        std::uint64_t{t.loop_prelude_layers} + t.loop_layers + t.loop_coda_layers;
    if (seg_sum != t.num_hidden_layers) {
        err("loop_prelude_layers + loop_layers + loop_coda_layers (" + std::to_string(seg_sum) +
            ") must equal num_hidden_layers (" + std::to_string(t.num_hidden_layers) + ")");
    }
    if (t.loop_cycles == 0) {
        err("loop_cycles must be >= 1");
    } else if (t.loop_layers == 0 && t.loop_cycles > 1) {
        err("loop_layers must be > 0 when loop_cycles > 1");
    } else if (t.loop_cycles > 1 && t.loop_swa_window == 0) {
        err("loop_swa_window must be > 0 when loop_cycles > 1");
    }
    if (t.effective_layers() > std::numeric_limits<std::uint32_t>::max()) {
        err("effective_layers overflows uint32");
    }
    if (seg_sum == t.num_hidden_layers &&
        !t.loop_plan(strix::core::LoopKv::per_pass).valid()) {
        err("derived strix::core::LoopPlan is invalid");
    }

    // Per-layer schedules
    if (t.layer_types.size() != t.num_hidden_layers) {
        err("layer_types length must equal num_hidden_layers");
    } else {
        for (std::size_t i = 0; i < t.layer_types.size(); ++i) {
            if (t.layer_types[i] != "indexed_attention") {
                err("layer_types[" + std::to_string(i) + "] must be 'indexed_attention', got '" +
                    t.layer_types[i] + "'");
                break;
            }
        }
    }

    if (t.indexer_types.size() != t.num_hidden_layers) {
        err("indexer_types length must equal num_hidden_layers");
    } else {
        for (std::size_t i = 0; i < t.indexer_types.size(); ++i) {
            const auto& kind = t.indexer_types[i];
            if (kind != "full" && kind != "shared") {
                err("indexer_types[" + std::to_string(i) + "] must be 'full' or 'shared', got '" + kind + "'");
                break;
            }
        }
        if (!t.indexer_types.empty() && t.indexer_types[0] != "full") {
            err("indexer_types[0] must be 'full'");
        }
        const std::uint64_t ls = t.loop_start();
        const std::uint64_t le = std::uint64_t{t.loop_prelude_layers} + t.loop_layers;
        if (ls < t.indexer_types.size() && t.indexer_types[ls] != "full") {
            err("indexer_types[loop_start] (" + std::to_string(ls) + ") must be 'full'");
        }
        if (le < t.indexer_types.size() && t.indexer_types[le] != "full") {
            err("indexer_types[loop_end] (" + std::to_string(le) + ") must be 'full'");
        }
    }

    if (t.mlp_layer_types.size() != t.num_hidden_layers) {
        err("mlp_layer_types length must equal num_hidden_layers");
    } else {
        if (t.first_k_dense_replace > t.num_hidden_layers) {
            err("first_k_dense_replace exceeds num_hidden_layers");
        }
        for (std::size_t i = 0; i < t.mlp_layer_types.size(); ++i) {
            const auto& kind = t.mlp_layer_types[i];
            if (kind != "dense" && kind != "sparse") {
                err("mlp_layer_types[" + std::to_string(i) + "] must be 'dense' or 'sparse', got '" + kind + "'");
                break;
            }
            const bool expect_dense = i < t.first_k_dense_replace;
            if ((kind == "dense") != expect_dense) {
                err("mlp_layer_types[" + std::to_string(i) + "] disagrees with first_k_dense_replace");
                break;
            }
        }
    }

    // MLA dimensions
    if (t.num_attention_heads == 0) err("num_attention_heads must be > 0");
    if (t.num_key_value_heads == 0) err("num_key_value_heads must be > 0");
    if (t.q_lora_rank == 0 || t.kv_lora_rank == 0) err("q_lora_rank and kv_lora_rank must be > 0");
    if (std::uint64_t{t.qk_nope_head_dim} + t.qk_rope_head_dim != t.qk_head_dim) {
        err("qk_nope_head_dim + qk_rope_head_dim must equal qk_head_dim");
    }
    if (t.qk_rope_head_dim % 2 != 0) err("qk_rope_head_dim must be even");
    if (t.v_head_dim == 0) err("v_head_dim must be > 0");

    // Indexer dimensions
    if (t.index_n_heads == 0 || t.index_head_dim == 0 || t.index_topk == 0) {
        err("index_n_heads, index_head_dim, and index_topk must be > 0");
    }

    // MoE dimensions
    if (t.n_routed_experts == 0) err("n_routed_experts must be > 0");
    if (t.num_experts_per_tok == 0 || t.num_experts_per_tok > t.n_routed_experts) {
        err("num_experts_per_tok must be in [1, n_routed_experts]");
    }
    if (t.n_group > 0 && t.topk_group > t.n_group) {
        err("topk_group must be <= n_group");
    }
    if (t.moe_intermediate_size == 0) err("moe_intermediate_size must be > 0");
    if (t.scoring_func.empty()) err("text_config.scoring_func must be non-empty");
    if (t.topk_method.empty()) err("text_config.topk_method must be non-empty");

    // RoPE / MRoPE checks
    if (!(t.rope.rope_theta > 0.0)) {
        err("text_config.rope_parameters.rope_theta must be > 0");
    }
    if (!(t.rope.partial_rotary_factor > 0.0 && t.rope.partial_rotary_factor <= 1.0)) {
        err("text_config.rope_parameters.partial_rotary_factor must be in (0, 1]");
    }
    if (t.rope.mrope_section.empty()) {
        err("text_config.rope_parameters.mrope_section must be non-empty");
    } else {
        std::uint64_t mrope_sum = 0;
        for (std::uint32_t s : t.rope.mrope_section) mrope_sum += s;
        if (mrope_sum * 2 != t.qk_rope_head_dim) {
            err("2 * sum(mrope_section) must equal qk_rope_head_dim");
        }
    }

    // Vision config checks (when present)
    if (cfg.vision.present) {
        const auto& v = cfg.vision;
        if (v.model_type != "glm_loop_vision") {
            err("vision_config.model_type must be 'glm_loop_vision', got '" + v.model_type + "'");
        }
        if (v.depth == 0 || v.hidden_size == 0 || v.num_heads == 0) {
            err("vision_config depth, hidden_size, and num_heads must be > 0");
        } else if (v.hidden_size % v.num_heads != 0) {
            err("vision_config.hidden_size must be divisible by num_heads");
        }
        if (v.patch_size == 0 || v.image_size == 0 || v.image_size % v.patch_size != 0) {
            err("vision_config.image_size must be a positive multiple of patch_size");
        }
        if (v.out_hidden_size != t.hidden_size) {
            err("vision_config.out_hidden_size must equal text_config.hidden_size");
        }
    }

    // MXFP8 quantization config checks (when present)
    if (cfg.quantization.present && cfg.quantization.quant_method == "mxfp8") {
        const auto& q = cfg.quantization;
        if (q.fmt != "e4m3") {
            err("quantization_config.fmt must be 'e4m3' for mxfp8, got '" + q.fmt + "'");
        }
        if (q.scale_fmt != "ue8m0") {
            err("quantization_config.scale_fmt must be 'ue8m0' for mxfp8, got '" + q.scale_fmt + "'");
        }
        if (q.weight_block_size.size() != 2 || q.weight_block_size[0] != 1 || q.weight_block_size[1] != 32) {
            err("quantization_config.weight_block_size must be [1, 32] for mxfp8");
        }
    }

    return errors;
}

GlmLoopConfig load_glm_loop_config(std::string_view json_text) {
    GlmLoopConfig cfg = parse_glm_loop_config(json_text);
    const std::vector<std::string> errors = validate_glm_loop_config(cfg);
    if (!errors.empty()) {
        std::ostringstream oss;
        oss << "invalid glm_loop config:";
        for (const auto& e : errors) oss << "\n  - " << e;
        throw std::runtime_error(oss.str());
    }
    return cfg;
}

}  // namespace strix::glm::loop
