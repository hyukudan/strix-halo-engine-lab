#include "strix/nemotron_cascade3/config.hpp"

#include "strix/weight/gguf_metadata.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "../core/dense_linear.hpp"

namespace strix::nemotron_cascade3 {
namespace {

[[noreturn]] void bad(const std::string& key, const std::string& why) {
    throw std::invalid_argument("nemotron_cascade3: " + key + ": " + why);
}

std::uint32_t req_u32(const gguf::FileInfo& info, const std::string& key, std::uint32_t min_val = 1U) {
    const auto* e = info.find_metadata(key);
    if (e == nullptr) bad(key, "missing");
    const auto value = weight::gguf_u32(e, min_val);
    if (!value) bad(key, "not a valid 32-bit integer");
    return *value;
}

std::uint32_t opt_u32(const gguf::FileInfo& info, const std::string& key, std::uint32_t fallback,
                      std::uint32_t min_val = 0U) {
    const auto* e = info.find_metadata(key);
    if (e == nullptr) return fallback;
    const auto value = weight::gguf_u32(e, min_val);
    if (!value) bad(key, "not a valid 32-bit integer");
    return *value;
}

double req_real(const gguf::FileInfo& info, const std::string& key) {
    const auto* e = info.find_metadata(key);
    if (e == nullptr) bad(key, "missing");
    if (!e->floating_value.has_value() || !(*e->floating_value > 0.0) || !std::isfinite(*e->floating_value))
        bad(key, "not a positive finite float");
    return *e->floating_value;
}

double opt_real(const gguf::FileInfo& info, const std::string& key, double fallback) {
    const auto* e = info.find_metadata(key);
    if (e == nullptr) return fallback;
    if (!e->floating_value.has_value() || !(*e->floating_value > 0.0) || !std::isfinite(*e->floating_value))
        bad(key, "not a positive finite float");
    return *e->floating_value;
}

bool opt_bool(const gguf::FileInfo& info, const std::string& key, bool fallback) {
    const auto* e = info.find_metadata(key);
    if (e == nullptr) return fallback;
    if (e->boolean_value.has_value()) return *e->boolean_value;
    if (e->unsigned_value.has_value() && (*e->unsigned_value == 0ULL || *e->unsigned_value == 1ULL))
        return *e->unsigned_value != 0ULL;
    bad(key, "not a boolean");
}

}  // namespace

PatternSummary parse_hybrid_pattern(std::string_view pattern, std::uint32_t expected_layers) {
    if (pattern.empty()) bad("hybrid_override_pattern", "must not be empty");
    if (expected_layers != 0U && pattern.size() != expected_layers) {
        bad("hybrid_override_pattern", "length " + std::to_string(pattern.size()) +
                                           " does not match layer count " + std::to_string(expected_layers));
    }
    PatternSummary out;
    out.kinds.reserve(pattern.size());
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        const char ch = pattern[i];
        const auto layer = static_cast<std::uint32_t>(i);
        if (ch == 'M') {
            out.kinds.push_back(LayerKind::mamba2);
            out.mamba_layers.push_back(layer);
        } else if (ch == 'E') {
            out.kinds.push_back(LayerKind::moe);
            out.moe_layers.push_back(layer);
        } else if (ch == '*') {
            out.kinds.push_back(LayerKind::attention);
            out.attention_layers.push_back(layer);
        } else {
            bad("hybrid_override_pattern", std::string("unsupported layer character '") + ch + "' at index " +
                                               std::to_string(i) + " (expected M, E, or *)");
        }
    }
    return out;
}

LayerKind Config::kind(std::uint32_t layer) const {
    if (layer >= hybrid_override_pattern.size()) {
        throw std::out_of_range("nemotron_cascade3: layer index " + std::to_string(layer) + " out of range");
    }
    const char ch = hybrid_override_pattern[layer];
    if (ch == 'M') return LayerKind::mamba2;
    if (ch == 'E') return LayerKind::moe;
    if (ch == '*') return LayerKind::attention;
    bad("hybrid_override_pattern", std::string("unsupported layer character '") + ch + "'");
}

void validate_config(const Config& c) {
    if (c.layers == 0U || c.hidden == 0U || c.vocab == 0U || c.vocab > 0x7FFFFFFFU || c.context == 0U)
        bad("dims", "backbone dimensions must be positive and vocab must fit signed 32-bit");
    if (!(c.rms_eps > 0.0f) || !std::isfinite(c.rms_eps)) bad("rms_eps", "must be positive finite");
    const auto pat = parse_hybrid_pattern(c.hybrid_override_pattern, c.layers);
    if (pat.mamba_count() > 0U) {
        if (c.mamba_num_heads == 0U || c.mamba_head_dim == 0U || c.ssm_state_size == 0U || c.n_groups == 0U ||
            c.conv_kernel == 0U || c.chunk_size == 0U)
            bad("mamba2", "mamba dimensions must be positive");
        if (c.mamba_num_heads % c.n_groups != 0U) bad("mamba2.n_groups", "must divide mamba_num_heads");
        const std::uint64_t d_inner = static_cast<std::uint64_t>(c.mamba_num_heads) * c.mamba_head_dim;
        const std::uint64_t conv_ch = d_inner + 2ULL * c.n_groups * c.ssm_state_size;
        const std::uint64_t in_proj = d_inner + conv_ch + c.mamba_num_heads;
        if (in_proj > std::numeric_limits<std::uint32_t>::max()) bad("mamba2", "projection width overflow");
    }
    if (pat.moe_count() > 0U) {
        if (c.n_routed_experts == 0U || c.num_experts_per_tok == 0U ||
            c.num_experts_per_tok > c.n_routed_experts || c.moe_intermediate_size == 0U)
            bad("moe", "invalid expert counts or intermediate size");
        if (c.n_group == 0U || c.topk_group == 0U || c.topk_group > c.n_group ||
            c.n_routed_experts % c.n_group != 0U)
            bad("moe.n_group", "invalid router group geometry");
        if (!(c.routed_scaling_factor > 0.0f) || !std::isfinite(c.routed_scaling_factor))
            bad("moe.routed_scaling_factor", "must be positive finite");
        if (c.n_shared_experts > 0U && c.shared_intermediate_size == 0U)
            bad("moe.shared_intermediate_size", "must be positive when shared experts are present");
    }
    if (pat.attention_count() > 0U) {
        if (c.num_attention_heads == 0U || c.num_key_value_heads == 0U || c.head_dim == 0U)
            bad("attention", "head counts and head_dim must be positive");
        if (c.num_attention_heads % c.num_key_value_heads != 0U)
            bad("attention.num_key_value_heads", "must divide num_attention_heads");
        if (c.rotary_dim > c.head_dim || (c.rotary_dim % 2U) != 0U)
            bad("attention.rotary_dim", "must be even and <= head_dim");
        const std::uint64_t q_w = static_cast<std::uint64_t>(c.num_attention_heads) * c.head_dim;
        if (q_w > std::numeric_limits<std::uint32_t>::max()) bad("attention", "query width overflow");
    }
}

Config config_from_gguf(const gguf::FileInfo& info) {
    const auto* arch_entry = info.find_metadata("general.architecture");
    if (arch_entry == nullptr || !arch_entry->string_value.has_value())
        bad("general.architecture", "missing");
    const std::string& arch = *arch_entry->string_value;
    if (arch != kGgufArchitecture && arch != kHfModelType) {
        bad("general.architecture", std::string("expected \"") + kGgufArchitecture + "\" or \"" + kHfModelType + "\"");
    }
    const std::string p = arch + ".";
    Config c;
    c.layers = req_u32(info, p + "block_count");
    c.hidden = req_u32(info, p + "embedding_length");
    c.context = req_u32(info, p + "context_length");
    c.rms_eps = static_cast<float>(req_real(info, p + "attention.layer_norm_rms_epsilon"));

    const auto* pat_entry = info.find_metadata(p + "hybrid_override_pattern");
    if (pat_entry == nullptr) pat_entry = info.find_metadata(p + "ssm.hybrid_override_pattern");
    if (pat_entry != nullptr) {
        if (!pat_entry->string_value.has_value()) bad(p + "hybrid_override_pattern", "must be a string");
        c.hybrid_override_pattern = *pat_entry->string_value;
    } else if (c.layers != c.hybrid_override_pattern.size()) {
        bad(p + "hybrid_override_pattern", "missing for non-default block_count");
    }
    const auto pat = parse_hybrid_pattern(c.hybrid_override_pattern, c.layers);

    if (pat.mamba_count() > 0U) {
        c.conv_kernel = req_u32(info, p + "ssm.conv_kernel");
        c.ssm_state_size = req_u32(info, p + "ssm.state_size");
        c.n_groups = req_u32(info, p + "ssm.group_count");
        c.mamba_num_heads = req_u32(info, p + "ssm.time_step_rank");
        const auto inner = req_u32(info, p + "ssm.inner_size");
        if (inner % c.mamba_num_heads != 0U) bad(p + "ssm.inner_size", "must be a multiple of time_step_rank");
        c.mamba_head_dim = inner / c.mamba_num_heads;
        c.conv_bias = opt_bool(info, p + "ssm.conv_bias", c.conv_bias);
        c.norm_before_gate = opt_bool(info, p + "ssm.norm_before_gate", c.norm_before_gate);
        c.chunk_size = opt_u32(info, p + "ssm.chunk_size", c.chunk_size, 1U);
    }

    if (pat.moe_count() > 0U) {
        c.n_routed_experts = req_u32(info, p + "expert_count");
        c.num_experts_per_tok = req_u32(info, p + "expert_used_count");
        c.moe_intermediate_size = req_u32(info, p + "expert_feed_forward_length");
        c.n_shared_experts = opt_u32(info, p + "expert_shared_count", c.n_shared_experts, 0U);
        if (c.n_shared_experts > 0U) {
            c.shared_intermediate_size = opt_u32(info, p + "expert_shared_feed_forward_length",
                                                 c.shared_intermediate_size, 1U);
        }
        c.routed_scaling_factor = static_cast<float>(opt_real(info, p + "expert_weights_scale",
                                                              c.routed_scaling_factor));
        c.norm_topk_prob = opt_bool(info, p + "expert_weights_norm", c.norm_topk_prob);
    }

    if (pat.attention_count() > 0U) {
        c.num_attention_heads = req_u32(info, p + "attention.head_count");
        c.num_key_value_heads = req_u32(info, p + "attention.head_count_kv");
        c.head_dim = req_u32(info, p + "attention.key_length");
        if (opt_u32(info, p + "attention.value_length", c.head_dim, 1U) != c.head_dim)
            bad(p + "attention.value_length", "must equal key_length");
        c.rotary_dim = opt_u32(info, p + "rope.dimension_count", 0U, 0U);
    }

    c.tie_word_embeddings = opt_bool(info, p + "tie_word_embeddings", c.tie_word_embeddings);

    for (const auto& t : info.tensors) {
        if (t.name == "token_embd.weight") {
            if (t.dimensions.size() != 2 || t.dimensions[0] != c.hidden)
                bad("token_embd.weight", "shape must be [hidden, vocab]");
            if (t.dimensions[1] == 0 || t.dimensions[1] > 0x7FFFFFFFULL)
                bad("token_embd.weight", "vocabulary must fit a positive signed index");
            c.vocab = static_cast<std::uint32_t>(t.dimensions[1]);
            validate_config(c);
            return c;
        }
    }
    bad("token_embd.weight", "missing");
}

void validate_backend(const Config& c, std::uint32_t max_positions) {
    validate_config(c);
    if (!max_positions || c.layers > 128U) bad("backend", "unsupported capacity or layer count");
    const auto pat = c.pattern();
    if (pat.attention_count() > 0U) {
        if (c.rotary_dim != 0U || c.qk_norm || c.attention_output_gate)
            bad("backend", "Cascade-3 attention contract requires NoPE without QK-norm or output gate");
        (void)core::checked_product({c.num_key_value_heads, max_positions, c.head_dim, 2U, 2U});
    }
    if (pat.mamba_count() > 0U) {
        if (c.conv_kernel != 4U || c.norm_before_gate)
            bad("backend", "Cascade-3 Mamba-2 contract requires conv_kernel=4 and norm_before_gate=false");
        (void)core::checked_product({c.mamba_num_heads, c.mamba_head_dim, c.ssm_state_size, 4U});
    }
    for (const auto& spec : expected_tensors(c)) {
        std::size_t elements = 1;
        for (const auto d : spec.dimensions)
            elements = core::checked_product({elements, static_cast<std::size_t>(d)});
        (void)core::checked_product({elements, 4U});
    }
}

std::vector<TensorSpec> expected_tensors(const Config& c) {
    validate_config(c);
    std::vector<TensorSpec> out;
    const std::uint64_t H = c.hidden;
    auto mat = [&](std::string n, std::vector<std::uint64_t> dims) {
        out.push_back({std::move(n), std::move(dims), true});
    };
    auto vec = [&](std::string n, std::vector<std::uint64_t> dims) {
        out.push_back({std::move(n), std::move(dims), false});
    };

    mat("token_embd.weight", {H, c.vocab});
    vec("output_norm.weight", {H});
    if (!c.tie_word_embeddings) mat("output.weight", {H, c.vocab});

    const auto pat = c.pattern();
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        const std::string b = "blk." + std::to_string(l);
        vec(b + ".attn_norm.weight", {H});
        switch (pat.kinds[l]) {
        case LayerKind::mamba2:
            mat(b + ".ssm_in.weight", {H, c.mamba_in_proj_width()});
            vec(b + ".ssm_conv1d.weight", {c.conv_kernel, c.mamba_conv_channels()});
            if (c.conv_bias) vec(b + ".ssm_conv1d.bias", {c.mamba_conv_channels()});
            vec(b + ".ssm_dt.bias", {c.mamba_num_heads});
            vec(b + ".ssm_a", {c.mamba_num_heads});
            vec(b + ".ssm_d", {c.mamba_num_heads});
            vec(b + ".ssm_norm.weight", {c.mamba_d_inner()});
            mat(b + ".ssm_out.weight", {c.mamba_d_inner(), H});
            break;
        case LayerKind::moe:
            mat(b + ".ffn_gate_inp.weight", {H, c.n_routed_experts});
            vec(b + ".exp_probs_b.bias", {c.n_routed_experts});
            mat(b + ".ffn_up_exps.weight", {H, c.moe_intermediate_size, c.n_routed_experts});
            mat(b + ".ffn_down_exps.weight", {c.moe_intermediate_size, H, c.n_routed_experts});
            if (c.n_shared_experts > 0U) {
                mat(b + ".ffn_up_shexp.weight", {H, c.shared_intermediate_size});
                mat(b + ".ffn_down_shexp.weight", {c.shared_intermediate_size, H});
            }
            break;
        case LayerKind::attention:
            mat(b + ".attn_q.weight", {H, c.attn_q_width()});
            mat(b + ".attn_k.weight", {H, c.attn_kv_width()});
            mat(b + ".attn_v.weight", {H, c.attn_kv_width()});
            mat(b + ".attn_output.weight", {c.attn_q_width(), H});
            break;
        }
    }
    return out;
}

std::vector<std::string> required_tensor_names(const Config& config) {
    std::vector<std::string> names;
    for (auto& spec : expected_tensors(config)) names.push_back(std::move(spec.name));
    return names;
}

}  // namespace strix::nemotron_cascade3
