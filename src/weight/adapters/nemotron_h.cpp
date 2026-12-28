#include "schema.hpp"
#include "strix/weight/nemotron_h_adapter.hpp"

#include <charconv>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace strix::weight {
namespace {

bool parse_nonneg_i32(std::string_view s, std::int32_t& out) noexcept {
    if (s.empty()) return false;
    for (const char c : s) {
        if (c < '0' || c > '9') return false;
    }
    std::int32_t val = 0;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), val);
    if (ec != std::errc{} || ptr != s.data() + s.size() || val < 0) return false;
    out = val;
    return true;
}

std::string blk_name(std::int32_t layer, std::string_view suffix) {
    return "blk." + std::to_string(layer) + "." + std::string(suffix);
}

std::optional<NemotronHCanonicalName> make_layer(std::int32_t layer, std::string_view gguf_suffix,
                                                 NemotronHComponent comp, Role role, std::int32_t expert = -1,
                                                 bool stacked = false) {
    return NemotronHCanonicalName{blk_name(layer, gguf_suffix), comp, role, layer, expert, stacked};
}

std::optional<NemotronHCanonicalName> parse_hf_layer(std::int32_t layer, std::string_view rest) {
    using C = NemotronHComponent;
    if (rest == "norm.weight") return make_layer(layer, "attn_norm.weight", C::layer_norm, Role::norm);
    if (!rest.starts_with("mixer.")) return std::nullopt;
    rest.remove_prefix(6);

    // Mamba-2 mixer
    if (rest == "in_proj.weight") return make_layer(layer, "ssm_in.weight", C::ssm_in, Role::dense_up);
    if (rest == "conv1d.weight") return make_layer(layer, "ssm_conv1d.weight", C::ssm_conv1d_weight, Role::auxiliary);
    if (rest == "conv1d.bias") return make_layer(layer, "ssm_conv1d.bias", C::ssm_conv1d_bias, Role::bias);
    if (rest == "dt_bias") return make_layer(layer, "ssm_dt.bias", C::ssm_dt_bias, Role::bias);
    if (rest == "A_log") return make_layer(layer, "ssm_a", C::ssm_a, Role::auxiliary);
    if (rest == "D") return make_layer(layer, "ssm_d", C::ssm_d, Role::auxiliary);
    if (rest == "norm.weight") return make_layer(layer, "ssm_norm.weight", C::ssm_norm, Role::norm);
    if (rest == "out_proj.weight") return make_layer(layer, "ssm_out.weight", C::ssm_out, Role::dense_down);

    // NoPE GQA Attention mixer
    if (rest == "q_proj.weight") return make_layer(layer, "attn_q.weight", C::attn_q, Role::attention_q);
    if (rest == "k_proj.weight") return make_layer(layer, "attn_k.weight", C::attn_k, Role::attention_k);
    if (rest == "v_proj.weight") return make_layer(layer, "attn_v.weight", C::attn_v, Role::attention_v);
    if (rest == "o_proj.weight") return make_layer(layer, "attn_output.weight", C::attn_o, Role::attention_o);

    // Unary ReLU^2 MoE mixer
    if (rest == "gate.weight") return make_layer(layer, "ffn_gate_inp.weight", C::moe_router, Role::router);
    if (rest == "gate.e_score_correction_bias")
        return make_layer(layer, "exp_probs_b.bias", C::moe_router_bias, Role::bias);
    if (rest == "shared_experts.up_proj.weight")
        return make_layer(layer, "ffn_up_shexp.weight", C::moe_shared_up, Role::dense_up);
    if (rest == "shared_experts.down_proj.weight")
        return make_layer(layer, "ffn_down_shexp.weight", C::moe_shared_down, Role::dense_down);
    if (rest.starts_with("experts.")) {
        rest.remove_prefix(8);
        const auto dot = rest.find('.');
        if (dot == std::string_view::npos) return std::nullopt;
        std::int32_t expert = -1;
        if (!parse_nonneg_i32(rest.substr(0, dot), expert)) return std::nullopt;
        const auto tail = rest.substr(dot + 1);
        if (tail == "up_proj.weight")
            return make_layer(layer, "ffn_up_exps.weight", C::moe_expert_up, Role::expert_up, expert, false);
        if (tail == "down_proj.weight")
            return make_layer(layer, "ffn_down_exps.weight", C::moe_expert_down, Role::expert_down, expert, false);
    }
    return std::nullopt;
}

std::optional<NemotronHCanonicalName> parse_gguf_layer(std::int32_t layer, std::string_view rest) {
    using C = NemotronHComponent;
    if (rest == "attn_norm.weight" || rest == "ffn_norm.weight")
        return make_layer(layer, "attn_norm.weight", C::layer_norm, Role::norm);

    // Mamba-2
    if (rest == "ssm_in.weight") return make_layer(layer, "ssm_in.weight", C::ssm_in, Role::dense_up);
    if (rest == "ssm_conv1d.weight")
        return make_layer(layer, "ssm_conv1d.weight", C::ssm_conv1d_weight, Role::auxiliary);
    if (rest == "ssm_conv1d.bias") return make_layer(layer, "ssm_conv1d.bias", C::ssm_conv1d_bias, Role::bias);
    if (rest == "ssm_dt.bias") return make_layer(layer, "ssm_dt.bias", C::ssm_dt_bias, Role::bias);
    if (rest == "ssm_a") return make_layer(layer, "ssm_a", C::ssm_a, Role::auxiliary);
    if (rest == "ssm_d") return make_layer(layer, "ssm_d", C::ssm_d, Role::auxiliary);
    if (rest == "ssm_norm.weight") return make_layer(layer, "ssm_norm.weight", C::ssm_norm, Role::norm);
    if (rest == "ssm_out.weight") return make_layer(layer, "ssm_out.weight", C::ssm_out, Role::dense_down);

    // NoPE GQA Attention
    if (rest == "attn_q.weight") return make_layer(layer, "attn_q.weight", C::attn_q, Role::attention_q);
    if (rest == "attn_k.weight") return make_layer(layer, "attn_k.weight", C::attn_k, Role::attention_k);
    if (rest == "attn_v.weight") return make_layer(layer, "attn_v.weight", C::attn_v, Role::attention_v);
    if (rest == "attn_output.weight") return make_layer(layer, "attn_output.weight", C::attn_o, Role::attention_o);

    // MoE (stacked and unstacked forms)
    if (rest == "ffn_gate_inp.weight") return make_layer(layer, "ffn_gate_inp.weight", C::moe_router, Role::router);
    if (rest == "exp_probs_b.bias") return make_layer(layer, "exp_probs_b.bias", C::moe_router_bias, Role::bias);
    if (rest == "ffn_up_exps.weight")
        return make_layer(layer, "ffn_up_exps.weight", C::moe_expert_up, Role::expert_up, -1, true);
    if (rest == "ffn_down_exps.weight")
        return make_layer(layer, "ffn_down_exps.weight", C::moe_expert_down, Role::expert_down, -1, true);
    if (rest == "ffn_up_shexp.weight")
        return make_layer(layer, "ffn_up_shexp.weight", C::moe_shared_up, Role::dense_up);
    if (rest == "ffn_down_shexp.weight")
        return make_layer(layer, "ffn_down_shexp.weight", C::moe_shared_down, Role::dense_down);

    return std::nullopt;
}

}  // namespace

std::optional<NemotronHCanonicalName> canonicalize_nemotron_h_tensor(std::string_view name) {
    using C = NemotronHComponent;
    // Global tensors (HF & GGUF)
    if (name == "backbone.embeddings.weight" || name == "token_embd.weight")
        return NemotronHCanonicalName{"token_embd.weight", C::embedding, Role::embedding, -1, -1, false};
    if (name == "backbone.norm_f.weight" || name == "output_norm.weight")
        return NemotronHCanonicalName{"output_norm.weight", C::output_norm, Role::norm, -1, -1, false};
    if (name == "lm_head.weight" || name == "output.weight")
        return NemotronHCanonicalName{"output.weight", C::lm_head, Role::head, -1, -1, false};

    // HF layered: backbone.layers.{L}.*
    constexpr std::string_view hf_prefix = "backbone.layers.";
    if (name.starts_with(hf_prefix)) {
        const auto body = name.substr(hf_prefix.size());
        const auto dot = body.find('.');
        if (dot == std::string_view::npos) return std::nullopt;
        std::int32_t layer = -1;
        if (!parse_nonneg_i32(body.substr(0, dot), layer)) return std::nullopt;
        return parse_hf_layer(layer, body.substr(dot + 1));
    }

    // GGUF layered: blk.{L}.*
    constexpr std::string_view gguf_prefix = "blk.";
    if (name.starts_with(gguf_prefix)) {
        const auto body = name.substr(gguf_prefix.size());
        const auto dot = body.find('.');
        if (dot == std::string_view::npos) return std::nullopt;
        std::int32_t layer = -1;
        if (!parse_nonneg_i32(body.substr(0, dot), layer)) return std::nullopt;
        return parse_gguf_layer(layer, body.substr(dot + 1));
    }

    return std::nullopt;
}

std::optional<std::string> hf_nemotron_h_tensor_name(const NemotronHCanonicalName& info,
                                                     std::int32_t expert_override) {
    using C = NemotronHComponent;
    if (info.component == C::embedding) return std::string("backbone.embeddings.weight");
    if (info.component == C::output_norm) return std::string("backbone.norm_f.weight");
    if (info.component == C::lm_head) return std::string("lm_head.weight");
    if (info.layer < 0) return std::nullopt;

    const std::string base = "backbone.layers." + std::to_string(info.layer) + ".";
    switch (info.component) {
    case C::layer_norm: return base + "norm.weight";
    case C::ssm_in: return base + "mixer.in_proj.weight";
    case C::ssm_conv1d_weight: return base + "mixer.conv1d.weight";
    case C::ssm_conv1d_bias: return base + "mixer.conv1d.bias";
    case C::ssm_dt_bias: return base + "mixer.dt_bias";
    case C::ssm_a: return base + "mixer.A_log";
    case C::ssm_d: return base + "mixer.D";
    case C::ssm_norm: return base + "mixer.norm.weight";
    case C::ssm_out: return base + "mixer.out_proj.weight";
    case C::attn_q: return base + "mixer.q_proj.weight";
    case C::attn_k: return base + "mixer.k_proj.weight";
    case C::attn_v: return base + "mixer.v_proj.weight";
    case C::attn_o: return base + "mixer.o_proj.weight";
    case C::moe_router: return base + "mixer.gate.weight";
    case C::moe_router_bias: return base + "mixer.gate.e_score_correction_bias";
    case C::moe_shared_up: return base + "mixer.shared_experts.up_proj.weight";
    case C::moe_shared_down: return base + "mixer.shared_experts.down_proj.weight";
    case C::moe_expert_up: {
        const std::int32_t exp = (expert_override >= 0) ? expert_override : info.expert;
        if (exp < 0) return std::nullopt;
        return base + "mixer.experts." + std::to_string(exp) + ".up_proj.weight";
    }
    case C::moe_expert_down: {
        const std::int32_t exp = (expert_override >= 0) ? expert_override : info.expert;
        if (exp < 0) return std::nullopt;
        return base + "mixer.experts." + std::to_string(exp) + ".down_proj.weight";
    }
    default: return std::nullopt;
    }
}

Status bind_nemotron_h(const TensorIndex& index, WeightMap& out) {
    static constexpr FormatId linear[] = {
        {"plain.f32", 1}, {"plain.f16", 1}, {"plain.bf16", 1},
        {"gguf.q8_0", 1}, {"gguf.q4_k", 1}, {"gguf.q6_k", 1},
        {"nvidia.nvfp4", 1},
    };
    static constexpr FormatId plain[] = {{"plain.f32", 1}, {"plain.f16", 1}, {"plain.bf16", 1}};
    static constexpr auto roles = detail::join_roles(std::to_array<detail::RolePattern>({
        // Standalone SSM & MoE parameters (no .weight/.bias suffix in HF or GGUF)
        {".A_log", Role::auxiliary, true, true},
        {".D", Role::auxiliary, true, true},
        {".dt_bias", Role::bias, true, true},
        {".e_score_correction_bias", Role::bias, true, true},
        {".ssm_a", Role::auxiliary, true, true},
        {".ssm_d", Role::auxiliary, true, true},
        {".ssm_dt.bias", Role::bias, true, true},
        {".exp_probs_b.bias", Role::bias, true, true},
        // Explicit HF mixer roles that would otherwise collide with generic substring rules
        {".mixer.gate.weight", Role::router, false, true},
        {".mixer.conv1d.weight", Role::auxiliary, false, true},
        {".ssm_conv1d.weight", Role::auxiliary, false, true},
        {".mixer.conv1d.bias", Role::bias, false, true},
        {".ssm_conv1d.bias", Role::bias, false, true},
        {".mixer.in_proj.weight", Role::dense_up, false, true},
        {".ssm_in.weight", Role::dense_up, false, true},
        {".mixer.out_proj.weight", Role::dense_down, false, true},
        {".ssm_out.weight", Role::dense_down, false, true},
    }), detail::language_roles);
    return detail::bind_model(index, {.family = "nemotron_h", .linear = linear, .plain = plain,
                                      .roles = roles, .lookup = plain}, out);
}

}  // namespace strix::weight
