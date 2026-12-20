#pragma once
// Canonical tensor-name adapter for Nemotron-H / Nemotron-Labs-Cascade-3-30B-A3B.
// Maps both HuggingFace Safetensors names (`backbone.layers.{L}.mixer.*`) and GGUF names (`blk.{L}.*`)
// into a single canonical GGUF-style descriptor with parsed layer/expert indices and weight::Role.

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "strix/weight/admission.hpp"

namespace strix::weight {

enum class NemotronHComponent : std::uint8_t {
    embedding,
    output_norm,
    lm_head,
    layer_norm,
    ssm_in,
    ssm_conv1d_weight,
    ssm_conv1d_bias,
    ssm_dt_bias,
    ssm_a,
    ssm_d,
    ssm_norm,
    ssm_out,
    attn_q,
    attn_k,
    attn_v,
    attn_o,
    moe_router,
    moe_router_bias,
    moe_expert_up,
    moe_expert_down,
    moe_shared_up,
    moe_shared_down,
};

struct NemotronHCanonicalName {
    std::string canonical;         // GGUF-style canonical name (e.g. "blk.0.ssm_in.weight")
    NemotronHComponent component{};
    Role role = Role::auxiliary;
    std::int32_t layer = -1;       // physical layer index [0..L-1], or -1 for global tensors
    std::int32_t expert = -1;      // routed expert index [0..E-1] for unstacked HF tensors, or -1 if stacked/non-expert
    bool stacked_experts = false;  // true for GGUF 3D stacked ffn_{up,down}_exps.weight
};

// Maps either a HuggingFace (`backbone.*`, `lm_head.weight`) or GGUF (`token_embd.weight`, `blk.{L}.*`)
// tensor name to its canonical descriptor. Returns std::nullopt if the name is unrecognized or malformed.
[[nodiscard]] std::optional<NemotronHCanonicalName> canonicalize_nemotron_h_tensor(std::string_view name);

// Formats the HuggingFace Safetensors name corresponding to a canonical descriptor.
// For stacked GGUF expert tensors (`stacked_experts == true`), pass a non-negative `expert_override` to format
// `backbone.layers.{L}.mixer.experts.{E}.{up,down}_proj.weight`.
[[nodiscard]] std::optional<std::string> hf_nemotron_h_tensor_name(const NemotronHCanonicalName& info,
                                                                   std::int32_t expert_override = -1);

}  // namespace strix::weight
