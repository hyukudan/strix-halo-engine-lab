#pragma once
// Qwen dense next-token predictor. Its embedding and vocabulary head belong to the target.
// Checkpoint norm offsets become the same FP32 gains as the converted GGUF vectors.
#include "strix/weight_archive.hpp"

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::qwen35 {

struct DenseMtpWeight {
    const char* gguf;
    const char* checkpoint;
    unsigned inputs;
    unsigned outputs = 0;  // 0 denotes a normalization vector

    void validate(const weights::Tensor& tensor) const {
        const auto shape = outputs ? std::vector<std::uint64_t>{outputs, inputs} : std::vector<std::uint64_t>{inputs};
        const bool scalar = !outputs && (tensor.dtype == "F32" || tensor.dtype == "F16");
        if (tensor.shape != shape || (tensor.dtype != "BF16" && !scalar))
            throw std::invalid_argument(std::string("MTP: incompatible shape or type for ") + checkpoint);
    }
};
using DenseMtpWeights = std::array<DenseMtpWeight, 15>;
[[nodiscard]] inline DenseMtpWeights dense_mtp_weights(unsigned hidden, unsigned intermediate,
                                                        unsigned q, unsigned kv, unsigned dim) {
    return {{
        {"attn_norm", "mtp.layers.0.input_layernorm.weight", hidden},
        {"post_attention_norm", "mtp.layers.0.post_attention_layernorm.weight", hidden},
        {"ffn_gate", "mtp.layers.0.mlp.gate_proj.weight", hidden, intermediate},
        {"ffn_up", "mtp.layers.0.mlp.up_proj.weight", hidden, intermediate},
        {"ffn_down", "mtp.layers.0.mlp.down_proj.weight", intermediate, hidden},
        {"attn_q", "mtp.layers.0.self_attn.q_proj.weight", hidden, 2U * q},
        {"attn_k", "mtp.layers.0.self_attn.k_proj.weight", hidden, kv},
        {"attn_v", "mtp.layers.0.self_attn.v_proj.weight", hidden, kv},
        {"attn_output", "mtp.layers.0.self_attn.o_proj.weight", q, hidden},
        {"attn_q_norm", "mtp.layers.0.self_attn.q_norm.weight", dim},
        {"attn_k_norm", "mtp.layers.0.self_attn.k_norm.weight", dim},
        {"nextn.enorm", "mtp.pre_fc_norm_embedding.weight", hidden},
        {"nextn.hnorm", "mtp.pre_fc_norm_hidden.weight", hidden},
        {"nextn.shared_head_norm", "mtp.norm.weight", hidden},
        {"nextn.eh_proj", "mtp.fc.weight", 2U * hidden, hidden},
    }};
}

inline void validate_dense_mtp(const DenseMtpWeights& roles, const weights::Archive& archive) {
    for (const auto& role : roles) {
        const auto it = archive.find(role.checkpoint);
        if (it == archive.end()) throw std::invalid_argument(std::string("MTP: missing tensor ") + role.checkpoint);
        role.validate(it->second);
    }
}

[[nodiscard]] inline std::vector<float> dense_mtp_gain(const weights::Tensor& tensor) {
    auto values = weights::decode_row(tensor, 0);
    for (float& value : values) {
        if (!std::isfinite(value)) throw std::invalid_argument("MTP: non-finite norm offset");
        value += 1.0F;
    }
    return values;
}

}  // namespace strix::qwen35
