#pragma once
// Bit-exact FP32 host reference oracle for NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (NemotronHForCausalLM):
//   - RMSNorm (gain = w)
//   - MambaRMSNormGated (norm_before_gate = false, group_size = d_inner / n_groups)
//   - Causal depthwise Conv1d + optional bias + SiLU (step and sequence)
//   - Mamba-2 SSM step-by-step recurrence AND chunked SSD prefill (chunk_size = 128, arbitrary seq_len & init state)
//   - Transactional replay rollback updates compatible with strix::state::CpuState / strix::state::Txn
//   - Unary ReLU^2 MoE (sigmoid router + e_score_correction_bias + top-k + renorm * scaling_factor + shared expert)
//   - NoPE GQA Attention (32Q / 2KV, head_dim = 128, no RoPE, no QK-norm, no output gate)
//   - Full hybrid block and backbone forward pass

#include <cstdint>
#include <span>
#include <vector>

#include "strix/nemotron_cascade3/config.hpp"
#include "strix/nemotron_cascade3/engine_types.hpp"
#include "strix/state/txn.hpp"

namespace strix::nemotron_cascade3::ref {

// Row-major linear weights: weight[out_features, in_features] (matches PyTorch nn.Linear).
struct Mamba2Weights {
    std::vector<float> in_proj;      // [in_proj_width, hidden]
    std::vector<float> conv_weight;  // [conv_channels, conv_kernel]
    std::vector<float> conv_bias;    // [conv_channels] (empty when conv_bias == false)
    std::vector<float> dt_bias;      // [mamba_num_heads]
    std::vector<float> a_log;        // [mamba_num_heads]
    std::vector<float> d;            // [mamba_num_heads]
    std::vector<float> norm_weight;  // [d_inner]
    std::vector<float> out_proj;     // [hidden, d_inner]
};

struct Relu2MlpWeights {
    std::uint32_t intermediate = 0;
    std::vector<float> up_proj;    // [intermediate, hidden]
    std::vector<float> down_proj;  // [hidden, intermediate]
};

struct MoeWeights {
    std::vector<float> router_weight;               // [n_routed_experts, hidden]
    std::vector<float> e_score_correction_bias;     // [n_routed_experts]
    std::vector<Relu2MlpWeights> experts;           // [n_routed_experts]
    Relu2MlpWeights shared_expert;                  // intermediate = shared_intermediate_size
};

struct AttentionWeights {
    std::vector<float> q_proj;  // [num_attention_heads * head_dim, hidden]
    std::vector<float> k_proj;  // [num_key_value_heads * head_dim, hidden]
    std::vector<float> v_proj;  // [num_key_value_heads * head_dim, hidden]
    std::vector<float> o_proj;  // [hidden, num_attention_heads * head_dim]
};

struct HybridLayerWeights {
    LayerKind kind = LayerKind::mamba2;
    std::vector<float> norm_weight;  // [hidden]
    Mamba2Weights mamba2;
    MoeWeights moe;
    AttentionWeights attention;
};

struct BackboneWeights {
    std::vector<float> embeddings;   // [vocab, hidden]
    std::vector<HybridLayerWeights> layers;
    std::vector<float> norm_f;       // [hidden]
    std::vector<float> lm_head;      // [vocab, hidden]
};

struct BackboneState {
    std::vector<MambaSsmState> mamba_ssm;    // indexed by layer (empty on non-Mamba layers)
    std::vector<MambaConvState> mamba_conv;  // indexed by layer (empty on non-Mamba layers)
    std::vector<AttentionKvState> attn_kv;   // indexed by layer (empty on non-Attention layers)
};

// Scalar / vector primitives
[[nodiscard]] float silu(float x) noexcept;
[[nodiscard]] float softplus(float x) noexcept;
[[nodiscard]] float sigmoid(float x) noexcept;
[[nodiscard]] float relu2(float x) noexcept;

// RMSNorm: out[i] = weight[i] * x[i] / sqrt(mean(x^2) + eps)
void rms_norm(std::span<const float> x, std::span<const float> weight, float eps, std::span<float> out);

// MambaRMSNormGated:
//   norm_before_gate == false (Cascade-3 default): out = RMSNorm_group(x * silu(z)) * weight
//   norm_before_gate == true:                      out = RMSNorm_group(x) * weight * silu(z)
void mamba_rms_norm_gated(std::span<const float> x, std::span<const float> z, std::span<const float> weight,
                          std::uint32_t group_size, float eps, bool norm_before_gate, std::span<float> out);

// Single-step causal depthwise conv1d + optional bias + SiLU. Shifts `state` in place.
void causal_conv1d_step(std::span<const float> x_bc_raw, std::span<const float> weight,
                        std::span<const float> bias, bool use_bias, MambaConvState& state,
                        std::span<float> out_silu);

// Sequence causal depthwise conv1d + optional bias + SiLU for seq_len rows [seq_len, channels].
// Updates `state` to the final ring state (identical to calling causal_conv1d_step seq_len times).
void causal_conv1d_sequence(std::span<const float> x_bc_raw_seq, std::uint32_t seq_len,
                            std::span<const float> weight, std::span<const float> bias, bool use_bias,
                            MambaConvState& state, std::span<float> out_silu_seq);

// Low-level SSM state transition for one token:
//   dA[h] = exp(dt[h] * A[h]), where A[h] = -exp(a_log[h])
//   S[h,p,n] = dA[h] * S[h,p,n] + dt[h] * B[g,n] * x[h,p]
//   y[h,p] = sum_n S[h,p,n] * C[g,n] + D[h] * x[h,p]
// (when `c` and `y_out` are empty, only advances `ssm_state` -- used for replay rollback).
void mamba2_ssm_step(const Config& config, std::span<const float> x, std::span<const float> b,
                     std::span<const float> c, std::span<const float> dt, std::span<const float> a_log,
                     std::span<const float> d, MambaSsmState& ssm_state, std::span<float> y_out);

// Chunked SSD scan (chunk_size = config.chunk_size, arbitrary seq_len >= 1 and arbitrary initial `ssm_state`).
// Computes outputs y[seq_len, d_inner] and updates `ssm_state` to the final state after token seq_len - 1.
void mamba2_ssd_chunked(const Config& config, std::span<const float> x_seq, std::span<const float> b_seq,
                        std::span<const float> c_seq, std::span<const float> dt_seq,
                        std::span<const float> a_log, std::span<const float> d, std::uint32_t seq_len,
                        MambaSsmState& ssm_state, std::span<float> y_seq_out);

// Full Mamba-2 mixer forward for a sequence of `seq_len` pre-normalized hidden states [seq_len, hidden].
// Mode selects step-by-step recurrence vs chunked SSD prefill; both update conv_state and ssm_state.
// Optional `replay_conv_out` / `replay_ssm_out` capture per-token replay payloads when non-null.
void mamba2_forward(const Config& config, const Mamba2Weights& weights, std::span<const float> hidden_seq,
                    std::uint32_t seq_len, MambaPrefillMode mode, MambaConvState& conv_state,
                    MambaSsmState& ssm_state, std::span<float> out_seq,
                    std::vector<std::vector<float>>* replay_conv_out = nullptr,
                    std::vector<MambaSsmReplayToken>* replay_ssm_out = nullptr);

// Serializes a MambaSsmReplayToken into a contiguous FP32 byte buffer matching config.mamba_ssm_replay_input_bytes().
[[nodiscard]] std::vector<float> pack_ssm_replay_input(const Config& config, const MambaSsmReplayToken& token);

// Builds strix::state::Update callbacks for a single Mamba-2 layer (conv ring + SSM state) for transactional replay.
[[nodiscard]] state::Update make_mamba_conv_replay_update(const Config& config);
[[nodiscard]] state::Update make_mamba_ssm_replay_update(const Config& config, std::vector<float> a_log);

// Unary ReLU^2 MLP: down_proj(relu2(up_proj(x)))
void relu2_mlp_forward(std::uint32_t hidden, const Relu2MlpWeights& weights, std::span<const float> x,
                       std::span<float> out);

struct MoeRouteResult {
    std::vector<std::uint32_t> indices;  // [num_experts_per_tok]
    std::vector<float> weights;          // [num_experts_per_tok] (renormalized & scaled by routed_scaling_factor)
};

// Sigmoid + e_score_correction_bias + group selection + top-k + renorm * routed_scaling_factor.
[[nodiscard]] MoeRouteResult moe_route_token(const Config& config, const MoeWeights& weights,
                                             std::span<const float> x);

// Full unary ReLU^2 MoE forward (routed top-k + shared expert) for [seq_len, hidden].
void moe_forward(const Config& config, const MoeWeights& weights, std::span<const float> hidden_seq,
                 std::uint32_t seq_len, std::span<float> out_seq);

// NoPE GQA Attention forward for [seq_len, hidden], appending K/V to `kv_state`.
void nope_gqa_forward(const Config& config, const AttentionWeights& weights, std::span<const float> hidden_seq,
                      std::uint32_t seq_len, AttentionKvState& kv_state, std::span<float> out_seq);

// Full backbone state initialization and forward pass over token IDs (returns logits [seq_len, vocab] or [1, vocab]).
[[nodiscard]] BackboneState init_backbone_state(const Config& config);
[[nodiscard]] std::vector<float> forward_tokens(const Config& config, const BackboneWeights& weights,
                                                std::span<const std::uint32_t> token_ids,
                                                MambaPrefillMode mamba_mode, LogitRows logit_rows,
                                                BackboneState& state);

}  // namespace strix::nemotron_cascade3::ref
