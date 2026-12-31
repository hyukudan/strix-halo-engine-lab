#pragma once

// Operand geometry of the known-prefix window rows variants, from the model contract (backend-neutral).
// The window planner admits a rows variant when the serial kernel id and the manifest operands match this geometry;
// the prompt capability (strix/qwen_lever_capability.hpp) reads the same values, so the two cannot drift.
// The defaults are the Qwen3.8 Flash Next contract: every id prefix, operand shape and byte count below equals the
// literal the planner used before this header (tests/qwen_prompt_capability_tests.cpp section 1 checks them byte for
// byte, with the Qwen4 values next to them).
// The serial kernel ids embed these dimensions, so the window/plan identities (which hash the serial kernel plan) already
// cover the geometry: storing it in a compiled window adds no identity input.

#include "strix/model_contract.hpp"
#include "strix/moe/expansion.hpp"

#include <array>
#include <cstdint>
#include <string>

namespace strix {

struct KnownWindowGeometry {
    std::uint64_t hidden = 2560U;
    std::uint64_t hc = 4U, hc_rank = 320U;
    std::uint64_t gdn_key_heads = 16U, gdn_key_dim = 128U, gdn_value_heads = 48U, gdn_value_dim = 128U;
    std::uint64_t heads = 24U, kv_heads = 2U, head_dim = 256U;
    std::uint64_t index_heads = 4U, index_kv_heads = 1U, index_dim = 128U, index_budget = 2048U;
    std::uint64_t shared_intermediate = 640U, moe_intermediate = 640U, experts = 512U, top_k = 10U;
    moe::Expansion expansion{};
    RecurrentStateType recurrent_state = RecurrentStateType::f32;
    RecurrentStateCadence recurrent_state_cadence = RecurrentStateCadence::row;

    // A window clones the serial target. Its slot count can differ from the
    // trained width, which stays in the model contract used by the drafter.
    [[nodiscard]] static KnownWindowGeometry of(const ModelContract& m, moe::Expansion plan = {}) {
        KnownWindowGeometry g;
        g.hidden = m.hidden_size; g.hc = m.hc_count; g.hc_rank = m.hc_lowrank;
        g.gdn_key_heads = m.gdn_key_heads; g.gdn_key_dim = m.gdn_key_head_dim;
        g.gdn_value_heads = m.gdn_value_heads; g.gdn_value_dim = m.gdn_value_head_dim;
        g.heads = m.attention_heads; g.kv_heads = m.kv_heads; g.head_dim = m.head_dim;
        g.index_heads = m.indexer_n_heads; g.index_kv_heads = m.indexer_kv_heads; g.index_dim = m.indexer_head_dim;
        g.index_budget = m.indexer_budget;
        g.shared_intermediate = m.shared_expert_intermediate_size; g.moe_intermediate = m.moe_intermediate_size;
        g.experts = m.num_experts;
        g.top_k = moe::execution_top_k(plan, m.num_experts_per_token, m.num_experts);
        g.expansion = plan;
        g.recurrent_state = m.recurrent_state;
        g.recurrent_state_cadence = m.recurrent_state_cadence;
        return g;
    }
    [[nodiscard]] bool operator==(const KnownWindowGeometry&) const = default;

    // GDN operands (input width = hidden): qkv, gate (z), beta, alpha; output projection (value width -> hidden).
    [[nodiscard]] std::uint64_t gdn_value_width() const noexcept { return gdn_value_heads * gdn_value_dim; }
    [[nodiscard]] std::uint64_t gdn_qkv_rows() const noexcept {
        return 2U * gdn_key_heads * gdn_key_dim + gdn_value_width();
    }
    [[nodiscard]] std::uint64_t gdn_f32_gate_bytes() const noexcept { return hidden * gdn_value_heads * 4U; }
    [[nodiscard]] std::uint64_t gdn_bf16_gate_bytes() const noexcept { return hidden * gdn_value_heads * 2U; }
    // QSA operands: q carries the output gate (2 x heads x head_dim).
    [[nodiscard]] std::uint64_t qsa_q_rows() const noexcept { return 2U * heads * head_dim; }
    [[nodiscard]] std::uint64_t qsa_kv_rows() const noexcept { return kv_heads * head_dim; }
    [[nodiscard]] std::uint64_t qsa_out_width() const noexcept { return heads * head_dim; }
    [[nodiscard]] std::uint64_t index_q_rows() const noexcept { return index_heads * index_dim; }
    [[nodiscard]] std::uint64_t index_k_rows() const noexcept { return index_kv_heads * index_dim; }
    [[nodiscard]] std::uint64_t hc_width() const noexcept { return hidden * hc; }

    // Q8_0 bytes of a [width -> rows] matrix (34 bytes per 32 weights).
    [[nodiscard]] static constexpr std::uint64_t q8_bytes(std::uint64_t width, std::uint64_t rows) noexcept {
        return width / 32U * 34U * rows;
    }
    [[nodiscard]] std::uint64_t shared_projection_bytes() const noexcept {
        return 3U * q8_bytes(hidden, shared_intermediate);
    }
    [[nodiscard]] std::uint64_t gdn_projection_bytes() const noexcept {
        return q8_bytes(hidden, gdn_qkv_rows() + gdn_value_width() + 2U * gdn_value_heads) +
            q8_bytes(gdn_value_width(), hidden);
    }
    [[nodiscard]] std::uint64_t gdn_q8_large_projection_bytes() const noexcept {
        return q8_bytes(hidden, gdn_qkv_rows() + gdn_value_width()) + q8_bytes(gdn_value_width(), hidden);
    }
    [[nodiscard]] std::uint64_t indexed_key_attention_bytes() const noexcept {
        return q8_bytes(hidden, qsa_q_rows() + 2U * qsa_kv_rows()) + q8_bytes(qsa_out_width(), hidden);
    }
    [[nodiscard]] std::uint64_t qsa_projection_bytes() const noexcept {
        return indexed_key_attention_bytes() + q8_bytes(hidden, index_q_rows() + index_k_rows());
    }
    [[nodiscard]] std::uint64_t qsa_bf16_indexer_projection_bytes() const noexcept {
        return indexed_key_attention_bytes() + hidden * (index_q_rows() + index_k_rows()) * 2U;
    }
    // Q8 down + Q8 up (+ F32 injection unless final) per hyper mixer.
    [[nodiscard]] std::uint64_t hyper_projection_bytes(bool final_mixer) const noexcept {
        return 2U * q8_bytes(hc_width(), hc_rank) + (final_mixer ? 0U : hc_width() * hc * 4U);
    }
    [[nodiscard]] std::uint64_t head_bytes(std::uint64_t vocab) const noexcept { return q8_bytes(hidden, vocab); }

    // Serial kernel-id prefixes (the launchers' kernel_id formats at one row, one request).
    [[nodiscard]] std::string shared_base() const {
        return "hip.shared_expert.bf16.h" + std::to_string(hidden) + ".m" + std::to_string(shared_intermediate) + ".r1.c1";
    }
    [[nodiscard]] std::string gdn_wave8_head() const {
        return "hip.gdn.bf16.h" + std::to_string(hidden) + ".kh" + std::to_string(gdn_key_heads) + ".vh" +
            std::to_string(gdn_value_heads) + ".d" + std::to_string(gdn_key_dim) +
            ".r1.c1.scalar" + recurrent_state_kernel_marker(recurrent_state, recurrent_state_cadence) +
            ".wave8-input-v1.wave8-q8-output-v1";
    }
    [[nodiscard]] std::string qsa_base() const {
        return "hip.indexed_attention.bf16.h" + std::to_string(hidden) + ".q" + std::to_string(heads) + "x" +
            std::to_string(head_dim) + ".kv" + std::to_string(kv_heads) + ".idx" + std::to_string(index_heads) + "x" +
            std::to_string(index_dim) + ".b" + std::to_string(index_budget) + ".r1.c1.scalar";
    }
    [[nodiscard]] std::string hyper_rows_base() const {
        return "hip.hyper_mix.bf16.h" + std::to_string(hidden) + ".hc" + std::to_string(hc) + ".lr" + std::to_string(hc_rank) +
            ".r1.c1.parallel.staged.fused-injection-v5.typed-q8-f32-v1.prefetch-rows8-v2.prefetch-q8-output-v1";
    }
    [[nodiscard]] std::string moe_experts_base() const {
        return "hip.moe_experts.bf16.h" + std::to_string(hidden) + ".m" + std::to_string(moe_intermediate) + ".e" +
            std::to_string(experts) + ".k" + std::to_string(top_k) + moe::expansion_kernel_tag(expansion) + ".r1.c1";
    }
    [[nodiscard]] std::string head_base(std::uint64_t vocab) const {
        return "hip.lm_head.bf16.h" + std::to_string(hidden) + ".v" + std::to_string(vocab) + ".r1.c1";
    }
};

} // namespace strix
