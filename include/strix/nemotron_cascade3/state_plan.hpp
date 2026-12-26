#pragma once
// State declarations and layout planner for Nemotron-Labs-Cascade-3-30B-A3B.
// Builds strix::state::Decl records for:
//   - 23x Mamba-2 SSM FP32 state (2.0 MiB/layer, Rollback::replay for speculative partial accept)
//   - 23x Mamba-2 Conv1d ring state ([conv_kernel, conv_channels] FP32, Rollback::replay)
//   -  6x NoPE GQA KV cache (2 planes K/V, [head_dim, kv_heads], Rollback::rewind)
// MoE layers ('E') carry no persistent recurrent or KV state.

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string_view>

#include "strix/graph/model_decl.hpp"
#include "strix/nemotron_cascade3/config.hpp"
#include "strix/state/decl.hpp"
#include "strix/state/table.hpp"

namespace strix::nemotron_cascade3 {

inline constexpr std::string_view kStateMambaSsmId = "mamba_ssm";
inline constexpr std::string_view kStateMambaConvId = "mamba_conv";
inline constexpr std::string_view kStateAttnKvId = "attn_kv";

struct StatePlanOptions {
    state::Dtype kv_dtype = state::Dtype::bf16;
    std::uint32_t max_pending = 1U;
    std::uint32_t ssm_checkpoint_interval = 0U;  // 0 = pure replay; >= 2 = periodic checkpoints
    std::uint64_t dense_slot_budget = std::numeric_limits<std::uint64_t>::max();
};

struct StatePlanSummary {
    std::uint32_t mamba_ssm_instances = 0U;
    std::uint32_t mamba_conv_instances = 0U;
    std::uint32_t attn_kv_instances = 0U;
    std::uint64_t mamba_ssm_bytes_per_layer = 0ULL;
    std::uint64_t mamba_conv_bytes_per_layer = 0ULL;
    std::uint64_t total_committed_mamba_ssm_bytes = 0ULL;
    std::uint64_t total_committed_mamba_conv_bytes = 0ULL;
    std::uint64_t kv_bytes_per_token_all_layers = 0ULL;
    std::uint64_t total_pool_bytes = 0ULL;
};

// Returns the three canonical strix::state::Decl entries for a Nemotron Cascade-3 configuration.
[[nodiscard]] inline std::array<state::Decl, 3> state_declarations(const Config& config,
                                                                   const StatePlanOptions& options = {}) {
    validate_config(config);
    const state::Dtype ssm_dtype = config.mamba_ssm_cache_f32 ? state::Dtype::f32 : state::Dtype::bf16;
    const state::Decl mamba_ssm{
        .id = kStateMambaSsmId,
        .kind = state::Kind::recurrent,
        .per = state::Per::layer,
        .dtype = ssm_dtype,
        .dims = {config.ssm_state_size, config.mamba_head_dim, config.mamba_num_heads},
        .planes = 1U,
        .rollback = state::Rollback::replay,
        .when = "mamba2",
        .replay_input_bytes = config.mamba_ssm_replay_input_bytes(),
        .checkpoint_interval = options.ssm_checkpoint_interval,
        .row_alignment = 64U,
    };
    const state::Decl mamba_conv{
        .id = kStateMambaConvId,
        .kind = state::Kind::recurrent,
        .per = state::Per::layer,
        .dtype = state::Dtype::f32,
        .dims = {config.conv_kernel, config.mamba_conv_channels(), 0U},
        .planes = 1U,
        .rollback = state::Rollback::replay,
        .when = "mamba2",
        .replay_input_bytes = config.mamba_conv_replay_input_bytes(),
        .checkpoint_interval = options.ssm_checkpoint_interval,
        .row_alignment = 64U,
    };
    const state::Decl attn_kv{
        .id = kStateAttnKvId,
        .kind = state::Kind::kv_dense,
        .per = state::Per::layer,
        .dtype = options.kv_dtype,
        .dims = {config.head_dim, config.num_key_value_heads, 0U},
        .planes = 2U,
        .rollback = state::Rollback::rewind,
        .when = "attention",
        .row_alignment = 64U,
    };
    return {mamba_ssm, mamba_conv, attn_kv};
}

// Builds a minimal graph::ModelDecl schedule covering all physical layers [0..config.layers-1].
[[nodiscard]] inline graph::ModelDecl build_model_decl(const Config& config) {
    validate_config(config);
    const auto pat = config.pattern();
    graph::ModelDecl model;
    model.name = std::string(toml::name);
    model.architecture = kHfModelType;
    model.license = std::string(toml::license);
    model.identity = 0x4E454D4341534333ULL ^ (static_cast<std::uint64_t>(config.layers) << 32U) ^
                     static_cast<std::uint64_t>(config.hidden);
    model.stages.layers.resize(config.layers, 0U);
    model.schedule.reserve(config.layers);
    for (std::uint32_t l = 0; l < config.layers; ++l) {
        model.schedule.push_back(graph::LayerVisit{l, 0U, l});
        switch (pat.kinds[l]) {
        case LayerKind::mamba2:
            model.stages.layers[l] = graph::trait::attn_gdn;
            break;
        case LayerKind::moe:
            model.stages.layers[l] = graph::trait::ffn_moe;
            break;
        case LayerKind::attention:
            model.stages.layers[l] = graph::trait::attn_dense;
            break;
        }
    }
    return model;
}

// Builds the physical strix::state::Layout for `config` with `context` tokens and `slots` concurrent sequences.
[[nodiscard]] inline state::Layout build_state_layout(const Config& config, std::uint64_t context, std::uint32_t slots,
                                                      const StatePlanOptions& options = {}) {
    validate_config(config);
    const auto decls = state_declarations(config, options);
    const auto model = build_model_decl(config);
    const auto pat = config.pattern();
    state::LayoutOptions layout_opts;
    layout_opts.max_pending = options.max_pending;
    layout_opts.dense_slot_budget = options.dense_slot_budget;
    layout_opts.matches = [kinds = pat.kinds](std::string_view pred, const graph::LayerVisit& visit) -> bool {
        if (visit.physical_layer >= kinds.size()) return false;
        const LayerKind k = kinds[visit.physical_layer];
        if (pred == "mamba2") return k == LayerKind::mamba2;
        if (pred == "moe") return k == LayerKind::moe;
        if (pred == "attention") return k == LayerKind::attention;
        throw std::invalid_argument("nemotron_cascade3: unknown state predicate: " + std::string(pred));
    };
    return state::layout(decls, model, context, slots, layout_opts);
}

// Summarizes instance counts and byte footprints of a layout produced by build_state_layout().
[[nodiscard]] inline StatePlanSummary summarize_state_layout(const state::Layout& plan) {
    StatePlanSummary s{};
    s.total_pool_bytes = plan.pool_bytes;
    for (const auto& inst : plan.instances) {
        if (inst.declaration == 0U) {
            ++s.mamba_ssm_instances;
            s.mamba_ssm_bytes_per_layer = inst.master_bytes;
            s.total_committed_mamba_ssm_bytes += inst.master_bytes;
        } else if (inst.declaration == 1U) {
            ++s.mamba_conv_instances;
            s.mamba_conv_bytes_per_layer = inst.master_bytes;
            s.total_committed_mamba_conv_bytes += inst.master_bytes;
        } else if (inst.declaration == 2U) {
            ++s.attn_kv_instances;
            s.kv_bytes_per_token_all_layers += inst.master_bytes;
        }
    }
    return s;
}

}  // namespace strix::nemotron_cascade3
