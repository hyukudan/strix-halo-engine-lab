// Bit-exact FP32 host oracle tests for Nemotron-Labs-Cascade-3-30B-A3B:
//   1. Mamba-2 step-by-step vs chunked SSD equivalence (multiple chunk sizes, non-multiple tails, chunk_size=128, non-zero init state)
//   2. Causal depthwise conv1d + bias + SiLU (step vs sequence, bias sensitivity)
//   3. MambaRMSNormGated (norm_before_gate = false, group isolation, difference from norm_before_gate = true)
//   4. Speculative partial-accept replay rollback via strix::state::CpuState / Txn (bit-exact vs clean serial run)
//   5. Unary ReLU^2 MoE routing (sigmoid + e_score_correction_bias selection vs unbiased score gather, renorm * 2.5, shared expert)
//   6. NoPE GQA Attention (32Q/2KV group=16, position invariance without RoPE, step vs prefill equivalence)
//   7. Full hybrid backbone forward ("MEM*EM") step vs chunked SSD equivalence

#include "strix/nemotron_cascade3/config.hpp"
#include "strix/nemotron_cascade3/reference_cpu.hpp"
#include "strix/nemotron_cascade3/state_plan.hpp"
#include "strix/state/txn.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int checks = 0;
int failures = 0;

void expect(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

float max_abs_diff(std::span<const float> a, std::span<const float> b) {
    if (a.size() != b.size()) throw std::runtime_error("max_abs_diff size mismatch");
    float m = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (!std::isfinite(d)) return std::numeric_limits<float>::infinity();
        if (d > m) m = d;
    }
    return m;
}

std::vector<float> rand_vec(std::mt19937& rng, std::size_t n, float lo = -0.5f, float hi = 0.5f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out(n);
    for (float& v : out) v = dist(rng);
    return out;
}

using namespace strix;
using namespace strix::nemotron_cascade3;
using namespace strix::nemotron_cascade3::ref;

Config make_small_config(std::string pattern = "MEM*EM", std::uint32_t chunk_size = 4U) {
    Config c;
    c.layers = static_cast<std::uint32_t>(pattern.size());
    c.hidden = 16U;
    c.vocab = 32U;
    c.context = 512U;
    c.rms_eps = 1e-5f;
    c.hybrid_override_pattern = std::move(pattern);
    c.mamba_num_heads = 4U;
    c.mamba_head_dim = 6U;  // d_inner = 24
    c.ssm_state_size = 8U;
    c.n_groups = 2U;        // group_size = 12, heads_per_group = 2
    c.conv_kernel = 4U;
    c.conv_bias = true;
    c.norm_before_gate = false;
    c.chunk_size = chunk_size;
    c.n_routed_experts = 8U;
    c.num_experts_per_tok = 3U;
    c.n_shared_experts = 1U;
    c.moe_intermediate_size = 12U;
    c.shared_intermediate_size = 20U;
    c.n_group = 1U;
    c.topk_group = 1U;
    c.norm_topk_prob = true;
    c.routed_scaling_factor = 2.5f;
    c.num_attention_heads = 4U;
    c.num_key_value_heads = 2U;
    c.head_dim = 8U;
    c.rotary_dim = 0U;
    validate_config(c);
    return c;
}

Mamba2Weights make_mamba_weights(const Config& c, std::mt19937& rng) {
    Mamba2Weights w;
    w.in_proj = rand_vec(rng, static_cast<std::size_t>(c.mamba_in_proj_width()) * c.hidden, -0.25f, 0.25f);
    w.conv_weight = rand_vec(rng, static_cast<std::size_t>(c.mamba_conv_channels()) * c.conv_kernel, -0.3f, 0.3f);
    if (c.conv_bias) w.conv_bias = rand_vec(rng, c.mamba_conv_channels(), -0.2f, 0.2f);
    w.dt_bias = rand_vec(rng, c.mamba_num_heads, -2.5f, -0.5f);
    w.a_log = rand_vec(rng, c.mamba_num_heads, -1.0f, 1.0f);
    w.d = rand_vec(rng, c.mamba_num_heads, 0.5f, 1.5f);
    w.norm_weight = rand_vec(rng, c.mamba_d_inner(), 0.7f, 1.3f);
    w.out_proj = rand_vec(rng, static_cast<std::size_t>(c.hidden) * c.mamba_d_inner(), -0.2f, 0.2f);
    return w;
}

MoeWeights make_moe_weights(const Config& c, std::mt19937& rng) {
    MoeWeights w;
    w.router_weight = rand_vec(rng, static_cast<std::size_t>(c.n_routed_experts) * c.hidden, -0.4f, 0.4f);
    w.e_score_correction_bias = rand_vec(rng, c.n_routed_experts, -0.25f, 0.25f);
    w.experts.resize(c.n_routed_experts);
    for (auto& e : w.experts) {
        e.intermediate = c.moe_intermediate_size;
        e.up_proj = rand_vec(rng, static_cast<std::size_t>(c.moe_intermediate_size) * c.hidden, -0.3f, 0.3f);
        e.down_proj = rand_vec(rng, static_cast<std::size_t>(c.hidden) * c.moe_intermediate_size, -0.3f, 0.3f);
    }
    w.shared_expert.intermediate = c.shared_intermediate_size;
    w.shared_expert.up_proj =
        rand_vec(rng, static_cast<std::size_t>(c.shared_intermediate_size) * c.hidden, -0.3f, 0.3f);
    w.shared_expert.down_proj =
        rand_vec(rng, static_cast<std::size_t>(c.hidden) * c.shared_intermediate_size, -0.3f, 0.3f);
    return w;
}

AttentionWeights make_attn_weights(const Config& c, std::mt19937& rng) {
    AttentionWeights w;
    w.q_proj = rand_vec(rng, static_cast<std::size_t>(c.attn_q_width()) * c.hidden, -0.25f, 0.25f);
    w.k_proj = rand_vec(rng, static_cast<std::size_t>(c.attn_kv_width()) * c.hidden, -0.25f, 0.25f);
    w.v_proj = rand_vec(rng, static_cast<std::size_t>(c.attn_kv_width()) * c.hidden, -0.25f, 0.25f);
    w.o_proj = rand_vec(rng, static_cast<std::size_t>(c.hidden) * c.attn_q_width(), -0.25f, 0.25f);
    return w;
}

void test_conv1d_with_bias() {
    std::mt19937 rng(101);
    const std::uint32_t C = 10U, K = 4U, T = 7U;
    const auto x_seq = rand_vec(rng, T * C, -1.0f, 1.0f);
    const auto w = rand_vec(rng, C * K, -0.5f, 0.5f);
    const auto b = rand_vec(rng, C, -0.4f, 0.4f);

    // Step-by-step vs sequence equivalence (with bias)
    MambaConvState st_step, st_seq;
    st_step.init(C, K);
    st_seq.init(C, K);
    std::vector<float> y_step(T * C), y_seq(T * C);
    for (std::uint32_t t = 0; t < T; ++t) {
        causal_conv1d_step(std::span<const float>(x_seq).subspan(t * C, C), w, b, true, st_step,
                           std::span<float>(y_step).subspan(t * C, C));
    }
    causal_conv1d_sequence(x_seq, T, w, b, true, st_seq, y_seq);
    expect(max_abs_diff(y_step, y_seq) == 0.0f, "conv1d step vs sequence bit-exact");
    expect(st_step.data == st_seq.data, "conv1d final ring state bit-exact");

    // Manual ground-truth verification at t=0 (zero-padded left) and t=5 (full 4-tap window)
    for (std::uint32_t c = 0; c < C; ++c) {
        const float expected_t0 = silu(b[c] + x_seq[0 * C + c] * w[c * K + 3]);
        expect(std::fabs(y_seq[0 * C + c] - expected_t0) < 1e-6f, "conv1d t=0 causal padding + bias");

        float acc5 = b[c];
        for (std::uint32_t tap = 0; tap < K; ++tap) {
            const std::uint32_t src_t = 5U - (K - 1U - tap);
            acc5 += x_seq[src_t * C + c] * w[c * K + tap];
        }
        expect(std::fabs(y_seq[5 * C + c] - silu(acc5)) < 1e-6f, "conv1d t=5 full window + bias");
    }

    // Without bias differs whenever bias is non-zero
    MambaConvState st_nobias;
    st_nobias.init(C, K);
    std::vector<float> y_nobias(T * C);
    causal_conv1d_sequence(x_seq, T, w, {}, false, st_nobias, y_nobias);
    expect(max_abs_diff(y_seq, y_nobias) > 1e-2f, "conv1d bias measurably changes output");
}

void test_mamba_rms_norm_gated() {
    std::mt19937 rng(202);
    const std::uint32_t d_inner = 32U;
    const std::uint32_t group_size = 8U;  // 4 groups
    const float eps = 1e-5f;
    const auto x = rand_vec(rng, d_inner, -1.5f, 1.5f);
    const auto z = rand_vec(rng, d_inner, -2.0f, 2.0f);
    const auto weight = rand_vec(rng, d_inner, 0.5f, 1.5f);

    std::vector<float> out_after(d_inner), out_before(d_inner);
    mamba_rms_norm_gated(x, z, weight, group_size, eps, /*norm_before_gate=*/false, out_after);
    mamba_rms_norm_gated(x, z, weight, group_size, eps, /*norm_before_gate=*/true, out_before);

    // Verify exact formula for norm_before_gate == false: RMSNorm_group(x * silu(z)) * weight
    for (std::uint32_t g = 0; g < d_inner / group_size; ++g) {
        const std::uint32_t base = g * group_size;
        float sq = 0.0f;
        for (std::uint32_t j = 0; j < group_size; ++j) {
            const float gx = x[base + j] * silu(z[base + j]);
            sq += gx * gx;
        }
        const float inv_rms = 1.0f / std::sqrt(sq / static_cast<float>(group_size) + eps);
        for (std::uint32_t j = 0; j < group_size; ++j) {
            const float expected = x[base + j] * silu(z[base + j]) * inv_rms * weight[base + j];
            expect(std::fabs(out_after[base + j] - expected) < 1e-6f, "MambaRMSNormGated norm_before_gate=false");
        }
    }

    // Must differ from norm_before_gate == true when z is non-uniform across elements of a group.
    expect(max_abs_diff(out_after, out_before) > 1e-2f,
           "norm_before_gate=false differs from norm_before_gate=true");

    // Group isolation: mutating group 1 must not alter group 0.
    auto x2 = x;
    x2[group_size] += 5.0f;
    std::vector<float> out_mut(d_inner);
    mamba_rms_norm_gated(x2, z, weight, group_size, eps, false, out_mut);
    expect(max_abs_diff(std::span<const float>(out_after).subspan(0, group_size),
                        std::span<const float>(out_mut).subspan(0, group_size)) == 0.0f,
           "group 0 isolated from group 1");
    expect(max_abs_diff(std::span<const float>(out_after).subspan(group_size, group_size),
                        std::span<const float>(out_mut).subspan(group_size, group_size)) > 1e-2f,
           "group 1 reacts to its own mutation");
}

void test_mamba2_step_vs_chunked_ssd() {
    std::mt19937 rng(303);

    // Test matrix of (chunk_size, seq_len): exact multiple, non-multiple tail, single token, and Cascade-3 chunk_size=128.
    struct Case {
        std::uint32_t chunk_size;
        std::uint32_t seq_len;
        const char* label;
    };
    const Case cases[] = {
        {4U, 16U, "chunk=4 seq=16 (exact multiple)"},
        {4U, 19U, "chunk=4 seq=19 (non-multiple tail)"},
        {4U, 1U, "chunk=4 seq=1 (single token)"},
        {128U, 260U, "chunk=128 seq=260 (2+ Cascade-3 chunks + tail)"},
    };

    for (const auto& tc : cases) {
        const Config c = make_small_config("M", tc.chunk_size);
        const auto w = make_mamba_weights(c, rng);
        const auto hidden_seq = rand_vec(rng, static_cast<std::size_t>(tc.seq_len) * c.hidden, -0.5f, 0.5f);

        MambaConvState conv_step, conv_chunk;
        MambaSsmState ssm_step, ssm_chunk;
        conv_step.init(c.mamba_conv_channels(), c.conv_kernel);
        conv_chunk.init(c.mamba_conv_channels(), c.conv_kernel);
        ssm_step.init(c.mamba_num_heads, c.mamba_head_dim, c.ssm_state_size);
        ssm_chunk.init(c.mamba_num_heads, c.mamba_head_dim, c.ssm_state_size);

        std::vector<float> out_step(hidden_seq.size()), out_chunk(hidden_seq.size());
        mamba2_forward(c, w, hidden_seq, tc.seq_len, MambaPrefillMode::step, conv_step, ssm_step, out_step);
        mamba2_forward(c, w, hidden_seq, tc.seq_len, MambaPrefillMode::chunked_ssd, conv_chunk, ssm_chunk, out_chunk);

        const float y_err = max_abs_diff(out_step, out_chunk);
        const float s_err = max_abs_diff(ssm_step.data, ssm_chunk.data);
        expect(y_err < 1e-5f, std::string("step vs chunked SSD output: ") + tc.label + " err=" + std::to_string(y_err));
        expect(s_err < 1e-5f, std::string("step vs chunked SSD final state: ") + tc.label + " err=" + std::to_string(s_err));
        expect(conv_step.data == conv_chunk.data, std::string("conv state identical: ") + tc.label);
    }

    // Continuation from non-zero state: prefill 11 tokens (chunked), then prefill 9 more tokens (chunked)
    // vs single step-by-step pass of all 20 tokens.
    const Config c = make_small_config("M", 4U);
    const auto w = make_mamba_weights(c, rng);
    const auto all20 = rand_vec(rng, 20U * c.hidden, -0.5f, 0.5f);
    MambaConvState conv_ref, conv_split;
    MambaSsmState ssm_ref, ssm_split;
    conv_ref.init(c.mamba_conv_channels(), c.conv_kernel);
    conv_split.init(c.mamba_conv_channels(), c.conv_kernel);
    ssm_ref.init(c.mamba_num_heads, c.mamba_head_dim, c.ssm_state_size);
    ssm_split.init(c.mamba_num_heads, c.mamba_head_dim, c.ssm_state_size);

    std::vector<float> out_ref(all20.size()), out_part1(11U * c.hidden), out_part2(9U * c.hidden);
    mamba2_forward(c, w, all20, 20U, MambaPrefillMode::step, conv_ref, ssm_ref, out_ref);
    mamba2_forward(c, w, std::span<const float>(all20).subspan(0, 11U * c.hidden), 11U, MambaPrefillMode::chunked_ssd,
                   conv_split, ssm_split, out_part1);
    mamba2_forward(c, w, std::span<const float>(all20).subspan(11U * c.hidden, 9U * c.hidden), 9U,
                   MambaPrefillMode::chunked_ssd, conv_split, ssm_split, out_part2);

    expect(max_abs_diff(std::span<const float>(out_ref).subspan(0, 11U * c.hidden), out_part1) < 1e-5f,
           "continuation part 1 matches");
    expect(max_abs_diff(std::span<const float>(out_ref).subspan(11U * c.hidden, 9U * c.hidden), out_part2) < 1e-5f,
           "continuation part 2 from non-zero state matches");
    expect(max_abs_diff(ssm_ref.data, ssm_split.data) < 1e-5f, "continuation final SSM state matches");
}

void test_replay_rollback_speculative_partial_accept() {
    std::mt19937 rng(404);
    const Config c = make_small_config("M*", 4U);
    const auto mw = make_mamba_weights(c, rng);

    for (const std::uint32_t ckpt_interval : {0U, 2U}) {
        const auto plan = build_state_layout(
            c, 128U, 1U, {.kv_dtype = state::Dtype::f32, .max_pending = 6U, .ssm_checkpoint_interval = ckpt_interval});
        // Instances in order: [0] mamba_ssm (layer 0), [1] mamba_conv (layer 0), [2] attn_kv (layer 1)
        expect(plan.instances.size() == 3U && plan.instances[0].declaration == 0U &&
                   plan.instances[1].declaration == 1U && plan.instances[2].declaration == 2U,
               "M* layout has 3 state instances");

        std::vector<state::Update> updates(3);
        updates[0] = make_mamba_ssm_replay_update(c, mw.a_log);
        updates[1] = make_mamba_conv_replay_update(c);
        state::CpuState cpu_state(plan, updates);
        state::Txn txn(cpu_state, 0U);

        // Independent clean serial reference that ONLY ever sees accepted tokens!
        MambaConvState serial_conv;
        MambaSsmState serial_ssm;
        serial_conv.init(c.mamba_conv_channels(), c.conv_kernel);
        serial_ssm.init(c.mamba_num_heads, c.mamba_head_dim, c.ssm_state_size);
        std::vector<std::vector<float>> serial_kv;
        const std::size_t kv_floats = static_cast<std::size_t>(c.attn_kv_width()) * 2U;

        struct Round {
            std::uint32_t proposed;
            std::uint32_t accepted;
        };
        const Round rounds[] = {
            {4U, 0U},  // full reject
            {5U, 2U},  // partial accept -> replay 2
            {3U, 3U},  // full accept -> no replay
            {6U, 5U},  // partial accept across checkpoint boundary -> replay from ckpt
            {4U, 1U},  // partial accept 1
        };

        std::uint32_t frontier = 0U;
        for (const auto& rd : rounds) {
            const auto draft_h = rand_vec(rng, static_cast<std::size_t>(rd.proposed) * c.hidden, -0.5f, 0.5f);
            // Run forward over the proposed draft tokens from a copy of committed state to obtain replay inputs.
            MambaConvState spec_conv = serial_conv;
            MambaSsmState spec_ssm = serial_ssm;
            std::vector<float> spec_out(draft_h.size());
            std::vector<std::vector<float>> replay_conv;
            std::vector<MambaSsmReplayToken> replay_ssm;
            mamba2_forward(c, mw, draft_h, rd.proposed, MambaPrefillMode::step, spec_conv, spec_ssm, spec_out,
                           &replay_conv, &replay_ssm);

            std::vector<std::vector<float>> draft_kv(rd.proposed);
            for (std::uint32_t k = 0; k < rd.proposed; ++k) draft_kv[k] = rand_vec(rng, kv_floats, -1.0f, 1.0f);

            txn.begin(rd.proposed);
            for (std::uint32_t k = 0; k < rd.proposed; ++k) {
                const auto packed_ssm = pack_ssm_replay_input(c, replay_ssm[k]);
                const state::Row r_ssm = std::as_bytes(std::span<const float>(packed_ssm));
                const state::Row r_conv = std::as_bytes(std::span<const float>(replay_conv[k]));
                const state::Row r_kv = std::as_bytes(std::span<const float>(draft_kv[k]));
                const std::array<state::Row, 3> rows = {r_ssm, r_conv, r_kv};
                txn.append(rows);
            }
            txn.commit(rd.accepted);
            frontier += rd.accepted;

            // Advance clean serial reference ONLY over the accepted prefix [0..rd.accepted).
            if (rd.accepted > 0U) {
                std::vector<float> acc_out(static_cast<std::size_t>(rd.accepted) * c.hidden);
                mamba2_forward(c, mw, std::span<const float>(draft_h).subspan(0, static_cast<std::size_t>(rd.accepted) * c.hidden),
                               rd.accepted, MambaPrefillMode::step, serial_conv, serial_ssm, acc_out);
                for (std::uint32_t k = 0; k < rd.accepted; ++k) serial_kv.push_back(draft_kv[k]);
            }

            // Verify BIT-EXACT equality of committed SSM, conv ring, and KV rows against clean serial reference!
            const auto committed_ssm = cpu_state.current(0U, 0U);
            const auto committed_conv = cpu_state.current(1U, 0U);
            expect(committed_ssm.size() == serial_ssm.data.size() * sizeof(float) &&
                       std::memcmp(committed_ssm.data(), serial_ssm.data.data(), committed_ssm.size()) == 0,
                   "replay rollback SSM state bit-exact (ckpt=" + std::to_string(ckpt_interval) + ")");
            expect(committed_conv.size() == serial_conv.data.size() * sizeof(float) &&
                       std::memcmp(committed_conv.data(), serial_conv.data.data(), committed_conv.size()) == 0,
                   "replay rollback conv state bit-exact (ckpt=" + std::to_string(ckpt_interval) + ")");
            expect(cpu_state.entry(2U, 0U).frontier == frontier, "attn_kv frontier rewound cleanly");
            for (std::uint32_t pos = 0; pos < frontier; ++pos) {
                const auto kv_row = cpu_state.committed_row(2U, 0U, pos);
                expect(kv_row.size() == kv_floats * sizeof(float) &&
                           std::memcmp(kv_row.data(), serial_kv[pos].data(), kv_row.size()) == 0,
                       "committed KV row matches serial reference");
            }
            expect(cpu_state.committed_row(2U, 0U, frontier).empty(), "rejected KV row is invisible");
        }
    }
}

void test_relu2_moe_routing_and_combine() {
    std::mt19937 rng(505);
    Config c = make_small_config("E", 4U);
    c.n_routed_experts = 16U;
    c.num_experts_per_tok = 6U;
    c.routed_scaling_factor = 2.5f;
    c.norm_topk_prob = true;
    auto w = make_moe_weights(c, rng);
    const auto x = rand_vec(rng, c.hidden, -0.8f, 0.8f);

    // 1. Check ReLU^2 unary activation directly.
    expect(relu2(-3.0f) == 0.0f && relu2(0.0f) == 0.0f && std::fabs(relu2(2.5f) - 6.25f) < 1e-6f, "relu2 scalar");

    // 2. Verify e_score_correction_bias influences SELECTION but NOT the gathered unbiased weight!
    // Force expert 15 to have huge positive correction bias while giving it negative raw logit -> selected, small weight.
    std::fill(w.e_score_correction_bias.begin(), w.e_score_correction_bias.end(), 0.0f);
    w.e_score_correction_bias[15] = 10.0f;
    const auto route = moe_route_token(c, w, x);
    expect(route.indices.size() == 6U && route.weights.size() == 6U, "top-6 routed experts");
    expect(route.indices[0] == 15U, "e_score_correction_bias forced expert 15 to rank 0");

    // Sum of normalized top-6 weights must equal routed_scaling_factor (2.5).
    float w_sum = 0.0f;
    for (float v : route.weights) w_sum += v;
    expect(std::fabs(w_sum - 2.5f) < 1e-5f, "renormed top-6 weights sum to routed_scaling_factor (2.5)");

    // Recompute unbiased sigmoid scores manually and confirm exact weight match.
    std::vector<float> unbiased(c.n_routed_experts);
    for (std::uint32_t e = 0; e < c.n_routed_experts; ++e) {
        float dot = 0.0f;
        for (std::uint32_t i = 0; i < c.hidden; ++i) dot += w.router_weight[e * c.hidden + i] * x[i];
        unbiased[e] = sigmoid(dot);
    }
    float raw_topk_sum = 0.0f;
    for (const auto idx : route.indices) raw_topk_sum += unbiased[idx];
    for (std::size_t k = 0; k < route.indices.size(); ++k) {
        const float expected_w = (unbiased[route.indices[k]] / (raw_topk_sum + 1e-20f)) * 2.5f;
        expect(std::fabs(route.weights[k] - expected_w) < 1e-6f, "weight uses unbiased sigmoid score");
    }

    // 3. Full MoE output equals weighted sum of selected routed experts + shared expert.
    std::vector<float> y_moe(c.hidden), y_manual(c.hidden, 0.0f), tmp(c.hidden);
    moe_forward(c, w, x, 1U, y_moe);
    for (std::size_t k = 0; k < route.indices.size(); ++k) {
        relu2_mlp_forward(c.hidden, w.experts[route.indices[k]], x, tmp);
        for (std::uint32_t i = 0; i < c.hidden; ++i) y_manual[i] += route.weights[k] * tmp[i];
    }
    relu2_mlp_forward(c.hidden, w.shared_expert, x, tmp);
    for (std::uint32_t i = 0; i < c.hidden; ++i) y_manual[i] += tmp[i];
    expect(max_abs_diff(y_moe, y_manual) < 1e-6f, "MoE output equals routed + shared expert sum");
}

void test_nope_gqa_attention() {
    std::mt19937 rng(606);
    // Test exact Cascade-3 GQA ratio 32Q / 2KV (group = 16) with head_dim = 128!
    Config c = make_small_config("*", 4U);
    c.hidden = 32U;
    c.num_attention_heads = 32U;
    c.num_key_value_heads = 2U;
    c.head_dim = 128U;
    c.rotary_dim = 0U;
    validate_config(c);

    const auto aw = make_attn_weights(c, rng);
    const std::uint32_t T = 6U;
    const auto x_seq = rand_vec(rng, T * c.hidden, -0.5f, 0.5f);

    // 1. Multi-token prefill vs token-by-token incremental decode must match.
    AttentionKvState kv_prefill, kv_step;
    kv_prefill.init(c.num_key_value_heads, c.head_dim);
    kv_step.init(c.num_key_value_heads, c.head_dim);
    std::vector<float> y_prefill(T * c.hidden), y_step(T * c.hidden);
    nope_gqa_forward(c, aw, x_seq, T, kv_prefill, y_prefill);
    for (std::uint32_t t = 0; t < T; ++t) {
        nope_gqa_forward(c, aw, std::span<const float>(x_seq).subspan(t * c.hidden, c.hidden), 1U, kv_step,
                         std::span<float>(y_step).subspan(t * c.hidden, c.hidden));
    }
    expect(max_abs_diff(y_prefill, y_step) < 1e-6f, "NoPE GQA 32Q/2KV prefill vs incremental decode");
    expect(kv_prefill.k == kv_step.k && kv_prefill.v == kv_step.v && kv_step.seq_len == T, "KV cache identical");

    // 2. NoPE invariance check: when all T tokens have identical hidden vectors, K and V are identical at every
    //    position (no RoPE rotation!), so softmax weights are uniform [1/t] and output is IDENTICAL at every t!
    std::vector<float> repeated(T * c.hidden);
    for (std::uint32_t t = 0; t < T; ++t) {
        std::copy_n(x_seq.data(), c.hidden, repeated.data() + t * c.hidden);
    }
    AttentionKvState kv_rep;
    kv_rep.init(c.num_key_value_heads, c.head_dim);
    std::vector<float> y_rep(T * c.hidden);
    nope_gqa_forward(c, aw, repeated, T, kv_rep, y_rep);
    for (std::uint32_t t = 1; t < T; ++t) {
        const float err = max_abs_diff(std::span<const float>(y_rep).subspan(0, c.hidden),
                                       std::span<const float>(y_rep).subspan(t * c.hidden, c.hidden));
        expect(err < 1e-5f, "NoPE position invariance for repeated token t=" + std::to_string(t) +
                                " err=" + std::to_string(err));
    }
}

void test_hybrid_backbone_end_to_end() {
    std::mt19937 rng(707);
    const Config c = make_small_config("MEM*EM", 4U);
    BackboneWeights bw;
    bw.embeddings = rand_vec(rng, static_cast<std::size_t>(c.vocab) * c.hidden, -0.4f, 0.4f);
    bw.norm_f = rand_vec(rng, c.hidden, 0.8f, 1.2f);
    bw.lm_head = rand_vec(rng, static_cast<std::size_t>(c.vocab) * c.hidden, -0.25f, 0.25f);
    bw.layers.resize(c.layers);
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        auto& lw = bw.layers[l];
        lw.kind = c.kind(l);
        lw.norm_weight = rand_vec(rng, c.hidden, 0.8f, 1.2f);
        if (lw.kind == LayerKind::mamba2) lw.mamba2 = make_mamba_weights(c, rng);
        else if (lw.kind == LayerKind::moe) lw.moe = make_moe_weights(c, rng);
        else lw.attention = make_attn_weights(c, rng);
    }

    const std::vector<std::uint32_t> prompt = {1, 5, 12, 3, 29, 7, 14, 0, 21, 9, 4, 18, 2};
    const std::vector<std::uint32_t> decode = {6, 15, 22};

    auto st_step = init_backbone_state(c);
    auto st_chunk = init_backbone_state(c);

    const auto logits_p_step = forward_tokens(c, bw, prompt, MambaPrefillMode::step, LogitRows::all, st_step);
    const auto logits_p_chunk = forward_tokens(c, bw, prompt, MambaPrefillMode::chunked_ssd, LogitRows::all, st_chunk);
    expect(max_abs_diff(logits_p_step, logits_p_chunk) < 1e-4f,
           "hybrid backbone prefill logits: step vs chunked SSD");

    for (const auto tok : decode) {
        const std::uint32_t one[1] = {tok};
        const auto ls = forward_tokens(c, bw, one, MambaPrefillMode::step, LogitRows::last, st_step);
        const auto lc = forward_tokens(c, bw, one, MambaPrefillMode::step, LogitRows::last, st_chunk);
        expect(max_abs_diff(ls, lc) < 1e-4f, "post-prefill decode logits match after step vs chunked prefill");
    }
}

}  // namespace

int main() try {
    test_conv1d_with_bias();
    test_mamba_rms_norm_gated();
    test_mamba2_step_vs_chunked_ssd();
    test_replay_rollback_speculative_partial_accept();
    test_relu2_moe_routing_and_combine();
    test_nope_gqa_attention();
    test_hybrid_backbone_end_to_end();
    std::cout << "nemotron_cascade3_mamba2_oracle_tests: " << checks << " checks, " << failures << " failures\n";
    return failures == 0 ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << "FAIL: unexpected exception: " << e.what() << '\n';
    return 1;
}
