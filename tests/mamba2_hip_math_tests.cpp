// Host math parity & structural verification for the shared Mamba-2 HIP kernels:
//   - src/ops/recur/mamba2_step_hip.hpp  (Wave32 decode step, conv1d+bias+SiLU, MambaRMSNormGated,
//                                         multi-slot cohort, TP2 head/group sharding, transactional replay)
//   - src/ops/recur/mamba2_chunk_hip.hpp (4-stage chunked SSD prefill + fused MambaRMSNormGated)
//
// Compiles cleanly with g++ -std=c++20 -O2 -Wall -Wextra -Werror (CPU-only, no HIP runtime required)
// and verifies strict parity against the merged FP32 oracle (src/nemotron_cascade3/reference_cpu.cpp).

#include "ops/recur/mamba2_chunk_hip.hpp"
#include "ops/recur/mamba2_step_hip.hpp"
#include "strix/nemotron_cascade3/config.hpp"
#include "strix/nemotron_cascade3/reference_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace strix::ops::recur::mamba2;
namespace c3 = strix::nemotron_cascade3;
namespace ref = strix::nemotron_cascade3::ref;

// ---- Compile-time Wave32 geometry & launch plan assertions ----
constexpr Mamba2Shape kTp1 = Mamba2Shape::cascade3_tp1();
static_assert(kTp1.valid());
static_assert(kTp1.prefers_dwordx4());
static_assert(kTp1.local_heads == 64U);
static_assert(kTp1.head_dim == 64U);
static_assert(kTp1.state_size == 128U);
static_assert(kTp1.local_groups == 8U);
static_assert(kTp1.d_inner() == 4096U);
static_assert(kTp1.group_size() == 512U);
static_assert(kTp1.conv_channels() == 6144U);
static_assert(kTp1.in_proj_width() == 10304U);
static_assert(kTp1.ssm_state_elements() == 64ULL * 64ULL * 128ULL);
static_assert(kTp1.supports_tp(2U));
static_assert(kTp1.supports_tp(4U));
static_assert(kTp1.supports_tp(8U));

constexpr StepLaunchPlan kTp1Plan = make_step_launch_plan(kTp1, 1U);
// 1 workgroup per (mamba_head, p_tile=16) -> 64 * 4 = 256 WGs saturating all 20 WGPs / 40 CUs on gfx1151!
static_assert(kTp1Plan.p_tiles_per_head == 4U);
static_assert(kTp1Plan.ssm_grid_x == 256U);
static_assert(kTp1Plan.ssm_block_x == 128U);
static_assert(kWaveLanes == 32U && kLaneStateFloats == 4U && kWaveStateSpan == 128U);
static_assert(kTp1Plan.norm_grid_x == 8U);

constexpr Mamba2Shape kTp2 = kTp1.shard(2U);
static_assert(kTp2.valid());
static_assert(kTp2.local_heads == 32U);
static_assert(kTp2.local_groups == 4U);
static_assert(kTp2.d_inner() == 2048U);
static_assert(kTp2.group_size() == 512U);  // invariant across TP2 -> ZERO comms in MambaRMSNormGated!
static_assert(kTp2.conv_channels() == 3072U);
static_assert(kTp2.in_proj_width() == 5152U);
constexpr StepLaunchPlan kTp2Plan = make_step_launch_plan(kTp2, 1U);
static_assert(kTp2Plan.ssm_grid_x == 128U);
static_assert(kTp2Plan.norm_grid_x == 4U);

int g_checks = 0;
int g_failures = 0;

void expect(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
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

c3::Config config_from_shape(const Mamba2Shape& s) {
    c3::Config cfg;
    cfg.layers = 1U;
    cfg.hybrid_override_pattern = "M";
    cfg.mamba_num_heads = s.local_heads;
    cfg.mamba_head_dim = s.head_dim;
    cfg.ssm_state_size = s.state_size;
    cfg.n_groups = s.local_groups;
    cfg.conv_kernel = s.conv_kernel;
    cfg.conv_bias = s.conv_bias;
    cfg.norm_before_gate = s.norm_before_gate;
    cfg.chunk_size = s.chunk_size;
    cfg.rms_eps = s.rms_eps;
    return cfg;
}

struct SyntheticLayer {
    Mamba2Shape shape;
    std::vector<float> conv_weight;
    std::vector<float> conv_bias;
    std::vector<float> dt_bias;
    std::vector<float> a_log;
    std::vector<float> d;
    std::vector<float> norm_weight;

    Mamba2LayerWeightsView view() const noexcept {
        return Mamba2LayerWeightsView{
            conv_weight.data(),
            shape.conv_bias ? conv_bias.data() : nullptr,
            dt_bias.data(),
            a_log.data(),
            d.data(),
            norm_weight.data(),
        };
    }
};

SyntheticLayer make_layer(const Mamba2Shape& s, std::mt19937& rng) {
    SyntheticLayer l;
    l.shape = s;
    l.conv_weight = rand_vec(rng, static_cast<std::size_t>(s.conv_channels()) * s.conv_kernel, -0.35f, 0.35f);
    if (s.conv_bias) l.conv_bias = rand_vec(rng, s.conv_channels(), -0.2f, 0.2f);
    l.dt_bias = rand_vec(rng, s.local_heads, -2.2f, -0.4f);
    l.a_log = rand_vec(rng, s.local_heads, -1.0f, 0.8f);
    l.d = rand_vec(rng, s.local_heads, 0.5f, 1.5f);
    l.norm_weight = rand_vec(rng, s.d_inner(), 0.7f, 1.3f);
    return l;
}

// Reference oracle step directly from an interleaved `in_proj` row [z | xBC_raw | dt_raw]
// (replicates reference_cpu::mamba2_forward stages 1-4 excluding linear in_proj/out_proj).
void oracle_step_from_in_proj(
    const c3::Config& cfg,
    const SyntheticLayer& w,
    std::span<const float> in_proj_row,
    c3::MambaConvState& conv_state,
    c3::MambaSsmState& ssm_state,
    std::span<float> out_normed,
    std::vector<float>* y_pre_norm_out = nullptr) {
    const std::uint32_t d_inner = cfg.mamba_d_inner();
    const std::uint32_t conv_ch = cfg.mamba_conv_channels();
    const std::uint32_t gn = cfg.n_groups * cfg.ssm_state_size;
    const std::uint32_t H = cfg.mamba_num_heads;

    const auto z = in_proj_row.subspan(0U, d_inner);
    const auto xbc_raw = in_proj_row.subspan(d_inner, conv_ch);
    const auto dt_raw = in_proj_row.subspan(d_inner + conv_ch, H);

    std::vector<float> xbc_act(conv_ch);
    ref::causal_conv1d_step(xbc_raw, w.conv_weight, w.conv_bias, cfg.conv_bias, conv_state, xbc_act);

    std::vector<float> dt(H);
    for (std::uint32_t h = 0U; h < H; ++h) {
        dt[h] = ref::softplus(dt_raw[h] + w.dt_bias[h]);
    }

    std::vector<float> y(d_inner);
    ref::mamba2_ssm_step(cfg, std::span<const float>(xbc_act).subspan(0U, d_inner),
                         std::span<const float>(xbc_act).subspan(d_inner, gn),
                         std::span<const float>(xbc_act).subspan(d_inner + gn, gn), dt, w.a_log, w.d, ssm_state, y);
    if (y_pre_norm_out != nullptr) *y_pre_norm_out = y;

    ref::mamba_rms_norm_gated(y, z, w.norm_weight, cfg.mamba_group_size(), cfg.rms_eps, cfg.norm_before_gate,
                              out_normed);
}

// ---- Test 1: Decode step parity against reference_cpu.cpp (Cascade-3 full 10304 geometry + edge shapes) ----
void test_decode_step_parity() {
    std::mt19937 rng(202601);

    // 1a. Full Cascade-3 TP1 geometry: H=64, P=64, N=128, G=8, K=4, in_proj=10304, norm_before_gate=false
    {
        const Mamba2Shape shape = Mamba2Shape::cascade3_tp1();
        const c3::Config cfg = config_from_shape(shape);
        const SyntheticLayer w = make_layer(shape, rng);

        c3::MambaConvState conv_ref;
        conv_ref.init(shape.conv_channels(), shape.conv_kernel);
        conv_ref.data = rand_vec(rng, conv_ref.data.size(), -0.3f, 0.3f);

        c3::MambaSsmState ssm_ref;
        ssm_ref.init(shape.local_heads, shape.head_dim, shape.state_size);
        ssm_ref.data = rand_vec(rng, ssm_ref.data.size(), -0.2f, 0.2f);

        std::vector<float> conv_hip = conv_ref.data;
        std::vector<float> ssm_hip = ssm_ref.data;
        std::vector<float> y_scratch(shape.d_inner());
        std::vector<float> out_hip(shape.d_inner());
        std::vector<float> out_ref(shape.d_inner());

        float max_y_err = 0.0f;
        float max_out_err = 0.0f;
        std::vector<float> y_ref;
        for (int step_idx = 0; step_idx < 5; ++step_idx) {
            std::vector<float> in_proj = rand_vec(rng, shape.in_proj_width(), -0.6f, 0.6f);
            std::vector<float> in_proj_hip = in_proj;  // conv1d updates xBC in-place!

            oracle_step_from_in_proj(cfg, w, in_proj, conv_ref, ssm_ref, out_ref, &y_ref);
            host::step(shape, w.view(), in_proj_hip.data(), conv_hip.data(), nullptr, ssm_hip.data(), nullptr,
                       y_scratch.data(), out_hip.data());

            max_y_err = std::max(max_y_err, max_abs_diff(y_scratch, y_ref));
            max_out_err = std::max(max_out_err, max_abs_diff(out_hip, out_ref));
        }
        const float conv_err = max_abs_diff(conv_hip, conv_ref.data);
        const float ssm_err = max_abs_diff(ssm_hip, ssm_ref.data);
        expect(max_y_err < 1e-6f, "Cascade-3 full TP1 (10304) 5-step pre-norm y parity: err=" + std::to_string(max_y_err));
        expect(max_out_err < 1e-5f, "Cascade-3 full TP1 (10304) 5-step decode output parity: err=" + std::to_string(max_out_err));
        expect(conv_err == 0.0f, "Cascade-3 full TP1 conv_state bit-exact parity: err=" + std::to_string(conv_err));
        expect(ssm_err < 1e-6f, "Cascade-3 full TP1 ssm_state parity: err=" + std::to_string(ssm_err));
    }

    // 1b. Non-multiple P=6, N=10 (non-multiple of 4), norm_before_gate=true, and N=160 (>128)
    for (const bool nbg : {false, true}) {
        for (const auto& [P, N] : std::vector<std::pair<std::uint32_t, std::uint32_t>>{{6U, 10U}, {20U, 160U}}) {
            Mamba2Shape shape;
            shape.local_heads = 4U;
            shape.head_dim = P;
            shape.state_size = N;
            shape.local_groups = 2U;
            shape.conv_kernel = 4U;
            shape.conv_bias = true;
            shape.norm_before_gate = nbg;
            shape.chunk_size = 8U;

            const c3::Config cfg = config_from_shape(shape);
            const SyntheticLayer w = make_layer(shape, rng);

            c3::MambaConvState conv_ref;
            conv_ref.init(shape.conv_channels(), shape.conv_kernel);
            conv_ref.data = rand_vec(rng, conv_ref.data.size(), -0.3f, 0.3f);

            c3::MambaSsmState ssm_ref;
            ssm_ref.init(shape.local_heads, shape.head_dim, shape.state_size);
            ssm_ref.data = rand_vec(rng, ssm_ref.data.size(), -0.2f, 0.2f);

            std::vector<float> conv_hip = conv_ref.data;
            std::vector<float> ssm_hip = ssm_ref.data;
            std::vector<float> y_scratch(shape.d_inner());
            std::vector<float> out_hip(shape.d_inner());
            std::vector<float> out_ref(shape.d_inner());

            std::vector<float> in_proj = rand_vec(rng, shape.in_proj_width(), -0.7f, 0.7f);
            std::vector<float> in_proj_hip = in_proj;

            oracle_step_from_in_proj(cfg, w, in_proj, conv_ref, ssm_ref, out_ref);
            host::step(shape, w.view(), in_proj_hip.data(), conv_hip.data(), nullptr, ssm_hip.data(), nullptr,
                       y_scratch.data(), out_hip.data());

            const float err = max_abs_diff(out_hip, out_ref);
            expect(err < 2e-6f, "Edge shape P=" + std::to_string(P) + " N=" + std::to_string(N) +
                                    " nbg=" + std::to_string(nbg) + " parity: err=" + std::to_string(err));
        }
    }

    // 1c. Explicit time_step_limit clamping [dt_min, dt_max]
    {
        const float lo = 0.001f;
        const float hi = 0.1f;
        expect(discretize_dt(-100.0f, 0.0f, lo, hi) == lo, "discretize_dt lower clamp");
        expect(discretize_dt(50.0f, 0.0f, lo, hi) == hi, "discretize_dt upper clamp");
        const float mid = discretize_dt(-3.0f, 0.0f, lo, hi);
        expect(mid > lo && mid < hi && std::fabs(mid - ref::softplus(-3.0f)) < 1e-6f, "discretize_dt interior parity");
        expect(discretize_dt(25.0f, 0.0f, 0.0f, std::numeric_limits<float>::infinity()) == 25.0f,
               "discretize_dt threshold > 20 exact");
    }
}

// ---- Test 2: Multi-slot cohort decode (`grid.y = slot`, sparse row_index, padded stride) ----
void test_multi_slot_cohort_decode() {
    std::mt19937 rng(202602);
    Mamba2Shape shape;
    shape.local_heads = 8U;
    shape.head_dim = 32U;
    shape.state_size = 128U;
    shape.local_groups = 2U;
    shape.conv_kernel = 4U;
    shape.conv_bias = true;
    shape.norm_before_gate = false;
    shape.chunk_size = 16U;

    const c3::Config cfg = config_from_shape(shape);
    const SyntheticLayer w = make_layer(shape, rng);

    constexpr std::uint32_t kSlots = 4U;
    const std::uint32_t row_map[kSlots] = {3U, 0U, 2U, 1U};
    const std::uint32_t in_stride = shape.in_proj_width() + 64U;  // padded stride
    const std::uint32_t y_stride = shape.d_inner() + 32U;
    const std::uint32_t out_stride = shape.d_inner() + 16U;

    std::vector<float> in_proj_batch(static_cast<std::size_t>(kSlots) * in_stride, 0.0f);
    std::vector<float> y_batch(static_cast<std::size_t>(kSlots) * y_stride, 0.0f);
    std::vector<float> out_batch(static_cast<std::size_t>(kSlots) * out_stride, 0.0f);

    std::vector<c3::MambaConvState> conv_refs(kSlots);
    std::vector<c3::MambaSsmState> ssm_refs(kSlots);
    std::vector<std::vector<float>> conv_hips(kSlots);
    std::vector<std::vector<float>> ssm_hips(kSlots);
    std::vector<std::vector<float>> out_refs(kSlots, std::vector<float>(shape.d_inner()));
    std::vector<Mamba2SlotDesc> descs(kSlots);

    for (std::uint32_t s = 0U; s < kSlots; ++s) {
        conv_refs[s].init(shape.conv_channels(), shape.conv_kernel);
        conv_refs[s].data = rand_vec(rng, conv_refs[s].data.size(), -0.3f, 0.3f);
        ssm_refs[s].init(shape.local_heads, shape.head_dim, shape.state_size);
        ssm_refs[s].data = rand_vec(rng, ssm_refs[s].data.size(), -0.25f, 0.25f);
        conv_hips[s] = conv_refs[s].data;
        ssm_hips[s] = ssm_refs[s].data;

        const std::vector<float> row = rand_vec(rng, shape.in_proj_width(), -0.6f, 0.6f);
        std::copy(row.begin(), row.end(), in_proj_batch.data() + static_cast<std::size_t>(row_map[s]) * in_stride);
        oracle_step_from_in_proj(cfg, w, row, conv_refs[s], ssm_refs[s], out_refs[s]);

        descs[s].row_index = row_map[s];
        descs[s].conv_state_in = conv_hips[s].data();
        descs[s].ssm_state_in = ssm_hips[s].data();
    }

    host::step_slots(shape, w.view(), kSlots, descs.data(), in_proj_batch.data(), in_stride, y_batch.data(), y_stride,
                     out_batch.data(), out_stride);

    float max_err = 0.0f;
    float max_ssm_err = 0.0f;
    for (std::uint32_t s = 0U; s < kSlots; ++s) {
        const std::span<const float> got(out_batch.data() + static_cast<std::size_t>(row_map[s]) * out_stride,
                                         shape.d_inner());
        max_err = std::max(max_err, max_abs_diff(got, out_refs[s]));
        max_ssm_err = std::max(max_ssm_err, max_abs_diff(ssm_hips[s], ssm_refs[s].data));
        expect(max_abs_diff(conv_hips[s], conv_refs[s].data) == 0.0f,
               "Cohort slot " + std::to_string(s) + " conv_state exact");
    }
    expect(max_err < 1e-5f, "Multi-slot cohort decode output parity: err=" + std::to_string(max_err));
    expect(max_ssm_err < 1e-6f, "Multi-slot cohort decode ssm_state parity: err=" + std::to_string(max_ssm_err));
}

// ---- Test 3: Chunked SSD prefill parity (chunk_size=128, non-multiple tails, non-zero init state) ----
void test_chunked_ssd_prefill_parity() {
    std::mt19937 rng(202603);

    // 3a. Direct SSD parity vs ref::mamba2_ssd_chunked across chunk_size=128 with non-multiple tails & non-zero init state
    for (const std::uint32_t seq_len : {1U, 13U, 128U, 135U, 263U}) {
        Mamba2Shape shape;
        shape.local_heads = 8U;
        shape.head_dim = 16U;
        shape.state_size = 128U;
        shape.local_groups = 2U;
        shape.conv_kernel = 4U;
        shape.chunk_size = 128U;

        const c3::Config cfg = config_from_shape(shape);
        const SyntheticLayer w = make_layer(shape, rng);

        const auto x_seq = rand_vec(rng, static_cast<std::size_t>(seq_len) * shape.d_inner(), -0.4f, 0.4f);
        const auto b_seq = rand_vec(rng, static_cast<std::size_t>(seq_len) * shape.gn(), -0.35f, 0.35f);
        const auto c_seq = rand_vec(rng, static_cast<std::size_t>(seq_len) * shape.gn(), -0.35f, 0.35f);
        const auto dt_seq = rand_vec(rng, static_cast<std::size_t>(seq_len) * shape.local_heads, 0.01f, 0.25f);

        c3::MambaSsmState ssm_ref;
        ssm_ref.init(shape.local_heads, shape.head_dim, shape.state_size);
        ssm_ref.data = rand_vec(rng, ssm_ref.data.size(), -0.3f, 0.3f);

        std::vector<float> ssm_hip = ssm_ref.data;
        std::vector<float> y_ref(static_cast<std::size_t>(seq_len) * shape.d_inner());
        std::vector<float> y_hip(static_cast<std::size_t>(seq_len) * shape.d_inner());

        ref::mamba2_ssd_chunked(cfg, x_seq, b_seq, c_seq, dt_seq, w.a_log, w.d, seq_len, ssm_ref, y_ref);

        const Mamba2ChunkWorkspaceLayout ws_layout = make_chunk_workspace_layout(shape, seq_len, false);
        std::vector<float> workspace(ws_layout.total_floats, 0.0f);
        host::ssd_chunked(shape, seq_len, x_seq.data(), 0U, b_seq.data(), 0U, c_seq.data(), 0U, dt_seq.data(), 0U,
                          nullptr, w.a_log.data(), w.d.data(), ssm_hip.data(), ssm_hip.data(), y_hip.data(), 0U,
                          workspace.data());

        const float y_err = max_abs_diff(y_hip, y_ref);
        const float s_err = max_abs_diff(ssm_hip, ssm_ref.data);
        expect(y_err < 2e-5f, "Chunked SSD (Q=128) y parity seq_len=" + std::to_string(seq_len) +
                                  ": err=" + std::to_string(y_err));
        expect(s_err < 2e-5f, "Chunked SSD (Q=128) final state parity seq_len=" + std::to_string(seq_len) +
                                  ": err=" + std::to_string(s_err));
    }

    // 3b. Full chunk_prefill (Conv1d + SSD + fused MambaRMSNormGated) on interleaved in_proj vs serial oracle steps
    {
        Mamba2Shape shape;
        shape.local_heads = 8U;
        shape.head_dim = 64U;
        shape.state_size = 128U;
        shape.local_groups = 2U;
        shape.conv_kernel = 4U;
        shape.conv_bias = true;
        shape.norm_before_gate = false;
        shape.chunk_size = 128U;

        const std::uint32_t seq_len = 141U;  // non-multiple of 128 (128 + 13 tail)
        const c3::Config cfg = config_from_shape(shape);
        const SyntheticLayer w = make_layer(shape, rng);

        c3::MambaConvState conv_ref;
        conv_ref.init(shape.conv_channels(), shape.conv_kernel);
        conv_ref.data = rand_vec(rng, conv_ref.data.size(), -0.3f, 0.3f);

        c3::MambaSsmState ssm_ref;
        ssm_ref.init(shape.local_heads, shape.head_dim, shape.state_size);
        ssm_ref.data = rand_vec(rng, ssm_ref.data.size(), -0.25f, 0.25f);

        std::vector<float> conv_hip = conv_ref.data;
        std::vector<float> ssm_hip = ssm_ref.data;

        const std::uint32_t in_stride = shape.in_proj_width();
        std::vector<float> in_proj_seq = rand_vec(rng, static_cast<std::size_t>(seq_len) * in_stride, -0.5f, 0.5f);
        std::vector<float> in_proj_hip = in_proj_seq;

        std::vector<float> out_ref(static_cast<std::size_t>(seq_len) * shape.d_inner());
        for (std::uint32_t t = 0U; t < seq_len; ++t) {
            oracle_step_from_in_proj(
                cfg, w, std::span<const float>(in_proj_seq).subspan(static_cast<std::size_t>(t) * in_stride, in_stride),
                conv_ref, ssm_ref,
                std::span<float>(out_ref).subspan(static_cast<std::size_t>(t) * shape.d_inner(), shape.d_inner()));
        }

        const Mamba2ChunkWorkspaceLayout ws_layout = make_chunk_workspace_layout(shape, seq_len, true);
        std::vector<float> workspace(ws_layout.total_floats, 0.0f);
        std::vector<float> out_hip(static_cast<std::size_t>(seq_len) * shape.d_inner());

        host::chunk_prefill(shape, w.view(), seq_len, in_proj_hip.data(), in_stride, conv_hip.data(), conv_hip.data(),
                            ssm_hip.data(), ssm_hip.data(), out_hip.data(), 0U, workspace.data());

        const float out_err = max_abs_diff(out_hip, out_ref);
        const float conv_err = max_abs_diff(conv_hip, conv_ref.data);
        const float ssm_err = max_abs_diff(ssm_hip, ssm_ref.data);
        expect(out_err < 3e-5f, "Full chunk_prefill (Q=128, T=141) fused norm output parity: err=" + std::to_string(out_err));
        expect(conv_err == 0.0f, "Full chunk_prefill conv_state exact parity: err=" + std::to_string(conv_err));
        expect(ssm_err < 2e-5f, "Full chunk_prefill ssm_state parity: err=" + std::to_string(ssm_err));
    }

    // 3c. Edge chunk geometry Q=160 (>128 multi-tile cumsum) & P=80 (>64 multi-p_tile_64)
    {
        Mamba2Shape shape;
        shape.local_heads = 4U;
        shape.head_dim = 80U;
        shape.state_size = 64U;
        shape.local_groups = 2U;
        shape.conv_kernel = 4U;
        shape.chunk_size = 160U;

        const std::uint32_t seq_len = 175U;
        const c3::Config cfg = config_from_shape(shape);
        const SyntheticLayer w = make_layer(shape, rng);

        const auto x_seq = rand_vec(rng, static_cast<std::size_t>(seq_len) * shape.d_inner(), -0.35f, 0.35f);
        const auto b_seq = rand_vec(rng, static_cast<std::size_t>(seq_len) * shape.gn(), -0.35f, 0.35f);
        const auto c_seq = rand_vec(rng, static_cast<std::size_t>(seq_len) * shape.gn(), -0.35f, 0.35f);
        const auto dt_seq = rand_vec(rng, static_cast<std::size_t>(seq_len) * shape.local_heads, 0.01f, 0.2f);

        c3::MambaSsmState ssm_ref;
        ssm_ref.init(shape.local_heads, shape.head_dim, shape.state_size);
        ssm_ref.data = rand_vec(rng, ssm_ref.data.size(), -0.2f, 0.2f);
        std::vector<float> ssm_hip = ssm_ref.data;
        std::vector<float> y_ref(static_cast<std::size_t>(seq_len) * shape.d_inner());
        std::vector<float> y_hip(static_cast<std::size_t>(seq_len) * shape.d_inner());

        ref::mamba2_ssd_chunked(cfg, x_seq, b_seq, c_seq, dt_seq, w.a_log, w.d, seq_len, ssm_ref, y_ref);

        const Mamba2ChunkWorkspaceLayout ws_layout = make_chunk_workspace_layout(shape, seq_len, false);
        std::vector<float> workspace(ws_layout.total_floats, 0.0f);
        host::ssd_chunked(shape, seq_len, x_seq.data(), 0U, b_seq.data(), 0U, c_seq.data(), 0U, dt_seq.data(), 0U,
                          nullptr, w.a_log.data(), w.d.data(), ssm_hip.data(), ssm_hip.data(), y_hip.data(), 0U,
                          workspace.data());

        expect(max_abs_diff(y_hip, y_ref) < 3e-5f, "Edge Q=160 P=80 SSD y parity");
        expect(max_abs_diff(ssm_hip, ssm_ref.data) < 3e-5f, "Edge Q=160 P=80 SSD final state parity");
    }
}

// Helper to slice a full TP1 layer, in_proj sequence, and initial states onto rank `r` of `world_size`.
SyntheticLayer slice_layer(const SyntheticLayer& full, const Mamba2TpSlice& sl) {
    const Mamba2Shape& fs = full.shape;
    const Mamba2Shape& ls = sl.local_shape;
    SyntheticLayer out;
    out.shape = ls;

    // Conv channels layout: [x (d_inner) | B (gn) | C (gn)]
    auto slice_conv_vec = [&](const std::vector<float>& src, std::uint32_t stride_per_ch) {
        std::vector<float> dst(static_cast<std::size_t>(ls.conv_channels()) * stride_per_ch);
        auto copy_part = [&](std::uint32_t dst_ch, std::uint32_t src_ch, std::uint32_t count) {
            std::copy_n(src.data() + static_cast<std::size_t>(src_ch) * stride_per_ch,
                        static_cast<std::size_t>(count) * stride_per_ch,
                        dst.data() + static_cast<std::size_t>(dst_ch) * stride_per_ch);
        };
        copy_part(0U, sl.d_inner_begin, ls.d_inner());
        copy_part(ls.d_inner(), fs.d_inner() + sl.gn_begin, ls.gn());
        copy_part(ls.d_inner() + ls.gn(), fs.d_inner() + fs.gn() + sl.gn_begin, ls.gn());
        return dst;
    };

    out.conv_weight = slice_conv_vec(full.conv_weight, fs.conv_kernel);
    if (fs.conv_bias) out.conv_bias = slice_conv_vec(full.conv_bias, 1U);
    out.dt_bias.assign(full.dt_bias.begin() + sl.head_begin, full.dt_bias.begin() + sl.head_begin + ls.local_heads);
    out.a_log.assign(full.a_log.begin() + sl.head_begin, full.a_log.begin() + sl.head_begin + ls.local_heads);
    out.d.assign(full.d.begin() + sl.head_begin, full.d.begin() + sl.head_begin + ls.local_heads);
    out.norm_weight.assign(full.norm_weight.begin() + sl.d_inner_begin,
                           full.norm_weight.begin() + sl.d_inner_begin + ls.d_inner());
    return out;
}

std::vector<float> slice_in_proj_seq(
    const Mamba2Shape& full_shape, const Mamba2TpSlice& sl, std::span<const float> full_seq, std::uint32_t seq_len) {
    const Mamba2Shape& ls = sl.local_shape;
    std::vector<float> local_seq(static_cast<std::size_t>(seq_len) * ls.in_proj_width());
    for (std::uint32_t t = 0U; t < seq_len; ++t) {
        const float* src = full_seq.data() + static_cast<std::size_t>(t) * full_shape.in_proj_width();
        float* dst = local_seq.data() + static_cast<std::size_t>(t) * ls.in_proj_width();
        // z
        std::copy_n(src + sl.d_inner_begin, ls.d_inner(), dst);
        // x
        std::copy_n(src + full_shape.d_inner() + sl.d_inner_begin, ls.d_inner(), dst + ls.d_inner());
        // B
        std::copy_n(src + full_shape.d_inner() + full_shape.d_inner() + sl.gn_begin, ls.gn(),
                    dst + ls.d_inner() + ls.d_inner());
        // C
        std::copy_n(src + full_shape.d_inner() + full_shape.d_inner() + full_shape.gn() + sl.gn_begin, ls.gn(),
                    dst + ls.d_inner() + ls.d_inner() + ls.gn());
        // dt_raw
        std::copy_n(src + full_shape.dt_offset() + sl.head_begin, ls.local_heads, dst + ls.dt_offset());
    }
    return local_seq;
}

std::vector<float> slice_conv_state(const Mamba2Shape& fs, const Mamba2TpSlice& sl, std::span<const float> full_cs) {
    const Mamba2Shape& ls = sl.local_shape;
    const std::uint32_t K = fs.conv_kernel;
    std::vector<float> dst(ls.conv_state_elements());
    auto cp = [&](std::uint32_t dc, std::uint32_t sc, std::uint32_t cnt) {
        std::copy_n(full_cs.data() + static_cast<std::size_t>(sc) * K, static_cast<std::size_t>(cnt) * K,
                    dst.data() + static_cast<std::size_t>(dc) * K);
    };
    cp(0U, sl.d_inner_begin, ls.d_inner());
    cp(ls.d_inner(), fs.d_inner() + sl.gn_begin, ls.gn());
    cp(ls.d_inner() + ls.gn(), fs.d_inner() + fs.gn() + sl.gn_begin, ls.gn());
    return dst;
}

std::vector<float> slice_ssm_state(const Mamba2Shape& fs, const Mamba2TpSlice& sl, std::span<const float> full_ssm) {
    const Mamba2Shape& ls = sl.local_shape;
    const std::size_t head_elems = static_cast<std::size_t>(fs.head_dim) * fs.state_size;
    std::vector<float> dst(ls.ssm_state_elements());
    std::copy_n(full_ssm.data() + static_cast<std::size_t>(sl.head_begin) * head_elems, ls.ssm_state_elements(),
                dst.data());
    return dst;
}

// ---- Test 4: TP2 Head/Group Sharding Equivalence (64->32 heads, 8->4 groups, ZERO comms!) ----
void test_tp2_head_group_sharding_equivalence() {
    std::mt19937 rng(202604);
    const Mamba2Shape full = Mamba2Shape::cascade3_tp1();
    const Mamba2TpSlice sl0 = Mamba2TpSlice::make(full, 0U, 2U);
    const Mamba2TpSlice sl1 = Mamba2TpSlice::make(full, 1U, 2U);

    const SyntheticLayer w_full = make_layer(full, rng);
    const SyntheticLayer w0 = slice_layer(w_full, sl0);
    const SyntheticLayer w1 = slice_layer(w_full, sl1);

    const std::vector<float> conv_init_full = rand_vec(rng, full.conv_state_elements(), -0.3f, 0.3f);
    const std::vector<float> ssm_init_full = rand_vec(rng, full.ssm_state_elements(), -0.25f, 0.25f);

    // 4a. Decode step TP1 vs TP2 (bit-exact across 3 sequential tokens!)
    {
        std::vector<float> conv_f = conv_init_full, ssm_f = ssm_init_full;
        std::vector<float> conv_0 = slice_conv_state(full, sl0, conv_init_full);
        std::vector<float> conv_1 = slice_conv_state(full, sl1, conv_init_full);
        std::vector<float> ssm_0 = slice_ssm_state(full, sl0, ssm_init_full);
        std::vector<float> ssm_1 = slice_ssm_state(full, sl1, ssm_init_full);

        std::vector<float> yf(full.d_inner()), out_f(full.d_inner());
        std::vector<float> y0(sl0.local_shape.d_inner()), out_0(sl0.local_shape.d_inner());
        std::vector<float> y1(sl1.local_shape.d_inner()), out_1(sl1.local_shape.d_inner());

        for (int t = 0; t < 3; ++t) {
            std::vector<float> proj_f = rand_vec(rng, full.in_proj_width(), -0.6f, 0.6f);
            std::vector<float> proj_0 = slice_in_proj_seq(full, sl0, proj_f, 1U);
            std::vector<float> proj_1 = slice_in_proj_seq(full, sl1, proj_f, 1U);

            host::step(full, w_full.view(), proj_f.data(), conv_f.data(), nullptr, ssm_f.data(), nullptr, yf.data(),
                       out_f.data());
            host::step(sl0.local_shape, w0.view(), proj_0.data(), conv_0.data(), nullptr, ssm_0.data(), nullptr,
                       y0.data(), out_0.data());
            host::step(sl1.local_shape, w1.view(), proj_1.data(), conv_1.data(), nullptr, ssm_1.data(), nullptr,
                       y1.data(), out_1.data());

            std::vector<float> out_joined;
            out_joined.reserve(full.d_inner());
            out_joined.insert(out_joined.end(), out_0.begin(), out_0.end());
            out_joined.insert(out_joined.end(), out_1.begin(), out_1.end());
            expect(max_abs_diff(out_joined, out_f) == 0.0f,
                   "TP2 decode step token " + std::to_string(t) + " bit-exact vs TP1 (ZERO comms)");
        }
        std::vector<float> ssm_joined;
        ssm_joined.reserve(full.ssm_state_elements());
        ssm_joined.insert(ssm_joined.end(), ssm_0.begin(), ssm_0.end());
        ssm_joined.insert(ssm_joined.end(), ssm_1.begin(), ssm_1.end());
        expect(max_abs_diff(ssm_joined, ssm_f) == 0.0f, "TP2 decode final SSM state bit-exact vs TP1");
    }

    // 4b. Chunked SSD prefill TP1 vs TP2 (seq_len=19, chunk_size=128 on full Cascade-3 64H->32H, 8G->4G)
    {
        const std::uint32_t seq_len = 19U;
        std::vector<float> conv_f = conv_init_full, ssm_f = ssm_init_full;
        std::vector<float> conv_0 = slice_conv_state(full, sl0, conv_init_full);
        std::vector<float> conv_1 = slice_conv_state(full, sl1, conv_init_full);
        std::vector<float> ssm_0 = slice_ssm_state(full, sl0, ssm_init_full);
        std::vector<float> ssm_1 = slice_ssm_state(full, sl1, ssm_init_full);

        std::vector<float> proj_f = rand_vec(rng, static_cast<std::size_t>(seq_len) * full.in_proj_width(), -0.5f, 0.5f);
        std::vector<float> proj_0 = slice_in_proj_seq(full, sl0, proj_f, seq_len);
        std::vector<float> proj_1 = slice_in_proj_seq(full, sl1, proj_f, seq_len);

        std::vector<float> ws_f(make_chunk_workspace_layout(full, seq_len, true).total_floats);
        std::vector<float> ws_0(make_chunk_workspace_layout(sl0.local_shape, seq_len, true).total_floats);
        std::vector<float> ws_1(make_chunk_workspace_layout(sl1.local_shape, seq_len, true).total_floats);

        std::vector<float> out_f(static_cast<std::size_t>(seq_len) * full.d_inner());
        std::vector<float> out_0(static_cast<std::size_t>(seq_len) * sl0.local_shape.d_inner());
        std::vector<float> out_1(static_cast<std::size_t>(seq_len) * sl1.local_shape.d_inner());

        host::chunk_prefill(full, w_full.view(), seq_len, proj_f.data(), 0U, conv_f.data(), conv_f.data(),
                            ssm_f.data(), ssm_f.data(), out_f.data(), 0U, ws_f.data());
        host::chunk_prefill(sl0.local_shape, w0.view(), seq_len, proj_0.data(), 0U, conv_0.data(), conv_0.data(),
                            ssm_0.data(), ssm_0.data(), out_0.data(), 0U, ws_0.data());
        host::chunk_prefill(sl1.local_shape, w1.view(), seq_len, proj_1.data(), 0U, conv_1.data(), conv_1.data(),
                            ssm_1.data(), ssm_1.data(), out_1.data(), 0U, ws_1.data());

        float max_row_err = 0.0f;
        for (std::uint32_t t = 0U; t < seq_len; ++t) {
            std::vector<float> joined;
            joined.reserve(full.d_inner());
            const auto off0 = static_cast<std::size_t>(t) * sl0.local_shape.d_inner();
            const auto off1 = static_cast<std::size_t>(t) * sl1.local_shape.d_inner();
            joined.insert(joined.end(), out_0.begin() + static_cast<std::ptrdiff_t>(off0),
                          out_0.begin() + static_cast<std::ptrdiff_t>(off0 + sl0.local_shape.d_inner()));
            joined.insert(joined.end(), out_1.begin() + static_cast<std::ptrdiff_t>(off1),
                          out_1.begin() + static_cast<std::ptrdiff_t>(off1 + sl1.local_shape.d_inner()));
            const std::span<const float> ref_row(out_f.data() + static_cast<std::size_t>(t) * full.d_inner(),
                                                 full.d_inner());
            max_row_err = std::max(max_row_err, max_abs_diff(joined, ref_row));
        }
        expect(max_row_err == 0.0f, "TP2 chunk_prefill (64H->32H, 8G->4G) bit-exact vs TP1");

        std::vector<float> ssm_joined;
        ssm_joined.reserve(full.ssm_state_elements());
        ssm_joined.insert(ssm_joined.end(), ssm_0.begin(), ssm_0.end());
        ssm_joined.insert(ssm_joined.end(), ssm_1.begin(), ssm_1.end());
        expect(max_abs_diff(ssm_joined, ssm_f) == 0.0f, "TP2 chunk_prefill final SSM state bit-exact vs TP1");
    }
}

// ---- Test 5: Transactional replay rollback (single-slot 0..draft_len + multi-slot cohort) ----
void test_transactional_replay_rollback() {
    std::mt19937 rng(202605);
    Mamba2Shape shape;
    shape.local_heads = 8U;
    shape.head_dim = 32U;
    shape.state_size = 128U;
    shape.local_groups = 2U;
    shape.conv_kernel = 4U;
    shape.conv_bias = true;
    shape.norm_before_gate = false;
    shape.chunk_size = 16U;

    const c3::Config cfg = config_from_shape(shape);
    const SyntheticLayer w = make_layer(shape, rng);

    const std::vector<float> conv_pub = rand_vec(rng, shape.conv_state_elements(), -0.35f, 0.35f);
    const std::vector<float> ssm_pub = rand_vec(rng, shape.ssm_state_elements(), -0.25f, 0.25f);

    // Draft 6 speculative tokens from published state, capturing conv_tape and packed ssm_tape.
    constexpr std::uint32_t kDraft = 6U;
    std::vector<std::vector<float>> draft_projs(kDraft);
    std::vector<float> conv_tape(static_cast<std::size_t>(kDraft) * shape.conv_channels());
    std::vector<float> ssm_tape(static_cast<std::size_t>(kDraft) * shape.ssm_replay_input_floats());

    std::vector<float> conv_spec = conv_pub;
    std::vector<float> ssm_spec = ssm_pub;
    std::vector<float> y_tmp(shape.d_inner()), out_tmp(shape.d_inner());

    for (std::uint32_t t = 0U; t < kDraft; ++t) {
        draft_projs[t] = rand_vec(rng, shape.in_proj_width(), -0.55f, 0.55f);
        std::vector<float> proj_copy = draft_projs[t];
        host::step(shape, w.view(), proj_copy.data(), conv_spec.data(), nullptr, ssm_spec.data(), nullptr,
                   y_tmp.data(), out_tmp.data(), nullptr,
                   conv_tape.data() + static_cast<std::size_t>(t) * shape.conv_channels(),
                   ssm_tape.data() + static_cast<std::size_t>(t) * shape.ssm_replay_input_floats());
    }

    // Verify EVERY possible accepted prefix 0..6 (covers accepted==0, 0<acc<K, acc==K, acc>K)!
    for (std::uint32_t accepted = 0U; accepted <= kDraft; ++accepted) {
        // Clean serial reference run of 0..accepted-1 on reference_cpu.cpp
        c3::MambaConvState conv_ref;
        conv_ref.init(shape.conv_channels(), shape.conv_kernel);
        conv_ref.data = conv_pub;
        c3::MambaSsmState ssm_ref;
        ssm_ref.init(shape.local_heads, shape.head_dim, shape.state_size);
        ssm_ref.data = ssm_pub;
        std::vector<float> out_ref(shape.d_inner());
        for (std::uint32_t t = 0U; t < accepted; ++t) {
            oracle_step_from_in_proj(cfg, w, draft_projs[t], conv_ref, ssm_ref, out_ref);
        }

        // Replay via HIP host::replay from published state + captured tapes
        std::vector<float> conv_replayed(shape.conv_state_elements(), -999.0f);
        std::vector<float> ssm_replayed(shape.ssm_state_elements(), -999.0f);
        host::replay(shape, w.a_log.data(), conv_pub.data(), conv_replayed.data(), conv_tape.data(), ssm_pub.data(),
                     ssm_replayed.data(), ssm_tape.data(), accepted);

        const float conv_err = max_abs_diff(conv_replayed, conv_ref.data);
        const float ssm_err = max_abs_diff(ssm_replayed, ssm_ref.data);
        expect(conv_err == 0.0f,
               "Replay conv_state accepted=" + std::to_string(accepted) + " bit-exact vs serial oracle");
        expect(ssm_err < 1e-6f,
               "Replay ssm_state accepted=" + std::to_string(accepted) + " parity: err=" + std::to_string(ssm_err));

        // Also cross-check against reference_cpu::make_mamba_{conv,ssm}_replay_update!
        auto conv_upd = ref::make_mamba_conv_replay_update(cfg);
        auto ssm_upd = ref::make_mamba_ssm_replay_update(cfg, w.a_log);
        std::vector<std::byte> c_cur(conv_pub.size() * sizeof(float)), c_nxt(c_cur.size());
        std::vector<std::byte> s_cur(ssm_pub.size() * sizeof(float)), s_nxt(s_cur.size());
        std::memcpy(c_cur.data(), conv_pub.data(), c_cur.size());
        std::memcpy(s_cur.data(), ssm_pub.data(), s_cur.size());
        for (std::uint32_t t = 0U; t < accepted; ++t) {
            const auto* ct = reinterpret_cast<const std::byte*>(conv_tape.data() +
                                                                static_cast<std::size_t>(t) * shape.conv_channels());
            const auto* st = reinterpret_cast<const std::byte*>(
                ssm_tape.data() + static_cast<std::size_t>(t) * shape.ssm_replay_input_floats());
            conv_upd(t, c_cur, std::span<const std::byte>(ct, shape.conv_channels() * sizeof(float)), c_nxt);
            ssm_upd(t, s_cur, std::span<const std::byte>(st, shape.ssm_replay_input_floats() * sizeof(float)), s_nxt);
            c_cur.swap(c_nxt);
            s_cur.swap(s_nxt);
        }
        std::vector<float> c_txn(shape.conv_state_elements()), s_txn(shape.ssm_state_elements());
        std::memcpy(c_txn.data(), c_cur.data(), c_cur.size());
        std::memcpy(s_txn.data(), s_cur.data(), s_cur.size());
        expect(max_abs_diff(conv_replayed, c_txn) == 0.0f,
               "Replay conv_state accepted=" + std::to_string(accepted) + " bit-exact vs Txn replay update");
        expect(max_abs_diff(ssm_replayed, s_txn) == 0.0f,
               "Replay ssm_state accepted=" + std::to_string(accepted) + " bit-exact vs Txn replay update");
    }

    // Multi-slot replay_slots with mixed host `accepted` and device-pointer `d_accepted`
    {
        const std::uint32_t acc_vals[4] = {0U, 2U, 4U, 6U};
        std::vector<std::vector<float>> c_out(4, std::vector<float>(shape.conv_state_elements(), -1.0f));
        std::vector<std::vector<float>> s_out(4, std::vector<float>(shape.ssm_state_elements(), -1.0f));
        Mamba2ReplaySlotDesc slots[4]{};
        for (int i = 0; i < 4; ++i) {
            slots[i].conv_state_published = conv_pub.data();
            slots[i].conv_state_out = c_out[i].data();
            slots[i].conv_tape = conv_tape.data();
            slots[i].ssm_state_published = ssm_pub.data();
            slots[i].ssm_state_out = s_out[i].data();
            slots[i].ssm_tape = ssm_tape.data();
            if ((i & 1) == 0) {
                slots[i].accepted = acc_vals[i];
                slots[i].d_accepted = nullptr;
            } else {
                slots[i].accepted = 99U;  // overridden by d_accepted!
                slots[i].d_accepted = &acc_vals[i];
            }
        }
        host::replay_slots(shape, w.a_log.data(), 4U, slots);

        for (int i = 0; i < 4; ++i) {
            std::vector<float> c_single(shape.conv_state_elements()), s_single(shape.ssm_state_elements());
            host::replay(shape, w.a_log.data(), conv_pub.data(), c_single.data(), conv_tape.data(), ssm_pub.data(),
                         s_single.data(), ssm_tape.data(), acc_vals[i]);
            expect(max_abs_diff(c_out[i], c_single) == 0.0f, "replay_slots slot " + std::to_string(i) + " conv exact");
            expect(max_abs_diff(s_out[i], s_single) == 0.0f, "replay_slots slot " + std::to_string(i) + " ssm exact");
        }
    }
}

}  // namespace

int main() {
    test_decode_step_parity();
    test_multi_slot_cohort_decode();
    test_chunked_ssd_prefill_parity();
    test_tp2_head_group_sharding_equivalence();
    test_transactional_replay_rollback();

    std::cout << "mamba2_hip_math_tests: " << g_checks << " checks, " << g_failures << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
