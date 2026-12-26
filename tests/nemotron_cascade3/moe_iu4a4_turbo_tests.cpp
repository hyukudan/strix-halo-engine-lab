// Standalone host oracle & shape-alignment verification for Cascade-3 opt-in TURBO IU4 W4A4 MoE adapter.
// Build & run (WSL2 / Linux):
//   g++ -std=c++20 -O2 -fno-fast-math -ffp-contract=off -Isrc -Iinclude
//       tests/nemotron_cascade3/moe_iu4a4_turbo_tests.cpp -o /tmp/moe_iu4a4_turbo_tests && /tmp/moe_iu4a4_turbo_tests

#include "nemotron_cascade3/hip/moe_iu4a4_turbo.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace turbo = strix::nemotron_cascade3::moe_iu4a4_turbo;
namespace rot = strix::core::iu4a4_rot;

namespace {

struct ErrorMetrics {
    double cos_sim = 0.0;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
};

ErrorMetrics compute_metrics(const std::vector<float>& ref, const std::vector<float>& got) {
    double dot = 0.0, n_ref = 0.0, n_got = 0.0, diff2 = 0.0, max_abs = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double r = ref[i], g = got[i];
        dot += r * g;
        n_ref += r * r;
        n_got += g * g;
        const double d = g - r;
        diff2 += d * d;
        const double ad = std::fabs(d);
        if (ad > max_abs) max_abs = ad;
    }
    const double denom = std::sqrt(n_ref) * std::sqrt(n_got);
    return ErrorMetrics{
        denom > 0.0 ? dot / denom : 0.0,
        n_ref > 0.0 ? std::sqrt(diff2 / n_ref) : 0.0,
        max_abs,
    };
}

int test_shape_alignment() {
    if (turbo::pad_to_block128(turbo::kHidden) != 2688U) return 1;
    if (turbo::pad_to_block128(turbo::kMoeIntermediate) != 1920U) return 2;
    if (turbo::pad_to_block128(turbo::kSharedIntermediate) != 3712U) return 3;
    if (turbo::needs_block128_pad(turbo::kHidden)) return 4;
    if (!turbo::needs_block128_pad(turbo::kMoeIntermediate)) return 5;
    if (!turbo::supported_shape(turbo::kHidden, turbo::kMoeIntermediate)) return 6;
    if (turbo::supported_shape(2688U, 1850U)) return 7;  // N=1850 not % 16

    const double ratio = turbo::pad_ratio(turbo::kMoeIntermediate);
    const double expected_ratio = 1920.0 / 1856.0;
    if (std::fabs(ratio - expected_ratio) > 1e-12) return 8;

    const auto ws = turbo::compute_workspace_layout(2048U, 12288U, turbo::kHidden, turbo::kMoeIntermediate);
    if (ws.total_bytes == 0U || (ws.total_bytes % 256U) != 0U) return 9;
    if ((ws.h_pad_f32 % 256U) != 0U || (ws.inner_codes % 256U) != 0U) return 10;

    std::printf("[PASS] shape alignment: H=%u (pad %u), I=%u (pad %u, +%.2f%%), shared=%u, ws_2k=%.2f MiB\n",
                turbo::kHidden, turbo::pad_to_block128(turbo::kHidden),
                turbo::kMoeIntermediate, turbo::pad_to_block128(turbo::kMoeIntermediate),
                (ratio - 1.0) * 100.0, turbo::kSharedIntermediate,
                static_cast<double>(ws.total_bytes) / (1024.0 * 1024.0));
    return 0;
}

int test_fwht128_pad_orthogonality() {
    // Verify that zero-padding K=1856 -> 1920 preserves exact dot product under fwht128.
    constexpr unsigned kSrc = turbo::kMoeIntermediate;
    constexpr unsigned kPad = turbo::kMoeIntermediatePadded;
    std::mt19937 rng(42U);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> x(kPad, 0.0f), w(kPad, 0.0f);
    for (unsigned k = 0; k < kSrc; ++k) {
        x[k] = dist(rng);
        w[k] = dist(rng);
    }
    double ref = 0.0;
    for (unsigned k = 0; k < kSrc; ++k) ref += double(x[k]) * double(w[k]);

    for (unsigned b = 0; b < kPad; b += rot::kBlock) {
        strix::core::a4_tiles::fwht128(x.data() + b);
        strix::core::a4_tiles::fwht128(w.data() + b);
    }
    double rot_dot = 0.0;
    for (unsigned k = 0; k < kPad; ++k) rot_dot += double(x[k]) * double(w[k]);

    const double rel = std::fabs(rot_dot - ref) / std::fabs(ref);
    if (rel > 1e-5) {
        std::fprintf(stderr, "[FAIL] fwht128 pad orthogonality rel_err=%.3e\n", rel);
        return 11;
    }
    std::printf("[PASS] fwht128 zero-pad orthogonality (1856->1920): ref=%.6f rot=%.6f rel_err=%.3e\n",
                ref, rot_dot, rel);
    return 0;
}

int test_unary_relu2_moe_accuracy(rot::WeightRule rule, const char* tag) {
    // Full Cascade-3 unary ReLU^2 MoE chain at real inner dimensions:
    //   up:   [N=128 slice of 1856, K=2688] -> ReLU^2 -> h[128]
    //   down: [N=64 slice of 2688, K=1856 -> pad 1920] -> y[64]
    // Plus full K=1856->1920 single-output sweep on a synthetic heavy-tailed unary-ReLU^2 distribution.
    constexpr unsigned kRows = 8U;
    constexpr unsigned kH = turbo::kHidden;              // 2688 = 21 * 128
    constexpr unsigned kI = turbo::kMoeIntermediate;     // 1856 (1856 % 128 == 64)
    constexpr unsigned kIPad = turbo::kMoeIntermediatePadded;  // 1920 = 15 * 128
    constexpr unsigned kDownOut = 64U;                   // Multiple of 16

    std::mt19937 rng(1337U);
    std::normal_distribution<float> x_dist(0.0f, 1.0f);
    std::normal_distribution<float> w_up_dist(0.0f, 1.0f / std::sqrt(float(kH)));
    std::normal_distribution<float> w_dn_dist(0.0f, 1.0f / std::sqrt(float(kI)));

    // Synthetic routed inputs (with occasional outliers to stress Hadamard-128 rotation).
    std::vector<std::vector<float>> x(kRows, std::vector<float>(kH));
    for (unsigned r = 0; r < kRows; ++r) {
        for (unsigned k = 0; k < kH; ++k) x[r][k] = x_dist(rng);
        x[r][17] *= 8.0f;
        x[r][1024] *= -6.0f;
    }

    // Build full up weights for a 128-col slice and down weights for a 64-col slice (exact K=2688, K=1856->1920).
    // Also test full 1856 -> 1920 down input with synthetic unary ReLU^2 activations h = relu2(z).
    std::vector<std::vector<float>> w_up(128U, std::vector<float>(kH));
    for (unsigned n = 0; n < 128U; ++n)
        for (unsigned k = 0; k < kH; ++k) w_up[n][k] = w_up_dist(rng);

    std::vector<std::uint8_t> up_codes(turbo::weight_code_bytes(kH, 128U), 0U);
    std::vector<float> up_steps(turbo::weight_step_count(kH, 128U), 0.0f);
    turbo::build_expert_matrix_padded(
        [&](unsigned c, float* out) {
            for (unsigned k = 0; k < kH; ++k) out[k] = w_up[c][k];
        },
        kH, 128U, rule, up_codes.data(), up_steps.data());

    std::vector<float> up_ref(kRows * 128U), up_got(kRows * 128U);
    std::vector<float> h_ref_full(kRows * kI), h_got_full(kRows * kI);
    std::vector<float> work_h(kH);
    std::vector<std::int8_t> acodes_h(kH);
    std::vector<std::uint8_t> au_h(kH / rot::kGroupA);

    for (unsigned r = 0; r < kRows; ++r) {
        const float base = turbo::quantise_activation_padded(x[r].data(), kH, kH, work_h.data(), acodes_h.data(), au_h.data());
        for (unsigned n = 0; n < 128U; ++n) {
            float ref = 0.0f;
            for (unsigned k = 0; k < kH; ++k) ref += x[r][k] * w_up[n][k];
            const float got = turbo::dot_ref(acodes_h.data(), au_h.data(), base, up_codes.data(), up_steps.data(), kH, 128U, n);
            up_ref[r * 128U + n] = ref;
            up_got[r * 128U + n] = got;
        }
    }
    const ErrorMetrics m_up = compute_metrics(up_ref, up_got);

    // Full K=1856 -> 1920 down projection on unary ReLU^2 distribution (matches real MoE sparsity & skew).
    std::normal_distribution<float> pre_relu(0.0f, 1.0f);
    for (unsigned r = 0; r < kRows; ++r) {
        for (unsigned k = 0; k < kI; ++k) {
            const float z = pre_relu(rng);
            const float z_q = z + (up_got[r * 128U + (k % 128U)] - up_ref[r * 128U + (k % 128U)]);
            h_ref_full[r * kI + k] = turbo::relu2(z);
            h_got_full[r * kI + k] = turbo::relu2(z_q);
        }
    }
    const ErrorMetrics m_relu2 = compute_metrics(h_ref_full, h_got_full);

    std::vector<std::vector<float>> w_dn(kDownOut, std::vector<float>(kI));
    for (unsigned n = 0; n < kDownOut; ++n)
        for (unsigned k = 0; k < kI; ++k) w_dn[n][k] = w_dn_dist(rng);

    std::vector<std::uint8_t> dn_codes(turbo::weight_code_bytes(kIPad, kDownOut), 0U);
    std::vector<float> dn_steps(turbo::weight_step_count(kIPad, kDownOut), 0.0f);
    turbo::build_expert_matrix_padded(
        [&](unsigned c, float* out) {
            for (unsigned k = 0; k < kI; ++k) out[k] = w_dn[c][k];
        },
        kI, kDownOut, rule, dn_codes.data(), dn_steps.data());

    std::vector<float> dn_ref(kRows * kDownOut), dn_got(kRows * kDownOut);
    std::vector<float> work_i(kIPad);
    std::vector<std::int8_t> acodes_i(kIPad);
    std::vector<std::uint8_t> au_i(kIPad / rot::kGroupA);

    for (unsigned r = 0; r < kRows; ++r) {
        const float base = turbo::quantise_activation_padded(
            h_got_full.data() + r * kI, kI, kIPad, work_i.data(), acodes_i.data(), au_i.data());
        for (unsigned n = 0; n < kDownOut; ++n) {
            float ref = 0.0f;
            for (unsigned k = 0; k < kI; ++k) ref += h_ref_full[r * kI + k] * w_dn[n][k];
            const float got = turbo::dot_ref(acodes_i.data(), au_i.data(), base, dn_codes.data(), dn_steps.data(), kIPad, kDownOut, n);
            dn_ref[r * kDownOut + n] = ref;
            dn_got[r * kDownOut + n] = got;
        }
    }
    const ErrorMetrics m_dn = compute_metrics(dn_ref, dn_got);

    std::printf("[METRICS %s] up   (K=2688):       cos=%.6f rel_l2=%.5f max_abs=%.5f\n",
                tag, m_up.cos_sim, m_up.rel_l2, m_up.max_abs);
    std::printf("[METRICS %s] relu2(up):          cos=%.6f rel_l2=%.5f max_abs=%.5f\n",
                tag, m_relu2.cos_sim, m_relu2.rel_l2, m_relu2.max_abs);
    std::printf("[METRICS %s] down (1856->1920):  cos=%.6f rel_l2=%.5f max_abs=%.5f\n",
                tag, m_dn.cos_sim, m_dn.rel_l2, m_dn.max_abs);

    if (m_up.cos_sim < 0.985 || m_dn.cos_sim < 0.968) {
        std::fprintf(stderr, "[FAIL] accuracy below threshold for %s\n", tag);
        return 20;
    }
    std::printf("[PASS] %s unary ReLU^2 MoE accuracy within TURBO W4A4 envelope\n", tag);
    return 0;
}

}  // namespace

int main() {
    if (const int rc = test_shape_alignment(); rc != 0) return rc;
    if (const int rc = test_fwht128_pad_orthogonality(); rc != 0) return rc;
    if (const int rc = test_unary_relu2_moe_accuracy(rot::WeightRule::amax, "v1-amax"); rc != 0) return rc;
    if (const int rc = test_unary_relu2_moe_accuracy(rot::WeightRule::mse_clip, "v2-mse_clip"); rc != 0) return rc;
    if (const int rc = test_unary_relu2_moe_accuracy(rot::WeightRule::mse_s16, "v3-mse_s16"); rc != 0) return rc;
    std::printf("[ALL PASS] Cascade-3 IU4A4 TURBO MoE adapter host oracle verified.\n");
    return 0;
}
