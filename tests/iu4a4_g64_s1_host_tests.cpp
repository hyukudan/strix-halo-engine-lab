#include "core/iu4a4_dense_types.hpp"
#include "core/iu4a4_rot.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string_view>
#include <vector>

namespace rot = strix::core::iu4a4_rot;
namespace dense = strix::core::iu4a4_dense;

static int g_failures = 0;

static void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

static void check_act_cache_key() {
    const float buf_a[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float buf_b[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    dense::ActCacheKey key{};

    check(!key.matches(buf_a, 16U, 128U, 32U, 1.0f), "empty cache must not match");

    // Set G32 unclipped
    key.set(buf_a, 16U, 128U, 32U, 1.0f);
    check(key.matches(buf_a, 16U, 128U, 32U, 1.0f), "G32/1.0 exact match");
    check(key.matches(buf_a, 16U, 128U), "G32/1.0 default-arg match");
    check(!key.matches(buf_a, 16U, 128U, 64U, 1.0f), "G32 cache must reject G64/1.0");
    check(!key.matches(buf_a, 16U, 128U, 64U, 0.9f), "G32 cache must reject G64/0.9");
    check(!key.matches(buf_a, 16U, 128U, 32U, 0.9f), "G32/1.0 cache must reject G32/0.9");
    check(!key.matches(buf_b, 16U, 128U, 32U, 1.0f), "different pointer must not match");
    check(!key.matches(buf_a, 32U, 128U, 32U, 1.0f), "different rows must not match");
    check(!key.matches(buf_a, 16U, 256U, 32U, 1.0f), "different in must not match");

    // Set G64 + 0.9 clip (Opus S1)
    key.set(buf_a, 16U, 128U, 64U, 0.9f);
    check(key.matches(buf_a, 16U, 128U, 64U, 0.9f), "G64/0.9 exact match");
    check(!key.matches(buf_a, 16U, 128U, 64U, 1.0f), "G64/0.9 cache must reject G64/1.0");
    check(!key.matches(buf_a, 16U, 128U, 32U, 1.0f), "G64/0.9 cache must reject G32/1.0");
    check(!key.matches(buf_a, 16U, 128U, 32U, 0.9f), "G64/0.9 cache must reject G32/0.9");
    check(!key.matches(buf_a, 16U, 128U), "G64/0.9 cache must reject default G32/1.0");

    // Invalidate
    key.invalidate();
    check(!key.matches(buf_a, 16U, 128U, 64U, 0.9f), "invalidated cache must not match");
    check(!key.matches(buf_a, 16U, 128U, 32U, 1.0f), "invalidated cache must not match default");

    // Default-arg set() stays backward compatible (G32, 1.0f)
    key.set(buf_a, 8U, 256U);
    check(key.matches(buf_a, 8U, 256U), "default set matches default query");
    check(key.matches(buf_a, 8U, 256U, 32U, 1.0f), "default set matches explicit G32/1.0");
    check(!key.matches(buf_a, 8U, 256U, 64U, 0.9f), "default set rejects G64/0.9");
}

static void check_s1_selector() {
    // Compile-time checks
    static_assert(!rot::iu4a4_s1_uses_group64("ffn_down_shexp.weight"));
    static_assert(!rot::iu4a4_s1_uses_group64("blk.20.ffn_down_shexp.weight"));
    static_assert(!rot::iu4a4_s1_uses_group64("ffn_down.weight"));
    static_assert(!rot::iu4a4_s1_uses_group64("blk.5.ffn_down.weight"));
    static_assert(rot::iu4a4_s1_uses_group64("blk.20.ffn_up_shexp.weight"));
    static_assert(rot::iu4a4_s1_clip("ffn_down_shexp.weight") == 1.0f);
    static_assert(rot::iu4a4_s1_clip("ffn_down.weight") == 1.0f);
    static_assert(rot::iu4a4_s1_clip("blk.20.ffn_up_shexp.weight") == 0.9f);
    static_assert(rot::iu4a4_s1_group_a("blk.20.ffn_down.weight") == 32U);
    static_assert(rot::iu4a4_s1_group_a("blk.20.ffn_up_shexp.weight") == 64U);

    // Must stay G32, clip 1.0f
    const std::string_view g32_names[] = {
        "ffn_down_shexp.weight",
        "ffn_down.weight",
        "blk.0.ffn_down.weight",
        "blk.20.ffn_down_shexp.weight",
        "model.layers.20.ffn_down.weight",
    };
    for (std::string_view name : g32_names) {
        check(!rot::iu4a4_s1_uses_group64(name), "S1 down weight must stay G32");
        check(rot::iu4a4_s1_group_a(name) == 32U, "S1 down group_a must be 32");
        check(rot::iu4a4_s1_clip(name) == 1.0f, "S1 down clip must be 1.0f");
    }

    // Must be G64, clip 0.9f
    const std::string_view g64_names[] = {
        "blk.1.ssm_in.weight",
        "blk.1.ssm_out.weight",
        "blk.1.ssm_beta.weight",
        "blk.1.ssm_alpha.weight",
        "blk.1.attn_qkv.weight",
        "blk.2.ffn_up.weight",
        "blk.20.ffn_up_shexp.weight",
        "blk.20.ffn_gate_shexp.weight",
        "blk.3.attn_q.weight",
        "blk.3.attn_k.weight",
        "blk.3.attn_v.weight",
        "blk.3.attn_output.weight",
        "blk.4.ffn_latent_down.weight",
        "blk.4.ffn_latent_up.weight",
        "ffn_up.weight",
    };
    for (std::string_view name : g64_names) {
        check(rot::iu4a4_s1_uses_group64(name), "S1 non-down weight must use G64");
        check(rot::iu4a4_s1_group_a(name) == 64U, "S1 non-down group_a must be 64");
        check(rot::iu4a4_s1_clip(name) == 0.9f, "S1 non-down clip must be 0.9f");
    }

    // Identity strings distinguish G32 vs G64
    check(std::string_view(rot::identity_for_group(32U)) == "dense-iu4a4-rot-v1", "G32 identity v1");
    check(std::string_view(rot::identity_for_group(64U)) == "dense-iu4a4-rot-v1-g64", "G64 identity v1");
    check(std::string_view(rot::identity_for_group(64U, rot::WeightRule::mse_s16)) == "dense-iu4a4-rot-v3-g64", "G64 identity v3");
    check(std::string_view(rot::identity_for_group(32U)) != std::string_view(rot::identity_for_group(64U)), "G32/G64 identities differ");
}

static float ref_quantise_row(const float* y_rot, unsigned in, unsigned group_a, float clip,
                              std::vector<std::int8_t>& codes, std::vector<std::uint8_t>& u) {
    codes.assign(in, 0);
    u.assign(in / group_a, 1);
    float amax_m = 0.0f;
    for (unsigned k = 0; k < in; ++k) amax_m = std::max(amax_m, std::fabs(y_rot[k]));
    const float base = amax_m / (7.0f * static_cast<float>(rot::kUMax));
    for (unsigned g = 0; g < in / group_a; ++g) {
        float amax = 0.0f;
        for (unsigned i = 0; i < group_a; ++i) amax = std::max(amax, std::fabs(y_rot[g * group_a + i]));
        const float eff_amax = (clip == 1.0f) ? amax : (amax * clip);
        int ug = 1;
        if (base > 0.0f && eff_amax > 0.0f) {
            const float q = eff_amax / (7.0f * base);
            ug = q >= static_cast<float>(rot::kUMax) ? rot::kUMax : static_cast<int>(std::ceil(q));
            ug = std::max(1, ug);
        }
        u[g] = static_cast<std::uint8_t>(ug);
        const float step = base * static_cast<float>(ug);
        for (unsigned i = 0; i < group_a; ++i) {
            codes[g * group_a + i] = static_cast<std::int8_t>(
                base > 0.0f ? strix::core::integer_math::a4_code_f(y_rot[g * group_a + i], step) : 0);
        }
    }
    return base;
}

static double act_mse(const std::vector<float>& y_rot, const std::vector<std::int8_t>& codes,
                      const std::vector<std::uint8_t>& u, float base, unsigned group_a) {
    double err = 0.0;
    for (unsigned k = 0; k < y_rot.size(); ++k) {
        const double dq = static_cast<double>(codes[k]) * static_cast<double>(base) * static_cast<double>(u[k / group_a]);
        const double d = static_cast<double>(y_rot[k]) - dq;
        err += d * d;
    }
    return err / static_cast<double>(y_rot.size());
}

static void check_quantise_and_dot() {
    constexpr unsigned kIn = 512U;
    constexpr unsigned kOut = 16U;
    std::mt19937 rng(42U);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    // 1. Gaussian input: compare G64 + 0.9 clip bit-for-bit against reference, and check error reduction.
    double sum_mse_g64_unclipped = 0.0;
    double sum_mse_g64_clip09 = 0.0;
    for (int trial = 0; trial < 64; ++trial) {
        std::vector<float> x(kIn);
        for (float& v : x) v = gauss(rng);

        // Compute rotated copy for reference
        std::vector<float> y_rot = x;
        for (unsigned b = 0; b < kIn; b += rot::kBlock) strix::core::a4_tiles::fwht128(y_rot.data() + b);

        // Unclipped G64
        std::vector<float> y_g64 = x;
        std::vector<std::int8_t> c_g64(kIn);
        std::vector<std::uint8_t> u_g64(kIn / 64U);
        const float b_g64 = rot::quantise_row<64U>(y_g64.data(), kIn, c_g64.data(), u_g64.data(), 1.0f);

        // Clipped G64 (0.9f)
        std::vector<float> y_c09 = x;
        std::vector<std::int8_t> c_c09(kIn);
        std::vector<std::uint8_t> u_c09(kIn / 64U);
        const float b_c09 = rot::quantise_row<64U>(y_c09.data(), kIn, c_c09.data(), u_c09.data(), 0.9f);

        // Reference G64 + 0.9 clip
        std::vector<std::int8_t> ref_c;
        std::vector<std::uint8_t> ref_u;
        const float ref_b = ref_quantise_row(y_rot.data(), kIn, 64U, 0.9f, ref_c, ref_u);

        check(std::memcmp(&b_c09, &ref_b, sizeof(float)) == 0, "G64/0.9 base matches reference bit-for-bit");
        check(std::memcmp(&b_c09, &b_g64, sizeof(float)) == 0, "G64/0.9 leaves row base unchanged");
        check(u_c09 == ref_u, "G64/0.9 u scales match reference");
        check(c_c09 == ref_c, "G64/0.9 codes match reference");
        for (std::int8_t code : c_c09) {
            check(code >= -7 && code <= 7, "G64/0.9 codes clamped to [-7, 7]");
        }

        sum_mse_g64_unclipped += act_mse(y_rot, c_g64, u_g64, b_g64, 64U);
        sum_mse_g64_clip09 += act_mse(y_rot, c_c09, u_c09, b_c09, 64U);

        // Default quantise_row() must match explicit <32U>(..., 1.0f)
        if (trial == 0) {
            std::vector<float> y_def = x, y_32 = x;
            std::vector<std::int8_t> c_def(kIn), c_32(kIn);
            std::vector<std::uint8_t> u_def(kIn / 32U), u_32(kIn / 32U);
            const float b_def = rot::quantise_row(y_def.data(), kIn, c_def.data(), u_def.data());
            const float b_32 = rot::quantise_row<32U>(y_32.data(), kIn, c_32.data(), u_32.data(), 1.0f);
            check(std::memcmp(&b_def, &b_32, sizeof(float)) == 0 && u_def == u_32 && c_def == c_32,
                  "default quantise_row matches explicit G32 unclipped");
        }
    }
    check(sum_mse_g64_clip09 < sum_mse_g64_unclipped,
          "G64 + 0.9 clip must reduce activation MSE on Gaussian inputs");

    // 2. Non-negative relu(x)^2-like input (the FFN down case):
    //    verify G32 unclipped matches reference bit-for-bit AND outperforms G64 + 0.9 clip.
    double sum_mse_nn_g32 = 0.0;
    double sum_mse_nn_g64_c09 = 0.0;
    for (int trial = 0; trial < 64; ++trial) {
        std::vector<float> x(kIn);
        for (float& v : x) {
            const float g = gauss(rng);
            v = g > 0.0f ? g * g : 0.0f;
        }
        std::vector<float> y_rot = x;
        for (unsigned b = 0; b < kIn; b += rot::kBlock) strix::core::a4_tiles::fwht128(y_rot.data() + b);

        std::vector<float> y_g32 = x, y_g64_c09 = x;
        std::vector<std::int8_t> c_g32(kIn), c_g64_c09(kIn);
        std::vector<std::uint8_t> u_g32(kIn / 32U), u_g64_c09(kIn / 64U);
        const float b_g32 = rot::quantise_row<32U>(y_g32.data(), kIn, c_g32.data(), u_g32.data(), 1.0f);
        const float b_g64_c09 = rot::quantise_row<64U>(y_g64_c09.data(), kIn, c_g64_c09.data(), u_g64_c09.data(), 0.9f);

        std::vector<std::int8_t> ref_c;
        std::vector<std::uint8_t> ref_u;
        const float ref_b = ref_quantise_row(y_rot.data(), kIn, 32U, 1.0f, ref_c, ref_u);
        check(std::memcmp(&b_g32, &ref_b, sizeof(float)) == 0 && u_g32 == ref_u && c_g32 == ref_c,
              "non-negative G32/1.0 matches reference");

        sum_mse_nn_g32 += act_mse(y_rot, c_g32, u_g32, b_g32, 32U);
        sum_mse_nn_g64_c09 += act_mse(y_rot, c_g64_c09, u_g64_c09, b_g64_c09, 64U);
    }
    check(sum_mse_nn_g32 < sum_mse_nn_g64_c09,
          "non-negative input: G32 unclipped must beat G64 + 0.9 clip");

    // 3. Verify rot::dot<32U> and rot::dot<64U> against naive dequantised inner product.
    std::vector<float> x(kIn);
    for (float& v : x) v = gauss(rng);
    std::vector<std::uint8_t> wpack(std::size_t(kOut) * kIn / 2U, 0);
    std::vector<float> wstep(std::size_t(kOut) * (kIn / rot::kBlock), 0.125f);
    std::uniform_int_distribution<int> qdist(-7, 7);
    for (unsigned n = 0; n < kOut; ++n) {
        for (unsigned k = 0; k < kIn; ++k) {
            rot::put_code(wpack.data(), k, n, kOut, qdist(rng));
        }
    }
    for (unsigned group_a : {32U, 64U}) {
        std::vector<float> y = x;
        std::vector<std::int8_t> c(kIn);
        std::vector<std::uint8_t> u(kIn / group_a);
        const float clip = (group_a == 64U) ? 0.9f : 1.0f;
        const float base = (group_a == 64U)
            ? rot::quantise_row<64U>(y.data(), kIn, c.data(), u.data(), clip)
            : rot::quantise_row<32U>(y.data(), kIn, c.data(), u.data(), clip);
        for (unsigned n = 0; n < kOut; ++n) {
            const float got = (group_a == 64U)
                ? rot::dot<64U>(c.data(), u.data(), base, wpack.data(), wstep.data(), kIn, kOut, n)
                : rot::dot<32U>(c.data(), u.data(), base, wpack.data(), wstep.data(), kIn, kOut, n);
            double naive = 0.0;
            for (unsigned k = 0; k < kIn; ++k) {
                const int wc = rot::pack_code(wpack.data(), k, n, kOut);
                const unsigned b = k / rot::kBlock;
                const unsigned g = k / group_a;
                naive += static_cast<double>(c[k]) * static_cast<double>(u[g]) * static_cast<double>(wc) *
                         static_cast<double>(wstep[std::size_t(n) * (kIn / rot::kBlock) + b]);
            }
            naive *= static_cast<double>(base);
            check(std::fabs(double(got) - naive) <= 1e-4 * (1.0 + std::fabs(naive)),
                  "dot<GroupA> matches naive dequantised inner product");
        }
    }
}

int main() {
    check_act_cache_key();
    check_s1_selector();
    check_quantise_and_dot();
    if (g_failures != 0) {
        std::fprintf(stderr, "iu4a4_g64_s1_host_tests FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("iu4a4_g64_s1_host_tests PASSED\n");
    return 0;
}
