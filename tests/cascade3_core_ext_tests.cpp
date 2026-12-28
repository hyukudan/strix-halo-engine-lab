// Host unit tests for the minimal shared-core extensions for Nemotron-Labs-Cascade-3-30B-A3B:
// 1. src/core/short_convolution_ring.hpp: SiluBiasRound<Codec>, effective_row_stride, strided in_proj conv1d layout.
// 2. include/strix/moe/activation_policy.hpp & src/moe_core/expert_activation.hpp: unary ExpertActivation::relu2.
// 3. include/strix/attn/head_shapes.hpp: kGqa16HeadDim / kGqa16GroupCapacity / gqa16_admits (head_dim=128, group<=16).
// 4. include/strix/attn_row_share.hpp: g16_d128 row-share bands (gfx1151 and sm_120).
#include "core/short_convolution_ring.hpp"
#include "moe_core/expert_activation.hpp"
#include "strix/attn/head_shapes.hpp"
#include "strix/attn_row_share.hpp"
#include "strix/moe/activation_policy.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

namespace conv = strix::core::causal_conv;
namespace moe = strix::moe;
namespace act = strix::moe_core::expert_activation;
namespace sf = strix::weight::scalar_float;
namespace hs = strix::attn::head_shapes;
namespace rs = strix::attn_row_share;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

std::uint32_t bits(float x) {
    std::uint32_t u = 0U;
    std::memcpy(&u, &x, sizeof u);
    return u;
}
float from_bits(std::uint32_t u) {
    float x = 0.0F;
    std::memcpy(&x, &u, sizeof x);
    return x;
}
bool same_bits(float a, float b) { return bits(a) == bits(b); }

struct Bf16Carry {
    using Slot = std::uint16_t;
    static std::uint16_t encode(float value) {
        const auto b = bits(value);
        return static_cast<std::uint16_t>((b + 0x7fffU + ((b >> 16U) & 1U)) >> 16U);
    }
    static float decode(std::uint16_t slot) { return from_bits(static_cast<std::uint32_t>(slot) << 16U); }
    static float round(float value) { return decode(encode(value)); }
};

struct F32Identity {
    using Slot = float;
    static float encode(float value) { return value; }
    static float decode(float slot) { return slot; }
    static float round(float value) { return value; }
};

struct HostMath {
    static float exp(float x) { return std::exp(x); }
    static float tanh(float x) { return std::tanh(x); }
};

std::vector<float> float_sweep() {
    std::vector<float> v{0.0F,
                         -0.0F,
                         1.0F,
                         -1.0F,
                         2.5F,
                         -2.5F,
                         20.0F,
                         -20.0F,
                         88.0F,
                         -88.0F,
                         1.0e-40F,
                         -1.0e-40F,
                         std::numeric_limits<float>::denorm_min(),
                         -std::numeric_limits<float>::denorm_min(),
                         std::numeric_limits<float>::infinity(),
                         -std::numeric_limits<float>::infinity(),
                         std::numeric_limits<float>::quiet_NaN()};
    std::uint32_t s = 0x517cc1b7U;
    for (int i = 0; i < 2048; ++i) {
        s = s * 1664525U + 1013904223U;
        v.push_back((static_cast<float>(s >> 8U) / 16777216.0F - 0.5F) * 40.0F);
    }
    return v;
}

// Compile-time checks for head_shapes and activation_policy.
static_assert(hs::kGqa16HeadDim == 128U);
static_assert(hs::kGqa16GroupCapacity == 16U);
static_assert(hs::gqa16_admits(128U, 32U, 2U));
static_assert(hs::gqa16_admits(128U, 16U, 1U));
static_assert(hs::gqa16_admits(128U, 32U, 4U));
static_assert(!hs::gqa16_admits(128U, 32U, 1U));
static_assert(!hs::gqa16_admits(256U, 32U, 2U));
static_assert(!hs::gqa16_admits(128U, 32U, 0U));
static_assert(!hs::gqa16_admits(128U, 0U, 2U));
static_assert(!hs::gqa16_admits(128U, 33U, 2U));
static_assert(!hs::prepared_admits(128U, 32U, 2U));
static_assert(!hs::native_admits(128U, 32U, 2U));

static_assert(moe::is_unary(moe::ExpertActivation::relu2));
static_assert(!moe::is_unary(moe::ExpertActivation::softcapped_swiglu));
static_assert(!moe::is_unary(moe::ExpertActivation::gelu_tanh));

static_assert(conv::effective_row_stride(6144U) == 6144ULL);
static_assert(conv::effective_row_stride(6144U, 0U) == 6144ULL);
static_assert(conv::effective_row_stride(6144U, 10304U) == 10304ULL);

void test_silu_bias_round_and_strided_conv() {
    const auto xs = float_sweep();
    bool null_ok = true;
    bool bias_bf16_ok = true;
    bool bias_f32_ok = true;
    bool epilogue_dispatch_ok = true;

    std::vector<float> biases(xs.size());
    for (std::size_t i = 0; i < xs.size(); ++i) {
        biases[i] = ((i % 7U) == 0U) ? 0.0F : (static_cast<float>(static_cast<int>(i % 19U) - 9) * 0.125F);
    }

    for (std::size_t i = 0; i < xs.size(); ++i) {
        const float sum = xs[i];
        const auto ch = static_cast<std::uint32_t>(i);
        const float ref_nobias = conv::SiluRound<Bf16Carry>::apply(sum);
        const float got_1arg = conv::SiluBiasRound<Bf16Carry>::apply(sum);
        const float got_null = conv::SiluBiasRound<Bf16Carry>::apply(sum, nullptr, ch);
        const float got_dispatch_null = conv::detail::apply_epilogue<conv::SiluBiasRound<Bf16Carry>>(sum, nullptr, ch);
        const float got_round_null = conv::detail::apply_epilogue<conv::SiluRound<Bf16Carry>>(sum, nullptr, ch);
        if (std::isnan(sum)) {
            null_ok = null_ok && std::isnan(got_1arg) && std::isnan(got_null) && std::isnan(got_dispatch_null) &&
                      std::isnan(got_round_null);
        } else {
            null_ok = null_ok && same_bits(got_1arg, ref_nobias) && same_bits(got_null, ref_nobias) &&
                      same_bits(got_dispatch_null, ref_nobias) && same_bits(got_round_null, ref_nobias);
        }

        const float b = biases[i];
        const float biased = sum + b;
        const float ref_bf16 = Bf16Carry::round(biased / (1.0F + expf(-biased)));
        const float got_scalar = conv::SiluBiasRound<Bf16Carry>::apply(sum, b);
        const float got_ptr = conv::SiluBiasRound<Bf16Carry>::apply(sum, biases.data(), ch);
        const float got_disp = conv::detail::apply_epilogue<conv::SiluBiasRound<Bf16Carry>>(sum, biases.data(), ch);
        const float got_disp_s = conv::detail::apply_epilogue_scalar<conv::SiluBiasRound<Bf16Carry>>(sum, b);
        const float got_round_b = conv::detail::apply_epilogue<conv::SiluRound<Bf16Carry>>(sum, biases.data(), ch);
        const float got_round_bs = conv::detail::apply_epilogue_scalar<conv::SiluRound<Bf16Carry>>(sum, b);
        if (std::isnan(biased)) {
            bias_bf16_ok = bias_bf16_ok && std::isnan(got_scalar) && std::isnan(got_ptr);
            epilogue_dispatch_ok = epilogue_dispatch_ok && std::isnan(got_disp) && std::isnan(got_disp_s) &&
                                   std::isnan(got_round_b) && std::isnan(got_round_bs);
        } else {
            bias_bf16_ok = bias_bf16_ok && same_bits(got_scalar, ref_bf16) && same_bits(got_ptr, ref_bf16);
            epilogue_dispatch_ok = epilogue_dispatch_ok && same_bits(got_disp, ref_bf16) &&
                                   same_bits(got_disp_s, ref_bf16) && same_bits(got_round_b, ref_bf16) &&
                                   same_bits(got_round_bs, ref_bf16);
        }

        const float ref_f32 = biased / (1.0F + expf(-biased));
        const float got_f32 = conv::SiluBiasRound<F32Identity>::apply(sum, biases.data(), ch);
        if (std::isnan(biased)) {
            bias_f32_ok = bias_f32_ok && std::isnan(got_f32);
        } else {
            bias_f32_ok = bias_f32_ok && same_bits(got_f32, ref_f32);
        }
    }
    check(null_ok, "SiluBiasRound(nullptr) == SiluRound bitwise");
    check(bias_bf16_ok, "SiluBiasRound<Bf16Carry> matches SiLU(sum + bias) rounded");
    check(bias_f32_ok, "SiluBiasRound<F32Identity> matches FP32 SiLU(sum + bias)");
    check(epilogue_dispatch_ok, "detail::apply_epilogue handles SiluBiasRound and SiluRound identically");

    // Simulate Cascade-3 Mamba-2 interleaved in_proj rows: [z(4096) | xBC(6144) | dt(64)] = stride 10304.
    constexpr std::uint32_t kZ = 4096U;
    constexpr std::uint32_t kChannels = 6144U;
    constexpr std::uint32_t kDt = 64U;
    constexpr unsigned kRowStride = kZ + kChannels + kDt;  // 10304
    constexpr std::uint32_t kTaps = 4U;
    constexpr std::uint32_t kRows = 5U;

    const std::uint64_t stride = conv::effective_row_stride(kChannels, kRowStride);
    check(stride == 10304ULL, "effective_row_stride(6144, 10304) == 10304");

    std::vector<float> in_proj(static_cast<std::size_t>(kRows) * stride);
    std::vector<float> dense(static_cast<std::size_t>(kRows) * kChannels);
    std::vector<float> weights(static_cast<std::size_t>(kChannels) * kTaps);
    std::vector<float> conv_bias(kChannels);
    std::vector<float> state_strided(static_cast<std::size_t>(kChannels) * kTaps, 0.0F);
    std::vector<float> state_dense(static_cast<std::size_t>(kChannels) * kTaps, 0.0F);

    for (std::uint32_t c = 0; c < kChannels; ++c) {
        conv_bias[c] = static_cast<float>(static_cast<int>(c % 17U) - 8) * 0.0625F;
        for (std::uint32_t t = 0; t < kTaps; ++t) {
            weights[static_cast<std::size_t>(c) * kTaps + t] =
                static_cast<float>(static_cast<int>((c * 5U + t * 3U) % 13U) - 6) * 0.03125F;
        }
    }
    for (std::uint32_t r = 0; r < kRows; ++r) {
        for (std::uint32_t i = 0; i < kZ; ++i) {
            in_proj[static_cast<std::size_t>(r) * stride + i] = 1000.0F + static_cast<float>(r * kZ + i);
        }
        for (std::uint32_t c = 0; c < kChannels; ++c) {
            const float v = static_cast<float>(static_cast<int>((r * 37U + c * 7U) % 29U) - 14) * 0.125F;
            in_proj[static_cast<std::size_t>(r) * stride + kZ + c] = v;
            dense[static_cast<std::size_t>(r) * kChannels + c] = v;
        }
        for (std::uint32_t i = 0; i < kDt; ++i) {
            in_proj[static_cast<std::size_t>(r) * stride + kZ + kChannels + i] = -500.0F - static_cast<float>(r * kDt + i);
        }
    }

    // Walk strided rows in place starting at in_proj + kZ, and compare against dense [rows][6144].
    float* qkv_strided = in_proj.data() + kZ;
    for (std::uint32_t r = 0; r < kRows; ++r) {
        float* row_s = qkv_strided + static_cast<std::uint64_t>(r) * stride;
        float* row_d = dense.data() + static_cast<std::uint64_t>(r) * conv::effective_row_stride(kChannels, 0U);
        for (std::uint32_t c = 0; c < kChannels; ++c) {
            auto* st_s = state_strided.data() + static_cast<std::size_t>(c) * kTaps;
            auto* st_d = state_dense.data() + static_cast<std::size_t>(c) * kTaps;
            conv::ring_push<F32Identity>(st_s, kTaps, row_s + c);
            conv::ring_push<F32Identity>(st_d, kTaps, row_d + c);
            float sum_s = 0.0F;
            float sum_d = 0.0F;
            for (std::uint32_t t = 0; t < kTaps; ++t) {
                const float w = weights[static_cast<std::size_t>(c) * kTaps + t];
                sum_s += F32Identity::decode(st_s[t]) * w;
                sum_d += F32Identity::decode(st_d[t]) * w;
            }
            row_s[c] = conv::SiluBiasRound<F32Identity>::apply(sum_s, conv_bias.data(), c);
            row_d[c] = conv::SiluBiasRound<F32Identity>::apply(sum_d, conv_bias.data(), c);
        }
    }

    bool strided_match = (state_strided == state_dense);
    bool guards_untouched = true;
    for (std::uint32_t r = 0; r < kRows; ++r) {
        for (std::uint32_t i = 0; i < kZ; ++i) {
            guards_untouched = guards_untouched &&
                               same_bits(in_proj[static_cast<std::size_t>(r) * stride + i],
                                         1000.0F + static_cast<float>(r * kZ + i));
        }
        for (std::uint32_t c = 0; c < kChannels; ++c) {
            strided_match = strided_match &&
                            same_bits(in_proj[static_cast<std::size_t>(r) * stride + kZ + c],
                                      dense[static_cast<std::size_t>(r) * kChannels + c]);
        }
        for (std::uint32_t i = 0; i < kDt; ++i) {
            guards_untouched = guards_untouched &&
                               same_bits(in_proj[static_cast<std::size_t>(r) * stride + kZ + kChannels + i],
                                         -500.0F - static_cast<float>(r * kDt + i));
        }
    }
    check(strided_match, "strided 6144/10304 in_proj conv1d matches dense [rows][6144] bitwise");
    check(guards_untouched, "strided in_proj leaves z[4096] and dt[64] columns completely untouched");
}

void test_expert_activation_relu2() {
    const moe::Relu2 relu2{};
    check(same_bits(relu2(-3.5F), 0.0F), "Relu2(-3.5) == +0.0F");
    check(same_bits(relu2(-0.0F), 0.0F), "Relu2(-0.0) == +0.0F (positive zero)");
    check(same_bits(relu2(+0.0F), 0.0F), "Relu2(+0.0) == +0.0F");
    check(same_bits(relu2(2.5F), 6.25F), "Relu2(2.5) == 6.25F");
    check(same_bits(relu2(-std::numeric_limits<float>::infinity()), 0.0F), "Relu2(-inf) == +0.0F");
    check(std::isinf(relu2(std::numeric_limits<float>::infinity())) &&
              relu2(std::numeric_limits<float>::infinity()) > 0.0F,
          "Relu2(+inf) == +inf");
    check(std::isnan(relu2(std::numeric_limits<float>::quiet_NaN())), "Relu2(NaN) propagates NaN");

    // fits_form and fits checks: unary width = inter (no gate_proj half), gated stays 2 * inter.
    check(act::fits_form(act::Form::relu2, 0.0F, 0.0F), "fits_form accepts relu2 without caps");
    check(act::fits_form(act::Form::relu2, -1.0F, std::numeric_limits<float>::quiet_NaN()),
          "fits_form(relu2) ignores gate/up caps");
    check(act::fits_form(act::Form::gelu_tanh, 0.0F, 0.0F), "fits_form(gelu_tanh) unchanged");
    check(act::fits_form(act::Form::softcapped_swiglu, 1.0F, 2.0F) &&
              !act::fits_form(act::Form::softcapped_swiglu, 0.0F, 2.0F),
          "fits_form(softcapped_swiglu) unchanged");
    check(!act::fits_form(static_cast<act::Form>(255U), 1.0F, 2.0F), "fits_form rejects invalid enum");

    const float buf[8] = {};
    std::uint16_t out[4] = {};
    act::Args unary_args{buf, out, 2U, 4U, 4U, 4U, nullptr, act::Form::relu2, false};
    check(act::fits(unary_args, 0.0F, 0.0F), "fits(relu2) accepts gate_up_row == width (unary, no gate half)");
    unary_args.gate_up_row = 3U;
    check(!act::fits(unary_args, 0.0F, 0.0F), "fits(relu2) rejects gate_up_row < width");
    unary_args.gate_up_row = 4U;
    unary_args.form = act::Form::gelu_tanh;
    check(!act::fits(unary_args, 0.0F, 0.0F), "fits(gelu_tanh) still rejects gate_up_row == width (needs 2*width)");
    unary_args.form = act::Form::softcapped_swiglu;
    check(!act::fits(unary_args, 1.0F, 2.0F), "fits(softcapped_swiglu) still rejects gate_up_row == width");
    unary_args.gate_up_row = 8U;
    check(act::fits(unary_args, 1.0F, 2.0F), "fits(softcapped_swiglu) accepts gate_up_row == 2*width");

    // encode_unary and encode<Form::relu2> sweep (unweighted and weighted).
    const auto xs = float_sweep();
    bool enc_ok = true;
    constexpr float gamma = 0.3125F;
    for (const float u : xs) {
        const float expected_f = u <= 0.0F ? 0.0F : (u * u);
        const std::uint16_t want = sf::bf16_encode(expected_f);
        const std::uint16_t want_w = sf::bf16_encode(expected_f * gamma);

        const std::uint16_t got_unary = act::encode_unary<act::Form::relu2>(u);
        const std::uint16_t got_unary_w = act::encode_unary<act::Form::relu2, true>(u, gamma);
        const std::uint16_t got_bin = act::encode<act::Form::relu2, HostMath>(123.456F, u, 0.0F, 0.0F);
        const std::uint16_t got_bin_w = act::encode<act::Form::relu2, HostMath, true>(-999.0F, u, 0.0F, 0.0F, gamma);

        if (std::isnan(u)) {
            enc_ok = enc_ok && std::isnan(sf::u2f(std::uint32_t{got_unary} << 16U)) &&
                     std::isnan(sf::u2f(std::uint32_t{got_unary_w} << 16U)) &&
                     std::isnan(sf::u2f(std::uint32_t{got_bin} << 16U)) &&
                     std::isnan(sf::u2f(std::uint32_t{got_bin_w} << 16U));
        } else {
            enc_ok = enc_ok && (got_unary == want) && (got_unary_w == want_w) && (got_bin == want) &&
                     (got_bin_w == want_w);
        }
    }
    check(enc_ok, "encode_unary<relu2> and encode<relu2> match bf16_encode(max(0, u)^2 [* gamma])");

    // Verify existing gated activations remain undisturbed.
    const float g = 1.25F, u = -0.75F;
    const auto sw = act::encode<act::Form::softcapped_swiglu, HostMath>(g, u, 4.0F, 4.0F);
    const float gb = sf::bf16_round(g), ub = sf::bf16_round(u);
    const float sw_ref = (4.0F * std::tanh(gb / 4.0F) * (1.0F / (1.0F + std::exp(-gb)))) * (4.0F * std::tanh(ub / 4.0F));
    check(sw == sf::bf16_encode(sw_ref), "softcapped_swiglu encode unchanged");
    const auto ge = act::encode<act::Form::gelu_tanh, HostMath>(g, u, 0.0F, 0.0F);
    const float ge_ref = moe::GeluTanh<HostMath>{}(g, u);
    check(ge == sf::bf16_encode(ge_ref), "gelu_tanh encode unchanged");
}

void test_attn_gqa16_row_share() {
    // Cascade-3 attention shape: 32Q / 2KV -> group=16, kv=2, head_dim=128.
    const rs::DeviceTable* hip_g16 = rs::find_table("gfx1151", 20U, 16U, 2U, 128U);
    check(hip_g16 != nullptr, "gfx1151 mp20 g16 kv2 d128 table found");
    if (hip_g16 != nullptr) {
        check(hip_g16->n_bands == 1U && hip_g16->bands[0].max_len == ~0U, "gfx1151 g16_d128 single catch-all band");
        const auto p1 = rs::plan_device(1U, 16U, 4096U, hip_g16);
        check(p1.pairs == 1U && p1.walk == 1U && p1.blocks == 16U, "gfx1151 g16_d128 row 1 -> (1, 1), 16 blocks/kv");
        bool multi_ok = true;
        for (unsigned rows = 2U; rows <= 64U; ++rows) {
            const auto p = rs::plan_device(rows, 16U, 8192U, hip_g16);
            const unsigned form = p.pairs * 10U + p.walk;
            multi_ok = multi_ok && (form == 21U) && (p.blocks == rs::blocks_for(rows, 16U, 2U)) &&
                       (rs::per_row_keys(p, rows, 16U).pairs == 2U);
        }
        check(multi_ok, "gfx1151 g16_d128 rows 2..64 -> (2, 1), preserved by per_row_keys");
        const auto off = rs::plan_device(16U, 16U, 8192U, hip_g16, false);
        check(off.pairs == 1U && off.walk == 1U, "gfx1151 g16_d128 off switch -> (1, 1)");
    }

    const rs::DeviceTable* cuda_g16 = rs::find_table("sm_120", 188U, 16U, 2U, 128U);
    check(cuda_g16 != nullptr, "sm_120 mp188 g16 kv2 d128 table found");
    if (cuda_g16 != nullptr) {
        check(cuda_g16->n_bands == 1U && cuda_g16->bands[0].max_len == ~0U, "sm_120 g16_d128 single band");
        check(rs::plan_device(1U, 1U, ~0U, cuda_g16).pairs == 1U, "sm_120 g16_d128 row 1 -> cap 1");
        bool multi_ok = true;
        for (unsigned rows = 2U; rows <= 64U; ++rows) {
            const auto p = rs::plan_device(rows, 1U, ~0U, cuda_g16);
            multi_ok = multi_ok && p.pairs == 12U && p.walk == 1U;
        }
        check(multi_ok, "sm_120 g16_d128 rows 2..64 -> cap 12");
    }

    // Incumbent tables remain intact.
    check(rs::find_table("gfx1151", 20U, 6U, 4U, 256U) != nullptr, "incumbent gfx1151 g6 kv4 d256 intact");
    check(rs::find_table("sm_120", 188U, 6U, 4U, 256U) != nullptr, "incumbent sm_120 g6 kv4 d256 intact");
    check(rs::find_table("gfx1151", 20U, 64U, 1U, 768U) != nullptr, "incumbent gfx1151 g64 kv1 d768 intact");
}

}  // namespace

int main() {
    test_silu_bias_round_and_strided_conv();
    test_expert_activation_relu2();
    test_attn_gqa16_row_share();
    if (failures != 0) {
        std::fprintf(stderr, "cascade3 core ext tests: FAILED (%d)\n", failures);
        return EXIT_FAILURE;
    }
    std::printf("cascade3 core ext tests: PASS\n");
    return EXIT_SUCCESS;
}
