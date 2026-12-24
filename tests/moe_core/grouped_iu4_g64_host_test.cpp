// Integer W4A4 g64 grouped expert class (src/moe_core/grouped_iu4_g64.hpp): the host arithmetic the loader and the
// device body share, against independent references written here (a naive Hadamard matrix, a per-element quantiser,
// an exact integer / double product), plus the product-preservation and outlier properties of the h32 variant, the
// image layout, the manifest admission and the numerical identity of the two variants.
#include "moe_core/expert_gemm_select.hpp"
#include "moe_core/grouped_iu4a4_csr.hpp"
#include "moe_core/grouped_iu4_g64.hpp"
#include "strix/decode_numerical_profile.hpp"
#include "strix/moe_w4a4_images.hpp"
#include "strix/model_data/hy4_flash.hpp"
#include "moe_core/grouped_iu4a4_csr.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {
namespace i4 = strix::moe_core::grouped_iu4_g64;
using i4::Activation;
int failures = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    ++failures;
    std::printf("FAIL %s\n", what);
}

// Independent round-to-nearest-even of a finite float.
int rne(float v) {
    const double f = std::floor(static_cast<double>(v)), d = static_cast<double>(v) - f;
    const long long lo = static_cast<long long>(f);
    return static_cast<int>(lo + ((d > 0.5 || (d == 0.5 && (lo & 1LL) != 0)) ? 1 : 0));
}

struct Matrix {
    unsigned k, n;
    std::vector<float> w;  // [n][k]
    std::vector<std::uint8_t> codes;
    std::vector<std::uint16_t> scales;
    Matrix(unsigned k_, unsigned n_, std::mt19937& rng, Activation a,
           strix::lowprec::a4::WeightRule rule = strix::lowprec::a4::WeightRule::amax) : k(k_), n(n_), w(std::size_t{k_} * n_) {
        std::normal_distribution<float> dist(0.0F, 0.05F);
        for (auto& v : w) v = dist(rng);
        codes.assign(i4::code_bytes(k, n), 0xa5);
        scales.assign(i4::scale_count(k, n), 0);
        i4::build_matrix([&](unsigned c, float* out) { for (unsigned i = 0; i < k; ++i) out[i] = w[std::size_t{c} * k + i]; },
                         k, n, a, rule, codes.data(), scales.data());
    }
};

double exact_dot(const float* x, const float* w, unsigned k) {
    double s = 0.0;
    for (unsigned i = 0; i < k; ++i) s += static_cast<double>(x[i]) * static_cast<double>(w[i]);
    return s;
}

void test_hadamard(std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0F, 1.0F);
    float x[128], y[128];
    for (unsigned i = 0; i < 128U; ++i) y[i] = x[i] = dist(rng);
    i4::hadamard128(y);
    double worst = 0.0, energy_in = 0.0, energy_out = 0.0;
    for (unsigned i = 0; i < 128U; ++i) {
        double naive = 0.0;
        for (unsigned j = 0; j < 128U; ++j) naive += (std::popcount(i & j) & 1 ? -1.0 : 1.0) * static_cast<double>(x[j]);
        naive /= std::sqrt(128.0);
        worst = std::fmax(worst, std::fabs(naive - static_cast<double>(y[i])));
        energy_in += static_cast<double>(x[i]) * x[i];
        energy_out += static_cast<double>(y[i]) * y[i];
    }
    check(worst < 2e-5, "hadamard128 equals the natural-order Walsh-Hadamard matrix / sqrt(128)");
    check(std::fabs(energy_in - energy_out) < 1e-4 * energy_in, "hadamard128 is orthonormal");
    i4::hadamard128(y);
    worst = 0.0;
    for (unsigned i = 0; i < 128U; ++i) worst = std::fmax(worst, std::fabs(static_cast<double>(y[i]) - x[i]));
    check(worst < 2e-5, "hadamard128 is its own inverse");
}

void test_activation_quantiser(std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0F, 3.0F);
    constexpr unsigned width = 512U;
    std::vector<float> x(width);
    for (auto& v : x) v = dist(rng);
    for (unsigned i = 128U; i < 192U; ++i) x[i] = 0.0F;  // an all-zero group: scale 1, codes 0
    x[300] = 1e-30F;
    std::vector<std::int8_t> q(width);
    std::vector<float> s(width / 64U);
    i4::quantise_row(x.data(), width, Activation::plain, q.data(), s.data());
    bool same = true;
    for (unsigned g = 0; g < width / 64U; ++g) {
        float amax = 0.0F;
        for (unsigned i = 0; i < 64U; ++i) amax = std::fabs(x[g * 64U + i]) > amax ? std::fabs(x[g * 64U + i]) : amax;
        const float scale = amax == 0.0F ? 1.0F : amax / 7.0F;
        same = same && s[g] == scale;
        for (unsigned i = 0; i < 64U; ++i) {
            int r = rne(x[g * 64U + i] / scale);
            r = r < -7 ? -7 : r > 7 ? 7 : r;
            same = same && q[g * 64U + i] == r;
        }
    }
    check(same, "plain activation quantiser: per-row K64 scale max/7, RNE codes in [-7, 7]");
    check(s[2] == 1.0F && q[128] == 0 && q[191] == 0, "all-zero group keeps scale 1");
    // h32 = the same quantiser on the rotated blocks.
    std::vector<float> rotated = x;
    for (unsigned b = 0; b < width / 128U; ++b) i4::hadamard128(rotated.data() + b * 128U);
    std::vector<std::int8_t> q_h(width), q_r(width);
    std::vector<float> s_h(width / 64U), s_r(width / 64U);
    i4::quantise_row(x.data(), width, Activation::h128, q_h.data(), s_h.data());
    i4::quantise_row(rotated.data(), width, Activation::plain, q_r.data(), s_r.data());
    check(q_h == q_r && s_h == s_r, "h32 activation quantiser = plain quantiser of the rotated blocks");
}

void test_weight_image(std::mt19937& rng) {
    const Matrix m(256U, 48U, rng, Activation::plain);
    bool range = true, error = true, layout = true;
    for (unsigned c = 0; c < m.n; ++c)
        for (unsigned g = 0; g < m.k / 64U; ++g) {
            const float s = strix::core::onfly::f16_bits_to_f32(m.scales[std::size_t{c} * (m.k / 64U) + g]);
            float pos = 0.0F, neg = 0.0F;
            for (unsigned i = 0; i < 64U; ++i) {
                const float w = m.w[std::size_t{c} * m.k + g * 64U + i];
                pos = w > pos ? w : pos;
                neg = -w > neg ? -w : neg;
            }
            for (unsigned i = 0; i < 64U; ++i) {
                const unsigned k = g * 64U + i;
                const int code = i4::weight_code(m.codes.data(), k, c, m.n);
                const float w = m.w[std::size_t{c} * m.k + k];
                range = range && code >= -8 && code <= 7;
                // Independent placement: tile [k / 16][c / 16], column c % 16, byte (k % 16) / 2, low nibble = even k.
                const std::size_t at = ((std::size_t{k / 16U} * (m.n / 16U) + c / 16U) * 16U + c % 16U) * 8U + (k % 16U) / 2U;
                const int nibble = (m.codes[at] >> (4U * (k & 1U))) & 15;
                layout = layout && (nibble < 8 ? nibble : nibble - 16) == code;
                // Fast full range rule: an unclipped value is within half a step; the rule clips at most 10 % of range.
                const float back = s * static_cast<float>(code);
                if (w < 7.0F * s && w > -8.0F * s) error = error && std::fabs(w - back) <= 0.5001F * s;
            }
            range = range && s > 0.0F && s <= 1.01F * 0.9F * std::fmax(pos / 7.0F, neg / 8.0F) + 1e-12F;
        }
    check(range, "weight codes in [-8, 7], scale = 0.9 x the full-range step (FP16)");
    check(layout, "weight image is the core/iu4.hpp K16 x N16 tile order");
    check(error, "unclipped weights requantise within half a step");
    // mse_clip: the per-group clip search never has a larger squared error than the fixed full range rule.
    std::mt19937 a(11U), b(11U);
    const Matrix full(256U, 32U, a, Activation::plain), mse(256U, 32U, b, Activation::plain, strix::lowprec::a4::WeightRule::mse_clip);
    double e_full = 0.0, e_mse = 0.0;
    bool never_worse = true;
    for (unsigned c = 0; c < full.n; ++c)
        for (unsigned g = 0; g < full.k / 64U; ++g) {
            double ef = 0.0, em = 0.0;
            for (unsigned i = 0; i < 64U; ++i) {
                const unsigned k = g * 64U + i;
                const double w = full.w[std::size_t{c} * full.k + k];
                const double df = w - static_cast<double>(strix::core::onfly::f16_bits_to_f32(full.scales[std::size_t{c} * 4U + g])) * i4::weight_code(full.codes.data(), k, c, full.n);
                const double dm = w - static_cast<double>(strix::core::onfly::f16_bits_to_f32(mse.scales[std::size_t{c} * 4U + g])) * i4::weight_code(mse.codes.data(), k, c, mse.n);
                ef += df * df;
                em += dm * dm;
            }
            e_full += ef;
            e_mse += em;
            never_worse = never_worse && em <= ef * 1.02 + 1e-12;  // the search grid holds 0.90 (FP32 sum, FP64 here)
        }
    std::printf("weight image squared error: full range %.6g, mse_clip %.6g\n", e_full, e_mse);
    check(never_worse && e_mse < e_full, "mse_clip weight rule lowers the requantisation error");
}

// Exact-arithmetic case: power-of-two scales make every flush exact, so the reference must equal the integer result.
void test_int_reference_exact() {
    constexpr unsigned k = 128U, n = 16U;
    std::vector<std::int8_t> aq(k);
    std::vector<float> as{0.25F, 2.0F};
    std::vector<std::uint8_t> codes(i4::code_bytes(k, n), 0);
    std::vector<std::uint16_t> scales(i4::scale_count(k, n));
    long long expect[2] = {0, 0};
    for (unsigned i = 0; i < k; ++i) {
        aq[i] = static_cast<std::int8_t>(static_cast<int>((i * 5U) % 15U) - 7);
        const int w = static_cast<int>((i * 3U + 1U) % 16U) - 8;
        std::uint8_t& byte = codes[strix::core::iu4_weight_byte(static_cast<int>(i), 3, static_cast<int>(n))];
        byte = static_cast<std::uint8_t>(byte | ((static_cast<unsigned>(w) & 15U) << (4U * (i & 1U))));
        expect[i / 64U] += static_cast<long long>(aq[i]) * w;
    }
    for (auto& v : scales) v = strix::core::onfly::f32_to_f16_bits(0.5F);
    scales[3U * 2U + 1U] = strix::core::onfly::f32_to_f16_bits(0.125F);
    const float got = i4::dot(aq.data(), as.data(), codes.data(), scales.data(), k, n, 3U);
    const double want = static_cast<double>(expect[0]) * 0.25 * 0.5 + static_cast<double>(expect[1]) * 2.0 * 0.125;
    check(static_cast<double>(got) == want, "integer reference: exact int32 group sums, ascending flush");
    check(i4::dot(aq.data(), as.data(), codes.data(), scales.data(), k, n, 4U) == 0.0F, "integer reference: zero column");
}

struct Errors { double h32 = 0.0, plain = 0.0, signal = 0.0; };
// Relative RMS error of the W4A4 product against the FP32 product, both variants on the same rows and weights.
Errors product_errors(std::mt19937& rng, bool outlier) {
    constexpr unsigned k = 512U, n = 64U, rows = 24U;
    std::mt19937 wr(rng());
    std::mt19937 wr2 = wr;
    const Matrix plain(k, n, wr, Activation::plain), h32(k, n, wr2, Activation::h128);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    Errors e;
    std::vector<float> x(k), s(k / 64U);
    std::vector<std::int8_t> q(k);
    for (unsigned r = 0; r < rows; ++r) {
        for (auto& v : x) v = dist(rng);
        if (outlier)
            for (unsigned b = 0; b < k / 128U; ++b) x[b * 128U + (r * 7U + b * 13U) % 128U] = (r & 1U) != 0U ? 60.0F : -60.0F;
        for (const auto* m : {&plain, &h32}) {
            const Activation a = m == &plain ? Activation::plain : Activation::h128;
            i4::quantise_row(x.data(), k, a, q.data(), s.data());
            for (unsigned c = 0; c < n; ++c) {
                const double want = exact_dot(x.data(), plain.w.data() + std::size_t{c} * k, k);
                const double got = i4::dot(q.data(), s.data(), m->codes.data(), m->scales.data(), k, n, c);
                (a == Activation::plain ? e.plain : e.h32) += (got - want) * (got - want);
                if (a == Activation::plain) e.signal += want * want;
            }
        }
    }
    e.h32 = std::sqrt(e.h32 / e.signal);
    e.plain = std::sqrt(e.plain / e.signal);
    return e;
}

void test_products(std::mt19937& rng) {
    // The rotation preserves the unquantised product.
    std::normal_distribution<float> dist(0.0F, 1.0F);
    float x[128], w[128];
    for (unsigned i = 0; i < 128U; ++i) { x[i] = dist(rng); w[i] = dist(rng); }
    const double before = exact_dot(x, w, 128U);
    i4::hadamard128(x);
    i4::hadamard128(w);
    check(std::fabs(exact_dot(x, w, 128U) - before) < 1e-4, "rotating both operands preserves the product");
    const Errors smooth = product_errors(rng, false), spiky = product_errors(rng, true);
    std::printf("W4A4 relative RMS error vs FP32: gaussian rows plain %.4f h32 %.4f; outlier rows plain %.4f h32 %.4f\n",
                smooth.plain, smooth.h32, spiky.plain, spiky.h32);
    check(smooth.plain < 0.25 && smooth.h32 < 0.25, "W4A4 product within the 4-bit noise budget on gaussian rows");
    check(spiky.h32 < 0.8 * spiky.plain, "h128 keeps rows with outliers accurate where plain loses the group");
}

void test_class_tables() {
    namespace g = strix::moe_core::expert_gemm;
    namespace lp = strix::lowprec;
    check(i4::supported(2048U, 512U) && i4::supported(2560U, 640U) && !i4::supported(2048U, 640U) && !i4::supported(4096U, 1536U),
          "class geometries");
    check(i4::code_bytes(2048U, 512U) == 524288U && i4::scale_count(2048U, 512U) == 16384U && i4::scale_count(512U, 2048U) == 16384U,
          "image sizes");
    // 4.25 bits per weight: 256 experts x 3 matrices of 2048 x 512.
    check(i4::layer_bytes(2048U, 512U, 256U) == 256ULL * 3ULL * (524288ULL + 32768ULL) &&
              i4::layer_bytes(2048U, 512U, 256U, i4::LayerMode::gate_up) == 256ULL * 2ULL * (524288ULL + 32768ULL) &&
              i4::layer_bytes(2048U, 512U, 256U, i4::LayerMode::none) == 0U, "layer bytes");
    const auto w = i4::workspace(2064U, 2064U * 8U, 514U, 2048U, 512U);
    check(w.tiles == 0U && w.count % 256U == 0U && w.token_codes % 256U == 0U && w.down_codes % 256U == 0U && w.gate % 256U == 0U &&
              w.token_scales >= w.token_codes + 2064U * 1024U && w.down_scales >= w.down_codes + 2064U * 8U * 256U &&
              w.bytes >= w.gate + std::size_t{2064U} * 8U * 512U * 4U,
          "workspace parts are aligned and disjoint");
    check(i4::plan(16384U, 256U) == 2 && i4::plan(16383U, 256U) == 1 && i4::tile_rows(2) == 128U && i4::tile_rows(1) == 64U, "tile plan");
    // Selection: explicit, FAST / TURBO, prefill regime, RDNA integer WMMA only.
    const auto rdna35 = lp::capabilities(lp::Device::rdna35), sm120 = lp::capabilities(lp::Device::sm_120);
    for (const auto weights : {g::ExpertWeights::gguf_kquant, g::ExpertWeights::gguf_iq}) {
        check(g::select(weights, rdna35, 2048U, g::Tier::fast, g::Override::w4a4) == g::Body::grouped_iu4a4, "rdna35 w4a4 prefill");
        check(g::select(weights, rdna35, 2048U, g::Tier::turbo, g::Override::w4a4) == g::Body::grouped_iu4a4, "rdna35 w4a4 turbo");
        check(g::select(weights, rdna35, 2048U, g::Tier::fast) == g::Body::incumbent, "explicit only at FAST");
        check(g::select(weights, rdna35, 2048U, g::Tier::turbo) == g::Body::incumbent, "explicit only at TURBO");
        check(g::select(weights, rdna35, 2048U, g::Tier::exact, g::Override::w4a4) == g::Body::incumbent, "never EXACT");
        check(g::select(weights, rdna35, 16U, g::Tier::fast, g::Override::w4a4) == g::Body::grouped_iu4a4, "rdna35 small_m w4a4");
        check(g::select(weights, rdna35, 64U, g::Tier::fast, g::Override::w4a4) == g::Body::grouped_iu4a4, "rdna35 mid w4a4");
        check(g::select(weights, lp::capabilities(lp::Device::rdna3), 64U, g::Tier::fast, g::Override::w4a4) == g::Body::incumbent, "rdna3 prefill regime only");
        check(g::select(weights, rdna35, 2048U, g::Tier::fast, g::Override::incumbent) == g::Body::incumbent, "override incumbent");
        check(g::select(weights, sm120, 2048U, g::Tier::fast, g::Override::w4a4) == g::Body::incumbent, "no row off RDNA");
    }
    check(g::name(g::Body::grouped_iu4a4) == "grouped-iu4a4", "body name");
    check(i4::identity(Activation::h128) != i4::identity(Activation::plain), "one identity per variant");
    bool ok = false;
    bool given = true;
    check(g::parse_w4a4_activation("", ok, given) == Activation::h128 && ok && !given, "no variant typed: the policy decides");
    check(g::parse_w4a4_activation("policy", ok, given) == Activation::h128 && ok && !given, "policy word");
    check(g::parse_w4a4_activation("plain", ok, given) == Activation::plain && ok && given, "plain variant");
    check(g::parse_w4a4_activation("h32", ok, given) == Activation::h128 && ok && given, "h32 names the h128 variant");
    (void)g::parse_w4a4_activation("h64", ok, given);
    check(!ok, "unknown variant refused");
    check(g::parse_w4a4_activation("rot", ok, given) == Activation::rot && ok && given &&
              g::parse_w4a4_activation("g32", ok, given) == Activation::rot && ok && given, "rot / g32 name the rotated g32 form");
    check(g::parse_w4a4_arm("", ok) == i4::Arm::p1 && ok && g::parse_w4a4_arm("p2", ok) == i4::Arm::p2 && ok &&
              g::parse_w4a4_arm("p3", ok) == i4::Arm::p3 && ok, "arms");
    (void)g::parse_w4a4_arm("p4", ok);
    check(!ok, "unknown arm refused");
}

// The body consumes the model's W4A4 policy (strix/lowprec/a4_policy.hpp).
void test_policy() {
    namespace a4 = strix::lowprec::a4;
    constexpr auto qwen4 = strix::moe_w4a4::policy(2048U, 512U);
    const auto r = i4::recipe(qwen4, false, Activation::plain);
    check(r.ok && r.activation == Activation::rot && r.weight == a4::WeightRule::mse_clip && !r.group_differs && !r.smooth_down,
          "qwen4 policy (h128, g32, mse_clip): the rot form, group honoured");
    check(std::string_view(a4::identity(i4::effective(r)).data()) == "h128.g32.mse.s0", "effective recipe word");
    check(i4::identity(r.activation, r.weight) == "grouped-iu4a4-rot-v2" && i4::identity(Activation::rot) == "grouped-iu4a4-rot-v1",
          "rot identities follow the weight rule");
    const auto g64 = i4::recipe(qwen4, true, Activation::h128);
    check(g64.ok && g64.group_differs && std::string_view(a4::identity(i4::effective(g64)).data()) == "h128.g64.mse.s0",
          "explicit h128: the 64-input chain form, the policy group reported as not honoured");
    check(i4::recipe(qwen4, true, Activation::plain).activation == Activation::plain, "explicit variant replaces the rotation");
    a4::Policy wide = qwen4;
    wide.gate_up.group = wide.down.group = 64U;
    check(i4::recipe(wide, false, Activation::plain).activation == Activation::h128, "a policy group of 64 selects the chain form");
    // Arms and smoothing: p3 folds the down smoothing on any form, p2 never does; gate/up smoothing needs the rot form.
    const auto p3 = i4::recipe(qwen4, false, Activation::plain, i4::Arm::p3);
    check(p3.ok && p3.smooth_down && !p3.smooth_gate_up &&
              std::string_view(a4::identity(i4::effective(p3, a4::Projection::down)).data()) == "h128.g32.mse.s1" &&
              std::string_view(a4::identity(i4::effective(p3, a4::Projection::gate_up)).data()) == "h128.g32.mse.s0",
          "arm p3: calibrated down smoothing in the down recipe word only");
    check(i4::layer_mode(qwen4, 7U, i4::Arm::p3) == i4::LayerMode::full, "arm p3 runs both projections at A4");
    // qwen4: a8_layers = 0:all and 39:all.
    check(i4::layer_mode(qwen4, 0U, i4::Arm::p1) == i4::LayerMode::none && i4::layer_mode(qwen4, 39U, i4::Arm::p2) == i4::LayerMode::none,
          "a8 layers keep their incumbent kernels");
    check(i4::layer_mode(qwen4, 7U, i4::Arm::p1) == i4::LayerMode::full && i4::layer_mode(qwen4, 7U, i4::Arm::p2) == i4::LayerMode::gate_up,
          "arms: p1 both projections, p2 gate/up only");
    a4::Policy down_only = qwen4;
    down_only.fallback[0] = {5U, 6U, false, true};
    down_only.fallbacks = 1U;
    check(i4::layer_mode(down_only, 5U, i4::Arm::p1) == i4::LayerMode::gate_up && i4::layer_mode(down_only, 4U, i4::Arm::p1) == i4::LayerMode::full,
          "a down-only A8 layer runs gate/up at A4");
    a4::Policy smooth = qwen4;
    smooth.down.smooth = a4::Smooth::calibrated;
    check(i4::recipe(smooth, false, Activation::h128).smooth_down && !i4::recipe(smooth, false, Activation::h128, i4::Arm::p2).smooth_down,
          "a calibrated down policy folds at load, except in arm p2 (its down keeps the stored tensor)");
    smooth.gate_up.smooth = a4::Smooth::calibrated;
    check(i4::recipe(smooth, false, Activation::h128).ok && !i4::recipe(smooth, true, Activation::h128).ok,
          "gate/up smoothing: the rot form only");
    a4::Policy h32 = qwen4;
    h32.gate_up.rotation = h32.down.rotation = 32U;
    check(!i4::recipe(h32, false, Activation::h128).ok && i4::recipe(h32, true, Activation::h128).ok, "rotation 32 needs an explicit variant");
}

// Rot form: the host image (paired column order, staged step order) against iu4a4_rot directly, and the quantised
// product against the FP32 product.
void test_rot_image(std::mt19937& rng) {
    namespace r4 = strix::moe_core::grouped_iu4a4_csr;
    namespace rot = r4::rot;
    constexpr unsigned in = 256U, half = 32U, n = 2U * half;
    std::normal_distribution<float> dist(0.0F, 0.05F);
    std::vector<float> w(std::size_t{n} * in), x(in);
    for (auto& v : w) v = dist(rng);
    for (auto& v : x) v = dist(rng) * 20.0F;
    x[77] = 30.0F;
    for (const auto rule : {rot::WeightRule::amax, rot::WeightRule::mse_clip}) {
        std::vector<std::uint8_t> codes(std::size_t{in} * n / 2U, 0), direct(codes.size(), 0);
        std::vector<float> steps(std::size_t{n} * (in / 128U)), wstep(steps.size());
        r4::build_matrix([&](unsigned r, float* out) { std::copy_n(w.data() + std::size_t{r} * in, in, out); }, in, n, half, rule,
                         codes.data(), steps.data());
        bool same = true;
        for (unsigned c = 0; c < n; ++c) {
            const unsigned source = rot::paired_column(c, half);
            for (unsigned b = 0; b < in / 128U; ++b) {
                const float* block = w.data() + std::size_t{source} * in + b * 128U;
                wstep[std::size_t{c} * (in / 128U) + b] = rot::requantise_values([block](unsigned i) { return block[i]; }, b, c, n, direct.data(), rule);
                same = same && wstep[std::size_t{c} * (in / 128U) + b] == steps[r4::step_index(b, c, n)];
            }
        }
        check(same && codes == direct, "rot image: codes and steps of iu4a4_rot::requantise_values in the paired column order");
        std::vector<float> y = x;
        std::vector<std::int8_t> aq(in);
        std::vector<std::uint8_t> au(in / 32U);
        const float base = rot::quantise_row(y.data(), in, aq.data(), au.data());
        double err = 0.0, ref = 0.0;
        bool bits = true;
        for (unsigned c = 0; c < n; ++c) {
            const float got = r4::dot(aq.data(), au.data(), base, codes.data(), steps.data(), in, n, c);
            const float contract = rot::dot(aq.data(), au.data(), base, codes.data(), wstep.data(), in, n, c);
            bits = bits && std::memcmp(&got, &contract, sizeof(float)) == 0;
            double exact = 0.0;
            const unsigned source = rot::paired_column(c, half);
            for (unsigned k = 0; k < in; ++k) exact += double{x[k]} * double{w[std::size_t{source} * in + k]};
            err += (got - exact) * (got - exact);
            ref += exact * exact;
        }
        check(bits, "rot reference dot: the bits of iu4a4_rot::dot");
        check(std::sqrt(err / ref) < 0.25, "rot product: close to the FP32 product of the stored rows");
    }
    check(r4::supported(2048U, 512U) && r4::supported(2560U, 640U) && !r4::supported(2048U, 500U), "rot shapes");
    const auto ws = r4::workspace(2064U, 2064U * 8U, 2048U, 512U);
    check(ws.bytes % 256U == 0U && ws.h % 256U == 0U && ws.map + 2064U * 8U * 4U <= ws.bytes, "rot workspace layout");
    check(r4::max_tiles(16512U, 256U) == 256U + 129U && r4::max_tiles(10U, 256U) == 10U, "rot tile bound");
}

void test_identity() {
    using namespace strix;
    const auto base = DecodeNumericalProfile::exact_v5;
    const NumericalProfilePair plain{base, base, 0U}, kq{base, base, kFastPrefillMoeKQuant},
        h{base, base, kFastPrefillMoeKQuant | kFastPrefillMoeW4a4H128}, p{base, base, kFastPrefillMoeKQuant | kFastPrefillMoeW4a4Plain},
        rot{base, base, kFastPrefillMoeKQuant | kFastPrefillMoeW4a4Rot},
        rot3{base, base, kFastPrefillMoeKQuant | kFastPrefillMoeW4a4Rot | kFastPrefillMoeW4a4P3};
    const auto id = [](NumericalProfilePair v) { return numerical_profile_pair_identity(v); };
    check(id(h) != id(kq) && id(p) != id(kq) && id(h) != id(p) && id(kq) != id(plain), "each W4A4 variant has its own pair identity");
    check(numerical_profile_pair_admitted(h) && numerical_profile_pair_admitted(p), "variant on the WMMA prompt MoE is admitted");
    check(!numerical_profile_pair_admitted({base, base, kFastPrefillMoeW4a4H128}), "W4A4 without the WMMA prompt MoE is refused");
    check(!numerical_profile_pair_admitted({base, base, kFastPrefillMoeKQuant | kFastPrefillMoeW4a4Variant}) &&
              !numerical_profile_pair_admitted({base, base, kFastPrefillMoeKQuant | kFastPrefillMoeW4a4Rot | kFastPrefillMoeW4a4Plain}),
          "two forms at once are refused");
    check(numerical_profile_pair_admitted(rot) && numerical_profile_pair_admitted(rot3) && id(rot) != id(h) && id(rot) != id(p) &&
              id(rot3) != id(rot), "the rot form and arm p3 have their own identities");
    check(!numerical_profile_pair_admitted({base, base, kFastPrefillMoeKQuant | kFastPrefillMoeW4a4Rot | kFastPrefillMoeW4a4Arm}),
          "two arms at once are refused");
    const NumericalProfilePair p2{base, base, kFastPrefillMoeKQuant | kFastPrefillMoeW4a4H128 | kFastPrefillMoeW4a4P2};
    check(numerical_profile_pair_admitted(p2) && id(p2) != id(h), "arm p2 has its own identity");
    check(!numerical_profile_pair_admitted({base, base, kFastPrefillMoeKQuant | kFastPrefillMoeW4a4P2}), "an arm without a variant is refused");
}

void test_admission() {
    using namespace strix;
    ModelManifest manifest;
    const auto add = [&](const std::string& name, std::uint64_t k, std::uint64_t n, std::uint64_t experts, std::uint32_t type,
                         std::uint64_t block, std::uint64_t block_bytes) {
        ManifestTensor t;
        t.name = name;
        t.dimensions = {k, n, experts};
        t.ggml_type = type;
        t.byte_size = experts * n * (k / block) * block_bytes;
        manifest.tensors.push_back(t);
    };
    for (const unsigned layer : {0U, 1U, 2U, 39U}) {  // qwen4 policy: 0 and 39 stay A8
        const std::string p = "blk." + std::to_string(layer);
        add(p + ".ffn_gate_exps.weight", 2048U, 512U, 256U, 12U, 256U, 144U);
        add(p + ".ffn_up_exps.weight", 2048U, 512U, 256U, 12U, 256U, 144U);
        add(p + ".ffn_down_exps.weight", 512U, 2048U, 256U, 14U, 256U, 210U);
    }
    add("blk.5.ffn_gate_exps.weight", 2048U, 512U, 256U, 12U, 256U, 144U);  // no partners: not admitted
    add("blk.6.ffn_gate_exps.weight", 4096U, 1536U, 128U, 12U, 256U, 144U);  // geometry outside the class
    add("blk.6.ffn_up_exps.weight", 4096U, 1536U, 128U, 12U, 256U, 144U);
    add("blk.6.ffn_down_exps.weight", 1536U, 4096U, 128U, 12U, 256U, 144U);
    const auto p1 = moe_w4a4::plan(manifest, {});
    check(p1.layers.size() == 2U && p1.policy_layers == 2U && p1.layers[0].layer == 1U && p1.layers[1].layer == 2U &&
              p1.layers[0].gate == 3U && p1.layers[0].up == 4U && p1.layers[0].down == 5U && p1.layers[0].mode == i4::LayerMode::full &&
              p1.recipe.activation == Activation::rot && !p1.refusal,
          "plan p1: policy layers at A4 in full mode, a8 layers left out");
    namespace rot = moe_core::grouped_iu4a4_csr;
    const auto resident = moe_w4a4::plan(manifest, {i4::Arm::p1, false, Activation::h128, false, false});
    check(resident.bytes == 2U * (i4::layer_bytes(2048U, 512U, 256U, i4::LayerMode::full, Activation::rot) + 768U) &&
              resident.scratch_bytes == 0U && !resident.layers[0].streamed &&
              i4::layer_bytes(2048U, 512U, 256U, i4::LayerMode::full, Activation::rot) == i4::layer_bytes(2048U, 512U, 256U),
          "plan resident bytes: the rot image costs what the 64-input image costs (4.25 bits per weight)");
    const std::uint64_t scratch = rot::stream_layout(256U, 2048U, 512U, true).bytes;
    check(p1.layers[0].streamed && p1.layers[1].streamed && p1.scratch_bytes == scratch &&
              p1.bytes == 2U * (rot::step_table_floats(256U, 2048U, 512U, true) * 4U + 256U) + scratch &&
              p1.bytes * 4U < resident.bytes * 3U,  // two layers: one scratch is half of the codes of both
          "plan streamed bytes: steps of each layer plus ONE shared layer scratch (codes only)");
    const auto p2 = moe_w4a4::plan(manifest, {i4::Arm::p2, false, Activation::h128});
    check(p2.layers.size() == 2U && p2.layers[0].mode == i4::LayerMode::gate_up && p2.layers[0].streamed &&
              p2.scratch_bytes == rot::stream_layout(256U, 2048U, 512U, false).bytes &&
              p2.bytes == 2U * (rot::step_table_floats(256U, 2048U, 512U, false) * 4U + 256U) + p2.scratch_bytes,
          "plan p2: gate/up images only (streamed without the down codes)");
    const auto p2r = moe_w4a4::plan(manifest, {i4::Arm::p2, false, Activation::h128, false, false});
    check(p2r.bytes == 2U * (i4::layer_bytes(2048U, 512U, 256U, i4::LayerMode::gate_up, Activation::rot) + 768U),
          "plan p2 resident: gate/up images only");
    const auto p3 = moe_w4a4::plan(manifest, {i4::Arm::p3, false, Activation::h128});
    check(p3.layers.empty() && p3.refusal && std::string_view(p3.refusal).find("STRIX_MOE_W4A4_SMOOTH") != std::string_view::npos,
          "arm p3 without calibration moments is declined by name");
    const auto p3m = moe_w4a4::plan(manifest, {i4::Arm::p3, false, Activation::h128, true});
    check(p3m.layers.size() == 2U && p3m.recipe.smooth_down &&
              p3m.bytes == p1.bytes + 2U * 2U * (256U * 512U * 4U + 256U) &&
              moe_w4a4::plan(manifest, {i4::Arm::p3, false, Activation::h128, true, false}).bytes == resident.bytes,
          "arm p3 with moments: the p1 layers; streamed adds the down factors (s, 1 / s), resident the same bytes");
    check(moe_w4a4::plan(manifest, {i4::Arm::p1, true, Activation::plain, false}, true).layers.size() == 4U,
          "the calibration tap names every layer of the class geometry");
    check(moe_w4a4::plan(manifest, {i4::Arm::p1, true, Activation::plain}).recipe.activation == Activation::plain, "explicit variant");
    {   // a type the device does not decode keeps the resident build; the rot form takes any 128-multiple geometry of a policy
        ModelManifest other;
        const auto put = [&](const std::string& name, std::uint64_t k, std::uint64_t n, std::uint64_t experts, std::uint32_t type,
                             std::uint64_t block, std::uint64_t block_bytes) {
            ManifestTensor t;
            t.name = name;
            t.dimensions = {k, n, experts};
            t.ggml_type = type;
            t.byte_size = experts * n * (k / block) * block_bytes;
            other.tensors.push_back(t);
        };
        for (const unsigned layer : {1U, 2U}) {
            const std::string p = "blk." + std::to_string(layer);
            put(p + ".ffn_gate_exps.weight", 1536U, 1536U, 512U, 12U, 256U, 144U);
            put(p + ".ffn_up_exps.weight", 1536U, 1536U, 512U, 12U, 256U, 144U);
            put(p + ".ffn_down_exps.weight", 1536U, 1536U, 512U, 12U, 256U, 144U);
        }
        const auto hy4 = STRIX_A4_POLICY(model_data::hy4_flash::moe);
        check(moe_w4a4::plan(other, {i4::Arm::p1, true, Activation::rot}).layers.empty(), "no policy: a geometry outside the class is refused");
        const auto h = moe_w4a4::plan(other, {i4::Arm::p1, true, Activation::rot}, false, &hy4);
        check(h.layers.size() == 2U && h.layers[0].streamed && h.layers[0].hidden == 1536U && h.layers[0].intermediate == 1536U &&
                  h.scratch_bytes == rot::stream_layout(512U, 1536U, 1536U, true).bytes,
              "rot geometry 1536 x 1536 under a model policy: admitted and streamed");
        check(moe_w4a4::plan(other, {i4::Arm::p1, true, Activation::h128}, false, &hy4).layers.empty(),
              "a chain form keeps the class geometry list");
        other.tensors[0].ggml_type = 3U;  // Q4_1: not decoded by the stream
        other.tensors[0].byte_size = 512U * 1536U * (1536U / 32U) * 20U;
        const auto q = moe_w4a4::plan(other, {i4::Arm::p1, true, Activation::rot}, false, &hy4);
        check(q.layers.size() == 1U || (q.layers.size() == 2U && !q.layers[0].streamed && q.layers[1].streamed),
              "a layer of an undecoded type keeps the resident image");
    }
    manifest.tensors[5].byte_size -= 1U;
    check(moe_w4a4::plan(manifest, {}).layers.size() == 1U, "a tensor whose size differs from its type and shape is refused");
    ModelManifest empty;
    check(moe_w4a4::plan(empty, {}).refusal != nullptr, "no layer: a refusal reason");
}
}  // namespace

// The stream encoder's code arithmetic (grouped_iu4a4_csr::a4_code_of_rint, pack_codes8) against the rule it replaces:
// a4_code_f(v, s) == a4_code_of_rint(rint(v / s)) on edge quotients, NaN / infinite values and steps and a sweep of float
// bit patterns; pack_codes8 == the OR of (c & 15) << 4 j on every code pair and random code words.
void test_stream_code_arithmetic(std::mt19937& rng) {
    namespace r4 = strix::moe_core::grouped_iu4a4_csr;
    namespace im = strix::core::integer_math;
    const auto same = [](float v, float s) { return im::a4_code_f(v, s) == r4::a4_code_of_rint(std::rint(v / s)); };
    bool ok = true;
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    const float specials[] = {0.0F, -0.0F, inf, -inf, nan, -nan, std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::denorm_min(),
                              std::numeric_limits<float>::min(), std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(),
                              1.0F, -1.0F, 0.3F, 1e-30F, 1e30F};
    for (float v : specials)
        for (float st : specials) ok = ok && same(v, st);
    for (int k = -9; k <= 9; ++k)
        for (float base : {static_cast<float>(k), static_cast<float>(k) + 0.5F}) {
            float v = base;
            for (int i = 0; i < 4; ++i) v = std::nextafter(v, -inf);
            for (int i = 0; i < 9; ++i, v = std::nextafter(v, inf)) ok = ok && same(v, 1.0F) && same(v * 0.25F, 0.25F) && same(-v, 1.0F);
        }
    for (std::uint64_t bits = 0; bits <= 0xFFFFFFFFULL; bits += 4099U) {
        const float q = std::bit_cast<float>(static_cast<std::uint32_t>(bits));
        ok = ok && same(q, 1.0F);
    }
    std::uniform_real_distribution<float> val(-12.0F, 12.0F), stp(0.01F, 3.0F);
    for (int i = 0; i < 1000000 && ok; ++i) ok = same(val(rng), stp(rng));
    check(ok, "stream codes: a4_code_of_rint(rint(v / s)) == a4_code_f(v, s)");
    const auto reference = [](const int (&c)[8]) {
        std::uint32_t w = 0;
        for (unsigned j = 0; j < 8U; ++j) w |= (static_cast<std::uint32_t>(c[j]) & 15U) << (4U * j);
        return w;
    };
    bool packed = true;
    for (unsigned j = 0; j < 7U; ++j)
        for (int a = -8; a <= 7; ++a)
            for (int b = -8; b <= 7; ++b) {
                int c[8] = {};
                c[j] = a;
                c[j + 1U] = b;
                packed = packed && r4::pack_codes8(c) == reference(c);
            }
    std::uniform_int_distribution<int> code(-7, 7);
    for (int i = 0; i < 1000000 && packed; ++i) {
        int c[8];
        for (int& x : c) x = code(rng);
        packed = r4::pack_codes8(c) == reference(c);
    }
    check(packed, "stream codes: pack_codes8 == OR of (c & 15) << 4 j");
}

int main() {
    std::mt19937 rng(20261206U);
    test_stream_code_arithmetic(rng);
    test_hadamard(rng);
    test_activation_quantiser(rng);
    test_weight_image(rng);
    test_int_reference_exact();
    test_products(rng);
    test_class_tables();
    test_policy();
    test_rot_image(rng);
    test_identity();
    test_admission();
    if (failures != 0) return 1;
    std::puts("grouped iu4 g64 host test: ok");
    return 0;
}
