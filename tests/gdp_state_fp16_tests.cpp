#include "strix/core/gdp_state_fp16.hpp"
#include "strix/numeric/f16_bits.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

using namespace strix::core;

void check(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(std::string("gdp_state_fp16_tests failed: ") + msg);
    }
}

std::uint32_t f32_bits(float f) noexcept {
    std::uint32_t b = 0U;
    std::memcpy(&b, &f, sizeof(b));
    return b;
}

float bits_f32(std::uint32_t b) noexcept {
    float f = 0.0F;
    std::memcpy(&f, &b, sizeof(f));
    return f;
}

// Deterministic SplitMix64 PRNG for portable, compiler-independent test vectors.
struct SplitMix64 {
    std::uint64_t state;

    explicit SplitMix64(std::uint64_t seed) noexcept : state(seed) {}

    std::uint64_t next_u64() noexcept {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31U);
    }

    // Uniform in [0, 1).
    float next_unit() noexcept {
        const std::uint32_t top24 = static_cast<std::uint32_t>(next_u64() >> 40U);
        return static_cast<float>(top24) * (1.0F / 16777216.0F);
    }

    // Uniform in [-1, 1).
    float next_signed() noexcept {
        return 2.0F * next_unit() - 1.0F;
    }

    // Approximate zero-mean unit-variance Gaussian via sum of 12 uniforms - 6.
    float next_normal() noexcept {
        float sum = -6.0F;
        for (int i = 0; i < 12; ++i) {
            sum += next_unit();
        }
        return sum;
    }
};

void test_exhaustive_fp16_roundtrip_and_parity() {
    for (std::uint32_t raw = 0U; raw <= 0xFFFFU; ++raw) {
        const auto h = static_cast<std::uint16_t>(raw);
        const float f = fp16_to_fp32(h);
        const float ref_f = strix::numeric::f16_bits::f16_bits_to_f32(h);

        if (fp16_is_nan(h)) {
            check(std::isnan(f), "FP16 NaN must decode to FP32 NaN");
            check(std::signbit(f) == fp16_signbit(h), "FP16 NaN decode must preserve signbit");
            const std::uint16_t rt = fp32_to_fp16_rne(f);
            check(fp16_is_nan(rt), "FP32 NaN must re-encode to FP16 NaN");
            check(fp16_signbit(rt) == fp16_signbit(h), "FP16 NaN re-encode must preserve signbit");
            const std::uint16_t rt_clamped = fp32_to_fp16_rne(f, true);
            check(fp16_is_nan(rt_clamped), "clamped NaN must remain NaN");
        } else {
            check(f32_bits(f) == f32_bits(ref_f),
                  "fp16_to_fp32 must match f16_bits_to_f32 bit-for-bit");
            const std::uint16_t rt = fp32_to_fp16_rne(f);
            check(rt == h, "fp16 -> fp32 -> fp16 must round-trip bit-for-bit");
            const std::uint16_t rt_clamped = fp32_to_fp16_rne(f, true);
            check(rt_clamped == h, "all representable FP16 values must round-trip with clamp=true");
            const std::uint16_t ref_rt = strix::numeric::f16_bits::f32_to_f16_bits(f);
            check(rt == ref_rt, "fp32_to_fp16_rne must match f32_to_f16_bits");
        }
    }
}

void test_ieee_rne_edge_cases() {
    // 1. Signed zeros (+0.0 and -0.0) and underflow sign preservation.
    check(fp32_to_fp16_rne(0.0F) == kFp16PosZeroBits, "+0.0f -> 0x0000");
    check(fp32_to_fp16_rne(-0.0F) == kFp16NegZeroBits, "-0.0f -> 0x8000");
    check(f32_bits(fp16_to_fp32(kFp16PosZeroBits)) == 0x00000000U, "0x0000 -> +0.0f");
    check(f32_bits(fp16_to_fp32(kFp16NegZeroBits)) == 0x80000000U, "0x8000 -> -0.0f");
    check(fp32_to_fp16_rne(1.0e-30F) == kFp16PosZeroBits, "+tiny -> +0.0");
    check(fp32_to_fp16_rne(-1.0e-30F) == kFp16NegZeroBits, "-tiny -> -0.0");

    // 2. Normal ties-to-even around 1.0 (ULP in [1, 2) is 2^-10 = 1/1024).
    const float ulp1 = 0x1p-10F;
    const float tie_even_down = 1.0F + 0.5F * ulp1;       // tie between 0x3C00 (even) and 0x3C01 (odd)
    const float tie_odd_up = 1.0F + 1.5F * ulp1;          // tie between 0x3C01 (odd) and 0x3C02 (even)
    const float tie_even_down2 = 1.0F + 2.5F * ulp1;      // tie between 0x3C02 (even) and 0x3C03 (odd)
    const float just_above_tie = std::nextafter(tie_even_down, 2.0F);
    const float just_below_tie = std::nextafter(tie_even_down, 0.0F);

    check(fp32_to_fp16_rne(tie_even_down) == 0x3C00U, "normal tie-to-even (down to even)");
    check(fp32_to_fp16_rne(tie_odd_up) == 0x3C02U, "normal tie-to-even (up to even)");
    check(fp32_to_fp16_rne(tie_even_down2) == 0x3C02U, "normal tie-to-even (2.5 ULP -> 2)");
    check(fp32_to_fp16_rne(just_above_tie) == 0x3C01U, "1 FP32 ULP above tie rounds up");
    check(fp32_to_fp16_rne(just_below_tie) == 0x3C00U, "1 FP32 ULP below tie rounds down");
    check(fp32_to_fp16_rne(-tie_even_down) == 0xBC00U, "negative normal tie-to-even (down)");
    check(fp32_to_fp16_rne(-tie_odd_up) == 0xBC02U, "negative normal tie-to-even (up)");

    // Exponent carry on tie: halfway between 0x3FFF (odd) and 0x4000 (2.0, even).
    const float carry_tie = 2.0F - 0.5F * ulp1;
    check(fp32_to_fp16_rne(carry_tie) == 0x4000U, "tie at 0x3FFF/0x4000 carries to 2.0");
    check(fp32_to_fp16_rne(std::nextafter(carry_tie, 0.0F)) == 0x3FFFU,
          "just below 0x3FFF/0x4000 tie stays 0x3FFF");

    // 3. Subnormal boundaries and ties-to-even.
    const float half_min_sub = 0x1p-25F;  // tie between 0x0000 (even) and 0x0001 (odd)
    const float min_sub = 0x1p-24F;
    check(fp32_to_fp16_rne(half_min_sub) == kFp16PosZeroBits, "2^-25 tie rounds to +0 (even)");
    check(fp32_to_fp16_rne(-half_min_sub) == kFp16NegZeroBits, "-2^-25 tie rounds to -0 (even)");
    check(fp32_to_fp16_rne(std::nextafter(half_min_sub, 1.0F)) == kFp16MinSubnormalBits,
          "nextafter(2^-25, +inf) rounds up to min subnormal 0x0001");
    check(fp32_to_fp16_rne(-std::nextafter(half_min_sub, 1.0F)) == 0x8001U,
          "-nextafter(2^-25, +inf) rounds to -min subnormal 0x8001");
    check(fp32_to_fp16_rne(min_sub) == kFp16MinSubnormalBits, "2^-24 exact min subnormal");
    check(fp32_to_fp16_rne(1.5F * min_sub) == 0x0002U, "1.5 * 2^-24 tie -> 0x0002 (even)");
    check(fp32_to_fp16_rne(2.5F * min_sub) == 0x0002U, "2.5 * 2^-24 tie -> 0x0002 (even)");
    check(fp32_to_fp16_rne(3.5F * min_sub) == 0x0004U, "3.5 * 2^-24 tie -> 0x0004 (even)");

    // Subnormal -> normal carry boundary: halfway between 0x03FF (odd) and 0x0400 (2^-14, even).
    const float sub_to_norm_tie = 1023.5F * min_sub;
    check(fp32_to_fp16_rne(sub_to_norm_tie) == kFp16MinNormalBits,
          "1023.5 * 2^-24 tie carries to min normal 0x0400");
    check(fp32_to_fp16_rne(std::nextafter(sub_to_norm_tie, 0.0F)) == kFp16MaxSubnormalBits,
          "just below 1023.5 * 2^-24 stays max subnormal 0x03FF");
    check(fp32_to_fp16_rne(-sub_to_norm_tie) == 0x8400U,
          "-1023.5 * 2^-24 tie carries to -min normal 0x8400");

    // 4. Overflow boundary (65504 max finite, 65520 exact RNE overflow tie) and clamp_overflow.
    const float just_below_ovf = std::nextafter(kFp16OverflowThresholdRne, 0.0F);
    check(f32_bits(kFp16OverflowThresholdRne) == 0x477FF000U, "65520.0f bit pattern check");
    check(fp32_to_fp16_rne(kFp16MaxFinite, false) == kFp16MaxFiniteBits, "65504 -> 0x7BFF");
    check(fp32_to_fp16_rne(kFp16MaxFinite, true) == kFp16MaxFiniteBits, "65504 clamped -> 0x7BFF");
    check(fp32_to_fp16_rne(just_below_ovf, false) == kFp16MaxFiniteBits,
          "65519.99609375 -> 0x7BFF");
    check(fp32_to_fp16_rne(just_below_ovf, true) == kFp16MaxFiniteBits,
          "65519.99609375 clamped -> 0x7BFF");
    check(fp32_to_fp16_rne(kFp16OverflowThresholdRne, false) == kFp16PosInfBits,
          "65520.0f unclamped -> +Inf");
    check(fp32_to_fp16_rne(kFp16OverflowThresholdRne, true) == kFp16MaxFiniteBits,
          "65520.0f clamped -> +65504");
    check(fp32_to_fp16_rne(-kFp16OverflowThresholdRne, false) == kFp16NegInfBits,
          "-65520.0f unclamped -> -Inf");
    check(fp32_to_fp16_rne(-kFp16OverflowThresholdRne, true) == 0xFBFFU,
          "-65520.0f clamped -> -65504");
    check(fp32_to_fp16_rne(1.0e20F, false) == kFp16PosInfBits, "1e20 unclamped -> +Inf");
    check(fp32_to_fp16_rne(1.0e20F, true) == kFp16MaxFiniteBits, "1e20 clamped -> +65504");
    check(fp32_to_fp16_rne(-std::numeric_limits<float>::max(), false) == kFp16NegInfBits,
          "-FLT_MAX unclamped -> -Inf");
    check(fp32_to_fp16_rne(-std::numeric_limits<float>::max(), true) == 0xFBFFU,
          "-FLT_MAX clamped -> -65504");

    // 5. Inf and NaN handling (both unclamped and clamped).
    const float pos_inf = std::numeric_limits<float>::infinity();
    const float neg_inf = -pos_inf;
    const float pos_qnan = bits_f32(0x7FC00001U);
    const float neg_qnan = bits_f32(0xFFC00042U);
    const float pos_snan = bits_f32(0x7F800001U);

    check(fp32_to_fp16_rne(pos_inf, false) == kFp16PosInfBits, "+Inf -> 0x7C00");
    check(fp32_to_fp16_rne(pos_inf, true) == kFp16PosInfBits, "+Inf stays +Inf when clamped");
    check(fp32_to_fp16_rne(neg_inf, false) == kFp16NegInfBits, "-Inf -> 0xFC00");
    check(fp32_to_fp16_rne(neg_inf, true) == kFp16NegInfBits, "-Inf stays -Inf when clamped");
    check(fp16_is_inf(kFp16PosInfBits) && fp16_is_inf(kFp16NegInfBits), "fp16_is_inf");
    check(!fp16_is_finite(kFp16PosInfBits) && fp16_is_finite(kFp16MaxFiniteBits), "fp16_is_finite");

    for (float nan_val : {pos_qnan, neg_qnan, pos_snan}) {
        const std::uint16_t h0 = fp32_to_fp16_rne(nan_val, false);
        const std::uint16_t h1 = fp32_to_fp16_rne(nan_val, true);
        check(fp16_is_nan(h0) && fp16_is_nan(h1), "NaN must encode to FP16 NaN");
        check(fp16_signbit(h0) == std::signbit(nan_val), "NaN signbit preserved");
        check(std::isnan(fp16_to_fp32(h0)), "FP16 NaN decodes to FP32 NaN");
    }
}

void test_paired_and_quad_helpers() {
    // Verify 2x storage/bandwidth reduction geometry.
    constexpr std::size_t kElements = 128U * 128U * 32U;
    check(gdp_fp16_state_bytes(kElements) * 2U == gdp_fp32_state_bytes(kElements),
          "FP16 state must be exact 2x smaller than FP32");
    check(gdp_fp16_pair_count(kElements) == kElements / 2U, "pair count check");

    const std::array<float, 8> src = {
        -0.0F, 1.00048828125F, 0x1p-24F, -1023.5F * 0x1p-24F,
        65520.0F, -65520.0F, 3.1415927F, -0.125F,
    };

    std::array<std::uint16_t, 8> buf_u16{};
    std::array<std::uint32_t, 4> buf_u32{};

    // Test unclamped paired store/load.
    for (std::size_t i = 0U; i < 4U; ++i) {
        store_fp16x2_rne(buf_u16.data() + i * 2U, src[i * 2U], src[i * 2U + 1U], false);
        store_fp16x2_rne(buf_u32.data(), i, src[i * 2U], src[i * 2U + 1U], false);
        check(load_fp16x2_bits(buf_u16.data() + i * 2U) == buf_u32[i],
              "uint16_t* and uint32_t* paired stores must match bit-for-bit");
        const Fp32Pair p16 = load_fp16x2_f32(buf_u16.data() + i * 2U);
        const Fp32Pair p32 = load_fp16x2_f32(buf_u32.data(), i);
        check(f32_bits(p16.lo) == f32_bits(p32.lo) && f32_bits(p16.hi) == f32_bits(p32.hi),
              "paired loads must match bit-for-bit");
        check(buf_u16[i * 2U] == fp32_to_fp16_rne(src[i * 2U], false), "paired lo bit match");
        check(buf_u16[i * 2U + 1U] == fp32_to_fp16_rne(src[i * 2U + 1U], false),
              "paired hi bit match");
    }

    // Test clamped quad store/load (4 elements = 8 bytes).
    std::array<std::uint16_t, 4> quad_buf{};
    const Fp32Quad q_in{src[4], src[5], src[6], src[7]};
    store_fp16x4_rne(quad_buf.data(), q_in, true);
    check(quad_buf[0] == kFp16MaxFiniteBits && quad_buf[1] == 0xFBFFU,
          "clamped quad store must clamp +/-65520 to +/-65504");
    const Fp32Quad q_out = load_fp16x4_f32(quad_buf.data());
    check(q_out.x == kFp16MaxFinite && q_out.y == -kFp16MaxFinite,
          "clamped quad load values mismatch");
    check(f32_bits(q_out.z) == f32_bits(fp16_to_fp32(fp32_to_fp16_rne(src[6], true))) &&
              f32_bits(q_out.w) == f32_bits(fp16_to_fp32(fp32_to_fp16_rne(src[7], true))),
          "quad load z/w mismatch");

    // Verify scalar, paired, and quad gdp_state_step agree bit-for-bit.
    const float decay = 0.96875F;
    const Fp32Quad delta{0.123456F, -0.098765F, 0.004321F, -0.250125F};
    const Fp16x4 init_quad = load_fp16x4_bits(quad_buf.data());
    const Fp16x4 next_quad = gdp_state_step_fp16x4_rne(init_quad, decay, delta, true);
    const std::uint32_t next_lo_pair =
        gdp_state_step_fp16x2_rne(init_quad.lo_pair, decay, delta.x, delta.y, true);
    const std::uint32_t next_hi_pair =
        gdp_state_step_fp16x2_rne(init_quad.hi_pair, decay, delta.z, delta.w, true);
    check(next_quad.lo_pair == next_lo_pair && next_quad.hi_pair == next_hi_pair,
          "quad step must match paired step bit-for-bit");
    check(unpack_fp16x2_lo(next_lo_pair) ==
              gdp_state_step_fp16_rne(quad_buf[0], decay, delta.x, true) &&
              unpack_fp16x2_hi(next_lo_pair) ==
                  gdp_state_step_fp16_rne(quad_buf[1], decay, delta.y, true) &&
              unpack_fp16x2_lo(next_hi_pair) ==
                  gdp_state_step_fp16_rne(quad_buf[2], decay, delta.z, true) &&
              unpack_fp16x2_hi(next_hi_pair) ==
                  gdp_state_step_fp16_rne(quad_buf[3], decay, delta.w, true),
          "paired step must match scalar step bit-for-bit");
}

struct DriftReport {
    double max_abs_err = 0.0;
    double max_rel_err = 0.0;  // over |ref| >= 1e-2
    double rel_l2_err = 0.0;
    double min_cos_sim = 1.0;
    double final_cos_sim = 1.0;
    double final_rel_l2_err = 0.0;
    double final_max_abs_err = 0.0;
};

DriftReport compute_vector_stats(const float* ref, const std::uint16_t* fp16_bits, std::size_t n) {
    double dot = 0.0;
    double n_ref2 = 0.0;
    double n_f162 = 0.0;
    double diff2 = 0.0;
    double max_abs = 0.0;
    double max_rel = 0.0;

    for (std::size_t i = 0U; i < n; ++i) {
        const double r = static_cast<double>(ref[i]);
        const double h = static_cast<double>(fp16_to_fp32(fp16_bits[i]));
        const double d = std::abs(h - r);
        if (d > max_abs) max_abs = d;
        if (std::abs(r) >= 1.0e-2) {
            const double rel = d / std::abs(r);
            if (rel > max_rel) max_rel = rel;
        }
        dot += r * h;
        n_ref2 += r * r;
        n_f162 += h * h;
        diff2 += d * d;
    }

    DriftReport rep{};
    rep.final_max_abs_err = max_abs;
    rep.max_abs_err = max_abs;
    rep.max_rel_err = max_rel;
    rep.final_rel_l2_err = (n_ref2 > 0.0) ? std::sqrt(diff2 / n_ref2) : 0.0;
    rep.rel_l2_err = rep.final_rel_l2_err;
    rep.final_cos_sim =
        (n_ref2 > 0.0 && n_f162 > 0.0) ? (dot / (std::sqrt(n_ref2) * std::sqrt(n_f162))) : 1.0;
    rep.min_cos_sim = rep.final_cos_sim;
    return rep;
}

void test_10k_step_synthetic_gdp_recurrence_drift() {
    constexpr std::size_t kSteps = 10000U;
    constexpr std::size_t kDim = 128U;  // Matches K=128 in gdp_state_recur_multislot_reg_kernel

    SplitMix64 rng(0x57A1E16F1600D00DULL);

    // ---- Regime A: 10,000-step elementwise decay*state + delta recurrence ----
    {
        std::array<float, kDim> state_f32{};
        std::array<std::uint16_t, kDim> state_f16{};

        DriftReport agg{};
        for (std::size_t step = 0U; step < kSteps; ++step) {
            // Typical per-step GDP retention decay in [0.92, 0.995].
            const float decay = 0.92F + 0.075F * rng.next_unit();
            for (std::size_t i = 0U; i < kDim; i += 2U) {
                const float d0 = 0.15F * rng.next_normal();
                const float d1 = 0.15F * rng.next_normal();

                state_f32[i] = std::fmaf(decay, state_f32[i], d0);
                state_f32[i + 1U] = std::fmaf(decay, state_f32[i + 1U], d1);

                const std::uint32_t cur_pair = load_fp16x2_bits(state_f16.data() + i);
                const std::uint32_t nxt_pair =
                    gdp_state_step_fp16x2_rne(cur_pair, decay, d0, d1, true);
                store_fp16x2_bits(state_f16.data() + i, nxt_pair);
            }

            if ((step + 1U) % 500U == 0U || step + 1U == kSteps) {
                const DriftReport cur = compute_vector_stats(state_f32.data(), state_f16.data(), kDim);
                if (cur.max_abs_err > agg.max_abs_err) agg.max_abs_err = cur.max_abs_err;
                if (cur.max_rel_err > agg.max_rel_err) agg.max_rel_err = cur.max_rel_err;
                if (cur.rel_l2_err > agg.rel_l2_err) agg.rel_l2_err = cur.rel_l2_err;
                if (cur.final_cos_sim < agg.min_cos_sim) agg.min_cos_sim = cur.final_cos_sim;
                if (step + 1U == kSteps) {
                    agg.final_cos_sim = cur.final_cos_sim;
                    agg.final_rel_l2_err = cur.final_rel_l2_err;
                    agg.final_max_abs_err = cur.final_max_abs_err;
                }
            }
        }

        std::printf(
            "[gdp_state_fp16] 10k-step elementwise (decay*s+delta, K=%zu): "
            "max_abs=%.6e final_max_abs=%.6e max_rel(|r|>=1e-2)=%.6e "
            "max_rel_l2=%.6e final_rel_l2=%.6e min_cos=%.9f final_cos=%.9f\n",
            kDim, agg.max_abs_err, agg.final_max_abs_err, agg.max_rel_err, agg.rel_l2_err,
            agg.final_rel_l2_err, agg.min_cos_sim, agg.final_cos_sim);

        check(agg.max_abs_err < 1.0e-2, "10k elementwise max abs drift too large");
        check(agg.rel_l2_err < 5.0e-3, "10k elementwise rel L2 drift too large");
        check(agg.min_cos_sim > 0.99999, "10k elementwise cosine similarity too low");
    }

    // ---- Regime B: 10,000-step full R=2 reflection GDP row recurrence (K=128) ----
    {
        constexpr std::size_t kReflections = 2U;
        std::array<float, kDim> state_f32{};
        std::array<std::uint16_t, kDim> state_f16{};
        std::array<float, kDim> q{};
        std::array<float, kReflections * kDim> k_ref{};
        std::array<float, kReflections> v_ref{};
        std::array<float, kReflections> inv_beta{};

        DriftReport agg{};
        double max_y_abs_err = 0.0;
        double y_dot = 0.0;
        double y_ref2 = 0.0;
        double y_f162 = 0.0;
        double y_diff2 = 0.0;

        for (std::size_t step = 0U; step < kSteps; ++step) {
            const float retain = 0.92F + 0.075F * rng.next_unit();

            // Unit-normalized Q and K vectors (matching GDP qk_norm).
            float q_ss = 1.0e-6F;
            for (std::size_t i = 0U; i < kDim; ++i) {
                q[i] = rng.next_normal();
                q_ss += q[i] * q[i];
            }
            const float inv_q = 1.0F / std::sqrt(q_ss);
            for (std::size_t i = 0U; i < kDim; ++i) q[i] *= inv_q;

            for (std::size_t r = 0U; r < kReflections; ++r) {
                float k_ss = 1.0e-6F;
                for (std::size_t i = 0U; i < kDim; ++i) {
                    const float val = rng.next_normal();
                    k_ref[r * kDim + i] = val;
                    k_ss += val * val;
                }
                const float inv_k = 1.0F / std::sqrt(k_ss);
                for (std::size_t i = 0U; i < kDim; ++i) k_ref[r * kDim + i] *= inv_k;
                v_ref[r] = 0.5F * rng.next_normal();
                // Typical sigmoid(beta) in [0.05, 0.5].
                inv_beta[r] = 0.05F + 0.45F * rng.next_unit();
            }

            // Pure FP32 reference matching gdp_state_recur_multislot_reg_kernel.
            for (std::size_t i = 0U; i < kDim; ++i) state_f32[i] *= retain;
            for (std::size_t r = 0U; r < kReflections; ++r) {
                const float* kr = k_ref.data() + r * kDim;
                float dot = 0.0F;
                for (std::size_t i = 0U; i < kDim; ++i) dot = std::fmaf(kr[i], state_f32[i], dot);
                const float d = (v_ref[r] - dot) * inv_beta[r];
                for (std::size_t i = 0U; i < kDim; ++i) state_f32[i] = std::fmaf(kr[i], d, state_f32[i]);
            }
            float y_ref = 0.0F;
            for (std::size_t i = 0U; i < kDim; ++i) y_ref = std::fmaf(q[i], state_f32[i], y_ref);

            // FP16-RNE state recurrence.
            const float y_f16 = gdp_state_row_recur_fp16_rne<kDim>(
                state_f16.data(), q.data(), k_ref.data(), v_ref.data(), inv_beta.data(),
                kReflections, retain, true);

            const double yd = std::abs(static_cast<double>(y_f16) - static_cast<double>(y_ref));
            if (yd > max_y_abs_err) max_y_abs_err = yd;
            y_dot += static_cast<double>(y_ref) * static_cast<double>(y_f16);
            y_ref2 += static_cast<double>(y_ref) * static_cast<double>(y_ref);
            y_f162 += static_cast<double>(y_f16) * static_cast<double>(y_f16);
            y_diff2 += yd * yd;

            if ((step + 1U) % 500U == 0U || step + 1U == kSteps) {
                const DriftReport cur = compute_vector_stats(state_f32.data(), state_f16.data(), kDim);
                if (cur.max_abs_err > agg.max_abs_err) agg.max_abs_err = cur.max_abs_err;
                if (cur.max_rel_err > agg.max_rel_err) agg.max_rel_err = cur.max_rel_err;
                if (cur.rel_l2_err > agg.rel_l2_err) agg.rel_l2_err = cur.rel_l2_err;
                if (cur.final_cos_sim < agg.min_cos_sim) agg.min_cos_sim = cur.final_cos_sim;
                if (step + 1U == kSteps) {
                    agg.final_cos_sim = cur.final_cos_sim;
                    agg.final_rel_l2_err = cur.final_rel_l2_err;
                    agg.final_max_abs_err = cur.final_max_abs_err;
                }
            }
        }

        const double y_rel_l2 = (y_ref2 > 0.0) ? std::sqrt(y_diff2 / y_ref2) : 0.0;
        const double y_cos =
            (y_ref2 > 0.0 && y_f162 > 0.0) ? (y_dot / (std::sqrt(y_ref2) * std::sqrt(y_f162))) : 1.0;

        std::printf(
            "[gdp_state_fp16] 10k-step GDP row recur (K=%zu, R=%zu): "
            "state max_abs=%.6e final_max_abs=%.6e max_rel(|r|>=1e-2)=%.6e "
            "max_rel_l2=%.6e final_rel_l2=%.6e min_cos=%.9f final_cos=%.9f | "
            "readout y max_abs=%.6e rel_l2=%.6e cos=%.9f\n",
            kDim, kReflections, agg.max_abs_err, agg.final_max_abs_err, agg.max_rel_err,
            agg.rel_l2_err, agg.final_rel_l2_err, agg.min_cos_sim, agg.final_cos_sim,
            max_y_abs_err, y_rel_l2, y_cos);

        check(agg.max_abs_err < 1.0e-2, "10k GDP row state max abs drift too large");
        check(agg.rel_l2_err < 5.0e-3, "10k GDP row state rel L2 drift too large");
        check(agg.min_cos_sim > 0.99999, "10k GDP row state cosine similarity too low");
        check(y_rel_l2 < 5.0e-3, "10k GDP readout rel L2 drift too large");
        check(y_cos > 0.99999, "10k GDP readout cosine similarity too low");
    }
}

}  // namespace

int main() {
    test_exhaustive_fp16_roundtrip_and_parity();
    test_ieee_rne_edge_cases();
    test_paired_and_quad_helpers();
    test_10k_step_synthetic_gdp_recurrence_drift();
    std::printf("[gdp_state_fp16] ALL TESTS PASSED\n");
    return 0;
}
