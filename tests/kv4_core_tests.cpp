// Host unit tests for strix/core/kv4.hpp:
//   - exhaustive 4-bit signed nibble packing/unpacking round-trip ([-7, +7], -8 never emitted)
//   - exact odd symmetry (encode(-x) == -encode(x), including ties, zeros, subnormals, outliers)
//   - zero, -0.0, FP32 subnormal, FP16 subnormal scale, FP16 scale overflow clamping, +/-Inf, NaN
//   - exact 4-bit storage geometry (4x vs BF16, 2x vs FP8 on codes; FP16 scale overhead for G=32 and G=64)
//   - dot_group / dot_row / axpy_group / accumulate_v_row agreement with decoded FP32 reference
//   - BF16 row round-trip
//   - cosine similarity and per-group max-abs error bounds on synthetic Gaussian and outlier KV heads
//   - strictly opt-in turbo-only policy (never changes exact, fast, quality, or default turbo)
#include "strix/core/kv4.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace kv4 = strix::core::kv4;
using strix::profile::Name;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

struct Rng {
    std::mt19937 gen{20260401U};
    double uniform() { return (static_cast<double>(gen()) + 0.5) / 4294967296.0; }
    float normal() {
        const double u = uniform();
        const double v = uniform();
        return static_cast<float>(std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v));
    }
};

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double x = static_cast<double>(a[i]);
        const double y = static_cast<double>(b[i]);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    return (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
}

void test_nibble_pack_roundtrip() {
    for (int lo = kv4::kCodeMin; lo <= kv4::kCodeMax; ++lo) {
        for (int hi = kv4::kCodeMin; hi <= kv4::kCodeMax; ++hi) {
            const std::uint8_t packed = kv4::pack_pair(lo, hi);
            check(kv4::unpack_lo(packed) == lo, "pack_pair / unpack_lo exact round-trip");
            check(kv4::unpack_hi(packed) == hi, "pack_pair / unpack_hi exact round-trip");
        }
    }
    // Sign-extension sanity for 0x8 (-8) if present in external data.
    check(kv4::unpack_nibble_signed(0x08U) == -8, "two's-complement -8 sign extends cleanly");
}

template <unsigned GroupSize>
void test_exact_grid_roundtrip() {
    std::array<float, GroupSize> src{}, dst{};
    std::array<std::uint8_t, GroupSize / 2U> codes{};
    std::uint16_t scale_bits = 0U;
    // Scale = 0.25 is exact in FP16; amax = 7 * 0.25 = 1.75 -> scale_bits = f16(0.25) exact.
    constexpr float step = 0.25F;
    for (unsigned i = 0U; i < GroupSize; ++i) {
        const int q = static_cast<int>(i % 15U) - 7;
        src[i] = static_cast<float>(q) * step;
    }
    const unsigned flags = kv4::encode_group<GroupSize>(src.data(), codes.data(), scale_bits);
    check(flags == kv4::flag_ok, "exact grid flags ok");
    check(kv4::scale_from_f16(scale_bits) == step, "exact FP16 scale recovered");
    kv4::decode_group<GroupSize>(codes.data(), scale_bits, dst.data());
    for (unsigned i = 0U; i < GroupSize; ++i) {
        check(dst[i] == src[i], "exact grid value round-trips bit-for-bit");
    }
}

template <unsigned GroupSize>
void test_edge_values_and_clamping() {
    std::array<float, GroupSize> src{}, dst{};
    std::array<std::uint8_t, GroupSize / 2U> codes{};
    std::uint16_t scale_bits = 0xFFFFU;

    // 1. All zeros and -0.0F
    for (unsigned i = 0U; i < GroupSize; ++i) src[i] = (i & 1U) ? -0.0F : 0.0F;
    unsigned flags = kv4::encode_group<GroupSize>(src.data(), codes.data(), scale_bits);
    check(flags == kv4::flag_ok, "zero group flags ok");
    check(scale_bits == 0U, "zero group scale is +0.0");
    kv4::decode_group<GroupSize>(codes.data(), scale_bits, dst.data());
    for (unsigned i = 0U; i < GroupSize; ++i) check(dst[i] == 0.0F, "zero group decodes to 0");
    for (const auto b : codes) check(b == 0U, "zero group codes are 0");

    // 2. FP32 subnormals (below FP16 subnormal threshold) -> underflow cleanly to 0 without NaN
    src.fill(0.0F);
    src[0] = std::numeric_limits<float>::denorm_min();
    src[1] = -1e-40F;
    src[2] = 1e-30F;
    flags = kv4::encode_group<GroupSize>(src.data(), codes.data(), scale_bits);
    check(flags == kv4::flag_ok, "FP32 subnormals flag_ok");
    check(scale_bits == 0U, "FP32 subnormals underflow FP16 scale to 0");
    kv4::decode_group<GroupSize>(codes.data(), scale_bits, dst.data());
    for (float v : dst) check(v == 0.0F, "FP32 subnormals decode to 0");

    // 3. FP16 subnormal scale regime: amax = 7 * 2^-24 -> scale_bits = 0x0001 (exact smallest FP16 subnormal)
    src.fill(0.0F);
    constexpr float f16_min_sub = 0x1p-24F;
    src[0] = 7.0F * f16_min_sub;
    src[1] = -3.0F * f16_min_sub;
    src[2] = 1.0F * f16_min_sub;
    flags = kv4::encode_group<GroupSize>(src.data(), codes.data(), scale_bits);
    check(flags == kv4::flag_ok, "FP16 subnormal scale flags ok");
    check(scale_bits == 0x0001U, "FP16 subnormal scale bits == 0x0001");
    kv4::decode_group<GroupSize>(codes.data(), scale_bits, dst.data());
    check(dst[0] == 7.0F * f16_min_sub && dst[1] == -3.0F * f16_min_sub && dst[2] == f16_min_sub,
          "FP16 subnormal scale preserves small values");

    // 4. Huge finite outliers exceeding FP16 max scale (amax / 7 > 65504): scale clamps to 65504, codes clamp to +/-7
    src.fill(0.0F);
    src[0] = 1.0e6F;
    src[1] = -2.5e7F;
    src[2] = 65504.0F * 3.0F;
    src[3] = -65504.0F * 2.0F;
    flags = kv4::encode_group<GroupSize>(src.data(), codes.data(), scale_bits);
    check((flags & kv4::flag_overflow) != 0U && (flags & kv4::flag_nonfinite) == 0U,
          "huge finite outlier raises flag_overflow only");
    check(scale_bits == kv4::kMaxFiniteF16Bits, "overflowing scale clamps to max finite FP16 (65504)");
    kv4::decode_group<GroupSize>(codes.data(), scale_bits, dst.data());
    check(dst[0] == 7.0F * 65504.0F && dst[1] == -7.0F * 65504.0F, "huge outliers clamp to +/-7 * 65504");
    check(dst[2] == 3.0F * 65504.0F && dst[3] == -2.0F * 65504.0F, "in-range values preserve codes under clamped scale");

    // 5. Explicit quantize_code clamping beyond [-7, +7], +/-Inf, and NaN
    check(kv4::quantize_code(100.0F, 1.0F) == 7, "positive outlier clamps to +7");
    check(kv4::quantize_code(-100.0F, 1.0F) == -7, "negative outlier clamps to -7");
    check(kv4::quantize_code(std::numeric_limits<float>::infinity(), 1.0F) == 7, "+Inf clamps to +7");
    check(kv4::quantize_code(-std::numeric_limits<float>::infinity(), 1.0F) == -7, "-Inf clamps to -7");
    check(kv4::quantize_code(std::numeric_limits<float>::quiet_NaN(), 1.0F) == 0, "NaN quantizes to 0");
    check(kv4::quantize_code(1.0F, 0.0F) == 0, "zero scale quantizes to 0");

    // 6. Non-finite inputs mixed with finite values in a group
    src.fill(0.0F);
    src[0] = std::numeric_limits<float>::infinity();
    src[1] = -std::numeric_limits<float>::infinity();
    src[2] = std::numeric_limits<float>::quiet_NaN();
    src[3] = 3.5F;
    src[4] = -1.5F;
    flags = kv4::encode_group<GroupSize>(src.data(), codes.data(), scale_bits);
    check((flags & kv4::flag_nonfinite) != 0U && (flags & kv4::flag_overflow) == 0U,
          "non-finite input raises flag_nonfinite");
    check(kv4::scale_from_f16(scale_bits) == 0.5F, "finite amax determines scale even when Inf/NaN present");
    kv4::decode_group<GroupSize>(codes.data(), scale_bits, dst.data());
    check(dst[0] == 3.5F && dst[1] == -3.5F && dst[2] == 0.0F && dst[3] == 3.5F && dst[4] == -1.5F,
          "+Inf/-Inf clamp to +/-7*s, NaN -> 0, finite values preserved");
    for (float v : dst) check(std::isfinite(v), "decoded output is always finite");
}

template <unsigned GroupSize>
void test_symmetry() {
    Rng rng;
    std::array<float, GroupSize> pos{}, neg{}, dpos{}, dneg{};
    std::array<std::uint8_t, GroupSize / 2U> cpos{}, cneg{};
    std::uint16_t spos = 0U, sneg = 0U;

    // Include exact half-integer ties, zeros, subnormals, normal Gaussians, and outliers.
    const float ties[] = {0.5F, 1.5F, 2.5F, 3.5F, 4.5F, 5.5F, 6.5F, 7.0F};
    for (int trial = 0; trial < 128; ++trial) {
        for (unsigned i = 0U; i < GroupSize; ++i) {
            float v = 0.0F;
            if (trial == 0) {
                v = (i < 8U) ? ties[i] : ((i < 16U) ? -ties[i - 8U] : 0.0F);
            } else if (trial == 1) {
                v = (i % 7U == 0U) ? 1e6F : rng.normal();
            } else {
                v = rng.normal() * (i % 13U == 0U ? 16.0F : 1.0F);
            }
            pos[i] = v;
            neg[i] = -v;
        }
        const unsigned fpos = kv4::encode_group<GroupSize>(pos.data(), cpos.data(), spos);
        const unsigned fneg = kv4::encode_group<GroupSize>(neg.data(), cneg.data(), sneg);
        check(fpos == fneg, "symmetry: flags identical for x and -x");
        check(spos == sneg, "symmetry: FP16 scale identical for x and -x");
        for (unsigned j = 0U; j < GroupSize / 2U; ++j) {
            const int plo = kv4::unpack_lo(cpos[j]), phi = kv4::unpack_hi(cpos[j]);
            const int nlo = kv4::unpack_lo(cneg[j]), nhi = kv4::unpack_hi(cneg[j]);
            check(plo >= kv4::kCodeMin && plo <= kv4::kCodeMax, "symmetry: lo code in [-7, +7]");
            check(phi >= kv4::kCodeMin && phi <= kv4::kCodeMax, "symmetry: hi code in [-7, +7]");
            check(nlo == -plo && nhi == -phi, "symmetry: codes negate exactly for -x");
        }
        kv4::decode_group<GroupSize>(cpos.data(), spos, dpos.data());
        kv4::decode_group<GroupSize>(cneg.data(), sneg, dneg.data());
        for (unsigned i = 0U; i < GroupSize; ++i) {
            check(dneg[i] == -dpos[i], "symmetry: decode(-x) == -decode(x)");
        }
    }
}

void test_storage_sizes() {
    static_assert(kv4::identity<32U>() == "kv4-sym-g32-f16-v1");
    static_assert(kv4::identity<64U>() == "kv4-sym-g64-f16-v1");

    for (const std::uint32_t dim : {64U, 128U, 256U, 512U}) {
        for (const std::uint32_t heads : {2U, 4U, 8U}) {
            for (const unsigned g : {kv4::kDefaultGroupSize, kv4::kAltGroupSize}) {
                const auto m = kv4::token_kv_metrics(heads, dim, g);
                const std::size_t elems = std::size_t{2U} * heads * dim;
                check(m.elements == elems, "token_kv_metrics element count");
                check(m.bf16 == elems * 2U, "BF16 bytes = 2 B/elem");
                check(m.fp8 == elems, "FP8 bytes = 1 B/elem");
                check(m.codes * 4U == m.bf16, "KV4 code storage is exact 4x smaller than BF16");
                check(m.codes * 2U == m.fp8, "KV4 code storage is exact 2x smaller than FP8");
                check(m.scales == (elems / g) * 2U, "KV4 FP16 scales = 2 B/group");
                check(m.total == m.codes + m.scales, "KV4 total = codes + scales");
                // Total compression ratio including FP16 scales: >3.5x vs BF16, >1.75x vs FP8.
                check(m.total * 35U < m.bf16 * 10U, "KV4 total bytes < BF16 / 3.5");
                check(m.total * 175U < m.fp8 * 100U, "KV4 total bytes < FP8 / 1.75");
            }
        }
    }
    // Concrete checks: single 128-dim head row (256 B BF16, 128 B FP8, 64 B KV4 codes).
    check(kv4::total_bytes(128U, 32U) == 64U + 8U, "head_dim=128 G=32: 72 B total (64 B codes + 8 B scales)");
    check(kv4::total_bytes(128U, 64U) == 64U + 4U, "head_dim=128 G=64: 68 B total (64 B codes + 4 B scales)");
    // Invalid geometries return 0.
    check(kv4::total_bytes(100U, 32U) == 0U, "misaligned elements rejected");
    check(kv4::total_bytes(128U, 16U) == 0U, "unsupported group size rejected");
    check(kv4::token_kv_metrics(0U, 128U, 32U).total == 0U, "zero heads rejected");
}

template <unsigned GroupSize>
void test_dot_axpy_and_bf16() {
    Rng rng;
    constexpr std::size_t dim = 256U;
    std::vector<float> q(dim), k(dim), v(dim), k_dec(dim), v_dec(dim);
    for (std::size_t i = 0; i < dim; ++i) {
        q[i] = rng.normal();
        k[i] = rng.normal() * (i % 37U == 0U ? 8.0F : 1.0F);
        v[i] = rng.normal();
    }
    std::vector<std::uint8_t> k_codes(kv4::code_bytes(dim)), v_codes(kv4::code_bytes(dim));
    std::vector<std::uint16_t> k_scales(kv4::group_count(dim, GroupSize)),
        v_scales(kv4::group_count(dim, GroupSize));

    check(kv4::encode_row<GroupSize>(k, k_codes, k_scales) == kv4::flag_ok, "encode_row K ok");
    check(kv4::encode_row<GroupSize>(v, v_codes, v_scales) == kv4::flag_ok, "encode_row V ok");
    kv4::decode_row<GroupSize>(k_codes, k_scales, k_dec);
    kv4::decode_row<GroupSize>(v_codes, v_scales, v_dec);

    // dot_row must match FP32 dot(q, k_dec) tightly.
    const float got_dot = kv4::dot_row<GroupSize>(q, k_codes, k_scales);
    double ref_dot = 0.0;
    for (std::size_t i = 0; i < dim; ++i) ref_dot += static_cast<double>(q[i]) * static_cast<double>(k_dec[i]);
    const double dot_err = std::fabs(static_cast<double>(got_dot) - ref_dot);
    check(dot_err <= 1e-4 * (1.0 + std::fabs(ref_dot)), "dot_row matches decoded FP32 dot product");

    // accumulate_v_row must match weight * v_dec accumulation tightly.
    std::vector<float> acc(dim, 0.0F), ref_acc(dim, 0.0F);
    const float weights[] = {0.15F, 0.60F, 0.25F};
    for (float w : weights) {
        kv4::accumulate_v_row<GroupSize>(w, v_codes, v_scales, acc);
        for (std::size_t i = 0; i < dim; ++i) ref_acc[i] += w * v_dec[i];
    }
    double max_v_err = 0.0;
    for (std::size_t i = 0; i < dim; ++i)
        max_v_err = std::max(max_v_err, std::fabs(static_cast<double>(acc[i] - ref_acc[i])));
    check(max_v_err <= 1e-5, "accumulate_v_row matches decoded FP32 weighted accumulation");

    // BF16 row helper matches FP32 encode/decode of BF16-rounded inputs.
    std::vector<std::uint16_t> src_bf16(dim), dst_bf16(dim);
    std::vector<float> src_from_bf16(dim), dec_from_f32(dim);
    for (std::size_t i = 0; i < dim; ++i) {
        src_bf16[i] = kv4::f32_to_bf16_bits(k[i]);
        src_from_bf16[i] = kv4::bf16_bits_to_f32(src_bf16[i]);
    }
    std::vector<std::uint8_t> c1(kv4::code_bytes(dim)), c2(kv4::code_bytes(dim));
    std::vector<std::uint16_t> s1(kv4::group_count(dim, GroupSize)), s2(kv4::group_count(dim, GroupSize));
    check(kv4::encode_bf16_row<GroupSize>(src_bf16, c1, s1) == kv4::flag_ok, "encode_bf16_row ok");
    check(kv4::encode_row<GroupSize>(src_from_bf16, c2, s2) == kv4::flag_ok, "encode_row from bf16 ok");
    check(c1 == c2 && s1 == s2, "encode_bf16_row bit-identical to FP32 encode_row");
    kv4::decode_bf16_row<GroupSize>(c1, s1, dst_bf16);
    kv4::decode_row<GroupSize>(c2, s2, dec_from_f32);
    for (std::size_t i = 0; i < dim; ++i)
        check(dst_bf16[i] == kv4::f32_to_bf16_bits(dec_from_f32[i]), "decode_bf16_row matches BF16-rounded decode_row");
}

template <unsigned GroupSize>
void test_synthetic_kv_heads_quality() {
    Rng rng;
    constexpr std::size_t num_heads = 512U;
    constexpr std::size_t head_dim = 128U;
    constexpr std::size_t total = num_heads * head_dim;

    for (const bool with_outliers : {false, true}) {
        std::vector<float> src(total), dec(total), q(total);
        for (std::size_t i = 0; i < total; ++i) {
            float x = rng.normal();
            if (with_outliers && (i % 64U == 7U)) x *= 18.0F;
            src[i] = x;
            q[i] = rng.normal();
        }
        std::vector<std::uint8_t> codes(kv4::code_bytes(total));
        std::vector<std::uint16_t> scales(kv4::group_count(total, GroupSize));
        const unsigned flags = kv4::encode_row<GroupSize>(src, codes, scales);
        check(flags == kv4::flag_ok, "synthetic KV heads encode flag_ok");
        kv4::decode_row<GroupSize>(codes, scales, dec);

        // Verify per-group max-abs error bound on EVERY single group.
        double worst_ratio = 0.0;
        for (std::size_t g = 0; g < total / GroupSize; ++g) {
            double amax = 0.0, max_err = 0.0;
            for (unsigned j = 0U; j < GroupSize; ++j) {
                const double x = static_cast<double>(src[g * GroupSize + j]);
                const double y = static_cast<double>(dec[g * GroupSize + j]);
                amax = std::max(amax, std::fabs(x));
                max_err = std::max(max_err, std::fabs(x - y));
            }
            const double bound = kv4::max_abs_error_bound(amax);
            check(max_err <= bound, "every element obeys theoretical max_abs_error_bound(group_amax)");
            if (bound > 0.0) worst_ratio = std::max(worst_ratio, max_err / bound);
        }

        // Verify cosine similarity on full KV tensor and on per-head Q*K dot scores.
        const double kv_cos = cosine_similarity(src, dec);
        std::vector<float> scores_ref(num_heads), scores_kv4(num_heads);
        for (std::size_t h = 0; h < num_heads; ++h) {
            double sref = 0.0;
            for (std::size_t d = 0; d < head_dim; ++d)
                sref += static_cast<double>(q[h * head_dim + d]) * static_cast<double>(src[h * head_dim + d]);
            scores_ref[h] = static_cast<float>(sref);
            scores_kv4[h] = kv4::dot_row<GroupSize>(
                std::span<const float>(q.data() + h * head_dim, head_dim),
                std::span<const std::uint8_t>(codes.data() + h * (head_dim / 2U), head_dim / 2U),
                std::span<const std::uint16_t>(scales.data() + h * (head_dim / GroupSize), head_dim / GroupSize));
        }
        const double score_cos = cosine_similarity(scores_ref, scores_kv4);
        std::printf("KV4 G=%u %-8s: kv_cos=%.6f score_cos=%.6f worst_err/bound=%.4f\n",
                    GroupSize, with_outliers ? "outlier" : "gaussian", kv_cos, score_cos, worst_ratio);

        const double min_kv_cos = with_outliers ? (GroupSize == 32U ? 0.980 : 0.965) : 0.992;
        const double min_score_cos = with_outliers ? (GroupSize == 32U ? 0.980 : 0.965) : 0.990;
        check(kv_cos >= min_kv_cos, "KV head cosine similarity meets threshold");
        check(score_cos >= min_score_cos, "Q*K score cosine similarity meets threshold");
    }
}

void test_opt_in_policy() {
    // Without explicit opt-in, EVERY tier (including turbo!) stays off.
    for (const Name tier : {Name::standard, Name::fast, Name::quality, Name::turbo}) {
        const auto d = kv4::resolve_opt_in(tier, std::nullopt);
        check(d.mode == kv4::Mode::off && !d.explicit_opt_in && !d.refused,
              "default without opt-in keeps KV4 off on every tier");
        check(!kv4::admits(tier, false), "admits(tier, false) is always false");
    }

    // exact, quality, and fast REFUSE explicit KV4 opt-in.
    for (const Name tier : {Name::standard, Name::fast, Name::quality}) {
        const auto d = kv4::resolve_opt_in(tier, kv4::Mode::kv4_g32);
        check(d.mode == kv4::Mode::off && d.refused && !d.reason.empty(),
              "exact/fast/quality refuse explicit KV4 opt-in");
        check(!kv4::admits(tier, true), "admits(non-turbo, true) is false");
    }

    // Only turbo + explicit opt-in activates KV4.
    const auto t32 = kv4::resolve_opt_in(Name::turbo, kv4::Mode::kv4_g32);
    check(t32.mode == kv4::Mode::kv4_g32 && t32.explicit_opt_in && !t32.refused,
          "turbo + explicit kv4 activates kv4-g32");
    check(kv4::mode_group_size(t32.mode) == 32U && kv4::mode_identity(t32.mode) == "kv4-sym-g32-f16-v1",
          "kv4_g32 metadata");
    const auto t64 = kv4::resolve_opt_in(Name::turbo, kv4::Mode::kv4_g64);
    check(t64.mode == kv4::Mode::kv4_g64 && t64.explicit_opt_in && !t64.refused,
          "turbo + explicit kv4-g64 activates kv4-g64");
    check(kv4::mode_group_size(t64.mode) == 64U && kv4::mode_identity(t64.mode) == "kv4-sym-g64-f16-v1",
          "kv4_g64 metadata");
    check(kv4::admits(Name::turbo, true), "admits(turbo, true) is true");

    // CLI parser tests.
    check(kv4::parse_opt_in("kv4") == kv4::Mode::kv4_g32, "parse kv4");
    check(kv4::parse_opt_in("kv4-g32") == kv4::Mode::kv4_g32, "parse kv4-g32");
    check(kv4::parse_opt_in("kv4-g64") == kv4::Mode::kv4_g64, "parse kv4-g64");
    check(kv4::parse_opt_in("off") == kv4::Mode::off && kv4::parse_opt_in("native") == kv4::Mode::off,
          "parse off/native");
    check(!kv4::parse_opt_in("fp4").has_value(), "unknown word rejected");

    const char* argv1[] = {"bin", "--kv-cache", "kv4", "--other"};
    std::optional<kv4::Mode> opt;
    int i = 1;
    check(kv4::take_cli_opt_in(4, argv1, i, opt) && i == 2 && opt == kv4::Mode::kv4_g32,
          "take_cli_opt_in --kv-cache kv4");
    i = 3;
    check(!kv4::take_cli_opt_in(4, argv1, i, opt), "take_cli_opt_in ignores unrelated flags");

    const char* argv2[] = {"bin", "--kv-cache=kv4-g64"};
    opt.reset();
    i = 1;
    check(kv4::take_cli_opt_in(2, argv2, i, opt) && i == 1 && opt == kv4::Mode::kv4_g64,
          "take_cli_opt_in --kv-cache=kv4-g64");

    bool threw_dup = false;
    try {
        (void)kv4::take_cli_opt_in(2, argv2, i, opt);
    } catch (const std::invalid_argument&) {
        threw_dup = true;
    }
    check(threw_dup, "duplicate --kv-cache throws");

    const char* argv_bad[] = {"bin", "--kv-cache", "bogus"};
    opt.reset();
    i = 1;
    bool threw_bad = false;
    try {
        (void)kv4::take_cli_opt_in(3, argv_bad, i, opt);
    } catch (const std::invalid_argument&) {
        threw_bad = true;
    }
    check(threw_bad, "invalid --kv-cache value throws");
}

}  // namespace

int main() {
    test_nibble_pack_roundtrip();
    test_exact_grid_roundtrip<32U>();
    test_exact_grid_roundtrip<64U>();
    test_edge_values_and_clamping<32U>();
    test_edge_values_and_clamping<64U>();
    test_symmetry<32U>();
    test_symmetry<64U>();
    test_storage_sizes();
    test_dot_axpy_and_bf16<32U>();
    test_dot_axpy_and_bf16<64U>();
    test_synthetic_kv_heads_quality<32U>();
    test_synthetic_kv_heads_quality<64U>();
    test_opt_in_policy();

    if (failures != 0) {
        std::fprintf(stderr, "kv4_core_tests: %d failure(s)\n", failures);
        return 1;
    }
    std::puts("kv4_core_tests: PASS");
    return 0;
}
