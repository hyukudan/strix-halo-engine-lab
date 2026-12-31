#pragma once
// Contract dense-iu4a4-rot-v1: the rotated W4A4 class of the shared dense tall GEMM on integer WMMA (IU4 x IU4).
// y[m][n] = sum_k x[m][k] w[n][k] is computed as (R x)[m] . (W R)[n] with R = H128 / sqrt(128) (a4_tiles::fwht128:
// symmetric, orthogonal, block diagonal over 128 inputs), both operands quantised to int4 codes in [-7, 7]:
//   Activations, per row m, groups of kGroupA (32 or 64) rotated inputs:
//     amax_g = max |y| over the group; amax_m = max_g amax_g; base_m = amax_m / (7 * kUMax) (FP32);
//     u_g = 1 for amax_g == 0, else min(kUMax, max(1, ceil(amax_g / (7 * base_m)))) (an INTEGER relative scale);
//     step_g = base_m * u_g; code = a4_code_f(y, step_g) (rint, clamp +-7, NaN -> 0).
//     A zero row has base 0 (codes 0, u 1). A non-finite row maximum gives base = that value (the output is NaN).
//   Weights, once at load, from the IU4 g64 pack (core/iu4.hpp layout, dense_linear_iu4.hpp:150): per column n and
//     block of kBlock = 128 inputs: dequantise (q * fp16 scale, exact in FP32), fwht128, step = a4_step_f(amax),
//     code = a4_code_f. Output: the same tile layout as the pack (codes) + FP32 steps [N][K/128].
//     Weight rule trait (WeightRule): `amax` is the rule above (contract v1). `mse_clip` (contract v2) takes, among the
//     clip candidates step_i = a4_step_f(amax * a4_clip_ratio(i)), i = 0..kA4ClipSteps-1 (ratio 1.00 down to 0.60),
//     the first one with the least block error sum_k (y_k - step_i * code_i(y_k))^2 (FP32, ascending k, no
//     contraction; a NaN error keeps candidate 0). Load time only: the codes keep [-7, 7], the dot and every kernel
//     are unchanged; only the weight image bits differ. Each binder names its rule (v1 stays the default).
//     `mse_s16` (contract v3) uses all 16 levels of the signed nibble: codes in [-8, 7] (a4_code_f(v, step, -8)) and a
//     signed block step. Per clip ratio i it tries, in this order, v2's step a4_step_f(amax * ratio_i), then
//     +a4s16_step_f(amax * ratio_i) and -a4s16_step_f(amax * ratio_i) (amax / 8: the step whose sign puts level -8 on
//     the negative tail, resp. on the positive one); the first least error wins (same sum, same NaN rule). Every
//     candidate is coded in [-8, 7], so the block error is never above v2's on the same values. Weights only: activation
//     codes stay in [-7, 7]; |weight code| <= 8 keeps |code product| <= 56 (bounds below).
//   Dot (bit-defined; the kernel performs exactly these operations):
//     C = cumulative integer dot over k (never reset; |C| <= K * 56 < 2^23 for K <= kMaxInputs: an activation code is
//     in [-7, 7], a weight code in [-8, 7]);
//     per block b: t = lead_b * C_before_b + sum_{g in b} e_g * C_after_g, where e_g = u_g - u_{g+1} (u past the
//     block's last group = 0) and lead_b = -u_{first group of b}. By Abel summation t = sum_{g in b} u_g * P_g exactly
//     (P_g = the group's integer dot), so the per-A-group scale costs one integer multiply-add per output element and
//     no conversion. |t| <= kBlock * 56 * kUMax < 2^24, so float(t) is exact;
//     acc = fmaf(float(t), wstep[n][b], acc) in ascending b; y = acc * base_m.
// Why this form (wave4 sd_i4 STATE (4)): with FP group scales every A group pays convert + scale product + FMA per
// output element (measured 65 TOPS of 109 at a g32); here an A group pays 1 VALU op per element and a W block 2.
// Model-agnostic. Home: shared (backend core; host + device rule, no model names).
#include "a4_tiles.hpp"
#include "iu4_onfly.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string_view>

#if defined(__HIPCC__)
#define STRIX_ROT_HD __host__ __device__
#else
#define STRIX_ROT_HD
#endif

namespace strix::core::iu4a4_rot {
inline constexpr const char* kIdentity = "dense-iu4a4-rot-v1";
// Weight image rule: amax = v1 (default), mse_clip = v2, mse_s16 = v3.
enum class WeightRule : std::uint8_t { amax = 1, mse_clip = 2, mse_s16 = 3 };
inline constexpr const char* identity(WeightRule rule) {
    return rule == WeightRule::mse_s16 ? "dense-iu4a4-rot-v3" : rule == WeightRule::mse_clip ? "dense-iu4a4-rot-v2" : kIdentity;
}
inline constexpr const char* identity_for_group(unsigned group_a, WeightRule rule = WeightRule::amax) noexcept {
    if (group_a == 64U) {
        return rule == WeightRule::mse_s16 ? "dense-iu4a4-rot-v3-g64"
             : rule == WeightRule::mse_clip ? "dense-iu4a4-rot-v2-g64"
                                            : "dense-iu4a4-rot-v1-g64";
    }
    return identity(rule);
}
// Opus S1 selective GROUP64 policy: use G64 + 0.9 activation clip everywhere except
// ffn_down_shexp.weight and ffn_down.weight (which stay on G32 with unclipped 1.0f).
inline constexpr float kS1Clip = 0.9f;
[[nodiscard]] inline constexpr bool iu4a4_s1_uses_group64(std::string_view tensor_name) noexcept {
    return !tensor_name.ends_with("ffn_down_shexp.weight") && !tensor_name.ends_with("ffn_down.weight");
}
[[nodiscard]] inline constexpr unsigned iu4a4_s1_group_a(std::string_view tensor_name) noexcept {
    return iu4a4_s1_uses_group64(tensor_name) ? 64U : 32U;
}
[[nodiscard]] inline constexpr float iu4a4_s1_clip(std::string_view tensor_name) noexcept {
    return iu4a4_s1_uses_group64(tensor_name) ? kS1Clip : 1.0f;
}
// Lowest weight code of a rule's image: -8 for the 16-level rule (v3), -7 otherwise.
inline constexpr int weight_code_min(WeightRule rule) { return rule == WeightRule::mse_s16 ? -8 : -7; }
inline constexpr unsigned kBlock = 128;   // Hadamard block = weight group
#ifndef STRIX_HIP_IU4A4_GROUP64
#define STRIX_HIP_IU4A4_GROUP64 0
#endif
inline constexpr unsigned kGroupA = STRIX_HIP_IU4A4_GROUP64 ? 64U : 32U;
inline constexpr unsigned kGroupsPerBlock = kBlock / kGroupA;
inline constexpr int kUMax = 255;
inline constexpr unsigned kMaxInputs = 131072;  // keeps |C| < 2^23 (a signed 24-bit multiply operand)
[[nodiscard]] constexpr bool dense_shape(unsigned inputs, unsigned outputs) {
    return inputs != 0U && inputs % kBlock == 0U && inputs <= kMaxInputs &&
           outputs != 0U && outputs % 16U == 0U;
}
static_assert(std::int64_t{kMaxInputs} * 56 < (std::int64_t{1} << 23), "cumulative C must fit a signed 24-bit operand");
static_assert(std::int64_t{kBlock} * 56 * kUMax < (std::int64_t{1} << 24), "a block's t must convert to FP32 exactly");

// Activation side, one row of `in` inputs (in % kBlock == 0, in <= kMaxInputs). `y` holds the row and is rotated in
// place; codes[in], u[in / GroupA]. Returns base_m. `clip` scales only the group amax (row base is unchanged);
// default 1.0f preserves contract v1 exactly, 0.9f implements Opus S1 clipping on G64 layers.
template <unsigned GroupA = kGroupA>
STRIX_ROT_HD inline float quantise_row(float* y, unsigned in, std::int8_t* codes, std::uint8_t* u, float clip = 1.0f) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    static_assert(GroupA == 32U || GroupA == 64U, "GroupA must be 32 or 64");
    float amax_m = 0.0f, bad = 0.0f;
    bool finite = true;
    for (unsigned b = 0; b < in; b += kBlock) a4_tiles::fwht128(y + b);
    for (unsigned k = 0; k < in; ++k) {
        const float a = a4_tiles::fabs_(y[k]);
        if (!(a <= 3.402823466e38f)) {  // NaN or Inf: the first one becomes the base
            if (finite) bad = y[k];
            finite = false;
        } else if (a > amax_m) {
            amax_m = a;
        }
    }
    const float base = finite ? amax_m / (7.0f * static_cast<float>(kUMax)) : bad;
    for (unsigned g = 0; g < in / GroupA; ++g) {
        const float* v = y + g * GroupA;
        float amax = 0.0f;
        for (unsigned i = 0; i < GroupA; ++i) amax = a4_tiles::fabs_(v[i]) > amax ? a4_tiles::fabs_(v[i]) : amax;
        const float eff_amax = (clip == 1.0f) ? amax : (amax * clip);
        int ug = 1;
        if (finite && base > 0.0f && eff_amax > 0.0f) {
            const float q = eff_amax / (7.0f * base);
            ug = q >= static_cast<float>(kUMax) ? kUMax : static_cast<int>(::ceilf(q));
            ug = ug < 1 ? 1 : ug;
        }
        u[g] = static_cast<std::uint8_t>(ug);
        const float step = base * static_cast<float>(ug);
        for (unsigned i = 0; i < GroupA; ++i)
            codes[g * GroupA + i] = static_cast<std::int8_t>(finite && base > 0.0f ? integer_math::a4_code_f(v[i], step) : 0);
    }
    return base;
}

// Abel coefficients of one block of row m: e[0..kGroups-1] and lead (see the header).
template <unsigned GroupA = kGroupA>
struct BlockCoefT {
    static_assert(GroupA == 32U || GroupA == 64U, "GroupA must be 32 or 64");
    static constexpr unsigned kGroups = kBlock / GroupA;
    int e[kGroups];
    int lead;
};
using BlockCoef = BlockCoefT<kGroupA>;
template <unsigned GroupA = kGroupA>
STRIX_ROT_HD inline BlockCoefT<GroupA> block_coef(const std::uint8_t* u_block) {
    static_assert(GroupA == 32U || GroupA == 64U, "GroupA must be 32 or 64");
    constexpr unsigned kGroups = kBlock / GroupA;
    BlockCoefT<GroupA> c{};
    for (unsigned g = 0; g < kGroups; ++g)
        c.e[g] = int(u_block[g]) - (g + 1U < kGroups ? int(u_block[g + 1U]) : 0);
    c.lead = -int(u_block[0]);
    return c;
}

// Byte of input k, column n in the IU4 tile layout (N columns, N % 16 == 0); low nibble = even k.
STRIX_ROT_HD inline std::size_t pack_byte(unsigned k, unsigned n, unsigned outputs) {
    return ((std::size_t(k / 16U) * (outputs / 16U) + n / 16U) * 16U + n % 16U) * 8U + (k % 16U) / 2U;
}
STRIX_ROT_HD inline int pack_code(const std::uint8_t* packed, unsigned k, unsigned n, unsigned outputs) {
    const unsigned nib = (packed[pack_byte(k, n, outputs)] >> ((k & 1U) * 4U)) & 15U;
    return nib < 8U ? int(nib) : int(nib) - 16;
}
STRIX_ROT_HD inline void put_code(std::uint8_t* packed, unsigned k, unsigned n, unsigned outputs, int code) {
    std::uint8_t& b = packed[pack_byte(k, n, outputs)];
    const unsigned sh = (k & 1U) * 4U;
    b = static_cast<std::uint8_t>((b & ~(15U << sh)) | ((static_cast<unsigned>(code) & 15U) << sh));
}

// Weight side, one column n of one block b, from the g64 pack (codes + fp16 scales [N][K/64] as raw bits) into the
// rotated pack (same tile layout) + FP32 step wstep[n * (K / kBlock) + b]. Load-time; host or one device thread.
// Column order of a paired (gate / up) weight image: rotated column n holds source row half * pair_rows + 16 (n / 32) +
// n % 16 with half = (n / 16) % 2, pair_rows = the rows of one half (so 16-column tiles alternate gate, up of the same
// outputs and a paired epilogue meets both in one lane).
STRIX_ROT_HD inline unsigned paired_column(unsigned n, unsigned pair_rows) {
    return ((n / 16U) % 2U) * pair_rows + 16U * (n / 32U) + n % 16U;
}
// requantise_codes writes the codes and returns the step (a device kernel stores it in its own layout).
// requantise_values is the rule for any FP32 source: value(i) = input b * kBlock + i of the source column that becomes
// rotated column n of `dst` (a source may map n to another stored row, e.g. an interleaved gate/up image).
// The code of one rotated weight value at its block step under `rule`: [-7, 7], or [-8, 7] for mse_s16.
STRIX_ROT_HD inline int weight_code(float value, float step, WeightRule rule) {
    return rule == WeightRule::mse_s16 ? integer_math::a4_code_f(value, step, -8) : integer_math::a4_code_f(value, step);
}
// The unsigned 16-level step of a block maximum: amax / 8 (1 for a zero or an underflowing block, as a4_step_f).
STRIX_ROT_HD inline float a4s16_step_f(float amax) {
    const float s = amax / 8.0f;
    return s > 0.0f ? s : 1.0f;
}
// Candidate k of a rule's clip search (mse_clip: k = c; mse_s16: k = 3 c + j, j = 0 v2's step, 1 +amax / 8, 2 -amax / 8).
inline constexpr unsigned weight_candidates(WeightRule rule) {
    return rule == WeightRule::mse_s16 ? 3U * integer_math::kA4ClipSteps : integer_math::kA4ClipSteps;
}
STRIX_ROT_HD inline float weight_candidate(float amax, unsigned k, WeightRule rule) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (rule != WeightRule::mse_s16) return integer_math::a4_step_f(amax * integer_math::a4_clip_ratio(k));
    const float clipped = amax * integer_math::a4_clip_ratio(k / 3U);
    const unsigned j = k % 3U;
    if (j == 0U) return integer_math::a4_step_f(clipped);
    const float s = a4s16_step_f(clipped);
    return j == 1U ? s : -s;
}
// One candidate's block error of weight_step, bit for bit: sum_k (y_k - s * weight_code(y_k, s))^2 in ascending k from
// 0, no contraction, Lo = weight_code_min of the rule. The codes use a4_codes_f's filtered division (one reciprocal per
// candidate, the per-value proof in integer_math.hpp): while every value passes the filter the clamped rint(y * 1 / s)
// is a4_code_f's code; the first block with a value that fails it (or a step outside the reciprocal-safe range) is
// summed again with a4_code_f, so the sum always uses a4_code_f's codes. A zero code may carry a sign here (rint of a
// small negative quotient): s * (+-0) is a zero, y - (a zero) is y for y != 0 and a zero for y = +-0, and either zero
// squares to +0, so the summed terms are the same bits. A NaN quotient fails the filter. Device form: one thread per
// (block, candidate) of a CTA's blocks (grouped_iu4a4_csr stream_steps_kernel), so no candidate waits on another.
template <int Lo>
STRIX_ROT_HD inline float candidate_error(const float* v, float s) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    static_assert(Lo == -7 || Lo == -8, "weight codes clamp at -7 (v1 / v2) or -8 (v3)");
    bool exact = integer_math::a4_reciprocal_safe(s);
    const float r = 1.0f / (exact ? s : 1.0f);
    float err = 0.0f;
    for (unsigned i = 0; i < kBlock; ++i) {
        const float y = v[i] * r;
        const float q = ::rintf(y);
        const float f = y - q;
        exact = exact && f < integer_math::kA4NearHalf && f > -integer_math::kA4NearHalf;  // NaN fails both tests
        const float code = ::fminf(::fmaxf(q, static_cast<float>(Lo)), 7.0f);
        const float d = v[i] - s * code;
        err += d * d;
    }
    if (exact) return err;
    err = 0.0f;
    for (unsigned i = 0; i < kBlock; ++i) {
        const float d = v[i] - s * static_cast<float>(integer_math::a4_code_f(v[i], s, Lo));
        err += d * d;
    }
    return err;
}
STRIX_ROT_HD inline float candidate_error(const float* v, float s, WeightRule rule) {
    return rule == WeightRule::mse_s16 ? candidate_error<-8>(v, s) : candidate_error<-7>(v, s);
}
// weight_step's choice among errors already summed (err[c] of candidate c, candidate_error): the first least error.
STRIX_ROT_HD inline float pick_step(float amax, const float* err, WeightRule rule) {
    float step = integer_math::a4_step_f(amax), best = 0.0f;
    if (rule == WeightRule::amax) return step;
    for (unsigned c = 0; c < weight_candidates(rule); ++c) {
        if (c == 0U || err[c] < best) {  // strict: the first (widest) candidate wins a tie; a NaN error never wins
            best = err[c];
            step = weight_candidate(amax, c, rule);
        }
    }
    return step;
}
STRIX_ROT_HD inline float scaled_candidate(float amax, unsigned c, WeightRule rule, int exponent) {
    float s = weight_candidate(amax, c, rule);
    // Score the step that can actually be stored, in the scaled block's units.
    if (exponent < 0) {
        s = ::scalbnf(::scalbnf(s, exponent), -exponent);
    } else if (exponent > 0) {
        const float limit = ::scalbnf(0x1.fffffep127f, -exponent);
        if (a4_tiles::fabs_(s) > limit) s = ::copysignf(limit, s);
    }
    return s;
}
// The step of one rotated block under `rule` (contract above): amax / 7, or the least-error clip candidate.
STRIX_ROT_HD inline float weight_step_scaled(const float (&v)[kBlock], WeightRule rule, int exponent) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    float amax = 0.0f;
    for (unsigned i = 0; i < kBlock; ++i) amax = a4_tiles::fabs_(v[i]) > amax ? a4_tiles::fabs_(v[i]) : amax;
    float step = integer_math::a4_step_f(amax);
    if (rule == WeightRule::amax) return step;
    float best = 0.0f;
    for (unsigned c = 0; c < weight_candidates(rule); ++c) {
        const float s = scaled_candidate(amax, c, rule, exponent);
        float err = 0.0f;
        for (unsigned i = 0; i < kBlock; ++i) {
            const float d = v[i] - s * static_cast<float>(weight_code(v[i], s, rule));
            err += d * d;
        }
        if (c == 0U || err < best) {  // strict: the first (widest) candidate wins a tie; a NaN error never wins
            best = err;
            step = s;
        }
    }
    return step;
}
STRIX_ROT_HD inline float weight_step(const float (&v)[kBlock], WeightRule rule) {
    return weight_step_scaled(v, rule, 0);
}
template <class Value>
STRIX_ROT_HD inline float requantise_values(const Value& value, unsigned b, unsigned n, unsigned outputs, std::uint8_t* dst,
                                            WeightRule rule = WeightRule::amax, int exponent = 0) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    float v[kBlock];
    for (unsigned i = 0; i < kBlock; ++i) v[i] = value(i);
    a4_tiles::fwht128(v);
    const float step = weight_step_scaled(v, rule, exponent);
    for (unsigned i = 0; i < kBlock; ++i) put_code(dst, b * kBlock + i, n, outputs, weight_code(v[i], step, rule));
    return exponent == 0 ? step : ::scalbnf(step, exponent);
}
#if defined(__HIPCC__)
// Explicit destination for a complete 16-lane group. Pointer destinations retain
// the scalar contract, including callers outside the dense launch.
struct WavePack {
    std::uint8_t* codes;
    static constexpr unsigned lanes = 16;
};

template <class Value>
__device__ inline float requantise_values(const Value& value, unsigned b, unsigned n, unsigned outputs, WavePack dst,
                                          WeightRule rule = WeightRule::amax, int exponent = 0) {
#pragma clang fp contract(off)
    constexpr unsigned lanes = WavePack::lanes;
    const unsigned lane = threadIdx.x % lanes;
    float v[8];
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) v[j] = value(lane * 8 + j);
    a4_tiles::Emu<32U, true>::fwht(v);
    float peak = 0.0f;
#pragma unroll
    for (float x : v) {
        const float mag = a4_tiles::fabs_(x);
        if (mag > peak) peak = mag;
    }
#pragma unroll
    for (int d = 1; d < 16; d *= 2) {
        const float other = __shfl_xor(peak, d, 16);
        if (other > peak) peak = other;
    }
    float step = integer_math::a4_step_f(peak);
    if (rule != WeightRule::amax) {
        // Parallelise candidates, never the ordered FP32 error sum. All lanes
        // participate in broadcasts even in the final partial candidate batch.
        const unsigned count = weight_candidates(rule);
        float best = 0.0f;
        for (unsigned base = 0; base < count; base += lanes) {
            const unsigned c = base + lane;
            const float s = scaled_candidate(peak, c < count ? c : 0U, rule, exponent);
            float err = 0.0f;
            for (int owner = 0; owner < 16; ++owner) {
#pragma unroll
                for (float x : v) {
                    const float y = __shfl(x, owner, 16);
                    const float delta = y - s * static_cast<float>(weight_code(y, s, rule));
                    err += delta * delta;
                }
            }
            for (unsigned j = 0; j < lanes && base + j < count; ++j) {
                const float score = __shfl(err, static_cast<int>(j), 16);
                const float candidate = __shfl(s, static_cast<int>(j), 16);
                if (base + j == 0 || score < best) {
                    best = score;
                    step = candidate;
                }
            }
        }
    }
    auto* out = dst.codes + pack_byte(b * kBlock + lane * 8, n, outputs);
#pragma unroll
    for (unsigned j = 0; j < 8; j += 2) {
        const unsigned lo = static_cast<unsigned>(weight_code(v[j], step, rule)) & 15U;
        const unsigned hi = static_cast<unsigned>(weight_code(v[j + 1], step, rule)) & 15U;
        out[j / 2] = static_cast<std::uint8_t>(lo | (hi << 4));
    }
    return exponent == 0 ? step : ::scalbnf(step, exponent);
}
#endif
// src points at one BF16 block, b and n address its destination. Bypass the lossy g64 image.
// For v3 only, move extreme blocks by an exact power of two before the butterfly and error
// sum. Restore the exponent on the winning step, saturating if even the step exceeds FP32.
STRIX_ROT_HD inline float requantise_bf16(const std::uint16_t* src, unsigned b, unsigned n, unsigned outputs,
                                         auto dst, WeightRule rule = WeightRule::amax) {
    const auto value = [src](unsigned i) { return onfly::bf16_bits_to_f32(src[i]); };
    if (rule != WeightRule::mse_s16) return requantise_values(value, b, n, outputs, dst, rule);

    unsigned peak = 0;
    for (unsigned i = 0; i < kBlock; ++i) {
        const unsigned mag = src[i] & 0x7fffU;
        if (mag > peak) peak = mag;
    }
    // Keep zero (unit step), ordinary blocks and the existing nonfinite policy unchanged.
    const int exponent = static_cast<int>(peak >> 7U) - 127;
    if (peak == 0U || exponent == 128 || (exponent >= -48 && exponent <= 48))
        return requantise_values(value, b, n, outputs, dst, rule);

    const auto scaled = [&](unsigned i) { return ::scalbnf(value(i), -exponent); };
    return requantise_values(scaled, b, n, outputs, dst, rule, exponent);
}
STRIX_ROT_HD inline float row_major_g64_value(const std::uint8_t* codes, const std::uint16_t* scales,
                                               std::size_t k) {
    const unsigned v = (codes[k / 2U] >> (4U * (k & 1U))) & 15U;
    const int q = v < 8U ? int(v) : int(v) - 16;
    return static_cast<float>(q) * onfly::f16_bits_to_f32(scales[k / 64U]);
}
STRIX_ROT_HD inline float requantise_row_major_g64(const std::uint8_t* codes, const std::uint16_t* scales, unsigned in,
                                                  unsigned outputs, unsigned col, unsigned b, auto dst) {
    const auto value = [&](unsigned i) {
        return row_major_g64_value(codes, scales, std::size_t(col) * in + b * kBlock + i);
    };
    return requantise_values(value, b, col, outputs, dst);
}
STRIX_ROT_HD inline float requantise_codes(const std::uint8_t* src, const std::uint16_t* src_scales, unsigned in, unsigned outputs,
                                          unsigned n, unsigned b, auto dst, WeightRule rule = WeightRule::amax) {
    const auto value = [&](unsigned i) {
        const unsigned k = b * kBlock + i;
        const float s = onfly::f16_bits_to_f32(src_scales[std::size_t(n) * (in / 64U) + k / 64U]);
        return static_cast<float>(pack_code(src, k, n, outputs)) * s;
    };
    return requantise_values(value, b, n, outputs, dst, rule);
}
STRIX_ROT_HD inline void requantise_block(const std::uint8_t* src, const std::uint16_t* src_scales, unsigned in, unsigned outputs,
                                         unsigned n, unsigned b, std::uint8_t* dst, float* wstep,
                                         WeightRule rule = WeightRule::amax) {
    wstep[std::size_t(n) * (in / kBlock) + b] = requantise_codes(src, src_scales, in, outputs, n, b, dst, rule);
}

// The bit-defined dot of one output (row codes/u/base, rotated column n of the requantised pack).
template <unsigned GroupA = kGroupA>
STRIX_ROT_HD inline float dot(const std::int8_t* acodes, const std::uint8_t* u, float base, const std::uint8_t* wpack,
                             const float* wstep, unsigned in, unsigned outputs, unsigned n) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    static_assert(GroupA == 32U || GroupA == 64U, "GroupA must be 32 or 64");
    constexpr unsigned kGroups = kBlock / GroupA;
    std::int32_t c = 0;
    float acc = 0.0f;
    for (unsigned b = 0; b < in / kBlock; ++b) {
        const BlockCoefT<GroupA> bc = block_coef<GroupA>(u + b * kGroups);
        std::int32_t t = bc.lead * c;
        for (unsigned g = 0; g < kGroups; ++g) {
            for (unsigned i = 0; i < GroupA; ++i) {
                const unsigned k = b * kBlock + g * GroupA + i;
                c += int(acodes[k]) * pack_code(wpack, k, n, outputs);
            }
            t += bc.e[g] * c;
        }
        acc = ::fmaf(static_cast<float>(t), wstep[std::size_t(n) * (in / kBlock) + b], acc);
    }
    return acc * base;
}
}  // namespace strix::core::iu4a4_rot
#undef STRIX_ROT_HD
