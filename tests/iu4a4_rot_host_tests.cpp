// Host-only: contract dense-iu4a4-rot-v1 (src/core/iu4a4_rot.hpp).
//  1. activation rule: codes in [-7, 7], u in [1, 255], the row's largest group has u = 255, |y - code * step| <=
//     step / 2, a zero row gives base 0 and codes 0, a NaN / Inf row gives a non-finite base (the output propagates it);
//  2. Abel form: lead * C_before + sum e_g * C_after == sum u_g * P_g exactly (int64 check), on random and worst-case
//     codes, and the bounds the kernel relies on hold (|C| < 2^23, |t| < 2^24);
//  3. the bit-defined dot == an independent FP64 evaluation of sum_b wstep_b * t_b * base within 1e-6 relative;
//  4. rotation: W R . R x == W . x in FP64 before quantisation (R = fwht128, symmetric orthogonal), and the requantised
//     pack round-trips: |W R - code * step| <= step / 2 per element;
//  5. quality of the integer-relative scales against the FP32 per-group rule of a4_tiles (same rotation, same groups):
//     squared error ratio <= 1.03 on Gaussian rows with outlier channels (printed);
//  6. weight rule trait: the explicit amax rule is the default image bit for bit (v1), mse_clip (v2) picks a clip
//     candidate never above v1's step with a per-block error never above v1's, lowers the error on the test pack
//     (printed), is deterministic, and keeps v1's step on zero and NaN blocks;
//  7. the 16-level rule mse_s16 (v3): the step is one of its candidates, codes are weight_code in [-8, 7] (level -8 and
//     both step signs occur), per-block error never above v2's, lower total error on the test pack (printed), the dot
//     over a v3 image matches FP64, the integer bounds hold with weight code -8, zero / NaN blocks keep v1's step.
#include "core/iu4a4_rot.hpp"
#include "core/iu4a4_dense_types.hpp"
#include <limits>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string_view>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* why) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", why);
        ++failures;
    }
}
namespace rot = strix::core::iu4a4_rot;
namespace im = strix::core::integer_math;
namespace a4 = strix::core::a4_tiles;

std::vector<float> gaussian_row(std::mt19937& g, unsigned in, bool outliers) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> r(in);
    for (unsigned k = 0; k < in; ++k) r[k] = nd(g);
    if (outliers)
        for (unsigned k = 7; k < in; k += 211U) r[k] *= 40.0f;  // a few heavy channels, as in LLM activations
    return r;
}
std::uint16_t f16_bits(float v) { return strix::core::onfly::f32_to_f16_bits(v); }

void check_row_major_g64() {
    constexpr unsigned in = 256, outputs = 32, blocks = in / rot::kBlock;
    std::mt19937 gen(6404U);
    std::vector<std::uint8_t> rows(outputs * in / 2), tiled(rows.size());
    std::vector<std::uint16_t> scales(outputs * in / 64);
    for (unsigned i = 0; i < scales.size(); ++i) scales[i] = f16_bits(float(i + 1U) / 4096.0f);
    for (unsigned n = 0; n < outputs; ++n)
        for (unsigned k = 0; k < in; ++k) {
            const int q = int(gen() % 16U) - 8;
            rows[n * (in / 2) + k / 2] |= std::uint8_t((unsigned(q) & 15U) << (4U * (k % 2U)));
            rot::put_code(tiled.data(), k, n, outputs, q);
        }
    std::vector<std::uint8_t> got(rows.size()), ref(rows.size());
    float steps[outputs * blocks], oracle[outputs * blocks];
    for (unsigned n = 0; n < outputs; ++n)
        for (unsigned b = 0; b < blocks; ++b) {
            steps[n * blocks + b] = rot::requantise_row_major_g64(rows.data(), scales.data(), in, outputs, n, b, got.data());
            rot::requantise_block(tiled.data(), scales.data(), in, outputs, n, b, ref.data(), oracle);
        }
    check(got == ref, "row-major G64: rotated tiled codes");
    check(std::memcmp(steps, oracle, sizeof steps) == 0, "row-major G64: FP32 step bits");
    for (unsigned m = 0; m < 5; ++m) {
        auto x = gaussian_row(gen, in, m == 0);
        std::int8_t a[in];
        std::uint8_t u[in / rot::kGroupA];
        const float base = rot::quantise_row(x.data(), in, a, u);
        for (unsigned n = 0; n < outputs; ++n) {
            const float y = rot::dot(a, u, base, got.data(), steps, in, outputs, n);
            const float expected = rot::dot(a, u, base, ref.data(), oracle, in, outputs, n);
            check(std::memcmp(&y, &expected, sizeof y) == 0, "row-major G64: GEMM output bits");
        }
    }
}
// Replay the CTA block traversal against the scalar row oracle, including
// the unused second half-wave of odd block counts.
void check_cta_bounds() {
    namespace plan = strix::core::iu4a4_dense::detail;
    std::mt19937 rng(133);
    for (unsigned waves : {1U, 8U}) {
        const unsigned edge = waves * 16U;
        for (unsigned blocks : {1U, 3U, 6U, 12U, 3U * waves, 4U * waves - 1U, 4U * waves, 4U * waves + 1U,
                                edge - 1U, edge, edge + 1U, waves * 24U}) {
            const unsigned n = blocks * rot::kBlock;
            const unsigned steps = plan::quantise_steps(n, waves);
            check(steps == (waves == 8U && blocks <= 32U ? 2U : blocks <= edge ? 8U : 12U), "CTA step selection");
            for (unsigned mode = 0; mode < 4U; ++mode) {
                auto x = gaussian_row(rng, n, true);
                if (mode == 1U) x.assign(n, 0.0f);
                if (mode == 2U) x.back() = -std::numeric_limits<float>::max() / 128.0f;
                if (mode == 3U) {
                    x.back() = std::numeric_limits<float>::infinity();
                    x[0] = std::nanf("");
                }
                std::vector<std::int8_t> codes(n), ref(n);
                std::vector<std::uint8_t> scales(n / rot::kGroupA), expected(scales.size());
                auto y = x;
                const float base = rot::quantise_row(x.data(), n, ref.data(), expected.data());
                std::vector<unsigned> visits(blocks);
                float peak = 0.0f, bad = 0.0f;
                unsigned first = n;
                for (unsigned w = 0; w < waves; ++w)
                    for (unsigned q = 0; q < steps; ++q)
                        for (unsigned h = 0; h < 2U; ++h) {
                            const unsigned b = 2U * (w + waves * q) + h;
                            if (b >= blocks) continue;
                            ++visits[b];
                            const unsigned start = b * rot::kBlock;
                            a4::fwht128(y.data() + start);
                            for (unsigned i = start; i < start + rot::kBlock; ++i) {
                                if (std::isfinite(y[i])) peak = std::fmax(peak, std::fabs(y[i]));
                                else if (i < first) first = i, bad = y[i];
                            }
                        }
                for (unsigned count : visits) check(count == 1U, "CTA block covered once");
                const float actual = first == n ? peak / (7.0f * rot::kUMax) : bad;
                check(std::memcmp(&actual, &base, sizeof(base)) == 0, "CTA base bits");
                const bool coded = first == n && actual > 0.0f;
                for (unsigned g = 0; g < scales.size(); ++g) {
                    const unsigned start = g * rot::kGroupA;
                    float m = 0.0f;
                    for (unsigned j = 0; j < rot::kGroupA; ++j) m = std::fmax(m, std::fabs(y[start + j]));
                    const float u = coded && m > 0.0f ? std::ceil(m / (7.0f * actual)) : 1.0f;
                    scales[g] = static_cast<std::uint8_t>(std::fmin(255.0f, std::fmax(1.0f, u)));
                    for (unsigned j = 0; j < rot::kGroupA; ++j)
                        codes[start + j] = coded ? static_cast<std::int8_t>(im::a4_code_f(y[start + j], actual * scales[g])) : 0;
                }
                check(scales == expected && codes == ref, "CTA scale and code bytes");
            }
        }
    }
}
}  // namespace

int main() {
    check_cta_bounds();
    check_row_major_g64();
    constexpr unsigned in = 1024, outputs = 32;
    std::mt19937 gen(12345U);
    {  // 1
        std::vector<float> y = gaussian_row(gen, in, true);
        std::vector<std::int8_t> codes(in);
        std::vector<std::uint8_t> u(in / rot::kGroupA);
        std::vector<float> rotated = y;
        for (unsigned b = 0; b < in; b += rot::kBlock) a4::fwht128(rotated.data() + b);
        const float base = rot::quantise_row(y.data(), in, codes.data(), u.data());
        bool codes_ok = true, u_ok = true, bound_ok = true, same_rotation = true;
        int umax = 0;
        for (unsigned k = 0; k < in; ++k) {
            codes_ok = codes_ok && codes[k] >= -7 && codes[k] <= 7;
            same_rotation = same_rotation && rotated[k] == y[k];
            const float step = base * static_cast<float>(u[k / rot::kGroupA]);
            bound_ok = bound_ok && std::fabs(y[k] - static_cast<float>(codes[k]) * step) <= step * 0.5f * (1.0f + 1e-6f);
        }
        for (const std::uint8_t v : u) {
            u_ok = u_ok && v >= 1U;
            umax = v > umax ? v : umax;
        }
        check(codes_ok, "1: codes in [-7, 7]");
        check(u_ok && umax == rot::kUMax, "1: u in [1, 255] and the largest group has u = 255");
        check(bound_ok, "1: |y - code * step| <= step / 2");
        check(same_rotation, "1: the row is rotated in place by fwht128 per block");
        std::vector<float> z(in, 0.0f);
        const float bz = rot::quantise_row(z.data(), in, codes.data(), u.data());
        bool zero_ok = bz == 0.0f;
        for (unsigned k = 0; k < in; ++k) zero_ok = zero_ok && codes[k] == 0;
        check(zero_ok, "1: a zero row gives base 0 and codes 0");
        std::vector<float> bad = gaussian_row(gen, in, false);
        bad[300] = std::nanf("");
        const float bn = rot::quantise_row(bad.data(), in, codes.data(), u.data());
        check(!(std::fabs(bn) <= 3.4e38f), "1: a NaN row gives a non-finite base");
    }
    {  // 2
        for (int trial = 0; trial < 2000; ++trial) {
            std::uniform_int_distribution<int> cd(-7, 7), ud(1, rot::kUMax);
            const bool worst = trial < 2;
            std::uint8_t u[rot::kGroupsPerBlock];
            std::int64_t p[rot::kGroupsPerBlock], want = 0;
            for (unsigned g = 0; g < rot::kGroupsPerBlock; ++g) {
                u[g] = static_cast<std::uint8_t>(worst ? rot::kUMax : ud(gen));
                p[g] = 0;
                for (unsigned i = 0; i < rot::kGroupA; ++i) {
                    const int a = worst ? 7 : cd(gen), w = worst ? (trial == 0 ? 7 : -7) : cd(gen);
                    p[g] += a * w;
                }
                want += std::int64_t{u[g]} * p[g];
            }
            const std::int32_t c0 = worst ? static_cast<std::int32_t>((rot::kMaxInputs - rot::kBlock) * 49U) * (trial == 0 ? 1 : -1)
                                          : std::uniform_int_distribution<std::int32_t>(-4000000, 4000000)(gen);
            const rot::BlockCoef bc = rot::block_coef(u);
            std::int64_t c = c0, t = std::int64_t{bc.lead} * c;
            bool fits = true;
            for (unsigned g = 0; g < rot::kGroupsPerBlock; ++g) {
                c += p[g];
                fits = fits && (c < 0 ? -c : c) < (std::int64_t{1} << 23);
                t += std::int64_t{bc.e[g]} * c;
            }
            check(t == want, "2: Abel form == sum u_g P_g");
            check(fits && (t < 0 ? -t : t) < (std::int64_t{1} << 24), "2: |C| < 2^23 and |t| < 2^24");
            if (t != want) break;
        }
    }
    // A pack (IU4 g64, the shared layout) for 3 and 4: random codes, FP16 scales.
    std::vector<std::uint8_t> pack(std::size_t(in) * outputs / 2U, 0U);
    std::vector<std::uint16_t> scales(std::size_t(outputs) * (in / 64U));
    std::vector<double> wdeq(std::size_t(outputs) * in);
    {
        std::uniform_int_distribution<int> cd(-8, 7);
        std::uniform_real_distribution<float> sd(0.002f, 0.03f);
        for (auto& s : scales) s = f16_bits(sd(gen));
        for (unsigned n = 0; n < outputs; ++n)
            for (unsigned k = 0; k < in; ++k) {
                const int q = cd(gen);
                rot::put_code(pack.data(), k, n, outputs, q);
                wdeq[std::size_t(n) * in + k] = double(q) * double(strix::core::onfly::f16_bits_to_f32(scales[std::size_t(n) * (in / 64U) + k / 64U]));
            }
        bool rt = true;
        for (unsigned n = 0; n < outputs && rt; ++n)
            for (unsigned k = 0; k < in; ++k) rt = rt && double(rot::pack_code(pack.data(), k, n, outputs)) *
                                                             double(strix::core::onfly::f16_bits_to_f32(scales[std::size_t(n) * (in / 64U) + k / 64U])) ==
                                                         wdeq[std::size_t(n) * in + k];
        check(rt, "pack: put_code / pack_code round trip");
    }
    std::vector<std::uint8_t> rpack(pack.size(), 0U);
    std::vector<float> wstep(std::size_t(outputs) * (in / rot::kBlock));
    for (unsigned n = 0; n < outputs; ++n)
        for (unsigned b = 0; b < in / rot::kBlock; ++b) rot::requantise_block(pack.data(), scales.data(), in, outputs, n, b, rpack.data(), wstep.data());
    {  // 4
        bool rq = true;
        double worst_rel = 0.0;
        const std::vector<float> x = gaussian_row(gen, in, true);
        for (unsigned n = 0; n < outputs; ++n) {
            std::vector<float> wr(in), xr(x);
            for (unsigned k = 0; k < in; ++k) wr[k] = static_cast<float>(wdeq[std::size_t(n) * in + k]);
            double plain = 0.0, rotated = 0.0, mag = 0.0;
            for (unsigned k = 0; k < in; ++k) plain += wdeq[std::size_t(n) * in + k] * double(x[k]), mag += std::fabs(wdeq[std::size_t(n) * in + k] * double(x[k]));
            for (unsigned b = 0; b < in; b += rot::kBlock) a4::fwht128(wr.data() + b), a4::fwht128(xr.data() + b);
            for (unsigned k = 0; k < in; ++k) {
                rotated += double(wr[k]) * double(xr[k]);
                const float step = wstep[std::size_t(n) * (in / rot::kBlock) + k / rot::kBlock];
                rq = rq && std::fabs(wr[k] - static_cast<float>(rot::pack_code(rpack.data(), k, n, outputs)) * step) <= step * 0.5f * (1.0f + 1e-6f);
            }
            worst_rel = std::fmax(worst_rel, std::fabs(plain - rotated) / mag);
        }
        check(worst_rel < 1e-5, "4: W R . R x == W . x before quantisation");
        check(rq, "4: requantised pack |W R - code * step| <= step / 2");
    }
    {  // 3
        bool ok = true;
        for (int r = 0; r < 8; ++r) {
            std::vector<float> y = gaussian_row(gen, in, r % 2 == 1);
            std::vector<std::int8_t> codes(in);
            std::vector<std::uint8_t> u(in / rot::kGroupA);
            const float base = rot::quantise_row(y.data(), in, codes.data(), u.data());
            for (unsigned n = 0; n < outputs; ++n) {
                const float got = rot::dot(codes.data(), u.data(), base, rpack.data(), wstep.data(), in, outputs, n);
                double want = 0.0, mag = 0.0;
                for (unsigned b = 0; b < in / rot::kBlock; ++b) {
                    std::int64_t t = 0;
                    for (unsigned g = 0; g < rot::kGroupsPerBlock; ++g) {
                        std::int64_t p = 0;
                        for (unsigned i = 0; i < rot::kGroupA; ++i) {
                            const unsigned k = b * rot::kBlock + g * rot::kGroupA + i;
                            p += codes[k] * rot::pack_code(rpack.data(), k, n, outputs);
                        }
                        t += std::int64_t{u[b * rot::kGroupsPerBlock + g]} * p;
                    }
                    const double term = double(t) * double(wstep[std::size_t(n) * (in / rot::kBlock) + b]);
                    want += term, mag += std::fabs(term);
                }
                want *= double(base), mag *= double(base);
                ok = ok && std::fabs(double(got) - want) <= 1e-6 * mag + 1e-30;
            }
        }
        check(ok, "3: bit-defined dot == FP64 sum_b wstep_b t_b base");
    }
    {  // 5
        double e_rel = 0.0, e_flt = 0.0;
        for (int r = 0; r < 64; ++r) {
            const std::vector<float> x = gaussian_row(gen, in, r % 2 == 0);
            std::vector<float> y = x, f = x;
            std::vector<std::int8_t> codes(in);
            std::vector<std::uint8_t> u(in / rot::kGroupA);
            const float base = rot::quantise_row(y.data(), in, codes.data(), u.data());  // y = rotated
            for (unsigned b = 0; b < in; b += rot::kBlock) a4::fwht128(f.data() + b);
            for (unsigned k = 0; k < in; ++k) {
                const double qi = double(codes[k]) * double(base * static_cast<float>(u[k / rot::kGroupA]));
                e_rel += (qi - double(y[k])) * (qi - double(y[k]));
            }
            for (unsigned g = 0; g < in; g += rot::kGroupA) {
                std::vector<float> grp(f.begin() + g, f.begin() + g + rot::kGroupA);
                a4::dequant_group(grp.data(), rot::kGroupA);
                for (unsigned i = 0; i < rot::kGroupA; ++i) e_flt += (double(grp[i]) - double(f[g + i])) * (double(grp[i]) - double(f[g + i]));
            }
        }
        const double ratio = e_rel / e_flt;
        std::printf("integer-relative / FP32 group scale squared error ratio %.4f\n", ratio);
        check(ratio <= 1.03, "5: integer-relative scales cost <= 3 % squared error");
    }
    {  // 6
        constexpr unsigned blocks = in / rot::kBlock;
        std::vector<std::uint8_t> rpack1(pack.size(), 0U), rpack2(pack.size(), 0U), rpack2b(pack.size(), 0U);
        std::vector<float> wstep1(wstep.size()), wstep2(wstep.size()), wstep2b(wstep.size());
        for (unsigned n = 0; n < outputs; ++n)
            for (unsigned b = 0; b < blocks; ++b) {
                rot::requantise_block(pack.data(), scales.data(), in, outputs, n, b, rpack1.data(), wstep1.data(), rot::WeightRule::amax);
                rot::requantise_block(pack.data(), scales.data(), in, outputs, n, b, rpack2.data(), wstep2.data(), rot::WeightRule::mse_clip);
                rot::requantise_block(pack.data(), scales.data(), in, outputs, n, b, rpack2b.data(), wstep2b.data(), rot::WeightRule::mse_clip);
            }
        check(rpack1 == rpack && wstep1 == wstep, "6: explicit amax rule == the default image (v1 unchanged)");
        check(rpack2 == rpack2b && wstep2 == wstep2b, "6: mse_clip image is deterministic");
        bool candidate = true, no_worse = true, clipped = false;
        double e1 = 0.0, e2 = 0.0;
        for (unsigned n = 0; n < outputs; ++n) {
            std::vector<float> wr(in);
            for (unsigned k = 0; k < in; ++k) wr[k] = static_cast<float>(wdeq[std::size_t(n) * in + k]);
            for (unsigned b = 0; b < in; b += rot::kBlock) a4::fwht128(wr.data() + b);
            for (unsigned b = 0; b < blocks; ++b) {
                const float s1 = wstep1[std::size_t(n) * blocks + b], s2 = wstep2[std::size_t(n) * blocks + b];
                float amax = 0.0f;
                for (unsigned i = 0; i < rot::kBlock; ++i) amax = std::fmax(amax, std::fabs(wr[b * rot::kBlock + i]));
                bool listed = false;
                for (unsigned c = 0; c < im::kA4ClipSteps; ++c) listed = listed || s2 == im::a4_step_f(amax * im::a4_clip_ratio(c));
                candidate = candidate && listed && s2 <= s1;
                clipped = clipped || s2 < s1;
                double b1 = 0.0, b2 = 0.0;
                for (unsigned i = 0; i < rot::kBlock; ++i) {
                    const unsigned k = b * rot::kBlock + i;
                    const double d1 = double(wr[k]) - double(rot::pack_code(rpack1.data(), k, n, outputs)) * double(s1);
                    const double d2 = double(wr[k]) - double(rot::pack_code(rpack2.data(), k, n, outputs)) * double(s2);
                    b1 += d1 * d1;
                    b2 += d2 * d2;
                }
                no_worse = no_worse && b2 <= b1 * (1.0 + 1e-5);
                e1 += b1;
                e2 += b2;
            }
        }
        const double gain = e2 / e1;
        std::printf("weight rule mse_clip / amax squared error %.4f\n", gain);
        check(candidate, "6: the v2 step is one of the clip candidates and never above v1's");
        check(no_worse, "6: per block, v2 error <= v1 error");
        check(clipped && gain < 0.95, "6: v2 clips Gaussian blocks and lowers the error");
        float zero[rot::kBlock] = {}, nan_block[rot::kBlock];
        for (unsigned i = 0; i < rot::kBlock; ++i) nan_block[i] = float(i % 7U) - 3.0f;
        nan_block[5] = std::nanf("");
        check(rot::weight_step(zero, rot::WeightRule::mse_clip) == 1.0f && rot::weight_step(zero, rot::WeightRule::amax) == 1.0f,
              "6: a zero block keeps step 1 under both rules");
        check(rot::weight_step(nan_block, rot::WeightRule::mse_clip) == rot::weight_step(nan_block, rot::WeightRule::amax),
              "6: a NaN block keeps the v1 step");
        check(std::string_view(rot::identity(rot::WeightRule::amax)) == rot::kIdentity &&
                  std::string_view(rot::identity(rot::WeightRule::mse_clip)) == "dense-iu4a4-rot-v2",
              "6: contract ids v1 / v2");
    }
    {  // 7: the 16-level rule (v3)
        constexpr unsigned blocks = in / rot::kBlock;
        std::vector<std::uint8_t> rpack2(pack.size(), 0U), rpack3(pack.size(), 0U), rpack3b(pack.size(), 0U);
        std::vector<float> wstep2(wstep.size()), wstep3(wstep.size()), wstep3b(wstep.size());
        for (unsigned n = 0; n < outputs; ++n)
            for (unsigned b = 0; b < blocks; ++b) {
                rot::requantise_block(pack.data(), scales.data(), in, outputs, n, b, rpack2.data(), wstep2.data(), rot::WeightRule::mse_clip);
                rot::requantise_block(pack.data(), scales.data(), in, outputs, n, b, rpack3.data(), wstep3.data(), rot::WeightRule::mse_s16);
                rot::requantise_block(pack.data(), scales.data(), in, outputs, n, b, rpack3b.data(), wstep3b.data(), rot::WeightRule::mse_s16);
            }
        check(rpack3 == rpack3b && wstep3 == wstep3b, "7: mse_s16 image is deterministic");
        bool candidate = true, no_worse = true, codes_ok = true, bound_ok = true, low_used = false, negative = false;
        double e2 = 0.0, e3 = 0.0;
        for (unsigned n = 0; n < outputs; ++n) {
            std::vector<float> wr(in);
            for (unsigned k = 0; k < in; ++k) wr[k] = static_cast<float>(wdeq[std::size_t(n) * in + k]);
            for (unsigned b = 0; b < in; b += rot::kBlock) a4::fwht128(wr.data() + b);
            for (unsigned b = 0; b < blocks; ++b) {
                const float s2 = wstep2[std::size_t(n) * blocks + b], s3 = wstep3[std::size_t(n) * blocks + b];
                float amax = 0.0f;
                for (unsigned i = 0; i < rot::kBlock; ++i) amax = std::fmax(amax, std::fabs(wr[b * rot::kBlock + i]));
                bool listed = false;
                for (unsigned c = 0; c < rot::weight_candidates(rot::WeightRule::mse_s16); ++c)
                    listed = listed || s3 == rot::weight_candidate(amax, c, rot::WeightRule::mse_s16);
                candidate = candidate && listed;
                negative = negative || s3 < 0.0f;
                double b2 = 0.0, b3 = 0.0;
                for (unsigned i = 0; i < rot::kBlock; ++i) {
                    const unsigned k = b * rot::kBlock + i;
                    const int q3 = rot::pack_code(rpack3.data(), k, n, outputs);
                    codes_ok = codes_ok && q3 >= -8 && q3 <= 7 && q3 == rot::weight_code(wr[k], s3, rot::WeightRule::mse_s16);
                    low_used = low_used || q3 == -8;
                    const double d2 = double(wr[k]) - double(rot::pack_code(rpack2.data(), k, n, outputs)) * double(s2);
                    const double d3 = double(wr[k]) - double(q3) * double(s3);
                    b2 += d2 * d2;
                    b3 += d3 * d3;
                }
                no_worse = no_worse && b3 <= b2 * (1.0 + 1e-5);
                e2 += b2;
                e3 += b3;
            }
        }
        const double gain = e3 / e2;
        std::printf("weight rule mse_s16 / mse_clip squared error %.4f\n", gain);
        check(candidate, "7: the v3 step is one of its candidates (v2's step, +amax / 8 or -amax / 8 per clip ratio)");
        check(codes_ok, "7: v3 codes are weight_code of the rotated value, in [-8, 7]");
        check(low_used && negative, "7: v3 uses level -8 and both step signs");
        check(no_worse, "7: per block, v3 error <= v2 error");
        check(gain < 0.92, "7: v3 lowers the Gaussian block error by more than 8 %");
        // The dot of a v3 image: negative steps and -8 codes through the bit-defined product (and its bounds).
        for (int r = 0; r < 4; ++r) {
            std::vector<float> y = gaussian_row(gen, in, r % 2 == 1);
            std::vector<std::int8_t> codes(in);
            std::vector<std::uint8_t> u(in / rot::kGroupA);
            const float base = rot::quantise_row(y.data(), in, codes.data(), u.data());
            for (unsigned n = 0; n < outputs; ++n) {
                const float got = rot::dot(codes.data(), u.data(), base, rpack3.data(), wstep3.data(), in, outputs, n);
                double want = 0.0, mag = 0.0;
                for (unsigned k = 0; k < in; ++k) {
                    const double term = double(codes[k]) * double(base * static_cast<float>(u[k / rot::kGroupA])) *
                                        double(rot::pack_code(rpack3.data(), k, n, outputs)) * double(wstep3[std::size_t(n) * blocks + k / rot::kBlock]);
                    want += term, mag += std::fabs(term);
                }
                bound_ok = bound_ok && std::fabs(double(got) - want) <= 1e-5 * mag + 1e-30;
            }
        }
        check(bound_ok, "7: dot over a v3 image == FP64 sum of code * step products");
        {  // worst-case integer bounds with weight codes -8 (|code product| 56)
            std::uint8_t ub[rot::kGroupsPerBlock];
            for (auto& v : ub) v = static_cast<std::uint8_t>(rot::kUMax);
            const rot::BlockCoef bc = rot::block_coef(ub);
            std::int64_t c = -static_cast<std::int64_t>(rot::kMaxInputs - rot::kBlock) * 56, t = std::int64_t{bc.lead} * c;
            bool fits = true;
            for (unsigned g = 0; g < rot::kGroupsPerBlock; ++g) {
                c += std::int64_t{7} * -8 * static_cast<std::int64_t>(rot::kGroupA);  // a = 7, w = -8 on every input
                fits = fits && (c < 0 ? -c : c) < (std::int64_t{1} << 23);
                t += std::int64_t{bc.e[g]} * c;
            }
            check(fits && (t < 0 ? -t : t) < (std::int64_t{1} << 24), "7: |C| < 2^23 and |t| < 2^24 with weight code -8");
        }
        float zero[rot::kBlock] = {}, nan_block[rot::kBlock];
        for (unsigned i = 0; i < rot::kBlock; ++i) nan_block[i] = float(i % 7U) - 3.0f;
        nan_block[5] = std::nanf("");
        check(rot::weight_step(zero, rot::WeightRule::mse_s16) == 1.0f, "7: a zero block keeps step 1");
        check(rot::weight_step(nan_block, rot::WeightRule::mse_s16) == rot::weight_step(nan_block, rot::WeightRule::amax),
              "7: a NaN block keeps the v1 step");
        check(std::string_view(rot::identity(rot::WeightRule::mse_s16)) == "dense-iu4a4-rot-v3" &&
                  rot::weight_code_min(rot::WeightRule::mse_s16) == -8 && rot::weight_code_min(rot::WeightRule::mse_clip) == -7 &&
                  rot::weight_code_min(rot::WeightRule::amax) == -7,
              "7: contract id v3 and the code ranges");
    }
    if (failures == 0) std::printf("iu4a4_rot host tests PASS (%s)\n", rot::kIdentity);
    return failures == 0 ? 0 : 1;
}
