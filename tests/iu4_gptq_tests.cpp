// Host tests: core/iu4_gptq.hpp (error-compensated IU4 g64 copies), core/iu4r.hpp (rotated IU4 contract) and
// core/null_ulp.hpp (one-ulp sensitivity null).
#include "core/iu4_gptq.hpp"
#include "core/iu4r.hpp"
#include "core/null_ulp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

// A random Q8_0 tensor (n rows of k) and its dequantised FP32 values.
std::vector<std::uint8_t> random_q8(std::size_t n, std::size_t k, std::mt19937& rng, std::vector<float>& w) {
    namespace of = strix::core::onfly;
    std::normal_distribution<float> nd(0.0F, 0.02F);
    std::vector<std::uint8_t> q8(n * of::q8_row_bytes(k));
    std::vector<float> row(32);
    for (std::size_t c = 0; c < n; ++c)
        for (std::size_t b = 0; b < k / 32U; ++b) {
            for (auto& v : row) v = nd(rng) * (b % 7U == 3U ? 6.0F : 1.0F);
            of::quantise_q8_0_block(row.data(), q8.data() + c * of::q8_row_bytes(k) + b * 34U);
        }
    w.assign(n * k, 0.0F);
    for (std::size_t c = 0; c < n; ++c)
        for (std::size_t g = 0; g < k / 64U; ++g) of::dequant_q8_group(q8.data() + c * of::q8_row_bytes(k), static_cast<unsigned>(g), w.data() + c * k + g * 64U);
    return q8;
}

void gptq_tests() {
    namespace co = strix::core;
    std::mt19937 rng(7);
    const std::size_t n = 70, k = 192;  // n not a multiple of 64: pad columns stay zero
    std::vector<float> w;
    const auto q8 = random_q8(n, k, rng, w);
    const auto ref = co::onfly::convert_q8_0_host(q8.data(), n, k, co::iu4_scale_rule_mse);
    // RTN path (no factor) == the load-time converter's host reference, byte for byte.
    const auto rtn = co::gptq::quantise(w.data(), n, k, {}, {}, co::iu4_scale_rule_mse, nullptr, 3U);
    check(rtn.packed == ref.packed && rtn.scales == ref.scales, "rtn == convert_q8_0_host");
    // Diagonal Hessian: no error moves, so the compensated copy is the RTN copy (and one dead input is zeroed).
    std::vector<double> h(k * k, 0.0);
    for (std::size_t i = 0; i < k; ++i) h[i * k + i] = 1.0 + static_cast<double>(i % 5U);
    std::vector<std::uint8_t> dead;
    const auto u = co::gptq::inverse_factor(h, k, 0.01, dead);
    const auto diag = co::gptq::quantise(w.data(), n, k, u, dead, co::iu4_scale_rule_mse, nullptr, 2U);
    check(diag.packed == ref.packed && diag.scales == ref.scales, "diagonal Hessian == convert_q8_0_host");
    h[5 * k + 5] = 0.0;
    (void)co::gptq::inverse_factor(h, k, 0.01, dead);
    check(dead[5] == 1U && dead[4] == 0U, "dead input detected");
    // Correlated inputs (rank-8 structure + noise): the compensated copy has a lower output error than RTN.
    const std::size_t rows = 512, rank = 8;
    std::normal_distribution<float> nd(0.0F, 1.0F);
    std::vector<float> basis(rank * k), x(rows * k);
    for (auto& v : basis) v = nd(rng);
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t i = 0; i < k; ++i) {
            float s = 0.05F * nd(rng);
            for (std::size_t j = 0; j < rank; ++j) s += basis[j * k + i] * (j == r % rank ? 1.0F : 0.1F);
            x[r * k + i] = s;
        }
    std::vector<double> hx;
    co::gptq::accumulate_hessian(x.data(), rows, k, hx);
    const auto uf = co::gptq::inverse_factor(hx, k, 0.01, dead);
    std::vector<float> wr, wg;
    (void)co::gptq::quantise(w.data(), n, k, {}, {}, co::iu4_scale_rule_mse, &wr, 1U);
    (void)co::gptq::quantise(w.data(), n, k, uf, dead, co::iu4_scale_rule_mse, &wg, 4U);
    const double er = co::gptq::relative_output_error(w.data(), wr.data(), n, k, x.data(), rows);
    const double eg = co::gptq::relative_output_error(w.data(), wg.data(), n, k, x.data(), rows);
    std::printf("correlated inputs: rel output error rtn %.6f gptq %.6f\n", er, eg);
    check(eg < 0.8 * er, "compensated output error < 0.8 x RTN");
    // Block-diagonal form: one block of K == the full form bitwise; 64-wide blocks still beat RTN on these inputs.
    const auto ub = co::gptq::block_inverse_factor(x.data(), rows, k, k, 0.01, dead, 3U);
    const auto gfull = co::gptq::quantise(w.data(), n, k, uf, dead, co::iu4_scale_rule_mse, nullptr, 2U);
    const auto gblk = co::gptq::quantise(w.data(), n, k, ub, dead, co::iu4_scale_rule_mse, nullptr, 2U, k);
    check(gfull.packed == gblk.packed && gfull.scales == gblk.scales, "block == K equals the full form");
    std::vector<float> wb;
    const auto u64 = co::gptq::block_inverse_factor(x.data(), rows, k, 64U, 0.01, dead, 2U);
    (void)co::gptq::quantise(w.data(), n, k, u64, dead, co::iu4_scale_rule_mse, &wb, 2U, 64U);
    const double eb = co::gptq::relative_output_error(w.data(), wb.data(), n, k, x.data(), rows, 3U);
    std::printf("block 64: rel output error %.6f\n", eb);
    check(eb < er, "block-diagonal compensated output error < RTN");
    // Thread count never changes a bit.
    const auto g1 = co::gptq::quantise(w.data(), n, k, uf, dead, co::iu4_scale_rule_mse, nullptr, 1U);
    const auto g7 = co::gptq::quantise(w.data(), n, k, uf, dead, co::iu4_scale_rule_mse, nullptr, 7U);
    check(g1.packed == g7.packed && g1.scales == g7.scales, "threads bitwise");
}

void null_tests() {
    namespace nu = strix::core::null_ulp;
    const float vals[] = {1.0F, -2.5F, 3.0e-39F, 1.0e30F, -7.0F, 0.15625F};
    int up = 0, down = 0;
    for (std::uint32_t seed = 0; seed < 4U; ++seed)
        for (std::size_t i = 0; i < 6U; ++i) {
            const float f = vals[i], g = nu::value(f, i * 977U + seed, seed);
            const auto a = nu::bits_of(f), b = nu::bits_of(g);
            const auto d = static_cast<std::int64_t>(b) - static_cast<std::int64_t>(a);
            check(d == 1 || d == -1, "one ulp");
            if (seed == 0U) check((a ^ b) == 1U, "seed 0 flips the last bit");
            else (d > 0 ? up : down) += 1;
        }
    check(up > 0 && down > 0, "seeds move both ways");
    const float keep[] = {0.0F, -0.0F, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()};
    for (const float f : keep) check(nu::bits_of(nu::value(f, 3U, 9U)) == nu::bits_of(f), "zero / non-finite untouched");
    // A zero-mantissa value never moves down across the exponent boundary (it goes up).
    check(nu::bits_of(nu::value(4.0F, 0U, 0U)) == (nu::bits_of(4.0F) ^ 1U), "seed 0 on a power of two");
    for (std::uint32_t seed = 1; seed < 9U; ++seed) check(nu::bits_of(nu::value(4.0F, seed, seed)) == nu::bits_of(4.0F) + 1U, "power of two goes up");
}

// core/iu4r.hpp: the rotation is orthogonal, the wave schedule is bitwise the reference, the product is kept, and the
// rotated copy is an ordinary IU4 g64 copy of W R^T (identity Hessian == RTN of the rotated weights).
void rotation_tests() {
    namespace rot = strix::core::iu4r;
    namespace gq = strix::core::gptq;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0F, 1.0F);
    std::vector<float> v(rot::kBlock), r(rot::kBlock), w8(rot::kBlock);
    for (auto& x : v) x = nd(rng);
    r = v;
    rot::rotate256(r.data());
    w8 = v;
    rot::rotate256_wave_schedule(w8.data());
    check(std::memcmp(r.data(), w8.data(), r.size() * 4U) == 0, "iu4r: wave schedule == rotate256 bitwise");
    double n0 = 0, n1 = 0, back = 0;
    std::vector<float> u = r;
    rot::unrotate256(u.data());
    for (unsigned i = 0; i < rot::kBlock; ++i) {
        n0 += double(v[i]) * v[i];
        n1 += double(r[i]) * r[i];
        back = std::max(back, std::fabs(double(u[i]) - v[i]));
    }
    check(std::fabs(n1 / n0 - 1.0) < 1e-5, "iu4r: norm kept");
    check(back < 1e-5, "iu4r: unrotate(rotate(v)) == v");
    std::vector<float> e(rot::kBlock, 0.0F);
    e[37] = 1.0F;
    rot::rotate256(e.data());
    bool flat = true;
    for (const float x : e) flat = flat && std::fabs(x) == rot::kScale;
    check(flat, "iu4r: a unit input spreads to +-1/16 over its block");
    // Product kept: (R w) . (R x) == w . x.
    const std::size_t n = 64, k = 512, rows = 768;
    std::vector<float> w(n * k), x(rows * k);
    for (auto& a : w) a = 0.02F * nd(rng);
    for (std::size_t c = 0; c < n; ++c) w[c * k + (c * 13U) % k] = 0.6F;  // one outlier weight per row
    for (std::size_t i = 0; i < rows * k; ++i) x[i] = nd(rng) * (i % k == 5U ? 20.0F : 1.0F);  // one outlier channel
    std::vector<float> wr = w, xr = x;
    rot::rotate_rows(wr.data(), n, k);
    rot::rotate_rows(xr.data(), rows, k);
    double worst = 0;
    for (std::size_t c = 0; c < 4U; ++c)
        for (std::size_t q = 0; q < 4U; ++q) {
            double a = 0, b = 0;
            for (std::size_t i = 0; i < k; ++i) {
                a += double(w[c * k + i]) * x[q * k + i];
                b += double(wr[c * k + i]) * xr[q * k + i];
            }
            worst = std::max(worst, std::fabs(a - b) / (std::fabs(a) + 1e-3));
        }
    check(worst < 1e-4, "iu4r: rotated product == product");
    // Identity Hessian: the rotated copy is RTN of W R^T; its output error (measured in the original basis after the
    // inverse) is below plain RTN on outlier-bearing weights and inputs.
    const int rule = strix::core::iu4_scale_rule_mse;
    std::vector<float> q_plain, q_rot;
    gq::quantise(w.data(), n, k, {}, {}, rule, &q_plain);
    const auto c_rot = gq::quantise(wr.data(), n, k, {}, {}, rule, &q_rot);
    std::vector<float> q_back = q_rot;
    rot::unrotate_rows(q_back.data(), n, k);
    const double e_plain = gq::relative_output_error(w.data(), q_plain.data(), n, k, x.data(), rows);
    const double e_rot = gq::relative_output_error(w.data(), q_back.data(), n, k, x.data(), rows);
    const double e_rot_basis = gq::relative_output_error(wr.data(), q_rot.data(), n, k, xr.data(), rows);
    check(std::fabs(e_rot / e_rot_basis - 1.0) < 1e-3, "iu4r: output error identical in both bases");
    check(e_rot < 0.5 * e_plain, "iu4r: rotated RTN error < 0.5 x plain RTN with outliers");
    std::vector<std::uint8_t> nodead;
    const auto c_diag = gq::quantise(wr.data(), n, k, std::vector<float>{}, nodead, rule);
    check(c_diag.packed == c_rot.packed && c_diag.scales == c_rot.scales, "iu4r: no feedback == RTN of W R^T");
    // LDLQ in the rotated basis: Hessian of the rotated rows, error feedback; lower output error than rotated RTN.
    std::vector<std::uint8_t> dead;
    std::vector<double> h;
    gq::accumulate_hessian(xr.data(), rows, k, h);
    const auto uf = gq::inverse_factor(h, k, 0.01, dead);
    std::vector<float> q_ldlq;
    gq::quantise(wr.data(), n, k, uf, dead, rule, &q_ldlq);
    const double e_ldlq = gq::relative_output_error(wr.data(), q_ldlq.data(), n, k, xr.data(), rows);
    check(e_ldlq < e_rot_basis, "iu4r: LDLQ output error < rotated RTN");
    // Moments: R H R^T of the plain rows == the Hessian of the rotated rows (no new rows needed).
    std::vector<double> hp;
    gq::accumulate_hessian(x.data(), rows, k, hp);
    rot::rotate_moments(hp, k);
    double hd = 0, hn = 0;
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j <= i; ++j) {
            hd = std::max(hd, std::fabs(hp[i * k + j] - h[i * k + j]));
            hn = std::max(hn, std::fabs(h[i * k + j]));
        }
    check(hd <= 1e-5 * hn, "iu4r: rotate_moments == Hessian of the rotated rows");
    std::printf("iu4r synthetic rel_out_err: rtn %.3e rot %.3e rot+ldlq %.3e\n", e_plain, e_rot, e_ldlq);
    bool refused = false;
    try { rot::rotate_rows(w.data(), 1, 320); } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "iu4r: K % 256 != 0 refused");
}

// cholesky_lower (blocked panels, rows split across threads) == the column-by-column loop, bit for bit: every entry is
// the same sequential sum in the same order. Sizes around the 64-column panel and the 512-column chunk, odd thread counts.
void cholesky_tests() {
    namespace gq = strix::core::gptq;
    const auto column_loop = [](std::vector<double>& a, std::size_t k) {
        for (std::size_t j = 0; j < k; ++j) {
            double d = a[j * k + j];
            for (std::size_t p = 0; p < j; ++p) d -= a[j * k + p] * a[j * k + p];
            const double l = std::sqrt(d);
            a[j * k + j] = l;
            for (std::size_t i = j + 1U; i < k; ++i) {
                double s = a[i * k + j];
                for (std::size_t p = 0; p < j; ++p) s -= a[i * k + p] * a[j * k + p];
                a[i * k + j] = s / l;
            }
            for (std::size_t p = j + 1U; p < k; ++p) a[j * k + p] = 0.0;
        }
    };
    std::mt19937 rng(11);
    std::normal_distribution<float> nd;
    for (const std::size_t k : {1U, 2U, 63U, 64U, 65U, 129U, 577U, 1100U}) {
        const std::size_t rows = k + 5U;
        std::vector<float> x(rows * k);
        for (auto& v : x) v = nd(rng);
        std::vector<double> h;
        gq::accumulate_hessian(x.data(), rows, k, h);
        for (std::size_t i = 0; i < k; ++i) {
            h[i * k + i] += 0.25;
            for (std::size_t j = i + 1U; j < k; ++j) h[i * k + j] = 3.5;  // the upper half is never read
        }
        auto ref = h;
        column_loop(ref, k);
        std::vector<double> t1;
        for (const unsigned threads : {1U, 3U, 8U}) {
            auto got = h;
            gq::cholesky_lower(got, k, threads);
            if (threads == 1U) {
                t1 = got;
            } else {
                check(std::memcmp(got.data(), t1.data(), t1.size() * sizeof(double)) == 0,
                      "cholesky_lower bitwise identical across thread counts");
            }
            double max_diff = 0.0, max_ref = 0.0;
            for (std::size_t idx = 0; idx < ref.size(); ++idx) {
                max_diff = std::max(max_diff, std::fabs(got[idx] - ref[idx]));
                max_ref = std::max(max_ref, std::fabs(ref[idx]));
            }
            check(max_diff <= 1e-12 * std::max(1.0, max_ref), "cholesky_lower == column loop within FMA rounding");
        }
    }
    std::vector<double> indefinite{1.0, 0.0, 2.0, 1.0};  // [[1, 2], [2, 1]] (lower read)
    bool refused = false;
    try {
        gq::cholesky_lower(indefinite, 2U, 4U);
    } catch (const std::runtime_error&) {
        refused = true;
    }
    check(refused, "cholesky_lower refuses an indefinite matrix");
}

}  // namespace

int main() {
    gptq_tests();
    cholesky_tests();
    rotation_tests();
    null_tests();
    std::printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
