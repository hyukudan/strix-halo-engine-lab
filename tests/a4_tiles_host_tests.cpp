// Host-only: the A4 activation-group rule of src/core/a4_tiles.hpp / integer_math (a4_step_f, a4_code_f, reference).
//  1. the FP32 form is the fast_i4 rule: for every int8 value and every integer amax 1..127 it gives the integer form's
//     code (a4_code(v, a4_step(amax)));
//  2. a group: codes in [-7, 7], the amax element maps to +-7, |v - value| <= step / 2 (the rounding bound), an all-zero
//     group stays zero, a NaN gives code 0 instead of undefined behaviour;
//  3. groups are independent: changing one group of a row leaves the other groups' values unchanged;
//  4. the Hadamard-128 is orthonormal and its own inverse (norm kept, H(H x) == x within 4 ulp of the row scale);
//  5. the filtered division (a4_codes_f: one reciprocal per step) gives a4_code_f's code for every value, bit for bit:
//     exact half-integer quotients k + 1/2 and +-1..+-4 ulp around them (v and step), zero, subnormal, huge, infinite and
//     NaN values and steps, the edges of the reciprocal range, random groups of 8 and a strided sweep of every FP32
//     bit pattern; the crafted cases must include quotients where the unfiltered rint(v * (1 / step)) differs. The same
//     cases check the 16-level form a4_codes_f<-8> against a4_code_f(v, step, -8).
#include "core/a4_tiles.hpp"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", why); ++failures; }
}
namespace im = strix::core::integer_math;
namespace a4 = strix::core::a4_tiles;

float bits_float(std::uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}
float step_ulps(float x, int n) {  // x moved n ulps (toward +inf for n > 0)
    for (; n > 0; --n) x = std::nextafter(x, std::numeric_limits<float>::infinity());
    for (; n < 0; ++n) x = std::nextafter(x, -std::numeric_limits<float>::infinity());
    return x;
}
struct FilterStats {
    std::size_t cases = 0, mismatches = 0, unfiltered_wrong = 0;
};
// One value alone (N = 1: the value decides the filter) and the same value in a group of 8 (N = 8: any filtered value
// sends the whole group to a4_code_f), against a4_code_f.
void filter_case(FilterStats& st, float v, float step) {
    const int want = im::a4_code_f(v, step);
    int one[1];
    const float v1[1] = {v};
    im::a4_codes_f(v1, step, one);
    float v8[8];
    for (unsigned j = 0; j < 8U; ++j) v8[j] = j == 5U ? v : step * (static_cast<float>(j) - 3.25F);
    int eight[8];
    im::a4_codes_f(v8, step, eight);
    bool same = one[0] == want;
    for (unsigned j = 0; j < 8U; ++j) same = same && eight[j] == im::a4_code_f(v8[j], step);
    // The 16-level weight form (low clamp -8) against its unfiltered rule, on the same cases.
    im::a4_codes_f<-8>(v1, step, one);
    im::a4_codes_f<-8>(v8, step, eight);
    same = same && one[0] == im::a4_code_f(v, step, -8);
    for (unsigned j = 0; j < 8U; ++j) same = same && eight[j] == im::a4_code_f(v8[j], step, -8);
    ++st.cases;
    if (!same) {
        if (st.mismatches < 8U)
            std::fprintf(stderr, "filtered code differs: v %a step %a (want %d, got %d)\n", double(v), double(step), want, one[0]);
        ++st.mismatches;
    }
    if (std::isfinite(v) && im::a4_reciprocal_safe(step)) {  // what the filter guards against
        const float q = std::rint(v * (1.0F / step));
        const int raw = q < -7.0F ? -7 : (q > 7.0F ? 7 : static_cast<int>(q));
        st.unfiltered_wrong += raw != want ? 1U : 0U;
    }
}
}  // namespace

int main() {
    {  // 1
        bool same = true;
        for (int amax = 1; amax <= 127; ++amax)
            for (int v = -amax; v <= amax; ++v)
                same = same && im::a4_code(v, im::a4_step(amax)) == im::a4_code_f(float(v), im::a4_step_f(float(amax)));
        check(same, "FP32 A4 rule != the fast_i4 integer rule on int8 inputs");
    }
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0F, 1.0F);
    for (unsigned group : {32U, 64U}) {  // 2 and 3
        std::vector<float> x(512), y;
        for (auto& v : x) v = nd(rng) * 3.0F;
        x[7] = 55.0F;                                           // an outlier
        for (unsigned k = 128; k < 128U + group; ++k) x[k] = 0.0F;  // an all-zero group
        y = x;
        a4::reference(y.data(), 512U, group, false);
        bool bounded = true, ends = true, grid = true;
        for (unsigned g = 0; g < 512U; g += group) {
            float amax = 0.0F;
            for (unsigned k = g; k < g + group; ++k) amax = std::fmax(amax, std::fabs(x[k]));
            const float step = im::a4_step_f(amax);
            for (unsigned k = g; k < g + group; ++k) {
                const int code = im::a4_code_f(x[k], step);
                grid = grid && code >= -7 && code <= 7 && y[k] == float(code) * step;
                bounded = bounded && std::fabs(x[k] - y[k]) <= 0.5F * step * (1.0F + 1e-6F);
                if (std::fabs(x[k]) == amax && amax > 0.0F) ends = ends && std::abs(code) == 7;
            }
        }
        check(grid, "values off the code * step grid or codes outside +-7");
        check(bounded, "|v - value| > step / 2");
        check(ends, "the amax element is not coded +-7");
        bool zero = true;
        for (unsigned k = 128; k < 128U + group; ++k) zero = zero && y[k] == 0.0F;
        check(zero, "an all-zero group is not zero");
        auto x2 = x;
        x2[300] = 1000.0F;  // group of input 300 only
        a4::reference(x2.data(), 512U, group, false);
        bool independent = true;
        for (unsigned k = 0; k < 512U; ++k)
            if (k / group != 300U / group) independent = independent && x2[k] == y[k];
        check(independent, "a group's values depend on another group");
    }
    check(im::a4_code_f(std::nanf(""), 1.0F) == 0, "NaN input does not give code 0");
    check(im::a4_step_f(0.0F) == 1.0F && im::a4_step_f(1e-45F) == 1.0F, "zero / underflowing step is not 1");
    {  // 4
        std::vector<float> v(128), w;
        double n0 = 0.0, n1 = 0.0, worst = 0.0, scale = 0.0;
        for (auto& e : v) e = nd(rng), n0 += double(e) * e, scale = std::fmax(scale, std::fabs(e));
        w = v;
        a4::fwht128(w.data());
        for (float e : w) n1 += double(e) * e;
        a4::fwht128(w.data());
        for (unsigned i = 0; i < 128U; ++i) worst = std::fmax(worst, std::fabs(double(w[i]) - v[i]));
        check(std::fabs(n1 / n0 - 1.0) < 1e-5, "Hadamard-128 does not keep the norm");
        check(worst <= 4.0 * scale * 0x1p-23, "Hadamard-128 is not its own inverse");
    }
    {  // 5
        const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> steps = {1.0F, 1.0F / 7.0F, 3.0F / 7.0F, 0.1F, 0.3F, 2.5F, 1e-3F, 7e-5F, 1e6F, 0x1p-126F,
                                    0x1p126F, step_ulps(0x1p-126F, 1), step_ulps(0x1p-126F, -1), step_ulps(0x1p126F, 1),
                                    step_ulps(0x1p126F, -1), 0x1p127F, FLT_MAX, FLT_MIN, 1e-40F, 1e-45F, 0x1p-127F,
                                    0.0F, -0.0F, inf, -inf, nan, -0.3F, -1e-3F};
        std::mt19937 srng(11);
        std::uniform_real_distribution<float> mant(1.0F, 2.0F);
        std::uniform_int_distribution<int> expo(-24, 24);
        for (unsigned i = 0; i < 48U; ++i) steps.push_back(im::a4_step_f(std::ldexp(mant(srng), expo(srng))));
        for (int i = 0; i < 8; ++i) steps.push_back(im::a4_step_f(std::ldexp(mant(srng), -118 - i)));  // near the range edge
        const std::vector<float> specials = {0.0F, -0.0F, 1e-45F, -1e-45F, 1e-40F, FLT_MIN, -FLT_MIN, FLT_MAX, -FLT_MAX,
                                             inf, -inf, nan, -nan, 0x1p100F, -0x1p100F, 0x1p-100F};
        FilterStats st;
        std::uniform_real_distribution<float> near(-9.0F, 9.0F);
        for (const float base : steps) {
            for (const float step : {base, step_ulps(base, 1), step_ulps(base, -1), step_ulps(base, 3), step_ulps(base, -4)}) {
                for (const float v : specials) filter_case(st, v, step);
                // Half-integer quotients k + 1/2 (|k + 1/2| up to 9.5, past the clamp) and integer quotients, with
                // +-1..+-4 ulp of the value around each.
                for (int k = -10; k <= 9; ++k)
                    for (const float target : {static_cast<float>(k) + 0.5F, static_cast<float>(k)}) {
                        const float v0 = target * step;
                        for (int u = -4; u <= 4; ++u) filter_case(st, step_ulps(v0, u), step);
                    }
                for (unsigned i = 0; i < 64U; ++i) filter_case(st, near(srng) * step, step);
            }
        }
        // Random groups of 8 at a4_step_f of their own maximum (the encoders' case), magnitudes 2^-20 .. 2^20.
        std::normal_distribution<float> gd(0.0F, 1.0F);
        std::size_t group_mismatch = 0;
        for (unsigned g = 0; g < 200000U; ++g) {
            float v8[8], m = 0.0F;
            const float scale = std::ldexp(1.0F, static_cast<int>(g % 41U) - 20);
            for (auto& x : v8) x = gd(srng) * scale, m = std::fmax(m, std::fabs(x));
            const float step = im::a4_step_f(m);
            int code[8];
            im::a4_codes_f(v8, step, code);
            for (unsigned j = 0; j < 8U; ++j) group_mismatch += code[j] != im::a4_code_f(v8[j], step) ? 1U : 0U;
        }
        // Strided sweep of the FP32 bit patterns (stride 4099: both signs, subnormals, Inf and NaN) at a few steps.
        for (const float step : {1.0F, 1.0F / 7.0F, 0x1p-126F, 3.75e-7F, 0x1p120F, 1e-40F, inf, 0.0F})
            for (std::uint64_t u = 0; u <= 0xFFFFFFFFULL; u += 4099U) filter_case(st, bits_float(static_cast<std::uint32_t>(u)), step);
        std::printf("filtered division: %zu cases, %zu mismatches, %zu group mismatches; the unfiltered reciprocal form "
                    "is wrong on %zu of them\n",
                    st.cases, st.mismatches, group_mismatch, st.unfiltered_wrong);
        check(st.mismatches == 0U && group_mismatch == 0U, "filtered division differs from a4_code_f");
        check(st.unfiltered_wrong > 0U, "no crafted case exercises the filter (the reciprocal form is never wrong)");
    }
    std::printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
