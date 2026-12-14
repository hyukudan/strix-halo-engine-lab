// Host checks of router-f16-wmma-v1 (moe_core/router_f16_wmma.hpp; HIP body moe_core/hip_router_f16_wmma.hpp; Hy4 lever
// STRIX_HY4_PF_ROUTER_WMMA=1): the prompt windows' MoE router logits on the shared dense FP16 WMMA core instead of the
// exact FP32 dense rows chains.
//
// 1. Admission: supported() takes the Hy4 router (3072 x 512) and the GLM router (4096 x 288) at every window height
//    and refuses in % 128 != 0, experts % 16 != 0 and rows * in * 4 >= 2^32.
// 2. Overflow bound: a bit-exact software FP16 round-to-nearest-even maps the largest float below kF16Overflow to 65504
//    and kF16Overflow to inf; f16_overflows() equals "finite and its FP16 image is not" on a sweep around the bound and
//    is false on inf and NaN (the load guard declines only finite weights that overflow).
// 3. Numerics model on the Hy4 router shape (hidden 3072, 512 experts, top 16), synthetic rows with outliers: the FP16
//    WMMA arithmetic (fp16_rne operands, exact products, one FP32 rounding per 16-wide k unit, units ascending) against
//    the exact path's chain (lane t sums features t + 256 i as sum + x * w in FP32, then the 256-leaf tree). The error
//    per logit, normalised by sum |x w|, stays below 2^-13, and the top-16 sets agree on every row whose 16th / 17th gap
//    exceeds twice the row's error bound. Negative control: BF16 operands (the 8-bit significand) exceed the bound.
//    A model, not the device: the device gate is tools/strix-gate/gate_v2.py on held-out windows.
#include "moe_core/router_f16_wmma.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <vector>

namespace {
namespace rw = strix::moe_core::router_f16_wmma;

int failures = 0;
void require(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

// Bit-exact FP32 -> FP16 round-to-nearest-even (normal, subnormal, overflow to inf, NaN quiet).
std::uint16_t f16_bits(float f) {
    const std::uint32_t x = std::bit_cast<std::uint32_t>(f);
    const auto sign = static_cast<std::uint16_t>((x >> 16U) & 0x8000U);
    const std::uint32_t ax = x & 0x7fffffffU;
    if (ax > 0x7f800000U) return static_cast<std::uint16_t>(sign | 0x7e00U);
    if (ax == 0x7f800000U) return static_cast<std::uint16_t>(sign | 0x7c00U);
    const int e = static_cast<int>(ax >> 23U) - 127;
    if (e > 15) return static_cast<std::uint16_t>(sign | 0x7c00U);
    std::uint32_t mant = (ax & 0x7fffffU) | (e == -127 ? 0U : 0x800000U);  // with the implicit bit
    // Right shift that leaves 11 significant bits for a normal result (10 + implicit), more for a subnormal one.
    const int shift = e >= -14 ? 13 : 13 + (-14 - e);
    if (shift > 24) return sign;  // below half the smallest subnormal: +-0
    const std::uint32_t kept = mant >> shift, rest = mant & ((1U << shift) - 1U), half = 1U << (shift - 1);
    std::uint32_t h = kept;
    if (rest > half || (rest == half && (kept & 1U) != 0U)) ++h;  // a carry may move into the exponent (or to inf)
    if (e >= -14) h = (static_cast<std::uint32_t>(e + 15) << 10U) + (h - 0x400U);  // drop the implicit bit, add exponent
    return static_cast<std::uint16_t>(sign | h);
}
float f16_value(std::uint16_t h) {
    const std::uint32_t sign = (h & 0x8000U) != 0U ? 1U : 0U, e = (h >> 10U) & 31U, m = h & 1023U;
    float v = 0.0F;
    if (e == 31U) v = m != 0U ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    else if (e == 0U) v = std::ldexp(static_cast<float>(m), -24);
    else v = std::ldexp(static_cast<float>(m + 1024U), static_cast<int>(e) - 25);
    return sign != 0U ? -v : v;
}
float f16_round(float f) { return f16_value(f16_bits(f)); }
float bf16_round(float f) {  // RNE to the 8-bit significand (finite inputs)
    std::uint32_t x = std::bit_cast<std::uint32_t>(f);
    x += 0x7fffU + ((x >> 16U) & 1U);
    return std::bit_cast<float>(x & 0xffff0000U);
}

// Deterministic generator: uniform in [-1, 1).
struct Lcg {
    std::uint64_t s;
    float next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<float>(static_cast<std::int64_t>(s >> 40U) - (1LL << 23)) / static_cast<float>(1LL << 23);
    }
};

void admission() {
    for (std::uint32_t rows : {1U, 16U, 1000U, 2048U, 4096U, 16384U}) {
        require(rw::supported(rows, 3072U, 512U), "Hy4 router admitted");
        require(rw::supported(rows, 4096U, 288U), "GLM router admitted");
    }
    require(!rw::supported(2048U, 3000U, 512U), "in % 128 refused");
    require(!rw::supported(2048U, 3072U, 520U), "experts % 16 refused");
    require(!rw::supported(0U, 3072U, 512U), "zero rows refused");
    require(!rw::supported(349526U, 3072U, 512U), "rows * in * 4 >= 2^32 refused");
    require(rw::supported(349525U, 3072U, 512U), "rows * in * 4 < 2^32 admitted");
}

void overflow_bound() {
    const float below = std::nextafter(rw::kF16Overflow, 0.0F);
    require(f16_bits(below) == 0x7bffU, "largest float below the bound rounds to 65504");
    require(f16_bits(rw::kF16Overflow) == 0x7c00U, "the bound rounds to inf");
    require(f16_bits(-rw::kF16Overflow) == 0xfc00U, "minus the bound rounds to -inf");
    require(f16_bits(65504.0F) == 0x7bffU && f16_bits(1.0F) == 0x3c00U && f16_bits(-2.0F) == 0xc000U, "known encodings");
    require(f16_bits(std::ldexp(1.0F, -24)) == 0x0001U && f16_bits(std::ldexp(1.0F, -25)) == 0x0000U, "subnormal ties to even");
    require(f16_bits(std::ldexp(3.0F, -25)) == 0x0002U, "subnormal 1.5 ulp rounds up to even");
    for (float v = 65000.0F; v < 66100.0F; v = std::nextafter(v, 1e9F)) {
        const bool inf = (f16_bits(v) & 0x7fffU) == 0x7c00U;
        if (rw::f16_overflows(v) != inf || rw::f16_overflows(-v) != inf) {
            require(false, "f16_overflows equals the software conversion's overflow");
            break;
        }
    }
    require(!rw::f16_overflows(std::numeric_limits<float>::infinity()), "inf is not a finite overflow");
    require(!rw::f16_overflows(std::numeric_limits<float>::quiet_NaN()), "NaN is not a finite overflow");
}

constexpr unsigned kIn = 3072U, kExperts = 512U, kTop = 16U, kRows = 48U, kUnit = 16U;
// Bound on |error| / sum |x w| for this deterministic synthetic set: FP16 operands land ~2.7x below it, BF16 ~2.5x above.
constexpr int kBoundLog2 = 13;

// The exact path's chain form (dense rows tile / gemv_tree): 256 lane chains, then the 256-leaf tree.
float exact_logit(const float* x, const float* w) {
    float lane[rw::kFallbackLanes];
    for (unsigned t = 0; t < rw::kFallbackLanes; ++t) {
        float sum = 0.0F;
        for (unsigned k = t; k < kIn; k += rw::kFallbackLanes) {
            const float p = x[k] * w[k];
            sum = sum + p;
        }
        lane[t] = sum;
    }
    for (unsigned stride = rw::kFallbackLanes / 2U; stride > 0U; stride >>= 1U)
        for (unsigned t = 0; t < stride; ++t) lane[t] = lane[t] + lane[t + stride];
    return lane[0];
}
// Model of one WMMA chain: rounded operands, exact products (double), one FP32 rounding per 16-wide unit, ascending.
template <class Round> float wmma_logit(const float* x, const float* w, Round round) {
    float acc = 0.0F;
    for (unsigned u = 0; u < kIn; u += kUnit) {
        double unit = 0.0;
        for (unsigned k = u; k < u + kUnit; ++k) unit += static_cast<double>(round(x[k])) * static_cast<double>(round(w[k]));
        acc = acc + static_cast<float>(unit);
    }
    return acc;
}

std::vector<unsigned> top(const std::vector<float>& logits) {
    std::vector<unsigned> id(logits.size());
    std::iota(id.begin(), id.end(), 0U);
    std::stable_sort(id.begin(), id.end(), [&](unsigned a, unsigned b) { return logits[a] > logits[b]; });
    id.resize(kTop + 1U);  // the 17th decides the gap
    return id;
}

void numerics() {
    Lcg g{0x9e3779b97f4a7c15ULL};
    std::vector<float> w(std::size_t{kExperts} * kIn), x(std::size_t{kRows} * kIn);
    for (auto& v : w) v = 0.035F * g.next();                     // router weights ~ U(-0.035, 0.035)
    for (std::size_t i = 0; i < x.size(); ++i) {                 // normed rows, a few outlier channels
        x[i] = 1.7F * g.next();
        if (i % kIn == 17U || i % kIn == 2001U) x[i] *= 24.0F;
    }
    double worst16 = 0.0, worst_bf16 = 0.0;
    unsigned decided = 0, agreed = 0, flips = 0;
    for (unsigned r = 0; r < kRows; ++r) {
        const float* xr = x.data() + std::size_t{r} * kIn;
        std::vector<float> ref(kExperts), fast(kExperts);
        double bound_row = 0.0;
        for (unsigned e = 0; e < kExperts; ++e) {
            const float* we = w.data() + std::size_t{e} * kIn;
            double mag = 0.0;
            for (unsigned k = 0; k < kIn; ++k) mag += std::fabs(static_cast<double>(xr[k]) * we[k]);
            ref[e] = exact_logit(xr, we);
            fast[e] = wmma_logit(xr, we, f16_round);
            const float coarse = wmma_logit(xr, we, bf16_round);
            worst16 = std::max(worst16, std::fabs(static_cast<double>(fast[e]) - ref[e]) / mag);
            worst_bf16 = std::max(worst_bf16, std::fabs(static_cast<double>(coarse) - ref[e]) / mag);
            bound_row = std::max(bound_row, mag * std::ldexp(1.0, -kBoundLog2));
        }
        const auto a = top(ref), b = top(fast);
        const double gap = static_cast<double>(ref[a[kTop - 1U]]) - ref[a[kTop]];
        std::vector<unsigned> sa(a.begin(), a.begin() + kTop), sb(b.begin(), b.begin() + kTop);
        std::sort(sa.begin(), sa.end());
        std::sort(sb.begin(), sb.end());
        const bool same = sa == sb;
        flips += same ? 0U : 1U;
        if (gap > 2.0 * bound_row) {
            ++decided;
            agreed += same ? 1U : 0U;
        }
    }
    std::printf("router-f16-wmma model: worst normalised error fp16 %.3e bf16 %.3e (bound %.3e); top-%u sets: %u of %u rows "
                "differ, %u of %u gap-decided rows agree\n",
                worst16, worst_bf16, std::ldexp(1.0, -kBoundLog2), kTop, flips, kRows, agreed, decided);
    require(worst16 < std::ldexp(1.0, -kBoundLog2), "FP16 WMMA model within 2^-13 of sum |x w|");
    require(worst_bf16 > std::ldexp(1.0, -kBoundLog2), "negative control: BF16 operands exceed the bound");
    require(agreed == decided, "top-16 sets agree on every gap-decided row");
}
}  // namespace

int main() {
    admission();
    overflow_bound();
    numerics();
    std::printf("%s router_f16_wmma_host_test\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
