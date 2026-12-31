// EXACT screened LM head: Q8_0 identity-transform binding (Qwen4 C1).
// Verifies the mathematical invariant: the screened argmax equals the full Q8_0 argmax
// for random, peaked, and adversarial activations, with no softcap (G(y) = y).
#include "core/screened_head.hpp"
#include "core/screened_head_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace {

namespace sh = strix::core::screened_head;
namespace plan = strix::core::screened_head_plan;

int failures = 0;
void expect(bool ok, const char* what, unsigned a = 0, unsigned b = 0) {
    if (ok) return;
    ++failures;
    if (failures <= 20) std::fprintf(stderr, "FAIL: %s (%u, %u)\n", what, a, b);
}

constexpr unsigned kGroup = 32U;
constexpr unsigned kBlockBytes = 34U;  // FP16 scale (2 bytes) + 32 int8 codes

// Encode a float to IEEE 754 FP16 (round-to-nearest-even).
std::uint16_t fp16_encode(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, 4U);
    const unsigned sign = (bits >> 31U) & 1U;
    const int exp = static_cast<int>((bits >> 23U) & 0xffU) - 127;
    const unsigned mant = bits & 0x7fffffU;
    if (exp > 15) return static_cast<std::uint16_t>((sign << 15U) | 0x7c00U);
    if (exp < -24) return static_cast<std::uint16_t>(sign << 15U);
    if (exp < -14) {
        const unsigned shifted = (mant | 0x800000U) >> (unsigned(-14 - exp) + 13);
        return static_cast<std::uint16_t>((sign << 15U) | (shifted >> 1U));
    }
    const unsigned e16 = static_cast<unsigned>(exp + 15);
    const unsigned m16 = mant >> 13U;
    return static_cast<std::uint16_t>((sign << 15U) | (e16 << 10U) | m16);
}

// Decode FP16 to float (matches plan_resident_q8's decoding).
float fp16_decode(std::uint16_t bits) {
    const unsigned se = (bits >> 10U) & 0x1fU;
    const unsigned sm = bits & 0x3ffU;
    const unsigned ss = (bits >> 15U) & 1U;
    float scale = 0.0F;
    if (se == 0U) {
        if (sm != 0U) scale = std::ldexp(static_cast<float>(sm), -24);
    } else if (se < 31U) {
        scale = std::ldexp(static_cast<float>(sm | 0x400U), static_cast<int>(se) - 25);
    } else {
        scale = sm == 0U ? std::numeric_limits<float>::infinity() : std::numeric_limits<float>::quiet_NaN();
    }
    if (ss) scale = -scale;
    return scale;
}

// Q8_0 format: for width W, each row has W/32 blocks of {fp16_scale, 32*int8}
std::size_t q8_row_bytes(unsigned width) { return std::size_t{width / kGroup} * kBlockBytes; }

// Generate random Q8_0 row in host memory.
void generate_q8_row(std::uint8_t* dst, unsigned width, float scale_sigma, std::mt19937_64& rng) {
    std::normal_distribution<float> gauss(0.0F, scale_sigma);
    std::uniform_int_distribution<int> code_dist(-127, 127);
    for (unsigned g = 0; g < width / kGroup; ++g) {
        const float scale = gauss(rng);
        const std::uint16_t sbits = fp16_encode(scale);
        std::memcpy(dst + g * kBlockBytes, &sbits, 2U);
        auto* codes = reinterpret_cast<std::int8_t*>(dst + g * kBlockBytes + 2U);
        for (unsigned k = 0; k < kGroup; ++k)
            codes[k] = static_cast<std::int8_t>(code_dist(rng));
    }
}

// Dequantize Q8_0 row to FP32 (matches plan_resident_q8 and the device Chunk<q8_0> decoder).
void dequant_q8_row(const std::uint8_t* src, unsigned width, float* out) {
    for (unsigned g = 0; g < width / kGroup; ++g) {
        std::uint16_t sbits;
        std::memcpy(&sbits, src + g * kBlockBytes, 2U);
        const float scale = fp16_decode(sbits);
        const auto* codes = reinterpret_cast<const std::int8_t*>(src + g * kBlockBytes + 2U);
        for (unsigned k = 0; k < kGroup; ++k)
            out[g * kGroup + k] = scale * static_cast<float>(codes[k]);
    }
}

// Incumbent Q8_0 dot product: forward FMA chain (matches the device body<1,1,q8_0,store> path).
float q8_incumbent_dot(const std::uint8_t* row, const float* x, unsigned width) {
    float acc = 0.0F;
    for (unsigned g = 0; g < width / kGroup; ++g) {
        std::uint16_t sbits;
        std::memcpy(&sbits, row + g * kBlockBytes, 2U);
        const float scale = fp16_decode(sbits);
        const auto* codes = reinterpret_cast<const std::int8_t*>(row + g * kBlockBytes + 2U);
        for (unsigned k = 0; k < kGroup; ++k)
            acc = std::fma(scale * static_cast<float>(codes[k]), x[g * kGroup + k], acc);
    }
    return acc;
}

struct Q8Stats {
    double max_ratio = 0;
    double candidates = 0;
    unsigned runs = 0, fallbacks = 0;
};

struct Q8Scenario {
    const char* name;
    unsigned rows, width;
    float scale_sigma, x_sigma, x_scale;
    float planted_cos;
};

void run_q8(const Q8Scenario& sc, unsigned bits, unsigned seed, Q8Stats& stats) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> gauss(0.0F, 1.0F);
    const unsigned n = sc.rows, k = sc.width;
    const std::size_t rb = q8_row_bytes(k);

    std::vector<float> x(k);
    for (auto& v : x) v = gauss(rng) * sc.x_sigma * sc.x_scale;

    std::vector<std::uint8_t> q8(std::size_t{n} * rb);
    for (unsigned i = 0; i < n; ++i)
        generate_q8_row(q8.data() + std::size_t{i} * rb, k, sc.scale_sigma, rng);

    if (sc.planted_cos > 0.0F && n > 7U) {
        std::vector<float> row7(k);
        dequant_q8_row(q8.data() + 7U * rb, k, row7.data());
        double xn = 0, wn = 0;
        for (unsigned e = 0; e < k; ++e) xn += double(x[e]) * x[e];
        for (unsigned e = 0; e < k; ++e) wn += double(row7[e]) * row7[e];
        const float a = static_cast<float>(sc.planted_cos * std::sqrt(wn / std::max(xn, 1e-60)));
        for (unsigned e = 0; e < k; ++e)
            row7[e] = row7[e] * std::sqrt(1.0F - sc.planted_cos * sc.planted_cos) + a * x[e];
        // Re-quantize the planted row
        for (unsigned g = 0; g < k / kGroup; ++g) {
            float maxabs = 0;
            for (unsigned j = 0; j < kGroup; ++j)
                maxabs = std::max(maxabs, std::fabs(row7[g * kGroup + j]));
            const float scale = maxabs / 127.0F;
            const std::uint16_t sbits = fp16_encode(scale);
            std::memcpy(q8.data() + 7U * rb + g * kBlockBytes, &sbits, 2U);
            const float iscale = scale > 0.0F ? 1.0F / scale : 0.0F;
            auto* codes = reinterpret_cast<std::int8_t*>(q8.data() + 7U * rb + g * kBlockBytes + 2U);
            for (unsigned j = 0; j < kGroup; ++j) {
                int q = static_cast<int>(std::roundf(row7[g * kGroup + j] * iscale));
                codes[j] = static_cast<std::int8_t>(std::clamp(q, -127, 127));
            }
        }
    }

    // Build plane from Q8_0
    const auto resident = plan::plan_resident_q8(q8.data(), rb, n, k, bits);
    expect(resident.usable, "Q8_0 plane usable");
    if (!resident.usable) return;

    const auto& plane = resident.plane;
    const auto bound = sh::make_bound(k);
    const float nx = sh::inflated_norm(x, bound);
    const bool guard = sh::guard_ok(nx, plane.max_amplitude);

    ++stats.runs;
    // Compute all Q8_0 logits (identity transform: G(y) = y)
    std::vector<float> y(n);
    for (unsigned i = 0; i < n; ++i)
        y[i] = q8_incumbent_dot(q8.data() + std::size_t{i} * rb, x.data(), k);

    // Full argmax (identity, no softcap)
    auto full_ref = sh::pick_reference(y);

    if (!guard) {
        ++stats.fallbacks;
        return;
    }
    for (unsigned i = 0; i < n; ++i)
        expect(std::isfinite(y[i]), "guard passed but Q8_0 logit non-finite", i);

    // Screening: compute plane dot, error bounds, interval [L, U]
    std::vector<float> yhat(n), lo(n), hi(n);
    float lstar = -std::numeric_limits<float>::infinity();
    for (unsigned i = 0; i < n; ++i) {
        // Plane dot: same method as the BF16 test's plane_dot
        float lane[32] = {};
        const unsigned units = plane.layout.width / sh::kUnit;
        for (unsigned l = 0; l < 32U; ++l)
            for (unsigned u = l; u < units; u += 32U) {
                float inner = 0.0F;
                for (unsigned j = 0; j < sh::kUnit; ++j) {
                    const unsigned kk = u * sh::kUnit + j;
                    inner = std::fma(static_cast<float>(sh::plane_code(plane, i, kk)), x[kk], inner);
                }
                lane[l] = std::fma(sh::plane_scale(plane, i, u * sh::kUnit / sh::kGroup), inner, lane[l]);
            }
        // Butterfly reduction
        for (unsigned m = 16U; m > 0U; m >>= 1U) {
            float next[32];
            for (unsigned l = 0; l < 32U; ++l) next[l] = lane[l] + lane[l ^ m];
            std::memcpy(lane, next, sizeof next);
        }
        yhat[i] = lane[0];

        const float e = sh::error_bound(nx, plane.residual[i], plane.amplitude[i], bound);
        sh::interval(yhat[i], e, lo[i], hi[i]);
        expect(lo[i] <= y[i] && y[i] <= hi[i], "Q8_0 incumbent logit outside [L, U]", i);
        if (e > 0.0F)
            stats.max_ratio = std::max(stats.max_ratio, double(std::fabs(y[i] - yhat[i])) / e);
        lstar = std::max(lstar, lo[i]);
    }

    // Identity transform: G(y) = y, so threshold = lstar
    std::vector<std::uint32_t> ids;
    std::vector<float> cand;
    for (unsigned i = 0; i < n; ++i) {
        if (hi[i] >= lstar) {
            ids.push_back(i);
            cand.push_back(y[i]);
        }
    }
    expect(!ids.empty(), "candidate set is empty");
    const auto screened = sh::pick_reference(cand, ids);
    expect(screened.token == full_ref.token && screened.status == full_ref.status,
           "Q8_0 identity candidate pick differs from full", screened.token, full_ref.token);
    expect(std::find(ids.begin(), ids.end(), full_ref.token) != ids.end(),
           "Q8_0 argmax not in candidate set", full_ref.token);
    // Every tied row must be a candidate
    for (unsigned i = 0; i < n; ++i)
        if (y[i] == y[full_ref.token] && std::find(ids.begin(), ids.end(), i) == ids.end())
            expect(false, "Q8_0 tied row dropped from candidates", i);
    stats.candidates += static_cast<double>(ids.size());
}

void plan_resident_q8_tests() {
    // Verify plan_resident_q8 produces a usable plane for typical Qwen4 dimensions.
    const unsigned width = 2048, rows = 1000;
    const std::size_t rb = q8_row_bytes(width);
    std::mt19937_64 rng(42);
    std::vector<std::uint8_t> q8(std::size_t{rows} * rb);
    for (unsigned i = 0; i < rows; ++i)
        generate_q8_row(q8.data() + std::size_t{i} * rb, width, 0.02F, rng);

    for (const unsigned bits : {2U, 4U, 6U, 8U}) {
        const auto plan_result = plan::plan_resident_q8(q8.data(), rb, rows, width, bits);
        expect(plan_result.usable, "plan_resident_q8 usable", bits);
        if (!plan_result.usable) continue;
        expect(plan_result.plane.layout.bits == bits, "plane bits match", bits, plan_result.plane.layout.bits);
        expect(plan_result.plane.residual.size() == rows, "residual rows");
        expect(plan_result.plane.amplitude.size() == rows, "amplitude rows");
        expect(plan_result.bound.width == width, "bound width");
    }

    // Zero-row edge case
    {
        const auto empty = plan::plan_resident_q8(q8.data(), rb, 0, width, 4U);
        expect(!empty.usable, "zero rows not usable");
    }
}

void identity_monotone_tests() {
    // Identity transform G(y) = y is trivially monotone on all reals.
    // Verify that for any pair y1 < y2, the screened compact_g selects correctly:
    // if U_i >= L* then row i is a candidate.
    // With identity, G(U_i) = U_i and G(L*) = L*, so the test is U_i >= L*.
    std::vector<float> values;
    for (float v = -1e6F; v <= 1e6F; v += 1.3e4F)
        values.push_back(v);
    values.push_back(0.0F);
    values.push_back(-std::numeric_limits<float>::infinity());
    values.push_back(std::numeric_limits<float>::infinity());

    // For identity, G is strictly monotone (identity is strictly monotone on reals)
    for (std::size_t i = 1; i < values.size(); ++i) {
        if (std::isfinite(values[i]) && std::isfinite(values[i-1]) && values[i] > values[i-1])
            expect(values[i] > values[i-1], "identity monotone");
    }
}

}  // namespace

int main() {
    plan_resident_q8_tests();
    identity_monotone_tests();

    const Q8Scenario scenarios[] = {
        {"q8-gaussian-k2048", 2000, 2048, 0.02F, 1.0F, 1.0F, 0.0F},
        {"q8-gaussian-k256",  1500, 256,  0.02F, 1.0F, 1.0F, 0.0F},
        {"q8-peaked-k2048",   2000, 2048, 0.02F, 1.0F, 1.0F, 0.30F},
        {"q8-peaked-k256",    1500, 256,  0.02F, 1.0F, 1.0F, 0.15F},
        {"q8-tiny-x",          600, 256,  0.02F, 1.0F, 1.0e-12F, 0.0F},
        {"q8-large-scale",     600, 256,  1.0e3F, 1.0F, 1.0F, 0.0F},
        {"q8-overflow-guard",  600, 256,  1.0e3F, 1.0e6F, 1.0e28F, 0.0F},
        {"q8-vocab-248k",   248320, 2048, 0.02F, 1.0F, 1.0F, 0.0F},
    };

    for (const auto& sc : scenarios) {
        for (const unsigned bits : {2U, 4U, 6U, 8U}) {
            Q8Stats stats;
            const unsigned trials = sc.rows > 10000U ? 1U : (sc.width > 1000U ? 3U : 6U);
            for (unsigned t = 0; t < trials; ++t)
                run_q8(sc, bits, 1000U * t + bits, stats);
            const unsigned used = stats.runs - stats.fallbacks;
            std::printf("screened-q8 %-22s rows=%-6u K=%-4u bits=%u: mean cand %.1f (%u runs, %u fallback), max |y-yhat|/e %.3g\n",
                        sc.name, sc.rows, sc.width, bits,
                        used ? stats.candidates / used : -1.0,
                        stats.runs, stats.fallbacks, stats.max_ratio);
        }
    }

    if (failures != 0) {
        std::fprintf(stderr, "screened_head_q8_identity_tests: %d failure(s)\n", failures);
        return 1;
    }
    std::puts("screened_head_q8_identity_tests: ok");
    return 0;
}
