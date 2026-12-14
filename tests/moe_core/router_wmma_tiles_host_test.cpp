// Host checks of router-bf16-wmma-v1 (STRIX_QPF2K_ROUTER_WMMA=1): the capability prompt route's MoE router logits on
// the BF16 WMMA router kernels (src/hip_router_fast_prefill.inc) instead of the FP32 lane chains
// (lanes_tiles_moe_route_logits_kernel, src/hip_moe_route_launcher.hip).
//
// 1. Mapping (moe_core/router_wmma_tiles.hpp): for row counts 1..16384 (partial 8-row tiles and partial 128-row blocks
//    included) and every expert block width, both grids cover each (row, expert) exactly once, row g is view g % 8 of
//    tile g / 8, and the raster grid dispatches the expert blocks of a row block back to back (zero row blocks between
//    two reads of the same activations; the default grid has rows / 128 - 1). Negative control: swapping the block
//    coordinates without swapping the grid leaves cells uncovered.
// 2. BF16: round to nearest even (the device bf16_bits) on ties, carries and signed zero; the h + m split of an FP32
//    weight keeps it to 2^-17 relative and m = +0 for BF16-exact weights (why the one-term kernel is the same bits).
// 3. Numerics on the Qwen serving shape (hidden 2048, 256 experts, top 8): a model of the WMMA arithmetic (exact
//    products, one FP32 rounding per K16 plane, planes ascending; h then m for two terms) against the incumbent FP32
//    FMA chain. Error per logit normalised by sum |x w| < 1e-5, and the top-8 sets agree on every row whose 8th / 9th
//    gap exceeds the error bound. Negative controls: dropping the m term on non-BF16 weights, and BF16 logits, exceed
//    the tolerance.
// 4. Identity: the capability bit is admitted alone on the capability route, rides kFastPrefillCapWmma (the catalog
//    mask), overlaps no other component bit and changes the numerical identity.
#include "moe_core/router_wmma_tiles.hpp"
#include "strix/decode_numerical_profile.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace {

namespace rw = strix::moe_core::router_wmma;

int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

// ---- 1. Mapping --------------------------------------------------------------------------------------------------

// Every (row, expert) cell written by the workgroups of one grid (the kernel's store mask: g < total_rows).
bool covers_once(bool raster, bool broken, std::uint32_t total, std::uint32_t experts, std::uint32_t n) {
    const auto g = rw::grid(raster, total, experts, n);
    std::vector<std::uint8_t> seen;
    seen.assign(static_cast<std::size_t>(total) * experts, 0U);
    bool ok = true;
    for (std::uint32_t y = 0; y < g.y && ok; ++y)
        for (std::uint32_t x = 0; x < g.x && ok; ++x) {
            // broken: the kernel swaps its coordinates but the launcher keeps the default grid.
            const auto b = rw::block(broken ? !raster : raster, x, y);
            if (b.expert_block * n >= experts) {
                ok = false;
                break;
            }
            for (std::uint32_t r = 0; r < rw::kRowBlock; ++r) {
                const std::uint32_t row = b.row_block * rw::kRowBlock + r;
                if (row >= total) continue;
                for (std::uint32_t e = 0; e < n; ++e) ++seen[static_cast<std::size_t>(row) * experts + b.expert_block * n + e];
            }
        }
    return ok && std::all_of(seen.begin(), seen.end(), [](std::uint8_t c) { return c == 1U; });
}

// Largest number of other row blocks dispatched between two workgroups of the same row block (dispatch order: x fastest).
std::uint32_t reuse_distance(bool raster, std::uint32_t total, std::uint32_t experts, std::uint32_t n) {
    const auto g = rw::grid(raster, total, experts, n);
    std::vector<std::uint32_t> order;
    for (std::uint32_t y = 0; y < g.y; ++y)
        for (std::uint32_t x = 0; x < g.x; ++x) order.push_back(rw::block(raster, x, y).row_block);
    std::uint32_t worst = 0;
    for (std::size_t i = 0; i < order.size(); ++i)
        for (std::size_t j = i + 1U; j < order.size(); ++j)
            if (order[j] == order[i]) {
                std::vector<std::uint32_t> between(order.begin() + static_cast<std::ptrdiff_t>(i) + 1,
                    order.begin() + static_cast<std::ptrdiff_t>(j));
                std::sort(between.begin(), between.end());
                worst = std::max(worst, static_cast<std::uint32_t>(std::unique(between.begin(), between.end()) - between.begin()));
                break;
            }
    return worst;
}

void mapping() {
    for (std::uint32_t row = 0; row < 20000U; ++row)
        expect(rw::row_tile(row) * rw::kTileRows + rw::row_view(row) == row && rw::row_view(row) < 8U, "row = 8 tile + view");
    const std::uint32_t counts[] = {1U, 7U, 8U, 15U, 16U, 17U, 24U, 127U, 128U, 129U, 255U, 256U, 1000U, 2047U, 2048U,
        4104U, 8192U, 16376U, 16384U};
    for (const std::uint32_t total : counts)
        for (const std::uint32_t experts : {64U, 128U, 256U})
            for (const std::uint32_t n : {64U, 128U}) {
                if (experts % n) continue;
                expect(covers_once(false, false, total, experts, n), "default grid covers every cell once");
                expect(covers_once(true, false, total, experts, n), "raster grid covers every cell once");
                const auto d = rw::grid(false, total, experts, n), r = rw::grid(true, total, experts, n);
                expect(d.x == r.y && d.y == r.x && d.x == (total + 127U) / 128U && d.y == experts / n, "grid shapes");
                // Negative control: a kernel/launcher disagreement must be caught (whenever the grid is not square).
                if (d.x != d.y) expect(!covers_once(true, true, total, experts, n), "negative control: swapped block without swapped grid");
            }
    // Activation reuse at the 32K serving call (16384 rows, 256 experts, N = 128): two reads of a row block back to back.
    expect(reuse_distance(true, 16384U, 256U, 128U) == 0U, "raster: expert blocks of a row block back to back");
    expect(reuse_distance(false, 16384U, 256U, 128U) == 127U, "default: 127 row blocks between the two reads");
    expect(reuse_distance(true, 2048U, 256U, 64U) == 0U, "raster N = 64: back to back");
}

// ---- 2. BF16 -----------------------------------------------------------------------------------------------------

std::uint32_t bits(float v) { return std::bit_cast<std::uint32_t>(v); }
float from_bits(std::uint32_t b) { return std::bit_cast<float>(b); }
// router_fast::bf16_bits (finite x): round to nearest even.
std::uint32_t bf16_bits(float x) {
    const std::uint32_t b = bits(x);
    return (b + 0x7fffU + ((b >> 16U) & 1U)) >> 16U;
}
float bf16_value(std::uint32_t h) { return from_bits(h << 16U); }
float bf16_round(float x) { return bf16_value(bf16_bits(x)); }

void bf16() {
    expect(bf16_bits(1.0F) == 0x3f80U, "1.0");
    expect(bf16_bits(from_bits(0x3f808000U)) == 0x3f80U, "tie to even (down)");
    expect(bf16_bits(from_bits(0x3f818000U)) == 0x3f82U, "tie to even (up)");
    expect(bf16_bits(from_bits(0x3f808001U)) == 0x3f81U, "above tie rounds up");
    expect(bf16_bits(from_bits(0x3fff8000U)) == 0x4000U, "carry into exponent");
    expect(bf16_bits(-0.0F) == 0x8000U && bf16_bits(0.0F) == 0U, "signed zero");
    expect(bf16_bits(from_bits(0xbf80ffffU)) == 0xbf81U, "negative rounds by magnitude");
    std::mt19937 rng(7U);
    std::normal_distribution<float> normal(0.0F, 0.02F);
    double worst = 0.0;
    for (int i = 0; i < 200000; ++i) {
        const float w = normal(rng);
        const std::uint32_t h = bf16_bits(w);
        const std::uint32_t m = bf16_bits(w - bf16_value(h));
        const double rebuilt = static_cast<double>(bf16_value(h)) + static_cast<double>(bf16_value(m));
        if (w != 0.0F) worst = std::max(worst, std::fabs(rebuilt - static_cast<double>(w)) / std::fabs(static_cast<double>(w)));
        const float exact = bf16_value(h);  // a BF16-exact weight: its m term is +0
        const std::uint32_t m0 = bf16_bits(exact - bf16_value(bf16_bits(exact)));
        if (m0 != 0U) { expect(false, "BF16-exact weight has m = +0"); break; }
    }
    expect(worst <= std::ldexp(1.0, -17), "h + m within 2^-17 relative");
}

// ---- 3. Numerics -------------------------------------------------------------------------------------------------

constexpr std::uint32_t kHidden = 2048U, kExperts = 256U, kTopK = 8U;

struct Problem {
    std::vector<float> x;  // rows x hidden, BF16 values
    std::vector<float> w;  // experts x hidden, FP32
};
Problem make(std::uint32_t rows, bool bf16_weights, std::uint32_t seed) {
    Problem p;
    std::mt19937 rng(seed);
    std::normal_distribution<float> unit(0.0F, 1.0F), weight(0.0F, 0.02F);
    p.x.resize(static_cast<std::size_t>(rows) * kHidden);
    for (std::size_t i = 0; i < p.x.size(); ++i) {
        // Normalised hidden rows with a few outlier channels (as after the router input RMSNorm).
        const float scale = (i % kHidden) % 97U == 3U ? 12.0F : 1.0F;
        p.x[i] = bf16_round(unit(rng) * scale);
    }
    p.w.resize(static_cast<std::size_t>(kExperts) * kHidden);
    for (auto& v : p.w) v = bf16_weights ? bf16_round(weight(rng)) : weight(rng);
    return p;
}

// lanes_tiles_moe_route_logits_kernel: fused FMA chain ascending from feature zero, FP32.
float chain(const float* x, const float* w) {
    float sum = 0.0F;
    for (std::uint32_t k = 0; k < kHidden; ++k) sum = std::fmaf(x[k], w[k], sum);
    return sum;
}
// The WMMA model: for each K16 plane (ascending) and each term (h, then m), the 16 exact products summed and rounded
// once into the FP32 accumulator. Form: 0 one term (h only), 1 two terms (h, m), 2 BF16 logit (negative control).
float wmma(const float* x, const float* w, int terms, bool bf16_logit) {
    float acc = 0.0F;
    for (std::uint32_t k0 = 0; k0 < kHidden; k0 += 16U)
        for (int s = 0; s < terms; ++s) {
            double plane = 0.0;
            for (std::uint32_t k = k0; k < k0 + 16U; ++k) {
                const float h = bf16_round(w[k]);
                const float term = s == 0 ? h : bf16_round(w[k] - h);
                plane += static_cast<double>(x[k]) * static_cast<double>(term);  // BF16 x BF16: exact in double
            }
            acc = static_cast<float>(static_cast<double>(acc) + plane);
        }
    return bf16_logit ? bf16_round(acc) : acc;
}
double magnitude(const float* x, const float* w) {
    double s = 0.0;
    for (std::uint32_t k = 0; k < kHidden; ++k) s += std::fabs(static_cast<double>(x[k]) * static_cast<double>(w[k]));
    return s;
}
std::vector<std::uint32_t> top(const std::vector<float>& logits) {
    std::vector<std::uint32_t> id(logits.size());
    std::iota(id.begin(), id.end(), 0U);
    std::stable_sort(id.begin(), id.end(), [&](std::uint32_t a, std::uint32_t b) { return logits[a] > logits[b]; });
    id.resize(kTopK);
    std::sort(id.begin(), id.end());
    return id;
}

struct Score {
    double worst = 0.0;  // max |logit - chain| / sum |x w|
    std::uint32_t decided = 0, agree = 0;
};
Score score(const Problem& p, std::uint32_t rows, int terms, bool bf16_logit) {
    Score s;
    std::vector<float> ref(kExperts), got(kExperts);
    for (std::uint32_t r = 0; r < rows; ++r) {
        const float* x = p.x.data() + static_cast<std::size_t>(r) * kHidden;
        double bound = 0.0;
        for (std::uint32_t e = 0; e < kExperts; ++e) {
            const float* w = p.w.data() + static_cast<std::size_t>(e) * kHidden;
            ref[e] = chain(x, w);
            got[e] = wmma(x, w, terms, bf16_logit);
            const double mag = magnitude(x, w);
            const double err = std::fabs(static_cast<double>(got[e]) - static_cast<double>(ref[e]));
            s.worst = std::max(s.worst, err / mag);
            bound = std::max(bound, 1e-5 * mag);
        }
        std::vector<float> sorted(ref);
        std::sort(sorted.begin(), sorted.end(), [](float a, float b) { return a > b; });
        if (static_cast<double>(sorted[kTopK - 1U]) - static_cast<double>(sorted[kTopK]) <= 2.0 * bound) continue;  // a near tie
        ++s.decided;
        s.agree += top(ref) == top(got) ? 1U : 0U;
    }
    return s;
}

void numerics() {
    constexpr std::uint32_t rows = 96U;
    const auto exact_w = make(rows, true, 11U), float_w = make(rows, false, 12U);
    const auto one = score(exact_w, rows, 1, false), two = score(float_w, rows, 2, false);
    std::printf("one-term (BF16-exact router): max err / sum|xw| = %.3g, top-8 %u / %u decided rows\n", one.worst, one.agree, one.decided);
    std::printf("two-term (FP32 router):       max err / sum|xw| = %.3g, top-8 %u / %u decided rows\n", two.worst, two.agree, two.decided);
    expect(one.worst < 1e-5, "one-term error < 1e-5 of sum |x w|");
    expect(two.worst < 1e-5, "two-term error < 1e-5 of sum |x w|");
    expect(one.decided > rows * 3U / 4U && one.agree == one.decided, "one-term top-8 agree on decided rows");
    expect(two.decided > rows * 3U / 4U && two.agree == two.decided, "two-term top-8 agree on decided rows");
    // Negative controls: each must exceed the tolerance.
    const auto h_only = score(float_w, rows, 1, false), bf16_logits = score(exact_w, rows, 1, true);
    std::printf("negative: h only on FP32 router = %.3g, BF16 logits = %.3g\n", h_only.worst, bf16_logits.worst);
    expect(h_only.worst > 1e-5, "negative control: dropping the m term on an FP32 router exceeds the tolerance");
    expect(bf16_logits.worst > 1e-5, "negative control: BF16 logits exceed the tolerance");
    // Edge shapes: a single row and a 17-row (partial tile) call use the same per-logit arithmetic.
    const auto edge = make(17U, true, 13U);
    expect(score(edge, 1U, 1, false).worst < 1e-5 && score(edge, 17U, 1, false).worst < 1e-5, "edge row counts");
}

// ---- 4. Identity -------------------------------------------------------------------------------------------------

void identity() {
    namespace sx = strix;
    const auto base = sx::DecodeNumericalProfile::exact_v5;
    const sx::NumericalProfilePair plain{base, base, 0U}, router{base, base, sx::kFastPrefillCapRouter},
        f16{base, base, sx::kFastPrefillCapF16}, both{base, base, sx::kFastPrefillCapF16 | sx::kFastPrefillCapRouter};
    expect(sx::numerical_profile_pair_admitted(router), "router bit admitted alone");
    expect(sx::numerical_profile_pair_admitted(both), "router bit admitted with the FP16 families");
    expect((sx::kFastPrefillCapWmma & sx::kFastPrefillCapRouter) != 0U, "router bit rides the catalog mask");
    expect((sx::kFastPrefillCapabilityRoute & sx::kFastPrefillCapRouter) != 0U, "router bit is a capability route component");
    const std::uint32_t others = sx::kFastPrefillKnown | sx::kFastPrefillMoeKQuant | sx::kFastPrefillCapabilityMoe | sx::kFastPrefillCapF16 |
        sx::kFastPrefillCapQ8Bf16 | sx::kFastPrefillCapHcDownI8 | sx::kFastPrefillCapHcInjectNorm | sx::kFastPrefillCapTailMask32 |
        sx::kFastPrefillMoeW4a4 | sx::kFastPrefillQsaEightHeads | sx::kFastPrefillMoeH32Image;
    expect((others & sx::kFastPrefillCapRouter) == 0U && std::popcount(sx::kFastPrefillCapRouter) == 1, "router bit is free");
    const auto id_plain = sx::numerical_profile_pair_identity(plain), id_router = sx::numerical_profile_pair_identity(router);
    expect(id_plain == sx::numerical_profile_identity(base), "plain pair keeps the profile identity");
    expect(id_router != id_plain, "router bit has its own identity");
    expect(sx::numerical_profile_pair_identity(both) != sx::numerical_profile_pair_identity(f16), "router bit distinguishes the FP16 set");
    // Not a fast-prefill-profile component: refused on a fast prefill profile pair (admitted without the bit).
    expect(sx::numerical_profile_pair_admitted({sx::DecodeNumericalProfile::fast_prefill_f16wmma_v1,
               sx::DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_q5k_a8_gateup_dense_a8_v1, sx::kFastPrefillAll}),
        "fast prefill pair admitted without the router capability bit");
    expect(!sx::numerical_profile_pair_admitted({sx::DecodeNumericalProfile::fast_prefill_f16wmma_v1,
               sx::DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_q5k_a8_gateup_dense_a8_v1, sx::kFastPrefillAll | sx::kFastPrefillCapRouter}),
        "router capability bit is not a fast prefill profile component");
}

}  // namespace

int main() {
    mapping();
    bf16();
    numerics();
    identity();
    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("router_wmma_tiles_host_test: all checks passed\n");
    return 0;
}
