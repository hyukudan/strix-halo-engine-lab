// EXACT screened LM head (src/core/screened_head.hpp), CPU: plane builder and the bound that makes the screen exact.
// For random, adversarial and degenerate rows / activations the test emulates the incumbent head (FP32 sums in several
// summation orders, FMA and non-FMA, then bf16 + softcap and the first-max picker) and checks
//   1. every incumbent logit lies in [L_i, U_i] of the screen (the invariant);
//   2. the candidate set G(U_i) >= G(max L) contains every row tied with the true argmax, so the candidate pick equals
//      the full pick (token and status);
//   3. whenever the overflow / non-finite guard passes, every incumbent logit is finite.
// It prints the mean candidate counts (the screen's tightness) for Gaussian-like and peaked rows.
#include "core/kernel_shared_memory_grants.hpp"
#include "core/screened_head.hpp"
#include "core/screened_head_plan.hpp"
#include "core/screened_sampled_head.hpp"
#include "strix/serve/packed_head_width.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <span>
#include <thread>
#include <vector>

namespace {

namespace sh = strix::core::screened_head;
using strix::weight::scalar_float::bf16_encode;
using strix::weight::scalar_float::bf16_round;

int failures = 0;
void expect(bool ok, const char* what, unsigned a = 0, unsigned b = 0) {
    if (ok) return;
    ++failures;
    if (failures <= 20) std::fprintf(stderr, "FAIL: %s (%u, %u)\n", what, a, b);
}

void shared_memory_grants_tests() {
    strix::core::KernelSharedMemoryGrants grants;
    unsigned calls = 0;
    const auto set = [&](std::size_t) { ++calls; return 0; };
    expect(grants.ensure(0, 65536U, set) == 0 && calls == 1U, "first device needs its own grant");
    expect(grants.ensure(1, 65536U, set) == 0 && calls == 2U, "second device needs its own grant");
    expect(grants.ensure(0, 57344U, set) == 0 && calls == 2U, "smaller request keeps the larger grant");
    const auto fail = [&](std::size_t) { ++calls; return 1; };
    expect(grants.ensure(0, 73728U, fail) == 1 && calls == 3U, "grant failure is propagated");
    expect(grants.ensure(0, 73728U, set) == 0 && calls == 4U, "failed grant can be retried");
    expect(grants.ensure(0, 73728U, set) == 0 && calls == 4U, "successful grant is cached");

    std::atomic<std::size_t> applied{};
    std::atomic<bool> monotonic{true};
    const auto apply = [&](std::size_t bytes) {
        if (applied.exchange(bytes) >= bytes) monotonic = false;
        return 0;
    };
    {
        std::array<std::jthread, 8> threads;
        for (std::size_t i = 0; i < threads.size(); ++i)
            threads[i] = std::jthread([&, i] {
                for (std::size_t j = 0; j < 128U; ++j)
                    grants.ensure(2, 49153U + ((11U * j + 37U * i) % 128U), apply);
            });
    }
    expect(monotonic && applied == 49280U, "concurrent grants leave the largest applied limit");
}

constexpr float kCap = 30.0F;

float butterfly(float* lane) {
    for (unsigned m = 16U; m > 0U; m >>= 1U) {
        float next[32];
        for (unsigned l = 0; l < 32U; ++l) next[l] = lane[l] + lane[l ^ m];
        std::memcpy(lane, next, sizeof next);
    }
    return lane[0];
}

float pairwise(const float* w, const float* x, unsigned n) {
    if (n == 1U) return w[0] * x[0];
    const unsigned h = n / 2U;
    return pairwise(w, x, h) + pairwise(w + h, x + h, n - h);
}

constexpr unsigned kOrders = 5U;
// The incumbent's dot product in several summation forms (any form is inside the bound).
float incumbent_dot(unsigned order, const float* w, const float* x, unsigned n) {
    float acc = 0.0F;
    switch (order) {
    case 0: for (unsigned k = 0; k < n; ++k) acc = std::fma(w[k], x[k], acc); return acc;
    case 1: for (unsigned k = 0; k < n; ++k) { const volatile float p = w[k] * x[k]; acc = acc + p; } return acc;
    case 2: for (unsigned k = n; k-- > 0U;) acc = std::fma(w[k], x[k], acc); return acc;
    case 3: {  // the device tight row: 32 lanes, 16-element chunks round-robin, butterfly
        float lane[32] = {};
        for (unsigned l = 0; l < 32U; ++l)
            for (unsigned c = l; c < n / 16U; c += 32U)
                for (unsigned e = 0; e < 16U; ++e) { const volatile float p = w[c * 16U + e] * x[c * 16U + e]; lane[l] = lane[l] + p; }
        return butterfly(lane);
    }
    default: return pairwise(w, x, n);
    }
}

// Pass 1 as the device computes it (unit of 8, inner FMA chain, scale FMA, lanes, butterfly).
float plane_dot(const sh::Plane& plane, unsigned row, const float* x) {
    float lane[32] = {};
    const unsigned units = plane.layout.width / sh::kUnit;
    for (unsigned l = 0; l < 32U; ++l)
        for (unsigned u = l; u < units; u += 32U) {
            float inner = 0.0F;
            for (unsigned j = 0; j < sh::kUnit; ++j) {
                const unsigned k = u * sh::kUnit + j;
                inner = std::fma(static_cast<float>(sh::plane_code(plane, row, k)), x[k], inner);
            }
            lane[l] = std::fma(sh::plane_scale(plane, row, u * sh::kUnit / sh::kGroup), inner, lane[l]);
        }
    return butterfly(lane);
}

struct Scenario {
    const char* name;
    unsigned rows, width;
    float weight_sigma, x_sigma;
    float planted_cos;    // > 0: one row is aligned with x with this cosine
    bool duplicates;      // copy a few rows (exact ties) and one-bit perturbed copies (near ties)
    bool zero_rows;
    float x_scale;        // multiplies x after generation
};

struct Stats { double max_ratio = 0; double candidates = 0; unsigned runs = 0, fallbacks = 0, guarded_finite_checks = 0; };

void run(const Scenario& sc, unsigned bits, unsigned seed, Stats& stats) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> gauss(0.0F, 1.0F);
    const unsigned n = sc.rows, k = sc.width;
    std::vector<float> x(k);
    for (auto& v : x) v = gauss(rng) * sc.x_sigma * sc.x_scale;
    std::vector<std::uint16_t> w(std::size_t{n} * k);
    for (auto& v : w) v = bf16_encode(gauss(rng) * sc.weight_sigma);
    if (sc.planted_cos > 0.0F) {
        double xn = 0.0, wn = 0.0;
        for (float v : x) xn += static_cast<double>(v) * v;
        for (unsigned e = 0; e < k; ++e) wn += std::pow(strix::weight::scalar_float::u2f(std::uint32_t{w[5U * k + e]} << 16U), 2.0);
        const float a = static_cast<float>(sc.planted_cos * std::sqrt(wn) / std::sqrt(xn));
        for (unsigned e = 0; e < k; ++e)
            w[7U * k + e] = bf16_encode(strix::weight::scalar_float::u2f(std::uint32_t{w[5U * k + e]} << 16U) * std::sqrt(1.0F - sc.planted_cos * sc.planted_cos) +
                                          a * x[e] / std::max(sc.x_scale, 1e-30F) * sc.x_scale);
    }
    if (sc.duplicates) {
        for (unsigned i = 0; i < 6U && 20U + 3U * i < n; ++i) {
            std::copy_n(w.data() + std::size_t{7U} * k, k, w.data() + std::size_t{20U + 3U * i} * k);       // exact ties
            std::copy_n(w.data() + std::size_t{7U} * k, k, w.data() + std::size_t{21U + 3U * i} * k);
            w[std::size_t{21U + 3U * i} * k + (13U * i) % k] ^= 1U;                                              // near tie
        }
    }
    if (sc.zero_rows)
        for (unsigned i = 40U; i < 44U && i < n; ++i) std::fill_n(w.data() + std::size_t{i} * k, k, std::uint16_t{0});

    const auto plane = sh::build_plane(w, k, n, bits);
    expect(plane.usable, "plane usable");
    const auto bound = sh::make_bound(k);
    const float nx = sh::inflated_norm(x, bound);
    const bool guard = sh::guard_ok(nx, plane.max_amplitude);

    std::vector<float> row(k), y(n), yhat(n), g(n), lo(n), hi(n);
    std::vector<float> wf(k);
    ++stats.runs;
    for (unsigned order = 0; order < kOrders; ++order) {
        for (unsigned i = 0; i < n; ++i) {
            for (unsigned e = 0; e < k; ++e) wf[e] = strix::weight::scalar_float::u2f(std::uint32_t{w[std::size_t{i} * k + e]} << 16U);
            y[i] = incumbent_dot(order, wf.data(), x.data(), k);
            g[i] = sh::softcap_g(y[i], kCap);
        }
        const auto full = sh::pick_reference(g);
        if (guard) {
            ++stats.guarded_finite_checks;
            for (unsigned i = 0; i < n; ++i) expect(std::isfinite(y[i]) && std::isfinite(g[i]), "guard passed but logit non-finite", i, order);
            expect(full.status == 0U, "guard passed but status != 0", full.status, order);
        } else {
            if (order == 0U) ++stats.fallbacks;
            continue;  // the device runs the incumbent on all rows
        }
        float lstar = -std::numeric_limits<float>::infinity();
        for (unsigned i = 0; i < n; ++i) {
            yhat[i] = plane_dot(plane, i, x.data());
            const float e = sh::error_bound(nx, plane.residual[i], plane.amplitude[i], bound);
            sh::interval(yhat[i], e, lo[i], hi[i]);
            expect(lo[i] <= y[i] && y[i] <= hi[i], "incumbent logit outside [L, U]", i, order);
            if (e > 0.0F) stats.max_ratio = std::max(stats.max_ratio, static_cast<double>(std::fabs(y[i] - yhat[i])) / e);
            lstar = std::max(lstar, lo[i]);
        }
        const float threshold = sh::softcap_g(lstar, kCap);
        std::vector<std::uint32_t> ids;
        std::vector<float> cand;
        for (unsigned i = 0; i < n; ++i)
            if (sh::softcap_g(hi[i], kCap) >= threshold) { ids.push_back(i); cand.push_back(g[i]); }
        const auto screened = sh::pick_reference(cand, ids);
        expect(screened.token == full.token && screened.status == full.status, "candidate pick differs", screened.token, full.token);
        expect(std::find(ids.begin(), ids.end(), full.token) != ids.end(), "argmax not a candidate", full.token, order);
        for (unsigned i = 0; i < n; ++i)  // every row tied with the max is a candidate
            if (g[i] == g[full.token] && std::find(ids.begin(), ids.end(), i) == ids.end()) expect(false, "tied row dropped", i, order);
        if (order == 0U) stats.candidates += static_cast<double>(ids.size());
    }
}

void softcap_monotone_host() {
    for (const float cap : {30.0F, 1.0F, 0.37F, 100.0F}) {
        std::vector<std::pair<float, float>> v;
        for (std::uint32_t b = 0; b < 65536U; ++b) {
            const float f = strix::weight::scalar_float::u2f(b << 16U);
            if (!std::isfinite(f)) continue;
            v.emplace_back(f, sh::softcap_g(f, cap));
        }
        std::sort(v.begin(), v.end());
        for (std::size_t i = 1; i < v.size(); ++i)
            if (v[i].first > v[i - 1].first) expect(v[i].second >= v[i - 1].second, "host softcap not monotone", static_cast<unsigned>(i));
    }
}

void rescore_plan_tests() {
    namespace plan = strix::core::screened_head_plan;
    // The order key is monotone over every non-NaN float (bf16 grid, both zeros, both infinities).
    std::vector<float> grid;
    for (std::uint32_t b = 0; b < 65536U; ++b) {
        const float f = strix::weight::scalar_float::u2f(b << 16U);
        if (!std::isnan(f)) grid.push_back(f);
    }
    std::sort(grid.begin(), grid.end());
    for (std::size_t i = 1; i < grid.size(); ++i)
        if (grid[i] > grid[i - 1]) expect(plan::order_key(grid[i]) > plan::order_key(grid[i - 1]), "order key monotone");
    const float negative_nan = std::bit_cast<float>(0xffc00000U);
    const float positive_nan = std::bit_cast<float>(0x7fc12345U);
    const float signaling_nan = std::bit_cast<float>(0x7f800001U);
    const float infinity = std::numeric_limits<float>::infinity();
    const float mixed[] = {negative_nan, 1.0F, positive_nan, signaling_nan, infinity};
    const auto nan_cutoff = plan::rescore_threshold(mixed, 1U);
    unsigned selected_nans = 0U;
    for (float v : mixed) selected_nans += plan::order_key(v) >= nan_cutoff ? 1U : 0U;
    expect(plan::order_key(negative_nan) == plan::order_key(positive_nan) &&
               plan::order_key(positive_nan) == plan::order_key(signaling_nan) &&
               plan::order_key(negative_nan) > plan::order_key(infinity),
           "NaN signs and payloads share the highest key");
    expect(selected_nans == 3U, "all NaNs selected at k=1, overflowing a capacity of two", selected_nans);
    const float zeros[] = {-0.0F, 0.0F, -1.0F};
    expect(plan::order_key(zeros[0]) == plan::order_key(zeros[1]) &&
               plan::order_key(zeros[0]) >= plan::rescore_threshold(zeros, 1U),
           "signed zeros share the numeric tie at k=1");
    // The threshold selects the exact top-k plus the rows sharing the k-th key's 24-bit prefix, never fewer than k.
    std::mt19937 rng(11U);
    std::normal_distribution<float> normal(0.0F, 3.0F);
    for (const unsigned k : {1U, 2U, 64U, 300U}) {
        for (unsigned trial = 0; trial < 4U; ++trial) {
            std::vector<float> s(5003U);
            for (auto& v : s) v = normal(rng);
            if (trial == 1U) std::fill(s.begin() + 100, s.begin() + 900, s[0]);  // a block of equal scores
            if (trial == 2U) s[17] = std::numeric_limits<float>::quiet_NaN();    // NaN: the largest key
            const auto t = plan::rescore_threshold(s, k);
            expect((t & 0xffU) == 0U, "threshold low byte clear", t);
            std::vector<std::uint32_t> keys(s.size());
            std::transform(s.begin(), s.end(), keys.begin(), [](float v) { return plan::order_key(v); });
            std::vector<std::uint32_t> sorted = keys;
            std::sort(sorted.begin(), sorted.end(), std::greater<>{});
            expect(t == (sorted[k - 1U] & ~0xffU), "threshold = k-th key prefix", t, sorted[k - 1U]);
            unsigned selected = 0U, above = 0U;
            for (const auto key : keys) {
                selected += key >= t ? 1U : 0U;
                above += key > sorted[k - 1U] ? 1U : 0U;
            }
            expect(selected >= k && above < k, "selection holds the exact top-k", selected, above);
            for (const auto key : keys)
                if (key >= t) expect((key >> 8U) >= (sorted[k - 1U] >> 8U), "selected rows share or pass the prefix");
        }
    }
    expect(plan::rescore_threshold(std::vector<float>(40U, 1.0F), 64U) == 0U, "fewer rows than k: every row");
    // Scratch layout: 256-byte parts, the cleared prefix ends where the ids start.
    const auto l = plan::rescore_layout(200058U, plan::kCapacity, 16U);
    expect(l.hist % 256U == 0U && l.ids % 256U == 0U && l.y % 256U == 0U && l.cleared == l.ids, "rescore layout parts");
    expect(l.hist >= 16U * sizeof(plan::RescoreState) && l.bytes >= l.y + 16U * 200058U * 4U, "rescore layout sizes");
    expect(plan::rescore_blocks(200058U) == 98U && plan::rescore_blocks(1U) == 1U &&
               plan::rescore_blocks(1U << 30U) == 128U,
           "rescore blocks");
    constexpr unsigned huge = std::numeric_limits<unsigned>::max();
    expect(plan::rescore_blocks(huge) == 128U, "histogram grid rounds without wrap");
    // Resident binding defaults: a valid k / capacity pair of the launch contract; at a 200k-row head the scratch of
    // every lane fits (~0.8 MB each) and the cleared prefix is the state + two digit histograms per lane.
    static_assert(plan::kRescoreResidentK >= 1U && plan::kRescoreResidentK <= plan::kRescoreMaxK);
    static_assert(plan::kRescoreResidentCapacity >= plan::kRescoreResidentK &&
                  plan::kRescoreResidentCapacity <= plan::kCapacity);
    const auto resident = plan::rescore_layout(200064U, plan::kRescoreResidentCapacity, plan::kMaxRescoreLanes);
    expect(resident.bytes != 0U && resident.bytes < (std::size_t{32} << 20U), "resident scratch of 32 lanes < 32 MiB");
    expect(resident.cleared == resident.ids &&
               resident.cleared - resident.hist == std::size_t{plan::kMaxRescoreLanes} * 2U * plan::kRescoreBins * 4U,
           "resident rescore cleared prefix");
    // Host storage stands in for device ranges. Put lane 1 at a scratch-aligned address.
    alignas(256) static std::uint8_t scratch[plan::rescore_layout(32U, 16U, 2U).bytes];
    alignas(256) static std::uint16_t weights[32U * 16U];
    alignas(256) static float x[128];
    alignas(256) static float scores[128];
    const plan::RescoreLaunch ok{{weights, 32U, 16U, 30.0F}, x, scores, scratch, 2U, 64U, 64U, 4U, 16U, 64U,
                                 sizeof(scratch)};
    expect(plan::rescore_launch_valid(ok), "valid rescore launch");
    auto bad = ok;
    bad.k = 0U;
    expect(!plan::rescore_launch_valid(bad), "k 0");
    bad = ok;
    bad.capacity = 3U;
    expect(!plan::rescore_launch_valid(bad), "capacity < k");
    bad = ok;
    bad.head.softcap = 0.0F;
    expect(!plan::rescore_launch_valid(bad), "softcap 0");
    bad = ok;
    bad.pitch = 31U;
    expect(!plan::rescore_launch_valid(bad), "pitch < rows");
    bad = ok;
    bad.x_stride = 6U;
    expect(!plan::rescore_launch_valid(bad), "x stride < width");
    bad = ok;
    for (unsigned width : {8U, 20U}) {
        bad.head.width = width;
        expect(!plan::rescore_launch_valid(bad), "width leaves a mapped BF16 tail", width);
    }
    bad = ok;
    bad.head.rows = huge;
    bad.pitch = huge;
    expect(!plan::rescore_launch_valid(bad), "row loops and all-row mapping cannot wrap");
    bad = ok;
    bad.pass2_blocks = huge / 128U + 1U;
    expect(!plan::rescore_launch_valid(bad), "pass-2 grid must fit the 32-bit work-item limit");
    bad = ok;
    bad.scratch = scratch + 16;
    expect(!plan::rescore_launch_valid(bad), "scratch alignment");
    bad = ok;
    --bad.scratch_bytes;
    expect(!plan::rescore_launch_valid(bad), "undersized scratch");
    for (const void* overlap : {static_cast<const void*>(scores + 64), static_cast<const void*>(x + 64),
                                static_cast<const void*>(weights)}) {
        bad = ok;
        bad.scratch = reinterpret_cast<std::uint8_t*>(const_cast<void*>(overlap));
        expect(!plan::rescore_launch_valid(bad), "scratch overlaps a live input or score lane");
    }
    bad = ok;
    bad.scratch = reinterpret_cast<std::uint8_t*>(std::numeric_limits<std::uintptr_t>::max() & ~std::uintptr_t{255});
    expect(!plan::rescore_launch_valid(bad), "scratch address range cannot wrap");
    // The score image is rewritten in place: it may not reach the weights or the activations. One arena so adjacency is
    // a deliberate address: weights [0, 1024), activations [1024, 1344) (lane 1 at 64 floats, 16 wide).
    alignas(256) static std::uint8_t arena[4096];
    bad = ok;
    bad.scores = reinterpret_cast<float*>(weights);
    expect(!plan::rescore_launch_valid(bad), "scores over the weights");
    bad = ok;
    bad.scores = x;
    expect(!plan::rescore_launch_valid(bad), "scores over the activations");
    auto near = ok;
    near.head.weights = reinterpret_cast<const std::uint16_t*>(arena);
    near.scores = reinterpret_cast<float*>(arena + 1024);
    expect(plan::rescore_launch_valid(near), "scores starting where the weights end");
    near.scores = reinterpret_cast<float*>(arena + 1020);
    expect(!plan::rescore_launch_valid(near), "scores on the last weight bytes");
    near = ok;
    near.x = reinterpret_cast<const float*>(arena + 1024);
    near.scores = reinterpret_cast<float*>(arena + 1344);
    expect(plan::rescore_launch_valid(near), "scores starting where the activations end");
    near.scores = reinterpret_cast<float*>(arena + 1340);
    expect(!plan::rescore_launch_valid(near), "scores on the last activation");
}

void builder_tests() {
    expect(sh::plane_layout(2304U, 4U).row_bytes == 1296U, "layout 2304x4");
    expect(sh::plane_layout(2304U, 2U).row_bytes == 720U, "layout 2304x2");
    expect(sh::plane_layout(2304U, 8U).row_bytes == 2448U, "layout 2304x8");
    expect(sh::plane_layout(4096U, 8U).row_bytes % 2048U != 0U, "pitch never a 2 KiB multiple");
    for (unsigned width : {32U, 64U, 128U, 256U, 1024U, 2048U, 4096U, 6144U, 8192U})
        for (unsigned bits : {2U, 4U, 6U, 8U}) {
            const auto l = sh::plane_layout(width, bits);
            expect(l.row_bytes % 16U == 0U && l.row_bytes % 2048U != 0U, "layout pitch rule", width, bits);
        }
    expect(!sh::layout_supported(100U, 4U) && !sh::layout_supported(64U, 5U) && !sh::layout_supported(0U, 4U), "unsupported shapes");
    std::mt19937 rng(3);
    std::normal_distribution<float> gauss(0.0F, 0.05F);
    const unsigned rows = 50U, k = 96U;
    std::vector<std::uint16_t> w(std::size_t{rows} * k);
    for (auto& v : w) v = bf16_encode(gauss(rng));
    for (unsigned bits : {2U, 4U, 6U, 8U}) {
        const auto plane = sh::build_plane(w, k, rows, bits);
        expect(plane.usable && plane.rows == rows && plane.data.size() == rows * plane.layout.row_bytes, "plane shape");
        for (unsigned r = 0; r < rows; ++r) {
            long double d2 = 0.0L, w2 = 0.0L, h2 = 0.0L;
            for (unsigned e = 0; e < k; ++e) {
                const float wf = strix::weight::scalar_float::u2f(std::uint32_t{w[std::size_t{r} * k + e]} << 16U);
                const float wh = sh::plane_element(plane, r, e);
                d2 += static_cast<long double>(wf - wh) * (wf - wh);
                w2 += static_cast<long double>(wf) * wf;
                h2 += static_cast<long double>(wh) * wh;
                const float s = sh::plane_scale(plane, r, e / sh::kGroup);
                expect(std::fabs(wf - wh) <= 1.0001F * s, "code error beyond one step", r, e);
            }
            expect(static_cast<long double>(plane.residual[r]) >= std::sqrt(d2), "R rounded up", r, bits);
            expect(static_cast<long double>(plane.amplitude[r]) >= std::sqrt(w2) + std::sqrt(h2), "A rounded up", r, bits);
        }
        for (unsigned threads : {2U, 3U, 7U, 64U}) {  // rows built concurrently: the same bytes and norms
            const auto split = sh::build_plane(w, k, rows, bits, threads);
            expect(split.usable && split.data == plane.data && split.residual == plane.residual &&
                       split.amplitude == plane.amplitude && split.max_amplitude == plane.max_amplitude,
                   "threaded plane == one-thread plane", threads, bits);
        }
    }
    auto bad = w;
    bad[17] = 0x7f80U;  // +inf
    expect(!sh::build_plane(bad, k, rows, 4U).usable, "non-finite weight -> plane unusable");
    expect(!sh::build_plane(bad, k, rows, 4U, 3U).usable, "non-finite weight -> plane unusable (threads)");
    bad[17] = 0x7fc0U;  // NaN
    expect(!sh::build_plane(bad, k, rows, 8U).usable, "NaN weight -> plane unusable");
    expect(!sh::build_plane(w, 100U, rows, 4U).usable, "unsupported width -> unusable");
    // The picker reference: ties to the lowest token, zeros equal, non-finite flagged.
    const float logits[] = {1.0F, 3.0F, 3.0F, -0.0F, 3.0F};
    expect(sh::pick_reference(logits).token == 1U && sh::pick_reference(logits).status == 0U, "tie -> lowest token");
    const float zeros[] = {0.0F, -0.0F};
    expect(sh::pick_reference(zeros).token == 0U, "zeros are equal");
    const float nanv[] = {std::numeric_limits<float>::quiet_NaN(), 2.0F};
    expect(sh::pick_reference(nanv).token == 1U && sh::pick_reference(nanv).status == 1U, "non-finite sets bit0");
    // Guard: non-finite x and overflow-prone x fall back.
    const auto b = sh::make_bound(k);
    std::vector<float> xs(k, 1.0F);
    expect(sh::guard_ok(sh::inflated_norm(xs, b), 1.0F), "guard passes on a unit-scale activation");
    xs[3] = std::numeric_limits<float>::quiet_NaN();
    expect(!sh::guard_ok(sh::inflated_norm(xs, b), 1.0F), "NaN x -> fallback");
    xs[3] = std::numeric_limits<float>::infinity();
    expect(!sh::guard_ok(sh::inflated_norm(xs, b), 1.0F), "inf x -> fallback");
    std::fill(xs.begin(), xs.end(), 1.0e19F);
    expect(!sh::guard_ok(sh::inflated_norm(xs, b), 1.0F), "x^2 overflow -> fallback");
    std::fill(xs.begin(), xs.end(), 1.0e-30F);
    expect(sh::guard_ok(sh::inflated_norm(xs, b), 1.0F) && sh::inflated_norm(xs, b) > 1.0e-30F * 9.0F, "tiny x keeps a sound norm floor");
}

// The pass-1 schedule (screened_head_plan: row tiles, one-wave grid, lane groups folded into the block index) computes
// every (row, lane) bound exactly once, for every lane count the resident screen admits, any grid cap and any resident
// count, including clipped tail tiles. The device bodies walk exactly this loop.
void pass1_schedule_tests() {
    namespace plan = strix::core::screened_head_plan;
    expect(plan::pass1_tile_rows(1U, 2U) == 1U && plan::pass1_tile_rows(2U, 2U) == 1U &&
               plan::pass1_tile_rows(4U, 2U) == 2U && plan::pass1_tile_rows(8U, 2U) == 2U,
           "register-limited row tile preserves smaller groups");
    expect(plan::pass1_tile_rows(1U) == 1U && plan::pass1_tile_rows(2U) == 1U && plan::pass1_tile_rows(4U) == 2U &&
               plan::pass1_tile_rows(8U) == 4U,
           "tile rows 1, 1, 2, 4 for 1, 2, 4, 8 lanes per group");
    expect(plan::pass1_blocks(1504U, 0U, 1U) == 1504U && plan::pass1_blocks(1504U, 1504U, 1U) == 1504U,
           "one lane keeps the owner's grid");
    expect(plan::pass1_blocks(1504U, 376U, 1U) == 376U, "eight lanes: one wave of resident blocks");
    expect(plan::pass1_blocks(1504U, 375U, 4U) == 372U && plan::pass1_blocks(1504U, 3U, 4U) == 4U &&
               plan::pass1_blocks(2U, 0U, 4U) == 4U,
           "whole lane groups, at least one block per group");
    const unsigned row_counts[] = {1U, 3U, 7U, 64U, 1001U, 20011U};
    const unsigned residents[] = {0U, 3U, 376U, 564U, 1128U, 1504U};
    const std::size_t limits[] = {48U * 1024U, 227U * 1024U};
    for (const std::size_t limit : limits)
        for (unsigned lanes = 1U; lanes <= plan::kMaxLanes; ++lanes) {
            const unsigned per_group = plan::pass1_lanes(2304U, lanes, limit);
            const unsigned groups = plan::pass1_groups(lanes, per_group);
            expect(per_group != 0U && plan::pass1_lanes_valid(per_group, lanes), "lane form admitted", lanes, per_group);
            expect(groups * per_group >= lanes && (groups - 1U) * per_group < lanes, "groups cover the lanes", lanes,
                   groups);
            for (const unsigned resident : residents) {
                // The geometry the launcher enqueues and the exec catalog binds (one plan function for both).
                plan::Launch a{};
                a.head.width = 2304U;
                a.lanes = lanes;
                a.pass1_lanes = per_group;
                a.grids.pass1 = 1504U;
                a.pass1_resident = resident;
                const auto grid = plan::pass1_grid(a);
                expect(grid.blocks == plan::pass1_blocks(1504U, resident, groups) && grid.blocks % groups == 0U &&
                           grid.threads == plan::kPass1Waves * 32U &&
                           grid.shared_bytes == std::size_t{per_group} * 2304U * sizeof(float),
                       "pass-1 grid: one 1-D folded launch", lanes, resident);
            }
            const unsigned tile_rows = plan::pass1_tile_rows(per_group);
            for (const unsigned resident : residents)
                for (const unsigned rows : row_counts) {
                    const unsigned blocks = plan::pass1_blocks(1504U, resident, groups);
                    expect(blocks % groups == 0U && blocks >= groups, "blocks are whole groups", blocks, groups);
                    std::vector<unsigned> seen(std::size_t{rows} * groups, 0U);
                    const unsigned tiles = (rows + tile_rows - 1U) / tile_rows;
                    for (unsigned block = 0; block < blocks; ++block) {
                        const auto map = plan::pass1_map(block, blocks, groups);
                        for (unsigned warp = 0; warp < plan::kPass1Waves; ++warp)
                            for (unsigned tile = plan::pass1_first_tile(map, warp); tile < tiles;
                                 tile += plan::pass1_tile_step(map))
                                for (unsigned r = 0; r < tile_rows && tile * tile_rows + r < rows; ++r)
                                    ++seen[std::size_t{tile * tile_rows + r} * groups + map.group];
                    }
                    const bool once = std::all_of(seen.begin(), seen.end(), [](unsigned v) { return v == 1U; });
                    expect(once, "every (row, lane group) bound computed exactly once", rows, lanes);
                }
        }
    std::printf("screened-head pass1 schedule: lanes 1..%u, tiles 1/2/4, one-wave grids, folded groups ok\n", plan::kMaxLanes);
}

void bounded_sample_tests() {
    namespace plan = strix::core::screened_head_plan;
    constexpr unsigned rows = 257U;
    const auto layout = plan::sample_layout(rows);
    expect(layout.radix.ids_stride >= rows && layout.radix.y_stride >= rows &&
           layout.upper >= layout.state + sizeof(plan::State) + sizeof(unsigned) &&
           layout.bytes >= layout.upper + rows * sizeof(float), "sample scratch fits dense fallback");
    expect(plan::mode({}) == plan::Mode::Argmax, "greedy mode");
    const strix::TokenSamplerOptions options{.acceptance = strix::SampledAcceptance::coupled};
    std::mt19937 rng(1701U);
    for (unsigned trial = 0; trial < 64U; ++trial) {
        std::vector<float> logits(rows), lower(rows);
        std::vector<sh::LogitInterval> limits(rows);
        float max_lo = -INFINITY, max_hi = -INFINITY;
        for (unsigned i = 0; i < rows; ++i) {
            const float v = trial == 0U ? 0.0F : i == 7U || i == 31U ? 4.0F :
                -static_cast<float>(rng() % 1000U) / 32.0F;
            const float e = trial < 2U ? 0.0F : static_cast<float>(rng() % 128U) / 64.0F;
            lower[i] = strix::weight::scalar_float::bf16_round(v - e);
            logits[i] = sh::softcap_g(v, kCap);
            limits[i] = {sh::softcap_g(v - e, kCap), sh::softcap_g(v + e, kCap)};
            max_lo = std::max(max_lo, limits[i].lower);
            max_hi = std::max(max_hi, limits[i].upper);
        }
        for (unsigned k : {0U, 1U, 20U, rows, rows + 1U}) {
            const strix::TokenSamplingPolicy policy{
                .temperature = trial % 3U ? 0.7F : 0.05F, .top_k = k,
                .top_p = !k || trial % 2U ? 0.95F : 1.0F, .min_p = trial % 5U ? 0.0F : 0.1F,
                .seed = 42U, .identity = strix::SamplingPolicyIdentity::keyed_race_v3};
            expect(plan::mode(policy) == (policy.top_p < 1 ? plan::Mode::TopP : plan::Mode::TopK), "sample mode");
            const bool ranked = k && k < rows;
            const float kth = ranked ? std::bit_cast<float>(plan::sampled_lower_bits(plan::rescore_threshold(lower, k))) : 0;
            const auto floor = plan::sample_floor(max_lo, max_hi, sh::softcap_g(kth, kCap),
                                                  policy.temperature, strix::token_sampling_logit_cutoff(policy), ranked);
            std::vector<unsigned> ids;
            for (unsigned i = 0; i < rows; ++i)
                if (floor.keeps(limits[i].upper)) ids.push_back(i);
            expect(ids == sh::sampled_candidates(limits, policy, trial), "radix support matches host", trial, k);
            const unsigned capacity = trial == 2U ? 1U : 64U;
            const auto outcome = plan::outcome({0, 0, static_cast<unsigned>(ids.size()), 0}, rows, capacity);
            if (!trial || trial == 2U) expect(outcome.fallback, "flat or forced overflow", trial, k);
            if (outcome.fallback) {
                ids.clear();
                for (unsigned i = 0; i < rows; ++i) ids.push_back(i);
            } else {
                std::reverse(ids.begin(), ids.end());  // wave compaction order is unspecified
            }
            std::vector<float> scores;
            for (unsigned id : ids) scores.push_back(logits[id]);
            strix::TokenSampler full(policy, options), sampled(policy, options);
            const auto reference = full.decide(logits, trial, nullptr);
            const auto result = sampled.decide_keyed_candidates(scores, ids, trial, nullptr);
            expect(result.token == reference.token, "bounded draw equals dense", trial, k);
            if (k == 1U) expect(result.token == (trial ? 7U : 0U), "k=1 first argmax", trial);
        }
    }
}

void sampled_head_tests() {
    constexpr unsigned width = 64U, rows = 128U;
    std::vector<float> x(width, 0.0F), logits(rows);
    x[0] = 1.0F;
    std::vector<std::uint16_t> weights(std::size_t{rows} * width, 0U);
    for (unsigned i = 0; i < rows; ++i) {
        const float v = i == 11U || i == 31U ? 0.75F : -0.125F * static_cast<float>(i % 25U);
        weights[std::size_t{i} * width] = bf16_encode(v);
        logits[i] = sh::softcap_g(v, kCap);
    }
    unsigned pruned = 0U;
    const strix::TokenSamplerOptions options{.acceptance = strix::SampledAcceptance::coupled};
    for (const unsigned bits : {2U, 4U, 6U, 8U}) {
        const auto plane = sh::build_plane(weights, width, rows, bits);
        for (unsigned filter = 0U; filter < 6U; ++filter) {
            const strix::TokenSamplingPolicy policy{
                .temperature = filter == 5U ? std::numeric_limits<float>::denorm_min() : 0.7F,
                .top_k = filter == 1U ? 1U : filter == 2U ? 20U : 0U,
                .top_p = filter == 3U ? 0.86F : 1.0F, .min_p = filter == 4U ? 0.11F : 0.0F,
                .seed = 0x8877665544332211ULL, .identity = strix::SamplingPolicyIdentity::keyed_race_v3};
            strix::TokenSampler full(policy, options), screened(policy, options);
            for (std::uint64_t pos = 9999U; pos < 10032U; ++pos) {
                const auto proposal = full.draft(logits, {}, pos);
                const auto reference = full.decide(logits, pos, &proposal);
                unsigned rescored = 0U;
                const auto exact = [&](unsigned i) { ++rescored; return logits[i]; };
                const auto result = sh::decide_screened_sample(plane, x, kCap, screened, pos, &proposal, exact);
                expect(result.token == reference.token && result.accepted && !result.residual,
                       "keyed screened sample matches full row", bits, filter);
                if (filter == 1U) expect(result.token == 11U, "lower id wins the top-k boundary tie", bits);
                if (filter == 0U && rescored < rows) ++pruned;
            }
        }
    }
    expect(pruned > 0U, "keyed race pruned eligible rows");

    // Neither an invalid plane nor a non-finite activation nor an unusable interval can certify a screen.
    const strix::TokenSamplingPolicy policy{.temperature = 1.0F, .identity = strix::SamplingPolicyIdentity::keyed_race_v3};
    strix::TokenSampler sampler(policy, options);
    const auto valid = sh::build_plane(weights, width, rows, 2U);
    weights[0] = 0x7fc0U; // BF16 NaN
    const auto unusable = sh::build_plane(weights, width, rows, 2U);
    for (const auto* plane : {&valid, &unusable}) {
        if (plane == &valid) x[0] = std::numeric_limits<float>::infinity();
        else x[0] = 1.0F;
        unsigned rescored = 0U;
        bool rejected = false;
        try {
            (void)sh::decide_screened_sample(*plane, x, kCap, sampler, 0U, nullptr, [&](unsigned i) {
                ++rescored;
                return i == 0U ? std::numeric_limits<float>::quiet_NaN() : logits[i];
            });
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        expect(rejected && rescored == rows, "non-finite sampled rows follow full-head rejection", rescored);
    }
    const sh::LogitInterval bad[]{ {0.0F, std::numeric_limits<float>::infinity()} };
    expect(sh::sampled_candidates(bad, policy, 0U).empty(), "non-finite bound requests full head");
    std::puts("screened-head keyed draws: 2/4/8-bit, filters, ties, pruning and non-finite fallback ok");
}

void test_packed_candidates() {
    namespace plan = strix::core::screened_head_plan;
    namespace packed = strix::core::screened_head_candidates;
    constexpr unsigned width = 288U, rows = 4U;
    std::vector<std::uint8_t> codes(std::size_t{rows} * width);
    std::vector<float> scales{0.25F, 0.125F, 0.5F, 1.0F};
    codes[width - 1U] = 28U;
    codes[2U * width - 1U] = 200U;
    codes[3U * width - 1U] = 11U;
    auto build = [&] {
        return plan::plan_packed_resident({codes.data(), scales.data(), packed::Format::int8_row}, rows, width);
    };
    const auto int8 = build();
    expect(int8.usable && int8.plane.layout.bits == 4U, "packed INT8 builds four-bit plane");
    expect(int8.plane.layout.row_bytes < packed::row_bytes(packed::Format::q6p32, width),
           "screen also reads fewer weight bytes than full W6");
    std::vector<float> x(width);
    x.back() = 1.0F;
    expect(plane_dot(int8.plane, 0U, x.data()) > plane_dot(int8.plane, 2U, x.data()) &&
           plane_dot(int8.plane, 2U, x.data()) > plane_dot(int8.plane, 1U, x.data()),
           "INT8 signed codes and row scales survive screening");
    scales[1] = std::numeric_limits<float>::quiet_NaN();
    expect(!build().usable, "invalid packed source refuses the screen");

    // Encode known Q6P32 elements in the short final chunk, where plane
    // offsets differ from those of a full 256-element chunk.
    const auto stride = packed::row_bytes(packed::Format::q6p32, width);
    std::vector<std::uint8_t> w6(stride * rows, std::uint8_t{0});
    const auto offsets = strix::q6p::block_offsets(width, width / 32U - 1U);
    w6[offsets.d + 1U] = 0x38U;       // FP16 0.5
    w6[offsets.qs + 15U] = 0xf0U;    // low 4 of code 63 at element 31
    w6[offsets.qh + 7U] = 0xc0U;     // high 2 of code 63 at element 31
    const auto narrow = plan::plan_packed_resident({w6.data(), nullptr, packed::Format::q6p32}, rows, width);
    expect(narrow.usable, "packed W6 builds four-bit plane");
    expect(strix::lowprec::w6::scalar_value(w6.data(), width, width - 1U) == 15.5F,
           "last W6 column decodes on the short chunk");
    expect(plane_dot(narrow.plane, 0U, x.data()) > plane_dot(narrow.plane, 1U, x.data()),
           "W6 screening includes a positive high-code coefficient");
    expect(!plan::plan_packed_resident({w6.data(), scales.data(), packed::Format::q6p32}, rows, width).usable,
           "packed W6 shape forbids an INT8 scale plane");
    namespace layout = strix::lowprec::w6;
    std::vector<std::uint8_t> tiled(layout::storage_bytes(layout::tiled_outputs(rows), width));
    expect(layout::tile_rows(w6, tiled, rows, width), "pack a partial W6 screen panel");
    const auto tiled_screen = plan::read_packed_resident({tiled.data(), nullptr, packed::Format::q6p32, true},
        rows, width, [&](void* dest, const void* src, std::size_t bytes) {
            expect(src == tiled.data() && bytes == tiled.size(), "screen reads the padded W6 panel");
            std::memcpy(dest, src, bytes);
        });
    expect(tiled_screen.usable && tiled_screen.plane.data == narrow.plane.data &&
           tiled_screen.plane.residual == narrow.plane.residual &&
           tiled_screen.plane.amplitude == narrow.plane.amplitude &&
           tiled_screen.plane.max_amplitude == narrow.plane.max_amplitude,
           "reordering W6 preserves the screening plane and its bounds");
    expect(plan::outcome({0.0F, 1U, plan::kAllRows, 0U}, rows, 2U).fallback &&
           plan::outcome({0.0F, 0U, 3U, 0U}, rows, 2U).candidates == rows,
           "both screen fallbacks rescore the whole packed image");

    constexpr unsigned real_width = 2304U, sample_rows = 1200U;
    std::mt19937 rng(31U);
    std::vector<std::uint8_t> dense(std::size_t{sample_rows} * real_width);
    std::vector<float> dense_scales(sample_rows, 0x1p-7F), input(real_width);
    for (auto& code : dense) code = static_cast<std::uint8_t>(rng() % 255U);
    for (auto& v : input) v = (rng() & 1U) != 0U ? 1.0F : -1.0F;
    const auto sample = plan::plan_packed_resident(
        {dense.data(), dense_scales.data(), packed::Format::int8_row}, sample_rows, real_width);
    expect(sample.usable, "dense synthetic plane built");
    if (!sample.usable) return;
    const auto norm = sh::inflated_norm(input, sample.bound);
    std::vector<float> upper(sample_rows), scores(sample_rows);
    float best_lower = -std::numeric_limits<float>::infinity();
    for (unsigned row = 0U; row < sample_rows; ++row) {
        float dot = 0.0F;
        for (unsigned k = 0U; k < real_width; ++k)
            dot += static_cast<float>(packed::int8_code(dense[std::size_t{row} * real_width + k])) * input[k];
        scores[row] = sh::softcap_g(dot * dense_scales[row], kCap);
        const auto radius = sh::error_bound(norm, sample.plane.residual[row], sample.plane.amplitude[row], sample.bound);
        float lo = 0.0F;
        sh::interval(plane_dot(sample.plane, row, input.data()), radius, lo, upper[row]);
        best_lower = std::max(best_lower, lo);
    }
    const auto threshold = sh::softcap_g(best_lower, kCap);
    const auto candidates = std::ranges::count_if(upper, [threshold](float hi) {
        return sh::softcap_g(hi, kCap) >= threshold;
    });
    const auto winner = static_cast<std::size_t>(std::ranges::max_element(scores) - scores.begin());
    expect(static_cast<std::size_t>(candidates) < sample_rows / 4U && sh::softcap_g(upper[winner], kCap) >= threshold,
           "packed screen prunes dense synthetic rows at model hidden width");
}

}  // namespace

// Unimodal post-transform (logit hinges on bf16(y)): the ERNIE 5.5 Flash hinge set is not monotone but unimodal; a
// two-peak set is refused; on random intervals the rule (Gmax >= max_j Gmin_j) keeps the argmax and every tie.
void unimodal_hinge_tests() {
    const sh::HingeTransform ernie{15.625F, 15.9375F, 8.75F, 0.3671875F,
                                   -0.1337890625F, 0.279296875F, -0.09765625F, -0.0301513671875F};
    const auto proof = sh::prove_unimodal(ernie);
    expect(proof.unimodal, "ERNIE hinges unimodal");
    expect(proof.peak > 21.0F && proof.peak < 22.5F, "ERNIE hinge peak near 21.6", static_cast<unsigned>(proof.peak));
    expect(bf16_round(proof.peak) == proof.peak, "peak is a BF16 value");
    expect(sh::hinge_value(ernie, 30.0F) < sh::hinge_value(ernie, proof.peak), "ERNIE hinges fall after the peak");
    const sh::HingeTransform two_peaks{0.0F, 1.0F, 0.0F, 0.0F, 0.0F, -2.0F, 0.0F, 0.01F};
    expect(!sh::prove_unimodal(two_peaks).unimodal, "a falling-then-rising transform is refused");
    // Zero gains still square relu(x) / relu(-x): beyond |x| ~ 1.8e19 the device computes 0 * inf = NaN inside the
    // domain, so the proof must refuse the set (the device would raise the fallback flag on every such row).
    const sh::HingeTransform zero_gains{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    expect(!sh::prove_unimodal(zero_gains).unimodal, "a NaN of G inside the domain refuses the set");

    std::mt19937 rng(7U);
    unsigned candidates = 0, rows_total = 0;
    for (unsigned trial = 0; trial < 400U; ++trial) {
        const unsigned n = 64U + trial % 192U;
        const float centre = 8.0F + static_cast<float>(trial % 9U) * 3.0F;  // below, around and above the peak
        const float spread = trial % 3U == 0U ? 0.5F : 4.0F;
        const float err = trial % 4U == 0U ? 1.0e-3F : trial % 4U == 1U ? 0.05F : trial % 4U == 2U ? 0.5F : 3.0F;
        std::normal_distribution<float> value(centre, spread);
        std::uniform_real_distribution<float> unit(0.0F, 1.0F);
        std::vector<float> y(n), lo(n), hi(n), g(n);
        for (unsigned i = 0; i < n; ++i) {
            y[i] = (trial % 5U == 0U && i % 7U == 3U) ? y[i - 1U] : value(rng);  // exact ties
            lo[i] = y[i] - err * unit(rng);
            hi[i] = y[i] + err * unit(rng);
            g[i] = sh::hinge_value(ernie, bf16_round(y[i]));
        }
        float lstar = -std::numeric_limits<float>::infinity();
        std::vector<float> gmax(n);
        bool ok = true;
        for (unsigned i = 0; i < n; ++i) {
            float gmin = 0.0F;
            ok = ok && sh::unimodal_interval(ernie, proof.peak, lo[i], hi[i], gmax[i], gmin);
            expect(gmin <= g[i] && g[i] <= gmax[i], "G(y) outside [Gmin, Gmax]", i, trial);
            lstar = std::max(lstar, gmin);
        }
        expect(ok, "interval in the domain", trial);
        const float best = *std::max_element(g.begin(), g.end());
        for (unsigned i = 0; i < n; ++i) {
            const bool candidate = gmax[i] >= lstar;
            candidates += candidate ? 1U : 0U;
            if (g[i] == best) expect(candidate, "argmax or tie dropped by the unimodal rule", i, trial);
        }
        rows_total += n;
    }
    std::printf("unimodal hinges: peak %.6g, candidates %u of %u rows over 400 trials\n", static_cast<double>(proof.peak),
                candidates, rows_total);
}

int main() {
    using strix::serve::kDefaultPackedHeadScreenLanes;
    using strix::serve::packed_head_screen_capacity;
    static_assert(packed_head_screen_capacity(64U, kDefaultPackedHeadScreenLanes) == 1U);
    static_assert(packed_head_screen_capacity(64U, 0U) == 64U);
    static_assert(packed_head_screen_capacity(32U, 64U) == 32U);
    static_assert(packed_head_screen_capacity(4U, 3U) == 3U);
    static_assert(packed_head_screen_capacity(0U, 1U) == 0U);
    shared_memory_grants_tests();
    test_packed_candidates();
    bounded_sample_tests();
    sampled_head_tests();
    unimodal_hinge_tests();
    builder_tests();
    pass1_schedule_tests();
    softcap_monotone_host();
    rescore_plan_tests();
    const Scenario scenarios[] = {
        {"gaussian", 1500, 256, 0.02F, 1.0F, 0.0F, false, false, 1.0F},
        {"gaussian-k2304", 1200, 2304, 0.02F, 1.0F, 0.0F, false, false, 1.0F},
        {"peaked cos0.30", 1500, 2304, 0.02F, 1.0F, 0.30F, false, false, 1.0F},
        {"peaked cos0.15", 1500, 2304, 0.02F, 1.0F, 0.15F, false, false, 1.0F},
        {"peaked cos0.08", 1500, 2304, 0.02F, 1.0F, 0.08F, false, false, 1.0F},
        {"ties+near ties", 800, 256, 0.02F, 1.0F, 0.2F, true, true, 1.0F},
        {"softcap saturation", 800, 256, 2.0F, 8.0F, 0.0F, true, false, 1.0F},
        {"tiny x", 600, 256, 0.02F, 1.0F, 0.0F, false, false, 1.0e-12F},
        {"subnormal-scale x", 600, 256, 0.02F, 1.0F, 0.0F, false, false, 1.0e-37F},
        {"x^2 overflow (guard)", 600, 256, 0.02F, 1.0F, 0.0F, false, false, 1.0e25F},
        {"logit overflow (guard)", 600, 256, 1.0e19F, 1.0e19F, 0.0F, false, false, 1.0F},
        {"large weights", 600, 256, 1.0e6F, 1.0e6F, 0.0F, false, false, 1.0F},
    };
    for (const auto& sc : scenarios)
        for (const unsigned bits : {2U, 4U, 6U, 8U}) {
            Stats stats;
            const unsigned trials = sc.width > 1000U ? 3U : 6U;
            for (unsigned t = 0; t < trials; ++t) run(sc, bits, 1000U * t + bits, stats);
            const unsigned used = stats.runs - stats.fallbacks;
            std::printf("screened-head %-20s K=%-4u rows=%-4u bits=%u: mean candidates %.1f of %u (%u runs, %u fallback), max |y-yhat|/e %.3g\n", sc.name,
                        sc.width, sc.rows, bits, used ? stats.candidates / used : -1.0, sc.rows, stats.runs, stats.fallbacks, stats.max_ratio);
        }
    if (failures != 0) {
        std::fprintf(stderr, "screened_head_tests: %d failure(s)\n", failures);
        return 1;
    }
    std::puts("screened_head_tests: ok");
    return 0;
}
