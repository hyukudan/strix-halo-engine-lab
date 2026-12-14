// Host model of GLM's windowed exact index selection (STRIX_IDX_WMMA=exact, indexer_select_rows_bounded in
// src/glm/prefill/glm_prefill.hip): pools arrive in windows of kIndexerPoolWindow, each window's WMMA scores carry an
// error bounded by the window's key-norm bound, idx_refine_rows_kernel rescores the band around the kIdxPools-th
// candidate key ([t_lo, t_hi] from three histogram passes over key bits 31..8, widened by 2 delta) and
// idx_merge_window_kernel retains the top kIdxPools candidates for the next window.
//
// The approximate scores are adversarial within the declared bound (|a - e| <= the error bound of the pool's own key
// norm), the oracle is the exact top-kIdxPools set (the STRIX_IDX_WMMA=0 lists: key descending, pool ascending).
// The bound policy under test is the shared one the engine uses (attn_core::idx::streaming_bound_resets); the
// per-window policy (reset at every window) is run alongside to show the counterexample it loses.
#include "attn_core/index_score_band.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace aidx = strix::attn_core::idx;
constexpr unsigned kWindow = 4096, kRetained = 512, kPool = 4;  // kIndexerPoolWindow, kIdxPools, kKpool
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_fail;
}

std::uint32_t ordered_key(float x) {  // glm_prefill.hip ordered_key: unsigned order == float order
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    return (u & 0x80000000U) != 0 ? ~u : (u | 0x80000000U);
}
float key_value(std::uint32_t key) {  // idx_key_value
    const std::uint32_t u = (key & 0x80000000U) != 0 ? (key & 0x7fffffffU) : ~key;
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}

struct Pools {
    std::vector<float> exact;  // e[p]
    std::vector<float> err;    // a[p] = e[p] + err[p], |err[p]| <= bound[p]
    std::vector<float> bound;  // the pool's own error bound (grows with |k_p|)
};

struct Cand {
    std::uint32_t key;
    unsigned id;
};
bool before(const Cand& x, const Cand& y) { return x.key > y.key || (x.key == y.key && x.id < y.id); }

// Exact top-kRetained pool set (the v3 lists).
std::vector<unsigned> oracle(const Pools& p) {
    std::vector<Cand> c(p.exact.size());
    for (unsigned i = 0; i < c.size(); ++i) c[i] = {ordered_key(p.exact[i]), i};
    std::sort(c.begin(), c.end(), before);
    std::vector<unsigned> ids;
    for (unsigned i = 0; i < kRetained && i < c.size(); ++i) ids.push_back(c[i].id);
    std::sort(ids.begin(), ids.end());
    return ids;
}

// The windowed engine path for one row with P pools. carry = use the shared policy; otherwise reset per window.
std::vector<unsigned> windowed(const Pools& p, bool carry) {
    const unsigned P = static_cast<unsigned>(p.exact.size());
    std::vector<Cand> retained;
    float bound = 0.0F;
    for (unsigned begin = 0; begin < P; begin += kWindow) {
        const unsigned end = std::min(P, begin + kWindow), old = static_cast<unsigned>(retained.size());
        // ids are addressable on this path, so retained keys may be approximate (retained_exact = false).
        if (!carry || aidx::streaming_bound_resets(old, false)) bound = 0.0F;
        for (unsigned i = begin; i < end; ++i) bound = std::max(bound, p.bound[i]);  // idx_key_bound_kernel atomicMax
        const float delta = bound;
        std::vector<Cand> c = retained;
        for (unsigned i = begin; i < end; ++i) c.push_back({ordered_key(p.exact[i] + p.err[i]), i});
        if (c.size() > kRetained) {
            std::vector<Cand> s = c;
            std::nth_element(s.begin(), s.begin() + (kRetained - 1), s.end(), before);
            const std::uint32_t top24 = s[kRetained - 1].key >> 8U;
            const float lo = key_value(top24 << 8U) - 2.0F * delta, hi = key_value((top24 << 8U) | 255U) + 2.0F * delta;
            for (Cand& x : c) {
                const float a = key_value(x.key);
                if (!(a < lo) && !(a > hi)) x.key = ordered_key(p.exact[x.id]);  // band: v3 arithmetic
            }
        }
        std::sort(c.begin(), c.end(), before);  // idx_merge_window_kernel: top kRetained, ties in pool order
        if (c.size() > kRetained) c.resize(kRetained);
        std::sort(c.begin(), c.end(), [](const Cand& x, const Cand& y) { return x.id < y.id; });
        retained = c;
    }
    std::vector<unsigned> ids;
    for (const Cand& x : retained) ids.push_back(x.id);
    return ids;
}

// The audit's counterexample: 4,608 pools (18,432 visible tokens). Window 0 holds large-norm keys (delta 1), window 1
// small ones (delta 0.01). Pool 0 (exact 10) is overestimated by its full bound (11) and sits above window 0's band;
// two valid new candidates 4096 / 4097 (exact 10.5) arrive in window 1.
Pools counterexample() {
    Pools p;
    const unsigned P = 18432 / kPool;
    p.exact.assign(P, 0.0F);
    p.err.assign(P, 0.0F);
    p.bound.assign(P, 0.01F);
    for (unsigned i = 0; i < kWindow; ++i) p.bound[i] = 1.0F;
    for (unsigned i = 1; i <= 510; ++i) p.exact[i] = 100.0F;
    p.exact[0] = 10.0F;
    p.err[0] = 1.0F;
    p.exact[4096] = 10.5F;
    p.exact[4097] = 10.5F;
    return p;
}

// Random rows: per-window key-norm scales (window 0 large / later small, or the reverse), errors at +bound or
// uniform within it (extreme: all +bound), scores optionally quantised to force ties.
Pools random_pools(unsigned P, std::mt19937& g, bool large_first, bool ties, bool extreme) {
    std::uniform_real_distribution<float> u(-1.0F, 1.0F);
    std::normal_distribution<float> n(0.0F, 1.0F);
    Pools p;
    p.exact.resize(P);
    p.err.resize(P);
    p.bound.resize(P);
    for (unsigned i = 0; i < P; ++i) {
        const unsigned w = i / kWindow;
        const bool big = large_first ? w == 0 : (w % 2 == 1);
        const float scale = big ? 0.05F : 0.0005F;  // bands narrow enough to retain approximate scores
        p.bound[i] = scale * (0.25F + 0.75F * std::abs(u(g)));  // varying key norms inside the window
        float e = n(g);
        if (ties) e = static_cast<float>(static_cast<int>(e * 8.0F)) / 8.0F;
        p.exact[i] = e;
        const float s = extreme ? 1.0F : u(g);  // extreme: every score overestimated by its full bound
        p.err[i] = s * p.bound[i] * 0.999F;
    }
    return p;
}
}  // namespace

int main() {
    {
        const Pools p = counterexample();
        const std::vector<unsigned> want = oracle(p);
        const std::vector<unsigned> carried = windowed(p, true), reset = windowed(p, false);
        check(std::find(want.begin(), want.end(), 4096U) != want.end() && std::find(want.begin(), want.end(), 4097U) != want.end() &&
                  std::find(want.begin(), want.end(), 0U) == want.end(),
              "counterexample oracle: pools 4096/4097 selected, pool 0 not");
        check(reset != want && std::find(reset.begin(), reset.end(), 0U) != reset.end(),
              "counterexample: a per-window bound keeps stale pool 0 over a valid new candidate (the defect)");
        check(carried == want, "counterexample: the carried bound selects the exact top-512 (4,608 pools)");
    }
    check(aidx::streaming_bound_resets(0, false) && aidx::streaming_bound_resets(512, true) && !aidx::streaming_bound_resets(512, false),
          "policy: reset only at the first window or when every retained value is exact");
    // Window boundaries: visible tokens -> P = tokens / kPool pools for the last row.
    const unsigned tokens[] = {16384, 16387, 16388, 16389, 16392, 18432, 20480, 32768, 32772};
    std::mt19937 g(20261214U);
    unsigned runs = 0, mismatches = 0, reset_mismatches = 0;
    for (const unsigned t : tokens) {
        const unsigned P = t / kPool;
        for (unsigned v = 0; v < 24; ++v) {
            const Pools p = random_pools(P, g, (v & 1U) == 0, (v & 2U) != 0, (v & 4U) != 0);
            const std::vector<unsigned> want = oracle(p);
            ++runs;
            if (windowed(p, true) != want) {
                ++mismatches;
                std::printf("  mismatch: tokens %u variant %u\n", t, v);
            }
            if (windowed(p, false) != want) ++reset_mismatches;
        }
    }
    std::printf("  random rows: %u, carried mismatches %u, per-window mismatches %u\n", runs, mismatches, reset_mismatches);
    check(reset_mismatches > 0, "random rows: the per-window bound loses some rows (the sweep reaches the defect)");
    check(mismatches == 0, "random rows at 16384..32772 tokens (window boundaries, ties, varying norms): carried == exact");
    if (g_fail != 0) {
        std::printf("%d FAILED\n", g_fail);
        return 1;
    }
    std::printf("ALL PASS\n");
    return 0;
}
