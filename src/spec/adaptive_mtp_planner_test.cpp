#include "adaptive_mtp_planner.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace strix::spec;

static bool check(bool cond, const char *msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        return false;
    }
    return true;
}

static unsigned simulate_regime(AdaptiveMtpPlanner &planner,
                                const std::array<double, kMaxAdaptiveMtpK> &true_cond_accept,
                                unsigned rounds,
                                std::mt19937_64 &rng,
                                unsigned &total_tok_out,
                                double &avg_k_out) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    unsigned last_k = 0;
    unsigned sum_k = 0;
    total_tok_out = 0;
    for (unsigned r = 0; r < rounds; ++r) {
        const unsigned k = planner.choose_k(1024U);
        unsigned acc = 0;
        for (unsigned i = 0; i < k; ++i) {
            if (u01(rng) < true_cond_accept[i]) ++acc;
            else break;
        }
        planner.observe_acceptance(k, acc);
        total_tok_out += (1U + acc);
        sum_k += k;
        last_k = k;
    }
    avg_k_out = double(sum_k) / double(rounds);
    return last_k;
}

static int test_zero_depth_recovery() {
    int fails = 0;
    for (unsigned cap : {1U, kMaxAdaptiveMtpK}) {
        auto cfg = probing_mtp_config(cap);
        cfg.initial_cond_accept = 0.0;
        AdaptiveMtpPlanner planner(cfg);
        for (unsigned round = 1; round <= 64U; ++round) {
            const unsigned k = planner.choose_k(128U);
            if (!check(k == (round % 32U == 0U ? 1U : 0U), "bounded retry from AR")) ++fails;
            // Reject the first probe, then accept the next one.
            planner.observe_acceptance(k, round == 64U ? k : 0U);
        }
        if (!check(planner.choose_k(128U) == 1U, "accepted probe restores drafting")) ++fails;
    }
    AdaptiveMtpPlanner limited(probing_mtp_config(1U));
    for (unsigned i = 0; i < 64U; ++i) {
        if (!check(limited.choose_k(1U) == 0U && limited.choose_k(128U, 0U) == 0U,
                   "probes respect tail and hard cap")) ++fails;
    }
    return fails;
}

static int test_planner_regimes() {
    int fails = 0;
    std::mt19937_64 rng(42);

    // 1. High acceptance (code / edit) -> K = 4..5
    {
        AdaptiveMtpConfig cfg;
        cfg.accept_ema_alpha = 0.25;
        cfg.initial_cond_accept = 0.85;
        cfg.probe_interval = 12;
        AdaptiveMtpPlanner p(cfg);
        unsigned total_tok = 0;
        double avg_k = 0.0;
        const std::array<double, kMaxAdaptiveMtpK> rates{0.95, 0.94, 0.92, 0.91, 0.90};
        const unsigned k_final = simulate_regime(p, rates, 120, rng, total_tok, avg_k);
        const auto est = p.estimate(k_final);
        std::printf("[code/edit]  chosen_K=%u avg_K=%.2f est_tok/ms=%.4f (E[tok]=%.2f E[ms]=%.2f)\n",
                    k_final, avg_k, est.tokens_per_ms, est.expected_tokens, est.expected_ms);
        if (!check(k_final >= 4U && k_final <= 5U, "code/edit should pick K in [4,5]")) ++fails;
    }

    // 2. Medium acceptance (prose) -> K = 2..3
    {
        AdaptiveMtpConfig cfg;
        cfg.accept_ema_alpha = 0.20;
        cfg.initial_cond_accept = 0.60;
        cfg.switch_hysteresis_rel = 0.01;
        AdaptiveMtpPlanner p(cfg);
        unsigned total_tok = 0;
        double avg_k = 0.0;
        const std::array<double, kMaxAdaptiveMtpK> rates{0.62, 0.58, 0.54, 0.50, 0.45};
        // Pre-seed deterministic convergence without RNG variance for exact boundary check:
        for (unsigned i = 0; i < kMaxAdaptiveMtpK; ++i) p.set_cond_accept_prior(i, rates[i]);
        const unsigned k_opt = p.choose_k(1024U);
        const auto est = p.estimate(k_opt);
        std::printf("[prose-exact] chosen_K=%u est_tok/ms=%.4f (E[tok]=%.2f E[ms]=%.2f)\n",
                    k_opt, est.tokens_per_ms, est.expected_tokens, est.expected_ms);
        if (!check(k_opt >= 2U && k_opt <= 3U, "prose exact should pick K in [2,3]")) ++fails;

        p.reset();
        const unsigned k_final = simulate_regime(p, rates, 200, rng, total_tok, avg_k);
        std::printf("[prose-sim]   chosen_K=%u avg_K=%.2f total_tok=%u\n", k_final, avg_k, total_tok);
        if (!check(avg_k >= 1.5 && avg_k <= 3.5, "prose sim avg K should stay in [1.5, 3.5]")) ++fails;
    }

    // 3. Low acceptance (noise) -> K = 0..1
    {
        AdaptiveMtpConfig cfg;
        cfg.accept_ema_alpha = 0.30;
        cfg.initial_cond_accept = 0.40;
        AdaptiveMtpPlanner p(cfg);
        unsigned total_tok = 0;
        double avg_k = 0.0;
        const std::array<double, kMaxAdaptiveMtpK> rates{0.08, 0.05, 0.05, 0.05, 0.05};
        const unsigned k_final = simulate_regime(p, rates, 120, rng, total_tok, avg_k);
        const auto est = p.estimate(k_final);
        std::printf("[noise]      chosen_K=%u avg_K=%.2f est_tok/ms=%.4f (E[tok]=%.2f E[ms]=%.2f)\n",
                    k_final, avg_k, est.tokens_per_ms, est.expected_tokens, est.expected_ms);
        if (!check(k_final <= 1U, "noise should pick K in [0,1]")) ++fails;
    }

    // 4. Regime shift recovery with probing: noise -> code
    {
        AdaptiveMtpConfig cfg;
        cfg.accept_ema_alpha = 0.30;
        cfg.initial_cond_accept = 0.50;
        cfg.probe_interval = 8;
        AdaptiveMtpPlanner p(cfg);
        unsigned total_tok = 0;
        double avg_k = 0.0;
        const std::array<double, kMaxAdaptiveMtpK> noise{0.05, 0.05, 0.05, 0.05, 0.05};
        const std::array<double, kMaxAdaptiveMtpK> code{0.96, 0.95, 0.94, 0.93, 0.92};
        (void)simulate_regime(p, noise, 40, rng, total_tok, avg_k);
        const unsigned k_after_code = simulate_regime(p, code, 120, rng, total_tok, avg_k);
        std::printf("[shift]      noise->code recovered_K=%u\n", k_after_code);
        if (!check(k_after_code >= 4U, "probe should allow noise->code recovery to K>=4")) ++fails;
    }

    return fails;
}

static int test_batch_buckets() {
    int fails = 0;
    AdaptiveMtpConfig cfg;
    cfg.accept_ema_alpha = 1.0;
    cfg.timing_ema_alpha = 1.0;
    AdaptiveMtpBuckets buckets(cfg);
    auto &single = buckets.for_batch_size(1U);
    single.observe_round(2U, 0U, 4.0);
    auto &batch = buckets.for_batch_size(4U);
    if (!check(batch.rounds_seen() == 0U && batch.draft_step_ms() == cfg.draft_step_ms &&
               batch.cond_accept(0U) == cfg.initial_cond_accept, "new bucket starts at priors")) ++fails;
    batch.observe_round(2U, 2U, 0.5);
    auto &again = buckets.for_batch_size(1U);
    if (!check(again.rounds_seen() == 1U && again.draft_step_ms() == 2.0 &&
               again.cond_accept(0U) == 0.0, "batch switch preserves single-slot history")) ++fails;
    if (!check(again.choose_k(32U) == 0U && batch.choose_k(32U) >= 2U,
               "batch sizes choose independent depths")) ++fails;
    return fails;
}

static int test_coupled_gumbel_max() {
    int fails = 0;
    const std::vector<float> logits = {2.0f, 1.0f, 0.5f, -1.0f, -4.0f};
    const SamplingParams greedy{0.0f, 0.0f};
    const auto g = coupled_gumbel_max_accept_cpu(logits.data(), logits.size(), 0U, greedy, 123ULL, 7U);
    if (!check(g.accepted && g.sampled_token == 0U, "greedy gumbel-max should match argmax")) ++fails;

    const SamplingParams sp{0.8f, 0.1f};
    std::vector<double> expected_probs;
    compute_filtered_probs_cpu(logits.data(), logits.size(), sp, expected_probs);
    // Token 4 (-4.0) should be masked out by min_p=0.1.
    if (!check(expected_probs[4] == 0.0, "min_p should mask negligible token")) ++fails;

    constexpr int kTrials = 20000;
    std::vector<int> counts(logits.size(), 0);
    for (int t = 0; t < kTrials; ++t) {
        const std::uint32_t tok = sample_gumbel_max_cpu(
            logits.data(), logits.size(), sp, 0xCAFEBABEULL, static_cast<std::uint32_t>(t));
        counts[tok]++;
    }
    double max_err = 0.0;
    for (std::size_t v = 0; v < logits.size(); ++v) {
        const double emp = double(counts[v]) / double(kTrials);
        max_err = std::max(max_err, std::fabs(emp - expected_probs[v]));
    }
    std::printf("[gumbel-max] trials=%d max_prob_err=%.4f masked_count=%d\n",
                kTrials, max_err, counts[4]);
    if (!check(counts[4] == 0, "masked token must never be sampled")) ++fails;
    if (!check(max_err < 0.02, "empirical gumbel-max distribution must match target")) ++fails;
    return fails;
}

static int test_gdp_rollback_log() {
    int fails = 0;
    const GdpLayerLayout nemochonk_layout{24U, 128U, 64U, 704U, 4U};
    const auto cmp = compare_gdp_vram(nemochonk_layout, 20U, 5U);
    std::printf("[gdp-vram]   20 layers K=5: full=%.2f MiB log=%.2f MiB ratio=%.2fx\n",
                double(cmp.full_snap_bytes) / (1024.0 * 1024.0),
                double(cmp.rollback_log_bytes) / (1024.0 * 1024.0),
                cmp.savings_ratio);
    if (!check(cmp.savings_ratio > 10.0, "rollback log should save >10x VRAM vs full snaps at K=5")) ++fails;

    // Small exact numerical round-trip test.
    const GdpLayerLayout small{2U, 4U, 3U, 5U, 4U};
    const std::size_t H = small.heads, K = small.k_dim, V = small.v_dim, Q = small.qkv_dim, T = small.conv_taps;
    std::vector<float> mem(small.mem_elems(), 0.25f);
    std::vector<float> hist(small.hist_elems(), 0.0f);
    for (std::size_t i = 0; i < hist.size(); ++i) hist[i] = 0.1f * float(i);

    std::vector<float> mem_at_step2, hist_at_step2;
    GdpRowRollbackLog log(small, 5U);

    for (unsigned step = 0; step < 5U; ++step) {
        std::vector<float> k_row(H * K), v_delta(H * V), exp_a(H), evicted(H * Q);
        for (std::size_t h = 0; h < H; ++h) {
            exp_a[h] = 0.90f - 0.02f * float(h) - 0.01f * float(step);
            for (std::size_t i = 0; i < K; ++i) k_row[h * K + i] = 0.1f * float(step + 1) + 0.05f * float(i);
            for (std::size_t j = 0; j < V; ++j) v_delta[h * V + j] = 0.2f * float(step + 1) - 0.03f * float(j);
            float *mh = mem.data() + h * K * V;
            for (std::size_t i = 0; i < K; ++i) {
                for (std::size_t j = 0; j < V; ++j) {
                    mh[i * V + j] = exp_a[h] * mh[i * V + j] + k_row[h * K + i] * v_delta[h * V + j];
                }
            }
            // Push new qkv row at tap T-1, evicting tap 0.
            float *hh = hist.data() + h * T * Q;
            std::copy_n(hh, Q, evicted.data() + h * Q);
            for (std::size_t tap = 0; tap + 1U < T; ++tap) {
                std::copy_n(hh + (tap + 1U) * Q, Q, hh + tap * Q);
            }
            for (std::size_t q = 0; q < Q; ++q) hh[(T - 1U) * Q + q] = 10.0f * float(step + 1) + float(q);
        }
        log.record_step(step, k_row.data(), v_delta.data(), exp_a.data(), evicted.data());
        if (step == 1U) {
            mem_at_step2 = mem;
            hist_at_step2 = hist;
        }
    }

    const unsigned undone = log.rollback_to(2U, mem.data(), hist.data());
    if (!check(undone == 3U, "rollback from 5 to 2 should undo 3 steps")) ++fails;

    double max_mem_err = 0.0, max_hist_err = 0.0;
    for (std::size_t i = 0; i < mem.size(); ++i)
        max_mem_err = std::max(max_mem_err, std::fabs(double(mem[i] - mem_at_step2[i])));
    for (std::size_t i = 0; i < hist.size(); ++i)
        max_hist_err = std::max(max_hist_err, std::fabs(double(hist[i] - hist_at_step2[i])));

    std::printf("[gdp-undo]   undone=%u max_mem_err=%.3e max_hist_err=%.3e\n",
                undone, max_mem_err, max_hist_err);
    if (!check(max_mem_err < 1e-5, "mem rollback error too large")) ++fails;
    if (!check(max_hist_err == 0.0, "hist rollback must be bit-exact")) ++fails;
    return fails;
}

int main() {
    int fails = 0;
    fails += test_planner_regimes();
    fails += test_zero_depth_recovery();
    fails += test_batch_buckets();
    fails += test_coupled_gumbel_max();
    fails += test_gdp_rollback_log();
    if (fails == 0) {
        std::printf("ALL ADAPTIVE MTP PLANNER TESTS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "TESTS FAILED: %d\n", fails);
    return 1;
}
