#pragma once

// SDK-free adaptive MTP depth planner (K in [0, 5]), coupled Gumbel-max
// lossless verification helpers, and lightweight GDP row-rollback contract.
//
// Zero CUDA/HIP/vendor dependencies: safe to include from CPU tests, host
// orchestrators, and device compilation units alike.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace strix::spec {

static constexpr unsigned kMaxAdaptiveMtpK = 5U;

// ---------------------------------------------------------------------------
// 1. Adaptive MTP Depth Planner (K = 0..5)
// ---------------------------------------------------------------------------

struct AdaptiveMtpConfig {
    unsigned max_k = kMaxAdaptiveMtpK;

    // EMA smoothing factors in (0, 1]. Higher = faster reaction to regime shifts.
    double accept_ema_alpha = 0.25;
    double timing_ema_alpha = 0.20;

    // Initial prior for conditional accept probability P(accept k | accepted < k).
    double initial_cond_accept = 0.65;

    // Initial latency priors (ms). Defaults calibrated for RTX PRO 6000 Blackwell
    // (sm_120a) single-slot decode; runtime observations override via EMA.
    double verify_base_ms = 3.20;      // T=1 target forward (K=0)
    double verify_marginal_ms = 0.22;  // extra ms per speculative token in verify batch
    double draft_step_ms = 0.35;       // ms per MTP draft step (including draft head)
    double rollback_penalty_ms = 0.08; // ms to restore GDP state when accepted < K

    // Relative throughput margin required before switching away from last_k
    // (reduces CUDA graph switching jitter when two depths are nearly tied).
    double switch_hysteresis_rel = 0.01;

    // Optional upward probe: every `probe_interval` rounds, if the chosen K is
    // strictly below `max_k` and below remaining tokens, allow K+1 once so a
    // transition from prose/noise -> code can rediscover higher depths.
    // Set to 0 to disable probing.
    unsigned probe_interval = 0U;
};

// For callers that maintain draft state even during target-only rounds.
inline AdaptiveMtpConfig probing_mtp_config(unsigned max_k) {
    AdaptiveMtpConfig cfg;
    cfg.max_k = max_k;
    cfg.probe_interval = 32U;
    return cfg;
}

struct AdaptiveMtpEstimate {
    unsigned k = 0U;
    double expected_accepted = 0.0;
    double expected_tokens = 1.0;
    double p_all_accepted = 1.0;
    double expected_ms = 0.0;
    double tokens_per_ms = 0.0;
};

class AdaptiveMtpPlanner {
public:
    explicit AdaptiveMtpPlanner(AdaptiveMtpConfig cfg = {})
        : cfg_(sanitize_config(cfg)) {
        reset();
    }

    const AdaptiveMtpConfig &config() const { return cfg_; }

    void reset() {
        cond_accept_.fill(cfg_.initial_cond_accept);
        draft_step_ms_ = cfg_.draft_step_ms;
        verify_base_ms_ = cfg_.verify_base_ms;
        verify_marginal_ms_ = cfg_.verify_marginal_ms;
        rollback_penalty_ms_ = cfg_.rollback_penalty_ms;
        rounds_seen_ = 0U;
        last_k_ = 0U;
        rounds_since_probe_ = 0U;
    }

    void set_cond_accept_prior(std::size_t depth, double rate) {
        if (depth < kMaxAdaptiveMtpK) {
            cond_accept_[depth] = clamp01(rate);
        }
    }

    double cond_accept(std::size_t depth) const {
        return depth < kMaxAdaptiveMtpK ? cond_accept_[depth] : 0.0;
    }

    double draft_step_ms() const { return draft_step_ms_; }
    double verify_base_ms() const { return verify_base_ms_; }
    double verify_marginal_ms() const { return verify_marginal_ms_; }
    double rollback_penalty_ms() const { return rollback_penalty_ms_; }
    unsigned rounds_seen() const { return rounds_seen_; }
    unsigned last_k() const { return last_k_; }

    AdaptiveMtpEstimate estimate(unsigned k) const {
        AdaptiveMtpEstimate out{};
        out.k = k;
        double surv = 1.0;
        double exp_acc = 0.0;
        const unsigned capped = std::min(k, cfg_.max_k);
        for (unsigned i = 0; i < capped; ++i) {
            surv *= cond_accept_[i];
            exp_acc += surv;
        }
        out.expected_accepted = exp_acc;
        out.expected_tokens = 1.0 + exp_acc;
        out.p_all_accepted = (capped == 0U) ? 1.0 : surv;
        const double draft_ms = double(capped) * draft_step_ms_;
        const double verify_ms = verify_base_ms_ + double(capped) * verify_marginal_ms_;
        const double rb_ms = (capped == 0U) ? 0.0 : rollback_penalty_ms_ * (1.0 - out.p_all_accepted);
        out.expected_ms = std::max(draft_ms + verify_ms + rb_ms, 1e-6);
        out.tokens_per_ms = out.expected_tokens / out.expected_ms;
        return out;
    }

    // Chooses optimal K in [0, min(cfg_.max_k, remaining_tokens - 1, hard_cap)].
    unsigned choose_k(unsigned remaining_tokens, unsigned hard_cap = kMaxAdaptiveMtpK) {
        if (remaining_tokens <= 1U) return 0U;
        const unsigned max_allowed = std::min({cfg_.max_k, hard_cap, remaining_tokens - 1U});
        if (max_allowed == 0U) return 0U;

        unsigned best_k = 0U;
        double best_rate = -1.0;
        double last_k_rate = -1.0;
        for (unsigned k = 0; k <= max_allowed; ++k) {
            const double rate = estimate(k).tokens_per_ms;
            if (k == last_k_) last_k_rate = rate;
            if (rate > best_rate) {
                best_rate = rate;
                best_k = k;
            }
        }

        if (last_k_ <= max_allowed && best_k != last_k_ && last_k_rate > 0.0 &&
            cfg_.switch_hysteresis_rel > 0.0) {
            if (best_rate < last_k_rate * (1.0 + cfg_.switch_hysteresis_rel)) {
                best_k = last_k_;
            }
        }

        if (cfg_.probe_interval > 0U && best_k < max_allowed) {
            ++rounds_since_probe_;
            if (rounds_since_probe_ >= cfg_.probe_interval) {
                rounds_since_probe_ = 0U;
                best_k += 1U;
            }
        } else {
            rounds_since_probe_ = 0U;
        }

        last_k_ = best_k;
        return best_k;
    }

    // Updates conditional acceptance EMAs after a verify round.
    // `drafted_k`: number of draft tokens proposed this round.
    // `accepted`: number of prefix draft tokens accepted in [0, drafted_k].
    void observe_acceptance(unsigned drafted_k, unsigned accepted) {
        const unsigned clamped_k = std::min(drafted_k, cfg_.max_k);
        const unsigned clamped_acc = std::min(accepted, clamped_k);
        const double a = cfg_.accept_ema_alpha;

        // Every position i < clamped_acc was verified and accepted.
        for (unsigned i = 0; i < clamped_acc; ++i) {
            cond_accept_[i] = (1.0 - a) * cond_accept_[i] + a * 1.0;
        }
        // Position clamped_acc (if within drafted_k) was verified and rejected.
        // Deeper positions > clamped_acc were never reached and are left untouched.
        if (clamped_acc < clamped_k) {
            cond_accept_[clamped_acc] = (1.0 - a) * cond_accept_[clamped_acc];
        }
        ++rounds_seen_;
        last_k_ = clamped_k;
    }

    // Optional timing update from GPU events or wall-clock measurements.
    // Pass negative values for any component not measured this round.
    void observe_timings(unsigned drafted_k,
                         double total_draft_ms,
                         double verify_ms,
                         double rollback_ms = -1.0) {
        const double a = cfg_.timing_ema_alpha;
        if (drafted_k > 0U && total_draft_ms > 0.0) {
            const double per_step = total_draft_ms / double(drafted_k);
            draft_step_ms_ = (1.0 - a) * draft_step_ms_ + a * per_step;
        }
        if (verify_ms > 0.0) {
            if (drafted_k == 0U) {
                verify_base_ms_ = (1.0 - a) * verify_base_ms_ + a * verify_ms;
            } else {
                const double implied_marginal =
                    std::max(0.0, (verify_ms - verify_base_ms_) / double(drafted_k));
                verify_marginal_ms_ = (1.0 - a) * verify_marginal_ms_ + a * implied_marginal;
            }
        }
        if (rollback_ms >= 0.0) {
            rollback_penalty_ms_ = (1.0 - a) * rollback_penalty_ms_ + a * rollback_ms;
        }
    }

    void observe_round(unsigned drafted_k,
                       unsigned accepted,
                       double total_draft_ms = -1.0,
                       double verify_ms = -1.0,
                       double rollback_ms = -1.0) {
        observe_acceptance(drafted_k, accepted);
        observe_timings(drafted_k, total_draft_ms, verify_ms, rollback_ms);
    }

private:
    static double clamp01(double v) {
        return std::max(0.0, std::min(1.0, v));
    }

    static AdaptiveMtpConfig sanitize_config(AdaptiveMtpConfig c) {
        c.max_k = std::min(c.max_k, kMaxAdaptiveMtpK);
        c.accept_ema_alpha = std::max(1e-4, std::min(1.0, c.accept_ema_alpha));
        c.timing_ema_alpha = std::max(1e-4, std::min(1.0, c.timing_ema_alpha));
        c.initial_cond_accept = clamp01(c.initial_cond_accept);
        c.verify_base_ms = std::max(1e-3, c.verify_base_ms);
        c.verify_marginal_ms = std::max(0.0, c.verify_marginal_ms);
        c.draft_step_ms = std::max(0.0, c.draft_step_ms);
        c.rollback_penalty_ms = std::max(0.0, c.rollback_penalty_ms);
        c.switch_hysteresis_rel = std::max(0.0, c.switch_hysteresis_rel);
        return c;
    }

    AdaptiveMtpConfig cfg_{};
    std::array<double, kMaxAdaptiveMtpK> cond_accept_{};
    double draft_step_ms_ = 0.0;
    double verify_base_ms_ = 0.0;
    double verify_marginal_ms_ = 0.0;
    double rollback_penalty_ms_ = 0.0;
    unsigned rounds_seen_ = 0U;
    unsigned last_k_ = 0U;
    unsigned rounds_since_probe_ = 0U;
};

// Keep independent acceptance, timing and probe history for each exact batch size.
class AdaptiveMtpBuckets {
public:
    explicit AdaptiveMtpBuckets(AdaptiveMtpConfig cfg = {}) : cfg_(cfg) {}

    AdaptiveMtpPlanner &for_batch_size(std::size_t batch_size) {
        return planners_.try_emplace(batch_size, cfg_).first->second;
    }

private:
    AdaptiveMtpConfig cfg_;
    std::unordered_map<std::size_t, AdaptiveMtpPlanner> planners_;
};

// ---------------------------------------------------------------------------
// 2. Coupled Gumbel-Max Lossless Speculative Sampling (CPU Reference + Math)
// ---------------------------------------------------------------------------
//
// Mathematical contract (lossless under arbitrary temperature & min_p):
//   Let U_v = hash_uniform_01(seed, pos, v) in (0, 1) (open interval).
//   G_v = -ln(-ln(U_v)) ~ Gumbel(0, 1) i.i.d. across vocab id v.
//   Apply temperature scaling and min_p truncation identically to logits:
//     if temperature <= 0: greedy argmax
//     else:
//       p = softmax(logits / temperature)
//       p_max = max_v p_v
//       mask out v with p_v < min_p * p_max
//       log_p_masked_v = (p_v >= min_p * p_max && p_v > 0) ? ln(p_v) : -inf
//       sample = argmax_v (log_p_masked_v + G_v)
//
//   Because the SAME Gumbel vector G_v is shared between drafter and verifier
//   via the stateless hash (seed, pos, v), accepting draft token `d` iff
//     d == argmax_v (log_p_masked_v + G_v)
//   preserves the exact marginal distribution of the target model `p` with
//   zero extra host-device synchronization or draft-probability transfers.

inline std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Deterministic open-interval uniform in (2^-53, 1 - 2^-53] identical across
// CPU, CUDA, and HIP.
inline double hash_uniform_01(std::uint64_t seed, std::uint32_t pos, std::uint32_t token_id) {
    const std::uint64_t h = splitmix64(
        seed ^ (std::uint64_t(pos) * 0xD6E8FEB86659FD93ULL) ^
        (std::uint64_t(token_id) * 0xA0761D6478BD642FULL));
    // 53-bit mantissa mapped strictly away from 0 and 1 so log(-log(u)) is finite.
    constexpr double kInv2Pow53 = 1.0 / 9007199254740992.0; // 2^-53
    const std::uint64_t mant = (h >> 11) | 1ULL;
    const double u = double(mant) * kInv2Pow53;
    return std::min(1.0 - kInv2Pow53, std::max(kInv2Pow53, u));
}

inline double gumbel_noise(std::uint64_t seed, std::uint32_t pos, std::uint32_t token_id) {
    const double u = hash_uniform_01(seed, pos, token_id);
    return -std::log(-std::log(u));
}

struct SamplingParams {
    float temperature = 1.0f; // <= 0 means greedy argmax
    float min_p = 0.0f;       // [0, 1); mask tokens with p_v < min_p * max(p)
};

// Computes temperature-scaled, min_p-filtered probabilities over `logits`.
// Writes normalized probabilities into `probs_out` (same size as `logits`).
inline void compute_filtered_probs_cpu(const float *logits,
                                       std::size_t vocab,
                                       const SamplingParams &params,
                                       std::vector<double> &probs_out) {
    probs_out.assign(vocab, 0.0);
    if (vocab == 0) return;

    if (params.temperature <= 0.0f) {
        std::size_t best = 0;
        for (std::size_t v = 1; v < vocab; ++v) {
            if (logits[v] > logits[best]) best = v;
        }
        probs_out[best] = 1.0;
        return;
    }

    const double inv_t = 1.0 / double(params.temperature);
    double max_s = -std::numeric_limits<double>::infinity();
    for (std::size_t v = 0; v < vocab; ++v) {
        const double s = double(logits[v]) * inv_t;
        if (s > max_s) max_s = s;
    }

    double sum_exp = 0.0;
    for (std::size_t v = 0; v < vocab; ++v) {
        const double e = std::exp(double(logits[v]) * inv_t - max_s);
        probs_out[v] = e;
        sum_exp += e;
    }
    const double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;
    double p_max = 0.0;
    for (std::size_t v = 0; v < vocab; ++v) {
        probs_out[v] *= inv_sum;
        if (probs_out[v] > p_max) p_max = probs_out[v];
    }

    if (params.min_p > 0.0f) {
        const double thresh = double(std::min(params.min_p, 1.0f)) * p_max;
        double kept_sum = 0.0;
        for (std::size_t v = 0; v < vocab; ++v) {
            if (probs_out[v] < thresh) probs_out[v] = 0.0;
            else kept_sum += probs_out[v];
        }
        if (kept_sum > 0.0) {
            const double inv_kept = 1.0 / kept_sum;
            for (std::size_t v = 0; v < vocab; ++v) probs_out[v] *= inv_kept;
        } else {
            // Numerical safety fallback: keep argmax.
            std::size_t best = 0;
            for (std::size_t v = 1; v < vocab; ++v) {
                if (logits[v] > logits[best]) best = v;
            }
            probs_out.assign(vocab, 0.0);
            probs_out[best] = 1.0;
        }
    }
}

struct CoupledGumbelResult {
    bool accepted = false;
    std::uint32_t sampled_token = 0U;
};

// Samples a single token using coupled Gumbel-max noise with (temperature, min_p).
inline std::uint32_t sample_gumbel_max_cpu(const float *logits,
                                           std::size_t vocab,
                                           const SamplingParams &params,
                                           std::uint64_t seed,
                                           std::uint32_t pos) {
    if (vocab == 0) return 0U;
    if (params.temperature <= 0.0f) {
        std::size_t best = 0;
        for (std::size_t v = 1; v < vocab; ++v) {
            if (logits[v] > logits[best]) best = v;
        }
        return static_cast<std::uint32_t>(best);
    }

    std::vector<double> probs;
    compute_filtered_probs_cpu(logits, vocab, params, probs);

    std::uint32_t best_id = 0U;
    double best_score = -std::numeric_limits<double>::infinity();
    for (std::size_t v = 0; v < vocab; ++v) {
        if (probs[v] <= 0.0) continue;
        const double score = std::log(probs[v]) + gumbel_noise(seed, pos, static_cast<std::uint32_t>(v));
        if (score > best_score) {
            best_score = score;
            best_id = static_cast<std::uint32_t>(v);
        }
    }
    return best_id;
}

// Lossless coupled Gumbel-max verification step:
// accepts `draft_token` iff target's coupled Gumbel-max draw equals `draft_token`.
// Always returns `sampled_token` drawn from the exact target distribution.
inline CoupledGumbelResult coupled_gumbel_max_accept_cpu(const float *target_logits,
                                                         std::size_t vocab,
                                                         std::uint32_t draft_token,
                                                         const SamplingParams &params,
                                                         std::uint64_t seed,
                                                         std::uint32_t pos) {
    const std::uint32_t target_tok = sample_gumbel_max_cpu(target_logits, vocab, params, seed, pos);
    return CoupledGumbelResult{target_tok == draft_token, target_tok};
}

// ---------------------------------------------------------------------------
// 3. Lightweight GDP Row Rollback Log Contract (K <= 5)
// ---------------------------------------------------------------------------
//
// In gguf_nano_adapter.cuh, `GdpSnap` currently allocates `max_snaps = K + 1`
// FULL snapshots of both `memory` [heads, k_dim, v_dim] and `history`
// [heads, qkv_dim, conv_taps] per GDP layer:
//   full_bytes(K) = num_layers * (K + 1) * heads * (k_dim * v_dim + qkv_dim * conv_taps) * sizeof(float)
//
// For Nemochonk (heads=24, k_dim=128, v_dim=64, qkv_dim=704, conv_taps=4):
//   - per snapshot per layer: 24 * (8192 + 2816) * 4 B = 1,056,768 B (~1.01 MiB)
//   - at K=5 (6 snapshots): ~6.05 MiB per GDP layer
//
// `GdpRowRollbackLog` replaces full snapshots with a compact per-step undo log
// of size K <= 5:
//   - Recurrent delta per step t in [0..K-1]:
//       key row k_t [heads, k_dim], value delta dv_t [heads, v_dim],
//       decay factor exp_a_t [heads], gate beta_t [heads]
//     Rollback of step t applies the exact inverse rank-1 update:
//       M <- (M - outer(k_t, dv_t)) / exp_a_t
//   - Conv history ring:
//       Only the K displaced input columns [K, heads, qkv_dim] are needed to
//       shift the 4-tap window back to any `accepted in [0, K-1]`.
//
// For K=5, heads=24:
//   - delta log per layer: 5 * 24 * (128 + 64 + 2 + 704) * 4 B = 431,040 B (~0.41 MiB)
//   - ~14.7x less VRAM than 6 full snapshots AND writes/restores only K - accepted
//     small rows instead of full mem+hist D2D memcpys!

struct GdpLayerLayout {
    unsigned heads = 24U;
    unsigned k_dim = 128U;
    unsigned v_dim = 64U;
    unsigned qkv_dim = 704U;
    unsigned conv_taps = 4U;

    std::size_t mem_elems() const {
        return std::size_t(heads) * k_dim * v_dim;
    }
    std::size_t hist_elems() const {
        return std::size_t(heads) * qkv_dim * conv_taps;
    }
    std::size_t full_snapshot_bytes() const {
        return (mem_elems() + hist_elems()) * sizeof(float);
    }
    std::size_t step_delta_bytes() const {
        // k_t [H, K] + dv_t [H, V] + exp_a_t [H] + beta_t [H] + displaced_hist_col [H, QKV]
        const std::size_t per_head = std::size_t(k_dim) + v_dim + 2U + qkv_dim;
        return std::size_t(heads) * per_head * sizeof(float);
    }
};

struct GdpVramComparison {
    std::size_t full_snap_bytes = 0U;
    std::size_t rollback_log_bytes = 0U;
    double savings_ratio = 1.0;
};

inline GdpVramComparison compare_gdp_vram(const GdpLayerLayout &layout,
                                          unsigned num_gdp_layers,
                                          unsigned max_k) {
    const std::size_t full_b =
        std::size_t(num_gdp_layers) * std::size_t(max_k + 1U) * layout.full_snapshot_bytes();
    const std::size_t log_b =
        std::size_t(num_gdp_layers) * std::size_t(max_k) * layout.step_delta_bytes();
    const double ratio = (log_b > 0U) ? (double(full_b) / double(log_b)) : 1.0;
    return GdpVramComparison{full_b, log_b, ratio};
}

// SDK-free CPU reference implementation of the rank-1 undo log contract.
struct GdpRowRollbackLog {
    struct StepDelta {
        std::vector<float> k_row;          // [heads * k_dim]
        std::vector<float> v_delta;        // [heads * v_dim]
        std::vector<float> exp_a;          // [heads]
        std::vector<float> displaced_hist; // [heads * qkv_dim] (oldest tap evicted by this step)
    };

    GdpLayerLayout layout{};
    unsigned max_k = kMaxAdaptiveMtpK;
    unsigned recorded = 0U;
    std::array<StepDelta, kMaxAdaptiveMtpK> steps{};

    explicit GdpRowRollbackLog(GdpLayerLayout l = {}, unsigned k = kMaxAdaptiveMtpK)
        : layout(l), max_k(std::min(k, kMaxAdaptiveMtpK)) {
        for (auto &s : steps) {
            s.k_row.resize(std::size_t(layout.heads) * layout.k_dim, 0.0f);
            s.v_delta.resize(std::size_t(layout.heads) * layout.v_dim, 0.0f);
            s.exp_a.resize(std::size_t(layout.heads), 1.0f);
            s.displaced_hist.resize(std::size_t(layout.heads) * layout.qkv_dim, 0.0f);
        }
    }

    void clear() { recorded = 0U; }

    // Records step `t` forward state:
    //   M_{t+1} = exp_a_t * M_t + outer(k_t, v_delta_t)
    // and the oldest conv history column evicted when pushing the new qkv row.
    void record_step(unsigned t,
                     const float *k_row,
                     const float *v_delta,
                     const float *exp_a,
                     const float *displaced_hist) {
        if (t >= max_k) return;
        auto &s = steps[t];
        std::copy_n(k_row, s.k_row.size(), s.k_row.data());
        std::copy_n(v_delta, s.v_delta.size(), s.v_delta.data());
        std::copy_n(exp_a, s.exp_a.size(), s.exp_a.data());
        std::copy_n(displaced_hist, s.displaced_hist.size(), s.displaced_hist.data());
        if (t + 1U > recorded) recorded = t + 1U;
    }

    // Rolls `mem` [heads, k_dim, v_dim] and `hist` [heads, conv_taps, qkv_dim]
    // back to the exact state after `target_steps` (i.e. `accepted + 1`) steps.
    // Returns number of undone steps.
    unsigned rollback_to(unsigned target_steps, float *mem, float *hist) const {
        if (target_steps >= recorded) return 0U;
        unsigned undone = 0U;
        const std::size_t H = layout.heads;
        const std::size_t K = layout.k_dim;
        const std::size_t V = layout.v_dim;
        const std::size_t Q = layout.qkv_dim;
        const std::size_t Taps = layout.conv_taps;

        for (unsigned step_plus_1 = recorded; step_plus_1 > target_steps; --step_plus_1) {
            const auto &s = steps[step_plus_1 - 1U];
            for (std::size_t h = 0; h < H; ++h) {
                const float inv_a = (std::fabs(s.exp_a[h]) > 1e-12f) ? (1.0f / s.exp_a[h]) : 1.0f;
                float *mh = mem + h * K * V;
                const float *kh = s.k_row.data() + h * K;
                const float *vh = s.v_delta.data() + h * V;
                for (std::size_t i = 0; i < K; ++i) {
                    const float ki = kh[i];
                    float *row = mh + i * V;
                    for (std::size_t j = 0; j < V; ++j) {
                        row[j] = (row[j] - ki * vh[j]) * inv_a;
                    }
                }
                // Shift conv history window right (undo oldest-evict) and restore tap 0.
                float *hh = hist + h * Taps * Q;
                for (std::size_t tap = Taps - 1U; tap > 0U; --tap) {
                    std::copy_n(hh + (tap - 1U) * Q, Q, hh + tap * Q);
                }
                std::copy_n(s.displaced_hist.data() + h * Q, Q, hh);
            }
            ++undone;
        }
        return undone;
    }
};

} // namespace strix::spec
