#pragma once

// SCL (selective contrastive lookahead): an optional, training-free quality lever. Default OFF on every model.
//
// Per emitted token, after the final logits exist:
//  1. margin = z1 - z2 of the final logits. margin >= tau -> keep the plain pick (no extra work, same bits).
//  2. tau_branch <= margin < tau -> contrast: among the plausible set (final log-probability within
//     log(plausible) of the head), pick argmax of logp_final - alpha * logp_tap, where the tap logits are the
//     declared intermediate layer's residual (kept in the shared residual_mix bank) projected by the same head.
//  3. margin < tau_branch -> lookahead: the top `branches` candidates are each extended `depth` rows by the
//     engine's existing drafter. Each scored window is discarded. The branch with the best mean verified
//     log-probability gives the committed token.
// The LoopCD primitive has no decoder binding yet. It extrapolates the last pass's hidden state:
//     h' = h_T + beta * (h_T - h_{T-1}).
// Everything here is plain arithmetic shared by the host, HIP and CUDA (one body); engines only declare data
// (tau, tau_branch, alpha, plausible, tap_layer, branches, depth, beta) in their model specification.

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "strix/env_flags.hpp"
#include "strix/session/slot_rows.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_SCL_HD __host__ __device__
#else
#define STRIX_SCL_HD
#endif

namespace strix::quality::scl {

inline constexpr std::uint32_t kMaxBranches = 4;
inline constexpr std::uint32_t kMaxDepth = 8;

struct Params {
    bool on = false;
    float tau = 1.0f;          // logit margin below which SCL acts
    float tau_branch = 0.25f;  // margin below which the lookahead runs (<= tau)
    float alpha = 0.5f;        // contrast weight of the tap
    float plausible = 0.1f;    // plausible set: p >= plausible * p_max
    std::uint32_t tap_layer = 0;  // 0 = no contrast tap declared (contrast level skipped)
    std::uint32_t branches = 2;
    std::uint32_t depth = 4;
    float loopcd_beta = 0.0f;  // 0 = LoopCD arm off
    [[nodiscard]] std::uint32_t lookahead_rows() const noexcept { return branches * depth; }
};

inline void validate_beta(double beta) {
    if (beta != 0.0) throw std::invalid_argument("scl: LoopCD is unsupported by this decoder, beta must be 0");
}

inline void validate(const Params& p) {
    if (!(p.tau >= 0.0f) || !(p.tau_branch >= 0.0f) || p.tau_branch > p.tau)
        throw std::invalid_argument("scl: need 0 <= tau_branch <= tau");
    if (!(p.alpha >= 0.0f) || !(p.plausible > 0.0f && p.plausible <= 1.0f))
        throw std::invalid_argument("scl: need alpha >= 0 and 0 < plausible <= 1");
    if (p.branches < 2 || p.branches > kMaxBranches) throw std::invalid_argument("scl: branches must be 2..4");
    if (p.depth < 1 || p.depth > kMaxDepth) throw std::invalid_argument("scl: depth must be 1..8");
    validate_beta(p.loopcd_beta);
}

// Parses "off", "on" or "on:key=value,..." (keys tau, tau_branch, alpha, plausible, tap, b, d, beta) over the
// model's declared defaults. The model data are the defaults; the switch is the only thing that turns SCL on.
[[nodiscard]] inline Params parse(std::string_view text, Params model) {
    model.on = false;
    if (text.empty() || text == "off" || text == "0") return model;
    std::string_view rest;
    if (text == "on" || text == "1") {
    } else if (text.substr(0, 3) == "on:") {
        rest = text.substr(3);
    } else {
        throw std::invalid_argument("scl: expected off|on|on:key=value,...");
    }
    model.on = true;
    while (!rest.empty()) {
        const auto comma = rest.find(',');
        const std::string_view item = rest.substr(0, comma);
        rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
        const auto eq = item.find('=');
        if (eq == std::string_view::npos) throw std::invalid_argument("scl: item without '='");
        const std::string key(item.substr(0, eq));
        const std::string value(item.substr(eq + 1));
        char* end = nullptr;
        errno = 0;
        const double v = std::strtod(value.c_str(), &end);
        if (value.empty() || end != value.c_str() + value.size()) throw std::invalid_argument("scl: bad value " + value);
        if (key == "tau") model.tau = static_cast<float>(v);
        else if (key == "tau_branch") model.tau_branch = static_cast<float>(v);
        else if (key == "alpha") model.alpha = static_cast<float>(v);
        else if (key == "plausible") model.plausible = static_cast<float>(v);
        else if (key == "beta") {
            if (errno == ERANGE) throw std::invalid_argument("scl: beta out of range, beta must be 0");
            validate_beta(v);  // reject before a small nonzero value can round to float zero
            model.loopcd_beta = 0.0f;
        } else if (key == "tap" || key == "b" || key == "d") {
            if (v < 0 || v != std::floor(v)) throw std::invalid_argument("scl: " + key + " must be an integer");
            const auto u = static_cast<std::uint32_t>(v);
            (key == "tap" ? model.tap_layer : key == "b" ? model.branches : model.depth) = u;
        } else {
            throw std::invalid_argument("scl: unknown key " + key);
        }
    }
    validate(model);
    return model;
}

// CLI value first, then STRIX_SCL, else off.
[[nodiscard]] inline Params resolve(std::string_view cli, const Params& model) {
    if (!cli.empty()) return parse(cli, model);
    if (const char* env = ::strix::envcfg::text("STRIX_SCL")) return parse(env, model);
    return parse("off", model);
}

struct Top2 {
    std::uint32_t first = 0;
    std::uint32_t second = 0;
    float z1 = -std::numeric_limits<float>::infinity();
    float z2 = -std::numeric_limits<float>::infinity();
    [[nodiscard]] STRIX_SCL_HD float margin() const { return z1 - z2; }
};

// Ties keep the lowest index, as the greedy pick does.
STRIX_SCL_HD inline void top2_push(Top2& t, std::uint32_t i, float z) {
    if (z > t.z1) {
        t.z2 = t.z1; t.second = t.first; t.z1 = z; t.first = i;
    } else if (z > t.z2) {
        t.z2 = z; t.second = i;
    }
}

[[nodiscard]] inline Top2 top2(std::span<const float> logits) {
    Top2 t;
    for (std::size_t i = 0; i < logits.size(); ++i) top2_push(t, static_cast<std::uint32_t>(i), logits[i]);
    return t;
}

enum class Level : std::uint8_t { keep, contrast, lookahead };

[[nodiscard]] STRIX_SCL_HD inline Level decide(float margin, bool on, float tau, float tau_branch, bool has_tap) {
    if (!on || !(margin < tau)) return Level::keep;
    if (margin < tau_branch) return Level::lookahead;
    return has_tap ? Level::contrast : Level::keep;
}
[[nodiscard]] inline Level decide(const Top2& t, const Params& p) {
    return decide(t.margin(), p.on, p.tau, p.tau_branch, p.tap_layer != 0);
}

[[nodiscard]] inline double log_sum_exp(std::span<const float> z) {
    double m = -std::numeric_limits<double>::infinity();
    for (float v : z) m = std::max(m, static_cast<double>(v));
    double s = 0.0;
    for (float v : z) s += std::exp(static_cast<double>(v) - m);
    return m + std::log(s);
}

// Layer contrast over the plausible set of the final logits. Returns the final greedy pick when alpha = 0.
// The score is logp_final - alpha * logp_tap; both log-normalisers are constant over the set and do not move the
// argmax, so only the raw logits are compared (no full-vocabulary log-sum-exp per contrast token).
[[nodiscard]] inline std::uint32_t contrast_pick(std::span<const float> final_logits, std::span<const float> tap_logits,
                                                 const Params& p) {
    if (final_logits.size() != tap_logits.size() || final_logits.empty())
        throw std::invalid_argument("scl: contrast needs equal non-empty logit rows");
    const double zmax = static_cast<double>(top2(final_logits).z1);
    const double cut = zmax + std::log(static_cast<double>(p.plausible));
    std::uint32_t best = 0;
    double best_score = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < final_logits.size(); ++i) {
        const double zf = final_logits[i];
        if (zf < cut) continue;
        const double score = zf - static_cast<double>(p.alpha) * static_cast<double>(tap_logits[i]);
        if (score > best_score) {
            best_score = score;
            best = static_cast<std::uint32_t>(i);
        }
    }
    return best;
}

// Lookahead rows: branch b is staged on scratch slot scratch[b] with `depth` rows. Row 0 of a branch is its candidate
// token, rows 1..depth-1 the drafter's continuation. tokens are in lane order (branch-major), as stage_slot_rows takes.
struct LookaheadPlan {
    std::vector<session::SlotRows> lanes;
    std::vector<std::int32_t> tokens;
};

[[nodiscard]] inline LookaheadPlan plan_lookahead(std::span<const std::uint32_t> scratch,
                                                  std::span<const std::int32_t> candidates,
                                                  std::span<const std::int32_t> drafts, const Params& p) {
    if (scratch.size() != p.branches || candidates.size() != p.branches)
        throw std::invalid_argument("scl: one scratch slot and one candidate per branch");
    const std::size_t tail = p.depth - 1;
    if (drafts.size() != p.branches * tail) throw std::invalid_argument("scl: drafts must be branches x (depth - 1)");
    LookaheadPlan plan;
    plan.lanes.reserve(p.branches);
    plan.tokens.reserve(p.lookahead_rows());
    for (std::uint32_t b = 0; b < p.branches; ++b) {
        plan.lanes.push_back({scratch[b], p.depth});
        plan.tokens.push_back(candidates[b]);
        for (std::size_t r = 0; r < tail; ++r) plan.tokens.push_back(drafts[b * tail + r]);
    }
    return plan;
}

// Branch score: root log-probability (from the current final row) plus the verified log-probabilities of the
// branch's next tokens (row r scores token r + 1 of the branch), normalised by the scored count. row_logprob holds
// branches x (depth - 1) entries in plan order; -inf marks a row past the first verifier mismatch, which ends the
// branch's scored prefix. Compare verified branches at their common depth. Use roots only if none was verified.
struct BranchChoice {
    std::uint32_t branch = 0;
    double score = -std::numeric_limits<double>::infinity();
};

[[nodiscard]] inline BranchChoice choose_branch(std::span<const double> root_logprob, std::span<const double> row_logprob,
                                                const Params& p) {
    const std::size_t tail = p.depth - 1;
    if (root_logprob.size() != p.branches || row_logprob.size() != p.branches * tail)
        throw std::invalid_argument("scl: choose_branch shape");
    std::size_t common = 0;
    for (std::size_t b = 0; b < p.branches; ++b) {
        if (!std::isfinite(root_logprob[b])) continue;
        std::size_t count = 0;
        while (count < tail && std::isfinite(row_logprob[b * tail + count])) ++count;
        if (count != 0 && (common == 0 || count < common)) common = count;
    }
    BranchChoice best;
    for (std::uint32_t b = 0; b < p.branches; ++b) {
        if (!std::isfinite(root_logprob[b])) continue;
        // EOS and empty drafts supplied no target evidence.
        if (common && !std::isfinite(row_logprob[b * tail])) continue;
        double sum = root_logprob[b];
        for (std::size_t r = 0; r < common; ++r) sum += row_logprob[b * tail + r];
        const double score = sum / static_cast<double>(1 + common);
        if (score > best.score) best = {b, score};
    }
    return best;
}

// Every scratch lane is discarded after the choice: keep 0 for commit_slot_rows. The committed token re-enters the
// live slot through the normal one-row path, so the live slot's state is the plain decoder's.
[[nodiscard]] inline std::vector<std::uint32_t> discard_all(const LookaheadPlan& plan) {
    return std::vector<std::uint32_t>(plan.lanes.size(), 0u);
}

// LoopCD extrapolation over a native loop's last two passes (one body on host, HIP and CUDA).
STRIX_SCL_HD inline float loopcd(float last, float previous, float beta) { return last + beta * (last - previous); }

inline void loopcd(std::span<float> last, std::span<const float> previous, float beta) {
    if (last.size() != previous.size()) throw std::invalid_argument("scl: loopcd shape");
    if (beta == 0.0f) return;  // off: bits untouched
    for (std::size_t i = 0; i < last.size(); ++i) last[i] = loopcd(last[i], previous[i], beta);
}

}  // namespace strix::quality::scl
