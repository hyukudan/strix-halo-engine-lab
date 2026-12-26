#pragma once

#include "strix/spec/verify/speculation_rng.hpp"

#include <algorithm>
#include <bitset>
#include <memory>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix {

enum class SamplingPolicyIdentity : std::uint8_t { legacy_v1, canonical_zero_v2, keyed_race_v3 };

// Sampling identity `sampling-v1` (temperature > 0; temperature 0 is greedy and
// never reaches this code). Over the FP32 logits of one row, in this order:
//   1. z = logit / temperature (double); m = max z. Every logit must be finite.
//   1a. z - m is computed as (logit - max logit) / temperature in double.
//   2. Keep z - m >= -40 (the dropped mass is at most vocabulary * e^-40 of the
//      total, about 1e-12 for a 248k vocabulary) and, with min_p > 0,
//      z - m >= ln(min_p) (p >= min_p * p_max).
//   3. top_k > 0: keep the top_k entries by (z desc, token id asc).
//   4. Weights w = exp(z - m); with top_p < 1, keep the shortest prefix in
//      (w desc, token id asc) order whose weight sum reaches top_p of the total.
//   5. Normalize. Inverse-CDF sampling walks the kept entries in their stored
//      order: token id ascending, or (w desc, id asc) when top_p < 1.
// Draft rows use the same transform over the draft head's rows; a draft
// vocabulary subset only restricts the support of q.
// keyed_race_v3 uses the same support filters, then picks the maximum of (z + Gumbel(seed, position, id)).
// Score ties go to the lowest token id. This is a separate seeded identity and requires coupled verification.
struct TokenSamplingPolicy {
    float temperature = 0.0F;
    std::uint32_t top_k = 0;
    float top_p = 1.0F;
    float min_p = 0.0F;
    std::uint64_t seed = 0;
    SamplingPolicyIdentity identity = SamplingPolicyIdentity::legacy_v1;
};

inline constexpr float kMaxSamplingTemperature = 100.0F;

// Validate both the spelling's value and the operand the sampler will use.
// In particular a positive underflow must never silently select greedy.
[[nodiscard]] constexpr bool sampling_parameter_valid(double value, double lower, double upper,
                                                       bool open_lower = false, bool open_upper = false) noexcept {
    if (!(value >= lower && value <= upper)) return false;
    const auto narrowed = static_cast<float>(value);
    return !(value > 0.0 && narrowed == 0.0F) && (!open_lower || narrowed > lower) && (!open_upper || narrowed < upper);
}

[[nodiscard]] bool token_sampling_enabled(const TokenSamplingPolicy&) noexcept;
// Throws unless temperature is finite in [0, 100], top_p in (0, 1], min_p in [0, 1).
void validate_token_sampling_policy(const TokenSamplingPolicy&);

// Shared arithmetic for full keyed rows and conservative screened intervals.
[[nodiscard]] double token_sampling_logit_cutoff(const TokenSamplingPolicy&) noexcept;
[[nodiscard]] inline double token_sampling_logit_offset(float logit, float maximum, float temperature) noexcept {
    return (static_cast<double>(logit) - static_cast<double>(maximum)) / static_cast<double>(temperature);
}
[[nodiscard]] double keyed_token_sampling_noise(std::uint64_t seed, std::uint64_t position, std::uint32_t token);
// Non-zero identity of the sampling policy and its parameters (seed excluded).
[[nodiscard]] std::uint64_t token_sampling_policy_identity(const TokenSamplingPolicy&);
// Counter-based random identity: seed, a request identity (1 = the single-request identity every sampler used
// before request identities existed) and the policy identity.
[[nodiscard]] SpeculationRngIdentity token_sampling_rng(const TokenSamplingPolicy&,std::uint64_t request_identity = 1);
// The request identity of a new request: always 1, the command line's, so one seed and policy give one token stream
// on every entry point whatever arrived before. STRIX_SAMPLING_REQUEST_IDENTITY accepts unset, empty, 0 or single;
// the retired arrival-order mode (counter) and any other value throw std::invalid_argument.
[[nodiscard]] std::uint64_t next_token_sampling_request_identity();
// False for every accepted STRIX_SAMPLING_REQUEST_IDENTITY value; throws for counter or any other value.
[[nodiscard]] bool token_sampling_request_identity_counts();
// Temperature of a policy whose temperature was not given: 1 when a filter (top_k > 0, top_p < 1 or min_p > 0) was
// given, otherwise 0 (greedy): the shared serial command line's rule. HTTP has separate model and deployment defaults.
// The filters are the float values the sampler sees: resolve after narrowing, so top_p = 0.999999999 (1.0F) is no filter.
[[nodiscard]] constexpr float omitted_token_sampling_temperature(std::uint32_t top_k, float top_p,
                                                                 float min_p) noexcept {
    return top_k != 0U || top_p < 1.0F || min_p > 0.0F ? 1.0F : 0.0F;
}

// How a drafted row is decided. Neither choice changes the policy identity or the plain (no-draft) decision.
//   rejection (default): speculative sampling; the draft is drawn with U(n, draft) and accepted with U(n, accept),
//     otherwise the residual is sampled with U(n, residual). Exact in distribution; the tokens of one seed depend
//     on which rows carried drafts.
//   coupled: the row is decided as without a draft, sample(p, U(n, plain)); the draft is accepted when it equals
//     that token. Drafts are drawn with the same U(n, plain) from q (or q's first-max entry below
//     `argmax_draft_below`). The tokens of one seed equal plain sampling's under any draft or window choice.
enum class SampledAcceptance : std::uint8_t {rejection = 0, coupled = 1};
struct TokenSamplerOptions {
    SampledAcceptance acceptance = SampledAcceptance::rejection;
    // Coupled CDF only: temperatures below this draft the first-max entry of q (top-k 1).
    float argmax_draft_below = 0.7F;
    std::uint64_t request_identity = 1;
    // Test-only forced rejection (gates; coupled only): in every verified window, the drafted row with this index
    // (the number of drafts accepted before it), when its draft was accepted, is decided as rejected instead: it
    // keeps its token and the rows after it are dropped and decided again in later cycles. The tokens are those of
    // plain sampling either way; this exercises rollback and continuation after a rejection at a chosen depth.
    // forced_rejection_rotate: row = (window index) mod 8 (every depth; at R8 the eighth window forces nothing).
    static constexpr std::uint32_t forced_rejection_off = UINT32_MAX, forced_rejection_rotate = UINT32_MAX - 1U;
    std::uint32_t force_reject_row = forced_rejection_off;
    bool trace_rng = false;  // diagnostic observer; absent from the sampling policy and RNG identity
};
// STRIX_MTP_SAMPLED_ACCEPT=rejection|coupled (unset: `unset_acceptance`, rejection unless the entry says otherwise;
// Qwen's command line and HTTP server both pass coupled), STRIX_MTP_SAMPLED_ARGMAX_BELOW=T (default 0.7,
// 0 = always sample drafts), STRIX_MTP_SAMPLED_FORCE_REJECT=0..7|rotate (test-only, unset: off; requires coupled);
// request identity 1.
[[nodiscard]] TokenSamplerOptions token_sampler_options_from_environment(
    SampledAcceptance unset_acceptance = SampledAcceptance::rejection);
// Resolve and validate the environment before loading a model, starting ranks or accepting requests.
// Keep the returned options for execution so the entry point uses the policy it admitted.
TokenSamplerOptions validate_sampling_startup_environment(
    SampledAcceptance unset_acceptance = SampledAcceptance::rejection);
// Startup validation for a route whose verifier implements one acceptance rule only: an explicit
// STRIX_MTP_SAMPLED_ACCEPT naming the other rule is refused here, never replaced after admission.
TokenSamplerOptions validate_sampling_startup_environment_only(SampledAcceptance supported, const char* route);

// Kept entries in sampling order with normalized probabilities.
class TokenDistribution {
public:
    [[nodiscard]] std::span<const std::uint32_t> tokens() const noexcept {return tokens_;}
    [[nodiscard]] std::span<const double> probabilities() const noexcept {return probabilities_;}
    [[nodiscard]] double probability(std::uint32_t token) const;
    [[nodiscard]] std::uint32_t sample(double uniform) const;
    [[nodiscard]] bool empty() const noexcept {return tokens_.empty();}
private:
    friend TokenDistribution make_token_distribution(std::span<const float>,std::span<const std::uint32_t>,
        const TokenSamplingPolicy&);
    friend TokenDistribution make_token_distribution_from_probabilities(std::span<const std::uint32_t>,
        std::span<const double>);
    friend struct TokenSamplingScratch;
    std::vector<std::uint32_t> tokens_;
    std::vector<double> probabilities_;
    std::vector<std::uint32_t> by_token_; // indices into tokens_, token id ascending
};

// ids empty: entry i is token i. Otherwise ids[i] is entry i's token (distinct).
[[nodiscard]] TokenDistribution make_token_distribution(std::span<const float> logits,
    std::span<const std::uint32_t> ids,const TokenSamplingPolicy&);

// Selects one token with the same normalized additions as make_token_distribution(...).sample(uniform).
// A direct draw reuses worker scratch and does not build a probability lookup index.
[[nodiscard]] std::uint32_t sample_token_row(std::span<const float> logits,std::span<const std::uint32_t> ids,
    const TokenSamplingPolicy&,double uniform);

// A distribution computed elsewhere (the device path): the entries with a positive probability, in the given
// order, with their probabilities as given.
[[nodiscard]] TokenDistribution make_token_distribution_from_probabilities(std::span<const std::uint32_t> tokens,
    std::span<const double> probabilities);

// Device-resident draft distribution (drafts sampled on the device): probabilities over `count` token ids in
// ascending order, 0 for ids outside the distribution. Valid until the next draft chain.
struct TokenDraftDevice {
    const std::uint32_t* tokens = nullptr;
    const double* probabilities = nullptr;
    std::uint32_t count = 0;
};

// A sampled draft and the distribution it was drawn from. The position is the
// absolute position of the token the draft proposes. A draft sampled on the
// device carries `device` and an empty `distribution`.
struct TokenDraft {
    std::uint64_t position = 0;
    std::uint32_t token = 0;
    TokenDistribution distribution;
    TokenDraftDevice device;
};

struct TokenDecision {
    std::uint32_t token = 0;
    bool drafted = false,accepted = false,residual = false;
    bool forced = false; // test-only forced rejection (TokenSamplerOptions::force_reject_row): accepted -> rejected
};

// Standard speculative sampling with explicit uniforms: without a draft the
// token is sampled from p with u_plain; with a draft d ~ q it is accepted when
// u_accept * q(d) < p(d), otherwise sampled from normalize(max(0, p - q)) with
// u_residual (the residual covers the full target support; q is zero outside
// the draft vocabulary). A rejected decision never returns the draft token.
[[nodiscard]] TokenDecision decide_token(const TokenDistribution& p,const TokenDraft* draft,
    double u_plain,double u_accept,double u_residual);
// The coupled decision: the token is p.sample(u_plain) with or without a draft; a draft is accepted when it equals
// that token (q is not read).
[[nodiscard]] TokenDecision decide_token_coupled(const TokenDistribution& p,const TokenDraft* draft,double u_plain);

struct TokenSamplerStats {
    std::uint64_t drafts = 0,plain = 0,accepted = 0,rejected = 0;
    std::uint64_t forced = 0; // forced rejections (also counted in rejected)
};

// Uniforms are keyed by (policy RNG, absolute position, draw class), so one
// position draws the same values however it is reached (window row, serial
// step or a replay after a restored window).
struct LogitPatch {
    struct Entry { std::uint32_t token; float delta; };
    Entry entries[17]{};
    unsigned size = 0;
    std::uint32_t force = UINT32_MAX;
};

// Bounded two-token hash chains. Positions are one-based, so zero terminates a chain.
// Check collisions against the ring and never follow a link outside the live window.
class DryPenalty {
public:
    void push(std::uint32_t token, bool breaker = false, bool soft = false) noexcept {
        if (breaker) { start_ = count_; return; }
        ++count_;
        tokens_[count_ % window] = token;
        soft_[count_ % window] = soft;
        if (count_ - start_ >= 2) {
            auto& head = heads_[bucket()];
            previous_[count_ % window] = head;
            head = count_;
        }
    }
    void push_soft(std::uint32_t token) noexcept { push(token, false, true); }
    unsigned echo() const noexcept {
        unsigned longest = 0;
        matches(64, [&](unsigned, unsigned length, unsigned) { longest = std::max(longest, length); });
        return longest;
    }
    // Zero retains the v2 cap and unbounded short penalty.
    void append(LogitPatch& patch, unsigned min_hits = 0, bool long_only = false) const noexcept {
        struct Hit { unsigned token, count; };
        Hit hits[16]{};
        unsigned used = 0;
        matches(min_hits ? 64U : 24U, [&](unsigned end, unsigned length, unsigned short_length) {
            if (soft_[(end + 1) % window]) return;
            const auto next = tokens_[(end + 1) % window];
            unsigned score = long_only ? 0 : short_length;
            if (min_hits && length >= 16 && length > short_length) {
                unsigned k = 0;
                while (k < used && hits[k].token != next) ++k;
                if (k == used) hits[used++] = {next, 0};
                if (++hits[k].count >= min_hits) score = length;
            }
            if (score < 3) return;
            float delta = -0.8F;
            for (unsigned j = 3; j < score; ++j) delta *= 1.75F;
            if (min_hits) delta = std::max(delta, -40.F);
            unsigned i = 0;
            while (i < patch.size && patch.entries[i].token != next) ++i;
            if (i < patch.size) patch.entries[i].delta = std::min(patch.entries[i].delta, delta);
            else if (i < 17) patch.entries[patch.size++] = {next, delta};
        });
    }
private:
    template<class Visit>
    void matches(unsigned cap, Visit visit) const noexcept {
        if (count_ - start_ < 3) return;
        const auto floor = count_ > window ? std::max(start_, count_ - window) : start_;
        auto end = previous_[count_ % window];
        for (unsigned probe = 0; probe < 16 && end > floor; ++probe, end = previous_[end % window]) {
            unsigned length = 0, prefix = 0;
            while (length < cap && end - length > floor) {
                const auto a = (end - length) % window, b = (count_ - length) % window;
                if (tokens_[a] != tokens_[b]) break;
                if (prefix == length && !soft_[a] && !soft_[b]) ++prefix;
                ++length;
            }
            if (length) visit(end, length, prefix);
        }
    }
    static constexpr unsigned window = 2048;
    std::bitset<window> soft_;
    std::uint32_t tokens_[window]{}, previous_[window]{}, heads_[window]{};
    std::uint32_t count_ = 0, start_ = 0;
    unsigned bucket() const noexcept {
        return (tokens_[(count_ - 1) % window] * 2654435761U + tokens_[count_ % window]) % window;
    }
};

// Only committed target decisions mutate the request state. A speculative window
// may project its draft prefix on an isolated copy before the coupled decision.
struct SamplingHistory {
    virtual std::shared_ptr<SamplingHistory> fresh(unsigned limit) const = 0;
    virtual ~SamplingHistory() = default;
    virtual void commit(std::uint32_t token) noexcept = 0;
    virtual LogitPatch patch() const noexcept = 0;
    virtual std::unique_ptr<SamplingHistory> preview() const = 0;
};

// Singleton support implements argmax while retaining target history on device.
inline TokenSamplingPolicy guarded_greedy_policy() noexcept { return {1.F, 1U}; }

// Apply after penalties and bias. Forced control rows bypass the draw.
inline void apply_logit_patch(std::span<float> row, const LogitPatch& patch) {
    for (unsigned i = 0; i < patch.size; ++i) {
        const auto [id, delta] = patch.entries[i];
        if (id >= row.size()) throw std::out_of_range("history token outside vocabulary");
        row[id] += delta;
    }
}

// Rows belong to one request. A later target survives only if its draft prefix did.
template<class Input, class Apply>
void patch_target_rows(const SamplingHistory* history, std::size_t rows, Input input, Apply apply) {
    if (!history || !rows) return;
    auto shadow = rows > 1 ? history->preview() : nullptr;
    if (rows > 1 && !shadow) return;
    for (std::size_t i = 0; i < rows; ++i) {
        if (i) shadow->commit(input(i));
        apply(i, (shadow ? shadow.get() : history)->patch());
    }
}

class TokenSampler {
public:
    // Options from the environment. keyed_race_v3 defaults to coupled acceptance.
    explicit TokenSampler(TokenSamplingPolicy);
    TokenSampler(TokenSamplingPolicy,TokenSamplerOptions);
    [[nodiscard]] const TokenSamplingPolicy& policy() const noexcept {return policy_;}
    // The transform drafts are drawn with: the policy, or with top-k 1 under coupled acceptance below
    // argmax_draft_below.
    [[nodiscard]] const TokenSamplingPolicy& draft_policy() const noexcept {return draft_policy_;}
    [[nodiscard]] const TokenSamplerOptions& options() const noexcept {return options_;}
    [[nodiscard]] const SpeculationRngIdentity& rng_identity() const noexcept {return rng_;}
    [[nodiscard]] bool keyed() const noexcept {return policy_.identity==SamplingPolicyIdentity::keyed_race_v3;}
    [[nodiscard]] bool coupled() const noexcept {return options_.acceptance==SampledAcceptance::coupled;}
    [[nodiscard]] TokenDraft draft(std::span<const float> logits,std::span<const std::uint32_t> ids,
        std::uint64_t position);
    // Deterministic proposal from committed history. The rejection verifier uses q(token) = 1.
    [[nodiscard]] TokenDraft draft_point(std::uint32_t token,std::uint64_t position);
    [[nodiscard]] TokenDecision decide(std::span<const float> logits,std::uint64_t position,const TokenDraft* draft);
    // Exact decision over a certified subset of the row with original token ids (e.g. merged per-rank top-K union).
    [[nodiscard]] TokenDecision decide_candidates(std::span<const float> logits,std::span<const std::uint32_t> ids,
        std::uint64_t position,const TokenDraft* draft);
    // Evaluate a row before the caller decides which part of the window it will commit.
    [[nodiscard]] TokenDecision decide_patched(std::span<const float> logits, std::uint64_t position,
                                               const TokenDraft* draft) const {
        return decide_candidates_uncounted(logits, {}, position, draft);
    }
    [[nodiscard]] TokenDecision decide_uncounted(std::span<const float> logits,std::uint64_t position,const TokenDraft* draft) const;
    // A certified subset of the full row, with its original token ids. The caller must retain the row maximum and
    // enough of the row to preserve the full keyed winner and the filter decisions that affect it.
    [[nodiscard]] TokenDecision decide_keyed_candidates(std::span<const float> logits,
        std::span<const std::uint32_t> ids,std::uint64_t position,const TokenDraft* draft);
    // Rows of one verification decided in order: row r chooses the token at
    // first_position + r using drafts[r] when r < drafts.size(). Stops after
    // the first row without a draft, the first rejected row, an EOS token or
    // max_rows. logits(r) supplies row r's full-vocabulary logits.
    [[nodiscard]] std::vector<TokenDecision> decide_rows(std::uint32_t max_rows,std::uint64_t first_position,
        std::span<const TokenDraft> drafts,std::span<const std::uint32_t> eos_tokens,
        const std::function<std::span<const float>(std::uint32_t)>& logits);
    [[nodiscard]] const TokenSamplerStats& stats() const noexcept {return stats_;}
    // The uniforms decide() draws for a position (accept and residual are 0 without a draft or when coupled), and the
    // statistics update of one decision: for a caller that computes the decision elsewhere (the device path).
    struct Uniforms {double plain = 0.0,accept = 0.0,residual = 0.0;};
    [[nodiscard]] Uniforms uniforms(std::uint64_t position,bool drafted) const;
    // Ordered digest of issued target uniforms (position and each double's bits), when receipt tracing is on.
    [[nodiscard]] std::optional<std::uint64_t> rng_digest() const noexcept {return rng_digest_;}
    std::shared_ptr<SamplingHistory> history{};
    void count(const TokenDecision& decision) noexcept;
    // Window rows decided elsewhere (the device path) follow decide_rows: begin_window() once per window, then
    // force_rejection(decision, row) on each decided row before count(). Both are no-ops unless a forced rejection
    // is configured.
    void begin_window() noexcept {++windows_;}
    void force_rejection(TokenDecision& decision,std::uint32_t row) const noexcept;
    // The same for draft(): the proposal uniform of a position (coupled: the position's plain uniform) and the
    // draft count. The CDF uniform APIs refuse keyed_race_v3.
    [[nodiscard]] double draft_uniform(std::uint64_t position) const;
    void count_draft() noexcept {++stats_.drafts;}
private:
    [[nodiscard]] TokenDecision decide_candidates_uncounted(std::span<const float> logits,
        std::span<const std::uint32_t> ids,std::uint64_t position,const TokenDraft* draft) const;
    [[nodiscard]] TokenDecision decide_keyed_uncounted(std::span<const float> logits,
        std::span<const std::uint32_t> ids,std::uint64_t position,const TokenDraft* draft) const;
    TokenSamplingPolicy policy_,draft_policy_;
    TokenSamplerOptions options_;
    SpeculationRngIdentity rng_;
    TokenSamplerStats stats_;
    mutable std::optional<std::uint64_t> rng_digest_;
    std::uint64_t windows_ = 0;
};

}  // namespace strix
