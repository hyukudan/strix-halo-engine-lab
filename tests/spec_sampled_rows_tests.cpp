#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "strix/serial_request.hpp"
#include "strix/serve/slot_mtp_drafts.hpp"
#include "strix/token_sampling_device.hpp"
#include "strix/spec/verify/engine_target.hpp"
#include "strix/spec/verify/greedy_continuation.hpp"
#include "strix/serve/mtp_engine.hpp"
#include "strix/spec/mtp/mtp_logits.hpp"
#include "strix/spec/mtp/mtp_chain.hpp"

namespace sp = strix::spec;
using strix::TokenSamplingPolicy;

namespace {

void check(bool ok, const char* message) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", message);
    std::exit(EXIT_FAILURE);
}

constexpr std::uint32_t vocab = 8;
constexpr std::uint64_t request = 37;
using History = std::array<std::uint32_t, 3>;
using Logits = std::array<float, vocab>;

void append(History& history, std::uint32_t token) { history = {history[1], history[2], token}; }

History history_of(std::span<const std::uint32_t> tokens) {
    History history{};
    for (const auto token : tokens) append(history, token);
    return history;
}

Logits lm(const History& history, std::uint64_t position) {
    auto hash = position * 2654435761U;
    for (const auto token : history) hash = (hash ^ token) * 1099511628211ULL;
    Logits logits{};
    for (auto& logit : logits) {
        hash ^= hash >> 27;
        hash *= 0x2545f4914f6cdd1dULL;
        logit = static_cast<float>(static_cast<int>(hash >> 59) - 15) / 24.0F;
    }
    if (history[0] == history[1] && history[1] == history[2]) logits[history[2]] += 1.5F;
    return logits;
}

strix::TokenSamplerOptions sampler_options() {
    return {strix::SampledAcceptance::coupled, 0.0F, request, strix::TokenSamplerOptions::forced_rejection_off};
}

std::uint32_t argmax(const Logits& logits) {
    return static_cast<std::uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

std::vector<std::uint32_t> reference(const TokenSamplingPolicy& policy, std::span<const std::uint32_t> prompt,
                                     std::uint32_t count) {
    std::vector<std::uint32_t> output;
    auto history = history_of(prompt);
    std::optional<strix::TokenSampler> sampler;
    if (policy.temperature > 0.0F) sampler.emplace(policy, sampler_options());
    for (std::uint64_t i = prompt.size(); output.size() < count; ++i) {
        const auto logits = lm(history, i);
        const auto token = sampler ? sampler->decide(logits, i, nullptr).token : argmax(logits);
        output.push_back(token);
        append(history, token);
    }
    return output;
}

struct Costs {
    double row = 0.004;
    double draft = 0.01;
    double verify(std::uint32_t rows) const { return 1.0 + row * static_cast<double>(rows - 1); }
};

struct FakeEngine {
    struct Rows {};
    enum class LogitRows { all };

    FakeEngine(std::span<const std::uint32_t> prefix, double& clock, Costs costs)
        : state(history_of(prefix)), position(prefix.size()), clock_ms(clock), price(costs) {}

    Rows forward_rows(const std::uint32_t* ids, std::uint32_t rows, LogitRows) {
        auto history = state;
        for (std::uint32_t r = 0; r < rows; ++r) {
            append(history, ids[r]);
            histories[r] = history;
            logits[r] = lm(history, position + r + 1);
        }
        clock_ms += price.verify(rows);
        return {};
    }

    std::uint32_t vocab() const { return static_cast<std::uint32_t>(logits[0].size()); }
    void read_logits_rows(Rows, std::uint32_t rows, float* host) {
        ++logit_reads;
        for (std::uint32_t r = 0; r < rows; ++r) host = std::copy(logits[r].begin(), logits[r].end(), host);
    }
    void read_top(Rows, std::uint32_t rows, std::uint32_t* host) {
        ++top_reads;
        for (std::uint32_t r = 0; r < rows; ++r) host[r] = argmax(logits[r]);
    }
    void commit(std::uint32_t k) {
        state = histories[k - 1];
        position += k;
    }
    void sync() {}

    History state;
    std::uint64_t position;
    double& clock_ms;
    Costs price;
    std::array<History, 16> histories{};
    std::array<Logits, 16> logits{};
    std::uint64_t logit_reads = 0, top_reads = 0;
};

struct TreeEngine : FakeEngine {
    using FakeEngine::FakeEngine;
    std::uint64_t committed() const { return position; }
    std::uint32_t tree_rows() const { return static_cast<std::uint32_t>(logits.size()); }
    Rows forward_tree_rows(const sp::TreeRows& tree, LogitRows) {
        for (std::size_t r = 0; r < tree.tokens.size(); ++r) {
            auto history = r == 0 ? state : histories[static_cast<std::size_t>(tree.parent[r])];
            append(history, tree.tokens[r]);
            histories[r] = history;
            logits[r] = lm(history, position + tree.depth[r] + 1);
        }
        clock_ms += price.verify(static_cast<std::uint32_t>(tree.tokens.size()));
        return {};
    }
    void commit_path(std::span<const std::uint32_t> path) {
        state = histories[path.back()];
        position += path.size();
    }
};

enum class Draft { copy, coupled, argmax, tree, garbage, exact };

class FakeChain final : public sp::ChainDrafter {
public:
    FakeChain(std::span<const std::uint32_t> prompt, Draft mode, double& clock, Costs costs)
        : history_(history_of(prompt)), position_(prompt.size()), mode_(mode), clock_ms_(clock), price_(costs) {}

    void set_row_rule(const sp::RowRule& rule) override { rule_ = rule; }
    void set_first_position(std::uint64_t position) override {
        check(position == position_, "drafter first position");
    }
    void draft(std::span<const std::uint32_t> prefix, std::uint32_t k, std::vector<std::uint32_t>& out) override {
        auto history = history_;
        for (const auto token : prefix) append(history, token);
        out.clear();
        alternatives_.clear();
        for (std::uint32_t j = 0; j < k; ++j) {
            const auto position = position_ + prefix.size() + j;
            auto logits = lm(history, position);
            if (mode_ != Draft::exact) logits[0] += 0.2F;
            auto token = rule_.draft_token(logits, {}, position);
            if (mode_ == Draft::argmax) token = argmax(logits);
            if (mode_ == Draft::garbage) token = static_cast<std::uint32_t>(position % vocab);
            if (mode_ == Draft::tree) {
                auto other = (token + 1) % vocab;
                if (position % 7 == 0) std::swap(other, token);
                alternatives_.push_back(other);
            }
            out.push_back(token);
            append(history, token);
        }
        clock_ms_ += price_.draft * k;
    }
    void accept(std::span<const std::uint32_t> emitted) override {
        for (const auto token : emitted) append(history_, token);
        position_ += emitted.size();
    }
    std::span<const std::uint32_t> runner_ups() const override { return alternatives_; }

private:
    History history_;
    std::uint64_t position_;
    Draft mode_;
    double& clock_ms_;
    Costs price_;
    sp::RowRule rule_;
    std::vector<std::uint32_t> alternatives_;
};

struct Run {
    std::vector<std::uint32_t> output;
    std::uint64_t proposed = 0, accepted = 0, tree_windows = 0, sibling_taken = 0;
    std::uint32_t late_short = 0, late_long = 0;
};

sp::BlockConfig config(Draft mode, const double& clock, Costs price) {
    sp::BlockConfig cfg;
    cfg.proposer.index.capacity = 2048U;
    cfg.copy = mode == Draft::copy;
    cfg.hybrid = false;
    cfg.chain_seed_flush_ms = cfg.chain_seed_step_ms = price.draft;
    cfg.arbiter.min_lookup_evidence = 0.0;
    cfg.arbiter.probe_every = 32;
    cfg.clock_ms = [&clock] { return clock; };
    return cfg;
}

void seed_costs(sp::BlockDrafter& drafter, Costs price) {
    for (std::uint32_t r = 1; r <= 16; ++r) drafter.seed_verify_ms(r, price.verify(r));
}

template<class Engine>
Run run(const TokenSamplingPolicy& policy, std::span<const std::uint32_t> prompt, std::uint32_t count,
        Draft mode, Costs price = {}) {
    Run result;
    double clock = 0.0;
    Engine engine(prompt.first(prompt.size() - 1), clock, price);
    sp::EngineVerifyTarget<Engine> target(engine);
    FakeChain chain(prompt, mode, clock, price);
    sp::BlockDrafter drafter(config(mode, clock, price), mode == Draft::copy ? nullptr : &chain);
    sp::BlockSpeculator spec(drafter, target, sp::RowRule(policy, request));
    seed_costs(drafter, price);
    drafter.commit(prompt);
    spec.start(prompt.back());
    while (result.output.size() < count) {
        const auto before = static_cast<std::uint32_t>(result.output.size());
        const auto step = spec.step(result.output, {count - before, 16, prompt.size() + before - 1});
        check(step.emitted > 0 && step.emitted <= count - before, "step token budget");
        const std::uint32_t sibling = step.sibling_taken ? 1U : 0U;
        check(step.emitted == step.accepted + sibling + 1, "accepted prefix plus correction or bonus");
        check(engine.position == prompt.size() + result.output.size() - 1, "committed position excludes anchor");
        result.proposed += step.proposed;
        result.accepted += step.accepted;
        result.sibling_taken += sibling;
        if (before >= count / 2 && count - before >= 16) {
            if (step.rows <= 2) ++result.late_short;
            if (step.rows >= 5) ++result.late_long;
        }
    }
    const auto& stats = drafter.stats();
    check(stats.emitted == count && stats.sibling_taken == result.sibling_taken, "emission and sibling stats");
    check(std::accumulate(stats.source_proposed.begin(), stats.source_proposed.end(), std::uint64_t{0}) == result.proposed,
          "proposed stats");
    check(std::accumulate(stats.source_accepted.begin(), stats.source_accepted.end(), std::uint64_t{0}) == result.accepted &&
          std::accumulate(stats.depth_accepted.begin(), stats.depth_accepted.end(), std::uint64_t{0}) == result.accepted,
          "accepted stats");
    check(policy.temperature > 0.0F ? engine.top_reads == 0 && engine.logit_reads == stats.passes
                                    : engine.logit_reads == 0 && engine.top_reads == stats.passes, "selected row read");
    result.tree_windows = stats.tree_windows;
    return result;
}

void identity_and_accounting() {
    std::array<std::uint32_t, 32> prompt{};
    prompt.fill(2);
    std::uint64_t copy_rows = 0, chain_rows = 0, garbage_rows = 0, trees = 0, siblings = 0;
    constexpr std::array<TokenSamplingPolicy, 4> filters{{
        {}, {.top_k = 5}, {.top_p = 0.9F}, {.min_p = 0.05F}
    }};
    for (const float temperature : {0.7F, 1.0F}) {
        for (auto policy : filters) {
            policy.temperature = temperature;
            for (std::uint64_t seed = 0; seed < 300; ++seed) {
                policy.seed = seed;
                const auto expected = reference(policy, prompt, 64);
                const auto copy = run<FakeEngine>(policy, prompt, 64, Draft::copy);
                const auto chain = run<FakeEngine>(policy, prompt, 64, Draft::coupled);
                const auto garbage = run<FakeEngine>(policy, prompt, 64, Draft::garbage);
                const auto tree = run<TreeEngine>(policy, prompt, 64, Draft::tree);
                check(copy.output == expected && chain.output == expected && tree.output == expected &&
                      garbage.output == expected, "T1 sampled ids match serial");
                copy_rows += copy.proposed;
                chain_rows += chain.proposed;
                garbage_rows += garbage.proposed;
                trees += tree.tree_windows;
                siblings += tree.sibling_taken;
            }
        }
    }
    check(copy_rows > 0 && chain_rows > 0 && garbage_rows > 0 && trees > 0 && siblings > 0, "T1 all verify paths ran");
    const TokenSamplingPolicy greedy{};
    check(run<TreeEngine>(greedy, prompt, 64, Draft::tree).output == reference(greedy, prompt, 64), "T2 greedy ids");
    check(sp::RowRule{}.row_token(Logits{}, 0) == 0, "T2 lowest greedy id");
    const std::array<float, 2> tied{};
    const std::array<std::uint32_t, 2> ids{5, 3};
    check(sp::RowRule{}.draft_token(tied, ids, 0) == 3, "T2 lowest greedy subset id");

    std::uint64_t coupled_proposed = 0, coupled_accepted = 0, argmax_proposed = 0, argmax_accepted = 0;
    for (std::uint64_t seed = 0; seed < 100; ++seed) {
        const TokenSamplingPolicy policy{.temperature = 1.0F, .seed = seed};
        const auto coupled = run<FakeEngine>(policy, prompt, 64, Draft::coupled);
        const auto maximum = run<FakeEngine>(policy, prompt, 64, Draft::argmax);
        coupled_proposed += coupled.proposed;
        coupled_accepted += coupled.accepted;
        argmax_proposed += maximum.proposed;
        argmax_accepted += maximum.accepted;
    }
    check(coupled_proposed > 0 && argmax_proposed > 0, "T4 both drafters proposed");
    const double coupled_rate = static_cast<double>(coupled_accepted) / static_cast<double>(coupled_proposed);
    const double argmax_rate = static_cast<double>(argmax_accepted) / static_cast<double>(argmax_proposed);
    std::printf("T4 acceptance: coupled %.4f, argmax %.4f\n", coupled_rate, argmax_rate);
    check(coupled_rate > argmax_rate, "T4 coupled draft acceptance improves");
}

template<std::size_t N>
double chi_square_p(const std::array<std::uint32_t, N>& actual, const std::array<double, N>& probability) {
    static_assert(N % 2 == 0);
    const auto n = std::accumulate(actual.begin(), actual.end(), std::uint32_t{0});
    double chi_square = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        const double expected = n * probability[i];
        check(expected >= 5.0, "T3 chi-square bin count");
        const double delta = actual[i] - expected;
        chi_square += delta * delta / expected;
    }
    // Upper tail for odd degrees of freedom, using the half-integer incomplete gamma recurrence.
    const double x = chi_square / 2.0;
    double p = std::erfc(std::sqrt(x));
    double term = std::exp(-x) * std::sqrt(x) / std::tgamma(1.5);
    for (std::size_t j = 1; j < N / 2; ++j) {
        p += term;
        term *= x / (static_cast<double>(j) + 0.5);
    }
    return p;
}

void compact_rejection_distribution() {
    using namespace strix;
    constexpr std::array<float, 7> logits{0.91F, 1.33F, 0.1F, 1.05F, -0.5F, 0.17F, 1.17F};
    constexpr std::array<float, 4> draft_logits{0.5F, 0.2F, 0.1F, -0.5F};
    constexpr std::array<std::uint32_t, 4> candidates{1U, 4U, 3U, 0U};
    constexpr unsigned draws = 40000U;
    for (const auto temperature : {0.6F, 1.0F}) {
        const TokenSamplingPolicy policy{temperature, 4U, 0.94F, 0.03F, 37U};
        TokenSampler sampler(policy, {.acceptance = SampledAcceptance::rejection});
        const auto key = speculation_rng_detail::identity_key(sampler.rng_identity());
        const auto p = make_token_distribution(logits, {}, policy);
        std::array<std::uint32_t, logits.size()> counts{};
        unsigned accepted = 0U, rejected = 0U;
        for (std::uint64_t position = 1U; position <= draws; ++position) {
            ResidentTokenDraft compact{};
            std::array<std::uint32_t, candidates.size()> support{};
            std::array<double, candidates.size()> probability{};
            const auto draft_u = speculation_rng_detail::uniform(key, position, SpeculationRandomDrawClass::draft_proposal);
            const auto pick = sample_compact_draft_row(draft_logits.data(), candidates.data(),
                static_cast<unsigned>(candidates.size()), static_cast<unsigned>(logits.size()), temperature, false,
                draft_u, position, support.data(), probability.data(), compact);
            check(pick < candidates.size(), "compact proposal draw");
            const TokenDraft draft{position, compact.token, make_token_distribution_from_probabilities(
                support, probability), {}};
            const auto u = resident_token_uniforms(key, position, true);
            const auto decision = decide_token(p, &draft, u.plain, u.accept, u.residual);
            check(decision.token < counts.size(), "compact rejection decided a target token");
            ++counts[decision.token];
            accepted += static_cast<unsigned>(decision.accepted);
            rejected += static_cast<unsigned>(!decision.accepted);
        }
        check(accepted > 0U && rejected > 0U, "compact rejection used both acceptance and residual");
        double chisq = 0.0;
        for (std::uint32_t id = 0U; id < counts.size(); ++id) {
            const auto expected = p.probability(id) * draws;
            if (expected == 0.0) {
                check(counts[id] == 0U, "compact rejection cannot emit zero target mass");
            } else {
                const auto delta = static_cast<double>(counts[id]) - expected;
                chisq += delta * delta / expected;
            }
        }
        std::printf("compact rejection T=%.1f accepted %u/%u chi-square %.5f\n",
                    static_cast<double>(temperature), accepted, draws, chisq);
        check(chisq < 32.0, "compact rejection preserves the filtered target distribution");
    }
}

void distribution() {
    constexpr History prompt{1, 2, 3};
    TokenSamplingPolicy policy{.temperature = 1.0F};
    std::array<std::uint32_t, vocab> marginal_count{};
    std::array<std::uint32_t, vocab * vocab> pair_count{};
    for (std::uint64_t seed = 0; seed < 4000; ++seed) {
        policy.seed = seed;
        const auto result = run<TreeEngine>(policy, prompt, 2, Draft::tree);
        ++marginal_count[result.output[0]];
        ++pair_count[result.output[0] * vocab + result.output[1]];
    }
    std::array<double, vocab> marginal{};
    std::array<double, vocab * vocab> pair{};
    const auto first = strix::make_token_distribution(lm(prompt, 3), {}, policy);
    for (std::uint32_t a = 0; a < vocab; ++a) {
        auto history = prompt;
        append(history, a);
        marginal[a] = first.probability(a);
        const auto second = strix::make_token_distribution(lm(history, 4), {}, policy);
        for (std::uint32_t b = 0; b < vocab; ++b) pair[a * vocab + b] = marginal[a] * second.probability(b);
    }
    const double marginal_p = chi_square_p(marginal_count, marginal), pair_p = chi_square_p(pair_count, pair);
    std::printf("T3 chi-square p-values: position 3 %.6f, pair (3, 4) %.6f\n", marginal_p, pair_p);
    check(marginal_p > 1e-4 && pair_p > 1e-4, "T3 serial marginal and joint distribution");
}

void arbiter() {
    constexpr History prompt{1, 2, 3};
    const TokenSamplingPolicy policy{.temperature = 1.0F, .seed = 25};
    const Costs price{0.34, 0.10};
    const auto bad = run<FakeEngine>(policy, prompt, 1024, Draft::garbage, price);
    const auto good = run<FakeEngine>(policy, prompt, 1024, Draft::exact, price);
    std::printf("T5 late windows (short / long): garbage %u / %u, coupled %u / %u\n",
                bad.late_short, bad.late_long, good.late_short, good.late_long);
    check(bad.proposed > 0 && bad.late_short > 5 * bad.late_long && good.late_long > 5 * good.late_short,
          "T5 pricing selects serial/short for garbage and long for a good draft");

    double clock = 0.0;
    sp::BlockDrafter drafter(config(Draft::coupled, clock, price));
    const auto prior = drafter.arbiter().survival(sp::Source::model, 0, 1);
    drafter.seed_chain_survival(std::array{0.98}, 100.0);
    check(drafter.arbiter().survival(sp::Source::model, 0, 1) > prior, "T5 learned greedy history");
    seed_costs(drafter, price);
    const auto seeded_cost = drafter.arbiter().verify_ms(4, 0);
    const sp::RowRule sampled(policy, request);
    drafter.set_row_rule(sampled);
    check(drafter.arbiter().survival(sp::Source::model, 0, 1) == prior &&
          drafter.arbiter().verify_ms(4, 0) == seeded_cost, "T5 sampled transition clears evidence and keeps cost seeds");
    drafter.seed_chain_survival(std::array{0.02}, 100.0);
    const auto sampled_history = drafter.arbiter().survival(sp::Source::model, 0, 1);
    drafter.set_row_rule(sp::RowRule(policy, request + 1));
    check(sampled_history < prior && drafter.arbiter().survival(sp::Source::model, 0, 1) == sampled_history,
          "T5 same regime retains history across requests");
    drafter.set_row_rule({});
    check(drafter.arbiter().survival(sp::Source::model, 0, 1) == prior, "T5 greedy transition clears sampled evidence");
}

class SerialTarget : public sp::VerifyTarget {
public:
    explicit SerialTarget(FakeEngine& engine) : engine_(engine) {}
    void verify(std::span<const std::uint32_t>, std::vector<std::uint32_t>&) override {
        check(false, "sampled serial fallback must use logits");
    }
    std::span<const float> verify_serial_logits(std::uint32_t anchor) override {
        engine_.forward_rows(&anchor, 1, FakeEngine::LogitRows::all);
        return engine_.logits[0];
    }
    void commit(std::uint32_t rows) override {
        check(rows == 1, "sampled fallback commits one row");
        engine_.commit(rows);
    }

private:
    FakeEngine& engine_;
};

struct IdOnlyEngine : FakeEngine {
    using FakeEngine::FakeEngine;
    void read_logits_rows(Rows, std::uint32_t, float*) = delete;
};

void serial_fallback() {
    constexpr History prompt{1, 2, 3};
    const TokenSamplingPolicy policy{.temperature = 1.0F, .seed = 153};
    double clock = 0.0;
    const auto head = std::span(prompt).first<2>();
    FakeEngine engine(head, clock, {});
    SerialTarget target(engine);
    FakeChain chain(prompt, Draft::coupled, clock, {});
    sp::BlockDrafter drafter(config(Draft::coupled, clock, {}), &chain);
    sp::BlockSpeculator spec(drafter, target, sp::RowRule(policy, request));
    check(!target.supports_row_rule(true), "serial target declines sampled windows");
    spec.set_prelaunch(true);
    spec.start(prompt.back());
    std::vector<std::uint32_t> output;
    for (std::uint32_t i = 0; i < 16; ++i) {
        const auto step = spec.step(output, {16 - i, 16, engine.position});
        check(step.source == sp::Source::serial && step.rows == 1 && step.proposed == 0, "serial-only sampling result");
    }
    check(output == reference(policy, prompt, 16), "serial fallback sampled ids");
    check(drafter.stats().source_passes[0] == 16 && spec.prelaunched_steps() == 0, "serial-only stats");

    IdOnlyEngine id_engine(head, clock, {});
    sp::EngineVerifyTarget<IdOnlyEngine> id_target(id_engine);
    sp::BlockDrafter id_drafter(config(Draft::copy, clock, {}));
    sp::BlockSpeculator id_spec(id_drafter, id_target, sp::RowRule(policy, request));
    id_spec.start(prompt.back());
    check(!id_target.supports_row_rule(true), "argmax engine declines sampled windows");
    check(id_spec.step(output, {0, 16, id_engine.position}).emitted == 0, "empty budget needs no logits");
    bool threw = false;
    try {
        id_spec.step(output, {1, 16, id_engine.position});
    } catch (const std::logic_error&) {
        threw = true;
    }
    check(threw && output.size() == 16 && id_engine.position == 2 && id_engine.top_reads == 0,
          "sampling without any logits fails before emitting");
}

// An engine with the plain one-row decode step: EngineVerifyTarget runs one-row windows through it.
struct DecodeRowEngine : FakeEngine {
    using FakeEngine::FakeEngine;
    std::uint32_t decode_committed_row(std::uint32_t token, std::span<float> host) {
        forward_rows(&token, 1, LogitRows::all);
        commit(1);
        ++decode_rows;
        if (!host.empty()) {
            check(host.size() == vocab(), "decode row logits extent");
            std::copy(logits[0].begin(), logits[0].end(), host.begin());
        }
        return argmax(logits[0]);
    }
    std::uint64_t decode_rows = 0;
};

// The shared block continuation (the serial CLI's speculative route) with a sampled RowRule emits exactly the ids of
// the serial sampled continuation (same policy and request identity); a target without host logits is refused.
// With a decode_committed_row engine, one-row windows take the decode step and the ids do not change.
template <class Engine>
void block_continuation(const TokenSamplingPolicy& policy) {
    std::array<std::uint32_t, 32> prompt{};
    for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<std::uint32_t>(i % 4U);
    const sp::RowRule rule(policy, request);
    constexpr std::uint64_t generate = 64;
    const std::uint64_t start = prompt.size();
    std::optional<strix::TokenSampler> sampler;
    if (rule.sampled()) sampler.emplace(policy, sampler_options());
    const auto decide = [&](const Logits& row, std::uint64_t position) {
        return sampler ? sampler->decide(row, position, nullptr).token : argmax(row);
    };
    double serial_clock = 0.0;
    FakeEngine serial(prompt, serial_clock, {});
    // vocab + 1 with EOS = vocab: the toy model never stops early.
    const strix::SerialTokenContinuationRequest continuation{
        decide(lm(serial.state, start), start), start, vocab + 1U, start + generate, generate, vocab};
    const auto plain = strix::execute_serial_token_continuation(continuation, [&](std::uint32_t input, std::uint64_t position) {
        serial.forward_rows(&input, 1, FakeEngine::LogitRows::all);
        serial.commit(1);
        return decide(serial.logits[0], position + 1U);
    });
    check(plain.generated_tokens.size() == generate, "serial sampled continuation length");

    double clock = 0.0;
    Engine engine(prompt, clock, {});
    sp::EngineVerifyTarget<Engine> target(engine);
    sp::BlockDrafter drafter(config(Draft::copy, clock, {}), nullptr);
    drafter.set_row_rule(rule);
    seed_costs(drafter, {});
    const auto speculative = sp::execute_block_token_continuation(continuation, prompt, drafter, target, 8U, {}, rule);
    check(speculative.generated_tokens == plain.generated_tokens, "sampled block continuation ids equal serial sampled ids");
    check(speculative.final_position == plain.final_position && speculative.steps_executed == plain.steps_executed &&
          speculative.stop_reason == plain.stop_reason, "sampled block continuation frontier and accounting");
    const auto& stats = drafter.stats();
    check(std::accumulate(stats.source_proposed.begin(), stats.source_proposed.end(), std::uint64_t{0}) > 0U,
          "sampled block continuation drafted rows");
    std::uint64_t one_row = 0;
    if constexpr (requires { engine.decode_rows; }) {
        one_row = engine.decode_rows;
        check(one_row > 0U, "one-row windows take the decode step");
    }
    if (rule.sampled()) check(engine.top_reads == 0 && engine.logit_reads + one_row == stats.passes, "sampled rows read host logits");
    else check(engine.logit_reads == 0 && engine.top_reads + one_row == stats.passes, "greedy rows read top ids");
    check(engine.position == serial.position, "target frontier equals the serial frontier");
    if (!rule.sampled()) return;

    double id_clock = 0.0;
    IdOnlyEngine id_engine(prompt, id_clock, {});
    sp::EngineVerifyTarget<IdOnlyEngine> id_target(id_engine);
    sp::BlockDrafter id_drafter(config(Draft::copy, id_clock, {}), nullptr);
    bool refused = false;
    try {
        (void)sp::execute_block_token_continuation(continuation, prompt, id_drafter, id_target, 8U, {}, rule);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "sampled block continuation refuses a target without host logits");
}

struct HostMtpEngine {
    bool has_mtp() const { return true; }
    void select_mtp_slot(std::uint32_t) {}
    struct Rows {
        const std::uint32_t* top = nullptr;
        const float* hidden_pre = nullptr;
        const float* hidden_post = nullptr;
    };
    using MtpOut = Rows;
    struct Config { std::uint32_t hidden = 1; };
    Config config() const { return {}; }
    static constexpr std::array<std::uint32_t, 3> ids{5, 1, 3};
    static std::array<float, 3> logits(std::uint32_t input, std::uint64_t position) {
        return {static_cast<float>(input) / 9.0F, static_cast<float>(position % 4) / 5.0F, 0.25F};
    }
    MtpOut mtp_forward(const std::uint32_t* input, const float*, std::uint32_t rows, std::uint32_t pos, bool want_top) {
        if (want_top) {
            for (std::uint32_t r = 0; r < rows; ++r) {
                output[r] = logits(input[r], std::uint64_t(pos) + r + 2);
                const auto top = std::max_element(output[r].begin(), output[r].end());
                top_ids[r] = ids[static_cast<std::size_t>(top - output[r].begin())];
            }
        }
        return {top_ids.data(), hidden.data(), hidden.data()};
    }
    void read_top(const Rows& rows, std::uint32_t n, std::uint32_t* out) {
        ++top_reads;
        std::copy_n(rows.top, n, out);
    }
    void read_mtp_logits(const MtpOut&, std::uint32_t row, std::vector<float>& values, std::vector<std::uint32_t>& tokens) {
        ++logit_reads;
        values.assign(output[row].begin(), output[row].end());
        tokens.assign(ids.begin(), ids.end());
    }
    std::uint32_t top_reads = 0, logit_reads = 0;
    std::array<std::uint32_t, 3> top_ids{};
    std::array<float, 3> hidden{};
    std::array<std::array<float, 3>, 3> output{};
};

struct HostMemory {
    static float* alloc(HostMtpEngine&, std::size_t n) { return new float[n]{}; }
    static void release(HostMtpEngine&, float* p) { delete[] p; }
    static void copy(HostMtpEngine&, float* dst, const float* src, std::size_t n) { std::copy_n(src, n, dst); }
};

struct SplitMtpEngine : HostMtpEngine {
    bool mtp_logits_available() const { return false; }
};

struct IdOnlyMtpEngine : HostMtpEngine {
    void read_mtp_logits(const MtpOut&, std::uint32_t, std::vector<float>&, std::vector<std::uint32_t>&) = delete;
};

template<class Engine>
void mtp_slot_sampling() {
    constexpr History prompt{1, 2, 3};
    constexpr std::uint32_t anchor = 4;
    Engine engine;
    strix::serve::SlotMtpDrafts<Engine, HostMemory> slots(engine, 1, {.mtp_rows = 3});
    const std::array<float, 3> hidden{};
    const HostMtpEngine::Rows prefill{nullptr, hidden.data(), hidden.data()};
    std::vector<std::uint32_t> output;
    bool differs_from_greedy = false;
    for (unsigned pass = 0; pass < 3; ++pass) {
        slots.prompt(0, true, prefill, prompt);
        auto* lane = slots.lane_chain_drafter(0, anchor);
        check(lane != nullptr, "MTP lane available");
        const sp::RowRule rule({.temperature = pass == 0 ? 0.8F : 0.0F, .top_k = 3, .seed = 11}, request);
        // Reuse the slot once without a rule, then explicitly select greedy.
        if (pass != 1) lane->set_row_rule(rule);
        engine.top_reads = engine.logit_reads = 0;
        lane->draft({}, 3, output);
        check(output.size() == 3, "MTP slot depth");
        const bool coupled = pass == 0 && sp::MtpLogitsEngine<Engine> && !std::same_as<Engine, SplitMtpEngine>;
        check(engine.logit_reads == (coupled ? 3U : 0U) && engine.top_reads == (coupled ? 0U : 3U),
              "MTP slot reads only the selected output");
        auto input = anchor;
        for (std::size_t j = 0; j < output.size(); ++j) {
            const auto position = prompt.size() + 1 + j;
            const auto compact = engine.logits(input, position);
            Logits dense;
            dense.fill(-1000.0F);
            for (std::size_t i = 0; i < compact.size(); ++i) dense[engine.ids[i]] = compact[i];
            const auto greedy = sp::RowRule{}.row_token(dense, position);
            const auto target = rule.row_token(dense, position);
            differs_from_greedy |= target != greedy;
            check(output[j] == (coupled ? target : greedy), "MTP slot matches target draw or argmax fallback");
            input = output[j];
        }
    }
    check(differs_from_greedy, "MTP fixture distinguishes sampling from argmax");
}

struct NextForward : HostMtpEngine {
    float* alloc_f32(std::size_t n) { return new float[n]{}; }
    void free_f32(float* p) { delete[] p; }
    void copy_f32_async(float* d, const float* s, std::size_t n) { std::copy_n(s, n, d); }
    void read_ids(const std::uint32_t* src, std::uint32_t n, std::uint32_t* dst) {
        ++top_reads;
        std::copy_n(src, n, dst);
    }
    Rows nextn_rows(const std::uint32_t* input, const float* h, std::uint32_t n, std::uint32_t pos, bool top) {
        last = n - 1;
        return mtp_forward(input, h, n, pos, top);
    }
    std::vector<float> nextn_logits() {
        ++logit_reads;
        std::vector<float> dense(vocab, -1000.0F);
        for (std::size_t i = 0; i < ids.size(); ++i) dense[ids[i]] = output[last][i];
        return dense;
    }
    std::uint32_t last = 0;
};

void mtp_backend_rows() {
    sp::DraftRowsConfig cfg;
    cfg.vocab = vocab;
    cfg.group = 2;
    cfg.core_groups = 1;
    cfg.fallback_groups = 0;
    cfg.always = {6};
    sp::DraftRows subset(cfg);
    const float padded[]{0, 0, 0, 0, 99, 99, 1, 2, 3, 4, 99, 99};
    std::vector<float> values;
    std::vector<std::uint32_t> tokens;
    const auto copy = [](const float* src, float* dst, std::size_t n) { std::copy_n(src, n, dst); };
    sp::read_mtp_row(padded, 2, 1, 6, &subset, values, tokens, copy);
    check(values == std::vector<float>({1, 2, 3, 4}) && tokens == std::vector<std::uint32_t>({0, 1, 6, 7}),
          "compact draft skips padding and restores vocabulary ids");
    sp::read_mtp_row(padded, 2, 1, 4, nullptr, values, tokens, copy);
    check(tokens.empty() && values == std::vector<float>({99, 99, 1, 2}), "dense draft clears compact ids");

    bool rejected = false;
    try {
        sp::read_mtp_row(padded, 2, 2, 6, &subset, values, tokens, copy);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "MTP read rejects a row outside the forward");

    constexpr History prompt{1, 2, 3};
    bool different = false;
    for (float temperature : {0.0F, 0.8F}) {
        NextForward f;
        strix::serve::MtpEngine<NextForward> engine(f);
        sp::MtpChain<decltype(engine), sp::EngineChainDev> chain(engine, false, 3);
        const sp::RowRule rule({.temperature = temperature, .top_k = 3, .seed = 11}, request);
        chain.set_row_rule(rule);
        const std::array<float, 3> hidden{};
        chain.observe_prefill({nullptr, hidden.data(), hidden.data()}, 3, prompt.data(), 4);
        chain.draft({}, 3, tokens);
        check(tokens.size() == 3 && f.logit_reads == (temperature > 0 ? 3U : 0U) &&
              f.top_reads == (temperature > 0 ? 0U : 3U), "next-token adapter reads only the selected output");
        std::uint32_t input = 4;
        for (std::size_t j = 0; j < tokens.size(); ++j) {
            const auto compact = f.logits(input, 4 + j);
            Logits dense;
            dense.fill(-1000.0F);
            for (std::size_t i = 0; i < compact.size(); ++i) dense[f.ids[i]] = compact[i];
            input = rule.row_token(dense, 4 + j);
            check(tokens[j] == input, "next-token adapter matches target row draw");
            different |= input != sp::RowRule{}.row_token(dense, 4 + j);
        }
    }
    check(different, "next-token sampling differs from greedy");
}

void mtp_host_logits() {
    constexpr History prompt{1, 2, 3};
    constexpr std::uint32_t anchor = 4;
    const TokenSamplingPolicy policy{.temperature = 1.0F, .seed = 11};
    const sp::RowRule rule(policy, request);
    check(rule.identity() == strix::speculation_rng_identity(strix::token_sampling_rng(policy, request)),
          "sampled row identity");
    HostMtpEngine engine;
    sp::MtpChain<HostMtpEngine, HostMemory> chain(engine, false, 3);
    chain.set_row_rule(rule);
    strix::TokenSampler sampler(policy, sampler_options());
    const auto predict = [&](std::uint32_t input, std::uint64_t position) {
        return sampler.draft(HostMtpEngine::logits(input, position), HostMtpEngine::ids, position).token;
    };
    const std::array<float, 3> hidden{};
    const HostMtpEngine::Rows prefill{nullptr, hidden.data(), hidden.data()};
    std::vector<std::uint32_t> output;
    chain.observe_prefill(prefill, 3, prompt.data(), anchor);
    chain.draft({}, 3, output);
    const auto first = predict(anchor, 4);
    const auto second = predict(first, 5);
    check(output == (std::vector<std::uint32_t>{first, second, predict(second, 6)}), "MTP flush and step positions");

    constexpr std::array<std::uint32_t, 2> prefix{2, 6};
    chain.reset();
    chain.observe_prefill(prefill, 3, prompt.data(), anchor);
    chain.draft(prefix, 2, output);
    const auto after_prefix = predict(prefix.back(), 6);
    check(output == (std::vector<std::uint32_t>{after_prefix, predict(after_prefix, 7)}), "MTP copy prefix positions");
    check(engine.logit_reads == 6 && engine.top_reads == 0, "MTP uses host logits under sampling");
}

// A sampled linear window draws its rows only up to the first row whose token differs from the next input: the rows
// after it are never read by the speculator. Their logits here are NaN, which the token distribution refuses, so a
// draw of any of them throws. Rows 0 and 1 carry one-hot logits (temperature 0.5): row 0 draws input 1, row 1 draws 6
// against input 2 = 5.
struct LazyRowsEngine {
    struct Rows {};
    enum class LogitRows { all };
    static constexpr std::uint32_t kVocab = 8;
    std::uint32_t rows_read = 0, committed_rows = 0;
    Rows forward_rows(const std::uint32_t*, std::uint32_t rows, LogitRows) { rows_read = rows; return {}; }
    std::uint32_t vocab() const { return kVocab; }
    void read_logits_rows(Rows, std::uint32_t rows, float* host) {
        for (std::uint32_t r = 0; r < rows; ++r)
            for (std::uint32_t v = 0; v < kVocab; ++v)
                host[r * kVocab + v] = r >= 2 ? std::nanf("") : (v == (r == 0 ? 4U : 6U) ? 40.0F : 0.0F);
    }
    void read_top(Rows, std::uint32_t rows, std::uint32_t* host) { std::fill(host, host + rows, 0U); }
    void commit(std::uint32_t k) { committed_rows = k; }
    void sync() {}
};

void lazy_sampled_rows() {
    LazyRowsEngine engine;
    sp::EngineVerifyTarget<LazyRowsEngine> target(engine);
    target.set_row_rule(sp::RowRule(TokenSamplingPolicy{.temperature = 0.5F, .seed = 7}, request));
    const std::array<std::uint32_t, 5> window{3, 4, 5, 1, 2};  // anchor, drafts 4 5 1 2
    std::vector<std::uint32_t> picks;
    try {
        target.verify(window, picks);
    } catch (const std::exception&) {
        check(false, "a row after the first differing draw is never drawn");
    }
    check(picks.size() == window.size() && picks[0] == 4U && picks[1] == 6U, "rows up to the first difference drawn");
    check(std::all_of(picks.begin() + 2, picks.end(), [](std::uint32_t t) { return t == 6U; }),
          "later rows repeat the differing row's token");
}

// An engine that names the score-read requirement: sampled windows ask for `scores`, greedy windows for `all`.
struct ScoredRowsEngine : LazyRowsEngine {
    enum class LogitRows { all, scores };
    std::vector<LogitRows> asked;
    Rows forward_rows(const std::uint32_t* ids, std::uint32_t rows, LogitRows mode) {
        asked.push_back(mode);
        return LazyRowsEngine::forward_rows(ids, rows, LazyRowsEngine::LogitRows::all);
    }
};

void score_read_requirement() {
    const std::array<std::uint32_t, 5> window{3, 4, 5, 1, 2};
    std::vector<std::uint32_t> picks;
    ScoredRowsEngine engine;
    sp::EngineVerifyTarget<ScoredRowsEngine> target(engine);
    target.verify(window, picks);
    target.set_row_rule(sp::RowRule(TokenSamplingPolicy{.temperature = 0.5F, .seed = 7}, request));
    target.verify(window, picks);
    check(engine.asked == std::vector{ScoredRowsEngine::LogitRows::all, ScoredRowsEngine::LogitRows::scores},
          "greedy windows ask for picks only, sampled windows for their scores");
    check(picks.size() == window.size() && picks[0] == 4U && picks[1] == 6U, "the scores form reads the same rows");
}

// A greedy window an observer sees may have its scores read by the observer: it asks for `scores` unless the observer
// declares it reads none; linear and tree passes alike.
struct ScoredTreeEngine : ScoredRowsEngine {
    std::uint32_t tree_rows() const { return 4U; }
    Rows forward_tree_rows(const sp::TreeRows& tree, LogitRows mode) {
        asked.push_back(mode);
        rows_read = static_cast<std::uint32_t>(tree.tokens.size());
        return {};
    }
    void commit_path(std::span<const std::uint32_t> path) { committed_rows = static_cast<std::uint32_t>(path.size()); }
};

void observer_score_reads() {
    const std::array<std::uint32_t, 3> window{3, 4, 5};
    sp::TreeRows tree;
    tree.tokens = {3, 4, 5};
    tree.parent = {-1, 0, 0};
    tree.node = {0, 1, 2};
    tree.depth = {0, 1, 1};
    std::vector<std::uint32_t> picks;
    ScoredTreeEngine engine;
    sp::EngineVerifyTarget<ScoredTreeEngine> target(engine);
    target.verify(window, picks);
    target.verify_tree(tree, picks);
    unsigned seen = 0;
    target.set_observer([&](const ScoredTreeEngine::Rows&, std::uint32_t) { ++seen; });
    target.verify(window, picks);
    target.verify_tree(tree, picks);
    target.set_observer([&](const ScoredTreeEngine::Rows&, std::uint32_t) { ++seen; }, false);
    target.verify(window, picks);
    target.verify_tree(tree, picks);
    using M = ScoredTreeEngine::LogitRows;
    check(engine.asked == std::vector{M::all, M::all, M::scores, M::scores, M::all, M::all},
          "greedy observed windows (linear and tree) ask for scores unless the observer reads none");
    check(seen == 4U, "the observer saw every observed pass");
}

struct ScopedEnv {
    const char* name;
    std::optional<std::string> previous;
    ScopedEnv(const char* key, const char* value) : name(key) {
        if (const char* cur = strix::envcfg::lookup_unrecorded(key)) previous = cur;
        set(value);
    }
    ~ScopedEnv() { set(previous ? previous->c_str() : nullptr); }
    void set(const char* value) const {
#ifdef _WIN32
        _putenv_s(name, value ? value : "");
#else
        if (value) setenv(name, value, 1);
        else unsetenv(name);
#endif
    }
};

struct AsyncStreamEngine : TreeEngine {
    static constexpr bool stream_ordered_commit = true;
    enum class LogitRows { all, scores };
    using TreeEngine::TreeEngine;

    Rows forward_rows(const std::uint32_t* ids, std::uint32_t rows, LogitRows, std::span<float> host = {}) {
        staged_rows = rows;
        const auto out = TreeEngine::forward_rows(ids, rows, FakeEngine::LogitRows::all);
        if (!host.empty()) {
            for (std::uint32_t r = 0; r < rows; ++r)
                std::copy(logits[r].begin(), logits[r].end(), host.begin() + static_cast<std::ptrdiff_t>(r * vocab()));
        }
        return out;
    }
    Rows forward_tree_rows(const sp::TreeRows& tree, LogitRows) {
        staged_rows = static_cast<std::uint32_t>(tree.tokens.size());
        return TreeEngine::forward_tree_rows(tree, FakeEngine::LogitRows::all);
    }
    static std::uint32_t scored_vocab() { return static_cast<std::uint32_t>(Logits{}.size()); }
    void read_top(Rows out, std::uint32_t rows, std::uint32_t* host) {
        drain_stream();
        TreeEngine::read_top(out, rows, host);
    }
    void read_logits_rows(Rows out, std::uint32_t rows, float* host) {
        drain_stream();
        TreeEngine::read_logits_rows(out, rows, host);
    }
    void commit(std::uint32_t k) {
        if (fail_commit_sync) throw std::runtime_error("sync commit error");
        if (k > staged_rows) throw std::invalid_argument("commit past staged window");
        if (k > 0U) TreeEngine::commit(k);
        else ++discards;
        staged_rows = 0;
        stream_dirty = true;
        if (fail_commit_async) {
            fail_commit_async = false;
            deferred_error = true;
        }
    }
    void commit_path(std::span<const std::uint32_t> path) {
        if (fail_commit_sync) throw std::runtime_error("sync commit_path error");
        TreeEngine::commit_path(path);
        staged_rows = 0;
        stream_dirty = true;
        if (fail_commit_async) {
            fail_commit_async = false;
            deferred_error = true;
        }
    }
    void sync() {
        ++sync_calls;
        if (fail_sync_once) {
            fail_sync_once = false;
            stream_dirty = false;
            throw std::runtime_error("sync error");
        }
        drain_stream();
    }

    std::uint32_t staged_rows = 0;
    std::uint64_t sync_calls = 0, discards = 0;
    bool stream_dirty = false;
    bool fail_commit_sync = false;
    bool fail_commit_async = false;
    bool fail_sync_once = false;
    bool deferred_error = false;

private:
    void drain_stream() {
        stream_dirty = false;
        if (deferred_error) {
            deferred_error = false;
            throw std::runtime_error("deferred async commit error");
        }
    }
};

void async_commit_and_error_safety() {
    const std::array<std::uint32_t, 4> prompt{1, 2, 3, 4};
    const std::array<std::uint32_t, 3> window{4, 5, 6};
    sp::TreeRows tree;
    tree.tokens = {4, 5, 6};
    tree.parent = {-1, 0, 0};
    tree.node = {0, 1, 2};
    tree.depth = {0, 1, 1};
    const std::array<std::uint32_t, 2> path{0, 2};
    std::vector<std::uint32_t> picks;

    // 1. The rollback switch restores immediate waits.
    {
        ScopedEnv env("STRIX_VERIFY_ASYNC_COMMIT", "0");
        double clock = 0.0;
        AsyncStreamEngine engine(prompt, clock, {});
        sp::EngineVerifyTarget<AsyncStreamEngine> target(engine);
        check(!target.async_commit() && !target.sync_pending(), "rollback disables async commit");
        target.verify(window, picks);
        target.commit(2U);
        check(engine.sync_calls == 1U && !engine.stream_dirty && !target.sync_pending(),
              "rollback commit synchronizes immediately");
        target.verify_tree(tree, picks);
        target.commit_path(path);
        check(engine.sync_calls == 2U && !engine.stream_dirty && !target.sync_pending(),
              "rollback commit_path synchronizes immediately");
        target.verify_scored(window, picks);
        target.discard();
        check(engine.sync_calls == 3U && engine.discards == 1U && !engine.stream_dirty && !target.sync_pending(),
              "rollback discard synchronizes immediately");
    }

    // 2. Default stream-ordered commit: defers e_.sync() across commit/commit_path/discard,
    //    clears sync_pending on the next synchronizing read, explicit sync(), disable, or teardown.
    {
        ScopedEnv env("STRIX_VERIFY_ASYNC_COMMIT", nullptr);
        double clock = 0.0;
        FakeEngine unordered(prompt, clock, {});
        check(!sp::EngineVerifyTarget(unordered).async_commit(), "undeclared engines retain immediate waits");
        AsyncStreamEngine engine(prompt, clock, {});
        {
            sp::EngineVerifyTarget<AsyncStreamEngine> target(engine);
            check(target.async_commit() && !target.sync_pending(), "async commit enabled");

            target.verify(window, picks);
            target.commit(2U);
            check(engine.sync_calls == 0U && engine.stream_dirty && target.sync_pending(),
                  "async commit omits immediate e_.sync()");

            // Next verify read synchronizes the stream without an extra e_.sync().
            target.verify_tree(tree, picks);
            check(engine.sync_calls == 0U && !engine.stream_dirty && !target.sync_pending(),
                  "next verify_tree read clears pending sync");
            target.commit_path(path);
            check(engine.sync_calls == 0U && engine.stream_dirty && target.sync_pending(),
                  "async commit_path omits immediate e_.sync()");

            // Next verify_scored read synchronizes the stream without an extra e_.sync().
            target.verify_scored(window, picks);
            check(engine.sync_calls == 0U && !engine.stream_dirty && !target.sync_pending(),
                  "next verify_scored read clears pending sync");
            target.discard();
            check(engine.sync_calls == 0U && engine.discards == 1U && engine.stream_dirty && target.sync_pending(),
                  "async discard omits immediate e_.sync()");

            // Explicit target.sync() drains immediately.
            target.sync();
            check(engine.sync_calls == 1U && !engine.stream_dirty && !target.sync_pending(),
                  "explicit target.sync() drains pending commit");

            // Disabling async commit while sync_pending_ drains immediately.
            target.verify(window, picks);
            target.commit(1U);
            check(target.sync_pending() && engine.sync_calls == 1U, "pending before disable");
            target.set_async_commit(false);
            check(!target.async_commit() && !target.sync_pending() && engine.sync_calls == 2U && !engine.stream_dirty,
                  "set_async_commit(false) drains pending sync");

            // Re-enable and leave a trailing async commit for destructor teardown.
            target.set_async_commit(true);
            target.verify(window, picks);
            target.commit(1U);
            check(target.sync_pending() && engine.sync_calls == 2U, "trailing async commit before teardown");
        }
        check(engine.sync_calls == 3U && !engine.stream_dirty, "destructor drains trailing async commit");
    }

    // 3. Error propagation & rollback safety under async commit.
    {
        double clock = 0.0;
        AsyncStreamEngine engine(prompt, clock, {});
        sp::EngineVerifyTarget<AsyncStreamEngine> target(engine, true);

        // Synchronous commit failure propagates without marking sync_pending or calling sync().
        target.verify(window, picks);
        engine.fail_commit_sync = true;
        bool threw = false;
        try {
            target.commit(2U);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        engine.fail_commit_sync = false;
        check(threw && !target.sync_pending() && engine.sync_calls == 0U,
              "synchronous commit failure propagates without leaving sync pending");
        // Engine state still clean for explicit discard rollback.
        target.commit(0U);
        check(target.sync_pending() && engine.discards == 1U, "rollback after sync failure succeeds");
        target.sync();

        // Deferred device error from async commit surfaces on the next verify read.
        target.verify(window, picks);
        engine.fail_commit_async = true;
        target.commit(2U);
        check(target.sync_pending() && engine.sync_calls == 1U, "async error deferred until stream drain");
        threw = false;
        try {
            target.verify(window, picks);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, "deferred async commit error surfaces on next verify read");
        target.sync();

        // Deferred device error surfaces on explicit target.sync() and clears sync_pending_.
        target.verify(window, picks);
        engine.fail_commit_async = true;
        target.commit(1U);
        threw = false;
        try {
            target.sync();
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw && !target.sync_pending(), "explicit sync surfaces deferred error and clears pending");
    }

    // Destructor must not terminate if trailing sync throws.
    {
        double clock = 0.0;
        AsyncStreamEngine engine(prompt, clock, {});
        {
            sp::EngineVerifyTarget<AsyncStreamEngine> target(engine, true);
            target.verify(window, picks);
            target.commit(1U);
            engine.fail_sync_once = true;
        }
        check(engine.sync_calls == 1U, "destructor attempted trailing sync without terminating");
    }

    // 4. Governed env flag STRIX_VERIFY_ASYNC_COMMIT=1 and speculative parity (0 mid-loop syncs).
    {
        ScopedEnv env("STRIX_VERIFY_ASYNC_COMMIT", "1");
        std::array<std::uint32_t, 32> long_prompt{};
        long_prompt.fill(2U);
        const TokenSamplingPolicy policy{.temperature = 0.8F, .seed = 19};
        const auto expected = reference(policy, long_prompt, 48U);

        double clock = 0.0;
        AsyncStreamEngine engine{std::span(long_prompt).first(long_prompt.size() - 1U), clock, {}};
        {
            sp::EngineVerifyTarget<AsyncStreamEngine> target(engine);
            check(target.async_commit(), "STRIX_VERIFY_ASYNC_COMMIT=1 enables async commit");
            FakeChain chain(long_prompt, Draft::tree, clock, {});
            sp::BlockDrafter drafter(config(Draft::tree, clock, {}), &chain);
            sp::BlockSpeculator spec(drafter, target, sp::RowRule(policy, request));
            seed_costs(drafter, {});
            drafter.commit(long_prompt);
            spec.start(long_prompt.back());
            std::vector<std::uint32_t> out;
            while (out.size() < 48U) {
                const auto before = static_cast<std::uint32_t>(out.size());
                (void)spec.step(out, {48U - before, 16U, long_prompt.size() + before - 1U});
            }
            check(out == expected, "async commit preserves exact speculative token sequence");
            check(engine.sync_calls == 0U, "async commit performs zero mid-loop e_.sync() calls");
            check(drafter.stats().tree_windows > 0U, "async commit exercised tree windows");
        }
        check(engine.sync_calls == 1U, "teardown drains only the single trailing async commit");

        bool recorded = false;
        for (const auto& entry : strix::envcfg::registered())
            if (entry.name == "STRIX_VERIFY_ASYNC_COMMIT" && entry.value == "1" && entry.set) recorded = true;
        check(recorded, "STRIX_VERIFY_ASYNC_COMMIT is governed and recorded in envcfg");
    }
}

// Engine supporting device sampling with per-row logical positions (span<const uint64_t>) and linear first.
struct PositionsDeviceTreeEngine : TreeEngine {
    enum class LogitRows { all, scores };
    using TreeEngine::TreeEngine;

    Rows forward_rows(const std::uint32_t* ids, std::uint32_t rows, LogitRows mode) {
        asked.push_back(mode);
        return TreeEngine::forward_rows(ids, rows, FakeEngine::LogitRows::all);
    }
    Rows forward_tree_rows(const sp::TreeRows& tree, LogitRows mode) {
        asked.push_back(mode);
        return TreeEngine::forward_tree_rows(tree, FakeEngine::LogitRows::all);
    }
    bool sample_logits_rows(Rows, strix::TokenSampler& sampler, std::uint64_t first,
                            std::span<std::uint32_t> ids) {
        if (!allow_device_sample) return false;
        ++device_linear_samples;
        for (std::size_t r = 0; r < ids.size(); ++r) ids[r] = sampler.decide(logits[r], first + r, nullptr).token;
        return true;
    }
    bool sample_logits_rows(Rows, strix::TokenSampler& sampler, std::span<const std::uint64_t> positions,
                            std::span<std::uint32_t> ids) {
        if (!allow_device_sample) return false;
        check(positions.size() == ids.size(), "device sample positions extent matches ids");
        ++device_tree_samples;
        last_positions.assign(positions.begin(), positions.end());
        for (std::size_t r = 0; r < ids.size(); ++r) ids[r] = sampler.decide(logits[r], positions[r], nullptr).token;
        return true;
    }

    bool allow_device_sample = true;
    std::uint64_t device_linear_samples = 0, device_tree_samples = 0;
    std::vector<std::uint64_t> last_positions;
    std::vector<LogitRows> asked;
};

// Engine supporting device sampling with the 5-argument (first, depth) overload.
struct DepthsDeviceTreeEngine : TreeEngine {
    using TreeEngine::TreeEngine;
    bool sample_logits_rows(Rows, strix::TokenSampler& sampler, std::uint64_t first,
                            std::span<const std::uint32_t> depth, std::span<std::uint32_t> ids) {
        check(depth.size() == ids.size(), "device sample depth extent matches ids");
        ++device_depth_samples;
        last_depths.assign(depth.begin(), depth.end());
        for (std::size_t r = 0; r < ids.size(); ++r)
            ids[r] = sampler.decide(logits[r], first + depth[r], nullptr).token;
        return true;
    }
    std::uint64_t device_depth_samples = 0;
    std::vector<std::uint32_t> last_depths;
};

// Engine supporting ONLY the legacy 4-argument linear device sampling overload.
struct LinearOnlyDeviceTreeEngine : TreeEngine {
    using TreeEngine::TreeEngine;
    bool sample_logits_rows(Rows, strix::TokenSampler& sampler, std::uint64_t first,
                            std::span<std::uint32_t> ids) {
        ++device_linear_samples;
        for (std::size_t r = 0; r < ids.size(); ++r) ids[r] = sampler.decide(logits[r], first + r, nullptr).token;
        return true;
    }
    std::uint64_t device_linear_samples = 0;
};

void tree_device_sampling() {
    std::array<std::uint32_t, 32> prompt{};
    prompt.fill(2U);

    // 1. Positions overload: full tree speculative decode matches serial reference with 0 host logit reads.
    std::uint64_t total_trees = 0, total_siblings = 0, total_tree_dev = 0, total_lin_dev = 0;
    for (std::uint64_t seed = 0; seed < 24; ++seed) {
        const TokenSamplingPolicy policy{.temperature = 0.85F, .top_p = 0.9F, .seed = seed};
        const auto expected = reference(policy, prompt, 64U);
        double clock = 0.0;
        PositionsDeviceTreeEngine engine{std::span(prompt).first(prompt.size() - 1U), clock, {}};
        sp::EngineVerifyTarget<PositionsDeviceTreeEngine> target(engine);
        strix::TokenSampler device_sampler(policy, sampler_options());
        target.bind_device_sampler(&device_sampler);
        FakeChain chain(prompt, Draft::tree, clock, {});
        sp::BlockDrafter drafter(config(Draft::tree, clock, {}), &chain);
        sp::BlockSpeculator spec(drafter, target, sp::RowRule(policy, request));
        seed_costs(drafter, {});
        drafter.commit(prompt);
        spec.start(prompt.back());
        std::vector<std::uint32_t> out;
        while (out.size() < 64U) {
            const auto before = static_cast<std::uint32_t>(out.size());
            (void)spec.step(out, {64U - before, 16U, prompt.size() + before - 1U});
        }
        check(out == expected, "tree device sampling matches serial coupled reference");
        check(engine.logit_reads == 0U && engine.top_reads == 0U,
              "tree device sampling avoids host logit D2H fallback");
        total_trees += drafter.stats().tree_windows;
        total_siblings += drafter.stats().sibling_taken;
        total_tree_dev += engine.device_tree_samples;
        total_lin_dev += engine.device_linear_samples;
    }
    check(total_trees > 0U && total_siblings > 0U && total_tree_dev == total_trees && total_lin_dev > 0U,
          "tree device sampling ran on every tree window and took siblings");

    // 2. Positions overload with explicit non-sequential tree + observer preserving LogitRows::scores,
    //    plus runtime decline fallback to host logits.
    {
        const TokenSamplingPolicy policy{.temperature = 0.7F, .seed = 99};
        sp::TreeRows tree;
        tree.tokens = {2, 3, 5, 4};
        tree.parent = {-1, 0, 0, 2};
        tree.node = {0, -1, 1, 2};
        tree.depth = {0, 1, 1, 2};  // sibling at row 1 shares depth 1 with main row 2
        double clock = 0.0;
        PositionsDeviceTreeEngine engine(prompt, clock, {});
        sp::EngineVerifyTarget<PositionsDeviceTreeEngine> target(engine);
        target.set_row_rule(sp::RowRule(policy, request));
        strix::TokenSampler device_sampler(policy, sampler_options());
        target.bind_device_sampler(&device_sampler);
        unsigned observed = 0;
        target.set_observer([&](const PositionsDeviceTreeEngine::Rows&, std::uint32_t r) {
            check(r == 4U, "observer sees tree row count");
            ++observed;
        }, true);

        std::vector<std::uint32_t> dev_picks, host_picks;
        target.verify_tree(tree, dev_picks);
        const std::uint64_t first = engine.committed() + 1U;
        check(engine.device_tree_samples == 1U && engine.logit_reads == 0U && observed == 1U,
              "tree device sampling with score-reading observer avoids host read while keeping LogitRows::scores");
        check(engine.asked.back() == PositionsDeviceTreeEngine::LogitRows::scores,
              "sampled tree pass still asks engine for LogitRows::scores");
        check(engine.last_positions == std::vector<std::uint64_t>{first, first + 1U, first + 1U, first + 2U},
              "per-row logical positions equal first + depth[r]");

        // Runtime decline falls back cleanly to host logits with identical picks.
        engine.allow_device_sample = false;
        target.verify_tree(tree, host_picks);
        check(engine.logit_reads == 1U && dev_picks == host_picks,
              "declined device sampling falls back to host logits with identical picks");
    }

    // 3. 5-argument (first, depth) overload handles both tree and linear windows without host logit reads.
    {
        const TokenSamplingPolicy policy{.temperature = 0.7F, .seed = 123};
        const std::array<std::uint32_t, 3> linear{2, 3, 4};
        sp::TreeRows tree;
        tree.tokens = {2, 3, 5, 4};
        tree.parent = {-1, 0, 0, 2};
        tree.node = {0, -1, 1, 2};
        tree.depth = {0, 1, 1, 2};
        double clock = 0.0;
        DepthsDeviceTreeEngine engine(prompt, clock, {});
        sp::EngineVerifyTarget<DepthsDeviceTreeEngine> target(engine);
        target.set_row_rule(sp::RowRule(policy, request));
        strix::TokenSampler device_sampler(policy, sampler_options());
        target.bind_device_sampler(&device_sampler);

        std::vector<std::uint32_t> tree_picks, linear_picks, ref_picks;
        target.verify_tree(tree, tree_picks);
        check(engine.device_depth_samples == 1U && engine.logit_reads == 0U && engine.last_depths == tree.depth,
              "5-arg depth overload handles sampled tree windows");
        target.verify(linear, linear_picks);
        check(engine.device_depth_samples == 2U && engine.logit_reads == 0U &&
                  engine.last_depths == std::vector<std::uint32_t>{0, 1, 2},
              "5-arg depth overload also handles linear windows when 4-arg linear is absent");

        target.bind_device_sampler(nullptr);
        target.verify_tree(tree, ref_picks);
        check(engine.logit_reads == 1U && tree_picks == ref_picks,
              "5-arg depth overload matches host tree sampling");
    }

    // 4. Linear-only device sampler falls back to host for non-sequential trees,
    //    and safely uses linear device sampling for sequential trees.
    {
        const TokenSamplingPolicy policy{.temperature = 0.7F, .seed = 456};
        sp::TreeRows branching;
        branching.tokens = {2, 3, 5};
        branching.parent = {-1, 0, 0};
        branching.node = {0, -1, 1};
        branching.depth = {0, 1, 1};

        sp::TreeRows sequential;
        sequential.tokens = {2, 3, 5};
        sequential.parent = {-1, 0, 1};
        sequential.node = {0, 1, 2};
        sequential.depth = {0, 1, 2};

        double clock = 0.0;
        LinearOnlyDeviceTreeEngine engine(prompt, clock, {});
        sp::EngineVerifyTarget<LinearOnlyDeviceTreeEngine> target(engine);
        target.set_row_rule(sp::RowRule(policy, request));
        strix::TokenSampler device_sampler(policy, sampler_options());
        target.bind_device_sampler(&device_sampler);

        std::vector<std::uint32_t> picks;
        target.verify_tree(branching, picks);
        check(engine.device_linear_samples == 0U && engine.logit_reads == 1U,
              "linear-only engine falls back to host logits for branching tree");
        target.verify_tree(sequential, picks);
        check(engine.device_linear_samples == 1U && engine.logit_reads == 1U,
              "linear-only engine uses device sampling for sequential tree");
    }
}

}  // namespace

int main() {
    lazy_sampled_rows();
    score_read_requirement();
    observer_score_reads();
    async_commit_and_error_safety();
    tree_device_sampling();
    identity_and_accounting();
    distribution();
    compact_rejection_distribution();
    arbiter();
    serial_fallback();
    const TokenSamplingPolicy sampled{.temperature = 0.5F, .seed = 211};
    block_continuation<FakeEngine>(sampled);
    block_continuation<DecodeRowEngine>(sampled);
    block_continuation<DecodeRowEngine>(TokenSamplingPolicy{});
    mtp_backend_rows();
    mtp_host_logits();
    mtp_slot_sampling<HostMtpEngine>();
    mtp_slot_sampling<IdOnlyMtpEngine>();
    mtp_slot_sampling<SplitMtpEngine>();
}
