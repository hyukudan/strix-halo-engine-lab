#include "strix/spec/block/block_drafter.hpp"
#include "strix/spec/lookup/suffix_tail.hpp"
#include "strix/spec/suffix_automaton.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"
#include "strix/spec/verify/row_rule.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <new>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
thread_local bool count_allocations = false;
thread_local std::size_t allocations = 0;

#if defined(__GNUC__)
__attribute__((noinline))
#endif
void release_allocation(void* pointer) noexcept { std::free(pointer); }
}

void* operator new(std::size_t bytes) {
    if (count_allocations) ++allocations;
    if (auto* ptr = std::malloc(std::max(std::size_t{1}, bytes))) return ptr;
    throw std::bad_alloc{};
}
void operator delete(void* pointer) noexcept { release_allocation(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { release_allocation(pointer); }

namespace {
namespace sp = strix::spec;
using Id = std::uint32_t;
using Ids = std::vector<Id>;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Independent small-input oracle. Enumerate earlier ends, compare tokens
// backwards, and count only the occurrences of the longest usable suffix.
sp::SamProposal oracle(std::span<const Id> prompt, std::span<const Id> generated,
                       std::size_t retained, std::size_t oldest, Id gamma, std::span<const Id> extra = {}) {
    sp::SamProposal best;
    if (!gamma) return best;
    auto history = Ids(prompt.begin(), prompt.end());
    history.insert(history.end(), generated.begin(), generated.end());
    const auto committed = history.size();
    history.insert(history.end(), extra.begin(), extra.end());
    const auto visit = [&](sp::SamSource source, std::size_t begin, std::size_t end) {
        for (auto i = begin; i + 1U < end && i < committed; ++i) {
            Id length = 0;
            while (length <= i - begin && history[i - length] == history[history.size() - 1U - length]) ++length;
            if (!length || length < best.match_len) continue;
            if (best.match_len != length || best.source != source) best.hit_count = 0;
            best.match_len = length;
            best.source = source;
            ++best.hit_count;
            best.source_end = i;
            best.count = std::min(gamma, sp::kSamMaxDraft);
            if (source == sp::SamSource::prompt)
                best.count = std::min(best.count, static_cast<Id>(end - i - 1U));
            for (Id j = 0; j < best.count; ++j) best.tokens[j] = history[i + 1U + j % (end - i - 1U)];
        }
    };
    visit(sp::SamSource::prompt, prompt.size() - std::min(retained, prompt.size()), prompt.size());
    visit(sp::SamSource::gen, prompt.size() + oldest, history.size());
    return best;
}

void compare(const sp::SamProposal& got, const sp::SamProposal& want) {
    check(got.source == want.source && got.match_len == want.match_len, "wrong source or match length");
    check(got.hit_count == want.hit_count && got.source_end == want.source_end, "wrong support or recency");
    check(std::ranges::equal(got.ids(), want.ids()), "wrong continuation");
}

void differential() {
    std::mt19937 random(13847);
    constexpr std::array<Id, 8> alphabet{0, UINT32_MAX, 0x80000000U, 1, 3, 5, 37, 91};
    for (Id trial = 0; trial < 240U; ++trial) {
        const auto symbols = 1U + trial % alphabet.size();
        const auto token = [&] { return alphabet[random() % symbols]; };
        Ids prompt(random() % 80U), gen;
        std::ranges::generate(prompt, token);
        const sp::SamLimits limits{static_cast<Id>(3U + random() % 130U), static_cast<Id>(3U + random() % 96U)};
        sp::DualSam sam(prompt, limits);
        const auto bytes = sam.generation_bytes();
        for (Id i = 0; i < 500U; ++i) {
            const auto oldest = static_cast<std::size_t>(sam.oldest_generation());
            const auto gamma = static_cast<Id>(random() % 24U);
            compare(sam.propose(gamma), oracle(prompt, gen, (limits.prompt_states - 1U) / 2U, oldest, gamma));
            check(sam.match_length() == sam.propose(1U).match_len, "confidence shortcut disagrees with suffix");
            if (i % 5U == 0U) {
                const std::array extra{token(), token(), token()};
                compare(sam.propose(gamma, extra),
                        oracle(prompt, gen, (limits.prompt_states - 1U) / 2U, oldest, gamma, extra));
            }
            check(sam.generation_states() <= limits.generation_states && sam.prompt_states() <= limits.prompt_states &&
                  sam.generation_bytes() == bytes, "state/arena growth");
            check(!sam.rewind(gen.size() + 1U) && (!oldest || !sam.rewind(oldest - 1U)), "invalid rewind");
            check(sam.generated() == gen.size(), "invalid rewind moved cursor");
            if (random() % 7U == 0U) {
                gen.resize(oldest + random() % (gen.size() - oldest + 1U));
                check(sam.rewind(gen.size()), "rewind within history failed");
            } else {
                gen.push_back(token());
                sam.append(gen.back());
            }
        }
    }
}

void index_contract() {
    const Ids prompt{1, 2, 3, 5, 6, 1, 2, 3, 7, 8};
    sp::DualSam sam(prompt, {101U, 101U});
    const auto& index = static_cast<const strix::lookup::Index&>(sam);
    sam.commit(std::array{1U, 2U});
    const auto m = index.longest(std::array{3U}, 2U, UINT32_MAX);
    check(m.length == 3U && m.available == 5U && m.next[0] == 7U && m.next[4] == 3U &&
          m.distance == 5U && m.source_end == 7U, "legacy hypothetical continuation");
    check(sam.generated() == 2U && sam.propose().hit_count == 2U, "lookahead committed a token");
    check(index.longest({}, 3U, 1U).length == 0U, "minimum match ignored");
    sam.commit(std::array{3U, 9U, 1U, 2U, 3U});
    check(sam.propose().source == sp::SamSource::gen && sam.propose().tokens[0] == 9U, "generation tie");
    check(sam.rewind(2U), "lookahead rewind");
    compare(sam.propose(16, std::array{3U}), oracle(prompt, std::array{1U, 2U}, 101U, 0U, 16, std::array{3U}));
    sam.append(3U);
    check(sam.propose().source == sp::SamSource::prompt, "discarded branch survived lookahead");
}

void long_history() {
    constexpr Id n = 1U << 18;
    Ids prompt(n);
    std::mt19937 random(1789);
    std::ranges::generate(prompt, [&] { return static_cast<Id>(random()); });
    const auto index = sp::make_sam_prompt(prompt);
    check(sp::sam_prefix_size(index, prompt, 31U) == 0U, "oversized prompt admitted through prefix cache");
    sp::DualSam a(index, n + 1U), b(index, 513U);
    check(a.prompt() == b.prompt() && a.prompt_bytes() < 32U * 1024U * 1024U, "prompt arena");
    const auto bytes = a.generation_bytes();
    a.commit(std::span(prompt).first(n / 2U));
    const auto match = a.propose(1000U);
    check(match.match_len == n / 2U && match.source == sp::SamSource::prompt &&
          std::ranges::equal(match.ids(), std::span(prompt).subspan(n / 2U, 16U)), "long prompt match");
    check(b.generated() == 0U, "prompt reuse leaked generation");
    b.commit(std::span(prompt).subspan(31U, 17U));
    check(b.propose().tokens[0] == prompt[48U], "second turn lost prompt");
    check(a.rewind(0U), "full rewind");
    for (Id i = 0; i < n / 2U; ++i) a.append(i % 7U);
    for (Id i = n / 2U; i > 100U; i -= 97U) {
        check(a.rewind(i), "long rewind");
        const auto p = a.propose();
        check(p.match_len == i - 7U && p.tokens[0] == i % 7U && p.hit_count == 1U, "periodic rewind");
    }
    check(a.rewind(0), "reset after periodic stream");
    for (Id i = 0; i < n / 2U; ++i) a.append(UINT32_MAX);
    a.append(0U);
    check(a.oldest_generation() != 0U && a.generation_bytes() == bytes, "slide did not stay bounded");
    check(a.rewind(n / 2U), "rewind from an adversarial extension");
    a.append(37U);
    check(a.propose().source != sp::SamSource::gen, "stale branch after divergent append");
    for (const Id bad : {0U, 1U, 2U, UINT32_MAX}) {
        bool refused = false;
        try { sp::DualSam invalid(index, bad); }
        catch (const std::invalid_argument&) { refused = true; }
        check(refused, "invalid state budget accepted");
    }
}

void frequent_suffix() {
    // Distinct values after the same field name. The winner has a large
    // end-position set even though the next value is unpredictable.
    constexpr Id fields = 24000U;
    constexpr std::array<Id, 4> key{3U, 5U, 7U, 11U};
    sp::DualSam sam(std::span<const Id>{}, {3U, 10U * fields + 1U});
    for (Id i = 0; i < fields; ++i) {
        sam.commit(key);
        const auto p = sam.propose(1);
        check(p.hit_count == i && (!i || (p.match_len == 4U && p.tokens[0] == 100U + i - 1U)),
              "field support or latest value");
        sam.append(100U + i);
    }
    check(sam.rewind(5U * 5000U), "field rewind");
    sam.commit(key);
    check(sam.propose().hit_count == 5000U, "stale field count after rewind");
    sam.append(77U);
    sam.commit(key);
    const auto p = sam.propose();
    check(p.hit_count == 5001U && p.tokens[0] == 77U, "field branch kept abandoned occurrences");
}

sp::SamConfig host_config(sp::SamMode mode = sp::SamMode::standalone) {
    sp::SamConfig config;
    config.mode = mode;
    config.limits = {16385U, 4097U};
    return config;
}

void policy_and_reuse() {
    auto config = host_config();
    sp::SamPolicy policy(config);
    sp::SamProposal match;
    match.count = 16U;
    for (const Id length : {0U, 3U, 4U, 7U, 8U, 15U, 16U, UINT32_MAX}) {
        match.match_len = length;
        const Id width = length < 4U ? 1U : length < 8U ? 4U : length < 16U ? 8U : 16U;
        for (Id room = 0; room < 21U; ++room)
            check(policy.choose(match, room).rows == std::min(room, width), "match/room width");
    }
    match.count = 2U;
    check(policy.choose(match, 20U).rows == 3U, "limited continuation");
    match.count = 16U;
    policy.observe(15, 2);
    check(policy.choose(match, 16).rows == 1, "low acceptance did not back off immediately");
    policy.observe(1, 1);
    check(policy.choose(match, 16).rows == 8, "EMA did not limit recovery");
    policy.observe(1, 1);
    check(policy.choose(match, 16).rows == 16, "shadow predictions did not recover");
    for (const Id cap : {0U, 17U, UINT32_MAX}) {
        config.max_verify_rows = cap;
        bool refused = false;
        try { const sp::SamPolicy bad(config); }
        catch (const std::invalid_argument&) { refused = true; }
        check(refused, "invalid verify cap");
    }
    sp::ProposerConfig cfg;
    cfg.dual_sam = host_config(sp::SamMode::hybrid);
    const Ids prompt{1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 8, 9};
    sp::ContextProposer first(cfg);
    first.commit(prompt);
    cfg.dual_sam.prefix = first.sam_prompt();
    auto turn = prompt;
    turn.insert(turn.end(), {1, 2, 3, 4});
    sp::ContextProposer second(cfg);
    second.commit(turn);
    const auto copy = second.propose({}, 15U);
    check(first.sam_prompt() == second.sam_prompt() && first.tokens() == prompt.size() &&
          second.tokens() == turn.size(), "shared prompt lifetime or turn isolation");
    check(copy.sam_source == sp::SamSource::prompt && copy.hit_count == 2U && copy.match_length == 4U &&
          copy.tokens == Ids({8, 9}) && second.sam_route() == sp::SamRoute::copy, "recent prompt continuation");
    turn[3] = 77U;
    sp::ContextProposer other(cfg);
    other.commit(turn);
    check(other.sam_prompt() != first.sam_prompt(), "stale prefix was reused");
    first.commit(std::array{1000U});
    check(first.propose({}, 15).tokens.empty() && first.sam_route() == sp::SamRoute::model, "weak hybrid route");

    sp::ProposerConfig standalone_cfg;
    standalone_cfg.dual_sam = host_config(sp::SamMode::standalone);
    sp::ContextProposer standalone_backoff(standalone_cfg);
    standalone_backoff.commit(prompt);
    standalone_backoff.commit(std::array{1U, 2U, 3U, 4U});
    check(!standalone_backoff.propose({}, 15).tokens.empty(), "standalone initial strong match");
    standalone_backoff.observe_sam(2, 0);
    check(standalone_backoff.propose({}, 15).tokens.empty() && standalone_backoff.sam_route() == sp::SamRoute::target,
          "standalone K=1 backoff");
    standalone_backoff.commit(std::array{8U});
    check(standalone_backoff.propose({}, 15).tokens == Ids{9U}, "standalone one-row shadow recovery");

    sp::SamPolicy hybrid_policy(host_config(sp::SamMode::hybrid));
    match.match_len = 8U;
    match.count = 16U;
    hybrid_policy.observe(15, 2);
    const auto backed_off = hybrid_policy.choose(match, 12U);
    check(backed_off.route == sp::SamRoute::model && backed_off.rows == 12U,
          "hybrid backoff must fall back to model drafter, not target/1");
    check(hybrid_policy.choose(match, 1U).route == sp::SamRoute::target &&
          hybrid_policy.choose(match, 1U).rows == 1U, "hybrid room=1 stays target/1");

    sp::ContextProposer hybrid_backoff(cfg);
    hybrid_backoff.commit(prompt);
    hybrid_backoff.commit(std::array{1U, 2U, 3U, 4U});
    check(!hybrid_backoff.propose({}, 15).tokens.empty(), "hybrid initial strong match");
    hybrid_backoff.observe_sam(2, 0);
    check(hybrid_backoff.propose({}, 15).tokens.empty() && hybrid_backoff.sam_route() == sp::SamRoute::model,
          "hybrid backoff routes to model");
    hybrid_backoff.commit(std::array{8U});
    check(hybrid_backoff.propose({}, 15).tokens == Ids{9U} && hybrid_backoff.sam_route() == sp::SamRoute::copy,
          "hybrid shadow recovery returns to copy");
}

Ids repeat(std::string_view text, Id count) {
    Ids result;
    for (Id i = 0; i < count; ++i)
        for (const char c : text) result.push_back(static_cast<unsigned char>(c));
    return result;
}

// Host target with a recorded serial trace. Rejecting a row must also roll
// back its input. Poison the rows after a mismatch to detect overcommit.
class TraceTarget final : public sp::VerifyTarget {
public:
    explicit TraceTarget(std::span<const Id> trace) : trace_(trace) {}
    void verify(std::span<const Id> input, Ids& picks) override {
        check(!input.empty() && input.size() <= 16U && committed.size() + input.size() <= trace_.size(),
              "verify outside grant");
        pending_ = input;
        picks.resize(input.size());
        sp::select_linear_rows(input.subspan(1), picks, [&](Id i) { return trace_[committed.size() + i]; });
        const auto valid = sp::greedy_verified_rows(input.subspan(1), picks, picks.size());
        std::ranges::fill(std::span(picks).subspan(valid), UINT32_MAX);
    }
    void commit(Id count) override {
        check(count && count <= pending_.size(), "commit outside window");
        committed.insert(committed.end(), pending_.begin(), pending_.begin() + count);
    }
    Ids committed;
private:
    std::span<const Id> trace_, pending_;
};

struct ReplayStats {
    std::size_t rounds = 0, proposed = 0, accepted = 0;
    Id widest = 0;
};

ReplayStats replay(const Ids& prompt, const Ids& trace, Id limit = 16U) {
    sp::BlockConfig cfg;
    cfg.proposer.dual_sam = host_config();
    cfg.proposer.dual_sam.max_verify_rows = limit;
    sp::BlockDrafter drafter(cfg);
    drafter.commit(prompt);
    TraceTarget target(trace);
    sp::BlockSpeculator runner(drafter, target);
    runner.start(prompt.back());
    Ids out;
    ReplayStats stats;
    bool backoff = false;
    while (out.size() < trace.size()) {
        const auto left = static_cast<Id>(trace.size() - out.size());
        const auto r = runner.step(out, {.remaining = left, .max_rows = 32U, .context = prompt.size() + out.size() - 1U});
        check(r.rows <= std::min(limit, left) && r.emitted == 1U + r.accepted && r.emitted <= r.rows,
              "step width, correction or bonus");
        check(!backoff || r.rows == 1U, "did not back off after a miss");
        backoff = r.proposed && r.accepted * 4U < r.proposed;
        ++stats.rounds;
        stats.widest = std::max(stats.widest, r.rows);
        stats.proposed += r.proposed;
        stats.accepted += r.accepted;
    }
    check(out == trace, "greedy stream differs from serial");
    Ids state{prompt.back()};
    state.insert(state.end(), trace.begin(), trace.end() - 1);
    check(target.committed == state, "greedy target state differs from serial");
    return stats;
}

void workloads() {
    for (const auto text : {"for (unsigned i = 0; i < size; ++i) values[i] *= scale;\n",
                            R"({"tool":"lookup","arguments":{"type":"record","active":true}})",
                            "A recurring sentence with a familiar ending. "}) {
        const auto prompt = repeat(text, 3U);
        auto trace = repeat(text, 96U);
        const auto copy = replay(prompt, trace);
        check(copy.widest == 16U && copy.accepted * 100U > copy.proposed * 97U &&
              copy.rounds * 8U < trace.size(), "structured replay did not use deep, accurate copies");
        for (std::size_t pos = 31U; pos < trace.size(); pos += 211U) trace[pos] = static_cast<Id>(pos + 1000U);
        const auto edits = replay({0U}, trace, 9U);
        check(edits.widest == 9U && edits.accepted > edits.proposed * 4U / 5U &&
              edits.accepted < edits.proposed, "edited generation did not reject and recover");
    }
    Ids random(8192);
    std::mt19937 rng(9149);
    std::ranges::generate(random, [&] { return static_cast<Id>(rng() % 64000U); });
    const auto miss = replay({3U}, random);
    check(miss.proposed == 0U && miss.rounds == random.size(), "unpredictable input wasted verify rows");
}

void allocation_bound() {
    const auto prompt = repeat("const auto token = values[index];\n", 4);
    const auto trace = repeat("const auto token = values[index];\n", 500);
    sp::BlockConfig cfg;
    cfg.proposer.dual_sam = host_config();
    cfg.proposer.dual_sam.limits.generation_states = 513U;
    sp::BlockDrafter drafter(cfg);
    drafter.commit(prompt);
    TraceTarget target(trace);
    target.committed.reserve(trace.size());
    sp::BlockSpeculator runner(drafter, target);
    runner.start(prompt.back());
    Ids out;
    out.reserve(trace.size());
    // Warm process-wide options. All three stream buffers are caller-owned.
    (void)runner.step(out, {.remaining = 16U});
    allocations = 0;
    count_allocations = true;
    while (out.size() < trace.size()) {
        const auto remaining = static_cast<Id>(trace.size() - out.size());
        const auto r = runner.step(out, {.remaining = remaining, .context = prompt.size() + out.size() - 1U});
        check(r.emitted != 0U, "allocation test made no progress");
    }
    count_allocations = false;
    check(allocations == 0U && out == trace, "standalone decode allocated after initialization");
}

class CountingChain final : public sp::ChainDrafter {
public:
    bool defer_draft() noexcept override { ++offers; return false; }
    void draft(std::span<const Id> prefix, Id count, Ids& out) override {
        check(prefix.empty(), "model was given an uncommitted copy prefix");
        ++calls;
        out.assign(count, 97U);
    }
    void accept(std::span<const Id> emitted) override {
        followed.insert(followed.end(), emitted.begin(), emitted.end());
    }
    Id offers = 0, calls = 0;
    Ids followed;
};

void hybrid_and_stops() {
    for (const auto mode : {sp::SamMode::standalone, sp::SamMode::hybrid}) {
        sp::BlockConfig cfg;
        cfg.proposer.dual_sam = host_config(mode);
        cfg.chain_max_k = 3U;
        cfg.fixed_costs = true;
        cfg.chain_seed_step_ms = cfg.chain_seed_flush_ms = 0.001;
        CountingChain model;
        sp::BlockDrafter drafter(cfg, &model);
        for (Id i = 1U; i <= 16U; ++i) drafter.seed_verify_ms(i, 1.0);
        const auto prompt = repeat("abcdefghijklmnopqrst", 3);
        drafter.commit(prompt);
        const auto copy = drafter.next({});
        check(copy.copy == 15 && !model.calls && !model.offers, "strong match must bypass model work");
        drafter.observe(copy, 0, 1.0, std::array{37U}, prompt.size() - 1U);
        const auto weak = drafter.next({});
        if (mode == sp::SamMode::hybrid) {
            check(weak.source == sp::Source::model && model.offers == 1 && model.calls == 1 &&
                  model.followed == Ids{37U}, "model did not catch up and resume on a weak match");
        } else {
            check(weak.rows() == 1 && !model.offers && !model.calls && model.followed.empty(),
                  "standalone touched a model drafter");
        }
    }
    // SHARED-1: under SamMode::hybrid, a strong lookup hit while Dual-SAM is in backoff must fall back
    // to the neural drafter (Source::model, K > 0) instead of emitting Source::serial (K = 0).
    {
        sp::BlockConfig cfg;
        cfg.proposer.dual_sam = host_config(sp::SamMode::hybrid);
        cfg.chain_max_k = 3U;
        cfg.fixed_costs = true;
        cfg.chain_seed_step_ms = cfg.chain_seed_flush_ms = 0.001;
        CountingChain model;
        sp::BlockDrafter drafter(cfg, &model);
        for (Id i = 1U; i <= 16U; ++i) drafter.seed_verify_ms(i, 1.0);
        const Ids prompt{1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 8, 9, 1, 2, 3, 4};
        drafter.commit(prompt);
        const auto copy = drafter.next({});
        check(copy.source == sp::Source::lookup && copy.copy > 0U && !model.calls,
              "hybrid backoff test: initial strong match uses copy");
        // Trigger backoff with 0 accepted, then re-commit the matching 4-gram so the next step is a strong hit during backoff.
        drafter.observe(copy, 0U, 1.0, std::array{99U, 1U, 2U, 3U, 4U}, prompt.size() - 1U);
        const auto during_backoff = drafter.next({});
        check(during_backoff.source == sp::Source::model && during_backoff.drafts.size() == 3U && model.calls == 1U,
              "hybrid backoff with strong lookup hit must route to model (not K=0 serial)");
        // Shadow prediction sees matching continuation token 8U and recovers Dual-SAM back to copy.
        drafter.observe(during_backoff, 0U, 1.0, std::array{8U}, prompt.size() + 4U);
        const auto recovered = drafter.next({});
        check(recovered.source == sp::Source::lookup && recovered.copy > 0U && recovered.drafts.front() == 9U,
              "hybrid backoff recovers back to copy after shadow hit");
    }
    const auto prompt = repeat("abcdefghijklmnopqrst", 3);
    const auto trace = repeat("abcdefghijklmnopqrst", 1);
    sp::BlockConfig cfg;
    cfg.proposer.dual_sam = host_config();
    sp::BlockDrafter drafter(cfg);
    drafter.commit(prompt);
    TraceTarget target(trace);
    sp::BlockSpeculator runner(drafter, target);
    runner.start(prompt.back());
    Ids out;
    const std::array stops{trace[4], trace[6]};
    const auto step = runner.step(out, {.remaining = 20, .eos = trace[8], .stop_tokens = stops});
    check(step.emitted == 5 && step.accepted == 4 && out.back() == stops[0] &&
          target.committed.back() == trace[3], "matching stop was consumed");
}

// For the point proposal q = delta_x, accept with probability p(x).
// The residual is exactly the conditional target off x. Enumerate uniform
// cells that tile each conditional support, including x outside the support.
void distribution() {
    constexpr std::array<Id, 4> ids{0U, 1U, 2U, 3U};
    constexpr std::array weights{0.5, 0.25, 0.125, 0.125};
    const auto p = strix::make_token_distribution_from_probabilities(ids, weights);
    constexpr Id cells = 168U;  // divisible by 8, 7, 6 and 4
    for (Id x = 0; x <= 4U; ++x) {
        strix::TokenSampler sampler({.temperature = 1.0F}, {});
        const auto point = sampler.draft_point(x, 0);
        std::array<Id, 4> counts{}, coupled{};
        for (Id i = 0; i < 8U; ++i) {
            const auto u = (i + 0.5) / 8.0;
            const auto same = strix::decide_token_coupled(p, &point, u);
            check(same.accepted == (same.token == x) && same.token == p.sample(u), "incorrect coupled decision");
            ++coupled.at(same.token);
            for (Id j = 0; j < cells; ++j) {
                const auto pick = strix::decide_token(p, &point, 0.0, u, (j + 0.5) / cells);
                check(pick.accepted == (pick.token == x) && pick.accepted != pick.residual, "bad residual support");
                ++counts.at(pick.token);
            }
        }
        for (const auto i : ids) {
            check(coupled[i] == 8.0 * weights[i] && counts[i] == coupled[i] * cells,
                  "nonzero total variation on the finite target");
        }
    }
}

// A row depends on its predecessor and its absolute position. Unverified
// suffixes cannot affect the next draw, even when the tentative KV differs.
class SampleTarget final : public sp::VerifyTarget {
public:
    bool supports_row_rule(bool) const override { return true; }
    void set_row_rule(const sp::RowRule& value) override { rule = value; }
    void set_first_position(std::uint64_t position) override { start = position; }
    static std::array<float, 5> logits(Id parent, std::uint64_t position) {
        std::array<float, 5> row{0.0F, 0.25F, 0.0F, -0.5F, -0.25F};
        row[(parent + 1U) % row.size()] = position % 17U == 0U ? 0.25F : 8.0F;
        return row;
    }
    void verify(std::span<const Id> input, Ids& picks) override {
        pending = input;
        picks.resize(input.size());
        sp::select_linear_rows(input.subspan(1), picks, [&](Id i) {
            ++draws;
            return rule.row_token(logits(input[i], start + i), start + i);
        });
    }
    void commit(Id count) override {
        committed.insert(committed.end(), pending.begin(), pending.begin() + count);
    }
    sp::RowRule rule;
    std::uint64_t start = 0;
    std::span<const Id> pending;
    Ids committed;
    std::size_t draws = 0;
};

void stochastic_streams() {
    constexpr Id n = 2048U;
    Ids prompt(100);
    for (Id i = 0; i < prompt.size(); ++i) prompt[i] = i % 5U;
    for (const auto identity : {strix::SamplingPolicyIdentity::legacy_v1, strix::SamplingPolicyIdentity::keyed_race_v3}) {
        strix::TokenSamplingPolicy sampling;
        sampling.identity = identity;
        sampling.seed = 9197U;
        sampling.temperature = 0.85F;
        sampling.top_k = 4;
        sampling.top_p = 0.97F;
        const sp::RowRule rule(sampling, 17U);
        auto reference = rule.make_sampler();
        sp::BlockConfig cfg;
        cfg.proposer.dual_sam = host_config();
        sp::BlockDrafter drafter(cfg);
        drafter.commit(prompt);
        SampleTarget target;
        sp::BlockSpeculator runner(drafter, target, rule);
        runner.start(prompt.back());
        Ids serial{prompt.back()}, out;
        for (Id i = 0; i < n; ++i) {
            const auto position = prompt.size() + i;
            serial.push_back(reference.decide(SampleTarget::logits(serial.back(), position), position, nullptr).token);
        }
        Id rejected = 0, matched = 0;
        while (out.size() < n) {
            const auto r = runner.step(out, {.remaining = n - static_cast<Id>(out.size()), .max_rows = 16,
                                             .context = prompt.size() - 1U + out.size()});
            check(r.emitted != 0, "sampled progress");
            matched += r.accepted;
            rejected += r.accepted < r.proposed ? 1U : 0U;
        }
        check(matched && rejected && target.draws == n, "sampled coverage or excess random draws");
        check(std::ranges::equal(out, std::span(serial).subspan(1)) &&
              std::ranges::equal(target.committed, std::span(serial).first(n)), "sampled stream/state identity");
    }
}

void incremental_probe_parity() {
    std::mt19937 random(94217);
    constexpr std::array<Id, 8> alphabet{0, UINT32_MAX, 0x80000000U, 1, 3, 5, 37, 91};
    for (Id trial = 0; trial < 200U; ++trial) {
        const auto symbols = 1U + trial % alphabet.size();
        const auto token = [&] { return alphabet[random() % symbols]; };
        Ids prompt(random() % 64U), gen;
        std::ranges::generate(prompt, token);
        const sp::SamLimits limits{static_cast<Id>(3U + random() % 96U), static_cast<Id>(3U + random() % 80U)};
        sp::DualSam sam(prompt, limits);
        for (Id step = 0; step < 120U; ++step) {
            if (step % 4U == 0U) {
                const Id prefix_len = static_cast<Id>(random() % 6U);
                Ids extra(prefix_len);
                std::ranges::generate(extra, token);
                const Id gamma = static_cast<Id>(1U + random() % sp::kSamMaxDraft);
                sp::DualSam::ProbeState state{};
                const auto inc = sam.begin_probe(gamma, extra, state);
                const auto ref = sam.propose(gamma, extra);
                compare(inc, ref);
                // Step incrementally by up to 8 tokens (both continuation tokens and random tokens)
                // and verify exact parity vs full-scan propose(1, extra) on every step.
                const Id steps = static_cast<Id>(1U + random() % 8U);
                for (Id k = 0; k < steps; ++k) {
                    const Id next_tok = (k < inc.count && (random() % 2U == 0U)) ? inc.tokens[k] : token();
                    extra.push_back(next_tok);
                    const auto m_inc = sam.advance_probe(state, next_tok);
                    const auto m_ref = sam.propose(1U, extra);
                    check(m_inc.source == m_ref.source && m_inc.match_len == m_ref.match_len &&
                              m_inc.hit_count == m_ref.hit_count && m_inc.source_end == m_ref.source_end,
                          "incremental probe disagreed with full-scan propose(1, extra)");
                }
            }
            if (random() % 7U == 0U) {
                const auto oldest = static_cast<std::size_t>(sam.oldest_generation());
                gen.resize(oldest + random() % (gen.size() - oldest + 1U));
                check(sam.rewind(gen.size()), "rewind within history failed");
            } else {
                gen.push_back(token());
                sam.append(gen.back());
            }
        }
    }
}

void suffix_tail_zero_alloc() {
    const Ids history{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 40,
                      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 41};
    sp::DualSam sam(history);
    std::array<double, 18> costs{};
    costs.fill(8.0);
    sp::SuffixTailPolicy policy{costs, 0.5, 2.0, 0.5, 17U};
    Ids chain{1, 2, 3, 4, 5, 6, 7, 8};
    chain.reserve(16U);
    allocations = 0;
    count_allocations = true;
    const unsigned added = sp::append_suffix_tail(sam, chain, policy);
    count_allocations = false;
    check(added == 4U && chain.size() == 12U, "suffix tail expected 4 appended tokens");
    check(allocations == 0U, "incremental append_suffix_tail must perform zero heap allocations");
}
}  // namespace

int main() {
    try {
        differential();
        index_contract();
        long_history();
        frequent_suffix();
        policy_and_reuse();
        workloads();
        allocation_bound();
        hybrid_and_stops();
        distribution();
        stochastic_streams();
        incremental_probe_parity();
        suffix_tail_zero_alloc();
        std::cout << "Dual-SAM host checks passed\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return EXIT_FAILURE;
    }
}
