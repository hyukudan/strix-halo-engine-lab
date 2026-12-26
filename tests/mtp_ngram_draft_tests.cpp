#include "strix/spec/lookup/mtp_ngram_draft.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) { ++failures; std::fprintf(stderr, "FAIL: %s\n", what.c_str()); }
}
using V = std::vector<std::uint32_t>;
// Reference of MtpNgramDraft::lookup with one index per suffix length (the incumbent's semantics, brute force): the
// longest n in [min,max] with an earlier exact occurrence that is not the suffix itself, its most recent occurrence's
// continuation and the occurrences continuing alike.
struct RefLookup { V out; std::uint32_t suffix = 0, support = 0; };
RefLookup ref_lookup(const V& context, const V& extra, std::size_t length, std::uint32_t min_n, std::uint32_t max_n) {
    RefLookup r;
    const auto total = context.size() + extra.size();
    const auto at = [&](std::size_t i) { return i < context.size() ? context[i] : extra[i - context.size()]; };
    for (std::uint32_t n = max_n; n >= min_n; --n) {
        if (total < n) continue;
        std::size_t chosen = SIZE_MAX;
        std::uint32_t count = 0, first = 0;
        for (std::size_t e = context.size(); e-- > 0;) {
            if (e + 1 < n || e + 1 >= total) continue;
            bool same = true;
            for (std::uint32_t k = 0; k < n && same; ++k) same = context[e + 1 - n + k] == at(total - n + k);
            if (!same) continue;
            if (chosen == SIZE_MAX) { chosen = e; first = at(e + 1); }
            if (at(e + 1) == first) ++count;
        }
        if (chosen == SIZE_MAX) continue;
        for (std::size_t i = chosen + 1; i < total && r.out.size() < length; ++i) r.out.push_back(at(i));
        r.suffix = n; r.support = count;
        return r;
    }
    return r;
}

// Exact replica of the legacy 2-pass MtpNgramDraft::lookup algorithm (collect all (end, m) into a vector, then scan).
RefLookup legacy_two_pass_lookup(const V& context, const V& extra, std::size_t length,
    std::uint32_t min_n, std::uint32_t max_n) {
    RefLookup r;
    const auto total = context.size() + extra.size();
    const auto at = [&](std::size_t i) { return i < context.size() ? context[i] : extra[i - context.size()]; };
    if (total < min_n) return r;
    strix::ContextKeyIndex index(min_n);
    V prefix;
    prefix.reserve(context.size());
    for (const auto t : context) {
        prefix.push_back(t);
        index.push(prefix);
    }
    V key(min_n);
    for (std::size_t i = 0; i < min_n; ++i) key[i] = at(total - min_n + i);
    std::vector<std::pair<std::size_t, std::uint32_t>> found;
    std::uint32_t n = 0;
    index.for_each(key, [&](std::size_t end) {
        if (end + 1 >= total) return true;
        std::uint32_t m = 0;
        while (m < max_n && m <= end && m < total && context[end - m] == at(total - 1 - m)) ++m;
        if (m >= min_n) {
            found.emplace_back(end, m);
            n = std::max(n, m);
        }
        return true;
    });
    std::size_t chosen = SIZE_MAX;
    std::uint32_t count = 0;
    std::uint32_t first = 0;
    for (const auto& [end, m] : found) {
        if (m < n) continue;
        if (chosen == SIZE_MAX) { chosen = end; first = at(end + 1); }
        if (at(end + 1) == first) ++count;
    }
    if (chosen == SIZE_MAX) return r;
    for (std::size_t i = chosen + 1; i < total && r.out.size() < length; ++i) r.out.push_back(at(i));
    r.suffix = n;
    r.support = count;
    return r;
}

void check_equiv_two_pass(const V& context, const V& extra, std::size_t length,
    std::uint32_t min_n, std::uint32_t max_n, const std::string& label) {
    strix::MtpNgramDraftConfig cfg;
    cfg.min_suffix = min_n;
    cfg.max_suffix = max_n;
    strix::MtpNgramDraft d(cfg);
    d.reset(context);
    std::uint32_t suffix = 999, support = 999;
    const auto out = d.lookup(extra, length, suffix, support);
    const auto old2 = legacy_two_pass_lookup(context, extra, length, min_n, max_n);
    const auto brute = ref_lookup(context, extra, length, min_n, max_n);
    check(out == old2.out && suffix == old2.suffix && support == old2.support, label + " (vs legacy 2-pass)");
    check(out == brute.out && suffix == brute.suffix && support == brute.support, label + " (vs brute ref)");
}
}  // namespace

int main() {
    using strix::MtpNgramDraft;
    using strix::MtpNgramDraftConfig;
    {
        // Lookup: longest suffix, most recent occurrence, continuation through the extra tokens.
        MtpNgramDraft d;
        d.reset(V{1, 2, 3, 4, 5, 9, 2, 3, 7, 8, 6});
        std::uint32_t suffix = 0, support = 0;
        auto out = d.lookup(V{2, 3}, 4, suffix, support);
        check(out == V{7, 8, 6, 2} && suffix == 2 && support == 1, "most recent occurrence of a 2-gram");
        out = d.lookup(V{9, 2, 3}, 2, suffix, support);
        check(out == V{7, 8} && suffix == 3, "longer suffix preferred");
        out = d.lookup(V{4, 5}, 3, suffix, support);
        check(out == V{9, 2, 3} && suffix == 2, "continuation of an older occurrence");
        out = d.lookup(V{42, 43}, 3, suffix, support);
        check(out.empty() && suffix == 0, "no match");
        // Support: two earlier occurrences followed by the same token.
        MtpNgramDraft s;
        s.reset(V{5, 6, 1, 5, 6, 1, 0, 5, 6});
        out = s.lookup({}, 2, suffix, support);
        check(out == V{1, 0} && support == 2, "support counts agreeing earlier occurrences");
    }
    {
        // Gate: with the default prior (0.2) the extension is withheld until shadow scoring has seen it
        // right; a request that copies opens it, one that does not keeps it closed.
        MtpNgramDraftConfig config;
        MtpNgramDraft d(config);
        const V text{10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29};
        V prompt = text;
        prompt.push_back(99);
        d.reset(prompt);
        std::vector<double> acc;
        // The output copies `text`: pending 10, the MTP chain keeps one confident draft (11).
        std::size_t at = 0;
        bool opened = false;
        std::uint32_t pending = 10;
        for (int cycle = 0; cycle < 8 && at + 3 < text.size(); ++cycle) {
            const V drafts{text[at + 1], 777, 778};
            auto ext = d.begin_cycle(pending, drafts, 1, 7, acc);
            if (!ext.empty()) {
                opened = true;
                check(ext.front() == text[at + 2] && acc.size() == ext.size(), "extension continues the copied text");
                d.used(ext.size());
            }
            // The target emits the next three copied tokens.
            const V emitted{text[at + 1], text[at + 2], text[at + 3]};
            d.finish_cycle(emitted);
            pending = emitted.back();
            at += 3;
        }
        check(opened, "copying opens the gate");
        check(d.stats().accepted_rows > 0 && d.stats().extended_cycles > 0, "accepted extension rows are counted");
        check(d.stats().shadow_right_rows >= d.stats().accepted_rows && d.stats().scored_cycles > 0, "shadow scoring is counted");
    }
    {
        MtpNgramDraft d;
        d.reset(V{1, 2, 3, 4, 1, 2, 9});
        std::vector<double> acc;
        std::uint32_t pending = 1;
        int extended = 0;
        // The context suggests "1 2 -> 3/9" but the output never follows it.
        for (int cycle = 0; cycle < 20; ++cycle) {
            auto ext = d.begin_cycle(pending, V{2, 50, 51}, 1, 7, acc);
            if (!ext.empty()) { ++extended; d.used(ext.size()); }
            const V emitted{2, static_cast<std::uint32_t>(60 + cycle), 1};
            d.finish_cycle(emitted);
            pending = 1;
        }
        check(extended == 0, "a request that does not copy never gets extension rows");
        check(d.stats().cycles > 0, "shadow proposals are still scored");
        check(d.stats().scored_cycles == d.stats().cycles && d.stats().shadow_right_rows == 0 && d.stats().extension_rows == 0,
            "wrong shadow proposals are scored, counted as not right and never verified");
        check(d.acceptance(2, false, 0) < 0.2, "shadow scoring lowers the learned acceptance");
    }
    {
        // No extension when the chain is not cut or nothing is confident.
        MtpNgramDraft d;
        d.reset(V{1, 2, 3, 1, 2});
        std::vector<double> acc;
        check(d.begin_cycle(2, V{3, 1, 2}, 3, 3, acc).empty(), "full chain is not extended");
        d.finish_cycle(V{3});
        check(d.begin_cycle(3, V{1, 2}, 0, 7, acc).empty(), "no confident draft, no extension");
    }
    {
        // Cross-request lookup: request B copies text that only request A's context holds.
        MtpNgramDraftConfig config;
        config.prior = 0.6;  // open from the start for this test (the default prior keeps it closed until learned)
        MtpNgramDraft a(config), b(config), c(config);
        const V text{40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59};
        a.reset(text);
        b.reset(V{7, 8, 9});
        c.reset(V{7, 8, 9});
        std::vector<double> acc;
        // B has no own match: without peers nothing, with peers A's continuation (4-token suffix 40..43 + draft 44).
        check(c.begin_cycle(40, V{41, 42, 43, 44}, 4, 7, acc).empty(), "no peers, no cross-request extension");
        b.set_peers({&a, &b});
        auto ext = b.begin_cycle(40, V{41, 42, 43, 44}, 4, 7, acc);
        check(ext.size() == 3 && ext[0] == 45 && ext[2] == 47 && acc.size() == 3, "peer context continues the chain");
        b.used(ext.size());
        b.finish_cycle(V{41, 42, 43, 44, 45, 46, 47, 48});
        check(b.stats().peer_cycles == 1 && b.stats().peer_extension_rows == 3 && b.stats().peer_accepted_rows == 3,
            "peer rows are counted and accepted");
        check(b.peer_acceptance(0) > config.prior && b.acceptance(4, false, 0) == config.prior,
            "peer rows learn in their own cells");
        // A wrong peer continuation closes the peer cells, not the own ones.
        MtpNgramDraft d(config);
        d.reset(V{7, 8, 9});
        d.set_peers({&a});
        for (int cycle = 0; cycle < 12; ++cycle) {
            auto e = d.begin_cycle(40, V{41, 42, 43, 44}, 4, 7, acc);
            if (!e.empty()) d.used(e.size());
            d.finish_cycle(V{41, 42, 43, 44, static_cast<std::uint32_t>(900 + cycle)});
        }
        check(d.peer_acceptance(0) < config.floor, "peer rows that are never right stop being proposed");
        // Peers never shorten an own match: A's own lookup is unchanged by peers.
        MtpNgramDraft e(config);
        e.reset(V{1, 2, 3, 4, 5, 1, 2});
        e.set_peers({&a});
        auto own = e.begin_cycle(2, V{3, 4}, 2, 7, acc);
        check(!own.empty() && own[0] == 5 && e.stats().peer_cycles == 0, "own context first");
    }
    {
        // One min_suffix-key index answers every suffix length exactly as one index per length did.
        const std::uint32_t ranges[][2] = {{2, 4}, {1, 3}, {3, 8}, {2, 2}};
        std::mt19937 rng(5);
        std::size_t compared = 0, hits = 0;
        bool same = true;
        for (const auto& range : ranges) {
            MtpNgramDraftConfig c; c.min_suffix = range[0]; c.max_suffix = range[1];
            for (int trial = 0; trial < 300 && same; ++trial) {
                const auto alphabet = static_cast<std::uint32_t>(2 + rng() % 5);
                V context(rng() % 200);
                for (auto& t : context) t = static_cast<std::uint32_t>(rng() % alphabet);
                MtpNgramDraft d(c);
                d.reset(context);
                for (int q = 0; q < 6 && same; ++q) {
                    V extra(rng() % 5);
                    for (auto& t : extra) t = static_cast<std::uint32_t>(rng() % alphabet);
                    const std::size_t length = 1 + rng() % 8;
                    std::uint32_t suffix = 99, support = 99;
                    const auto out = d.lookup(extra, length, suffix, support);
                    const auto r = ref_lookup(context, extra, length, c.min_suffix, c.max_suffix);
                    ++compared; hits += r.out.empty() ? 0U : 1U;
                    same = out == r.out && suffix == r.suffix && support == r.support;
                }
            }
        }
        check(same, "single-key index lookup equals the per-length index");
        check(hits > compared / 4, "the equivalence sample exercises matches");
    }
    {
        MtpNgramDraftConfig c;
        c.prior=0.8;
        MtpNgramDraft d(c);
        d.reset(V{1,2,3,7,8,1,2});
        std::vector<double> acceptance;
        check(d.begin_cycle(3U,{},0U,2U,acceptance).empty(),"greedy extension still needs a confident prefix");
        const auto tokens=d.begin_cycle(3U,{},0U,2U,acceptance,true);
        check(tokens==V{7,8} && acceptance.size()==2U,"sampled lookup can start from committed history alone");
        d.used(tokens.size());
        d.finish_cycle(V{7,8,4});
        check(d.stats().accepted_rows==2U,"history-only proposal learns from the accepted prefix");
    }
    {
        // Focused single-pass vs legacy 2-pass equivalence cases (S4).
        // 1. Empty / short / no-match / zero-length cases.
        check_equiv_two_pass(V{}, V{}, 4, 2, 4, "empty context and empty extra");
        check_equiv_two_pass(V{}, V{1}, 4, 2, 4, "empty context, total < min_suffix");
        check_equiv_two_pass(V{}, V{1, 2, 3}, 4, 2, 4, "empty context with extra");
        check_equiv_two_pass(V{1}, V{}, 4, 2, 4, "context shorter than min_suffix");
        check_equiv_two_pass(V{1, 2}, V{}, 4, 2, 4, "single occurrence equals suffix itself");
        check_equiv_two_pass(V{1, 2, 3, 4}, V{5, 6}, 4, 2, 4, "no matching key");
        check_equiv_two_pass(V{1, 2, 3, 1, 2}, V{}, 0, 2, 4, "match with length == 0 preserves suffix/support");

        // 2. Single match (committed-only and crossing into extra).
        check_equiv_two_pass(V{10, 20, 30, 40, 10, 20}, V{}, 3, 2, 4, "single match committed-only");
        check_equiv_two_pass(V{10, 20, 30}, V{10, 20}, 4, 2, 4, "single match continuation crosses into extra");
        check_equiv_two_pass(V{1, 2, 3, 4, 5, 6, 7, 8, 99, 1, 2, 3, 4, 5, 6, 7, 8}, V{}, 3, 8, 8,
            "single match at max stack-bounded key size 8");

        // 3. Ties (same best suffix length, agreeing and disagreeing continuations).
        check_equiv_two_pass(V{1, 2, 7, 9, 1, 2, 8, 9, 1, 2, 7, 5, 1, 2}, V{}, 3, 2, 4,
            "ties: interleaved agreeing (7) and disagreeing (8) continuations pick most recent and count agreeing");
        check_equiv_two_pass(V{1, 2, 7, 9, 1, 2, 7, 5, 1, 2, 8, 6, 1, 2}, V{}, 3, 2, 4,
            "ties: most recent disagrees with older majority (support == 1)");
        check_equiv_two_pass(V{1, 2, 7, 1, 2, 7, 1, 2, 7, 1, 2}, V{}, 4, 2, 2,
            "ties: all equal-length occurrences agree (support == 3)");

        // 4. Longer match replaces shorter (resets n, chosen, first, count).
        // Visit order (most recent first):
        //   end=18: [2,3] -> 40 (len 2, count=1)
        //   end=14: [2,3] -> 40 (len 2, count=2)
        //   end=10: [9,1,2,3] -> 55 (len 4 > 2 => resets! chosen=10, first=55, count=1)
        //   end=6:  [1,2,3] -> 55 (len 3 < 4 => ignored!)
        //   end=3:  [9,1,2,3] -> 55 (len 4 == 4, next=55 => count=2)
        check_equiv_two_pass(
            V{9, 1, 2, 3, 55, 1, 2, 3, 55, 9, 1, 2, 3, 55, 8, 2, 3, 40, 7, 2, 3, 40, 9, 1, 2, 3},
            V{}, 3, 2, 4, "longer older match resets shorter recent matches and counts older equal-best match");
        // Multi-step escalation: len 2 (count=2) -> len 3 (count=2) -> len 4 (disagree then agree -> count=2).
        check_equiv_two_pass(
            V{5, 6, 7, 8, 91, 5, 6, 7, 8, 92, 5, 6, 7, 8, 91, 0, 6, 7, 8, 70, 0, 6, 7, 8, 70, 0, 7, 8, 60, 0, 7, 8, 60,
              5, 6, 7, 8},
            V{}, 4, 2, 4, "multi-step escalation 2 -> 3 -> 4 resets cleanly at each strict increase");
        // Longer match seen first, followed by shorter matches with same or different next token.
        check_equiv_two_pass(
            V{0, 2, 3, 99, 0, 2, 3, 88, 1, 2, 3, 99, 1, 2, 3},
            V{}, 3, 2, 4, "longer recent match ignores older shorter matches");

        // 5. Repetitive prompts.
        V all_same(256, 7U);
        check_equiv_two_pass(all_same, V{}, 6, 2, 4, "repetitive prompt: 256 identical tokens, empty extra");
        check_equiv_two_pass(all_same, V{7, 7}, 6, 1, 8, "repetitive prompt: 256 identical tokens, min=1 max=8");
        check_equiv_two_pass(all_same, V{7, 7, 7}, 6, 4, 8, "repetitive prompt: 256 identical tokens, min=4 max=8");
        V periodic;
        periodic.reserve(310);
        for (int i = 0; i < 100; ++i) { periodic.push_back(1); periodic.push_back(2); periodic.push_back(3); }
        periodic.insert(periodic.end(), {1, 2, 4, 1, 2, 3});
        check_equiv_two_pass(periodic, V{}, 7, 2, 4, "repetitive prompt: periodic pattern with perturbed tail");
        check_equiv_two_pass(periodic, V{1, 2}, 7, 3, 8, "repetitive prompt: periodic pattern min=3 max=8");
        check_equiv_two_pass(periodic, V{1, 2, 3}, 7, 1, 6, "repetitive prompt: periodic pattern min=1 max=6");

        // 6. Fuzz equivalence against legacy 2-pass across wide min/max configs including 8-token keys.
        const std::uint32_t ranges[][2] = {{1, 1}, {1, 8}, {2, 4}, {3, 6}, {4, 8}, {8, 8}};
        std::mt19937 rng(42);
        bool same_two_pass = true;
        for (const auto& range : ranges) {
            for (int trial = 0; trial < 150 && same_two_pass; ++trial) {
                const auto alphabet = static_cast<std::uint32_t>(1 + rng() % 4);
                V context(rng() % 120);
                for (auto& t : context) t = static_cast<std::uint32_t>(rng() % alphabet);
                MtpNgramDraftConfig cfg;
                cfg.min_suffix = range[0];
                cfg.max_suffix = range[1];
                MtpNgramDraft d(cfg);
                d.reset(context);
                for (int q = 0; q < 4 && same_two_pass; ++q) {
                    V extra(rng() % 6);
                    for (auto& t : extra) t = static_cast<std::uint32_t>(rng() % alphabet);
                    const std::size_t len = rng() % 9;
                    std::uint32_t suffix = 999, support = 999;
                    const auto out = d.lookup(extra, len, suffix, support);
                    const auto old2 = legacy_two_pass_lookup(context, extra, len, cfg.min_suffix, cfg.max_suffix);
                    same_two_pass = (out == old2.out && suffix == old2.suffix && support == old2.support);
                }
            }
        }
        check(same_two_pass, "single-pass lookup equals legacy 2-pass across randomized configs including len=0 and key=8");
    }
    std::printf("mtp n-gram draft tests: failures=%d\n", failures);
    return failures ? 1 : 0;
}
