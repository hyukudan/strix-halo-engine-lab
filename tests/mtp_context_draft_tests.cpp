#include "strix/spec/lookup/mtp_context_draft.hpp"
#include "strix/spec/mtp/mtp_window_controller.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"
#include "wide_copy_host.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <limits>
#include <stdexcept>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>
// Counts every allocation of this test program (the replaceable global operator new): the hot-path check below reads
// the count around its cycles. Array and nothrow forms forward here by default.
// Kept out of line so the compiler pairs each new with its delete, not with the malloc/free inside them.
#if defined(_MSC_VER)
#define STRIX_TEST_NOINLINE __declspec(noinline)
#else
#define STRIX_TEST_NOINLINE __attribute__((noinline))
#endif
namespace {
std::atomic<std::uint64_t> g_allocations{0};
}
STRIX_TEST_NOINLINE void* operator new(std::size_t bytes) {
    g_allocations.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}
STRIX_TEST_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
STRIX_TEST_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }
namespace {
std::uint64_t allocations() noexcept { return g_allocations.load(std::memory_order_relaxed); }
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) { ++failures; std::fprintf(stderr, "FAIL: %s\n", what.c_str()); }
}
using V = std::vector<std::uint32_t>;
using strix::MtpContextDraft;
using strix::MtpContextDraftConfig;
V bytes(const std::string& s) { V out; for (const char c : s) out.push_back(static_cast<unsigned char>(c)); return out; }
// Reference of MtpContextDraft::lookup with one index per suffix length (the incumbent's semantics, brute force):
// the longest n in [min,max] with an exact earlier occurrence followed by a committed token, its majority vote.
struct RefLookup { V out; std::uint32_t suffix = 0, support = 0, occurrences = 0; };
RefLookup ref_lookup(const V& context, const V& extra, std::size_t length, std::uint32_t min_n, std::uint32_t max_n) {
    RefLookup r;
    if (!length) return r;
    const auto total = context.size() + extra.size();
    const auto at = [&](std::size_t i) { return i < context.size() ? context[i] : extra[i - context.size()]; };
    for (std::uint32_t n = max_n; n >= min_n; --n) {
        if (total < n) continue;
        std::vector<std::size_t> positions;
        for (std::size_t end = n - 1; end + 1 < context.size(); ++end) {
            bool same = true;
            for (std::uint32_t k = 0; k < n && same; ++k) same = context[end + 1 - n + k] == at(total - n + k);
            if (same) positions.push_back(end + 1);
        }
        if (positions.empty()) continue;
        r.occurrences = static_cast<std::uint32_t>(positions.size());
        while (!positions.empty() && r.out.size() < length) {
            struct Vote { std::size_t count = 0, latest = 0; };
            std::unordered_map<std::uint32_t, Vote> votes;
            for (const auto pos : positions) { auto& v = votes[context[pos]]; ++v.count; v.latest = std::max(v.latest, pos); }
            std::uint32_t winner = 0; Vote best;
            for (const auto& [token, v] : votes)
                if (v.count > best.count || (v.count == best.count && (v.latest > best.latest ||
                    (v.latest == best.latest && token < winner)))) { winner = token; best = v; }
            if (r.out.empty()) r.support = static_cast<std::uint32_t>(best.count);
            r.out.push_back(winner);
            positions.erase(std::remove_if(positions.begin(), positions.end(), [&](std::size_t pos) {
                return context[pos] != winner || pos + 1 >= context.size();
            }), positions.end());
            for (auto& pos : positions) ++pos;
        }
        r.suffix = n;
        return r;
    }
    return r;
}
// Prompt-like token stream: skewed vocabulary with copied spans (code / document edits).
V prompt_like(std::size_t n, std::uint32_t seed) {
    std::mt19937 rng(seed);
    V out; out.reserve(n);
    while (out.size() < n) {
        if (out.size() > 64 && rng() % 4 == 0) {
            const std::size_t len = 8 + rng() % 40, from = rng() % (out.size() - 8);
            for (std::size_t i = 0; i < len && from + i < out.size() && out.size() < n; ++i) out.push_back(out[from + i]);
        } else {
            const auto r = rng() % 1000;
            out.push_back(r < 600 ? static_cast<std::uint32_t>(rng() % 64) : static_cast<std::uint32_t>(rng() % 32000));
        }
    }
    return out;
}
}
static void wide_transactions() {
    using strix::spec::commit_wide_prefix;
    using strix::spec::WideCommit;
    for (const unsigned width : {8U, 16U, 32U}) {
        V inputs(width);
        for (unsigned r = 0; r < width; ++r) inputs[r] = r + 10U;
        for (unsigned keep = 0; keep <= width; ++keep) {
            V target;
            for (unsigned row = 0; row < keep; ++row)
                target.push_back(row + 1U == keep ? 999U : inputs[row + 1U]);
            const V base{1, 2, 3};
            V state = base;
            state.insert(state.end(), inputs.begin(), inputs.end());
            unsigned restores = 0;
            const auto rollback = [&] { state = base; ++restores; };
            const auto replay = [&](std::size_t row, unsigned token, unsigned expected) {
                check(state.size() == base.size() + row && target.at(row) == expected, "wide replay order");
                state.push_back(token);
                return true;
            };
            const auto result = commit_wide_prefix(inputs, target, width, {}, true, rollback, replay);
            V reference = base;
            reference.insert(reference.end(), inputs.begin(), inputs.begin() + keep);
            check(state == reference && restores == (keep < width ? 1U : 0U), "only verified teacher inputs survive");
            check(result == (keep == width ? WideCommit::full : keep ? WideCommit::prefix : WideCommit::restored),
                  "wide disposition at every rejection position");
            if (!keep || keep == width) continue;
            const V stops{999U};
            check(commit_wide_prefix(inputs, target, width, stops, true, rollback, replay) == WideCommit::prefix &&
                  state == reference, "EOS corrects without being consumed");
            target.back() = inputs[keep];
            check(commit_wide_prefix(inputs, target, keep, {}, true, rollback, replay) == WideCommit::prefix &&
                  state == reference, "matching final budget selection remains pending");
            check(commit_wide_prefix(inputs, target, width, {}, false, rollback, replay) == WideCommit::restored &&
                  state == base, "disabled prefix admission restores checkpoint");
            const auto reject = [&](std::size_t row, unsigned token, unsigned expected) {
                return replay(row, token, expected) && row + 1U < keep;
            };
            check(commit_wide_prefix(inputs, target, keep, {}, true, rollback, reject) == WideCommit::restored &&
                  state == base, "replay disagreement restores every mutated row");
            bool failed = false;
            try {
                (void)commit_wide_prefix(inputs, target, keep, {}, true, rollback,
                    [&](std::size_t, unsigned token, unsigned) -> bool {
                        state.push_back(token);
                        throw std::runtime_error("injected replay failure");
                    });
            } catch (const std::runtime_error&) { failed = true; }
            check(failed && state == base, "exception before publication restores checkpoint");
            target.push_back(999U);
            check(commit_wide_prefix(inputs, target, keep, {}, true, rollback, replay) == WideCommit::restored &&
                  state == base, "over-budget transaction refused");
        }
    }
}

int main() {
    wide_transactions();
    strix::spec::test::wide_handoff();
    {
        MtpContextDraft d;
        d.reset(V{1,1});
        std::vector<double> acceptance;
        auto proposal=d.begin_lookup_first(1,7,acceptance);
        check(proposal==V{1} && acceptance.size()==1,"lookup-first returns a short prefix with room for MTP");
        proposal.push_back(4);
        proposal.push_back(9);
        const V truth{1,4,5};
        const auto accepted=strix::spec::greedy_matching_prefix(proposal,truth);
        check(accepted==2U,"the exact verifier rejects a model continuation after a matching copy");
        d.finish_cycle(truth,proposal.size(),accepted);
        check(d.stats().accepted_rows==1U && d.stats().copy_first_cycles==0,
            "the MTP suffix does not count towards context acceptance");
        check(d.begin_lookup_first(5,7,acceptance).empty() && acceptance.empty(),
            "a context miss leaves the full depth to MTP");

        d.reset(V{1,2,3,4,1});
        check(d.begin_lookup_first(2,2,acceptance)==V({3,4}) && d.stats().copy_first_cycles==1,
            "a full lookup avoids the MTP predictor");
        d.finish_cycle(V{7},2U,0U);
        check(d.stats().accepted_rows==0U && d.stats().extension_rows==2U,
            "the target may reject the very first candidate of a full lookup");
    }
    {
        MtpContextDraftConfig config;
        config.prior = 0.95;
        MtpContextDraft d(config);
        std::vector<double> acceptance;
        d.reset(V{1,1});
        check(d.begin_cohort_lookup_first(1,2,acceptance,0.9).empty() && acceptance.empty(),
            "a short cohort lookup leaves all predictor rows available");
        d.finish_cycle(V{7},2U,1U);
        check(d.stats().copy_first_cycles==0U && d.stats().selected_rows==0U && d.stats().accepted_rows==0U,
            "a discarded short lookup cannot claim a predictor acceptance");
        d.reset(V{1,2,3,4,1});
        const auto full=d.begin_cohort_lookup_first(2,2,acceptance,0.9);
        check(full==V({3,4}) && acceptance.size()==2U && d.stats().copy_first_cycles==1U,
            "a gated full cohort lookup covers the predictor budget");
        const V truth{3,8};
        const auto accepted=strix::spec::greedy_matching_prefix(full,truth);
        d.finish_cycle(truth,full.size(),accepted);
        check(accepted==1U && d.stats().accepted_rows==1U,
            "only the target-verified prefix contributes to lookup acceptance");
        d.reset(V{1,2,3,4,1});
        check(d.begin_cohort_lookup_first(2,2,acceptance,1.0).empty() && acceptance.empty(),
            "a full but insufficiently confident cohort lookup leaves all predictor rows available");
    }
    {
        MtpContextDraftConfig c; c.max_suffix = 2;
        MtpContextDraft d(c);
        // The most recent occurrence disagrees with two older ones; vote must win.
        d.reset(V{5,6,1,8,5,6,1,9,5,6,7,0,5,6});
        std::uint32_t suffix = 0, support = 0;
        auto out = d.lookup({}, 2, suffix, support);
        check(out == V{1,9} && suffix == 2 && support == 2, "majority continuation beats recent minority; ties use recency");
        check(d.lookup(V{42,43}, 3, suffix, support).empty() && suffix == 0 && support == 0, "missing key resets metadata");
        check(d.lookup({}, 0, suffix, support).empty(), "zero length produces no rows");
        // Speculative extras can form a key, but never supply historical continuation tokens.
        d.reset(V{1,2});
        check(d.lookup(V{1,2}, 3, suffix, support).empty(), "end-of-context cannot invent continuation from extra drafts");
    }
    {
        MtpContextDraft d;
        V text; for (std::uint32_t t = 10; t < 40; ++t) text.push_back(t);
        V prompt = text; prompt.push_back(99); d.reset(prompt);
        std::vector<double> acc;
        auto ext = d.begin_cycle(10, V{11,777}, 1, 7, acc, 0.7F);
        check(ext == V({12,13,14,15,16,17}) && acc.size() == ext.size(), "cold request immediately proposes beyond confident prefix");
        // R4 carries three candidate inputs: one MTP and two copy. The third copy match is a bonus,
        // not an accepted input. Remaining selected rows did not reach this owner.
        d.finish_cycle(V{11,12,13,14}, 3, 3);
        check(d.stats().selected_rows == 6 && d.stats().extension_rows == 2 && d.stats().accepted_rows == 2,
            "delivery follows actual owner, excludes serial bonus and undelivered rows");
        check(d.stats().scored_cycles == 1 && d.stats().shadow_right_rows == 3,
            "counter patch retains scored primary shadows independently of delivery");
        auto full = d.begin_cycle(14, V{15,16}, 2, 7, acc, 0.7F);
        check(!full.empty() && full.front() == 17, "complete MTP chain can be extended within bounded capacity");
    }
    {
        MtpContextDraft d; d.reset(V{1,2,3,4,5,6,99,1});
        std::vector<double> acc;
        auto ext = d.begin_cycle(2, V{777}, 0, 7, acc, 0.7F);
        check(!ext.empty() && ext.front() == 3 && d.kept_drafts() == 0, "zero confident drafts still propose from pending");
        d.finish_cycle(V{777}, 1, 0);
        check(d.stats().extension_rows == 1 && d.stats().accepted_rows == 0, "rejected copy input counted as delivered, never accepted");
        check(d.acceptance(2, true, 0) < 0.7, "a cold miss immediately lowers posterior below gate (single occurrence = unanimous)");
    }
    {
        V prompt;
        for (std::uint32_t token = 1U; token <= 50U; ++token) prompt.push_back(token);
        prompt.push_back(1U);
        for (const std::uint32_t cap : {7U, 15U, 31U}) {
            MtpContextDraftConfig config;
            config.max_rows = cap;
            MtpContextDraft d(config);
            d.reset(prompt);
            std::vector<double> acceptance;
            const auto draft = d.begin_cycle(2U, {}, 0U, 32U, acceptance);
            check(draft == V(prompt.begin() + 2, prompt.begin() + 2 + cap) && acceptance.size() == cap,
                  "context copy honors 8, 16 and 32 row verify budgets");
        }
    }
    {
        MtpContextDraft d; d.reset(V{1,2,3,4,5,6,99,1});
        std::vector<double> acc;
        d.begin_cycle(2, V{3}, 1, 7, acc, 0.7F);
        // Bad MTP prefix: primary cannot be scored, pending-only lookup must still learn.
        d.finish_cycle(V{88}, 1, 0);
        check(d.stats().scored_cycles == 0 && d.stats().learning_rows == 1,
            "pending-only shadow learns when confident MTP prefix is rejected");
    }
    {
        MtpContextDraftConfig c; c.copy_edit = true; c.copy_anchor = 4;
        MtpContextDraft d(c); d.reset(V{1,2,3,4,5,6,7,8,9,99,1,2,3});
        std::vector<double> acc;
        auto ext = d.begin_cycle(4, V{700,701,702}, 3, 3, acc, 0.7F);
        check(ext == V({5,6,7}) && d.kept_drafts() == 0, "copy/edit can replace a full confident chain using a long span");
        check(d.stats().replaced_cycles == 1, "replacing a confident prefix is counted");
        {
            // The confident distillation chain is kept when it is expected to deliver more rows than the span
            // (cold span: 0.75 + 0.5625 + 0.42 < 0.99 + 0.98 + 0.97).
            MtpContextDraft k(c); k.reset(V{1,2,3,4,5,6,7,8,9,99,1,2,3});
            std::vector<double> kept;
            check(k.begin_cycle(4, V{700,701,702}, 3, 3, kept, 0.7F, 2.94).empty() && k.kept_drafts() == 3 &&
                k.stats().replaced_cycles == 0, "a more confident MTP chain wins over a cold context span");
            k.reset(V{1,2,3,4,5,6,7,8,9,99,1,2,3});
            check(k.begin_cycle(4, V{700,701,702}, 3, 3, kept, 0.7F, 0.9) == V({5,6,7}) && k.kept_drafts() == 0,
                "a weak MTP chain is replaced by the context span");
        }
        strix::MtpMinPWindowController controller({2,4,8}, 0.7F,
            strix::MtpWindowCostEstimate::Model::robust, 0, true);
        controller.set_external_rows(0, acc);
        std::vector<float> probabilities; for (const auto p : acc) probabilities.push_back(static_cast<float>(p));
        const std::vector<std::uint8_t> fits{1,1,1};
        const auto owner = controller.choose(probabilities, probabilities.size(), fits);
        check(owner == 1, "cold copy probabilities open the actual min-p R4 owner");
        d.finish_cycle(V{5,6,7,8}, 3, 3);
        check(d.stats().extension_rows == 3 && d.stats().accepted_rows == 3, "full replacement accounts accepted copy inputs");
        d.reset(V{1,2,3,4,5,6,99,1});
        check(d.begin_cycle(2, V{}, 0, 7, acc, 0.9).empty() && acc.empty(), "gate respects stricter window min-p without inflating estimates");
        d.finish_cycle(V{3});
        check(d.stats().extension_rows == 0 && d.stats().scored_cycles == 1, "gate-closed shadows do not claim delivery");
    }
    {
        MtpContextDraftConfig c; c.copy_edit = true; c.copy_anchor = 4;
        MtpContextDraft d(c); d.reset(V{1,2,3,4,5,6,7,8,9,10,11,99,1,2,3});
        std::vector<double> acc;
        const auto ext = d.begin_copy_cycle(4, 7, acc, 0.7F);
        check(ext == V({5,6,7,8,9,10,11}) && d.stats().copy_first_cycles == 1,
            "long copy anchor can supply the complete chain before MTP drafting");
        {
            MtpContextDraft k(c); k.reset(V{1,2,3,4,5,6,7,8,9,10,11,99,1,2,3});
            std::vector<double> kept;
            check(k.begin_copy_cycle(4, 7, kept, 0.7F, 5.0).empty() && kept.empty() && k.stats().cycles == 0 &&
                k.stats().copy_first_declined == 1, "copy-first falls back to MTP when MTP cycles accept more rows");
            check(k.begin_cycle(4, V{}, 0, 7, kept, 0.7F) == V({5,6,7,8,9,10,11}),
                "a declined copy-first probe leaves the ordinary proposal intact");
            MtpContextDraft w(c); w.reset(V{1,2,3,4,5,6,7,8,9,10,11,99,1,2,3});
            check(w.begin_copy_cycle(4, 7, kept, 0.7F, 1.0).size() == 7, "copy-first wins over weak MTP cycles");
        }
        d.finish_cycle(V{5,6,7,8}, 3, 3);
        check(d.stats().extension_rows == 3 && d.stats().accepted_rows == 3,
            "copy-first still waits for actual verifier delivery and acceptance");
        d.reset(V{1,2,3,4,5,6,99,1});
        check(d.begin_copy_cycle(2, 7, acc, 0.7F).empty() && d.stats().cycles == 0,
            "short anchor does not skip MTP or count a selected proposal");
        const auto fallback = d.begin_cycle(2, {}, 0, 7, acc, 0.7F);
        check(!fallback.empty() && fallback.front() == 3 && d.stats().copy_first_cycles == 0,
            "unsuccessful copy-first probe does not duplicate pending in fallback");
    }
    {
        MtpContextDraft d; d.reset(V{1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,99});
        std::uint32_t suffix = 0, support = 0;
        auto out = d.lookup(V{1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16}, 1, suffix, support);
        check(out == V{17} && suffix == 16, "long exact suffix extends beyond four tokens");
        d.reset({}); std::vector<double> acc;
        check(d.begin_cycle(42, {}, 0, 0, acc).empty(), "zero capacity is safe");
        d.finish_cycle(V{43});
        check(d.stats().cycles == 0 && d.stats().extension_rows == 0, "reset clears request learning and counters");
    }
    {
        // All rejection depths and candidate capacities: deterministic target simulation checks that
        // speculative candidates only change batching, never the target sequence or accepted count.
        for (std::size_t room = 1; room <= 7; ++room) for (std::size_t reject = 0; reject <= room; ++reject) {
            MtpContextDraftConfig c; c.copy_edit = true; c.copy_anchor = 4; MtpContextDraft d(c);
            V prompt{10,11,12,13,14,15,16,17,18,19,99,10,11,12}; d.reset(prompt);
            std::vector<double> acc; const auto ext = d.begin_cycle(13, {}, 0, room, acc, 0.7F);
            check(ext.size() == room, "proposal obeys each capacity");
            V target(ext.begin(), ext.end()); target.push_back(20);
            if (reject < room) target[reject] = 800;
            V emitted; std::size_t accepted = 0;
            for (std::size_t row = 0; row <= room; ++row) {
                emitted.push_back(target[row]);
                if (row == room || ext[row] != target[row]) break;
                ++accepted;
            }
            check(std::equal(emitted.begin(), emitted.end(), target.begin()) && accepted == reject,
                "simulated exact verifier commits only target prefix at every rejection depth");
            d.finish_cycle(emitted, room, accepted);
            check(d.stats().extension_rows == room && d.stats().accepted_rows == reject, "actual delivery and rejection depth agree");
        }
    }
    {
        // Own EN/ES edit fixtures, encoded as byte token IDs. Copy resumes after a one-token edit.
        for (const auto& text : {std::string("tool output: alpha beta gamma delta. quote the exact result."),
                                 std::string("salida de herramienta: alfa beta gamma delta. cita el resultado exacto.")}) {
            const auto source = bytes(text);
            MtpContextDraftConfig c; c.copy_edit = true; c.copy_anchor = 4; MtpContextDraft d(c);
            V prompt = source; prompt.push_back(999); prompt.insert(prompt.end(), source.begin(), source.begin()+3);
            d.reset(prompt); std::vector<double> acc;
            const auto ext = d.begin_cycle(source[3], V{888,889}, 0, 7, acc, 0.7F);
            check(ext.size() == 7 && std::equal(ext.begin(), ext.end(), source.begin()+4), "EN/ES prompt span supplies real copy inputs");
            V emitted(ext); emitted.push_back(source[11]); d.finish_cycle(emitted, 7, 7);
            check(d.stats().accepted_rows == 7, "EN/ES accepted inputs are counted");
            // A target edit, then a fresh four-token anchor in the source.
            d.finish_cycle(V{777,source[20],source[21],source[22],source[23]});
            const auto resumed = d.begin_cycle(source[23], V{888}, 0, 7, acc, 0.7F);
            check(!resumed.empty() && resumed.front() == source[24], "copy resumes after a target edit at a new exact anchor");
        }
    }
    {
        for (const auto bad : {std::numeric_limits<double>::quiet_NaN(), -0.1, 1.1}) {
            MtpContextDraftConfig c; c.floor = bad; bool threw = false;
            try { MtpContextDraft d(c); } catch (const std::invalid_argument&) { threw = true; }
            check(threw, "invalid gate rejected");
        }
    }
    {
        // Wide copy verify: exactly `rows` tokens from a long unanimous anchor whose acceptance cells are confident.
        V text; for (std::uint32_t t = 100; t < 140; ++t) text.push_back(t);
        V prompt = text; prompt.push_back(999); prompt.insert(prompt.end(), text.begin(), text.begin() + 8);
        const V expected(text.begin() + 9, text.end()); // 109..139: 31 tokens after the pending 108
        MtpContextDraftConfig cold; cold.copy_edit = true;
        MtpContextDraft d(cold); d.reset(prompt);
        check(d.propose_wide(108, 31).empty(), "cold acceptance cells (prior 0.75) do not open a wide cycle");
        MtpContextDraftConfig c = cold; c.prior = 0.95;
        MtpContextDraft w(c); w.reset(prompt);
        const auto wide = w.propose_wide(108, 31);
        check(wide == expected, "a long unanimous anchor with confident cells proposes exactly the 31 copied rows");
        V emitted = wide; emitted.push_back(999);
        w.finish_cycle(emitted, 31, 31);
        check(w.stats().wide_cycles == 1 && w.stats().wide_rows_accepted == 31 && w.stats().wide_abandoned == 0,
            "a fully accepted wide cycle is counted");
        check(w.stats().extension_rows == 0 && w.stats().accepted_rows == 0 && w.stats().selected_rows == 0,
            "wide rows stay out of the window delivery counters");
        check(w.acceptance(9, true, 3) > 0.95 && w.stats().scored_cycles == 1, "a wide cycle learns through finish_cycle");
        MtpContextDraft r(c); r.reset(prompt);
        const auto rejected = r.propose_wide(108, 31);
        check(rejected == expected, "the same proposal on a fresh request");
        V truth(rejected.begin(), rejected.begin() + 10); truth.push_back(800);
        const auto before = r.acceptance(9, true, 3);
        r.abandon_wide(truth);
        check(r.stats().wide_cycles == 0 && r.stats().wide_rows_accepted == 0 && r.stats().wide_abandoned == 1,
            "an abandoned wide proposal is counted apart from committed wide cycles");
        check(r.acceptance(9, true, 3) < before && r.acceptance(9, true, 3) < w.acceptance(9, true, 3),
            "an abandoned proposal is scored as a shadow: its rejected row lowers the learned acceptance");
        check(r.stats().scored_cycles == 0 && r.stats().learning_rows == 11, "abandon learns rows 0..10 without a scored cycle");
        r.abandon_wide(truth);
        check(r.stats().wide_abandoned == 1, "abandon without an open wide proposal does nothing");
        // Nothing was committed, but row 10's context token (119) is now an edited token: a span containing it is not
        // proposed again, and copy proposals stop before it.
        check(r.propose_wide(108, 31, 0.0).empty() && r.stats().wide_blocked == 1,
            "a wide span containing a token the output edited is refused");
        std::vector<double> cut_acc;
        const auto cut = r.begin_cycle(108, V{}, 0, 7, cut_acc, 0.0);
        check(cut == V({109,110,111,112,113,114,115}) && r.stats().edit_cuts == 0, "rows before the edited token are still proposed");
        r.finish_cycle(V{109}, 1, 1);
        MtpContextDraft e(c); e.reset(prompt);
        (void)e.propose_wide(108, 31); e.abandon_wide(truth);
        for (std::uint32_t t = 109; t < 116; ++t) { std::vector<double> acc2; (void)e.begin_cycle(t - 1, V{}, 0, 7, acc2, 0.0); e.finish_cycle(V{t}, 0, 0); }
        std::vector<double> acc3;
        const auto stop = e.begin_cycle(115, V{}, 0, 7, acc3, 0.0);
        check(stop == V({116,117,118}) && e.stats().edit_cuts >= 1, "a copy proposal stops before the edited token");
        {   // mtp_context_observe_config: the observe-only drafter indexed by the copy anchor makes the same wide proposals
            // and learns the same long-anchor cells as the min_suffix index (random small-alphabet contexts with repeated
            // spans, outputs copying spans with edits: long bigram chains).
            std::mt19937 obs_rng(7);
            const auto pick = [&](std::uint32_t n) { return static_cast<std::uint32_t>(obs_rng() % n); };
            const auto it = [](const V& v, std::size_t i) { return v.begin() + static_cast<std::ptrdiff_t>(i); };
            MtpContextDraftConfig obs_base; obs_base.copy_edit = true; obs_base.wide_anchor = 16; obs_base.prior = 0.95;
            const auto obs_cfg = mtp_context_observe_config(obs_base);
            auto chained = obs_base; chained.chain_fresh = 12;
            check(obs_cfg.min_suffix == obs_base.copy_anchor && mtp_context_observe_config(chained).min_suffix == obs_base.min_suffix,
                "observe config: indexed by the copy anchor, chain copy keeps its keys");
            std::size_t proposals = 0, compared = 0;
            for (int trial = 0; trial < 30; ++trial) {
                V src; for (int i = 0; i < 400; ++i) src.push_back(pick(5) + 1);
                for (int k = 0; k < 3; ++k) { const auto from = pick(300); const V span(it(src, from), it(src, from + 60)); src.insert(src.end(), span.begin(), span.end()); }
                V out;
                while (out.size() < 400) {
                    const auto from = pick(static_cast<std::uint32_t>(src.size() - 80));
                    for (std::uint32_t j = 0; j < 80; ++j) out.push_back(pick(25) == 0 ? 6 + pick(3) : src[from + j]);
                }
                MtpContextDraft oa(obs_base), ob(obs_cfg); oa.reset(src); ob.reset(src);
                std::size_t at = 0;
                while (at + 40 < out.size()) {
                    const auto pa = oa.propose_wide(out[at], 31, 0.0), pb = ob.propose_wide(out[at], 31, 0.0);
                    ++compared;
                    check(pa == pb, "observe config: same wide proposal");
                    if (!pa.empty()) {
                        ++proposals;
                        std::size_t same = 0; while (same < pa.size() && pa[same] == out[at + 1 + same]) ++same;
                        if (same == pa.size()) {
                            const V em(it(out, at + 1), it(out, at + 33)); oa.finish_cycle(em, 31, 31); ob.finish_cycle(em, 31, 31);
                            at += 32; continue;
                        }
                        const V tr(it(out, at + 1), it(out, at + 2 + same)); oa.abandon_wide(tr); ob.abandon_wide(tr);
                    }
                    std::vector<double> aa, ab;
                    (void)oa.begin_cycle(out[at], V{}, 0, 7, aa, 0.0); oa.discard_selection();
                    (void)ob.begin_cycle(out[at], V{}, 0, 7, ab, 0.0); ob.discard_selection();
                    const std::size_t step = 1U + pick(8);
                    const V em(it(out, at + 1), it(out, at + 1 + step));
                    oa.finish_cycle(em, 0, 0); ob.finish_cycle(em, 0, 0); at += step;
                    for (const std::size_t row : {std::size_t{0}, std::size_t{1}, std::size_t{3}})
                        check(oa.acceptance(16, true, row) == ob.acceptance(16, true, row), "observe config: same long-anchor cells");
                }
            }
            std::printf("observe config equivalence: %zu wide proposals in %zu comparisons\n", proposals, compared);
            check(proposals >= 10 && compared >= 1000, "observe config: the equivalence saw wide proposals");
        }
        MtpContextDraft s(c); s.reset(prompt);
        check(s.propose_wide(108, 60).empty(), "a context continuation shorter than the requested rows is refused");
        check(s.propose_wide(108, 0).empty(), "zero rows propose nothing");
        MtpContextDraft a(c);
        a.reset(V{1,2,3,4,5,6,7,8,50,77, 1,2,3,4,5,6,7,8,60,88, 1,2,3,4,5,6,7});
        check(a.propose_wide(8, 2).empty(), "an ambiguous anchor is refused");
        MtpContextDraft h(c);
        V brief{1,2,3,4}; for (std::uint32_t t = 200; t < 240; ++t) brief.push_back(t);
        brief.push_back(999); brief.insert(brief.end(), {1,2,3});
        h.reset(brief);
        check(h.propose_wide(4, 31).empty(), "an anchor below copy_anchor is refused");
        MtpContextDraftConfig ctx = c; ctx.copy_edit = false;
        MtpContextDraft x(ctx); x.reset(prompt);
        check(x.propose_wide(108, 31).empty(), "wide proposals are copy/edit only");
        MtpContextDraft o(c); o.reset(prompt);
        check(o.propose_wide(108, 31) == expected, "a proposal before an ordinary cycle");
        std::vector<double> acc;
        (void)o.begin_cycle(108, {}, 0, 7, acc, 0.7F);
        o.finish_cycle(V{109}, 1, 1);
        check(o.stats().wide_cycles == 0, "an ordinary cycle after an abandoned wide proposal is not a wide cycle");
        bool threw = false;
        try { (void)o.propose_wide(109, 31, 1.5); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "an invalid wide minimum acceptance is rejected");
        MtpContextDraftConfig strict = c; strict.prior = 0.85;
        MtpContextDraft t(strict); t.reset(prompt);
        check(t.propose_wide(108, 31).empty() && t.propose_wide(108, 31, 0.8) == expected,
            "the minimum acceptance gates every long-unanimous cell");
        MtpContextDraftConfig anchored = c; anchored.wide_anchor = 16;
        MtpContextDraft wa(anchored); wa.reset(prompt);
        check(wa.propose_wide(108, 31).empty(), "an anchor shorter than wide_anchor opens no wide cycle");
        MtpContextDraftConfig bad = c; bad.wide_anchor = 17; bool rejected_anchor = false;
        try { MtpContextDraft x2(bad); } catch (const std::invalid_argument&) { rejected_anchor = true; }
        check(rejected_anchor, "a wide anchor above max_suffix is rejected");
    }
    {
        // Chain copy: fresh copies need chain_fresh (12) matching tokens, a resumed copy chain_resume (5).
        MtpContextDraftConfig c; c.copy_edit = true; c.chain_fresh = 12; c.chain_resume = 5;
        V text; for (std::uint32_t t = 300; t < 360; ++t) text.push_back(t);
        // Prompt: the source, a separator, then the first 11 source tokens repeated (pending = text[11] is pushed).
        V prompt = text; prompt.push_back(999); prompt.insert(prompt.end(), text.begin(), text.begin() + 11);
        MtpContextDraft d(c); d.reset(prompt);
        std::vector<double> acc;
        check(d.chain_extend(text[11], {}, 7, acc) == V(text.begin() + 12, text.begin() + 19) && acc.size() == 7 && acc[0] > 0.8,
            "a 12-token match copies the continuation");
        MtpContextDraft s11(c); V short_prompt = text; short_prompt.push_back(999);
        short_prompt.insert(short_prompt.end(), text.begin(), text.begin() + 10); s11.reset(short_prompt);
        check(s11.chain_extend(text[10], {}, 7, acc).empty(), "an 11-token match is below the fresh threshold");
        // Kept drafts extend the match: 10 history tokens + pending + 1 kept draft = 12.
        check(s11.chain_extend(text[10], V{text[11]}, 6, acc) == V(text.begin() + 12, text.begin() + 18),
            "kept drafts are part of the matched suffix");
        // Full acceptance establishes the copy; chain_first continues it without a predictor forward.
        auto first = d.chain_extend(text[11], {}, 7, acc);
        V emitted(first); emitted.push_back(text[19]);
        d.finish_cycle(emitted, 7, 7);
        check(d.stats().chain_accepted_rows == 7, "accepted chain rows are counted");
        check(d.chain_first(text[19], 7, acc) == V(text.begin() + 20, text.begin() + 27) && d.stats().chain_first_cycles == 1,
            "an established copy continues copy-first");
        // An edit interrupts it: 5 matching tokens resume the same source.
        d.finish_cycle(V{800}, 7, 0);
        check(d.chain_first(800, 7, acc).empty(), "a rejected copy is not established");
        for (std::uint32_t t = 21; t < 25; ++t) d.finish_cycle(V{text[t]}, 0, 0);
        check(d.chain_extend(text[24], {}, 3, acc).empty(), "4 tokens after the edit do not resume");
        d.finish_cycle(V{text[25]}, 0, 0);
        check(d.chain_extend(text[25], {}, 3, acc) == V({text[26], text[27], text[28]}), "a resumed copy needs 5 tokens");
        // Self-repetition: a period-2 pattern copies past the end of history from its own rows.
        MtpContextDraftConfig r = c; r.chain_fresh = 4; r.chain_resume = 4;
        MtpContextDraft rep(r); rep.reset(V{7,8,7,8,7,8,7});
        check(rep.chain_extend(8, {}, 6, acc) == V({7,8,7,8,7,8}), "self-repetition continues through the copy's own rows");
        // A predictor-drafted cycle that copied (tail matches >= 12) establishes the copy for the next cycle.
        MtpContextDraft e(c); e.reset(prompt);
        std::vector<double> acc2;
        check(e.chain_first(text[11], 7, acc2).empty(), "nothing is established before a copy");
        V copied(text.begin() + 12, text.begin() + 20);
        e.finish_cycle(copied, 7, 7);
        // Established, but the prior (0.9) is below chain_first_accept: the predictor drafts once more, and the copy
        // it would have proposed is scored against what it emitted (8 of 8 right).
        check(e.stats().chain_established == 1 && e.chain_first(text[19], 7, acc2).empty(),
            "an established copy waits for its learned acceptance");
        e.finish_cycle(V(text.begin() + 20, text.begin() + 28), 7, 7);
        check(e.chain_first(text[27], 7, acc2) == V(text.begin() + 28, text.begin() + 35),
            "a drafted cycle that copied establishes copy-first");
        // Copy-first needs the learned chain acceptance: a request whose copies keep failing drafts with the predictor.
        MtpContextDraftConfig strict = c; strict.chain_first_accept = 0.95;
        MtpContextDraft f(strict); f.reset(prompt);
        auto p1 = f.chain_extend(text[11], {}, 7, acc2);
        f.finish_cycle(V{text[12], 801}, 7, 1);                      // 1 of 7 accepted: acceptance (0.9+1)/(1+2)
        for (std::uint32_t t2 = 0; t2 < 13; ++t2) f.finish_cycle(V{text[t2]}, 0, 0);
        check(f.chain_first(text[12], 7, acc2).empty(), "copy-first needs the learned chain acceptance");
        // With a wide anchor, a match that reaches it is left to the wide window.
        MtpContextDraftConfig wa2 = c; wa2.wide_anchor = 12;
        MtpContextDraft w2(wa2); w2.reset(prompt);
        (void)w2.chain_extend(text[11], {}, 7, acc2);
        w2.finish_cycle(V(text.begin() + 12, text.begin() + 20), 7, 7);
        check(w2.chain_first(text[19], 7, acc2).empty(), "copy-first leaves matches at the wide anchor to the wide window");
        MtpContextDraftConfig bad = c; bad.chain_fresh = 2; bool threw = false;
        try { MtpContextDraft x(bad); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "a chain threshold below the 3-token key is rejected");
        MtpContextDraftConfig off; off.copy_edit = true;
        MtpContextDraft o(off); o.reset(prompt);
        check(o.chain_extend(text[11], {}, 7, acc).empty() && !o.chain_enabled(), "chain copy is off by default");
    }
    {
        // Chain copy learns only from copy rows the exact verifier reached. Window: 2 kept predictor drafts, then
        // 5 copy rows. emitted[k] is the target's selection at candidate k.
        MtpContextDraftConfig c; c.copy_edit = true; c.chain_fresh = 12; c.chain_resume = 5;
        V text; for (std::uint32_t t = 300; t < 360; ++t) text.push_back(t);
        V prompt = text; prompt.push_back(999); prompt.insert(prompt.end(), text.begin(), text.begin() + 11);
        const V kept{text[12], text[13]};
        const V rows(text.begin() + 14, text.begin() + 19);
        const auto close_to = [](double a, double b) { return a > b - 1e-12 && a < b + 1e-12; };
        struct Case {
            const char* name;
            V emitted;
            std::size_t accepted;
            double right, tried;                 // added to the prior (0.9 / 1.0)
            std::uint64_t observed, accepted_rows;
        };
        V full = kept; full.insert(full.end(), rows.begin(), rows.end());
        const auto lead = [&](std::size_t n, const V& tail) {
            V out(full.begin(), full.begin() + static_cast<std::ptrdiff_t>(n));
            out.insert(out.end(), tail.begin(), tail.end());
            return out;
        };
        const Case cases[] = {
            // (a) a kept predictor draft is rejected: no copy row was compared.
            {"reject at kept draft 0", lead(0, V{777}), 0, 0.0, 0.0, 0, 0},
            {"reject at kept draft 1", lead(1, V{777}), 1, 0.0, 0.0, 0, 0},
            // (b) every kept draft accepted, the first copy row rejected: one wrong observation.
            {"reject at copy row 0", lead(2, V{777}), 2, 0.0, 1.0, 1, 0},
            // (c) partial and full copy acceptance.
            {"reject at copy row 3", lead(5, V{777}), 5, 3.0, 4.0, 4, 3},
            {"all copy rows accepted, bonus row", lead(7, V{text[19]}), 7, 5.0, 5.0, 5, 5},
            {"all copy rows accepted, no bonus row", lead(7, V{}), 7, 5.0, 5.0, 5, 5},
            // (d) a budget or EOS stop: the row after the last emitted token was never compared.
            {"stop after the kept drafts", lead(2, V{}), 2, 0.0, 0.0, 0, 0},
            {"stop inside the kept drafts", lead(1, V{}), 1, 0.0, 0.0, 0, 0},
            {"stop after 3 copy rows", lead(5, V{}), 5, 3.0, 3.0, 3, 3},
        };
        for (const auto& k : cases) {
            MtpContextDraft d(c); d.reset(prompt);
            std::vector<double> acc;
            check(close_to(d.chain_acceptance(), 0.9), std::string(k.name) + ": the prior is 0.9");
            const auto copy = d.chain_extend(text[11], kept, 5, acc);
            check(copy == rows && acc.size() == 5 && close_to(acc[0], 0.9),
                  std::string(k.name) + ": 5 copy rows after 2 kept drafts");
            d.finish_cycle(k.emitted, 7, k.accepted);
            check(close_to(d.chain_acceptance(), (0.9 + k.right) / (1.0 + k.tried)),
                  std::string(k.name) + ": learned chain acceptance");
            check(d.stats().chain_observed_rows == k.observed && d.stats().chain_accepted_rows == k.accepted_rows &&
                  d.stats().chain_rows == 5 && d.stats().chain_cycles == 1,
                  std::string(k.name) + ": observed and accepted copy rows");
        }
        // The audit case: a rejected kept draft must not take an established copy below the copy-first threshold.
        MtpContextDraft d(c); d.reset(prompt);
        std::vector<double> acc;
        (void)d.chain_extend(text[11], kept, 5, acc);
        d.finish_cycle(lead(0, V{777}), 7, 0);
        check(d.chain_acceptance() > 0.89, "an unreached copy keeps its confidence (0.9, not 0.45)");
        // Copy-first (no kept drafts): a rejection at row 0 is an observed wrong row.
        MtpContextDraft f(c); f.reset(prompt);
        auto first = f.chain_extend(text[11], {}, 7, acc);
        V all(first); all.push_back(text[19]);
        f.finish_cycle(all, 7, 7);                               // 7 of 7: (0.9 + 7) / (1 + 7)
        check(close_to(f.chain_acceptance(), 7.9 / 8.0), "a fully accepted copy-first window learns 7 right rows");
        check(f.chain_first(text[19], 7, acc).size() == 7, "the established copy continues copy-first");
        f.finish_cycle(V{800}, 7, 0);                            // rejected at copy row 0
        check(close_to(f.chain_acceptance(), 7.9 / 9.0) && f.stats().chain_observed_rows == 8,
              "a copy-first rejection at row 0 is one wrong observation");
    }
    std::printf("mtp n-gram/copy draft tests: failures=%d\n", failures);
    {
        // Records share long anchors but differ in their values: copy-first and replacement need a unanimous
        // anchor of copy_anchor tokens; an ambiguous anchor can only extend the MTP chain.
        MtpContextDraftConfig c; c.copy_edit = true;
        MtpContextDraft d(c);
        d.reset(V{1,2,3,4,5,6,7,8,50,77, 1,2,3,4,5,6,7,8,60,88, 1,2,3,4,5,6,7});
        std::vector<double> acc;
        check(d.begin_copy_cycle(8, 7, acc, 0.7F).empty(), "an ambiguous 8-token anchor does not skip the predictor");
        MtpContextDraft u(c);
        u.reset(V{1,2,3,4,5,6,7,8,50,9,10,11,12,13,14, 99, 1,2,3,4,5,6,7});
        check(u.begin_copy_cycle(8, 7, acc, 0.7F) == V({50,9,10,11,12,13,14}), "a unanimous 8-token anchor does");
        MtpContextDraft s4(c);
        s4.reset(V{1,2,3,4,50,9,10,11,12,13,14, 99, 1,2,3});
        check(s4.begin_copy_cycle(4, 7, acc, 0.7F).empty(), "a 4-token anchor is below the default copy anchor");
    }
    {
        // One min_suffix-key index answers every suffix length exactly as one index per length did.
        const std::uint32_t ranges[][2] = {{2, 16}, {1, 4}, {3, 8}, {2, 2}, {4, 16}};
        std::mt19937 rng(7);
        std::size_t compared = 0, hits = 0;
        for (const auto& range : ranges) {
            MtpContextDraftConfig c; c.min_suffix = range[0]; c.max_suffix = range[1];
            for (int trial = 0; trial < 300; ++trial) {
                const auto alphabet = static_cast<std::uint32_t>(2 + rng() % 5);
                V context(rng() % 200);
                for (auto& t : context) t = static_cast<std::uint32_t>(rng() % alphabet);
                if (trial % 3 == 0 && context.size() > 40)
                    for (std::size_t i = 0; i < 20; ++i) context.push_back(context[i + 10]);
                MtpContextDraft d(c);
                d.reset(context);
                for (int q = 0; q < 6; ++q) {
                    V extra(rng() % 5);
                    for (auto& t : extra) t = static_cast<std::uint32_t>(rng() % alphabet);
                    const std::size_t length = rng() % 9;
                    std::uint32_t suffix = 99, support = 99, occurrences = 99;
                    const auto out = d.lookup(extra, length, suffix, support, &occurrences);
                    const auto r = ref_lookup(context, extra, length, c.min_suffix, c.max_suffix);
                    ++compared; hits += r.out.empty() ? 0U : 1U;
                    if (out != r.out || suffix != r.suffix || support != r.support || occurrences != r.occurrences) {
                        check(false, "single-key index lookup equals the per-length index (min " + std::to_string(c.min_suffix) +
                            " max " + std::to_string(c.max_suffix) + " context " + std::to_string(context.size()) + ")");
                        break;
                    }
                }
            }
        }
        check(hits > compared / 4, "the equivalence sample exercises matches");
        // Host cost of indexing an 80K prompt (printed, not asserted): the incumbent's one map entry per position
        // and suffix length (2..16) against this index.
        const auto prompt = prompt_like(80291, 11);
        const auto t0 = std::chrono::steady_clock::now();
        MtpContextDraft d(MtpContextDraftConfig{});
        d.reset(prompt);
        const auto t1 = std::chrono::steady_clock::now();
        struct K { std::uint64_t h; std::uint32_t n; bool operator==(const K& o) const noexcept { return h == o.h && n == o.n; } };
        struct KH { std::size_t operator()(const K& k) const noexcept { return static_cast<std::size_t>(k.h ^ (k.n * 0x9e3779b97f4a7c15ULL)); } };
        std::unordered_map<K, std::vector<std::uint32_t>, KH> per_length;
        for (std::size_t end = 0; end < prompt.size(); ++end)
            for (std::uint32_t n = 2; n <= 16 && n <= end + 1; ++n) {
                std::uint64_t h = 0xcbf29ce484222325ULL;
                for (std::size_t i = end + 1 - n; i <= end; ++i) { h ^= prompt[i] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); h *= 0xff51afd7ed558ccdULL; }
                per_length[K{h, n}].push_back(static_cast<std::uint32_t>(end));
            }
        const auto t2 = std::chrono::steady_clock::now();
        std::uint32_t suffix = 0, support = 0;
        const V tail(prompt.end() - 24, prompt.end() - 4);
        check(!d.lookup(tail, 4, suffix, support).empty() || suffix == 0, "80K lookup runs");
        std::printf("context draft 80K reset: single-key index %.1f ms, per-length index %.1f ms (%zu keys)\n",
            std::chrono::duration<double, std::milli>(t1 - t0).count(), std::chrono::duration<double, std::milli>(t2 - t1).count(),
            per_length.size());
    }
    {
        // The kept suffix search of the committed context (empty extra) answers exactly as a fresh search does, at
        // every length, across appends (finish_cycle) and rewinds (reset to a shorter prompt).
        std::mt19937 rng(23);
        std::size_t compared = 0, hits = 0, mismatches = 0;
        for (int trial = 0; trial < 200; ++trial) {
            MtpContextDraftConfig c; c.min_suffix = static_cast<std::uint32_t>(1 + rng() % 3); c.max_suffix = 16;
            const auto alphabet = static_cast<std::uint32_t>(2 + rng() % 4);
            V context(20 + rng() % 120);
            for (auto& t : context) t = static_cast<std::uint32_t>(rng() % alphabet);
            MtpContextDraft d(c);
            d.reset(context);
            V out;
            const auto same = [&](const V& extra, std::size_t length) {
                std::uint32_t suffix = 99, support = 99, occurrences = 99;
                d.lookup_into(extra, length, out, suffix, support, &occurrences);
                const auto r = ref_lookup(context, extra, length, c.min_suffix, c.max_suffix);
                ++compared; hits += r.out.empty() ? 0U : 1U;
                if (out != r.out || suffix != r.suffix || support != r.support || occurrences != r.occurrences) ++mismatches;
            };
            for (int step = 0; step < 6; ++step) {
                same({}, 1);                       // the eligibility row of begin_copy_cycle
                same({}, 1 + rng() % 8);           // the cycle that follows reuses its search
                same(V{static_cast<std::uint32_t>(rng() % alphabet)}, 1 + rng() % 8);  // a kept draft searches afresh
                same({}, 1 + rng() % 8);
                if (step == 3) {                   // rewind: a shorter prompt must not see the longer one's search
                    context.resize(context.size() / 2);
                    d.reset(context);
                } else {                           // append: the first cycle commits its pending token as well
                    V emitted(1 + rng() % 3);
                    for (auto& t : emitted) t = static_cast<std::uint32_t>(rng() % alphabet);
                    if (step == 0 || step == 4) {
                        const auto pending = static_cast<std::uint32_t>(rng() % alphabet);
                        std::vector<double> acc;
                        (void)d.begin_cycle(pending, {}, 0, 7, acc);
                        context.push_back(pending);
                    }
                    d.finish_cycle(emitted);
                    context.insert(context.end(), emitted.begin(), emitted.end());
                }
            }
        }
        check(mismatches == 0, "the kept context search equals a fresh search after appends and rewinds (" +
            std::to_string(mismatches) + " of " + std::to_string(compared) + ")");
        check(hits > compared / 4, "the kept-search sample exercises matches");
        // begin_copy_cycle (eligibility row, then the cycle) proposes exactly what begin_cycle alone proposes.
        MtpContextDraftConfig c; c.copy_edit = true;
        V text; for (std::uint32_t t = 100; t < 140; ++t) text.push_back(t);
        V prompt = text; prompt.push_back(999); prompt.insert(prompt.end(), text.begin(), text.begin() + 9);
        MtpContextDraft a(c), b(c);
        a.reset(prompt); b.reset(prompt);
        std::vector<double> acc_a, acc_b;
        const auto first = a.begin_copy_cycle(text[9], 7, acc_a, 0.5);
        const auto plain = b.begin_cycle(text[9], {}, 0, 7, acc_b, 0.5);
        check(!first.empty() && first == plain && acc_a == acc_b, "copy-first reuses its eligibility search bit for bit");
        check(a.stats().selected_rows == b.stats().selected_rows && a.stats().cycles == b.stats().cycles &&
              a.stats().copy_first_cycles == 1, "copy-first keeps the cycle counters");
        // begin_copy_cycle_view: zero-allocation view matches begin_copy_cycle, and an edit-cut empty span
        // restores stats so the fallback begin_cycle_view does not double-count.
        {
            MtpContextDraft v(c);
            v.reset(prompt);
            std::vector<double> acc_v;
            const auto span = v.begin_copy_cycle_view(text[9], 7, acc_v, 0.5);
            check(V(span.begin(), span.end()) == first && acc_v == acc_a && v.stats().copy_first_cycles == 1,
                  "begin_copy_cycle_view matches begin_copy_cycle");
            // Trigger an edit at row 0 of the unanimous span (109 -> 110 edited to 777), then retry copy-first.
            v.finish_cycle(V{777}, 7, 0);
            V prompt2 = text; prompt2.push_back(999); prompt2.insert(prompt2.end(), text.begin(), text.begin() + 9);
            v.finish_cycle(V{999, text[0], text[1], text[2], text[3], text[4], text[5], text[6], text[7], text[8]});
            const auto stats_before = v.stats();
            const auto cut_span = v.begin_copy_cycle_view(text[9], 7, acc_v, 0.5);
            check(cut_span.empty() && acc_v.empty() && v.stats().cycles == stats_before.cycles &&
                  v.stats().edit_cuts == stats_before.edit_cuts &&
                  v.stats().copy_first_cycles == stats_before.copy_first_cycles,
                  "edit-cut empty copy-first probe restores stats cleanly for fallback");
        }
    }
    {
        // Hot path: lookup_into and begin_cycle_view allocate nothing once their vectors have grown, and the kept
        // search answers the repeated committed-context query without walking the index again (printed, not asserted).
        const auto prompt = prompt_like(80291, 11);
        MtpContextDraft d(MtpContextDraftConfig{});
        d.reset(prompt);
        const V drafts(prompt.end() - 60, prompt.end() - 53);
        V out; out.reserve(64);
        std::vector<double> acc; acc.reserve(64);
        std::uint32_t suffix = 0, support = 0, occurrences = 0;
        std::size_t rows = 0;
        const auto cycle = [&] {
            d.lookup_into({}, 1, out, suffix, support, &occurrences);
            rows += out.size();
            rows += d.begin_cycle_view(prompt.back(), drafts, 3, 7, acc).size();
            d.discard_selection();
        };
        for (int warm = 0; warm < 4; ++warm) cycle();
        const auto before = allocations();
        const auto t0 = std::chrono::steady_clock::now();
        constexpr int kCycles = 2000;
        for (int n = 0; n < kCycles; ++n) cycle();
        const auto t1 = std::chrono::steady_clock::now();
        const auto allocated = allocations() - before;
        check(allocated == 0, "lookup_into and begin_cycle_view allocate nothing per cycle (" +
            std::to_string(allocated) + " allocations in " + std::to_string(kCycles) + " cycles)");
        // The same committed-context row, searched afresh every time (a one-token extra defeats the kept search).
        const V one(prompt.end() - 1, prompt.end());
        MtpContextDraft fresh(MtpContextDraftConfig{});
        fresh.reset(V(prompt.begin(), prompt.end() - 1));
        const auto t2 = std::chrono::steady_clock::now();
        for (int n = 0; n < kCycles; ++n) { fresh.lookup_into(one, 1, out, suffix, support, &occurrences); rows += out.size(); }
        const auto t3 = std::chrono::steady_clock::now();
        for (int n = 0; n < kCycles; ++n) { d.lookup_into({}, 1, out, suffix, support, &occurrences); rows += out.size(); }
        const auto t4 = std::chrono::steady_clock::now();
        const auto ns = [&](auto from, auto to) {
            return std::chrono::duration<double, std::nano>(to - from).count() / kCycles;
        };
        std::printf("context draft 80K hot path: cycle %.0f ns, eligibility row fresh %.0f ns, kept %.0f ns (%zu rows)\n",
            ns(t0, t1), ns(t2, t3), ns(t3, t4), rows);
    }
    return failures ? 1 : 0;
}
