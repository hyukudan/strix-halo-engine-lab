// The block drafter as the proposal source of a greedy verify window, host only:
//   - spec::dflash::PostMixTapLedger (strix/spec/dflash/post_mix_ledger.hpp): rows ahead of the frontier, prefix
//     commits, layer-major blocks, rewinds, restarts and the closing rules;
//   - the windowed plane (commit_through(end, window), serves, base, generation) and the rows a tiled prompt block
//     taps for it (prefill_tap_rows): prompts of 16 to 1,048,576 rows in blocks of 64 to 16,384 leave the plane serving
//     the first anchor after them;
//   - spec::dflash::PostMixProducerFence: each producer stream ordered once per fence, the reader's own stream never,
//     and the failure word read again only after a tap was stored;
//   - spec::dflash::BlockProposalController (strix/spec/dflash/block_proposal.hpp): synchronisation, declines,
//     restarts, the learned row acceptance, the optional committed_ids / round operations;
//   - greedy token identity: a host target with a recurrent state and a per-row KV history, verified by a window that
//     evaluates [pending, proposal...], commits the accepted prefix plus the target's next id and rolls the rest back
//     (the HipMtpWindowVerifier contract), against target-only greedy decoding. Rejections at row 0, row 1, row k and
//     full-block acceptance, EOS inside a window, the token budget, cycles the proposer declines and a plane that
//     closes. Every commit also checks that the plane holds exactly the serial taps of the committed rows;
//   - the adaptive width (BlockAdaptation, block-width-adapt-v1): recent row acceptance, the burst gears B4 / B8 / B16
//     bounding one pass, the arbitration between the block source and the owner's own drafts on a test clock, and
//     the same greedy token identity with all of it on, through windows of 4, 8 and 16 rows;
//   - the pass carry (BlockAdaptation::carry, block-pass-carry-v1): a pass wider than the route's window serves the
//     next windows without a second pass only after a fully accepted window whose next id is the drafted one; every
//     other outcome drops the waiting ids; the same greedy token identity on 4- and 8-row routes with a block of 16.
#include "strix/spec/dflash/block_proposal.hpp"
#include "strix/spec/selector/arm_selector.hpp"
#include "strix/spec/dflash/post_mix_ledger.hpp"
#include "strix/spec/verify/block_proposer.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using strix::spec::BlockCycle;
using strix::spec::BlockProposal;
using strix::spec::dflash::BlockProposalController;
using strix::spec::dflash::PostMixTapLedger;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Ledger
void ledger_rules() {
    using Capture = PostMixTapLedger::Capture;
    {
        PostMixTapLedger l(3U, 64U);
        for (unsigned t = 0U; t < 3U; ++t) check(l.capture(t, 0U) == Capture::store, "ledger: first position stores");
        check(l.commit(0U) && l.committed() == 1U, "ledger: one serial row commits");
        check(l.capture(0U, 1U) == Capture::store && l.capture(1U, 1U) == Capture::store, "ledger: partial row");
        check(!l.commit(1U) && l.closed() == "a committed position misses a tapped layer", "ledger: a missing tap closes");
        check(l.capture(0U, 1U) == Capture::ignore, "ledger: a closed ledger stores nothing");
        check(l.capture(0U, 0U) == Capture::restart && l.closed().empty() && l.committed() == 0U,
              "ledger: position 0 after a commit starts a new sequence and reopens");
    }
    {
        // A verify window: rows 4 .. 11 tapped layer-major, three committed, the rest dropped.
        PostMixTapLedger l(2U, 64U);
        for (std::uint64_t p = 0U; p < 4U; ++p)
            for (unsigned t = 0U; t < 2U; ++t) (void)l.capture(t, p);
        check(l.commit_through(4U), "ledger: prompt rows commit");
        for (unsigned t = 0U; t < 2U; ++t)
            for (std::uint64_t p = 4U; p < 12U; ++p) check(l.capture(t, p) == Capture::store, "ledger: window rows store");
        check(l.pending_rows() == 8U && l.complete(11U), "ledger: window rows wait for their commit");
        check(l.commit_through(7U) && l.committed() == 7U && l.pending_rows() == 0U,
              "ledger: an accepted prefix commits and the rejected rows drop");
        check(!l.complete(7U), "ledger: a dropped row holds no tap");
        // The next window recomputes position 7: it must store all its taps again before it commits.
        (void)l.capture(0U, 7U);
        check(!l.commit_through(8U), "ledger: a dropped row is not committed by a partial recompute");
    }
    {
        // A tiled prompt block: every tapped layer of 16 rows, then the next layer; then a rewind.
        PostMixTapLedger l(3U, 64U);
        for (unsigned t = 0U; t < 3U; ++t)
            for (std::uint64_t p = 0U; p < 16U; ++p)
                check(l.capture(t, p) == Capture::store, "ledger: layer-major block rows store (no restart)");
        check(l.commit_through(16U), "ledger: a layer-major block commits");
        for (unsigned t = 0U; t < 3U; ++t) (void)l.capture(t, 10U);
        check(l.committed() == 10U && l.commit_through(11U), "ledger: a tap below the frontier rewinds to it");
        check(!l.commit_through(5U) && !l.closed().empty(), "ledger: a commit behind the frontier closes");
    }
    {
        // A recomputed position 0 that was never committed (a calibration replay before the prompt).
        PostMixTapLedger l(1U, 8U);
        (void)l.capture(0U, 0U);
        (void)l.capture(0U, 1U);
        check(l.capture(0U, 0U) == Capture::restart && l.pending_rows() == 1U, "ledger: a held position 0 restarts");
        check(l.capture(0U, 8U) == Capture::ignore && l.closed() == "the tap plane capacity is exhausted",
              "ledger: the capacity closes");
    }
}

void producer_fence_rules() {
    using Fence = strix::spec::dflash::PostMixProducerFence<int>;
    std::vector<int> waited;
    const auto wait = [&](int producer) { waited.push_back(producer); };
    Fence fence(7);
    check(fence.stale() && fence.pending() == 0U, "fence: the failure word starts unread");
    fence.order(wait);
    check(waited.empty(), "fence: no producer, no wait");
    fence.read();
    check(!fence.stale(), "fence: a read word is current");
    fence.note(7);
    check(fence.stale() && fence.pending() == 0U, "fence: the reader's own stream is never waited on");
    fence.read();
    for (const int producer : {3, 5, 3, 5, 3}) fence.note(producer);
    check(fence.stale() && fence.pending() == 2U, "fence: one wait per producer stream");
    fence.order(wait);
    check(waited == std::vector<int>({3, 5}) && fence.pending() == 0U, "fence: producers in first-tap order, then none");
    fence.order(wait);
    check(waited.size() == 2U && fence.stale(), "fence: a second order waits on nothing; the word stays unread");
    fence.read();
    fence.order(wait);
    check(!fence.stale() && waited.size() == 2U, "fence: no tap since the read: no wait, no readback");
}

// ---------------------------------------------------------------------------------------------------------------
// Host target: a recurrent state carried row to row plus a KV history; the selection of a row and its taps are pure
// functions of the committed prefix and the row's input, so a rolled-back window leaves no trace.
constexpr std::uint32_t kVocab = 61U;
constexpr unsigned kTaps = 3U;
constexpr std::uint32_t kEos = 60U;

std::uint64_t mix(std::uint64_t h, std::uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6U) + (h >> 2U);
    h *= 0xbf58476d1ce4e5b9ULL;
    return h ^ (h >> 31U);
}

struct Target {
    struct Row {
        std::uint64_t state = 0U;       // recurrent state after the row
        std::uint32_t selection = 0U;   // the target's greedy id after the row
        std::array<std::uint64_t, kTaps> taps{};
    };
    std::uint64_t state = 0x5eedU;      // committed recurrent state
    std::vector<std::uint32_t> kv;      // committed inputs (one KV row per position)
    std::uint64_t rows_computed = 0U, forwards = 0U;
    bool allow_eos = true;

    [[nodiscard]] Row row(std::uint64_t before, std::uint32_t input, std::uint64_t position,
                          std::span<const std::uint32_t> history) const {
        Row r;
        // Attention over the visible history (committed KV plus the window's earlier rows).
        std::uint64_t attention = 0U;
        for (std::size_t i = history.size() > 6U ? history.size() - 6U : 0U; i < history.size(); ++i)
            attention = mix(attention, history[i]);
        r.state = mix(mix(before, input), position);
        const auto h = mix(r.state, attention);
        for (unsigned t = 0U; t < kTaps; ++t) r.taps[t] = mix(h, t + 1U);
        // A mostly predictable stream: a drafter that follows it gets long blocks.
        auto pick = static_cast<std::uint32_t>((input * 7U + 3U + (h % 5U == 0U ? h % 11U : 0U)) % (kVocab - 1U));
        if (allow_eos && position > 150U && h % 37U == 0U) pick = kEos;
        r.selection = pick;
        return r;
    }
    // Serial reference row at the frontier (commits it).
    Row step(std::uint32_t input) {
        auto r = row(state, input, kv.size(), kv);
        state = r.state;
        kv.push_back(input);
        ++rows_computed;
        ++forwards;
        return r;
    }
};

// Target-only greedy decoding: the reference stream.
std::vector<std::uint32_t> greedy_reference(std::span<const std::uint32_t> prompt, std::size_t generate, bool eos) {
    Target t;
    t.allow_eos = eos;
    std::uint32_t next = 0U;
    for (const auto id : prompt) next = t.step(id).selection;
    std::vector<std::uint32_t> out{next};
    while (out.size() < generate && out.back() != kEos) out.push_back(t.step(out.back()).selection);
    return out;
}

// ---------------------------------------------------------------------------------------------------------------
// Drafter operations over a host plane: the controller's Ops concept.
struct Plane {
    PostMixTapLedger ledger{kTaps, 4096U};
    std::vector<std::array<std::uint64_t, kTaps>> rows = std::vector<std::array<std::uint64_t, kTaps>>(4096U);
    std::vector<std::array<std::uint64_t, kTaps>> serial;  // [position] taps of the committed serial rows
    std::uint64_t mismatches = 0U;
    bool drop_next = false;  // drop one tap (a row computed without the tap observer)

    void capture(unsigned tap, std::uint64_t position, std::uint64_t value) {
        if (drop_next && tap == 1U) {
            drop_next = false;
            return;
        }
        const auto verdict = ledger.capture(tap, position);
        if (verdict != PostMixTapLedger::Capture::ignore) rows[position][tap] = value;
    }
    bool commit_through(std::uint64_t end) {
        const auto from = ledger.committed();
        if (!ledger.commit_through(end)) return false;
        for (auto p = from; p < end; ++p)
            if (p >= serial.size() || rows[p] != serial[p]) ++mismatches;
        return true;
    }
};

struct Script {
    // Per proposal (in order): the row of the first wrong id (std::nullopt: every id right).
    std::vector<std::optional<std::uint32_t>> wrong_at;
    std::size_t next = 0U;
};

struct Ops {
    Plane* plane = nullptr;
    Target* target = nullptr;  // the drafter's oracle: continues the committed target stream
    Script* script = nullptr;
    std::uint32_t depth = 7U;
    std::uint32_t anchor = 0U;
    std::uint64_t position = 0U;
    std::uint64_t restarts = 0U, accepts = 0U;

    bool commit_through(std::uint64_t end) { return plane->commit_through(end); }
    std::string closed() const { return plane->ledger.closed(); }
    void restart(std::uint32_t a, std::uint64_t p) {
        if (plane->ledger.committed() != p) throw std::logic_error("restart off the committed taps");
        anchor = a;
        position = p;
        ++restarts;
    }
    void draft(std::uint32_t k, std::vector<std::uint32_t>& out) {
        if (plane->ledger.committed() != position) throw std::logic_error("draft off the committed taps");
        // The true continuation from the anchor (a perfect drafter), then the script's error.
        auto copy = *target;
        std::uint32_t input = anchor;
        std::uint32_t wrong = UINT32_MAX;  // no wrong row
        if (script->next < script->wrong_at.size() && script->wrong_at[script->next].has_value())
            wrong = script->wrong_at[script->next].value();
        ++script->next;
        for (std::uint32_t j = 0U; j < k; ++j) {
            const auto r = copy.row(copy.state, input, copy.kv.size(), copy.kv);
            copy.state = r.state;
            copy.kv.push_back(input);
            auto id = r.selection;
            if (wrong == j) id = (id + 1U) % (kVocab - 1U);
            out.push_back(id);
            input = r.selection;
        }
    }
    void accept(std::span<const std::uint32_t> emitted) {
        anchor = emitted.back();
        position += emitted.size();
        ++accepts;
    }
    std::uint32_t max_depth() const { return depth; }
};

// The verify-window owner (the HipMtpGreedyRuntime + HipMtpWindowVerifier contract on the host).
struct Owner {
    Target target;
    Plane* plane = nullptr;
    std::uint32_t window_rows = 8U;   // largest window: 1 + candidates
    bool replay_serial = false;       // a rejected window restores and replays the kept rows serially
    std::uint64_t cycles = 0U;

    // One window over [pending, candidates...]; returns the published ids (the last one stays pending).
    std::vector<std::uint32_t> verify(std::uint32_t pending, std::span<const std::uint32_t> candidates,
                                      std::uint32_t budget, std::uint32_t& accepted) {
        const auto base = target.kv.size();
        std::vector<std::uint32_t> inputs{pending};
        inputs.insert(inputs.end(), candidates.begin(), candidates.end());
        // Every row of the window, computed from the committed state (the window's own rows are visible to later ones).
        std::vector<Target::Row> rows;
        auto state = target.state;
        auto history = target.kv;
        for (std::size_t r = 0U; r < inputs.size(); ++r) {
            rows.push_back(target.row(state, inputs[r], base + r, history));
            state = rows.back().state;
            history.push_back(inputs[r]);
        }
        ++target.forwards;
        target.rows_computed += rows.size();
        // Taps arrive layer-major over the window's rows (one observer call per step).
        for (unsigned t = 0U; t < kTaps; ++t)
            for (std::size_t r = 0U; r < rows.size(); ++r) plane->capture(t, base + r, rows[r].taps[t]);
        std::vector<std::uint32_t> selections;
        for (const auto& r : rows) selections.push_back(r.selection);
        accepted = strix::spec::greedy_accepted_prefix(candidates, selections);
        // Kept rows: the accepted prefix, cut at EOS and at the budget.
        std::uint32_t keep = 0U;
        std::vector<std::uint32_t> emitted;
        while (keep <= accepted && emitted.size() < budget) {
            emitted.push_back(selections[keep]);
            ++keep;
            if (emitted.back() == kEos) break;
        }
        accepted = std::min(accepted, keep - 1U);
        if (replay_serial && keep < rows.size()) {
            // Restore the checkpoint and recompute the kept rows serially (their taps arrive again).
            for (std::uint32_t r = 0U; r < keep; ++r) {
                const auto row = target.step(inputs[r]);
                for (unsigned t = 0U; t < kTaps; ++t) plane->capture(t, base + r, row.taps[t]);
                if (row.selection != selections[r]) throw std::logic_error("a replayed row differs from its window row");
            }
        } else {
            for (std::uint32_t r = 0U; r < keep; ++r) {
                target.state = rows[r].state;
                target.kv.push_back(inputs[r]);
            }
        }
        for (std::uint32_t r = 0U; r < keep; ++r) plane->serial.push_back(rows[r].taps);
        return emitted;
    }
};

struct RunResult {
    std::vector<std::uint32_t> stream;
    std::uint64_t forwards = 0U;
    strix::spec::dflash::BlockProposalStats stats;
    std::uint64_t mismatches = 0U;
    std::uint64_t restarts = 0U;
    std::uint64_t cycles = 0U, widest = 0U;  // committed cycles; the most candidates one window verified
    double ms = 0.0;                         // test clock at the end (adaptive runs)
    std::uint64_t passes = 0U;               // drafter passes (Ops::draft calls)
};

// The adaptive width of a run: the controller's configuration, the drafter's depth (block - 1) and the drafts the
// owner makes by itself in a cycle the proposer leaves to it (the route's own drafter: a few ids, a wrong second id
// every `owner_wrong_every` such cycles). The test clock charges a window 28 + 2 ms per row, the block pass 6 ms and
// an owner draft 3 ms per id.
struct Adaptive {
    strix::spec::dflash::BlockAdaptation adaptation;
    std::uint32_t depth = 7U;
    std::uint32_t owner_drafts = 0U;
    std::uint32_t owner_wrong_every = 0U;
    strix::spec::GreedyArmSelector* selector = nullptr;
};

// The greedy cycle loop: the proposer first, the owner's own (empty) drafts when it declines.
RunResult run_speculative(std::span<const std::uint32_t> prompt, std::size_t generate, Script script, bool eos,
                          bool replay_serial, std::optional<std::uint64_t> drop_tap_at = std::nullopt,
                          std::uint32_t window_rows = 8U, const Adaptive* adaptive = nullptr) {
    Plane plane;
    Owner owner;
    owner.plane = &plane;
    owner.target.allow_eos = eos;
    owner.replay_serial = replay_serial;
    owner.window_rows = window_rows;
    // Prompt rows (a tiled block: layer-major taps), then the first selection is pending.
    std::vector<Target::Row> prompt_rows;
    for (const auto id : prompt) prompt_rows.push_back(owner.target.step(id));
    for (unsigned t = 0U; t < kTaps; ++t)
        for (std::size_t p = 0U; p < prompt_rows.size(); ++p) plane.capture(t, p, prompt_rows[p].taps[t]);
    for (const auto& r : prompt_rows) plane.serial.push_back(r.taps);
    Ops ops;
    ops.plane = &plane;
    ops.target = &owner.target;
    ops.script = &script;
    if (adaptive) ops.depth = adaptive->depth;
    BlockProposalController<Ops> proposer(ops, adaptive ? adaptive->adaptation : strix::spec::dflash::BlockAdaptation{});
    double now = 1000.0;
    proposer.set_clock([&now] { return now; });
    std::uint64_t owner_cycles = 0U, widest = 0U;
    std::vector<std::uint32_t> stream{prompt_rows.back().selection};
    BlockProposal proposal;
    while (stream.size() < generate && stream.back() != kEos) {
        const auto pending = stream.back();
        const auto position = owner.target.kv.size();
        const auto budget = static_cast<std::uint32_t>(generate - stream.size());
        const auto depth = std::min<std::uint32_t>(owner.window_rows - 1U, budget - 1U);
        if (drop_tap_at && position >= *drop_tap_at) {
            plane.drop_next = true;
            drop_tap_at.reset();
        }
        const auto passes_before = script.next;
        using Arms = strix::spec::GreedyArmSelector;
        auto* selector = adaptive ? adaptive->selector : nullptr;
        const auto arm = selector ? selector->begin() : Arms::block;
        const double start = now;
        proposal.clear();
        if (arm == Arms::block) proposer.propose(pending, position, depth, proposal);
        const bool passed = script.next != passes_before;  // a carried cycle proposes without a drafter pass
        if (proposal.tokens.size() > depth || proposal.acceptance.size() != proposal.tokens.size())
            check(false, "loop: a proposal exceeds its depth or misses its acceptance");
        const bool proposed = !proposal.tokens.empty();
        // A cycle the proposer leaves to the owner: the owner's own drafts (the true continuation, at times wrong).
        std::vector<std::uint32_t> candidates = proposal.tokens;
        if (!proposed && arm != Arms::plain && adaptive && adaptive->owner_drafts != 0U) {
            ++owner_cycles;
            const bool wrong = adaptive->owner_wrong_every != 0U && owner_cycles % adaptive->owner_wrong_every == 0U;
            auto copy = owner.target;
            std::uint32_t input = pending;
            for (std::uint32_t j = 0U; j < std::min(adaptive->owner_drafts, depth); ++j) {
                const auto r = copy.row(copy.state, input, copy.kv.size(), copy.kv);
                copy.state = r.state;
                copy.kv.push_back(input);
                candidates.push_back(wrong && j == 1U ? (r.selection + 1U) % (kVocab - 1U) : r.selection);
                input = r.selection;
            }
        }
        widest = std::max<std::uint64_t>(widest, candidates.size());
        std::uint32_t accepted = 0U;
        auto emitted = owner.verify(pending, candidates, budget, accepted);
        now += 28.0 + 2.0 * static_cast<double>(1U + candidates.size()) +
               (proposed ? (passed ? 6.0 : 0.0) : 3.0 * static_cast<double>(candidates.size()));
        proposer.committed(BlockCycle{pending, position, emitted,
                                      static_cast<std::uint32_t>(candidates.size()), accepted, proposed});
        stream.insert(stream.end(), emitted.begin(), emitted.end());
        if (selector) selector->finish(arm, emitted, now - start);
        ++owner.cycles;
    }
    // The pending id is never computed: the reference stream ends at the same id.
    return {stream, owner.target.forwards, proposer.stats(), plane.mismatches, proposer.ops().restarts,
            owner.cycles, widest, now - 1000.0, script.next};
}

std::vector<std::uint32_t> prompt_ids() {
    std::vector<std::uint32_t> p;
    for (std::uint32_t i = 0U; i < 24U; ++i) p.push_back((i * 13U + 5U) % (kVocab - 1U));
    return p;
}

void identity_switching_arms() {
    using Arms = strix::spec::GreedyArmSelector;
    const auto prompt = prompt_ids();
    const auto reference = greedy_reference(prompt, 768U, false);
    for (const bool replay : {false, true}) {
        Arms policy(Arms::Pricing::measured);
        Adaptive config;
        config.owner_drafts = 2U;
        config.owner_wrong_every = 3U;
        config.selector = &policy;
        Script script;
        for (unsigned j = 0; j < 256; ++j)
            script.wrong_at.push_back(j % 4U == 0U ? std::optional{0U} : std::nullopt);
        const auto run = run_speculative(prompt, reference.size(), script, false, replay, std::nullopt, 8U, &config);
        check(run.stream == reference && run.mismatches == 0U, "switches preserve greedy ids and committed taps");
        check(policy.selector().switches() && run.restarts > 1U, "block resumes after foreign commits");
        for (auto arm : {Arms::mtp, Arms::block, Arms::plain})
            check(policy.selector().stats(arm).passes > 1U, "each source verifies multiple windows");
    }
}

void identity_rejection_positions() {
    const auto prompt = prompt_ids();
    constexpr std::size_t generate = 120U;
    const auto reference = greedy_reference(prompt, generate, false);
    // Per round: rejected at row 0, row 1, row k = 4, full-block acceptance, repeated.
    Script script;
    for (int i = 0; i < 40; ++i) {
        script.wrong_at.push_back(0U);
        script.wrong_at.push_back(1U);
        script.wrong_at.push_back(4U);
        script.wrong_at.push_back(std::nullopt);
    }
    for (const bool replay : {false, true}) {
        const auto run = run_speculative(prompt, generate, script, false, replay);
        check(run.stream == reference, replay ? "identity: replayed windows equal target-only greedy"
                                              : "identity: prefix windows equal target-only greedy");
        check(run.mismatches == 0U, "identity: the plane holds the serial taps of every committed row");
        const auto& h = run.stats.accepted_histogram;
        check(h.size() == 8U && h[0] > 0U && h[1] > 0U && h[4] > 0U && h[7] > 0U,
              "identity: rounds rejected at rows 0, 1 and 4 and fully accepted");
        check(run.stats.foreign == 0U && run.restarts == 1U && run.stats.closed.empty(),
              "identity: the drafter stays in step (one start, no foreign cycle)");
        check(run.stats.emitted == run.stats.accepted + run.stats.rounds, "identity: each round emits accepted + 1");
        if (!replay) check(run.forwards < reference.size(), "identity: fewer target passes than emitted ids");
    }
}

void identity_full_blocks() {
    const auto prompt = prompt_ids();
    constexpr std::size_t generate = 97U;
    const auto reference = greedy_reference(prompt, generate, false);
    const auto run = run_speculative(prompt, generate, Script{}, false, false);
    check(run.stream == reference, "full blocks: equal to target-only greedy");
    check(run.stats.tokens_per_round() > 7.0, "full blocks: 1 + 7 ids per window while the budget allows");
    check(run.stream.size() == generate, "full blocks: the budget cuts the last window");
}

void identity_eos_and_narrow_windows() {
    const auto prompt = prompt_ids();
    constexpr std::size_t generate = 400U;
    const auto reference = greedy_reference(prompt, generate, true);
    check(!reference.empty() && reference.back() == kEos, "eos: the reference stream stops at its EOS");
    for (const std::uint32_t rows : {2U, 4U, 8U}) {
        Script script;
        for (int i = 0; i < 200; ++i) script.wrong_at.push_back(i % 3 == 0 ? std::optional<std::uint32_t>(2U) : std::nullopt);
        const auto run = run_speculative(prompt, generate, script, true, rows == 4U, std::nullopt, rows);
        check(run.stream == reference, "eos: windows of 2, 4 and 8 rows equal target-only greedy through the EOS");
        check(run.mismatches == 0U, "eos: committed taps are the serial taps");
    }
}

void identity_closed_plane() {
    const auto prompt = prompt_ids();
    constexpr std::size_t generate = 110U;
    const auto reference = greedy_reference(prompt, generate, false);
    Script script;
    for (int i = 0; i < 60; ++i) script.wrong_at.push_back(3U);
    const auto run = run_speculative(prompt, generate, script, false, false, 60U);
    check(run.stream == reference, "closed plane: the owner's cycles keep target-only greedy");
    check(run.stats.closed == "a committed position misses a tapped layer" && run.stats.declined > 0U &&
              run.stats.foreign > 0U,
          "closed plane: a missing tap closes the plane and the owner drafts by itself");
    check(run.mismatches == 0U, "closed plane: nothing uncommitted was published");
}

// ---------------------------------------------------------------------------------------------------------------
// Controller details.
void controller_rules() {
    Plane plane;
    Target target;
    Script script;
    Ops ops{&plane, &target, &script, 7U};
    BlockProposalController<Ops> c(ops);
    BlockProposal out;
    c.propose(1U, 0U, 0U, out);
    check(out.tokens.empty() && c.stats().declined == 1U && c.stats().closed.empty(), "controller: depth 0 declines");
    c.propose(1U, 3U, 5U, out);
    check(out.tokens.empty() && !c.stats().closed.empty(), "controller: a plane short of the anchor declines");
    // A foreign cycle leaves the drafter out of step: the next proposal restarts it.
    Plane plane2;
    Target target2;
    for (std::uint32_t i = 0U; i < 4U; ++i) {
        const auto r = target2.step(i);
        for (unsigned t = 0U; t < kTaps; ++t) plane2.capture(t, i, r.taps[t]);
        plane2.serial.push_back(r.taps);
    }
    Script none;
    Ops ops2{&plane2, &target2, &none, 7U};
    BlockProposalController<Ops> d(ops2);
    d.propose(9U, 4U, 3U, out);
    check(out.tokens.size() == 3U && out.acceptance.size() == 3U && out.acceptance[0] > 0.0 && out.acceptance[0] < 1.0,
          "controller: a proposal of the requested depth with prior acceptance");
    std::vector<std::uint32_t> emitted{7U};
    d.committed(BlockCycle{9U, 4U, emitted, 3U, 0U, false});
    check(d.stats().foreign == 1U && d.stats().rounds == 0U, "controller: a cycle it did not draft is foreign");
    const auto restarts = d.ops().restarts;
    // Make the plane reach position 5 and propose again: a restart at the new anchor.
    const auto r = target2.step(9U);
    for (unsigned t = 0U; t < kTaps; ++t) plane2.capture(t, 4U, r.taps[t]);
    plane2.serial.push_back(r.taps);
    d.propose(7U, 5U, 2U, out);
    check(out.tokens.size() == 2U && d.ops().restarts == restarts + 1U, "controller: out of step restarts");
    // Learned acceptance: rows that keep failing at row 0 lower the first row's estimate.
    strix::spec::dflash::RowAcceptance rows(4U);
    const auto before = rows.at(0U);
    for (int i = 0; i < 20; ++i) rows.observe(4U, 0U);
    check(rows.at(0U) < before && rows.at(1U) == before, "controller: row 0 learns, unreached rows keep the prior");
    for (int i = 0; i < 40; ++i) rows.observe(4U, 4U);
    check(rows.at(3U) > 0.9, "controller: accepted rows raise their estimate");
}

// ---------------------------------------------------------------------------------------------------------------
// Adaptive width (BlockAdaptation).
strix::spec::BurstHysteresisConfig burst_policy() {
    strix::spec::BurstHysteresisConfig burst;  // the values of a block-16 drafter policy
    burst.b8_to_b16_promote = 6U;
    burst.b16_hold_min = 5U;
    burst.b4_enter_ema = 1.8;
    burst.b4_recover_min = 3U;
    burst.ema_alpha = 0.25;
    burst.initial_ema = 3.0;
    return burst;
}

void adaptive_acceptance() {
    using strix::spec::dflash::RowAcceptance;
    // Recent rounds: four rejections at row 0 price every row low (the later rows were never reached: they take the
    // pooled rate, not the prior), and a text that turns easy is followed within a dozen rounds.
    RowAcceptance recent(8U, 0.6, 2.0, 0.75, true);
    for (int i = 0; i < 4; ++i) recent.observe(7U, 0U);
    check(recent.at(0U) < 0.3 && recent.at(5U) < 0.45 && recent.at(5U) == recent.pooled(),
          "adaptive: rejected rounds lower the reached row and the rows behind it");
    for (int i = 0; i < 12; ++i) recent.observe(7U, 7U);
    check(recent.at(0U) > 0.85 && recent.at(6U) > 0.85, "adaptive: a dozen full blocks restore every row");
    // The fixed prior with unbounded memory does neither.
    RowAcceptance fixed(8U);
    for (int i = 0; i < 20; ++i) fixed.observe(7U, 0U);
    check(fixed.at(5U) == 0.6, "adaptive: without it an unreached row keeps the prior");
    for (int i = 0; i < 12; ++i) fixed.observe(7U, 7U);
    check(fixed.at(0U) < 0.5, "adaptive: without it twenty old rounds outweigh twelve recent ones");
}

void adaptive_arbiter() {
    using strix::spec::dflash::BlockAdaptation;
    using strix::spec::dflash::SourceArbiter;
    using Mode = SourceArbiter::Mode;
    const BlockAdaptation config;
    {
        // A text the block source follows badly: 1 id per 50 ms against the owner's 4 ids per 45 ms.
        SourceArbiter a(config);
        a.observe(true, 1U, -1.0);  // the first cycle of a sequence is not timed
        a.observe(true, 1U, 50.0);
        check(a.mode() == Mode::block && a.block_turn(), "arbiter: the block source warms up first");
        a.observe(true, 1U, 50.0);
        check(a.mode() == Mode::owner_probe && !a.block_turn() && a.probes() == 1U,
              "arbiter: after its warm rounds the owner is probed");
        a.observe(false, 4U, 45.0);
        check(a.owner_rate() == 0.0, "arbiter: the first cycle after a change of arm is not a sample");
        for (int i = 0; i < 3; ++i) a.observe(false, 4U, 45.0);
        check(a.mode() == Mode::owner && a.switches() == 1U && a.owner_rate() > 4.0 * a.block_rate(),
              "arbiter: the faster owner arm takes the cycles");
        int held = 0;
        while (a.mode() == Mode::owner && held < 1000) {
            a.observe(false, 4U, 45.0);
            ++held;
        }
        check(held == 24 && a.mode() == Mode::block_probe && a.block_turn(), "arbiter: the block source is probed after the hold");
        for (int i = 0; i < 4; ++i) a.observe(true, 1U, 50.0);
        check(a.mode() == Mode::owner && a.switches() == 1U, "arbiter: a losing probe returns the cycles");
        held = 0;
        while (a.mode() == Mode::owner && held < 1000) {
            a.observe(false, 4U, 45.0);
            ++held;
        }
        check(held == 48, "arbiter: the interval to the next probe doubles");
        // The text turns easy: the probe wins and the block source takes the cycles back.
        for (int i = 0; i < 4; ++i) a.observe(true, 8U, 50.0);
        check(a.mode() == Mode::block && a.switches() == 2U, "arbiter: a winning probe moves the cycles back");
        a.restart();
        check(a.mode() == Mode::block && a.block_rate() == 0.0 && a.owner_rate() == 0.0, "arbiter: a new sequence starts afresh");
    }
    {
        // A text it follows: 8 ids per 50 ms. One short probe of the owner, then the interval doubles.
        SourceArbiter a(config);
        a.observe(true, 8U, -1.0);
        a.observe(true, 8U, 50.0);
        a.observe(true, 8U, 50.0);
        for (int i = 0; i < 4; ++i) a.observe(false, 4U, 45.0);
        check(a.mode() == Mode::block && a.switches() == 0U, "arbiter: a slower owner arm leaves the cycles with the block source");
        int held = 0;
        while (a.mode() == Mode::block && held < 1000) {
            a.observe(true, 8U, 50.0);
            ++held;
        }
        check(held == 48 && a.probes() == 2U, "arbiter: the owner is probed again after a doubled interval");
        // Cycles the source could not serve, untimed cycles and empty cycles never move the arms.
        SourceArbiter b(config);
        for (int i = 0; i < 20; ++i) b.observe(false, 4U, 45.0);
        b.observe(true, 0U, 50.0);
        check(b.mode() == Mode::block && b.probes() == 0U, "arbiter: foreign and empty cycles are no judgement of the source");
    }
}

void adaptive_identity() {
    const auto prompt = prompt_ids();
    {
        // Burst: a drafter of block 16 on a 16-row window. The first pass is B8, a full block promotes to B16.
        constexpr std::size_t generate = 256U;
        const auto reference = greedy_reference(prompt, generate, false);
        Adaptive wide;
        wide.adaptation.enabled = true;
        wide.adaptation.arbitrate = false;
        wide.adaptation.burst = burst_policy();
        wide.depth = 15U;
        const auto run = run_speculative(prompt, generate, Script{}, false, false, std::nullopt, 16U, &wide);
        check(run.stream == reference && run.mismatches == 0U, "burst: B16 windows equal target-only greedy");
        check(run.stats.gear_rounds[1] >= 1U && run.stats.gear_rounds[0] == 0U && run.stats.gear_rounds[2] >= 11U,
              "burst: B8 first and for shortened passes, otherwise B16");
        check(run.widest == 15U && run.stats.tokens_per_round() > 12.0, "burst: 1 + 15 ids per window");
        check(run.stats.accepted_histogram.size() == 16U && run.stats.accepted_histogram[15] >= 10U,
              "burst: full blocks of 15 accepted proposals");
        // The same drafter on the 8-row route: B16 is drafted as the 7 ids the route verifies.
        const auto route = run_speculative(prompt, generate, Script{}, false, false, std::nullopt, 8U, &wide);
        check(route.stream == reference && route.widest == 7U && route.stats.gear_limited == 0U,
              "burst: the route bounds the pass");
        check(route.stats.gear_rounds[2] == 0U && route.stats.gear_rounds[1] == route.stats.rounds,
              "burst: 7-id passes never count as B16");
        check(run.ms < 0.70 * route.ms, "burst: the 16-row route spends under 0.70x the 8-row time on the same text");
        // Off: the proposals keep the route depth and nothing adaptive is recorded.
        const auto off = run_speculative(prompt, generate, Script{}, false, false);
        check(off.stream == reference && !off.stats.adaptive && off.stats.json().find("adaptive") == std::string::npos &&
                  run.stats.json().find("\"adaptive\":{\"gear_rounds\":[0,") != std::string::npos,
              "burst: the record names the gears only when the adaptive width is on");
        // Low acceptance: the moving average drops the gear to B4 (3 proposals a pass) on the fourth round.
        Script hard;
        for (int i = 0; i < 400; ++i) hard.wrong_at.push_back(0U);
        const auto cut = run_speculative(prompt, 120U, hard, false, false, std::nullopt, 16U, &wide);
        check(cut.stream == greedy_reference(prompt, 120U, false) && cut.mismatches == 0U,
              "cut: B4 windows equal target-only greedy");
        check(cut.stats.gear_rounds[1] == 4U && cut.stats.gear_rounds[2] == 0U && cut.stats.gear_rounds[0] + 4U == cut.stats.rounds,
              "cut: four B8 rounds, then B4");
        // The token budget shortens the last passes of the run, so the counts are bounded from both sides.
        const auto full_cut = 4U * 7U + (cut.stats.rounds - 4U) * 3U;
        check(cut.stats.proposed <= full_cut && cut.stats.proposed + 6U >= full_cut &&
                  cut.stats.gear_limited + 3U >= cut.stats.rounds,
              "cut: three proposals a pass from the fifth round on");
    }
    {
        // Arbitration, prose: every block is rejected at row 0; the owner's own three drafts are right. The owner
        // arm takes the cycles on the first probe and the ids stay the target's.
        constexpr std::size_t generate = 300U;
        const auto reference = greedy_reference(prompt, generate, false);
        Script hard;
        for (int i = 0; i < 400; ++i) hard.wrong_at.push_back(0U);
        Adaptive arm;
        arm.adaptation.enabled = true;
        arm.owner_drafts = 3U;
        Adaptive fixed = arm;
        fixed.adaptation.arbitrate = false;
        for (const bool replay : {false, true}) {
            const auto run = run_speculative(prompt, generate, hard, false, replay, std::nullopt, 8U, &arm);
            check(run.stream == reference && run.mismatches == 0U, "arbiter: a run the owner arm decodes equals target-only greedy");
            check(run.stats.switches == 1U && run.stats.yielded > 4U * run.stats.rounds && run.stats.rounds <= 12U,
                  "arbiter: the owner's drafts hold the cycles of a text the block source misses");
            check(run.stats.yielded <= run.stats.declined && run.stats.foreign >= run.stats.yielded,
                  "arbiter: a yielded cycle is a declined and foreign one");
            const auto stuck = run_speculative(prompt, generate, hard, false, replay, std::nullopt, 8U, &fixed);
            check(stuck.stream == reference && stuck.stats.yielded == 0U && run.ms < 0.5 * stuck.ms,
                  "arbiter: under half the time of the block source alone on that text");
        }
        // Code: every block is right. One probe of the owner, which loses; the block source keeps the cycles.
        const auto code = run_speculative(prompt, generate, Script{}, false, false, std::nullopt, 8U, &arm);
        check(code.stream == reference && code.stats.switches == 0U && code.stats.yielded == 4U && code.stats.arm == "block",
              "arbiter: a text the block source follows costs one probe of four cycles");
        const auto alone = run_speculative(prompt, generate, Script{}, false, false, std::nullopt, 8U, &fixed);
        check(code.ms < 1.08 * alone.ms, "arbiter: that probe costs under 8 % on 300 ids");
        // The text turns easy after four proposals: the probe of the block source wins the cycles back.
        Script turn;
        for (int i = 0; i < 4; ++i) turn.wrong_at.push_back(0U);
        const auto back = run_speculative(prompt, generate, turn, false, false, std::nullopt, 8U, &arm);
        check(back.stream == reference && back.stats.switches == 2U && back.stats.arm == "block",
              "arbiter: a text that turns easy returns to the block source");
        // The text turns hard after twelve: the next probe of the owner takes them.
        Script worse;
        for (int i = 0; i < 12; ++i) worse.wrong_at.push_back(std::nullopt);
        for (int i = 0; i < 400; ++i) worse.wrong_at.push_back(0U);
        const auto away = run_speculative(prompt, 600U, worse, false, false, std::nullopt, 8U, &arm);
        check(away.stream == greedy_reference(prompt, 600U, false) && away.stats.switches == 1U &&
                  away.stats.arm != "block",
              "arbiter: a text that turns hard moves to the owner's drafts");
    }
    {
        // Everything on, through an EOS: gears, arbitration, owner drafts that are wrong every third cycle, mixed
        // rejections, windows of 4, 8 and 16 rows, prefix and replayed commits.
        constexpr std::size_t generate = 400U;
        const auto reference = greedy_reference(prompt, generate, true);
        for (const std::uint32_t rows : {4U, 8U, 16U})
            for (const std::uint32_t every : {0U, 2U, 3U, 5U}) {
                Script script;
                for (std::uint32_t i = 0U; i < 400U; ++i)
                    script.wrong_at.push_back(every != 0U && i % every == 0U ? std::optional<std::uint32_t>(i % 4U)
                                                                             : std::nullopt);
                Adaptive all;
                all.adaptation.enabled = true;
                all.adaptation.burst = burst_policy();
                all.depth = 15U;
                all.owner_drafts = 3U;
                all.owner_wrong_every = 3U;
                const auto run = run_speculative(prompt, generate, script, true, every == 3U, std::nullopt, rows, &all);
                check(run.stream == reference, "adaptive: every gear, arm and window width equals target-only greedy");
                check(run.mismatches == 0U && run.stats.closed.empty() && !run.stats.failed,
                      "adaptive: committed taps are the serial taps");
                check(run.widest < rows, "adaptive: no window exceeds its route");
            }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Pass carry (BlockAdaptation::carry)
struct CarryOps {
    std::uint32_t depth = 15U;
    std::uint32_t next_id = 100U;  // a pass drafts next_id, next_id + 1, ...
    std::uint32_t last_k = 0U;
    unsigned drafts = 0U, accepts = 0U, restarts = 0U;
    [[nodiscard]] bool commit_through(std::uint64_t) { return true; }
    [[nodiscard]] std::string closed() const { return {}; }
    void restart(std::uint32_t, std::uint64_t) { ++restarts; }
    void draft(std::uint32_t k, std::vector<std::uint32_t>& out) {
        ++drafts;
        last_k = k;
        for (std::uint32_t j = 0U; j < k; ++j) out.push_back(next_id + j);
    }
    void accept(std::span<const std::uint32_t>) { ++accepts; }
    [[nodiscard]] std::uint32_t max_depth() const { return depth; }
};

// ids first, first + 1, ..., first + count - 1.
std::vector<std::uint32_t> run_of(std::uint32_t first, std::uint32_t count) {
    std::vector<std::uint32_t> ids;
    for (std::uint32_t j = 0U; j < count; ++j) ids.push_back(first + j);
    return ids;
}

strix::spec::dflash::BlockAdaptation carry_adaptation(bool carry) {
    strix::spec::dflash::BlockAdaptation a;
    a.enabled = true;
    a.arbitrate = false;
    a.burst = burst_policy();
    a.carry = carry;
    return a;
}

// A controller on a 7-id route whose gear a first full window promoted to B16; the next pending id is 107 at 18.
void promote(BlockProposalController<CarryOps>& c) {
    BlockProposal out;
    c.propose(1U, 10U, 7U, out);
    check(out.tokens == run_of(100U, 7U) && c.ops().last_k == 7U && c.carry_waiting() == 0U,
          "carry: a B8 pass drafts what the window takes");
    const auto emitted = run_of(100U, 8U);
    c.committed(BlockCycle{1U, 10U, emitted, 7U, 7U, true});
    check(c.gear_block() == 16U, "carry: a full window promotes the gear to B16");
}

struct ForecastOps : CarryOps {
    std::uint64_t position = 0U;
    std::vector<double> predictions;
    void draft(std::uint32_t k, std::vector<std::uint32_t>& out, strix::spec::DraftSurvivalCalibration* feedback) {
        CarryOps::draft(k, out);
        if (!feedback) return;
        strix::spec::LaneDraftCandidates candidates;
        candidates.count = k;
        candidates.p1.fill(0.6F);
        candidates.p2.fill(0.3F);
        const auto priced = feedback->begin_pass({}, candidates, position);
        predictions.assign(priced.begin(), priced.end());
    }
};

void pass_feedback() {
    using strix::spec::dflash::survival_depth_json;
    auto adaptation = carry_adaptation(true);
    adaptation.survival_feedback = true;
    BlockProposalController<ForecastOps> c(ForecastOps{}, adaptation);
    BlockProposal out;
    c.ops().position = 10U;
    c.propose(1U, 10U, 7U, out);
    const auto cold = out.acceptance;
    check(c.feedback() && cold == c.ops().predictions, "fresh proposal uses the pass confidence");
    check(survival_depth_json(c.feedback()->stats()) == "[]", "no forecast evidence before verification");
    const auto first = run_of(100U, 8U);
    c.committed(BlockCycle{1U, 10U, first, 7U, 7U, true});
    c.ops().position = 18U;
    c.ops().next_id = 200U;
    c.propose(107U, 18U, 7U, out);
    check(out.acceptance[0] > cold[0], "successful rows move a later forecast");
    const auto second = run_of(200U, 8U);
    c.committed(BlockCycle{107U, 18U, second, 7U, 7U, true});
    c.propose(207U, 26U, 7U, out);
    check(out.acceptance.size() == 7U && c.ops().predictions.size() == 15U &&
          std::equal(out.acceptance.begin(), out.acceptance.end(), c.ops().predictions.begin() + 8U),
          "carried rows use the original pass's depth, skipping the pending id");
    const auto third = run_of(208U, 2U);
    c.committed(BlockCycle{207U, 26U, third, 7U, 1U, true});
    check(c.feedback()->stats().reached == 16U && c.feedback()->stats().accepted == 15U,
          "the verified carry teaches its observed prefix only");
    const auto receipt = survival_depth_json(c.feedback()->stats());
    check(receipt.find(R"("depth":1,"reached":2,"accepted":2,"adjusted":1)") != std::string::npos &&
          receipt.find(R"("depth":8,)") == std::string::npos &&
          receipt.find(R"("depth":9,"reached":1,"accepted":1)") != std::string::npos &&
          receipt.find(R"("depth":10,"reached":1,"accepted":0)") != std::string::npos &&
          receipt.find(R"("depth":11,)") == std::string::npos, "receipt skips the pending anchor and untested tail");
    c.begin_sequence();
    c.ops().position = 28U;
    c.propose(209U, 28U, 7U, out);
    check(out.acceptance == cold, "reused lane starts with fresh confidence at the same frontier");
    c.committed(BlockCycle{209U, 28U, third, 2U, 2U, false});
    check(c.feedback()->stats().reached == 16U, "owner cycles do not teach block forecasts");
    check(receipt == survival_depth_json(c.feedback()->stats()), "reuse keeps counts and discards learned state");
    adaptation.survival_feedback = false;
    BlockProposalController<ForecastOps> off(ForecastOps{}, adaptation);
    off.propose(0U, 0U, 7U, out);
    check(!off.feedback() && out.acceptance[0] == off.row_acceptance().at(0U), "off keeps owner estimates");
}

void pass_carry_route_bound() {
    auto adaptation = carry_adaptation(true);
    adaptation.max_block = 8U;
    adaptation.pass_max_block = 16U;
    BlockProposalController<CarryOps> c(CarryOps{}, adaptation);
    promote(c);
    check(c.window_block() == 8U && c.pass_block() == 16U,
          "carry route: the R8 cap leaves the B16 pass available");
    BlockProposal out;
    c.ops().next_id = 200U;
    const auto passes = c.ops().drafts;
    // Even an over-wide request cannot widen this route beyond seven candidates.
    c.propose(107U, 18U, 15U, out);
    check(c.ops().last_k == 15U && c.ops().drafts == passes + 1U && out.tokens == run_of(200U, 7U) &&
              c.stats().gear_rounds[2] == 1U,
          "carry route: one pass drafts 15 ids and cycle one serves only 7");
    auto emitted = run_of(200U, 8U);
    c.committed(BlockCycle{107U, 18U, emitted, 7U, 7U, true});
    check(c.carry_waiting() == 7U, "carry route: the committed first window arms a nonempty tail");
    c.propose(207U, 26U, 7U, out);
    check(out.tokens == run_of(208U, 7U) && c.stats().carried == 1U && c.stats().carried_ids == 7U &&
              c.ops().drafts == passes + 1U && c.stats().gear_rounds[2] == 1U,
          "carry route: cycle two serves the tail with zero extra drafter passes");
    emitted = run_of(208U, 8U);
    c.committed(BlockCycle{207U, 26U, emitted, 7U, 7U, true});
    check(c.carry_waiting() == 0U && c.stats().carry_dropped == 0U,
          "carry route: both windows consume the pass without dropping ids");

    // A separate pass cap has no effect when carry is off.
    adaptation.carry = false;
    BlockProposalController<CarryOps> off(CarryOps{}, adaptation);
    off.propose(1U, 10U, 15U, out);
    check(out.tokens.size() == 7U && off.ops().last_k == 7U && off.gear_block() == 8U,
          "carry route: off retains the R8 pass bound");

    adaptation.carry = true;
    for (const auto cap : {0U, 8U}) {
        adaptation.pass_max_block = cap;
        BlockProposalController<CarryOps> capped(CarryOps{}, adaptation);
        capped.propose(1U, 10U, 7U, out);
        emitted = run_of(100U, 8U);
        capped.committed(BlockCycle{1U, 10U, emitted, 7U, 7U, true});
        capped.propose(107U, 18U, 7U, out);
        check(capped.gear_block() == 8U && capped.ops().last_k == 7U && capped.carry_waiting() == 0U &&
                  capped.stats().gear_rounds[2] == 0U,
              "carry route: inherited and explicit B8 pass caps cannot draft or count B16");
    }
}

void pass_carry_rules() {
    using strix::spec::dflash::RowAcceptance;
    {
        // The rows of a carried cycle are counted at the rows of the pass they were drafted at.
        RowAcceptance rows(15U);
        rows.observe(7U, 2U, 8U);
        check(rows.at(0U) == 0.6 && rows.at(7U) == 0.6 && rows.at(8U) > 0.7 && rows.at(9U) > 0.7 &&
                  rows.at(10U) < 0.5 && rows.at(11U) == 0.6,
              "carry: carried rows are observed at their pass rows");
        rows.observe(7U, 7U, 12U);
        check(rows.at(12U) > 0.7 && rows.at(14U) > 0.7, "carry: rows past the pass are not counted");
    }
    BlockProposal out;
    {
        BlockProposalController<CarryOps> c(CarryOps{}, carry_adaptation(true));
        promote(c);
        // The B16 pass: 15 ids, 7 for the window, 8 waiting (not offered before the window commits).
        c.ops().next_id = 200U;
        c.propose(107U, 18U, 7U, out);
        check(out.tokens == run_of(200U, 7U) && out.acceptance.size() == 7U && c.ops().last_k == 15U &&
                  c.ops().drafts == 2U && c.carry_waiting() == 0U,
              "carry: a B16 pass drafts 15 ids and the window takes 7");
        // Fully accepted and the target's next id is the drafted one: 7 ids wait after it.
        auto emitted = run_of(200U, 8U);
        c.committed(BlockCycle{107U, 18U, emitted, 7U, 7U, true});
        check(c.carry_waiting() == 7U, "carry: a fully accepted window keeps the ids after its next id");
        c.propose(207U, 26U, 7U, out);
        check(out.tokens == run_of(208U, 7U) && out.acceptance.size() == 7U && c.ops().drafts == 2U &&
                  c.ops().restarts == 1U && c.stats().carried == 1U && c.stats().carried_ids == 7U &&
                  c.carry_waiting() == 0U,
              "carry: the next window takes them with no pass and no restart");
        emitted = run_of(208U, 7U);
        emitted.push_back(300U);
        c.committed(BlockCycle{207U, 26U, emitted, 7U, 7U, true});
        check(c.stats().rounds == 3U && c.ops().accepts == 3U && c.stats().proposed == 21U &&
                  c.stats().carry_dropped == 0U && c.carry_waiting() == 0U,
              "carry: the carried cycle is a round of this source and the drafter follows it");
        // The target's next id is not the drafted one: the waiting ids are dropped and the next cycle drafts.
        c.ops().next_id = 400U;
        c.propose(300U, 34U, 7U, out);
        check(c.ops().drafts == 3U && c.ops().last_k == 15U, "carry: the pass after a carried window drafts again");
        emitted = run_of(400U, 7U);
        emitted.push_back(999U);
        c.committed(BlockCycle{300U, 34U, emitted, 7U, 7U, true});
        check(c.carry_waiting() == 0U && c.stats().carry_dropped == 1U, "carry: another next id drops the waiting ids");
        // Another pending id than the one the commit published, and an abandoned cycle: dropped.
        c.ops().next_id = 500U;
        c.propose(999U, 42U, 7U, out);
        emitted = run_of(500U, 8U);
        c.committed(BlockCycle{999U, 42U, emitted, 7U, 7U, true});
        check(c.carry_waiting() == 7U && c.ops().drafts == 4U, "carry: armed again");
        c.ops().next_id = 600U;
        c.propose(5U, 50U, 7U, out);
        check(out.tokens == run_of(600U, 7U) && c.ops().drafts == 5U && c.stats().carry_dropped == 2U &&
                  c.stats().carried == 1U,
              "carry: another pending id drafts again");
        c.abandoned();
        check(c.carry_waiting() == 0U && c.stats().carry_dropped == 3U, "carry: an abandoned cycle drops the waiting ids");
    }
    {
        // A window that did not evaluate or accept every id, and a foreign cycle: dropped.
        for (const int outcome : {0, 1, 2}) {
            BlockProposalController<CarryOps> c(CarryOps{}, carry_adaptation(true));
            promote(c);
            c.ops().next_id = 200U;
            c.propose(107U, 18U, 7U, out);
            if (outcome == 0) {
                const auto emitted = run_of(200U, 4U);  // 3 of 3 evaluated rows accepted: rows 3 .. 6 unverified
                c.committed(BlockCycle{107U, 18U, emitted, 3U, 3U, true});
            } else if (outcome == 1) {
                auto emitted = run_of(200U, 5U);
                emitted.push_back(77U);  // rejected at row 5
                c.committed(BlockCycle{107U, 18U, emitted, 7U, 5U, true});
            } else {
                const auto emitted = run_of(200U, 8U);
                c.committed(BlockCycle{107U, 18U, emitted, 7U, 7U, false});  // not this source's cycle
            }
            check(c.carry_waiting() == 0U && c.stats().carry_dropped == 1U && c.stats().carried == 0U,
                  "carry: only a fully verified and accepted window of this source keeps the waiting ids");
        }
    }
    {
        // A narrower cycle takes part of the waiting ids; the rest waits under the same rule.
        BlockProposalController<CarryOps> c(CarryOps{}, carry_adaptation(true));
        promote(c);
        c.ops().next_id = 200U;
        c.propose(107U, 18U, 7U, out);
        auto emitted = run_of(200U, 8U);
        c.committed(BlockCycle{107U, 18U, emitted, 7U, 7U, true});
        c.propose(207U, 26U, 3U, out);
        check(out.tokens == run_of(208U, 3U) && c.carry_waiting() == 0U, "carry: a narrower cycle takes the leading ids");
        emitted = run_of(208U, 4U);
        c.committed(BlockCycle{207U, 26U, emitted, 3U, 3U, true});
        check(c.carry_waiting() == 3U, "carry: the ids after its next id still wait");
        c.propose(211U, 30U, 7U, out);
        check(out.tokens == run_of(212U, 3U) && c.ops().drafts == 2U && c.stats().carried == 2U &&
                  c.stats().carried_ids == 6U,
              "carry: one pass served three windows");
        check(c.stats().json().find("\"carry\":{\"cycles\":2,\"ids\":6,\"dropped\":0}") != std::string::npos,
              "carry: the record counts the carried cycles");
    }
    {
        // Off (the default), and without the gears: every pass drafts what one window takes.
        BlockProposalController<CarryOps> off(CarryOps{}, carry_adaptation(false));
        promote(off);
        off.propose(107U, 18U, 7U, out);
        check(off.ops().last_k == 7U && out.tokens.size() == 7U && !off.stats().carry &&
                  off.stats().json().find("\"carry\"") == std::string::npos,
              "carry: off, a B16 pass on a 7-id route drafts 7 ids");
        auto ungeared = carry_adaptation(true);
        ungeared.burst.reset();
        BlockProposalController<CarryOps> plain(CarryOps{}, ungeared);
        plain.propose(1U, 10U, 7U, out);
        check(plain.ops().last_k == 7U && !plain.stats().carry, "carry: no gears, no carry");
    }
}

void pass_carry_identity() {
    const auto prompt = prompt_ids();
    Adaptive carry;
    carry.adaptation = carry_adaptation(true);
    carry.depth = 15U;
    Adaptive single = carry;
    single.adaptation.carry = false;
    {
        // A text the drafter follows on the 8-row route: after the B8 pass every B16 pass serves two windows.
        constexpr std::size_t generate = 256U;
        const auto reference = greedy_reference(prompt, generate, false);
        const auto run = run_speculative(prompt, generate, Script{}, false, false, std::nullopt, 8U, &carry);
        const auto route = run_speculative(prompt, generate, Script{}, false, false, std::nullopt, 8U, &single);
        check(run.stream == reference && run.mismatches == 0U && run.stats.closed.empty() && !run.stats.failed,
              "carry: two 8-row windows per B16 pass equal target-only greedy");
        check(run.widest == 7U, "carry: no window exceeds the route");
        check(run.cycles == route.cycles && run.forwards == route.forwards,
              "carry: the same windows as the route without it");
        check(run.stats.carried + 3U >= run.stats.rounds / 2U && run.passes + run.stats.carried == run.stats.rounds &&
                  2U * run.passes <= route.passes + 4U,
              "carry: about half the drafter passes");
        check(run.restarts == 1U && run.stats.foreign == 0U, "carry: the drafter stays in step");
        check(run.ms < route.ms, "carry: less test-clock time than a pass per window");
        check(route.stats.carried == 0U && route.passes == route.stats.rounds, "carry: off, one pass per window");
    }
    {
        // The id the pass expects as the next pending id is wrong, then a row of the second window: identity holds,
        // the first never carries and the second cuts the carried window.
        constexpr std::size_t generate = 200U;
        const auto reference = greedy_reference(prompt, generate, false);
        for (const std::uint32_t wrong : {7U, 9U}) {
            Script script;
            for (int i = 0; i < 400; ++i) script.wrong_at.push_back(wrong);
            const auto run = run_speculative(prompt, generate, script, false, wrong == 9U, std::nullopt, 8U, &carry);
            check(run.stream == reference && run.mismatches == 0U, "carry: a wrong carried id equals target-only greedy");
            if (wrong == 7U)
                check(run.stats.carried == 0U && run.stats.carry_dropped >= 5U,
                      "carry: a wrong next id never carries");
            else
                check(run.stats.carried >= 5U && run.stats.accepted_histogram[1] >= 5U,
                      "carry: a wrong row of the carried window is rejected by the target");
        }
    }
    {
        // Everything on through an EOS on 4- and 8-row routes (a 4-row route never emits the six ids that promote
        // the gear, so there a B8 pass serves two windows): gears, arbitration, owner drafts wrong every third
        // cycle, mixed rejections, prefix and replayed commits.
        constexpr std::size_t generate = 400U;
        const auto reference = greedy_reference(prompt, generate, true);
        for (const std::uint32_t rows : {4U, 8U})
            for (const std::uint32_t every : {0U, 2U, 3U, 5U}) {
                Script script;
                for (std::uint32_t i = 0U; i < 400U; ++i)
                    script.wrong_at.push_back(every != 0U && i % every == 0U ? std::optional<std::uint32_t>(i % 11U)
                                                                             : std::nullopt);
                Adaptive all;
                all.adaptation.enabled = true;
                all.adaptation.burst = burst_policy();
                all.adaptation.carry = true;
                all.depth = 15U;
                all.owner_drafts = 3U;
                all.owner_wrong_every = 3U;
                const auto run = run_speculative(prompt, generate, script, true, every == 3U, std::nullopt, rows, &all);
                check(run.stream == reference, "carry: every gear, arm and route width equals target-only greedy");
                check(run.mismatches == 0U && run.stats.closed.empty() && !run.stats.failed,
                      "carry: committed taps are the serial taps");
                check(run.widest < rows, "carry: no window exceeds its route");
                if (every == 0U) check(run.stats.carried != 0U, "carry: a followed text carries on every route");
            }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Windowed plane
void ledger_window_rules() {
    using Capture = PostMixTapLedger::Capture;
    using strix::spec::dflash::prefill_tap_rows;
    {
        // window 0 is the strict commit.
        PostMixTapLedger l(2U, 64U);
        (void)l.capture(0U, 0U);
        check(!l.commit_through(1U, 0U) && !l.closed().empty(), "window: window 0 keeps the closing commit");
    }
    {
        // An untapped committed row raises the base instead of closing; the plane serves once its held rows cover the
        // drafter's context.
        PostMixTapLedger l(2U, 256U);
        const auto generation = l.generation();
        for (std::uint64_t p = 0U; p < 4U; ++p)
            for (unsigned t = 0U; t < 2U; ++t) (void)l.capture(t, p);
        check(l.commit_through(4U, 8U) && l.base() == 0U && l.serves(4U, 8U), "window: tapped rows are held from 0");
        check(l.generation() == generation, "window: plain commits keep the generation");
        // Rows 4 .. 9 are committed without taps (a restored prefix), 10 .. 11 with taps.
        for (std::uint64_t p = 10U; p < 12U; ++p)
            for (unsigned t = 0U; t < 2U; ++t) (void)l.capture(t, p);
        check(l.commit_through(12U, 8U) && l.closed().empty() && l.base() == 10U, "window: untapped rows raise the base");
        check(l.generation() != generation, "window: a raised base changes the generation");
        check(!l.serves(12U, 8U) && l.serves(12U, 2U), "window: the held rows must cover the context");
        check(!l.serves(11U, 2U), "window: only the committed frontier is served");
        for (std::uint64_t p = 12U; p < 18U; ++p) {
            for (unsigned t = 0U; t < 2U; ++t) (void)l.capture(t, p);
            check(l.commit_through(p + 1U, 8U), "window: serial rows commit");
            check(l.serves(p + 1U, 8U) == (p + 1U >= 18U), "window: served from the first anchor the held rows cover");
        }
        // A partly tapped row is not held.
        (void)l.capture(0U, 18U);
        for (unsigned t = 0U; t < 2U; ++t) (void)l.capture(t, 19U);
        check(l.commit_through(20U, 8U) && l.base() == 19U, "window: a partly tapped row is not held");
        // A commit behind the frontier (a restored prefix, no row computed) rewinds and keeps the rows before it.
        const auto resumed = l.generation();
        check(l.commit_through(19U, 8U) && l.closed().empty() && l.committed() == 19U && l.base() == 19U &&
              l.generation() != resumed, "window: a commit behind the frontier rewinds without closing");
        for (unsigned t = 0U; t < 2U; ++t) (void)l.capture(t, 19U);
        check(l.commit_through(20U, 8U) && l.base() == 19U, "window: the resumed row is held again");
        // A rewind below the base lowers it; position 0 restarts.
        const auto before = l.generation();
        check(l.capture(0U, 5U) == Capture::store && l.committed() == 5U && l.base() == 5U && l.generation() != before,
              "window: a rewind below the base holds nothing below the resumed row");
        check(l.capture(0U, 0U) == Capture::restart && l.base() == 0U && l.committed() == 0U,
              "window: position 0 starts a new sequence");
        check(PostMixTapLedger::window_floor(100U, 8U) == 92U && PostMixTapLedger::window_floor(5U, 8U) == 0U &&
              PostMixTapLedger::window_floor(100U, 0U) == 0U, "window: the floor of an anchor's context");
    }
    {
        const auto all = prefill_tap_rows(0U, 64U, 2048U);
        check(all.first == 0U && !all.sequence_start, "prefill rows: a block inside the context taps every row");
        const auto first = prefill_tap_rows(0U, 4096U, 2048U);
        check(first.first == 2048U && first.sequence_start, "prefill rows: the first block also taps the sequence start");
        const auto later = prefill_tap_rows(4096U, 4096U, 2048U);
        check(later.first == 2048U && !later.sequence_start, "prefill rows: a later block taps its last rows");
        const auto whole = prefill_tap_rows(0U, 16384U, 0U);
        check(whole.first == 0U && !whole.sequence_start, "prefill rows: keep 0 taps every row");
    }
    // A tiled prompt of `prompt` rows in blocks of `block` rows followed by a serial suffix (the rows past the last
    // whole block), tapped as prefill_tap_rows says, layer-major inside a block: the plane serves the first anchor
    // after the prompt and every anchor after it, and holds no more than the drafter's context plus one block's rows.
    const std::uint64_t window = 2048U;
    for (const std::uint64_t block : {64ULL, 256ULL, 4096ULL, 16384ULL})
        for (const std::uint64_t prompt : {16ULL, 63ULL, 64ULL, 65ULL, 255ULL, 256ULL, 300ULL, 2047ULL, 2048ULL, 2049ULL,
                                           4096ULL, 5000ULL, 16384ULL, 32768ULL, 40000ULL, 131072ULL, 1048576ULL}) {
            PostMixTapLedger l(5U, 1048576U + 64U);
            std::uint64_t stored = 0U;
            std::uint64_t at = 0U;
            for (; at + block <= prompt; at += block) {
                const auto rows = prefill_tap_rows(at, static_cast<std::uint32_t>(block), window);
                for (unsigned t = 0U; t < 5U; ++t) {
                    if (rows.sequence_start) (void)l.capture(t, at), ++stored;
                    for (std::uint64_t r = rows.first; r < block; ++r) (void)l.capture(t, at + r), ++stored;
                }
            }
            for (; at < prompt; ++at)
                for (unsigned t = 0U; t < 5U; ++t) (void)l.capture(t, at), ++stored;
            const bool ok = l.commit_through(prompt, window) && l.closed().empty() && l.serves(prompt, window);
            if (!ok) std::fprintf(stderr, "  block %llu prompt %llu base %llu\n", static_cast<unsigned long long>(block),
                                  static_cast<unsigned long long>(prompt), static_cast<unsigned long long>(l.base()));
            check(ok, "prefill rows: the plane serves the first anchor after a tiled prompt");
            check(stored <= 5U * (prompt / block + 1U) * (std::min(block, window) + 1U) + 5U * block,
                  "prefill rows: a block stores at most its last context rows");
            // Generated rows keep it served.
            for (std::uint64_t p = prompt; p < prompt + 4U; ++p) {
                for (unsigned t = 0U; t < 5U; ++t) (void)l.capture(t, p);
                check(l.commit_through(p + 1U, window) && l.serves(p + 1U, window), "prefill rows: generated rows keep it served");
            }
        }
}

// ---------------------------------------------------------------------------------------------------------------
// Optional controller operations
struct HookOps {
    unsigned sequences = 0U;
    void begin_sequence() noexcept { ++sequences; }
    std::vector<std::uint32_t> fed;        // committed_ids, in order
    std::vector<std::uint64_t> fed_at;
    unsigned rounds = 0U;
    double last_ms = -1.0;
    std::uint32_t last_verified = 0U;
    bool fail_ids = false;
    [[nodiscard]] bool commit_through(std::uint64_t) { return true; }
    [[nodiscard]] std::string closed() const { return {}; }
    void restart(std::uint32_t, std::uint64_t) {}
    void draft(std::uint32_t depth, std::vector<std::uint32_t>& out) { out.assign(depth, 5U); }
    void accept(std::span<const std::uint32_t>) {}
    [[nodiscard]] std::uint32_t max_depth() const { return 7U; }
    void committed_ids(std::uint64_t position, std::span<const std::uint32_t> ids) {
        if (fail_ids) throw std::runtime_error("feed");
        fed.insert(fed.end(), ids.begin(), ids.end());
        fed_at.push_back(position);
    }
    void round(const BlockCycle& cycle, double ms) {
        ++rounds;
        last_ms = ms;
        last_verified = cycle.verified;
    }
};

void controller_hooks() {
    BlockProposalController<HookOps> c(HookOps{});
    c.begin_sequence();
    check(c.ops().sequences == 1U, "sequence: a served lane resets the target's tap ledger before prefill");
    BlockProposal out;
    // A foreign cycle reports its ids and no round.
    const std::vector<std::uint32_t> foreign{11U, 12U};
    c.committed(BlockCycle{1U, 8U, foreign, 2U, 1U, false});
    check(c.ops().fed == foreign && c.ops().fed_at == std::vector<std::uint64_t>{8U} && c.ops().rounds == 0U,
          "hooks: a foreign cycle feeds its ids and prices no round");
    // A cycle the controller drafted reports both, the round with a non-negative wall.
    c.propose(12U, 10U, 3U, out);
    check(out.tokens.size() == 3U, "hooks: a proposal");
    const std::vector<std::uint32_t> ours{5U, 5U, 9U};
    c.committed(BlockCycle{12U, 10U, ours, 3U, 2U, true});
    check(c.ops().fed.size() == 5U && c.ops().fed_at.back() == 10U, "hooks: its own cycle feeds its ids");
    check(c.ops().rounds == 1U && c.ops().last_ms >= 0.0 && c.ops().last_verified == 3U && c.stats().rounds == 1U,
          "hooks: its own cycle prices one round");
    // A failing operation stops the source; the target's cycle is never thrown into.
    BlockProposalController<HookOps> f(HookOps{});
    f.ops().fail_ids = true;
    f.committed(BlockCycle{1U, 8U, foreign, 2U, 1U, false});
    check(f.stats().failed && !f.stats().closed.empty(), "hooks: a failing operation stops the source");
    f.propose(12U, 10U, 3U, out);
    check(out.tokens.empty(), "hooks: a stopped source proposes nothing");
}

// A new request never inherits the previous request's arm, gear or acceptance: after an abandoned cycle (whose
// request ends there) and at an explicit sequence start, also when the next request begins at the position the
// previous one ended, where the position rule of propose() sees one continuing sequence.
void adaptive_sequence_reset() {
    using Mode = strix::spec::dflash::SourceArbiter::Mode;
    strix::spec::dflash::BlockAdaptation adaptation;
    adaptation.enabled = true;
    adaptation.burst = burst_policy();
    adaptation.warm_rounds = 6U;  // the gear reaches B4 (fourth short round) before the owner's first probe
    enum class Start { continued, abandoned, sequence };
    for (const auto start : {Start::continued, Start::abandoned, Start::sequence}) {
        BlockProposalController<HookOps> c(HookOps{}, adaptation);
        double now = 1000.0;
        c.set_clock([&now] { return now; });
        BlockProposal out;
        std::uint64_t position = 100U;
        const std::vector<std::uint32_t> one{9U}, four{9U, 9U, 9U, 9U};
        // Every block is rejected at row 0 (1 id a cycle); the owner's own drafts publish 4 ids in the same time.
        for (unsigned cycle = 0U; cycle < 40U; ++cycle) {
            if (c.gear_block() == 4U && c.arbiter()->mode() == Mode::owner) break;
            c.propose(9U, position, 7U, out);
            const bool ours = !out.tokens.empty();
            const auto& emitted = ours ? one : four;
            now += 1.0;
            c.committed(BlockCycle{9U, position, emitted, static_cast<std::uint32_t>(out.tokens.size()), 0U, ours});
            position += emitted.size();
        }
        check(c.gear_block() == 4U && c.arbiter()->mode() == Mode::owner && c.row_acceptance().at(0U) < 0.3 &&
                  c.stats().arm == "owner",
              "sequence: a text the block source misses ends in B4 with the owner's arm and a low acceptance");
        if (start == Start::abandoned) c.abandoned();
        if (start == Start::sequence) c.begin_sequence();
        const auto restarts = c.stats().restarts;
        // The next proposal is asked exactly where the last commit ended.
        c.propose(9U, position, 7U, out);
        if (start == Start::continued) {
            check(out.tokens.empty() && c.gear_block() == 4U && c.arbiter()->mode() == Mode::owner,
                  "sequence: the same sequence keeps what it learned");
            continue;
        }
        const char* const what = start == Start::abandoned
            ? "sequence: an abandoned cycle forgets the arm, the gear and the acceptance"
            : "sequence: a new sequence at the old end forgets the arm, the gear and the acceptance";
        check(c.arbiter()->mode() == Mode::block && c.gear_block() == 8U && c.stats().arm == "block" &&
                  c.stats().block_tokens_per_ms == 0.0 && c.stats().owner_tokens_per_ms == 0.0,
              what);
        check(out.tokens.size() == 7U && out.acceptance.size() == 7U && out.acceptance[0] > 0.599 &&
                  out.acceptance[0] < 0.601 && out.acceptance[6] > 0.599 && out.acceptance[6] < 0.601,
              "sequence: its first proposal has the B8 depth at the prior acceptance");
        check(c.stats().restarts == restarts + 1U, "sequence: the drafter restarts at its anchor");
        // The fresh arbiter warms up again: the six rounds of this sequence all go to the block source.
        for (unsigned round = 0U; round < 5U; ++round) {
            now += 1.0;
            c.committed(BlockCycle{9U, position, four, 7U, 3U, true});
            position += four.size();
            c.propose(9U, position, 7U, out);
            check(!out.tokens.empty(), "sequence: the block source keeps its warm rounds");
        }
    }
    // Off: nothing adaptive exists, and both calls leave the fixed-prior acceptance as it was.
    BlockProposalController<HookOps> off(HookOps{});
    BlockProposal out;
    off.propose(9U, 10U, 7U, out);
    const std::vector<std::uint32_t> one{9U};
    off.committed(BlockCycle{9U, 10U, one, 7U, 0U, true});
    const auto learned = off.row_acceptance().at(0U);
    off.abandoned();
    off.begin_sequence();
    check(learned < 0.6 && off.row_acceptance().at(0U) == learned && off.arbiter() == nullptr && off.gear_block() == 0U,
          "sequence: without the adaptive width the incumbent acceptance is kept");
}

void sampling_transition() {
    struct Source {
        double temperature = 0;
        std::uint64_t key = 0;
        bool sampling(double t, std::uint64_t seed) { temperature = t; key = seed; return true; }
        bool sampled() const { return temperature > 0; }
        unsigned max_depth() const { return 7; }
        bool commit_through(std::uint64_t) { return true; }
        std::string closed() const { return {}; }
        void restart(unsigned, std::uint64_t) {}
        void accept(std::span<const unsigned>) {}
        void draft(unsigned count, std::vector<unsigned>& ids, strix::spec::DraftSurvivalCalibration*) {
            ids.assign(count, 7U);
        }
        BlockProposal draft_exact(unsigned count, std::uint64_t first) {
            BlockProposal out;
            for (unsigned r = 0; r < count; ++r) {
                out.tokens.push_back(static_cast<unsigned>((key >> 32) + first + r));
                out.acceptance.push_back(0.75);
                out.q.emplace_back(out.tokens.back());
            }
            return out;
        }
    };
    BlockProposalController controller(Source{});
    strix::spec::BlockProposer& binding = controller;
    BlockProposal out;
    for (double t : {0.0, 0.6, 1.0, 0.0}) {
        binding.begin_sequence();
        check(binding.sampling(t, 3ULL << 32), "sampling mode admitted");
        binding.propose(1, 16, 7, out);
        check(out.tokens.size() == 7 && out.acceptance.size() == 7, "full width transition");
        if (t > 0)
            check(out.q.size() == 7 && out.tokens.back() == 26 && out.q.back().mass(26) &&
                  out.acceptance.front() == 0.75, "counter key, anchor and aligned laws");
        else check(out.q.empty() && out.tokens.front() == 7, "greedy restored without laws");
    }
}

}  // namespace

int main() {
    sampling_transition();
    ledger_rules();
    ledger_window_rules();
    producer_fence_rules();
    controller_rules();
    controller_hooks();
    identity_switching_arms();
    identity_rejection_positions();
    identity_full_blocks();
    identity_eos_and_narrow_windows();
    identity_closed_plane();
    adaptive_acceptance();
    adaptive_arbiter();
    adaptive_identity();
    adaptive_sequence_reset();
    pass_feedback();
    pass_carry_route_bound();
    pass_carry_rules();
    pass_carry_identity();
    if (failures != 0) {
        std::fprintf(stderr, "dflash block verify tests: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("PASS dflash block verify tests\n");
    return 0;
}
