// MiniMax served decode on the shared multi-request decoder (src/minimax/serve/minimax_cohort.hpp), on the host.
// Invariants:
// - Pair: CohortDecoder -> ReplicatedCohort (rank 0) / follow_cohort (rank 1) -> FixedKvCohort -> the MiniMax decoder
//   over a fake engine with the engine's call surface; both ranks share ONE in-process exchange (the replica link and
//   the engine's own collective calls, as Engine::exchange_bytes carries both). For N = 1, 2, 4, 8 concurrent greedy
//   requests every request's ids equal its solo run, rank 1's engine makes exactly rank 0's calls (prefill / step
//   rows, sampling) in the same order, and each decode round is ONE engine step of one row per live lane.
// - Sampled lanes: the pair's vocabulary-slice sampling gives each sampled request the ids of its single-rank run
//   alone (rank 0 decides on both slices), beside greedy lanes.
// - Windows (single rank): drafts of several lanes verified in ONE engine step; positional commit / discard keep every
//   request's ids equal to its solo run while some drafts are rejected.
// - Drafts on the pair (the route's default speculation): lookup windows and device drafter blocks (a two-rank call
//   from the lane's pending token) for C = 1, 2, 4, 8 keep every request's ids equal to its solo run, rank 1 makes the
//   same engine calls (drafts, taps and context retires included), and drafts are accepted; with the auto cap of one
//   context, a second admission retires the first.
// - Context: a request runs to the private lead's context end (capacity - prompt ids, finish "context").
// - Admission hooks: named sessions, oversize prompts and unagreed sampling are refused; prepare sets context_tokens.
#include "minimax/serve/minimax_cohort.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <iostream>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace sv = strix::serve;
namespace sd = strix::dist;
namespace mc = strix::minimax::serve::cohort;
namespace mm = strix::minimax::engine;

namespace {
int failures = 0;
void check(bool value, const std::string& label) {
    if (!value) {
        ++failures;
        std::cerr << "FAIL: " << label << '\n';
    }
}

// Two-sided in-process exchange (Engine::exchange_bytes between the ranks): each side posts its message and takes
// the peer's; different sizes fail as a broken pair would.
struct Pipe {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::vector<std::byte>> q[2];
    bool aborted = false;
    void exchange(int rank, std::span<const std::byte> out, std::span<std::byte> in) {
        std::unique_lock lock(m);
        if (aborted) throw std::runtime_error("pipe: aborted");
        q[1 - rank].emplace_back(out.begin(), out.end());
        cv.notify_all();
        if (!cv.wait_for(lock, std::chrono::seconds(20), [&] { return aborted || !q[rank].empty(); }))
            throw std::runtime_error("pipe: the peer never exchanged");
        if (aborted) throw std::runtime_error("pipe: aborted");
        auto got = std::move(q[rank].front());
        q[rank].pop_front();
        if (got.size() != in.size()) throw std::runtime_error("pipe: the ranks exchanged different sizes");
        std::memcpy(in.data(), got.data(), got.size());
    }
    void abort() {
        std::lock_guard lock(m);
        aborted = true;
        cv.notify_all();
    }
};

constexpr std::uint32_t kVocab = 64;   // even: rank 0 holds [0, 32), rank 1 [32, 64)
constexpr std::uint32_t kSlots = 8;

// The model: a row's greedy id depends on the two tokens up to its position and the position (so drafts from the
// context are often right and sometimes wrong); its logits on the same, per vocabulary id.
std::uint32_t greedy_at(const std::vector<std::uint32_t>& c, std::uint64_t p) {
    const std::uint32_t prev = p > 0U ? c[p - 1U] : 0U;
    return (5U * c[p] + (prev & 1U) + 3U + (p % 11U == 0U ? 1U : 0U)) % 16U;  // short cycles: drafts mostly hold
}
float logit_at(const std::vector<std::uint32_t>& c, std::uint64_t p, std::uint32_t v) {
    const std::uint64_t prev = p > 0U ? c[p - 1U] : 0U;
    std::uint64_t h = (c[p] * 1315423911ULL) ^ (prev * 2654435761ULL) ^ (p * 97ULL) ^ (v * 40503ULL);
    h ^= h >> 13;
    h *= 0x9E3779B97F4A7C15ULL;
    h ^= h >> 29;
    return static_cast<float>(h % 1000U) / 125.0F;
}

// The engine's call surface (prefill / step / sampling / control channel). Each forward call is collective: both ranks
// exchange a digest of the call over the shared pipe and must agree, as the real forward's own exchanges keep them in
// step. Writes are positional: a slot's cache holds the token at each position, rejected rows are overwritten later.
struct FakeEngine {
    FakeEngine() = default;
    FakeEngine(int rank_, bool paired_, Pipe* pipe_, std::uint64_t cap_)
        : rank(rank_), paired(paired_), pipe(pipe_), cap(cap_) {}
    int rank = 0;
    bool paired = false;
    Pipe* pipe = nullptr;
    std::uint64_t cap = 256;
    std::vector<std::vector<std::uint32_t>> cache = std::vector<std::vector<std::uint32_t>>(kSlots);
    std::vector<std::string> trace;      // forward and sampling calls with their arguments
    std::vector<std::uint32_t> step_rows;  // rows of each step
    std::vector<std::pair<std::uint32_t, std::uint64_t>> last;  // (slot, position) of the last call's rows
    std::vector<float> slice;
    bool mismatch = false;
    bool has_drafter = false;  // a DSpark drafter is loaded
    bool taps = false;         // the engine's draft taps
    std::uint64_t device_kept = 0;  // device draft rows a step verified correct
    std::vector<std::uint64_t> draft_pos = std::vector<std::uint64_t>(kSlots, 0U);
    std::vector<std::vector<std::uint32_t>> draft_tokens = std::vector<std::vector<std::uint32_t>>(kSlots);

    std::uint32_t slots() const { return kSlots; }
    bool drafter() const { return has_drafter; }
    void set_taps(bool on) {
        taps = on;
        trace.push_back(std::string("T ") + (on ? "1" : "0"));
    }
    void retire(std::uint32_t mask) { trace.push_back("X " + std::to_string(mask)); }
    // The drafter's block from the anchor at pos: the greedy chain, wrong where (position % 6) == 5. A two-rank call.
    void draft(std::uint32_t slot, std::uint32_t anchor, std::uint64_t pos, std::vector<std::uint32_t>& tokens,
               std::vector<double>& probability) {
        if (!has_drafter || !taps) throw std::logic_error("fake engine: a draft without the drafter's taps");
        collective("D " + std::to_string(slot) + " " + std::to_string(anchor) + "@" + std::to_string(pos));
        auto c = cache.at(slot);
        c.resize(cap, 0U);
        c[pos] = anchor;
        tokens.clear();
        probability.clear();
        for (std::uint64_t i = 0; i < 7U && pos + i + 1U < cap; ++i) {
            std::uint32_t t = greedy_at(c, pos + i);
            if ((pos + i) % 6U == 5U) t = (t + 1U) % 16U;
            c[pos + i + 1U] = t;
            tokens.push_back(t);
            probability.push_back(0.8);
        }
        draft_pos[slot] = pos;
        draft_tokens[slot] = tokens;
    }
    void exchange_bytes(const void* out, void* in, std::size_t bytes) {
        pipe->exchange(rank, std::span(static_cast<const std::byte*>(out), bytes),
                       std::span(static_cast<std::byte*>(in), bytes));
    }
    void abort(const std::string&) {
        if (pipe != nullptr) pipe->abort();
    }
    void collective(const std::string& call) {
        trace.push_back(call);
        if (!paired) return;
        std::uint64_t mine = 1469598103934665603ULL, theirs = 0;
        for (const char ch : call) mine = (mine ^ static_cast<unsigned char>(ch)) * 1099511628211ULL;
        exchange_bytes(&mine, &theirs, sizeof mine);
        if (mine != theirs) mismatch = true;
    }
    void write(std::uint32_t slot, std::uint64_t pos, std::uint32_t token) {
        if (slot >= kSlots || pos >= cap) throw std::out_of_range("fake engine: row outside the slot");
        auto& c = cache[slot];
        if (c.size() < cap) c.resize(cap, 0U);
        c[pos] = token;
    }
    std::uint32_t prefill(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0, bool context) {
        if (context && (!has_drafter || !taps)) throw std::logic_error("fake engine: a drafter context without taps");
        std::string call = "P " + std::to_string(slot) + " " + std::to_string(pos0) + (context ? " c" : "");
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            write(slot, pos0 + i, tokens[i]);
            call += " " + std::to_string(tokens[i]);
        }
        collective(call);
        const std::uint64_t p = pos0 + tokens.size() - 1U;
        last = {{slot, p}};
        return greedy_at(cache[slot], p);
    }
    std::vector<std::uint32_t> step(std::span<const mm::Row> rows, std::uint32_t append) {
        if (rows.empty() || rows.size() > 8U) throw std::logic_error("fake engine: a step holds 1 .. 8 rows");
        if (append != 0U && (!has_drafter || !taps)) throw std::logic_error("fake engine: context appends without taps");
        std::string call = append != 0U ? "S/" + std::to_string(append) : "S";
        for (std::size_t i = 0; i < rows.size(); ++i) {
            for (std::size_t j = 0; j < i; ++j)  // a slot's rows: adjacent, consecutive ascending positions
                if (rows[j].slot == rows[i].slot &&
                    (rows[i - 1U].slot != rows[i].slot || rows[i - 1U].pos + 1U != rows[i].pos))
                    throw std::logic_error("fake engine: a slot's rows must be consecutive");
            write(rows[i].slot, rows[i].pos, rows[i].token);
            call += " " + std::to_string(rows[i].slot) + ":" + std::to_string(rows[i].token) + "@" +
                    std::to_string(rows[i].pos);
        }
        collective(call);
        step_rows.push_back(static_cast<std::uint32_t>(rows.size()));
        last.clear();
        std::vector<std::uint32_t> next;
        for (const auto& r : rows) {
            last.emplace_back(r.slot, r.pos);
            next.push_back(greedy_at(cache[r.slot], r.pos));
        }
        // device draft rows verified correct: the slot's window carries the block after the anchor row and each
        // drafted id is the previous row's pick
        for (std::size_t i = 0; i < rows.size(); ++i) {
            auto& d = draft_tokens[rows[i].slot];
            if (d.empty() || rows[i].pos != draft_pos[rows[i].slot]) continue;
            for (std::size_t k = 0; k < d.size() && i + k + 1U < rows.size(); ++k) {
                const auto& r = rows[i + k + 1U];
                if (r.slot != rows[i].slot || r.token != d[k] || next[i + k] != d[k]) break;
                ++device_kept;
            }
            d.clear();
        }
        return next;
    }
    void sample_outputs(std::size_t rows, std::uint32_t mask, std::span<const sv::PairSamplingRow> choices,
                        std::span<std::uint32_t> out) {
        trace.push_back("R " + std::to_string(rows) + " " + std::to_string(mask));
        if (rows != last.size()) throw std::logic_error("fake engine: sampled rows differ from the last call");
        const std::uint32_t lo = paired && rank == 1 ? kVocab / 2U : 0U;
        const std::uint32_t hi = paired && rank == 0 ? kVocab / 2U : kVocab;
        sv::sample_pair_rows(mask, rank == 0, paired ? kVocab / 2U : 0U, kVocab, choices, out,
            [&](std::size_t row) {
                slice.clear();
                const auto [slot, p] = last.at(row);
                for (std::uint32_t v = lo; v < hi; ++v) slice.push_back(logit_at(cache[slot], p, v));
                return std::span<const float>(slice);
            },
            [&](std::span<const float> send, std::span<float> receive) {
                exchange_bytes(send.data(), receive.data(), send.size_bytes());
            });
    }
};

// The request alone, greedy, as the command line runs it: prefill, then one row per step.
std::vector<std::uint32_t> solo_greedy(const sv::CohortRequest& r, std::uint64_t cap) {
    std::vector<std::uint32_t> c(cap, 0U);
    std::copy(r.prompt.begin(), r.prompt.end(), c.begin());
    std::uint64_t pos = r.prompt.size() - 1U;
    std::vector<std::uint32_t> ids{greedy_at(c, pos)};
    const std::uint64_t limit = std::min<std::uint64_t>(r.max_tokens, cap - r.prompt.size());
    while (ids.size() < limit && std::find(r.stop.begin(), r.stop.end(), ids.back()) == r.stop.end()) {
        c[++pos] = ids.back();
        ids.push_back(greedy_at(c, pos));
    }
    return ids;
}

std::vector<sv::CohortRequest> requests(std::uint32_t n, std::uint32_t sampled_every = 0, bool stops = true) {
    std::vector<sv::CohortRequest> out;
    for (std::uint32_t i = 0; i < n; ++i) {
        sv::CohortRequest r;
        r.id = i + 1U;
        r.prompt = {3U + i, 17U, 5U, 3U + i, 17U, 5U, 9U + (i % 3U), 2U * i + 1U};
        r.prompt.resize(8U + 3U * i, 11U + i);
        r.max_tokens = stops ? 24U + 5U * i : 40U + 5U * i;
        if (stops && i % 3U == 2U) r.stop = {13U};
        if (sampled_every != 0U && i % sampled_every == 1U) {
            r.sampling.temperature = 0.8F;
            r.sampling.seed = 100U + i;
        }
        out.push_back(r);
    }
    return out;
}

mc::Options opts(std::uint64_t cap, bool sampling, std::uint32_t inflight = 0, bool taps_always = false) {
    mc::Options o;
    o.capacity = cap;
    o.sampling = sampling;
    o.drafter_inflight = inflight;
    o.taps_always = taps_always;
    return o;
}

struct Run {
    std::vector<sv::CohortResult> results;  // by request id - 1
    FakeEngine rank0, rank1;
    std::string follower_error;
    std::uint64_t steps = 0;
};

void collect(sv::CohortDecoder& decoder, std::vector<sv::CohortResult>& results) {
    decoder.run();
    for (auto& r : decoder.take_finished()) {
        if (results.size() < r.id) results.resize(r.id);
        results[r.id - 1U] = std::move(r);
    }
}

// Both ranks through the production assembly (make_lead / follow) over one pipe.
void run_pair(Run& run, const std::vector<sv::CohortRequest>& reqs, const mc::Options& options, bool windows = false) {
    const std::uint64_t cap = options.capacity;
    Pipe pipe;
    run.rank0 = FakeEngine(0, true, &pipe, cap);
    run.rank1 = FakeEngine(1, true, &pipe, cap);
    run.rank0.has_drafter = run.rank1.has_drafter = options.drafter_inflight != 0U;
    run.rank0.taps = run.rank1.taps = options.taps_always;
    std::thread follower([&] {
        try {
            (void)mc::follow(run.rank1, run.rank1, kSlots, options);
        } catch (const std::exception& e) {
            run.follower_error = e.what();
        }
    });
    try {
        auto lead = mc::make_lead(run.rank0, run.rank0, kSlots, options);
        sv::CohortDecoder decoder(*lead.replica, mc::config(cap, windows));
        for (const auto& r : reqs) decoder.submit(r);
        collect(decoder, run.results);
        run.steps = decoder.steps();
        lead.close();
    } catch (const std::exception& e) {
        check(false, std::string("pair run threw: ") + e.what());
        pipe.abort();
    }
    follower.join();
}

// One rank alone (no follower slice: rank 0 holds the whole vocabulary).
std::vector<sv::CohortResult> run_single(FakeEngine& engine, const std::vector<sv::CohortRequest>& reqs, bool windows,
                                         std::uint64_t cap = 256) {
    engine = FakeEngine(0, false, nullptr, cap);
    auto backend = mc::make_backend(engine, kSlots, opts(cap, true));
    sv::CohortDecoder decoder(*backend, mc::config(cap, windows));
    for (const auto& r : reqs) decoder.submit(r);
    std::vector<sv::CohortResult> results;
    collect(decoder, results);
    return results;
}

void pair_greedy() {
    for (const std::uint32_t n : {1U, 2U, 4U, 8U}) {
        const auto reqs = requests(n, 0U, false);  // no early stop: every lane overlaps the last admission
        Run run;
        run_pair(run, reqs, opts(256, false));
        const std::string tag = "pair C" + std::to_string(n) + ": ";
        check(run.follower_error.empty(), tag + "rank 1 ended cleanly (" + run.follower_error + ")");
        check(run.results.size() == n, tag + "every request finished");
        for (std::size_t i = 0; i < std::min<std::size_t>(n, run.results.size()); ++i) {
            const auto& r = run.results[i];
            check(r.error.empty() && r.first_from_prefill, tag + "request " + std::to_string(i + 1) + " ran on the "
                                                                   "emits-first prefill");
            check(r.ids == solo_greedy(reqs[i], 256), tag + "request " + std::to_string(i + 1) + " ids == solo");
        }
        check(!run.rank0.trace.empty() && run.rank1.trace == run.rank0.trace,
              tag + "rank 1's engine makes rank 0's calls in order");
        check(!run.rank0.mismatch && !run.rank1.mismatch, tag + "every collective call agreed");
        const auto widest = *std::max_element(run.rank0.step_rows.begin(), run.rank0.step_rows.end());
        check(widest == n, tag + "a round of N live lanes is ONE step of N rows");
        const auto prefills = std::count_if(run.rank0.trace.begin(), run.rank0.trace.end(),
                                            [](const std::string& t) { return t[0] == 'P'; });
        check(prefills == static_cast<std::ptrdiff_t>(n), tag + "one prefill call per request (whole prompt)");
        std::uint64_t rows = 0;
        for (const auto x : run.rank0.step_rows) rows += x;
        std::uint64_t decoded = 0;
        for (const auto& r : run.results) decoded += r.ids.size() - 1U;
        check(rows == decoded, tag + "no extra rows: one row per emitted id after the first");
    }
}

void pair_sampled() {
    const auto reqs = requests(6, 2);  // requests 2, 4, 6 sampled
    Run run;
    run_pair(run, reqs, opts(256, true));
    check(run.follower_error.empty(), "pair sampled: rank 1 ended cleanly (" + run.follower_error + ")");
    check(run.rank1.trace == run.rank0.trace && !run.rank0.mismatch, "pair sampled: rank 1 mirrors rank 0's calls");
    check(std::count_if(run.rank0.trace.begin(), run.rank0.trace.end(),
                        [](const std::string& t) { return t[0] == 'R'; }) > 0,
          "pair sampled: sampled rows went through the pair slice exchange");
    for (std::size_t i = 0; i < reqs.size() && i < run.results.size(); ++i) {
        FakeEngine alone;
        const auto solo = run_single(alone, {reqs[i]}, false);
        check(!solo.empty() && solo.back().ids == run.results[i].ids && run.results[i].error.empty(),
              "pair sampled: request " + std::to_string(i + 1) + " ids == its single-rank run alone");
        if (reqs[i].sampling.temperature == 0.0F)
            check(run.results[i].ids == solo_greedy(reqs[i], 256),
                  "pair sampled: greedy request " + std::to_string(i + 1) + " ids == solo");
    }
}

void single_windows() {
    const auto reqs = requests(4);
    FakeEngine engine;
    const auto results = run_single(engine, reqs, true);
    std::uint64_t drafted = 0, accepted = 0;
    for (std::size_t i = 0; i < reqs.size(); ++i) {
        check(i < results.size() && results[i].ids == solo_greedy(reqs[i], 256),
              "windows: request " + std::to_string(i + 1) + " ids == solo");
        if (i < results.size()) drafted += results[i].drafted, accepted += results[i].accepted;
    }
    const bool multi = std::any_of(engine.trace.begin(), engine.trace.end(), [](const std::string& t) {
        if (t[0] != 'S') return false;
        // a step carrying two rows of one slot (a draft window) beside another slot's row
        std::vector<std::string> slots;
        for (std::size_t at = 2; at < t.size();) {
            const auto colon = t.find(':', at);
            slots.push_back(t.substr(at, colon - at));
            const auto space = t.find(' ', colon);
            at = space == std::string::npos ? t.size() : space + 1U;
        }
        std::vector<std::string> unique = slots;
        std::sort(unique.begin(), unique.end());
        unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
        return unique.size() >= 2U && unique.size() < slots.size();
    });
    check(drafted > 0U && accepted > 0U, "windows: context drafts were verified and kept");
    check(accepted < drafted, "windows: some drafts were rejected (positional discard exercised)");
    check(multi, "windows: one engine step verified a window beside another lane");
}

// The route's default speculation on the pair: lookup windows and the device drafter's blocks (drafter contexts for every
// live lane, as --dspark on with --dspark-inflight 8), then the auto cap (one context while one request is live).
void pair_drafts() {
    for (const std::uint32_t n : {1U, 2U, 4U, 8U}) {
        auto reqs = requests(n);
        for (auto& r : reqs) r.traits = {1U};
        Run run;
        run_pair(run, reqs, opts(256, false, kSlots), true);
        const std::string tag = "pair drafts C" + std::to_string(n) + ": ";
        check(run.follower_error.empty(), tag + "rank 1 ended cleanly (" + run.follower_error + ")");
        check(run.results.size() == n, tag + "every request finished");
        std::uint64_t drafted = 0, accepted = 0;
        for (std::size_t i = 0; i < std::min<std::size_t>(n, run.results.size()); ++i) {
            const auto& r = run.results[i];
            check(r.error.empty(), tag + "request " + std::to_string(i + 1) + " ran (" + r.error + ")");
            check(r.ids == solo_greedy(reqs[i], 256), tag + "request " + std::to_string(i + 1) + " ids == solo");
            drafted += r.drafted;
            accepted += r.accepted;
        }
        check(!run.rank0.trace.empty() && run.rank1.trace == run.rank0.trace,
              tag + "rank 1's engine makes rank 0's calls in order (drafts, taps, retires included)");
        check(!run.rank0.mismatch && !run.rank1.mismatch, tag + "every collective call agreed");
        const auto count = [&](char kind) {
            return std::count_if(run.rank0.trace.begin(), run.rank0.trace.end(),
                                 [kind](const std::string& t) { return t[0] == kind; });
        };
        check(count('D') > 0, tag + "the device drafter proposed blocks");
        check(drafted > 0U && accepted > 0U && accepted < drafted, tag + "drafts accepted, some rejected");
        check(run.rank0.device_kept > 0U, tag + "device draft rows were verified and kept");
        check(!run.rank0.taps, tag + "taps off once the last context retired");
    }
    auto reqs = requests(4);
    for (auto& r : reqs) r.traits = {1U};
    Run run;
    run_pair(run, reqs, opts(256, false, 1U), true);
    check(run.follower_error.empty() && run.results.size() == reqs.size(), "pair drafts cap 1: every request finished");
    for (std::size_t i = 0; i < std::min(reqs.size(), run.results.size()); ++i)
        check(run.results[i].ids == solo_greedy(reqs[i], 256),
              "pair drafts cap 1: request " + std::to_string(i + 1) + " ids == solo");
    check(run.rank1.trace == run.rank0.trace && !run.rank0.mismatch, "pair drafts cap 1: rank 1 mirrors rank 0");
    check(std::count_if(run.rank0.trace.begin(), run.rank0.trace.end(),
                        [](const std::string& t) { return t.rfind("X ", 0) == 0; }) > 0,
          "pair drafts cap 1: a second admission retired the first context");
    check(std::count_if(run.rank0.trace.begin(), run.rank0.trace.end(),
                        [](const std::string& t) { return t[0] == 'P' && t.find(" c") != std::string::npos; }) >= 1,
          "pair drafts cap 1: the first admission opened a context");
}

void context_end() {
    const std::uint64_t cap = 40;
    sv::CohortRequest r;
    r.id = 1U;
    r.prompt = {4U, 8U, 15U, 16U, 23U, 42U % kVocab};
    r.max_tokens = 1000U;
    r.context_tokens = static_cast<std::uint32_t>(cap - r.prompt.size());  // the route's prepare hook
    Run run;
    run_pair(run, {r}, opts(cap, false));
    check(run.results.size() == 1U && run.results[0].ids.size() == cap - r.prompt.size() &&
              run.results[0].finish == "context",
          "context: the request runs to capacity - prompt ids and ends \"context\"");
    check(!run.results.empty() && run.results[0].ids == solo_greedy(r, cap), "context: ids == solo");
}

// The serve assembly of rank 0 (serve_runtime.cpp): CohortSession over the replica with the route's hooks, jobs from
// the shared queue; the idle hook keeps rank 1 alive (keepalive) while nothing runs.
void session_pair() {
    const std::uint64_t cap = 256;
    Pipe pipe;
    FakeEngine rank0(0, true, &pipe, cap), rank1(1, true, &pipe, cap);
    std::string follower_error;
    std::uint64_t follower_messages = 0;
    std::thread follower([&] {
        try {
            follower_messages = mc::follow(rank1, rank1, kSlots, opts(cap, false));
        } catch (const std::exception& e) {
            follower_error = e.what();
        }
    });
    const auto reqs = requests(4);
    std::vector<std::vector<std::uint32_t>> got(reqs.size());
    bool all_done = true;
    {
        auto lead = mc::make_lead(rank0, rank0, kSlots, opts(cap, false));
        sv::GenerationQueue queue;
        std::uint64_t idles = 0;
        auto hooks = mc::session_hooks(cap, false, {}, {}, [&] {
            ++idles;
            lead.replica->keepalive();
        });
        hooks.idle_interval = std::chrono::milliseconds(20);
        sv::CohortSession session(queue, *lead.replica, mc::config(cap, false), std::move(hooks));
        std::thread owner([&] { session.runtime().run(); });
        std::this_thread::sleep_for(std::chrono::milliseconds(100));  // idle: keepalives reach rank 1
        std::vector<std::shared_ptr<sv::GenerationTicket>> tickets;
        for (const auto& r : reqs) {
            sv::GenerationJob job;
            job.prompt = r.prompt;
            job.max_tokens = r.max_tokens;
            job.stop_tokens = r.stop;
            tickets.push_back(queue.submit(std::move(job)));
        }
        const auto start = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < tickets.size(); ++i) {
            bool done = false;
            while (!done && std::chrono::steady_clock::now() - start < std::chrono::seconds(10)) {
                const auto ids = tickets[i]->wait(std::chrono::milliseconds(20), done);
                got[i].insert(got[i].end(), ids.begin(), ids.end());
            }
            all_done = all_done && done;
        }
        queue.shutdown();
        owner.join();
        check(idles >= 2U, "session: the idle hook ran while nothing was served");
        lead.close();
    }
    follower.join();
    check(follower_error.empty(), "session: rank 1 ended cleanly (" + follower_error + ")");
    check(all_done, "session: every job finished");
    for (std::size_t i = 0; i < reqs.size(); ++i)
        check(got[i] == solo_greedy(reqs[i], cap), "session: job " + std::to_string(i + 1) + " ids == solo");
    check(rank1.trace == rank0.trace && !rank0.trace.empty(), "session: rank 1 mirrors rank 0's engine calls");
    check(follower_messages > rank0.step_rows.size(), "session: keepalives reached rank 1 beside the forward calls");
}

void admission_hooks() {
    bool idled = false;
    const auto hooks = mc::session_hooks(100, false, {}, {}, [&] { idled = true; });
    const auto refused = [&](sv::GenerationJob job) {
        try {
            hooks.validate(job);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    sv::GenerationJob ok;
    ok.prompt = {1U, 2U, 3U};
    check(!refused(ok), "hooks: a plain greedy prompt is admitted");
    auto named = ok;
    named.session = "s";
    check(refused(named), "hooks: a named session stays on the default route");
    auto big = ok;
    big.prompt.assign(99U, 1U);
    check(refused(big), "hooks: a prompt that leaves no decode row is refused");
    auto empty = ok;
    empty.prompt.clear();
    check(refused(empty), "hooks: an empty prompt is refused");
    auto hot = ok;
    hot.sampling.temperature = 0.7;
    check(refused(hot), "hooks: sampling is refused unless the pair agreed it");
    sv::CohortRequest request;
    hooks.prepare(ok, request);
    check(request.context_tokens == 97U, "hooks: context_tokens = capacity - prompt");
    check(request.traits == std::vector<std::uint32_t>{0U}, "hooks: no drafter asked without a drafter policy");
    mc::DrafterPolicy on;
    on.mode = strix::minimax::dspark::Mode::on;
    on.assets = true;
    on.inflight = 2U;
    on.max_rows = 64U;
    check(mc::drafter_trait(on, ok, 100), "drafter: mode on asks a context for a greedy prompt with room");
    check(!mc::drafter_trait(on, hot, 100), "drafter: a sampled request holds no context");
    check(!mc::drafter_trait(on, ok, 10), "drafter: no context without room for the block");
    auto off = on;
    off.mode = strix::minimax::dspark::Mode::off;
    check(!mc::drafter_trait(off, ok, 100), "drafter: mode off asks none");
    auto unloaded = on;
    unloaded.assets = false;
    check(!mc::drafter_trait(unloaded, ok, 100), "drafter: no assets, no context");
    const auto drafting = mc::session_hooks(100, false, {}, on, [] {});
    sv::CohortRequest asked;
    drafting.prepare(ok, asked);
    check(asked.traits == std::vector<std::uint32_t>{1U}, "hooks: prepare carries the drafter prior as trait word 0");
    hooks.idle();
    check(idled && hooks.idle_interval == std::chrono::milliseconds(1000), "hooks: the idle heartbeat is bound");
    const auto config = mc::config(4096, false);
    check(config.prompt_slice == 4096U && !config.context_draft && config.max_draft == 0U,
          "config: one prefill call per prompt; windows off on request");
    const auto drafts = mc::config(4096);
    check(drafts.prompt_slice == 4096U && drafts.context_draft && drafts.max_draft != 0U,
          "config: the route's default keeps the lookup drafts");
    check(config.prompt_share == 0.0 && drafts.prompt_share == 0.0,
          "config: a waiting prompt owes no decode time (the lead admits whole prompts back to back)");
    check(config.burst_admission && drafts.burst_admission,
          "config: burst admission (the lead reads a burst's prompts before its first decode step)");
    check(sv::max_draft_for_live(drafts, 1U) == drafts.max_draft && sv::max_draft_for_live(drafts, 2U) == drafts.max_draft &&
              sv::max_draft_for_live(drafts, 3U) == 0U && sv::max_draft_for_live(drafts, 8U) == 0U &&
              sv::max_draft_for_live(config, 1U) == 0U,
          "config: draft windows while at most two lanes are live");
    const auto options = mc::replica_options();
    check(options.local_ops && options.collective_reads && options.frame_words == 16384U,
          "replica options: local commits, collective reads, 64 KiB frames");
}

void decoder_contract() {
    FakeEngine engine(0, false, nullptr, 64);
    mc::Decoder<FakeEngine> decoder(engine, opts(64, false));
    bool threw = false;
    try {
        decoder.allocate_slots(9U);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "decoder: more lanes than 8 rows per step are refused");
    decoder.allocate_slots(2U);
    const std::uint32_t prompt[] = {1U, 2U, 3U};
    (void)decoder.prefill_slot_first(0U, prompt, true);
    threw = false;
    try {
        (void)decoder.prefill_slot_first(0U, prompt, false);
    } catch (const std::logic_error&) {
        threw = true;
    }
    check(threw, "decoder: a continuation prefill slice is refused (one call per prompt)");
    const sv::SlotRows lanes[] = {{0U, 3U}};
    const std::uint32_t tokens[] = {5U, 6U, 7U};
    std::uint32_t top[3] = {};
    decoder.stage_slot_rows(lanes, tokens, top);
    check(engine.step_rows.back() == 3U, "decoder: a staged window is one step");
    const std::uint32_t keep[] = {2U};
    decoder.commit_slot_rows(lanes, tokens, keep);
    check(decoder.frontier(0U) == 5U, "decoder: a commit keeps the leading rows (positional frontier)");
    decoder.stage_slot_rows(lanes, tokens, top);
    const std::uint32_t none[] = {0U};
    decoder.commit_slot_rows(lanes, tokens, none);
    check(decoder.frontier(0U) == 5U, "decoder: a discard leaves the frontier");
    decoder.release_slot(0U);
    check(decoder.frontier(0U) == 0U, "decoder: release resets the slot");
}

}  // namespace

int main() {
    decoder_contract();
    admission_hooks();
    session_pair();
    pair_greedy();
    pair_sampled();
    pair_drafts();
    single_windows();
    context_end();
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "minimax cohort tests: OK\n";
    return 0;
}
