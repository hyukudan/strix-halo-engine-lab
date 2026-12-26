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
//   same engine calls (drafts, taps and context retires included), and drafts are accepted; with a cap of one context,
//   an excess admission declines DSpark on the new slot while keeping the first slot's live context intact.
// - Context: a request runs to the private lead's context end (capacity - prompt ids, finish "context").
// - Admission hooks: named sessions, oversize prompts and unagreed sampling are refused; prepare sets context_tokens.
#include "strix/serve/proposal_depth.hpp"
#include "minimax/serve/minimax_cohort.hpp"
#include "minimax/serve/minimax_dspark_policy.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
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
namespace ms = strix::minimax::serve;
namespace ds = strix::minimax::dspark;

namespace {
int failures = 0;
void check(bool value, const std::string& label) {
    if (!value) {
        ++failures;
        std::cerr << "FAIL: " << label << '\n';
    }
}

class ScopedEnv {
public:
    ScopedEnv(const char* name, const char* value) : name_(name) {
        if (const char* prior = std::getenv(name)) previous_ = prior;
        set(value);
    }
    ~ScopedEnv() { set(previous_ ? previous_->c_str() : nullptr); }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    void set(const char* value) const {
#ifdef _WIN32
        _putenv_s(name_, value ? value : "");
#else
        if (value) setenv(name_, value, 1);
        else unsetenv(name_);
#endif
    }
    const char* name_;
    std::optional<std::string> previous_;
};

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
    FakeEngine(int rank_, bool paired_, Pipe* pipe_, std::uint64_t cap_, std::uint32_t slot_count = kSlots)
        : rank(rank_), paired(paired_), pipe(pipe_), cap(cap_), cache(slot_count), draft_pos(slot_count), draft_tokens(slot_count) {}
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
    bool slot_owner = false;
    bool sample_greedy_logits = false;
    bool has_drafter = false;  // a DSpark drafter is loaded
    bool taps = false;         // the engine's draft taps
    std::uint64_t device_kept = 0;  // device draft rows a step verified correct
    std::array<std::uint64_t, sv::kPairLaneSpecSlots> tap_pos{};
    std::uint32_t sampled_non_greedy = 0;
    std::vector<std::uint64_t> draft_pos = std::vector<std::uint64_t>(kSlots, 0U);
    std::vector<std::vector<std::uint32_t>> draft_tokens = std::vector<std::vector<std::uint32_t>>(kSlots);

    std::size_t largest_draft_batch = 0;
    std::uint32_t slots() const { return static_cast<std::uint32_t>(cache.size()); }
    bool drafter() const { return has_drafter; }
    void set_taps(bool on) {
        taps = on;
        trace.push_back(std::string("T ") + (on ? "1" : "0"));
    }
    void retire(std::uint64_t mask) { trace.push_back("X " + std::to_string(mask)); }
    // The drafter's block from the anchor at pos: the greedy chain, wrong where (position % 6) == 5. A two-rank call.
    void draft(std::uint32_t slot, std::uint32_t anchor, std::uint64_t pos, std::vector<std::uint32_t>& tokens,
               std::vector<double>& probability) {
        if (!has_drafter || !taps) throw std::logic_error("fake engine: a draft without the drafter's taps");
        collective("D " + std::to_string(slot) + " " + std::to_string(anchor) + "@" + std::to_string(pos));
        draft_local(slot, anchor, pos, tokens, probability);
    }
    bool owns_draft_slots() const { return slot_owner; }
    void draft_owned_slots(std::span<const strix::spec::pair_round::SlotDraft> lanes,
                           std::span<std::array<std::uint32_t, strix::minimax::dspark::block>> results) {
        trace.push_back("O " + std::to_string(lanes.size()));
        strix::spec::pair_round::draft_from_slot_owners<strix::minimax::dspark::block>(
            static_cast<std::uint32_t>(rank), lanes, results, [&](const auto& lane) {
                std::array<std::uint32_t, strix::minimax::dspark::block> result{};
                std::vector<std::uint32_t> tokens;
                std::vector<double> probability;
                draft_local(lane.slot, lane.anchor, lane.position, tokens, probability);
                std::copy(tokens.begin(), tokens.end(), result.begin());
                return result;
            }, [&](auto out, auto in) { exchange_bytes(out.data(), in.data(), out.size()); });
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            draft_pos[lanes[i].slot] = lanes[i].position;
            draft_tokens[lanes[i].slot].assign(results[i].begin(), results[i].end());
        }
    }
    void draft_batch(std::span<const sv::CohortProposal> lanes,
                     std::span<std::array<std::uint32_t, strix::minimax::dspark::block>> results) {
        if (!has_drafter || !taps) throw std::logic_error("fake engine: a draft batch without the drafter's taps");
        collective("B " + std::to_string(lanes.size()));
        largest_draft_batch = std::max(largest_draft_batch, lanes.size());
        for (const auto& lane : lanes) {
            std::vector<std::uint32_t> tokens;
            std::vector<double> probability;
            draft_local(lane.lane, lane.pending, lane.position, tokens, probability);
            std::copy_n(tokens.begin(), lane.room, results[lane.lane].begin());
        }
    }
    void draft_local(std::uint32_t slot, std::uint32_t anchor, std::uint64_t pos, std::vector<std::uint32_t>& tokens,
                     std::vector<double>& probability) {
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
        if (slot >= slots() || pos >= cap) throw std::out_of_range("fake engine: row outside the slot");
        auto& c = cache[slot];
        if (c.size() < cap) c.resize(cap, 0U);
        c[pos] = token;
    }
    // Grouped prefill (Engine::prefill_slots): units of group_width members, ONE call, the members' last rows are the
    // readable rows in order. 0 = the engine offers none.
    unsigned width = 0;
    std::uint64_t member_rows = 64;
    unsigned group_width() const { return width; }
    std::uint64_t group_member_rows() const { return member_rows; }
    std::uint64_t int4_threshold = 48U;
    bool int4_regime(std::uint64_t rows) const { return rows >= int4_threshold; }
    std::size_t state_row_bytes() const { return sizeof(std::uint32_t); }
    std::vector<std::uint8_t> export_state(std::uint32_t slot, std::uint64_t rows) {
        if (rows > cache.at(slot).size()) throw std::logic_error("fake engine: oversized export");
        std::vector<std::uint8_t> bytes(rows * state_row_bytes());
        std::memcpy(bytes.data(), cache.at(slot).data(), bytes.size());
        return bytes;
    }
    void import_state(std::uint32_t slot, std::uint64_t rows, std::uint64_t captured,
                      std::span<const std::uint8_t> bytes) {
        if (rows > captured || captured > cap || bytes.size() != captured * state_row_bytes())
            throw std::logic_error("fake engine: invalid prefix import");
        cache.at(slot).resize(cap);
        std::memcpy(cache.at(slot).data(), bytes.data(), rows * state_row_bytes());
        imports.emplace_back(rows, captured);
    }
    std::vector<std::pair<std::uint64_t, std::uint64_t>> imports;
    void prefill_group(std::span<const std::uint32_t> slots, std::span<const std::span<const std::uint32_t>> prompts,
                       std::span<std::uint32_t> firsts) {
        if (width < 2U || slots.size() < 2U || slots.size() > 8U || prompts.size() != slots.size() ||
            firsts.size() != slots.size())
            throw std::logic_error("fake engine: a grouped prefill of 2 .. 8 members");
        std::string call = "G";
        last.clear();
        for (std::size_t i = 0; i < slots.size(); ++i) {
            if (prompts[i].empty() || prompts[i].size() > member_rows || int4_regime(prompts[i].size()))
                throw std::logic_error("fake engine: a grouped member outside one EXL3 chunk");
            call += " " + std::to_string(slots[i]) + ":";
            for (std::size_t j = 0; j < prompts[i].size(); ++j) {
                write(slots[i], j, prompts[i][j]);
                call += (j == 0 ? "" : ",") + std::to_string(prompts[i][j]);
            }
            last.emplace_back(slots[i], prompts[i].size() - 1U);
            firsts[i] = greedy_at(cache[slots[i]], prompts[i].size() - 1U);
        }
        collective(call);
        groups.push_back(static_cast<std::uint32_t>(slots.size()));
    }
    std::vector<std::uint32_t> groups;  // members of each grouped prefill call
    std::uint32_t prefill(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0, bool context) {
        if (context && (!has_drafter || !taps)) throw std::logic_error("fake engine: a drafter context without taps");
        tap_pos[slot] = context ? pos0 + tokens.size() : 0U;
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
    std::uint32_t target_rows = mc::kStepRows;
    std::vector<std::uint32_t> step(std::span<const mm::Row> rows, std::uint64_t append) {
        if (rows.empty() || rows.size() > target_rows) throw std::logic_error("fake engine: a step exceeds its target workspace");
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
        for (std::size_t first = 0; first < rows.size();) {
            auto end = first + 1U;
            const auto s = rows[first].slot;
            while (end < rows.size() && rows[end].slot == s) ++end;
            if ((append >> s) & 1U) {
                std::size_t n = 1U;
                while (first + n < end && rows[first + n].token == next[first + n - 1U]) ++n;
                tap_pos[s] = rows[first].pos + n;
            }
            first = end;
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
    void commit_taps(std::span<const mm::Row> rows, std::uint64_t append, std::span<const sv::SlotRows> lanes,
                     std::span<const std::uint32_t> keep) {
        if (!has_drafter || !taps || last.size() != rows.size())
            throw std::logic_error("fake engine: no retained draft taps");
        sv::for_each_kept_slot("fake", lanes, keep, [&](auto slot, auto offset, auto n) {
            if (!((append >> slot) & 1U)) return;
            if (last[offset] != std::pair{slot, tap_pos[slot]} || rows[offset].pos != tap_pos[slot])
                throw std::logic_error("fake engine: tap discontinuity or overwritten pass");
            for (std::size_t i = 1; i < n; ++i)
                if (rows[offset + i].token != greedy_at(cache[slot], tap_pos[slot] + i - 1U)) ++sampled_non_greedy;
            tap_pos[slot] += n;
            trace.push_back("K " + std::to_string(slot) + " " + std::to_string(offset) + " " + std::to_string(n));
        });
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
                for (std::uint32_t v = lo; v < hi; ++v) {
                    const auto best = greedy_at(cache[slot], p);
                    float value = logit_at(cache[slot], p, v);
                    if (sample_greedy_logits && v == best) value = 10.0F;
                    if (sample_greedy_logits && v == (best + 1U) % 16U) value = 9.99F;
                    slice.push_back(value);
                }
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
void run_pair(Run& run, const std::vector<sv::CohortRequest>& reqs, const mc::Options& options, bool windows = false,
              unsigned group_width = 0, bool slot_owner = false, bool sample_greedy_logits = false,
              std::optional<std::uint32_t> lane_spec_cap = std::nullopt) {
    const std::uint64_t cap = options.capacity;
    Pipe pipe;
    const auto slots = options.lane_spec == sv::PairLaneSpec::legacy ? kSlots : static_cast<std::uint32_t>(reqs.size());
    run.rank0 = FakeEngine(0, true, &pipe, cap, slots);
    run.rank1 = FakeEngine(1, true, &pipe, cap, slots);
    run.rank0.width = run.rank1.width = group_width;
    run.rank0.slot_owner = run.rank1.slot_owner = slot_owner;
    run.rank0.sample_greedy_logits = run.rank1.sample_greedy_logits = sample_greedy_logits;
    run.rank0.has_drafter = run.rank1.has_drafter = options.drafter_inflight != 0U;
    run.rank0.taps = run.rank1.taps = options.taps_always;
    std::thread follower([&] {
        try {
            (void)mc::follow(run.rank1, run.rank1, slots, options);
        } catch (const std::exception& e) {
            run.follower_error = e.what();
        }
    });
    try {
        auto lead = mc::make_lead(run.rank0, run.rank0, slots, options);
        auto config = mc::config(cap, windows, slots, options.lane_spec, options.step_rows, lane_spec_cap);
        if (options.lane_spec != sv::PairLaneSpec::legacy) config.context_draft = false;
        sv::CohortDecoder decoder(*lead.replica, std::move(config));
        if (sample_greedy_logits) decoder.set_fake_clock(1.0);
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
    // Host load must not price away the windows that exercise rejection.
    if (windows) decoder.set_fake_clock(1.0);
    for (const auto& r : reqs) decoder.submit(r);
    std::vector<sv::CohortResult> results;
    collect(decoder, results);
    return results;
}

void wide_pair_drafts() {
    constexpr std::uint64_t capacity = 256;
    for (const auto n : {1U, 2U, 4U, 8U, 16U, 32U}) {
        auto reqs = requests(n, 0U, false);
        for (auto& r : reqs) {
            r.traits = {1U};
            r.max_tokens = 24U;
        }
        auto on_options = opts(capacity, false, n, true);
        on_options.lane_spec = sv::PairLaneSpec::speculate;
        Run on;
        run_pair(on, reqs, on_options, true);
        const auto band = "MiniMax lane speculation C" + std::to_string(n);
        check(on.follower_error.empty() && on.rank0.trace == on.rank1.trace, band + ": matching rank calls");
        // Fixed depth: every lane proposes in one round. Priced depth (STRIX_SERVE_DYNAMIC_DRAFT_DEPTH, default on)
        // may decline lanes at high load, so it only bounds the batch.
        const bool fixed_depth = !sv::dynamic_draft_depth_enabled();
        check(on.rank0.largest_draft_batch == on.rank1.largest_draft_batch &&
              (fixed_depth ? on.rank0.largest_draft_batch == n
                           : on.rank0.largest_draft_batch >= 1U && on.rank0.largest_draft_batch <= n),
              band + ": all lanes propose in one scheduler round (fixed depth)");
        check(on.rank0.device_kept > 0U && std::ranges::all_of(on.rank0.step_rows, [](auto rows) { return rows <= mc::kStepRows; }),
              band + ": device drafts accepted using physical target row bounds");
        auto off_options = opts(capacity, false);
        off_options.lane_spec = sv::PairLaneSpec::plain;
        Run off;
        run_pair(off, reqs, off_options);
        check(off.follower_error.empty() && off.rank0.trace == off.rank1.trace && off.rank0.largest_draft_batch == 0U,
              band + ": plain pair without proposals");
        check(on.results.size() == n && off.results.size() == n, band + ": all lanes completed");
        for (const auto& r : reqs) {
            if (r.id > on.results.size() || r.id > off.results.size()) continue;
            const auto ids = solo_greedy(r, capacity);
            check(on.results[r.id - 1U].error.empty() && on.results[r.id - 1U].ids == ids &&
                  off.results[r.id - 1U].error.empty() && off.results[r.id - 1U].ids == ids,
                  band + ": lane " + std::to_string(r.id) + " ids == solo in both arms");
        }
    }
}

void pair_round_pricing() {
    const auto prices = sv::parse_pair_round_prices(sv::parse_json(
        R"({"verify_ms":[10,11,0,12,0,0,0,14],"draft_block_ms":200,"draft_depth_ms":0})"));
    sv::CycleCost cost;
    cost.measured_verify_ms = prices.verify_ms;
    check(sv::pair_verify_ms(cost, 5U, 8U, 1U) == 25.0,
          "one full and one tail pass use measured physical row prices");
    check(sv::pair_verify_ms(cost, 5U, 4U, 0U) == 22.0,
          "plain has the same physical pass accounting");
    sv::CohortConfig config;
    config.prior = cost;
    const ScopedEnv live_limit("STRIX_SERVE_LANE_SPEC_MAX_LIVE", nullptr);
    sv::configure_pair_mixed_rounds(config, 8U, 8U, 4U, prices.draft_block_ms, prices.draft_depth_ms, 8U);
    check(config.exact_schedule && std::ranges::all_of(config.max_draft_by_live, [](auto n) { return n == 0U; }),
          "mixed rounds choose plain when the priced draft blocks cannot pay for themselves");
}

void pair_lane_regime() {
    constexpr std::uint64_t capacity = 256;
    const ScopedEnv live_limit("STRIX_SERVE_LANE_SPEC_MAX_LIVE", nullptr);
    for (const auto slots : {2U, 4U, 8U}) {
        const auto defaults = [](const char*) -> const char* { return nullptr; };
        const auto selected = ms::pair_draft_policy(defaults, slots, ds::Mode::automatic, ds::Prior::probe_v1, true);
        check(selected.lanes.mode == sv::PairLaneSpec::speculate && selected.lanes.regime &&
                  selected.inflight == slots && ms::serve_grouped_draft(nullptr, false),
              "serving defaults retain every admitted lane context and group draft blocks");
        for (const auto* control : {sv::kPairLaneSpecRegimeEnv, ms::kLaneSpecEnv, "STRIX_MM_BASELINE", "STRIX_BASELINE"}) {
            const auto disabled = [control](const char* key) -> const char* {
                if (std::string_view(key) != control) return nullptr;
                return std::string_view(control).ends_with("BASELINE") ? "1" : "0";
            };
            check(ms::pair_draft_policy(disabled, slots, ds::Mode::automatic, ds::Prior::probe_v1, true).lanes.mode ==
                      sv::PairLaneSpec::legacy,
                  "serving lane policy honors each opt-out and baseline");
        }
        check(!ms::serve_grouped_draft("0", false) && !ms::serve_grouped_draft(nullptr, true) &&
                  ms::serve_long_prompt_contexts(nullptr, false, slots) && !ms::serve_long_prompt_contexts("0", false, slots) &&
                  !ms::serve_long_prompt_contexts(nullptr, true, slots) && !ms::serve_append_sync(nullptr, false) &&
                  ms::serve_append_sync("1", false) && ms::serve_append_sync(nullptr, true) &&
                  ms::pair_draft_policy(defaults, slots, ds::Mode::automatic, ds::Prior::probe_v1, false).lanes.mode ==
                      sv::PairLaneSpec::legacy,
              "grouped drafting opts out independently and missing assets retain the legacy route");
    }
    const auto legacy = mc::config(capacity, true, 4U);
    check(legacy.max_draft_by_live == std::vector<std::uint32_t>{legacy.max_draft, legacy.max_draft, 0U} &&
          !legacy.exact_schedule, "unset uses the incumbent MiniMax schedule");
    const auto opt_in = [](const char* name) -> const char* {
        return std::string_view(name) == sv::kPairLaneSpecRegimeEnv ? "1" : nullptr;
    };
    for (const auto n : {2U, 4U}) {
        auto reqs = requests(n, 0U, false);
        for (auto& r : reqs) {
            r.traits = {1U};
            r.max_tokens = 24U;
        }
        const auto policy = ms::pair_draft_policy(opt_in, n, ds::Mode::on, ds::Prior::structural_v1, true);
        auto options = opts(capacity, false, policy.inflight, true);
        options.lane_spec = policy.lanes.mode;
        Run on;
        run_pair(on, reqs, options, true, 0U, false, false, 2U);
        check(policy.lanes.regime && on.follower_error.empty() && on.rank0.trace == on.rank1.trace,
              "opt-in shared lane regime follows the same pair program on both ranks");
        check(n == 2U ? on.rank0.largest_draft_batch == 2U : on.rank0.largest_draft_batch == 0U,
              "configured cap buys packed proposals at C2 and leaves C4 plain");
        check(on.results.size() == reqs.size(), "shared lane regime finishes all lanes");
        for (std::size_t i = 0; i < on.results.size(); ++i)
            check(on.results[i].ids == solo_greedy(reqs[i], capacity), "lane regime keeps solo IDs");
    }
    const ScopedEnv override_cap("STRIX_SERVE_LANE_SPEC_MAX_LIVE", "1");
    const auto capped = mc::config(capacity, true, 4U, sv::PairLaneSpec::speculate, mc::kStepRows, 2U);
    check(capped.exact_schedule && capped.max_draft_by_live.size() == 2U && capped.max_draft_by_live.back() == 0U,
          "the shared live-width environment override takes precedence over the binding parameter");
}

void wide_score_rows() {
    constexpr std::size_t rows = 64U;
    strix::TokenSampler sampler(strix::TokenSamplingPolicy{.temperature = 1.0F, .top_k = 1U});
    sv::CohortSample samples[] = {{.lane = 63U, .sampler = &sampler, .position = 17U},
                                  {.lane = 0U, .sampler = &sampler, .position = 11U}};
    std::vector<std::size_t> visited;
    const std::array<float, 2> logits{0.0F, 1.0F};
    sv::sample_cohort_pair_rows(std::span<sv::CohortSample>(samples), rows, [&](const auto& mask, auto choices, auto out) {
        sv::sample_pair_rows(mask, true, 0U, logits.size(), choices, out,
            [&](std::size_t row) { visited.push_back(row); return std::span<const float>(logits); },
            [](auto, auto) {});
    });
    check(visited == std::vector<std::size_t>{0U, 63U}, "wide pair sampling reads only selected rows in order");
    check(samples[0].token == 1U && samples[1].token == 1U, "wide pair sampling publishes both selected rows");
}

void wide_target() {
    constexpr std::uint32_t slots = 64U, width = 8U, rows = slots * width;
    std::vector<strix::session::SlotRows> windows;
    for (std::uint32_t slot = 0; slot < slots; ++slot) windows.push_back({slot, width});
    for (const auto cap : {mc::kStepRows, rows}) {
        FakeEngine native(0, false, nullptr, 128U, slots);
        native.target_rows = cap;
        auto options = opts(native.cap, false);
        options.lane_spec = sv::PairLaneSpec::speculate;
        options.step_rows = cap;
        mc::Decoder decoder(native, options);
        decoder.allocate_slots(slots);
        std::vector<std::uint32_t> tokens(rows), pick(rows), expected;
        for (std::uint32_t slot = 0; slot < slots; ++slot) {
            const std::uint32_t prompt[] = {slot % 16U};
            (void)decoder.prefill_slot_first(slot, prompt, true);
            auto cache = native.cache.at(slot);
            for (std::uint32_t row = 0; row < width; ++row) {
                const auto token = (slot + row) % 16U;
                tokens[slot * width + row] = token;
                cache[1U + row] = token;
                expected.push_back(greedy_at(cache, 1U + row));
            }
        }
        // Split arm uses the legacy 2x-slots logical round budget. Cover the
        // same windows in successive deterministic rounds.
        for (std::uint32_t first = 0; first < slots;) {
            const auto count = std::min(slots - first, decoder.max_mixed_round_rows() / width);
            const auto batch = std::span(windows).subspan(first, count);
            const auto input = std::span(tokens).subspan(first * width, count * width);
            const auto output = std::span(pick).subspan(first * width, count * width);
            decoder.stage_slot_rows(batch, input, output);
            const std::vector<std::uint32_t> keep(count, width);
            decoder.commit_slot_rows(batch, input, keep);
            first += count;
        }
        check(native.step_rows.size() == rows / cap &&
                  std::ranges::all_of(native.step_rows, [=](auto n) { return n == cap; }),
              "MiniMax C64x8 uses one target forward with 512 reserved rows");
        check(pick == expected, "MiniMax wide and split picks equal solo");
    }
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

void pair_sampled_drafts() {
    auto reqs = requests(1, 0U, false);
    auto& request = reqs.front();
    request.sampling.temperature = 0.6F;
    request.sampling.top_k = 1U;
    request.sampler_options.acceptance = strix::SampledAcceptance::coupled;
    request.max_tokens = 20U;
    request.traits = {1U};
    Run sampled, plain;
    run_pair(sampled, reqs, opts(256, true, 1U), true, 0U, false, true);
    request.traits = {0U};
    run_pair(plain, reqs, opts(256, true), false, 0U, false, true);
    check(sampled.follower_error.empty() && sampled.rank0.trace == sampled.rank1.trace,
          "sampled draft window: both ranks complete the same forward and sampling calls");
    check(sampled.results.size() == 1U && plain.results.size() == 1U, "sampled draft window: both arms finished");
    if (sampled.results.size() == 1U && plain.results.size() == 1U) {
        const auto& result = sampled.results.front();
        check(result.error.empty() && result.ids == plain.results.front().ids,
              "sampled draft window: same IDs as the plain sampler");
        check(result.drafted > 0U && result.accepted > 0U,
              "sampled draft window: DSpark proposes and the target keeps a prefix");
    }
}

void pair_non_greedy_taps() {
    auto reqs = requests(1, 0U, false);
    auto& r = reqs.front();
    r.sampling.temperature = 1.0F;
    r.sampling.top_k = 2U;
    r.sampling.seed = 7341U;
    r.sampler_options.acceptance = strix::SampledAcceptance::coupled;
    r.max_tokens = 120U;
    Run drafted, plain;
    r.traits = {1U};
    run_pair(drafted, reqs, opts(256, true, 1U), true, 0U, false, true);
    r.traits = {0U};
    run_pair(plain, reqs, opts(256, true), false, 0U, false, true);
    check(drafted.follower_error.empty() && drafted.rank0.trace == drafted.rank1.trace &&
              drafted.rank0.tap_pos == drafted.rank1.tap_pos, "sampled taps: ranks publish the same final prefixes");
    check(drafted.results.size() == 1U && plain.results.size() == 1U &&
              drafted.results[0].error.empty() && drafted.results[0].ids.size() == r.max_tokens &&
              drafted.results[0].ids == plain.results[0].ids, "sampled taps: every seeded ID matches serial");
    check(drafted.rank0.sampled_non_greedy > 0U &&
              drafted.rank1.sampled_non_greedy == drafted.rank0.sampled_non_greedy,
          "sampled taps: accepted a non-argmax draft on both ranks");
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
void pair_slot_owner_drafts() {
    auto reqs = requests(4);
    for (auto& r : reqs) r.traits = {1U};
    Run run;
    run_pair(run, reqs, opts(256, false, kSlots), true, 0U, true);
    check(run.follower_error.empty() && run.results.size() == reqs.size(), "slot owner: both ranks finished");
    for (std::size_t i = 0; i < std::min(reqs.size(), run.results.size()); ++i)
        check(run.results[i].ids == solo_greedy(reqs[i], 256), "slot owner: exact target ids");
    check(run.rank0.trace == run.rank1.trace && !run.rank0.mismatch && !run.rank1.mismatch,
          "slot owner: both ranks replayed the same target calls");
    check(std::any_of(run.rank0.trace.begin(), run.rank0.trace.end(), [](const auto& call) {
        return call == "O 2" || call == "O 3" || call == "O 4";
    }), "slot owner: at least two lanes shared a proposal exchange");
    check(std::none_of(run.rank0.trace.begin(), run.rank0.trace.end(), [](const auto& call) {
        return call.starts_with("D ");
    }), "slot owner: prepared drafts avoid the per-lane exchange");
}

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
    const auto first_retire = std::find_if(run.rank0.trace.begin(), run.rank0.trace.end(),
                                           [](const std::string& t) { return t.rfind("X ", 0) == 0; });
    const auto first_step_with_ctx = std::find_if(run.rank0.trace.begin(), run.rank0.trace.end(),
                                                  [](const std::string& t) { return t.rfind("S/1 ", 0) == 0; });
    check(first_step_with_ctx != run.rank0.trace.end() &&
              (first_retire == run.rank0.trace.end() || first_step_with_ctx < first_retire),
          "pair drafts cap 1: slot 0 kept its live context through excess admissions until release");
    check(std::count_if(run.rank0.trace.begin(), run.rank0.trace.end(),
                        [](const std::string& t) { return t[0] == 'P' && t.find(" c") != std::string::npos; }) == 1,
          "pair drafts cap 1: only the first admission opened a context; excess slots declined");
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
    // admission of a named session is the shared session runtime's (CohortSessionHooks::turn), not the adapter's
    check(!refused(named), "hooks: the adapter admits a named session (the shared home decides)");
    auto big = ok;
    big.prompt.assign(99U, 1U);
    check(refused(big), "hooks: a prompt that leaves no decode row is refused");
    auto empty = ok;
    empty.prompt.clear();
    check(refused(empty), "hooks: an empty prompt is refused");
    auto hot = ok;
    hot.sampling.temperature = 0.7;
    check(refused(hot), "hooks: sampling is refused unless the pair agreed it");
    strix::TokenSamplerOptions policy{strix::SampledAcceptance::coupled};
    policy.trace_rng = true;
    policy.argmax_draft_below = 0.125F;
    sv::CohortRequest sampled;
    const auto enabled = mc::session_hooks(100, true, policy, {}, [] {});
    enabled.prepare(hot, sampled);
    check(sampled.sampler_options.trace_rng && sampled.sampler_options.argmax_draft_below == 0.125F &&
              sampled.sampler_options.acceptance == strix::SampledAcceptance::coupled &&
              sampled.sampler_options.request_identity == 1U, "hooks: use the admitted sampler snapshot");
    sv::CohortRequest request;
    hooks.prepare(ok, request);
    check(request.context_tokens == 97U, "hooks: context_tokens = capacity - prompt");
    check(request.traits == std::vector<std::uint32_t>{0U, 0U, 3U}, "hooks: no drafter asked without a drafter policy");
    mc::DrafterPolicy on;
    on.mode = strix::minimax::dspark::Mode::on;
    on.assets = true;
    on.inflight = 2U;
    on.max_rows = 64U;
    check(mc::drafter_trait(on, ok, 100), "drafter: mode on asks a context for a greedy prompt with room");
    check(mc::drafter_trait(on, hot, 100), "drafter: a sampled request may have a scored window");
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
    check(asked.traits == std::vector<std::uint32_t>{1U, 0U, 3U}, "hooks: prepare carries the drafter prior as trait word 0");
    {
        // A streamed multi-chunk context yields to a prefix.
        sv::GenerationJob long_job;
        long_job.prompt.assign(80U, 1U);
        check(!mc::drafter_trait(on, long_job, 200), "drafter: the one-chunk limit keeps a longer prompt plain");
        auto streamed = on;
        streamed.max_rows = 200U;
        streamed.chunk_rows = 64U;
        check(mc::drafter_trait(streamed, long_job, 200), "drafter: a prompt of several chunks may hold a context");
        auto automatic = on;
        automatic.mode = ds::Mode::automatic;
        automatic.prior = ds::Prior::probe_v1;
        automatic.live_gate = true;
        automatic.chunk_rows = 4096U;
        sv::GenerationJob prompt;
        prompt.max_tokens = 128U;
        for (const char* setting : {static_cast<const char*>(nullptr), "0", "1"}) {
            automatic.max_rows = ms::serve_long_prompt_contexts(setting, false, 1U) ? 36864U : automatic.chunk_rows;
            const bool expect_long = !(setting && *setting == '0');
            for (const unsigned rows : {4096U, 4097U, 7791U, 30179U}) {
                prompt.prompt.assign(rows, 1U);
                check(mc::drafter_trait(automatic, prompt, 36864U) == (rows <= 4096U || expect_long),
                      "single slot: stream taps beyond the chunk by default unless opted out");
            }
        }
        check(!ms::serve_long_prompt_contexts(nullptr, true, 1U) &&
                  ms::serve_long_prompt_contexts(nullptr, false, 1U) &&
                  !ms::serve_long_prompt_contexts("0", false, 1U) &&
                  ms::serve_long_prompt_contexts("1", true, 1U),
              "single slot: serve_long_prompt_contexts defaults on for slots >= 1 and honors opt-out / baseline");
        const auto long_hooks = mc::session_hooks(200, false, {}, streamed, [] {});
        sv::CohortRequest long_request, short_request;
        long_hooks.prepare(long_job, long_request);
        long_hooks.prepare(ok, short_request);
        check(long_request.traits == std::vector<std::uint32_t>{1U, 1U, 80U} &&
                  short_request.traits == std::vector<std::uint32_t>{1U, 0U, 3U},
              "hooks: a multi-chunk context yields while a prompt below the row threshold keeps its context");
        // Inside one chunk: a prompt of at least kPrefixYieldRows rows yields too (a chat turn restores its prefix).
        auto wide = streamed;
        wide.max_rows = 300U;
        wide.chunk_rows = 300U;
        sv::GenerationJob turn_job, brief_job;
        turn_job.prompt.assign(static_cast<std::size_t>(mc::kPrefixYieldRows), 1U);
        brief_job.prompt.assign(static_cast<std::size_t>(mc::kPrefixYieldRows - 1U), 1U);
        const auto wide_hooks = mc::session_hooks(400, false, {}, wide, [] {});
        sv::CohortRequest turn_request, brief_request;
        wide_hooks.prepare(turn_job, turn_request);
        wide_hooks.prepare(brief_job, brief_request);
        check(turn_request.traits == std::vector<std::uint32_t>{1U, 1U, 128U} &&
                  brief_request.traits == std::vector<std::uint32_t>{1U, 0U, 127U},
              "hooks: a one-chunk prompt yields to a resident prefix from kPrefixYieldRows rows");
    }
    hooks.idle();
    check(idled && hooks.idle_interval == std::chrono::milliseconds(1000), "hooks: the idle heartbeat is bound");
    const auto config = mc::config(4096, false);
    check(config.prompt_slice == 4096U && !config.context_draft && config.max_draft == 0U,
          "config: one prefill call per prompt; windows off on request");
    const auto drafts = mc::config(4096);
    check(drafts.prompt_slice == 4096U && drafts.context_draft && drafts.max_draft != 0U,
          "config: the route's default keeps the lookup drafts");
    for (const auto lane_spec : {sv::PairLaneSpec::legacy, sv::PairLaneSpec::plain, sv::PairLaneSpec::speculate}) {
        check(mc::config(4096, true, 4U, lane_spec).admission == sv::QueueSelection::short_first,
              "config: MiniMax cohort defaults to short-first admission");
        check(mc::config(4096, true, 4U, lane_spec, mc::kStepRows, std::nullopt, nullptr, false).admission ==
                  sv::QueueSelection::fifo,
              "config: MiniMax cohort honors the short-first opt-out");
    }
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


// Retained prefixes (Options::reuse_rows): a repeated prompt on the same slot restarts the prefill at the longest shared
// prefix cut to the reuse alignment and to the rows the slot's last prefill wrote; ids equal the cold run, rank 1
// mirrors the restore, a drafter-context request restores nothing.
void pair_prefix_reuse(bool with_home) {
    const std::uint64_t cap = 256;
    auto options = opts(cap, false);
    options.reuse_rows = 4U;
    sv::CohortRequest a;
    a.id = 1U;
    for (std::uint32_t i = 0; i < 21U; ++i) a.prompt.push_back((i * 7U + 3U) % 16U);
    a.max_tokens = 12U;
    sv::CohortRequest b = a;  // the same prompt again: 20 rows restorable (the last row is the prefill's), aligned 20
    b.id = 2U;
    sv::CohortRequest c = a;  // shares 13 rows, then differs: restores 12
    c.id = 3U;
    c.prompt.resize(13U);
    c.prompt.insert(c.prompt.end(), {1U, 2U, 3U, 4U, 5U});
    sv::CohortRequest d;      // a disjoint prompt: no restore
    d.id = 4U;
    d.prompt = {9U, 9U, 8U, 1U, 0U, 6U};
    d.max_tokens = 8U;
    Pipe pipe;
    FakeEngine r0(0, true, &pipe, cap), r1(1, true, &pipe, cap);
    std::string follower_error;
    int keepalives = 0;
    std::thread follower([&] {
        try {
            (void)mc::follow(r1, r1, kSlots, options, [&] { ++keepalives; });
        } catch (const std::exception& e) {
            follower_error = e.what();
        }
    });
    std::vector<sv::CohortResult> results;
    try {
        auto lead = mc::make_lead(r0, r0, kSlots, options);
        sv::CohortRetention retention;
        retention.identity = {"fixture", "exact", "rows", 1};
        retention.resident = sv::CohortRetention::Resident::conversation;
        retention.fixed_prefill_row_bytes = r0.state_row_bytes();
        sv::CohortLaneStore home(*lead.replica, retention);
        auto config = mc::config(cap, false);
        if (with_home) config.lane_home = &home;
        sv::CohortDecoder decoder(*lead.replica, config);
        for (const auto* r : {&a, &b, &c, &d}) {
            decoder.submit(*r);
            collect(decoder, results);
        }
        lead.replica->keepalive();
        lead.close();
    } catch (const std::exception& e) {
        check(false, std::string("prefix reuse run threw: ") + e.what());
        pipe.abort();
    }
    follower.join();
    check(follower_error.empty(), "prefix reuse: rank 1 ended cleanly (" + follower_error + ")");
    const sv::CohortRequest* reqs[] = {&a, &b, &c, &d};
    const std::uint64_t restored[] = {0U, 20U, 12U, 0U};
    for (std::size_t i = 0; i < 4U; ++i) {
        check(i < results.size() && results[i].error.empty() && results[i].ids == solo_greedy(*reqs[i], cap),
              "prefix reuse: request " + std::to_string(i + 1) + " ids == the cold run");
        if (i < results.size())
            check(results[i].restored == restored[i],
                  "prefix reuse: request " + std::to_string(i + 1) + " restored " + std::to_string(restored[i]) +
                      " rows (got " + std::to_string(results[i].restored) + ")");
    }
    std::vector<std::string> prefills;
    for (const auto& t : r0.trace)
        if (t[0] == 'P') prefills.push_back(t.substr(0, t.find(' ', 4)));
    check(prefills == std::vector<std::string>({"P 0 0", "P 0 20", "P 0 12", "P 0 0"}),
          "prefix reuse: each prefill starts at the restored row on the same slot");
    check(r1.trace == r0.trace && !r0.mismatch && !r1.mismatch, "prefix reuse: rank 1 mirrors the restores");
    check(keepalives == 1, "replica: rank 1 runs on_keepalive once per keepalive, never on plain flushes (got " +
                               std::to_string(keepalives) + ")");
}

// Grouped prompt prefill (Decoder::prefill_group_first through the shared scheduler and the pair replica): every lane's
// ids == its solo run (greedy) and == the ungrouped route (sampled: member i's score row is row i), both ranks make the
// same calls, and the burst's prompts run in grouped calls of at most 8 members.
void pair_grouped() {
    for (const std::uint32_t n : {2U, 4U, 8U}) {
        const std::string tag = "pair grouped C" + std::to_string(n) + ": ";
        const auto reqs = requests(n, 0U, false);
        Run run;
        run_pair(run, reqs, opts(256, false), false, 4U);
        check(run.follower_error.empty(), tag + "rank 1 ended cleanly (" + run.follower_error + ")");
        check(run.results.size() == n, tag + "every request finished");
        for (std::size_t i = 0; i < std::min<std::size_t>(n, run.results.size()); ++i) {
            check(run.results[i].error.empty() && run.results[i].first_from_prefill, tag + "first id from the prefill");
            check(run.results[i].ids == solo_greedy(reqs[i], 256), tag + "request " + std::to_string(i + 1) + " ids == solo");
        }
        check(!run.rank0.trace.empty() && run.rank1.trace == run.rank0.trace, tag + "rank 1 makes rank 0's calls in order");
        check(!run.rank0.mismatch && !run.rank1.mismatch, tag + "every collective call agreed");
        std::uint32_t grouped = 0;
        for (const auto g : run.rank0.groups) {
            check(g >= 2U && g <= 8U, tag + "a group holds 2 .. 8 members");
            grouped += g;
        }
        const auto solo = std::count_if(run.rank0.trace.begin(), run.rank0.trace.end(),
                                        [](const std::string& t) { return t[0] == 'P'; });
        check(grouped + static_cast<std::uint32_t>(solo) == n, tag + "every prompt read once (grouped or solo)");
        check(grouped == n, tag + "the burst's prompts all ran grouped (" + std::to_string(grouped) + " of " +
                                std::to_string(n) + ", " + std::to_string(run.rank0.groups.size()) + " calls)");
        std::cout << tag << run.rank0.groups.size() << " grouped call(s), " << grouped << " members, " << solo << " solo\n";
    }
    {
        const auto reqs = requests(8, 0U, false);
        auto options = opts(256, false);
        options.lane_spec = sv::PairLaneSpec::plain;
        for (bool rolling : {false, true}) {
            Run burst;
            const ScopedEnv groups("STRIX_SERVE_PREFILL_GROUP", "auto");
            const ScopedEnv rolling_flag("STRIX_SERVE_ROLLING_PREFILL", rolling ? "1" : "0");
            run_pair(burst, reqs, options, false, 4U);
            const auto expected = rolling ? std::vector<std::uint32_t>{4U, 4U} : std::vector<std::uint32_t>{8U};
            check(burst.follower_error.empty() && burst.rank0.trace == burst.rank1.trace &&
                  burst.rank0.groups == expected, "MiniMax C8 rolling dispatches at most one unit of four per call");
            check(burst.results.size() == reqs.size(), "MiniMax opt-in C8 finishes every request");
            for (std::size_t i = 0; i < std::min(reqs.size(), burst.results.size()); ++i)
                check(burst.results[i].error.empty() && burst.results[i].ids == solo_greedy(reqs[i], 256),
                      "MiniMax opt-in C8 keeps the solo IDs");
        }
    }
    {
        const auto reqs = requests(8U, 0U, false);
        const ScopedEnv mode("STRIX_SERVE_PREFILL_GROUP", "auto");
        const ScopedEnv members("STRIX_SERVE_PREFILL_GROUP_MEMBERS", "3");
        const ScopedEnv rolling("STRIX_SERVE_ROLLING_PREFILL", "0");
        for (const bool burst : {false, true}) {
            const ScopedEnv option("STRIX_SERVE_BURST_ADMISSION", burst ? "1" : "0");
            Run run;
            run_pair(run, reqs, opts(256U, false), false, 4U);
            const auto first_step = std::ranges::find_if(run.rank0.trace, [](const auto& call) { return call[0] == 'S'; });
            const auto groups_before_decode = std::count_if(run.rank0.trace.begin(), first_step,
                [](const auto& call) { return call[0] == 'G'; });
            check(first_step != run.rank0.trace.end() && (burst ? groups_before_decode == 3 : groups_before_decode < 3),
                  "all-arrived C8 burst opens every group before its first decode step");
            check(run.rank1.trace == run.rank0.trace && run.results.size() == reqs.size(),
                  "C8 burst produces matching pair calls and completes every lane");
            for (std::size_t i = 0; i < run.results.size(); ++i)
                check(run.results[i].ids == solo_greedy(reqs[i], 256U), "C8 burst keeps solo IDs");
        }
    }
    {  // sampled lanes read their member row: the same ids as the ungrouped route
        const auto reqs = requests(6, 2U, false);
        Run grouped, plain;
        run_pair(grouped, reqs, opts(256, true), false, 4U);
        run_pair(plain, reqs, opts(256, true), false, 0U);
        check(!grouped.rank0.groups.empty() && plain.rank0.groups.empty(), "pair grouped sampled: grouped vs plain route");
        check(grouped.results.size() == 6U && plain.results.size() == 6U, "pair grouped sampled: every request finished");
        for (std::size_t i = 0; i < std::min(grouped.results.size(), plain.results.size()); ++i)
            check(grouped.results[i].ids == plain.results[i].ids,
                  "pair grouped sampled: request " + std::to_string(i + 1) + " ids == ungrouped route");
        check(grouped.rank1.trace == grouped.rank0.trace, "pair grouped sampled: rank 1 makes rank 0's calls");
    }
    {  // drafter: one live context at most (the default) groups and retires every context; two offer no groups
        const ScopedEnv requested("STRIX_SERVE_PREFILL_GROUP", "auto");
        const auto reqs = requests(4, 0U, false);
        Run one, two;
        for (const bool capped : {false, true}) {
            const auto env = [capped](const char* name) -> const char* {
                const std::string_view key(name);
                if (key == "STRIX_MM_SERVE_DSPARK_INFLIGHT") return "2";
                if (key == sv::kDrafterInflightEnv) return capped ? "1" : "0";
                return nullptr;
            };
            const auto policy = ms::pair_draft_policy(env, 4U, ds::Mode::on, ds::Prior::structural_v1, true);
            check(policy.cap_refusal == nullptr && policy.inflight == (capped ? 1U : 2U), "drafter cap bounds the two-rank context count");
            run_pair(capped ? one : two, reqs, opts(256, false, policy.inflight), false, 4U);
        }
        check(!one.rank0.groups.empty(), "pair grouped drafter 1: grouped");
        check(two.rank0.groups.empty(), "pair grouped drafter 2: no groups (contexts may live on two lanes)");
        check(std::ranges::any_of(strix::profile::process_declines().snapshot(), [](const auto& decline) {
            return decline.lever == "STRIX_SERVE_PREFILL_GROUP" &&
                   decline.reason == "minimax: grouped prefill cannot capture per-member drafter taps (drafter_inflight >= 2)";
        }), "explicit grouping refused for two retained contexts emits a decline receipt");
        for (std::size_t i = 0; i < std::min<std::size_t>(4U, one.results.size()); ++i)
            check(one.results[i].ids == solo_greedy(reqs[i], 256), "pair grouped drafter 1: ids == solo");
        check(one.rank1.trace == one.rank0.trace && !one.rank0.mismatch, "pair grouped drafter 1: ranks agree");
    }
    {  // a long prompt (another route class) runs alone
        auto reqs = requests(3, 0U, false);
        reqs[1].prompt.resize(50U, 7U);
        Run run;
        run_pair(run, reqs, opts(256, false), false, 4U);
        for (std::size_t i = 0; i < std::min<std::size_t>(3U, run.results.size()); ++i)
            check(run.results[i].ids == solo_greedy(reqs[i], 256), "pair grouped long prompt: ids == solo");
        const auto solo = std::count_if(run.rank0.trace.begin(), run.rank0.trace.end(), [](const std::string& t) {
            return t.rfind("P ", 0) == 0 && t.find(" 7 7 7") != std::string::npos;
        });
        check(solo == 1, "pair grouped long prompt: the INT4-regime prompt ran alone");
    }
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
    check(decoder.prefill_group_capacity().members == 0U, "decoder: no engine unit, no groups");
    engine.width = 4U;
    const auto capacity = decoder.prefill_group_capacity();
    const auto physical = capacity.single_pass();
    check(physical.members == 2U && physical.rows == 2U * engine.member_rows,
          "the scheduler receives the native row and member limits for one physical pass");
    check(capacity.members == 2U && capacity.passes == 1U,
          "decoder: group capacity = the lanes, units of the engine width");
    check(capacity.for_schedule(false, true).burst_rows == 0U &&
          capacity.for_schedule(false, true, true, 80U).burst_rows == 80U &&
          capacity.for_schedule(false, false, true).burst_rows == 0U,
          "MiniMax burst uses the native group limit and honors both controls");
    check(decoder.prefill_route_class(20U) == mc::kRouteGroup && decoder.prefill_route_class(48U) == mc::kRouteSolo &&
              decoder.prefill_route_class(65U) == mc::kRouteSolo,
          "decoder: route class (one EXL3 chunk groups)");
    const std::uint32_t same[] = {1U, 1U};
    const std::span<const std::uint32_t> two[] = {prompt, prompt};
    std::uint32_t firsts[2] = {};
    threw = false;
    try {
        decoder.prefill_group_first(same, two, firsts);
    } catch (const std::logic_error&) {
        threw = true;
    }
    check(threw, "decoder: a slot twice in one group is refused");
    const std::uint32_t pair_slots[] = {1U, 0U};
    decoder.prefill_group_first(pair_slots, two, firsts);
    check(decoder.frontier(0U) == 3U && decoder.frontier(1U) == 3U && engine.last.size() == 2U &&
              engine.last[0].first == 1U && engine.last[1].first == 0U,
          "decoder: a group sets every member's frontier; its score rows are the members in order");
}

void sampled_tap_lifetime() {
    FakeEngine engine(0, false, nullptr, 256);
    engine.has_drafter = true;
    auto options = opts(engine.cap, true, 2U);
    options.lane_spec = sv::PairLaneSpec::speculate;
    mc::Decoder decoder(engine, options);
    decoder.allocate_slots(2);
    const std::uint32_t wants[] = {1U};
    const std::uint32_t prompt[] = {1U, 2U, 3U};
    const sv::SlotRows lanes[] = {{0U, 8U}};
    const std::uint32_t tokens[] = {9U, 7U, 4U, 1U, 2U, 6U, 10U, 12U};
    std::uint32_t top[8]{};
    for (unsigned generation = 1U; generation <= 2U; ++generation) {
        decoder.bind_slot(0U, generation, wants);
        (void)decoder.prefill_slot_first(0U, prompt, true);
        check(engine.tap_pos[0] == 3U, "sampled taps: reassignment starts at the new prompt frontier");
        for (std::uint32_t n = 0; n <= 8U; ++n) {
            const auto prior = decoder.frontier(0);
            decoder.stage_slot_rows(lanes, tokens, top, true);
            check(engine.tap_pos[0] == prior, "sampled taps: no greedy publication during verification");
            if (!n) {
                const auto blocked = [](auto&& f) {
                    try { f(); } catch (const std::logic_error&) { return true; }
                    return false;
                };
                const std::uint32_t bad[] = {9U};
                check(blocked([&] { decoder.commit_slot_rows(lanes, tokens, bad); }) &&
                          blocked([&] { decoder.stage_slot_rows(lanes, tokens, top, true); }) &&
                          blocked([&] { decoder.release_slot(0); }) &&
                          blocked([&] { decoder.decode_slots({1U}, std::span(tokens).first(1), std::span(top).first(1)); }),
                      "sampled taps: an unresolved pass refuses bad keeps, buffer reuse and release");
            }
            decoder.commit_slot_rows(lanes, tokens, std::span(&n, 1));
            check(engine.tap_pos[0] == prior + n && decoder.frontier(0) == prior + n,
                  "sampled taps: discard or publish exactly the committed prefix at every depth");
        }
        decoder.release_slot(0U);
    }
}

void grouped_state_provenance() {
    FakeEngine engine(0, false, nullptr, 10000U);
    engine.width = 2;
    engine.member_rows = engine.int4_threshold = 9000U;
    auto options = opts(engine.cap, false);
    options.reuse_rows = 4096U;
    mc::Decoder<FakeEngine> decoder(engine, options);
    decoder.allocate_slots(2);
    using Purpose = sv::CohortBackend::LaneStatePurpose;
    const std::vector<std::uint32_t> tokens(8193U, 6U);
    const auto prompt = std::span(tokens);
    (void)decoder.prefill_slot_first(0, prompt, true);
    decoder.capture_slot(0, prompt);
    decoder.release_slot(0);
    const std::uint32_t slots[]{0, 1};
    const std::span<const std::uint32_t> group[]{prompt.first(4095), prompt.first(4096)};
    std::uint32_t firsts[2]{}, top{};
    decoder.prefill_group_first(slots, group, firsts);
    decoder.decode_slots({0}, prompt.first(1), std::span(&top, 1));
    const auto recycled = decoder.capture_slot_state(0, 4096, Purpose::prompt);
    const auto fresh = decoder.capture_slot_state(1, 4096, Purpose::prompt);
    check(decoder.slot_prefill_rows(recycled) == 4095 && decoder.slot_prefill_rows(fresh) == 4096,
          "grouped state certifies only the rows of this occupant's prefill");
    for (auto slot : slots) {
        decoder.capture_slot(slot, prompt.first(4096));
        decoder.release_slot(slot);
    }
    const std::uint32_t traits[]{0, 0, 8193};
    check(decoder.resident_prefix_rows(0, prompt, traits) == 0 &&
          decoder.resident_prefix_rows(1, prompt, traits) == 4096 && decoder.frontier(1) == 0,
          "resident probe is pure and decode cannot finish the chunk");
    for (const auto rows : {4095U, 4096U, 4097U, 8193U}) {
        const std::uint32_t request[]{0, 0, rows};
        check(decoder.resident_prefix_rows(1, prompt.first(rows), request) == (rows > 4096U ? 4096U : 0U),
              "resident restore leaves an anchor at either side of the alignment boundary");
    }
    decoder.bind_slot(0, 2, traits);
    check(!decoder.restore_slot_state(0, recycled, 4096) && engine.imports.empty(),
          "a decoded boundary is never imported as prefill");
    const auto encoded = decoder.encode_slot_state(fresh);
    const auto loaded = decoder.decode_slot_state(encoded);
    check(decoder.restore_slot_state(0, loaded, 4096) && decoder.frontier(0) == 4096,
          "fresh group member survives a save and reload");
    for (unsigned field : {0U, 8U, 9U}) {
        auto malformed = encoded;
        if (field == 9) malformed.pop_back();
        else malformed[field] = 2U;
        bool refused = false;
        try { (void)decoder.decode_slot_state(std::move(malformed)); }
        catch (const std::runtime_error&) { refused = true; }
        check(refused, "invalid prefill frontier, regime or payload must be refused");
    }
}

void paired_prefix_regimes(bool named) {
    constexpr std::uint64_t capacity = 10000U;
    auto options = opts(capacity, false);
    options.reuse_rows = 1024;
    options.state_budget = 1U << 20;
    Pipe pipe;
    FakeEngine lead_engine(0, true, &pipe, capacity), peer(1, true, &pipe, capacity);
    lead_engine.int4_threshold = peer.int4_threshold = 4096;
    std::string follower_error;
    std::thread follower([&] {
        try { (void)mc::follow(peer, peer, 1, options, [] {}); }
        catch (const std::exception& e) { follower_error = e.what(); }
    });
    try {
        auto lead = mc::make_lead(lead_engine, lead_engine, 1, options);
        sv::CohortRetention retention;
        retention.identity = {"fixture", "exact", "pair-v2", 1};
        retention.fixed_prefill_row_bytes = lead_engine.state_row_bytes();
        retention.resident = sv::CohortRetention::Resident::prompt;
        retention.policy.completed_turns = true;
        retention.policy.max_bytes = options.state_budget;
        sv::CohortLaneStore home(*lead.replica, retention);
        auto config = mc::config(capacity, false, 1);
        config.lane_home = &home;
        sv::CohortDecoder decoder(*lead.replica, config);
        std::vector<sv::CohortResult> results;
        auto turn = std::make_shared<sv::CohortTurn>();
        turn->metadata = {"turn", "chat", "pair", ""};
        turn->max_state_bytes = capacity * lead_engine.state_row_bytes();
        const auto run = [&](std::uint32_t rows, std::uint32_t suffix, std::uint64_t restored) {
            sv::CohortRequest r;
            r.id = results.size() + 1U;
            r.prompt.assign(rows, 5U);
            std::fill(r.prompt.begin() + 2048, r.prompt.end(), suffix);
            r.max_tokens = 4;
            r.traits = {0, 0, rows};
            if (named) r.turn = turn;
            decoder.submit(r);
            collect(decoder, results);
            const auto& result = results.at(r.id - 1U);
            check(result.error.empty() && result.ids == solo_greedy(r, capacity), "warm prefix changed the cold ids");
            check(result.restored == restored, "prefix regime at " + std::to_string(rows) + " got " +
                  std::to_string(result.restored) + " expected " + std::to_string(restored));
        };
        run(2049, 1, 0);
        run(5000, 1, 0);      // same prefix, now INT4
        run(8193, 2, 2048);   // follower sees 2049 tokens, both prompts were INT4
        run(8193, 2, 8192);   // preserve one anchor
        run(4095, 2, 0);      // cross back to the short-prompt regime
        run(4096, 2, 0);      // first row count in the long regime
        run(4097, 2, 4096);
        run(4096, 2, 3072);   // one anchor, aligned down to the previous 1024-row boundary
        check(home.stats().hits == 4 && !home.stats().capture_failed, "four certified warm hits");
        lead.close();
    } catch (const std::exception& e) {
        check(false, std::string("paired prefix run threw: ") + e.what());
        pipe.abort();
    }
    follower.join();
    check(follower_error.empty() && !lead_engine.mismatch && !peer.mismatch && lead_engine.trace == peer.trace,
          "prefix decisions agree on both ranks " + follower_error);
    check(lead_engine.imports == peer.imports && lead_engine.imports.size() == (named ? 4U : 0U),
          "rank-local prefix payloads agree");
}

// A context that yields to a resident prefix (bind_slot word 1): the prompt restores its reuse-aligned prefix and decodes
// without the context; a context that does not yield restores nothing and is opened by the cold prefill.
void yielding_context() {
    FakeEngine engine(0, false, nullptr, 64);
    engine.has_drafter = true;
    auto options = opts(64, false, 1U);
    options.reuse_rows = 4U;
    mc::Decoder<FakeEngine> decoder(engine, options);
    decoder.allocate_slots(2U);
    const std::vector<std::uint32_t> first{1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U, 10U};
    auto next = first;
    next.push_back(11U);
    next.push_back(12U);
    const std::uint32_t plain[] = {0U}, context[] = {1U}, yielding[] = {1U, 1U};
    decoder.bind_slot(0U, 1U, plain);
    (void)decoder.prefill_slot_first(0U, first, true);
    decoder.capture_slot(0U, first);
    decoder.release_slot(0U);
    check(!decoder.resident_prefix_rows(0, next, context) && decoder.resident_prefix_rows(0, next, yielding) == 8U &&
          decoder.resident_prefix_rows(0, next, plain) == 8U && !decoder.frontier(0), "pure drafter eligibility");
    decoder.bind_slot(0U, 2U, context);
    check(decoder.restore_slot(0U, next) == 0U, "decoder: a context that does not yield restores no prefix");
    (void)decoder.prefill_slot_first(0U, next, true);
    check(decoder.context(0U) && decoder.taps(), "decoder: the cold prefill opens the context");
    decoder.capture_slot(0U, next);
    decoder.release_slot(0U);
    decoder.bind_slot(0U, 3U, yielding);
    check(decoder.restore_slot(0U, next) == 8U, "decoder: a yielding context restores the reuse-aligned prefix");
    (void)decoder.prefill_slot_first(0U, std::span(next).subspan(8U), false);
    check(!decoder.context(0U) && !decoder.taps() && decoder.frontier(0U) == next.size(),
          "decoder: the restored prompt decodes without a context");
    decoder.release_slot(0U);
    decoder.bind_slot(1U, 4U, yielding);
    check(decoder.restore_slot(1U, next) == 0U, "decoder: no resident prefix, nothing to yield to");
    (void)decoder.prefill_slot_first(1U, next, true);
    check(decoder.context(1U), "decoder: a yielding context without a resident prefix is opened");
}

// The route's default by slots (record route of served B=1 decode: the private lead's lane speculator, DSpark block
// + lookup). A one-slot server must not take the cohort route unless STRIX_MM_SERVE_COHORT=1 asks for it.
void default_route_by_slots() {
    static_assert(!mc::default_route(0U) && !mc::default_route(1U), "one slot keeps the private lead");
    static_assert(mc::default_route(2U) && mc::default_route(8U), "two or more slots take the cohort route");
    check(!mc::default_route(1U), "default route: one slot -> private lead");
    check(mc::default_route(4U), "default route: four slots -> cohort");
}

// Focused tests for MM-1 & MM-2 P0 fixes:
// 1. Confidence population across single-slot draft() and packed draft_batch() + rollback flag.
// 2. Prefix-cache hit DSpark context snapshot/restore (SlotImage + disk roundtrip + resident slot).
// 3. Non-destructive excess-slot decline (no retire(mask) nuking existing live slots on concurrency spikes).
void confidence_population() {
    struct ScoredBatchEngine : FakeEngine {
        using FakeEngine::FakeEngine;
        std::array<double, ds::block> fixed_conf{0.91, 0.82, 0.73, 0.64, 0.55, 0.46, 0.37};
        void draft_batch(std::span<const sv::CohortProposal> lanes,
                         std::span<std::array<std::uint32_t, ds::block>> results,
                         std::span<std::vector<double>> probabilities) {
            if (!has_drafter || !taps) throw std::logic_error("scored batch: missing taps");
            const bool emit_conf = ms::dspark_confidence_enabled();
            for (const auto& lane : lanes) {
                std::vector<std::uint32_t> tokens;
                std::vector<double> prob;
                draft_local(lane.lane, lane.pending, lane.position, tokens, prob);
                std::copy_n(tokens.begin(), lane.room, results[lane.lane].begin());
                if (emit_conf) {
                    probabilities[lane.lane].assign(fixed_conf.begin(),
                                                    fixed_conf.begin() + static_cast<std::ptrdiff_t>(lane.room));
                } else {
                    probabilities[lane.lane].clear();
                }
            }
        }
    };
    ScoredBatchEngine engine(0, false, nullptr, 128);
    engine.has_drafter = true;
    engine.taps = true;
    auto options = opts(128, false, 2U, true);
    options.lane_spec = sv::PairLaneSpec::speculate;
    mc::Decoder<ScoredBatchEngine> decoder(engine, options);
    decoder.allocate_slots(2U);
    const std::uint32_t wants[] = {1U};
    const std::uint32_t prompt[] = {1U, 2U, 3U, 4U};
    decoder.bind_slot(0U, 1U, wants);
    (void)decoder.prefill_slot_first(0U, prompt, true);
    {
        const ScopedEnv conf_on("STRIX_MM_SERVE_DSPARK_CONFIDENCE", nullptr);
        check(ms::dspark_confidence_enabled() && ms::serve_dspark_confidence(nullptr, false) &&
                  !ms::serve_dspark_confidence("0", false) && !ms::serve_dspark_confidence(nullptr, true),
              "confidence policy: default on, honors opt-out and baseline");
        const sv::CohortProposal prop{0U, 5U, 1U, 4U, 0U, sv::CohortOutput::greedy};
        decoder.propose_slots(std::span(&prop, 1U));
        std::vector<std::uint32_t> tokens;
        std::vector<double> probability;
        decoder.propose_slot(0U, 5U, tokens, probability);
        check(tokens.size() == 5U && probability.size() == 5U &&
                  probability[0] == engine.fixed_conf[0] && probability[4] == engine.fixed_conf[4],
              "packed draft_batch populates per-position confidence through propose_slot");
    }
    {
        const ScopedEnv conf_off("STRIX_MM_SERVE_DSPARK_CONFIDENCE", "0");
        check(!ms::dspark_confidence_enabled(), "confidence rollback: STRIX_MM_SERVE_DSPARK_CONFIDENCE=0 disables it");
        const sv::CohortProposal prop{0U, 5U, 1U, 4U, 0U, sv::CohortOutput::greedy};
        decoder.propose_slots(std::span(&prop, 1U));
        std::vector<std::uint32_t> tokens;
        std::vector<double> probability;
        decoder.propose_slot(0U, 5U, tokens, probability);
        check(tokens.size() == 5U && probability.empty(),
              "confidence rollback: empty probabilities when STRIX_MM_SERVE_DSPARK_CONFIDENCE=0");
    }
    {
        const ScopedEnv conf_unset("STRIX_MM_SERVE_DSPARK_CONFIDENCE", nullptr);
        {
            const ScopedEnv base_mm("STRIX_MM_BASELINE", "1");
            const ScopedEnv base_global("STRIX_BASELINE", nullptr);
            check(!ms::dspark_confidence_enabled(),
                  "confidence baseline: STRIX_MM_BASELINE=1 disables dspark_confidence_enabled()");
        }
        {
            const ScopedEnv base_mm("STRIX_MM_BASELINE", nullptr);
            const ScopedEnv base_global("STRIX_BASELINE", "1");
            check(!ms::dspark_confidence_enabled(),
                  "confidence baseline: STRIX_BASELINE=1 disables dspark_confidence_enabled()");
        }
        {
            const ScopedEnv base_mm("STRIX_MM_BASELINE", "1");
            const ScopedEnv conf_on("STRIX_MM_SERVE_DSPARK_CONFIDENCE", "1");
            check(ms::dspark_confidence_enabled(),
                  "confidence baseline: explicit STRIX_MM_SERVE_DSPARK_CONFIDENCE=1 overrides baseline");
        }
    }
}

void prefix_hit_draft_context_restore() {
    struct DraftContextEngine : FakeEngine {
        using FakeEngine::FakeEngine;
        std::vector<ds::ContextSnapshot> rings;
        std::vector<std::pair<std::uint64_t, std::optional<ds::ContextSnapshot>>> prefill_boundaries;
        std::vector<std::uint64_t> imported_frontiers;
        std::uint64_t export_calls = 0;
        std::uint64_t reuse_rows = 0;
        std::uint64_t restored_contexts = 0;

        void init_rings(std::uint64_t reuse = 0U) {
            reuse_rows = reuse;
            restored_contexts = 0U;
            rings.assign(slots(), ds::ContextSnapshot{
                std::vector<std::uint16_t>(ds::kContextSnapshotKvElements, 0U),
                std::vector<std::uint16_t>(ds::kContextSnapshotKvElements, 0U),
                std::vector<std::int64_t>(ds::window, -1)});
            prefill_boundaries.assign(slots(), {0U, std::nullopt});
        }
        void retire(std::uint64_t mask) {
            restored_contexts &= ~mask;
            for (std::uint32_t s = 0; s < prefill_boundaries.size(); ++s)
                if ((mask >> s) & 1U) prefill_boundaries[s] = {0U, std::nullopt};
            FakeEngine::retire(mask);
        }
        std::uint32_t prefill(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0, bool context) {
            const bool has_restored = ((restored_contexts >> slot) & 1U) != 0U;
            restored_contexts &= ~(std::uint64_t{1} << slot);
            if (pos0 > 0U && context && !has_restored)
                throw std::runtime_error("fake prefill: stale/unqualified resident frontier");
            const auto next = FakeEngine::prefill(slot, tokens, pos0, context);
            const std::uint64_t total = pos0 + tokens.size();
            const std::uint64_t aligned_rows = reuse_rows ? (total - total % reuse_rows) : 0U;
            if (!(context && has_restored && aligned_rows > 0U && pos0 == aligned_rows &&
                  prefill_boundaries.at(slot).first == aligned_rows && prefill_boundaries.at(slot).second))
                prefill_boundaries.at(slot) = {0U, std::nullopt};
            if (context) {
                auto& r = rings.at(slot);
                for (std::size_t i = 0; i < tokens.size(); ++i) {
                    const std::uint64_t p = pos0 + i;
                    const std::size_t slot_p = p % ds::window;
                    r.positions[slot_p] = static_cast<std::int64_t>(p);
                    r.k[slot_p * ds::kv_width] = static_cast<std::uint16_t>((tokens[i] + 100U) & 0xFFFFU);
                    r.v[slot_p * ds::kv_width] = static_cast<std::uint16_t>((tokens[i] + 200U) & 0xFFFFU);
                    if (aligned_rows > 0U && p + 1U == aligned_rows) {
                        if (auto trimmed = ds::trim_context_snapshot(r, aligned_rows))
                            prefill_boundaries.at(slot) = {aligned_rows, std::move(*trimmed)};
                    }
                }
            }
            return next;
        }
        std::vector<std::uint32_t> step(std::span<const mm::Row> rows, std::uint64_t append) {
            auto next = FakeEngine::step(rows, append);
            if (append != 0U) {
                for (std::size_t first = 0; first < rows.size();) {
                    auto end = first + 1U;
                    const auto s = rows[first].slot;
                    while (end < rows.size() && rows[end].slot == s) ++end;
                    if ((append >> s) & 1U) {
                        std::size_t keep = 1U;
                        while (first + keep < end && rows[first + keep].token == next[first + keep - 1U]) ++keep;
                        auto& r = rings.at(s);
                        for (std::size_t k = 0; k < keep; ++k) {
                            const std::uint64_t p = rows[first + k].pos;
                            const std::size_t slot_p = p % ds::window;
                            r.positions[slot_p] = static_cast<std::int64_t>(p);
                            r.k[slot_p * ds::kv_width] = static_cast<std::uint16_t>((rows[first + k].token + 100U) & 0xFFFFU);
                            r.v[slot_p * ds::kv_width] = static_cast<std::uint16_t>((rows[first + k].token + 200U) & 0xFFFFU);
                        }
                    }
                    first = end;
                }
            }
            return next;
        }
        ds::ContextSnapshot export_draft_context(std::uint32_t slot, std::uint64_t requested_rows = 0U) {
            ++export_calls;
            if (requested_rows > 0U && slot < prefill_boundaries.size() &&
                prefill_boundaries[slot].second && prefill_boundaries[slot].first >= requested_rows) {
                if (auto trimmed = ds::trim_context_snapshot(*prefill_boundaries[slot].second, requested_rows))
                    return std::move(*trimmed);
            }
            return rings.at(slot);
        }
        void import_draft_context(std::uint32_t slot, const ds::ContextSnapshot& snap, std::uint64_t frontier) {
            auto verified = ds::trim_context_snapshot(snap, frontier);
            if (!verified) throw std::invalid_argument("fake import_draft_context: invalid snapshot");
            rings.at(slot) = *verified;
            prefill_boundaries.at(slot) = {frontier, std::move(*verified)};
            restored_contexts |= (std::uint64_t{1} << slot);
            imported_frontiers.push_back(frontier);
        }
    };

    // 1. Validate trim_context_snapshot canonical trimming and wrap rejection.
    {
        ds::ContextSnapshot snap{
            std::vector<std::uint16_t>(ds::kContextSnapshotKvElements, 0U),
            std::vector<std::uint16_t>(ds::kContextSnapshotKvElements, 0U),
            std::vector<std::int64_t>(ds::window, -1)};
        for (std::uint64_t p = 0; p < 16U; ++p) {
            snap.positions[p] = static_cast<std::int64_t>(p);
            snap.k[p * ds::kv_width] = static_cast<std::uint16_t>(p + 1U);
            snap.v[p * ds::kv_width] = static_cast<std::uint16_t>(p + 10U);
        }
        auto trimmed = ds::trim_context_snapshot(snap, 8U);
        check(trimmed.has_value() && trimmed->positions[7] == 7 && trimmed->positions[8] == -1 &&
                  trimmed->k[7 * ds::kv_width] == 8U && trimmed->k[8 * ds::kv_width] == 0U &&
                  trimmed->v[8 * ds::kv_width] == 0U,
              "trim_context_snapshot clears positions >= frontier to canonical zero");
        snap.positions[3] = -1;
        check(!ds::trim_context_snapshot(snap, 8U).has_value(),
              "trim_context_snapshot rejects snapshots missing a required window position");
    }

    // 2. Shared KV home (SlotImage) capture -> encode/decode -> restore preserves DSpark context at pos0 > 0.
    {
        DraftContextEngine engine(0, false, nullptr, 256, 2);
        engine.has_drafter = true;
        engine.init_rings(8U);
        auto options = opts(256, false, 2U);
        options.reuse_rows = 8U;
        mc::Decoder<DraftContextEngine> decoder(engine, options);
        decoder.allocate_slots(2U);

        const std::vector<std::uint32_t> p1{1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U, 10U};
        std::vector<std::uint32_t> p2 = p1;
        p2[8] = 11U; p2[9] = 12U; p2.push_back(13U);  // shares 8-row prefix

        const std::uint32_t yielding1[] = {1U, 1U, static_cast<std::uint32_t>(p1.size())};
        decoder.bind_slot(0U, 1U, yielding1);
        (void)decoder.prefill_slot_first(0U, p1, true);
        check(decoder.context(0U) && decoder.taps(), "prefix restore: cold prefill opens DSpark context");

        const auto captured = decoder.capture_slot_state(0U, 8U, sv::CohortBackend::LaneStatePurpose::prompt);
        const auto encoded = decoder.encode_slot_state(captured);
        const auto reloaded = decoder.decode_slot_state(encoded);
        decoder.capture_slot(0U, p1);
        decoder.release_slot(0U);

        // Restore into a different slot (slot 1) from reloaded SlotImage: DSpark must survive pos0 == 8!
        const std::uint32_t yielding2[] = {1U, 1U, static_cast<std::uint32_t>(p2.size())};
        decoder.bind_slot(1U, 2U, yielding2);
        check(decoder.restore_slot_state(1U, reloaded, 8U), "prefix restore: SlotImage restored into slot 1");
        check(engine.imported_frontiers.size() == 1U && engine.imported_frontiers.back() == 8U,
              "prefix restore: import_draft_context restored ring up to prefix frontier 8");
        (void)decoder.prefill_slot_first(1U, std::span(p2).subspan(8U), false);
        check(decoder.context(1U) && decoder.taps() && decoder.frontier(1U) == p2.size(),
              "prefix restore: DSpark stays enabled after pos0 > 0 suffix prefill");
        check(engine.rings[1].positions[7] == 7 && engine.rings[1].positions[8] == 8 &&
                  engine.rings[1].positions[10] == 10 && engine.rings[1].k[0] == 101U &&
                  engine.rings[1].k[10 * ds::kv_width] == 113U,
              "prefix restore: DSpark ring merges restored prefix [0..7] and suffix [8..10]");
        std::vector<std::uint32_t> drafts;
        std::vector<double> probs;
        decoder.propose_slot(1U, 7U, drafts, probs);
        check(!drafts.empty() && drafts.size() == probs.size(),
              "prefix restore: DSpark actively drafts after prefix-cache hit");
        decoder.release_slot(1U);

        // 3. Resident same-slot prefix reuse on slot 0 also preserves DSpark context.
        decoder.bind_slot(0U, 3U, yielding2);
        check(decoder.restore_slot(0U, p2) == 8U, "resident prefix restore: matched 8 rows on slot 0");
        (void)decoder.prefill_slot_first(0U, std::span(p2).subspan(8U), false);
        check(decoder.context(0U) && decoder.taps(),
              "resident prefix restore: DSpark context stays enabled after pos0 > 0");
        decoder.release_slot(0U);

        // 4. Restoring a plain SlotImage (captured without DSpark) still works and cleanly declines DSpark.
        const std::uint32_t plain_traits[] = {0U, 0U, static_cast<std::uint32_t>(p1.size())};
        decoder.bind_slot(0U, 4U, plain_traits);
        (void)decoder.prefill_slot_first(0U, p1, true);
        const auto plain_state = decoder.capture_slot_state(0U, 8U, sv::CohortBackend::LaneStatePurpose::prompt);
        decoder.release_slot(0U);
        decoder.bind_slot(1U, 5U, yielding2);
        check(decoder.restore_slot_state(1U, plain_state, 8U), "plain SlotImage restores cleanly for yielding request");
        (void)decoder.prefill_slot_first(1U, std::span(p2).subspan(8U), false);
        check(!decoder.context(1U), "plain SlotImage without draft context decodes without DSpark");
        decoder.release_slot(1U);

        // 5. [P2-A] restore_slot retires active context before import_draft_context, and release_slot clears
        //    restored_contexts when a restored slot is abandoned before prefill.
        decoder.bind_slot(0U, 6U, yielding1);
        (void)decoder.prefill_slot_first(0U, p1, true);
        decoder.capture_slot(0U, p1);
        // Do NOT release_slot(0U): slot 0 still has context_[0] == true when restore_slot runs.
        decoder.bind_slot(0U, 7U, yielding2);
        check(decoder.restore_slot(0U, p2) == 8U && ((engine.restored_contexts & 1U) != 0U),
              "restore_slot retires live context before import_draft_context so restored_contexts stays set");
        (void)decoder.prefill_slot_first(0U, std::span(p2).subspan(8U), false);
        check(decoder.context(0U) && ((engine.restored_contexts & 1U) == 0U),
              "prefill after active-slot restore_slot succeeds with DSpark enabled");
        decoder.capture_slot(0U, p2);
        decoder.release_slot(0U);

        decoder.bind_slot(0U, 8U, yielding2);
        check(decoder.restore_slot(0U, p2) == 8U && ((engine.restored_contexts & 1U) != 0U),
              "restore_slot sets restored_contexts before prefill");
        decoder.release_slot(0U);
        check((engine.restored_contexts & 1U) == 0U,
              "release_slot retires restored_contexts when slot is released before prefill");
    }

    // 3. [P1-A] 4096-entry DSpark ring wrap (reuse_rows == dspark::window == 4096, p1.size() >= 4200,
    //    and post-decode capture_slot at frontier >= 4250) + [P1-B] match_prefix coverage check.
    {
        constexpr std::uint64_t kCap = 12288U;
        constexpr std::uint64_t kReuse = ds::window;  // 4096
        DraftContextEngine engine(0, false, nullptr, kCap, 2);
        engine.has_drafter = true;
        engine.int4_threshold = kCap + 1U;
        engine.init_rings(kReuse);
        auto options = opts(kCap, false, 2U);
        options.reuse_rows = kReuse;
        mc::Decoder<DraftContextEngine> decoder(engine, options);
        decoder.allocate_slots(2U);

        std::vector<std::uint32_t> p1(4200U);
        for (std::size_t i = 0; i < p1.size(); ++i) p1[i] = static_cast<std::uint32_t>((i % 13U) + 1U);
        std::vector<std::uint32_t> p2(p1.begin(), p1.begin() + static_cast<std::ptrdiff_t>(kReuse));
        for (std::size_t i = 0; i < 120U; ++i) p2.push_back(static_cast<std::uint32_t>(((i + 7U) % 13U) + 1U));

        const std::uint32_t non_yielding1[] = {1U, 0U, static_cast<std::uint32_t>(p1.size())};
        const std::uint32_t non_yielding2[] = {1U, 0U, static_cast<std::uint32_t>(p2.size())};
        decoder.bind_slot(0U, 10U, non_yielding1);
        std::uint32_t tok = decoder.prefill_slot_first(0U, p1, true);
        check(decoder.context(0U) && decoder.frontier(0U) == 4200U,
              "4096-wrap: cold prefill of 4200 tokens opens DSpark context");
        // Confirm the live ring really wrapped positions [0..103] with [4096..4199].
        check(engine.rings[0].positions[0] == 4096 && engine.rings[0].positions[103] == 4199 &&
                  !ds::trim_context_snapshot(engine.rings[0], kReuse).has_value(),
              "4096-wrap: live ring wrapped past 4096 boundary before capture_slot_state");

        // capture_slot_state at 4096 must serve from the stashed prefill-boundary snapshot!
        const auto wrapped_state = decoder.capture_slot_state(0U, kReuse, sv::CohortBackend::LaneStatePurpose::prompt);
        const auto wrapped_encoded = decoder.encode_slot_state(wrapped_state);
        const auto wrapped_reloaded = decoder.decode_slot_state(wrapped_encoded);

        decoder.bind_slot(1U, 11U, non_yielding2);
        check(decoder.restore_slot_state(1U, wrapped_reloaded, kReuse),
              "4096-wrap: SlotImage restores DSpark context at 4096 despite live ring wrap");
        (void)decoder.prefill_slot_first(1U, std::span(p2).subspan(kReuse), false);
        check(decoder.context(1U) && decoder.frontier(1U) == p2.size() &&
                  engine.rings[1].positions[4095] == 4095 &&
                  engine.rings[1].positions[119] == 4215 &&
                  engine.rings[1].k[4095 * ds::kv_width] == static_cast<std::uint16_t>(p1[4095] + 100U) &&
                  engine.rings[1].k[119 * ds::kv_width] == static_cast<std::uint16_t>(p2[4215] + 100U),
              "4096-wrap: restored slot 1 keeps DSpark and merges [1..4095] + suffix [4096..4215]");
        decoder.release_slot(1U);

        // Advance slot 0 via 60 decode steps so frontier >= 4250 and the live ring wraps further.
        std::vector<std::uint32_t> committed = p1;
        const std::vector<std::uint32_t> slot0_vec{0U};
        for (std::uint32_t step = 0; step < 60U; ++step) {
            std::uint32_t next_tok = 0U;
            decoder.decode_slots(slot0_vec, std::span(&tok, 1U), std::span(&next_tok, 1U));
            committed.push_back(tok);
            tok = next_tok;
        }
        check(decoder.frontier(0U) == 4260U && engine.rings[0].positions[4259U % ds::window] == 4259,
              "4096-wrap: post-decode frontier >= 4250 wraps live ring further");

        // Named-turn post-decode capture_slot_state (rows = 4260, written = 4200, aligned = 4096) also preserves DSpark.
        const auto turn_state = decoder.capture_slot_state(0U, decoder.frontier(0U),
                                                           sv::CohortBackend::LaneStatePurpose::resume);
        const auto turn_reloaded = decoder.decode_slot_state(decoder.encode_slot_state(turn_state));
        decoder.bind_slot(1U, 12U, non_yielding2);
        check(decoder.restore_slot_state(1U, turn_reloaded, kReuse),
              "4096-wrap: post-decode named-turn SlotImage preserves DSpark at 4096");
        decoder.release_slot(1U);

        // Post-decode capture_slot at frontier >= 4250 must stash the 4096 boundary snapshot!
        decoder.capture_slot(0U, committed);
        decoder.release_slot(0U);

        decoder.bind_slot(0U, 13U, non_yielding2);
        check(decoder.restore_slot(0U, p2) == kReuse,
              "4096-wrap: post-decode capture_slot restores 4096 rows for non-yielding request");
        (void)decoder.prefill_slot_first(0U, std::span(p2).subspan(kReuse), false);
        check(decoder.context(0U) && decoder.frontier(0U) == p2.size(),
              "4096-wrap: post-decode resident restore preserves DSpark after suffix prefill");
        std::vector<std::uint32_t> drafts;
        std::vector<double> probs;
        decoder.propose_slot(0U, 7U, drafts, probs);
        check(!drafts.empty(), "4096-wrap: post-decode resident restored slot actively drafts");
        decoder.release_slot(0U);

        // [P1-B] match_prefix must check coverage for matched_n, not just .has_value().
        // Prefill an 8250-token prompt so the boundary snapshot is at 8192 (covering [4097..8191]).
        // A non-yielding request matching only 4096 rows needs [1..4095] (uncovered!) -> must return 0U!
        std::vector<std::uint32_t> p_long(8250U);
        for (std::size_t i = 0; i < p_long.size(); ++i) p_long[i] = static_cast<std::uint32_t>((i % 13U) + 1U);
        const std::uint32_t non_yielding_long[] = {1U, 0U, static_cast<std::uint32_t>(p_long.size())};
        decoder.bind_slot(0U, 14U, non_yielding_long);
        (void)decoder.prefill_slot_first(0U, p_long, true);
        decoder.capture_slot(0U, p_long);
        decoder.release_slot(0U);

        // p2 shares [0..4095] with p_long and diverges at 4096 -> matched_n = 4096, uncovered by 8192 snapshot.
        const std::uint32_t yielding2_long[] = {1U, 1U, static_cast<std::uint32_t>(p2.size())};
        check(decoder.resident_prefix_rows(0U, p2, non_yielding2) == 0U,
              "match_prefix: non-yielding request returns 0U when resident snapshot does not cover matched_n=4096");
        check(decoder.resident_prefix_rows(0U, p2, yielding2_long) == kReuse,
              "match_prefix: yielding request still matches 4096 when resident snapshot does not cover it");
        decoder.bind_slot(0U, 15U, non_yielding2);
        check(decoder.restore_slot(0U, p2) == 0U,
              "restore_slot: non-yielding request declines uncovered prefix to cold-prefill with DSpark");
        (void)decoder.prefill_slot_first(0U, p2, true);
        check(decoder.context(0U) && decoder.frontier(0U) == p2.size(),
              "match_prefix: non-yielding request cold-prefills with DSpark enabled");
        decoder.release_slot(0U);
    }
}

void excess_slot_decline() {
    FakeEngine engine(0, false, nullptr, 128, 4);
    engine.has_drafter = true;
    engine.width = 4U;
    auto options = opts(128, false, 1U);
    mc::Decoder<FakeEngine> decoder(engine, options);
    decoder.allocate_slots(4U);

    const std::uint32_t wants[] = {1U};
    const std::uint32_t p0[] = {1U, 2U, 3U, 4U};
    const std::uint32_t p1[] = {5U, 6U, 7U, 8U};

    // Slot 0 gets DSpark (1 / 1 inflight).
    decoder.bind_slot(0U, 1U, wants);
    (void)decoder.prefill_slot_first(0U, p0, true);
    check(decoder.context(0U) && decoder.taps(), "excess decline: slot 0 acquires DSpark context");

    const auto retires_before = std::count_if(engine.trace.begin(), engine.trace.end(),
                                              [](const std::string& t) { return t.rfind("X ", 0) == 0; });

    // Transient spike: slot 1 arrives while slot 0 is live. Slot 1 declines DSpark; slot 0 MUST keep it!
    decoder.bind_slot(1U, 2U, wants);
    (void)decoder.prefill_slot_first(1U, p1, true);
    const auto retires_after_solo = std::count_if(engine.trace.begin(), engine.trace.end(),
                                                  [](const std::string& t) { return t.rfind("X ", 0) == 0; });
    check(decoder.context(0U) && !decoder.context(1U) && decoder.taps() && retires_after_solo == retires_before,
          "excess decline: excess solo slot declines DSpark without retiring live slot 0");

    // Grouped prefill on slots 2 and 3 while slot 0 is live: slot 0 STILL keeps its DSpark context!
    const std::uint32_t group_slots[] = {2U, 3U};
    const std::span<const std::uint32_t> group_prompts[] = {p1, p1};
    std::uint32_t firsts[2]{};
    decoder.prefill_group_first(group_slots, group_prompts, firsts);
    const auto retires_after_group = std::count_if(engine.trace.begin(), engine.trace.end(),
                                                   [](const std::string& t) { return t.rfind("X ", 0) == 0; });
    check(decoder.context(0U) && !decoder.context(2U) && !decoder.context(3U) && decoder.taps() &&
              retires_after_group == retires_before,
          "excess decline: grouped prefill of new slots does not retire unrelated live slot 0");

    // After transient slots finish, slot 0 still drafts with DSpark.
    decoder.release_slot(1U);
    decoder.release_slot(2U);
    decoder.release_slot(3U);
    std::vector<std::uint32_t> drafts;
    std::vector<double> probs;
    decoder.propose_slot(0U, 7U, drafts, probs);
    check(decoder.context(0U) && !drafts.empty(),
          "excess decline: surviving slot 0 keeps drafting after spike subsides");

    // Once slot 0 finishes and releases, the next admitted slot can acquire DSpark again.
    decoder.release_slot(0U);
    check(!decoder.context(0U) && !decoder.taps(), "excess decline: release retires slot 0 and turns taps off");
    decoder.bind_slot(1U, 3U, wants);
    (void)decoder.prefill_slot_first(1U, p1, true);
    check(decoder.context(1U) && decoder.taps(), "excess decline: new slot acquires DSpark after cap frees");

    // End-to-end TP2 pair check with C=2 and drafter_inflight=1: slot 0 actively drafts while slot 1 declines cleanly.
    auto pair_reqs = requests(2);
    for (auto& r : pair_reqs) r.traits = {1U};
    Run pair_run;
    run_pair(pair_run, pair_reqs, opts(256, false, 1U), true);
    check(pair_run.follower_error.empty() && pair_run.rank0.trace == pair_run.rank1.trace &&
              !pair_run.rank0.mismatch && pair_run.results.size() == 2U,
          "excess decline pair C2 cap 1: both ranks agree and finish");
    check(pair_run.results[0].ids == solo_greedy(pair_reqs[0], 256) &&
              pair_run.results[1].ids == solo_greedy(pair_reqs[1], 256),
          "excess decline pair C2 cap 1: solo greedy parity preserved");
    check(std::count_if(pair_run.rank0.trace.begin(), pair_run.rank0.trace.end(),
                        [](const std::string& t) { return t.rfind("D 0 ", 0) == 0; }) > 0 &&
              pair_run.rank0.device_kept > 0U,
          "excess decline pair C2 cap 1: slot 0 actively drafted and kept device rows despite concurrent slot 1");
}

}  // namespace

int main() try {
    wide_target();
    pair_round_pricing();
    pair_lane_regime();
    wide_score_rows();
    default_route_by_slots();
    confidence_population();
    prefix_hit_draft_context_restore();
    excess_slot_decline();
    decoder_contract();
    yielding_context();
    pair_grouped();
    pair_prefix_reuse(false);
    pair_prefix_reuse(true);
    sampled_tap_lifetime();
    grouped_state_provenance();
    paired_prefix_regimes(false);
    paired_prefix_regimes(true);
    admission_hooks();
    session_pair();
    pair_greedy();
    pair_sampled();
    pair_sampled_drafts();
    pair_non_greedy_taps();
    pair_drafts();
    pair_slot_owner_drafts();
    wide_pair_drafts();
    single_windows();
    context_end();
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "minimax cohort tests: OK\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "UNCAUGHT EXCEPTION: " << e.what() << '\n';
    return 1;
}
