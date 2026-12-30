// DeepSeek V4.1 through the shared multi-request decoder (src/deepseek41/serve/ds41_cohort.hpp) on a fake batch engine
// with BatchForward's step / commit contract: a step's rows are segments of consecutive rows per slot, commit(slot, kept)
// keeps 1..R rows of the slot's segment of the LAST step, a state is captured whole at the slot's position.
// Checks: every request's ids == its solo greedy run (concurrent lanes, context-draft windows verified in one step and
// rolled back by commit); the shared KV home restores a follow-up's prompt + reply and prefills only the new rows; a
// refused install runs cold with the same ids; a capture away from the slot's position is refused; a burst of short
// prompts runs as grouped device passes (fresh slots, one pass per group) with every request's ids == solo.
#include "deepseek41/serve/ds41_cohort.hpp"
#include "deepseek41/serve/ds41_cohort_dspark.hpp"
#include "deepseek41/serve/ds41_cohort_samples.hpp"
#include "replica_test_transport.hpp"
#include "strix/serve/api.hpp"
#include "strix/serve/proposal_depth.hpp"
#include "strix/serve/bpe_tokenizer.hpp"
#include "strix/serve/deployment.hpp"
#include "strix/serve/final_logit_rows.hpp"
#include "strix/serve/job_sampling.hpp"
#include "strix/serve/logit_transform_selection.hpp"
#include "strix/serve/session_reservation.hpp"
#include "strix/serve/async_decode.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/cache_retention.hpp"
#include "strix/deepseek41_prefill.hpp"
#include "strix/serve/cohort_lane_store.hpp"
#include "strix/serve/cohort_session.hpp"
#include "strix/deepseek41/dspark/ds41_dspark_driver.hpp"
#include "strix/dist/transport.hpp"
#include "strix/serve/replicated_cohort.hpp"
#ifdef STRIX_DS41_TEST_PAIR
#include "strix/dist/communicator.hpp"
#include <hip/hip_runtime.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <string_view>
#include <cstring>
#include <cstdint>
#include <future>
#include <iostream>
#include <cstdlib>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef STRIX_DS41_TEST_PAIR
namespace strix::dist {
void enqueue_host_d2h_copy(void* mapped_host, const void* device, std::size_t bytes, hipStream_t) {
    std::memcpy(mapped_host, device, bytes);
}
// The route calibration's load kernel (STRIX_DIST_ROUTE=auto_loaded) has no host form: nothing to read here.
void enqueue_read_test(const void*, void*, std::size_t, int, unsigned, void*, hipStream_t) {}
}
#endif

namespace {

namespace ds = strix::deepseek41::serve;
namespace sv = strix::serve;
using strix::serve::CohortDecoder;
using strix::serve::CohortLaneStore;
using strix::serve::CohortRequest;
using strix::serve::CohortResult;
using strix::serve::CohortRetention;
using Rows = std::vector<std::uint32_t>;

std::atomic<int> failures{0};
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << "\n";
    }
}

constexpr std::uint32_t kVocab = 11;

// The greedy pick after a context: depends on the last two ids, so continuations repeat (context drafts land).
std::uint32_t next_id(const Rows& c) {
    const std::uint64_t a = c.empty() ? 0U : c.back();
    const std::uint64_t b = c.size() >= 2U ? c[c.size() - 2U] : 0U;
    return static_cast<std::uint32_t>((a * 3U + b * 5U + 1U) % kVocab);
}

Rows solo(const Rows& prompt, std::uint32_t max_tokens) {
    Rows c = prompt, out;
    out.push_back(next_id(c));
    while (out.size() < max_tokens) {
        c.push_back(out.back());
        out.push_back(next_id(c));
    }
    return out;
}

struct FakeOps {
    explicit FakeOps(std::uint32_t slots) : ctx(slots), reserved(slots, false) {}
    std::vector<Rows> ctx;
    std::vector<bool> reserved;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> last;  // the last step's segments: slot, rows
    Rows ids;
    std::uint64_t steps = 0, window_steps = 0, commits = 0, prefill_rows = 0, captures = 0, restores = 0;
    std::uint64_t group_passes = 0, group_members = 0;
    std::size_t row_limit = 16U;
    bool refuse = false;

    void reserve(std::uint32_t slot) {
        ctx.at(slot).clear();
        reserved.at(slot) = true;
    }
    void release(std::uint32_t slot) {
        ctx.at(slot).clear();
        reserved.at(slot) = false;
    }
    std::span<const std::uint32_t> step(std::span<const ds::CohortRow> rows) {
        last.clear();
        ids.clear();
        bool window = false;
        for (const auto& r : rows) {
            check(reserved.at(r.slot), "step row of a reserved slot");
            if (!last.empty() && last.back().first == r.slot) {
                ++last.back().second;
                window = true;
            } else {
                for (const auto& s : last) check(s.first != r.slot, "a slot's rows are one segment");
                last.emplace_back(r.slot, 1U);
            }
            check(last.back().second <= 8U, "a segment holds at most the window rows");
            ctx[r.slot].push_back(r.token);
            ids.push_back(next_id(ctx[r.slot]));
        }
        check(rows.size() <= row_limit, "a step holds at most the row limit");
        ++steps;
        window_steps += window ? 1U : 0U;
        return ids;
    }
    void commit(std::uint32_t slot, std::uint32_t kept) {
        bool found = false;
        for (const auto& s : last)
            if (s.first == slot) {
                found = true;
                check(kept >= 1U && kept < s.second, "commit keeps 1..R-1 rows (R kept needs no call)");
                ctx[slot].resize(ctx[slot].size() - (s.second - kept));
            }
        check(found, "commit of a slot of the last step");
        ++commits;
    }
    std::uint32_t prefill(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t at) {
        check(reserved.at(slot) && ctx[slot].size() == at, "prefill continues the slot's state");
        ctx[slot].insert(ctx[slot].end(), tokens.begin(), tokens.end());
        prefill_rows += tokens.size();
        return next_id(ctx[slot]);
    }
    std::uint32_t route_class(std::uint64_t) const { return 0U; }
    void prefill_group(std::span<const std::uint32_t> slots, std::span<const std::span<const std::uint32_t>> prompts,
                       std::span<std::uint32_t> firsts) {
        check(slots.size() >= 2U && prompts.size() == slots.size() && firsts.size() == slots.size(), "a group of 2+ members");
        for (std::size_t i = 0; i < slots.size(); ++i) {
            check(reserved.at(slots[i]) && ctx[slots[i]].empty(), "a group member starts in a fresh reserved slot");
            ctx[slots[i]].assign(prompts[i].begin(), prompts[i].end());
            prefill_rows += prompts[i].size();
            firsts[i] = next_id(ctx[slots[i]]);
        }
        ++group_passes;
        group_members += slots.size();
    }
    strix::session::RankState capture(std::uint32_t slot) {
        ++captures;
        auto copy = std::make_shared<const Rows>(ctx.at(slot));
        return {copy, copy->size() * 4U};
    }
    bool restore(std::uint32_t slot, const strix::session::RankState& state, std::uint64_t rows) {
        check(reserved.at(slot) && ctx[slot].empty(), "restore into a fresh reserved slot");
        if (refuse) return false;
        const auto& kept = *static_cast<const Rows*>(state.owner.get());
        check(kept.size() == rows, "the state holds the restored rows");
        ctx[slot] = kept;
        ++restores;
        return true;
    }
};

struct FakeHeadGraphs {
    using Stream = const void*;
    struct Programs {};

    template <class Work>
    void run(Programs*, std::size_t, Stream, Work&& submit) {
        submit();
    }
};

struct OverlapOps : FakeOps {
    using FakeOps::FakeOps;
    strix::serve::DecodeOverlapAfterSubmit<FakeHeadGraphs> head;
    std::uint64_t prepared_rounds = 0;

    void with_decode_overlap(strix::serve::DecodeOverlap& overlap, const strix::serve::DecodeOverlap::Forward& forward) {
        overlap.bind_stream(this, forward);
        prepared_rounds += overlap.prepared() ? 1U : 0U;
    }

    std::span<const std::uint32_t> step(std::span<const ds::CohortRow> rows) {
        std::span<const std::uint32_t> reply;
        head.run(nullptr, 0U, this, [&] { reply = FakeOps::step(rows); });
        return reply;
    }
};

ds::CohortDecoderConfig config(std::uint32_t slots, std::uint32_t max_draft) {
    ds::CohortDecoderConfig c;
    c.slots = slots;
    c.capacity = 4096;
    c.row_limit = 16;
    c.window_rows = 8;
    c.max_draft = max_draft;
    return c;
}

CohortRequest request(std::uint64_t id, Rows prompt, std::uint32_t max_tokens) {
    CohortRequest r;
    r.id = id;
    r.prompt = std::move(prompt);
    r.max_tokens = max_tokens;
    return r;
}

Rows prompt_of(std::uint32_t n, std::uint32_t seed) {
    Rows p;
    for (std::uint32_t k = 0; k < n; ++k) p.push_back((k * 7U + seed * 3U + 1U) % kVocab);
    return p;
}

void test_stream_overlap_scope() {
    const int stream = 0, unrelated = 0;
    unsigned calls = 0;
    bool submitted = false;
    auto prepare = [&]() noexcept { if (submitted) ++calls; };
    strix::serve::DecodeOverlap overlap(prepare);
    strix::serve::DecodeOverlapAfterSubmit<FakeHeadGraphs> head;
    bool failed = false;
    try {
        overlap.bind_stream(&stream, [&] {
            head.run(nullptr, 0U, &stream, [] { throw std::runtime_error("submission failed"); });
        });
    } catch (const std::runtime_error&) {
        failed = true;
    }
    check(failed && !overlap.prepared(), "failed head submission leaves the continuation unconsumed");
    head.run(nullptr, 0U, &stream, [&] { submitted = true; });
    check(!overlap.prepared(), "failed verify releases its stream binding");
    overlap.bind_stream(&stream, [&] {
        head.run(nullptr, 0U, &unrelated, [] {});
        check(!overlap.prepared(), "a different stream cannot consume the continuation");
        submitted = false;
        head.run(nullptr, 0U, &stream, [&] { submitted = true; });
        head.run(nullptr, 0U, &stream, [] {});
    });
    check(overlap.prepared() && calls == 1U, "the shared continuation runs once after submission");
}

void test_decode_overlap(std::uint32_t live, std::uint32_t max_draft) {
    const auto cfg = config(live, max_draft);
    const auto run = [&](auto& ops, bool supported) {
        auto backend = ds::make_ds41_cohort(ops, cfg);
        check(backend->supports_decode_overlap() == supported, "cohort advertises overlap only with a bound forward");
        auto scheduling = ds::ds41_cohort_scheduling(cfg);
        // Compare both overlap paths with the same row prices and draft policy.
        // Host timings of the fake forward can change either live policy.
        scheduling.learn_cost = false;
        scheduling.round_arms.enabled = false;
        scheduling.trace_steps = supported && strix::env_flag_default_off("STRIX_SERVE_STEP_TRACE");
        CohortDecoder dec(*backend, scheduling);
        // Timed decisions (the draft premium gate) read the decoder clock; a fixed step per read makes both runs
        // take the same decisions, so the step, verify and rollback counts compare the overlap path alone.
        dec.set_fake_clock(1e-3);
        for (std::uint32_t i = 0; i < live; ++i)
            dec.submit(request(i + 1U, prompt_of(16U, i), 24U + i % 3U));
        dec.run();
        return dec.take_finished();
    };
    FakeOps incumbent(live);
    OverlapOps bound(live);
    const auto reference = run(incumbent, false);
    const auto candidate = run(bound, true);
    const bool enabled = strix::env_flag_default_on("STRIX_SERVE_ASYNC_DECODE");
    check(bound.prepared_rounds == (enabled ? bound.steps : 0U) && bound.steps > 0U,
          "the shared resolver controls continuation submission for each cohort forward");
    check(bound.steps == incumbent.steps && bound.window_steps == incumbent.window_steps && bound.commits == incumbent.commits,
          "overlap keeps the DS41 step, verify and rollback counts");
    check(reference.size() == live && candidate.size() == live, "every overlap fixture request finished");
    for (const auto& result : candidate) {
        const auto i = static_cast<std::uint32_t>(result.id - 1U);
        const auto match = std::ranges::find(reference, result.id, &CohortResult::id);
        check(match != reference.end() && result.error.empty() && result.ids == match->ids &&
                  result.ids == solo(prompt_of(16U, i), 24U + i % 3U),
              "bound and incumbent DS41 cohort IDs equal the solo reference");
    }
}

CohortRetention retention() {
    CohortRetention ret;
    ret.identity = {"deepseek-v4.1-fake", "exact", "ds41-attention-state-v1", 1};
    ret.policy.max_entries = 8;
    ret.policy.max_bytes = 1U << 20;
    return ret;
}

// Stepped prompts: an Ops whose prefill is one whole-prompt task of fixed units (the device prefill's default pieces).
// A unit is the indivisible exact work item; the decoder's pieces step it while the batch forward decodes other slots.
struct SteppingOps : FakeOps {
    explicit SteppingOps(std::uint32_t slots, std::uint32_t unit_rows) : FakeOps(slots), unit(unit_rows) {}
    std::uint32_t unit;
    std::optional<std::uint32_t> open;
    Rows task;
    std::uint64_t read = 0, units = 0, begins = 0, cancels = 0, steps_inside = 0, steps_at_begin = 0;
    std::vector<std::uint64_t> unit_ends;  // every unit's end row, all tasks in order
    void prefill_begin(std::uint32_t slot, std::span<const std::uint32_t> prompt) {
        check(!open.has_value(), "one stepped task at a time");
        check(reserved.at(slot) && ctx[slot].empty(), "a stepped prompt starts in a fresh reserved slot");
        open = slot;
        task.assign(prompt.begin(), prompt.end());
        read = 0U;
        ++begins;
        steps_at_begin = steps;
    }
    bool prefill_advance(std::uint32_t slot, std::uint64_t rows, std::uint32_t& next) {
        check(open == slot, "advance of the open task");
        while (read < task.size() && read < rows) {
            read = std::min<std::uint64_t>(read + unit, task.size());  // whole units of the task's own plan
            unit_ends.push_back(read);
            ++units;
        }
        if (read < task.size()) return false;
        ctx[slot] = task;
        prefill_rows += task.size();
        next = next_id(ctx[slot]);
        steps_inside += steps - steps_at_begin;
        open.reset();
        return true;
    }
    void prefill_cancel(std::uint32_t slot) {
        if (open == slot) open.reset();
        ++cancels;
    }
};

// A long joiner into a running C3 cohort: its prompt is read in pieces with decode rounds between them, the joiner's
// units are those of its solo task (cut where the task cuts, whatever the pieces), every request's ids == solo; with
// pieces off (STRIX_SERVE_PROMPT_PIECES=0 resolves to rows 0) the joiner holds the lanes for its whole prompt.
void test_stepped_joiner(bool pieces) {
    const std::string name = std::string("stepped joiner ") + (pieces ? "on" : "off");
    SteppingOps ops(4, 48U);
    auto cfg = config(4, 7);
    cfg.prompt_piece_rows = pieces ? 64U : 0U;
    auto backend = ds::make_ds41_cohort(ops, cfg);
    const auto sched = ds::ds41_cohort_scheduling(cfg);
    check(pieces == (sched.prompt_slice_decoding == 64U), name + ": the shared binder resolved the pieces");
    check(backend->prompt_steps() && backend->prompt_piece_rule().align == 1U, name + ": the backend steps its task");
    CohortDecoder dec(*backend, sched);
    std::vector<CohortRequest> reqs;
    for (std::uint32_t i = 0; i < 3; ++i) reqs.push_back(request(40U + i, prompt_of(12U + i, i), 60U));
    for (const auto& r : reqs) dec.submit(r);
    for (int s = 0; s < 4; ++s) dec.step();
    const auto joiner = request(49U, prompt_of(700U, 9U), 6U);
    dec.submit(joiner);
    dec.run();
    const auto res = dec.take_finished();
    check(res.size() == 4U, name + ": every request finished");
    for (const auto& r : res) {
        const CohortRequest& q = r.id == joiner.id ? joiner : reqs.at(r.id - 40U);
        check(r.error.empty() && r.ids == solo(q.prompt, static_cast<std::uint32_t>(q.max_tokens)),
              name + ": ids == solo for " + std::to_string(r.id) + (r.error.empty() ? "" : " (" + r.error + ")"));
    }
    // the joiner's unit ends are its solo task's (48, 96, ..., 700) whatever the pieces were
    std::vector<std::uint64_t> want;
    for (std::uint64_t e = 48U; e < 700U; e += 48U) want.push_back(e);
    want.push_back(700U);
    const bool tail_equal = ops.unit_ends.size() >= want.size() &&
        std::equal(want.begin(), want.end(), ops.unit_ends.end() - static_cast<std::ptrdiff_t>(want.size()));
    if (pieces) {
        check(ops.begins >= 1U && tail_equal, name + ": the joiner ran its solo units in order");
        check(ops.steps_inside > 0U, name + ": the lanes decoded while the joiner's task was open (" +
                                         std::to_string(ops.steps_inside) + " steps)");
    } else {
        check(ops.begins == 0U && ops.steps_inside == 0U, name + ": whole prompts, no stepped task");
    }
}

// Co-arrived long prompts (> burst_rows and > prompt_piece_rows) under ds41_cohort_scheduling finish prefill back to
// back before the first decode round (no stepped-task interleaving or mid-decode stalls); IDs == solo.
void test_long_burst_admission() {
    SteppingOps ops(4, 48U);
    auto cfg = config(4, 7);
    cfg.prompt_piece_rows = 64U;
    cfg.group = {.members = 4U, .rows = 128U, .member_rows = 128U, .passes = 1U,
                 .burst_rows = 128U, .burst_requires_admission = true};
    cfg.group_policy.max_rows = 128U;
    cfg.group_policy.short_rows = 128U;
    auto backend = ds::make_ds41_cohort(ops, cfg);
    const auto sched = ds::ds41_cohort_scheduling(cfg);
    check(sched.burst_admission && sched.prompt_slice_decoding == 64U, "long burst: burst_admission and pieces bound");
    CohortDecoder dec(*backend, sched);
    std::vector<CohortRequest> reqs;
    for (std::uint32_t i = 0; i < 4U; ++i) reqs.push_back(request(60U + i, prompt_of(300U + i * 5U, i + 1U), 8U));
    for (const auto& r : reqs) dec.submit(r);
    dec.run();
    const auto res = dec.take_finished();
    check(res.size() == reqs.size(), "long burst: every request finished");
    for (const auto& r : res) {
        const auto& q = reqs.at(r.id - 60U);
        check(r.error.empty() && r.ids == solo(q.prompt, static_cast<std::uint32_t>(q.max_tokens)),
              "long burst: ids == solo for " + std::to_string(r.id));
    }
    check(ops.begins == 0U && ops.steps_inside == 0U,
          "long burst: co-arrived >burst_rows prompts prefill whole before decode starts");
}

// Burst prefix sharing beside bounded pieces: the producer runs the unbounded schedule's call up to its checkpoint (a
// whole call, the slot holds the state there), the followers restore it; ids == solo.
void test_burst_prefix_pieces() {
    const std::string name = "burst prefix with pieces";
    SteppingOps ops(4, 48U);
    auto cfg = config(4, 7);
    cfg.prefix_block = 64U;
    cfg.prompt_piece_rows = 64U;
    auto backend = ds::make_ds41_cohort(ops, cfg);
    CohortLaneStore home(*backend, retention());
    auto sched = ds::ds41_cohort_scheduling(cfg);
    sched.lane_home = &home;
    CohortDecoder dec(*backend, sched);
    const auto doc = prompt_of(300, 5);
    std::vector<CohortRequest> reqs;
    for (std::uint32_t i = 0; i < 4; ++i) {
        Rows p = doc;
        if (i == 3U) p.push_back(9U);
        reqs.push_back(request(70U + i, p, 12U + i));
    }
    for (const auto& r : reqs) dec.submit(r);
    dec.run();
    const auto res = dec.take_finished();
    check(res.size() == reqs.size(), name + ": every request finished");
    std::uint64_t restored = 0;
    for (const auto& r : res)
        for (const auto& q : reqs)
            if (q.id == r.id) {
                check(r.error.empty() && r.ids == solo(q.prompt, static_cast<std::uint32_t>(q.max_tokens)),
                      name + ": ids == solo for " + std::to_string(r.id) + (r.error.empty() ? "" : " (" + r.error + ")"));
                restored += r.restored;
            }
    check(restored == 3U * 256U && dec.burst_prefix_checkpoints() == 1U,
          name + ": three lanes restored the 256-row boundary (" + std::to_string(restored) + ")");
}

// The same burst while another lane decodes (the bounded pieces are live): the producer's boundary (256 rows) lies
// beyond its first 64-row piece. The scheduler announces the checkpoint ahead, the stepped layer holds those pieces
// and makes the unbounded schedule's call to the checkpoint; no contract error, ids == solo, the followers restore.
void test_burst_prefix_beyond_first_piece() {
    const std::string name = "burst prefix beyond the first piece";
    SteppingOps ops(4, 48U);
    auto cfg = config(4, 7);
    cfg.prefix_block = 64U;
    cfg.prompt_piece_rows = 64U;
    auto backend = ds::make_ds41_cohort(ops, cfg);
    CohortLaneStore home(*backend, retention());
    auto sched = ds::ds41_cohort_scheduling(cfg);
    sched.lane_home = &home;
    check(sched.prompt_slice_decoding == 64U, name + ": bounded pieces resolved");
    CohortDecoder dec(*backend, sched);
    std::vector<CohortRequest> reqs;
    reqs.push_back(request(80U, prompt_of(12U, 3U), 80U));
    dec.submit(reqs.front());
    for (int s = 0; s < 4; ++s) dec.step();
    const auto doc = prompt_of(300, 6);
    for (std::uint32_t i = 0; i < 2; ++i) {
        Rows p = doc;
        p.push_back(20U + i);
        reqs.push_back(request(81U + i, p, 10U));
        dec.submit(reqs.back());
    }
    bool threw = false;
    try {
        dec.run();
    } catch (const std::exception& ex) {
        threw = true;
        check(false, name + ": run threw (" + ex.what() + ")");
    }
    if (threw) return;
    const auto res = dec.take_finished();
    check(res.size() == reqs.size(), name + ": every request finished");
    for (const auto& r : res)
        for (const auto& q : reqs)
            if (q.id == r.id)
                check(r.error.empty() && r.ids == solo(q.prompt, static_cast<std::uint32_t>(q.max_tokens)),
                      name + ": ids == solo for " + std::to_string(r.id) + (r.error.empty() ? "" : " (" + r.error + ")"));
    check(dec.burst_prefix_checkpoints() == 1U, name + ": one boundary checkpoint (" +
                                                std::to_string(dec.burst_prefix_checkpoints()) + ")");
}

void test_concurrent(std::uint32_t max_draft) {
    const std::string name = "concurrent lanes (max_draft " + std::to_string(max_draft) + ")";
    FakeOps ops(4);
    const auto cfg = config(4, max_draft);
    auto backend = ds::make_ds41_cohort(ops, cfg);
    CohortDecoder dec(*backend, ds::ds41_cohort_scheduling(cfg));
    std::vector<CohortRequest> reqs;
    for (std::uint32_t i = 0; i < 7; ++i) reqs.push_back(request(10U + i, prompt_of(5U + i * 9U, i), 20U + i * 7U));
    for (const auto& r : reqs) dec.submit(r);
    dec.run();
    const auto res = dec.take_finished();
    check(res.size() == reqs.size(), name + ": every request finished");
    for (const auto& r : res)
        for (const auto& q : reqs)
            if (q.id == r.id)
                check(r.error.empty() && r.ids == solo(q.prompt, static_cast<std::uint32_t>(q.max_tokens)),
                      name + ": ids == solo for " + std::to_string(r.id) + (r.error.empty() ? "" : " (" + r.error + ")"));
    if (max_draft != 0U) {
        check(ops.window_steps > 0U, name + ": draft windows verified inside the step");
        check(ops.commits > 0U, name + ": rejected draft rows rolled back by commit");
    } else {
        check(ops.window_steps == 0U && ops.commits == 0U, name + ": plain rows only");
    }
}

void test_wide_cohort() {
    constexpr std::uint32_t slots = 64U;
    constexpr std::uint32_t pass_rows = 8U;
    FakeOps ops(slots);
    ops.row_limit = pass_rows;
    auto cfg = config(slots, 0U);
    cfg.row_limit = pass_rows;
    auto backend = ds::make_ds41_cohort(ops, cfg);
    auto schedule = ds::ds41_cohort_scheduling(cfg);
    bool pool_ready = false;
    schedule.request_fits = [&](const CohortRequest&) { return pool_ready; };
    CohortDecoder dec(*backend, std::move(schedule));
    const auto prompt = prompt_of(3U, 2U);
    const auto expected = solo(prompt, 8U);
    for (std::uint32_t i = 0; i < slots; ++i) dec.submit(request(i + 1U, prompt, 8U));
    dec.step();
    check(dec.live() == 0U, "cohort waits while the allocator has no contiguous reservation");
    pool_ready = true;
    dec.run();
    check(dec.peak_live() == slots, "logical slots can exceed physical rows");
    const auto results = dec.take_finished();
    check(results.size() == slots, "all wide cohort lanes finish");
    for (const auto& result : results)
        check(result.error.empty() && result.ids == expected, "wide cohort lane equals solo");
    check(sv::cohort_pool_positions(std::nullopt, slots, pass_rows, cfg.capacity) == pass_rows * cfg.capacity,
          "wide cohort defaults to pooling the physical pass's context budget");
    check(sv::cohort_pool_positions(0U, slots, pass_rows, cfg.capacity) == 0U &&
              sv::cohort_pool_positions(std::nullopt, pass_rows, pass_rows, cfg.capacity) == 0U,
          "explicit zero and narrow cohort keep dedicated positions");
}

// BatchForward's KV allocator (reserve / release / reset / capacity / pool_free_positions): a pool of `pool` positions
// plus 16 per slot, first fit in units of 8 with 8 of slack per reservation; without a pool every slot owns the context.
struct FakeKvPool {
    FakeKvPool(std::uint32_t slots, std::uint32_t context, std::uint32_t pool)
        : max(context), pooled(pool != 0U), held(slots, 0U), begin(slots, 0U), units(slots, 0U) {
        if (pooled) free[0] = std::uint64_t{pool} + 16U * slots;
    }
    bool reserve(std::uint32_t slot, std::uint32_t positions) {
        if (positions > max) return false;
        if (!pooled) {
            held.at(slot) = max;
            return true;
        }
        const std::uint64_t need = (std::uint64_t{positions} + 7U) / 8U * 8U + 8U;
        release(slot);
        const auto it = std::find_if(free.begin(), free.end(), [&](const auto& f) { return f.second >= need; });
        if (it == free.end()) return false;
        const auto at = it->first, left = it->second - need;
        free.erase(it);
        if (left != 0U) free[at + need] = left;
        begin[slot] = at;
        units[slot] = need;
        held[slot] = positions;
        live_now += 1U;
        peak_live = std::max(peak_live, live_now);
        full_context += positions == max ? 1U : 0U;
        return true;
    }
    void release(std::uint32_t slot) {
        if (!pooled || units.at(slot) == 0U) return;
        auto it = free.emplace(begin[slot], units[slot]).first;
        if (it != free.begin()) {
            const auto prev = std::prev(it);
            if (prev->first + prev->second == it->first) {
                prev->second += it->second;
                free.erase(it);
                it = prev;
            }
        }
        const auto next = std::next(it);
        if (next != free.end() && it->first + it->second == next->first) {
            it->second += next->second;
            free.erase(next);
        }
        units[slot] = 0U;
        held[slot] = 0U;
        live_now -= 1U;
    }
    void reset(std::uint32_t) { ++resets; }
    [[nodiscard]] std::uint32_t capacity(std::uint32_t slot) const { return held.at(slot); }
    [[nodiscard]] std::uint64_t pool_free_positions() const {
        std::uint64_t best = 0;
        for (const auto& [at, len] : free) best = std::max(best, len);
        return best >= 16U ? (best - 8U) / 8U * 8U : 0U;
    }

    std::uint32_t max;
    bool pooled;
    std::vector<std::uint32_t> held;
    std::vector<std::uint64_t> begin, units;
    std::map<std::uint64_t, std::uint64_t> free;
    std::uint64_t resets = 0, live_now = 0, peak_live = 0, full_context = 0;
};

// The serve binding of the cohort's KV room (CohortEngineOps: bind_slot / reserve / release over CohortSlotRoom).
struct PoolOps : FakeOps {
    PoolOps(std::uint32_t slots, std::uint32_t context, std::uint32_t pool_positions)
        : FakeOps(slots), pool(slots, context, pool_positions), room(pool, pool_positions, sv::ReservationRule{context, 1U, 1U, 1U}) {}
    void bind_slot(std::uint32_t slot, std::span<const std::uint32_t> traits) {
        check(traits.size() == 1U, "one reservation word per request");
        room.bind(slot, traits.front());
    }
    void reserve(std::uint32_t slot) {
        room.reserve(slot);
        FakeOps::reserve(slot);
    }
    void release(std::uint32_t slot) {
        room.release(slot);
        FakeOps::release(slot);
    }
    FakeKvPool pool;
    sv::CohortSlotRoom<FakeKvPool> room;
};

// A position pool reserves per request whatever the slot count is against the step's row limit: an explicit pool
// with slots <= row_limit used to take the whole context for every slot from a pool that holds fewer contexts.
void test_pool_binding(std::uint32_t slots) {
    constexpr std::uint32_t pass_rows = 8U, context = 4096U;
    const std::string name = "pool binding (slots " + std::to_string(slots) + ", row limit 8)";
    {
        // Saturation and release on the allocator binding: a pool of 48 positions (+ 16 per slot) and requests of
        // 40 positions (48 units each).
        FakeKvPool pool(slots, context, 48U);
        sv::CohortSlotRoom<FakeKvPool> room(pool, 48U, sv::ReservationRule{context, 1U, 1U, 1U});
        const auto whole = pool.pool_free_positions();
        const auto fit = static_cast<std::uint32_t>((48U + 16U * slots) / 48U);
        check(room.pooled(), name + ": the room follows the allocator's pool");
        check(room.request_positions(31U, 8U) == 40U, name + ": a request reserves prompt + max_tokens + 1");
        bool refused = false;
        try {
            (void)room.request_positions(context, 8U);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        check(refused, name + ": a request no empty pool holds is refused at admission");
        for (std::uint32_t slot = 0; slot < fit; ++slot) {
            check(room.fits(40U), name + ": room before saturation");
            room.bind(slot, 40U);
            room.reserve(slot);  // the fresh request keeps its bound reservation
            check(pool.capacity(slot) == 40U, name + ": the slot holds its request's positions, not the context");
        }
        check(pool.resets == fit && pool.full_context == 0U, name + ": no slot took the whole context from the pool");
        check(!room.fits(40U), name + ": the pool is saturated");
        bool no_room = false;
        try {
            room.bind(fit, 40U);
        } catch (const std::runtime_error&) {
            no_room = true;
        }
        check(no_room, name + ": a reservation past saturation is refused");
        room.release(0U);
        check(room.fits(40U), name + ": a release returns its positions");
        room.bind(fit, 40U);
        check(pool.capacity(fit) == 40U && pool.capacity(0U) == 0U, name + ": the freed range is reused");
        for (std::uint32_t slot = 0; slot <= fit; ++slot) room.release(slot);
        check(pool.pool_free_positions() == whole && pool.live_now == 0U, name + ": every range returns and merges");
    }
    {
        // Dedicated slots: no per-request reservation, every slot owns the context.
        FakeKvPool pool(slots, context, 0U);
        sv::CohortSlotRoom<FakeKvPool> room(pool, 0U, sv::ReservationRule{context, 1U, 1U, 1U});
        check(!room.pooled() && room.request_positions(31U, 8U) == 0U && room.fits(context),
              name + ": dedicated slots reserve nothing per request");
        bool invalid = false;
        try {
            room.bind(0U, 40U);
        } catch (const std::invalid_argument&) {
            invalid = true;
        }
        room.reserve(0U);
        check(invalid && pool.capacity(0U) == context, name + ": a dedicated slot holds the context");
    }
    // The decoder over the binding: a pool of two contexts serves every slot at once (prompt + max_tokens + 1 each),
    // and a pool that holds two requests makes the others wait for a release.
    for (const std::uint32_t pool_positions : {2U * context, 32U}) {
        PoolOps ops(slots, context, pool_positions);
        ops.row_limit = pass_rows;
        auto cfg = config(slots, 0U);
        cfg.capacity = context;
        cfg.row_limit = pass_rows;
        auto backend = ds::make_ds41_cohort(ops, cfg);
        auto schedule = ds::ds41_cohort_scheduling(cfg);
        schedule.request_fits = [&](const CohortRequest& r) { return r.traits.empty() || ops.room.fits(r.traits.front()); };
        CohortDecoder dec(*backend, std::move(schedule));
        const auto prompt = prompt_of(5U, 3U);
        const auto expected = solo(prompt, 8U);
        for (std::uint32_t i = 0; i < slots + 2U; ++i) {
            auto r = request(i + 1U, prompt, 8U);
            r.traits = {ops.room.request_positions(r.prompt.size(), r.max_tokens)};
            check(r.traits.front() == 14U, name + ": the request's pooled reservation");
            dec.submit(std::move(r));
        }
        dec.run();
        const auto results = dec.take_finished();
        check(results.size() == slots + 2U, name + ": every pooled request finishes");
        for (const auto& result : results)
            check(result.error.empty() && result.ids == expected,
                  name + ": pooled lane equals solo" + (result.error.empty() ? "" : " (" + result.error + ")"));
        check(ops.pool.full_context == 0U, name + ": no request took the whole context");
        if (pool_positions == 32U) {
            // 14 positions = 24 units; 32 + 16 x slots units in the pool
            const auto fit = (32U + 16U * slots) / 24U;
            check(ops.pool.peak_live == std::min<std::uint64_t>(fit, slots), name + ": the pool bounds the live requests");
        } else {
            check(ops.pool.peak_live == slots, name + ": every slot is served from the pool at once");
        }
        check(ops.pool.live_now == 0U, name + ": every reservation was released");
    }
}

void test_group() {
    const std::string name = "grouped short prompts";
    FakeOps ops(4);
    auto cfg = config(4, 7);
    cfg.group.members = 4;
    cfg.group.rows = 256;
    cfg.group.member_rows = 64;
    auto backend = ds::make_ds41_cohort(ops, cfg);
    CohortDecoder dec(*backend, ds::ds41_cohort_scheduling(cfg));
    std::vector<CohortRequest> reqs;
    for (std::uint32_t i = 0; i < 6; ++i) reqs.push_back(request(40U + i, prompt_of(12U + i * 5U, i + 3U), 18U + i * 3U));
    for (const auto& r : reqs) dec.submit(r);
    dec.run();
    const auto res = dec.take_finished();
    check(res.size() == reqs.size(), name + ": every request finished");
    for (const auto& r : res)
        for (const auto& q : reqs)
            if (q.id == r.id)
                check(r.error.empty() && r.ids == solo(q.prompt, static_cast<std::uint32_t>(q.max_tokens)),
                      name + ": ids == solo for " + std::to_string(r.id) + (r.error.empty() ? "" : " (" + r.error + ")"));
    check(ops.group_passes > 0U && ops.group_members >= 2U * ops.group_passes, name + ": the burst ran grouped passes");
    // without a group capacity the same burst runs solo prompts only
    FakeOps solo_ops(4);
    auto solo_cfg = config(4, 7);
    auto solo_backend = ds::make_ds41_cohort(solo_ops, solo_cfg);
    CohortDecoder solo_dec(*solo_backend, ds::ds41_cohort_scheduling(solo_cfg));
    for (const auto& r : reqs) solo_dec.submit(r);
    solo_dec.run();
    check(solo_dec.take_finished().size() == reqs.size() && solo_ops.group_passes == 0U, name + ": no capacity, no groups");
}

void test_opt_in_prefill_burst() {
    const auto run = [](std::string_view mode) {
        auto cfg = config(4U, 0U);
        cfg.decode_route = strix::serve::DecodeRoute::automatic;
        // The pair agreed this capacity before the scheduler received it.
        cfg.group = {.members = 8U, .rows = 1024U, .member_rows = 512U};
        cfg.group_policy = strix::serve::PrefillGroupPolicy::from_env(
            [mode](const char* name) { return std::string_view(name) == "STRIX_SERVE_PREFILL_GROUP" ? std::string(mode) : std::string{}; })
            .sized_to_pass(1024U);
        FakeOps ops(4U);
        auto backend = ds::make_ds41_cohort(ops, cfg);
        auto schedule = ds::ds41_cohort_scheduling(cfg);
        check(schedule.burst_admission && cfg.decode_route == strix::serve::DecodeRoute::automatic &&
              cfg.group_policy.max_members == 8U && cfg.group_policy.max_rows == 1024U &&
              cfg.group_policy.short_rows == 513U, "DS41 prefill knobs preserve the cohort defaults");
        const auto cap = backend->prompt_group_capacity();
        check(cap.for_schedule(false, true, schedule.prompt_group.requested_grouping()).burst_rows ==
              (mode == "auto" ? 1024U : 0U), "DS41 burst window requires explicit grouping");
        // Two groups each fit exactly. On the second pass the burst does not
        // charge decode anchors to the lanes still waiting for their first step.
        schedule.max_num_batched_tokens = 694U;
        CohortDecoder dec(*backend, std::move(schedule));
        std::vector<CohortRequest> reqs;
        for (std::uint32_t i = 0; i < 4U; ++i) {
            reqs.push_back(request(i, prompt_of(347U, i + 3U), 4U));
            dec.submit(reqs.back());
        }
        dec.run();
        const auto results = dec.take_finished();
        check(results.size() == reqs.size(), "DS41 opt-in burst completes every request");
        for (const auto& result : results)
            check(result.error.empty() && result.ids == solo(reqs.at(result.id).prompt, 4U),
                  "DS41 group and burst modes preserve solo IDs");
        return ops.group_members;
    };
    check(run("auto") == 4U, "DS41 explicitly requested cold burst groups both pairs under the token cap");
    check(run("") < 4U, "DS41 implicit auto keeps the incumbent prompt/anchor budget");
    check(run("0") == 0U, "DS41 policy off admits no group");
}


CohortResult run_one(CohortDecoder& dec, CohortRequest r) {
    const auto id = r.id;
    dec.submit(std::move(r));
    dec.run();
    for (auto& res : dec.take_finished())
        if (res.id == id) return res;
    throw std::runtime_error("request did not finish");
}

void test_home() {
    const std::string name = "shared KV home";
    FakeOps ops(2);
    const auto cfg = config(2, 0);
    auto backend = ds::make_ds41_cohort(ops, cfg);
    CohortLaneStore home(*backend, retention());
    auto sched = ds::ds41_cohort_scheduling(cfg);
    sched.lane_home = &home;
    CohortDecoder dec(*backend, sched);
    const auto p = prompt_of(40, 3);
    const auto a = run_one(dec, request(1, p, 9));
    check(a.error.empty() && a.ids == solo(p, 9) && a.restored == 0, name + ": first request == solo, cold");
    Rows next = p;
    next.insert(next.end(), a.ids.begin(), a.ids.end());
    for (std::uint32_t k = 0; k < 6; ++k) next.push_back((k * 4U + 2U) % kVocab);
    const auto before = ops.prefill_rows;
    const auto b = run_one(dec, request(2, next, 11));
    check(b.error.empty() && b.ids == solo(next, 11), name + ": restored follow-up == solo");
    check(b.restored == p.size() + a.ids.size() - 1U, name + ": prompt + reply restored (" + std::to_string(b.restored) + ")");
    check(ops.prefill_rows - before == next.size() - b.restored,
          name + ": only the new rows were prefilled (" + std::to_string(ops.prefill_rows - before) + ")");
    check(ops.restores == 1U && ops.captures >= 2U, name + ": one install, checkpoints captured");
    ops.refuse = true;
    const auto c = run_one(dec, request(3, next, 11));
    check(c.error.empty() && c.restored == 0 && c.ids == b.ids, name + ": refused install runs cold, same ids");
    ops.refuse = false;
}

// A burst of requests with the same long prompt (edit C8): the first lane reads it and hands the home a checkpoint at
// the last shared block boundary; the others wait at admission, then restore that checkpoint and read only the rest.
void test_burst_prefix(bool on) {
    const std::string name = std::string("burst prefix sharing ") + (on ? "on" : "off");
    FakeOps ops(4);
    auto cfg = config(4, 7);
    cfg.prefix_block = on ? 64U : 0U;
    auto backend = ds::make_ds41_cohort(ops, cfg);
    CohortLaneStore home(*backend, retention());
    auto sched = ds::ds41_cohort_scheduling(cfg);
    sched.lane_home = &home;
    CohortDecoder dec(*backend, sched);
    const auto doc = prompt_of(300, 5);
    std::vector<CohortRequest> reqs;
    for (std::uint32_t i = 0; i < 4; ++i) {
        Rows p = doc;
        if (i == 3U) p.push_back(9U);  // one prompt longer by a row: it shares the same boundary
        reqs.push_back(request(70U + i, p, 12U + i));
    }
    for (const auto& r : reqs) dec.submit(r);
    dec.run();
    const auto res = dec.take_finished();
    check(res.size() == reqs.size(), name + ": every request finished");
    std::uint64_t restored = 0;
    for (const auto& r : res)
        for (const auto& q : reqs)
            if (q.id == r.id) {
                check(r.error.empty() && r.ids == solo(q.prompt, static_cast<std::uint32_t>(q.max_tokens)),
                      name + ": ids == solo for " + std::to_string(r.id) + (r.error.empty() ? "" : " (" + r.error + ")"));
                restored += r.restored;
            }
    if (on) {
        check(restored == 3U * 256U, name + ": three lanes restored the 256-row boundary (" + std::to_string(restored) + ")");
        check(dec.burst_prefix_waits() >= 1U && dec.burst_prefix_checkpoints() == 1U,
              name + ": waits, one boundary checkpoint (" + std::to_string(dec.burst_prefix_waits()) + ", " +
                  std::to_string(dec.burst_prefix_checkpoints()) + ")");
        check(ops.prefill_rows == 300U + 3U * 44U + 1U, name + ": the shared rows were read once (" +
              std::to_string(ops.prefill_rows) + ")");
    } else {
        check(restored == 0U && dec.burst_prefix_waits() == 0U, name + ": every lane reads its whole prompt");
    }
}

void test_group_preserves_prefix_checkpoint() {
    FakeOps ops(4);
    auto cfg = config(4, 0);
    cfg.prefix_block = 8U;
    cfg.group.members = 4U;
    cfg.group.rows = 256U;
    cfg.group.member_rows = 64U;
    auto backend = ds::make_ds41_cohort(ops, cfg);
    CohortLaneStore home(*backend, retention());
    auto sched = ds::ds41_cohort_scheduling(cfg);
    sched.lane_home = &home;
    const auto shared = prompt_of(17, 5);
    const std::vector<CohortRequest> requests = {
        request(0, shared, 8), request(1, shared, 9), request(2, prompt_of(15, 2), 10)};
    CohortDecoder dec(*backend, sched);
    for (const auto& r : requests) dec.submit(r);
    dec.run();
    const auto results = dec.take_finished();
    check(results.size() == requests.size(), "checkpoint and group: every request finished");
    check(dec.burst_prefix_checkpoints() == 1U, "checkpoint and group: the whole-prompt group does not skip the checkpoint");
    for (const auto& r : results) {
        const auto& expected = requests.at(r.id);
        check(r.error.empty() && r.ids == solo(expected.prompt, static_cast<std::uint32_t>(expected.max_tokens)),
              "checkpoint and group: ids == solo");
        if (r.id == 1U) check(r.restored == 16U, "checkpoint and group: the waiter restores the shared rows");
    }
}

void test_live_decode_route() {
    using strix::serve::DecodeRoute;
    check(strix::serve::resolve_decode_route(DecodeRoute::automatic, 0U) == DecodeRoute::cohort &&
          strix::serve::resolve_decode_route(DecodeRoute::automatic, 1U) == DecodeRoute::native &&
          strix::serve::resolve_decode_route(DecodeRoute::automatic, 2U) == DecodeRoute::cohort &&
          strix::serve::resolve_decode_route(DecodeRoute::cohort, 1U) == DecodeRoute::cohort,
          "only a singleton dispatches to native in automatic mode");
    FakeOps ops(8U);
    const auto cfg = config(8U, 0U);
    auto backend = ds::make_ds41_cohort(ops, cfg);
    auto scheduling = ds::ds41_cohort_scheduling(cfg);
    scheduling.decode_route = DecodeRoute::automatic;
    CohortDecoder decoder(*backend, scheduling);
    const auto long_prompt = prompt_of(23U, 1U);
    const auto short_prompt = prompt_of(7U, 2U);
    decoder.submit(CohortRequest{31U, long_prompt, 14U, {}});
    decoder.step();
    decoder.step();
    decoder.submit(CohortRequest{32U, short_prompt, 4U, {}});
    std::vector<CohortResult> finished;
    for (unsigned step = 0; step < 32U && !decoder.idle(); ++step) {
        decoder.step();
        for (auto& result : decoder.take_finished()) finished.push_back(std::move(result));
    }
    check(decoder.idle() && finished.size() == 2U, "native/cohort transitions completed both requests");
    for (const auto& result : finished) {
        if (result.id == 31U) {
            check(result.error.empty() && result.ids == solo(long_prompt, 14U) &&
                  result.native_steps > 1U && result.native_steps < result.steps,
                  "long request preserved IDs across native -> cohort -> native");
        } else {
            check(result.id == 32U && result.error.empty() && result.ids == solo(short_prompt, 4U) &&
                  result.native_steps == 0U, "short request used the cohort while the long request was live");
        }
    }
}

void test_prefix_producers() {
    using Purpose = sv::CohortBackend::LaneStatePurpose;
    FakeOps ops(2);
    auto cfg = config(2U, 7U);
    ds::Ds41CohortDecoder<FakeOps> d(ops, cfg);
    check(!d.decode_rows_reusable(), "lookup windows lack prompt parity");
    const auto p = prompt_of(32U, 9U);
    const auto id = d.prefill_slot_first(0U, p, true);
    check(d.capture_slot_state(0U, p.size(), Purpose::prompt).owner != nullptr, "prompt-only checkpoint");
    Rows out(1);
    d.decode_slots({0U}, Rows{id}, out);
    bool refused = false;
    try {
        (void)d.capture_slot_state(0U, p.size() + 1U, Purpose::prompt);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused && ops.captures == 1U, "cannot relabel a consumed speculative reply as prefill");
    const auto view = d.capture_slot_state(0U, p.size() + 1U, Purpose::view);
    check(view.owner != nullptr, "producer-specific view survives");
    d.release_slot(0U);
    check(!d.restore_slot_state(1U, view, p.size() + 1U) && ops.restores == 0U,
          "restoring a speculative view cannot turn it into a fresh prompt");
    d.release_slot(1U);

    strix::deepseek41::PrefillOptions prefill;
    prefill.prompt_q8_f16 = true;
    const sv::PrefixCompatibility fixed{};
    for (const auto n : {255U, 256U, 257U}) {
        auto r = request(n, prompt_of(n, 5U), 3U);
        const auto pin = strix::deepseek41::DevicePrefill::prompt_route_of(prefill, n);
        fixed.constrain(r, pin);
        check(r.reuse == (n < 256U) && r.retain == r.reuse, "only the unpinned route may use an untagged home");
    }
    const sv::PrefixCompatibility band{4096U};
    for (const auto n : {4095U, 4096U, 8128U, 8192U, 8193U, 32768U, 32769U}) {
        auto r = request(n, prompt_of(n, 5U), 3U);
        band.constrain(r, 0U);
        check(r.reuse == (n < 4096U) && r.retain == r.reuse, "length-dependent producer or a cut through its band");
    }
    cfg.prefix_block = 64U;
    auto backend = ds::make_ds41_cohort(ops, cfg);
    CohortLaneStore home(*backend, retention());
    auto scheduling = ds::ds41_cohort_scheduling(cfg);
    scheduling.lane_home = &home;
    CohortDecoder decoder(*backend, scheduling);
    for (const auto n : {255U, 256U, 257U}) {
        auto r = request(n, prompt_of(n, 5U), 3U);
        fixed.constrain(r, strix::deepseek41::DevicePrefill::prompt_route_of(prefill, n));
        decoder.submit(std::move(r));
    }
    decoder.run();
    const auto results = decoder.take_finished();
    check(results.size() == 3U && decoder.burst_prefix_checkpoints() == 0U, "no cross-pin burst checkpoint");
    for (const auto& r : results)
        check(r.error.empty() && r.restored == 0U && r.ids == solo(prompt_of(static_cast<std::uint32_t>(r.id), 5U), 3U),
              "cross-pin extension runs cold with the same ids");
}

void test_capture_position() {
    FakeOps ops(1);
    const auto cfg = config(1, 0);
    ds::Ds41CohortDecoder<FakeOps> d(ops, cfg);
    const auto p = prompt_of(6, 1);
    (void)d.prefill_slot_first(0, p, true);
    bool refused = false;
    try {
        (void)d.capture_slot_state(0, 4, strix::serve::CohortBackend::LaneStatePurpose::prompt);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "a capture away from the slot's position is refused");
    const auto st = d.capture_slot_state(0, 6, strix::serve::CohortBackend::LaneStatePurpose::prompt);
    check(st.owner != nullptr && ops.captures == 1U, "a capture at the slot's position");
    bool late = false;
    try {
        ds::Ds41CohortDecoder<FakeOps> bad(ops, ds::CohortDecoderConfig{1, 64, 16, 8, 8});
    } catch (const std::invalid_argument&) {
        late = true;
    }
    check(late, "max_draft + 1 above the window rows is refused");
}

namespace dsp = strix::ds41::dspark;

dsp::Draft synthetic_draft(Rows history, std::uint32_t anchor) {
    const auto position = history.size();
    dsp::Draft draft;
    draft.tokens[0] = anchor;
    for (std::size_t i = 0; i < dsp::block_size; ++i) {
        history.push_back(draft.tokens[i]);
        auto next = next_id(history);
        // Produce both accepted prefixes and first-row rejections, independently of window width.
        if (i == position % 3U) next = (next + 1U) % kVocab;
        draft.tokens[i + 1U] = next;
        draft.confidence[i] = 4.0F;
    }
    return draft;
}

struct SoloDraftTarget final : dsp::SpeculativeTarget {
    Rows history;
    std::uint32_t step(std::uint32_t token) override {
        history.push_back(token);
        return next_id(history);
    }
    void main_hidden(std::span<float> out) const override { out.front() = static_cast<float>(history.back()); }
};

struct SoloDrafter final : dsp::Drafter {
    Rows taps;
    void append(std::span<const float> hidden, std::uint32_t rows) override {
        for (std::uint32_t r = 0; r < rows; ++r)
            taps.push_back(static_cast<std::uint32_t>(hidden[std::size_t{r} * dsp::main_width]));
    }
    dsp::Draft draft(std::uint32_t anchor) override { return synthetic_draft(taps, anchor); }
};

struct DraftOps : OverlapOps {
    DraftOps(std::uint32_t slots, std::uint32_t rank_id, std::uint32_t draft_ranks)
        : OverlapOps(slots), taps(slots), rank(rank_id), ranks(draft_ranks) {}
    std::vector<Rows> taps;
    std::vector<ds::CohortRow> staged;
    std::vector<std::vector<std::pair<std::uint32_t, std::uint32_t>>> verifies;
    strix::dist::Transport* link = nullptr;
    std::uint32_t rank, ranks;
    std::size_t draft_calls = 0, kept_rows = 0, mixed_windows = 0;

    std::uint32_t prefill(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t at) {
        const auto first = FakeOps::prefill(slot, tokens, at);
        taps[slot] = ctx[slot];
        return first;
    }
    void prefill_group(std::span<const std::uint32_t> slots, std::span<const std::span<const std::uint32_t>> prompts,
                       std::span<std::uint32_t> firsts) {
        FakeOps::prefill_group(slots, prompts, firsts);
        for (const auto slot : slots) taps[slot] = ctx[slot];
    }
    std::span<const std::uint32_t> step(std::span<const ds::CohortRow> rows) {
        staged.assign(rows.begin(), rows.end());
        auto& verify = verifies.emplace_back();
        for (const auto& row : rows) verify.emplace_back(row.slot, row.token);
        const auto top = OverlapOps::step(rows);
        if (std::ranges::count_if(last, [](const auto& segment) { return segment.second > 1U; }) > 1) ++mixed_windows;
        return top;
    }
    void keep_rows(std::uint32_t slot, std::uint32_t first, std::uint32_t count, std::uint32_t next) {
        if (strix::spec::pair_round::slot_drafter_rank(slot, ranks) != rank) return;
        for (const auto& row : std::span(staged).subspan(first, count)) {
            check(row.slot == slot, "committed taps select the correct verify segment");
            taps[slot].push_back(row.token);
        }
        kept_rows += count;
        check(taps[slot] == ctx[slot] && next == next_id(ctx[slot]), "only kept rows and their last pick reach the drafter");
    }
    dsp::Draft draft(std::uint32_t slot, std::uint32_t anchor, std::uint64_t position, std::uint32_t room) {
        check(strix::spec::pair_round::slot_drafter_rank(slot, ranks) == rank, "only the slot owner drafts");
        check(taps[slot] == ctx[slot] && taps[slot].size() == position && anchor == next_id(taps[slot]),
              "DSpark receives the committed taps and the pending anchor");
        check(room > 0U && room <= dsp::block_size, "DSpark receives the usable proposal depth");
        ++draft_calls;
        return synthetic_draft(taps[slot], anchor);
    }
    std::uint64_t proposal_exchanges = 0;
    void exchange_drafts(std::span<const std::byte> out, std::span<std::byte> in) {
        ++proposal_exchanges;
        if (!link) throw std::logic_error("unexpected two-rank draft");
        link->exchange(out, in);
    }
};

Rows solo_dspark(const sv::GenerationJob& job) {
    SoloDraftTarget target;
    SoloDrafter drafter;
    dsp::SpeculativeStats stats;
    auto ids = dsp::generate_speculative(target, drafter, job.prompt, static_cast<std::uint32_t>(job.max_tokens),
                                          dsp::WindowPolicy{}, &stats);
    check(stats.verified > 0U, "CLI oracle exercised DSpark");
    for (const auto stop : job.stop_tokens) {
        const auto at = std::ranges::find(ids, stop);
        if (at != ids.end()) ids.erase(at + 1, ids.end());
    }
    return ids;
}

void check_served_dspark(sv::CohortBackend& target, DraftOps& ops, const ds::CohortDecoderConfig& cfg, unsigned requests) {
    sv::GenerationQueue queue;
    auto scheduling = ds::ds41_cohort_scheduling(cfg);
    scheduling.learn_cost = false;
    sv::CohortSession server(queue, target, scheduling);
    server.set_fake_clock(1.0);
    std::vector<std::shared_ptr<sv::GenerationTicket>> tickets;
    std::vector<Rows> expected;
    for (unsigned i = 0; i < requests; ++i) {
        sv::GenerationJob job;
        job.prompt = prompt_of(17U + i % 4U, i);
        job.max_tokens = 20U + i % 4U;
        // Keep the C8 fixture full through the first decode round. The other
        // widths exercise early stop and slot replacement.
        if (requests != 8U && i % 5U == 4U) job.stop_tokens.push_back(solo(job.prompt, 8U).back());
        expected.push_back(solo_dspark(job));
        tickets.push_back(queue.submit(std::move(job)));
        if (!tickets.back()) throw std::runtime_error("DSpark fixture queue capacity");
    }
    for (unsigned step = 0; step < 100; ++step) {
        const auto snapshot = queue.snapshot();
        if (snapshot.running == 0U && snapshot.queued == 0U) break;
        server.runtime().step(false);
    }
    std::uint64_t proposed = 0;
    for (std::size_t i = 0; i < tickets.size(); ++i) {
        bool done = false;
        const auto actual = tickets[i]->wait(std::chrono::milliseconds(0), done, false);
        check(done && tickets[i]->error().empty() && actual == expected[i], "served request ids == solo DSpark CLI ids");
        proposed += tickets[i]->stats().proposed;
    }
    if (cfg.draft_ranks != 0U) {
        check(proposed > 0U && ops.kept_rows > 0U && ops.draft_calls > 0U, "DSpark exercised in the served requests");
        if (requests >= 2U) check(ops.mixed_windows > 0U, "two drafted lanes verify together");
        if (requests == 8U)
            check(std::ranges::any_of(ops.verifies, [](const auto& rows) { return rows.size() == 16U; }),
                  "C8 measures a joint pass of eight anchors and eight drafts");
    } else {
        check(proposed == 0U && ops.draft_calls == 0U, "speculation opt-out keeps plain rows");
    }
}

ds::CohortDecoderConfig draft_config(std::uint32_t ranks) {
    auto cfg = config(8U, ranks != 0U ? dsp::block_size : 0U);
    cfg.context_draft = false;
    cfg.draft_ranks = ranks;
    cfg.draft_live = 8U;
    cfg.price_mixed_rows = ranks != 0U;
    cfg.group.members = 8U;
    cfg.group.rows = 1024U;
    cfg.group.member_rows = 512U;
    return cfg;
}

void test_speculative_prefix_producer() {
    // A verification pass can leave state different from prefill of the same
    // consumed reply. A prompt checkpoint is still useful to the next turn.
    DraftOps ops(8U, 0U, 1U);
    const auto cfg = draft_config(1U);
    auto backend = ds::make_ds41_cohort(ops, cfg);
    check(!backend->decode_rows_reusable(), "DSpark verification rows are not prefill checkpoints");
    CohortLaneStore home(*backend, retention());
    auto scheduling = ds::ds41_cohort_scheduling(cfg);
    scheduling.lane_home = &home;
    if (scheduling.lane_speculation.enabled)
        backend->bind_lanes(std::make_unique<ds::Ds41LaneDraft>(*backend, scheduling));
    CohortDecoder dec(*backend, scheduling);
    const auto prompt = prompt_of(40, 3);
    const auto a = run_one(dec, request(1U, prompt, 9U));
    check(a.error.empty() && a.ids == solo(prompt, 9U) && ops.draft_calls > 0U, "verified cold continuation");
    auto next = prompt;
    next.insert(next.end(), a.ids.begin(), a.ids.end());
    next.push_back(4U);
    const auto b = run_one(dec, request(2U, next, 6U));
    check(b.error.empty() && b.ids == solo(next, 6U), "restored prompt and recomputed reply agree with cold");
    check(b.restored > 0U && b.restored <= prompt.size() && home.stats().terminal_kept == 0U,
          "only prefill rows may be restored across speculative requests");
}

void test_dspark_binding() {
    for (const auto requests : {1U, 2U, 4U, 8U, 16U}) {
        for (const auto ranks : {0U, 1U}) {
            DraftOps ops(8U, 0U, ranks);
            const auto cfg = draft_config(ranks);
            auto backend = ds::make_ds41_cohort(ops, cfg);
            const auto scheduling = ds::ds41_cohort_scheduling(cfg);
            if (scheduling.lane_speculation.enabled)
                backend->bind_lanes(std::make_unique<ds::Ds41LaneDraft>(*backend, scheduling));
            check_served_dspark(*backend, ops, cfg, requests);
        }
    }
}

void test_served_width_policy() {
    auto cfg = draft_config(2U);
    auto scheduling = ds::ds41_cohort_scheduling(cfg);
    check(scheduling.verify_first_device_draft, "priced DSpark rounds verify their depth-one probe");
    check(scheduling.max_draft_by_live[7] == 1U, "eight anchors can each verify one proposal in sixteen rows");
    check(scheduling.max_draft_by_live.back() == 0U, "the live ceiling also applies to priced rounds");
    for (const auto width : {24U, 32U}) {
        cfg.row_limit = width;
        cfg.sample_batch = true;
        scheduling = ds::ds41_cohort_scheduling(cfg);
        check(scheduling.max_draft_by_live[7] == width / 8U - 1U, "eight sampled lanes fill a wide verify step");
        check(scheduling.max_draft_by_live[8] == 0U, "the eight-lane draft cap still applies");
    }
    cfg.row_limit = 8U;
    scheduling = ds::ds41_cohort_scheduling(cfg);
    check(scheduling.max_draft_by_live[7] == 0U, "eight anchors leave no proposal room in an eight-row pass");
}

void test_mixed_sampling() {
    struct SamplingOps : FakeOps {
        using FakeOps::FakeOps;
        std::uint32_t sample(std::uint32_t row, strix::TokenSampler&, std::uint64_t position) {
            check(row == 1U && position == 3U, "sample uses the second segment and its target position");
            return 7U;
        }
    } ops(2U);
    auto backend = ds::make_ds41_cohort(ops, config(2U, 1U));
    const Rows prompt{1U, 2U};
    backend->prefill(0U, prompt, true);
    backend->prefill(1U, prompt, true);
    std::array groups{sv::CohortGroup{0U, 2U, false}, sv::CohortGroup{1U, 1U, true}};
    const std::array inputs{backend->prefill_top(1U), 0U, backend->prefill_top(1U)};
    std::array<std::uint32_t, 3> top{};
    backend->verify(groups, inputs, top);
    check(ops.steps == 1U && ops.last.size() == 2U, "sampled and drafted lanes share one target forward");
    strix::TokenSamplingPolicy policy;
    policy.temperature = 0.6F;
    strix::TokenSampler sampler(policy);
    check(backend->sample_final(1U, sampler, 3U) == 7U, "cohort sampling uses the decoder hook");
    const std::array keep{1U, 1U};
    backend->commit(keep);
    check(ops.ctx[0].size() == 3U && ops.ctx[1].size() == 3U, "mixed sampling and draft rollback commit independently");
}

void test_sampled_window_offsets() {
    struct SamplingOps : FakeOps {
        using FakeOps::FakeOps;
        std::uint32_t sample(std::uint32_t row, strix::TokenSampler&, std::uint64_t) { return row; }
        std::uint32_t sample_window_row(std::uint32_t row, strix::TokenSampler&, std::uint64_t position) {
            check(position == row + 1U, "read the physical score row at the lane's output position");
            return row + 7U;
        }
    } ops(2U);
    auto backend = ds::make_ds41_cohort(ops, config(2U, 1U));
    const Rows prompt{1U, 2U};
    backend->prefill(0U, prompt, true);
    const auto anchor0 = backend->prefill_top(0U);
    backend->prefill(1U, prompt, true);
    const auto anchor1 = backend->prefill_top(1U);
    const std::array groups{sv::CohortGroup{0U, 2U, false}, sv::CohortGroup{1U, 2U, true}};
    const std::array inputs{anchor0, 0U, anchor1, 0U};
    std::array<std::uint32_t, 4> top{};
    check(backend->reads_mixed_window_rows(), "the packed target exposes sampled draft windows");
    backend->verify(groups, inputs, top);
    strix::TokenSamplingPolicy policy;
    policy.temperature = 0.6F;
    strix::TokenSampler sampler(policy);
    check(backend->sample_row(1U, 0U, sampler, 3U) == 9U, "sample an anchor after a different lane's draft window");
    check(backend->sample_row(1U, 1U, sampler, 4U) == 10U, "sample the staged draft row at its packed offset");
    const std::array keep{1U, 2U};
    backend->commit(keep);
    check(ops.ctx[0].size() == 3U && ops.ctx[1].size() == 4U, "independent commits for greedy and sampled windows");
}

auto host_pair() {
#ifdef STRIX_DS41_TEST_PAIR
    return strix::dist::memory_pair();
#else
    auto wire = std::make_shared<strix::test::Wire>();
    return std::pair{std::make_unique<strix::test::QueueTransport>(wire, 0), std::make_unique<strix::test::QueueTransport>(wire, 1)};
#endif
}

// The forward owns half the vocabulary. The two test workers exchange only
// the requested row, at the same point as a split-head device gather.
std::vector<float> target_row(std::uint32_t top) {
    std::vector<float> result(kVocab, -3.0F);
    result[top] = 2.0F;
    result[(top + 1U) % kVocab] = 1.75F;
    result[(top + 2U) % kVocab] = 1.25F;
    return result;
}

struct ScoreOps : SteppingOps {
    explicit ScoreOps(std::uint32_t slots, strix::dist::Transport* peer = nullptr, unsigned rank = 0)
        : SteppingOps(slots, 4U), logits(*this, kVocab, slots), link(peer), owner(rank) {}

    sv::FinalLogitRows<ScoreOps> logits;
    strix::dist::Transport* link;
    unsigned owner;
    std::vector<std::vector<float>> reads;
    Rows draws;

    std::uint32_t prefill(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t at) {
        const auto top = FakeOps::prefill(slot, tokens, at);
        logits.prompt() = target_row(top);
        return top;
    }
    void prefill_group(std::span<const std::uint32_t> slots, std::span<const std::span<const std::uint32_t>> prompts,
                       std::span<std::uint32_t> firsts) {
        FakeOps::prefill_group(slots, prompts, firsts);
        auto output = logits.prompts(slots.size());
        for (std::size_t i = 0; i < slots.size(); ++i) output[i] = target_row(firsts[i]);
    }
    bool prefill_advance(std::uint32_t slot, std::uint64_t rows, std::uint32_t& next) {
        if (!SteppingOps::prefill_advance(slot, rows, next)) return false;
        logits.prompt() = target_row(next);
        return true;
    }
    std::span<const std::uint32_t> step(std::span<const ds::CohortRow> rows) {
        logits.step(rows);
        return FakeOps::step(rows);
    }
    void gather(std::uint32_t row, std::span<const float> prompt, std::span<float> out) {
        if (prompt.empty()) std::ranges::copy(target_row(ids.at(row)), out.begin());
        else std::ranges::copy(prompt, out.begin());
        if (link) {
            const auto left = out.first(kVocab / 2U);
            const auto right = out.subspan(kVocab / 2U);
            const auto missing = owner ? left : right;
            std::ranges::fill(missing, -100.0F);
            link->exchange(std::as_bytes(owner ? right : left), std::as_writable_bytes(missing));
        }
    }
    void read_target_logits(std::uint32_t row, std::span<const float> prompt, std::span<float> out) {
        gather(row, prompt, out);
        reads.emplace_back(out.begin(), out.end());
    }
    std::uint32_t draw(std::uint32_t row, std::span<const float> prompt, std::uint64_t position,
                       strix::TokenSampler* sampler) {
        std::array<float, kVocab> out;
        gather(row, prompt, out);
        draws.push_back(sampler->decide(out, position, nullptr).token);
        return draws.back();
    }
    std::uint32_t sample_prefill_token(std::span<const float> prompt, std::uint64_t position, strix::TokenSampler* sampler) {
        return draw(0U, prompt, position, sampler);
    }
    std::uint32_t sample_decode_token(std::uint32_t row, std::uint64_t position, strix::TokenSampler* sampler) {
        return draw(row, {}, position, sampler);
    }
    std::uint32_t sample(std::uint32_t row, strix::TokenSampler& sampler, std::uint64_t position) {
        return logits.sample(row, position, &sampler);
    }
    std::uint32_t sample_window_row(std::uint32_t row, strix::TokenSampler& sampler, std::uint64_t position) {
        return sample_decode_token(row, position, &sampler);
    }
};

// A complete host worker. Its checkpoint describes the committed context and
// the next input. A real binding must also drain the device and attest any
// additional sampling, recurrent and drafter state before it can return one.
struct HostOwner {
    FakeOps ops{8};
    sv::DeploymentCallbacks endpoint;
    std::uint64_t staged = 0, published = 0;

    HostOwner() {
        endpoint.execution_identity = [] { return "ds41-host"; };
        endpoint.capacity_provider = [] { return sv::fixed_slot_capacity(8, 0, 0, std::nullopt); };
    }

    sv::CohortReplicaOwner binding(strix::test::QueueTransport& wire, std::uint32_t rank) {
        sv::ClusterHandoffHooks hooks;
        hooks.quiesce = [this](sv::ClusterOwnership) -> std::optional<sv::ClusterCheckpoint> {
            const auto& ctx = ops.ctx.front();
            if (std::any_of(ops.reserved.begin() + 1, ops.reserved.end(), [](bool live) { return live; }))
                return std::nullopt;
            if (!ops.reserved.front()) return sv::ClusterCheckpoint{0, 0, 11, 12};
            std::uint64_t digest = 1;
            for (const auto token : ctx) digest = 37 * digest + token;
            return sv::ClusterCheckpoint{7, ctx.size(), 11, 12, digest, 1U + next_id(ctx), 1};
        };
        hooks.stage = [this](sv::ClusterOwnership, std::uint64_t epoch) { staged = epoch; };
        hooks.context = this;
        hooks.publish = [](void* context, sv::ClusterOwnership, std::uint64_t epoch) noexcept {
            static_cast<HostOwner*>(context)->published = epoch;
        };
        hooks.abort = [&wire] { wire.abort("DS41 owner stopped"); };
        sv::ClusterAdmission admission;
        admission.peer_instance = "peer";
        admission.timeout = std::chrono::seconds(5);
        admission.reserve = [](sv::ClusterOwnership, const sv::HttpRequest&) { return std::make_shared<int>(1); };
        return {endpoint, {"ds", rank, 8, strix::profile::Name::standard, true, true}, 123,
                {11, 12, true, true, true}, std::move(hooks), std::move(admission)};
    }
};

void test_cohort_ownership() {
    using namespace std::chrono_literals;
    using Role = sv::ClusterOwnership;
    using Mode = sv::ClusterExecutionMode;
    auto wire = std::make_shared<strix::test::Wire>();
    strix::test::QueueTransport left(wire, 0), right(wire, 1);
    auto cfg = config(8, 0);
    auto other = cfg;
    other.rank = 1;
    HostOwner a, b;
    auto base = ds::ds41_cohort_replica(cfg, 1024, left, "ds41-host");
    check(!base.handoff && base.collective_reads && base.local_proposals && base.lane_state_budget_bytes == 1024,
          "ordinary sharded deployment retains the shared lane home and no worker split");
    auto reject = [&](sv::CohortReplicaOwner owner, std::uint64_t cache, const ds::CohortDecoderConfig& c,
                      std::string_view identity, const char* reason) {
        bool refused = false;
        try {
            (void)ds::ds41_cohort_replica(c, cache, left, identity, std::move(owner));
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        check(refused && !a.endpoint.cluster, reason);
    };
    auto valid = a.binding(left, 0);
    auto bad = valid;
    bad.resident.whole_weights = false;
    reject(bad, 0, cfg, "ds41-host", "sharded experts cannot detach");
    auto partial = valid;
    partial.resident.whole_kv = false;
    reject(partial, 0, cfg, "ds41-host", "missing shadow KV cannot detach");
    auto wide = valid;
    wide.worker.lockstep_slots = 9;
    reject(wide, 0, cfg, "ds41-host", "unavailable width cannot detach");
    auto unproved = valid;
    unproved.worker.exact = false;
    reject(unproved, 0, cfg, "ds41-host", "unqualified exact owner");
    reject(valid, 1, cfg, "ds41-host", "distributed lane home cannot change owners");
    reject(valid, 0, other, "ds41-host", "wrong worker rank");
    reject(valid, 0, cfg, "other", "different worker execution identity");
    auto drafted = config(8, 7);
    drafted.draft_ranks = 2;
    reject(valid, 0, drafted, "ds41-host", "split draft state cannot detach");

    auto lead = ds::ds41_cohort_replica(cfg, 0, left, "ds41-host", valid);
    auto follow = b.binding(right, 1);
    follow.admission.request_split = [&lead](auto timeout) { return lead.handoff->request(Role::local, timeout); };
    auto peer = ds::ds41_cohort_replica(other, 0, right, "ds41-host", std::move(follow));
    auto local = ds::make_ds41_cohort(a.ops, cfg);
    auto remote = ds::make_ds41_cohort(b.ops, other);
    sv::ReplicatedCohort pair(*local, left, lead);
    auto replica = std::async(std::launch::async, [&] { return sv::follow_cohort(*remote, right, peer); });
    try {
        sv::CohortSessionHooks session;
        sv::GenerationQueue queue;
        pair.bind_handoff(session, queue);
        const auto& worker = a.endpoint.cluster->worker;
        sv::ClusterPolicy policy;
        policy.curve.local_ms.assign(8, 10.0);  // synthetic prices, never deployment defaults
        policy.curve.lockstep_ms.assign(8, 12.0);
        policy.long_prefill_tokens = 4096;
        for (std::uint32_t c = 2; c <= 8; ++c) {
            sv::ClusterDemand demand;
            demand.requests = c;
            demand.lockstep_capable = c <= worker.lockstep_slots;
            demand.lockstep_exact = worker.exact;
            demand.can_split = worker.can_split;
            policy.memory_fit_single_node = false;
            check(sv::choose_cluster_mode(policy, demand).mode == Mode::sharded_required, "one capacity group");
            policy.memory_fit_single_node = true;
            check(sv::choose_cluster_mode(policy, demand).mode == Mode::replicated_dp, "independent workers at crossover");
            policy.curve.lockstep_ms[c - 1] = 4;
            check(sv::choose_cluster_mode(policy, demand).mode == Mode::lockstep_pair, "qualified joint worker width");
            check(!pair.handoff(Role::local, c), "a live joint cohort drains before splitting");
        }

        Rows ctx{3, 5, 7};
        pair.prefill(0, ctx, true);
        check(!b.endpoint.cluster->acquire(false, "old", {}), "stale peer cannot acquire a worker");
        auto incoming = std::async(std::launch::async, [&] { return b.endpoint.cluster->acquire(false, "peer", {}); });
        const auto until = std::chrono::steady_clock::now() + 5s;
        while (!session.ownership_pending() && std::chrono::steady_clock::now() < until) std::this_thread::yield();
        session.service_ownership(1);
        auto lease = incoming.get();
        check(lease && lease.epoch == 1 && lead.handoff->valid(Role::local, 1) && peer.handoff->valid(Role::local, 1),
              "follower admission and the forward owner publish the same split");
        check(!pair.handoff(Role::joint, 1), "queued local work pins ownership");
        lease = {};
        auto advance = [&] {
            const sv::CohortGroup group{0, 1};
            const std::uint32_t token = next_id(ctx), kept = 1;
            std::uint32_t top = 0;
            pair.verify({&group, 1}, {&token, 1}, {&top, 1});
            pair.commit({&kept, 1});
            ctx.push_back(token);
            check(top == next_id(ctx) && a.ops.ctx.front() == ctx, "one exact continuation per input across handoff");
        };
        advance();
        check(!pair.handoff(Role::joint, 1), "stale peer continuation cannot join");
        remote->prefill(0, ctx, true);  // independent catch-up, outside the ownership protocol
        check(pair.handoff(Role::joint, 1), "matching live continuation can rejoin");
        advance();
        pair.close();
    } catch (...) {
        left.abort("DS41 ownership fixture");
        throw;
    }
    check(replica.get() > 0 && a.ops.ctx == b.ops.ctx && a.published == 2 && b.published == 2 &&
          a.staged == a.published && b.staged == b.published, "both ranks resume joint execution at epoch two");
    const auto status = a.endpoint.cluster->status();
    check(status.find("state_tx_bytes")->as_int() == 0 && status.find("splits")->as_int() == 1 &&
          status.find("joins")->as_int() == 1, "endpoint reports physical ownership changes without shipping KV");
}

void test_target_rows() {
    ScoreOps ops(3);
    auto cfg = config(3U, 1U);
    cfg.group = {3U, 128U, 64U};
    auto target = ds::make_ds41_cohort(ops, cfg);
    check(target->supports_final_logits(), "score reader is bound");
    const Rows a{1, 2, 4}, b{2, 3, 5};
    const std::array members{sv::CohortPrompt{2U, a}, sv::CohortPrompt{0U, b}};
    target->prefill_group(members);
    check(std::ranges::equal(target->read_final_logits(2U), target_row(next_id(a))) &&
          std::ranges::equal(target->read_final_logits(0U), target_row(next_id(b))),
          "grouped scores follow prompt order, independent of slot number");
    target->prefill(0U, a, false);
    check(std::ranges::equal(target->read_final_logits(0U), target_row(next_id(ops.ctx[0]))),
          "continued prompt scores replace the preceding group");
    const std::array groups{sv::CohortGroup{2U, 2U, false}, sv::CohortGroup{0U, 2U, true}};
    const std::array inputs{1U, 2U, 5U, 6U};
    std::array<std::uint32_t, 4> top{};
    target->verify(groups, inputs, top);
    check(std::ranges::equal(target->read_final_logits(0U), target_row(top[2])) &&
          std::ranges::equal(target->read_row_logits(0U, 1U), target_row(top[3])),
          "verify scores use packed offsets after another lane's draft window");
    target->commit(std::array{1U, 2U});
    bool stale = false;
    try { (void)target->read_final_logits(0U); }
    catch (const std::logic_error&) { stale = true; }
    check(stale, "commit expires target score rows");
    ds::Ds41CohortDecoder<ScoreOps> decoder(ops, cfg);
    decoder.prefill_slot_begin(1U, prompt_of(10U, 3U));
    std::uint32_t next = 0;
    check(!decoder.prefill_slot_advance(1U, 4U, next) && decoder.prefill_slot_advance(1U, 10U, next),
          "stepped first-token prompt");
    std::array<float, kVocab> out{};
    decoder.read_slot_logits(0U, out);
    check(std::ranges::equal(out, target_row(next)), "stepped prompt returns its own final row");
    const std::array tail{ds::CohortRow{1U, 1U}, ds::CohortRow{1U, 2U}};
    const auto ids = ops.step(tail);
    ops.logits.select_last_prompt_row();
    decoder.read_slot_logits(0U, out);
    check(std::ranges::equal(out, target_row(ids.back())), "resumed prompt ending in alignment rows uses the last row");
    bool invalid = false;
    try { decoder.read_slot_logits(0U, std::span(out).first(3)); }
    catch (const std::invalid_argument&) { invalid = true; }
    check(invalid, "truncated readback refused");
    (void)ops.logits.prompt();
    invalid = false;
    try { decoder.read_slot_logits(0U, out); }
    catch (const std::invalid_argument&) { invalid = true; }
    check(invalid, "unfilled prompt cannot reuse a stale score row");
}

Rows serial_transform(const sv::GenerationJob& job) {
    auto state = job.prompt;
    Rows result;
    strix::TokenCounts committed;
    auto sampler = sv::make_job_sampler(job.sampling);
    while (result.size() < job.max_tokens) {
        auto row = target_row(next_id(state));
        if (job.constraint) sv::apply_logit_transform(row, job.constraint->transform, job.prompt, committed);
        const auto selected = sampler ? sampler->decide(row, state.size(), nullptr).token
            : static_cast<std::uint32_t>(std::ranges::max_element(row) - row.begin());
        ++committed[selected];
        result.push_back(selected);
        state.push_back(selected);
    }
    return result;
}

// The HTTP parser and shared scheduler exercise the same backend as direct
// jobs. No socket, device, model file or separately reimplemented sampler.
void check_transform_http(sv::ApiConfig api, sv::GenerationQueue& queue, sv::CohortSession& server) {
    using namespace std::chrono_literals;
    struct Response final : sv::HttpResponseWriter {
        int status = 0;
        std::string body;
        void send(int code, std::string_view, std::string_view data,
                  const std::vector<std::pair<std::string, std::string>>&) override {
            status = code;
            body = data;
        }
        bool begin_stream(int, std::string_view, const std::vector<std::pair<std::string, std::string>>&) override {
            return false;
        }
        bool write(std::string_view) override { return false; }
        void end_stream() override {}
        bool client_gone() const override { return false; }
    };
    api.model_id = "ds";
    auto tokenizer = sv::BpeTokenizer::from_parts({"a","b","c","d","e","f","g","h","i","j","k"},
        std::vector<std::int32_t>(kVocab, 1), {}, "qwen35");
    sv::ApiService http(api, tokenizer, queue, 4096, true);
    http.set_state("ready");
    const auto completion = [&](std::string body) {
        sv::HttpRequest req;
        req.method = "POST";
        req.target = req.path = "/v1/completions";
        req.body = std::move(body);
        Response response;
        auto work = std::async(std::launch::async, [&] { http.handle(req, response); });
        const auto until = std::chrono::steady_clock::now() + 5s;
        while (work.wait_for(1ms) != std::future_status::ready && std::chrono::steady_clock::now() < until)
            server.runtime().step(false);
        if (work.wait_for(0ms) != std::future_status::ready) queue.shutdown();
        work.get();
        return response;
    };
    const auto biased = completion(R"({"model":"ds","prompt":[3,4],"max_tokens":4,"temperature":0.8,"seed":97,)"
        R"("top_k":1,"presence_penalty":0.5,"frequency_penalty":0.25,"repetition_penalty":1.5,"logit_bias":{"2":80}})");
    check(biased.status == 200 && biased.body.find(R"("text":"cccc")") != std::string::npos,
          "sampled HTTP penalties and bias select four forced tokens: " + biased.body);
    const auto neutral = completion(R"({"model":"ds","prompt":[3,4],"max_tokens":3,"temperature":0,)"
        R"("presence_penalty":0,"frequency_penalty":0,"repetition_penalty":1,"logit_bias":{}})");
    check(neutral.status == 200, "neutral HTTP penalties use the greedy route");
    const auto scores = completion(R"({"model":"ds","prompt":[3,4],"max_tokens":1,"logprobs":3})");
    check(scores.status == 400 && scores.body.find("logprobs") != std::string::npos,
          "a transform reader does not enable HTTP logprobs");
}

void check_phase_scores(sv::ReplicatedCohort& pair) {
    const Rows base{1, 2}, scored{4, 2, 1}, plain{1, 5, 6}, input{3};
    pair.prefill(0U, base, true);
    const std::array prompts{
        sv::CohortPrompt{1U, scored, true, 6U, true, scored.size(), true},
        sv::CohortPrompt{2U, plain, true, 6U, true, plain.size(), false}};
    const std::array groups{sv::CohortGroup{0U, 1U, true}};
    std::array<std::uint32_t, 1> top{};
    pair.verify_with_prompts(prompts, groups, input, top);
    const auto* reply = pair.phase_reply(1U);
    const auto* greedy = pair.phase_reply(2U);
    check(reply && reply->logits == target_row(next_id(scored)) && greedy && greedy->logits.empty(),
          "phased prompt keeps its requested row over later prompt and decode forwards");
    check(std::ranges::equal(pair.read_final_logits(0U), target_row(next_id({1, 2, 3}))),
          "phased prompt and incumbent read distinct rows");
    pair.commit(std::array{1U});
    for (unsigned lane = 0; lane < 3U; ++lane) pair.release(lane);
}

void test_served_transforms() {
    auto [lead, follow] = host_pair();
    ScoreOps a(4U, lead.get()), b(4U, follow.get(), 1U);
    auto cfg = config(4U, 1U);
    cfg.group = {4U, 256U, 64U};
    auto local = ds::make_ds41_cohort(a, cfg);
    auto peer_cfg = cfg;
    peer_cfg.rank = 1U;
    auto remote = ds::make_ds41_cohort(b, peer_cfg);
    local->set_phase_program({true, 32U});
    remote->set_phase_program({true, 32U});
    const auto options = ds::ds41_cohort_replica(cfg, 0, *lead, "ds41-host");
    const auto other = ds::ds41_cohort_replica(peer_cfg, 0, *follow, "ds41-host");
    sv::ReplicatedCohort pair(*local, *lead, options);
    auto replica = std::async(std::launch::async, [&] { return sv::follow_cohort(*remote, *follow, other); });
    try {
        sv::GenerationQueue queue;
        sv::CohortSession server(queue, pair, ds::ds41_cohort_scheduling(cfg));
        server.set_fake_clock(1.0);
        sv::ApiConfig api;
        api.sampling_policy = "sampling-v1";
        server.configure_api(api);
        check(api.engine_logit_transforms && api.engine_sampled_transforms && !api.engine_logprobs,
              "only the bound transform and sampling capabilities are advertised");
        std::vector<std::shared_ptr<sv::GenerationTicket>> tickets;
        std::vector<Rows> expected;
        // Four concurrent jobs plus a seeded ordinary sampler reusing a released slot.
        for (unsigned i = 0; i < 5U; ++i) {
            sv::GenerationJob job;
            job.prompt = prompt_of(12U + i, 3U + i);
            job.max_tokens = 13;
            if (i >= 2U) {
                job.sampling.seeded = true;
                job.sampling.seed = 123U + i;
                job.sampling.temperature = 0.8;
                job.sampling.top_k = 4;
            }
            if (i > 0U && i < 4U) {
                auto spec = std::make_shared<sv::ConstraintSpec>();
                spec->prompt_ids = job.prompt;
                spec->transform = {0.5, 0.75, 1.5, {{1U, 3.0}, {8U, 1.25}}};
                job.constraint = std::move(spec);
            }
            expected.push_back(i == 0U ? solo(job.prompt, 13U) : serial_transform(job));
            if (job.constraint) check(expected.back() != solo(job.prompt, 13U), "transform oracle changes at least one id");
            tickets.push_back(queue.submit(std::move(job)));
        }
        for (unsigned step = 0; step < 100U && (queue.snapshot().running || queue.snapshot().queued); ++step)
            server.runtime().step(false);
        for (std::size_t i = 0; i < tickets.size(); ++i) {
            bool done = false;
            const auto actual = tickets[i]->wait(std::chrono::milliseconds(0), done, false);
            check(done && tickets[i]->error().empty() && actual == expected[i],
                  "paired transform ids equal the serial reference for lane " + std::to_string(i) + ": " + tickets[i]->error());
            check(tickets[i]->stats().constraint.has_value() == (i > 0U && i < 4U), "only transformed requests publish a receipt");
        }
        check(a.reads.size() == 3U * 13U, "only active transforms use the full score reader");
        check_transform_http(api, queue, server);
        check(a.reads.size() == 3U * 13U + 4U, "only the transformed HTTP request gathers scores");
        check_phase_scores(pair);
        pair.close();
    } catch (...) {
        lead->abort("paired transform fixture");
        throw;
    }
    check(replica.get() > 0 && a.reads == b.reads && a.reads.size() == 3U * 13U + 4U + 2U,
          "one identical full row per transformed token on both ranks, none for greedy");
    check(a.draws.size() >= 13U && a.draws == b.draws, "ordinary seeded sampling stays on the resident sampler");
    FakeOps blind(1);
    auto backend = ds::make_ds41_cohort(blind, config(1, 0));
    check(!backend->supports_final_logits(), "sampling-only and greedy bindings cannot advertise a full reader");
}

void test_seeded_pair_routes() {
    struct SamplingOps : OverlapOps {
        using OverlapOps::OverlapOps;

        std::uint32_t prefill(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t at) {
            first = FakeOps::prefill(slot, tokens, at);
            return *first;
        }
        std::span<const std::uint32_t> step(std::span<const ds::CohortRow> rows) {
            first.reset();
            return OverlapOps::step(rows);
        }
        std::uint32_t sample(std::uint32_t row, strix::TokenSampler& sampler, std::uint64_t position) {
            return first ? select(*first, sampler, position) : sample_window_row(row, sampler, position);
        }
        std::uint32_t sample_window_row(std::uint32_t row, strix::TokenSampler& sampler, std::uint64_t position) {
            return select(ids.at(row), sampler, position);
        }
        static std::uint32_t select(std::uint32_t top, strix::TokenSampler& sampler, std::uint64_t position) {
            std::array<float, kVocab> scores{};
            scores.fill(-10.0F);
            scores[top] = 0.1F;
            scores[(top + 1U) % kVocab] = 0.0F;
            return sampler.decide(scores, position, nullptr).token;
        }
        std::optional<std::uint32_t> first;
    };
    const auto run = [](sv::DecodeRoute route, unsigned requests) {
        auto [lead, follow] = host_pair();
        SamplingOps a(4U), b(4U);
        auto cfg = config(4U, 0U);
        cfg.decode_route = route;
        auto local = ds::make_ds41_cohort(a, cfg);
        cfg.rank = 1U;
        auto remote = ds::make_ds41_cohort(b, cfg);
        sv::ReplicaOptions options;
        options.collective_reads = true;
        sv::ReplicatedCohort pair(*local, *lead, options);
        auto replica = std::async(std::launch::async, [&] { return sv::follow_cohort(*remote, *follow, options); });
        std::vector<CohortResult> result;
        try {
            CohortDecoder decoder(pair, ds::ds41_cohort_scheduling(cfg));
            CohortRequest request{1U, prompt_of(11U, 3U), 16U, {}};
            request.sampling.temperature = 0.6F;
            request.sampling.top_k = 2U;
            request.sampling.seed = 123U;
            request.sampler_options.acceptance = strix::SampledAcceptance::coupled;
            for (unsigned i = 0; i < requests; ++i) {
                request.id = i + 1U;
                decoder.submit(request);
            }
            for (unsigned step = 0; step < 32U && !decoder.idle(); ++step) decoder.step();
            result = decoder.take_finished();
            pair.close();
        } catch (...) {
            lead->abort("seeded pair fixture");
            throw;
        }
        (void)replica.get();
        check(result.size() == requests, "sampled pair completed every request");
        return result;
    };
    const auto native = run(sv::DecodeRoute::automatic, 1U);
    const auto cohort = run(sv::DecodeRoute::cohort, 2U);
    if (native.size() == 1U && cohort.size() == 2U) {
        check(native.front().native_steps == 15U, "single sampled request used the native decode path");
        for (const auto& result : cohort)
            check(result.error.empty() && result.sampling == "sampling-v1" &&
                  result.ids.size() == 16U && result.ids == native.front().ids && result.native_steps == 0U,
                  "seeded pair IDs agree across native and concurrently sampled cohort lanes");
    }
}

void test_dspark_pair(unsigned requests, std::uint32_t ranks, bool local_slot_proposals = true,
                      bool automatic = false) {
    auto [lead, follow] = host_pair();
    DraftOps a(8U, 0U, ranks), b(8U, 1U, ranks);
    a.link = lead.get();
    b.link = follow.get();
    auto cfg = draft_config(ranks);
    cfg.local_slot_proposal_rounds = local_slot_proposals;
    if (automatic) {
        cfg.decode_route = sv::DecodeRoute::automatic;
        cfg.native_fixed_rows = 4U;
    }
    cfg.context_draft = ranks != 0U && requests == 1U;  // also exercise the lone lane's DSpark/lookup arms
    auto local = ds::make_ds41_cohort(a, cfg);
    auto follower = cfg;
    follower.rank = 1U;
    auto remote = ds::make_ds41_cohort(b, follower);
    sv::ReplicaOptions options;
    options.collective_reads = true;
    options.local_proposals = ranks != 2U;
    options.local_slot_proposal_rounds = local_slot_proposals;
    sv::ReplicatedCohort pair(*local, *lead, options);
    const auto scheduling = ds::ds41_cohort_scheduling(cfg);
    if (scheduling.lane_speculation.enabled)
        local->bind_lanes(std::make_unique<ds::Ds41LaneDraft>(pair, scheduling));
    auto replica = std::async(std::launch::async, [&] { return sv::follow_cohort(*remote, *follow, options); });
    try {
        check_served_dspark(pair, a, cfg, requests);
        pair.close();
    } catch (...) {
        lead->abort("DSpark host fixture");
        throw;
    }
    check(replica.get() > 0U, "rank 1 followed the same verify calls");
    check(a.verifies == b.verifies && a.commits == b.commits,
          "rank 1 verified and rolled back the same target rows");
    check(b.prepared_rounds == 0U, "overlap uses the lead's scheduler state only");
    if (ranks == 2U && requests > 1U)
        check(b.draft_calls > 0U && b.kept_rows > 0U, "rank 1 proposed for its own slots");
    if (ranks < 2U) check(b.draft_calls == 0U, "the rank-local drafter leaves rank 1 target-only");
    if (ranks == 2U && requests == 1U) {
        check(a.draft_calls > 0U && b.draft_calls == 0U, "the single lead-owned slot drafts only on the leader");
        check(a.proposal_exchanges == b.proposal_exchanges &&
                  (a.proposal_exchanges == 0U) == local_slot_proposals,
              "only the rollback arm exchanges lead-owned proposals");
    }
}

// Batched device sampling (CohortDecoderConfig::sample_batch, ds41_cohort_samples.hpp) against the row-by-row calls.
// The fake forward decides a batch as the device does: one exchange for every row, uncounted decisions, then the
// counts the caller asked for.
struct BatchScoreOps : ScoreOps {
    explicit BatchScoreOps(std::uint32_t slots, strix::dist::Transport* peer = nullptr, unsigned rank = 0)
        : ScoreOps(slots, peer, rank), batch(*this, logits, true) {}

    ds::CohortSampleBatch<BatchScoreOps, sv::FinalLogitRows<ScoreOps>> batch;
    std::uint64_t single_calls = 0, round_calls = 0, round_rows = 0, window_calls = 0, window_rows = 0, exchanges = 0;
    std::vector<std::pair<std::uint32_t, std::uint64_t>> decided;  // every decided row: step row, position

    std::uint32_t sample(std::uint32_t row, strix::TokenSampler& sampler, std::uint64_t position) {
        ++single_calls;
        exchanges += link ? 1U : 0U;
        return ScoreOps::sample(row, sampler, position);
    }
    std::uint32_t sample_window_row(std::uint32_t row, strix::TokenSampler& sampler, std::uint64_t position) {
        ++single_calls;
        exchanges += link ? 1U : 0U;
        return ScoreOps::sample_window_row(row, sampler, position);
    }
    void sample_decode_rows(std::span<const strix::deepseek41::batch_rows::SampledRow> rows, std::span<std::uint32_t> tokens,
                            bool count) {
        check(!rows.empty() && rows.size() == tokens.size(), "a batch names one id per row");
        const std::size_t half = kVocab / 2U, rest = kVocab - half;
        std::vector<float> scores(rows.size() * kVocab);
        for (std::size_t i = 0; i < rows.size(); ++i) {
            check(rows[i].sampler != nullptr, "a batch entry carries its sampler");
            for (std::size_t j = 0; j < i; ++j) check(rows[j].row != rows[i].row, "a batch names a row once");
            std::ranges::copy(target_row(ids.at(rows[i].row)), scores.begin() + static_cast<std::ptrdiff_t>(i * kVocab));
        }
        if (link) {  // one exchange for every row of the batch
            std::vector<float> mine(rows.size() * (owner ? rest : half)), theirs(rows.size() * (owner ? half : rest));
            for (std::size_t i = 0; i < rows.size(); ++i) {
                const auto row = std::span(scores).subspan(i * kVocab, kVocab);
                const auto own = owner ? row.subspan(half) : row.first(half);
                std::ranges::copy(own, mine.begin() + static_cast<std::ptrdiff_t>(i * own.size()));
                std::ranges::fill(owner ? row.first(half) : row.subspan(half), -100.0F);
            }
            link->exchange(std::as_bytes(std::span(mine)), std::as_writable_bytes(std::span(theirs)));
            ++exchanges;
            for (std::size_t i = 0; i < rows.size(); ++i) {
                const auto row = std::span(scores).subspan(i * kVocab, kVocab);
                const auto missing = owner ? row.first(half) : row.subspan(half);
                std::ranges::copy(std::span(theirs).subspan(i * missing.size(), missing.size()), missing.begin());
            }
        }
        for (std::size_t i = 0; i < rows.size(); ++i) {
            tokens[i] = rows[i].sampler->decide_uncounted(std::span<const float>(scores).subspan(i * kVocab, kVocab), rows[i].position, nullptr).token;
            draws.push_back(tokens[i]);
            decided.emplace_back(rows[i].row, rows[i].position);
        }
        if (count)
            for (std::size_t i = 0; i < rows.size(); ++i) rows[i].sampler->count(strix::TokenDecision{tokens[i]});
    }
    void sample_rows(std::span<sv::CohortSample> rows) {
        ++round_calls;
        round_rows += rows.size();
        batch.rows(rows);
    }
    void sample_window_rows(std::uint32_t first, strix::TokenSampler& sampler, std::uint64_t position, std::span<std::uint32_t> picks) {
        ++window_calls;
        window_rows += picks.size();
        batch.window(first, sampler, position, picks);
    }
};

struct SampleBatchRun {
    std::vector<CohortResult> results;  // by request id
    std::uint64_t single_calls = 0, round_calls = 0, round_rows = 0, window_calls = 0, window_rows = 0, exchanges = 0, commits = 0;
    bool ranks_agree = true;
};
enum class SampleBatchArm { rows, round_only, batch };

// One workload on the shared stack (CohortDecoder over the DeepSeek decoder, alone or as a host pair).
SampleBatchRun run_sample_batch(SampleBatchArm arm, bool paired, std::uint32_t max_draft, unsigned requests, unsigned scenario) {
    SampleBatchRun out;
    auto cfg = config(4U, max_draft);
    cfg.sample_batch = arm != SampleBatchArm::rows;
    const auto submit_all = [&](CohortDecoder& decoder, unsigned& tick) {
        for (unsigned i = 0; i < requests; ++i) {
            CohortRequest request{i + 1U, prompt_of(9U + i % 3U, 2U + i + scenario), 14U + i % 3U, {}};
            if (i % 3U != 1U) {  // two of three requests sample; the third stays greedy beside them
                request.sampling.temperature = scenario % 2U == 0U ? 0.35F : 0.9F;
                request.sampling.top_k = 3U;
                request.sampling.seed = 1000U + 17U * scenario + i;
                request.sampler_options.acceptance = strix::SampledAcceptance::coupled;
            }
            if (scenario == 2U && i % 2U == 0U) request.stop = {4U, 7U};                         // a stop id ends the request
            if (scenario == 3U && i == 0U) request.cancelled = [&tick] { return tick >= 5U; };  // cancelled between rounds
            decoder.submit(request);
        }
        for (tick = 0; tick < 200U && !decoder.idle(); ++tick) decoder.step();
        check(decoder.idle(), "sample batch: the workload drains");
        out.results = decoder.take_finished();
        std::ranges::sort(out.results, {}, &CohortResult::id);
    };
    const auto read = [&](const BatchScoreOps& a) {
        out.single_calls = a.single_calls;
        out.round_calls = a.round_calls;
        out.round_rows = a.round_rows;
        out.window_calls = a.window_calls;
        out.window_rows = a.window_rows;
        out.exchanges = a.exchanges;
        out.commits = a.commits;
    };
    unsigned tick = 0;
    if (!paired) {
        BatchScoreOps a(4U);
        auto local = ds::make_ds41_cohort(a, cfg);
        CohortDecoder decoder(*local, ds::ds41_cohort_scheduling(cfg));
        submit_all(decoder, tick);
        read(a);
        return out;
    }
    auto [lead, follow] = host_pair();
    BatchScoreOps a(4U, lead.get()), b(4U, follow.get(), 1U);
    auto local = ds::make_ds41_cohort(a, cfg);
    auto peer_cfg = cfg;
    peer_cfg.rank = 1U;
    auto remote = ds::make_ds41_cohort(b, peer_cfg);
    auto options = ds::ds41_cohort_replica(cfg, 0, *lead, "ds41-host");
    auto other = ds::ds41_cohort_replica(peer_cfg, 0, *follow, "ds41-host");
    check(options.collective_window_samples == cfg.sample_batch, "sample batch: the replica offers the window call with the binding");
    if (arm == SampleBatchArm::round_only) options.collective_window_samples = other.collective_window_samples = false;
    sv::ReplicatedCohort pair(*local, *lead, options);
    auto replica = std::async(std::launch::async, [&] { return sv::follow_cohort(*remote, *follow, other); });
    try {
        CohortDecoder decoder(pair, ds::ds41_cohort_scheduling(cfg));
        submit_all(decoder, tick);
        pair.close();
    } catch (...) {
        lead->abort("sample batch fixture");
        throw;
    }
    (void)replica.get();
    read(a);
    // rank 1 made the same collective calls on the same rows, with equal samplers
    out.ranks_agree = a.draws == b.draws && a.decided == b.decided && a.single_calls == b.single_calls &&
        a.round_calls == b.round_calls && a.round_rows == b.round_rows && a.window_calls == b.window_calls &&
        a.window_rows == b.window_rows && a.exchanges == b.exchanges && a.steps == b.steps && a.commits == b.commits;
    return out;
}

void test_sample_batch() {
    const auto same = [](const SampleBatchRun& x, const SampleBatchRun& y, const std::string& what) {
        check(x.results.size() == y.results.size(), what + ": every request finished");
        for (std::size_t i = 0; i < std::min(x.results.size(), y.results.size()); ++i) {
            const auto& p = x.results[i];
            const auto& q = y.results[i];
            check(p.id == q.id && p.ids == q.ids && p.error == q.error && p.finish == q.finish && p.cancelled == q.cancelled &&
                      p.sampling == q.sampling && p.sampling_receipt == q.sampling_receipt,
                  what + ": request " + std::to_string(p.id) + " has the same ids, finish and sampling receipt");
        }
    };
    std::uint64_t windows = 0, rounds = 0, rollbacks = 0, stops = 0, cancels = 0;
    for (const bool paired : {false, true}) {
        for (const std::uint32_t max_draft : {0U, 3U}) {
            for (const unsigned requests : {1U, 4U, 6U}) {  // 6 requests on 4 slots: slots are reused by new samplers
                for (unsigned scenario = 0; scenario < 4U; ++scenario) {
                    const auto what = std::string("sample batch ") + (paired ? "pair" : "solo") + " draft " + std::to_string(max_draft) +
                        " requests " + std::to_string(requests) + " scenario " + std::to_string(scenario);
                    const auto rows = run_sample_batch(SampleBatchArm::rows, paired, max_draft, requests, scenario);
                    const auto batch = run_sample_batch(SampleBatchArm::batch, paired, max_draft, requests, scenario);
                    same(rows, batch, what);
                    check(rows.ranks_agree && batch.ranks_agree, what + ": rank 1 follows the same calls");
                    check(rows.round_calls == 0U && rows.window_calls == 0U, what + ": off keeps one call per sampled row");
                    check(batch.round_calls + batch.window_calls != 0U, what + ": the batched calls serve the sampled rows");
                    // Counts are compared inside a run only: the shared planner sizes windows from measured times, so
                    // two runs need not stage the same rows.
                    if (paired) {
                        check(rows.exchanges == rows.single_calls, what + ": row by row, one exchange per decided row");
                        check(batch.exchanges == batch.single_calls + batch.round_calls + batch.window_calls,
                              what + ": one exchange per round call and per window call");
                        check(batch.round_rows >= batch.round_calls && batch.window_rows >= batch.window_calls,
                              what + ": every batched call decides at least one row");
                    }
                    if (paired) {
                        // the window call needs the replica's offer: without it the round call alone is used
                        const auto round_only = run_sample_batch(SampleBatchArm::round_only, true, max_draft, requests, scenario);
                        same(rows, round_only, what + " (round only)");
                        check(round_only.ranks_agree && round_only.window_calls == 0U, what + ": no window call without the replica's offer");
                    }
                    windows += batch.window_calls;
                    rounds += batch.round_calls;
                    rollbacks += batch.commits;
                    for (const auto& r : batch.results) {
                        stops += r.finish == "stop" ? 1U : 0U;
                        cancels += r.cancelled ? 1U : 0U;
                    }
                }
            }
        }
    }
    check(rounds != 0U && windows != 0U, "sample batch: round and window calls were exercised");
    check(rollbacks != 0U, "sample batch: sampled windows were rejected below their full depth");
    check(stops != 0U && cancels != 0U, "sample batch: stop ids and cancellation were exercised");
}

// The cohort route's drafter contexts are owner-local (ds41_cohort_dspark.hpp): a rank allocates one per slot it
// owns and addresses it by the slot's rank-local index. The fakes are sized like the device objects and refuse any
// index beyond what was allocated.
struct FakeContextDevice {
    struct Context {
        std::uint64_t next = 0;
        std::vector<std::uint32_t> added;
        std::uint32_t resets = 0, drafts = 0;
        std::uint32_t vocabulary_core = 0;
    };
    struct Draft {
        std::uint32_t context, anchor, depth;
    };
    std::vector<Context> contexts;
    std::uint32_t selected = 0;
    // host waits made, host buffers a pending upload still reads, and the preparation group (DeviceDrafter's)
    std::uint64_t waits = 0, leases = 0, groups = 0, settles = 0;
    bool open = false;
    bool fail_settle = false;
    void begin_group() {
        check(!open, "one preparation group at a time");
        open = true;
        ++groups;
    }
    void settle_group() {
        if (!open) return;
        open = false;
        ++waits;
        ++settles;
        leases = 0U;
        if (fail_settle) throw std::runtime_error("settle failed");
    }
    [[nodiscard]] bool group_open() const { return open; }
    void set_sequences(std::uint32_t count) { contexts.assign(count, {}); }
    void select(std::uint32_t at) {
        (void)contexts.at(at);
        selected = at;
    }
    void reset() {
        auto& c = contexts.at(selected);
        const auto resets = c.resets + 1U;
        c = {};
        c.resets = resets;
    }
    void set_vocabulary(const strix::ds41::dspark::Vocab& v) { contexts.at(selected).vocabulary_core = v.core; }
    void skip_to(std::uint64_t position) { contexts.at(selected).next = position; }
    [[nodiscard]] std::uint64_t next() const { return contexts.at(selected).next; }
    std::size_t add_vocabulary(std::span<const std::uint32_t> ids) {
        auto& added = contexts.at(selected).added;
        added.insert(added.end(), ids.begin(), ids.end());
        if (!ids.empty()) {  // an upload of new ids: leased inside a group, waited for outside
            if (open) ++leases;
            else ++waits;
        }
        return ids.size();
    }
    Draft draft(std::uint32_t anchor, bool, const void*, std::uint32_t depth) {
        ++contexts.at(selected).drafts;
        return {selected, anchor, depth};
    }
};
struct FakeContextTaps {
    static constexpr std::uint32_t capacity = 128U;
    struct Staged {
        std::uint32_t first, count;
    };
    FakeContextTaps(FakeContextDevice& d, std::uint32_t count) : device(d), pending(count) {}
    FakeContextDevice& device;
    std::vector<std::vector<Staged>> pending;
    std::vector<Staged> staged;  // every stage call, in order
    void reset(std::uint32_t at) { pending.at(at).clear(); }
    void stage(std::uint32_t at, int, std::uint32_t first, std::uint32_t count, void*) {
        if (count == 0U) return;
        pending.at(at).push_back({first, count});
        staged.push_back({first, count});
    }
    void flush(std::uint32_t at) {
        check(!device.open, "a one-slot flush runs outside a preparation group");
        if (pending.at(at).empty()) return;
        for (const auto& s : pending.at(at)) device.contexts.at(at).next += s.count;
        pending.at(at).clear();
        device.waits += 2U;  // the producer, then the drafter's own stream
    }
    void flush_group(std::span<const std::uint32_t> slots) {
        if (!device.group_open()) device.begin_group();
        for (const auto at : slots) {
            if (pending.at(at).empty()) continue;
            for (const auto& s : pending.at(at)) device.contexts.at(at).next += s.count;
            pending.at(at).clear();
            ++device.leases;  // the appended rows' staging is read until the group settles
        }
    }
};
struct FakeSeedRows {
    int streams = 0;
    std::uint32_t rows = 0;
    std::uint64_t first = 0;
};

void test_owner_local_drafter() {
    namespace pr = strix::spec::pair_round;
    using Contexts = ds::CohortDraftContexts<FakeContextDevice, FakeContextTaps>;
    const auto throws_logic = [](auto&& f) {
        try {
            f();
        } catch (const std::logic_error&) {
            return true;
        } catch (...) {
        }
        return false;
    };
    // the count and the dense index, for every slot count and one or two drafters
    for (std::uint32_t slots = 0; slots <= 33U; ++slots) {
        for (const std::uint32_t ranks : {1U, 2U}) {
            std::uint32_t total = 0;
            for (std::uint32_t rank = 0; rank < 2U; ++rank) {
                const ds::OwnedDraftSlots owned(slots, ranks, rank);
                std::vector<bool> used(owned.count(), false);
                std::uint32_t seen = 0;
                for (std::uint32_t slot = 0; slot < slots; ++slot) {
                    const bool mine = pr::slot_drafter_rank(slot, ranks) == rank;
                    check(owned.owns(slot) == mine, "owner-local contexts: ownership is the shared cohort's drafter rank");
                    if (!mine) {
                        check(throws_logic([&] { (void)owned.context(slot); }), "owner-local contexts: a slot of the other rank has no context");
                        continue;
                    }
                    const auto at = owned.context(slot);
                    check(at < owned.count() && !used.at(at), "owner-local contexts: each owned slot has its own allocated context");
                    if (at < used.size()) used[at] = true;
                    ++seen;
                }
                check(seen == owned.count(), "owner-local contexts: the allocation is exactly the owned slots");
                check(!owned.owns(slots) && !owned.owns(slots + 1U), "owner-local contexts: no context beyond the slot count");
                total += owned.count();
            }
            check(total == slots, "owner-local contexts: the ranks together hold one context per slot");
        }
    }
    check(ds::OwnedDraftSlots(16U, 2U, 0U).count() == 8U && ds::OwnedDraftSlots(16U, 2U, 1U).count() == 8U &&
              ds::OwnedDraftSlots(16U, 1U, 0U).count() == 16U && ds::OwnedDraftSlots(16U, 1U, 1U).count() == 0U,
          "owner-local contexts: two drafters halve each rank's contexts, one drafter keeps them on rank 0");

    for (const std::uint32_t ranks : {1U, 2U}) {
        for (std::uint32_t rank = 0; rank < ranks; ++rank) {
            const std::uint32_t slots = 5U;
            const ds::OwnedDraftSlots owned(slots, ranks, rank);
            FakeContextDevice device;
            device.set_sequences(owned.count());
            FakeContextTaps taps(device, owned.count());
            Contexts contexts(device, taps, owned, "full");
            // every owned slot serves a request, in an order that interleaves the contexts
            std::vector<Rows> hist(slots);
            for (std::uint32_t slot = slots; slot-- != 0U;) {
                if (!contexts.owns(slot)) {
                    check(throws_logic([&] { contexts.seed(slot, hist[slot], FakeSeedRows{}, nullptr); }) &&
                              throws_logic([&] { contexts.keep(slot, 0, 0U, 1U, nullptr); }) &&
                              throws_logic([&] { (void)contexts.prepare_draft(slot, hist[slot], 1U); }),
                          "owner-local contexts: a slot of the other rank is refused, never allocated");
                    continue;
                }
                hist[slot].assign(10U + slot, 100U + slot);
                contexts.seed(slot, hist[slot], FakeSeedRows{0, 4U, hist[slot].size() - 4U}, nullptr);
                const auto& c = device.contexts.at(contexts.context(slot));
                check(c.next == hist[slot].size() && c.resets == 1U && c.added.empty(), "owner-local contexts: a seed reaches the prompt frontier");
            }
            for (std::uint32_t slot = 0; slot < slots; ++slot) {
                if (!contexts.owns(slot)) continue;
                const auto at = contexts.context(slot);
                // two kept rows, then a draft: the context holds the history and the anchor
                hist[slot].push_back(200U + slot);
                hist[slot].push_back(300U + slot);
                contexts.keep(slot, 0, 0U, 2U, nullptr);
                const auto got = contexts.draft(slot, hist[slot], 7U, 5U);
                auto want = hist[slot];
                want.push_back(7U);
                check(got.context == at && got.anchor == 7U && got.depth == 5U && device.contexts[at].added == want &&
                          device.contexts[at].next == hist[slot].size(),
                      "owner-local contexts: a draft runs on the slot's own context with its history");
                // the next draft adds only the new row and its anchor
                hist[slot].push_back(400U + slot);
                contexts.keep(slot, 0, 2U, 1U, nullptr);
                check(contexts.prepare_draft(slot, hist[slot], 8U) == at, "owner-local contexts: the batch request addresses the local context");
                want.push_back(400U + slot);
                want.push_back(8U);
                check(device.contexts[at].added == want, "owner-local contexts: only uncommitted ids are added");
                // a draft whose kept rows are missing is refused
                hist[slot].push_back(500U);
                check(throws_logic([&] { (void)contexts.prepare_draft(slot, hist[slot], 9U); }),
                      "owner-local contexts: a draft behind the slot frontier is refused");
                hist[slot].pop_back();
            }
            // slot reuse: a new request restarts that slot's context and leaves the others as they were
            for (std::uint32_t slot = 0; slot < slots; ++slot) {
                if (!contexts.owns(slot)) continue;
                const auto at = contexts.context(slot);
                const auto before = device.contexts;
                contexts.keep(slot, 0, 0U, 3U, nullptr);  // rows of the finished request still staged
                const Rows prompt(300U, 9U);  // more prefill rows than the staging holds: its last 128
                taps.staged.clear();
                contexts.seed(slot, prompt, FakeSeedRows{0, 300U, 0U}, nullptr);
                check(taps.staged.size() == 1U && taps.staged[0].first == 300U - FakeContextTaps::capacity &&
                          taps.staged[0].count == FakeContextTaps::capacity,
                      "owner-local contexts: a seed keeps the last staged rows of the prefill");
                check(device.contexts[at].resets == before[at].resets + 1U && device.contexts[at].next == prompt.size() &&
                          device.contexts[at].added.empty() && device.contexts[at].drafts == 0U,
                      "owner-local contexts: a reused slot restarts its context at the new prompt");
                (void)contexts.prepare_draft(slot, prompt, 3U);
                check(device.contexts[at].added.size() == prompt.size() + 1U, "owner-local contexts: a reused slot adds its whole new history");
                for (std::uint32_t other = 0; other < owned.count(); ++other) {
                    if (other == at) continue;
                    check(device.contexts[other].next == before[other].next && device.contexts[other].added == before[other].added &&
                              device.contexts[other].resets == before[other].resets,
                          "owner-local contexts: reusing a slot leaves the other contexts untouched");
                }
                check(throws_logic([&] { contexts.seed(slot, prompt, FakeSeedRows{0, 4U, 0U}, nullptr); }),
                      "owner-local contexts: prefill rows short of the frontier are refused");
            }
        }
    }
    // a rank that owns no slot (the second drafter of a one-slot pair) builds no contexts
    {
        const ds::OwnedDraftSlots none(1U, 2U, 1U);
        FakeContextDevice device;
        FakeContextTaps taps(device, 0U);
        bool refused = false;
        try {
            Contexts contexts(device, taps, none, "full");
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        check(none.count() == 0U && refused, "owner-local contexts: a rank that owns no slot has no drafter state");
    }
}

// Grouped draft preparation (CohortDraftContexts::prepare_drafts) against prepare_draft per slot: the same context
// state with one host wait for the batch, and the group closed on every path out.
void test_grouped_draft_preparation() {
    using Contexts = ds::CohortDraftContexts<FakeContextDevice, FakeContextTaps>;
    struct Rig {
        explicit Rig(std::uint32_t ranks, std::uint32_t rank) : owned(6U, ranks, rank), taps(device, owned.count()) {
            device.set_sequences(owned.count());
        }
        ds::OwnedDraftSlots owned;
        FakeContextDevice device;
        FakeContextTaps taps;
    };
    for (const std::uint32_t ranks : {1U, 2U}) {
        for (std::uint32_t rank = 0; rank < ranks; ++rank) {
            Rig serial(ranks, rank), grouped(ranks, rank);
            Contexts one(serial.device, serial.taps, serial.owned, "full"), many(grouped.device, grouped.taps, grouped.owned, "full");
            std::vector<Rows> hist(6U);
            Rows slots;
            for (std::uint32_t slot = 0; slot < 6U; ++slot) {
                if (!one.owns(slot)) continue;
                slots.push_back(slot);
                hist[slot].assign(8U + slot, 50U + slot);
                const FakeSeedRows seed{0, 3U, hist[slot].size() - 3U};
                one.seed(slot, hist[slot], seed, nullptr);
                many.seed(slot, hist[slot], seed, nullptr);
            }
            for (unsigned round = 0; round < 4U; ++round) {
                // some lanes kept rows since their last draft, one did not (its context is already at the frontier)
                for (std::size_t i = 0; i < slots.size(); ++i) {
                    const auto slot = slots[i];
                    const auto kept = static_cast<std::uint32_t>((round + i) % 3U);
                    for (std::uint32_t k = 0; k < kept; ++k) hist[slot].push_back(100U * (round + 1U) + slot + k);
                    one.keep(slot, 0, 0U, kept, nullptr);
                    many.keep(slot, 0, 0U, kept, nullptr);
                }
                const auto serial_waits = serial.device.waits, grouped_waits = grouped.device.waits;
                std::vector<ds::DraftLaneView> lanes;
                Rows want;
                for (const auto slot : slots) {
                    lanes.push_back({slot, hist[slot], 900U + round});
                    want.push_back(one.prepare_draft(slot, hist[slot], 900U + round));
                }
                Rows got(lanes.size());
                many.prepare_drafts(lanes, got);
                check(got == want, "grouped preparation: the batch addresses the same contexts");
                bool equal = true;
                for (std::size_t c = 0; c < serial.device.contexts.size(); ++c)
                    equal = equal && serial.device.contexts[c].next == grouped.device.contexts[c].next &&
                        serial.device.contexts[c].added == grouped.device.contexts[c].added;
                check(equal, "grouped preparation: every context holds the same rows and the same ids in the same order");
                check(!grouped.device.group_open() && grouped.device.leases == 0U, "grouped preparation: the group is settled and no lease remains");
                check(grouped.device.waits - grouped_waits == 1U, "grouped preparation: one host wait for the batch");
                check(serial.device.waits - serial_waits >= 2U * slots.size(), "per-slot preparation waits for every slot");
            }
            check(grouped.device.groups == 4U && grouped.device.settles == 4U, "grouped preparation: one group per batch");

            // A single survivor can be owned by either rank after a wider round.
            const auto survivor = slots.back();
            const auto waits = grouped.device.waits;
            hist[survivor].push_back(812U);
            one.keep(survivor, 0, 0U, 1U, nullptr);
            many.keep(survivor, 0, 0U, 1U, nullptr);
            const auto reference = one.draft(survivor, hist[survivor], 813U, 3U);
            const auto solo = many.draft(survivor, hist[survivor], 813U, 3U, true);
            check(solo.context == reference.context && solo.anchor == reference.anchor && solo.depth == reference.depth &&
                  grouped.device.contexts[solo.context].added == serial.device.contexts[reference.context].added &&
                  grouped.device.waits == waits + 1U && !grouped.device.group_open() && grouped.device.leases == 0U,
                  "C1 grouped preparation preserves owner history and settles once");

            // a lane behind its frontier: the error leaves, the group is closed, the lanes before it are prepared
            if (slots.size() >= 2U) {
                hist[slots[0]].push_back(7U);
                many.keep(slots[0], 0, 0U, 1U, nullptr);
                hist[slots[1]].push_back(7U);  // no kept row staged for this one
                const std::vector<ds::DraftLaneView> lanes{{slots[0], hist[slots[0]], 1U}, {slots[1], hist[slots[1]], 1U}};
                Rows got(2U);
                bool refused = false;
                try {
                    many.prepare_drafts(lanes, got);
                } catch (const std::logic_error&) {
                    refused = true;
                }
                check(refused && !grouped.device.group_open() && grouped.device.leases == 0U,
                      "grouped preparation: a refused lane leaves no open group and no lease");
                check(grouped.device.contexts[many.context(slots[0])].next == hist[slots[0]].size(),
                      "grouped preparation: the lanes before the refused one are prepared");
                // the slot recovers once its row arrives; a failing settle on the error path does not mask anything
                many.keep(slots[1], 0, 0U, 1U, nullptr);
                many.prepare_drafts(lanes, got);
                check(!grouped.device.group_open(), "grouped preparation: the next batch runs");
                // a slot twice in a batch, or a slot of the other rank, is refused before any device work
                const auto groups = grouped.device.groups;
                const std::vector<ds::DraftLaneView> twice{{slots[0], hist[slots[0]], 1U}, {slots[0], hist[slots[0]], 1U}};
                bool twice_refused = false;
                try {
                    many.prepare_drafts(twice, got);
                } catch (const std::logic_error&) {
                    twice_refused = true;
                }
                check(twice_refused && grouped.device.groups == groups, "grouped preparation: a slot drafts once per batch");
            }
            if (ranks == 2U) {
                const std::uint32_t foreign = rank == 0U ? 1U : 0U;
                const auto groups = grouped.device.groups;
                const std::vector<ds::DraftLaneView> lanes{{foreign, hist[foreign], 1U}};
                Rows got(1U);
                bool refused = false;
                try {
                    many.prepare_drafts(lanes, got);
                } catch (const std::logic_error&) {
                    refused = true;
                }
                check(refused && grouped.device.groups == groups, "grouped preparation: a slot of the other rank opens no group");
            }
            // the settle itself failing is reported
            grouped.device.fail_settle = true;
            hist[slots[0]].push_back(3U);
            many.keep(slots[0], 0, 0U, 1U, nullptr);
            const std::vector<ds::DraftLaneView> last{{slots[0], hist[slots[0]], 2U}};
            Rows got(1U);
            bool reported = false;
            try {
                many.prepare_drafts(last, got);
            } catch (const std::runtime_error&) {
                reported = true;
            }
            check(reported && !grouped.device.group_open(), "grouped preparation: a failed settle is reported and the group is closed");
        }
    }
}

void test_ragged_binding() {
    const auto bind = [](const char* value, unsigned ranks = 1U) {
        constexpr auto key = "STRIX_COHORT_RAGGED_VERIFY";
#ifdef _WIN32
        check(_putenv_s(key, value ? value : "") == 0, "set ragged verify");
#else
        check((value ? setenv(key, value, 1) : unsetenv(key)) == 0, "set ragged verify");
#endif
        return ds::ds41_cohort_scheduling(draft_config(ranks)).ragged_verify;
    };
    check(!bind(nullptr) && !bind("0") && !bind("10") && !bind("1", 0U) && bind("1") && !bind(nullptr),
          "ragged verify requires explicit opt-in and a drafter");
}

void test_ragged_verify() {
    for (const auto n : {2U, 7U, 8U, 15U, 16U}) {
        const double tried[]{10.0}, kept[]{9.0};
        std::vector<sv::ProposalDepthLane> lanes(n, {tried, kept, 1U});
        Rows rooms(n, 5U);
        sv::CycleCost cost{100.0, 0.0};
        check(sv::plan_ragged_verify(rooms, lanes, 2U * n, cost, 0.0, 0.8, 1.0, 1U) &&
              rooms == Rows(n, 2U), "equal lanes share a uniform grant");
        for (unsigned i = 0; i < n; ++i) rooms[i] = i % 6U;
        const auto bounds = rooms;
        check(sv::plan_ragged_verify(rooms, lanes, 5U * n, cost, 0.0, 0.8, 1.0, 1U) &&
              rooms == bounds, "ragged grants honor K=0..5 including gated and terminal lanes");
        // Each probability crosses 0.5 after exactly the indicated number of gains.
        const double attempts[]{99.0};
        const double successes[]{20, 60, 75, 82, 86, 88};
        std::uint32_t spare = 0;
        for (unsigned i = 0; i < n; ++i) {
            lanes[i] = {attempts, std::span(successes).subspan(bounds[i], 1U), 1U};
            spare += bounds[i];
        }
        rooms.assign(n, 5U);
        check(sv::plan_ragged_verify(rooms, lanes, spare, cost, 0.0, 0.0, 1.0, 1U) &&
              rooms == bounds, "acceptance alone selects K=0..5 under one shared row cap");
        std::vector<double> walls(2U * n, 1000.0);
        walls[n - 1U] = 1.0;
        cost.measured_verify_ms = walls;
        check(sv::plan_ragged_verify(rooms, lanes, n, cost, 0.0, 0.8, 1.0, 1U) &&
              rooms == Rows(n, 0U), "measured plain wall wins and preserves every anchor");
        rooms = bounds;
        const auto cadence = 16U / n;
        for (unsigned i = 0; i < n; ++i) {
            lanes[i].last_depth = 0U;
            rooms.assign(n, 2U);
            check(sv::plan_ragged_verify(rooms, lanes, 1U, cost, 0.0, 0.8, 1.0, i * cadence) &&
                  rooms[i] == 1U && std::ranges::count(rooms, 1U) == 1,
                  "retry rotates through idle lanes even when plain wins");
        }
        cost.measured_verify_ms = {};
        rooms.assign(n, 1U);
        check(sv::plan_ragged_verify(rooms, lanes, 1U, cost, 0.0, 0.8, 1.0, 0U) &&
              rooms[0] == 1U && std::ranges::count(rooms, 1U) == 1, "retry respects a full row budget");
        rooms = bounds;
        lanes[1] = {};
        check(!sv::plan_ragged_verify(rooms, lanes, n, cost, 0.0, 0.8, 1.0, 1U) &&
              rooms == bounds, "cold lanes leave incumbent grants untouched");
    }
}

void test_rectangular_verify_draft_gate() {
    auto make_cfg = [](bool source_aware, bool rect, double margin = 0.02) {
        sv::SlotDraftGateConfig g;
        g.enabled = true;
        g.source_aware = source_aware;
        g.rectangular_verify = rect;
        g.min_lanes = 2U;
        g.warmup_samples = 2U;
        g.ewma_alpha = 0.25;
        g.reprobe_interval = 0U;
        g.margin = margin;
        return g;
    };
    auto make_price = [](double r, double draft_fixed = 0.0) {
        sv::SlotDraftGatePrice p;
        p.plain_cost = 1.0;
        p.extra_row_cost = 0.0;
        p.draft_fixed_cost = draft_fixed;
        p.draft_slot_cost = 0.0;
        p.verify_fixed_cost = r - 1.0;
        return p;
    };
    auto make_settled = [](std::size_t n, double ewma, bool multi_row = false) {
        std::vector<sv::SlotDraftGateState> states(n);
        for (auto& st : states) {
            st.ewma = ewma;
            st.observations = 10U;
            st.lookup.ewma = ewma;
            st.lookup.observations = 10U;
            st.device_draft.ewma = ewma;
            st.device_draft.observations = 10U;
            if (multi_row) {
                st.expected_prefix_tokens = ewma;
                st.prefix_observations = 10U;
                st.lookup.expected_prefix_tokens = ewma;
                st.lookup.prefix_observations = 10U;
                st.device_draft.expected_prefix_tokens = ewma;
                st.device_draft.prefix_observations = 10U;
            }
        }
        return states;
    };
    auto ptrs = [](std::vector<sv::SlotDraftGateState>& states) {
        std::vector<sv::SlotDraftGateState*> out(states.size());
        for (std::size_t i = 0U; i < states.size(); ++i) out[i] = &states[i];
        return out;
    };

    sv::SlotDraftGate gate;

    // 1. Flag off (rectangular_verify = false) gives identical decisions regardless of verify_fixed_cost.
    for (bool sa : {false, true}) {
        for (bool multi_row : {false, true}) {
            const auto cfg = make_cfg(sa, false, 0.02);
            const auto p_zero = make_price(1.0);
            const auto p_huge = make_price(2.04);
            auto st_a = make_settled(4U, multi_row ? 1.5 : 0.80, multi_row);
            auto st_b = st_a;
            std::vector<std::uint32_t> rooms_a(4U, multi_row ? 2U : 1U);
            std::vector<std::uint32_t> rooms_b = rooms_a;
            std::vector<std::uint8_t> rep_a(4U, 0U), rep_b(4U, 0U);
            std::vector<sv::SlotDraftSource> src(4U, sv::SlotDraftSource::lookup);
            const auto res_a = gate.apply(cfg, 4U, rooms_a, ptrs(st_a), p_zero, rep_a, src);
            const auto res_b = gate.apply(cfg, 4U, rooms_b, ptrs(st_b), p_huge, rep_b, src);
            check(res_a.admitted == res_b.admitted && res_a.gated == res_b.gated && rooms_a == rooms_b,
                  "rectangular_verify=false ignores verify_fixed_cost identically");
        }
    }

    // 2. One copy hit at C=4 (n=4): rejected when R exceeds 1.25 (pays for all 4 lanes).
    for (bool sa : {false, true}) {
        const auto cfg = make_cfg(sa, true, 0.0);
        const std::vector<sv::SlotDraftSource> src(4U, sv::SlotDraftSource::lookup);

        // R = 1.30: 5 / 1.30 = 3.846 < 4.0 -> rejected.
        {
            auto st = make_settled(4U, 0.0);
            st[0].ewma = 1.0;
            st[0].lookup.ewma = 1.0;
            std::vector<std::uint32_t> rooms(4U, 1U);
            std::vector<std::uint8_t> rep(4U, 0U);
            const auto res = gate.apply(cfg, 4U, rooms, ptrs(st), make_price(1.30), rep, src);
            check(res.admitted == 0U && res.gated == 4U && rooms[0] == 0U,
                  "rectangular_verify rejects one copy hit at C=4 when R=1.30 (>1.25)");
        }
        // R = 1.20: 5 / 1.20 = 4.167 > 4.0 -> admitted (only the hitting lane).
        {
            auto st = make_settled(4U, 0.0);
            st[0].ewma = 1.0;
            st[0].lookup.ewma = 1.0;
            std::vector<std::uint32_t> rooms(4U, 1U);
            std::vector<std::uint8_t> rep(4U, 0U);
            const auto res = gate.apply(cfg, 4U, rooms, ptrs(st), make_price(1.20), rep, src);
            check(res.admitted == 1U && rooms[0] == 1U,
                  "rectangular_verify admits one copy hit at C=4 when R=1.20 (<1.25)");
        }
    }

    // 3. Four hits at C=4 are admitted when R < 2.0 (margin = 0.0).
    for (bool sa : {false, true}) {
        const auto cfg = make_cfg(sa, true, 0.0);
        const std::vector<sv::SlotDraftSource> src(4U, sv::SlotDraftSource::device_draft);
        auto st = make_settled(4U, 1.0);
        std::vector<std::uint32_t> rooms(4U, 1U);
        std::vector<std::uint8_t> rep(4U, 0U);
        const auto res = gate.apply(cfg, 4U, rooms, ptrs(st), make_price(1.99), rep, src);
        check(res.admitted == 4U && res.gated == 0U,
              "rectangular_verify admits four certain hits at C=4 when R=1.99 (<2.0)");
    }

    // 4. R = 2.04 never admits at C=4 even with four certain hits (sorted & Dinkelbach).
    for (bool sa : {false, true}) {
        for (auto src_kind : {sv::SlotDraftSource::lookup, sv::SlotDraftSource::device_draft}) {
            const auto cfg = make_cfg(sa, true, 0.0);
            const std::vector<sv::SlotDraftSource> src(4U, src_kind);
            // Sorted (1-row)
            {
                auto st = make_settled(4U, 1.0, false);
                std::vector<std::uint32_t> rooms(4U, 1U);
                std::vector<std::uint8_t> rep(4U, 0U);
                const auto res = gate.apply(cfg, 4U, rooms, ptrs(st), make_price(2.04), rep, src);
                check(res.admitted == 0U && res.gated == 4U,
                      "rectangular_verify never admits at R=2.04 (sorted)");
            }
            // Dinkelbach (multi-row prefix credit = 1.0 per lane, room = 2 so planned_rows stays 1?
            // Force planned_rows = 2 with raw_credit = 1.05 so Dinkelbach runs.)
            {
                auto st = make_settled(4U, 1.05, true);
                for (auto& s : st) {
                    s.expected_prefix_tokens = 1.0;
                    s.lookup.expected_prefix_tokens = 1.0;
                    s.device_draft.expected_prefix_tokens = 1.0;
                }
                // One lane has raw_credit=1.01 so planned_rows=2 triggers Dinkelbach.
                st[0].expected_prefix_tokens = 1.01;
                st[0].lookup.expected_prefix_tokens = 1.01;
                st[0].device_draft.expected_prefix_tokens = 1.01;
                std::vector<std::uint32_t> rooms(4U, 2U);
                std::vector<std::uint8_t> rep(4U, 0U);
                const auto res = gate.apply(cfg, 4U, rooms, ptrs(st), make_price(2.04), rep, src);
                check(res.admitted == 0U && res.gated == 4U,
                      "rectangular_verify never admits at R=2.04 (Dinkelbach)");
            }
        }
    }

    // 5. Warm-up lane already drafting: treat fixed round cost as already paid.
    for (bool sa : {false, true}) {
        const auto cfg = make_cfg(sa, true, 0.02);
        const std::vector<sv::SlotDraftSource> src(4U, sv::SlotDraftSource::device_draft);
        auto st = make_settled(4U, 0.50);
        st[0].observations = 0U;
        st[0].device_draft.observations = 0U;
        std::vector<std::uint32_t> rooms(4U, 1U);
        std::vector<std::uint8_t> rep(4U, 0U);
        const auto res = gate.apply(cfg, 4U, rooms, ptrs(st), make_price(2.04, 0.50), rep, src);
        check(res.warmup == 1U && res.admitted == 3U && res.gated == 0U,
              "rectangular_verify treats fixed round cost as paid when a warm-up lane is drafting");
    }

    // 6. Source-aware mixed lookup + device_draft pays verify_fixed_cost once, not twice.
    {
        const auto cfg = make_cfg(true, true, 0.0);
        const std::vector<sv::SlotDraftSource> src = {
            sv::SlotDraftSource::lookup,
            sv::SlotDraftSource::lookup,
            sv::SlotDraftSource::device_draft,
            sv::SlotDraftSource::device_draft,
        };
        auto st = make_settled(4U, 1.0);
        std::vector<std::uint32_t> rooms(4U, 1U);
        std::vector<std::uint8_t> rep(4U, 0U);
        // R = 1.90 (verify_fixed = 0.90), draft_fixed = 0.05 -> total cost 1.95; 8 / 1.95 = 4.102 > 4.0 -> admit all 4.
        const auto res = gate.apply(cfg, 4U, rooms, ptrs(st), make_price(1.90, 0.05), rep, src);
        check(res.admitted == 4U && res.gated == 0U,
              "rectangular_verify charges verify_fixed_cost once across mixed lookup and device_draft lanes");
    }
}

void test_dynamic_slot_draft_gate() {
    // 1. Unit tests of shared SlotDraftGate math and subset selection.
    {
        auto cfg = draft_config(2U);
        cfg.dynamic_draft_gate = true;
        const auto sched = ds::ds41_cohort_scheduling(cfg);
        const auto& g = sched.slot_draft_gate;
        check(g.enabled && g.source_aware && g.min_lanes == 4U && g.routed_experts == 384U && g.active_experts == 6U,
              "DS41 dynamic draft gate binds model MoE geometry and source awareness");
        check(sched.device_draft_max_live == sv::kLaneSpecRegimeMaxLive,
              "DS41 dynamic draft gate caps paid DSpark at <= 4 live lanes");
        check(!sched.max_draft_by_live.empty() && sched.max_draft_by_live.back() != 0U &&
                  sched.max_draft_by_live.size() == cfg.row_limit - 1U,
              "DS41 dynamic draft gate keeps lookup drafts open without a trailing zero cap");
        check(g.busy_rows == cfg.row_limit, "DS41 dynamic draft gate derives busy_rows from row_limit");

        check(g.limit_rows(4U, 4U, 16U) == 16U && g.limit_rows(5U, 5U, 16U) == 16U &&
              g.limit_rows(8U, 8U, 8U) == 8U && g.limit_rows(14U, 14U, 16U) == 16U,
              "busy gate derives row ceiling from row_limit and preserves tighter backend limits");
        const sv::CycleCost prior{};
        const sv::SlotDraftGateLiveCost no_live{};
        const auto price4 = sv::resolve_slot_draft_gate_price(g, 4U, prior, no_live, false);
        const auto price8 = sv::resolve_slot_draft_gate_price(g, 8U, prior, no_live, false);
        const double theta4 = price4.marginal_threshold(4U, g.margin);
        const double theta8 = price8.marginal_threshold(8U, g.margin);
        check(theta4 > 0.50 && theta4 < 0.70, "C4 marginal acceptance threshold sits in 0.50..0.70");
        check(theta8 > 0.70 && theta8 < 0.85, "C8 marginal acceptance threshold sits in 0.70..0.85");

        sv::SlotDraftGate gate;
        const auto make_states = [&](const std::vector<double>& ewm) {
            std::vector<sv::SlotDraftGateState> states(ewm.size());
            for (std::size_t i = 0; i < ewm.size(); ++i) {
                states[i].ewma = ewm[i];
                states[i].observations = g.warmup_samples + 5U;
                states[i].device_draft.ewma = ewm[i];
                states[i].device_draft.observations = g.warmup_samples + 5U;
            }
            return states;
        };
        const auto ptrs = [](std::vector<sv::SlotDraftGateState>& states) {
            std::vector<sv::SlotDraftGateState*> out(states.size());
            for (std::size_t i = 0; i < states.size(); ++i) out[i] = &states[i];
            return out;
        };

        // C8 all-prose (0.50): 0 slots admitted -> exact C8 plain.
        {
            auto st = make_states(std::vector<double>(8U, 0.50));
            std::vector<std::uint32_t> rooms(8U, 1U);
            std::vector<std::uint8_t> reprobes(8U, 0U);
            std::vector<sv::SlotDraftSource> sources(8U, sv::SlotDraftSource::device_draft);
            const auto res = gate.apply(g, 8U, rooms, ptrs(st), price8, reprobes, sources);
            check(res.admitted == 0U && res.gated == 8U && res.reprobes == 0U,
                  "C8 all-prose gates all 8 slots to plain");
            check(std::ranges::all_of(rooms, [](auto r) { return r == 0U; }), "C8 all-prose rooms are 0");
        }

        // C8 mixed (4 code 0.90 + 4 prose 0.45): only the 4 code slots draft.
        {
            auto st = make_states({0.90, 0.45, 0.90, 0.45, 0.90, 0.45, 0.90, 0.45});
            std::vector<std::uint32_t> rooms(8U, 1U);
            std::vector<std::uint8_t> reprobes(8U, 0U);
            std::vector<sv::SlotDraftSource> sources(8U, sv::SlotDraftSource::device_draft);
            const auto res = gate.apply(g, 8U, rooms, ptrs(st), price8, reprobes, sources);
            check(res.admitted == 4U && res.gated == 4U && res.reprobes == 0U,
                  "C8 mixed admits only the 4 high-acceptance slots");
            for (std::size_t i = 0; i < 8U; ++i)
                check(rooms[i] == (i % 2U == 0U ? 1U : 0U), "C8 mixed keeps code slots and gates prose slots");
        }

        // C8 all-code (0.90): all 8 slots draft.
        {
            auto st = make_states(std::vector<double>(8U, 0.90));
            std::vector<std::uint32_t> rooms(8U, 1U);
            std::vector<std::uint8_t> reprobes(8U, 0U);
            std::vector<sv::SlotDraftSource> sources(8U, sv::SlotDraftSource::device_draft);
            const auto res = gate.apply(g, 8U, rooms, ptrs(st), price8, reprobes, sources);
            check(res.admitted == 8U && res.gated == 0U, "C8 all-code admits all 8 slots");
        }

        // C4 mixed (2 code 0.85 + 2 prose 0.40): only the 2 code slots draft.
        {
            auto st = make_states({0.85, 0.40, 0.85, 0.40});
            std::vector<std::uint32_t> rooms(4U, 3U);
            std::vector<std::uint8_t> reprobes(4U, 0U);
            std::vector<sv::SlotDraftSource> sources(4U, sv::SlotDraftSource::device_draft);
            const auto res = gate.apply(g, 4U, rooms, ptrs(st), price4, reprobes, sources);
            check(res.admitted == 2U && res.gated == 2U, "C4 mixed admits only the 2 high-acceptance slots");
            check(rooms[0] == 3U && rooms[1] == 0U && rooms[2] == 3U && rooms[3] == 0U,
                  "C4 mixed preserves depth on admitted slots and zeros gated slots");
        }

        // Live measured cost with shared expert overlap (low row_ms = 2.0 ms) admits medium slots.
        {
            const sv::SlotDraftGateLiveCost overlap{86.5, 2.0, 2.0};
            const auto live_price = sv::resolve_slot_draft_gate_price(g, 8U, prior, overlap, true);
            auto st = make_states(std::vector<double>(8U, 0.50));
            std::vector<std::uint32_t> rooms(8U, 1U);
            std::vector<std::uint8_t> reprobes(8U, 0U);
            std::vector<sv::SlotDraftSource> sources(8U, sv::SlotDraftSource::device_draft);
            const auto res = gate.apply(g, 8U, rooms, ptrs(st), live_price, reprobes, sources);
            check(res.admitted == 8U && res.gated == 0U,
                  "live measured low marginal row cost admits slots when route overlap makes drafting profitable");
        }

        // Re-probe throttling (at most 1 gated lane per round) and prose->code recovery.
        {
            auto st = make_states(std::vector<double>(8U, 0.40));
            for (auto& s : st) s.gated_rounds = g.reprobe_interval;
            std::vector<std::uint32_t> rooms(8U, 1U);
            std::vector<std::uint8_t> reprobes(8U, 0U);
            std::vector<sv::SlotDraftSource> sources(8U, sv::SlotDraftSource::device_draft);
            const auto res = gate.apply(g, 8U, rooms, ptrs(st), price8, reprobes, sources);
            check(res.reprobes == 1U && res.gated == 7U && reprobes[0] == 1U && rooms[0] == 1U,
                  "periodic re-probe admits at most one due gated lane per round");
            // On a re-probe hit, next_reprobe shortens for rapid prose->code recovery.
            st[0].observe(true, g);
            check(st[0].next_reprobe == g.reprobe_hit_interval && st[0].ewma > 0.40,
                  "re-probe hit shortens cooldown and raises EWMA");
            for (int k = 0; k < 12; ++k) st[0].observe(true, g);
            check(st[0].ewma >= 0.85, "sustained hits lift EWMA above C8 threshold");
        }
    }

    // 2. Full CohortDecoder + Ds41CohortDecoder integration at C8 (mixed & all-prose + exact_schedule).
    struct ControlledDraftOps : DraftOps {
        explicit ControlledDraftOps(std::uint32_t slots, std::uint32_t high_mask)
            : DraftOps(slots, 0U, 1U), high_acceptance_mask(high_mask), slot_drafts(slots, 0U) {}
        std::uint32_t high_acceptance_mask = 0U;
        std::vector<std::uint64_t> slot_drafts;

        dsp::Draft draft(std::uint32_t slot, std::uint32_t anchor, std::uint64_t position, std::uint32_t room) {
            ++slot_drafts.at(slot);
            auto d = DraftOps::draft(slot, anchor, position, room);
            if (((high_acceptance_mask >> slot) & 1U) != 0U) {
                // High-acceptance code/JSON slot (~100% first-draft hit).
                Rows c = taps[slot];
                c.push_back(anchor);
                d.tokens[0] = anchor;
                for (std::uint32_t j = 0U; j < dsp::block_size; ++j) {
                    const auto next = next_id(c);
                    d.tokens[j + 1U] = next;
                    d.confidence[j] = 4.0F;
                    c.push_back(next);
                }
            } else {
                // Low-acceptance prose slot (0% first-draft hit).
                for (std::uint32_t j = 1U; j <= dsp::block_size; ++j) d.tokens[j] = (d.tokens[j] + 1U) % kVocab;
            }
            return d;
        }
    };

    const auto run_c8 = [&](std::uint32_t high_mask, bool gate_on, bool exact_sched, bool ragged = false) {
        ControlledDraftOps ops(8U, high_mask);
        auto cfg = draft_config(1U);
        cfg.context_draft = false;
        cfg.dynamic_draft_gate = gate_on;
        auto backend = ds::make_ds41_cohort(ops, cfg);
        auto sched = ds::ds41_cohort_scheduling(cfg);
        sched.learn_cost = false;
        sched.round_arms.enabled = false;
        sched.exact_schedule = exact_sched;
        sched.ragged_verify = ragged;
        sched.device_draft_max_live = 0U;  // paid-draft gate test exercises 8 live lanes without the <=4 DSpark cap
        CohortDecoder dec(*backend, sched);
        dec.set_fake_clock(1.0);
        std::vector<Rows> expected;
        for (std::uint32_t i = 0; i < 8U; ++i) {
            const auto p = prompt_of(16U, i);
            expected.push_back(solo(p, 64U));
            dec.submit(request(i + 1U, p, 64U));
        }
        dec.run();
        const auto finished = dec.take_finished();
        check(finished.size() == 8U, "dynamic gate C8: all 8 requests finished");
        for (const auto& r : finished) {
            check(r.error.empty() && r.ids == expected.at(static_cast<std::size_t>(r.id - 1U)),
                  "dynamic gate C8: emitted IDs equal exact solo reference");
        }
        if (ragged && !exact_sched)
            check(ops.commits > 0U, "ragged C8 rolls back rejected proposals");
        return std::tuple{ops.slot_drafts, ops.draft_calls, dec.physical_rows(),
                          dec.slot_draft_gate_admitted_lanes(), dec.slot_draft_gate_gated_lanes()};
    };

    // DraftOps checks each committed prefix against the rolled-back target before the next draft.
    // With only one draft per lane both planners can buy identical work.
    // Check that every rejected lane gets another chance after its first miss.
    const auto ragged_calls = std::get<0>(run_c8(0x0FU, false, false, true));
    for (std::size_t i = 4U; i < ragged_calls.size(); ++i)
        check(ragged_calls[i] > 1U && ragged_calls[i] < ragged_calls[i - 4U],
              "ragged C8 retries low-acceptance lanes less often than productive lanes");
    check(run_c8(0x0FU, false, true, true) == run_c8(0x0FU, false, true),
          "exact schedule bypasses ragged allocation");

    // Mixed C8: slots 0..3 high acceptance (0x0F), slots 4..7 low acceptance.
    {
        const auto [slot_drafts, total_drafts, phys_rows, admitted, gated] = run_c8(0x0FU, true, false);
        const auto [off_drafts, off_total, off_rows, off_adm, off_gat] = run_c8(0x0FU, false, false);
        (void)off_drafts;
        check(off_adm == 0U && off_gat == 0U, "gate off records zero gate decisions");
        check(admitted > 0U && gated > 0U, "mixed C8 gate admits high slots and gates low slots");
        std::uint64_t high_calls = 0U, low_calls = 0U;
        for (std::uint32_t i = 0; i < 4U; ++i) high_calls += slot_drafts[i];
        for (std::uint32_t i = 4U; i < 8U; ++i) low_calls += slot_drafts[i];
        check(high_calls > low_calls * 2U, "mixed C8 drafts high-acceptance slots far more than low-acceptance slots");
        check(total_drafts < off_total && phys_rows < off_rows,
              "mixed C8 gate cuts wasted drafts and extra verify rows vs ungated");
    }

    // All-prose C8: all 8 slots low acceptance (0x00).
    {
        const auto [slot_drafts, total_drafts, phys_rows, admitted, gated] = run_c8(0x00U, true, false);
        const auto [off_drafts, off_total, off_rows, off_adm, off_gat] = run_c8(0x00U, false, false);
        (void)slot_drafts;
        (void)off_drafts;
        (void)off_adm;
        (void)off_gat;
        check(admitted == 0U && gated > 300U, "all-prose C8 admits zero settled slots and gates steadily");
        check(total_drafts <= 40U && total_drafts < off_total && phys_rows < off_rows,
              "all-prose C8 eliminates wasted drafts after warmup");
    }

    // exact_schedule determinism: two identical runs take identical decisions and exact solo IDs.
    {
        const auto a = run_c8(0x0FU, true, true);
        const auto b = run_c8(0x0FU, true, true);
        check(a == b && std::get<3>(a) > 0U && std::get<4>(a) > 0U,
              "exact_schedule dynamic draft gate is deterministic and active");
    }
}

void test_source_aware_draft_gate() {
    // 1. Unit tests: separate EWMAs, zero draft cost for lookup, lookup admitted when device_draft is declined.
    {
        sv::SlotDraftGateConfig g;
        g.enabled = true;
        g.source_aware = true;
        g.min_lanes = 4U;
        g.warmup_samples = 2U;
        g.ewma_alpha = 0.25;
        g.reprobe_interval = 0U;
        g.margin = 0.02;

        // Legacy mode (source_aware = false) leaves per-source stats untouched and updates single EWMA.
        {
            sv::SlotDraftGateConfig legacy = g;
            legacy.source_aware = false;
            sv::SlotDraftGateState st;
            st.observe(true, legacy, sv::SlotDraftSource::lookup);
            st.observe(false, legacy, sv::SlotDraftSource::device_draft);
            check(st.observations == 2U && st.lookup.observations == 0U && st.device_draft.observations == 0U,
                  "source_aware=false keeps legacy single-EWMA behavior");
        }

        // Source-aware mode tracks lookup and device_draft EWMAs independently.
        {
            sv::SlotDraftGateState st;
            for (int i = 0; i < 6; ++i) st.observe(true, g, sv::SlotDraftSource::lookup);
            for (int i = 0; i < 6; ++i) st.observe(false, g, sv::SlotDraftSource::device_draft);
            check(st.lookup.observations == 6U && st.device_draft.observations == 6U,
                  "source-aware observations increment independently");
            check(st.ewma_for(sv::SlotDraftSource::lookup, g) > 0.99 &&
                      st.ewma_for(sv::SlotDraftSource::device_draft, g) < 0.01,
                  "source-aware EWMAs isolate lookup hits from device_draft misses");
            check(!st.warming_up(g, sv::SlotDraftSource::lookup) &&
                      !st.warming_up(g, sv::SlotDraftSource::device_draft),
                  "source-aware warmup completes per source");
            sv::SlotDraftGateState half;
            for (int i = 0; i < 2; ++i) half.observe(true, g, sv::SlotDraftSource::lookup);
            check(!half.warming_up(g, sv::SlotDraftSource::lookup) &&
                      half.warming_up(g, sv::SlotDraftSource::device_draft),
                  "lookup warmup does not warm up device_draft");
        }

        // Zero draft cost for lookup drafts lowers its marginal threshold vs device_draft.
        sv::SlotDraftGatePrice price;
        price.plain_cost = 100.0;
        price.extra_row_cost = 2.0;      // DeltaU * e + row
        price.draft_fixed_cost = 10.4;   // measured single DSpark cost
        price.draft_slot_cost = 1.5;     // per-slot draft cost
        check(price.marginal_row_cost(sv::SlotDraftSource::lookup) == 2.0 &&
                  price.fixed_draft_cost(sv::SlotDraftSource::lookup) == 0.0 &&
                  price.marginal_row_cost(sv::SlotDraftSource::device_draft) == 3.5 &&
                  price.fixed_draft_cost(sv::SlotDraftSource::device_draft) == 10.4,
              "lookup charges zero fixed and per-slot draft cost");
        const double theta_lookup = price.marginal_threshold(32U, g.margin, sv::SlotDraftSource::lookup);
        const double theta_device = price.marginal_threshold(32U, g.margin, sv::SlotDraftSource::device_draft);
        check(theta_lookup < theta_device,
              "lookup marginal acceptance threshold is strictly lower than device_draft threshold");

        // At B=32 with equal acceptance (0.75), lookup lanes are admitted while device_draft lanes are declined.
        {
            sv::SlotDraftGate gate;
            std::vector<sv::SlotDraftGateState> states(32U);
            std::vector<sv::SlotDraftGateState*> state_ptrs(32U);
            std::vector<sv::SlotDraftSource> sources(32U);
            std::vector<std::uint32_t> rooms(32U, 1U);
            std::vector<std::uint8_t> reprobes(32U, 0U);
            for (std::size_t i = 0U; i < 32U; ++i) {
                const bool is_lookup = (i % 2U) == 0U;
                sources[i] = is_lookup ? sv::SlotDraftSource::lookup : sv::SlotDraftSource::device_draft;
                states[i].lookup.ewma = 0.75;
                states[i].lookup.observations = 10U;
                states[i].device_draft.ewma = 0.75;
                states[i].device_draft.observations = 10U;
                state_ptrs[i] = &states[i];
            }
            const auto res = gate.apply(g, 32U, rooms, state_ptrs, price, reprobes, sources);
            check(res.admitted == 16U && res.gated == 16U,
                  "source-aware gate admits all 16 lookup lanes and declines all 16 device_draft lanes");
            for (std::size_t i = 0U; i < 32U; ++i) {
                const std::uint32_t expected_room = (i % 2U) == 0U ? 1U : 0U;
                check(rooms[i] == expected_room, "lookup lanes keep room while device_draft lanes are gated");
            }
        }
    }

    // 2. Cohort integration: device_draft_max_live=4 stops paid device drafts at C8 while lookup drafts keep running.
    {
        auto run_cap = [](std::uint32_t dev_max_live) {
            DraftOps ops(8U, 0U, 1U);
            auto cfg = draft_config(1U);
            cfg.context_draft = true;
            cfg.dynamic_draft_gate = false;
            auto backend = ds::make_ds41_cohort(ops, cfg);
            auto sched = ds::ds41_cohort_scheduling(cfg);
            sched.learn_cost = false;
            sched.round_arms.enabled = false;
            sched.exact_schedule = true;
            sched.device_draft_max_live = dev_max_live;
            CohortDecoder dec(*backend, sched);
            dec.set_fake_clock(1.0);
            std::vector<Rows> expected;
            for (std::uint32_t i = 0U; i < 8U; ++i) {
                const Rows half = prompt_of(12U, i);
                Rows p = half;
                p.insert(p.end(), half.begin(), half.end());
                expected.push_back(solo(p, 24U));
                dec.submit(request(i + 1U, p, 24U));
            }
            dec.run();
            const auto finished = dec.take_finished();
            check(finished.size() == 8U, "device_draft_max_live C8: all 8 requests finished");
            std::uint64_t total_drafted = 0U, total_accepted = 0U;
            for (const auto& r : finished) {
                check(r.error.empty() && r.ids == expected.at(static_cast<std::size_t>(r.id - 1U)),
                      "device_draft_max_live C8: emitted IDs equal exact solo reference");
                total_drafted += r.drafted;
                total_accepted += r.accepted;
            }
            return std::tuple{ops.draft_calls, total_drafted, total_accepted};
        };

        const auto [uncapped_drafts, uncapped_drafted, uncapped_accepted] = run_cap(0U);
        const auto [capped_drafts, capped_drafted, capped_accepted] = run_cap(4U);
        (void)uncapped_drafted;
        (void)uncapped_accepted;
        check(uncapped_drafts > 0U, "default device_draft_max_live=0 runs device drafts at C8");
        check(capped_drafts == 0U && capped_drafted > 0U,
              "device_draft_max_live=4 skips paid device drafts at C8 while preserving exact lookup drafting");
        check(capped_accepted <= capped_drafted,
              "device_draft_max_live=4 accepted lookup drafts stay bounded by drafted count");
    }

    // 3. Cohort integration: source_aware=true on a mixed copy/prose C8 cohort preserves exact solo IDs.
    {
        DraftOps ops(8U, 0U, 1U);
        ops.row_limit = 12U;
        auto cfg = draft_config(1U);
        cfg.context_draft = true;
        cfg.dynamic_draft_gate = true;
        auto backend = ds::make_ds41_cohort(ops, cfg);
        auto sched = ds::ds41_cohort_scheduling(cfg);
        sched.learn_cost = false;
        sched.round_arms.enabled = false;
        sched.exact_schedule = true;
        sched.slot_draft_gate.source_aware = true;
        sched.device_draft_max_live = 4U;
        CohortDecoder dec(*backend, sched);
        dec.set_fake_clock(1.0);
        std::vector<Rows> expected;
        for (std::uint32_t i = 0U; i < 8U; ++i) {
            Rows p;
            if (i < 4U) {
                const Rows half = prompt_of(12U, i);
                p = half;
                p.insert(p.end(), half.begin(), half.end());
            } else {
                p = prompt_of(24U, i + 10U);
            }
            expected.push_back(solo(p, 32U));
            dec.submit(request(i + 1U, p, 32U));
        }
        dec.run();
        const auto finished = dec.take_finished();
        check(finished.size() == 8U, "source_aware C8: all 8 requests finished");
        for (const auto& r : finished) {
            check(r.error.empty() && r.ids == expected.at(static_cast<std::size_t>(r.id - 1U)),
                  "source_aware C8: emitted IDs equal exact solo reference");
        }
        check(ops.draft_calls == 0U, "source_aware C8 with device_draft_max_live=4 avoids paid device drafts");
    }
}

void test_ds41_lookup_limits_and_batched_proposals() {
    // 1. Wide scheduling config with dynamic_draft_gate enabled vs disabled (default unchanged).
    for (const auto width : {32U, 64U}) {
        auto cfg = draft_config(2U);
        cfg.slots = width;
        cfg.row_limit = width;
        cfg.draft_live = sv::kLaneSpecRegimeMaxLive;
        cfg.context_draft = true;

        cfg.dynamic_draft_gate = false;
        const auto off = ds::ds41_cohort_scheduling(cfg);
        check(!off.slot_draft_gate.enabled && !off.slot_draft_gate.source_aware,
              "default dynamic_draft_gate=false keeps gate disabled");
        check(off.device_draft_max_live == 0U, "default dynamic_draft_gate=false leaves device_draft_max_live at 0");
        check(off.max_draft_by_live.size() == sv::kLaneSpecRegimeMaxLive + 1U && off.max_draft_by_live.back() == 0U,
              "default dynamic_draft_gate=false preserves trailing zero cap");

        cfg.dynamic_draft_gate = true;
        const auto on = ds::ds41_cohort_scheduling(cfg);
        check(on.slot_draft_gate.enabled && on.slot_draft_gate.source_aware,
              "dynamic_draft_gate=true enables source_aware gate");
        check(on.device_draft_max_live == sv::kLaneSpecRegimeMaxLive,
              "dynamic_draft_gate=true caps paid DSpark at <= 4 live lanes");
        check(on.slot_draft_gate.busy_rows == width,
              "dynamic_draft_gate=true derives busy_rows from row_limit");
        check(on.slot_draft_gate.limit_rows(width / 2U, width / 2U, width) == width,
              "dynamic_draft_gate=true allows drafting when spare rows exist at wide C");
        check(on.max_draft_by_live.size() == width - 1U && on.max_draft_by_live.back() >= 1U,
              "dynamic_draft_gate=true removes trailing zero cap for free lookup");
    }

    // 1b. Opt-in hybrid lookup via STRIX_SERVE_LOOKUP_MAX_LIVE (dynamic_draft_gate=false) and
    //     configurable lane-spec regime ceiling via STRIX_SERVE_LANE_SPEC_MAX_LIVE.
    {
        struct ScopedDs41Env {
            const char* name;
            explicit ScopedDs41Env(const char* n, const char* v) : name(n) { set(v); }
            ~ScopedDs41Env() { set(nullptr); }
            void set(const char* v) const {
#ifdef _WIN32
                _putenv_s(name, v ? v : "");
#else
                if (v) setenv(name, v, 1);
                else unsetenv(name);
#endif
            }
        };
        {
            const ScopedDs41Env env_lookup("STRIX_SERVE_LOOKUP_MAX_LIVE", "24");
            auto cfg = draft_config(2U);
            cfg.slots = 32U;
            cfg.row_limit = 32U;
            cfg.draft_live = sv::kLaneSpecRegimeMaxLive;
            cfg.context_draft = true;
            cfg.dynamic_draft_gate = false;
            const auto sched = ds::ds41_cohort_scheduling(cfg);
            check(!sched.slot_draft_gate.enabled,
                  "STRIX_SERVE_LOOKUP_MAX_LIVE with dynamic_draft_gate=false keeps slot_draft_gate off");
            check(sched.device_draft_max_live == sv::kLaneSpecRegimeMaxLive,
                  "STRIX_SERVE_LOOKUP_MAX_LIVE keeps paid DSpark capped at regime (4)");
            check(sched.max_draft_by_live.size() == 25U && sched.max_draft_by_live[23U] >= 1U &&
                  sched.max_draft_by_live.back() == 0U,
                  "STRIX_SERVE_LOOKUP_MAX_LIVE=24 opens free lookup for C=5..24 with trailing 0");
        }
        {
            const ScopedDs41Env env_regime("STRIX_SERVE_LANE_SPEC_MAX_LIVE", "8");
            auto cfg = draft_config(2U);
            cfg.slots = 32U;
            cfg.row_limit = 32U;
            cfg.draft_live = 0U;
            cfg.context_draft = true;
            cfg.dynamic_draft_gate = true;
            const auto sched = ds::ds41_cohort_scheduling(cfg);
            check(sched.device_draft_max_live == 8U,
                  "dynamic_draft_gate=true respects STRIX_SERVE_LANE_SPEC_MAX_LIVE=8");
            check(sched.slot_draft_gate.busy_lanes == 9U,
                  "dynamic_draft_gate=true derives busy_lanes from configurable device_draft_max_live");
        }
    }

    // 2. propose_slots splits >16 lanes into batches of up to 16 preserving exact lane order and parity.
    {
        constexpr std::uint32_t lanes = 20U;
        DraftOps ops(lanes, 0U, 1U);
        ops.row_limit = 32U;
        auto cfg = draft_config(1U);
        cfg.slots = lanes;
        cfg.row_limit = 32U;
        cfg.context_draft = true;
        ds::Ds41CohortDecoder<DraftOps> decoder(ops, cfg);
        std::vector<sv::CohortProposal> batch;
        batch.reserve(lanes);
        for (std::uint32_t slot = 0U; slot < lanes; ++slot) {
            const Rows prompt = prompt_of(6U, slot);
            const auto first = decoder.prefill_slot_first(slot, prompt, true);
            batch.push_back({slot, 1U, 0U, static_cast<std::uint64_t>(prompt.size()), first});
        }
        decoder.propose_slots(batch);
        check(ops.draft_calls == lanes, "propose_slots(>16): drafts every lane across split batches without throwing");
        for (std::uint32_t slot = 0U; slot < lanes; ++slot) {
            std::vector<std::uint32_t> tokens;
            std::vector<double> probs;
            decoder.propose_slot(slot, 1U, tokens, probs);
            const Rows prompt = prompt_of(6U, slot);
            const auto expected = synthetic_draft(prompt, next_id(prompt));
            check(tokens.size() == 1U && probs.size() == 1U && tokens[0] == expected.tokens[1U],
                  "propose_slots(>16): split-batch proposal matches lane's exact synthetic draft");
        }
    }
}

void test_ds41_fork_slot() {
    struct ScopedEnv {
        std::string name;
        bool had = false;
        std::string prev;
        static void assign(const char* k, const char* v) {
#ifdef _WIN32
            ::_putenv_s(k, v ? v : "");
#else
            if (v) ::setenv(k, v, 1);
            else ::unsetenv(k);
#endif
        }
        ScopedEnv(const char* k, const char* v) : name(k) {
            if (const char* cur = strix::envcfg::lookup_unrecorded(k)) {
                had = true;
                prev = cur;
            }
            assign(k, v);
        }
        ~ScopedEnv() { assign(name.c_str(), had ? prev.c_str() : nullptr); }
    };

    struct ForkOps : FakeOps {
        using FakeOps::FakeOps;
        std::uint64_t forks = 0;
        bool refuse_fork = false;
        bool throw_fork = false;

        bool fork_slot(std::uint32_t src, std::uint32_t dst, std::uint64_t rows) {
            check(reserved.at(dst) && ctx[dst].empty(), "ops.fork_slot: dst must be freshly reserved");
            if (throw_fork) throw std::runtime_error("device fork failure");
            if (refuse_fork || src == dst || !reserved.at(src) || ctx[src].size() != rows) return false;
            ctx[dst] = ctx[src];
            ++forks;
            return true;
        }
    };

    // 1. Ops without fork_slot: FixedKvCohort::fork_slot falls back to capture+restore and enforces all guards.
    {
        const ScopedEnv clear_gpu("STRIX_DS41_GPU_FORK_SLOT", nullptr);
        FakeOps ops(4U);
        auto cfg = config(4U, 7U);
        auto backend = ds::make_ds41_cohort(ops, cfg);
        check(backend->supports_lane_fork(), "ds41 fork_slot: advertises supports_lane_fork");
        const auto prefix = prompt_of(16U, 3U);
        const auto suffix = prompt_of(5U, 9U);
        Rows full = prefix;
        full.insert(full.end(), suffix.begin(), suffix.end());
        backend->prefill(0U, prefix, true);
        check(!backend->fork_slot(0U, 0U, prefix.size()), "ds41 fork_slot: self-fork refused");
        check(!backend->fork_slot(0U, 1U, 0U), "ds41 fork_slot: zero rows refused");
        check(!backend->fork_slot(0U, 1U, prefix.size() - 1U), "ds41 fork_slot: non-position frontier refused");
        check(!backend->fork_slot(2U, 1U, prefix.size()), "ds41 fork_slot: unusable src refused");
        check(backend->fork_slot(0U, 1U, prefix.size()) && ops.captures == 1U && ops.restores == 1U,
              "ds41 fork_slot: ops without fork_slot uses capture+restore fallback");
        backend->prefill(1U, suffix, false);
        check(ops.ctx[1U] == full, "ds41 fork_slot: fallback continuation matches full prompt context");
        // After a decode row with max_draft > 0, prompt-incompatible state must fail closed.
        ds::Ds41CohortDecoder<FakeOps> raw_dec(ops, cfg);
        const auto first = raw_dec.prefill_slot_first(2U, prefix, true);
        Rows out(1U);
        raw_dec.decode_slots({2U}, std::span<const std::uint32_t>(&first, 1U), out);
        check(!raw_dec.fork_slot(2U, 3U, prefix.size() + 1U),
              "ds41 fork_slot: speculative reply state refused");
    }

    // 2. Ops with fork_slot: default OFF preserves capture+restore parity; opt-in STRIX_DS41_GPU_FORK_SLOT=1
    // uses direct ops.fork_slot with zero capture/restore round-trip.
    {
        const ScopedEnv default_off("STRIX_DS41_GPU_FORK_SLOT", nullptr);
        ForkOps ops(4U);
        auto cfg = config(4U, 0U);
        auto backend = ds::make_ds41_cohort(ops, cfg);
        const auto prefix = prompt_of(12U, 4U);
        backend->prefill(0U, prefix, true);
        check(backend->fork_slot(0U, 1U, prefix.size()) && ops.forks == 0U && ops.captures == 1U && ops.restores == 1U,
              "ds41 fork_slot: default OFF preserves capture+restore path");
    }
    {
        const ScopedEnv gpu_on("STRIX_DS41_GPU_FORK_SLOT", "1");
        ForkOps ops(4U);
        auto cfg = config(4U, 0U);
        auto backend = ds::make_ds41_cohort(ops, cfg);
        const auto prefix = prompt_of(12U, 5U);
        const auto tail = prompt_of(4U, 8U);
        Rows full = prefix;
        full.insert(full.end(), tail.begin(), tail.end());
        backend->prefill(0U, prefix, true);
        check(backend->fork_slot(0U, 1U, prefix.size()) && ops.forks == 1U && ops.captures == 0U && ops.restores == 0U,
              "ds41 fork_slot: STRIX_DS41_GPU_FORK_SLOT=1 uses direct ops.fork_slot without capture/restore");
        backend->prefill(1U, tail, false);
        check(ops.ctx[1U] == full, "ds41 fork_slot: GPU fork continuation matches full prompt context");
        // Refused ops.fork_slot leaves dst fresh at pos 0 (usable for cold prefill).
        ops.refuse_fork = true;
        check(!backend->fork_slot(0U, 2U, prefix.size()), "ds41 fork_slot: refused ops.fork_slot fails closed");
        backend->prefill(2U, full, true);
        check(ops.ctx[2U] == full, "ds41 fork_slot: slot remains cold-prefillable after refused GPU fork");
        // Throwing ops.fork_slot propagates and marks dst unusable until re-reserved.
        ops.refuse_fork = false;
        ops.throw_fork = true;
        bool threw = false;
        try {
            (void)backend->fork_slot(0U, 3U, prefix.size());
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, "ds41 fork_slot: throwing ops.fork_slot propagates");
        ops.throw_fork = false;
        backend->prefill(3U, full, true);
        check(ops.ctx[3U] == full, "ds41 fork_slot: slot recovers on next fresh prefill after throwing GPU fork");
    }

    // 3. Invalid STRIX_DS41_GPU_FORK_SLOT throws std::invalid_argument loudly.
    {
        const ScopedEnv bad_flag("STRIX_DS41_GPU_FORK_SLOT", "bogus");
        ForkOps ops(2U);
        auto cfg = config(2U, 0U);
        auto backend = ds::make_ds41_cohort(ops, cfg);
        const auto prefix = prompt_of(8U, 1U);
        backend->prefill(0U, prefix, true);
        bool threw = false;
        try {
            (void)backend->fork_slot(0U, 1U, prefix.size());
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "ds41 fork_slot: invalid STRIX_DS41_GPU_FORK_SLOT throws");
    }

    // 4. End-to-end CohortDecoder sibling fork_frontier with STRIX_DS41_GPU_FORK_SLOT=1.
    {
        const ScopedEnv gpu_on("STRIX_DS41_GPU_FORK_SLOT", "1");
        ForkOps ops(4U);
        auto cfg = config(4U, 0U);
        auto backend = ds::make_ds41_cohort(ops, cfg);
        auto sched = ds::ds41_cohort_scheduling(cfg);
        CohortDecoder decoder(*backend, sched);
        const auto shared = prompt_of(16U, 6U);
        const auto frontier = std::make_shared<const std::size_t>(shared.size());
        Rows p0 = shared, p1 = shared;
        p0.insert(p0.end(), {1U, 2U, 3U});
        p1.insert(p1.end(), {4U, 5U, 6U});
        auto r0 = request(10U, p0, 6U);
        auto r1 = request(11U, p1, 6U);
        r0.fork_frontier = frontier;
        r1.fork_frontier = frontier;
        decoder.submit(r0);
        decoder.submit(r1);
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == 2U, "ds41 fork_slot e2e: both siblings finished");
        check(ops.forks == 1U && ops.captures == 0U && ops.restores == 0U,
              "ds41 fork_slot e2e: sibling forked via GPU D2D without capture/restore");
        for (const auto& r : results) {
            const auto& prompt = (r.id == 10U) ? p0 : p1;
            check(r.error.empty() && r.ids == solo(prompt, 6U),
                  "ds41 fork_slot e2e: sibling output matches exact solo IDs");
            if (r.id == 11U) check(r.restored == shared.size(), "ds41 fork_slot e2e: sibling reports restored frontier");
        }
    }

    // 5. End-to-end ReplicatedCohort + follow_cohort forwards supports_lane_fork() and replicates fork_lane_from().
    {
        const ScopedEnv gpu_on("STRIX_DS41_GPU_FORK_SLOT", "1");
        auto [lead, follow] = host_pair();
        ForkOps ops0(4U), ops1(4U);
        auto cfg0 = config(4U, 0U);
        auto cfg1 = cfg0;
        cfg1.rank = 1U;
        auto local = ds::make_ds41_cohort(ops0, cfg0);
        auto remote = ds::make_ds41_cohort(ops1, cfg1);
        const auto rep_opts0 = ds::ds41_cohort_replica(cfg0, 0U, *lead, "ds41-host");
        const auto rep_opts1 = ds::ds41_cohort_replica(cfg1, 0U, *follow, "ds41-host");
        sv::ReplicatedCohort pair(*local, *lead, rep_opts0);
        auto replica = std::async(std::launch::async, [&] { return sv::follow_cohort(*remote, *follow, rep_opts1); });
        try {
            check(pair.supports_lane_fork(), "replicated ds41 fork_slot: ReplicatedCohort advertises supports_lane_fork");
            auto sched = ds::ds41_cohort_scheduling(cfg0);
            CohortDecoder decoder(pair, sched);
            const auto shared = prompt_of(16U, 6U);
            const auto frontier = std::make_shared<const std::size_t>(shared.size());
            Rows p0 = shared, p1 = shared;
            p0.insert(p0.end(), {1U, 2U, 3U});
            p1.insert(p1.end(), {4U, 5U, 6U});
            auto r0 = request(20U, p0, 6U);
            auto r1 = request(21U, p1, 6U);
            r0.fork_frontier = frontier;
            r1.fork_frontier = frontier;
            decoder.submit(r0);
            decoder.submit(r1);
            decoder.run();
            const auto results = decoder.take_finished();
            pair.close();
            (void)replica.get();
            check(results.size() == 2U, "replicated ds41 fork_slot: both siblings finished");
            check(ops0.forks == 1U && ops1.forks == 1U && ops0.captures == 0U && ops1.captures == 0U &&
                      ops0.restores == 0U && ops1.restores == 0U,
                  "replicated ds41 fork_slot: both ranks forked via GPU D2D without capture/restore");
            for (const auto& r : results) {
                const auto& prompt = (r.id == 20U) ? p0 : p1;
                check(r.error.empty() && r.ids == solo(prompt, 6U),
                      "replicated ds41 fork_slot: sibling output matches exact solo IDs");
                if (r.id == 21U) check(r.restored == shared.size(), "replicated ds41 fork_slot: sibling reports restored frontier");
            }
        } catch (...) {
            pair.close();
            (void)replica.get();
            throw;
        }
    }

    // 6. ReplicatedCohort peer fork refusal: rank 1 declines -> rank 0 rolls back dst cleanly and both fall back to cold prefill.
    {
        const ScopedEnv gpu_on("STRIX_DS41_GPU_FORK_SLOT", "1");
        auto [lead, follow] = host_pair();
        ForkOps ops0(4U), ops1(4U);
        ops1.refuse_fork = true;
        auto cfg0 = config(4U, 0U);
        auto cfg1 = cfg0;
        cfg1.rank = 1U;
        auto local = ds::make_ds41_cohort(ops0, cfg0);
        auto remote = ds::make_ds41_cohort(ops1, cfg1);
        const auto rep_opts0 = ds::ds41_cohort_replica(cfg0, 0U, *lead, "ds41-host");
        const auto rep_opts1 = ds::ds41_cohort_replica(cfg1, 0U, *follow, "ds41-host");
        sv::ReplicatedCohort pair(*local, *lead, rep_opts0);
        auto replica = std::async(std::launch::async, [&] { return sv::follow_cohort(*remote, *follow, rep_opts1); });
        try {
            auto sched = ds::ds41_cohort_scheduling(cfg0);
            CohortDecoder decoder(pair, sched);
            const auto shared = prompt_of(16U, 7U);
            const auto frontier = std::make_shared<const std::size_t>(shared.size());
            Rows p0 = shared, p1 = shared;
            p0.insert(p0.end(), {7U, 8U, 9U});
            p1.insert(p1.end(), {10U, 11U, 12U});
            auto r0 = request(30U, p0, 6U);
            auto r1 = request(31U, p1, 6U);
            r0.fork_frontier = frontier;
            r1.fork_frontier = frontier;
            decoder.submit(r0);
            decoder.submit(r1);
            decoder.run();
            const auto results = decoder.take_finished();
            pair.close();
            (void)replica.get();
            check(results.size() == 2U, "replicated ds41 fork_slot peer refusal: both siblings finished");
            check(ops0.forks == 1U && ops1.forks == 0U,
                  "replicated ds41 fork_slot peer refusal: rank 0 attempted fork and rank 1 declined");
            for (const auto& r : results) {
                const auto& prompt = (r.id == 30U) ? p0 : p1;
                check(r.error.empty() && r.ids == solo(prompt, 6U),
                      "replicated ds41 fork_slot peer refusal: cold-prefill fallback matches exact solo IDs");
                if (r.id == 31U) check(r.restored == 0U, "replicated ds41 fork_slot peer refusal: sibling reports 0 restored");
            }
        } catch (...) {
            pair.close();
            (void)replica.get();
            throw;
        }
    }
}

// DS41-3: Ds41LaneDraft::Slot must not bind a static uncalibrated row prior (draft_ms = 0, priced_binding_ = false),
// and LaneSpeculator::Chain must forward price_verify() so ParallelBlockDrafter prices drafts against the live Arbiter.
void test_ds41_lane_draft_live_price_verify() {
    struct ConfigurableDraftOps : DraftOps {
        explicit ConfigurableDraftOps(float conf) : DraftOps(1U, 0U, 1U), confidence_logit(conf) {}
        float confidence_logit;
        dsp::Draft draft(std::uint32_t slot, std::uint32_t anchor, std::uint64_t position, std::uint32_t room) {
            auto d = DraftOps::draft(slot, anchor, position, room);
            d.confidence.fill(confidence_logit);
            return d;
        }
    };

    const auto prompt = prompt_of(8U, 5U);
    // 1. Flat verify curve + high confidence: LaneSpeculator runs dspark through LaneSpeculator::Chain and emits drafts.
    {
        ConfigurableDraftOps ops(4.0F);
        auto cfg = draft_config(1U);
        cfg.slots = 1U;
        cfg.context_draft = true;
        auto backend = ds::make_ds41_cohort(ops, cfg);
        auto scheduling = ds::ds41_cohort_scheduling(cfg);
        scheduling.prior = {.fixed_ms = 10.0, .row_ms = 0.5, .lane_ms = 0.0};  // flat live verify curve (10.5, 11.0, ...)
        backend->bind_lanes(std::make_unique<ds::Ds41LaneDraft>(*backend, scheduling));
        backend->prefill(0U, prompt, true);
        const auto first = backend->prefill_top(0U);
        std::vector<std::uint32_t> stream(prompt.begin(), prompt.end());
        stream.push_back(first);

        sv::LaneSpeculator spec(*backend, 0U, scheduling.lane_speculation, dsp::block_size + 1U);
        spec.start(first, stream);
        check(spec.chained(), "LaneSpeculator attaches Ds41LaneDraft arms");
        std::vector<std::uint32_t> emitted;
        const auto record = spec.step(emitted, {.remaining = 32U, .max_rows = dsp::block_size + 1U, .context = prompt.size()});
        check(record.source == strix::spec::Source::model && record.proposed > 0U && !emitted.empty(),
              "LaneSpeculator keeps high-confidence DSpark drafts under flat verify curve");
    }

    // 2. Steep verify curve + low confidence: LaneSpeculator::Chain must forward price_verify() to ParallelBlockDrafter
    // so the live Arbiter verify curve trims unprofitable low-confidence drafts down to 0.
    {
        ConfigurableDraftOps ops(-3.0F);
        auto cfg = draft_config(1U);
        cfg.slots = 1U;
        cfg.context_draft = true;
        auto backend = ds::make_ds41_cohort(ops, cfg);
        auto scheduling = ds::ds41_cohort_scheduling(cfg);
        scheduling.prior = {.fixed_ms = 10.0, .row_ms = 2.0, .lane_ms = 0.0};  // verify curve (12, 14, ...) so BlockDrafter drafts, then price_verify trims low-confidence drafts
        backend->bind_lanes(std::make_unique<ds::Ds41LaneDraft>(*backend, scheduling));
        backend->prefill(0U, prompt, true);
        const auto first = backend->prefill_top(0U);
        std::vector<std::uint32_t> stream(prompt.begin(), prompt.end());
        stream.push_back(first);

        sv::LaneSpeculator spec(*backend, 0U, scheduling.lane_speculation, dsp::block_size + 1U);
        spec.start(first, stream);
        std::vector<std::uint32_t> emitted;
        const auto record = spec.step(emitted, {.remaining = 32U, .max_rows = dsp::block_size + 1U, .context = prompt.size()});
        check(ops.draft_calls == 1U && record.proposed == 0U && !emitted.empty(),
              "LaneSpeculator::Chain forwards price_verify() so ParallelBlockDrafter trims low-confidence drafts");
    }
}

}  // namespace

int main() {
    test_rectangular_verify_draft_gate();
    test_ds41_lane_draft_live_price_verify();
    test_ragged_binding();
    test_ragged_verify();
    test_dynamic_slot_draft_gate();
    test_source_aware_draft_gate();
    test_ds41_lookup_limits_and_batched_proposals();
    test_grouped_draft_preparation();
    test_owner_local_drafter();
    test_sample_batch();
    test_stream_overlap_scope();
    test_decode_overlap(1U, 0U);
    test_decode_overlap(8U, 0U);
    test_decode_overlap(8U, 7U);
    test_concurrent(0);
    test_wide_cohort();
    for (const auto slots : {4U, 8U, 12U}) test_pool_binding(slots);  // slots <, ==, > the step's row limit
    test_group();
    test_opt_in_prefill_burst();
    test_stepped_joiner(true);
    test_stepped_joiner(false);
    test_long_burst_admission();
    test_burst_prefix_pieces();
    test_burst_prefix_beyond_first_piece();
    test_concurrent(7);
    test_home();
    test_burst_prefix(true);
    test_burst_prefix(false);
    test_group_preserves_prefix_checkpoint();
    test_capture_position();
    test_ds41_fork_slot();
    test_prefix_producers();
    test_live_decode_route();
    test_speculative_prefix_producer();
    test_dspark_binding();
    test_served_width_policy();
    test_mixed_sampling();
    test_sampled_window_offsets();
    test_target_rows();
    test_cohort_ownership();
    test_served_transforms();
    test_seeded_pair_routes();
    test_dspark_pair(1U, 2U, false);
    test_dspark_pair(1U, 2U, true, true);
    test_dspark_pair(2U, 2U, true, true);
    for (const auto requests : {1U, 2U, 4U, 8U, 16U}) {
        test_dspark_pair(requests, 2U);
        test_dspark_pair(requests, 1U);
        test_dspark_pair(requests, 0U);
    }
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "deepseek41 cohort tests: PASS\n";
    return 0;
}
