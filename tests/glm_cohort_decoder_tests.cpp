// GLM served through the shared multi-request decoder (src/glm/serve/glm_cohort_decoder.hpp) on a fake GLM engine:
// - every request's ids equal its run alone (greedy), at 1 / 2 / 4 / 8 requests, with the MTP drafter chain (kmax 3)
//   and without drafts (plain steps), and drafts are verified and accepted on the drafted route;
// - prompts are prefilled in the lead's chunks (calls start at multiples of the chunk, `last` only on the final one);
// - on a two-rank pair (ReplicatedCohort + follow_cohort over an in-memory link) both ranks' engines receive exactly
//   the same calls in the same order and every request's ids still equal its solo run.
#include "glm/serve/glm_cohort_decoder.hpp"
#include "strix/dist/transport.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/replicated_cohort.hpp"
#include "strix/serve/step_planner.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace gs = strix::glm::serve;
namespace sv = strix::serve;

int failures = 0;
void check(bool value, const std::string& label) {
    if (!value) {
        ++failures;
        std::cerr << "FAIL: " << label << '\n';
    }
}

constexpr std::uint32_t kVocab = 97;

// The target: the next id depends only on the slot's own context (batch invariant by construction).
std::uint32_t next_id(const std::vector<std::uint32_t>& ctx) {
    const std::uint32_t a = ctx.empty() ? 0U : ctx.back();
    const auto parity = static_cast<std::uint32_t>(ctx.size() % 2U);
    return (a * 5U + 1U + parity * (a % 2U)) % kVocab;
}
// The drafter: the target's id, wrong on every third context length.
std::uint32_t guess(const std::vector<std::uint32_t>& ctx) {
    const std::uint32_t t = next_id(ctx);
    return ctx.size() % 3U == 0U ? (t + 1U) % kVocab : t;
}

// Fake engine with the EngineOps surface the adapter uses; logs every call (the pair test compares both ranks).
struct FakeGlm {
    explicit FakeGlm(std::uint32_t slots, std::uint32_t chunk) : ctx(slots), spec(slots), chunk_rows(chunk) {}
    std::vector<std::vector<std::uint32_t>> ctx;  // per slot: committed tokens (prompt, then kept rows)
    std::vector<gs::SlotSpec> spec;
    std::uint32_t chunk_rows;
    std::vector<gs::WireRow> staged;
    std::vector<std::string> log;
    unsigned draft_batches = 0;
    std::uint64_t accepted_drafts = 0, prefill_calls = 0, last_flags = 0, step_calls = 0, verify_calls = 0;
    bool chunk_ok = true;

    void note(const std::string& s) { log.push_back(s); }
    void reset(std::uint32_t slot) {
        note("reset " + std::to_string(slot));
        ctx.at(slot).clear();
        spec.at(slot) = {};
    }
    std::uint32_t append_prompt(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0) {
        if (pos0 != ctx.at(slot).size()) throw std::logic_error("prefill at a wrong position");
        if (chunk_rows != 0U && (pos0 % chunk_rows != 0U || tokens.size() > chunk_rows)) chunk_ok = false;
        ++prefill_calls;
        ctx[slot].insert(ctx[slot].end(), tokens.begin(), tokens.end());
        return next_id(ctx[slot]);
    }
    std::uint32_t prefill(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0) {
        note("prefill " + std::to_string(slot) + " " + std::to_string(pos0) + " " + std::to_string(tokens.size()));
        spec.at(slot) = {};
        return append_prompt(slot, tokens, pos0);
    }
    std::uint32_t prefill_mtp(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0, bool last) {
        note("prefill_mtp " + std::to_string(slot) + " " + std::to_string(pos0) + " " + std::to_string(tokens.size()) +
             (last ? " last" : ""));
        spec.at(slot) = {};
        const std::uint32_t y0 = append_prompt(slot, tokens, pos0);
        if (last) {
            ++last_flags;
            seed(slot, y0);
        }
        return y0;
    }
    void seed(std::uint32_t slot, std::uint32_t pending) {
        auto& st = spec[slot];
        st = {};
        st.seeded = true;
        st.p = ctx[slot].size();
        auto c = ctx[slot];
        c.push_back(pending);
        st.drafts.push_back(guess(c));
        st.conf.push_back(0.7F);
    }
    std::vector<std::uint32_t> step(std::span<const gs::WireRow> rows) {
        ++step_calls;
        std::string s = "step";
        std::vector<std::uint32_t> out;
        for (std::size_t r = 0; r < rows.size(); ++r) {
            if (r != 0U && rows[r].slot <= rows[r - 1U].slot) throw std::logic_error("step rows not in slot order");
            auto& c = ctx.at(rows[r].slot);
            if (rows[r].pos != c.size()) throw std::logic_error("step row at a wrong position");
            c.push_back(rows[r].token);
            out.push_back(next_id(c));
            spec[rows[r].slot] = {};
            s += " " + std::to_string(rows[r].slot) + ":" + std::to_string(rows[r].token);
        }
        note(s);
        return out;
    }
    [[nodiscard]] const gs::SlotSpec& spec_state(std::uint32_t slot) const { return spec.at(slot); }
    std::uint32_t spec_draft(std::uint32_t slot) {
        note("spec_draft " + std::to_string(slot));
        auto& st = spec.at(slot);
        if (!st.seeded || st.disabled || st.drafts.empty()) throw std::logic_error("spec_draft: no chain");
        // the chain's context: committed rows, the pending token (the one before the first draft), the drafts so far
        auto c = ctx[slot];
        c.push_back(pending_.at(slot));
        c.insert(c.end(), st.drafts.begin(), st.drafts.end());
        st.drafts.push_back(guess(c));
        st.conf.push_back(0.6F);
        return st.drafts.back();
    }
    void spec_draft_batch(std::span<const std::uint32_t> slots) {
        if (slots.size() < 2 || !std::ranges::is_sorted(slots) || std::ranges::adjacent_find(slots) != slots.end())
            throw std::logic_error("draft batch must contain distinct slots in ascending order");
        ++draft_batches;
        note("draft batch " + std::to_string(slots.size()));
        for (const auto slot : slots) (void)spec_draft(slot);
    }
    gs::SpecStageOut spec_stage(std::span<const gs::WireRow> rows) {
        ++verify_calls;
        std::string s = "verify";
        gs::SpecStageOut out;
        for (std::size_t r = 0; r < rows.size(); ++r) {
            if (r != 0U && rows[r].slot < rows[r - 1U].slot) throw std::logic_error("verify windows not in slot order");
            const bool head = r == 0U || rows[r].slot != rows[r - 1U].slot;
            auto c = ctx.at(rows[r].slot);
            if (head && rows[r].pos != c.size()) throw std::logic_error("verify window at a wrong position");
            if (!head && rows[r].pos != rows[r - 1U].pos + 1U) throw std::logic_error("verify rows not consecutive");
            // the window's rows up to this one
            std::size_t h = r;
            while (h != 0U && rows[h - 1U].slot == rows[r].slot) --h;
            for (std::size_t k = h; k <= r; ++k) c.push_back(rows[k].token);
            out.id.push_back(next_id(c));
            out.flag.push_back(0U);
            s += " " + std::to_string(rows[r].slot) + ":" + std::to_string(rows[r].token);
        }
        staged.assign(rows.begin(), rows.end());
        note(s);
        return out;
    }
    void spec_keep(std::uint32_t slot, std::uint32_t row0, std::uint64_t p, std::uint32_t kept,
                   std::span<const std::uint32_t> cu) {
        note("keep " + std::to_string(slot) + " " + std::to_string(row0) + " " + std::to_string(kept) + " " +
             std::to_string(cu.size()));
        auto& c = ctx.at(slot);
        if (p != c.size() || row0 + kept > staged.size() || staged[row0].slot != slot)
            throw std::logic_error("keep of a wrong window");
        for (std::uint32_t j = 0; j < kept; ++j) c.push_back(staged[row0 + j].token);
        accepted_drafts += kept - 1U;
        spec[slot] = {};
        if (cu.empty()) return;
        if (cu.size() != kept) throw std::logic_error("catch-up pairs != kept rows");
        pending_.at(slot) = cu.back();
        seed(slot, cu.back());
    }
    unsigned keep_batches = 0;
    void spec_keep_batch(std::span<const gs::SpecKeep> keeps) {
        unsigned rows = 0;
        for (std::size_t i = 0; i < keeps.size(); ++i) {
            const auto& k = keeps[i];
            if (i != 0 && k.slot <= keeps[i - 1].slot) throw std::logic_error("catch-up batch not in slot order");
            rows += k.keep;
            spec_keep(k.slot, k.row0, k.pos, k.keep, k.catch_up);
        }
        if (rows > gs::kMaxRows) throw std::logic_error("catch-up batch exceeds the verify budget");
        if (keeps.size() > 1) ++keep_batches;
    }
    std::vector<std::uint32_t> pending_ = std::vector<std::uint32_t>(8, 0U);
};

// prefill_mtp's seed records the pending token for spec_draft's context
struct Engine : FakeGlm {
    using FakeGlm::FakeGlm;
    std::uint32_t prefill_mtp(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0, bool last) {
        const std::uint32_t y0 = FakeGlm::prefill_mtp(slot, tokens, pos0, last);
        if (last) pending_.at(slot) = y0;
        return y0;
    }
};

// The grouped prompt pass (EngineOps::prefill_mtp_group): one call for several whole prompts; each member's state and
// seed are those of its prefill_mtp(slot, prompt, 0, last) (the engine contract), so ids must still equal solo runs.
struct GroupEngine : Engine {
    using Engine::Engine;
    std::uint64_t group_calls = 0, grouped_members = 0, group_rows = 0, max_rows = 64;
    bool supported = true, member_ok = true;
    [[nodiscard]] bool prefill_group_supported() const { return supported; }
    [[nodiscard]] std::uint64_t prefill_group_rows() const { return max_rows; }
    void prefill_mtp_group(std::span<const std::uint32_t> slots, std::span<const std::span<const std::uint32_t>> prompts,
                           std::span<std::uint32_t> firsts) {
        std::string s = "group";
        std::uint64_t rows = 0;
        for (std::size_t i = 0; i < slots.size(); ++i) {
            s += " " + std::to_string(slots[i]) + ":" + std::to_string(prompts[i].size());
            if (!ctx.at(slots[i]).empty() || (chunk_rows != 0U && prompts[i].size() > chunk_rows)) member_ok = false;
            rows += prompts[i].size();
        }
        note(s);
        if (rows > max_rows) member_ok = false;
        ++group_calls;
        grouped_members += slots.size();
        group_rows += rows;
        for (std::size_t i = 0; i < slots.size(); ++i) firsts[i] = Engine::prefill_mtp(slots[i], prompts[i], 0U, true);
    }
};

std::vector<std::uint32_t> solo(const sv::CohortRequest& r) {
    std::vector<std::uint32_t> c = r.prompt, out;
    while (out.size() < r.max_tokens) {
        const std::uint32_t t = next_id(c);
        out.push_back(t);
        c.push_back(t);
        if (std::ranges::find(r.stop, t) != r.stop.end()) break;
    }
    return out;
}

std::vector<sv::CohortRequest> requests(std::uint32_t count) {
    std::vector<sv::CohortRequest> out;
    for (std::uint32_t i = 0; i < count; ++i) {
        sv::CohortRequest r;
        r.id = 100U + i;
        const std::uint32_t len = 3U + (i * 7U) % 19U;
        for (std::uint32_t k = 0; k < len; ++k) r.prompt.push_back((i * 13U + k * 5U) % kVocab);
        r.max_tokens = 24U + (i * 17U) % 40U;
        if (i % 3U == 2U) r.stop = {(i * 7U) % kVocab};
        r.retain = false;
        out.push_back(r);
    }
    return out;
}

void check_results(const std::vector<sv::CohortResult>& res, const std::vector<sv::CohortRequest>& reqs,
                   const std::string& name) {
    check(res.size() == reqs.size(), name + ": every request finished");
    for (const auto& r : res) {
        const auto it = std::ranges::find_if(reqs, [&](const sv::CohortRequest& q) { return q.id == r.id; });
        check(it != reqs.end() && r.error.empty(), name + ": request " + std::to_string(r.id) + " ran (" + r.error + ")");
        if (it != reqs.end()) check(r.ids == solo(*it), name + ": request " + std::to_string(r.id) + " ids == solo");
    }
}

gs::CohortDecoderConfig config(std::uint32_t kmax, std::uint32_t chunk, bool eager = true) {
    gs::CohortDecoderConfig c;
    c.eager_drafts = eager;
    c.slots = 8;
    c.capacity = 4096;
    c.mtp = kmax != 0U;
    c.kmax = kmax;
    c.prefill_chunk = chunk;
    return c;
}

void run_single(std::uint32_t n, std::uint32_t kmax, std::uint32_t chunk, bool eager = true) {
    const std::string name = "single n=" + std::to_string(n) + " kmax=" + std::to_string(kmax) + " chunk=" +
                             std::to_string(chunk) + (eager ? " eager" : " lazy");
    std::cerr << name << '\n';
    Engine eng(8, chunk);
    const auto cc = config(kmax, chunk, eager);
    auto backend = gs::make_glm_cohort(eng, cc);
    sv::CohortDecoder dec(*backend, gs::glm_cohort_scheduling(cc));
    const auto reqs = requests(n);
    for (const auto& r : reqs) dec.submit(r);
    dec.run();
    check_results(dec.take_finished(), reqs, name);
    check(eng.chunk_ok, name + ": prefill calls start at multiples of the chunk and read at most one chunk");
    if (kmax != 0U) {
        check(eng.last_flags == n, name + ": one `last` prefill call per prompt");
        check(eng.verify_calls != 0U, name + ": the drafted route verifies windows");
        if (n <= 2U) check(eng.accepted_drafts != 0U, name + ": drafts are accepted");
    } else {
        check(eng.verify_calls == 0U && eng.step_calls != 0U, name + ": no drafter: plain steps only");
    }
}

// In-memory two-rank transport: whole messages, in order, per direction.
struct Wire {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::vector<std::byte>> q[2];
    bool aborted = false;
};

class QueueTransport final : public strix::dist::Transport {
public:
    QueueTransport(std::shared_ptr<Wire> wire, int rank) : wire_(std::move(wire)), rank_(rank) {}
    void send(std::span<const std::byte> message) override {
        std::lock_guard lock(wire_->m);
        if (wire_->aborted) throw std::runtime_error("link aborted");
        wire_->q[1 - rank_].emplace_back(message.begin(), message.end());
        wire_->cv.notify_all();
    }
    void receive(std::span<std::byte> message) override {
        std::unique_lock lock(wire_->m);
        wire_->cv.wait(lock, [&] { return wire_->aborted || !wire_->q[rank_].empty(); });
        if (wire_->q[rank_].empty()) throw std::runtime_error("link aborted");
        auto got = std::move(wire_->q[rank_].front());
        wire_->q[rank_].pop_front();
        if (got.size() != message.size()) throw std::runtime_error("message size mismatch");
        std::memcpy(message.data(), got.data(), got.size());
    }
    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override {
        send(out);
        receive(in);
    }
    [[nodiscard]] std::string name() const override { return "test-queue"; }
    [[nodiscard]] bool supports_peer_abort() const noexcept override { return true; }
    void abort(const std::string&) override {
        std::lock_guard lock(wire_->m);
        wire_->aborted = true;
        wire_->cv.notify_all();
    }

private:
    std::shared_ptr<Wire> wire_;
    int rank_;
};

// Returns the messages rank 1 handled. local = the served options (commit / release ride in the next call's frame).
std::uint64_t run_pair(std::uint32_t n, std::uint32_t kmax, bool local = true, bool eager = true, bool batch = false) {
    const std::string name = "pair n=" + std::to_string(n) + " kmax=" + std::to_string(kmax) + (local ? " local" : " flush") +
                             (eager ? " eager" : " lazy");
    std::cerr << name << '\n';
    auto wire = std::make_shared<Wire>();
    QueueTransport t0(wire, 0), t1(wire, 1);
    Engine e0(8, 4), e1(8, 4);
    auto cc = config(kmax, 4, eager);
    cc.batch_mtp = batch;
    cc.sparse_drafts = batch;
    auto b0 = gs::make_glm_cohort(e0, cc);
    auto b1 = gs::make_glm_cohort(e1, cc);
    sv::ReplicaOptions options;
    options.local_ops = local;
    options.collective_reads = true;
    std::string follower_error;
    std::uint64_t messages = 0;
    std::thread follower([&] {
        try {
            messages = sv::follow_cohort(*b1, t1, options);
        } catch (const std::exception& e) {
            follower_error = e.what();
        }
    });
    std::vector<sv::CohortResult> res;
    const auto reqs = requests(n);
    try {
        sv::ReplicatedCohort rep(*b0, t0, options);
        sv::CohortDecoder dec(rep, gs::glm_cohort_scheduling(cc));
        for (std::size_t i = 0; i < reqs.size() / 2; ++i) dec.submit(reqs[i]);
        for (int s = 0; s < 3; ++s) dec.step();
        for (std::size_t i = reqs.size() / 2; i < reqs.size(); ++i) dec.submit(reqs[i]);
        dec.run();
        res = dec.take_finished();
        rep.close();
    } catch (const std::exception& e) {
        check(false, name + ": rank 0 threw " + e.what());
        t0.abort("rank 0 failed");
    }
    follower.join();
    check(follower_error.empty(), name + ": rank 1 finished cleanly (" + follower_error + ")");
    check_results(res, reqs, name);
    check(e0.log == e1.log, name + ": both ranks' engines made the same calls in the same order (" +
                                std::to_string(e0.log.size()) + " vs " + std::to_string(e1.log.size()) + ")");
    if (kmax != 0U) check(e0.accepted_drafts != 0U, name + ": drafts are accepted on the pair");
    if (batch) check(e0.keep_batches > 0 && e0.keep_batches == e1.keep_batches,
                     name + ": both ranks use the batched keep path");
    return messages;
}

// Grouped prompt admission: requests that are ready together share one prefill_mtp_group call (STRIX_SERVE_PREFILL_GROUP
// auto); ids equal solo runs; every member is a whole prompt of at most one chunk; explicit off = no group call;
// an engine without the grouped MTP bootstrap reports one member (no grouping).
void run_group(std::uint32_t n, std::uint32_t chunk, bool on, bool supported = true) {
    const std::string name = "group n=" + std::to_string(n) + " chunk=" + std::to_string(chunk) + (on ? " on" : " off") +
                             (supported ? "" : " unsupported");
    std::cerr << name << '\n';
    GroupEngine eng(8, chunk);
    eng.supported = supported;
    const auto cc = config(3U, chunk);
    auto backend = gs::make_glm_cohort(eng, cc);
    auto sched = gs::glm_cohort_scheduling(cc);
    check(sched.prompt_group.groups(), name + ": grouping is on by default for eligible GLM prefill");
    check(sched.prompt_group.short_rows == gs::kGroupShortRows, name + ": the GLM short-prompt limit");
    if (!on) sched.prompt_group.mode = sv::PrefillGroupPolicy::Mode::off;
    sv::CohortDecoder dec(*backend, std::move(sched));
    const auto reqs = requests(n);
    for (const auto& r : reqs) dec.submit(r);
    dec.run();
    check_results(dec.take_finished(), reqs, name);
    check(eng.chunk_ok, name + ": solo prefill calls start at multiples of the chunk");
    check(eng.member_ok, name + ": a group member is a fresh whole prompt of one chunk within the pass rows");
    check(eng.last_flags == n, name + ": one seeded bootstrap per prompt");
    const bool expect = on && supported && n >= 2U;
    if (expect) check(eng.group_calls != 0U && eng.grouped_members >= 2U * eng.group_calls, name + ": prompts ran grouped");
    else check(eng.group_calls == 0U, name + ": no group call");
    std::cerr << "  group calls " << eng.group_calls << ", members " << eng.grouped_members << ", prefill calls "
              << eng.prefill_calls << std::endl;
}

// The grouped pass on the pair: rank 1 replays the same group call (ReplicatedCohort / follow_cohort).
void run_group_pair(std::uint32_t n, bool packed_mtp = false) {
    const std::string name = "group pair n=" + std::to_string(n) + (packed_mtp ? " packed MTP" : "");
    std::cerr << name << '\n';
    auto wire = std::make_shared<Wire>();
    QueueTransport t0(wire, 0), t1(wire, 1);
    GroupEngine e0(8, 16), e1(8, 16);
    auto cc = config(3U, 16U);
    cc.batch_mtp = packed_mtp;
    auto b0 = gs::make_glm_cohort(e0, cc);
    auto b1 = gs::make_glm_cohort(e1, cc);
    sv::ReplicaOptions options;
    options.local_ops = true;
    options.collective_reads = true;
    std::string follower_error;
    std::thread follower([&] {
        try {
            (void)sv::follow_cohort(*b1, t1, options);
        } catch (const std::exception& e) {
            follower_error = e.what();
        }
    });
    std::vector<sv::CohortResult> res;
    const auto reqs = requests(n);
    try {
        sv::ReplicatedCohort rep(*b0, t0, options);
        auto sched = gs::glm_cohort_scheduling(cc);
        sv::CohortDecoder dec(rep, std::move(sched));
        for (const auto& r : reqs) dec.submit(r);
        dec.run();
        res = dec.take_finished();
        rep.close();
    } catch (const std::exception& e) {
        check(false, name + ": rank 0 threw " + e.what());
        t0.abort("rank 0 failed");
    }
    follower.join();
    check(follower_error.empty(), name + ": rank 1 finished cleanly (" + follower_error + ")");
    check_results(res, reqs, name);
    check(e0.group_calls != 0U, name + ": prompts ran grouped on the pair");
    check(e0.log == e1.log, name + ": both ranks made the same calls (group calls included)");
    if (packed_mtp) {
        check(e0.keep_batches > 0, name + ": catch-up used multiple slots");
        if (n == 2U)
            check(e0.draft_batches > 0, name + ": a proposal depth extended both chains in one call");
    }
    else check(e0.draft_batches == 0, name + ": the reference extends chains individually");
}

}  // namespace

// Prompt pacing (glm_cohort_scheduling): the lead's PrefillInterleave base owes ONE decode round per prompt chunk, so
// after a prompt pass of 400 ms and one 80 ms decode round the next waiting prompt runs in the very next step (with
// the decode pass of the decoding lane). The shared default share 1 would still owe 320 ms there (4 more rounds).
void run_pacing() {
    const std::string name = "pacing";
    std::cerr << name << '\n';
    const auto cfg = gs::glm_cohort_scheduling(config(3U, 512U));
    check(cfg.prompt_share == 0.0, name + ": GLM scheduling owes no decode time per prompt ms (one round per chunk)");
    check(cfg.max_draft_by_live == std::vector<std::uint32_t>{3U, 3U, 2U, 1U, 0U, 0U, 0U, 0U},
          name + ": draft depth = the lane's share of the 8-row step's spare rows (kmax 3), none past the G2 rule");
    check(gs::glm_cohort_scheduling(config(1U, 512U)).max_draft_by_live[1] == 1U, name + ": depth never exceeds kmax");
    auto sparse = config(3U, 512U);
    sparse.sparse_drafts = true;
    check(gs::glm_cohort_scheduling(sparse).max_draft_by_live == std::vector<std::uint32_t>{3U, 3U, 2U, 1U, 1U, 1U, 1U, 0U},
          name + ": spare rows can be used at five to seven lanes without dropping anchors");
    const sv::StepLane lanes[2] = {{0U, false, 0U, 0U, 0U, 0U, true}, {1U, true, 33U, 1U, 0U, 0U, true}};
    const auto admits_after_one_round = [&](double share) {
        sv::StepPlanner planner;
        sv::StepLimits limits;
        limits.prompt_share = share;
        (void)planner.plan(lanes, limits);
        planner.account(400.0, 80.0, 0.0, 33U);  // a 33-row prompt pass, then one decode round of the other lane
        const auto plan = planner.plan(lanes, limits);
        const bool decodes = plan.decode_lanes.size() == 1U && plan.decode_lanes[0] == 0U;
        return decodes && plan.prompt.size() == 1U && plan.prompt[0].lane == 1U;
    };
    check(admits_after_one_round(cfg.prompt_share), name + ": the next prompt runs after one decode round");
    check(!admits_after_one_round(1.0), name + ": (contrast) a share of 1 holds it while 320 ms are owed");
}

int main() {
    try {
        run_pacing();
        (void)run_pair(7U, 3U, true, true, true);
        (void)run_pair(7U, 3U, true, false, true);
        for (const std::uint32_t n : {1U, 2U, 4U, 8U}) {
            run_single(n, 3U, 0U);
            run_single(n, 3U, 4U);
            run_single(n, 0U, 4U);
            run_single(n, 3U, 4U, false);
        }
        for (const std::uint32_t n : {1U, 2U, 4U, 8U}) {
            run_group(n, 16U, true);
            run_group(n, 0U, true);
            run_group(n, 16U, false);
            run_group(n, 16U, true, false);
        }
        for (const std::uint32_t n : {2U, 8U}) run_group_pair(n);
        for (const std::uint32_t n : {2U, 4U, 8U, 16U}) run_group_pair(n, true);
        for (const std::uint32_t n : {1U, 4U, 8U}) {
            const auto local = run_pair(n, 3U);
            const auto flush = run_pair(n, 3U, false);
            // the commit's engine work rides in the next call: no commit message per drafted step
            check(local < flush, "pair n=" + std::to_string(n) + ": local commits send fewer messages (" +
                                     std::to_string(local) + " vs " + std::to_string(flush) + ")");
            // eager drafts: the stage call keeps the greedy rows and drafts the next step on both ranks, so a drafted
            // step sends one message (no propose, no empty round); ids equal either way
            const auto lazy = run_pair(n, 3U, true, false);
            check(local < lazy, "pair n=" + std::to_string(n) + ": eager drafts send fewer messages (" +
                                    std::to_string(local) + " vs " + std::to_string(lazy) + ")");
            std::cerr << "  messages: eager " << local << ", lazy " << lazy << ", flush " << flush << std::endl;
            (void)run_pair(n, 0U);
        }
    } catch (const std::exception& e) {
        std::cerr << "FAIL: exception " << e.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "glm cohort decoder tests: PASS\n";
    return 0;
}
