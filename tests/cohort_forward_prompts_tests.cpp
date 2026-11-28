// Host-only tests for prompt rows inside the decode forward (CohortBackend::forward_prompt_rows / verify_with_prompts,
// CohortConfig::forward_prompts) of the shared multi-request decoder. Invariants: every request's ids equal its solo
// run with the hook on or off, in both first-id forms (the last prompt token as the first decode row, or the prefill's
// last row: prefill_emits_first); every forward stays within rows_per_forward and the backend's prompt limits; while a
// lane decodes, a short prompt takes no pass of its own (its rows ride in decode forwards, after every decoding lane's
// certain row); a prompt above the limit keeps the prompt passes for all its rows; a riding prompt rides to its end.
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/session/kv_block_pool.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <vector>

using namespace strix::serve;

namespace {

int failures = 0;
void check(bool value, const std::string& label) {
    if (!value) {
        ++failures;
        std::cerr << "FAIL: " << label << '\n';
    }
}

constexpr std::uint32_t kVocab = 31;

std::uint32_t next_id(const std::vector<std::uint32_t>& ctx) {
    const std::uint32_t a = ctx.empty() ? 0U : ctx.back();
    const std::uint32_t parity = static_cast<std::uint32_t>(ctx.size() % 2U);  // position enters: a wrong append shows
    return (a * 7U + 5U + parity * (a % 3U)) % kVocab;
}

std::vector<std::uint32_t> solo(const CohortRequest& r) {
    std::vector<std::uint32_t> ctx = r.prompt, out;
    while (out.size() < r.max_tokens) {
        const std::uint32_t t = next_id(ctx);
        out.push_back(t);
        ctx.push_back(t);
    }
    return out;
}

class MixBackend final : public CohortBackend {
public:
    MixBackend(std::uint32_t lanes, std::uint32_t rows, ForwardPromptRows limits, bool whole)
        : lanes_(lanes), rows_(rows), limits_(limits), whole_(whole), ctx_(lanes), logits_(kVocab) {}
    std::uint32_t lanes() const override { return lanes_; }
    std::uint32_t rows_per_forward() const override { return rows_; }
    std::uint32_t max_positions() const override { return 4096; }
    bool prefill_emits_first() const override { return whole_; }
    ForwardPromptRows forward_prompt_rows() const override { return limits_; }
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        check(window_.empty(), "prefill with an open window");
        append(lane, tokens, first);
        ++prompt_passes;
        prompt_pass_rows += tokens.size();
    }
    std::uint32_t prefill_top(std::uint32_t lane) override { return next_id(ctx_.at(lane)); }
    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        check(window_.empty(), "verify with an open window");
        run_groups(groups, tokens, top);
        check(tokens.size() <= rows_, "verify within rows_per_forward");
        ++forwards;
    }
    void verify_with_prompts(std::span<const CohortPrompt> prompts, std::span<const CohortGroup> groups,
                             std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top) override {
        check(window_.empty(), "mixed forward with an open window");
        check(!prompts.empty(), "a mixed forward carries prompt rows");
        std::size_t prompt = 0;
        for (const auto& m : prompts) {
            check(m.tokens.size() >= 1U && m.tokens.size() <= limits_.piece(m.first), "a piece within the lane limit");
            check(std::none_of(groups.begin(), groups.end(), [&](const CohortGroup& g) { return g.lane == m.lane; }),
                  "a prompt lane is not a verify group");
            append(m.lane, m.tokens, m.first);
            prompt += m.tokens.size();
            riding_rows += m.tokens.size();
        }
        check(prompt <= limits_.rows, "prompt rows within the forward limit");
        check(prompt + tokens.size() <= rows_, "mixed forward within rows_per_forward");
        // the decoder fills the forward's rows decode first: each decoding lane's certain row is in, whatever rides
        check(groups.size() + prompt <= rows_, "certain rows before prompt rows");
        run_groups(groups, tokens, top);
        ++forwards;
        ++mixed_forwards;
        mixed_with_groups += groups.empty() ? 0U : 1U;
    }
    bool supports_final_logits() const override { return true; }
    std::span<const float> read_final_logits(std::uint32_t lane) override {
        std::fill(logits_.begin(), logits_.end(), 0.0F);
        const auto it = final_.find(lane);
        logits_.at(it != final_.end() ? it->second : next_id(ctx_.at(lane))) = 1.0F;
        return logits_;
    }
    void commit(std::span<const std::uint32_t> accept) override {
        check(accept.size() == window_.size(), "one keep count per group");
        for (std::size_t g = 0; g < window_.size() && g < accept.size(); ++g) {
            auto& c = ctx_.at(window_[g].first);
            c.insert(c.end(), window_[g].second.begin(), window_[g].second.begin() + accept[g]);
        }
        window_.clear();
        final_.clear();
    }
    void release(std::uint32_t lane) override { ctx_.at(lane).clear(); }

    std::uint64_t forwards = 0, mixed_forwards = 0, mixed_with_groups = 0, prompt_passes = 0, prompt_pass_rows = 0,
                  riding_rows = 0;

private:
    void append(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) {
        if (first) ctx_.at(lane).clear();
        ctx_.at(lane).insert(ctx_[lane].end(), tokens.begin(), tokens.end());
    }
    void run_groups(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                    std::span<std::uint32_t> top) {
        std::size_t base = 0;
        for (const auto& g : groups) {
            std::vector<std::uint32_t> c = ctx_.at(g.lane);
            for (std::uint32_t i = 0; i < g.rows; ++i) {
                c.push_back(tokens[base + i]);
                top[base + i] = next_id(c);
            }
            window_.push_back({g.lane, std::vector<std::uint32_t>(tokens.begin() + static_cast<std::ptrdiff_t>(base),
                                                                  tokens.begin() + static_cast<std::ptrdiff_t>(base + g.rows))});
            final_[g.lane] = top[base + g.rows - 1U];
            base += g.rows;
        }
        check(base == tokens.size(), "verify tokens match the groups");
    }
    std::uint32_t lanes_, rows_;
    ForwardPromptRows limits_;
    bool whole_;
    std::vector<std::vector<std::uint32_t>> ctx_;
    std::vector<std::pair<std::uint32_t, std::vector<std::uint32_t>>> window_;
    std::map<std::uint32_t, std::uint32_t> final_;
    std::vector<float> logits_;
};

CohortRequest request(std::uint64_t id, std::uint32_t len, std::uint32_t max_tokens, std::uint32_t seed) {
    CohortRequest r;
    r.id = id;
    for (std::uint32_t k = 0; k < len; ++k) r.prompt.push_back((seed * 11U + k * 7U) % kVocab);
    r.max_tokens = max_tokens;
    return r;
}

// limits: 4 prompt rows per forward, 3 per lane, a prompt's first piece 1 row, prompts of at most 16 rows ride
constexpr ForwardPromptRows kLimits{4U, 3U, 1U, 16U};

// One decoding request first, then three arrivals while it decodes: two short prompts (ride) and a long one (passes).
void scenario(bool whole, bool on, bool draft, const std::string& name) {
    MixBackend be(4, 8, kLimits, whole);
    CohortConfig cfg;
    cfg.context_draft = draft;
    cfg.forward_prompts = on;
    cfg.prompt_slice = 8;
    cfg.prior = {10.0, 0.1, 0.1, 0.0};
    CohortDecoder dec(be, cfg);
    const CohortRequest a = request(1, 5, 40, 1), b = request(2, 12, 12, 2), c = request(3, 40, 10, 3),
                        d = request(4, 7, 9, 4);
    dec.submit(a);
    for (int i = 0; i < 3; ++i) dec.step();  // a decodes
    const auto passes_before = be.prompt_pass_rows;
    dec.submit(b);
    dec.submit(c);
    dec.submit(d);
    dec.run();
    std::map<std::uint64_t, CohortResult> res;
    for (auto& r : dec.take_finished()) res[r.id] = std::move(r);
    for (const auto* q : {&a, &b, &c, &d})
        check(res[q->id].error.empty() && res[q->id].ids == solo(*q), name + ": ids == solo for " + std::to_string(q->id));
    const std::uint64_t tail = whole ? 0U : 1U;  // the last prompt token is the first decode row unless whole
    if (on) {
        check(be.mixed_forwards > 0 && be.mixed_with_groups > 0, name + ": prompt rows rode in decode forwards");
        check(be.riding_rows == (b.prompt.size() - tail) + (d.prompt.size() - tail), name + ": the short prompts rode whole");
        check(be.prompt_pass_rows - passes_before == c.prompt.size() - tail, name + ": the long prompt kept its passes");
        check(dec.forward_prompt_rows() == be.riding_rows && dec.forward_prompt_passes() == be.mixed_forwards,
              name + ": decoder counters");
    } else {
        check(be.mixed_forwards == 0 && dec.forward_prompt_rows() == 0, name + ": off switch: no mixed forward");
        check(be.prompt_pass_rows - passes_before == (b.prompt.size() + c.prompt.size() + d.prompt.size()) - 3U * tail,
              name + ": off switch: every prompt in passes");
    }
}

// No decoding lane: a fresh prompt never rides (prompt passes as today); the hook changes nothing for a lone request.
void lone_request(bool whole) {
    MixBackend be(2, 8, kLimits, whole);
    CohortConfig cfg;
    cfg.prompt_slice = 8;
    CohortDecoder dec(be, cfg);
    const CohortRequest a = request(7, 6, 12, 5);
    dec.submit(a);
    dec.run();
    auto res = dec.take_finished();
    check(res.size() == 1U && res[0].ids == solo(a), std::string("lone request ids == solo") + (whole ? " (whole)" : ""));
    check(be.mixed_forwards == 0, "lone request: no mixed forward");
}

// A full forward: 7 decoding lanes on 8 rows leave one row: a riding prompt advances one row per forward, drafts get none.
void tight_forward() {
    MixBackend be(8, 8, kLimits, false);
    CohortConfig cfg;
    cfg.prompt_slice = 8;
    cfg.prior = {10.0, 0.1, 0.1, 0.0};
    CohortDecoder dec(be, cfg);
    std::vector<CohortRequest> reqs;
    for (std::uint32_t i = 0; i < 7; ++i) reqs.push_back(request(20 + i, 3, 30, 10 + i));
    for (const auto& r : reqs) dec.submit(r);
    for (int i = 0; i < 4; ++i) dec.step();
    const CohortRequest late = request(40, 9, 6, 30);
    reqs.push_back(late);
    dec.submit(late);
    dec.run();
    std::map<std::uint64_t, CohortResult> res;
    for (auto& r : dec.take_finished()) res[r.id] = std::move(r);
    for (const auto& q : reqs) check(res[q.id].error.empty() && res[q.id].ids == solo(q), "tight forward ids == solo " + std::to_string(q.id));
    check(be.riding_rows >= late.prompt.size() - 1U, "tight forward: the late prompt rode");
}

struct PackedFixture {
    std::vector<std::uint32_t> reset, released, keep, tokens;
    std::vector<strix::session::SlotRows> groups;
    std::uint32_t expected_slots = 0, eager = 0;

    std::uint32_t vocab() const { return 1; }
    void configure_slots(std::uint32_t n) { expected_slots = n; }
    void reset_slot(std::uint32_t slot) { reset.push_back(slot); }
    void release_slot(std::uint32_t slot) { released.push_back(slot); }

    void forward_slots(std::span<const strix::session::SlotRows> g, std::span<const std::uint32_t> ids,
                       std::uint32_t n, std::span<std::uint32_t> top) {
        groups.assign(g.begin(), g.end());
        tokens.assign(ids.begin(), ids.end());
        eager = n;
        std::ranges::copy(ids, top.begin());
    }
    void commit_slots(std::span<const std::uint32_t> count) { keep.assign(count.begin(), count.end()); }
    void read_slot_logits(std::uint32_t row, std::span<float> logits) const {
        logits.front() = static_cast<float>(tokens.at(row));
    }
};

void packed_binding() {
    PackedFixture fixture;
    PackedSlotCohort backend(fixture, 3, 8, 16);
    const std::array<std::uint32_t, 2> prompt{6, 7};
    const std::array<CohortPrompt, 1> prompts{{{1, prompt, true}}};
    const std::array<CohortGroup, 2> groups{{{2, 2, true}, {0, 1, false}}};
    const std::array<std::uint32_t, 3> decode{8, 9, 10};
    std::array<std::uint32_t, 3> top{};
    backend.verify_with_prompts(prompts, groups, decode, top);
    check(fixture.expected_slots == 3 && fixture.eager == 1 && fixture.reset == std::vector<std::uint32_t>{1},
          "the packed binding resets only the first prompt lane and marks it eager");
    check(fixture.groups.size() == 3 && fixture.groups[0].slot == 1 && fixture.groups[1].slot == 2 &&
          fixture.groups[2].slot == 0 && fixture.tokens == std::vector<std::uint32_t>{6, 7, 8, 9, 10},
          "prompt groups, then decode groups occupy one packed forward");
    check(top == decode && backend.prefill_top(1) == 7 && backend.read_final_logits(1).front() == 7.0F
          && backend.read_row_logits(2, 0).front() == 8.0F && backend.read_final_logits(2).front() == 9.0F
          && backend.read_final_logits(0).front() == 10.0F, "packed scores retain their lane and window row");
    backend.release(1);
    const std::array<std::uint32_t, 2> keep{1, 1};
    backend.commit(keep);
    check(fixture.keep == std::vector<std::uint32_t>{1, 1} && fixture.released == std::vector<std::uint32_t>{1},
          "commit consumes the decode groups only even when a prompt releases");
}

void reuse_kv_block() {
    strix::session::KvBlockPool<int> pool;
    pool.set_capacity(2);
    int allocs = 0;
    const auto allocate = [&] { return ++allocs; };
    const auto a = pool.acquire(allocate);
    const auto b = pool.acquire(allocate);
    check(a != b && pool[a] == 1 && pool[b] == 2, "live KV blocks have distinct physical owners");
    try {
        (void)pool.acquire(allocate);
        check(false, "the KV pool refuses above capacity");
    } catch (const std::runtime_error&) {
    }
    pool.release(a);
    check(pool.acquire(allocate) == a && allocs == 2, "a released block is reused without an allocation");
}


}  // namespace

int main() {
    for (const bool whole : {false, true})
        for (const bool on : {true, false})
            for (const bool draft : {true, false})
                scenario(whole, on, draft, std::string(whole ? "whole" : "decode-row") + (on ? " on" : " off") +
                                               (draft ? " drafts" : " plain"));
    lone_request(false);
    lone_request(true);
    tight_forward();
    packed_binding();
    reuse_kv_block();
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "cohort forward prompts tests: PASS\n";
    return 0;
}
