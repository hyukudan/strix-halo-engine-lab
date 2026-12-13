// Shared slot bookkeeping (strix/session/slot_book.hpp) and the packed cohort's per-lane MTP drafts
// (strix/serve/slot_mtp_drafts.hpp through strix/serve/packed_slot_cohort.hpp) over a fake slot engine.
// Invariant: whatever shares a packed forward (prompt pieces of other lanes, staged decode windows, partial accepts),
// each lane's MTP chain sees exactly the lane's committed rows (id, position, trunk hidden, successor) on the lane's
// own slot, so its drafts (alone or in the round) equal those of a lone chain fed the lane's committed sequence.
#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/serve/slot_mtp_drafts.hpp"
#include "strix/serve/job_sampling.hpp"
#include "strix/serve/logit_transform_selection.hpp"
#include "strix/session/slot_book.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#define SB_CHECK(c, ...)                                                                    \
    do {                                                                                    \
        if (!(c)) {                                                                         \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                       \
            std::fprintf(stderr, __VA_ARGS__);                                              \
            std::fprintf(stderr, "\n");                                                     \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

namespace {
namespace se = strix::session;
namespace sv = strix::serve;
namespace sp = strix::spec;

template <class Ex, class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const Ex&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

void slot_book_contract() {
    se::SlotBook book;
    SB_CHECK(throws<std::logic_error>([&] { (void)book.plan({}); }), "plan before configure");
    book.configure(4, 10, 8);
    const se::SlotRows dup[2] = {{1, 2}, {1, 1}};
    SB_CHECK(throws<std::invalid_argument>([&] { (void)book.plan(dup); }), "a slot once per batch");
    const se::SlotRows wide[2] = {{0, 5}, {1, 4}};
    SB_CHECK(throws<std::invalid_argument>([&] { (void)book.plan(wide); }), "rows over the batch");
    const se::SlotRows far[1] = {{7, 1}};
    SB_CHECK(throws<std::out_of_range>([&] { (void)book.plan(far); }), "slot range");
    // a mixed batch: two prompt groups committed at once, two decode groups staged
    const se::SlotRows mixed[4] = {{2, 3}, {3, 1}, {0, 2}, {1, 2}};
    const auto& plan = book.plan(mixed);
    SB_CHECK(plan.size() == 4 && plan[2].row0 == 4 && plan[3].row0 == 6 && book.planned_rows() == 8, "layout");
    book.finish_eager(2);
    SB_CHECK(book.committed(2) == 3 && book.committed(3) == 1 && book.committed(0) == 0, "eager prefix committed");
    SB_CHECK(book.pending().size() == 2 && book.pending()[0].slot == 0, "the rest is the window");
    const std::uint32_t over[2] = {3, 0};
    SB_CHECK(throws<std::invalid_argument>([&] { book.check_accept(over); }), "accept over the window");
    const std::uint32_t keep[2] = {2, 1};
    book.commit(keep);
    SB_CHECK(book.committed(0) == 2 && book.committed(1) == 1 && book.pending().empty(), "commit");
    const se::SlotRows next[2] = {{0, 2}, {2, 2}};
    const auto& p2 = book.plan(next);
    SB_CHECK(p2[0].pos0 == 2 && p2[1].pos0 == 3, "positions follow the committed lengths");
    book.finish(false);
    book.reset(2);
    SB_CHECK(book.pending().empty() && book.committed(2) == 0, "reset drops a window holding the slot");
    const se::SlotRows cap[1] = {{0, 9}};
    SB_CHECK(throws<std::length_error>([&] { (void)book.plan(std::span<const se::SlotRows>(cap), 16); }), "slot capacity");
    std::printf("slot book: layout, eager prefix, window, commit, reset, capacity\n");
}

constexpr unsigned kH = 4;
constexpr std::uint32_t kV = 997;
struct Cfg {
    unsigned hidden = kH;
};
struct FakeRows {
    const std::uint32_t* top = nullptr;
    const float* hidden_post = nullptr;
    const float* hidden_pre = nullptr;
};

// MTP layer of the fake model: a pure function of (slot cache, input id, position, input hidden).
std::uint32_t mtp_top(std::uint32_t slot, std::uint32_t t, std::uint32_t pos, float h) {
    return (t * 31U + pos * 7U + slot * 101U + static_cast<std::uint32_t>(h)) % kV;
}
float mtp_hid(std::uint32_t slot, std::uint32_t t, std::uint32_t pos, float h) {
    return static_cast<float>((static_cast<std::uint32_t>(h) * 3U + t + pos + slot * 11U) % 991U);
}
// The trunk: row hidden and pick of (id, position), whatever shares the forward.
float trunk_hid(std::uint32_t t, std::uint32_t pos) { return static_cast<float>((t * 13U + pos * 5U) % 911U); }
std::uint32_t trunk_pick(std::uint32_t t, std::uint32_t pos) { return (t * 17U + pos * 3U + 1U) % kV; }

// The MTP part of an engine (lone chains and the round).
struct MtpPart {
    using Rows = FakeRows;
    using MtpOut = FakeRows;
    Cfg cfg;
    std::uint32_t selected = 0;
    std::vector<float> out_h;
    std::vector<std::uint32_t> out_top;
    unsigned passes = 0, round_passes = 0;
    std::uint32_t round_rows_max = 16;
    const Cfg& config() const { return cfg; }
    bool has_mtp() const { return true; }
    void select_mtp_slot(std::uint32_t slot) { selected = slot; }
    FakeRows mtp_forward(const std::uint32_t* t, const float* hidden, unsigned rows, unsigned pos0, bool) {
        out_h.assign(rows * kH, 0.0F);
        out_top.assign(rows, 0);
        for (unsigned r = 0; r < rows; ++r) {
            out_top[r] = mtp_top(selected, t[r], pos0 + r, hidden[r * kH]);
            out_h[r * kH] = mtp_hid(selected, t[r], pos0 + r, hidden[r * kH]);
        }
        ++passes;
        return {out_top.data(), out_h.data(), out_h.data()};
    }
    void read_top(const FakeRows& o, unsigned rows, std::uint32_t* host) const { std::memcpy(host, o.top, rows * 4U); }
    struct MtpSlotRow {
        std::uint32_t slot = 0, pos = 0, host_id = 0;
        const std::uint32_t* dev_id = nullptr;
        const float* hidden = nullptr;
        float* hidden_out = nullptr;
        std::uint32_t* top_out = nullptr;
    };
    static constexpr std::uint32_t kMtpRoundFeed = 256;
    std::uint32_t feed[kMtpRoundFeed]{};
    void mtp_slot_rows(const MtpSlotRow* rows, std::uint32_t n, bool) {
        SB_CHECK(n <= round_rows_max, "MTP pass has %u rows, cap %u", n, round_rows_max);
        std::vector<std::uint32_t> top(n);
        std::vector<float> h(n);
        for (std::uint32_t r = 0; r < n; ++r) {
            const std::uint32_t id = rows[r].dev_id ? *rows[r].dev_id : rows[r].host_id;
            top[r] = mtp_top(rows[r].slot, id, rows[r].pos, rows[r].hidden[0]);
            h[r] = mtp_hid(rows[r].slot, id, rows[r].pos, rows[r].hidden[0]);
        }
        for (std::uint32_t r = 0; r < n; ++r) {
            if (rows[r].top_out) *rows[r].top_out = top[r];
            if (rows[r].hidden_out) {
                std::fill(rows[r].hidden_out, rows[r].hidden_out + kH, 0.0F);
                rows[r].hidden_out[0] = h[r];
            }
        }
        ++round_passes;
    }
    std::uint32_t* mtp_round_feed() { return feed; }
    void mtp_round_read(std::uint32_t n, std::uint32_t* host) { std::memcpy(host, feed, n * 4U); }
};

// Packed slot engine (PackedSlotCohort's engine contract) on the shared book.
struct SlotEngine : MtpPart {
    se::SlotBook book;
    std::vector<float> hid;
    std::uint32_t slot_rows_max = 16;
    std::uint32_t widest_verify = 0;
    std::uint32_t vocab() const { return kV; }
    std::uint32_t slot_prompt_rows() const { return 32; }  // a lone prompt window may be wider than a packed forward
    void configure_slots(std::uint32_t n) { book.configure(n, 4096, slot_rows_max); }
    void reset_slot(std::uint32_t s) { book.reset(s); }
    void release_slot(std::uint32_t s) { book.set_committed(s, 0); }
    void forward_slots(std::span<const se::SlotRows> groups, std::span<const std::uint32_t> tokens, std::uint32_t eager,
                       std::span<std::uint32_t> top) {
        const auto limit = eager != groups.size() ? 0U : groups.size() == 1U ? slot_prompt_rows() : 64U;
        const auto& plan = book.plan(groups, limit);
        SB_CHECK(book.planned_rows() == tokens.size() && top.size() == tokens.size(), "forward covers the tokens");
        if (eager == 0U) widest_verify = std::max(widest_verify, book.planned_rows());
        book.discard();
        hid.assign(tokens.size() * kH, 0.0F);
        for (const auto& g : plan)
            for (std::uint32_t r = 0; r < g.rows; ++r) {
                const std::uint32_t row = g.row0 + r;
                hid[row * kH] = trunk_hid(tokens[row], g.pos0 + r);
                top[row] = trunk_pick(tokens[row], g.pos0 + r);
            }
        book.finish_eager(eager);
    }
    void commit_slots(std::span<const std::uint32_t> keep) { book.commit(keep); }
    void read_slot_logits(std::uint32_t, std::span<float> logits) const { std::fill(logits.begin(), logits.end(), 0.0F); }
    FakeRows slot_rows() const { return {nullptr, hid.data(), hid.data()}; }
};
struct Dev {
    template <class E> static float* alloc(E&, std::size_t n) { return new float[n](); }
    template <class E> static void release(E&, float* p) { delete[] p; }
    template <class E> static void copy(E&, float* d, const float* s, std::size_t n) { std::memcpy(d, s, n * sizeof(float)); }
};
static_assert(sp::MtpRoundEngine<SlotEngine>, "round hook");
using Drafts = sv::SlotMtpDrafts<SlotEngine, Dev>;
using Chain = sp::MtpChain<MtpPart, Dev>;
constexpr std::string_view kArms[] = {"mtp", "lookup"};

// A lane's committed sequence as the target saw it; the reference lone chain is fed it on the lane's slot.
struct Lane {
    std::vector<std::uint32_t> ids;  // committed ids
    std::uint32_t pending = 0;       // the next id (not committed)
};
std::vector<std::uint32_t> lone_drafts(std::uint32_t slot, const Lane& lane, std::uint32_t k) {
    MtpPart e;
    e.select_mtp_slot(slot);
    Chain chain(e, false, 16);
    const auto n = static_cast<std::uint32_t>(lane.ids.size());
    std::vector<float> h(std::size_t(n) * kH, 0.0F);
    for (std::uint32_t i = 0; i < n; ++i) h[i * kH] = trunk_hid(lane.ids[i], i);
    FakeRows rows{nullptr, h.data(), h.data()};
    std::vector<std::uint32_t> tokens = lane.ids;
    chain.observe_prefill(rows, n, tokens.data(), lane.pending);
    std::vector<std::uint32_t> out;
    chain.draft({}, k, out);
    return out;
}

void packed_cohort_drafts_equal_lone() {
    SlotEngine engine;
    sv::PackedSlotCohort<SlotEngine, Drafts> cohort(engine, 3, 16, 4096, Drafts::Declared{16, kArms});
    SB_CHECK(cohort.device_drafts(), "drafts on with an MTP engine");
    std::array<Lane, 3> lanes;
    const auto prompt = [](std::uint32_t lane, std::uint32_t n, std::uint32_t from) {
        std::vector<std::uint32_t> t(n);
        for (std::uint32_t i = 0; i < n; ++i) t[i] = 20U + lane * 50U + from + i;
        return t;
    };
    // step 1: lane 0 a whole prompt (5), lane 1 the first piece of its prompt (4)
    auto p0 = prompt(0, 5, 0), p1a = prompt(1, 4, 0);
    {
        const sv::CohortPrompt ps[2] = {{0, p0, true}, {1, p1a, true}};
        cohort.verify_with_prompts(ps, {}, {}, {});
    }
    lanes[0].ids = p0;
    lanes[0].pending = cohort.prefill_top(0);
    lanes[1].ids = p1a;
    // step 2: lane 0 decodes (pending + 2 drafts), lane 1 its last piece (3), lane 2 a whole prompt (2)
    auto p1b = prompt(1, 3, 4), p2 = prompt(2, 2, 0);
    std::vector<std::uint32_t> t0;
    std::vector<double> prob;
    cohort.propose(0, 2, t0, prob);  // the lane's chain waits for its prompt tail's successor: no draft yet
    SB_CHECK(t0.empty(), "no draft before the prompt tail's successor is known");
    {
        const sv::CohortPrompt ps[2] = {{1, p1b, false}, {2, p2, true}};
        const sv::CohortGroup gs[1] = {{0, 3}};
        const std::uint32_t tok[3] = {lanes[0].pending, 900, 901};
        std::uint32_t top[3] = {};
        cohort.verify_with_prompts(ps, gs, tok, top);
        // the target kept its own id then rejected 900: keep 1 row, the next id is top[0]
        const std::uint32_t keep[1] = {1};
        cohort.commit(keep);
        lanes[0].ids.push_back(lanes[0].pending);
        lanes[0].pending = top[0];
    }
    lanes[1].ids.insert(lanes[1].ids.end(), p1b.begin(), p1b.end());
    lanes[1].pending = cohort.prefill_top(1);
    lanes[2].ids = p2;
    lanes[2].pending = cohort.prefill_top(2);
    // step 3: every lane decodes one row: the prompt tails of lanes 1 and 2 get their successors
    {
        const sv::CohortGroup gs[3] = {{2, 1}, {0, 1}, {1, 1}};
        const std::uint32_t tok[3] = {lanes[2].pending, lanes[0].pending, lanes[1].pending};
        std::uint32_t top[3] = {};
        cohort.verify(gs, tok, top);
        const std::uint32_t keep[3] = {1, 1, 1};
        cohort.commit(keep);
        for (std::uint32_t g = 0; g < 3; ++g) {
            auto& lane = lanes[gs[g].lane];
            lane.ids.push_back(lane.pending);
            lane.pending = top[g];
        }
    }
    // the round (one MTP pass per chunk / depth step for every lane) and the lanes' own chains == lone chains
    const sv::CohortProposal asked[3] = {{0, 3}, {1, 2}, {2, 4}};
    const unsigned before = engine.round_passes;
    cohort.propose_round(asked);
    SB_CHECK(engine.round_passes > before, "the round ran");
    for (const auto& p : asked) {
        std::vector<std::uint32_t> got;
        cohort.propose(p.lane, p.room, got, prob);
        const auto ref = lone_drafts(p.lane, lanes[p.lane], p.room);
        SB_CHECK(got == ref && got.size() == p.room, "lane %u: round drafts == lone chain (%zu ids)", p.lane, got.size());
    }
    // a later decode commit keeps two rows; lane 1 then drafts on its own (no round)
    {
        std::vector<std::uint32_t> d1;
        cohort.propose(1, 1, d1, prob);
        const sv::CohortGroup gs[1] = {{1, 2}};
        const std::uint32_t tok[2] = {lanes[1].pending, d1.at(0)};
        std::uint32_t top[2] = {};
        cohort.verify(gs, tok, top);
        const bool hit = top[0] == d1[0];
        const std::uint32_t keep[1] = {hit ? 2U : 1U};
        cohort.commit(keep);
        lanes[1].ids.push_back(tok[0]);
        if (hit) lanes[1].ids.push_back(tok[1]);
        lanes[1].pending = top[keep[0] - 1U];
        std::vector<std::uint32_t> got;
        cohort.propose(1, 3, got, prob);
        SB_CHECK(got == lone_drafts(1, lanes[1], 3), "lane 1 alone after a %u-row commit == lone chain", keep[0]);
    }
    // Two score-reading lanes keep different prefixes. Both successors differ from the raw top,
    // as when a penalty changes a pick or a thinking budget forces a control token.
    {
        const sv::CohortGroup groups[] = {{2, 3}, {0, 2}};
        const std::uint32_t tokens[] = {lanes[2].pending, 14, 15, lanes[0].pending, 16};
        std::uint32_t top[5]{};
        cohort.verify(groups, tokens, top);
        SB_CHECK(cohort.selected_commit_pending(), "scored MTP windows need the selected successors");
        const std::uint32_t keep[] = {2, 1};
        const std::uint32_t terminal[] = {(top[1] + 1U) % kV, (top[3] + 1U) % kV};
        cohort.commit_selected(keep, terminal);
        lanes[2].ids.insert(lanes[2].ids.end(), {tokens[0], tokens[1]});
        lanes[0].ids.push_back(tokens[3]);
        for (std::size_t i = 0; i < 2; ++i) {
            const auto slot = groups[i].lane;
            lanes[slot].pending = terminal[i];
            std::vector<std::uint32_t> got;
            cohort.propose(slot, 3, got, prob);
            SB_CHECK(got == lone_drafts(slot, lanes[slot], 3), "MTP consumed the selected successor on slot %u", slot);
        }
    }
    const auto arms = cohort.lane_chain_arms(2, lanes[2].pending, lanes[2].ids.size());
    SB_CHECK(arms.size() == 2U && arms[0].chain != nullptr && arms[1].chain == nullptr, "declared arms: mtp bound, lookup");
    // the off switch: no device drafts, propose answers nothing
    cohort.drafts().set_drafting(false);
    SB_CHECK(!cohort.device_drafts(), "drafting off");
    std::printf("packed cohort MTP drafts: round and lane drafts == lone chains over mixed forwards\n");
}

// Both real proposal owners see the selected context. On the flat target row the first id
// pays presence once, switches to the runner-up, then leads again after both ids pay presence.
void packed_policy_windows() {
    for (const bool mtp : {false, true}) {
        SlotEngine engine;
        sv::PackedSlotCohort<SlotEngine, Drafts> backend(engine, 2, 16, 4096, Drafts::Declared{16, kArms});
        backend.drafts().set_drafting(mtp);
        sv::CohortConfig config;
        config.burst_admission = true;
        config.round_arms.enabled = false;
        config.learn_cost = false;
        config.accept_prior = 0.25;  // allow a repeated context span to displace the synthetic MTP ids
        config.prior = {1000.0, 0.0, 0.0, 0.0, 0.0, {}};
        sv::CohortDecoder decoder(backend, config);
        for (std::uint32_t id : {7U, 23U}) {
            sv::CohortRequest request;
            request.id = id;
            request.prompt = {id, id, id, id};
            request.max_tokens = 40;
            sv::LogitTransform policy{1.5, 0, 1, {{id, 3.0}, {id + 1U, 2.0}}};
            // Mix greedy and seeded top-1 selections in the same round. Both must see only their own IDs.
            const sv::SamplingParameters sampling{id == 7U ? 0.0 : 0.7, 1.0, 1, 0.0, 181U, true};
            const auto sampler = sv::make_job_sampler(sampling, strix::SampledAcceptance::coupled);
            request.selection = std::make_shared<sv::LogitTransformSelection>(policy, request.prompt, sampler);
            request.selection_reads_logits = true;
            decoder.submit(std::move(request));
        }
        decoder.run();
        const auto results = decoder.take_finished();
        SB_CHECK(results.size() == 2 && (engine.round_passes != 0U) == mtp, "MTP arm did not follow its switch");
        for (const auto& result : results) {
            std::vector<std::uint32_t> expected(40U, static_cast<std::uint32_t>(result.id));
            ++expected[1];
            SB_CHECK(result.error.empty() && result.ids == expected, "interleaved penalties differ from serial");
            SB_CHECK(result.accepted > 0 && result.drafted >= result.accepted, "context span was never committed");
        }
    }
}

void wide_lone_prompt_window() {
    SlotEngine engine;
    sv::PackedSlotCohort<SlotEngine, Drafts> cohort(engine, 2, 16, 4096, Drafts::Declared{16, kArms});
    cohort.set_prompt_passes({engine.slot_prompt_rows(), 1, true});  // lone wide prompt passes, 16-row prompts ride
    std::vector<std::uint32_t> p(20), q(17);
    for (std::uint32_t i = 0; i < 20; ++i) p[i] = 300U + i * 7U;
    for (std::uint32_t i = 0; i < 17; ++i) q[i] = 600U + i;
    {
        const sv::CohortPrompt two[2] = {{0, p, true}, {1, q, true}};
        SB_CHECK(throws<std::invalid_argument>([&] { cohort.verify_with_prompts(two, {}, {}, {}); }),
                 "two wide prompts do not share a packed forward");
    }
    cohort.prefill(0, p, true);  // one 20-row window
    Lane lane;
    lane.ids = p;
    lane.pending = cohort.prefill_top(0);
    SB_CHECK(lane.pending == trunk_pick(p.back(), 19U), "the window's last row is scored");
    const sv::CohortGroup gs[1] = {{0, 1}};
    const std::uint32_t tok[1] = {lane.pending};
    std::uint32_t top[1] = {};
    cohort.verify(gs, tok, top);
    const std::uint32_t keep[1] = {1};
    cohort.commit(keep);
    lane.ids.push_back(lane.pending);
    lane.pending = top[0];
    std::vector<std::uint32_t> got;
    std::vector<double> prob;
    cohort.propose(0, 4, got, prob);
    SB_CHECK(got == lone_drafts(0, lane, 4), "drafts after a wide prompt window == lone chain");
    std::printf("wide lone prompt window: last row scored, drafts == lone chain\n");
}

void grouped_wide_prompt_window() {
    SlotEngine engine;
    sv::PackedSlotCohort<SlotEngine, Drafts> cohort(engine, 2, 16, 4096, Drafts::Declared{16, kArms});
    cohort.set_prompt_passes({.rows = engine.slot_prompt_rows(), .group_rows = 64});
    const std::vector<std::uint32_t> first(37, 91U), second(27, 713U);
    const sv::CohortPrompt prompts[] = {{1, first, true}, {0, second, true}};
    cohort.prefill_group(prompts);
    SB_CHECK(engine.book.planned_rows() == 64U && engine.book.pending().empty(), "one committed wide forward");
    const sv::CohortProposal round[] = {
        {.lane = 1, .room = 4, .position = first.size(), .pending = cohort.prefill_top(1)},
        {.lane = 0, .room = 4, .position = second.size(), .pending = 0}};  // a sampled first id may differ from the greedy score
    cohort.propose_round(round);
    SB_CHECK(engine.round_passes > 0, "fresh grouped lanes share the first draft round");
    for (const auto& prompt : prompts) {
        const auto count = static_cast<std::uint32_t>(prompt.tokens.size());
        const auto anchor = cohort.prefill_top(prompt.lane);
        SB_CHECK(anchor == trunk_pick(prompt.tokens.back(), count - 1U), "each group's last score");
        std::vector<std::uint32_t> got;
        std::vector<double> probability;
        cohort.propose(prompt.lane, 4, got, probability);
        const Lane lane{{prompt.tokens.begin(), prompt.tokens.end()}, prompt.lane == 1U ? anchor : 0U};
        SB_CHECK(!got.empty() && got == lone_drafts(prompt.lane, lane, 4), "grouped hidden rows == lone chain");
    }
}

void wide_draft_round(bool batched) {
    constexpr std::uint32_t count = 32;
    SlotEngine engine;
    Drafts drafts(engine, count, {16, kArms});
    drafts.set_round_drafts(batched, true);
    drafts.set_round_verify_rows(count * 5U);
    std::vector<Lane> lanes(count);
    std::vector<sv::CohortProposal> proposals;
    for (std::uint32_t slot = 0; slot < count; ++slot) {
        auto& lane = lanes[slot];
        lane.ids = {slot + 20U, slot + 70U, slot + 230U};
        lane.pending = trunk_pick(lane.ids.back(), 2U);
        std::array<float, 3 * kH> hidden{};
        for (std::uint32_t pos = 0; pos < lane.ids.size(); ++pos)
            hidden[pos * kH] = trunk_hid(lane.ids[pos], pos);
        drafts.prompt(slot, true, FakeRows{nullptr, hidden.data(), hidden.data()}, lane.ids);
        proposals.push_back({.lane = slot, .room = 2U + slot % 3U, .position = lane.ids.size(),
                             .pending = lane.pending});
    }
    drafts.propose_round(proposals);
    if (batched)
        SB_CHECK(engine.round_passes > 1 && engine.passes == 0, "C32 packed MTP uses multiple native passes");
    else
        SB_CHECK(engine.round_passes == 0 && engine.passes > 0, "OFF runs only the serial MTP passes");
    for (const auto& proposal : proposals) {
        std::vector<std::uint32_t> ids;
        std::vector<double> probability;
        drafts.propose(proposal.lane, proposal.room, ids, probability);
        SB_CHECK(ids == lone_drafts(proposal.lane, lanes[proposal.lane], proposal.room),
                 "C32 lane %u drafts == solo", proposal.lane);
    }
    std::printf("C32 packed MTP rounds: bounded passes, every lane's IDs == solo\n");
}

void wide_packed_ids_equal_solo(bool price_mixed_rows) {
    constexpr std::uint32_t width = 32;
    constexpr std::uint32_t rows = 64;
    SlotEngine engine;
    engine.slot_rows_max = rows;
    sv::PackedSlotCohort<SlotEngine, Drafts> backend(engine, width, rows, 4096, Drafts::Declared{16, kArms});
    sv::CohortConfig config;
    config.context_draft = false;
    config.burst_admission = true;
    config.forward_prompts = false;
    config.round_arms.enabled = false;
    config.max_draft = 3;
    config.learn_cost = false;
    config.prior = {1000.0, 0.0, 0.0, 0.0, 0.0, {}};
    config.price_mixed_rows = price_mixed_rows;
    sv::CohortDecoder decoder(backend, config);
    for (std::uint32_t slot = 0; slot < width; ++slot) {
        sv::CohortRequest request;
        request.id = slot;
        request.prompt = {10U + slot, 600U + slot};
        request.max_tokens = 20;
        decoder.submit(std::move(request));
    }
    decoder.run();
    const auto results = decoder.take_finished();
    SB_CHECK(results.size() == width && engine.widest_verify > width && engine.round_passes != 0U,
             "all C32 lanes complete and verify more than one anchor per lane pass");
    for (const auto& result : results) {
        SB_CHECK(result.error.empty() && result.ids.size() == 20U, "lane %llu finished",
                 static_cast<unsigned long long>(result.id));
        auto token = static_cast<std::uint32_t>(600U + result.id);
        for (std::uint32_t position = 1U; position <= result.ids.size(); ++position) {
            token = trunk_pick(token, position);
            SB_CHECK(token == result.ids.at(position - 1U), "C32 packed verify IDs == solo");
        }
    }
}

}  // namespace

int main() {
    slot_book_contract();
    packed_cohort_drafts_equal_lone();
    wide_lone_prompt_window();
    grouped_wide_prompt_window();
    wide_draft_round(false);
    wide_draft_round(true);
    wide_packed_ids_equal_solo(false);
    wide_packed_ids_equal_solo(true);
    packed_policy_windows();
    return 0;
}
