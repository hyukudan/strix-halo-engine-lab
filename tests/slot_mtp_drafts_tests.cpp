// Shared slot bookkeeping (strix/session/slot_book.hpp) and the packed cohort's per-lane MTP drafts
// (strix/serve/slot_mtp_drafts.hpp through strix/serve/packed_slot_cohort.hpp) over a fake slot engine.
// Invariant: whatever shares a packed forward (prompt pieces of other lanes, staged decode windows, partial accepts),
// each lane's MTP chain sees exactly the lane's committed rows (id, position, trunk hidden, successor) on the lane's
// own slot, so its drafts (alone or in the round) equal those of a lone chain fed the lane's committed sequence.
#include "replica_test_transport.hpp"
#include "strix/core/loop_adapter.hpp"
#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/serve/serial_tp.hpp"
#include "strix/serve/slot_mtp_drafts.hpp"
#include "strix/serve/job_sampling.hpp"
#include "strix/serve/logit_transform_selection.hpp"
#include "strix/session/slot_book.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <future>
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
    const float* logits = nullptr;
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

// A single cache with no packed slot table. The draft observer must see just the
// accepted prefix, including after a zero commit and reuse of the lane.
struct SerialEngine : MtpPart {
    enum class LogitRows { last, all };
    std::array<std::uint32_t, 16> tops{};
    std::array<float, 16 * kH> hidden{};
    std::uint32_t committed = 0;
    std::uint32_t vocab() const { return kV; }
    void select_mtp_slot(std::uint32_t) { throw std::logic_error("serial engine has no packed slots"); }
    void read_logits(const FakeRows&, unsigned, float*) const { throw std::logic_error("unexpected logits"); }
    FakeRows forward_rows(const std::uint32_t* ids, unsigned n, LogitRows want) {
        for (unsigned r = 0; r < n; ++r) {
            tops[r] = trunk_pick(ids[r], committed + r);
            hidden[r * kH] = trunk_hid(ids[r], committed + r);
        }
        return {tops.data() + (want == LogitRows::last ? n - 1U : 0U), hidden.data(), hidden.data()};
    }
    FakeRows forward_prefill(const std::uint32_t* ids, unsigned n, LogitRows want) {
        auto result = forward_rows(ids, n, want);
        committed += n;
        return result;
    }
    void commit(std::uint32_t keep) { committed += keep; }
};
struct SerialPhases {
    void begin_prompt(SerialEngine& e) const { e.committed = 0; }
    void begin_decode(SerialEngine&) const {}
    void finish_decode() const {}
};
void serial_cohort_drafts_equal_lone() {
    SerialEngine engine;
    sv::SerialSlot slot(engine, SerialPhases{});
    using SerialDrafts = sv::SlotMtpDrafts<SerialEngine, Dev>;
    sv::PackedSlotCohort<decltype(slot), SerialDrafts> cohort(slot, 1, 16, 512,
        SerialDrafts::Declared{16, kArms});
    SB_CHECK(cohort.device_drafts(), "serial cache eligible");
    for (unsigned run = 0; run < 2; ++run) {
        Lane lane{{20U + run, 21U, 22U, 23U, 24U}, 0U};
        cohort.prefill(0U, std::span(lane.ids).first(3), true);
        cohort.prefill(0U, std::span(lane.ids).subspan(3), false);
        lane.pending = (cohort.prefill_top(0U) + run) % kV;
        auto* draft = cohort.lane_chain_drafter(0U, lane.pending, lane.ids.size());
        for (const std::uint32_t keep : {0U, 1U, 2U, 3U, 1U}) {
            std::vector<std::uint32_t> result;
            draft->draft({}, 3U, result);
            SB_CHECK(result == lone_drafts(0U, lane, 3U), "serial chain equals the accepted prefix");
            const sv::CohortGroup group{0U, 3U};
            const std::uint32_t input[] = {lane.pending, 10U, 11U};
            std::uint32_t top[3]{};
            cohort.verify(std::span(&group, 1), input, top);
            cohort.commit(std::span(&keep, 1));
            lane.ids.insert(lane.ids.end(), input, input + keep);
            if (keep) {
                lane.pending = (top[keep - 1U] + run) % kV;
                if (keep == 2U) {
                    // The next proposal supplies the successor when no chain was selected.
                    draft = cohort.lane_chain_drafter(0U, lane.pending, lane.ids.size());
                } else {
                    std::vector<std::uint32_t> emitted(input + 1U, input + keep);
                    emitted.push_back(lane.pending);
                    draft->accept(emitted);
                }
            }
            SB_CHECK(engine.committed == lane.ids.size(), "serial target prefix");
        }
        cohort.release(0U);
    }
}

// End-to-end serial pair. Only the leader owns a predictor. A wrong proposal
// closes the thinking block early and must be absent from both committed prefixes.
struct SerialPairEngine : SerialEngine {
    bool leader = false, decoding = false;
    strix::core::ThinkingRows thinking{10U, 11U};
    std::uint64_t mask = 0;
    unsigned thinking_rows = 0, rejected_closes = 0, multi_keeps = 0;
    std::vector<std::uint32_t> staged, fed;
    std::vector<float> logits;

    bool has_mtp() const { return leader; }
    FakeRows mtp_forward(const std::uint32_t* ids, const float* h, unsigned n, unsigned pos, bool output) {
        SB_CHECK(leader, "a follower cannot propose");
        auto rows = MtpPart::mtp_forward(ids, h, n, pos, output);
        for (unsigned r = 0; r < n; ++r)
            out_top[r] = (pos + r) % 3U == 0U ? thinking.close : trunk_pick(ids[r], pos + r + 1U);
        return rows;
    }
    void read_logits(const FakeRows& rows, unsigned n, float* host) const {
        std::copy_n(rows.logits, n * kV, host);
    }
    FakeRows forward_rows(const std::uint32_t* ids, unsigned n, LogitRows want) {
        auto rows = SerialEngine::forward_rows(ids, n, want);
        staged.assign(ids, ids + n);
        (void)thinking.mark_mask(ids, n, mask);
        logits.assign(n * kV, -100.0F);
        for (unsigned r = 0; r < n; ++r) logits[r * kV + tops[r]] = 100.0F;
        rows.logits = logits.data() + (want == LogitRows::last ? (n - 1U) * kV : 0U);
        return rows;
    }
    void commit(unsigned keep) {
        SB_CHECK(keep <= staged.size(), "committing beyond a staged window");
        const auto end = staged.begin() + keep;
        if (std::find(end, staged.end(), thinking.close) != staged.end()) ++rejected_closes;
        if (decoding && keep > 1U) ++multi_keeps;
        thinking.commit_mask(mask, keep);
        thinking_rows += static_cast<unsigned>(std::popcount(mask & ((std::uint64_t{1} << keep) - 1U)));
        fed.insert(fed.end(), staged.begin(), end);
        SerialEngine::commit(keep);
    }
    FakeRows forward_prefill(const std::uint32_t* ids, unsigned n, LogitRows want) {
        auto result = forward_rows(ids, n, want);
        commit(n);
        return result;
    }
};

struct SerialPairPhases : SerialPhases {
    void begin_prompt(SerialPairEngine& e) const {
        SerialPhases::begin_prompt(e);
        e.decoding = false;
        e.thinking.inside = false;
        e.fed.clear();
        e.thinking_rows = 0;
    }
    void begin_decode(SerialPairEngine& e) const { e.decoding = true; }
};

void serial_pair_drafts(bool sampled, bool lone) {
    SerialPairEngine leader, follower;
    leader.leader = true;
    sv::SerialSlot left(leader, SerialPairPhases{}), right(follower, SerialPairPhases{});
    using Observer = sv::SlotMtpDrafts<SerialPairEngine, Dev>;
    using Backend = sv::PackedSlotCohort<decltype(left), Observer>;
    const Observer::Declared declared{16U, kArms};
    Backend a(left, 1, 16, 512, declared), b(right, 1, 16, 512, declared);
    for (auto* engine : {&a, &b})
        engine->set_prompt_passes(sv::packed_short_prompt_passes(16, 16, 0, false, false, {1, 0}));
    strix::test::Pair link;
    sv::ReplicatedCohort pair(a, link.t0);
    auto peer = std::async(std::launch::async, [&] { return sv::follow_cohort(b, link.t1); });
    auto config = sv::serial_tp_schedule(3, true);
    config.round_arms.enabled = false;
    config.learn_cost = false;
    config.prior = {1000.0, 0.0, 0.0, 0.0, 0.0, {}};
    config.lane_speculation.enabled = lone;
    sv::CohortDecoder decoder(pair, config);
    const std::vector<std::uint32_t> prompt{52U, 10U, 99U, 7U, 24U};
    std::vector<std::uint32_t> expected = prompt;
    while (expected.size() < 22U)
        expected.push_back(trunk_pick(expected.back(), static_cast<unsigned>(expected.size() - 1U)));
    sv::CohortRequest request;
    request.prompt = prompt;
    request.max_tokens = 32;
    request.stop = {expected.back()};
    if (sampled) {
        request.sampling.temperature = 0.8F;
        request.sampler_options.acceptance = strix::SampledAcceptance::coupled;
    }
    decoder.submit(std::move(request));
    decoder.run();
    const auto results = decoder.take_finished();
    pair.close();
    SB_CHECK(peer.get() == pair.rounds(), "both ranks ended on the same round");
    SB_CHECK(results.size() == 1U && results.front().error.empty(), "serial pair failed");
    const auto& ids = results.front().ids;
    SB_CHECK(std::ranges::equal(ids, std::span(expected).subspan(prompt.size())), "serial pair differs from solo");
    expected.pop_back();  // final stop was never an input
    SB_CHECK(leader.fed == expected && follower.fed == expected, "replica committed rows differ from solo");
    const auto account = strix::core::account_thinking_rows({10U, 11U}, prompt, ids);
    SB_CHECK(leader.thinking_rows == account.prompt + account.generated && follower.thinking_rows == leader.thinking_rows &&
             follower.thinking.inside && leader.thinking.inside, "a rejected close changed the thinking rows");
    SB_CHECK(leader.passes && !follower.passes && leader.rejected_closes == follower.rejected_closes &&
             leader.rejected_closes && leader.multi_keeps && leader.multi_keeps == follower.multi_keeps,
             "expected leader-only proposals and mixed commits");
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
        cohort.propose(p, got, prob);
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

void lane_state_gating_with_drafts() {
    struct StatefulSlotEngine : SlotEngine {
        std::vector<std::uint32_t> saved_rows;
        strix::session::RankState capture_slot(std::uint32_t lane, std::uint32_t rows) {
            auto payload = std::make_shared<std::uint32_t>(lane * 1000U + rows);
            return {payload, sizeof(std::uint32_t)};
        }
        bool restore_slot(std::uint32_t lane, const strix::session::RankState& state, std::uint32_t rows) {
            const auto* payload = static_cast<const std::uint32_t*>(state.owner.get());
            if (!payload) return false;
            saved_rows.push_back(lane * 10000U + *payload + rows);
            return true;
        }
    };
    StatefulSlotEngine engine;
    using StatefulDrafts = sv::SlotMtpDrafts<StatefulSlotEngine, Dev>;
    sv::PackedSlotCohort<StatefulSlotEngine, StatefulDrafts> cohort(
        engine, 2, 16, 512, StatefulDrafts::Declared{16, kArms});
    // While MTP drafting is active, target-only lane state capture/restore must stay blocked.
    SB_CHECK(cohort.device_drafts(), "MTP drafts active by default");
    SB_CHECK(!cohort.lane_state_supported() && !cohort.decode_rows_reusable(),
             "lane state blocked while device drafts are active");
    SB_CHECK(cohort.prompt_leaf_plan().generation == 0U, "prompt leaf plan blocked while device drafts are active");

    // Once drafting is disabled, engine lane state capture/restore is cleanly unblocked.
    cohort.drafts().set_drafting(false);
    SB_CHECK(!cohort.device_drafts(), "MTP drafts disabled");
    SB_CHECK(cohort.lane_state_supported() && cohort.decode_rows_reusable(),
             "lane state unblocked when device drafts are inactive");
    SB_CHECK(cohort.prompt_leaf_plan().generation == 1U, "prompt leaf plan unblocked when device drafts are inactive");
    const auto state = cohort.capture_lane(0U, 4U, sv::CohortBackend::LaneStatePurpose::prompt);
    SB_CHECK(state.owner != nullptr && state.bytes == sizeof(std::uint32_t), "capture_lane succeeds when drafts are off");
    SB_CHECK(cohort.restore_lane(1U, state, 4U) && engine.saved_rows.size() == 1U,
             "restore_lane succeeds when drafts are off");
}

void lane_state_with_mtp_drafts_over_512() {
    struct MtpStatefulEngine : SlotEngine {
        std::vector<std::vector<std::uint32_t>> mtp_kv;
        std::uint32_t slot_prompt_rows() const { return 1024U; }
        void configure_slots(std::uint32_t n) {
            SlotEngine::configure_slots(n);
            mtp_kv.assign(n, {});
        }
        void reset_slot(std::uint32_t slot) {
            SlotEngine::reset_slot(slot);
            mtp_kv.at(slot).clear();
        }
        void forward_slots(std::span<const se::SlotRows> groups, std::span<const std::uint32_t> tokens, std::uint32_t eager,
                           std::span<std::uint32_t> top) {
            const auto limit = eager != groups.size() ? 0U : groups.size() == 1U ? slot_prompt_rows() : 64U;
            const auto& plan = book.plan(groups, limit);
            SB_CHECK(book.planned_rows() == tokens.size() && top.size() == tokens.size(), "forward covers the tokens");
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
        MtpOut mtp_forward(const std::uint32_t* next, const float* hidden, std::uint32_t rows,
                           std::uint32_t pos0, bool want_top) {
            auto& kv = mtp_kv.at(selected);
            SB_CHECK(kv.size() >= pos0, "MTP KV must hold all positions before pos0=%u (got %zu)", pos0, kv.size());
            if (kv.size() < std::size_t{pos0} + rows) kv.resize(std::size_t{pos0} + rows, 0U);
            for (std::uint32_t r = 0; r < rows; ++r) kv[pos0 + r] = next[r];
            return SlotEngine::mtp_forward(next, hidden, rows, pos0, want_top);
        }
        bool slot_state_includes_mtp() const noexcept { return true; }
        void read_f32(const float* src, std::size_t n, float* dst) { std::memcpy(dst, src, n * sizeof(float)); }
        void write_f32(float* dst, const float* src, std::size_t n) { std::memcpy(dst, src, n * sizeof(float)); }
        struct Saved {
            std::uint32_t rows = 0;
            std::vector<std::uint32_t> mtp_kv;
        };
        strix::session::RankState capture_slot(std::uint32_t lane, std::uint32_t rows) {
            SB_CHECK(book.committed(lane) == rows, "capture rows match committed slot");
            auto s = std::make_shared<Saved>();
            s->rows = rows;
            s->mtp_kv = mtp_kv.at(lane);
            return {s, sizeof(std::uint32_t) + s->mtp_kv.size() * sizeof(std::uint32_t)};
        }
        bool restore_slot(std::uint32_t lane, const strix::session::RankState& state, std::uint32_t rows) {
            const auto* s = static_cast<const Saved*>(state.owner.get());
            if (!s || s->rows != rows) return false;
            reset_slot(lane);
            mtp_kv.at(lane) = s->mtp_kv;
            book.set_committed(lane, rows);
            return true;
        }
    };
    MtpStatefulEngine engine;
    using MtpDrafts = sv::SlotMtpDrafts<MtpStatefulEngine, Dev>;
    sv::PackedSlotCohort<MtpStatefulEngine, MtpDrafts> cohort(engine, 2, 16, 1024, MtpDrafts::Declared{16, kArms});
    cohort.set_prompt_passes({1024, 1, false});
    SB_CHECK(cohort.device_drafts() && cohort.lane_state_supported() && cohort.decode_rows_reusable(),
             "MTP draft-state-capable engine enables lane state while drafts are active");

    std::vector<std::uint32_t> prefix(580U);
    for (std::uint32_t i = 0; i < prefix.size(); ++i) prefix[i] = 10U + (i % 500U);
    cohort.prefill(0U, prefix, true);
    const auto state = cohort.capture_lane(0U, prefix.size(), sv::CohortBackend::LaneStatePurpose::prompt);
    SB_CHECK(state.owner != nullptr && engine.mtp_kv[0].size() == prefix.size() - 1U,
             "capture flushed MTP KV past 512-row ring boundary");
    cohort.release(0U);

    SB_CHECK(cohort.restore_lane(1U, state, prefix.size()), "restore_lane installs target + MTP state into lane 1");
    std::vector<std::uint32_t> suffix{77U, 88U, 99U};
    cohort.prefill(1U, suffix, false);
    const auto anchor = cohort.prefill_top(1U);
    auto* drafter = cohort.lane_chain_drafter(1U, anchor, prefix.size() + suffix.size());
    SB_CHECK(drafter != nullptr, "restored lane has active MTP drafter");
    std::vector<std::uint32_t> drafts;
    drafter->draft({}, 3U, drafts);
    SB_CHECK(drafts.size() == 3U && engine.mtp_kv[1].size() >= prefix.size() + suffix.size(),
             "restored + continued lane drafts cleanly with contiguous MTP KV > 512");
    cohort.release(1U);
}

}  // namespace

static void row_rule_reuse() {
    struct Engine : MtpPart {
        bool slot_state_includes_mtp() const { return true; }
        void read_f32(const float* src, std::size_t n, float* dst) { std::copy_n(src, n, dst); }
        void write_f32(float* dst, const float* src, std::size_t n) { std::copy_n(src, n, dst); }
        void read_mtp_logits(const FakeRows&, std::uint32_t, std::vector<float>&, std::vector<std::uint32_t>&) {
            throw std::logic_error("sampled rule leaked into greedy draft");
        }
    } engine;
    using Slots = sv::SlotMtpDrafts<Engine, Dev>;
    Slots slots(engine, 1U, {});
    const Slots::DraftSnapshot snap{0U, true, std::vector<float>(kH)};
    const sp::RowRule sampled({.temperature = 1.0F}, 42U);
    for (bool release : {false, true}) {
        SB_CHECK(slots.restore_lane_state(0, snap, 1), "initialize draft slot");
        slots.lane_chain_drafter(0, 7)->set_row_rule(sampled);
        if (release) slots.release(0);
        else SB_CHECK(slots.restore_lane_state(0, snap, 1), "restore sampled slot");
        std::vector<std::uint32_t> ids;
        slots.lane_chain_drafter(0, 7)->draft({}, 1U, ids);
        SB_CHECK(ids.size() == 1U, "greedy draft after slot reuse");
    }
}

int main() {
    row_rule_reuse();
    slot_book_contract();
    packed_cohort_drafts_equal_lone();
    serial_cohort_drafts_equal_lone();
    serial_pair_drafts(false, false);
    serial_pair_drafts(true, false);
    serial_pair_drafts(false, true);
    wide_lone_prompt_window();
    grouped_wide_prompt_window();
    wide_draft_round(false);
    wide_draft_round(true);
    wide_packed_ids_equal_solo(false);
    wide_packed_ids_equal_solo(true);
    packed_policy_windows();
    lane_state_gating_with_drafts();
    lane_state_with_mtp_drafts_over_512();
    return 0;
}
