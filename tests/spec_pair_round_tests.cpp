// strix/spec/pair_round.hpp: the follower replays exactly the leader's target calls (verify rows, then the commit before
// the next round), the end message checks positions, the wire form round-trips and the lockstep refuses a bad peer.
#include "strix/core/loop_adapter.hpp"
#include "strix/spec/verify/pair_round.hpp"

#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace pr = strix::spec::pair_round;

namespace {

int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

// The symmetric swap between two threads (one message slot per rank, a generation counter per exchange).
class Wire {
public:
    void swap(std::uint32_t rank, const std::uint8_t* mine, std::uint8_t* peer) {
        std::unique_lock<std::mutex> lk(m_);
        if (closed_) throw std::runtime_error("wire closed by the peer");
        const std::uint64_t gen = gen_;
        std::copy(mine, mine + pr::kMessageBytes, slot_[rank].begin());
        if (++arrived_ == 2U) {
            arrived_ = 0;
            ++gen_;
            cv_.notify_all();
        } else {
            cv_.wait(lk, [&] { return gen_ != gen || closed_; });
            if (gen_ == gen) throw std::runtime_error("wire closed by the peer");
        }
        std::copy(slot_[1U - rank].begin(), slot_[1U - rank].end(), peer);
        // the second reader of this generation must still see both slots: wait until both read before the next write
        if (++read_ == 2U) {
            read_ = 0;
            ++rgen_;
            cv_.notify_all();
        } else {
            const std::uint64_t r = rgen_;
            cv_.wait(lk, [&] { return rgen_ != r || closed_; });
        }
    }
    // a rank that failed: the peer's pending / next swap throws instead of waiting forever
    void close() {
        std::lock_guard<std::mutex> lk(m_);
        closed_ = true;
        cv_.notify_all();
    }

private:
    std::mutex m_;
    std::condition_variable cv_;
    std::array<std::array<std::uint8_t, pr::kMessageBytes>, 2> slot_{};
    std::uint32_t arrived_ = 0, read_ = 0;
    std::uint64_t gen_ = 0, rgen_ = 0;
    bool closed_ = false;
};

// A target that logs its calls; greedy[i] = tokens[i] + 1; position advances by the commit.
struct LogTarget final : strix::spec::VerifyTarget {
    std::vector<std::string> log;
    std::uint64_t position = 100;
    std::uint32_t last_rows = 0;
    bool bound = false;
    strix::core::ThinkingRows thinking{10U, 11U};
    std::uint64_t mask = 0, active = 0;
    std::uint64_t first_position = 0;
    void set_row_rule(const strix::spec::RowRule&) override { bound = true; }
    [[nodiscard]] bool supports_row_rule(bool) const override { return true; }
    void set_first_position(std::uint64_t value) override { first_position = value; }
    void verify(std::span<const std::uint32_t> tokens, std::vector<std::uint32_t>& greedy) override {
        (void)thinking.mark_mask(tokens.data(), tokens.size(), mask);
        std::string s = "V";
        for (const auto t : tokens) s += " " + std::to_string(t);
        log.push_back(s);
        greedy.clear();
        for (const auto t : tokens) greedy.push_back(t + 1U);
        last_rows = static_cast<std::uint32_t>(tokens.size());
    }
    void commit(std::uint32_t k) override {
        if (k > last_rows) throw std::logic_error("commit beyond the pass");
        thinking.commit_mask(mask, k);
        for (unsigned r = 0; r < k; ++r) active += (mask >> r) & 1U;
        log.push_back("C " + std::to_string(k));
        position += k;
    }
};

void test_replay() {
    Wire wire;
    LogTarget lead_inner, follow;
    pr::FollowResult fr;
    std::string follow_error;
    std::thread t([&] {
        try {
            fr = pr::pair_follow(
                follow, [&](const std::uint8_t* a, std::uint8_t* b) { wire.swap(1U, a, b); }, [&] { return follow.position; });
        } catch (const std::exception& e) {
            follow_error = e.what();
        }
    });
    pr::PairVerifyLeader lead(
        lead_inner, [&](const std::uint8_t* a, std::uint8_t* b) { wire.swap(0U, a, b); }, [&] { return lead_inner.position; });
    std::vector<std::uint32_t> greedy;
    // the BlockSpeculator's order: verify(rows) then commit(k), round after round; rows 1..8
    const std::vector<std::vector<std::uint32_t>> passes{{7}, {9, 4, 4, 2}, {5, 6}, {1, 2, 3, 4, 5, 6, 7, 8}, {3}};
    const std::vector<std::uint32_t> commits{1, 3, 2, 8, 1};
    std::uint64_t kept = 0;
    for (std::size_t i = 0; i < passes.size(); ++i) {
        lead.verify(passes[i], greedy);
        expect(greedy.size() == passes[i].size() && greedy.front() == passes[i].front() + 1U, "leader greedy from its target");
        lead.commit(commits[i]);
        kept += commits[i];
    }
    lead.finish();
    lead.finish();  // idempotent: no second end message
    t.join();
    expect(follow_error.empty(), "follower ran without error");
    if (!follow_error.empty()) std::fprintf(stderr, "  follower: %s\n", follow_error.c_str());
    expect(follow.log == lead_inner.log, "follower call log == leader target call log");
    expect(follow.position == lead_inner.position && follow.position == 100U + kept, "positions equal");
    expect(fr.passes == passes.size() && fr.rounds == passes.size() + 1U && fr.committed == kept, "follow counts");
    expect(fr.rows == 1U + 4U + 2U + 8U + 1U, "follow rows");
    expect(lead.rounds() == passes.size() + 1U, "leader rounds");
}

void test_continuation(bool truncated, bool mismatch) {
    Wire wire;
    LogTarget leader, follower;
    std::string error;
    std::vector<std::uint32_t> peer;
    std::thread thread([&] {
        try {
            (void)pr::pair_follow(follower, [&](const auto* a, auto* b) { wire.swap(1U, a, b); },
                                  [&] { return follower.position; }, nullptr, &peer);
        } catch (const std::exception& e) { error = e.what(); }
    });
    pr::PairVerifyLeader target(leader, [&](const auto* a, auto* b) { wire.swap(0U, a, b); },
                                [&] { return leader.position; });
    target.set_row_rule({});
    target.set_first_position(101U);
    expect(target.supports_row_rule(true) && leader.bound && leader.first_position == 101U, "forward sampled row rule");
    std::vector<std::uint32_t> picks;
    std::vector<std::uint32_t> ids{7U};
    if (!truncated) {
        const std::uint32_t discarded[] = {7U, 10U};
        target.verify(discarded, picks);
        target.commit(0U);
        const std::uint32_t first[] = {7U, 8U, 11U, 10U};
        target.verify(first, picks);
        target.commit(2U);  // the rejected suffix contains both thinking delimiters
        const std::uint32_t second[] = {9U, 10U, 11U};
        target.verify(second, picks);
        target.commit(2U);  // stop token 11 is emitted but never fed
        ids = {7U, 8U, 9U, 10U, 11U};
        if (mismatch) ids[1] = 100U;
    }
    target.finish(ids);
    thread.join();
    const auto account = strix::core::account_thinking_rows({10U, 11U}, {}, peer);
    expect(leader.active == follower.active && follower.active == account.generated &&
           leader.thinking.inside == follower.thinking.inside && follower.thinking.inside == !truncated,
           "both cursors agree with the serial feed after discard, partial accept and unfed close");
    if (mismatch) expect(error.find("continuation mismatch") != std::string::npos, "detect changed leader prefix");
    else expect(error.empty() && ids == peer && leader.position == follower.position &&
                peer.size() == follower.position - 100U + 1U, "follower reconstructs exactly the committed ids and final token");
}

// A drafter that logs into its target's log (one call order for both); drafts = state + j + bias, state advanced by
// the prefix and the accepts (a deterministic chain: the same calls give the same ids on both ranks).
struct LogChain final : strix::spec::ChainDrafter {
    std::vector<std::string>& log;
    std::uint32_t bias = 0;
    std::uint32_t state = 11;
    LogChain(std::vector<std::string>& l, std::uint32_t b) : log(l), bias(b) {}
    void draft(std::span<const std::uint32_t> prefix, std::uint32_t k, std::vector<std::uint32_t>& out) override {
        std::string s = "D k" + std::to_string(k);
        for (const auto t : prefix) s += " " + std::to_string(t);
        log.push_back(s);
        std::uint32_t st = state;
        for (const auto t : prefix) st = st * 31U + t;
        out.clear();
        for (std::uint32_t j = 0; j < k; ++j) out.push_back(st + j + bias);
    }
    void accept(std::span<const std::uint32_t> emitted) override {
        std::string s = "A";
        for (const auto t : emitted) s += " " + std::to_string(t);
        log.push_back(s);
        for (const auto t : emitted) state = state * 7U + t;
    }
};

// The drafter on both ranks: the follower's chain sees the leader's draft / accept calls in the leader's order,
// interleaved with the target calls exactly as on the leader (commit before accept), and the draft hashes agree.
std::string run_chain(std::uint32_t follower_bias, bool follower_chain, std::vector<std::string>* lead_log,
                      std::vector<std::string>* follow_log, pr::FollowResult* out) {
    Wire wire;
    LogTarget lead_inner, follow;
    LogChain lead_chain(lead_inner.log, 0U), follow_chain(follow.log, follower_bias);
    pr::FollowResult fr;
    std::string follow_error;
    std::thread t([&] {
        try {
            fr = pr::pair_follow(
                follow, [&](const std::uint8_t* a, std::uint8_t* b) { wire.swap(1U, a, b); }, [&] { return follow.position; },
                follower_chain ? &follow_chain : nullptr);
        } catch (const std::exception& e) {
            follow_error = e.what();
            wire.close();
        }
    });
    std::string lead_error;
    try {
        pr::PairVerifyLeader lead(
            lead_inner, [&](const std::uint8_t* a, std::uint8_t* b) { wire.swap(0U, a, b); }, [&] { return lead_inner.position; });
        auto& ch = lead.chain(lead_chain);
        std::vector<std::uint32_t> greedy, drafts;
        // passes: chain draft (prefix, k) or none (a copy-only pass), verify rows, commit k, accept the emitted ids
        struct Pass { std::vector<std::uint32_t> prefix; std::uint32_t k; std::uint32_t rows, commit; };
        const std::vector<Pass> passes{{{}, 3, 4, 2}, {{5, 6}, 2, 5, 3}, {{}, 0, 1, 1}, {{9}, 7, 8, 8}, {{}, 1, 2, 1}};
        std::uint32_t anchor = 40;
        for (const auto& p : passes) {
            std::vector<std::uint32_t> rows{anchor};
            rows.insert(rows.end(), p.prefix.begin(), p.prefix.end());
            if (p.k) {
                ch.draft(p.prefix, p.k, drafts);
                rows.insert(rows.end(), drafts.begin(), drafts.end());
            }
            rows.resize(p.rows, 1U);
            lead.verify(rows, greedy);
            lead.commit(p.commit);
            std::vector<std::uint32_t> emitted(rows.begin() + 1, rows.begin() + p.commit);
            emitted.push_back(greedy[p.commit - 1U]);
            ch.accept(emitted);
            anchor = emitted.back();
        }
        lead.finish();
    } catch (const std::exception& e) {
        lead_error = e.what();
    }
    t.join();
    if (lead_log) *lead_log = lead_inner.log;
    if (follow_log) *follow_log = follow.log;
    if (out) *out = fr;
    return follow_error.empty() ? lead_error : follow_error;
}

void test_chain_replay() {
    std::vector<std::string> a, b;
    pr::FollowResult fr;
    const auto err = run_chain(0U, true, &a, &b, &fr);
    expect(err.empty(), "chain replay ran without error");
    if (!err.empty()) std::fprintf(stderr, "  chain replay: %s\n", err.c_str());
    expect(a == b && a.size() == 4U * 5U - 1U, "follower target + chain call log == leader's (commit before accept)");
    expect(fr.drafts == 4U && fr.passes == 5U && fr.rounds == 4U + 5U + 1U, "chain follow counts");
    const auto div = run_chain(1U, true, nullptr, nullptr, nullptr);  // the follower's drafts differ: fail closed
    expect(div.find("diverged") != std::string::npos, "diverged drafters refused");
    const auto none = run_chain(0U, false, nullptr, nullptr, nullptr);  // the leader drafts on both ranks, no follower chain
    expect(none.find("no drafter") != std::string::npos, "follower without a drafter refused");
}

void test_position_mismatch() {
    Wire wire;
    LogTarget lead_inner, follow;
    follow.position = 99;  // the follower's target is one position behind
    std::string follow_error;
    std::thread t([&] {
        try {
            (void)pr::pair_follow(
                follow, [&](const std::uint8_t* a, std::uint8_t* b) { wire.swap(1U, a, b); }, [&] { return follow.position; });
        } catch (const strix::pair::ProtocolError& e) {
            follow_error = e.what();
        }
    });
    pr::PairVerifyLeader lead(
        lead_inner, [&](const std::uint8_t* a, std::uint8_t* b) { wire.swap(0U, a, b); }, [&] { return lead_inner.position; });
    std::vector<std::uint32_t> greedy;
    const std::vector<std::uint32_t> one{3};
    lead.verify(one, greedy);
    lead.commit(1);
    lead.finish();
    t.join();
    expect(follow_error.find("position") != std::string::npos, "follower refuses a position mismatch");
}

void test_slot_owner() {
    const std::array<pr::SlotDraft, 3> lanes{{{1U, 19U, 131U}, {6U, 29U, 8U}, {0U, 41U, 51U}}};
    using Drafts = std::array<std::array<std::uint32_t, 2>, lanes.size()>;
    const Drafts expected{{{19U, 131U}, {29U, 8U}, {41U, 51U}}};
    std::array<Drafts, 2> results;
    std::array<unsigned, 2> draft_calls{}, swaps{};
    Wire wire;
    const auto run = [&](unsigned rank) {
        pr::draft_from_slot_owners<2>(rank, lanes, results[rank], [&](const auto& lane) {
            ++draft_calls[rank];
            return std::array{lane.anchor, static_cast<std::uint32_t>(lane.position)};
        }, [&](auto out, auto in) {
            ++swaps[rank];
            std::array<std::uint8_t, pr::kMessageBytes> tx{}, rx{};
            std::memcpy(tx.data(), out.data(), out.size());
            wire.swap(rank, tx.data(), rx.data());
            std::memcpy(in.data(), rx.data(), in.size());
        });
    };
    std::thread peer([&] { run(1U); });
    run(0U);
    peer.join();
    expect(results[0] == expected && results[1] == expected, "both ranks get drafts in target order");
    expect(draft_calls == std::array{2U, 1U} && swaps == std::array{1U, 1U},
           "each owner drafts only its lanes, with one exchange per rank");
}

void test_wide_slot_owner() {
    std::array<pr::SlotDraft, 16> lanes{};
    std::array<std::array<std::uint32_t, 1>, lanes.size()> results{};
    for (std::uint32_t i = 0U; i < lanes.size(); ++i) lanes[i] = {i, i + 1U, i, 1U};
    unsigned drafts = 0U, swaps = 0U;
    pr::draft_from_slot_owners<1U, lanes.size()>(0U, lanes, results, [&](auto owned, auto replies) {
        ++drafts;
        expect(owned.size() == 8U && replies.size() == owned.size(), "one batch of the rank's eight lanes");
        for (std::size_t i = 0; i < owned.size(); ++i) {
            expect(owned[i].slot == 2U * i, "rank-local batch preserves slot order and ownership");
            replies[i] = {owned[i].anchor};
        }
    }, [&](auto sent, auto received) {
        ++swaps;
        expect(sent.size() == sizeof(results) && received.size() == sent.size(), "wide proposals use one packet");
        auto other = results;
        for (const auto& lane : lanes)
            if (pr::slot_drafter_rank(lane.slot, 2U) == 1U) other[lane.slot][0] = lane.anchor;
        std::ranges::copy(std::as_bytes(std::span(other)), received.begin());
    });
    for (const auto& lane : lanes) expect(results[lane.slot][0] == lane.anchor, "wide proposals preserve target order");
    expect(drafts == 1U && swaps == 1U, "sixteen slots require one local draft batch and one exchange per rank");
}

void test_packed_chain() {
    constexpr std::array<pr::SlotDraft, 3> lanes{{{3U, 10U, 5U, 3U}, {0U, 20U, 8U, 1U}, {2U, 30U, 9U, 2U}}};
    std::array<std::array<std::uint32_t, 3>, 4> results{};
    std::size_t swaps = 0U;
    const std::array<std::vector<std::size_t>, 3> members{{{0U, 1U, 2U}, {0U, 2U}, {0U}}};
    pr::draft_packed_chain<3U, 3U, std::uint32_t>(lanes, results,
        [&](std::uint32_t depth, auto active, auto prev, auto out) {
            expect(std::ranges::equal(active, members[depth]), "only lanes with remaining room are picked");
            for (const auto i : active) out[i] = prev[i] + 1U;
        },
        [&](auto local, auto peer) {
            expect(local.size() == lanes.size() * sizeof(std::uint32_t), "one fixed packet at each depth");
            std::ranges::copy(local, peer.begin());
            ++swaps;
        },
        [](auto local, auto remote) { return std::max(local, remote) + 1U; });
    expect(swaps == 3U && results[3] == std::array{12U, 14U, 16U} &&
           results[0] == std::array{22U, 0U, 0U} && results[2] == std::array{32U, 34U, 0U} &&
           results[1] == std::array{0U, 0U, 0U},
           "the combined candidate feeds the next depth in the same slot");
}

void test_wire_and_lockstep() {
    pr::Message m;
    m.header = {5, 4, 0};
    m.commit = 3;
    m.rows = 4;
    m.position = 0x123456789ULL;
    m.tokens = {11, 22, 33, 44, 0, 0, 0, 0};
    const auto b = pr::encode(m);
    const auto d = pr::decode(b);
    expect(d.header.round == 5U && d.header.ack_round == 4U && d.header.rank == 0U && d.commit == 3U && d.rows == 4U &&
               d.position == m.position && d.tokens == m.tokens,
           "encode / decode round trip");
    auto bad = b;
    bad[24] = 9;  // rows = 9
    bool threw = false;
    try {
        (void)pr::decode(bad);
    } catch (const strix::pair::ProtocolError&) {
        threw = true;
    }
    expect(threw, "decode refuses rows > 8");
    // a peer that answers as the same rank (two followers) is refused at the first swap
    LogTarget follow;
    threw = false;
    try {
        (void)pr::pair_follow(
            follow,
            [](const std::uint8_t* a, std::uint8_t* peer) { std::copy(a, a + pr::kMessageBytes, peer); },  // echo: same rank
            [&] { return follow.position; });
    } catch (const strix::pair::ProtocolError&) {
        threw = true;
    }
    expect(threw && follow.log.empty(), "follower refuses a peer with its own rank before any target call");
}

}  // namespace

static_assert(strix::spec::pair_round::slot_drafter_rank(7, 1) == 0);
static_assert(strix::spec::pair_round::slot_drafter_rank(6, 2) == 0);
static_assert(strix::spec::pair_round::slot_drafter_rank(7, 2) == 1);
static_assert(strix::spec::pair_round::slot_drafter_rank(7, 3) == 1);

int main() {
    test_wire_and_lockstep();
    test_slot_owner();
    test_wide_slot_owner();
    test_packed_chain();
    test_replay();
    test_continuation(false, false);
    test_continuation(true, false);
    test_continuation(false, true);
    test_chain_replay();
    test_position_mismatch();
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return EXIT_FAILURE;
    }
    std::printf("spec pair round tests PASS\n");
    return EXIT_SUCCESS;
}
