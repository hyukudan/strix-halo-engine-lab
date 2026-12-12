// Host tests of the deepseek41 prefill transport lease (deepseek41_prefill_lease.hpp): the decision of a run and the
// ownership ledger with a recorded Channel and communicator. The property under test is the one the device cannot
// show by itself: the communicator and the Channel never progress the transport together, on every path.
#include "strix/deepseek41_prefill_lease.hpp"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace lease = strix::deepseek41::prefill_lease;

int failures = 0;
void expect(bool ok, const char* what, int line) {
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL line %d: %s\n", line, what);
}
#define EXPECT(x) expect((x), #x, __LINE__)
bool same(const char* a, const char* b) { return std::string(a) == b; }

// One transport with one progress owner at a time. The communicator progresses it whenever it exchanges; it has let go
// after release_transport() until its next exchange. A Channel progresses it from an exchange until its drain (or its
// destruction). Violations: the communicator exchanging or relinquishing while a Channel is undrained, and a Channel
// made or exchanging while the communicator has not let go.
struct Transport {
    bool released = false;  // the communicator relinquished and has not progressed since
    int active = 0;         // undrained Channels
    int violations = 0;
    int live_channels = 0, made = 0, destroyed = 0;
    std::uint64_t channel_exchanges = 0, communicator_exchanges = 0;
    std::vector<std::string> log;
};

struct Communicator {
    Transport& t;
    void exchange() {
        if (t.active != 0) ++t.violations;
        t.released = false;
        ++t.communicator_exchanges;
    }
    void release_transport() {
        if (t.active != 0) ++t.violations;
        t.released = true;
        t.log.emplace_back("release");
    }
};

struct Channel {
    Transport& t;
    int id;
    std::uint64_t generation;  // the wire epoch both ranks agreed
    std::uint64_t sent = 0;
    bool drained = true;
    explicit Channel(Transport& transport, std::uint64_t gen = 1U) : t(transport), id(transport.made++), generation(gen) {
        if (!t.released) ++t.violations;  // made only once the communicator has let go
        ++t.live_channels;
        t.log.emplace_back("make");
    }
    Channel(const Channel&) = delete;
    Channel& operator=(const Channel&) = delete;
    ~Channel() {
        --t.live_channels;
        ++t.destroyed;
        if (!drained) --t.active;  // its progress ends with it
        t.log.emplace_back("destroy");
    }
    void exchange() {
        if (!t.released) ++t.violations;
        if (drained) ++t.active;
        drained = false;
        ++sent;
        ++t.channel_exchanges;
    }
    void drain() {
        if (!drained) --t.active;
        drained = true;
        t.log.emplace_back("drain");
    }
};

using Ledger = lease::Ledger<Channel>;

const lease::Binding home{reinterpret_cast<const void*>(0x1000), reinterpret_cast<const void*>(0x2000), 0U};

// One rank whose peer has the same history (every single-ledger test): the peer offers what this rank offers.
template <class Relinquish, class Make>
Channel* acquire_solo(Ledger& ledger, const lease::Decision& decision, Relinquish&& relinquish, Make&& make, const lease::Binding& b = home) {
    const auto mine = ledger.offer(decision, b);
    return ledger.acquire(decision, mine, std::forward<Relinquish>(relinquish), std::forward<Make>(make));
}

// One prefill run as hip_deepseek41_prefill.hip binds it: acquire, the run's exchanges on whichever wire the lease
// gave, drain, the scope's yield. `fail_after` >= 0: an exception after that many exchanges (no drain).
struct RunResult {
    bool leased = false;
    int channel_id = -1;
};
RunResult run(Ledger& ledger, Transport& t, const lease::Decision& decision, int exchanges, int fail_after = -1) {
    Communicator communicator{t};
    RunResult out;
    lease::Scope<Channel> scope(ledger);
    Channel* channel =
        acquire_solo(ledger, decision, [&] { communicator.release_transport(); }, [&](std::uint64_t g) { return std::make_unique<Channel>(t, g); });
    out.leased = channel != nullptr;
    if (channel) out.channel_id = channel->id;
    for (int i = 0; i < exchanges; ++i) {
        if (i == fail_after) throw std::runtime_error("run failed");
        if (channel) channel->exchange();
        else communicator.exchange();
    }
    if (channel) channel->drain();
    scope.drained();
    return out;
}

// The recorder itself: it does flag the two ways of sharing the transport.
void test_witness() {
    {
        Transport t;
        Channel channel(t);  // made while the communicator still holds the transport
        EXPECT(t.violations == 1);
    }
    {
        Transport t;
        Communicator communicator{t};
        communicator.release_transport();
        Channel channel(t);
        channel.exchange();
        EXPECT(t.violations == 0);
        communicator.exchange();  // the communicator progresses under an undrained Channel
        EXPECT(t.violations == 1);
        channel.drain();
        communicator.exchange();
        EXPECT(t.violations == 1);
        channel.exchange();  // the Channel progresses without a new relinquish
        EXPECT(t.violations == 2);
    }
}

void test_resolve() {
    using lease::Request;
    // Off unless requested; persist alone is nothing.
    EXPECT(!lease::resolve(Request{}).requested && !lease::resolve(Request{}).effective);
    EXPECT(same(lease::resolve(Request{}).reason, "off"));
    EXPECT(lease::resolve(Request{false, true, true, false}) == lease::Decision{});
    // The incumbent lease and its declines keep their reasons.
    auto d = lease::resolve(Request{true, false, true, false});
    EXPECT(d.requested && d.effective && !d.persistent && same(d.reason, "draft-channel"));
    d = lease::resolve(Request{true, false, false, false});
    EXPECT(d.requested && !d.effective && same(d.reason, "not-distributed"));
    d = lease::resolve(Request{true, false, true, true});
    EXPECT(d.requested && !d.effective && same(d.reason, "task-transport-ownership"));
    // Persistence changes the form of an effective lease only: the declines are the same.
    d = lease::resolve(Request{true, true, true, false});
    EXPECT(d.effective && d.persistent && same(d.reason, "persistent-channel"));
    d = lease::resolve(Request{true, true, true, true});
    EXPECT(!d.effective && !d.persistent && same(d.reason, "task-transport-ownership"));
    d = lease::resolve(Request{true, true, false, false});
    EXPECT(!d.effective && !d.persistent && same(d.reason, "not-distributed"));
    // A task on one rank names the task, as the lease's message always did.
    d = lease::resolve(Request{true, false, false, true});
    EXPECT(!d.effective && same(d.reason, "task-transport-ownership"));
    static_assert(lease::resolve(Request{true, true, true, false}).persistent);
    static_assert(!lease::resolve(Request{false, true, true, false}).effective);
}

const lease::Decision off = lease::resolve({});
const lease::Decision per_run = lease::resolve({true, false, true, false});
const lease::Decision persistent = lease::resolve({true, true, true, false});
const lease::Decision task_run = lease::resolve({true, true, true, true});

void test_off() {
    Transport t;
    Ledger ledger;
    for (int i = 0; i < 3; ++i) EXPECT(!run(ledger, t, off, 5).leased);
    EXPECT(t.violations == 0 && t.made == 0 && t.communicator_exchanges == 15U && t.channel_exchanges == 0U);
    EXPECT(ledger.counters() == lease::Counters{});
    EXPECT(!ledger.leased() && !ledger.resident());
}

void test_per_run() {
    Transport t;
    Ledger ledger;
    Communicator decode{t};
    for (int i = 0; i < 4; ++i) {
        const auto r = run(ledger, t, per_run, 6);
        EXPECT(r.leased && r.channel_id == i);  // a fresh Channel every run
        EXPECT(!ledger.leased() && !ledger.resident() && t.live_channels == 0);
        decode.exchange();  // decode between runs: the communicator owns the transport again
    }
    EXPECT(t.violations == 0 && t.made == 4 && t.destroyed == 4);
    EXPECT((ledger.counters() == lease::Counters{4U, 4U, 0U, 4U, 4U, 0U, 0U}));
    // The order of one run: the communicator lets go, then the Channel exists, drains, and goes.
    EXPECT(t.log.size() == 16U && t.log[0] == "release" && t.log[1] == "make" && t.log[2] == "drain" && t.log[3] == "destroy");
}

void test_persistent() {
    Transport t;
    Ledger ledger;
    Communicator decode{t};
    for (int i = 0; i < 5; ++i) {
        const auto r = run(ledger, t, persistent, 6);
        EXPECT(r.leased && r.channel_id == 0);  // one Channel for the session
        EXPECT(!ledger.leased() && ledger.resident() && t.live_channels == 1);
        for (int k = 0; k < 3; ++k) decode.exchange();  // the resident Channel is idle: decode progresses alone
    }
    EXPECT(t.violations == 0 && t.made == 1 && t.destroyed == 0);
    EXPECT((ledger.counters() == lease::Counters{5U, 1U, 4U, 5U, 0U, 0U, 0U}));
    EXPECT(t.channel_exchanges == 30U && t.communicator_exchanges == 15U);
    // Every leased run still has the communicator relinquish first, also on a reused Channel.
    int releases = 0;
    for (const auto& e : t.log) releases += e == "release" ? 1 : 0;
    EXPECT(releases == 5);
    ledger.reset();
    EXPECT(!ledger.resident() && t.live_channels == 0 && t.destroyed == 1 && ledger.counters().discards == 1U);
    ledger.reset();  // nothing resident: nothing to do
    EXPECT(ledger.counters().discards == 1U);
}

void test_unclean_end() {
    Transport t;
    Ledger ledger;
    Communicator decode{t};
    EXPECT(run(ledger, t, persistent, 4).channel_id == 0);
    bool threw = false;
    try {
        (void)run(ledger, t, persistent, 4, 2);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    // The failed run's Channel is gone on both forms (its wire state is unknown) and the lease is back.
    EXPECT(threw && !ledger.leased() && !ledger.resident() && t.live_channels == 0);
    decode.exchange();
    EXPECT(t.violations == 0);
    // The next leased run starts a fresh Channel and persists again.
    EXPECT(run(ledger, t, persistent, 4).channel_id == 1);
    EXPECT(run(ledger, t, persistent, 4).channel_id == 1);
    EXPECT((ledger.counters() == lease::Counters{4U, 2U, 2U, 3U, 1U, 0U, 0U}));
    EXPECT(t.violations == 0);
    // A failure before any exchange (the Channel is still drained) discards as well: the run did not complete.
    threw = false;
    try {
        (void)run(ledger, t, persistent, 4, 0);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    EXPECT(threw && !ledger.resident());
    EXPECT(run(ledger, t, persistent, 2).leased);
    decode.exchange();
    EXPECT(t.violations == 0);
}

void test_callbacks_throw() {
    Transport t;
    Ledger ledger;
    Communicator communicator{t};
    // The communicator cannot relinquish (an exchange in flight): nothing is made, nothing is leased.
    bool threw = false;
    try {
        (void)acquire_solo(ledger, persistent, [] { throw std::runtime_error("busy"); }, [&](std::uint64_t g) { return std::make_unique<Channel>(t, g); });
    } catch (const std::runtime_error&) {
        threw = true;
    }
    EXPECT(threw && !ledger.leased() && !ledger.resident() && t.made == 0);
    communicator.exchange();
    EXPECT(t.violations == 0);
    // The Channel cannot be made: not leased either.
    threw = false;
    try {
        (void)acquire_solo(ledger, persistent, [] {}, [](std::uint64_t) -> std::unique_ptr<Channel> { throw std::runtime_error("no slots"); });
    } catch (const std::runtime_error&) {
        threw = true;
    }
    EXPECT(threw && !ledger.leased() && !ledger.resident());
    threw = false;
    try {
        (void)acquire_solo(ledger, persistent, [] {}, [](std::uint64_t) { return std::unique_ptr<Channel>(); });
    } catch (const std::logic_error&) {
        threw = true;
    }
    EXPECT(threw && !ledger.leased());
    EXPECT(ledger.counters() == lease::Counters{});
}

void test_misuse() {
    Transport t;
    Ledger ledger;
    Communicator communicator{t};
    Channel* channel =
        acquire_solo(ledger, persistent, [&] { communicator.release_transport(); }, [&](std::uint64_t g) { return std::make_unique<Channel>(t, g); });
    EXPECT(channel != nullptr && ledger.leased());
    // One lease at a time, and no teardown under a lease.
    bool threw = false;
    try {
        (void)acquire_solo(ledger, persistent, [] {}, [&](std::uint64_t g) { return std::make_unique<Channel>(t, g); });
    } catch (const std::logic_error&) {
        threw = true;
    }
    EXPECT(threw);
    threw = false;
    try {
        (void)ledger.offer(persistent, home);  // no offer under a lease either
    } catch (const std::logic_error&) {
        threw = true;
    }
    EXPECT(threw);
    threw = false;
    try {
        ledger.reset();
    } catch (const std::logic_error&) {
        threw = true;
    }
    EXPECT(threw && ledger.leased() && ledger.resident());
    channel->exchange();
    channel->drain();
    ledger.yield(true);
    ledger.yield(true);  // a second yield is nothing
    EXPECT(!ledger.leased() && ledger.resident() && ledger.counters().yields == 1U);
    EXPECT(t.violations == 0 && t.made == 1);
    // acquire needs this run's offer: none, a consumed one, or one for another form is refused before anything moves.
    for (int k = 0; k < 3; ++k) {
        if (k == 1) {
            (void)ledger.offer(persistent, home);
            ledger.reset();  // a reset between the phases withdraws the offer
        }
        if (k == 2) (void)ledger.offer(per_run, home);
        threw = false;
        try {
            (void)ledger.acquire(persistent, lease::Offer{}, [] {}, [&](std::uint64_t g) { return std::make_unique<Channel>(t, g); });
        } catch (const std::logic_error&) {
            threw = true;
        }
        EXPECT(threw && !ledger.leased());
    }
    // reset_if_idle: never under a lease, and then it drops nothing.
    (void)run(ledger, t, persistent, 1);
    EXPECT(ledger.resident());
    EXPECT(ledger.reset_if_idle() && !ledger.resident());
    channel = acquire_solo(ledger, persistent, [] {}, [&](std::uint64_t g) { return std::make_unique<Channel>(t, g); });
    EXPECT(!ledger.reset_if_idle() && ledger.leased() && ledger.resident());
    ledger.yield(true);
}

// Any interleaving of off / per-run / persistent / task runs, failures and decode exchanges keeps one owner.
void test_mixed_sequences() {
    std::mt19937 rng(4141U);
    for (int trial = 0; trial < 400; ++trial) {
        Transport t;
        Ledger ledger;
        Communicator decode{t};
        std::uint64_t acquires = 0;
        for (int step = 0; step < 40; ++step) {
            const auto pick = rng() % 6U;
            if (pick == 0U) {
                decode.exchange();
                continue;
            }
            const auto& decision = pick == 1U ? off : pick == 2U ? per_run : pick == 3U ? task_run : persistent;
            const int exchanges = static_cast<int>(rng() % 5U);
            const int fail_after = rng() % 7U == 0U ? static_cast<int>(rng() % 5U) : -1;
            const bool resident_before = ledger.resident();
            try {
                const auto r = run(ledger, t, decision, exchanges, fail_after);
                EXPECT(r.leased == decision.effective);
                EXPECT(ledger.resident() == (decision.effective ? decision.persistent : resident_before));
            } catch (const std::runtime_error&) {
                if (decision.effective) EXPECT(!ledger.resident());
            }
            acquires += decision.effective ? 1U : 0U;
            EXPECT(!ledger.leased());
            EXPECT(t.live_channels == (ledger.resident() ? 1 : 0));
        }
        const auto& c = ledger.counters();
        EXPECT(c.acquires == acquires);
        EXPECT(c.creates + c.reuses == c.acquires);
        EXPECT(c.creates == static_cast<std::uint64_t>(t.made));
        EXPECT(c.discards == static_cast<std::uint64_t>(t.destroyed));
        EXPECT(c.creates == c.discards + (ledger.resident() ? 1U : 0U));
        EXPECT(c.yields <= c.acquires);
        EXPECT(t.violations == 0);
    }
}


// ---- two ranks ----

// The pairing rule is one function of the two offers, the same on both ranks.
void test_pair_rule() {
    using lease::Offer;
    std::mt19937 rng(77U);
    for (int i = 0; i < 20000; ++i) {
        const auto r = [&] { return std::uint64_t{rng() % 4U}; };
        const Offer a{r(), r() + 3U, rng() % 2U}, b{r(), r() + 3U, rng() % 2U};
        const auto ab = lease::pair(a, b), ba = lease::pair(b, a);
        EXPECT(ab == ba && same(ab.reason, ba.reason));
        // reuse exactly when both persist and offer one nonzero generation; that generation is kept
        const bool reuse = a.persistent != 0U && b.persistent != 0U && a.resident != 0U && a.resident == b.resident;
        EXPECT(ab.reuse == reuse);
        if (reuse) EXPECT(ab.generation == a.resident && same(ab.reason, "reuse"));
        // otherwise a generation neither rank has used
        else EXPECT(ab.generation > a.latest && ab.generation > b.latest);
        EXPECT(Offer::from_wire(a.wire()) == a);
    }
    EXPECT(same(lease::pair({1U, 1U, 1U}, {0U, 1U, 1U}).reason, "generation-mismatch"));
    EXPECT(same(lease::pair({1U, 1U, 1U}, {1U, 1U, 0U}).reason, "persist-mismatch"));
    EXPECT(same(lease::pair({0U, 0U, 0U}, {0U, 0U, 0U}).reason, "per-run"));
    EXPECT(same(lease::pair({0U, 0U, 1U}, {0U, 0U, 1U}).reason, "first"));
    static_assert(lease::pair({3U, 3U, 1U}, {3U, 5U, 1U}).reuse && lease::pair({3U, 3U, 1U}, {3U, 5U, 1U}).generation == 3U);
}

// Two ranks, each with its own transport recorder and ledger, joined by the offer exchange the prefill makes before
// the transport changes hands. A paired run is one where both Channels carry the same generation and the same
// sequence state (messages sent so far): anything else is the failure the pairing exists to prevent.
struct Rank {
    Transport t;
    Ledger ledger;
    lease::Binding binding = home;
};
struct PairRun {
    bool ok = false;  // both ranks completed and their Channels were paired
    bool reused = false;
    std::uint64_t generation = 0;
};
// fail: 0 none, 1 rank A throws mid-run (B completes and drains: B's Channel stays resident), 2 rank B throws.
PairRun run_pair(Rank& a, Rank& b, const lease::Decision& da, const lease::Decision& db, int exchanges, int fail) {
    PairRun out;
    const auto oa = a.ledger.offer(da, a.binding);
    const auto ob = b.ledger.offer(db, b.binding);
    Communicator ca{a.t}, cb{b.t};
    lease::Scope<Channel> sa(a.ledger), sb(b.ledger);
    Channel* x = a.ledger.acquire(da, ob, [&] { ca.release_transport(); }, [&](std::uint64_t g) { return std::make_unique<Channel>(a.t, g); });
    Channel* y = b.ledger.acquire(db, oa, [&] { cb.release_transport(); }, [&](std::uint64_t g) { return std::make_unique<Channel>(b.t, g); });
    if (!x || !y) return out;
    out.reused = a.ledger.last_pairing().reuse;
    out.generation = x->generation;
    // paired: one generation (the wire epoch) and one sequence position on both sides
    out.ok = x->generation == y->generation && x->sent == y->sent && a.ledger.last_pairing() == b.ledger.last_pairing();
    for (int i = 0; i < exchanges; ++i) {
        if (fail == 1 && i == exchanges / 2) {
            y->exchange();  // B sent; A dies before answering
            y->drain();     // B's run ends (its own deadline / error), drained from its side
            sb.drained();
            return {false, out.reused, out.generation};  // A's scope yields undrained: A discards
        }
        if (fail == 2 && i == exchanges / 2) {
            x->exchange();
            x->drain();
            sa.drained();
            return {false, out.reused, out.generation};
        }
        x->exchange();
        y->exchange();
    }
    x->drain();
    y->drain();
    sa.drained();
    sb.drained();
    return out;
}

void test_two_ranks_one_sided_failure() {
    for (const int fail : {1, 2}) {
        Rank a, b;
        EXPECT(run_pair(a, b, persistent, persistent, 4, 0).ok);
        const auto second = run_pair(a, b, persistent, persistent, 4, 0);
        EXPECT(second.ok && second.reused && second.generation == 1U);
        (void)run_pair(a, b, persistent, persistent, 4, fail);
        // one rank discarded, the other kept a Channel whose sequence ran ahead
        Rank& failed = fail == 1 ? a : b;
        Rank& survivor = fail == 1 ? b : a;
        EXPECT(!failed.ledger.resident() && survivor.ledger.resident());
        // The next run: the survivor offers generation 1, the failed rank none; both make generation 2, paired.
        const auto next = run_pair(a, b, persistent, persistent, 4, 0);
        EXPECT(next.ok && !next.reused && next.generation == 2U);
        EXPECT(same(a.ledger.last_pairing().reason, "generation-mismatch") && survivor.ledger.counters().unpaired == 1U);
        const auto after = run_pair(a, b, persistent, persistent, 4, 0);
        EXPECT(after.ok && after.reused && after.generation == 2U);
        EXPECT(a.t.violations == 0 && b.t.violations == 0);
    }
}

void test_one_sided_lease() {
    for (const bool left : {false, true}) {
        Rank a, b;
        const auto disabled = lease::resolve({false, false, true, false});
        const auto da = left ? persistent : disabled;
        const auto db = left ? disabled : persistent;
        const auto oa = a.ledger.offer(da, a.binding);
        const auto ob = b.ledger.offer(db, b.binding);
        // Both ranks vote while the communicator owns the link. Neither may enter
        // the Channel protocol if its peer is about to send an ordinary message.
        Communicator ca{a.t}, cb{b.t};
        ca.exchange();
        cb.exchange();
        lease::Scope<Channel> sa(a.ledger), sb(b.ledger);
        const auto* x = a.ledger.acquire(da, lease::Offer::from_wire(ob.wire()), [&] { ca.release_transport(); },
                                         [&](std::uint64_t g) { return std::make_unique<Channel>(a.t, g); });
        const auto* y = b.ledger.acquire(db, lease::Offer::from_wire(oa.wire()), [&] { cb.release_transport(); },
                                         [&](std::uint64_t g) { return std::make_unique<Channel>(b.t, g); });
        EXPECT(x == nullptr && y == nullptr);
        EXPECT(!a.t.released && !b.t.released && a.t.made == 0 && b.t.made == 0);
        ca.exchange();
        cb.exchange();
        EXPECT(a.t.violations == 0 && b.t.violations == 0);
    }
}

void test_common_round() {
    using Frame = lease::Offer::Frame;
    for (const auto other : {lease::resolve({false, false, true, false}),
                             lease::resolve({true, true, true, true}), per_run, persistent}) {
        Rank a, b;
        Communicator ca{a.t}, cb{b.t};
        Frame sent{};
        const auto offered_b = b.ledger.offer(other, b.binding);
        const auto peer_a = a.ledger.negotiate(persistent, a.binding, [&](const Frame& mine, Frame& peer) {
            ca.exchange();
            sent = mine;
            peer = offered_b.wire(1U);
        });
        const auto peer_b = b.ledger.negotiate(other, b.binding, [&](const Frame& mine, Frame& peer) {
            cb.exchange();
            EXPECT(mine == offered_b.wire(1U));
            peer = sent;
        });
        EXPECT(a.t.communicator_exchanges == 1U && b.t.communicator_exchanges == 1U);
        EXPECT(peer_a.enabled == other.effective && peer_b.enabled);
        {
            lease::Scope<Channel> sa(a.ledger), sb(b.ledger);
            const auto* x = a.ledger.acquire(persistent, peer_a, [&] { ca.release_transport(); },
                                             [&](std::uint64_t g) { return std::make_unique<Channel>(a.t, g); });
            const auto* y = b.ledger.acquire(other, peer_b, [&] { cb.release_transport(); },
                                             [&](std::uint64_t g) { return std::make_unique<Channel>(b.t, g); });
            EXPECT((x != nullptr) == other.effective && (y != nullptr) == other.effective);
            EXPECT(a.t.released == other.effective && b.t.released == other.effective);
            sa.drained();
            sb.drained();
        }
        // A replay of this rank's first offer is stale on the next run.
        bool refused = false;
        try {
            (void)a.ledger.negotiate(persistent, a.binding, [&](const Frame&, Frame& peer) {
                ca.exchange();
                peer = sent;
            });
        } catch (const std::runtime_error&) { refused = true; }
        EXPECT(refused && !a.ledger.resident() && !a.t.released);
    }
    for (const auto bad : {Frame{}, Frame{lease::Offer::version | 2U, 1U, 0U, 0U},
                           Frame{lease::Offer::version | 3U, 1U, 2U, 1U},
                           Frame{lease::Offer::version | 1U, 1U, 0U, UINT64_MAX}}) {
        bool refused = false;
        try { (void)lease::Offer::from_wire(bad, 1U); } catch (const std::runtime_error&) { refused = true; }
        EXPECT(refused);
    }
}

void test_two_ranks_asymmetric_forms() {
    // Only one rank persists: every run is a fresh pair of Channels; the persisting rank's resident one is never
    // offered against a peer that made a new one.
    Rank a, b;
    std::uint64_t last = 0;
    for (int i = 0; i < 4; ++i) {
        const auto r = run_pair(a, b, persistent, per_run, 3, 0);
        EXPECT(r.ok && !r.reused && r.generation > last);
        EXPECT(same(a.ledger.last_pairing().reason, "persist-mismatch") && !b.ledger.resident());
        last = r.generation;
    }
    // Both persist from here: the first such run still starts fresh (B holds nothing), then they reuse.
    auto r = run_pair(a, b, persistent, persistent, 3, 0);
    EXPECT(r.ok && !r.reused);
    r = run_pair(a, b, persistent, persistent, 3, 0);
    EXPECT(r.ok && r.reused);
}

void test_two_ranks_release_and_rebind() {
    Rank a, b;
    EXPECT(run_pair(a, b, persistent, persistent, 2, 0).ok);
    // One rank releases its Channel (a transport rebuild, teardown of one prefill): the peer is told at the next run
    // (A held nothing to discard, B discards its generation 1).
    a.ledger.reset();
    auto r = run_pair(a, b, persistent, persistent, 2, 0);
    EXPECT(r.ok && !r.reused && b.ledger.counters().unpaired == 1U);
    // The transport or stream under one rank changed: its Channel is never reused on the new binding, and the peer
    // starts fresh with it.
    b.binding.stream = reinterpret_cast<const void*>(0x3000);
    r = run_pair(a, b, persistent, persistent, 2, 0);
    EXPECT(r.ok && !r.reused && b.ledger.counters().rebinds == 1U && a.ledger.counters().unpaired == 1U);
    b.binding.transport = reinterpret_cast<const void*>(0x4000);
    r = run_pair(a, b, persistent, persistent, 2, 0);
    EXPECT(r.ok && !r.reused && b.ledger.counters().rebinds == 2U);
    r = run_pair(a, b, persistent, persistent, 2, 0);
    EXPECT(r.ok && r.reused);
    EXPECT(a.t.violations == 0 && b.t.violations == 0);
}

// Random forms per rank, one-sided failures, resets and rebinds: every run that both ranks enter is paired.
void test_two_ranks_random() {
    std::mt19937 rng(9001U);
    for (int trial = 0; trial < 300; ++trial) {
        Rank a, b;
        for (int step = 0; step < 30; ++step) {
            const auto pick = rng() % 10U;
            if (pick == 0U) { a.ledger.reset(); continue; }
            if (pick == 1U) { b.ledger.reset(); continue; }
            if (pick == 2U) { (rng() % 2U ? a : b).binding.stream = reinterpret_cast<const void*>(std::uintptr_t{0x5000} + rng() % 3U); continue; }
            const auto& da = rng() % 3U == 0U ? per_run : persistent;
            const auto& db = rng() % 3U == 0U ? per_run : persistent;
            const int fail = rng() % 6U == 0U ? 1 + static_cast<int>(rng() % 2U) : 0;
            const auto r = run_pair(a, b, da, db, 4, fail);
            if (fail == 0) EXPECT(r.ok);
            EXPECT(!a.ledger.leased() && !b.ledger.leased());
            EXPECT(a.t.live_channels == (a.ledger.resident() ? 1 : 0) && b.t.live_channels == (b.ledger.resident() ? 1 : 0));
        }
        EXPECT(a.t.violations == 0 && b.t.violations == 0);
    }
}

}  // namespace

int main() {
    test_witness();
    test_resolve();
    test_off();
    test_per_run();
    test_persistent();
    test_unclean_end();
    test_callbacks_throw();
    test_misuse();
    test_mixed_sequences();
    test_pair_rule();
    test_two_ranks_one_sided_failure();
    test_one_sided_lease();
    test_common_round();
    test_two_ranks_asymmetric_forms();
    test_two_ranks_release_and_rebind();
    test_two_ranks_random();
    if (failures != 0) {
        std::fprintf(stderr, "deepseek41 prefill lease tests: %d failure(s)\n", failures);
        return 1;
    }
    std::puts("deepseek41 prefill lease tests: PASS");
    return 0;
}
