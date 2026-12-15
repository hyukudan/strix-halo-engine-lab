// Simulation of the lagged speculative commit (strix/serve/spec_lagged_commit.hpp): the committed token streams of
// the lagged slot/commit state machine equal the synchronous path bitwise over many random rounds, including stops
// mid-window, max-tokens, admit/evict and the lag-bound flush, and the steady state takes no blocking fence wait.
#include "strix/serve/spec_lagged_commit.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using strix::serve::LagBlock;
using strix::serve::LaggedCommitGate;
using strix::serve::LagRoundView;

int failures = 0;

void expect(bool ok, const char* what, unsigned seed) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL seed=%u %s\n", seed, what);
    }
}

std::uint64_t mix(std::uint64_t x) {
    x ^= x >> 33U;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33U;
    x *= 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33U);
}

struct Scenario {
    unsigned seed = 0U, window = 4U, rounds = 400U, bound = 16U;
    bool stops = true, rollback = true, churn = true;
    unsigned max_tokens_lo = 20U, max_tokens_hi = 200U;
};

struct Request {
    unsigned id = 0U, max_tokens = 0U;
};

// Target model: the token at a position and the accepted draft length depend only on the committed prefix.
struct Model {
    unsigned seed, window;
    bool stops;
    [[nodiscard]] unsigned token(unsigned request, unsigned position) const {
        return static_cast<unsigned>(mix((std::uint64_t{seed} << 40U) ^ (std::uint64_t{request} << 20U) ^ position) %
                                     1000U);
    }
    [[nodiscard]] bool stop(unsigned id) const { return stops && id < 7U; }  // ~0.7 % per token
    [[nodiscard]] unsigned accepted(unsigned request, unsigned position) const {
        return static_cast<unsigned>(mix(~(std::uint64_t{request} << 24U) ^ position ^ seed) % window);
    }
};

struct Lane {
    Request request;
    std::vector<unsigned> committed;
    bool done = false;
};

// Admit/evict schedule keyed by the host step: the same in both paths.
struct Event {
    bool admit = false;
    unsigned slot = 0U;
    Request request;
};

std::map<unsigned, std::vector<Event>> schedule(const Scenario& s, unsigned lanes, unsigned& next_id) {
    std::map<unsigned, std::vector<Event>> events;
    if (!s.churn) return events;
    for (unsigned step = 3U; step < s.rounds; step += 1U + static_cast<unsigned>(mix(step ^ s.seed) % 23U)) {
        const auto slot = static_cast<unsigned>(mix(step * 7U + s.seed) % lanes);
        const bool admit = (mix(step + 99U * s.seed) & 1U) != 0U;
        const auto budget = s.max_tokens_lo +
            static_cast<unsigned>(mix(step * 13U ^ s.seed) % (s.max_tokens_hi - s.max_tokens_lo + 1U));
        events[step].push_back({admit, slot, {next_id++, budget}});
    }
    return events;
}

void apply(std::vector<Lane>& lanes, std::vector<std::vector<unsigned>>& out, const Event& e) {
    auto& lane = lanes[e.slot];
    if (!lane.committed.empty() || lane.request.id != 0U) out.push_back(lane.committed);  // evicted or replaced
    if (e.admit) {
        lane = Lane{e.request, {}, false};
    } else {
        lane = Lane{};
        lane.done = true;
    }
}

// Host commit of one lane window: keeps tokens up to the first stop or the budget end.
void commit_window(const Model& m, Lane& lane, const std::vector<unsigned>& window) {
    for (const auto id : window) {
        if (lane.done) return;
        lane.committed.push_back(id);
        if (m.stop(id) || lane.committed.size() >= lane.request.max_tokens) lane.done = true;
    }
}

std::vector<unsigned> device_window(const Model& m, const Request& r, unsigned position) {
    std::vector<unsigned> w;
    const auto keep = m.accepted(r.id, position) + 1U;  // accepted drafts + bonus
    for (unsigned i = 0; i < keep; ++i) w.push_back(m.token(r.id, position + i));
    return w;
}

std::vector<Lane> initial(const Scenario& s, unsigned count, unsigned& next_id) {
    std::vector<Lane> lanes(count);
    for (unsigned i = 0; i < count; ++i)
        lanes[i] = Lane{{next_id++, s.max_tokens_lo + static_cast<unsigned>(mix(i ^ s.seed) % (s.max_tokens_hi -
                                                                                               s.max_tokens_lo + 1U))},
                        {}, false};
    return lanes;
}

std::vector<std::vector<unsigned>> finish(std::vector<Lane>& lanes, std::vector<std::vector<unsigned>> out) {
    for (auto& lane : lanes)
        if (lane.request.id != 0U) out.push_back(lane.committed);
    return out;
}

std::vector<std::vector<unsigned>> run_sync(const Scenario& s, unsigned count) {
    const Model m{s.seed, s.window, s.stops};
    unsigned next_id = 1U;
    auto lanes = initial(s, count, next_id);
    auto events = schedule(s, count, next_id);
    std::vector<std::vector<unsigned>> out;
    for (unsigned step = 0; step < s.rounds; ++step) {
        if (auto it = events.find(step); it != events.end())
            for (const auto& e : it->second) apply(lanes, out, e);
        for (auto& lane : lanes) {
            if (lane.done) continue;
            const auto w = device_window(m, lane.request, static_cast<unsigned>(lane.committed.size()));
            commit_window(m, lane, w);
        }
    }
    return finish(lanes, out);
}

struct LagResult {
    std::vector<std::vector<unsigned>> streams;
    std::uint64_t rounds = 0U, fence_waits = 0U, aborts = 0U;
    std::map<LagBlock, unsigned> blocks;
};

// Lagged path: the device advances each live lane by its own accept decision (device-resident inputs), the host reads
// a round only after the next one is enqueued unless the gate blocks; an overrun window of a lane the host finds
// finished is cancelled (keep 0) when the backend rolls back.
LagResult run_lagged(const Scenario& s, unsigned count) {
    const Model m{s.seed, s.window, s.stops};
    unsigned next_id = 1U;
    auto lanes = initial(s, count, next_id);
    auto events = schedule(s, count, next_id);
    LagResult result;
    LaggedCommitGate gate(true, s.bound);
    struct Round {
        std::vector<std::optional<std::vector<unsigned>>> windows;
    };
    std::array<Round, LaggedCommitGate::kSlots> slots{};
    std::vector<unsigned> device_pos(count, 0U);
    std::vector<bool> device_live(count, true);
    const auto consume = [&](bool blocked) {
        auto& round = slots[gate.consumed(blocked)];
        for (unsigned i = 0; i < count; ++i) {
            if (!round.windows[i]) continue;
            if (lanes[i].done) {  // overrun past a host-detected stop: cancel the whole window
                ++result.aborts;
                device_live[i] = false;
                continue;
            }
            commit_window(m, lanes[i], *round.windows[i]);
            if (lanes[i].done) device_live[i] = false;
        }
    };
    for (unsigned step = 0; step < s.rounds; ++step) {
        const auto it = events.find(step);
        LagRoundView view;
        view.covered = true;
        view.membership_changes = it != events.end();
        view.stop_tokens = s.stops;
        view.rollback = s.rollback;
        view.window_rows = s.window;
        for (const auto& lane : lanes)
            if (!lane.done)
                view.min_tokens_left = std::min(view.min_tokens_left,
                    lane.request.max_tokens - static_cast<unsigned>(lane.committed.size()));
        if (gate.unread() != 0U) {
            const auto block = gate.decide(view);
            if (block != LagBlock::none) {
                ++result.blocks[block];
                while (gate.unread() != 0U) consume(true);
            }
        }
        if (view.membership_changes) {
            for (const auto& e : it->second) {
                apply(lanes, result.streams, e);
                device_live[e.slot] = e.admit;
                device_pos[e.slot] = 0U;
            }
        }
        // Enqueue: device-resident inputs only (device_pos advanced by the device's own prefix).
        auto& round = slots[gate.enqueued()];
        round.windows.assign(count, std::nullopt);
        for (unsigned i = 0; i < count; ++i) {
            if (!device_live[i] || lanes[i].request.id == 0U) continue;
            auto w = device_window(m, lanes[i].request, device_pos[i]);
            device_pos[i] += static_cast<unsigned>(w.size());
            round.windows[i] = std::move(w);
        }
        // Read the older round after the newer one is in flight: its fence has already passed (non-blocking).
        if (gate.unread() > 1U) consume(false);
    }
    while (gate.unread() != 0U) consume(true);
    result.rounds = gate.rounds();
    result.fence_waits = gate.fence_waits();
    result.streams = finish(lanes, result.streams);
    return result;
}

void check(const Scenario& s, unsigned count) {
    const auto sync = run_sync(s, count);
    const auto lag = run_lagged(s, count);
    expect(sync == lag.streams, "committed streams differ from the synchronous path", s.seed);
    if (!s.rollback) expect(lag.aborts == 0U, "overrun without a rollback contract", s.seed);
}

// ---- Lane speculation over the device epoch packet pair ----
//
// Device model of one speculating lane. It follows the packet contract and nothing else: a continuation epoch
// takes its token ids, positions and ring cursor from the carry the epoch before it stored in its own slot
// (never from anything written into the slot the host fills), and an epoch without a carry executes no row.
// The model keeps its committed end and bank parity only to check that what it resolved is what the
// synchronous path would have run. Targets and drafts are functions of the position, so the host and the
// device agree without sharing state.
//
// Recurrent state: one digest per bank (a function of the committed end the state belongs to). An epoch reads
// the bank its header names and stores the digest after its commit into the other bank, also when it kept no
// row (the zero-row commit of exec/device_epoch.hpp). A read that finds another state than the committed one
// counts in stale_reads, so a stale bank fails the test although every completion record is consistent.
// `zero_row_commit = false` models the program that skips the store on a row-less epoch.
//
// `deferred` chooses when an epoch executes: at launch (so epoch t completes, carry included, BEFORE the host
// writes the placeholders of epoch t + 1), or only when the host reads it (so the host's write lands first,
// and the next epoch's inputs are written while this one has not run). Both orders must give the same ids.
constexpr std::uint32_t kEpochVocabulary = 1000U;
constexpr std::uint64_t kNoCarryLimit = ~std::uint64_t{0};
std::uint32_t epoch_target(std::uint32_t seed, std::uint64_t position) {
    std::uint64_t x = (position + 1U) * 0x9e3779b97f4a7c15ULL ^ (std::uint64_t{seed} << 32U);
    x ^= x >> 29U;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 32U;
    return static_cast<std::uint32_t>(x % kEpochVocabulary);
}
std::uint32_t epoch_draft(std::uint32_t seed, std::uint64_t position) {
    const auto target = epoch_target(seed, position);
    return epoch_target(seed ^ 0x55U, position) % 3U == 0U ? (target + 1U) % kEpochVocabulary : target;
}
constexpr std::uint64_t kNoState = 0x5a5a5a5a5a5a5a5aULL;
constexpr std::uint64_t state_digest(std::uint64_t committed_end) {
    return (committed_end + 1U) * 0x9e3779b97f4a7c15ULL;
}
struct EpochDevice {
    std::uint32_t seed = 0, stop_id = kEpochVocabulary;
    std::uint64_t committed_end = 0;
    std::uint32_t parity = 0;
    std::uint64_t bank_state[2]{state_digest(0U), kNoState};
    std::uint64_t stale_reads = 0;
    bool zero_row_commit = true;
    bool deferred = false;
    // The device prepares no continuation once its committed end reaches this (a budget end without a stop).
    std::uint64_t carry_limit = kNoCarryLimit;
    std::vector<std::uint32_t> ring;
    std::deque<std::uint64_t> queued;
    std::uint64_t executed = 0, unfed = 0;

    void launch(strix::exec::DeviceEpochPair& pair, std::uint64_t epoch) {
        queued.push_back(epoch);
        if (!deferred) run_through(pair, epoch);
    }
    // Execute, in stream order, every queued epoch up to `epoch`.
    void run_through(strix::exec::DeviceEpochPair& pair, std::uint64_t epoch) {
        while (!queued.empty() && queued.front() <= epoch) {
            run(pair, queued.front());
            queued.pop_front();
        }
    }
    // The owner truncated the lane by `rows` committed rows and names `bank`, the preserved one, as the bank
    // of the next epoch. Nothing is stored: that bank must still hold the state at the truncated end.
    void roll_back(std::uint64_t rows, std::uint32_t bank) {
        committed_end -= rows;
        parity = bank;
    }
    // The owner restored its checkpoint `rows` committed rows earlier into `bank`.
    void restore(std::uint64_t rows, std::uint32_t bank) {
        roll_back(rows, bank);
        bank_state[bank] = state_digest(committed_end);
    }
    void run(strix::exec::DeviceEpochPair& pair, std::uint64_t epoch) {
        using namespace strix::exec;
        auto& packet = pair.slot[device_epoch_slot(epoch)];
        const auto& h = packet.header;
        expect(h.epoch == epoch && h.gdn_bank_parity == parity, "device epoch reads its own slot and bank", seed);
        if (bank_state[h.gdn_bank_parity] != state_digest(committed_end)) ++stale_reads;
        const bool device_inputs = (h.flags & device_epoch_device_inputs) != 0U;
        const auto& carry = device_epoch_carry_source(pair, epoch);
        // A continuation epoch without a carry for it (the epoch before stopped or prepared nothing) runs no row.
        const bool fed = !device_inputs || device_epoch_carry_error(h, carry) == nullptr;
        if (!fed) ++unfed;
        if (fed) expect(device_epoch_resolved_ring(packet, carry) == ring.size(), "epoch starts at the device ring cursor", seed);
        if (device_inputs) expect(h.output_ring_seq <= ring.size(), "continuation header states the host's ring bound", seed);
        DeviceEpochCompletion record{};
        record.active_rows = h.active_rows;
        std::uint32_t keep = 0;
        bool stop = false;
        for (std::uint32_t r = 0; fed && r < h.active_rows; ++r) {
            const auto position = committed_end + r;
            const auto row = device_epoch_resolved_row(packet, carry, r);
            expect(row.position == position &&
                       row.input_token == (r == 0U ? epoch_target(seed, position) : epoch_draft(seed, position)),
                   "resolved row operands are the synchronous ones", seed);
            if (device_inputs)
                expect(packet.input_tokens[r] == kDeviceEpochDeviceInput && packet.positions[r] >= position,
                       "continuation row is a placeholder at the host position bound", seed);
            if (r != 0U && row.input_token != epoch_target(seed, position)) break;  // rejected draft
            const auto out = epoch_target(seed, position + 1U);
            ring.push_back(out);
            if (out == stop_id) {
                record.stop_rows |= std::uint64_t{1} << keep;
                stop = true;
            }
            ++keep;
            if (stop) break;
        }
        committed_end += keep;
        // Commit into the other bank; the bank this epoch read keeps the state before it.
        if (keep != 0U || zero_row_commit) bank_state[h.gdn_bank_parity ^ 1U] = state_digest(committed_end);
        parity ^= 1U;
        const bool continues = fed && !stop && committed_end < carry_limit;
        // Accept: the next epoch's resolved rows go into THIS slot's carry.
        std::uint64_t positions[kDeviceEpochMaxRows]{};
        std::uint32_t tokens[kDeviceEpochMaxRows]{};
        const std::uint32_t next = continues ? h.active_rows : 0U;
        for (std::uint32_t r = 0; r < next; ++r) {
            positions[r] = committed_end + r;
            tokens[r] = r == 0U ? epoch_target(seed, committed_end) : epoch_draft(seed, committed_end + r);
        }
        expect(write_device_epoch_carry(packet.carry, epoch, ring.size(), {positions, next}, {tokens, next}) == nullptr,
               "device carry", seed);
        record.output_ring_seq = ring.size();
        record.accepted_rows = keep;
        record.next_active_rows = next;
        record.next_width = next == 0U ? 0U : device_epoch_width(next);
        record.gdn_bank_parity = parity;
        record.sequence = packet.completion.sequence;  // the record's fields first ...
        packet.completion = record;
        packet.completion.sequence = epoch + 1U;       // ... the sequence alone, last
        ++executed;
    }
};
struct EpochRun {
    std::vector<std::uint32_t> committed;
    std::uint64_t epochs = 0, continuations = 0, cancelled = 0;
    bool stopped = false;
};
EpochRun run_lane_epochs(std::uint32_t seed, bool lagged, std::uint32_t rows, std::uint32_t max_tokens, bool stops,
                         bool deferred) {
    using namespace strix::exec;
    using namespace strix::serve;
    EpochDevice device;
    device.seed = seed;
    device.deferred = deferred;
    if (stops) device.stop_id = epoch_target(seed, 5U + seed % 40U);
    DeviceEpochPair pair;
    init_device_epoch_pair(pair);
    const DeviceEpochLimits limits{4U, kEpochVocabulary, 1U << 20U};
    LaneEpochContinuation lane(lagged, 1U + seed % 7U, 0x1234U);
    EpochRun run;
    std::uint64_t host_end = 0;
    std::uint32_t host_parity = 0;
    const auto read = [&](bool blocked) {
        device.run_through(pair, lane.oldest());  // the fence (blocked) or the probe: the epoch has completed
        expect(lane.ready(pair), "oldest epoch completed before it is read", seed);
        const auto result = lane.consume(pair, blocked);
        expect(result.error == nullptr, result.error ? result.error : "completion", seed);
        expect(result.slot == device_epoch_slot(result.epoch), "epoch t is read from slot t & 1", seed);
        if (result.cancelled) {
            // A stop id is device-known: the overrun had no carry, so nothing moved and nothing is rolled back.
            expect(result.keep == 0U && result.overrun_rows == 0U && result.ring_begin == result.ring_end && run.stopped &&
                       !lane.rollback().required, "overrun behind a stop keeps nothing", seed);
            ++run.cancelled;
        }
        for (auto at = result.ring_begin; at < result.ring_end; ++at) run.committed.push_back(device.ring[at]);
        host_end += result.keep;
        run.stopped = run.stopped || result.stopped;
    };
    const auto* const pair_bytes = reinterpret_cast<const unsigned char*>(&pair);
    std::vector<unsigned char> before(sizeof(DeviceEpochPair));
    while (!run.stopped && run.committed.size() < max_tokens) {
        LagRoundView view;
        view.covered = true;
        view.stop_tokens = stops;
        view.rollback = true;  // stop ids are device-known: the overrun finds no carry and keeps nothing
        view.window_rows = rows;
        view.min_tokens_left = max_tokens - static_cast<std::uint32_t>(run.committed.size());
        const bool continuation = lane.unread() != 0U && lane.decide(view) == LagBlock::none;
        if (!continuation) {
            while (lane.unread() != 0U) read(true);
            if (run.stopped || run.committed.size() >= max_tokens) break;
        }
        std::uint32_t ids[kDeviceEpochMaxRows]{};
        for (std::uint32_t r = 0; r < rows; ++r)
            ids[r] = r == 0U ? epoch_target(seed, host_end) : epoch_draft(seed, host_end + r);
        LaneEpochWindow window{1U, host_end, rows, rows, {ids, rows}};
        DeviceEpochSelectors selectors;
        selectors.gdn_bank_parity = host_parity;
        std::memcpy(before.data(), pair_bytes, before.size());
        const auto* error = lane.prepare(pair, window, selectors, limits, continuation);
        expect(error == nullptr, error ? error : "prepare", seed);
        for (std::size_t slot = 0; slot < kDeviceEpochSlots; ++slot) {
            const auto offset = slot * sizeof(DeviceEpochPacket) + kDeviceEpochDeviceSectionOffset;
            expect(std::memcmp(before.data() + offset, pair_bytes + offset,
                               sizeof(DeviceEpochPacket) - kDeviceEpochDeviceSectionOffset) == 0,
                   "writing an epoch's inputs stores nothing into a device section", seed);
        }
        const auto launch = lane.launched(pair);
        expect(launch.slot == (launch.epoch & 1U) && launch.width == device_epoch_width(rows) && launch.graph.valid() &&
                   launch.graph == select_device_epoch_graph(0x1234U, launch.epoch, rows) &&
                   launch.continuation == continuation,
               "launch selects the (width, slot) epoch graph", seed);
        device.launch(pair, launch.epoch);
        host_parity ^= 1U;
        ++run.epochs;
        if (continuation) {
            ++run.continuations;
            read(false);  // the epoch before the one just enqueued
        } else if (!lagged || lane.decide(view) != LagBlock::none) {
            read(true);
        }
    }
    while (lane.unread() != 0U) read(true);
    expect(host_end == device.committed_end && lane.ring() == device.ring.size() && run.committed == device.ring,
           "host committed view equals the device state", seed);
    expect(device.executed == run.epochs && device.queued.empty(), "every launched epoch executed once", seed);
    expect(device.unfed == run.cancelled, "exactly the overruns found no carry", seed);
    expect(device.stale_reads == 0U, "every epoch read the bank that holds the committed state", seed);
    return run;
}

// Scripted lane for the cancel / rollback cases: one lane, `rows` rows per window, an eager device.
struct ScriptedLane {
    std::uint32_t seed, rows;
    EpochDevice device;
    strix::exec::DeviceEpochPair pair;
    strix::exec::DeviceEpochLimits limits{4U, kEpochVocabulary, 1U << 20U};
    strix::serve::LaneEpochContinuation lane{true, 64U, 0x77U};
    std::uint64_t host_end = 0;
    std::uint32_t host_parity = 0;
    std::vector<std::uint32_t> committed;

    ScriptedLane(std::uint32_t lane_seed, std::uint32_t lane_rows) : seed(lane_seed), rows(lane_rows) {
        device.seed = lane_seed;
        strix::exec::init_device_epoch_pair(pair);
    }
    [[nodiscard]] const char* prepare(bool continuation) { return prepare(continuation, host_parity); }
    [[nodiscard]] const char* prepare(bool continuation, std::uint32_t bank) {
        std::uint32_t ids[strix::exec::kDeviceEpochMaxRows]{};
        for (std::uint32_t r = 0; r < rows; ++r)
            ids[r] = r == 0U ? epoch_target(seed, host_end) : epoch_draft(seed, host_end + r);
        const strix::serve::LaneEpochWindow window{1U, host_end, rows, rows, {ids, rows}};
        strix::exec::DeviceEpochSelectors selectors;
        selectors.gdn_bank_parity = bank;
        return lane.prepare(pair, window, selectors, limits, continuation);
    }
    void launch(bool continuation) {
        const auto* error = prepare(continuation);
        expect(error == nullptr, error ? error : "prepare", seed);
        device.launch(pair, lane.launched(pair).epoch);
        host_parity ^= 1U;
    }
    // Read the oldest epoch; a kept epoch's ids join the committed stream.
    strix::serve::LaneEpochResult read() {
        const auto result = lane.consume(pair, true);
        if (result.error == nullptr && !result.cancelled) {
            for (auto at = result.ring_begin; at < result.ring_end; ++at) committed.push_back(device.ring[at]);
            host_end += result.keep;
        }
        return result;
    }
    // The committed stream is the synchronous one: output i is the target at position i + 1.
    [[nodiscard]] bool committed_is_synchronous() const {
        if (committed.size() != host_end) return false;
        for (std::size_t i = 0; i < committed.size(); ++i)
            if (committed[i] != epoch_target(seed, i + 1U)) return false;
        return true;
    }
};
bool refused(const char* error, const char* fragment) {
    return error != nullptr && std::string_view(error).find(fragment) != std::string_view::npos;
}
template <class Call>
bool throws_logic_error(Call&& call) {
    try { call(); } catch (const std::logic_error&) { return true; }
    return false;
}

// F5.1: the device ends its budget (no stop id) and prepares no continuation. The epoch already in flight
// behind it is an overrun; a continuation behind that overrun has nothing to continue from and is refused.
void lane_epoch_device_budget_end() {
    for (std::uint32_t seed = 1U; seed <= 40U; ++seed) {
        ScriptedLane t(seed, 1U + seed % 6U);
        t.device.carry_limit = 0U;  // every epoch ends without a continuation
        t.launch(false);
        t.launch(true);             // queued before epoch 0 was read: an overrun
        const auto first = t.read();
        expect(first.error == nullptr && !first.cancelled && first.keep >= 1U && !first.stopped && !first.continues,
               "budget end: the epoch commits and reports no continuation without a stop", seed);
        expect(t.lane.cancelling() && t.lane.unread() == 1U, "the epoch in flight is an overrun", seed);
        expect(refused(t.prepare(true), "behind a cancelled epoch"), "continuation behind a cancelled epoch is refused", seed);
        expect(refused(t.prepare(false), "epoch in flight"), "synchronous epoch waits for the overrun", seed);
        expect(throws_logic_error([&] { (void)t.lane.launched(t.pair); }), "a refused prepare launches nothing", seed);
        const auto overrun = t.read();
        expect(overrun.error == nullptr && overrun.cancelled && overrun.keep == 0U && overrun.overrun_rows == 0U &&
                   overrun.ring_begin == overrun.ring_end && !overrun.continues && !t.lane.rollback().required,
               "device-known overrun keeps nothing and needs no rollback", seed);
        expect(!t.lane.cancelling() && t.device.unfed == 1U, "the overrun found no carry", seed);
        // The lane goes on synchronously from the same state. The row-less overrun was a zero-row commit: the
        // state is in the bank after one more flip, and only that bank may be read.
        t.device.carry_limit = kNoCarryLimit;
        expect(t.host_parity == 0U && t.device.bank_state[0] == state_digest(t.host_end),
               "the row-less overrun committed the state it read into the other bank", seed);
        expect(refused(t.prepare(false, t.host_parity ^ 1U), "committed into"),
               "the epoch after a row-less overrun may not read the bank that overrun read", seed);
        t.launch(false);
        const auto next = t.read();
        expect(next.error == nullptr && !next.cancelled && next.keep >= 1U && t.committed_is_synchronous() &&
                   t.host_end == t.device.committed_end, "the lane continues with the synchronous ids", seed);
        expect(t.device.stale_reads == 0U, "the epoch after a row-less overrun read the committed state", seed);
    }
    // The bank model sees what the completion record cannot: a program that executes no row and also skips
    // the zero-row commit reports a consistent completion (the parity flipped, the state did not), and the
    // next synchronous epoch reads the state of two epochs earlier.
    for (std::uint32_t seed = 1U; seed <= 40U; ++seed) {
        ScriptedLane t(seed, 1U + seed % 6U);
        t.device.carry_limit = 0U;
        t.device.zero_row_commit = false;
        t.launch(false);
        t.launch(true);
        const auto first = t.read(), overrun = t.read();
        expect(first.error == nullptr && overrun.error == nullptr && overrun.cancelled && overrun.overrun_rows == 0U,
               "a skipped zero-row commit still reports a consistent completion", seed);
        expect(t.device.stale_reads == 0U && t.device.bank_state[t.host_parity] != state_digest(t.host_end),
               "the bank the next epoch reads is stale", seed);
        t.device.carry_limit = kNoCarryLimit;
        t.launch(false);
        expect(t.read().error == nullptr && t.device.stale_reads == 1U, "the bank model counts the stale read", seed);
    }
}

// F5.2: host-side stops. The device cannot see them, so the epoch in flight runs and may commit rows.
void lane_epoch_host_cancel() {
    using namespace strix::serve;
    // The gate: a lane with host-side stops lags only on a backend that rolls an overrun back.
    {
        LaggedCommitGate gate(true);
        LagRoundView view;
        view.covered = true;
        view.window_rows = 4U;
        view.min_tokens_left = 100U;
        expect(gate.decide(view) == LagBlock::none, "no stops: lag", 0U);
        view.host_stops = true;
        expect(gate.decide(view) == LagBlock::stop_window, "host stops without overrun rollback block", 0U);
        view.rollback = true;  // cancelling device-known stops does not cover host-side ones
        expect(gate.decide(view) == LagBlock::stop_window, "window cancel does not cover host stops", 0U);
        view.overrun_rollback = true;
        expect(gate.decide(view) == LagBlock::none, "host stops with overrun rollback lag", 0U);
        expect(gate.next_slot() == 0U && gate.enqueued() == 0U && gate.next_slot() == 1U, "next_slot names the enqueue slot", 0U);
    }
    for (std::uint32_t seed = 1U; seed <= 60U; ++seed) {
        const std::uint32_t rows = 1U + seed % 7U;
        // (a) One epoch in flight: the host reads epoch 0, finds a stop string in it, cancels epoch 1.
        {
            ScriptedLane t(seed, rows);
            t.launch(false);
            t.launch(true);
            const auto kept = t.read();
            expect(kept.error == nullptr && !kept.cancelled && kept.continues && kept.keep >= 1U, "epoch 0 is kept", seed);
            t.lane.cancel_in_flight();
            expect(t.lane.cancelling(), "cancel marks the epoch in flight", seed);
            expect(refused(t.prepare(true), "behind a cancelled epoch"), "no continuation behind a host cancel", seed);
            const auto ring_before = t.lane.ring();
            const auto overrun = t.read();
            // The overrun had a carry: it ran, and its anchor row always commits.
            expect(overrun.error == nullptr && overrun.cancelled && overrun.keep == 0U && overrun.overrun_rows >= 1U &&
                       !overrun.stopped && !overrun.continues && overrun.ring_begin == ring_before &&
                       overrun.ring_end == ring_before + overrun.overrun_rows,
                   "host-cancelled overrun is a result that names the rows to discard", seed);
            const auto& pending = t.lane.rollback();
            expect(pending.required && pending.bank_valid && pending.bank == 1U && pending.rows == overrun.overrun_rows &&
                       pending.ring_begin == overrun.ring_begin && pending.ring_end == overrun.ring_end,
                   "rollback names the bank the overrun read and the rows it committed", seed);
            expect(t.device.committed_end == t.host_end + pending.rows && t.device.parity == 0U,
                   "the device is ahead of the host by the overrun", seed);
            expect(refused(t.prepare(false), "rollback is pending"), "no epoch before the rollback is resolved", seed);
            const auto done = t.lane.resume_after_rollback();
            t.device.roll_back(done.rows, done.bank);  // the owner truncates position / KV and keeps the bank
            expect(!t.lane.rollback().required && !t.lane.cancelling(), "rollback resolved", seed);
            expect(refused(t.prepare(false, done.bank ^ 1U), "preserved bank"), "the next epoch must read the preserved bank", seed);
            t.host_parity = done.bank;
            expect(refused(t.prepare(true), "no epoch in flight"), "the epoch after a rollback is synchronous", seed);
            t.launch(false);
            const auto resumed = t.read();
            expect(resumed.error == nullptr && !resumed.cancelled && resumed.keep >= 1U &&
                       resumed.ring_begin == overrun.ring_end, "the ring continues past the discarded entries", seed);
            // The lane lags again after the rollback and still commits the synchronous ids.
            t.launch(false);
            t.launch(true);
            const auto lag_first = t.read(), lag_second = t.read();
            expect(lag_first.error == nullptr && lag_second.error == nullptr && !lag_first.cancelled, "lagging resumes", seed);
            expect(t.committed_is_synchronous() && t.host_end == t.device.committed_end &&
                       t.device.ring.size() == t.committed.size() + done.rows,
                   "committed ids are the synchronous ones; only the overrun entries are dead", seed);
            expect(t.device.stale_reads == 0U, "the preserved bank held the state before the overrun", seed);
        }
        // (b) Two epochs in flight (a client cancel before either was read): both are overruns, and the second
        // committed into the bank the first one read, so the bank cannot serve the rollback.
        {
            ScriptedLane t(seed, rows);
            t.launch(false);
            t.launch(true);
            t.lane.cancel_in_flight();
            const auto first = t.read();
            expect(first.error == nullptr && first.cancelled && first.keep == 0U && first.overrun_rows >= 1U &&
                       t.lane.rollback().required && t.lane.rollback().bank_valid && t.lane.rollback().bank == 0U &&
                       t.lane.cancelling(), "first cancelled epoch: rollback to the bank it read", seed);
            const auto second = t.read();
            expect(second.error == nullptr && second.cancelled && second.keep == 0U, "second cancelled epoch", seed);
            const auto pending = t.lane.rollback();
            expect(pending.required && !pending.bank_valid && pending.rows == first.overrun_rows + second.overrun_rows &&
                       pending.ring_begin == 0U && pending.ring_end == t.device.ring.size(),
                   "a second overrun epoch overwrote the preserved bank", seed);
            expect(throws_logic_error([&] { (void)t.lane.resume_after_rollback(); }), "no resume from an overwritten bank", seed);
            expect(refused(t.prepare(false), "rollback is pending"), "still pending", seed);
            // Recovery: the owner restores its checkpoint (here: the start of the lane), drains, resyncs.
            expect(t.device.bank_state[0] != state_digest(0U) && t.device.bank_state[1] != state_digest(0U),
                   "neither bank holds the state before the overruns", seed);
            t.device.restore(pending.rows, 0U);
            t.host_parity = 0U;
            t.lane.resync(t.device.ring.size());
            expect(!t.lane.rollback().required && !t.lane.cancelling() && t.lane.unread() == 0U && t.lane.next_epoch() == 2U,
                   "resync clears the rollback and keeps the epoch numbering", seed);
            t.launch(false);
            t.launch(true);
            const auto after_first = t.read(), after_second = t.read();
            expect(after_first.error == nullptr && after_second.error == nullptr, "lane runs after the resync", seed);
            expect(t.committed_is_synchronous() && t.host_end == t.device.committed_end, "resynced lane commits the synchronous ids", seed);
            expect(t.device.stale_reads == 0U, "the restored bank is the one the resynced lane reads", seed);
        }
        // (c) Synchronous epochs. Already read: the cancel is a no-op. Still in flight: it is the overrun.
        {
            ScriptedLane t(seed, rows);
            t.launch(false);
            expect(t.read().error == nullptr, "synchronous epoch", seed);
            t.lane.cancel_in_flight();
            expect(!t.lane.cancelling() && !t.lane.rollback().required, "cancel with nothing in flight is a no-op", seed);
            t.launch(false);
            t.lane.cancel_in_flight();
            const auto overrun = t.read();
            expect(overrun.error == nullptr && overrun.cancelled && overrun.keep == 0U && overrun.overrun_rows >= 1U &&
                       t.lane.rollback().required && t.lane.rollback().bank_valid && t.lane.rollback().bank == 1U,
                   "a cancelled synchronous epoch rolls back to the bank it read", seed);
            const auto done = t.lane.resume_after_rollback();
            t.device.roll_back(done.rows, done.bank);
            t.host_parity = done.bank;
            t.launch(false);
            expect(t.read().error == nullptr && t.committed_is_synchronous() && t.host_end == t.device.committed_end &&
                       t.device.stale_reads == 0U, "the lane resumes from the preserved bank", seed);
            expect(throws_logic_error([&] { (void)t.lane.resume_after_rollback(); }), "no rollback to resume twice", seed);
        }
    }
}

// Errors leave the lane faulted until resync(); a device-known overrun that reports rows is such an error.
void lane_epoch_faults() {
    using namespace strix::exec;
    using namespace strix::serve;
    const DeviceEpochLimits limits{2U, kEpochVocabulary, 4096U};
    const std::uint32_t ids[2]{3U, 4U};
    const LaneEpochWindow window{0U, 10U, 2U, 2U, {ids, 2U}};
    // Completion of `epoch` written by hand: record fields, carry header, then the sequence.
    const auto complete = [](DeviceEpochPair& pair, std::uint64_t epoch, std::uint64_t ring_after, std::uint32_t accepted,
                             std::uint32_t next_rows, std::uint32_t bank_after) {
        auto& slot = pair.slot[device_epoch_slot(epoch)];
        std::uint64_t positions[kDeviceEpochMaxRows]{};
        std::uint32_t tokens[kDeviceEpochMaxRows]{};
        expect(write_device_epoch_carry(slot.carry, epoch, ring_after, {positions, next_rows}, {tokens, next_rows}) == nullptr,
               "carry", 0U);
        slot.completion = DeviceEpochCompletion{slot.completion.sequence, ring_after, 0U, 0U, slot.header.active_rows, accepted,
                                                next_rows, device_epoch_width(next_rows), bank_after, {0U, 0U}};
        slot.completion.sequence = epoch + 1U;
    };
    DeviceEpochPair pair;
    std::memset(static_cast<void*>(&pair), 0x5a, sizeof(pair));
    LaneEpochContinuation lane(true);
    expect(refused(lane.prepare(pair, window, {}, limits, false), "not initialised"), "epoch 0 needs an initialised pair", 0U);
    init_device_epoch_pair(pair);
    const DeviceEpochSelectors bank0{0U, 0U, 0U, 0U}, bank1{1U, 0U, 0U, 0U};
    expect(lane.prepare(pair, window, bank0, limits, false) == nullptr, "initialised pair", 0U);
    (void)lane.launched(pair);
    expect(refused(lane.prepare(pair, window, bank0, limits, true), "committed into"),
           "a continuation may not read the bank the epoch in flight reads", 0U);
    expect(lane.prepare(pair, window, bank1, limits, true) == nullptr, "continuation", 0U);
    (void)lane.launched(pair);
    complete(pair, 0U, 1U, 1U, 0U, 1U);  // epoch 0 keeps one row and prepares nothing
    const auto first = lane.consume(pair, true);
    expect(first.error == nullptr && first.keep == 1U && !first.continues && lane.cancelling(), "epoch 0 does not continue", 0U);
    // Epoch 1 had no carry, yet the device reports a committed row: a contract violation, not a rollback.
    complete(pair, 1U, 2U, 1U, 0U, 0U);
    const auto overrun = lane.consume(pair, true);
    expect(refused(overrun.error, "overrun committed rows") && lane.faulted() && !lane.rollback().required,
           "a device-known overrun that commits rows is an error", 0U);
    expect(refused(lane.prepare(pair, window, {}, limits, false), "needs a resync"), "a faulted lane refuses prepare", 0U);
    lane.resync(2U);
    expect(!lane.faulted() && lane.ring() == 2U && lane.prepare(pair, window, {}, limits, false) == nullptr,
           "resync clears the fault", 0U);
    (void)lane.launched(pair);
    // A record whose carry disagrees with it is refused.
    complete(pair, 2U, 3U, 1U, 2U, 1U);
    pair.slot[0].carry.rows = 1U;
    expect(refused(lane.consume(pair, true).error, "carry rows differ") && lane.faulted(), "carry and completion disagree", 0U);
    lane.resync(3U);
    expect(lane.prepare(pair, window, {}, limits, false) == nullptr, "prepare after the second resync", 0U);
    (void)lane.launched(pair);
    expect(!lane.ready(pair), "epoch 3 has not completed", 0U);
    expect(refused(lane.consume(pair, true).error, "not visible") && lane.faulted(), "an invisible completion is an error", 0U);
    expect(lane.unread() == 0U, "the failed read consumed the epoch", 0U);
    lane.resync(3U);
    expect(lane.prepare(pair, window, {}, limits, false) == nullptr, "prepare after the third resync", 0U);
    (void)lane.launched(pair);
    expect(lane.prepare(pair, window, bank1, limits, true) == nullptr, "continuation behind epoch 4", 0U);
    (void)lane.launched(pair);
    complete(pair, 4U, 3U, 0U, 0U, 1U);
    pair.slot[0].completion.status = 32U;
    expect(refused(lane.consume(pair, true).error, "device status") && lane.faulted(), "device status faults the lane", 0U);
    // Every error result requires resync() before any other call: the next read is refused untouched.
    expect(refused(lane.consume(pair, true).error, "needs a resync") && lane.unread() == 1U, "a faulted lane reads nothing more", 0U);
}

void lane_epoch_cases() {
    using namespace strix::exec;
    using namespace strix::serve;
    std::uint64_t continuations = 0, cancelled = 0, epochs = 0;
    for (std::uint32_t seed = 1U; seed <= 240U; ++seed) {
        const std::uint32_t rows = 1U + seed % 9U;
        const std::uint32_t budget = 20U + seed % 90U;
        const bool stops = seed % 3U != 0U;
        const auto sync = run_lane_epochs(seed, false, rows, budget, stops, false);
        // The device completes epoch t before the host prepares t + 1, and only after it: the same ids.
        const auto lag = run_lane_epochs(seed, true, rows, budget, stops, false);
        const auto late = run_lane_epochs(seed, true, rows, budget, stops, true);
        expect(sync.continuations == 0U && sync.cancelled == 0U, "disabled gate never continues", seed);
        expect(sync.stopped == lag.stopped && sync.stopped == late.stopped, "continuation stops where the synchronous run stops", seed);
        // An epoch that overruns the budget is impossible (the gate blocks), so the ids agree up to the stop.
        expect(lag.committed == sync.committed, "continuation commits the synchronous ids (device completes first)", seed);
        expect(late.committed == sync.committed, "continuation commits the synchronous ids (host writes first)", seed);
        expect(late.epochs == lag.epochs && late.continuations == lag.continuations && late.cancelled == lag.cancelled,
               "the write order changes no decision", seed);
        continuations += lag.continuations;
        cancelled += lag.cancelled;
        epochs += lag.epochs;
    }
    expect(continuations != 0U && cancelled != 0U, "continuation and overrun paths both ran", 0U);
    // Protocol refusals.
    {
        DeviceEpochPair pair;
        init_device_epoch_pair(pair);
        const DeviceEpochLimits limits{2U, kEpochVocabulary, 4096U};
        LaneEpochContinuation lane(true);
        const std::uint32_t ids[2]{3U, 4U};
        const LaneEpochWindow window{0U, 10U, 2U, 2U, {ids, 2U}};
        expect(lane.prepare(pair, window, {}, limits, true) != nullptr, "continuation needs an epoch in flight", 0U);
        bool threw = false;
        try { (void)lane.launched(pair); } catch (const std::logic_error&) { threw = true; }
        expect(threw, "launch needs a prepared packet", 0U);
        expect(lane.prepare(pair, window, {}, limits, false) == nullptr, "synchronous prepare", 0U);
        (void)lane.launched(pair);
        expect(!lane.ready(pair), "an epoch without its sequence is not complete", 0U);
        expect(lane.prepare(pair, window, {}, limits, false) != nullptr, "synchronous epoch behind an unread one", 0U);
        expect(lane.prepare(pair, window, {1U, 0U, 0U, 0U}, limits, true) == nullptr, "continuation prepare", 0U);
        expect(pair.slot[1].header.flags == device_epoch_device_inputs && pair.slot[1].positions[0] == 12U &&
                   pair.slot[1].input_tokens[1] == kLagPlaceholderId && pair.slot[1].parent_row[1] == 0U,
               "continuation packet states placeholders at the position bound", 0U);
        (void)lane.launched(pair);
        expect(refused(lane.prepare(pair, window, {}, limits, true), "unread epoch"), "both slots unread: no third epoch", 0U);
        // A completion of another epoch in the slot is an error, not a result.
        pair.slot[0].completion.sequence = 7U;
        expect(lane.consume(pair, true).error != nullptr, "foreign completion is refused", 0U);
        lane.resync(0U);
        expect(lane.unread() == 0U && lane.next_epoch() == 2U, "resync keeps the epoch numbering", 0U);
        expect(lane.prepare(pair, window, {}, limits, false) == nullptr && lane.launched(pair).slot == 0U,
               "epoch after a resync owns slot epoch & 1", 0U);
        const LaneEpochWindow far{0U, 4090U, 8U, 8U, {}};
        LaneEpochContinuation edge(true);
        expect(edge.prepare(pair, far, {}, limits, false) != nullptr, "window ids must cover the rows", 0U);
    }
    lane_epoch_device_budget_end();
    lane_epoch_host_cancel();
    lane_epoch_faults();
    std::printf("lane-epoch continuation: epochs=%llu continuations=%llu cancelled=%llu\n",
                static_cast<unsigned long long>(epochs), static_cast<unsigned long long>(continuations),
                static_cast<unsigned long long>(cancelled));
}

}  // namespace

int main() {
    lane_epoch_cases();
    std::uint64_t total_rounds = 0U, total_aborts = 0U;
    for (unsigned seed = 1U; seed <= 300U; ++seed) {
        Scenario s;
        s.seed = seed;
        s.window = 1U + seed % 8U;
        s.bound = 1U + seed % 32U;
        s.stops = seed % 3U != 0U;
        s.rollback = seed % 5U != 0U;
        s.churn = seed % 4U != 0U;
        s.max_tokens_lo = 1U + seed % 17U;
        check(s, 1U + seed % 9U);
        const auto lag = run_lagged(s, 1U + seed % 9U);
        total_rounds += lag.rounds;
        total_aborts += lag.aborts;
    }
    // Steady state: no stops reachable, no churn, budgets far away: only the lag-bound flush blocks.
    {
        Scenario s;
        s.seed = 77U;
        s.stops = false;
        s.churn = false;
        s.rounds = 2000U;
        s.bound = 1000000U;
        s.max_tokens_lo = s.max_tokens_hi = 1000000U;
        const auto lag = run_lagged(s, 8U);
        expect(run_sync(s, 8U) == lag.streams, "steady-state streams", s.seed);
        // Only the final drain blocks: 0 blocking waits per steady-state round.
        expect(lag.fence_waits == 1U, "steady state took blocking fence waits", s.seed);
        std::printf("steady rounds=%llu spec_fence_waits_per_round=%.4f\n",
                    static_cast<unsigned long long>(lag.rounds),
                    static_cast<double>(lag.fence_waits) / static_cast<double>(lag.rounds));
        s.bound = 50U;
        const auto bounded = run_lagged(s, 8U);
        expect(bounded.blocks.count(LagBlock::lag_bound) == 1U && bounded.blocks.at(LagBlock::lag_bound) == 2000U / 51U,
               "lag-bound flush cadence", s.seed);
    }
    // Stops reachable without a rollback contract: every round blocks (the documented fallback).
    {
        Scenario s;
        s.seed = 5U;
        s.rollback = false;
        s.churn = false;
        const auto lag = run_lagged(s, 4U);
        expect(lag.fence_waits == lag.rounds, "stop window without rollback must block", s.seed);
    }
    // Gate unit cases.
    {
        using strix::serve::lagged_commit_decline;
        static_assert(lagged_commit_decline(true, false, true) == nullptr);
        static_assert(lagged_commit_decline(false, false, true) != nullptr);
        static_assert(lagged_commit_decline(true, true, true) != nullptr);
        static_assert(lagged_commit_decline(true, false, false) != nullptr);
        LaggedCommitGate off(false);
        LagRoundView v;
        v.covered = true;
        expect(off.decide(v) == LagBlock::uncovered, "switch off blocks", 0U);
        LaggedCommitGate gate(true, 4U);
        (void)gate.enqueued();
        v.window_rows = 4U;
        expect(gate.decide(v) == LagBlock::none, "lag allowed", 0U);
        v.min_tokens_left = 4U;
        expect(gate.decide(v) == LagBlock::max_tokens, "max tokens in window", 0U);
        v.min_tokens_left = ~0U;
        v.error = true;
        expect(gate.decide(v) == LagBlock::error, "error blocks", 0U);
        v.error = false;
        v.covered = false;
        expect(gate.decide(v) == LagBlock::uncovered, "uncovered blocks", 0U);
        (void)gate.enqueued();
        v.covered = true;
        expect(gate.decide(v) == LagBlock::lag_bound, "no free slot", 0U);
    }
    // Band-edge proof: when the gate admits a lag, the plan from the host upper bound equals the plan of every
    // possible keep (0..window per unread round and lane) across random committed ends near every band edge.
    {
        using strix::attn::DecodeRequestShape;
        const unsigned edges[] = {strix::attn::kDecodeSplitMinKeys, 2049U, strix::attn::kDecodeShortMaxKeys + 1U,
                                  strix::attn::kDecodeMediumMaxKeys + 1U};
        std::uint64_t admitted = 0U, blocked = 0U, compared = 0U;
        for (unsigned seed = 1U; seed <= 4000U; ++seed) {
            const auto r = mix(seed);
            const unsigned window = 2U + static_cast<unsigned>(r % 7U);  // verify rows 2..8
            const unsigned lanes = 1U + static_cast<unsigned>((r >> 8U) % 8U);
            const unsigned edge = edges[(r >> 16U) % 4U];
            LaggedCommitGate gate(true, 64U);
            const unsigned unread = static_cast<unsigned>((r >> 20U) % 2U);
            for (unsigned u = 0U; u < unread; ++u) (void)gate.enqueued();
            std::vector<unsigned> ends(lanes);
            unsigned committed_max = 0U;
            for (unsigned l = 0U; l < lanes; ++l) {
                const auto off = static_cast<unsigned>(mix(r + l) % 48U);
                ends[l] = edge + off > 24U ? edge + off - 24U : 1U;
                committed_max = std::max(committed_max, ends[l]);
            }
            LagRoundView v;
            v.covered = true;
            v.window_rows = window;
            v.plan_by_band = true;
            v.plan_last_key = committed_max;
            const auto block = gate.decide(v);
            if (block != LagBlock::none) {
                expect(block == LagBlock::band_edge, "band-edge block kind", seed);
                ++blocked;
                continue;
            }
            ++admitted;
            DecodeRequestShape host;
            for (unsigned l = 0U; l < lanes; ++l) host.add(window);
            host.last_key = strix::serve::lag_plan_upper_key(committed_max, unread, window);
            const auto host_plan = strix::attn::plan_decode(host, 4U, host.key_bound(1U << 20U, 0U), 8U, 170U, 16U);
            // Random keeps (0..window) of each unread round per lane; trial 0 keeps none, trial 1 keeps all.
            for (unsigned trial = 0U; trial < 64U; ++trial) {
                DecodeRequestShape dev;
                for (unsigned l = 0U; l < lanes; ++l) {
                    unsigned pos = ends[l];
                    for (unsigned u = 0U; u < unread; ++u)
                        pos += trial == 0U ? 0U : trial == 1U ? window :
                               static_cast<unsigned>(mix(seed * 131U + trial * 17U + l * 7U + u) % (window + 1U));
                    dev.add(window, pos);  // this round verifies `window` rows from the device-kept position
                }
                const auto p = strix::attn::plan_decode(dev, 4U, dev.key_bound(1U << 20U, 0U), 8U, 170U, 16U);
                ++compared;
                expect(dev.context_band() == host.context_band(), "band differs under some keep", seed);
                expect(dev.graph_key() == host.graph_key(), "graph key differs under some keep", seed);
                expect(dev.key_bound(1U << 20U, 0U) == host.key_bound(1U << 20U, 0U), "key bound differs", seed);
                expect(p.splits == host_plan.splits && p.matrix_rows == host_plan.matrix_rows &&
                           p.key_block == host_plan.key_block && p.reason == host_plan.reason &&
                           p.tiles == host_plan.tiles,
                       "plan differs under some keep", seed);
            }
        }
        expect(admitted != 0U && blocked != 0U, "band-edge proof covers both outcomes", 0U);
        std::printf("band-edge proof: admitted=%llu blocked=%llu keep_plans_compared=%llu\n",
                    static_cast<unsigned long long>(admitted), static_cast<unsigned long long>(blocked),
                    static_cast<unsigned long long>(compared));
    }
    std::printf("spec-lagged-commit: rounds=%llu aborts=%llu failures=%d\n",
                static_cast<unsigned long long>(total_rounds), static_cast<unsigned long long>(total_aborts), failures);
    return failures == 0 ? 0 : 1;
}
