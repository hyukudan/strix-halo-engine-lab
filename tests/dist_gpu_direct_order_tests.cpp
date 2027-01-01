// Real Direct worker and LinuxGpuQueue against a scripted ioctl endpoint.
// The HIP stub models event ordering and coherent words, never DMA visibility.
#include "dist_gpu_queue_fixture.hpp"
#include "strix/dist/gpu_direct.hpp"
#include "strix/dist/gpu_direct_copy.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

namespace {
using namespace strix::dist;
using namespace strix::test::gpu_queue;
using namespace std::chrono_literals;

struct Script {
    std::array<Endpoint, 3> endpoints;
    std::array<std::uint64_t, 3> tx_bytes{};
    std::thread::id caller = std::this_thread::get_id();
    unsigned creations = 0, fail_create = 0;
    std::vector<hipEvent_t> producers;
    std::vector<unsigned> polls;
    std::vector<std::uint64_t> retired_at;
    unsigned delay = 0, retries = 0, stopped = 0, heads = 0, early_preposts = 0;
    unsigned first_poll_tx = 0;
    bool newest_first = false;
    std::vector<GpuDirectIdentity> scatters, gathers;
    unsigned tx_submits = 0, rx_retires = 0;
    unsigned step_ioctls = 0, step_sub_ops = 0, total_hot_ioctls = 0;
    bool support_batch_step = false;
    unsigned step_submit_eagain = 0;
    std::atomic<unsigned> queries{0}, caller_queries{0};
    std::atomic<bool> witnessed{false}, hold{false}, unexpected_query{false};
    bool tx_first = true, on_receive = false, fault = false, stall = false, complete_tx = true;
    bool hold_first_scatter = false;
    std::uint64_t* produced = nullptr;
    unsigned depth = 2, recorded = 0, epoch_loads = 0;
    unsigned fused_blocks_per_mp = 4, last_fused_limit = 0;
    bool coherent = false;
    bool unsafe_tx = false;
    std::array<std::weak_ptr<void>, 3> pool_lifetimes;
    std::array<std::vector<std::byte>, 6> arenas;
    GpuDirectOptions options{1, 2};
    std::uint64_t flag() const {
        return __atomic_load_n(static_cast<const std::uint64_t*>(stub_signal), __ATOMIC_ACQUIRE);
    }

    strix::transport::GpuQueueSyscall ioctl(unsigned ring, unsigned long command, void* arg) {
        auto& side = endpoints[ring].side;
        if (command == SGU_IOC_PREPARE_SLOT || command == SGU_IOC_SUBMIT || command == SGU_IOC_RETIRE ||
            command == SGU_IOC_STEP)
            ++total_hot_ioctls;
        if (command == SGU_IOC_EVENT) {
            if (polls.empty()) {
                first_poll_tx = tx_submits;
                // Reverse exchange order but preserve the frame order of each operation.
                if (newest_first) for (auto& endpoint : endpoints) {
                    auto& events = endpoint.side.events;
                    std::stable_sort(events.begin(), events.end(), [](const auto& a, const auto& b) {
                        return a.sequence > b.sequence;
                    });
                }
            }
            polls.push_back(ring);
            if (ring == 1 && delay) { --delay; return {-1, EAGAIN}; }
        } else if (command == SGU_IOC_RETIRE) {
            auto& action = *static_cast<sgu_action*>(arg);
            if (action.direction == SGU_DIRECTION_TX) retired_at.push_back(flag());
            else ++rx_retires;
        } else if (command == SGU_IOC_STOP) ++stopped;
        else if (command == SGU_IOC_SUBMIT && retries) { --retries; return {-1, EAGAIN}; }
        const auto result = side.ioctl(command, arg);
        if (command == SGU_IOC_STEP) {
            ++step_ioctls;
            const auto& step = *static_cast<sgu_step*>(arg);
            step_sub_ops += step.completed;
            for (std::uint32_t k = 0; k < step.completed; ++k) {
                const auto& e = step.ops[k];
                if (e.op == SGU_STEP_OP_RETIRE) {
                    if (e.direction == SGU_DIRECTION_TX) retired_at.push_back(flag());
                    else ++rx_retires;
                } else if (e.op == SGU_STEP_OP_SUBMIT) {
                    auto& op = side.ops.at(e.handle);
                    if (e.direction == SGU_DIRECTION_RX) {
                        if (e.sequence == 2 && !tx_submits) {
                            ++heads;
                            if (!witnessed.load()) ++early_preposts;
                            if (hold_first_scatter && heads == 2) __atomic_store_n(produced, std::uint64_t{1}, __ATOMIC_RELEASE);
                        }
                        if (on_receive) side.complete(op, false);
                    } else {
                        ++tx_submits;
                        tx_bytes[ring] = op.prep.operation.payload_bytes;
                        unsafe_tx |= !witnessed.load();
                        if (tx_first && complete_tx) side.complete(op, false);
                        if (!stall && !on_receive) {
                            for (auto& [key, rx] : side.ops) {
                                if (rx.prep.operation.direction == SGU_DIRECTION_RX && rx.prep.operation.sequence == e.sequence)
                                    side.complete(rx, fault);
                            }
                        }
                        if (!tx_first && complete_tx) side.complete(op, false);
                    }
                }
            }
            return result;
        }
        if (command != SGU_IOC_SUBMIT || result.result) return result;
        const auto& action = *static_cast<sgu_action*>(arg);
        auto& op = side.ops.at(action.handle);
        if (action.direction == SGU_DIRECTION_RX) {
            if (action.sequence == 2 && !tx_submits) {
                ++heads;
                if (!witnessed.load()) ++early_preposts;
                if (hold_first_scatter && heads == 2) __atomic_store_n(produced, std::uint64_t{1}, __ATOMIC_RELEASE);
            }
            if (on_receive) side.complete(op, false);
        } else {
            ++tx_submits;
            tx_bytes[ring] = op.prep.operation.payload_bytes;
            unsafe_tx |= !witnessed.load();
            if (tx_first && complete_tx) side.complete(op, false);
            if (!stall && !on_receive) {
                for (auto& [key, rx] : side.ops) {
                    if (rx.prep.operation.direction == SGU_DIRECTION_RX && rx.prep.operation.sequence == action.sequence)
                        side.complete(rx, fault);
                }
            }
            if (!tx_first && complete_tx) side.complete(op, false);
        }
        return result;
    }
    std::unique_ptr<GpuDirectLinks> open(unsigned rings = 2, std::chrono::milliseconds timeout = 5s);
};
Script* test = nullptr;

std::unique_ptr<GpuDirectLinks> Script::open(unsigned rings, std::chrono::milliseconds timeout) {
    test = this;
    stub_create = [](hipEvent_t* e, unsigned flags) {
        require((flags & hipEventReleaseToSystem) != 0, "missing release to system");
        if (++test->creations == test->fail_create) return hipErrorOutOfMemory;
        *e = new StubEvent{false, flags};
        if (test->creations % 2U) test->producers.push_back(*e);
        return hipSuccess;
    };
    stub_query = [](hipEvent_t event) {
        require(event->recorded, "an unrecorded event was queried");
        if (test->caller == std::this_thread::get_id()) {
            ++test->caller_queries;
            if (test->hold.load()) test->unexpected_query.store(true);
        } else if (std::find(test->producers.begin(), test->producers.end(), event) != test->producers.end()) {
            ++test->queries;
            if (test->hold.load()) return hipErrorNotReady;
            test->witnessed.store(true);
        }
        return hipSuccess;
    };
    std::vector<GpuDirectLink> links;
    for (unsigned j = 0; j < rings; ++j) {
        auto& endpoint = endpoints[j];
        endpoint.side.support_batch_step = support_batch_step;
        endpoint.side.step_submit_eagain = step_submit_eagain;
        endpoint.io.ioctl_call = [this, j](auto cmd, auto* arg) { return ioctl(j, cmd, arg); };
        endpoint.io.ioctl_owned = endpoint.io.ioctl_call;
        auto& tx = arenas[j * 2U];
        auto& rx = arenas[j * 2U + 1U];
        tx.resize(ring_frames * SGU_FRAME_BYTES);
        rx.resize(tx.size());
        endpoint.expected.depth = depth;
        auto pool = Endpoint::pool();
        pool_lifetimes[j] = pool.lifetime;
        links.push_back({std::to_string(j), endpoint.io, endpoint.expected, {tx.data(), rx.data(), std::move(pool), coherent}});
        links.back().cable = j % 2U + 1U;
    }
    options.timeout = timeout;
    return gpu_direct_exchange(std::move(links), options);
}

void exchange(DeviceExchange& direct, std::size_t bytes = 8192, ExchangeDirection dir = ExchangeDirection::both) {
    // The device stub never accesses the payload.
    static std::uint64_t data = 0;
    require(direct.use_direction(dir), "direction unavailable");
    direct.start(nullptr, dir == ExchangeDirection::receive ? nullptr : &data, bytes, {});
    direct.finish(nullptr, dir == ExchangeDirection::send ? nullptr : &data);
}

void sliding_window() {
    for (unsigned depth : {2U, 4U}) for (unsigned count : {2U, 4U, 11U}) {
        Script script;
        script.depth = depth;
        script.tx_first = depth == 2;
        script.newest_first = depth == 4;
        script.support_batch_step = depth == 4;
        auto direct = script.open();
        const auto chunk = direct->capacity() & ~std::size_t{63};
        std::vector<std::byte> data((count - 1U) * chunk + 68U);
        direct->expect_next(8192, 2);
        require(direct->start_window(nullptr, data.data(), data.size(), {11, 12, 13, 14}, 2, 1), "window refused");
        require(script.scatters.size() == std::min(depth, count) && script.gathers.empty(), "initial window");
        direct->finish(nullptr, data.data());
        direct->use_rings(2);
        exchange(*direct);
        direct->quiesce(nullptr);
        require(script.first_poll_tx == 2U * std::min(depth, count) - (count <= depth ? 1U : 0U), "window polled before fill");
        require(!script.unsafe_tx && script.flag() == count + 1U && direct->stats().preposted == 1, "window retirement");
        require(script.scatters.size() == count + 1U && script.gathers.size() == count + 1U, "window count");
        for (unsigned i = 0; i < count; ++i) {
            for (const auto& id : {script.scatters[i], script.gathers[i]})
                require(id.sequence == i + 1U && id.layer == 14U + i && id.plan == 11 && id.request == 12 &&
                        id.tag == 13 && id.bytes == (i + 1U == count ? 68U : chunk), "window wire identity");
        }
    }
    {
        // A wrong inherited guess must consume exactly one dummy round
        // before filling from a nonzero physical slot, even with eager TX retirement.
        ::setenv("STRIX_DIST_GPU_LAZY_TX", "0", 1);
        Script script;
        script.depth = 4;
        auto direct = script.open();
        direct->expect_next(8192, 1);
        exchange(*direct);
        std::vector<std::byte> data(5U * direct->capacity());
        require(direct->start_window(nullptr, data.data(), data.size(), {}, 2, 2), "window after guess");
        direct->finish(nullptr, data.data());
        direct->quiesce(nullptr);
        require(script.flag() == 7 && direct->stats().prepost_misses == 1 &&
                direct->stats().preposted == 2 && script.gathers.back().bytes == direct->capacity(),
                "window after wrong guess or whole-chunk tail");
        ::unsetenv("STRIX_DIST_GPU_LAZY_TX");
    }
    Script script;
    script.fault = true;
    auto direct = script.open();
    std::vector<std::byte> data(3 * direct->capacity());
    bool failed = false;
    try {
        direct->start_window(nullptr, data.data(), data.size(), {}, 2, 2);
        direct->finish(nullptr, data.data());
    } catch (const std::runtime_error&) { failed = true; }
    direct->retire_cancelled();
    require(failed && script.flag() == ~std::uint64_t{0} && script.stopped, "window failure did not stop queues");
}

void splits() {
    // The active order is A, B, A. Check both the peer contract and the
    // bytes handed to SUBMIT, including the 64-byte wire header.
    using Rates = std::array<std::uint32_t, 3>;
    const auto check = [](bool weighted, bool shares, Rates rates, const char* rule, std::array<std::uint64_t, 3> expected,
                          unsigned rings = 3) {
        Script script;
        script.options.weighted = weighted;
        script.options.cable_shares = shares;
        auto direct = script.open(3);
        bool rejected = false;
        try { direct->set_weights(std::span(rates).first(2)); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "partial weight vector accepted");
        direct->set_weights(rates);
        require(direct->parameters().find(rule) != std::string::npos, "incorrect split receipt");
        direct->use_rings(rings);
        exchange(*direct, 65536U - 64U);
        direct->quiesce(nullptr);
        require(script.tx_bytes == expected, "split did not match submitted parts");
        rejected = false;
        try { direct->set_weights(rates); }
        catch (const std::logic_error&) { rejected = true; }
        require(rejected, "rates changed after traffic");
    };
    constexpr Rates mixed{40000, 20000, 40000}, equal{40000, 40000, 40000};
    check(false, false, mixed, "split equal-64B-ceil", {21888, 21888, 21760});
    check(true, false, mixed, "split weighted-64B-floor 40000/20000/40000", {26176, 13120, 26240});
    check(true, false, equal, "split equal-64B-ceil", {21888, 21888, 21760});
    check(true, false, {40000, 20000, 0}, "split weighted-64B-floor 40000/20000/0", {43648, 21888, 0}, 2);
    check(true, false, {40000, 20000, 0}, "split weighted-64B-floor 40000/20000/0", {21888, 21888, 21760});
    check(true, true, mixed, "split active-cable-64B-floor 0/40000 1/20000 0/40000", {21888, 21888, 21760});
    check(true, true, equal, "split active-cable-64B-floor", {16384, 32768, 16384});
    check(true, true, mixed, "split active-cable-64B-floor", {43648, 21888, 0}, 2);
    check(true, true, {}, "split active-cable-64B-floor", {16384, 32768, 16384});
}

void ordering(bool lazy) {
    ::setenv("STRIX_DIST_GPU_LAZY_TX", lazy ? "1" : "0", 1);
    Script script;
    script.delay = 3;
    script.retries = 2;
    auto direct = script.open();
    exchange(*direct);
    direct->quiesce(nullptr);
    require(script.queries == 1 && !script.unsafe_tx, "no-hint TX escaped its event");
    require(script.polls == std::vector<unsigned>({0, 1, 0, 1, 1, 1, 1}), "EVENT over-drain, starvation or landed ring re-poll");
    require(script.retired_at == std::vector<std::uint64_t>({1, 1}), "TX retired before RX release");
    require(script.flag() == 1 && direct->stats().eagain_retries == 2, "wrong publication or retry count");
}

void lazy_and_one_way() {
    ::setenv("STRIX_DIST_GPU_LAZY_TX", "1", 1);
    Script script;
    script.tx_first = false;
    auto direct = script.open(1);
    exchange(*direct);
    direct->quiesce(nullptr);
    require(script.polls.size() == 2 && script.retired_at.size() == 1, "quiesce did not reap lazy TX");
    exchange(*direct, 128, ExchangeDirection::send);
    direct->quiesce(nullptr);
    require(script.flag() == 1 && script.retired_at.size() == 2, "TX-only transfer published RX");
    script.on_receive = true;
    exchange(*direct, 128, ExchangeDirection::receive);
    direct->quiesce(nullptr);
    require(script.flag() == 3 && script.queries == 2, "RX-only transfer witnessed TX or missed release");
    exchange(*direct, 128, ExchangeDirection::send);
    exchange(*direct, 128, ExchangeDirection::send);
    const auto at_finish = script.caller_queries.load();
    direct->quiesce(nullptr);
    require(script.caller_queries == at_finish, "TX-only reuse waited for an old RX event");
    require(script.flag() == 3 && script.queries == 4 && script.rx_retires == 2, "directional slot reuse");
    require(direct->stats().one_way == 4 && !script.unsafe_tx, "one-way TX or statistics");
}

void prepost(bool gap) {
    ::setenv("STRIX_DIST_GPU_GAP_PREPOST", gap ? "1" : "0", 1);
    Script script;
    // The first scatter will never signal unless the worker submits both
    // following receives before waiting for the producer record.
    script.hold_first_scatter = gap;
    auto direct = script.open();
    direct->expect_next(8192, 2);
    exchange(*direct);
    direct->expect_next(128, 1);
    exchange(*direct);
    exchange(*direct, 128);
    direct->quiesce(nullptr);
    require(script.heads == 2 && script.early_preposts == (gap ? 2U : 0U), "next RX placement");
    require(!script.unsafe_tx && script.queries == 3, "unwitnessed duplex TX");
    require(direct->stats().preposted == 2 && !direct->stats().prepost_misses, "prepost not consumed");
    require(script.rx_retires == 2, "narrowing a prepost stranded the old second ring");
    direct->expect_next(128, 1);
    exchange(*direct, 128);
    direct->quiesce(nullptr);
    require(direct->stats().exchanges == 5 && script.retired_at.size() == 7, "final prepost or lazy TX leaked");
}

void batches() {
    Script script;
    auto direct = script.open(1);
    exchange(*direct, 324U * 1024U);
    direct->quiesce(nullptr);
    require(script.polls.size() == 4 && script.retired_at == std::vector<std::uint64_t>{1},
            "partial EVENT counted as completion or drained past the last batch");
}

void contention() {
    Script script;
    auto direct = script.open(1);
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> trace(std::tmpfile(), &std::fclose);
    require(trace != nullptr, "trace file");
    direct->set_trace(trace.get());
    script.hold = true;
    exchange(*direct, 65536);
    std::jthread release([&] {
        const auto deadline = std::chrono::steady_clock::now() + 2s;
        while (script.queries.load() < 500 && std::chrono::steady_clock::now() < deadline)
            (void)direct->stats();
        script.hold = false;
    });
    direct->quiesce(nullptr);
    release.join();
    require(!script.unexpected_query && script.caller_queries && script.queries >= 500, "caller contended with worker");
    bool refused = false;
    try { direct->set_trace(nullptr); } catch (const std::logic_error&) { refused = true; }
    require(refused, "late replacement of live events");
    direct.reset();
}

void bootstrap_and_diagnose() {
    Script script;
    auto direct = script.open(1);
    bool rejected = false;
    try { (void)direct->hello({std::string("ok\0no", 5)}, 1s); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected && !script.tx_submits, "embedded NUL sent on HELLO");
    script.arenas[1][0] = std::byte{'X'};
    script.arenas[1][2] = std::byte{'Y'};
    rejected = false;
    try { (void)direct->hello({"ok"}, 1s); }
    catch (const std::runtime_error& e) { rejected = std::string(e.what()).find("padding") != std::string::npos; }
    require(rejected, "ignored bytes after HELLO terminator");
    script.arenas[1][2] = std::byte{0};
    require(direct->hello({"ok"}, 1s) == std::vector<std::string>{"X"}, "zero padded HELLO");
    for (unsigned i = 1; i <= 2; ++i) {
        script.fail_create = script.creations + i;
        rejected = false;
        try { (void)direct->diagnose(4096); }
        catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "partial diagnostic creation");
    }
    script.fail_create = 0;
    require(!direct->diagnose(4096).empty(), "diagnostics after partial setup failure");
}

void failures() {
    for (const auto* key : {"STRIX_DIST_GPU_AWAKE_CPUS", "STRIX_DIST_GPU_SPIN_US", "STRIX_DIST_GPU_BLOCK_WAIT",
                            "STRIX_DIST_GPU_RX_LEAD_US", "STRIX_DIST_GPU_EVENT_WITNESS"}) {
        ::setenv(key, std::string_view(key) == "STRIX_DIST_GPU_EVENT_WITNESS" ? "0" : "1,bad", 1);
        Script script;
        bool rejected = false;
        try { auto direct = script.open(1); } catch (const std::invalid_argument&) { rejected = true; }
        ::unsetenv(key);
        require(rejected && !script.creations, "unsafe policy accepted");
    }
    for (unsigned i = 1; i <= 4; ++i) {
        Script script;
        script.fail_create = i;
        bool rejected = false;
        try { auto direct = script.open(1); } catch (const std::runtime_error&) { rejected = true; }
        require(rejected && script.stopped, "partial event creation leaked its queue");
    }
    {
        Script script;
        auto direct = script.open(1);
        script.hold = true;
        exchange(*direct);
        const auto deadline = std::chrono::steady_clock::now() + 1s;
        while (!script.queries && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
        direct->signal_cancel("test cancellation");
        direct->retire_cancelled();
        script.hold = false;
        require(script.stopped && !script.tx_submits && script.flag() == UINT64_MAX && direct->failure() == "test cancellation",
                "producer cancellation did not wake and retire");
    }
    for (bool stall : {true, false}) {
        Script script;
        script.fault = !stall;
        script.stall = stall;
        auto direct = script.open(1, 100ms);
        bool rejected = false;
        try { exchange(*direct); direct->quiesce(nullptr); } catch (const std::exception&) { rejected = true; }
        direct->retire_cancelled();
        require(rejected && script.flag() == UINT64_MAX && !direct->failure().empty(), "deadline or terminal error failed open");
    }
}

// A recorded round: one worker job per epoch on uncached arenas. The worker
// makes no HIP query, and the way back to eager exchanges retires every RX.
void replay() {
    ::setenv("STRIX_DIST_GPU_LAZY_TX", "1", 1);
    ::setenv("STRIX_DIST_GPU_GAP_PREPOST", "0", 1);
    ::setenv("STRIX_DIST_GPU_FUSED_PAIR", "0", 1);
    StubStream stream;
    {
        Script cached;
        cached.depth = 4;
        auto direct = cached.open(1);
        require(!direct->replay(&stream), "a cached arena admitted a replay without its producer event");
    }
    {
        Script shallow;
        shallow.coherent = true;
        auto two = shallow.open(1);
        require(!two->replay(&stream), "replay admitted without the four-slot ring");
    }
    Script script;
    script.depth = 4;
    script.coherent = true;
    auto direct = script.open(1);
    exchange(*direct);
    auto* graph = direct->replay(&stream);
    require(graph && direct->replay(&stream) == graph && !direct->replay(nullptr), "replay binding");
    constexpr std::size_t messages = 4;
    static std::uint64_t data[1024];
    DeviceReplay::Round round;
    require(graph->replay_phase() == 1U && script.queries == 1, "entry from eager");
    graph->begin_replay(round, messages);
    for (std::uint32_t i = 0; i < messages; ++i) graph->record_exchange(round, data, data, sizeof data, 1, {1, 0, 2, i}, {});
    require(script.epoch_loads == 1 && script.recorded == messages && script.produced, "recorded nodes");
    bool refused = false;
    try { graph->record_exchange(round, data, data, 100, 1, {}, {}); } catch (const std::invalid_argument&) { refused = true; }
    require(refused, "unaligned replay payload");
    round.shapes->pop_back();
    require(!graph->prepare_replay(round, messages), "short recording prepared");
    graph->record_exchange(round, data, data, sizeof data, 1, {1, 0, 2, 3}, {});
    // Two epochs run ahead of the device, then the device produces in order
    // and consumes each message only after the worker has published it.
    std::uint64_t sequence = 1;
    for (unsigned pass = 0; pass < 2; ++pass) {
        for (unsigned epoch = 0; epoch < 2; ++epoch) {
            require(graph->prepare_replay(round, messages), "replay epoch refused");
            graph->submit_replay(round);
        }
        for (unsigned i = 0; i < 2U * messages; ++i) {
            __atomic_store_n(script.produced, ++sequence, __ATOMIC_RELEASE);
            const auto deadline = std::chrono::steady_clock::now() + 5s;
            while (script.flag() < sequence && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
            require(script.flag() == sequence, "replay message was not published in order");
        }
    }
    require(graph->replay_phase() == 1U, "whole epochs keep the phase");
    direct->quiesce(&stream);
    const auto stats = direct->stats();
    require(script.queries == 1 && script.tx_submits == 17 && stats.exchanges == 17, "replay queried an event or lost a message");
    require(stats.preposted == 12 && !stats.prepost_misses && stats.bytes_rx == 17U * sizeof data, "replay preposts or bytes");
    require(stats.ring_bytes[0] >= 17U * sizeof data && !stats.ring_bytes[1], "ring byte account");
    require(script.rx_retires == 17 && script.retired_at.size() == 17, "replay stranded an operation");
    // Back to eager: the slot holds no replay receive and the event rule returns.
    exchange(*direct);
    direct->quiesce(nullptr);
    require(script.queries == 2 && direct->stats().exchanges == 18 && script.flag() == 18, "eager after replay");
    require(!graph->prepare_replay(round, messages), "a recording was replayed on another ring phase");
    require(script.last_fused_limit == 0U, "fused pair off passed nonzero limit");
    ::unsetenv("STRIX_DIST_GPU_FUSED_PAIR");
}

void fused_limit_occupancy() {
    StubStream stream;
    static std::uint64_t data[1024];
    ::unsetenv("STRIX_DIST_GPU_FUSED_PAIR");
    for (const unsigned per_mp : {8U, 0U}) {
        Script script;
        script.depth = 4;
        script.coherent = true;
        script.fused_blocks_per_mp = per_mp;
        auto direct = script.open(1);
        auto* graph = direct->replay(&stream);
        require(graph != nullptr, "replay binding for fused limit");
        DeviceReplay::Round round;
        graph->begin_replay(round, 1U);
        graph->record_exchange(round, data, data, sizeof data, 1U, {1, 0, 2, 0}, {});
        // Default-on fused pair multiplies stub hipDeviceAttributeMultiprocessorCount (40) by active blocks.
        require(script.last_fused_limit == 40U * per_mp, "fused limit did not multiply multiprocessors by active blocks");
    }
    ::setenv("STRIX_DIST_GPU_FUSED_PAIR", "0", 1);
    {
        Script script;
        script.depth = 4;
        script.coherent = true;
        script.fused_blocks_per_mp = 8U;
        auto direct = script.open(1);
        auto* graph = direct->replay(&stream);
        require(graph != nullptr, "replay binding for fused limit off");
        DeviceReplay::Round round;
        graph->begin_replay(round, 1U);
        graph->record_exchange(round, data, data, sizeof data, 1U, {1, 0, 2, 0}, {});
        require(script.last_fused_limit == 0U, "explicit STRIX_DIST_GPU_FUSED_PAIR=0 did not disable fusion");
    }
    ::unsetenv("STRIX_DIST_GPU_FUSED_PAIR");
}

void dummy_failure_does_not_leak_dmabuf() {
    ::setenv("STRIX_DIST_GPU_LAZY_TX", "1", 1);
    ::setenv("STRIX_DIST_GPU_GAP_PREPOST", "0", 1);
    ::setenv("STRIX_DIST_GPU_FUSED_PAIR", "0", 1);
    Script script;
    {
        auto direct = script.open(1, 50ms);
        // Leave lazy TX pending in slot 0 while RX completes; exchange 1 uses slot 1 and preposts exchange 2 (slot 0).
        script.on_receive = true;
        script.complete_tx = false;
        direct->expect_next(128, 1);
        exchange(*direct, 128);
        direct->expect_next(128, 1);
        exchange(*direct, 128);
        // quiesce() invokes dummy() for preposted exchange 2 (slot 0); begin()->drain_tx(0) throws after hipMemsetAsync.
        bool threw = false;
        try {
            direct->quiesce(nullptr);
        } catch (const std::exception&) {
            threw = true;
        }
        require(threw, "dummy begin() drain_tx failure did not throw");
    }
    // Teardown must NOT falsely quarantine the DMA-BUF pool when dummy() threw before scatter.
    require(script.pool_lifetimes[0].expired(), "dummy() failure leaked DMA-BUF pool / queue");
}

void warmup_collective() {
    ::setenv("STRIX_DIST_GPU_LAZY_TX", "1", 1);
    ::setenv("STRIX_DIST_GPU_GAP_PREPOST", "0", 1);
    ::setenv("STRIX_DIST_GPU_FUSED_PAIR", "0", 1);
    Script script;
    auto direct = script.open(2);
    direct->warmup();
    // Warmup exercised both rings, retired RX/TX, and left sequence/stats/flag pristine for steady state.
    require(script.tx_submits == 2U && script.rx_retires == 2U && script.retired_at.size() == 2U, "warmup did not exercise all rings");
    require(script.flag() == 0U && direct->stats().exchanges == 0U && direct->stats().bytes == 0U, "warmup leaked flag or stats");
    // Trace attachment must still be accepted after setup warmup (next_ remains 0).
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> trace(std::tmpfile(), &std::fclose);
    require(trace != nullptr, "trace file");
    direct->set_trace(trace.get());
    const unsigned creations_after_setup = script.creations;
    direct->expect_next(8192, 2);
    exchange(*direct, 8192);
    // Trigger a prepost miss: dummy() must reuse buffers preallocated by warmup() without lazy event creation.
    exchange(*direct, 128);
    direct->quiesce(nullptr);
    require(script.creations == creations_after_setup, "post-warmup prepost miss lazily allocated dummy resources");
    require(direct->stats().prepost_misses == 1U && direct->stats().exchanges == 3U && !script.unsafe_tx,
            "post-warmup exchange and prepost-miss recovery failed");
    bool rejected = false;
    try { direct->warmup(); } catch (const std::logic_error&) { rejected = true; }
    require(rejected, "warmup must refuse after the first exchange");
}

void batch_step_coalescing() {
    ::setenv("STRIX_DIST_GPU_LAZY_TX", "1", 1);
    ::setenv("STRIX_DIST_GPU_GAP_PREPOST", "0", 1);
    ::unsetenv("STRIX_DIST_GPU_BATCH_STEP");

    // 1. Legacy driver without SGU_CAP_BATCH_STEP: zero SGU_IOC_STEP calls, exact fallback.
    unsigned legacy_hot = 0;
    {
        Script script;
        script.support_batch_step = false;
        auto direct = script.open(2);
        direct->expect_next(8192, 2);
        exchange(*direct, 8192);
        direct->expect_next(128, 1);
        exchange(*direct, 8192);
        exchange(*direct, 128);
        direct->quiesce(nullptr);
        require(script.step_ioctls == 0U && direct->stats().batched_steps == 0U, "legacy driver must not issue SGU_IOC_STEP");
        require(script.rx_retires == 2U && !script.unsafe_tx, "legacy fallback lost RX retire or witness");
        legacy_hot = script.total_hot_ioctls;
    }

    // 2. Driver advertising SGU_CAP_BATCH_STEP: coalesces RETIRE + PREPARE_SLOT + SUBMIT into SGU_IOC_STEP,
    //    cutting hot submit/retire ioctls by >2x while preserving exact witness, narrowing and partial-EAGAIN retry.
    {
        Script script;
        script.support_batch_step = true;
        script.step_submit_eagain = 2; // inject EAGAIN mid-batch on both rings
        auto direct = script.open(2);
        require(direct->hello({"ok", "ok"}, 1s) == std::vector<std::string>{"", ""}, "batched bootstrap HELLO failed");
        require(script.step_ioctls >= 2U && script.rx_retires == 2U, "batched bootstrap HELLO did not use SGU_IOC_STEP or retire RX");
        // Reset bootstrap counters before steady-state exchanges (bootstrap uses hipMemcpyAsync, not producer events).
        script.rx_retires = 0;
        script.unsafe_tx = false;
        direct->expect_next(8192, 2);
        exchange(*direct, 8192);
        direct->expect_next(128, 1);
        exchange(*direct, 8192);
        exchange(*direct, 128);
        direct->quiesce(nullptr);
        const auto st = direct->stats();
        require(script.step_ioctls > 0U && st.batched_steps > 0U, "SGU_IOC_STEP not used when advertised");
        require(st.eagain_retries == 4U, "mid-batch EAGAIN retries were not counted or retried cleanly");
        require(script.rx_retires == 2U && !script.unsafe_tx && st.preposted == 2U && !st.prepost_misses,
                "batched step broke prepost narrowing, RX retire, or producer witness");
        require(script.step_sub_ops > script.step_ioctls, "batched steps did not coalesce multiple sub-ops");
    }

    // 3. Steady-state hot-path syscall count comparison (no injected retries): batched must use strictly fewer ioctls.
    {
        Script script;
        script.support_batch_step = true;
        auto direct = script.open(2);
        direct->expect_next(8192, 2);
        exchange(*direct, 8192);
        direct->expect_next(128, 1);
        exchange(*direct, 8192);
        exchange(*direct, 128);
        direct->quiesce(nullptr);
        require(script.total_hot_ioctls * 2U <= legacy_hot,
                "SGU_IOC_STEP did not cut hot prepare/submit/retire ioctl count by at least 2x");
    }

    // 4. Rollback flag STRIX_DIST_GPU_BATCH_STEP=0 forces legacy individual ioctls even when driver advertises SGU_CAP_BATCH_STEP.
    ::setenv("STRIX_DIST_GPU_BATCH_STEP", "0", 1);
    {
        Script script;
        script.support_batch_step = true;
        auto direct = script.open(2);
        direct->expect_next(8192, 2);
        exchange(*direct, 8192);
        exchange(*direct, 8192);
        direct->quiesce(nullptr);
        require(script.step_ioctls == 0U && direct->stats().batched_steps == 0U,
                "STRIX_DIST_GPU_BATCH_STEP=0 did not disable SGU_IOC_STEP");
    }
    ::unsetenv("STRIX_DIST_GPU_BATCH_STEP");

    // 5. Replay path with SGU_CAP_BATCH_STEP coalesces early prepost + TX prepare/submit cleanly.
    {
        StubStream stream;
        static std::uint64_t data[1024];
        Script script;
        script.depth = 4;
        script.coherent = true;
        script.support_batch_step = true;
        auto direct = script.open(1);
        auto* graph = direct->replay(&stream);
        require(graph != nullptr, "replay binding under batch_step");
        DeviceReplay::Round round;
        graph->begin_replay(round, 4U);
        for (std::uint32_t i = 0; i < 4U; ++i) graph->record_exchange(round, data, data, sizeof data, 1U, {1, 0, 2, i}, {});
        require(graph->prepare_replay(round, 4U), "replay prepare under batch_step");
        graph->submit_replay(round);
        for (std::uint64_t seq = 1; seq <= 4U; ++seq) {
            __atomic_store_n(script.produced, seq, __ATOMIC_RELEASE);
            const auto deadline = std::chrono::steady_clock::now() + 5s;
            while (script.flag() < seq && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
            require(script.flag() == seq, "batched replay message not published in order");
        }
        direct->quiesce(&stream);
        require(direct->stats().batched_steps >= 8U && script.rx_retires == 4U && script.retired_at.size() == 4U,
                "batched replay missed step coalescing or operation retirement");
    }
}
} // namespace

namespace strix::dist {
void enqueue_direct_epoch(std::uint64_t*, const std::uint64_t*, hipStream_t) { ++::test->epoch_loads; }
unsigned direct_replay_fused_blocks_per_mp() noexcept { return ::test ? ::test->fused_blocks_per_mp : 0U; }
void enqueue_direct_pair(const GpuDirectParts&, const GpuDirectParts&, const void*, void*, GpuDirectIdentity, GpuDirectScratch*,
                         std::uint64_t* produced, const std::uint64_t*, GpuDirectError*, GpuReplayView, hipStream_t,
                         const std::function<void()>& independent, unsigned int fused_limit) {
    ::test->produced = produced;
    ::test->last_fused_limit = fused_limit;
    ++::test->recorded;
    if (independent) independent();
}
void enqueue_scatter(const GpuDirectParts&, const void*, const GpuDirectIdentity& id, GpuDirectScratch*, std::uint64_t* produced,
                     hipStream_t, GpuDirectScatterFence) {
    ::test->scatters.push_back(id);
    ::test->witnessed = false;
    if (::test->hold_first_scatter && id.sequence == 1) { ::test->produced = produced; return; }
    __atomic_store_n(produced, id.sequence, __ATOMIC_RELEASE);
}
void enqueue_gather(const GpuDirectParts&, void*, const GpuDirectIdentity& id, GpuDirectScratch*, const std::uint64_t*,
                    GpuDirectError*, hipStream_t) { ::test->gathers.push_back(id); }
void enqueue_read_test(const void*, void*, std::size_t, int, unsigned, void*, hipStream_t) {}
const char* gpu_direct_error_text(std::uint32_t) noexcept { return "test error"; }
} // namespace strix::dist

int main() {
    ::setenv("STRIX_DIST_GPU_PREPOST", "1", 1);
    ::setenv("STRIX_DIST_GPU_BLOCK_WAIT", "65536", 1);
    sliding_window();
    splits();
    ordering(true);
    ordering(false);
    batches();
    lazy_and_one_way();
    prepost(false);
    prepost(true);
    contention();
    bootstrap_and_diagnose();
    failures();
    replay();
    fused_limit_occupancy();
    dummy_failure_does_not_leak_dmabuf();
    warmup_collective();
    batch_step_coalescing();
}
