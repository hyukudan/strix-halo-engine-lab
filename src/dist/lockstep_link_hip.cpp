#include "strix/dist/lockstep_link_hip.hpp"
#include "../xport/tp_gather_hip.hpp"
#include "strix/serve/pair_forward_graph.hpp"
#include "../xport/channel_device.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <thread>

namespace strix::dist::lockstep {
namespace tp = xport::tp_gather;

namespace {
// The control connection is independent of the DMA queues. While a
// graph owns those queues, exchange short, checked heartbeats to limit
// idle intervals on the connection. No payload, GPU wait or model state
// depends on these messages. A control or drain boundary joins both ends
// before reusing the ordered host transport.
class ControlPulse {
public:
    explicit ControlPulse(Communicator& comm) : comm_(comm) {}
    ~ControlPulse() { stop(); }
    void configure(unsigned us) {
        if (worker_.joinable() || (us && !comm_.device_exchange()))
            throw std::invalid_argument("control pulses need an idle GPU-direct link");
        period_ = std::chrono::microseconds(us);
    }
    void start() {
        if (!period_.count() || worker_.joinable()) return;
        stop_.store(false, std::memory_order_relaxed);
        worker_ = std::thread([this] {
            try { run(); }
            catch (...) {
                failed_.store(true, std::memory_order_release);
                comm_.signal_cancel("GPU-direct control pulse failed");
            }
        });
    }
    void stop() noexcept {
        if (!worker_.joinable()) return;
        stop_.store(true, std::memory_order_release);
        worker_.join();
    }
    void check() const {
        if (failed_.load(std::memory_order_acquire)) throw std::runtime_error("GPU-direct control pulse failed");
    }
    std::uint64_t count() const noexcept { return count_.load(std::memory_order_relaxed); }

private:
    void run() {
        using Clock = std::chrono::steady_clock;
        std::uint64_t sequence = 0;
        for (;;) {
            const auto deadline = Clock::now() + period_;
            std::array<std::uint64_t, 8> out{0x4c535050U, ++sequence, std::uint64_t(stop_.load(std::memory_order_acquire))};
            decltype(out) in{};
            comm_.transport().exchange_eager(std::as_bytes(std::span(out)), std::as_writable_bytes(std::span(in)), sizeof out);
            if (in[0] != out[0] || in[1] != sequence || in[2] > 1U)
                throw std::runtime_error("unexpected control pulse");
            if (in[2] || out[2]) break;
            while (!stop_.load(std::memory_order_acquire) && Clock::now() < deadline) {
#if defined(__x86_64__)
                __builtin_ia32_pause();
#endif
            }
        }
        count_.fetch_add(sequence, std::memory_order_relaxed);
    }
    Communicator& comm_;
    std::chrono::microseconds period_{0};
    std::atomic<bool> stop_{false}, failed_{false};
    std::atomic<std::uint64_t> count_{0};
    std::thread worker_;
};

struct Wire {
    tp::Exchange::Replay channel;
    DeviceReplay::Round direct;
    Traffic traffic;
};
struct GraphKey {
    std::uint64_t program, epoch;
    std::size_t messages;
    unsigned rows, phase;
    bool operator==(const GraphKey&) const = default;
};

// The receive acquire and the device copy share one dispatch. A raw HIP
// wait-value packet cannot resolve the sequence base of a replayed epoch.
__global__ void receive_payload(xport::RxView view, uint4* out, unsigned count) {
    xport::wait_view(view);
    const auto* in = static_cast<const uint4*>(view.payload);
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        out[i] = in[i];
}
} // namespace

void Traffic::add(const Traffic& other) noexcept {
    exchanges += other.exchanges;
    experts += other.experts;
    heads += other.heads;
    drafts += other.drafts;
    joins += other.joins;
    trunk += other.trunk;
}

struct LockstepLink::State {
    hipStream_t stream;
    Communicator comm;
    tp::Runtime runtime;
    std::unique_ptr<tp::Exchange> channel;
    std::unique_ptr<tp::ChannelComm> fast;
    DeviceReplay* direct = nullptr;
    Wire* recording = nullptr;
    ControlPulse pulse{comm};

    State(OpenedTransport opened, unsigned rank, std::size_t capacity, hipStream_t queue)
        : stream(queue), comm(Group{rank, 2U, 1U, 0x4c535031U}, std::move(opened.host),
                             std::move(opened.direct), capacity) {
        if (comm.device_exchange()) {
            comm.enable_lockstep_gpu_routes();
        } else {
            tp::Exchange::Options options;
            options.rank = rank;
            options.capacity = capacity;
            options.stream = stream;
            options.depth = kReplayRingEpochs;
            options.run_ahead_jobs = replay_job_capacity(options.depth);
            options.eager_bytes = 65536;
            options.from_env();
            channel = std::make_unique<tp::Exchange>(comm.transport(), options);
            fast = std::make_unique<tp::ChannelComm>(&comm, channel.get(), runtime);
        }
    }
};

LockstepLink::LockstepLink(OpenedTransport opened, unsigned rank, std::size_t capacity, hipStream_t stream)
    : state_(std::make_unique<State>(std::move(opened), rank, capacity, stream)), rank_(rank) {}
LockstepLink::~LockstepLink() = default;
Transport& LockstepLink::transport() { return state_->comm.transport(); }

void LockstepLink::exchange(hipStream_t stream, const void* tx, void* rx, std::size_t bytes,
                            std::size_t next_hint, Tag tag, Payload payload, const std::function<void()>& independent) {
    auto& s = *state_;
    if (stream != s.stream || !tx || !rx || !bytes)
        throw std::invalid_argument("invalid lockstep exchange");
    const bool aligned = !(bytes % 64U) && !(reinterpret_cast<std::uintptr_t>(rx) % 16U);
    if (bytes > s.comm.max_bytes() || (s.recording && !aligned))
        throw std::invalid_argument("invalid lockstep payload");
    if (s.channel && (s.recording || (aligned && s.comm.transport().in_process()))) {
        // A wait-value packet on a co-resident rank can prevent the peer's
        // producer from running. Keep the bounded GPU acquire on both sides
        // of a replay boundary when the streams share a device.
        s.channel->send_copy(tx, bytes, tp::Runtime::tag(tag));
        if (independent) independent();
        const auto view = s.channel->recv_view();
        const auto n = static_cast<unsigned>(bytes / sizeof(uint4));
        const auto blocks = std::min(64U, (n + 255U) / 256U);
        receive_payload<<<blocks, 256, 0, stream>>>(view, static_cast<uint4*>(rx), n);
        hip_check(hipGetLastError());
    } else if (s.recording) {
        const auto& routes = s.comm.routes();
        const auto& route = routes[route_index(routes, bytes)];
        if (route_path(route) != RoutePath::device) throw std::logic_error("lockstep replay needs a device route");
        s.direct->record_exchange(s.recording->direct, tx, rx, bytes, route.rings,
                                  {s.comm.group().plan, tag.request, tag.kind, tag.layer}, independent);
    } else if (s.fast) {
        s.fast->start(stream, tx, bytes, tag);
        if (independent) independent();
        s.fast->finish(stream, rx);
    } else {
        s.comm.set_next_direct_hint(next_hint);
        s.comm.start(stream, tx, bytes, tag);
        if (independent) independent();
        s.comm.finish(stream, rx);
    }
    auto& count = s.recording ? s.recording->traffic : traffic_;
    ++count.exchanges;
    count.experts += payload == Payload::experts;
    count.heads += payload == Payload::head;
    count.drafts += payload == Payload::draft;
    count.joins += payload == Payload::join;
    count.trunk += payload == Payload::trunk;
}

void LockstepLink::exchange_host(std::span<const std::byte> out, std::span<std::byte> in) {
    auto& s = *state_;
    if (s.recording) throw std::logic_error("host control inside lockstep replay");
    if (in.size() != out.size()) throw std::invalid_argument("unequal lockstep control sizes");
    s.pulse.stop();
    const Tag tag{static_cast<unsigned>(TagKind::control), 0U, ++controls_};
    hip_check(hipStreamSynchronize(s.stream));
    check();
    if (s.channel) s.channel->exchange_control(out, in, tp::Runtime::tag(tag));
    else s.comm.exchange_host(out, in, tag);
}

void LockstepLink::agree(std::span<const std::byte> local, std::string_view what) {
    std::vector<std::byte> peer(local.size());
    exchange_host(local, peer);
    if (!std::equal(local.begin(), local.end(), peer.begin()))
        throw std::runtime_error(std::string("lockstep mismatch: ") + std::string(what));
}

void LockstepLink::configure_pulse(unsigned interval_us) {
    agree(std::as_bytes(std::span(&interval_us, 1)), "control pulse");
    state_->pulse.configure(interval_us);
}

std::uint64_t LockstepLink::pulses() const noexcept { return state_->pulse.count(); }
void LockstepLink::check() const {
    state_->pulse.check();
    if (state_->channel) state_->channel->check();
    state_->comm.check_exchanges();
}
void LockstepLink::quiesce(hipStream_t stream) {
    if (stream != state_->stream) throw std::invalid_argument("wrong lockstep stream");
    hip_check(hipStreamSynchronize(stream));
    state_->pulse.stop();
    if (state_->fast) state_->fast->drain();
    else state_->comm.quiesce(stream);
    check();
}
std::uint64_t LockstepLink::prepost_misses() const {
    const auto* direct = state_->comm.device_exchange();
    return direct ? direct->stats().prepost_misses : 0U;
}
hipStream_t LockstepLink::stream() const noexcept { return state_->stream; }

Ticket LockstepLink::ticket(std::uint64_t eager) const {
    auto& s = *state_;
    if (!s.recording) return {eager, nullptr};
    return {s.recording->traffic.exchanges + 1U,
            s.direct ? s.direct->sequence_base() : s.channel->producer_target().sequence_base};
}

std::size_t LockstepLink::capacity() const noexcept { return state_->comm.max_bytes(); }
DeviceExchangeStats LockstepLink::direct_stats() const {
    const auto* direct = state_->comm.device_exchange();
    return direct ? direct->stats() : DeviceExchangeStats{};
}

struct LockstepGraph::State {
    LockstepLink& link;
    // A verify lease may have several regions separated by advancing
    // frontier inputs. The cache is bounded across all widths and leases.
    serve::PairForwardGraph<GraphKey, Wire, 64U * kReplayRingEpochs> graph;
    State(LockstepLink& owner, bool allow_events) : link(owner), graph(allow_events) {}
};

LockstepGraph::LockstepGraph(LockstepLink& link, bool allow_events)
    : state_(std::make_unique<State>(link, allow_events)) {
    auto& s = *link.state_;
    if (!s.stream) throw std::invalid_argument("lockstep replay needs a non-default stream");
    if (s.channel) {
        if (!s.channel->supports_replay() || s.channel->options().depth != kReplayRingEpochs)
            throw std::invalid_argument("lockstep replay needs a four-slot coherent channel");
    } else {
        s.direct = s.comm.device_replay(s.stream);
        if (!s.direct) throw std::invalid_argument("lockstep replay needs four-slot release DMA without event queries or traces");
    }
}
LockstepGraph::~LockstepGraph() = default;
void LockstepGraph::clear() noexcept { state_->graph.clear(); }
unsigned LockstepGraph::captures() const noexcept { return state_->graph.instantiations(); }
std::uint64_t LockstepGraph::launches() const noexcept { return state_->graph.runs(); }
bool LockstepGraph::recording() const noexcept { return state_->graph.capturing(); }

void LockstepGraph::run(std::uint64_t program, unsigned rows, std::size_t messages, const Work& work) {
    auto& link = state_->link;
    auto& s = *link.state_;
    if (s.recording || !rows || !messages || !work) throw std::invalid_argument("invalid lockstep round");
    if (s.direct) s.pulse.start();
    const auto phase = s.direct ? s.direct->replay_phase() : s.channel->replay_phase();
    const GraphKey key{program, serve::launch_epoch(), messages, rows, phase};
    bool prepared = false;
    try {
        const auto ran = state_->graph.try_run(key, s.stream, [&](Wire& wire) {
            struct Reset {
                Wire*& active;
                ~Reset() { active = nullptr; }
            } reset{s.recording};
            s.recording = &wire;
            wire.traffic = {};
            if (s.direct) {
                s.direct->begin_replay(wire.direct, messages);
                work();
            } else {
                s.channel->record_replay(wire.channel, messages, work);
            }
            if (wire.traffic.exchanges != messages)
                throw std::logic_error("lockstep schedule disagrees with recorded message count");
        }, [&](const Wire& wire) {
            prepared = s.direct ? s.direct->prepare_replay(wire.direct, messages)
                                : s.channel->prepare_replay(wire.channel, messages);
            return prepared;
        }, [&](const Wire& wire) {
            if (s.direct) s.direct->submit_replay(wire.direct);
            else s.channel->submit_replay(wire.channel, link.exchanges() + 1U);
            prepared = false;
            link.traffic_.add(wire.traffic);
        });
        if (!ran) {
            const auto& refusal = state_->graph.refusal();
            throw std::runtime_error(std::string("lockstep graph declined: ") + refusal.cause + " " + refusal.detail);
        }
    } catch (...) {
        if (prepared) {
            if (s.direct) s.direct->fail_replay();
            else s.channel->fail_replay();
        }
        throw;
    }
}
} // namespace strix::dist::lockstep
