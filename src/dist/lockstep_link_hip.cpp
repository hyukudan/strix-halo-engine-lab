#include "strix/dist/lockstep_link_hip.hpp"
#include "strix/dist/transport_spec.hpp"
#include "../xport/tp_gather_hip.hpp"
#include "../xport/wire.hpp"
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
    direct += other.direct;
}

struct LockstepLink::State {
    hipStream_t stream;
    Communicator comm;
    Schedule schedule;
    tp::Runtime runtime;
    std::unique_ptr<tp::Exchange> channel;
    std::unique_ptr<tp::ChannelComm> fast;
    DeviceReplay* direct = nullptr;
    Wire* recording = nullptr;
    ControlPulse pulse{comm};

    State(OpenedTransport opened, unsigned rank, std::size_t capacity, hipStream_t queue)
        : stream(queue), comm(Group{rank, 2U, 1U, 0x4c535031U}, std::move(opened.host),
                             std::move(opened.direct), capacity, Communicator::DeviceRouting::lockstep),
          schedule{capacity, comm.device_exchange() ? comm.device_exchange()->capacity() : 0U, 0} {
        PairAbortOnUnwind guard(&comm.transport(), rank);
        schedule.channel_bytes = envcfg::number<std::size_t>("STRIX_DIST_LOCKSTEP_CHANNEL_BYTES", 0);
        Schedule::Policy policy;
        if (const auto* direct_rings = comm.device_exchange()) {
            policy.rings = direct_rings->rings();
            policy.routes = device_route_identity(comm.route_text());
        }
        tp::Exchange::Options options;
        if (schedule.has_channel()) {
            options.rank = rank;
            options.capacity = capacity;
            options.stream = stream;
            options.depth = kReplayRingEpochs;
            options.run_ahead_jobs = replay_job_capacity(options.depth);
            options.eager_bytes = 65536;
            options.from_env();
            policy.epoch = options.epoch;
            policy.plan = options.plan;
            policy.crc = options.crc;
            policy.deferred = xport::payload_crc_after_publish(options.crc, options.crc_deferred,
                                                               comm.transport().verifies_delivery());
            policy.depth = options.depth;
            policy.publish = static_cast<std::uint64_t>(options.publish);
            policy.eager = options.eager_bytes;
            policy.busy = options.busy_telemetry;
            policy.jobs = options.run_ahead_jobs;
        }
        schedule.agree(comm.transport(), rank, policy);
        if (schedule.has_channel()) {
            channel = std::make_unique<tp::Exchange>(comm.transport(), options);
            fast = std::make_unique<tp::ChannelComm>(&comm, channel.get(), runtime);
        }
    }
};

LockstepLink::LockstepLink(OpenedTransport opened, unsigned rank, std::size_t capacity, hipStream_t stream)
    : state_(std::make_unique<State>(std::move(opened), rank, capacity, stream)), rank_(rank) {}
LockstepLink::~LockstepLink() = default;
const Schedule& LockstepLink::schedule() const noexcept { return state_->schedule; }
Transport& LockstepLink::transport() { return state_->comm.transport(); }

void LockstepLink::exchange(hipStream_t stream, const void* tx, void* rx, std::size_t bytes,
                            std::size_t next_hint, Tag tag, Payload payload, const std::function<void()>& independent) {
    auto& s = *state_;
    if (stream != s.stream) throw std::invalid_argument("wrong lockstep stream");
    const auto& plan = s.schedule;
    if (!tx || !rx || !bytes || bytes > plan.capacity || next_hint > plan.capacity)
        throw std::invalid_argument("lockstep: invalid buffers or message size");
    const bool aligned = !(bytes % 64U) && !(reinterpret_cast<std::uintptr_t>(rx) % 16U);
    if (s.recording && !aligned) throw std::invalid_argument("invalid lockstep payload");
    const bool direct = plan.direct(bytes);
    if (!direct && s.channel && (s.recording || (aligned && s.comm.transport().in_process()))) {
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
        // LockstepGraph admits one route per link, so a recording without
        // its Channel has the Direct replay binding.
        if (!direct || !s.direct) throw std::logic_error("lockstep replay needs a device route");
        const auto& routes = s.comm.routes();
        const auto& route = routes[route_index(routes, bytes)];
        if (route_path(route) != RoutePath::device) throw std::logic_error("lockstep replay needs a device route");
        s.direct->record_exchange(s.recording->direct, tx, rx, bytes, route.rings,
                                  {s.comm.group().plan, tag.request, tag.kind, tag.layer}, independent);
    } else if (!independent) {
        plan.exchange(s.comm, s.fast.get(), stream, tx, rx, bytes, next_hint, tag);
    } else if (direct) {
        s.comm.set_next_direct_hint(plan.direct(next_hint) ? next_hint : 0U);
        s.comm.start(stream, tx, bytes, tag);
        independent();
        s.comm.finish(stream, rx);
    } else {
        if (!s.fast) throw std::logic_error("lockstep: missing Channel");
        s.fast->start(stream, tx, bytes, tag);
        independent();
        s.fast->finish(stream, rx);
    }
    auto& count = s.recording ? s.recording->traffic : traffic_;
    ++count.exchanges;
    count.direct += direct;
    count.experts += payload == Payload::experts;
    count.heads += payload == Payload::head;
    count.drafts += payload == Payload::draft;
    count.joins += payload == Payload::join;
    count.trunk += payload == Payload::trunk;
}

void LockstepLink::exchange_host(std::span<const std::byte> out, std::span<std::byte> in, HostControl control) {
    auto& s = *state_;
    if (s.recording) throw std::logic_error("host control inside lockstep replay");
    if (in.size() != out.size()) throw std::invalid_argument("unequal lockstep control sizes");
    s.pulse.stop();
    const Tag tag{static_cast<unsigned>(TagKind::control), 0U, ++controls_};
    const bool quiesce = control != HostControl::host_only;
    if (s.channel) {
        // Channel shares TX/RX slots and publication flags with s.stream, so
        // exchange_control() always drains s.stream before host publication.
        // Only drain here on a split schedule when explicit quiescence is
        // requested so direct exchange failures surface before putting control
        // bytes on the wire.
        if (quiesce && s.comm.device_exchange()) hip_check(hipStreamSynchronize(s.stream));
        check();
        s.channel->exchange_control(out, in, tp::Runtime::tag(tag));
        if (quiesce && s.comm.device_exchange()) check();
        return;
    }
    if (quiesce) hip_check(hipStreamSynchronize(s.stream));
    check();
    s.comm.exchange_host(out, in, tag);
}

void LockstepLink::agree(std::span<const std::byte> local, std::string_view what, HostControl control) {
    std::vector<std::byte> peer(local.size());
    exchange_host(local, peer, control);
    if (!std::equal(local.begin(), local.end(), peer.begin()))
        throw std::runtime_error(std::string("lockstep mismatch: ") + std::string(what));
}

bool LockstepLink::host_control_drains_stream(HostControl control) const noexcept {
    return state_->channel != nullptr || control != HostControl::host_only;
}

void LockstepLink::configure_pulse(unsigned interval_us) {
    agree(std::as_bytes(std::span(&interval_us, 1)), "control pulse", HostControl::host_only);
    // Channel owns the host wire for the whole pass on a split schedule.
    if (interval_us && state_->channel)
        throw std::invalid_argument("control pulses need an idle GPU-direct link");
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
    if (state_->comm.device_exchange()) state_->comm.release_transport(stream);
    check();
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
    // One epoch ring and one ordered worker per recorded round.
    if (s.channel && s.schedule.direct_capacity)
        throw std::invalid_argument("lockstep replay needs a single route: unset STRIX_DIST_LOCKSTEP_CHANNEL_BYTES");
    if (s.channel) {
        if (!s.channel->supports_replay() || s.channel->options().depth != kReplayRingEpochs)
            throw std::invalid_argument("lockstep replay needs a four-slot coherent channel");
    } else {
        s.direct = s.comm.device_replay(s.stream);
        if (!s.direct) throw std::invalid_argument("lockstep replay needs four-slot release DMA on uncached arenas without traces");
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
