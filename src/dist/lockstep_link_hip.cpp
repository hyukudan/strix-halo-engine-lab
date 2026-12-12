#include "strix/dist/lockstep_link_hip.hpp"
#include "strix/dist/transport_spec.hpp"
#include "../xport/tp_gather_hip.hpp"
#include "../xport/wire.hpp"

namespace strix::dist::lockstep {
namespace tp = xport::tp_gather;

struct LockstepLink::State {
    hipStream_t stream;
    Communicator comm;
    Schedule schedule;
    tp::Runtime runtime;
    std::unique_ptr<tp::Exchange> channel;
    std::unique_ptr<tp::ChannelComm> fast;

    State(OpenedTransport opened, unsigned rank, std::size_t capacity, hipStream_t queue)
        : stream(queue), comm(Group{rank, 2U, 1U, 0x4c535031U}, std::move(opened.host),
                             std::move(opened.direct), capacity, Communicator::DeviceRouting::lockstep),
          schedule{capacity, comm.device_exchange() ? comm.device_exchange()->capacity() : 0U, 0} {
        PairAbortOnUnwind guard(&comm.transport(), rank);
        schedule.channel_bytes = envcfg::number<std::size_t>("STRIX_DIST_LOCKSTEP_CHANNEL_BYTES", 0);
        Schedule::Policy policy;
        if (const auto* direct = comm.device_exchange()) {
            policy.rings = direct->rings();
            policy.routes = device_route_identity(comm.route_text());
        }
        tp::Exchange::Options options;
        if (schedule.has_channel()) {
            options.rank = rank;
            options.capacity = capacity;
            options.stream = stream;
            options.depth = 4;
            options.run_ahead_jobs = 512;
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
                            std::size_t next_hint, Tag tag) {
    auto& s = *state_;
    if (stream != s.stream) throw std::invalid_argument("wrong lockstep stream");
    s.schedule.exchange(s.comm, s.fast.get(), stream, tx, rx, bytes, next_hint, tag);
    if (s.schedule.direct(bytes)) ++direct_exchanges_;
    ++exchanges_;
}

void LockstepLink::exchange_host(std::span<const std::byte> out, std::span<std::byte> in) {
    auto& s = *state_;
    if (in.size() != out.size()) throw std::invalid_argument("unequal lockstep control sizes");
    const Tag tag{static_cast<unsigned>(TagKind::control), 0U, ++controls_};
    hip_check(hipStreamSynchronize(s.stream));
    check();
    if (s.channel) s.channel->exchange_control(out, in, tp::Runtime::tag(tag));
    else s.comm.exchange_host(out, in, tag);
}

void LockstepLink::check() const {
    if (state_->channel) state_->channel->check();
    state_->comm.check_exchanges();
}
void LockstepLink::quiesce(hipStream_t stream) {
    if (stream != state_->stream) throw std::invalid_argument("wrong lockstep stream");
    hip_check(hipStreamSynchronize(stream));
    if (state_->fast) state_->fast->drain();
    if (state_->comm.device_exchange()) state_->comm.release_transport(stream);
    check();
}
DeviceExchangeStats LockstepLink::direct_stats() const {
    const auto* direct = state_->comm.device_exchange();
    return direct ? direct->stats() : DeviceExchangeStats{};
}
} // namespace strix::dist::lockstep
