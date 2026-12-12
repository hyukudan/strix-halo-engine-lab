#include "strix/dist/lockstep_link_hip.hpp"
#include "../xport/tp_gather_hip.hpp"

namespace strix::dist::lockstep {
namespace tp = xport::tp_gather;

struct LockstepLink::State {
    hipStream_t stream;
    Communicator comm;
    tp::Runtime runtime;
    std::unique_ptr<tp::Exchange> channel;
    std::unique_ptr<tp::ChannelComm> fast;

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
            options.depth = 4;
            options.run_ahead_jobs = 512;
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
                            std::size_t next_hint, Tag tag) {
    auto& s = *state_;
    if (stream != s.stream || !tx || !rx || !bytes)
        throw std::invalid_argument("invalid lockstep exchange");
    if (s.fast) {
        s.fast->exchange(stream, tx, rx, bytes, tag);
    } else {
        s.comm.set_next_direct_hint(next_hint);
        s.comm.exchange(stream, tx, rx, bytes, tag);
    }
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
    else state_->comm.quiesce(stream);
    check();
}
std::uint64_t LockstepLink::prepost_misses() const {
    const auto* direct = state_->comm.device_exchange();
    return direct ? direct->stats().prepost_misses : 0U;
}
} // namespace strix::dist::lockstep
