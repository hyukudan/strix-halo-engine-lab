#include "strix/dist/cooperative_channel_hip.hpp"
#include "strix/device/topology.hpp"
#include "strix/dist/link_layout.hpp"
#include "strix/dist/deadline.hpp"
#include "strix/hip_check.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <thread>

namespace strix::dist::coop {

OpenedTransport open_cooperative_channel(const device::Topology* topology, unsigned rank,
                                         const std::string& transport, bool allow_local, bool replay_coherent) {
    if (rank > 1 || (transport != "usb4auto" && transport != "usb4gpu"))
        throw std::invalid_argument("cooperative channel needs rank 0|1 and usb4auto|usb4gpu");
    if (topology) {
        if (topology->size() != 2 || topology->local_rank != rank)
            throw std::invalid_argument("cooperative topology/rank mismatch");
        const auto edges = topology->links_between(0, 1);
        if (edges.empty() || std::none_of(edges.begin(), edges.end(), [](const auto* edge) {
                return edge->link_class.starts_with("usb4");
            })) throw std::invalid_argument("cooperative topology needs a USB4 edge");
    }
    OpenedTransport opened;
    try {
        PairOptions options;
        options.replay_coherent = replay_coherent;
        opened = open_pair(transport, rank, options);
    } catch (const std::runtime_error& error) {
        if (rank || !allow_local) throw;
        std::fprintf(stderr, "cooperative peer unavailable, owner runs locally: %s\n", error.what());
        return {};
    }
    if (!opened.host || !opened.host->verifies_delivery())
        throw std::runtime_error("cooperative decode requires checked USB4 delivery");
    const auto layout = classify_link(opened.usb4_topology.streams, bool(opened.direct));
    std::fprintf(stderr, "cooperative rank=%u transport=%s layout=%s %s\n", rank, transport.c_str(),
                 layout.key().c_str(), opened.receipt.c_str());
    return opened;
}

namespace {
using Clock = std::chrono::steady_clock;
constexpr unsigned depth = 4;
constexpr std::uint64_t poison = INT64_MAX;
constexpr std::uint64_t closed_bit = UINT64_C(1) << 63U;
constexpr auto timeout = std::chrono::seconds(180);
struct alignas(64) Prefix {
    StagedReady flag;
    Frame header;
    std::uint64_t reserved[3];
    std::uint64_t ticket;
};
static_assert(sizeof(Prefix) == 192 && offsetof(Prefix, ticket) + 8 == sizeof(Prefix));
struct Slot {
    Prefix* cpu{};
    Prefix* gpu{};
    void init(unsigned capacity, unsigned* counter) {
        hip_check(hipHostMalloc(reinterpret_cast<void**>(&cpu), sizeof(Prefix) + capacity,
                                hipHostMallocMapped | hipHostMallocCoherent));
        hip_check(hipHostGetDevicePointer(reinterpret_cast<void**>(&gpu), cpu, 0));
        if ((reinterpret_cast<std::uintptr_t>(cpu) | reinterpret_cast<std::uintptr_t>(gpu)) % 64U)
            throw std::runtime_error("unaligned cooperative ring");
        *cpu = {};
        cpu->flag.block_counter = counter;
    }
    ~Slot() { if (cpu) (void)hipHostFree(cpu); }
    ProducerStage producer(std::uint64_t ticket) const {
        return {gpu + 1, &gpu->flag, ticket, cpu->flag.block_counter};
    }
};
} // namespace

struct HipAsyncChannel::State {
    OpenedTransport& link;
    unsigned rank, capacity, spin;
    Slot tx[depth], rx[depth];
    unsigned* counters{};
    hipStream_t transfer{};
    hipEvent_t complete{};
    int device{};
    std::uint64_t issued{};
    std::atomic<std::uint64_t> last{};
    std::mutex wake_mu;
    std::condition_variable wake_cv;
    std::atomic<bool> lost{}, failed{}, cancel{};
    std::thread worker;

    State(OpenedTransport& l, unsigned r, unsigned bytes, unsigned idle)
        : link(l), rank(r), capacity(bytes), spin(idle) {}
    void init() {
        if (!link.host || !link.host->verifies_delivery() || !capacity || rank > 1)
            throw std::invalid_argument("invalid cooperative channel");
        hip_check(hipGetDevice(&device));
        hip_check(hipStreamCreateWithFlags(&transfer, hipStreamNonBlocking));
        hip_check(hipEventCreateWithFlags(&complete, hipEventDisableTiming | hipEventReleaseToSystem));
        hip_check(hipMalloc(reinterpret_cast<void**>(&counters), 2U * depth * sizeof(unsigned)));
        hip_check(hipMemset(counters, 0, 2U * depth * sizeof(unsigned)));
        hip_check(hipStreamSynchronize(nullptr));
        for (unsigned i = 0; i < depth; ++i) {
            tx[i].init(capacity, counters + i);
            rx[i].init(capacity, counters + depth + i);
        }
    }
    void abort_link() noexcept {
        lost.store(true, std::memory_order_release);
        if (link.direct) link.direct->signal_cancel("cooperative channel closed");
        try { link.host->abort("cooperative channel closed"); } catch (...) {}
    }
    void release_waiters() {
        failed.store(true, std::memory_order_release);
        for (auto& slot : rx)
            std::atomic_ref(slot.cpu->flag.ready).store(poison, std::memory_order_release);
    }
    void close_mailbox() {
        {
            std::lock_guard lock(wake_mu);
            last.fetch_or(closed_bit, std::memory_order_release);
        }
        wake_cv.notify_one();
    }
    ~State() {
        if (worker.joinable()) {
            cancel.store(true, std::memory_order_release);
            close_mailbox();
            abort_link();
            worker.join();
            if (link.direct) link.direct->retire_cancelled();
            release_waiters();
        }
        if (transfer) (void)hipStreamSynchronize(transfer);
        if (complete) (void)hipEventDestroy(complete);
        if (transfer) (void)hipStreamDestroy(transfer);
        if (counters) (void)hipFree(counters);
    }

    // Checked host streams verify sequence and CRC-32C before receive returns.
    // Direct rings verify the same transfer identity on the receiving GPU.
    void move(Slot& slot, Frame frame, bool reply, bool send) {
        const unsigned bytes = reply ? frame.reply_bytes : frame.bytes;
        auto* direct = link.direct.get();
        if (direct && bytes <= direct->capacity()) {
            if (!direct->use_direction(send ? ExchangeDirection::send : ExchangeDirection::receive))
                throw std::runtime_error("cooperative direct route lacks one-way transfers");
            direct->start(transfer, slot.gpu + 1, bytes, {0x434f4f50U, frame.ticket, reply ? 2U : 1U, frame.tag});
            direct->finish(transfer, slot.gpu + 1);
            hip_check(hipEventRecord(complete, transfer));
            const auto done = [&] {
                const auto status = hipEventQuery(complete);
                if (status == hipErrorNotReady) return false;
                if (status != hipSuccess) {
                    if (const auto why = direct->failure(); !why.empty()) throw std::runtime_error(why);
                    hip_check(status);
                }
                return true;
            };
            if (!dist::wait_until(Clock::now() + timeout, done,
                    [&] { return cancel.load(std::memory_order_acquire); }, [] {
#if defined(__x86_64__)
                        __builtin_ia32_pause();
#endif
                    }))
                throw std::runtime_error("cooperative direct transfer timed out");
            if (const auto why = direct->failure(); !why.empty()) throw std::runtime_error(why);
            return;
        }
        auto* first = reinterpret_cast<std::byte*>(slot.cpu) + offsetof(Prefix, ticket);
        std::span data(first, sizeof(frame.ticket) + bytes);
        if (send) {
            slot.cpu->ticket = frame.ticket;
            link.host->send(data);
        } else {
            link.host->receive(data);
            if (slot.cpu->ticket != frame.ticket) throw std::runtime_error("stale cooperative transfer");
        }
    }

    void validate(Frame frame, std::uint64_t ticket) const {
        if (frame.ticket != ticket || !frame.rows || !frame.bytes || frame.bytes > capacity ||
            !frame.reply_bytes || frame.reply_bytes > capacity)
            throw std::runtime_error("invalid cooperative frame");
    }
    void published(Slot& slot, std::uint64_t ticket) const {
        auto flag = std::atomic_ref(slot.cpu->flag.done);
        const auto ready = [&] { return flag.load(std::memory_order_acquire) == ticket; };
        const auto aborted = [&] { return cancel.load(std::memory_order_acquire); };
        const auto fast_until = Clock::now() + std::chrono::microseconds(200);
        if (dist::wait_until(fast_until, ready, aborted, [] {})) return;
        if (!dist::wait_until(Clock::now() + timeout, ready, aborted, [] { std::this_thread::yield(); }))
            throw std::runtime_error("cooperative producer timed out");
    }
    void progress(const Responder& replay) {
        hip_check(hipSetDevice(device));
        for (std::uint64_t ticket = 1;; ++ticket) {
            const auto until = Clock::now() + std::chrono::microseconds(spin);
            // The high bit wakes an idle worker at shutdown. Drain the
            // low-bit ticket count unless the owner explicitly cancelled.
            const auto posted = [&] { return last.load(std::memory_order_acquire) != ticket - 1U; };
            if (!dist::wait_until(until, posted, [] { return false; }, [] {})) {
                std::unique_lock lock(wake_mu);
                wake_cv.wait(lock, posted);
            }
            if (cancel.load(std::memory_order_acquire) ||
                (last.load(std::memory_order_acquire) & ~closed_bit) < ticket) return;
            auto& out = tx[ticket % depth];
            auto& in = rx[ticket % depth];
            published(out, ticket);
            const auto frame = out.cpu->header;
            validate(frame, ticket);
            if (!lost.load(std::memory_order_acquire)) {
                try {
                    link.host->send(std::as_bytes(std::span(&frame, 1)));
                    move(out, frame, false, true);
                    move(in, frame, true, false);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "cooperative link lost: %s\n", e.what());
                    abort_link();
                }
            }
            if (lost.load(std::memory_order_acquire)) {
                if (!replay) { release_waiters(); return; }
                // Keep the acquire word private until replay has finished.
                auto stage = out.producer(ticket | (UINT64_C(1) << 63U));
                stage.data = in.gpu + 1;
                replay(frame, out.gpu + 1, stage, transfer);
                published(out, stage.token);
            }
            std::atomic_ref(in.cpu->flag.ready).store(ticket, std::memory_order_release);
        }
    }
};

HipAsyncChannel::HipAsyncChannel(OpenedTransport& link, unsigned rank, unsigned capacity, unsigned idle_spin_us)
    : state_(std::make_unique<State>(link, rank, capacity, idle_spin_us)) { state_->init(); }
HipAsyncChannel::~HipAsyncChannel() = default;

void HipAsyncChannel::start(Responder replay) {
    auto& s = *state_;
    if (s.rank || s.worker.joinable()) throw std::logic_error("invalid cooperative owner");
    s.worker = std::thread([&s, replay = std::move(replay)] {
        try { s.progress(replay); }
        catch (const std::exception& e) {
            std::fprintf(stderr, "cooperative progress failed: %s\n", e.what());
            s.abort_link();
            s.release_waiters();
        }
    });
}
Transaction HipAsyncChannel::reserve() {
    auto& s = *state_;
    if (!s.worker.joinable() || s.issued >= poison - 1U)
        throw std::logic_error("invalid cooperative epoch");
    const auto ticket = ++s.issued;
    {
        std::lock_guard lock(s.wake_mu);
        s.last.store(ticket, std::memory_order_release);
    }
    s.wake_cv.notify_one();
    auto& tx = s.tx[ticket % depth];
    auto& rx = s.rx[ticket % depth];
    return {tx.producer(ticket), &tx.gpu->header, {rx.gpu + 1, &rx.gpu->flag, ticket}, rx.cpu + 1};
}
void HipAsyncChannel::acquire(const Transaction& job, hipStream_t stream) {
    hip_check(hipStreamWaitValue64(stream, &job.rx.flag->ready, job.rx.token, hipStreamWaitValueGte, UINT64_MAX));
}
bool HipAsyncChannel::connected() const {
    return !(state_->last.load(std::memory_order_acquire) & closed_bit) && !state_->lost.load(std::memory_order_acquire);
}
void HipAsyncChannel::check() const {
    if (state_->failed.load(std::memory_order_acquire)) throw std::runtime_error("cooperative channel failed");
}
void HipAsyncChannel::stop() {
    auto& s = *state_;
    if (!s.worker.joinable()) return;
    s.close_mailbox();
    s.worker.join();
    if (!s.lost.load(std::memory_order_acquire)) {
        const Frame end{s.issued + 1U, 0, 0, 0, 0, 0, 0};
        s.link.host->send(std::as_bytes(std::span(&end, 1)));
        if (s.link.direct) s.link.direct->quiesce(s.transfer);
    }
}
void HipAsyncChannel::serve(hipStream_t stream, const Responder& respond) {
    auto& s = *state_;
    if (!s.rank) throw std::logic_error("owner cannot serve");
    for (std::uint64_t ticket = 1;; ++ticket) {
        Frame frame{};
        s.link.host->receive(std::as_writable_bytes(std::span(&frame, 1)));
        if (!frame.rows && frame.ticket == ticket && !frame.bytes && !frame.reply_bytes) {
            if (s.link.direct) s.link.direct->quiesce(s.transfer);
            return;
        }
        s.validate(frame, ticket);
        auto& in = s.rx[ticket % depth];
        auto& out = s.tx[ticket % depth];
        s.move(in, frame, false, false);
        respond(frame, in.gpu + 1, out.producer(ticket), stream);
        s.published(out, ticket);
        s.move(out, frame, true, true);
    }
}
namespace {
__global__ void probe(ProducerStage stage, Frame* header, unsigned bytes) {
    if (header && !threadIdx.x) *header = {stage.token, 0, 1, bytes, bytes, 0, 0};
    for (unsigned i = threadIdx.x; i < bytes / 4U; i += blockDim.x)
        static_cast<unsigned*>(stage.data)[i] = static_cast<unsigned>(stage.token) + i;
    publish_frame(stage);
}
} // namespace

LinkCost measure_roundtrip(OpenedTransport& link, unsigned rank, hipStream_t stream) {
    constexpr std::array<std::uint64_t, 3> sizes{8192, 32768, 131072};
    HipAsyncChannel channel(link, rank, 131072);
    LinkCost cost{};
    if (rank) {
        channel.serve(stream, [](Frame f, const void*, ProducerStage tx, hipStream_t queue) {
            probe<<<1, 256, 0, queue>>>(tx, nullptr, f.reply_bytes);
            hip_check(hipGetLastError());
        });
    } else {
        channel.start();
        hipEvent_t done{};
        hip_check(hipEventCreateWithFlags(&done, hipEventDisableTiming));
        try {
            auto samples = measure([&](std::uint64_t bytes) {
                auto job = channel.reserve();
                probe<<<1, 256, 0, stream>>>(job.tx, job.header, static_cast<unsigned>(bytes));
                hip_check(hipGetLastError());
                channel.acquire(job, stream);
                hip_check(hipEventRecord(done, stream));
                hip_check(hipEventSynchronize(done));
                channel.check();
            }, sizes, 5, 30);
            for (auto& sample : samples) sample.bytes *= 2U;
            cost = fit(samples);
            channel.stop();
        } catch (...) {
            (void)hipEventDestroy(done);
            throw;
        }
        hip_check(hipEventDestroy(done));
    }
    LinkCost other{};
    link.host->exchange(std::as_bytes(std::span(&cost, 1)), std::as_writable_bytes(std::span(&other, 1)));
    if (rank) cost = other;
    if (!cost.valid()) throw std::runtime_error("invalid cooperative round-trip measurement");
    return cost;
}
} // namespace strix::dist::coop
