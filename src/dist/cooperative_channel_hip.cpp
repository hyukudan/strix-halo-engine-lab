#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

namespace strix::dist::coop::detail {

enum class TicketStage : std::uint8_t {
    empty = 0,
    send_posted,
    reply_pending,
    completed,
    replay_needed,
};

enum class PollStatus : std::uint8_t {
    pending = 0,
    ready,
    failed,
};

struct StepResult {
    bool progressed = false;
    bool done = false;
};

// Bounded multi-ticket progress state machine shared by HipAsyncChannel::State::progress
// and its host unit tests. Tracks posted sends, outstanding async replies, and completed
// tickets separately while preserving:
//  - strict wire order: send(t) -> post_reply(t) -> send(t+1) -> post_reply(t+1),
//  - bounded concurrency: at most max_in_flight <= Depth tickets share the ring,
//  - strict ordered publication: 1, 2, 3, ... even if async completions arrive out of order,
//  - synchronous fallback when max_in_flight == 1 or a transport cannot complete replies async,
//  - replay safety, per-ticket timeout handling, and clean fatal vs link-loss error propagation.
template <class FrameType, unsigned Depth, class TimePoint, class Duration>
class MultiTicketProgress {
    static_assert(Depth >= 1U);

public:
    struct Entry {
        std::uint64_t ticket{};
        FrameType frame{};
        TicketStage stage{TicketStage::empty};
        TimePoint deadline{};
        bool async_send{false};
        bool async_reply{false};
    };

    explicit MultiTicketProgress(unsigned max_in_flight = Depth, Duration step_timeout = Duration{})
        : max_in_flight_(std::clamp(max_in_flight, 1U, Depth)), timeout_(step_timeout) {}

    [[nodiscard]] unsigned max_in_flight() const noexcept { return max_in_flight_; }
    [[nodiscard]] std::uint64_t next_admit() const noexcept { return next_admit_; }
    [[nodiscard]] std::uint64_t next_reply() const noexcept { return next_reply_; }
    [[nodiscard]] std::uint64_t next_publish() const noexcept { return next_publish_; }
    [[nodiscard]] std::uint64_t active_count() const noexcept { return next_admit_ - next_publish_; }
    [[nodiscard]] bool empty() const noexcept { return active_count() == 0U; }
    [[nodiscard]] bool link_lost() const noexcept { return link_lost_; }
    [[nodiscard]] bool halted() const noexcept { return halted_; }
    [[nodiscard]] const Entry& entry(std::uint64_t ticket) const noexcept { return entries_[ticket % Depth]; }
    [[nodiscard]] unsigned count_stage(TicketStage stage) const noexcept {
        unsigned count = 0U;
        for (std::uint64_t t = next_publish_; t < next_admit_; ++t)
            if (entries_[t % Depth].stage == stage) ++count;
        return count;
    }

    template <class Ops>
    StepResult step(Ops& ops, TimePoint now) {
        if (halted_) return {false, true};
        if (ops.cancelled()) {
            halted_ = true;
            return {false, true};
        }
        bool progressed = false;
        if (!link_lost_ && ops.link_lost()) {
            if (!trigger_link_loss(ops, "cooperative link lost")) return {true, true};
            progressed = true;
        }

        // 1. Poll all outstanding async replies without blocking.
        if (!link_lost_) {
            for (std::uint64_t t = next_publish_; t < next_reply_; ++t) {
                auto& e = entries_[t % Depth];
                if (e.stage != TicketStage::reply_pending) continue;
                if (ops.cancelled()) {
                    halted_ = true;
                    return {progressed, true};
                }
                PollStatus status = PollStatus::pending;
                std::string error;
                try {
                    status = ops.poll_reply(e.ticket, static_cast<unsigned>(e.ticket % Depth), e.frame);
                } catch (const std::exception& ex) {
                    status = PollStatus::failed;
                    error = ex.what();
                }
                if (status == PollStatus::ready) {
                    e.stage = TicketStage::completed;
                    progressed = true;
                } else if (status == PollStatus::failed) {
                    if (!trigger_link_loss(ops, error.empty() ? "cooperative direct transfer failed" : error.c_str()))
                        return {true, true};
                    progressed = true;
                    break;
                } else if (now >= e.deadline) {
                    if (!trigger_link_loss(ops, "cooperative direct transfer timed out")) return {true, true};
                    progressed = true;
                    break;
                }
            }
        }

        // 2. Publish (and locally replay after link loss) strictly in ticket order.
        if (!drain_publishable(ops, progressed)) return {progressed, true};

        // 3. Advance a posted send into reply_pending / completed in strict wire order.
        if (!advance_send_posted(ops, now, progressed)) return {true, true};
        if (!drain_publishable(ops, progressed)) return {progressed, true};

        // 4. Admit the next ready ticket if a ring slot is free and wire order allows it.
        if (active_count() < max_in_flight_ && next_reply_ == next_admit_) {
            const auto [reserved, closed] = ops.mailbox();
            if (next_admit_ <= reserved) {
                const unsigned slot = static_cast<unsigned>(next_admit_ % Depth);
                if (ops.producer_ready(next_admit_, slot)) {
                    const FrameType frame = ops.read_frame(slot);
                    ops.validate(frame, next_admit_); // fatal channel error propagates
                    const bool async_reply = !link_lost_ && ops.can_async_reply(frame);
                    // Drain in-flight async replies before entering a blocking synchronous reply.
                    if (link_lost_ || async_reply || active_count() == 0U) {
                        auto& e = entries_[slot];
                        e.ticket = next_admit_;
                        e.frame = frame;
                        e.async_send = !link_lost_ && ops.can_async_send(frame);
                        e.async_reply = async_reply;
                        e.deadline = now + timeout_;
                        ++next_admit_;
                        progressed = true;
                        if (link_lost_) {
                            e.stage = TicketStage::replay_needed;
                            next_reply_ = next_admit_;
                        } else {
                            e.stage = TicketStage::send_posted;
                            try {
                                ops.post_send(e.ticket, slot, e.frame);
                            } catch (const std::exception& ex) {
                                if (!trigger_link_loss(ops, ex.what())) return {true, true};
                            }
                            if (!advance_send_posted(ops, now, progressed)) return {true, true};
                        }
                        if (!drain_publishable(ops, progressed)) return {progressed, true};
                    }
                }
            } else if (closed && active_count() == 0U) {
                halted_ = true;
                return {progressed, true};
            }
        }

        // 5. Complete graceful drain when mailbox is closed and all tickets are published.
        if (active_count() == 0U) {
            const auto [reserved, closed] = ops.mailbox();
            if (closed && next_admit_ > reserved) {
                halted_ = true;
                return {progressed, true};
            }
        }
        return {progressed, false};
    }

private:
    template <class Ops>
    bool trigger_link_loss(Ops& ops, const char* reason) {
        if (!link_lost_) {
            link_lost_ = true;
            ops.on_link_loss(reason);
        }
        for (std::uint64_t t = next_publish_; t < next_admit_; ++t) {
            auto& e = entries_[t % Depth];
            if (e.stage == TicketStage::send_posted || e.stage == TicketStage::reply_pending)
                e.stage = TicketStage::replay_needed;
        }
        next_reply_ = next_admit_;
        if (!ops.has_replay()) {
            ops.release_waiters();
            halted_ = true;
            return false;
        }
        return true;
    }

    template <class Ops>
    bool drain_publishable(Ops& ops, bool& progressed) {
        while (next_publish_ < next_admit_) {
            if (ops.cancelled()) {
                halted_ = true;
                return false;
            }
            auto& e = entries_[next_publish_ % Depth];
            if (e.stage == TicketStage::replay_needed) {
                if (!ops.has_replay()) {
                    ops.release_waiters();
                    halted_ = true;
                    return false;
                }
                ops.replay(e.ticket, static_cast<unsigned>(e.ticket % Depth), e.frame);
                e.stage = TicketStage::completed;
                progressed = true;
            }
            if (e.stage != TicketStage::completed) break;
            ops.publish(e.ticket, static_cast<unsigned>(e.ticket % Depth));
            e = {};
            ++next_publish_;
            progressed = true;
        }
        return true;
    }

    template <class Ops>
    bool advance_send_posted(Ops& ops, TimePoint now, bool& progressed) {
        if (link_lost_ || next_reply_ >= next_admit_) return true;
        auto& e = entries_[next_reply_ % Depth];
        if (e.stage != TicketStage::send_posted) return true;
        if (!e.async_reply && next_publish_ != next_reply_) return true;
        PollStatus send_status = PollStatus::ready;
        std::string error;
        if (e.async_send) {
            try {
                send_status = ops.poll_send(e.ticket, static_cast<unsigned>(e.ticket % Depth), e.frame);
            } catch (const std::exception& ex) {
                send_status = PollStatus::failed;
                error = ex.what();
            }
        }
        if (send_status == PollStatus::failed) {
            progressed = true;
            return trigger_link_loss(ops, error.empty() ? "cooperative direct transfer failed" : error.c_str());
        }
        if (send_status == PollStatus::pending) {
            if (now >= e.deadline) {
                progressed = true;
                return trigger_link_loss(ops, "cooperative direct transfer timed out");
            }
            return true;
        }
        try {
            const bool pending_async = ops.post_reply(e.ticket, static_cast<unsigned>(e.ticket % Depth), e.frame);
            ++next_reply_;
            if (pending_async) {
                e.stage = TicketStage::reply_pending;
                e.deadline = now + timeout_;
            } else {
                e.stage = TicketStage::completed;
            }
            progressed = true;
        } catch (const std::exception& ex) {
            progressed = true;
            return trigger_link_loss(ops, ex.what());
        }
        return true;
    }

    std::array<Entry, Depth> entries_{};
    std::uint64_t next_admit_{1};
    std::uint64_t next_reply_{1};
    std::uint64_t next_publish_{1};
    unsigned max_in_flight_{Depth};
    Duration timeout_{};
    bool link_lost_{false};
    bool halted_{false};
};

} // namespace strix::dist::coop::detail

#if !defined(STRIX_COOP_CHANNEL_PROGRESS_ONLY)

#include "strix/dist/cooperative_channel_hip.hpp"
#include "strix/device/topology.hpp"
#include "strix/dist/link_layout.hpp"
#include "strix/dist/deadline.hpp"
#include "strix/hip_check.hpp"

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
    const auto& layout = opened.link_layout;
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
    hipEvent_t tx_done[depth]{};
    hipEvent_t rx_done[depth]{};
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
        for (unsigned i = 0; i < depth; ++i) {
            hip_check(hipEventCreateWithFlags(&tx_done[i], hipEventDisableTiming | hipEventReleaseToSystem));
            hip_check(hipEventCreateWithFlags(&rx_done[i], hipEventDisableTiming | hipEventReleaseToSystem));
        }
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
        for (unsigned i = 0; i < depth; ++i) {
            if (tx_done[i]) (void)hipEventDestroy(tx_done[i]);
            if (rx_done[i]) (void)hipEventDestroy(rx_done[i]);
        }
        if (transfer) (void)hipStreamDestroy(transfer);
        if (counters) (void)hipFree(counters);
    }

    void start_direct(Slot& slot, Frame frame, bool reply, bool send) {
        const unsigned bytes = reply ? frame.reply_bytes : frame.bytes;
        auto* direct = link.direct.get();
        if (!direct->use_direction(send ? ExchangeDirection::send : ExchangeDirection::receive))
            throw std::runtime_error("cooperative direct route lacks one-way transfers");
        direct->start(transfer, slot.gpu + 1, bytes, {0x434f4f50U, frame.ticket, reply ? 2U : 1U, frame.tag});
        direct->finish(transfer, slot.gpu + 1);
    }
    void move_host(Slot& slot, Frame frame, bool reply, bool send) {
        const unsigned bytes = reply ? frame.reply_bytes : frame.bytes;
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

    // Checked host streams verify sequence and CRC-32C before receive returns.
    // Direct rings verify the same transfer identity on the receiving GPU.
    void move(Slot& slot, Frame frame, bool reply, bool send) {
        const unsigned bytes = reply ? frame.reply_bytes : frame.bytes;
        auto* direct = link.direct.get();
        if (direct && bytes <= direct->capacity()) {
            const unsigned idx = static_cast<unsigned>(frame.ticket % depth);
            hipEvent_t event = send ? tx_done[idx] : rx_done[idx];
            start_direct(slot, frame, reply, send);
            hip_check(hipEventRecord(event, transfer));
            bool saw_not_ready = false;
            const auto done = [&] {
                const auto status = hipEventQuery(event);
                if (status == hipErrorNotReady) {
                    saw_not_ready = true;
                    return false;
                }
                if (status != hipSuccess) {
                    if (const auto why = direct->failure(); !why.empty()) throw std::runtime_error(why);
                    hip_check(status);
                }
                if (saw_not_ready && hipPeekAtLastError() == hipErrorNotReady) (void)hipGetLastError();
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
        move_host(slot, frame, reply, send);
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

    struct ProgressOps {
        State& state;
        const Responder& replay_fn;
        bool saw_not_ready = false;

        [[nodiscard]] bool cancelled() const noexcept { return state.cancel.load(std::memory_order_acquire); }
        [[nodiscard]] bool link_lost() const noexcept { return state.lost.load(std::memory_order_acquire); }
        [[nodiscard]] bool has_replay() const noexcept { return static_cast<bool>(replay_fn); }

        [[nodiscard]] std::pair<std::uint64_t, bool> mailbox() const noexcept {
            const auto value = state.last.load(std::memory_order_acquire);
            return {value & ~closed_bit, (value & closed_bit) != 0U};
        }
        [[nodiscard]] bool producer_ready(std::uint64_t ticket, unsigned slot) const noexcept {
            return std::atomic_ref(state.tx[slot].cpu->flag.done).load(std::memory_order_acquire) == ticket;
        }
        [[nodiscard]] Frame read_frame(unsigned slot) const noexcept {
            return state.tx[slot].cpu->header;
        }
        void validate(const Frame& frame, std::uint64_t ticket) const {
            state.validate(frame, ticket);
        }
        [[nodiscard]] bool can_async_send(const Frame& frame) const noexcept {
            auto* direct = state.link.direct.get();
            return direct != nullptr && frame.bytes <= direct->capacity();
        }
        [[nodiscard]] bool can_async_reply(const Frame& frame) const noexcept {
            auto* direct = state.link.direct.get();
            return direct != nullptr && frame.reply_bytes <= direct->capacity();
        }
        void post_send(std::uint64_t, unsigned slot, const Frame& frame) {
            state.link.host->send(std::as_bytes(std::span(&frame, 1)));
            auto& out = state.tx[slot];
            auto* direct = state.link.direct.get();
            if (direct && frame.bytes <= direct->capacity()) {
                state.start_direct(out, frame, false, true);
                if (frame.reply_bytes > direct->capacity())
                    hip_check(hipEventRecord(state.tx_done[slot], state.transfer));
                return;
            }
            state.move_host(out, frame, false, true);
        }
        [[nodiscard]] detail::PollStatus poll_send(std::uint64_t, unsigned slot, const Frame& frame) {
            auto* direct = state.link.direct.get();
            if (!direct || frame.bytes > direct->capacity()) return detail::PollStatus::ready;
            // All-direct path: transfer stream orders scatter before gather, and direct->start(receive)
            // collects the TX job before posting RX, avoiding a redundant synchronous send event poll.
            if (frame.reply_bytes <= direct->capacity()) {
                if (const auto why = direct->failure(); !why.empty()) throw std::runtime_error(why);
                return detail::PollStatus::ready;
            }
            return query_event(state.tx_done[slot], direct);
        }
        [[nodiscard]] bool post_reply(std::uint64_t, unsigned slot, const Frame& frame) {
            auto& in = state.rx[slot];
            auto* direct = state.link.direct.get();
            if (direct && frame.reply_bytes <= direct->capacity()) {
                state.start_direct(in, frame, true, false);
                hip_check(hipEventRecord(state.rx_done[slot], state.transfer));
                return true;
            }
            state.move_host(in, frame, true, false);
            if (direct && frame.bytes <= direct->capacity()) {
                if (const auto why = direct->failure(); !why.empty()) throw std::runtime_error(why);
            }
            return false;
        }
        [[nodiscard]] detail::PollStatus poll_reply(std::uint64_t, unsigned slot, const Frame&) {
            return query_event(state.rx_done[slot], state.link.direct.get());
        }
        void on_link_loss(const char* why) noexcept {
            std::fprintf(stderr, "cooperative link lost: %s\n", why ? why : "unknown");
            state.abort_link();
        }
        void release_waiters() { state.release_waiters(); }
        void replay(std::uint64_t ticket, unsigned slot, const Frame& frame) {
            if (saw_not_ready && hipPeekAtLastError() == hipErrorNotReady) (void)hipGetLastError();
            saw_not_ready = false;
            auto& out = state.tx[slot];
            auto& in = state.rx[slot];
            // Keep the acquire word private until replay has finished.
            auto stage = out.producer(ticket | (UINT64_C(1) << 63U));
            stage.data = in.gpu + 1;
            replay_fn(frame, out.gpu + 1, stage, state.transfer);
            state.published(out, stage.token);
        }
        void publish(std::uint64_t ticket, unsigned slot) noexcept {
            std::atomic_ref(state.rx[slot].cpu->flag.ready).store(ticket, std::memory_order_release);
        }

    private:
        [[nodiscard]] detail::PollStatus query_event(hipEvent_t event, DeviceExchange* direct) {
            const auto status = hipEventQuery(event);
            if (status == hipErrorNotReady) {
                saw_not_ready = true;
                return detail::PollStatus::pending;
            }
            if (status != hipSuccess) {
                if (direct) {
                    if (const auto why = direct->failure(); !why.empty()) throw std::runtime_error(why);
                }
                hip_check(status);
            }
            if (saw_not_ready && hipPeekAtLastError() == hipErrorNotReady) (void)hipGetLastError();
            saw_not_ready = false;
            if (direct) {
                if (const auto why = direct->failure(); !why.empty()) throw std::runtime_error(why);
            }
            return detail::PollStatus::ready;
        }
    };

    void progress(const Responder& replay) {
        hip_check(hipSetDevice(device));
        detail::MultiTicketProgress<Frame, depth, Clock::time_point, Clock::duration> machine(depth, timeout);
        ProgressOps ops{*this, replay};
        for (;;) {
            if (cancel.load(std::memory_order_acquire)) return;
            const auto step = machine.step(ops, Clock::now());
            if (step.done) return;
            if (step.progressed) continue;
            if (!machine.empty()) {
#if defined(__x86_64__)
                __builtin_ia32_pause();
#endif
                continue;
            }
            const auto ticket = machine.next_admit();
            const auto until = Clock::now() + std::chrono::microseconds(spin);
            // The high bit wakes an idle worker at shutdown. Drain the
            // low-bit ticket count unless the owner explicitly cancelled.
            const auto posted = [&] {
                if (cancel.load(std::memory_order_acquire)) return true;
                const auto v = last.load(std::memory_order_acquire);
                return (v & closed_bit) != 0U || (v & ~closed_bit) >= ticket;
            };
            if (!dist::wait_until(until, posted, [&] { return cancel.load(std::memory_order_acquire); }, [] {})) {
                std::unique_lock lock(wake_mu);
                wake_cv.wait(lock, posted);
            }
            if (cancel.load(std::memory_order_acquire)) return;
            const auto observed = last.load(std::memory_order_acquire);
            if ((observed & ~closed_bit) < ticket) {
                if (observed & closed_bit) return;
                continue;
            }
            published(tx[ticket % depth], ticket);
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
#endif // !defined(STRIX_COOP_CHANNEL_PROGRESS_ONLY)
