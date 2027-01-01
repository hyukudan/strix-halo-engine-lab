// Pure-host distributed transport primitives: CRC-32C, in-process memory pair,
// USB4 layout/topology/host streams, and cross-OS TCP transport (zero HIP dependencies).
#include "strix/crc32c.hpp"
#include "strix/env_flags.hpp"
#include "strix/dist/communicator.hpp"
#include "strix/dist/deadline.hpp"
#include "dist/usb4_sysfs.hpp"
#include "strix/dist/usb4_link_speed.hpp"
#include "strix/serve/json.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#ifdef _MSC_VER
#pragma comment(lib, "ws2_32.lib")
#endif
#else
#include "dist_pairing_rules.hpp"
#include "dist/worker_affinity.hpp"
#include "dist_latency_trace.hpp"
#include "dist_stream_link.hpp"
#include "xport/small_progress.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

namespace strix::dist {
namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("dist transport: " + what); }

bool pair_failure_notice_enabled() {
    static const bool enabled = strix::envcfg::flag("STRIX_PAIR_FAILURE_NOTICE", true);
    return enabled;
}

inline void cpu_relax() noexcept {
#if defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}

// In-process pair: each direction is a queue of whole messages.
struct Channel {
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<std::vector<std::byte>> messages;
    bool closed = false;
    std::optional<pair::Failure> notice;
};
class MemoryTransport final : public Transport {
public:
    MemoryTransport(std::shared_ptr<Channel> out, std::shared_ptr<Channel> in) : out_(std::move(out)), in_(std::move(in)) {}
    void send(std::span<const std::byte> message) override {
        {
            std::unique_lock lock(out_->mutex);
            if (out_->closed) {
                lock.unlock();
                lock = std::unique_lock(in_->mutex);
                check_closed(*in_);
            }
            out_->messages.emplace_back(message.begin(), message.end());
        }
        out_->ready.notify_one();
    }
    void receive(std::span<std::byte> message) override {
        std::unique_lock lock(in_->mutex);
        if (!in_->ready.wait_for(lock, std::chrono::seconds(30), [&] { return in_->closed || !in_->messages.empty(); })) {
            record_failure({pair::Failure::unknown_rank, pair::FailureReason::link});
            fail("in-process receive timed out");
        }
        if (in_->closed) check_closed(*in_);
        auto front = std::move(in_->messages.front());
        in_->messages.pop_front();
        if (front.size() != message.size()) fail("in-process message size differs from the expected size");
        std::memcpy(message.data(), front.data(), front.size());
    }
    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override {
        send(out);
        receive(in);
    }
    [[nodiscard]] std::chrono::milliseconds control_timeout() const noexcept override { return std::chrono::seconds(30); }
    [[nodiscard]] std::string name() const override { return "memory"; }
    [[nodiscard]] bool verifies_delivery() const noexcept override { return true; }  // the bytes never leave the process
    [[nodiscard]] bool in_process() const noexcept override { return true; }
    [[nodiscard]] bool supports_peer_abort() const noexcept override { return true; }
    void abort(const std::string&) override {
        {
            std::scoped_lock lock(out_->mutex, in_->mutex);
            out_->closed = in_->closed = true;
        }
        out_->ready.notify_all();
        in_->ready.notify_all();
    }

private:
    void notify_failure(pair::Failure failure) override {
        if (!pair_failure_notice_enabled()) return;
        std::lock_guard lock(out_->mutex);
        if (!out_->closed) out_->notice = failure;
    }
    [[noreturn]] void check_closed(const Channel& incoming) {
        if (incoming.notice) {
            record_failure(*incoming.notice);
#if !defined(_WIN32)
            throw link::PeerAbort(*incoming.notice);
#else
            throw std::runtime_error("peer rank " + std::to_string(incoming.notice->rank) + " aborted: " +
                                     pair::failure_name(incoming.notice->reason));
#endif
        }
        record_failure({pair::Failure::unknown_rank, pair::FailureReason::link});
        fail("in-process channel closed");
    }
    std::shared_ptr<Channel> out_, in_;
};

using usb4::read_text;
bool exists(const std::string& path) {
#if !defined(_WIN32)
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0;
#else
    std::error_code ec;
    return std::filesystem::exists(path, ec);
#endif
}

#if !defined(_WIN32)
// Runs one job at a time on a persistent thread (the progress thread of a transport or stream). After a
// job it spins briefly for the next one (the exchanges of consecutive layers come close together), then
// sleeps; the caller spins for completion.
// How long an idle worker spins before it sleeps (STRIX_DIST_SPIN_US, default 300): a job posted within the window
// starts without a wake-up.
std::chrono::microseconds worker_spin() {
    // strict: a malformed or negative value throws std::invalid_argument naming the variable (never an anonymous
    // stoll failure), and the read happens at the first Worker, not during static initialisation
    static const auto us = [] {
        return std::chrono::microseconds(strix::env_number<long long>("STRIX_DIST_SPIN_US", 300LL, 0LL, 3'600'000'000LL));
    }();
    return us;
}

class Worker {
public:
    explicit Worker(bool small_spin = xport::SmallProgress::parse(envcfg::text("STRIX_XPORT_SMALL_SPIN")))
        : small_spin_(small_spin), thread_([this] { run(); }) {}
    // Runs this worker on one CPU only (the communicator's progress thread: STRIX_DIST_PROGRESS_CPU).
    void pin(int cpu) { pin_worker(thread_, cpu); }
    void name(const std::string& value) {
        if (const int e = pthread_setname_np(thread_.native_handle(), value.c_str()); e != 0)
            fail("dist: cannot name worker: " + std::string(std::strerror(e)));
    }
    void idle_spin(std::chrono::microseconds duration) {
        idle_spin_us_.store(duration.count(), std::memory_order_relaxed);
    }
    ~Worker() { stop_and_join(); }
    Worker(const Worker&) = delete;
    Worker& operator=(const Worker&) = delete;
    void post(std::function<void()> job) {
        if (stop_.load(std::memory_order_relaxed)) throw std::logic_error("dist: worker is retired");
        // The previous job must have finished before job_ / error_ are rewritten (wait_until() may return false while
        // it still runs). A job that finished its work is granted a short window to publish completion.
        for (unsigned i = 0; !idle(); ++i) {
            if (i >= 2'000'000U) throw std::logic_error("dist: worker post() while the previous job is still running");
            cpu_relax();
        }
        if (latency::enabled()) {
            const auto context = latency::context();
            job_ = [context, job = std::move(job)] {
                latency::context() = context;
                latency::mark("worker_run");
                job();
                latency::mark("worker_done");
            };
            latency::mark("worker_post");
        } else {
            job_ = std::move(job);
        }
        error_ = nullptr;
        {
            // Publication and retirement take the same lock: a job is either published before stop_and_join() sets
            // stop_ (then retirement completes it as cancelled if it never ran) or refused here, never published to
            // a worker that already joined.
            std::lock_guard lock(mutex_);
            if (stop_.load(std::memory_order_relaxed)) throw std::logic_error("dist: worker is retired");
            posted_.fetch_add(1U, std::memory_order_release);
        }
        wake_.notify_one();
    }
    void rethrow_completed_error() const {
        if (error_) std::rethrow_exception(error_);
    }
    // Called after cancelling the owning transport. Its worker still borrows
    // the caller's span, so storage release must wait for actual completion.
    // This is a retirement fence on the error path, with no active polling.
    void retire_after_abort() {
        stop_and_join();
        rethrow_completed_error();
    }
    // Cancellation (Communicator::cancel_pending, after the transport was aborted): join the thread. A job that never
    // ran completes as cancelled, so a caller still waiting on this worker wakes with that error; the object stays
    // valid for such callers (it is released with the communicator), and a later post() refuses.
    void retire_cancelled() {
        stop_and_join();
        if (!idle()) {
            error_ = std::make_exception_ptr(std::runtime_error("dist exchange: cancelled"));
            finished_.store(posted_.load(std::memory_order_relaxed), std::memory_order_release);
        }
    }
    // The same with a deadline: false if the job has not finished by then (it keeps running).
    bool wait_until(std::chrono::steady_clock::time_point deadline) {
        if (!dist::wait_until(deadline, [this] { return idle(); }, [] { return false; }, [] { cpu_relax(); }))
            return false;
        rethrow_completed_error();
        return true;
    }
    // Acquires the previous job's result and error.
    [[nodiscard]] bool idle() const {
        return finished_.load(std::memory_order_acquire) == posted_.load(std::memory_order_relaxed);
    }

private:
    void stop_and_join() {
        {
            std::lock_guard lock(mutex_);
            stop_.store(true, std::memory_order_release);
        }
        wake_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

    void run() {
        std::uint64_t seen = 0;
        while (true) {
            if (small_spin_) {
                const auto spin_budget = std::chrono::microseconds(idle_spin_us_.load(std::memory_order_relaxed));
                xport::spin_small_mailbox([&] {
                    return posted_.load(std::memory_order_acquire) != seen || stop_.load(std::memory_order_acquire);
                }, [] { cpu_relax(); }, std::min(spin_budget, xport::SmallProgress::mailbox_spin));
            } else {
                const auto spin_end = std::chrono::steady_clock::now() +
                    std::chrono::microseconds(idle_spin_us_.load(std::memory_order_relaxed));
                for (; std::chrono::steady_clock::now() < spin_end; cpu_relax()) {
                    if (posted_.load(std::memory_order_acquire) != seen || stop_.load(std::memory_order_acquire)) break;
                }
            }
            if (posted_.load(std::memory_order_acquire) == seen) {
                std::unique_lock lock(mutex_);
                wake_.wait(lock, [&] { return stop_.load(std::memory_order_acquire) || posted_.load(std::memory_order_acquire) != seen; });
            }
            if (stop_.load(std::memory_order_acquire)) return;
            ++seen;
            try { job_(); } catch (...) { error_ = std::current_exception(); }
            finished_.store(seen, std::memory_order_release);
        }
    }
    std::mutex mutex_;
    std::condition_variable wake_;
    std::function<void()> job_;
    std::exception_ptr error_;
    // posted_ is written by the poster and spun on by the worker; finished_ is written by the worker and spun on by the
    // poster. Each has its own cache line, and the rarely written words follow on a third.
    alignas(64) std::atomic<std::uint64_t> posted_{0};
    alignas(64) std::atomic<std::uint64_t> finished_{0};
    alignas(64) std::atomic<bool> stop_{false};
    std::atomic<std::int64_t> idle_spin_us_{worker_spin().count()};
    const bool small_spin_;
    std::thread thread_;
};

// No-progress timeout of a USB4 host stream: STRIX_DIST_USB4_TIMEOUT_MS when set, else `fallback`. The data path
// (Usb4HostTransport) and the pairing/probe loops below share it, so a stalled peer fails them on the same budget.
std::chrono::milliseconds usb4_stream_timeout(std::chrono::milliseconds fallback = std::chrono::milliseconds(120000)) {
    return std::chrono::milliseconds(envcfg::number<std::int64_t>("STRIX_DIST_USB4_TIMEOUT_MS", fallback.count(), 1, max_wait_ms.count()));
}

// Pairing and probe transfers on non-blocking streams. The success path is the plain write/read loop; only the
// EAGAIN/EINTR retry reads the clock (every 1024 retries; each transfer re-arms the no-progress deadline), so a peer
// that stalls or died fails the startup/recalibration probe with a clear error instead of hanging the joined workers.
void write_all(int fd, std::span<const std::byte> bytes, const char* what) {
    const auto timeout = usb4_stream_timeout();
    std::chrono::steady_clock::time_point deadline{};
    bool armed = false; // the no-progress clock starts at the first checked retry after the last transfer
    std::uint32_t retries = 0;
    std::size_t done = 0;
    while (done < bytes.size()) {
        const auto n = ::write(fd, bytes.data() + done, bytes.size() - done);
        if (n < 0 && (errno == EINTR || errno == EAGAIN)) {
            if ((++retries & 1023U) == 0U) {
                const auto now = std::chrono::steady_clock::now();
                if (!armed) { deadline = now + timeout; armed = true; }
                else if (now >= deadline)
                    fail(std::string(what) + " write: no progress within " + std::to_string(timeout.count()) + " ms (" +
                     std::to_string(done) + "/" + std::to_string(bytes.size()) + " bytes; peer stalled or gone)");
            }
            cpu_relax();
            continue;
        }
        if (n <= 0) fail(std::string(what) + " write failed: " + std::strerror(errno));
        done += static_cast<std::size_t>(n);
        armed = false;
    }
}
void read_all(int fd, std::span<std::byte> bytes, const char* what) {
    const auto timeout = usb4_stream_timeout();
    std::chrono::steady_clock::time_point deadline{};
    bool armed = false; // the no-progress clock starts at the first checked retry after the last transfer
    std::uint32_t retries = 0;
    std::size_t done = 0;
    while (done < bytes.size()) {
        const auto n = ::read(fd, bytes.data() + done, bytes.size() - done);
        if (n < 0 && (errno == EINTR || errno == EAGAIN)) {
            if ((++retries & 1023U) == 0U) {
                const auto now = std::chrono::steady_clock::now();
                if (!armed) { deadline = now + timeout; armed = true; }
                else if (now >= deadline)
                    fail(std::string(what) + " read: no progress within " + std::to_string(timeout.count()) + " ms (" +
                     std::to_string(done) + "/" + std::to_string(bytes.size()) + " bytes; peer stalled or gone)");
            }
            cpu_relax();
            continue;
        }
        if (n == 0) fail(std::string(what) + " closed");
        if (n < 0) fail(std::string(what) + " read failed: " + std::strerror(errno));
        done += static_cast<std::size_t>(n);
        armed = false;
    }
}

using link::errno_text;  // the stream errors read the same on the raw and the integrity path

// Per-stream integrity (src/dist_stream_link.hpp): sequence + CRC32C + acknowledgement + bounded resend on every host-path
// byte. STRIX_DIST_USB4_INTEGRITY=0 turns it off (rank 0's choice travels in the pairing plan); the other knobs tune it:
// STRIX_DIST_USB4_PIECE (payload bytes per unit), _LOSS_MS (half a unit silent for this long = a lost frame),
// _ACK_MS (unacknowledged retained pieces are resent after this long, doubling), _LINGER_US (send() waits this long for
// the acknowledgement before it keeps a copy), _RESENDS (resends of one damaged piece before the hard error).
bool usb4_integrity_wanted() {
    return strix::envcfg::flag("STRIX_DIST_USB4_INTEGRITY", true, strix::EnvFlagMatch::exact);
}
// STRIX_DIST_SINGLE_CRC (default 1 since the two-node device receipt; =0: the two-pass payload CRC, the earlier
// default): the chunked host pipeline takes the CRC-32C of each chunk from the links' piece CRCs and closes a
// collective with a seal (Communicator::Pipeline). Both ranks must set it the same: the USB4 pairing refuses a
// mismatch by name, and the first chunk does where there was no pairing.
bool single_crc_wanted() { return strix::envcfg::flag("STRIX_DIST_SINGLE_CRC", true); }
constexpr const char* single_crc_mismatch = "the ranks disagree on the single-CRC contract (STRIX_DIST_SINGLE_CRC must match on both ranks)";

link::Options usb4_link_options(std::chrono::milliseconds timeout) {
    link::Options o;
    o.timeout = timeout;
    const auto number = [](const char* key, unsigned long long fallback) {
        const char* v = strix::envcfg::text(key);  // recorded in the env receipt
        return v && *v ? std::stoull(v) : fallback;
    };
    o.piece = static_cast<std::size_t>(std::clamp<unsigned long long>(number("STRIX_DIST_USB4_PIECE", o.piece), 4096ULL, 1ULL << 30U));
    o.loss = std::chrono::milliseconds(number("STRIX_DIST_USB4_LOSS_MS", static_cast<unsigned long long>(o.loss.count())));
    o.ack = std::chrono::milliseconds(number("STRIX_DIST_USB4_ACK_MS", static_cast<unsigned long long>(o.ack.count())));
    o.linger = std::chrono::microseconds(number("STRIX_DIST_USB4_LINGER_US", static_cast<unsigned long long>(o.linger.count())));
    o.attempts = static_cast<unsigned>(std::clamp<unsigned long long>(number("STRIX_DIST_USB4_RESENDS", o.attempts), 1ULL, 64ULL));
    o.spin = strix::envcfg::flag("STRIX_DIST_USB4_SPIN", false);
    return o;
}

// Ownership starts in the factory, before copying names or allocating the
// transport. Moving the whole set leaves the previous owner empty.
struct Usb4Streams {
    explicit Usb4Streams(std::vector<int>&& fds) noexcept : values(std::move(fds)) {}
    Usb4Streams(Usb4Streams&& other) noexcept { values.swap(other.values); }
    ~Usb4Streams() { for (int fd : values) if (fd >= 0) (void)::close(fd); }
    std::vector<int> values;
};

// Host path of USB4 streams. Each stream has a persistent writer and a persistent reader, so a stream's
// part of a message is written and read at the same time and messages of any size go through (a writer
// that ran ahead of its reader blocked once a part exceeded what the two rings buffer). Every transfer
// waits in poll() slices with a deadline and an abort flag: when one stream fails (ENODEV, ETIMEDOUT,
// the peer's CLOSE, the deadline), the other transfers stop, every stream is closed (the peer sees CLOSE
// on its open streams and fails at once instead of waiting) and the transport refuses further use.
// Messages are split in proportion to integer weights at 64-byte boundaries; messages shorter than
// `min_part` bytes per stream use fewer streams (the first k of the order, which alternates cables).
class Usb4HostTransport final : public Transport, public link::VerifiedExchange {
public:
    Usb4HostTransport(Usb4Streams fds, std::vector<std::string> names, std::vector<std::uint32_t> weights,
                      std::size_t min_part = 0, std::chrono::milliseconds timeout = std::chrono::milliseconds(120000),
                      bool integrity = usb4_integrity_wanted(), std::vector<std::unique_ptr<link::Link>> links = {})
        : names_(std::move(names)), streams_{std::move(fds)}, weights_(std::move(weights)), min_part_(min_part), timeout_(timeout),
          integrity_(integrity), links_(std::move(links)) {
        if (fds_.empty() || fds_.size() > 8U || names_.size() != fds_.size() || weights_.size() != fds_.size()) {
            fail("usb4 host transport takes one to eight streams, each with a name and a weight");
        }
        for (const auto w : weights_)
            if (w == 0U) {
                fail("usb4 host transport weights must be positive");
            }
        timeout_ = usb4_stream_timeout(timeout_);
        // Every read and write is non-blocking (poll() bounds the waits: deadline, abort), whoever opened the streams.
        for (const int fd : fds_)
            if (const int flags = ::fcntl(fd, F_GETFL); flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
                const int error = errno;
                fail(std::string("usb4 host transport: cannot make a stream non-blocking: ") + std::strerror(error));
            }
        // The links carry the sequence/acknowledgement state of each stream (the open probe already used them).
        if (integrity_) {
            if (links_.empty())
                for (std::size_t k = 0; k < fds_.size(); ++k)
                    links_.push_back(std::make_unique<link::Link>(fds_[k], names_[k], usb4_link_options(timeout_)));
            if (links_.size() != fds_.size()) {
                fail("usb4 host transport: one integrity link per stream");
            }
            for (auto& l : links_) l->set_abort(&aborted_);
        } else {
            links_.clear();
        }
        // STRIX_DIST_USB4_EAGER=N: messages of at most N bytes are moved on the calling thread, with no hand-off to the
        // per-stream threads. Every direction of every stream progresses in one poll loop, so a part larger than what
        // a stream buffers cannot deadlock two ranks that both write before they read.
        // Default 65536 since P17.3 (deepseek41 pair, layout 1: R1 decode +2.8 %, R6 / batch equal, same bits); =0 off.
        eager_ = std::min<std::size_t>(envcfg::number<std::size_t>("STRIX_DIST_USB4_EAGER", 65536), std::size_t{1} << 20U);
        small_spin_ = xport::SmallProgress::parse(envcfg::text("STRIX_XPORT_SMALL_SPIN"), eager_);
        // Validate both maps before starting any thread. Workers own their
        // joins. The service thread is the last fallible construction step.
        const auto cpus = [this](const char* key, const char* text) {
            auto result = worker_cpus(key, text);
            if (!result.empty() && result.size() != fds_.size())
                fail(std::string(key) + ": needs exactly one CPU per stream");
            return result;
        };
        const auto write_cpus = cpus("STRIX_DIST_USB4_WRITE_CPUS", envcfg::text("STRIX_DIST_USB4_WRITE_CPUS"));
        const auto read_cpus = cpus("STRIX_DIST_USB4_READ_CPUS", envcfg::text("STRIX_DIST_USB4_READ_CPUS"));
        for (std::size_t i = 0; i < fds_.size(); ++i) {
            writers_.push_back(std::make_unique<Worker>(small_spin_));
            readers_.push_back(std::make_unique<Worker>(small_spin_));
            if (!write_cpus.empty()) writers_.back()->pin(write_cpus[i]);
            if (!read_cpus.empty()) readers_.back()->pin(read_cpus[i]);
            if (latency::enabled() || !write_cpus.empty()) writers_.back()->name("u4-w" + std::to_string(i));
            if (latency::enabled() || !read_cpus.empty()) readers_.back()->name("u4-r" + std::to_string(i));
        }
        if (integrity_) servicer_ = std::thread([this] { service_loop(); });
    }
    [[nodiscard]] std::chrono::milliseconds control_timeout() const noexcept override { return timeout_; }
    ~Usb4HostTransport() override {
        if (traffic_) std::fprintf(stderr, "%s\n", traffic().c_str());
        stop_servicer();
        if (integrity_) {
            // Retained pieces the peer may still ask for, then one receipt line (the counters of every stream).
            if (!poisoned_.load(std::memory_order_acquire))
                for (auto& l : links_) l->drain(std::chrono::milliseconds(3000));
            std::fprintf(stderr, "%s\n", integrity_line().c_str());
        }
        aborted_.store(true, std::memory_order_release);
        writers_.clear();
        readers_.clear();
        close_all();
    }
    void send(std::span<const std::byte> message) override { run(&message, nullptr); }
    void receive(std::span<std::byte> message) override { run(nullptr, &message); }
    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override {
        if (out.size() != in.size()) fail("usb4 exchange: both directions carry the same size");
        run(&out, &in, nullptr, nullptr, small_spin_ && xport::SmallProgress::eligible(out.size()));
    }
    void exchange_overlapped(std::span<const std::byte> out, std::span<std::byte> in, void (*on_wire)(void*), void* context) override {
        if (out.size() != in.size()) fail("usb4 exchange: both directions carry the same size");
        run(&out, &in, on_wire, context, small_spin_ && xport::SmallProgress::eligible(out.size()));
    }
    // Latency-bound caller (xport::Channel with eager_bytes, e.g. a decode Channel): messages up to eager_bytes (at most
    // the env cap, 1 MiB) take the eager poll loop instead of the per-stream threads. STRIX_DIST_USB4_EAGER=0 keeps
    // every message on the threads (the transport's off switch wins).
    void exchange_eager(std::span<const std::byte> out, std::span<std::byte> in, std::size_t eager_bytes) override {
        if (out.size() != in.size()) fail("usb4 exchange: both directions carry the same size");
        run(&out, &in, nullptr, nullptr, small_spin_ && xport::SmallProgress::eligible(out.size()), eager_bytes);
    }
    // link::VerifiedExchange: the same exchanges, with the CRC-32C of each whole message folded from the piece CRCs of
    // the streams' links (digests_of) instead of a second pass over the buffers.
    void exchange_verified(std::span<const std::byte> out, std::span<std::byte> in, std::size_t eager_bytes,
                           link::ExchangeDigests* digests, bool resendable) override {
        if (out.size() != in.size()) fail("usb4 exchange: both directions carry the same size");
        run(&out, &in, nullptr, nullptr, small_spin_ && xport::SmallProgress::eligible(out.size()), eager_bytes, Bulk::none, resendable);
        if (digests) *digests = digests_of(out.size());
    }
    // A bulk chunk of a run on the stream threads: each writer returns once its part is handed to the driver (no wait for
    // the peer's acknowledgement, no copy); `out` stays resendable in place until settle_pipelined().
    void exchange_pipelined(std::span<const std::byte> out, std::span<std::byte> in, bool last, link::ExchangeDigests* digests) override {
        if (out.size() != in.size()) fail("usb4 exchange: both directions carry the same size");
        run(&out, &in, nullptr, nullptr, false, 0, integrity_ ? (last ? Bulk::last : Bulk::chunk) : Bulk::none);
        if (digests) *digests = digests_of(out.size());
    }
    void settle_pipelined() override {
        if (!integrity_) return;
        if (poisoned_.load(std::memory_order_acquire)) {
            std::lock_guard lock(root_mutex_);
            fail("usb4 host transport: unusable after an earlier stream failure (" + (poison_.empty() ? root_ : poison_) + ")");
        }
        try {
            for (std::size_t k = 0; k < links_.size(); ++k) on_link(k, [&] { links_[k]->settle(); });
        } catch (...) {
            if (!aborted_.load(std::memory_order_acquire))
                abort_pair({pair::Failure::unknown_rank, pair::FailureReason::worker}, "USB4 pipelined chunks were not acknowledged");
            close_all();
            poisoned_ = true;
            {
                std::lock_guard lock(root_mutex_);
                poison_ = root_.empty() ? std::string("aborted") : root_;
            }
            fail(poison_ + " (all streams closed; the peer rank sees them close)");
        }
    }
    // Kept out of line: GCC 13 with -fsanitize=undefined turns the speculatively inlined secondary-base thunk of this
    // call into "unreachable" in Pipeline::cleanup() (the plain build makes an ordinary indirect call either way).
    [[gnu::noinline]] void release_pipelined() noexcept override {
        // After a failure the service thread may still be inside a pass over a retained chunk: it has left before the
        // owner frees that buffer. (A healthy transport settled every chunk: nothing refers to it.)
        if (!aborted_.load(std::memory_order_acquire) && !poisoned_.load(std::memory_order_acquire)) return;
        try {
            stop_servicer();
        } catch (...) {
        }
    }
    // Both ranks the same table (the pairing carries rank 0's in its plan).
    void set_stream_table(const std::array<std::pair<std::size_t, std::size_t>, 4>& table) { table_ = table; }
    [[nodiscard]] std::string name() const override {
        std::string out = "usb4-host:";
        for (std::size_t k = 0; k < names_.size(); ++k)
            out += (k ? "," : "") + names_[k] + (fds_.size() > 1U ? "*" + std::to_string(weights_[k]) : "");
        if (min_part_) out += " (min part " + std::to_string(min_part_) + " B)";
        for (std::size_t i = 0; i < table_.size() && table_[i].second; ++i)
            out += std::string(i ? "," : " (streams ") + (table_[i].first == SIZE_MAX ? std::string("inf") : std::to_string(table_[i].first)) + ":" +
                   std::to_string(table_[i].second) + (i + 1U == table_.size() || !table_[i + 1U].second ? ")" : "");
        if (eager_) out += " (eager up to " + std::to_string(eager_) + " B)";
        if (!integrity_) out += " (integrity off)";
        return out;
    }
    // With the integrity links every path (eager, striped, threaded) hands over only units whose sequence and CRC32C
    // matched; a unit that cannot be repaired ends the call with an error instead of reaching the caller.
    [[nodiscard]] bool verifies_delivery() const noexcept override { return integrity_; }
    [[nodiscard]] link::PipelinedExchange* pipelined_exchange() noexcept override { return integrity_ ? this : nullptr; }
    link::Link& integrity_diagnostic_link() {
        if (links_.empty()) throw std::invalid_argument("USB4 fault injection needs host-stream integrity");
        return *links_.front();
    }
    // "usb4 integrity: clean (N pieces out, M in)" or the counters of every stream that saw damage.
    [[nodiscard]] std::string integrity_line() const {
        if (!integrity_) return "usb4 integrity: off";
        std::uint64_t out_pieces = 0, in_pieces = 0;
        bool clean = true;
        for (const auto& l : links_) {
            out_pieces += l->counters().pieces_out.load();
            in_pieces += l->counters().pieces_in.load();
            clean = clean && l->clean();
        }
        std::string text = "usb4 integrity: " + std::string(clean ? "clean" : "REPAIRED") + " (" + std::to_string(out_pieces) + " pieces out, " +
                           std::to_string(in_pieces) + " in)";
        if (!clean)
            for (const auto& l : links_) text += "; " + l->summary();
        return text;
    }

private:
    // Streams used for a message of `size` bytes, and stream k's part of it.
    [[nodiscard]] std::size_t streams_for(std::size_t size) const {
        for (std::size_t i = 0; i < table_.size() && table_[i].second; ++i)
            if (size <= table_[i].first) return std::clamp<std::size_t>(table_[i].second, 1U, fds_.size());
        if (!min_part_) return fds_.size();
        return std::clamp<std::size_t>(size / min_part_, 1U, fds_.size());
    }
    [[nodiscard]] std::pair<std::size_t, std::size_t> part_bounds(std::uint64_t size, std::size_t k, std::size_t used) const {
        std::uint64_t total = 0, before = 0, through = 0;
        for (std::size_t j = 0; j < used; ++j) {
            total += weights_[j];
            if (j < k) before += weights_[j];
            if (j <= k) through += weights_[j];
        }
        const auto begin = k == 0U ? 0U : (size * before / total) & ~std::uint64_t{63};
        const auto end = k + 1U == used ? size : (size * through / total) & ~std::uint64_t{63};
        return {static_cast<std::size_t>(begin), static_cast<std::size_t>(end)};
    }
    template <class Span> Span part(Span message, std::size_t k, std::size_t used) const {
        const auto [begin, end] = part_bounds(message.size(), k, used);
        return message.subspan(begin, end - begin);
    }
    // The digests of the exchange that just returned on this thread: stream k's link folded the piece CRCs of its part
    // (computed over the caller's buffers while the bytes moved); the parts are folded here in message order. No payload
    // byte is read. Not verified (the caller then checks the buffers itself) without links or when a link has no
    // complete digest.
    [[nodiscard]] link::ExchangeDigests digests_of(std::size_t size) {
        link::ExchangeDigests d;
        if (!integrity_) return d;
        const std::size_t used = streams_for(size);
        // The shift factor of a part depends on its size alone, and a run of exchanges repeats its sizes (the chunks of
        // a collective, the messages of a decode step): the last factor per stream is kept, so the fold is one multiply
        // per direction and part.
        thread_local std::array<std::pair<std::size_t, std::uint32_t>, 8> shifts{};
        std::uint32_t tx = 0, rx = 0;
        bool first = true;
        for (std::size_t k = 0; k < used; ++k) {
            const auto [begin, end] = part_bounds(size, k, used);
            if (begin == end) continue;  // no part of this message on stream k
            const auto sent = links_[k]->sent_digest(), received = links_[k]->received_digest();
            if (!sent || !received) return {};
            if (first) {
                tx = *sent;
                rx = *received;
                first = false;
                continue;
            }
            auto& [bytes, shift] = shifts[k];
            if (bytes != end - begin) {
                shift = link::crc_shift(end - begin);
                bytes = end - begin;
            }
            tx = link::crc_append(tx, *sent, shift);
            rx = link::crc_append(rx, *received, shift);
        }
        d.tx_crc32c = tx;
        d.rx_crc32c = rx;
        d.verified = true;
        return d;
    }
    // The service thread works on these descriptors: it stops before any of them is closed (a closed number may be reused).
    void stop_servicer() {
        servicer_stop_.store(true, std::memory_order_release);
        std::lock_guard lock(servicer_mutex_);
        if (servicer_.joinable() && servicer_.get_id() != std::this_thread::get_id()) servicer_.join();
    }
    void close_all() {
        stop_servicer();
        std::lock_guard lock(fds_mutex_); // abort() may be switching them to /dev/null on another thread
        for (auto& fd : fds_)
            if (fd >= 0) { ::close(fd); fd = -1; }
    }
    // Waits until `fd` is ready for `events` in short slices, so an abort or the deadline stops the wait. The
    // descriptors stay non-blocking: no read or write can sleep in the kernel past the deadline or an abort.
    void wait_ready(std::size_t k, short events, std::chrono::steady_clock::time_point deadline, const char* what) {
        if (spin_) return;
        while (true) {
            if (aborted_.load(std::memory_order_acquire)) throw Aborted{};
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) fail_stream(k, std::string(what) + ": no progress within " + std::to_string(timeout_.count()) + " ms");
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            pollfd p{fds_[k], events, 0};
            const int ready = ::poll(&p, 1, static_cast<int>(std::min<long long>(left, 50)));
            if (ready < 0) {
                if (errno == EINTR) continue;
                fail_stream(k, std::string(what) + ": poll: " + errno_text(errno));
            }
            if (ready == 0) continue;
            stats_[k].revents.store(p.revents, std::memory_order_relaxed);
            if (p.revents & POLLNVAL) fail_stream(k, std::string(what) + ": descriptor closed");
            return; // ready, or an error/hang-up that the read or write reports precisely
        }
    }
    // Link errors name the stream already; they fail the transport like any stream failure.
    template <class F> void on_link(std::size_t k, F&& f) {
        try {
            f();
        } catch (const link::Stopped&) {
            throw Aborted{};
        } catch (const link::PeerAbort& e) {
            record_failure(e.failure);
            fail_text(k, e.what());
        } catch (const link::Error& e) {
            fail_text(k, e.what());
        }
    }
    enum class Bulk { none, chunk, last };  // exchange_pipelined: a chunk of a run, the last one before the settle
    void write_part(std::size_t k, std::span<const std::byte> bytes, Bulk bulk = Bulk::none) {
        if (integrity_) {
            latency::mark("stream_write_begin", k);
            auto& st = stats_[k];
            const auto begin_ns = traffic_ ? now_ns() : 0U;
            st.want_w.store(bytes.size(), std::memory_order_relaxed);
            st.done_w.store(0, std::memory_order_relaxed);
            on_link(k, [&] {
                if (bulk == Bulk::none) links_[k]->send(bytes);
                else links_[k]->send_pipelined(bytes, bulk == Bulk::last);
            });
            st.done_w.store(bytes.size(), std::memory_order_relaxed);
            st.last_w.store(now_ns(), std::memory_order_relaxed);
            if (traffic_) {
                const auto end_ns = now_ns();
                st.bytes_w.fetch_add(bytes.size(), std::memory_order_relaxed);
                st.busy_w.fetch_add(end_ns - begin_ns, std::memory_order_relaxed);
                st.fin_w.store(end_ns, std::memory_order_relaxed);
            }
            latency::mark("stream_write_end", k);
            return;
        }
        latency::mark("stream_write_begin", k);
        std::size_t done = 0;
        auto deadline = std::chrono::steady_clock::now() + timeout_;
        auto& st = stats_[k];
        const auto begin_ns = traffic_ ? now_ns() : 0U;
        st.want_w.store(bytes.size(), std::memory_order_relaxed);
        st.done_w.store(0, std::memory_order_relaxed);
        while (done < bytes.size()) {
            wait_ready(k, POLLOUT, deadline, "write");
            latency::mark("write_syscall_begin", bytes.size() - done);
            const auto n = ::write(fds_[k], bytes.data() + done, bytes.size() - done);
            const int call_errno = errno;
            latency::mark("write_syscall_end", n > 0 ? static_cast<std::uint64_t>(n) : 0U);
            errno = call_errno;
            if (n > 0) {
                done += static_cast<std::size_t>(n);
                st.done_w.store(done, std::memory_order_relaxed);
                st.last_w.store(now_ns(), std::memory_order_relaxed);
                deadline = std::chrono::steady_clock::now() + timeout_;
                continue;
            }
            if (n < 0 && (errno == EINTR || errno == EAGAIN)) {
                if (aborted_.load(std::memory_order_acquire)) throw Aborted{};
                if (spin_) cpu_relax();
                if (std::chrono::steady_clock::now() >= deadline) fail_stream(k, "write: no progress within " + std::to_string(timeout_.count()) + " ms");
                continue;
            }
            fail_stream(k, n == 0 ? std::string("write returned 0") : "write: " + errno_text(errno));
        }
        if (traffic_) {
            const auto end_ns = now_ns();
            st.bytes_w.fetch_add(bytes.size(), std::memory_order_relaxed);
            st.busy_w.fetch_add(end_ns - begin_ns, std::memory_order_relaxed);
            st.fin_w.store(end_ns, std::memory_order_relaxed);
        }
        latency::mark("stream_write_end", k);
    }
    void read_part(std::size_t k, std::span<std::byte> bytes) {
        if (integrity_) {
            latency::mark("stream_read_begin", k);
            auto& st = stats_[k];
            const auto begin_ns = traffic_ ? now_ns() : 0U;
            st.want_r.store(bytes.size(), std::memory_order_relaxed);
            st.done_r.store(0, std::memory_order_relaxed);
            on_link(k, [&] { links_[k]->receive(bytes); });
            st.done_r.store(bytes.size(), std::memory_order_relaxed);
            st.last_r.store(now_ns(), std::memory_order_relaxed);
            if (traffic_) {
                const auto end_ns = now_ns();
                st.bytes_r.fetch_add(bytes.size(), std::memory_order_relaxed);
                st.busy_r.fetch_add(end_ns - begin_ns, std::memory_order_relaxed);
                st.fin_r.store(end_ns, std::memory_order_relaxed);
            }
            latency::mark("stream_read_end", k);
            return;
        }
        latency::mark("stream_read_begin", k);
        std::size_t done = 0;
        auto deadline = std::chrono::steady_clock::now() + timeout_;
        auto& st = stats_[k];
        const auto begin_ns = traffic_ ? now_ns() : 0U;
        st.want_r.store(bytes.size(), std::memory_order_relaxed);
        st.done_r.store(0, std::memory_order_relaxed);
        while (done < bytes.size()) {
            wait_ready(k, POLLIN, deadline, "read");
            latency::mark("read_syscall_begin", bytes.size() - done);
            const auto n = ::read(fds_[k], bytes.data() + done, bytes.size() - done);
            const int call_errno = errno;
            latency::mark("read_syscall_end", n > 0 ? static_cast<std::uint64_t>(n) : 0U);
            errno = call_errno;
            if (n > 0) {
                done += static_cast<std::size_t>(n);
                st.done_r.store(done, std::memory_order_relaxed);
                st.last_r.store(now_ns(), std::memory_order_relaxed);
                deadline = std::chrono::steady_clock::now() + timeout_;
                continue;
            }
            if (n == 0) fail_stream(k, "the peer closed the stream (its rank failed or exited)");
            if (errno == EINTR || errno == EAGAIN) {
                if (aborted_.load(std::memory_order_acquire)) throw Aborted{};
                if (spin_) cpu_relax();
                if (std::chrono::steady_clock::now() >= deadline) fail_stream(k, "read: no progress within " + std::to_string(timeout_.count()) + " ms");
                continue;
            }
            fail_stream(k, "read: " + errno_text(errno));
        }
        if (traffic_) {
            const auto end_ns = now_ns();
            st.bytes_r.fetch_add(bytes.size(), std::memory_order_relaxed);
            st.busy_r.fetch_add(end_ns - begin_ns, std::memory_order_relaxed);
            st.fin_r.store(end_ns, std::memory_order_relaxed);
        }
        latency::mark("stream_read_end", k);
    }
    // The eager path: every unfinished direction of every used stream in one loop on the calling thread. Each pass
    // tries the reads and writes (non-blocking); a pass without progress polls them all, in slices so an abort or the
    // deadline (no progress on any of them for the timeout) ends the wait. Partial reads and writes are the norm.
    // on_wire (if any) runs once, in the first pass after which every write is handed to the driver (the reads then wait
    // for the peer), or at the end.
    void eager(const std::span<const std::byte>* out, const std::span<std::byte>* in, std::size_t used, void (*on_wire)(void*) = nullptr,
               void* context = nullptr, bool small_ordered = false, bool resendable = false) {
        if (integrity_) {
            eager_links(out, in, used, on_wire, context, small_ordered, resendable);
            return;
        }
        std::array<std::span<const std::byte>, 8> wpart{};
        std::array<std::span<std::byte>, 8> rpart{};
        std::array<std::size_t, 8> wdone{}, rdone{};
        std::size_t open = 0, wopen = 0;
        for (std::size_t k = 0; k < used; ++k) {
            auto& st = stats_[k];
            if (out) {
                wpart[k] = part(*out, k, used);
                st.want_w.store(wpart[k].size(), std::memory_order_relaxed);
                st.done_w.store(0, std::memory_order_relaxed);
                open += !wpart[k].empty();
                wopen += !wpart[k].empty();
            }
            if (in) {
                rpart[k] = part(*in, k, used);
                st.want_r.store(rpart[k].size(), std::memory_order_relaxed);
                st.done_r.store(0, std::memory_order_relaxed);
                open += !rpart[k].empty();
            }
        }
        auto deadline = std::chrono::steady_clock::now() + timeout_;
        // One spin budget per exchange, never renewed by partial reads/writes.
        const auto spin_deadline = small_ordered ? std::chrono::steady_clock::now() + xport::SmallProgress::wire_spin
                                                : std::chrono::steady_clock::time_point{};
        std::array<pollfd, 16> fds{};
        std::array<std::size_t, 16> stream{};
        while (open) {
            bool moved = false;
            for (std::size_t k = 0; k < used; ++k) {
                auto& st = stats_[k];
                if (wdone[k] < wpart[k].size()) {
                    const auto n = ::write(fds_[k], wpart[k].data() + wdone[k], wpart[k].size() - wdone[k]);
                    if (n > 0) {
                        wdone[k] += static_cast<std::size_t>(n);
                        st.done_w.store(wdone[k], std::memory_order_relaxed);
                        st.last_w.store(now_ns(), std::memory_order_relaxed);
                        moved = true;
                        open -= wdone[k] == wpart[k].size();
                        wopen -= wdone[k] == wpart[k].size();
                    } else if (n == 0 || (errno != EAGAIN && errno != EINTR)) {
                        fail_stream(k, n == 0 ? std::string("write returned 0") : "write: " + errno_text(errno));
                    }
                }
                if (rdone[k] < rpart[k].size()) {
                    const auto n = ::read(fds_[k], rpart[k].data() + rdone[k], rpart[k].size() - rdone[k]);
                    if (n > 0) {
                        rdone[k] += static_cast<std::size_t>(n);
                        st.done_r.store(rdone[k], std::memory_order_relaxed);
                        st.last_r.store(now_ns(), std::memory_order_relaxed);
                        moved = true;
                        open -= rdone[k] == rpart[k].size();
                    } else if (n == 0) {
                        fail_stream(k, "the peer closed the stream (its rank failed or exited)");
                    } else if (errno != EAGAIN && errno != EINTR) {
                        fail_stream(k, "read: " + errno_text(errno));
                    }
                }
            }
            if (on_wire && !wopen && open) {
                on_wire(context);
                on_wire = nullptr;
                continue; // the reads may have progressed meanwhile: try them before polling
            }
            if (!open) break;
            if (aborted_.load(std::memory_order_acquire)) throw Aborted{};
            const auto now = std::chrono::steady_clock::now();
            if (moved) { deadline = now + timeout_; continue; }
            if (now >= deadline) {
                std::size_t k = 0;
                while (wdone[k] == wpart[k].size() && rdone[k] == rpart[k].size()) ++k;
                fail_stream(k, std::string(wdone[k] < wpart[k].size() ? "write" : "read") + ": no progress within " + std::to_string(timeout_.count()) + " ms");
            }
            if (spin_) { cpu_relax(); continue; }
            if (small_ordered && now < spin_deadline) { cpu_relax(); continue; }
            std::size_t n = 0;
            for (std::size_t k = 0; k < used; ++k) {
                const short events = static_cast<short>((wdone[k] < wpart[k].size() ? POLLOUT : 0) | (rdone[k] < rpart[k].size() ? POLLIN : 0));
                if (events) { fds[n] = pollfd{fds_[k], events, 0}; stream[n++] = k; }
            }
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            const int ready = ::poll(fds.data(), static_cast<nfds_t>(n), static_cast<int>(std::clamp<long long>(left, 0, 50)));
            if (ready < 0 && errno != EINTR) fail_stream(stream[0], "poll: " + errno_text(errno));
            for (std::size_t i = 0; ready > 0 && i < n; ++i) {
                if (!fds[i].revents) continue;
                stats_[stream[i]].revents.store(fds[i].revents, std::memory_order_relaxed);
                if (fds[i].revents & POLLNVAL) fail_stream(stream[i], "descriptor closed");
            }
        }
        if (on_wire) on_wire(context);
    }
    // The eager path over the integrity links: the same single-thread loop, in units. No acknowledgement wait: a small
    // message is copied, handed to the driver and the call returns; its ACK is read by a later call (Link::service).
    // `resendable`: this message is kept (a copy) until acknowledged even without the small-message copy
    // (STRIX_DIST_USB4_SMALL_RESEND=0, the default).
    void eager_links(const std::span<const std::byte>* out, const std::span<std::byte>* in, std::size_t used, void (*on_wire)(void*),
                     void* context, bool small_ordered, bool resendable = false) {
        std::array<bool, 8> wbusy{}, rbusy{};
        std::size_t open = 0, wopen = 0;
        const bool keep = small_resend_ || resendable;
        // The service thread keeps off these links until the call returns (no heap: the guards live in this frame).
        // STRIX_DIST_USB4_EAGER_OWN (default 1; =0 off): an exchange is this thread sending and receiving, so it is each link's
        // only data thread: it takes the link outright (Link::Exclusive) and then moves the message without taking a
        // lock again. A one-way call may run beside the opposite direction's thread (a mux reader and its senders): it
        // stays a plain user, and so does every call with the switch at 0 (the earlier default: every step takes the locks).
        const bool own_links = eager_own_ && out != nullptr && in != nullptr;
        std::array<std::optional<link::Link::Exclusive>, 8> own;
        const auto release_all = [&]() noexcept {
            for (std::size_t k = 0; k < used; ++k) own[k]->release();
        };
        for (std::size_t k = 0; k < used; ++k) own[k].emplace(*links_[k], own_links);
        for (std::size_t k = 0; k < used; ++k) {
            auto& st = stats_[k];
            if (out) {
                const auto piece = part(*out, k, used);
                st.want_w.store(piece.size(), std::memory_order_relaxed);
                st.done_w.store(0, std::memory_order_relaxed);
                if (!piece.empty()) {
                    on_link(k, [&] { own[k]->begin_send(piece, keep, keep); });
                    wbusy[k] = true;
                    ++open;
                    ++wopen;
                }
            }
            if (in) {
                const auto piece = part(*in, k, used);
                st.want_r.store(piece.size(), std::memory_order_relaxed);
                st.done_r.store(0, std::memory_order_relaxed);
                if (!piece.empty()) {
                    own[k]->begin_receive(piece);
                    rbusy[k] = true;
                    ++open;
                }
            }
        }
        auto deadline = std::chrono::steady_clock::now() + timeout_;
        const auto spin_deadline = small_ordered ? std::chrono::steady_clock::now() + xport::SmallProgress::wire_spin
                                                : std::chrono::steady_clock::time_point{};
        std::array<pollfd, 8> fds{};
        std::array<std::size_t, 8> stream{};
        std::array<std::uint64_t, 8> seen{};
        while (open) {
            bool moved = false;
            for (std::size_t k = 0; k < used; ++k) {
                if (!wbusy[k] && !rbusy[k]) continue;
                seen[k] = links_[k]->news();  // before the pass: a change after it must not be slept through
                on_link(k, [&] { moved |= own[k]->progress(rbusy[k]); });
                if (wbusy[k] && own[k]->send_written()) {
                    wbusy[k] = false;
                    --open;
                    --wopen;
                    stats_[k].done_w.store(stats_[k].want_w.load(std::memory_order_relaxed), std::memory_order_relaxed);
                    stats_[k].last_w.store(now_ns(), std::memory_order_relaxed);
                }
                if (rbusy[k] && own[k]->received()) {
                    rbusy[k] = false;
                    --open;
                    stats_[k].done_r.store(stats_[k].want_r.load(std::memory_order_relaxed), std::memory_order_relaxed);
                    stats_[k].last_r.store(now_ns(), std::memory_order_relaxed);
                }
            }
            if (on_wire && !wopen && open) {
                on_wire(context);
                on_wire = nullptr;
                continue;
            }
            if (!open) break;
            if (aborted_.load(std::memory_order_acquire)) throw Aborted{};
            const auto now = std::chrono::steady_clock::now();
            if (moved) { deadline = now + timeout_; continue; }
            if (now >= deadline) {
                std::size_t k = 0;
                while (!wbusy[k] && !rbusy[k]) ++k;
                release_all();  // the report reads the link's state under its own locks
                fail_stream(k, std::string(wbusy[k] ? "write" : "read") + ": no progress within " + std::to_string(timeout_.count()) + " ms (" +
                                   links_[k]->state() + ")");
            }
            if (spin_) { cpu_relax(); continue; }
            if (small_ordered && now < spin_deadline) { cpu_relax(); continue; }
            // Sleep only on what this thread may poll: the Link poll ownership (wait_round's rule). A link that
            // another thread polls is not read here (that thread pumps its input and wakes us through news());
            // only its write room is polled, and then for 1 ms at most.
            // The links are given back for the sleep (the poll claim and the service thread take their locks) and
            // taken again after it, whatever way this round ends.
            release_all();
            struct Reacquire {
                std::array<std::optional<link::Link::Exclusive>, 8>& guards;
                std::size_t count;
                bool wanted;
                ~Reacquire() {
                    for (std::size_t i = 0; wanted && i < count; ++i) (void)guards[i]->acquire();
                }
            } reacquire{own, used, own_links};
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            auto slice = static_cast<int>(std::clamp<long long>(left, 0, 20));
            std::size_t n = 0, foreign = used;
            bool changed = false;
            struct PollOwnership {
                std::array<link::Link*, 8> links{};
                std::size_t count = 0;
                ~PollOwnership() { for (std::size_t i = 0; i < count; ++i) links[i]->end_poll(); }
            } ownership;
            for (std::size_t k = 0; k < used && !changed; ++k) {
                if (!wbusy[k] && !rbusy[k]) continue;
                switch (links_[k]->claim_poll(seen[k])) {
                case link::Link::PollClaim::changed: changed = true; break;
                case link::Link::PollClaim::claimed:
                    ownership.links[ownership.count++] = links_[k].get();
                    fds[n] = pollfd{fds_[k], links_[k]->events(), 0};
                    stream[n++] = k;
                    break;
                case link::Link::PollClaim::other:
                    if (foreign == used) foreign = k;
                    if (links_[k]->events() & POLLOUT) {
                        fds[n] = pollfd{fds_[k], POLLOUT, 0};
                        stream[n++] = k;
                    }
                    break;
                }
            }
            if (changed) continue;  // the ownership guard releases what was claimed
            if (foreign != used) {
                if (n == 0) {
                    links_[foreign]->wait_news(seen[foreign], std::chrono::milliseconds(slice));
                    continue;
                }
                slice = std::min(slice, 1);
            }
            // A unit written or input pumped between the claim and here (no rx lock on the write side): no sleep.
            for (std::size_t i = 0; i < n && slice > 0; ++i)
                if (links_[stream[i]]->news() != seen[stream[i]]) slice = 0;
            const int ready = ::poll(fds.data(), static_cast<nfds_t>(n), slice);
            const int poll_errno = errno;
            if (ready < 0 && poll_errno != EINTR) fail_stream(stream[0], "poll: " + errno_text(poll_errno));
            for (std::size_t i = 0; ready > 0 && i < n; ++i) {
                if (!fds[i].revents) continue;
                stats_[stream[i]].revents.store(fds[i].revents, std::memory_order_relaxed);
                if (fds[i].revents & POLLNVAL) fail_stream(stream[i], "descriptor closed");
            }
        }
        if (on_wire) on_wire(context);
    }
    // Every link that has repair work (retained pieces, control units, a requested resend), whatever the calling threads
    // wait on: a peer that waits for a resend on a stream this rank is not using now still gets it, and a lost tail is
    // resent on its acknowledgement clock. Idle links cost a flag check every few milliseconds. A link failure here
    // fails the transport (the waiting threads leave on the abort flag with this cause).
    void service_loop() {
        std::array<pollfd, 8> fds{};
        while (!servicer_stop_.load(std::memory_order_acquire) && !aborted_.load(std::memory_order_acquire)) {
            std::size_t n = 0;
            try {
                for (std::size_t k = 0; k < links_.size(); ++k) {
                    if (!links_[k]->needs_service()) continue;
                    on_link(k, [&] { links_[k]->service(); });
                    // Write room only: polling for input would wake this thread on every unit a caller's next transfer
                    // brings (acknowledgements and requests are read on the next pass).
                    if (links_[k]->needs_service() && (links_[k]->service_events() & POLLOUT)) fds[n++] = pollfd{fds_[k], POLLOUT, 0};
                }
            } catch (const Aborted&) {
                return;
            } catch (const std::runtime_error&) {
                return;
            }
            if (n) (void)::poll(fds.data(), static_cast<nfds_t>(n), 2);
            else std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }
    struct Aborted {};
    [[noreturn]] void fail_text(std::size_t k, const std::string& text) {
        (void)k;
        record_failure({pair::Failure::unknown_rank, pair::FailureReason::link});
        {
            std::lock_guard lock(root_mutex_);
            if (root_.empty()) root_ = text;
        }
        aborted_.store(true, std::memory_order_release);
        fail(text);
    }
    [[noreturn]] void fail_stream(std::size_t k, const std::string& what) {
        fail_text(k, "usb4 stream " + names_[k] + ": " + what);
    }
    void run(const std::span<const std::byte>* out, const std::span<std::byte>* in, void (*on_wire)(void*) = nullptr,
             void* context = nullptr, bool small_ordered = false, std::size_t eager_hint = 0, Bulk bulk = Bulk::none,
             bool resendable = false) {
        if (poisoned_.load(std::memory_order_acquire)) {
            std::lock_guard lock(root_mutex_);
            fail("usb4 host transport: unusable after an earlier stream failure (" + (poison_.empty() ? root_ : poison_) + ")");
        }
        const std::size_t size = out ? out->size() : in->size();
        const std::size_t used = streams_for(size);
        // An explicit eager=0 still disables eager dispatch. Only the ordered
        // opt-in admits the slightly larger single-token attention frames here.
        const std::size_t eager_limit = eager_ != 0 ? std::max(eager_, std::min(eager_hint, std::size_t{1} << 20U)) : 0;
        // A pipelined chunk always goes to the stream threads (its pieces are retained in place until the settle).
        if (bulk == Bulk::none && (size <= eager_limit || (small_ordered && eager_ != 0))) {
            if (traffic_) {
                eager_messages_.fetch_add(1, std::memory_order_relaxed);
                eager_bytes_.fetch_add(size, std::memory_order_relaxed);
            }
            try {
                eager(out, in, used, on_wire, context, small_ordered, resendable);
                return;
            } catch (...) {
                if (!aborted_.load(std::memory_order_acquire))
                    abort_pair({pair::Failure::unknown_rank, pair::FailureReason::worker}, "USB4 eager exchange failed");
                close_all();
                poisoned_ = true;
                {
                    std::lock_guard lock(root_mutex_);
                    poison_ = root_.empty() ? std::string("aborted") : root_;
                }
                fail(poison_ + " (all streams closed; the peer rank sees them close)");
            }
        }
        for (std::size_t k = 0; k < used; ++k) {
            if (out) {
                const auto piece = part(*out, k, used);
                writers_[k]->post([this, k, piece, bulk] { guarded([&] { write_part(k, piece, bulk); }); });
            }
            if (in) {
                const auto piece = part(*in, k, used);
                readers_[k]->post([this, k, piece] { guarded([&] { read_part(k, piece); }); });
            }
        }
        std::exception_ptr first;
        try {
            if (on_wire) on_wire(context);  // the stream threads move the bytes meanwhile
        } catch (...) {
            first = std::current_exception();
            abort_pair({pair::Failure::unknown_rank, pair::FailureReason::worker}, "USB4 exchange callback failed");
        }
        const auto deadline = std::chrono::steady_clock::now() + timeout_;
        const auto finish = [&](Worker& worker) {
            try {
                if (worker.wait_until(deadline)) return;
                abort_pair({pair::Failure::unknown_rank, pair::FailureReason::deadline}, "USB4 stream worker timed out");
                worker.retire_after_abort();
            } catch (...) {
                if (!first) first = std::current_exception();
            }
        };
        for (std::size_t k = 0; k < used; ++k) {
            if (out) finish(*writers_[k]);
            if (in) finish(*readers_[k]);
        }
        if (aborted_.load(std::memory_order_acquire)) {
            // One stream failed: close every stream now (the peer reads CLOSE on the live ones and fails at
            // once), and keep the reason for any later call.
            close_all();
            poisoned_ = true;
            {
                std::lock_guard lock(root_mutex_);
                poison_ = root_.empty() ? std::string("aborted") : root_;
            }
            fail(poison_ + " (all streams closed; the peer rank sees them close)");
        }
        if (first) std::rethrow_exception(first);
        if (traffic_ && used > 1U) {  // completion skew of this message's parts (the bottleneck stream finished last)
            const auto skew = [&](bool write) {
                std::uint64_t lo = UINT64_MAX, hi = 0;
                std::size_t last = 0;
                for (std::size_t k = 0; k < used; ++k) {
                    const auto t = (write ? stats_[k].fin_w : stats_[k].fin_r).load(std::memory_order_relaxed);
                    lo = std::min(lo, t);
                    if (t >= hi) {
                        hi = t;
                        last = k;
                    }
                }
                (write ? skew_w_ns_ : skew_r_ns_).fetch_add(hi - lo, std::memory_order_relaxed);
                (write ? stats_[last].last_w_count : stats_[last].last_r_count).fetch_add(1, std::memory_order_relaxed);
            };
            striped_messages_.fetch_add(1, std::memory_order_relaxed);
            striped_bytes_.fetch_add(size, std::memory_order_relaxed);
            if (out) skew(true);
            if (in) skew(false);
        }
    }
    template <class F> void guarded(F&& f) {
        try { f(); } catch (const Aborted&) {
            throw std::runtime_error("dist transport: usb4 transfer stopped because another stream failed");
        }
    }
    std::vector<std::string> names_;
    // close_all() marks every closed descriptor -1, including on abort.
    Usb4Streams streams_;
    std::span<int> fds_{streams_.values};
    std::vector<std::uint32_t> weights_;
    std::size_t min_part_ = 0, eager_ = 0;
    std::array<std::pair<std::size_t, std::size_t>, 4> table_{}; // (message bytes up to, streams), STRIX_DIST_USB4_STREAMS
    std::chrono::milliseconds timeout_;
    bool integrity_ = true;
    std::vector<std::unique_ptr<link::Link>> links_;
    // STRIX_DIST_USB4_SMALL_RESEND (default 0 since the two-node device receipt; =1: the earlier default, every small
    // message kept until acknowledged). At 0 eager (small) messages go without a copy.
    // Damage to them is then detected (header CRC, sequence, payload CRC-32C) and fails the transport by name instead
    // of being repaired; each one saves a heap copy of at most the eager limit and an ACK unit. A small message behind
    // unacknowledged resendable pieces (a pipelined chunk) is kept with a copy whatever this says (Link::begin_send).
    const bool small_resend_ = strix::envcfg::flag("STRIX_DIST_USB4_SMALL_RESEND", false);
    // STRIX_DIST_USB4_EAGER_OWN (default 1; =0: the earlier default): see eager_links().
    const bool eager_own_ = strix::envcfg::flag("STRIX_DIST_USB4_EAGER_OWN", true);
    std::thread servicer_;
    std::mutex servicer_mutex_;
    std::atomic<bool> servicer_stop_{false};
    bool small_spin_ = false;
    const bool spin_ = strix::envcfg::flag("STRIX_DIST_USB4_SPIN", false);
    std::atomic<bool> aborted_{false};
    std::atomic<bool> poisoned_{false};
    // Per stream, for failure reports: bytes done / expected of the part in flight, last successful read and write
    // (steady ns), last poll events.
    // A stream's writer thread and reader thread each store into their own cache line (they ran on one before, and
    // every read()/write() of eight threads bounced it).
    struct StreamStats {
        // bytes_* / busy_* / fin_*: STRIX_DIST_USB4_TRAFFIC=1, striped parts only (eager messages are counted per transport).
        // last_*_count: written by every calling thread (a mux reader and its senders call concurrently): atomic.
        alignas(64) std::atomic<std::uint64_t> done_w{0};  // the writer's line starts here
        std::atomic<std::uint64_t> want_w{0}, last_w{0}, bytes_w{0}, busy_w{0}, fin_w{0}, last_w_count{0};
        alignas(64) std::atomic<std::uint64_t> done_r{0};  // the reader's line starts here
        std::atomic<std::uint64_t> want_r{0}, last_r{0}, bytes_r{0}, busy_r{0}, fin_r{0}, last_r_count{0};
        std::atomic<int> revents{0};
    };
    static_assert(sizeof(StreamStats) == 128 && alignof(StreamStats) == 64);
    // STRIX_DIST_USB4_TRAFFIC=1: per-stream bytes, busy time and completion skew, printed when the transport closes
    const bool traffic_ = strix::envcfg::flag("STRIX_DIST_USB4_TRAFFIC", false);
    std::atomic<std::uint64_t> eager_messages_{0}, eager_bytes_{0}, striped_messages_{0}, striped_bytes_{0}, skew_w_ns_{0}, skew_r_ns_{0};
    [[nodiscard]] std::string traffic() const {
        std::ostringstream out;
        const auto d = [](std::uint64_t v) { return static_cast<double>(v); };
        const auto rate = [&](std::uint64_t b, std::uint64_t ns) { return ns ? d(b) * 8.0 / d(ns) : 0.0; };  // Gb/s while busy
        out << "usb4 traffic: eager " << eager_messages_.load() << " msgs " << d(eager_bytes_.load()) / 1e6 << " MB; striped " << striped_messages_.load()
            << " msgs " << d(striped_bytes_.load()) / 1e6 << " MB, completion skew write " << d(skew_w_ns_.load()) / 1e6 << " ms read " << d(skew_r_ns_.load()) / 1e6
            << " ms";
        for (std::size_t k = 0; k < names_.size(); ++k) {
            const auto& st = stats_[k];
            const std::uint64_t bw = st.bytes_w.load(), tw = st.busy_w.load(), br = st.bytes_r.load(), tr = st.busy_r.load();
            out << "\n  " << names_[k] << " w " << d(bw) / 1e6 << " MB busy " << d(tw) / 1e6 << " ms (" << rate(bw, tw) << " Gb/s) last "
                << st.last_w_count.load() << "x; r " << d(br) / 1e6 << " MB busy " << d(tr) / 1e6 << " ms (" << rate(br, tr) << " Gb/s) last "
                << st.last_r_count.load() << "x";
        }
        return out.str();
    }
    std::array<StreamStats, 8> stats_{};
    static std::uint64_t now_ns() {
        return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
    }

public:
    [[nodiscard]] bool supports_peer_abort() const noexcept override { return true; }
    void notify_failure(pair::Failure failure) override {
        if (!integrity_ || !pair_failure_notice_enabled()) return;
        std::lock_guard lock(fds_mutex_);
        if (!aborted_.load(std::memory_order_acquire))
            for (const auto& stream : links_) stream->try_abort(failure);
    }
    void abort(const std::string& why) override {
        {
            std::lock_guard lock(root_mutex_);
            if (root_.empty()) root_ = why;
        }
        aborted_.store(true, std::memory_order_release); // stream threads leave within one poll slice (50 ms)
        // The streams close now (the peer sees CLOSE), but the descriptor numbers stay ours: dup2 puts /dev/null in
        // their place, so a thread still inside a read, write or poll cannot reach an unrelated file that reused the
        // number (an HTTP socket in the server). close_all() releases the numbers later.
        std::lock_guard lock(fds_mutex_);
        const int null_fd = ::open("/dev/null", O_RDWR | O_CLOEXEC);
        for (const int fd : fds_)
            if (fd >= 0) {
                if (null_fd >= 0) (void)::dup2(null_fd, fd);
                else (void)::shutdown(fd, SHUT_RDWR);
            }
        if (null_fd >= 0) ::close(null_fd);
        poisoned_.store(true, std::memory_order_release);
    }
    [[nodiscard]] std::string state() const override {
        std::ostringstream out;
        const auto now = now_ns();
        for (std::size_t k = 0; k < names_.size(); ++k) {
            const auto& st = stats_[k];
            const auto ago = [&](std::uint64_t t) { return t ? std::to_string((now - t) / 1000000U) + " ms ago" : std::string("never"); };
            out << (k ? "; " : "") << names_[k] << ": wrote " << st.done_w.load() << "/" << st.want_w.load() << " (last " << ago(st.last_w.load())
                << "), read " << st.done_r.load() << "/" << st.want_r.load() << " (last " << ago(st.last_r.load()) << "), revents 0x" << std::hex
                << st.revents.load() << std::dec;
            if (integrity_ && k < links_.size()) out << " [" << links_[k]->state() << "]";
        }
        if (integrity_) out << "; " << integrity_line();
        return out.str();
    }

private:
    std::mutex root_mutex_, fds_mutex_;
    std::string poison_, root_;
    std::vector<std::unique_ptr<Worker>> writers_, readers_;
};

void set_blocking(int fd, bool blocking) {
    const int flags = ::fcntl(fd, F_GETFL);
    if (flags < 0 || ::fcntl(fd, F_SETFL, blocking ? flags & ~O_NONBLOCK : flags | O_NONBLOCK) < 0)
        fail(std::string("fcntl failed: ") + std::strerror(errno));
}

// ---- Automatic pairing -------------------------------------------------------------------------------
constexpr std::uint64_t hello_magic = 0x4f4c4548584e5453ULL; // "STNXHELO"
constexpr std::uint64_t plan_magic = 0x4e414c50584e5453ULL;  // "STNXPLAN"
constexpr std::uint16_t pairing_version = 3; // 3: the plan carries the stream table and the calibration mode
constexpr std::size_t max_streams = 8;

struct Hello {
    std::uint64_t magic = hello_magic;
    std::uint64_t nonce = 0;
    std::uint64_t peer_nonce = 0;     // acknowledgement: the peer's nonce
    std::uint16_t version = pairing_version;
    std::uint16_t kind = 0;           // 1 hello, 2 acknowledgement
    std::uint32_t rank = 0;
    std::uint32_t stream = 0;         // the sender's candidate index
    std::uint32_t peer_stream = 0;    // acknowledgement: the peer's candidate index
    std::int32_t device = -1;         // the sender's tbstream number
    std::uint32_t generation = 0;     // the sender's open count of this stream
    std::uint32_t peer_generation = 0; // acknowledgement: the peer's generation
    char host[8] = {};
    std::uint32_t crc = 0;
};
static_assert(sizeof(Hello) == 64);
struct Plan {
    std::uint64_t magic = plan_magic;
    std::uint32_t version = pairing_version;
    std::uint32_t count = 0;
    std::uint32_t index[max_streams] = {};  // rank 0's candidate indices, in striping order
    std::uint32_t weight[max_streams] = {};
    std::uint32_t min_part = 0;  // bytes per stream below which a message uses fewer streams (rank 0's value)
    // STRIX_DIST_USB4_STREAMS (rank 0's): a message of at most streams_up_to[i] bytes (payload + trailer) uses the first
    // streams_count[i] streams of the striping order; the first matching entry wins, 0 entries: min_part decides.
    std::uint32_t streams_up_to[4] = {};
    std::uint8_t streams_count[4] = {};
    std::uint32_t flags = 0;     // plan_joint: the weights are recalibrated with every cable at once (rank 0's choice)
    std::uint32_t crc = 0;
    std::uint32_t pad[3] = {};
};
static_assert(sizeof(Plan) == 128);
constexpr std::uint32_t plan_joint = 1U;
constexpr std::uint32_t plan_integrity_off = 2U;  // rank 0 runs without per-stream integrity (STRIX_DIST_USB4_INTEGRITY=0)
constexpr std::uint32_t plan_single_crc = 4U;     // rank 0 runs the single-CRC pipeline contract (STRIX_DIST_SINGLE_CRC=1)

template <class T> std::uint32_t body_crc(const T& value) {
    return crc32c(std::span<const std::byte>(reinterpret_cast<const std::byte*>(&value), offsetof(T, crc)));
}
std::int32_t trailing_number(const std::string& text) {
    std::size_t i = text.size();
    while (i > 0U && text[i - 1U] >= '0' && text[i - 1U] <= '9') --i;
    return i == text.size() ? -1 : static_cast<std::int32_t>(std::stol(text.substr(i)));
}
std::string host_name() {
    char name[256] = {};
    if (::gethostname(name, sizeof(name) - 1U) != 0) return "?";
    return name;
}

struct Candidate {
    Usb4StreamPair info;
    std::string service;
    int fd = -1;
    bool dead = false;
    bool capability_refused = false;
    std::uint16_t refused_version = 0;
    // handshake state of the current open (generation)
    std::uint32_t generation = 0;
    std::chrono::steady_clock::time_point opened_at{}, last_hello{}, reopen_at{};
    std::array<std::byte, 64> in{};
    std::size_t have = 0;
    std::array<std::byte, 128> out{};
    std::size_t out_size = 0, out_done = 0;
    bool hello_ok = false;     // the peer's hello for this generation was received
    bool ack_ok = false;       // the peer acknowledged our hello of this generation
    bool reply_queued = false; // rank 0: hello + acknowledgement queued; rank 1: acknowledgement queued
    bool reply_written = false;
    Hello peer;
    std::size_t garbage = 0, reopens = 0, open_retries = 0;
    std::string last_error;
    std::vector<std::string> trace; // STRIX_DIST_USB4_DEBUG=1
};

std::vector<Candidate> layout_candidates(const Usb4AutoOptions& options, std::vector<std::string>& rejected) {
    std::string path = options.layout;
    if (path.empty()) {
        const char* env = strix::envcfg::text("STRIX_DIST_USB4_LAYOUT");
        path = env && *env ? env : "/run/usb4stream-layout.json";
    }
    std::ifstream file(path);
    if (!file) fail("cannot read the USB4 stream layout " + path);
    std::stringstream text;
    text << file.rdbuf();
    const auto layout = strix::serve::parse_json(text.str());
    if (!layout.is_object()) fail("the USB4 stream layout " + path + " is not an object");
    std::vector<std::string> exclude = options.exclude;
    if (const char* env = strix::envcfg::text("STRIX_DIST_USB4_EXCLUDE"); env && *env) {
        std::stringstream list(env);
        for (std::string item; std::getline(list, item, ',');) if (!item.empty()) exclude.push_back(item);
    }
    std::vector<Candidate> out;
    for (const auto& [key, entry] : layout.as_object()) {
        const auto slash = key.find('/');
        if (slash == std::string::npos || !entry.is_object()) continue; // "version", "topology"
        const auto* device = entry.find("device");
        if (!device || !device->is_string()) { rejected.push_back(key + ": no device in the layout"); continue; }
        Candidate c;
        c.info.key = key;
        c.info.device = device->as_string();
        c.service = key.substr(0, slash);
        if (std::find(exclude.begin(), exclude.end(), key) != exclude.end() ||
            std::find(exclude.begin(), exclude.end(), c.info.device) != exclude.end()) {
            rejected.push_back(key + " " + c.info.device + ": excluded");
            continue;
        }
        const auto reason = [&](const char* field) {
            const auto* r = entry.find(field);
            return r && r->is_string() ? " (" + r->as_string() + ")" : std::string();
        };
        // A stream in gpu_direct mode serves the GPU-direct path only (host read/write are refused there).
        if (const auto* cfg = entry.find("configfs"); cfg && cfg->is_string() && read_text(cfg->as_string() + "/gpu_direct") == "1") {
            rejected.push_back(key + " " + c.info.device + ": in gpu_direct mode (GPU-direct path)");
            continue;
        }
        // sysfs decides: the layout is written at one moment (boot, a probe) and its attached/openable
        // flags can be stale in either direction. Never open a stream whose service has no peer now
        // (its controller or link may be down).
        if (!exists(options.sysfs + "/" + c.service)) {
            const auto* attached = entry.find("attached");
            const bool layout_says = attached && attached->is_bool() && !attached->as_bool();
            rejected.push_back(key + " " + c.info.device + ": service " + c.service + " is not in " + options.sysfs +
                               " (no peer on that port)" + (layout_says ? "; the layout agrees" + reason("openable_reason") : std::string()));
            continue;
        }
        if (!exists(c.info.device)) { rejected.push_back(key + ": " + c.info.device + " does not exist"); continue; }
        const auto dot = c.service.rfind('.');
        c.info.xdomain = dot == std::string::npos ? c.service : c.service.substr(0, dot);
        const auto dash = c.info.xdomain.find('-');
        c.info.domain = dash == std::string::npos ? -1 : static_cast<std::int32_t>(usb4::leading_number(c.info.xdomain.substr(0, dash)));
        if (const auto* cable = entry.find("cable"); cable && cable->is_string()) c.info.cable = cable->as_string();
        if (const auto* local = entry.find("local"); local && local->is_object())
            if (const auto* port = local->find("usb4_port"); port && port->is_number()) c.info.usb4_port = static_cast<std::int32_t>(port->as_int());
        c.info.link_gbps = usb4::link_gbps(options.sysfs, c.info.xdomain);
        out.push_back(std::move(c));
    }
    std::sort(out.begin(), out.end(), [](const Candidate& a, const Candidate& b) { return a.info.key < b.info.key; });
    if (out.size() > max_streams) fail("more than " + std::to_string(max_streams) + " USB4 streams in the layout");
    return out;
}

bool pairing_debug() {
    static const bool debug = strix::envcfg::flag("STRIX_DIST_USB4_DEBUG", false);
    return debug;
}
void note(Candidate& c, const std::string& what) {
    if (!pairing_debug()) return;
    static const auto origin = std::chrono::steady_clock::now();
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - origin).count();
    c.trace.push_back(std::to_string(us) + "us " + what);
}
std::string describe(const Hello& h) {
    std::ostringstream out;
    out << (h.kind == 1U ? "hello" : h.kind == 2U ? "ack" : "kind?") << " rank " << h.rank << " stream " << h.stream << " gen "
        << h.generation << " nonce " << std::hex << (h.nonce & 0xffffU) << " peer_nonce " << (h.peer_nonce & 0xffffU) << std::dec
        << " peer_stream " << h.peer_stream << " peer_gen " << h.peer_generation;
    return out.str();
}

// The handshake. With the stream module in use, frames written before the peer has opened its end can
// hold back the later frames of that direction, so rank 0 never writes first: rank 1 sends hellos
// (every 250 ms) and, without an answer within 1.5 s of opening, closes the stream, waits 0.5 s (so
// that the CLOSE rank 0 sends while reopening finds no open end here) and opens it again with a new
// generation. Rank 0 answers each new (nonce, generation) hello with its hello and an acknowledgement
// in one write, and reopens at once when it reads the peer's CLOSE. Rank 1 acknowledges rank 0's hello.
// Every frame either side writes is consumed by the other inside the handshake, so the stream is clean
// afterwards.
struct Handshake {
    std::uint32_t rank;
    std::uint32_t peer;
    std::uint32_t role;
    std::uint16_t version = pairing_version;
    std::uint64_t nonce;
    std::string host;
    std::chrono::milliseconds answer{1500}, closed_wait{500}, resend{250};
};
Hello make(const Handshake& hs, const Candidate& c, std::uint32_t index, std::uint16_t kind) {
    Hello h;
    h.version = hs.version;
    h.nonce = hs.nonce; h.rank = hs.rank; h.stream = index; h.kind = kind; h.device = trailing_number(c.info.device);
    h.generation = c.generation;
    std::memcpy(h.host, hs.host.data(), std::min(hs.host.size(), sizeof(h.host)));
    if (kind == 2U) { h.peer_nonce = c.peer.nonce; h.peer_stream = c.peer.stream; h.peer_generation = c.peer.generation; }
    h.crc = body_crc(h);
    return h;
}
void queue(Candidate& c, const Hello& first, const Hello* second = nullptr) {
    std::memcpy(c.out.data(), &first, sizeof(first));
    c.out_size = sizeof(first);
    if (second) { std::memcpy(c.out.data() + sizeof(first), second, sizeof(*second)); c.out_size += sizeof(*second); }
    c.out_done = 0;
}
void open_stream(Candidate& c) {
    c.fd = ::open(c.info.device.c_str(), O_RDWR | O_CLOEXEC | O_NONBLOCK);
    if (c.fd < 0) {
        const int e = errno;
        c.last_error = std::string("open failed: ") + errno_text(e);
        // Transient right after the previous session's teardown (the driver's reset after DMA teardown can still be
        // pending, and the rings cannot be allocated yet): try again every 250 ms within the pairing deadline.
        if (e == ENOMEM || e == EBUSY || e == EAGAIN) {
            ++c.open_retries;
            c.reopen_at = std::chrono::steady_clock::now() + std::chrono::milliseconds(250);
            return;
        }
        c.dead = true;
        return;
    }
    if (c.open_retries) note(c, "opened after " + std::to_string(c.open_retries) + " transient open failure(s)");
    ++c.generation;
    c.opened_at = std::chrono::steady_clock::now();
    c.last_hello = {};
    c.have = 0; c.out_size = c.out_done = 0;
    c.hello_ok = c.ack_ok = c.reply_queued = c.reply_written = false;
    note(c, "opened generation " + std::to_string(c.generation));
}
void close_stream(Candidate& c, const std::string& why) {
    note(c, "closing: " + why);
    if (c.fd >= 0) ::close(c.fd);
    c.fd = -1;
    ++c.reopens;
}
bool handshake_done(const Candidate& c, std::uint32_t rank) {
    return rank == 0U ? c.reply_written && c.ack_ok : c.hello_ok && c.ack_ok && c.reply_written;
}
// One non-blocking step on one stream; returns true if anything moved.
bool handshake_step(Candidate& c, std::uint32_t index, const Handshake& hs) {
    const auto now = std::chrono::steady_clock::now();
    if (c.fd < 0) {
        if (now >= c.reopen_at) open_stream(c); // rank 0's reopen_at is in the past unless an open failed transiently
        return c.fd >= 0;
    }
    const auto lost = [&](const std::string& why) {
        close_stream(c, why);
        if (hs.role == 0U) open_stream(c);
        else c.reopen_at = std::chrono::steady_clock::now() + hs.closed_wait;
        return true;
    };
    bool moved = false;
    // Rank 1: hellos until rank 0 answers, then a fresh open if it does not.
    if (hs.role == 1U && !(c.hello_ok && c.ack_ok)) {
        if (now - c.opened_at > hs.answer) return lost("no answer within " + std::to_string(hs.answer.count()) + " ms");
        if (c.out_done == c.out_size && now - c.last_hello >= hs.resend) {
            queue(c, make(hs, c, index, 1U));
            c.last_hello = now;
        }
    }
    if (c.out_done == c.out_size && c.hello_ok && !c.reply_queued && (hs.role == 1U ? c.ack_ok : true)) {
        if (hs.role == 0U) {
            const auto hello = make(hs, c, index, 1U), ack = make(hs, c, index, 2U);
            queue(c, hello, &ack);
        } else {
            queue(c, make(hs, c, index, 2U));
        }
        c.reply_queued = true;
    }
    if (c.out_done < c.out_size) {
        const auto n = ::write(c.fd, c.out.data() + c.out_done, c.out_size - c.out_done);
        if (n > 0) {
            c.out_done += static_cast<std::size_t>(n);
            moved = true;
            if (c.out_done == c.out_size) {
                if (c.reply_queued && !c.reply_written) { c.reply_written = true; note(c, hs.role == 0U ? "wrote hello + ack" : "wrote ack"); }
                else note(c, "wrote hello");
            }
        } else if (n < 0 && errno != EAGAIN && errno != EINTR) {
            c.last_error = std::string("write: ") + std::strerror(errno);
            return lost(c.last_error);
        }
    }
    if (c.capability_refused && c.out_done == c.out_size)
        require_transport_agreement(hs.version, c.refused_version);
    const auto n = ::read(c.fd, c.in.data() + c.have, c.in.size() - c.have);
    if (n > 0) { c.have += static_cast<std::size_t>(n); moved = true; }
    else if (n == 0) { c.last_error = "peer closed the stream"; return lost("read end of stream (peer CLOSE)"); }
    else if (errno != EAGAIN && errno != EINTR) { c.last_error = std::string("read: ") + std::strerror(errno); return lost(c.last_error); }
    if (c.have == c.in.size()) {
        c.have = 0;
        Hello h;
        std::memcpy(&h, c.in.data(), sizeof(h));
        if (h.magic != hello_magic || h.crc != body_crc(h)) {
            ++c.garbage; // stale bytes of an earlier session (whole 64-byte units)
            note(c, "read garbage unit");
        } else if (hs.peer != unspecified_peer && h.rank != hs.peer) {
            note(c, "ignored hello from rank " + std::to_string(h.rank));
        } else if (h.version != hs.version) {
            // Send our hello before refusing so rank 1 also names the mismatch.
            // Drain it through the normal nonblocking handshake write path.
            if (hs.role == 0U && h.kind == 1U) {
                c.capability_refused = true;
                c.refused_version = h.version;
                queue(c, make(hs, c, index, 1U));
            } else require_transport_agreement(hs.version, h.version);
        } else if (h.kind == 1U) {
            const bool fresh = !c.hello_ok || h.nonce != c.peer.nonce || h.generation != c.peer.generation;
            note(c, "read " + describe(h) + (fresh ? "" : " (repeat)"));
            if (fresh) {
                c.peer = h;
                c.hello_ok = true;
                if (hs.role == 0U) { c.reply_queued = c.reply_written = c.ack_ok = false; }
            }
        } else if (h.kind == 2U && c.hello_ok && h.nonce == c.peer.nonce && h.generation == c.peer.generation &&
                   h.peer_nonce == hs.nonce && h.peer_stream == index && h.peer_generation == c.generation) {
            note(c, "read " + describe(h) + " (accepted)");
            c.ack_ok = true;
        } else {
            note(c, "read " + describe(h) + " (not for this open)");
            ++c.garbage;
        }
    }
    return moved;
}

// Version 2 used the same 128 bytes, with its CRC immediately after min_part and zero padding thereafter.
// Normalize it to Plan only inside this process; version 3 retains its existing wire representation.
Plan wire_plan(const Plan& plan) {
    Plan wire = plan;
    if (plan.version == 2U) {
        constexpr auto prefix = offsetof(Plan, streams_up_to);
        auto* bytes = reinterpret_cast<std::byte*>(&wire);
        const auto crc = crc32c(std::span<const std::byte>(bytes, prefix));
        std::memset(bytes + prefix, 0, sizeof(wire) - prefix);
        std::memcpy(bytes + prefix, &crc, sizeof(crc));
    }
    return wire;
}
void write_plan(int fd, const Plan& plan) {
    const Plan wire = wire_plan(plan);
    write_all(fd, std::span<const std::byte>(reinterpret_cast<const std::byte*>(&wire), sizeof(wire)), "usb4 plan");
}
Plan check_plan(Plan plan, std::uint32_t version = pairing_version) {
    bool crc_ok = false;
    if (version == 2U) {
        constexpr auto prefix = offsetof(Plan, streams_up_to);
        auto* bytes = reinterpret_cast<std::byte*>(&plan);
        std::uint32_t crc;
        std::memcpy(&crc, bytes + prefix, sizeof(crc));
        crc_ok = crc == crc32c(std::span<const std::byte>(bytes, prefix));
        std::memset(bytes + prefix, 0, sizeof(plan) - prefix);
        plan.crc = 0;
    } else {
        crc_ok = plan.crc == body_crc(plan);
    }
    if (plan.magic != plan_magic || !crc_ok || plan.version != version || plan.count > max_streams ||
        plan.count == 0U)
        fail("usb4 pairing: malformed plan from the peer");
    return plan;
}
// Pairing reads have a deadline (poll), so a peer that died or a link that went down mid-pairing fails
// the pairing instead of blocking it.
constexpr std::chrono::milliseconds plan_wait{20000};
Plan read_plan(int fd, std::uint32_t version = pairing_version) {
    Plan plan;
    auto* bytes = reinterpret_cast<std::byte*>(&plan);
    std::size_t done = 0;
    const auto deadline = std::chrono::steady_clock::now() + plan_wait;
    const char* spin_env = strix::envcfg::text("STRIX_DIST_USB4_SPIN");
    const bool spin = spin_env && std::string(spin_env) == "1";
    if (spin) {
        // busy_poll streams intentionally reject poll(). Keep pairing bounded
        // using the same explicit nonblocking mode as the data path.
        const int flags = ::fcntl(fd, F_GETFL);
        if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0)
            fail(std::string("usb4 pairing: cannot make plan read nonblocking: ") + std::strerror(errno));
    }
    while (done < sizeof(plan)) {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
        if (left <= 0) fail("usb4 pairing: no plan from the peer within " + std::to_string(plan_wait.count()) + " ms");
        if (!spin) {
            pollfd p{fd, POLLIN, 0};
            const int ready = ::poll(&p, 1, static_cast<int>(left));
            if (ready < 0 && errno == EINTR) continue;
            if (ready < 0 || (p.revents & (POLLERR | POLLHUP))) fail("usb4 pairing: the stream failed while waiting for the plan");
            if (ready == 0) continue;
        }
        const auto n = ::read(fd, bytes + done, sizeof(plan) - done);
        if (n == 0) fail("usb4 pairing: the peer closed the stream before the plan");
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN) { if (spin) cpu_relax(); continue; }
            fail(std::string("usb4 pairing: plan read failed: ") + std::strerror(errno));
        }
        done += static_cast<std::size_t>(n);
    }
    return check_plan(plan, version);
}
bool same_plan(const Plan& a, const Plan& b) {
    if (a.count != b.count || a.min_part != b.min_part || a.flags != b.flags) return false;
    for (std::uint32_t i = 0; i < a.count; ++i)
        if (a.index[i] != b.index[i] || a.weight[i] != b.weight[i]) return false;
    for (std::size_t i = 0; i < 4U; ++i)
        if (a.streams_up_to[i] != b.streams_up_to[i] || a.streams_count[i] != b.streams_count[i]) return false;
    return true;
}
// Rank 0 sends the plan on its first stream; rank 1 echoes it after checking it.
// With an integrity link the plan travels in its units (the probe already used that stream's sequence).
// `single_crc`: this rank's STRIX_DIST_SINGLE_CRC. Rank 0 states it in the plan's flags (the caller set it), rank 1 in
// pad[0] of its echo (v3 plans; zero when unset, so the bytes of an all-incumbent pairing are unchanged); each rank
// refuses a peer that says otherwise, by name, before any collective runs.
void agree(int fd, std::uint32_t rank, Plan& plan, link::Link* l = nullptr, bool single_crc = false) {
    plan.crc = body_crc(plan);
    const auto put = [&](const Plan& p) {
        if (!l) return write_plan(fd, p);
        const Plan wire = wire_plan(p);
        l->send(std::span<const std::byte>(reinterpret_cast<const std::byte*>(&wire), sizeof(wire)));
    };
    const auto get = [&](std::uint32_t version) {
        if (!l) return read_plan(fd, version);
        Plan got;
        l->receive(std::span<std::byte>(reinterpret_cast<std::byte*>(&got), sizeof(got)));
        return check_plan(got, version);
    };
    const bool contract = plan.version != 2U;  // v2 plans carry neither flags nor the echo word
    if (rank == 0U) {
        put(plan);
        const auto echo = get(plan.version);
        if (!same_plan(echo, plan)) fail("usb4 pairing: the peer did not echo the plan");
        if (contract && (echo.pad[0] != 0U) != single_crc) fail(std::string("usb4 pairing: ") + single_crc_mismatch);
    } else {
        const auto theirs = get(plan.version);
        bool ok = theirs.count == plan.count;
        for (std::uint32_t i = 0; ok && i < plan.count; ++i) ok = theirs.index[i] == plan.index[i];
        Plan echo = theirs;
        if (contract) echo.pad[0] = single_crc ? 1U : 0U;
        put(echo);
        if (!ok) fail("usb4 pairing: the two ranks disagree on the streams");
        if (contract && ((theirs.flags & plan_single_crc) != 0U) != single_crc) fail(std::string("usb4 pairing: ") + single_crc_mismatch);
        plan = theirs;
    }
}

double probe_exchange(const std::vector<int>& fds, std::size_t bytes, std::uint32_t rank, const std::vector<link::Link*>& links = {}) {
    const std::size_t count = fds.size();
    std::vector<std::vector<std::byte>> out(count), in(count);
    for (std::size_t k = 0; k < count; ++k) {
        const std::size_t size = (bytes / count) & ~std::size_t{63};
        out[k].resize(size);
        in[k].resize(size);
        for (std::size_t i = 0; i < size; ++i) out[k][i] = static_cast<std::byte>((i * 131U + k * 7U + rank) & 0xffU);
    }
    const auto start = std::chrono::steady_clock::now();
    // A writer and a reader per stream: the probe is larger than what a stream may buffer.
    std::vector<std::thread> threads;
    std::vector<std::exception_ptr> errors(2U * count);
    for (std::size_t k = 0; k < count; ++k) {
        threads.emplace_back([&, k] {
            try {
                if (links.empty()) write_all(fds[k], out[k], "usb4 probe");
                else links[k]->send(out[k]);
            } catch (...) { errors[2U * k] = std::current_exception(); }
        });
        threads.emplace_back([&, k] {
            try {
                if (links.empty()) read_all(fds[k], in[k], "usb4 probe");
                else links[k]->receive(in[k]);
            } catch (...) { errors[2U * k + 1U] = std::current_exception(); }
        });
    }
    for (auto& t : threads) t.join();
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    for (const auto& e : errors)
        if (e) std::rethrow_exception(e);
    for (std::size_t k = 0; k < count; ++k)
        for (std::size_t i = 0; i < in[k].size(); ++i)
            if (in[k][i] != static_cast<std::byte>((i * 131U + k * 7U + (1U - rank)) & 0xffU))
                fail("usb4 probe: corrupted bytes on stream " + std::to_string(k));
    return seconds;
}

// Every stream at once, stream k carrying parts[k] bytes each way: per stream, the seconds until both its write and its
// read are complete (the rate each stream really gets while all of them share the host).
std::vector<double> probe_joint(const std::vector<int>& fds, const std::vector<std::size_t>& parts, std::uint32_t rank,
                                const std::vector<link::Link*>& links = {}) {
    const std::size_t count = fds.size();
    std::vector<std::vector<std::byte>> out(count), in(count);
    for (std::size_t k = 0; k < count; ++k) {
        out[k].resize(parts[k]);
        in[k].resize(parts[k]);
        for (std::size_t i = 0; i < parts[k]; ++i) out[k][i] = static_cast<std::byte>((i * 131U + k * 7U + rank) & 0xffU);
    }
    std::vector<std::chrono::steady_clock::time_point> wend(count), rend(count);
    const auto start = std::chrono::steady_clock::now();
    std::vector<std::thread> threads;
    std::vector<std::exception_ptr> errors(2U * count);
    for (std::size_t k = 0; k < count; ++k) {
        threads.emplace_back([&, k] {
            try {
                if (links.empty()) write_all(fds[k], out[k], "usb4 joint probe");
                else links[k]->send(out[k]);
            } catch (...) { errors[2U * k] = std::current_exception(); }
            wend[k] = std::chrono::steady_clock::now();
        });
        threads.emplace_back([&, k] {
            try {
                if (links.empty()) read_all(fds[k], in[k], "usb4 joint probe");
                else links[k]->receive(in[k]);
            } catch (...) { errors[2U * k + 1U] = std::current_exception(); }
            rend[k] = std::chrono::steady_clock::now();
        });
    }
    for (auto& t : threads) t.join();
    for (const auto& e : errors)
        if (e) std::rethrow_exception(e);
    std::vector<double> seconds(count);
    for (std::size_t k = 0; k < count; ++k) {
        for (std::size_t i = 0; i < in[k].size(); ++i)
            if (in[k][i] != static_cast<std::byte>((i * 131U + k * 7U + (1U - rank)) & 0xffU))
                fail("usb4 joint probe: corrupted bytes on stream " + std::to_string(k));
        seconds[k] = std::chrono::duration<double>(std::max(wend[k], rend[k]) - start).count();
    }
    return seconds;
}

// STRIX_DIST_USB4_STREAMS="UP_TO:N,..." (UP_TO in message bytes incl. the 128-byte trailer, or "inf"; at most 4 entries,
// increasing): a message of at most UP_TO bytes uses the first N streams of the striping order (one per cable first).
void parse_stream_table(const char* text, std::uint32_t (&up_to)[4], std::uint8_t (&count)[4]) {
    std::stringstream input(text);
    std::size_t n = 0;
    std::uint64_t last = 0;
    for (std::string item; std::getline(input, item, ',');) {
        const auto colon = item.find(':');
        if (n == 4U || colon == std::string::npos) fail("STRIX_DIST_USB4_STREAMS: at most 4 UP_TO:N entries");
        const std::string limit = item.substr(0, colon);
        const std::uint64_t bytes = limit == "inf" ? UINT32_MAX : std::stoull(limit);
        const auto streams = std::stoul(item.substr(colon + 1U));
        if (bytes == 0U || bytes > UINT32_MAX || bytes <= last || streams == 0U || streams > max_streams)
            fail("STRIX_DIST_USB4_STREAMS: UP_TO increasing in 1..4294967295 (or inf), N in 1..8");
        up_to[n] = static_cast<std::uint32_t>(bytes);
        count[n] = static_cast<std::uint8_t>(streams);
        last = bytes;
        ++n;
    }
}

#endif // !defined(_WIN32)

// Cross-OS TCP socket primitives (Winsock2 on Windows, POSIX sockets on Linux/macOS).
#if defined(_WIN32)
using tcp_sock_t = SOCKET;
constexpr tcp_sock_t kBadTcpSocket = INVALID_SOCKET;
int tcp_last_error() noexcept { return ::WSAGetLastError(); }
std::string tcp_error_text(int err) { return "Winsock error " + std::to_string(err); }
void tcp_close(tcp_sock_t s) noexcept {
    if (s != kBadTcpSocket) (void)::closesocket(s);
}
// Winsock does not wake a recv()/send() blocked on another thread on shutdown() alone; CancelIoEx
// aborts in-flight synchronous I/O while keeping the handle owned until the sender worker joins.
void tcp_shutdown_both(tcp_sock_t s) noexcept {
    if (s == kBadTcpSocket) return;
    (void)::shutdown(s, SD_BOTH);
    (void)::CancelIoEx(reinterpret_cast<HANDLE>(s), nullptr);
}
void tcp_set_blocking(tcp_sock_t s, bool blocking) {
    u_long mode = blocking ? 0UL : 1UL;
    if (::ioctlsocket(s, FIONBIO, &mode) != 0)
        fail("ioctlsocket(FIONBIO) failed: " + tcp_error_text(tcp_last_error()));
}
void tcp_ensure_init() {
    struct WinsockInit {
        WinsockInit() {
            WSADATA data{};
            if (const int rc = ::WSAStartup(MAKEWORD(2, 2), &data); rc != 0)
                fail("WSAStartup failed: error " + std::to_string(rc));
        }
    };
    static WinsockInit init;
}

class TcpSenderWorker {
public:
    TcpSenderWorker() : thread_([this] { run(); }) {}
    ~TcpSenderWorker() { stop_and_join(); }
    TcpSenderWorker(const TcpSenderWorker&) = delete;
    TcpSenderWorker& operator=(const TcpSenderWorker&) = delete;

    void post(std::function<void()> job) {
        {
            std::unique_lock lock(mutex_);
            if (stop_) throw std::logic_error("dist: tcp sender worker is retired");
            if (busy_) throw std::logic_error("dist: tcp sender worker post() while the previous job is still running");
            job_ = std::move(job);
            error_ = nullptr;
            busy_ = true;
        }
        wake_worker_.notify_one();
    }

    bool wait_until(std::chrono::steady_clock::time_point deadline) {
        std::exception_ptr err;
        {
            std::unique_lock lock(mutex_);
            if (!wake_caller_.wait_until(lock, deadline, [this] { return !busy_; })) return false;
            err = std::exchange(error_, nullptr);
        }
        if (err) std::rethrow_exception(err);
        return true;
    }

    void retire_after_abort() {
        stop_and_join();
        if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
    }

private:
    void stop_and_join() {
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
        }
        wake_worker_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

    void run() {
        while (true) {
            std::function<void()> job;
            {
                std::unique_lock lock(mutex_);
                wake_worker_.wait(lock, [this] { return stop_ || busy_; });
                if (stop_ && !busy_) return;
                job = std::move(job_);
            }
            std::exception_ptr err;
            try {
                job();
            } catch (...) {
                err = std::current_exception();
            }
            bool exiting = false;
            {
                std::lock_guard lock(mutex_);
                error_ = err;
                busy_ = false;
                exiting = stop_;
            }
            wake_caller_.notify_all();
            if (exiting) return;
        }
    }

    std::mutex mutex_;
    std::condition_variable wake_worker_;
    std::condition_variable wake_caller_;
    std::function<void()> job_;
    std::exception_ptr error_;
    bool busy_ = false;
    bool stop_ = false;
    std::thread thread_;
};
using TcpSender = TcpSenderWorker;
#else
using tcp_sock_t = int;
constexpr tcp_sock_t kBadTcpSocket = -1;
int tcp_last_error() noexcept { return errno; }
std::string tcp_error_text(int err) { return std::strerror(err); }
void tcp_close(tcp_sock_t s) noexcept {
    if (s != kBadTcpSocket) (void)::close(s);
}
void tcp_shutdown_both(tcp_sock_t s) noexcept {
    if (s != kBadTcpSocket) (void)::shutdown(s, SHUT_RDWR);
}
void tcp_set_blocking(tcp_sock_t s, bool blocking) {
    const int flags = ::fcntl(s, F_GETFL, 0);
    if (flags < 0 || ::fcntl(s, F_SETFL, blocking ? (flags & ~O_NONBLOCK) : (flags | O_NONBLOCK)) != 0)
        fail(std::string("fcntl(O_NONBLOCK) failed: ") + std::strerror(errno));
}
void tcp_ensure_init() noexcept {}
using TcpSender = Worker;
#endif

struct TcpSocketGuard {
    tcp_sock_t fd = kBadTcpSocket;
    TcpSocketGuard() = default;
    explicit TcpSocketGuard(tcp_sock_t s) noexcept : fd(s) {}
    ~TcpSocketGuard() { reset(); }
    TcpSocketGuard(const TcpSocketGuard&) = delete;
    TcpSocketGuard& operator=(const TcpSocketGuard&) = delete;
    void reset() noexcept {
        if (fd != kBadTcpSocket) tcp_close(fd);
        fd = kBadTcpSocket;
    }
    [[nodiscard]] tcp_sock_t release() noexcept {
        return std::exchange(fd, kBadTcpSocket);
    }
};

bool tcp_is_self_connect(tcp_sock_t s) noexcept {
    sockaddr_storage local{}, remote{};
    socklen_t ln = static_cast<socklen_t>(sizeof(local));
    socklen_t rn = static_cast<socklen_t>(sizeof(remote));
    return ::getsockname(s, reinterpret_cast<sockaddr*>(&local), &ln) == 0 &&
           ::getpeername(s, reinterpret_cast<sockaddr*>(&remote), &rn) == 0 &&
           ln == rn && std::memcmp(&local, &remote, static_cast<std::size_t>(ln)) == 0;
}

bool tcp_connect_once(tcp_sock_t s, const sockaddr* addr, socklen_t addrlen,
                      std::chrono::steady_clock::time_point until, int& out_error) {
    out_error = 0;
    tcp_set_blocking(s, false);
    if (::connect(s, addr, addrlen) == 0) {
        tcp_set_blocking(s, true);
        return !tcp_is_self_connect(s);
    }
    const int err0 = tcp_last_error();
#if defined(_WIN32)
    if (err0 != WSAEWOULDBLOCK) {
        out_error = err0;
        return false;
    }
    const auto left_us = std::chrono::duration_cast<std::chrono::microseconds>(
        until - std::chrono::steady_clock::now()).count();
    if (left_us <= 0) {
        out_error = WSAETIMEDOUT;
        return false;
    }
    fd_set wr, ex;
    FD_ZERO(&wr);
    FD_ZERO(&ex);
    FD_SET(s, &wr);
    FD_SET(s, &ex);
    timeval tv{};
    tv.tv_sec = static_cast<long>(std::min<long long>(left_us / 1000000LL, std::numeric_limits<long>::max()));
    tv.tv_usec = static_cast<long>(left_us % 1000000LL);
    const int ready = ::select(0, nullptr, &wr, &ex, &tv);
    if (ready <= 0) {
        out_error = ready == 0 ? WSAETIMEDOUT : tcp_last_error();
        return false;
    }
    int so_err = 0;
    socklen_t len = static_cast<socklen_t>(sizeof(so_err));
    if (::getsockopt(s, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&so_err), &len) != 0) {
        out_error = tcp_last_error();
        return false;
    }
    if (so_err != 0 || !FD_ISSET(s, &wr)) {
        out_error = so_err != 0 ? so_err : WSAECONNREFUSED;
        return false;
    }
#else
    if (err0 != EINPROGRESS) {
        out_error = err0;
        return false;
    }
    while (true) {
        const auto left_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            until - std::chrono::steady_clock::now()).count();
        if (left_ms <= 0) {
            out_error = ETIMEDOUT;
            return false;
        }
        pollfd p{s, POLLOUT, 0};
        const int wait_ms = static_cast<int>(std::min<long long>(left_ms, std::numeric_limits<int>::max()));
        const int ready = ::poll(&p, 1, wait_ms);
        if (ready < 0 && errno == EINTR) continue;
        if (ready <= 0) {
            out_error = ready == 0 ? ETIMEDOUT : errno;
            return false;
        }
        break;
    }
    int so_err = 0;
    socklen_t len = static_cast<socklen_t>(sizeof(so_err));
    if (::getsockopt(s, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&so_err), &len) != 0) {
        out_error = errno;
        return false;
    }
    if (so_err != 0) {
        out_error = so_err;
        return false;
    }
#endif
    tcp_set_blocking(s, true);
    return !tcp_is_self_connect(s);
}

constexpr std::array<std::uint8_t, 8> kTcpClientHello{'S', 'T', 'X', 'T', 'C', 'P', 'C', 1};
constexpr std::array<std::uint8_t, 8> kTcpServerHello{'S', 'T', 'X', 'T', 'C', 'P', 'S', 1};
constexpr std::chrono::milliseconds kTcpHandshakeCap{500};

bool tcp_wait_ready(tcp_sock_t s, bool write, std::chrono::steady_clock::time_point until, int& out_error) {
    while (true) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= until) {
#if defined(_WIN32)
            out_error = WSAETIMEDOUT;
#else
            out_error = ETIMEDOUT;
#endif
            return false;
        }
#if defined(_WIN32)
        const auto left_us = std::chrono::duration_cast<std::chrono::microseconds>(until - now).count();
        fd_set set;
        FD_ZERO(&set);
        FD_SET(s, &set);
        timeval tv{};
        tv.tv_sec = static_cast<long>(std::min<long long>(left_us / 1000000LL, std::numeric_limits<long>::max()));
        tv.tv_usec = static_cast<long>(left_us % 1000000LL);
        const int ready = ::select(0, write ? nullptr : &set, write ? &set : nullptr, nullptr, &tv);
        if (ready < 0) {
            const int err = tcp_last_error();
            if (err == WSAEINTR) continue;
            out_error = err;
            return false;
        }
        if (ready == 0) {
            out_error = WSAETIMEDOUT;
            return false;
        }
        return true;
#else
        const auto left_ms = std::chrono::duration_cast<std::chrono::milliseconds>(until - now).count();
        const int wait_ms = left_ms <= 0
            ? 1
            : static_cast<int>(std::min<long long>(left_ms, std::numeric_limits<int>::max()));
        pollfd p{s, static_cast<short>(write ? POLLOUT : POLLIN), 0};
        const int ready = ::poll(&p, 1, wait_ms);
        if (ready < 0 && errno == EINTR) continue;
        if (ready <= 0) {
            out_error = ready == 0 ? ETIMEDOUT : errno;
            return false;
        }
        return true;
#endif
    }
}

bool tcp_send_exact_until(tcp_sock_t s, std::span<const std::uint8_t> data,
                          std::chrono::steady_clock::time_point until, int& out_error) {
    std::size_t done = 0;
    while (done < data.size()) {
        if (!tcp_wait_ready(s, true, until, out_error)) return false;
#if defined(_WIN32)
        const int n = ::send(s, reinterpret_cast<const char*>(data.data() + done),
                             static_cast<int>(data.size() - done), 0);
        if (n > 0) {
            done += static_cast<std::size_t>(n);
            continue;
        }
        const int err = tcp_last_error();
        if (n < 0 && (err == WSAEINTR || err == WSAEWOULDBLOCK)) continue;
        out_error = n == 0 ? WSAECONNRESET : err;
        return false;
#else
        const auto n = ::send(s, data.data() + done, data.size() - done, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (n > 0) {
            done += static_cast<std::size_t>(n);
            continue;
        }
        if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        out_error = n == 0 ? ECONNRESET : errno;
        return false;
#endif
    }
    return true;
}

bool tcp_recv_exact_until(tcp_sock_t s, std::span<std::uint8_t> data,
                          std::chrono::steady_clock::time_point until, int& out_error) {
    std::size_t done = 0;
    while (done < data.size()) {
        if (!tcp_wait_ready(s, false, until, out_error)) return false;
#if defined(_WIN32)
        const int n = ::recv(s, reinterpret_cast<char*>(data.data() + done),
                             static_cast<int>(data.size() - done), 0);
        if (n > 0) {
            done += static_cast<std::size_t>(n);
            continue;
        }
        const int err = tcp_last_error();
        if (n < 0 && (err == WSAEINTR || err == WSAEWOULDBLOCK)) continue;
        out_error = n == 0 ? WSAECONNRESET : err;
        return false;
#else
        const auto n = ::recv(s, data.data() + done, data.size() - done, MSG_DONTWAIT);
        if (n > 0) {
            done += static_cast<std::size_t>(n);
            continue;
        }
        if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        out_error = n == 0 ? ECONNRESET : errno;
        return false;
#endif
    }
    return true;
}

bool tcp_handshake_server(tcp_sock_t s, std::chrono::steady_clock::time_point until) {
    const int one = 1;
    (void)::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
#if defined(_WIN32)
    tcp_set_blocking(s, false);
#endif
    int err = 0;
    std::array<std::uint8_t, 8> got{};
    const bool ok = tcp_recv_exact_until(s, got, until, err) && got == kTcpClientHello &&
                    tcp_send_exact_until(s, kTcpServerHello, until, err);
#if defined(_WIN32)
    if (ok) tcp_set_blocking(s, true);
#endif
    return ok;
}

bool tcp_handshake_client(tcp_sock_t s, std::chrono::steady_clock::time_point until, int& out_error) {
    const int one = 1;
    (void)::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
#if defined(_WIN32)
    tcp_set_blocking(s, false);
#endif
    std::array<std::uint8_t, 8> got{};
    const bool ok = tcp_send_exact_until(s, kTcpClientHello, until, out_error) &&
                    tcp_recv_exact_until(s, got, until, out_error) && got == kTcpServerHello;
    if (!ok && out_error == 0) {
#if defined(_WIN32)
        out_error = WSAECONNREFUSED;
#else
        out_error = EPROTO;
#endif
    }
#if defined(_WIN32)
    if (ok) tcp_set_blocking(s, true);
#endif
    return ok;
}

class TcpTransport final : public Transport {
public:
    TcpTransport(tcp_sock_t fd, std::chrono::milliseconds timeout) : socket_(fd), timeout_(timeout) {
        const int one = 1;
        if (::setsockopt(socket_.fd, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one)) != 0)
            fail("TCP_NODELAY failed: " + tcp_error_text(tcp_last_error()));
        const int buf = 4 << 20;
        (void)::setsockopt(socket_.fd, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&buf), sizeof(buf));
        (void)::setsockopt(socket_.fd, SOL_SOCKET, SO_SNDBUF, reinterpret_cast<const char*>(&buf), sizeof(buf));
#if defined(_WIN32)
        tcp_set_blocking(socket_.fd, true);
        const DWORD ms = timeout_.count() > 0
            ? static_cast<DWORD>(std::min<long long>(timeout_.count(), std::numeric_limits<DWORD>::max()))
            : DWORD{1};
        if (::setsockopt(socket_.fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&ms), sizeof(ms)) != 0 ||
            ::setsockopt(socket_.fd, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&ms), sizeof(ms)) != 0)
            fail("socket timeouts failed: " + tcp_error_text(tcp_last_error()));
#endif
    }
    ~TcpTransport() override {
        // Join the sender worker before closing the socket so in-flight I/O never touches a closed handle.
        sender_.reset();
        socket_.reset();
    }
    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override {
        sender_->post([this, out] { send(out); });
        std::exception_ptr error;
        try { receive(in); } catch (...) {
            error = std::current_exception();
            abort("TCP receive failed");
        }
        if (!sender_->wait_until(std::chrono::steady_clock::now() + timeout_)) {
            abort_pair({pair::Failure::unknown_rank, pair::FailureReason::deadline}, "TCP send worker timed out");
            sender_->retire_after_abort();
            throw std::runtime_error("TCP send worker timed out");
        }
        if (error) std::rethrow_exception(error);
    }
    void send(std::span<const std::byte> message) override {
        if (aborted_.load(std::memory_order_acquire)) connection_failed("send aborted");
        std::size_t done = 0;
        while (done < message.size()) {
#if defined(_WIN32)
            const int chunk = static_cast<int>(std::min<std::size_t>(message.size() - done, std::size_t{1} << 24));
            const int n = ::send(socket_.fd, reinterpret_cast<const char*>(message.data() + done), chunk, 0);
            if (n > 0) {
                done += static_cast<std::size_t>(n);
                continue;
            }
            const int err = tcp_last_error();
            if (aborted_.load(std::memory_order_acquire) || err == WSA_OPERATION_ABORTED || err == WSAESHUTDOWN)
                connection_failed("send aborted");
            if (n < 0 && err == WSAEINTR) continue;
            if (n < 0 && err == WSAETIMEDOUT) connection_failed("send timed out");
            connection_failed("send failed: " + tcp_error_text(err));
#else
            wait_for(POLLOUT, "send");
            const auto n = ::send(socket_.fd, message.data() + done, message.size() - done, MSG_NOSIGNAL | MSG_DONTWAIT);
            if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
            if (n <= 0) connection_failed(std::string("send failed: ") + std::strerror(errno));
            done += static_cast<std::size_t>(n);
#endif
        }
    }
    void receive(std::span<std::byte> message) override {
        if (aborted_.load(std::memory_order_acquire)) connection_failed("receive aborted");
        std::size_t done = 0;
        while (done < message.size()) {
#if defined(_WIN32)
            const int chunk = static_cast<int>(std::min<std::size_t>(message.size() - done, std::size_t{1} << 24));
            const int n = ::recv(socket_.fd, reinterpret_cast<char*>(message.data() + done), chunk, 0);
            if (n > 0) {
                done += static_cast<std::size_t>(n);
                continue;
            }
            if (n == 0) connection_failed("peer closed the connection");
            const int err = tcp_last_error();
            if (aborted_.load(std::memory_order_acquire) || err == WSA_OPERATION_ABORTED || err == WSAESHUTDOWN)
                connection_failed("receive aborted");
            if (err == WSAEINTR) continue;
            if (err == WSAETIMEDOUT) connection_failed("receive timed out");
            connection_failed("receive failed: " + tcp_error_text(err));
#else
            wait_for(POLLIN, "receive");
            const auto n = ::recv(socket_.fd, message.data() + done, message.size() - done, MSG_DONTWAIT);
            if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
            if (n == 0) connection_failed("peer closed the connection");
            if (n < 0) connection_failed(std::string("receive failed: ") + std::strerror(errno));
            done += static_cast<std::size_t>(n);
#endif
        }
#if defined(__linux__)
        {
            const int one = 1;
            (void)::setsockopt(socket_.fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
        }
#endif
    }
    [[nodiscard]] std::chrono::milliseconds control_timeout() const noexcept override { return timeout_; }
    [[nodiscard]] std::string name() const override { return "tcp"; }
    [[nodiscard]] bool supports_peer_abort() const noexcept override { return true; }
    void abort(const std::string&) override {
        aborted_.store(true, std::memory_order_release);
        // Wake both directions and leave the descriptor owned until the worker has joined.
        tcp_shutdown_both(socket_.fd);
    }

private:
    [[noreturn]] void connection_failed(const std::string& why) {
        record_failure({pair::Failure::unknown_rank, pair::FailureReason::link});
        fail(why);
    }
#if !defined(_WIN32)
    void wait_for(short events, const char* what) {
        pollfd p{socket_.fd, events, 0};
        const int ready = ::poll(&p, 1, static_cast<int>(timeout_.count()));
        if (ready == 0) connection_failed(std::string(what) + " timed out");
        if (ready < 0 && errno != EINTR) connection_failed(std::string(what) + " poll failed: " + std::strerror(errno));
    }
#endif
    TcpSocketGuard socket_;
    std::chrono::milliseconds timeout_;
    std::atomic<bool> aborted_{false};
    std::unique_ptr<TcpSender> sender_ = std::make_unique<TcpSender>();
};
} // namespace

std::uint32_t crc32c(std::span<const std::byte> bytes) noexcept {
    static const bool parallel = [] {
        const char* v = strix::envcfg::text("STRIX_DIST_CRC_PARALLEL");
        return !v || std::string(v) != "0";
    }();  // default on
    return strix::crc32c::compute(bytes, parallel);
}

std::pair<std::unique_ptr<Transport>, std::unique_ptr<Transport>> memory_pair() {
    auto a = std::make_shared<Channel>(), b = std::make_shared<Channel>();
    return {std::make_unique<MemoryTransport>(a, b), std::make_unique<MemoryTransport>(b, a)};
}


std::vector<Usb4LayoutStream> usb4_layout_streams(const Usb4AutoOptions& options) {
    std::string path = options.layout;
    if (path.empty()) {
        const char* env = strix::envcfg::text("STRIX_DIST_USB4_LAYOUT");
        path = env && *env ? env : "/run/usb4stream-layout.json";
    }
    std::ifstream file(path);
    if (!file) fail("cannot read the USB4 stream layout " + path);
    std::stringstream text;
    text << file.rdbuf();
    const auto layout = strix::serve::parse_json(text.str());
    std::vector<Usb4LayoutStream> out;
    if (!layout.is_object()) return out;
    for (const auto& [key, entry] : layout.as_object()) {
        const auto slash = key.find('/');
        if (slash == std::string::npos || !entry.is_object()) continue;
        Usb4LayoutStream st;
        st.key = key;
        st.service = key.substr(0, slash);
        st.stream = key.substr(slash + 1U);
        if (const auto* d = entry.find("device"); d && d->is_string()) st.device = d->as_string();
        if (options.peer != unspecified_peer &&
            (std::find(options.exclude.begin(), options.exclude.end(), key) != options.exclude.end() ||
             std::find(options.exclude.begin(), options.exclude.end(), st.device) != options.exclude.end())) continue;
        if (const auto* cfg = entry.find("configfs"); cfg && cfg->is_string()) st.configfs = cfg->as_string();
        const auto dot = st.service.rfind('.');
        st.xdomain = dot == std::string::npos ? st.service : st.service.substr(0, dot);
        st.attached = exists(options.sysfs + "/" + st.service);
        st.gpu_direct = !st.configfs.empty() && read_text(st.configfs + "/gpu_direct") == "1";
        out.push_back(std::move(st));
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.key < b.key; });
    return out;
}

std::string Usb4Topology::receipt() const {
    std::ostringstream out;
    std::map<std::string, int> cables;
    for (const auto& s : streams) cables[s.xdomain] += 1;
    out << "usb4 auto-pairing: " << local_host << " <-> " << remote_host;
    if (!remote_unique_id.empty()) out << " (" << remote_unique_id << ")";
    out << ", " << streams.size() << " stream(s) on " << cables.size() << " cable(s)";
    if (min_part_bytes) out << ", messages below " << min_part_bytes << " B per stream use fewer streams";
    for (const auto& s : streams) {
        out << "; " << s.key << ' ' << s.device << " [domain " << s.domain;
        if (s.usb4_port >= 0) out << " port " << s.usb4_port;
        if (!s.cable.empty()) out << " cable " << s.cable;
        out << ", link " << s.link_gbps << " Gb/s] <-> peer tbstream" << s.remote_device << " (index " << s.remote_index
            << "), cable " << s.xdomain << " measured " << s.measured_gbps << " Gb/s, weight " << s.weight;
    }
    for (const auto& r : rejected) out << "; not used: " << r;
    return out.str();
}


#if !defined(_WIN32)
void arm_usb4_integrity_fault(Transport& transport, Usb4IntegrityFault fault) {
    auto* const usb = dynamic_cast<Usb4HostTransport*>(&transport);
    if (usb == nullptr) throw std::invalid_argument("USB4 fault injection needs the native host transport");
    usb->integrity_diagnostic_link().arm_integrity_fault(fault);
}

bool usb4_integrity_fault_pending(Transport& transport) {
    auto* const usb = dynamic_cast<Usb4HostTransport*>(&transport);
    if (usb == nullptr) throw std::invalid_argument("USB4 fault injection needs the native host transport");
    return usb->integrity_diagnostic_link().integrity_fault_pending();
}

std::unique_ptr<Transport> usb4_host(const std::vector<std::string>& devices, const std::vector<std::uint32_t>& weights) {
    if (devices.empty() || devices.size() > max_streams) fail("usb4 host transport takes one to eight stream devices");
    if (!weights.empty() && weights.size() != devices.size()) fail("usb4 host transport: one weight per device");
    usb4::warn_link_speeds(Usb4AutoOptions{}.sysfs);
    Usb4Streams streams{std::vector<int>(devices.size(), -1)};
    for (std::size_t k = 0; k < devices.size(); ++k) {
        // Non-blocking open: a stream whose link is down fails at once (ENXIO) instead of waiting for it.
        streams.values[k] = ::open(devices[k].c_str(), O_RDWR | O_CLOEXEC | O_NONBLOCK);
        if (streams.values[k] < 0) fail("cannot open " + devices[k] + ": " + std::strerror(errno));
    }
    return std::make_unique<Usb4HostTransport>(std::move(streams), devices,
                                               weights.empty() ? std::vector<std::uint32_t>(devices.size(), 1U) : weights);
}

std::unique_ptr<Transport> usb4_host_descriptors(std::vector<int> fds, std::vector<std::string> names, std::vector<std::uint32_t> weights,
                                                 std::size_t min_part, std::chrono::milliseconds timeout) {
    Usb4Streams streams{std::move(fds)};
    return std::make_unique<Usb4HostTransport>(std::move(streams), std::move(names), std::move(weights), min_part, timeout);
}

std::unique_ptr<Transport> usb4_host_auto(const Usb4AutoOptions& options, Usb4Topology* topology) {
    usb4::warn_link_speeds(options.sysfs);
    if (options.peer == unspecified_peer && options.rank > 1U) fail("usb4 pairing: rank must be 0 or 1");
    if (options.rank == unspecified_peer || options.peer_rank() == options.rank) fail("usb4 pairing: invalid link ranks");
    Usb4Topology topo;
    topo.local_host = host_name();
    // Cover open/reopen, the handshake and all fallible plan construction.
    // Each accepted descriptor moves to the transport's owner exactly once.
    struct Pairing {
        std::vector<Candidate> streams;
        ~Pairing() { for (const auto& c : streams) if (c.fd >= 0) (void)::close(c.fd); }
    } pairing{layout_candidates(options, topo.rejected)};
    auto& candidates = pairing.streams;
    std::random_device random;
    Handshake hs;
    hs.rank = options.rank;
    hs.peer = options.peer;
    hs.role = options.link_rank();
    hs.version = transport_pairing_version(options.transport_capabilities);
    hs.host = topo.local_host;
    hs.nonce = (static_cast<std::uint64_t>(random()) << 32U) ^ random() ^
        static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) ^ static_cast<std::uint64_t>(::getpid());
    for (auto& c : candidates) open_stream(c);
    const auto start = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point first_done{};
    while (true) {
        bool moved = false, all = true;
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            auto& c = candidates[i];
            if (c.dead) continue;
            if (!handshake_done(c, hs.role)) moved = handshake_step(c, static_cast<std::uint32_t>(i), hs) || moved;
            if (c.dead) continue;
            if (handshake_done(c, hs.role)) { if (first_done == std::chrono::steady_clock::time_point{}) first_done = std::chrono::steady_clock::now(); }
            else all = false;
        }
        const auto now = std::chrono::steady_clock::now();
        if (all) break;
        if (first_done != std::chrono::steady_clock::time_point{} ? now - first_done > options.grace : now - start > options.timeout) break;
        if (!moved) std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    if (pairing_debug())
        for (const auto& c : candidates) {
            std::fprintf(stderr, "usb4 pairing trace %s %s (rank %u, nonce %llx):\n", c.info.key.c_str(), c.info.device.c_str(),
                         options.rank, static_cast<unsigned long long>(hs.nonce & 0xffffU));
            for (const auto& line : c.trace) std::fprintf(stderr, "  %s\n", line.c_str());
        }
    std::vector<std::size_t> accepted;
    const auto reject = [&](Candidate& c, const std::string& why) {
        std::string text = c.info.key + " " + c.info.device + ": " + why;
        if (c.reopens) text += ", " + std::to_string(c.reopens) + " reopen(s)";
        if (c.garbage) text += ", " + std::to_string(c.garbage) + " stale 64-byte units discarded";
        if (!c.last_error.empty()) text += ", last error " + c.last_error;
        topo.rejected.push_back(text);
        if (c.fd >= 0) ::close(c.fd);
        c.fd = -1;
    };
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        auto& c = candidates[i];
        if (c.fd < 0 && (c.dead || c.open_retries)) { reject(c, "could not be opened"); continue; }
        if (handshake_done(c, hs.role)) { accepted.push_back(i); continue; }
        reject(c, !c.hello_ok ? "no answer from the peer"
                  : "the peer's hello arrived but the handshake did not complete (one direction only?)");
    }
    const auto fail_all = [&](const std::string& what) {
        std::string all = "usb4 pairing: " + what;
        for (const auto& r : topo.rejected) all += "; " + r;
        fail(all);
    };
    if (accepted.empty()) fail_all("no stream paired with the peer");
    const auto& first_peer = candidates[accepted[0]].peer;
    for (const auto i : accepted) {
        const auto& p = candidates[i].peer;
        if (p.nonce != first_peer.nonce || p.rank != options.peer_rank() || p.nonce == hs.nonce)
            fail_all("stream " + candidates[i].info.key + " leads to " +
                     (p.rank == options.rank ? std::string("a process with the same rank") : std::string("a different peer process")) +
                     "; check the ranks and that only one job uses the streams");
    }
    topo.remote_host = std::string(first_peer.host, strnlen(first_peer.host, sizeof(first_peer.host)));
    topo.remote_unique_id = read_text(options.sysfs + "/" + candidates[accepted[0]].info.xdomain + "/unique_id");
    for (const auto i : accepted) {
        auto& c = candidates[i];
        c.info.rank0_index = hs.role == 0U ? static_cast<std::uint32_t>(i) : c.peer.stream;
        c.info.remote_index = c.peer.stream;
        c.info.remote_device = c.peer.device;
    }
    std::sort(accepted.begin(), accepted.end(), [&](std::size_t a, std::size_t b) {
        return candidates[a].info.rank0_index < candidates[b].info.rank0_index;
    });
    {
        // Rank 0's accepted streams are a subset of rank 1's (rank 0 completes only on rank 1's
        // acknowledgement, which rank 1 writes when it completes). Rank 0 sends its set on its first
        // stream; rank 1 looks for it on all of its streams, keeps that set and echoes it.
        Plan plan;
        plan.version = hs.version;
        std::size_t plan_stream = accepted[0];
        if (hs.role == 0U) {
            // STRIX_DIST_USB4_FAST_CABLE_FIRST (default 1; =0: rank 0's stream order, the earlier default): fastest cable
            // first. The striping order below starts with the first cable of this order, so a message on one stream (and
            // the first of every k-stream subset) takes the cable with the higher link rate (sysfs, rank 0's view). Rank 1
            // keeps the order of this plan, so both ranks agree whatever their own sysfs says. Equal rates keep the
            // index order (rules::fastest_cable_first).
            if (strix::envcfg::flag("STRIX_DIST_USB4_FAST_CABLE_FIRST", true)) {
                std::vector<std::string> cable;
                std::vector<double> gbps;
                for (const auto i : accepted) {
                    cable.push_back(candidates[i].info.xdomain);
                    gbps.push_back(candidates[i].info.link_gbps);
                }
                std::vector<std::size_t> sorted;
                for (const auto position : rules::fastest_cable_first(cable, gbps)) sorted.push_back(accepted[position]);
                accepted = std::move(sorted);
                plan_stream = accepted[0];
            }
            plan.count = static_cast<std::uint32_t>(accepted.size());
            for (std::size_t k = 0; k < accepted.size(); ++k) plan.index[k] = candidates[accepted[k]].info.rank0_index;
            if (plan.version != 2U && !usb4_integrity_wanted()) plan.flags |= plan_integrity_off;  // v2 plans carry no flags
            plan.crc = body_crc(plan);
            set_blocking(candidates[plan_stream].fd, true);
            write_plan(candidates[plan_stream].fd, plan);
            if (!same_plan(read_plan(candidates[plan_stream].fd, hs.version), plan)) fail("usb4 pairing: the peer did not echo the plan");
        } else {
            std::map<std::size_t, std::pair<std::array<std::byte, sizeof(Plan)>, std::size_t>> partial;
            const auto deadline = std::chrono::steady_clock::now() + options.timeout;
            bool found = false;
            while (!found) {
                bool moved = false;
                for (const auto i : accepted) {
                    auto& [buffer, have] = partial[i];
                    const auto n = ::read(candidates[i].fd, buffer.data() + have, buffer.size() - have);
                    if (n > 0) { have += static_cast<std::size_t>(n); moved = true; }
                    else if (n == 0) fail("usb4 pairing: the peer closed " + candidates[i].info.key + " before sending the plan");
                    if (have == buffer.size()) {
                        std::memcpy(&plan, buffer.data(), sizeof(plan));
                        plan = check_plan(plan, hs.version);
                        plan_stream = i;
                        found = true;
                        break;
                    }
                }
                if (!found && std::chrono::steady_clock::now() > deadline) fail("usb4 pairing: no plan from rank 0");
                if (!moved) std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
            std::vector<std::size_t> kept;
            for (std::uint32_t k = 0; k < plan.count; ++k) {
                const auto it = std::find_if(accepted.begin(), accepted.end(), [&](std::size_t i) { return candidates[i].info.rank0_index == plan.index[k]; });
                if (it == accepted.end()) fail("usb4 pairing: rank 0's plan names a stream this rank did not pair");
                kept.push_back(*it);
            }
            if (kept.empty() || kept[0] != plan_stream) fail("usb4 pairing: the plan arrived on an unexpected stream");
            for (const auto i : accepted)
                if (std::find(kept.begin(), kept.end(), i) == kept.end())
                    reject(candidates[i], "paired here, but rank 0 did not complete its handshake (its acknowledgement was late)");
            accepted = kept;
            set_blocking(candidates[plan_stream].fd, true);
            write_plan(candidates[plan_stream].fd, plan);
        }
        // Striping order: the first stream of every cable, then the second of every cable, ... (cables in
        // the order of their first stream), so a message on k streams spreads over the cables. Both ranks
        // derive it from rank 0's indices and the cable partition, which they share.
        {
            std::vector<std::string> cables;
            for (const auto i : accepted) cables.push_back(candidates[i].info.xdomain);
            const auto prior = accepted;
            std::size_t k = 0;
            for (const auto j : rules::spread_cables(cables, false)) accepted[k++] = prior[j];
        }
        // The data path keeps the descriptors non-blocking (poll() bounds every wait, so a deadline or an abort always
        // ends it; a blocking read could outlive both).
        for (const auto i : accepted) set_blocking(candidates[i].fd, false);
        std::vector<int> fds;
        for (const auto i : accepted) fds.push_back(candidates[i].fd);
        // From here on every byte of these streams travels in integrity units (rank 0's choice; a v2 plan carries no
        // flags, so both ranks follow their own STRIX_DIST_USB4_INTEGRITY there). The probe and the plan use them too.
        const bool integrity = plan.version == 2U ? usb4_integrity_wanted() : (plan.flags & plan_integrity_off) == 0U;
        std::vector<std::unique_ptr<link::Link>> links;
        std::map<int, link::Link*> link_of;
        if (integrity)
            for (const auto i : accepted) {
                auto& c = candidates[i];
                links.push_back(std::make_unique<link::Link>(c.fd, c.info.device + ">tbstream" + std::to_string(c.info.remote_device),
                                                             usb4_link_options(usb4_stream_timeout(options.io_timeout))));
                link_of[c.fd] = links.back().get();
            }
        const auto links_for = [&](const std::vector<int>& list) {
            std::vector<link::Link*> out;
            if (integrity)
                for (const int fd : list) out.push_back(link_of.at(fd));
            return out;
        };
        // A 64-byte token each way on one stream.
        const auto token_exchange = [&](int fd, const char* what) {
            std::array<std::byte, 64> token{}, back{};
            if (integrity) {
                link_of.at(fd)->send(token);
                link_of.at(fd)->receive(back);
            } else {
                write_all(fd, token, what);
                read_all(fd, back, what);
            }
        };
        // Cables (XDomains) in striping order; each one measured with all its streams at once.
        std::vector<std::string> order;
        for (const auto i : accepted)
            if (std::find(order.begin(), order.end(), candidates[i].info.xdomain) == order.end()) order.push_back(candidates[i].info.xdomain);
        for (const auto& x : order) {
            std::vector<int> cable_fds;
            std::vector<std::size_t> members;
            for (const auto i : accepted)
                if (candidates[i].info.xdomain == x) { cable_fds.push_back(candidates[i].fd); members.push_back(i); }
            double gbps = 0.0;
            if (options.probe_bytes) {
                // A 64-byte barrier on the cable before each repetition: without it the rank that starts
                // later finds the peer's data already buffered and overstates the rate.
                const auto barrier = [&] { token_exchange(cable_fds[0], "usb4 probe barrier"); };
                const auto cable_links = links_for(cable_fds);
                barrier();
                (void)probe_exchange(cable_fds, std::min<std::size_t>(options.probe_bytes, 256U * 1024U), hs.role, cable_links); // warm-up
                std::vector<double> times;
                for (int rep = 0; rep < 5; ++rep) {
                    barrier();
                    times.push_back(probe_exchange(cable_fds, options.probe_bytes, hs.role, cable_links));
                }
                std::sort(times.begin(), times.end());
                gbps = static_cast<double>((options.probe_bytes / cable_fds.size()) & ~std::size_t{63}) * static_cast<double>(cable_fds.size()) * 8.0 / times[2] / 1e9;
            }
            for (const auto i : members) candidates[i].info.measured_gbps = gbps;
        }
        // Weights (rank 0's measurement decides): the cable's rate in Mb/s shared among its streams. The plan
        // lists the streams in striping order now.
        Plan weights = plan;
        for (std::size_t k = 0; k < accepted.size(); ++k) weights.index[k] = candidates[accepted[k]].info.rank0_index;
        weights.min_part = static_cast<std::uint32_t>(options.min_part_bytes);
        if (const char* mp = strix::envcfg::text("STRIX_DIST_USB4_MIN_PART"); mp && *mp) weights.min_part = static_cast<std::uint32_t>(std::stoul(mp));
        for (std::size_t k = 0; k < accepted.size(); ++k) {
            const auto& info = candidates[accepted[k]].info;
            const auto members = static_cast<double>(std::count_if(accepted.begin(), accepted.end(), [&](std::size_t i) { return candidates[i].info.xdomain == info.xdomain; }));
            const double rate = options.probe_bytes ? info.measured_gbps : info.link_gbps;
            weights.weight[k] = std::max<std::uint32_t>(1U, static_cast<std::uint32_t>(rate * 1000.0 / members));
        }
        // Rank 0's choices (rank 1 adopts its plan): explicit weights, the stream table, the joint calibration.
        // STRIX_DIST_USB4_WEIGHTS=W0,W1,... (striping order) replaces the measured weights. STRIX_DIST_USB4_CALIBRATE=joint
        // re-measures them with every cable at once: each cable alone runs near the same rate, but together the Gen2
        // cable's streams get less than the Gen3 ones, so per-cable weights leave the faster cable idle at the end of a
        // bulk message (transport measurements).
        bool explicit_weights = false;
        if (hs.role == 0U) {
            if (const char* w = strix::envcfg::text("STRIX_DIST_USB4_WEIGHTS"); w && *w) {
                std::stringstream input(w);
                std::size_t k = 0;
                for (std::string item; std::getline(input, item, ','); ++k) {
                    if (k == accepted.size()) fail("STRIX_DIST_USB4_WEIGHTS: more weights than streams");
                    const auto value = std::stoul(item);
                    if (value == 0U || value > 1000000U) fail("STRIX_DIST_USB4_WEIGHTS: weights in 1..1000000");
                    weights.weight[k] = static_cast<std::uint32_t>(value);
                }
                if (k != accepted.size()) fail("STRIX_DIST_USB4_WEIGHTS: one weight per stream (" + std::to_string(accepted.size()) + ")");
                explicit_weights = true;
            }
            if (const char* t = strix::envcfg::text("STRIX_DIST_USB4_STREAMS"); transport_has(options.transport_capabilities, usb4_stream_table) && t && *t) parse_stream_table(t, weights.streams_up_to, weights.streams_count);
            if (const char* c = strix::envcfg::text("STRIX_DIST_USB4_CALIBRATE"); transport_has(options.transport_capabilities, usb4_joint_calibration) && c && std::string(c) == "joint" && !explicit_weights && accepted.size() > 1U)
                weights.flags |= plan_joint;
            // Stabilize noisy startup per-cable probes when all cables report the same positive link rate and the
            // user did not override STRIX_DIST_USB4_WEIGHTS, request joint calibration, or opt out via
            // STRIX_DIST_USB4_EQUALIZE=0.
            const char* eq = strix::envcfg::text("STRIX_DIST_USB4_EQUALIZE");
            const bool equalize_ok = !(eq && eq[0] == '0' && eq[1] == '\0');
            if (equalize_ok && !explicit_weights && (weights.flags & plan_joint) == 0U && options.probe_bytes != 0U && order.size() > 1U) {
                std::vector<std::string> cable;
                std::vector<double> gbps;
                cable.reserve(accepted.size());
                gbps.reserve(accepted.size());
                for (const auto i : accepted) {
                    cable.push_back(candidates[i].info.xdomain);
                    gbps.push_back(candidates[i].info.link_gbps);
                }
                if (rules::equalize_symmetric_link_weights(std::span<std::uint32_t>(weights.weight, accepted.size()), cable, gbps)) {
                    std::fprintf(stderr, "usb4: equalized symmetric link weights across %zu cables (set STRIX_DIST_USB4_EQUALIZE=0 to keep raw probe weights)\n", order.size());
                }
            }
            if (weights.version != 2U && single_crc_wanted()) weights.flags |= plan_single_crc;  // v2 plans carry no flags
        }
        link::Link* plan_link = integrity ? link_of.at(fds[0]) : nullptr;
        const bool single_crc = single_crc_wanted();
        agree(fds[0], hs.role, weights, plan_link, single_crc);
        if (weights.flags & plan_joint) {
            const std::size_t total = std::max<std::size_t>(options.probe_bytes, std::size_t{16} << 20U) * order.size();
            const auto barrier = [&] { token_exchange(fds[0], "usb4 joint probe barrier"); };
            const auto all_links = links_for(fds);
            for (int round = 0; round < 2; ++round) {
                std::uint64_t sum = 0;
                for (std::size_t k = 0; k < accepted.size(); ++k) sum += weights.weight[k];
                std::vector<std::size_t> parts(accepted.size());
                for (std::size_t k = 0; k < accepted.size(); ++k) parts[k] = std::max<std::size_t>(64U, (total * weights.weight[k] / sum) & ~std::size_t{63});
                std::vector<std::vector<double>> times(accepted.size());
                for (int rep = 0; rep < 3; ++rep) {
                    barrier();
                    const auto t = probe_joint(fds, parts, hs.role, all_links);
                    for (std::size_t k = 0; k < t.size(); ++k) times[k].push_back(t[k]);
                }
                for (std::size_t k = 0; k < accepted.size(); ++k) {
                    std::sort(times[k].begin(), times[k].end());
                    const double gbps = static_cast<double>(parts[k]) * 8.0 / times[k][1] / 1e9;  // median of 3, one direction
                    weights.weight[k] = std::max<std::uint32_t>(1U, static_cast<std::uint32_t>(gbps * 1000.0));
                }
                // STRIX_DIST_USB4_CABLE_CEILING=N (opt-in, per mille of the cable's link rate; unset or 0: no ceiling, the
                // incumbent): the streams of a cable cannot carry more than the cable, so a measurement above the
                // ceiling (a short probe that mostly filled buffers) is scaled back and cannot pull the split off the
                // cables' real ratio. The ceiling is the operator's declaration for the link's line coding; none is
                // compiled in. A cable without a known link rate keeps what was measured (rules::apply_cable_ceiling).
                if (const auto ceiling = strix::envcfg::number<std::uint32_t>("STRIX_DIST_USB4_CABLE_CEILING", 0U, 0U, 1000U)) {
                    std::vector<std::string> cable;
                    std::vector<double> gbps;
                    for (const auto i : accepted) {
                        cable.push_back(candidates[i].info.xdomain);
                        gbps.push_back(candidates[i].info.link_gbps);
                    }
                    rules::apply_cable_ceiling(std::span<std::uint32_t>(weights.weight, accepted.size()), cable, gbps, ceiling);
                }
                agree(fds[0], hs.role, weights, plan_link, single_crc);  // rank 0's measurement decides
            }
        }
        std::vector<std::string> names;
        std::vector<std::uint32_t> stream_weights;
        for (std::size_t k = 0; k < accepted.size(); ++k) {
            auto& c = candidates[accepted[k]];
            c.info.weight = weights.weight[k];
            names.push_back(c.info.device + ">tbstream" + std::to_string(c.info.remote_device));
            stream_weights.push_back(weights.weight[k]);
            topo.streams.push_back(c.info);
        }
        Usb4Streams streams{std::move(fds)};
        for (const auto i : accepted) candidates[i].fd = -1;
        auto transport = std::make_unique<Usb4HostTransport>(std::move(streams), std::move(names), std::move(stream_weights), weights.min_part,
                                                             options.io_timeout, integrity, std::move(links));
        std::array<std::pair<std::size_t, std::size_t>, 4> table{};
        for (std::size_t i = 0; i < 4U && weights.streams_count[i]; ++i)
            table[i] = {weights.streams_up_to[i] == UINT32_MAX ? SIZE_MAX : std::size_t{weights.streams_up_to[i]}, std::size_t{weights.streams_count[i]}};
        transport->set_stream_table(table);
        topo.min_part_bytes = weights.min_part;
        if (topology) *topology = std::move(topo);
        return transport;
    }
}

#else
void arm_usb4_integrity_fault(Transport&, Usb4IntegrityFault) {
    fail("USB4 host transport requires POSIX/Linux");
}

bool usb4_integrity_fault_pending(Transport&) {
    fail("USB4 host transport requires POSIX/Linux");
}

std::unique_ptr<Transport> usb4_host(const std::vector<std::string>&, const std::vector<std::uint32_t>&) {
    fail("USB4 host transport requires POSIX/Linux");
}

std::unique_ptr<Transport> usb4_host_descriptors(std::vector<int>, std::vector<std::string>,
                                                 std::vector<std::uint32_t>, std::size_t,
                                                 std::chrono::milliseconds) {
    fail("USB4 host transport requires POSIX/Linux");
}

std::unique_ptr<Transport> usb4_host_auto(const Usb4AutoOptions&, Usb4Topology*) {
    fail("USB4 host auto-pairing requires POSIX/Linux");
}
#endif

std::unique_ptr<Transport> tcp_listen(std::uint16_t port, std::chrono::milliseconds timeout) {
    tcp_ensure_init();
    TcpSocketGuard server(::socket(AF_INET, SOCK_STREAM, 0));
    if (server.fd == kBadTcpSocket) fail("socket failed: " + tcp_error_text(tcp_last_error()));
    const int one = 1;
#if defined(_WIN32)
    (void)::setsockopt(server.fd, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&one), sizeof(one));
#else
    (void)::setsockopt(server.fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof(one));
#endif
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_ANY);
    address.sin_port = htons(port);
    if (::bind(server.fd, reinterpret_cast<sockaddr*>(&address), static_cast<socklen_t>(sizeof(address))) != 0 ||
        ::listen(server.fd, 8) != 0)
        fail("bind/listen failed: " + tcp_error_text(tcp_last_error()));
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (true) {
        const auto left_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now()).count();
        if (left_ms < 0) fail("no peer connected before the timeout");
        const int wait_ms = static_cast<int>(std::min<long long>(left_ms, std::numeric_limits<int>::max()));
#if defined(_WIN32)
        WSAPOLLFD p{};
        p.fd = server.fd;
        p.events = POLLRDNORM;
        const int ready = ::WSAPoll(&p, 1, wait_ms);
        if (ready < 0) {
            const int err = tcp_last_error();
            if (err == WSAEINTR && std::chrono::steady_clock::now() < deadline) continue;
            fail("listen poll failed: " + tcp_error_text(err));
        }
        if (ready == 0) fail("no peer connected before the timeout");
        if ((p.revents & (POLLERR | POLLNVAL)) != 0) fail("listen socket error");
#else
        pollfd p{server.fd, POLLIN, 0};
        const int ready = ::poll(&p, 1, wait_ms);
        if (ready < 0) {
            if (errno == EINTR && std::chrono::steady_clock::now() < deadline) continue;
            fail(std::string("listen poll failed: ") + std::strerror(errno));
        }
        if (ready == 0) fail("no peer connected before the timeout");
        if ((p.revents & (POLLERR | POLLNVAL)) != 0) fail("listen socket error");
#endif
        TcpSocketGuard client(::accept(server.fd, nullptr, nullptr));
        if (client.fd == kBadTcpSocket) {
            const int err = tcp_last_error();
#if defined(_WIN32)
            if ((err == WSAEINTR || err == WSAEWOULDBLOCK || err == WSAECONNRESET) &&
                std::chrono::steady_clock::now() < deadline)
                continue;
#else
            if ((err == EINTR || err == EAGAIN || err == EWOULDBLOCK || err == ECONNABORTED) &&
                std::chrono::steady_clock::now() < deadline)
                continue;
#endif
            fail("accept failed: " + tcp_error_text(err));
        }
        const auto hs_until = std::min(deadline, std::chrono::steady_clock::now() + kTcpHandshakeCap);
        if (tcp_handshake_server(client.fd, hs_until)) {
            server.reset();
            return std::make_unique<TcpTransport>(client.release(), timeout);
        }
        // Stray probe or abandoned connect failed handshake: drop it and keep accepting until deadline.
    }
}

std::unique_ptr<Transport> tcp_connect(const std::string& host, std::uint16_t port, std::chrono::milliseconds timeout) {
    tcp_ensure_init();
    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* raw_found = nullptr;
    const std::string service = std::to_string(port);
    if (::getaddrinfo(host.c_str(), service.c_str(), &hints, &raw_found) != 0 || !raw_found)
        fail("cannot resolve " + host);
    std::unique_ptr<addrinfo, decltype(&::freeaddrinfo)> found(raw_found, &::freeaddrinfo);
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    int last_err = 0;
    auto attempt_cap = std::chrono::milliseconds(200);
    while (true) {
        for (addrinfo* ai = found.get(); ai != nullptr; ai = ai->ai_next) {
            TcpSocketGuard sock(::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol));
            if (sock.fd == kBadTcpSocket) {
                last_err = tcp_last_error();
                continue;
            }
            const auto now = std::chrono::steady_clock::now();
            const auto attempt_until = std::min(deadline, now + attempt_cap);
            if (tcp_connect_once(sock.fd, ai->ai_addr, static_cast<socklen_t>(ai->ai_addrlen), attempt_until, last_err)) {
                const auto hs_until = std::min(deadline, std::chrono::steady_clock::now() + kTcpHandshakeCap);
                if (tcp_handshake_client(sock.fd, hs_until, last_err))
                    return std::make_unique<TcpTransport>(sock.release(), timeout);
            }
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            std::string msg = "cannot connect to " + host + ":" + service;
            if (last_err != 0) msg += " (" + tcp_error_text(last_err) + ")";
            fail(msg);
        }
        attempt_cap = std::min(attempt_cap * 2, std::chrono::milliseconds(1000));
        const auto remaining = deadline - now;
        std::this_thread::sleep_for(
            std::min<std::chrono::steady_clock::duration>(std::chrono::milliseconds(20), remaining));
    }
}

} // namespace strix::dist
