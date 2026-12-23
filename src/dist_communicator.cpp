#include "strix/env_flags.hpp"
#include "strix/dist/communicator_hip.hpp"
#include "strix/dist/deadline.hpp"
#include "strix/hip_check.hpp"
#include "strix/pinned_host.hpp"
#include "strix/dist/gpu_direct.hpp"
#include "strix/dist/gpu_direct_copy.hpp"  // enqueue_read_test: the load of STRIX_DIST_ROUTE=auto_loaded
#include "strix/dist/host_copy.hpp"
#include "strix/dist/transport_spec.hpp"
#include "dist_crc32c_parallel.hpp"
#include "dist_pairing_rules.hpp"
#include "dist/usb4_sysfs.hpp"
#include "dist/worker_affinity.hpp"
#include "dist_crc32c_vector.hpp"
#if defined(__aarch64__) && !defined(__HIP_DEVICE_COMPILE__)
#include "cpu/arch/neon/checksum.hpp"
#include "cpu/arch/neon/features.hpp"
#endif
#include "dist_latency_trace.hpp"
#include "dist_stream_link.hpp"

#include "strix/serve/json.hpp"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include "xport/small_progress.hpp"
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <functional>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <utility>

namespace strix::dist {
namespace {

void check(hipError_t status, const char* what) {
    ::strix::hip_check_prefixed("dist communicator: ", status, what);
}
[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("dist transport: " + what); }

bool pair_failure_notice_enabled() {
    static const bool enabled = strix::envcfg::flag("STRIX_PAIR_FAILURE_NOTICE", true);
    return enabled;
}

const std::array<std::uint32_t, 256>& crc_table() {
    static const auto table = [] {
        std::array<std::uint32_t, 256> t{};
        for (std::uint32_t i = 0; i < 256U; ++i) {
            std::uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = c & 1U ? 0x82f63b78U ^ (c >> 1U) : c >> 1U;
            t[i] = c;
        }
        return t;
    }();
    return table;
}
#if defined(__x86_64__)
__attribute__((target("sse4.2"))) std::uint32_t crc32c_sse42(std::span<const std::byte> bytes) noexcept {
    std::uint64_t c = 0xffffffffU;
    std::size_t i = 0;
    for (; i + 8U <= bytes.size(); i += 8U) {
        std::uint64_t word;
        std::memcpy(&word, bytes.data() + i, 8U);
        c = __builtin_ia32_crc32di(c, word);
    }
    auto c32 = static_cast<std::uint32_t>(c);
    for (; i < bytes.size(); ++i) c32 = __builtin_ia32_crc32qi(c32, static_cast<unsigned char>(bytes[i]));
    return c32 ^ 0xffffffffU;
}
#endif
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
            throw link::PeerAbort(*incoming.notice);
        }
        record_failure({pair::Failure::unknown_rank, pair::FailureReason::link});
        fail("in-process channel closed");
    }
    std::shared_ptr<Channel> out_, in_;
};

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
                while (posted_.load(std::memory_order_acquire) == seen && !stop_.load(std::memory_order_acquire) &&
                       std::chrono::steady_clock::now() < spin_end)
                    cpu_relax();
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
// STRIX_DIST_HOST_PIPELINED (default 1 since the two-node device receipt; =0: every chunk is an acknowledged
// exchange, the earlier default).
bool host_pipelined_wanted() { return strix::envcfg::flag("STRIX_DIST_HOST_PIPELINED", true); }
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
using usb4::read_text;
bool exists(const std::string& path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0;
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

class TcpTransport final : public Transport {
public:
    TcpTransport(int fd, std::chrono::milliseconds timeout) : fd_(fd), timeout_(timeout) {
        const int one = 1;
        ::setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    }
    ~TcpTransport() override {
        sender_.reset();
        ::close(fd_);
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
        std::size_t done = 0;
        while (done < message.size()) {
            wait_for(POLLOUT, "send");
            const auto n = ::send(fd_, message.data() + done, message.size() - done, MSG_NOSIGNAL | MSG_DONTWAIT);
            if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
            if (n <= 0) connection_failed(std::string("send failed: ") + std::strerror(errno));
            done += static_cast<std::size_t>(n);
        }
    }
    void receive(std::span<std::byte> message) override {
        std::size_t done = 0;
        while (done < message.size()) {
            wait_for(POLLIN, "receive");
            const auto n = ::recv(fd_, message.data() + done, message.size() - done, MSG_DONTWAIT);
            if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
            if (n == 0) connection_failed("peer closed the connection");
            if (n < 0) connection_failed(std::string("receive failed: ") + std::strerror(errno));
            done += static_cast<std::size_t>(n);
        }
    }
    [[nodiscard]] std::chrono::milliseconds control_timeout() const noexcept override { return timeout_; }
    [[nodiscard]] std::string name() const override { return "tcp"; }
    [[nodiscard]] bool supports_peer_abort() const noexcept override { return true; }
    void abort(const std::string&) override {
        // Wake both directions and leave the descriptor owned until the worker has joined.
        (void)::shutdown(fd_, SHUT_RDWR);
    }

private:
    [[noreturn]] void connection_failed(const std::string& why) {
        record_failure({pair::Failure::unknown_rank, pair::FailureReason::link});
        fail(why);
    }
    void wait_for(short events, const char* what) {
        pollfd p{fd_, events, 0};
        const int ready = ::poll(&p, 1, static_cast<int>(timeout_.count()));
        if (ready == 0) connection_failed(std::string(what) + " timed out");
        if (ready < 0 && errno != EINTR) connection_failed(std::string(what) + " poll failed: " + std::strerror(errno));
    }
    int fd_;
    std::chrono::milliseconds timeout_;
    std::unique_ptr<Worker> sender_ = std::make_unique<Worker>();
};

} // namespace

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

std::uint32_t crc32c(std::span<const std::byte> bytes) noexcept {
#if defined(__x86_64__)
    static const bool hardware = __builtin_cpu_supports("sse4.2");
    if (hardware) {
        static const bool parallel = [] { const char* v = strix::envcfg::text("STRIX_DIST_CRC_PARALLEL"); return !v || std::string(v) != "0"; }();  // default on
        if (parallel && bytes.size() >= 1024U && detail::crc32c_vector_available()) return detail::crc32c_vector(bytes);
        if (parallel && bytes.size() >= 12288U) return detail::crc32c_parallel(bytes);
        return crc32c_sse42(bytes);
    }
#elif defined(__aarch64__) && !defined(__HIP_DEVICE_COMPILE__)
    if (cpu::arch::neon::hardware().crc32) return cpu::arch::neon::crc32c(bytes);
#endif
    const auto& table = crc_table();
    std::uint32_t c = 0xffffffffU;
    for (const auto b : bytes) c = table[(c ^ static_cast<std::uint8_t>(b)) & 0xffU] ^ (c >> 8U);
    return c ^ 0xffffffffU;
}

std::pair<std::unique_ptr<Transport>, std::unique_ptr<Transport>> memory_pair() {
    auto a = std::make_shared<Channel>(), b = std::make_shared<Channel>();
    return {std::make_unique<MemoryTransport>(a, b), std::make_unique<MemoryTransport>(b, a)};
}

std::unique_ptr<Transport> usb4_host(const std::vector<std::string>& devices, const std::vector<std::uint32_t>& weights) {
    if (devices.empty() || devices.size() > max_streams) fail("usb4 host transport takes one to eight stream devices");
    if (!weights.empty() && weights.size() != devices.size()) fail("usb4 host transport: one weight per device");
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

std::unique_ptr<Transport> usb4_host_auto(const Usb4AutoOptions& options, Usb4Topology* topology) {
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

std::unique_ptr<Transport> tcp_listen(std::uint16_t port, std::chrono::milliseconds timeout) {
    const int server = ::socket(AF_INET, SOCK_STREAM, 0);
    if (server < 0) fail("socket failed");
    const int one = 1;
    ::setsockopt(server, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_ANY);
    address.sin_port = htons(port);
    if (::bind(server, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0 || ::listen(server, 1) != 0) {
        ::close(server);
        fail(std::string("bind/listen failed: ") + std::strerror(errno));
    }
    pollfd p{server, POLLIN, 0};
    if (::poll(&p, 1, static_cast<int>(timeout.count())) <= 0) {
        ::close(server);
        fail("no peer connected before the timeout");
    }
    const int fd = ::accept(server, nullptr, nullptr);
    ::close(server);
    if (fd < 0) fail("accept failed");
    return std::make_unique<TcpTransport>(fd, timeout);
}

std::unique_ptr<Transport> tcp_connect(const std::string& host, std::uint16_t port, std::chrono::milliseconds timeout) {
    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* found = nullptr;
    if (::getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &found) != 0 || !found) fail("cannot resolve " + host);
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (true) {
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd >= 0 && ::connect(fd, found->ai_addr, found->ai_addrlen) == 0) {
            ::freeaddrinfo(found);
            return std::make_unique<TcpTransport>(fd, timeout);
        }
        if (fd >= 0) ::close(fd);
        if (std::chrono::steady_clock::now() > deadline) {
            ::freeaddrinfo(found);
            fail("cannot connect to " + host);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

namespace {
std::uint64_t wall_ns() {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count());
}
} // namespace

class Communicator::Progress {
public:
    Worker worker;
    // STRIX_DIST_CRC_DEFER: sequence + 1 of the last message whose job handed it to finish() (trailer identity
    // checked) before its deferred CRC work; the job keeps running that work afterwards.
    std::atomic<std::uint64_t> delivered{0};
};

// Opt-in full-host pipeline. Both ranks must use the same chunk size. Each chunk
// carries the unchanged payload CRC plus the complete collective identity and its
// offset/total/version; a failed chunk never becomes visible to a consumer kernel.
//
// Over a transport whose links verify every piece in place (link::VerifiedExchange, verifies_delivery()), two forms
// (both on by default; =0 restores the earlier contract, which reads every chunk payload for its CRC on both ranks
// and acknowledges every chunk):
//  - single CRC (STRIX_DIST_SINGLE_CRC=1): the chunk payloads are not read a second time. The links already
//    computed the CRC-32C of every piece over these same staging buffers and delivered only pieces whose CRC and
//    sequence matched; their folded digests give the CRC-32C of each whole chunk message, and the collective ends with
//    a seal exchange that compares the CRC-32C of everything this rank received with what the peer says it sent
//    (and the identity of the collective). The seal is sent resendable whatever the small-message policy. Chunk
//    trailers carry trailer_link_digest instead of a payload CRC; both ranks must agree (the USB4 pairing refuses a
//    mismatch; without a pairing it is a named error on the exchange thread at the first chunk).
//  - pipelined chunks (STRIX_DIST_HOST_PIPELINED=1): a chunk's exchange returns when its bytes are handed to
//    the driver and the peer's chunk has arrived, without the wait for the peer's acknowledgement; the staging slab
//    stays resendable in place and the collective settles once, after its last chunk.
inline constexpr std::uint32_t trailer_link_digest = 4U;  // Trailer::flags: the payload CRC is the links' folded digest
inline constexpr std::uint64_t pipeline_chunk_record = 1U, pipeline_seal_record = 2U;  // Trailer::reserved[0]
class Communicator::Pipeline {
public:
    link::VerifiedExchange* links = nullptr;  // the transport's verified face (null: none, the two-pass contract)
    bool single_crc = false, pipelined = false;
    std::size_t chunk = 0;
    std::size_t capacity = 0;  // largest message of the chunked path (larger ones take the plain host path)
    std::byte *send = nullptr, *receive = nullptr;
    hipStream_t tx = nullptr, rx = nullptr;
    hipEvent_t producer = nullptr, consumer = nullptr;
    std::vector<hipEvent_t> ready;
    std::atomic<void*> destination{nullptr};
    bool async = false;
    double stage = 0, wire = 0, check_seconds = 0, reuse_wait = 0;
    std::unique_ptr<Worker> crc_send, crc_receive;
    std::atomic<std::size_t> prepared{0}, received{0};
    std::atomic<bool> failed{false};
    std::mutex failure_mutex;
    std::exception_ptr failure;
    void publish(std::atomic<std::size_t>& counter, std::size_t value) {
        { std::lock_guard lock(failure_mutex);
          if (!failed.load(std::memory_order_relaxed)) counter.store(value, std::memory_order_release); }
        counter.notify_one();
    }
    void fail(std::exception_ptr error = {}) {
        { std::lock_guard lock(failure_mutex);
          if (!failure && error) failure = error;
          failed.store(true, std::memory_order_release);
          prepared.store(SIZE_MAX, std::memory_order_release);
          received.store(SIZE_MAX, std::memory_order_release); }
        prepared.notify_all(); received.notify_all();
    }
    void wait_count(std::atomic<std::size_t>& counter, std::size_t target) {
        for (auto seen = counter.load(std::memory_order_acquire); seen < target; seen = counter.load(std::memory_order_acquire)) {
            if (failed.load(std::memory_order_acquire)) throw std::runtime_error("dist pipeline: a stage failed");
            counter.wait(seen, std::memory_order_acquire);
        }
        if (failed.load(std::memory_order_acquire)) throw std::runtime_error("dist pipeline: a stage failed");
    }
    bool crc_overlap_default = true;
    Pipeline(std::size_t bytes, std::size_t size, bool overlap_default, Transport* transport)
        : chunk(size), capacity(bytes), crc_overlap_default(overlap_default) {
        if (transport && transport->verifies_delivery()) links = dynamic_cast<link::VerifiedExchange*>(transport);
        single_crc = links && single_crc_wanted();
        pipelined = links && host_pipelined_wanted();
        const auto count = (capacity - 1U) / chunk + 1U;
        const auto allocation = capacity + count * sizeof(Trailer);
        try {
            check(strix::host_pin::allocate(reinterpret_cast<void**>(&send), allocation, hipHostMallocDefault), "pipeline send");
            check(strix::host_pin::allocate(reinterpret_cast<void**>(&receive), allocation, hipHostMallocDefault), "pipeline receive");
            check(hipStreamCreateWithFlags(&tx, hipStreamNonBlocking), "pipeline tx stream");
            check(hipStreamCreateWithFlags(&rx, hipStreamNonBlocking), "pipeline rx stream");
            check(hipEventCreateWithFlags(&producer, hipEventDisableTiming), "pipeline producer");
            check(hipEventCreateWithFlags(&consumer, hipEventDisableTiming), "pipeline consumer");
            ready.resize(count, nullptr);
            for (auto& e : ready) check(hipEventCreateWithFlags(&e, hipEventDisableTiming), "pipeline ready");
            if (const char* v = strix::envcfg::text("STRIX_DIST_HOST_CRC_OVERLAP"); overlap_default ? (!v || std::string(v) != "0") : (v && std::string(v) == "1")) {
                crc_send = std::make_unique<Worker>(); crc_receive = std::make_unique<Worker>();
                crc_send->name("u4-crctx"); crc_receive->name("u4-crcrx");
            }
        } catch (...) { cleanup(); throw; }
    }
    ~Pipeline() { cleanup(); }
    void cleanup() {
        fail();
        crc_send.reset(); crc_receive.reset(); // join jobs before releasing their events and pinned memory
        if (pipelined) links->release_pipelined(); // no link pass reads the send slab after this
        if (tx) (void)hipStreamSynchronize(tx);
        if (rx) (void)hipStreamSynchronize(rx);
        for (auto e : ready) if (e) (void)hipEventDestroy(e);
        if (producer) (void)hipEventDestroy(producer);
        if (consumer) (void)hipEventDestroy(consumer);
        if (tx) (void)hipStreamDestroy(tx);
        if (rx) (void)hipStreamDestroy(rx);
        if (send) (void)strix::host_pin::release(send);
        if (receive) (void)strix::host_pin::release(receive);
    }
};

Communicator::Communicator(Group group, std::unique_ptr<Transport> transport, std::size_t max_bytes)
    : group_(group), transport_(std::move(transport)), max_bytes_(max_bytes), progress_(std::make_unique<Progress>()) {
    if (!group_.valid_link() || !transport_ || max_bytes_ == 0U)
        throw std::invalid_argument("dist communicator needs a valid peer, a transport and a size bound");
    if (const char* c = strix::envcfg::text("STRIX_DIST_PROGRESS_CPU"); c && *c) {
        progress_->worker.pin(envcfg::number<int>("STRIX_DIST_PROGRESS_CPU", -1, 0, CPU_SETSIZE - 1));
        progress_->worker.name("u4-progress");
    }
    if (latency::enabled()) progress_->worker.name("u4-progress");
    if (const char* c = strix::envcfg::text("STRIX_DIST_PROGRESS_SPIN_US"); c && *c) {
        const auto duration = envcfg::number<int>("STRIX_DIST_PROGRESS_SPIN_US", 0, 0, 10000);
        progress_->worker.idle_spin(std::chrono::microseconds(duration));
    }
    if (const char* v = strix::envcfg::text("STRIX_DIST_ASYNC_START"); v && std::string(v) == "1") async_start_ = true;
    wait_timeout_ = std::chrono::milliseconds(envcfg::number<std::int64_t>("STRIX_DIST_WAIT_TIMEOUT_MS", wait_timeout_.count(), 1, max_wait_ms.count()));
    if (const char* t = strix::envcfg::text("STRIX_DIST_HOST_D2H_KERNEL_BYTES"); t && *t) {
        d2h_kernel_bytes_ = std::stoull(t);
        if (d2h_kernel_bytes_ > (std::size_t{1} << 20U))
            throw std::invalid_argument("STRIX_DIST_HOST_D2H_KERNEL_BYTES must be 0..1048576");
    }
    // default 262144 (with the lean releases of STRIX_DS41_READY_LEAN); =0: no readiness views
    staged_ready_bytes_ = transport_has(group_.transport_capabilities, staged_readiness) ? 262144U : 0U;
    if (const char* t = strix::envcfg::text("STRIX_DIST_STAGED_READY_BYTES"); t && *t) {
        staged_ready_bytes_ = std::stoull(t);
        if (staged_ready_bytes_ > (std::size_t{1} << 20U))
            throw std::invalid_argument("STRIX_DIST_STAGED_READY_BYTES must be 0..1048576");
    }
    // Fused staging (default; STRIX_DIST_STAGING=copy: off): kernels write and read these buffers directly (send_staging /
    // finish_staged), so they are coherent (no stale GPU-cached lines of a reused receive buffer); copy: the default
    // pinned memory and copies only. The event-based fused path keeps its coherent pools, independently of the separate
    // small readiness pools; "ready" falls back to fused above its limit.
    if (const char* v = strix::envcfg::text("STRIX_DIST_STAGING"); v && std::string(v) == "copy") fused_ = false;
    const unsigned staging_flags = fused_ ? hipHostMallocCoherent : hipHostMallocDefault;
    // A zero-copy transport (Transport::direct_capable) has the NIC pin these two buffers: they come from pages it can
    // reference (host_pin::allocate_io), never the runtime's driver pages (HSA_USERPTR_FOR_PAGED_MEM=0). Other
    // transports keep exactly the old allocation.
    direct_staging_ = transport_ && transport_->direct_capable();
    const auto staging_alloc = direct_staging_ ? &strix::host_pin::allocate_io : &strix::host_pin::allocate;
    // From here on this constructor owns raw buffers. Any later step that throws (the second buffer, the staged
    // readiness pools, a bad STRIX_DIST_HOST_CHUNK_BYTES, the pipeline, the trace file) releases all of them.
    struct Rollback {
        Communicator* owner;
        ~Rollback() {
            if (owner) owner->release_construction();
        }
    } rollback{this};
    check(staging_alloc(reinterpret_cast<void**>(&send_host_), max_bytes_ + sizeof(Trailer), staging_flags), "pinned send buffer");
    check(staging_alloc(reinterpret_cast<void**>(&receive_host_), max_bytes_ + sizeof(Trailer), staging_flags), "pinned receive buffer");
    if (d2h_kernel_bytes_)
        check(hipHostGetDevicePointer(&send_device_alias_, send_host_, 0), "mapped pinned send buffer for copy kernel");
    if (staged_ready_bytes_) {
        {
            int device = 0, native_atomics = 0;
            check(hipGetDevice(&device), "staged ready device");
            check(hipDeviceGetAttribute(&native_atomics, hipDeviceAttributeHostNativeAtomicSupported, device), "host atomics");
            if (!native_atomics) throw std::runtime_error("staged readiness requires native host atomics");
            const auto count = std::min(max_bytes_, staged_ready_bytes_) + sizeof(Trailer);
            check(strix::host_pin::allocate(reinterpret_cast<void**>(&staged_send_host_), count, hipHostMallocCoherent), "coherent staged send");
            check(strix::host_pin::allocate(reinterpret_cast<void**>(&staged_receive_host_), count, hipHostMallocCoherent), "coherent staged receive");
            check(hipHostMalloc(reinterpret_cast<void**>(&producer_flag_), sizeof(StagedReady), hipHostMallocCoherent), "producer readiness");
            check(hipHostMalloc(reinterpret_cast<void**>(&consumer_flag_), sizeof(StagedReady), hipHostMallocCoherent), "consumer readiness");
            new (producer_flag_) StagedReady{};
            new (consumer_flag_) StagedReady{};
            check(hipMalloc(reinterpret_cast<void**>(&staged_counters_), 2 * sizeof(unsigned)), "staged block counters");
            check(hipMemset(staged_counters_, 0, 2 * sizeof(unsigned)), "staged block counters initialization");
            // Device-memory hipMemset may return before completion. Producers
            // use a nonblocking caller stream, which need not wait on the null
            // stream. Finish this one-time initialization before exposing views.
            check(hipStreamSynchronize(nullptr), "staged block counters initialized");
            producer_flag_->block_counter = staged_counters_;
            consumer_flag_->block_counter = staged_counters_ + 1;
            check(hipHostGetDevicePointer(&staged_send_device_, staged_send_host_, 0), "staged send alias");
            check(hipHostGetDevicePointer(&staged_receive_device_, staged_receive_host_, 0), "staged receive alias");
            check(hipHostGetDevicePointer(reinterpret_cast<void**>(&producer_flag_device_), producer_flag_, 0), "producer readiness alias");
            check(hipHostGetDevicePointer(reinterpret_cast<void**>(&consumer_flag_device_), consumer_flag_, 0), "consumer readiness alias");
        }
    }
    // default on (ds41/xfer t1: R6 -0.7 %, R1/N8 equal or better, exact); =0: inline CRCs
    crc_defer_ = transport_has(group_.transport_capabilities, deferred_crc);
    if (const char* v = strix::envcfg::text("STRIX_DIST_CRC_DEFER"); v && v[0] == '0' && v[1] == '\0') crc_defer_ = false;
    // A deferred CRC hands the payload over before it is checked: only over a transport that verified the bytes
    // already (both ranks agree, the integrity mode is in the pairing plan). Otherwise each payload is checked first.
    if (!transport_->verifies_delivery()) crc_defer_ = false;
    {  // default 4 MiB chunks (two-node device receipt; 1048576 = the earlier default); =0: one piece
        const char* v = strix::envcfg::text("STRIX_DIST_HOST_CHUNK_BYTES");
        const auto chunk = v && *v ? static_cast<std::size_t>(std::stoull(v)) : (transport_has(group_.transport_capabilities, host_chunk_default) ? std::size_t{4194304} : std::size_t{0});
        if (chunk && (chunk < 65536U || chunk > (16U << 20U) || chunk % 64U))
            throw std::invalid_argument("STRIX_DIST_HOST_CHUNK_BYTES: 0 or a multiple of 64 in [65536,16777216]");
        if (chunk && max_bytes_ > chunk) pipeline_ = std::make_unique<Pipeline>(max_bytes_, chunk, transport_has(group_.transport_capabilities, host_crc_overlap_default), transport_.get());
    }
    if (const char* t = strix::envcfg::text("STRIX_DIST_TRACE"); t && *t) {
        auto path = std::string(t) + ".r" + std::to_string(group_.rank);
        if (group_.world > 2U) path += ".p" + std::to_string(group_.peer_rank());
        trace_ = std::fopen(path.c_str(), "w");
        if (!trace_) throw std::runtime_error("dist trace: cannot open " + path);
        std::fprintf(trace_, "# H seq bytes tag layer entry produced staged peer_staged received validated consumer (host path)\n"
                             "# G seq bytes tag layer rings entry produced tx_submitted rx_done tx_done consumer (GPU-direct; 0: not seen)\n"
                             "# wall-clock ns; produced: the CPU saw the producer done; consumer: the received bytes are in device\n"
                             "# memory for the next kernel (host: H2D copy end, GPU-direct: gather end, both from GPU events)\n");
    }
    rollback.owner = nullptr;  // constructed: the destructor owns them from here
}
void Communicator::release_construction() noexcept {
    pipeline_.reset();  // its own streams, events and slabs, before the buffers below
    if (trace_) std::fclose(trace_);
    trace_ = nullptr;
    if (staged_counters_) (void)hipFree(staged_counters_);
    if (consumer_flag_) (void)hipHostFree(consumer_flag_);
    if (producer_flag_) (void)hipHostFree(producer_flag_);
    if (staged_receive_host_) (void)strix::host_pin::release(staged_receive_host_);
    if (staged_send_host_) (void)strix::host_pin::release(staged_send_host_);
    if (receive_host_) (void)strix::host_pin::release(receive_host_);
    if (send_host_) (void)strix::host_pin::release(send_host_);
    staged_counters_ = nullptr;
    consumer_flag_ = producer_flag_ = nullptr;
    staged_receive_host_ = staged_send_host_ = receive_host_ = send_host_ = nullptr;
}
Communicator::Communicator(Group group, std::unique_ptr<Transport> transport, std::unique_ptr<DeviceExchange> direct, std::size_t max_bytes)
    : Communicator(group, std::move(transport), std::move(direct), max_bytes, DeviceRouting::configured) {}
Communicator::Communicator(Group group, std::unique_ptr<Transport> transport, std::unique_ptr<DeviceExchange> direct,
                           std::size_t max_bytes, DeviceRouting routing)
    : Communicator(group, std::move(transport), max_bytes) {
    direct_ = std::move(direct);
    if (direct_) direct_chunk_overlap_ = strix::envcfg::flag("STRIX_DIST_GPU_CHUNK_OVERLAP", true);
    if (direct_ && trace_) direct_->set_trace(trace_);
    if (direct_) {
        if (routing == DeviceRouting::lockstep) enable_lockstep_gpu_routes();
        else configure_routes();
    }
}

void Communicator::resize_bytes(std::size_t bytes, bool grow_pipeline) {
    if (bytes == max_bytes_) return;
    if (bytes < staged_ready_bytes_) throw std::invalid_argument("dist resize below staged readiness capacity");
    if (started_ || direct_started_ || staged_prepared_ || staged_receive_held_)
        throw std::logic_error("dist reserve while an exchange is in flight");
    drain_tail();
    check(hipDeviceSynchronize(), "reserve sync");
    const auto old_bytes = max_bytes_;
    const auto chunk = pipeline_ ? pipeline_->chunk : 0;
    const bool overlap_default = pipeline_ && pipeline_->crc_overlap_default;
    if (grow_pipeline) pipeline_.reset();
    if (direct_id_ >= 0) transport_->unregister_direct(direct_id_);  // both ranks resize at the same point
    direct_id_ = -1;
    direct_tried_ = false;  // registered again, collectively, at the next host-path exchange
    check(strix::host_pin::release(send_host_), "release send capacity");
    send_host_ = nullptr;
    check(strix::host_pin::release(receive_host_), "release receive capacity");
    receive_host_ = nullptr;
    send_device_alias_ = nullptr;
    const unsigned flags = fused_ ? hipHostMallocCoherent : hipHostMallocDefault;
    const auto staging_alloc = direct_staging_ ? &strix::host_pin::allocate_io : &strix::host_pin::allocate;
    check(staging_alloc(reinterpret_cast<void**>(&send_host_), bytes + sizeof(Trailer), flags), "grow pinned send buffer");
    check(staging_alloc(reinterpret_cast<void**>(&receive_host_), bytes + sizeof(Trailer), flags), "grow pinned receive buffer");
    if (d2h_kernel_bytes_) check(hipHostGetDevicePointer(&send_device_alias_, send_host_, 0), "grow send alias");
    if (chunk && grow_pipeline) pipeline_ = std::make_unique<Pipeline>(bytes, chunk, overlap_default, transport_.get());
    max_bytes_ = bytes;
    for (auto& r : routes_) if (!r.direct && r.up_to == old_bytes) r.up_to = bytes;
}

const Route& Communicator::route(std::size_t bytes) const { return routes_[route_index(routes_, bytes)]; }
std::string Communicator::route_text() const {
    std::ostringstream out;
    for (std::size_t i = 0; i < routes_.size(); ++i) {
        const auto& r = routes_[i];
        out << (i ? "," : "") << (r.up_to == SIZE_MAX ? std::string("inf") : std::to_string(r.up_to)) << ':'
            << (!r.direct ? "host" : r.host_percent ? "mix" : "gpu");
        if (r.host_percent) out << ':' << r.rings << ':' << r.host_percent;
        else if (r.direct && r.rings) out << ':' << r.rings;
    }
    return out.str();
}

namespace {
std::vector<Route> parse_routes(const std::string& text) {
    std::vector<Route> out;
    std::stringstream in(text);
    for (std::string item; std::getline(in, item, ',');) {
        std::stringstream f(item);
        std::string up, path, rings, percent;
        std::getline(f, up, ':');
        std::getline(f, path, ':');
        std::getline(f, rings, ':');
        std::getline(f, percent, ':');
        Route r;
        r.up_to = up == "inf" ? SIZE_MAX : static_cast<std::size_t>(std::stoull(up));
        if (path != "host" && path != "gpu" && path != "mix") throw std::invalid_argument("STRIX_DIST_ROUTE: path must be host, gpu or mix: " + item);
        r.direct = path != "host";
        r.rings = rings.empty() ? 0U : static_cast<unsigned>(std::stoul(rings));
        if (path == "mix") {
            r.host_percent = percent.empty() ? 0U : static_cast<unsigned>(std::stoul(percent));
            if (r.host_percent == 0U || r.host_percent > 99U) throw std::invalid_argument("STRIX_DIST_ROUTE: mix needs RINGS:HOST_PERCENT (1..99): " + item);
        } else if (!percent.empty()) throw std::invalid_argument("STRIX_DIST_ROUTE: only mix takes a host share: " + item);
        if (!out.empty() && r.up_to <= out.back().up_to) throw std::invalid_argument("STRIX_DIST_ROUTE: sizes must increase: " + text);
        out.push_back(r);
    }
    if (out.empty()) throw std::invalid_argument("STRIX_DIST_ROUTE: empty table");
    out.back().up_to = SIZE_MAX;
    return out;
}
} // namespace

// Measures every candidate (host path, direct on 1..rings rings) at a grid of sizes, both ranks in the same order;
// rank 0 picks the fastest p50 per size and both apply its table.
void Communicator::configure_routes() {
    const char* raw_route = strix::envcfg::text("STRIX_DIST_ROUTE");
    const std::string mode(resolve_device_route(raw_route ? std::string_view(raw_route) : std::string_view{}));
    const bool host_allowed = transport_->name().rfind("tcp", 0) != 0;
    if (mode == "table") {
        // The measured defaults (2026-10-21, poll kernel). With host streams (mixed layout, e.g. data0 host + data1
        // gpu_direct): small messages on the host path (up to STRIX_DIST_ROUTE_HOST_MAX_BYTES, default 65536; 0 routes
        // decode <=64 KiB directly to GPU-direct), two rings up to 1 MB, above that STRIX_DIST_ROUTE_LARGE (default
        // "host": host up to max_bytes_ following grow(), mixed beyond; "gpu": all rings GPU-direct, closing the 16 MiB
        // prefill host hole; "mix": 35 % host + all rings). Without host streams (every stream gpu_direct): one ring up
        // to 32 KB, two up to 256 KB, every ring above.
        // Why the incumbent defaults keep host bands (2026-11-30, 2bq pair): idle mix is faster (64 MB 3.39 GB/s vs
        // 2.67), but large prefill exchanges overlap compute where rings' DMA fell to ~1 GB/s while host kept 1.92 GB/s
        // (DS41 8K EXACT pair: 1062.7 tok/s mix tail vs 1153.5 / 1147.9 host tail). Use STRIX_DIST_ROUTE=gpu_table or
        // STRIX_DIST_ROUTE_HOST_MAX_BYTES=0 / STRIX_DIST_ROUTE_LARGE=gpu|mix for clean 2x Strix A/B.
        const auto options = configured_default_route_table_options();
        routes_ = parse_routes(build_default_route_table(host_allowed, max_bytes_, direct_->rings(), options));
        return;
    }
    if (mode == "gpu_table") { enable_lockstep_gpu_routes(); return; }
    if (mode == "gpu") { routes_ = {Route{SIZE_MAX, true, 0}}; return; }
    if (mode == "host") {
        if (!host_allowed) throw std::invalid_argument("STRIX_DIST_ROUTE=host: the transport is only a control channel here");
        routes_ = parse_routes(rules::host_capped_tail(max_bytes_));
        return;
    }
    // auto_loaded (opt-in): the same measurement as auto, taken in the regime the routes are used in. A memory-read
    // load runs on the device meanwhile (large exchanges overlap prefill compute, and the paths lose different amounts
    // of their idle rate under it), and the small grid points leave an idle gap before each timed exchange (decode
    // exchanges come after a compute gap, not back to back). Both ranks run it (each loads its own device), with the
    // same load: its size, batch, workgroups and gap are the operator's declaration for the pair's devices
    // (STRIX_DIST_ROUTE_LOAD, rules::parse_route_load); none of them is compiled in, and the ranks' table messages
    // carry the mode and the regime, so a rank calibrated otherwise is refused by name.
    const bool loaded = mode == "auto_loaded";
    if (mode != "auto" && !loaded) {
        set_routes(mode);
        return;
    }
    rules::RouteLoad regime;
    if (loaded) {
        const char* declared = strix::envcfg::text("STRIX_DIST_ROUTE_LOAD");
        if (!declared || !*declared)
            throw std::invalid_argument("STRIX_DIST_ROUTE=auto_loaded needs the load declared for this pair's devices: "
                                        "STRIX_DIST_ROUTE_LOAD=ring=BYTES,passes=N,blocks=N,gap_us=N,gap_up_to=BYTES (the same on both ranks)");
        regime = rules::parse_route_load(declared);
    }
    const std::string calibration = loaded ? mode + " " + regime.text() : mode;
    struct RouteLoad {
        std::size_t bytes = 0;            // the buffer every pass reads
        unsigned passes = 0, blocks = 0;  // launches per batch; workgroups per launch
        hipStream_t stream{};
        void *ring = nullptr, *sink = nullptr;
        std::array<hipEvent_t, 2> tail{};
        std::array<bool, 2> queued{};
        bool on = false;
        void start() {
            check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "route load stream");
            check(hipMalloc(&ring, bytes), "route load buffer");
            check(hipMalloc(&sink, 64U), "route load sink");
            check(hipMemsetAsync(ring, 0x3C, bytes, stream), "route load buffer");
            for (auto& e : tail) check(hipEventCreateWithFlags(&e, hipEventDisableTiming), "route load event");
            on = true;
            feed();
        }
        // Two batches are kept queued: a batch that finished is queued again, so the device never runs out of load
        // during a timed exchange (a batch is tens of milliseconds, the longest grid point a few).
        void feed() {
            if (!on) return;
            for (std::size_t i = 0; i < tail.size(); ++i) {
                if (queued[i]) {
                    const auto e = hipEventQuery(tail[i]);
                    if (e == hipErrorNotReady) continue;
                    check(e, "route load");
                }
                for (unsigned pass = 0; pass < passes; ++pass) enqueue_read_test(ring, ring, bytes, 1, blocks, sink, stream);
                check(hipEventRecord(tail[i], stream), "route load event");
                queued[i] = true;
            }
        }
        ~RouteLoad() {
            if (stream) (void)hipStreamSynchronize(stream);
            for (auto e : tail)
                if (e) (void)hipEventDestroy(e);
            if (ring) (void)hipFree(ring);
            if (sink) (void)hipFree(sink);
            if (stream) (void)hipStreamDestroy(stream);
        }
    } load;
    if (loaded) {
        load.bytes = static_cast<std::size_t>(regime.ring_bytes);
        load.passes = regime.passes;
        load.blocks = regime.blocks;
        load.start();
    }
    routes_ = {Route{SIZE_MAX, true, 0}};
    std::vector<std::size_t> grid;
    for (std::size_t g : {std::size_t{64}, std::size_t{1024}, std::size_t{4096}, std::size_t{20480}, std::size_t{65536}, std::size_t{163840},
                          std::size_t{524288}, std::size_t{2} << 20U, std::size_t{8} << 20U})
        grid.push_back(g);
    const std::size_t largest = grid.back();
    hipStream_t s{};
    void *local = nullptr, *remote = nullptr;
    check(hipStreamCreateWithFlags(&s, hipStreamNonBlocking), "route calibration stream");
    check(hipMalloc(&local, largest), "route calibration buffer");
    check(hipMalloc(&remote, largest), "route calibration buffer");
    check(hipMemsetAsync(local, 0x5A, largest, s), "route calibration buffer");
    struct Candidate { bool direct; unsigned rings; };
    std::vector<Candidate> candidates;
    for (unsigned r = 1; r <= direct_->rings(); ++r) candidates.push_back({true, r});
    std::vector<rules::RoutePick> picks;
    std::uint32_t round = 0;
    for (std::size_t i = 0; i < grid.size(); ++i) {
        const auto g = grid[i];
        const unsigned iterations = g <= 65536U ? 40U : g <= (1U << 20U) ? 12U : 4U;
        double best = 1e30;
        Candidate pick{true, 0};
        auto all = candidates;
        if (host_allowed && g <= max_bytes_) all.push_back({false, 0});
        for (const auto& c : all) {
            std::vector<double> t;
            for (unsigned k = 0; k < iterations + 2U; ++k) {
                check(hipStreamSynchronize(s), "route calibration");
                if (loaded) {
                    load.feed();
                    if (g <= regime.gap_up_to)
                        for (const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(regime.gap_us);
                             std::chrono::steady_clock::now() < until;)
                            cpu_relax();
                }
                const auto t0 = std::chrono::steady_clock::now();
                const Tag tag{static_cast<std::uint32_t>(TagKind::control), 0xCA11U, round++};
                if (c.direct) {
                    direct_->use_rings(c.rings);
                    // through the router-free path: one direct exchange (chunked above the capacity)
                    routes_ = {Route{SIZE_MAX, true, c.rings}};
                } else {
                    routes_ = {Route{SIZE_MAX, false, 0}};
                }
                exchange(s, local, remote, g, tag);
                check(hipStreamSynchronize(s), "route calibration");
                if (k >= 2U) t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(t.begin(), t.end());
            const double p50 = t[t.size() / 2U];
            if (p50 < best) { best = p50; pick = c; }
        }
        picks.push_back({g, pick.direct, pick.rings});
    }
    // A host band ends at the host capacity (the validation below): the builder never emits `inf:host` above it.
    const std::string table = rules::calibrated_route_table(picks, max_bytes_);
    check(hipStreamSynchronize(s), "route calibration");
    (void)hipFree(local);
    (void)hipFree(remote);
    (void)hipStreamDestroy(s);
    // The lower endpoint's table, as a fixed-size message (both endpoints send the same size).
    std::vector<std::byte> out(1024), in(1024);
    // A plain `auto` calibration sends its table alone (the incumbent bytes); a loaded one states its mode and regime.
    const auto mine = rules::route_table_message(calibration, table);
    if (mine.size() >= out.size()) throw std::logic_error("route table too long");
    std::memcpy(out.data(), mine.data(), mine.size());
    transport_->exchange(out, in);
    const auto* peer_text = reinterpret_cast<const char*>(in.data());
    const auto peer = rules::parse_route_table_message(std::string(peer_text, strnlen(peer_text, in.size())));
    if (peer.mode != calibration)
        throw std::runtime_error("dist routes: the ranks calibrated differently (this rank: " + calibration + "; peer: " + peer.mode +
                                 "): STRIX_DIST_ROUTE and STRIX_DIST_ROUTE_LOAD must match on both ranks");
    routes_ = parse_routes(group_.link_rank() == 0U ? table : peer.table);
    for (const auto& r : routes_)
        if (!r.direct && r.up_to > max_bytes_) throw std::runtime_error("route table sends " + std::to_string(r.up_to) + " B over the host path (max " +
                                                                         std::to_string(max_bytes_) + ")");
    stats_ = CommunicatorStats{};
}
DeviceReplay* Communicator::device_replay(hipStream_t stream) {
    return direct_ ? direct_->replay(stream) : nullptr;
}
void Communicator::enable_lockstep_gpu_routes() {
    routes_ = parse_routes("32768:gpu:1,262144:gpu:2,inf:gpu:" + std::to_string(direct_->rings()));
}
void Communicator::set_next_direct_hint(std::size_t next_bytes) noexcept {
    hinted_ = true;
    next_hint_ = next_bytes;
}
void Communicator::set_routes(const std::string& table) {
    if (!direct_) throw std::logic_error("dist routes: no device exchange");
    if (started_ || direct_started_ || staged_ || staged_prepared_ || staged_receive_held_)
        throw std::logic_error("dist routes: a staged view or exchange is in flight");
    auto routes = parse_routes(table);
    const bool host_allowed = transport_->name().rfind("tcp", 0) != 0;
    for (const auto& r : routes)
        if ((!r.direct || r.host_percent) && (!host_allowed || (!r.direct && r.up_to > max_bytes_)))
            throw std::invalid_argument("STRIX_DIST_ROUTE: host path not available for " + table);
    routes_ = std::move(routes);
}

void Communicator::check_exchanges() const {
    if (direct_)
        if (const auto f = direct_->failure(); !f.empty()) throw std::runtime_error("dist exchange: gpu-direct: " + f);
}
std::string Communicator::transport_name() const {
    return direct_ ? direct_->name() + " + control " + transport_->name() + "; routes " + route_text() : transport_->name();
}

void Communicator::signal_cancel(const std::string& reason) noexcept {
    const std::lock_guard<std::mutex> cancel_lock(cancel_mutex_);  // concurrent callers signal once each in turn
    {
        const std::lock_guard<std::mutex> terminal_lock(terminal_mutex_);
        if (terminal_.empty()) terminal_ = reason;
    }
    cancel_.store(true, std::memory_order_release);
    if (direct_) direct_->signal_cancel(reason.c_str());
    if (pipeline_) pipeline_->fail();
    // Phase 1 only wakes: no progress_ / CRC-worker reset and no write of started_, because a thread that is inside
    // start_host() / finish() on this communicator still dereferences them. retire_cancelled() frees them after it joined.
    try { transport_->abort_pair({group_.link_rank(), pair::FailureReason::worker}, reason); } catch (...) {}
}

void Communicator::retire_cancelled() noexcept {
    const std::lock_guard<std::mutex> cancel_lock(cancel_mutex_);
    if (!cancel_.load(std::memory_order_acquire)) return;  // nothing was signalled: nothing to retire
    // The worker joins even after a timeout/error: no host job may submit another HIP operation against caller-owned
    // events after this returns. The progress object itself stays alive: an exchange caller on another thread may be
    // reading it (wait(): delivered / idle), for example after a one-phase cancel_pending() from another thread, and
    // wakes with the cancellation; a later post() refuses. The communicator releases it.
    if (progress_) progress_->worker.retire_cancelled();
    // An engine without DeviceCancellation joined nothing: its worker may still submit device work, so this
    // communicator does not report the retirement.
    const bool direct_retired = !direct_ || direct_->retire_cancelled();
    // The CRC workers retire in place as well: a caller still inside an exchange dereferences them (join, post) and
    // then sees the cancellation; they are released with the pipeline.
    if (pipeline_) {
        if (pipeline_->crc_send) pipeline_->crc_send->retire_cancelled();
        if (pipeline_->crc_receive) pipeline_->crc_receive->retire_cancelled();
    }
    started_ = pipeline_started_ = false;
    if (direct_retired) retired_.store(true, std::memory_order_release);
}

void Communicator::cancel_pending(const std::string& reason) noexcept {
    signal_cancel(reason);
    retire_cancelled();
}

Communicator::~Communicator() {
    if (trace_pending_) try { flush_trace(); } catch (...) {}
    direct_.reset(); // waits for its in-flight exchange and releases its streams
    if (started_) {
        cancel_.store(true, std::memory_order_release); // the job's own waits stop
        if (pipeline_started_) {
            pipeline_->fail();
            transport_->abort("dist pipeline: destroyed with an exchange in flight");
        }
        try {
            if (!progress_->worker.wait_until(std::chrono::steady_clock::now() + wait_timeout_)) {
                transport_->abort("dist exchange: destroyed with an exchange in flight");
                (void)progress_->worker.wait_until(std::chrono::steady_clock::now() + std::chrono::seconds(5));
            }
        } catch (...) {}
    }
    // Stage jobs use pipeline_ through this communicator, including their failure
    // handler. Join them while the owning pointer is still non-null: unique_ptr
    // reset clears it BEFORE entering Pipeline's destructor.
    if (pipeline_) {
        pipeline_->fail();
    }
    progress_.reset(); // no progress job may read the CRC-worker pointers after this
    if (rx_pending_sequence_ && terminal().empty())  // a collective sequence should end with an ordinary exchange
        std::fprintf(stderr, "dist exchange: destroyed before the deferred CRC of exchange %llu was checked\n",
                     static_cast<unsigned long long>(rx_pending_sequence_ - 1U));
    if (pipeline_) {
        pipeline_->crc_send.reset();
        pipeline_->crc_receive.reset();
    }
    pipeline_.reset();
    // Teardown only: a forgotten release, a prepared-but-not-started producer or
    // a host timeout cannot free storage still referenced by this stream.
    bool retired = !staged_exposed_ || hipStreamSynchronize(staged_stream_) == hipSuccess;
    if (send_ready_) {
        retired = hipEventSynchronize(send_ready_) == hipSuccess && retired;
        (void)hipEventDestroy(send_ready_);
    }
    if (crc_prefix_ready_) {
        retired = hipEventSynchronize(crc_prefix_ready_) == hipSuccess && retired;
        (void)hipEventDestroy(crc_prefix_ready_);
    }
    if (receive_done_) {
        retired = hipEventSynchronize(receive_done_) == hipSuccess && retired;
        (void)hipEventDestroy(receive_done_);
    }
    if (trace_) std::fclose(trace_);
    if (!retired) {
        std::fprintf(stderr, "dist rank %u: exchange storage quarantined after device retirement failed\n", group_.rank);
        return;
    }
    if (consumer_flag_) (void)hipHostFree(consumer_flag_);
    if (staged_counters_) (void)hipFree(staged_counters_);
    if (producer_flag_) (void)hipHostFree(producer_flag_);
    if (staged_receive_host_) (void)strix::host_pin::release(staged_receive_host_);
    if (staged_send_host_) (void)strix::host_pin::release(staged_send_host_);
    if (direct_id_ >= 0 && transport_) transport_->unregister_direct(direct_id_);
    (void)strix::host_pin::release(send_host_);
    (void)strix::host_pin::release(receive_host_);
    if (pre_copy_) (void)hipEventDestroy(pre_copy_);
    if (h2d_done_) (void)hipEventDestroy(h2d_done_);
}

void Communicator::release_transport(hipStream_t stream) {
    quiesce(stream);
    drain_tail();
    check(hipStreamSynchronize(stream), "communicator transport handoff");
}

void Communicator::quiesce(hipStream_t stream) {
    if (started_ || direct_started_ || staged_ || staged_prepared_ || staged_receive_held_)
        throw std::logic_error("dist exchange: quiesce() while a staged view or exchange is in flight");
    if (direct_) direct_->quiesce(stream);
    if (consumer_pending_token_) {
        try { wait_staged_flag(consumer_flag_, consumer_pending_token_, std::chrono::steady_clock::now() + wait_timeout_); }
        catch (const std::exception& e) { stop(e.what()); }
        consumer_pending_token_ = 0;
    }
}

namespace {
void reset_staged_flag(StagedReady* flag, std::uint64_t token) {
    static_assert(std::atomic_ref<std::uint64_t>::is_always_lock_free);
    std::atomic_ref<std::uint64_t>(flag->done).store(0, std::memory_order_relaxed);
    std::atomic_ref<std::uint64_t>(flag->ready).store(token, std::memory_order_release);
}
}

void Communicator::wait_staged_flag(StagedReady* flag, std::uint64_t token, std::chrono::steady_clock::time_point deadline) {
    for (unsigned i = 0;; ++i) {
        const auto done = std::atomic_ref<std::uint64_t>(flag->done).load(std::memory_order_acquire);
        if (done == token) return;
        if (done != 0) throw std::runtime_error("staged readiness: wrong generation, expected " + std::to_string(token) + " got " + std::to_string(done));
        if ((i & 1023U) == 0U && (cancel_.load(std::memory_order_acquire) || std::chrono::steady_clock::now() >= deadline))
            throw std::runtime_error("staged readiness: producer/consumer did not release generation " + std::to_string(token) + " before its deadline");
        cpu_relax();
    }
}

ProducerStage Communicator::prepare_staged_ready(hipStream_t stream, std::size_t bytes) {
    if (!staged_ready_bytes_ || !bytes || bytes > max_bytes_ || bytes > staged_ready_bytes_ || trace_ ||
        (direct_ && route(bytes).direct)) return {};
    if (const auto stopped = terminal(); !stopped.empty()) throw std::runtime_error("staged readiness: communicator stopped: " + stopped);
    if (started_ || direct_started_ || staged_ || staged_prepared_ || staged_receive_held_)
        throw std::logic_error("staged readiness: previous view or exchange not released");
    if (staged_exposed_ && stream != staged_stream_) throw std::logic_error("staged readiness: one stream per communicator");
    if (sequence_ == UINT64_MAX) throw std::overflow_error("staged readiness: generation exhausted");
    staged_stream_ = stream;
    staged_exposed_ = staged_prepared_ = true;
    staged_prepared_bytes_ = bytes;
    staged_token_ = sequence_ + 1U;
    reset_staged_flag(producer_flag_, staged_token_);
    return ProducerStage{staged_send_device_, producer_flag_device_, staged_token_, staged_counters_};
}

void Communicator::start_staged_ready(hipStream_t stream, std::size_t bytes, const Tag& tag) {
    if (const auto stopped = terminal(); !stopped.empty()) throw std::runtime_error("staged readiness: communicator stopped: " + stopped);
    if (!staged_prepared_ || started_ || direct_started_ || bytes != staged_prepared_bytes_ || stream != staged_stream_)
        throw std::logic_error("staged readiness: start without the matching prepared producer");
    tag_ = tag;
    if (consumer_pending_token_) {
        try { wait_staged_flag(consumer_flag_, consumer_pending_token_, std::chrono::steady_clock::now() + wait_timeout_); }
        catch (const std::exception& e) { stop(e.what()); }
        consumer_pending_token_ = 0;
    }
    std::swap(send_host_, staged_send_host_);
    std::swap(receive_host_, staged_receive_host_);
    staged_prepared_ = false;
    staged_started_ = true;
    // start_host records only CPU state on this path; progress waits on producer_flag_.
    start_host(stream, nullptr, bytes);
}

ConsumerStage Communicator::finish_staged_ready() {
    if (!staged_started_ || !started_) throw std::logic_error("staged readiness: finish without start");
    finish_host(staged_stream_, nullptr); // validates the exact same in-band trailer and CRC
    std::swap(send_host_, staged_send_host_);
    std::swap(receive_host_, staged_receive_host_);
    staged_started_ = false;
    staged_receive_held_ = true;
    reset_staged_flag(consumer_flag_, staged_token_); // CPU payload writes happen before GPU's acquire
    latency::mark("consumer_view_ready");
    return ConsumerStage{staged_receive_device_, consumer_flag_device_, staged_token_, staged_counters_ + 1};
}

void Communicator::release_staged_ready(hipStream_t stream) {
    if (!staged_receive_held_ || started_ || stream != staged_stream_)
        throw std::logic_error("staged readiness: release without the matching consumer");
    consumer_pending_token_ = staged_token_;
    staged_receive_held_ = false;
}

void* Communicator::send_staging(std::size_t bytes) const {
    if (!fused_ || !terminal().empty() || started_ || direct_started_ || staged_ || staged_prepared_ || staged_receive_held_ || bytes == 0U || bytes > max_bytes_) return nullptr;
    if (direct_ && route(bytes).direct) return nullptr;
    void* device = nullptr;
    if (hipHostGetDevicePointer(&device, send_host_, 0) != hipSuccess) return nullptr;
    return device;
}
void Communicator::start_staged(hipStream_t stream, std::size_t bytes, const Tag& tag) {
    if (const auto stopped = terminal(); !stopped.empty()) throw std::runtime_error("dist exchange: the communicator stopped earlier: " + stopped);
    if (send_staging(bytes) == nullptr) throw std::logic_error("dist exchange: start_staged() without a host-path staging buffer");
    if (trace_pending_) flush_trace();
    tag_ = tag;
    // Set before start_host(): a fused view defers its CRC like a ready view (the consumer reads the receive view).
    staged_ = true;
    try {
        start_host(stream, nullptr, bytes);
    } catch (...) {
        staged_ = false;
        throw;
    }
}
const void* Communicator::finish_staged(hipStream_t stream) {
    if (!staged_ || !started_) throw std::logic_error("dist exchange: finish_staged() without start_staged()");
    finish_host(stream, nullptr);
    void* device = nullptr;
    check(hipHostGetDevicePointer(&device, receive_host_, 0), "receive staging");
    return device;
}
void Communicator::release_staged(hipStream_t stream) {
    if (!staged_) throw std::logic_error("dist exchange: release_staged() without start_staged()");
    staged_ = false;
    // the consumers enqueued so far read the receive buffer: it is reused only after them
    if (!receive_done_) check(hipEventCreateWithFlags(&receive_done_, hipEventDisableTiming), "receive event");
    check(hipEventRecord(receive_done_, stream), "receive event");
    receive_pending_ = true;
}

void Communicator::exchange(hipStream_t stream, const void* local, void* remote, std::size_t bytes, const Tag& tag) {
    start(stream, local, bytes, tag);
    finish(stream, remote);
}

// The hint before a device start(): a symmetric exchange guesses the next message (its receive is posted early); a
// one-way transfer sets its direction instead and posts nothing early.
void Communicator::direct_hint(std::size_t bytes, unsigned rings) {
    if (direction_ == ExchangeDirection::both) direct_->expect_next(bytes, rings);
    else if (!direct_->use_direction(direction_)) throw std::logic_error("dist transfer: the device exchange has no one-way form");
}

void Communicator::start_direct_chunk(hipStream_t stream, std::size_t offset, std::size_t chunk) {
    const auto n = std::min(chunk, direct_bytes_ - offset);
    // After the final chunk, predict the first chunk of another message of this size.
    const auto remaining = direct_bytes_ - offset - n;
    // A single short message may fit the full capacity, including the
    // bytes above the 64-byte-rounded limit used for non-final chunks.
    const auto predicted = hinted_ && next_hint_ <= direct_->capacity() ? next_hint_ : chunk;
    const auto after = remaining ? std::min(chunk, remaining) : predicted;
    if (!remaining) hinted_ = false;
    direct_->use_rings(direct_offset_ ? mix_rings_ : route(n).rings);
    direct_hint(after, direct_offset_ ? mix_rings_ : route(after).rings);
    direct_->start(stream, direct_local_ ? static_cast<const std::byte*>(direct_local_) + offset : nullptr, n,
                   ExchangeIdentity{group_.plan, tag_.request, tag_.kind, tag_.layer + static_cast<std::uint32_t>(offset / chunk)});
}

namespace {
struct TransferDirectionScope {
    ExchangeDirection& value;
    ~TransferDirectionScope() { value = ExchangeDirection::both; }
};
}

bool Communicator::transfer(hipStream_t stream, bool sending, void* device, std::size_t bytes, const Tag& tag) {
    if (!device || bytes == 0U) throw std::invalid_argument("dist transfer size or buffer");
    // Host route: one way on the host transport. Pure device and mixed routes need the engine's one-way form (the mixed
    // route's head goes one way on the host transport at the same time as its device tail).
    if (direct_ && route(bytes).direct) {
        // Ask once whether the engine has a one-way form; the probe leaves the next start() symmetric.
        if (!one_way_probed_) {
            one_way_ = direct_->use_direction(ExchangeDirection::send);
            if (one_way_) static_cast<void>(direct_->use_direction(ExchangeDirection::both));
            one_way_probed_ = true;
        }
        if (!one_way_) return false;
    }
    TransferDirectionScope scope{direction_};
    direction_ = sending ? ExchangeDirection::send : ExchangeDirection::receive;
    start(stream, sending ? device : nullptr, bytes, tag);
    finish(stream, sending ? nullptr : device);
    return true;
}

std::uint32_t Communicator::send_crc_prefixed(hipStream_t stream, const void* device, std::size_t bytes, const Tag& tag) {
    if (!device || !bytes || bytes > max_bytes_ || !host_routed(bytes))
        throw std::invalid_argument("dist CRC-prefixed send requires a bounded host route");
    TransferDirectionScope scope{direction_};
    direction_ = ExchangeDirection::send;
    start_message(stream, device, bytes, tag, true);
    finish(stream, nullptr);
    // A one-way host transfer never defers its CRC. The progress job has
    // retired and the staging slot is still ours until the next start.
    Trailer sent;
    std::memcpy(&sent, send_host_ + bytes, sizeof(sent));
    return sent.crc32c;
}

void Communicator::start(hipStream_t stream, const void* local, std::size_t bytes, const Tag& tag) {
    start_message(stream, local, bytes, tag, false);
}

void Communicator::start_message(hipStream_t stream, const void* local, std::size_t bytes, const Tag& tag, bool crc_prefix) {
    // stop() records the causal failure before publishing cancellation.
    // Preserve that evidence on the next submission as the other entry points do.
    if (const auto stopped = terminal(); !stopped.empty()) throw std::runtime_error("dist exchange: the communicator stopped earlier: " + stopped);
    if (cancel_.load(std::memory_order_acquire)) throw std::runtime_error("dist exchange: the link was cancelled");
    if (started_ || direct_started_ || staged_ || staged_prepared_ || staged_receive_held_)
        throw std::logic_error("dist exchange: start() while a staged view or exchange is in flight");
    if (trace_pending_) flush_trace();
    if (hinted_ && (!direct_ || !bytes || !route(bytes).direct)) hinted_ = false;
    if (direct_ && bytes > 0U && route(bytes).direct) {
        // Device to device. The kernel checks each operation's framing (epoch, sequence, size, slot); the identity
        // of the collective (plan, request, tag, layer) and a checksum of the payload travel in-band and are checked
        // by the receiver's GPU. Above capacity, start() can launch the first chunk and finish() drains the rest.
        if (!local && direction_ != ExchangeDirection::receive) throw std::invalid_argument("dist exchange size or buffers");
        const Route& r = route(bytes);
        stats_.last_entry = std::chrono::steady_clock::now();
        tag_ = tag;
        // A mixed route: the head goes over the host path (its own trailer, sequence and CRC), at the same time.
        const std::size_t host = r.host_percent ? std::min(max_bytes_, bytes / 100U * r.host_percent + bytes % 100U * r.host_percent / 100U) & ~std::size_t{63} : 0U;
        direct_offset_ = host;
        direct_bytes_ = bytes - host;
        direct_local_ = local ? static_cast<const std::byte*>(local) + host : nullptr;
        mix_rings_ = r.rings;
        const auto capacity = direct_->capacity();
        const auto chunk = capacity & ~std::size_t{63};
        if (direct_bytes_ > capacity && !chunk) throw std::runtime_error("dist direct capacity below chunk alignment");
        if (host) start_host(stream, local, host);
        if (direct_bytes_ <= capacity) {
            direct_->use_rings(r.rings);
            if (hinted_) {
                const auto next = next_hint_ > capacity ? chunk : next_hint_;
                direct_hint(next, next ? route(next).rings : r.rings);
                hinted_ = false;
            } else {
                direct_hint(direct_bytes_, r.rings);
            }
            direct_->start(stream, direct_local_, direct_bytes_, ExchangeIdentity{group_.plan, tag.request, tag.kind, tag.layer});
        } else if (direct_chunk_overlap_) {
            start_direct_chunk(stream, 0, chunk);
        }
        direct_started_ = true;
        return;
    }
    if (bytes == 0U || bytes > max_bytes_ || (!local && direction_ != ExchangeDirection::receive))
        throw std::invalid_argument("dist exchange size or buffers");
    tag_ = tag;
    // The chunked pipeline is symmetric: a one-way transfer() takes the plain host path.
    if (direction_ == ExchangeDirection::both && pipeline_ && bytes > pipeline_->chunk && bytes <= pipeline_->capacity)
        start_pipeline(stream, local, bytes);
    else start_host(stream, local, bytes, crc_prefix);
}

bool Communicator::start_async(hipStream_t stream, const void* local, void* remote, std::size_t bytes, const Tag& tag,
                               hipEvent_t destination_last_use, hipEvent_t source_free) {
    if (!async_start_ || !pipeline_ || bytes <= pipeline_->chunk || bytes > pipeline_->capacity || (direct_ && route(bytes).direct)) {
        start(stream, local, bytes, tag);
        return false;
    }
    if (const auto stopped = terminal(); !stopped.empty()) throw std::runtime_error("dist exchange: the communicator stopped earlier: " + stopped);
    if (started_ || direct_started_ || staged_ || staged_prepared_ || staged_receive_held_)
        throw std::logic_error("dist exchange: start() while a staged view or exchange is in flight");
    if (!bytes || bytes > max_bytes_ || !local || !remote || !destination_last_use || !source_free)
        throw std::invalid_argument("dist async exchange size, buffers or events");
    if (trace_pending_) flush_trace();
    tag_ = tag;
    start_pipeline(stream, local, bytes, remote, destination_last_use, source_free);
    return true;
}

void Communicator::start_pipeline(hipStream_t stream, const void* local, std::size_t bytes, void* remote,
                                  hipEvent_t destination_last_use, hipEvent_t source_free) {
    latency::context().sequence = sequence_;
    latency::mark("pipeline_entry", bytes);
    auto& p = *pipeline_;
    const auto entry = std::chrono::steady_clock::now();
    stats_.last_entry = entry;
    current_ = History{sequence_, bytes, tag_.kind, tag_.layer, tag_.request, 0, 0, 'P'};
    set_phase(Phase::reuse_wait);
    const bool defer_reuse = remote && receive_pending_;
    p.reuse_wait = 0;
    if (receive_pending_ && !remote) {
        const auto reuse_begin = std::chrono::steady_clock::now();
        const auto deadline = entry + wait_timeout_;
        for (;;) {
            const auto e = hipEventQuery(receive_done_);
            if (e == hipSuccess) break;
            if (e != hipErrorNotReady) check(e, "pipeline previous receive");
            if (std::chrono::steady_clock::now() >= deadline) stop("pipeline receive-buffer reuse timeout");
            cpu_relax();
        }
        const auto reuse_end = std::chrono::steady_clock::now();
        p.reuse_wait = std::chrono::duration<double>(reuse_end - reuse_begin).count();
        slot_wait_.observe(tag_.kind, reuse_begin, reuse_end);
    }
    receive_pending_ = false;
    p.async = remote != nullptr;
    p.destination.store(nullptr, std::memory_order_relaxed);
    if (p.async) {
        // Queue the actual last-use dependency before publishing the destination.
        // RX remains ordered after the preceding message's H2D on the same stream.
        check(hipStreamWaitEvent(p.rx, destination_last_use, 0), "pipeline destination lifetime");
        p.destination.store(remote, std::memory_order_release);
    }
    p.stage = p.wire = p.check_seconds = 0;
    p.failure = nullptr;
    p.failed.store(false, std::memory_order_relaxed);
    p.prepared.store(0, std::memory_order_relaxed); p.received.store(0, std::memory_order_relaxed);
    bytes_ = bytes;
    started_at_ = entry;
    if (!send_ready_) check(hipEventCreateWithFlags(&send_ready_, hipEventDisableTiming), "pipeline send event");
    if (!receive_done_) check(hipEventCreateWithFlags(&receive_done_, hipEventDisableTiming), "pipeline receive event");
    check(hipEventRecord(p.producer, stream), "pipeline producer");
    check(hipStreamWaitEvent(p.tx, p.producer, 0), "pipeline producer dependency");
    for (std::size_t at = 0, k = 0; at < bytes; at += p.chunk, ++k) {
        const auto n = std::min(p.chunk, bytes - at);
        const auto slot = at + k * sizeof(Trailer);
        check(hipMemcpyAsync(p.send + slot, static_cast<const std::byte*>(local) + at, n, hipMemcpyDeviceToHost, p.tx), "pipeline D2H");
        check(hipEventRecord(p.ready[k], p.tx), "pipeline chunk ready");
    }
    check(hipEventRecord(send_ready_, p.tx), "pipeline all D2H");
    // Ordinary start preserves its source lifetime contract on the caller stream.
    // Async callers instead fence the next overwrite with their source_free event.
    if (p.async) check(hipEventRecord(source_free, p.tx), "pipeline source free");
    else check(hipStreamWaitEvent(stream, send_ready_, 0), "pipeline source lifetime");
    started_ = pipeline_started_ = true;
    set_phase(Phase::producer);
    const auto prepare = [this](std::size_t at, std::size_t k) {
        auto& q = *pipeline_;
        if (q.failed.load(std::memory_order_acquire)) throw std::runtime_error("dist pipeline: a stage failed");
        const auto n = std::min(q.chunk, bytes_ - at), slot = at + k * sizeof(Trailer);
        const auto deadline = started_at_ + wait_timeout_;
        latency::mark("chunk_d2h_wait", at);
        const auto t = std::chrono::steady_clock::now();
        for (unsigned spin = 0;; ++spin) {
            const auto e = hipEventQuery(q.ready[k]);
            if (e == hipSuccess) break;
            if (e != hipErrorNotReady) check(e, "pipeline event");
            if ((spin & 1023U) == 0U && (q.failed.load(std::memory_order_acquire) || cancel_.load(std::memory_order_acquire) || std::chrono::steady_clock::now() >= deadline))
                throw std::runtime_error("dist pipeline producer timeout");
            cpu_relax();
        }
        latency::mark("chunk_crc_tx_begin", at);
        Trailer sent;
        sent.epoch = group_.epoch; sent.plan = group_.plan; sent.sequence = sequence_; sent.request = tag_.request;
        sent.bytes = n; sent.rank = group_.rank; sent.tag = tag_.kind; sent.layer = tag_.layer;
        sent.reserved[0] = pipeline_chunk_record; sent.reserved[1] = at; sent.reserved[2] = bytes_; sent.reserved[3] = q.chunk;
        // Single CRC: the links compute the CRC-32C of these bytes once, while they move (no pass here).
        if (q.single_crc) sent.flags = trailer_link_digest;
        else sent.crc32c = crc32c({q.send + slot, n});
        std::memcpy(q.send + slot + n, &sent, sizeof(sent));
        q.stage += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        latency::mark("chunk_crc_tx_end", at);
    };
    const auto receive = [this](std::size_t at, std::size_t k, void*& destination) {
        auto& q = *pipeline_;
        const auto n = std::min(q.chunk, bytes_ - at), slot = at + k * sizeof(Trailer);
        latency::mark("chunk_crc_rx_begin", at);
        const auto t = std::chrono::steady_clock::now();
        Trailer peer, sent;
        std::memcpy(&sent, q.send + slot + n, sizeof(sent));
        std::memcpy(&peer, q.receive + slot + n, sizeof(peer));
        if (peer.magic != trailer_magic || peer.epoch != sent.epoch || peer.plan != sent.plan || peer.sequence != sent.sequence ||
            peer.request != sent.request || peer.bytes != n || peer.rank != group_.peer_rank() || peer.tag != sent.tag || peer.layer != sent.layer ||
            !std::equal(std::begin(peer.reserved), std::end(peer.reserved), std::begin(sent.reserved)))
            throw std::runtime_error("dist pipeline: peer chunk identity/offset/geometry mismatch");
        if (q.single_crc != ((peer.flags & trailer_link_digest) != 0U)) throw std::runtime_error(std::string("dist pipeline: ") + single_crc_mismatch);
        // Single CRC: every piece of this chunk was checked in place by its link before the exchange returned (CRC-32C
        // and sequence); the whole collective is compared once more at its seal.
        if (!q.single_crc && peer.crc32c != crc32c({q.receive + slot, n})) throw std::runtime_error("dist pipeline: payload CRC mismatch");
        q.check_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        latency::mark("chunk_validated", at);
        if (!destination) {
            const auto deadline = started_at_ + wait_timeout_;
            for (unsigned spin = 0; !(destination = q.destination.load(std::memory_order_acquire)); ++spin) {
                if ((spin & 1023U) == 0U && (q.failed.load(std::memory_order_acquire) || cancel_.load(std::memory_order_acquire) || std::chrono::steady_clock::now() >= deadline))
                    throw std::runtime_error("dist pipeline: finish did not provide a destination before timeout");
                cpu_relax();
            }
            if (!q.async) check(hipStreamWaitEvent(q.rx, q.consumer, 0), "pipeline destination lifetime");
        }
        check(hipMemcpyAsync(static_cast<std::byte*>(destination) + at, q.receive + slot, n, hipMemcpyHostToDevice, q.rx), "pipeline H2D");
        latency::mark("chunk_h2d_enqueued", at);
    };
    const auto guarded = [this](auto job) {
        return [this, job] {
            latency::context().sequence = sequence_;
            try { job(); }
            catch (...) {
                pipeline_->fail(std::current_exception());
                transport_->abort("dist pipeline: a stage failed");
                throw;
            }
        };
    };
    if (p.crc_send) {
        p.crc_send->post(guarded([this, prepare] {
            auto& q = *pipeline_;
            for (std::size_t at = 0, k = 0; at < bytes_; at += q.chunk, ++k) {
                if (q.failed.load(std::memory_order_acquire)) throw std::runtime_error("dist pipeline: a stage failed");
                prepare(at, k);
                q.publish(q.prepared, k + 1U);
            }
        }));
        p.crc_receive->post(guarded([this, receive] {
            auto& q = *pipeline_;
            void* destination = nullptr;
            for (std::size_t at = 0, k = 0; at < bytes_; at += q.chunk, ++k) {
                q.wait_count(q.received, k + 1U);
                receive(at, k, destination);
            }
            check(hipEventRecord(receive_done_, q.rx), "pipeline receive complete");
        }));
    }
    progress_->worker.post(guarded([this, prepare, receive, defer_reuse] {
        auto& q = *pipeline_;
        // finish joined the previous workers, but its H2D may still read pinned
        // receive staging. Guard reuse here, not on the submitting host thread.
        // This query precedes this job's new record of receive_done_.
        if (defer_reuse) {
            const auto reuse_begin = std::chrono::steady_clock::now();
            const auto deadline = started_at_ + wait_timeout_;
            for (unsigned spin = 0;; ++spin) {
                const auto e = hipEventQuery(receive_done_);
                if (e == hipSuccess) break;
                if (e != hipErrorNotReady) check(e, "pipeline previous receive");
                if ((spin & 1023U) == 0U && (q.failed.load(std::memory_order_acquire) || cancel_.load(std::memory_order_acquire) ||
                                           std::chrono::steady_clock::now() >= deadline))
                    throw std::runtime_error("pipeline receive-buffer reuse timeout");
                cpu_relax();
            }
            const auto reuse_end = std::chrono::steady_clock::now();
            q.reuse_wait += std::chrono::duration<double>(reuse_end - reuse_begin).count();
            worker_slot_wait_.observe(tag_.kind, reuse_begin, reuse_end);
        }
        void* destination = nullptr;
        std::uint32_t sent_crc = 0, received_crc = 0;  // single CRC: CRC-32C of every chunk message so far, in order
        std::uint64_t chunks = 0;
        for (std::size_t at = 0, k = 0; at < bytes_; at += q.chunk, ++k) {
            const auto n = std::min(q.chunk, bytes_ - at), slot = at + k * sizeof(Trailer);
            if (q.crc_send) q.wait_count(q.prepared, k + 1U);
            else prepare(at, k);
            latency::mark("chunk_transport_begin", at);
            set_phase(Phase::transfer);
            const auto t = std::chrono::steady_clock::now();
            const std::span<const std::byte> out{q.send + slot, n + sizeof(Trailer)};
            const std::span<std::byte> in{q.receive + slot, n + sizeof(Trailer)};
            link::ExchangeDigests digests;
            peer_wait_.measure(tag_.kind, [&] {
                if (q.pipelined) q.links->exchange_pipelined(out, in, at + q.chunk >= bytes_, q.single_crc ? &digests : nullptr);
                else if (q.single_crc) q.links->exchange_verified(out, in, 0, &digests, false);
                else transport_->exchange(out, in);
            });
            q.wire += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
            latency::mark("chunk_transport_end", at);
            if (k == 0U && q.links) {
                // Both ranks must run the same contract. The first chunk says which the peer runs (its trailer was
                // verified by the links); a mismatch stops both ranks here, by name, on the exchange thread: the
                // single-CRC rank would otherwise wait in a seal exchange the other rank never starts.
                Trailer first;
                std::memcpy(&first, q.receive + slot + n, sizeof(first));
                if (first.magic == trailer_magic && q.single_crc != ((first.flags & trailer_link_digest) != 0U))
                    throw std::runtime_error(std::string("dist pipeline: ") + single_crc_mismatch);
            }
            if (q.single_crc) {
                // A link without a complete digest (it cannot happen on a healthy stream) costs the pass it saved:
                // the seal always compares exact CRC-32Cs.
                if (!digests.verified) digests = {crc32c(out), crc32c(in), true};
                const auto shift = link::crc_shift(out.size());
                sent_crc = k == 0U ? digests.tx_crc32c : link::crc_append(sent_crc, digests.tx_crc32c, shift);
                received_crc = k == 0U ? digests.rx_crc32c : link::crc_append(received_crc, digests.rx_crc32c, shift);
                ++chunks;
            }
            if (q.crc_receive) {
                q.publish(q.received, k + 1U);
            } else receive(at, k, destination);
        }
        if (!q.crc_receive) check(hipEventRecord(receive_done_, q.rx), "pipeline receive complete");
        if (q.single_crc) {
            // The seal: one trailer each way. Its CRC is the CRC-32C of everything this rank sent in the collective
            // (every chunk's payload and trailer, in order), as the links computed it over the send slab; the peer
            // compares it with the CRC-32C of what its links accepted into its receive slab, and this rank does the
            // same with the peer's. End to end over the whole collective, with no byte read twice.
            const auto t = std::chrono::steady_clock::now();
            Trailer seal, peer;
            seal.epoch = group_.epoch; seal.plan = group_.plan; seal.sequence = sequence_; seal.request = tag_.request;
            seal.bytes = bytes_; seal.rank = group_.rank; seal.tag = tag_.kind; seal.layer = tag_.layer;
            seal.flags = trailer_link_digest; seal.crc32c = sent_crc;
            seal.reserved[0] = pipeline_seal_record; seal.reserved[1] = chunks; seal.reserved[2] = bytes_; seal.reserved[3] = q.chunk;
            // Resendable whatever STRIX_DIST_USB4_SMALL_RESEND says: with pipelined chunks the seal follows chunks that
            // are not acknowledged yet, and a lost frame in one of them is repaired by sending it and the seal again.
            q.links->exchange_verified(std::as_bytes(std::span(&seal, 1)), std::as_writable_bytes(std::span(&peer, 1)), 0, nullptr, true);
            if (peer.magic != trailer_magic || peer.epoch != seal.epoch || peer.plan != seal.plan || peer.sequence != seal.sequence ||
                peer.request != seal.request || peer.bytes != seal.bytes || peer.rank != group_.peer_rank() || peer.tag != seal.tag ||
                peer.layer != seal.layer || peer.flags != seal.flags ||
                !std::equal(std::begin(peer.reserved), std::end(peer.reserved), std::begin(seal.reserved)))
                throw std::runtime_error("dist pipeline: peer seal identity/geometry mismatch");
            if (peer.crc32c != received_crc) throw std::runtime_error("dist pipeline: payload CRC mismatch (collective seal)");
            q.check_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
            latency::mark("pipeline_sealed");
        }
        // The send slab is this rank's again (the next collective stages into it) once the peer acknowledged every chunk.
        if (q.pipelined) {
            const auto t = std::chrono::steady_clock::now();
            q.links->settle_pipelined();
            q.wire += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
            latency::mark("pipeline_settled");
        }
    }));
    returned_at_ = std::chrono::steady_clock::now();
}

void Communicator::finish_pipeline(hipStream_t stream, void* remote) {
    latency::mark("pipeline_finish_begin");
    const auto entry = std::chrono::steady_clock::now();
    auto& p = *pipeline_;
    if (!p.async) {
        check(hipEventRecord(p.consumer, stream), "pipeline consumer ready");
        p.destination.store(remote, std::memory_order_release);
    } else if (remote != p.destination.load(std::memory_order_acquire)) {
        throw std::logic_error("dist pipeline: finish destination differs from start");
    }
    const auto deadline = entry + 2 * wait_timeout_ + std::chrono::seconds(5);
    std::exception_ptr error;
    const auto join = [&](Worker& worker) {
        try {
            if (!worker.wait_until(deadline)) {
                p.fail(std::make_exception_ptr(std::runtime_error("pipeline progress timeout")));
                transport_->abort("pipeline progress timeout");
                stop("pipeline progress timeout");
            }
        } catch (...) { if (!error) error = std::current_exception(); }
    };
    join(progress_->worker);
    if (p.crc_send) { join(*p.crc_send); join(*p.crc_receive); }
    { std::lock_guard lock(p.failure_mutex); if (p.failure) error = p.failure; }
    if (error) {
        try { std::rethrow_exception(error); }
        catch (const std::exception& e) { stop(e.what()); }
    }
    check(hipStreamWaitEvent(stream, receive_done_, 0), "pipeline consumer dependency");
    receive_pending_ = true;
    started_ = pipeline_started_ = false;
    set_phase(Phase::idle);
    history_[history_next_++ % history_.size()] = current_;
    ++sequence_;
    ++stats_.exchanges;
    stats_.bytes_sent += bytes_;
    const auto end = std::chrono::steady_clock::now();
    stats_.pipeline_reuse_wait += p.reuse_wait; // worker joined above: no concurrent stats access
    stats_.stage += p.stage;
    stats_.wire += p.wire;
    stats_.check += p.check_seconds;
    stats_.overlap += std::chrono::duration<double>(entry - returned_at_).count();
    stats_.finish_wait += std::chrono::duration<double>(end - entry).count();
    stats_.seconds += std::chrono::duration<double>(end - started_at_).count();
    latency::mark("pipeline_finish_end");
}

void Communicator::wait_receive_reuse(std::chrono::steady_clock::time_point deadline) {
    for (hipError_t ready; (ready = hipEventQuery(receive_done_)) != hipSuccess;) {
        if (ready != hipErrorNotReady) check(ready, "previous receive copy");
        if (std::chrono::steady_clock::now() >= deadline)
            stop("the previous exchange's copy out of the receive buffer did not complete within " +
                 std::to_string(wait_timeout_.count()) + " ms", pair::FailureReason::deadline);
        cpu_relax();
    }
    receive_pending_ = false;
}

void Communicator::start_host(hipStream_t stream, const void* local, std::size_t bytes, bool crc_prefix) {
    if (cancel_.load(std::memory_order_acquire)) throw std::runtime_error("dist exchange: the link was cancelled");
    drain_tail();
    // Views (ready: staged_started_, fused: staged_) hand the receive buffer itself to the consumer, so their CRCs are
    // deferred: the TX CRC runs while the bytes are on the wire and travels in the next trailer, the RX CRC runs after
    // delivery. Inline, both sat on the exchange's critical path (DS41 8K pair, rank 0 per run: 185 ms of 7.1 s, e.g.
    // 3.5 ms before and 2.3 ms after each 84 MB MoE half sum). Both ranks take the same path (the same message).
    deferring_ = crc_defer_ && (staged_started_ || staged_) && !check_on_caller();
    latency::context().sequence = sequence_;
    latency::mark("host_entry", bytes);
    const auto entry = std::chrono::steady_clock::now();
    stats_.last_entry = entry;
    // The collective is recorded before any wait (dumped if a wait expires).
    current_ = History{sequence_, bytes, tag_.kind, tag_.layer, tag_.request, 0, 0, 'H'};
    set_phase(Phase::reuse_wait);
    // The receive buffer is reused only after the CPU has seen the previous copy out of it complete.
    if (!staged_started_ && direction_ != ExchangeDirection::send && receive_pending_) {
        const auto reuse_begin = std::chrono::steady_clock::now();
        wait_receive_reuse(entry + wait_timeout_);
        const auto reuse_end = std::chrono::steady_clock::now();
        stats_.host_reuse_wait += std::chrono::duration<double>(reuse_end - reuse_begin).count();
        slot_wait_.observe(tag_.kind, reuse_begin, reuse_end);
    }
    // The copy is ordered after the producer of `local` on the stream; the progress thread waits for it on
    // the CPU before computing the CRC and sending.
    if (trace_) {
        t_entry_ = wall_ns();
        if (!pre_copy_) check(hipEventCreate(&pre_copy_), "trace event");
        check(hipEventRecord(pre_copy_, stream), "trace event");
    }
    if (!staged_started_ && direction_ != ExchangeDirection::receive) {
        latency::mark("d2h_enqueue_begin");
        if (local) {
            if (d2h_kernel_bytes_ && bytes <= d2h_kernel_bytes_)
                enqueue_host_d2h_copy(send_device_alias_, local, bytes, stream);
            else
                check(hipMemcpyAsync(send_host_, local, bytes, hipMemcpyDeviceToHost, stream), "device to host");
        }
        latency::mark("d2h_copy_submitted");
        // The seam's CPU CRC needs the same system publication as the
        // original pipe slot, including with coarse-grained host staging.
        auto& ready = crc_prefix ? crc_prefix_ready_ : send_ready_;
        if (!ready) check(hipEventCreateWithFlags(&ready, crc_prefix ?
            hipEventDisableTiming | hipEventReleaseToSystem : hipEventDisableTiming), "send event");
        check(hipEventRecord(ready, stream), "send event");
        latency::mark("d2h_enqueued");
    }
    bytes_ = bytes;
    started_ = true;
    started_at_ = entry;
    set_phase(Phase::producer);
    // A one-way transfer() (host route or the head of a mixed one): the sender only sends, the receiver only receives.
    progress_->worker.post([this, direction = direction_, crc_prefix] {
        const bool sends = direction != ExchangeDirection::receive;
        const bool receives = direction != ExchangeDirection::send;
        // Spin on the copy's event: a blocking synchronize may sleep and add its wake-up to every exchange. Bounded:
        // a producer that never completes stops the communicator (and wakes the peer) instead of hanging both ranks.
        const auto deadline = started_at_ + wait_timeout_;
        const auto bounded = [&](hipEvent_t event, const char* what) {
            for (unsigned i = 0;; ++i) {
                const hipError_t ready = hipEventQuery(event);
                if (ready == hipSuccess) return;
                if (ready != hipErrorNotReady) check(ready, what);
                if ((i & 1023U) == 0U && (cancel_.load(std::memory_order_acquire) || std::chrono::steady_clock::now() >= deadline))
                    throw std::runtime_error(std::string("dist exchange: ") + what + " did not complete within " + std::to_string(wait_timeout_.count()) + " ms");
                cpu_relax();
            }
        };
        if (trace_) {
            bounded(pre_copy_, "the producer");
            t_produced_ = wall_ns();
        }
        if (staged_started_) {
            latency::mark("producer_flag_wait_begin");
            wait_staged_flag(producer_flag_, staged_token_, deadline);
            latency::mark("producer_flag_ready");
        } else if (sends) {
            bounded(crc_prefix ? crc_prefix_ready_ : send_ready_, "the producer's device-to-host copy");
            if (crc_prefix) check(hipEventSynchronize(crc_prefix_ready_), "publish the host CRC source");
        }
        latency::mark("d2h_observed");
        std::uint64_t cmd = 0;
        if (sends) std::memcpy(&cmd, send_host_, std::min<std::size_t>(sizeof(cmd), bytes_));
        cmd_out_.store(cmd, std::memory_order_relaxed);
        set_phase(Phase::transfer);
        // Deferred: this message's own CRC is computed while it is on the wire and goes in the next trailer (ready views
        // only, never a one-way transfer).
        const bool defer = deferring_;
        // Every message carries the CRC of this rank's previous deferred one (if any), checked by the peer. A rank that
        // only receives sends no trailer and keeps its carry for its next message.
        Trailer trailer;
        if (sends) trailer = make_trailer(bytes_, tag_, defer ? trailer_crc_deferred : 0U);
        const std::uint64_t sequence = sequence_;
        const std::span<const std::byte> payload(send_host_, bytes_);
        const std::span<const std::byte> received(receive_host_, bytes_);
        struct OnWire {
            std::span<const std::byte> payload;
            std::uint32_t crc;
        } on_wire{payload, 0U};
        if (sends && !defer) {
            latency::mark("crc_tx_begin");
            trailer.crc32c = crc32c(payload);
            latency::mark("crc_tx_end");
        }
        if (trace_) trailer.staged_ns = t_staged_ = wall_ns();
        if (sends) std::memcpy(send_host_ + bytes_, &trailer, sizeof(trailer));
        stats_.last_staged = std::chrono::steady_clock::now();
        latency::mark("transport_begin");
        if (crc_prefix) transport_->send(std::as_bytes(std::span(&trailer.crc32c, 1)));
        if (!receives)
            transport_->send(std::span<const std::byte>(send_host_, bytes_ + sizeof(Trailer)));
        else if (!sends)
            transport_->receive(std::span<std::byte>(receive_host_, bytes_ + sizeof(Trailer)));
        else if (defer)
            transport_->exchange_overlapped(std::span<const std::byte>(send_host_, bytes_ + sizeof(Trailer)),
                                            std::span<std::byte>(receive_host_, bytes_ + sizeof(Trailer)),
                                            [](void* context) {
                                                auto& w = *static_cast<OnWire*>(context);
                                                latency::mark("crc_tx_wire_begin");
                                                w.crc = crc32c(w.payload);
                                                latency::mark("crc_tx_wire_end");
                                            },
                                            &on_wire);
        else {
            const std::span<const std::byte> out(send_host_, bytes_ + sizeof(Trailer));
            const std::span<std::byte> in(receive_host_, bytes_ + sizeof(Trailer));
            // Zero-copy (Transport::register_direct): registered once, collectively, at the first host-path
            // exchange (both ranks reach the same one). The grant is this exchange's own number: the receive buffer
            // is free now (the reuse wait above), and a stale grant never covers a later message, so a resized or
            // freed buffer can never be written by the peer.
            if (!direct_tried_) {
                direct_tried_ = true;
                direct_id_ = transport_->register_direct(
                    std::span<const std::byte>(send_host_, max_bytes_ + sizeof(Trailer)),
                    std::span<std::byte>(receive_host_, max_bytes_ + sizeof(Trailer)));
            }
            if (direct_id_ >= 0) transport_->exchange_direct(out, in, sequence + 1U, sequence + 1U);
            else transport_->exchange(out, in);
        }
        latency::mark("transport_end");
        stats_.last_received = std::chrono::steady_clock::now();
        peer_wait_.observe(tag_.kind, stats_.last_staged, stats_.last_received);
        if (trace_) {
            t_received_ = wall_ns();
            if (!receives) peer_staged_ns_ = t_validated_ = 0;
        }
        std::uint64_t got = 0;
        if (receives) std::memcpy(&got, receive_host_, std::min<std::size_t>(sizeof(got), bytes_));
        cmd_in_.store(got, std::memory_order_relaxed);
        set_phase(Phase::check);
        // The peer's message is checked here, as soon as it is complete: on a mixed route this overlaps the device
        // exchange's part instead of following it in finish(). A mismatch is rethrown by finish().
        // STRIX_DIST_CHECK_ON_CALLER=1: checked by finish() on the caller's thread instead (the earlier placement).
        // A rank that only sent has no message to check; its pending deferred CRC waits for the next one it receives.
        if (receives && !check_on_caller()) {
            latency::mark("crc_rx_begin");
            validate_peer(defer);
            latency::mark("crc_rx_end");
        }
        if (defer) {
            tx_carry_sequence_ = sequence + 1U;
            tx_carry_crc_ = on_wire.crc;
            // finish() returns now; the consumer reads the receive view while its CRC is computed here. The next
            // exchange's job (this worker runs one job at a time) checks it against the peer's next trailer.
            progress_->delivered.store(sequence + 1U, std::memory_order_release);
            latency::mark("crc_rx_deferred_begin");
            rx_pending_crc_ = crc32c(received);
            rx_pending_sequence_ = sequence + 1U;
            latency::mark("crc_rx_deferred_end");
        }
    });
    returned_at_ = std::chrono::steady_clock::now();
}

void Communicator::drain_tail() {
    if (!tail_pending_) return;
    tail_pending_ = false;
    try {
        if (!progress_->worker.wait_until(std::chrono::steady_clock::now() + wait_timeout_))
            stop("the previous exchange's deferred CRC work did not return within " + std::to_string(wait_timeout_.count()) + " ms");
    } catch (const std::exception& e) {
        stop(e.what());
    }
}

void Communicator::finish(hipStream_t stream, void* remote) {
    if (pipeline_started_) {
        if (!remote) throw std::invalid_argument("dist pipeline receive buffer");
        finish_pipeline(stream, remote);
        return;
    }
    if (direct_started_) {
        if (!remote && direction_ != ExchangeDirection::send) throw std::invalid_argument("dist exchange receive buffer");
        direct_started_ = false;
        const auto t0 = std::chrono::steady_clock::now();
        auto* const direct_remote = remote ? static_cast<std::byte*>(remote) + direct_offset_ : nullptr;
        if (direct_bytes_ <= direct_->capacity()) {
            direct_->finish(stream, direct_remote);
        } else {
            // The first chunk can already be running during the caller's independent work.
            const std::size_t chunk = direct_->capacity() & ~std::size_t{63};
            for (std::size_t offset = 0; offset < direct_bytes_; offset += chunk) {
                if (offset != 0 || !direct_chunk_overlap_) start_direct_chunk(stream, offset, chunk);
                direct_->finish(stream, direct_remote ? direct_remote + offset : nullptr);
            }
        }
        if (direction_ != ExchangeDirection::receive) stats_.bytes_sent += direct_bytes_;
        if (direct_offset_) { // mixed: the host part counts the exchange and its time
            stats_.check += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            finish_host(stream, remote);
            return;
        }
        ++stats_.exchanges;
        stats_.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - stats_.last_entry).count();
        stats_.check += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return;
    }
    if (!started_) throw std::logic_error("dist exchange: finish() without start()");
    if (!remote && direction_ != ExchangeDirection::send) throw std::invalid_argument("dist exchange receive buffer");
    finish_host(stream, remote);
}

void Communicator::set_phase(Phase p) {
    phase_.store(static_cast<int>(p), std::memory_order_release);
    phase_since_.store(static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()), std::memory_order_release);
}

std::string Communicator::diagnose() const {
    static const char* const names[] = {"idle", "receive-buffer reuse wait", "producer wait", "transfer", "check"};
    std::ostringstream out;
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    const int ph = phase_.load(std::memory_order_acquire);
    out << "dist state: rank " << group_.rank << ", phase " << names[std::clamp(ph, 0, 4)] << " for "
        << (now - static_cast<long long>(phase_since_.load(std::memory_order_acquire))) / 1000000 << " ms; in flight: "
        << current_.path << " seq " << current_.sequence << " " << current_.bytes << " B tag " << current_.tag << " layer " << current_.layer
        << " request " << current_.request << " command out 0x" << std::hex << cmd_out_.load() << " in 0x" << cmd_in_.load() << std::dec;
    out << "; last collectives (oldest first):";
    const std::size_t n = std::min<std::size_t>(history_next_, history_.size());
    for (std::size_t i = history_next_ - n; i < history_next_; ++i) {
        const auto& h = history_[i % history_.size()];
        out << " [" << h.path << " " << h.sequence << " " << h.bytes << "B t" << h.tag << " l" << h.layer << " r" << h.request << " c0x" << std::hex
            << h.cmd_out << "/0x" << h.cmd_in << std::dec << "]";
    }
    if (const auto s = transport_->state(); !s.empty()) out << "; streams: " << s;
    return out.str();
}

void Communicator::stop(const std::string& why, pair::FailureReason reason) {
    const std::string tuple = " [exchange " + std::to_string(current_.sequence) + ": " + std::to_string(current_.bytes) + " B, tag " +
                              std::to_string(current_.tag) + ", layer " + std::to_string(current_.layer) + ", request " +
                              std::to_string(current_.request) + "]";
    const std::string state = diagnose();
    bool first = false;
    {
        const std::lock_guard<std::mutex> terminal_lock(terminal_mutex_);
        if (terminal_.empty()) { terminal_ = why + tuple; first = true; }
    }
    if (first) {
        cancel_.store(true, std::memory_order_release);
        if (pipeline_started_) pipeline_->fail();
        std::fprintf(stderr, "%s\n%s\n", (why + tuple).c_str(), state.c_str());
        std::fflush(stderr);
        transport_->abort_pair({group_.link_rank(), reason}, why + tuple);
    }
    throw std::runtime_error(why + tuple);
}

bool Communicator::check_on_caller() {
    static const bool on = strix::envcfg::flag("STRIX_DIST_CHECK_ON_CALLER", false);
    return on;
}

void Communicator::validate_peer(bool deferred) {
    Trailer peer;
    std::memcpy(&peer, receive_host_ + bytes_, sizeof(peer));
    check_peer_trailer(peer, bytes_, tag_, deferred);
    if (!deferred && peer.crc32c != crc32c(std::span<const std::byte>(receive_host_, bytes_)))
        throw std::runtime_error("dist exchange: payload CRC mismatch");
    peer_staged_ns_ = peer.staged_ns;
    if (trace_) t_validated_ = wall_ns();
}

Trailer Communicator::make_trailer(std::size_t bytes, const Tag& tag, std::uint32_t flags) {
    Trailer trailer;
    trailer.epoch = group_.epoch; trailer.plan = group_.plan; trailer.sequence = sequence_; trailer.request = tag.request;
    trailer.bytes = bytes; trailer.rank = group_.rank; trailer.tag = tag.kind; trailer.layer = tag.layer;
    trailer.carried_sequence = tx_carry_sequence_;
    trailer.carried_crc32c = tx_carry_crc_;
    tx_carry_sequence_ = 0;
    trailer.flags = flags;
    return trailer;
}

void Communicator::check_peer_trailer(const Trailer& peer, std::size_t bytes, const Tag& tag, bool deferred) {
    if (peer.magic != trailer_magic || peer.epoch != group_.epoch || peer.plan != group_.plan || peer.sequence != sequence_ ||
        peer.request != tag.request || peer.bytes != bytes || peer.rank != group_.peer_rank() || peer.tag != tag.kind ||
        peer.layer != tag.layer)
        throw std::runtime_error("dist exchange: the peer's trailer does not match this collective");
    // The previous deferred message's CRC (computed here after it was delivered) against the one the peer carries now.
    if (peer.carried_sequence != rx_pending_sequence_) {
        // A host-control message (exchange_host) carries like any other since the shared trailer: a mismatch there is a
        // disagreement on the order of collectives, not on STRIX_DIST_CRC_DEFER.
        const char* const why = (peer.flags & trailer_host_control) != 0U
            ? "the peer's exchange_host() message; the ranks disagree on the order of collectives"
            : "STRIX_DIST_CRC_DEFER must match on both ranks, and both ranks need a build whose exchange_host() carries";
        throw std::runtime_error("dist exchange: deferred CRC carry mismatch (peer carries " + std::to_string(peer.carried_sequence) +
                                 ", expected " + std::to_string(rx_pending_sequence_) + "; " + why + ")");
    }
    if (rx_pending_sequence_ && peer.carried_crc32c != rx_pending_crc_)
        throw std::runtime_error("dist exchange: payload CRC mismatch (deferred, exchange " + std::to_string(rx_pending_sequence_ - 1U) + ")");
    rx_pending_sequence_ = 0;
    if (((peer.flags & trailer_crc_deferred) != 0U) != deferred)
        throw std::runtime_error("dist exchange: the peer's CRC deferral differs from this rank's (STRIX_DIST_CRC_DEFER must match)");
}

void Communicator::finish_host(hipStream_t stream, void* remote) {
    latency::mark("finish_wait_begin");
    const auto entry = std::chrono::steady_clock::now();
    started_ = false;
    try {
        // The job bounds its own waits (producer: wait_timeout_, each stream: the transport's no-progress timeout);
        // this bound is the last resort if it does not return.
        const auto bound = entry + 2 * wait_timeout_ + std::chrono::seconds(5);
        if (deferring_) {
            // Until the job delivers this message (it then computes the deferred CRCs) or ends (a failure: rethrown).
            const auto delivered = [&] { return progress_->delivered.load(std::memory_order_acquire) == sequence_ + 1U; };
            const auto finished = [&] { return delivered() || progress_->worker.idle(); };
            if (!dist::wait_until(bound, finished, [] { return false; }, [] { cpu_relax(); }))
                stop("the exchange's progress job did not deliver within " + std::to_string((2 * wait_timeout_ + std::chrono::seconds(5)).count()) + " ms");
            if (!delivered()) {
                progress_->worker.rethrow_completed_error();
                throw std::logic_error("dist exchange: deferred job ended without delivering");
            }
            tail_pending_ = true;
            latency::mark("delivered");
        } else if (!progress_->worker.wait_until(bound)) {
            stop("the exchange's progress job did not return within " + std::to_string((2 * wait_timeout_ + std::chrono::seconds(5)).count()) + " ms");
        }
    } catch (const std::exception& e) {
        // Which collective was in flight: a stall shows the same one on both ranks, ranks that disagree on the
        // sequence of exchanges show different ones. The communicator stops and closes the channel (the peer wakes).
        stop(e.what());
    }
    set_phase(Phase::idle);
    latency::mark("finish_wait_end");
    const auto received = std::chrono::steady_clock::now();
    if (check_on_caller() && direction_ != ExchangeDirection::send) validate_peer();
    const auto bytes = bytes_; // the peer's message was checked (trailer and CRC)
    if (!staged_started_ && remote && direction_ != ExchangeDirection::send) {
        latency::mark("h2d_enqueue_begin");
        check(hipMemcpyAsync(remote, receive_host_, bytes, hipMemcpyHostToDevice, stream), "host to device");
        if (!receive_done_) check(hipEventCreateWithFlags(&receive_done_, hipEventDisableTiming), "receive event");
        check(hipEventRecord(receive_done_, stream), "receive event");
        latency::mark("h2d_enqueued");
    }
    latency::mark("h2d_enqueued");
    if (trace_) {
        if (!h2d_done_) check(hipEventCreate(&h2d_done_), "trace event");
        check(hipEventRecord(h2d_done_, stream), "trace event");
    }
    if (!staged_started_ && remote && direction_ != ExchangeDirection::send) receive_pending_ = true;
    current_.cmd_out = cmd_out_.load(std::memory_order_relaxed);
    current_.cmd_in = cmd_in_.load(std::memory_order_relaxed);
    history_[history_next_++ % history_.size()] = current_;
    ++sequence_;
    ++stats_.exchanges;
    if (direction_ != ExchangeDirection::receive) stats_.bytes_sent += bytes;
    const auto end = std::chrono::steady_clock::now();
    stats_.stage += std::chrono::duration<double>(stats_.last_staged - started_at_).count();
    stats_.wire += std::chrono::duration<double>(stats_.last_received - stats_.last_staged).count();
    stats_.check += std::chrono::duration<double>(end - received).count();
    stats_.overlap += std::chrono::duration<double>(entry - returned_at_).count();
    stats_.finish_wait += std::chrono::duration<double>(received - entry).count();
    stats_.seconds += std::chrono::duration<double>(end - started_at_).count();
    if (trace_) {
        // Written when the next exchange starts: the H2D copy's end is read from the GPU timeline then.
        pending_ = PendingTrace{sequence_ - 1U, bytes, tag_.kind, tag_.layer, t_entry_, t_produced_, t_staged_, peer_staged_ns_, t_received_, t_validated_};
        trace_pending_ = true;
    }
}

void Communicator::flush_trace() {
    trace_pending_ = false;
    float ms = 0.0F;
    std::uint64_t consumer = 0;
    if (hipEventSynchronize(h2d_done_) == hipSuccess && hipEventElapsedTime(&ms, pre_copy_, h2d_done_) == hipSuccess && pending_.produced)
        consumer = pending_.produced + static_cast<std::uint64_t>(static_cast<double>(ms) * 1e6);
    const auto& t = pending_;
    std::fprintf(trace_, "H %llu %zu %u %u %llu %llu %llu %llu %llu %llu %llu\n", static_cast<unsigned long long>(t.sequence), t.bytes, t.tag,
                 t.layer, static_cast<unsigned long long>(t.entry), static_cast<unsigned long long>(t.produced),
                 static_cast<unsigned long long>(t.staged), static_cast<unsigned long long>(t.peer_staged),
                 static_cast<unsigned long long>(t.received), static_cast<unsigned long long>(t.validated),
                 static_cast<unsigned long long>(consumer));
}

void Communicator::exchange_host(std::span<const std::byte> local, std::span<std::byte> remote, const Tag& tag) {
    if (const auto stopped = terminal(); !stopped.empty()) throw std::runtime_error("dist exchange: the communicator stopped earlier: " + stopped);
    if (started_ || direct_started_) throw std::logic_error("dist exchange: exchange_host() while an exchange is in flight");
    const std::size_t bytes = local.size();
    if (bytes == 0U || bytes > max_bytes_ || (!remote.empty() && remote.size() != bytes))
        throw std::invalid_argument("dist exchange_host size or buffers");
    const auto entry = std::chrono::steady_clock::now();
    stats_.last_entry = entry;
    // The previous ready-view exchange's job may still compute its deferred CRCs: the carry state is read below only
    // after it returned (its staged buffers are not this call's).
    drain_tail();
    // The receive buffer is reused only after the CPU has seen the previous copy out of it (exchange()'s) complete.
    if (receive_pending_) wait_receive_reuse(entry + wait_timeout_);
    std::memcpy(send_host_, local.data(), bytes);
    // The same trailer as exchange()'s: it carries this rank's pending deferred CRC, and the peer's carry is checked.
    Trailer trailer = make_trailer(bytes, tag, trailer_host_control);
    trailer.crc32c = crc32c(std::span<const std::byte>(send_host_, bytes));
    std::memcpy(send_host_ + bytes, &trailer, sizeof(trailer));
    // A failed control exchange poisons the communicator (later calls throw "stopped earlier") and wakes the peer.
    std::chrono::steady_clock::time_point received{};
    try {
        stats_.last_staged = std::chrono::steady_clock::now();
        transport_->exchange(std::span<const std::byte>(send_host_, bytes + sizeof(Trailer)), std::span<std::byte>(receive_host_, bytes + sizeof(Trailer)));
        received = std::chrono::steady_clock::now();
        stats_.last_received = received;
        Trailer peer;
        std::memcpy(&peer, receive_host_ + bytes, sizeof(peer));
        check_peer_trailer(peer, bytes, tag, false);
        if (peer.crc32c != crc32c(std::span<const std::byte>(receive_host_, bytes)))
            throw std::runtime_error("dist exchange: payload CRC mismatch");
    } catch (const std::exception& e) {
        stop(std::string("control exchange: ") + e.what());
    }
    if (!remote.empty()) std::memcpy(remote.data(), receive_host_, bytes);
    ++sequence_;
    ++stats_.exchanges;
    stats_.bytes_sent += bytes;
    const auto end = std::chrono::steady_clock::now();
    stats_.stage += std::chrono::duration<double>(stats_.last_staged - entry).count();
    stats_.wire += std::chrono::duration<double>(received - stats_.last_staged).count();
    stats_.check += std::chrono::duration<double>(end - received).count();
    stats_.seconds += std::chrono::duration<double>(end - entry).count();
}

} // namespace strix::dist
