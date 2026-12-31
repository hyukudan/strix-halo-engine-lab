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
#include "strix/xport/irq_cpu_avoid.hpp"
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


inline void cpu_relax() noexcept {
#if defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}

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


bool single_crc_wanted() { return strix::envcfg::flag("STRIX_DIST_SINGLE_CRC", true); }
bool host_pipelined_wanted() { return strix::envcfg::flag("STRIX_DIST_HOST_PIPELINED", true); }
constexpr const char* single_crc_mismatch = "the ranks disagree on the single-CRC contract (STRIX_DIST_SINGLE_CRC must match on both ranks)";
} // namespace

namespace {
std::uint64_t wall_ns() {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count());
}
} // namespace

class Communicator::Progress {
public:
    Worker worker;
    xport::WorkerPlacement placement;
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
    Pipeline(std::size_t bytes, std::size_t size, bool overlap_default, Transport* transport,
             xport::WorkerPlacement placement)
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
                if (placement.crc >= 0) crc_send->pin(placement.crc);
                if (placement.receive_crc >= 0) crc_receive->pin(placement.receive_crc);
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
    std::optional<int> progress_cpu;
    if (const char* c = strix::envcfg::text("STRIX_DIST_PROGRESS_CPU"); c && *c) {
        progress_cpu = envcfg::number<int>("STRIX_DIST_PROGRESS_CPU", -1, 0, CPU_SETSIZE - 1);
    }
    if (envcfg::flag("STRIX_DIST_IRQ_AVOID", false))
        progress_->placement = xport::irq_worker_placement(progress_cpu);
    else
        progress_->placement.progress = progress_cpu.value_or(-1);
    if (progress_->placement.progress >= 0) {
        progress_->worker.pin(progress_->placement.progress);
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
        if (chunk && max_bytes_ > chunk) pipeline_ = std::make_unique<Pipeline>(max_bytes_, chunk, transport_has(group_.transport_capabilities, host_crc_overlap_default), transport_.get(), progress_->placement);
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
    if (direct_) sliding_window_ = strix::envcfg::flag("STRIX_DIST_GPU_SLIDING_WINDOW", false);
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
    if (chunk && grow_pipeline) pipeline_ = std::make_unique<Pipeline>(bytes, chunk, overlap_default, transport_.get(), progress_->placement);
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

std::size_t Communicator::predicted_after_chunks(std::size_t chunk) const {
    // A single short message may fit the full capacity, including the
    // bytes above the 64-byte-rounded limit used for non-final chunks.
    // Do not blindly prepost after a >1 MiB exchange without an explicit hint.
    return hinted_ ? (next_hint_ <= direct_->capacity() ? next_hint_ : chunk)
                   : (direct_bytes_ <= kDefaultRouteGpuMidMaxBytes ? chunk : std::size_t{0});
}

bool Communicator::start_direct_window(hipStream_t stream, std::size_t chunk) {
    if (!sliding_window_ || direction_ != ExchangeDirection::both) return false;
    const auto tail = 1U + (direct_bytes_ - 1U) % chunk;
    const auto after = predicted_after_chunks(chunk);
    const auto rings = [&](std::size_t n) { return direct_offset_ ? mix_rings_ : route(n).rings; };
    direct_hint(after, rings(after));
    if (!direct_->start_window(stream, direct_local_, direct_bytes_,
            ExchangeIdentity{group_.plan, tag_.request, tag_.kind, tag_.layer}, rings(chunk), rings(tail))) return false;
    hinted_ = false;
    return true;
}

void Communicator::start_direct_chunk(hipStream_t stream, std::size_t offset, std::size_t chunk) {
    const auto n = std::min(chunk, direct_bytes_ - offset);
    // After the final chunk, predict the first chunk of another message of this size.
    const auto remaining = direct_bytes_ - offset - n;
    const auto after = remaining ? std::min(chunk, remaining) : predicted_after_chunks(chunk);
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
        // by the receiver's GPU. Above capacity, start() can launch a chunk or a window and finish() drains the rest.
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
            } else if (direct_bytes_ <= kDefaultRouteGpuMidMaxBytes) {
                direct_hint(direct_bytes_, r.rings);
            } else {
                // Avoid blind prepost on >1 MiB exchanges without an explicit hint (prevents lazy dummy() miss rounds).
                direct_hint(0U, r.rings);
            }
            direct_->start(stream, direct_local_, direct_bytes_, ExchangeIdentity{group_.plan, tag.request, tag.kind, tag.layer});
        } else if (direct_chunk_overlap_) {
            window_started_ = start_direct_window(stream, chunk);
            if (!window_started_) start_direct_chunk(stream, 0, chunk);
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
        if (window_started_ || direct_bytes_ <= direct_->capacity() ||
            (!direct_chunk_overlap_ && start_direct_window(stream, direct_->capacity() & ~std::size_t{63}))) {
            window_started_ = false;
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
