#include "strix/env_flags.hpp"
#include "dist/worker_affinity.hpp"
#include "xport/stream_retirement.hpp"
#include "strix/device/hip_completion_wait.hpp"
#include "strix/dist/gpu_direct.hpp"
#include "strix/dist/deadline.hpp"
#include "strix/hip_check.hpp"
#include "strix/dist/gpu_direct_copy.hpp"
#include "strix/dist/gpu_direct_parts.hpp"
#include "strix/dist/replay_ring.hpp"
#include "xport/channel.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <vector>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>

#include <pthread.h>
#include <sched.h>

namespace strix::dist {
namespace {

using transport::GpuQueueOperation;
using transport::LinuxGpuQueue;

void check(hipError_t status, const char* what) {
    ::strix::hip_check_prefixed("gpu-direct: ", status, what);
}
inline void relax() noexcept {
#if defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}
// All completion queries used as DMA or consumer witnesses have a system
// release, including timestamps. An ordinary timing event is insufficient.
constexpr unsigned witness_flags = hipEventDisableTiming | hipEventReleaseToSystem;
static_assert(device::hip_event_visibility(witness_flags) == device::CompletionVisibility::query);
static_assert(device::hip_event_visibility(hipEventReleaseToSystem) == device::CompletionVisibility::query);

std::size_t block_wait_bytes() {
    const auto n = envcfg::number<std::size_t>("STRIX_DIST_GPU_BLOCK_WAIT", 65536U);
    return n == 1U ? SIZE_MAX : n;
}
// STRIX_DIST_GPU_SCATTER_FENCE (unset or "release": the default since the two-node device receipt; "seq_cst": the
// earlier default). "release" is the form in which every wave of every block completes its own slot stores with a
// release fence before the block is counted (dist_gpu_direct_copy.hip); the seq_cst scatter fences thread 0's wave of
// each block at system scope.
GpuDirectScatterFence scatter_fence() {
    static const GpuDirectScatterFence form = [] {
        const char* v = strix::envcfg::text("STRIX_DIST_GPU_SCATTER_FENCE");
        const std::string text = v ? v : "";
        if (text.empty() || text == "release") return GpuDirectScatterFence::wave_release;
        if (text == "seq_cst") return GpuDirectScatterFence::block_seq_cst;
        throw std::invalid_argument("STRIX_DIST_GPU_SCATTER_FENCE: release (default) or seq_cst");
    }();
    return form;
}
// Resolve these on the posting thread, before opening queues or launching
// workers. No timing assumption about the scatter or the following RX can
// replace the producer event on a cached TX arena.
struct ProgressPolicy {
    std::size_t block_wait = block_wait_bytes();
    unsigned lead_us = envcfg::number<unsigned>("STRIX_DIST_GPU_RX_LEAD_US", 0);
    unsigned spin_us = envcfg::number<unsigned>("STRIX_DIST_GPU_SPIN_US", 300);
    bool prepost = envcfg::flag("STRIX_DIST_GPU_PREPOST", true);
    bool gap = envcfg::number<unsigned>("STRIX_DIST_GPU_GAP_PREPOST", 0, 0, 1) != 0;
    bool lazy_tx = envcfg::flag("STRIX_DIST_GPU_LAZY_TX", true);
    bool sliding_window = envcfg::flag("STRIX_DIST_GPU_SLIDING_WINDOW", false);
    // STRIX_DIST_GPU_BATCH_STEP (default on; 0 disables): coalesce per-link RETIRE / PREPARE_SLOT / SUBMIT
    // transitions into one SGU_IOC_STEP syscall when the kernel driver advertises SGU_CAP_BATCH_STEP.
    bool batch_step = envcfg::flag("STRIX_DIST_GPU_BATCH_STEP", true);
    GpuDirectScatterFence fence = scatter_fence();

    ProgressPolicy() {
        if (!envcfg::number<unsigned>("STRIX_DIST_GPU_EVENT_WITNESS", 1, 0, 1))
            throw std::invalid_argument("STRIX_DIST_GPU_EVENT_WITNESS=0 is unsafe for cached TX memory");
    }
};

// Experiment (STRIX_DIST_GPU_AWAKE_CPUS=1,4,5): one thread pinned to each listed CPU spins while exchanges are
// active (within 20 ms of the last start), so the cores that service the controller's interrupts stay out of deep
// idle states (wake-up latency up to hundreds of microseconds). Idle otherwise (1 ms sleeps).
class KeepAwake {
public:
    KeepAwake() {
        const auto cpus = worker_cpus("STRIX_DIST_GPU_AWAKE_CPUS", envcfg::text("STRIX_DIST_GPU_AWAKE_CPUS"));
        threads_.reserve(cpus.size());
        for (const int cpu : cpus) {
            threads_.emplace_back([this](std::stop_token stop) {
                while (!stop.stop_requested()) {
                    const auto last = last_.load(std::memory_order_relaxed);
                    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
                    if (now - last < 20'000'000) relax();
                    else std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            });
            pin_worker(threads_.back(), cpu);
        }
    }
    void touch() noexcept { last_.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_relaxed); }

private:
    std::atomic<std::int64_t> last_{0};
    std::vector<std::jthread> threads_;
};

// One ordered worker owns every queue. Eager transfers allow one job at a
// time. A replay job holds a whole epoch and can queue behind its predecessor.
class Progress {
public:
    explicit Progress(unsigned spin_us) : spin_(spin_us), thread_([this] { run(); }) {}
    ~Progress() { stop_and_join(); }
    void stop_and_join() {
        {
            std::lock_guard lock(mutex_);
            stop_.store(true, std::memory_order_release);
        }
        wake_.notify_all();
        if (thread_.joinable()) thread_.join();
    }
    [[nodiscard]] std::uint64_t posted() const noexcept { return posted_.load(std::memory_order_acquire); }
    [[nodiscard]] std::uint64_t done() const noexcept { return finished_.load(std::memory_order_acquire); }
    void post(std::function<void()> job, bool replay = false) {
        if (posted_.load(std::memory_order_relaxed) - done() >= (replay ? kReplayRunAhead : 1U))
            throw std::logic_error("gpu-direct: previous job still running");
        {
            std::lock_guard lock(mutex_);
            if (stop_.load(std::memory_order_relaxed)) throw std::runtime_error("gpu-direct: progress stopped");
            const auto next = posted_.load(std::memory_order_relaxed);
            if (next - done() >= (replay ? kReplayRunAhead : 1U))
                throw std::logic_error("gpu-direct: previous job still running");
            jobs_[next % jobs_.size()] = std::move(job);
            posted_.store(next + 1U, std::memory_order_release);
        }
        wake_.notify_one();
    }
    // On expiry the caller cancels the job. It must join before releasing the buffers.
    bool wait_until(std::chrono::steady_clock::time_point deadline) {
        const auto target = posted_.load(std::memory_order_acquire);
        if (!dist::wait_until(deadline, [&] { return finished_.load(std::memory_order_acquire) >= target; },
                              [] { return false; }, [] { relax(); })) return false;
        std::exception_ptr e;
        {
            std::lock_guard lock(mutex_);
            e = std::exchange(error_, nullptr);
        }
        if (e) std::rethrow_exception(e);
        return true;
    }

private:
    void run() {
        std::uint64_t seen = 0;
        while (true) {
            const auto spin_end = std::chrono::steady_clock::now() + spin_;
            std::function<void()> job;
            while (true) {
                if (posted_.load(std::memory_order_acquire) != seen) {
                    std::lock_guard lock(mutex_);
                    job = std::move(jobs_[seen % jobs_.size()]);
                    break;
                }
                if (stop_.load(std::memory_order_acquire)) {
                    std::lock_guard lock(mutex_);
                    if (posted_.load(std::memory_order_relaxed) == seen) return;
                    job = std::move(jobs_[seen % jobs_.size()]);
                    break;
                }
                if (std::chrono::steady_clock::now() > spin_end) {
                    std::unique_lock lock(mutex_);
                    wake_.wait(lock, [&] {
                        return stop_.load(std::memory_order_relaxed) ||
                               posted_.load(std::memory_order_relaxed) != seen;
                    });
                    if (stop_.load(std::memory_order_relaxed) &&
                        posted_.load(std::memory_order_relaxed) == seen) return;
                    job = std::move(jobs_[seen % jobs_.size()]);
                    break;
                }
                relax();
            }
            ++seen;
            bool has_error = false;
            {
                std::lock_guard lock(mutex_);
                has_error = static_cast<bool>(error_);
            }
            if (!has_error) {
                try {
                    job();
                } catch (...) {
                    std::lock_guard lock(mutex_);
                    if (!error_) error_ = std::current_exception();
                }
            }
            finished_.store(seen, std::memory_order_release);
        }
    }
    std::mutex mutex_;
    std::condition_variable wake_;
    std::array<std::function<void()>, kReplayRunAhead> jobs_;
    std::atomic<std::uint64_t> posted_{0};
    std::atomic<std::uint64_t> finished_{0};
    std::exception_ptr error_;
    std::atomic<bool> stop_{false};
    const std::chrono::microseconds spin_;
    std::thread thread_;
};

// The completion flag: the last published sequence (64 bits: it never wraps into the failure value), or the
// failure value, which is latched (no later publication overwrites it).
constexpr std::uint64_t failed_flag = ~std::uint64_t{0};

// STRIX_DIST_GPU_DEBUG=1: one line per step of every exchange on stderr.
bool debug() {
    static const bool on = strix::envcfg::flag("STRIX_DIST_GPU_DEBUG", false);
    return on;
}
void trace(const char* what, std::uint64_t sequence, std::size_t extra = 0) {
    if (debug()) std::fprintf(stderr, "gpu-direct seq %llu: %s %zu\n", static_cast<unsigned long long>(sequence), what, extra);
}

class GpuDirectExchange final : public GpuDirectLinks, public DeviceCancellation, private DeviceReplay {
public:
    GpuDirectExchange(std::vector<GpuDirectLink> links, GpuDirectOptions options) : options_(options) {
        if (links.empty() || links.size() > 8U) throw std::invalid_argument("gpu-direct: one to eight streams");
        if (!options_.epoch || !options_.pool_identity) throw std::invalid_argument("gpu-direct: the epoch and pool identity must be peer-agreed and nonzero");
        if (options_.timeout.count() <= 0 || options_.timeout > max_wait_ms)
            throw std::invalid_argument("gpu-direct: invalid timeout");
        for (auto& l : links) {
            Link link;
            link.name = l.name;
            link.weight = l.weight;
            link.cable = l.cable;
            replay_coherent_ &= l.arena.replay_coherent;
            link.tx = static_cast<std::byte*>(l.arena.tx);
            link.rx = static_cast<std::byte*>(l.arena.rx);
            link.queue = std::make_unique<LinuxGpuQueue>(std::move(l.io), l.expected);
            auto& quiescent = l.arena.pool.gpu_quiescent;
            if (!quiescent) throw std::invalid_argument("gpu-direct: missing arena retirement check");
            quiescent = [retired = gpu_retired_, exporter = std::move(quiescent)] { return *retired && exporter(); };
            link.queue->import_pool(std::move(l.arena.pool), options_.epoch, options_.pool_identity);
            link.queue->arm();
            links_.push_back(std::move(link));
        }
        depth_ = links_[0].queue->depth();
        capacity_ = links_[0].queue->slot_capacity();
        for (const auto& link : links_)
            if (link.queue->depth() != depth_ || link.queue->slot_capacity() != capacity_)
                throw std::invalid_argument("gpu-direct: every stream needs the same depth and slot geometry");
        terminal_ = links_[0].queue->required_terminal_bytes();
        if (!terminal_) terminal_ = 64U; // application terminal record size; unused by the kernel-header mode
        for (auto& link : links_) {
            link.tx_ops.resize(depth_);
            link.rx_ops.resize(depth_);
        }
        try {
            create_events(witness_flags);
            allocate_records();
        } catch (...) {
            free_records();
            throw;
        }
    }
    void create_events(unsigned flags) {
        std::vector<hipEvent_t> send(depth_), recv(depth_);
        try {
            for (std::uint32_t slot = 0; slot < depth_; ++slot) {
                check(hipEventCreateWithFlags(&send[slot], flags), "producer event");
                check(hipEventCreateWithFlags(&recv[slot], flags), "consumer event");
            }
            send_ready_.swap(send);
            recv_done_.swap(recv);
        } catch (...) {
            destroy_events(send, recv);
            throw;
        }
        destroy_events(send, recv);
    }
    static void destroy_events(const std::vector<hipEvent_t>& send, const std::vector<hipEvent_t>& recv) noexcept {
        for (auto event : send) if (event) (void)hipEventDestroy(event);
        for (auto event : recv) if (event) (void)hipEventDestroy(event);
    }
    void allocate_records() {
        check(hipHostMalloc(reinterpret_cast<void**>(&error_), sizeof(GpuDirectError), hipHostMallocMapped | hipHostMallocCoherent), "error record");
        std::memset(error_, 0, sizeof(GpuDirectError));
        check(hipHostGetDevicePointer(reinterpret_cast<void**>(&error_device_), error_, 0), "error record");
        check(hipHostMalloc(reinterpret_cast<void**>(&produced_), 64, hipHostMallocMapped | hipHostMallocCoherent), "producer record");
        __atomic_store_n(produced_, std::uint64_t{0}, __ATOMIC_RELEASE);
        check(hipHostGetDevicePointer(reinterpret_cast<void**>(&produced_device_), produced_, 0), "producer record");
        check(hipMalloc(reinterpret_cast<void**>(&scratch_), 2 * sizeof(GpuDirectScratch)), "checksum scratch");
        check(hipMemset(scratch_, 0, 2 * sizeof(GpuDirectScratch)), "checksum scratch");
        check(hipStreamSynchronize(nullptr), "checksum scratch initialization");
        if (envcfg::flag("STRIX_DIST_GPU_TIMING", false)) {
            timing_ = true;
            for (auto* e : {&t_scatter0_, &t_scatter1_, &t_wait0_, &t_gather0_, &t_gather1_}) check(hipEventCreateWithFlags(e, hipEventReleaseToSystem), "timing event");
        }
        // Signal memory (fine-grained, written by the CPU, polled by the stream's wait packet).
        check(hipExtMallocWithFlags(reinterpret_cast<void**>(&flag_), 8, hipMallocSignalMemory), "flag");
        __atomic_store_n(flag_, std::uint64_t{0}, __ATOMIC_RELEASE);
        flag_device_ = flag_;
    }
    ~GpuDirectExchange() override {
        // Drain unconditionally: an exchange whose finish() was called may still have its TX in flight.
        const auto deadline = std::chrono::steady_clock::now() + options_.timeout;
        try {
            if (!progress_.wait_until(deadline)) cancel("shutdown deadline for progress worker");
        } catch (...) {}
        progress_.stop_and_join();
        if (cancelled_.load(std::memory_order_acquire)) {
            for (auto& link : links_) (void)link.queue->stop();
        }
        if (!cancelled_.load(std::memory_order_acquire) && trace_ && trace_pending_) { trace_pending_ = false; write_trace(); }
        // TX operations still in flight (lazy TX completion) finish before the arenas go away.
        if (!cancelled_.load(std::memory_order_acquire)) try { drain_tx(std::nullopt, std::chrono::steady_clock::now() + options_.timeout); } catch (...) {}
        // Every stream that copied into or out of the arenas has finished when its events have.
        bool retired = !untracked_;
        const auto complete = [deadline](hipEvent_t event) {
            return xport::retired_by([&] { return hipEventQuery(event); }, deadline);
        };
        for (std::uint32_t s = 0; s < depth_; ++s) {
            if (sent_[s]) retired &= complete(send_ready_[s]);
            if (received_[s]) retired &= complete(recv_done_[s]);
        }
        if (dummy_pending_ && complete(dummy_ready_)) dummy_pending_ = false;
        const bool dummy_retired = !dummy_untracked_ && !dummy_pending_;
        if (!retired) {
            for (auto& link : links_) {
                (void)link.queue->stop();
                (void)link.queue.release();  // keep the imported pool and descriptor alive
            }
            std::fputs("dist: direct exchange storage quarantined after device retirement failed\n", stderr);
            return;
        }
        *gpu_retired_ = true;
        for (auto& link : links_) (void)link.queue->release();
        free_records(dummy_retired);
    }
    void free_records(bool free_dummy = true) noexcept {
        destroy_events(send_ready_, recv_done_);
        if (dummy_ready_) (void)hipEventDestroy(dummy_ready_);
        if (boot_stream_) (void)hipStreamDestroy(boot_stream_);
        if (replay_view_.gate) (void)hipFree(replay_view_.gate);
        if (epoch_host_) (void)hipHostFree(epoch_host_);
        if (flag_) (void)hipFree(flag_);
        if (scratch_) (void)hipFree(scratch_);
        if (error_) (void)hipHostFree(error_);
        if (produced_) (void)hipHostFree(produced_);
        if (free_dummy && dummy_local_) (void)hipFree(dummy_local_);
        if (dummy_remote_) (void)hipFree(dummy_remote_);
        if (timing_) for (auto e : {t_scatter0_, t_scatter1_, t_wait0_, t_gather0_, t_gather1_}) if (e) (void)hipEventDestroy(e);
    }
    [[nodiscard]] std::size_t capacity() const noexcept override { return capacity_ * links_.size() - gpu_direct_header_bytes; }
    [[nodiscard]] std::string name() const override {
        std::string out = "usb4-gpu-direct:";
        for (std::size_t k = 0; k < links_.size(); ++k) out += (k ? "," : "") + links_[k].name;
        return out + " (depth " + std::to_string(depth_) + ", " + std::to_string(capacity_ >> 10U) + " KiB per slot)";
    }
    [[nodiscard]] DeviceExchangeStats stats() const override { std::lock_guard lock(stats_mutex_); return stats_; }

    [[nodiscard]] std::string failure() const override {
        const auto code = __atomic_load_n(&error_->code, __ATOMIC_ACQUIRE);
        if (code) {
            return "exchange " + std::to_string(error_->sequence) + " (tag " + std::to_string(error_->tag) + ", layer " + std::to_string(error_->layer) +
                   ") was refused by the receiving GPU: " + gpu_direct_error_text(code) +
                   " (peer: tag " + std::to_string(error_->peer_tag) + ", layer " + std::to_string(error_->peer_layer) + ")" +
                   host_side();
        }
        if (cancelled_.load(std::memory_order_acquire)) {
            std::lock_guard lock(failure_mutex_);
            return host_failure_.empty() ? "cancelled" : host_failure_;
        }
        return {};
    }
    [[nodiscard]] std::string host_side() const {
        std::lock_guard lock(failure_mutex_);
        return host_failure_.empty() ? std::string() : "; host side: " + host_failure_;
    }
    void check_failure() {
        if (const auto f = failure(); !f.empty()) {
            cancel(f.c_str());
            throw std::runtime_error("gpu-direct: " + f);
        }
    }
    void signal_cancel(const char* reason) noexcept override { cancel(reason); }
    void retire_cancelled() noexcept override {
        if (!cancelled_.load(std::memory_order_acquire)) return;
        progress_.stop_and_join();
        const std::lock_guard lock(queue_owner_);
        for (auto& link : links_) (void)link.queue->stop();
    }
    void set_trace(std::FILE* trace) override {
        if (next_ != 0) throw std::logic_error("gpu-direct: trace must be set before the first exchange");
        create_events(trace ? hipEventReleaseToSystem : witness_flags);
        trace_ = trace;
    }
    // Rings, wire and payload parts of an exchange of `bytes` (the rule of start(): gpu_direct_geometry()).
    using Geometry = GpuDirectGeometry;
    Geometry geometry(std::size_t bytes, unsigned rings) const {
        std::array<std::uint32_t, gpu_direct_max_links> weights{}, cables{};
        for (std::size_t j = 0; j < links_.size(); ++j) {
            weights[j] = links_[j].weight;
            cables[j] = links_[j].cable;
        }
        return gpu_direct_geometry(bytes, rings, std::span(weights).first(links_.size()), capacity_, options_.min_part,
                                   options_.weighted, std::span(cables).first(options_.cable_shares ? links_.size() : 0U));
    }
    void expect_next(std::size_t bytes, unsigned rings) override { hint_bytes_ = bytes; hint_rings_ = rings; }
    bool use_direction(ExchangeDirection direction) override { next_direction_ = direction; return true; }
    void quiesce(hipStream_t stream) override {
        check_failure();
        if (started_) throw std::logic_error("gpu-direct: quiesce() while an exchange is in flight");
        collect();
        if (prepost_.valid && prepost_.index == next_) dummy(stream, nullptr);
        const std::lock_guard lock(queue_owner_);
        try {
            drain_tx(std::nullopt, std::chrono::steady_clock::now() + options_.timeout);
        } catch (const std::exception& e) {
            cancel(e.what());
            throw;
        }
    }
    void ensure_dummy(hipStream_t stream, bool track_event) {
        if (dummy_local_) return;
        const std::size_t cap = capacity();
        if (!cap) return;
        if (track_event && !dummy_ready_)
            check(hipEventCreateWithFlags(&dummy_ready_, witness_flags), "gpu-direct scratch event");
        check(hipMalloc(&dummy_local_, cap), "gpu-direct scratch");
        try { check(hipMalloc(&dummy_remote_, cap), "gpu-direct scratch"); }
        catch (...) { (void)hipFree(dummy_local_); dummy_local_ = nullptr; throw; }
        bool memsetting = false;
        try {
            check(hipMemsetAsync(dummy_local_, 0, cap, stream), "gpu-direct scratch");
            memsetting = true;
            if (track_event) {
                check(hipEventRecord(dummy_ready_, stream), "gpu-direct scratch event");
                dummy_pending_ = true;
            }
        } catch (...) {
            if (!memsetting) {
                (void)hipFree(dummy_remote_); dummy_remote_ = nullptr;
                (void)hipFree(dummy_local_); dummy_local_ = nullptr;
            } else {
                dummy_untracked_ = true;
            }
            throw;
        }
    }
    // An internal exchange with the early receive's geometry (scratch buffers, a reserved control identity); `next`:
    // the geometry whose receive it posts before its own TX (the real exchange after a wrong guess), or none.
    void dummy(hipStream_t stream, const Geometry* next) {
        ensure_dummy(stream, true);
        const Geometry guessed = prepost_.geometry;
        begin(stream, dummy_local_, guessed, ExchangeIdentity{0U, 0U, 4U, 0xFFFFFFFFU}, next, trace_ ? trace_wall_ns() : 0U);
        finish(stream, dummy_remote_);
        collect();
    }
    void start(hipStream_t stream, const void* local, std::size_t bytes, const ExchangeIdentity& identity) override {
        const std::uint64_t entry = trace_ ? trace_wall_ns() : 0U;
        check_failure();
        awake_.touch();
        if (started_) throw std::logic_error("gpu-direct: start() while an exchange is in flight");
        if (bytes == 0U || bytes > capacity())
            throw std::invalid_argument("gpu-direct: exchange of " + std::to_string(bytes) + " bytes (capacity " + std::to_string(capacity()) + ")");
        const unsigned rings = next_rings_;
        next_rings_ = 0;
        const ExchangeDirection direction = next_direction_;
        next_direction_ = ExchangeDirection::both;
        const bool one_way = direction != ExchangeDirection::both;
        if (direction != ExchangeDirection::receive && (!local || reinterpret_cast<std::uintptr_t>(local) % 4U))
            throw std::invalid_argument("gpu-direct: start() needs a word-aligned send buffer");
        // A one-way transfer posts no early receive: the receiver submits its RX when it starts and the sender's TX
        // waits for it on the rings' flow control, so a wrong guess can never cost a scratch exchange here.
        const std::size_t hint_bytes = one_way ? 0U : hint_bytes_;
        const unsigned hint_rings = hint_rings_;
        hint_bytes_ = 0;
        // The previous exchange's job (its RX and TX completions) has finished before this one is posted.
        collect();
        const Geometry g = geometry(bytes, rings);
        if (prepost_.valid && prepost_.index == next_ && (one_way || !prepost_.geometry.same(g))) {
            // The guess was wrong: both ranks made the same guess and see the same exchange, so both first complete an
            // internal exchange with the guessed geometry (scratch buffers), which posts this exchange's RX early
            // (a symmetric one's; a one-way transfer never has an early receive).
            { std::lock_guard lock(stats_mutex_); ++stats_.prepost_misses; }
            dummy(stream, one_way ? nullptr : &g);
        }
        std::optional<Geometry> next;
        if (hint_bytes && hint_bytes <= capacity()) next = geometry(hint_bytes, hint_rings);
        begin(stream, local, g, identity, next ? &*next : nullptr, entry, direction);
    }
    // Posts the job of exchange next_ with geometry `g`; `next`: the following exchange's (its RX goes before this TX).
    void begin(hipStream_t stream, const void* local, const Geometry& g, const ExchangeIdentity& identity, const Geometry* next,
               std::uint64_t entry, ExchangeDirection direction = ExchangeDirection::both) {
        // The worker has finished. Serialize this handoff with phase-two
        // cancellation, which may be requested by another thread.
        const std::lock_guard owner(queue_owner_);
        check_cancelled();
        try {
            prepare_chunk(stream, local, g, identity, next, entry, direction);
            progress_.post([this, x = current_] {
                try { transfer(x); } catch (const std::exception& e) {
                    abort_links(e.what());
                    throw;
                } catch (...) {
                    abort_links("unknown error");
                    throw;
                }
            });
            started_ = true;
        } catch (const std::exception& e) {
            cancel(e.what());
            throw;
        }
    }
    void prepare_chunk(hipStream_t stream, const void* local, const Geometry& g, const ExchangeIdentity& identity,
                       const Geometry* next, std::uint64_t entry, ExchangeDirection direction) {
        if (next_ >= failed_flag - 1U) throw std::overflow_error("gpu-direct: exchange sequence exhausted");
        *gpu_retired_ = false;
        const std::uint64_t k = next_++;
        const std::uint32_t slot = static_cast<std::uint32_t>(k % depth_);
        const std::size_t used = g.used, bytes = g.bytes;
        current_ = Exchange{k, k + 1U, slot, used, bytes, g.parts, g.wire, {}};
        current_.identity = GpuDirectIdentity{k + 1U, identity.plan, identity.request, bytes, identity.tag, identity.layer};
        current_.tx = direction != ExchangeDirection::receive;
        current_.rx = direction != ExchangeDirection::send;
        if (policy_.prepost && next && next_ < failed_flag - 1U) {
            current_.has_next = true;
            current_.next = *next;
        }
        if (trace_) { times_ = TraceTimes{}; times_.entry = entry; }
        if (prepost_.valid && prepost_.index == k) {
            if (!prepost_.geometry.same(g)) throw std::logic_error("gpu-direct: a preposted RX does not match its exchange");
            current_.ring_sequence = prepost_.ring_sequence;
            current_.preposted = true;
            prepost_.valid = false;
            std::lock_guard lock(stats_mutex_);
            ++stats_.preposted;
        } else {
            for (std::size_t j = 0; j < used; ++j) current_.ring_sequence[j] = links_[j].take_sequence();
        }
        const auto deadline = std::chrono::steady_clock::now() + options_.timeout;
        if (current_.tx) drain_tx(slot, deadline);
        if (!current_.preposted) retire_rx(slot, deadline);
        if (current_.tx) {
            GpuDirectParts parts;
            parts.count = static_cast<unsigned>(used);
            for (std::size_t j = 0; j < used; ++j) {
                parts.slot[j] = links_[j].tx + std::size_t{slot} * capacity_;
                parts.offset[j] = current_.parts[j].first;
                parts.bytes[j] = current_.parts[j].second;
            }
            if (timing_) check(hipEventRecord(t_scatter0_, stream), "timing event");
            untracked_ = true;
            enqueue_scatter(parts, local, current_.identity, scratch_, produced_device_, stream, policy_.fence);
            if (timing_) check(hipEventRecord(t_scatter1_, stream), "timing event");
            check(hipEventRecord(send_ready_[slot], stream), "producer event");
            sent_[slot] = true;
            untracked_ = false;
            trace("start: scatter enqueued, streams", current_.sequence, used);
        }
    }
    void finish(hipStream_t stream, void* remote) override {
        check_failure();
        if (!started_) throw std::logic_error("gpu-direct: finish() without start()");
        if (window_active_) {
            finish_window(stream, remote);
            return;
        }
        finish_chunk(stream, remote);
    }
    void finish_chunk(hipStream_t stream, void* remote) {
        started_ = false;
        const auto& x = current_;
        {
            std::lock_guard lock(stats_mutex_);
            ++stats_.exchanges;
            stats_.bytes += x.bytes;
            if (x.tx) stats_.bytes_tx += x.bytes;
            if (x.rx) stats_.bytes_rx += x.bytes;
            if (!x.tx || !x.rx) ++stats_.one_way;
        }
        pending_job_ = true;
        // One-way send: nothing lands here. The receiver's GPU checks the header; this rank's TX completion is
        // consumed by the progress job or by the next use of the slot.
        if (!x.rx) return;
        try {
            if (!remote || reinterpret_cast<std::uintptr_t>(remote) % 4U)
                throw std::invalid_argument("gpu-direct: finish() needs a word-aligned receive buffer");
            gather(stream, remote);
            received_[x.slot] = recv_pending_[x.slot] = true;
            untracked_ = false;
        } catch (const std::exception& e) {
            cancel(e.what());
            throw;
        }
    }
    void gather(hipStream_t stream, void* remote) {
        const auto& x = current_;
        trace("finish: wait + gather enqueued", x.sequence);
        if (timing_) check(hipEventRecord(t_wait0_, stream), "timing event");
        // The stream waits until the progress thread has seen every RX part land (the flag is monotonic).
        check(hipStreamWaitValue64(stream, flag_device_, x.sequence, hipStreamWaitValueGte, ~std::uint64_t{0}),
              "wait for the received sequence");
        GpuDirectParts parts;
        parts.count = static_cast<unsigned>(x.used);
        for (std::size_t j = 0; j < x.used; ++j) {
            parts.slot[j] = links_[j].rx + std::size_t{x.slot} * capacity_;
            parts.offset[j] = x.parts[j].first;
            parts.bytes[j] = x.parts[j].second;
        }
        if (timing_) check(hipEventRecord(t_gather0_, stream), "timing event");
        untracked_ = true;
        enqueue_gather(parts, remote, x.identity, scratch_ + 1, flag_device_, error_device_, stream);
        if (timing_) { check(hipEventRecord(t_gather1_, stream), "timing event"); timed_pending_ = x.tx; }
        check(hipEventRecord(recv_done_[x.slot], stream), "consumer event");
        if (trace_ && x.tx) trace_pending_ = true; // the trace line needs both the scatter and the gather events
    }

    // ---- bootstrap steps (before the first exchange; the caller's thread, the progress thread is idle)
    [[nodiscard]] std::size_t link_count() const noexcept override { return links_.size(); }
    [[nodiscard]] unsigned rings() const noexcept override { return static_cast<unsigned>(links_.size()); }
    void use_rings(unsigned n) override { next_rings_ = n; }
    void warmup() override {
        check_failure();
        if (next_ != 0U || started_ || pending_job_ || prepost_.valid)
            throw std::logic_error("gpu-direct: warmup runs only before the first exchange");
        const std::size_t bytes = std::min<std::size_t>(links_.size() * 8192U, capacity());
        if (!bytes) return;
        struct Buffers {
            GpuDirectExchange& owner;
            std::FILE* saved_trace = nullptr;
            void *local = nullptr, *remote = nullptr;
            bool active = false;
            ~Buffers() {
                owner.trace_ = saved_trace;
                if (active && owner.boot_stream_ &&
                    !xport::stream_retired(owner.boot_stream_, std::chrono::steady_clock::now() + owner.options_.timeout)) {
                    owner.untracked_ = true;
                    owner.dummy_untracked_ = true;
                    owner.cancel("warmup stream did not retire");
                    return;  // stream may still access temporary buffers, dummy scratch, or imported arenas
                }
                if (local) (void)hipFree(local);
                if (remote) (void)hipFree(remote);
                owner.end_boot_stream();
            }
        } buffers{*this, std::exchange(trace_, nullptr)};
        hipStream_t stream = boot_stream();
        void *src = nullptr, *dst = nullptr;
        if (policy_.prepost) {
            // Preallocate and zero-init the prepost-miss dummy() scratch buffers here so the
            // first runtime prepost miss never incurs a lazy 2x hipMalloc + memset stall, while
            // keeping setups with prepost disabled free of extra VRAM overhead.
            buffers.active = true;
            ensure_dummy(stream, false);
            src = dummy_local_;
            dst = dummy_remote_;
        } else {
            check(hipMalloc(&buffers.local, bytes), "warmup buffer");
            check(hipMalloc(&buffers.remote, bytes), "warmup buffer");
            buffers.active = true;
            check(hipMemsetAsync(buffers.local, 0, bytes, stream), "warmup buffer");
            src = buffers.local;
            dst = buffers.remote;
        }
        const Geometry g = geometry(bytes, static_cast<unsigned>(links_.size()));
        awake_.touch();
        begin(stream, src, g, ExchangeIdentity{0U, 0U, 4U, 0xFFFFFFFFU}, nullptr, 0U);
        finish(stream, dst);
        collect();
        const auto deadline = std::chrono::steady_clock::now() + options_.timeout;
        try {
            const std::lock_guard owner(queue_owner_);
            retire_rx(0U, deadline);
            drain_tx(std::nullopt, deadline);
        } catch (const std::exception& e) {
            cancel(e.what());
            throw;
        }
        check(hipStreamSynchronize(stream), "warmup stream");
        buffers.active = false;
        check_failure();
        next_ = 0U;
        sent_[0] = received_[0] = recv_pending_[0] = false;
        __atomic_store_n(produced_, std::uint64_t{0}, __ATOMIC_RELEASE);
        __atomic_store_n(flag_, std::uint64_t{0}, __ATOMIC_RELEASE);
        {
            std::lock_guard lock(stats_mutex_);
            stats_ = DeviceExchangeStats{};
        }
        *gpu_retired_ = true;
    }
    std::string diagnose(std::size_t bytes) override {
        check_failure();
        if (started_ || untracked_) throw std::logic_error("gpu-direct diagnose: an exchange is in flight");
        collect();
        if (prepost_.valid) throw std::logic_error("gpu-direct diagnose: quiesce preposted RX first");
        drain_tx(std::nullopt, std::chrono::steady_clock::now() + options_.timeout);
        bytes = std::min<std::size_t>(bytes & ~std::size_t{15}, capacity_);
        if (!bytes) return {};
        struct Probe {
            GpuDirectExchange& owner;
            hipStream_t stream{};
            hipEvent_t begin{}, end{};
            void *source{}, *destination{}, *checksum{};
            bool pending{};
            ~Probe() {
                if (pending && !xport::stream_retired(stream, std::chrono::steady_clock::now() + owner.options_.timeout)) {
                    owner.untracked_ = true;
                    owner.cancel("diagnostic stream did not retire");
                    return;  // the stream may still read either imported arena
                }
                if (begin) (void)hipEventDestroy(begin);
                if (end) (void)hipEventDestroy(end);
                if (source) (void)hipFree(source);
                if (destination) (void)hipFree(destination);
                if (checksum) (void)hipFree(checksum);
                if (stream) (void)hipStreamDestroy(stream);
            }
        } probe{*this};
        auto& [owner, s, e0, e1, control, dst, sink, pending] = probe;
        check(hipStreamCreateWithFlags(&s, hipStreamNonBlocking), "diagnose stream");
        check(hipMalloc(&control, bytes), "diagnose buffer");
        check(hipMalloc(&dst, bytes), "diagnose buffer");
        check(hipMalloc(&sink, 64), "diagnose buffer");
        check(hipEventCreateWithFlags(&e0, hipEventReleaseToSystem), "diagnose event");
        check(hipEventCreateWithFlags(&e1, hipEventReleaseToSystem), "diagnose event");
        pending = true;
        check(hipMemsetAsync(control, 0x3C, bytes, s), "diagnose buffer");
        std::ostringstream out;
        out << "read path, " << bytes << " B, us (p50 of 20):";
        const char* modes[] = {"copy", "sum", "copy+sum"};
        for (const auto& [where, src] : {std::pair<const char*, const void*>{"hipMalloc", control}, {"TX arena", links_[0].tx},
                                         {"RX arena", links_[0].rx}})
            for (int mode = 0; mode < 3; ++mode)
                for (unsigned blocks : {16U, 64U, 256U, 1024U}) {
                    std::vector<float> t;
                    for (int k = 0; k < 22; ++k) {
                        pending = true;
                        check(hipEventRecord(e0, s), "diagnose event");
                        enqueue_read_test(src, dst, bytes, mode, blocks, sink, s);
                        check(hipEventRecord(e1, s), "diagnose event");
                        spin_event(e1, "diagnose", std::chrono::steady_clock::now() + options_.timeout);
                        pending = false;
                        float ms = 0;
                        check(hipEventElapsedTime(&ms, e0, e1), "diagnose event");
                        if (k >= 2) t.push_back(ms * 1000.0F);
                    }
                    std::sort(t.begin(), t.end());
                    char line[96];
                    std::snprintf(line, sizeof line, " %s/%s/%u=%.1f", where, modes[mode], blocks, t[t.size() / 2U]);
                    out << line;
                }
        return out.str();
    }
    [[nodiscard]] std::string parameters() const override {
        return "wire 1 (one 64-byte header after the payload, position-weighted word checksum) links " + std::to_string(links_.size()) +
               " depth " + std::to_string(depth_) + " slot " + std::to_string(capacity_) + " min_part " + std::to_string(options_.min_part) +
               " split " + split_rule() + " terminal " + std::to_string(terminal_) +
               " prepost " + std::to_string(policy_.prepost) + " gap " + std::to_string(policy_.prepost && policy_.gap) +
               " event_witness 1 lazy_tx " + std::to_string(policy_.lazy_tx) +
               " sliding_window " + std::to_string(policy_.sliding_window);
    }
    [[nodiscard]] std::string split_rule() const {
        if (!options_.weighted) return "equal-64B-ceil";
        if (!options_.cable_shares) {
            // A later unknown rate cannot hide a weighted shorter prefix.
            bool differs = false;
            for (const auto& link : links_) {
                if (!link.weight) break;
                differs |= link.weight != links_.front().weight;
            }
            if (!differs) return "equal-64B-ceil";
            std::string rule = "weighted-64B-floor";
            for (std::size_t j = 0; j < links_.size(); ++j) rule += (j ? "/" : " ") + std::to_string(links_[j].weight);
            return rule;
        }
        // A group is named by its first position. Local cable numbers need
        // not match the other host's numbers, even with crossed cables.
        std::string rule = "active-cable-64B-floor";
        for (std::size_t j = 0; j < links_.size(); ++j) {
            std::size_t first = j;
            if (links_[j].cable) {
                first = 0;
                while (links_[first].cable != links_[j].cable) ++first;
            }
            rule += " " + std::to_string(first) + "/" + std::to_string(links_[j].weight);
        }
        return rule;
    }
    [[nodiscard]] std::string link_name(std::size_t j) const override { return links_.at(j).name; }
    std::vector<std::string> hello(const std::vector<std::string>& mine, std::chrono::milliseconds timeout) override {
        if (mine.size() != links_.size()) throw std::invalid_argument("gpu-direct hello: one message per link");
        std::vector<std::vector<std::byte>> out(links_.size(), std::vector<std::byte>(hello_bytes)), in(links_.size(), std::vector<std::byte>(hello_bytes));
        for (std::size_t j = 0; j < links_.size(); ++j) {
            if (mine[j].size() >= hello_bytes || mine[j].find('\0') != std::string::npos)
                throw std::invalid_argument("gpu-direct hello: oversized or embedded NUL");
            std::memcpy(out[j].data(), mine[j].data(), mine[j].size());
        }
        std::vector<std::size_t> all(links_.size());
        for (std::size_t j = 0; j < all.size(); ++j) all[j] = j;
        round(all, out, in, timeout, "HELLO");
        std::vector<std::string> got;
        for (const auto& m : in) {
            const auto* c = reinterpret_cast<const char*>(m.data());
            const auto length = strnlen(c, hello_bytes);
            if (length == hello_bytes || !std::all_of(c + length, c + hello_bytes, [](char v) { return !v; }))
                throw std::runtime_error("gpu-direct hello: invalid padding");
            got.emplace_back(c, length);
        }
        return got;
    }
    void reorder(const std::vector<std::size_t>& order) override {
        if (next_ != 0U) throw std::logic_error("gpu-direct: links are reordered only before the first exchange");
        std::vector<bool> seen(links_.size(), false);
        if (order.size() != links_.size()) throw std::invalid_argument("gpu-direct reorder: not a permutation");
        for (auto j : order) {
            if (j >= links_.size() || seen[j]) throw std::invalid_argument("gpu-direct reorder: not a permutation");
            seen[j] = true;
        }
        std::vector<Link> next;
        for (auto j : order) next.push_back(std::move(links_[j]));
        links_ = std::move(next);
    }
    void set_weights(std::span<const std::uint32_t> weights) override {
        if (next_ != 0U) throw std::logic_error("gpu-direct: weights are set only before the first exchange");
        if (weights.size() != links_.size()) throw std::invalid_argument("gpu-direct: one weight per link");
        for (std::size_t j = 0; j < links_.size(); ++j) links_[j].weight = weights[j];
    }
    void keep(std::size_t count) override {
        if (next_ != 0U) throw std::logic_error("gpu-direct: links are dropped only before the first exchange");
        if (count == 0U || count > links_.size()) throw std::invalid_argument("gpu-direct keep: 1 .. link count");
        for (std::size_t j = count; j < links_.size(); ++j) (void)links_[j].queue->release();
        links_.resize(count);
    }
    std::vector<double> round_trip_us(std::size_t rounds, std::size_t bytes) override {
        if (!bytes || bytes > capacity_ || !rounds) throw std::invalid_argument("gpu-direct round trip size");
        std::vector<double> p50;
        std::vector<std::vector<std::byte>> out(1, std::vector<std::byte>(bytes)), in(1, std::vector<std::byte>(bytes));
        for (std::size_t j = 0; j < links_.size(); ++j) {
            std::vector<double> t;
            for (std::size_t r = 0; r < rounds; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                round({j}, out, in, options_.timeout, "round trip");
                t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(t.begin(), t.end());
            p50.push_back(t[t.size() / 2U]);
        }
        return p50;
    }

private:
    // One synchronous operation each way on each of `which` links, in slot 0 (free before the first exchange,
    // and free again on return): host bytes -> TX slot, RX slot -> host bytes. Each ring advances its own sequence.
    void round(const std::vector<std::size_t>& which, const std::vector<std::vector<std::byte>>& out, std::vector<std::vector<std::byte>>& in,
               std::chrono::milliseconds timeout, const char* what) {
        if (next_ != 0U) throw std::logic_error("gpu-direct: link rounds run only before the first exchange");
        if (untracked_) throw std::logic_error("gpu-direct: incomplete bootstrap copy");
        struct EndStream { GpuDirectExchange* self; ~EndStream() { self->end_boot_stream(); } } end_stream{this};
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        std::vector<GpuQueueOperation> rx, tx;
        for (std::size_t i = 0; i < which.size(); ++i) {
            auto& link = links_[which[i]];
            const auto bytes = out[i].size();
            untracked_ = true;
            check(hipMemcpyAsync(link.tx, out[i].data(), bytes, hipMemcpyHostToDevice, boot_stream()), "bootstrap TX copy");
            check(hipStreamSynchronize(boot_stream()), "bootstrap TX copy");
            untracked_ = false;
            const auto seq = link.take_sequence();
            transport::GpuQueueStepBatch batch;
            batch.push_prepare_submit(SGU_DIRECTION_RX, 0, seq, bytes, terminal_);
            batch.push_prepare_submit(SGU_DIRECTION_TX, 0, seq, bytes, terminal_, true);
            const auto step = run_step(link, batch, "BOOTSTRAP SUBMIT", deadline);
            rx.push_back(step.operations[0]);
            tx.push_back(step.operations[1]);
        }
        std::vector<bool> rx_done(which.size(), false), tx_done(which.size(), false);
        for (std::size_t left = 2U * which.size(); left;) {
            for (std::size_t i = 0; i < which.size(); ++i) {
                auto& link = links_[which[i]];
                if (rx_done[i] && tx_done[i]) continue;
                if (auto done = link.queue->poll()) {
                    const auto& op = done->operation;
                    if (op.direction == SGU_DIRECTION_TX) {
                        link.queue->tx_dma_complete(op);
                        link.queue->retire(op);
                        if (!tx_done[i]) { tx_done[i] = true; --left; }
                    } else {
                        untracked_ = true;
                        check(hipMemcpyAsync(in[i].data(), link.rx, in[i].size(), hipMemcpyDeviceToHost, boot_stream()), "bootstrap RX copy");
                        check(hipStreamSynchronize(boot_stream()), "bootstrap RX copy");
                        untracked_ = false;
                        link.queue->gpu_consumed(op);
                        link.queue->retire(op);
                        if (!rx_done[i]) { rx_done[i] = true; --left; }
                    }
                }
            }
            if (!left) break;
            if (std::chrono::steady_clock::now() > deadline) {
                std::string pending;
                for (std::size_t i = 0; i < which.size(); ++i)
                    if (!rx_done[i] || !tx_done[i]) pending += (pending.empty() ? "" : ", ") + links_[which[i]].name + (rx_done[i] ? " (TX)" : " (RX)");
                throw std::runtime_error(std::string("gpu-direct: ") + what + " not complete within " + std::to_string(timeout.count()) +
                                         " ms on " + pending + ": the peer's end of that cable is not running this bootstrap (not in gpu_direct mode, "
                                         "not started, or a different link set)");
            }
            relax();
        }
    }
    // A private non-blocking stream for the bootstrap's copies, only while a round runs (the null stream would
    // order them after every blocking stream of the process; a lasting stream would occupy a hardware queue).
    hipStream_t boot_stream() {
        if (!boot_stream_) check(hipStreamCreateWithFlags(&boot_stream_, hipStreamNonBlocking), "bootstrap stream");
        return boot_stream_;
    }
    void end_boot_stream() noexcept {
        if (boot_stream_) (void)hipStreamDestroy(boot_stream_);
        boot_stream_ = nullptr;
    }
    struct Link {
        std::string name;
        std::byte* tx = nullptr;
        std::byte* rx = nullptr;
        std::unique_ptr<LinuxGpuQueue> queue;
        std::vector<std::optional<GpuQueueOperation>> tx_ops, rx_ops;
        std::uint64_t take_sequence() {
            if (next_sequence == failed_flag) throw std::overflow_error("gpu-direct: ring sequence exhausted");
            return next_sequence++;
        }
        std::uint64_t next_sequence = 1; // this ring's operations (both directions), increasing with no gaps
        std::uint32_t weight = 0, cable = 0; // both move with the link through reorder / keep
    };
    struct Exchange {
        std::uint64_t index = 0, sequence = 0;
        std::uint32_t slot = 0;
        std::size_t used = 0, bytes = 0;
        std::array<std::pair<std::size_t, std::size_t>, 8> parts{}; // payload (offset, bytes) per stream
        std::array<std::pair<std::size_t, std::size_t>, 8> wire{};  // bytes on the wire per stream (last + header)
        std::array<std::uint64_t, 8> ring_sequence{};                 // the operation sequence on each used ring
        GpuDirectIdentity identity{};
        bool replay = false;
        bool preposted = false; // its RX were submitted by the previous exchange's job (STRIX_DIST_GPU_PREPOST)
        bool has_next = false;  // the next exchange's geometry is known: its RX is posted before this TX
        Geometry next{};
        bool tx = true, rx = true; // a one-way transfer has only its own direction's operation, scatter or gather
    };
    struct Prepost {
        bool valid = false;
        std::uint64_t index = 0;
        Geometry geometry;
        std::array<std::uint64_t, 8> ring_sequence{};
    };
#include "dist/gpu_direct_replay.inc"

    // A failed exchange: say why, stop every queue (the peer's pending operations fail instead of waiting for
    // their deadline) and release the stream waiting on the flag with the failure value, which makes the gather
    // kernel trap before any later work can consume the data.
    void cancel(const char* why) noexcept {
        try {
            std::lock_guard lock(failure_mutex_);
            if (host_failure_.empty() && why) host_failure_ = why;
        } catch (...) {}
        __atomic_store_n(flag_, failed_flag, __ATOMIC_RELEASE);
        cancelled_.store(true, std::memory_order_release);
    }
    void abort_links(const char* why) noexcept {
        std::fprintf(stderr, "gpu-direct: exchange failed: %s\n", why);
        cancel(why);
        for (auto& link : links_) {
            link.queue->invalidate();
            (void)link.queue->stop();
        }
    }
    void check_cancelled() const {
        if (cancelled_.load(std::memory_order_acquire)) throw std::runtime_error("gpu-direct: exchange cancelled");
    }
    // Publishes `sequence` unless the flag already holds the failure value.
    void publish(std::uint64_t sequence) noexcept {
        auto seen = __atomic_load_n(flag_, __ATOMIC_ACQUIRE);
        while (seen != failed_flag && !__atomic_compare_exchange_n(flag_, &seen, sequence, false, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {}
    }
    void spin_event(hipEvent_t event, const char* what, std::chrono::steady_clock::time_point deadline) const {
        bool pending = false;
        for (;;) {
            check_cancelled();
            const auto ready = hipEventQuery(event);
            if (ready == hipSuccess) {
                if (pending && hipPeekAtLastError() == hipErrorNotReady) (void)hipGetLastError();
                return;
            }
            if (ready != hipErrorNotReady) check(ready, what);
            pending = true;
            if (std::chrono::steady_clock::now() > deadline)
                throw std::runtime_error(std::string("gpu-direct: ") + what + " did not complete in time");
            relax();
        }
    }
    // The caller must not spin on a gather (or timing) query while the worker
    // needs the same HIP runtime lock to witness the producer and publish RX.
    void collect() {
        if (!pending_job_ && !replaying_) return;
        const auto deadline = std::chrono::steady_clock::now() + options_.timeout;
        try {
            if (!progress_.wait_until(deadline))
                throw std::runtime_error(replaying_ ? "gpu-direct: replay deadline"
                                                    : "gpu-direct: progress worker did not complete in time");
            pending_job_ = false;
            check_failure();
            if (replaying_) {
                // The graph's one retirement event covers every recorded
                // gather. Retire its receives here, with the worker idle:
                // no per-slot consumer event exists for begin() to query.
                spin_event(recv_done_[0], "last graph consumer", deadline);
                const std::lock_guard owner(queue_owner_);
                for (std::uint32_t slot = 0; slot < depth_; ++slot) retire_rx(slot, deadline, true);
                recv_pending_.fill(false);
                replaying_ = false;
                check_failure();
            } else if (current_.rx && current_.bytes <= policy_.block_wait && recv_pending_[current_.slot])
                spin_event(recv_done_[current_.slot], "previous gather", deadline);
            if (timed_pending_) {
                timed_pending_ = false;
                spin_event(t_gather1_, "timed gather", deadline);
                float a = 0, b = 0, c = 0, w = 0;
                if (hipEventElapsedTime(&a, t_scatter0_, t_scatter1_) == hipSuccess &&
                    hipEventElapsedTime(&b, t_scatter1_, t_gather0_) == hipSuccess &&
                    hipEventElapsedTime(&c, t_gather0_, t_gather1_) == hipSuccess &&
                    hipEventElapsedTime(&w, t_wait0_, t_gather0_) == hipSuccess) {
                    std::lock_guard lock(stats_mutex_);
                    stats_.scatter_gpu += a * 1e-3;
                    stats_.wait_gpu += b * 1e-3;
                    stats_.exposed_wait_gpu += w * 1e-3;
                    stats_.gather_gpu += c * 1e-3;
                    ++stats_.timed;
                }
            }
            if (trace_ && trace_pending_) { trace_pending_ = false; write_trace(); }
        } catch (const std::exception& e) {
            // The worker owns the queues while a job is running. It observes
            // cancellation and stops them itself before retirement.
            cancel(e.what());
            throw;
        }
    }
    // One line for the exchange in current_ (its job has finished; its gather may still run: wait for it).
    // consumer = the gather's end on the GPU timeline, placed on the wall clock from the scatter's end, which the
    // progress thread saw as `produced` (it polls the scatter's host-mapped record).
    void write_trace() {
        const auto& x = current_;
        float ms = 0.0F;
        std::uint64_t consumer = 0;
        if (x.tx && x.rx && hipEventQuery(recv_done_[x.slot]) == hipSuccess &&
            hipEventElapsedTime(&ms, send_ready_[x.slot], recv_done_[x.slot]) == hipSuccess && times_.produced)
            consumer = times_.produced + static_cast<std::uint64_t>(static_cast<double>(ms) * 1e6);
        std::fprintf(trace_, "G %llu %zu %u %u %zu %llu %llu %llu %llu %llu %llu\n", static_cast<unsigned long long>(x.sequence),
                     x.bytes, x.identity.tag, x.identity.layer, x.used, static_cast<unsigned long long>(times_.entry),
                     static_cast<unsigned long long>(times_.produced), static_cast<unsigned long long>(times_.submitted),
                     static_cast<unsigned long long>(times_.rx_done), static_cast<unsigned long long>(times_.tx_done),
                     static_cast<unsigned long long>(consumer));
    }
    static std::uint64_t trace_wall_ns() {
        return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count());
    }
    template <class F> void retry(F&& submit, Link& link, const char* what, std::chrono::steady_clock::time_point deadline) {
        check_cancelled();
        while (!submit()) {
            check_cancelled();
            { std::lock_guard lock(stats_mutex_); ++stats_.eagain_retries; }
            if (std::chrono::steady_clock::now() > deadline) throw std::runtime_error("gpu-direct: " + link.name + ": " + what + " kept returning EAGAIN");
            relax();
        }
    }
    using Deadline = std::chrono::steady_clock::time_point;

    transport::GpuQueueStepResult run_step(Link& link, const transport::GpuQueueStepBatch& batch,
                                           const char* what, Deadline deadline,
                                           std::uint64_t* batched_counter = nullptr) {
        check_cancelled();
        const auto res = link.queue->execute_step(
            batch,
            [&] {
                check_cancelled();
                { std::lock_guard lock(stats_mutex_); ++stats_.eagain_retries; }
                if (std::chrono::steady_clock::now() > deadline)
                    throw std::runtime_error("gpu-direct: " + link.name + ": " + what + " kept returning EAGAIN");
                relax();
            },
            policy_.batch_step);
        if (res.used_batch_ioctl) {
            if (batched_counter) ++(*batched_counter);
            else { std::lock_guard lock(stats_mutex_); ++stats_.batched_steps; }
        }
        return res;
    }

    // A replay has no per-slot consumer event and leaves recv_pending_ to the
    // posting thread. Its worker has witnessed scatter k-1 on the same ordered
    // stream, so gather k-2 (and k+1-depth for depth >= 3) has retired. Entry
    // from eager waits for every pending consumer once (replay_phase()).
    void retire_rx(std::uint32_t slot, Deadline deadline, bool replay = false) {
        // One gather event covers every part, including parts on rings
        // omitted from the next geometry. Retire all before re-recording it.
        if (!replay) {
            if (!recv_pending_[slot]) return;
            spin_event(recv_done_[slot], "the consumer copy of an RX slot", deadline);
        }
        for (auto& link : links_) {
            if (auto& old = link.rx_ops[slot]) {
                link.queue->gpu_consumed(*old);
                link.queue->retire(*old);
                old.reset();
            }
        }
        if (!replay) recv_pending_[slot] = false;
    }
    void prepost_next(const Exchange& x, Deadline deadline, std::uint64_t* batched = nullptr) {
        const auto next_slot = static_cast<std::uint32_t>((x.index + 1U) % depth_);
        const bool need_retire = x.replay || recv_pending_[next_slot];
        if (!x.replay && need_retire)
            spin_event(recv_done_[next_slot], "the consumer copy of an RX slot", deadline);
        Prepost p;
        p.valid = true;
        p.index = x.index + 1U;
        p.geometry = x.next;
        for (std::size_t j = 0; j < x.next.used; ++j) {
            auto& link = links_[j];
            p.ring_sequence[j] = link.take_sequence();
            transport::GpuQueueStepBatch batch;
            if (auto& old = link.rx_ops[next_slot]; old && need_retire) {
                link.queue->gpu_consumed(*old);
                batch.push_retire(*old);
            }
            batch.push_prepare_submit(SGU_DIRECTION_RX, next_slot, p.ring_sequence[j], x.next.wire[j].second, terminal_);
            const auto step = run_step(link, batch, "RX SUBMIT (next)", deadline, batched);
            link.rx_ops[next_slot] = step.operations[0];
        }
        for (std::size_t j = x.next.used; j < links_.size(); ++j) {
            if (auto& old = links_[j].rx_ops[next_slot]; old && need_retire) {
                links_[j].queue->gpu_consumed(*old);
                links_[j].queue->retire(*old);
                old.reset();
            }
        }
        if (!x.replay) recv_pending_[next_slot] = false;
        prepost_ = p;
    }
    static void retire_tx(Link& link, std::uint32_t slot) {
        auto& op = link.tx_ops[slot];
        // Local DMA completion permits slot reuse. It conveys no peer credit.
        link.queue->tx_dma_complete(*op);
        link.queue->retire(*op);
        op.reset();
    }
    // A single EVENT may describe a partial batch, an earlier TX, or a
    // different (already posted) RX. Remember the latter by physical slot.
    // While RX is pending defer the RETIRE syscall, even for an older TX.
    void poll_one(std::size_t j, std::uint32_t* deferred = nullptr) {
        auto& link = links_[j];
        const auto done = link.queue->poll();
        if (!done) return;
        const auto& op = done->operation;
        if (op.direction == SGU_DIRECTION_RX) rx_landed_[op.slot][j] = true;
        else if (deferred) *deferred |= 1U << op.slot;
        else retire_tx(link, op.slot);
    }
    struct Submission {
        Deadline deadline, t0, t_witness, t_submitted;
        std::uint64_t batched;
    };
    struct Window {
        std::size_t count = 0, chunk = 0;
        const std::byte* local = nullptr;
        ExchangeIdentity identity{};
        Geometry full{}, tail{};
        std::optional<Geometry> hint;
        std::array<Exchange, SGU_MAX_QUEUE_DEPTH> exchanges{};
        std::array<Submission, SGU_MAX_QUEUE_DEPTH> submissions{};
    } window_;
    bool window_active_ = false;

    // The caller owns the slots between jobs. Fill on one stream (one scatter
    // scratch), then slide by one only after collecting the oldest completion.
    void stage_window(hipStream_t stream, std::size_t i) {
        auto id = window_.identity;
        id.layer += static_cast<std::uint32_t>(i);
        const auto& g = i + 1U == window_.count ? window_.tail : window_.full;
        prepare_chunk(stream, window_.local + i * window_.chunk, g, id, nullptr, 0, ExchangeDirection::both);
        window_.exchanges[i % depth_] = current_;
    }
    void post_window(std::size_t head, std::size_t first, std::size_t end) {
        current_ = window_.exchanges[head % depth_];
        progress_.post([this, head, first, end] {
            try {
                // Supply all available receive credits before waiting on any
                // producer. An inherited speculative RX already owns its slot.
                const auto deadline = std::chrono::steady_clock::now() + options_.timeout;
                std::uint64_t batched = 0;
                for (auto i = first; i < end; ++i) {
                    auto& x = window_.exchanges[i % depth_];
                    submit_rx(x, deadline, batched);
                    x.preposted = true;
                }
                for (auto i = first; i < end; ++i) {
                    const auto slot = i % depth_;
                    window_.submissions[slot] = submit_transfer(window_.exchanges[slot]);
                }
                // Do not publish a later flag even if EVENT delivered that RX
                // first. poll_one retains it until its turn. The final hint
                // may reuse an earlier slot only after its gather was recorded.
                const auto& oldest = window_.exchanges[head % depth_];
                auto submission = window_.submissions[head % depth_];
                submission.batched += batched;
                if (head != 0) submission.deadline = std::chrono::steady_clock::now() + options_.timeout;
                if (head + 1U == window_.count && window_.hint) {
                    auto last = oldest;
                    last.next = *window_.hint;
                    prepost_next(last, submission.deadline);
                }
                complete_transfer(oldest, submission);
            } catch (const std::exception& e) {
                abort_links(e.what());
                throw;
            } catch (...) {
                abort_links("unknown window error");
                throw;
            }
        });
        started_ = true;
    }
    bool start_window(hipStream_t stream, const void* local, std::size_t bytes, const ExchangeIdentity& identity,
                      unsigned full_rings, unsigned tail_rings) override {
        if (trace_ || timing_ || depth_ < 2 || bytes <= capacity() || next_direction_ != ExchangeDirection::both)
            return false;
        check_failure();
        if (started_) throw std::logic_error("gpu-direct: window while an exchange is in flight");
        const auto chunk = capacity() & ~std::size_t{63};
        if (!chunk || !local || reinterpret_cast<std::uintptr_t>(local) % 4U)
            throw std::invalid_argument("gpu-direct: invalid window capacity or source");
        awake_.touch();
        collect();
        const auto full = geometry(chunk, full_rings);
        const auto tail = geometry(1U + (bytes - 1U) % chunk, tail_rings);
        if (prepost_.valid && !prepost_.geometry.same(full)) {
            { std::lock_guard lock(stats_mutex_); ++stats_.prepost_misses; }
            dummy(stream, &full);
        }
        const std::lock_guard owner(queue_owner_);
        check_cancelled();
        try {
            window_.count = 1U + (bytes - 1U) / chunk;
            window_.chunk = chunk;
            window_.local = static_cast<const std::byte*>(local);
            window_.identity = identity;
            window_.full = full;
            window_.tail = tail;
            window_.hint.reset();
            if (window_.count > failed_flag - 1U - next_)
                throw std::overflow_error("gpu-direct: window sequence exhausted");
            if (policy_.prepost && hint_bytes_ && hint_bytes_ <= capacity() && next_ + window_.count < failed_flag - 1U)
                window_.hint = geometry(hint_bytes_, hint_rings_);
            hint_bytes_ = 0;
            const auto fill = std::min<std::size_t>(depth_, window_.count);
            for (std::size_t i = 0; i < fill; ++i) stage_window(stream, i);
            post_window(0, 0, fill);
            window_active_ = true;
        } catch (const std::exception& e) {
            cancel(e.what());
            throw;
        }
        return true;
    }
    void finish_window(hipStream_t stream, void* remote) {
        try {
            if (!remote) throw std::invalid_argument("gpu-direct: missing window destination");
            auto end = std::min<std::size_t>(depth_, window_.count);
            for (std::size_t i = 0; i < window_.count; ++i) {
                finish_chunk(stream, static_cast<std::byte*>(remote) + i * window_.chunk);
                if (i + 1U == window_.count) break;
                collect();
                const std::lock_guard owner(queue_owner_);
                check_cancelled();
                // prepare_chunk drains even lazy TX and waits for recv_done
                // before re-recording either event. No worker owns the queue.
                const auto first = end;
                if (end < window_.count) stage_window(stream, end++);
                post_window(i + 1U, first, end);
            }
            window_active_ = false;
            // The final job is still allowed to run, exactly as in eager
            // finish. Its window storage remains live until collect().
        } catch (const std::exception& e) {
            cancel(e.what());
            throw;
        }
    }
    void transfer(const Exchange& x) {
        const auto submission = submit_transfer(x);
        complete_transfer(x, submission);
    }
    void submit_rx(const Exchange& x, Deadline deadline, std::uint64_t& batched) {
        // RX first (same sequence and size as the peer's TX), then TX once the producer copy is complete.
        if (x.rx && !x.preposted)
            for (std::size_t j = 0; j < x.used; ++j) {
                auto& link = links_[j];
                transport::GpuQueueStepBatch batch;
                batch.push_prepare_submit(SGU_DIRECTION_RX, x.slot, x.ring_sequence[j], x.wire[j].second, terminal_);
                const auto step = run_step(link, batch, "RX SUBMIT", deadline, &batched);
                link.rx_ops[x.slot] = step.operations[0];
            }
    }
    Submission submit_transfer(const Exchange& x) {
        const auto deadline = std::chrono::steady_clock::now() + options_.timeout;
        std::uint64_t batched = 0;
        check_cancelled();
        trace("transfer: begin", x.sequence);
        submit_rx(x, deadline, batched);
        trace("transfer: RX submitted", x.sequence);
        // The gap policy moves only independent next-slot work. Always
        // witness the current cached scatter, even on a hit or the last TX.
        // A replay posts the next RX during compute, before waiting for
        // this producer, without a HIP call.
        if (x.has_next && (policy_.gap || x.replay)) prepost_next(x, deadline, &batched);
        if (const auto lead = policy_.lead_us; lead > 0) {
            const auto start = std::chrono::steady_clock::now();
            const auto elapsed = [&] {
                return std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - start).count() >= lead;
            };
            if (!dist::wait_until(deadline, elapsed, [&] { check_cancelled(); return false; }, [] { relax(); }))
                throw std::runtime_error("gpu-direct: RX lead exceeded the exchange deadline");
        }
        // TX: the producer copy is complete as seen by the CPU before the controller may read the slot.
        const auto t0 = std::chrono::steady_clock::now();
        if (x.tx) {
            const auto produced = [&] { return __atomic_load_n(produced_, __ATOMIC_ACQUIRE) >= x.sequence; };
            const auto stopped = [&] {
                check_cancelled();
                if (x.replay) {
                    if (__atomic_load_n(&error_->code, __ATOMIC_ACQUIRE)) throw std::runtime_error(failure());
                    if (__atomic_load_n(epoch_host_ + kReplayRingEpochs * kReplayRingStride, __ATOMIC_ACQUIRE))
                        throw std::runtime_error("gpu-direct: replay device deadline");
                }
                return false;
            };
            if (!dist::wait_until(deadline, produced, stopped, [] { relax(); }))
                throw std::runtime_error("gpu-direct: the producer copy did not complete in time");
            if (trace_) times_.produced = trace_wall_ns();
            // A recorded scatter has no queryable event. Replay is admitted
            // only on uncached arenas (replay()), where every wave's release
            // fence orders its slot stores before the `produced` record.
            if (!x.replay) spin_event(send_ready_[x.slot], "the producer copy", deadline);
            trace("transfer: producer copy complete", x.sequence);
        }
        const auto t_witness = std::chrono::steady_clock::now();
        const bool late_prepost = x.has_next && !policy_.gap && !x.replay;
        const bool fuse_prepost_tx = late_prepost && x.tx && policy_.batch_step &&
            std::any_of(links_.begin(), links_.end(), [](const Link& l) { return l.queue->batch_step_supported(); });
        if (fuse_prepost_tx) {
            const auto next_slot = static_cast<std::uint32_t>((x.index + 1U) % depth_);
            const bool need_retire = recv_pending_[next_slot];
            if (need_retire)
                spin_event(recv_done_[next_slot], "the consumer copy of an RX slot", deadline);
            Prepost p;
            p.valid = true;
            p.index = x.index + 1U;
            p.geometry = x.next;
            const std::size_t active = std::max(x.next.used, x.used);
            for (std::size_t j = 0; j < active; ++j) {
                auto& link = links_[j];
                transport::GpuQueueStepBatch batch;
                if (auto& old = link.rx_ops[next_slot]; old && need_retire) {
                    link.queue->gpu_consumed(*old);
                    batch.push_retire(*old);
                }
                const bool post_rx = j < x.next.used;
                const bool post_tx = j < x.used;
                if (post_rx) {
                    p.ring_sequence[j] = link.take_sequence();
                    batch.push_prepare_submit(SGU_DIRECTION_RX, next_slot, p.ring_sequence[j], x.next.wire[j].second, terminal_);
                }
                if (post_tx) {
                    batch.push_prepare_submit(SGU_DIRECTION_TX, x.slot, x.ring_sequence[j], x.wire[j].second, terminal_, true);
                }
                const auto step = run_step(link, batch, "PREPOST+TX SUBMIT", deadline, &batched);
                std::uint32_t out_idx = 0;
                if (post_rx) link.rx_ops[next_slot] = step.operations[out_idx++];
                else if (need_retire) link.rx_ops[next_slot].reset();
                if (post_tx) link.tx_ops[x.slot] = step.operations[out_idx++];
            }
            for (std::size_t j = active; j < links_.size(); ++j) {
                if (auto& old = links_[j].rx_ops[next_slot]; old && need_retire) {
                    links_[j].queue->gpu_consumed(*old);
                    links_[j].queue->retire(*old);
                    old.reset();
                }
            }
            recv_pending_[next_slot] = false;
            prepost_ = p;
        } else {
            if (late_prepost) prepost_next(x, deadline, &batched);
            for (std::size_t j = 0; x.tx && j < x.used; ++j) {
                auto& link = links_[j];
                transport::GpuQueueStepBatch batch;
                batch.push_prepare_submit(SGU_DIRECTION_TX, x.slot, x.ring_sequence[j], x.wire[j].second, terminal_, true);
                const auto step = run_step(link, batch, "TX SUBMIT", deadline, &batched);
                link.tx_ops[x.slot] = step.operations[0];
            }
        }
        trace("transfer: TX submitted", x.sequence);
        if (trace_) times_.submitted = trace_wall_ns();
        return {deadline, t0, t_witness, std::chrono::steady_clock::now(), batched};
    }
    void complete_transfer(const Exchange& x, Submission submission) {
        auto [deadline, t0, t_witness, t_submitted, batched] = submission;
        auto t_flag = t_submitted;
        if (x.rx) {
            std::array<std::uint32_t, gpu_direct_max_links> deferred{};
            auto& landed = rx_landed_[x.slot];
            for (;;) {
                check_cancelled();
                bool pending = false;
                for (std::size_t j = 0; j < x.used; ++j) {
                    if (landed[j]) continue;
                    poll_one(j, &deferred[j]);
                    pending |= !landed[j];
                }
                if (!pending) break;
                if (std::chrono::steady_clock::now() > deadline)
                    throw std::runtime_error("gpu-direct: exchange " + std::to_string(x.sequence) + " RX not complete within " +
                                             std::to_string(options_.timeout.count()) +
                                             " ms (peer stalled, gone, or ranks disagree on the exchanges)");
                relax();
            }
            publish(x.sequence);
            t_flag = std::chrono::steady_clock::now();
            if (trace_) times_.rx_done = trace_wall_ns();
            trace("transfer: RX complete, flag written", x.sequence);
            for (std::size_t j = 0; j < x.used; ++j) {
                landed[j] = false;
                auto mask = deferred[j];
                if (!mask) continue;
                auto& link = links_[j];
                if (std::popcount(mask) >= 2 && policy_.batch_step && link.queue->batch_step_supported()) {
                    transport::GpuQueueStepBatch batch;
                    for (auto m = mask; m; m &= m - 1U) {
                        const auto s = static_cast<std::uint32_t>(std::countr_zero(m));
                        auto& op = link.tx_ops[s];
                        link.queue->tx_dma_complete(*op);
                        batch.push_retire(*op);
                    }
                    (void)run_step(link, batch, "TX RETIRE", deadline, &batched);
                    for (auto m = mask; m; m &= m - 1U)
                        link.tx_ops[static_cast<std::uint32_t>(std::countr_zero(m))].reset();
                } else {
                    for (; mask; mask &= mask - 1U)
                        retire_tx(link, static_cast<std::uint32_t>(std::countr_zero(mask)));
                }
            }
        } else if (policy_.lazy_tx) {
            // A one-way send has no waiter to release. Take at most one
            // completion per ring here and finish at reuse or quiescence.
            for (std::size_t j = 0; j < x.used; ++j) poll_one(j);
        }
        // A replay can start scatter k+1 while TX k retires. It cannot
        // reach the same slot (k+depth) until this single worker has
        // retired TX k and published the receive for k+1. Keep TX in
        // the job lifetime, off the device's critical path.
        if (x.tx && (x.replay || !policy_.lazy_tx)) drain_tx(x.slot, deadline);
        if (trace_ && x.tx && std::none_of(links_.begin(), links_.end(), [&](const auto& link) { return link.tx_ops[x.slot].has_value(); }))
            times_.tx_done = trace_wall_ns();
        const auto t_done = std::chrono::steady_clock::now();
        // stats() can run as soon as the GPU sees the flag. Merge once, out
        // of the poll loop and after the latency-sensitive publication.
        const std::lock_guard lock(stats_mutex_);
        if (x.tx) {
            stats_.producer_wait += std::chrono::duration<double>(t_witness - t0).count();
            stats_.submit += std::chrono::duration<double>(t_submitted - t_witness).count();
            for (std::size_t j = 0; j < x.used; ++j) stats_.ring_bytes[j] += x.wire[j].second;
        }
        if (x.rx) stats_.rx_wait += std::chrono::duration<double>(t_flag - t_submitted).count();
        stats_.completion_wait += std::chrono::duration<double>(t_done - t_submitted).count();
        if ((x.replay || !policy_.lazy_tx) && x.tx && x.rx) stats_.tx_tail += std::chrono::duration<double>(t_done - t_flag).count();
        stats_.batched_steps += batched;
    }
    // No speculative EVENT on an idle link. Poll once per pending link per
    // sweep, retaining unrelated RX completions for their own exchange.
    void drain_tx(std::optional<std::uint32_t> slot, Deadline deadline) {
        for (;;) {
            check_cancelled();
            bool pending = false;
            for (std::size_t j = 0; j < links_.size(); ++j) {
                const auto& ops = links_[j].tx_ops;
                const auto busy = [&] {
                    return slot ? ops[*slot].has_value() :
                           std::any_of(ops.begin(), ops.end(), [](const auto& op) { return op.has_value(); });
                };
                if (!busy()) continue;
                poll_one(j);
                pending |= busy();
            }
            if (!pending) return;
            if (std::chrono::steady_clock::now() > deadline)
                throw std::runtime_error("gpu-direct: a TX operation did not complete in time (the peer stopped receiving)");
            relax();
        }
    }

    GpuDirectOptions options_;
    const ProgressPolicy policy_;
    // Owned by the posting thread, retained with a quarantined queue.
    // No GPU use during import. Once active, only the event sweep in
    // teardown can re-enable release, independently of controller STOP.
    std::shared_ptr<bool> gpu_retired_ = std::make_shared<bool>(true);
    std::vector<Link> links_;
    std::uint32_t depth_ = 0, terminal_ = 0;
    std::uint64_t capacity_ = 0, next_ = 0;
    std::vector<hipEvent_t> send_ready_, recv_done_;
    std::array<bool, SGU_MAX_QUEUE_DEPTH> recv_pending_{}, sent_{}, received_{};
    bool untracked_ = false; // a launch may have escaped without a retirement event
    std::array<std::array<bool, gpu_direct_max_links>, SGU_MAX_QUEUE_DEPTH> rx_landed_{}; // [slot][link]: its RX completed, not yet consumed by transfer()
    Prepost prepost_;
    std::uint64_t* flag_ = nullptr;
    GpuDirectScratch* scratch_ = nullptr; // [0] scatter, [1] gather
    GpuDirectError* error_ = nullptr;
    mutable std::mutex failure_mutex_;
    std::string host_failure_;
    GpuDirectError* error_device_ = nullptr;
    std::uint64_t* produced_ = nullptr;        // host view: the last sequence whose scatter completed
    std::uint64_t* produced_device_ = nullptr; // the same, for the scatter kernel
    bool timing_ = false, timed_pending_ = false;
    hipEvent_t t_scatter0_{}, t_scatter1_{}, t_wait0_{}, t_gather0_{}, t_gather1_{};
    std::uint64_t* flag_device_ = nullptr;
    Exchange current_;
    hipStream_t boot_stream_ = nullptr;
    unsigned next_rings_ = 0;
    ExchangeDirection next_direction_ = ExchangeDirection::both; // of the next start() (use_direction), one shot
    std::size_t hint_bytes_ = 0;
    unsigned hint_rings_ = 0;
    void* dummy_local_ = nullptr;  // internal exchange after a wrong guess (allocated at the first one)
    void* dummy_remote_ = nullptr;
    hipEvent_t dummy_ready_ = nullptr;
    bool dummy_pending_ = false, dummy_untracked_ = false;
    bool started_ = false, pending_job_ = false;
    mutable std::mutex stats_mutex_;
    std::mutex queue_owner_;
    DeviceExchangeStats stats_;
    // STRIX_DIST_TRACE: wall-clock ns of the exchange in flight (written by its job, read after it has finished).
    struct TraceTimes { std::uint64_t entry = 0, produced = 0, submitted = 0, rx_done = 0, tx_done = 0; };
    std::FILE* trace_ = nullptr;
    TraceTimes times_;
    bool trace_pending_ = false;
    KeepAwake awake_;
    std::atomic<bool> cancelled_{false};
    Progress progress_{policy_.spin_us};
};

} // namespace

std::unique_ptr<GpuDirectLinks> gpu_direct_exchange(std::vector<GpuDirectLink> links, GpuDirectOptions options) {
    return std::make_unique<GpuDirectExchange>(std::move(links), options);
}

} // namespace strix::dist
