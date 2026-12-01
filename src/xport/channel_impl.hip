// Template implementation; included by each engine instantiation TU.
#include "channel_hip.hpp"
#include "strix/dist/deadline.hpp"
#include "channel_device.hpp"
#include "wire.hpp"
#include "small_progress.hpp"
#include "failure_log.hpp"
#include "stream_retirement.hpp"
#include "strix/env_flags.hpp"
#include "strix/hip_argmax_core.hpp"

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <limits>
#include <optional>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <span>
#include <stdexcept>

namespace strix::xport {
namespace {

void hip_check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string("glmxfer: ") + what + ": " + hipGetErrorString(e));
}

using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

constexpr std::size_t kTxFlag = 0, kRxFlag = 8, kHeadFlag = 16;  // u64 index: separate 64-byte lines

template<class Stop>
bool wait_host_flag(const std::uint64_t* flags, std::size_t index, std::uint64_t sequence, Clock::time_point deadline,
                    Stop stop) {
    return dist::wait_until(deadline, [&] { return __atomic_load_n(&flags[index], __ATOMIC_ACQUIRE) >= sequence; },
                            stop, [] { _mm_pause(); });
}
constexpr std::size_t kAbortWord = 24;  // u64 index: sticky device wait abort (RxView::abort), 0 = none
constexpr std::size_t kHeadCounter = 8;  // unsigned index in counter_dev_ (64 bytes): the head producer's own counter

__global__ void publish_kernel(std::uint64_t* flag, std::uint64_t sequence) {
    if (threadIdx.x == 0) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
        __hip_atomic_store(flag, sequence, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

constexpr unsigned kCopyThreads = 256;
__global__ __launch_bounds__(kCopyThreads) void copy_publish_kernel(std::byte* dst, const std::byte* src, std::size_t bytes,
                                                                    ProducerTarget target) {
    const std::size_t vec = bytes / 16, stride = static_cast<std::size_t>(gridDim.x) * kCopyThreads;
    auto* d = reinterpret_cast<uint4*>(dst);
    const auto* s = reinterpret_cast<const uint4*>(src);
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * kCopyThreads + threadIdx.x; i < vec; i += stride) d[i] = s[i];
    if (blockIdx.x == 0)
        for (std::size_t i = vec * 16 + threadIdx.x; i < bytes; i += kCopyThreads) dst[i] = src[i];
    publish(target, gridDim.x);
}

constexpr unsigned kArgThreads = 1024;
__device__ __forceinline__ bool better(float v, std::uint32_t i, float bv, std::uint32_t bi) { return v > bv || (v == bv && i < bi); }

[[maybe_unused]] __global__ __launch_bounds__(kArgThreads) void argmax_candidate_kernel(const float* logits, unsigned vn, unsigned ld, std::uint32_t id0,
                                                                       std::uint32_t* tx, ProducerTarget target) {
    struct Best {
        float value;
        std::uint32_t id;
    };
    __shared__ Best sb[kArgThreads];
    __shared__ unsigned bad;
    const unsigned t = threadIdx.x;
    if (t == 0) bad = 0;
    __syncthreads();
    const float* l = logits + static_cast<std::size_t>(blockIdx.x) * ld;
    float bv = -__builtin_inff();
    std::uint32_t bi = 0xFFFFFFFFU;
    bool finite = true;
    for (unsigned j = t; j < vn; j += kArgThreads) {
        const float v = l[j];
        finite &= __builtin_isfinite(v);
        if (better(v, j, bv, bi)) {
            bv = v;
            bi = j;
        }
    }
    if (!finite) atomicOr(&bad, 1U);
    // Shared tree (R2-07); ordering stays float-compare so the transmitted
    // value bits are unchanged for non-finite rows.
    const Best best = strix::argmax::block_reduce<kArgThreads>(
        sb, t, Best{bv, bi}, [](const Best& a, const Best& b) { return better(b.value, b.id, a.value, a.id) ? b : a; });
    if (t == 0) {
        tx[2 * blockIdx.x] = __float_as_uint(best.value);
        tx[2 * blockIdx.x + 1] = bad != 0 || best.id == 0xFFFFFFFFU ? 0xFFFFFFFFU : id0 + best.id;
    }
    publish(target, gridDim.x);
}

[[maybe_unused]] __global__ void argmax_pick_kernel(const std::uint32_t* c0, const std::uint32_t* c1, unsigned rows, std::uint32_t* out) {
    const unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const std::uint32_t i0 = c0[2 * r + 1], i1 = c1[2 * r + 1];
    const float v0 = __uint_as_float(c0[2 * r]), v1 = __uint_as_float(c1[2 * r]);
    out[r] = i0 == 0xFFFFFFFFU || i1 == 0xFFFFFFFFU ? 0xFFFFFFFFU : v1 > v0 ? i1 : i0;  // tie: rank 0 (lower ids)
}

[[maybe_unused]] std::uint64_t env_u64(const char* name, std::uint64_t fallback,
                                       std::uint64_t hi = std::numeric_limits<std::uint64_t>::max()) {
    // strict: a negative, non-numeric, trailing-junk or out-of-range value throws std::invalid_argument naming the variable
    return strix::env_number<std::uint64_t>(name, fallback, 0, hi);
}

}  // namespace

// One thread computing CRC-32C of payloads in submission order (deferred CRCs). It spins while work may come and naps
// after an idle period; submit() and wait() are lock-free (one producer: the progress thread).
template<class Traits>
class Channel<Traits>::CrcWorker {
public:
    explicit CrcWorker(int cpu) : thread_([this] { run(); }) {
        if (cpu >= 0) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(cpu, &set);
            pthread_setaffinity_np(thread_.native_handle(), sizeof(set), &set);
        }
    }
    ~CrcWorker() {
        stop_ = true;
        thread_.join();
    }
    template<class Stop>
    std::uint64_t submit(const std::byte* p, std::size_t n, Clock::time_point deadline, Stop stop) {
        const std::uint64_t t = submitted_.load(std::memory_order_relaxed) + 1;
        // a slot is reused only once its previous ticket is older than kRing - 1 newer ones: wait() of the most recent
        // completed ticket still reads a live slot
        if (!dist::wait_until(deadline, [&] { return t - completed_.load(std::memory_order_acquire) < kRing; },
                              stop, [] { _mm_pause(); })) return 0;
        Task& k = ring_[t % kRing];
        k.p = p;
        k.n = n;
        submitted_.store(t, std::memory_order_release);
        return t;
    }
    template<class Stop>
    std::optional<std::uint32_t> wait(std::uint64_t ticket, Clock::time_point deadline, Stop stop) {
        if (!dist::wait_until(deadline, [&] { return completed_.load(std::memory_order_acquire) >= ticket; },
                              stop, [] { _mm_pause(); })) return std::nullopt;
        return ring_[ticket % kRing].crc;
    }

private:
    static constexpr std::uint64_t kRing = 8;
    struct Task {
        const std::byte* p = nullptr;
        std::size_t n = 0;
        std::uint32_t crc = 0;
    };
    void run() {
        auto last = Clock::now();
        while (!stop_.load(std::memory_order_relaxed)) {
            const std::uint64_t c = completed_.load(std::memory_order_relaxed);
            if (c < submitted_.load(std::memory_order_acquire)) {
                Task& k = ring_[(c + 1) % kRing];
                k.crc = dist::crc32c(std::span<const std::byte>(k.p, k.n));
                completed_.store(c + 1, std::memory_order_release);
                last = Clock::now();
            } else if (Clock::now() - last < std::chrono::milliseconds(3)) {
                _mm_pause();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
    }
    Task ring_[kRing];
    std::atomic<std::uint64_t> submitted_{0}, completed_{0};
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

template<class Traits>
void ChannelOptions<Traits>::from_env() {
    // Half-sum decode schedules drain at the result boundary. Allow two
    // schedules for side exchanges and one additional job for a CRC seal.
    if constexpr (requires { Traits::Schedule::kPerStep; }) {
        if (dist::hip_run_ahead_enabled())
            run_ahead_jobs = std::max(kChannelHostJobs, 2U * std::size_t{Traits::Schedule::kPerStep} + 1U);
    }
    if (const char* v = envcfg::lookup_unrecorded("STRIX_XPORT_SMALL_SPIN"); v != nullptr && *v != '\0') {
        small_spin = SmallProgress::parse(v);
    }
    depth = static_cast<unsigned>(env_u64((std::string(Traits::kEnvironment) + "DEPTH").c_str(), depth, std::numeric_limits<unsigned>::max()));
    {   // Exchange row fold: messages of at most <ENV>FOLD rows may be folded by the progress thread (0 = off). The
        // default is the engine's measured crossover (Traits::kFoldRows), absent = off.
        std::uint64_t rows = 0;
        if constexpr (requires { Traits::kFoldRows; }) rows = Traits::kFoldRows;
        constexpr std::uint64_t row_bytes = static_cast<std::uint64_t>(Traits::kWidth) * sizeof(typename Traits::Payload);
        rows = env_u64((std::string(Traits::kEnvironment) + "FOLD").c_str(), rows,
                       std::numeric_limits<std::uint64_t>::max() / row_bytes);  // rows * row_bytes cannot wrap
        fold_capacity = std::min<std::size_t>(static_cast<std::size_t>(rows) * Traits::kWidth * sizeof(typename Traits::Payload), capacity);
    }
    if (const char* v = envcfg::lookup_unrecorded((std::string(Traits::kEnvironment) + "PUBLISH").c_str()); v != nullptr && *v != '\0') {
        const std::string s(v);
        if (s == "kernel") publish = Publish::kernel;
        else if (s == "write_value") publish = Publish::write_value;
        else throw std::invalid_argument("STRIX_GLMX_PUBLISH must be kernel or write_value");
    }
    if (const char* v = envcfg::lookup_unrecorded((std::string(Traits::kEnvironment) + "CRC").c_str()); v != nullptr && *v != '\0') {
        const std::string c(v);
        if (c == "0") crc = false;
        else if (c == "1") crc = true, crc_deferred = false;
        else if (c == "deferred") crc = true, crc_deferred = true;
        else throw std::invalid_argument("STRIX_GLMX_CRC must be 0, 1 or deferred");
    }
    auto memory = [](const char* name, Memory fallback) {
        const char* v = envcfg::lookup_unrecorded(name);
        if (v == nullptr || *v == '\0') return fallback;
        const std::string m(v);
        const int kind = Traits::memory_kind(m);
        if (kind >= 0) return static_cast<Memory>(kind);
        throw std::invalid_argument(std::string(name) + " must be " + Traits::kMemoryChoices);
    };
    tx_memory = memory((std::string(Traits::kEnvironment) + "TX_MEM").c_str(), tx_memory);
    rx_memory = memory((std::string(Traits::kEnvironment) + "RX_MEM").c_str(), rx_memory);
    if (const char* v = envcfg::lookup_unrecorded((std::string(Traits::kEnvironment) + "PROGRESS_CPU").c_str()); v != nullptr && *v != '\0') progress_cpu = std::atoi(v);
    if (const char* v = envcfg::lookup_unrecorded((std::string(Traits::kEnvironment) + "CRC_CPU").c_str()); v != nullptr && *v != '\0') crc_cpu = std::atoi(v);
    test_corrupt_sequence = env_u64((std::string(Traits::kEnvironment) + "TEST_CORRUPT").c_str(), test_corrupt_sequence);
    idle_spin_us = static_cast<unsigned>(env_u64((std::string(Traits::kEnvironment) + "IDLE_SPIN_US").c_str(), idle_spin_us,
                                                 std::numeric_limits<unsigned>::max()));
    timeout = std::chrono::milliseconds(env_u64((std::string(Traits::kEnvironment) + "TIMEOUT_MS").c_str(), static_cast<std::uint64_t>(timeout.count())));
}

template<class Traits>
Channel<Traits>::Channel(std::unique_ptr<dist::Transport> owned, Options options)
    : owned_(std::move(owned)), transport_(owned_.get()), options_(options) {
    init();
}

template<class Traits>
Channel<Traits>::Channel(dist::Transport& borrowed, Options options) : transport_(&borrowed), options_(options) { init(); }

template<class Traits>
void Channel<Traits>::init() {
    if (transport_ == nullptr) throw std::invalid_argument("glmxfer: no transport");
    run_ahead_jobs_.resize(options_.run_ahead_jobs);
    if (options_.rank > 1) throw std::invalid_argument("glmxfer: rank must be 0 or 1");
    // A deferred CRC releases the RX flag before the payload is checked: allowed only when the transport verified the
    // bytes already (USB4 integrity links, in-process). Over a raw stream every payload is checked before publication.
    // Both ranks agree: the transport's integrity mode is part of the pairing plan.
    deferred_declined_ = options_.crc && options_.crc_deferred && !transport_->verifies_delivery();
    options_.crc_deferred = payload_crc_after_publish(options_.crc, options_.crc_deferred, transport_->verifies_delivery());
    if (options_.capacity == 0 || options_.capacity > 0xFFFFFFFFULL) throw std::invalid_argument("glmxfer: capacity");
    if (options_.depth < 2 || options_.depth > 64) throw std::invalid_argument("glmxfer: depth must be 2..64");
    stride_ = (options_.capacity + sizeof(Trailer) + 4095) & ~std::size_t{4095};
    const std::size_t total = stride_ * options_.depth;
    const unsigned flags = hipHostMallocMapped | hipHostMallocCoherent;
    // A constructor that throws never runs ~Channel: whatever was allocated so far is released here.
    try {
    auto slots = [&](Memory m, std::byte** host, std::byte** dev, void** alloc, const char* what) {
        if (m != Memory::host_coherent) {
            hip_check(hipExtMallocWithFlags(alloc, total, m == Memory::device_fine ? hipDeviceMallocFinegrained : hipDeviceMallocUncached), what);
            *host = *dev = static_cast<std::byte*>(*alloc);
        } else {
            hip_check(hipHostMalloc(alloc, total, flags), what);
            *host = static_cast<std::byte*>(*alloc);
            hip_check(hipHostGetDevicePointer(reinterpret_cast<void**>(dev), *host, 0), what);
        }
    };
    slots(options_.tx_memory, &tx_host_, &tx_dev_, &tx_alloc_, "TX slots");
    slots(options_.rx_memory, &rx_host_, &rx_dev_, &rx_alloc_, "RX slots");
    hip_check(hipHostMalloc(reinterpret_cast<void**>(&flags_host_), 4096, flags), "flags");
    hip_check(hipHostGetDevicePointer(reinterpret_cast<void**>(&flags_dev_), flags_host_, 0), "flags");
    std::memset(tx_host_, 0, total);
    std::memset(rx_host_, 0, total);
    std::memset(flags_host_, 0, 4096);
    {  // device wait backstop: twice the host timeout in shader cycles at the peak clock (the host path, which releases the
       // flag with ~0 on a failure or its own timeout, always acts first)
        int dev = 0, khz = 0;
        if (hipGetDevice(&dev) == hipSuccess && hipDeviceGetAttribute(&khz, hipDeviceAttributeClockRate, dev) == hipSuccess && khz > 0)
            wait_budget_ = wait_budget_ticks(options_.timeout, static_cast<std::uint64_t>(khz));
    }
    hip_check(hipMalloc(reinterpret_cast<void**>(&counter_dev_), 64), "counter");
    hip_check(hipMemset(counter_dev_, 0, 64), "counter");
    hip_check(hipMalloc(reinterpret_cast<void**>(&gate_dev_), 64), "gate");
    hip_check(hipMemset(gate_dev_, 0, 64), "gate");
    if (options_.fold_capacity != 0) {
        fx_stride_ = (options_.fold_capacity + 4095) & ~std::size_t{4095};
        hip_check(hipHostMalloc(reinterpret_cast<void**>(&fx_host_), fx_stride_ * options_.depth, flags), "fold slots");
        hip_check(hipHostGetDevicePointer(reinterpret_cast<void**>(&fx_dev_), fx_host_, 0), "fold slots");
        std::memset(fx_host_, 0, fx_stride_ * options_.depth);
        folded_.assign(options_.depth, 0);
    }
    if (const char* v = envcfg::lookup_unrecorded((std::string(Traits::kEnvironment) + "RX_TRACE").c_str()); v != nullptr && *v != '\0') {
        rx_trace_path_ = v;
        rx_trace_.reserve(std::size_t{1} << 20);
    }
    if (options_.crc && options_.crc_deferred) crc_worker_ = std::make_unique<CrcWorker>(options_.crc_cpu);
    thread_ = std::thread([this] { run(); });
    if (options_.progress_cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(options_.progress_cpu, &set);
        pthread_setaffinity_np(thread_.native_handle(), sizeof(set), &set);
    }
    } catch (...) {
        crc_worker_.reset();
        release_buffers();
        throw;
    }
}

template<class Traits>
void Channel<Traits>::release_buffers() noexcept {
    if (fx_host_ != nullptr) (void)hipHostFree(fx_host_);
    (void)hipFree(gate_dev_);
    (void)hipHostFree(flags_host_);
    if (options_.rx_memory != Memory::host_coherent) (void)hipFree(rx_alloc_);
    else (void)hipHostFree(rx_alloc_);
    if (options_.tx_memory != Memory::host_coherent) (void)hipFree(tx_alloc_);
    else (void)hipHostFree(tx_alloc_);
    (void)hipFree(counter_dev_);
    fx_host_ = nullptr;
    gate_dev_ = nullptr;
    flags_host_ = nullptr;
    rx_alloc_ = tx_alloc_ = nullptr;
    counter_dev_ = nullptr;
}

template<class Traits>
Channel<Traits>::~Channel() {
    stop_ = true;
    if (done_.load() < posted_.load() && transport_ != nullptr) {
        try { fail("glmxfer: closing with exchanges in flight", pair::FailureReason::worker); } catch (...) {}
    }
    if (!run_ahead_jobs_.empty()) {
        run_ahead_wake_.signal();
    } else {
        std::lock_guard<std::mutex> g(mutex_);
        wake_.notify_all();
    }
    if (thread_.joinable()) thread_.join();
    crc_worker_.reset();
    bool retired = true;
    if (flags_host_ != nullptr) {
        __atomic_store_n(&flags_host_[kRxFlag], ~std::uint64_t{0}, __ATOMIC_RELEASE);  // release any waiting stream
        retired = stream_retired(options_.stream, Clock::now() + options_.timeout);
    }
    if (!rx_trace_path_.empty()) {
        if (std::FILE* f = std::fopen((rx_trace_path_ + "." + std::to_string(options_.rank)).c_str(), "w")) {
            for (const auto& r : rx_trace_)
                std::fprintf(f, "%llu %llu %llu %llu %llu %llu\n", static_cast<unsigned long long>(r.sequence),
                             static_cast<unsigned long long>(r.kind), static_cast<unsigned long long>(r.bytes),
                             static_cast<unsigned long long>(r.tx_seen_ns), static_cast<unsigned long long>(r.wire_done_ns),
                             static_cast<unsigned long long>(r.rx_published_ns));
            std::fclose(f);
        }
    }
    if (folds_ != 0) std::fprintf(stderr, "xport row_fold rank=%u folded=%llu of %llu exchanges\n", options_.rank,
                                  static_cast<unsigned long long>(folds_), static_cast<unsigned long long>(stats_.exchanges));
    if (retired && consumers_retired_) release_buffers();
    else std::fprintf(stderr, "xport rank %u: channel storage quarantined after stream retirement failed\n", options_.rank);
}

template<class Traits>
std::byte* Channel<Traits>::tx_slot(std::uint64_t sequence) const { return tx_host_ + ((sequence - 1) % options_.depth) * stride_; }
template<class Traits>
std::byte* Channel<Traits>::rx_slot(std::uint64_t sequence) const { return rx_host_ + ((sequence - 1) % options_.depth) * stride_; }

template<class Traits>
void* Channel<Traits>::tx() {
    require_run_ahead_slot();
    const std::uint64_t s = next_ + 1;
    if (s > received_ + options_.depth) throw std::logic_error("glmxfer: tx() of a sequence whose slot is still in use (recv() of s - depth missing)");
    tx_taken_ = s;
    return tx_dev_ + (tx_slot(s) - tx_host_);
}

template<class Traits>
ProducerTarget Channel<Traits>::producer_target() {
    return ProducerTarget{flags_dev_ + kTxFlag, counter_dev_, next_ + 1};
}

template<class Traits>
ProducerTarget Channel<Traits>::head_target() {
    return ProducerTarget{flags_dev_ + kHeadFlag, counter_dev_ + kHeadCounter, next_ + 1};
}

template<class Traits>
void Channel<Traits>::split_head(std::size_t head, Publish how) {
    check();
    require_run_ahead_slot();
    if (head == 0 || head >= options_.capacity) throw std::invalid_argument("glmxfer: split head outside 1..capacity-1");
    if (head_next_ != 0) throw std::logic_error("glmxfer: split_head() twice for one message");
    const std::uint64_t s = next_ + 1;
    if (how == Publish::kernel) {
        hipLaunchKernelGGL(publish_kernel, dim3(1), dim3(32), 0, options_.stream, flags_dev_ + kHeadFlag, s);
        hip_check(hipGetLastError(), "head publish kernel");
    } else if (how == Publish::write_value) {
        hip_check(hipStreamWriteValue64(options_.stream, flags_dev_ + kHeadFlag, s, 0), "head publish write");
    }
    head_next_ = head;
}

template<class Traits>
void Channel<Traits>::send(std::size_t bytes, const Tag& tag, Publish how) {
    check();
    require_run_ahead_slot();
    if (bytes == 0 || bytes > options_.capacity) throw std::invalid_argument("glmxfer: message size outside 1..capacity");
    const std::uint64_t s = next_ + 1;
    if (s > received_ + options_.depth) throw std::logic_error("glmxfer: send() of a sequence whose slot is still in use");
    // Validate the pending split / fold before anything is published: a rejected send changes no sequence or flag
    // (and drops the pending request, so the next send starts clean).
    if (head_next_ != 0 && head_next_ >= bytes) {
        head_next_ = 0;
        fold_next_ = RowFold::none;
        throw std::invalid_argument("glmxfer: split head not below the message size");
    }
    if (fold_next_ != RowFold::none && !can_fold(bytes)) {
        head_next_ = 0;
        fold_next_ = RowFold::none;
        throw std::invalid_argument("glmxfer: fold of a message outside the fold capacity");
    }
    if (how == Publish::kernel) {
        hipLaunchKernelGGL(publish_kernel, dim3(1), dim3(32), 0, options_.stream, flags_dev_ + kTxFlag, s);
        hip_check(hipGetLastError(), "publish kernel");
    } else if (how == Publish::write_value) {
        hip_check(hipStreamWriteValue64(options_.stream, flags_dev_ + kTxFlag, s, 0), "publish write");
    }
    next_ = s;
    tail_deferred_ = options_.crc && options_.crc_deferred && bytes > kInlineCrcMax;
    Job job{s, bytes, tag, false};
    if (head_next_ != 0) {
        job.head = head_next_;
        head_next_ = 0;
    }
    if (fold_next_ != RowFold::none) {
        job.fold = fold_next_;
        fold_next_ = RowFold::none;
    }
    if (!folded_.empty()) folded_[(s - 1) % options_.depth] = job.fold != RowFold::none ? 1 : 0;
    post(job);
}

template<class Traits>
void Channel<Traits>::require_run_ahead_slot() {
    if (!run_ahead_jobs_.empty() &&
        !dist::run_ahead_slot_available(jobs_posted_, done_.load(std::memory_order_acquire), run_ahead_jobs_.size()))
        fail("xport: decode exceeded its reserved run-ahead job count", pair::FailureReason::worker);
}

template<class Traits>
void Channel<Traits>::post(const Job& job) {
    if (run_ahead_jobs_.empty()) {
        const auto room = [&] { return jobs_posted_ - done_.load(std::memory_order_acquire) < kQueue; };
        if (!room()) slot_wait_.measure(static_cast<std::uint32_t>(job.tag.kind), [&] {
            if (!dist::wait_until(Clock::now() + options_.timeout, room, [&] { check(); return false; },
                                  [] { _mm_pause(); }))
                fail("glmxfer: job queue timed out", pair::FailureReason::deadline);
        });
    } else {
        require_run_ahead_slot();
    }
    job_at(jobs_posted_) = job;
    ++jobs_posted_;
    posted_.store(jobs_posted_, std::memory_order_seq_cst);
    if (!run_ahead_jobs_.empty()) {
        run_ahead_wake_.signal();
    } else if (sleeping_.load(std::memory_order_seq_cst)) {
        std::lock_guard<std::mutex> g(mutex_);
        wake_.notify_one();
    }
}

template<class Traits>
void Channel<Traits>::send_copy(const void* local, std::size_t bytes, const Tag& tag) {
    auto* dst = static_cast<std::byte*>(tx());
    const unsigned blocks = static_cast<unsigned>(std::clamp<std::size_t>((bytes + 16 * kCopyThreads - 1) / (16 * kCopyThreads), 1, 64));
    hipLaunchKernelGGL(copy_publish_kernel, dim3(blocks), dim3(kCopyThreads), 0, options_.stream, dst,
                       static_cast<const std::byte*>(local), bytes, producer_target());
    hip_check(hipGetLastError(), "copy kernel");
    send(bytes, tag, Publish::producer);
}

template<class Traits>
void Channel<Traits>::exchange_host(const void* local, void* remote, std::size_t bytes, const Tag& tag,
                                    HostOrdering ordering) {
    check();
    require_run_ahead_slot();
    if (!local || !remote || bytes == 0 || bytes > options_.capacity)
        throw std::invalid_argument("xport: host exchange payload outside 1..capacity");
    if (head_next_ != 0 || fold_next_ != RowFold::none)
        throw std::logic_error("xport: split_head() / fold_next() before exchange_host() (host messages are one plain frame)");
    if (received_ != next_) throw std::logic_error("xport: exchange_host() with an earlier message not received");
    const std::uint64_t s = next_ + 1;
    if (ordering == HostOrdering::stream) {
        hip_check(hipStreamWriteValue64(options_.stream, flags_dev_ + kTxFlag, s, 0), "direct host producer ready");
        next_ = s;
        tail_deferred_ = false;  // a CRC worker must never retain borrowed host spans
        if (!folded_.empty()) folded_[(s - 1) % options_.depth] = 0;
        post(Job{s, bytes, tag, false, static_cast<const std::byte*>(local), static_cast<std::byte*>(remote)});
        (void)recv();
        return;
    }
    // After the stream drains no GPU work writes the TX flag any more (the CPU may publish the next sequence itself)
    // and every recv() wait enqueued so far was satisfied (slot s - depth is free).
    hip_check(hipStreamSynchronize(options_.stream), "host exchange: stream drain");
    check();
    std::byte* tx = tx_slot(s);
    if (options_.tx_memory == Memory::host_coherent) std::memcpy(tx, local, bytes);
    else hip_check(hipMemcpy(tx, local, bytes, hipMemcpyHostToDevice), "host exchange: TX slot");
    next_ = s;
    tail_deferred_ = options_.crc && options_.crc_deferred && bytes > kInlineCrcMax;
    if (!folded_.empty()) folded_[(s - 1) % options_.depth] = 0;
    __atomic_store_n(&flags_host_[kTxFlag], s, __ATOMIC_RELEASE);
    post(Job{s, bytes, tag, false});
    // A failure releases the RX flag with ~0 and cancels the host wait.
    if (!wait_host_flag(flags_host_, kRxFlag, s, Clock::now() + options_.timeout, [&] { return failed_.load(std::memory_order_acquire); })) {
        fail("xport: host exchange of sequence " + std::to_string(s) + " not answered within the timeout", pair::FailureReason::deadline);
    }
    check();
    received_ = s;
    last_local_ = tx_dev_ + (tx - tx_host_);
    last_folded_ = nullptr;
    if (tail_deferred_) drain();  // a deferred payload CRC travels in the seal and is checked before the bytes are used
    const std::byte* rx = rx_slot(s);
    if (options_.rx_memory == Memory::host_coherent) std::memcpy(remote, rx, bytes);
    else hip_check(hipMemcpy(remote, rx, bytes, hipMemcpyDeviceToHost), "host exchange: RX slot");
}

template<class Traits>
void argmax_exchange(Channel<Traits>& x, const float* logits, unsigned rows, unsigned vn, unsigned ld, std::uint32_t id0, std::uint64_t step,
                     std::uint32_t* out_ids) {
    if (rows == 0 || vn == 0 || ld < vn) throw std::invalid_argument("glmxfer argmax: bad shape");
    auto* tx = static_cast<std::uint32_t*>(x.tx());
    const hipStream_t s = x.options().stream;
    hipLaunchKernelGGL(argmax_candidate_kernel, dim3(rows), dim3(kArgThreads), 0, s, logits, vn, ld, id0, tx, x.producer_target());
    hip_check(hipGetLastError(), "argmax candidate kernel");
    x.send(std::size_t{rows} * 8, typename Traits::Tag{Traits::Kind::argmax, Traits::kHeadLayer, step}, Publish::producer);
    const auto* peer = static_cast<const std::uint32_t*>(x.recv());
    const auto* local = static_cast<const std::uint32_t*>(x.last_local());
    const bool r0 = x.options().rank == 0;
    hipLaunchKernelGGL(argmax_pick_kernel, dim3((rows + 63) / 64), dim3(64), 0, s, r0 ? local : peer, r0 ? peer : local, rows, out_ids);
    hip_check(hipGetLastError(), "argmax pick kernel");
}

template<class Traits>
const void* Channel<Traits>::recv() {
    const std::uint64_t s = received_ + 1;
    if (s > next_) throw std::logic_error("glmxfer: recv() without a matching send()");
    hip_check(hipStreamWaitValue64(options_.stream, flags_dev_ + kRxFlag, s, hipStreamWaitValueGte, ~std::uint64_t{0}),
              "wait for the peer's message");
    received_ = s;
    last_local_ = tx_dev_ + (tx_slot(s) - tx_host_);
    last_folded_ = !folded_.empty() && folded_[(s - 1) % options_.depth] != 0 ? fx_dev_ + ((s - 1) % options_.depth) * fx_stride_ : nullptr;
    return rx_dev_ + (rx_slot(s) - rx_host_);
}

template<class Traits>
RxView Channel<Traits>::recv_view() {
    const std::uint64_t s = received_ + 1;
    if (s > next_) throw std::logic_error("glmxfer: recv_view() without a matching send()");
    check();
    if (wait_budget_ == 0) fail("glmxfer: no device wait budget", pair::FailureReason::deadline);
    received_ = s;
    last_local_ = tx_dev_ + (tx_slot(s) - tx_host_);
    last_folded_ = !folded_.empty() && folded_[(s - 1) % options_.depth] != 0 ? fx_dev_ + ((s - 1) % options_.depth) * fx_stride_ : nullptr;
    return RxView{rx_dev_ + (rx_slot(s) - rx_host_), flags_dev_ + kRxFlag, s, gate_dev_, flags_dev_ + kAbortWord, wait_budget_};
}

template<class Traits>
void Channel<Traits>::drain() {
    if (tail_deferred_) {  // the last payload's CRC has not travelled yet: one host-only seal message (both ranks)
        tail_deferred_ = false;
        post(Job{next_, 0, Tag{Kind::control, 0xFFFFFFFFU, 0}, true});
    }
    const auto posted = posted_.load(std::memory_order_acquire);
    const auto failed = [&] { return failed_.load(std::memory_order_acquire); };
    if (!dist::wait_until(Clock::now() + options_.timeout, [&] { return done_.load(std::memory_order_acquire) >= posted; },
                          failed, [] { _mm_pause(); }) && !failed())
        fail("glmxfer: drain: exchanges still in flight after the deadline", pair::FailureReason::deadline);
    check();
}

template<class Traits>
void Channel<Traits>::check() const {
    if (flags_host_ != nullptr) {
        const std::uint64_t aborted = __atomic_load_n(&flags_host_[kAbortWord], __ATOMIC_ACQUIRE);
        if (aborted != 0)
            fail("glmxfer: device wait for message " + std::to_string(aborted) + " ran out of its budget",
                 pair::FailureReason::deadline);
    }
    if (!failed_.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> g(failure_mutex_);
    throw std::runtime_error("glmxfer: exchange failed: " + failure_);
}

template<class Traits>
Stats Channel<Traits>::stats() const { return stats_; }

template<class Traits>
std::string Channel<Traits>::name() const {
    const char* pub = options_.publish == Publish::kernel ? "kernel" : options_.publish == Publish::write_value ? "write_value" : "producer";
    return "glmxfer(" + transport_->name() + ", depth " + std::to_string(options_.depth) + ", publish " + pub +
           ", crc " + Traits::crc_description(options_.crc, options_.crc_deferred) +
           (deferred_declined_ ? " (deferred declined: the transport does not verify delivery)" : "") +
           (run_ahead_jobs_.empty() ? "" : ", run-ahead") + ")";
}

template<class Traits>
void Channel<Traits>::fail(const std::string& why, pair::FailureReason reason) const {
    bool first = false;
    {
        std::lock_guard<std::mutex> g(failure_mutex_);
        first = remember_first_failure(failure_, why);
    }
    if (first) {
        failed_.store(true, std::memory_order_release);
        __atomic_store_n(&flags_host_[kRxFlag], ~std::uint64_t{0}, __ATOMIC_RELEASE);
        try { transport_->abort_pair({options_.rank, reason}, why); } catch (...) {}
        log_failure(failure_, options_.rank);
    }
    throw std::runtime_error(why);
}

template<class Traits>
void Channel<Traits>::process(const Job& job, const Job& previous_job) {
    const auto t0 = Clock::now();
    const auto deadline = t0 + options_.timeout;
    const auto stopped = [&] {
        return stop_.load(std::memory_order_relaxed) || failed_.load(std::memory_order_acquire) ||
               __atomic_load_n(&flags_host_[kAbortWord], __ATOMIC_ACQUIRE) != 0;
    };
    const auto wait_flag = [&](std::size_t index, const char* what) {
        if (wait_host_flag(flags_host_, index, job.sequence, deadline, stopped)) return;
        if (stopped()) fail(std::string("glmxfer: stopped while waiting for a ") + what);
        // Only the local timeout path reads these mapped coherent words. Do not
        // touch device-only counter/gate allocations or synchronize HIP here.
        // Capture before fail() releases RX with the all-ones sentinel.
        const auto describe = [](const Job& j) {
            return TimeoutJob{j.sequence, static_cast<std::uint64_t>(j.tag.kind),
                j.tag.layer, j.tag.step, j.bytes, j.head, j.seal};
        };
        const ProducerTimeout snapshot{
            __atomic_load_n(&flags_host_[kTxFlag], __ATOMIC_ACQUIRE),
            __atomic_load_n(&flags_host_[kRxFlag], __ATOMIC_ACQUIRE),
            __atomic_load_n(&flags_host_[kHeadFlag], __ATOMIC_ACQUIRE),
            __atomic_load_n(&flags_host_[kAbortWord], __ATOMIC_ACQUIRE),
            posted_.load(std::memory_order_acquire), done_.load(std::memory_order_acquire),
            describe(job), previous_job.sequence == 0 ? TimeoutJob{} : describe(previous_job)};
        fail(std::string("glmxfer: ") + what + " of sequence " + std::to_string(job.sequence) +
             " not published within the timeout" + producer_timeout_details(snapshot), pair::FailureReason::deadline);
    };
    // Split-producer frame: the head moves (no trailer) while the GPU still produces the tail. Plain bytes of the same
    // stream, so the peer's head lands in the same RX bytes as in the one-frame form; nothing is released before the
    // tail's identity / CRC checks below.
    Clock::time_point h1{};
    if (job.head != 0) {
        wait_flag(kHeadFlag, "head producer");
        const auto h0 = Clock::now();
        try {
            peer_wait_.measure(static_cast<std::uint32_t>(job.tag.kind), [&] {
                transport_->exchange(std::span<const std::byte>(tx_slot(job.sequence), job.head),
                                     std::span<std::byte>(rx_slot(job.sequence), job.head));
            });
        } catch (const std::exception& e) {
            fail(std::string("glmxfer: transport (head): ") + e.what());
        }
        h1 = Clock::now();
        stats_.splits += 1;
        stats_.head_wire += seconds(h0, h1);
    }
    if (!job.seal) wait_flag(kTxFlag, "producer");
    const auto t1 = Clock::now();
    if (job.head != 0) stats_.tail_wait += seconds(h1, t1);
    const std::byte* tx = job.direct_tx ? job.direct_tx : (job.seal ? seal_tx_ : tx_slot(job.sequence));
    std::byte* rx = job.direct_rx ? job.direct_rx : (job.seal ? seal_rx_ : rx_slot(job.sequence));
    const bool deferred = !job.direct_tx && options_.crc && options_.crc_deferred && job.bytes > kInlineCrcMax;
    std::uint64_t tx_ticket = 0;
    const auto submit_crc = [&](const std::byte* data) {
        const auto ticket = crc_worker_->submit(data, job.bytes, deadline, stopped);
        if (!ticket) fail("glmxfer: CRC submission stopped or timed out", pair::FailureReason::deadline);
        return ticket;
    };
    const auto finish_crc = [&](std::uint64_t ticket) {
        const auto crc = crc_worker_->wait(ticket, deadline, stopped);
        if (!crc) fail("glmxfer: CRC completion stopped or timed out", pair::FailureReason::deadline);
        return *crc;
    };
    if (deferred) tx_ticket = submit_crc(tx);  // overlaps the wire below
    auto t = make_trailer<Traits>(job.tag, options_.epoch, options_.plan, job.sequence,
        job.bytes, options_.rank, deferred,
        !deferred && options_.crc ? dist::crc32c(std::span<const std::byte>(tx, job.bytes)) : 0U,
        prev_deferred_, prev_tx_crc_);
    if (job.head != 0) t.flags |= kTrailerSplit;
    Trailer p;
    try {
        peer_wait_.measure(static_cast<std::uint32_t>(job.tag.kind), [&] {
            if (job.direct_rx) exchange_frame_direct(*transport_, tx, rx, job.bytes, t, p);
            else exchange_frame(*transport_, (job.seal ? seal_tx_ : tx_slot(job.sequence)) + job.head, rx + job.head,
                                job.bytes - job.head, t);
        });
    } catch (const std::exception& e) {
        fail(std::string("glmxfer: transport: ") + e.what());
    }
    const auto t2 = Clock::now();
    if (!job.seal && job.sequence == options_.test_corrupt_sequence && job.bytes > 0) rx[0] ^= std::byte{1};
    if (!job.direct_rx) std::memcpy(&p, rx + job.bytes, sizeof(p));
    if (p.magic != kTrailerMagic || p.epoch != t.epoch || p.plan != t.plan || p.sequence != t.sequence || p.step != t.step ||
        p.bytes != t.bytes || p.kind != t.kind || p.layer != t.layer || p.rank != 1U - options_.rank || p.flags != t.flags)
        fail("glmxfer: peer message identity differs at sequence " + std::to_string(job.sequence) + " (peer seq " +
             std::to_string(p.sequence) + " kind " + std::to_string(p.kind) + " layer " + std::to_string(p.layer) + " bytes " +
             std::to_string(p.bytes) + ")");
    if (prev_deferred_ && p.prev_crc32c != finish_crc(prev_rx_ticket_))
        fail("glmxfer: payload CRC mismatch at sequence " + std::to_string(prev_sequence_) + " (deferred check)");
    if (options_.crc && !deferred && p.crc32c != dist::crc32c(std::span<const std::byte>(rx, job.bytes)))
        fail("glmxfer: payload CRC mismatch at sequence " + std::to_string(job.sequence));
    if (deferred) prev_tx_crc_ = finish_crc(tx_ticket);  // TX slot fully read before the stream may reuse it
    prev_deferred_ = deferred;
    if (job.seal) return;
    if (job.fold != RowFold::none) {  // rank 0's partial first on both ranks; the consumer reads it only after the flag
        ++folds_;
        fold_rows(job.fold, fx_host_ + ((job.sequence - 1) % options_.depth) * fx_stride_, options_.rank == 0 ? tx : rx,
                  options_.rank == 0 ? rx : tx, job.bytes);
    }
    if (stopped()) fail("glmxfer: cancelled before RX publication", pair::FailureReason::worker);
    auto previous = __atomic_load_n(&flags_host_[kRxFlag], __ATOMIC_RELAXED);
    // A caller-side deadline can release the waiting stream at the same time as this worker finishes.
    if (previous == ~std::uint64_t{0} ||
        !__atomic_compare_exchange_n(&flags_host_[kRxFlag], &previous, job.sequence, false, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) return;
    if (deferred) {
        prev_rx_ticket_ = submit_crc(rx);  // after the release: off the critical path
        prev_sequence_ = job.sequence;
    }
    const auto t3 = Clock::now();
    stats_.exchanges += 1;
    stats_.bytes += job.bytes;
    stats_.producer_wait += seconds(t0, t1);
    stats_.wire += seconds(t1, t2);
    stats_.check += seconds(t2, t3);
    if (!rx_trace_path_.empty() && rx_trace_.size() < rx_trace_.capacity()) {
        auto ns = [](Clock::time_point t) {
            return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count());
        };
        rx_trace_.push_back(RxTrace{job.sequence, static_cast<std::uint64_t>(job.tag.kind), job.bytes, ns(t1), ns(t2), ns(t3)});
    }
}

template<class Traits>
void Channel<Traits>::run() {
    auto last = Clock::now();
    const auto idle = std::chrono::microseconds(options_.idle_spin_us);
    Job previous_job{};
    try {
        while (!stop_.load(std::memory_order_relaxed)) {
            const std::uint64_t d = done_.load(std::memory_order_relaxed);
            if (d < posted_.load(std::memory_order_acquire)) {
                const auto& job = job_at(d);
                // Capture before publishing done_: the producer may then reuse this slot.
                const bool small = options_.small_spin && !job.seal &&
                    SmallProgress::eligible(job.bytes + sizeof(typename Traits::Trailer));
                process(job, previous_job);
                // Copy before done_ allows the submitting thread to reuse the slot.
                previous_job = job;
                done_.store(d + 1, std::memory_order_release);
                last = Clock::now();
                if (small) {
                    spin_small_mailbox([&] {
                        return stop_.load(std::memory_order_relaxed) ||
                            done_.load(std::memory_order_relaxed) < posted_.load(std::memory_order_acquire);
                    }, [] { _mm_pause(); }, std::min(idle, SmallProgress::mailbox_spin));
                    last = Clock::now() - idle; // budget exhausted, or a job is already in the mailbox
                }
                continue;
            }
            if (Clock::now() - last < idle) {
                _mm_pause();
                continue;
            }
            if (!run_ahead_jobs_.empty()) {
                const auto epoch = run_ahead_wake_.snapshot();
                if (!stop_.load(std::memory_order_acquire) &&
                    done_.load(std::memory_order_relaxed) >= posted_.load(std::memory_order_acquire))
                    run_ahead_wake_.wait(epoch);
                last = Clock::now();
                continue;
            }
            std::unique_lock<std::mutex> lock(mutex_);
            sleeping_.store(true, std::memory_order_seq_cst);
            wake_.wait(lock, [&] { return stop_.load() || done_.load() < posted_.load(std::memory_order_seq_cst); });
            sleeping_.store(false, std::memory_order_seq_cst);
            last = Clock::now();
        }
    } catch (const std::exception& e) {
        if (!failed_.load(std::memory_order_acquire))
            try { fail(e.what(), pair::FailureReason::worker); } catch (...) {}
    }
}

}  // namespace strix::xport
