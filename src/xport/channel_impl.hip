// Template implementation; included by each engine instantiation TU.
#include "channel_hip.hpp"
#include "strix/pinned_host.hpp"
#include "strix/dist/deadline.hpp"
#include "channel_publish_hip.hpp"
#include "wire.hpp"
#include "small_progress.hpp"
#include "failure_log.hpp"
#include "stream_retirement.hpp"
#include "zero_copy_grant.hpp"
#include "strix/xport/irq_cpu_avoid.hpp"
#include "../dist/worker_affinity.hpp"
#include "strix/env_flags.hpp"
#include "strix/hip/arch.hpp"
#include "strix/hip_argmax_core.hpp"
#include "strix/pair/replicated_state.hpp"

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
// u64 index in mapped flags of the first word of the replay ring (strix/dist/replay_ring.hpp): the sequence bases of
// kReplayRingEpochs epochs at 32, 40, 48 and 56, each on its own coherent line, below the first free word (64).
constexpr std::size_t kReplayBase = 32;
static_assert(dist::replay_ring_word(kReplayBase, dist::kReplayRingEpochs - 1U) < 64);
constexpr std::size_t kDeviceReplayBase = 1;   // second word in the device-only gate allocation
constexpr std::size_t kDeviceReplayEpoch = 2;  // third word: rounds launched on the stream (the ring word to load)

std::uint64_t clock_ns(std::chrono::steady_clock::time_point moment) {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(moment.time_since_epoch()).count());
}
constexpr std::size_t kHeadCounter = 8;  // unsigned index in counter_dev_ (64 bytes): the head producer's own counter

__global__ void publish_kernel(ProducerTarget target) {
    if (threadIdx.x == 0) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
        __hip_atomic_store(target.flag, pair::device_sequence(target.sequence, target.sequence_base),
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// First node of every recorded round, one thread: this launch's base comes from the ring word of the device's own
// epoch count, so the recorded node is the same for every epoch and the host may already have published the bases
// of later epochs in the other words.
__global__ void load_replay_base(std::uint64_t* device_base, std::uint64_t* device_epoch, const std::uint64_t* mapped_ring) {
    acquire_replay_base(device_base, device_epoch, mapped_ring);
}

constexpr unsigned kArgThreads = 1024;
constexpr unsigned kArgSplitThreads = 256;
constexpr unsigned kArgSplitMinElems = 2048;
struct ArgmaxPartial {
    float value;
    std::uint32_t id;
    std::uint32_t bad;
    std::uint32_t pad;
};
static_assert(sizeof(ArgmaxPartial) == 16U);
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

// Multi-block fan-out per row for small row counts (notably rows == 1 TP2 decode) and large vocabularies:
// grid (splits, rows), block kArgSplitThreads. Each block reduces its strided slice with the exact same
// associative/commutative `better` total order and finite flag, writes one ArgmaxPartial, and the single
// finalizing block per row reduces the `splits` partials, writes the row's (value, id) to `tx`, and participates
// in `publish(target, rows)`.
[[maybe_unused]] __global__ __launch_bounds__(kArgSplitThreads) void argmax_split_candidate_kernel(
    const float* logits, unsigned vn, unsigned ld, std::uint32_t id0, std::uint32_t* tx,
    ArgmaxPartial* partials, unsigned* row_counters, ProducerTarget target) {
    struct Best {
        float value;
        std::uint32_t id;
    };
    __shared__ Best sb[kArgSplitThreads];
    __shared__ unsigned bad;
    __shared__ unsigned is_last;
    const unsigned t = threadIdx.x;
    const unsigned split = blockIdx.x;
    const unsigned splits = gridDim.x;
    const unsigned row = blockIdx.y;
    const unsigned rows = gridDim.y;
    if (t == 0U) bad = 0U;
    __syncthreads();
    const float* l = logits + static_cast<std::size_t>(row) * ld;
    float bv = -__builtin_inff();
    std::uint32_t bi = 0xFFFFFFFFU;
    bool finite = true;
    const unsigned stride = splits * kArgSplitThreads;
    for (unsigned j = split * kArgSplitThreads + t; j < vn; j += stride) {
        const float v = l[j];
        finite &= __builtin_isfinite(v);
        if (better(v, j, bv, bi)) {
            bv = v;
            bi = j;
        }
    }
    if (!finite) atomicOr(&bad, 1U);
    const Best best = strix::argmax::block_reduce<kArgSplitThreads>(
        sb, t, Best{bv, bi}, [](const Best& a, const Best& b) { return better(b.value, b.id, a.value, a.id) ? b : a; });
    if (t == 0U) {
        partials[static_cast<std::size_t>(row) * splits + split] = ArgmaxPartial{best.value, best.id, bad, 0U};
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (t == 0U) {
        const unsigned done = __hip_atomic_fetch_add(&row_counters[row], 1U, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT) + 1U;
        if (done == splits) {
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            __hip_atomic_store(&row_counters[row], 0U, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            is_last = 1U;
        } else {
            is_last = 0U;
        }
    }
    __syncthreads();
    if (is_last == 0U) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    if (t == 0U) bad = 0U;
    __syncthreads();
    float fbv = -__builtin_inff();
    std::uint32_t fbi = 0xFFFFFFFFU;
    unsigned fbad = 0U;
    if (t < splits) {
        const ArgmaxPartial p = partials[static_cast<std::size_t>(row) * splits + t];
        fbv = p.value;
        fbi = p.id;
        fbad = p.bad;
    }
    if (fbad != 0U) atomicOr(&bad, 1U);
    const Best final_best = strix::argmax::block_reduce<kArgSplitThreads>(
        sb, t, Best{fbv, fbi}, [](const Best& a, const Best& b) { return better(b.value, b.id, a.value, a.id) ? b : a; });
    if (t == 0U) {
        tx[2U * row] = __float_as_uint(final_best.value);
        tx[2U * row + 1U] = bad != 0U || final_best.id == 0xFFFFFFFFU ? 0xFFFFFFFFU : id0 + final_best.id;
    }
    publish(target, rows);
}

[[maybe_unused]] __global__ void argmax_pick_kernel(RxView view, const std::uint32_t* c0, const std::uint32_t* c1,
                                                    unsigned rows, std::uint32_t* out) {
    wait_view(view);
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
        try { if (cpu >= 0) dist::pin_worker(thread_, cpu); }
        catch (...) { stop_ = true; thread_.join(); throw; }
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
        // Room for every epoch of the replay ring (two may be in flight) with its seal.
        if (dist::hip_run_ahead_enabled())
            run_ahead_jobs = std::max({kChannelHostJobs, 2U * std::size_t{Traits::Schedule::kPerStep} + 1U,
                                       dist::replay_job_capacity(std::size_t{Traits::Schedule::kPerStep})});
    }
    // Unset keeps the binding's value ("auto" once its Traits declare it); resolved below, after eager_bytes.
    auto small_default = small_spin ? SmallProgressPolicy::Mode::on : SmallProgressPolicy::Mode::off;
    if constexpr (requires { Traits::kSmallProgress; }) small_default = Traits::kSmallProgress;
    const auto small_policy = SmallProgressPolicy::resolve(envcfg::lookup_unrecorded("STRIX_XPORT_SMALL_SPIN"), small_default);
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
    progress_cpu = envcfg::number<int>((std::string(Traits::kEnvironment) + "PROGRESS_CPU").c_str(), progress_cpu, -1, CPU_SETSIZE - 1);
    crc_cpu = envcfg::number<int>((std::string(Traits::kEnvironment) + "CRC_CPU").c_str(), crc_cpu, -1, CPU_SETSIZE - 1);
    test_corrupt_sequence = env_u64((std::string(Traits::kEnvironment) + "TEST_CORRUPT").c_str(), test_corrupt_sequence);
    eager_bytes = static_cast<std::size_t>(env_u64((std::string(Traits::kEnvironment) + "EAGER").c_str(), eager_bytes,
                                                   std::uint64_t{1} << 20U));
    small_spin = small_policy.on(eager_bytes);
    busy_telemetry = env_u64((std::string(Traits::kEnvironment) + "BUSY").c_str(), busy_telemetry ? 1U : 0U, 1U) != 0;
    idle_spin_us = static_cast<unsigned>(env_u64((std::string(Traits::kEnvironment) + "IDLE_SPIN_US").c_str(), idle_spin_us,
                                                 std::numeric_limits<unsigned>::max()));
    timeout = std::chrono::milliseconds(env_u64((std::string(Traits::kEnvironment) + "TIMEOUT_MS").c_str(),
                                               static_cast<std::uint64_t>(timeout.count()), static_cast<std::uint64_t>(dist::max_wait_ms.count())));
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
    options_.plan = pair::replicated_state_plan(options_.plan, options_.replicated_state_check);
    if (options_.replicated_state_check) options_.run_ahead_jobs = 0;
    run_ahead_jobs_.resize(options_.run_ahead_jobs);
    if (options_.rank > 1) throw std::invalid_argument("glmxfer: rank must be 0 or 1");
    if (options_.timeout.count() <= 0 || options_.timeout > dist::max_wait_ms)
        throw std::invalid_argument("xport: invalid timeout");
    if (options_.progress_cpu < -1 || options_.progress_cpu >= CPU_SETSIZE ||
        options_.crc_cpu < -1 || options_.crc_cpu >= CPU_SETSIZE)
        throw std::invalid_argument("xport: invalid worker CPU");
    if (envcfg::flag("STRIX_DIST_IRQ_AVOID", false)) {
        auto requested = [](const char* suffix, int cpu) -> std::optional<int> {
            const auto key = std::string(Traits::kEnvironment) + suffix;
            const char* value = envcfg::lookup_unrecorded(key.c_str());
            if (cpu >= 0 || (value && *value)) return cpu;
            return std::nullopt;
        };
        const auto placement = irq_worker_placement(requested("PROGRESS_CPU", options_.progress_cpu),
                                                    requested("CRC_CPU", options_.crc_cpu));
        options_.progress_cpu = placement.progress;
        options_.crc_cpu = placement.crc;
    }
    busy_link_ = BusyLink(options_.busy_telemetry);
    // A deferred CRC releases the RX flag before the payload is checked: allowed only when the transport verified the
    // bytes already (USB4 integrity links, in-process). Over a raw stream every payload is checked before publication.
    // Both ranks agree: the transport's integrity mode is part of the pairing plan.
    deferred_declined_ = options_.crc && options_.crc_deferred && !transport_->verifies_delivery();
    options_.crc_deferred = payload_crc_after_publish(options_.crc, options_.crc_deferred, transport_->verifies_delivery());
    if (options_.capacity == 0 || options_.capacity > 0xFFFFFFFFULL) throw std::invalid_argument("glmxfer: capacity");
    if (options_.depth < 2 || options_.depth > 64) throw std::invalid_argument("glmxfer: depth must be 2..64");
    stride_ = (options_.capacity + sizeof(Trailer) + 4095) & ~std::size_t{4095};
    // Zero-copy: on a direct-capable transport, for a channel that allows it (ChannelOptions::zero_copy; <ENV>DIRECT=0
    // declines), the host-coherent slots come from pages the NIC can pin, with one spare slot (see ChannelOptions).
    // register_direct is collective: both ranks take part whenever the transport and the channel allow zero-copy
    // (the same on both: the transport's handshake checks its own setting), and a rank whose <ENV>DIRECT=0 declines
    // inside it, so both decline together instead of one rank waiting in an exchange the other never joins.
    const bool direct_collective = options_.zero_copy && transport_->direct_capable() &&
                                   options_.tx_memory == Memory::host_coherent && options_.rx_memory == Memory::host_coherent;
    direct_slots_ = direct_collective && env_u64((std::string(Traits::kEnvironment) + "DIRECT").c_str(), 1U, 1U) != 0;
    slots_ = physical_slot_count(options_.depth, direct_slots_);
    const std::size_t total = stride_ * slots_;
    const unsigned flags = hipHostMallocMapped | hipHostMallocCoherent;
    // A constructor that throws never runs ~Channel: whatever was allocated so far is released here.
    try {
    auto slots = [&](Memory m, std::byte** host, std::byte** dev, void** alloc, const char* what) {
        if (m == Memory::host_coherent && direct_slots_) {
            hip_check(strix::host_pin::allocate_io(alloc, total, flags), what);
            *host = static_cast<std::byte*>(*alloc);
            hip_check(hipHostGetDevicePointer(reinterpret_cast<void**>(dev), *host, 0), what);
        } else if (m != Memory::host_coherent) {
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
        if (hipGetDevice(&dev) == hipSuccess) {
            if (hipDeviceGetAttribute(&khz, hipDeviceAttributeClockRate, dev) == hipSuccess && khz > 0)
                wait_budget_ = wait_budget_ticks(options_.timeout, static_cast<std::uint64_t>(khz));
            hipDeviceProp_t prop{};
            if (hipGetDeviceProperties(&prop, dev) == hipSuccess && prop.multiProcessorCount > 0) {
                const auto mp = static_cast<unsigned>(prop.multiProcessorCount);
                const auto units = strix::hip::arch::processor_units_from(prop.gcnArchName, mp);
                const unsigned cus = units.compute_units != 0U ? units.compute_units : mp;
                argmax_target_blocks_ = std::clamp(cus, 1U, kArgmaxMaxSplits);
            }
        }
    }
    hip_check(hipMalloc(reinterpret_cast<void**>(&counter_dev_), 64), "counter");
    hip_check(hipMemset(counter_dev_, 0, 64), "counter");
    hip_check(hipMalloc(reinterpret_cast<void**>(&gate_dev_), 64), "gate");
    hip_check(hipMemset(gate_dev_, 0, 64), "gate");
    constexpr std::size_t kArgmaxScratchBytes =
        static_cast<std::size_t>(kArgmaxMaxSplits) * sizeof(ArgmaxPartial) +
        static_cast<std::size_t>(kArgmaxSplitMaxRows) * sizeof(unsigned);
    hip_check(hipMalloc(reinterpret_cast<void**>(&argmax_scratch_dev_), kArgmaxScratchBytes), "argmax scratch");
    hip_check(hipMemset(argmax_scratch_dev_, 0, kArgmaxScratchBytes), "argmax scratch");
    hip_check(hipStreamSynchronize(nullptr), "initialize channel counter and gate");
    if (options_.fold_capacity != 0) {
        fx_stride_ = (options_.fold_capacity + 4095) & ~std::size_t{4095};
        hip_check(hipHostMalloc(reinterpret_cast<void**>(&fx_host_), fx_stride_ * slots_, flags), "fold slots");
        hip_check(hipHostGetDevicePointer(reinterpret_cast<void**>(&fx_dev_), fx_host_, 0), "fold slots");
        std::memset(fx_host_, 0, fx_stride_ * slots_);
        folded_.assign(slots_, 0);
    }
    if (const char* v = envcfg::lookup_unrecorded((std::string(Traits::kEnvironment) + "RX_TRACE").c_str()); v != nullptr && *v != '\0') {
        rx_trace_path_ = v;
        rx_trace_.reserve(std::size_t{1} << 20);
    }
    if (options_.crc && options_.crc_deferred) crc_worker_ = std::make_unique<CrcWorker>(options_.crc_cpu);
    // Collective (both ranks construct the pair's channel at the same point), before the progress thread exists.
    if (direct_slots_)
        direct_id_ = transport_->register_direct(std::span<const std::byte>(tx_host_, total), std::span<std::byte>(rx_host_, total));
    else if (direct_collective)
        (void)transport_->register_direct({}, {});  // this rank declines; the peer learns it in the same exchange
    thread_ = std::thread([this] { run(); });
    if (options_.progress_cpu >= 0) dist::pin_worker(thread_, options_.progress_cpu);
    } catch (...) {
        if (thread_.joinable()) {
            { std::lock_guard lock(mutex_); stop_ = true; }
            wake_.notify_all();
            run_ahead_wake_.signal();
            thread_.join();
        }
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
    else if (direct_slots_) (void)strix::host_pin::release(rx_alloc_);
    else (void)hipHostFree(rx_alloc_);
    if (options_.tx_memory != Memory::host_coherent) (void)hipFree(tx_alloc_);
    else if (direct_slots_) (void)strix::host_pin::release(tx_alloc_);
    else (void)hipHostFree(tx_alloc_);
    (void)hipFree(argmax_scratch_dev_);
    (void)hipFree(counter_dev_);
    fx_host_ = nullptr;
    gate_dev_ = nullptr;
    flags_host_ = nullptr;
    rx_alloc_ = tx_alloc_ = nullptr;
    argmax_scratch_dev_ = nullptr;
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
    if (direct_id_ >= 0 && transport_ != nullptr) transport_->unregister_direct(direct_id_);  // before the slots go
    direct_id_ = -1;
    bool retired = true;
    if (flags_host_ != nullptr) {
        // A completed job can still have a queued reader. Poison only on
        // failure, otherwise that reader would trap on a successful drain.
        if (failed_.load(std::memory_order_acquire))
            __atomic_store_n(&flags_host_[kRxFlag], kTerminalRx, __ATOMIC_RELEASE);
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
std::byte* Channel<Traits>::tx_slot(std::uint64_t sequence) const { return tx_host_ + slot_index(sequence) * stride_; }
template<class Traits>
std::byte* Channel<Traits>::rx_slot(std::uint64_t sequence) const { return rx_host_ + slot_index(sequence) * stride_; }
template<class Traits>
std::byte* Channel<Traits>::fx_slot_host(std::uint64_t sequence) const { return fx_host_ + slot_index(sequence) * fx_stride_; }
template<class Traits>
std::byte* Channel<Traits>::fx_slot_dev(std::uint64_t sequence) const { return fx_dev_ + slot_index(sequence) * fx_stride_; }

template<class Traits>
void Channel<Traits>::begin_replay(Replay& replay, std::size_t messages) {
    if (!supports_replay() || recording_ || prepared_ || !tickets_.empty() || next_ != received_ ||
        messages == 0 || messages >= job_capacity() || next_ >= kTerminalRx - messages)
        throw std::logic_error("xport: channel cannot record a round at this boundary");
    replay.jobs.clear();
    replay.jobs.reserve(messages);
    replay.received = 0;
    replay.owner = this;
    replay.phase = replay_phase();
    // A split head / fold requested before the boundary belongs to the round's first message: send() records it,
    // end_replay() makes it pending again, and a replay must find the same request pending (prepare_replay).
    replay.carry = ReplayCarry{head_next_, fold_next_, fold_elems_next_};
    // The following graph nodes need only a device-memory load for their
    // sequence. Acquire the host's epoch once at the start of the graph.
    hipLaunchKernelGGL(load_replay_base, dim3(1), dim3(1), 0, options_.stream,
                       gate_dev_ + kDeviceReplayBase, gate_dev_ + kDeviceReplayEpoch, flags_dev_ + kReplayBase);
    hip_check(hipGetLastError(), "load replay epoch");
    recording_ = &replay;
}

template<class Traits>
void Channel<Traits>::end_replay() noexcept {
    // The request pending when the recording began is pending again, whatever the recording body consumed or left:
    // prepare_replay() takes it on success, and a round that is not launched (the body threw, or the prepare declined)
    // leaves it for the eager fallback, which then sends the same split / folded frame as the peer.
    if (recording_ != nullptr) recording_->carry.restore(head_next_, fold_next_, fold_elems_next_);
    recording_ = nullptr;
}

template<class Traits>
bool Channel<Traits>::prepare_replay(const Replay& replay, std::size_t messages) {
    check();
    // The pending split head / fold is the one the round was recorded with (end_replay() restored it after the
    // recording): the round's first message is the recorded one.
    const bool carried = replay.carry.admits(head_next_, fold_next_, fold_elems_next_);
    if (recording_ || prepared_ || next_ != received_ || !carried ||
        replay.owner != this || replay.phase != replay_phase() || replay.jobs.size() != messages ||
        replay.received != messages || messages == 0 || next_ >= kTerminalRx - messages)
        return false;
    // Room for the round and its eventual CRC seal, and at most dist::kReplayRunAhead rounds in flight: the ring word
    // of this epoch is then no longer awaited by the device (its previous owner, four epochs back, has completed). A
    // shortage of completions is waited out, never declined: a declined prepare discards the recorded graph for good,
    // and an owner that harvested its oldest round from the stream may be ahead of the progress thread by that round's
    // last jobs and seal.
    const auto admission = dist::await_replay_admission(
        replay_ring_, jobs_posted_, job_capacity(), messages, Clock::now() + options_.timeout,
        [&] { return done_.load(std::memory_order_acquire); }, [&] { check(); return false; }, [] { _mm_pause(); });
    if (admission == dist::ReplayAdmission::never) return false;
    if (admission != dist::ReplayAdmission::admitted)
        fail("xport: replay round: the progress thread did not complete the oldest round in time", pair::FailureReason::deadline);
    const auto epoch = replay_ring_.prepare(next_, messages, done_.load(std::memory_order_acquire));
    __atomic_store_n(&flags_host_[dist::replay_ring_word(kReplayBase, epoch.id)], next_, __ATOMIC_RELEASE);
    head_next_ = 0;
    fold_next_ = RowFold::none;
    fold_elems_next_ = 0;
    prepared_ = &replay;
    return true;
}

template<class Traits>
void Channel<Traits>::submit_replay(const Replay& replay, std::uint64_t step) {
    if (prepared_ != &replay) fail("xport: submitting an unprepared paired graph", pair::FailureReason::worker);
    prepared_ = nullptr;
    for (auto job : replay.jobs) {
        job.sequence = ++next_;
        job.tag.step = step;
        job_at(jobs_posted_++) = job;
        if (!folded_.empty()) folded_[slot_index(next_)] = job.fold != RowFold::none ? 1 : 0;
    }
    received_ = next_;
    const auto bytes = replay.jobs.back().bytes;
    // A replay ends at a result boundary. Publish its optional CRC seal
    // with its payload jobs, using the slot reserved in prepare_replay().
    if (options_.crc && options_.crc_deferred && bytes > kInlineCrcMax)
        job_at(jobs_posted_++) = Job{next_, 0, Tag{Kind::control, 0xFFFFFFFFU, 0}, true};
    tail_deferred_ = false;
    last_local_ = tx_dev_ + (tx_slot(next_) - tx_host_);
    last_folded_ = replay.jobs.back().fold != RowFold::none ? fx_slot_dev(next_) : nullptr;
    replay_ring_.launch(jobs_posted_);
    publish_jobs();
}

template<class Traits>
void Channel<Traits>::fail_replay() {
    prepared_ = nullptr;
    replay_ring_.abandon();
    fail("xport: paired graph launch failed", pair::FailureReason::worker);
}

template<class Traits>
void* Channel<Traits>::tx() {
    require_run_ahead_slot();
    const std::uint64_t s = sent() + 1;
    if (s - last_received() > options_.depth) throw std::logic_error("glmxfer: tx() of a sequence whose slot is still in use (recv() of s - depth missing)");
    if (!recording_) tx_taken_ = s;
    return tx_dev_ + (tx_slot(s) - tx_host_);
}

template<class Traits>
ProducerTarget Channel<Traits>::target(std::size_t flag, unsigned* counter) const noexcept {
    if (recording_) return {flags_dev_ + flag, counter, recording_->jobs.size() + 1, gate_dev_ + kDeviceReplayBase};
    return {flags_dev_ + flag, counter, next_ + 1};
}

template<class Traits>
ProducerTarget Channel<Traits>::producer_target() { return target(kTxFlag, counter_dev_); }

template<class Traits>
ProducerTarget Channel<Traits>::head_target() { return target(kHeadFlag, counter_dev_ + kHeadCounter); }

template<class Traits>
void Channel<Traits>::split_head(std::size_t head, Publish how) {
    check();
    require_run_ahead_slot();
    if (head == 0 || head >= options_.capacity) throw std::invalid_argument("glmxfer: split head outside 1..capacity-1");
    if (head_next_ != 0) throw std::logic_error("glmxfer: split_head() twice for one message");
    const auto publication = head_target();
    if (how == Publish::kernel || (recording_ && how == Publish::write_value)) {
        hipLaunchKernelGGL(publish_kernel, dim3(1), dim3(32), 0, options_.stream, publication);
        hip_check(hipGetLastError(), "head publish kernel");
    } else if (how == Publish::write_value) {
        hip_check(hipStreamWriteValue64(options_.stream, publication.flag, publication.sequence, 0), "head publish write");
    }
    head_next_ = head;
}

template<class Traits>
void Channel<Traits>::send(std::size_t bytes, const Tag& tag, Publish how) {
    check();
    require_run_ahead_slot();
    if (bytes == 0 || bytes > options_.capacity) throw std::invalid_argument("glmxfer: message size outside 1..capacity");
    const std::uint64_t s = sent() + 1;
    if (s - last_received() > options_.depth) throw std::logic_error("glmxfer: send() of a sequence whose slot is still in use");
    if (recording_ && recording_->jobs.size() + 1 >= job_capacity())
        throw std::logic_error("xport: recorded round exceeds the progress queue");
    // Validate the pending split / fold before anything is published: a rejected send changes no sequence or flag
    // (and drops the pending request, so the next send starts clean).
    if (head_next_ != 0 && head_next_ >= bytes) {
        head_next_ = 0;
        fold_next_ = RowFold::none;
        fold_elems_next_ = 0;
        throw std::invalid_argument("glmxfer: split head not below the message size");
    }
    // FP32 words requested without a count fold as before (any head: the words are one run). A fold with a count
    // names a wire format: the message, and its head when split, must be exactly that format's segments.
    std::size_t fold_elems = 0;
    if (fold_next_ != RowFold::none) {
        fold_elems = fx_host_ == nullptr ? 0
            : row_fold_request_elems(fold_next_, fold_elems_next_, bytes, head_next_, options_.fold_capacity);
        if (fold_elems == 0) {
            head_next_ = 0;
            fold_next_ = RowFold::none;
            fold_elems_next_ = 0;
            throw std::invalid_argument("glmxfer: fold of a message outside the fold capacity or its format");
        }
    }
    const auto publication = producer_target();
    if (how == Publish::kernel || (recording_ && how == Publish::write_value)) {
        hipLaunchKernelGGL(publish_kernel, dim3(1), dim3(32), 0, options_.stream, publication);
        hip_check(hipGetLastError(), "publish kernel");
    } else if (how == Publish::write_value) {
        hip_check(hipStreamWriteValue64(options_.stream, publication.flag, publication.sequence, 0), "publish write");
    }
    Job job{s, bytes, tag, false};
    job.recorded = recording_ != nullptr;
    job.released = job.recorded ? 0 : released_;
    if (head_next_ != 0) {
        job.head = head_next_;
        head_next_ = 0;
    }
    if (fold_next_ != RowFold::none) {
        job.fold = fold_next_;
        job.fold_elems = fold_elems;
        fold_next_ = RowFold::none;
        fold_elems_next_ = 0;
    }
    if (recording_) {
        recording_->jobs.push_back(job);
        return;
    }
    next_ = s;
    tail_deferred_ = options_.crc && options_.crc_deferred && bytes > kInlineCrcMax;
    if (!folded_.empty()) folded_[slot_index(s)] = job.fold != RowFold::none ? 1 : 0;
    post(job);
}

template<class Traits>
void Channel<Traits>::require_run_ahead_slot() {
    if (!recording_ && (next_ >= kTerminalRx - 1U || jobs_posted_ >= kTerminalRx - 1U))
        fail("xport: channel sequence exhausted");
    if (!recording_ && !run_ahead_jobs_.empty() &&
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
    publish_jobs();
}

template<class Traits>
void Channel<Traits>::publish_jobs() {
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
    if (!local || !bytes || bytes > options_.capacity) throw std::invalid_argument("xport: invalid send_copy span");
    auto* dst = static_cast<std::byte*>(tx());
    const unsigned blocks = static_cast<unsigned>(std::clamp<std::size_t>((bytes + 16 * hip::kCopyThreads - 1) / (16 * hip::kCopyThreads), 1, 64));
    hipLaunchKernelGGL(hip::copy_publish_kernel, dim3(blocks), dim3(hip::kCopyThreads), 0, options_.stream, dst,
                       static_cast<const std::byte*>(local), bytes, producer_target());
    hip_check(hipGetLastError(), "copy kernel");
    send(bytes, tag, Publish::producer);
}

template<class Traits>
void Channel<Traits>::exchange_host(const void* local, void* remote, std::size_t bytes, const Tag& tag,
                                    HostOrdering ordering) {
    if (recording_) throw std::logic_error("xport: host control inside a recorded round");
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
        if (!folded_.empty()) folded_[slot_index(s)] = 0;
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
    if (!folded_.empty()) folded_[slot_index(s)] = 0;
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
    static_assert(Channel<Traits>::kArgmaxMaxSplits <= kArgSplitThreads, "split finalize fits in one block");
    auto* tx = static_cast<std::uint32_t*>(x.tx());
    const hipStream_t s = x.options().stream;
    const unsigned target_blocks = x.argmax_target_blocks();
    unsigned splits = 1U;
    if (rows <= Channel<Traits>::kArgmaxSplitMaxRows && x.argmax_partials() != nullptr && target_blocks > rows && vn > kArgSplitMinElems) {
        const unsigned by_cu = target_blocks / rows;
        const unsigned by_work = (vn + kArgSplitMinElems - 1U) / kArgSplitMinElems;
        splits = std::min(by_cu, by_work);
    }
    if (splits > 1U) {
        hipLaunchKernelGGL(argmax_split_candidate_kernel, dim3(splits, rows), dim3(kArgSplitThreads), 0, s,
                           logits, vn, ld, id0, tx, static_cast<ArgmaxPartial*>(x.argmax_partials()),
                           x.argmax_row_counters(), x.producer_target());
    } else {
        hipLaunchKernelGGL(argmax_candidate_kernel, dim3(rows), dim3(kArgThreads), 0, s, logits, vn, ld, id0, tx, x.producer_target());
    }
    hip_check(hipGetLastError(), "argmax candidate kernel");
    x.send(std::size_t{rows} * 8, typename Traits::Tag{Traits::Kind::argmax, Traits::kHeadLayer, step}, Publish::producer);
    const RxView rx_view = x.recv_view();
    const auto* peer = static_cast<const std::uint32_t*>(rx_view.payload);
    const auto* local = static_cast<const std::uint32_t*>(x.last_local());
    const bool r0 = x.options().rank == 0;
    hipLaunchKernelGGL(argmax_pick_kernel, dim3((rows + 63) / 64), dim3(64), 0, s, rx_view, r0 ? local : peer, r0 ? peer : local, rows, out_ids);
    hip_check(hipGetLastError(), "argmax pick kernel");
}

template<class Traits>
void Channel<Traits>::acquire_view(RxView view, hipStream_t stream, void* dst, std::size_t bytes) {
    if (!view.flag || !view.sequence || view.sequence == kTerminalRx || (bytes && (!dst || !view.payload)))
        throw std::invalid_argument("xport: invalid receive view");
    const unsigned blocks = bytes ? static_cast<unsigned>(std::min<std::size_t>(1 + (bytes - 1) / (16 * hip::kCopyThreads), 64)) : 1U;
    hipLaunchKernelGGL(hip::acquire_copy_kernel, dim3(blocks), dim3(bytes ? hip::kCopyThreads : 32U), 0,
                       stream, view, static_cast<std::byte*>(dst), bytes);
    hip_check(hipGetLastError(), "checked channel receive");
}

template<class Traits>
const void* Channel<Traits>::recv() {
    const auto view = recv_view();
    acquire_view(view, options_.stream);
    return view.payload;
}

template<class Traits>
RxView Channel<Traits>::recv_view() {
    const std::uint64_t s = last_received() + 1;
    if (s > sent()) throw std::logic_error("glmxfer: recv_view() without a matching send()");
    check();
    if (wait_budget_ == 0) fail("glmxfer: no device wait budget", pair::FailureReason::deadline);
    const auto* payload = rx_dev_ + (rx_slot(s) - rx_host_);
    if (recording_) return {payload, flags_dev_ + kRxFlag, ++recording_->received, gate_dev_,
                            flags_dev_ + kAbortWord, wait_budget_, gate_dev_ + kDeviceReplayBase};
    received_ = s;
    last_local_ = tx_dev_ + (tx_slot(s) - tx_host_);
    last_folded_ = !folded_.empty() && folded_[slot_index(s)] != 0 ? fx_slot_dev(s) : nullptr;
    return RxView{payload, flags_dev_ + kRxFlag, s, gate_dev_, flags_dev_ + kAbortWord, wait_budget_};
}

template<class Traits>
const void* Channel<Traits>::last_local() const noexcept {
    return recording_ && recording_->received != 0 ? tx_dev_ + (tx_slot(last_received()) - tx_host_) : last_local_;
}

template<class Traits>
const void* Channel<Traits>::last_folded() const noexcept {
    if (!recording_) return last_folded_;
    if (recording_->received == 0 || recording_->jobs[recording_->received - 1].fold == RowFold::none) return nullptr;
    return fx_slot_dev(last_received());
}

template<class Traits>
void Channel<Traits>::drain() {
    if (recording_) throw std::logic_error("xport: drain inside a recorded round");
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
BusyTelemetry Channel<Traits>::busy() const {
    return busy_link_.telemetry();
}

template<class Traits>
void Channel<Traits>::exchange_device_state_digest(const void* device_state, std::size_t bytes, const Tag& control_tag) {
    bool equal = false;
    try {
        std::vector<std::byte> snapshot(bytes);
        hip_check(hipStreamSynchronize(options_.stream), "replicated state: producer retirement");
        hip_check(hipMemcpy(snapshot.data(), device_state, bytes, hipMemcpyDeviceToHost), "replicated state: snapshot");
        const auto digest = pair::replicated_state_digest(snapshot);
        equal = pair::exchange_matching_state_digest(digest, [&](auto local, auto peer) {
            exchange_control(local, peer, control_tag);
        });
    } catch (const std::exception& error) {
        fail(error.what(), pair::FailureReason::worker);
    }
    if (!equal)
        fail("xport: replicated state digest mismatch at sequence " + std::to_string(next_) +
             " step " + std::to_string(control_tag.step) + " layer " + std::to_string(control_tag.layer));
    std::fprintf(stderr, "xport rank %u: replicated state digest matched sequence %llu step %llu layer %u bytes %zu\n",
                 options_.rank, static_cast<unsigned long long>(next_),
                 static_cast<unsigned long long>(control_tag.step), control_tag.layer, bytes);
}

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
    // ChannelOptions::eager_bytes (a latency-bound Channel, e.g. a decode step's): the transport may move these frames
    // on this thread instead of handing them to its stream threads (Transport::exchange_eager). Same bytes, same order.
    struct EagerLink {
        dist::Transport& transport;
        std::size_t eager;
        void exchange(std::span<const std::byte> out, std::span<std::byte> in) const {
            if (eager != 0) transport.exchange_eager(out, in, eager);
            else transport.exchange(out, in);
        }
    } const link{*transport_, options_.eager_bytes};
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
                link.exchange(std::span<const std::byte>(tx_slot(job.sequence), job.head),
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
    // Busy telemetry (busy_telemetry.hpp): device-produced messages only, on timestamps this thread takes anyway.
    const bool metered = options_.busy_telemetry && !job.seal && !job.direct_tx;
    if (metered) busy_link_.producer_seen(job.tag.step, clock_ns(t1));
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
    const auto plan = channel_crc_plan(options_.plan, options_.crc, options_.crc_deferred);
    auto t = make_trailer<Traits>(job.tag, options_.epoch, plan, job.sequence,
        job.bytes, options_.rank, deferred,
        !deferred && options_.crc ? dist::crc32c(std::span<const std::byte>(tx, job.bytes)) : 0U,
        prev_deferred_, prev_tx_crc_);
    if (job.head != 0) t.flags |= kTrailerSplit;
    // A frame without an inline payload CRC carries this rank's busy time of the last step in the unused word.
    if (metered) (void)busy_link_.stamp(t, options_.crc, deferred);
    Trailer p;
    try {
        const auto kind = static_cast<std::uint32_t>(job.tag.kind);
        peer_wait_.measure(kind, [&] {
            if (job.direct_rx) {
                const auto wire = [&](auto out, auto in, DirectFramePart part) {
                    if (part == DirectFramePart::trailer)
                        direct_trailer_wait_.measure(kind, [&] { link.exchange(out, in); });
                    else
                        link.exchange(out, in);
                };
                exchange_frame_direct(wire, tx, rx, job.bytes, t, p);
            } else if (direct_id_ >= 0 && !job.seal && !job.recorded && job.head == 0) {
                // Zero-copy (design: Phase 1b). The peer may write this rank's RX slots up to the grant: slot s is
                // free once TX s is seen (the channel invariant this thread already relies on to fill rx_slot(s)),
                // and slots up to released + depth hold sequences whose consumers retired before this publication.
                // The spare slot orders TX reuse (ChannelOptions::zero_copy): the transport need not wait for this
                // write's send completion before the RX flag goes out.
                struct DirectLink {
                    dist::Transport& transport;
                    std::uint64_t sequence, grant;
                    void exchange(std::span<const std::byte> out, std::span<std::byte> in) const {
                        transport.exchange_direct(out, in, sequence, grant, true);
                    }
                } direct{*transport_, job.sequence, zero_copy_grant(job.sequence, job.released, slots_)};
                exchange_frame(direct, tx_slot(job.sequence), rx, job.bytes, t);
            } else {
                exchange_frame(link, (job.seal ? seal_tx_ : tx_slot(job.sequence)) + job.head, rx + job.head,
                               job.bytes - job.head, t);
            }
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
    if (metered) busy_link_.received(t, p, options_.rank, job.tag.step);  // after the identity check: equal flags
    if (job.fold != RowFold::none) {  // rank 0's partial first on both ranks; the consumer reads it only after the flag
        ++folds_;
        std::byte* const folded = fx_slot_host(job.sequence);
        const std::byte* const rank0 = options_.rank == 0 ? tx : rx;
        const std::byte* const rank1 = options_.rank == 0 ? rx : tx;
        if (job.fold == RowFold::sum_f32) fold_rows(job.fold, folded, rank0, rank1, job.bytes);
        else fold_rows(job.fold, folded, rank0, rank1, RowFoldShape{job.fold_elems, row_fold_head_elems(job.fold, job.head)});
    }
    if (stopped()) fail("glmxfer: cancelled before RX publication", pair::FailureReason::worker);
    auto previous = __atomic_load_n(&flags_host_[kRxFlag], __ATOMIC_RELAXED);
    // A caller-side deadline can release the waiting stream at the same time as this worker finishes.
    if (previous == ~std::uint64_t{0} ||
        !__atomic_compare_exchange_n(&flags_host_[kRxFlag], &previous, job.sequence, false, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) return;
    if (metered) busy_link_.consumer_released(clock_ns(Clock::now()));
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
        rx_trace_.push_back(RxTrace{job.sequence, static_cast<std::uint64_t>(job.tag.kind), job.bytes, clock_ns(t1), clock_ns(t2),
                                    clock_ns(t3)});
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
