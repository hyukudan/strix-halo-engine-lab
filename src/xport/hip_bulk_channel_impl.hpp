#pragma once
// Instantiate the shared chunked channel in the binding translation unit.
#include "hip_bulk_channel.hpp"
#include "bulk_pipeline.hpp"
#include "strix/env_flags.hpp"
#include "channel_publish_hip.hpp"
#include "exchange_format_hip.hpp"
#include "stream_retirement.hpp"
#include "strix/dist/deadline.hpp"
#include "strix/pinned_host.hpp"

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <span>
#include <stdexcept>

namespace strix::xport {
namespace {

template<class Traits>
void bulk_hip_check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(Traits::kLabel) + ": " + what + ": " + hipGetErrorString(e));
}

using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

constexpr std::size_t kTxFlag = 0, kRxFlag = 8;  // u64 index: separate 64-byte lines
// Slab flags (u64 index): behind the overflow word at 16; [kSlabFlag, kSlabFlag + depth * kMaxSlabs) < 512 words of the page.
constexpr std::size_t kSlabFlag = 32;
constexpr std::size_t kMaxSlabs = kMaxRowSlabs;

std::size_t slab_flag(std::uint64_t sequence, unsigned depth, unsigned slab) {
    return kSlabFlag + static_cast<std::size_t>((sequence - 1) % depth) * kMaxSlabs + slab;
}

// The RX lane / progress thread may finish a slab concurrently with a failure: never replace the failure sentinel.
void publish_flag(std::uint64_t* flag, std::uint64_t sequence) {
    auto previous = __atomic_load_n(flag, __ATOMIC_RELAXED);
    while (previous < sequence && !__atomic_compare_exchange_n(flag, &previous, sequence, false, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {}
}

__global__ void publish_kernel(std::uint64_t* flag, std::uint64_t sequence) {
    if (threadIdx.x == 0) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
        __hip_atomic_store(flag, sequence, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

constexpr unsigned kCopyMaxBlocks = 512;

// Count invalid packed inputs before the last block publishes.
template<ExchangeFormat Format>
__global__ __launch_bounds__(hip::kCopyThreads) void pack_publish_kernel(void* dst, const float* src, std::size_t elems,
                                                                        unsigned* overflow, ProducerTarget target) {
    constexpr auto bits = exchange_block_bits(Format);
    bool invalid;
    if constexpr (bits != 0) invalid = hip::pack_block_grid<bits>(dst, src, elems);
    else invalid = hip::pack_half_grid<Format>(dst, src, elems);
    if (invalid)
        __hip_atomic_fetch_add(overflow, 1U, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    publish(target, gridDim.x);
}
constexpr std::size_t kOverflowWord = 16;  // u64 index in the flags page: its own 64-byte line

void pin(std::thread& t, int cpu) {
    if (cpu < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(t.native_handle(), sizeof(set), &set);
}

}  // namespace

template<class Traits, class OptionsType>
HipBulkChannel<Traits, OptionsType>::HipBulkChannel(dist::Transport& borrowed, Options options)
    : transport_(&borrowed), options_(options),
      frame_(options.chunk ? (options.capacity + options.chunk - 1) / options.chunk : 1) {
    if (options_.rank > 1) throw std::invalid_argument(error_message("rank must be 0 or 1"));
    if (options_.capacity == 0) throw std::invalid_argument(error_message("capacity"));
    if (options_.depth < 2 || options_.depth > 16) throw std::invalid_argument(error_message("depth must be 2..16"));
    if (options_.chunk < (std::size_t{64} << 10) || options_.chunk > (std::size_t{64} << 20) || options_.chunk % 64 != 0)
        throw std::invalid_argument(error_message("chunk must be a multiple of 64 in [64 KiB, 64 MiB]"));
    // When the underlying transport already verifies every delivered byte (e.g. USB4 integrity links or the in-process
    // memory pair), skip redundant per-chunk CPU CRC32C passes and worker threads. Both ranks agree on
    // transport_->verifies_delivery() from pairing, and joined/rendezvous headers check Header::chunk bit 31.
    if (options_.crc && transport_->verifies_delivery()) options_.crc = false;
    if (envcfg::flag("STRIX_XPORT_BULK_PIPELINE", false) && transport_->verifies_delivery())
        pipeline_ = transport_->pipelined_exchange();
    max_chunks_ = (options_.capacity + options_.chunk - 1) / options_.chunk;
    // The joined form writes its record (identity, CRC list) behind the payload of the slot.
    const std::size_t tail = options_.joined ? BulkChannel<Header>::tail_bytes(max_chunks_) : 0;
    stride_ = (options_.capacity + tail + 4095) & ~std::size_t{4095};
    const std::size_t total = stride_ * options_.depth;
    const unsigned flags = hipHostMallocMapped | hipHostMallocCoherent;
    if (options_.tx_uncached) {
        bulk_hip_check<Traits>(hipExtMallocWithFlags(reinterpret_cast<void**>(&tx_dev_), total, hipDeviceMallocUncached), "uncached TX slots");
        tx_host_ = tx_dev_;
    } else {
        bulk_hip_check<Traits>(strix::host_pin::allocate(reinterpret_cast<void**>(&tx_host_), total, flags), "TX slots");
        bulk_hip_check<Traits>(hipHostGetDevicePointer(reinterpret_cast<void**>(&tx_dev_), tx_host_, 0), "TX slots");
    }
    bulk_hip_check<Traits>(strix::host_pin::allocate(reinterpret_cast<void**>(&rx_host_), total, flags), "RX slots");
    bulk_hip_check<Traits>(hipHostMalloc(reinterpret_cast<void**>(&flags_host_), 4096, flags), "flags");
    bulk_hip_check<Traits>(hipHostGetDevicePointer(reinterpret_cast<void**>(&rx_dev_), rx_host_, 0), "RX slots");
    bulk_hip_check<Traits>(hipHostGetDevicePointer(reinterpret_cast<void**>(&flags_dev_), flags_host_, 0), "flags");
    std::memset(flags_host_, 0, 4096);
    bulk_hip_check<Traits>(hipMalloc(reinterpret_cast<void**>(&counter_dev_), 64), "counter");
    bulk_hip_check<Traits>(hipMemset(counter_dev_, 0, 64), "counter");
    bulk_hip_check<Traits>(hipDeviceSynchronize(), "init");
    tx_lane_.crcs.resize(max_chunks_);
    rx_lane_.crcs.resize(max_chunks_);
    if (options_.crc) {
        tx_lane_.thread = std::thread([this] { lane_run(tx_lane_, options_.crc_tx_cpu); });
        rx_lane_.thread = std::thread([this] { lane_run(rx_lane_, options_.crc_rx_cpu); });
    }
    thread_ = std::thread([this] { run(); });
    pin(thread_, options_.progress_cpu);
}

template<class Traits, class OptionsType>
HipBulkChannel<Traits, OptionsType>::~HipBulkChannel() {
    stop_ = true;
    if (done_.load() < posted_.load() && !failed_.load()) {
        try { fail(error_message("closing with exchanges in flight"), pair::FailureReason::worker); } catch (...) {}
    }
    {
        std::lock_guard<std::mutex> g(mutex_);
        wake_.notify_all();
    }
    if (thread_.joinable()) thread_.join();
    for (Lane* l : {&tx_lane_, &rx_lane_}) {
        {
            std::lock_guard<std::mutex> g(l->mutex);
            l->stop = true;
            l->generation.fetch_add(1);
        }
        l->wake.notify_all();
        if (l->thread.joinable()) l->thread.join();
    }
    if (flags_host_ != nullptr) {
        release_flags();  // release any waiting stream
        if (!stream_retired(options_.stream, Clock::now() + options_.timeout)) {
            std::fprintf(stderr, "xport rank %u: prefill storage quarantined after stream retirement failed\n", options_.rank);
            return;
        }
    }
    (void)hipFree(counter_dev_);
    (void)hipHostFree(flags_host_);
    (void)strix::host_pin::release(rx_host_);
    if (options_.tx_uncached) (void)hipFree(tx_dev_);
    else (void)strix::host_pin::release(tx_host_);
}

template<class Traits, class OptionsType>
std::byte* HipBulkChannel<Traits, OptionsType>::tx_slot(std::uint64_t sequence) const { return tx_host_ + ((sequence - 1) % options_.depth) * stride_; }
template<class Traits, class OptionsType>
std::byte* HipBulkChannel<Traits, OptionsType>::rx_slot(std::uint64_t sequence) const { return rx_host_ + ((sequence - 1) % options_.depth) * stride_; }

template<class Traits, class OptionsType>
bool HipBulkChannel<Traits, OptionsType>::set_tx_uncached(bool on) {
    if (on == options_.tx_uncached) return true;
    check();
    if (retired_ != next_) throw std::logic_error(error_message("changing TX memory with unretired exchanges"));
    drain();
    bulk_hip_check<Traits>(hipStreamSynchronize(options_.stream), "TX memory change");
    std::byte *host = nullptr, *dev = nullptr;
    const std::size_t total = stride_ * options_.depth;
    if (on) {
        const hipError_t status = hipExtMallocWithFlags(reinterpret_cast<void**>(&dev), total, hipDeviceMallocUncached);
        if (status != hipSuccess) {
            (void)hipGetLastError();
            std::printf("%s: uncached TX slots unavailable (%s, %zu B); TX stays host-coherent\n", Traits::kLabel, hipGetErrorString(status), total);
            return false;
        }
        host = dev;
    } else {
        bulk_hip_check<Traits>(strix::host_pin::allocate(reinterpret_cast<void**>(&host), total, hipHostMallocMapped | hipHostMallocCoherent), "TX slots");
        const hipError_t status = hipHostGetDevicePointer(reinterpret_cast<void**>(&dev), host, 0);
        if (status != hipSuccess) {
            (void)strix::host_pin::release(host);
            bulk_hip_check<Traits>(status, "TX slots");
        }
    }
    if (options_.tx_uncached) (void)hipFree(tx_dev_);
    else (void)strix::host_pin::release(tx_host_);
    tx_host_ = host;
    tx_dev_ = dev;
    options_.tx_uncached = on;
    return true;
}

template<class Traits, class OptionsType>
void* HipBulkChannel<Traits, OptionsType>::tx() {
    const std::uint64_t s = next_ + 1;
    if (s > retired_ + options_.depth) throw std::logic_error(error_message("tx() of a sequence whose slot is still in use (retire() of s - depth missing)"));
    return tx_dev_ + (tx_slot(s) - tx_host_);
}

template<class Traits, class OptionsType>
void* HipBulkChannel<Traits, OptionsType>::tx(unsigned ahead) {
    const std::uint64_t s = next_ + 1 + ahead;
    if (s > retired_ + options_.depth) throw std::logic_error(error_message("tx() of a sequence whose slot is still in use (retire() of s - depth missing)"));
    return tx_dev_ + (tx_slot(s) - tx_host_);
}

template<class Traits, class OptionsType>
void HipBulkChannel<Traits, OptionsType>::check_slabs(std::size_t bytes, const Tag& tag) const {
    if (tag.slab_bytes == 0) return;
    if (tag.slab_bytes % Traits::kRowBytes != 0 || bytes % Traits::kRowBytes != 0 || row_slab_count(bytes, tag.slab_bytes) > kMaxSlabs ||
        tag.slab_bytes / Traits::kRowBytes > 0xffffU)
        throw std::invalid_argument(error_message("slabs must be whole rows, at most 8 per message, slab rows <= 65535"));
}

template<class Traits, class OptionsType>
void HipBulkChannel<Traits, OptionsType>::send(std::size_t bytes, const Tag& tag) {
    check();
    if (bytes == 0 || bytes > options_.capacity) throw std::invalid_argument(error_message("message size outside 1..capacity"));
    check_slabs(bytes, tag);
    const std::uint64_t s = next_ + 1;
    if (s > retired_ + options_.depth) throw std::logic_error(error_message("send() of a sequence whose slot is still in use"));
    hipLaunchKernelGGL(publish_kernel, dim3(1), dim3(32), 0, options_.stream, flags_dev_ + kTxFlag, s);
    bulk_hip_check<Traits>(hipGetLastError(), "publish kernel");
    post_job(s, bytes, tag);
}

template<class Traits, class OptionsType>
void HipBulkChannel<Traits, OptionsType>::send_copy(const void* local, std::size_t bytes, const Tag& tag) {
    check();
    if (bytes == 0 || bytes > options_.capacity) throw std::invalid_argument(error_message("message size outside 1..capacity"));
    check_slabs(bytes, tag);
    auto* dst = static_cast<std::byte*>(tx());
    const std::uint64_t s = next_ + 1;
    const unsigned blocks =
        static_cast<unsigned>(std::clamp<std::size_t>((bytes + 16 * hip::kCopyThreads - 1) / (16 * hip::kCopyThreads), 1, kCopyMaxBlocks));
    hipLaunchKernelGGL(hip::copy_publish_kernel, dim3(blocks), dim3(hip::kCopyThreads), 0, options_.stream, dst, static_cast<const std::byte*>(local),
                       bytes, ProducerTarget{flags_dev_ + kTxFlag, counter_dev_, s});
    bulk_hip_check<Traits>(hipGetLastError(), "copy kernel");
    post_job(s, bytes, tag);
}

template<class Traits, class OptionsType>
void HipBulkChannel<Traits, OptionsType>::send_packed(const float* local, std::size_t elems, const Tag& tag, ExchangeFormat format) {
    using Format = ExchangeFormat;
    const bool block_format = exchange_block_bits(format) != 0;
    if (format != Format::f16 && format != Format::bf16 && !block_format)
        throw std::invalid_argument(error_message("packed message requires a packed exchange format"));
    check();
    const std::size_t bytes = exchange_payload_bytes(format, 1, elems);
    if (bytes == 0 || bytes > options_.capacity || (!block_format && elems % 8 != 0))
        throw std::invalid_argument(error_message("packed message size or alignment outside the format contract"));
    if (tag.slab_bytes != 0) throw std::invalid_argument(error_message("slabs require complete FP32 rows"));
    void* dst = tx();
    const std::uint64_t s = next_ + 1;
    const auto threads = block_format ? dist::block_partials::blocks(elems) * dist::block_partials::kPackets : elems / 8;
    const unsigned blocks =
        static_cast<unsigned>(std::clamp<std::size_t>((threads + hip::kCopyThreads - 1) / hip::kCopyThreads, 1, kCopyMaxBlocks));
    auto* const overflow = reinterpret_cast<unsigned*>(flags_dev_ + kOverflowWord);
    const ProducerTarget target{flags_dev_ + kTxFlag, counter_dev_, s};
    const auto launch = [&]<Format F>() {
        hipLaunchKernelGGL((pack_publish_kernel<F>), dim3(blocks), dim3(hip::kCopyThreads), 0,
                           options_.stream, dst, local, elems, overflow, target);
    };
    switch (format) {
    case Format::f16: launch.template operator()<Format::f16>(); break;
    case Format::bf16: launch.template operator()<Format::bf16>(); break;
    case Format::i8b64: launch.template operator()<Format::i8b64>(); break;
    case Format::i6b64: launch.template operator()<Format::i6b64>(); break;
    case Format::i4b64: launch.template operator()<Format::i4b64>(); break;
    default: throw std::logic_error(error_message("unsupported packed format"));
    }
    bulk_hip_check<Traits>(hipGetLastError(), "partial pack kernel");
    post_job(s, bytes, tag);
}

template<class Traits, class OptionsType>
std::uint64_t HipBulkChannel<Traits, OptionsType>::pack_overflows() const {
    return __atomic_load_n(reinterpret_cast<const unsigned*>(flags_host_ + kOverflowWord), __ATOMIC_ACQUIRE);
}

template<class Traits, class OptionsType>
void HipBulkChannel<Traits, OptionsType>::post_job(std::uint64_t s, std::size_t bytes, const Tag& tag) {
    const auto room = [&] { return posted_.load(std::memory_order_relaxed) - done_.load(std::memory_order_acquire) < kQueue; };
    if (!room()) slot_wait_.measure(static_cast<std::uint32_t>(tag.kind), [&] {
        if (!dist::wait_until(Clock::now() + options_.timeout, room, [&] { check(); return false; },
                              [] { _mm_pause(); }))
            fail(error_message("job queue timed out"), pair::FailureReason::deadline);
    });
    jobs_[(s - 1) % kQueue] = Job{s, bytes, tag};
    next_ = s;
    posted_.store(s, std::memory_order_seq_cst);
    if (sleeping_.load(std::memory_order_seq_cst)) {
        std::lock_guard<std::mutex> g(mutex_);
        wake_.notify_one();
    }
}

template<class Traits, class OptionsType>
typename HipBulkChannel<Traits, OptionsType>::View HipBulkChannel<Traits, OptionsType>::recv() {
    const std::uint64_t s = received_ + 1;
    if (s > next_) throw std::logic_error(error_message("recv() without a matching send()"));
    bulk_hip_check<Traits>(hipStreamWaitValue64(options_.stream, flags_dev_ + kRxFlag, s, hipStreamWaitValueGte, ~std::uint64_t{0}),
              "wait for the peer's message");
    received_ = s;
    return View{tx_dev_ + (tx_slot(s) - tx_host_), rx_dev_ + (rx_slot(s) - rx_host_)};
}

template<class Traits, class OptionsType>
typename HipBulkChannel<Traits, OptionsType>::View HipBulkChannel<Traits, OptionsType>::recv_slabs() {
    const std::uint64_t s = received_ + 1;
    if (s > next_) throw std::logic_error(error_message("recv_slabs() without a matching send()"));
    const Job& job = jobs_[(s - 1) % kQueue];
    received_ = s;
    const std::size_t flag_index = job.tag.slab_bytes == 0 ? kRxFlag : slab_flag(s, options_.depth, 0);
    return View{tx_dev_ + (tx_slot(s) - tx_host_), rx_dev_ + (rx_slot(s) - rx_host_), flags_host_ + flag_index, s, job.tag.timing};
}

template<class Traits, class OptionsType>
unsigned HipBulkChannel<Traits, OptionsType>::slabs() const {
    if (retired_ >= received_) throw std::logic_error(error_message("slabs() without a received exchange"));
    const Job& job = jobs_[retired_ % kQueue];
    return row_slab_count(job.bytes, job.tag.slab_bytes);
}

template<class Traits, class OptionsType>
void HipBulkChannel<Traits, OptionsType>::wait_slab(unsigned k) {
    if (k >= slabs()) throw std::out_of_range(error_message("slab index"));
    const std::uint64_t s = retired_ + 1;
    const std::size_t flag_index = jobs_[retired_ % kQueue].tag.slab_bytes == 0 ? kRxFlag : slab_flag(s, options_.depth, k);
    bulk_hip_check<Traits>(hipStreamWaitValue64(options_.stream, flags_dev_ + flag_index, s, hipStreamWaitValueGte, ~std::uint64_t{0}),
              "wait for the peer's slab");
}

template<class Traits, class OptionsType>
void HipBulkChannel<Traits, OptionsType>::release_flags() {
    __atomic_store_n(&flags_host_[kRxFlag], ~std::uint64_t{0}, __ATOMIC_RELEASE);
    for (std::size_t k = 0; k < static_cast<std::size_t>(options_.depth) * kMaxSlabs; ++k)
        __atomic_store_n(&flags_host_[kSlabFlag + k], ~std::uint64_t{0}, __ATOMIC_RELEASE);
}

// Only the non-final slabs: the final one is published by process() behind the trailer / CRC gate.
template<class Traits, class OptionsType>
void HipBulkChannel<Traits, OptionsType>::publish_slabs(const Job& job, std::size_t landed, unsigned& published) {
    const std::size_t slab = job.tag.slab_bytes;
    if (slab == 0) return;
    const unsigned upto = row_slabs_landed(job.bytes, slab, landed, published);
    for (; published < upto; ++published) {
        if (job.tag.timing != nullptr) job.tag.timing->flag[published] = Clock::now();
        publish_flag(flags_host_ + slab_flag(job.sequence, options_.depth, published), job.sequence);
    }
}

template<class Traits, class OptionsType>
void HipBulkChannel<Traits, OptionsType>::retire() {
    if (retired_ >= received_) throw std::logic_error(error_message("retire() without a received exchange"));
    ++retired_;
}

template<class Traits, class OptionsType>
void HipBulkChannel<Traits, OptionsType>::drain() {
    const auto deadline = Clock::now() + options_.timeout;
    const auto done = [&] { return done_.load(std::memory_order_acquire) >= posted_.load(std::memory_order_acquire); };
    const auto failed = [&] { return failed_.load(std::memory_order_acquire); };
    if (!dist::wait_until(deadline, done, failed, [] { _mm_pause(); }) && !failed())
        fail(error_message("drain: exchanges still in flight after the deadline"), pair::FailureReason::deadline);
    check();
}

template<class Traits, class OptionsType>
void HipBulkChannel<Traits, OptionsType>::check() const {
    if (!failed_.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> g(failure_mutex_);
    throw std::runtime_error(error_message("exchange failed: ") + failure_);
}

template<class Traits, class OptionsType>
BulkChannelStats HipBulkChannel<Traits, OptionsType>::stats() const {
    std::lock_guard<std::mutex> g(stats_mutex_);
    return stats_;
}

template<class Traits, class OptionsType>
std::string HipBulkChannel<Traits, OptionsType>::name() const {
    return std::string(Traits::kLabel) + "(" + transport_->name() + ", depth " + std::to_string(options_.depth) + ", chunk " + std::to_string(options_.chunk) +
           " B, crc " + (options_.crc ? "on" : "off") + ", TX " + (options_.tx_uncached ? "uncached" : "host-coherent") + ")";
}

template<class Traits, class OptionsType>
std::string HipBulkChannel<Traits, OptionsType>::debug_state() const {
    return "rank " + std::to_string(options_.rank) + " posted " + std::to_string(posted_.load()) + " done " + std::to_string(done_.load()) +
           " txflag " + std::to_string(__atomic_load_n(&flags_host_[kTxFlag], __ATOMIC_ACQUIRE)) + " rxflag " +
           std::to_string(__atomic_load_n(&flags_host_[kRxFlag], __ATOMIC_ACQUIRE)) + " txlane " + std::to_string(tx_lane_.done.load()) +
           " rxlane " + std::to_string(rx_lane_.done.load()) + "/" + std::to_string(rx_lane_.ready.load()) +
           " failed " + (failed_.load() ? "yes" : "no") + " sleeping " + (sleeping_.load() ? "yes" : "no");
}

template<class Traits, class OptionsType>
void HipBulkChannel<Traits, OptionsType>::fail(const std::string& why, pair::FailureReason reason) {
    bool first = false;
    {
        std::lock_guard<std::mutex> g(failure_mutex_);
        first = failure_.empty();
        if (first) failure_ = why;
    }
    if (first) {
        failed_.store(true, std::memory_order_release);
        if (!pipeline_) release_flags();
        try { transport_->abort_pair({options_.rank, reason}, why); } catch (...) {}
        if (pipeline_) {
            // Interrupt blocked I/O first. A concurrent drain/close must not let
            // queued stream writes reuse a slot while replay still reads it.
            std::lock_guard<std::mutex> guard(pipeline_mutex_);
            release_flags();
        }
    }
    throw std::runtime_error(why);
}

// ---- CRC lanes: a job is (data, bytes, chunk, count); chunk k is computed once `ready` > k.
template<class Traits, class OptionsType>
void HipBulkChannel<Traits, OptionsType>::lane_run(Lane& lane, int cpu) {
    if (cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
    std::uint64_t seen = 0;
    const auto idle = std::chrono::microseconds(options_.idle_spin_us);
    while (true) {
        auto last = Clock::now();
        std::uint64_t g;
        while ((g = lane.generation.load(std::memory_order_acquire)) == seen) {
            if (Clock::now() - last < idle) {
                _mm_pause();
                continue;
            }
            std::unique_lock<std::mutex> lock(lane.mutex);
            lane.wake.wait_for(lock, std::chrono::milliseconds(50),
                               [&] { return lane.generation.load(std::memory_order_acquire) != seen; });
        }
        seen = g;
        if (lane.stop.load()) return;
        // The job's metadata, read once after the generation acquire: post_lane() rewrites it for the next job as soon
        // as `done` reaches `count`, possibly while this loop is still finishing.
        const std::byte* const data = lane.data;
        const std::size_t bytes = lane.bytes, chunk = lane.chunk, count = lane.count;
        std::uint32_t* const crcs = lane.crcs.data();
        const auto deadline = lane.deadline;
        const auto stopped = [&] { return failed_.load(std::memory_order_acquire) || lane.stop.load(std::memory_order_relaxed); };
        for (std::size_t k = 0; k < count; ++k) {
            const auto ready = [&] { return lane.ready.load(std::memory_order_acquire) > k; };
            if (!dist::wait_until(deadline, ready, stopped, [] { _mm_pause(); })) {
                if (!stopped()) {
                    try { fail(error_message("CRC input timed out"), pair::FailureReason::deadline); } catch (...) {}
                }
                break;
            }
            const std::size_t off = k * chunk, n = std::min(chunk, bytes - off);
            crcs[k] = Traits::crc32c(data + off, n);
            lane.done.store(k + 1, std::memory_order_release);
        }
    }
}

template<class Traits, class OptionsType>
void HipBulkChannel<Traits, OptionsType>::post_lane(Lane& lane, const std::byte* data, std::size_t bytes, std::size_t ready, Clock::time_point deadline) {
    lane.data = data;
    lane.deadline = deadline;
    lane.bytes = bytes;
    lane.chunk = options_.chunk;
    lane.count = (bytes + options_.chunk - 1) / options_.chunk;
    lane.done.store(0, std::memory_order_relaxed);
    lane.ready.store(ready, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> g(lane.mutex);
        lane.generation.fetch_add(1, std::memory_order_release);
    }
    lane.wake.notify_one();
}

template<class Traits, class OptionsType>
void HipBulkChannel<Traits, OptionsType>::wait_lane(Lane& lane, Clock::time_point deadline) {
    const auto done = [&] { return lane.done.load(std::memory_order_acquire) >= lane.count; };
    const auto stop = [&] { return stop_.load(std::memory_order_relaxed) || failed_.load(std::memory_order_acquire); };
    if (!dist::wait_until(deadline, done, stop, [] { _mm_pause(); }))
        fail(error_message("CRC completion cancelled or timed out"), pair::FailureReason::deadline);
}

template<class Traits, class OptionsType>
void HipBulkChannel<Traits, OptionsType>::process(const Job& job) {
    const auto t0 = Clock::now();
    const auto deadline = t0 + options_.timeout;
    const auto ready = [&] { return __atomic_load_n(&flags_host_[kTxFlag], __ATOMIC_ACQUIRE) >= job.sequence; };
    const auto stop = [&] { return stop_.load(std::memory_order_relaxed) || failed_.load(std::memory_order_acquire); };
    if (!dist::wait_until(deadline, ready, stop, [] { _mm_pause(); }))
        fail(error_message("producer of sequence ") + std::to_string(job.sequence) + " cancelled or timed out",
             pair::FailureReason::deadline);
    const auto t1 = Clock::now();
    std::byte* tx = tx_slot(job.sequence);
    std::byte* rx = rx_slot(job.sequence);
    const std::size_t count = (job.bytes + options_.chunk - 1) / options_.chunk;
    if (options_.crc) post_lane(tx_lane_, tx, job.bytes, count, deadline);  // the TX slot is complete: every chunk is ready
    const Header mine = Traits::header(options_, job.sequence, job.bytes, job.tag);
    const auto kind = static_cast<std::uint32_t>(job.tag.kind);
    std::unique_lock<std::mutex> guard(pipeline_mutex_, std::defer_lock);
    if (pipeline_) {
        guard.lock();
        if (failed_.load(std::memory_order_acquire)) throw std::runtime_error(error_message("bulk exchange cancelled"));
    }
    BulkPipeline run(*transport_, count > 1 ? pipeline_ : nullptr, {tx, job.bytes});
    const auto wire = [&](std::span<const std::byte> out, std::span<std::byte> in) {
        peer_wait_.measure(kind, [&] { run.exchange(out, in); });
    };
    unsigned published = 0;
    const auto landed = [&](std::size_t chunks) {
        if (job.tag.timing != nullptr && chunks == count) job.tag.timing->last_byte = Clock::now();
        publish_slabs(job, std::min(chunks * options_.chunk, job.bytes), published);
        if (options_.crc) rx_lane_.ready.store(chunks, std::memory_order_release);
    };
    const auto tx_crcs = [&] { wait_lane(tx_lane_, deadline); return static_cast<const std::uint32_t*>(tx_lane_.crcs.data()); };
    const auto start_rx = [&] { post_lane(rx_lane_, rx, job.bytes, 0, deadline); };
    const auto rx_crcs = [&] { wait_lane(rx_lane_, deadline); return rx_lane_.crcs.data(); };
    FrameResult<Header> peer;
    try {
        if (!negotiated_) {
            // The chunk size and CRC bit fix the message sizes of the joined form.
            if (options_.joined)
                forms_ = negotiate_frame_forms(wire, frame_rendezvous | frame_joined, mine.chunk);
            negotiated_ = true;
        }
        peer = frame_.exchange(wire, forms_, mine, Traits::kTrailerMagic, std::span(tx, stride_), std::span(rx, stride_),
                               job.bytes, options_.chunk, options_.crc,
                               Traits::same_identity, start_rx, landed, tx_crcs, rx_crcs);
    } catch (const std::exception& e) {
        run.cancel();
        if (guard.owns_lock()) guard.unlock();
        if (failed_.load()) throw;
        fail(error_message(e.what()));
    }
    if (guard.owns_lock()) guard.unlock();
    const auto t2 = peer.landed;
    auto previous = __atomic_load_n(&flags_host_[kRxFlag], __ATOMIC_RELAXED);
    if (previous == ~std::uint64_t{0} ||
        !__atomic_compare_exchange_n(&flags_host_[kRxFlag], &previous, job.sequence, false, __ATOMIC_RELEASE, __ATOMIC_RELAXED))
        return;
    if (job.tag.slab_bytes != 0) {
        const unsigned last = row_slab_count(job.bytes, job.tag.slab_bytes) - 1U;
        if (job.tag.timing != nullptr) job.tag.timing->flag[last] = Clock::now();
        publish_flag(flags_host_ + slab_flag(job.sequence, options_.depth, last), job.sequence);
    }
    const auto t3 = Clock::now();
    std::lock_guard<std::mutex> g(stats_mutex_);
    stats_.exchanges += 1;
    stats_.bytes += job.bytes;
    stats_.producer_wait += seconds(t0, t1);
    stats_.wire += seconds(t1, t2);
    stats_.tail += seconds(t2, t3);
}

template<class Traits, class OptionsType>
void HipBulkChannel<Traits, OptionsType>::run() {
    auto last = Clock::now();
    const auto idle = std::chrono::microseconds(options_.idle_spin_us);
    try {
        while (!stop_.load(std::memory_order_relaxed)) {
            const std::uint64_t d = done_.load(std::memory_order_relaxed);
            if (d < posted_.load(std::memory_order_acquire)) {
                process(jobs_[d % kQueue]);
                done_.store(d + 1, std::memory_order_release);
                last = Clock::now();
                continue;
            }
            if (Clock::now() - last < idle) {
                _mm_pause();
                continue;
            }
            std::unique_lock<std::mutex> lock(mutex_);
            sleeping_.store(true, std::memory_order_seq_cst);
            wake_.wait(lock, [&] { return stop_.load() || done_.load() < posted_.load(std::memory_order_seq_cst); });
            sleeping_.store(false, std::memory_order_seq_cst);
            last = Clock::now();
        }
    } catch (const std::exception& e) {
        try { fail(e.what(), pair::FailureReason::worker); } catch (...) {}
    }
}

}  // namespace strix::xport
