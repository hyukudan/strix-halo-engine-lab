#pragma once
// Shared HIP utility for early hipStreamNonBlocking creation and clock64-based
// hardware queue concurrency probing across all HIP models (Nano, Flash, DS41).
//
// Why early creation matters on ROCm:
//   Creating non-blocking streams BEFORE any synchronous hipMemcpy / default-
//   stream work gives the ROCm runtime a clean chance to map distinct streams
//   onto separate hardware queues (controlled by GPU_MAX_HW_QUEUES, e.g. =2).
//
// Note on layering:
//   Reads GPU_MAX_HW_QUEUES through strix::envcfg::lookup_unrecorded (never raw
//   std::getenv). Probe kernel uses a bounded clock64() loop (no atomic
//   spin-wait loop).
#include "strix/env_flags.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

namespace strix::hip::core {

struct HwQueueEnv {
    bool is_set = false;
    bool valid = false;
    int value = 0;
    std::string raw;
};

// Safely inspect GPU_MAX_HW_QUEUES without throwing on malformed values.
inline HwQueueEnv read_gpu_max_hw_queues_env() noexcept {
    HwQueueEnv info{};
    const char* v = ::strix::envcfg::lookup_unrecorded("GPU_MAX_HW_QUEUES");
    if (v == nullptr || v[0] == '\0') return info;
    info.is_set = true;
    try {
        info.raw = v;
    } catch (...) {
        // Ignore allocation failure in noexcept diagnostic helper.
    }
    char* end = nullptr;
    errno = 0;
    const long parsed = std::strtol(v, &end, 10);
    if (errno == 0 && end != v && *end == '\0' && parsed >= 0 && parsed <= 1024) {
        info.valid = true;
        info.value = static_cast<int>(parsed);
    }
    return info;
}

struct QueueConcurrencyReport {
    std::size_t num_streams = 0;
    unsigned distinct_hw_queues = 0;
    bool concurrent = false;
    HwQueueEnv env{};
    std::vector<std::uint64_t> start_cycles;
    std::vector<std::uint64_t> end_cycles;
    std::uint64_t min_duration_cycles = 0;
    std::uint64_t max_overlap_cycles = 0;
    double overlap_ratio = 0.0;
    int hip_error_code = 0;
    std::string note;

    [[nodiscard]] bool ok() const noexcept { return hip_error_code == 0; }

    [[nodiscard]] std::string summary() const {
        std::ostringstream oss;
        oss << "hw_queue_probe: streams=" << num_streams
            << " distinct_hw_queues=" << distinct_hw_queues
            << " concurrent=" << (concurrent ? "yes" : "no")
            << " overlap_ratio=" << overlap_ratio
            << " max_overlap_cycles=" << max_overlap_cycles
            << " min_duration_cycles=" << min_duration_cycles
            << " GPU_MAX_HW_QUEUES=";
        if (!env.is_set) {
            oss << "<unset>";
        } else if (env.valid) {
            oss << env.value;
        } else {
            oss << "<invalid:'" << env.raw << "'>";
        }
        if (hip_error_code != 0) oss << " hip_error=" << hip_error_code;
        if (!note.empty()) oss << " (" << note << ")";
        return oss.str();
    }
};

// Pure-host interval analysis: given [start[i], end[i]] per stream, computes:
//   - max pairwise overlap cycles and overlap_ratio = max_overlap / min_duration
//   - distinct_hw_queues: maximum number of mutually overlapping streams
//     (sweep-line peak concurrency after filtering degenerate zero-length spans)
//   - concurrent: true when max pairwise overlap ratio >= min_overlap_ratio
//     and at least two streams overlap.
inline QueueConcurrencyReport analyze_stream_intervals(
    const std::vector<std::uint64_t>& start_cycles,
    const std::vector<std::uint64_t>& end_cycles,
    double min_overlap_ratio = 0.15) {
    QueueConcurrencyReport report{};
    const std::size_t n = std::min(start_cycles.size(), end_cycles.size());
    report.num_streams = n;
    report.env = read_gpu_max_hw_queues_env();
    report.start_cycles.assign(start_cycles.begin(), start_cycles.begin() + static_cast<std::ptrdiff_t>(n));
    report.end_cycles.assign(end_cycles.begin(), end_cycles.begin() + static_cast<std::ptrdiff_t>(n));
    if (n == 0) return report;

    std::uint64_t min_dur = UINT64_MAX;
    for (std::size_t i = 0; i < n; ++i) {
        if (end_cycles[i] > start_cycles[i]) {
            min_dur = std::min(min_dur, end_cycles[i] - start_cycles[i]);
        }
    }
    if (min_dur == UINT64_MAX) {
        report.note = "all probe intervals had zero duration";
        return report;
    }
    report.min_duration_cycles = min_dur;

    // Pairwise overlap computation.
    std::uint64_t max_ov = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (end_cycles[i] <= start_cycles[i]) continue;
        for (std::size_t j = i + 1; j < n; ++j) {
            if (end_cycles[j] <= start_cycles[j]) continue;
            const std::uint64_t lo = std::max(start_cycles[i], start_cycles[j]);
            const std::uint64_t hi = std::min(end_cycles[i], end_cycles[j]);
            if (hi > lo) max_ov = std::max(max_ov, hi - lo);
        }
    }
    report.max_overlap_cycles = max_ov;
    report.overlap_ratio = static_cast<double>(max_ov) / static_cast<double>(min_dur);

    // Sweep-line peak concurrency to estimate distinct active HW queues.
    struct Event {
        std::uint64_t t;
        int delta;  // -1 before +1 on ties so touching intervals do not count as overlapping
    };
    std::vector<Event> events;
    events.reserve(n * 2);
    for (std::size_t i = 0; i < n; ++i) {
        if (end_cycles[i] <= start_cycles[i]) continue;
        events.push_back(Event{start_cycles[i], +1});
        events.push_back(Event{end_cycles[i], -1});
    }
    std::sort(events.begin(), events.end(), [](const Event& a, const Event& b) {
        if (a.t != b.t) return a.t < b.t;
        return a.delta < b.delta;
    });
    int active = 0;
    int peak = 0;
    for (const Event& e : events) {
        active += e.delta;
        if (active > peak) peak = active;
    }

    report.concurrent = (n >= 2) && (peak >= 2) && (report.overlap_ratio >= min_overlap_ratio);
    report.distinct_hw_queues = report.concurrent ? static_cast<unsigned>(peak) : 1U;
    if (report.env.is_set && report.env.valid && report.env.value == 1 && !report.concurrent) {
        report.note = "serialized as expected with GPU_MAX_HW_QUEUES=1";
    } else if (!report.concurrent && n >= 2) {
        report.note = "streams appear serialized; ensure early creation before sync hipMemcpy and GPU_MAX_HW_QUEUES>=2";
    }
    return report;
}

#if defined(__HIPCC__)

// Lightweight bounded clock64() delay kernel used to detect real stream overlap.
// Uses a strict iteration guard so it can never hang even on unusual clock behavior.
static __global__ void hw_queue_clock_probe_kernel(
    std::uint64_t* __restrict__ out_start,
    std::uint64_t* __restrict__ out_end,
    std::uint64_t hold_cycles,
    std::uint64_t max_iters) {
    if (threadIdx.x != 0U || blockIdx.x != 0U) return;
    const std::uint64_t t0 = static_cast<std::uint64_t>(clock64());
    std::uint64_t t1 = t0;
    std::uint64_t iters = 0;
    while ((t1 - t0) < hold_cycles && iters < max_iters) {
        t1 = static_cast<std::uint64_t>(clock64());
        ++iters;
    }
    out_start[0] = t0;
    out_end[0] = t1;
}

// Early-created fixed-size RAII set of hipStreamNonBlocking streams.
// Construct this immediately after hipSetDevice() and BEFORE any synchronous hipMemcpy.
template <std::size_t N>
class NonBlockingStreamSet {
public:
    NonBlockingStreamSet() = default;

    explicit NonBlockingStreamSet(bool create_now, bool before_sync_memcpy = true)
        : created_before_sync_memcpy_(before_sync_memcpy) {
        if (create_now) init(before_sync_memcpy);
    }

    ~NonBlockingStreamSet() { reset(); }

    NonBlockingStreamSet(const NonBlockingStreamSet&) = delete;
    NonBlockingStreamSet& operator=(const NonBlockingStreamSet&) = delete;

    NonBlockingStreamSet(NonBlockingStreamSet&& other) noexcept
        : streams_(other.streams_),
          valid_(other.valid_),
          last_error_(other.last_error_),
          created_before_sync_memcpy_(other.created_before_sync_memcpy_) {
        other.streams_.fill(nullptr);
        other.valid_ = false;
        other.last_error_ = hipSuccess;
        other.created_before_sync_memcpy_ = false;
    }

    NonBlockingStreamSet& operator=(NonBlockingStreamSet&& other) noexcept {
        if (this != &other) {
            reset();
            streams_ = other.streams_;
            valid_ = other.valid_;
            last_error_ = other.last_error_;
            created_before_sync_memcpy_ = other.created_before_sync_memcpy_;
            other.streams_.fill(nullptr);
            other.valid_ = false;
            other.last_error_ = hipSuccess;
            other.created_before_sync_memcpy_ = false;
        }
        return *this;
    }

    hipError_t init(bool before_sync_memcpy = true) noexcept {
        reset();
        created_before_sync_memcpy_ = before_sync_memcpy;
        for (std::size_t i = 0; i < N; ++i) {
            const hipError_t err = hipStreamCreateWithFlags(&streams_[i], hipStreamNonBlocking);
            if (err != hipSuccess) {
                last_error_ = err;
                reset();
                last_error_ = err;
                return err;
            }
        }
        valid_ = true;
        last_error_ = hipSuccess;
        return hipSuccess;
    }

    void reset() noexcept {
        for (std::size_t i = 0; i < N; ++i) {
            if (streams_[i] != nullptr) {
                (void)hipStreamDestroy(streams_[i]);
                streams_[i] = nullptr;
            }
        }
        valid_ = false;
        last_error_ = hipSuccess;
    }

    hipError_t sync_all() const noexcept {
        hipError_t first_err = hipSuccess;
        for (std::size_t i = 0; i < N; ++i) {
            if (streams_[i] == nullptr) continue;
            const hipError_t err = hipStreamSynchronize(streams_[i]);
            if (err != hipSuccess && first_err == hipSuccess) first_err = err;
        }
        return first_err;
    }

    [[nodiscard]] constexpr std::size_t size() const noexcept { return N; }
    [[nodiscard]] bool all_valid() const noexcept { return valid_; }
    [[nodiscard]] bool created_before_sync_memcpy() const noexcept { return created_before_sync_memcpy_; }
    [[nodiscard]] hipError_t last_error() const noexcept { return last_error_; }
    [[nodiscard]] hipStream_t operator[](std::size_t i) const noexcept { return streams_[i]; }
    [[nodiscard]] const hipStream_t* data() const noexcept { return streams_.data(); }

private:
    std::array<hipStream_t, N> streams_{};
    bool valid_ = false;
    hipError_t last_error_ = hipSuccess;
    bool created_before_sync_memcpy_ = false;
};

// Dynamic-size RAII array of hipStreamNonBlocking streams.
class NonBlockingStreamArray {
public:
    NonBlockingStreamArray() = default;
    ~NonBlockingStreamArray() { reset(); }

    NonBlockingStreamArray(const NonBlockingStreamArray&) = delete;
    NonBlockingStreamArray& operator=(const NonBlockingStreamArray&) = delete;

    NonBlockingStreamArray(NonBlockingStreamArray&& other) noexcept
        : streams_(std::move(other.streams_)),
          valid_(other.valid_),
          last_error_(other.last_error_),
          created_before_sync_memcpy_(other.created_before_sync_memcpy_) {
        other.valid_ = false;
        other.last_error_ = hipSuccess;
        other.created_before_sync_memcpy_ = false;
    }

    NonBlockingStreamArray& operator=(NonBlockingStreamArray&& other) noexcept {
        if (this != &other) {
            reset();
            streams_ = std::move(other.streams_);
            valid_ = other.valid_;
            last_error_ = other.last_error_;
            created_before_sync_memcpy_ = other.created_before_sync_memcpy_;
            other.valid_ = false;
            other.last_error_ = hipSuccess;
            other.created_before_sync_memcpy_ = false;
        }
        return *this;
    }

    hipError_t init(std::size_t count, bool before_sync_memcpy = true) noexcept {
        reset();
        created_before_sync_memcpy_ = before_sync_memcpy;
        try {
            streams_.assign(count, nullptr);
        } catch (...) {
            last_error_ = hipErrorOutOfMemory;
            return last_error_;
        }
        for (std::size_t i = 0; i < count; ++i) {
            const hipError_t err = hipStreamCreateWithFlags(&streams_[i], hipStreamNonBlocking);
            if (err != hipSuccess) {
                last_error_ = err;
                reset();
                last_error_ = err;
                return err;
            }
        }
        valid_ = (count > 0);
        last_error_ = hipSuccess;
        return hipSuccess;
    }

    void reset() noexcept {
        for (hipStream_t s : streams_) {
            if (s != nullptr) (void)hipStreamDestroy(s);
        }
        streams_.clear();
        valid_ = false;
        last_error_ = hipSuccess;
    }

    hipError_t sync_all() const noexcept {
        hipError_t first_err = hipSuccess;
        for (hipStream_t s : streams_) {
            if (s == nullptr) continue;
            const hipError_t err = hipStreamSynchronize(s);
            if (err != hipSuccess && first_err == hipSuccess) first_err = err;
        }
        return first_err;
    }

    [[nodiscard]] std::size_t size() const noexcept { return streams_.size(); }
    [[nodiscard]] bool all_valid() const noexcept { return valid_; }
    [[nodiscard]] bool created_before_sync_memcpy() const noexcept { return created_before_sync_memcpy_; }
    [[nodiscard]] hipError_t last_error() const noexcept { return last_error_; }
    [[nodiscard]] hipStream_t operator[](std::size_t i) const noexcept { return streams_[i]; }
    [[nodiscard]] const hipStream_t* data() const noexcept { return streams_.data(); }

private:
    std::vector<hipStream_t> streams_;
    bool valid_ = false;
    hipError_t last_error_ = hipSuccess;
    bool created_before_sync_memcpy_ = false;
};

// Convenience factory: allocate a pair of hipStreamNonBlocking streams early.
inline NonBlockingStreamSet<2> create_early_stream_pair(bool before_sync_memcpy = true) noexcept {
    NonBlockingStreamSet<2> pair;
    (void)pair.init(before_sync_memcpy);
    return pair;
}

// Probe whether `streams[0..count)` can execute concurrently on distinct ROCm HW queues.
// Launches one short warmup pass, then back-to-back clock64() delay kernels across all
// streams with no intervening sync, and analyzes interval overlap.
inline QueueConcurrencyReport probe_streams_concurrent(
    const hipStream_t* streams,
    std::size_t count,
    std::uint64_t hold_cycles = 20000000ULL,
    double min_overlap_ratio = 0.15) {
    QueueConcurrencyReport report{};
    report.num_streams = count;
    report.env = read_gpu_max_hw_queues_env();
    if (streams == nullptr || count == 0) {
        report.hip_error_code = static_cast<int>(hipErrorInvalidValue);
        report.note = "empty stream list";
        return report;
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (streams[i] == nullptr) {
            report.hip_error_code = static_cast<int>(hipErrorInvalidResourceHandle);
            report.note = "null stream handle in probe";
            return report;
        }
    }

    const std::size_t total_u64 = count * 2U;
    std::uint64_t* d_ts = nullptr;
    hipError_t err = hipMalloc(reinterpret_cast<void**>(&d_ts), total_u64 * sizeof(std::uint64_t));
    if (err != hipSuccess) {
        report.hip_error_code = static_cast<int>(err);
        report.note = "hipMalloc failed";
        return report;
    }

    auto cleanup = [&]() noexcept {
        if (d_ts != nullptr) {
            (void)hipFree(d_ts);
            d_ts = nullptr;
        }
    };

    // Short warmup so HIP queues are materialized and the kernel binary is resident.
    const std::uint64_t warmup_cycles = std::max<std::uint64_t>(100000ULL, hold_cycles / 10ULL);
    const std::uint64_t max_iters_warmup = std::max<std::uint64_t>(1000000ULL, warmup_cycles * 4ULL);
    for (std::size_t i = 0; i < count; ++i) {
        hipLaunchKernelGGL(
            hw_queue_clock_probe_kernel, dim3(1), dim3(1), 0, streams[i],
            d_ts + i, d_ts + count + i, warmup_cycles, max_iters_warmup);
    }
    for (std::size_t i = 0; i < count; ++i) {
        err = hipStreamSynchronize(streams[i]);
        if (err != hipSuccess) {
            cleanup();
            report.hip_error_code = static_cast<int>(err);
            report.note = "warmup sync failed";
            return report;
        }
    }

    // Timed overlap probe: enqueue all streams before synchronizing any stream.
    const std::uint64_t max_iters = std::max<std::uint64_t>(10000000ULL, hold_cycles * 4ULL);
    for (std::size_t i = 0; i < count; ++i) {
        hipLaunchKernelGGL(
            hw_queue_clock_probe_kernel, dim3(1), dim3(1), 0, streams[i],
            d_ts + i, d_ts + count + i, hold_cycles, max_iters);
    }
    err = hipGetLastError();
    if (err != hipSuccess) {
        cleanup();
        report.hip_error_code = static_cast<int>(err);
        report.note = "probe kernel launch failed";
        return report;
    }

    for (std::size_t i = 0; i < count; ++i) {
        err = hipStreamSynchronize(streams[i]);
        if (err != hipSuccess) {
            cleanup();
            report.hip_error_code = static_cast<int>(err);
            report.note = "probe sync failed";
            return report;
        }
    }

    std::vector<std::uint64_t> h_ts(total_u64, 0);
    err = hipMemcpy(h_ts.data(), d_ts, total_u64 * sizeof(std::uint64_t), hipMemcpyDeviceToHost);
    cleanup();
    if (err != hipSuccess) {
        report.hip_error_code = static_cast<int>(err);
        report.note = "timestamp copy failed";
        return report;
    }

    std::vector<std::uint64_t> starts(h_ts.begin(), h_ts.begin() + static_cast<std::ptrdiff_t>(count));
    std::vector<std::uint64_t> ends(h_ts.begin() + static_cast<std::ptrdiff_t>(count), h_ts.end());
    report = analyze_stream_intervals(starts, ends, min_overlap_ratio);
    return report;
}

template <std::size_t N>
inline QueueConcurrencyReport probe_streams_concurrent(
    const NonBlockingStreamSet<N>& set,
    std::uint64_t hold_cycles = 20000000ULL,
    double min_overlap_ratio = 0.15) {
    return probe_streams_concurrent(set.data(), set.size(), hold_cycles, min_overlap_ratio);
}

inline QueueConcurrencyReport probe_streams_concurrent(
    const NonBlockingStreamArray& arr,
    std::uint64_t hold_cycles = 20000000ULL,
    double min_overlap_ratio = 0.15) {
    return probe_streams_concurrent(arr.data(), arr.size(), hold_cycles, min_overlap_ratio);
}

inline QueueConcurrencyReport probe_streams_concurrent(
    hipStream_t a,
    hipStream_t b,
    std::uint64_t hold_cycles = 20000000ULL,
    double min_overlap_ratio = 0.15) {
    const hipStream_t pair[2] = {a, b};
    return probe_streams_concurrent(pair, 2U, hold_cycles, min_overlap_ratio);
}

#endif  // defined(__HIPCC__)

}  // namespace strix::hip::core
