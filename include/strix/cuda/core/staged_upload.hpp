#pragma once
#include "strix/weight/direct_alignment.hpp"

// Shared portable positioned file reader and bounded pinned H2D staging ring for CUDA weight loading.
// Overlaps multi-threaded positioned/direct NVMe reads (or host unpack) with asynchronous H2D DMA on a
// dedicated non-blocking copy stream with staging sized to the largest indivisible task.

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

#if __has_include(<cuda_runtime_api.h>)
#include <cuda_runtime_api.h>
#define STRIX_CUDA_STAGED_UPLOAD_HAS_RUNTIME 1
#endif

namespace strix::cuda::core {

// Portable lock-free positioned file reader (Win32 OVERLAPPED + optional NO_BUFFERING; POSIX pread + optional O_DIRECT).
// Safe for concurrent reads from multiple worker threads without mutex contention.
class PositionedFile {
public:
    static constexpr std::uint64_t kAlign = 4096U;

    PositionedFile() = default;
    explicit PositionedFile(const std::filesystem::path& path) { open(path); }
    ~PositionedFile() { close(); }

    PositionedFile(const PositionedFile&) = delete;
    PositionedFile& operator=(const PositionedFile&) = delete;

    PositionedFile(PositionedFile&& other) noexcept { move_from(std::move(other)); }
    PositionedFile& operator=(PositionedFile&& other) noexcept {
        if (this != &other) {
            close();
            move_from(std::move(other));
        }
        return *this;
    }

    void open(const std::filesystem::path& path, bool unbuffered = true) {
        close();
#ifdef _WIN32
        overlapped_ = CreateFileW(path.c_str(), GENERIC_READ,
                                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                                  FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (overlapped_ == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("staged upload: cannot open " + path.string());
        }
        if (!unbuffered) return;
        std::uint64_t align = kAlign;
        FILE_STORAGE_INFO storage{};
        if (GetFileInformationByHandleEx(overlapped_, FileStorageInfo, &storage, sizeof storage)) {
            const std::uint64_t sector = std::max<std::uint64_t>(
                storage.LogicalBytesPerSector, storage.PhysicalBytesPerSectorForAtomicity);
            if (sector > align) align = sector;
        }
        if (align <= kAlign && (align & (align - 1U)) == 0U) {
            direct_ = CreateFileW(path.c_str(), GENERIC_READ,
                                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                                  FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING, nullptr);
            if (direct_ != INVALID_HANDLE_VALUE) direct_align_ = align;
        }
#else
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) {
            throw std::runtime_error("staged upload: cannot open " + path.string() + ": " + std::strerror(errno));
        }
        if (!unbuffered) return;
#if defined(__linux__)
        direct_fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        direct_align_ = direct_fd_ >= 0 ? ::strix::weight::direct_alignment(direct_fd_) : kAlign;
#endif
#endif
    }

    void close() noexcept {
#ifdef _WIN32
        if (direct_ != INVALID_HANDLE_VALUE) {
            CloseHandle(direct_);
            direct_ = INVALID_HANDLE_VALUE;
        }
        if (overlapped_ != INVALID_HANDLE_VALUE) {
            CloseHandle(overlapped_);
            overlapped_ = INVALID_HANDLE_VALUE;
        }
        direct_align_ = kAlign;
        direct_fallbacks_.store(0U, std::memory_order_relaxed);
        buffered_bytes_.store(0U, std::memory_order_relaxed);
#else
        if (direct_fd_ >= 0) {
            ::close(direct_fd_);
            direct_fd_ = -1;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        direct_align_ = kAlign;
        direct_fallbacks_.store(0U, std::memory_order_relaxed);
        buffered_bytes_.store(0U, std::memory_order_relaxed);
#endif
    }

    [[nodiscard]] bool is_open() const noexcept {
#ifdef _WIN32
        return overlapped_ != INVALID_HANDLE_VALUE;
#else
        return fd_ >= 0;
#endif
    }

    [[nodiscard]] bool has_direct() const noexcept {
#ifdef _WIN32
        return direct_ != INVALID_HANDLE_VALUE;
#else
        return direct_fd_ >= 0;
#endif
    }

    [[nodiscard]] std::uint64_t alignment() const noexcept { return direct_align_; }

    // Count of direct (NO_BUFFERING / O_DIRECT) read attempts that failed and fell back to buffered I/O.
    [[nodiscard]] std::uint64_t direct_fallbacks() const noexcept {
        return direct_fallbacks_.load(std::memory_order_relaxed);
    }

    // Total bytes satisfied through the buffered file handle (either direct unavailable or fallback).
    [[nodiscard]] std::uint64_t buffered_bytes() const noexcept {
        return buffered_bytes_.load(std::memory_order_relaxed);
    }

    // Lock-free positioned read of exactly `bytes` at `offset` into `dst`.
    void read_exact(std::uint64_t offset, std::uint64_t bytes, void* dst, std::size_t capacity = 0) const {
        if (bytes == 0U) return;
        if (!is_open()) throw std::runtime_error("staged upload: file is not open");
        const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(dst);
        // A short head/tail can borrow unused staging space. On EOF or direct
        // read failure retry only the requested range through the buffered fd.
        const auto mask = direct_align_ - 1U;
        const auto head = offset & mask;
        const auto padded = (head + bytes + mask) & ~mask;
        if (has_direct() && !(addr & mask) && padded >= bytes &&
            (padded == bytes || padded <= capacity)) {
#ifdef _WIN32
            const bool ok = read_overlapped(direct_, offset - head, padded, dst);
#else
            const bool ok = read_pread(direct_fd_, offset - head, padded, dst);
#endif
            if (ok) {
                if (head) std::memmove(dst, static_cast<std::uint8_t*>(dst) + head, bytes);
                return;
            }
            direct_fallbacks_.fetch_add(1U, std::memory_order_relaxed);
        }
#ifdef _WIN32
        if (!read_overlapped(overlapped_, offset, bytes, dst)) {
            throw std::runtime_error("staged upload: positioned ReadFile failed");
        }
#else
        if (!read_pread(fd_, offset, bytes, dst)) {
            throw std::runtime_error("staged upload: positioned pread failed");
        }
#endif
        buffered_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    }

private:
    void move_from(PositionedFile&& other) noexcept {
#ifdef _WIN32
        overlapped_ = std::exchange(other.overlapped_, INVALID_HANDLE_VALUE);
        direct_ = std::exchange(other.direct_, INVALID_HANDLE_VALUE);
        direct_align_ = std::exchange(other.direct_align_, kAlign);
#else
        fd_ = std::exchange(other.fd_, -1);
        direct_fd_ = std::exchange(other.direct_fd_, -1);
        direct_align_ = std::exchange(other.direct_align_, kAlign);
#endif
        direct_fallbacks_.store(other.direct_fallbacks_.exchange(0U, std::memory_order_relaxed),
                                std::memory_order_relaxed);
        buffered_bytes_.store(other.buffered_bytes_.exchange(0U, std::memory_order_relaxed),
                              std::memory_order_relaxed);
    }

#ifdef _WIN32
    static HANDLE thread_event() {
        struct EventOwner {
            HANDLE handle = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            ~EventOwner() {
                if (handle != nullptr) CloseHandle(handle);
            }
        };
        thread_local EventOwner owner;
        if (owner.handle == nullptr) throw std::runtime_error("staged upload: cannot create event");
        return owner.handle;
    }

    static bool read_overlapped(HANDLE handle, std::uint64_t offset, std::uint64_t bytes, void* dst) {
        auto* out = static_cast<std::uint8_t*>(dst);
        const HANDLE ev = thread_event();
        constexpr std::uint64_t kMaxChunk = std::uint64_t{1} << 30U;
        while (bytes > 0U) {
            const DWORD want = static_cast<DWORD>(std::min<std::uint64_t>(bytes, kMaxChunk));
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(offset & 0xffffffffULL);
            ov.OffsetHigh = static_cast<DWORD>(offset >> 32U);
            ov.hEvent = ev;
            ResetEvent(ev);
            DWORD got = 0;
            if (!ReadFile(handle, out, want, &got, &ov)) {
                const DWORD err = GetLastError();
                if (err != ERROR_IO_PENDING) return false;
                if (!GetOverlappedResult(handle, &ov, &got, TRUE)) return false;
            }
            if (got == 0) return false;
            out += got;
            offset += got;
            bytes -= got;
        }
        return true;
    }

    HANDLE overlapped_ = INVALID_HANDLE_VALUE;
    HANDLE direct_ = INVALID_HANDLE_VALUE;
    std::uint64_t direct_align_ = kAlign;
#else
    static bool read_pread(int fd, std::uint64_t offset, std::uint64_t bytes, void* dst) noexcept {
        auto* out = static_cast<std::uint8_t*>(dst);
        while (bytes > 0U) {
            const ssize_t got = ::pread(fd, out, static_cast<std::size_t>(bytes), static_cast<off_t>(offset));
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) return false;
            out += got;
            offset += static_cast<std::uint64_t>(got);
            bytes -= static_cast<std::uint64_t>(got);
        }
        return true;
    }

    int fd_ = -1;
    int direct_fd_ = -1;
    std::uint64_t direct_align_ = kAlign;
#endif
    mutable std::atomic<std::uint64_t> direct_fallbacks_{0U};
    mutable std::atomic<std::uint64_t> buffered_bytes_{0U};
};

// Splits a byte range into chunks bounded by `max_chunk`, aligning interior split points to `align`
// so positioned direct I/O hits the unbuffered fast path on whole pages.
struct UploadChunk {
    std::size_t range_index = 0;
    std::uint64_t range_offset = 0;
    std::size_t bytes = 0;
};

[[nodiscard]] inline std::vector<UploadChunk> plan_aligned_chunks(std::span<const std::pair<std::uint64_t, std::size_t>> file_offset_and_bytes,
                                                                  std::size_t max_chunk,
                                                                  std::uint64_t align = PositionedFile::kAlign) {
    if (max_chunk == 0U) throw std::invalid_argument("staged upload: max_chunk must be positive");
    const std::uint64_t step_align = (align > 0U && (align & (align - 1U)) == 0U && align <= max_chunk) ? align : 1U;
    std::vector<UploadChunk> chunks;
    for (std::size_t i = 0; i < file_offset_and_bytes.size(); ++i) {
        const std::uint64_t base_file_off = file_offset_and_bytes[i].first;
        const std::size_t total = file_offset_and_bytes[i].second;
        std::size_t done = 0U;
        while (done < total) {
            const std::size_t left = total - done;
            std::size_t take = std::min(left, max_chunk);
            if (step_align > 1U && take < left) {
                const std::uint64_t cur_off = base_file_off + done;
                const std::uint64_t rem = cur_off & (step_align - 1U);
                if (rem != 0U) {
                    const std::size_t to_align = static_cast<std::size_t>(step_align - rem);
                    if (to_align < left && to_align <= max_chunk) {
                        // First short unaligned head aligns all subsequent interior chunks to `step_align`.
                        take = to_align;
                    }
                } else {
                    const std::size_t aligned_take = take & ~static_cast<std::size_t>(step_align - 1U);
                    if (aligned_take > 0U) take = aligned_take;
                }
            }
            chunks.push_back({i, done, take});
            done += take;
        }
    }
    return chunks;
}

#ifdef STRIX_CUDA_STAGED_UPLOAD_HAS_RUNTIME

// Bounded pinned-host staging ring + dedicated non-blocking H2D copy stream.
// Pinned payload is `slots * slot_bytes` (4 x 8 MiB by default, larger for oversized parts), released on `release()` or destruction.
class PinnedUploadRing {
public:
    static constexpr std::size_t kDefaultSlots = 4U;
    static constexpr std::size_t kDefaultSlotBytes = std::size_t{8} << 20U;  // 8 MiB -> 32 MiB total ring

    struct FileRange {
        const PositionedFile* file = nullptr;
        std::uint64_t file_offset = 0;
        void* device_dst = nullptr;
        std::size_t bytes = 0;
    };

    explicit PinnedUploadRing(std::size_t slots = kDefaultSlots, std::size_t slot_bytes = kDefaultSlotBytes)
        : slot_count_(std::max<std::size_t>(slots, 2U)),
          slot_bytes_(std::max<std::size_t>(slot_bytes, PositionedFile::kAlign)) {}

    ~PinnedUploadRing() { release(); }

    PinnedUploadRing(const PinnedUploadRing&) = delete;
    PinnedUploadRing& operator=(const PinnedUploadRing&) = delete;

    [[nodiscard]] std::size_t slot_count() const noexcept { return slot_count_; }
    [[nodiscard]] std::size_t slot_bytes() const noexcept { return slot_bytes_; }
    [[nodiscard]] std::size_t peak_pinned_bytes() const noexcept { return initialized_ ? slot_count_ * slot_bytes_ : 0U; }
    [[nodiscard]] cudaStream_t stream() {
        ensure_initialized();
        return stream_;
    }

    // Asynchronous H2D upload from pageable host memory through the bounded pinned ring.
    void upload_from_host(void* device_dst, const void* host_src, std::size_t bytes) {
        if (bytes == 0U) return;
        ensure_initialized();
        const auto* src = static_cast<const std::uint8_t*>(host_src);
        auto* dst = static_cast<std::uint8_t*>(device_dst);
        std::size_t done = 0U;
        while (done < bytes) {
            const std::size_t take = std::min(slot_bytes_, bytes - done);
            Slot& slot = acquire_serial_slot();
            std::memcpy(slot.host, src + done, take);
            submit_slot_unlocked(slot, dst + done, take);
            done += take;
        }
    }

    // Pipelined parallel positioned-file -> pinned ring -> async H2D upload.
    void upload_file_ranges(std::span<const FileRange> ranges, unsigned max_workers = 0U) {
        if (ranges.empty()) return;
        std::vector<std::pair<std::uint64_t, std::size_t>> layout;
        layout.reserve(ranges.size());
        std::uint64_t alignment = 1U;
        for (const auto& r : ranges) {
            layout.emplace_back(r.file_offset, r.bytes);
            alignment = std::max(alignment, r.file->alignment());
        }
        const auto chunks = plan_aligned_chunks(layout, slot_bytes_, alignment);
        if (chunks.empty()) return;
        ensure_initialized();

        if (chunks.size() == 1U) {
            const auto& c = chunks.front();
            const auto& r = ranges[c.range_index];
            Slot& slot = acquire_serial_slot();
            r.file->read_exact(r.file_offset + c.range_offset, c.bytes, slot.host, slot_bytes_);
            submit_slot_unlocked(slot, static_cast<std::uint8_t*>(r.device_dst) + c.range_offset, c.bytes);
            return;
        }

        const unsigned workers = resolve_workers(chunks.size(), max_workers);
        run_parallel_chunks(
            chunks.size(), workers,
            [&](std::size_t idx, std::uint8_t* staging, void*& device_dst, std::size_t& bytes) {
                const auto& c = chunks[idx];
                const auto& r = ranges[c.range_index];
                r.file->read_exact(r.file_offset + c.range_offset, c.bytes, staging, slot_bytes_);
                device_dst = static_cast<std::uint8_t*>(r.device_dst) + c.range_offset;
                bytes = c.bytes;
            });
    }

    // Parallel host-generated/unpacked upload where each task fits within `slot_bytes()`.
    // `fill(task_index, staging_ptr, device_dst_out, bytes_out)` writes into `staging_ptr` (up to `slot_bytes()`).
    template <class FillFn>
    void upload_tasks_parallel(std::size_t task_count, FillFn&& fill, unsigned max_workers = 0U) {
        if (task_count == 0U) return;
        ensure_initialized();
        if (task_count == 1U) {
            Slot& slot = acquire_serial_slot();
            void* dst = nullptr;
            std::size_t bytes = 0U;
            fill(std::size_t{0U}, slot.host, dst, bytes);
            if (bytes > slot_bytes_) throw std::runtime_error("staged upload: task exceeds pinned slot capacity");
            if (bytes != 0U) submit_slot_unlocked(slot, dst, bytes);
            return;
        }
        const unsigned workers = resolve_workers(task_count, max_workers);
        run_parallel_chunks(task_count, workers, std::forward<FillFn>(fill));
    }

    // Enqueues a stream dependency so `consumer_stream` waits for all H2D copies submitted so far (zero host stall).
    void order_after(cudaStream_t consumer_stream) {
        if (!initialized_) return;
        check_cuda(cudaEventRecord(sync_event_, stream_), "record staged upload sync event");
        check_cuda(cudaStreamWaitEvent(consumer_stream, sync_event_, 0U), "wait staged upload sync event");
    }

    // Waits on the host until all queued H2D copies on this ring's copy stream complete.
    void drain() {
        if (!initialized_) return;
        check_cuda(cudaStreamSynchronize(stream_), "drain staged upload stream");
        for (auto& slot : slots_) slot.in_flight = false;
    }

    // Drains and releases all pinned host staging buffers and CUDA stream/event resources.
    void release() noexcept {
        if (!initialized_) return;
        (void)cudaSetDevice(device_);
        if (stream_ != nullptr) (void)cudaStreamSynchronize(stream_);
        for (auto& slot : slots_) {
            if (slot.event != nullptr) (void)cudaEventDestroy(slot.event);
            if (slot.host != nullptr) (void)cudaFreeHost(slot.host);
        }
        slots_.clear();
        if (sync_event_ != nullptr) {
            (void)cudaEventDestroy(sync_event_);
            sync_event_ = nullptr;
        }
        if (stream_ != nullptr) {
            (void)cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
        cursor_ = 0U;
        initialized_ = false;
    }

private:
    struct Slot {
        std::uint8_t* host = nullptr;
        cudaEvent_t event = nullptr;
        bool in_flight = false;
    };

    static void check_cuda(cudaError_t status, const char* what) {
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string("staged upload: ") + what + ": " + cudaGetErrorString(status));
        }
    }

    static unsigned default_workers() noexcept {
        const unsigned hw = std::thread::hardware_concurrency();
        return std::clamp(hw == 0U ? 4U : hw, 2U, 8U);
    }

    [[nodiscard]] unsigned resolve_workers(std::size_t jobs, unsigned max_workers) const noexcept {
        const unsigned requested = max_workers == 0U ? default_workers() : max_workers;
        const std::size_t capped = std::min<std::size_t>({jobs, slot_count_, static_cast<std::size_t>(requested)});
        return static_cast<unsigned>(std::max<std::size_t>(capped, 1U));
    }

    void ensure_initialized() {
        if (initialized_) return;
        check_cuda(cudaGetDevice(&device_), "get device");
        try {
            check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "create copy stream");
            check_cuda(cudaEventCreateWithFlags(&sync_event_, cudaEventDisableTiming), "create sync event");
            slots_.reserve(slot_count_);
            for (std::size_t i = 0; i < slot_count_; ++i) {
                Slot slot{};
                void* ptr = nullptr;
                check_cuda(cudaHostAlloc(&ptr, slot_bytes_, cudaHostAllocPortable), "allocate pinned staging slot");
                slot.host = static_cast<std::uint8_t*>(ptr);
                const auto ev_status = cudaEventCreateWithFlags(&slot.event, cudaEventDisableTiming);
                if (ev_status != cudaSuccess) {
                    (void)cudaFreeHost(slot.host);
                    check_cuda(ev_status, "create slot event");
                }
                slots_.push_back(slot);
            }
            initialized_ = true;
        } catch (...) {
            initialized_ = true;
            release();
            throw;
        }
    }

    Slot& acquire_serial_slot() {
        Slot& slot = slots_[cursor_];
        cursor_ = (cursor_ + 1U) % slots_.size();
        if (slot.in_flight) {
            check_cuda(cudaEventSynchronize(slot.event), "wait pinned staging slot");
            slot.in_flight = false;
        }
        return slot;
    }

    void submit_slot_unlocked(Slot& slot, void* device_dst, std::size_t bytes) {
        check_cuda(cudaMemcpyAsync(device_dst, slot.host, bytes, cudaMemcpyHostToDevice, stream_), "async H2D copy");
        check_cuda(cudaEventRecord(slot.event, stream_), "record slot event");
        slot.in_flight = true;
    }

    template <class FillFn>
    void run_parallel_chunks(std::size_t total_jobs, unsigned workers, FillFn&& fill) {
        std::deque<std::size_t> available;
        for (std::size_t i = 0; i < slots_.size(); ++i) available.push_back((cursor_ + i) % slots_.size());

        std::mutex pool_mutex;
        std::condition_variable pool_cv;
        std::mutex submit_mutex;
        std::atomic<std::size_t> next_job{0U};
        std::atomic<bool> failed{false};
        std::mutex err_mutex;
        std::exception_ptr first_error;

        const auto record_error = [&](std::exception_ptr e) {
            failed.store(true, std::memory_order_relaxed);
            std::lock_guard lock(err_mutex);
            if (!first_error) first_error = e;
        };

        auto worker_fn = [&] {
            try {
                check_cuda(cudaSetDevice(device_), "worker set device");
                for (;;) {
                    if (failed.load(std::memory_order_relaxed)) return;
                    const std::size_t job = next_job.fetch_add(1U, std::memory_order_relaxed);
                    if (job >= total_jobs) return;

                    std::size_t slot_idx = 0U;
                    {
                        std::unique_lock lock(pool_mutex);
                        pool_cv.wait(lock, [&] { return !available.empty() || failed.load(std::memory_order_relaxed); });
                        if (failed.load(std::memory_order_relaxed)) return;
                        slot_idx = available.front();
                        available.pop_front();
                    }

                    Slot& slot = slots_[slot_idx];
                    bool returned = false;
                    const auto return_slot = [&] {
                        if (returned) return;
                        returned = true;
                        {
                            std::lock_guard lock(pool_mutex);
                            available.push_back(slot_idx);
                        }
                        pool_cv.notify_one();
                    };

                    try {
                        if (slot.in_flight) {
                            check_cuda(cudaEventSynchronize(slot.event), "worker wait pinned slot");
                            slot.in_flight = false;
                        }
                        void* device_dst = nullptr;
                        std::size_t bytes = 0U;
                        fill(job, slot.host, device_dst, bytes);
                        if (bytes > slot_bytes_) {
                            throw std::runtime_error("staged upload: produced bytes exceed pinned slot capacity");
                        }
                        if (bytes != 0U) {
                            std::lock_guard submit_lock(submit_mutex);
                            submit_slot_unlocked(slot, device_dst, bytes);
                        }
                        return_slot();
                    } catch (...) {
                        return_slot();
                        throw;
                    }
                }
            } catch (...) {
                record_error(std::current_exception());
                pool_cv.notify_all();
            }
        };

        std::vector<std::thread> threads;
        threads.reserve(workers);
        try {
            for (unsigned w = 0; w < workers; ++w) threads.emplace_back(worker_fn);
        } catch (...) {
            record_error(std::current_exception());
            pool_cv.notify_all();
        }
        for (auto& t : threads) {
            if (t.joinable()) t.join();
        }
        if (!available.empty()) cursor_ = available.front();
        if (first_error) {
            (void)cudaStreamSynchronize(stream_);
            for (auto& slot : slots_) slot.in_flight = false;
            std::rethrow_exception(first_error);
        }
    }

    std::size_t slot_count_ = kDefaultSlots;
    std::size_t slot_bytes_ = kDefaultSlotBytes;
    int device_ = 0;
    cudaStream_t stream_ = nullptr;
    cudaEvent_t sync_event_ = nullptr;
    std::vector<Slot> slots_;
    std::size_t cursor_ = 0U;
    bool initialized_ = false;
};

#endif  // STRIX_CUDA_STAGED_UPLOAD_HAS_RUNTIME

}  // namespace strix::cuda::core
