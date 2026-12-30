#pragma once
#include "strix/cuda/core/staged_upload.hpp"
#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <new>
#include <queue>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace strix::cuda::core {
struct BankPlane {
    const PositionedFile *file;
    std::uint64_t offset;
    std::size_t bytes, destination;
};

namespace detail {

// Reusable process-wide I/O thread pool for positioned NVMe reads.
// Eliminates per-call std::async thread creation/join storms on hot decode/inference loops.
class BankIoPool {
public:
    static constexpr std::size_t kMaxWorkers = 64U;

    BankIoPool() = default;
    BankIoPool(const BankIoPool &) = delete;
    BankIoPool &operator=(const BankIoPool &) = delete;

    ~BankIoPool() {
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto &t : threads_) {
            if (t.joinable()) t.join();
        }
    }

    void ensure_workers(std::size_t requested) {
        const std::size_t target = (std::max)(std::size_t{1}, (std::min)(requested, kMaxWorkers));
        std::lock_guard lock(mutex_);
        if (stop_) return;
        while (threads_.size() < target) {
            threads_.emplace_back([this] { worker_loop(); });
        }
    }

    void enqueue(std::function<void()> task) {
        {
            std::lock_guard lock(mutex_);
            if (stop_) throw std::runtime_error("bank_read: I/O thread pool is stopping");
            queue_.push(std::move(task));
        }
        cv_.notify_one();
    }

private:
    void worker_loop() {
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock lock(mutex_);
                cv_.wait(lock, [this] { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) return;
                task = std::move(queue_.front());
                queue_.pop();
            }
            task();
        }
    }

    std::mutex mutex_;
    std::condition_variable cv_;
    std::queue<std::function<void()>> queue_;
    std::vector<std::thread> threads_;
    bool stop_ = false;
};

inline BankIoPool &bank_io_pool() {
    static BankIoPool pool;
    return pool;
}

// Per-worker lazily allocated aligned scratch buffer (only touched on unaligned reads).
struct AlignedScratch {
    unsigned char *ptr = nullptr;
    std::size_t capacity = 0;

    AlignedScratch() = default;
    AlignedScratch(const AlignedScratch &) = delete;
    AlignedScratch &operator=(const AlignedScratch &) = delete;

    ~AlignedScratch() {
        if (ptr) ::operator delete(ptr, std::align_val_t{PositionedFile::kAlign});
    }

    unsigned char *ensure(std::size_t need) {
        if (need > capacity) {
            auto *next = static_cast<unsigned char *>(
                ::operator new(need, std::align_val_t{PositionedFile::kAlign}));
            if (ptr) ::operator delete(ptr, std::align_val_t{PositionedFile::kAlign});
            ptr = next;
            capacity = need;
        }
        return ptr;
    }
};

inline unsigned char *thread_scratch(std::size_t need) {
    thread_local AlignedScratch scratch;
    return scratch.ensure(need);
}

// RAII guard holding in-flight bank read futures.
// Ensures every valid future finishes before buffers/files unwind on exception
// or scope exit, and wait_all() waits on all futures before rethrowing the first error.
class BankReadGuard {
public:
    BankReadGuard() = default;
    explicit BankReadGuard(std::vector<std::future<void>> futures) : futures_(std::move(futures)) {}

    BankReadGuard(const BankReadGuard &) = delete;
    BankReadGuard &operator=(const BankReadGuard &) = delete;

    BankReadGuard(BankReadGuard &&other) noexcept : futures_(std::move(other.futures_)) {}
    BankReadGuard &operator=(BankReadGuard &&other) noexcept {
        if (this != &other) {
            drain_noexcept();
            futures_ = std::move(other.futures_);
        }
        return *this;
    }

    ~BankReadGuard() { drain_noexcept(); }

    void reserve(std::size_t n) { futures_.reserve(n); }
    void push_back(std::future<void> f) { futures_.push_back(std::move(f)); }

    void wait_all() {
        std::exception_ptr first_error;
        for (auto &f : futures_) {
            if (!f.valid()) continue;
            try {
                f.get();
            } catch (...) {
                if (!first_error) first_error = std::current_exception();
            }
        }
        futures_.clear();
        if (first_error) std::rethrow_exception(first_error);
    }

    std::vector<std::future<void>> release() noexcept { return std::move(futures_); }

private:
    void drain_noexcept() noexcept {
        for (auto &f : futures_) {
            if (f.valid()) {
                try {
                    f.wait();
                } catch (...) {
                }
            }
        }
        futures_.clear();
    }

    std::vector<std::future<void>> futures_;
};

inline bool is_aligned_plane_set(const std::vector<BankPlane> &planes,
                                 const unsigned char *dst,
                                 std::size_t stride) noexcept {
    for (const auto &p : planes) {
        const std::uint64_t align = p.file ? p.file->alignment() : PositionedFile::kAlign;
        if (align == 0U) return false;
        if (p.bytes != stride) return false;
        if ((stride % align) != 0U) return false;
        if ((reinterpret_cast<std::uintptr_t>(dst) % align) != 0U) return false;
        if ((p.destination % align) != 0U) return false;
        if ((p.offset % align) != 0U) return false;
    }
    return true;
}

} // namespace detail

// Read adjacent records together, including alignment slack for raw tensor
// offsets. Only workers touch scratch (skipped completely on aligned fast paths).
// The owner joins all returned futures before reusing dst.
inline std::vector<std::future<void>> read_bank(std::vector<BankPlane> planes,
                                                unsigned char *dst,
                                                std::size_t stride,
                                                std::size_t count,
                                                std::size_t workers) {
    if (!workers || !stride || planes.empty()) throw std::invalid_argument("invalid bank read");
    for (const auto &p : planes)
        if (!p.file || !p.bytes || p.bytes > stride || p.destination > stride - p.bytes)
            throw std::invalid_argument("invalid bank plane");
    if (count == 0U) return {};

    const bool all_aligned = detail::is_aligned_plane_set(planes, dst, stride);
    std::size_t max_align = PositionedFile::kAlign;
    for (const auto &p : planes)
        max_align = (std::max)(max_align, static_cast<std::size_t>(p.file->alignment()));

    constexpr std::size_t kAlignedChunkBytes = std::size_t{32} << 20U;   // 32 MiB for packed/aligned direct reads
    constexpr std::size_t kUnalignedChunkBytes = std::size_t{8} << 20U;  // 8 MiB for raw safetensors planes
    const std::size_t target_chunk_bytes = all_aligned ? kAlignedChunkBytes : kUnalignedChunkBytes;
    std::size_t chunk = (std::max)(std::size_t{1}, target_chunk_bytes / stride);
    if (all_aligned) {
        const std::size_t per_worker = (count + workers - 1U) / workers;
        chunk = (std::min)(chunk, (std::max)(std::size_t{1}, per_worker));
    }
    workers = (std::min)(workers, (count + chunk - 1U) / chunk);

    auto shared_planes = std::make_shared<const std::vector<BankPlane>>(std::move(planes));
    auto &pool = detail::bank_io_pool();
    pool.ensure_workers(workers);

    detail::BankReadGuard guard;
    guard.reserve(workers);

    for (std::size_t w = 0; w < workers; ++w) {
        auto promise = std::make_shared<std::promise<void>>();
        auto future = promise->get_future();
        pool.enqueue([shared_planes, dst, stride, count, chunk, workers, w, all_aligned, max_align, promise] {
            try {
                const auto capacity = all_aligned ? std::size_t{0} : chunk * stride + 2 * max_align;
                unsigned char *scratch = nullptr;
                for (auto i = w * chunk; i < count; i += workers * chunk) {
                    const auto n = (std::min)(chunk, count - i);
                    for (const auto &p : *shared_planes) {
                        auto *out = dst + i * stride + p.destination;
                        const auto offset = p.offset + i * p.bytes;
                        const std::uint64_t align = p.file->alignment();
                        if (p.bytes == stride && align != 0U
                            && !(reinterpret_cast<std::uintptr_t>(out) % align)
                            && !(offset % align)) {
                            p.file->read_exact(offset, n * stride, out);
                        } else {
                            if (!scratch) scratch = detail::thread_scratch(capacity);
                            p.file->read_exact(offset, n * p.bytes, scratch, capacity);
                            for (std::size_t k = 0; k < n; ++k)
                                std::memcpy(out + k * stride, scratch + k * p.bytes, p.bytes);
                        }
                    }
                }
                promise->set_value();
            } catch (...) {
                promise->set_exception(std::current_exception());
            }
        });
        guard.push_back(std::move(future));
    }
    return guard.release();
}

// Sparse expert gather reusing the same persistent I/O thread pool.
// Copies `expert_ids` into owned storage before enqueueing and packs outputs
// sequentially into `dst` (count * stride bytes). Coalesces consecutive expert
// IDs within each worker's chunk up to 32 MiB on aligned direct paths (8 MiB
// unaligned), avoiding scratch allocation when aligned.
inline std::vector<std::future<void>> read_experts(const PositionedFile &file,
                                                   std::span<const std::uint64_t> expert_ids,
                                                   std::uint64_t base_offset,
                                                   unsigned char *dst,
                                                   std::size_t stride,
                                                   std::size_t workers) {
    if (!workers || !stride) throw std::invalid_argument("invalid expert read");
    const std::size_t count = expert_ids.size();
    if (count == 0U) return {};

    const std::uint64_t align = file.alignment();
    const bool aligned = (align != 0U)
                      && ((stride % align) == 0U)
                      && ((base_offset % align) == 0U)
                      && ((reinterpret_cast<std::uintptr_t>(dst) % align) == 0U);
    const std::size_t scratch_align = (std::max)(static_cast<std::size_t>(align),
                                                 static_cast<std::size_t>(PositionedFile::kAlign));
    constexpr std::size_t kAlignedChunkBytes = std::size_t{32} << 20U;
    constexpr std::size_t kUnalignedChunkBytes = std::size_t{8} << 20U;
    std::size_t max_run = (std::max)(std::size_t{1}, (aligned ? kAlignedChunkBytes : kUnalignedChunkBytes) / stride);
    if (aligned) {
        const std::size_t per_worker = (count + workers - 1U) / workers;
        max_run = (std::min)(max_run, (std::max)(std::size_t{1}, per_worker));
    }
    workers = (std::min)(workers, (count + max_run - 1U) / max_run);

    auto owned_ids = std::make_shared<const std::vector<std::uint64_t>>(expert_ids.begin(), expert_ids.end());
    auto &pool = detail::bank_io_pool();
    pool.ensure_workers(workers);

    detail::BankReadGuard guard;
    guard.reserve(workers);

    for (std::size_t w = 0; w < workers; ++w) {
        auto promise = std::make_shared<std::promise<void>>();
        auto future = promise->get_future();
        pool.enqueue([&file, owned_ids, base_offset, dst, stride, count, max_run, workers, w, aligned, scratch_align, promise] {
            try {
                const auto &ids = *owned_ids;
                const auto capacity = aligned ? std::size_t{0} : stride + 2 * scratch_align;
                unsigned char *scratch = nullptr;
                for (auto i = w * max_run; i < count; i += workers * max_run) {
                    const auto end = (std::min)(count, i + max_run);
                    std::size_t j = i;
                    while (j < end) {
                        std::size_t run = 1;
                        if (aligned) {
                            while (j + run < end && ids[j + run] == ids[j + run - 1] + 1) ++run;
                            file.read_exact(base_offset + ids[j] * stride, run * stride, dst + j * stride);
                        } else {
                            if (!scratch) scratch = detail::thread_scratch(capacity);
                            file.read_exact(base_offset + ids[j] * stride, stride, scratch, capacity);
                            std::memcpy(dst + j * stride, scratch, stride);
                        }
                        j += run;
                    }
                }
                promise->set_value();
            } catch (...) {
                promise->set_exception(std::current_exception());
            }
        });
        guard.push_back(std::move(future));
    }
    return guard.release();
}

} // namespace strix::cuda::core
