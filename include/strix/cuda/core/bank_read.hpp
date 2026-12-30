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

inline bool is_aligned_plane_set(const std::vector<BankPlane> &planes,
                                 const unsigned char *dst,
                                 std::size_t stride) noexcept {
    if ((stride % PositionedFile::kAlign) != 0U) return false;
    if ((reinterpret_cast<std::uintptr_t>(dst) % PositionedFile::kAlign) != 0U) return false;
    for (const auto &p : planes) {
        if (p.bytes != stride) return false;
        if ((p.destination % PositionedFile::kAlign) != 0U) return false;
        if ((p.offset % PositionedFile::kAlign) != 0U) return false;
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
    std::vector<std::future<void>> tasks;
    if (!workers || !stride || planes.empty()) throw std::invalid_argument("invalid bank read");
    for (const auto &p : planes)
        if (!p.file || !p.bytes || p.bytes > stride || p.destination > stride - p.bytes)
            throw std::invalid_argument("invalid bank plane");
    if (count == 0U) return tasks;

    const bool all_aligned = detail::is_aligned_plane_set(planes, dst, stride);
    constexpr std::size_t kAlignedChunkBytes = std::size_t{32} << 20U;   // 32 MiB for packed/aligned direct reads
    constexpr std::size_t kUnalignedChunkBytes = std::size_t{8} << 20U;  // 8 MiB for raw safetensors planes
    const std::size_t target_chunk_bytes = all_aligned ? kAlignedChunkBytes : kUnalignedChunkBytes;
    const auto chunk = (std::max)(std::size_t{1}, target_chunk_bytes / stride);
    workers = (std::min)(workers, (count + chunk - 1) / chunk);

    auto shared_planes = std::make_shared<const std::vector<BankPlane>>(std::move(planes));
    auto &pool = detail::bank_io_pool();
    pool.ensure_workers(workers);
    tasks.reserve(workers);

    for (std::size_t w = 0; w < workers; ++w) {
        auto promise = std::make_shared<std::promise<void>>();
        tasks.push_back(promise->get_future());
        pool.enqueue([shared_planes, dst, stride, count, chunk, workers, w, all_aligned, promise] {
            try {
                const auto capacity = all_aligned ? std::size_t{0} : chunk * stride + 2 * PositionedFile::kAlign;
                unsigned char *scratch = nullptr;
                for (auto i = w * chunk; i < count; i += workers * chunk) {
                    const auto n = (std::min)(chunk, count - i);
                    for (const auto &p : *shared_planes) {
                        auto *out = dst + i * stride + p.destination;
                        const auto offset = p.offset + i * p.bytes;
                        if (p.bytes == stride
                            && !(reinterpret_cast<std::uintptr_t>(out) % PositionedFile::kAlign)
                            && !(offset % PositionedFile::kAlign)) {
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
    }
    return tasks;
}

// Sparse expert gather reusing the same persistent I/O thread pool.
// Coalesces consecutive expert IDs within each worker's chunk up to 32 MiB on
// aligned direct paths (8 MiB unaligned), avoiding scratch allocation when aligned.
inline std::vector<std::future<void>> read_experts(const PositionedFile &file,
                                                   std::span<const std::uint64_t> expert_ids,
                                                   std::uint64_t base_offset,
                                                   unsigned char *dst,
                                                   std::size_t stride,
                                                   std::size_t workers) {
    std::vector<std::future<void>> tasks;
    if (!workers || !stride) throw std::invalid_argument("invalid expert read");
    const std::size_t count = expert_ids.size();
    if (count == 0U) return tasks;

    const bool aligned = ((stride % PositionedFile::kAlign) == 0U)
                      && ((base_offset % PositionedFile::kAlign) == 0U)
                      && ((reinterpret_cast<std::uintptr_t>(dst) % PositionedFile::kAlign) == 0U);
    constexpr std::size_t kAlignedChunkBytes = std::size_t{32} << 20U;
    constexpr std::size_t kUnalignedChunkBytes = std::size_t{8} << 20U;
    const std::size_t max_run = (std::max)(std::size_t{1}, (aligned ? kAlignedChunkBytes : kUnalignedChunkBytes) / stride);
    workers = (std::min)(workers, (count + max_run - 1) / max_run);

    auto &pool = detail::bank_io_pool();
    pool.ensure_workers(workers);
    tasks.reserve(workers);

    for (std::size_t w = 0; w < workers; ++w) {
        auto promise = std::make_shared<std::promise<void>>();
        tasks.push_back(promise->get_future());
        pool.enqueue([&file, expert_ids, base_offset, dst, stride, count, max_run, workers, w, aligned, promise] {
            try {
                const auto capacity = aligned ? std::size_t{0} : stride + 2 * PositionedFile::kAlign;
                unsigned char *scratch = nullptr;
                for (auto i = w * max_run; i < count; i += workers * max_run) {
                    const auto end = (std::min)(count, i + max_run);
                    std::size_t j = i;
                    while (j < end) {
                        std::size_t run = 1;
                        if (aligned) {
                            while (j + run < end && expert_ids[j + run] == expert_ids[j + run - 1] + 1) ++run;
                            file.read_exact(base_offset + expert_ids[j] * stride, run * stride, dst + j * stride);
                        } else {
                            if (!scratch) scratch = detail::thread_scratch(capacity);
                            file.read_exact(base_offset + expert_ids[j] * stride, stride, scratch, capacity);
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
    }
    return tasks;
}

} // namespace strix::cuda::core
