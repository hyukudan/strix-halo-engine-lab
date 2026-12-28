#pragma once

// Opt-in, strictly lossless page-locked host buffer pool for parked session and
// prefix state storage. Keeps parked RAM payloads resident across idle periods
// (avoiding major/minor page faults on conversation resume) using mlock/munlock
// on POSIX and VirtualLock/VirtualUnlock on Windows, under a strict byte budget
// cap with unconditional graceful fallback to ordinary pageable memory.
//
// Default OFF (Config{enabled=false, max_locked_bytes=0}). Never alters payload
// bytes and never refuses a request solely because page locking failed or the
// lock budget is exhausted.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <utility>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace strix::session {

class PageLockedHostPool {
public:
    struct Config {
        // Explicit opt-in (default OFF): zero behavioral change unless enabled
        // with a nonzero byte budget cap.
        bool enabled = false;
        // Strict upper bound on live OS page-locked bytes (page-rounded).
        std::uint64_t max_locked_bytes = 0;
    };

    struct Stats {
        // Live OS page-locked bytes currently held (page-rounded).
        std::uint64_t locked_bytes = 0;
        // Cumulative OS mlock/VirtualLock (or dedicated page-mapping) failures.
        std::uint64_t lock_failures = 0;
        // Cumulative fallbacks because max_locked_bytes would be exceeded.
        std::uint64_t budget_fallbacks = 0;
        // Live ordinary pageable fallback bytes currently held.
        std::uint64_t fallback_bytes = 0;
        // Cumulative non-empty allocations served (page-locked + fallback).
        std::uint64_t allocations = 0;
    };

    struct Buffer {
        std::shared_ptr<std::byte> data;
        // Requested usable payload length in bytes.
        std::uint64_t bytes = 0;
        // OS page-locked byte span held by this buffer (0 if pageable fallback).
        std::uint64_t locked_bytes = 0;
        bool page_locked = false;

        [[nodiscard]] bool empty() const noexcept { return !data || bytes == 0; }
        [[nodiscard]] std::span<std::byte> span() const noexcept {
            return data ? std::span<std::byte>(data.get(), static_cast<std::size_t>(bytes))
                        : std::span<std::byte>{};
        }
        [[nodiscard]] std::span<const std::byte> cspan() const noexcept {
            return data ? std::span<const std::byte>(data.get(), static_cast<std::size_t>(bytes))
                        : std::span<const std::byte>{};
        }
    };

    // Injectable OS page-lock hooks (defaults to mlock/munlock or VirtualLock/VirtualUnlock).
    struct LockOps {
        std::function<bool(void*, std::size_t)> lock;
        std::function<void(void*, std::size_t)> unlock;
    };

    [[nodiscard]] static std::uint64_t os_page_size() noexcept {
#if defined(_WIN32)
        SYSTEM_INFO si{};
        ::GetSystemInfo(&si);
        if (si.dwPageSize != 0U && (si.dwPageSize & (si.dwPageSize - 1U)) == 0U) {
            return static_cast<std::uint64_t>(si.dwPageSize);
        }
        return 4096U;
#elif defined(__unix__) || defined(__APPLE__)
        const long ps = ::sysconf(_SC_PAGESIZE);
        if (ps > 0) {
            const auto u = static_cast<std::uint64_t>(ps);
            if ((u & (u - 1U)) == 0U) return u;
        }
        return 4096U;
#else
        return 4096U;
#endif
    }

    // Returns process RLIMIT_MEMLOCK soft limit in bytes on POSIX when finite,
    // or std::nullopt when unlimited or unavailable on this platform.
    [[nodiscard]] static std::optional<std::uint64_t> os_memlock_limit_bytes() noexcept {
#if (defined(__unix__) || defined(__APPLE__)) && defined(RLIMIT_MEMLOCK)
        struct rlimit lim {};
        if (::getrlimit(RLIMIT_MEMLOCK, &lim) == 0 && lim.rlim_cur != RLIM_INFINITY) {
            return static_cast<std::uint64_t>(lim.rlim_cur);
        }
#endif
        return std::nullopt;
    }

    [[nodiscard]] static LockOps os_lock_ops() {
        LockOps ops;
#if defined(_WIN32)
        ops.lock = [](void* addr, std::size_t bytes) noexcept {
            return ::VirtualLock(addr, bytes) != 0;
        };
        ops.unlock = [](void* addr, std::size_t bytes) noexcept {
            (void)::VirtualUnlock(addr, bytes);
        };
#elif defined(__unix__) || defined(__APPLE__)
        ops.lock = [](void* addr, std::size_t bytes) noexcept {
            return ::mlock(addr, bytes) == 0;
        };
        ops.unlock = [](void* addr, std::size_t bytes) noexcept {
            (void)::munlock(addr, bytes);
        };
#else
        ops.lock = [](void*, std::size_t) noexcept { return false; };
        ops.unlock = [](void*, std::size_t) noexcept {};
#endif
        return ops;
    }

    PageLockedHostPool() : PageLockedHostPool(Config{}, LockOps{}) {}
    explicit PageLockedHostPool(Config config) : PageLockedHostPool(config, LockOps{}) {}
    PageLockedHostPool(Config config, LockOps ops)
        : state_(std::make_shared<State>(config, normalize_ops(std::move(ops)), os_page_size())) {}

    PageLockedHostPool(const PageLockedHostPool&) = delete;
    PageLockedHostPool& operator=(const PageLockedHostPool&) = delete;
    PageLockedHostPool(PageLockedHostPool&&) = delete;
    PageLockedHostPool& operator=(PageLockedHostPool&&) = delete;
    ~PageLockedHostPool() = default;

    [[nodiscard]] Config config() const noexcept { return state_->config; }
    [[nodiscard]] bool enabled() const noexcept {
        return state_->config.enabled && state_->config.max_locked_bytes > 0;
    }
    [[nodiscard]] std::uint64_t max_locked_bytes() const noexcept {
        return state_->config.max_locked_bytes;
    }
    [[nodiscard]] std::uint64_t page_size() const noexcept { return state_->page_size; }

    [[nodiscard]] Stats stats() const {
        std::lock_guard lock(state_->mutex);
        return Stats{
            state_->locked_bytes,
            state_->lock_failures,
            state_->budget_fallbacks,
            state_->fallback_bytes,
            state_->allocations,
        };
    }

    // Allocates `bytes` of host memory. When enabled and within max_locked_bytes,
    // acquires dedicated OS pages and locks them via mlock/VirtualLock so
    // munlock/VirtualUnlock can never unlock unrelated heap allocations. On cap
    // exhaustion or OS lock failure (e.g. RLIMIT_MEMLOCK), falls back cleanly
    // to ordinary pageable memory without refusing the allocation.
    [[nodiscard]] Buffer allocate(std::uint64_t bytes) const {
        if (bytes == 0U) return {};
        if (bytes > std::numeric_limits<std::size_t>::max()) throw std::bad_alloc();

        const auto state = state_;
        if (state->config.enabled && state->config.max_locked_bytes > 0U) {
            const auto aligned = align_up_pages(bytes, state->page_size);
            bool reserved = false;
            {
                std::lock_guard lock(state->mutex);
                const std::uint64_t committed = state->locked_bytes + state->reserved_lock_bytes;
                if (aligned && *aligned <= state->config.max_locked_bytes &&
                    committed <= state->config.max_locked_bytes - *aligned) {
                    state->reserved_lock_bytes += *aligned;
                    reserved = true;
                } else {
                    ++state->budget_fallbacks;
                }
            }

            if (reserved) {
                const std::uint64_t aligned_bytes = *aligned;
                const auto aligned_size = static_cast<std::size_t>(aligned_bytes);
                void* raw = alloc_dedicated_pages(aligned_size);
                if (raw != nullptr) {
                    bool locked = false;
                    try {
                        locked = state->ops.lock(raw, aligned_size);
                    } catch (...) {
                        locked = false;
                    }

                    if (locked) {
                        {
                            std::lock_guard lock(state->mutex);
                            state->reserved_lock_bytes -= aligned_bytes;
                            state->locked_bytes += aligned_bytes;
                        }
                        // If shared_ptr control-block allocation throws, C++ invokes the
                        // deleter, which unlocks, frees pages, and decrements locked_bytes.
                        std::shared_ptr<std::byte> sp(
                            static_cast<std::byte*>(raw),
                            [state, aligned_size, aligned_bytes](std::byte* p) noexcept {
                                try {
                                    state->ops.unlock(p, aligned_size);
                                } catch (...) {
                                }
                                free_dedicated_pages(p, aligned_size);
                                std::lock_guard lock(state->mutex);
                                state->locked_bytes -= aligned_bytes;
                            });
                        {
                            std::lock_guard lock(state->mutex);
                            ++state->allocations;
                        }
                        return Buffer{std::move(sp), bytes, aligned_bytes, true};
                    }

                    // OS lock refused (e.g. RLIMIT_MEMLOCK / quota): keep the already-mapped
                    // anonymous pages as ordinary pageable fallback memory with zero extra copy.
                    {
                        std::lock_guard lock(state->mutex);
                        state->reserved_lock_bytes -= aligned_bytes;
                        ++state->lock_failures;
                        state->fallback_bytes += bytes;
                    }
                    std::shared_ptr<std::byte> sp(
                        static_cast<std::byte*>(raw),
                        [state, aligned_size, bytes](std::byte* p) noexcept {
                            free_dedicated_pages(p, aligned_size);
                            std::lock_guard lock(state->mutex);
                            state->fallback_bytes -= bytes;
                        });
                    {
                        std::lock_guard lock(state->mutex);
                        ++state->allocations;
                    }
                    return Buffer{std::move(sp), bytes, 0U, false};
                }

                // Dedicated OS page mapping unavailable: release reservation and fall back to heap.
                {
                    std::lock_guard lock(state->mutex);
                    state->reserved_lock_bytes -= aligned_bytes;
                    ++state->lock_failures;
                }
            }
        }

        // Ordinary pageable fallback (default OFF, over budget cap, or page-map unavailable).
        auto* raw = new std::byte[static_cast<std::size_t>(bytes)];
        {
            std::lock_guard lock(state->mutex);
            state->fallback_bytes += bytes;
        }
        std::shared_ptr<std::byte> sp(
            raw,
            [state, bytes](std::byte* p) noexcept {
                delete[] p;
                std::lock_guard lock(state->mutex);
                state->fallback_bytes -= bytes;
            });
        {
            std::lock_guard lock(state->mutex);
            ++state->allocations;
        }
        return Buffer{std::move(sp), bytes, 0U, false};
    }

    // Allocates a buffer and copies `src` byte-for-byte without modification.
    [[nodiscard]] Buffer allocate_copy(std::span<const std::byte> src) const {
        auto buf = allocate(src.size());
        if (!src.empty()) {
            std::memcpy(buf.data.get(), src.data(), src.size());
        }
        return buf;
    }

private:
    struct State {
        Config config;
        LockOps ops;
        std::uint64_t page_size = 4096U;
        std::mutex mutex;
        std::uint64_t locked_bytes = 0;
        std::uint64_t reserved_lock_bytes = 0;
        std::uint64_t lock_failures = 0;
        std::uint64_t budget_fallbacks = 0;
        std::uint64_t fallback_bytes = 0;
        std::uint64_t allocations = 0;

        State(Config cfg, LockOps lock_ops, std::uint64_t page)
            : config(cfg), ops(std::move(lock_ops)), page_size(page) {}
    };

    [[nodiscard]] static LockOps normalize_ops(LockOps ops) {
        auto defaults = os_lock_ops();
        if (!ops.lock) ops.lock = std::move(defaults.lock);
        if (!ops.unlock) ops.unlock = std::move(defaults.unlock);
        return ops;
    }

    [[nodiscard]] static std::optional<std::uint64_t> align_up_pages(
        std::uint64_t bytes, std::uint64_t page) noexcept {
        if (page == 0U || (page & (page - 1U)) != 0U) return std::nullopt;
        if (bytes > std::numeric_limits<std::uint64_t>::max() - (page - 1U)) return std::nullopt;
        const std::uint64_t aligned = (bytes + (page - 1U)) & ~(page - 1U);
        if (aligned > std::numeric_limits<std::size_t>::max()) return std::nullopt;
        return aligned;
    }

    [[nodiscard]] static void* alloc_dedicated_pages(std::size_t bytes) noexcept {
#if defined(_WIN32)
        return ::VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#elif defined(__unix__) || defined(__APPLE__)
        void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        return p == MAP_FAILED ? nullptr : p;
#else
        (void)bytes;
        return nullptr;
#endif
    }

    static void free_dedicated_pages(void* p, std::size_t bytes) noexcept {
        if (p == nullptr) return;
#if defined(_WIN32)
        (void)bytes;
        (void)::VirtualFree(p, 0, MEM_RELEASE);
#elif defined(__unix__) || defined(__APPLE__)
        (void)::munmap(p, bytes);
#else
        (void)bytes;
#endif
    }

    std::shared_ptr<State> state_;
};

}  // namespace strix::session
