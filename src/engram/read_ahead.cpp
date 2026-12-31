#include "strix/engram/read_ahead.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <malloc.h>
#include <windows.h>
#else
#include <sys/mman.h>
#endif

namespace strix::engram {
namespace {

std::uint8_t* alloc_aligned_slab(std::size_t bytes, std::size_t align) noexcept {
#if defined(_WIN32)
    return static_cast<std::uint8_t*>(::_aligned_malloc(bytes, align));
#else
    void* raw = nullptr;
    return ::posix_memalign(&raw, align, bytes) == 0 ? static_cast<std::uint8_t*>(raw) : nullptr;
#endif
}

void free_aligned_slab(std::uint8_t* ptr) noexcept {
    if (ptr == nullptr) return;
#if defined(_WIN32)
    ::_aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

bool try_lock_slab(void* ptr, std::size_t bytes) noexcept {
    if (ptr == nullptr || bytes == 0U) return false;
#if defined(_WIN32)
    return ::VirtualLock(ptr, bytes) != 0;
#else
    return ::mlock(ptr, bytes) == 0;
#endif
}

void unlock_slab(void* ptr, std::size_t bytes) noexcept {
    if (ptr == nullptr || bytes == 0U) return;
#if defined(_WIN32)
    (void)::VirtualUnlock(ptr, bytes);
#else
    (void)::munlock(ptr, bytes);
#endif
}

}  // namespace

std::string ReadAheadStats::format_report() const {
    char buf[384];
    const int n = std::snprintf(
        buf, sizeof(buf),
        "engram_read_ahead blocks=%llu rows=%llu read_ms=%.3f wait_ms=%.3f hidden_ms=%.3f "
        "wait_calls=%llu wait_blocked=%llu ready_signals=%llu slab_allocs=%llu slab_reuses=%llu slab_pinned=%llu",
        static_cast<unsigned long long>(blocks),
        static_cast<unsigned long long>(rows),
        read_ms(),
        wait_ms(),
        hidden_ms(),
        static_cast<unsigned long long>(wait_calls),
        static_cast<unsigned long long>(wait_blocked),
        static_cast<unsigned long long>(ready_signals),
        static_cast<unsigned long long>(slab_allocs),
        static_cast<unsigned long long>(slab_reuses),
        static_cast<unsigned long long>(slab_pinned));
    return n > 0 ? std::string(buf, static_cast<std::size_t>(std::min<int>(n, static_cast<int>(sizeof(buf) - 1U))))
                 : std::string{};
}

ReadAhead::ReadAhead(RowReader& reader, SlabAllocator allocator, SlabReadyCallback on_ready)
    : reader_(reader),
      allocator_(std::move(allocator)),
      default_on_ready_(std::move(on_ready)),
      prefetcher_([this](const PrefetchKey& key) { run_block(key.tag); }, kQueueDepth,
                  [this](const PrefetchKey& key) {
                      // Publish the ticket only after the worker has accounted for this block.
                      {
                          std::lock_guard<std::mutex> lock(mutex_);
                          blocks_.at(key.tag).done = true;
                      }
                      done_.notify_all();
                  }) {}

ReadAhead::~ReadAhead() {
    (void)prefetcher_.cancel(true);
    prefetcher_.stop();
    // Guarantee no GPU stream or host waiter is ever left stuck on an unstarted/cancelled block's ReadySignal.
    for (auto& [ticket, b] : blocks_) {
        if (!b.done) {
            if (b.slab.data != nullptr && b.size != 0U) {
                std::memset(b.slab.data, 0, b.size);
            }
            if (!b.signal_fired) {
                const auto span = b.size != 0U ? std::span<const std::uint8_t>(b.slab.data, b.size)
                                               : std::span<const std::uint8_t>{};
                (void)fire_ready_signal(ticket, b.layer, span, b.signal, b.signal_value, /*ok=*/false, nullptr);
                b.signal_fired = true;
            }
            b.done = true;
        }
    }
    for (auto& [_, b] : blocks_) {
        free_slab(b.slab);
    }
    blocks_.clear();
    for (auto& s : free_slabs_) {
        free_slab(s);
    }
    free_slabs_.clear();
    pooled_bytes_ = 0U;
    pinned_bytes_ = 0U;
}

ReadAhead::Slab ReadAhead::acquire_slab(std::size_t need_bytes) {
    if (need_bytes == 0U) return {};
    if (need_bytes > std::numeric_limits<std::size_t>::max() - (kPageBytes - 1U)) {
        throw std::bad_alloc();
    }
    const std::size_t alloc_bytes = ((need_bytes + kPageBytes - 1U) / kPageBytes) * kPageBytes;
    bool allow_pin = false;
    Slab evicted{};
    {
        std::lock_guard<std::mutex> lock(mutex_);
        std::size_t best_idx = free_slabs_.size();
        for (std::size_t i = 0U; i < free_slabs_.size(); ++i) {
            if (free_slabs_[i].capacity >= need_bytes) {
                if (best_idx == free_slabs_.size() || free_slabs_[i].capacity < free_slabs_[best_idx].capacity) {
                    best_idx = i;
                }
            }
        }
        if (best_idx < free_slabs_.size()) {
            Slab s = free_slabs_[best_idx];
            free_slabs_[best_idx] = free_slabs_.back();
            free_slabs_.pop_back();
            pooled_bytes_ -= s.capacity;
            ++stats_.slab_reuses;
            return s;
        }
        if (free_slabs_.size() >= kMaxPooledSlabs && !free_slabs_.empty()) {
            std::size_t small_idx = 0U;
            for (std::size_t i = 1U; i < free_slabs_.size(); ++i) {
                if (free_slabs_[i].capacity < free_slabs_[small_idx].capacity) small_idx = i;
            }
            evicted = free_slabs_[small_idx];
            free_slabs_[small_idx] = free_slabs_.back();
            free_slabs_.pop_back();
            pooled_bytes_ -= evicted.capacity;
        }
        allow_pin = (pinned_bytes_ + alloc_bytes <= kMaxPinnedPoolBytes);
    }
    if (evicted.data != nullptr) {
        free_slab(evicted);
    }

    Slab slab{};
    if (allocator_.allocate && allocator_.deallocate) {
        if (void* p = allocator_.allocate(alloc_bytes); p != nullptr) {
            slab.data = static_cast<std::uint8_t*>(p);
            slab.capacity = alloc_bytes;
            slab.page_locked = true;
            slab.custom_alloc = true;
        }
    }
    if (slab.data == nullptr) {
        std::uint8_t* p = alloc_aligned_slab(alloc_bytes, kPageBytes);
        if (p == nullptr) throw std::bad_alloc();
        slab.data = p;
        slab.capacity = alloc_bytes;
        if (allow_pin && try_lock_slab(p, alloc_bytes)) {
            slab.page_locked = true;
        }
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ++stats_.slab_allocs;
        if (slab.page_locked) {
            ++stats_.slab_pinned;
            if (!slab.custom_alloc) pinned_bytes_ += slab.capacity;
        }
    }
    return slab;
}

void ReadAhead::recycle_slab(Slab slab) noexcept {
    if (slab.data == nullptr) return;
    bool pooled = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (free_slabs_.size() < kMaxPooledSlabs && pooled_bytes_ + slab.capacity <= kMaxPooledBytes) {
            pooled_bytes_ += slab.capacity;
            free_slabs_.push_back(slab);
            pooled = true;
        }
    }
    if (!pooled) {
        free_slab(slab);
    }
}

void ReadAhead::free_slab(Slab& slab) noexcept {
    if (slab.data == nullptr) return;
    if (slab.custom_alloc) {
        if (allocator_.deallocate) {
            try {
                allocator_.deallocate(slab.data, slab.capacity);
            } catch (...) {}
        }
    } else {
        if (slab.page_locked) {
            unlock_slab(slab.data, slab.capacity);
            std::lock_guard<std::mutex> lock(mutex_);
            pinned_bytes_ = (pinned_bytes_ >= slab.capacity) ? (pinned_bytes_ - slab.capacity) : 0U;
        }
        free_aligned_slab(slab.data);
    }
    slab = {};
}

bool ReadAhead::fire_ready_signal(std::uint64_t ticket, std::uint32_t layer,
                                  std::span<const std::uint8_t> bytes, const ReadySignal& signal,
                                  std::uint64_t signal_value, bool ok, std::exception_ptr error) noexcept {
    const bool active = signal.active() || static_cast<bool>(default_on_ready_);
    if (!active) return false;
    if (signal.flag != nullptr) {
        std::atomic_ref<std::uint64_t>(*signal.flag).store(signal_value, std::memory_order_release);
    }
    if (signal.on_ready || default_on_ready_) {
        const SlabReadyInfo info{
            .ticket = ticket,
            .layer = layer,
            .bytes = bytes,
            .signal_value = signal_value,
            .ok = ok,
            .error = std::move(error),
        };
        if (signal.on_ready) {
            try {
                signal.on_ready(info);
            } catch (...) {}
        }
        if (default_on_ready_) {
            try {
                default_on_ready_(info);
            } catch (...) {}
        }
    }
    return true;
}

std::uint64_t ReadAhead::submit(std::vector<RowRequest> requests, std::uint32_t layer, ReadySignal signal) {
    const bool empty = requests.empty();
    std::size_t byte_count = 0U;
    Slab slab{};
    if (!empty) {
        const std::size_t row_bytes = reader_.row_bytes();
        if (row_bytes != 0U && requests.size() > (std::numeric_limits<std::size_t>::max() / row_bytes)) {
            throw std::bad_alloc();
        }
        byte_count = requests.size() * row_bytes;
        slab = acquire_slab(byte_count);
    }

    const bool has_signal = signal.active() || static_cast<bool>(default_on_ready_);
    const bool need_worker = !empty || has_signal;
    std::uint64_t ticket = 0;
    std::uint32_t row_count = 0;
    try {
        std::lock_guard<std::mutex> lock(mutex_);
        ticket = next_ticket_++;
        auto [it, inserted] = blocks_.try_emplace(ticket);
        if (!inserted) throw std::overflow_error("Engram read-ahead: ticket already in use");
        Block& b = it->second;
        b.requests = std::move(requests);
        b.slab = slab;
        b.size = byte_count;
        b.layer = layer;
        b.signal_value = signal.value != 0ULL ? signal.value : (ticket + 1ULL);
        b.signal = std::move(signal);
        row_count = static_cast<std::uint32_t>(
            std::min<std::size_t>(b.requests.size(), std::numeric_limits<std::uint32_t>::max()));
        if (!need_worker) b.done = true;
    } catch (...) {
        recycle_slab(slab);
        throw;
    }
    if (need_worker) {
        const PrefetchKey key{
            .layer = layer,
            .pos0 = 0U,
            .rows = row_count,
            .speculative = false,
            .tag = ticket,
        };
        try {
            (void)prefetcher_.prefetch(key);
        } catch (...) {
            Slab to_recycle{};
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (const auto it = blocks_.find(ticket); it != blocks_.end()) {
                    to_recycle = it->second.slab;
                    blocks_.erase(it);
                }
            }
            recycle_slab(to_recycle);
            throw;
        }
    }
    return ticket;
}

void ReadAhead::run_block(std::uint64_t ticket) {
    std::span<const RowRequest> requests;
    std::uint8_t* slab_ptr = nullptr;
    std::size_t byte_count = 0U;
    std::uint32_t layer = 0U;
    ReadySignal signal{};
    std::uint64_t signal_value = 0ULL;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        Block& b = blocks_.at(ticket);  // map nodes are stable; a queued block is never released before done
        requests = b.requests;
        slab_ptr = b.slab.data;
        byte_count = b.size;
        layer = b.layer;
        signal_value = b.signal_value;
        signal = std::move(b.signal);
    }
    std::exception_ptr error;
    double seconds = 0.0;
    const bool has_rows = !requests.empty();
    if (has_rows) {
        const auto t0 = std::chrono::steady_clock::now();
        try {
            reader_.read(requests, std::span<std::uint8_t>(slab_ptr, byte_count));
        } catch (...) {
            error = std::current_exception();
            // Zero the pre-allocated slab before publishing ReadySignal so any GPU stream already
            // enqueued behind hipStreamWaitValue64 reads deterministic zeroes instead of stale bytes.
            if (slab_ptr != nullptr && byte_count != 0U) {
                std::memset(slab_ptr, 0, byte_count);
            }
        }
        seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    // Fire ReadySignal BEFORE setting b.done = true so wait()/release() return only after
    // signal.flag and callbacks have finished touching caller memory.
    const auto view = (slab_ptr != nullptr && byte_count != 0U)
        ? std::span<const std::uint8_t>(slab_ptr, byte_count)
        : std::span<const std::uint8_t>{};
    const bool fired = fire_ready_signal(ticket, layer, view, signal, signal_value, !error, error);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        Block& b = blocks_.at(ticket);
        b.error = error;
        b.signal_fired = true;
        if (has_rows) {
            ++stats_.blocks;
            stats_.rows += requests.size();
            stats_.read_seconds += seconds;
        }
        if (fired) {
            ++stats_.ready_signals;
        }
    }
}

std::span<const std::uint8_t> ReadAhead::buffer(std::uint64_t ticket) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = blocks_.find(ticket);
    if (it == blocks_.end()) throw std::out_of_range("Engram read-ahead: unknown or released ticket");
    const Block& b = it->second;
    return b.size != 0U ? std::span<const std::uint8_t>(b.slab.data, b.size) : std::span<const std::uint8_t>{};
}

std::uint64_t ReadAhead::ready_value(std::uint64_t ticket) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = blocks_.find(ticket);
    if (it == blocks_.end()) throw std::out_of_range("Engram read-ahead: unknown or released ticket");
    return it->second.signal_value;
}

bool ReadAhead::is_ticket_ready(std::uint64_t ticket) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = blocks_.find(ticket);
    return it != blocks_.end() && it->second.done;
}

std::span<const std::uint8_t> ReadAhead::wait(std::uint64_t ticket) {
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lock(mutex_);
    const auto it = blocks_.find(ticket);
    if (it == blocks_.end()) throw std::out_of_range("Engram read-ahead: unknown or released ticket");
    Block& b = it->second;
    const bool blocked = !b.done;
    if (blocked) {
        done_.wait(lock, [&b] { return b.done; });
    }
    const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ++stats_.wait_calls;
    if (blocked) ++stats_.wait_blocked;
    stats_.wait_seconds += waited;
    if (b.error) std::rethrow_exception(b.error);
    return b.size != 0U ? std::span<const std::uint8_t>(b.slab.data, b.size) : std::span<const std::uint8_t>{};
}

void ReadAhead::release(std::uint64_t ticket) {
    Slab slab{};
    {
        std::unique_lock<std::mutex> lock(mutex_);
        const auto it = blocks_.find(ticket);
        if (it == blocks_.end()) return;
        done_.wait(lock, [&it] { return it->second.done; });  // the worker may still be writing it
        slab = it->second.slab;
        it->second.slab = {};
        blocks_.erase(it);
    }
    recycle_slab(slab);
}

std::size_t ReadAhead::held() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return blocks_.size();
}

ReadAheadStats ReadAhead::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

ReadAheadStats ReadAhead::stats_since(const ReadAheadStats& baseline) const {
    return stats().delta_since(baseline);
}

double ReadAhead::wait_seconds() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_.wait_seconds;
}

std::string ReadAhead::format_wait_report() const {
    return stats().format_report();
}

bool ReadAhead::is_layer_ready(std::uint32_t layer) const noexcept {
    return prefetcher_.is_layer_ready(layer);
}

AsyncPrefetcherStats ReadAhead::prefetcher_stats() const noexcept {
    return prefetcher_.stats();
}

WindowReadAhead::WindowReadAhead(ReadAhead& reader, std::span<const std::uint32_t> layers,
                                 std::uint32_t first, std::uint32_t last, bool stagger)
    : reader_(reader), start_stats_(reader.stats()), tickets_(layers.size()) {
    for (std::size_t i = 0; i < layers.size(); ++i)
        if (layers[i] >= first && layers[i] < last) ordinals_.push_back(i);
    if (stagger) {
        std::stable_sort(ordinals_.begin(), ordinals_.end(), [&](auto a, auto b) { return layers[a] < layers[b]; });
        ordinals_.erase(std::unique(ordinals_.begin(), ordinals_.end(), [&](auto a, auto b) {
            return layers[a] == layers[b];
        }), ordinals_.end());
    }
    layer_ids_.reserve(ordinals_.size());
    for (const std::size_t ord : ordinals_) layer_ids_.push_back(layers[ord]);
}

WindowReadAhead::~WindowReadAhead() {
    for (std::size_t i = 0; i < next_; ++i) reader_.release(*tickets_[ordinals_[i]]);
}

std::uint64_t WindowReadAhead::ticket(std::size_t ordinal) const {
    const auto t = tickets_.at(ordinal);
    if (!t) throw std::logic_error("Engram read-ahead: layer was not scheduled");
    return *t;
}

std::span<const std::uint8_t> WindowReadAhead::buffer(std::size_t ordinal) const {
    return reader_.buffer(ticket(ordinal));
}

std::uint64_t WindowReadAhead::ready_value(std::size_t ordinal) const {
    return reader_.ready_value(ticket(ordinal));
}

std::span<const std::uint8_t> WindowReadAhead::wait(std::size_t ordinal) {
    return reader_.wait(ticket(ordinal));
}

ReadAheadStats WindowReadAhead::window_stats() const {
    return reader_.stats_since(start_stats_);
}

double WindowReadAhead::wait_seconds() const {
    return window_stats().wait_seconds;
}

} // namespace strix::engram
