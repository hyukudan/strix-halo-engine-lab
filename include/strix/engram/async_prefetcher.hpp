#pragma once

// Reusable, header-only asynchronous Engram prefetcher for HIP and CUDA model runtimes.
//
// Provides one persistent background worker thread with a bounded FIFO request queue,
// per-layer completion waits (`wait_for_layer(layer)`), speculative/full cancellation
// (`cancel()`, `cancel_speculative()`), exception propagation to the waiting layer,
// and clean RAII join on destruction.
//
// Typical decode/verify usage:
//   1. At step start (before layer 0), enqueue layer prefetches in ascending layer order:
//        prefetcher.prefetch({.layer = 1,  .pos0 = p0, .rows = R, .speculative = spec});
//        prefetcher.prefetch({.layer = 11, .pos0 = p0, .rows = R, .speculative = spec});
//        ...
//   2. Immediately before Engram layer L consumes its pinned host buffer:
//        prefetcher.wait_for_layer(L);
//   3. On rollback or error unwind, call `cancel()` (or hold `AsyncPrefetcher::IdleGuard`)
//      so no background read touches caller-owned token arrays or pinned staging buffers.
//
// Vendor-free, host-only: zero HIP, CUDA, or model-specific headers.

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>

namespace strix::engram {

enum class WaitStatus : std::uint8_t {
    completed = 0,
    cancelled = 1,
    none = 2,
};

struct PrefetchKey {
    std::uint32_t layer = 0U;
    std::uint32_t pos0 = 0U;
    std::uint32_t rows = 0U;
    bool speculative = false;
    std::uint64_t tag = 0ULL;

    bool operator==(const PrefetchKey&) const = default;
};

struct AsyncPrefetcherStats {
    std::uint64_t submitted = 0ULL;
    std::uint64_t completed = 0ULL;
    std::uint64_t cancelled = 0ULL;
    std::uint64_t failed = 0ULL;
    std::size_t pending = 0U;
    bool in_flight = false;
    bool started = false;
};

class AsyncPrefetcher {
public:
    using FetchFn = std::function<void(const PrefetchKey&)>;
    using WaitStatus = strix::engram::WaitStatus;

    static constexpr std::size_t kDefaultQueueDepth = 16U;

    // RAII guard that ensures all queued/in-flight reads finish before caller-owned buffers unwind.
    class IdleGuard {
    public:
        explicit IdleGuard(AsyncPrefetcher* prefetcher = nullptr, bool cancel_pending = false) noexcept
            : prefetcher_(prefetcher), cancel_pending_(cancel_pending) {}
        IdleGuard(const IdleGuard&) = delete;
        IdleGuard& operator=(const IdleGuard&) = delete;
        IdleGuard(IdleGuard&& other) noexcept
            : prefetcher_(std::exchange(other.prefetcher_, nullptr)),
              cancel_pending_(other.cancel_pending_) {}
        IdleGuard& operator=(IdleGuard&& other) noexcept {
            if (this != &other) {
                release();
                prefetcher_ = std::exchange(other.prefetcher_, nullptr);
                cancel_pending_ = other.cancel_pending_;
            }
            return *this;
        }
        ~IdleGuard() noexcept { release(); }

        void dismiss() noexcept { prefetcher_ = nullptr; }

    private:
        void release() noexcept {
            if (!prefetcher_) return;
            if (cancel_pending_) {
                prefetcher_->cancel(true);
            } else {
                prefetcher_->wait_idle_noexcept();
            }
            prefetcher_ = nullptr;
        }

        AsyncPrefetcher* prefetcher_ = nullptr;
        bool cancel_pending_ = false;
    };

    explicit AsyncPrefetcher(std::size_t max_queue_depth = kDefaultQueueDepth)
        : max_queue_depth_(validate_depth(max_queue_depth)) {}

    // after_accounting runs on the worker outside mu_ after each executed item's
    // counters and layer state are published. Like work, it must finish before the next item.
    explicit AsyncPrefetcher(FetchFn default_fetcher, std::size_t max_queue_depth = kDefaultQueueDepth,
                             FetchFn after_accounting = {})
        : default_fetcher_(std::move(default_fetcher)),
          after_accounting_(std::move(after_accounting)),
          max_queue_depth_(validate_depth(max_queue_depth)) {}

    ~AsyncPrefetcher() noexcept { stop(); }

    AsyncPrefetcher(const AsyncPrefetcher&) = delete;
    AsyncPrefetcher& operator=(const AsyncPrefetcher&) = delete;

    // Enqueues `key` using the default fetcher bound at construction.
    // Blocks if the bounded queue is full until space is available (or throws if stopped).
    // Returns a strictly increasing request ticket (> 0).
    std::uint64_t prefetch(PrefetchKey key) {
        if (!default_fetcher_) {
            throw std::invalid_argument("engram AsyncPrefetcher: no default fetcher configured");
        }
        return prefetch(key, default_fetcher_);
    }

    // Enqueues `key` with an explicit fetch callback taking `const PrefetchKey&`.
    std::uint64_t prefetch(PrefetchKey key, FetchFn work) {
        if (!work) {
            throw std::invalid_argument("engram AsyncPrefetcher: empty fetch callback");
        }
        std::unique_lock<std::mutex> lock(mu_);
        cv_space_.wait(lock, [this] { return stopping_ || queue_.size() < max_queue_depth_; });
        if (stopping_) {
            throw std::logic_error("engram AsyncPrefetcher: cannot prefetch after stop");
        }
        return enqueue_locked(key, std::move(work), lock);
    }

    // Convenience overload for zero-argument work lambdas.
    std::uint64_t prefetch(PrefetchKey key, std::function<void()> work) {
        if (!work) {
            throw std::invalid_argument("engram AsyncPrefetcher: empty fetch callback");
        }
        return prefetch(key, [fn = std::move(work)](const PrefetchKey&) { fn(); });
    }

    // Non-blocking enqueue: returns std::nullopt immediately when the bounded queue is full.
    std::optional<std::uint64_t> try_prefetch(PrefetchKey key) {
        if (!default_fetcher_) {
            throw std::invalid_argument("engram AsyncPrefetcher: no default fetcher configured");
        }
        return try_prefetch(key, default_fetcher_);
    }

    std::optional<std::uint64_t> try_prefetch(PrefetchKey key, FetchFn work) {
        if (!work) {
            throw std::invalid_argument("engram AsyncPrefetcher: empty fetch callback");
        }
        std::unique_lock<std::mutex> lock(mu_);
        if (stopping_) {
            throw std::logic_error("engram AsyncPrefetcher: cannot prefetch after stop");
        }
        if (queue_.size() >= max_queue_depth_) {
            return std::nullopt;
        }
        return enqueue_locked(key, std::move(work), lock);
    }

    // Blocks until every request submitted for `layer` at or before this call has completed
    // (or been cancelled). Rethrows any unconsumed exception raised while fetching `layer`.
    // Returns WaitStatus::completed when the target request ran to completion, WaitStatus::cancelled
    // if it was dropped/cancelled or the prefetcher stopped before executing it, or WaitStatus::none
    // if no request was ever submitted for `layer`.
    WaitStatus wait_for_layer(std::uint32_t layer) {
        std::exception_ptr err;
        WaitStatus status = WaitStatus::completed;
        {
            std::unique_lock<std::mutex> lock(mu_);
            const auto it = layers_.find(layer);
            if (it == layers_.end() || it->second.submitted_seq == 0ULL) return WaitStatus::none;
            const std::uint64_t target_seq = it->second.submitted_seq;
            if (it->second.completed_seq >= target_seq || stopped_) {
                if (it->second.error) {
                    err = std::exchange(it->second.error, nullptr);
                    it->second.error_speculative = false;
                } else if (it->second.last_cancelled_seq >= target_seq ||
                           it->second.last_executed_seq < target_seq) {
                    status = WaitStatus::cancelled;
                }
            } else {
                ++it->second.active_waiters;
                struct WaiterGuard {
                    AsyncPrefetcher* self;
                    std::uint32_t layer_id;
                    ~WaiterGuard() noexcept {
                        if (const auto lit = self->layers_.find(layer_id); lit != self->layers_.end()) {
                            if (lit->second.active_waiters > 0U && --lit->second.active_waiters == 0U) {
                                lit->second.cancelled_while_waiting.clear();
                                lit->second.cancelled_overflow = false;
                            }
                        }
                    }
                } waiter_guard{this, layer};

                cv_done_.wait(lock, [this, layer, target_seq] {
                    const auto lit = layers_.find(layer);
                    if (lit == layers_.end()) return true;
                    return lit->second.completed_seq >= target_seq || stopped_;
                });
                const auto after = layers_.find(layer);
                if (after == layers_.end()) {
                    status = WaitStatus::cancelled;
                } else if (after->second.error) {
                    err = std::exchange(after->second.error, nullptr);
                    after->second.error_speculative = false;
                } else {
                    const auto& cseq = after->second.cancelled_while_waiting;
                    const bool target_cancelled =
                        after->second.cancelled_overflow ||
                        (std::find(cseq.begin(), cseq.end(), target_seq) != cseq.end()) ||
                        (after->second.last_executed_seq < target_seq);
                    status = target_cancelled ? WaitStatus::cancelled : WaitStatus::completed;
                }
            }
        }
        if (err) std::rethrow_exception(err);
        return status;
    }

    // Returns true if no queued or in-flight request remains for `layer`.
    [[nodiscard]] bool is_layer_ready(std::uint32_t layer) const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = layers_.find(layer);
        if (it == layers_.end()) return true;
        return it->second.completed_seq >= it->second.submitted_seq;
    }

    // Blocks until all queued and in-flight requests finish; rethrows the first unconsumed error.
    void wait_idle() {
        std::exception_ptr err;
        {
            std::unique_lock<std::mutex> lock(mu_);
            cv_done_.wait(lock, [this] { return (queue_.empty() && !in_flight_) || stopped_; });
            for (auto& [_, state] : layers_) {
                if (!err && state.error) {
                    err = std::exchange(state.error, nullptr);
                } else {
                    state.error = nullptr;
                }
                state.error_speculative = false;
            }
        }
        if (err) std::rethrow_exception(err);
    }

    // No-throw drain for rollback / unwind paths.
    void wait_idle_noexcept() noexcept {
        std::unique_lock<std::mutex> lock(mu_);
        cv_done_.wait(lock, [this] { return (queue_.empty() && !in_flight_) || stopped_; });
        for (auto& [_, state] : layers_) {
            state.error = nullptr;
            state.error_speculative = false;
        }
    }

    // Drops all not-yet-started queued items, wakes any layer waiters for those dropped items,
    // and (when `wait_in_flight` is true) waits for the currently executing request to finish
    // so caller buffers can be mutated or freed safely. Worker stays alive for future prefetches.
    std::size_t cancel(bool wait_in_flight = true) noexcept {
        std::size_t dropped = 0U;
        {
            std::unique_lock<std::mutex> lock(mu_);
            dropped = queue_.size();
            for (const auto& item : queue_) {
                mark_cancelled_locked(item.key.layer, item.seq);
            }
            queue_.clear();
            cancelled_ += dropped;
            if (dropped > 0U) {
                for (auto& [layer, _] : layers_) {
                    recompute_layer_completed_locked(layer);
                }
                cv_space_.notify_all();
                cv_done_.notify_all();
            }
            if (wait_in_flight) {
                cv_done_.wait(lock, [this] { return !in_flight_ || stopped_; });
            }
            for (auto& [_, state] : layers_) {
                state.error = nullptr;
                state.error_speculative = false;
            }
        }
        return dropped;
    }

    // Drops queued requests tagged with `speculative == true`, keeping non-speculative prefetches intact.
    // When `wait_in_flight_speculative` is true and the currently running item is speculative, waits for it.
    std::size_t cancel_speculative(bool wait_in_flight_speculative = true) noexcept {
        std::size_t dropped = 0U;
        {
            std::unique_lock<std::mutex> lock(mu_);
            auto write = queue_.begin();
            for (auto read = queue_.begin(); read != queue_.end(); ++read) {
                if (read->key.speculative) {
                    mark_cancelled_locked(read->key.layer, read->seq);
                    ++cancelled_;
                    ++dropped;
                } else {
                    if (write != read) {
                        *write = std::move(*read);
                    }
                    ++write;
                }
            }
            queue_.erase(write, queue_.end());
            if (in_flight_ && in_flight_speculative_) {
                in_flight_speculative_cancelled_ = true;
            }
            if (dropped > 0U) {
                for (auto& [layer, _] : layers_) {
                    recompute_layer_completed_locked(layer);
                }
                cv_space_.notify_all();
                cv_done_.notify_all();
            }
            if (wait_in_flight_speculative) {
                cv_done_.wait(lock, [this] { return (!in_flight_ || !in_flight_speculative_) || stopped_; });
            }
            for (auto& [_, state] : layers_) {
                if (state.error_speculative) {
                    state.error = nullptr;
                    state.error_speculative = false;
                }
            }
        }
        return dropped;
    }

    // Cancels all unstarted queued requests, wakes waiters, and joins the background worker thread.
    void stop() noexcept {
        std::thread to_join;
        {
            std::unique_lock<std::mutex> lock(mu_);
            if (stopping_) {
                cv_done_.wait(lock, [this] { return stopped_; });
                return;
            }
            stopping_ = true;
            for (const auto& item : queue_) {
                mark_cancelled_locked(item.key.layer, item.seq);
            }
            cancelled_ += queue_.size();
            queue_.clear();
            to_join = std::move(worker_);
        }
        cv_work_.notify_all();
        cv_space_.notify_all();
        if (to_join.joinable()) {
            to_join.join();
        }
        {
            std::lock_guard<std::mutex> lock(mu_);
            stopped_ = true;
            in_flight_ = false;
            in_flight_speculative_ = false;
            in_flight_speculative_cancelled_ = false;
            in_flight_seq_ = 0ULL;
            in_flight_layer_ = 0U;
            for (auto& [layer, _] : layers_) {
                recompute_layer_completed_locked(layer);
            }
        }
        cv_done_.notify_all();
    }

    [[nodiscard]] std::size_t max_queue_depth() const noexcept { return max_queue_depth_; }

    [[nodiscard]] bool started() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return worker_.joinable();
    }

    [[nodiscard]] AsyncPrefetcherStats stats() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return AsyncPrefetcherStats{
            .submitted = submitted_,
            .completed = completed_,
            .cancelled = cancelled_,
            .failed = failed_,
            .pending = queue_.size(),
            .in_flight = in_flight_,
            .started = worker_.joinable(),
        };
    }

private:
    struct Item {
        std::uint64_t seq = 0ULL;
        PrefetchKey key{};
        FetchFn work;
    };

    struct LayerState {
        std::uint64_t submitted_seq = 0ULL;
        std::uint64_t completed_seq = 0ULL;
        std::uint64_t last_executed_seq = 0ULL;
        std::uint64_t last_cancelled_seq = 0ULL;
        std::size_t active_waiters = 0U;
        std::deque<std::uint64_t> cancelled_while_waiting;
        bool cancelled_overflow = false;
        std::exception_ptr error;
        bool error_speculative = false;
    };

    void mark_cancelled_locked(std::uint32_t layer, std::uint64_t seq) noexcept {
        if (const auto it = layers_.find(layer); it != layers_.end()) {
            auto& ls = it->second;
            ls.last_cancelled_seq = std::max(ls.last_cancelled_seq, seq);
            if (ls.active_waiters > 0U) {
                try {
                    ls.cancelled_while_waiting.push_back(seq);
                } catch (...) {
                    ls.cancelled_overflow = true;
                }
            }
        }
    }

    static std::size_t validate_depth(std::size_t depth) {
        if (depth == 0U) {
            throw std::invalid_argument("engram AsyncPrefetcher: max_queue_depth must be >= 1");
        }
        return depth;
    }

    std::uint64_t enqueue_locked(PrefetchKey key, FetchFn work, std::unique_lock<std::mutex>& lock) {
        if (!worker_.joinable()) {
            worker_ = std::thread([this] { worker_loop(); });
        }
        const std::uint64_t seq = next_seq_ + 1ULL;
        auto& ls = layers_[key.layer];
        queue_.push_back(Item{seq, key, std::move(work)});
        next_seq_ = seq;
        ls.submitted_seq = seq;
        ++submitted_;
        lock.unlock();
        cv_work_.notify_one();
        return seq;
    }

    void recompute_layer_completed_locked(std::uint32_t layer) noexcept {
        const auto it = layers_.find(layer);
        if (it == layers_.end()) return;
        auto& ls = it->second;
        if (in_flight_ && in_flight_layer_ == layer) {
            ls.completed_seq = std::max<std::uint64_t>(ls.completed_seq, in_flight_seq_ - 1U);
            return;
        }
        for (const auto& q : queue_) {
            if (q.key.layer == layer) {
                ls.completed_seq = std::max<std::uint64_t>(ls.completed_seq, q.seq - 1U);
                return;
            }
        }
        ls.completed_seq = ls.submitted_seq;
    }

    void worker_loop() noexcept {
        for (;;) {
            Item item;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_work_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
                if (stopping_ && queue_.empty()) {
                    return;
                }
                item = std::move(queue_.front());
                queue_.pop_front();
                in_flight_ = true;
                in_flight_speculative_ = item.key.speculative;
                in_flight_speculative_cancelled_ = false;
                in_flight_seq_ = item.seq;
                in_flight_layer_ = item.key.layer;
            }
            cv_space_.notify_one();

            std::exception_ptr err;
            try {
                item.work(item.key);
            } catch (...) {
                err = std::current_exception();
            }

            {
                std::lock_guard<std::mutex> lock(mu_);
                const bool was_spec_cancelled = in_flight_speculative_cancelled_;
                in_flight_ = false;
                in_flight_speculative_ = false;
                in_flight_speculative_cancelled_ = false;
                in_flight_seq_ = 0ULL;
                in_flight_layer_ = 0U;
                if (err) {
                    ++failed_;
                } else {
                    ++completed_;
                }
                if (const auto it = layers_.find(item.key.layer); it != layers_.end()) {
                    auto& ls = it->second;
                    if (item.key.speculative && was_spec_cancelled) {
                        mark_cancelled_locked(item.key.layer, item.seq);
                    } else if (err) {
                        if (!ls.error || (ls.error_speculative && !item.key.speculative)) {
                            ls.error = err;
                            ls.error_speculative = item.key.speculative;
                        }
                    } else {
                        ls.last_executed_seq = std::max(ls.last_executed_seq, item.seq);
                    }
                    recompute_layer_completed_locked(item.key.layer);
                }
            }
            cv_done_.notify_all();
            if (after_accounting_) {
                try {
                    after_accounting_(item.key);
                } catch (...) {
                    // An observer cannot change an already published result.
                }
            }
        }
    }

    FetchFn default_fetcher_;
    FetchFn after_accounting_;
    std::size_t max_queue_depth_ = kDefaultQueueDepth;

    mutable std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_space_;
    std::condition_variable cv_done_;
    std::thread worker_;
    std::deque<Item> queue_;
    std::unordered_map<std::uint32_t, LayerState> layers_;

    std::uint64_t next_seq_ = 0ULL;
    std::uint64_t submitted_ = 0ULL;
    std::uint64_t completed_ = 0ULL;
    std::uint64_t cancelled_ = 0ULL;
    std::uint64_t failed_ = 0ULL;
    std::uint64_t in_flight_seq_ = 0ULL;
    std::uint32_t in_flight_layer_ = 0U;
    bool in_flight_ = false;
    bool in_flight_speculative_ = false;
    bool in_flight_speculative_cancelled_ = false;
    bool stopping_ = false;
    bool stopped_ = false;
};

}  // namespace strix::engram
