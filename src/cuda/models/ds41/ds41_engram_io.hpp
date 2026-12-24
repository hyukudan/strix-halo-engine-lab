#pragma once
// The DeepSeek V4.1 CUDA decode's Engram record reader thread (host only; the prefill driver owns one per decode
// state). Header-only so the host tests exercise the same class the driver runs.

#include "strix/ds41_file_reader.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strix::ds41::cuda {

// The decode's Engram row reads on their own thread: one job = the rows of every Engram layer of a step, read layer
// by layer (one overlapped read per record, all of a layer in flight at once); the step waits per layer. A job is
// issued at the start of a step or, for the next token, as soon as a head step knows its greedy token. With a cache
// (cache_records > 0) a record already read is copied from RAM (the file is immutable): only the misses are read.
// issue_all (CudaPrefillOptions::engram_overlap): every layer's misses of a job are issued as one queue and each layer
// is released as soon as its own records are in (the same bytes; a later layer no longer waits behind the earlier
// layers' read latency). The cache then fills after the job, so a job's hits are the records cached before it.
class EngramIoThread {
public:
    explicit EngramIoThread(FileReader& reader, std::size_t cache_records = 0, bool issue_all = false,
                            std::span<std::uint64_t> gate = {})
        : reader_(reader), cache_(cache_records), published_cache_stats_{.capacity = cache_.cap},
          issue_all_(issue_all), gate_(gate), th_([this] { loop(); }) {}
    ~EngramIoThread() {
        {
            std::lock_guard<std::mutex> g(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        th_.join();
    }
    EngramIoThread(const EngramIoThread&) = delete;
    EngramIoThread& operator=(const EngramIoThread&) = delete;

    // At embedding entry or draft arrival both offset lists are known. Queue
    // them as one job, L1 first. wait_layer(0) releases L1 independently.
    void submit_lookahead(std::vector<std::uint64_t> l1, std::uint8_t* out1,
                          std::vector<std::uint64_t> l14, std::uint8_t* out14) {
        std::vector<std::vector<std::uint64_t>> offsets;
        offsets.push_back(std::move(l1));
        offsets.push_back(std::move(l14));
        submit(std::move(offsets), {out1, out14}, true);
    }

    struct CacheStats {
        std::uint64_t hits = 0, misses = 0, evictions = 0;
        std::uint64_t entries = 0, capacity = 0;
        std::uint64_t committed_inserts = 0, discarded_spec_misses = 0, staged_spec_misses = 0;
    };

    // offsets[i] of the records of layer i into outs[i] (the previous job must be complete: wait_idle_checked when its
    // records are used, else wait_idle). Submitting forgets the previous job's error.
    void submit(std::vector<std::vector<std::uint64_t>> offsets, std::vector<std::uint8_t*> outs,
                bool lookahead = false) {
        submit_impl(std::move(offsets), std::move(outs), lookahead, false, 1U, 0U);
    }
    // Speculative verify submission: cache misses are staged with token_index = token_base + k / token_stride
    // and only admitted to the flat open-addressed cache when commit_speculative(kept_tokens) is called.
    void submit_speculative(std::vector<std::vector<std::uint64_t>> offsets, std::vector<std::uint8_t*> outs,
                            std::size_t token_stride, std::uint32_t token_base = 0U, bool lookahead = false) {
        if (token_stride == 0U) throw std::invalid_argument("Engram speculative token stride");
        submit_impl(std::move(offsets), std::move(outs), lookahead, true, token_stride, token_base);
    }
    // Admit staged misses for token_index < kept_tokens (caller must wait_idle_checked first so no job is running).
    void commit_speculative(std::uint32_t kept_tokens) {
        std::lock_guard<std::mutex> g(mu_);
        if (busy_) throw std::logic_error("ds41 cuda decode: commit_speculative while Engram job is in flight");
        if (cache_.cap != 0U) {
            for (const auto& m : staged_misses_) {
                if (m.token_index < kept_tokens) {
                    if (cache_.insert(m.offset, staged_payload_.data() + m.payload_offset)) ++cache_committed_;
                } else {
                    ++cache_discarded_;
                }
            }
        }
        staged_misses_.clear();
        staged_payload_.clear();
        published_cache_stats_ = snapshot_cache_stats_unlocked();
    }
    void discard_speculative() {
        std::lock_guard<std::mutex> g(mu_);
        if (busy_) throw std::logic_error("ds41 cuda decode: discard_speculative while Engram job is in flight");
        cache_discarded_ += staged_misses_.size();
        staged_misses_.clear();
        staged_payload_.clear();
        published_cache_stats_ = snapshot_cache_stats_unlocked();
    }
    [[nodiscard]] CacheStats cache_stats() {
        std::lock_guard<std::mutex> g(mu_);
        return published_cache_stats_;
    }
    // the job's layer i is in (wait on condition variable when not yet published)
    void wait_layer(std::uint32_t i, bool /*spin*/) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return layers_done_.load(std::memory_order_acquire) > i; });
        if (error_) std::rethrow_exception(error_);
    }
    // The job is complete and every record it wrote is good: rethrows the job's error (a failed read, or a cache
    // insertion that failed after the last layer was released). Use it whenever a previous job's records are consumed
    // or kept (a prefetched row 0 that a following window reuses, the end of a step), before the next submit forgets
    // the error.
    void wait_idle_checked() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return !busy_; });
        if (error_) std::rethrow_exception(error_);
    }
    // The job is complete, its error ignored: only to drain a job whose records are discarded (a dropped prefetch,
    // cancellation, teardown).
    void wait_idle() noexcept {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return !busy_; });
    }
    // wall time of the last complete job (its start to the last layer in) and the part spent issuing the reads
    [[nodiscard]] double last_seconds() {
        std::lock_guard<std::mutex> g(mu_);
        return last_seconds_;
    }
    [[nodiscard]] double last_issue_seconds() {
        std::lock_guard<std::mutex> g(mu_);
        return last_issue_seconds_;
    }

private:
    void submit_impl(std::vector<std::vector<std::uint64_t>> offsets, std::vector<std::uint8_t*> outs,
                     bool lookahead, bool speculative, std::size_t token_stride, std::uint32_t token_base) {
        std::lock_guard<std::mutex> g(mu_);
        if (busy_) throw std::logic_error("ds41 cuda decode: Engram job submitted while one is in flight");
        if (outs.size() != offsets.size()) throw std::invalid_argument("Engram output count");
        for (std::size_t i = 0; i < offsets.size(); ++i)
            if (!offsets[i].empty() && !outs[i]) throw std::invalid_argument("missing Engram output");
        staged_ = issue_all_ || lookahead;
        speculative_ = speculative;
        spec_token_stride_ = token_stride;
        spec_token_base_ = token_base;
        if (!gate_.empty()) {
            if (gate_.size() <= offsets.size() || generation_ == UINT64_MAX - 1)
                throw std::logic_error("invalid Engram gate capacity or sequence");
            // Previous consumer has completed. Clear any discarded job's abort.
            for (std::size_t i = 1; i < gate_.size(); ++i) gate_[i] = 0;
            gate_[0] = generation_ + 1U;
        }
        offsets_ = std::move(offsets);
        outs_ = std::move(outs);
        error_ = nullptr;
        layers_done_.store(0U, std::memory_order_release);
        busy_ = true;
        ++generation_;
        cv_.notify_all();
    }

    static constexpr std::size_t kRecord = 264U;
    // Flat open-addressed CLOCK cache by file offset (no heap nodes, no tombstones, no per-insert allocations).
    struct RowCache {
        static constexpr std::size_t kMaxCap = std::size_t{1} << 29U;
        explicit RowCache(std::size_t n) : cap(std::min(n, kMaxCap)) {
            if (cap == 0U) return;
            std::size_t size = 1U;
            while (size < 2U * cap) size *= 2U;
            // Only indexed slots are readable. Avoid touching the entire multi-GiB
            // record budget on the first step before a single record is loaded.
            rows = std::unique_ptr<std::uint8_t[]>(new std::uint8_t[cap * kRecord]);
            key.resize(cap, 0U);
            ref.resize(cap, 0U);
            index.resize(size, 0U);
        }
        std::size_t cap = 0, used = 0, hand = 0;
        std::uint64_t evictions = 0;
        std::unique_ptr<std::uint8_t[]> rows;
        std::vector<std::uint64_t> key;
        std::vector<std::uint8_t> ref;
        std::vector<std::uint32_t> index;  // slot + 1; 0 = empty

        [[nodiscard]] std::size_t bucket(std::uint64_t off) const noexcept {
            off ^= off >> 30U; off *= 0xbf58476d1ce4e5b9ULL;
            off ^= off >> 27U; off *= 0x94d049bb133111ebULL;
            off ^= off >> 31U;
            return static_cast<std::size_t>(off) & (index.size() - 1U);
        }
        bool get(std::uint64_t off, std::uint8_t* out) noexcept {
            if (cap == 0U) return false;
            const std::size_t mask = index.size() - 1U;
            std::size_t p = bucket(off);
            while (index[p] != 0U) {
                const std::size_t slot = static_cast<std::size_t>(index[p] - 1U);
                if (key[slot] == off) {
                    ref[slot] = 1U;
                    std::memcpy(out, rows.get() + slot * kRecord, kRecord);
                    return true;
                }
                p = (p + 1U) & mask;
            }
            return false;
        }
        void erase(std::uint64_t off) noexcept {
            const std::size_t mask = index.size() - 1U;
            std::size_t hole = bucket(off);
            while (key[index[hole] - 1U] != off) hole = (hole + 1U) & mask;
            std::size_t p = (hole + 1U) & mask;
            while (index[p] != 0U) {
                const std::size_t home = bucket(key[index[p] - 1U]);
                if (((hole - home) & mask) < ((p - home) & mask)) {
                    index[hole] = index[p];
                    hole = p;
                }
                p = (p + 1U) & mask;
            }
            index[hole] = 0U;
        }
        bool insert(std::uint64_t off, const std::uint8_t* rec) noexcept {
            if (cap == 0U) return false;
            const std::size_t mask = index.size() - 1U;
            std::size_t probe = bucket(off);
            while (index[probe] != 0U) {
                const std::size_t slot = static_cast<std::size_t>(index[probe] - 1U);
                if (key[slot] == off) {
                    ref[slot] = 1U;
                    return false;
                }
                probe = (probe + 1U) & mask;
            }
            std::size_t slot = 0U;
            if (used < cap) {
                slot = used++;
            } else {
                while (ref[hand] != 0U) {
                    ref[hand] = 0U;
                    hand = (hand + 1U) % cap;
                }
                slot = hand;
                hand = (hand + 1U) % cap;
                erase(key[slot]);
                ++evictions;
            }
            key[slot] = off;
            ref[slot] = 0U;  // cold insert starts probationary (referenced = false)
            std::memcpy(rows.get() + slot * kRecord, rec, kRecord);
            std::size_t p = bucket(off);
            while (index[p] != 0U) p = (p + 1U) & mask;
            index[p] = static_cast<std::uint32_t>(slot + 1U);
            return true;
        }
    };
    struct StagedMiss {
        std::uint64_t offset = 0;
        std::uint32_t token_index = 0;
        std::size_t payload_offset = 0;
    };
    void record_miss(std::uint64_t off, std::size_t k, const std::uint8_t* rec, bool speculative,
                     std::size_t token_stride, std::uint32_t token_base) {
        if (!speculative) {
            if (cache_.insert(off, rec)) ++cache_committed_;
            return;
        }
        constexpr std::size_t kMaxStagedMisses = 65536U;
        if (staged_misses_.size() >= kMaxStagedMisses) {
            ++cache_discarded_;
            return;
        }
        const std::uint32_t tok_idx = token_base + static_cast<std::uint32_t>(k / token_stride);
        const std::size_t pay_off = staged_payload_.size();
        staged_payload_.insert(staged_payload_.end(), rec, rec + kRecord);
        staged_misses_.push_back(StagedMiss{off, tok_idx, pay_off});
    }
    // one layer's records: hits from the cache, the misses read in one queued batch (then cached or staged)
    void read_layer(const std::vector<std::uint64_t>& offs, std::uint8_t* out,
                    bool speculative, std::size_t token_stride, std::uint32_t token_base) {
        if (cache_.cap == 0U) {
            reader_.read_records_queued(offs, kRecord, out);
            return;
        }
        miss_at_.clear();
        miss_off_.clear();
        for (std::size_t k = 0; k < offs.size(); ++k) {
            if (cache_.get(offs[k], out + k * kRecord)) {
                ++cache_hits_;
            } else {
                ++cache_misses_;
                miss_at_.push_back(k);
                miss_off_.push_back(offs[k]);
            }
        }
        if (miss_off_.empty()) return;
        miss_rows_.resize(miss_off_.size() * kRecord);
        reader_.read_records_queued(miss_off_, kRecord, miss_rows_.data());
        for (std::size_t j = 0; j < miss_at_.size(); ++j) {
            const std::uint8_t* rec = miss_rows_.data() + j * kRecord;
            std::memcpy(out + miss_at_[j] * kRecord, rec, kRecord);
            record_miss(miss_off_[j], miss_at_[j], rec, speculative, token_stride, token_base);
        }
    }

    // every layer's records of a job: the cache hits copied first, then every miss in one staged queue; layer i is
    // released (layers_done_ = i + 1) once its misses are in; the misses enter the cache (or staging) after the last
    // layer (an insertion never evicts a hit this job still copies)
    void read_job_staged(const std::vector<std::vector<std::uint64_t>>& offsets, const std::vector<std::uint8_t*>& outs,
                         bool speculative, std::size_t token_stride, std::uint32_t token_base) {
        const std::size_t L = offsets.size();
        miss_at_.clear();
        miss_off_.clear();
        miss_layer_end_.assign(L, 0U);
        for (std::size_t i = 0; i < L; ++i) {
            const auto& offs = offsets[i];
            for (std::size_t k = 0; k < offs.size(); ++k) {
                if (cache_.get(offs[k], outs[i] + k * kRecord)) {
                    ++cache_hits_;
                } else {
                    if (cache_.cap != 0U) ++cache_misses_;
                    miss_at_.push_back(k);
                    miss_off_.push_back(offs[k]);
                }
            }
            miss_layer_end_[i] = miss_off_.size();
        }
        miss_rows_.resize(miss_off_.size() * kRecord);
        const auto release = [&](std::size_t i) {
            for (std::size_t j = i ? miss_layer_end_[i - 1U] : 0U; j < miss_layer_end_[i]; ++j)
                std::memcpy(outs[i] + miss_at_[j] * kRecord, miss_rows_.data() + j * kRecord, kRecord);
            publish(i);
            {
                std::lock_guard<std::mutex> g(mu_);
                layers_done_.store(static_cast<std::uint32_t>(i + 1U), std::memory_order_release);
            }
            cv_.notify_all();
        };
        if (miss_off_.empty()) {
            for (std::size_t i = 0; i < L; ++i) release(i);
            return;
        }
        reader_.read_records_queued_staged(miss_off_, kRecord, miss_rows_.data(), miss_layer_end_, release);
        if (cache_.cap != 0U)
            for (std::size_t j = 0; j < miss_off_.size(); ++j)
                record_miss(miss_off_[j], miss_at_[j], miss_rows_.data() + j * kRecord, speculative, token_stride, token_base);
    }

    void publish(std::size_t i, bool failed = false) noexcept {
        if (!gate_.empty())
            std::atomic_ref<std::uint64_t>(gate_[1 + i]).store(failed ? UINT64_MAX : generation_, std::memory_order_release);
    }

    void loop() {
#ifdef _WIN32
        // the completions of the reads are delivered to this thread: it must not wait behind normal-priority work
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#endif
        std::uint64_t seen = 0;
        for (;;) {
            std::vector<std::vector<std::uint64_t>> offsets;
            std::vector<std::uint8_t*> outs;
            bool staged = false, speculative = false;
            std::size_t token_stride = 1U;
            std::uint32_t token_base = 0U;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || generation_ != seen; });
                if (stop_) return;
                seen = generation_;
                offsets = std::move(offsets_);
                outs = std::move(outs_);
                staged = staged_;
                speculative = speculative_;
                token_stride = spec_token_stride_;
                token_base = spec_token_base_;
            }
            const auto t0 = std::chrono::steady_clock::now();
            const double issue0 = reader_.stats().issue_seconds;
            std::exception_ptr err;
            if (staged && offsets.size() > 1U) {
                try {
                    read_job_staged(offsets, outs, speculative, token_stride, token_base);
                } catch (...) {
                    err = std::current_exception();
                }
                if (err) {  // the layers not yet released end with the error (wait_layer rethrows it); an error after the
                            // last release (cache insertion) stays for wait_idle_checked
                    {
                        std::lock_guard<std::mutex> g(mu_);
                        for (std::size_t i = layers_done_.load(); i < offsets.size(); ++i) publish(i, true);
                        if (!error_) error_ = err;
                        layers_done_.store(static_cast<std::uint32_t>(offsets.size()), std::memory_order_release);
                    }
                    cv_.notify_all();
                }
            } else
            for (std::size_t i = 0; i < offsets.size(); ++i) {
                try {
                    if (!err && !offsets[i].empty()) read_layer(offsets[i], outs[i], speculative, token_stride, token_base);
                } catch (...) {
                    err = std::current_exception();
                }
                {
                    std::lock_guard<std::mutex> g(mu_);
                    publish(i, err != nullptr);
                    if (err && !error_) error_ = err;
                    layers_done_.store(static_cast<std::uint32_t>(i + 1U), std::memory_order_release);
                }
                cv_.notify_all();
            }
            {
                std::lock_guard<std::mutex> g(mu_);
                last_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                last_issue_seconds_ = reader_.stats().issue_seconds - issue0;
                published_cache_stats_ = snapshot_cache_stats_unlocked();
                layers_done_.store(~0U, std::memory_order_release);
                busy_ = false;
            }
            cv_.notify_all();
        }
    }

    FileReader& reader_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::vector<std::uint64_t>> offsets_;
    std::vector<std::uint8_t*> outs_;
    std::exception_ptr error_;
    std::atomic<std::uint32_t> layers_done_{0U};
    std::uint64_t generation_ = 0;
    bool busy_ = false, stop_ = false;
    double last_seconds_ = 0.0, last_issue_seconds_ = 0.0;
    CacheStats snapshot_cache_stats_unlocked() const noexcept {
        return CacheStats{
            .hits = cache_hits_,
            .misses = cache_misses_,
            .evictions = cache_.evictions,
            .entries = cache_.used,
            .capacity = cache_.cap,
            .committed_inserts = cache_committed_,
            .discarded_spec_misses = cache_discarded_,
            .staged_spec_misses = staged_misses_.size(),
        };
    }
    RowCache cache_;
    CacheStats published_cache_stats_{};
    std::uint64_t cache_hits_ = 0, cache_misses_ = 0, cache_committed_ = 0, cache_discarded_ = 0;
    std::vector<StagedMiss> staged_misses_;
    std::vector<std::uint8_t> staged_payload_;
    std::vector<std::size_t> miss_at_;
    std::vector<std::uint64_t> miss_off_;
    std::vector<std::uint8_t> miss_rows_;
    std::vector<std::size_t> miss_layer_end_;  // read_job_staged: the misses of layers [0, i] end at miss_layer_end_[i]
    bool issue_all_ = false, staged_ = false, speculative_ = false;
    std::size_t spec_token_stride_ = 1U;
    std::uint32_t spec_token_base_ = 0U;
    std::span<std::uint64_t> gate_;  // target, then ready words in job order
    std::thread th_;  // last: starts after the members above exist
};

}  // namespace strix::ds41::cuda
