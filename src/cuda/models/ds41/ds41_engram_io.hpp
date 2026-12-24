#pragma once
// The DeepSeek V4.1 CUDA decode's Engram record reader thread (host only; the prefill driver owns one per decode
// state). Header-only so the host tests exercise the same class the driver runs.

#include "strix/ds41_file_reader.hpp"
#include "strix/engram/hot_snapshot.hpp"
#include "strix/engram/row_reader.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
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
                            std::span<std::uint64_t> gate = {},
                            std::span<const strix::engram::Table> tables = {},
                            std::optional<strix::engram::SnapshotOptions> snapshot = std::nullopt)
        : reader_(reader), cache_(cache_records), tables_(tables.begin(), tables.end()),
          issue_all_(issue_all), gate_(gate) {
        init_snapshot(snapshot);
        published_cache_stats_ = snapshot_cache_stats_unlocked();
        th_ = std::thread([this] { loop(); });
    }
    ~EngramIoThread() {
        {
            std::lock_guard<std::mutex> g(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
        if (cache_.cap != 0U && !tables_.empty() && !snapshot_opts_.save_path.empty() &&
            snapshot_opts_.max_bytes != 0ULL) {
            const bool clean_same_path = (snapshot_opts_.load_path == snapshot_opts_.save_path) &&
                                         (snapshot_loaded_entries_ > 0ULL) &&
                                         (cache_committed_ == 0ULL) &&
                                         (cache_misses_ == 0ULL);
            if (!clean_same_path && cache_.used > 0U) {
                const auto saved = save_snapshot_unlocked(snapshot_opts_.save_path, snapshot_opts_.max_bytes);
                if (!saved.ok) {
                    std::fprintf(stderr, "engram_hot_snapshot action=save_failed path=%s reason=\"%s\"\n",
                                 snapshot_opts_.save_path.string().c_str(), saved.error.c_str());
                }
            }
        }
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
        std::uint64_t snapshot_loaded_entries = 0, snapshot_saved_entries = 0;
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
    // Persistent hot-set snapshot (STRXEHS1): caller must wait_idle_checked() first so no job is in flight.
    strix::engram::SnapshotLoadResult load_snapshot(const std::filesystem::path& path,
                                                    std::optional<std::uint64_t> max_bytes = std::nullopt) {
        std::lock_guard<std::mutex> g(mu_);
        if (busy_) throw std::logic_error("ds41 cuda decode: load_snapshot while Engram job is in flight");
        const std::uint64_t budget = max_bytes.has_value()
            ? *max_bytes
            : (snapshot_opts_.max_bytes != 0ULL ? snapshot_opts_.max_bytes
                                                : (strix::engram::kSnapshotDefaultMaxMiB << 20U));
        const auto res = load_snapshot_unlocked(path, budget);
        published_cache_stats_ = snapshot_cache_stats_unlocked();
        return res;
    }
    strix::engram::SnapshotSaveResult save_snapshot(const std::filesystem::path& path,
                                                    std::optional<std::uint64_t> max_bytes = std::nullopt) {
        std::lock_guard<std::mutex> g(mu_);
        if (busy_) throw std::logic_error("ds41 cuda decode: save_snapshot while Engram job is in flight");
        const std::uint64_t budget = max_bytes.has_value()
            ? *max_bytes
            : (snapshot_opts_.max_bytes != 0ULL ? snapshot_opts_.max_bytes
                                                : (strix::engram::kSnapshotDefaultMaxMiB << 20U));
        const auto res = save_snapshot_unlocked(path, budget);
        published_cache_stats_ = snapshot_cache_stats_unlocked();
        return res;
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
                    const std::uint8_t s = ref[slot];
                    ref[slot] = static_cast<std::uint8_t>(((s < 0xFEU) ? static_cast<std::uint8_t>(s + 2U) : s) | 1U);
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
                    const std::uint8_t s = ref[slot];
                    ref[slot] = static_cast<std::uint8_t>(((s < 0xFEU) ? static_cast<std::uint8_t>(s + 2U) : s) | 1U);
                    return false;
                }
                probe = (probe + 1U) & mask;
            }
            std::size_t slot = 0U;
            if (used < cap) {
                slot = used++;
            } else {
                while ((ref[hand] & 1U) != 0U) {
                    const std::uint8_t h = static_cast<std::uint8_t>(ref[hand] >> 1U);
                    ref[hand] = static_cast<std::uint8_t>(
                        (h > 1U ? static_cast<unsigned>((h + 1U) >> 1U) : static_cast<unsigned>(h)) << 1U);
                    hand = (hand + 1U) % cap;
                }
                slot = hand;
                hand = (hand + 1U) % cap;
                erase(key[slot]);
                ++evictions;
            }
            key[slot] = off;
            ref[slot] = 0U;  // cold insert starts probationary (referenced = false, hits = 0)
            std::memcpy(rows.get() + slot * kRecord, rec, kRecord);
            std::size_t p = bucket(off);
            while (index[p] != 0U) p = (p + 1U) & mask;
            index[p] = static_cast<std::uint32_t>(slot + 1U);
            return true;
        }
        void clear() noexcept {
            std::fill(index.begin(), index.end(), 0U);
            used = 0U;
            hand = 0U;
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
    void init_snapshot(const std::optional<strix::engram::SnapshotOptions>& snapshot) {
        if (snapshot.has_value()) {
            snapshot_opts_ = *snapshot;
            if (snapshot_opts_.max_bytes == 0ULL) {
                snapshot_opts_.load_path.clear();
                snapshot_opts_.save_path.clear();
            }
        } else if (!tables_.empty()) {
            const std::uint64_t cache_budget_bytes = static_cast<std::uint64_t>(cache_.cap) * 288ULL;
            snapshot_opts_ = strix::engram::resolve_snapshot_options(cache_budget_bytes);
        }
        if (cache_.cap != 0U && !tables_.empty() && !snapshot_opts_.load_path.empty() &&
            snapshot_opts_.max_bytes != 0ULL) {
            const auto loaded = load_snapshot_unlocked(snapshot_opts_.load_path, snapshot_opts_.max_bytes);
            if (!loaded.ok && !loaded.missing) {
                std::fprintf(stderr, "engram_hot_snapshot action=ignore path=%s reason=\"%s\"\n",
                             snapshot_opts_.load_path.string().c_str(), loaded.error.c_str());
            }
        }
    }

    strix::engram::SnapshotGeometry snapshot_geometry() const {
        strix::engram::SnapshotGeometry g{};
        g.disk_row_bytes = static_cast<std::uint32_t>(kRecord);
        g.payload_row_bytes = static_cast<std::uint32_t>(kRecord);
        g.row_scale = strix::engram::RowScale::e8m0_per32;
        g.tables.reserve(tables_.size());
        for (std::size_t t = 0U; t < tables_.size(); ++t) {
            g.tables.push_back(strix::engram::SnapshotTableView{tables_[t].rows, static_cast<std::uint32_t>(t)});
        }
        g.model_digest = snapshot_opts_.model_digest;
        return g;
    }

    strix::engram::SnapshotLoadResult load_snapshot_unlocked(const std::filesystem::path& path,
                                                             std::uint64_t max_bytes) noexcept {
        strix::engram::SnapshotLoadResult res{};
        if (cache_.cap == 0U) {
            res.error = "row cache disabled";
            return res;
        }
        if (tables_.empty()) {
            res.error = "no Engram table geometry configured";
            return res;
        }
        try {
            struct PrepareCtx {
                EngramIoThread* self = nullptr;
                bool prepared = false;
            } ctx{this, false};

            auto prepare_fn = [](void* raw_ctx, std::span<const std::uint64_t> packed_keys) -> std::uint8_t* {
                auto* c = static_cast<PrepareCtx*>(raw_ctx);
                auto* self = c->self;
                auto& cache = self->cache_;
                if (packed_keys.size() > cache.cap) return nullptr;

                cache.clear();
                c->prepared = true;
                const std::size_t mask = cache.index.size() - 1U;
                for (std::size_t i = 0U; i < packed_keys.size(); ++i) {
                    const std::uint64_t pk = packed_keys[i];
                    const std::uint8_t tbl = strix::engram::unpack_snapshot_table(pk);
                    const std::uint64_t row = strix::engram::unpack_snapshot_row(pk);
                    const std::uint8_t heat = strix::engram::unpack_snapshot_heat(pk);
                    const std::uint64_t off = self->tables_[tbl].file_offset + row * static_cast<std::uint64_t>(kRecord);
                    std::size_t p = cache.bucket(off);
                    while (cache.index[p] != 0U) {
                        if (cache.key[cache.index[p] - 1U] == off) {
                            cache.clear();
                            return nullptr;
                        }
                        p = (p + 1U) & mask;
                    }
                    cache.key[i] = off;
                    cache.ref[i] = static_cast<std::uint8_t>(
                        (std::clamp<unsigned>(static_cast<unsigned>(heat) >> 1U, 1U, 127U) << 1U) | 1U);
                    cache.index[p] = static_cast<std::uint32_t>(i + 1U);
                }
                cache.used = packed_keys.size();
                cache.hand = 0U;
                return cache.rows.get();
            };

            const auto geom = snapshot_geometry();
            res = strix::engram::read_hot_snapshot(path, geom, static_cast<std::uint64_t>(cache_.cap), max_bytes,
                                                   prepare_fn, &ctx);
            if (!res.ok) {
                if (ctx.prepared) cache_.clear();
            } else {
                snapshot_loaded_entries_ = res.loaded_entries;
            }
        } catch (const std::exception& e) {
            cache_.clear();
            res.ok = false;
            res.error = e.what();
        } catch (...) {
            cache_.clear();
            res.ok = false;
            res.error = "unknown exception loading hot snapshot";
        }
        return res;
    }

    strix::engram::SnapshotSaveResult save_snapshot_unlocked(const std::filesystem::path& path,
                                                             std::uint64_t max_bytes) noexcept {
        strix::engram::SnapshotSaveResult res{};
        if (cache_.cap == 0U) {
            res.error = "row cache disabled";
            return res;
        }
        if (tables_.empty()) {
            res.error = "no Engram table geometry configured";
            return res;
        }
        if (max_bytes == 0ULL) {
            res.error = "snapshot budget is zero";
            return res;
        }
        try {
            const auto geom = snapshot_geometry();
            const std::uint64_t max_entries = strix::engram::snapshot_max_entries_for_budget(
                max_bytes, static_cast<std::uint32_t>(tables_.size()), static_cast<std::uint32_t>(kRecord));
            const std::size_t cap_entries =
                static_cast<std::size_t>(std::min<std::uint64_t>(max_entries, cache_.used));

            auto score_of = [&](std::size_t slot) noexcept -> std::uint16_t {
                return static_cast<std::uint16_t>(cache_.ref[slot]);
            };
            auto key_of = [&](std::size_t slot, std::uint64_t& packed_out) noexcept -> bool {
                const std::uint64_t off = cache_.key[slot];
                for (std::size_t t = 0U; t < tables_.size(); ++t) {
                    const std::uint64_t base = tables_[t].file_offset;
                    const std::uint64_t span_bytes = tables_[t].rows * static_cast<std::uint64_t>(kRecord);
                    if (off >= base && (off - base) < span_bytes && ((off - base) % kRecord) == 0ULL) {
                        const std::uint64_t row = (off - base) / kRecord;
                        const std::uint8_t heat = static_cast<std::uint8_t>(
                            std::clamp<unsigned>(static_cast<unsigned>(cache_.ref[slot]) >> 1U, 1U, 127U));
                        packed_out = strix::engram::pack_snapshot_key(heat, static_cast<std::uint8_t>(t), row);
                        return true;
                    }
                }
                return false;
            };

            const auto winners = strix::engram::select_hot_snapshot_winners(cache_.used, cap_entries, score_of, key_of);
            res = strix::engram::write_hot_snapshot(path, geom, winners, cache_.rows.get(), cache_.cap);
            if (res.ok) {
                snapshot_saved_entries_ = res.saved_entries;
            }
        } catch (const std::exception& e) {
            res.ok = false;
            res.error = e.what();
        } catch (...) {
            res.ok = false;
            res.error = "unknown exception saving hot snapshot";
        }
        return res;
    }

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
            .snapshot_loaded_entries = snapshot_loaded_entries_,
            .snapshot_saved_entries = snapshot_saved_entries_,
        };
    }
    RowCache cache_;
    std::vector<strix::engram::Table> tables_;
    strix::engram::SnapshotOptions snapshot_opts_{};
    CacheStats published_cache_stats_{};
    std::uint64_t cache_hits_ = 0, cache_misses_ = 0, cache_committed_ = 0, cache_discarded_ = 0;
    std::uint64_t snapshot_loaded_entries_ = 0, snapshot_saved_entries_ = 0;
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
