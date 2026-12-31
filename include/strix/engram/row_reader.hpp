#pragma once

// Concurrent reader of Engram rows from a model file (residency file_direct / file_cached). With direct I/O every
// row is read as the aligned 4 KiB page(s) holding it (O_DIRECT), which leaves the page cache to the resident model;
// without it plain pread is used. On Linux with direct I/O the batch goes through one deep read queue
// (core/direct_row_fetch.hpp) instead of one positional read per row on the worker threads: the same bytes.
// Optional CLOCK payload cache with batch offset deduplication, sized by the caller's byte budget.
// read() blocks until every row of the batch is in `out` (request i at out[i * row_bytes]) and throws on any short
// or failed read. Row size comes from the family's RowFormat (strix/engram/spec.hpp).

#include "strix/engram/async_prefetcher.hpp"
#include "strix/engram/hot_snapshot.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace strix::core {
class DirectRowFetcher;
}

namespace strix::engram {

// Location of one Engram layer table in a model file.
struct Table {
    std::uint64_t file_offset = 0;  // absolute offset of row 0
    std::uint64_t rows = 0;
    std::filesystem::path file = {};  // optional per-table file; empty uses the reader's primary file
};
struct RowRequest {
    std::uint32_t table = 0;
    std::uint64_t row = 0;
};
struct ReaderStats {
    std::uint64_t requests = 0, page_reads = 0, page_bytes = 0, batches = 0;
    // Unique offsets served by the payload cache / disk, and repeated offsets within a batch.
    std::uint64_t payload_hits = 0, payload_misses = 0, batch_duplicates = 0;
    std::uint64_t payload_hit_bytes = 0, duplicate_bytes = 0, output_bytes = 0;
    std::uint64_t cache_capacity = 0, cache_entries = 0, cache_storage_bytes = 0, cache_evictions = 0;
    // Commit-gated speculative cache telemetry: rows admitted vs rejected/discarded drafts vs currently staged.
    std::uint64_t committed_inserts = 0, discarded_spec_misses = 0, staged_spec_misses = 0;
    std::uint64_t spec_rejected_inserts = 0;
    // Persistent hot-set snapshot telemetry (STRXEHS1).
    std::uint64_t snapshot_loaded_entries = 0, snapshot_saved_entries = 0;
    // Adaptive O_DIRECT vs buffered-read policy batch routing telemetry.
    std::uint64_t adaptive_direct_batches = 0, adaptive_buffered_batches = 0;
    // Opt-in latency breakdown telemetry (STRIX_ENGRAM_STATS=1; 0 when disabled).
    std::uint64_t lock_wait_ns = 0, io_ns = 0;
    double busy_seconds = 0.0;  // wall time inside read()
    [[nodiscard]] double hit_rate() const noexcept {
        const std::uint64_t unique = payload_hits + payload_misses;
        return unique != 0U ? static_cast<double>(payload_hits) / static_cast<double>(unique) : 0.0;
    }
};

enum class DirectIoMode : std::uint8_t {
    // Follow `ReaderOptions::direct_io` unconditionally (default; preserves exact existing behavior).
    fixed = 0,
    // Keep O_DIRECT (and direct ring queue) for sparse batches, and switch dense cold sweeps to a
    // lazily-opened buffered descriptor (OS page cache) when unique misses exceed page density or
    // cold-sweep thresholds, avoiding up to 4096 / row_bytes (21.3x for 192 B rows) O_DIRECT amplification.
    adaptive = 1,
};

struct AdaptiveDirectPolicy {
    DirectIoMode mode = DirectIoMode::fixed;
    // Minimum unique misses in a batch before considering buffered reads (keeps sparse decode on O_DIRECT).
    std::size_t min_unique_misses = 256U;
    // Minimum unique misses per distinct 4 KiB page to classify a batch as dense (> 1.0 shares pages).
    double min_misses_per_page = 1.25;
    // Large cold-sweep miss count threshold (0 disables): switches sub-page rows (row_bytes < 4096) to
    // buffered OS page-cache reads so neighboring rows on touched 4 KiB pages stay cached across sweeps.
    std::size_t cold_sweep_misses = 4096U;
};

struct AdaptiveBatchMetrics {
    std::size_t unique_misses = 0U;
    std::size_t distinct_pages = 0U;
    std::uint32_t row_bytes = 0U;
};

// Pure adaptive O_DIRECT vs buffered-read classifier (returns false for DirectIoMode::fixed).
[[nodiscard]] bool should_use_buffered_read(const AdaptiveDirectPolicy& policy,
                                            const AdaptiveBatchMetrics& metrics) noexcept;

// Opt-in env-backed AdaptiveDirectPolicy helper (STRIX_ENGRAM_ADAPTIVE_DIRECT, default OFF;
// STRIX_ENGRAM_ADAPTIVE_MIN_MISSES; STRIX_ENGRAM_ADAPTIVE_MIN_DENSITY;
// STRIX_ENGRAM_ADAPTIVE_COLD_SWEEP_MISSES). Uses strix::envcfg (zero raw getenv).
[[nodiscard]] AdaptiveDirectPolicy default_adaptive_direct_policy();

struct ReaderOptions {
    std::uint32_t row_bytes = 0;            // on-disk RowFormat::bytes(), 1 .. 4096
    unsigned threads = 16;                  // 1 .. 256 worker threads
    bool direct_io = true;
    std::uint64_t payload_cache_bytes = 0;  // 0: no payload cache
    bool ring_io = true;                    // direct I/O on Linux: one deep read queue
    unsigned ring_depth = 256;              // reads in flight on the queue (0: worker threads)
    // Opt-in FAST 98 B cache codec for raw BF16 tables (default OFF): reads `row_bytes` (2 * N B) from disk,
    // transcodes on miss to i8_bf16_per_row (N + 2 B), stores & returns N + 2 B per row (+75% rows/GiB, 50% H2D).
    bool cache_i8_bf16 = false;
    // On-disk row scale format (used to tag cached rows in persistent hot-set snapshots when cache_i8_bf16 == false).
    RowScale disk_row_scale = RowScale::none;
    // Optional explicit persistent hot-set snapshot configuration (overrides STRIX_ENGRAM_SNAPSHOT* env vars).
    std::optional<SnapshotOptions> snapshot = std::nullopt;
    // Shared AsyncPrefetcher lookahead hook (default ON; honors STRIX_ENGRAM_ASYNC_PREFETCH=0 for sync fallback).
    // Queue depth 0 disables RowReader's built-in AsyncPrefetcher. Worker thread starts lazily on first prefetch.
    bool async_prefetch = true;
    std::size_t async_prefetch_queue_depth = AsyncPrefetcher::kDefaultQueueDepth;
    // Adaptive O_DIRECT vs buffered-read policy (default `fixed`: exact existing behavior).
    AdaptiveDirectPolicy adaptive_direct{};
};

struct PayloadCacheBudgetPolicy {
    std::uint64_t min_bytes = 256ULL << 20U;      // 256 MiB floor once headroom is met
    std::uint64_t max_bytes = 48ULL << 30U;       // 48 GiB safe auto ceiling
    std::uint64_t headroom_bytes = 16ULL << 30U;  // >= 16 GiB preserved for OS/UMA safety margin
    double free_fraction = 0.45;                  // auto target share of available host RAM
};

// Best-effort query of currently available host RAM in bytes (Linux /proc/meminfo MemAvailable,
// Windows GlobalMemoryStatusEx ullAvailPhys; 0 when unavailable).
[[nodiscard]] std::uint64_t available_host_memory_bytes() noexcept;

// Pure auto-sizing helper (used by default_payload_cache_budget and host tests).
[[nodiscard]] std::uint64_t compute_payload_cache_budget(
    std::uint64_t available_bytes, std::uint64_t default_mib = 256U,
    const PayloadCacheBudgetPolicy& policy = {}) noexcept;

// Dynamic free-RAM CLOCK payload cache budget for Engram row readers: preserves >= 16 GiB OS/UMA headroom,
// scales up to clamp(MemAvailable * 0.45, 256 MiB, 48 GiB) on high-RAM hosts, and falls back to
// min(MemAvailable / 64, default_mib MiB) on tight hosts. Overridable via STRIX_ENGRAM_PAYLOAD_CACHE_MIB
// (or STRIX_ENGRAM_CACHE_MIB, 0 disables caching, max 65536 MiB).
[[nodiscard]] std::uint64_t default_payload_cache_budget(std::uint64_t default_mib = 256U);

// Opt-in FAST 98 B (96xINT8 + BF16 scale) cache codec gate: STRIX_ENGRAM_CACHE_I8 (default OFF).
[[nodiscard]] bool cache_i8_bf16_enabled();

// Shared async Engram lookahead prefetch gate: STRIX_ENGRAM_ASYNC_PREFETCH (default ON; 0 = sync fallback).
[[nodiscard]] bool async_prefetch_enabled();

// Opt-in RowReader hit/latency summary on destruction: STRIX_ENGRAM_STATS (default OFF).
[[nodiscard]] bool engram_stats_enabled();

// Opt-in admission of rejected speculative-draft rows into PayloadCache headroom (<90% occupancy,
// zero evictions, score=0 so snapshot hotness is untouched): STRIX_ENGRAM_CACHE_SPEC_REJECTED (default ON; W13-316).
[[nodiscard]] bool cache_spec_rejected_enabled();

class RowReader {
public:
    RowReader(const std::filesystem::path& file, std::vector<Table> tables, const ReaderOptions& options);
    RowReader(std::vector<Table> tables, const ReaderOptions& options);
    ~RowReader();
    RowReader(const RowReader&) = delete;
    RowReader& operator=(const RowReader&) = delete;
    void read(std::span<const RowRequest> requests, std::span<std::uint8_t> out);
    // Speculative verify read: serves cache hits and disk misses into `out`, but stages misses in a
    // probationary queue tagged with `token_base + (request_index / token_stride)` instead of inserting
    // into PayloadCache immediately. Call commit_speculative* or discard_speculative after verification.
    void read_speculative(std::span<const RowRequest> requests, std::span<std::uint8_t> out,
                          std::size_t token_stride, std::uint32_t token_base = 0U);
    void read_speculative(std::span<const RowRequest> requests, std::span<std::uint8_t> out,
                          std::size_t token_stride, std::span<const std::uint32_t> token_indices);
    // Admit staged misses with token_index < kept_tokens into PayloadCache and discard rejected drafts.
    // Optional hot_prefix_cols > 0 marks committed columns < hot_prefix_cols (e.g. order-2 bigrams) as referenced.
    void commit_speculative(std::uint32_t kept_tokens, std::uint32_t hot_prefix_cols = 0U);
    // Multi-slot variant: admit staged misses with token_index < keep_token.size() && keep_token[token_index] != 0.
    void commit_speculative_mask(std::span<const std::uint8_t> keep_token, std::uint32_t hot_prefix_cols = 0U);
    // Discard all staged speculative misses without touching PayloadCache.
    void discard_speculative();
    // Asynchronous lookahead read via shared AsyncPrefetcher into caller-owned `out` (which must remain valid until
    // wait_prefetch_layer(key.layer), wait_prefetch_idle(), or cancel_prefetch(true) returns). Speculative keys use
    // read_speculative(..., token_stride, token_base). When async prefetch is disabled (ReaderOptions or
    // STRIX_ENGRAM_ASYNC_PREFETCH=0), executes synchronously inline and returns 0.
    std::uint64_t prefetch_async(PrefetchKey key, std::vector<RowRequest> requests, std::span<std::uint8_t> out,
                                 std::size_t token_stride = 1U, std::uint32_t token_base = 0U);
    // Non-blocking background cache-warm lookahead into PayloadCache (non-speculative only; no caller output buffer).
    // Returns request ticket (> 0) if queued, or std::nullopt when disabled, without PayloadCache, empty, or full.
    std::optional<std::uint64_t> try_prefetch_cache(PrefetchKey key, std::vector<RowRequest> requests);
    // Blocks until all async prefetches submitted for `layer` complete (or were cancelled); rethrows layer errors.
    AsyncPrefetcher::WaitStatus wait_prefetch_layer(std::uint32_t layer);
    [[nodiscard]] bool is_prefetch_layer_ready(std::uint32_t layer) const noexcept;
    // Blocks until all queued and in-flight async prefetches complete; rethrows the first unconsumed error.
    void wait_prefetch_idle();
    // Cancels unstarted queued prefetches (and waits for any in-flight prefetch when `wait_in_flight` is true).
    std::size_t cancel_prefetch(bool wait_in_flight = true) noexcept;
    // Cancels queued speculative prefetches while leaving non-speculative prefetches intact.
    std::size_t cancel_speculative_prefetch(bool wait_in_flight = true) noexcept;
    // RAII guard for rollback/unwind safety: cancels/drains async prefetches before caller buffers unwind.
    [[nodiscard]] AsyncPrefetcher::IdleGuard prefetch_idle_guard(bool cancel_pending = true) noexcept;
    [[nodiscard]] bool async_prefetch_active() const noexcept;
    [[nodiscard]] AsyncPrefetcherStats prefetch_stats() const noexcept;
    // Persistent hot-set snapshot (STRXEHS1): explicit load into PayloadCache and atomic save of hottest rows.
    SnapshotLoadResult load_snapshot(const std::filesystem::path& path,
                                     std::optional<std::uint64_t> max_bytes = std::nullopt);
    SnapshotSaveResult save_snapshot(const std::filesystem::path& path,
                                     std::optional<std::uint64_t> max_bytes = std::nullopt);
    [[nodiscard]] std::uint32_t row_bytes() const noexcept { return output_row_bytes_; }
    [[nodiscard]] std::uint32_t disk_row_bytes() const noexcept { return row_bytes_; }
    [[nodiscard]] bool cache_i8_bf16() const noexcept { return cache_i8_bf16_; }
    [[nodiscard]] std::size_t table_count() const noexcept { return tables_.size(); }
    [[nodiscard]] bool direct_io() const noexcept { return direct_; }
    [[nodiscard]] const AdaptiveDirectPolicy& adaptive_direct_policy() const noexcept { return adaptive_direct_; }
    [[nodiscard]] bool ring_io() const;  // effective backend, serialized with reads
    [[nodiscard]] std::size_t worker_threads() const;  // spawned fallback worker threads (0 while io_uring is active)
    [[nodiscard]] bool payload_cache() const noexcept;  // a payload cache with room (rows read once are served again)
    [[nodiscard]] ReaderStats stats() const;

private:
    struct OpenFile;
    struct RingState;
    struct PayloadCache;
    struct StagedMiss {
        std::uint64_t key = 0;
        std::uint32_t token_index = 0;
        std::uint32_t column_index = 0;
        std::size_t payload_offset = 0;
    };
    void init(const std::filesystem::path* default_file, const ReaderOptions& options);
    SnapshotGeometry snapshot_geometry() const;
    SnapshotLoadResult load_snapshot_unlocked(const std::filesystem::path& path, std::uint64_t max_bytes) noexcept;
    SnapshotSaveResult save_snapshot_unlocked(const std::filesystem::path& path, std::uint64_t max_bytes) noexcept;
    void read_impl(std::span<const RowRequest> requests, std::span<std::uint8_t> out,
                   bool speculative, std::size_t token_stride, std::uint32_t token_base,
                   std::span<const std::uint32_t> token_indices = {});
    void publish_stats_locked() noexcept;
    void write_decoded_row(const std::uint8_t* disk_src, std::uint8_t* out_dst) const;
    void ensure_workers();
    bool ensure_buffered_fds(std::span<const RowRequest> todo) noexcept;
    bool classify_buffered_batch(std::span<const RowRequest> todo, std::span<const std::uint64_t> unique_keys);
    void worker();
    void read_one(const RowRequest& request, std::uint8_t* out, std::uint8_t* page, bool force_buffered);
    std::uint64_t offset_of(const RowRequest& r) const { return tables_[r.table].file_offset + r.row * row_bytes_; }
    std::vector<std::unique_ptr<OpenFile>> files_;
    std::unique_ptr<RingState> ring_;
    std::vector<std::uint32_t> table_file_;
    bool direct_ = false;
    AdaptiveDirectPolicy adaptive_direct_{};
    bool cache_i8_bf16_ = false;
    bool engram_stats_enabled_ = false;
    bool cache_spec_rejected_ = false;
    RowScale disk_row_scale_ = RowScale::none;
    SnapshotOptions snapshot_opts_{};
    unsigned thread_count_ = 0;
    std::uint32_t row_bytes_ = 0;         // on-disk row bytes
    std::uint32_t output_row_bytes_ = 0;  // cached & output row bytes (== row_bytes_ unless cache_i8_bf16_)
    std::vector<Table> tables_;
    std::vector<std::thread> threads_;
    std::unique_ptr<PayloadCache> cache_;
    std::unique_ptr<AsyncPrefetcher> prefetcher_;
    std::vector<StagedMiss> staged_misses_;
    std::vector<std::uint8_t> staged_payload_;
    std::vector<std::uint64_t> adaptive_keys_;  // scratch sorted miss keys (serialized by read_mutex_)
    mutable std::mutex read_mutex_;  // serializes callers and statistics, including async reader clients
    mutable std::mutex stats_mutex_; // leaf lock for non-blocking stats() snapshots (never nests other locks)
    mutable std::mutex mutex_;
    std::condition_variable wake_, done_;
    std::span<const RowRequest> batch_;
    std::span<const std::size_t> destinations_;
    std::uint8_t* out_ = nullptr;
    bool batch_buffered_ = false;
    std::uint64_t generation_ = 0;
    std::atomic<std::size_t> next_{0};
    std::size_t finished_ = 0;
    unsigned active_ = 0;
    bool stop_ = false, failed_ = false;
    std::string error_;
    ReaderStats stats_;
    ReaderStats published_stats_;
    std::atomic<bool> ring_usable_{false};
    std::atomic<std::size_t> worker_thread_count_{0};
    std::atomic<std::uint64_t> page_reads_{0}, page_bytes_{0};
};

} // namespace strix::engram
