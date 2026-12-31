#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace strix::tinyasr {

// Queue/dispatch status for the TinyASR single GPU-owner batch scheduler.
enum class BatchStatus : std::uint8_t {
    Ok         = 0,
    Overloaded = 1,   // Bounded queue/audio backpressure limit exceeded -> HTTP 429
    Cancelled  = 2,   // client_gone() triggered or explicit cancel() called
    Stopped    = 3,   // Scheduler is shutting down
    Error      = 4,   // Executor returned failure
};

inline constexpr const char* batch_status_name(BatchStatus status) noexcept {
    switch (status) {
        case BatchStatus::Ok:         return "ok";
        case BatchStatus::Overloaded: return "overloaded";
        case BatchStatus::Cancelled:  return "cancelled";
        case BatchStatus::Stopped:    return "stopped";
        case BatchStatus::Error:      return "error";
    }
    return "unknown";
}

// Priority classes for TinyASR scheduling.
enum class JobPriority : std::uint8_t {
    Offline   = 0,   // Full-context / segmented file requests
    Streaming = 1,   // Live streaming audio chunks (prioritized ahead of offline)
};

// Dynamic configuration for BatchScheduler.
//
// There is NO rigid upper ceiling on `max_batch` or `max_concurrency`: callers may
// configure C=1, C=64, C=128, C=256+ (or 0 = unbounded), limited only by RAM and
// latency SLA. All limits can also be updated dynamically at runtime.
struct BatchSchedulerConfig {
    // Maximum number of jobs packed into a single batch (0 = unbounded).
    std::size_t max_batch = 64;

    // Optional maximum total concurrency hint (queued + in-flight; 0 = unbounded).
    std::size_t max_concurrency = 0;

    // Maximum allowed ratio of (max_len * batch_count) / sum(real_lens) within one bucket.
    // 1.15 keeps padding overhead <= ~15% (values < 1.0 are clamped to 1.0).
    double max_padded_ratio = 1.15;

    // Optional budget on total padded frames in a single batch (0 = unbounded).
    std::size_t max_padded_frames = 0;

    // Optional budget on total padded audio seconds in a single batch (0.0 = unbounded).
    double max_padded_seconds = 0.0;

    // Maximum batching coalesce wait when the GPU-owner worker is busy.
    // When the worker is IDLE, dispatch happens with ZERO wait so B=1 pays no delay.
    std::uint32_t max_wait_ms = 5;

    // Separate coalesce wait budget for live streaming chunks when busy.
    std::uint32_t streaming_max_wait_ms = 12;

    // Bounded queue backpressure limits (0 = unbounded). Exceeding either returns
    // BatchStatus::Overloaded (HTTP 429 Retry-After).
    std::size_t max_queued_jobs = 0;
    double      max_queued_seconds = 0.0;

    // If true, streaming chunks are always drained ahead of offline jobs.
    bool prioritize_streaming = true;

    // If true, offline jobs of equal priority are selected round-robin across request_id.
    bool fair_round_robin = true;
};

// Submission descriptor for a single encoder/transcription job.
struct BatchJobRequest {
    // Logical parent request id (used for fair round-robin across multi-segment files).
    std::uint64_t request_id = 0;

    // Sequence length in frames (used for length bucketing and padding metrics).
    std::size_t num_frames = 0;

    // Audio duration in seconds (used for backpressure budgets and RTF metrics).
    double duration_s = 0.0;

    // Priority class (Streaming chunks take precedence over Offline jobs).
    JobPriority priority = JobPriority::Offline;

    // Convenience flag; if true, treated as JobPriority::Streaming.
    bool is_streaming = false;

    // Optional opaque payload passed through to the batch executor callback.
    std::shared_ptr<void> payload;

    // Optional cooperative cancellation predicate checked while queued and before dispatch.
    std::function<bool()> client_gone;
};

// Outcome delivered via future when a job completes, is rejected, or is cancelled.
struct BatchJobResult {
    std::uint64_t job_id       = 0;
    std::uint64_t request_id   = 0;
    BatchStatus   status       = BatchStatus::Ok;
    std::size_t   batch_size   = 0;
    std::size_t   padded_len   = 0;
    std::size_t   real_len     = 0;
    double        queue_wait_ms = 0.0;
    double        exec_ms       = 0.0;
    std::string   error;
    std::shared_ptr<void> output;
};

// Returned immediately by submit().
struct SubmitHandle {
    std::uint64_t job_id = 0;
    BatchStatus   status = BatchStatus::Ok;
    std::future<BatchJobResult> future;

    bool accepted() const noexcept { return status == BatchStatus::Ok; }
};

// One dispatched length-bucketed batch delivered to the single GPU-owner worker.
struct DispatchedBatch {
    std::vector<BatchJobRequest> jobs;
    std::vector<std::uint64_t>   job_ids;
    std::vector<double>          queue_waits_ms;
    std::size_t                  max_len      = 0;
    std::size_t                  real_frames  = 0;
    std::size_t                  padded_frames = 0;
    double                       audio_seconds = 0.0;
    bool                         is_streaming  = false;
};

// Per-job outputs returned by a BatchExecutor. If empty on success, default Ok results are sent.
struct BatchExecutionResult {
    BatchStatus status = BatchStatus::Ok;
    std::string error;
    std::vector<std::shared_ptr<void>> outputs;
};

// Snapshot of scheduler observability metrics.
struct BatchSchedulerMetrics {
    std::uint64_t jobs_submitted       = 0;
    std::uint64_t jobs_completed       = 0;
    std::uint64_t jobs_cancelled       = 0;
    std::uint64_t jobs_rejected        = 0;
    std::uint64_t batches_dispatched   = 0;
    std::uint64_t total_batched_jobs   = 0;
    std::uint64_t total_real_frames    = 0;
    std::uint64_t total_padded_frames  = 0;
    double        avg_batch            = 0.0;
    double        padding_pct          = 0.0;
    double        queue_wait_ms        = 0.0;
    double        max_queue_wait_ms    = 0.0;
    double        avg_exec_ms          = 0.0;
    double        total_audio_seconds  = 0.0;
    double        total_exec_seconds   = 0.0;
    double        rtf                  = 0.0;
    std::size_t   current_queue_depth  = 0;
    double        current_queued_seconds = 0.0;
    std::size_t   in_flight_jobs       = 0;
};

// Single GPU-owner length-bucketed batch scheduler.
//
// Thread-safety: all public methods are safe to call concurrently from HTTP / caller
// threads. Exactly one background worker thread invokes the executor callback, owning
// the GPU device/stream without contention.
class BatchScheduler {
public:
    using BatchExecutor = std::function<BatchExecutionResult(const DispatchedBatch&)>;
    using Clock         = std::chrono::steady_clock;

    explicit BatchScheduler(BatchSchedulerConfig cfg = {}, BatchExecutor executor = {});
    ~BatchScheduler();

    BatchScheduler(const BatchScheduler&)            = delete;
    BatchScheduler& operator=(const BatchScheduler&) = delete;

    // Starts the single GPU-owner worker thread (no-op if already running).
    void start();

    // Stops the worker thread cleanly, resolving any remaining queued jobs as Stopped.
    void stop();

    bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }

    // Dynamically update scheduler limits/parameters at runtime (no fixed batch ceiling).
    void update_config(BatchSchedulerConfig cfg);
    BatchSchedulerConfig config() const;

    // Set the executor callback before start() (or while stopped).
    void set_executor(BatchExecutor executor);

    // Enqueues a job for execution. Never blocks on GPU work.
    // Returns BatchStatus::Overloaded immediately if backpressure limits are exceeded.
    SubmitHandle submit(BatchJobRequest req);

    // Explicitly marks a queued job as cancelled. Returns true if found in the queue.
    bool cancel(std::uint64_t job_id);

    // Returns a consistent point-in-time snapshot of scheduler metrics.
    BatchSchedulerMetrics metrics() const;

    // Resets accumulated counters (does not drop queued jobs).
    void reset_metrics();

    // Deterministic manual batch pop helper for unit tests when worker thread is stopped.
    // Returns std::nullopt if the queue is empty (after pruning cancelled jobs).
    std::optional<DispatchedBatch> pop_next_batch_for_test();

    // Manually resolves a batch popped via pop_next_batch_for_test() with fake exec timing.
    void complete_batch_for_test(const DispatchedBatch& batch,
                                 double exec_ms = 0.0,
                                 BatchStatus status = BatchStatus::Ok,
                                 std::string error = {});

private:
    struct PendingJob {
        std::uint64_t                job_id = 0;
        BatchJobRequest              req;
        Clock::time_point            enqueue_time;
        std::promise<BatchJobResult> promise;
        bool                         cancelled = false;
    };

    void worker_loop();

    // Must be called with mu_ held.
    void prune_cancelled_locked(std::vector<std::unique_ptr<PendingJob>>& cancelled_out);
    // Evaluates cooperative client_gone() predicates WITHOUT holding mu_ (S6).
    void prune_cancelled_unlocked(std::vector<std::unique_ptr<PendingJob>>& cancelled_out);
    std::size_t select_seed_index_locked(bool& seed_is_streaming);
    bool can_add_to_bucket_locked(std::size_t cur_count,
                                  std::size_t cur_max_len,
                                  std::size_t cur_real_frames,
                                  double      cur_audio_s,
                                  const PendingJob& candidate) const noexcept;
    std::vector<std::unique_ptr<PendingJob>> assemble_batch_locked();
    void finalize_batch(std::vector<std::unique_ptr<PendingJob>> entries,
                        const DispatchedBatch& batch,
                        double exec_ms,
                        const BatchExecutionResult& exec_res);
    static void resolve_cancelled(std::vector<std::unique_ptr<PendingJob>>& cancelled);
    static DispatchedBatch build_dispatched_batch(const std::vector<std::unique_ptr<PendingJob>>& entries,
                                                  Clock::time_point now);
    static double elapsed_ms(Clock::time_point from, Clock::time_point to) noexcept;
    static double normalized_duration(const BatchJobRequest& req) noexcept;

    mutable std::mutex      mu_;
    std::condition_variable cv_;
    BatchSchedulerConfig    cfg_;
    BatchExecutor           executor_;

    std::deque<std::unique_ptr<PendingJob>> queue_;
    double      queued_seconds_ = 0.0;
    std::size_t in_flight_jobs_ = 0;

    std::uint64_t next_job_id_ = 1;
    std::deque<std::uint64_t> offline_rr_order_;

    // Worker lifecycle state.
    std::atomic<bool> running_{false};
    bool              stop_requested_ = false;
    bool              worker_busy_    = false;
    std::thread       worker_;

    // Metrics protected by mu_.
    std::uint64_t jobs_submitted_      = 0;
    std::uint64_t jobs_completed_      = 0;
    std::uint64_t jobs_cancelled_      = 0;
    std::uint64_t jobs_rejected_       = 0;
    std::uint64_t batches_dispatched_  = 0;
    std::uint64_t total_batched_jobs_  = 0;
    std::uint64_t total_real_frames_   = 0;
    std::uint64_t total_padded_frames_ = 0;
    double        total_queue_wait_ms_ = 0.0;
    double        max_queue_wait_ms_   = 0.0;
    double        total_exec_ms_       = 0.0;
    double        total_audio_seconds_ = 0.0;
};

}  // namespace strix::tinyasr
