#include "strix/tinyasr/batch_scheduler.hpp"
#include "strix/tinyasr/backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_set>
#include <utility>

namespace strix::tinyasr {

namespace {

// Minimal portable IEEE-754 half -> float conversion for host CPU TZF INT4 fallback.
inline float f16_to_f32_host(std::uint16_t h) noexcept {
    const std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000U)) << 16;
    const std::uint32_t exp  = (h >> 10) & 0x1FU;
    const std::uint32_t mant = h & 0x03FFU;
    std::uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal half
            std::uint32_t m = mant;
            std::uint32_t e = 127U - 14U;
            while ((m & 0x0400U) == 0U) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFU;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31U) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + (127U - 15U)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float host_eval_activation(float x, ActivationKind act) noexcept {
    if (act == ActivationKind::SwooshR) {
        const float z = x - 1.0f;
        const float sp = (z > 20.0f) ? z : std::log1p(std::exp(z));
        return sp - 0.08f * x - 0.313261687f;
    }
    if (act == ActivationKind::SwooshL) {
        const float z = x - 4.0f;
        const float sp = (z > 20.0f) ? z : std::log1p(std::exp(z));
        return sp - 0.08f * x - 0.035f;
    }
    return x / (1.0f + std::exp(-x));
}

inline void cpu_buffer_deleter(void* ptr, void* /*ctx*/) {
    std::free(ptr);
}

inline BatchJobResult make_immediate_result(std::uint64_t job_id,
                                            std::uint64_t request_id,
                                            BatchStatus status,
                                            std::size_t real_len,
                                            std::string error = {}) {
    BatchJobResult r;
    r.job_id     = job_id;
    r.request_id = request_id;
    r.status     = status;
    r.real_len   = real_len;
    r.error      = std::move(error);
    return r;
}

inline std::future<BatchJobResult> make_ready_future(BatchJobResult r) {
    std::promise<BatchJobResult> p;
    auto f = p.get_future();
    p.set_value(std::move(r));
    return f;
}

}  // namespace

// =============================================================================
// BatchScheduler
// =============================================================================

BatchScheduler::BatchScheduler(BatchSchedulerConfig cfg, BatchExecutor executor)
    : cfg_(std::move(cfg)), executor_(std::move(executor)) {
    if (cfg_.max_padded_ratio < 1.0) {
        cfg_.max_padded_ratio = 1.0;
    }
}

BatchScheduler::~BatchScheduler() {
    stop();
}

void BatchScheduler::start() {
    std::lock_guard<std::mutex> lock(mu_);
    if (running_.load(std::memory_order_acquire)) {
        return;
    }
    stop_requested_ = false;
    worker_busy_    = false;
    running_.store(true, std::memory_order_release);
    worker_ = std::thread([this]() { worker_loop(); });
}

void BatchScheduler::stop() {
    std::thread to_join;
    {
        std::lock_guard<std::mutex> lock(mu_);
        stop_requested_ = true;
        if (worker_.joinable()) {
            to_join = std::move(worker_);
        }
    }
    cv_.notify_all();
    if (to_join.joinable()) {
        to_join.join();
    }

    // Drain any remaining queued jobs cleanly (handles both running and never-started schedulers: S3, S4).
    std::vector<std::unique_ptr<PendingJob>> leftover;
    {
        std::lock_guard<std::mutex> lock(mu_);
        running_.store(false, std::memory_order_release);
        while (!queue_.empty()) {
            leftover.push_back(std::move(queue_.front()));
            queue_.pop_front();
        }
        offline_rr_order_.clear();
        queued_seconds_ = 0.0;
    }
    for (auto& entry : leftover) {
        entry->promise.set_value(make_immediate_result(
            entry->job_id,
            entry->req.request_id,
            entry->cancelled ? BatchStatus::Cancelled : BatchStatus::Stopped,
            entry->req.num_frames,
            entry->cancelled ? "cancelled" : "scheduler stopped"));
    }
}

void BatchScheduler::update_config(BatchSchedulerConfig cfg) {
    if (cfg.max_padded_ratio < 1.0) {
        cfg.max_padded_ratio = 1.0;
    }
    {
        std::lock_guard<std::mutex> lock(mu_);
        cfg_ = std::move(cfg);
    }
    cv_.notify_all();
}

BatchSchedulerConfig BatchScheduler::config() const {
    std::lock_guard<std::mutex> lock(mu_);
    return cfg_;
}

void BatchScheduler::set_executor(BatchExecutor executor) {
    std::lock_guard<std::mutex> lock(mu_);
    executor_ = std::move(executor);
}

double BatchScheduler::elapsed_ms(Clock::time_point from, Clock::time_point to) noexcept {
    if (to <= from) return 0.0;
    return std::chrono::duration<double, std::milli>(to - from).count();
}

double BatchScheduler::normalized_duration(const BatchJobRequest& req) noexcept {
    if (req.duration_s > 0.0) return req.duration_s;
    return 0.0;
}

SubmitHandle BatchScheduler::submit(BatchJobRequest req) {
    if (req.is_streaming) {
        req.priority = JobPriority::Streaming;
    } else if (req.priority == JobPriority::Streaming) {
        req.is_streaming = true;
    }

    const double dur_s = normalized_duration(req);

    // Check caller cancellation immediately before acquiring lock if desired.
    if (req.client_gone && req.client_gone()) {
        std::lock_guard<std::mutex> lock(mu_);
        const std::uint64_t id = next_job_id_++;
        ++jobs_submitted_;
        ++jobs_cancelled_;
        SubmitHandle h;
        h.job_id = id;
        h.status = BatchStatus::Cancelled;
        h.future = make_ready_future(make_immediate_result(
            id, req.request_id, BatchStatus::Cancelled, req.num_frames, "client_gone"));
        return h;
    }

    std::unique_ptr<PendingJob> entry;
    std::uint64_t job_id = 0;
    std::future<BatchJobResult> fut;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (stop_requested_) {
            job_id = next_job_id_++;
            SubmitHandle h;
            h.job_id = job_id;
            h.status = BatchStatus::Stopped;
            h.future = make_ready_future(make_immediate_result(
                job_id, req.request_id, BatchStatus::Stopped, req.num_frames, "scheduler stopped"));
            return h;
        }

        // Backpressure check: bounded queue count.
        if (cfg_.max_queued_jobs > 0 && queue_.size() >= cfg_.max_queued_jobs) {
            job_id = next_job_id_++;
            ++jobs_submitted_;
            ++jobs_rejected_;
            SubmitHandle h;
            h.job_id = job_id;
            h.status = BatchStatus::Overloaded;
            h.future = make_ready_future(make_immediate_result(
                job_id, req.request_id, BatchStatus::Overloaded, req.num_frames,
                "queue full (max_queued_jobs exceeded)"));
            return h;
        }

        // Backpressure check: dynamic concurrency hint (queued + in_flight).
        if (cfg_.max_concurrency > 0 && (queue_.size() + in_flight_jobs_) >= cfg_.max_concurrency) {
            job_id = next_job_id_++;
            ++jobs_submitted_;
            ++jobs_rejected_;
            SubmitHandle h;
            h.job_id = job_id;
            h.status = BatchStatus::Overloaded;
            h.future = make_ready_future(make_immediate_result(
                job_id, req.request_id, BatchStatus::Overloaded, req.num_frames,
                "concurrency limit exceeded"));
            return h;
        }

        // Backpressure check: bounded queued audio seconds.
        if (cfg_.max_queued_seconds > 0.0 && (queued_seconds_ + dur_s) > cfg_.max_queued_seconds) {
            job_id = next_job_id_++;
            ++jobs_submitted_;
            ++jobs_rejected_;
            SubmitHandle h;
            h.job_id = job_id;
            h.status = BatchStatus::Overloaded;
            h.future = make_ready_future(make_immediate_result(
                job_id, req.request_id, BatchStatus::Overloaded, req.num_frames,
                "queue audio budget exceeded (max_queued_seconds)"));
            return h;
        }

        job_id = next_job_id_++;
        entry = std::make_unique<PendingJob>();
        entry->job_id       = job_id;
        entry->req          = std::move(req);
        entry->enqueue_time = Clock::now();
        fut = entry->promise.get_future();

        ++jobs_submitted_;
        queued_seconds_ += dur_s;
        queue_.push_back(std::move(entry));
    }

    // Wake worker immediately (zero wait when idle).
    cv_.notify_one();

    SubmitHandle h;
    h.job_id = job_id;
    h.status = BatchStatus::Ok;
    h.future = std::move(fut);
    return h;
}

bool BatchScheduler::cancel(std::uint64_t job_id) {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& item : queue_) {
        if (item->job_id == job_id && !item->cancelled) {
            item->cancelled = true;
            return true;
        }
    }
    return false;
}

void BatchScheduler::prune_cancelled_unlocked(std::vector<std::unique_ptr<PendingJob>>& cancelled_out) {
    struct Probe {
        std::uint64_t job_id;
        std::function<bool()> fn;
    };
    std::vector<Probe> probes;
    {
        std::lock_guard<std::mutex> lock(mu_);
        probes.reserve(queue_.size());
        for (const auto& item : queue_) {
            if (!item->cancelled && item->req.client_gone) {
                probes.push_back({item->job_id, item->req.client_gone});
            }
        }
    }

    std::unordered_set<std::uint64_t> gone_ids;
    for (const auto& p : probes) {
        bool is_gone = false;
        try {
            is_gone = p.fn && p.fn();
        } catch (...) {
            is_gone = true;
        }
        if (is_gone) {
            gone_ids.insert(p.job_id);
        }
    }

    std::lock_guard<std::mutex> lock(mu_);
    if (!gone_ids.empty()) {
        for (auto& item : queue_) {
            if (gone_ids.count(item->job_id) != 0U) {
                item->cancelled = true;
            }
        }
    }
    prune_cancelled_locked(cancelled_out);
}

void BatchScheduler::prune_cancelled_locked(std::vector<std::unique_ptr<PendingJob>>& cancelled_out) {
    if (queue_.empty()) return;
    std::deque<std::unique_ptr<PendingJob>> kept;
    double new_queued_s = 0.0;
    while (!queue_.empty()) {
        auto item = std::move(queue_.front());
        queue_.pop_front();
        if (item->cancelled) {
            ++jobs_cancelled_;
            cancelled_out.push_back(std::move(item));
        } else {
            new_queued_s += normalized_duration(item->req);
            kept.push_back(std::move(item));
        }
    }
    queue_ = std::move(kept);
    queued_seconds_ = new_queued_s;
}

void BatchScheduler::resolve_cancelled(std::vector<std::unique_ptr<PendingJob>>& cancelled) {
    for (auto& item : cancelled) {
        item->promise.set_value(make_immediate_result(
            item->job_id, item->req.request_id, BatchStatus::Cancelled,
            item->req.num_frames, "cancelled"));
    }
}

std::size_t BatchScheduler::select_seed_index_locked(bool& seed_is_streaming) {
    const std::size_t n = queue_.size();
    seed_is_streaming = false;

    // 1. Live streaming chunks take priority over offline jobs.
    if (cfg_.prioritize_streaming) {
        for (std::size_t i = 0; i < n; ++i) {
            if (queue_[i]->req.priority == JobPriority::Streaming) {
                seed_is_streaming = true;
                return i;
            }
        }
    }

    // 2. True rotating round-robin across request_id for offline jobs (S2).
    if (cfg_.fair_round_robin && n > 1) {
        std::unordered_set<std::uint64_t> active_offline;
        for (const auto& item : queue_) {
            if (item->req.priority != JobPriority::Streaming) {
                active_offline.insert(item->req.request_id);
            }
        }
        // Keep only currently queued offline request_ids in the ring.
        std::deque<std::uint64_t> next_ring;
        std::unordered_set<std::uint64_t> seen;
        for (std::uint64_t rid : offline_rr_order_) {
            if (active_offline.count(rid) != 0U && seen.insert(rid).second) {
                next_ring.push_back(rid);
            }
        }
        // Append newly arrived offline request_ids in queue order.
        for (const auto& item : queue_) {
            if (item->req.priority != JobPriority::Streaming) {
                const std::uint64_t rid = item->req.request_id;
                if (seen.insert(rid).second) {
                    next_ring.push_back(rid);
                }
            }
        }
        offline_rr_order_ = std::move(next_ring);
        if (!offline_rr_order_.empty()) {
            const std::uint64_t target_rid = offline_rr_order_.front();
            for (std::size_t i = 0; i < n; ++i) {
                if (queue_[i]->req.priority != JobPriority::Streaming &&
                    queue_[i]->req.request_id == target_rid) {
                    return i;
                }
            }
        }
    }

    // 3. Fallback: oldest job in queue.
    seed_is_streaming = (queue_[0]->req.priority == JobPriority::Streaming);
    return 0;
}

bool BatchScheduler::can_add_to_bucket_locked(std::size_t cur_count,
                                              std::size_t cur_max_len,
                                              std::size_t cur_real_frames,
                                              double      cur_audio_s,
                                              const PendingJob& candidate) const noexcept {
    if (cfg_.max_batch > 0 && cur_count >= cfg_.max_batch) {
        return false;
    }

    const std::size_t new_count = cur_count + 1;
    const std::size_t cand_len  = candidate.req.num_frames;
    const std::size_t new_max   = std::max(cur_max_len, cand_len);
    const std::size_t new_real  = cur_real_frames + cand_len;

    if (cfg_.max_padded_frames > 0 && (new_max * new_count) > cfg_.max_padded_frames) {
        return false;
    }

    if (cfg_.max_padded_seconds > 0.0) {
        const double cand_s = normalized_duration(candidate.req);
        // Scale padded seconds proportionally when lengths are present.
        if (cand_s > 0.0 && (cur_audio_s + cand_s) > cfg_.max_padded_seconds) {
            return false;
        }
    }

    // Length-bucketing padding ratio check:
    //   padded_total / real_total <= max_padded_ratio
    if (new_real > 0 && new_max > 0) {
        const double padded_total = static_cast<double>(new_max) * static_cast<double>(new_count);
        const double limit        = cfg_.max_padded_ratio * static_cast<double>(new_real);
        if (padded_total > limit + 1e-9) {
            return false;
        }
    }

    return true;
}

std::vector<std::unique_ptr<BatchScheduler::PendingJob>> BatchScheduler::assemble_batch_locked() {
    std::vector<std::unique_ptr<PendingJob>> batch;
    if (queue_.empty()) return batch;

    bool seed_is_streaming = false;
    const std::size_t seed_idx = select_seed_index_locked(seed_is_streaming);

    auto seed = std::move(queue_[seed_idx]);
    queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(seed_idx));

    std::size_t cur_max_len     = seed->req.num_frames;
    std::size_t cur_real_frames = seed->req.num_frames;
    double      cur_audio_s     = normalized_duration(seed->req);
    queued_seconds_ = std::max(0.0, queued_seconds_ - cur_audio_s);

    if (!seed_is_streaming && cfg_.fair_round_robin) {
        const std::uint64_t rid = seed->req.request_id;
        auto it = std::find(offline_rr_order_.begin(), offline_rr_order_.end(), rid);
        if (it != offline_rr_order_.end()) {
            offline_rr_order_.erase(it);
        }
        offline_rr_order_.push_back(rid);
    }

    batch.push_back(std::move(seed));

    // Greedy length-bucket fill within the same priority class (streaming stays with streaming).
    if (cfg_.max_batch == 0 || batch.size() < cfg_.max_batch) {
        std::deque<std::unique_ptr<PendingJob>> remaining;
        while (!queue_.empty()) {
            auto cand = std::move(queue_.front());
            queue_.pop_front();

            const bool cand_streaming = (cand->req.priority == JobPriority::Streaming);
            const bool priority_match = (!cfg_.prioritize_streaming) || (cand_streaming == seed_is_streaming);

            if (priority_match &&
                can_add_to_bucket_locked(batch.size(), cur_max_len, cur_real_frames, cur_audio_s, *cand)) {
                cur_max_len     = std::max(cur_max_len, cand->req.num_frames);
                cur_real_frames += cand->req.num_frames;
                const double cand_s = normalized_duration(cand->req);
                cur_audio_s     += cand_s;
                queued_seconds_ = std::max(0.0, queued_seconds_ - cand_s);
                batch.push_back(std::move(cand));
            } else {
                remaining.push_back(std::move(cand));
            }
        }
        queue_ = std::move(remaining);
    }

    return batch;
}

DispatchedBatch BatchScheduler::build_dispatched_batch(
    const std::vector<std::unique_ptr<PendingJob>>& entries,
    Clock::time_point now) {
    DispatchedBatch out;
    out.jobs.reserve(entries.size());
    out.job_ids.reserve(entries.size());
    out.queue_waits_ms.reserve(entries.size());

    std::size_t max_len = 0;
    std::size_t real_frames = 0;
    double audio_s = 0.0;
    bool all_streaming = !entries.empty();

    for (const auto& entry : entries) {
        out.jobs.push_back(entry->req);
        out.job_ids.push_back(entry->job_id);
        out.queue_waits_ms.push_back(elapsed_ms(entry->enqueue_time, now));
        max_len     = std::max(max_len, entry->req.num_frames);
        real_frames += entry->req.num_frames;
        audio_s     += normalized_duration(entry->req);
        if (entry->req.priority != JobPriority::Streaming) {
            all_streaming = false;
        }
    }

    out.max_len       = max_len;
    out.real_frames   = real_frames;
    out.padded_frames = max_len * entries.size();
    out.audio_seconds = audio_s;
    out.is_streaming  = all_streaming;
    return out;
}

void BatchScheduler::finalize_batch(std::vector<std::unique_ptr<PendingJob>> entries,
                                    const DispatchedBatch& batch,
                                    double exec_ms,
                                    const BatchExecutionResult& exec_res) {
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (in_flight_jobs_ >= entries.size()) {
            in_flight_jobs_ -= entries.size();
        } else {
            in_flight_jobs_ = 0;
        }
        ++batches_dispatched_;
        total_batched_jobs_  += entries.size();
        total_real_frames_   += batch.real_frames;
        total_padded_frames_ += batch.padded_frames;
        total_exec_ms_       += exec_ms;
        total_audio_seconds_ += batch.audio_seconds;
        for (double w : batch.queue_waits_ms) {
            total_queue_wait_ms_ += w;
            if (w > max_queue_wait_ms_) {
                max_queue_wait_ms_ = w;
            }
        }
        if (exec_res.status == BatchStatus::Ok) {
            jobs_completed_ += entries.size();
        }
    }

    for (std::size_t i = 0; i < entries.size(); ++i) {
        BatchJobResult r;
        r.job_id        = entries[i]->job_id;
        r.request_id    = entries[i]->req.request_id;
        r.status        = exec_res.status;
        r.batch_size    = entries.size();
        r.padded_len    = batch.max_len;
        r.real_len      = entries[i]->req.num_frames;
        r.queue_wait_ms = (i < batch.queue_waits_ms.size()) ? batch.queue_waits_ms[i] : 0.0;
        r.exec_ms       = exec_ms;
        r.error         = exec_res.error;
        if (i < exec_res.outputs.size()) {
            r.output = exec_res.outputs[i];
        }
        entries[i]->promise.set_value(std::move(r));
    }
}

void BatchScheduler::worker_loop() {
    while (true) {
        std::vector<std::unique_ptr<PendingJob>> cancelled;
        std::vector<std::unique_ptr<PendingJob>> entries;
        BatchExecutor exec_copy;
        Clock::time_point dispatch_time;

        {
            std::unique_lock<std::mutex> lock(mu_);
            while (queue_.empty() && !stop_requested_) {
                worker_busy_ = false;
                cv_.wait(lock);
            }
            if (stop_requested_) {
                worker_busy_ = false;
                break;
            }

            // Coalesce wait ONLY when the worker is already busy (back-to-back batches)
            // and the queue is not yet full. When idle (B=1 lone request), dispatch with
            // ZERO wait!
            if (worker_busy_ && !stop_requested_ && !queue_.empty()) {
                bool has_streaming = false;
                Clock::time_point oldest = queue_.front()->enqueue_time;
                for (const auto& item : queue_) {
                    if (item->req.priority == JobPriority::Streaming) {
                        has_streaming = true;
                    }
                    if (item->enqueue_time < oldest) {
                        oldest = item->enqueue_time;
                    }
                }
                const std::uint32_t wait_ms = has_streaming
                    ? cfg_.streaming_max_wait_ms
                    : cfg_.max_wait_ms;
                const bool batch_full = (cfg_.max_batch > 0 && queue_.size() >= cfg_.max_batch);
                if (!batch_full && wait_ms > 0) {
                    const auto deadline = oldest + std::chrono::milliseconds(wait_ms);
                    while (!stop_requested_ &&
                           (cfg_.max_batch == 0 || queue_.size() < cfg_.max_batch) &&
                           Clock::now() < deadline) {
                        cv_.wait_until(lock, deadline);
                    }
                }
            }

            if (stop_requested_) {
                worker_busy_ = false;
                break;
            }
        }

        // S6: evaluate client_gone() predicates outside mu_.
        prune_cancelled_unlocked(cancelled);

        {
            std::unique_lock<std::mutex> lock(mu_);
            if (stop_requested_) {
                worker_busy_ = false;
                break;
            }
            if (queue_.empty()) {
                worker_busy_ = false;
                lock.unlock();
                resolve_cancelled(cancelled);
                continue;
            }

            entries = assemble_batch_locked();
            in_flight_jobs_ += entries.size();
            worker_busy_    = true;
            exec_copy       = executor_;
            dispatch_time   = Clock::now();
        }

        resolve_cancelled(cancelled);

        DispatchedBatch batch = build_dispatched_batch(entries, dispatch_time);
        const auto t0 = Clock::now();
        BatchExecutionResult exec_res;
        if (exec_copy) {
            try {
                exec_res = exec_copy(batch);
            } catch (const std::exception& e) {
                // S1: catch executor exceptions instead of calling std::terminate.
                exec_res.status = BatchStatus::Error;
                exec_res.error  = std::string("executor exception: ") + e.what();
                exec_res.outputs.clear();
            } catch (...) {
                exec_res.status = BatchStatus::Error;
                exec_res.error  = "unknown executor exception";
                exec_res.outputs.clear();
            }
        } else {
            exec_res.status = BatchStatus::Ok;
        }
        // S5: executor returning non-empty outputs with wrong count -> Error.
        if (exec_res.status == BatchStatus::Ok &&
            !exec_res.outputs.empty() &&
            exec_res.outputs.size() != entries.size()) {
            exec_res.status = BatchStatus::Error;
            exec_res.error  = "executor output count mismatch: got " +
                              std::to_string(exec_res.outputs.size()) +
                              ", expected " + std::to_string(entries.size());
            exec_res.outputs.clear();
        }
        const auto t1 = Clock::now();
        const double exec_ms = elapsed_ms(t0, t1);

        finalize_batch(std::move(entries), batch, exec_ms, exec_res);
    }
}

BatchSchedulerMetrics BatchScheduler::metrics() const {
    std::lock_guard<std::mutex> lock(mu_);
    BatchSchedulerMetrics m;
    m.jobs_submitted         = jobs_submitted_;
    m.jobs_completed         = jobs_completed_;
    m.jobs_cancelled         = jobs_cancelled_;
    m.jobs_rejected          = jobs_rejected_;
    m.batches_dispatched     = batches_dispatched_;
    m.total_batched_jobs     = total_batched_jobs_;
    m.total_real_frames      = total_real_frames_;
    m.total_padded_frames    = total_padded_frames_;
    m.total_audio_seconds    = total_audio_seconds_;
    m.total_exec_seconds     = total_exec_ms_ * 1e-3;
    m.max_queue_wait_ms      = max_queue_wait_ms_;
    m.current_queue_depth    = queue_.size();
    m.current_queued_seconds = queued_seconds_;
    m.in_flight_jobs         = in_flight_jobs_;

    if (batches_dispatched_ > 0) {
        m.avg_batch   = static_cast<double>(total_batched_jobs_) / static_cast<double>(batches_dispatched_);
        m.avg_exec_ms = total_exec_ms_ / static_cast<double>(batches_dispatched_);
    }
    if (total_batched_jobs_ > 0) {
        m.queue_wait_ms = total_queue_wait_ms_ / static_cast<double>(total_batched_jobs_);
    }
    if (total_padded_frames_ > 0) {
        const std::uint64_t pad = (total_padded_frames_ >= total_real_frames_)
            ? (total_padded_frames_ - total_real_frames_)
            : 0;
        m.padding_pct = 100.0 * static_cast<double>(pad) / static_cast<double>(total_padded_frames_);
    }
    if (total_audio_seconds_ > 0.0) {
        m.rtf = m.total_exec_seconds / total_audio_seconds_;
    }
    return m;
}

void BatchScheduler::reset_metrics() {
    std::lock_guard<std::mutex> lock(mu_);
    jobs_submitted_      = 0;
    jobs_completed_      = 0;
    jobs_cancelled_      = 0;
    jobs_rejected_       = 0;
    batches_dispatched_  = 0;
    total_batched_jobs_  = 0;
    total_real_frames_   = 0;
    total_padded_frames_ = 0;
    total_queue_wait_ms_ = 0.0;
    max_queue_wait_ms_   = 0.0;
    total_exec_ms_       = 0.0;
    total_audio_seconds_ = 0.0;
}

std::optional<DispatchedBatch> BatchScheduler::pop_next_batch_for_test() {
    std::vector<std::unique_ptr<PendingJob>> cancelled;
    std::vector<std::unique_ptr<PendingJob>> entries;
    Clock::time_point now;

    // S6: evaluate client_gone() predicates outside mu_.
    prune_cancelled_unlocked(cancelled);

    {
        std::unique_lock<std::mutex> lock(mu_);
        if (queue_.empty()) {
            lock.unlock();
            resolve_cancelled(cancelled);
            return std::nullopt;
        }
        entries = assemble_batch_locked();
        now = Clock::now();
    }

    resolve_cancelled(cancelled);
    DispatchedBatch b = build_dispatched_batch(entries, now);

    // Resolve promises immediately inside test helper with batch metadata.
    for (std::size_t i = 0; i < entries.size(); ++i) {
        BatchJobResult r;
        r.job_id        = entries[i]->job_id;
        r.request_id    = entries[i]->req.request_id;
        r.status        = BatchStatus::Ok;
        r.batch_size    = entries.size();
        r.padded_len    = b.max_len;
        r.real_len      = entries[i]->req.num_frames;
        r.queue_wait_ms = b.queue_waits_ms[i];
        entries[i]->promise.set_value(std::move(r));
    }
    return b;
}

void BatchScheduler::complete_batch_for_test(const DispatchedBatch& batch,
                                             double exec_ms,
                                             BatchStatus status,
                                             std::string error) {
    (void)error;
    std::lock_guard<std::mutex> lock(mu_);
    ++batches_dispatched_;
    total_batched_jobs_  += batch.jobs.size();
    total_real_frames_   += batch.real_frames;
    total_padded_frames_ += batch.padded_frames;
    total_exec_ms_       += exec_ms;
    total_audio_seconds_ += batch.audio_seconds;
    for (double w : batch.queue_waits_ms) {
        total_queue_wait_ms_ += w;
        if (w > max_queue_wait_ms_) max_queue_wait_ms_ = w;
    }
    if (status == BatchStatus::Ok) {
        jobs_completed_ += batch.jobs.size();
    }
}

// =============================================================================
// Minimal clean CPU fallback TinyAsrBackend (P1 #15)
// =============================================================================

namespace {

class TinyAsrCpuBackend final : public TinyAsrBackend {
public:
    BackendKind kind() const noexcept override { return BackendKind::Cpu; }
    const char* name() const noexcept override { return "tinyasr-cpu"; }
    const char* arch() const noexcept override { return "host-cpp20"; }

    Status allocate(std::size_t bytes, DeviceBuffer& out) override {
        out.reset();
        if (bytes == 0) return Status::success();
        void* ptr = std::malloc(bytes);
        if (!ptr) return Status::error("TinyAsrCpuBackend::allocate: out of memory");
        out = DeviceBuffer(ptr, bytes, BackendKind::Cpu, &cpu_buffer_deleter, nullptr);
        return Status::success();
    }

    Status upload(const void* host_src, DeviceBuffer& dst,
                  std::size_t bytes, std::size_t dst_offset) override {
        if (!host_src || !dst.valid()) return Status::error("TinyAsrCpuBackend::upload: null buffer");
        if (dst_offset + bytes > dst.bytes) return Status::error("TinyAsrCpuBackend::upload: overflow");
        std::memcpy(static_cast<std::uint8_t*>(dst.data) + dst_offset, host_src, bytes);
        return Status::success();
    }

    Status download(const DeviceBuffer& src, void* host_dst,
                    std::size_t bytes, std::size_t src_offset) override {
        if (!src.valid() || !host_dst) return Status::error("TinyAsrCpuBackend::download: null buffer");
        if (src_offset + bytes > src.bytes) return Status::error("TinyAsrCpuBackend::download: overflow");
        std::memcpy(host_dst, static_cast<const std::uint8_t*>(src.data) + src_offset, bytes);
        return Status::success();
    }

    Status synchronize(void* /*stream*/) override {
        return Status::success();
    }

    Status linear_fp32(const DeviceBuffer& x,
                       const DeviceBuffer& w,
                       const DeviceBuffer* bias,
                       DeviceBuffer&       y,
                       std::uint32_t       M,
                       std::uint32_t       N,
                       std::uint32_t       K,
                       const LaunchConfig& /*cfg*/) override {
        if (!x.valid() || !w.valid() || !y.valid()) {
            return Status::error("TinyAsrCpuBackend::linear_fp32: invalid buffer");
        }
        const float* xp = x.as<float>();
        const float* wp = w.as<float>();
        const float* bp = bias ? bias->as<float>() : nullptr;
        float* yp = y.as<float>();
        for (std::uint32_t m = 0; m < M; ++m) {
            const float* x_row = xp + static_cast<std::size_t>(m) * K;
            float* y_row = yp + static_cast<std::size_t>(m) * N;
            for (std::uint32_t n = 0; n < N; ++n) {
                const float* w_row = wp + static_cast<std::size_t>(n) * K;
                float acc = bp ? bp[n] : 0.0f;
                for (std::uint32_t k = 0; k < K; ++k) {
                    acc += x_row[k] * w_row[k];
                }
                y_row[n] = acc;
            }
        }
        return Status::success();
    }

    Status linear_int4(const DeviceBuffer& x,
                       const DeviceBuffer& w_packed,
                       const DeviceBuffer& scales,
                       const DeviceBuffer* zeros,
                       const DeviceBuffer* bias,
                       DeviceBuffer&       y,
                       std::uint32_t       M,
                       std::uint32_t       N,
                       std::uint32_t       K,
                       std::uint32_t       group_size,
                       const LaunchConfig& cfg) override {
        if (!x.valid() || !w_packed.valid() || !scales.valid() || !y.valid() || group_size == 0) {
            return Status::error("TinyAsrCpuBackend::linear_int4: invalid argument");
        }
        const float* xp = x.as<float>();
        const std::uint8_t* wp = w_packed.as<std::uint8_t>();
        const float* sp_f32 = cfg.fp16_scales ? nullptr : scales.as<float>();
        const std::uint16_t* sp_f16 = cfg.fp16_scales ? scales.as<std::uint16_t>() : nullptr;
        const float* zp = zeros ? zeros->as<float>() : nullptr;
        const float* bp = bias ? bias->as<float>() : nullptr;
        float* yp = y.as<float>();

        const std::uint32_t num_groups  = (K + group_size - 1U) / group_size;
        const std::uint32_t padded_k    = num_groups * group_size;
        const std::uint32_t packed_cols = padded_k >> 1;

        for (std::uint32_t m = 0; m < M; ++m) {
            const float* x_row = xp + static_cast<std::size_t>(m) * K;
            float* y_row = yp + static_cast<std::size_t>(m) * N;
            for (std::uint32_t n = 0; n < N; ++n) {
                const std::uint8_t* w_row = wp + static_cast<std::size_t>(n) * packed_cols;
                const std::size_t s_off = static_cast<std::size_t>(n) * num_groups;
                float acc = bp ? bp[n] : 0.0f;
                for (std::uint32_t k = 0; k < K; ++k) {
                    const std::uint8_t byte = w_row[k >> 1];
                    const std::uint8_t q = (k & 1U) ? (byte >> 4) : (byte & 0x0FU);
                    const std::size_t g_idx = s_off + (k / group_size);
                    const float sc = sp_f16 ? f16_to_f32_host(sp_f16[g_idx]) : sp_f32[g_idx];
                    const float z = zp ? zp[g_idx] : 8.0f;
                    acc += x_row[k] * ((static_cast<float>(q) - z) * sc);
                }
                y_row[n] = acc;
            }
        }
        return Status::success();
    }

    Status bias_norm(const DeviceBuffer& x,
                     const DeviceBuffer& bias,
                     float               log_scale,
                     DeviceBuffer&       y,
                     std::uint32_t       T,
                     std::uint32_t       C,
                     float               eps,
                     const LaunchConfig& /*cfg*/) override {
        if (!x.valid() || !bias.valid() || !y.valid()) {
            return Status::error("TinyAsrCpuBackend::bias_norm: invalid buffer");
        }
        const float* xp = x.as<float>();
        const float* bp = bias.as<float>();
        float* yp = y.as<float>();
        const float gain = std::exp(log_scale);
        for (std::uint32_t t = 0; t < T; ++t) {
            const float* xr = xp + static_cast<std::size_t>(t) * C;
            float* yr = yp + static_cast<std::size_t>(t) * C;
            float sq = 0.0f;
            for (std::uint32_t c = 0; c < C; ++c) {
                const float d = xr[c] - bp[c];
                sq += d * d;
            }
            const float factor = gain / std::sqrt(sq / static_cast<float>(C) + eps);
            for (std::uint32_t c = 0; c < C; ++c) {
                yr[c] = xr[c] * factor;
            }
        }
        return Status::success();
    }

    Status dwconv1d_silu(const DeviceBuffer& x,
                         const DeviceBuffer& weight,
                         const DeviceBuffer* bias,
                         DeviceBuffer&       y,
                         std::uint32_t       T,
                         std::uint32_t       C,
                         std::uint32_t       kernel_size,
                         bool                causal,
                         const LaunchConfig& /*cfg*/) override {
        return dwconv1d_causal_chunkwise(
            x, weight, nullptr, nullptr, bias, nullptr, y,
            1U, T, C, kernel_size, 0U, causal ? ActivationKind::Silu : ActivationKind::SwooshR, {});
    }

    Status dwconv1d_causal_chunkwise(const DeviceBuffer& x,
                                     const DeviceBuffer& causal_weight,
                                     const DeviceBuffer* chunkwise_weight,
                                     const DeviceBuffer* chunkwise_scale,
                                     const DeviceBuffer* bias,
                                     const DeviceBuffer* valid_lens,
                                     DeviceBuffer&       y,
                                     std::uint32_t       B,
                                     std::uint32_t       T,
                                     std::uint32_t       C,
                                     std::uint32_t       k_causal,
                                     std::uint32_t       k_chunk,
                                     ActivationKind      act,
                                     const LaunchConfig& cfg) override {
        return dwconv1d_causal_chunkwise_with_bias(
            x, causal_weight, chunkwise_weight, chunkwise_scale, bias, nullptr, valid_lens,
            y, B, T, C, k_causal, k_chunk, act, cfg);
    }

    Status dwconv1d_causal_chunkwise_with_bias(const DeviceBuffer& x,
                                               const DeviceBuffer& causal_weight,
                                               const DeviceBuffer* chunkwise_weight,
                                               const DeviceBuffer* chunkwise_scale,
                                               const DeviceBuffer* causal_bias,
                                               const DeviceBuffer* chunk_bias,
                                               const DeviceBuffer* valid_lens,
                                               DeviceBuffer&       y,
                                               std::uint32_t       B,
                                               std::uint32_t       T,
                                               std::uint32_t       C,
                                               std::uint32_t       k_causal,
                                               std::uint32_t       k_chunk,
                                               ActivationKind      act,
                                               const LaunchConfig& /*cfg*/) override {
        if (!x.valid() || !causal_weight.valid() || !y.valid()) {
            return Status::error("TinyAsrCpuBackend::dwconv1d_causal_chunkwise: invalid buffer");
        }
        const float* xp  = x.as<float>();
        const float* cw  = causal_weight.as<float>();
        const float* kw  = (chunkwise_weight && chunkwise_weight->valid()) ? chunkwise_weight->as<float>() : nullptr;
        const float* ks  = (chunkwise_scale && chunkwise_scale->valid()) ? chunkwise_scale->as<float>() : nullptr;
        const float* bp  = (causal_bias && causal_bias->valid()) ? causal_bias->as<float>() : nullptr;
        const float* cbp = (chunk_bias && chunk_bias->valid()) ? chunk_bias->as<float>() : nullptr;
        const auto*  vl  = (valid_lens && valid_lens->valid()) ? valid_lens->as<std::uint32_t>() : nullptr;
        float* yp = y.as<float>();

        const std::int32_t pad_causal = static_cast<std::int32_t>(k_causal > 0 ? k_causal - 1U : 0U);
        const std::int32_t pad_chunk  = static_cast<std::int32_t>(k_chunk / 2U);

        for (std::uint32_t b = 0; b < B; ++b) {
            const std::uint32_t L = vl ? std::min(vl[b], T) : T;
            const std::size_t b_off = static_cast<std::size_t>(b) * T * C;
            for (std::uint32_t t = 0; t < T; ++t) {
                for (std::uint32_t c = 0; c < C; ++c) {
                    if (t >= L) {
                        yp[b_off + static_cast<std::size_t>(t) * C + c] = 0.0f;
                        continue;
                    }
                    float acc = bp ? bp[c] : 0.0f;
                    // Causal depthwise conv
                    for (std::uint32_t k = 0; k < k_causal; ++k) {
                        const std::int32_t st = static_cast<std::int32_t>(t) - pad_causal + static_cast<std::int32_t>(k);
                        if (st >= 0 && static_cast<std::uint32_t>(st) < L) {
                            acc += xp[b_off + static_cast<std::size_t>(st) * C + c] * cw[static_cast<std::size_t>(c) * k_causal + k];
                        }
                    }
                    // Chunkwise depthwise conv + edge scales matching scaling.py:642-702:
                    //   (chunk_conv + chunk_bias) * (1 + left[t] + right[k_chunk - (L - t)]) + causal_acc
                    if (kw && k_chunk > 0) {
                        float c_acc = cbp ? cbp[c] : 0.0f;
                        const std::size_t w_off = static_cast<std::size_t>(c) * k_chunk;
                        const std::size_t r_off = static_cast<std::size_t>(C) * k_chunk;
                        for (std::uint32_t k = 0; k < k_chunk; ++k) {
                            const std::int32_t st = static_cast<std::int32_t>(t) - pad_chunk + static_cast<std::int32_t>(k);
                            if (st >= 0 && static_cast<std::uint32_t>(st) < L) {
                                c_acc += xp[b_off + static_cast<std::size_t>(st) * C + c] * kw[w_off + k];
                            }
                        }
                        float edge = 1.0f;
                        if (ks) {
                            if (t < k_chunk) {
                                edge += ks[w_off + t];
                            }
                            if ((L - t) <= k_chunk) {
                                edge += ks[r_off + w_off + (k_chunk - (L - t))];
                            }
                        }
                        acc += c_acc * edge;
                    }
                    yp[b_off + static_cast<std::size_t>(t) * C + c] = host_eval_activation(acc, act);
                }
            }
        }
        return Status::success();
    }

    Status activation(const DeviceBuffer& x,
                      DeviceBuffer&       y,
                      std::size_t         n,
                      ActivationKind      act,
                      const LaunchConfig& /*cfg*/) override {
        if (!x.valid() || !y.valid()) return Status::error("TinyAsrCpuBackend::activation: invalid buffer");
        const float* xp = x.as<float>();
        float* yp = y.as<float>();
        for (std::size_t i = 0; i < n; ++i) {
            yp[i] = host_eval_activation(xp[i], act);
        }
        return Status::success();
    }

    Status attn_weights(const DeviceBuffer& q,
                        const DeviceBuffer& k,
                        const DeviceBuffer* pos_bias,
                        const DeviceBuffer* valid_lens,
                        DeviceBuffer&       attn_w,
                        std::uint32_t       B,
                        std::uint32_t       H,
                        std::uint32_t       T,
                        std::uint32_t       S,
                        std::uint32_t       qk_dim,
                        float               scale,
                        bool                pos_bias_batched,
                        const LaunchConfig& /*cfg*/) override {
        if (!q.valid() || !k.valid() || !attn_w.valid()) {
            return Status::error("TinyAsrCpuBackend::attn_weights: invalid buffer");
        }
        const float* qp = q.as<float>();
        const float* kp = k.as<float>();
        const float* pp = (pos_bias && pos_bias->valid()) ? pos_bias->as<float>() : nullptr;
        const auto*  vl = (valid_lens && valid_lens->valid()) ? valid_lens->as<std::uint32_t>() : nullptr;
        float* ap = attn_w.as<float>();

        const std::uint32_t stride = H * qk_dim;
        for (std::uint32_t b = 0; b < B; ++b) {
            const std::uint32_t L = vl ? std::min(vl[b], S) : S;
            for (std::uint32_t h = 0; h < H; ++h) {
                const std::uint32_t h_off = h * qk_dim;
                for (std::uint32_t t = 0; t < T; ++t) {
                    const float* q_ptr = qp + (static_cast<std::size_t>(b) * T + t) * stride + h_off;
                    float* a_row = ap + (((static_cast<std::size_t>(b) * H + h) * T) + t) * S;
                    const float* p_row = pp
                        ? (pp + ((((pos_bias_batched ? static_cast<std::size_t>(b) * H : 0ULL) + h) * T) + t) * S)
                        : nullptr;
                    float max_s = -std::numeric_limits<float>::infinity();
                    for (std::uint32_t s = 0; s < S; ++s) {
                        float score = -1000.0f;
                        if (s < L) {
                            const float* k_ptr = kp + (static_cast<std::size_t>(b) * S + s) * stride + h_off;
                            float dot = 0.0f;
                            for (std::uint32_t d = 0; d < qk_dim; ++d) dot += q_ptr[d] * k_ptr[d];
                            score = dot * scale + (p_row ? p_row[s] : 0.0f);
                        }
                        a_row[s] = score;
                        if (score > max_s) max_s = score;
                    }
                    float denom = 0.0f;
                    for (std::uint32_t s = 0; s < S; ++s) {
                        const float e = std::exp(a_row[s] - max_s);
                        a_row[s] = e;
                        denom += e;
                    }
                    const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
                    for (std::uint32_t s = 0; s < S; ++s) a_row[s] *= inv;
                }
            }
        }
        return Status::success();
    }

    Status attn_apply(const DeviceBuffer& attn_w,
                      const DeviceBuffer& v,
                      DeviceBuffer&       out,
                      std::uint32_t       B,
                      std::uint32_t       H,
                      std::uint32_t       T,
                      std::uint32_t       S,
                      std::uint32_t       v_dim,
                      std::uint32_t       head_offset,
                      std::uint32_t       active_heads,
                      const LaunchConfig& /*cfg*/) override {
        if (!attn_w.valid() || !v.valid() || !out.valid()) {
            return Status::error("TinyAsrCpuBackend::attn_apply: invalid buffer");
        }
        const float* ap = attn_w.as<float>();
        const float* vp = v.as<float>();
        float* op = out.as<float>();
        const std::uint32_t n_heads = (active_heads == 0) ? (H - head_offset) : active_heads;
        const std::uint32_t v_stride = n_heads * v_dim;

        for (std::uint32_t b = 0; b < B; ++b) {
            for (std::uint32_t ah = 0; ah < n_heads; ++ah) {
                const std::uint32_t h = head_offset + ah;
                for (std::uint32_t t = 0; t < T; ++t) {
                    const float* a_row = ap + (((static_cast<std::size_t>(b) * H + h) * T) + t) * S;
                    float* o_ptr = op + (static_cast<std::size_t>(b) * T + t) * v_stride + ah * v_dim;
                    for (std::uint32_t d = 0; d < v_dim; ++d) {
                        float acc = 0.0f;
                        for (std::uint32_t s = 0; s < S; ++s) {
                            acc += a_row[s] * vp[(static_cast<std::size_t>(b) * S + s) * v_stride + ah * v_dim + d];
                        }
                        o_ptr[d] = acc;
                    }
                }
            }
        }
        return Status::success();
    }

    Status mha_rel_bias(const DeviceBuffer& q,
                        const DeviceBuffer& k,
                        const DeviceBuffer& v,
                        const DeviceBuffer* rel_pos_bias,
                        DeviceBuffer&       out,
                        std::uint32_t       T,
                        std::uint32_t       num_heads,
                        std::uint32_t       head_dim,
                        float               scale,
                        const LaunchConfig& cfg) override {
        DeviceBuffer tmp;
        auto st = allocate(static_cast<std::size_t>(num_heads) * T * T * sizeof(float), tmp);
        if (!st) return st;
        st = attn_weights(q, k, rel_pos_bias, nullptr, tmp, 1U, num_heads, T, T, head_dim, scale, false, cfg);
        if (!st) return st;
        return attn_apply(tmp, v, out, 1U, num_heads, T, T, head_dim, 0U, num_heads, cfg);
    }

    Status joiner_tanh_proj(const DeviceBuffer& enc,
                            const DeviceBuffer& pred,
                            const DeviceBuffer& w_proj,
                            const DeviceBuffer* b_proj,
                            DeviceBuffer&       logits,
                            std::uint32_t       M,
                            std::uint32_t       D,
                            std::uint32_t       V,
                            const LaunchConfig& /*cfg*/) override {
        if (!enc.valid() || !pred.valid() || !w_proj.valid() || !logits.valid()) {
            return Status::error("TinyAsrCpuBackend::joiner_tanh_proj: invalid buffer");
        }
        const float* ep = enc.as<float>();
        const float* pp = pred.as<float>();
        const float* wp = w_proj.as<float>();
        const float* bp = (b_proj && b_proj->valid()) ? b_proj->as<float>() : nullptr;
        float* lp = logits.as<float>();
        for (std::uint32_t m = 0; m < M; ++m) {
            const float* e_row = ep + static_cast<std::size_t>(m) * D;
            const float* p_row = pp + static_cast<std::size_t>(m) * D;
            float* l_row = lp + static_cast<std::size_t>(m) * V;
            for (std::uint32_t v = 0; v < V; ++v) {
                const float* w_row = wp + static_cast<std::size_t>(v) * D;
                float acc = bp ? bp[v] : 0.0f;
                for (std::uint32_t d = 0; d < D; ++d) {
                    acc += std::tanh(e_row[d] + p_row[d]) * w_row[d];
                }
                l_row[v] = acc;
            }
        }
        return Status::success();
    }
};

}  // namespace

std::unique_ptr<TinyAsrBackend> make_tinyasr_cpu_backend() {
    return std::make_unique<TinyAsrCpuBackend>();
}

}  // namespace strix::tinyasr
