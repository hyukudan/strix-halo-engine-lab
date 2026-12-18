#pragma once

// Lightweight reusable single-thread worker for per-step asynchronous Engram row reads.
// Replaces per-step std::async + std::promise/std::future allocations with one persistent worker thread
// (started lazily on first start()) and integer stage signaling. Vendor-free, host-only.

#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace strix::engram {

class StepWorker {
public:
    StepWorker() = default;
    ~StepWorker() { stop(); }
    StepWorker(const StepWorker&) = delete;
    StepWorker& operator=(const StepWorker&) = delete;

    // RAII handle for one active step job: waits for completion on finish() or on destruction (unwinding safety).
    class Active {
    public:
        Active() = default;
        explicit Active(StepWorker& worker) noexcept : worker_(&worker) {}
        Active(Active&& other) noexcept : worker_(std::exchange(other.worker_, nullptr)) {}
        Active& operator=(Active&& other) noexcept {
            if (this != &other) {
                wait_noexcept();
                worker_ = std::exchange(other.worker_, nullptr);
            }
            return *this;
        }
        Active(const Active&) = delete;
        Active& operator=(const Active&) = delete;
        ~Active() { wait_noexcept(); }

        [[nodiscard]] bool active() const noexcept { return worker_ != nullptr; }

        // Blocks until the worker calls signal_stage(s) with s >= stage, or until the job finishes.
        // Rethrows the job's exception if it failed before reaching `stage`.
        void wait_stage(std::uint32_t stage) {
            if (worker_ != nullptr) worker_->wait_stage(stage);
        }

        // Waits for the job to finish, marks this handle inactive, and rethrows any job exception.
        void finish() {
            if (auto* w = std::exchange(worker_, nullptr)) w->wait_done();
        }

    private:
        void wait_noexcept() noexcept {
            if (auto* w = std::exchange(worker_, nullptr)) w->wait_done_noexcept();
        }
        StepWorker* worker_ = nullptr;
    };

    // Submits one step job to the persistent worker thread (starts the thread lazily on first call).
    // Only one step job may be active at a time.
    [[nodiscard]] Active start(std::function<void(StepWorker&)> task, std::uint32_t initial_stage = 0U) {
        if (!task) throw std::invalid_argument("engram StepWorker: empty task");
        std::unique_lock<std::mutex> lock(mutex_);
        if (busy_) throw std::logic_error("engram StepWorker: a step job is already active");
        if (!thread_.joinable()) {
            stop_ = false;
            thread_ = std::thread([this] { loop(); });
        }
        task_ = std::move(task);
        stage_ = initial_stage;
        error_ = nullptr;
        done_ = false;
        busy_ = true;
        ++generation_;
        lock.unlock();
        work_cv_.notify_one();
        return Active(*this);
    }

    // Called from inside the running task to publish progress (monotonically increasing stage).
    void signal_stage(std::uint32_t stage) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stage > stage_) stage_ = stage;
        }
        done_cv_.notify_all();
    }

    void stop() noexcept {
        std::thread to_join;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            done_cv_.wait(lock, [this] { return !busy_ || done_; });
            busy_ = false;
            stop_ = true;
            to_join = std::move(thread_);
        }
        work_cv_.notify_all();
        if (to_join.joinable()) to_join.join();
    }

    [[nodiscard]] bool started() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return thread_.joinable();
    }

private:
    void wait_stage(std::uint32_t stage) {
        std::unique_lock<std::mutex> lock(mutex_);
        done_cv_.wait(lock, [this, stage] { return stage_ >= stage || done_; });
        if (stage_ < stage && error_) std::rethrow_exception(error_);
    }

    void wait_done() {
        std::exception_ptr err;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            done_cv_.wait(lock, [this] { return done_; });
            err = error_;
            error_ = nullptr;
            busy_ = false;
        }
        if (err) std::rethrow_exception(err);
    }

    void wait_done_noexcept() noexcept {
        std::unique_lock<std::mutex> lock(mutex_);
        done_cv_.wait(lock, [this] { return done_; });
        error_ = nullptr;
        busy_ = false;
    }

    void loop() {
        std::uint64_t seen = 0;
        for (;;) {
            std::function<void(StepWorker&)> task;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                work_cv_.wait(lock, [this, seen] { return stop_ || generation_ != seen; });
                if (stop_ && generation_ == seen) break;
                seen = generation_;
                task = std::move(task_);
            }
            std::exception_ptr err;
            try {
                if (task) task(*this);
            } catch (...) {
                err = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                error_ = err;
                done_ = true;
            }
            done_cv_.notify_all();
        }
    }

    mutable std::mutex mutex_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    std::thread thread_;
    std::function<void(StepWorker&)> task_;
    std::exception_ptr error_;
    std::uint64_t generation_ = 0;
    std::uint32_t stage_ = 0;
    bool busy_ = false;
    bool done_ = true;
    bool stop_ = false;
};

}  // namespace strix::engram
