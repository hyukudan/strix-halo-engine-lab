#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>

namespace strix::device {

// Own only transitions from auto. The owner must outlive its request leases.
class LinuxDpmBoostGuard {
public:
    explicit LinuxDpmBoostGuard(std::string path, std::chrono::milliseconds idle = std::chrono::seconds(8));
    ~LinuxDpmBoostGuard();
    class Lease {
    public:
        explicit Lease(LinuxDpmBoostGuard& guard);
        ~Lease();
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
    private:
        LinuxDpmBoostGuard& guard_;
    };
    static const char* level() noexcept { return effective.load(); }

private:
    inline static std::atomic<const char*> effective{nullptr};
    using Clock = std::chrono::steady_clock;
    void monitor();
    bool transition(bool high);
    void warn();
    std::string path_;
    std::chrono::milliseconds idle_;
    std::mutex mutex_;
    std::condition_variable changed_;
    Clock::time_point deadline_{};
    unsigned active_ = 0;
    bool enabled_ = false, boosted_ = false, stopping_ = false, warned_ = false;
    std::thread worker_;
};
}
