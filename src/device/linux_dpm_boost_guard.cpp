#include "strix/device/linux_dpm_boost_guard.hpp"

#include <utility>
#include <cstdio>
#include <fstream>
#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strix::device {

void LinuxDpmBoostGuard::warn() {
    if (!warned_) std::fprintf(stderr,
        "{\"dpm\":\"unavailable\",\"hint\":\"check device udev permissions for power_dpm_force_performance_level\"}\n");
    warned_ = true;
}

LinuxDpmBoostGuard::LinuxDpmBoostGuard(std::string path, std::chrono::milliseconds idle)
    : path_(std::move(path)), idle_(idle) {
#ifdef __linux__
    if (path_.empty()) return;
    std::string current;
    if (!(std::ifstream(path_) >> current)) { warn(); return; }
    if (current != "auto") {
        effective = current == "high" ? "high" : "other";
        return;
    }
    effective = "auto";
    const int fd = open(path_.c_str(), O_WRONLY | O_CLOEXEC);
    if (fd < 0) { warn(); return; }
    close(fd);
    worker_ = std::thread([this] { monitor(); });
    enabled_ = true;
#endif
}

bool LinuxDpmBoostGuard::transition(bool high) {
    std::string current;
    if (!(std::ifstream(path_) >> current) || current != (high ? "auto" : "high")) {
        effective = "unknown";
        warn();
        return false;
    }
#ifdef __linux__
    const int fd = open(path_.c_str(), O_WRONLY | O_CLOEXEC);
    if (fd < 0) { warn(); return false; }
    const auto written = write(fd, high ? "high\n" : "auto\n", 5);
    close(fd);
    if (written != 5) { warn(); return false; }
#else
    return false;
#endif
    boosted_ = high;
    effective = high ? "high" : "auto";
    return true;
}

LinuxDpmBoostGuard::Lease::Lease(LinuxDpmBoostGuard& g) : guard_(g) {
    std::lock_guard lock(g.mutex_);
    if (++g.active_ == 1 && g.enabled_ && !g.boosted_) g.enabled_ = g.transition(true);
    g.changed_.notify_one();
}
LinuxDpmBoostGuard::Lease::~Lease() {
    auto& g = guard_;
    std::lock_guard lock(g.mutex_);
    if (--g.active_ == 0) {
        g.deadline_ = Clock::now() + g.idle_;
        g.changed_.notify_one();
    }
}

void LinuxDpmBoostGuard::monitor() {
    std::unique_lock lock(mutex_);
    while (!stopping_) {
        if (active_ || !boosted_) changed_.wait(lock);
        else if (const auto deadline = deadline_; Clock::now() < deadline) changed_.wait_until(lock, deadline);
        else if (!transition(false)) deadline_ = Clock::now() + idle_;
    }
    if (boosted_) transition(false);
}
LinuxDpmBoostGuard::~LinuxDpmBoostGuard() {
    if (!worker_.joinable()) return;
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
        changed_.notify_one();
    }
    worker_.join();
}
}
