#pragma once

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>

namespace strix::bench {

using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Preserve the pair tools' existing sysfs search order and zero fallback.
// This is diagnostic only. It never participates in placement or admission.
inline std::string sysfs_clock() {
    for (int card = 0; card < 4; ++card) {
        std::ifstream in("/sys/class/drm/card" + std::to_string(card) + "/device/pp_dpm_sclk");
        std::string line, best;
        while (std::getline(in, line))
            if (line.find('*') != std::string::npos) best = line;
        if (!best.empty()) return best;
    }
    return "0: 0Mhz *";
}

class ClockSampler {
public:
    ClockSampler() : worker_([this] {
        while (running_) {
            const auto line = sysfs_clock();
            const auto space = line.find(' ');
            if (space != std::string::npos) sum_ += std::atol(line.c_str() + space + 1U);
            ++count_;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }) {}
    ~ClockSampler() { stop(); }

    long stop() {
        running_ = false;
        if (worker_.joinable()) worker_.join();
        return count_ ? sum_ / count_ : 0L;
    }

private:
    std::atomic<bool> running_{true};
    long sum_ = 0, count_ = 0;
    std::thread worker_;
};

} // namespace strix::bench
