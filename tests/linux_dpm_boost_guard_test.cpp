#include "strix/device/linux_dpm_boost_guard.hpp"

#include <filesystem>
#include <fstream>
#include <stdexcept>

using namespace std::chrono_literals;
using Guard = strix::device::LinuxDpmBoostGuard;

int main() {
    const auto path = std::filesystem::current_path() / "test-dpm-level";
    const auto expect = [&](const char* value) {
        std::string level;
        if (!(std::ifstream(path) >> level) || level != value) throw std::runtime_error("unexpected level");
    };
    {
        Guard unavailable(path.string() + ".missing");
        Guard::Lease lease(unavailable);
    }
    std::ofstream(path) << "auto\n";
    {
        Guard guard(path.string(), 100ms);
        {
            Guard::Lease outer(guard);
            { Guard::Lease inner(guard); }
            std::this_thread::sleep_for(120ms);
            expect("high");
        }
        expect("high");
        {
            Guard::Lease again(guard);
            std::this_thread::sleep_for(120ms);
            expect("high");
        }
        for (int i = 0; i < 200 && std::string(Guard::level()) != "auto"; ++i)
            std::this_thread::sleep_for(5ms);
        expect("auto");
        Guard::Lease last(guard);
        expect("high");
    }
    expect("auto");
    std::ofstream(path) << "manual\n";
    { Guard guard(path.string()); Guard::Lease lease(guard); }
    expect("manual");
    std::filesystem::remove(path);
}
