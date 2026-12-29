#pragma once

#include <optional>
#ifdef __linux__
#include <charconv>
#include <filesystem>
#include <fstream>
#include <sched.h>
#include <set>
#include <string>
#include <string_view>
#endif

namespace strix::xport {
struct WorkerPlacement {
    int progress = -1;
    int crc = -1;
    int receive_crc = -1;
};

#ifdef __linux__
namespace irq_detail {
namespace fs = std::filesystem;
using Cpus = std::set<int>;

inline bool read_list(const fs::path& path, Cpus& out) {
    std::ifstream input(path);
    std::string line;
    if (!std::getline(input, line)) return false;
    std::string_view remaining(line);
    auto number = [&](int& value) {
        const auto result = std::from_chars(remaining.data(), remaining.data() + remaining.size(), value);
        if (result.ec != std::errc{} || value < 0 || value >= CPU_SETSIZE) return false;
        remaining.remove_prefix(static_cast<std::size_t>(result.ptr - remaining.data()));
        return true;
    };
    for (;;) {
        int first{}, last{};
        if (!number(first)) return false;
        last = first;
        if (!remaining.empty() && remaining.front() == '-') {
            remaining.remove_prefix(1);
            if (!number(last) || last < first) return false;
        }
        for (int cpu = first; cpu <= last; ++cpu) out.insert(cpu);
        if (remaining.empty()) return true;
        if (remaining.front() != ',') return false;
        remaining.remove_prefix(1);
    }
}

// Root contains both sys and proc. Union all PCI controllers bound to the
// Thunderbolt/USB4 driver, since the transport doesn't supply a PCI address.
inline WorkerPlacement select(const fs::path& root, const Cpus& allowed,
                              std::optional<int> progress = {}, std::optional<int> crc = {}) {
    const WorkerPlacement fallback{progress.value_or(-1), crc.value_or(-1)};
    Cpus excluded;
    try {
        for (const auto& device : fs::directory_iterator(root / "sys/bus/pci/drivers/thunderbolt")) {
            if (device.path().filename().string().find(':') == std::string::npos) continue;
            for (const auto& irq : fs::directory_iterator(device.path() / "msi_irqs")) {
                if (!read_list(root / "proc/irq" / irq.path().filename() / "effective_affinity_list", excluded))
                    return fallback;
            }
        }
        if (excluded.empty()) return fallback;
        const auto interrupts = excluded;
        for (int cpu : interrupts) {
            const auto topology = root / "sys/devices/system/cpu" / ("cpu" + std::to_string(cpu)) / "topology";
            if (!read_list(topology / "thread_siblings_list", excluded)) return fallback;
        }
    } catch (const fs::filesystem_error&) {
        return fallback;
    }
    excluded.insert(fallback.progress);
    excluded.insert(fallback.crc);
    auto next = [&] {
        for (int cpu : allowed)
            if (excluded.insert(cpu).second) return cpu;
        return -1;
    };
    return {progress ? *progress : next(), crc ? *crc : next(), next()};
}
} // namespace irq_detail
#endif

// An explicit -1 keeps a worker unpinned. Only automatic choices use the
// caller's inherited affinity mask.
inline WorkerPlacement irq_worker_placement(std::optional<int> progress = {}, std::optional<int> crc = {}) {
#ifdef __linux__
    cpu_set_t mask;
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        irq_detail::Cpus allowed;
        for (int i = 0; i < CPU_SETSIZE; ++i)
            if (CPU_ISSET(static_cast<unsigned>(i), &mask)) allowed.insert(i);
        return irq_detail::select("/", allowed, progress, crc);
    }
#endif
    return {progress.value_or(-1), crc.value_or(-1)};
}
} // namespace strix::xport
