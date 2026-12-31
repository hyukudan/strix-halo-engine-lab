#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strix::exec {
// Banks are numbered in descending access frequency. Equal-frequency sweeps
// use traversal order. Misses outside both prefixes never displace a bank.
struct StaticBank {
    enum class Tier { device, host, disk };
    std::size_t device_count, host_count;
    StaticBank(std::size_t count, std::size_t bytes, std::size_t device, std::size_t host)
    {
        if (!bytes) throw std::invalid_argument("empty cache bank");
        device_count = (std::min)(count, device / bytes);
        host_count = (std::min)(count - device_count, host / bytes);
    }
    Tier tier(std::size_t index) const {
        if (index < device_count) return Tier::device;
        return index < device_count + host_count ? Tier::host : Tier::disk;
    }
    Tier source(std::size_t index, bool warm) const {
        return warm ? tier(index) : Tier::disk;
    }
};

inline std::uint64_t free_physical_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    return GlobalMemoryStatusEx(&m) ? (std::min)(m.ullAvailPhys, m.ullAvailPageFile) : 0;
#else
    std::ifstream in("/proc/meminfo");
    std::string key, rest;
    std::uint64_t kb;
    while (in >> key >> kb) {
        if (key == "MemAvailable:") return kb * 1024;
        std::getline(in, rest);
    }
    return 0;
#endif
}
} // namespace strix::exec
