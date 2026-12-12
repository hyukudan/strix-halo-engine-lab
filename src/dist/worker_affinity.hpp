#pragma once

#include <charconv>
#include <pthread.h>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

namespace strix::dist {

inline std::vector<int> worker_cpus(const char* key, const char* text) {
    std::vector<int> result;
    if (!text || !*text) return result;
    std::string_view list(text);
    for (;;) {
        const auto comma = list.find(',');
        const auto token = list.substr(0, comma);
        const auto* end = token.data() + token.size();
        int cpu{};
        const auto parsed = std::from_chars(token.data(), end, cpu);
        if (parsed.ec != std::errc{} || parsed.ptr != end || cpu < 0 || cpu >= CPU_SETSIZE)
            throw std::invalid_argument(std::string(key) + ": invalid CPU");
        result.push_back(cpu);
        if (comma == std::string_view::npos) break;
        list.remove_prefix(comma + 1U);
    }
    return result;
}

template<class Thread>
inline void pin_worker(Thread& worker, int cpu) {
    if (cpu < 0 || cpu >= CPU_SETSIZE) throw std::invalid_argument("dist: CPU outside cpu_set_t range");
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(static_cast<unsigned>(cpu), &set);
    if (const int error = pthread_setaffinity_np(worker.native_handle(), sizeof(set), &set))
        throw std::system_error(error, std::generic_category(), "dist: cannot pin worker to CPU " + std::to_string(cpu));
}
} // namespace strix::dist
