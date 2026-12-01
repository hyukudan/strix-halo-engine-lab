#pragma once
#include <cstdio>
#include <cstdint>
#include <string>

namespace strix::xport {

// Host-only, best-effort snapshot of a producer timeout. The four coherent
// words are sampled individually, not a simultaneous device-state snapshot.
struct TimeoutJob {
    std::uint64_t sequence = 0, kind = 0, layer = 0, step = 0, bytes = 0, head = 0;
    bool seal = false;
};
struct ProducerTimeout {
    std::uint64_t tx = 0, rx = 0, head = 0, abort = 0, posted = 0, done = 0;
    TimeoutJob current{}, previous{};
};
inline std::string producer_timeout_details(const ProducerTimeout& s) {
    const auto job = [](const TimeoutJob& j) {
        if (j.sequence == 0) return std::string("none");
        return "seq=" + std::to_string(j.sequence) + ",kind=" + std::to_string(j.kind) +
            ",layer=" + std::to_string(j.layer) + ",step=" + std::to_string(j.step) +
            ",bytes=" + std::to_string(j.bytes) + ",head=" + std::to_string(j.head) +
            ",seal=" + std::to_string(static_cast<unsigned>(j.seal));
    };
    return " [producer-timeout snapshot: tx=" + std::to_string(s.tx) +
        " rx=" + std::to_string(s.rx) + " head=" + std::to_string(s.head) +
        " abort=" + std::to_string(s.abort) + " posted=" + std::to_string(s.posted) +
        " done=" + std::to_string(s.done) + " current={" + job(s.current) +
        "} previous={" + job(s.previous) + "}]";
}

// Caller holds the failure mutex. The first reason is immutable thereafter.
inline bool remember_first_failure(std::string& failure, const std::string& why) {
    if (!failure.empty()) return false;
    failure = why.empty() ? "unknown exchange failure" : why;
    return true;
}

// Call only for the first failure, after publishing the failure and releasing
// waiters, outside the failure mutex. Diagnostic I/O can block.
inline void log_failure(const std::string& failure, unsigned rank,
                        std::FILE* output = stderr) {
    std::fprintf(output, "xport: rank=%u exchange failed: %s\n", rank, failure.c_str());
    std::fflush(output);
}

}  // namespace strix::xport
