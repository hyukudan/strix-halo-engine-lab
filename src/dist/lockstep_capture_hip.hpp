#pragma once

#include <hip/hip_runtime.h>
#include <stdexcept>

namespace strix::dist::lockstep {
// A retained verify program has fixed row, scratch and state views. Admit
// capture only for the owner's stream and only during the recording call.
// Other window routes continue to enforce their ordinary eager-only guards.
class WindowRecording {
public:
    // Each recorded region starts a fresh persistent-grid epoch. Counters
    // are device-owned and stream ordered, never shared with eager launches.
    static constexpr unsigned grid_bytes = 256U;
    struct Grid {
        unsigned* counters = nullptr;
        bool started = false;
    };
    explicit WindowRecording(hipStream_t stream, unsigned* counters = nullptr) {
        if (!stream || stream_) throw std::logic_error("invalid retained row recording");
        stream_ = stream;
        grid_ = {counters, false};
    }
    WindowRecording(const WindowRecording&) = delete;
    WindowRecording& operator=(const WindowRecording&) = delete;
    ~WindowRecording() { stream_ = nullptr; grid_ = {nullptr, false}; }
    static bool owns(hipStream_t stream) noexcept { return stream && stream == stream_; }
    static Grid* grid(hipStream_t stream) noexcept {
        return owns(stream) && grid_.counters ? &grid_ : nullptr;
    }
private:
    inline static thread_local Grid grid_{nullptr, false};
    inline static thread_local hipStream_t stream_ = nullptr;
};
} // namespace strix::dist::lockstep
