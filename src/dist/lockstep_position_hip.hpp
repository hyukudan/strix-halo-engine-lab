#pragma once

#include "strix/dist/cooperative_decode.hpp"
#include <cstdint>
#include <stdexcept>

namespace strix::dist::lockstep {
// Owned by a retained verify lease. Its stream is retired before the next
// invocation of that lease can replace the token/position inputs.
struct WindowInputs {
    std::uint64_t position;
    std::uint32_t tokens[coop::max_rows];
};

class WindowFrontier {
public:
    explicit WindowFrontier(const WindowInputs* inputs) {
        if (!inputs || active_) throw std::logic_error("invalid retained row inputs");
        active_ = inputs;
    }
    WindowFrontier(const WindowFrontier&) = delete;
    WindowFrontier& operator=(const WindowFrontier&) = delete;
    ~WindowFrontier() { active_ = nullptr; }
    static const WindowInputs* get() noexcept { return active_; }
private:
    inline static thread_local const WindowInputs* active_ = nullptr;
};
} // namespace strix::dist::lockstep
