#pragma once

#include <cstdint>
#include <stdexcept>

namespace strix::spec {
// The device copy is a graph node. Replay still advances the host ledger
// and records the producer stream, without queueing the copy a second time.
class WindowTap {
public:
    const std::uint64_t* position;
    std::uint64_t first;
    bool replay;

    WindowTap(const std::uint64_t* device, std::uint64_t host, bool replaying)
        : position(device), first(host), replay(replaying) {
        if (!device || active_) throw std::logic_error("invalid window tap scope");
        active_ = this;
    }
    WindowTap(const WindowTap&) = delete;
    WindowTap& operator=(const WindowTap&) = delete;
    ~WindowTap() { active_ = nullptr; }
    static const WindowTap* current() noexcept { return active_; }
private:
    inline static thread_local const WindowTap* active_ = nullptr;
};
} // namespace strix::spec
