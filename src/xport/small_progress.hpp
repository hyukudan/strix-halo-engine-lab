#pragma once
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <stdexcept>

namespace strix::xport {
// Limits include the wire trailer. This is a scheduling policy, never a wire identity.
struct SmallProgress {
    static constexpr std::size_t max_frame_bytes = 256U * 1024U;
    static constexpr std::chrono::microseconds wire_spin{100};
    static constexpr std::chrono::microseconds mailbox_spin{3000};
    static constexpr bool enabled(const char* value) noexcept {
        return value != nullptr && std::string_view(value) == "1";
    }
    static bool parse(const char* value, std::size_t eager_bytes = 0);
    static constexpr bool eligible(std::size_t bytes) noexcept {
        return bytes != 0 && bytes <= max_frame_bytes;
    }
};

// The governed form of the switch (STRIX_XPORT_SMALL_SPIN). The policy only decides where the progress thread waits
// between two small frames: it never changes a byte on the wire or an order of frames, so it is bitwise for every
// tier. "0" is the off switch; "1" spins on every channel; "auto" spins on the latency-bound channels, those whose
// frames move on the progress thread's eager loop (ChannelOptions::eager_bytes != 0). Unset keeps the binding's
// default, which stays off until the binding's own receipt makes it "auto".
struct SmallProgressPolicy {
    enum class Mode : std::uint8_t { off = 0, on = 1, automatic = 2 };
    Mode mode = Mode::off;
    bool explicit_switch = false;  // the environment decided, not the binding's default

    [[nodiscard]] static SmallProgressPolicy resolve(const char* value, Mode binding_default = Mode::off) {
        if (value == nullptr || *value == '\0') return {binding_default, false};
        const std::string_view text(value);
        if (text == "0") return {Mode::off, true};
        if (text == "1") return {Mode::on, true};
        if (text == "auto") return {Mode::automatic, true};
        throw std::invalid_argument("STRIX_XPORT_SMALL_SPIN must be 0, 1 or auto");
    }
    // The channel spins between small frames.
    [[nodiscard]] constexpr bool on(std::size_t eager_bytes) const noexcept {
        return mode == Mode::on || (mode == Mode::automatic && eager_bytes != 0);
    }
    // This frame (payload and trailer bytes) is followed by the bounded mailbox spin.
    [[nodiscard]] constexpr bool spins(std::size_t frame_bytes, std::size_t eager_bytes) const noexcept {
        return on(eager_bytes) && SmallProgress::eligible(frame_bytes);
    }
    [[nodiscard]] constexpr const char* describe() const noexcept {
        return mode == Mode::off ? "0" : mode == Mode::on ? "1" : "auto(eager frames)";
    }
};

inline bool SmallProgress::parse(const char* value, std::size_t eager_bytes) {
    return SmallProgressPolicy::resolve(value).on(eager_bytes);
}

// The caller's acquire load is the mailbox: no second queue or readiness flag.
// Check it on every pause, but amortize the clock over at most 64 pauses. A fixed
// deadline bounds idle CPU work even when another thread repeatedly wakes us.
template<class Clock = std::chrono::steady_clock, class Ready, class Pause>
bool spin_small_mailbox(Ready ready, Pause pause, std::chrono::microseconds budget) {
    const auto deadline = Clock::now() + budget;
    while (Clock::now() < deadline) {
        for (unsigned probe = 0; probe < 64U; ++probe) {
            if (ready()) return true;
            pause();
        }
    }
    return ready();
}
} // namespace strix::xport
