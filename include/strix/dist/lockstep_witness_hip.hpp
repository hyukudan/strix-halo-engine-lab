#pragma once
#include <hip/hip_runtime_api.h>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <memory>

namespace strix::dist::lockstep {
// Opt-in qualification only. Retain the actual rows presented to the
// target head, including graph replays. Re-project after the session drains
// so no full-vocabulary observer, host read or barrier enters the graph.
// The session must retain this owner for the lifetime of those graphs.
class LogitWitness {
public:
    using Project = std::function<void(const std::uint16_t*, float*, hipStream_t)>;
    LogitWitness(unsigned width, unsigned vocabulary, std::size_t capacity, bool window, Project project);
    ~LogitWitness();
    LogitWitness(const LogitWitness&) = delete;
    LogitWitness& operator=(const LogitWitness&) = delete;
    void finish(std::ostream& receipt);

    // Keep the witness control on the paired physical width, including
    // short final windows. Only actual proposal rows may commit.
    static bool requires_window() noexcept { return current_ && current_->window; }

    // Keep observers optional for launchers that do not link a pair runtime.
    template<class Row>
    static void record(bool window, unsigned count, hipStream_t stream, Row&& view) {
        const auto* hook = current_;
        if (!hook || window != hook->window) return;
        for (unsigned i = 0; i < count; ++i) {
            const auto buffer = view(i);
            hook->copy(i, count, buffer.address, buffer.bytes, stream);
        }
    }

private:
    struct Hook {
        bool window;
        std::function<void(unsigned, unsigned, std::uintptr_t, std::uint64_t, hipStream_t)> copy;
    };
    inline static thread_local const Hook* current_ = nullptr;
    struct State;
    std::unique_ptr<State> state_;
};
} // namespace strix::dist::lockstep
