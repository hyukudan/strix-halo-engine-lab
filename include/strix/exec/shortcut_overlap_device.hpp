#pragma once

#include "strix/exec/shortcut_side_queue.hpp"

namespace strix::exec {

// Construct and destroy on the owning device, outside capture. The caller
// keeps main and its scratch alive until teardown, including on exceptions.
template<class Backend, class SideArena>
class ShortcutOverlapDevice {
    using Stream = typename Backend::Stream;
    using Event = typename Backend::Event;
    ShortcutSideQueue<Stream, Event> q_{};
    typename Backend::Report probe_{};
    bool ready_ = false;

public:
    ShortcutOverlapDevice() = default;
    ShortcutOverlapDevice(const ShortcutOverlapDevice&) = delete;
    ShortcutOverlapDevice& operator=(const ShortcutOverlapDevice&) = delete;
    ~ShortcutOverlapDevice() { reset(); }

    void reset() noexcept {
        ready_ = false;
        // A failed enqueue may have left either branch without a join.
        if (q_.side) {
            Backend::drain(q_.side);
            Backend::drain(q_.main);
        }
        if (q_.routed_done) Backend::destroy_event(q_.routed_done);
        if (q_.shortcut_ready) Backend::destroy_event(q_.shortcut_ready);
        if (q_.routed.data) Backend::release(q_.routed.data);
        if (q_.side) Backend::destroy_stream(q_.side);
        q_ = {};
    }

    [[nodiscard]] bool init(Stream main, ShortcutScratch mixer, ShortcutScratch main_x16,
                            typename Backend::Options options = {},
                            std::size_t arena_bytes = sizeof(SideArena)) {
        reset();
        probe_ = {};
        if (arena_bytes < sizeof(SideArena) || !main || !mixer.valid() || !main_x16.valid()) return false;
        q_.main = main;
        q_.mixer = mixer;
        q_.routed.bytes = arena_bytes;
        try {
            if (Backend::create_stream(q_.side, options) && q_.side && q_.side != main &&
                Backend::allocate(q_.routed.data, arena_bytes) &&
                q_.routed.isolated_from(mixer) && q_.routed.isolated_from(main_x16) &&
                reinterpret_cast<std::uintptr_t>(q_.routed.data) % alignof(SideArena) == 0 &&
                Backend::create_event(q_.shortcut_ready) && Backend::create_event(q_.routed_done)) {
                probe_ = Backend::hw_queue_probe(main, q_.side, q_.routed);
                ready_ = probe_.ok() && probe_.num_streams == 2 && probe_.concurrent &&
                         probe_.distinct_hw_queues >= 2;
            }
        } catch (...) {
            reset();
            throw;
        }
        if (!ready_) reset();
        return ready_;
    }

    const auto& queue() const noexcept { return q_; }
    const auto& probe() const noexcept { return probe_; }
    bool ready() const noexcept { return ready_; }

    // Forward Ops::record/wait here. Abort submission on any exception.
    static void record(Stream s, Event e) { Backend::record(s, e); }
    static void wait(Stream s, Event e) { Backend::wait(s, e); }
};

} // namespace strix::exec
