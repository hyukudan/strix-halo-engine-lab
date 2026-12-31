#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

namespace strix::exec {

// Optional request at stream creation, before probing the actual stream pair.
// The backend maps whole WGPs to its CU numbering. Zero requests no mask.
struct ShortcutWgpPolicy {
    unsigned side_wgps = 0;

    constexpr bool valid(unsigned available) const noexcept {
        return side_wgps == 0 || side_wgps < available;
    }
};

// One preallocated arena per branch, including its private x16 temporary.
// Keep storage live through HC consumption. No resizing during submission.
struct ShortcutScratch {
    void* data;
    std::size_t bytes;

    bool valid() const noexcept {
        return data && bytes != 0 &&
               bytes <= std::numeric_limits<std::uintptr_t>::max() -
                            reinterpret_cast<std::uintptr_t>(data);
    }

    bool isolated_from(ShortcutScratch other) const noexcept {
        if (!valid() || !other.valid()) return false;
        const auto a = reinterpret_cast<std::uintptr_t>(data);
        const auto b = reinterpret_cast<std::uintptr_t>(other.data);
        return a + bytes <= b || b + other.bytes <= a;
    }
};

template<class Stream, class Event>
struct ShortcutSideQueue {
    Stream main, side;
    Event shortcut_ready, routed_done;
    ShortcutScratch mixer, routed;

    // Probe is the hw_queue_probe QueueConcurrencyReport for these two
    // streams. A larger probe could show overlap on an unrelated pair.
    // False means no submission, so the caller can use the incumbent path.
    // Ops must propagate enqueue errors by throwing. After partial submission
    // abort the request and drain both queues before reusing any storage.
    template<class Probe, class Ops>
    [[nodiscard]] bool try_enqueue(unsigned slots, unsigned tokens, const Probe& probe,
                                   const float* shortcut, Ops& ops) const {
        if (slots != 1 || tokens == 0 || tokens > 4 || !shortcut ||
            !probe.ok() || probe.num_streams != 2 || !probe.concurrent ||
            probe.distinct_hw_queues < 2 || main == side || shortcut_ready == routed_done ||
            !routed.isolated_from(mixer))
            return false;

        // The previous HC write (or initial shortcut producer) is on main.
        // Each wait captures the latest record before the next layer reuses it.
        ops.record(main, shortcut_ready);
        ops.wait(side, shortcut_ready);
        ops.router(side, shortcut, routed);
        ops.latent_down(side, shortcut, routed);
        ops.route(side, routed);
        ops.experts(side, routed);
        ops.combine(side, routed);
        ops.latent_up(side, routed);
        ops.record(side, routed_done);

        ops.mixer(main, mixer);
        ops.shared_ffn(main, mixer);
        ops.wait(main, routed_done);
        ops.hc_write_add(main, mixer, routed);
        return true;
    }
};

} // namespace strix::exec
