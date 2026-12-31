#pragma once

// STRIX_XPORT_DECODE_EAGER (lever xport-decode-eager; bitwise; default on, =0 off): a decode Channel is latency-bound
// (the device waits on every frame), so it asks its transport to move each frame on the calling thread
// (dist::Transport::exchange_eager, ChannelOptions::eager_bytes = the Channel's capacity) instead of handing frames
// above the transport's eager limit (USB4 host: 64 KiB) to the per-stream threads. Same bytes in the same order with
// the same integrity checks, so the same bits. The USB4 host transport caps the hint at 1 MiB, and
// STRIX_DIST_USB4_EAGER=0 still turns every eager move off. Both ranks must agree (an engine binds it with its
// load-time agreement). Bulk (prefill) Channels do not bind it.
//
// Receipt (DeepSeek V4.1 pair, usb4auto host path 2 streams, Q2 GGUF without the dense overlay, strict ABAB 2 pairs,
// token ids equal on both ranks in every arm): decode ms/step N1 38.26 -> 37.96, N4 57.20 -> 56.84, N8 78.23 -> 77.69
// (the N4 / N8 o_b and half-sum frames of 80 / 160 KB and the 100 KB-per-row Engram frames leave the stream threads).

#include "strix/lever.hpp"

#include <cstddef>

namespace strix::xport {

inline constexpr lever::Decl decode_eager_lever{
    .name = "xport-decode-eager",
    .env = "STRIX_XPORT_DECODE_EAGER",
    .exactness = lever::Exactness::bitwise,
    .default_on = true,
    .regime = {},
    .conflicts = {},
    .source = "DeepSeek V4.1 pair decode, eager frames up to 1 MiB vs the 64 KiB transport limit, strict ABAB, ids equal"};

// The eager hint of a decode Channel whose largest frame is `capacity` bytes: the capacity when the lever is on, 0
// (the transport's own limit) when off. `value` is the switch as written (nullptr / empty = automatic = on).
[[nodiscard]] inline std::size_t decode_eager_bytes(const char* value, std::size_t capacity) {
    return lever::select(decode_eager_lever, lever::Inputs{}, value).on ? capacity : std::size_t{0};
}

// The same, reading the process environment and recording the decision for --print-effective-config.
[[nodiscard]] inline std::size_t decode_eager_bytes(std::size_t capacity) {
    return lever::select(decode_eager_lever, lever::Inputs{}).on ? capacity : std::size_t{0};
}

}  // namespace strix::xport
