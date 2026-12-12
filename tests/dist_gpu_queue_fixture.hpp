#pragma once
#include "dist_gpu_queue_fake.hpp"

namespace strix::test::gpu_queue {

// One scripted endpoint. The test decides which completion arrives next.
struct Endpoint {
    FakeWire wire;
    FakeSide side;
    transport::GpuQueueExpected expected;
    transport::GpuQueueIo io;
    Endpoint() {
        side.wire = &wire;
        wire.side[0] = wire.side[1] = &side;
        side.silent = true;
        side.local[0] = 1;
        side.peer[0] = 2;
        expected.local = side.local;
        expected.peer = side.peer;
        expected.ring_frames = ring_frames;
        expected.depth = 2;
        expected.terminal = transport::GpuQueueTerminal::kernel_header;
        io.lifetime = std::make_shared<int>();
        io.require_current = [] {};
        io.ioctl_call = [this](unsigned long cmd, void* arg) { return side.ioctl(cmd, arg); };
        io.ioctl_owned = io.ioctl_call;
    }
    static transport::GpuQueuePool pool() {
        constexpr std::uint64_t size = ring_frames * SGU_FRAME_BYTES;
        return {{11, 0, size, 0, size, 1, 5, 6}, {12, 0, size, 0, size, 2, 5, 7},
                std::make_shared<int>(), [] {}, [] { return true; }};
    }
};

inline void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
} // namespace strix::test::gpu_queue
