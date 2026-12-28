#pragma once
// Shared CPU double of the multi-slot ioctls for host and HIP transport tests.
#include "strix/linux_gpu_queue.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>

namespace strix::test::gpu_queue {

inline constexpr std::uint32_t ring_frames = 256, depth = 4;

// ---- fake driver ---------------------------------------------------------------------------------------------
struct FakeOp {
    sgu_prepare_slot prep{};
    bool submitted = false, complete = false, failed = false;
};
struct FakeSide;
struct FakeWire {
    std::mutex mutex;
    FakeSide* side[2] = {nullptr, nullptr};
};
struct FakeSide {
    FakeWire* wire = nullptr;
    std::uint32_t queue_depth = depth;
    int rank = 0;
    std::array<std::uint8_t, 16> local{}, peer{};
    sgu_fence fence{};
    // Arenas in host-mapped coherent memory: the fake moves bytes with the CPU, like a NIC, never through a GPU
    // queue (a GPU copy could sit behind a stream that waits for this very delivery). The ranks' kernels reach
    // them through their device pointers.
    void* tx = nullptr;
    void* rx = nullptr;
    void* tx_device = nullptr;
    void* rx_device = nullptr;
    std::map<std::uint64_t, FakeOp> ops; // by handle
    std::deque<sgu_event> events;
    std::uint64_t generation = 0;
    bool silent = false; // a peer that never delivers (models a stalled or dead rank)
    bool support_batch_step = false; // opt-in SGU_CAP_BATCH_STEP / SGU_IOC_STEP emulation
    unsigned step_submit_eagain = 0; // inject EAGAIN on next N SGU_STEP_OP_SUBMIT entries inside SGU_IOC_STEP

    FakeSide& other() { return *wire->side[1 - rank]; }
    static std::uint32_t frames_of(const sgu_prepare& p) { return static_cast<std::uint32_t>((p.payload_bytes + 4095U) / 4096U) + 1U; }
    void complete(FakeOp& op, bool failed) {
        op.complete = true;
        op.failed = failed;
        const auto& p = op.prep.operation;
        const std::uint32_t total = frames_of(p);
        for (std::uint32_t first = 0; first < total; first += SGU_EVENT_BATCH) {
            sgu_event e{};
            e.fence = fence;
            e.handle = p.handle;
            e.sequence = p.sequence;
            e.payload_bytes = p.payload_bytes;
            e.monotonic_ns = 12345U + p.handle;
            e.direction = p.direction;
            e.status = failed ? SGU_EVENT_FAILED : SGU_EVENT_COMPLETE;
            e.first_frame = first;
            e.count = std::min<std::uint32_t>(SGU_EVENT_BATCH, total - first);
            e.total_frames = total;
            for (std::uint32_t n = 0; n < e.count; ++n) {
                const std::uint32_t logical = first + n;
                const bool terminal = logical + 1U == total;
                const std::uint64_t offset = terminal ? std::uint64_t{ring_frames - queue_depth + op.prep.slot} * 4096U : p.pool_offset + std::uint64_t{logical} * 4096U;
                const std::uint32_t bytes = terminal ? p.terminal_bytes : static_cast<std::uint32_t>(std::min<std::uint64_t>(4096U, p.payload_bytes - std::uint64_t{logical} * 4096U));
                auto& f = e.frames[n];
                f.pool_offset = offset;
                f.capacity = 4096;
                f.expected_bytes = bytes;
                f.actual_bytes = bytes;
                f.physical_slot = static_cast<std::uint32_t>(offset / 4096U);
                f.error_flags = failed && terminal ? SGU_FRAME_ERROR_TERMINAL : 0U;
            }
            events.push_back(e);
        }
    }
    // Physical order, as the ring: the oldest submitted TX of `from` lands in the oldest posted RX of `to` (no lookup
    // by sequence). The receiver's kernel rejects a terminal that does not match that RX (sequence, size, slot).
    static void deliver(FakeSide& from, FakeSide& to) {
        if (from.silent || to.silent) return;
        while (true) {
            FakeOp* tx = nullptr;
            FakeOp* rx = nullptr;
            for (auto& [h, op] : from.ops)
                if (op.prep.operation.direction == SGU_DIRECTION_TX && op.submitted && !op.complete) { tx = &op; break; }
            for (auto& [h, op] : to.ops)
                if (op.prep.operation.direction == SGU_DIRECTION_RX && op.submitted && !op.complete) { rx = &op; break; }
            if (!tx || !rx) return;
            const bool same = rx->prep.operation.sequence == tx->prep.operation.sequence &&
                              rx->prep.operation.payload_bytes == tx->prep.operation.payload_bytes && rx->prep.slot == tx->prep.slot;
            if (same)
                std::memcpy(static_cast<std::byte*>(to.rx) + rx->prep.operation.pool_offset,
                            static_cast<const std::byte*>(from.tx) + tx->prep.operation.pool_offset, tx->prep.operation.payload_bytes);
            from.complete(*tx, false);
            to.complete(*rx, !same);
        }
    }
    strix::transport::GpuQueueSyscall ioctl(unsigned long command, void* argument) {
        std::lock_guard lock(wire->mutex);
        const auto ok = strix::transport::GpuQueueSyscall{0, 0};
        switch (command) {
        case SGU_IOC_QUERY: {
            auto& q = *static_cast<sgu_query*>(argument);
            q.fence.abi_cookie = SGU_ABI_COOKIE;
            q.fence.device_instance[0] = static_cast<std::uint8_t>(1 + rank);
            std::memcpy(q.fence.local_uuid, local.data(), 16);
            std::memcpy(q.fence.peer_uuid, peer.data(), 16);
            q.state = SGU_STATE_OPEN;
            q.frame_bytes = SGU_FRAME_BYTES;
            q.ring_frames = ring_frames;
            q.maximum_sg_entries = SGU_MAX_SG_ENTRIES;
            q.maximum_window_bytes = std::uint64_t{ring_frames} * SGU_FRAME_BYTES;
            q.maximum_imported_bytes = SGU_MAX_IMPORTED_BYTES;
            q.maximum_event_batch = SGU_EVENT_BATCH;
            fence = q.fence;
            return ok;
        }
        case SGU_IOC_QUEUE: {
            auto& c = *static_cast<sgu_queue_config*>(argument);
            queue_depth = c.depth;
            c.maximum_depth = SGU_MAX_QUEUE_DEPTH;
            c.features = SGU_CAP_MULTI_OP | SGU_CAP_NONBLOCK_SUBMIT | SGU_CAP_SESSION_RECOVERY | SGU_CAP_TERMINAL_HEADER |
                         (support_batch_step ? SGU_CAP_BATCH_STEP : 0U);
            return ok;
        }
        case SGU_IOC_IMPORT: {
            auto& v = *static_cast<sgu_import*>(argument);
            v.fence.import_generation = ++generation;
            fence = v.fence;
            return ok;
        }
        case SGU_IOC_ARM: case SGU_IOC_STOP: case SGU_IOC_RELEASE: {
            auto& a = *static_cast<sgu_action*>(argument);
            if (command == SGU_IOC_STOP) a.result = SGU_RESULT_CONTROLLER_STOPPED;
            return ok;
        }
        case SGU_IOC_PREPARE_SLOT: {
            const auto& p = *static_cast<sgu_prepare_slot*>(argument);
            if (p.operation.flags != SGU_PREPARE_TERMINAL_HEADER || p.operation.terminal_bytes != SGU_TERMINAL_HEADER_BYTES)
                return {-1, EINVAL};
            ops[p.operation.handle].prep = p;
            return ok;
        }
        case SGU_IOC_SUBMIT: {
            auto& a = *static_cast<sgu_action*>(argument);
            auto it = ops.find(a.handle);
            if (it == ops.end()) return {-1, EINVAL};
            it->second.submitted = true;
            a.queued_frames = frames_of(it->second.prep.operation);
            deliver(*this, other());
            deliver(other(), *this);
            return ok;
        }
        case SGU_IOC_EVENT: {
            if (events.empty()) return {-1, EAGAIN};
            auto& e = *static_cast<sgu_event*>(argument);
            e = events.front();
            events.pop_front();
            return ok;
        }
        case SGU_IOC_RETIRE: {
            ops.erase(static_cast<sgu_action*>(argument)->handle);
            return ok;
        }
        case SGU_IOC_STEP: {
            if (!support_batch_step) return {-1, ENOTTY};
            auto& step = *static_cast<sgu_step*>(argument);
            if (!step.count || step.count > SGU_STEP_MAX_OPS || step.flags || step.reserved) return {-1, EINVAL};
            step.completed = 0;
            for (std::uint32_t k = 0; k < step.count; ++k) {
                auto& entry = step.ops[k];
                if (entry.op == SGU_STEP_OP_RETIRE) {
                    if (ops.erase(entry.handle) != 1U) return {-1, EINVAL};
                    ++step.completed;
                } else if (entry.op == SGU_STEP_OP_PREPARE_SLOT) {
                    if (entry.flags != SGU_PREPARE_TERMINAL_HEADER || entry.terminal_bytes != SGU_TERMINAL_HEADER_BYTES)
                        return {-1, EINVAL};
                    sgu_prepare_slot p{};
                    p.slot = entry.slot;
                    p.operation.fence = step.fence;
                    p.operation.handle = entry.handle;
                    p.operation.sequence = entry.sequence;
                    p.operation.pool_offset = entry.pool_offset;
                    p.operation.payload_bytes = entry.payload_bytes;
                    p.operation.terminal_bytes = entry.terminal_bytes;
                    p.operation.direction = entry.direction;
                    p.operation.flags = entry.flags;
                    ops[entry.handle].prep = p;
                    ++step.completed;
                } else if (entry.op == SGU_STEP_OP_SUBMIT) {
                    if (step_submit_eagain) {
                        --step_submit_eagain;
                        return {-1, EAGAIN};
                    }
                    auto it = ops.find(entry.handle);
                    if (it == ops.end()) return {-1, EINVAL};
                    it->second.submitted = true;
                    entry.queued_frames = frames_of(it->second.prep.operation);
                    deliver(*this, other());
                    deliver(other(), *this);
                    ++step.completed;
                } else {
                    return {-1, EINVAL};
                }
            }
            return ok;
        }
        default:
            return {-1, ENOTTY};
        }
    }
};

} // namespace strix::test::gpu_queue
