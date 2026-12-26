#include "dist_gpu_queue_fixture.hpp"

#include <cstddef>
#include <sys/wait.h>
#include <unistd.h>
#include <cstdio>

static_assert(SGU_CAP_BATCH_STEP == 512U && SGU_STEP_MAX_OPS == 8U);
static_assert(sizeof(sgu_step_op) == 72 && alignof(sgu_step_op) == 8);
static_assert(offsetof(sgu_step_op, handle) == 16);
static_assert(offsetof(sgu_step_op, payload_bytes) == 40);
static_assert(offsetof(sgu_step_op, result) == 56);
static_assert(offsetof(sgu_step_op, reserved) == 64);
static_assert(sizeof(sgu_step) == 696 && alignof(sgu_step) == 8);
static_assert(offsetof(sgu_step, count) == 104);
static_assert(offsetof(sgu_step, ops) == 120);
static_assert(_IOC_TYPE(SGU_IOC_STEP) == 0xb7 && _IOC_NR(SGU_IOC_STEP) == 0x52 &&
              _IOC_SIZE(SGU_IOC_STEP) == 696 && _IOC_DIR(SGU_IOC_STEP) == (_IOC_READ | _IOC_WRITE));

namespace {
using namespace strix::test::gpu_queue;
using namespace strix::transport;

enum class Import { rejected, preflight, installed, foreign, unknown };
void check_import(Import mode) {
    Endpoint fake;
    unsigned imports = 0, queries = 0;
    fake.io.ioctl_call = [&](unsigned long cmd, void* arg) -> GpuQueueSyscall {
        if (cmd == SGU_IOC_IMPORT) {
            ++imports;
            return {-1, mode == Import::rejected ? EINVAL : EFAULT};
        }
        auto rc = fake.side.ioctl(cmd, arg);
        if (cmd == SGU_IOC_QUERY && ++queries > 1) {
            auto& query = *static_cast<sgu_query*>(arg);
            if (mode == Import::unknown) return {-1, EIO};
            if (mode == Import::installed) {
                query.state = SGU_STATE_FAILED;
                query.fence.import_generation = 1;
            }
            if (mode == Import::foreign) ++query.fence.device_instance[0];
        }
        return rc;
    };
    LinuxGpuQueue q(fake.io, fake.expected);
    auto pool = fake.pool();
    unsigned checks = 0;
    if (mode == Import::preflight) pool.require_current = [&] {
        if (++checks > 1) throw std::runtime_error("preflight failed");
    };
    std::weak_ptr<void> owner = pool.lifetime;
    bool caught = false;
    try { q.import_pool(std::move(pool), 1, 5); }
    catch (const std::runtime_error&) { caught = true; }
    require(caught && q.failed(), "failed IMPORT did not poison queue");
    const bool clear = mode == Import::rejected || mode == Import::preflight;
    require(imports == (mode == Import::preflight ? 0U : 1U), "IMPORT replayed or skipped");
    require(queries == 1 + imports, "missing same-FD state query");
    require(q.release() == clear && owner.expired() == clear, "IMPORT ownership decision");
}

// Uncertain imports deliberately keep their owners until process death.
void check_quarantine() {
    const auto pid = ::fork();
    require(pid >= 0, "fork");
    if (pid == 0) {
        try {
            for (auto mode : {Import::installed, Import::foreign, Import::unknown}) check_import(mode);
        } catch (...) { ::_exit(1); }
        ::_exit(0);
    }
    int status{};
    require(::waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0,
            "ambiguous import was released");
}

enum class Error { terminal, short_batches, payload, tx, cursor, foreign, incomplete, changed_status, wrong_handle, empty };
void check_terminal(bool lean, Error fault) {
    Endpoint fake;
    fake.expected.lean = lean;
    LinuxGpuQueue q(fake.io, fake.expected);
    q.import_pool(fake.pool(), 1, 5);
    q.arm();
    const auto direction = fault == Error::tx ? SGU_DIRECTION_TX : SGU_DIRECTION_RX;
    const auto op = q.prepare(direction, 0, 1, 331840, SGU_TERMINAL_HEADER_BYTES);
    if (direction == SGU_DIRECTION_TX) q.gpu_produced(op);
    require(q.submit(op), "submit stalled");
    fake.side.complete(fake.side.ops.at(op.handle), true);
    auto& events = fake.side.events;
    require(events.size() == 2 && events.front().total_frames == 83 && events.back().first_frame == 64,
            "expected 83 frames in two batches");
    switch (fault) {
    case Error::short_batches: {
        auto first = events.front();
        first.count = 7;
        auto& second = events.front();
        second.first_frame = first.count;
        second.count -= first.count;
        for (std::uint32_t n = 0; n < SGU_EVENT_BATCH; ++n) {
            if (n >= first.count) first.frames[n] = {};
            second.frames[n] = n < second.count ? second.frames[n + first.count] : sgu_frame_result{};
        }
        events.push_front(first);
        break;
    }
    case Error::payload:
        events.front().frames[0].error_flags = SGU_FRAME_ERROR_TERMINAL;
        events.back().frames[events.back().count - 1U].error_flags = 0;
        events.back().frames[events.back().count - 2U].error_flags = SGU_FRAME_ERROR_TERMINAL;
        break;
    case Error::tx: break;
    case Error::cursor: ++events.back().first_frame; break;
    case Error::foreign: ++events.back().fence.import_generation; break;
    case Error::wrong_handle: ++events.back().handle; break;
    case Error::incomplete: events.pop_back(); break;
    case Error::changed_status: events.back().status = SGU_EVENT_COMPLETE; break;
    case Error::empty: events.back().count = 0; break;
    case Error::terminal: break;
    }
    bool named = false, failed = false;
    try { (void)q.poll(); }
    catch (const GpuQueueTerminalMismatch&) { named = true; }
    catch (const std::runtime_error&) { failed = true; }
    const bool mismatch = fault == Error::terminal || fault == Error::short_batches;
    require(q.failed() && (mismatch ? named : failed), "misclassified failed EVENT");
    if (fault == Error::tx) require(events.size() == 1, "scanned a TX failure for RX diagnostics");
    require(q.release(), "failed EVENT cleanup");
}

enum class StepFault { none, eagain_non_submit, bad_fence, bad_completed, bad_frames, dirty_tail };
void check_batch_step_safety(StepFault fault) {
    Endpoint fake;
    fake.side.support_batch_step = true;
    unsigned step_calls = 0;
    const auto base_ioctl = fake.io.ioctl_call;
    fake.io.ioctl_call = [&](unsigned long cmd, void* arg) -> GpuQueueSyscall {
        auto rc = base_ioctl(cmd, arg);
        if (cmd != SGU_IOC_STEP) return rc;
        ++step_calls;
        auto& s = *static_cast<sgu_step*>(arg);
        switch (fault) {
        case StepFault::none: break;
        case StepFault::eagain_non_submit:
            s.completed = 0;
            return {-1, EAGAIN};
        case StepFault::bad_fence:
            ++s.fence.import_generation;
            break;
        case StepFault::bad_completed:
            --s.completed;
            break;
        case StepFault::bad_frames:
            ++s.ops[s.count - 1U].queued_frames;
            break;
        case StepFault::dirty_tail:
            s.ops[s.count].reserved = 1;
            break;
        }
        return rc;
    };
    fake.io.ioctl_owned = fake.io.ioctl_call;
    LinuxGpuQueue q(fake.io, fake.expected);
    require(q.batch_step_supported(), "SGU_CAP_BATCH_STEP not detected");
    q.import_pool(fake.pool(), 1, 5);
    q.arm();
    // Prepare, submit, complete, consume RX slot 0, then coalesce RETIRE(slot 0) + PREPARE/SUBMIT(slot 0) in 1 step.
    const auto first = q.prepare(SGU_DIRECTION_RX, 0, 1, 4096, SGU_TERMINAL_HEADER_BYTES);
    require(q.submit(first), "initial submit");
    fake.side.complete(fake.side.ops.at(first.handle), false);
    const auto done = q.poll();
    require(done && done->operation == first, "initial completion");
    q.gpu_consumed(first);

    GpuQueueStepBatch batch;
    batch.push_retire(first);
    batch.push_prepare_submit(SGU_DIRECTION_RX, 0, 2, 4096, SGU_TERMINAL_HEADER_BYTES);
    if (fault == StepFault::none) {
        const auto res = q.execute_step(batch, {});
        require(res.used_batch_ioctl && step_calls == 1U && res.prepared_count == 1U && res.operations[0].sequence == 2U,
                "same-slot RETIRE + PREPARE_SLOT + SUBMIT failed to coalesce into 1 SGU_IOC_STEP");
        require(!q.failed() && q.release(), "clean batch step release");
    } else {
        bool caught = false;
        try { (void)q.execute_step(batch, {}); }
        catch (const std::runtime_error&) { caught = true; }
        require(caught && q.failed(), "malformed SGU_IOC_STEP reply did not poison queue");
        require(q.release(), "poisoned SGU_IOC_STEP cleanup");
    }
}
} // namespace

int main() try {
    check_import(Import::rejected);
    check_import(Import::preflight);
    check_quarantine();
    for (bool lean : {false, true})
        for (auto fault : {Error::terminal, Error::short_batches, Error::payload, Error::tx,
                           Error::foreign, Error::cursor, Error::incomplete, Error::changed_status,
                           Error::wrong_handle, Error::empty})
            check_terminal(lean, fault);
    for (auto fault : {StepFault::none, StepFault::eagain_non_submit, StepFault::bad_fence,
                       StepFault::bad_completed, StepFault::bad_frames, StepFault::dirty_tail})
        check_batch_step_safety(fault);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
