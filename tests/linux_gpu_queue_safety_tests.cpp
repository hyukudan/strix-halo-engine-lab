#include "dist_gpu_queue_fixture.hpp"

#include <sys/wait.h>
#include <unistd.h>
#include <cstdio>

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

enum class Error { terminal, cursor, foreign, incomplete, changed_status, wrong_handle, empty };
void check_terminal(bool lean, Error fault) {
    Endpoint fake;
    fake.expected.lean = lean;
    LinuxGpuQueue q(fake.io, fake.expected);
    q.import_pool(fake.pool(), 1, 5);
    q.arm();
    const auto op = q.prepare(SGU_DIRECTION_RX, 0, 1, 331840, SGU_TERMINAL_HEADER_BYTES);
    require(q.submit(op), "RX stalled");
    fake.side.complete(fake.side.ops.at(op.handle), true);
    auto& events = fake.side.events;
    require(events.size() == 2 && events.front().total_frames == 83 && events.back().first_frame == 64,
            "expected 83 frames in two batches");
    switch (fault) {
    case Error::cursor: ++events.back().first_frame; break;
    case Error::foreign: ++events.back().fence.import_generation; break;
    case Error::wrong_handle: ++events.back().handle; break;
    case Error::incomplete: events.pop_back(); break;
    case Error::changed_status: events.back().status = SGU_EVENT_COMPLETE; break;
    case Error::empty: events.back().count = 0; break;
    case Error::terminal: break;
    }
    bool named = false;
    try { (void)q.poll(); }
    catch (const GpuQueueTerminalMismatch&) { named = true; }
    catch (const std::runtime_error&) {}
    require(q.failed() && named == (fault == Error::terminal), "misclassified second-batch terminal");
    require(q.release(), "failed EVENT cleanup");
}
} // namespace

int main() try {
    check_import(Import::rejected);
    check_import(Import::preflight);
    check_quarantine();
    for (bool lean : {false, true})
        for (auto fault : {Error::terminal, Error::foreign, Error::cursor, Error::incomplete, Error::changed_status,
                           Error::wrong_handle, Error::empty})
            check_terminal(lean, fault);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
