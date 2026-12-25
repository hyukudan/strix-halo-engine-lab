// Focused host unit tests for HipExecutor's hipGraph capture/rebind/replay/fallback state machine,
// multi-ticket pipelining, UMA direct descriptor fast path, validation, and STRIX_HIP_PROGRAM_GRAPH rollback.
#include "exec/executor_hip_binding.hpp"

#include <array>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace strix::exec;
namespace session = strix::session;
using hip_detail::GraphAction;
using hip_detail::HipExecutorCore;
using hip_detail::HipGraphBinding;
using hip_detail::Staging;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    if (_putenv_s(name, value ? value : "") != 0) throw std::runtime_error("failed to set env var");
#else
    if (value) {
        if (setenv(name, value, 1) != 0) throw std::runtime_error("failed to set env var");
    } else {
        if (unsetenv(name) != 0) throw std::runtime_error("failed to unset env var");
    }
#endif
}

struct ScopedEnv {
    std::string name;
    bool had_prev = false;
    std::string prev;

    ScopedEnv(const char* n, const char* value) : name(n) {
        if (const char* cur = strix::envcfg::lookup_unrecorded(n)) {
            had_prev = true;
            prev = cur;
        }
        set_env_var(name.c_str(), value);
    }

    ~ScopedEnv() {
        set_env_var(name.c_str(), had_prev ? prev.c_str() : nullptr);
    }
};

struct MockOps {
    struct GraphExec {
        std::uint64_t id = 0;
        std::vector<std::byte> captured_args;
        bool operator==(const GraphExec&) const = default;
    };
    struct Event {
        bool ready = true;
        std::uint64_t seq = 0;
    };

    session::StepReplayBlock desc{};
    PrefillChunkDesc prefill_chunk_desc{};
    HipStepOut out[hip_detail::max_rows]{};
    bool enable_uma_direct = false;

    bool fail_capture = false;
    bool fail_rebind = false;
    bool throw_on_launch = false;
    bool events_start_ready = true;
    std::size_t fail_allocate_slot_at = std::numeric_limits<std::size_t>::max();
    bool fail_after_staging_alloc = false;

    std::uint64_t next_graph_id = 1;
    std::uint64_t next_event_seq = 1;
    std::size_t allocate_slot_calls = 0;
    std::uint64_t h2d_copies = 0;
    std::uint64_t d2h_copies = 0;
    std::uint64_t eager_launches = 0;
    std::uint64_t error_checks = 0;
    std::uint64_t graph_launches = 0;
    std::uint64_t graphs_alive = 0;
    std::uint64_t slots_alive = 0;
    std::uint64_t stream_syncs = 0;
    std::uint64_t unsynced_graph_mutations = 0;
    bool stream_dirty = false;
    bool synced_before_destroy = false;

    [[nodiscard]] session::StepReplayBlock* descriptor() noexcept { return &desc; }
    [[nodiscard]] session::StepReplayBlock* uma_direct_descriptor() noexcept {
        return enable_uma_direct ? &desc : nullptr;
    }
    [[nodiscard]] PrefillChunkDesc* prefill_chunk_descriptor() noexcept { return &prefill_chunk_desc; }
    [[nodiscard]] PrefillChunkDesc* uma_direct_prefill_chunk() noexcept {
        return enable_uma_direct ? &prefill_chunk_desc : nullptr;
    }
    [[nodiscard]] HipStepOut* output() noexcept { return out; }

    template <class Slot>
    void allocate_slot(Slot& slot) {
        const std::size_t idx = allocate_slot_calls++;
        if (idx == fail_allocate_slot_at && !fail_after_staging_alloc) {
            throw std::runtime_error("mock slot allocation failure");
        }
        slot.staging = new Staging{};
        slot.done = Event{events_start_ready, 0};
        ++slots_alive;
        if (idx == fail_allocate_slot_at && fail_after_staging_alloc) {
            throw std::runtime_error("mock slot event creation failure");
        }
    }

    template <class Slot>
    void destroy_slot(Slot& slot) noexcept {
        if (slot.staging) {
            delete slot.staging;
            slot.staging = nullptr;
            --slots_alive;
        }
    }

    void sync_streams() noexcept {
        ++stream_syncs;
        stream_dirty = false;
        if (graphs_alive > 0 || slots_alive > 0) synced_before_destroy = true;
    }

    void destroy_graph(GraphExec& exec) noexcept {
        if (exec.id != 0U) {
            if (stream_dirty) ++unsynced_graph_mutations;
            exec.id = 0U;
            exec.captured_args.clear();
            --graphs_alive;
        }
    }

    void copy_h2d(void* dst, const void* src, std::size_t bytes) {
        std::memcpy(dst, src, bytes);
        ++h2d_copies;
    }

    void copy_d2h(void* dst, const void* src, std::size_t bytes) {
        std::memcpy(dst, src, bytes);
        ++d2h_copies;
    }

    void launch_bound(const Program& program, std::size_t index, HipNodeKind kind) {
        if (throw_on_launch) throw std::runtime_error("mock launch failure");
        ++eager_launches;
        if (kind == HipNodeKind::kernel) {
            const auto& launch = program.launches[index];
            launch.fn(std::span(program.args).subspan(launch.args_offset, launch.args_bytes), launch.grid, this);
        }
    }

    void check_launch_errors() { ++error_checks; }

    bool capture_and_install(const Program& program, const HipProgramBinding& binding, bool rebind,
                             GraphExec& exec, HipGraphStats& stats) {
        if (fail_capture) return false;
        std::size_t kernels = 0, copies = 0, memsets = 0;
        hip_detail::count_binding_kinds(program, binding, kernels, copies, memsets);
        if (rebind && exec.id != 0U) {
            if (stream_dirty) ++unsynced_graph_mutations;
            if (!fail_rebind) {
                exec.captured_args = program.args;
                ++stats.rebinds;
                stats.nodes = program.launches.size();
                stats.kernels = kernels;
                stats.copies = copies;
                stats.memsets = memsets;
                return true;
            }
            destroy_graph(exec);
        }
        exec.id = next_graph_id++;
        exec.captured_args = program.args;
        ++graphs_alive;
        ++stats.instantiations;
        stats.nodes = program.launches.size();
        stats.kernels = kernels;
        stats.copies = copies;
        stats.memsets = memsets;
        return true;
    }

    void launch_graph(GraphExec& exec) {
        if (throw_on_launch) throw std::runtime_error("mock graph launch failure");
        ++graph_launches;
        if (!events_start_ready) stream_dirty = true;
        // Simulate indirect device execution reading from desc and captured arg scalar.
        std::uint32_t bias = 0;
        if (exec.captured_args.size() >= sizeof(std::uint32_t)) {
            std::memcpy(&bias, exec.captured_args.data(), sizeof(bias));
        }
        for (std::uint32_t r = 0; r < desc.header.rows; ++r) {
            out[r].id = desc.rows[r].input.token + desc.rows[r].input.position + bias;
            out[r].top1 = 1.0F;
            out[r].top2 = 0.5F;
            out[r].status = 0U;
        }
    }

    void record_event(Event& event) {
        event.seq = next_event_seq++;
        event.ready = events_start_ready;
    }

    void query_event(Event& event, bool& ready) { ready = event.ready; }
    void wait_event(Event& event) { event.ready = true; }
};

void mock_kernel_thunk(std::span<const std::byte> args, const Grid&, void* ctx) {
    auto& ops = *static_cast<MockOps*>(ctx);
    std::uint32_t bias = 0;
    if (args.size() >= sizeof(std::uint32_t)) std::memcpy(&bias, args.data(), sizeof(bias));
    for (std::uint32_t r = 0; r < ops.desc.header.rows; ++r) {
        ops.out[r].id = ops.desc.rows[r].input.token + ops.desc.rows[r].input.position + bias;
        ops.out[r].top1 = 1.0F;
        ops.out[r].top2 = 0.5F;
        ops.out[r].status = 0U;
    }
}

Program make_program(std::uint32_t bias, std::uint32_t rows = 1U, bool capturable = true) {
    Program p{};
    p.key.rows = rows;
    p.descriptor.rows = rows;
    p.identity = 100U;
    p.capturable = capturable;
    p.args.resize(sizeof(bias));
    std::memcpy(p.args.data(), &bias, sizeof(bias));
    BoundLaunch l{};
    l.fn = &mock_kernel_thunk;
    l.args_offset = 0;
    l.args_bytes = sizeof(bias);
    l.identity = "mock-kernel";
    l.capturable = capturable;
    p.launches.push_back(l);
    return p;
}

HipStepIn make_input(std::array<session::StepReplayRow, 2>& storage, std::uint32_t rows,
                     std::uint32_t token, std::uint32_t pos, std::uint32_t step = 0) {
    for (std::uint32_t r = 0; r < rows; ++r) {
        storage[r] = {};
        storage[r].input = {pos + r, token + r};
        storage[r].flags = session::step_replay_valid;
    }
    return {std::span(storage.data(), rows), 0U, step, 0U};
}

void test_capture_replay_rebind_invalidation() {
    MockOps ops;
    {
        HipExecutorCore<MockOps> exec(ops, /*enable_replay=*/true);
        require(exec.graph_replay_enabled(), "replay should default ON");

        Program p = make_program(10U);
        std::array<session::StepReplayRow, 2> row_buf{};
        HipStepOut out{};

        // Submit 1: captures and launches graph.
        const auto t1 = exec.submit(p, make_input(row_buf, 1U, 3U, 5U, 0U), {});
        exec.wait(t1, std::span(&out, 1U));
        require(out.id == 18U, "step 1 graph output mismatch");
        auto st = exec.graph_stats(p.key);
        require(st.captures == 1 && st.instantiations == 1 && st.rebinds == 0 && st.replays == 1 &&
                st.eager_fallbacks == 0 && st.nodes == 1 && st.kernels == 1,
                "first submit must capture and replay once");

        // Submit 2: replays without recapturing.
        const auto t2 = exec.submit(p, make_input(row_buf, 1U, 7U, 6U, 1U), {});
        exec.wait(t2, std::span(&out, 1U));
        require(out.id == 23U, "step 2 graph output mismatch");
        st = exec.graph_stats(p.key);
        require(st.captures == 1 && st.instantiations == 1 && st.replays == 2 && ops.eager_launches == 0,
                "second submit must replay cached graph");

        // Layout invalidation with unchanged args reuses executable without rebind or recapture.
        exec.invalidate(1U);
        const auto t3 = exec.submit(p, make_input(row_buf, 1U, 9U, 7U, 2U), {});
        exec.wait(t3, std::span(&out, 1U));
        require(out.id == 26U, "step 3 stable invalidation output mismatch");
        st = exec.graph_stats(p.key);
        require(st.captures == 1 && st.instantiations == 1 && st.rebinds == 0 && st.replays == 3,
                "stable args across layout epoch must reuse executable");

        // Moved args across layout epoch triggers in-place rebind without full re-instantiation.
        Program moved = p;
        moved.identity = 101U;
        const std::uint32_t new_bias = 40U;
        std::memcpy(moved.args.data(), &new_bias, sizeof(new_bias));
        exec.invalidate(2U);
        const auto t4 = exec.submit(moved, make_input(row_buf, 1U, 2U, 3U, 3U), {});
        exec.wait(t4, std::span(&out, 1U));
        require(out.id == 45U, "step 4 rebound output mismatch");
        st = exec.graph_stats(moved.key);
        require(st.captures == 2 && st.instantiations == 1 && st.rebinds == 1 && st.replays == 4,
                "moved args must rebind in place without re-instantiating");

        // Failed in-place rebind cleanly falls back to re-instantiation.
        ops.fail_rebind = true;
        const std::uint32_t third_bias = 50U;
        std::memcpy(moved.args.data(), &third_bias, sizeof(third_bias));
        exec.invalidate(3U);
        const auto t5 = exec.submit(moved, make_input(row_buf, 1U, 1U, 1U, 4U), {});
        exec.wait(t5, std::span(&out, 1U));
        require(out.id == 52U, "step 5 fallback instantiate output mismatch");
        st = exec.graph_stats(moved.key);
        require(st.captures == 3 && st.instantiations == 2 && st.rebinds == 1 && st.replays == 5,
                "failed rebind must re-instantiate cleanly");
        ops.fail_rebind = false;

        // Grid change forces full recapture.
        Program reshaped = moved;
        reshaped.launches.front().grid.blocks[0] = 4U;
        exec.invalidate(4U);
        const auto t6 = exec.submit(reshaped, make_input(row_buf, 1U, 1U, 2U, 5U), {});
        exec.wait(t6, std::span(&out, 1U));
        st = exec.graph_stats(reshaped.key);
        require(st.captures == 4 && st.instantiations == 3 && st.replays == 6,
                "grid change must trigger full recapture");
    }
    require(ops.synced_before_destroy && ops.graphs_alive == 0 && ops.slots_alive == 0,
            "destructor must sync streams and release all graphs and staging slots");
}

void test_mixed_node_kinds_and_validation() {
    MockOps ops;
    HipExecutorCore<MockOps> exec(ops, true);
    int src_mem = 1, dst_mem = 0;

    Program p = make_program(5U);
    HipCopyArgs copy_args{&dst_mem, &src_mem, sizeof(int)};
    HipMemsetArgs memset_args{&dst_mem, sizeof(int), 0};
    const auto copy_off = static_cast<std::uint32_t>(p.args.size());
    p.args.resize(copy_off + sizeof(copy_args));
    std::memcpy(p.args.data() + copy_off, &copy_args, sizeof(copy_args));
    const auto memset_off = static_cast<std::uint32_t>(p.args.size());
    p.args.resize(memset_off + sizeof(memset_args));
    std::memcpy(p.args.data() + memset_off, &memset_args, sizeof(memset_args));

    BoundLaunch copy_l{};
    copy_l.args_offset = copy_off;
    copy_l.args_bytes = sizeof(copy_args);
    BoundLaunch memset_l{};
    memset_l.args_offset = memset_off;
    memset_l.args_bytes = sizeof(memset_args);
    p.launches.push_back(copy_l);
    p.launches.push_back(memset_l);

    HipProgramBinding binding{};
    binding.nodes = {{HipNodeKind::kernel, {}}, {HipNodeKind::copy_d2d, {}}, {HipNodeKind::memset, {}}};

    std::array<session::StepReplayRow, 2> row_buf{};
    HipStepOut out{};
    exec.wait(exec.submit(p, make_input(row_buf, 1U, 4U, 2U), binding), std::span(&out, 1U));
    const auto st = exec.graph_stats(p.key);
    require(st.nodes == 3 && st.kernels == 1 && st.copies == 1 && st.memsets == 1,
            "mixed node binding counts mismatch");

    // Reject D2H node without poisoning executor state.
    HipProgramBinding bad_binding = binding;
    bad_binding.nodes.back().kind = HipNodeKind::copy_d2h_pinned;
    bool rejected = false;
    try {
        (void)exec.submit(p, make_input(row_buf, 1U, 4U, 2U), bad_binding);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "copy_d2h_pinned must be rejected");

    // Executor remains healthy after validation rejection.
    exec.wait(exec.submit(p, make_input(row_buf, 1U, 4U, 2U), binding), std::span(&out, 1U));
    require(out.id == 11U, "executor must remain usable after validation error");
}

void test_fallback_noncapturable_and_rollback_env() {
    // 1. Capture decline falls back to eager and stays eager until invalidate().
    {
        MockOps ops;
        ops.fail_capture = true;
        HipExecutorCore<MockOps> exec(ops, true);
        Program p = make_program(7U);
        std::array<session::StepReplayRow, 2> row_buf{};
        HipStepOut out{};

        exec.wait(exec.submit(p, make_input(row_buf, 1U, 1U, 2U), {}), std::span(&out, 1U));
        require(out.id == 10U, "eager fallback output mismatch");
        auto st = exec.graph_stats(p.key);
        require(st.captures == 1 && st.instantiations == 0 && st.replays == 0 && st.eager_fallbacks == 1 &&
                ops.error_checks == 1,
                "capture decline must execute eagerly with single error check");

        // Second submit stays eager without retrying capture.
        exec.wait(exec.submit(p, make_input(row_buf, 1U, 2U, 3U), {}), std::span(&out, 1U));
        st = exec.graph_stats(p.key);
        require(st.captures == 1 && st.eager_fallbacks == 2, "declined capture must stay eager until invalidated");

        // After invalidate() and capture recovery, capture succeeds.
        ops.fail_capture = false;
        exec.invalidate(1U);
        exec.wait(exec.submit(p, make_input(row_buf, 1U, 2U, 3U), {}), std::span(&out, 1U));
        st = exec.graph_stats(p.key);
        require(st.captures == 2 && st.instantiations == 1 && st.replays == 1,
                "invalidate() must permit capture retry");
    }

    // 2. Non-capturable program or tap stays eager.
    {
        MockOps ops;
        HipExecutorCore<MockOps> exec(ops, true);
        Program noncap = make_program(3U, 1U, /*capturable=*/false);
        std::array<session::StepReplayRow, 2> row_buf{};
        HipStepOut out{};
        exec.wait(exec.submit(noncap, make_input(row_buf, 1U, 2U, 4U), {}), std::span(&out, 1U));
        const auto st = exec.graph_stats(noncap.key);
        require(st.captures == 0 && st.replays == 0 && st.eager_fallbacks == 1,
                "non-capturable program must stay eager");

        Program tapped = make_program(3U, 1U, true);
        tapped.key.tap = true;
        exec.wait(exec.submit(tapped, make_input(row_buf, 1U, 2U, 4U), {}), std::span(&out, 1U));
        const auto st2 = exec.graph_stats(tapped.key);
        require(st2.captures == 0 && st2.replays == 0 && st2.eager_fallbacks == 1,
                "tapped program must stay eager");
    }

    // 3. Rollback flag STRIX_HIP_PROGRAM_GRAPH=0 disables graph capture globally.
    {
        ScopedEnv rollback("STRIX_HIP_PROGRAM_GRAPH", "0");
        MockOps ops;
        HipExecutorCore<MockOps> exec(ops, /*enable_replay=*/true);
        require(!exec.graph_replay_enabled(), "STRIX_HIP_PROGRAM_GRAPH=0 must disable graph replay");
        Program p = make_program(11U);
        std::array<session::StepReplayRow, 2> row_buf{};
        HipStepOut out{};
        exec.wait(exec.submit(p, make_input(row_buf, 1U, 3U, 4U), {}), std::span(&out, 1U));
        const auto st = exec.graph_stats(p.key);
        require(st.captures == 0 && st.instantiations == 0 && st.replays == 0 && st.eager_fallbacks == 1,
                "rollback flag must force eager execution");
    }
}

void test_multi_ticket_pipelining_and_uma_direct() {
    MockOps ops;
    ops.enable_uma_direct = true;
    ops.events_start_ready = false;
    HipExecutorCore<MockOps> exec(ops, true);
    Program p = make_program(100U);
    std::array<session::StepReplayRow, 2> row_buf{};

    // Submit 8 pipelined tickets without retiring.
    // Ticket 0 uses UMA direct descriptor write (in_flight == 0); tickets 1..7 use stream-ordered copy_h2d!
    std::vector<HipTicket> tickets;
    for (std::uint32_t i = 0; i < hip_detail::max_tickets; ++i) {
        tickets.push_back(exec.submit(p, make_input(row_buf, 1U, i, 10U, i), {}));
    }
    require(exec.in_flight_tickets() == hip_detail::max_tickets, "expected 8 in-flight tickets");
    require(exec.uma_direct_uploads() == 1U && ops.h2d_copies == hip_detail::max_tickets - 1U,
            "only idle first ticket may use UMA direct upload; pipelined tickets must use stream-ordered copy_h2d");

    // 9th ticket must fail when all 8 slots are occupied.
    bool full_rejected = false;
    try {
        (void)exec.submit(p, make_input(row_buf, 1U, 99U, 10U), {});
    } catch (const std::runtime_error&) {
        full_rejected = true;
    }
    require(full_rejected, "9th concurrent ticket must be rejected");

    // poll() returns false while event is not ready, and does not retire.
    HipStepOut out{};
    require(!exec.poll(tickets.front(), std::span(&out, 1U)), "unready ticket must poll false");
    require(exec.in_flight_tickets() == hip_detail::max_tickets, "unready poll must not retire ticket");

    // Invalid ticket and wrong span length are rejected immediately before waiting.
    bool bad_ticket = false;
    try {
        (void)exec.poll(HipTicket{9999U}, std::span(&out, 1U));
    } catch (const std::invalid_argument&) {
        bad_ticket = true;
    }
    require(bad_ticket, "unknown ticket must throw invalid_argument");

    std::array<HipStepOut, 2> wrong_span{};
    bool bad_span = false;
    try {
        exec.wait(tickets.front(), wrong_span);
    } catch (const std::invalid_argument&) {
        bad_span = true;
    }
    require(bad_span, "mismatched output span must throw invalid_argument");

    // Retire all 8 tickets via wait() and verify each ticket preserved its own staged output.
    for (std::uint32_t i = 0; i < hip_detail::max_tickets; ++i) {
        exec.wait(tickets[i], std::span(&out, 1U));
        require(out.id == 100U + i + 10U, "pipelined ticket staged output mismatch");
    }
    require(exec.in_flight_tickets() == 0U, "all tickets must be retired");

    // Next idle submit uses UMA direct upload again.
    const auto t_next = exec.submit(p, make_input(row_buf, 1U, 5U, 1U), {});
    exec.wait(t_next, std::span(&out, 1U));
    require(exec.uma_direct_uploads() == 2U, "idle submit after draining must reuse UMA direct path");
}

void test_submission_error_latches_failed() {
    MockOps ops;
    ops.throw_on_launch = true;
    HipExecutorCore<MockOps> exec(ops, false);
    Program p = make_program(1U);
    std::array<session::StepReplayRow, 2> row_buf{};

    bool threw = false;
    try {
        (void)exec.submit(p, make_input(row_buf, 1U, 1U, 1U), {});
    } catch (const std::runtime_error&) {
        threw = true;
    }
    require(threw, "launch failure must propagate");

    ops.throw_on_launch = false;
    bool latched = false;
    try {
        (void)exec.submit(p, make_input(row_buf, 1U, 1U, 1U), {});
    } catch (const std::runtime_error&) {
        latched = true;
    }
    require(latched, "unresolved submission error must latch failed state");
}

void test_binding_value_equality_and_aba_safety() {
    Program p = make_program(12U);
    HipGraphBinding gb;
    HipProgramBinding b{};
    b.nodes = {{HipNodeKind::kernel, {}}};
    gb.remember(p, 0U, true, b);

    // Equal binding at a different address (e.g., temporary/defaulted HipProgramBinding) must match and replay.
    HipProgramBinding b_copy = b;
    require(&b_copy != &b, "test requires distinct addresses");
    require(gb.matches(p, 0U, b_copy), "equal binding at different address must match by value");
    require(gb.select(p, 0U, b_copy) == GraphAction::replay, "equal binding at different address must replay");

    // Different binding at the SAME address (stack slot reuse / ABA) must NOT match and must recapture.
    b.nodes.push_back({HipNodeKind::kernel, {}});
    require(!gb.matches(p, 0U, b), "mutated binding at same address must not ABA-match");
    require(gb.select(p, 0U, b) == GraphAction::capture, "mutated binding at same address must force capture");

    // End-to-end through HipExecutorCore: same-address binding change triggers validation and recapture.
    MockOps ops;
    HipExecutorCore<MockOps> exec(ops, true);
    std::array<session::StepReplayRow, 2> row_buf{};
    HipStepOut out{};

    HipProgramBinding live_binding{}; // empty nodes (implicit single kernel)
    exec.wait(exec.submit(p, make_input(row_buf, 1U, 1U, 2U), live_binding), std::span(&out, 1U));
    require(exec.graph_stats(p.key).captures == 1U, "initial capture expected");

    // Temporary default binding at another address replays without recapturing.
    exec.wait(exec.submit(p, make_input(row_buf, 1U, 2U, 3U), HipProgramBinding{}), std::span(&out, 1U));
    require(exec.graph_stats(p.key).captures == 1U && exec.graph_stats(p.key).replays == 2U,
            "temporary empty binding must replay cached graph");

    // Mutate live_binding at the exact same address to an explicit node list -> must recapture, not ABA-match.
    live_binding.nodes = {{HipNodeKind::kernel, {}}};
    exec.wait(exec.submit(p, make_input(row_buf, 1U, 3U, 4U), live_binding), std::span(&out, 1U));
    require(exec.graph_stats(p.key).captures == 2U && exec.graph_stats(p.key).instantiations == 2U,
            "same-address different binding must recapture instead of ABA-aliasing");

    // Mutate live_binding at the exact same address to invalid node count -> must re-validate and reject.
    live_binding.nodes.push_back({HipNodeKind::kernel, {}});
    bool rejected = false;
    try {
        (void)exec.submit(p, make_input(row_buf, 1U, 4U, 5U), live_binding);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "same-address invalid binding must not bypass validation via ABA");
}

void test_pipelined_rebind_and_recapture_sync_streams() {
    MockOps ops;
    ops.events_start_ready = false;
    HipExecutorCore<MockOps> exec(ops, true);
    Program p = make_program(10U, 1U);
    std::array<session::StepReplayRow, 2> row_buf{};

    // Ticket 1: initial capture of rows=1 graph (in_flight == 0 -> no sync needed).
    const auto t1 = exec.submit(p, make_input(row_buf, 1U, 1U, 0U, 0U), {});
    require(exec.in_flight_tickets() == 1U && ops.stream_syncs == 0U, "initial idle capture must not sync");

    // Ticket 2: initial capture of a DIFFERENT ProgramKey (rows=2, cached.exec is empty) while in_flight > 0.
    // No existing executable is modified or destroyed, so no sync is needed.
    Program p2 = make_program(20U, 2U);
    const auto t2 = exec.submit(p2, make_input(row_buf, 2U, 1U, 0U, 1U), {});
    require(exec.in_flight_tickets() == 2U && ops.stream_syncs == 0U && ops.unsynced_graph_mutations == 0U,
            "fresh capture for distinct key must not sync or mutate in-flight graph");

    // Ticket 3: pipelined in-place rebind of rows=1 graph while t1 is still in flight -> must sync_streams() first!
    Program moved = p;
    moved.identity = 200U;
    const std::uint32_t new_bias = 30U;
    std::memcpy(moved.args.data(), &new_bias, sizeof(new_bias));
    exec.invalidate(1U);
    const auto t3 = exec.submit(moved, make_input(row_buf, 1U, 2U, 1U, 2U), {});
    require(ops.stream_syncs == 1U && ops.unsynced_graph_mutations == 0U,
            "pipelined rebind while in_flight > 0 must sync_streams before hipGraphExecUpdate");
    require(exec.graph_stats(p.key).rebinds == 1U, "expected in-place rebind");

    // Ticket 4: pipelined full recapture (destroy_graph) of rows=1 graph while tickets are in flight -> must sync!
    Program reshaped = moved;
    reshaped.launches.front().grid.blocks[0] = 2U;
    exec.invalidate(2U);
    const auto t4 = exec.submit(reshaped, make_input(row_buf, 1U, 3U, 2U, 3U), {});
    require(ops.stream_syncs == 2U && ops.unsynced_graph_mutations == 0U,
            "pipelined recapture while in_flight > 0 must sync_streams before hipGraphExecDestroy");
    require(exec.graph_stats(p.key).instantiations == 2U, "expected fresh instantiation after grid change");

    HipStepOut out1{};
    std::array<HipStepOut, 2> out2{};
    exec.wait(t1, std::span(&out1, 1U));
    require(out1.id == 11U, "t1 output mismatch");
    exec.wait(t2, out2);
    require(out2[0].id == 21U && out2[1].id == 23U, "t2 output mismatch");
    exec.wait(t3, std::span(&out1, 1U));
    require(out1.id == 33U, "t3 output mismatch");
    exec.wait(t4, std::span(&out1, 1U));
    require(out1.id == 35U, "t4 output mismatch");
    require(exec.in_flight_tickets() == 0U, "all pipelined tickets must retire");
}

void test_partial_slot_allocation_cleanup() {
    // Failure before staging allocation on slot 3 must free slots 0..2.
    {
        MockOps ops;
        ops.fail_allocate_slot_at = 3U;
        bool threw = false;
        try {
            HipExecutorCore<MockOps> exec(ops, true);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        require(threw, "mid-loop slot allocation failure must propagate");
        require(ops.slots_alive == 0U, "already-allocated slots 0..k-1 must be freed on ctor throw");
    }

    // Failure after staging allocation on slot 2 (simulating event creation throw) must free slots 0..2.
    {
        MockOps ops;
        ops.fail_allocate_slot_at = 2U;
        ops.fail_after_staging_alloc = true;
        bool threw = false;
        try {
            HipExecutorCore<MockOps> exec(ops, true);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        require(threw, "partial slot allocation failure must propagate");
        require(ops.slots_alive == 0U, "partially allocated slot k and slots 0..k-1 must be freed on ctor throw");
    }
}

void mock_prefill_chunk_thunk(std::span<const std::byte> args, const Grid&, void* ctx) {
    auto& ops = *static_cast<MockOps*>(ctx);
    std::uint32_t bias = 0;
    if (args.size() >= sizeof(std::uint32_t)) std::memcpy(&bias, args.data(), sizeof(bias));
    const auto& c = ops.prefill_chunk_desc;
    ops.out[0].id = c.pos0 + c.rows + c.window + c.slot + bias;
    ops.out[0].top1 = static_cast<float>(c.rows);
    ops.out[0].top2 = 0.0F;
    ops.out[0].status = 0U;
}

Program make_prefill_program(std::uint32_t bias, std::uint32_t rows) {
    Program p{};
    p.key.phase = Phase::prefill;
    p.key.rows = rows;
    p.descriptor.rows = rows;
    p.identity = 500U + rows;
    p.capturable = false;
    p.args.resize(sizeof(bias));
    std::memcpy(p.args.data(), &bias, sizeof(bias));
    BoundLaunch l{};
    l.fn = &mock_prefill_chunk_thunk;
    l.args_offset = 0;
    l.args_bytes = sizeof(bias);
    l.identity = "mock-prefill-chunk";
    l.rows = rows;
    l.capturable = false;
    p.launches.push_back(l);
    return p;
}

void test_tall_prefill_chunk_admission() {
    MockOps ops;
    ops.enable_uma_direct = true;
    HipExecutorCore<MockOps> exec(ops, /*enable_replay=*/true);
    const PrefillChunkLimits limits{.max_rows = 2048U, .max_context = 4096U, .max_slots = 4U};

    // Admit tall prefill chunks (64, 128, 512, 2048) and <= 32 chunks eagerly without hipGraph capture.
    std::uint32_t pos = 0;
    for (const std::uint32_t rows : {16U, 32U, 64U, 128U, 512U, 2048U}) {
        const Program p = make_prefill_program(7U, rows);
        const PrefillChunkDesc chunk{pos, rows, 256U, 2U};
        HipStepOut out{};
        const auto ticket = exec.submit_prefill_chunk(p, chunk, {}, limits);
        exec.wait(ticket, std::span(&out, 1U));
        require(out.id == pos + rows + 256U + 2U + 7U && out.top1 == static_cast<float>(rows),
                "tall HIP prefill chunk output mismatch");
        const auto st = exec.graph_stats(p.key);
        require(st.captures == 0 && st.instantiations == 0 && st.replays == 0 && st.eager_fallbacks == 1,
                "tall HIP prefill chunk must run eagerly without graph capture");
        pos += rows;
    }
    require(exec.uma_direct_uploads() == 6U, "idle tall prefill chunks must use UMA direct descriptor path");

    // Backward compatibility: legacy StepReplayBlock submit() still rejects > 32 rows.
    const Program tall = make_prefill_program(1U, 64U);
    std::array<session::StepReplayRow, 2> row_buf{};
    auto expects_invalid = [&](auto&& fn, const char* msg) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, msg);
    };
    expects_invalid([&] { (void)exec.submit(tall, make_input(row_buf, 1U, 1U, 0U), {}); },
                    "legacy StepReplayBlock submit() must still reject > 32 rows");

    // Explicit capacity and phase validation on submit_prefill_chunk.
    Program decode64 = make_program(1U, 64U, false);
    expects_invalid([&] { (void)exec.submit_prefill_chunk(decode64, {0U, 64U, 0U, 0U}, {}, limits); },
                    "decode program must be rejected by submit_prefill_chunk");
    expects_invalid([&] { (void)exec.submit_prefill_chunk(make_prefill_program(1U, 2049U), {0U, 2049U, 0U, 0U}, {}, limits); },
                    "prefill chunk exceeding max_rows capacity must be rejected");
    expects_invalid([&] { (void)exec.submit_prefill_chunk(tall, {0U, 128U, 0U, 0U}, {}, limits); },
                    "chunk rows exceeding compiled program width must be rejected");
    expects_invalid([&] { (void)exec.submit_prefill_chunk(tall, {4050U, 64U, 0U, 0U}, {}, limits); },
                    "chunk exceeding max_context must be rejected");
    expects_invalid([&] { (void)exec.submit_prefill_chunk(tall, {0U, 64U, 0U, 4U}, {}, limits); },
                    "chunk exceeding max_slots must be rejected");

    // Validation rejections must leave executor healthy for both decode (<= 32) and tall prefill.
    Program dec = make_program(10U, 1U, true);
    HipStepOut dec_out{};
    exec.wait(exec.submit(dec, make_input(row_buf, 1U, 3U, 5U), {}), std::span(&dec_out, 1U));
    require(dec_out.id == 18U, "executor must remain healthy for <= 32 decode after prefill validation errors");
}

} // namespace

int main() {
    try {
        test_capture_replay_rebind_invalidation();
        test_mixed_node_kinds_and_validation();
        test_fallback_noncapturable_and_rollback_env();
        test_multi_ticket_pipelining_and_uma_direct();
        test_submission_error_latches_failed();
        test_binding_value_equality_and_aba_safety();
        test_pipelined_rebind_and_recapture_sync_streams();
        test_partial_slot_allocation_cleanup();
        test_tall_prefill_chunk_admission();
        std::cout << "PASS exec_hip_graph: capture/replay/rebind, multi-ticket pipelining, UMA direct upload, rollback\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL exec_hip_graph: " << error.what() << '\n';
        return 1;
    }
}
