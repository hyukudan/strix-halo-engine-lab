#define STRIX_COOP_CHANNEL_PROGRESS_ONLY
#include "../src/dist/cooperative_channel_hip.cpp"

#include <cstdint>
#include <cstdio>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace strix::dist::coop::detail;

struct FakeFrame {
    std::uint64_t ticket{};
    bool valid{true};
    bool async_send{true};
    bool async_reply{true};
};

using Machine = MultiTicketProgress<FakeFrame, 4U, std::uint64_t, std::uint64_t>;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct MockOps {
    std::uint64_t reserved{0};
    bool closed{false};
    bool cancel_flag{false};
    bool external_lost{false};
    bool replay_enabled{true};

    std::set<std::uint64_t> producers_ready;
    bool single_stream_producers{false};
    std::map<std::uint64_t, FakeFrame> frames;
    std::map<std::uint64_t, PollStatus> send_status;
    std::map<std::uint64_t, PollStatus> reply_status;
    std::set<std::uint64_t> fail_post_send;
    std::set<std::uint64_t> fail_post_reply;
    std::set<std::uint64_t> fail_replay;

    std::vector<std::string> wire_events;
    std::vector<std::uint64_t> replayed;
    std::vector<std::uint64_t> published;
    std::vector<std::string> link_loss_reasons;
    unsigned waiters_released{0};
    std::uint64_t max_concurrent_slots{0};
    std::set<unsigned> occupied_slots;

    void prepare(std::uint64_t ticket, FakeFrame frame = {}, bool ready = true) {
        frame.ticket = ticket;
        frames[ticket] = frame;
        if (ticket > reserved) reserved = ticket;
        if (ready) producers_ready.insert(ticket);
    }

    bool cancelled() const noexcept { return cancel_flag; }
    bool link_lost() const noexcept { return external_lost; }
    bool has_replay() const noexcept { return replay_enabled; }
    std::pair<std::uint64_t, bool> mailbox() const noexcept { return {reserved, closed}; }

    bool producer_ready(std::uint64_t ticket, unsigned) const noexcept {
        if (single_stream_producers) {
            if (ticket > reserved) return false;
            return ticket == 1U || (!published.empty() && published.back() >= ticket - 1U);
        }
        return producers_ready.contains(ticket);
    }
    FakeFrame read_frame(unsigned slot) const {
        for (const auto& [ticket, frame] : frames)
            if (ticket % 4U == slot && (!published.empty() ? ticket > published.back() : true)) return frame;
        throw std::logic_error("missing mock frame for slot");
    }
    void validate(const FakeFrame& frame, std::uint64_t ticket) const {
        if (!frame.valid || frame.ticket != ticket) throw std::runtime_error("invalid cooperative frame");
    }
    bool can_async_send(const FakeFrame& frame) const noexcept { return frame.async_send; }
    bool can_async_reply(const FakeFrame& frame) const noexcept { return frame.async_reply; }

    void post_send(std::uint64_t ticket, unsigned slot, const FakeFrame&) {
        require(!occupied_slots.contains(slot), "slot collision on post_send");
        occupied_slots.insert(slot);
        if (occupied_slots.size() > max_concurrent_slots) max_concurrent_slots = occupied_slots.size();
        wire_events.push_back("send:" + std::to_string(ticket));
        if (fail_post_send.contains(ticket)) throw std::runtime_error("send transport error");
    }
    PollStatus poll_send(std::uint64_t ticket, unsigned, const FakeFrame&) {
        const auto it = send_status.find(ticket);
        return it == send_status.end() ? PollStatus::ready : it->second;
    }
    bool post_reply(std::uint64_t ticket, unsigned, const FakeFrame& frame) {
        wire_events.push_back("reply:" + std::to_string(ticket));
        if (fail_post_reply.contains(ticket)) throw std::runtime_error("reply transport error");
        return frame.async_reply;
    }
    PollStatus poll_reply(std::uint64_t ticket, unsigned, const FakeFrame&) {
        const auto it = reply_status.find(ticket);
        return it == reply_status.end() ? PollStatus::pending : it->second;
    }
    void on_link_loss(const char* why) {
        link_loss_reasons.emplace_back(why ? why : "");
    }
    void release_waiters() { ++waiters_released; }
    void replay(std::uint64_t ticket, unsigned, const FakeFrame&) {
        if (fail_replay.contains(ticket)) throw std::runtime_error("fatal replay failure");
        replayed.push_back(ticket);
    }
    void publish(std::uint64_t ticket, unsigned slot) {
        occupied_slots.erase(slot);
        published.push_back(ticket);
    }
};

void test_pipelined_out_of_order_completion() {
    Machine machine(4U, 100U);
    MockOps ops;
    for (std::uint64_t t = 1; t <= 6; ++t) ops.prepare(t);

    std::uint64_t now = 10U;
    for (int i = 0; i < 6; ++i) (void)machine.step(ops, now++);
    require(machine.active_count() == 4U, "expected bounded depth=4 in flight");
    require(machine.count_stage(TicketStage::reply_pending) == 4U, "expected 4 pending replies");
    require(machine.next_admit() == 5U, "ticket 5 must wait for slot 1");
    require(ops.published.empty(), "no ticket should publish before completion");

    // Complete 3, 4, 2 out of order while 1 is still pending.
    ops.reply_status[3] = PollStatus::ready;
    ops.reply_status[4] = PollStatus::ready;
    ops.reply_status[2] = PollStatus::ready;
    auto res = machine.step(ops, now++);
    require(res.progressed && !res.done, "out-of-order completion must make progress");
    require(machine.count_stage(TicketStage::completed) == 3U, "expected 3 completed awaiting head");
    require(machine.count_stage(TicketStage::reply_pending) == 1U, "expected head ticket 1 still pending");
    require(ops.published.empty(), "strict ordered publication must hold 2,3,4 until 1 completes");
    require(machine.next_admit() == 5U, "slot 1 still occupied by ticket 1");

    // Complete ticket 1: 1, 2, 3, 4 must publish in strict order and admit ticket 5.
    ops.reply_status[1] = PollStatus::ready;
    res = machine.step(ops, now++);
    require(res.progressed && !res.done, "head completion must drain completed prefix");
    require((ops.published == std::vector<std::uint64_t>{1, 2, 3, 4}), "expected strict ordered publish 1..4");
    require(machine.next_admit() == 6U, "ticket 5 should be admitted into freed slot 1");

    // Admit ticket 6 and gracefully close mailbox; verify drain completes.
    ops.closed = true;
    (void)machine.step(ops, now++);
    require(machine.next_admit() == 7U && machine.active_count() == 2U, "tickets 5 and 6 should be in flight");
    ops.reply_status[5] = PollStatus::ready;
    ops.reply_status[6] = PollStatus::ready;
    res = machine.step(ops, now++);
    require(res.done && machine.empty(), "expected clean drain at shutdown");
    require((ops.published == std::vector<std::uint64_t>{1, 2, 3, 4, 5, 6}), "expected all 6 tickets published");

    const std::vector<std::string> expected_wire{
        "send:1", "reply:1", "send:2", "reply:2", "send:3", "reply:3",
        "send:4", "reply:4", "send:5", "reply:5", "send:6", "reply:6"};
    require(ops.wire_events == expected_wire, "wire order must strictly alternate send(t)/reply(t)");
    require(ops.max_concurrent_slots == 4U, "expected full 4-slot overlap");
}

void test_async_send_stage_and_wire_order() {
    Machine machine(4U, 50U);
    MockOps ops;
    ops.prepare(1);
    ops.prepare(2);
    ops.prepare(3);
    ops.send_status[2] = PollStatus::pending;

    (void)machine.step(ops, 10U); // admits 1 -> reply_pending
    (void)machine.step(ops, 11U); // admits 2 -> send_posted (blocked on send poll)
    require(machine.count_stage(TicketStage::reply_pending) == 1U, "ticket 1 should be reply_pending");
    require(machine.count_stage(TicketStage::send_posted) == 1U, "ticket 2 should stay in send_posted");
    require(machine.next_reply() == 2U && machine.next_admit() == 3U, "next_reply must trail next_admit");

    // Ticket 3 must NOT post send while ticket 2 hasn't posted reply yet, but ticket 1 CAN complete & publish.
    ops.reply_status[1] = PollStatus::ready;
    (void)machine.step(ops, 12U);
    require((ops.published == std::vector<std::uint64_t>{1}), "ticket 1 must publish while ticket 2 send is pending");
    require(machine.next_admit() == 3U, "ticket 3 must not bypass ticket 2 reply post");

    // Ticket 2 send completes -> posts reply, allowing ticket 3 to admit.
    ops.send_status[2] = PollStatus::ready;
    (void)machine.step(ops, 13U);
    require(machine.count_stage(TicketStage::send_posted) == 0U, "ticket 2 should leave send_posted");
    require(machine.count_stage(TicketStage::reply_pending) == 2U, "tickets 2 and 3 should both be reply_pending");
    const std::vector<std::string> expected_wire{"send:1", "reply:1", "send:2", "reply:2", "send:3", "reply:3"};
    require(ops.wire_events == expected_wire, "wire order preserved across async send stage");
}

void test_depth_one_preserves_single_ticket() {
    Machine machine(1U, 100U);
    MockOps ops;
    for (std::uint64_t t = 1; t <= 3; ++t) ops.prepare(t);
    ops.closed = true;

    std::uint64_t now = 0U;
    (void)machine.step(ops, now++);
    require(machine.active_count() == 1U && machine.next_admit() == 2U, "depth=1 must admit only 1 ticket");
    (void)machine.step(ops, now++);
    require(machine.active_count() == 1U && machine.next_admit() == 2U, "depth=1 must not pipeline ticket 2");

    for (std::uint64_t t = 1; t <= 3; ++t) {
        ops.reply_status[t] = PollStatus::ready;
        const auto res = machine.step(ops, now++);
        require(ops.max_concurrent_slots == 1U, "depth=1 must never occupy >1 slot");
        if (t == 3U) require(res.done, "depth=1 must drain cleanly");
    }
    require((ops.published == std::vector<std::uint64_t>{1, 2, 3}), "depth=1 published 1..3");
}

void test_sync_transport_and_mixed_fallback() {
    // Pure synchronous host transport (async_send=false, async_reply=false).
    {
        Machine machine(4U, 100U);
        MockOps ops;
        for (std::uint64_t t = 1; t <= 3; ++t) ops.prepare(t, {t, true, false, false});
        ops.closed = true;
        for (std::uint64_t t = 1; t <= 3; ++t) {
            const auto res = machine.step(ops, t);
            require(machine.empty(), "sync transport must complete and publish within the same step");
            require(ops.published.size() == t, "sync transport publishes immediately");
            if (t == 3U) require(res.done, "sync transport drains at shutdown");
        }
        require(ops.max_concurrent_slots == 1U, "sync transport keeps single-ticket semantics");
    }

    // Mixed: ticket 1 async reply, ticket 2 sync reply. Ticket 2 must not block ticket 1's completion.
    {
        Machine machine(4U, 100U);
        MockOps ops;
        ops.prepare(1, {1, true, true, true});
        ops.prepare(2, {2, true, false, false});
        ops.closed = true;

        (void)machine.step(ops, 10U); // ticket 1 -> reply_pending
        (void)machine.step(ops, 11U); // ticket 2 waits for ticket 1 to drain
        require(machine.next_admit() == 2U && machine.active_count() == 1U, "sync ticket 2 must wait for async ticket 1");
        ops.reply_status[1] = PollStatus::ready;
        const auto res = machine.step(ops, 12U);
        require(res.done && (ops.published == std::vector<std::uint64_t>{1, 2}), "ticket 1 then sync ticket 2 published");
    }
}

void test_single_stream_no_deadlock() {
    Machine machine(4U, 100U);
    MockOps ops;
    ops.single_stream_producers = true;
    for (std::uint64_t t = 1; t <= 4; ++t) ops.prepare(t, {t, true, true, true}, false);
    ops.closed = true;

    std::uint64_t now = 1U;
    for (std::uint64_t t = 1; t <= 4; ++t) {
        (void)machine.step(ops, now++);
        require(machine.active_count() == 1U && machine.next_admit() == t + 1U, "only ready producer admitted");
        // Calling step while producer t+1 is blocked on acquire(t) must never block or admit t+1.
        const auto idle = machine.step(ops, now++);
        require(!idle.progressed && !idle.done && machine.next_admit() == t + 1U, "non-blocking poll while waiting");
        ops.reply_status[t] = PollStatus::ready;
        const auto res = machine.step(ops, now++);
        require(ops.published.size() == t, "head published so GPU stream can produce next");
        if (t == 4U) require(res.done, "single-stream sequence drained");
    }
}

void test_link_loss_replay_and_ordered_recovery() {
    Machine machine(4U, 100U);
    MockOps ops;
    for (std::uint64_t t = 1; t <= 5; ++t) ops.prepare(t);
    ops.fail_post_send.insert(4);
    ops.closed = true;

    (void)machine.step(ops, 10U); // 1 -> reply_pending
    (void)machine.step(ops, 11U); // 2 -> reply_pending
    (void)machine.step(ops, 12U); // 3 -> reply_pending
    ops.reply_status[2] = PollStatus::ready; // 2 completes out-of-order before link drops
    (void)machine.step(ops, 13U); // polls 2 -> completed; admits 4 -> post_send throws -> link loss!

    require(machine.link_lost(), "link loss must be recorded");
    require(ops.link_loss_reasons.size() == 1U, "on_link_loss must fire once");
    require((ops.replayed == std::vector<std::uint64_t>{1, 3, 4}),
            "tickets 1, 3, 4 replayed while already-completed ticket 2 is preserved");
    require((ops.published == std::vector<std::uint64_t>{1, 2, 3, 4}),
            "strict publication order preserved through replay recovery");

    // Ticket 5 admitted after link loss replays directly and drains.
    const auto res = machine.step(ops, 14U);
    require(res.done, "post-loss ticket 5 should replay and finish drain");
    require((ops.replayed == std::vector<std::uint64_t>{1, 3, 4, 5}), "ticket 5 replayed");
    require((ops.published == std::vector<std::uint64_t>{1, 2, 3, 4, 5}), "all 5 published in order");
}

void test_link_loss_without_replay_releases_waiters() {
    Machine machine(4U, 100U);
    MockOps ops;
    ops.replay_enabled = false;
    ops.prepare(1);
    ops.prepare(2);
    (void)machine.step(ops, 10U);
    (void)machine.step(ops, 11U);
    ops.reply_status[1] = PollStatus::failed;

    const auto res = machine.step(ops, 12U);
    require(res.done && machine.halted() && machine.link_lost(), "link loss without replay must halt cleanly");
    require(ops.waiters_released == 1U, "waiters must be released");
    require(ops.published.empty(), "failed tickets must not be published");
}

void test_per_ticket_timeout() {
    Machine machine(4U, 50U);
    MockOps ops;
    ops.prepare(1);
    ops.prepare(2);
    ops.closed = true;

    (void)machine.step(ops, 100U); // ticket 1 deadline = 150
    (void)machine.step(ops, 120U); // ticket 2 deadline = 170
    ops.reply_status[1] = PollStatus::ready;
    (void)machine.step(ops, 130U); // ticket 1 completes and publishes before deadline
    require(!machine.link_lost() && (ops.published == std::vector<std::uint64_t>{1}), "ticket 1 published on time");

    // At t=169 ticket 2 has not timed out yet.
    (void)machine.step(ops, 169U);
    require(!machine.link_lost(), "ticket 2 must use its own deadline (170)");

    // At t=170 ticket 2 times out -> link loss + replay.
    const auto res = machine.step(ops, 170U);
    require(machine.link_lost() && res.done, "ticket 2 timeout triggers replay and drains");
    require((ops.replayed == std::vector<std::uint64_t>{2}), "ticket 2 replayed after timeout");
    require((ops.published == std::vector<std::uint64_t>{1, 2}), "ticket 2 published after replay");

    // Send-stage timeout also triggers link loss cleanly.
    Machine send_machine(4U, 30U);
    MockOps send_ops;
    send_ops.replay_enabled = false;
    send_ops.prepare(1);
    send_ops.send_status[1] = PollStatus::pending;
    (void)send_machine.step(send_ops, 10U); // deadline = 40
    (void)send_machine.step(send_ops, 39U);
    require(!send_machine.link_lost(), "send should not time out before deadline");
    const auto expired = send_machine.step(send_ops, 40U);
    require(expired.done && send_machine.link_lost() && send_ops.waiters_released == 1U, "send timeout halts cleanly");
}

void test_fatal_errors_and_cancellation() {
    // Invalid frame propagates as fatal exception without swallowing as link loss.
    {
        Machine machine(4U, 100U);
        MockOps ops;
        ops.prepare(1, {1, false, true, true});
        bool threw = false;
        try {
            (void)machine.step(ops, 1U);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        require(threw, "invalid frame must throw fatal error");
        require(!machine.link_lost() && machine.next_admit() == 1U, "invalid frame must not enter link-loss replay");
    }

    // Replay exception propagates as fatal error without publishing.
    {
        Machine machine(4U, 100U);
        MockOps ops;
        ops.prepare(1);
        ops.fail_post_reply.insert(1);
        ops.fail_replay.insert(1);
        bool threw = false;
        try {
            (void)machine.step(ops, 1U);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        require(threw, "replay failure must propagate as fatal error");
        require(ops.published.empty(), "failed replay must not publish ticket");
    }

    // Immediate cancellation exits cleanly without publishing or replaying.
    {
        Machine machine(4U, 100U);
        MockOps ops;
        ops.prepare(1);
        ops.prepare(2);
        (void)machine.step(ops, 1U);
        (void)machine.step(ops, 2U);
        ops.cancel_flag = true;
        const auto res = machine.step(ops, 3U);
        require(res.done && machine.halted(), "cancellation must exit immediately");
        require(ops.published.empty() && ops.replayed.empty(), "cancelled tickets must not publish or replay");
    }
}

} // namespace

int main() try {
    test_pipelined_out_of_order_completion();
    test_async_send_stage_and_wire_order();
    test_depth_one_preserves_single_ticket();
    test_sync_transport_and_mixed_fallback();
    test_single_stream_no_deadlock();
    test_link_loss_replay_and_ordered_recovery();
    test_link_loss_without_replay_releases_waiters();
    test_per_ticket_timeout();
    test_fatal_errors_and_cancellation();
    std::printf("cooperative_channel_progress_tests: ok\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "cooperative_channel_progress_tests failed: %s\n", e.what());
    return 1;
}
