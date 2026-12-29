#include "strix/exec/distributed_cohort_scheduler.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace {
using Scheduler = strix::exec::DistributedCohortScheduler;
using Op = Scheduler::Collective;
using Finish = Scheduler::Finish;
using Window = Scheduler::Window;
using Decision = Scheduler::Decision;
constexpr std::array ops{Op::tp_reduce, Op::ep_dispatch, Op::ep_combine, Op::tp_reduce};

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::abort(); } } while (false)

void rejects(auto call) {
    try {
        call();
    } catch (const std::logic_error&) {
        return;
    }
    CHECK(false);
}

void lockstep(unsigned capacity) {
    Scheduler a(capacity), b(capacity);
    std::vector<Window> windows;
    std::vector<Decision> decisions;
    for (unsigned i = 0; i < capacity; ++i) {
        const auto id = 100U - i;
        a.admit(id, i + 1);
        b.admit(id, i + 1);
        windows.push_back({id, i + 1, id});
        decisions.push_back({id, i + 1});
    }
    rejects([&] { a.admit(500, 1); });
    unsigned round = 0;
    auto run = [&](std::span<const Op> order) {
        const auto left = a.begin(windows, order);
        const auto right = b.begin(windows, order);
        CHECK(left == right);
        rejects([&] { (void)a.next(); });
        CHECK(a.agree(right) && b.agree(left));
        for (std::size_t i = 0; i < order.size(); ++i) {
            rejects([&] { (void)b.propose(decisions); });
            const auto ticket = a.next();
            CHECK(ticket && ticket == b.next());
            CHECK(ticket->ordinal == i && ticket->round == round && ticket->op == order[i]);
        }
        CHECK(!a.next() && !b.next());
        const auto x = a.propose(decisions);
        const auto y = b.propose(decisions);
        CHECK(x == y && a.slots().size() == windows.size());
        CHECK(a.agree(y) && b.agree(x));
        CHECK(std::ranges::equal(a.slots(), b.slots()));
        ++round;
    };
    run(ops);
    for (unsigned i = 0; i < capacity; ++i) {
        CHECK(a.slots()[i].position == i + 1);
        windows[i].rows = 4;
        decisions[i].accepted = i % 4;
        if (i % 4 == 1) decisions[i].finish = Finish::eos;
        if (i % 4 == 3) decisions[i] = {windows[i].id, 0, Finish::disconnect};
    }
    run(ops);
    CHECK(a.slots().size() == (capacity + 1) / 2);
    windows.clear();
    decisions.clear();
    unsigned lane = 0;
    for (const auto& slot : a.slots()) {
        CHECK(slot.id == 100U - lane && slot.position == lane + 1 + lane % 4);
        windows.push_back({slot.id, 1});
        decisions.push_back({slot.id, 1, Finish::eos});
        lane += 2;
    }
    run(ops);
    CHECK(a.slots().empty());
    a.admit(501, 7);
    b.admit(501, 7);
    windows = {{501, 0}};
    decisions = {{501, 0, Finish::disconnect}};
    run({});
    CHECK(a.slots().empty());
}

void divergence(bool before_launch) {
    Scheduler a(2), b(2);
    a.admit(3, 0);
    b.admit(3, 0);
    const Window windows[]{{3, 2}};
    auto other = ops;
    if (before_launch) std::swap(other[0], other[1]);
    auto x = a.begin(windows, ops);
    auto y = b.begin(windows, other);
    if (!before_launch) {
        CHECK(a.agree(y) && b.agree(x));
        while (a.next()) CHECK(b.next());
        const Decision left[]{{3, 1, Finish::keep, 77}};
        const Decision right[]{{3, 1, Finish::keep, 78}};
        x = a.propose(left);
        y = b.propose(right);
    }
    CHECK(x != y && !a.agree(y) && !b.agree(x));
    CHECK(a.aborted() && b.aborted() && a.slots()[0].position == 0);
    rejects([&] { (void)a.next(); });
    rejects([&] { b.admit(4, 1); });
}

void invalid_inputs() {
    for (unsigned n : {0U, 3U, 33U, 64U}) rejects([&] { (void)Scheduler(n); });
    Scheduler s(2);
    s.admit(1, 2);
    rejects([&] { s.admit(1, 4); });
    rejects([&] { (void)s.begin({}, ops); });
    for (Window w : {Window{2, 1}, Window{1, 3}, Window{1, 0}, Window{1, 1025}})
        rejects([&] { (void)s.begin(std::span(&w, 1), ops); });
    const Window windows[]{{1, 2}};
    const auto plan = s.begin(windows, ops);
    CHECK(s.agree(plan));
    rejects([&] { s.admit(2, 2); });
    while (s.next()) {}
    for (Decision d : {Decision{1, 3}, Decision{2, 1}, Decision{1, 1, Finish::disconnect},
                       Decision{1, 1, Finish::eos}})
        rejects([&] { (void)s.propose(std::span(&d, 1)); });
    const Decision valid[]{{1, 2}};
    const auto commit = s.propose(valid);
    s.abort();
    CHECK(s.aborted() && s.slots()[0].position == 0);
    rejects([&] { (void)s.agree(commit); });
}
} // namespace

int main() {
    for (unsigned width : {1U, 2U, 4U, 8U, 16U, 32U}) lockstep(width);
    divergence(true);
    divergence(false);
    invalid_inputs();
    std::puts("distributed cohort scheduler passed");
}
