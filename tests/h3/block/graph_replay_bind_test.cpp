#include "h3/block/graph_replay_bind.hpp"
#include "h3/block/layout.hpp"
#include <stdexcept>

using namespace strix::h3;
using namespace strix::h3::block;

static void check(bool passed) {
    if (!passed) throw std::runtime_error("graph binding check failed");
}

int main() {
    const auto layout = PackedLayout::build(4, 1, 32, 32, 0);
    auto plan = ForwardPlan::build(layout, 0.5F, {});
    auto key = [&](StackWindow window = {}, double eps = 0.0, unsigned model = 1) {
        return stack_key(layout, plan, window, 50, eps, model);
    };
    graph::Request r{key(), {{123, 32, allocation_generation()}}, true};
    check(r.eligible());
    check(key({.sparse = true}) != r.key);
    check(key({.mod_hit = true}) != r.key);
    check(key({}, -0.0) != r.key);
    check(key({}, 0.0, 2) != r.key);
    ++plan.mod_segments.at(0).row;
    check(key() != r.key);

    GraphReplayBind bind;
    std::uint64_t last = 0;
    unsigned launches = 0;
    auto launch = [&](std::uint64_t id) { last = id; ++launches; };
    check(bind.submit(r, {}, launch) && last == 1);
    check(bind.submit(r, {}, launch) && last == 1);
    for (auto unsafe : {StackWindow{.telemetry = true}, StackWindow{.fbc_decision = true},
                        StackWindow{.host_copy = true}})
        check(!bind.submit(r, unsafe, launch));
    check(launches == 2);
    bind.invalidate();
    check(bind.submit(r, {}, launch) && last == 2);
    r.buffers.front().generation = allocation_generation();
    check(bind.submit(r, {}, launch) && last == 3);
    ++r.buffers.front().address;
    try {
        bind.submit(r, {}, [](std::uint64_t) { throw 1; });
        check(false);
    } catch (int) {}
    check(bind.submit(r, {}, launch) && last == 5);
    r.static_shape = false;
    check(!bind.submit(r, {}, launch));
}
