#include "cuda/models/glm/producer/disk_queue.hpp"
#include "strix/serve/json.hpp"
#include <iostream>

using namespace strix::exec::ts_policy;
using strix::serve::Json;

void check(bool ok) {
    if (!ok) throw std::runtime_error("TierStream policy check failed");
}
template<class F> void refuses(F run) {
    try { run(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid policy accepted");
}

int main() {
    using strix::glm::rtxpf::producer::auto_disk_queue_bound;
    check(auto_disk_queue_bound("", 0) == 8 && reader_bound("a;b", 0) == 18);
    check(reader_bound("a;b;c;d", 32) == 24 && reader_bound("a", 3) == 3);
    check(checked_depth(12, 16, 18, true) == 12);
    refuses([] { checked_depth(18, 16, 18, true); });
    refuses([] { checked_depth(18, 24, 12, false); });
    refuses([] { checked_depth(1, 8, 8, true); });

    auto out = Json::object();
    Metrics{}.report(out);
    for (auto key : {"landing_precision", "late_ratio", "transfer_amplification", "thrash_rate_k"})
        check(out.find(key)->is_null());
    Trace trace(2);
    trace.evict(1);
    trace.evict(2);
    trace.advance(2);
    trace.demand(1, 100);
    trace.demand(1, 100);
    trace.advance(3);
    trace.demand(2, 200);
    auto m = trace.metrics(600);
    m.issued = 8;
    m.promoted = 4;
    m.late = 1;
    m.report(out);
    check(out.find("landing_precision")->as_double() == 0.5);
    check(out.find("late_ratio")->as_double() == 0.25);
    check(out.find("transfer_amplification")->as_double() == 2);
    check(out.find("thrash_rate_k")->as_double() == 0.5);
    refuses([&] { trace.advance(1); });

    std::vector<std::uint32_t> order{5, 0, 1, 2, 4, 3};
    rank_cost(order, 1, 100, "# census\n0 100000 0 100\n1 0 2 100\n2 0 1 25\n");
    check(order == std::vector<std::uint32_t>{5, 2, 1, 0, 4, 3});
    check(Heat{0, 1}.score(200, 100) == 2);
    for (auto bad : {"", "6 1 1 1", "1 0 1 0", "1 -1 0 1", "1 1 1 1\n1 2 2 2"})
        refuses([&] { rank_cost(order, 0, 100, bad); });
    std::cout << "TierStream queue, telemetry and admission passed\n";
}
