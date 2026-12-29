#include "strix/models/magi2/magi2_uma_residency.hpp"

#include <cassert>
#include <iostream>

using namespace strix::magi2;
using namespace strix::magi2::uma;
using Mode = TierPolicy::Mode;

void capacity_tests() {
    struct Row { Layout layout; Bytes reserve, slots; long percent100, gb100; };
    constexpr Row rows[] = {
        {Layout::single, 10, 65202, 4422, 14555},
        {Layout::single, 12, 63988, 4339, 14769},
        {Layout::single, 15, 62168, 4216, 15091},
        {Layout::split, 10, 136806, 9278, 1884},
        {Layout::split, 12, 134378, 9113, 2314},
        {Layout::split, 15, 130738, 8866, 2958},
        {Layout::replicated, 10, 130404, 8844, 3017},
        {Layout::replicated, 12, 127976, 8679, 3447},
        {Layout::replicated, 15, 124336, 8432, 4091},
    };
    for (auto r : rows) {
        const auto p = plan_bytes(r.layout, r.reserve * gib, 128 * gib, 0);
        assert(p.slots() == r.slots);
        assert(std::lround(10000 * p.coverage()) == r.percent100);
        assert(std::lround(static_cast<double>(p.overflow_bytes()) / 1e7) == r.gb100);
        Bytes totals[2]{};
        for (Bytes l = 0; l < moe_layers; ++l)
            for (Bytes h = 0; h < heads; ++h) {
                assert(p.owner(h) == (p.ranks == 2 && h >= 8));
                totals[p.owner(h)] += p.quota(l, h);
            }
        for (Bytes rank = 0; rank < p.ranks; ++rank) {
            assert(totals[rank] == p.slots_per_rank);
            const auto used = totals[rank] * slot_bytes + p.fixed_per_rank + r.reserve * gib;
            assert(used <= 128 * gib && used + slot_bytes > 128 * gib);
        }
        if (r.reserve == 12) {
            const auto k = p.slots() / (heads * moe_layers);
            HeadPolicy pinned(Mode::pinned, k);
            double mass = 0;
            for (Bytes i = 0; i < k; ++i) mass += pinned.mass(i);
            assert(std::lround(10000 * mass) ==
                   (p.ranks == 1 ? 7995 : r.layout == Layout::split ? 9772 : 9655));
        }
    }
    try { (void)plan(Layout::single, 120); assert(false); }
    catch (const std::invalid_argument&) {}
}

void policy_tests() {
    auto order = natural_order();
    std::swap(order[0], order[100]);
    HeadPolicy a(Mode::temporal, 4, 1, order), b = a;
    Counts rows{};
    rows[100] = 8;
    rows[80] = 500;
    auto first = a.replay(rows);
    assert(first.hits == 8 && first.assignments == 508 && first.read_bytes() == slot_bytes);
    assert(a.probation()[80] && !b.resident()[80]);
    rows[80] = 1;
    b.replay(rows);
    assert(a.score(80) == b.score(80));
    assert(a.replay(rows).reads == 0 && a.resident()[80] && !a.probation()[80]);
    auto snapshot = a.resident();
    rows.fill(2);
    auto full = a.replay(rows);
    assert(full.reads == width - 4 && full.hits == 8 && a.resident() == snapshot);
}

// Offline farthest-next-use with bypass, same warm start and batch boundaries.
using Trace = std::array<Counts, 32>;
Bytes oracle(const Trace& trace) {
    Set cache;
    for (Bytes i = 0; i < 8; ++i) cache.set(i);
    Bytes reads = 0;
    for (std::size_t t = 0; t < trace.size(); ++t) {
        auto ids = natural_order();
        std::array<std::size_t, width> next{};
        for (auto id : ids) {
            if (trace[t][id] && !cache[id]) {
                ++reads;
                cache.set(id);
            }
            auto n = t + 1;
            while (n < trace.size() && !trace[n][id]) ++n;
            next[id] = n;
        }
        std::stable_sort(ids.begin(), ids.end(), [&](auto a, auto b) { return next[a] < next[b]; });
        unsigned kept = 0;
        for (auto id : ids)
            if (cache[id] && ++kept > 8) cache.reset(id);
    }
    return reads;
}

void replay_tests() {
    Trace trace{};
    for (std::size_t t = 0; t < trace.size(); ++t) {
        auto& rows = trace[t];
        rows[0] = rows[1] = 10;
        for (unsigned i = 0; i < 4; ++i) {
            rows[240 + i + 4 * (t / 16)] = 20;
            rows[10 + t * 4 + i] = 1;
        }
    }
    auto replay = [&](Mode mode) {
        HeadPolicy policy(mode, 8, mode == Mode::temporal ? 2 : 0);
        Bytes reads = 0;
        for (const auto& rows : trace) {
            reads += policy.replay(rows).reads;
            assert(policy.resident().count() == 8);
        }
        return reads;
    };
    auto pinned = replay(Mode::pinned), lru = replay(Mode::lru);
    auto temporal = replay(Mode::temporal), best = oracle(trace);
    std::cout << "Distinct reads: static " << pinned << ", LRU " << lru
              << ", temporal " << temporal << ", oracle " << best << std::endl;
    assert(best == 136 && pinned == 256 && lru == 196);
    assert(best <= temporal && temporal < lru && temporal == replay(Mode::temporal));
}

int main() {
    capacity_tests();
    policy_tests();
    replay_tests();
}
