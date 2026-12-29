#include "strix/models/magi2/magi2_prefetch_schedule.hpp"

#include <cstdio>
#include <cstdlib>

using namespace strix::magi2;
using Schedule = PrefetchSchedule;
constexpr Schedule::Route test_route{0, 1, 2, 3, 4, 5, 6, 7};
constexpr std::size_t requests = moe_layers * test_route.size();

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::abort(); } } while (false)

void adversarial() {
    Schedule s;
    auto wrong = test_route;
    wrong.fill(0);
    CHECK(!s.demand(0, wrong, {}));
    for (std::size_t i = 0; i < wrong.size(); ++i) wrong[i] = 100 + i;
    CHECK(s.demand(0, test_route, {}));
    auto first = s.issue().value();
    CHECK(!s.acquire(0) && !s.issue());
    CHECK(s.complete(first, false));
    auto retry = s.issue().value();
    CHECK(first.offset == retry.offset && !s.complete(first, true));
    CHECK(s.complete(retry, true));
    while (auto t = s.issue()) CHECK(s.complete(*t, true));
    CHECK(s.acquire(0));
    CHECK(!s.predict(2, test_route, {}) && s.predict(1, wrong, {}));
    CHECK(!s.predict(1, test_route, {}) && !s.demand(1, test_route, {}));
    auto late = s.issue().value();
    CHECK(!s.release(1) && s.release(0));
    CHECK(!s.demand(1, test_route, {}) && !s.issue());
    CHECK(s.complete(late, true) && s.demand(1, test_route, {}));
    while (auto t = s.issue()) CHECK(s.complete(*t, true));
    CHECK(s.acquire(1) && !s.offset(1, 100));
    CHECK(s.predict(2, test_route, {}));
    std::size_t count = 0;
    while (auto t = s.issue()) {
        CHECK(!s.complete(first, true) && s.complete(*t, true));
        ++count;
    }
    CHECK(count == 4 && s.release(1));
    auto reversed = test_route;
    std::reverse(reversed.begin(), reversed.end());
    CHECK(s.demand(2, reversed, {}));
    while (auto t = s.issue()) {
        CHECK(t->expert >= 4 && s.complete(*t, true));
        ++count;
    }
    CHECK(count == 8 && s.acquire(2) && s.offset(2, 0) == 0);
    CHECK(s.predict(3, test_route, {}));
    count = 0;
    while (auto t = s.issue()) {
        CHECK(s.complete(*t, true));
        ++count;
    }
    CHECK(count == 5);
}

void simulate(std::size_t basis_points, const PrefetchCalibration& c) {
    constexpr std::size_t steps = 125;
    std::size_t hits = 0;
    double total = 0;
    // Spread hits evenly, carrying fractional hits across step boundaries.
    auto cached = [basis_points](std::size_t layer) {
        Schedule::Hits mask{};
        for (std::size_t i = 0; i < mask.size(); ++i) {
            const auto n = layer * mask.size() + i;
            mask[i] = (n + 1) * basis_points / 10000 != n * basis_points / 10000;
        }
        return mask;
    };
    for (std::size_t step = 0; step < steps; ++step) {
        Schedule s;
        std::array<std::size_t, 16> memory{};
        std::size_t reads = 0, expected = 0, overlaps = 0;
        double overlap = 0;
        for (std::size_t l = 0; l < moe_layers; ++l) {
            const auto index = step * moe_layers + l;
            const auto mask = cached(index);
            const auto misses = std::count(mask.begin(), mask.end(), false);
            expected += static_cast<std::size_t>(misses);
            if (l && misses) ++overlaps;
            CHECK(s.demand(l, test_route, mask));
            auto drain = [&](std::size_t target) {
                while (auto t = s.issue()) {
                    CHECK(t->layer == target && !s.issue());
                    CHECK(t->offset % slot_bytes == 0 && t->offset + slot_bytes <= s.staging_bytes);
                    const auto slot = t->offset / slot_bytes;
                    CHECK(slot / 8 == target % 2);
                    CHECK(memory[slot] / 4096 != target + 1);
                    memory[slot] = (target + 1) * 4096 + t->expert;
                    ++reads;
                    CHECK(s.complete(*t, true) && !s.complete(*t, true));
                }
            };
            drain(l);
            CHECK(s.acquire(l));
            const auto before = reads;
            if (l + 1 < moe_layers) {
                CHECK(s.predict(l + 1, test_route, cached(index + 1)));
                drain(l + 1);
            } else CHECK(!s.predict(l + 1, test_route, {}));
            overlap += (std::min)(c.compute_ms / moe_layers,
                                  double(reads - before) * slot_bytes / (1e6 * c.random_gbps));
            for (auto expert : test_route) {
                const auto offset = s.offset(l, expert);
                CHECK(offset.has_value() == !mask[expert]);
                if (offset) CHECK(memory[*offset / slot_bytes] == (l + 1) * 4096 + expert);
            }
            CHECK(s.release(l) && !s.release(l));
        }
        CHECK(reads == expected);
        hits += requests - reads;
        const double ms = c.predict_ms(requests, reads, slot_bytes, 0, overlap);
        const double serial = c.cold_ms - (c.cold_ms - c.warm_ms) *
                              double(requests - reads) / (requests * c.warm_hit);
        CHECK(std::abs(ms - (serial - double(overlaps) * c.compute_ms / moe_layers)) < 1e-10);
        total += ms;
    }
    CHECK(hits * 10000 == basis_points * steps * requests);
    std::printf("%.2f%% hits, %zu reads, predicted mean %.9f ms/step\n",
                double(basis_points) / 100, steps * requests - hits, total / steps);
}

int main() {
    // Buffered QD4 fixture. Rates are aggregate decimal GB/s.
    constexpr PrefetchCalibration c{2.873, 3.100, 202, 65.5, 0.7755, 0.91};
    CHECK(std::abs(c.predict_ms(10000, 2245, 1, 0, 0) - 65.5) < 1e-10);
    CHECK(c.predict_ms(requests, requests, slot_bytes, 0, 0, true) < 202);
    CHECK(c.predict_ms(requests, requests, slot_bytes, 1, 0) > 202);
    adversarial();
    for (auto rate : {0u, 5000u, 7755u, 9000u}) simulate(rate, c);
}
