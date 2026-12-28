#include "strix/spec/window_rate.hpp"

#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <type_traits>

namespace {
using namespace strix::spec;

void check(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "calibration failure at line %d\n", line);
        std::exit(1);
    }
}
#define CHECK(expr) check((expr), __LINE__)

static_assert(std::is_same_v<decltype(&LinearWindow::admit),
                             bool (LinearWindow::*)(const AcceptanceCalibration&, DraftFeatures)>);
static_assert(std::is_same_v<decltype(&AcceptanceCalibration::predict),
                             double (AcceptanceCalibration::*)(double, std::size_t, DraftFeatures) const>);

void censoring() {
    AcceptanceCalibration model;
    const DraftFeatures q[] = {{0.9, 0.1}, {0.6, 0.2}, {0.1, 0.8}};
    const auto prior = model.fixed();
    model.observe(0.6, {}, 0);
    model.observe(0.6, q, 1);
    CHECK(model.predict(0.6, 0, q[0]) > prior.predict(0.6, 0, q[0]));
    CHECK(model.predict(0.6, 1, q[1]) < prior.predict(0.6, 1, q[1]));
    CHECK(model.predict(0.6, 2, q[2]) == prior.predict(0.6, 2, q[2]));
    CHECK(model.predict(0.6, 0, {0.9, 0.8}) == prior.predict(0.6, 0, q[0]));
    CHECK(model.predict(0.3, 0, q[0]) == prior.predict(0.6, 0, q[0]));
    model.observe(0.6, q, 3);
    CHECK(model.predict(0.6, 2, q[2]) > prior.predict(0.6, 2, q[2]));
    const double last = model.predict(0.6, 2, q[2]);
    for (int i = 0; i < 100; ++i) model.observe(0.6, q, 0);
    CHECK(model.predict(0.6, 2, q[2]) == last);
}

void monotonicity() {
    AcceptanceCalibration model;
    std::mt19937 rng(873);
    for (int i = 0; i < 5000; ++i) {
        const double t = static_cast<double>(rng() % 4) * 0.35;
        const double h = static_cast<double>(rng() % 5) * 0.25;
        DraftFeatures q[4];
        for (auto& f : q) f = {static_cast<double>(rng() % 65) / 64, h};
        model.observe(t, q, rng() % 5);
        for (unsigned j = 0; j < 4; ++j) {
            double prev = 0;
            for (int b = 0; b <= 16; ++b) {
                const double p = model.predict(t, j, {b / 16.0, h});
                CHECK(prev <= p && p <= 1);
                prev = p;
            }
        }
    }
}

void marginal_optimum() {
    AcceptanceCalibration model;
    std::mt19937 rng(44);
    std::array<DraftFeatures, 12> q{};
    std::array<double, 13> prices{};
    for (int r = 0; r < 1000; ++r) {
        const double slope = static_cast<double>(rng() % 101) / 100;
        LinearWindow plan(1, slope, 0.6);
        for (auto& f : q) f = {static_cast<double>(rng() % 257) / 256, 0.4};
        for (std::size_t n = 0; n < prices.size(); ++n) prices[n] = 1 + slope * static_cast<double>(n);
        for (auto f : q)
            if (!plan.admit(model, f)) break;
        CHECK(plan.depth() == calibrated_window_rate(model, 0.6, q, prices));
        model.observe(0.6, q, rng() % prices.size());
    }
}

void fixed_replay() {
    AcceptanceCalibration training;
    const DraftFeatures q[] = {{0.8, 0.1}, {0.7, 0.2}, {0.5, 0.4}};
    training.observe(1, q, 3);
    auto frozen = training.fixed();
    const double prices[] = {1, 2, 2.1, 2.2};
    CHECK(calibrated_window_rate(frozen, 1, q, prices) == 3);
    const auto run = [&] {
        LinearWindow plan(1, 0.15, 1);
        for (auto f : q)
            if (!plan.admit(frozen, f)) break;
        const auto e = plan.expectation();
        return std::array<std::uint64_t, 3>{plan.depth(), std::bit_cast<std::uint64_t>(e.tokens),
                                            std::bit_cast<std::uint64_t>(e.survival)};
    };
    const auto reference = run();
    for (int i = 0; i < 100; ++i) {
        training.observe(1, q, 0);
        frozen.observe(1, q, 0);
        CHECK(run() == reference);
    }
    CHECK(training.predict(1, 0, q[0]) < frozen.predict(1, 0, q[0]));
    LinearWindow tie(1, 0.53125, 0);
    CHECK(!tie.admit(AcceptanceCalibration{}, {0.5, 0.5}));
}

struct Result {
    double tokens = 0;
    double ms = 0;
    void add(double emitted, double cost) {
        tokens += emitted;
        ms += cost;
    }
    double rate() const { return tokens / ms; }
};

void simulation() {
    // All strata share max q, hence every raw product cutoff induces one
    // common depth. Enumerating depths includes both endpoint policies.
    constexpr double temperatures[] = {0, 0.6, 1};
    constexpr double truth[][2] = {{0.97, 0.78}, {0.90, 0.57}, {0.72, 0.22}};
    constexpr std::size_t cap = 8;
    std::array<double, cap + 1> cost{};
    for (std::size_t n = 0; n <= cap; ++n) cost[n] = 1 + 0.2 * static_cast<double>(n);
    std::mt19937 rng(119);
    AcceptanceCalibration model;
    Result planned[3], baseline[3][cap + 1], pooled[cap + 1], total;
    for (int t = 0; t < 3; ++t) {
        for (int domain = 0; domain < 2; ++domain) {
            const double temp = temperatures[t];
            const double p = truth[t][domain];
            std::array<DraftFeatures, cap> q;
            q.fill({0.7, domain ? 0.45 : 0.15});
            for (int r = 0; r < 10000; ++r) {
                std::size_t a = 0;
                while (a < cap && static_cast<double>(rng()) / 4294967296.0 < p) ++a;
                model.observe(temp, q, a);
            }
        }
    }
    const auto fixed = model.fixed();
    for (int t = 0; t < 3; ++t) {
        for (int domain = 0; domain < 2; ++domain) {
            std::array<DraftFeatures, cap> q;
            q.fill({0.7, domain ? 0.45 : 0.15});
            LinearWindow plan(1, 0.2, temperatures[t]);
            for (auto f : q)
                if (!plan.admit(fixed, f)) break;
            CHECK(plan.depth() == calibrated_window_rate(fixed, temperatures[t], q, cost));
            std::printf("T=%.1f domain=%d depth=%zu\n", temperatures[t], domain, plan.depth());
            // Evaluate on the generating law, independent of calibration counts.
            double emitted = 1, survival = 1;
            for (std::size_t n = 0; n <= cap; ++n) {
                baseline[t][n].add(emitted, cost[n]);
                pooled[n].add(emitted, cost[n]);
                if (n == plan.depth()) {
                    planned[t].add(emitted, cost[n]);
                    total.add(emitted, cost[n]);
                }
                survival *= truth[t][domain];
                emitted += survival;
            }
        }
    }
    std::size_t best = 0;
    for (std::size_t n = 0; n <= cap; ++n) {
        CHECK(total.rate() > pooled[n].rate());
        if (pooled[n].rate() > pooled[best].rate()) best = n;
    }
    for (int t = 0; t < 3; ++t) {
        for (const auto& cutoff : baseline[t]) CHECK(planned[t].rate() > cutoff.rate());
        std::printf("T=%.1f planned %.8f cutoff %.8f\n", temperatures[t], planned[t].rate(), baseline[t][best].rate());
    }
    std::printf("overall planned %.8f cutoff %.8f depth %zu\n", total.rate(), pooled[best].rate(), best);
}
}  // namespace

int main() {
    censoring();
    monotonicity();
    marginal_optimum();
    fixed_replay();
    simulation();
}
