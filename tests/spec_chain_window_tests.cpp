// Chained block drafting policy (strix/spec/chain_window.hpp), CPU tests: modes, the gate, the verify-cost curve,
// the window choice against a brute-force argmax, and the window cap.

#include "strix/spec/chain_window.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace chain = strix::spec::chain;
int failures = 0;
void expect(bool condition, const std::string& message) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}
template <class F>
bool throws(F f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

void test_parse() {
    expect(chain::parse_mode(nullptr, "X") == chain::Mode::off && chain::parse_mode("", "X") == chain::Mode::off &&
               chain::parse_mode("0", "X") == chain::Mode::off,
           "unset, empty and 0 are off");
    expect(chain::parse_mode("1", "X") == chain::Mode::gated && chain::parse_mode("2", "X") == chain::Mode::forced, "1 gated, 2 forced");
    expect(throws([] { (void)chain::parse_mode("3", "X"); }) && throws([] { (void)chain::parse_mode("on", "X"); }), "other values refused");
    expect(chain::parse_probability(nullptr, "P", 0.6) == 0.6 && chain::parse_probability("0.25", "P", 0.6) == 0.25, "probability parse");
    expect(throws([] { (void)chain::parse_probability("0", "P", 0.6); }) && throws([] { (void)chain::parse_probability("1.5", "P", 0.6); }) &&
               throws([] { (void)chain::parse_probability("0.5x", "P", 0.6); }),
           "probability outside (0, 1] or trailing text refused");
}

void test_gate() {
    chain::Policy off, gated{chain::Mode::gated, 0.6}, forced{chain::Mode::forced, 0.6};
    expect(!chain::draft_second_block(off, 1.0, 5, 5), "off never drafts block 2");
    expect(chain::draft_second_block(forced, 0.0, 0, 5), "forced always drafts block 2");
    expect(chain::draft_second_block(gated, 0.6, 5, 5) && chain::draft_second_block(gated, 0.95, 5, 5), "gated: full block 1 at the threshold");
    expect(!chain::draft_second_block(gated, 0.59, 5, 5), "gated: survival below the threshold");
    expect(!chain::draft_second_block(gated, 0.99, 4, 5), "gated: block 1 not fully verified");
    expect(chain::blocks_for(0, 5) == 1U && chain::blocks_for(5, 5) == 1U && chain::blocks_for(6, 5) == 2U && chain::blocks_for(10, 5) == 2U,
           "draft calls per window");
    expect(chain::window_cap(2, 5, 8, 0) == 7U && chain::window_cap(2, 5, 16, 0) == 10U && chain::window_cap(2, 5, 16, 4) == 3U &&
               chain::window_cap(2, 5, 0, 0) == 10U,
           "window cap: route rows and the rows left");
}

void test_curve() {
    chain::VerifyCurve c;
    c.verify = {0.0, 36.7, 0.0, 0.0, 0.0, 0.0, 52.7};
    c.draft = 10.4;
    expect(std::fabs(c.rows(1) - 36.7) < 1e-12 && std::fabs(c.rows(6) - 52.7) < 1e-12, "measured sizes are returned");
    expect(std::fabs(c.rows(3) - (36.7 + 16.0 * 2.0 / 5.0)) < 1e-9, "interpolated between measured sizes");
    expect(std::fabs(c.rows(11) - (52.7 + 16.0)) < 1e-9, "extrapolated with the slope of the two largest measured");
    const auto w = c.window_costs(10, 5);
    expect(std::fabs(w[5] - (10.4 + 52.7)) < 1e-9 && std::fabs(w[6] - (20.8 + c.rows(7))) < 1e-9, "window cost: draft calls + verify");
    chain::VerifyCurve one;
    one.verify = {0.0, 0.0, 40.0};
    expect(std::fabs(one.rows(1) - 40.0) < 1e-12 && std::fabs(one.rows(9) - 40.0) < 1e-12, "one measured size: flat");
    chain::VerifyCurve none;
    expect(throws([&] { (void)none.rows(3); }) && throws([&] { (void)c.rows(0); }), "no measurement / zero rows refused");
}

// choose() is the argmax of E_k / cost[k] over [min_k, max_k], the smaller k on ties.
void test_choose() {
    std::vector<double> cost(11);
    for (std::uint32_t k = 0; k <= 10; ++k) cost[k] = (k <= 5 ? 10.4 : 20.8) + (k + 1U <= 6U ? 36.7 + 3.2 * k : 52.7 + 1.5 * (k - 5U));
    for (const double p2 : {0.05, 0.3, 0.6, 0.8, 0.95})
        for (const double p1 : {0.5, 0.8, 0.95})
            for (std::uint32_t lo = 0; lo <= 5; ++lo) {
                const auto p = [&](std::uint32_t d) { return d < 5U ? p1 : p2; };
                const auto k = chain::choose(std::span<const double>(cost), lo, 10, p);
                double best = -1.0, e = 1.0, s = 1.0;
                std::uint32_t arg = lo;
                for (std::uint32_t j = 0; j <= 10; ++j) {
                    if (j != 0U) s *= p(j - 1U), e += s;
                    if (j >= lo && e / cost[j] > best) best = e / cost[j], arg = j;
                }
                expect(k == arg, "choose = brute-force argmax (p1 " + std::to_string(p1) + ", p2 " + std::to_string(p2) + ", min " +
                                     std::to_string(lo) + ")");
            }
    const auto all = [](std::uint32_t) { return 1.0; };
    expect(chain::choose(std::span<const double>(cost), 5, 10, all) == 10U, "perfect drafts fill the chained window (11 rows)");
    const auto weak2 = [](std::uint32_t d) { return d < 5U ? 0.97 : 0.2; };
    expect(chain::choose(std::span<const double>(cost), 5, 10, weak2) == 5U, "a weak block 2 is not verified");
    expect(throws([&] { (void)chain::choose(std::span<const double>(cost), 6, 5, all); }) &&
               throws([&] { (void)chain::choose(std::span<const double>(cost).first(8), 0, 10, all); }),
           "bad bounds refused");
    // ceiling of a saturated window: 6 tokens per R6 round vs 11 per R11 round (default prediction costs)
    const double c6 = 6.0 / cost[5] * 1e3, c11 = 11.0 / cost[10] * 1e3;
    expect(c6 < 95.2 && c6 > 95.0 && c11 > 135.0, "ceilings: R6 95.1 tok/s, chained R11 135.8 tok/s (prediction)");
    std::cout << "chain ceilings (prediction costs): K=5 " << c6 << " tok/s, K=10 " << c11 << " tok/s\n";
}

}  // namespace

int main() {
    test_parse();
    test_gate();
    test_curve();
    test_choose();
    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "spec chain window tests passed\n";
    return 0;
}
