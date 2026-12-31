#include "strix/core/lm_head_tile_plan.hpp"
#include "strix/core/mtp_adaptive_k_policy.hpp"
#include "strix/core/screened_argmax_reduce.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>

using namespace strix::core;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::abort(); } } while (false)

static void screening() {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::array<float, 4> values{1, 8, 9, -1};
    std::array<LogitBounds, 4> bounds{{{0, 2}, {7, 9}, {9, 10}, {-2, 0}}};
    int calls = 0;
    auto exact = [&](std::size_t i) { ++calls; return values[i]; };
    auto r = screened_argmax_reduce(bounds, 100, 2, exact);
    CHECK(r.fallback == ScreenFallback::none && calls == 2);
    CHECK(r.pick.token == 102 && r.pick.value == 9 && r.pick.status == 0);
    const auto high = r.pick;
    calls = 0;
    r = screened_argmax_reduce(bounds, 0, 1, exact);
    CHECK(r.fallback == ScreenFallback::overflow && calls == 4 && r.pick.token == 2);
    CHECK(screened_argmax_reduce(bounds, 0, 0, exact).fallback == ScreenFallback::overflow);
    values[1] = 9;
    r = screened_argmax_reduce(bounds, 10, 4, exact);
    CHECK(r.pick.token == 11 && r.fallback == ScreenFallback::near_tie);
    CHECK(merge_argmax(high, r.pick).token == 11 && merge_argmax(r.pick, high).token == 11);
    values[1] = std::nextafter(9.0F, 0.0F);
    r = screened_argmax_reduce(bounds, 10, 4, exact);
    CHECK(r.pick.token == 12 && r.fallback == ScreenFallback::near_tie);
    values = {1, 1, std::nextafter(1.0F, inf), 1};
    for (std::size_t i = 0; i < values.size(); ++i) bounds[i] = {values[i], values[i]};
    calls = 0;
    r = screened_argmax_reduce(bounds, 0, 4, exact);
    CHECK(r.fallback == ScreenFallback::near_tie && calls == 4 && r.pick.token == 2);
    values = {nan, inf, -inf, -5};
    bounds[0] = {-inf, inf};
    r = screened_argmax_reduce(bounds, UINT32_MAX - 3, 4, exact);
    CHECK(r.fallback == ScreenFallback::invalid_bounds && r.pick.status == 1);
    CHECK(r.pick.token == UINT32_MAX && r.pick.value == -5);
    values[3] = nan;
    bounds[0] = {nan, nan};
    r = screened_argmax_reduce(bounds, 50, 4, exact);
    CHECK(r.pick.token == 0 && r.pick.status == 3);
    CHECK(merge_argmax(r.pick, high).status == 1 && merge_argmax(high, r.pick).token == 102);
    CHECK(screened_argmax_reduce({}, 0, 0, exact).pick.status == 2);
    bool refused = false;
    try { (void)screened_argmax_reduce(bounds, UINT32_MAX - 2, 4, exact); }
    catch (const std::overflow_error&) { refused = true; }
    CHECK(refused);
    values = {-0.0F, 0, -2, -3};
    bounds[0] = {2, 1};
    r = screened_argmax_reduce(bounds, 7, 4, exact);
    CHECK(r.pick.token == 7 && std::signbit(r.pick.value));
}

// Every length-four row over five scores, including all tie patterns.
static void exhaustive() {
    for (int code = 0; code < 625; ++code) {
        float v[4]{};
        LogitBounds bounds[4]{};
        int digits = code;
        for (int i = 0; i < 4; ++i) {
            v[i] = static_cast<float>(digits % 5 - 2);
            digits /= 5;
            bounds[i] = {v[i] - 0.5F, v[i] + 0.5F};
        }
        const auto expected = std::max_element(v, v + 4);
        for (std::size_t capacity = 1; capacity <= 4; ++capacity) {
            const auto r = screened_argmax_reduce(bounds, 42, capacity,
                [&](std::size_t i) { return v[i]; });
            CHECK(r.pick.status == 0 && r.pick.value == *expected);
            CHECK(r.pick.token == 42U + static_cast<unsigned>(expected - v));
        }
    }
}

static void adaptive() {
    static_assert(MtpAdaptiveKPolicy::max_k == 5);
    MtpAdaptiveKPolicy policy;
    CHECK(policy.select(1, 100, 0) == 0);
    for (int i = 0; i < 4; ++i) CHECK(policy.observe(1, i, 0.5F));
    // Prefix yields 1, 1.5, 1.75, 1.875, 1.9375. At cost 50 the
    // first additional half-token breaks even and target-only wins.
    constexpr float costs[]{50, 30, 12, 5, 2};
    for (int k = 0; k <= 4; ++k) CHECK(policy.select(1, 100, costs[k], 0) == k);
    CHECK(policy.select(1, 100, 0) == 4);
    CHECK(policy.observe(1, 4, 1) && policy.select(1, 100, 0) == 5);
    CHECK(policy.select(1, 100, 51) == 0);
    CHECK(policy.select(1, 100, 49) == 0);
    CHECK(policy.select(1, 100, 49, 0) == 1);
    CHECK(policy.select(3, 100, 0) == 0);
    CHECK(policy.observe(3, 0, 1) && policy.observe(4, 0, 0, 0.25F));
    CHECK(policy.alpha(3, 0) == 0.75 && policy.select(4, 100, 0) == 1);
    CHECK(!policy.observe(1, MtpAdaptiveKPolicy::max_k, 1) && !policy.observe(0, 0, 1));
    CHECK(!policy.observe(1, 0, std::numeric_limits<float>::quiet_NaN()));
    CHECK(policy.select(1, 0, 1) == 0 && policy.select(1, 1, -1) == 0);
    CHECK(policy.observe(1, 1, 0, 1) && policy.select(1, 100, 0) == 1);
    static_assert(plan_lm_head_tiles(5).last.row_mask == 31);
}

int main() {
    screening();
    exhaustive();
    adaptive();
    std::puts("screened argmax and adaptive K passed");
}
