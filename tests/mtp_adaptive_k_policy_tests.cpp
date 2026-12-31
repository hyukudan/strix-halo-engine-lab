#include <strix/core/mtp_adaptive_k_policy.hpp>

#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <limits>

using Policy = strix::core::MtpAdaptiveKPolicy;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); \
    std::abort(); \
} } while (false)

constexpr bool ema_test() {
    Policy p;
    return p.select(1, 1, 0) == 0 && p.observe(1, 0, 1) &&
           p.observe(1, 0, 0) && p.alpha(1, 0) == 0.875 &&
           p.observe(1, 0, 0, 0.5f) && p.alpha(1, 0) == 0.4375 &&
           p.alpha(1, 1) == 0 && p.select(1, 1, 0.25f) == 1;
}
static_assert(ema_test());

static void fill(Policy& p, int batch, float value) {
    for (int i = 0; i < Policy::max_k; ++i)
        CHECK(p.observe(batch, i, value, 1));
}

static void rates() {
    Policy p;
    fill(p, 1, 0.99f);
    CHECK(p.select(1, 1, 0.1f) == 5);
    CHECK(p.select(1, 1, 2) == 0);
    fill(p, 1, 0.05f);
    CHECK(p.select(1, 1, 0.1f) == 0);
    fill(p, 1, 0);
    CHECK(p.select(1, 1, 0) == 0);
    fill(p, 1, 1);
    CHECK(p.select(1, FLT_MAX, FLT_MAX / 2) == 5);
    CHECK(p.select(1, 1, 1) == 0);
    CHECK(p.select(1, 1, 0) == 5);

    // Independent direct division oracle over nonuniform conditional rates.
    unsigned winners = 0;
    for (int mask = 0; mask < 32; ++mask) {
        double product = 1;
        double expected = 1;
        double best = 1;
        int winner = 0;
        for (int i = 0; i < 5; ++i) {
            const float a = (mask & (1 << i)) ? 0.95f : 0.08f;
            CHECK(p.observe(1, i, a, 1));
            product *= a;
            expected += product;
            const double rate = expected / (1 + (i + 1) * 0.125);
            if (rate > best) {
                best = rate;
                winner = i + 1;
            }
        }
        CHECK(p.select(1, 1, 0.125f, 0) == winner);
        winners |= 1U << winner;
    }
    CHECK(winners == 63U);
}

static void stability() {
    Policy p;
    CHECK(p.observe(1, 0, 1));
    CHECK(p.select(1, 1, 0.5f) == 1);
    for (int i = 0; i < 100; ++i) {
        CHECK(p.observe(1, 1, i % 2 ? 0.68f : 0.65f, 1));
        CHECK(p.select(1, 1, 0.5f) == 1);
    }
    CHECK(p.observe(1, 1, 0.9f, 1));
    CHECK(p.select(1, 1, 0.5f) == 2);
    CHECK(p.observe(1, 1, 0.65f, 1));
    CHECK(p.select(1, 1, 0.5f) == 2);
    CHECK(p.select(1, 1, 0.5f, 0) == 1);
    CHECK(p.select(1, 1, 1.001f) == 0);
    CHECK(p.select(1, 1, 0.99f) == 0);
    CHECK(p.select(1, 1, 0.8f) == 1);
}

static void buckets() {
    Policy p;
    for (int i = 0; i < 5; ++i) {
        const int c = 1 << i;
        fill(p, c, 0);
        for (int j = 0; j <= i; ++j) CHECK(p.observe(c, j, 1, 1));
    }
    for (int c = 1; c <= 32; ++c) {
        const int k = c == 1 ? 1 : c == 2 ? 2 : c <= 4 ? 3 : c <= 8 ? 4 : 5;
        CHECK(p.select(c, 1, 0.25f) == k);
    }
    CHECK(p.select(8, 1, 1) == 0);
    CHECK(p.select(8, 1, 0.99f) == 0);
    CHECK(p.select(16, 1, 0.99f) == 5);
    CHECK(p.select(1, 1, 0.99f) == 1);
}

static void invalid() {
    Policy p;
    fill(p, 1, 1);
    CHECK(p.select(1, 1, 0) == 5);
    const float bad[] = {-1, std::numeric_limits<float>::quiet_NaN(),
                         std::numeric_limits<float>::infinity()};
    for (float x : bad) {
        CHECK(!p.observe(1, 0, x));
        CHECK(!p.observe(1, 0, 0, x));
        CHECK(p.select(1, x, 0) == 0);
        CHECK(p.select(1, 1, x) == 0);
        CHECK(p.select(1, 1, 0, x) == 0);
    }
    CHECK(!p.observe(1, 0, 1.1f));
    CHECK(!p.observe(1, 0, 0, 0));
    CHECK(!p.observe(1, 0, 0, 2));
    CHECK(!p.observe(0, 0, 0));
    CHECK(!p.observe(1, -1, 0));
    CHECK(!p.observe(1, 5, 0));
    CHECK(p.alpha(-1, 0) == 0 && p.alpha(1, 5) == 0);
    CHECK(p.select(-1, 1, 0) == 0);
    CHECK(p.select(1, 0, 0) == 0);
    CHECK(p.select(1, 1, 0, 2) == 0);
    CHECK(p.alpha(1, 0) == 1 && p.select(1, 1, 0.99f) == 5);
}

int main() {
    rates();
    stability();
    buckets();
    invalid();
    std::puts("mtp_adaptive_k_policy_tests PASS");
}
