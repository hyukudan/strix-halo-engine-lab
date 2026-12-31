#include "strix/weight/rot_lut_adaptive_rot.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>

namespace a = strix::weight::rot_lut::adaptive;

static void check(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "failed at line %d\n", line);
        std::exit(1);
    }
}
#define CHECK(x) check((x), __LINE__)

static double error(const a::Block& x, const a::Block& y) {
    double sum = 0;
    for (unsigned i = 0; i < x.size(); ++i) {
        const double d = double(x[i]) - y[i];
        sum += d * d;
    }
    return sum;
}

static a::Encoded plain(const a::Block& x, unsigned id) {
    a::Encoded q{{}, id};
    auto y = x;
    if (!id) a::lut::rotate(y);
    else y = a::rotate(x, id);
    CHECK(a::fit::search<a::Book>(y.data(), q.pairs) == a::fit::Status::ok);
    return q;
}

static void measure(unsigned kind, const char* name) {
    std::mt19937 rng(103 + kind);
    const auto uniform = [&] { return (rng() + 0.5) / 4294967296.0; };
    const auto normal = [&] {
        return static_cast<float>(std::sqrt(-2 * std::log(uniform())) * std::cos(6.283185307179586 * uniform()));
    };
    constexpr unsigned count = 256;
    double before = 0, after = 0;
    unsigned conditioned = 0;
    for (unsigned n = 0; n < count; ++n) {
        a::Block x{};
        float prev = normal();
        for (auto& v : x) {
            v = kind == 0 ? 0.98F * prev + 0.199F * normal() : normal();
            prev = v;
        }
        if (kind == 2) x[n % 64] = static_cast<float>((n % 2 ? -10 : 10) / std::sqrt(0.01 + uniform()));
        auto reference = x;
        a::lut::rotate(reference);
        CHECK(a::rotate(x, 0) == reference);
        const auto q = a::encode(x);
        const auto r = a::encode(x);
        const auto y = a::rotate(x, q.id);
        CHECK(error(x, a::inverse(y, q.id)) < 1e-12 * error(x, {}));
        CHECK(q.id == r.id && q.pairs.scale == r.pairs.scale && q.pairs.code == r.pairs.code);
        const double base = error(x, a::decode(plain(x, 0)));
        const double loss = error(x, a::decode(q));
        CHECK(loss <= base);
        if (loss < error(x, a::decode(plain(x, q.id)))) ++conditioned;
        before += base;
        after += loss;
    }
    before /= count * 64;
    after /= count * 64;
    std::printf("%s MSE %.9g -> %.9g RMSE %.9g -> %.9g conditioned %u\n",
                name, before, after, std::sqrt(before), std::sqrt(after), conditioned);
    CHECK(after < 0.95 * before);
    CHECK(kind != 2 || conditioned > 0);
}

template<class E, class F>
static void rejects(F f) {
    try { f(); } catch (const E&) { return; }
    CHECK(false);
}

int main() {
    a::Block x{};
    const auto zero = a::encode(x);
    CHECK(!zero.id && !zero.pairs.scale && a::decode(zero) == x);
    for (unsigned id = 0; id < a::signs.size(); ++id) {
        for (unsigned i = 0; i < 64; ++i) {
            x[i] = 1;
            CHECK(a::inverse(a::rotate(x, id), id) == x);
            x[i] = 0;
        }
    }
    rejects<std::invalid_argument>([] { a::decode({{}, 16}); });
    rejects<std::invalid_argument>([] { a::decode({{{}, 1}, 0}); });
    rejects<std::invalid_argument>([] { a::decode({{{32}, 8}, 0}); });
    x[0] = std::numeric_limits<float>::quiet_NaN();
    rejects<std::invalid_argument>([&] { a::encode(x); });
    x.fill(1e8F);
    rejects<std::overflow_error>([&] { a::encode(x); });
    measure(0, "correlated");
    measure(1, "Gaussian");
    measure(2, "heavy-tail");
}
