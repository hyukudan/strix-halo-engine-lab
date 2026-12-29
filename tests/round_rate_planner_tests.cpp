#include "spec/round_rate_planner.hpp"

#include <array>
#include <cstdlib>
#include <iostream>
#include <limits>

namespace {
using namespace strix::spec;
constexpr Arm ar{}, mtp{Family::MTP, 3}, eagle{Family::Eagle3, 3}, flash{Family::DFlash, 3};
constexpr std::array legal{mtp};
constexpr Regime r{};

#define CHECK(expr) do { if (!(expr)) { std::cerr << __LINE__ << ": " #expr "\n"; std::exit(1); } } while (false)

void record(RoundRatePlanner& p, Arm a, unsigned committed, double us) {
    p.observe(r, {a, a.k, committed - 1, committed, us});
}

RoundRatePlanner seed(unsigned tokens, double us) {
    RoundRatePlanner p;
    for (Arm a : {ar, ar, mtp, mtp}) {
        CHECK(p.choose(r, legal, 128) == a);
        if (a == ar) record(p, ar, 1, 100);
        else record(p, mtp, tokens, us);
    }
    return p;
}

void rates() {
    auto fast = seed(1, 60); // All rejected, yet correction beats AR.
    CHECK(fast.choose(r, legal, 128) == ar);
    record(fast, ar, 1, 100);
    CHECK(fast.choose(r, legal, 128) == mtp);
    CHECK(fast.bin(r, mtp).tokens == 1.9);
    CHECK(fast.bin(r, mtp).us == 114);
    auto slow = seed(4, 500);
    for (int i = 0; i < 10; ++i) {
        CHECK(slow.choose(r, legal, 128) == ar);
        record(slow, ar, 1, 100);
    }
}

void rollback_and_reentry() {
    auto p = seed(3, 150);
    CHECK(p.choose(r, legal, 128) == ar);
    record(p, ar, 1, 100);
    CHECK(p.choose(r, legal, 128) == mtp);
    record(p, mtp, 3, 900); // Same acceptance, expensive restore.
    CHECK(p.choose(r, legal, 128) == mtp);
    record(p, mtp, 3, 900);
    CHECK(p.choose(r, legal, 128) == ar);
    record(p, ar, 1, 2000);
    CHECK(p.choose(r, legal, 128) == ar);
    record(p, ar, 1, 2000);
    CHECK(p.choose(r, legal, 128) == mtp);
    CHECK(p.choose(r, {}, 128) == ar);
}

void hysteresis() {
    auto p = seed(1, 96); // Less than 5% faster.
    for (int i = 0; i < 4; ++i) {
        CHECK(p.choose(r, legal, 128) == ar);
        record(p, ar, 1, 100);
    }
    record(p, mtp, 1, 50);
    CHECK(p.choose(r, legal, 128) == ar);
    record(p, mtp, 1, 200);
    CHECK(p.choose(r, legal, 128) == ar);
    record(p, mtp, 1, 10);
    CHECK(p.choose(r, legal, 128) == ar);
    CHECK(p.choose(r, legal, 128) == mtp);
}

void tails() {
    RoundRatePlanner cold;
    CHECK(cold.choose(r, legal, 16) == ar);
    auto p = seed(4, 200);
    CHECK(p.choose(r, legal, 16) == mtp);
    record(p, mtp, 1, 5000);
    CHECK(p.choose(r, legal, 4) == mtp);
    CHECK(p.choose(r, legal, 3) == ar);
    CHECK(p.choose(r, legal, 0) == ar);
    p.begin_request();
    CHECK(p.choose(r, legal, 16) == ar);
    const auto before = p.bin(r, ar);
    p.observe(r, {ar, 0, 0, 1, 500, true});
    p.observe(r, {ar, 0, 0, 1, 500, false, true});
    p.observe(r, {ar, 0, 0, 1, 500, false, false, true});
    record(p, ar, 1, 0);
    record(p, ar, 1, std::numeric_limits<double>::quiet_NaN());
    p.observe(r, {ar, 0, 0, 2, 1});
    CHECK(p.bin(r, ar).samples == before.samples);
    CHECK(p.bin(r, ar).us == before.us);
    CHECK(p.bin(r, ar).tokens == before.tokens);
}

void probes() {
    RoundRatePlanner p;
    constexpr std::array arms{Arm{Family::AR, 1}, Arm{Family::MTP, 0}, mtp, eagle, flash};
    for (Arm a : {ar, mtp, eagle, flash}) {
        for (int i = 0; i < 2; ++i) {
            CHECK(p.choose(r, arms, 128) == a);
            record(p, a, 1, a == ar ? 100 : 200);
        }
    }
    for (unsigned n = 8; n <= 96; ++n) {
        const Arm expected = n == 32 ? mtp : n == 64 ? eagle : n == 96 ? flash : ar;
        CHECK(p.choose(r, arms, 128) == expected);
        record(p, expected, 1, expected == ar ? 100 : 200);
    }
    for (Regime other : {Regime{1}, Regime{0,1}, Regime{0,0,1}, Regime{0,0,0,1},
                         Regime{0,0,0,0,2}, Regime{0,0,0,0,1,1}}) {
        CHECK(p.bin(other, ar).samples == 0);
        CHECK(p.choose(other, arms, 128) == ar);
    }
}

void mtp_rounds() {
    MtpRoundRate rate;
    rate.begin_request(1, true);
    std::size_t emitted = 1;
    unsigned captures = 0;
    auto run = [&](unsigned expected, unsigned accepted, unsigned count, bool capture = false) {
        CHECK(rate.choose(128, 10, emitted, captures) == expected);
        const auto start = std::chrono::steady_clock::time_point{};
        rate.start(start);
        emitted += count;
        captures += unsigned(capture);
        rate.finish(start + std::chrono::microseconds(100), accepted, emitted, captures);
    };
    run(0, 0, 1, true);
    run(0, 0, 1);
    run(0, 0, 1);
    run(1, 1, 2); // switch
    run(1, 1, 2, true);
    run(1, 1, 1); // EOS truncates the bonus
    run(1, 1, 2);
    run(1, 1, 2);
    run(0, 0, 1); // first challenge holds AR
    rate.begin_request(1, true);
    CHECK(rate.choose(16, 10, emitted, captures) == 1);
    CHECK(rate.choose(1, 10, emitted, captures) == 0);
    CHECK(rate.choose(16, 8192, emitted, captures) == 0);
}
} // namespace

int main() {
    rates();
    rollback_and_reentry();
    hysteresis();
    tails();
    probes();
    mtp_rounds();
}
