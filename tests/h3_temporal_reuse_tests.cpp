#include <strix/h3/h3_temporal_reuse_policy.hpp>

#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

using namespace strix::h3;
using enum strix::h3::TemporalAction;

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

static void calibration() {
    TemporalReuseGate gate({true, 0.25, 4}, 6);
    // Constant norm 16. Each transfer moves one unit in two coordinates.
    const float a[]{8, -8}, b[]{9, -7}, c[]{10, -6}, d[]{11, -5};
    check(gate.decide(0, a, true) == compute, "first");
    check(gate.decide(1, b, true) == reuse, "below threshold");
    check(gate.decide(2, c, true) == compute, "equality must reset");
    check(gate.decide(3, d, true) == reuse, "fresh budget");
    check(gate.decide(4, a, true) == compute, "above threshold");
    check(gate.decide(5, a, true) == compute, "last");

    TemporalReuseGate adjacent({true, 0.30, 4}, 4);
    check(adjacent.decide(0, a, false) == compute &&
          adjacent.decide(1, b, true) == reuse &&
          adjacent.decide(2, c, true) == reuse, "compare with skipped step");
}

static void guards() {
    const float x[]{1}, zero[]{0}, bad[]{std::numeric_limits<float>::quiet_NaN()};
    check(!TemporalReusePolicy{}.enabled, "reuse requires opt-in");
    for (auto policy : {TemporalReusePolicy{}, TemporalReusePolicy{false, 1, 2},
                        TemporalReusePolicy{true, 0, 2},
                        TemporalReusePolicy{true, 1, 0}, TemporalReusePolicy{true, bad[0], 2}}) {
        TemporalReuseGate off(policy, 3);
        check(off.decide(0, x, true) == compute && off.decide(1, x, true) == compute,
              "inactive policy");
    }
    TemporalReuseGate gate({true, 2, 4}, 12);
    check(gate.decide(0, x, true) == compute, "start");
    check(gate.decide(1, x, false) == compute, "missing residual");
    check(gate.decide(3, x, true) == compute, "gap");
    check(gate.decide(4, bad, true) == compute, "invalid input");
    check(gate.decide(5, zero, true) == compute, "invalid prior");
    check(gate.decide(6, x, true) == compute, "zero norm");
    check(gate.decide(7, {}, true) == compute, "empty input");
    check(gate.decide(8, x, true) == compute, "missing prior");
    check(gate.decide(9, std::array{1.f, 1.f}, true) == compute, "shape change");
}

static void schedule(const char* name, const std::string& expected) {
    TemporalReuseGate gate({true, 0.05, 2}, expected.size());
    auto replay = [&] {
        std::string trace;
        for (std::size_t i = 0; i < expected.size(); ++i) {
            const float input[]{100.f + static_cast<float>(i)};
            trace += gate.decide(i, input, true) == reuse ? 'R' : 'C';
        }
        return trace;
    };
    const auto trace = replay();
    check(trace == expected, "skip bound or endpoint");
    check(trace == replay(), "deterministic replay");
    std::cout << name << " synthetic CPU trace " << trace << " theoretical DiT steps saved "
              << std::count(trace.begin(), trace.end(), 'R') << '/' << trace.size() << '\n';
}

int main() {
    calibration();
    guards();
    schedule("Image", "CRRCRC");
    schedule("Video", "CRRCRRCRRCRRCRRC");
}
