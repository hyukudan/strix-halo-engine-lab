#include "strix/spec/verify/device_window_accept.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace {
using namespace strix::spec;
using Id = std::uint32_t;

void check(bool ok) {
    if (!ok) throw std::runtime_error("deferred bonus mismatch");
}

void greedy() {
    constexpr Id K = 5;
    BonusSummary<2> rows[K + 1]{};
    Id targets[K + 1]{}, drafts[K]{};
    for (Id i = 0; i <= K; ++i) {
        float logits[8]{};
        logits[i] = logits[7] = 2;
        targets[i] = static_cast<Id>(std::max_element(logits, logits + 8) - logits);
        rows[i].capture_argmax(targets[i]);
    }
    for (Id k = 0; k <= K; ++k) {
        for (Id j = 0; j < K; ++j) drafts[j] = j == k ? 7 : targets[j];
        const auto ref = device_accept_round(drafts, K, targets, nullptr, 0, 9);
        const auto slot = resolve_window_bonus(device_accept_prefix(drafts, K, targets, nullptr, 0),
            9, rows, {true}, 0, 0, [](Id, double) -> Id { throw std::runtime_error("greedy scan"); });
        check(slot.accepted == k && slot.bonus == ref.bonus && slot.next_input == ref.next_input &&
              slot.round == ref.round);
    }
}

using Mass = std::array<double, 4>;
Id reference(const Mass& p, double u) {
    double sum = 0;
    for (Id j = 0; j < p.size(); ++j) {
        sum += p[j];
        if (u < sum) return j;
    }
    return 3;
}

void exhaustive() {
    // All positive four-token distributions on a 1/32 grid, including ties.
    for (int a = 1; a < 30; ++a)
    for (int b = 1; a + b < 31; ++b)
    for (int c = 1; a + b + c < 32; ++c) {
        Mass p{a / 32., b / 32., c / 32., (32 - a - b - c) / 32.};
        BonusSummary<2> row;
        for (Id j = 0; j < 4; ++j) row.observe(j, p[j]);
        Mass actual{};
        for (int i = 0; i < 32; ++i) {
            for (double u : {i / 32., std::nextafter((i + 1) / 32., 0.)}) {
                const auto token = deferred_bonus(&row, 0, {true, true}, u,
                    [&](Id, double draw) { check(draw == u); return reference(p, draw); });
                check(token == reference(p, u));
                actual[token] += 1. / 64;
            }
        }
        for (Id j = 0; j < 4; ++j) check(std::abs(actual[j] - p[j]) <= 1e-12);
    }
}

void sampled() {
    const Mass p{0.12, 0.41, 0.09, 0.38};
    const Id ids[]{0, 1, 2, 3};
    BonusSummary<2> rows[3]{};
    PreparedBonusRow full[3]{};
    full[2] = {ids, p.data(), 4, 17};
    constexpr BonusPolicy policy{true, true};
    rows[2] = capture_bonus_row<2>(full[2], policy);
    Mass counts{};
    Id misses = 0;
    for (Id i = 0; i < 100000; ++i) {
        const auto u = strix::speculation_rng_detail::uniform(123, i + 2,
            strix::SpeculationRandomDrawClass::serial_target);
        const auto slot = resolve_window_bonus(2, 1, rows, policy, 123, i,
            [&](Id k, double draw) {
                ++misses;
                check(k == 2 && draw == u);
                return PreparedBonusFallback{full, policy}(k, draw);
            });
        check(slot.bonus == reference(p, u));
        ++counts[slot.bonus];
    }
    check(misses == counts[0] + counts[2] && misses && misses < 100000);
    double chi = 0;
    for (Id j = 0; j < 4; ++j) {
        const double expected = 100000 * p[j];
        const double d = counts[j] - expected;
        chi += d * d / expected;
    }
    std::printf("chi2=%.9f df=3 misses=%u paired mismatches=0\n", chi, misses);
    check(chi < 16.267);
    rows[2].capture_argmax(1);
    for (bool sample : {false, true}) {
        for (auto flag : {&BonusPolicy::masked, &BonusPolicy::penalties,
                          &BonusPolicy::logprobs, &BonusPolicy::residual}) {
            BonusPolicy guarded{true, sample};
            guarded.*flag = true;
            check(deferred_bonus(rows, 2, guarded, .2, PreparedBonusFallback{full, guarded}) == 17);
        }
        check(deferred_bonus(rows, 2, {false, sample}, .2, [](Id, double) { return 18U; }) == 18);
    }
}
} // namespace

int main() {
    greedy();
    exhaustive();
    sampled();
}
