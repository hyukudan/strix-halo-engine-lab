#include "strix/spec/lookup/cohort_copy15_policy.hpp"

#include <numeric>

namespace {
using namespace strix::lookup;

void check(bool pass) {
    if (!pass) throw std::runtime_error("cohort copy15 check failed");
}

void seed(UncoupledCopy& copy) {
    std::array<unsigned, 31> source{};
    std::iota(source.begin(), source.end(), 1U);
    copy.append(source);
    copy.append(std::span(source).first(15));
}

void accept_all(std::size_t, std::span<const unsigned> rows, std::span<unsigned> target) {
    check(rows.size() == target.size());
    std::copy(rows.begin() + 1, rows.end(), target.begin());
    target.back() = 99;
}

void no_restore(std::size_t, unsigned) { check(false); }

void batch(unsigned mask) {
    std::array<UncoupledCopy, 4> histories;
    std::vector<CohortCopySlot> slots;
    std::vector<std::size_t> misses;
    for (unsigned i = 0; i < histories.size(); ++i) {
        if (mask & (1U << i)) seed(histories[i]);
        else misses.push_back(i);
        slots.push_back({histories[i], 16, 46, 100, 32});
    }
    unsigned launches = 0;
    const auto out = cohort_copy15_round(slots, [&](std::span<CohortCopyMiss> compact) {
        ++launches;
        check(compact.size() == misses.size());
        for (std::size_t j = 0; j < compact.size(); ++j) {
            auto& m = compact[j];
            check(m.slot == misses[j] && m.candidates.size() == 15);
            m.candidates[0] = 50U + static_cast<unsigned>(m.slot);
            m.count = 1;
        }
    }, accept_all, no_restore);
    check(launches == (misses.empty() ? 0U : 1U));
    for (unsigned i = 0; i < histories.size(); ++i) {
        const bool hit = (mask & (1U << i)) != 0;
        const auto& r = out[i];
        check(r.copied == hit && r.proposed == (hit ? 15U : 1U));
        check(r.accepted == r.proposed && r.pending == 99 && r.next_position == 47 + r.accepted);
        const auto& h = histories[i].history();
        check(h.tokens() == (hit ? 62U : 2U));
        check(h.at(h.tokens() - 1) == (hit ? 31U : 50U + i));
    }
}

void bounds() {
    UncoupledCopy a, b, c, d, e, f;
    seed(a);
    seed(b);
    seed(c);
    const std::array stops{19U};
    const CohortCopySlot slots[] = {
        {a, 16, 46, 100, 20, stops}, {b, 16, 46, 49, 20}, {c, 16, 46, 100, 1},
        {d, 19, 10, 100, 20, stops}, {e, 16, 10, 10, 20}, {f, 16, 10, 11, 20}};
    const auto out = cohort_copy15_round(slots, [](auto) { check(false); }, accept_all, no_restore);
    check(out[0].accepted == 3 && !out[0].pending && a.history().at(49) == 19);
    check(out[1].accepted == 2 && out[1].next_position == 49);
    check(out[2].accepted == 1 && !out[2].pending);
    check(!out[3].pending && !out[4].pending && !d.history().tokens() && !e.history().tokens());
    check(out[5].next_position == 11 && out[5].pending == 99 && f.history().tokens() == 1);
}

void rollback() {
    UncoupledCopy a, b, c;
    seed(a);
    seed(c);
    const CohortCopySlot slots[] = {{a, 16, 46, 100, 20}, {b, 8, 0, 100, 20}, {c, 16, 46, 100, 20}};
    auto draft = [](std::span<CohortCopyMiss> batch_rows) {
        check(batch_rows.size() == 1 && batch_rows[0].slot == 1);
        batch_rows[0].candidates[0] = 9;
        batch_rows[0].count = 1;
    };
    struct Cancel {};
    try {
        (void)cohort_copy15_round(slots, draft, [](auto i, auto rows, auto target) {
            if (i == 2) throw Cancel{};
            accept_all(i, rows, target);
        }, no_restore);
        check(false);
    } catch (Cancel&) {}
    check(a.history().tokens() == 46 && b.history().tokens() == 0 && c.history().tokens() == 46);
    check(a.stats().cancelled == 1 && c.stats().cancelled == 1);

    std::array<int, 3> restored{-1, -1, -1};
    const auto out = cohort_copy15_round(slots, draft, [](auto i, auto rows, auto target) {
        accept_all(i, rows, target);
        if (i == 0) target[2] = 88;
        if (i == 1) target[0] = 77;
    }, [&](std::size_t i, unsigned k) { restored[i] = static_cast<int>(k); });
    check(restored == std::array{2, 0, -1});
    check(out[0].next_position == 49 && out[0].pending == 88 && a.history().tokens() == 49);
    check(a.history().at(46) == 16 && a.history().at(47) == 17 && a.history().at(48) == 18);
    check(out[1].pending == 77 && b.history().tokens() == 1 && b.history().at(0) == 8);
    check(out[2].pending == 99 && c.history().tokens() == 62);
}
} // namespace

int main() {
    batch(15);
    batch(0);
    batch(5);
    bounds();
    rollback();
}
