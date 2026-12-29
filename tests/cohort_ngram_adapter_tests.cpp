#include "strix/serve/cohort_ngram_adapter.hpp"

#include <cstdlib>
#include <stdexcept>

namespace {
using Adapter = strix::serve::CohortNgramAdapter;

void check(bool ok) {
    if (!ok) throw std::runtime_error("cohort ngram check failed");
}

void configure(const char* value) {
    constexpr auto key = "STRIX_NANO_MULTISLOT_NGRAM";
#ifdef _WIN32
    check(_putenv_s(key, value) == 0);
#else
    check((*value ? setenv(key, value, 1) : unsetenv(key)) == 0);
#endif
}

template<class Error, class F>
void expect_error(F action) {
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("missing lane error");
}
} // namespace

int main() {
    configure("");
    Adapter cohort(4, 32);
    check(cohort.enabled());
    constexpr Adapter::Token prefix[]{1, 2, 3, 9};
    constexpr Adapter::Token suffix[]{1, 2, 3};
    constexpr Adapter::Token other[]{1, 2, 3, 7, 1, 2, 3};
    constexpr std::size_t order[]{3, 0};
    cohort.admit(3, prefix);
    cohort.append(3, suffix);
    cohort.admit(0, suffix);
    const auto batch = cohort.plan(order);
    check(batch && batch->count == 2 && batch->verify_rows == 3);
    check(batch->lanes[0].slot == 3 && batch->lanes[0].row == 0 && batch->lanes[0].draft == 9U);
    check(batch->lanes[1].slot == 0 && batch->lanes[1].row == 2 && !batch->lanes[1].draft);
    check(cohort.propose(3) == 9U);
    cohort.admit(0, other);
    cohort.evict(3);
    expect_error<std::logic_error>([&] { (void)cohort.plan(order); });
    expect_error<std::logic_error>([&] { cohort.append(3, suffix); });
    cohort.admit(3, suffix);
    check(!cohort.propose(3) && cohort.propose(0) == 7U);
    cohort.reset(0);
    cohort.append(0, suffix);
    check(!cohort.propose(0));
    cohort.admit(0, other);
    cohort.admit(0, suffix);
    check(!cohort.propose(0));
    constexpr std::size_t duplicate[]{0, 0};
    expect_error<std::invalid_argument>([&] { (void)cohort.plan(duplicate); });
    expect_error<std::out_of_range>([&] { cohort.admit(4); });

    configure("0");
    Adapter disabled(4, 0); // No history construction even with invalid capacity.
    check(!disabled.enabled() && cohort.enabled());
    disabled.admit(3, other);
    disabled.append(3, suffix);
    check(!disabled.propose(3) && !disabled.plan(order));
    disabled.reset(3);
    disabled.evict(3);
    configure("1");
    check(Adapter(4, 32).enabled());
}
