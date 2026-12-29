#include "strix/core/q8_fast_admission.hpp"

#include <cstdio>

namespace {
using namespace strix::core::q8_fast;
using R = AdmissionReason;

constexpr Request valid(std::size_t t) {
    return {t, 192, t * 192, t * 12, true, true, true};
}

static_assert(admit(valid(8)) == R::admitted);
static_assert(admit(valid(16)) == R::admitted);
static_assert(admit({}) == R::not_fast);
static_assert(noexcept(admit({})));

int failures = 0;
void check(Request r, R expected, int line) {
    const auto actual = admit(r);
    if (actual != expected) {
        std::printf("line %d, T=%zu K=%zu: expected %d, got %d\n",
                    line, r.t, r.k, static_cast<int>(expected), static_cast<int>(actual));
        ++failures;
    }
}
#define CHECK(reason) check(r, R::reason, __LINE__)

void exercise(std::size_t t) {
    auto r = valid(t);
    CHECK(admitted);
    r.fast_profile = false;
    CHECK(not_fast);
    r = valid(t);
    r.force_exact = true;
    CHECK(exact_override);
    r = valid(t);
    r.force_bf16 = true;
    CHECK(bf16_override);
    r = valid(t);
    r.force_fp8 = true;
    CHECK(fp8_override);
    r = valid(t);
    r.backend_capable = false;
    CHECK(backend_unavailable);
    r = valid(t);
    r.q8_0_soa = false;
    CHECK(wrong_format);

    r = valid(t);
    --r.q_bytes;
    CHECK(insufficient_q);
    r.q_bytes = 0;
    CHECK(insufficient_q);
    r = valid(t);
    --r.scale_bytes;
    CHECK(insufficient_scales);
    r.scale_bytes = 0;
    CHECK(insufficient_scales);

    r = valid(t);
    constexpr std::size_t widths[] = {0, 1, 32, 63, 65, 96, 191};
    for (auto k : widths) {
        r.k = k;
        CHECK(invalid_k);
    }
    r.k = 64;
    CHECK(admitted);
    constexpr auto max_size = static_cast<std::size_t>(-1);
    r.q_bytes = r.scale_bytes = max_size;
    r.k = UINT_MAX / t + 1;
    if constexpr (sizeof(std::size_t) > sizeof(unsigned)) {
        CHECK(admitted);
    } else {
        CHECK(overflow);
    }
    r.k += 64;
    CHECK(overflow);
    r.k = max_size / t + 1;
    CHECK(overflow);
    r.k = max_size - 63;
    CHECK(overflow);
}
} // namespace

int main() {
    exercise(8);
    exercise(16);
    auto r = valid(16);
    constexpr std::size_t tiles[] = {0, 1, 4, 7, 9, 15, 17, 32, static_cast<std::size_t>(-1)};
    for (auto t : tiles) {
        r.t = t;
        CHECK(unsupported_t);
    }
    if (failures) return 1;
    std::puts("q8_fast_admission_tests: PASS");
    return 0;
}
