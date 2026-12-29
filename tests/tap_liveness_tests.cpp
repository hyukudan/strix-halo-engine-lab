#include "strix/moe/tap_liveness.hpp"

#include <cstdio>


namespace {
using namespace strix::moe::tap_liveness;
using enum Role;
using enum Status;

constexpr bool boundaries() {
    Buffer b[]{{taps, 0, 2, 8}, {up, 2, 4, 8}};
    if (validate(b).status != valid_alias || validate(b).peak != 8) return false;
    if (!b[0].consume(1) || b[0].end != 2 || !b[0].consume(2)) return false;
    b[1].offset = 7;
    const auto r = validate(b);
    if (r.status != conflict || r.first != 0 || r.second != 1) return false;
    b[1].offset = 8;
    if (validate(b).status != disjoint || validate(b).peak != 16) return false;
    if (b[1].consume(1) || b[1].consume(~Stage{0}) || b[1].end != 4) return false;
    b[1].offset = 2;
    b[1].bytes = 1;
    return validate(b).status == conflict;
}

constexpr bool empty_and_invalid() {
    Buffer b[]{{router, 0, 3, 0, max_bytes}, {latent, 2, 2, max_bytes, 42}};
    if (validate(b).peak != 0 || pack(b).status != disjoint) return false;
    b[0].bytes = 12;
    if (pack(b).peak != 12 || validate(b).status != disjoint) return false;
    b[1].end = 1;
    b[1].bytes = 0;
    return validate(b).status == invalid_interval && pack(b).status == invalid_interval;
}

constexpr bool limits() {
    Buffer b[]{{router, 0, 2, max_bytes - 1}, {up, 1, 3, 1, max_bytes}};
    if (validate(b).status != overflow) return false;
    const auto r = pack(b);
    if (r.status != disjoint || r.peak != max_bytes || b[1].offset != max_bytes - 1)
        return false;
    b[1].bytes = 2;
    if (pack(b).status != overflow || b[1].offset != max_bytes - 1) return false;
    b[1].start = 2;
    return pack(b).status == valid_alias && validate(b).peak == max_bytes - 1;
}

constexpr bool fragmented() {
    // First fit puts the long-lived byte between two reusable regions (peak 4).
    Buffer b[]{{up, 0, 1, 1}, {residual, 0, 2, 1}, {down, 1, 2, 2}};
    if (pack(b).peak != 3 || validate(b).status != valid_alias) return false;
    const Bytes x = b[0].offset, y = b[1].offset, z = b[2].offset;
    return pack(b).peak == 3 && b[0].offset == x && b[1].offset == y && b[2].offset == z;
}

constexpr bool nano() {
    // Illustrative tile sizes. Routing and latent feed up, then down and
    // shared expert outputs meet at the residual add. Taps survive the head.
    constexpr Bytes k = 1024;
    Buffer b[]{{residual, 0, 8, 8*k}, {taps, 0, 1, 4*k}, {router, 1, 3, k},
               {latent, 1, 3, 3*k}, {up, 2, 4, 16*k}, {down, 3, 6, 4*k},
               {shexp, 4, 6, 8*k}, {lm_head, 7, 8, 20*k}};
    if (!b[1].consume(8) || b[1].end != 9) return false;
    const auto r = pack(b);
    if (r.status != valid_alias || r.peak != 32*k || !validate(b).ok()) return false;
    b[7].offset = b[1].offset;
    const auto bad = validate(b);
    return bad.status == conflict && bad.first == 1 && bad.second == 7;
}

static_assert(boundaries());
static_assert(empty_and_invalid());

static_assert(limits());
static_assert(fragmented());
static_assert(nano());
} // namespace

int main() {
    if (!boundaries() || !empty_and_invalid() || !limits() || !fragmented() || !nano())
        return 1;
    std::puts("tap_liveness: 5 suites passed");
}
