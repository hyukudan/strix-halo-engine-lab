// DS41 prefill W4A4 resident codes: the budget clamps to the host's MemAvailable and keeps the host floor, the layer
// count fits the budget, and the admission check does not wrap (include/strix/ds41_w4a4_cache.hpp).
#include "strix/ds41_w4a4_cache.hpp"

#include <cstdio>

namespace {

namespace cache = strix::ds41::w4a4_cache;
namespace hm = strix::host_memory;
constexpr std::uint64_t kGiB = hm::kGiB;
int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

hm::Reading host(std::uint64_t total, std::uint64_t available) {
    hm::Reading r;
    r.total = total;
    r.free = available;
    r.available = available;
    r.ok = true;
    return r;
}

}  // namespace

int main() {
    const hm::Reading unread{};
    // Reserve: max(6 GiB, total / 16), raised to the host floor when meminfo is readable.
    expect(cache::reserve_bytes(64U * kGiB, unread) == 6U * kGiB, "reserve: 6 GiB minimum");
    expect(cache::reserve_bytes(128U * kGiB, unread) == 8U * kGiB, "reserve: total / 16");
    expect(cache::reserve_bytes(32U * kGiB, host(512U * kGiB, 400U * kGiB)) == 16U * kGiB, "reserve: host floor wins");

    // Unreadable meminfo: the device reading alone (free - reserve - held back).
    expect(cache::budget(40U * kGiB, 128U * kGiB, 2U * kGiB, unread) == 30U * kGiB, "budget: device only");
    // MemAvailable below device free clamps the room; the result leaves at least the floor + held back in MemAvailable.
    const hm::Reading tight = host(128U * kGiB, 20U * kGiB);
    const std::uint64_t b = cache::budget(40U * kGiB, 128U * kGiB, 2U * kGiB, tight);
    expect(b == 10U * kGiB, "budget: clamped to MemAvailable");
    expect(tight.available - b >= hm::floor_bytes(tight.total) + 2U * kGiB, "budget: host floor kept");
    // Saturation: nothing when the room does not cover the reserve or the held-back bytes.
    expect(cache::budget(5U * kGiB, 64U * kGiB, 0U, unread) == 0U, "budget: below reserve");
    expect(cache::budget(10U * kGiB, 64U * kGiB, 4U * kGiB, unread) == 0U, "budget: reserve + held back exactly");
    expect(cache::budget(40U * kGiB, 64U * kGiB, ~std::uint64_t{0}, unread) == 0U, "budget: huge held back");

    // Fit: masked layers in order, held buffers free, stops at the first that does not fit, at most `want`.
    const std::vector<std::uint8_t> mask{1, 0, 1, 1, 1, 1};
    const std::vector<std::uint8_t> none(6, 0);
    std::vector<std::uint8_t> held(6, 0);
    held[3] = 1;
    expect(cache::fit(mask, none, 64U, 3U, 7U) == 2U, "fit: budget for two");
    expect(cache::fit(mask, held, 64U, 3U, 7U) == 3U, "fit: a held buffer is free");
    expect(cache::fit(mask, held, 2U, 3U, 100U) == 2U, "fit: at most want");
    expect(cache::fit(mask, none, 64U, 3U, 0U) == 0U, "fit: no budget");
    expect(cache::fit(mask, none, 64U, 3U, 100U) == 5U, "fit: every masked layer");
    expect(cache::fit(mask, std::vector<std::uint8_t>(3, 0), 64U, 1U, 100U) == 2U, "fit: shorter held vector bounds");

    // check_w4a4: need + headroom <= free, no wrap; a failure with held buffers is what evicts them before declining.
    static_assert(cache::fits(1U, 2U, 3U) && !cache::fits(2U, 2U, 3U) && !cache::fits(0U, 4U, 3U));
    static_assert(!cache::fits(~std::uint64_t{0}, 2U, 3U));
    const std::uint64_t free_before = 4U * kGiB, buffers = 2U * 3U * kGiB;
    expect(!cache::fits(7U * kGiB, kGiB, free_before) && cache::fits(7U * kGiB, kGiB, free_before + buffers),
           "check: freeing resident codes turns a decline into an admission");

    if (failures != 0) return 1;
    std::puts("ds41 w4a4 cache checks pass");
    return 0;
}
