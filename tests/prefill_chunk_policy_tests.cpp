#include "strix/core/prefill_chunk_policy.hpp"

#include <cstdio>

namespace {
using namespace strix::core;
using Route = PrefillRoute;
using Error = PrefillRefusal;
constexpr std::uint64_t MiB = 1ULL << 20;
constexpr auto GiB = 1024 * MiB;

static_assert(pair_prefill_tier(Route::halo_tp2, 8192, 12*GiB, 12*GiB, MiB, 4*GiB) == 8192);
static_assert(pair_prefill_tier(Route::halo_ep2, 8192, 11*GiB, 12*GiB, MiB, 4*GiB) == 4096);
static_assert(pair_prefill_tier(Route::halo_tp2, 4096, 12*GiB, 3*GiB, MiB, 4*GiB) == 2048);
static_assert(pair_prefill_tier(Route::halo_ep2, 4096, GiB, 12*GiB, MiB, 4*GiB) == 0);

// Synthetic post-load free memory, independent of physical capacity.
constexpr PrefillChunkRequest rtx96{Route::cuda_single, 8192, 72 * GiB, 4 * GiB, MiB};
constexpr PrefillChunkRequest rtx4090_24{Route::cuda_single, 8192, 5 * GiB, 2 * GiB, MiB};
constexpr PrefillChunkRequest halo_uma{Route::hip_single, 8192, 16 * GiB, 8 * GiB, MiB};
static_assert(select_prefill_chunk(rtx96).rows == 2048);
static_assert(select_prefill_chunk(rtx4090_24).rows == 2048);
static_assert(select_prefill_chunk(halo_uma).rows == 2048);
static_assert(noexcept(select_prefill_chunk(halo_uma)));

int failures = 0;
void check(PrefillChunkRequest input, std::uint32_t expected, Error reason = Error::none) {
    const auto result = select_prefill_chunk(input);
    if (result.reason != reason || result.rows != expected ||
        result.workspace_bytes != expected * input.bytes_per_row) {
        std::fprintf(stderr, "route %u remaining %u free %llu alignment %u: rows/error %u/%u expected %u/%u\n",
                     unsigned(input.route), input.remaining, static_cast<unsigned long long>(input.free_bytes),
                     input.alignment, result.rows, unsigned(result.reason), expected, unsigned(reason));
        ++failures;
    }
}

void boundaries(PrefillChunkRequest q, unsigned ceiling, unsigned tile) {
    check(q, ceiling);
    q.free_bytes = q.headroom_bytes + ceiling * MiB;
    check(q, ceiling);
    --q.free_bytes;
    check(q, ceiling - tile);
    q.free_bytes = q.headroom_bytes + 2048 * MiB;
    check(q, 2048);
    q.free_bytes = q.headroom_bytes + 191 * MiB;
    check(q, 128);
    q.remaining = 191;
    check(q, 191);
    --q.free_bytes;
    check(q, 128);
    q.free_bytes = q.headroom_bytes + tile * MiB;
    check(q, tile);
    --q.free_bytes;
    check(q, 0, Error::insufficient_memory);
    q.remaining = tile - 1;
    check(q, tile - 1);
    q.remaining = 1;
    check(q, 1);
    q.free_bytes = q.headroom_bytes;
    check(q, 0, Error::insufficient_memory);
    --q.free_bytes;
    check(q, 0, Error::headroom_exceeds_free);
}
constexpr bool schedules(Route route, unsigned limit) {
    PrefillChunkRequest a{route, 16391, 9007, 7, 1, 0, 64, limit};
    PrefillChunkRequest b{route, 16391, 24600, 24, 3, 0, 128, 8192};
    while (a.remaining) {
        const auto x = select_pair_prefill_chunk(a, b);
        const auto y = select_pair_prefill_chunk(b, a);
        const auto expected = a.remaining < limit ? a.remaining : limit;
        if (x.reason != Error::none || y.reason != Error::none ||
            x.rows != expected || y.rows != expected ||
            x.workspace_bytes[0] != expected || x.workspace_bytes[1] != 3U * expected ||
            y.workspace_bytes[0] != x.workspace_bytes[1] ||
            y.workspace_bytes[1] != x.workspace_bytes[0]) return false;
        a.remaining -= x.rows;
        b.remaining -= y.rows;
        a.pos0 += x.rows;
        b.pos0 += y.rows;
    }
    return b.remaining == 0 && a.pos0 == 16391 && b.pos0 == a.pos0;
}

constexpr bool pair_limits(Route route) {
    PrefillChunkRequest a{route, 9000, 200, 8, 1, 0, 64};
    auto b = a;
    b.free_bytes = 9000;
    b.alignment = 128;
    if (select_pair_prefill_chunk(a, b).rows != 128) return false;
    a.free_bytes = 72;
    if (select_pair_prefill_chunk(a, b).reason != Error::insufficient_memory) return false;
    a.free_bytes = 9000;
    b.bytes_per_row = 2;
    if (select_pair_prefill_chunk(a, b).rows != 4096) return false;
    b.max_rows = 3072;
    if (select_pair_prefill_chunk(a, b).reason != Error::invalid_ceiling) return false;
    b.max_rows = 0;
    b.pos0 = 1;
    if (select_pair_prefill_chunk(a, b).reason != Error::schedule_mismatch) return false;
    b.pos0 = 0;
    --b.remaining;
    if (select_pair_prefill_chunk(a, b).reason != Error::schedule_mismatch) return false;
    ++b.remaining;
    b.free_bytes = 0;
    return select_pair_prefill_chunk(a, b).reason == Error::headroom_exceeds_free;
}
} // namespace

int main() {
    constexpr Route routes[]{Route::halo_ep2, Route::halo_tp2};
    for (auto route : routes) {
        if (!pair_limits(route) || !schedules(route, 2048) ||
            !schedules(route, 4096) || !schedules(route, 8192)) {
            std::fprintf(stderr, "pair schedule failed for route %u\n", unsigned(route));
            return 1;
        }
    }
    boundaries(rtx96, 2048, 64);
    boundaries(rtx4090_24, 2048, 64);
    boundaries(halo_uma, 2048, 64);
    auto q = halo_uma;
    q.route = Route::halo_ep2;
    boundaries(q, 4096, 128);
    q.route = Route::halo_tp2;
    boundaries(q, 4096, 128);
    q.alignment = 64;
    boundaries(q, 4096, 64);
    q = rtx96;
    q.alignment = 128;
    boundaries(q, 2048, 128);
    q.alignment = 96;
    check(q, 0, Error::invalid_alignment);
    q = rtx96;
    q.route = static_cast<Route>(255);
    check(q, 0, Error::invalid_route);
    q = {Route::hip_single, 0, UINT64_MAX, 0, 1};
    check(q, 0, Error::empty_prompt);
    q.remaining = UINT32_MAX;
    check(q, 2048);
    q.pos0 = 1;
    check(q, 0, Error::position_overflow);
    q.pos0 = UINT32_MAX - 2;
    q.remaining = 2;
    q.bytes_per_row = 0;
    check(q, 0, Error::zero_row_cost);
    q.bytes_per_row = UINT64_MAX / 2;
    q.headroom_bytes = 1;
    check(q, 2);
    ++q.bytes_per_row;
    check(q, 0, Error::workspace_overflow);
    q.remaining = 1;
    q.bytes_per_row = UINT64_MAX;
    check(q, 0, Error::insufficient_memory);
    q.headroom_bytes = 0;
    check(q, 1);
    if (failures) return 1;
    std::puts("prefill_chunk_policy_tests PASS");
    return 0;
}
