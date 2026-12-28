#include "strix/core/prefill_chunk_policy.hpp"

#include <cstdio>

namespace {
using namespace strix::core;
using Route = PrefillRoute;
using Error = PrefillRefusal;
constexpr std::uint64_t MiB = 1ULL << 20;
constexpr auto GiB = 1024 * MiB;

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
} // namespace

int main() {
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
