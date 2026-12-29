#include "../src/models/nemochonk/flash_limits.hpp"

using namespace strix::nemochonk::flash_fast;

constexpr std::size_t tp = 8192ULL * 5632 * 2;
constexpr std::size_t ep = 8192ULL * 1536 * 2;
static_assert(prefill_buffers_fit(8192, 8192, tp, tp, ep));
static_assert(prefill_buffers_fit(4096, 8192, tp, tp / 2, ep / 2));
static_assert(!prefill_rows_fit(0, 8192));
static_assert(!prefill_rows_fit(8193, 16384));
static_assert(!prefill_rows_fit(std::size_t{1} << 32, 16384));
static_assert(!prefill_buffers_fit(8192, 8191, tp, tp, ep));
static_assert(!prefill_buffers_fit(8192, 8192, tp - 1, tp, ep));
static_assert(!prefill_buffers_fit(8192, 8192, ep - 1, 0, ep));

static_assert(can_overlap_decode(true, 2, true, 'M', true));
static_assert(can_overlap_decode(true, 2, true, '*', true));
static_assert(!can_overlap_decode(false, 2, true, '*', true));
static_assert(!can_overlap_decode(true, 1, true, 'M', true));
static_assert(!can_overlap_decode(true, 2, false, 'M', true));
static_assert(!can_overlap_decode(true, 2, true, '-', true));
static_assert(!can_overlap_decode(true, 2, true, 'M', false));

int main() {}
