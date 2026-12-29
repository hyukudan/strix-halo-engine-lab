#include "strix/attn/splitkv_plan.hpp"

using Plan = strix::attn::SplitKVPlan<64>;
constexpr auto tail = Plan::make(256, 4, 17, 3, 2);
static_assert(!tail.error && tail.chunk == 5 && 17 - 3 * tail.chunk == 2);
static_assert(tail.scalar_bytes == 24 * sizeof(float));
static_assert(tail.output_bytes == 256 * tail.scalar_bytes);
static_assert(tail.workspace_bytes == tail.output_bytes + 2 * tail.scalar_bytes);
static_assert(!Plan::make(256, 4, 17, 3, 2, tail.workspace_bytes).error);
static_assert(Plan::make(256, 4, 17, 3, 2, tail.workspace_bytes - 1).error != nullptr);

constexpr auto sparse = Plan::make(256, 64, 1, 1, 1);
static_assert(!sparse.error && sparse.chunk == 1 && sparse.splits == 64);
static_assert(sparse.scalar_bytes == 64 * sizeof(float));
static_assert(Plan::make(256, 1, 0, 1, 1).error != nullptr);
static_assert(Plan::make(128, 1, 1, 1, 1).error != nullptr);
static_assert(Plan::make(256, 0, 1, 1, 1).error != nullptr);
static_assert(Plan::make(256, 65, 1, 1, 1).error != nullptr);
static_assert(Plan::make(256, 1, 1, 0, 1).error != nullptr);
static_assert(Plan::make(256, 1, 1, 1, 0).error != nullptr);
constexpr auto last = (std::numeric_limits<unsigned>::max)();
static_assert(Plan::make(256, 1, last, 1, 1).error != nullptr);
static_assert(Plan::make(256, 64, last - 62, 1, 1).error != nullptr);
static_assert(!Plan::make(256, 64, last - 63, 1, 1).error);
constexpr auto largest = (std::numeric_limits<std::size_t>::max)();
static_assert(Plan::make(256, 1, 1, 1, largest / 1032 + 1).error != nullptr);
static_assert(Plan::make(256, 64, 1, largest, 2).error != nullptr);

int main() {}
