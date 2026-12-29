#include "strix/exec/ragged_batch_plan.hpp"
#include "strix/hip/wgp_stream_mask_policy.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using strix::exec::plan_ragged_batch;
using Plan = strix::exec::RaggedBatchPlan;
using Slots = std::vector<Plan::Prefix>;

void check(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "check failed at line %d\n", line);
        std::exit(1);
    }
}
#define CHECK(expr) check((expr), __LINE__)

void verify(const Slots& slots, std::size_t width) {
    const auto result = plan_ragged_batch(slots, width);
    CHECK(result.has_value());
    const auto& plan = *result;
    std::array<std::uint64_t, Plan::capacity> packed{}, restored{};
    for (std::size_t r = 0; r < plan.row_count; ++r) {
        const auto s = plan.row_to_slot[r];
        CHECK(s < slots.size() && slots[s] && plan.slot_to_row[s] == r);
        if (r) {
            const auto prev = plan.row_to_slot[r - 1];
            CHECK(slots[prev] > slots[s] || (slots[prev] == slots[s] && prev < s));
        }
        packed[r] = (std::uint64_t{*slots[s]} << 32U) | (s + 1);
    }
    for (std::size_t s = 0; s < slots.size(); ++s) {
        const auto r = plan.slot_to_row[s];
        if (!slots[s]) {
            CHECK(r == Plan::idle);
            continue;
        }
        CHECK(r < plan.row_count);
        restored[s] = packed[r];
        CHECK(restored[s] == ((std::uint64_t{*slots[s]} << 32U) | (s + 1)));
    }
    CHECK(plan.bucket_count == (plan.row_count + width - 1) / width);
    std::size_t start = 0;
    for (std::size_t i = 0; i < plan.bucket_count; ++i) {
        const auto& b = plan.buckets[i];
        CHECK(b.first_row == start && b.rows == (std::min)(width, plan.row_count - start));
        CHECK(b.max_prefix == *slots[plan.row_to_slot[start]]);
        start += b.rows;
    }
    CHECK(start == plan.row_count);
}

void batches() {
    CHECK(!plan_ragged_batch({}, 1));
    CHECK(!plan_ragged_batch(Slots(65), 8));
    CHECK(!plan_ragged_batch(Slots(1), 0));
    CHECK(!plan_ragged_batch(Slots(1), 65));
    for (unsigned c = 1; c <= 64; ++c) {
        Slots slots(c);
        for (unsigned i = 0; i < c; ++i) slots[i] = ((i * 37U) % 67U) * 1024U;
        for (unsigned width : {1U, 3U, 8U, 16U, 32U, 64U}) verify(slots, width);
        for (unsigned i = 0; i < c; i += 3) slots[i].reset();
        verify(slots, 8);
        for (auto& prefix : slots) {
            if (prefix) ++*prefix;
            else prefix = 0U;
        }
        verify(slots, 8);
        slots.assign(c, std::nullopt);
        verify(slots, 8);
        slots.assign(c, UINT32_MAX);
        verify(slots, 8);
    }
}

void masks() {
    using namespace strix::hip;
    constexpr auto decode = StreamPhase::decode;
    for (unsigned n : {2U, 19U, 20U, 31U, 32U, 33U, 40U, 60U, 64U, 65U}) {
        CHECK(plan_wgp_stream_mask("gfx1151", n, StreamPhase::prefill).words.empty());
        const auto mask = plan_wgp_stream_mask("gfx1151:xnack-", n, decode);
        CHECK(mask.side_wgps == n * 4U / 5U);
        CHECK(mask.reserved_wgps + mask.side_wgps == n);
        CHECK(mask.words.size() == (n + 31U) / 32U);
        for (unsigned i = 0; i < mask.words.size() * 32U; ++i) {
            const bool set = ((mask.words[i / 32U] >> (i % 32U)) & 1U) != 0;
            CHECK(set == (i >= mask.reserved_wgps && i < n));
        }
    }
    for (unsigned n : {0U, 1U, UINT32_MAX})
        CHECK(plan_wgp_stream_mask("gfx1151", n, decode).words.empty());
    for (auto name : {"gfx942", "gfx1201", "unknown", "gfx11510"})
        CHECK(plan_wgp_stream_mask(name, 40, decode).words.empty());
}
} // namespace

int main() {
    batches();
    masks();
    std::puts("ragged batch and WGP policies passed");
}
