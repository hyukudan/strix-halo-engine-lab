#include "strix/core/moe_wave32_plan.hpp"

#include <array>
#include <bit>
#include <cassert>
#include <cstdint>

using namespace strix::core::moe_wave32;
using Wave = std::array<float, 32>;

static float reduce(Wave values) {
    for (unsigned mask = 16; mask; mask >>= 1) {
        const auto previous = values;
        for (unsigned i = 0; i < 32; ++i)
            values[i] += previous[i ^ mask];
    }
    return values[0];
}

// Synthetic dot outputs include cancellation and signed zero. This test
// starts at the dot boundary, independent of weight decoding and epilogue.
static float dot(unsigned row, unsigned block) {
    constexpr float terms[] = {1e20f, 1.f, -1e20f, -0.f, 3.f, -2.f, 0.125f};
    return terms[(block + row) % 7];
}

static void check(unsigned k, unsigned remaining, Layout layout) {
    const auto plan = Plan::make(k, remaining, layout).value();
    assert(!plan.at(plan.rounds(), 0) && !plan.at(0, 32));
    std::array<Wave, 4> sums{};
    std::array<std::array<unsigned, 32>, 4> counts{};
    unsigned dots = 0, loads = 0;
    for (unsigned t = 0; t < plan.rounds(); ++t) {
        for (unsigned lane = 0; lane < 32; ++lane) {
            const auto work = plan.at(t, lane);
            if (!work) continue;
            const auto [row, b, source] = *work;
            assert(row < plan.rows() && b < k / 32);
            const auto owner = plan.at(t, source).value();
            assert(owner.row == 0 && owner.block == b && owner.source_lane == source);
            loads += source == lane;
            ++dots;
            const unsigned i = work->logical_lane();
            assert(b == i + 32 * counts[row][i]);
            ++counts[row][i];
            sums[row][i] += dot(row, b);
        }
    }
    assert(loads == k / 32 && loads == plan.activation_blocks());
    assert(dots == plan.active_slots() && dots == plan.rows() * (k / 32));
    for (unsigned r = 0; r < plan.rows(); ++r) {
        Wave ref{};
        for (unsigned i = 0; i < 32; ++i)
            for (unsigned b = i; b < k / 32; b += 32)
                ref[i] += dot(r, b);
        using Bits = std::array<std::uint32_t, 32>;
        assert(std::bit_cast<Bits>(ref) == std::bit_cast<Bits>(sums[r]));
        assert(std::bit_cast<std::uint32_t>(reduce(ref)) ==
               std::bit_cast<std::uint32_t>(reduce(sums[r])));
    }
}

int main() {
    static_assert(!Plan::make(0, 1, Layout::row));
    static_assert(!Plan::make(769, 1, Layout::halves));
    static_assert(!Plan::make(768, 0, Layout::quarters));
    constexpr auto base = Plan::make(768, 4, Layout::row).value();
    constexpr auto half = Plan::make(768, 4, Layout::halves).value();
    constexpr auto packed = Plan::make(768, 4, Layout::quarters).value();
    static_assert(base.active_slots() == 24 && base.dot_slots() == 32);
    static_assert(half.active_slots() == 48 && half.dot_slots() == 64);
    static_assert(packed.active_slots() == 96 && packed.dot_slots() == 96);
    for (auto layout : {Layout::row, Layout::halves, Layout::quarters})
        for (unsigned k : {32u, 768u, 1056u, 1536u, 3072u, 4096u})
            for (unsigned remaining = 1; remaining <= 5; ++remaining)
                check(k, remaining, layout);
}
