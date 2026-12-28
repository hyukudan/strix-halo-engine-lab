// Grouped tight-row decode launch (src/core/dense_linear.hpp) on the shared projection-group index
// (strix/decode_projection_group.hpp): every block of the one launch runs exactly one block of exactly one projection's
// own launch, and every block of every own launch is run once. With the shared body this makes each stored value
// bitwise the single-launch value.
#include "core/dense_linear.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using strix::core::dense_linear::kTightGroupMax;
using strix::core::dense_linear::plan_tight_blocks;
using strix::core::dense_linear::TightBlocks;

int failures = 0;

struct Slot {
    unsigned projection;
    std::uint32_t block;
};
// The device kernel's lookup: the shared decode::locate over the plan's prefix table.
template <unsigned Max>
Slot locate(const strix::decode::GroupIndex<Max>& plan, unsigned block) {
    Slot slot{};
    strix::decode::locate(plan.first, plan.count, block, slot.projection, slot.block);
    return slot;
}

void expect(bool ok, const char* what, unsigned a, unsigned b) {
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL %s (%u, %u)\n", what, a, b);
}

unsigned own_blocks(unsigned outputs, unsigned block_outputs) { return (outputs + block_outputs - 1U) / block_outputs; }

template <unsigned Max = kTightGroupMax>
void check_group(const std::vector<unsigned>& outputs, unsigned block_outputs) {
    strix::decode::GroupIndex<Max> plan{};
    const auto count = static_cast<unsigned>(outputs.size());
    expect(plan_tight_blocks(outputs.data(), count, block_outputs, plan), "plan accepted", count, block_outputs);
    std::vector<std::vector<unsigned>> seen(count);
    for (unsigned p = 0; p < count; ++p) seen[p].assign(own_blocks(outputs[p], block_outputs), 0U);
    unsigned total = 0U;
    for (unsigned p = 0; p < count; ++p) total += own_blocks(outputs[p], block_outputs);
    expect(plan.first[count] == total, "launch blocks = sum of own grids", plan.first[count], total);
    for (unsigned block = 0; block < plan.first[count]; ++block) {
        const auto slot = locate(plan, block);
        expect(slot.projection < count, "projection in range", block, slot.projection);
        if (slot.projection >= count) continue;
        expect(slot.block < seen[slot.projection].size(), "local block inside own grid", block, slot.block);
        if (slot.block < seen[slot.projection].size()) ++seen[slot.projection][slot.block];
    }
    for (unsigned p = 0; p < count; ++p)
        for (unsigned b = 0; b < seen[p].size(); ++b) expect(seen[p][b] == 1U, "own block run exactly once", p, b);
}

void check_group_sweeps() {
    namespace dl = strix::core::dense_linear;
    constexpr std::uintptr_t x = 0x10000U, y = 0x40000000U;
    for (unsigned count : {4U, 8U}) {
        for (unsigned rows : {17U, 18U, 19U, 20U, 21U, 24U, 25U, 31U, 32U, 33U, 127U, 128U, 129U, 2048U, 2053U}) {
            const dl::TightGroupSweep plan{count, rows, 4096U, 1024U};
            expect(plan.eligible(true, x, y), "independent wide views", rows, count);
            expect(!plan.eligible(false, x, y), "narrow views retain their chunk grid", rows, count);
            expect(!plan.eligible(true, x, x + 4U) && !plan.eligible(true, x + 4U, x),
                   "overlapping buffers", rows, count);
            std::vector<unsigned> seen(count * rows);
            unsigned launches = 0;
            for (unsigned first = 0; first < rows;) {
                const auto n = plan.chunk(first);
                if (n == 0U || n > 16U || n > rows - first) {
                    expect(false, "bad row range", first, n);
                    return;
                }
                const auto block = 4U * dl::tight_output_tile(n, true);
                check_group<dl::kWideTightGroupMax>(std::vector<unsigned>(count, plan.outputs), block);
                for (unsigned g = 0; g < count; ++g)
                    for (unsigned i = 0; i < n; ++i) {
                        const auto offset = plan.offset(g, first) + i;
                        expect(offset == std::size_t{g} * rows + first + i, "single-view row index", g, first);
                        ++seen.at(offset);
                    }
                ++launches;
                first += n;
            }
            for (const auto visits : seen) expect(visits == 1U, "single row write", rows, count);
            expect(launches == (rows + 15U) / 16U, "one launch per sweep", rows, launches);
        }
    }
    for (const auto plan : {dl::TightGroupSweep{1U, 32U, 4096U, 1024U}, {dl::kWideTightGroupMax + 1U, 32U, 4096U, 1024U},
                            {4U, 16U, 4096U, 1024U}, {4U, 32U, 4096U, 512U}, {4U, 32U, 0U, 1024U},
                            {8U, UINT32_MAX, UINT32_MAX, 1024U}})
        expect(!plan.eligible(true, x, y), "ineligible wide sweep", plan.count, plan.rows);
}

void check_bf16_streaming_alignment_fallback() {
    namespace dl = strix::core::dense_linear;
    static_assert(dl::bf16_streaming_aligned(std::uintptr_t{0x1000U}, 32U));
    static_assert(dl::bf16_streaming_aligned(std::uintptr_t{0x1010U}, 64U));
    static_assert(!dl::bf16_streaming_aligned(std::uintptr_t{0U}, 32U));
    static_assert(!dl::bf16_streaming_aligned(std::uintptr_t{0x1002U}, 32U));
    static_assert(!dl::bf16_streaming_aligned(std::uintptr_t{0x1008U}, 32U));
    static_assert(!dl::bf16_streaming_aligned(std::uintptr_t{0x1000U}, 2U));
    static_assert(!dl::bf16_streaming_aligned(std::uintptr_t{0x1000U}, 24U));
    static_assert(!dl::bf16_streaming_aligned(std::uintptr_t{0x1000U}, 34U));

    alignas(16) std::uint8_t buf[96]{};
    expect(dl::bf16_streaming_aligned(buf, 32U), "16B-aligned BF16 view admits Streaming=true", 0U, 32U);
    expect(dl::bf16_streaming_aligned(buf + 16U, 48U), "16B-aligned offset BF16 view admits Streaming=true", 16U, 48U);
    expect(!dl::bf16_streaming_aligned(static_cast<const void*>(nullptr), 32U), "null BF16 view falls back", 0U, 32U);
    for (unsigned off : {1U, 2U, 4U, 6U, 8U, 12U, 14U, 15U}) {
        expect(!dl::bf16_streaming_aligned(buf + off, 32U), "unaligned BF16 base pointer falls back to Streaming=false",
               off, 32U);
    }
    for (unsigned stride : {2U, 4U, 8U, 10U, 14U, 18U, 24U, 30U, 34U}) {
        expect(!dl::bf16_streaming_aligned(buf, stride), "unaligned BF16 row_bytes falls back to Streaming=false",
               0U, stride);
    }
}

}  // namespace

int main() {
    check_group_sweeps();
    check_bf16_streaming_alignment_fallback();
    // Decode tight-row block widths: 4 waves x tile 2 (rows <= 8) or 4 (rows 16).
    const unsigned widths[] = {8U, 16U};
    const std::vector<std::vector<unsigned>> groups = {
        {2304U, 2304U},          // residual controller forget + gain
        {3072U, 1024U, 1024U},   // attention prepare
        {24U, 384U, 128U},       // small projections in one group
        {1U},                    {7U, 9U},     {8U, 8U, 8U, 8U}, {17U, 1U, 33U, 4097U},
        {4096U, 256U, 16U, 64U, 512U, 512U},  // six same-input projections (one launch)
        {1U, 1U, 1U, 1U, 1U, 1U},
    };
    for (const auto width : widths)
        for (const auto& group : groups) check_group(group, width);

    constexpr unsigned wide = strix::core::dense_linear::kWideTightGroupMax;
    check_group<wide>({1024U, 1024U, 1024U, 1024U, 1024U, 1024U, 1024U, 1024U}, 4U);
    check_group<wide>({521U, 259U, 1U, 512U, 512U, 257U, 511U, 16U}, 8U);

    TightBlocks plan{};
    const unsigned zero[] = {8U, 0U};
    expect(!plan_tight_blocks(zero, 2U, 8U, plan), "zero outputs rejected", 0U, 0U);
    const unsigned over[kTightGroupMax + 1U] = {1U, 1U, 1U, 1U, 1U, 1U, 1U};
    expect(!plan_tight_blocks(over, kTightGroupMax + 1U, 8U, plan), "count above max rejected", kTightGroupMax + 1U, 0U);
    expect(!plan_tight_blocks(over, 0U, 8U, plan), "empty group rejected", 0U, 0U);
    const unsigned huge[] = {0xffffffffU, 0xffffffffU};
    expect(!plan_tight_blocks(huge, 2U, 1U, plan), "32-bit block overflow rejected", 0U, 0U);

    static_assert([] {
        TightBlocks p{};
        const unsigned outputs[] = {2304U, 2304U};
        return plan_tight_blocks(outputs, 2U, 8U, p) && p.count == 2U && p.first[0] == 0U && p.first[1] == 288U &&
               p.first[2] == 576U;
    }());
    {
        TightBlocks p{};
        const unsigned outputs[] = {2304U, 2304U};
        expect(plan_tight_blocks(outputs, 2U, 8U, p), "pair plan", 0U, 0U);
        expect(locate(p, 287U).projection == 0U && locate(p, 288U).projection == 1U && locate(p, 288U).block == 0U,
               "pair boundary", 287U, 288U);
        // A rejected plan leaves the caller's table untouched.
        const auto before = p;
        expect(!plan_tight_blocks(zero, 2U, 8U, p) && p.count == before.count && p.first[2] == before.first[2],
               "rejected plan untouched", 0U, 0U);
    }

    if (failures != 0) return 1;
    std::printf("dense_linear grouped tight rows: every launch block maps to one own block, each own block once "
                "(%zu groups x 2 widths)\n", groups.size());
    return 0;
}
