#include "strix/moe/dhondt_splitk.hpp"

#include <cassert>
#include <cstdio>

namespace {
using strix::moe::plan_dhondt_splitk;
using strix::moe::union_nonzero_mask;
using std::uint32_t;
using std::uint64_t;

constexpr uint32_t equal[] = {7, 7, 7};
constexpr auto uniform = plan_dhondt_splitk<4>(equal, 3, 11);
static_assert(uniform.valid && uniform.active == 3 && uniform.splits[0] == 4 &&
              uniform.splits[1] == 4 && uniform.splits[2] == 3 && uniform.splits[3] == 0);
constexpr uint32_t skew[] = {0, 1000, 1, 0, 2};
constexpr auto heavy = plan_dhondt_splitk<5>(skew, 5, 64);
static_assert(heavy.valid && heavy.active == 3 && heavy.splits[0] == 0 && heavy.splits[1] == 62 &&
              heavy.splits[2] == 1 && heavy.splits[3] == 0 && heavy.splits[4] == 1);
constexpr auto shortfall = plan_dhondt_splitk<5>(skew, 5, 2);
static_assert(!shortfall.valid && shortfall.splits[1] == 0);
static_assert(!plan_dhondt_splitk<2>(equal, 3, 3).valid);
static_assert(!plan_dhondt_splitk<2>(nullptr, 1, 1).valid);
static_assert(plan_dhondt_splitk<2>(nullptr, 0, 0).valid);
static_assert(!plan_dhondt_splitk<2>(skew, 1, 1).valid);

constexpr uint32_t large[] = {UINT32_MAX - 1, UINT32_MAX};
constexpr auto wide = plan_dhondt_splitk<2>(large, 2, UINT32_MAX);
static_assert(wide.valid && wide.splits[0] == 2147483647U && wide.splits[1] == 2147483648U);
static_assert(plan_dhondt_splitk<1>(large, 1, UINT32_MAX).splits[0] == UINT32_MAX);

// Compare every small four-expert batch to sequential highest averages.
// These small fractions have distinct double values unless exactly tied.
void check_allocations() {
    for (uint32_t code = 1; code < 4096; ++code) {
        uint32_t work[4]{};
        uint32_t reference[4]{};
        uint32_t active = 0;
        for (uint32_t i = 0; i < 4; ++i) {
            work[i] = (code >> (3 * i)) & 7U;
            if (work[i]) {
                reference[i] = 1;
                ++active;
            }
        }
        for (uint32_t budget = active; budget <= 64; ++budget) {
            const auto plan = plan_dhondt_splitk<4>(work, 4, budget);
            assert(plan.valid && plan.active == active);
            uint32_t sum = 0;
            uint32_t winner = 0;
            double highest = 0;
            for (uint32_t i = 0; i < 4; ++i) {
                assert(plan.splits[i] == reference[i]);
                sum += plan.splits[i];
                const double score = work[i] / (reference[i] + 1.0);
                if (score > highest) {
                    highest = score;
                    winner = i;
                }
            }
            assert(sum == budget);
            ++reference[winner];
        }
    }
}

constexpr bool check_masks() {
    uint64_t masks[16]{};
    if (union_nonzero_mask(nullptr, 0) || union_nonzero_mask(masks, 16)) return false;
    for (uint32_t i = 0; i < 16; ++i) masks[i] = (uint64_t{1} << (4 * i)) | 1U;
    masks[15] |= uint64_t{1} << 63;
    return union_nonzero_mask(masks, 3) == 0x111U &&
           union_nonzero_mask(masks, 8) == 0x11111111U &&
           union_nonzero_mask(masks, 16) == 0x9111111111111111ULL;
}
static_assert(check_masks());
}  // namespace

int main() {
    check_allocations();
    std::puts("D'Hondt Split-K and union masks passed");
}
