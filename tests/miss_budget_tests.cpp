#include "strix/spec/cost/miss_budget_controller.hpp"
#include "strix/tier/draft_admission.hpp"

using strix::tier::deferred_reserve;
using strix::tier::guard_drafts;
using strix::tier::borrow_base_rows;
using strix::tier::prefill_pending_bytes;
static_assert(borrow_base_rows(1, false, 703283200, 703283200));
static_assert(!borrow_base_rows(2, false, 351641600, 351641600));
static_assert(borrow_base_rows(2, false, 351641600, 351641600, true));
static_assert(!borrow_base_rows(2, true, 351641600, 351641600, true));
static_assert(!borrow_base_rows(2, false, 351641600, 703283200, true));
static_assert(!borrow_base_rows(1, true, 100, 100));
static_assert(!borrow_base_rows(1, false, 50, 100));
static_assert(!borrow_base_rows(1, false, 0, 0));
static_assert(!borrow_base_rows(2, false, 0, 0, true));
static_assert(deferred_reserve(true, true, false, 4071, 3072, 11776) == 11776);
static_assert(deferred_reserve(true, true, true, 5471, 3072, 11776) == 8543);
static_assert(deferred_reserve(true, false, true, 1400, 3072, 11776) == 11776);
static_assert(deferred_reserve(false, true, false, 4071, 3072, 11776) == 7143);
static_assert(deferred_reserve(false, false, false, 0, 3072, 11776) == 11776);
static_assert(prefill_pending_bytes(4071, 2992, true) == 1079);
static_assert(prefill_pending_bytes(4071, 2992, false) == 4071);
static_assert(prefill_pending_bytes(1000, 2000, true) == 1000);
static_assert(guard_drafts(1, 1, false, false, true));
static_assert(!guard_drafts(1, 1, false, true, true));
static_assert(!guard_drafts(2, 1, false, false, true));
static_assert(!guard_drafts(1, 1, true, false, true));
static_assert(!guard_drafts(1, 1, false, false, false));

constexpr int transitions() {
    strix::spec::MissBudgetController b;
    for (unsigned i = 0; i < 16; ++i) b.observe({20, 240, 3}, 1, 0, 70);
    if (b.limit(6) != 1) return 1;
    if (b.draft_limit(0) != 0 || b.draft_limit(6) != 0 ||
        b.draft_limit(std::numeric_limits<unsigned>::max()) != 0) return 8;
    for (unsigned rows = 1; rows <= 3; ++rows) {
        for (unsigned i = 0; i < (rows == 1 ? 4U : 8U); ++i)
            b.observe({0, 240, 0}, rows, rows - 1, 70);
        if (b.limit(6) != rows + 1 || b.limit(1) != 1) return 2;
        if (b.draft_limit(6) != rows || b.draft_limit(0) != 0 ||
            b.draft_limit(std::numeric_limits<unsigned>::max()) != rows) return 9;
    }
    b.observe({4, 500, 20}, 4, 2, 70);
    if (b.limit(6) != 4) return 3;
    b.observe({4, 500, 20}, 4, 1, 70);
    if (b.limit(6) != 3) return 4;
    b.observe({40, 500, 2}, 3, 2, 70);
    if (b.limit(6) != 2) return 5;
    b.observe({}, 2, 0, 70);
    b.observe({0, 400, 0}, 2, 0, 70);
    if (b.limit(6) != 2) return 6;
    b.observe({0, 400, 0}, 2, 0, 70);
    return b.limit(6) == 1 ? 0 : 7;
}

static_assert(transitions() == 0);
int main() { return transitions(); }
