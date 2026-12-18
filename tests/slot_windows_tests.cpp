// Shared slot-window contract (strix/serve/slot_windows.hpp): the geometry checks every FixedKvCohort decoder
// (DeepSeek, GLM, MiniMax) used to repeat on its own.
#include "strix/serve/slot_windows.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {

namespace sv = strix::serve;
using strix::session::SlotRows;

int failures = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

template <class Error, class Call>
bool refuses(Call&& call) {
    try {
        call();
    } catch (const Error&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

void windows() {
    const sv::SlotWindowLimits limits{4U, 3U, 6U};
    const std::vector<SlotRows> ok{{2U, 3U}, {0U, 1U}, {3U, 2U}};
    check(sv::check_slot_windows("t", ok, 6U, 6U, limits) == 6U, "ragged windows sum their rows");
    const std::vector<SlotRows> twice{{1U, 1U}, {1U, 2U}};
    check(refuses<std::invalid_argument>([&] { (void)sv::check_slot_windows("t", twice, 3U, 3U, limits); }),
          "a slot twice in one pass is refused");
    const std::vector<SlotRows> wide{{0U, 4U}};
    check(refuses<std::invalid_argument>([&] { (void)sv::check_slot_windows("t", wide, 4U, 4U, limits); }),
          "a window past max_window is refused");
    const std::vector<SlotRows> empty_window{{0U, 0U}};
    check(refuses<std::invalid_argument>([&] { (void)sv::check_slot_windows("t", empty_window, 0U, 0U, limits); }),
          "a zero-row window is refused");
    const std::vector<SlotRows> outside{{4U, 1U}};
    check(refuses<std::out_of_range>([&] { (void)sv::check_slot_windows("t", outside, 1U, 1U, limits); }),
          "a slot out of range is refused");
    check(refuses<std::invalid_argument>([&] { (void)sv::check_slot_windows("t", ok, 5U, 6U, limits); }),
          "tokens must match the rows");
    check(refuses<std::invalid_argument>([&] { (void)sv::check_slot_windows("t", ok, 6U, 6U, {4U, 3U, 5U}); }),
          "a pass past max_rows is refused");
    check(refuses<std::invalid_argument>([&] { (void)sv::check_slot_windows("t", {}, 0U, 0U, limits); }),
          "an empty pass is refused");
}

void test_kept_slot_offsets() {
    const strix::session::SlotRows windows[] = {{2, 4}, {0, 3}, {1, 2}};
    std::uint32_t keep[] = {2, 0, 3};
    std::vector<std::array<std::size_t, 3>> published;
    const auto commit = [&] {
        sv::for_each_kept_slot("fixture", windows, keep, [&](auto slot, auto offset, auto count) {
            published.push_back({slot, offset, count});
        });
    };
    bool refused = false;
    try { commit(); } catch (const std::invalid_argument&) { refused = true; }
    check(refused && published.empty(), "invalid last keep partially published earlier taps");
    keep[2] = 2;
    commit();
    check(published == std::vector<std::array<std::size_t, 3>>{{2,0,2},{1,7,2}},
          "publication must skip cancellations and respect physical offsets after short keeps");
}

void decode_and_keeps() {
    const sv::SlotWindowLimits limits{4U, 1U, 3U};
    const std::vector<std::uint32_t> slots{3U, 0U, 1U};
    sv::check_slot_decode("t", slots, 3U, 3U, limits);
    const std::vector<std::uint32_t> twice{1U, 1U};
    check(refuses<std::invalid_argument>([&] { sv::check_slot_decode("t", twice, 2U, 2U, limits); }),
          "two decode rows of one slot are refused");
    const std::vector<std::uint32_t> four{0U, 1U, 2U, 3U};
    check(refuses<std::invalid_argument>([&] { sv::check_slot_decode("t", four, 4U, 4U, limits); }),
          "a decode pass past max_rows is refused");
    const std::vector<SlotRows> lanes{{0U, 3U}, {2U, 1U}};
    const std::vector<std::uint32_t> keep{3U, 0U};
    sv::check_slot_keeps("t", lanes, keep);
    const std::vector<std::uint32_t> over{4U, 0U};
    check(refuses<std::invalid_argument>([&] { sv::check_slot_keeps("t", lanes, over); }),
          "a keep past the window is refused");
    const std::vector<std::uint32_t> short_keep{1U};
    check(refuses<std::invalid_argument>([&] { sv::check_slot_keeps("t", lanes, short_keep); }),
          "one kept count per window");
}

}  // namespace

int main() {
    windows();
    decode_and_keeps();
    test_kept_slot_offsets();
    if (failures != 0) return EXIT_FAILURE;
    std::puts("slot windows tests passed");
    return EXIT_SUCCESS;
}
