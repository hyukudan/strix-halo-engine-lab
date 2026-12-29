#include "strix/weight/rot_lut_calib_guard.hpp"
#include "strix/weight/rot_lut_mixed_arena_plan.hpp"

#include <algorithm>
#include <cassert>
#include <limits>
#include <memory>

namespace mixed = strix::weight::rot_lut::mixed;
namespace calib = strix::weight::rot_lut::calib;

template<class Error = std::invalid_argument, class F>
void rejects(F action) {
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::logic_error("expected rejection");
}

int main() {
    std::array<unsigned, 36> widths{};
    widths.fill(225);
    std::fill_n(widths.begin(), 4, 325);
    std::fill_n(widths.begin() + 4, 20, 275);
    const auto pack = mixed::plan(widths, 7168, 1536, 512);
    assert(pack.total_bytes == 133882183680ULL && pack.bpw == 95.0 / 36);
    assert(pack.layers[0].arena == 2 && pack.layers[4].arena == 1 && pack.layers[24].arena == 0);
    assert(pack.layers.back().first_slot == 11 * 512);
    assert(pack.arenas[0].bytes == 12ULL * 512 * 6193152);
    assert(pack.arenas[1].bytes == 20ULL * 512 * 7569408);
    assert(pack.arenas[2].bytes == 4ULL * 512 * 8945664);
    const auto sparse = mixed::plan(std::array{325U, 225U, 325U}, 64, 64, 2);
    assert(sparse.layers[2].first_slot == 2 && !sparse.arenas[1].bytes);
    rejects([] { (void)mixed::plan({}, 64, 64, 1); });
    rejects([] { (void)mixed::plan(std::array{250U}, 64, 64, 1); });
    rejects([&] { (void)mixed::plan(widths, 63, 64, 1); });
    rejects([&] { (void)mixed::plan(widths, 64, 64, 0); });
    rejects<std::overflow_error>([&] { (void)mixed::plan(widths, 1U << 30, 1U << 30, 2); });

    using Receipt = mixed::Allocation<std::shared_ptr<int>>;
    const auto owner = std::make_shared<int>();
    const auto request = [&](const mixed::Arena& a) {
        return Receipt{owner, true, a.slots, a.slot_bytes};
    };
    {
        const auto handles = mixed::allocate(sparse, request);
        assert(handles[0].handle && !handles[1].handle && handles[2].handle);
    }
    for (int fault = 0; fault < 4; ++fault) {
        rejects<std::runtime_error>([&] {
            (void)mixed::allocate(pack, [&](const mixed::Arena& a) {
                auto r = request(a);
                if (a.width == 275) {
                    if (fault == 0) r.success = false;
                    if (fault == 1) r.handle.reset();
                    if (fault == 2) --r.slots;
                    if (fault == 3) ++r.slot_bytes;
                }
                return r;
            });
        });
        assert(owner.use_count() == 1);
    }

    const auto cone = calib::damping(0.005, true);
    const auto raw = calib::damping(1.0, false);
    assert(cone.cone == 0.005 && cone.factor == 0 && raw.cone == 0 && raw.factor == 1);
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double inf = std::numeric_limits<double>::infinity();
    for (double d : {-1.0, 0.0, 1.01, inf, nan})
        rejects([&] { (void)calib::damping(d, true); });
    calib::validate_shrinkage(0, 512);
    calib::validate_shrinkage(1, 0);
    rejects([] { calib::validate_shrinkage(0, 0); });
    for (double d : {-1.0, inf, nan}) {
        rejects([&] { calib::validate_shrinkage(d, 1); });
        rejects([&] { calib::validate_shrinkage(1, d); });
    }
    const calib::Window train[]{{1, 0, 10}, {2, 20, 30}};
    calib::Comparison scores[]{{{1, 10, 20}, 2, 1}, {{3, 0, 10}, 1, 1}};
    assert(calib::prefer_calibrated(train, scores));
    scores[1].calibrated_error = 1.01;
    assert(!calib::prefer_calibrated(train, scores));
    scores[1].calibrated_error = 1;
    scores[0].plain_error = 1;
    assert(!calib::prefer_calibrated(train, scores));
    rejects([&] { (void)calib::prefer_calibrated({}, scores); });
    rejects([&] { (void)calib::prefer_calibrated(train, {}); });
    scores[1].window = {2, 19, 21};
    rejects([&] { (void)calib::prefer_calibrated(train, scores); });
    scores[1].window = {2, 30, 31};
    scores[1].plain_error = nan;
    rejects([&] { (void)calib::prefer_calibrated(train, scores); });
}
