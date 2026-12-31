#include "strix/core/iu4_screen_device.cuh"
#include "iu4_screen_fixture.hpp"

namespace {
// Head::check independently scans all packed rows and checks the W7-2
// result against the first finite maximum (including the score bits).
ScreenedArgmax compare(const Head& h, std::size_t seed, std::size_t capacity,
                       std::size_t expected_calls = 0) {
    const auto ref = h.check(seed, capacity, expected_calls);
    std::vector<double> sums(h.x.size() / iu4_screen::group);
    std::vector<LogitBounds> bounds(h.scales.size() / sums.size());
    std::size_t calls = 0, seeds = 0;
    const auto got = iu4_screen::device::top1(
        h.x.data(), h.x.size(), h.scales.data(), bounds.size(), seed, capacity,
        sums.data(), bounds.data(), [&](std::size_t r) {
            ++calls;
            if (r == seed) ++seeds;
            return h.score(r);
        }, 11);
    require(seeds == 1 && (!expected_calls || calls == expected_calls));
    require(got.fallback == ref.fallback && got.pick.status == ref.pick.status);
    require(got.pick.token == ref.pick.token);
    require(std::bit_cast<unsigned>(got.pick.value) == std::bit_cast<unsigned>(ref.pick.value));
    return got;
}
} // namespace

int main() {
    Head h(8, 64);
    namespace dev = iu4_screen::device;
    require(dev::activation_bound(h.x.data(), false) == 512);
    require(dev::activation_bound(h.x.data(), true) > 512);
    h.x[0] = 65504;
    require(dev::activation_bound(h.x.data(), true) < 0);
    h.x[0] = 1;
    require(dev::survives(1, 1));
    require(dev::survives(std::nextafter(1.f, 0.f), 1));
    require(!dev::survives(0, 1));
    unsigned mask[]{2, 0, 1, 0, 1};
    require(dev::score_row(mask, 0, 2) && !dev::score_row(mask, 1, 2));
    require(dev::score_row(mask, 1, 1));
    mask[1] = 1;
    require(dev::score_row(mask, 1, 2));
    // Mirror the parallel screen with a winner outside the sample, then
    // force a tie across the sample boundary and a capacity overflow.
    Head rows(16, 64);
    rows.scales[5] = 0x3800;
    rows.scales[12] = 0x3c00;
    for (unsigned count : {2U, 3U, 5U}) {
        if (count >= 3) rows.scales[1] = rows.scales[5] = 0x3c00;
        if (count == 5) rows.scales[9] = rows.scales[14] = 0x3c00;
        unsigned flags[18]{};
        const double magnitude = dev::activation_bound(rows.x.data(), false);
        float floor = -iu4_screen::infinity;
        for (unsigned i = 0; i < 8; ++i) floor = std::max(floor, rows.score(i));
        ArgmaxPick reference, screened;
        for (unsigned i = 0; i < 16; ++i) {
            const auto upper = iu4_screen::row_bounds(&magnitude, 1, &rows.scales[i]).upper;
            flags[i + 2] = dev::survives(upper, floor);
            flags[0] += flags[i + 2];
            reference = merge_argmax(reference, {i, rows.score(i), 0});
        }
        unsigned evaluated = 0;
        for (unsigned i = 0; i < 16; ++i) {
            if (!dev::score_row(flags, i, 4)) continue;
            screened = merge_argmax(screened, {i, rows.score(i), 0});
            ++evaluated;
        }
        require(evaluated == (count > 4 ? 16U : count));
        require(reference.token == screened.token && reference.value == screened.value);
    }
    h.scales[6] = 0x3c00;
    require(compare(h, 6, 1, 1).fallback == ScreenFallback::none);
    h.scales[1] = 0x3c00;
    const auto tie = compare(h, 6, 8);
    require(tie.pick.token == 12 && tie.fallback == ScreenFallback::near_tie);
    require(compare(h, 6, 1, 8).fallback == ScreenFallback::overflow);
    h.scales[1] = 0xfbff;
    std::fill_n(h.codes.begin() + 32, 32, 0x88);
    require(compare(h, 6, 2, 2).pick.token == 12);
    h.scales[0] = 0x7e00;
    require(compare(h, 6, 8, 8).pick.status == 1);
    h.scales[6] = 0x7c00;
    require(compare(h, 6, 8, 8).fallback == ScreenFallback::invalid_bounds);
    h.x[0] = std::numeric_limits<float>::max();
    require(compare(h, 6, 8, 8).pick.status == 3);
    h.x.assign(64, 0);
    h.scales.assign(8, 0);
    require(compare(h, 7, 8, 8).pick.token == 11);
    require(compare(Head(3, 65536 + 64), 1, 3, 3).fallback == ScreenFallback::invalid_bounds);

    double sum{};
    LogitBounds b{};
    auto reject = [&](unsigned k, unsigned seed, std::uint32_t offset) {
        const auto result = iu4_screen::device::top1(
            h.x.data(), k, h.scales.data(), 8, seed, 8, &sum, &b,
            [](std::size_t) -> float { throw std::runtime_error("unexpected score"); }, offset);
        require(result.pick.status == 2 && result.fallback == ScreenFallback::invalid_bounds);
    };
    reject(63, 0, 0);
    reject(64, 8, 0);
    reject(64, 0, UINT32_MAX - 6);

    // Full C=1 head geometry. Only the last row needs packed codes at scoring time.
    {
        Head full(262144, 3072);
        std::fill_n(full.scales.end() - 48, 48, 0x3c00);
        require(compare(full, 262143, 1, 1).fallback == ScreenFallback::none);
    }

    std::mt19937 rng(93);
    constexpr std::uint16_t scales[]{0, 0x8000, 1, 0x8001, 0x7bff, 0xfbff, 0x3c00, 0xbc00};
    for (unsigned k : {64U, 128U, 3072U, 65536U}) {
        Head a(13, k);
        for (unsigned t = 0; t < 16; ++t) {
            for (float& x : a.x) x = std::uniform_real_distribution<float>(-1, 1)(rng);
            for (auto& c : a.codes) c = static_cast<std::uint8_t>(rng());
            for (auto& d : a.scales) d = scales[rng() % 8];
            compare(a, rng() % 13, t);
        }
    }
}
