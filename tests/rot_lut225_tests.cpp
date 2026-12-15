// rot-lut225-h64-pair-v1 on the host: geometry and tile bytes (576 B, 2.25 bpw, no mask plane), the pair code
// (16 points, independent X/Y sign bits, 4 Lloyd-fitted 2D points), group and image round trips, the checked view and
// its refusals, the FP32 and integer references against a dense product of the decoded weights, windows, the routed CPU
// reference, and the plain coder's error against rot-lut275 and rot-lut325 on the same rows.
#include "strix/core/rot_lut225.hpp"
#include "strix/core/rot_lut225_launch.hpp"
#include "strix/core/rot_lut275.hpp"
#include "strix/core/rot_lut325.hpp"
#include "strix/weight/formats/ieee_half.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace rl = strix::core::rot_lut225;
namespace r275 = strix::core::rot_lut275;
namespace r325 = strix::core::rot_lut325;

int failures = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    ++failures;
    std::cerr << "FAIL: " << what << '\n';
}
template <class E, class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const E&) {
        return true;
    }
    return false;
}

std::vector<float> gaussian(std::size_t n, unsigned seed, float sigma = 0.02F) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0F, sigma);
    std::vector<float> x(n);
    for (auto& v : x) v = normal(rng);
    return x;
}
double relative_error(std::span<const float> w, std::span<const float> q) {
    double error = 0.0, energy = 0.0;
    for (std::size_t i = 0; i < w.size(); ++i) {
        const double d = static_cast<double>(w[i]) - static_cast<double>(q[i]);
        error += d * d;
        energy += static_cast<double>(w[i]) * static_cast<double>(w[i]);
    }
    return error / energy;
}

void test_geometry() {
    static_assert(rl::kTileBytes == 576 && rl::kScaleOffset == 512 && rl::kPairCodes == 16);
    static_assert(rl::kBitsPerWeight == 2.25);
    static_assert(rl::Shape{32, 64}.bytes() == 576 && rl::Shape{1, 2048}.bytes() == 576 && rl::Shape{5, 2048, 3}.bytes() == 15 * 576);
    static_assert(rl::Shape{31, 64}.bytes() == 0 && rl::Shape{32, 96}.bytes() == 0);
    check(rl::kIdentity == "rot-lut225-h64-pair-v1" && rl::kIntegerIdentity == "rot-lut225-h64-pair-a8g64-v1", "identities");
    check(rl::kMagic == 0x01323252U, "kMagic is R22 revision 1");
    check(rl::kMagic != r275::kMagic && rl::kMagic != r325::kMagic, "the tag differs from rot-lut275 and rot-lut325");
}

// The 16 codes are 16 distinct points, closed under both sign flips: bit 3 is sign_x, bit 2 is sign_y, bits 0..1 are mag_pair.
void test_codebook() {
    std::set<std::pair<int, int>> points;
    for (unsigned code = 0; code < rl::kPairCodes; ++code) {
        const int x = rl::level_x(code), y = rl::level_y(code);
        points.insert({x, y});
        check(x != 0 && y != 0 && std::abs(x) <= 127 && std::abs(y) <= 127, "levels are nonzero signed bytes");
        check((x < 0) == ((code & 8U) != 0), "bit 3 is sign_x");
        check((y < 0) == ((code & 4U) != 0), "bit 2 is sign_y");
        check(rl::level_x(code ^ 8U) == -x && rl::level_y(code ^ 8U) == y, "flipping bit 3 negates x only");
        check(rl::level_x(code ^ 4U) == x && rl::level_y(code ^ 4U) == -y, "flipping bit 2 negates y only");
        // Verify strip_first / strip_second selectors match level_x / level_y for every nibble in both positions.
        const std::uint32_t w_even = code;
        const std::uint32_t w_odd = code << 4U;
        check(rl::kX[rl::strip_first(w_even, 0U) & 7U] == x && rl::kY[rl::strip_second(w_even, 0U) & 7U] == y,
              "strip_first/strip_second even selector");
        check(rl::kX[rl::strip_first(w_odd, 1U) & 7U] == x && rl::kY[rl::strip_second(w_odd, 1U) & 7U] == y,
              "strip_first/strip_second odd selector");
        check((rl::strip_first(w_even, 0U) & ~7U) == 0U && (rl::strip_second(w_even, 0U) & ~7U) == 0U,
              "selectors keep bits 3..7 clear");
    }
    check(points.size() == rl::kPairCodes, "16 distinct points");
    for (unsigned n = 0; n < 4; ++n) check(rl::kX[n + 4] == -rl::kX[n] && rl::kY[n + 4] == -rl::kY[n], "mirrored 8-entry tables");
}

void test_group_codes() {
    std::mt19937 rng(225U);
    for (unsigned trial = 0; trial < 64; ++trial) {
        rl::Pairs pairs;
        for (auto& c : pairs.code) c = static_cast<std::uint8_t>(rng() % rl::kPairCodes);
        pairs.scale = static_cast<std::uint16_t>(0x3c00U + 8U * (rng() % 64U));
        const auto group = rl::encode(pairs);
        const auto back = rl::decode(group);
        check(back.code == pairs.code && back.scale == pairs.scale, "pair codes survive encode and decode");
        // Byte layout: pair 4 * strip + j has its nibble in byte 4 * (strip / 2) + j (no mask plane).
        for (unsigned strip = 0; strip < 8; ++strip)
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned code = pairs.code[4 * strip + j];
                const unsigned byte = (group.words[strip / 2] >> (8 * j)) & 255U;
                check(((strip & 1U) ? byte >> 4U : byte & 15U) == (code & 15U), "nibble position");
            }
        std::array<float, rl::kGroup> rotated{};
        std::array<std::int8_t, rl::kGroup> level{};
        rl::unpack_rotated(group, rotated);
        rl::levels(group, level);
        const float scale = strix::weight::ieee_half::decode(pairs.scale) * rl::kUnit;
        for (unsigned strip = 0; strip < 8; ++strip)
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned code = pairs.code[4 * strip + j];
                check(level[8 * strip + j] == rl::level_x(code) && level[8 * strip + j + 4] == rl::level_y(code), "levels in group order");
                check(rotated[8 * strip + j] == static_cast<float>(rl::level_x(code)) * scale &&
                          rotated[8 * strip + j + 4] == static_cast<float>(rl::level_y(code)) * scale,
                      "rotated coefficients are level * scale / 64");
            }
    }
    rl::Pairs zero;
    zero.code.fill(7);
    const auto group = rl::encode(zero);
    check(group.scale == 0 && group.words == std::array<std::uint32_t, 4>{}, "a zero scale is the canonical zero group");
}

void test_quantize() {
    std::array<float, rl::kGroup> zero{}, out{};
    const auto z = rl::quantize(zero);
    check(z.scale == 0 && z.words == std::array<std::uint32_t, 4>{}, "a zero group codes to zero");
    rl::dequantize(z, out);
    check(std::all_of(out.begin(), out.end(), [](float v) { return v == 0.0F; }), "and decodes to zero");

    // A constant and a single spike spread evenly under the rotation and land on the diagonal point.
    std::array<float, rl::kGroup> flat;
    flat.fill(0.37F);
    rl::dequantize(rl::quantize(flat), out);
    check(relative_error(flat, out) < 1e-3, "a constant group is represented by the diagonal point");
    std::array<float, rl::kGroup> spike{};
    spike[17] = -1.5F;
    rl::dequantize(rl::quantize(spike), out);
    check(relative_error(spike, out) < 1e-3, "a single spike is represented by the diagonal point");

    // Gaussian and heavy-tailed rows: the plain coder's error, next to rot-lut275 and rot-lut325 on the same rows.
    for (const bool heavy : {false, true}) {
        const rl::Shape shape{64, 1024};
        auto w = gaussian(shape.weights(), heavy ? 9U : 8U);
        if (heavy)
            for (std::size_t i = 0; i < w.size(); i += 37) w[i] *= 6.0F;
        const auto image = rl::pack(shape, w);
        std::vector<float> q(w.size()), q275(w.size()), q325(w.size());
        rl::View::open(rl::bytes(image)).unpack(q);
        const auto image275 = r275::pack({shape.rows, shape.columns}, w);
        r275::View::open(r275::bytes(image275)).unpack(q275);
        const auto image325 = r325::pack({shape.rows, shape.columns}, w);
        r325::View::open(r325::bytes(image325)).unpack(q325);
        const double e225 = relative_error(w, q), e275 = relative_error(w, q275), e325 = relative_error(w, q325);
        std::printf("rot-lut225 plain coder  %s rows: relative weight error %.5e (rot-lut275 %.5e, rot-lut325 %.5e) at %.2f bpw\n",
                    heavy ? "heavy-tailed" : "gaussian", e225, e275, e325, rl::kBitsPerWeight);
        check(e225 < (heavy ? 0.14 : 0.12), "plain coder error bound");
        check(e225 > e275 && e275 > e325, "monotone error across 2.25 / 2.75 / 3.25 bit");
        check(image.size() * rl::kTileBytes * 22U == image275.size() * r275::kTileBytes * 18U, "18 bytes per group against 22");
        check(image.size() * rl::kTileBytes * 26U == image325.size() * r325::kTileBytes * 18U, "18 bytes per group against 26");
    }
    // The rotated entry point is the same search after the rotation.
    auto row = gaussian(rl::kGroup, 3U);
    std::array<float, rl::kGroup> g;
    std::copy(row.begin(), row.end(), g.begin());
    const auto direct = rl::quantize(g);
    rl::rotate(g);
    const auto rotated = rl::quantize_rotated(g);
    check(direct.words == rotated.words && direct.scale == rotated.scale, "quantize is rotate then quantize_rotated");
    g.fill(0.0F);
    g[0] = 1e30F;
    g[1] = 1e30F;
    check(throws<std::overflow_error>([&] { (void)rl::quantize(g); }), "a scale outside binary16 is refused");
}

void test_image() {
    const rl::Shape shape{12, 512, 3};  // four rows per tile
    const auto w = gaussian(shape.weights(), 21U);
    const auto image = rl::pack(shape, w);
    check(image.size() * rl::kTileBytes == shape.bytes(), "image size");
    const auto view = rl::View::open(rl::bytes(image));
    check(view.shape() == shape, "the tag carries the shape");
    // pack is quantize per group in [expert, row, group] order; pack_groups rebuilds the same bytes.
    std::vector<rl::Group> groups;
    for (std::size_t g = 0; g < w.size() / rl::kGroup; ++g)
        groups.push_back(rl::quantize(std::span<const float, rl::kGroup>(w.data() + g * rl::kGroup, rl::kGroup)));
    const auto again = rl::pack_groups(shape, groups);
    check(std::ranges::equal(rl::bytes(again), rl::bytes(image)), "pack_groups of the groups is the packed image");
    std::vector<float> q(w.size());
    view.unpack(q);
    std::array<float, rl::kGroup> one;
    for (unsigned e = 0; e < shape.experts; ++e)
        for (unsigned r = 0; r < shape.rows; r += 5)
            for (unsigned g = 0; g < shape.groups(); g += 3) {
                const auto group = view.group(e, r, g);
                const auto& expected = groups[(std::size_t{e} * shape.rows + r) * shape.groups() + g];
                check(group.words == expected.words && group.scale == expected.scale, "group address");
                rl::dequantize(group, one);
                check(std::equal(one.begin(), one.end(), q.begin() + static_cast<std::ptrdiff_t>(((std::size_t{e} * shape.rows + r) * shape.groups() + g) * rl::kGroup)),
                      "unpack is dequantize per group");
            }

    // Refusals: size, tag of other formats, a damaged tag.
    const auto bytes = rl::bytes(image);
    check(throws<std::invalid_argument>([&] { (void)rl::View::open(bytes.first(bytes.size() - 1)); }), "a short image is refused");
    check(throws<std::invalid_argument>([&] { (void)rl::View::open(bytes.first(0)); }), "an empty image is refused");
    std::vector<std::uint8_t> damaged(bytes.begin(), bytes.end());
    damaged[rl::kScaleOffset] ^= 1U;
    check(throws<std::invalid_argument>([&] { (void)rl::View::open(damaged); }), "a damaged tag is refused");
    const auto image275 = r275::pack({32, 64}, gaussian(2048, 5U));
    const auto image325 = r325::pack({32, 64}, gaussian(2048, 5U));
    check(throws<std::invalid_argument>([&] { (void)rl::View::open(r275::bytes(image275)); }), "a rot-lut275 image is refused");
    check(throws<std::invalid_argument>([&] { (void)rl::View::open(r325::bytes(image325)); }), "a rot-lut325 image is refused");
    const auto small = rl::pack({32, 64}, gaussian(2048, 5U));
    check(throws<std::invalid_argument>([&] { (void)r275::View::open(rl::bytes(small)); }), "rot-lut275 refuses a rot-lut225 image");
    check(throws<std::invalid_argument>([&] { (void)r325::View::open(rl::bytes(small)); }), "rot-lut325 refuses a rot-lut225 image");
    check(rl::valid_tile(shape, bytes.first(rl::kTileBytes)) && !rl::valid_tile({12, 512, 4}, bytes.first(rl::kTileBytes)), "valid_tile checks the shape");
    check(throws<std::invalid_argument>([&] { (void)rl::pack({12, 500}, w); }), "an unaligned shape is refused");
}

void test_gemv() {
    const rl::Shape shape{10, 1024, 4};  // two rows per tile
    const auto w = gaussian(shape.weights(), 31U);
    const auto image = rl::pack(shape, w);
    const auto view = rl::View::open(rl::bytes(image));
    std::vector<float> q(w.size());
    view.unpack(q);
    constexpr unsigned inputs = 3;
    const auto x = gaussian(std::size_t{inputs} * shape.columns, 32U, 1.0F);
    std::vector<float> y(std::size_t{inputs} * shape.rows), ya(y.size());
    std::vector<std::int8_t> codes(x.size());
    std::vector<float> steps(x.size() / rl::kGroup);
    rl::stage_a8(x, shape.columns, codes, steps);
    for (unsigned expert = 0; expert < shape.experts; ++expert) {
        rl::gemv(view, x, inputs, y, expert);
        rl::gemv_a8(view, codes, steps, inputs, ya, expert);
        double worst = 0.0, worst_a8 = 0.0, norm = 0.0;
        for (unsigned r = 0; r < inputs; ++r)
            for (unsigned n = 0; n < shape.rows; ++n) {
                double dense = 0.0;
                const float* row = q.data() + (std::size_t{expert} * shape.rows + n) * shape.columns;
                for (unsigned k = 0; k < shape.columns; ++k) dense += static_cast<double>(row[k]) * static_cast<double>(x[std::size_t{r} * shape.columns + k]);
                worst = std::max(worst, std::fabs(dense - static_cast<double>(y[r * shape.rows + n])));
                worst_a8 = std::max(worst_a8, std::fabs(dense - static_cast<double>(ya[r * shape.rows + n])));
                norm = std::max(norm, std::fabs(dense));
            }
        check(worst < 2e-5 * norm + 1e-6, "gemv is the dense product of the decoded weights (FP32 rounding)");
        check(worst_a8 < 0.02 * norm, "gemv_a8 is the dense product up to the 8-bit input stage");
    }
    check(throws<std::invalid_argument>([&] { rl::gemv(view, x, inputs, y, shape.experts); }),
          "an expert outside the bank is refused");

    // Routed reference: uncombined slots are the per-expert products, combined rows their ordered FMA fold.
    constexpr unsigned top = 2;
    const std::vector<std::uint32_t> ids{3, 0, 1, 1, 2, 3};
    const std::vector<float> coefficients{0.5F, 0.25F, -1.0F, 0.125F, 2.0F, 0.75F};
    std::vector<float> slots(ids.size() * shape.rows), combined(std::size_t{inputs} * shape.rows), one(shape.rows);
    rl::moe(view, x, inputs, {ids, {}, false}, slots);
    rl::moe(view, x, inputs, {ids, coefficients, false}, combined);
    bool slots_ok = true, fold_ok = true;
    for (unsigned r = 0; r < inputs; ++r) {
        std::vector<float> sum(shape.rows, 0.0F);
        for (unsigned k = 0; k < top; ++k) {
            rl::gemv(view, std::span(x).subspan(std::size_t{r} * shape.columns, shape.columns), 1, one, ids[r * top + k]);
            for (unsigned n = 0; n < shape.rows; ++n) {
                slots_ok = slots_ok && std::bit_cast<std::uint32_t>(one[n]) == std::bit_cast<std::uint32_t>(slots[(r * top + k) * shape.rows + n]);
                sum[n] = std::fma(coefficients[r * top + k], one[n], sum[n]);
            }
        }
        for (unsigned n = 0; n < shape.rows; ++n)
            fold_ok = fold_ok && std::bit_cast<std::uint32_t>(sum[n]) == std::bit_cast<std::uint32_t>(combined[r * shape.rows + n]);
    }
    check(slots_ok, "routed slots are the per-expert projections");
    check(fold_ok, "the combine is the slot-ordered FMA fold");
    check(bool(rl::plan(shape, inputs, top, false, true)) && !rl::plan(shape, rl::kMaxInputs + 1), "plans");
    check(throws<std::out_of_range>([&] {
        const std::vector<std::uint32_t> bad{4, 0, 1, 1, 2, 3};
        rl::moe(view, x, inputs, {bad, {}, false}, slots);
    }), "a routed expert outside the bank is refused");
}

void test_window() {
    const rl::Shape full{24, 2048, 3};  // one row per tile
    const auto w = gaussian(full.weights(), 41U);
    const auto image = rl::pack(full, w);
    const auto view = rl::View::open(rl::bytes(image));
    constexpr unsigned first_row = 8, rows = 8, first_group = 16, groups = 8;  // four rows per tile in the window
    const rl::Shape bank{rows, groups * rl::kGroup, 2};
    check(rl::window_fits(full, 1, first_row, rows, first_group, groups) && !rl::window_fits(full, 3, first_row, rows, first_group, groups) &&
              !rl::window_fits(full, 0, first_row, rows, first_group, 32), "window_fits");
    std::vector<std::uint8_t> bytes(bank.bytes());
    const std::size_t one = bytes.size() / bank.experts;
    rl::window(view, 1, first_row, rows, first_group, groups, bank, std::span(bytes).first(one));
    rl::window(view, 2, first_row, rows, first_group, groups, bank, std::span(bytes).subspan(one));
    const auto windowed = rl::View::open(bytes);
    bool same = true;
    for (unsigned e = 0; e < 2; ++e)
        for (unsigned r = 0; r < rows; ++r)
            for (unsigned g = 0; g < groups; ++g) {
                const auto a = windowed.group(e, r, g), b = view.group(e + 1, first_row + r, first_group + g);
                same = same && a.words == b.words && a.scale == b.scale;
            }
    check(same, "a window copies codes and scales unchanged");
}

}  // namespace

int main() {
    try {
        test_geometry();
        test_codebook();
        test_group_codes();
        test_quantize();
        test_image();
        test_gemv();
        test_window();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rot-lut225: %s\n", e.what());
        return 1;
    }
    if (failures) return 1;
    std::puts("rot-lut225 host tests passed");
    return 0;
}
