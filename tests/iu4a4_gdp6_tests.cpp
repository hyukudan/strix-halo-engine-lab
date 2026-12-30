#include "core/iu4a4_gdp6.hpp"

#include <bit>
#include <cstdio>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); return 1; } } while (false)

namespace gdp = strix::core::iu4a4_gdp6;

const auto value = [](unsigned p, unsigned r, unsigned i) {
    const unsigned x = ((p + 1U) * 65537U + r * 257U + i) * 2654435761U;
    return static_cast<float>(static_cast<int>(x >> 20) - 2048);
};

template<class Image>
int check_image(const unsigned (&offsets)[7]) {
    namespace rot = strix::core::iu4a4_rot;
    constexpr unsigned in = 256, blocks = in / 128;
    constexpr auto layout = Image::physical(in);
    CHECK(Image::rows == offsets[6]);
    static_assert(layout.in == in && layout.in != Image::slice(gdp::q).size);
    static_assert(layout.count == 1 && layout.outputs(0) == Image::rows);
    static_assert(!Image::physical(192).admitted());
    alignas(16) static float result[2 * Image::rows + 1];
    CHECK(Image::fits_output(result, 2));
    CHECK(!Image::fits_output(result, 0));
    CHECK(!Image::fits_output(std::span(result).subspan(1), 2));
    CHECK(!Image::fits_output(std::span(result).first(2 * Image::rows - 1), 2));
    CHECK(!Image::output(result, 6).data);
    const typename Image::template Source<decltype(value)> src{value};
    alignas(16) static std::uint8_t storage[Image::rows * in / 2 + 32];
    alignas(16) static float scales[Image::rows * blocks + 8];
    auto codes = std::span(storage).subspan(16, Image::rows * in / 2);
    auto steps = std::span(scales).subspan(4, Image::rows * blocks);
    CHECK(!Image::pack(src, 0, codes, steps));
    CHECK(!Image::pack(src, 192, codes, steps));
    CHECK(!Image::pack(src, in, codes.first(codes.size() - 1), steps));
    CHECK(!Image::pack(src, in, codes, steps.first(steps.size() - 1)));
    CHECK(!Image::pack(src, in, std::span(storage).subspan(1), steps));
    CHECK(!Image::pack(src, in, codes, std::span(scales).subspan(1)));
    CHECK(!Image::fits(in, codes, std::span(reinterpret_cast<float*>(codes.data()), steps.size())));
    CHECK(Image::pack(src, in, codes, steps));
    CHECK(storage[15] == 0 && storage[16 + codes.size()] == 0);
    CHECK(scales[3] == 0 && scales[4 + steps.size()] == 0);
    CHECK(Image::projection(Image::rows) == 6 && Image::slice(6).size == 0);
    for (unsigned p = 0; p < 6; ++p) {
        const auto s = Image::slice(p);
        CHECK(s.first == offsets[p] && s.first + s.size == offsets[p + 1]);
        CHECK(s.code_byte(0, 0) % 16 == 0);
        CHECK(s.aligned_start() == (offsets[p] % 8U == 0));
        CHECK(s.aligned_start() == (s.step(0, 0) % 4U == 0));
        const auto view = Image::output(result, p);
        CHECK(view.data == result + offsets[p] && view.width == s.size && view.stride == offsets[6]);
        CHECK(reinterpret_cast<std::uintptr_t>(view.data) % 16 == 0);
        CHECK(view.data + view.stride + view.width == result + offsets[6] + offsets[p + 1]);
        const unsigned padded = (s.size + 15U) & ~15U;
        std::vector<std::uint8_t> ref(padded * in / 2);
        for (unsigned r = 0; r < s.size; ++r) {
            CHECK(Image::projection(s.first + r) == p);
            for (unsigned b = 0; b < blocks; ++b) {
                const auto read = [&](unsigned i) { return value(p, r, b * 128 + i); };
                const float step = rot::requantise_values(read, b, r, padded, ref.data());
                const unsigned row = offsets[p] + r;
                const unsigned index = b * Image::rows + (row & ~15U) + (row % 2) * 8 + row % 16 / 2;
                CHECK(s.step(r, b) == index && std::bit_cast<unsigned>(steps[index]) == std::bit_cast<unsigned>(step));
            }
            for (unsigned i = 0; i < in; i += 2) {
                CHECK(s.code_byte(r, i) == ((i / 16) * offsets[6] + offsets[p] + r) * 8 + (i % 16) / 2);
                CHECK(codes[s.code_byte(r, i)] == ref[rot::pack_byte(i, r, padded)]);
            }
        }
    }
    return 0;
}

int main() {
    using gdp::Layout;
    gdp::T2::Source<gdp::G64Values> src{};
    constexpr unsigned rows = gdp::T2::slice(gdp::alpha).size;
    std::vector<std::uint16_t> plane(rows * (32U + 2U), 0x3c00U);
    auto* raw = reinterpret_cast<std::uint8_t*>(plane.data());
    raw[64] = 0x87U;
    plane[rows * 32U + 3U] = 0x4000U;
    std::span<const std::uint8_t> bytes{raw, plane.size() * sizeof(std::uint16_t)};
    src.value.in = 127;
    CHECK(!src.value.bind(gdp::alpha, rows, bytes));
    src.value.in = 128;
    CHECK(!src.value.bind(gdp::alpha, rows / 2, bytes));
    CHECK(!src.value.bind(gdp::alpha, rows, bytes.first(bytes.size() - 1)));
    CHECK(!src.value.bind(gdp::count, 0, bytes));
    CHECK(src.value.bind(gdp::alpha, rows, bytes));
    CHECK(src.value(gdp::alpha, 1, 0) == 7.f && src.value(gdp::alpha, 1, 1) == -8.f);
    CHECK(src.value(gdp::alpha, 1, 67) == 6.f);
    using Pair = gdp::BetaAlpha;
    static_assert(Pair::split == 72 && Pair::rows == 96);
    std::vector<std::uint16_t> beta_plane(72 * 34, 0x3c00U);
    for (unsigned i = 0; i < 72 * 32; ++i) beta_plane[i] = static_cast<std::uint16_t>(i * 19U);
    Pair pair{src.value};
    CHECK(pair.value.bind(gdp::beta, 72, {reinterpret_cast<const std::uint8_t*>(beta_plane.data()),
                                         beta_plane.size() * sizeof(std::uint16_t)}));
    std::vector<std::uint8_t> actual(96 * 64), expected(96 * 64);
    for (unsigned col = 0; col < 96; ++col) {
        const unsigned p = col < 72 ? gdp::beta : gdp::alpha;
        const unsigned r = col < 72 ? col : col - 72;
        CHECK(Pair::plane(col) == p && Pair::local(col) == r);
        const auto read = [&](unsigned i) { return pair.value(p, r, i); };
        const float ref = strix::core::iu4a4_rot::requantise_values(read, 0, col, 96, expected.data());
        CHECK(pair.requantise(col, 0, 96, actual.data()) == ref);
    }
    CHECK(actual == expected);
    namespace rot = strix::core::iu4a4_rot;
    gdp::BetaAlphaSource<gdp::Bf16Values> gates{};
    gates.rule = rot::WeightRule::mse_s16;
    gates.value.in = 256;
    std::vector<std::uint16_t> bf(Pair::rows * 256);
    for (unsigned i = 0; i < bf.size(); ++i)
        bf[i] = static_cast<std::uint16_t>(std::bit_cast<unsigned>(value(1, i / 256, i % 256)) >> 16);
    const std::span<const std::uint8_t> data{reinterpret_cast<const std::uint8_t*>(bf.data()), bf.size() * 2};
    const auto alpha = data.subspan(Pair::split * 512);
    CHECK(!gates.value.bind(gdp::alpha, rows, alpha.first(alpha.size() - 1)));
    CHECK(gates.value.bind(gdp::alpha, rows, alpha));
    CHECK(gates.value.bind(gdp::beta, Pair::split, data.first(Pair::split * 512)));
    actual.resize(Pair::rows * 128);
    expected.resize(actual.size());
    for (unsigned col = 0; col < Pair::rows; ++col) {
        for (unsigned b = 0; b < 2; ++b) {
            const float ref = rot::requantise_bf16(bf.data() + col * 256 + b * 128, b, col, Pair::rows,
                                                   expected.data(), rot::WeightRule::mse_s16);
            CHECK(gates.requantise(col, b, Pair::rows, actual.data()) == ref);
        }
    }
    CHECK(actual == expected);
    static_assert(gdp::T2::rows == 18528 && gdp::T2::tiles == 1158);
    static_assert(!Layout<0>::physical(256).admitted());
    CHECK(!Layout<0>::fits_output({}, 1));
    static_assert(!Layout<16>::physical(256).admitted());
    static_assert(!Layout<25>::physical(256).admitted());
    static_assert(!Layout<12, 129>::supported());
    static_assert(!Layout<20, 128, 65>::supported());
    static_assert(!Layout<24, 128, 64, 2>::supported());
    static_assert(!Layout<40, 0xffffffffU, 64, 0xffffffffU>::supported());
    static_assert(!Layout<40>::physical(131200).admitted());
    static_assert(Layout<12>::physical(4096).weight_step_bytes() == 9264U * 32U * sizeof(float));
    static_assert(Layout<20>::physical(4096).weight_code_bytes() == 15440U * 2048U);
    static_assert(!Layout<12>::slice(gdp::alpha).aligned_start());
    static_assert(!Layout<20>::slice(gdp::alpha).aligned_start());
    static_assert(Layout<40>::slice(gdp::alpha).aligned_start());
    CHECK(check_image<Layout<12>>({0, 1536, 6144, 8448, 8484, 8496, 9264}) == 0);
    CHECK(check_image<Layout<20>>({0, 2560, 10240, 14080, 14140, 14160, 15440}) == 0);
    CHECK(check_image<gdp::T2>({0, 3072, 12288, 16896, 16968, 16992, 18528}) == 0);
    CHECK(check_image<Layout<40>>({0, 5120, 20480, 28160, 28280, 28320, 30880}) == 0);
    using Single = Layout<24, 64, 32, 1>;
    CHECK(check_image<Single>({0, 1536, 3072, 3840, 3864, 3888, 4656}) == 0);
    return 0;
}
