#include "core/iu4a4_gdp6.hpp"

#include <bit>
#include <cstdio>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); return 1; } } while (false)

int main() {
    namespace rot = strix::core::iu4a4_rot;
    using Image = strix::core::iu4a4_gdp6::T2;
    static_assert(Image::rows == 18528 && Image::tiles == 1158);
    constexpr unsigned offsets[] = {0, 3072, 12288, 16896, 16968, 16992, 18528};
    constexpr unsigned in = 256, blocks = in / 128;
    constexpr auto layout = Image::physical(in);
    static_assert(layout.count == 1 && layout.outputs(0) == Image::rows);
    static_assert(!Image::physical(192).admitted());
    alignas(16) static float result[2 * Image::rows + 1];
    CHECK(Image::fits_output(result, 2));
    CHECK(!Image::fits_output(result, 0));
    CHECK(!Image::fits_output(std::span(result).subspan(1), 2));
    CHECK(!Image::fits_output(std::span(result).first(2 * Image::rows - 1), 2));
    CHECK(!Image::output(result, 6).data);
    const auto value = [](unsigned p, unsigned r, unsigned i) {
        const unsigned x = ((p + 1U) * 65537U + r * 257U + i) * 2654435761U;
        return static_cast<float>(static_cast<int>(x >> 20) - 2048);
    };
    const Image::Source<decltype(value)> src{value};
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
    CHECK(Image::pack(src, in, codes, steps));
    CHECK(storage[15] == 0 && storage[16 + codes.size()] == 0);
    CHECK(scales[3] == 0 && scales[4 + steps.size()] == 0);
    CHECK(Image::projection(Image::rows) == 6 && Image::slice(6).size == 0);
    for (unsigned p = 0; p < 6; ++p) {
        const auto s = Image::slice(p);
        CHECK(s.first == offsets[p] && s.first + s.size == offsets[p + 1]);
        CHECK(s.code_byte(0, 0) % 16 == 0 && s.step(0, 0) % 4 == 0);
        const auto view = Image::output(result, p);
        CHECK(view.data == result + offsets[p] && view.width == s.size && view.stride == 18528);
        CHECK(reinterpret_cast<std::uintptr_t>(view.data) % 16 == 0);
        CHECK(view.data + view.stride + view.width == result + 18528 + offsets[p + 1]);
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
                CHECK(s.code_byte(r, i) == ((i / 16) * 18528 + offsets[p] + r) * 8 + (i % 16) / 2);
                CHECK(codes[s.code_byte(r, i)] == ref[rot::pack_byte(i, r, padded)]);
            }
        }
    }
    return 0;
}
