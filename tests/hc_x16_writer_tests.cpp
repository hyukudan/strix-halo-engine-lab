#include "strix/hip/core/hc_x16_writer.cuh"
#include "strix/numeric/bf16_bits.hpp"
#include "strix/weight/formats/ieee_half.hpp"

#include <bit>
#include <cstdio>
#include <vector>

namespace {
using U16 = std::uint16_t;

// Host test converter. The finite encoder excludes infinities and NaNs.
U16 half_bits(float v) {
    U16 out{};
    if (strix::weight::ieee_half::encode_finite(v, out)) return out;
    const auto bits = std::bit_cast<std::uint32_t>(v);
    return U16(((bits >> 16U) & 0x8000U) | 0x7c00U | ((bits >> 13U) & 0x3ffU));
}

template<bool Mirror, unsigned Width = 0, class Convert>
bool check(unsigned width, unsigned shift, Convert convert) {
    constexpr unsigned rows = 3;
    constexpr unsigned patterns[] = {0x80000000U, 0x7fc12345U, 0x7f800000U, 0xff800000U,
                                     0xffc02000U, 0U, 0x33800000U, 0x3f801000U};
    constexpr unsigned capacity = rows * 3072U + 32U;
    alignas(16) U16 actual[capacity];
    U16 expected[capacity];
    for (unsigned i = 0; i < capacity; ++i) actual[i] = expected[i] = 0xdeadU;
    std::vector<float> input(rows * width), mirror(rows * width + 2U, -42.f);
    auto reference = mirror;
    const unsigned base = 8U + shift;
    for (unsigned r = 0; r < rows; ++r) {
        for (unsigned k = 0; k < width; ++k) {
            const unsigned j = r * width + k;
            const float v = k % 16U < 8U ? std::bit_cast<float>(patterns[(k + r) % 8U]) : float(j);
            input[j] = v;
            expected[base + (k / 64U * rows + r) * 64U + k % 64U] = convert(v);
            if constexpr (Mirror) reference[j + 1U] = v;
        }
        float* output = Mirror || r != 0U ? mirror.data() + 1 : nullptr;
        if constexpr (Width != 0) {
            const strix::hip::core::hc::X16NormStore<Mirror, U16, Convert> store{actual + base, rows, convert};
            const auto row = store.template bind_hc_row<Width>(r, output);
            for (unsigned k = 0; k < Width; ++k)
                row.emit(k, [&](unsigned i) { return input.at(r * Width + (k & ~7U) + i); });
        } else {
            for (unsigned k = 0; k < width; k += 8U)
                strix::hip::core::hc::write_x16_chunk<Mirror>(
                    actual + base, output, rows, r, width, k / 8U, input.data() + r * width + k, convert);
        }
        strix::hip::core::hc::write_x16_chunk<Mirror>(
            actual + base, nullptr, rows, r, width, (width + 7U) / 8U, nullptr, convert);
    }
    return std::memcmp(actual, expected, sizeof(actual)) == 0 &&
           std::memcmp(mirror.data(), reference.data(), mirror.size() * sizeof(float)) == 0;
}
} // namespace

int main() {
    for (unsigned shift = 0; shift < 8U; ++shift)
        for (auto convert : {half_bits, static_cast<U16 (*)(float)>(strix::numeric::bf16_bits::float_to_bf16)})
            if (!check<true, 3072>(3072, shift, convert) || !check<false, 3072>(3072, shift, convert) ||
                !check<true, 259>(259, shift, convert) || !check<false, 259>(259, shift, convert))
                return 1;
    std::vector<unsigned> widths{3072U};
    for (unsigned i = 0; i <= 130U; ++i) widths.push_back(i);
    for (unsigned width : widths)
        for (unsigned shift = 0; shift < 8U; ++shift)
            for (auto convert : {half_bits, static_cast<U16 (*)(float)>(strix::numeric::bf16_bits::float_to_bf16)})
                if (!check<true>(width, shift, convert) || !check<false>(width, shift, convert)) {
                    std::fprintf(stderr, "HC x16 mismatch width=%u shift=%u\n", width, shift);
                    return 1;
                }
}
