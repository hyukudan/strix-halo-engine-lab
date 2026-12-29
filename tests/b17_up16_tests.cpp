#include "strix/hip/core/b17_up16.hpp"
#include <bit>
#include <cmath>
#include <initializer_list>
#include <cstdint>
#include <cstdio>
#include <cstring>

static int half_bits(float v) {
    return std::bit_cast<std::uint16_t>(static_cast<_Float16>(v));
}

int main(int argc, char **argv) {
    const bool exhaustive = argc == 2 && std::strcmp(argv[1], "--exhaustive") == 0;
    int worst = 0, raw_worst = 0;
    unsigned witness = 0, raw_witness = 0;
    std::uint64_t changed = 0;
    auto check = [&](unsigned bits) {
        const float v = std::bit_cast<float>(bits);
        const float p = v > 0.0f ? v : 0.0f;
        const float t = 16.0f * std::tanh(p / 16.0f);
        const int ref = half_bits(t * t);
        const float raw = 16.0f - 32.0f * (1.0f / (1.0f + std::exp2(p * (2.0f * 1.4426950408889634f / 16.0f))));
        const int raw_err = std::abs(half_bits(raw * raw) - ref);
        const int err = std::abs(half_bits(strix::hip::core::b17::fast_up16(v)) - ref);
        changed += err != 0;
        if (err > worst) { worst = err; witness = bits; }
        if (raw_err > raw_worst) { raw_worst = raw_err; raw_witness = bits; }
    };
    // CTest samples over four million inputs. --exhaustive covers all
    // nonnegative binary32 patterns including infinities and NaNs.
    for (unsigned b = 0; b < 0x80000000U; b += exhaustive ? 1U : 509U) check(b);
    for (unsigned b : {1U, 0x007fffffU, 0x00800000U, 0x393504f4U, 0x3af6d603U,
                       0x3f7fffffU, 0x3f800000U, 0x3f800001U, 0x429fffffU, 0x42a00000U,
                       0x42a00001U, 0x7f7fffffU, 0x7f800000U, 0x7f800001U, 0x7fc00000U})
        if (!exhaustive) check(b);
    for (unsigned b : {0U, 1U, 0x3f800000U, 0x7f800000U, 0x7fc00000U, 0x7f800001U})
        check(b | 0x80000000U);
    std::printf("raw %d @ %08x, fast %d @ %08x, changed %llu\n",
                raw_worst, raw_witness, worst, witness, static_cast<unsigned long long>(changed));
    return worst > 1;
}
