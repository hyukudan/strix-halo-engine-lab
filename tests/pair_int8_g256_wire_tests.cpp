// Host unit tests for strix/pair/int8_g256_wire.hpp:
// - layout parity with dist::int8_g256_floats for multiples of 256
// - tail handling (arbitrary n not divisible by 256 or 4) and odd-group zero padding
// - round-trip accuracy and min-scale floor (0x1p-24F)
// - place_ref geometry across two ranks, offsets, and row pitches
// - STRIX_TP2_WIRE_INT8 exact env flag + turbo default behavior
#include "strix/pair/int8_g256_wire.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}
}  // namespace

int main() {
    namespace w = strix::pair::int8_g256_wire;

    // Geometry parity with dist::int8_g256_floats(elems) = elems / 4 + (elems / 256 + 1) / 2.
    check(w::groups(0U) == 0U && w::wire_words(0U) == 0U && w::wire_bytes(0U) == 0U, "zero elems");
    for (const std::size_t n : {256U, 512U, 768U, 1024U, 1536U, 4096U}) {
        const std::size_t legacy = n / 4U + (n / 256U + 1U) / 2U;
        check(w::wire_words(n) == legacy, "matches legacy int8_g256_floats");
        check(w::wire_bytes(n) == legacy * 4U, "wire bytes = wire words * 4");
    }
    check(w::groups(1U) == 1U && w::wire_words(1U) == 65U, "tail n=1 rounds up to 1 group");
    check(w::groups(257U) == 2U && w::wire_words(257U) == 129U, "tail n=257 rounds up to 2 groups");
    check(w::groups(513U) == 3U && w::wire_words(513U) == 194U, "odd groups=3 pads scale word");

    // Odd group count pads trailing half with zero; round-trip error bounded by max / 127.
    {
        constexpr std::size_t n = 300U;  // 2 groups (even) and test 513 (3 groups, odd)
        std::vector<float> src(n);
        for (std::size_t i = 0; i < n; ++i) src[i] = std::sin(static_cast<float>(i) * 0.13F) * (i < 256U ? 4.0F : 0.5F);
        std::vector<std::uint32_t> wire(w::wire_words(n), 0xDEADBEEFU);
        w::pack_ref(src.data(), n, wire.data());
        const std::size_t g = w::groups(n);
        float max_err_g0 = 0.0F, max_err_g1 = 0.0F;
        for (std::size_t i = 0; i < n; ++i) {
            const float err = std::fabs(w::decode_at_ref(wire.data(), g, i) - src[i]);
            if (i < 256U) max_err_g0 = std::fmax(max_err_g0, err);
            else max_err_g1 = std::fmax(max_err_g1, err);
        }
        check(max_err_g0 < 0.04F && max_err_g1 < 0.01F, "per-group scale bounds round-trip error");

        std::vector<float> odd_src(513U, 0.0F);
        odd_src[512U] = 1.0F;
        std::vector<std::uint32_t> odd_wire(w::wire_words(odd_src.size()), 0xFFFFFFFFU);
        w::pack_ref(odd_src.data(), odd_src.size(), odd_wire.data());
        const auto* scales = reinterpret_cast<const std::uint16_t*>(odd_wire.data() + w::scale_offset_words(3U));
        check(scales[3U] == 0U, "odd group count zeroes padding scale half");
        check(std::fabs(w::decode_at_ref(odd_wire.data(), 3U, 512U) - 1.0F) < 0.01F, "tail element decodes accurately");
    }

    // All-zero group keeps min scale floor (no division by zero / NaN).
    {
        std::vector<float> zeros(256U, 0.0F);
        std::vector<std::uint32_t> wire(w::wire_words(zeros.size()), 0U);
        w::pack_ref(zeros.data(), zeros.size(), wire.data());
        bool ok = true;
        for (std::size_t i = 0; i < zeros.size(); ++i) ok = ok && w::decode_at_ref(wire.data(), 1U, i) == 0.0F;
        check(ok, "all-zero group decodes to exact zeros");
    }

    // place_ref geometry across 2 ranks, non-zero offset, pitch > count, rows = 2.
    {
        constexpr std::size_t slot_elems = 10U, at = 1U, pitch = 4U, count = 3U, cols = 6U;
        constexpr std::uint32_t rows = 2U;
        const std::size_t g = w::groups(slot_elems);
        const std::size_t sw = w::wire_words(slot_elems);
        std::vector<std::uint32_t> wire(2U * sw, 0U);
        for (std::size_t q = 0; q < 2U; ++q) {
            std::vector<float> rank_src(slot_elems, 0.0F);
            for (std::uint32_t r = 0; r < rows; ++r)
                for (std::size_t j = 0; j < count; ++j)
                    rank_src[at + r * pitch + j] = static_cast<float>(100U * q + 10U * r + j);
            w::pack_ref(rank_src.data(), slot_elems, wire.data() + q * sw);
        }
        std::vector<float> full(rows * cols, -1.0F);
        w::place_ref(wire.data(), sw, g, at, pitch, count, rows, full.data(), cols);
        float max_err = 0.0F;
        for (std::uint32_t r = 0; r < rows; ++r)
            for (std::size_t c = 0; c < cols; ++c) {
                const std::size_t q = c / count, j = c % count;
                const float want = static_cast<float>(100U * q + 10U * r + j);
                max_err = std::fmax(max_err, std::fabs(full[r * cols + c] - want));
            }
        check(max_err < 1.0F, "place_ref places both ranks accurately");
    }

    // Env knob semantics: unset/empty follows turbo default; explicit "1"/"0" overrides.
    set_env("STRIX_TP2_WIRE_INT8", nullptr);
    check(!w::int8_wire_enabled(false), "unset env + non-turbo => off");
    check(w::int8_wire_enabled(true), "unset env + turbo => on");
    set_env("STRIX_TP2_WIRE_INT8", "1");
    check(w::int8_wire_enabled(false), "STRIX_TP2_WIRE_INT8=1 enables outside turbo");
    set_env("STRIX_TP2_WIRE_INT8", "0");
    check(!w::int8_wire_enabled(true), "STRIX_TP2_WIRE_INT8=0 disables inside turbo");
    set_env("STRIX_TP2_WIRE_INT8", "1extra");
    check(!w::int8_wire_enabled(false), "exact match rejects non-exact value");

    if (failures != 0) return 1;
    std::printf("pair int8_g256 wire tests: PASS\n");
    return 0;
}
