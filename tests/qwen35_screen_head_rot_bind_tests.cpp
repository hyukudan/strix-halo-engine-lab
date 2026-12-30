#include "strix/qwen35/screen_head_rot_bind.hpp"

#include <cstdlib>
#include <stdexcept>

using Head = strix::qwen35::Qwen35RotHead;

static_assert(Head::width == 5120U && Head::vocab == 248320U && Head::prefix == 2048U);
static_assert(Head::Config::columns == 5120U && Head::Config::size == 248320U &&
              Head::Config::prefix == 2048U && Head::Config::words == 160U &&
              Head::Config::blocks == 970U && Head::Config::probes == 243U);
static_assert(Head::Split::first == 64U && Head::Split::last == 96U);
static_assert(Head::code_bytes == 635699200ULL && Head::scale_count == 19865600ULL &&
              Head::head_bytes == 675430400ULL && Head::prefix_scan_bytes == 63569920ULL &&
              Head::sign_index_bytes == 158924800ULL);

static_assert(Head::admits_arch("gfx1151", 32));
static_assert(Head::admits_arch("gfx1151:sramecc-:xnack-", 32));
static_assert(!Head::admits_arch("gfx1151", 64));
static_assert(!Head::admits_arch("gfx1100", 32));
static_assert(!Head::admits_arch("", 32));

static_assert(Head::admits_device(true, true, false, Head::iu4_fmt, Head::width, Head::vocab,
                                  Head::head_bytes, "gfx1151", 32));
static_assert(!Head::admits_device(false, true, false, Head::iu4_fmt, Head::width, Head::vocab,
                                   Head::head_bytes, "gfx1151", 32));
static_assert(!Head::admits_device(true, false, false, Head::iu4_fmt, Head::width, Head::vocab,
                                   Head::head_bytes, "gfx1151", 32));
static_assert(!Head::admits_device(true, true, true, Head::iu4_fmt, Head::width, Head::vocab,
                                   Head::head_bytes, "gfx1151", 32));
static_assert(!Head::admits_device(true, true, false, 8U, Head::width, Head::vocab,
                                   Head::head_bytes, "gfx1151", 32));
static_assert(!Head::admits_device(true, true, false, Head::iu4_fmt, 4096U, Head::vocab,
                                   Head::head_bytes, "gfx1151", 32));
static_assert(!Head::admits_device(true, true, false, Head::iu4_fmt, Head::width, 262144U,
                                   Head::head_bytes, "gfx1151", 32));
static_assert(!Head::admits_device(true, true, false, Head::iu4_fmt, Head::width, Head::vocab,
                                   Head::head_bytes - 1U, "gfx1151", 32));
static_assert(!Head::admits_device(true, true, false, Head::iu4_fmt, Head::width, Head::vocab,
                                   Head::head_bytes, "gfx1151", 64));

static void set_env(const char *key, const char *value) {
#ifdef _WIN32
    if (_putenv_s(key, value)) std::abort();
#else
    if (*value ? setenv(key, value, 1) : unsetenv(key)) std::abort();
#endif
}

int main() {
    constexpr auto rot_key = "STRIX_QWEN_SCREEN_HEAD_ROT";
    constexpr auto sigma_key = "STRIX_QWEN_SCREEN_HEAD_ROT_SIGMA";

    set_env(rot_key, "");
    if (Head::enabled()) return 1;
    set_env(rot_key, "0");
    if (Head::enabled()) return 1;
    set_env(rot_key, "1");
    if (!Head::enabled()) return 1;
    set_env(rot_key, "");

    set_env(sigma_key, "");
    if (Head::configured_sigma() != 9.42f) return 1;
    set_env(sigma_key, "8.33");
    if (Head::configured_sigma() != 8.33f) return 1;
    set_env(sigma_key, "6.0");
    if (Head::configured_sigma() != 6.0f) return 1;
    set_env(sigma_key, "12.0");
    if (Head::configured_sigma() != 12.0f) return 1;
    for (const char *bad : {"5.99", "12.01", "0", "-1", "nan", "inf", "9.42x"}) {
        set_env(sigma_key, bad);
        try {
            (void)Head::configured_sigma();
            return 1;
        } catch (const std::invalid_argument &) {}
    }
    set_env(sigma_key, "");
    return 0;
}
