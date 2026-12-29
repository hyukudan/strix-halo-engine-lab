#include "models/nemochonk/flash_mxf8.hpp"
#include "strix/env_flags.hpp"

using namespace strix::nemochonk::flash_fast_cuda::mxf8;
static_assert(!eligible(false, 9) && !eligible(true, 0) && !eligible(true, 8));
static_assert(eligible(true, 9) && eligible(true, 32) && eligible(true, 33));
static_assert(eligible(true, 65535U * 32U) && !eligible(true, 65535U * 32U + 1U));
static_assert(fallback(true, 12, 0, true) == nullptr);
static_assert(fallback(false, 12, 0, true) != nullptr);
static_assert(fallback(true, 12, 0, false) != nullptr);
static_assert(fallback(true, 12, 1, true) != nullptr);
static_assert(fallback(true, 13, 0, true) != nullptr);
static_assert(fallback(true, 8, 9, true) != nullptr);

int main() {
    const auto parse = [](const char *raw) {
        return strix::envcfg::parse_strict_flag("STRIX_F422_PF_MXF8", raw, false);
    };
    if (parse(nullptr) || parse("") || parse("false") || parse("0") || !parse("1")) return 1;
    try {
        (void)parse("1oops");
    } catch (const std::invalid_argument &) {
        return 0;
    }
    return 2;
}
