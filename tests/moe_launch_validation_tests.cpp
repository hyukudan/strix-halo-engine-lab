#include <strix/moe/dedup_mask.hpp>
#include <strix/moe/w2_lossless_col.hpp>

using strix::moe::valid_w2_lossless_col_layout;

static_assert(valid_w2_lossless_col_layout(1, 32, 2, 32, 2, 34));
static_assert(valid_w2_lossless_col_layout(1, 32, 4, 64, 4, 68));
static_assert(valid_w2_lossless_col_layout(2, 64, 4, 256, 16, 272));
static_assert(!valid_w2_lossless_col_layout(0, 32, 2, 0, 0, 0));
static_assert(!valid_w2_lossless_col_layout(1, 0, 2, 0, 0, 0));
static_assert(!valid_w2_lossless_col_layout(1, 33, 2, 32, 2, 34));
static_assert(!valid_w2_lossless_col_layout(1, 32, 0, 0, 0, 0));
static_assert(!valid_w2_lossless_col_layout(1, 32, 3, 48, 3, 51));
static_assert(!valid_w2_lossless_col_layout(1, 32, 2, 31, 2, 34));
static_assert(!valid_w2_lossless_col_layout(1, 32, 2, 32, 3, 34));
static_assert(!valid_w2_lossless_col_layout(1, 32, 2, 32, 2, 35));
static_assert(!valid_w2_lossless_col_layout(1U << 31, 128, 1U << 31, 0, 0, 0));

template <int Words>
static bool rejects_excess(unsigned capacity) {
    strix::moe::check_dedup_slots<Words>(0);
    strix::moe::check_dedup_slots<Words>(capacity);
    try {
        strix::moe::check_dedup_slots<Words>(capacity + 1U);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

int main() {
    return rejects_excess<4>(256) && rejects_excess<6>(384) && rejects_excess<10>(640) ? 0 : 1;
}
