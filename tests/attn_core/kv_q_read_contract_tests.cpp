#include "strix/lowprec/kv_q.hpp"

#include <array>
#include <cstdio>

namespace {
namespace lp = strix::lowprec;
namespace kv = lp::kv_q;

bool check(bool ok, const char* message) {
    if (!ok) std::fprintf(stderr, "%s\n", message);
    return ok;
}
} // namespace

int main() {
    constexpr auto group = kv::group_size;
    static_assert(group == 16U);
    static_assert(kv::tiles(0U) == 0U && kv::tiles(16U) == 1U && kv::tiles(17U) == 2U);
    static_assert(kv::supported(kv::int4_g16) && kv::supported(kv::nvfp4));
    static_assert(!kv::supported(lp::Operand{lp::Format::int8}));

    std::array<float, group> q{}, output{};
    std::array<std::uint8_t, group / 2U> codes{};
    std::array<float, 1U> scales{1.0F};
    const lp::KvQReadContract contract{lp::Operand{lp::Format::fp32}, kv::int4_g16, kv::int4_g16,
                                      lp::Accumulate::i32_then_fp32, lp::Rounding::nearest_even_saturate};
    lp::KvQReadArgs args{};
    args.query_rows = args.kv_rows = args.query_heads = args.kv_heads = 1U;
    args.head_dim = args.value_dim = group;
    args.q = {q.data(), nullptr, nullptr, nullptr, sizeof(q)};
    args.k = {codes.data(), scales.data(), nullptr, nullptr, sizeof(codes), 0U, sizeof(scales)};
    args.v = args.k;
    args.output = {output.data(), sizeof(output)};
    bool pass = check(kv::valid_read(contract, args), "valid aliased K/V planes rejected");
    auto invalid = args;
    invalid.v.row_stride_bytes = sizeof(codes) - 1U;
    pass &= check(!kv::valid_read(contract, invalid), "truncated I4 plane admitted");
    invalid = args;
    invalid.query_heads = 2U;
    pass &= check(!kv::valid_read(contract, invalid), "overlapping Q and output planes admitted");
    invalid = args;
    invalid.query_position = UINT64_MAX;
    invalid.query_rows = 2U;
    pass &= check(!kv::valid_read(contract, invalid), "overflowing logical positions admitted");
    invalid = args;
    const std::uint32_t map = 0U;
    invalid.selection.map = &map;
    pass &= check(!kv::valid_read(contract, invalid), "map without backing extent admitted");
    invalid = args;
    invalid.kv_rows = 0U;
    invalid.k = invalid.v = {};
    pass &= check(kv::valid_read(contract, invalid), "empty storage rejected");

    args.query_position = 10U;
    args.kv_position = 7U;
    args.window = 2U;
    const std::uint32_t key_limit = 3U;
    args.selection.key_limits = &key_limit;
    pass &= check(!kv::key_visible(args, 0U, 1U) && kv::key_visible(args, 0U, 2U) &&
                  !kv::key_visible(args, 0U, 3U), "window or exclusive logical key limit applied incorrectly");
    args.selection.key_limits = nullptr;
    pass &= check(!kv::key_visible(args, 0U, 4U), "future key admitted by causal attention");
    args.causal = false;
    pass &= check(kv::key_visible(args, 0U, 4U), "future key excluded by noncausal attention");
    return pass ? 0 : 1;
}
