// DS41 prefill W4A4 resident codes: the budget clamps to the host's MemAvailable and keeps the host floor, the layer
// count fits the budget, and the admission check does not wrap (include/strix/ds41_w4a4_cache.hpp).
#include "strix/ds41_w4a4_cache.hpp"

#include <bit>
#include <cstdio>

namespace {

namespace cache = strix::ds41::w4a4_cache;
namespace hm = strix::host_memory;
constexpr std::uint64_t kGiB = hm::kGiB;
int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

hm::Reading host(std::uint64_t total, std::uint64_t available) {
    hm::Reading r;
    r.total = total;
    r.free = available;
    r.available = available;
    r.ok = true;
    return r;
}

}  // namespace

int main() {
    // The quality runner uses every row on all layers. Serving can have a much
    // shorter decoder cone. Identical counts are not enough for the pair vote.
    const std::vector<std::uint32_t> full(40U, 32500U);
    using cache::A8Override;
    const auto normal = cache::layer_bits(cache::layer_mask(full, 8192U, {}));
    expect(std::popcount(normal) == 38 && (normal & 1U) == 0U && (normal >> 39U) == 0U, "TOML keeps layers 0 and 39 at A8");
    expect(cache::down_a8_bits(cache::layer_mask(full, 8192U, {})) == 0U, "TOML has no down-only fallback for DS41");
    const auto extra = cache::a8_layers("1-3,36-38");
    expect(extra && cache::a8_layers("38,36-37,1,1-3") == extra, "extra A8 ranges canonicalize");
    expect(cache::a8_layers("") == A8Override{} && cache::a8_layers("none") == A8Override{}, "no additional A8 layers by default");
    expect(cache::a8_layers("1:all,36-38:all") == cache::a8_layers("1,36-38"), ":all is the bare range");
    {  // STRIX_DS41_W4A4_WEIGHT: unset keeps the policy rule; the one other word is mse_s16; any other word is refused
        const char* set = strix::envcfg::lookup_unrecorded("STRIX_DS41_W4A4_WEIGHT");
        const bool s16 = cache::weight_s16();
        expect(set == nullptr || set[0] == 0 ? !s16 : s16 == (std::string_view(set) == "mse_s16"), "weight rule follows the switch");
        expect(cache::kPolicy.gate_up.weight == strix::lowprec::a4::WeightRule::mse_clip && cache::kPolicy.down.weight ==
                   strix::lowprec::a4::WeightRule::mse_clip,
               "the policy rule (what `policy` keeps) is mse_clip");
    }
    const auto middle = cache::layer_bits(cache::layer_mask(full, 8192U, extra.value_or(A8Override{})));
    expect(middle == (std::uint64_t{0xFFFFFFFFU} << 4U), "quality arm only admits the middle layers");
    const auto shifted = cache::layer_bits(cache::layer_mask(full, 8192U, cache::a8_layers("1-6").value()));
    expect(shifted != middle && std::popcount(shifted) == std::popcount(middle), "pair can distinguish equal-sized sets");
    for (auto list : {"1,", ",1", "3,,4", "1:gate_up", "1:up", "1:", "1,40", "40:down", "2-1", "-1", "2-", "1-4-9", "2, 4", "4294967296"})
        expect(!cache::a8_layers(list), "bad A8 range fails closed");

    // Per-projection fallback: ":down" keeps the layer's gate / up on W4A4 and only its down at A8.
    const auto mixed = cache::a8_layers("1-3,36-38,4-35:down");
    expect(mixed && mixed->all == ((std::uint64_t{7} << 1U) | (std::uint64_t{7} << 36U)) &&
               mixed->down == (((std::uint64_t{1} << 36U) - 1U) & ~std::uint64_t{0xF}),
           ":down ranges parse into the down-only set");
    const auto mixed_mask = cache::layer_mask(full, 8192U, mixed.value());
    expect(cache::layer_bits(mixed_mask) == middle, ":down keeps the layer on the W4A4 gate / up route");
    expect(cache::down_a8_bits(mixed_mask) == middle, ":down moves every middle layer's down to A8");
    expect(mixed_mask[4] == cache::kRouteGateUp && mixed_mask[2] == cache::kRouteA8 && mixed_mask[0] == cache::kRouteA8,
           "route words per layer");
    const auto all_down = cache::a8_layers("0-39:down");
    const auto all_down_mask = cache::layer_mask(full, 8192U, all_down.value());
    expect(cache::layer_bits(all_down_mask) == normal && cache::down_a8_bits(all_down_mask) == normal,
           "0-39:down: every policy A4 layer runs W4A4 gate / up with A8 down (policy A8 layers stay A8)");
    expect(cache::a8_layers("5:down,5") == cache::a8_layers("5"), "a whole-layer fallback wins over a down-only one");
    expect(cache::layer_mask(full, 8192U, cache::a8_layers("10:down").value())[11] == cache::kRouteFull, "other layers stay full W4A4");

    auto cone = full;
    std::fill(cone.begin() + 20, cone.end(), 8191U);
    cone[18] = 8192U;
    cone[19] = 0U;
    expect(cache::layer_bits(cache::layer_mask(cone, 8192U, {~middle, 0U})) == ((1U << 19U) - 16U),
           "execution intersects voted layers with the actual row threshold");
    expect(cache::down_a8_bits(cache::layer_mask(cone, 8192U, {~middle, middle})) == ((1U << 19U) - 16U),
           "the voted down set follows the same row threshold");
    expect(cache::layer_bits(cache::layer_mask(cone, 0U, {})) == (normal & ~(std::uint64_t{1} << 19U)), "zero rows never allocate");
    expect(cache::layer_bits(cache::layer_mask(full, 0U, cache::a8_layers("0-39").value())) == 0U,
           "an all-A8 request needs no W4A4 scratch");

    // Pair vote: both ranks must agree on the down-only set too.
    const cache::Vote v{8192U, 4096U, 2U};
    expect(cache::agree(v, v, middle, middle, middle, middle).rows == 4096U, "agreeing down sets admit");
    expect(cache::agree(v, v, middle, middle).rows == 4096U, "no down set (defaults) admits");
    expect(cache::agree(v, v, middle, middle, middle, 0U).rows == 0U, "disagreeing down sets decline");
    expect(cache::agree(v, v, middle, middle, std::uint64_t{1}, std::uint64_t{1}).rows == 0U, "a down bit outside the layer set declines");
    expect(cache::policy_class_ok() && cache::policy_reason() == nullptr, "DS41 TOML policy is inside the binding's class");

    const hm::Reading unread{};
    // Reserve: max(6 GiB, total / 16), raised to the host floor when meminfo is readable.
    expect(cache::reserve_bytes(64U * kGiB, unread) == 6U * kGiB, "reserve: 6 GiB minimum");
    expect(cache::reserve_bytes(128U * kGiB, unread) == 8U * kGiB, "reserve: total / 16");
    expect(cache::reserve_bytes(32U * kGiB, host(512U * kGiB, 400U * kGiB)) == 16U * kGiB, "reserve: host floor wins");

    // Unreadable meminfo: the device reading alone (free - reserve - held back).
    expect(cache::budget(40U * kGiB, 128U * kGiB, 2U * kGiB, unread) == 30U * kGiB, "budget: device only");
    // MemAvailable below device free clamps the room; the result leaves at least the floor + held back in MemAvailable.
    const hm::Reading tight = host(128U * kGiB, 20U * kGiB);
    const std::uint64_t b = cache::budget(40U * kGiB, 128U * kGiB, 2U * kGiB, tight);
    expect(b == 10U * kGiB, "budget: clamped to MemAvailable");
    expect(tight.available - b >= hm::floor_bytes(tight.total) + 2U * kGiB, "budget: host floor kept");
    // Saturation: nothing when the room does not cover the reserve or the held-back bytes.
    expect(cache::budget(5U * kGiB, 64U * kGiB, 0U, unread) == 0U, "budget: below reserve");
    expect(cache::budget(10U * kGiB, 64U * kGiB, 4U * kGiB, unread) == 0U, "budget: reserve + held back exactly");
    expect(cache::budget(40U * kGiB, 64U * kGiB, ~std::uint64_t{0}, unread) == 0U, "budget: huge held back");

    // Fit: masked layers in order, held buffers free, stops at the first that does not fit, at most `want`.
    const std::vector<std::uint8_t> mask{1, 0, 1, 1, 1, 1};
    const std::vector<std::uint8_t> none(6, 0);
    std::vector<std::uint8_t> held(6, 0);
    held[3] = 1;
    expect(cache::fit(mask, none, 64U, 3U, 7U) == 2U, "fit: budget for two");
    expect(cache::fit(mask, held, 64U, 3U, 7U) == 3U, "fit: a held buffer is free");
    expect(cache::fit(mask, held, 2U, 3U, 100U) == 2U, "fit: at most want");
    expect(cache::fit(mask, none, 64U, 3U, 0U) == 0U, "fit: no budget");
    expect(cache::fit(mask, none, 64U, 3U, 100U) == 5U, "fit: every masked layer");
    expect(cache::fit(mask, std::vector<std::uint8_t>(3, 0), 64U, 1U, 100U) == 2U, "fit: shorter held vector bounds");

    // check_w4a4: need + headroom <= free, no wrap; a failure with held buffers is what evicts them before declining.
    static_assert(cache::fits(1U, 2U, 3U) && !cache::fits(2U, 2U, 3U) && !cache::fits(0U, 4U, 3U));
    static_assert(!cache::fits(~std::uint64_t{0}, 2U, 3U));
    const std::uint64_t free_before = 4U * kGiB, buffers = 2U * 3U * kGiB;
    expect(!cache::fits(7U * kGiB, kGiB, free_before) && cache::fits(7U * kGiB, kGiB, free_before + buffers),
           "check: freeing resident codes turns a decline into an admission");

    // A long HTTP prompt after a short warm-up. The old common scratch is
    // already resident. The replacement and the joint buffers must both fit.
    constexpr unsigned base = 4096U, cap = 16384U;
    const auto raw = [](unsigned n) { return strix::ds41::prefill_moe_layout(n, 6U, 192U, 5120U, 2304U, 0U).bytes; };
    const auto joint = [](unsigned n) { return strix::ds41::prefill_joint_layout(n, 6U, 5120U).bytes; };
    const auto pending = [](unsigned n) { return cache::pending_moe_bytes(base, base, n, 192U, 6U, 5120U, 2304U); };
    const auto missing = [](unsigned n) { return 7U * kGiB + std::uint64_t{n} * 16384U; };
    expect(pending(cap) == raw(cap) + joint(cap), "budget charges full replacement, not the delta");
    expect(pending(base) == joint(base), "existing scratch need not be allocated again");
    expect(cache::pending_moe_bytes(0U, base, cap, 192U, 6U, 5120U, 2304U) == raw(base) + pending(cap),
           "cold admission counts base plus replacement");
    expect(cache::pending_moe_bytes(cap, base, base, 192U, 6U, 5120U, 2304U) == joint(cap),
           "retained wide scratch has a wide joint pass");
    const auto plan = [&](std::uint64_t room) { return cache::plan_window(base, 1024U, cap, room, missing, pending); };
    const auto exact_fit = missing(8192U) + pending(8192U);
    expect(plan(exact_fit).rows == 8192U && plan(exact_fit).cache_budget == 0U, "shrink window before optional codes");
    expect(plan(exact_fit - 1U).rows == 7168U, "one byte below the boundary picks the next smaller chunk");
    expect(plan(missing(base) + pending(base) - 1U).rows == 0U, "insufficient minimum declines W4A4");
    const auto roomy = plan(missing(cap) + pending(cap) + kGiB);
    expect(roomy.rows == cap && roomy.cache_budget == kGiB, "ample capacity keeps the widest window");
    expect(cache::plan_window(base, 1024U, cap, pending(base) - 1U, [](unsigned) { return 0U; }, pending).rows == 0U,
           "warm admission rechecks future allocations even when all weights are held");
    const auto huge = [](unsigned) { return ~std::uint64_t{0}; };
    expect(cache::plan_window(base, 1024U, cap, ~std::uint64_t{0}, huge, pending).rows == 0U, "peak cannot overflow");

    const auto tiny = cache::plan_window(1024U, 1024U, cap, missing(1024U) + pending(1024U), missing, pending);
    expect(tiny.rows == 1024U && tiny.cache_budget == 0U && pending(1024U) == pending(base),
           "W4A4 may slice a larger live raw slot buffer without shrinking the base A8 allocation");
    const cache::Vote fast{8192U, cap, 7U}, tight_rank{8192U, 3072U, 1U};
    const auto pair = cache::agree(fast, cache::Vote::unpack(tight_rank.word()), normal, normal);
    expect(pair.rows == 3072U && pair.codes == 1U && pair.threshold == 8192U &&
           pair.word() == cache::agree(tight_rank, cache::Vote::unpack(fast.word()), normal, normal).word(),
           "both ranks choose the smaller window and cache after a wire round trip");
    expect(!cache::agree(fast, tight_rank, middle, shifted).word() &&
           !cache::agree(fast, {0U, cap, 7U}, normal, normal).word() &&
           !cache::agree(fast, {}, normal, normal).word() &&
           !cache::agree(fast, tight_rank, 0U, 0U).word(), "one refusal or a different numerical policy vetoes both");
    expect(cache::Vote{0U, 65535U, 0U}.word() != 0U && !cache::Vote{0U, 65536U, 0U}.word(),
           "threshold and resident count can be zero but CSR rows must fit");
    if (failures != 0) return 1;
    std::puts("ds41 w4a4 cache checks pass");
    return 0;
}
