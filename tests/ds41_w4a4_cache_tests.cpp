// DS41 prefill W4A4 resident codes: the budget clamps to the host's MemAvailable and keeps the host floor, the layer
// count fits the budget, and the admission check does not wrap (include/strix/ds41_w4a4_cache.hpp).
#include "strix/ds41_w4a4_cache.hpp"
#include "strix/ds41_expert_tp.hpp"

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

// Impl::planned_layer_rows (src/hip_deepseek41_prefill.hip) on the DS41 geometry: encoder layers run every row, a decoder
// layer the cone of plan_suffix_replay with its start rounded down to the window.
std::vector<std::uint32_t> planned(std::uint32_t T, std::uint32_t window, std::uint32_t draft_rows) {
    std::vector<std::uint32_t> r(40U, T);
    strix::ds41::SuffixReplayGeometry g;
    g.layers = 40U;
    g.draft_rows = draft_rows;
    for (const auto& pl : strix::ds41::plan_suffix_replay(g, 0U, T).layers)
        if (pl.layer < 40U) r[pl.layer] = T - static_cast<std::uint32_t>(pl.out_begin / window * window);
    return r;
}
std::vector<std::uint32_t> widest(std::uint32_t max_positions, std::uint32_t window, std::uint32_t draft_rows) {
    return cache::widest_layer_rows(40U, max_positions, window, [&](std::uint32_t T) { return planned(T, window, draft_rows); });
}
unsigned missed_by_last = 0;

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

    const std::vector<std::uint8_t> projected{2, 0, 1, 2, 1, 0};
    expect(cache::fit(projected, none, 4U, 3U, 4U, 2U) == 1U &&
           cache::fit(projected, none, 4U, 3U, 5U, 2U) == 2U &&
           cache::fit(projected, held, 4U, 3U, 5U, 2U) == 3U, "fit: charge the selected projections only");
    // Code placement follows execution order. Tables put full images
    // first so any overflow into the last allocated table is safe.
    static_assert(cache::step_index(0x1dU, 0x09U, 2U) == 0U && cache::step_index(0x1dU, 0x09U, 4U) == 1U &&
                  cache::step_index(0x1dU, 0x09U, 0U) == 2U && cache::step_index(0x1dU, 0x09U, 3U) == 3U);

    // check_w4a4: need + headroom <= free, no wrap; a failure with held buffers is what evicts them before declining.
    static_assert(cache::fits(1U, 2U, 3U) && !cache::fits(2U, 2U, 3U) && !cache::fits(0U, 4U, 3U));
    static_assert(!cache::fits(~std::uint64_t{0}, 2U, 3U));
    const std::uint64_t free_before = 4U * kGiB, buffers = 2U * 3U * kGiB;
    expect(!cache::fits(7U * kGiB, kGiB, free_before) && cache::fits(7U * kGiB, kGiB, free_before + buffers),
           "check: freeing resident codes turns a decline into an admission");

    // At request time model, DSpark, KV and prefill storage are already
    // resident. Neither their original size nor MemFree is another deduction.
    const auto uma = [](std::uint64_t hip, std::uint64_t avail) {
        return cache::Memory{hip, 128U * kGiB, {128U * kGiB, hm::kMiB, avail, true}, true};
    };
    expect(uma(16U * kGiB, 12U * kGiB).reserve() == 4U * kGiB, "UMA keeps the shared host floor");
    expect(uma(16U * kGiB, 12U * kGiB).available() == 8U * kGiB &&
           uma(12U * kGiB, 16U * kGiB).available() == 8U * kGiB, "both counters independently limit a shared allocation");
    expect(cache::reserve_bytes(128U * kGiB, unread, true) == 8U * kGiB &&
           cache::reserve_bytes(128U * kGiB, host(0U, 12U * kGiB), true) == 8U * kGiB &&
           cache::reserve_bytes(128U * kGiB, tight, false) == 8U * kGiB, "no UMA relief with unknown totals or discrete GPU");

    constexpr unsigned base = 4096U, cap = 16384U, chunk = 1024U;
    const auto layout = [](unsigned n, std::uint64_t prefix = 0U) {
        return strix::ds41::prefill_moe_layout(n, 6U, 192U, 5120U, 2304U, 0U, prefix);
    };
    const auto joint = [](unsigned n) { return strix::ds41::prefill_joint_layout(n, 6U, 5120U).bytes; };
    const auto original = layout(base);
    // The W4A4 producer overwrites A8 routes and activations, never raw outputs
    // needed by order/half sum. Smaller workspaces require no extra allocation.
    expect(layout(base, original.o_raw).bytes == original.bytes && layout(base, 1U).o_raw == original.o_raw,
           "A8 prefix is reused, including an exact fit");
    const auto larger = layout(base, original.o_raw + 1U);
    expect(larger.o_raw == original.o_raw + 256U && larger.o_raw % 256U == 0U &&
           larger.bytes - larger.o_raw == std::uint64_t{base} * 6U * 5120U * 4U &&
           larger.o_codes == original.o_codes && larger.o_sums == original.o_sums,
           "slot prefix grows only by aligned excess, keeping every A8 offset and raw slot");
    constexpr auto page = 2U * hm::kMiB;
    static_assert(cache::allocation_charge(0) == 0 && cache::allocation_charge(1) == page &&
                  cache::allocation_charge(page) == page && cache::allocation_charge(page + 1U) == 2U * page &&
                  cache::allocation_charge(5U * kGiB + 1U) == 5U * kGiB + page &&
                  cache::allocation_charge(UINT64_MAX - 1U) == UINT64_MAX);
    const cache::MoeStorage warm{base, original.o_raw, false};
    expect(warm.pending(base, 1U, 192U, 6U, 5120U, 2304U, true) == cache::allocation_charge(joint(base)),
           "only missing joint inputs charged");
    expect(warm.pending(base, original.o_raw + 1U, 192U, 6U, 5120U, 2304U, true) ==
               cache::allocation_charge(larger.bytes) + cache::allocation_charge(joint(base)),
           "width alone never admits a too-small prefix, full replacement charged");
    expect(warm.pending(cap, 0U, 192U, 6U, 5120U, 2304U, false) == cache::allocation_charge(layout(cap).bytes),
           "no joint on single rank");
    expect(cache::MoeStorage{cap, larger.o_raw, true}.pending(base, larger.o_raw, 192U, 6U, 5120U, 2304U, true) == 0U,
           "retained pass and joint have zero new cost");

    const auto pending = [](unsigned n) { return std::uint64_t{n} * 65536U; };
    const cache::StepTables cold{16U, 0U, 200U * hm::kMiB};
    constexpr auto fixed = 3U * kGiB;
    const auto plan = [&](std::uint64_t room) { return cache::plan_window(base, chunk, cap, room, fixed, cold, pending); };
    const auto exact_fit = fixed + pending(8192U) + cold.bytes * cold.selected;
    expect(plan(exact_fit).rows == 8192U && plan(exact_fit).tables == 16U && !plan(exact_fit).cache_budget,
           "widest pass retaining every table before codes");
    expect(plan(exact_fit - 1U).rows == 7168U, "one byte below boundary drops a chunk");
    const auto min_fit = fixed + pending(chunk) + cold.bytes;
    expect(plan(min_fit).rows == chunk && plan(min_fit).tables == 1U && !plan(min_fit - 1U).rows,
           "minimum uses a single shared table and no second A8 scratch");
    expect(plan(fixed + pending(base) + cold.bytes * 5U).tables == 5U, "keep partial step residency within budget");
    const auto roomy = plan(fixed + pending(cap) + cold.bytes * cold.selected + kGiB);
    expect(roomy.rows == cap && roomy.cache_budget == kGiB, "code images receive only surplus");
    const auto huge = [](unsigned) { return ~std::uint64_t{0}; };
    expect(!cache::plan_window(base, chunk, cap, ~std::uint64_t{0}, 1U, cold, huge).rows, "peak cannot wrap");
    expect(!cache::plan_window(base, chunk, cap, ~std::uint64_t{0}, 0U, {}, pending).rows &&
           !cache::plan_window(base, chunk, cap, ~std::uint64_t{0}, 0U, {3U, 4U, 1U}, pending).rows,
           "empty or inconsistent residency refuses");
    const auto tail = cache::plan_window(base, chunk, cap, 7U, 0U, {4U, 1U, 3U, 2U, 2U}, [](unsigned) { return 0U; });
    expect(tail.tables == 4U && tail.new_steps == 7U && !tail.cache_budget, "mixed table growth and exact fit");
    const auto reused = cache::plan_window(base, chunk, cap, 0U, 0U, {16U, 16U, cold.bytes}, [](unsigned) { return 0U; });
    expect(reused.rows == cap && !uma(12U * kGiB, 3U * kGiB).above_floor() && !uma(2U * kGiB, 12U * kGiB).above_floor(),
           "warm hit is still subject to the live floor");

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

    // STRIX_DS41_W4A4_STEPS_AT_LOAD: the table bytes, the load mask and which declines keep the tables.
    static_assert(cache::step_table_bytes(1U, 5120U, 2304U) == 276480U * 4U, "one FP32 per output and 128 inputs");
    static_assert(cache::step_table_bytes(192U, 5120U, 2304U) == 212336640U, "202.5 MiB per expert-parallel layer");
    static_assert(cache::step_table_bytes(384U, 5120U, 2304U) == 424673280U, "405 MiB per world-1 layer");
    {
        const std::uint64_t codes_per_expert = (2U * 2304U * 5120U + 5120U * 2304U) / 2U;  // 4-bit gate / up and down
        expect(codes_per_expert == 16U * cache::step_table_bytes(1U, 5120U, 2304U), "tables are 1/16 of the codes");
        expect(16U * cache::step_table_bytes(192U, 5120U, 2304U) == 3397386240ULL, "16 measured layers: 3.16 GiB per rank");
        expect(cache::step_table_bytes(192U, 5120U, 2304U) != cache::step_table_bytes(192U, 5120U, 2304U + 128U),
               "negative control: another inter changes the bytes");
        // Expert-TP halves: 384 experts x 1152 inter matches 192 experts x 2304 inter per rank (202.5 MiB/layer).
        static_assert(cache::step_table_bytes(384U, 5120U, 1152U) == cache::step_table_bytes(192U, 5120U, 2304U),
                      "expert-TP step table bytes match EP per rank");
        static_assert(strix::ds41::expert_tp::half == 1152U && strix::ds41::expert_tp::down_row_bytes == 420U,
                      "expert-TP dup down row stride is 5 Q2_K blocks (420 B), not truncated 4 blocks (336 B)");
        static_assert(strix::ds41::block_bytes(strix::ds41::WeightFormat::q2_k) *
                          ((strix::ds41::expert_tp::half + strix::ds41::super_block_elements - 1U) /
                           strix::ds41::super_block_elements) == 420U,
                      "ceiling Q2_K block count gives 420 B");
        static_assert(strix::ds41::block_bytes(strix::ds41::WeightFormat::q2_k) *
                          (strix::ds41::expert_tp::half / strix::ds41::super_block_elements) == 336U,
                      "negative control: truncating division yields 336 B (wrong stride)");
        // Expert-TP MoE scratch uses 384 experts x 1152 inter with down_width 1280 (pads 1152 -> 1280).
        // Verify MoeStorage::pending(down_width=1280) charges the padded arena, including the extra 135 MiB @ 16384 rows.
        const auto tp_unpadded = strix::ds41::prefill_moe_layout(cap, 6U, 384U, 5120U, 1152U, 0U, 0U);
        const auto tp_padded = strix::ds41::prefill_moe_layout(cap, 6U, 384U, 5120U, 1152U, 1280U, 0U);
        const std::uint64_t expected_pad = std::uint64_t{cap} * 6U * (1280U + 1280U / 32U * 4U);
        expect(expected_pad == 135U * hm::kMiB && tp_padded.bytes - tp_unpadded.bytes == expected_pad,
               "expert-TP padded arena adds 135 MiB at 16384 rows");
        const auto charged_unpadded = cache::MoeStorage{}.pending(cap, 0U, 384U, 6U, 5120U, 1152U, false, 0U);
        const auto charged_padded = cache::MoeStorage{}.pending(cap, 0U, 384U, 6U, 5120U, 1152U, false, 1280U);
        expect(charged_padded == cache::allocation_charge(tp_padded.bytes) &&
                   charged_padded - charged_unpadded >= expected_pad - 2U * hm::kMiB,
               "MoeStorage::pending charges the padded expert-TP arena");
    }
    {
        // The cluster witness (DeepSeek-V4.1-Flash-1017-Q2, STRIX_DS41_W4A4_A8_LAYERS=1-3,36-38, 32.5K prompt): the run reported
        // a8_layers=0-3,20-39 w4a4_mask=ffff0. Layers 0 and 39 are the policy's A8 layers and 1-3, 36-38 the override;
        // 20-35 are A4 by policy but are decoder layers, whose cone of trailing rows never reaches MIN_ROWS = 8192.
        const auto override_a8 = cache::a8_layers("1-3,36-38").value();
        const auto at_load = cache::load_mask(widest(32768U, 8U, 0U), 8192U, override_a8);
        expect(cache::layer_bits(at_load) == 0xFFFF0U, "load mask = the measured run's w4a4_mask ffff0 (16 layers)");
        expect(cache::layer_bits(at_load) == cache::layer_bits(cache::layer_mask(planned(32500U, 8U, 0U), 8192U, override_a8)),
               "load mask = the 32.5K run's own layer_mask");
        expect(160U * cache::step_table_bytes(192U, 5120U, 2304U) < 32U * kGiB, "16 layers: 3.16 GiB per rank");
        // Negative control: the previous rule (policy + override at any row count) built 32 layers (4-35), 6.33 GiB.
        const auto any_rows = cache::layer_bits(cache::layer_mask(std::vector<std::uint32_t>(40U, 1U), 0U, override_a8));
        expect(std::popcount(any_rows) == 32 && any_rows != cache::layer_bits(at_load),
               "negative control: ignoring the rows builds 32 layers, 16 of them never read");
        // Decoder layers (20-39) are never built at load at the default threshold, whatever the prompt length, window,
        // drafter seed or override; nor is any layer outside the policy (0, 39) or inside the override.
        bool decoders = true, policy = true, overrides = true;
        for (const auto max : {8192U, 16384U, 32768U, 65536U, 131072U, 1048576U})
            for (const auto w : {8U, 64U, 128U, 256U})
                for (const auto draft : {0U, 128U})
                    for (const auto& a8 : {A8Override{}, override_a8, cache::a8_layers("4-35:down").value()}) {
                        const auto bits = cache::layer_bits(cache::load_mask(widest(max, w, draft), 8192U, a8));
                        decoders = decoders && (bits >> 20U) == 0U;
                        policy = policy && (bits & ~normal) == 0U;
                        overrides = overrides && (bits & a8.all) == 0U;
                    }
        expect(decoders, "decoder layers 20-39 are never built at load at MIN_ROWS 8192");
        expect(policy, "policy A8 layers (0, 39) are never built at load");
        expect(overrides, "STRIX_DS41_W4A4_A8_LAYERS layers are never built at load");
        // Without the cone every layer runs every row: the 32 policy layers left by the override are all read, all built.
        const auto no_cone = [](std::uint32_t T) { return std::vector<std::uint32_t>(40U, T); };
        expect(cache::layer_bits(cache::load_mask(cache::widest_layer_rows(40U, 32768U, 8U, no_cone), 8192U, override_a8)) == any_rows,
               "no cone: every policy layer reaches the threshold and is built");
        expect(cache::layer_bits(cache::load_mask(cache::widest_layer_rows(40U, 4096U, 8U, no_cone), 8192U, override_a8)) == 0U,
               "max_positions below the threshold: nothing is built at load");
        // Every fresh run's layer set is inside the load mask, at every prompt length up to max_positions, including a
        // threshold inside the decoder cone, where the window's rounding decides; the widest_layer_rows period bound.
        const std::uint32_t max = 6000U;
        for (const auto w : {8U, 256U})
            for (const auto draft : {0U, 128U})
                for (const auto min : {0U, 1U, 2000U, 2600U, 2700U, 2800U, 2900U, 4096U, 8192U}) {
                    const auto load = cache::layer_bits(cache::load_mask(widest(max, w, draft), min, {}));
                    const auto last = cache::layer_bits(cache::load_mask(planned(max, w, draft), min, {}));
                    bool subset = true, last_only = true;
                    for (std::uint32_t T = 1U; T <= max; ++T) {
                        const auto run = cache::layer_bits(cache::layer_mask(planned(T, w, draft), min, {}));
                        subset = subset && (run & ~load) == 0U;
                        last_only = last_only && (run & ~last) == 0U;
                    }
                    expect(subset, "a fresh run's layer mask is a subset of the load mask");
                    if (!last_only) ++missed_by_last;
                }
        expect(missed_by_last != 0U, "negative control: the rows of max_positions alone miss a shorter prompt's decoder layer");
    }
    {
        expect(cache::memory_short(cache::kShortMemory) && cache::memory_short(cache::kMemoryQuery) &&
                   cache::memory_short("allocation failed: hipMalloc out of memory"),
               "memory declines free the tables");
        expect(!cache::memory_short(cache::kNoLayers) && !cache::memory_short("") && !cache::memory_short("invalid STRIX_DS41_W4A4_A8_LAYERS"),
               "other declines keep the tables");
        // The measured sequence: load, a 512-row warm-up (no layer reaches 8192 rows), then a 32.5K prompt. Model of Routed's
        // built flags: a table is searched (steps_ms > 0) only when its flag is clear at the layer's first pass.
        const auto searches = [&](bool at_load, const char* warmup_reason) {
            const auto a8 = cache::a8_layers("1-3,36-38").value();
            std::vector<std::uint8_t> built(40U, 0U);
            if (at_load) built = cache::load_mask(widest(32768U, 8U, 0U), 8192U, a8);
            const auto warmup = cache::layer_mask(std::vector<std::uint32_t>(40U, 512U), 8192U, a8);
            expect(cache::layer_bits(warmup) == 0U, "the warm-up admits no layer");
            if (cache::memory_short(warmup_reason)) std::fill(built.begin(), built.end(), std::uint8_t{0});  // release(st, keep_steps = false)
            unsigned n = 0;
            const auto run = cache::layer_mask(planned(32500U, 8U, 0U), 8192U, a8);
            for (std::size_t l = 0; l < run.size(); ++l)
                if (run[l] != 0U && built[l] == 0U) ++n;
            return n;
        };
        expect(searches(true, cache::kNoLayers) == 0U, "at load + warm-up keeps them: the first long prompt searches none");
        expect(searches(false, cache::kNoLayers) == 16U, "STRIX_DS41_W4A4_STEPS_AT_LOAD=0: the first long prompt searches 16");
        expect(searches(true, cache::kShortMemory) == 16U, "negative control: a memory decline frees them, the next prompt searches again");
    }
    {  // The load-time admission: every private table + scratch + widest window, all or nothing (Impl::prebuild_w4a4_steps).
        const cache::StepTables load{16U, 0U, cache::allocation_charge(cache::step_table_bytes(192U, 5120U, 2304U) + 256U)};
        const auto at = [&](std::uint64_t room) { return cache::plan_window(base, chunk, cap, room, fixed, load, pending); };
        const auto all = fixed + pending(cap) + load.bytes * load.selected;
        expect(at(all).rows == cap && at(all).tables == load.selected, "room for every table and the widest window: built at load");
        expect(at(all - 1U).rows != cap || at(all - 1U).tables != load.selected,
               "negative control: one byte short: not every table with the widest window, nothing built at load");
    }

    if (failures != 0) return 1;
    std::puts("ds41 w4a4 cache checks pass");
    return 0;
}
