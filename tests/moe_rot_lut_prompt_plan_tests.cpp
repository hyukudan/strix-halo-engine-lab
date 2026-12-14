// Host tests: strix/moe_rot_lut_prompt_plan.hpp, the plan of routed-expert prompt rows on a bound rot-lut pack.
//  - staging: the 64 FP16 operands a weight column stages per K64 step (stage_step, the statement the device decoder
//    moe_core/grouped_rot_lut_f16.hpp follows) are the format's (tier, code) FP16 table entries in ascending K, for
//    every step of multi-tile rows of both widths; the 128-row tile's two parts of a step cover the same groups;
//  - scale: the worst rotated value (16 x the row peak) stays inside FP16 with kRotationHeadroom and overflows with
//    one bit less (negative control);
//  - admission, tile choice and launch grids; the stored-release rule names every remaining reader;
//  - route: the Qwen4 Q4_K route with the bound pack (A8 envelope union steps inside the prompt walk's reference scope,
//    T 16384 blocks of a 32K prompt and the blocks of an 11.7K prompt) takes every full-T routed step from the pack
//    (prompt launches > 0), with the undeclared reference scope and the A8-union refusal as negative controls (the two
//    bypasses that left the receipt at prompt=0), and the scratch reserved at setup holds the pack pass.
#include "strix/moe_rot_lut_prompt_plan.hpp"

#include "core/iu4r.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string_view>
#include <vector>

namespace {

namespace rl = strix::weight::rot_lut;
namespace plan = strix::moe_rot_lut_prompt;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

template <unsigned Bits>
rl::Header<Bits> random_header(std::mt19937& rng) {
    // Strictly increasing magnitudes in [1, 127].
    rl::Header<Bits> h;
    const unsigned levels = rl::Storage<Bits>::levels;
    std::vector<int> pool(127);
    for (int i = 0; i < 127; ++i) pool[static_cast<std::size_t>(i)] = i + 1;
    std::shuffle(pool.begin(), pool.end(), rng);
    std::sort(pool.begin(), pool.begin() + levels);
    for (unsigned i = 0; i < levels; ++i) h.table[i] = static_cast<std::int8_t>(pool[i]);
    return h;
}

template <unsigned Bits>
void staging(std::mt19937& rng) {
    using S = rl::Storage<Bits>;
    constexpr unsigned kTiles = 3U, kWidth = kTiles * rl::kTile;
    std::size_t compared = 0, mismatched = 0, wrong_order = 0;
    for (unsigned round = 0; round < 24U; ++round) {
        const auto header = random_header<Bits>(rng);
        check(*header.invalid() == '\0', "test header is valid");
        const auto lut = rl::fp16_lut(header);
        const auto table = rl::device_table(header);
        std::vector<std::uint8_t> row(S::row_bytes(kWidth));
        for (auto& b : row) b = static_cast<std::uint8_t>(rng());
        const auto load = [](const std::uint8_t* p) { return rl::detail::load32(p); };
        for (unsigned step = 0; step < kWidth / plan::kStep; ++step) {
            std::uint16_t staged[plan::kStep];
            plan::stage_step<Bits>(row.data(), step, table, load, staged);
            const std::uint8_t* tile = row.data() + static_cast<std::size_t>(step / 4U) * S::tile_bytes;
            for (unsigned k = 0; k < plan::kStep; ++k) {
                const unsigned element = plan::kStep * (step % 4U) + k;  // K inside the tile
                const std::uint16_t want = lut[(S::tier(tile, element / rl::kGroup) << Bits) | S::code(tile, element)];
                ++compared;
                if (staged[k] != want) ++mismatched;
                // Negative control: the neighbouring element's entry is a different operand somewhere.
                const unsigned other = element ^ 1U;
                if (staged[k] != lut[(S::tier(tile, other / rl::kGroup) << Bits) | S::code(tile, other)]) ++wrong_order;
            }
        }
    }
    check(mismatched == 0U, Bits == 4U ? "lut4: staged step == table operands in ascending K" :
                                         "lut6: staged step == table operands in ascending K");
    check(wrong_order != 0U, "negative control: a swapped element order is detected");
    std::printf("rot-lut%u prompt staging: %zu operands compared, %zu mismatched\n", Bits, compared, mismatched);
}

void parts() {
    // 64-row tile: one thread reads both groups of a step; 128-row tile: part p reads group 2 (s % 4) + p.
    bool ok = true;
    for (unsigned step = 0; step < 16U; ++step) {
        ok = ok && plan::step_tile(step) == step / 4U;
        for (unsigned q = 0; q < 2U; ++q)
            ok = ok && plan::step_group(step, 0U, q) == plan::step_group(step, q, 0U) && plan::step_group(step, 0U, q) == 2U * (step % 4U) + q;
    }
    check(ok, "both tiles read the same groups of a step");
    check(plan::groups_per_thread(16U) == 2U && plan::groups_per_thread(18U) == 1U, "groups per thread");
    check(plan::low_offset(7U) == 112U && plan::high_offset<6U>(0U) == 128U && plan::high_offset<6U>(7U) == 184U &&
              rl::Storage<6U>::tier_offset == 192U && rl::Storage<4U>::tier_offset == 128U,
          "group storage offsets");
    check(plan::tier_of(0xfedcba98U, 0U) == 8U && plan::tier_of(0xfedcba98U, 7U) == 15U, "tier nibble of a group");
}

void headroom() {
    namespace r = strix::core::iu4r;
    bool inside = true, control = false;
    for (unsigned j = 0; j < r::kBlock; j += 17U) {
        // x = peak * sign(R[j][i]): the rotated element j is exactly 16 x peak, the largest any block can produce.
        float basis[r::kBlock] = {};
        basis[j] = 1.0F;
        r::unrotate256(basis);
        for (const float peak : {8192.0F, 12000.0F, std::nextafter(16384.0F, 0.0F)}) {  // peak * 2^s in [2^13, 2^14)
            float x[r::kBlock];
            for (unsigned i = 0; i < r::kBlock; ++i) x[i] = basis[i] > 0.0F ? peak : -peak;
            r::rotate256(x);
            float largest = 0.0F;
            for (const float v : x) largest = std::fmax(largest, std::fabs(v));
            check(largest == 16.0F * peak && std::fabs(x[j]) == largest, "worst case: a rotated value of 16 x the peak");
            std::uint16_t bits = 0;
            inside = inside && strix::weight::ieee_half::encode_finite(std::ldexp(largest, plan::staged_exponent(0)), bits);
            if (!strix::weight::ieee_half::encode_finite(std::ldexp(largest, plan::staged_exponent(0) + 1), bits)) control = true;
        }
    }
    check(inside, "rotated, scaled values stay inside FP16 with the rotation headroom");
    check(control, "negative control: one bit less headroom overflows FP16");
    check(plan::staged_exponent(5) == 2 && plan::staged_exponent(-120) == -123, "staged exponent");
}

void admission() {
    const plan::Geometry g{2048U, 512U, 256U, 8U};
    check(plan::refusal(g, 4U, 4U, 4U) == nullptr && plan::refusal(g, 6U, 6U, 4U) == nullptr, "admitted widths");
    check(plan::refusal(g, 4U, 6U, 4U) != nullptr, "gate and up of two widths are refused");
    check(plan::refusal(g, 5U, 5U, 4U) != nullptr && plan::refusal(g, 4U, 4U, 0U) != nullptr, "unknown widths are refused");
    check(plan::refusal({2000U, 512U, 256U, 8U}, 4U, 4U, 4U) != nullptr && plan::refusal({2048U, 448U, 256U, 8U}, 4U, 4U, 4U) != nullptr &&
              plan::refusal({2048U, 768U, 256U, 8U}, 4U, 4U, 4U) != nullptr && plan::refusal({4096U, 512U, 256U, 8U}, 4U, 4U, 4U) != nullptr,
          "widths outside the tile contract are refused");
    check(plan::refusal({2048U, 512U, 256U, 12U}, 4U, 4U, 4U) != nullptr && plan::refusal({2048U, 512U, 4U, 8U}, 4U, 4U, 4U) != nullptr &&
              plan::refusal({2048U, 512U, 1024U, 8U}, 4U, 4U, 4U) != nullptr,
          "routes outside the tile contract are refused");
    check(plan::rows_admitted(16U) && plan::rows_admitted(4096U) && !plan::rows_admitted(8U) && !plan::rows_admitted(20U), "row contract");

    const auto small = plan::pass(g, 2048U), wide = plan::pass(g, 4096U);
    check(small.tune == 16U && small.cap == 64U && small.batches == 512U && small.gate_up == plan::Grid{4U, 512U, 256U} &&
              small.down == plan::Grid{8U, 512U, 256U} && small.rotate_hidden == plan::Grid{8U, 2048U, 32U} &&
              small.rotate_slots == plan::Grid{16U, 2048U, 32U},
          "64-row pass: grids");
    check(wide.tune == 18U && wide.cap == 128U && wide.batches == 512U && wide.gate_up == plan::Grid{4U, 512U, 512U} &&
              wide.down == plan::Grid{8U, 512U, 512U} && wide.rotate_slots == plan::Grid{16U, 4096U, 32U},
          "128-row pass: grids");
    check(plan::pass(g, 16U).batches == 128U, "a short pass is bounded by its assignments");
    check(plan::kIdentity == std::string_view("moe-rotlut-f16-prompt-v1") && plan::kSwitch == std::string_view("STRIX_ROT_LUT_PREFILL"),
          "identity and switch names");
}

// A prompt of `tokens` tokens in blocks of at most `block` rows (the walk's full-T steps; a tail keeps its own rows).
std::vector<unsigned> prompt_blocks(unsigned tokens, unsigned block) {
    std::vector<unsigned> rows;
    for (unsigned left = tokens; left != 0U;) {
        const unsigned n = left < block ? left : block;
        rows.push_back(n);
        left -= n;
    }
    return rows;
}

// The CLI prompt walk as the launcher sees it (hip_moe_experts_launcher.hip prompt_rot_lut_banks walks step_decision):
// one routed full-T step per layer and block. `lookup(scope)`: what the binding's lookups answer in that scope.
struct Walk {
    unsigned prompt = 0, stored = 0, silent = 0;
    const char* first_decline = nullptr;
};
Walk walk_prompt(bool binding_on, const plan::Scope& scope, const plan::Geometry& g, unsigned layers, const std::vector<unsigned>& blocks,
                 unsigned gate_bits, unsigned up_bits, unsigned down_bits, bool a8_union, bool route_prune = false) {
    Walk w;
    for (const unsigned rows : blocks)
        for (unsigned layer = 0; layer < layers; ++layer) {
            plan::Step step;
            step.geometry = g;
            step.rows = rows;
            step.registered = true;  // the pack binds the gate, up and down banks of every layer (routed_gate/up/down: 40)
            const bool open = plan::lookup_open(scope);  // hip_rot_lut::find_bound_prompt answers only in an open scope
            step.gate_bits = open ? gate_bits : 0U;
            step.up_bits = open ? up_bits : 0U;
            step.down_bits = open ? down_bits : 0U;
            step.tables = open;
            step.route_prune = route_prune;
            step.a8_union = a8_union;
            const auto d = plan::step_decision(binding_on, scope, step);
            if (d.pack) ++w.prompt;
            else {
                ++w.stored;
                if (!d.decline) ++w.silent;
                else if (!w.first_decline) w.first_decline = d.decline;
            }
        }
    return w;
}

void qwen4_q4k_route() {
    // qwen4-35b-a3b: hidden 2048, routed ffn 512, 256 experts, top_k 8, 40 layers. The Q4_K file runs the A8 expert
    // configuration, so its prompt organization is the A8 envelope union (moe_union=a8-envelope): every routed full-T
    // step is an A8 union step. The CLI walk holds one reference scope (suspend depth 1) and declares it.
    const plan::Geometry g{2048U, 512U, 256U, 8U};
    constexpr unsigned kLayers = 40U;
    const plan::Scope walk{1, 1, false};        // SuspendScope + PromptWalkScope (apps/hip_decode_token_main.cpp)
    const plan::Scope undeclared{1, -1, false};  // the walk before the fix: a reference scope nobody declared
    const plan::Scope golden{2, 1, false};       // a golden replay nested inside the walk
    const plan::Scope tap{1, 1, true};
    const plan::Scope open{0, -1, false};        // a walk without a reference scope

    check(plan::lookup_open(walk) && plan::lookup_open(open), "the declared walk scope and an unsuspended thread are open");
    check(!plan::lookup_open(undeclared) && !plan::lookup_open(golden) && !plan::lookup_open(tap) &&
              !plan::lookup_open({2, -1, false}) && !plan::lookup_open({1, 0, false}),
          "an undeclared or nested reference scope and a tap stay closed");
    // A closed-lookup decline names the scope that held the rows; an open scope adds nothing to its decline rows.
    check(plan::scope_suffix(walk).empty() && plan::scope_suffix(open).empty(), "an open scope adds no suffix");
    check(plan::scope_suffix(undeclared) == " (suspend_depth=1 walk_depth=-1 tap=0)" &&
              plan::scope_suffix(golden) == " (suspend_depth=2 walk_depth=1 tap=0)" &&
              plan::scope_suffix(tap) == " (suspend_depth=1 walk_depth=1 tap=1)",
          "a closed scope names its depths and tap");

    // 32K prompt (32,768 tokens, T 16384) and the 11.7K prompt, in the pack's width pairs (lut4+6: 4-bit gate / up with a
    // 4-bit or 6-bit down, and 6-bit gate / up).
    struct Prompt { unsigned tokens, block; const char* name; };
    for (const Prompt& prompt : {Prompt{32768U, 16384U, "32K"}, Prompt{11704U, 8192U, "11.7K"}, Prompt{11704U, 16384U, "11.7K one block"},
                                 Prompt{11704U, 2048U, "11.7K T2048"}}) {
        const auto blocks = prompt_blocks(prompt.tokens, prompt.block);
        const auto steps = static_cast<unsigned>(blocks.size()) * kLayers;
        for (const auto& bits : {std::array<unsigned, 3>{4U, 4U, 4U}, std::array<unsigned, 3>{4U, 4U, 6U}, std::array<unsigned, 3>{6U, 6U, 4U},
                                 std::array<unsigned, 3>{6U, 6U, 6U}}) {
            const auto w = walk_prompt(true, walk, g, kLayers, blocks, bits[0], bits[1], bits[2], true);
            if (w.prompt == 0U || w.prompt != steps || w.stored != 0U) {
                std::printf("FAIL %s gate %u up %u down %u: prompt=%u of %u steps (%s)\n", prompt.name, bits[0], bits[1], bits[2],
                            w.prompt, steps, w.first_decline ? w.first_decline : "silent");
                ++failures;
            }
        }
        // The exact organization (no A8 union) takes the same steps.
        check(walk_prompt(true, walk, g, kLayers, blocks, 4U, 4U, 6U, false).prompt == steps, "exact union steps run from the pack");
        check(walk_prompt(true, open, g, kLayers, blocks, 4U, 4U, 6U, true).prompt == steps, "a walk without a reference scope runs from the pack");

        // Negative controls: each bypass keeps every step on the stored experts, and none of them is silent.
        const auto before = walk_prompt(true, undeclared, g, kLayers, blocks, 4U, 4U, 6U, true);
        check(before.prompt == 0U && before.stored == steps && before.silent == 0U && before.first_decline != nullptr,
              "control: an undeclared reference scope gives prompt=0, with a decline record");
        const auto replay = walk_prompt(true, golden, g, kLayers, blocks, 4U, 4U, 6U, true);
        check(replay.prompt == 0U && replay.silent == 0U, "control: a nested golden replay reads the stored experts, recorded");
        const auto tapped = walk_prompt(true, tap, g, kLayers, blocks, 4U, 4U, 6U, true);
        check(tapped.prompt == 0U && tapped.silent == 0U, "control: a calibration tap reads the stored experts, recorded");
        const auto pruned = walk_prompt(true, walk, g, kLayers, blocks, 4U, 4U, 6U, true, true);
        check(pruned.prompt == 0U && pruned.silent == 0U, "control: route prune declines, recorded");
        const auto mixed = walk_prompt(true, walk, g, kLayers, blocks, 4U, 6U, 4U, true);
        check(mixed.prompt == 0U && mixed.silent == 0U, "control: gate and up of two widths decline, recorded");
        const auto off = walk_prompt(false, walk, g, kLayers, blocks, 4U, 4U, 6U, true);
        check(off.prompt == 0U && off.silent == steps, "switch off: every step keeps the stored experts, no record");
    }

    // A layer outside the pack is the one silent case; a bound layer with a missing bank or table is recorded.
    plan::Step step;
    step.geometry = g;
    step.rows = 16384U;
    step.a8_union = true;
    check(!plan::step_decision(true, walk, step).pack && plan::step_decision(true, walk, step).decline == nullptr,
          "a layer outside the pack is silent");
    step.registered = true;
    step.gate_bits = step.up_bits = 4U;
    check(!plan::step_decision(true, walk, step).pack && plan::step_decision(true, walk, step).decline != nullptr,
          "a bound layer without its down bank declines with a record");
    step.down_bits = 6U;
    check(!plan::step_decision(true, walk, step).pack && plan::step_decision(true, walk, step).decline != nullptr,
          "a bound layer without level tables declines with a record");
    step.tables = true;
    check(plan::step_decision(true, walk, step).pack && plan::step_decision(true, walk, step).decline == nullptr,
          "the bound A8 union step of 16384 rows runs from the pack");
    step.rows = 12U;
    check(!plan::step_decision(true, walk, step).pack && plan::step_decision(true, walk, step).decline != nullptr,
          "a step outside the row contract declines with a record");

    // Scratch: the pack pass writes FP32 slot activations. With the binding on the setup reserves that layout whatever
    // the K-quant selection asked for; the compact BF16 activation layout alone is too small for a pack pass.
    check(!plan::reserve_compact_activation(true, true) && !plan::reserve_compact_activation(true, false) &&
              plan::reserve_compact_activation(false, true) && !plan::reserve_compact_activation(false, false),
          "the binding reserves the FP32 slot layout");
    namespace pass = strix::moe_prompt_pass;
    const unsigned pass_rows = pass::kChoices[pass::kDefaultChoice];
    for (const unsigned rows : {16384U, 8192U, 3512U, 2048U}) {
        const unsigned chunk = pass::reserved_rows(rows, pass_rows);
        for (const bool compact_rawdots : {false, true}) {
            const auto need = pass::envelope_layout(chunk, g.hidden, g.intermediate, g.experts, g.top_k, compact_rawdots, false).bytes;
            const auto turbo = pass::envelope_layout(chunk, g.hidden, g.intermediate, g.experts, g.top_k, compact_rawdots, true).bytes;
            const auto reserved = pass::envelope_layout(chunk, g.hidden, g.intermediate, g.experts, g.top_k, compact_rawdots,
                                                        plan::reserve_compact_activation(true, true)).bytes;
            check(need <= reserved, "the reserved scratch holds the pack pass");
            check(turbo <= reserved, "the reserved scratch holds a stored layer's compact pass");
            check(turbo < need, "control: the compact activation reservation is smaller than the pack pass");
        }
    }
}

void stored_release() {
    plan::StoredReaders r;
    check(plan::stored_release_refusal(r) != nullptr, "default: nothing is released");
    r.prompt_binding_off = false;
    check(plan::stored_release_refusal(r) != nullptr, "short prompt steps still read the stored experts");
    r.prompt_rows_outside = false;
    check(plan::stored_release_refusal(r) != nullptr, "reference replays still read the stored experts");
    r.pack_dispatch_suspended = false;
    check(plan::stored_release_refusal(r) != nullptr, "a declined site still reads the stored experts");
    r.layer_declines = false;
    check(plan::stored_release_refusal(r) == nullptr, "no reader left: the stored copies may be released");
}

}  // namespace

int main() {
    std::mt19937 rng(20261213U);
    staging<4>(rng);
    staging<6>(rng);
    parts();
    headroom();
    admission();
    qwen4_q4k_route();
    stored_release();
    if (failures == 0) std::printf("moe_rot_lut_prompt_plan_tests: all passed\n");
    return failures == 0 ? 0 : 1;
}
