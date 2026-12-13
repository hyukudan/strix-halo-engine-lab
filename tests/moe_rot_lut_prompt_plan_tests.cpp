// Host tests: strix/moe_rot_lut_prompt_plan.hpp, the plan of routed-expert prompt rows on a bound rot-lut pack.
//  - staging: the 64 FP16 operands a weight column stages per K64 step (stage_step, the statement the device decoder
//    moe_core/grouped_rot_lut_f16.hpp follows) are the format's (tier, code) FP16 table entries in ascending K, for
//    every step of multi-tile rows of both widths; the 128-row tile's two parts of a step cover the same groups;
//  - scale: the worst rotated value (16 x the row peak) stays inside FP16 with kRotationHeadroom and overflows with
//    one bit less (negative control);
//  - admission, tile choice and launch grids; the stored-release rule names every remaining reader.
#include "strix/moe_rot_lut_prompt_plan.hpp"

#include "core/iu4r.hpp"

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
    stored_release();
    if (failures == 0) std::printf("moe_rot_lut_prompt_plan_tests: all passed\n");
    return failures == 0 ? 0 : 1;
}
