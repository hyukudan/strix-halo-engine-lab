// Host checks of strix/moe_q51_prompt_plan.hpp: the admission rules that wire STRIX_PREFILL_MOE_KQUANT_BF16 (packed BF16
// slot image) and STRIX_QPF2K_MOE_H_FP16 (FP16 h) into the qpf2k/moe-mi DA16 schedule that the K-quant prompt envelope
// runs for its Q4_K gate/up + Q5_1 down triplet (Qwen4 32K TURBO: gate_up_q4k / down_q51 tune 82).
//
// 1. route_bf16_refusal admits the production DA16 schedule (tunes 80 / 82 / 88) and refuses every schedule without
//    a BF16 slot writer (each negative control names one field).
// 2. route_bf16_organizations keeps the certificate-only organizations off under the plain writer, unchanged otherwise.
// 3. h16_refusal admits the mi DA16 gate/up at tunes 80 / 82 and refuses each other organization; its h16_fits equals
//    the canonical moe_core/swiglu_h_tiles.hpp rule on a sweep.
// 4. resources_admitted: the 192-VGPR / no-scratch / no-residency-loss rule.
// 5. The DA16 down epilogue under STRIX_DA16_ROUTE_BF16_PAIR (lane model of moe_core/hip_moe_da16_down_body.inc at
//    the Qwen4 tile geometry): the packed words cover every slot column exactly once with aligned dwords and hold the
//    same BF16 bits as one RNE store per dot; the ordered zeroing merge (moe_route_bf16_load_pair) reads the same values.
//    Negative control: a group base that is not the 32-column group start (dot_index instead of dot_index - i) fails.
// 6. Bytes: the BF16 slot image halves the raw-dot traffic of a Qwen4 pass.
#include "strix/moe_q51_prompt_plan.hpp"
#include "strix/moe_route_bf16.hpp"
#include "moe_core/swiglu_h_tiles.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

namespace qp = strix::moe_q4k_a8::q51_prompt;

int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}
std::uint32_t lcg(std::uint32_t& s) {
    s = s * 1664525U + 1013904223U;
    return s;
}
std::uint16_t round_bf16(float x) { return strix::moe_route_bf16_bits(std::bit_cast<std::uint32_t>(x)); }
float widen(std::uint16_t b) { return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16U); }

// The Qwen4 32K TURBO schedule of the receipt: STRIX_INTPREFILL_MOE_TUNE=82, STRIX_QPF2K_MOE_DA16=1, no core2 / SMALL,
// Q5_1 down, H 2048, I 512.
qp::Schedule qwen4() {
    qp::Schedule s;
    s.tune = 82U;
    s.da16 = true;
    s.down_type = 7U;
    s.hidden = 2048U;
    s.intermediate = 512U;
    return s;
}

void route_bf16_rules() {
    expect(qp::route_bf16_refusal(qwen4()) == nullptr, "Qwen4 32K TURBO mi DA16 schedule admits the plain BF16 writer");
    for (const unsigned tune : {80U, 82U, 88U}) {
        auto s = qwen4();
        s.tune = tune;
        expect(qp::route_bf16_refusal(s) == nullptr, "every production DA16 tune admits it");
    }
    {
        auto s = qwen4();
        s.down_type = 8U;
        expect(qp::route_bf16_refusal(s) == nullptr, "the Q8_0 DA16 down has the same writer");
    }
    // Negative controls: one field at a time.
    const auto refused = [](auto mutate, const char* what) {
        auto s = qwen4();
        mutate(s);
        expect(qp::route_bf16_refusal(s) != nullptr, what);
    };
    refused([](qp::Schedule& s) { s.tune = 0U; }, "tune 0 (no FP16 DA16 schedule) is refused");
    refused([](qp::Schedule& s) { s.tune = 81U; }, "tune 81 is refused");
    refused([](qp::Schedule& s) { s.tune = 83U; }, "tune 83 is refused");
    refused([](qp::Schedule& s) { s.da16 = false; }, "DA16 off is refused");
    refused([](qp::Schedule& s) { s.core2 = 1U; }, "core2 is refused");
    refused([](qp::Schedule& s) { s.core2 = 257U; }, "P1 is refused");
    refused([](qp::Schedule& s) { s.small = 16U; }, "SMALL is refused");
    refused([](qp::Schedule& s) { s.route_i8 = true; }, "route I8 is refused");
    refused([](qp::Schedule& s) { s.gsq = true; }, "GSQ experts are refused");
    refused([](qp::Schedule& s) { s.h32 = true; }, "H32 experts are refused");
    refused([](qp::Schedule& s) { s.down_type = 12U; }, "a K-quant down keeps its own writer");
    refused([](qp::Schedule& s) { s.intermediate = 1536U; }, "I above the DA16 image width is refused");
    refused([](qp::Schedule& s) { s.intermediate = 288U; }, "I % 64 != 0 is refused");
    refused([](qp::Schedule& s) { s.intermediate = 256U; }, "fewer than five down K steps is refused");
    refused([](qp::Schedule& s) { s.hidden = 256U; }, "fewer than five gate/up K steps is refused");

    const qp::Organizations all{true, true, true};
    expect(!qp::route_bf16_organizations(true, all).any(), "the plain writer keeps tiers, TILE64 down and LDS epilogue off");
    const auto kept = qp::route_bf16_organizations(false, all);
    expect(kept.tiers && kept.tile64_down && kept.down_lds, "other calls keep their requested organizations");
    const qp::Organizations one{false, true, false};
    const auto kept_one = qp::route_bf16_organizations(false, one);
    expect(!kept_one.tiers && kept_one.tile64_down && !kept_one.down_lds, "organizations pass through field by field");
}

qp::H16Schedule h16_qwen4() {
    qp::H16Schedule s;
    s.requested = true;
    s.tune = 82U;
    s.intermediate = 512U;
    s.tile_outputs = 128U;  // F16Tile<80>::Columns / 2
    return s;
}

void h16_rules() {
    expect(qp::h16_refusal(h16_qwen4()) == nullptr, "Qwen4 mi DA16 gate/up at tune 82 admits FP16 h");
    {
        auto s = h16_qwen4();
        s.tune = 80U;
        expect(qp::h16_refusal(s) == nullptr, "tune 80 admits FP16 h");
    }
    const auto refused = [](auto mutate, const char* what) {
        auto s = h16_qwen4();
        mutate(s);
        expect(qp::h16_refusal(s) != nullptr, what);
    };
    refused([](qp::H16Schedule& s) { s.requested = false; }, "not requested: off (EXACT default unchanged)");
    refused([](qp::H16Schedule& s) { s.baseline = true; }, "baseline turns it off");
    refused([](qp::H16Schedule& s) { s.tune = 88U; }, "tune 88 has no H16 instantiation");
    refused([](qp::H16Schedule& s) { s.tune = 0U; }, "tune 0 is refused");
    refused([](qp::H16Schedule& s) { s.gsq = true; }, "GSQ gate/up is refused");
    refused([](qp::H16Schedule& s) { s.h32 = true; }, "H32 gate/up is refused");
    refused([](qp::H16Schedule& s) { s.tiers = true; }, "the tier organization is refused");
    refused([](qp::H16Schedule& s) { s.tile64_gate = true; }, "TILE64 gate/up is refused");
    refused([](qp::H16Schedule& s) { s.direct_b = true; }, "direct-B gate/up is refused");
    refused([](qp::H16Schedule& s) { s.scale_reuse = true; }, "decoded-scale reuse gate/up is refused");
    refused([](qp::H16Schedule& s) { s.intermediate = 200U; }, "h columns outside the FP16 h layout are refused");
    refused([](qp::H16Schedule& s) { s.tile_outputs = 0U; }, "a zero tile width is refused");
    bool same = true;
    for (unsigned outputs = 0U; outputs <= 2048U; outputs += 8U)
        for (const unsigned tile : {0U, 16U, 64U, 128U, 256U})
            same = same && qp::h16_fits(outputs, tile) == strix::moe_core::swiglu_h::h16_fits(outputs, tile);
    expect(same, "the plan's h16_fits equals moe_core/swiglu_h_tiles.hpp h16_fits");
}

void resource_rule() {
    expect(qp::resources_admitted(150, 0ULL, 2, 2), "down_q51 at vgpr 150, no scratch, 2 -> 2 blocks is admitted");
    expect(qp::resources_admitted(192, 0ULL, 2, 2), "192 VGPRs is the inclusive bound");
    expect(qp::resources_admitted(144, 0ULL, 2, 3), "a residency gain is admitted");
    expect(!qp::resources_admitted(193, 0ULL, 2, 2), "193 VGPRs is refused");
    expect(!qp::resources_admitted(150, 16ULL, 2, 2), "private memory (spills) is refused");
    expect(!qp::resources_admitted(150, 0ULL, 2, 1), "a residency loss is refused");
    expect(!qp::resources_admitted(150, 0ULL, 0, 0), "an unlaunchable incumbent is refused");
    expect(!qp::resources_admitted(0, 0ULL, 2, 2), "a missing attribute query is refused");
}

// One DA16 down tile's epilogue for one (row, slot): waves of T::Groups column groups, each half-wave lane i holding
// the dots of columns 32 cg + i (acc[..][0]) and 32 cg + i + 16 (acc[..][1]). The plain BF16 writer stores one packed
// word per lane at group = dot_index - i; `bad_group` models the wrong base (dot_index).
void epilogue_tile(std::vector<std::uint16_t>& slots, std::vector<unsigned>& writes, unsigned slot, unsigned hidden,
    unsigned tile, unsigned columns, const std::vector<float>& dots, bool bad_group, bool& aligned) {
    const unsigned groups = columns / 32U;
    for (unsigned cg = 0; cg < groups; ++cg) {
        std::uint16_t lo[16], hi[16], send[16];
        for (unsigned i = 0; i < 16U; ++i) {
            const unsigned c = tile * columns + 32U * cg + i;
            lo[i] = round_bf16(dots[c]);
            hi[i] = round_bf16(dots[c + 16U]);
            send[i] = strix::moe_route_bf16_pair_send(i, lo[i], hi[i]);
        }
        for (unsigned i = 0; i < 16U; ++i) {
            const std::uint64_t dot_index = std::uint64_t{slot} * hidden + tile * columns + 32U * cg + i;
            const std::uint64_t group = bad_group ? dot_index : dot_index - i;
            const std::uint64_t at = group + strix::moe_route_bf16_pair_column(i);
            if (at % 2U != 0U || at + 1U >= slots.size()) {
                aligned = false;
                continue;
            }
            const std::uint32_t word = strix::moe_route_bf16_pair_word(i, lo[i], hi[i], send[i ^ 1U]);
            std::memcpy(&slots[at], &word, sizeof(word));  // the device's dword store (little-endian, as gfx11)
            ++writes[at];
            ++writes[at + 1U];
        }
    }
}

bool epilogue_case(unsigned hidden, unsigned top_k, unsigned columns, bool bad_group, std::uint32_t seed) {
    std::vector<float> dots(std::size_t{top_k} * hidden);
    std::uint32_t s = seed;
    for (auto& d : dots) {
        const std::uint32_t r = lcg(s);
        // Mixed magnitudes, both signs, exact zeros and RNE ties at the BF16 boundary.
        if (r % 61U == 0U) d = 0.0F;
        else if (r % 53U == 0U) d = std::bit_cast<float>((lcg(s) & 0xffff0000U) | 0x8000U);
        else d = std::ldexp(static_cast<float>(static_cast<int>(lcg(s) % 2000001U) - 1000000), static_cast<int>(r % 40U) - 40);
        if (!std::isfinite(d)) d = 1.0F;
    }
    std::vector<std::uint16_t> image(std::size_t{top_k} * hidden, static_cast<std::uint16_t>(0x7fc1U));  // poison: a NaN word
    std::vector<unsigned> writes(image.size(), 0U);
    bool aligned = true;
    for (unsigned slot = 0; slot < top_k; ++slot) {
        std::vector<float> row(dots.begin() + static_cast<std::ptrdiff_t>(std::size_t{slot} * hidden),
                               dots.begin() + static_cast<std::ptrdiff_t>(std::size_t{slot + 1U} * hidden));
        for (unsigned tile = 0; tile < hidden / columns; ++tile)
            epilogue_tile(image, writes, slot, hidden, tile, columns, row, bad_group, aligned);
    }
    bool ok = aligned;
    for (std::size_t c = 0; c < image.size() && ok; ++c)
        ok = writes[c] == 1U && image[c] == round_bf16(dots[c]);
    if (!ok) return false;
    // Ordered zeroing merge (kquant_prompt_merge<false, std::uint16_t>): pairs via moe_route_bf16_load_pair semantics
    // (low half = even column), k ascending, FP32 fmaf chain, equals the chain over the widened RNE words.
    std::uint32_t w = seed ^ 0x9e3779b9U;
    std::vector<float> weights(top_k);
    for (auto& x : weights) x = static_cast<float>(lcg(w) % 1000U + 1U) / 1000.0F;
    for (unsigned p = 0; p < hidden / 2U; ++p) {
        float a = 0.0F, b = 0.0F, ra = 0.0F, rb = 0.0F;
        for (unsigned k = 0; k < top_k; ++k) {
            std::uint32_t word = 0U;
            std::memcpy(&word, &image[std::size_t{k} * hidden + 2U * p], sizeof(word));
            a = std::fma(weights[k], widen(strix::moe_route_bf16_pair_half(word, 0U)), a);
            b = std::fma(weights[k], widen(strix::moe_route_bf16_pair_half(word, 1U)), b);
            ra = std::fma(weights[k], widen(round_bf16(dots[std::size_t{k} * hidden + 2U * p])), ra);
            rb = std::fma(weights[k], widen(round_bf16(dots[std::size_t{k} * hidden + 2U * p + 1U])), rb);
        }
        if (std::bit_cast<std::uint32_t>(a) != std::bit_cast<std::uint32_t>(ra) ||
            std::bit_cast<std::uint32_t>(b) != std::bit_cast<std::uint32_t>(rb))
            return false;
    }
    return true;
}

void epilogue_model() {
    // Qwen4: H 2048, top-8; DA16 down tiles of 128 and 256 columns (4 / 8 column groups per tile).
    for (const unsigned columns : {128U, 256U})
        for (std::uint32_t seed = 1U; seed <= 6U; ++seed)
            expect(epilogue_case(2048U, 8U, columns, false, seed * 7919U),
                   "packed BF16 DA16 down epilogue: same RNE bits, each column once, aligned words, same merge sums");
    expect(epilogue_case(2560U, 10U, 128U, false, 17U), "the same at the Qwen MoE canonical H 2560 / top-10");
    expect(!epilogue_case(2048U, 8U, 256U, true, 3U), "negative control: the dot index as the group base fails");
}

void bytes() {
    constexpr std::uint64_t rows = 16384U, hidden = 2048U, top_k = 8U;
    const std::uint64_t fp32 = rows * strix::moe_route_row_bytes(hidden, top_k, false);
    const std::uint64_t bf16 = rows * strix::moe_route_row_bytes(hidden, top_k, true);
    expect(fp32 == 2U * bf16 && fp32 - bf16 == rows * top_k * hidden * 2U,
           "BF16 slots save rows x top_k x hidden x 2 bytes of raw-dot writes (and as many merge reads) per pass");
}

}  // namespace

int main() {
    route_bf16_rules();
    h16_rules();
    resource_rule();
    epilogue_model();
    bytes();
    if (failures != 0) {
        std::fprintf(stderr, "moe_q51_prompt_plan_tests: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("moe_q51_prompt_plan_tests: OK\n");
    return 0;
}
