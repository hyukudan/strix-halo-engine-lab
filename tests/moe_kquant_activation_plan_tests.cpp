#include "strix/decode_numerical_profile.hpp"
#include "strix/moe_kquant_activation_plan.hpp"
#include "strix/moe_q4k_a8_contract.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void expect(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

std::uint32_t next(std::uint32_t& state) {
    state = state * 1664525U + 1013904223U;
    return state;
}

}  // namespace

int main() {
    try {
        namespace act = strix::moe_kquant_activation;
        using act::Form;

        // Forms, lever values and identities are distinct and stable.
        expect(act::lever_value(Form::fp32_da16) == "0" && act::lever_value(Form::bf16_code_scale) == "1" &&
                   act::lever_value(Form::bf16_da16) == "2",
               "lever values");
        expect(act::identity(Form::bf16_code_scale) == "moe-kquant-bf16-activation-v1" &&
                   act::identity(Form::bf16_da16) == "moe-kquant-bf16-activation-da16-v2" &&
                   act::identity(Form::fp32_da16) == "v1",
               "identities");
        expect(strix::moe_q4k_a8::kquant_bf16_activation_form != strix::moe_q4k_a8::kquant_bf16_activation_da16_form &&
                   strix::moe_q4k_a8::kquant_bf16_activation_da16_form != strix::moe_q4k_a8::kquant_bf16_code_form &&
                   strix::moe_q4k_a8::kquant_bf16_activation_da16_form != strix::moe_q4k_a8::kquant_gate_a8_form &&
                   strix::moe_q4k_a8::kquant_bf16_activation_da16_form != 3,
               "the DA16 form has its own envelope form number");

        // The regression and its fix as structure: the code-scale form is not leaner than the incumbent (it issues more
        // WMMA and re-reads h per column tile); the DA16 form is, in every term.
        const auto base = act::cost(Form::fp32_da16), v1 = act::cost(Form::bf16_code_scale), v2 = act::cost(Form::bf16_da16);
        expect(act::leaner(v2, base) && !act::leaner(v1, base) && !act::leaner(base, v2) && !act::leaner(base, base),
               "leaner ordering");
        expect(v1.down_wmma_k64 * 2U == base.down_wmma_k64 * 3U && v2.down_wmma_k64 == base.down_wmma_k64 &&
                   v2.down_decode_class == base.down_decode_class && v2.down_gather_bytes == 0U,
               "the DA16 form keeps the incumbent down");
        expect(v2.store_bytes * 2U == base.store_bytes && v2.image_read_bytes * 2U == base.image_read_bytes &&
                   v2.image_loads * 2U == base.image_loads,
               "the DA16 form halves the h bytes and the converter loads");
        // Qwen4 routed experts: top_k 8, intermediate 512, hidden 2048 (32 down column tiles of 64).
        expect(act::h_bytes_per_row(Form::fp32_da16, 8U, 512U, 32U) == 32768U &&
                   act::h_bytes_per_row(Form::bf16_da16, 8U, 512U, 32U) == 16384U &&
                   act::h_bytes_per_row(Form::bf16_code_scale, 8U, 512U, 32U) == 8192U + 8192U * 32U,
               "h bytes per prompt row and layer");
        expect(act::h_bytes_per_row(Form::bf16_code_scale, 8U, 512U, 32U) > act::h_bytes_per_row(Form::fp32_da16, 8U, 512U, 32U),
               "the code-scale down's gathers outweigh its packed store");

        // DA16 admission mirrors the envelope's schedule decision.
        const act::Da16Facts fit{16384U, 8U, 512U, true, 512U, std::size_t{16384U} * 8U * 512U * 2U};
        expect(act::da16_fits(fit), "a reserved pass fits");
        auto f = fit; f.enabled = false; expect(!act::da16_fits(f), "DA16 lever off");
        f = fit; f.image_width = 448U; expect(!act::da16_fits(f), "image reserved for a narrower width");
        f = fit; f.image_bytes -= 1U; expect(!act::da16_fits(f), "image one byte short");
        f = fit; f.rows += 8U; expect(!act::da16_fits(f), "pass larger than the reservation");
        f = fit; f.intermediate = 480U; f.image_width = 512U; expect(!act::da16_fits(f), "K steps of 64 columns only");
        f = fit; f.rows = 0U; expect(!act::da16_fits(f), "empty pass");
        f = fit; f.rows = 0xffffffffU; f.top_k = 0xffffffffU; f.image_bytes = ~std::size_t{0};
        expect(!act::da16_fits(f), "no wrap in the image size");

        // Profile components: the DA16 bit rides the activation bit and carries its own identity.
        {
            using namespace strix;
            constexpr auto k = kFastPrefillMoeKQuant, a = kFastPrefillMoeKQuantBf16Activation,
                           d = kFastPrefillMoeKQuantBf16ActivationDa16;
            expect(a != d && (d & (d - 1U)) == 0U && (kFastPrefillCapabilityMoe & d) == d, "component bit");
            expect(moe_kquant_prefill_components_admitted(k | a) && moe_kquant_prefill_components_admitted(k | a | d) &&
                       !moe_kquant_prefill_components_admitted(k | d) && !moe_kquant_prefill_components_admitted(a | d) &&
                       !moe_kquant_prefill_components_admitted(k | a | d | kFastPrefillMoeBf16Code),
                   "component admission");
        }

        // Numerics: the slot peak is the BF16 of the FP32 peak, and the image half is exact for every value within
        // 2^-27 of the peak (so the image is BF16(h) * 2^s and the only rounding against the incumbent is BF16(h)).
        std::uint32_t seed = 0x13579bdfU;
        for (unsigned trial = 0; trial < 2000U; ++trial) {
            std::vector<float> h(64U);
            const int magnitude = static_cast<int>(next(seed) % 40U) - 20;
            float peak32 = 0.0F;
            for (auto& v : h) {
                const float unit = static_cast<float>(static_cast<std::int32_t>(next(seed))) * (1.0F / 2147483648.0F);
                const int spread = -static_cast<int>(next(seed) % 20U);
                v = std::ldexp(unit, magnitude + spread);
                peak32 = std::fmax(peak32, std::fabs(v));
            }
            const float peak = act::slot_peak(h);
            expect(peak == std::fabs(strix::numeric::bf16_bits::round_bf16(peak32)), "slot peak is the rounded peak");
            const int s = act::scale_exponent(peak);
            if (peak > 0.0F) {
                const float scaled = std::ldexp(peak, s);
                expect(scaled >= 8192.0F && scaled < 16384.0F, "peak scaled into [2^13, 2^14)");
            }
            for (const float v : h) {
                const auto word = act::stored(v);
                const float stored = strix::numeric::bf16_bits::bf16_to_float(word);
                const float back = strix::numeric::f16_bits::f16_bits_to_f32(act::image_half(word, s));
                const float want = std::ldexp(stored, s);
                expect(std::isfinite(back) && std::fabs(back) < 32768.0F, "image half is finite");
                if (std::fabs(want) >= std::ldexp(1.0F, -14)) expect(back == want, "image half is BF16(h) * 2^s exactly");
                else expect(std::fabs(back - want) <= std::ldexp(1.0F, -25), "below FP16 normal range: one subnormal step");
            }
        }
        expect(act::scale_exponent(0.0F) == 0 && act::scale_exponent(INFINITY) == 0 && act::scale_exponent(NAN) == 0 &&
                   act::scale_exponent(1.0F) == 13 && act::scale_exponent(1e-38F) == 120 && act::scale_exponent(1e38F) == -113,
               "scale exponent bounds");
        // Rounding is monotonic: BF16(a) <= BF16(b) for 0 <= a <= b.
        for (unsigned i = 0; i < 100000U; ++i) {
            const std::uint32_t bits = next(seed) & 0x7f7fffffU;
            const float a = __builtin_bit_cast(float, bits), b = __builtin_bit_cast(float, bits + 1U);
            if (!std::isfinite(b)) continue;
            expect(strix::numeric::bf16_bits::round_bf16(a) <= strix::numeric::bf16_bits::round_bf16(b), "monotonic BF16 rounding");
        }
        std::puts("moe kquant activation plan tests: ok");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "moe kquant activation plan tests: FAILED: %s\n", e.what());
        return 1;
    }
}
