#pragma once

// SwiGLU activation storage of the routed-expert prompt rows on the K-quant FP16 WMMA envelope (host-pure plan; the
// kernels are traits of the shared envelope bodies in src/moe_core).
//
// h = silu(gate) * up of every (row, slot) is written by the gate/up tiles and read by the down. Three forms:
//
//   fp32_da16        incumbent. h is stored FP32 per prompt row; the last gate/up tile of a CSR batch converts the batch
//                    once into a CSR-ordered FP16 image scaled by the slot's max |h| (DA16); the FP16 product down stages
//                    its A operand from that image.
//   bf16_code_scale  STRIX_PREFILL_MOE_KQUANT_BF16_ACTIVATION=1 (moe-kquant-bf16-activation-v1). h is stored packed
//                    BF16 and the down runs the BF16 code-scale body on it. That body gathers its A operand from the
//                    prompt rows in every column tile (no image), issues the affine-bias WMMAs of the code-scale form
//                    in every K step and decodes the weight codes with more scalar work per step. The h bytes it saves
//                    are a small part of the step (2 B of 4 B per value written once), so it is slower than the
//                    incumbent.
//   bf16_da16        STRIX_PREFILL_MOE_KQUANT_BF16_ACTIVATION=2 (moe-kquant-bf16-activation-da16-v2). h is stored
//                    packed BF16 as above; the last gate/up tile converts it into the same DA16 image (one 16-byte load
//                    per image word instead of two) and the down is the incumbent's kernel, unchanged. Against the
//                    incumbent every term below is equal or smaller; the gate/up kernel keeps its WMMA, LDS, register
//                    and barrier counts and gains only the BF16 rounding of its epilogue (scalar work per stored value,
//                    outside the K loop).
//
// Numerics of bf16_da16: one BF16 rounding of h (round to nearest even, bf16_bits::rne). The slot maximum is the
// maximum of the rounded values (rounding is monotonic, so it is the rounded maximum), and the image half is
// FP16(BF16(h) * 2^s). A BF16 value has 8 significant bits and FP16 keeps 11, so that conversion is exact for every
// value within 2^-27 of the slot peak: the image holds BF16(h) * 2^s itself, and the form differs from the incumbent
// by that one BF16 rounding (a bit-changing lever with its own identity, never an EXACT schedule).
//
// The WMMA and load counts below are counted in the generated gfx1151 code of the three forms (per wave and K step of
// 64 input columns); bytes are per h value. They are structural counts, not timings: device receipts decide a default.

#include "strix/numeric/bf16_bits.hpp"
#include "strix/numeric/f16_bits.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace strix::moe_kquant_activation {

enum class Form : unsigned { fp32_da16, bf16_code_scale, bf16_da16 };

inline constexpr std::string_view kEnvironment = "STRIX_PREFILL_MOE_KQUANT_BF16_ACTIVATION";

// The lever spelling of a form ("0" = incumbent) and its numerical identity.
[[nodiscard]] constexpr std::string_view lever_value(Form f) noexcept {
    return f == Form::bf16_code_scale ? "1" : f == Form::bf16_da16 ? "2" : "0";
}
[[nodiscard]] constexpr std::string_view identity(Form f) noexcept {
    return f == Form::bf16_code_scale ? "moe-kquant-bf16-activation-v1"
           : f == Form::bf16_da16     ? "moe-kquant-bf16-activation-da16-v2"
                                      : "v1";
}

struct Cost {
    unsigned store_bytes = 0;        // gate/up epilogue: bytes written per h value
    unsigned image_read_bytes = 0;   // DA16 converter: bytes read per h value (0: no image)
    unsigned image_loads = 0;        // DA16 converter: 16-byte loads per image word of 8 values
    unsigned down_gather_bytes = 0;  // down: bytes of prompt-row h read per value and column tile (0: staged from the image)
    unsigned down_wmma_k64 = 0;      // down: WMMA issued per wave and 64-column K step
    unsigned down_decode_class = 0;  // down: weight decode form (0 = FP16 product, 1 = BF16 code-scale with affine fold)
};

[[nodiscard]] constexpr Cost cost(Form f) noexcept {
    switch (f) {
    case Form::fp32_da16: return {4U, 4U, 2U, 0U, 32U, 0U};
    case Form::bf16_code_scale: return {2U, 0U, 0U, 2U, 48U, 1U};
    case Form::bf16_da16: return {2U, 2U, 1U, 0U, 32U, 0U};
    }
    return {};
}

// `a` is no larger than `b` in every term and smaller in at least one.
[[nodiscard]] constexpr bool leaner(const Cost& a, const Cost& b) noexcept {
    const bool no_larger = a.store_bytes <= b.store_bytes && a.image_read_bytes <= b.image_read_bytes &&
        a.image_loads <= b.image_loads && a.down_gather_bytes <= b.down_gather_bytes &&
        a.down_wmma_k64 <= b.down_wmma_k64 && a.down_decode_class <= b.down_decode_class;
    const bool smaller = a.store_bytes < b.store_bytes || a.image_read_bytes < b.image_read_bytes ||
        a.image_loads < b.image_loads || a.down_gather_bytes < b.down_gather_bytes ||
        a.down_wmma_k64 < b.down_wmma_k64 || a.down_decode_class < b.down_decode_class;
    return no_larger && smaller;
}
static_assert(leaner(cost(Form::bf16_da16), cost(Form::fp32_da16)), "the DA16 form must not add work to the incumbent");
static_assert(!leaner(cost(Form::bf16_code_scale), cost(Form::fp32_da16)), "the code-scale form trades bytes for issue");

// Bytes of h a prompt row moves per layer outside the image (written by gate/up, read back by the converter or, for
// the code-scale form, by each of the down's `down_column_tiles` column tiles).
[[nodiscard]] constexpr std::uint64_t h_bytes_per_row(Form f, unsigned top_k, unsigned intermediate,
                                                      unsigned down_column_tiles) noexcept {
    const Cost c = cost(f);
    const std::uint64_t values = std::uint64_t{top_k} * intermediate;
    return values * (c.store_bytes + c.image_read_bytes + std::uint64_t{c.down_gather_bytes} * down_column_tiles);
}

// The DA16 schedule of one pass (enqueue_prefill_kquant): the lever, an image reserved for the width, the pass's
// rows x top_k x intermediate halves inside it and 64-column down K steps. bf16_da16 has no plain down, so a call is
// admitted to it only when every pass fits; otherwise the call runs fp32_da16's envelope.
struct Da16Facts {
    unsigned rows = 0, top_k = 0, intermediate = 0;
    bool enabled = false;          // STRIX_QPF2K_MOE_DA16 (default on)
    unsigned image_width = 0;      // reserved image width
    std::size_t image_bytes = 0;   // reserved image bytes
};
[[nodiscard]] constexpr bool da16_fits(const Da16Facts& f) noexcept {
    if (!f.enabled || f.rows == 0U || f.top_k == 0U || f.intermediate == 0U || f.intermediate % 64U != 0U) return false;
    // rows x top_k x intermediate halves of 2 bytes, without wrapping.
    const std::uint64_t slots = std::uint64_t{f.rows} * f.top_k;
    return f.image_width >= f.intermediate && slots <= std::uint64_t{f.image_bytes} / 2U / f.intermediate;
}

// Reference arithmetic of bf16_da16 (what the device traits compute; host tests check its properties).
// Exponent s with peak * 2^s in [2^13, 2^14), 0 for a zero or non-finite peak, clamped to +-120.
[[nodiscard]] inline int scale_exponent(float peak) noexcept {
    if (!(peak > 0.0F) || !std::isfinite(peak)) return 0;
    int e = 0;
    (void)std::frexp(peak, &e);
    const int s = 14 - e;
    return s > 120 ? 120 : s < -120 ? -120 : s;
}
// The slot maximum gate/up publishes: max |BF16(h)|.
[[nodiscard]] inline float slot_peak(std::span<const float> h) noexcept {
    float m = 0.0F;
    for (const float v : h) m = std::fmax(m, std::fabs(numeric::bf16_bits::round_bf16(v)));
    return m;
}
// The stored BF16 word and its image half.
[[nodiscard]] inline std::uint16_t stored(float h) noexcept { return numeric::bf16_bits::float_to_bf16(h); }
[[nodiscard]] inline std::uint16_t image_half(std::uint16_t bf16, int exponent) noexcept {
    return numeric::f16_bits::f32_to_f16_bits(std::ldexp(numeric::bf16_bits::bf16_to_float(bf16), exponent));
}

}  // namespace strix::moe_kquant_activation
