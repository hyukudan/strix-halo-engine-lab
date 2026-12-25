#pragma once

#include "strix/known_prefill_limits.hpp"
#include "strix/moe/activation_policy.hpp"
#include "strix/moe/slot_capacity.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <string_view>
#include <vector>
#include "strix/levers.hpp"

namespace strix::moe_q4k_a8 {
inline constexpr std::uint32_t max_hidden = 2560, max_rows = 640, max_experts = 512, max_top_k = moe::kMaxA8WindowTopK;
// max_rows / max_top_k bound the packed multi-row forms (LDS staging and assignment tables).
// The C1 forms (project, down_activation_quantize, down_rawdots*) take their grid from the shape and
// size LDS by max_hidden (gate/up) or c1_max_rows (K-quant down), so their envelope is the geometry presets below.
struct Geometry { std::uint32_t hidden, intermediate, experts, top_k; };
inline constexpr Geometry qwen_geometry{2560, 640, 512, 10};  // Qwen MoE canonical H/I/E/K
inline constexpr std::uint32_t c1_max_rows = 1536, c1_max_top_k = moe::kMaxExpandedTopK;
static_assert(qwen_geometry.intermediate <= max_rows && qwen_geometry.top_k <= max_top_k);
// A geometry fits the C1 envelope when this holds (a model package static-asserts its own geometry with it).
[[nodiscard]] constexpr bool fits_c1(const Geometry& g) {
    return g.hidden <= max_hidden && g.intermediate <= c1_max_rows && g.top_k <= c1_max_top_k && g.experts <= max_experts;
}
// FP16 WMMA K-quant prefill envelope (known_rows::enqueue_prefill form 3 with a K-quant down): its contract traits. Weights:
// gate/up Q4_K or Q5_K (one type), down Q4_K / Q5_K / Q6_K, per layer. Geometry: the C1 envelope with whole superblocks
// (H % 256, I % 256). The envelope and every route that selects it admit through these two predicates.
[[nodiscard]] constexpr bool kquant_f16_weights_supported(unsigned gate, unsigned up, unsigned down) noexcept {
    return (gate == 12U || gate == 13U) && up == gate && (down == 12U || down == 13U || down == 14U);
}
// For callers consuming raw slots with an overwriting combine. Only the plain
// K-quant FP16 envelope can omit its accumulator clear under this contract.
[[nodiscard]] constexpr unsigned raw_slot_clear_words(unsigned hidden, unsigned gate, unsigned up, unsigned down,
                                                      int form, bool w4a4) noexcept {
    return form == 3 && !w4a4 && kquant_f16_weights_supported(gate, up, down) ? 0U : hidden;
}

struct PrefillFault {
    std::size_t row;
    std::uint32_t mask;
};
// A dense status view has one full word per row, in prompt order.
[[nodiscard]] constexpr PrefillFault first_prefill_fault(std::span<const std::uint32_t> status) noexcept {
    for (std::size_t r = 0; r < status.size(); ++r)
        if (status[r] != 0U) return {r, status[r]};
    return {status.size(), 0U};
}

[[nodiscard]] constexpr bool kquant_f16_geometry_supported(const Geometry& g) noexcept {
    return fits_c1(g) && g.hidden > 0U && g.hidden % 256U == 0U && g.intermediate > 0U && g.intermediate % 256U == 0U &&
           g.experts > 0U && g.top_k > 0U && g.top_k <= g.experts;
}
// The prompt envelope (known_rows::enqueue_kquant_prompt) also takes Q4_K gate/up with a Q5_1 down: enqueue_prefill form 3
// runs that triplet on the f16x Q5_1 down body (the C1 FP16 WMMA prefill form, PrefillKernelForm::f16_wmma), whose own
// geometry gate is the multi-row envelope (H <= max_hidden, H % 256, I <= max_rows, I % 128, K <= max_top_k). That body
// has no BF16 code operand, W4A4 gate/up-only image or SwiGLU clamp; the caller declines those for this triplet. Its
// BF16 slot image is the DA16 down's plain writer where the call's schedule admits it (strix/moe_q51_prompt_plan.hpp).
[[nodiscard]] constexpr bool prompt_q51_down_weights(unsigned gate, unsigned up, unsigned down) noexcept {
    return gate == 12U && up == 12U && down == 7U;
}
[[nodiscard]] constexpr bool prompt_q51_down_geometry(const Geometry& g) noexcept {
    return g.hidden > 0U && g.hidden <= max_hidden && g.hidden % 256U == 0U && g.intermediate > 0U &&
           g.intermediate <= max_rows && g.intermediate % 128U == 0U && g.experts > 0U && g.experts <= max_experts &&
           g.top_k > 0U && g.top_k <= max_top_k && g.top_k <= g.experts;
}
// Weights and geometry the prompt envelope admits: the K-quant set, or the Q5_1 down triplet in its own geometry.
[[nodiscard]] constexpr bool prompt_envelope_supported(unsigned gate, unsigned up, unsigned down, const Geometry& g) noexcept {
    return kquant_f16_weights_supported(gate, up, down) ? kquant_f16_geometry_supported(g) :
           prompt_q51_down_weights(gate, up, down) && prompt_q51_down_geometry(g);
}
static_assert(prompt_envelope_supported(12U, 12U, 7U, {2048U, 512U, 256U, 8U}) &&
                  prompt_envelope_supported(12U, 12U, 14U, {2048U, 512U, 256U, 8U}) &&
                  !prompt_envelope_supported(13U, 13U, 7U, {2048U, 512U, 256U, 8U}) &&
                  !prompt_envelope_supported(12U, 12U, 7U, {2048U, 1024U, 256U, 8U}) &&
                  !prompt_envelope_supported(12U, 12U, 7U, {2048U, 512U, 256U, 12U}),
              "Q5_1 down joins the prompt envelope only with Q4_K gate/up inside the multi-row geometry");
inline constexpr int kquant_gate_a8_form = 67;
inline constexpr int kquant_bf16_code_form = 68;
inline constexpr int kquant_bf16_activation_form = 69;
// Packed BF16 SwiGLU rows with the DA16 FP16 product down (strix/moe_kquant_activation_plan.hpp).
inline constexpr int kquant_bf16_activation_da16_form = 70;
// Grouped-prefill A8 form for native 68B/group symmetric INT4 g128 experts.
inline constexpr int int4_g128_a8_prefill_form = 71;
inline constexpr std::string_view kquant_gate_a8_identity = "moe-q4k-a8g32-iu8-kquant-prefill-v1";
inline constexpr std::string_view int4_g128_prefill_a8_identity = "moe-int4-g128-a8g32-iu8-prefill-v1";
[[nodiscard]] constexpr bool kquant_down_uses_a8(unsigned down) noexcept { return down == 12U; }
[[nodiscard]] constexpr bool kquant_gate_a8_supported(unsigned hidden, unsigned intermediate, unsigned experts,
                                                      unsigned top_k, unsigned rows, unsigned gate, unsigned up,
                                                      unsigned down) noexcept {
    return gate == 12U && up == 12U && (down == 12U || down == 14U) &&
           hidden > 0U && hidden <= max_hidden && hidden % 256U == 0U &&
           intermediate > 0U && intermediate <= c1_max_rows && intermediate % 256U == 0U &&
           experts > 0U && experts <= max_experts && top_k > 0U && top_k <= c1_max_top_k && top_k <= experts &&
           rows >= 16U && rows <= known_prefill_max_rows && rows % 8U == 0U;
}
[[nodiscard]] constexpr bool int4_g128_prefill_supported(unsigned hidden, unsigned intermediate, unsigned experts,
                                                         unsigned top_k, unsigned rows) noexcept {
    return hidden > 0U && hidden <= max_hidden && hidden % 128U == 0U &&
           intermediate > 0U && intermediate <= c1_max_rows && intermediate % 128U == 0U &&
           experts > 0U && experts <= max_experts && top_k > 0U && top_k <= c1_max_top_k && top_k <= experts &&
           rows >= 16U && rows <= known_prefill_max_rows && rows % 8U == 0U;
}

// Integer WMMA windows use whole gate/up and down tiles and the same A8
// groups and accumulators as the independent-row window. The existing
// statically unrolled down chains support widths 512 and 640.
inline constexpr unsigned wmma_window_hidden_tile = 256U;
inline constexpr unsigned wmma_window_intermediate_tile = 128U;
inline constexpr unsigned wmma_window_min_rows = 16U;
[[nodiscard]] constexpr bool wmma_window_shape(unsigned hidden, unsigned intermediate, unsigned active) noexcept {
    return active >= wmma_window_min_rows && hidden > 0U && hidden <= max_hidden &&
        hidden % wmma_window_hidden_tile == 0U &&
        (intermediate == 512U || intermediate == max_rows);
}
[[nodiscard]] constexpr bool wmma_window_supported(unsigned hidden, unsigned intermediate, unsigned active,
                                                   unsigned gate, unsigned up, unsigned down) noexcept {
    return wmma_window_shape(hidden, intermediate, active) && up == gate &&
        ((down == 0U && gate == 12U) || ((down == 7U || down == 8U) && (gate == 12U || gate == 13U)));
}
[[nodiscard]] inline bool wmma_window_enabled() {
    static const bool enabled = envcfg::flag("STRIX_MOE_WINDOW_WMMA", false);
    return enabled;
}

inline constexpr std::string_view numerical_identity =
    "strix-moe-q4k-a8g32-probe-v2:f32-div-rne:g32-sym127-zero1-finite-noflush:"
    "dot-s8xu8-i32:combine-separate-f32:pair-ascending-sb-tree4:writer-c0:wave32:proj-nonfinite=propagate-unqualified";
inline constexpr std::string_view q5k_numerical_identity =
    "strix-moe-q5k-a8g32-probe-v1:f32-div-rne:g32-sym127-zero1-finite-noflush:"
    "dot-s8xu5qh-i32:combine-separate-f32:pair-ascending-sb-tree4:writer-c0:wave32:proj-nonfinite=propagate-unqualified";
// GSQ-RCO Q2_0 (ggml type 42: 64 weights, fp16 d, value (q - 1) * d). Lane c of 8 owns the A8 groups
// g = c (mod 8) of a row and adds delta_g * (d * float(I_g - S_g)) in ascending g, I_g = sum q * code
// (s8 x u2 dot4), S_g the group code sum; then the xor 1/2/4 tree. Opt-in (STRIX_GSQ_Q20_A8=1).
inline constexpr std::string_view q20_numerical_identity =
    "strix-moe-q20-a8g32-probe-v1:f32-div-rne:g32-sym127-zero1-finite-noflush:"
    "dot-s8xu2-i32:delta*(d*(I-S)):lanes8-groups-mod8-ascending:tree-xor1-xor2-xor4:writer-c0:wave32:proj-nonfinite=propagate-unqualified";
[[nodiscard]] inline bool q20_a8_enabled() {  // STRIX_GSQ_Q20_A8=1
    const char* value = ::strix::levers::raw("STRIX_GSQ_Q20_A8");
    return value != nullptr && value[0] == '1' && value[1] == 0;
}
// GSQ-RCO routed experts in the fast prefill profile (fast-prefill-f16wmma-v1, "moe" component): every GSQ gate/up type
// (Q2_0, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS) with a GSQ down type (Q2_0, IQ4_NL) runs the GSQ FP16 WMMA kernels unless
// STRIX_GSQ_PREFILL_F16=0, which keeps the A8 forms (iu8 WMMA == dot4 bytes for Q2_0, dot4 for the IQ types). The choice
// changes the prefill bytes, so it is part of the prefill arithmetic identity (gsq_fast_prefill_moe_name / _identity).
[[nodiscard]] inline bool gsq_prefill_f16_enabled() {
    const char* value = ::strix::levers::raw("STRIX_GSQ_PREFILL_F16");
    return value == nullptr || value[0] != '0';
}
[[nodiscard]] inline std::string_view gsq_fast_prefill_moe_name() {
    return gsq_prefill_f16_enabled() ? "gsq-moe-prefill:f16wmma-v2:gate=q2_0,iq2_s,iq3_xxs,iq3_s,iq4_xs;down=q2_0,iq4_nl"
                                     : "gsq-moe-prefill:a8";
}
[[nodiscard]] inline std::uint64_t gsq_fast_prefill_moe_identity() {
    std::uint64_t hash = 0xcbf29ce484222325ULL;
    for (const char c : gsq_fast_prefill_moe_name()) { hash ^= static_cast<unsigned char>(c); hash *= 0x100000001b3ULL; }
    return hash;
}
// GSQ IQ gate/up (IQ2_S 22, IQ3_XXS 18, IQ3_S 21, IQ4_XS 23; gsq_a8_groups.hpp): Q2_0 lanes and tree,
// group value delta * (s * float(I)) with signed int8 grid weights (IQ2_S: two 16-weight halves).
inline constexpr std::string_view iq2s_numerical_identity =
    "strix-moe-iq2s-a8g32-v1:f32-div-rne:g32-sym127-zero1-finite-noflush:dot-s8xs8-i32:"
    "delta*((s0*I0)+(s1*I1)):s=(d*(0.5+n))*0.25:lanes8-groups-mod8-ascending:tree-xor1-xor2-xor4:writer-c0:wave32";
inline constexpr std::string_view iq3xxs_numerical_identity =
    "strix-moe-iq3xxs-a8g32-v1:f32-div-rne:g32-sym127-zero1-finite-noflush:dot-s8xs8-i32:"
    "delta*(s*I):s=(d*(0.5+n))*0.5:lanes8-groups-mod8-ascending:tree-xor1-xor2-xor4:writer-c0:wave32";
inline constexpr std::string_view iq3s_numerical_identity =
    "strix-moe-iq3s-a8g32-v1:f32-div-rne:g32-sym127-zero1-finite-noflush:dot-s8xs8-i32:"
    "delta*(s*I):s=d*(1+2n):lanes8-groups-mod8-ascending:tree-xor1-xor2-xor4:writer-c0:wave32";
inline constexpr std::string_view iq4xs_numerical_identity =
    "strix-moe-iq4xs-a8g32-v1:f32-div-rne:g32-sym127-zero1-finite-noflush:dot-s8xs8-i32:"
    "delta*(s*I):s=d*(ls-32):lanes8-groups-mod8-ascending:tree-xor1-xor2-xor4:writer-c0:wave32";
// Native 68B/group symmetric INT4 g128 (4B FP32 scale + 16 x uint32 offset-8 nibbles):
// 8 lanes per row (half = c >> 2 owns 128-groups G = 2k + half; sub = c & 3 owns g32 sub-group 4G + sub).
// Per 128-group: scale * ((t0 + t1) + (t2 + t3)) where t_s = delta_{4G+s} * float(dot(nibble, a) - 8 * sum_a);
// halves accumulate ascending and combine with xor4 at writer lane c == 0.
inline constexpr std::string_view int4_g128_numerical_identity =
    "strix-moe-int4-g128-a8g32-probe-v1:f32-div-rne:g32-sym127-zero1-finite-noflush:"
    "dot-s8xu4-i32:scale*sum4(delta*(I-8*S)):lanes8-g128-mod2-sub4-ascending:tree-xor4:writer-c0:wave32:"
    "proj-nonfinite=propagate-unqualified";

// Format-agnostic weight operand selector for the shared A8 expert kernels.
// Native non-GGML formats such as int4_g128 have no GGML type number and are selected via this enum.
enum class WeightOperand : std::uint8_t {
    from_ggml_type = 0,  // resolve from legacy ggml type field (gate_type / up_type / weight_type)
    q4_k,
    q5_k,
    q6_k,
    q5_1,
    q8_0,
    q2_0,
    iq2_s,
    iq3_xxs,
    iq3_s,
    iq4_xs,
    iq4_nl,
    int4_g128,
    unknown,
};

[[nodiscard]] constexpr WeightOperand operand_from_ggml_type(std::uint32_t ggml_type) noexcept {
    switch (ggml_type) {
    case 12U: return WeightOperand::q4_k;
    case 13U: return WeightOperand::q5_k;
    case 14U: return WeightOperand::q6_k;
    case 7U: return WeightOperand::q5_1;
    case 8U: return WeightOperand::q8_0;
    case 42U: return WeightOperand::q2_0;
    case 22U: return WeightOperand::iq2_s;
    case 18U: return WeightOperand::iq3_xxs;
    case 21U: return WeightOperand::iq3_s;
    case 23U: return WeightOperand::iq4_xs;
    case 20U: return WeightOperand::iq4_nl;
    default: return WeightOperand::unknown;
    }
}

[[nodiscard]] constexpr std::uint32_t ggml_type_of(WeightOperand op) noexcept {
    switch (op) {
    case WeightOperand::q4_k: return 12U;
    case WeightOperand::q5_k: return 13U;
    case WeightOperand::q6_k: return 14U;
    case WeightOperand::q5_1: return 7U;
    case WeightOperand::q8_0: return 8U;
    case WeightOperand::q2_0: return 42U;
    case WeightOperand::iq2_s: return 22U;
    case WeightOperand::iq3_xxs: return 18U;
    case WeightOperand::iq3_s: return 21U;
    case WeightOperand::iq4_xs: return 23U;
    case WeightOperand::iq4_nl: return 20U;
    default: return 0U;
    }
}

[[nodiscard]] std::string_view numerical_identity_for_gate(WeightOperand op);
[[nodiscard]] std::string_view numerical_identity_for_gate_type(std::uint32_t gate_type);
[[nodiscard]] std::uint64_t gate_row_bytes(WeightOperand op, std::uint32_t hidden);
struct QuantizedRow {
    std::vector<std::int8_t> codes;
    std::vector<float> deltas;
    std::vector<std::int32_t> sums;
};
struct Factors { std::uint32_t scale; std::uint32_t minimum; };
struct IntegerGroup { std::int32_t raw; std::int32_t sum; std::int32_t scaled; std::int32_t minimum; };
void require_f32_environment();
[[nodiscard]] QuantizedRow quantize_f32(std::span<const float> values);
[[nodiscard]] QuantizedRow quantize_bf16(std::span<const std::uint16_t> values);
[[nodiscard]] Factors decode_factors(std::span<const std::byte> packed12, std::uint32_t group);
[[nodiscard]] float half_bits_to_float(std::uint16_t bits);
[[nodiscard]] IntegerGroup integer_group(std::span<const std::uint8_t> q,
    std::span<const std::int8_t> a, Factors factors);
// Quantized reference with the versioned FP32 order, not legacy exact arithmetic.
// Qualified scope requires finite headers AND every combine intermediate finite.
[[nodiscard]] float evaluate_row(std::span<const std::byte> q4k, const QuantizedRow& row);

// Separate unsigned-five-bit contract; the Q4K oracle/admission remains closed.
[[nodiscard]] std::array<std::uint8_t,32> decode_q5k_codes(std::span<const std::byte> block,
    std::uint32_t group);
[[nodiscard]] IntegerGroup integer_group_q5k(std::span<const std::uint8_t> q,
    std::span<const std::int8_t> a, Factors factors);
[[nodiscard]] float evaluate_q5k_row(std::span<const std::byte> q5k, const QuantizedRow& row);
[[nodiscard]] float evaluate_q20_row(std::span<const std::byte> q20, const QuantizedRow& row);
[[nodiscard]] float evaluate_int4_g128_row(std::span<const std::byte> weights, const QuantizedRow& row);
// GSQ gate/up row oracle for type 42 (= evaluate_q20_row) or an IQ type: 8 lanes, groups mod 8, xor tree.
[[nodiscard]] float evaluate_gsq_row(std::uint32_t type, std::span<const std::byte> weights, const QuantizedRow& row);
// Signed int8 weights and scales of 32-weight group `group` of a GSQ IQ row (host; gsq_a8_groups.hpp).
struct GsqGroup { std::array<std::int8_t,32> v; float s0, s1; };
[[nodiscard]] GsqGroup gsq_iq_group(std::uint32_t type, std::span<const std::byte> row, std::uint32_t group);

enum class InputKind { bf16, fp32 };
struct Shape { std::uint32_t hidden = 256, rows = 32, experts = 1, top_k = 1, logical_rows = 1; };
struct Request {
    bool enabled = false;
    std::string_view approved_numerical_identity;
    InputKind input = InputKind::bf16;
    Shape shape;
    std::uint32_t gate_type = 12, up_type = 12;
    bool fused_gate_up = false;
    // SwiGLU clamp of the routed experts (strix::moe::swiglu_clamp; +inf = none = every incumbent identity). Finite: only the
    // K-quant prefill envelope (known_rows enqueue_prefill) and the C1 down trait (DownRequest) apply it; every other
    // form refuses it.
    float swiglu_limit = moe::kSwigluNoClamp;
    // Preferred format-agnostic operand selectors. When left at from_ggml_type, legacy gate_type / up_type are resolved.
    WeightOperand gate_operand = WeightOperand::from_ggml_type;
    WeightOperand up_operand = WeightOperand::from_ggml_type;
};
[[nodiscard]] constexpr WeightOperand resolved_gate_operand(const Request& r) noexcept {
    return r.gate_operand != WeightOperand::from_ggml_type ? r.gate_operand : operand_from_ggml_type(r.gate_type);
}
[[nodiscard]] constexpr WeightOperand resolved_up_operand(const Request& r) noexcept {
    return r.up_operand != WeightOperand::from_ggml_type ? r.up_operand : operand_from_ggml_type(r.up_type);
}
struct DeviceBytes { std::uintptr_t address = 0; std::uint64_t bytes = 0; };
struct Bindings {
    DeviceBytes input, gate, up, routes, codes, deltas, sums, status, output;
};
// Pure host admission; no allocation, HIP call or buffer mutation.
void validate(const Request& request, const Bindings& bindings);
// Union rows form (strix/moe/expert_union.hpp) of the C1 probe: shape.logical_rows = R (1..8). input / routes / codes /
// deltas / sums / output are R contiguous C1 extents (each row slice passes validate() with logical_rows 1); gate / up /
// status are shared; plan is the expert_union plan (expert_union::plan_bytes, written by the probe). Q4_K gate / up only and
// hidden <= c1_max_rows (the kernel stages one weight row in registers). Pure host admission, like validate().
// Why not the family's window form (strix/hip_moe_q4k_a8_known_rows.hpp, CSR of (row, slot) per expert): that form is
// bounded by max_rows / max_top_k above (LDS staging, top-k <= 10), so a top-16 geometry is admitted only by the C1
// bounds (c1_max_rows / c1_max_top_k). The union form is a trait of this family for that wide geometry, not a second
// family. Convergence (open): one plan for both forms, and one window form once a receipt at the top-8 geometry says
// which is faster.
// The compact layout groups token and slot indices into bounded expert tiles.
enum class UnionPlanLayout { row_mask, compact };

// Optional global expert ID interval [first, end) owned by this rank for EP2/expert-sharded union execution.
// When end == 0 (inactive), all experts [0, shape.experts) are owned and union execution is bitwise unchanged.
// When active, shape.experts equals (end - first) (local resident expert count), routes carry global IDs in
// [0, total_experts), peer-owned slots are skipped without reading missing weights, and local plan entries hold
// rank-local expert indices [0, end - first).
struct ExpertRange {
    std::uint32_t first = 0U;
    std::uint32_t end = 0U;
    std::uint32_t total_experts = 0U;

    [[nodiscard]] constexpr bool active() const noexcept { return end != 0U; }
};

[[nodiscard]] std::uint64_t compact_union_plan_bytes(unsigned rows, unsigned top_k, unsigned experts) noexcept;
void validate_union(const Request& request, const Bindings& bindings, DeviceBytes plan,
                    UnionPlanLayout layout = UnionPlanLayout::row_mask);
}  // namespace strix::moe_q4k_a8
