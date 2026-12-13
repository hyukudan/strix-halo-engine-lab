#pragma once
// Admission rules of two FAST/TURBO levers on the Qwen4 prompt route where the K-quant prompt envelope
// (known_rows::enqueue_kquant_prompt) owns a Q4_K gate/up + Q5_1 down layer (moe_q4k_a8_contract.hpp
// prompt_q51_down_weights). On that triplet the envelope calls enqueue_prefill form 3, which runs the qpf2k/moe-mi
// FP16 schedule (prefill_f16_launch: "qpf2k-moe-mi da16 active", gate_up_q4k / down_q51 at tune 80/82/88), not the
// K-quant envelope schedule (enqueue_prefill_kquant). Both levers were wired only into the latter and therefore never
// engaged on Qwen4:
//
//   route_bf16_refusal  STRIX_PREFILL_MOE_KQUANT_BF16 (alias STRIX_QWEN_PROMPT_MOE_WMMA_BF16, moe_wmma_bf16): the
//                       mi DA16 down stores the packed BF16 slot image (moe_route_bf16_store_pair) without the DA16
//                       certificate sidecar; the envelope's own ordered merge (standalone, fused combine or fused HC
//                       inject) reads it as the BF16 zeroing form, the same consumers as the K-quant down's image.
//   h16_refusal         STRIX_QPF2K_MOE_H_FP16: the mi DA16 gate/up stores FP16 h with a per-(row, slot, tile)
//                       exponent (moe_core/swiglu_h_tiles.hpp) and the image writer rescales it; the down is unchanged.
//
// nullptr = admitted; otherwise the reason (one strix-decline/v1 row). Backend-neutral: the HIP dispatch and the host
// tests (tests/moe_q51_prompt_plan_tests.cpp) evaluate the same functions.

namespace strix::moe_q4k_a8::q51_prompt {

inline constexpr unsigned kDa16MaxIntermediate = 640U;  // moe_q4k_a8::max_rows: the DA16 image width bound

// The geometry predicate of enqueue_prefill's DA16 branch (prefill_f16_launch): I <= max_rows, I % 64, and at least
// five K steps of 64 in both projections.
[[nodiscard]] constexpr bool da16_geometry(unsigned hidden, unsigned intermediate) noexcept {
    return intermediate <= kDa16MaxIntermediate && intermediate % 64U == 0U && hidden / 64U >= 5U && intermediate / 64U >= 5U;
}

// The schedule state of one enqueue_prefill call, as the dispatch reads it (prefill_effective_tune, prefill_da16,
// prefill_core2, prefill_small, the route I8 switch) plus the expert formats.
struct Schedule {
    unsigned tune = 0U;
    bool da16 = false;
    unsigned core2 = 0U;
    unsigned small = 0U;
    bool route_i8 = false;
    bool gsq = false;
    bool h32 = false;
    unsigned down_type = 0U;  // ggml type of the down
    unsigned hidden = 0U;
    unsigned intermediate = 0U;
};

[[nodiscard]] constexpr bool production_da16_tune(unsigned tune) noexcept { return tune == 80U || tune == 82U || tune == 88U; }

// Packed BF16 slot image without the certificate (the "plain" route BF16 writer of the mi DA16 down).
[[nodiscard]] constexpr const char* route_bf16_refusal(const Schedule& s) noexcept {
    if (s.gsq || s.h32) return "GSQ or H32 experts keep their own slot writers";
    if (s.down_type != 7U && s.down_type != 8U) return "down is not Q5_1 / Q8_0";
    if (!production_da16_tune(s.tune)) return "MoE tune outside 80 / 82 / 88 (STRIX_INTPREFILL_MOE_TUNE)";
    if (!s.da16) return "the DA16 schedule is off (STRIX_QPF2K_MOE_DA16)";
    if (s.core2 != 0U) return "core2 / P1 / G3 schedule (STRIX_QPF2K_MOE) has no BF16 slot writer";
    if (s.small != 0U) return "SMALL schedule (STRIX_QPF2K_MOE_SMALL) has no BF16 slot writer";
    if (s.route_i8) return "route I8 needs the DA16 certificate writer";
    if (!da16_geometry(s.hidden, s.intermediate)) return "outside the DA16 geometry";
    return nullptr;
}

// The DA16 down organizations the plain BF16 writer keeps off: the tier split, the TILE64 down and the LDS vector
// epilogue store BF16 words only on the certificate path. Requested organizations are returned unchanged otherwise.
struct Organizations {
    bool tiers = false, tile64_down = false, down_lds = false;
    [[nodiscard]] constexpr bool any() const noexcept { return tiers || tile64_down || down_lds; }
};
[[nodiscard]] constexpr Organizations route_bf16_organizations(bool plain_bf16, Organizations requested) noexcept {
    return plain_bf16 ? Organizations{} : requested;
}

// FP16 h on the mi DA16 gate/up: the header-reuse DA16 entry with H16 (project_quantized_prefill_f16x_da16_mg<..., H16>),
// instantiated for tunes 80 / 82 (128 h columns per tile). Every other gate/up organization keeps FP32 h.
struct H16Schedule {
    bool requested = false;   // STRIX_QPF2K_MOE_H_FP16=1
    bool baseline = false;    // STRIX_BASELINE / qpf2k baseline
    unsigned tune = 0U;
    bool gsq = false;
    bool h32 = false;
    bool tiers = false;       // tier organization (launch_prefill_tier gate/up)
    bool tile64_gate = false; // TILE64 gate/up
    bool direct_b = false;    // prepared direct-B gate/up
    bool scale_reuse = false; // STRIX_QPF2K_MOE_REUSE_SCALES admitted for this call
    unsigned intermediate = 0U;
    unsigned tile_outputs = 0U;  // h columns per gate/up tile (F16Tile<80>::Columns / 2)
};
[[nodiscard]] constexpr bool h16_fits(unsigned outputs, unsigned tile_outputs) noexcept {  // swiglu_h::h16_fits
    return tile_outputs != 0U && outputs % tile_outputs == 0U && outputs % 8U == 0U &&
        outputs / 2U + outputs / tile_outputs <= 2U * outputs;
}
[[nodiscard]] constexpr const char* h16_refusal(const H16Schedule& s) noexcept {
    if (!s.requested) return "off";
    if (s.baseline) return "baseline";
    if (s.gsq || s.h32) return "GSQ or H32 gate/up";
    if (s.tune != 80U && s.tune != 82U) return "MoE tune outside 80 / 82 (no H16 instantiation)";
    if (s.tiers) return "tier organization keeps FP32 h";
    if (s.tile64_gate) return "TILE64 gate/up keeps FP32 h";
    if (s.direct_b) return "direct-B gate/up keeps FP32 h";
    if (s.scale_reuse) return "decoded-scale reuse gate/up keeps FP32 h";
    if (!h16_fits(s.intermediate, s.tile_outputs)) return "h columns do not fit the FP16 h layout";
    return nullptr;
}

// Resource rule shared by both levers' one-time device checks: the candidate kernel may not lose residency against the
// incumbent it replaces, may not use private (scratch) memory, and stays within the 192-VGPR budget of two 16-wave CTAs
// per WGP at tune 82.
inline constexpr int kMaxVgprsTwoCtas = 192;
[[nodiscard]] constexpr bool resources_admitted(int candidate_vgprs, unsigned long long candidate_local, int base_blocks,
                                                int candidate_blocks) noexcept {
    return candidate_local == 0ULL && candidate_vgprs > 0 && candidate_vgprs <= kMaxVgprsTwoCtas && base_blocks > 0 &&
        candidate_blocks >= base_blocks;
}

}  // namespace strix::moe_q4k_a8::q51_prompt
