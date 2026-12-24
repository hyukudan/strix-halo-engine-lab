#pragma once
// Shared expert GEMM body selection (Home: shared, backend-neutral moe_core policy; wave4/merge/moeport-SPEC.md 3.5).
//
// One table keyed by expert weight format x backend (lowprec::DeviceCaps) x M regime picks the expert GEMM body of a
// routed MoE launch. Models only say which format their experts are stored in and how many rows the launch carries;
// they never own a switch of their own. A key without a row in the table is unsupported: the caller keeps its
// incumbent path. Only FAST-class bodies are listed: EXACT launches never consult the table (the W4A4 body changes
// the arithmetic identity, grouped-nvfp4-w4a4-f32-v1).
//
// Regimes follow the reference tile table (expert_tile_plan::tile_rows): small-M = decode / verify launches of at
// most 16 rows, mid = at most 64 rows, prefill = larger chunks.
//
// Run-time override for A/B (generic, every model): STRIX_MOE_EXPERT_GEMM = table (default) | w4a4 | incumbent | fused (TURBO decode).
// "w4a4" forces the table's low-bit body (W4A4 for NVFP4 banks, MXFP8 for MXFP8 banks on sm_120; the integer W4A4 body
// on RDNA for GGUF banks and for the NVFP4 / MXFP8 banks of Inkling2) where the table has a row for the key; "incumbent"
// forces the incumbent path.
// The integer W4A4 body takes its recipe from the model's W4A4 policy (strix/lowprec/a4_policy.hpp: rotation, group,
// weight rule, a8_layers, smoothing). Its default form is the rotated class of core/iu4a4_rot.hpp on the grouped trait
// of core/iu4a4_dense.hpp (H128, activation groups of 32): one kernel family for every model, each model adapting only
// its plan and weight source (Inkling2: moe_core/grouped_iu4a4.hpp; GGUF banks: moe_core/grouped_iu4a4_csr.hpp).
// STRIX_MOE_W4A4_ARM (p1 | p3 | p2), STRIX_MOE_W4A4_ACT (policy | rot | h128 | plain) and STRIX_MOE_W4A4_SMOOTH are
// traits of the GGUF binding (expert_gemm_override.hpp): one policy row here.
// The override can never bind a body to an unsupported key or to an EXACT launch.
#include "moe_core/expert_tile_plan.hpp"
#include "strix/moe/expert_gemm_override.hpp"
#include "strix/moe/expert_wave_rows.hpp"
#include "strix/weight/decoder_format.hpp"
#include "strix/lowprec/capability.hpp"

#include <cstdint>
#include <string_view>

namespace strix::moe_core::expert_gemm {

// How a model stores its routed expert weights.
enum class ExpertWeights : std::uint8_t {
    nvfp4,         // E2M1 codes, E4M3 scale per 16 inputs (Inkling2 nvfp4 banks)
    mxfp8,         // E4M3 codes, E8M0 scale per 32 inputs (Inkling2 coda layers)
    gguf_kquant,   // GGUF K / legacy quants (Qwen q4_k / q5_k / q5_1 / q8_0)
    gguf_iq,       // GSQ / IQ storage types (Qwen 18 / 20 / 21 / 22 / 23 / 42)
    exl3_trellis,  // EXL3 trellis codes (MiniMax, GLM)
};

enum class Regime : std::uint8_t { small_m, mid, prefill };

enum class Body : std::uint8_t {
    incumbent,     // the caller's existing path
    grouped_w4a4,  // sm_120 grouped block-scaled body (src/cuda/core/arch/sm120/grouped_w4a4.cuh), small-M policy below 64 rows
    grouped_mxfp8, // sm_120 small-M MXFP8 body (src/cuda/core/arch/sm120/grouped_mxfp8.cuh, m16n8k32 kind::mxf8f6f4 E4M3)
    grouped_fused, // two-stage block-scaled expert body, TURBO only
    grouped_iu4a4, // RDNA integer W4A4 body on v_wmma_i32_16x16x16_iu4: the rotated g32 class (core/iu4a4_dense.hpp grouped
                   // trait); GGUF banks also keep the 64-input chain forms (moe_core/hip_grouped_iu4_g64.hpp) as explicit forms
    wave_rows,     // ordered wave reductions for native HIP decode
};

[[nodiscard]] constexpr Regime regime_for(unsigned rows) noexcept {
    const unsigned tile = expert_tile_plan::tile_rows(rows);
    return tile <= 16U ? Regime::small_m : tile <= 64U ? Regime::mid : Regime::prefill;
}

struct Row {
    ExpertWeights weights;
    lowprec::Device device;
    Regime regime;
    Body body;
    bool default_on;  // FAST default; false = opt-in until the device gate (gate v2) passes (two-step landing)
    bool turbo_on;    // TURBO default (provisional, selected ahead of the TURBO gate v2); false = opt-in at TURBO too
};

// Which arithmetic tier a launch runs: EXACT never selects a body, FAST honours default_on, TURBO honours default_on or
// turbo_on. The adapter passes its profile's tier; the table owns the policy.
enum class Tier : std::uint8_t { exact, fast, turbo };

// The capability table. On sm_120, NVFP4 (m16n8k64 kind::mxf4nvf4, grouped-nvfp4-w4a4-f32-v1) and MXFP8
// (m16n8k32 kind::mxf8f6f4, grouped-mxfp8-small-m-f32-v1) small-M (R<=16) and mid (R<=64) split bodies are enabled
// by default in FAST (behind existing Tier::exact, device capability, arena, and shape admission guards;
// STRIX_MOE_EXPERT_GEMM=incumbent stays the escape hatch). Prefill W4A4 is also the bound FAST class. The TURBO
// table uses the fused form in small-M and the split body in mid; the split body also serves as the fallback when
// the fused form declines. MXFP8 prefill keeps its incumbent (no row).
inline constexpr Row kTable[] = {
    {ExpertWeights::nvfp4, lowprec::Device::sm_120, Regime::small_m, Body::grouped_w4a4, true, true},
    {ExpertWeights::nvfp4, lowprec::Device::sm_120, Regime::mid, Body::grouped_w4a4, true, true},
    {ExpertWeights::nvfp4, lowprec::Device::sm_120, Regime::prefill, Body::grouped_w4a4, true, true},
    {ExpertWeights::mxfp8, lowprec::Device::sm_120, Regime::small_m, Body::grouped_mxfp8, true, true},
    {ExpertWeights::mxfp8, lowprec::Device::sm_120, Regime::mid, Body::grouped_mxfp8, true, true},
    // NVFP4 / MXFP8 banks on RDNA integer WMMA (Inkling2): explicit (STRIX_MOE_EXPERT_GEMM=w4a4) until gate v2 passes.
    // rdna35 admits small_m (R<=16) and mid (R<=64) on the M<=16 / grouped IU4 WMMA path alongside prefill.
    {ExpertWeights::nvfp4, lowprec::Device::rdna3, Regime::prefill, Body::grouped_iu4a4, false, false},
    {ExpertWeights::nvfp4, lowprec::Device::rdna35, Regime::small_m, Body::grouped_iu4a4, false, false},
    {ExpertWeights::nvfp4, lowprec::Device::rdna35, Regime::mid, Body::grouped_iu4a4, false, false},
    {ExpertWeights::nvfp4, lowprec::Device::rdna35, Regime::prefill, Body::grouped_iu4a4, false, false},
    {ExpertWeights::nvfp4, lowprec::Device::rdna4, Regime::prefill, Body::grouped_iu4a4, false, false},
    {ExpertWeights::mxfp8, lowprec::Device::rdna3, Regime::prefill, Body::grouped_iu4a4, false, false},
    {ExpertWeights::mxfp8, lowprec::Device::rdna35, Regime::small_m, Body::grouped_iu4a4, false, false},
    {ExpertWeights::mxfp8, lowprec::Device::rdna35, Regime::mid, Body::grouped_iu4a4, false, false},
    {ExpertWeights::mxfp8, lowprec::Device::rdna35, Regime::prefill, Body::grouped_iu4a4, false, false},
    {ExpertWeights::mxfp8, lowprec::Device::rdna4, Regime::prefill, Body::grouped_iu4a4, false, false},
    // GGUF banks on RDNA integer WMMA: explicit (STRIX_MOE_EXPERT_GEMM=w4a4) until gate v2 and the device
    // A/B pass for a form (two-step landing); the weights are a load-time image of the stored tensor.
    {ExpertWeights::gguf_kquant, lowprec::Device::rdna3, Regime::prefill, Body::grouped_iu4a4, false, false},
    {ExpertWeights::gguf_kquant, lowprec::Device::rdna35, Regime::small_m, Body::grouped_iu4a4, false, false},
    {ExpertWeights::gguf_kquant, lowprec::Device::rdna35, Regime::mid, Body::grouped_iu4a4, false, false},
    {ExpertWeights::gguf_kquant, lowprec::Device::rdna35, Regime::prefill, Body::grouped_iu4a4, false, false},
    {ExpertWeights::gguf_kquant, lowprec::Device::rdna4, Regime::prefill, Body::grouped_iu4a4, false, false},
    {ExpertWeights::gguf_iq, lowprec::Device::rdna3, Regime::prefill, Body::grouped_iu4a4, false, false},
    {ExpertWeights::gguf_iq, lowprec::Device::rdna35, Regime::small_m, Body::grouped_iu4a4, false, false},
    {ExpertWeights::gguf_iq, lowprec::Device::rdna35, Regime::mid, Body::grouped_iu4a4, false, false},
    {ExpertWeights::gguf_iq, lowprec::Device::rdna35, Regime::prefill, Body::grouped_iu4a4, false, false},
    {ExpertWeights::gguf_iq, lowprec::Device::rdna4, Regime::prefill, Body::grouped_iu4a4, false, false},
};

[[nodiscard]] constexpr const Row* find(ExpertWeights weights, lowprec::DeviceCaps caps, Regime regime) noexcept {
    for (const Row& row : kTable) {
        if (row.weights != weights || !lowprec::matches_device(row.device, caps.device) || row.regime != regime) continue;
        if (row.body == Body::grouped_w4a4 && !caps.supports(lowprec::MatrixClass::nvfp4)) return nullptr;
        if (row.body == Body::grouped_mxfp8 && !caps.supports(lowprec::MatrixClass::fp8_e4m3)) return nullptr;
        if (row.body == Body::grouped_iu4a4 && !caps.supports(lowprec::MatrixClass::iu4)) return nullptr;
        return &row;
    }
    return nullptr;
}

[[nodiscard]] constexpr bool supported(ExpertWeights weights, lowprec::DeviceCaps caps, Regime regime) noexcept {
    return find(weights, caps, regime) != nullptr;
}

// Any regime with a body: a model whose format has none keeps its incumbent kernels for every launch.
[[nodiscard]] constexpr bool has_body(ExpertWeights weights, lowprec::DeviceCaps caps) noexcept {
    return supported(weights, caps, Regime::small_m) || supported(weights, caps, Regime::mid) ||
           supported(weights, caps, Regime::prefill);
}

// fast = the launch runs a FAST-class arithmetic (EXACT callers pass false and always get the incumbent).
[[nodiscard]] constexpr Body select(ExpertWeights weights, lowprec::DeviceCaps caps, unsigned rows, Tier tier,
                                    Override over = Override::table) noexcept {
    if (tier == Tier::exact || rows == 0U || over == Override::incumbent) return Body::incumbent;
    const Regime regime = regime_for(rows);
    const Row* row = find(weights, caps, regime);
    if (row == nullptr) return Body::incumbent;
    // One small-M tile covers the launch's expert M bound (block-scaled SM120 bodies only). Wider launches keep the
    // split projection. rows is the actual GEMM launch extent, including rows executed inside a captured graph.
    if (tier == Tier::turbo && regime != Regime::prefill &&
        (row->body == Body::grouped_w4a4 || row->body == Body::grouped_mxfp8) &&
        (over == Override::fused || (over == Override::table && regime == Regime::small_m)))
        return Body::grouped_fused;
    if (over == Override::w4a4 || row->default_on || (tier == Tier::turbo && row->turbo_on)) return row->body;
    return Body::incumbent;
}

[[nodiscard]] constexpr Body select(ExpertWeights weights, lowprec::DeviceCaps caps, unsigned rows, bool fast,
                                    Override over = Override::table) noexcept {
    return select(weights, caps, rows, fast ? Tier::fast : Tier::exact, over);
}

[[nodiscard]] constexpr Body select_wave_rows(std::uint32_t gate, std::uint32_t up, std::uint32_t down) noexcept {
    return moe_core::moe_wave_rows_triplet(gate, up, down) ? Body::wave_rows : Body::incumbent;
}

[[nodiscard]] constexpr Body select(weight::DecoderFormat format, lowprec::DeviceCaps caps, unsigned rows, Tier tier,
                                    Override over = Override::table) noexcept {
    using F = weight::DecoderFormat;
    switch (format) {
        case F::nvfp4: return select(ExpertWeights::nvfp4, caps, rows, tier, over);
        case F::mxfp8: return select(ExpertWeights::mxfp8, caps, rows, tier, over);
        case F::q5_1: case F::q8_0: case F::q4_k: case F::q5_k: case F::q6_k:
            return select(ExpertWeights::gguf_kquant, caps, rows, tier, over);
        case F::iq2_s: case F::iq3_xxs: case F::iq3_s: case F::iq4_nl: case F::iq4_xs:
            return select(ExpertWeights::gguf_iq, caps, rows, tier, over);
        case F::exl3: case F::exl3_transport:
            return select(ExpertWeights::exl3_trellis, caps, rows, tier, over);
        default: return Body::incumbent;
    }
}

[[nodiscard]] constexpr std::string_view name(Body body) noexcept {
    return body == Body::grouped_fused ? kFusedIdentity
         : body == Body::grouped_w4a4 ? "grouped-nvfp4-w4a4-f32-v1"
         : body == Body::grouped_mxfp8 ? "grouped-mxfp8-small-m-f32-v1"
         : body == Body::grouped_iu4a4 ? "grouped-iu4a4"
         : body == Body::wave_rows ? "moe.wave_rows" : "incumbent";
}

} // namespace strix::moe_core::expert_gemm
