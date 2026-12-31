#pragma once
// Shared HIP int4_g128 -> fwht128 iu4 (W4A4, v_wmma_i32_16x16x16_iu4 @ 118.8 TOPS on gfx1151) MoE prefill kernels.
//
// Contract: moe-int4-g128-w4a4-iu4-s64-v1
//   - Re-quantizes native 68B/group symmetric INT4 g128 expert banks ([E, N, K], K % 128 == 0, N % 16 == 0)
//     via orthonormal Sylvester Hadamard (core/a4_tiles::fwht128) into signed 4-bit codes + FP32 per-128-block
//     steps in a tile-block contiguous layout (68 B per 128 weights — identical VRAM footprint to int4_g128!).
//   - Activations use per-128-block fwht128 + per-32-group uint8 relative integer scales u_g in [1, 255]
//     + per-128-block FP32 base scale:
//       amax_b = max_{i=0..127} |y_i|,  base_b = amax_b / (7 * 255),
//       u_g    = clamp(ceil(amax_g / (7 * base_b)), 1, 255),  step_g = base_b * u_g,
//       code   = a4_code_f(y, step_g) in [-7, +7].
//   - Dot product per 128-element block b:
//       P_g = sum_{j=0..31} a_{b,g,j} * w_{b,g,j}     (exact int32 via 2x v_wmma_i32_16x16x16_iu4)
//       t_b = sum_{g=0..3} u_{b,g} * P_g              (exact int32 via v_mad_i32_i24; |t_b| <= 1,827,840 < 2^24)
//       acc = fmaf(float(t_b) * base_b, wstep_b, acc) (ascending b)
//   - 1-phase 64-row LDS stage (PhaseBlocks = 12 -> K = 1536 in 1 phase, 54.5 KiB LDS <= 64 KiB, ZERO mid-K
//     __syncthreads(), ZERO weight nibble unpack, 2x faster WMMA vs iu8, >4x less FP32 dequant VALU).
//   - Project (gate/up) epilogue fuses clamped SwiGLU + fwht128 + iu4 quantization directly in registers over
//     each CTA's 128-column output block, writing CSR-ordered inner activations (~28.3 MiB for HY4-1L, resident
//     in 32 MiB MALL) with zero intermediate FP32 h buffer and zero extra quantize launch.
//
// Model-agnostic; home: shared (src/moe_core/).
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

#include "core/iu4a4_rot.hpp"
#include "strix/env_flags.hpp"
#include "strix/moe/activation_policy.hpp"
#include "strix/moe_route_bf16.hpp"
#include "strix/weight/formats/int4_g128.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__HIPCC__)
#include "moe_core/expert_batch_decode_plan.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/hip_wave32_dpp.hpp"
#define STRIX_G128_W4A4_HD __host__ __device__
#else
#define STRIX_G128_W4A4_HD
#endif

namespace strix::moe_core::int4_g128_w4a4 {

namespace rot = ::strix::core::iu4a4_rot;
namespace g128 = ::strix::weight::int4_g128;

inline constexpr const char* kContractIdentity = "moe-int4-g128-w4a4-iu4-s64-v1";
inline constexpr unsigned kBlock = rot::kBlock;                    // 128
// This separate G128 image always stores 16 bytes per activation group.
inline constexpr unsigned kGroupA = 32U;
inline constexpr unsigned kGroupsPerBlock = kBlock / kGroupA;
inline constexpr unsigned kTileCols = 16U;                         // WMMA N-tile width
inline constexpr unsigned kBatchCap = 64U;                         // 4 x 16-row WMMA sub-batches
inline constexpr unsigned kPhaseBlocks = 8U;                       // 8 x 128 = 1024/phase (36.25-36.50 KiB LDS -> 3 WGs/WGP = 12 w/SIMD, <=120 VGPRs, 0 spills)
inline constexpr unsigned kPhaseBlocksFull = 12U;                  // 12 x 128 = 1536 in 1 phase (54.25-54.50 KiB LDS -> 2 WGs/WGP = 8 w/SIMD)
inline constexpr unsigned kPhaseBlocksCompact = 6U;                // 6 x 128 = 768/phase (27.25-27.50 KiB LDS <= 32 KiB, opt-in)
inline constexpr unsigned kNonFiniteFlag = 1U;
inline constexpr unsigned kInvalidRouteFlag = 2U;
inline constexpr unsigned kDecodeStageBlocks = 12U;                // 12 x 128 = 1536 in 1 phase (15 KiB LDS for 8 rows)
inline constexpr unsigned kDecodeChunkRows = 8U;                   // max union assignments staged in LDS per pass
inline constexpr std::size_t kMaxHardwareLdsBytes = 65536U;        // 64 KiB LDS per CU on gfx1151 (128 KiB/WGP)
inline constexpr std::size_t kHalfHardwareLdsBytes = kMaxHardwareLdsBytes / 2U;  // 32 KiB (2 CTAs/CU, 4 CTAs/WGP)
inline constexpr std::size_t kWgpHardwareLdsBytes = 2U * kMaxHardwareLdsBytes;   // 128 KiB LDS per WGP on gfx1151

static_assert(kBlock == g128::kGroupSize, "FWHT-128 block must match int4_g128 group size");
static_assert(kGroupsPerBlock == 4U, "128-block splits into 4 x 32-element activation groups");

[[nodiscard]] STRIX_G128_W4A4_HD constexpr bool supported_phase_blocks(unsigned phase_blocks) noexcept {
    return phase_blocks == kPhaseBlocks || phase_blocks == kPhaseBlocksFull || phase_blocks == kPhaseBlocksCompact;
}

// Exact LDS byte math per (PhaseBlocks, BatchCap = 16 * SubBatches), 72 B / (block * row):
//   a:    PhaseBlocks * 4 * SubBatches * 16 * 16 B = PhaseBlocks * BatchCap * 64 B
//   u:    PhaseBlocks * SubBatches * 16 * 4 B      = PhaseBlocks * BatchCap *  4 B
//   base: PhaseBlocks * SubBatches * 16 * 4 B      = PhaseBlocks * BatchCap *  4 B
//   stage_bytes = PhaseBlocks * BatchCap * 72 B
[[nodiscard]] STRIX_G128_W4A4_HD constexpr std::size_t wmma_stage_lds_bytes(
    unsigned phase_blocks, unsigned batch_cap) noexcept {
    return std::size_t{phase_blocks} * batch_cap * 72U;
}

// Project epilogue rows staged in union LDS per pass:
//   - 8-block / 12-block schedule (36,864 B / 55,296 B stage): 32 rows -> 2 * 32 * 132 * 4 = 33,792 B <= stage
//     (2 half-passes, all 16 waves active in SwiGLU + FWHT-128; 8-block total 37,120 B fits 3 WGs/WGP in 128 KiB LDS!).
//   - 6-block schedule (27,648 B stage): 16 rows -> 2 * 16 * 132 * 4 = 16,896 B <= 27,648 B (1 pass/sub-batch;
//     keeps project total LDS at 27,904 B <= 32,768 B).
[[nodiscard]] STRIX_G128_W4A4_HD constexpr unsigned wmma_project_epilogue_rows(unsigned phase_blocks) noexcept {
    return phase_blocks < kPhaseBlocks ? 16U : 32U;
}

[[nodiscard]] STRIX_G128_W4A4_HD constexpr std::size_t wmma_project_lds_bytes(unsigned phase_blocks) noexcept {
    constexpr unsigned kTileStride = 128U + 4U;  // 132 floats (bank-conflict-free float4 reads)
    const std::size_t stage = wmma_stage_lds_bytes(phase_blocks, kBatchCap);
    const std::size_t epilogue =
        std::size_t{2U} * wmma_project_epilogue_rows(phase_blocks) * kTileStride * sizeof(float);
    const std::size_t union_bytes = stage > epilogue ? stage : epilogue;
    return union_bytes + std::size_t{kBatchCap} * sizeof(unsigned);
}

[[nodiscard]] STRIX_G128_W4A4_HD constexpr std::size_t wmma_down_lds_bytes(unsigned phase_blocks) noexcept {
    constexpr unsigned kDownStageStride = 20U;  // 16 cols + 4 pad floats per wave-private 16x16 staging tile
    const std::size_t stage = wmma_stage_lds_bytes(phase_blocks, kBatchCap);
    const std::size_t epilogue = std::size_t{16U} * 16U * kDownStageStride * sizeof(float);
    const std::size_t union_bytes = stage > epilogue ? stage : epilogue;
    return union_bytes + std::size_t{2U} * kBatchCap * sizeof(unsigned);
}

static_assert(wmma_stage_lds_bytes(kPhaseBlocks, kBatchCap) == 36864U);
static_assert(wmma_project_lds_bytes(kPhaseBlocks) == 37120U &&
              3U * wmma_project_lds_bytes(kPhaseBlocks) <= kWgpHardwareLdsBytes,
              "8-block 64-row project schedule must fit 3 WGs/WGP (12 waves/SIMD) in 128 KiB WGP LDS");
static_assert(wmma_down_lds_bytes(kPhaseBlocks) == 37376U &&
              3U * wmma_down_lds_bytes(kPhaseBlocks) <= kWgpHardwareLdsBytes,
              "8-block 64-row down schedule must fit 3 WGs/WGP (12 waves/SIMD) in 128 KiB WGP LDS");
static_assert(wmma_stage_lds_bytes(kPhaseBlocksFull, kBatchCap) == 55296U);
static_assert(wmma_project_lds_bytes(kPhaseBlocksFull) == 55552U &&
              wmma_project_lds_bytes(kPhaseBlocksFull) <= kMaxHardwareLdsBytes);
static_assert(wmma_down_lds_bytes(kPhaseBlocksFull) == 55808U &&
              wmma_down_lds_bytes(kPhaseBlocksFull) <= kMaxHardwareLdsBytes);
static_assert(wmma_stage_lds_bytes(kPhaseBlocksCompact, kBatchCap) == 27648U);
static_assert(wmma_project_lds_bytes(kPhaseBlocksCompact) == 27904U &&
              wmma_project_lds_bytes(kPhaseBlocksCompact) <= kHalfHardwareLdsBytes,
              "6-block 64-row project schedule must fit <= 32 KiB LDS (2 CTAs/CU, 4 CTAs/WGP)");
static_assert(wmma_down_lds_bytes(kPhaseBlocksCompact) == 28160U &&
              wmma_down_lds_bytes(kPhaseBlocksCompact) <= kHalfHardwareLdsBytes,
              "6-block 64-row down schedule must fit <= 32 KiB LDS (2 CTAs/CU, 4 CTAs/WGP)");
static_assert(wmma_stage_lds_bytes(kPhaseBlocksFull, 128U) == 110592U &&
              wmma_stage_lds_bytes(kPhaseBlocksFull, 128U) > kMaxHardwareLdsBytes,
              "1-phase K=1536 at kBatchCap=128 exceeds 64 KiB hardware LDS");

// Governed schedule & non-temporal weight-load switches (0-ULP bit-identical):
//   - STRIX_HIP_MOE_W4A4_PHASE_BLOCKS=8|12|6 (default 8 = 3-WGs/WGP 37.1 KiB LDS @ <=120 VGPRs / 12 w/SIMD;
//                                             12 = 1-phase 55.6 KiB LDS @ 8 w/SIMD; 6 = <=32 KiB LDS)
//   - STRIX_HIP_MOE_W4A4_NT_WEIGHTS=0|1      (default 0 = cached weight loads; 1 = __builtin_nontemporal_load for MALL)
[[nodiscard]] inline unsigned parse_prefill_phase_blocks(const char* raw) {
    if (raw == nullptr || raw[0] == '\0') return kPhaseBlocks;
    if (std::strcmp(raw, "8") == 0) return kPhaseBlocks;
    if (std::strcmp(raw, "12") == 0) return kPhaseBlocksFull;
    if (std::strcmp(raw, "6") == 0) return kPhaseBlocksCompact;
    throw std::invalid_argument(
        std::string("STRIX_HIP_MOE_W4A4_PHASE_BLOCKS=") + raw + ": expected 8, 12, or 6");
}

[[nodiscard]] inline unsigned prefill_phase_blocks_switch() {
    static const unsigned blocks = []() {
        const char* raw = ::strix::envcfg::text("STRIX_HIP_MOE_W4A4_PHASE_BLOCKS");
        return parse_prefill_phase_blocks(raw);
    }();
    return blocks;
}

[[nodiscard]] inline bool prefill_nontemporal_weights_switch() {
    static const bool enabled = ::strix::envcfg::strict_flag("STRIX_HIP_MOE_W4A4_NT_WEIGHTS", false);
    return enabled;
}

[[nodiscard]] STRIX_G128_W4A4_HD constexpr std::size_t align256(std::size_t n) noexcept {
    return (n + 255U) & ~std::size_t{255U};
}

[[nodiscard]] STRIX_G128_W4A4_HD constexpr bool supported_shape(unsigned hidden, unsigned inter) noexcept {
    return hidden > 0U && inter > 0U && (hidden % kBlock) == 0U && (inter % kBlock) == 0U &&
           hidden <= rot::kMaxInputs && inter <= rot::kMaxInputs;
}

// --- Tile-block contiguous weight layout ---
// codes: [E, ntiles, blocks, g=0..3, l16=0..15, 16 bytes (I4 = 32 signed 4-bit codes)]
//        1024 bytes per (expert, ntile, block), 256 bytes per 32-element group g.
// steps: [E, ntiles, blocks, h=0..1, e=0..7] of float (col = nt*16 + 2*e + h).
//        64 bytes per (expert, ntile, block).
// Total: 1088 bytes per 16 cols x 128 K = 68 bytes per 128 weights (identical to native int4_g128!).

[[nodiscard]] STRIX_G128_W4A4_HD constexpr std::size_t matrix_code_bytes(unsigned n, unsigned k) noexcept {
    return std::size_t{n} * k / 2U;
}

[[nodiscard]] STRIX_G128_W4A4_HD constexpr std::size_t matrix_step_count(unsigned n, unsigned k) noexcept {
    return std::size_t{n} * (k / kBlock);
}

[[nodiscard]] STRIX_G128_W4A4_HD constexpr std::size_t matrix_step_bytes(unsigned n, unsigned k) noexcept {
    return matrix_step_count(n, k) * sizeof(float);
}

// Byte offset of word w (0..3, holding 8 consecutive 4-bit codes) in group g (0..3) of block b, column col.
[[nodiscard]] STRIX_G128_W4A4_HD constexpr std::size_t weight_word_byte_offset(
    unsigned col, unsigned b, unsigned g, unsigned w, unsigned blocks) noexcept {
    const unsigned nt = col / kTileCols;
    const unsigned l16 = col % kTileCols;
    return (((std::size_t{nt} * blocks + b) * kGroupsPerBlock + g) * kTileCols + l16) * 16U + w * 4U;
}

// Float index of block b, column col in steps [ntiles, blocks, h=0..1, e=0..7].
[[nodiscard]] STRIX_G128_W4A4_HD constexpr std::size_t weight_step_index(
    unsigned col, unsigned b, unsigned blocks) noexcept {
    const unsigned nt = col / kTileCols;
    const unsigned l16 = col % kTileCols;
    const unsigned h = l16 & 1U;
    const unsigned e = l16 >> 1U;
    return ((std::size_t{nt} * blocks + b) * 2U + h) * 8U + e;
}

// Packs 8 signed 4-bit codes c[0..7] in [-8, +7] into one little-endian uint32 word (two's complement nibbles).
[[nodiscard]] STRIX_G128_W4A4_HD constexpr std::uint32_t pack_s4x8(const int (&c)[8]) noexcept {
    std::uint32_t w = 0U;
    for (unsigned j = 8U; j-- > 0U;) {
        w = (w << 4U) | (static_cast<std::uint32_t>(c[j]) & 0xFU);
    }
    return w;
}

// Unpacks signed 4-bit code j (0..7) in [-8, +7] from a two's-complement uint32 word.
[[nodiscard]] STRIX_G128_W4A4_HD constexpr int unpack_s4(std::uint32_t word, unsigned j) noexcept {
    const unsigned nib = (word >> (4U * (j & 7U))) & 0xFU;
    return nib < 8U ? static_cast<int>(nib) : static_cast<int>(nib) - 16;
}

// Packs 4 signed 8-bit values into one little-endian int32 word for v_dot4_i32_iu8.
[[nodiscard]] STRIX_G128_W4A4_HD constexpr std::int32_t pack_s8x4(int a, int b, int c, int d) noexcept {
    const std::uint32_t u =
        (static_cast<std::uint32_t>(a) & 0xFFU) |
        ((static_cast<std::uint32_t>(b) & 0xFFU) << 8U) |
        ((static_cast<std::uint32_t>(c) & 0xFFU) << 16U) |
        ((static_cast<std::uint32_t>(d) & 0xFFU) << 24U);
    return static_cast<std::int32_t>(u);
}

// --- Activation workspace layout (per-128-block base, per-32-group u, 4-bit codes) ---

struct WorkspaceLayout {
    std::size_t token_codes = 0U;   // [rows, hidden / 2] bytes
    std::size_t token_u = 0U;       // [rows, hidden / 128] uint32_t
    std::size_t token_base = 0U;    // [rows, hidden / 128] float
    std::size_t inner_codes = 0U;   // [assignments, inter / 2] bytes (CSR batch order)
    std::size_t inner_u = 0U;       // [assignments, inter / 128] uint32_t
    std::size_t inner_base = 0U;    // [assignments, inter / 128] float
    std::size_t total_bytes = 0U;
};

[[nodiscard]] STRIX_G128_W4A4_HD constexpr WorkspaceLayout compute_workspace_layout(
    unsigned rows, unsigned assignments, unsigned hidden, unsigned inter) noexcept {
    WorkspaceLayout l{};
    std::size_t at = 0U;
    const auto take = [&](std::size_t bytes) constexpr noexcept {
        const std::size_t off = at;
        at += align256(bytes);
        return off;
    };
    l.token_codes = take(std::size_t{rows} * (hidden / 2U));
    l.token_u = take(std::size_t{rows} * (hidden / kBlock) * sizeof(std::uint32_t));
    l.token_base = take(std::size_t{rows} * (hidden / kBlock) * sizeof(float));
    l.inner_codes = take(std::size_t{assignments} * (inter / 2U));
    l.inner_u = take(std::size_t{assignments} * (inter / kBlock) * sizeof(std::uint32_t));
    l.inner_base = take(std::size_t{assignments} * (inter / kBlock) * sizeof(float));
    l.total_bytes = at;
    return l;
}

// --- Host reference converter, quantizer, and exact bit-defined dot oracle ---

inline void convert_int4_g128_matrix_host(
    const std::uint8_t* src_g128, unsigned experts, unsigned n, unsigned k,
    rot::WeightRule rule, std::uint8_t* dst_codes, float* dst_steps) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const unsigned blocks = k / kBlock;
    const std::size_t src_row_stride = g128::row_block_bytes(k);
    const std::size_t src_exp_stride = std::size_t{n} * src_row_stride;
    const std::size_t dst_code_exp = matrix_code_bytes(n, k);
    const std::size_t dst_step_exp = matrix_step_count(n, k);
    float v[kBlock];
    for (unsigned e = 0U; e < experts; ++e) {
        const std::uint8_t* src_e = src_g128 + std::size_t{e} * src_exp_stride;
        std::uint8_t* codes_e = dst_codes + std::size_t{e} * dst_code_exp;
        float* steps_e = dst_steps + std::size_t{e} * dst_step_exp;
        for (unsigned col = 0U; col < n; ++col) {
            const std::uint8_t* row = src_e + std::size_t{col} * src_row_stride;
            for (unsigned b = 0U; b < blocks; ++b) {
                const std::uint8_t* blk = row + std::size_t{b} * g128::kRowBlockBytes;
                const float scale = ::strix::weight::scalar_float::u2f(g128::read_u32_le(blk));
                for (unsigned w = 0U; w < g128::kWordsPerGroup; ++w) {
                    const std::uint32_t word = g128::read_u32_le(blk + 4U + w * 4U);
                    for (unsigned j = 0U; j < 8U; ++j) {
                        v[w * 8U + j] = static_cast<float>(g128::decode_nibble(word, j)) * scale;
                    }
                }
                ::strix::core::a4_tiles::fwht128(v);
                const float step = rot::weight_step(v, rule);
                steps_e[weight_step_index(col, b, blocks)] = step;
                for (unsigned g = 0U; g < kGroupsPerBlock; ++g) {
                    for (unsigned w = 0U; w < 4U; ++w) {
                        int c[8];
                        for (unsigned j = 0U; j < 8U; ++j) {
                            c[j] = rot::weight_code(v[g * kGroupA + w * 8U + j], step, rule);
                        }
                        const std::uint32_t packed = pack_s4x8(c);
                        std::memcpy(codes_e + weight_word_byte_offset(col, b, g, w, blocks), &packed, 4U);
                    }
                }
            }
        }
    }
}

// Quantizes one 128-element activation block in place (fwht128 + per-block base + per-32-group u_g + 4-bit codes).
inline void quantise_act_block_host(
    const float* x128, std::uint8_t* out_codes64, std::uint32_t& out_u, float& out_base) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    float v[kBlock];
    for (unsigned i = 0U; i < kBlock; ++i) v[i] = x128[i];
    ::strix::core::a4_tiles::fwht128(v);
    float amax_b = 0.0F;
    float bad = 0.0F;
    bool finite = true;
    for (unsigned i = 0U; i < kBlock; ++i) {
        const float a = ::strix::core::a4_tiles::fabs_(v[i]);
        if (!(a <= 3.402823466e38F)) {
            if (finite) bad = v[i];
            finite = false;
        } else if (a > amax_b) {
            amax_b = a;
        }
    }
    const float base = finite ? amax_b / (7.0F * static_cast<float>(rot::kUMax)) : bad;
    out_base = base;
    const bool coded = finite && base > 0.0F;
    std::uint32_t uw = 0U;
    for (unsigned g = 0U; g < kGroupsPerBlock; ++g) {
        float amax_g = 0.0F;
        for (unsigned i = 0U; i < kGroupA; ++i) {
            const float a = ::strix::core::a4_tiles::fabs_(v[g * kGroupA + i]);
            if (a > amax_g) amax_g = a;
        }
        int ug = 1;
        if (coded && amax_g > 0.0F) {
            const float q = amax_g / (7.0F * base);
            ug = q >= static_cast<float>(rot::kUMax) ? rot::kUMax : static_cast<int>(std::ceil(q));
            if (ug < 1) ug = 1;
        }
        uw |= static_cast<std::uint32_t>(ug) << (8U * g);
        const float step = base * static_cast<float>(ug);
        for (unsigned w = 0U; w < 4U; ++w) {
            int c[8];
            for (unsigned j = 0U; j < 8U; ++j) {
                c[j] = coded ? ::strix::core::integer_math::a4_code_f(v[g * kGroupA + w * 8U + j], step) : 0;
            }
            const std::uint32_t packed = pack_s4x8(c);
            std::memcpy(out_codes64 + (g * 4U + w) * 4U, &packed, 4U);
        }
    }
    out_u = uw;
}

// Host exact reference dot matching the device 1-phase 64-row v_wmma_i32_16x16x16_iu4 kernel bit-for-bit.
[[nodiscard]] inline float dot_w4a4_ref(
    const std::uint8_t* act_codes, const std::uint32_t* act_u, const float* act_base,
    const std::uint8_t* w_codes, const float* w_steps, unsigned k, unsigned col) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const unsigned blocks = k / kBlock;
    float acc = 0.0F;
    for (unsigned b = 0U; b < blocks; ++b) {
        const std::uint32_t ub = act_u[b];
        std::int32_t t = 0;
        for (unsigned g = 0U; g < kGroupsPerBlock; ++g) {
            std::int32_t p = 0;
            for (unsigned w = 0U; w < 4U; ++w) {
                std::uint32_t aw = 0U, ww = 0U;
                std::memcpy(&aw, act_codes + std::size_t{b} * 64U + (g * 4U + w) * 4U, 4U);
                std::memcpy(&ww, w_codes + weight_word_byte_offset(col, b, g, w, blocks), 4U);
                for (unsigned j = 0U; j < 8U; ++j) {
                    p += unpack_s4(aw, j) * unpack_s4(ww, j);
                }
            }
            const int ug = static_cast<int>((ub >> (8U * g)) & 255U);
            t += ug * p;
        }
        const float st = static_cast<float>(t) * act_base[b];
        acc = ::fmaf(st, w_steps[weight_step_index(col, b, blocks)], acc);
    }
    return acc;
}

// Host exact reference for W4A8 decode activation quantization (fwht128 + per-32-group symmetric int8 in [-127, +127],
// even/odd interleaved int8x4 words so device unpack needs zero v_perm_b32). Returns false if any element is non-finite.
inline bool quantise_act_block_w4a8_host(
    const float* x128, std::int8_t* out_codes128, float* out_deltas4, std::int32_t* out_sums4) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    float v[kBlock];
    bool finite = true;
    for (unsigned i = 0U; i < kBlock; ++i) {
        v[i] = x128[i];
        if (!(::strix::core::a4_tiles::fabs_(v[i]) <= 3.402823466e38F)) finite = false;
    }
    ::strix::core::a4_tiles::fwht128(v);
    for (unsigned i = 0U; i < kBlock; ++i) {
        if (!(::strix::core::a4_tiles::fabs_(v[i]) <= 3.402823466e38F)) finite = false;
    }
    for (unsigned g = 0U; g < kGroupsPerBlock; ++g) {
        float amax_g = 0.0F;
        if (finite) {
            for (unsigned i = 0U; i < kGroupA; ++i) {
                const float a = ::strix::core::a4_tiles::fabs_(v[g * kGroupA + i]);
                if (a > amax_g) amax_g = a;
            }
        }
        const float delta = finite ? (amax_g / 127.0F) : 0.0F;
        const float inv_d = (finite && amax_g > 0.0F) ? (127.0F / amax_g) : 0.0F;
        std::int32_t sum_g = 0;
        for (unsigned w = 0U; w < 4U; ++w) {
            int q[8];
            for (unsigned j = 0U; j < 8U; ++j) {
                if (finite && amax_g > 0.0F) {
                    int qi = static_cast<int>(std::nearbyintf(v[g * kGroupA + w * 8U + j] * inv_d));
                    if (qi < -127) qi = -127;
                    if (qi > 127) qi = 127;
                    q[j] = qi;
                } else {
                    q[j] = 0;
                }
                sum_g += q[j];
            }
            const std::int32_t a_even = pack_s8x4(q[0], q[2], q[4], q[6]);
            const std::int32_t a_odd = pack_s8x4(q[1], q[3], q[5], q[7]);
            std::memcpy(out_codes128 + g * kGroupA + w * 8U, &a_even, 4U);
            std::memcpy(out_codes128 + g * kGroupA + w * 8U + 4U, &a_odd, 4U);
        }
        out_deltas4[g] = delta;
        out_sums4[g] = sum_g;
    }
    return finite;
}

// Host exact reference dot matching device W4A8 decode kernels (gemv_w4a8_single / gemv_w4a8_union) bit-for-bit.
[[nodiscard]] inline float dot_w4a8_ref(
    const std::int8_t* act_codes, const float* act_deltas, const std::int32_t* act_sums,
    const std::uint8_t* w_codes, const float* w_steps, unsigned k, unsigned col) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const unsigned blocks = k / kBlock;
    float acc0 = 0.0F, acc1 = 0.0F;
    const auto group_dot = [&](unsigned b, unsigned g) -> float {
        std::int32_t p = 0;
        const std::size_t ag_off = std::size_t{b} * kBlock + std::size_t{g} * kGroupA;
        for (unsigned w = 0U; w < 4U; ++w) {
            std::uint32_t ww = 0U;
            std::int32_t a_even = 0, a_odd = 0;
            std::memcpy(&ww, w_codes + weight_word_byte_offset(col, b, g, w, blocks), 4U);
            std::memcpy(&a_even, act_codes + ag_off + w * 8U, 4U);
            std::memcpy(&a_odd, act_codes + ag_off + w * 8U + 4U, 4U);
            for (unsigned j = 0U; j < 4U; ++j) {
                const int ae = static_cast<std::int8_t>((static_cast<std::uint32_t>(a_even) >> (8U * j)) & 0xFFU);
                const int ao = static_cast<std::int8_t>((static_cast<std::uint32_t>(a_odd) >> (8U * j)) & 0xFFU);
                p += ae * (unpack_s4(ww, 2U * j) + 8) + ao * (unpack_s4(ww, 2U * j + 1U) + 8);
            }
        }
        const std::size_t gi = std::size_t{b} * kGroupsPerBlock + g;
        return static_cast<float>(p - 8 * act_sums[gi]) * act_deltas[gi];
    };
    for (unsigned b = 0U; b < blocks; ++b) {
        const float w_step = w_steps[weight_step_index(col, b, blocks)];
        const float t0 = group_dot(b, 0U);
        const float t1 = group_dot(b, 1U);
        const float t2 = group_dot(b, 2U);
        const float t3 = group_dot(b, 3U);
        acc0 = ::fmaf(t0 + t2, w_step, acc0);
        acc1 = ::fmaf(t1 + t3, w_step, acc1);
    }
    return acc0 + acc1;
}

// --- Resident weight bank & EP2 expert-range sharding helpers ---

struct W4A4Matrix {
    const std::uint8_t* codes = nullptr;  // [E, ntiles, blocks, 4, 16, 16B]
    const float* steps = nullptr;         // [E, ntiles, blocks, 2, 8]
};

struct W4A4ExpertBank {
    W4A4Matrix gate{};
    W4A4Matrix up{};
    W4A4Matrix down{};
    unsigned experts = 0U;
    unsigned hidden = 0U;
    unsigned inter = 0U;
};

// Optional global expert ID interval [first, end) owned by this rank for EP2 / expert-range sharding.
// When inactive (default `{0, 0, 0}`), all experts [0, bank.experts) are owned and single-node / TP2
// paths execute bit-identically untouched. When active, `bank.experts == (end - first)` holds only the
// rank-local expert slice, routes carry global IDs in [0, total_experts), peer-owned slots are skipped
// without touching unowned weights or stale peer intermediates, and rank-local plan entries index the
// sharded bank in [0, end - first).
struct ExpertRange {
    unsigned first = 0U;
    unsigned end = 0U;
    unsigned total_experts = 0U;

    [[nodiscard]] STRIX_G128_W4A4_HD constexpr bool active() const noexcept {
        return first != 0U || end != 0U || total_experts != 0U;
    }

    [[nodiscard]] STRIX_G128_W4A4_HD constexpr unsigned local_experts() const noexcept {
        return end > first ? (end - first) : 0U;
    }

    [[nodiscard]] STRIX_G128_W4A4_HD constexpr bool valid_for(unsigned bank_experts) const noexcept {
        if (!active()) return true;
        return total_experts > 0U && first < end && end <= total_experts && (end - first) == bank_experts;
    }
};

struct ExpertRangeBytes {
    std::size_t gate_codes = 0U;
    std::size_t gate_steps = 0U;
    std::size_t up_codes = 0U;
    std::size_t up_steps = 0U;
    std::size_t down_codes = 0U;
    std::size_t down_steps = 0U;
    std::size_t total_bytes = 0U;
};

[[nodiscard]] STRIX_G128_W4A4_HD constexpr ExpertRangeBytes expert_range_bytes(
    unsigned expert_count, unsigned hidden, unsigned inter) noexcept {
    ExpertRangeBytes b{};
    b.gate_codes = std::size_t{expert_count} * matrix_code_bytes(inter, hidden);
    b.gate_steps = std::size_t{expert_count} * matrix_step_bytes(inter, hidden);
    b.up_codes = b.gate_codes;
    b.up_steps = b.gate_steps;
    b.down_codes = std::size_t{expert_count} * matrix_code_bytes(hidden, inter);
    b.down_steps = std::size_t{expert_count} * matrix_step_bytes(hidden, inter);
    b.total_bytes = b.gate_codes + b.gate_steps + b.up_codes + b.up_steps + b.down_codes + b.down_steps;
    return b;
}

// Returns true iff an expert bank with `total_experts` of shape `(hidden, inter)` can be sharded to the
// contiguous expert range `[expert_first, expert_first + expert_count)` (overflow-safe).
[[nodiscard]] STRIX_G128_W4A4_HD constexpr bool supported_ep2_shard(
    unsigned total_experts, unsigned hidden, unsigned inter,
    unsigned expert_first, unsigned expert_count) noexcept {
    return supported_shape(hidden, inter) &&
           total_experts > 0U &&
           expert_count > 0U &&
           expert_first <= total_experts &&
           expert_count <= (total_experts - expert_first);
}

[[nodiscard]] STRIX_G128_W4A4_HD constexpr bool supported_ep2_shard(
    const W4A4ExpertBank& bank, unsigned expert_first, unsigned expert_count) noexcept {
    return bank.gate.codes != nullptr && bank.gate.steps != nullptr &&
           bank.up.codes != nullptr && bank.up.steps != nullptr &&
           bank.down.codes != nullptr && bank.down.steps != nullptr &&
           supported_ep2_shard(bank.experts, bank.hidden, bank.inter, expert_first, expert_count);
}

// Advances a W4A4Matrix pointer pair to expert `expert_first` within an `[E, n, k]` expert matrix.
[[nodiscard]] STRIX_G128_W4A4_HD constexpr W4A4Matrix slice_matrix_expert_range(
    const W4A4Matrix& m, unsigned n, unsigned k, unsigned expert_first) noexcept {
    return W4A4Matrix{
        m.codes ? (m.codes + std::size_t{expert_first} * matrix_code_bytes(n, k)) : nullptr,
        m.steps ? (m.steps + std::size_t{expert_first} * matrix_step_count(n, k)) : nullptr,
    };
}

// Returns a zero-copy view over experts `[expert_first, expert_first + expert_count)` inside `bank`, or an
// empty bank (`experts == 0`, nullptrs) if the bank or range is invalid. Callers that want to reclaim
// unowned expert RAM (e.g. -36.75 GiB/node under STRIX_HY4_TP_EP2=1) should copy the slice via
// `enqueue_copy_matrix_expert_range` / `enqueue_copy_expert_range` and free the full source buffers.
[[nodiscard]] STRIX_G128_W4A4_HD constexpr W4A4ExpertBank shard_expert_range(
    const W4A4ExpertBank& bank, unsigned expert_first, unsigned expert_count) noexcept {
    if (!supported_ep2_shard(bank, expert_first, expert_count)) return W4A4ExpertBank{};
    return W4A4ExpertBank{
        slice_matrix_expert_range(bank.gate, bank.inter, bank.hidden, expert_first),
        slice_matrix_expert_range(bank.up, bank.inter, bank.hidden, expert_first),
        slice_matrix_expert_range(bank.down, bank.hidden, bank.inter, expert_first),
        expert_count,
        bank.hidden,
        bank.inter,
    };
}

#if defined(__HIPCC__)

// --- Device structures & kernels ---

struct CsrView {
    const unsigned* summary = nullptr;  // summary[2] = num_batches
    const unsigned* rows = nullptr;     // [assignments] -> prompt row index
    const unsigned* slots = nullptr;    // [assignments] -> top-k slot index
    const unsigned* experts = nullptr;  // [num_batches] -> expert id
    const unsigned* begins = nullptr;   // [num_batches + 1] -> assignment range [begins[b], begins[b+1])
};

struct ActImage {
    std::uint8_t* codes = nullptr;  // [rows, k / 2]
    std::uint32_t* u = nullptr;     // [rows, k / 128]
    float* base = nullptr;          // [rows, k / 128]
};

struct ActImageA8 {
    std::int8_t* codes = nullptr;   // [rows, k] even/odd packed int8 (8B per 8 elements)
    float* deltas = nullptr;        // [rows, k / 32] per-32-group FP32 scale
    std::int32_t* sums = nullptr;   // [rows, k / 32] per-32-group int32 code sum
};

namespace detail {

using I2 = int __attribute__((ext_vector_type(2)));
using I4 = int __attribute__((ext_vector_type(4)));
using I8 = int __attribute__((ext_vector_type(8)));
using F4 = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float fmax_no_nan(float a, float b) noexcept {
    return b > a ? b : a;
}

template <bool NonTemporal, class T>
__device__ __forceinline__ T load_vec(const T* p) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (NonTemporal) return __builtin_nontemporal_load(p);
#endif
    return *p;
}

// --- 1. GPU weight converter: native 68B/group int4_g128 -> tile-block contiguous fwht128 iu4 ---
// Grid: (n / 16, k / 128, experts), Block: 256 threads = 16 half-waves (1 half-wave per column in N-tile).
// Bit-identical to convert_int4_g128_matrix_host for amax, mse_clip, and mse_s16!
template <int Lo>
__global__ __launch_bounds__(256) void convert_int4_g128_to_w4a4_kernel(
    const std::uint8_t* __restrict__ src_g128,
    unsigned n, unsigned k,
    rot::WeightRule rule,
    std::uint8_t* __restrict__ dst_codes,
    float* __restrict__ dst_steps) {
#pragma clang fp contract(off)
    constexpr unsigned kPitch = kBlock + 4U;
    constexpr unsigned kMaxCand = rot::weight_candidates(rot::WeightRule::mse_s16);
    __shared__ __attribute__((aligned(16))) float tile[16U * kPitch];
    __shared__ float amaxs[16];
    __shared__ float errs[16U * kMaxCand];

    const unsigned nt = blockIdx.x;
    const unsigned b = blockIdx.y;
    const unsigned e = blockIdx.z;
    const unsigned blocks = k / kBlock;
    const unsigned half = threadIdx.x >> 4U;  // 0..15 (column within N-tile)
    const unsigned sub = threadIdx.x & 15U;   // 0..15 (8 elements: sub*8 .. sub*8+7)
    const unsigned col = nt * kTileCols + half;

    // Decode 8 consecutive offset-8 nibbles from native 68B int4_g128 block.
    const std::size_t src_row_stride = static_cast<std::size_t>(blocks) * g128::kRowBlockBytes;
    const std::uint8_t* blk =
        src_g128 + (static_cast<std::size_t>(e) * n + col) * src_row_stride + static_cast<std::size_t>(b) * g128::kRowBlockBytes;
    float scale = 0.0F;
    std::uint32_t word = 0U;
    __builtin_memcpy(&scale, blk, sizeof(scale));
    __builtin_memcpy(&word, blk + 4U + sub * 4U, sizeof(word));

    float v[8];
#pragma unroll
    for (unsigned j = 0U; j < 8U; ++j) {
        v[j] = static_cast<float>(g128::decode_nibble(word, j)) * scale;
    }

    // Orthonormal FWHT-128 across the 16-lane half-wave (bitwise identical to a4_tiles::fwht128).
    ::strix::core::a4_tiles::Emu<32U, true>::fwht(v);

    // Block amax across the 16-lane half-wave.
    float amax = 0.0F;
#pragma unroll
    for (unsigned j = 0U; j < 8U; ++j) {
        amax = fmax_no_nan(amax, ::strix::core::a4_tiles::fabs_(v[j]));
    }
#pragma unroll
    for (int d = 1; d < 16; d *= 2) {
        amax = fmax_no_nan(amax, __shfl_xor(amax, d, 32));
    }

    float step = ::strix::core::integer_math::a4_step_f(amax);
    if (rule != rot::WeightRule::amax) {
        float4* row = reinterpret_cast<float4*>(tile + half * kPitch + sub * 8U);
        row[0] = make_float4(v[0], v[1], v[2], v[3]);
        row[1] = make_float4(v[4], v[5], v[6], v[7]);
        if (sub == 0U) amaxs[half] = amax;
        __syncthreads();
        const unsigned cands = rot::weight_candidates(rule);
        for (unsigned q = threadIdx.x; q < 16U * cands; q += 256U) {
            const unsigned blk_id = q / cands;
            const float s = rot::weight_candidate(amaxs[blk_id], q - blk_id * cands, rule);
            errs[q] = rot::candidate_error(tile + blk_id * kPitch, s, rule);
        }
        __syncthreads();
        if (sub == 0U) amaxs[half] = rot::pick_step(amax, errs + half * cands, rule);
        __syncthreads();
        step = amaxs[half];
    }

    // Encode 8 codes into 1 uint32 word and write to tile-block layout [E, nt, b, g, half, w].
    int c[8];
    ::strix::core::integer_math::a4_codes_f<Lo>(v, step, c);
    const std::uint32_t packed = pack_s4x8(c);

    const std::size_t code_exp = matrix_code_bytes(n, k);
    const std::size_t step_exp = matrix_step_count(n, k);
    const unsigned g = sub >> 2U;
    const unsigned w = sub & 3U;
    *reinterpret_cast<std::uint32_t*>(
        dst_codes + std::size_t{e} * code_exp + weight_word_byte_offset(col, b, g, w, blocks)) = packed;
    if (sub == 0U) {
        dst_steps[std::size_t{e} * step_exp + weight_step_index(col, b, blocks)] = step;
    }
}

// --- 2. Prompt activation quantizer: BF16 or FP32 [R, L] -> per-128-block fwht128 iu4 ---
// Grid: ((R * (L / 128) + 15) / 16), Block: 256 threads = 16 half-waves (1 half-wave per (row, block)).
// Zero LDS, zero __syncthreads(), 100% register-resident!
template <bool InputBf16>
__global__ __launch_bounds__(256) void quantise_input_fwht128_kernel(
    const void* __restrict__ input,
    std::size_t input_row_stride_bytes,
    unsigned rows,
    unsigned hidden,
    ActImage out,
    unsigned* __restrict__ status) {
#pragma clang fp contract(off)
    const unsigned blocks = hidden / kBlock;
    const std::size_t total_blocks = std::size_t{rows} * blocks;
    const std::size_t blk_idx = std::size_t{blockIdx.x} * 16U + (threadIdx.x >> 4U);
    const unsigned sub = threadIdx.x & 15U;
    const bool live = blk_idx < total_blocks;

    const unsigned r = live ? static_cast<unsigned>(blk_idx / blocks) : 0U;
    const unsigned b = live ? static_cast<unsigned>(blk_idx % blocks) : 0U;

    float v[8];
    if (live) {
        const auto* row_bytes = static_cast<const std::uint8_t*>(input) + std::size_t{r} * input_row_stride_bytes;
        const unsigned k0 = b * kBlock + sub * 8U;
        if constexpr (InputBf16) {
            const uint4 raw = *reinterpret_cast<const uint4*>(row_bytes + std::size_t{k0} * 2U);
            v[0] = __uint_as_float((raw.x & 0xFFFFU) << 16U);
            v[1] = __uint_as_float(raw.x & 0xFFFF0000U);
            v[2] = __uint_as_float((raw.y & 0xFFFFU) << 16U);
            v[3] = __uint_as_float(raw.y & 0xFFFF0000U);
            v[4] = __uint_as_float((raw.z & 0xFFFFU) << 16U);
            v[5] = __uint_as_float(raw.z & 0xFFFF0000U);
            v[6] = __uint_as_float((raw.w & 0xFFFFU) << 16U);
            v[7] = __uint_as_float(raw.w & 0xFFFF0000U);
        } else {
            const float4* p = reinterpret_cast<const float4*>(row_bytes + std::size_t{k0} * 4U);
            const float4 lo = p[0], hi = p[1];
            v[0] = lo.x; v[1] = lo.y; v[2] = lo.z; v[3] = lo.w;
            v[4] = hi.x; v[5] = hi.y; v[6] = hi.z; v[7] = hi.w;
        }
    } else {
#pragma unroll
        for (unsigned j = 0U; j < 8U; ++j) v[j] = 0.0F;
    }

    // All 32 lanes of every wave stay active during DPP fwht and shuffles.
    ::strix::core::a4_tiles::Emu<32U, true>::fwht(v);

    float amax_b = 0.0F;
    float bad = 0.0F;
    unsigned bad_k = 0xFFFFFFFFU;
#pragma unroll
    for (unsigned j = 0U; j < 8U; ++j) {
        const float a = ::strix::core::a4_tiles::fabs_(v[j]);
        if (!(a <= 3.402823466e38F)) {
            const unsigned k = sub * 8U + j;
            if (k < bad_k) { bad_k = k; bad = v[j]; }
        } else {
            amax_b = fmax_no_nan(amax_b, a);
        }
    }
#pragma unroll
    for (int d = 1; d < 16; d *= 2) {
        amax_b = fmax_no_nan(amax_b, __shfl_xor(amax_b, d, 32));
        const unsigned ok = static_cast<unsigned>(__shfl_xor(static_cast<int>(bad_k), d, 32));
        const float ov = __shfl_xor(bad, d, 32);
        if (ok < bad_k) { bad_k = ok; bad = ov; }
    }
    const bool finite = (bad_k == 0xFFFFFFFFU);
    const float base = finite ? amax_b / (7.0F * static_cast<float>(rot::kUMax)) : bad;
    const bool coded = finite && base > 0.0F;

    // Group-32 amax across 4 lanes (sub & 3).
    float amax_g = 0.0F;
#pragma unroll
    for (unsigned j = 0U; j < 8U; ++j) {
        amax_g = fmax_no_nan(amax_g, ::strix::core::a4_tiles::fabs_(v[j]));
    }
    amax_g = fmax_no_nan(amax_g, __shfl_xor(amax_g, 1, 32));
    amax_g = fmax_no_nan(amax_g, __shfl_xor(amax_g, 2, 32));

    int ug = 1;
    if (coded && amax_g > 0.0F) {
        const float q = amax_g / (7.0F * base);
        ug = q >= static_cast<float>(rot::kUMax) ? rot::kUMax : static_cast<int>(::ceilf(q));
        if (ug < 1) ug = 1;
    }
    const float step = base * static_cast<float>(ug);
    int c[8];
    if (coded) {
        ::strix::core::integer_math::a4_codes_f<-7>(v, step, c);
    } else {
#pragma unroll
        for (unsigned j = 0U; j < 8U; ++j) c[j] = 0;
    }
    const std::uint32_t packed = pack_s4x8(c);

    const unsigned hb = (threadIdx.x & 31U) & 16U;
    const std::uint32_t uw =
        static_cast<std::uint32_t>(__shfl(ug, static_cast<int>(hb), 32)) |
        (static_cast<std::uint32_t>(__shfl(ug, static_cast<int>(hb + 4U), 32)) << 8U) |
        (static_cast<std::uint32_t>(__shfl(ug, static_cast<int>(hb + 8U), 32)) << 16U) |
        (static_cast<std::uint32_t>(__shfl(ug, static_cast<int>(hb + 12U), 32)) << 24U);

    if (live) {
        *reinterpret_cast<std::uint32_t*>(
            out.codes + std::size_t{r} * (hidden / 2U) + std::size_t{b} * 64U + sub * 4U) = packed;
        if (sub == 0U) {
            const std::size_t idx = std::size_t{r} * blocks + b;
            out.u[idx] = uw;
            out.base[idx] = base;
            if (!finite && status) atomicOr(status + r, kNonFiniteFlag);
        }
    }
}

// --- 3. 8-Block (3-WG/WGP Default) / 12-Block (1-Phase) / 6-Block (<=32 KiB) 64-Row LDS Stage & IU4 Inner Loop ---
// kBatchCap = 64 vs 128 hardware limit study on gfx1151 (64 KiB/CU, 128 KiB/WGP, 1536 VGPRs/SIMD, 24-VGPR gran):
//   - kBatchCap = 64, PhaseBlocks = 8 (default 2-phase K = 1536 [8+4], <=120 VGPRs, 0 spills, 0-ULP identical):
//       stage  =  8 * 64 * 72 = 36,864 B (36.00 KiB: a=32,768 B, u=2,048 B, base=2,048 B)
//       project total (full 32-row epilogue=33,792 B) = 36,864 + 256 = 37,120 B (36.25 KiB -> 3 CTAs/WGP = 12 w/SIMD)
//       down    total (st=20,480 B)                   = 36,864 + 512 = 37,376 B (36.50 KiB -> 3 CTAs/WGP = 12 w/SIMD)
//       hipcc gfx1151 w/ amdgpu_waves_per_eu(12,16): project=120 VGPRs, down=114 VGPRs, 0 VGPR/SGPR spills, 0 B scratch
//       (3 * 37,376 B = 112,128 B <= 131,072 B WGP LDS; 120 VGPRs * 12 w/SIMD = 1,440 <= 1,536 -> +50% occupancy vs PB=12).
//   - kBatchCap = 64, PhaseBlocks = 12 (opt-in 1-phase K = 1536, 0 mid-K __syncthreads()):
//       stage  = 12 * 64 * 72 = 55,296 B (54.00 KiB: a=49,152 B, u=3,072 B, base=3,072 B)
//       project total = 55,296 + 256 (row_of[64])             = 55,552 B (54.25 KiB <= 65,536 B, 1 CTA/CU, 2 CTAs/WGP)
//       down    total = 55,296 + 512 (row_of[64]+slot_of[64]) = 55,808 B (54.50 KiB <= 65,536 B, 1 CTA/CU, 2 CTAs/WGP)
//       hipcc gfx1151: project=128 VGPRs, down=125 VGPRs, 0 VGPR spills, 0 B scratch (private_segment_fixed_size = 0).
//   - kBatchCap = 64, PhaseBlocks = 6 (opt-in 2-phase K = 1536, <=32 KiB LDS, 16-row epilogue):
//       stage  =  6 * 64 * 72 = 27,648 B (27.00 KiB: a=24,576 B, u=1,536 B, base=1,536 B)
//       project total (16-row epilogue tile=16,896 B) = 27,648 + 256 = 27,904 B (27.25 KiB <= 32,768 B)
//       down    total (st=20,480 B)                   = 27,648 + 512 = 28,160 B (27.50 KiB <= 32,768 B)
//       Crossing <= 96 VGPRs (4 CTAs/WGP = 16 w/SIMD) either spills (56-128 B/lane) or reloads w 4x/block (+21% slower);
//       at <= 120 VGPRs (3 CTAs/WGP), PB=6 still loses to PB=8 because kEpRows=16 idles half the CTA in the epilogue.
//   - kBatchCap = 128, PhaseBlocks = 12 / 6: exceeds 64 KiB LDS/CU or spills 272-560 B/lane (kBatchCap = 64 is the ceiling).

template <unsigned PhaseBlocks>
struct WmmaRowsStage64Iu4 {
    I4 a[PhaseBlocks][kGroupsPerBlock][4U][16U];
    std::uint32_t u[PhaseBlocks][4U][16U];
    float base[PhaseBlocks][4U][16U];
};

static_assert(sizeof(WmmaRowsStage64Iu4<kPhaseBlocks>) == 36864U);
static_assert(sizeof(WmmaRowsStage64Iu4<kPhaseBlocks>) == wmma_stage_lds_bytes(kPhaseBlocks, kBatchCap));
static_assert(sizeof(WmmaRowsStage64Iu4<kPhaseBlocksFull>) == 55296U);
static_assert(sizeof(WmmaRowsStage64Iu4<kPhaseBlocksFull>) == wmma_stage_lds_bytes(kPhaseBlocksFull, kBatchCap));
static_assert(sizeof(WmmaRowsStage64Iu4<kPhaseBlocksCompact>) == 27648U);
static_assert(sizeof(WmmaRowsStage64Iu4<kPhaseBlocksCompact>) == wmma_stage_lds_bytes(kPhaseBlocksCompact, kBatchCap));

template <unsigned PhaseBlocks, class CodesRow, class URow, class BaseRow>
__device__ __forceinline__ void stage_rows64_iu4(
    WmmaRowsStage64Iu4<PhaseBlocks>& s,
    unsigned count,
    unsigned sub_batches,
    unsigned phase_blocks,
    unsigned threads,
    const CodesRow& codes_row,
    const URow& u_row,
    const BaseRow& base_row) {
    const unsigned staged_rows = sub_batches * 16U;
    const unsigned groups_total = phase_blocks * kGroupsPerBlock;
    for (unsigned item = threadIdx.x; item < staged_rows * groups_total; item += threads) {
        const unsigned row_idx = item / groups_total;
        const unsigned bg = item % groups_total;
        const unsigned lb = bg >> 2U;
        const unsigned g = bg & 3U;
        const unsigned sb = row_idx >> 4U;
        const unsigned l16 = row_idx & 15U;
        I4 v{0, 0, 0, 0};
        if (row_idx < count) {
            v = *reinterpret_cast<const I4*>(codes_row(row_idx) + std::size_t{bg} * 16U);
        }
        s.a[lb][g][sb][l16] = v;
    }
    for (unsigned item = threadIdx.x; item < staged_rows * phase_blocks; item += threads) {
        const unsigned row_idx = item / phase_blocks;
        const unsigned lb = item % phase_blocks;
        const unsigned sb = row_idx >> 4U;
        const unsigned l16 = row_idx & 15U;
        std::uint32_t uw = 0x01010101U;
        float bm = 0.0F;
        if (row_idx < count) {
            uw = u_row(row_idx)[lb];
            bm = base_row(row_idx)[lb];
        }
        s.u[lb][sb][l16] = uw;
        s.base[lb][sb][l16] = bm;
    }
}

// Evaluates `phase_blocks` consecutive 128-element blocks for 1 N-tile (16 cols) across 1..4 sub-batches (<= 64 rows).
// Pipelined weight I4 prefetch across groups + blocks, interleaved LDS x prefetch across sub-batches,
// zero weight unpacking, 16-clk v_wmma_i32_16x16x16_iu4, and 1 FP32 convert+mul+fma per 128 elements.
// Reading u from LDS per (g, sb) and deferring w_tile_steps loads past g=0..3 keeps live VGPRs <= 120 (0 spills)
// so PhaseBlocks=8 unlocks 3 WGs/WGP (12 waves/SIMD, +50% occupancy vs PhaseBlocks=12's 2 WGs/WGP) on gfx1151.
template <unsigned PhaseBlocks, bool NtW = false>
__device__ __forceinline__ void iu4_chains_s64_phase(
    const std::uint8_t* __restrict__ w_tile_codes,
    const float* __restrict__ w_tile_steps,
    unsigned b_base,
    unsigned phase_blocks,
    const WmmaRowsStage64Iu4<PhaseBlocks>& s,
    unsigned sub_batches,
    unsigned lane,
    float (&acc)[4][8]) {
    const unsigned l16 = lane & 15U;
    const unsigned h = lane >> 4U;
    const I4* const w_base =
        reinterpret_cast<const I4*>(w_tile_codes + std::size_t{b_base} * 1024U) + l16;
    const F4* const s_base =
        reinterpret_cast<const F4*>(w_tile_steps + std::size_t{b_base} * 16U + h * 8U);

    const auto load_w = [&](unsigned idx_g) __attribute__((always_inline)) {
        return load_vec<NtW>(w_base + std::size_t{idx_g} * 16U);
    };

    constexpr bool kTightRegs = (PhaseBlocks <= kPhaseBlocks);
    const I8 zero{0, 0, 0, 0, 0, 0, 0, 0};
    I4 w_cur = load_w(0U);
    const unsigned total_g = phase_blocks * kGroupsPerBlock;

#pragma unroll 1
    for (unsigned lb = 0U; lb < phase_blocks; ++lb) {
        std::uint32_t ub[4];
        F4 s0_pre{0.0F, 0.0F, 0.0F, 0.0F};
        F4 s1_pre{0.0F, 0.0F, 0.0F, 0.0F};
        if constexpr (!kTightRegs) {
#pragma unroll
            for (unsigned sb = 0U; sb < 4U; ++sb) {
                ub[sb] = (sb < sub_batches) ? s.u[lb][sb][l16] : 0x01010101U;
            }
            const F4* sp_pre = s_base + std::size_t{lb} * 4U;
            s0_pre = load_vec<NtW>(sp_pre);
            s1_pre = load_vec<NtW>(sp_pre + 1U);
        }

        I8 t[4];

#pragma unroll
        for (unsigned g = 0U; g < kGroupsPerBlock; ++g) {
            const unsigned cur_g = lb * kGroupsPerBlock + g;
            I4 w_nxt = w_cur;
            if (cur_g + 1U < total_g) w_nxt = load_w(cur_g + 1U);
            const I2 w0{w_cur[0], w_cur[1]};
            const I2 w1{w_cur[2], w_cur[3]};

            I4 x_cur = s.a[lb][g][0][l16];
#pragma unroll
            for (unsigned sb = 0U; sb < 4U; ++sb) {
                if (sb >= sub_batches) break;
                I4 x_nxt = x_cur;
                if (sb + 1U < sub_batches) x_nxt = s.a[lb][g][sb + 1U][l16];
                const I2 x0{x_cur[0], x_cur[1]};
                const I2 x1{x_cur[2], x_cur[3]};
                I8 c = STRIX_HIP_WMMA_IU4(true, w0, true, x0, zero, false);
                c = STRIX_HIP_WMMA_IU4(true, w1, true, x1, c, false);
                const std::uint32_t uw = kTightRegs ? s.u[lb][sb][l16] : ub[sb];
                const int ug = static_cast<int>((uw >> (8U * g)) & 255U);
#pragma unroll
                for (unsigned e = 0U; e < 8U; ++e) {
                    t[sb][e] = (g == 0U) ? __mul24(ug, c[e]) : (__mul24(ug, c[e]) + t[sb][e]);
                }
                x_cur = x_nxt;
            }
            w_cur = w_nxt;
        }

        F4 s0 = s0_pre;
        F4 s1 = s1_pre;
        if constexpr (kTightRegs) {
            __builtin_amdgcn_sched_barrier(0);
            const F4* sp = s_base + std::size_t{lb} * 4U;
            s0 = load_vec<NtW>(sp);
            s1 = load_vec<NtW>(sp + 1U);
        }

#pragma unroll
        for (unsigned sb = 0U; sb < 4U; ++sb) {
            if (sb >= sub_batches) break;
            const float bm = s.base[lb][sb][l16];
#pragma unroll
            for (unsigned e = 0U; e < 8U; ++e) {
                const float st = static_cast<float>(t[sb][e]) * bm;
                acc[sb][e] = __builtin_fmaf(st, e < 4U ? s0[e] : s1[e - 4U], acc[sb][e]);
            }
        }
    }
}

// --- 4. Project (Gate/Up) 64-Row Kernel with Fused SwiGLU + FWHT-128 + IU4 Quantize ---
// Waves = 16 -> 8 gate waves + 8 up waves -> Outs = 128 output columns = EXACTLY ONE fwht128 block per CTA!
// Grid: x = outputs / 128, y = num_batches (all 12 output blocks of one CSR batch share prompt rows in MALL).
// PhaseBlocks =  8 (default, 36.25 KiB LDS, 32-row epilogue, <=120 VGPRs, 0 spills -> 3 WGs/WGP = 12 w/SIMD),
// PhaseBlocks = 12 (1-phase, 54.25 KiB LDS, 32-row epilogue, waves_per_eu(8,8) -> 2 WGs/WGP = 8 w/SIMD), or
// PhaseBlocks =  6 (compact, 27.25 KiB LDS <= 32 KiB, 16-row epilogue, <=120 VGPRs -> 3 WGs/WGP = 12 w/SIMD).
template <unsigned Waves = 16U, bool NtW = false, unsigned PhaseBlocks = kPhaseBlocks>
__global__ __launch_bounds__(32U * Waves)
__attribute__((amdgpu_waves_per_eu(PhaseBlocks <= kPhaseBlocks ? 12 : 8, PhaseBlocks <= kPhaseBlocks ? 16 : 8)))
void project_prefill_w4a4_stage64(
    W4A4Matrix gate,
    W4A4Matrix up,
    ActImage tok_act,
    ActImage inner_act,
    CsrView csr,
    unsigned hidden,
    unsigned outputs,
    float swiglu_limit,
    unsigned* __restrict__ status) {
#pragma clang fp contract(off)
    static_assert(Waves == 16U, "project_prefill_w4a4_stage64 uses 16 waves = 128 outputs = 1 fwht128 block");
    static_assert(supported_phase_blocks(PhaseBlocks), "project_prefill_w4a4_stage64 supports PhaseBlocks in {8, 12, 6}");
    constexpr unsigned kOuts = 8U * Waves;       // 128
    constexpr unsigned kTileStride = kOuts + 4U; // 132 (padded for bank-conflict-free float4 reads)
    constexpr unsigned kEpRows = wmma_project_epilogue_rows(PhaseBlocks);  // 32 (PB=8,12) or 16 (PB=6)
    const unsigned bx = blockIdx.y;
    const unsigned by = blockIdx.x;
    if (bx >= csr.summary[2]) return;
    const unsigned batch_begin = csr.begins[bx];
    const unsigned count = csr.begins[bx + 1U] - batch_begin;
    if (count == 0U || count > kBatchCap) return;
    const unsigned expert = csr.experts[bx];
    const unsigned sub_batches = (count + 15U) >> 4U;

    __shared__ union {
        WmmaRowsStage64Iu4<PhaseBlocks> s;
        float tile[2U][kEpRows][kTileStride];  // 33,792 B (kEpRows=32) or 16,896 B (kEpRows=16) <= sizeof(s)
    } lds;
    __shared__ unsigned row_of[kBatchCap];
    static_assert(sizeof(lds) + sizeof(row_of) == wmma_project_lds_bytes(PhaseBlocks));

    if (threadIdx.x < count) {
        row_of[threadIdx.x] = csr.rows[batch_begin + threadIdx.x];
    }
    __syncthreads();

    const unsigned lane = threadIdx.x & 31U;
    const unsigned wave = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x >> 5U)));
    const unsigned m = wave & 1U;   // 0 = gate, 1 = up
    const unsigned t = wave >> 1U;  // 0..7 N-tile within the 128-col block

    const unsigned blocks = hidden / kBlock;
    const unsigned ntiles = outputs / kTileCols;
    const unsigned nt = by * (kOuts / kTileCols) + t;
    const W4A4Matrix& wm = (m == 0U) ? gate : up;
    const std::size_t tile_idx = (std::size_t{expert} * ntiles + nt) * blocks;
    const std::uint8_t* w_tile_codes = wm.codes + tile_idx * 1024U;
    const float* w_tile_steps = wm.steps + tile_idx * 16U;

    float acc[4][8];
#pragma unroll
    for (unsigned sb = 0U; sb < 4U; ++sb)
#pragma unroll
        for (unsigned e = 0U; e < 8U; ++e) acc[sb][e] = 0.0F;

    const std::size_t row_code_stride = hidden / 2U;
#pragma unroll 1
    for (unsigned b0 = 0U; b0 < blocks; b0 += PhaseBlocks) {
        if (b0 != 0U) __syncthreads();
        const unsigned phase_blocks = (blocks - b0 < PhaseBlocks) ? (blocks - b0) : PhaseBlocks;
        stage_rows64_iu4<PhaseBlocks>(
            lds.s, count, sub_batches, phase_blocks, 32U * Waves,
            [&](unsigned a) { return tok_act.codes + std::size_t{row_of[a]} * row_code_stride + std::size_t{b0} * 64U; },
            [&](unsigned a) { return tok_act.u + std::size_t{row_of[a]} * blocks + b0; },
            [&](unsigned a) { return tok_act.base + std::size_t{row_of[a]} * blocks + b0; });
        __syncthreads();
        iu4_chains_s64_phase<PhaseBlocks, NtW>(
            w_tile_codes, w_tile_steps, b0, phase_blocks, lds.s, sub_batches, lane, acc);
    }

    // Fused epilogue: 2 halves of 32 rows (PB=8/12, 32 half-waves) or up to 4 quarters of 16 rows
    // (PB=6, 16 half-waves in waves 0..7 so lds.tile fits in 16.5 KiB -> total LDS 27.25 KiB <= 32 KiB).
    // Every row is independent -> 0-ULP bit-identical across PhaseBlocks in {8, 12, 6}!
    const unsigned l16 = lane & 15U;
    const unsigned h = lane >> 4U;
    const unsigned half_id = (wave << 1U) | h;   // 0..31 (row within epilogue slice)
    const unsigned sub = l16;                    // 0..15 (8 cols: sub*8 .. sub*8+7)
    const unsigned out_blocks = outputs / kBlock;
    const std::size_t inner_code_stride = outputs / 2U;

    const auto finish_epilogue_slice = [&](unsigned ep_first, unsigned ep_count) {
        const bool live = half_id < ep_count;
        float v[8];
        bool local_bad = false;
        if (live) {
            const float4* gp = reinterpret_cast<const float4*>(&lds.tile[0][half_id][sub * 8U]);
            const float4* up_p = reinterpret_cast<const float4*>(&lds.tile[1][half_id][sub * 8U]);
            const float4 g0 = gp[0], g1 = gp[1];
            const float4 u0 = up_p[0], u1 = up_p[1];
            const float g_arr[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
            const float u_arr[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
            for (unsigned j = 0U; j < 8U; ++j) {
                const auto cl = ::strix::moe::swiglu_clamp(g_arr[j], u_arr[j], swiglu_limit);
                const float hv = (cl.gate / (1.0F + expf(-cl.gate))) * cl.up;
                local_bad = local_bad || !isfinite(g_arr[j]) || !isfinite(u_arr[j]) || !isfinite(hv);
                v[j] = hv;
            }
        } else {
#pragma unroll
            for (unsigned j = 0U; j < 8U; ++j) v[j] = 0.0F;
        }

        // Full-wave active FWHT-128 across each 16-lane half-wave.
        ::strix::core::a4_tiles::Emu<32U, true>::fwht(v);

        float amax_b = 0.0F;
        float bad = local_bad ? __int_as_float(0x7FC00000) : 0.0F;
        unsigned bad_k = local_bad ? (sub * 8U) : 0xFFFFFFFFU;
#pragma unroll
        for (unsigned j = 0U; j < 8U; ++j) {
            const float a = ::strix::core::a4_tiles::fabs_(v[j]);
            if (!(a <= 3.402823466e38F)) {
                const unsigned k = sub * 8U + j;
                if (k < bad_k) { bad_k = k; bad = v[j]; }
            } else {
                amax_b = fmax_no_nan(amax_b, a);
            }
        }
#pragma unroll
        for (int d = 1; d < 16; d *= 2) {
            amax_b = fmax_no_nan(amax_b, __shfl_xor(amax_b, d, 32));
            const unsigned ok = static_cast<unsigned>(__shfl_xor(static_cast<int>(bad_k), d, 32));
            const float ov = __shfl_xor(bad, d, 32);
            if (ok < bad_k) { bad_k = ok; bad = ov; }
        }
        const bool finite = (bad_k == 0xFFFFFFFFU);
        const float base = finite ? amax_b / (7.0F * static_cast<float>(rot::kUMax)) : bad;
        const bool coded = finite && base > 0.0F;

        float amax_g = 0.0F;
#pragma unroll
        for (unsigned j = 0U; j < 8U; ++j) {
            amax_g = fmax_no_nan(amax_g, ::strix::core::a4_tiles::fabs_(v[j]));
        }
        amax_g = fmax_no_nan(amax_g, __shfl_xor(amax_g, 1, 32));
        amax_g = fmax_no_nan(amax_g, __shfl_xor(amax_g, 2, 32));

        int ug = 1;
        if (coded && amax_g > 0.0F) {
            const float q = amax_g / (7.0F * base);
            ug = q >= static_cast<float>(rot::kUMax) ? rot::kUMax : static_cast<int>(::ceilf(q));
            if (ug < 1) ug = 1;
        }
        const float step = base * static_cast<float>(ug);
        int c[8];
        if (coded) {
            ::strix::core::integer_math::a4_codes_f<-7>(v, step, c);
        } else {
#pragma unroll
            for (unsigned j = 0U; j < 8U; ++j) c[j] = 0;
        }
        const std::uint32_t packed = pack_s4x8(c);

        const unsigned hb = h << 4U;
        const std::uint32_t uw =
            static_cast<std::uint32_t>(__shfl(ug, static_cast<int>(hb), 32)) |
            (static_cast<std::uint32_t>(__shfl(ug, static_cast<int>(hb + 4U), 32)) << 8U) |
            (static_cast<std::uint32_t>(__shfl(ug, static_cast<int>(hb + 8U), 32)) << 16U) |
            (static_cast<std::uint32_t>(__shfl(ug, static_cast<int>(hb + 12U), 32)) << 24U);

        if (live) {
            const std::size_t assign_idx = std::size_t{batch_begin} + ep_first + half_id;
            *reinterpret_cast<std::uint32_t*>(
                inner_act.codes + assign_idx * inner_code_stride + std::size_t{by} * 64U + sub * 4U) = packed;
            if (sub == 0U) {
                const std::size_t idx = assign_idx * out_blocks + by;
                inner_act.u[idx] = uw;
                inner_act.base[idx] = base;
                if (!finite && status) atomicOr(status + row_of[ep_first + half_id], kNonFiniteFlag);
            }
        }
    };

    if constexpr (kEpRows == 32U) {
        const auto run_epilogue_half = [&](unsigned ep_first, const float (&r0)[8], const float (&r1)[8]) {
            const unsigned ep_rem = count - ep_first;
            const unsigned ep_count = ep_rem < 32U ? ep_rem : 32U;
            __syncthreads();
#pragma unroll
            for (unsigned e = 0U; e < 8U; ++e) {
                if (l16 < ep_count) lds.tile[m][l16][16U * t + 2U * e + h] = r0[e];
                if (16U + l16 < ep_count) lds.tile[m][16U + l16][16U * t + 2U * e + h] = r1[e];
            }
            __syncthreads();
            finish_epilogue_slice(ep_first, ep_count);
        };
        run_epilogue_half(0U, acc[0], acc[1]);
        if (count > 32U) run_epilogue_half(32U, acc[2], acc[3]);
    } else {
        const auto run_epilogue_quarter = [&](unsigned ep_first, const float (&r0)[8]) {
            const unsigned ep_rem = count - ep_first;
            const unsigned ep_count = ep_rem < 16U ? ep_rem : 16U;
            __syncthreads();
#pragma unroll
            for (unsigned e = 0U; e < 8U; ++e) {
                if (l16 < ep_count) lds.tile[m][l16][16U * t + 2U * e + h] = r0[e];
            }
            __syncthreads();
            if (wave < 8U) finish_epilogue_slice(ep_first, ep_count);
        };
        run_epilogue_quarter(0U, acc[0]);
        if (count > 16U) run_epilogue_quarter(16U, acc[1]);
        if (count > 32U) run_epilogue_quarter(32U, acc[2]);
        if (count > 48U) run_epilogue_quarter(48U, acc[3]);
    }
}

// --- 5. Down 64-Row Kernel with Coalesced Wave-Private LDS Store Epilogue ---
// Waves = 16 -> 16 waves = 256 hidden output columns per CTA (handles any hidden % 128 == 0 via live_wave guard).
// Reads sequential CSR-ordered inner_act (resident in 32 MiB MALL!) and writes rawdots in FP32 or compact BF16.
// PhaseBlocks =  8 (default, 36.50 KiB LDS, <=114 VGPRs, 0 spills -> 3 WGs/WGP = 12 w/SIMD),
// PhaseBlocks = 12 (1-phase, 54.50 KiB LDS, waves_per_eu(8,8) -> 2 WGs/WGP = 8 w/SIMD), or
// PhaseBlocks =  6 (compact, 27.50 KiB LDS <= 32 KiB, <=114 VGPRs -> 3 WGs/WGP = 12 w/SIMD).
template <unsigned Waves = 16U, bool CompactBf16 = true, bool NtW = false, unsigned PhaseBlocks = kPhaseBlocks>
__global__ __launch_bounds__(32U * Waves)
__attribute__((amdgpu_waves_per_eu(PhaseBlocks <= kPhaseBlocks ? 12 : 8, PhaseBlocks <= kPhaseBlocks ? 16 : 8)))
void down_prefill_w4a4_stage64(
    W4A4Matrix down,
    ActImage inner_act,
    CsrView csr,
    void* __restrict__ rawdots_base,
    std::size_t rawdots_row_stride_bytes,
    unsigned hidden,
    unsigned width) {
#pragma clang fp contract(off)
    static_assert(supported_phase_blocks(PhaseBlocks), "down_prefill_w4a4_stage64 supports PhaseBlocks in {8, 12, 6}");
    constexpr unsigned kDownStageStride = 20U;    // 16 cols + 4 pad floats per wave-private 16x16 staging tile
    const unsigned bx = blockIdx.y;
    const unsigned by = blockIdx.x;
    if (bx >= csr.summary[2]) return;
    const unsigned batch_begin = csr.begins[bx];
    const unsigned count = csr.begins[bx + 1U] - batch_begin;
    if (count == 0U || count > kBatchCap) return;
    const unsigned expert = csr.experts[bx];
    const unsigned sub_batches = (count + 15U) >> 4U;

    __shared__ union {
        WmmaRowsStage64Iu4<PhaseBlocks> s;
        float st[Waves][16U][kDownStageStride];  // 16 * 16 * 20 * 4 = 20,480 B <= 27,648 B <= 36,864 B <= 55,296 B
    } lds;
    __shared__ unsigned row_of[kBatchCap], slot_of[kBatchCap];
    static_assert(sizeof(lds) + sizeof(row_of) + sizeof(slot_of) == wmma_down_lds_bytes(PhaseBlocks));

    if (threadIdx.x < count) {
        row_of[threadIdx.x] = csr.rows[batch_begin + threadIdx.x];
        slot_of[threadIdx.x] = csr.slots[batch_begin + threadIdx.x];
    }
    __syncthreads();

    const unsigned lane = threadIdx.x & 31U;
    const unsigned wave = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x >> 5U)));

    const unsigned blocks = width / kBlock;
    const unsigned ntiles = hidden / kTileCols;
    const unsigned nt = by * Waves + wave;
    const bool live_wave = nt < ntiles;
    const unsigned nt_clamped = live_wave ? nt : (ntiles - 1U);
    const std::size_t tile_idx = (std::size_t{expert} * ntiles + nt_clamped) * blocks;
    const std::uint8_t* w_tile_codes = down.codes + tile_idx * 1024U;
    const float* w_tile_steps = down.steps + tile_idx * 16U;

    float acc[4][8];
#pragma unroll
    for (unsigned sb = 0U; sb < 4U; ++sb)
#pragma unroll
        for (unsigned e = 0U; e < 8U; ++e) acc[sb][e] = 0.0F;

    const std::size_t inner_code_stride = width / 2U;
#pragma unroll 1
    for (unsigned b0 = 0U; b0 < blocks; b0 += PhaseBlocks) {
        if (b0 != 0U) __syncthreads();
        const unsigned phase_blocks = (blocks - b0 < PhaseBlocks) ? (blocks - b0) : PhaseBlocks;
        stage_rows64_iu4<PhaseBlocks>(
            lds.s, count, sub_batches, phase_blocks, 32U * Waves,
            [&](unsigned a) {
                return inner_act.codes + std::size_t{batch_begin + a} * inner_code_stride + std::size_t{b0} * 64U;
            },
            [&](unsigned a) { return inner_act.u + std::size_t{batch_begin + a} * blocks + b0; },
            [&](unsigned a) { return inner_act.base + std::size_t{batch_begin + a} * blocks + b0; });
        __syncthreads();
        if (live_wave) {
            iu4_chains_s64_phase<PhaseBlocks, NtW>(
                w_tile_codes, w_tile_steps, b0, phase_blocks, lds.s, sub_batches, lane, acc);
        }
    }

    // All waves finish reading lds.s before reusing union LDS for coalesced wave-private epilogue stores.
    __syncthreads();
    if (!live_wave) return;

    const unsigned l16 = lane & 15U;
    const unsigned h = lane >> 4U;
    const unsigned col_base = nt * kTileCols;
    float (*const st)[kDownStageStride] = lds.st[wave];

#pragma unroll
    for (unsigned sb = 0U; sb < 4U; ++sb) {
        if (sb >= sub_batches) break;
        const unsigned sb_first = sb * 16U;
#pragma unroll
        for (unsigned e = 0U; e < 8U; ++e) {
            st[l16][2U * e + h] = acc[sb][e];
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");

        if constexpr (CompactBf16) {
            // 2 lanes per row (16 rows in 1 iteration): each lane packs 8 BF16 values -> 1x 16B coalesced store!
            const unsigned r_in_sb = lane >> 1U;
            const unsigned half8 = lane & 1U;
            const unsigned a = sb_first + r_in_sb;
            if (a < count) {
                const float4* sp = reinterpret_cast<const float4*>(&st[r_in_sb][half8 * 8U]);
                const float4 v0 = sp[0], v1 = sp[1];
                const auto pack2 = [](float a0, float a1) -> std::uint32_t {
                    const std::uint16_t b0 = ::strix::moe_route_bf16_bits(__float_as_uint(a0));
                    const std::uint16_t b1 = ::strix::moe_route_bf16_bits(__float_as_uint(a1));
                    return static_cast<std::uint32_t>(b0) | (static_cast<std::uint32_t>(b1) << 16U);
                };
                const uint4 packed = make_uint4(
                    pack2(v0.x, v0.y), pack2(v0.z, v0.w), pack2(v1.x, v1.y), pack2(v1.z, v1.w));
                auto* dst_row = static_cast<std::uint8_t*>(rawdots_base) +
                                std::size_t{row_of[a]} * rawdots_row_stride_bytes;
                auto* dst_u16 = reinterpret_cast<std::uint16_t*>(dst_row) +
                                std::size_t{slot_of[a]} * hidden + col_base + half8 * 8U;
                *reinterpret_cast<uint4*>(dst_u16) = packed;
            }
        } else {
            // 4 lanes per row (8 rows x 2 iterations): each lane writes 1x float4 (16B coalesced store)!
#pragma unroll
            for (unsigned it = 0U; it < 2U; ++it) {
                const unsigned r_in_sb = it * 8U + (lane >> 2U);
                const unsigned ch = lane & 3U;
                const unsigned a = sb_first + r_in_sb;
                if (a < count) {
                    const float4 v = *reinterpret_cast<const float4*>(&st[r_in_sb][ch * 4U]);
                    auto* dst_row = static_cast<std::uint8_t*>(rawdots_base) +
                                    std::size_t{row_of[a]} * rawdots_row_stride_bytes;
                    auto* dst_f32 = reinterpret_cast<float*>(dst_row) +
                                    std::size_t{slot_of[a]} * hidden + col_base + ch * 4U;
                    *reinterpret_cast<float4*>(dst_f32) = v;
                }
            }
        }
        if (sb + 1U < sub_batches) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
        }
    }
}

// --- 6. Direct W4A8 Decode & Verify Kernels on Resident W4A4ExpertBank (0 B extra UMA) ---
// Quantizes FP32 activations via orthonormal fwht128 + per-32-group symmetric int8 (even/odd packed)
// and computes exact int32 v_dot4_i32_iu8 dots directly against the tile-block contiguous W4A4Matrix.
// Both R=1 (single) and R>=2 (union) execute the exact same accumulation & half-wave reduction order (0-ULP parity).

__device__ __forceinline__ void quantise_halfwave_w4a8(
    float (&v)[8], bool local_bad, bool live, unsigned sub,
    std::int8_t* dst_codes, float* dst_deltas, std::int32_t* dst_sums,
    unsigned* status) {
#pragma clang fp contract(off)
    unsigned bad = local_bad ? 1U : 0U;
#pragma unroll
    for (unsigned j = 0U; j < 8U; ++j) {
        if (!(::strix::core::a4_tiles::fabs_(v[j]) <= 3.402823466e38F)) bad = 1U;
    }
    ::strix::core::a4_tiles::Emu<32U, true>::fwht(v);
#pragma unroll
    for (unsigned j = 0U; j < 8U; ++j) {
        if (!(::strix::core::a4_tiles::fabs_(v[j]) <= 3.402823466e38F)) bad = 1U;
    }
#pragma unroll
    for (int d = 1; d < 16; d *= 2) {
        bad |= static_cast<unsigned>(__shfl_xor(static_cast<int>(bad), d, 32));
    }
    const bool finite = (bad == 0U);

    float amax_g = 0.0F;
    if (finite) {
#pragma unroll
        for (unsigned j = 0U; j < 8U; ++j) {
            amax_g = fmax_no_nan(amax_g, ::strix::core::a4_tiles::fabs_(v[j]));
        }
    }
    amax_g = fmax_no_nan(amax_g, __shfl_xor(amax_g, 1, 32));
    amax_g = fmax_no_nan(amax_g, __shfl_xor(amax_g, 2, 32));

    const float delta = finite ? (amax_g / 127.0F) : 0.0F;
    const float inv_d = (finite && amax_g > 0.0F) ? (127.0F / amax_g) : 0.0F;
    int q[8];
    int sum_lane = 0;
    if (finite && amax_g > 0.0F) {
#pragma unroll
        for (unsigned j = 0U; j < 8U; ++j) {
            int qi = static_cast<int>(::nearbyintf(v[j] * inv_d));
            if (qi < -127) qi = -127;
            if (qi > 127) qi = 127;
            q[j] = qi;
            sum_lane += qi;
        }
    } else {
#pragma unroll
        for (unsigned j = 0U; j < 8U; ++j) q[j] = 0;
    }
    int sum_g = sum_lane;
    sum_g += __shfl_xor(sum_g, 1, 32);
    sum_g += __shfl_xor(sum_g, 2, 32);

    if (live) {
        const int2 packed = make_int2(pack_s8x4(q[0], q[2], q[4], q[6]), pack_s8x4(q[1], q[3], q[5], q[7]));
        *reinterpret_cast<int2*>(dst_codes + std::size_t{sub} * 8U) = packed;
        if ((sub & 3U) == 0U) {
            const unsigned g = sub >> 2U;
            dst_deltas[g] = delta;
            dst_sums[g] = sum_g;
        }
        if (sub == 0U && !finite && status) {
            atomicOr(status, kNonFiniteFlag);
        }
    }
}

// Grid: ((rows * (hidden / 128) + 15) / 16), Block: 256 (16 half-waves).
__global__ __launch_bounds__(256) void quantise_input_w4a8_fwht128_kernel(
    const float* __restrict__ input,
    unsigned rows,
    unsigned hidden,
    ActImageA8 out,
    unsigned* __restrict__ status) {
#pragma clang fp contract(off)
    const unsigned blocks = hidden / kBlock;
    const std::size_t total_blocks = std::size_t{rows} * blocks;
    const std::size_t blk_idx = std::size_t{blockIdx.x} * 16U + (threadIdx.x >> 4U);
    const unsigned sub = threadIdx.x & 15U;
    const bool live = blk_idx < total_blocks;
    const unsigned r = live ? static_cast<unsigned>(blk_idx / blocks) : 0U;
    const unsigned b = live ? static_cast<unsigned>(blk_idx % blocks) : 0U;

    float v[8];
    if (live) {
        const float4* p = reinterpret_cast<const float4*>(input + std::size_t{r} * hidden + std::size_t{b} * kBlock + sub * 8U);
        const float4 lo = p[0], hi = p[1];
        v[0] = lo.x; v[1] = lo.y; v[2] = lo.z; v[3] = lo.w;
        v[4] = hi.x; v[5] = hi.y; v[6] = hi.z; v[7] = hi.w;
    } else {
#pragma unroll
        for (unsigned j = 0U; j < 8U; ++j) v[j] = 0.0F;
    }
    const std::size_t g_base = (std::size_t{r} * blocks + b) * kGroupsPerBlock;
    quantise_halfwave_w4a8(
        v, false, live, sub,
        out.codes + std::size_t{r} * hidden + std::size_t{b} * kBlock,
        out.deltas + g_base, out.sums + g_base, status);
}

// Reads pout[rows, top_k, 2, inter] -> clamped SwiGLU -> fwht128 -> ActImageA8[rows * top_k, inter].
template <bool Clamp>
__global__ __launch_bounds__(256) void swiglu_quantise_w4a8_fwht128_kernel(
    const float* __restrict__ pout,
    unsigned assignments,
    unsigned inter,
    float swiglu_limit,
    const unsigned* gate_status,
    ActImageA8 out,
    unsigned* down_status) {
#pragma clang fp contract(off)
    if (gate_status && *gate_status != 0U) {
        if (blockIdx.x == 0U && threadIdx.x == 0U && down_status && down_status != gate_status)
            atomicOr(down_status, *gate_status);
        return;
    }
    const unsigned blocks = inter / kBlock;
    const std::size_t total_blocks = std::size_t{assignments} * blocks;
    const std::size_t blk_idx = std::size_t{blockIdx.x} * 16U + (threadIdx.x >> 4U);
    const unsigned sub = threadIdx.x & 15U;
    const bool live = blk_idx < total_blocks;
    const unsigned rs = live ? static_cast<unsigned>(blk_idx / blocks) : 0U;
    const unsigned b = live ? static_cast<unsigned>(blk_idx % blocks) : 0U;

    float v[8];
    bool local_bad = false;
    if (live) {
        const std::size_t base_g = (std::size_t{rs} * 2U) * inter + std::size_t{b} * kBlock + sub * 8U;
        const std::size_t base_u = base_g + inter;
        const float4* gp = reinterpret_cast<const float4*>(pout + base_g);
        const float4* up = reinterpret_cast<const float4*>(pout + base_u);
        const float4 g0 = gp[0], g1 = gp[1];
        const float4 u0 = up[0], u1 = up[1];
        const float g_arr[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
        const float u_arr[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
        for (unsigned j = 0U; j < 8U; ++j) {
            float gv = g_arr[j], uv = u_arr[j];
            if constexpr (Clamp) {
                const auto cl = ::strix::moe::swiglu_clamp(gv, uv, swiglu_limit);
                gv = cl.gate;
                uv = cl.up;
            }
            const float hv = (gv / (1.0F + expf(-gv))) * uv;
            local_bad = local_bad || !isfinite(g_arr[j]) || !isfinite(u_arr[j]) || !isfinite(hv);
            v[j] = hv;
        }
    } else {
#pragma unroll
        for (unsigned j = 0U; j < 8U; ++j) v[j] = 0.0F;
    }
    const std::size_t g_base = (std::size_t{rs} * blocks + b) * kGroupsPerBlock;
    quantise_halfwave_w4a8(
        v, local_bad, live, sub,
        out.codes + std::size_t{rs} * inter + std::size_t{b} * kBlock,
        out.deltas + g_base, out.sums + g_base, down_status);
}

// Range-filtered SwiGLU + fwht128 W4A8 quantize for EP2-sharded expert banks:
// Validates global routes[rs] < total_experts (flagging kInvalidRouteFlag on down_status if out of range),
// and skips peer-owned slots (outside [expert_first, expert_end)) without reading stale pout or writing inner_a8.
template <bool Clamp>
__global__ __launch_bounds__(256) void swiglu_quantise_w4a8_fwht128_range_kernel(
    const float* __restrict__ pout,
    const unsigned* __restrict__ routes,
    unsigned assignments,
    unsigned inter,
    unsigned total_experts,
    unsigned expert_first,
    unsigned expert_end,
    float swiglu_limit,
    const unsigned* gate_status,
    ActImageA8 out,
    unsigned* down_status) {
#pragma clang fp contract(off)
    if (gate_status && *gate_status != 0U) {
        if (blockIdx.x == 0U && threadIdx.x == 0U && down_status && down_status != gate_status)
            atomicOr(down_status, *gate_status);
        return;
    }
    const unsigned blocks = inter / kBlock;
    const std::size_t total_blocks = std::size_t{assignments} * blocks;
    const std::size_t blk_idx = std::size_t{blockIdx.x} * 16U + (threadIdx.x >> 4U);
    const unsigned sub = threadIdx.x & 15U;
    const bool live_blk = blk_idx < total_blocks;
    const unsigned rs = live_blk ? static_cast<unsigned>(blk_idx / blocks) : 0U;
    const unsigned b = live_blk ? static_cast<unsigned>(blk_idx % blocks) : 0U;
    bool live = live_blk;
    if (live_blk) {
        const unsigned e = routes[rs];
        if (e >= total_experts) {
            if (sub == 0U && down_status) atomicOr(down_status, kInvalidRouteFlag);
            live = false;
        } else if (e < expert_first || e >= expert_end) {
            live = false;
        }
    }

    float v[8];
    bool local_bad = false;
    if (live) {
        const std::size_t base_g = (std::size_t{rs} * 2U) * inter + std::size_t{b} * kBlock + sub * 8U;
        const std::size_t base_u = base_g + inter;
        const float4* gp = reinterpret_cast<const float4*>(pout + base_g);
        const float4* up = reinterpret_cast<const float4*>(pout + base_u);
        const float4 g0 = gp[0], g1 = gp[1];
        const float4 u0 = up[0], u1 = up[1];
        const float g_arr[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
        const float u_arr[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
        for (unsigned j = 0U; j < 8U; ++j) {
            float gv = g_arr[j], uv = u_arr[j];
            if constexpr (Clamp) {
                const auto cl = ::strix::moe::swiglu_clamp(gv, uv, swiglu_limit);
                gv = cl.gate;
                uv = cl.up;
            }
            const float hv = (gv / (1.0F + expf(-gv))) * uv;
            local_bad = local_bad || !isfinite(g_arr[j]) || !isfinite(u_arr[j]) || !isfinite(hv);
            v[j] = hv;
        }
    } else {
#pragma unroll
        for (unsigned j = 0U; j < 8U; ++j) v[j] = 0.0F;
    }
    const std::size_t g_base = (std::size_t{rs} * blocks + b) * kGroupsPerBlock;
    quantise_halfwave_w4a8(
        v, local_bad, live, sub,
        out.codes + std::size_t{rs} * inter + std::size_t{b} * kBlock,
        out.deltas + g_base, out.sums + g_base, down_status);
}

__device__ __forceinline__ void unpack_w4_group_off8(I4 raw, unsigned (&u_even)[4], unsigned (&u_odd)[4]) noexcept {
#pragma unroll
    for (unsigned w = 0U; w < 4U; ++w) {
        const unsigned word = static_cast<unsigned>(raw[w]);
        u_even[w] = (word & 0x0F0F0F0FU) ^ 0x08080808U;
        u_odd[w] = ((word >> 4U) & 0x0F0F0F0FU) ^ 0x08080808U;
    }
}

__device__ __forceinline__ int dot_w4a8_group_unpacked(
    const unsigned (&u_even)[4], const unsigned (&u_odd)[4], const int* a8_words) noexcept {
    int r = 0;
#pragma unroll
    for (unsigned w = 0U; w < 4U; ++w) {
        r = STRIX_HIP_SUDOT4(true, a8_words[2U * w], false, static_cast<int>(u_even[w]), r, false);
        r = STRIX_HIP_SUDOT4(true, a8_words[2U * w + 1U], false, static_cast<int>(u_odd[w]), r, false);
    }
    return r;
}

// Both half-waves use the same column scale. Load adjacent blocks as a
// wave-wide pair, then exchange scales without changing the FMA order.
template <class Consume>
__device__ __forceinline__ void decode_weight_phase(
    const I4* w_i4, const float* w_steps, unsigned lane, unsigned step_lane_off,
    unsigned b0, unsigned phase_blocks, Consume consume) {
    constexpr unsigned kFixedBlocks = 12U;
    if (phase_blocks == kFixedBlocks) {
        float paired[kFixedBlocks / 2U];
#pragma unroll
        for (unsigned i = 0U; i < kFixedBlocks / 2U; ++i) {
            paired[i] = w_steps[std::size_t{b0 + 2U * i} * 16U + (lane & 16U) + step_lane_off];
        }
        float steps[kFixedBlocks];
#pragma unroll
        for (unsigned i = 0U; i < kFixedBlocks / 2U; ++i) {
            const float peer = __shfl_xor(paired[i], 16, 32);
            steps[2U * i] = lane < 16U ? paired[i] : peer;
            steps[2U * i + 1U] = lane < 16U ? peer : paired[i];
        }

#pragma unroll
        for (unsigned base = 0U; base < kFixedBlocks; base += 4U) {
            I4 raw0[4], raw1[4];
#pragma unroll
            for (unsigned i = 0U; i < 4U; ++i) {
                const std::size_t offset = std::size_t{b0 + base + i} * 64U + lane;
                raw0[i] = w_i4[offset];
                raw1[i] = w_i4[offset + 32U];
            }
#pragma unroll
            for (unsigned i = 0U; i < 4U; ++i) {
                consume(base + i, raw0[i], raw1[i], steps[base + i]);
            }
        }
        return;
    }

    I4 raw0 = w_i4[std::size_t{b0} * 64U + lane];
    I4 raw1 = w_i4[std::size_t{b0} * 64U + 32U + lane];
    float w_step = w_steps[std::size_t{b0} * 16U + step_lane_off];
#pragma unroll 1
    for (unsigned lb = 0U; lb < phase_blocks; ++lb) {
        const unsigned b_next = b0 + lb + 1U;
        I4 next0 = raw0, next1 = raw1;
        float next_step = w_step;
        if (lb + 1U < phase_blocks) {
            next0 = w_i4[std::size_t{b_next} * 64U + lane];
            next1 = w_i4[std::size_t{b_next} * 64U + 32U + lane];
            next_step = w_steps[std::size_t{b_next} * 16U + step_lane_off];
        }
        consume(lb, raw0, raw1, w_step);
        raw0 = next0;
        raw1 = next1;
        w_step = next_step;
    }
}

// Single-row (R=1) W4A8 decode GEMV body directly from W4A4Matrix (shared by unsharded and EP2 range kernels
// for guaranteed 0-ULP bit-identical arithmetic).
template <unsigned Waves, bool IsProject>
__device__ __forceinline__ void gemv_w4a8_single_body(
    W4A4Matrix m0,
    W4A4Matrix m1,
    ActImageA8 in_a8,
    float* __restrict__ out,
    unsigned slot,
    unsigned expert,
    unsigned n_out,
    unsigned k_in) {
#pragma clang fp contract(off)
    constexpr unsigned kThreads = 32U * Waves;

    __shared__ __attribute__((aligned(16))) int s_codes[kDecodeStageBlocks * kGroupsPerBlock][8U];
    __shared__ float s_deltas[kDecodeStageBlocks * kGroupsPerBlock];
    __shared__ int s_sums[kDecodeStageBlocks * kGroupsPerBlock];

    const unsigned lane = threadIdx.x & 31U;
    const unsigned wave = threadIdx.x >> 5U;
    const unsigned l16 = lane & 15U;
    const unsigned h = lane >> 4U;
    const unsigned ntiles = n_out / kTileCols;
    const unsigned blocks = k_in / kBlock;
    const unsigned nt = blockIdx.x * Waves + wave;
    const unsigned which = IsProject ? blockIdx.y : 0U;
    const W4A4Matrix& wm = (IsProject && which != 0U) ? m1 : m0;

    const std::size_t tile_idx = (std::size_t{expert} * ntiles + nt) * blocks;
    const I4* const w_i4 = reinterpret_cast<const I4*>(wm.codes + tile_idx * 1024U);
    const float* const w_steps = wm.steps + tile_idx * 16U;
    const unsigned step_lane_off = ((l16 & 1U) << 3U) | (l16 >> 1U);
    const unsigned in_row = IsProject ? 0U : slot;

    float acc = 0.0F;
#pragma unroll 1
    for (unsigned b0 = 0U; b0 < blocks; b0 += kDecodeStageBlocks) {
        if (b0 != 0U) __syncthreads();
        const unsigned phase_blocks = (blocks - b0 < kDecodeStageBlocks) ? (blocks - b0) : kDecodeStageBlocks;
        const auto* src_c4 = reinterpret_cast<const int4*>(
            in_a8.codes + std::size_t{in_row} * k_in + std::size_t{b0} * kBlock);
        auto* dst_c4 = reinterpret_cast<int4*>(&s_codes[0][0]);
        for (unsigned i = threadIdx.x; i < phase_blocks * 8U; i += kThreads) {
            dst_c4[i] = src_c4[i];
        }
        const unsigned phase_groups = phase_blocks * kGroupsPerBlock;
        const std::size_t g_base = std::size_t{in_row} * (k_in / kGroupA) + std::size_t{b0} * kGroupsPerBlock;
        for (unsigned i = threadIdx.x; i < phase_groups; i += kThreads) {
            s_deltas[i] = in_a8.deltas[g_base + i];
            s_sums[i] = in_a8.sums[g_base + i];
        }
        __syncthreads();

        auto consume = [&](unsigned lb, I4 raw0, I4 raw1, float w_step) {
#pragma clang fp contract(off)
            unsigned u0e[4], u0o[4], u1e[4], u1o[4];
            unpack_w4_group_off8(raw0, u0e, u0o);
            unpack_w4_group_off8(raw1, u1e, u1o);
            const unsigned lg0 = lb * kGroupsPerBlock + h;
            const unsigned lg1 = lb * kGroupsPerBlock + 2U + h;
            const int d0 = dot_w4a8_group_unpacked(u0e, u0o, s_codes[lg0]);
            const int d1 = dot_w4a8_group_unpacked(u1e, u1o, s_codes[lg1]);
            const float t0 = static_cast<float>(d0 - 8 * s_sums[lg0]) * s_deltas[lg0];
            const float t1 = static_cast<float>(d1 - 8 * s_sums[lg1]) * s_deltas[lg1];
            acc = __builtin_fmaf(t0 + t1, w_step, acc);
        };
        decode_weight_phase(w_i4, w_steps, lane, step_lane_off, b0, phase_blocks, consume);
    }

    acc = acc + __shfl_xor(acc, 16, 32);
    if (h == 0U) {
        const unsigned col = nt * kTileCols + l16;
        if constexpr (IsProject) {
            out[(std::size_t{slot} * 2U + which) * n_out + col] = acc;
        } else {
            out[std::size_t{slot} * n_out + col] = acc;
        }
    }
}

// Single-row (R=1) W4A8 decode GEMV directly from W4A4Matrix.
// Each wave computes one 16-column tile.
template <unsigned Waves, bool IsProject>
__global__ __launch_bounds__(32U * Waves) void gemv_w4a8_single_kernel(
    W4A4Matrix m0,
    W4A4Matrix m1,
    ActImageA8 in_a8,
    const unsigned* __restrict__ routes,
    float* __restrict__ out,
    unsigned* __restrict__ status,
    unsigned experts,
    unsigned n_out,
    unsigned k_in) {
#pragma clang fp contract(off)
    if (status && *status != 0U) return;
    const unsigned slot = blockIdx.z;
    const unsigned expert = routes[slot];
    if (expert >= experts) {
        if (threadIdx.x == 0U && status) atomicOr(status, kInvalidRouteFlag);
        return;
    }
    gemv_w4a8_single_body<Waves, IsProject>(m0, m1, in_a8, out, slot, expert, n_out, k_in);
}

// Range-filtered single-row (R=1) W4A8 decode GEMV for EP2-sharded W4A4ExpertBank:
// validates global route in [0, total_experts), skips peer-owned slots outside [expert_first, expert_end),
// and indexes the rank-local sharded W4A4Matrix at (raw_expert - expert_first).
template <unsigned Waves, bool IsProject>
__global__ __launch_bounds__(32U * Waves) void gemv_w4a8_single_range_kernel(
    W4A4Matrix m0,
    W4A4Matrix m1,
    ActImageA8 in_a8,
    const unsigned* __restrict__ routes,
    float* __restrict__ out,
    unsigned* __restrict__ status,
    unsigned total_experts,
    unsigned expert_first,
    unsigned expert_end,
    unsigned n_out,
    unsigned k_in) {
#pragma clang fp contract(off)
    if (status && *status != 0U) return;
    const unsigned slot = blockIdx.z;
    const unsigned raw_expert = routes[slot];
    if (raw_expert >= total_experts) {
        if (threadIdx.x == 0U && status) atomicOr(status, kInvalidRouteFlag);
        return;
    }
    if (raw_expert < expert_first || raw_expert >= expert_end) return;
    gemv_w4a8_single_body<Waves, IsProject>(
        m0, m1, in_a8, out, slot, raw_expert - expert_first, n_out, k_in);
}

// Range-filtered compact union plan builder for EP2-sharded W4A4ExpertBank:
// validates every route against [0, total_experts) (fail-closed on out-of-range or duplicate within a row),
// then delegates to expert_batch_decode::build_compact over [routes.first, routes.end) with
// out.expert_base = routes.first so emitted tile experts are rank-local [0, end - first).
template <unsigned Experts, unsigned Threads, unsigned InvalidRoute>
__global__ __launch_bounds__(Threads) void checked_compact_tiles_range(
    ::strix::moe_core::expert_batch_decode::CompactRoutes routes,
    ::strix::moe_core::expert_batch_decode::CompactOutput out,
    unsigned total_experts,
    unsigned* status) {
    namespace grouped = ::strix::moe_core::expert_batch_decode;
    __shared__ unsigned invalid;
    if (threadIdx.x == 0U) invalid = 0U;
    __syncthreads();
    for (unsigned a = threadIdx.x; a < routes.assignments; a += Threads) {
        if (!grouped::valid_route_assignment(routes.ids, a, routes.top_k, 0U, total_experts))
            atomicOr(&invalid, InvalidRoute);
    }
    __syncthreads();
    if (invalid != 0U) {
        if (threadIdx.x == 0U) {
            *out.count = 0U;
            out.begins[0] = 0U;
            atomicOr(status, invalid);
        }
        return;
    }
    grouped::build_compact<Experts, Threads>(routes, out);
}

// Range-filtered row-mask union plan builder for EP2-sharded W4A4ExpertBank:
// validates every route against [0, total_experts) and emits entries only for owned experts in
// [expert_first, expert_end) with rank-local index (expert - expert_first).
template <unsigned InvalidRoute>
__global__ __launch_bounds__(::strix::moe_core::expert_batch_decode::row_mask::max_assignments)
void row_mask_tiles_range(
    const unsigned* ids,
    unsigned rows,
    unsigned top_k,
    unsigned total_experts,
    unsigned expert_first,
    unsigned expert_end,
    ::strix::moe_core::expert_batch_decode::row_mask::Plan* plan,
    unsigned* status) {
    namespace grouped = ::strix::moe_core::expert_batch_decode;
    namespace rm = grouped::row_mask;
    __shared__ unsigned firsts[rm::max_assignments], offsets[rm::max_assignments], invalid;
    __shared__ rm::Entry entries[rm::max_assignments];
    const unsigned tid = threadIdx.x, assignments = rows * top_k;
    if (tid == 0U) invalid = 0U;
    __syncthreads();
    if (tid < assignments && !grouped::valid_route_assignment(ids, tid, top_k, 0U, total_experts))
        atomicOr(&invalid, InvalidRoute);
    __syncthreads();
    if (invalid != 0U) {
        if (tid == 0U) {
            plan->header = {0U, rows, top_k, 0U};
            atomicOr(status, invalid);
        }
        return;
    }
    entries[tid].expert = 0U;
    for (unsigned r = 0U; r < rm::max_rows; ++r) entries[tid].slot[r] = rm::no_slot;
    const bool owned = tid < assignments && ids[tid] >= expert_first && ids[tid] < expert_end;
    unsigned first = tid;
    firsts[tid] = 0U;
    if (owned) {
        for (unsigned a = 0U; a < tid; ++a) {
            if (ids[a] != ids[tid]) continue;
            first = a;
            break;
        }
        firsts[tid] = (first == tid) ? 1U : 0U;
    }
    __syncthreads();
    unsigned prefix = 0U;
    if (tid < assignments) {
        for (unsigned a = 0U; a < tid; ++a) prefix += firsts[a];
        offsets[tid] = prefix;
    }
    __syncthreads();
    if (owned) {
        auto& entry = entries[offsets[first]];
        if (first == tid) entry.expert = ids[tid] - expert_first;
        entry.slot[tid / top_k] = static_cast<std::uint8_t>(tid % top_k);
    }
    if (tid == assignments - 1U) plan->header = {prefix + firsts[tid], rows, top_k, 0U};
    __syncthreads();
    plan->entries[tid] = entries[tid];
}

// Multi-row union (R>=2) W4A8 decode GEMV directly from W4A4Matrix (reads each unique expert ONCE per <=8-row chunk).
// Bit-identical (0 ULP) to gemv_w4a8_single_kernel for every (row, slot, col).
template <unsigned Waves, bool IsProject, class Plan, unsigned ChunkRows = kDecodeChunkRows>
__global__ __launch_bounds__(32U * Waves) void gemv_w4a8_union_kernel(
    W4A4Matrix m0,
    W4A4Matrix m1,
    Plan plan,
    ActImageA8 in_a8,
    float* __restrict__ out,
    unsigned* __restrict__ status,
    unsigned experts,
    unsigned top_k,
    unsigned n_out,
    unsigned k_in) {
#pragma clang fp contract(off)
    constexpr unsigned kThreads = 32U * Waves;
    if (status && *status != 0U) return;
    const unsigned tile_grid = IsProject ? blockIdx.z : blockIdx.y;
    const auto tile = ::strix::moe_core::expert_batch_decode::tile(plan, tile_grid);
    if (tile.count == 0U) return;
    const unsigned expert = tile.expert;
    if (expert >= experts) {
        if (threadIdx.x == 0U && status) atomicOr(status, kInvalidRouteFlag);
        return;
    }

    __shared__ __attribute__((aligned(16))) int s_codes[ChunkRows][kDecodeStageBlocks * kGroupsPerBlock][8U];
    __shared__ float s_deltas[ChunkRows][kDecodeStageBlocks * kGroupsPerBlock];
    __shared__ int s_sums[ChunkRows][kDecodeStageBlocks * kGroupsPerBlock];

    const unsigned lane = threadIdx.x & 31U;
    const unsigned wave = threadIdx.x >> 5U;
    const unsigned l16 = lane & 15U;
    const unsigned h = lane >> 4U;
    const unsigned ntiles = n_out / kTileCols;
    const unsigned blocks = k_in / kBlock;
    const unsigned nt = blockIdx.x * Waves + wave;
    const unsigned which = IsProject ? blockIdx.y : 0U;
    const W4A4Matrix& wm = (IsProject && which != 0U) ? m1 : m0;

    const std::size_t tile_idx = (std::size_t{expert} * ntiles + nt) * blocks;
    const I4* const w_i4 = reinterpret_cast<const I4*>(wm.codes + tile_idx * 1024U);
    const float* const w_steps = wm.steps + tile_idx * 16U;
    const unsigned step_lane_off = ((l16 & 1U) << 3U) | (l16 >> 1U);

    unsigned job = 0U;
    while (job < tile.count) {
        unsigned chunk_rows[ChunkRows];
        unsigned chunk_slots[ChunkRows];
        unsigned chunk_n = 0U;
        while (job < tile.count && chunk_n < ChunkRows) {
            unsigned r = 0U, sl = 0U;
            if (tile.assignment(job++, r, sl)) {
                chunk_rows[chunk_n] = r;
                chunk_slots[chunk_n] = sl;
                ++chunk_n;
            }
        }
        if (chunk_n == 0U) break;

        float acc[ChunkRows];
#pragma unroll
        for (unsigned c = 0U; c < ChunkRows; ++c) acc[c] = 0.0F;

#pragma unroll 1
        for (unsigned b0 = 0U; b0 < blocks; b0 += kDecodeStageBlocks) {
            __syncthreads();
            const unsigned phase_blocks = (blocks - b0 < kDecodeStageBlocks) ? (blocks - b0) : kDecodeStageBlocks;
            const unsigned phase_v4 = phase_blocks * 8U;
            const unsigned phase_groups = phase_blocks * kGroupsPerBlock;
            for (unsigned c = 0U; c < chunk_n; ++c) {
                const unsigned in_row = IsProject ? chunk_rows[c] : (chunk_rows[c] * top_k + chunk_slots[c]);
                const auto* src_c4 = reinterpret_cast<const int4*>(
                    in_a8.codes + std::size_t{in_row} * k_in + std::size_t{b0} * kBlock);
                auto* dst_c4 = reinterpret_cast<int4*>(&s_codes[c][0][0]);
                for (unsigned i = threadIdx.x; i < phase_v4; i += kThreads) {
                    dst_c4[i] = src_c4[i];
                }
                const std::size_t g_base = std::size_t{in_row} * (k_in / kGroupA) + std::size_t{b0} * kGroupsPerBlock;
                for (unsigned i = threadIdx.x; i < phase_groups; i += kThreads) {
                    s_deltas[c][i] = in_a8.deltas[g_base + i];
                    s_sums[c][i] = in_a8.sums[g_base + i];
                }
            }
            __syncthreads();

            auto consume = [&](unsigned lb, I4 raw0, I4 raw1, float w_step) {
#pragma clang fp contract(off)
                unsigned u0e[4], u0o[4], u1e[4], u1o[4];
                unpack_w4_group_off8(raw0, u0e, u0o);
                unpack_w4_group_off8(raw1, u1e, u1o);
                const unsigned lg0 = lb * kGroupsPerBlock + h;
                const unsigned lg1 = lb * kGroupsPerBlock + 2U + h;
#pragma unroll
                for (unsigned c = 0U; c < ChunkRows; ++c) {
                    if (c >= chunk_n) break;
                    const int d0 = dot_w4a8_group_unpacked(u0e, u0o, s_codes[c][lg0]);
                    const int d1 = dot_w4a8_group_unpacked(u1e, u1o, s_codes[c][lg1]);
                    const float t0 = static_cast<float>(d0 - 8 * s_sums[c][lg0]) * s_deltas[c][lg0];
                    const float t1 = static_cast<float>(d1 - 8 * s_sums[c][lg1]) * s_deltas[c][lg1];
                    acc[c] = __builtin_fmaf(t0 + t1, w_step, acc[c]);
                }
            };
            decode_weight_phase(w_i4, w_steps, lane, step_lane_off, b0, phase_blocks, consume);
        }

        const unsigned col = nt * kTileCols + l16;
        for (unsigned c = 0U; c < chunk_n; ++c) {
            const float total = acc[c] + __shfl_xor(acc[c], 16, 32);
            if (h == 0U) {
                const std::size_t rs = std::size_t{chunk_rows[c]} * top_k + chunk_slots[c];
                if constexpr (IsProject) {
                    out[(rs * 2U + which) * n_out + col] = total;
                } else {
                    out[rs * n_out + col] = total;
                }
            }
        }
    }
}

}  // namespace detail

// --- Host launchers ---

// Converts a native 68B/group int4_g128 expert matrix [experts, n, k] to tile-block fwht128 iu4 on GPU.
inline hipError_t enqueue_convert_int4_g128_to_w4a4(
    const std::uint8_t* src_g128,
    unsigned experts, unsigned n, unsigned k,
    rot::WeightRule rule,
    std::uint8_t* dst_codes,
    float* dst_steps,
    hipStream_t stream) {
    if (!src_g128 || !dst_codes || !dst_steps || experts == 0U || experts > 65535U ||
        n == 0U || (n % kTileCols) != 0U || (n / kTileCols) > 0x7FFFFFFFU ||
        k == 0U || (k % kBlock) != 0U || k > rot::kMaxInputs || (k / kBlock) > 65535U) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(n / kTileCols, k / kBlock, experts);
    if (rot::weight_code_min(rule) == -8) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::convert_int4_g128_to_w4a4_kernel<-8>),
                             grid, dim3(256U), 0, stream, src_g128, n, k, rule, dst_codes, dst_steps);
    } else {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::convert_int4_g128_to_w4a4_kernel<-7>),
                             grid, dim3(256U), 0, stream, src_g128, n, k, rule, dst_codes, dst_steps);
    }
    return hipGetLastError();
}

// Quantizes [rows, hidden] BF16 or FP32 prompt activations into per-128-block fwht128 iu4.
template <bool InputBf16>
inline hipError_t enqueue_quantise_input(
    const void* input,
    std::size_t input_row_stride_bytes,
    unsigned rows,
    unsigned hidden,
    ActImage out,
    unsigned* status,
    hipStream_t stream) {
    if (!input || !out.codes || !out.u || !out.base || rows == 0U || hidden == 0U || (hidden % kBlock) != 0U) {
        return hipErrorInvalidValue;
    }
    const std::size_t total_blocks = std::size_t{rows} * (hidden / kBlock);
    const std::size_t grid_x = (total_blocks + 15U) / 16U;
    if (grid_x == 0U || grid_x > 0x7FFFFFFFU) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(static_cast<unsigned>(grid_x));
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::quantise_input_fwht128_kernel<InputBf16>),
                         grid, dim3(256U), 0, stream, input, input_row_stride_bytes, rows, hidden, out, status);
    return hipGetLastError();
}

struct PrefillLaunchArgs {
    const W4A4ExpertBank* bank = nullptr;
    const void* input = nullptr;                  // [rows, hidden] BF16 or FP32
    std::size_t input_row_stride_bytes = 0U;
    bool input_bf16 = true;
    CsrView csr{};                                // CSR with batch cap <= 64 (kBatchCap)
    unsigned rows = 0U;
    unsigned assignments = 0U;
    unsigned max_batches = 0U;
    float swiglu_limit = ::strix::moe::kSwigluNoClamp;
    std::uint8_t* workspace = nullptr;            // 256B aligned, >= compute_workspace_layout(...).total_bytes
    std::size_t workspace_bytes = 0U;
    void* rawdots = nullptr;                      // [rows, top_k, hidden] FP32 or compact BF16
    std::size_t rawdots_row_stride_bytes = 0U;
    bool compact_bf16 = true;
    unsigned* status = nullptr;                   // optional [rows] non-finite status words
    bool nontemporal_weights = false;             // optional NT streaming weight loads (MALL protection)
    unsigned phase_blocks = kPhaseBlocks;         // LDS stage blocks/phase: 8 (default, 3 WGs/WGP), 12 (1-phase), or 6 (<= 32 KiB)
};

namespace detail {

template <unsigned PhaseBlocks>
inline hipError_t launch_prefill_w4a4_stage64_phase(
    const PrefillLaunchArgs& args,
    ActImage tok_act,
    ActImage inner_act,
    dim3 project_grid,
    dim3 down_grid,
    hipStream_t stream) {
    constexpr unsigned kWaves = 16U;
    const auto& bank = *args.bank;
    if (args.nontemporal_weights) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (project_prefill_w4a4_stage64<kWaves, true, PhaseBlocks>),
                             project_grid, dim3(32U * kWaves), 0, stream,
                             bank.gate, bank.up, tok_act, inner_act, args.csr,
                             bank.hidden, bank.inter, args.swiglu_limit, args.status);
    } else {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (project_prefill_w4a4_stage64<kWaves, false, PhaseBlocks>),
                             project_grid, dim3(32U * kWaves), 0, stream,
                             bank.gate, bank.up, tok_act, inner_act, args.csr,
                             bank.hidden, bank.inter, args.swiglu_limit, args.status);
    }
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return e;

    if (args.compact_bf16) {
        if (args.nontemporal_weights) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (down_prefill_w4a4_stage64<kWaves, true, true, PhaseBlocks>),
                                 down_grid, dim3(32U * kWaves), 0, stream,
                                 bank.down, inner_act, args.csr, args.rawdots, args.rawdots_row_stride_bytes,
                                 bank.hidden, bank.inter);
        } else {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (down_prefill_w4a4_stage64<kWaves, true, false, PhaseBlocks>),
                                 down_grid, dim3(32U * kWaves), 0, stream,
                                 bank.down, inner_act, args.csr, args.rawdots, args.rawdots_row_stride_bytes,
                                 bank.hidden, bank.inter);
        }
    } else {
        if (args.nontemporal_weights) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (down_prefill_w4a4_stage64<kWaves, false, true, PhaseBlocks>),
                                 down_grid, dim3(32U * kWaves), 0, stream,
                                 bank.down, inner_act, args.csr, args.rawdots, args.rawdots_row_stride_bytes,
                                 bank.hidden, bank.inter);
        } else {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (down_prefill_w4a4_stage64<kWaves, false, false, PhaseBlocks>),
                                 down_grid, dim3(32U * kWaves), 0, stream,
                                 bank.down, inner_act, args.csr, args.rawdots, args.rawdots_row_stride_bytes,
                                 bank.hidden, bank.inter);
        }
    }
    return hipGetLastError();
}

}  // namespace detail

// Launches the full 3-kernel W4A4 IU4 MoE prefill pass (quantise_input -> project_stage64 -> down_stage64).
// Assumes `args.csr` is already populated on `stream` with batch cap <= 64.
inline hipError_t enqueue_prefill_w4a4_stage64(const PrefillLaunchArgs& args, hipStream_t stream) {
    if (!args.bank || !args.input || !args.workspace || !args.rawdots ||
        !args.csr.summary || !args.csr.rows || !args.csr.slots || !args.csr.experts || !args.csr.begins) {
        return hipErrorInvalidValue;
    }
    if (!supported_phase_blocks(args.phase_blocks)) return hipErrorInvalidValue;
    const auto& bank = *args.bank;
    if (!bank.gate.codes || !bank.gate.steps || !bank.up.codes || !bank.up.steps ||
        !bank.down.codes || !bank.down.steps || bank.experts == 0U ||
        !supported_shape(bank.hidden, bank.inter) || args.rows == 0U || args.assignments == 0U ||
        args.max_batches == 0U || args.max_batches > 65535U) {
        return hipErrorInvalidValue;
    }
    if (reinterpret_cast<std::uintptr_t>(args.workspace) % 256U != 0U) return hipErrorInvalidValue;
    const WorkspaceLayout lay = compute_workspace_layout(args.rows, args.assignments, bank.hidden, bank.inter);
    if (args.workspace_bytes < lay.total_bytes) return hipErrorInvalidValue;

    const ActImage tok_act{
        args.workspace + lay.token_codes,
        reinterpret_cast<std::uint32_t*>(args.workspace + lay.token_u),
        reinterpret_cast<float*>(args.workspace + lay.token_base),
    };
    const ActImage inner_act{
        args.workspace + lay.inner_codes,
        reinterpret_cast<std::uint32_t*>(args.workspace + lay.inner_u),
        reinterpret_cast<float*>(args.workspace + lay.inner_base),
    };

    hipError_t e = args.input_bf16
                       ? enqueue_quantise_input<true>(args.input, args.input_row_stride_bytes, args.rows,
                                                      bank.hidden, tok_act, args.status, stream)
                       : enqueue_quantise_input<false>(args.input, args.input_row_stride_bytes, args.rows,
                                                       bank.hidden, tok_act, args.status, stream);
    if (e != hipSuccess) return e;

    constexpr unsigned kWaves = 16U;
    const dim3 project_grid(bank.inter / (8U * kWaves), args.max_batches);
    const dim3 down_grid((bank.hidden + 16U * kWaves - 1U) / (16U * kWaves), args.max_batches);

    if (args.phase_blocks == kPhaseBlocksFull) {
        return detail::launch_prefill_w4a4_stage64_phase<kPhaseBlocksFull>(
            args, tok_act, inner_act, project_grid, down_grid, stream);
    }
    if (args.phase_blocks == kPhaseBlocksCompact) {
        return detail::launch_prefill_w4a4_stage64_phase<kPhaseBlocksCompact>(
            args, tok_act, inner_act, project_grid, down_grid, stream);
    }
    return detail::launch_prefill_w4a4_stage64_phase<kPhaseBlocks>(
        args, tok_act, inner_act, project_grid, down_grid, stream);
}

// Async D2D copy of experts `[expert_first, expert_first + expert_count)` from a resident W4A4Matrix into
// caller-allocated destination buffers (`dst_codes`, `dst_steps`), populating `out_matrix`. Callers can invoke
// this matrix-by-matrix (synchronizing and freeing each full source buffer immediately) to shard resident W4A4
// banks for STRIX_HY4_TP_EP2=1 with single-matrix peak headroom and -50% steady-state expert RAM (-36.75 GiB/node).
inline hipError_t enqueue_copy_matrix_expert_range(
    const W4A4Matrix& src,
    unsigned total_experts,
    unsigned n,
    unsigned k,
    unsigned expert_first,
    unsigned expert_count,
    std::uint8_t* dst_codes,
    float* dst_steps,
    W4A4Matrix& out_matrix,
    hipStream_t stream) {
    out_matrix = W4A4Matrix{};
    if (!src.codes || !src.steps || !dst_codes || !dst_steps ||
        total_experts == 0U || expert_count == 0U ||
        expert_first > total_experts || expert_count > (total_experts - expert_first) ||
        n == 0U || (n % kTileCols) != 0U || k == 0U || (k % kBlock) != 0U) {
        return hipErrorInvalidValue;
    }
    const W4A4Matrix slice = slice_matrix_expert_range(src, n, k, expert_first);
    const std::size_t copy_code_bytes = std::size_t{expert_count} * matrix_code_bytes(n, k);
    const std::size_t copy_step_bytes = std::size_t{expert_count} * matrix_step_bytes(n, k);
    hipError_t e = hipMemcpyAsync(dst_codes, slice.codes, copy_code_bytes, hipMemcpyDeviceToDevice, stream);
    if (e != hipSuccess) return e;
    e = hipMemcpyAsync(dst_steps, slice.steps, copy_step_bytes, hipMemcpyDeviceToDevice, stream);
    if (e != hipSuccess) return e;
    out_matrix = W4A4Matrix{dst_codes, dst_steps};
    return hipSuccess;
}

// Async D2D copy of experts `[expert_first, expert_first + expert_count)` from `src` into caller-allocated
// shard buffers (`expert_range_bytes(expert_count, src.hidden, src.inter)`), writing the sharded bank into
// `out_shard`. Fail-closed (`out_shard` zeroed on any error).
inline hipError_t enqueue_copy_expert_range(
    const W4A4ExpertBank& src,
    unsigned expert_first,
    unsigned expert_count,
    std::uint8_t* dst_gate_codes,
    float* dst_gate_steps,
    std::uint8_t* dst_up_codes,
    float* dst_up_steps,
    std::uint8_t* dst_down_codes,
    float* dst_down_steps,
    W4A4ExpertBank& out_shard,
    hipStream_t stream) {
    out_shard = W4A4ExpertBank{};
    if (!supported_ep2_shard(src, expert_first, expert_count)) return hipErrorInvalidValue;
    W4A4ExpertBank tmp{};
    hipError_t e = enqueue_copy_matrix_expert_range(
        src.gate, src.experts, src.inter, src.hidden, expert_first, expert_count,
        dst_gate_codes, dst_gate_steps, tmp.gate, stream);
    if (e != hipSuccess) return e;
    e = enqueue_copy_matrix_expert_range(
        src.up, src.experts, src.inter, src.hidden, expert_first, expert_count,
        dst_up_codes, dst_up_steps, tmp.up, stream);
    if (e != hipSuccess) return e;
    e = enqueue_copy_matrix_expert_range(
        src.down, src.experts, src.hidden, src.inter, expert_first, expert_count,
        dst_down_codes, dst_down_steps, tmp.down, stream);
    if (e != hipSuccess) return e;
    tmp.experts = expert_count;
    tmp.hidden = src.hidden;
    tmp.inter = src.inter;
    out_shard = tmp;
    return hipSuccess;
}

// Quantizes FP32 [rows, hidden] activations into fwht128 per-32-group W4A8 format.
inline hipError_t enqueue_quantise_input_w4a8(
    const float* input,
    unsigned rows,
    unsigned hidden,
    ActImageA8 out,
    unsigned* status,
    hipStream_t stream) {
    if (!input || !out.codes || !out.deltas || !out.sums || rows == 0U || hidden == 0U || (hidden % kBlock) != 0U) {
        return hipErrorInvalidValue;
    }
    const std::size_t total_blocks = std::size_t{rows} * (hidden / kBlock);
    const std::size_t grid_x = (total_blocks + 15U) / 16U;
    if (grid_x == 0U || grid_x > 0x7FFFFFFFU) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(static_cast<unsigned>(grid_x));
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, detail::quantise_input_w4a8_fwht128_kernel,
                         grid, dim3(256U), 0, stream, input, rows, hidden, out, status);
    return hipGetLastError();
}

struct DecodeRowArgs {
    const W4A4ExpertBank* bank = nullptr;
    const float* input = nullptr;                 // [1, hidden] FP32
    const unsigned* routes = nullptr;             // [top_k] expert ids (local if !expert_range.active(), global otherwise)
    unsigned top_k = 0U;
    float swiglu_limit = ::strix::moe::kSwigluNoClamp;
    ActImageA8 tok_a8{};                          // [1, hidden]
    float* pout = nullptr;                        // [top_k, 2, inter] FP32
    ActImageA8 inner_a8{};                        // [top_k, inter]
    float* rawdots = nullptr;                     // [top_k, hidden] FP32
    unsigned* gate_status = nullptr;              // single u32 status word (optional)
    unsigned* down_status = nullptr;              // single u32 status word (optional; defaults to gate_status)
    ExpertRange expert_range{};                   // optional EP2 owned global expert interval [first, end)
};

// Executes single-row (R=1) routed MoE decode directly from W4A4ExpertBank (HIP-graph-capturable, 4 launches).
// When `args.expert_range.active()`, `bank` holds only `[first, end)`, routes carry global IDs in
// `[0, total_experts)`, owned slots produce 0-ULP bit-identical outputs vs the unsharded bank, and peer-owned
// slots are skipped without reading unowned weights or touching peer `pout`/`rawdots` slices.
inline hipError_t enqueue_decode_w4a8_row(const DecodeRowArgs& args, hipStream_t stream) {
    if (!args.bank || !args.input || !args.routes || !args.pout || !args.rawdots ||
        !args.tok_a8.codes || !args.tok_a8.deltas || !args.tok_a8.sums ||
        !args.inner_a8.codes || !args.inner_a8.deltas || !args.inner_a8.sums ||
        args.top_k == 0U || args.top_k > 65535U) {
        return hipErrorInvalidValue;
    }
    const auto& bank = *args.bank;
    if (!bank.gate.codes || !bank.gate.steps || !bank.up.codes || !bank.up.steps ||
        !bank.down.codes || !bank.down.steps || bank.experts == 0U || !supported_shape(bank.hidden, bank.inter) ||
        !args.expert_range.valid_for(bank.experts)) {
        return hipErrorInvalidValue;
    }
    const std::size_t act_blocks = std::size_t{args.top_k} * (bank.inter / kBlock);
    const std::size_t swiglu_blocks = (act_blocks + 15U) / 16U;
    if (swiglu_blocks == 0U || swiglu_blocks > 0x7FFFFFFFU) {
        return hipErrorInvalidValue;
    }
    hipError_t e = enqueue_quantise_input_w4a8(args.input, 1U, bank.hidden, args.tok_a8, args.gate_status, stream);
    if (e != hipSuccess) return e;

    constexpr unsigned kWaves = 2U;
    constexpr unsigned kColsPerCta = kWaves * kTileCols;  // 32 (divides any multiple of 128)
    const dim3 proj_grid(bank.inter / kColsPerCta, 2U, args.top_k);
    const bool range_active = args.expert_range.active();
    if (range_active) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::gemv_w4a8_single_range_kernel<kWaves, true>),
                             proj_grid, dim3(32U * kWaves), 0, stream,
                             bank.gate, bank.up, args.tok_a8, args.routes, args.pout, args.gate_status,
                             args.expert_range.total_experts, args.expert_range.first, args.expert_range.end,
                             bank.inter, bank.hidden);
    } else {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::gemv_w4a8_single_kernel<kWaves, true>),
                             proj_grid, dim3(32U * kWaves), 0, stream,
                             bank.gate, bank.up, args.tok_a8, args.routes, args.pout, args.gate_status,
                             bank.experts, bank.inter, bank.hidden);
    }
    if ((e = hipGetLastError()) != hipSuccess) return e;

    unsigned* const down_status = args.down_status ? args.down_status : args.gate_status;
    const dim3 swiglu_grid(static_cast<unsigned>(swiglu_blocks));
    if (range_active) {
        if (args.swiglu_limit != ::strix::moe::kSwigluNoClamp) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::swiglu_quantise_w4a8_fwht128_range_kernel<true>),
                                 swiglu_grid, dim3(256U), 0, stream,
                                 args.pout, args.routes, args.top_k, bank.inter,
                                 args.expert_range.total_experts, args.expert_range.first, args.expert_range.end,
                                 args.swiglu_limit, args.gate_status, args.inner_a8, down_status);
        } else {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::swiglu_quantise_w4a8_fwht128_range_kernel<false>),
                                 swiglu_grid, dim3(256U), 0, stream,
                                 args.pout, args.routes, args.top_k, bank.inter,
                                 args.expert_range.total_experts, args.expert_range.first, args.expert_range.end,
                                 0.0F, args.gate_status, args.inner_a8, down_status);
        }
    } else if (args.swiglu_limit != ::strix::moe::kSwigluNoClamp) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::swiglu_quantise_w4a8_fwht128_kernel<true>),
                             swiglu_grid, dim3(256U), 0, stream,
                             args.pout, args.top_k, bank.inter, args.swiglu_limit, args.gate_status,
                             args.inner_a8, down_status);
    } else {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::swiglu_quantise_w4a8_fwht128_kernel<false>),
                             swiglu_grid, dim3(256U), 0, stream,
                             args.pout, args.top_k, bank.inter, 0.0F, args.gate_status,
                             args.inner_a8, down_status);
    }
    if ((e = hipGetLastError()) != hipSuccess) return e;

    const dim3 down_grid(bank.hidden / kColsPerCta, 1U, args.top_k);
    if (range_active) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::gemv_w4a8_single_range_kernel<kWaves, false>),
                             down_grid, dim3(32U * kWaves), 0, stream,
                             bank.down, bank.down, args.inner_a8, args.routes, args.rawdots, down_status,
                             args.expert_range.total_experts, args.expert_range.first, args.expert_range.end,
                             bank.hidden, bank.inter);
    } else {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::gemv_w4a8_single_kernel<kWaves, false>),
                             down_grid, dim3(32U * kWaves), 0, stream,
                             bank.down, bank.down, args.inner_a8, args.routes, args.rawdots, down_status,
                             bank.experts, bank.hidden, bank.inter);
    }
    return hipGetLastError();
}

struct DecodeUnionArgs {
    const W4A4ExpertBank* bank = nullptr;
    const float* input = nullptr;                 // [rows, hidden] FP32
    const unsigned* routes = nullptr;             // [rows, top_k] expert ids (local if !expert_range.active(), global otherwise)
    unsigned rows = 0U;
    unsigned top_k = 0U;
    float swiglu_limit = ::strix::moe::kSwigluNoClamp;
    ActImageA8 tok_a8{};                          // [rows, hidden]
    float* pout = nullptr;                        // [rows, top_k, 2, inter] FP32
    ActImageA8 inner_a8{};                        // [rows * top_k, inter]
    float* rawdots = nullptr;                     // [rows, top_k, hidden] FP32
    void* plan_buf = nullptr;                     // >= compact_tile_bytes or row_mask::plan_bytes
    std::size_t plan_bytes = 0U;
    bool compact_plan = true;
    unsigned* gate_status = nullptr;              // single u32 status word (required)
    unsigned* down_status = nullptr;              // single u32 status word (optional; defaults to gate_status)
    ExpertRange expert_range{};                   // optional EP2 owned global expert interval [first, end)
};

// Executes multi-row union (R>=1) routed MoE decode/verify directly from W4A4ExpertBank (HIP-graph-capturable, 5 launches).
// Bit-identical (0 ULP) to calling enqueue_decode_w4a8_row() for each row independently, both unsharded and under
// EP2 expert-range sharding (`args.expert_range.active()`).
template <unsigned ChunkRows>
inline hipError_t enqueue_decode_w4a8_union_impl(const DecodeUnionArgs& args, hipStream_t stream) {
    static_assert(ChunkRows == 4U || ChunkRows == kDecodeChunkRows);
    namespace grouped = ::strix::moe_core::expert_batch_decode;
    if (!args.bank || !args.input || !args.routes || !args.pout || !args.rawdots || !args.plan_buf ||
        !args.gate_status || !args.tok_a8.codes || !args.tok_a8.deltas || !args.tok_a8.sums ||
        !args.inner_a8.codes || !args.inner_a8.deltas || !args.inner_a8.sums ||
        args.rows == 0U || args.top_k == 0U) {
        return hipErrorInvalidValue;
    }
    const auto& bank = *args.bank;
    if (!bank.gate.codes || !bank.gate.steps || !bank.up.codes || !bank.up.steps ||
        !bank.down.codes || !bank.down.steps || bank.experts == 0U || bank.experts > 1024U ||
        !supported_shape(bank.hidden, bank.inter) || !args.expert_range.valid_for(bank.experts)) {
        return hipErrorInvalidValue;
    }
    const std::uint64_t assignments64 = std::uint64_t{args.rows} * args.top_k;
    if (assignments64 == 0U || assignments64 > std::numeric_limits<unsigned>::max()) {
        return hipErrorInvalidValue;
    }
    const unsigned assignments = static_cast<unsigned>(assignments64);
    const unsigned tiles = args.compact_plan
        ? grouped::tile_capacity(args.rows, args.top_k, bank.experts)
        : assignments;
    if (tiles == 0U || tiles > 65535U) {
        return hipErrorInvalidValue;
    }
    const std::size_t tok_blocks = std::size_t{args.rows} * (bank.hidden / kBlock);
    const std::size_t act_blocks = std::size_t{assignments} * (bank.inter / kBlock);
    const std::size_t swiglu_blocks = (act_blocks + 15U) / 16U;
    if ((tok_blocks + 15U) / 16U > 0x7FFFFFFFU || swiglu_blocks == 0U || swiglu_blocks > 0x7FFFFFFFU) {
        return hipErrorInvalidValue;
    }
    if (args.compact_plan) {
        if (args.plan_bytes < grouped::compact_tile_bytes(args.rows, args.top_k, bank.experts)) {
            return hipErrorInvalidValue;
        }
    } else {
        if (!grouped::row_mask::admits(args.rows, args.top_k) || args.plan_bytes < grouped::row_mask::plan_bytes) {
            return hipErrorInvalidValue;
        }
    }

    const bool range_active = args.expert_range.active();
    grouped::CompactOutput compact_out{};
    auto* mask_plan = static_cast<grouped::row_mask::Plan*>(args.plan_buf);
    if (args.compact_plan) {
        compact_out = grouped::compact_tile_output(static_cast<unsigned*>(args.plan_buf), args.rows, args.top_k, bank.experts);
        if (range_active) {
            compact_out.expert_base = args.expert_range.first;
            const grouped::CompactRoutes routes{args.routes, nullptr, assignments, args.top_k,
                                                args.expert_range.first, args.expert_range.end};
            if (bank.experts <= 512U) {
                STRIX_HIP_LAUNCH(Wave32, detail::checked_compact_tiles_range<512U, 512U, kInvalidRouteFlag>
                    <<<1U, 512U, 0, stream>>>(routes, compact_out, args.expert_range.total_experts, args.gate_status));
            } else {
                STRIX_HIP_LAUNCH(Wave32, detail::checked_compact_tiles_range<1024U, 1024U, kInvalidRouteFlag>
                    <<<1U, 1024U, 0, stream>>>(routes, compact_out, args.expert_range.total_experts, args.gate_status));
            }
        } else {
            const grouped::CompactRoutes routes{args.routes, nullptr, assignments, args.top_k, 0U, bank.experts};
            if (bank.experts <= 512U) {
                STRIX_HIP_LAUNCH(Wave32, grouped::checked_compact_tiles<512U, 512U, kInvalidRouteFlag>
                    <<<1U, 512U, 0, stream>>>(routes, compact_out, args.gate_status));
            } else {
                STRIX_HIP_LAUNCH(Wave32, grouped::checked_compact_tiles<1024U, 1024U, kInvalidRouteFlag>
                    <<<1U, 1024U, 0, stream>>>(routes, compact_out, args.gate_status));
            }
        }
    } else if (range_active) {
        STRIX_HIP_LAUNCH(Wave32, detail::row_mask_tiles_range<kInvalidRouteFlag>
            <<<1U, grouped::row_mask::max_assignments, 0, stream>>>(
                args.routes, args.rows, args.top_k, args.expert_range.total_experts,
                args.expert_range.first, args.expert_range.end, mask_plan, args.gate_status));
    } else {
        STRIX_HIP_LAUNCH(Wave32, grouped::row_mask_tiles<kInvalidRouteFlag>
            <<<1U, grouped::row_mask::max_assignments, 0, stream>>>(
                args.routes, args.rows, args.top_k, bank.experts, mask_plan, args.gate_status));
    }
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return e;

    e = enqueue_quantise_input_w4a8(args.input, args.rows, bank.hidden, args.tok_a8, args.gate_status, stream);
    if (e != hipSuccess) return e;

    constexpr unsigned kWaves = 2U;
    constexpr unsigned kColsPerCta = kWaves * kTileCols;  // 32
    if (args.compact_plan) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::gemv_w4a8_union_kernel<kWaves, true, grouped::CompactOutput, ChunkRows>),
                             dim3(bank.inter / kColsPerCta, 2U, tiles), dim3(32U * kWaves), 0, stream,
                             bank.gate, bank.up, compact_out, args.tok_a8, args.pout, args.gate_status,
                             bank.experts, args.top_k, bank.inter, bank.hidden);
    } else {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::gemv_w4a8_union_kernel<kWaves, true, const grouped::row_mask::Plan*, ChunkRows>),
                             dim3(bank.inter / kColsPerCta, 2U, tiles), dim3(32U * kWaves), 0, stream,
                             bank.gate, bank.up, static_cast<const grouped::row_mask::Plan*>(mask_plan),
                             args.tok_a8, args.pout, args.gate_status, bank.experts, args.top_k, bank.inter, bank.hidden);
    }
    if ((e = hipGetLastError()) != hipSuccess) return e;

    unsigned* const down_status = args.down_status ? args.down_status : args.gate_status;
    const dim3 swiglu_grid(static_cast<unsigned>(swiglu_blocks));
    if (range_active) {
        if (args.swiglu_limit != ::strix::moe::kSwigluNoClamp) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::swiglu_quantise_w4a8_fwht128_range_kernel<true>),
                                 swiglu_grid, dim3(256U), 0, stream,
                                 args.pout, args.routes, assignments, bank.inter,
                                 args.expert_range.total_experts, args.expert_range.first, args.expert_range.end,
                                 args.swiglu_limit, args.gate_status, args.inner_a8, down_status);
        } else {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::swiglu_quantise_w4a8_fwht128_range_kernel<false>),
                                 swiglu_grid, dim3(256U), 0, stream,
                                 args.pout, args.routes, assignments, bank.inter,
                                 args.expert_range.total_experts, args.expert_range.first, args.expert_range.end,
                                 0.0F, args.gate_status, args.inner_a8, down_status);
        }
    } else if (args.swiglu_limit != ::strix::moe::kSwigluNoClamp) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::swiglu_quantise_w4a8_fwht128_kernel<true>),
                             swiglu_grid, dim3(256U), 0, stream,
                             args.pout, assignments, bank.inter, args.swiglu_limit, args.gate_status,
                             args.inner_a8, down_status);
    } else {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::swiglu_quantise_w4a8_fwht128_kernel<false>),
                             swiglu_grid, dim3(256U), 0, stream,
                             args.pout, assignments, bank.inter, 0.0F, args.gate_status,
                             args.inner_a8, down_status);
    }
    if ((e = hipGetLastError()) != hipSuccess) return e;

    if (args.compact_plan) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::gemv_w4a8_union_kernel<kWaves, false, grouped::CompactOutput, ChunkRows>),
                             dim3(bank.hidden / kColsPerCta, tiles), dim3(32U * kWaves), 0, stream,
                             bank.down, bank.down, compact_out, args.inner_a8, args.rawdots, down_status,
                             bank.experts, args.top_k, bank.hidden, bank.inter);
    } else {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::gemv_w4a8_union_kernel<kWaves, false, const grouped::row_mask::Plan*, ChunkRows>),
                             dim3(bank.hidden / kColsPerCta, tiles), dim3(32U * kWaves), 0, stream,
                             bank.down, bank.down, static_cast<const grouped::row_mask::Plan*>(mask_plan),
                             args.inner_a8, args.rawdots, down_status, bank.experts, args.top_k, bank.hidden, bank.inter);
    }
    return hipGetLastError();
}

inline hipError_t enqueue_decode_w4a8_union(const DecodeUnionArgs& args, hipStream_t stream) {
    // Only the assignment capacity changes. Each output keeps its K traversal and lane reduction.
    static const bool chunk4 = ::strix::envcfg::flag("STRIX_HY4_W4A8_CHUNK4", false);
    if (chunk4 && args.rows <= 4U) return enqueue_decode_w4a8_union_impl<4U>(args, stream);
    return enqueue_decode_w4a8_union_impl<kDecodeChunkRows>(args, stream);
}

#endif  // defined(__HIPCC__)

}  // namespace strix::moe_core::int4_g128_w4a4

#undef STRIX_G128_W4A4_HD
