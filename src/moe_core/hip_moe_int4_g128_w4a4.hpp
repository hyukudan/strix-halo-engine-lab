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
#include "core/iu4a4_rot.hpp"
#include "strix/moe/activation_policy.hpp"
#include "strix/moe_route_bf16.hpp"
#include "strix/weight/formats/int4_g128.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__HIPCC__)
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/hip_wave32_dpp.hpp"
#include <hip/hip_runtime.h>
#define STRIX_G128_W4A4_HD __host__ __device__
#else
#define STRIX_G128_W4A4_HD
#endif

namespace strix::moe_core::int4_g128_w4a4 {

namespace rot = ::strix::core::iu4a4_rot;
namespace g128 = ::strix::weight::int4_g128;

inline constexpr const char* kContractIdentity = "moe-int4-g128-w4a4-iu4-s64-v1";
inline constexpr unsigned kBlock = rot::kBlock;                    // 128
inline constexpr unsigned kGroupA = rot::kGroupA;                  // 32
inline constexpr unsigned kGroupsPerBlock = rot::kGroupsPerBlock;  // 4
inline constexpr unsigned kTileCols = 16U;                         // WMMA N-tile width
inline constexpr unsigned kBatchCap = 64U;                         // 4 x 16-row WMMA sub-batches
inline constexpr unsigned kPhaseBlocks = 12U;                      // 12 x 128 = 1536 in 1 phase (54.5 KiB LDS)
inline constexpr unsigned kNonFiniteFlag = 1U;

static_assert(kBlock == g128::kGroupSize, "FWHT-128 block must match int4_g128 group size");
static_assert(kGroupsPerBlock == 4U, "128-block splits into 4 x 32-element activation groups");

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

#if defined(__HIPCC__)

// --- Device structures & kernels ---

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

// --- 3. 1-Phase 64-Row LDS Stage & v_wmma_i32_16x16x16_iu4 Inner Loop ---
// For PhaseBlocks = 12 (K = 1536):
//   a:    12 * 4 * 4 * 16 * 16 B = 49,152 B (48.0 KiB)
//   u:    12 * 4 * 16 * 4 B      =  3,072 B ( 3.0 KiB)
//   base: 12 * 4 * 16 * 4 B      =  3,072 B ( 3.0 KiB)
// Total = 55,296 B (54.0 KiB) -> 1 phase for K <= 1536, ZERO mid-K __syncthreads()!
template <unsigned PhaseBlocks>
struct WmmaRowsStage64Iu4 {
    I4 a[PhaseBlocks][kGroupsPerBlock][4U][16U];
    std::uint32_t u[PhaseBlocks][4U][16U];
    float base[PhaseBlocks][4U][16U];
};

static_assert(sizeof(WmmaRowsStage64Iu4<kPhaseBlocks>) == 55296U);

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
// zero weight unpacking, 16-clk v_wmma_i32_16x16x16_iu4, and 1 FP32 convert+mul+fma per 128 elements!
template <unsigned PhaseBlocks, bool NtW = false>
__device__ __forceinline__ void iu4_chains_s64_phase(
    const std::uint8_t* __restrict__ w_tile_codes,
    const float* __restrict__ w_tile_steps,
    unsigned b_base,
    unsigned phase_blocks,
    const WmmaRowsStage64Iu4<PhaseBlocks>& s,
    unsigned sub_batches,
    unsigned l16,
    unsigned h,
    float (&acc)[4][8]) {
    const I4* const w_base =
        reinterpret_cast<const I4*>(w_tile_codes + std::size_t{b_base} * 1024U) + l16;
    const F4* const s_base =
        reinterpret_cast<const F4*>(w_tile_steps + std::size_t{b_base} * 16U + h * 8U);

    const auto load_w = [&](unsigned idx_g) __attribute__((always_inline)) {
        return load_vec<NtW>(w_base + std::size_t{idx_g} * 16U);
    };

    const I8 zero{0, 0, 0, 0, 0, 0, 0, 0};
    I4 w_cur = load_w(0U);
    const unsigned total_g = phase_blocks * kGroupsPerBlock;

#pragma unroll 1
    for (unsigned lb = 0U; lb < phase_blocks; ++lb) {
        std::uint32_t ub[4];
#pragma unroll
        for (unsigned sb = 0U; sb < 4U; ++sb) {
            ub[sb] = (sb < sub_batches) ? s.u[lb][sb][l16] : 0x01010101U;
        }
        I8 t[4];
        F4 s0{}, s1{};

#pragma unroll
        for (unsigned g = 0U; g < kGroupsPerBlock; ++g) {
            const unsigned cur_g = lb * kGroupsPerBlock + g;
            I4 w_nxt = w_cur;
            if (cur_g + 1U < total_g) w_nxt = load_w(cur_g + 1U);
            if (g == kGroupsPerBlock - 1U) {
                const F4* sp = s_base + std::size_t{lb} * 4U;
                s0 = load_vec<NtW>(sp);
                s1 = load_vec<NtW>(sp + 1U);
            }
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
                const int ug = static_cast<int>((ub[sb] >> (8U * g)) & 255U);
#pragma unroll
                for (unsigned e = 0U; e < 8U; ++e) {
                    t[sb][e] = (g == 0U) ? __mul24(ug, c[e]) : (__mul24(ug, c[e]) + t[sb][e]);
                }
                x_cur = x_nxt;
            }
            w_cur = w_nxt;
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

// --- 4. Project (Gate/Up) 1-Phase 64-Row Kernel with Fused SwiGLU + FWHT-128 + IU4 Quantize ---
// Waves = 16 -> 8 gate waves + 8 up waves -> Outs = 128 output columns = EXACTLY ONE fwht128 block per CTA!
// Grid: x = outputs / 128, y = num_batches (all 12 output blocks of one CSR batch share prompt rows in MALL).
template <unsigned Waves = 16U, bool NtW = false>
__global__ __launch_bounds__(32U * Waves) __attribute__((amdgpu_waves_per_eu(8, 8)))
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
    constexpr unsigned kOuts = 8U * Waves;       // 128
    constexpr unsigned kTileStride = kOuts + 4U; // 132 (padded for bank-conflict-free float4 reads)
    const unsigned bx = blockIdx.y;
    const unsigned by = blockIdx.x;
    if (bx >= csr.summary[2]) return;
    const unsigned batch_begin = csr.begins[bx];
    const unsigned count = csr.begins[bx + 1U] - batch_begin;
    if (count == 0U || count > kBatchCap) return;
    const unsigned expert = csr.experts[bx];
    const unsigned sub_batches = (count + 15U) >> 4U;

    __shared__ union {
        WmmaRowsStage64Iu4<kPhaseBlocks> s;
        float tile[2U][32U][kTileStride];  // 2 * 32 * 132 * 4 = 33,792 B <= 55,296 B
    } lds;
    __shared__ unsigned row_of[kBatchCap];

    if (threadIdx.x < count) {
        row_of[threadIdx.x] = csr.rows[batch_begin + threadIdx.x];
    }
    __syncthreads();

    const unsigned lane = threadIdx.x & 31U;
    const unsigned wave = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x >> 5U)));
    const unsigned l16 = lane & 15U;
    const unsigned h = lane >> 4U;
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
    for (unsigned b0 = 0U; b0 < blocks; b0 += kPhaseBlocks) {
        if (b0 != 0U) __syncthreads();
        const unsigned phase_blocks = (blocks - b0 < kPhaseBlocks) ? (blocks - b0) : kPhaseBlocks;
        stage_rows64_iu4<kPhaseBlocks>(
            lds.s, count, sub_batches, phase_blocks, 32U * Waves,
            [&](unsigned a) { return tok_act.codes + std::size_t{row_of[a]} * row_code_stride + std::size_t{b0} * 64U; },
            [&](unsigned a) { return tok_act.u + std::size_t{row_of[a]} * blocks + b0; },
            [&](unsigned a) { return tok_act.base + std::size_t{row_of[a]} * blocks + b0; });
        __syncthreads();
        iu4_chains_s64_phase<kPhaseBlocks, NtW>(
            w_tile_codes, w_tile_steps, b0, phase_blocks, lds.s, sub_batches, l16, h, acc);
    }

    // Fused epilogue in 2 halves (rows [0..31], then [32..63] if count > 32):
    // 16 waves = 32 half-waves -> 1 half-wave per row -> SwiGLU + fwht128 + iu4 quantize in registers!
    const unsigned half_id = threadIdx.x >> 4U;  // 0..31 (row within epilogue half)
    const unsigned sub = threadIdx.x & 15U;      // 0..15 (8 cols: sub*8 .. sub*8+7)
    const unsigned out_blocks = outputs / kBlock;
    const std::size_t inner_code_stride = outputs / 2U;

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

        const unsigned hb = lane & 16U;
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

    run_epilogue_half(0U, acc[0], acc[1]);
    if (count > 32U) run_epilogue_half(32U, acc[2], acc[3]);
}

// --- 5. Down 1-Phase 64-Row Kernel with Coalesced Wave-Private LDS Store Epilogue ---
// Waves = 16 -> 16 waves = 256 hidden output columns per CTA (handles any hidden % 128 == 0 via live_wave guard).
// Reads sequential CSR-ordered inner_act (resident in 32 MiB MALL!) and writes rawdots in FP32 or compact BF16.
template <unsigned Waves = 16U, bool CompactBf16 = true, bool NtW = false>
__global__ __launch_bounds__(32U * Waves) __attribute__((amdgpu_waves_per_eu(8, 8)))
void down_prefill_w4a4_stage64(
    W4A4Matrix down,
    ActImage inner_act,
    CsrView csr,
    void* __restrict__ rawdots_base,
    std::size_t rawdots_row_stride_bytes,
    unsigned hidden,
    unsigned width) {
#pragma clang fp contract(off)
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
        WmmaRowsStage64Iu4<kPhaseBlocks> s;
        float st[Waves][16U][kDownStageStride];  // 16 * 16 * 20 * 4 = 20,480 B <= 55,296 B
    } lds;
    __shared__ unsigned row_of[kBatchCap], slot_of[kBatchCap];

    if (threadIdx.x < count) {
        row_of[threadIdx.x] = csr.rows[batch_begin + threadIdx.x];
        slot_of[threadIdx.x] = csr.slots[batch_begin + threadIdx.x];
    }
    __syncthreads();

    const unsigned lane = threadIdx.x & 31U;
    const unsigned wave = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x >> 5U)));
    const unsigned l16 = lane & 15U;
    const unsigned h = lane >> 4U;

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
    for (unsigned b0 = 0U; b0 < blocks; b0 += kPhaseBlocks) {
        if (b0 != 0U) __syncthreads();
        const unsigned phase_blocks = (blocks - b0 < kPhaseBlocks) ? (blocks - b0) : kPhaseBlocks;
        stage_rows64_iu4<kPhaseBlocks>(
            lds.s, count, sub_batches, phase_blocks, 32U * Waves,
            [&](unsigned a) {
                return inner_act.codes + std::size_t{batch_begin + a} * inner_code_stride + std::size_t{b0} * 64U;
            },
            [&](unsigned a) { return inner_act.u + std::size_t{batch_begin + a} * blocks + b0; },
            [&](unsigned a) { return inner_act.base + std::size_t{batch_begin + a} * blocks + b0; });
        __syncthreads();
        if (live_wave) {
            iu4_chains_s64_phase<kPhaseBlocks, NtW>(
                w_tile_codes, w_tile_steps, b0, phase_blocks, lds.s, sub_batches, l16, h, acc);
        }
    }

    // All waves finish reading lds.s before reusing union LDS for coalesced wave-private epilogue stores.
    __syncthreads();
    if (!live_wave) return;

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
        n == 0U || (n % kTileCols) != 0U || k == 0U || (k % kBlock) != 0U || k > rot::kMaxInputs) {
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
    const dim3 grid(static_cast<unsigned>((total_blocks + 15U) / 16U));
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
};

// Launches the full 3-kernel W4A4 IU4 MoE prefill pass (quantise_input -> project_stage64 -> down_stage64).
// Assumes `args.csr` is already populated on `stream` with batch cap <= 64.
inline hipError_t enqueue_prefill_w4a4_stage64(const PrefillLaunchArgs& args, hipStream_t stream) {
    if (!args.bank || !args.input || !args.workspace || !args.rawdots ||
        !args.csr.summary || !args.csr.rows || !args.csr.slots || !args.csr.experts || !args.csr.begins) {
        return hipErrorInvalidValue;
    }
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

    if (args.nontemporal_weights) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::project_prefill_w4a4_stage64<kWaves, true>),
                             project_grid, dim3(32U * kWaves), 0, stream,
                             bank.gate, bank.up, tok_act, inner_act, args.csr,
                             bank.hidden, bank.inter, args.swiglu_limit, args.status);
    } else {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::project_prefill_w4a4_stage64<kWaves, false>),
                             project_grid, dim3(32U * kWaves), 0, stream,
                             bank.gate, bank.up, tok_act, inner_act, args.csr,
                             bank.hidden, bank.inter, args.swiglu_limit, args.status);
    }
    if ((e = hipGetLastError()) != hipSuccess) return e;

    if (args.compact_bf16) {
        if (args.nontemporal_weights) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::down_prefill_w4a4_stage64<kWaves, true, true>),
                                 down_grid, dim3(32U * kWaves), 0, stream,
                                 bank.down, inner_act, args.csr, args.rawdots, args.rawdots_row_stride_bytes,
                                 bank.hidden, bank.inter);
        } else {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::down_prefill_w4a4_stage64<kWaves, true, false>),
                                 down_grid, dim3(32U * kWaves), 0, stream,
                                 bank.down, inner_act, args.csr, args.rawdots, args.rawdots_row_stride_bytes,
                                 bank.hidden, bank.inter);
        }
    } else {
        if (args.nontemporal_weights) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::down_prefill_w4a4_stage64<kWaves, false, true>),
                                 down_grid, dim3(32U * kWaves), 0, stream,
                                 bank.down, inner_act, args.csr, args.rawdots, args.rawdots_row_stride_bytes,
                                 bank.hidden, bank.inter);
        } else {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::down_prefill_w4a4_stage64<kWaves, false, false>),
                                 down_grid, dim3(32U * kWaves), 0, stream,
                                 bank.down, inner_act, args.csr, args.rawdots, args.rawdots_row_stride_bytes,
                                 bank.hidden, bank.inter);
        }
    }
    return hipGetLastError();
}

#endif  // defined(__HIPCC__)

}  // namespace strix::moe_core::int4_g128_w4a4

#undef STRIX_G128_W4A4_HD
