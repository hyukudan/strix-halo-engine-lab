#pragma once
// Internal device structures, TP2 geometry, weight format descriptors, and shared HIP Wave32 kernels
// for strix::nemotron_cascade3::HipEngine (gfx1151, 1x Strix Halo & 2x Strix Halo TP2).

#include "strix/nemotron_cascade3/hip_engine.hpp"

#include <hip/hip_runtime.h>

#include "ops/recur/mamba2_chunk_hip.hpp"
#include "ops/recur/mamba2_step_hip.hpp"
#include "strix/hip_wave32_dpp.hpp"
#include "strix/weight/formats/scalar_float.hpp"
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
#include "core/hip_screened_head.hpp"
#include "strix/env_flags.hpp"
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::nemotron_cascade3::hip_detail {

namespace m2 = ::strix::ops::recur::mamba2;

inline void check_hip(hipError_t err, const char* expr, int line) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("nemotron_cascade3 HIP error at line ") + std::to_string(line) +
                                 " (" + expr + "): " + hipGetErrorString(err));
    }
}

#define C3_HIP_CK(expr) ::strix::nemotron_cascade3::hip_detail::check_hip((expr), #expr, __LINE__)

// Tag kinds passed to HipAllReduceFn / HipAllReduceAddFn / HipExchangeBytesFn.
inline constexpr std::uint32_t kAllReduceTagMamba = 1U;
inline constexpr std::uint32_t kAllReduceTagAttn = 2U;
inline constexpr std::uint32_t kAllReduceTagMoe = 3U;
inline constexpr std::uint32_t kExchangeTagArgmax = 4U;
inline constexpr std::uint32_t kExchangeTagLogits = 5U;

// Block sizes for SoA 16B-aligned in-memory quantized linear formats (group-32 Q8_0 and symmetric INT4).
inline constexpr std::uint32_t kQuantBlockElems = 32U;

[[nodiscard]] inline constexpr WeightFormat effective_weight_format(WeightFormat requested,
                                                                    std::uint32_t in_dim) noexcept {
    if ((requested == WeightFormat::q8_0 || requested == WeightFormat::int4) && (in_dim % kQuantBlockElems) != 0U) {
        return WeightFormat::bf16;
    }
    return requested;
}

[[nodiscard]] inline constexpr bool format_uses_fp16_act(WeightFormat fmt) noexcept {
    return fmt != WeightFormat::bf16;
}

[[nodiscard]] inline constexpr std::size_t matrix_data_row_bytes(WeightFormat fmt, std::uint32_t in_dim) noexcept {
    switch (fmt) {
    case WeightFormat::bf16:
    case WeightFormat::fp16:
        return static_cast<std::size_t>(in_dim) * 2U;
    case WeightFormat::q8_0: {
        const std::size_t raw = static_cast<std::size_t>(in_dim);
        // Break power-of-2 L2/DRAM channel stride conflicts (e.g. 1024/2048/4096 B) while staying 64B aligned.
        return (raw >= 1024U && (raw & 255U) == 0U) ? (raw + 64U) : raw;
    }
    case WeightFormat::int4: {
        const std::size_t raw = static_cast<std::size_t>(in_dim / 2U);
        return (raw >= 1024U && (raw & 255U) == 0U) ? (raw + 64U) : raw;
    }
    }
    return static_cast<std::size_t>(in_dim) * 2U;
}

[[nodiscard]] inline constexpr std::size_t matrix_scale_row_elems(WeightFormat fmt, std::uint32_t in_dim) noexcept {
    if (fmt == WeightFormat::q8_0 || fmt == WeightFormat::int4) {
        return static_cast<std::size_t>(in_dim / kQuantBlockElems);
    }
    return 0U;
}

// One row-major device linear matrix W[out_dim, in_dim] in BF16 / FP16 / SoA Q8_0 / SoA INT4.
// For SoA Q8_0: `data` is contiguous int8_t[out_dim, in_dim] (16B-aligned rows), `scales` is FP16[out_dim, in_dim/32].
// For SoA INT4: `data` is contiguous packed nibbles [out_dim, in_dim/2] (low=2k, high=2k+1, biased +8, 16B-aligned),
//               `scales` is FP16[out_dim, in_dim/32].
// Optional rotated W4A4 (IU4) dense weight shadow for opt-in --iu4-dense-turbo prefill.
struct TurboDenseWeight {
    std::uint8_t* codes = nullptr;
    float* steps = nullptr;
    std::uint32_t in_dim = 0U;
    std::uint32_t out_dim = 0U;

    [[nodiscard]] bool valid() const noexcept {
        return codes != nullptr && steps != nullptr && in_dim > 0U && out_dim > 0U;
    }
};

struct MatrixWeight {
    std::uint8_t* data = nullptr;
    std::uint16_t* scales = nullptr;
    std::uint32_t out_dim = 0U;
    std::uint32_t in_dim = 0U;
    WeightFormat format = WeightFormat::bf16;
    std::size_t row_bytes = 0U;
    std::size_t scale_row_elems = 0U;
    std::size_t total_bytes = 0U;
    TurboDenseWeight turbo{};

    [[nodiscard]] const std::uint16_t* as_u16() const noexcept {
        return reinterpret_cast<const std::uint16_t*>(data);
    }
    [[nodiscard]] std::uint16_t* as_u16_mut() noexcept {
        return reinterpret_cast<std::uint16_t*>(data);
    }
};

// Bank of E contiguous experts of identical MatrixWeight geometry (experts_up / experts_down).
struct ExpertBankWeight {
    std::uint8_t* data = nullptr;
    std::uint16_t* scales = nullptr;
    std::uint32_t num_experts = 0U;
    std::uint32_t out_dim = 0U;
    std::uint32_t in_dim = 0U;
    WeightFormat format = WeightFormat::bf16;
    std::size_t row_bytes = 0U;
    std::size_t scale_row_elems = 0U;
    std::size_t expert_bytes = 0U;
    std::size_t expert_scale_elems = 0U;
    std::size_t total_bytes = 0U;

    [[nodiscard]] MatrixWeight expert_view(std::uint32_t local_expert) const noexcept {
        return MatrixWeight{
            data + static_cast<std::size_t>(local_expert) * expert_bytes,
            scales ? (scales + static_cast<std::size_t>(local_expert) * expert_scale_elems) : nullptr,
            out_dim,
            in_dim,
            format,
            row_bytes,
            scale_row_elems,
            expert_bytes + expert_scale_elems * sizeof(std::uint16_t),
        };
    }
};

// Grouped MoE prefill M-tile descriptor for single-launch batched WMMA across all owned experts.
struct MoeTileDesc {
    std::uint32_t local_expert = 0U;
    std::uint32_t row_off = 0U;
    std::uint32_t row_cnt = 0U;
};

// Argmax pair (value, token_id) for TP2 vocab-sharded LM head reduction.
struct alignas(8) ArgmaxPair {
    float val = 0.0f;
    std::uint32_t id = 0xFFFFFFFFU;
};

struct MambaLayerDevice {
    MatrixWeight in_proj{};          // [local_in_proj_w, hidden]
    MatrixWeight out_proj{};         // [hidden, local_d_inner]
    float* conv_weight = nullptr;    // [local_conv_ch, conv_kernel] FP32
    float* conv_bias = nullptr;      // [local_conv_ch] FP32 (nullptr if !config.conv_bias)
    float* dt_bias = nullptr;        // [local_heads] FP32
    float* a_log = nullptr;          // [local_heads] FP32 (raw A_log; mamba2_{step,chunk}_hip computes -exp(a_log))
    float* ssm_d = nullptr;          // [local_heads] FP32
    float* norm_weight = nullptr;    // [local_d_inner] FP32

    [[nodiscard]] m2::Mamba2LayerWeightsView weights_view() const noexcept {
        return m2::Mamba2LayerWeightsView{
            conv_weight,
            conv_bias,
            dt_bias,
            a_log,
            ssm_d,
            norm_weight,
        };
    }
};

struct AttentionLayerDevice {
    MatrixWeight qkv_proj{};         // [local_q_w + 2 * local_kv_w, hidden] (concatenated Q_r | K_r | V_r)
    MatrixWeight o_proj{};           // [hidden, local_q_w]
};

// Resident rotated W4A4 (IU4) expert bank for opt-in --moe-iu4-turbo prefill.
struct TurboExpertBankDevice {
    std::uint8_t* up_codes = nullptr;
    float* up_steps = nullptr;
    std::uint8_t* down_codes = nullptr;
    float* down_steps = nullptr;
    std::uint32_t num_experts = 0U;
    std::uint32_t hidden = 0U;
    std::uint32_t inter = 0U;
    std::uint32_t inter_padded = 0U;
    std::size_t up_code_stride = 0U;
    std::size_t up_step_stride = 0U;
    std::size_t down_code_stride = 0U;
    std::size_t down_step_stride = 0U;

    [[nodiscard]] bool valid() const noexcept {
        return up_codes != nullptr && up_steps != nullptr &&
               down_codes != nullptr && down_steps != nullptr && num_experts > 0U;
    }
};

struct MoeLayerDevice {
    float* router_weight = nullptr;  // [n_routed_experts, hidden] FP32 (replicated exact router)
    std::uint16_t* router_weight_f16 = nullptr; // [n_routed_experts, hidden] FP16 shadow (turbo WMMA router)
    float* router_bias = nullptr;    // [n_routed_experts] FP32 (e_score_correction_bias)
    MatrixWeight shared_up{};        // [local_shared_inter, hidden]
    MatrixWeight shared_down{};      // [hidden, local_shared_inter]
    ExpertBankWeight experts_up{};   // [local_n_experts, local_moe_inter, hidden]
    ExpertBankWeight experts_down{}; // [local_n_experts, hidden, local_moe_inter]
    TurboExpertBankDevice turbo_experts{};  // Allocated only when moe_iu4_turbo_active
};

struct LayerDevice {
    LayerKind kind = LayerKind::mamba2;
    std::uint32_t kind_index = 0U;          // index within mamba / attention / moe list
    std::uint16_t* norm_weight = nullptr;   // [hidden] BF16
    MambaLayerDevice mamba{};
    AttentionLayerDevice attn{};
    MoeLayerDevice moe{};
};

// Full + rank-local geometry for TP1 (world_size=1) and TP2 (world_size=2).
struct TpGeometry {
    std::uint32_t world_size = 1U;
    std::uint32_t rank = 0U;
    MoeTpStrategy moe_strategy = MoeTpStrategy::tp_split;

    // Mamba-2 (64->32 heads, 8->4 groups, 4096->2048 d_inner, 6144->3072 conv_ch, 10304->5152 in_proj)
    m2::Mamba2Shape mamba_full{};
    m2::Mamba2Shape mamba_local{};
    m2::Mamba2TpSlice mamba_slice{};

    // NoPE GQA Attention (32->16 Q heads, 2->1 KV head, group=16 invariant, zero KV replication)
    std::uint32_t local_q_heads = 0U;
    std::uint32_t local_kv_heads = 0U;
    std::uint32_t q_head_begin = 0U;
    std::uint32_t kv_head_begin = 0U;
    std::uint32_t local_q_w = 0U;
    std::uint32_t local_kv_w = 0U;
    std::uint32_t local_qkv_w = 0U;
    std::uint32_t kv_cache_positions = 0U;  // max_positions rounded up to multiple of 16 for flash attention

    // Unary ReLU^2 MoE (tp_split: 1856->928 routed + 3712->1856 shared; ep_experts: 128->64 experts + 3712->1856 shared)
    std::uint32_t local_shared_inter = 0U;
    std::uint32_t shared_inter_begin = 0U;
    std::uint32_t local_moe_inter = 0U;
    std::uint32_t moe_inter_begin = 0U;
    std::uint32_t local_n_experts = 0U;
    std::uint32_t expert_begin = 0U;

    // Optional TP2 vocab-sharded LM head (131072 -> 65536 rows/rank)
    bool lm_head_sharded = false;
    std::uint32_t local_vocab = 0U;
    std::uint32_t vocab_begin = 0U;
};

[[nodiscard]] inline TpGeometry make_tp_geometry(const Config& c, const HipEngineOptions& opt) {
    if (opt.world_size != 1U && opt.world_size != 2U) {
        throw std::invalid_argument("nemotron_cascade3 HIP: world_size must be 1 or 2");
    }
    if (opt.rank >= opt.world_size) {
        throw std::invalid_argument("nemotron_cascade3 HIP: rank must be < world_size");
    }
    if (opt.world_size > 1U && !opt.all_reduce && !opt.all_reduce_add && !opt.all_reduce_add_norm) {
        throw std::invalid_argument(
            "nemotron_cascade3 HIP: all_reduce, all_reduce_add, or all_reduce_add_norm callback is required when world_size > 1");
    }

    const auto pat = c.pattern();
    TpGeometry g{};
    g.world_size = opt.world_size;
    g.rank = opt.rank;
    g.moe_strategy = opt.moe_tp_strategy;

    if (pat.mamba_count() > 0U) {
        g.mamba_full.local_heads = c.mamba_num_heads;
        g.mamba_full.head_dim = c.mamba_head_dim;
        g.mamba_full.state_size = c.ssm_state_size;
        g.mamba_full.local_groups = c.n_groups;
        g.mamba_full.conv_kernel = c.conv_kernel;
        g.mamba_full.chunk_size = c.chunk_size;
        g.mamba_full.conv_bias = c.conv_bias;
        g.mamba_full.norm_before_gate = c.norm_before_gate;
        g.mamba_full.rms_eps = c.rms_eps;
        g.mamba_full.dt_min = 0.0f;
        g.mamba_full.dt_max = std::numeric_limits<float>::infinity();
        if (!g.mamba_full.supports_tp(opt.world_size)) {
            throw std::invalid_argument("nemotron_cascade3 HIP: Mamba-2 head/group counts not divisible by world_size");
        }
        g.mamba_slice = m2::Mamba2TpSlice::make(g.mamba_full, opt.rank, opt.world_size);
        g.mamba_local = g.mamba_slice.local_shape;
    }

    if (pat.attention_count() > 0U) {
        if ((c.num_attention_heads % opt.world_size) != 0U || (c.num_key_value_heads % opt.world_size) != 0U) {
            throw std::invalid_argument("nemotron_cascade3 HIP: Attention Q/KV head counts not divisible by world_size");
        }
        g.local_q_heads = c.num_attention_heads / opt.world_size;
        g.local_kv_heads = c.num_key_value_heads / opt.world_size;
        g.q_head_begin = opt.rank * g.local_q_heads;
        g.kv_head_begin = opt.rank * g.local_kv_heads;
        g.local_q_w = g.local_q_heads * c.head_dim;
        g.local_kv_w = g.local_kv_heads * c.head_dim;
        g.local_qkv_w = g.local_q_w + 2U * g.local_kv_w;
        g.kv_cache_positions = (opt.max_positions + 15U) & ~15U;
    }

    if (pat.moe_count() > 0U) {
        if (c.n_shared_experts > 0U) {
            if ((c.shared_intermediate_size % opt.world_size) != 0U) {
                throw std::invalid_argument(
                    "nemotron_cascade3 HIP: shared_intermediate_size not divisible by world_size");
            }
            g.local_shared_inter = c.shared_intermediate_size / opt.world_size;
            g.shared_inter_begin = opt.rank * g.local_shared_inter;
        }
        if (opt.world_size == 1U || opt.moe_tp_strategy == MoeTpStrategy::tp_split) {
            if ((c.moe_intermediate_size % opt.world_size) != 0U) {
                throw std::invalid_argument("nemotron_cascade3 HIP: moe_intermediate_size not divisible by world_size");
            }
            g.local_moe_inter = c.moe_intermediate_size / opt.world_size;
            g.moe_inter_begin = opt.rank * g.local_moe_inter;
            g.local_n_experts = c.n_routed_experts;
            g.expert_begin = 0U;
        } else {
            if ((c.n_routed_experts % opt.world_size) != 0U) {
                throw std::invalid_argument("nemotron_cascade3 HIP: n_routed_experts not divisible by world_size");
            }
            g.local_moe_inter = c.moe_intermediate_size;
            g.moe_inter_begin = 0U;
            g.local_n_experts = c.n_routed_experts / opt.world_size;
            g.expert_begin = opt.rank * g.local_n_experts;
        }
    }

    if (opt.world_size == 2U && opt.shard_lm_head_tp && opt.exchange_bytes && (c.vocab % 2U) == 0U) {
        g.lm_head_sharded = true;
        g.local_vocab = c.vocab / 2U;
        g.vocab_begin = opt.rank * g.local_vocab;
    } else {
        g.lm_head_sharded = false;
        g.local_vocab = c.vocab;
        g.vocab_begin = 0U;
    }

    return g;
}

// ============================================================================
// Shared Host/Device scalar math & Wave32 DPP reduction primitives
// ============================================================================

__host__ __device__ __forceinline__ float c3_bf16_to_f32(std::uint16_t bits) noexcept {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16U;
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

__host__ __device__ __forceinline__ std::uint16_t c3_f32_to_bf16(float x) noexcept {
    return ::strix::weight::scalar_float::bf16_encode(x);
}

__host__ __device__ __forceinline__ float c3_fp16_to_f32(std::uint16_t bits) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<float>(__builtin_bit_cast(_Float16, bits));
#else
    const std::uint32_t sign = (static_cast<std::uint32_t>(bits) >> 15U) & 1U;
    const std::uint32_t exp = (static_cast<std::uint32_t>(bits) >> 10U) & 0x1FU;
    const std::uint32_t mant = static_cast<std::uint32_t>(bits) & 0x3FFU;
    std::uint32_t u = 0U;
    if (exp == 0U) {
        if (mant == 0U) {
            u = sign << 31U;
        } else {
            std::uint32_t m = mant;
            std::uint32_t e = 127U - 14U;
            while ((m & 0x400U) == 0U) {
                m <<= 1U;
                --e;
            }
            m &= 0x3FFU;
            u = (sign << 31U) | (e << 23U) | (m << 13U);
        }
    } else if (exp == 31U) {
        u = (sign << 31U) | 0x7F800000U | (mant << 13U);
    } else {
        u = (sign << 31U) | ((exp + 112U) << 23U) | (mant << 13U);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

__host__ __device__ __forceinline__ std::uint16_t c3_f32_to_fp16(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const float clamped = (x != x) ? x : fminf(65504.0f, fmaxf(-65504.0f, x));
    return __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(clamped));
#else
    std::uint32_t u = 0U;
    std::memcpy(&u, &x, sizeof(u));
    const std::uint32_t sign = (u >> 16U) & 0x8000U;
    const std::uint32_t abs_u = u & 0x7FFFFFFFU;
    if (abs_u > 0x7F800000U) {
        return static_cast<std::uint16_t>(sign | 0x7E00U | ((abs_u >> 13U) & 0x01FFU));  // qNaN
    }
    if (abs_u >= 0x477FE000U) {
        // Clamp finite overflow to max finite FP16 (65504.0 = 0x7BFF)
        return static_cast<std::uint16_t>(sign | 0x7BFFU);
    }
    if (abs_u < 0x38800000U) {
        // Subnormal or underflow to zero
        if (abs_u < 0x33000000U) return static_cast<std::uint16_t>(sign);
        const std::uint32_t exp = abs_u >> 23U;
        const std::uint32_t mant = (abs_u & 0x007FFFFFU) | 0x00800000U;
        const std::uint32_t shift = 113U - exp + 13U;
        const std::uint32_t half = 1U << (shift - 1U);
        const std::uint32_t mask = (1U << shift) - 1U;
        std::uint32_t rounded = (mant + half - 1U + ((mant >> shift) & 1U)) >> shift;
        (void)mask;
        return static_cast<std::uint16_t>(sign | rounded);
    }
    const std::uint32_t exp = (abs_u >> 23U) - 112U;
    const std::uint32_t mant = abs_u & 0x007FFFFFU;
    const std::uint32_t round_bias = 0x00000FFFU + ((mant >> 13U) & 1U);
    const std::uint32_t combined = (exp << 10U) + ((mant + round_bias) >> 13U);
    return static_cast<std::uint16_t>(sign | combined);
#endif
}

__device__ __forceinline__ float c3_wave32_sum(float v) noexcept {
    v += ::strix::hip_wave32_dpp::xor32<16U>(v);
    v += ::strix::hip_wave32_dpp::xor32<8U>(v);
    v += ::strix::hip_wave32_dpp::xor32<4U>(v);
    v += ::strix::hip_wave32_dpp::xor32<2U>(v);
    v += ::strix::hip_wave32_dpp::xor32<1U>(v);
    return v;
}

__device__ __forceinline__ float c3_wave32_max(float v) noexcept {
    v = fmaxf(v, ::strix::hip_wave32_dpp::xor32<16U>(v));
    v = fmaxf(v, ::strix::hip_wave32_dpp::xor32<8U>(v));
    v = fmaxf(v, ::strix::hip_wave32_dpp::xor32<4U>(v));
    v = fmaxf(v, ::strix::hip_wave32_dpp::xor32<2U>(v));
    v = fmaxf(v, ::strix::hip_wave32_dpp::xor32<1U>(v));
    return v;
}

__device__ __forceinline__ float c3_sigmoid(float x) noexcept {
    return (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}

__device__ __forceinline__ float c3_neg_inf() noexcept {
    return -__builtin_huge_valf();
}

__device__ __forceinline__ float c3_relu2(float x) noexcept {
    const float r = x > 0.0f ? x : 0.0f;
    return r * r;
}

#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
using Half2 = _Float16 __attribute__((ext_vector_type(2)));
using U4 = std::uint32_t __attribute__((ext_vector_type(4)));
using U2 = std::uint32_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float c3_fdot2(Half2 a, Half2 b, float acc) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_fdot2(a, b, acc, false);
#else
    return acc + static_cast<float>(a[0]) * static_cast<float>(b[0]) +
           static_cast<float>(a[1]) * static_cast<float>(b[1]);
#endif
}

// Unpacks byte `b` (0..3) of 8 packed biased-4-bit nibbles (q in 0..15, value = q - 8) to exact Half2 integers.
__device__ __forceinline__ Half2 c3_int4_byte_to_half2(std::uint32_t packed_word, unsigned b) noexcept {
    const std::uint32_t t = packed_word >> (8U * b);
    const std::uint32_t bits = (t & 0x0FU) | ((t & 0xF0U) << 12U) | 0x64006400U;
    constexpr _Float16 kBias = static_cast<_Float16>(1032.0F);
    return __builtin_bit_cast(Half2, bits) - Half2{kBias, kBias};
}

// Unpacks low (hi=0: bytes 0,1) or high (hi=1: bytes 2,3) pair of biased int8 (word ^ 0x80808080) to exact Half2 integers.
__device__ __forceinline__ Half2 c3_q8_pair_to_half2(std::uint32_t biased_word, unsigned hi) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const std::uint32_t bits = __builtin_amdgcn_perm(0x64646464U, biased_word, hi ? 0x04030402U : 0x04010400U);
#else
    const std::uint32_t s = hi ? (biased_word >> 16U) : biased_word;
    const std::uint32_t bits = 0x64006400U | (s & 0xFFU) | ((s & 0xFF00U) << 8U);
#endif
    constexpr _Float16 kBias = static_cast<_Float16>(1152.0F);
    return __builtin_bit_cast(Half2, bits) - Half2{kBias, kBias};
}
#endif

// ============================================================================
// Shared HIP launch wrappers (implemented in engine.hip)
// ============================================================================

enum class GemvEpilogue : std::uint8_t { none = 0, add_inplace = 1, relu2 = 2 };
enum class GemmEpilogue : std::uint8_t { none = 0, add_inplace = 1, relu2_to_16 = 2, weighted_atomic_add = 3 };

hipError_t launch_embedding_lookup_batch(const std::uint16_t* table_bf16, const std::uint32_t* token_ids,
                                         std::uint32_t rows, std::uint32_t hidden, float* out,
                                         hipStream_t stream);

// Single-launch RMSNorm with BF16 gain, optionally emitting FP32 (`out_f32` when `emit_f32`)
// and optional 16-bit (`out_16`: FP16 if out_is_f16 else BF16).
hipError_t launch_rmsnorm_bf16_gain(const float* x, const std::uint16_t* gain_bf16, float eps,
                                    std::uint32_t rows, std::uint32_t hidden,
                                    float* out_f32, std::uint16_t* out_16, bool out_is_f16,
                                    hipStream_t stream, bool emit_f32 = true);

hipError_t launch_f32_to_bf16(const float* src, std::uint16_t* dst, std::size_t count, hipStream_t stream);
hipError_t launch_f32_to_f16(const float* src, std::uint16_t* dst, std::size_t count, hipStream_t stream);

hipError_t launch_add_f32_inplace(float* dst, const float* src, std::size_t count, hipStream_t stream);

// Vectorized 2-row/Wave32 GEMV for C=1 supporting BF16, FP16, SoA Q8_0, and SoA INT4 weights.
// Uses x_f16 (native v_dot2_f32_f16) when weight.format != bf16 and x_f16 != nullptr; otherwise uses x_f32.
hipError_t launch_matrix_gemv(const MatrixWeight& weight, const float* x_f32, const std::uint16_t* x_f16,
                              float* y, GemvEpilogue epilogue, hipStream_t stream);

// Argmax over a single [local_vocab] FP32 logits row; deterministic lowest-index tie-break.
// Writes winning global token id (id_offset + local_id) to `out_id` and optionally `ArgmaxPair` to `out_pair`.
hipError_t launch_argmax_f32(const float* logits, std::uint32_t local_vocab, std::uint32_t id_offset,
                             float* partial_vals, std::uint32_t* partial_ids,
                             std::uint32_t* out_id, ArgmaxPair* out_pair, hipStream_t stream);

hipError_t launch_argmax_pair_reduce(const ArgmaxPair* local_pair, const ArgmaxPair* peer_pair,
                                     std::uint32_t* out_id, hipStream_t stream);

// Device-side router top-K selection over precomputed FP32 router logits [rows, E].
hipError_t launch_moe_router_topk_from_logits(const float* router_logits, const float* router_bias,
                                              std::uint32_t rows, std::uint32_t n_experts,
                                              std::uint32_t top_k, std::uint32_t n_group,
                                              std::uint32_t topk_group, bool norm_topk_prob,
                                              float routed_scaling_factor,
                                              std::uint32_t* out_ids, float* out_weights,
                                              hipStream_t stream);

// Multi-row WMMA GEMM (implemented in engine_prefill.hip):
//   C[M, N] = A[M, K] @ W[N, K]^T (+ C if epilogue == add_inplace, or relu2->16-bit to c_16 if relu2_to_16).
// `a_16` holds FP16 bits when format_uses_fp16_act(weight.format), else BF16 bits.
hipError_t launch_matrix_gemm_16_a(const MatrixWeight& weight, const std::uint16_t* a_16,
                                   float* c_f32, std::uint16_t* c_16,
                                   std::uint32_t M, GemmEpilogue epilogue, hipStream_t stream,
                                   std::uint32_t a_row_stride = 0U);

// Opt-in --moe-iu4-turbo load-time GPU requantizer (implemented in engine_prefill.hip):
// converts one SoA INT4 expert matrix [N, in_dim] (zero-padded to padded_in) into rotated IU4 codes + FP32 steps.
hipError_t launch_requantise_int4_soa_to_turbo(const MatrixWeight& src, std::uint32_t padded_in,
                                               std::uint8_t* dst_codes, float* dst_steps,
                                               hipStream_t stream);

// Opt-in turbo FP16 WMMA router weight converter (implemented in engine_prefill.hip):
hipError_t launch_convert_router_f32_to_f16(const float* router_w_f32, std::uint16_t* router_w_f16,
                                            std::size_t count, unsigned* overflow_flag, hipStream_t stream);

// Forward declarations of decode, prefill, and graph lifecycle helpers on HipEngine::Impl.
std::uint32_t run_decode_step(HipEngine::Impl& impl, std::uint32_t token_id, bool compute_logits);
std::uint32_t run_prefill(HipEngine::Impl& impl, std::span<const std::uint32_t> token_ids, bool compute_logits);
void invalidate_decode_graph(HipEngine::Impl& impl) noexcept;
void tp_all_reduce_and_add(HipEngine::Impl& impl, std::uint32_t rows, std::uint32_t layer_idx,
                           std::uint32_t tag_kind, bool has_next_layer,
                           const HipNextNormHint* next_norm = nullptr,
                           bool* out_next_norm_fused = nullptr);
void tp_all_reduce_and_add_slice(HipEngine::Impl& impl, std::uint32_t row_off, std::uint32_t sub_rows,
                                 std::uint32_t layer_idx, std::uint32_t tag_kind, bool has_next_layer,
                                 hipStream_t stream,
                                 const HipNextNormHint* next_norm = nullptr,
                                 bool* out_next_norm_fused = nullptr);

}  // namespace strix::nemotron_cascade3::hip_detail

struct strix::nemotron_cascade3::HipEngine::Impl {
    Config config{};
    HipEngineOptions options{};
    HipEngineStats stats{};
    hip_detail::TpGeometry tp{};
    std::uint32_t position = 0U;

    hipStream_t stream = nullptr;
    hipStream_t stream_comm = nullptr;
    hipEvent_t ev_comp_done[2] = {nullptr, nullptr};
    hipEvent_t ev_ar_done[2] = {nullptr, nullptr};

    // HIP Graph state for C=1 decode_step(..., compute_logits=true) when world_size == 1
    hipGraph_t decode_graph = nullptr;
    hipGraphExec_t decode_graph_exec = nullptr;
    bool decode_graph_captured = false;

    // Segmented / 4-phase HIP Graph state for TP2 C=1 decode (world_size == 2 && use_tp2_graph)
    std::vector<hipGraph_t> tp_seg_graphs;
    std::vector<hipGraphExec_t> tp_seg_execs;
    bool tp_seg_captured = false;

    // Resident global weights (replicated across ranks)
    std::uint16_t* embeddings = nullptr;  // [vocab, hidden] BF16
    std::uint16_t* norm_f = nullptr;      // [hidden] BF16
    hip_detail::MatrixWeight lm_head{};   // [vocab, hidden] (aliases embeddings when tie_word_embeddings && BF16)
    bool lm_head_owned = false;

    // Per-layer weights (rank-local TP shard)
    std::vector<hip_detail::LayerDevice> layers;

    // Persistent recurrent & KV state (rank-local TP shard; zero KV replication!)
    std::vector<float*> mamba_ssm_states;      // [mamba_count] each [local_heads, P, N] FP32
    std::vector<float*> mamba_conv_states;     // [mamba_count] each [local_conv_ch, conv_kernel] FP32
    std::vector<std::uint16_t*> attn_k_caches; // [attn_count] each [kv_cache_positions, local_kv_heads, head_dim] BF16
    std::vector<std::uint16_t*> attn_v_caches; // [attn_count] each [kv_cache_positions, local_kv_heads, head_dim] BF16

    // Reusable device scratch / activation workspace (sized for max_prefill_chunk)
    float* d_h = nullptr;                        // [chunk, hidden] FP32
    float* d_tp_partial = nullptr;               // [chunk * hidden + 256] FP32 (allocated when world_size > 1)
    float* d_normed_f32 = nullptr;               // [chunk, hidden] FP32
    std::uint16_t* d_normed_16 = nullptr;        // [chunk, hidden] FP16 (when fp16/q8_0/int4) or BF16 (when bf16)
    std::uint16_t* d_normed_f16_lm = nullptr;    // [hidden] FP16 for lm_head when lm_head uses fp16_act and layer doesn't (aliases d_normed_16 otherwise)
    std::uint16_t* d_act_16 = nullptr;           // [chunk, act_16_row_stride] FP16/BF16 (RowLayout-dealiased)
    std::uint32_t act_16_row_stride = 0U;        // Physical row stride in uint16_t elements for d_act_16

    // Mamba-2 workspace (rank-local widths)
    float* d_mamba_in_proj = nullptr;            // [chunk, local_in_proj_w] FP32
    float* d_mamba_y_scratch = nullptr;          // [local_d_inner] FP32 (for C=1 enqueue_step)
    float* d_mamba_out_f32 = nullptr;            // [chunk, local_d_inner] FP32 (decode & non-fast fallback)
    float* d_mamba_chunk_ws = nullptr;           // Mamba2ChunkWorkspaceLayout::total_floats
    std::size_t mamba_chunk_ws_bytes = 0U;
    float* d_mamba_cb_ws = nullptr;              // [num_chunks, local_groups, Q, Q] FP32 group-shared C@B^T
    std::size_t mamba_cb_ws_bytes = 0U;
    float* d_mamba_xbc_ws = nullptr;             // [chunk, local_conv_ch] FP32 out-of-place buffer for 2D Halo-3 conv1d

    // Attention workspace (rank-local widths)
    float* d_attn_qkv_f32 = nullptr;             // [chunk, local_qkv_w] FP32 (in-place Q for Flash!)
    float* d_attn_out_f32 = nullptr;             // [chunk, local_q_w] FP32
    float* d_attn_flash_ws = nullptr;            // split-K workspace for dense_flash_prefill
    std::size_t attn_flash_ws_floats = 0U;
    unsigned* d_attn_flash_fail = nullptr;       // [1] failure flag for dense_flash_prefill

    // MoE decode & prefill workspace
    float* d_router_logits = nullptr;            // [chunk, n_routed_experts] FP32
    std::uint32_t* d_topk_ids = nullptr;         // [chunk, K] uint32
    float* d_topk_weights = nullptr;             // [chunk, K] FP32
    float* d_shared_act_f32 = nullptr;           // [local_shared_inter] FP32 (C=1 decode BF16 path)
    std::uint16_t* d_shared_act_16 = nullptr;    // [chunk, local_shared_inter] FP16/BF16
    float* d_routed_decode_act = nullptr;        // [K, local_moe_inter] FP32 (C=1 decode BF16 path)
    std::uint16_t* d_routed_decode_act_16 = nullptr; // [K, local_moe_inter] FP16 (C=1 decode FP16/Q8_0/INT4 path)

    std::uint32_t* d_sorted_tok_idx = nullptr;   // [chunk * K] uint32
    float* d_sorted_weights = nullptr;           // [chunk * K] FP32 (for direct weighted atomicAdd in experts_down)
    std::uint32_t* d_tok_to_sorted = nullptr;    // [chunk * K] uint32 (0xFFFFFFFF for non-owned expert in EP2)
    hip_detail::MoeTileDesc* d_moe_tiles = nullptr;        // [chunk * K + local_n_experts] full BM=128 / single-queue tiles
    hip_detail::MoeTileDesc* d_moe_tiles_tail64 = nullptr; // [local_n_experts] tail BM=64 tiles (rem 33..64)
    hip_detail::MoeTileDesc* d_moe_tiles_tail32 = nullptr; // [local_n_experts] tail BM=32 tiles (rem 1..32)
    std::uint32_t* d_moe_num_tiles = nullptr;    // [3] device-built tile counts: [0]=full, [1]=tail64, [2]=tail32
    std::uint16_t* d_moe_act_16 = nullptr;       // [chunk * K, local_moe_inter] FP16/BF16 (fused up_proj + ReLU^2 output!)
    float* d_moe_down_f32 = nullptr;             // [chunk * K, hidden] FP32 (allocated if legacy combine or moe_iu4_turbo)
    bool moe_legacy_combine = true;
    bool moe_iu4_turbo_active = false;
    bool iu4_dense_turbo_active = false;
    std::uint8_t* d_moe_turbo_ws = nullptr;      // 256B-aligned rotated IU4 W4A4 workspace
    std::size_t moe_turbo_ws_bytes = 0U;
    unsigned* d_router_wmma_flags = nullptr;     // [chunk] overflow/non-finite row flags for router_f16_wmma
    unsigned* d_router_wmma_overflow = nullptr;  // [1] load-time FP16 weight overflow guard for router_f16_wmma
    std::uint8_t* d_dense_a4_codes = nullptr;    // [pad16(chunk), max_dense_in / 2] rotated IU4 activation codes
    std::uint32_t* d_dense_a4_u = nullptr;       // [pad16(chunk), max_dense_in / 128] group scale dwords
    float* d_dense_a4_base = nullptr;            // [pad16(chunk)] row bases
    float* d_shared_up_f32 = nullptr;            // [chunk, local_shared_inter] FP32 (for iu4-dense-turbo ReLU^2->IU4)

    // Logits + argmax + control scalars
    float* d_logits = nullptr;                   // [local_vocab] FP32
    float* d_logits_peer = nullptr;              // [local_vocab] FP32 (only allocated when lm_head_sharded)
    float* d_argmax_vals = nullptr;              // [256] FP32
    std::uint32_t* d_argmax_ids = nullptr;       // [256] uint32
    hip_detail::ArgmaxPair* d_argmax_pair = nullptr;      // [1] local argmax pair
    hip_detail::ArgmaxPair* d_argmax_pair_peer = nullptr; // [1] peer argmax pair (when lm_head_sharded)
    std::uint32_t* d_out_token = nullptr;        // [1] uint32
    std::uint32_t* d_token_ids = nullptr;        // [chunk] uint32
    std::uint32_t* d_decode_pos = nullptr;       // [1] uint32
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
    // Opt-in EXACT Cauchy-Schwarz screened greedy LM head (core/hip_screened_head.hpp, STRIX_CASCADE3_SCREENED_LM_HEAD=1).
    std::unique_ptr<::strix::core::hip_screened_head::ResidentScreen> screened_head;
    HipGreedyRowsReply* d_screened_reply = nullptr;
    HipGreedyRowsReply* h_pinned_screened_reply = nullptr;
#endif
    mutable bool last_step_screened = false;

    // Pinned host buffers for zero-overhead D2H/H2D
    std::uint32_t* h_pinned_out_token = nullptr;
    std::uint32_t* h_pinned_topk_ids = nullptr;
    std::uint32_t* h_pinned_sorted_tok_idx = nullptr;
    std::uint32_t* h_pinned_tok_to_sorted = nullptr;
    hip_detail::MoeTileDesc* h_pinned_moe_tiles = nullptr;
    hip_detail::MoeTileDesc* h_pinned_moe_tiles_tail64 = nullptr;
    hip_detail::MoeTileDesc* h_pinned_moe_tiles_tail32 = nullptr;
    float* h_pinned_sorted_weights = nullptr;

    std::vector<void*> device_allocations;

    void* alloc_device(std::size_t bytes) {
        if (bytes == 0U) return nullptr;
        void* ptr = nullptr;
        hip_detail::check_hip(hipMalloc(&ptr, bytes), "hipMalloc", __LINE__);
        device_allocations.push_back(ptr);
        return ptr;
    }

    template <typename T>
    T* alloc_device_typed(std::size_t count) {
        return static_cast<T*>(alloc_device(count * sizeof(T)));
    }

    ~Impl() noexcept {
        if (stream != nullptr) {
            (void)hipStreamSynchronize(stream);
        }
        if (stream_comm != nullptr) {
            (void)hipStreamSynchronize(stream_comm);
        }
        for (hipGraphExec_t ge : tp_seg_execs) {
            if (ge != nullptr) (void)hipGraphExecDestroy(ge);
        }
        tp_seg_execs.clear();
        for (hipGraph_t g : tp_seg_graphs) {
            if (g != nullptr) (void)hipGraphDestroy(g);
        }
        tp_seg_graphs.clear();
        if (decode_graph_exec != nullptr) {
            (void)hipGraphExecDestroy(decode_graph_exec);
            decode_graph_exec = nullptr;
        }
        if (decode_graph != nullptr) {
            (void)hipGraphDestroy(decode_graph);
            decode_graph = nullptr;
        }
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
        screened_head.reset();
        if (h_pinned_screened_reply != nullptr) (void)hipHostFree(h_pinned_screened_reply);
#endif
        for (int i = 0; i < 2; ++i) {
            if (ev_comp_done[i] != nullptr) {
                (void)hipEventDestroy(ev_comp_done[i]);
                ev_comp_done[i] = nullptr;
            }
            if (ev_ar_done[i] != nullptr) {
                (void)hipEventDestroy(ev_ar_done[i]);
                ev_ar_done[i] = nullptr;
            }
        }
        if (stream_comm != nullptr) {
            (void)hipStreamDestroy(stream_comm);
            stream_comm = nullptr;
        }
        if (stream != nullptr) {
            (void)hipStreamDestroy(stream);
            stream = nullptr;
        }
        if (h_pinned_out_token != nullptr) (void)hipHostFree(h_pinned_out_token);
        if (h_pinned_topk_ids != nullptr) (void)hipHostFree(h_pinned_topk_ids);
        if (h_pinned_sorted_tok_idx != nullptr) (void)hipHostFree(h_pinned_sorted_tok_idx);
        if (h_pinned_tok_to_sorted != nullptr) (void)hipHostFree(h_pinned_tok_to_sorted);
        if (h_pinned_moe_tiles != nullptr) (void)hipHostFree(h_pinned_moe_tiles);
        if (h_pinned_moe_tiles_tail64 != nullptr) (void)hipHostFree(h_pinned_moe_tiles_tail64);
        if (h_pinned_moe_tiles_tail32 != nullptr) (void)hipHostFree(h_pinned_moe_tiles_tail32);
        if (h_pinned_sorted_weights != nullptr) (void)hipHostFree(h_pinned_sorted_weights);
        for (void* p : device_allocations) {
            if (p != nullptr) (void)hipFree(p);
        }
        device_allocations.clear();
    }
};
