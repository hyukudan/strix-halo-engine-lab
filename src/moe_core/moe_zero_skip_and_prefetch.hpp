#pragma once

// Exact zero-activation skip (ReLU^2 == 0) for MoE down GEMV and next-layer
// DRAM-gap prefetch planning for small-batch decode (rows <= 4).
//
// SDK-free on CPU; dual-backend on HIP (gfx1151) and CUDA (sm_120a).
// No raw getenv(), no spin-waits, no model-specific includes.

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_MOE_ZSP_HD __host__ __device__
#define STRIX_MOE_ZSP_INLINE __forceinline__
#else
#define STRIX_MOE_ZSP_HD
#define STRIX_MOE_ZSP_INLINE inline
#endif

namespace strix::moe_core {

// ---------------------------------------------------------------------------
// 1. Exact IEEE-754 zero predicates (bit-level, no fast-math assumptions)
// ---------------------------------------------------------------------------

STRIX_MOE_ZSP_HD STRIX_MOE_ZSP_INLINE std::uint32_t zsp_f32_bits(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __builtin_bit_cast(std::uint32_t, v);
#else
    std::uint32_t bits = 0U;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
#endif
}

// True iff v is +0.0F or -0.0F. NaN and Inf return false.
STRIX_MOE_ZSP_HD STRIX_MOE_ZSP_INLINE bool is_exact_zero_f32(float v) noexcept {
    return (zsp_f32_bits(v) & 0x7FFFFFFFU) == 0U;
}

// True iff v is strictly +0.0F (bits == 0x00000000).
// Matches moe::Relu2{}(u) for all u <= 0.0F and for underflowed u * u.
STRIX_MOE_ZSP_HD STRIX_MOE_ZSP_INLINE bool is_pos_zero_f32(float v) noexcept {
    return zsp_f32_bits(v) == 0U;
}

// True iff a pre-activation value produces +0.0F under moe::Relu2.
// NaN returns false so NaN propagates unchanged.
STRIX_MOE_ZSP_HD STRIX_MOE_ZSP_INLINE bool is_relu2_zero(float pre_act) noexcept {
    return pre_act <= 0.0F;
}

// True iff raw 16-bit FP16 or BF16 encoding is +0.0 or -0.0.
STRIX_MOE_ZSP_HD STRIX_MOE_ZSP_INLINE bool is_exact_zero_16(std::uint16_t bits) noexcept {
    return (bits & 0x7FFFU) == 0U;
}

// True iff raw 16-bit FP16 or BF16 encoding is strictly +0.0.
STRIX_MOE_ZSP_HD STRIX_MOE_ZSP_INLINE bool is_pos_zero_16(std::uint16_t bits) noexcept {
    return bits == 0U;
}

// True iff a packed pair of FP16/BF16 values in one uint32_t are both +/-0.0.
STRIX_MOE_ZSP_HD STRIX_MOE_ZSP_INLINE bool is_exact_zero_16x2(std::uint32_t pair) noexcept {
    return (pair & 0x7FFF7FFFU) == 0U;
}

// Branchless OR-reduction check over 4 FP32 elements (128-bit vector width).
STRIX_MOE_ZSP_HD STRIX_MOE_ZSP_INLINE bool block_all_zero_f32x4(const float* x) noexcept {
    const std::uint32_t m = zsp_f32_bits(x[0]) | zsp_f32_bits(x[1]) |
                            zsp_f32_bits(x[2]) | zsp_f32_bits(x[3]);
    return (m & 0x7FFFFFFFU) == 0U;
}

// Branchless OR-reduction check over Block FP32 elements.
template <std::size_t Block>
STRIX_MOE_ZSP_HD STRIX_MOE_ZSP_INLINE bool block_all_zero_f32(const float* x) noexcept {
    static_assert(Block > 0U, "Block size must be positive");
    if constexpr (Block == 4U) {
        return block_all_zero_f32x4(x);
    } else {
        std::uint32_t m = 0U;
        for (std::size_t i = 0U; i < Block; ++i) m |= zsp_f32_bits(x[i]);
        return (m & 0x7FFFFFFFU) == 0U;
    }
}

// Branchless OR-reduction check over 8 packed FP16/BF16 elements (4 uint32_t).
STRIX_MOE_ZSP_HD STRIX_MOE_ZSP_INLINE bool block_all_zero_16x8(const std::uint32_t* x_pairs) noexcept {
    const std::uint32_t m = x_pairs[0] | x_pairs[1] | x_pairs[2] | x_pairs[3];
    return (m & 0x7FFF7FFFU) == 0U;
}

// Build a bitmask of non-zero FP32 entries in [0, valid). Bit i == 1 iff x[i] != +/-0.0F.
template <std::size_t Block>
STRIX_MOE_ZSP_HD STRIX_MOE_ZSP_INLINE std::uint32_t block_nonzero_mask_f32(
    const float* x, std::size_t valid = Block) noexcept {
    static_assert(Block > 0U && Block <= 32U, "Block must be in [1, 32]");
    const std::size_t n = (valid < Block) ? valid : Block;
    std::uint32_t mask = 0U;
    for (std::size_t i = 0U; i < n; ++i) {
        if (!is_exact_zero_f32(x[i])) mask |= (1U << i);
    }
    return mask;
}

// Build a bitmask of non-zero 16-bit (FP16/BF16) entries in [0, valid).
template <std::size_t Block>
STRIX_MOE_ZSP_HD STRIX_MOE_ZSP_INLINE std::uint32_t block_nonzero_mask_16(
    const std::uint16_t* x_bits, std::size_t valid = Block) noexcept {
    static_assert(Block > 0U && Block <= 32U, "Block must be in [1, 32]");
    const std::size_t n = (valid < Block) ? valid : Block;
    std::uint32_t mask = 0U;
    for (std::size_t i = 0U; i < n; ++i) {
        if (!is_exact_zero_16(x_bits[i])) mask |= (1U << i);
    }
    return mask;
}

#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
// Wave/warp-wide ballot for skipping entire weight loads across lanes when all
// activations in the current k-tile are exactly zero.
__device__ __forceinline__ std::uint64_t lane_nonzero_ballot(bool nonzero) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<std::uint64_t>(__ballot(nonzero));
#else
    return static_cast<std::uint64_t>(__ballot_sync(0xFFFFFFFFU, nonzero));
#endif
}

__device__ __forceinline__ bool wave_all_zero(bool nonzero) noexcept {
    return lane_nonzero_ballot(nonzero) == 0ULL;
}
#endif

// ---------------------------------------------------------------------------
// 2. Bit-exact zero-skip down GEMV helpers
// ---------------------------------------------------------------------------
//
// Precondition for exact IEEE-754 bit identity with the dense sequential loop:
//   - accumulator starts at +0.0F (0x00000000)
//   - weights are finite (so w * (+/-0.0F) is +/-0.0F, never NaN)
// Under round-to-nearest-even, (+0.0F) + (+/-0.0F) == +0.0F and
// x + (+/-0.0F) == x for every finite/infinite/NaN x except x == -0.0F.
// Because skipping keeps all non-zero terms in strictly ascending k order and
// +0.0F is never turned into -0.0F by skipping zero products, the resulting
// FP32 bit pattern is identical to the dense loop.

struct ZeroSkipStats {
    float value = 0.0F;
    std::size_t skipped_blocks = 0U;
    std::size_t skipped_elems = 0U;
    std::size_t active_elems = 0U;
};

STRIX_MOE_ZSP_HD STRIX_MOE_ZSP_INLINE float down_gemv_row_dense(
    const float* weights_row, const float* act, std::size_t k) noexcept {
    float acc = 0.0F;
    for (std::size_t i = 0U; i < k; ++i) {
        acc += weights_row[i] * act[i];
    }
    return acc;
}

template <std::size_t Block = 4U>
STRIX_MOE_ZSP_HD STRIX_MOE_ZSP_INLINE ZeroSkipStats down_gemv_row_zero_skip_with_stats(
    const float* weights_row, const float* act, std::size_t k) noexcept {
    static_assert(Block > 0U, "Block size must be positive");
    ZeroSkipStats st{};
    float acc = 0.0F;
    std::size_t i = 0U;

    for (; i + Block <= k; i += Block) {
        if (block_all_zero_f32<Block>(act + i)) {
            ++st.skipped_blocks;
            st.skipped_elems += Block;
            continue;
        }
        for (std::size_t j = 0U; j < Block; ++j) {
            const float a = act[i + j];
            if (is_exact_zero_f32(a)) {
                ++st.skipped_elems;
                continue;
            }
            acc += weights_row[i + j] * a;
            ++st.active_elems;
        }
    }

    for (; i < k; ++i) {
        const float a = act[i];
        if (is_exact_zero_f32(a)) {
            ++st.skipped_elems;
            continue;
        }
        acc += weights_row[i] * a;
        ++st.active_elems;
    }

    st.value = acc;
    return st;
}

template <std::size_t Block = 4U>
STRIX_MOE_ZSP_HD STRIX_MOE_ZSP_INLINE float down_gemv_row_zero_skip(
    const float* weights_row, const float* act, std::size_t k) noexcept {
    return down_gemv_row_zero_skip_with_stats<Block>(weights_row, act, k).value;
}

template <std::size_t Block = 4U>
STRIX_MOE_ZSP_HD STRIX_MOE_ZSP_INLINE void down_gemv_zero_skip(
    const float* weights, std::size_t out_dim, std::size_t k,
    const float* act, float* out) noexcept {
    for (std::size_t r = 0U; r < out_dim; ++r) {
        out[r] = down_gemv_row_zero_skip<Block>(weights + r * k, act, k);
    }
}

// ---------------------------------------------------------------------------
// 3. Next-layer prefetch planner for DRAM gaps (rows <= 4 decode)
// ---------------------------------------------------------------------------

enum class PrefetchTarget : std::uint8_t {
    none = 0U,
    l2 = 1U,
    l1 = 2U,
};

struct NextLayerPrefetchHint {
    const void* addr = nullptr;
    std::size_t bytes = 0U;
    std::uint32_t layer_index = 0U;
    std::uint32_t segment_index = 0U;
    std::uint32_t line_bytes = 128U;
    std::uint32_t max_lines = 0U;
    PrefetchTarget target = PrefetchTarget::none;

    STRIX_MOE_ZSP_HD constexpr bool active() const noexcept {
        return addr != nullptr && bytes > 0U && max_lines > 0U &&
               target != PrefetchTarget::none;
    }
};

struct NextLayerPrefetchConfig {
    std::size_t max_decode_rows = 4U;
    std::size_t cache_line_bytes = 128U;
    std::size_t max_bytes_per_gap = 64U * 1024U;
    std::uint32_t max_lines_per_segment = 8U;
    bool enable_l1 = false;
};

struct NextLayerPrefetchPlan {
    static constexpr std::size_t kMaxHints = 4U;
    NextLayerPrefetchHint hints[kMaxHints]{};
    std::size_t count = 0U;

    STRIX_MOE_ZSP_HD constexpr bool empty() const noexcept { return count == 0U; }

    STRIX_MOE_ZSP_HD constexpr const NextLayerPrefetchHint& operator[](std::size_t i) const noexcept {
        return hints[i];
    }

    STRIX_MOE_ZSP_HD constexpr void push(const NextLayerPrefetchHint& h) noexcept {
        if (count < kMaxHints && h.active()) {
            hints[count++] = h;
        }
    }
};

STRIX_MOE_ZSP_HD constexpr std::size_t clamp_prefetch_bytes(
    std::size_t raw_bytes, const NextLayerPrefetchConfig& cfg) noexcept {
    if (raw_bytes == 0U || cfg.cache_line_bytes == 0U || cfg.max_bytes_per_gap == 0U) {
        return 0U;
    }
    const std::size_t capped =
        (raw_bytes < cfg.max_bytes_per_gap) ? raw_bytes : cfg.max_bytes_per_gap;
    const std::size_t rem = capped % cfg.cache_line_bytes;
    return rem == 0U ? capped : (capped - rem + cfg.cache_line_bytes);
}

STRIX_MOE_ZSP_HD constexpr std::uint32_t compute_prefetch_lines(
    std::size_t bytes, const NextLayerPrefetchConfig& cfg) noexcept {
    if (bytes == 0U || cfg.cache_line_bytes == 0U || cfg.max_lines_per_segment == 0U) {
        return 0U;
    }
    const std::size_t lines = (bytes + cfg.cache_line_bytes - 1U) / cfg.cache_line_bytes;
    return (lines < cfg.max_lines_per_segment)
               ? static_cast<std::uint32_t>(lines)
               : cfg.max_lines_per_segment;
}

// Build a prefetch plan for the next transformer layer while the current
// layer's mixer/attention tail is in flight. Only activates for decode steps
// with 1 <= rows <= cfg.max_decode_rows (default 4).
STRIX_MOE_ZSP_HD constexpr NextLayerPrefetchPlan plan_next_layer_prefetch(
    std::size_t rows,
    bool mixer_tail_in_flight,
    std::uint32_t current_layer,
    std::uint32_t num_layers,
    const void* next_norm_or_qkv,
    std::size_t next_norm_bytes,
    const void* next_router_or_gate = nullptr,
    std::size_t next_router_bytes = 0U,
    const NextLayerPrefetchConfig& cfg = {}) noexcept {
    NextLayerPrefetchPlan plan{};
    if (rows == 0U || rows > cfg.max_decode_rows || !mixer_tail_in_flight) {
        return plan;
    }
    if (current_layer + 1U >= num_layers) {
        return plan;
    }

    const PrefetchTarget tgt = cfg.enable_l1 ? PrefetchTarget::l1 : PrefetchTarget::l2;
    const std::uint32_t next_layer = current_layer + 1U;

    if (next_norm_or_qkv != nullptr && next_norm_bytes > 0U) {
        const std::size_t bytes = clamp_prefetch_bytes(next_norm_bytes, cfg);
        const std::uint32_t lines = compute_prefetch_lines(bytes, cfg);
        plan.push(NextLayerPrefetchHint{
            next_norm_or_qkv,
            bytes,
            next_layer,
            0U,
            static_cast<std::uint32_t>(cfg.cache_line_bytes),
            lines,
            tgt,
        });
    }

    if (next_router_or_gate != nullptr && next_router_bytes > 0U) {
        const std::size_t bytes = clamp_prefetch_bytes(next_router_bytes, cfg);
        const std::uint32_t lines = compute_prefetch_lines(bytes, cfg);
        plan.push(NextLayerPrefetchHint{
            next_router_or_gate,
            bytes,
            next_layer,
            1U,
            static_cast<std::uint32_t>(cfg.cache_line_bytes),
            lines,
            tgt,
        });
    }

    return plan;
}

// Best-effort device prefetch emitter. No-op on CPU; safe on gfx1151 and sm_120a.
STRIX_MOE_ZSP_HD STRIX_MOE_ZSP_INLINE void issue_next_layer_prefetch(
    const NextLayerPrefetchHint& hint,
    std::uint32_t lane_id = 0U,
    std::uint32_t lane_stride = 1U) noexcept {
    if (!hint.active() || lane_stride == 0U) return;
#if defined(__CUDA_ARCH__)
    const auto* base = static_cast<const std::uint8_t*>(hint.addr);
    for (std::uint32_t l = lane_id; l < hint.max_lines; l += lane_stride) {
        const void* ptr = base + static_cast<std::size_t>(l) * hint.line_bytes;
        if (hint.target == PrefetchTarget::l1) {
            asm volatile("prefetch.global.L1 [%0];" ::"l"(ptr));
        } else {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(ptr));
        }
    }
#elif defined(__HIP_DEVICE_COMPILE__)
    const auto* base = static_cast<const std::uint8_t*>(hint.addr);
    for (std::uint32_t l = lane_id; l < hint.max_lines; l += lane_stride) {
        const void* ptr = base + static_cast<std::size_t>(l) * hint.line_bytes;
        if (hint.target == PrefetchTarget::l1) {
            __builtin_prefetch(ptr, 0, 3);
        } else {
            __builtin_prefetch(ptr, 0, 2);
        }
    }
#else
    (void)lane_id;
    (void)lane_stride;
#endif
}

}  // namespace strix::moe_core
