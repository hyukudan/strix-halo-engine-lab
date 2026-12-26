#pragma once
// Shared Mamba-2 HIP decode step, MambaRMSNormGated, multi-slot cohort, TP2 head/group sharding,
// and transactional prefix-replay rollback kernels for Strix Halo (gfx1151, Wave32).
//
// Mathematical contract matches the merged FP32 host oracle:
//   include/strix/nemotron_cascade3/reference_cpu.hpp & src/nemotron_cascade3/reference_cpu.cpp
//
// Canonical Cascade-3-30B-A3B Mamba-2 geometry (TP1 -> TP2):
//   - num_heads = 64 -> 32, head_dim (P) = 64, state_size (N) = 128, n_groups = 8 -> 4
//   - d_inner = H * P = 4096 -> 2048, group_size = d_inner / n_groups = 512 (invariant under TP2!)
//   - conv_kernel = 4, conv_bias = true, conv_channels = 6144 -> 3072
//   - in_proj_width = d_inner + conv_channels + H = 10304 -> 5152 (interleaved row layout: [z | xBC | dt_raw])
//   - norm_before_gate = false (default: RMSNorm_group(y * silu(z)) * weight), rms_eps = 1e-5
//   - Wave32 SSM grid: 1 workgroup per (mamba_head, p_tile = 16) -> 64 * 4 = 256 workgroups (TP1) / 128 (TP2),
//     grid.y = slot, blockDim.x = 128 (4 Wave32s), each lane holds 4 contiguous state floats (float4 / dwordx4).
//
// Compiles cleanly under both hipcc (__HIPCC__) and standard C++20 host compilers (g++/clang++)
// for zero-drift host math parity verification against reference_cpu.cpp.

#include "core/short_convolution_ring.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include "strix/hip_wave32_dpp.hpp"
#define STRIX_MAMBA2_HD __host__ __device__ __forceinline__
#else
#define STRIX_MAMBA2_HD inline
#endif

namespace strix::ops::recur::mamba2 {

// ---- Hardware-tuned Wave32 constants for Strix Halo (gfx1151: 20 WGPs / 40 CUs) ----
inline constexpr std::uint32_t kWaveLanes = 32U;
inline constexpr std::uint32_t kLaneStateFloats = 4U;      // dwordx4 (float4) per lane
inline constexpr std::uint32_t kWaveStateSpan = kWaveLanes * kLaneStateFloats;  // 128 floats = Cascade-3 N
inline constexpr std::uint32_t kStepPTile = 16U;           // 16 head_dim rows per workgroup -> 64*(64/16)=256 WGs
inline constexpr std::uint32_t kStepWavesPerBlock = 4U;    // 4 Wave32s per workgroup (4 p-rows/wave)
inline constexpr std::uint32_t kStepBlockThreads = kStepWavesPerBlock * kWaveLanes;  // 128 threads/WG
inline constexpr std::uint32_t kConvBlockThreads = 256U;
inline constexpr std::uint32_t kNormBlockThreads = 256U;   // 8 Wave32s per 512-wide norm group (2 elems/lane)
inline constexpr std::uint32_t kDefaultConvKernel = 4U;

// FP32 identity codec for strix::core::causal_conv helpers (zero rounding drift vs FP32 oracle).
struct F32ConvCodec {
    using Slot = float;
    STRIX_MAMBA2_HD static float encode(float v) noexcept { return v; }
    STRIX_MAMBA2_HD static float decode(float v) noexcept { return v; }
    STRIX_MAMBA2_HD static float round(float v) noexcept { return v; }
};

struct F32ConvLoad {
    struct Kind {};
    STRIX_MAMBA2_HD static float load(const void* weights, Kind, std::uint64_t index) noexcept {
        return static_cast<const float*>(weights)[index];
    }
};

// Parameterized local Mamba-2 geometry supporting TP1, TP2 (64->32 heads, 8->4 groups), TP4, TP8 with zero comms.
struct Mamba2Shape {
    std::uint32_t local_heads = 64U;
    std::uint32_t head_dim = 64U;
    std::uint32_t state_size = 128U;
    std::uint32_t local_groups = 8U;
    std::uint32_t conv_kernel = 4U;
    std::uint32_t chunk_size = 128U;
    bool conv_bias = true;
    bool norm_before_gate = false;
    float rms_eps = 1.0e-5f;
    // Runtime time_step_limit (default (0, +inf) matches Nemotron-H reference_cpu.cpp;
    // finite values clamp softplus(dt_raw + dt_bias) into [dt_min, dt_max]).
    float dt_min = 0.0f;
    float dt_max = std::numeric_limits<float>::infinity();

    [[nodiscard]] STRIX_MAMBA2_HD constexpr std::uint32_t d_inner() const noexcept {
        return local_heads * head_dim;
    }
    [[nodiscard]] STRIX_MAMBA2_HD constexpr std::uint32_t heads_per_group() const noexcept {
        return local_groups != 0U ? (local_heads / local_groups) : 0U;
    }
    [[nodiscard]] STRIX_MAMBA2_HD constexpr std::uint32_t group_size() const noexcept {
        return local_groups != 0U ? (d_inner() / local_groups) : 0U;
    }
    [[nodiscard]] STRIX_MAMBA2_HD constexpr std::uint32_t gn() const noexcept {
        return local_groups * state_size;
    }
    [[nodiscard]] STRIX_MAMBA2_HD constexpr std::uint32_t conv_channels() const noexcept {
        return d_inner() + 2U * gn();
    }
    [[nodiscard]] STRIX_MAMBA2_HD constexpr std::uint32_t in_proj_width() const noexcept {
        return d_inner() + conv_channels() + local_heads;
    }
    [[nodiscard]] STRIX_MAMBA2_HD constexpr std::uint64_t ssm_state_elements() const noexcept {
        return static_cast<std::uint64_t>(local_heads) * head_dim * state_size;
    }
    [[nodiscard]] STRIX_MAMBA2_HD constexpr std::uint64_t conv_state_elements() const noexcept {
        return static_cast<std::uint64_t>(conv_channels()) * conv_kernel;
    }
    // Packed FP32 replay input per token: [x (d_inner) | B (gn) | dt (local_heads)].
    [[nodiscard]] STRIX_MAMBA2_HD constexpr std::uint32_t ssm_replay_input_floats() const noexcept {
        return d_inner() + gn() + local_heads;
    }
    [[nodiscard]] STRIX_MAMBA2_HD constexpr std::uint64_t effective_in_proj_stride(
        std::uint32_t row_stride = 0U) const noexcept {
        return ::strix::core::causal_conv::effective_row_stride(in_proj_width(), row_stride);
    }
    [[nodiscard]] STRIX_MAMBA2_HD constexpr std::uint32_t z_offset() const noexcept { return 0U; }
    [[nodiscard]] STRIX_MAMBA2_HD constexpr std::uint32_t xbc_offset() const noexcept { return d_inner(); }
    [[nodiscard]] STRIX_MAMBA2_HD constexpr std::uint32_t dt_offset() const noexcept {
        return d_inner() + conv_channels();
    }

    [[nodiscard]] STRIX_MAMBA2_HD constexpr bool valid() const noexcept {
        return local_heads > 0U && head_dim > 0U && state_size > 0U && local_groups > 0U && conv_kernel > 0U &&
               chunk_size > 0U && (local_heads % local_groups) == 0U && dt_min <= dt_max && rms_eps >= 0.0f;
    }

    // Fast path for gfx1151 Wave32 dwordx4 coalescing (N multiple of 4, P multiple of 16).
    [[nodiscard]] STRIX_MAMBA2_HD constexpr bool prefers_dwordx4() const noexcept {
        return valid() && (state_size % kLaneStateFloats) == 0U;
    }

    // Canonical Cascade-3-30B-A3B full (TP1) shape: H=64, P=64, N=128, G=8, K=4, Q=128, in_proj=10304.
    [[nodiscard]] STRIX_MAMBA2_HD static constexpr Mamba2Shape cascade3_tp1() noexcept {
        return Mamba2Shape{};
    }

    // Head/group-sharded shape for tensor-parallel rank in [0, world_size) with ZERO comms inside Mamba-2.
    // Valid whenever world_size divides both local_groups and local_heads (e.g. TP2: 64->32 heads, 8->4 groups).
    [[nodiscard]] STRIX_MAMBA2_HD constexpr bool supports_tp(std::uint32_t world_size) const noexcept {
        return valid() && world_size > 0U && (local_groups % world_size) == 0U && (local_heads % world_size) == 0U;
    }
    [[nodiscard]] STRIX_MAMBA2_HD constexpr Mamba2Shape shard(std::uint32_t world_size) const noexcept {
        Mamba2Shape s = *this;
        s.local_heads = local_heads / world_size;
        s.local_groups = local_groups / world_size;
        return s;
    }
};

// Offsets of rank `r` inside a full (TP1) layout for head/group-sharded TP slicing (host or device).
struct Mamba2TpSlice {
    std::uint32_t head_begin = 0U;
    std::uint32_t group_begin = 0U;
    std::uint32_t d_inner_begin = 0U;
    std::uint32_t gn_begin = 0U;
    Mamba2Shape local_shape{};

    [[nodiscard]] STRIX_MAMBA2_HD static constexpr Mamba2TpSlice make(
        const Mamba2Shape& full, std::uint32_t rank, std::uint32_t world_size) noexcept {
        const Mamba2Shape local = full.shard(world_size);
        return Mamba2TpSlice{
            rank * local.local_heads,
            rank * local.local_groups,
            rank * local.d_inner(),
            rank * local.gn(),
            local,
        };
    }
};

// Launch geometry descriptors (verifiable on host via static_assert & unit tests).
struct StepLaunchPlan {
    std::uint32_t conv_grid_x = 0U;
    std::uint32_t conv_block_x = kConvBlockThreads;
    std::uint32_t p_tiles_per_head = 0U;
    std::uint32_t ssm_grid_x = 0U;
    std::uint32_t ssm_block_x = kStepBlockThreads;
    std::uint32_t norm_grid_x = 0U;
    std::uint32_t norm_block_x = kNormBlockThreads;
    std::uint32_t grid_y = 1U;
};

[[nodiscard]] STRIX_MAMBA2_HD constexpr StepLaunchPlan make_step_launch_plan(
    const Mamba2Shape& shape, std::uint32_t num_slots = 1U) noexcept {
    const std::uint32_t p_tiles = (shape.head_dim + kStepPTile - 1U) / kStepPTile;
    return StepLaunchPlan{
        (shape.conv_channels() + kConvBlockThreads - 1U) / kConvBlockThreads,
        kConvBlockThreads,
        p_tiles,
        shape.local_heads * p_tiles,
        kStepBlockThreads,
        shape.local_groups,
        kNormBlockThreads,
        num_slots,
    };
}

// ---- Shared Host + Device scalar math primitives (bit-compatible with reference_cpu.cpp) ----

[[nodiscard]] STRIX_MAMBA2_HD float silu_f32(float x) noexcept {
    return x / (1.0f + expf(-x));
}

// Numerically stable softplus matching PyTorch F.softplus(beta=1, threshold=20) & reference_cpu.cpp.
[[nodiscard]] STRIX_MAMBA2_HD float softplus_f32(float x) noexcept {
    if (x > 20.0f) return x;
    return log1pf(expf(x));
}

// Discretizes dt = clamp(softplus(dt_raw + dt_bias), dt_min, dt_max).
// With default dt_min=0, dt_max=+inf, softplus >= 0 so clamp is an exact no-op matching reference_cpu.cpp.
[[nodiscard]] STRIX_MAMBA2_HD float discretize_dt(
    float dt_raw, float dt_bias, float dt_min, float dt_max) noexcept {
    float dt = softplus_f32(dt_raw + dt_bias);
    if (dt < dt_min) dt = dt_min;
    if (dt > dt_max) dt = dt_max;
    return dt;
}

[[nodiscard]] STRIX_MAMBA2_HD float a_from_log(float a_log) noexcept {
    return -expf(a_log);
}

[[nodiscard]] STRIX_MAMBA2_HD float decay_from_dt_a(float dt, float a_neg) noexcept {
    return expf(dt * a_neg);
}

// One channel causal depthwise conv1d + optional bias + SiLU, reusing causal_conv::SiluBiasRound.
// Supports both in-place (conv_state_out == conv_state_in) and non-destructive staging.
STRIX_MAMBA2_HD void conv1d_channel_step(
    float x_raw,
    const float* conv_state_in,
    float* conv_state_out,
    const float* conv_weight,
    const float* conv_bias,
    std::uint32_t channel,
    std::uint32_t kernel_size,
    float* out_silu) noexcept {
    const std::uint64_t base = static_cast<std::uint64_t>(channel) * kernel_size;
    const float* ring_in = conv_state_in + base;
    float* ring_out = conv_state_out + base;
    const float* w = conv_weight + base;

    if (kernel_size == kDefaultConvKernel) {
        const float r0 = ring_in[1];
        const float r1 = ring_in[2];
        const float r2 = ring_in[3];
        const float r3 = x_raw;
        ring_out[0] = r0;
        ring_out[1] = r1;
        ring_out[2] = r2;
        ring_out[3] = r3;
        const float sum = r0 * w[0] + r1 * w[1] + r2 * w[2] + r3 * w[3];
        *out_silu = ::strix::core::causal_conv::SiluBiasRound<F32ConvCodec>::apply(sum, conv_bias, channel);
        return;
    }

    // General K >= 1 path (safe when ring_out == ring_in because shift reads k+1 before overwriting k).
    float sum = 0.0f;
    for (std::uint32_t k = 0U; k + 1U < kernel_size; ++k) {
        const float v = ring_in[k + 1U];
        ring_out[k] = v;
        sum += v * w[k];
    }
    ring_out[kernel_size - 1U] = x_raw;
    sum += x_raw * w[kernel_size - 1U];
    *out_silu = ::strix::core::causal_conv::SiluBiasRound<F32ConvCodec>::apply(sum, conv_bias, channel);
}

// Exact O(K) conv ring replay of `accepted` tokens from published state + conv_tape[0..accepted-1, conv_channels].
// Bit-exact identical to pushing tokens 0..accepted-1 one by one (including accepted == 0 rollback).
STRIX_MAMBA2_HD void conv1d_channel_replay(
    const float* conv_state_published,
    float* conv_state_out,
    const float* conv_tape,
    std::uint32_t channel,
    std::uint32_t conv_channels,
    std::uint32_t kernel_size,
    std::uint32_t accepted) noexcept {
    const std::uint64_t base = static_cast<std::uint64_t>(channel) * kernel_size;
    const float* pub = conv_state_published + base;
    float* dst = conv_state_out + base;

    if (accepted == 0U) {
        if (dst != pub) {
            for (std::uint32_t k = 0U; k < kernel_size; ++k) dst[k] = pub[k];
        }
        return;
    }

    if (accepted >= kernel_size) {
        const std::uint32_t start = accepted - kernel_size;
        for (std::uint32_t k = 0U; k < kernel_size; ++k) {
            dst[k] = conv_tape[static_cast<std::uint64_t>(start + k) * conv_channels + channel];
        }
        return;
    }

    // 0 < accepted < kernel_size: shift oldest surviving taps left, then append accepted tape entries.
    const std::uint32_t keep = kernel_size - accepted;
    for (std::uint32_t k = 0U; k < keep; ++k) {
        dst[k] = pub[k + accepted];
    }
    for (std::uint32_t t = 0U; t < accepted; ++t) {
        dst[keep + t] = conv_tape[static_cast<std::uint64_t>(t) * conv_channels + channel];
    }
}

// 4-float lane state container matching float4 / dwordx4 on gfx1151.
struct alignas(16) Lane4 {
    float x;
    float y;
    float z;
    float w;
};

STRIX_MAMBA2_HD Lane4 load_lane4(const float* base, std::uint32_t n_offset, std::uint32_t N) noexcept {
    if (n_offset + 4U <= N) {
#if defined(__HIP_DEVICE_COMPILE__)
        if ((reinterpret_cast<std::uintptr_t>(base + n_offset) & 15U) == 0U) {
            const float4 v = *reinterpret_cast<const float4*>(base + n_offset);
            return Lane4{v.x, v.y, v.z, v.w};
        }
        return Lane4{base[n_offset], base[n_offset + 1U], base[n_offset + 2U], base[n_offset + 3U]};
#else
        Lane4 r;
        std::memcpy(&r, base + n_offset, sizeof(Lane4));
        return r;
#endif
    }
    Lane4 r{0.0f, 0.0f, 0.0f, 0.0f};
    if (n_offset < N) r.x = base[n_offset];
    if (n_offset + 1U < N) r.y = base[n_offset + 1U];
    if (n_offset + 2U < N) r.z = base[n_offset + 2U];
    if (n_offset + 3U < N) r.w = base[n_offset + 3U];
    return r;
}

STRIX_MAMBA2_HD void store_lane4(float* base, std::uint32_t n_offset, std::uint32_t N, Lane4 v) noexcept {
    if (n_offset + 4U <= N) {
#if defined(__HIP_DEVICE_COMPILE__)
        if ((reinterpret_cast<std::uintptr_t>(base + n_offset) & 15U) == 0U) {
            *reinterpret_cast<float4*>(base + n_offset) = make_float4(v.x, v.y, v.z, v.w);
            return;
        }
        base[n_offset] = v.x;
        base[n_offset + 1U] = v.y;
        base[n_offset + 2U] = v.z;
        base[n_offset + 3U] = v.w;
        return;
#else
        std::memcpy(base + n_offset, &v, sizeof(Lane4));
        return;
#endif
    }
    if (n_offset < N) base[n_offset] = v.x;
    if (n_offset + 1U < N) base[n_offset + 1U] = v.y;
    if (n_offset + 2U < N) base[n_offset + 2U] = v.z;
    if (n_offset + 3U < N) base[n_offset + 3U] = v.w;
}

STRIX_MAMBA2_HD Lane4 ssm_update_lane4(Lane4 s, Lane4 b, float dA, float dtx) noexcept {
    return Lane4{
        dA * s.x + dtx * b.x,
        dA * s.y + dtx * b.y,
        dA * s.z + dtx * b.z,
        dA * s.w + dtx * b.w,
    };
}

STRIX_MAMBA2_HD float dot_lane4(Lane4 a, Lane4 b) noexcept {
    return (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w);
}

// Multi-slot cohort descriptor for batched decode (`grid.y = slot`).
struct Mamba2SlotDesc {
    std::uint32_t row_index = 0U;          // row index in batched in_proj / y / out
    float* conv_state_in = nullptr;        // [conv_channels, conv_kernel]
    float* conv_state_out = nullptr;       // nullptr => in-place (conv_state_in)
    float* ssm_state_in = nullptr;         // [local_heads, head_dim, state_size]
    float* ssm_state_out = nullptr;        // nullptr => in-place (ssm_state_in)
    float* conv_tape_out = nullptr;        // optional [conv_channels] pre-conv raw capture
    float* ssm_tape_out = nullptr;         // optional [d_inner + gn + local_heads] packed SSM capture
};

// Multi-slot transactional rollback descriptor (`grid.y = slot`).
struct Mamba2ReplaySlotDesc {
    const float* conv_state_published = nullptr;  // [conv_channels, conv_kernel]
    float* conv_state_out = nullptr;              // [conv_channels, conv_kernel]
    const float* conv_tape = nullptr;             // [accepted, conv_channels]
    const float* ssm_state_published = nullptr;   // [local_heads, head_dim, state_size]
    float* ssm_state_out = nullptr;               // [local_heads, head_dim, state_size]
    const float* ssm_tape = nullptr;              // [accepted, d_inner + gn + local_heads]
    std::uint32_t accepted = 0U;                  // host-side accepted prefix length
    const std::uint32_t* d_accepted = nullptr;    // optional device-side accepted count (overrides `accepted`)
};

// Weights view for one Mamba-2 layer (local TP shard).
struct Mamba2LayerWeightsView {
    const float* conv_weight = nullptr;  // [conv_channels, conv_kernel]
    const float* conv_bias = nullptr;    // [conv_channels] or nullptr when !shape.conv_bias
    const float* dt_bias = nullptr;      // [local_heads]
    const float* a_log = nullptr;        // [local_heads]
    const float* d = nullptr;            // [local_heads]
    const float* norm_weight = nullptr;  // [d_inner]
};

// ============================================================================================================
// HIP Device Kernels & Stream Enqueue APIs (__HIPCC__)
// ============================================================================================================
#if defined(__HIPCC__)

namespace detail {

template <class X = ::strix::hip_wave32_dpp::DefaultExchange>
__device__ __forceinline__ float wave32_sum(float v) noexcept {
    v += ::strix::hip_wave32_dpp::xor32<16U, X>(v);
    v += ::strix::hip_wave32_dpp::xor32<8U, X>(v);
    v += ::strix::hip_wave32_dpp::xor32<4U, X>(v);
    v += ::strix::hip_wave32_dpp::xor32<2U, X>(v);
    v += ::strix::hip_wave32_dpp::xor32<1U, X>(v);
    return v;
}

__device__ __forceinline__ void ssm_step_workgroup_body(
    const Mamba2Shape& shape,
    const float* xbc_row,
    const float* dt_raw_row,
    const float* dt_bias,
    const float* a_log,
    const float* d_skip,
    const float* ssm_state_in,
    float* ssm_state_out,
    float* y_row,
    float* ssm_tape_row) noexcept {
    const std::uint32_t P = shape.head_dim;
    const std::uint32_t N = shape.state_size;
    const std::uint32_t H = shape.local_heads;
    const std::uint32_t hpg = shape.heads_per_group();
    const std::uint32_t d_inner = shape.d_inner();
    const std::uint32_t gn = shape.gn();

    const std::uint32_t p_tiles = (P + kStepPTile - 1U) / kStepPTile;
    const std::uint32_t wg = static_cast<std::uint32_t>(blockIdx.x);
    const std::uint32_t h = wg / p_tiles;
    const std::uint32_t p_tile = wg % p_tiles;
    if (h >= H) return;

    const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
    const std::uint32_t wave_id = tid / kWaveLanes;
    const std::uint32_t lane = tid & (kWaveLanes - 1U);
    const std::uint32_t g = h / hpg;
    const std::uint32_t head_in_group = h % hpg;

    const float dt_h = discretize_dt(dt_raw_row[h], dt_bias[h], shape.dt_min, shape.dt_max);
    const float a_neg = a_from_log(a_log[h]);
    const float dA = decay_from_dt_a(dt_h, a_neg);
    const float D_h = d_skip[h];

    const float* x_h = xbc_row + static_cast<std::uint64_t>(h) * P;
    const float* B_g = xbc_row + d_inner + static_cast<std::uint64_t>(g) * N;
    const float* C_g = xbc_row + d_inner + gn + static_cast<std::uint64_t>(g) * N;

    if (ssm_tape_row != nullptr && p_tile == 0U && tid == 0U) {
        ssm_tape_row[d_inner + gn + h] = dt_h;
    }

    const std::uint32_t p_base = p_tile * kStepPTile;

    // Fast path: N <= 128 (Cascade-3 N=128) -> load B_g and C_g ONCE per wave in float4 registers
    // and reuse across all 4 p-rows owned by this wave!
    if (N <= kWaveStateSpan) {
        const std::uint32_t n_off = lane * kLaneStateFloats;
        const Lane4 b4 = load_lane4(B_g, n_off, N);
        const Lane4 c4 = load_lane4(C_g, n_off, N);

        if (ssm_tape_row != nullptr && head_in_group == 0U && p_tile == 0U && wave_id == 0U) {
            store_lane4(ssm_tape_row + d_inner + static_cast<std::uint64_t>(g) * N, n_off, N, b4);
        }

#pragma unroll
        for (std::uint32_t k = 0U; k < kStepPTile / kStepWavesPerBlock; ++k) {
            const std::uint32_t p = p_base + wave_id + k * kStepWavesPerBlock;
            if (p >= P) continue;
            const float x_hp = x_h[p];
            const float dtx = dt_h * x_hp;
            const std::uint64_t row_off = (static_cast<std::uint64_t>(h) * P + p) * N;
            const Lane4 s_old = load_lane4(ssm_state_in + row_off, n_off, N);
            const Lane4 s_new = ssm_update_lane4(s_old, b4, dA, dtx);
            store_lane4(ssm_state_out + row_off, n_off, N, s_new);

            const float y_acc = wave32_sum(dot_lane4(s_new, c4));
            if (lane == 0U) {
                y_row[static_cast<std::uint64_t>(h) * P + p] = y_acc + D_h * x_hp;
                if (ssm_tape_row != nullptr) {
                    ssm_tape_row[static_cast<std::uint64_t>(h) * P + p] = x_hp;
                }
            }
        }
        return;
    }

    // General path: N > 128 (tiles N in 128-float Wave32 dwordx4 strips).
    if (ssm_tape_row != nullptr && head_in_group == 0U && p_tile == 0U && wave_id == 0U) {
        for (std::uint32_t n0 = 0U; n0 < N; n0 += kWaveStateSpan) {
            const std::uint32_t n_off = n0 + lane * kLaneStateFloats;
            const Lane4 b4 = load_lane4(B_g, n_off, N);
            store_lane4(ssm_tape_row + d_inner + static_cast<std::uint64_t>(g) * N, n_off, N, b4);
        }
    }

    for (std::uint32_t k = 0U; k < kStepPTile / kStepWavesPerBlock; ++k) {
        const std::uint32_t p = p_base + wave_id + k * kStepWavesPerBlock;
        if (p >= P) continue;
        const float x_hp = x_h[p];
        const float dtx = dt_h * x_hp;
        const std::uint64_t row_off = (static_cast<std::uint64_t>(h) * P + p) * N;
        float lane_acc = 0.0f;
        for (std::uint32_t n0 = 0U; n0 < N; n0 += kWaveStateSpan) {
            const std::uint32_t n_off = n0 + lane * kLaneStateFloats;
            const Lane4 b4 = load_lane4(B_g, n_off, N);
            const Lane4 c4 = load_lane4(C_g, n_off, N);
            const Lane4 s_old = load_lane4(ssm_state_in + row_off, n_off, N);
            const Lane4 s_new = ssm_update_lane4(s_old, b4, dA, dtx);
            store_lane4(ssm_state_out + row_off, n_off, N, s_new);
            lane_acc += dot_lane4(s_new, c4);
        }
        const float y_acc = wave32_sum(lane_acc);
        if (lane == 0U) {
            y_row[static_cast<std::uint64_t>(h) * P + p] = y_acc + D_h * x_hp;
            if (ssm_tape_row != nullptr) {
                ssm_tape_row[static_cast<std::uint64_t>(h) * P + p] = x_hp;
            }
        }
    }
}

__device__ __forceinline__ void ssm_replay_workgroup_body(
    const Mamba2Shape& shape,
    const float* a_log,
    const float* ssm_state_published,
    float* ssm_state_out,
    const float* ssm_tape,
    std::uint32_t accepted) noexcept {
    const std::uint32_t P = shape.head_dim;
    const std::uint32_t N = shape.state_size;
    const std::uint32_t H = shape.local_heads;
    const std::uint32_t hpg = shape.heads_per_group();
    const std::uint32_t d_inner = shape.d_inner();
    const std::uint32_t gn = shape.gn();
    const std::uint64_t tape_stride = shape.ssm_replay_input_floats();

    const std::uint32_t p_tiles = (P + kStepPTile - 1U) / kStepPTile;
    const std::uint32_t wg = static_cast<std::uint32_t>(blockIdx.x);
    const std::uint32_t h = wg / p_tiles;
    const std::uint32_t p_tile = wg % p_tiles;
    if (h >= H) return;

    const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
    const std::uint32_t wave_id = tid / kWaveLanes;
    const std::uint32_t lane = tid & (kWaveLanes - 1U);
    const std::uint32_t g = h / hpg;
    const float a_neg = a_from_log(a_log[h]);
    const std::uint32_t p_base = p_tile * kStepPTile;

    for (std::uint32_t k = 0U; k < kStepPTile / kStepWavesPerBlock; ++k) {
        const std::uint32_t p = p_base + wave_id + k * kStepWavesPerBlock;
        if (p >= P) continue;
        const std::uint64_t row_off = (static_cast<std::uint64_t>(h) * P + p) * N;
        for (std::uint32_t n0 = 0U; n0 < N; n0 += kWaveStateSpan) {
            const std::uint32_t n_off = n0 + lane * kLaneStateFloats;
            Lane4 s = load_lane4(ssm_state_published + row_off, n_off, N);
            for (std::uint32_t t = 0U; t < accepted; ++t) {
                const float* tok = ssm_tape + static_cast<std::uint64_t>(t) * tape_stride;
                const float x_hp = tok[static_cast<std::uint64_t>(h) * P + p];
                const float dt_h = tok[d_inner + gn + h];
                const float dA = decay_from_dt_a(dt_h, a_neg);
                const float dtx = dt_h * x_hp;
                const Lane4 b4 = load_lane4(tok + d_inner + static_cast<std::uint64_t>(g) * N, n_off, N);
                s = ssm_update_lane4(s, b4, dA, dtx);
            }
            if (accepted > 0U || ssm_state_out != ssm_state_published) {
                store_lane4(ssm_state_out + row_off, n_off, N, s);
            }
        }
    }
}

}  // namespace detail

// 1a. Single-row Conv1d(k=4, bias=true) + SiLU step (operates directly on interleaved in_proj + d_inner).
[[maybe_unused]] static __global__ __launch_bounds__(kConvBlockThreads) void mamba2_conv1d_step_kernel(
    Mamba2Shape shape,
    float* in_proj_xbc,
    float* xbc_out,
    const float* conv_state_in,
    float* conv_state_out,
    const float* conv_weight,
    const float* conv_bias,
    float* conv_tape_out,
    const std::uint32_t* graph_status) {
    if (graph_status != nullptr && *graph_status != 0U) return;
    const std::uint32_t ch = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ch >= shape.conv_channels()) return;
    const float raw = in_proj_xbc[ch];
    if (conv_tape_out != nullptr) conv_tape_out[ch] = raw;
    float* dst_xbc = (xbc_out != nullptr) ? xbc_out : in_proj_xbc;
    float* dst_state = (conv_state_out != nullptr) ? conv_state_out : const_cast<float*>(conv_state_in);
    conv1d_channel_step(raw, conv_state_in, dst_state, conv_weight, shape.conv_bias ? conv_bias : nullptr, ch,
                        shape.conv_kernel, dst_xbc + ch);
}

// 1b. Multi-slot cohort Conv1d(k=4, bias=true) + SiLU step (`grid.y = slot`, interleaved in_proj stride).
[[maybe_unused]] static __global__ __launch_bounds__(kConvBlockThreads) void mamba2_conv1d_step_slots_kernel(
    Mamba2Shape shape,
    float* in_proj_all,
    std::uint32_t in_proj_row_stride,
    float* xbc_out_all,
    std::uint32_t xbc_out_row_stride,
    const Mamba2SlotDesc* slots,
    const float* conv_weight,
    const float* conv_bias,
    const std::uint32_t* graph_status) {
    if (graph_status != nullptr && *graph_status != 0U) return;
    const std::uint32_t ch = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ch >= shape.conv_channels()) return;
    const Mamba2SlotDesc slot = slots[blockIdx.y];
    const std::uint64_t in_stride = shape.effective_in_proj_stride(in_proj_row_stride);
    float* xbc_in = in_proj_all + static_cast<std::uint64_t>(slot.row_index) * in_stride + shape.xbc_offset();
    const float raw = xbc_in[ch];
    if (slot.conv_tape_out != nullptr) slot.conv_tape_out[ch] = raw;
    float* xbc_dst = (xbc_out_all != nullptr)
                         ? (xbc_out_all + static_cast<std::uint64_t>(slot.row_index) *
                                              ::strix::core::causal_conv::effective_row_stride(
                                                  shape.conv_channels(), xbc_out_row_stride))
                         : xbc_in;
    float* state_dst = (slot.conv_state_out != nullptr) ? slot.conv_state_out : slot.conv_state_in;
    conv1d_channel_step(raw, slot.conv_state_in, state_dst, conv_weight, shape.conv_bias ? conv_bias : nullptr, ch,
                        shape.conv_kernel, xbc_dst + ch);
}

// 2a. Single-row Wave32-tuned SSM step (`grid.x = local_heads * ceil(P/16)`, 128 threads = 4 Wave32s, float4 state).
[[maybe_unused]] static __global__ __launch_bounds__(kStepBlockThreads) void mamba2_ssm_step_kernel(
    Mamba2Shape shape,
    const float* xbc_row,
    const float* dt_raw_row,
    const float* dt_bias,
    const float* a_log,
    const float* d_skip,
    const float* ssm_state_in,
    float* ssm_state_out,
    float* y_row,
    float* ssm_tape_row,
    const std::uint32_t* graph_status) {
    if (graph_status != nullptr && *graph_status != 0U) return;
    float* state_dst = (ssm_state_out != nullptr) ? ssm_state_out : const_cast<float*>(ssm_state_in);
    detail::ssm_step_workgroup_body(shape, xbc_row, dt_raw_row, dt_bias, a_log, d_skip, ssm_state_in, state_dst, y_row,
                                    ssm_tape_row);
}

// 2b. Multi-slot cohort Wave32-tuned SSM step (`grid.y = slot`).
[[maybe_unused]] static __global__ __launch_bounds__(kStepBlockThreads) void mamba2_ssm_step_slots_kernel(
    Mamba2Shape shape,
    const float* in_proj_all,
    std::uint32_t in_proj_row_stride,
    const float* xbc_all,
    std::uint32_t xbc_row_stride,
    const float* dt_bias,
    const float* a_log,
    const float* d_skip,
    const Mamba2SlotDesc* slots,
    float* y_all,
    std::uint32_t y_row_stride,
    const std::uint32_t* graph_status) {
    if (graph_status != nullptr && *graph_status != 0U) return;
    const Mamba2SlotDesc slot = slots[blockIdx.y];
    const std::uint64_t in_stride = shape.effective_in_proj_stride(in_proj_row_stride);
    const float* proj_row = in_proj_all + static_cast<std::uint64_t>(slot.row_index) * in_stride;
    const float* xbc_row =
        (xbc_all != nullptr)
            ? (xbc_all + static_cast<std::uint64_t>(slot.row_index) *
                             ::strix::core::causal_conv::effective_row_stride(shape.conv_channels(), xbc_row_stride))
            : (proj_row + shape.xbc_offset());
    const float* dt_raw_row = proj_row + shape.dt_offset();
    const std::uint64_t ys = ::strix::core::causal_conv::effective_row_stride(shape.d_inner(), y_row_stride);
    float* y_row = y_all + static_cast<std::uint64_t>(slot.row_index) * ys;
    float* state_dst = (slot.ssm_state_out != nullptr) ? slot.ssm_state_out : slot.ssm_state_in;
    detail::ssm_step_workgroup_body(shape, xbc_row, dt_raw_row, dt_bias, a_log, d_skip, slot.ssm_state_in, state_dst,
                                    y_row, slot.ssm_tape_out);
}

// 3. MambaRMSNormGated (`grid.x = local_groups`, `grid.y = rows`, supports norm_before_gate = false & true).
// Reads `z` directly from interleaved `in_proj` via `z_row_stride` (e.g. 10304 / 5152) with zero split copy.
// When `slots != nullptr`, maps `blockIdx.y -> slots[blockIdx.y].row_index` for arbitrary cohort row layouts.
[[maybe_unused]] static __global__ __launch_bounds__(kNormBlockThreads) void mamba2_rms_norm_gated_kernel(
    Mamba2Shape shape,
    const float* y_all,
    std::uint32_t y_row_stride,
    const float* z_all,
    std::uint32_t z_row_stride,
    const float* norm_weight,
    float* out_all,
    std::uint32_t out_row_stride,
    const Mamba2SlotDesc* slots,
    const std::uint32_t* graph_status) {
    if (graph_status != nullptr && *graph_status != 0U) return;
    const std::uint32_t g = static_cast<std::uint32_t>(blockIdx.x);
    const std::uint32_t row = (slots != nullptr) ? slots[blockIdx.y].row_index : static_cast<std::uint32_t>(blockIdx.y);
    if (g >= shape.local_groups) return;

    const std::uint32_t d_inner = shape.d_inner();
    const std::uint32_t gsz = shape.group_size();
    const std::uint64_t ys = ::strix::core::causal_conv::effective_row_stride(d_inner, y_row_stride);
    const std::uint64_t zs = ::strix::core::causal_conv::effective_row_stride(d_inner, z_row_stride);
    const std::uint64_t os = ::strix::core::causal_conv::effective_row_stride(d_inner, out_row_stride);

    const std::uint32_t base = g * gsz;
    const float* y_g = y_all + static_cast<std::uint64_t>(row) * ys + base;
    const float* z_g = z_all + static_cast<std::uint64_t>(row) * zs + base;
    const float* w_g = norm_weight + base;
    float* out_g = out_all + static_cast<std::uint64_t>(row) * os + base;

    const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
    const std::uint32_t wave_id = tid / kWaveLanes;
    const std::uint32_t lane = tid & (kWaveLanes - 1U);
    constexpr std::uint32_t kWaves = kNormBlockThreads / kWaveLanes;  // 8

    float local_sq = 0.0f;
    if (!shape.norm_before_gate) {
        // Cascade-3 default: v = y * silu(z), out = RMSNorm_group(v) * weight
        for (std::uint32_t j = tid; j < gsz; j += kNormBlockThreads) {
            const float v = y_g[j] * silu_f32(z_g[j]);
            out_g[j] = v;
            local_sq += v * v;
        }
    } else {
        // Alternative: out = RMSNorm_group(y) * weight * silu(z)
        for (std::uint32_t j = tid; j < gsz; j += kNormBlockThreads) {
            const float yv = y_g[j];
            local_sq += yv * yv;
        }
    }

    __shared__ float wave_sums[kWaves];
    __shared__ float s_inv_rms;

    const float w_sum = detail::wave32_sum(local_sq);
    if (lane == 0U) wave_sums[wave_id] = w_sum;
    __syncthreads();

    if (tid == 0U) {
        float total = 0.0f;
#pragma unroll
        for (std::uint32_t w = 0U; w < kWaves; ++w) total += wave_sums[w];
        s_inv_rms = 1.0f / sqrtf(total / static_cast<float>(gsz) + shape.rms_eps);
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    if (!shape.norm_before_gate) {
        for (std::uint32_t j = tid; j < gsz; j += kNormBlockThreads) {
            out_g[j] = out_g[j] * inv_rms * w_g[j];
        }
    } else {
        for (std::uint32_t j = tid; j < gsz; j += kNormBlockThreads) {
            out_g[j] = (y_g[j] * inv_rms * w_g[j]) * silu_f32(z_g[j]);
        }
    }
}

// 4a. Transactional single-slot Conv1d prefix replay kernel (replays 0..accepted-1 from published state).
[[maybe_unused]] static __global__ __launch_bounds__(kConvBlockThreads) void mamba2_conv_replay_kernel(
    Mamba2Shape shape,
    const float* conv_state_published,
    float* conv_state_out,
    const float* conv_tape,
    std::uint32_t accepted,
    const std::uint32_t* d_accepted) {
    const std::uint32_t ch = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ch >= shape.conv_channels()) return;
    const std::uint32_t n_acc = (d_accepted != nullptr) ? *d_accepted : accepted;
    conv1d_channel_replay(conv_state_published, conv_state_out, conv_tape, ch, shape.conv_channels(),
                          shape.conv_kernel, n_acc);
}

// 4b. Transactional multi-slot Conv1d prefix replay kernel (`grid.y = slot`).
[[maybe_unused]] static __global__ __launch_bounds__(kConvBlockThreads) void mamba2_conv_replay_slots_kernel(
    Mamba2Shape shape,
    const Mamba2ReplaySlotDesc* slots) {
    const std::uint32_t ch = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ch >= shape.conv_channels()) return;
    const Mamba2ReplaySlotDesc slot = slots[blockIdx.y];
    if (slot.conv_state_published == nullptr || slot.conv_state_out == nullptr) return;
    const std::uint32_t n_acc = (slot.d_accepted != nullptr) ? *slot.d_accepted : slot.accepted;
    conv1d_channel_replay(slot.conv_state_published, slot.conv_state_out, slot.conv_tape, ch, shape.conv_channels(),
                          shape.conv_kernel, n_acc);
}

// 5a. Transactional single-slot SSM prefix replay kernel (Wave32 dwordx4 state kept in registers across 0..accepted-1).
[[maybe_unused]] static __global__ __launch_bounds__(kStepBlockThreads) void mamba2_ssm_replay_kernel(
    Mamba2Shape shape,
    const float* a_log,
    const float* ssm_state_published,
    float* ssm_state_out,
    const float* ssm_tape,
    std::uint32_t accepted,
    const std::uint32_t* d_accepted) {
    const std::uint32_t n_acc = (d_accepted != nullptr) ? *d_accepted : accepted;
    detail::ssm_replay_workgroup_body(shape, a_log, ssm_state_published, ssm_state_out, ssm_tape, n_acc);
}

// 5b. Transactional multi-slot SSM prefix replay kernel (`grid.y = slot`).
[[maybe_unused]] static __global__ __launch_bounds__(kStepBlockThreads) void mamba2_ssm_replay_slots_kernel(
    Mamba2Shape shape,
    const float* a_log,
    const Mamba2ReplaySlotDesc* slots) {
    const Mamba2ReplaySlotDesc slot = slots[blockIdx.y];
    if (slot.ssm_state_published == nullptr || slot.ssm_state_out == nullptr) return;
    const std::uint32_t n_acc = (slot.d_accepted != nullptr) ? *slot.d_accepted : slot.accepted;
    detail::ssm_replay_workgroup_body(shape, a_log, slot.ssm_state_published, slot.ssm_state_out, slot.ssm_tape, n_acc);
}

// ---- Stream Enqueue Helpers ----

inline hipError_t enqueue_rms_norm_gated(
    const Mamba2Shape& shape,
    std::uint32_t num_rows,
    const float* y_all,
    std::uint32_t y_row_stride,
    const float* z_all,
    std::uint32_t z_row_stride,
    const float* norm_weight,
    float* out_all,
    std::uint32_t out_row_stride,
    hipStream_t stream,
    const std::uint32_t* graph_status = nullptr,
    const Mamba2SlotDesc* slots = nullptr) {
    if (!shape.valid() || num_rows == 0U) return shape.valid() ? hipSuccess : hipErrorInvalidValue;
    const dim3 grid(shape.local_groups, num_rows, 1U);
    const dim3 block(kNormBlockThreads, 1U, 1U);
    hipLaunchKernelGGL(mamba2_rms_norm_gated_kernel, grid, block, 0, stream, shape, y_all, y_row_stride, z_all,
                       z_row_stride, norm_weight, out_all, out_row_stride, slots, graph_status);
    return hipGetLastError();
}

// Full single-row decode step: conv1d(k=4, bias=true)+SiLU -> Wave32 SSM -> MambaRMSNormGated.
// Operates directly on the interleaved `in_proj` row (`[z | xBC | dt_raw]`, width 10304 / 5152) with zero split copy.
// `y_scratch` holds intermediate pre-norm SSM output [d_inner]; `out` receives final post-norm output [d_inner].
inline hipError_t enqueue_step(
    const Mamba2Shape& shape,
    const Mamba2LayerWeightsView& weights,
    float* in_proj_row,
    const float* conv_state_in,
    float* conv_state_out,
    const float* ssm_state_in,
    float* ssm_state_out,
    float* y_scratch,
    float* out,
    hipStream_t stream,
    float* xbc_out = nullptr,
    float* conv_tape_out = nullptr,
    float* ssm_tape_out = nullptr,
    const std::uint32_t* graph_status = nullptr) {
    if (!shape.valid()) return hipErrorInvalidValue;
    const StepLaunchPlan plan = make_step_launch_plan(shape, 1U);

    // 1. Causal depthwise conv1d + bias + SiLU on in_proj_row + d_inner (in-place when xbc_out == nullptr).
    hipLaunchKernelGGL(mamba2_conv1d_step_kernel, dim3(plan.conv_grid_x, 1U, 1U), dim3(plan.conv_block_x, 1U, 1U), 0,
                       stream, shape, in_proj_row + shape.xbc_offset(), xbc_out, conv_state_in, conv_state_out,
                       weights.conv_weight, weights.conv_bias, conv_tape_out, graph_status);
    if (const hipError_t err = hipGetLastError(); err != hipSuccess) return err;

    // 2. Wave32 dwordx4-coalesced SSM recurrence + D*x skip.
    const float* xbc_src = (xbc_out != nullptr) ? xbc_out : (in_proj_row + shape.xbc_offset());
    hipLaunchKernelGGL(mamba2_ssm_step_kernel, dim3(plan.ssm_grid_x, 1U, 1U), dim3(plan.ssm_block_x, 1U, 1U), 0, stream,
                       shape, xbc_src, in_proj_row + shape.dt_offset(), weights.dt_bias, weights.a_log, weights.d,
                       ssm_state_in, ssm_state_out, y_scratch, ssm_tape_out, graph_status);
    if (const hipError_t err = hipGetLastError(); err != hipSuccess) return err;

    // 3. MambaRMSNormGated (norm_before_gate = false, group_size = 512), reading z from in_proj_row + 0.
    return enqueue_rms_norm_gated(shape, 1U, y_scratch, 0U, in_proj_row + shape.z_offset(), 0U, weights.norm_weight,
                                  out, 0U, stream, graph_status);
}

// Multi-slot cohort decode step (`grid.y = slot` across Conv1d, SSM, and MambaRMSNormGated).
// `slots` is a device array of `num_slots` Mamba2SlotDesc entries; `in_proj_all` has row stride `in_proj_row_stride`
// (0 defaults to shape.in_proj_width(), e.g. 10304 for TP1 / 5152 for TP2).
inline hipError_t enqueue_step_slots(
    const Mamba2Shape& shape,
    const Mamba2LayerWeightsView& weights,
    std::uint32_t num_slots,
    const Mamba2SlotDesc* slots,
    float* in_proj_all,
    std::uint32_t in_proj_row_stride,
    float* y_scratch_all,
    std::uint32_t y_row_stride,
    float* out_all,
    std::uint32_t out_row_stride,
    hipStream_t stream,
    float* xbc_out_all = nullptr,
    std::uint32_t xbc_out_row_stride = 0U,
    const std::uint32_t* graph_status = nullptr) {
    if (!shape.valid() || num_slots == 0U) return shape.valid() ? hipSuccess : hipErrorInvalidValue;
    const StepLaunchPlan plan = make_step_launch_plan(shape, num_slots);
    const std::uint32_t eff_in_stride = static_cast<std::uint32_t>(shape.effective_in_proj_stride(in_proj_row_stride));

    hipLaunchKernelGGL(mamba2_conv1d_step_slots_kernel, dim3(plan.conv_grid_x, num_slots, 1U),
                       dim3(plan.conv_block_x, 1U, 1U), 0, stream, shape, in_proj_all, eff_in_stride, xbc_out_all,
                       xbc_out_row_stride, slots, weights.conv_weight, weights.conv_bias, graph_status);
    if (const hipError_t err = hipGetLastError(); err != hipSuccess) return err;

    hipLaunchKernelGGL(mamba2_ssm_step_slots_kernel, dim3(plan.ssm_grid_x, num_slots, 1U),
                       dim3(plan.ssm_block_x, 1U, 1U), 0, stream, shape, in_proj_all, eff_in_stride, xbc_out_all,
                       xbc_out_row_stride, weights.dt_bias, weights.a_log, weights.d, slots, y_scratch_all,
                       y_row_stride, graph_status);
    if (const hipError_t err = hipGetLastError(); err != hipSuccess) return err;

    return enqueue_rms_norm_gated(shape, num_slots, y_scratch_all, y_row_stride, in_proj_all + shape.z_offset(),
                                  eff_in_stride, weights.norm_weight, out_all, out_row_stride, stream, graph_status,
                                  slots);
}

// Transactional rollback/replay of accepted prefix `0..accepted-1` from published (conv, ssm) state.
// When `d_accepted != nullptr`, reads accepted count on-device (HIP Graph compatible without host readback).
inline hipError_t enqueue_replay(
    const Mamba2Shape& shape,
    const float* a_log,
    const float* conv_state_published,
    float* conv_state_out,
    const float* conv_tape,
    const float* ssm_state_published,
    float* ssm_state_out,
    const float* ssm_tape,
    std::uint32_t accepted,
    hipStream_t stream,
    const std::uint32_t* d_accepted = nullptr) {
    if (!shape.valid()) return hipErrorInvalidValue;
    const StepLaunchPlan plan = make_step_launch_plan(shape, 1U);

    if (conv_state_published != nullptr && conv_state_out != nullptr) {
        hipLaunchKernelGGL(mamba2_conv_replay_kernel, dim3(plan.conv_grid_x, 1U, 1U), dim3(plan.conv_block_x, 1U, 1U),
                           0, stream, shape, conv_state_published, conv_state_out, conv_tape, accepted, d_accepted);
        if (const hipError_t err = hipGetLastError(); err != hipSuccess) return err;
    }

    if (ssm_state_published != nullptr && ssm_state_out != nullptr) {
        hipLaunchKernelGGL(mamba2_ssm_replay_kernel, dim3(plan.ssm_grid_x, 1U, 1U), dim3(plan.ssm_block_x, 1U, 1U), 0,
                           stream, shape, a_log, ssm_state_published, ssm_state_out, ssm_tape, accepted, d_accepted);
        if (const hipError_t err = hipGetLastError(); err != hipSuccess) return err;
    }
    return hipSuccess;
}

// Multi-slot transactional rollback/replay (`grid.y = slot`).
inline hipError_t enqueue_replay_slots(
    const Mamba2Shape& shape,
    const float* a_log,
    std::uint32_t num_slots,
    const Mamba2ReplaySlotDesc* slots,
    hipStream_t stream) {
    if (!shape.valid() || num_slots == 0U) return shape.valid() ? hipSuccess : hipErrorInvalidValue;
    const StepLaunchPlan plan = make_step_launch_plan(shape, num_slots);

    hipLaunchKernelGGL(mamba2_conv_replay_slots_kernel, dim3(plan.conv_grid_x, num_slots, 1U),
                       dim3(plan.conv_block_x, 1U, 1U), 0, stream, shape, slots);
    if (const hipError_t err = hipGetLastError(); err != hipSuccess) return err;

    hipLaunchKernelGGL(mamba2_ssm_replay_slots_kernel, dim3(plan.ssm_grid_x, num_slots, 1U),
                       dim3(plan.ssm_block_x, 1U, 1U), 0, stream, shape, a_log, slots);
    return hipGetLastError();
}

#endif  // defined(__HIPCC__)

// ============================================================================================================
// Portable Host Wave32 Emulation (exact same workgroup/lane/dwordx4/reduction decomposition for CPU parity)
// ============================================================================================================
namespace host {

inline float wave32_butterfly_sum(const float (&lane_vals)[kWaveLanes]) noexcept {
    float v[kWaveLanes];
    for (std::uint32_t i = 0U; i < kWaveLanes; ++i) v[i] = lane_vals[i];
    for (std::uint32_t d = 16U; d >= 1U; d >>= 1U) {
        float next[kWaveLanes];
        for (std::uint32_t l = 0U; l < kWaveLanes; ++l) {
            next[l] = v[l] + v[l ^ d];
        }
        for (std::uint32_t l = 0U; l < kWaveLanes; ++l) v[l] = next[l];
    }
    return v[0];
}

// Host emulation of mamba2_conv1d_step_kernel (in-place or out-of-place, optional conv_tape).
inline void conv1d_step(
    const Mamba2Shape& shape,
    float* in_proj_xbc,
    float* xbc_out,
    const float* conv_state_in,
    float* conv_state_out,
    const float* conv_weight,
    const float* conv_bias,
    float* conv_tape_out = nullptr) noexcept {
    float* dst_xbc = (xbc_out != nullptr) ? xbc_out : in_proj_xbc;
    float* dst_state = (conv_state_out != nullptr) ? conv_state_out : const_cast<float*>(conv_state_in);
    const float* bias_ptr = shape.conv_bias ? conv_bias : nullptr;
    const std::uint32_t C = shape.conv_channels();
    for (std::uint32_t ch = 0U; ch < C; ++ch) {
        const float raw = in_proj_xbc[ch];
        if (conv_tape_out != nullptr) conv_tape_out[ch] = raw;
        conv1d_channel_step(raw, conv_state_in, dst_state, conv_weight, bias_ptr, ch, shape.conv_kernel, dst_xbc + ch);
    }
}

// Host emulation of mamba2_ssm_step_kernel (exact (h, p_tile=16) / 4-Wave32 / Lane4 / butterfly reduction).
inline void ssm_step(
    const Mamba2Shape& shape,
    const float* xbc_row,
    const float* dt_raw_row,
    const float* dt_bias,
    const float* a_log,
    const float* d_skip,
    const float* ssm_state_in,
    float* ssm_state_out,
    float* y_row,
    float* ssm_tape_row = nullptr) noexcept {
    const std::uint32_t H = shape.local_heads;
    const std::uint32_t P = shape.head_dim;
    const std::uint32_t N = shape.state_size;
    const std::uint32_t hpg = shape.heads_per_group();
    const std::uint32_t d_inner = shape.d_inner();
    const std::uint32_t gn = shape.gn();
    const std::uint32_t p_tiles = (P + kStepPTile - 1U) / kStepPTile;
    float* state_dst = (ssm_state_out != nullptr) ? ssm_state_out : const_cast<float*>(ssm_state_in);

    for (std::uint32_t wg = 0U; wg < H * p_tiles; ++wg) {
        const std::uint32_t h = wg / p_tiles;
        const std::uint32_t p_tile = wg % p_tiles;
        const std::uint32_t g = h / hpg;
        const std::uint32_t head_in_group = h % hpg;

        const float dt_h = discretize_dt(dt_raw_row[h], dt_bias[h], shape.dt_min, shape.dt_max);
        const float a_neg = a_from_log(a_log[h]);
        const float dA = decay_from_dt_a(dt_h, a_neg);
        const float D_h = d_skip[h];

        const float* x_h = xbc_row + static_cast<std::uint64_t>(h) * P;
        const float* B_g = xbc_row + d_inner + static_cast<std::uint64_t>(g) * N;
        const float* C_g = xbc_row + d_inner + gn + static_cast<std::uint64_t>(g) * N;

        if (ssm_tape_row != nullptr && p_tile == 0U) {
            ssm_tape_row[d_inner + gn + h] = dt_h;
            if (head_in_group == 0U) {
                for (std::uint32_t n0 = 0U; n0 < N; n0 += kWaveStateSpan) {
                    for (std::uint32_t lane = 0U; lane < kWaveLanes; ++lane) {
                        const std::uint32_t n_off = n0 + lane * kLaneStateFloats;
                        store_lane4(ssm_tape_row + d_inner + static_cast<std::uint64_t>(g) * N, n_off, N,
                                    load_lane4(B_g, n_off, N));
                    }
                }
            }
        }

        const std::uint32_t p_base = p_tile * kStepPTile;
        for (std::uint32_t wave_id = 0U; wave_id < kStepWavesPerBlock; ++wave_id) {
            for (std::uint32_t k = 0U; k < kStepPTile / kStepWavesPerBlock; ++k) {
                const std::uint32_t p = p_base + wave_id + k * kStepWavesPerBlock;
                if (p >= P) continue;
                const float x_hp = x_h[p];
                const float dtx = dt_h * x_hp;
                const std::uint64_t row_off = (static_cast<std::uint64_t>(h) * P + p) * N;

                float lane_acc[kWaveLanes]{};
                for (std::uint32_t n0 = 0U; n0 < N; n0 += kWaveStateSpan) {
                    for (std::uint32_t lane = 0U; lane < kWaveLanes; ++lane) {
                        const std::uint32_t n_off = n0 + lane * kLaneStateFloats;
                        const Lane4 b4 = load_lane4(B_g, n_off, N);
                        const Lane4 c4 = load_lane4(C_g, n_off, N);
                        const Lane4 s_old = load_lane4(ssm_state_in + row_off, n_off, N);
                        const Lane4 s_new = ssm_update_lane4(s_old, b4, dA, dtx);
                        store_lane4(state_dst + row_off, n_off, N, s_new);
                        lane_acc[lane] += dot_lane4(s_new, c4);
                    }
                }
                const float y_acc = wave32_butterfly_sum(lane_acc);
                y_row[static_cast<std::uint64_t>(h) * P + p] = y_acc + D_h * x_hp;
                if (ssm_tape_row != nullptr) {
                    ssm_tape_row[static_cast<std::uint64_t>(h) * P + p] = x_hp;
                }
            }
        }
    }
}

// Host emulation of mamba2_rms_norm_gated_kernel (exact Wave32 + 8-wave reduction, strided z).
inline void rms_norm_gated(
    const Mamba2Shape& shape,
    std::uint32_t num_rows,
    const float* y_all,
    std::uint32_t y_row_stride,
    const float* z_all,
    std::uint32_t z_row_stride,
    const float* norm_weight,
    float* out_all,
    std::uint32_t out_row_stride) noexcept {
    const std::uint32_t d_inner = shape.d_inner();
    const std::uint32_t gsz = shape.group_size();
    const std::uint64_t ys = ::strix::core::causal_conv::effective_row_stride(d_inner, y_row_stride);
    const std::uint64_t zs = ::strix::core::causal_conv::effective_row_stride(d_inner, z_row_stride);
    const std::uint64_t os = ::strix::core::causal_conv::effective_row_stride(d_inner, out_row_stride);
    constexpr std::uint32_t kWaves = kNormBlockThreads / kWaveLanes;

    for (std::uint32_t row = 0U; row < num_rows; ++row) {
        for (std::uint32_t g = 0U; g < shape.local_groups; ++g) {
            const std::uint32_t base = g * gsz;
            const float* y_g = y_all + static_cast<std::uint64_t>(row) * ys + base;
            const float* z_g = z_all + static_cast<std::uint64_t>(row) * zs + base;
            const float* w_g = norm_weight + base;
            float* out_g = out_all + static_cast<std::uint64_t>(row) * os + base;

            float wave_sums[kWaves]{};
            for (std::uint32_t w = 0U; w < kWaves; ++w) {
                float lane_sq[kWaveLanes]{};
                for (std::uint32_t lane = 0U; lane < kWaveLanes; ++lane) {
                    const std::uint32_t tid = w * kWaveLanes + lane;
                    float sq = 0.0f;
                    if (!shape.norm_before_gate) {
                        for (std::uint32_t j = tid; j < gsz; j += kNormBlockThreads) {
                            const float v = y_g[j] * silu_f32(z_g[j]);
                            out_g[j] = v;
                            sq += v * v;
                        }
                    } else {
                        for (std::uint32_t j = tid; j < gsz; j += kNormBlockThreads) {
                            const float yv = y_g[j];
                            sq += yv * yv;
                        }
                    }
                    lane_sq[lane] = sq;
                }
                wave_sums[w] = wave32_butterfly_sum(lane_sq);
            }
            float total = 0.0f;
            for (std::uint32_t w = 0U; w < kWaves; ++w) total += wave_sums[w];
            const float inv_rms = 1.0f / std::sqrt(total / static_cast<float>(gsz) + shape.rms_eps);

            if (!shape.norm_before_gate) {
                for (std::uint32_t j = 0U; j < gsz; ++j) {
                    out_g[j] = out_g[j] * inv_rms * w_g[j];
                }
            } else {
                for (std::uint32_t j = 0U; j < gsz; ++j) {
                    out_g[j] = (y_g[j] * inv_rms * w_g[j]) * silu_f32(z_g[j]);
                }
            }
        }
    }
}

// Host emulation of full single-row decode step (conv1d + SSM + MambaRMSNormGated).
inline void step(
    const Mamba2Shape& shape,
    const Mamba2LayerWeightsView& weights,
    float* in_proj_row,
    const float* conv_state_in,
    float* conv_state_out,
    const float* ssm_state_in,
    float* ssm_state_out,
    float* y_scratch,
    float* out,
    float* xbc_out = nullptr,
    float* conv_tape_out = nullptr,
    float* ssm_tape_out = nullptr) noexcept {
    conv1d_step(shape, in_proj_row + shape.xbc_offset(), xbc_out, conv_state_in, conv_state_out, weights.conv_weight,
                weights.conv_bias, conv_tape_out);
    const float* xbc_src = (xbc_out != nullptr) ? xbc_out : (in_proj_row + shape.xbc_offset());
    ssm_step(shape, xbc_src, in_proj_row + shape.dt_offset(), weights.dt_bias, weights.a_log, weights.d, ssm_state_in,
             ssm_state_out, y_scratch, ssm_tape_out);
    rms_norm_gated(shape, 1U, y_scratch, 0U, in_proj_row + shape.z_offset(), 0U, weights.norm_weight, out, 0U);
}

// Host emulation of multi-slot cohort decode step (`grid.y = slot`).
inline void step_slots(
    const Mamba2Shape& shape,
    const Mamba2LayerWeightsView& weights,
    std::uint32_t num_slots,
    const Mamba2SlotDesc* slots,
    float* in_proj_all,
    std::uint32_t in_proj_row_stride,
    float* y_scratch_all,
    std::uint32_t y_row_stride,
    float* out_all,
    std::uint32_t out_row_stride,
    float* xbc_out_all = nullptr,
    std::uint32_t xbc_out_row_stride = 0U) noexcept {
    const std::uint64_t in_stride = shape.effective_in_proj_stride(in_proj_row_stride);
    const std::uint64_t xbc_stride =
        ::strix::core::causal_conv::effective_row_stride(shape.conv_channels(), xbc_out_row_stride);
    const std::uint64_t ys = ::strix::core::causal_conv::effective_row_stride(shape.d_inner(), y_row_stride);
    const std::uint64_t os = ::strix::core::causal_conv::effective_row_stride(shape.d_inner(), out_row_stride);

    for (std::uint32_t s = 0U; s < num_slots; ++s) {
        const Mamba2SlotDesc& slot = slots[s];
        float* proj_row = in_proj_all + static_cast<std::uint64_t>(slot.row_index) * in_stride;
        float* xbc_dst =
            (xbc_out_all != nullptr) ? (xbc_out_all + static_cast<std::uint64_t>(slot.row_index) * xbc_stride) : nullptr;
        float* y_row = y_scratch_all + static_cast<std::uint64_t>(slot.row_index) * ys;
        float* out_row = out_all + static_cast<std::uint64_t>(slot.row_index) * os;
        step(shape, weights, proj_row, slot.conv_state_in, slot.conv_state_out, slot.ssm_state_in, slot.ssm_state_out,
             y_row, out_row, xbc_dst, slot.conv_tape_out, slot.ssm_tape_out);
    }
}

// Host emulation of transactional prefix replay (`0..accepted-1` from published state).
inline void replay(
    const Mamba2Shape& shape,
    const float* a_log,
    const float* conv_state_published,
    float* conv_state_out,
    const float* conv_tape,
    const float* ssm_state_published,
    float* ssm_state_out,
    const float* ssm_tape,
    std::uint32_t accepted) noexcept {
    if (conv_state_published != nullptr && conv_state_out != nullptr) {
        const std::uint32_t C = shape.conv_channels();
        for (std::uint32_t ch = 0U; ch < C; ++ch) {
            conv1d_channel_replay(conv_state_published, conv_state_out, conv_tape, ch, C, shape.conv_kernel, accepted);
        }
    }

    if (ssm_state_published != nullptr && ssm_state_out != nullptr) {
        const std::uint32_t H = shape.local_heads;
        const std::uint32_t P = shape.head_dim;
        const std::uint32_t N = shape.state_size;
        const std::uint32_t hpg = shape.heads_per_group();
        const std::uint32_t d_inner = shape.d_inner();
        const std::uint32_t gn = shape.gn();
        const std::uint64_t tape_stride = shape.ssm_replay_input_floats();
        const std::uint32_t p_tiles = (P + kStepPTile - 1U) / kStepPTile;

        for (std::uint32_t wg = 0U; wg < H * p_tiles; ++wg) {
            const std::uint32_t h = wg / p_tiles;
            const std::uint32_t p_tile = wg % p_tiles;
            const std::uint32_t g = h / hpg;
            const float a_neg = a_from_log(a_log[h]);
            const std::uint32_t p_base = p_tile * kStepPTile;

            for (std::uint32_t p = p_base; p < p_base + kStepPTile && p < P; ++p) {
                const std::uint64_t row_off = (static_cast<std::uint64_t>(h) * P + p) * N;
                for (std::uint32_t n0 = 0U; n0 < N; n0 += kWaveStateSpan) {
                    for (std::uint32_t lane = 0U; lane < kWaveLanes; ++lane) {
                        const std::uint32_t n_off = n0 + lane * kLaneStateFloats;
                        Lane4 s = load_lane4(ssm_state_published + row_off, n_off, N);
                        for (std::uint32_t t = 0U; t < accepted; ++t) {
                            const float* tok = ssm_tape + static_cast<std::uint64_t>(t) * tape_stride;
                            const float x_hp = tok[static_cast<std::uint64_t>(h) * P + p];
                            const float dt_h = tok[d_inner + gn + h];
                            const float dA = decay_from_dt_a(dt_h, a_neg);
                            const float dtx = dt_h * x_hp;
                            const Lane4 b4 =
                                load_lane4(tok + d_inner + static_cast<std::uint64_t>(g) * N, n_off, N);
                            s = ssm_update_lane4(s, b4, dA, dtx);
                        }
                        if (accepted > 0U || ssm_state_out != ssm_state_published) {
                            store_lane4(ssm_state_out + row_off, n_off, N, s);
                        }
                    }
                }
            }
        }
    }
}

inline void replay_slots(
    const Mamba2Shape& shape,
    const float* a_log,
    std::uint32_t num_slots,
    const Mamba2ReplaySlotDesc* slots) noexcept {
    for (std::uint32_t s = 0U; s < num_slots; ++s) {
        const Mamba2ReplaySlotDesc& slot = slots[s];
        const std::uint32_t n_acc = (slot.d_accepted != nullptr) ? *slot.d_accepted : slot.accepted;
        replay(shape, a_log, slot.conv_state_published, slot.conv_state_out, slot.conv_tape, slot.ssm_state_published,
               slot.ssm_state_out, slot.ssm_tape, n_acc);
    }
}

}  // namespace host

}  // namespace strix::ops::recur::mamba2

#undef STRIX_MAMBA2_HD
