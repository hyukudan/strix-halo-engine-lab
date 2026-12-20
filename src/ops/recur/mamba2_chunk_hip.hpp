#pragma once
// Shared Mamba-2 HIP chunked SSD prefill (chunk_size = 128, non-multiple tails, non-zero initial state)
// + fused MambaRMSNormGated for Strix Halo (gfx1151, Wave32).
//
// Mathematical contract matches the merged FP32 host oracle:
//   include/strix/nemotron_cascade3/reference_cpu.hpp & src/nemotron_cascade3/reference_cpu.cpp
//
// Exact 4-stage SSD decomposition (plus Stage 0 Conv1d sequence & Stage 5 MambaRMSNormGated):
//   Stage 0: Causal depthwise Conv1d(k=4, bias=true) + SiLU over seq_len rows (in-place on interleaved in_proj
//            with row stride 10304 / 5152, reusing short_convolution_ring.hpp register-ahead pattern).
//   Stage 1: Discretize dt = clamp(softplus(dt_raw + dt_bias), dt_min, dt_max) (0 on padded tail),
//            a[l] = dt[l] * (-exp(a_log)), inclusive prefix sum a_cumsum[l], and exact backward suffix
//            decay_to_end[s] = exp(sum_{j=s+1..Q-1} a[j]) (zero catastrophic cancellation).
//   Stage 2: Parallel intra-chunk state contributions chunk_states[ch, h, p, n] (Wave32 dwordx4 along N).
//   Stage 3: In-place inter-chunk recurrence across chunks ch = 0..num_chunks-1 (Wave32 dwordx4 along N):
//            writes entering state S_in[ch] back into chunk_states[ch] and final state to ssm_state_out.
//   Stage 4: LDS-tiled chunk output Y[t, h, p] = Y_diag + Y_off + D[h] * x[t, h, p] (26 KiB LDS/WG,
//            zero giant [Q x Q] global workspace, exact backward segment decay L[l, s]).
//   Stage 5: MambaRMSNormGated (norm_before_gate = false, group_size = 512), reading z straight from in_proj.
//
// Supports arbitrary TP head/group sharding (TP1: 64H/8G, TP2: 32H/4G, etc.) with ZERO comms inside Mamba-2.
// Compiles cleanly under both hipcc (__HIPCC__) and standard C++20 host compilers (g++/clang++).

#include "ops/recur/mamba2_step_hip.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__HIPCC__)
#define STRIX_MAMBA2_CHUNK_HD __host__ __device__ __forceinline__
#else
#define STRIX_MAMBA2_CHUNK_HD inline
#endif

namespace strix::ops::recur::mamba2 {

inline constexpr std::uint32_t kChunkCumsumThreads = 128U;  // 4 Wave32s (exact fit for Cascade-3 Q=128)
inline constexpr std::uint32_t kChunkOutTileL = 16U;        // 16 time steps per output workgroup
inline constexpr std::uint32_t kChunkOutTileP = 64U;        // 64 head_dim columns per output workgroup (Cascade-3 P=64)
inline constexpr std::uint32_t kChunkOutMaxLdsA = 256U;     // LDS cache for a_chunk when Q <= 256
inline constexpr std::uint32_t kChunkConvAhead = 8U;        // register-ahead rows for conv1d sequence
inline constexpr std::uint32_t kChunkConvSeqTile = 256U;    // seq_chunk_256 for 2D Halo-3 conv1d tiling
inline constexpr std::uint32_t kChunkConv2dMinSeqLen = 512U;  // keep 1D fallback for seq_len < 512

[[nodiscard]] STRIX_MAMBA2_CHUNK_HD constexpr std::uint64_t align_up_16(std::uint64_t n) noexcept {
    return (n + 15ULL) & ~15ULL;
}

[[nodiscard]] STRIX_MAMBA2_CHUNK_HD constexpr std::uint32_t chunk_count(
    std::uint32_t seq_len, std::uint32_t chunk_size) noexcept {
    return (seq_len == 0U || chunk_size == 0U) ? 0U : ((seq_len + chunk_size - 1U) / chunk_size);
}

// Deterministic 64B-aligned FP32 workspace layout for chunked SSD prefill (single contiguous allocation).
struct Mamba2ChunkWorkspaceLayout {
    std::uint32_t num_chunks = 0U;
    std::uint64_t dt_chunk_offset = 0ULL;      // [num_chunks, H, Q]
    std::uint64_t a_chunk_offset = 0ULL;       // [num_chunks, H, Q]
    std::uint64_t a_cumsum_offset = 0ULL;      // [num_chunks, H, Q]
    std::uint64_t decay_to_end_offset = 0ULL;  // [num_chunks, H, Q]
    std::uint64_t chunk_states_offset = 0ULL;  // [num_chunks, H, P, N] (reused in-place by Stage 3!)
    std::uint64_t y_scratch_offset = 0ULL;     // [seq_len, d_inner]
    std::uint64_t total_floats = 0ULL;

    [[nodiscard]] STRIX_MAMBA2_CHUNK_HD constexpr std::uint64_t total_bytes() const noexcept {
        return total_floats * sizeof(float);
    }
};

[[nodiscard]] STRIX_MAMBA2_CHUNK_HD constexpr Mamba2ChunkWorkspaceLayout make_chunk_workspace_layout(
    const Mamba2Shape& shape, std::uint32_t seq_len, bool include_y_scratch = true) noexcept {
    Mamba2ChunkWorkspaceLayout layout{};
    if (!shape.valid() || seq_len == 0U) return layout;
    const std::uint32_t nch = chunk_count(seq_len, shape.chunk_size);
    const std::uint64_t ch_hq = static_cast<std::uint64_t>(nch) * shape.local_heads * shape.chunk_size;
    const std::uint64_t ch_hpn = static_cast<std::uint64_t>(nch) * shape.ssm_state_elements();
    const std::uint64_t y_elems =
        include_y_scratch ? (static_cast<std::uint64_t>(seq_len) * shape.d_inner()) : 0ULL;

    std::uint64_t off = 0ULL;
    layout.num_chunks = nch;
    layout.dt_chunk_offset = off;
    off = align_up_16(off + ch_hq);
    layout.a_chunk_offset = off;
    off = align_up_16(off + ch_hq);
    layout.a_cumsum_offset = off;
    off = align_up_16(off + ch_hq);
    layout.decay_to_end_offset = off;
    off = align_up_16(off + ch_hq);
    layout.chunk_states_offset = off;
    off = align_up_16(off + ch_hpn);
    layout.y_scratch_offset = off;
    off = align_up_16(off + y_elems);
    layout.total_floats = off;
    return layout;
}

struct Mamba2ChunkWorkspaceView {
    float* dt_chunk = nullptr;
    float* a_chunk = nullptr;
    float* a_cumsum = nullptr;
    float* decay_to_end = nullptr;
    float* chunk_states = nullptr;
    float* y_scratch = nullptr;

    [[nodiscard]] STRIX_MAMBA2_CHUNK_HD static Mamba2ChunkWorkspaceView bind(
        float* base, const Mamba2ChunkWorkspaceLayout& layout) noexcept {
        return Mamba2ChunkWorkspaceView{
            base + layout.dt_chunk_offset,
            base + layout.a_chunk_offset,
            base + layout.a_cumsum_offset,
            base + layout.decay_to_end_offset,
            base + layout.chunk_states_offset,
            base + layout.y_scratch_offset,
        };
    }
};

struct ChunkLaunchPlan {
    std::uint32_t num_chunks = 0U;
    std::uint32_t conv_grid_x = 0U;
    std::uint32_t p_tiles_16 = 0U;
    std::uint32_t l_tiles_16 = 0U;
    std::uint32_t p_tiles_64 = 0U;
    std::uint32_t state_grid_x = 0U;
    std::uint32_t out_grid_x = 0U;
};

// 2D conv1d grid.y helper: tiles seq_len into 256-row chunks with Halo-3 overlap for out-of-place
// runs when seq_len >= 512 (24/12 CTAs -> 192/96 CTAs at 2K to fill all 40 CUs on gfx1151).
// Returns 1 for in-place updates (where reading raw halo rows across CTAs would race) or short sequences.
[[nodiscard]] STRIX_MAMBA2_CHUNK_HD constexpr std::uint32_t conv_seq_grid_y(
    std::uint32_t seq_len, bool in_place = false) noexcept {
    if (in_place || seq_len < kChunkConv2dMinSeqLen) return 1U;
    return (seq_len + kChunkConvSeqTile - 1U) / kChunkConvSeqTile;
}

[[nodiscard]] STRIX_MAMBA2_CHUNK_HD constexpr ChunkLaunchPlan make_chunk_launch_plan(
    const Mamba2Shape& shape, std::uint32_t seq_len) noexcept {
    const std::uint32_t nch = chunk_count(seq_len, shape.chunk_size);
    const std::uint32_t p16 = (shape.head_dim + kStepPTile - 1U) / kStepPTile;
    const std::uint32_t l16 = (shape.chunk_size + kChunkOutTileL - 1U) / kChunkOutTileL;
    const std::uint32_t p64 = (shape.head_dim + kChunkOutTileP - 1U) / kChunkOutTileP;
    return ChunkLaunchPlan{
        nch,
        (shape.conv_channels() + kConvBlockThreads - 1U) / kConvBlockThreads,
        p16,
        l16,
        p64,
        shape.local_heads * p16,
        shape.local_heads * l16,
    };
}

// ============================================================================================================
// HIP Device Kernels & Stream Enqueue APIs (__HIPCC__)
// ============================================================================================================
#if defined(__HIPCC__)

namespace detail {

__device__ __forceinline__ float wave32_inclusive_scan(float v, std::uint32_t lane) noexcept {
#pragma unroll
    for (unsigned d = 1U; d < kWaveLanes; d <<= 1U) {
        const float y = __shfl_up(v, static_cast<int>(d), static_cast<int>(kWaveLanes));
        if (lane >= d) v += y;
    }
    return v;
}

}  // namespace detail

// Stage 0: Register-resident causal depthwise Conv1d + optional bias + SiLU over `seq_len` rows.
// Operates directly on interleaved `in_proj + d_inner` (stride 10304 / 5152) with zero split copy.
// Supports 2D Halo-3 tiling over `(channel_block, seq_chunk)` when `gridDim.y > 1` AND output is
// out-of-place (`xbc_out != nullptr && xbc_out != in_proj_xbc`), turning 24/12 CTAs into 192/96 CTAs
// on gfx1151 while keeping a race-free 1D fallback for `gridDim.y == 1` or in-place calls.
[[maybe_unused]] static __global__ __launch_bounds__(kConvBlockThreads) void mamba2_conv1d_sequence_kernel(
    Mamba2Shape shape,
    std::uint32_t seq_len,
    float* in_proj_xbc,
    std::uint32_t in_proj_row_stride,
    float* xbc_out,
    std::uint32_t xbc_out_row_stride,
    const float* conv_state_in,
    float* conv_state_out,
    const float* conv_weight,
    const float* conv_bias,
    float* conv_tape_out) {
    const std::uint32_t ch = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint32_t C = shape.conv_channels();
    if (ch >= C) return;

    const bool out_of_place = (xbc_out != nullptr && xbc_out != in_proj_xbc);
    const std::uint32_t seq_tiles = static_cast<std::uint32_t>(gridDim.y);
    const std::uint32_t tile_y = static_cast<std::uint32_t>(blockIdx.y);
    const bool use_2d = (seq_tiles > 1U) && out_of_place && (shape.conv_kernel == kDefaultConvKernel);
    if (!use_2d && tile_y != 0U) return;

    const std::uint64_t in_stride = ::strix::core::causal_conv::effective_row_stride(C, in_proj_row_stride);
    const std::uint64_t out_stride =
        (xbc_out != nullptr) ? ::strix::core::causal_conv::effective_row_stride(C, xbc_out_row_stride) : in_stride;
    float* dst_base = (xbc_out != nullptr) ? xbc_out : in_proj_xbc;
    float* state_dst = (conv_state_out != nullptr) ? conv_state_out : const_cast<float*>(conv_state_in);
    const float* bias_ptr = shape.conv_bias ? conv_bias : nullptr;

    if (shape.conv_kernel == kDefaultConvKernel) {
        const std::uint64_t base = static_cast<std::uint64_t>(ch) * kDefaultConvKernel;
        const std::uint32_t tile_len = use_2d ? ((seq_len + seq_tiles - 1U) / seq_tiles) : seq_len;
        const std::uint32_t t_start = use_2d ? (tile_y * tile_len) : 0U;
        if (t_start >= seq_len) return;
        const std::uint32_t t_end = use_2d
                                        ? ((t_start + tile_len < seq_len) ? (t_start + tile_len) : seq_len)
                                        : seq_len;

        float ring[kDefaultConvKernel];
        float w[kDefaultConvKernel];
        ring[0] = 0.0f;
#pragma unroll
        for (std::uint32_t k = 0U; k < kDefaultConvKernel; ++k) {
            w[k] = conv_weight[base + k];
        }
        if (t_start == 0U) {
#pragma unroll
            for (std::uint32_t k = 0U; k < kDefaultConvKernel; ++k) {
                ring[k] = conv_state_in[base + k];
            }
        } else {
            // Exact Halo-3 initialization: ring[1..3] hold the 3 raw inputs immediately preceding t_start.
#pragma unroll
            for (std::uint32_t k = 1U; k < kDefaultConvKernel; ++k) {
                const std::int64_t src_t = static_cast<std::int64_t>(t_start) -
                                           static_cast<std::int64_t>(kDefaultConvKernel) +
                                           static_cast<std::int64_t>(k);
                if (src_t >= 0) {
                    ring[k] = in_proj_xbc[static_cast<std::uint64_t>(src_t) * in_stride + ch];
                } else {
                    const std::int64_t state_idx = static_cast<std::int64_t>(kDefaultConvKernel) + src_t;
                    ring[k] = conv_state_in[base + static_cast<std::uint64_t>(state_idx)];
                }
            }
        }
        const float ch_bias = (bias_ptr != nullptr) ? bias_ptr[ch] : 0.0f;

        for (std::uint32_t t0 = t_start; t0 < t_end; t0 += kChunkConvAhead) {
            float in_buf[kChunkConvAhead];
#pragma unroll
            for (std::uint32_t j = 0U; j < kChunkConvAhead; ++j) {
                if (t0 + j < t_end) {
                    in_buf[j] = in_proj_xbc[static_cast<std::uint64_t>(t0 + j) * in_stride + ch];
                }
            }
#pragma unroll
            for (std::uint32_t j = 0U; j < kChunkConvAhead; ++j) {
                const std::uint32_t t = t0 + j;
                if (t >= t_end) break;
                const float raw = in_buf[j];
                if (conv_tape_out != nullptr) {
                    conv_tape_out[static_cast<std::uint64_t>(t) * C + ch] = raw;
                }
                ring[0] = ring[1];
                ring[1] = ring[2];
                ring[2] = ring[3];
                ring[3] = raw;
                const float sum = ring[0] * w[0] + ring[1] * w[1] + ring[2] * w[2] + ring[3] * w[3];
                dst_base[static_cast<std::uint64_t>(t) * out_stride + ch] =
                    (bias_ptr != nullptr)
                        ? ::strix::core::causal_conv::SiluBiasRound<F32ConvCodec>::apply(sum, ch_bias)
                        : ::strix::core::causal_conv::SiluRound<F32ConvCodec>::apply(sum);
            }
        }
        if (t_end == seq_len) {
#pragma unroll
            for (std::uint32_t k = 0U; k < kDefaultConvKernel; ++k) {
                state_dst[base + k] = ring[k];
            }
        }
        return;
    }

    // General K >= 1 fallback.
    if (state_dst != conv_state_in) {
        const std::uint64_t base = static_cast<std::uint64_t>(ch) * shape.conv_kernel;
        for (std::uint32_t k = 0U; k < shape.conv_kernel; ++k) {
            state_dst[base + k] = conv_state_in[base + k];
        }
    }
    for (std::uint32_t t = 0U; t < seq_len; ++t) {
        const float raw = in_proj_xbc[static_cast<std::uint64_t>(t) * in_stride + ch];
        if (conv_tape_out != nullptr) {
            conv_tape_out[static_cast<std::uint64_t>(t) * C + ch] = raw;
        }
        conv1d_channel_step(raw, state_dst, state_dst, conv_weight, bias_ptr, ch, shape.conv_kernel,
                            dst_base + static_cast<std::uint64_t>(t) * out_stride + ch);
    }
}

// Stage 1: Discretize dt (or read precomputed dt when dt_bias == nullptr), compute a, inclusive a_cumsum,
// and exact backward suffix decay_to_end[s] = exp(sum_{j=s+1..Q-1} a[j]).
// Grid: (local_heads, num_chunks), Block: 128 (4 Wave32s). Supports arbitrary Q >= 1.
[[maybe_unused]] static __global__ __launch_bounds__(kChunkCumsumThreads) void mamba2_chunk_cumsum_kernel(
    Mamba2Shape shape,
    std::uint32_t seq_len,
    const float* dt_in,
    std::uint32_t dt_row_stride,
    const float* dt_bias,
    const float* a_log,
    float* dt_chunk_out,
    float* a_chunk_out,
    float* a_cumsum_out,
    float* decay_to_end_out) {
    const std::uint32_t h = static_cast<std::uint32_t>(blockIdx.x);
    const std::uint32_t ch = static_cast<std::uint32_t>(blockIdx.y);
    const std::uint32_t H = shape.local_heads;
    const std::uint32_t Q = shape.chunk_size;
    if (h >= H) return;

    const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
    const std::uint32_t wave_id = tid / kWaveLanes;
    const std::uint32_t lane = tid & (kWaveLanes - 1U);
    constexpr std::uint32_t kWaves = kChunkCumsumThreads / kWaveLanes;  // 4

    const std::uint64_t dt_stride = ::strix::core::causal_conv::effective_row_stride(H, dt_row_stride);
    const std::uint64_t ch_h_base = (static_cast<std::uint64_t>(ch) * H + h) * Q;
    const std::uint32_t t0 = ch * Q;
    const float a_neg = a_from_log(a_log[h]);
    const float bias_h = (dt_bias != nullptr) ? dt_bias[h] : 0.0f;

    __shared__ float s_wave_tot[kWaves];
    __shared__ float s_rev[kChunkCumsumThreads];
    __shared__ float s_carry;

    // Pass 1 (forward): compute dt_chunk, a_chunk, and inclusive prefix sum a_cumsum across tiles of 128.
    if (tid == 0U) s_carry = 0.0f;
    __syncthreads();

    for (std::uint32_t l0 = 0U; l0 < Q; l0 += kChunkCumsumThreads) {
        const std::uint32_t tile_n = (Q - l0 < kChunkCumsumThreads) ? (Q - l0) : kChunkCumsumThreads;
        float a_val = 0.0f;
        if (tid < tile_n) {
            const std::uint32_t l = l0 + tid;
            const std::uint32_t t = t0 + l;
            float dt_val = 0.0f;
            if (t < seq_len) {
                const float raw = dt_in[static_cast<std::uint64_t>(t) * dt_stride + h];
                dt_val = (dt_bias != nullptr) ? discretize_dt(raw, bias_h, shape.dt_min, shape.dt_max) : raw;
            }
            a_val = dt_val * a_neg;
            dt_chunk_out[ch_h_base + l] = dt_val;
            a_chunk_out[ch_h_base + l] = a_val;
        }

        const float w_scan = detail::wave32_inclusive_scan(a_val, lane);
        if (lane == kWaveLanes - 1U) s_wave_tot[wave_id] = w_scan;
        __syncthreads();

        float w_off = s_carry;
        for (std::uint32_t w = 0U; w < wave_id; ++w) w_off += s_wave_tot[w];
        const float cs = w_off + w_scan;
        if (tid < tile_n) {
            a_cumsum_out[ch_h_base + l0 + tid] = cs;
        }
        __syncthreads();
        if (tid == tile_n - 1U) {
            s_carry = cs;
        }
        __syncthreads();
    }

    // Pass 2 (backward): exact suffix sum sum_{j=s+1..Q-1} a_chunk[j] -> decay_to_end[s] = expf(suffix).
    // Zero catastrophic cancellation even for very negative cumulative decays.
    if (tid == 0U) s_carry = 0.0f;
    __syncthreads();

    const std::uint32_t num_tiles = (Q + kChunkCumsumThreads - 1U) / kChunkCumsumThreads;
    for (std::uint32_t rev_tile = 0U; rev_tile < num_tiles; ++rev_tile) {
        const std::uint32_t tile_idx = (num_tiles - 1U) - rev_tile;
        const std::uint32_t l0 = tile_idx * kChunkCumsumThreads;
        const std::uint32_t tile_n = (Q - l0 < kChunkCumsumThreads) ? (Q - l0) : kChunkCumsumThreads;

        // Load reversed tile into s_rev: tid=0 holds a_chunk[l0 + tile_n - 1], ..., tid=tile_n-1 holds a_chunk[l0].
        float val_rev = 0.0f;
        if (tid < tile_n) {
            val_rev = a_chunk_out[ch_h_base + l0 + (tile_n - 1U - tid)];
        }
        const float w_scan = detail::wave32_inclusive_scan(val_rev, lane);
        if (lane == kWaveLanes - 1U) s_wave_tot[wave_id] = w_scan;
        __syncthreads();

        float w_off = s_carry;
        for (std::uint32_t w = 0U; w < wave_id; ++w) w_off += s_wave_tot[w];
        const float inc_rev = w_off + w_scan;
        s_rev[tid] = inc_rev;
        __syncthreads();

        if (tid < tile_n) {
            // For local position s_loc = tid:
            //   s_loc == tile_n - 1 => suffix is s_carry (sum of later tiles; 0 on last tile)
            //   s_loc < tile_n - 1  => suffix is s_rev[(tile_n - 2) - s_loc]
            const float suffix = (tid + 1U == tile_n) ? s_carry : s_rev[(tile_n - 2U) - tid];
            decay_to_end_out[ch_h_base + l0 + tid] = expf(suffix);
        }
        __syncthreads();
        if (tid == tile_n - 1U) {
            s_carry = inc_rev;
        }
        __syncthreads();
    }
}

// Stage 2: Parallel intra-chunk state contributions chunk_states[ch, h, p, n].
// Grid: (local_heads * ceil(P/16), num_chunks), Block: 128 (4 Wave32s, float4 coalesced along N).
[[maybe_unused]] static __global__ __launch_bounds__(kStepBlockThreads) void mamba2_chunk_state_kernel(
    Mamba2Shape shape,
    std::uint32_t seq_len,
    const float* x_seq,
    std::uint32_t x_row_stride,
    const float* b_seq,
    std::uint32_t b_row_stride,
    const float* dt_chunk,
    const float* decay_to_end,
    float* chunk_states_out) {
    const std::uint32_t H = shape.local_heads;
    const std::uint32_t P = shape.head_dim;
    const std::uint32_t N = shape.state_size;
    const std::uint32_t Q = shape.chunk_size;
    const std::uint32_t hpg = shape.heads_per_group();
    const std::uint32_t p_tiles = (P + kStepPTile - 1U) / kStepPTile;

    const std::uint32_t wg = static_cast<std::uint32_t>(blockIdx.x);
    const std::uint32_t ch = static_cast<std::uint32_t>(blockIdx.y);
    const std::uint32_t h = wg / p_tiles;
    const std::uint32_t p_tile = wg % p_tiles;
    if (h >= H) return;

    const std::uint32_t g = h / hpg;
    const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
    const std::uint32_t wave_id = tid / kWaveLanes;
    const std::uint32_t lane = tid & (kWaveLanes - 1U);

    const std::uint64_t xs = ::strix::core::causal_conv::effective_row_stride(shape.d_inner(), x_row_stride);
    const std::uint64_t bs = ::strix::core::causal_conv::effective_row_stride(shape.gn(), b_row_stride);
    const std::uint64_t ch_h_q = (static_cast<std::uint64_t>(ch) * H + h) * Q;
    const std::uint32_t t0 = ch * Q;
    const std::uint32_t valid_len = (t0 < seq_len) ? ((seq_len - t0 < Q) ? (seq_len - t0) : Q) : 0U;

    const std::uint32_t p_base = p_tile * kStepPTile;
    constexpr std::uint32_t kPPerWave = kStepPTile / kStepWavesPerBlock;  // 4
    const std::uint64_t cs_head_base = (static_cast<std::uint64_t>(ch) * H + h) * P * N;

    __shared__ float s_weight[kChunkCumsumThreads];

    for (std::uint32_t n0 = 0U; n0 < N; n0 += kWaveStateSpan) {
        const std::uint32_t n_off = n0 + lane * kLaneStateFloats;
        Lane4 acc[kPPerWave];
#pragma unroll
        for (std::uint32_t k = 0U; k < kPPerWave; ++k) acc[k] = Lane4{0.0f, 0.0f, 0.0f, 0.0f};

        for (std::uint32_t s_base = 0U; s_base < valid_len; s_base += kChunkCumsumThreads) {
            const std::uint32_t s_tile =
                (valid_len - s_base < kChunkCumsumThreads) ? (valid_len - s_base) : kChunkCumsumThreads;
            if (tid < s_tile) {
                const std::uint32_t s = s_base + tid;
                s_weight[tid] = decay_to_end[ch_h_q + s] * dt_chunk[ch_h_q + s];
            }
            __syncthreads();

            for (std::uint32_t si = 0U; si < s_tile; ++si) {
                const std::uint32_t ts = t0 + s_base + si;
                const float w_s = s_weight[si];
                const float* b_row = b_seq + static_cast<std::uint64_t>(ts) * bs + static_cast<std::uint64_t>(g) * N;
                const Lane4 b4 = load_lane4(b_row, n_off, N);
                const float* x_row = x_seq + static_cast<std::uint64_t>(ts) * xs + static_cast<std::uint64_t>(h) * P;

#pragma unroll
                for (std::uint32_t k = 0U; k < kPPerWave; ++k) {
                    const std::uint32_t p = p_base + wave_id + k * kStepWavesPerBlock;
                    if (p < P) {
                        const float scale = w_s * x_row[p];
                        acc[k].x += scale * b4.x;
                        acc[k].y += scale * b4.y;
                        acc[k].z += scale * b4.z;
                        acc[k].w += scale * b4.w;
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (std::uint32_t k = 0U; k < kPPerWave; ++k) {
            const std::uint32_t p = p_base + wave_id + k * kStepWavesPerBlock;
            if (p < P) {
                store_lane4(chunk_states_out + cs_head_base + static_cast<std::uint64_t>(p) * N, n_off, N, acc[k]);
            }
        }
    }
}

// Stage 3: In-place inter-chunk recurrence scan over chunks ch = 0..num_chunks-1.
// Reads chunk_states[ch] (local contribution), overwrites chunk_states[ch] with entering state S_in[ch],
// and writes final state S_final to ssm_state_out. Supports arbitrary non-zero initial state ssm_state_in.
// Grid: (local_heads * ceil(P/16), 1), Block: 128 (4 Wave32s, float4 coalesced along N).
[[maybe_unused]] static __global__ __launch_bounds__(kStepBlockThreads) void mamba2_chunk_scan_state_kernel(
    Mamba2Shape shape,
    std::uint32_t num_chunks,
    const float* a_cumsum,
    const float* ssm_state_in,
    float* ssm_state_out,
    float* chunk_states_inout) {
    const std::uint32_t H = shape.local_heads;
    const std::uint32_t P = shape.head_dim;
    const std::uint32_t N = shape.state_size;
    const std::uint32_t Q = shape.chunk_size;
    const std::uint32_t p_tiles = (P + kStepPTile - 1U) / kStepPTile;

    const std::uint32_t wg = static_cast<std::uint32_t>(blockIdx.x);
    const std::uint32_t h = wg / p_tiles;
    const std::uint32_t p_tile = wg % p_tiles;
    if (h >= H) return;

    const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
    const std::uint32_t wave_id = tid / kWaveLanes;
    const std::uint32_t lane = tid & (kWaveLanes - 1U);
    const std::uint32_t p_base = p_tile * kStepPTile;
    constexpr std::uint32_t kPPerWave = kStepPTile / kStepWavesPerBlock;  // 4
    const std::uint64_t state_stride = shape.ssm_state_elements();

    for (std::uint32_t n0 = 0U; n0 < N; n0 += kWaveStateSpan) {
        const std::uint32_t n_off = n0 + lane * kLaneStateFloats;
        for (std::uint32_t k = 0U; k < kPPerWave; ++k) {
            const std::uint32_t p = p_base + wave_id + k * kStepWavesPerBlock;
            if (p >= P) continue;
            const std::uint64_t hp_off = (static_cast<std::uint64_t>(h) * P + p) * N;
            Lane4 s = load_lane4(ssm_state_in + hp_off, n_off, N);

            for (std::uint32_t ch = 0U; ch < num_chunks; ++ch) {
                float* cs_ptr = chunk_states_inout + static_cast<std::uint64_t>(ch) * state_stride + hp_off;
                const Lane4 cs = load_lane4(cs_ptr, n_off, N);
                store_lane4(cs_ptr, n_off, N, s);  // now holds entering state S_in[ch]
                const float chunk_decay = expf(a_cumsum[(static_cast<std::uint64_t>(ch) * H + h) * Q + (Q - 1U)]);
                s.x = chunk_decay * s.x + cs.x;
                s.y = chunk_decay * s.y + cs.y;
                s.z = chunk_decay * s.z + cs.z;
                s.w = chunk_decay * s.w + cs.w;
            }
            store_lane4(ssm_state_out + hp_off, n_off, N, s);
        }
    }
}

// Stage 4: LDS-tiled chunk output Y[t, h, p] = Y_diag + Y_off + D[h] * x[t, h, p].
// Grid: (local_heads * ceil(Q/16), num_chunks, ceil(P/64)), Block: 128 (4 Wave32s), ~26 KiB LDS.
[[maybe_unused]] static __global__ __launch_bounds__(kStepBlockThreads) void mamba2_chunk_output_kernel(
    Mamba2Shape shape,
    std::uint32_t seq_len,
    const float* x_seq,
    std::uint32_t x_row_stride,
    const float* b_seq,
    std::uint32_t b_row_stride,
    const float* c_seq,
    std::uint32_t c_row_stride,
    const float* d_skip,
    const float* dt_chunk,
    const float* a_chunk,
    const float* a_cumsum,
    const float* prev_states,
    float* y_seq_out,
    std::uint32_t y_row_stride) {
    const std::uint32_t H = shape.local_heads;
    const std::uint32_t P = shape.head_dim;
    const std::uint32_t N = shape.state_size;
    const std::uint32_t Q = shape.chunk_size;
    const std::uint32_t hpg = shape.heads_per_group();
    const std::uint32_t l_tiles = (Q + kChunkOutTileL - 1U) / kChunkOutTileL;

    const std::uint32_t wg = static_cast<std::uint32_t>(blockIdx.x);
    const std::uint32_t ch = static_cast<std::uint32_t>(blockIdx.y);
    const std::uint32_t p_tile_64 = static_cast<std::uint32_t>(blockIdx.z);
    const std::uint32_t h = wg / l_tiles;
    const std::uint32_t l_tile = wg % l_tiles;
    if (h >= H) return;

    const std::uint32_t t0 = ch * Q;
    const std::uint32_t l0 = l_tile * kChunkOutTileL;
    const std::uint32_t p0 = p_tile_64 * kChunkOutTileP;
    if (t0 + l0 >= seq_len || p0 >= P) return;

    const std::uint32_t rem_q = Q - l0;
    const std::uint32_t rem_seq = seq_len - (t0 + l0);
    std::uint32_t valid_l = (rem_q < rem_seq) ? rem_q : rem_seq;
    if (valid_l > kChunkOutTileL) valid_l = kChunkOutTileL;
    const std::uint32_t valid_p = (P - p0 < kChunkOutTileP) ? (P - p0) : kChunkOutTileP;

    const std::uint32_t g = h / hpg;
    const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
    const std::uint32_t wave_id = tid / kWaveLanes;
    const std::uint32_t lane = tid & (kWaveLanes - 1U);

    const std::uint64_t xs = ::strix::core::causal_conv::effective_row_stride(shape.d_inner(), x_row_stride);
    const std::uint64_t bs = ::strix::core::causal_conv::effective_row_stride(shape.gn(), b_row_stride);
    const std::uint64_t cs = ::strix::core::causal_conv::effective_row_stride(shape.gn(), c_row_stride);
    const std::uint64_t ys = ::strix::core::causal_conv::effective_row_stride(shape.d_inner(), y_row_stride);

    const std::uint64_t ch_h_q = (static_cast<std::uint64_t>(ch) * H + h) * Q;
    const float* a_ch_ptr = a_chunk + ch_h_q;
    const float* a_cs_ptr = a_cumsum + ch_h_q;
    const float* dt_ch_ptr = dt_chunk + ch_h_q;
    const float* S_in_head =
        prev_states + static_cast<std::uint64_t>(ch) * shape.ssm_state_elements() + static_cast<std::uint64_t>(h) * P * N;
    const float D_h = d_skip[h];

    __shared__ float s_C[kChunkOutTileL][kWaveStateSpan];     // 8 KiB
    __shared__ float s_B[kChunkOutTileL][kWaveStateSpan];     // 8 KiB
    __shared__ float s_xhat[kChunkOutTileL][kChunkOutTileP];  // 4 KiB
    __shared__ float s_y[kChunkOutTileL][kChunkOutTileP];     // 4 KiB
    __shared__ float s_M[kChunkOutTileL][kChunkOutTileL];     // 1 KiB
    __shared__ float s_a[kChunkOutMaxLdsA];                   // 1 KiB

    // Cache a_chunk in LDS when Q <= 256.
    const bool a_in_lds = (Q <= kChunkOutMaxLdsA);
    if (a_in_lds) {
        for (std::uint32_t i = tid; i < Q; i += kStepBlockThreads) s_a[i] = a_ch_ptr[i];
    }

    // Zero output tile s_y[16][64].
    for (std::uint32_t idx = tid; idx < kChunkOutTileL * kChunkOutTileP; idx += kStepBlockThreads) {
        s_y[idx / kChunkOutTileP][idx % kChunkOutTileP] = 0.0f;
    }
    __syncthreads();

    // ---- Part A: Off-diagonal state contribution Y_off = exp(a_cumsum[l]) * <C_l, S_in[ch, h, p, :]> + D[h] * x ----
    for (std::uint32_t n0 = 0U; n0 < N; n0 += kWaveStateSpan) {
        // Cooperatively load s_C[0..valid_l-1][0..127]
        for (std::uint32_t idx = tid; idx < kChunkOutTileL * kWaveStateSpan; idx += kStepBlockThreads) {
            const std::uint32_t li = idx / kWaveStateSpan;
            const std::uint32_t ni = idx % kWaveStateSpan;
            float cv = 0.0f;
            if (li < valid_l && (n0 + ni) < N) {
                const std::uint32_t tl = t0 + l0 + li;
                cv = c_seq[static_cast<std::uint64_t>(tl) * cs + static_cast<std::uint64_t>(g) * N + n0 + ni];
            }
            s_C[li][ni] = cv;
        }
        __syncthreads();

        const std::uint32_t n_off = n0 + lane * kLaneStateFloats;
        for (std::uint32_t pl = wave_id; pl < valid_p; pl += kStepWavesPerBlock) {
            const std::uint32_t p = p0 + pl;
            const Lane4 s4 = load_lane4(S_in_head + static_cast<std::uint64_t>(p) * N, n_off, N);
            for (std::uint32_t li = 0U; li < valid_l; ++li) {
                const std::uint32_t c_base = lane * kLaneStateFloats;
                const Lane4 c4{s_C[li][c_base], s_C[li][c_base + 1U], s_C[li][c_base + 2U], s_C[li][c_base + 3U]};
                const float dot = detail::wave32_sum(dot_lane4(s4, c4));
                if (lane == 0U) s_y[li][pl] += dot;
            }
        }
        __syncthreads();
    }

    // Apply exp(a_cumsum[l]) and add skip connection D[h] * x[tl, h, p].
    for (std::uint32_t idx = tid; idx < kChunkOutTileL * kChunkOutTileP; idx += kStepBlockThreads) {
        const std::uint32_t li = idx / kChunkOutTileP;
        const std::uint32_t pl = idx % kChunkOutTileP;
        if (li < valid_l && pl < valid_p) {
            const std::uint32_t tl = t0 + l0 + li;
            const float decay = expf(a_cs_ptr[l0 + li]);
            const float x_val = x_seq[static_cast<std::uint64_t>(tl) * xs + static_cast<std::uint64_t>(h) * P + p0 + pl];
            s_y[li][pl] = s_y[li][pl] * decay + D_h * x_val;
        }
    }
    __syncthreads();

    // ---- Part B: Intra-chunk causal lower-triangular Y_diag = sum_{s<=l} L[l, s] * <C_l, B_s> * (dt_s * x_s) ----
    const bool c_resident = (N <= kWaveStateSpan);  // Cascade-3 N=128: s_C stays in LDS!
    for (std::uint32_t s0 = 0U; s0 <= l0; s0 += kChunkOutTileL) {
        const std::uint32_t rem_sq = Q - s0;
        const std::uint32_t rem_sseq = (t0 + s0 < seq_len) ? (seq_len - (t0 + s0)) : 0U;
        std::uint32_t valid_s = (rem_sq < rem_sseq) ? rem_sq : rem_sseq;
        if (valid_s > kChunkOutTileL) valid_s = kChunkOutTileL;
        if (valid_s == 0U) break;

        // Load x_hat[si][pl] = dt[s0 + si] * x[t0 + s0 + si, h, p0 + pl].
        for (std::uint32_t idx = tid; idx < kChunkOutTileL * kChunkOutTileP; idx += kStepBlockThreads) {
            const std::uint32_t si = idx / kChunkOutTileP;
            const std::uint32_t pl = idx % kChunkOutTileP;
            float xv = 0.0f;
            if (si < valid_s && pl < valid_p) {
                const std::uint32_t ts = t0 + s0 + si;
                xv = dt_ch_ptr[s0 + si] *
                     x_seq[static_cast<std::uint64_t>(ts) * xs + static_cast<std::uint64_t>(h) * P + p0 + pl];
            }
            s_xhat[si][pl] = xv;
        }
        // Zero s_M[16][16].
        for (std::uint32_t idx = tid; idx < kChunkOutTileL * kChunkOutTileL; idx += kStepBlockThreads) {
            s_M[idx / kChunkOutTileL][idx % kChunkOutTileL] = 0.0f;
        }
        __syncthreads();

        // Accumulate <C[l0+li], B[s0+si]> across N strips into s_M[li][si].
        for (std::uint32_t n0 = 0U; n0 < N; n0 += kWaveStateSpan) {
            if (!c_resident) {
                for (std::uint32_t idx = tid; idx < kChunkOutTileL * kWaveStateSpan; idx += kStepBlockThreads) {
                    const std::uint32_t li = idx / kWaveStateSpan;
                    const std::uint32_t ni = idx % kWaveStateSpan;
                    float cv = 0.0f;
                    if (li < valid_l && (n0 + ni) < N) {
                        const std::uint32_t tl = t0 + l0 + li;
                        cv = c_seq[static_cast<std::uint64_t>(tl) * cs + static_cast<std::uint64_t>(g) * N + n0 + ni];
                    }
                    s_C[li][ni] = cv;
                }
            }
            for (std::uint32_t idx = tid; idx < kChunkOutTileL * kWaveStateSpan; idx += kStepBlockThreads) {
                const std::uint32_t si = idx / kWaveStateSpan;
                const std::uint32_t ni = idx % kWaveStateSpan;
                float bv = 0.0f;
                if (si < valid_s && (n0 + ni) < N) {
                    const std::uint32_t ts = t0 + s0 + si;
                    bv = b_seq[static_cast<std::uint64_t>(ts) * bs + static_cast<std::uint64_t>(g) * N + n0 + ni];
                }
                s_B[si][ni] = bv;
            }
            __syncthreads();

            const std::uint32_t base_n = lane * kLaneStateFloats;
            for (std::uint32_t pair = wave_id; pair < kChunkOutTileL * kChunkOutTileL; pair += kStepWavesPerBlock) {
                const std::uint32_t li = pair / kChunkOutTileL;
                const std::uint32_t si = pair % kChunkOutTileL;
                if (li < valid_l && si < valid_s && (s0 + si) <= (l0 + li)) {
                    const Lane4 c4{s_C[li][base_n], s_C[li][base_n + 1U], s_C[li][base_n + 2U], s_C[li][base_n + 3U]};
                    const Lane4 b4{s_B[si][base_n], s_B[si][base_n + 1U], s_B[si][base_n + 2U], s_B[si][base_n + 3U]};
                    const float cb = detail::wave32_sum(dot_lane4(c4, b4));
                    if (lane == 0U) s_M[li][si] += cb;
                }
            }
            __syncthreads();
        }

        // Multiply s_M[li][si] by exact causal decay L[l0+li, s0+si] = exp(sum_{j=s+1..l} a_chunk[j]).
        for (std::uint32_t idx = tid; idx < kChunkOutTileL * kChunkOutTileL; idx += kStepBlockThreads) {
            const std::uint32_t li = idx / kChunkOutTileL;
            const std::uint32_t si = idx % kChunkOutTileL;
            if (li < valid_l && si < valid_s && (s0 + si) <= (l0 + li)) {
                const std::uint32_t l_pos = l0 + li;
                const std::uint32_t s_pos = s0 + si;
                float seg = 0.0f;
                if (a_in_lds) {
                    for (std::uint32_t j = l_pos; j > s_pos; --j) seg += s_a[j];
                } else {
                    for (std::uint32_t j = l_pos; j > s_pos; --j) seg += a_ch_ptr[j];
                }
                s_M[li][si] *= expf(seg);
            } else {
                s_M[li][si] = 0.0f;
            }
        }
        __syncthreads();

        // Accumulate s_y[li][pl] += sum_{si=0..valid_s-1} s_M[li][si] * s_xhat[si][pl].
        for (std::uint32_t idx = tid; idx < kChunkOutTileL * kChunkOutTileP; idx += kStepBlockThreads) {
            const std::uint32_t li = idx / kChunkOutTileP;
            const std::uint32_t pl = idx % kChunkOutTileP;
            if (li < valid_l && pl < valid_p) {
                float acc = 0.0f;
                for (std::uint32_t si = 0U; si < valid_s; ++si) {
                    acc += s_M[li][si] * s_xhat[si][pl];
                }
                s_y[li][pl] += acc;
            }
        }
        __syncthreads();
    }

    // Write final chunk output y_seq_out[t0 + l0 + li, h, p0 + pl].
    for (std::uint32_t idx = tid; idx < kChunkOutTileL * kChunkOutTileP; idx += kStepBlockThreads) {
        const std::uint32_t li = idx / kChunkOutTileP;
        const std::uint32_t pl = idx % kChunkOutTileP;
        if (li < valid_l && pl < valid_p) {
            const std::uint32_t tl = t0 + l0 + li;
            y_seq_out[static_cast<std::uint64_t>(tl) * ys + static_cast<std::uint64_t>(h) * P + p0 + pl] = s_y[li][pl];
        }
    }
}

// ---- Stream Enqueue Helpers ----

// Enqueues Stages 1-4 of chunked SSD prefill (matching reference_cpu::mamba2_ssd_chunked).
// When `dt_bias == nullptr`, treats `dt_in` as pre-discretized `dt` [seq_len, local_heads];
// otherwise computes `clamp(softplus(dt_in + dt_bias), dt_min, dt_max)`.
inline hipError_t enqueue_ssd_chunked(
    const Mamba2Shape& shape,
    std::uint32_t seq_len,
    const float* x_seq,
    std::uint32_t x_row_stride,
    const float* b_seq,
    std::uint32_t b_row_stride,
    const float* c_seq,
    std::uint32_t c_row_stride,
    const float* dt_in,
    std::uint32_t dt_row_stride,
    const float* dt_bias,
    const float* a_log,
    const float* d_skip,
    const float* ssm_state_in,
    float* ssm_state_out,
    float* y_seq_out,
    std::uint32_t y_row_stride,
    float* workspace,
    hipStream_t stream) {
    if (!shape.valid()) return hipErrorInvalidValue;
    if (seq_len == 0U) return hipSuccess;

    const Mamba2ChunkWorkspaceLayout layout = make_chunk_workspace_layout(shape, seq_len, false);
    const Mamba2ChunkWorkspaceView ws = Mamba2ChunkWorkspaceView::bind(workspace, layout);
    const ChunkLaunchPlan plan = make_chunk_launch_plan(shape, seq_len);
    float* state_dst = (ssm_state_out != nullptr) ? ssm_state_out : const_cast<float*>(ssm_state_in);

    // Stage 1: dt discretization + a_chunk + inclusive a_cumsum + exact backward decay_to_end.
    hipLaunchKernelGGL(mamba2_chunk_cumsum_kernel, dim3(shape.local_heads, plan.num_chunks, 1U),
                       dim3(kChunkCumsumThreads, 1U, 1U), 0, stream, shape, seq_len, dt_in, dt_row_stride, dt_bias,
                       a_log, ws.dt_chunk, ws.a_chunk, ws.a_cumsum, ws.decay_to_end);
    if (const hipError_t err = hipGetLastError(); err != hipSuccess) return err;

    // Stage 2: Parallel intra-chunk state contributions chunk_states[ch, h, p, n].
    hipLaunchKernelGGL(mamba2_chunk_state_kernel, dim3(plan.state_grid_x, plan.num_chunks, 1U),
                       dim3(kStepBlockThreads, 1U, 1U), 0, stream, shape, seq_len, x_seq, x_row_stride, b_seq,
                       b_row_stride, ws.dt_chunk, ws.decay_to_end, ws.chunk_states);
    if (const hipError_t err = hipGetLastError(); err != hipSuccess) return err;

    // Stage 3: In-place inter-chunk state recurrence scan -> prev_states in ws.chunk_states & final in state_dst.
    hipLaunchKernelGGL(mamba2_chunk_scan_state_kernel, dim3(plan.state_grid_x, 1U, 1U), dim3(kStepBlockThreads, 1U, 1U),
                       0, stream, shape, plan.num_chunks, ws.a_cumsum, ssm_state_in, state_dst, ws.chunk_states);
    if (const hipError_t err = hipGetLastError(); err != hipSuccess) return err;

    // Stage 4: LDS-tiled chunk outputs Y = Y_diag + Y_off + D*x.
    hipLaunchKernelGGL(mamba2_chunk_output_kernel, dim3(plan.out_grid_x, plan.num_chunks, plan.p_tiles_64),
                       dim3(kStepBlockThreads, 1U, 1U), 0, stream, shape, seq_len, x_seq, x_row_stride, b_seq,
                       b_row_stride, c_seq, c_row_stride, d_skip, ws.dt_chunk, ws.a_chunk, ws.a_cumsum,
                       ws.chunk_states, y_seq_out, y_row_stride);
    return hipGetLastError();
}

// Full chunked prefill pipeline: Conv1d sequence (on interleaved in_proj) -> Chunked SSD -> MambaRMSNormGated.
// Operates directly on `in_proj_seq` (`[seq_len, in_proj_row_stride]`, stride 10304 / 5152) with zero split copy.
inline hipError_t enqueue_chunk_prefill(
    const Mamba2Shape& shape,
    const Mamba2LayerWeightsView& weights,
    std::uint32_t seq_len,
    float* in_proj_seq,
    std::uint32_t in_proj_row_stride,
    const float* conv_state_in,
    float* conv_state_out,
    const float* ssm_state_in,
    float* ssm_state_out,
    float* out_seq,
    std::uint32_t out_row_stride,
    float* workspace,
    hipStream_t stream,
    float* xbc_out_seq = nullptr,
    std::uint32_t xbc_out_row_stride = 0U,
    float* conv_tape_out = nullptr) {
    if (!shape.valid()) return hipErrorInvalidValue;
    if (seq_len == 0U) return hipSuccess;

    const Mamba2ChunkWorkspaceLayout layout = make_chunk_workspace_layout(shape, seq_len, true);
    const Mamba2ChunkWorkspaceView ws = Mamba2ChunkWorkspaceView::bind(workspace, layout);
    const ChunkLaunchPlan plan = make_chunk_launch_plan(shape, seq_len);
    const std::uint32_t eff_in_stride = static_cast<std::uint32_t>(shape.effective_in_proj_stride(in_proj_row_stride));
    const std::uint32_t eff_xbc_stride =
        (xbc_out_seq != nullptr)
            ? static_cast<std::uint32_t>(
                  ::strix::core::causal_conv::effective_row_stride(shape.conv_channels(), xbc_out_row_stride))
            : eff_in_stride;

    // Stage 0: Register-resident Conv1d + bias + SiLU across seq_len rows (2D Halo-3 when out-of-place & >= 512).
    const bool conv_in_place = (xbc_out_seq == nullptr || xbc_out_seq == in_proj_seq + shape.xbc_offset());
    const std::uint32_t conv_grid_y = conv_seq_grid_y(seq_len, conv_in_place);
    hipLaunchKernelGGL(mamba2_conv1d_sequence_kernel, dim3(plan.conv_grid_x, conv_grid_y, 1U),
                       dim3(kConvBlockThreads, 1U, 1U), 0, stream, shape, seq_len, in_proj_seq + shape.xbc_offset(),
                       eff_in_stride, xbc_out_seq, xbc_out_row_stride, conv_state_in, conv_state_out,
                       weights.conv_weight, weights.conv_bias, conv_tape_out);
    if (const hipError_t err = hipGetLastError(); err != hipSuccess) return err;

    // Stages 1-4: Chunked SSD scan reading x, B, C directly from xbc_src and dt_raw from in_proj_seq.
    const float* xbc_src = (xbc_out_seq != nullptr) ? xbc_out_seq : (in_proj_seq + shape.xbc_offset());
    const float* x_src = xbc_src;
    const float* b_src = xbc_src + shape.d_inner();
    const float* c_src = xbc_src + shape.d_inner() + shape.gn();
    const float* dt_raw_src = in_proj_seq + shape.dt_offset();

    if (const hipError_t err =
            enqueue_ssd_chunked(shape, seq_len, x_src, eff_xbc_stride, b_src, eff_xbc_stride, c_src, eff_xbc_stride,
                                dt_raw_src, eff_in_stride, weights.dt_bias, weights.a_log, weights.d, ssm_state_in,
                                ssm_state_out, ws.y_scratch, 0U, workspace, stream);
        err != hipSuccess) {
        return err;
    }

    // Stage 5: Fused MambaRMSNormGated reading z directly from in_proj_seq + 0.
    return enqueue_rms_norm_gated(shape, seq_len, ws.y_scratch, 0U, in_proj_seq + shape.z_offset(), eff_in_stride,
                                  weights.norm_weight, out_seq, out_row_stride, stream);
}

#endif  // defined(__HIPCC__)

// ============================================================================================================
// Portable Host Chunked SSD Emulation (exact same 4-stage decomposition + workspace layout + Wave32 tiling)
// ============================================================================================================
namespace host {

inline void conv1d_sequence(
    const Mamba2Shape& shape,
    std::uint32_t seq_len,
    float* in_proj_xbc,
    std::uint32_t in_proj_row_stride,
    float* xbc_out,
    std::uint32_t xbc_out_row_stride,
    const float* conv_state_in,
    float* conv_state_out,
    const float* conv_weight,
    const float* conv_bias,
    float* conv_tape_out = nullptr) noexcept {
    const std::uint32_t C = shape.conv_channels();
    const std::uint64_t in_stride = ::strix::core::causal_conv::effective_row_stride(C, in_proj_row_stride);
    const std::uint64_t out_stride =
        (xbc_out != nullptr) ? ::strix::core::causal_conv::effective_row_stride(C, xbc_out_row_stride) : in_stride;
    float* dst_base = (xbc_out != nullptr) ? xbc_out : in_proj_xbc;
    float* state_dst = (conv_state_out != nullptr) ? conv_state_out : const_cast<float*>(conv_state_in);
    const float* bias_ptr = shape.conv_bias ? conv_bias : nullptr;

    if (state_dst != conv_state_in) {
        const std::uint64_t total = shape.conv_state_elements();
        for (std::uint64_t i = 0ULL; i < total; ++i) state_dst[i] = conv_state_in[i];
    }
    for (std::uint32_t t = 0U; t < seq_len; ++t) {
        for (std::uint32_t ch = 0U; ch < C; ++ch) {
            const float raw = in_proj_xbc[static_cast<std::uint64_t>(t) * in_stride + ch];
            if (conv_tape_out != nullptr) conv_tape_out[static_cast<std::uint64_t>(t) * C + ch] = raw;
            conv1d_channel_step(raw, state_dst, state_dst, conv_weight, bias_ptr, ch, shape.conv_kernel,
                                dst_base + static_cast<std::uint64_t>(t) * out_stride + ch);
        }
    }
}

// Host emulation of Stages 1-4 (exact same workspace, in-place Stage 3 scan, Wave32 Lane4 tiling,
// and Stage 4 LDS-tiled backward decay accumulation).
inline void ssd_chunked(
    const Mamba2Shape& shape,
    std::uint32_t seq_len,
    const float* x_seq,
    std::uint32_t x_row_stride,
    const float* b_seq,
    std::uint32_t b_row_stride,
    const float* c_seq,
    std::uint32_t c_row_stride,
    const float* dt_in,
    std::uint32_t dt_row_stride,
    const float* dt_bias,
    const float* a_log,
    const float* d_skip,
    const float* ssm_state_in,
    float* ssm_state_out,
    float* y_seq_out,
    std::uint32_t y_row_stride,
    float* workspace) noexcept {
    if (!shape.valid() || seq_len == 0U) return;

    const std::uint32_t H = shape.local_heads;
    const std::uint32_t P = shape.head_dim;
    const std::uint32_t N = shape.state_size;
    const std::uint32_t Q = shape.chunk_size;
    const std::uint32_t hpg = shape.heads_per_group();
    const Mamba2ChunkWorkspaceLayout layout = make_chunk_workspace_layout(shape, seq_len, false);
    const Mamba2ChunkWorkspaceView ws = Mamba2ChunkWorkspaceView::bind(workspace, layout);
    const std::uint32_t nch = layout.num_chunks;
    float* state_dst = (ssm_state_out != nullptr) ? ssm_state_out : const_cast<float*>(ssm_state_in);

    const std::uint64_t xs = ::strix::core::causal_conv::effective_row_stride(shape.d_inner(), x_row_stride);
    const std::uint64_t bs = ::strix::core::causal_conv::effective_row_stride(shape.gn(), b_row_stride);
    const std::uint64_t cs = ::strix::core::causal_conv::effective_row_stride(shape.gn(), c_row_stride);
    const std::uint64_t dts = ::strix::core::causal_conv::effective_row_stride(H, dt_row_stride);
    const std::uint64_t ys = ::strix::core::causal_conv::effective_row_stride(shape.d_inner(), y_row_stride);

    // Stage 1: dt discretization + a_chunk + inclusive a_cumsum + exact backward suffix decay_to_end.
    for (std::uint32_t ch = 0U; ch < nch; ++ch) {
        const std::uint32_t t0 = ch * Q;
        for (std::uint32_t h = 0U; h < H; ++h) {
            const std::uint64_t base = (static_cast<std::uint64_t>(ch) * H + h) * Q;
            const float a_neg = a_from_log(a_log[h]);
            const float bias_h = (dt_bias != nullptr) ? dt_bias[h] : 0.0f;
            float running = 0.0f;
            for (std::uint32_t l = 0U; l < Q; ++l) {
                const std::uint32_t t = t0 + l;
                float dt_val = 0.0f;
                if (t < seq_len) {
                    const float raw = dt_in[static_cast<std::uint64_t>(t) * dts + h];
                    dt_val = (dt_bias != nullptr) ? discretize_dt(raw, bias_h, shape.dt_min, shape.dt_max) : raw;
                }
                const float a_val = dt_val * a_neg;
                running += a_val;
                ws.dt_chunk[base + l] = dt_val;
                ws.a_chunk[base + l] = a_val;
                ws.a_cumsum[base + l] = running;
            }
            float suffix = 0.0f;
            for (std::uint32_t rev = 0U; rev < Q; ++rev) {
                const std::uint32_t s = (Q - 1U) - rev;
                ws.decay_to_end[base + s] = std::exp(suffix);
                suffix += ws.a_chunk[base + s];
            }
        }
    }

    // Stage 2: Parallel intra-chunk state contributions chunk_states[ch, h, p, n] (Lane4 along N).
    const std::uint64_t state_stride = shape.ssm_state_elements();
    for (std::uint32_t ch = 0U; ch < nch; ++ch) {
        const std::uint32_t t0 = ch * Q;
        const std::uint32_t valid_len = (t0 < seq_len) ? std::min(Q, seq_len - t0) : 0U;
        for (std::uint32_t h = 0U; h < H; ++h) {
            const std::uint32_t g = h / hpg;
            const std::uint64_t ch_h_q = (static_cast<std::uint64_t>(ch) * H + h) * Q;
            for (std::uint32_t p = 0U; p < P; ++p) {
                const std::uint64_t hp_off = (static_cast<std::uint64_t>(h) * P + p) * N;
                float* cs_row = ws.chunk_states + static_cast<std::uint64_t>(ch) * state_stride + hp_off;
                for (std::uint32_t n0 = 0U; n0 < N; n0 += kWaveStateSpan) {
                    for (std::uint32_t lane = 0U; lane < kWaveLanes; ++lane) {
                        const std::uint32_t n_off = n0 + lane * kLaneStateFloats;
                        Lane4 acc{0.0f, 0.0f, 0.0f, 0.0f};
                        for (std::uint32_t s = 0U; s < valid_len; ++s) {
                            const std::uint32_t ts = t0 + s;
                            const float w_s = ws.decay_to_end[ch_h_q + s] * ws.dt_chunk[ch_h_q + s];
                            const float x_val =
                                x_seq[static_cast<std::uint64_t>(ts) * xs + static_cast<std::uint64_t>(h) * P + p];
                            const float scale = w_s * x_val;
                            const float* b_row =
                                b_seq + static_cast<std::uint64_t>(ts) * bs + static_cast<std::uint64_t>(g) * N;
                            const Lane4 b4 = load_lane4(b_row, n_off, N);
                            acc.x += scale * b4.x;
                            acc.y += scale * b4.y;
                            acc.z += scale * b4.z;
                            acc.w += scale * b4.w;
                        }
                        store_lane4(cs_row, n_off, N, acc);
                    }
                }
            }
        }
    }

    // Stage 3: In-place inter-chunk state scan -> entering states S_in[ch] in ws.chunk_states, final in state_dst.
    for (std::uint32_t h = 0U; h < H; ++h) {
        for (std::uint32_t p = 0U; p < P; ++p) {
            const std::uint64_t hp_off = (static_cast<std::uint64_t>(h) * P + p) * N;
            for (std::uint32_t n0 = 0U; n0 < N; n0 += kWaveStateSpan) {
                for (std::uint32_t lane = 0U; lane < kWaveLanes; ++lane) {
                    const std::uint32_t n_off = n0 + lane * kLaneStateFloats;
                    Lane4 s = load_lane4(ssm_state_in + hp_off, n_off, N);
                    for (std::uint32_t ch = 0U; ch < nch; ++ch) {
                        float* cs_ptr = ws.chunk_states + static_cast<std::uint64_t>(ch) * state_stride + hp_off;
                        const Lane4 c_loc = load_lane4(cs_ptr, n_off, N);
                        store_lane4(cs_ptr, n_off, N, s);
                        const float chunk_decay =
                            std::exp(ws.a_cumsum[(static_cast<std::uint64_t>(ch) * H + h) * Q + (Q - 1U)]);
                        s.x = chunk_decay * s.x + c_loc.x;
                        s.y = chunk_decay * s.y + c_loc.y;
                        s.z = chunk_decay * s.z + c_loc.z;
                        s.w = chunk_decay * s.w + c_loc.w;
                    }
                    store_lane4(state_dst + hp_off, n_off, N, s);
                }
            }
        }
    }

    // Stage 4: Tiled chunk output Y[t, h, p] = Y_diag + Y_off + D[h] * x[t, h, p].
    const std::uint32_t l_tiles = (Q + kChunkOutTileL - 1U) / kChunkOutTileL;
    for (std::uint32_t ch = 0U; ch < nch; ++ch) {
        const std::uint32_t t0 = ch * Q;
        for (std::uint32_t h = 0U; h < H; ++h) {
            const std::uint32_t g = h / hpg;
            const std::uint64_t ch_h_q = (static_cast<std::uint64_t>(ch) * H + h) * Q;
            const float* S_in_head =
                ws.chunk_states + static_cast<std::uint64_t>(ch) * state_stride + static_cast<std::uint64_t>(h) * P * N;
            const float D_h = d_skip[h];

            for (std::uint32_t lt = 0U; lt < l_tiles; ++lt) {
                const std::uint32_t l0 = lt * kChunkOutTileL;
                if (t0 + l0 >= seq_len) break;
                const std::uint32_t valid_l = std::min({kChunkOutTileL, Q - l0, seq_len - (t0 + l0)});

                for (std::uint32_t li = 0U; li < valid_l; ++li) {
                    const std::uint32_t l_pos = l0 + li;
                    const std::uint32_t tl = t0 + l_pos;
                    const float state_decay = std::exp(ws.a_cumsum[ch_h_q + l_pos]);
                    const float* C_l = c_seq + static_cast<std::uint64_t>(tl) * cs + static_cast<std::uint64_t>(g) * N;
                    const float* x_l = x_seq + static_cast<std::uint64_t>(tl) * xs + static_cast<std::uint64_t>(h) * P;
                    float* y_l = y_seq_out + static_cast<std::uint64_t>(tl) * ys + static_cast<std::uint64_t>(h) * P;

                    // Precompute row M[l_pos, 0..l_pos] using Wave32 butterfly dot + exact backward segment decay.
                    std::vector<float> M_row(l_pos + 1U, 0.0f);
                    for (std::uint32_t s_pos = 0U; s_pos <= l_pos; ++s_pos) {
                        const std::uint32_t ts = t0 + s_pos;
                        const float* B_s =
                            b_seq + static_cast<std::uint64_t>(ts) * bs + static_cast<std::uint64_t>(g) * N;
                        float lane_cb[kWaveLanes]{};
                        for (std::uint32_t n0 = 0U; n0 < N; n0 += kWaveStateSpan) {
                            for (std::uint32_t lane = 0U; lane < kWaveLanes; ++lane) {
                                const std::uint32_t n_off = n0 + lane * kLaneStateFloats;
                                lane_cb[lane] += dot_lane4(load_lane4(C_l, n_off, N), load_lane4(B_s, n_off, N));
                            }
                        }
                        const float cb = wave32_butterfly_sum(lane_cb);
                        float seg = 0.0f;
                        for (std::uint32_t j = l_pos; j > s_pos; --j) seg += ws.a_chunk[ch_h_q + j];
                        M_row[s_pos] = cb * std::exp(seg);
                    }

                    for (std::uint32_t p = 0U; p < P; ++p) {
                        // Off-diagonal: state_decay * <C_l, S_in[ch, h, p, :]>
                        float lane_off[kWaveLanes]{};
                        const float* S_hp = S_in_head + static_cast<std::uint64_t>(p) * N;
                        for (std::uint32_t n0 = 0U; n0 < N; n0 += kWaveStateSpan) {
                            for (std::uint32_t lane = 0U; lane < kWaveLanes; ++lane) {
                                const std::uint32_t n_off = n0 + lane * kLaneStateFloats;
                                lane_off[lane] += dot_lane4(load_lane4(S_hp, n_off, N), load_lane4(C_l, n_off, N));
                            }
                        }
                        const float y_off = wave32_butterfly_sum(lane_off) * state_decay;

                        // Diagonal: sum_{s<=l} M[l, s] * (dt[s] * x[s, h, p])
                        float y_diag = 0.0f;
                        for (std::uint32_t s_pos = 0U; s_pos <= l_pos; ++s_pos) {
                            const std::uint32_t ts = t0 + s_pos;
                            const float x_hat = ws.dt_chunk[ch_h_q + s_pos] *
                                                x_seq[static_cast<std::uint64_t>(ts) * xs +
                                                      static_cast<std::uint64_t>(h) * P + p];
                            y_diag += M_row[s_pos] * x_hat;
                        }

                        y_l[p] = y_off + D_h * x_l[p] + y_diag;
                    }
                }
            }
        }
    }
}

// Host emulation of full chunked prefill pipeline: Conv1d sequence -> Chunked SSD -> MambaRMSNormGated.
inline void chunk_prefill(
    const Mamba2Shape& shape,
    const Mamba2LayerWeightsView& weights,
    std::uint32_t seq_len,
    float* in_proj_seq,
    std::uint32_t in_proj_row_stride,
    const float* conv_state_in,
    float* conv_state_out,
    const float* ssm_state_in,
    float* ssm_state_out,
    float* out_seq,
    std::uint32_t out_row_stride,
    float* workspace,
    float* xbc_out_seq = nullptr,
    std::uint32_t xbc_out_row_stride = 0U,
    float* conv_tape_out = nullptr) noexcept {
    if (!shape.valid() || seq_len == 0U) return;

    const Mamba2ChunkWorkspaceLayout layout = make_chunk_workspace_layout(shape, seq_len, true);
    const Mamba2ChunkWorkspaceView ws = Mamba2ChunkWorkspaceView::bind(workspace, layout);
    const std::uint32_t eff_in_stride = static_cast<std::uint32_t>(shape.effective_in_proj_stride(in_proj_row_stride));
    const std::uint32_t eff_xbc_stride =
        (xbc_out_seq != nullptr)
            ? static_cast<std::uint32_t>(
                  ::strix::core::causal_conv::effective_row_stride(shape.conv_channels(), xbc_out_row_stride))
            : eff_in_stride;

    conv1d_sequence(shape, seq_len, in_proj_seq + shape.xbc_offset(), eff_in_stride, xbc_out_seq, xbc_out_row_stride,
                    conv_state_in, conv_state_out, weights.conv_weight, weights.conv_bias, conv_tape_out);

    const float* xbc_src = (xbc_out_seq != nullptr) ? xbc_out_seq : (in_proj_seq + shape.xbc_offset());
    ssd_chunked(shape, seq_len, xbc_src, eff_xbc_stride, xbc_src + shape.d_inner(), eff_xbc_stride,
                xbc_src + shape.d_inner() + shape.gn(), eff_xbc_stride, in_proj_seq + shape.dt_offset(), eff_in_stride,
                weights.dt_bias, weights.a_log, weights.d, ssm_state_in, ssm_state_out, ws.y_scratch, 0U, workspace);

    rms_norm_gated(shape, seq_len, ws.y_scratch, 0U, in_proj_seq + shape.z_offset(), eff_in_stride, weights.norm_weight,
                   out_seq, out_row_stride);
}

}  // namespace host

}  // namespace strix::ops::recur::mamba2

#undef STRIX_MAMBA2_CHUNK_HD
