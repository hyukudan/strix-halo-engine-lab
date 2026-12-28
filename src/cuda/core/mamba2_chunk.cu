// Shared Mamba-2 CUDA chunked SSD prefill kernels for Blackwell sm_120a (Cascade-3-30B-A3B).
// Matches include/strix/nemotron_cascade3/reference_cpu.hpp FP32 oracle arithmetic:
//   - Stage 0: Causal depthwise conv1d(k=4, bias) + SiLU + dt softplus/clamp + conv ring commit
//   - Stage 1: Per-chunk prefix sum a_cumsum(dt*A), decay_to_end, and intra-chunk state contribution dS = x_tilde^T @ B
//   - Stage 2: Inter-chunk state recurrence scan H_in[ch] -> S_final (supports arbitrary non-zero initial state)
//   - Stage 3a: Group-shared causal Gram matrix CB[ch, g, l, s] = <C_l, B_s> (8x FLOP sharing across heads_per_group=8)
//   - Stage 3b: Fast shared-memory exact segsum(dt*A) intra-chunk M @ x_hat + off-diagonal exp(A_cs) * (C @ H) + D * x
//   - Stage 4: Fused MambaRMSNormGated (norm_before_gate = false default, n_groups = 8, group_size = 512)
// Supports chunk_size = 128 (up to kMaxChunkSize = 256), arbitrary non-multiple tails, and non-zero initial state.

#include "mamba2_cuda.cuh"

#include "common.cuh"
#include "core/short_convolution_ring.hpp"

#include <cstdint>

namespace strix::cuda::mamba2 {
namespace {

constexpr std::uint32_t kThreads256 = 256u;
constexpr std::uint32_t kMaxGridY = 65535u;
constexpr std::size_t kAlignBytes = 256u;

// Tile shapes tuned for Cascade-3 (H=64, P=64, N=128, G=8, Q=128) on Blackwell sm_120a.
constexpr std::uint32_t kConvTimeTile = 32u;
constexpr std::uint32_t kStateTileP = 32u;
constexpr std::uint32_t kStateTileN = 64u;
constexpr std::uint32_t kStateTileS = 16u;
constexpr std::uint32_t kCbTile = 32u;
constexpr std::uint32_t kCbTileN = 32u;
constexpr std::uint32_t kOutTileL = 32u;
constexpr std::uint32_t kOutTileP = 64u;
constexpr std::uint32_t kOutTileN = 32u;
constexpr std::uint32_t kOutTileS = 32u;

struct Fp32ConvCodec {
    using Slot = float;
    __host__ __device__ __forceinline__ static float encode(float x) noexcept { return x; }
    __host__ __device__ __forceinline__ static float decode(float x) noexcept { return x; }
    __host__ __device__ __forceinline__ static float round(float x) noexcept { return x; }
};

[[nodiscard]] constexpr std::size_t align_up(std::size_t bytes, std::size_t align) noexcept {
    return (bytes + (align - 1u)) & ~(align - 1u);
}

__device__ __forceinline__ float m2_softplus(float x) {
    return x > 20.0f ? x : cuda_core::cc_log1pf(cuda_core::cc_expf(x));
}

__device__ __forceinline__ float m2_discretize_dt(float dt_raw, float dt_bias, float dt_min, float dt_max) {
    float dt = m2_softplus(__fadd_rn(dt_raw, dt_bias));
    if (dt < dt_min) dt = dt_min;
    if (dt > dt_max) dt = dt_max;
    return dt;
}

__device__ __forceinline__ float m2_load_a(const float* ssm_a, std::uint32_t h, bool a_is_log) {
    const float v = ssm_a[h];
    return a_is_log ? -cuda_core::cc_expf(v) : v;
}

struct ChunkWorkspaceLayout {
    std::size_t xbc_off = 0u;
    std::size_t dt_off = 0u;
    std::size_t a_chunk_off = 0u;
    std::size_t a_cumsum_off = 0u;
    std::size_t chunk_decay_off = 0u;
    std::size_t chunk_states_off = 0u;
    std::size_t cb_gram_off = 0u;
    std::size_t y_tmp_off = 0u;
    std::size_t total_bytes = 0u;
};

[[nodiscard]] ChunkWorkspaceLayout compute_workspace_layout(const Mamba2Params& p, std::uint32_t seq_len) noexcept {
    ChunkWorkspaceLayout l{};
    if (!valid_params(p) || seq_len == 0u) return l;

    const std::size_t seq = static_cast<std::size_t>(seq_len);
    const std::size_t Q = static_cast<std::size_t>(p.chunk_size);
    const std::size_t num_chunks = (seq + Q - 1u) / Q;
    const std::size_t H = static_cast<std::size_t>(p.num_heads);
    const std::size_t P = static_cast<std::size_t>(p.head_dim);
    const std::size_t N = static_cast<std::size_t>(p.state_size);
    const std::size_t G = static_cast<std::size_t>(p.n_groups);

    std::size_t cur = 0u;
    l.xbc_off = cur;
    cur += align_up(seq * p.conv_channels() * sizeof(float), kAlignBytes);

    l.dt_off = cur;
    cur += align_up(seq * H * sizeof(float), kAlignBytes);

    l.a_chunk_off = cur;
    cur += align_up(num_chunks * H * Q * sizeof(float), kAlignBytes);

    l.a_cumsum_off = cur;
    cur += align_up(num_chunks * H * Q * sizeof(float), kAlignBytes);

    l.chunk_decay_off = cur;
    cur += align_up(num_chunks * H * sizeof(float), kAlignBytes);

    l.chunk_states_off = cur;
    cur += align_up(num_chunks * H * P * N * sizeof(float), kAlignBytes);

    l.cb_gram_off = cur;
    cur += align_up(num_chunks * G * Q * Q * sizeof(float), kAlignBytes);

    l.y_tmp_off = cur;
    cur += align_up(seq * p.d_inner() * sizeof(float), kAlignBytes);

    l.total_bytes = cur;
    return l;
}

// ============================================================================
// Stage 0a: Parallel causal depthwise Conv1d + bias + SiLU + dt discretization
//           Reads interleaved in_proj and read-only conv_state_in; race-free for in-place conv commit.
// ============================================================================
template <std::uint32_t StaticK>
__global__ void __launch_bounds__(kThreads256) mamba2_chunk_conv_dt_kernel(
    Mamba2Params params, Mamba2ChunkArgs args, float* __restrict__ ws_xbc, float* __restrict__ ws_dt,
    std::uint32_t num_t_blocks) {
    const std::uint32_t H = params.num_heads;
    const std::uint32_t d_inner = params.d_inner();
    const std::uint32_t conv_ch = params.conv_channels();
    const std::uint32_t K = StaticK != 0u ? StaticK : params.conv_kernel;
    const std::uint32_t hist = K - 1u;
    const std::uint32_t state_taps = params.effective_conv_state_taps();
    const std::uint32_t load_off = state_taps - hist;
    const std::uint32_t in_stride = params.effective_in_proj_stride();
    const std::uint32_t seq_len = args.seq_len;

    const float* conv_in = args.conv_state_in != nullptr ? args.conv_state_in : args.conv_state;
    const std::uint32_t c = blockIdx.x * kThreads256 + threadIdx.x;

    // Load channel weights once into registers across all time tiles handled by this thread.
    float w_reg[kMaxConvKernel];
    float b_reg = 0.0f;
    if (c < conv_ch) {
        const float* w_ptr = args.weights.conv_weight + static_cast<std::uint64_t>(c) * K;
        if constexpr (StaticK == 4u) {
#pragma unroll
            for (std::uint32_t k = 0u; k < 4u; ++k) w_reg[k] = w_ptr[k];
        } else {
            for (std::uint32_t k = 0u; k < K; ++k) w_reg[k] = w_ptr[k];
        }
        b_reg = params.conv_bias ? args.weights.conv_bias[c] : 0.0f;
    }

    for (std::uint32_t tb = blockIdx.y; tb < num_t_blocks; tb += gridDim.y) {
        const std::uint32_t t0 = tb * kConvTimeTile;
        const std::uint32_t t_end = (t0 + kConvTimeTile < seq_len) ? (t0 + kConvTimeTile) : seq_len;

        if (c < conv_ch) {
            const float* ch_hist =
                state_taps > 0u ? (conv_in + static_cast<std::uint64_t>(c) * state_taps + load_off) : nullptr;
            if constexpr (StaticK == 4u) {
                float ring[4];
                ring[0] = 0.0f;
                // Prime ring[1..3] with the 3 samples immediately preceding t0.
#pragma unroll
                for (std::uint32_t i = 0u; i < 3u; ++i) {
                    const std::int64_t src_t = static_cast<std::int64_t>(t0) - static_cast<std::int64_t>(3u - i);
                    if (src_t >= 0) {
                        ring[1u + i] = args.in_proj[static_cast<std::uint64_t>(src_t) * in_stride + d_inner + c];
                    } else {
                        ring[1u + i] = ch_hist[static_cast<std::uint32_t>(3 + src_t)];
                    }
                }
                for (std::uint32_t t = t0; t < t_end; ++t) {
                    const float x_raw = args.in_proj[static_cast<std::uint64_t>(t) * in_stride + d_inner + c];
                    core::causal_conv::ring_advance_input<Fp32ConvCodec, 4u>(ring, x_raw);
                    float acc = b_reg;
#pragma unroll
                    for (std::uint32_t k = 0u; k < 4u; ++k) {
                        acc = __fadd_rn(acc, __fmul_rn(Fp32ConvCodec::decode(ring[k]), w_reg[k]));
                    }
                    ws_xbc[static_cast<std::uint64_t>(t) * conv_ch + c] =
                        Fp32ConvCodec::round(cuda_core::cc_silu(acc));
                }
            } else {
                float ring[kMaxConvKernel];
                for (std::uint32_t i = 0u; i < hist; ++i) {
                    const std::int64_t src_t = static_cast<std::int64_t>(t0) - static_cast<std::int64_t>(hist - i);
                    if (src_t >= 0) {
                        ring[i] = args.in_proj[static_cast<std::uint64_t>(src_t) * in_stride + d_inner + c];
                    } else {
                        ring[i] = ch_hist[static_cast<std::uint32_t>(static_cast<std::int64_t>(hist) + src_t)];
                    }
                }
                for (std::uint32_t t = t0; t < t_end; ++t) {
                    const float x_raw = args.in_proj[static_cast<std::uint64_t>(t) * in_stride + d_inner + c];
                    ring[hist] = x_raw;
                    float acc = b_reg;
                    for (std::uint32_t k = 0u; k < K; ++k) {
                        acc = __fadd_rn(acc, __fmul_rn(ring[k], w_reg[k]));
                    }
                    ws_xbc[static_cast<std::uint64_t>(t) * conv_ch + c] = cuda_core::cc_silu(acc);
                    for (std::uint32_t i = 0u; i < hist; ++i) ring[i] = ring[i + 1u];
                }
            }
        }

        // Discretize dt[t, h] in blockIdx.x == 0 for every token in this time tile.
        if (blockIdx.x == 0u) {
            for (std::uint32_t h = threadIdx.x; h < H; h += kThreads256) {
                const float dt_b = args.weights.dt_bias[h];
                for (std::uint32_t t = t0; t < t_end; ++t) {
                    const float dt_raw =
                        args.in_proj[static_cast<std::uint64_t>(t) * in_stride + d_inner + conv_ch + h];
                    ws_dt[static_cast<std::uint64_t>(t) * H + h] =
                        m2_discretize_dt(dt_raw, dt_b, params.time_step_limit_min, params.time_step_limit_max);
                }
            }
        }
    }
}

// Stage 0b: O(K) final conv1d ring state commit after `seq_len` rows. Safe for in-place conv_state_out == conv_state_in.
__global__ void __launch_bounds__(kThreads256) mamba2_chunk_conv_commit_kernel(
    Mamba2Params params, Mamba2ChunkArgs args) {
    const std::uint32_t conv_ch = params.conv_channels();
    const std::uint32_t c = blockIdx.x * kThreads256 + threadIdx.x;
    if (c >= conv_ch) return;

    const std::uint32_t K = params.conv_kernel;
    const std::uint32_t state_taps = params.effective_conv_state_taps();
    if (state_taps == 0u) return;

    const std::uint32_t hist = K - 1u;
    const std::uint32_t load_off = state_taps - hist;
    const std::uint32_t d_inner = params.d_inner();
    const std::uint32_t in_stride = params.effective_in_proj_stride();
    const std::uint32_t seq_len = args.seq_len;

    const float* conv_in = (args.conv_state_in != nullptr ? args.conv_state_in : args.conv_state) +
                           static_cast<std::uint64_t>(c) * state_taps;
    float* conv_out = args.conv_state + static_cast<std::uint64_t>(c) * state_taps;

    const std::uint32_t base = seq_len - load_off;
    float tmp[kMaxConvKernel];
    for (std::uint32_t j = 0u; j < state_taps; ++j) {
        const std::uint32_t idx = base + j;
        if (idx < hist) {
            tmp[j] = conv_in[load_off + idx];
        } else {
            const std::uint32_t src_t = idx - hist;
            tmp[j] = args.in_proj[static_cast<std::uint64_t>(src_t) * in_stride + d_inner + c];
        }
    }
    for (std::uint32_t j = 0u; j < state_taps; ++j) {
        conv_out[j] = tmp[j];
    }
}

// ============================================================================
// Stage 1: Per-chunk cumsum(dt*A), decay_to_end, and intra-chunk state contribution
//          dS[ch, h, p, n] = sum_{s=0..Q-1} (decay_to_end[s] * dt[s, h] * x[s, h, p]) * B[s, g, n]
//          grid = (num_chunks * p_tiles * n_tiles, H), block = 256 (16 x 16, 2x4 register tile)
// ============================================================================
__global__ void __launch_bounds__(kThreads256) mamba2_chunk_state_kernel(
    Mamba2Params params, const float* __restrict__ xbc_act, const float* __restrict__ dt_seq,
    const float* __restrict__ ssm_a, std::uint32_t seq_len, std::uint32_t p_tiles, std::uint32_t n_tiles,
    float* __restrict__ ws_a_chunk, float* __restrict__ ws_a_cumsum, float* __restrict__ ws_chunk_decay,
    float* __restrict__ ws_chunk_states) {
    __shared__ float sm_a[kMaxChunkSize];
    __shared__ float sm_dt[kMaxChunkSize];
    __shared__ float sm_decay[kMaxChunkSize];
    __shared__ float sm_xtilde[kStateTileS][kStateTileP + 1u];
    __shared__ float sm_B[kStateTileS][kStateTileN + 1u];

    const std::uint32_t H = params.num_heads;
    const std::uint32_t P = params.head_dim;
    const std::uint32_t N = params.state_size;
    const std::uint32_t G = params.n_groups;
    const std::uint32_t Q = params.chunk_size;
    const std::uint32_t hpg = H / G;
    const std::uint32_t d_inner = H * P;
    const std::uint32_t conv_ch = params.conv_channels();

    const std::uint32_t h = blockIdx.y;
    const std::uint32_t g = h / hpg;
    const std::uint32_t pn_tiles = p_tiles * n_tiles;
    const std::uint32_t ch = blockIdx.x / pn_tiles;
    const std::uint32_t rem = blockIdx.x - ch * pn_tiles;
    const std::uint32_t pt = rem / n_tiles;
    const std::uint32_t nt = rem - pt * n_tiles;
    const std::uint32_t p0 = pt * kStateTileP;
    const std::uint32_t n0 = nt * kStateTileN;
    const std::uint32_t t0 = ch * Q;
    const std::uint32_t tid = threadIdx.x;

    const float a_h = m2_load_a(ssm_a, h, params.a_is_log);

    // Load dt and compute a[l] = dt[t0+l, h] * A[h] (0 for padded tail beyond seq_len).
    for (std::uint32_t l = tid; l < Q; l += kThreads256) {
        const std::uint32_t t = t0 + l;
        const float dt_val = (t < seq_len) ? dt_seq[static_cast<std::uint64_t>(t) * H + h] : 0.0f;
        sm_dt[l] = dt_val;
        sm_a[l] = __fmul_rn(dt_val, a_h);
    }
    __syncthreads();

    // Compute exact inclusive a_cumsum and backwards segsum decay_to_end[s] = exp(sum_{j=s+1..Q-1} a[j]).
    if (tid == 0u) {
        const bool write_meta = (pt == 0u && nt == 0u);
        const std::uint64_t meta_base = (static_cast<std::uint64_t>(ch) * H + h) * Q;
        float running = 0.0f;
        for (std::uint32_t l = 0u; l < Q; ++l) {
            const float av = sm_a[l];
            running = __fadd_rn(running, av);
            if (write_meta) {
                ws_a_chunk[meta_base + l] = av;
                ws_a_cumsum[meta_base + l] = running;
            }
        }
        if (write_meta) {
            ws_chunk_decay[static_cast<std::uint64_t>(ch) * H + h] = cuda_core::cc_expf(running);
        }

        float seg = 0.0f;
        for (int s = static_cast<int>(Q) - 1; s >= 0; --s) {
            const auto su = static_cast<std::uint32_t>(s);
            if (su + 1u < Q) seg = __fadd_rn(seg, sm_a[su + 1u]);
            sm_decay[su] = cuda_core::cc_expf(seg);
        }
    }
    __syncthreads();

    const std::uint32_t ty = tid >> 4u;  // 0..15 -> 2 rows of p (2*ty, 2*ty+1)
    const std::uint32_t tx = tid & 15u;  // 0..15 -> 4 cols of n (4*tx .. 4*tx+3)
    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    for (std::uint32_t s0 = 0u; s0 < Q; s0 += kStateTileS) {
        if (t0 + s0 >= seq_len) break;

        // Cooperative load sm_xtilde[16][32] = 512 elements (2 elements/thread).
        for (std::uint32_t idx = tid; idx < kStateTileS * kStateTileP; idx += kThreads256) {
            const std::uint32_t ds = idx / kStateTileP;
            const std::uint32_t dp = idx - ds * kStateTileP;
            const std::uint32_t s = s0 + ds;
            const std::uint32_t ts = t0 + s;
            const std::uint32_t p = p0 + dp;
            float val = 0.0f;
            if (s < Q && ts < seq_len && p < P) {
                const float x_val =
                    xbc_act[static_cast<std::uint64_t>(ts) * conv_ch + static_cast<std::uint64_t>(h) * P + p];
                val = __fmul_rn(sm_decay[s], __fmul_rn(sm_dt[s], x_val));
            }
            sm_xtilde[ds][dp] = val;
        }

        // Cooperative load sm_B[16][64] = 1024 elements (4 elements/thread).
        for (std::uint32_t idx = tid; idx < kStateTileS * kStateTileN; idx += kThreads256) {
            const std::uint32_t ds = idx / kStateTileN;
            const std::uint32_t dn = idx - ds * kStateTileN;
            const std::uint32_t s = s0 + ds;
            const std::uint32_t ts = t0 + s;
            const std::uint32_t n = n0 + dn;
            float val = 0.0f;
            if (s < Q && ts < seq_len && n < N) {
                val = xbc_act[static_cast<std::uint64_t>(ts) * conv_ch + d_inner + static_cast<std::uint64_t>(g) * N +
                              n];
            }
            sm_B[ds][dn] = val;
        }
        __syncthreads();

#pragma unroll
        for (std::uint32_t k = 0u; k < kStateTileS; ++k) {
            const float x0 = sm_xtilde[k][2u * ty + 0u];
            const float x1 = sm_xtilde[k][2u * ty + 1u];
            const float b0 = sm_B[k][4u * tx + 0u];
            const float b1 = sm_B[k][4u * tx + 1u];
            const float b2 = sm_B[k][4u * tx + 2u];
            const float b3 = sm_B[k][4u * tx + 3u];
            acc[0][0] = __fadd_rn(acc[0][0], __fmul_rn(x0, b0));
            acc[0][1] = __fadd_rn(acc[0][1], __fmul_rn(x0, b1));
            acc[0][2] = __fadd_rn(acc[0][2], __fmul_rn(x0, b2));
            acc[0][3] = __fadd_rn(acc[0][3], __fmul_rn(x0, b3));
            acc[1][0] = __fadd_rn(acc[1][0], __fmul_rn(x1, b0));
            acc[1][1] = __fadd_rn(acc[1][1], __fmul_rn(x1, b1));
            acc[1][2] = __fadd_rn(acc[1][2], __fmul_rn(x1, b2));
            acc[1][3] = __fadd_rn(acc[1][3], __fmul_rn(x1, b3));
        }
        __syncthreads();
    }

    const std::uint64_t state_base = (static_cast<std::uint64_t>(ch) * H + h) * P * N;
#pragma unroll
    for (std::uint32_t i = 0u; i < 2u; ++i) {
        const std::uint32_t p = p0 + 2u * ty + i;
        if (p < P) {
#pragma unroll
            for (std::uint32_t j = 0u; j < 4u; ++j) {
                const std::uint32_t n = n0 + 4u * tx + j;
                if (n < N) {
                    ws_chunk_states[state_base + static_cast<std::uint64_t>(p) * N + n] = acc[i][j];
                }
            }
        }
    }
}

// ============================================================================
// Stage 2: Inter-chunk state scan across ch = 0..num_chunks-1 (supports arbitrary non-zero init state).
//          Overwrites ws_chunk_states[ch] IN PLACE with H_in[ch] and stores final state in ssm_state_out.
//          grid = (ceil(P * N / 256), H), block = 256
// ============================================================================
__global__ void __launch_bounds__(kThreads256) mamba2_chunk_scan_state_kernel(
    Mamba2Params params, const float* __restrict__ ssm_state_in, float* __restrict__ ssm_state_out,
    const float* __restrict__ ws_chunk_decay, float* __restrict__ ws_chunk_states, std::uint32_t num_chunks) {
    const std::uint32_t H = params.num_heads;
    const std::uint32_t pn = params.head_dim * params.state_size;
    const std::uint32_t h = blockIdx.y;
    const std::uint32_t idx = blockIdx.x * kThreads256 + threadIdx.x;
    if (idx >= pn) return;

    const std::uint64_t elem_off = static_cast<std::uint64_t>(h) * pn + idx;
    const std::uint64_t chunk_stride = static_cast<std::uint64_t>(H) * pn;

    float s = ssm_state_in[elem_off];
    for (std::uint32_t ch = 0u; ch < num_chunks; ++ch) {
        float* cs_ptr = ws_chunk_states + static_cast<std::uint64_t>(ch) * chunk_stride + elem_off;
        const float ds = *cs_ptr;
        *cs_ptr = s;
        const float decay = ws_chunk_decay[static_cast<std::uint64_t>(ch) * H + h];
        s = __fadd_rn(__fmul_rn(decay, s), ds);
    }
    ssm_state_out[elem_off] = s;
}

// ============================================================================
// Stage 3a: Group-shared causal Gram matrix CB[ch, g, l, s] = <C[t0+l, g], B[t0+s, g]> (s <= l).
//           Launches only lower-triangular (lt, st) tile pairs: grid = (num_chunks * tri_tiles, G), block = 256.
// ============================================================================
__global__ void __launch_bounds__(kThreads256) mamba2_chunk_cb_kernel(
    Mamba2Params params, const float* __restrict__ xbc_act, std::uint32_t seq_len, std::uint32_t q_tiles,
    std::uint32_t tri_tiles, float* __restrict__ ws_cb) {
    __shared__ float sm_C[kCbTile][kCbTileN + 1u];
    __shared__ float sm_B[kCbTile][kCbTileN + 1u];

    const std::uint32_t N = params.state_size;
    const std::uint32_t G = params.n_groups;
    const std::uint32_t Q = params.chunk_size;
    const std::uint32_t d_inner = params.d_inner();
    const std::uint32_t gn = params.gn();
    const std::uint32_t conv_ch = params.conv_channels();

    const std::uint32_t g = blockIdx.y;
    const std::uint32_t ch = blockIdx.x / tri_tiles;
    const std::uint32_t pair = blockIdx.x - ch * tri_tiles;

    // Decode triangular pair index into (lt, st) with 0 <= st <= lt < q_tiles.
    std::uint32_t lt = 0u;
    std::uint32_t st = pair;
    while (lt < q_tiles && st > lt) {
        st -= (lt + 1u);
        ++lt;
    }

    const std::uint32_t t0 = ch * Q;
    const std::uint32_t l0 = lt * kCbTile;
    const std::uint32_t s0 = st * kCbTile;
    if (l0 >= Q || t0 + l0 >= seq_len) return;

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t ty = tid >> 4u;  // 0..15 -> 2 rows of l
    const std::uint32_t tx = tid & 15u;  // 0..15 -> 2 cols of s

    float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    for (std::uint32_t n0 = 0u; n0 < N; n0 += kCbTileN) {
        // Load sm_C[32][32] and sm_B[32][32] (4 elements/thread each).
        for (std::uint32_t idx = tid; idx < kCbTile * kCbTileN; idx += kThreads256) {
            const std::uint32_t r = idx / kCbTileN;
            const std::uint32_t dn = idx - r * kCbTileN;
            const std::uint32_t n = n0 + dn;
            const std::uint32_t l = l0 + r;
            const std::uint32_t s = s0 + r;
            const std::uint32_t tl = t0 + l;
            const std::uint32_t ts = t0 + s;
            float cv = 0.0f;
            float bv = 0.0f;
            if (n < N) {
                if (l < Q && tl < seq_len) {
                    cv = xbc_act[static_cast<std::uint64_t>(tl) * conv_ch + d_inner + gn +
                                 static_cast<std::uint64_t>(g) * N + n];
                }
                if (s < Q && ts < seq_len) {
                    bv = xbc_act[static_cast<std::uint64_t>(ts) * conv_ch + d_inner +
                                 static_cast<std::uint64_t>(g) * N + n];
                }
            }
            sm_C[r][dn] = cv;
            sm_B[r][dn] = bv;
        }
        __syncthreads();

#pragma unroll
        for (std::uint32_t k = 0u; k < kCbTileN; ++k) {
            const float c0 = sm_C[2u * ty + 0u][k];
            const float c1 = sm_C[2u * ty + 1u][k];
            const float b0 = sm_B[2u * tx + 0u][k];
            const float b1 = sm_B[2u * tx + 1u][k];
            acc[0][0] = __fadd_rn(acc[0][0], __fmul_rn(c0, b0));
            acc[0][1] = __fadd_rn(acc[0][1], __fmul_rn(c0, b1));
            acc[1][0] = __fadd_rn(acc[1][0], __fmul_rn(c1, b0));
            acc[1][1] = __fadd_rn(acc[1][1], __fmul_rn(c1, b1));
        }
        __syncthreads();
    }

    const std::uint64_t cb_base = (static_cast<std::uint64_t>(ch) * G + g) * Q * Q;
#pragma unroll
    for (std::uint32_t i = 0u; i < 2u; ++i) {
        const std::uint32_t l = l0 + 2u * ty + i;
        if (l < Q) {
            const std::uint32_t tl = t0 + l;
#pragma unroll
            for (std::uint32_t j = 0u; j < 2u; ++j) {
                const std::uint32_t s = s0 + 2u * tx + j;
                if (s < Q) {
                    const std::uint32_t ts = t0 + s;
                    const bool valid = (s <= l) && (tl < seq_len) && (ts < seq_len);
                    ws_cb[cb_base + static_cast<std::uint64_t>(l) * Q + s] = valid ? acc[i][j] : 0.0f;
                }
            }
        }
    }
}

// ============================================================================
// Stage 3b: Off-diagonal exp(A_cs) * (C @ H_in) + Intra-chunk segsum(dt*A) * CB @ x_hat + D * x
//           grid = (num_chunks * l_tiles * p_tiles, H), block = 256 (16 x 16, 2x4 register tile)
// ============================================================================
__global__ void __launch_bounds__(kThreads256) mamba2_chunk_output_kernel(
    Mamba2Params params, const float* __restrict__ xbc_act, const float* __restrict__ dt_seq,
    const float* __restrict__ ssm_d, const float* __restrict__ ws_a_chunk, const float* __restrict__ ws_a_cumsum,
    const float* __restrict__ ws_chunk_states, const float* __restrict__ ws_cb, std::uint32_t seq_len,
    std::uint32_t l_tiles, std::uint32_t p_tiles, float* __restrict__ y_out, std::uint32_t y_stride) {
    __shared__ float sm_a[kMaxChunkSize];
    __shared__ float sm_seg_carry[kOutTileL];
    __shared__ union {
        struct {
            float C[kOutTileL][kOutTileN + 1u];
            float H[kOutTileP][kOutTileN + 1u];
        } off;
        struct {
            float M[kOutTileL][kOutTileS + 1u];
            float xhat[kOutTileS][kOutTileP + 1u];
        } diag;
    } sm;

    const std::uint32_t H = params.num_heads;
    const std::uint32_t P = params.head_dim;
    const std::uint32_t N = params.state_size;
    const std::uint32_t G = params.n_groups;
    const std::uint32_t Q = params.chunk_size;
    const std::uint32_t hpg = H / G;
    const std::uint32_t d_inner = H * P;
    const std::uint32_t gn = G * N;
    const std::uint32_t conv_ch = params.conv_channels();

    const std::uint32_t h = blockIdx.y;
    const std::uint32_t g = h / hpg;
    const std::uint32_t lp_tiles = l_tiles * p_tiles;
    const std::uint32_t ch = blockIdx.x / lp_tiles;
    const std::uint32_t rem = blockIdx.x - ch * lp_tiles;
    const std::uint32_t lt = rem / p_tiles;
    const std::uint32_t pt = rem - lt * p_tiles;
    const std::uint32_t l0 = lt * kOutTileL;
    const std::uint32_t p0 = pt * kOutTileP;
    const std::uint32_t t0 = ch * Q;
    if (l0 >= Q || t0 + l0 >= seq_len) return;

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t ty = tid >> 4u;  // 0..15 -> 2 rows of l (2*ty, 2*ty+1)
    const std::uint32_t tx = tid & 15u;  // 0..15 -> 4 cols of p (4*tx .. 4*tx+3)

    // ---- Part A: Off-diagonal y_off[l, p] = exp(A_cs[l]) * <C[t0+l, g, :], H_in[ch, h, p, :]> ----
    const float* H_in = ws_chunk_states + (static_cast<std::uint64_t>(ch) * H + h) * P * N;
    float off_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    for (std::uint32_t n0 = 0u; n0 < N; n0 += kOutTileN) {
        // Load sm.off.C[32][32] (4 elements/thread).
        for (std::uint32_t idx = tid; idx < kOutTileL * kOutTileN; idx += kThreads256) {
            const std::uint32_t dl = idx / kOutTileN;
            const std::uint32_t dn = idx - dl * kOutTileN;
            const std::uint32_t l = l0 + dl;
            const std::uint32_t tl = t0 + l;
            const std::uint32_t n = n0 + dn;
            float cv = 0.0f;
            if (l < Q && tl < seq_len && n < N) {
                cv = xbc_act[static_cast<std::uint64_t>(tl) * conv_ch + d_inner + gn +
                             static_cast<std::uint64_t>(g) * N + n];
            }
            sm.off.C[dl][dn] = cv;
        }
        // Load sm.off.H[64][32] (8 elements/thread).
        for (std::uint32_t idx = tid; idx < kOutTileP * kOutTileN; idx += kThreads256) {
            const std::uint32_t dp = idx / kOutTileN;
            const std::uint32_t dn = idx - dp * kOutTileN;
            const std::uint32_t p = p0 + dp;
            const std::uint32_t n = n0 + dn;
            sm.off.H[dp][dn] = (p < P && n < N) ? H_in[static_cast<std::uint64_t>(p) * N + n] : 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (std::uint32_t k = 0u; k < kOutTileN; ++k) {
            const float c0 = sm.off.C[2u * ty + 0u][k];
            const float c1 = sm.off.C[2u * ty + 1u][k];
            const float h0 = sm.off.H[4u * tx + 0u][k];
            const float h1 = sm.off.H[4u * tx + 1u][k];
            const float h2 = sm.off.H[4u * tx + 2u][k];
            const float h3 = sm.off.H[4u * tx + 3u][k];
            off_acc[0][0] = __fadd_rn(off_acc[0][0], __fmul_rn(c0, h0));
            off_acc[0][1] = __fadd_rn(off_acc[0][1], __fmul_rn(c0, h1));
            off_acc[0][2] = __fadd_rn(off_acc[0][2], __fmul_rn(c0, h2));
            off_acc[0][3] = __fadd_rn(off_acc[0][3], __fmul_rn(c0, h3));
            off_acc[1][0] = __fadd_rn(off_acc[1][0], __fmul_rn(c1, h0));
            off_acc[1][1] = __fadd_rn(off_acc[1][1], __fmul_rn(c1, h1));
            off_acc[1][2] = __fadd_rn(off_acc[1][2], __fmul_rn(c1, h2));
            off_acc[1][3] = __fadd_rn(off_acc[1][3], __fmul_rn(c1, h3));
        }
        __syncthreads();
    }

    const std::uint64_t meta_base = (static_cast<std::uint64_t>(ch) * H + h) * Q;
#pragma unroll
    for (std::uint32_t i = 0u; i < 2u; ++i) {
        const std::uint32_t l = l0 + 2u * ty + i;
        const float st_dec = (l < Q && t0 + l < seq_len) ? cuda_core::cc_expf(ws_a_cumsum[meta_base + l]) : 0.0f;
#pragma unroll
        for (std::uint32_t j = 0u; j < 4u; ++j) {
            off_acc[i][j] = __fmul_rn(off_acc[i][j], st_dec);
        }
    }

    // ---- Part B: Intra-chunk y_diag[l, p] = sum_{s<=l} exp(segsum(l, s)) * CB[l, s] * (dt[s] * x[s, p]) ----
    for (std::uint32_t l = tid; l < Q; l += kThreads256) {
        sm_a[l] = ws_a_chunk[meta_base + l];
    }
    if (tid < kOutTileL) sm_seg_carry[tid] = 0.0f;
    __syncthreads();

    const float* cb_chunk = ws_cb + (static_cast<std::uint64_t>(ch) * G + g) * Q * Q;
    float diag_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    // Walk causal s-tiles backwards from diagonal tile s0 = l0 down to 0 to maintain exact cancellation-free segsum.
    for (int s0_i = static_cast<int>(l0); s0_i >= 0; s0_i -= static_cast<int>(kOutTileS)) {
        const auto s0 = static_cast<std::uint32_t>(s0_i);

        // Warp 0 builds sm.diag.M[32][32] using exact backwards segsum over sm_a[].
        if (tid < kOutTileL) {
            const std::uint32_t dl = tid;
            const std::uint32_t l = l0 + dl;
            const bool row_valid = (l < Q) && (t0 + l < seq_len);
            if (!row_valid) {
                for (std::uint32_t ds = 0u; ds < kOutTileS; ++ds) sm.diag.M[dl][ds] = 0.0f;
            } else if (s0 == l0) {
                float seg = 0.0f;
                for (int ds = static_cast<int>(dl); ds >= 0; --ds) {
                    const std::uint32_t s = s0 + static_cast<std::uint32_t>(ds);
                    if (s < l) seg = __fadd_rn(seg, sm_a[s + 1u]);
                    const float L_ls = cuda_core::cc_expf(seg);
                    const float cb = cb_chunk[static_cast<std::uint64_t>(l) * Q + s];
                    sm.diag.M[dl][ds] = __fmul_rn(L_ls, cb);
                }
                for (std::uint32_t ds = dl + 1u; ds < kOutTileS; ++ds) sm.diag.M[dl][ds] = 0.0f;
                sm_seg_carry[dl] = seg;
            } else {
                float seg = sm_seg_carry[dl];
                for (int ds = static_cast<int>(kOutTileS) - 1; ds >= 0; --ds) {
                    const std::uint32_t s = s0 + static_cast<std::uint32_t>(ds);
                    seg = __fadd_rn(seg, sm_a[s + 1u]);
                    const float L_ls = cuda_core::cc_expf(seg);
                    const float cb = cb_chunk[static_cast<std::uint64_t>(l) * Q + s];
                    sm.diag.M[dl][ds] = __fmul_rn(L_ls, cb);
                }
                sm_seg_carry[dl] = seg;
            }
        }

        // All 256 threads load sm.diag.xhat[32][64] = dt[t0+s, h] * x[t0+s, h, p] (8 elements/thread).
        for (std::uint32_t idx = tid; idx < kOutTileS * kOutTileP; idx += kThreads256) {
            const std::uint32_t ds = idx / kOutTileP;
            const std::uint32_t dp = idx - ds * kOutTileP;
            const std::uint32_t s = s0 + ds;
            const std::uint32_t ts = t0 + s;
            const std::uint32_t p = p0 + dp;
            float val = 0.0f;
            if (s < Q && ts < seq_len && p < P) {
                const float dt_val = dt_seq[static_cast<std::uint64_t>(ts) * H + h];
                const float x_val =
                    xbc_act[static_cast<std::uint64_t>(ts) * conv_ch + static_cast<std::uint64_t>(h) * P + p];
                val = __fmul_rn(dt_val, x_val);
            }
            sm.diag.xhat[ds][dp] = val;
        }
        __syncthreads();

#pragma unroll
        for (std::uint32_t k = 0u; k < kOutTileS; ++k) {
            const float m0 = sm.diag.M[2u * ty + 0u][k];
            const float m1 = sm.diag.M[2u * ty + 1u][k];
            const float x0 = sm.diag.xhat[k][4u * tx + 0u];
            const float x1 = sm.diag.xhat[k][4u * tx + 1u];
            const float x2 = sm.diag.xhat[k][4u * tx + 2u];
            const float x3 = sm.diag.xhat[k][4u * tx + 3u];
            diag_acc[0][0] = __fadd_rn(diag_acc[0][0], __fmul_rn(m0, x0));
            diag_acc[0][1] = __fadd_rn(diag_acc[0][1], __fmul_rn(m0, x1));
            diag_acc[0][2] = __fadd_rn(diag_acc[0][2], __fmul_rn(m0, x2));
            diag_acc[0][3] = __fadd_rn(diag_acc[0][3], __fmul_rn(m0, x3));
            diag_acc[1][0] = __fadd_rn(diag_acc[1][0], __fmul_rn(m1, x0));
            diag_acc[1][1] = __fadd_rn(diag_acc[1][1], __fmul_rn(m1, x1));
            diag_acc[1][2] = __fadd_rn(diag_acc[1][2], __fmul_rn(m1, x2));
            diag_acc[1][3] = __fadd_rn(diag_acc[1][3], __fmul_rn(m1, x3));
        }
        __syncthreads();
    }

    // ---- Part C: Combine y_diag + y_off + D[h] * x[tl, h, p] ----
    const float d_h = ssm_d[h];
#pragma unroll
    for (std::uint32_t i = 0u; i < 2u; ++i) {
        const std::uint32_t l = l0 + 2u * ty + i;
        const std::uint32_t tl = t0 + l;
        if (l < Q && tl < seq_len) {
            const float* x_row =
                xbc_act + static_cast<std::uint64_t>(tl) * conv_ch + static_cast<std::uint64_t>(h) * P;
            float* y_row = y_out + static_cast<std::uint64_t>(tl) * y_stride + static_cast<std::uint64_t>(h) * P;
#pragma unroll
            for (std::uint32_t j = 0u; j < 4u; ++j) {
                const std::uint32_t p = p0 + 4u * tx + j;
                if (p < P) {
                    const float skip = __fmul_rn(d_h, x_row[p]);
                    y_row[p] = __fadd_rn(__fadd_rn(diag_acc[i][j], off_acc[i][j]), skip);
                }
            }
        }
    }
}

// ============================================================================
// Stage 4: Fused MambaRMSNormGated across [seq_len, n_groups] (grid.x = seq_len, grid.y = n_groups).
//          Cascade-3 default: norm_before_gate = false, n_groups = 8, group_size = 512.
// ============================================================================
__global__ void __launch_bounds__(kThreads256) mamba2_chunk_rms_norm_gated_kernel(
    Mamba2Params params, const float* __restrict__ y_in, const float* __restrict__ z_base, std::uint32_t z_stride,
    const float* __restrict__ norm_weight, float* __restrict__ out, std::uint32_t out_stride) {
    __shared__ float sm_red[8];

    const std::uint32_t t = blockIdx.x;
    const std::uint32_t g = blockIdx.y;
    const std::uint32_t tid = threadIdx.x;

    const std::uint32_t d_inner = params.d_inner();
    const std::uint32_t group_size = params.group_size();
    const std::uint64_t g_off = static_cast<std::uint64_t>(g) * group_size;

    const float* y_g = y_in + static_cast<std::uint64_t>(t) * d_inner + g_off;
    const float* z_g = z_base + static_cast<std::uint64_t>(t) * z_stride + g_off;
    const float* w_g = norm_weight + g_off;
    float* out_g = out + static_cast<std::uint64_t>(t) * out_stride + g_off;

    float local_sq = 0.0f;
    if (!params.norm_before_gate) {
        for (std::uint32_t j = tid; j < group_size; j += kThreads256) {
            const float v = __fmul_rn(y_g[j], cuda_core::cc_silu(z_g[j]));
            out_g[j] = v;
            local_sq = __fadd_rn(local_sq, __fmul_rn(v, v));
        }
        const float sum_sq = cuda_core::block_sum256(local_sq, sm_red);
        const float inv_rms =
            __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum_sq, static_cast<float>(group_size)), params.rms_eps)));
        for (std::uint32_t j = tid; j < group_size; j += kThreads256) {
            out_g[j] = __fmul_rn(__fmul_rn(out_g[j], inv_rms), w_g[j]);
        }
    } else {
        for (std::uint32_t j = tid; j < group_size; j += kThreads256) {
            const float v = y_g[j];
            local_sq = __fadd_rn(local_sq, __fmul_rn(v, v));
        }
        const float sum_sq = cuda_core::block_sum256(local_sq, sm_red);
        const float inv_rms =
            __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum_sq, static_cast<float>(group_size)), params.rms_eps)));
        for (std::uint32_t j = tid; j < group_size; j += kThreads256) {
            const float normed = __fmul_rn(__fmul_rn(y_g[j], inv_rms), w_g[j]);
            out_g[j] = __fmul_rn(normed, cuda_core::cc_silu(z_g[j]));
        }
    }
}

}  // namespace

std::size_t chunk_workspace_bytes(const Mamba2Params& params, std::uint32_t seq_len) noexcept {
    return compute_workspace_layout(params, seq_len).total_bytes;
}

cudaError_t enqueue_chunk(const Mamba2Params& params, const Mamba2ChunkArgs& args, cudaStream_t stream) {
    if (!valid_params(params)) return cudaErrorInvalidValue;
    if (args.seq_len == 0u) return cudaSuccess;

    if (args.out == nullptr || args.ssm_state == nullptr || args.workspace == nullptr) return cudaErrorInvalidValue;
    if (args.weights.ssm_a == nullptr || args.weights.ssm_d == nullptr) return cudaErrorInvalidValue;

    const std::uint32_t out_stride = args.out_stride != 0u ? args.out_stride : params.d_inner();
    if (out_stride < params.d_inner()) return cudaErrorInvalidValue;

    if (!args.skip_conv_and_dt) {
        if (args.in_proj == nullptr || args.weights.conv_weight == nullptr || args.weights.dt_bias == nullptr) {
            return cudaErrorInvalidValue;
        }
        if (params.conv_bias && args.weights.conv_bias == nullptr) return cudaErrorInvalidValue;
        if (params.effective_conv_state_taps() > 0u && args.conv_state == nullptr) return cudaErrorInvalidValue;
    } else {
        if (args.xbc_act_in == nullptr || args.dt_in == nullptr) return cudaErrorInvalidValue;
    }

    const float* z_base = nullptr;
    std::uint32_t z_stride = 0u;
    if (!args.skip_norm_gate) {
        if (args.weights.norm_weight == nullptr) return cudaErrorInvalidValue;
        if (args.z_in != nullptr) {
            z_base = args.z_in;
            z_stride = params.d_inner();
        } else if (args.in_proj != nullptr) {
            z_base = args.in_proj;
            z_stride = params.effective_in_proj_stride();
        } else {
            return cudaErrorInvalidValue;
        }
    }

    const ChunkWorkspaceLayout layout = compute_workspace_layout(params, args.seq_len);
    if (args.workspace_bytes < layout.total_bytes) return cudaErrorInvalidValue;

    auto* ws_bytes = static_cast<std::uint8_t*>(args.workspace);
    auto* ws_xbc = reinterpret_cast<float*>(ws_bytes + layout.xbc_off);
    auto* ws_dt = reinterpret_cast<float*>(ws_bytes + layout.dt_off);
    auto* ws_a_chunk = reinterpret_cast<float*>(ws_bytes + layout.a_chunk_off);
    auto* ws_a_cumsum = reinterpret_cast<float*>(ws_bytes + layout.a_cumsum_off);
    auto* ws_chunk_decay = reinterpret_cast<float*>(ws_bytes + layout.chunk_decay_off);
    auto* ws_chunk_states = reinterpret_cast<float*>(ws_bytes + layout.chunk_states_off);
    auto* ws_cb = reinterpret_cast<float*>(ws_bytes + layout.cb_gram_off);
    auto* ws_y = reinterpret_cast<float*>(ws_bytes + layout.y_tmp_off);

    const float* xbc_act = args.skip_conv_and_dt ? args.xbc_act_in : ws_xbc;
    const float* dt_seq = args.skip_conv_and_dt ? args.dt_in : ws_dt;

    // Stage 0: Causal Conv1d + bias + SiLU + dt discretization + final conv ring commit.
    if (!args.skip_conv_and_dt) {
        const std::uint32_t conv_blocks = (params.conv_channels() + kThreads256 - 1u) / kThreads256;
        const std::uint32_t num_t_blocks = (args.seq_len + kConvTimeTile - 1u) / kConvTimeTile;
        const std::uint32_t grid_y = num_t_blocks < kMaxGridY ? num_t_blocks : kMaxGridY;
        const dim3 conv_grid(conv_blocks, grid_y);
        if (params.conv_kernel == 4u) {
            mamba2_chunk_conv_dt_kernel<4u><<<conv_grid, kThreads256, 0u, stream>>>(
                params, args, ws_xbc, ws_dt, num_t_blocks);
        } else {
            mamba2_chunk_conv_dt_kernel<0u><<<conv_grid, kThreads256, 0u, stream>>>(
                params, args, ws_xbc, ws_dt, num_t_blocks);
        }
        if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) return err;

        if (params.effective_conv_state_taps() > 0u) {
            mamba2_chunk_conv_commit_kernel<<<conv_blocks, kThreads256, 0u, stream>>>(params, args);
            if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) return err;
        }
    }

    const std::uint32_t Q = params.chunk_size;
    const std::uint32_t num_chunks = (args.seq_len + Q - 1u) / Q;

    // Stage 1: Per-chunk cumsum(dt*A), decay_to_end, and intra-chunk state contribution dS.
    const std::uint32_t p_tiles_state = (params.head_dim + kStateTileP - 1u) / kStateTileP;
    const std::uint32_t n_tiles_state = (params.state_size + kStateTileN - 1u) / kStateTileN;
    const dim3 state_grid(num_chunks * p_tiles_state * n_tiles_state, params.num_heads);
    mamba2_chunk_state_kernel<<<state_grid, kThreads256, 0u, stream>>>(
        params, xbc_act, dt_seq, args.weights.ssm_a, args.seq_len, p_tiles_state, n_tiles_state, ws_a_chunk,
        ws_a_cumsum, ws_chunk_decay, ws_chunk_states);
    if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) return err;

    // Stage 2: Inter-chunk state scan (ws_chunk_states overwritten in-place with H_in[ch], final state -> ssm_state).
    const float* ssm_in = args.ssm_state_in != nullptr ? args.ssm_state_in : args.ssm_state;
    const std::uint32_t pn = params.head_dim * params.state_size;
    const std::uint32_t scan_blocks = (pn + kThreads256 - 1u) / kThreads256;
    const dim3 scan_grid(scan_blocks, params.num_heads);
    mamba2_chunk_scan_state_kernel<<<scan_grid, kThreads256, 0u, stream>>>(
        params, ssm_in, args.ssm_state, ws_chunk_decay, ws_chunk_states, num_chunks);
    if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) return err;

    // Stage 3a: Group-shared causal Gram matrix CB[ch, g, l, s].
    const std::uint32_t q_tiles_cb = (Q + kCbTile - 1u) / kCbTile;
    const std::uint32_t tri_tiles = (q_tiles_cb * (q_tiles_cb + 1u)) / 2u;
    const dim3 cb_grid(num_chunks * tri_tiles, params.n_groups);
    mamba2_chunk_cb_kernel<<<cb_grid, kThreads256, 0u, stream>>>(
        params, xbc_act, args.seq_len, q_tiles_cb, tri_tiles, ws_cb);
    if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) return err;

    // Stage 3b: Off-diagonal exp(A_cs)*(C @ H_in) + Intra-chunk segsum(dt*A)*CB @ x_hat + D*x.
    const std::uint32_t l_tiles_out = (Q + kOutTileL - 1u) / kOutTileL;
    const std::uint32_t p_tiles_out = (params.head_dim + kOutTileP - 1u) / kOutTileP;
    const dim3 out_grid(num_chunks * l_tiles_out * p_tiles_out, params.num_heads);
    float* y_dst = args.skip_norm_gate ? args.out : ws_y;
    const std::uint32_t y_stride = args.skip_norm_gate ? out_stride : params.d_inner();
    mamba2_chunk_output_kernel<<<out_grid, kThreads256, 0u, stream>>>(
        params, xbc_act, dt_seq, args.weights.ssm_d, ws_a_chunk, ws_a_cumsum, ws_chunk_states, ws_cb, args.seq_len,
        l_tiles_out, p_tiles_out, y_dst, y_stride);
    if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) return err;

    // Stage 4: Fused MambaRMSNormGated (norm_before_gate = false default, n_groups = 8, group_size = 512).
    if (!args.skip_norm_gate) {
        const dim3 norm_grid(args.seq_len, params.n_groups);
        mamba2_chunk_rms_norm_gated_kernel<<<norm_grid, kThreads256, 0u, stream>>>(
            params, ws_y, z_base, z_stride, args.weights.norm_weight, args.out, out_stride);
        return cudaGetLastError();
    }

    return cudaSuccess;
}

}  // namespace strix::cuda::mamba2
