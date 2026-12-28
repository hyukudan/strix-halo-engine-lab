#pragma once
// Shared Mamba-2 CUDA kernel interfaces for NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (Blackwell sm_120a).
// Matches the FP32 reference oracle (include/strix/nemotron_cascade3/reference_cpu.hpp):
//   - Causal depthwise Conv1d (k=4, optional bias) + SiLU on interleaved in_proj rows (default stride 10304)
//   - Discretization: dt = clamp(softplus(dt_raw + dt_bias), time_step_limit), dA = exp(dt * A)
//   - Single-row & multi-slot cohort decode step (grid.y = slot, FP32 SSM state [H][P][N], conv ring [C][K-1] or [C][K])
//   - Transactional replay rollback (enqueue_replay: replays accepted prefix 0..accepted-1 from published state)
//   - Chunked SSD prefill (chunk_size = 128, arbitrary non-multiple tails, arbitrary non-zero initial state)
//   - Fused MambaRMSNormGated (norm_before_gate = false default, n_groups = 8, group width = 512)

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__CUDACC__)
#define STRIX_MAMBA2_HD __host__ __device__
#else
#define STRIX_MAMBA2_HD
#endif

namespace strix::cuda::mamba2 {

inline constexpr std::uint32_t kInvalidSlot = 0xFFFFFFFFu;
inline constexpr std::uint32_t kMaxChunkSize = 256u;
inline constexpr std::uint32_t kMaxConvKernel = 8u;

// Model & layout parameters; defaults match Cascade-3-30B-A3B.
struct Mamba2Params {
    std::uint32_t num_heads = 64u;          // H
    std::uint32_t head_dim = 64u;           // P (d_inner = H * P = 4096)
    std::uint32_t state_size = 128u;        // N
    std::uint32_t n_groups = 8u;            // G (heads_per_group = 8, group_size = 512)
    std::uint32_t conv_kernel = 4u;         // K
    std::uint32_t conv_state_taps = 3u;     // taps stored per channel in conv ring: K-1=3 ([6144][3]) or K=4 ([6144][4]); 0 -> K-1
    std::uint32_t chunk_size = 128u;        // Q (chunked SSD prefill)
    std::uint32_t in_proj_stride = 10304u;  // row stride of interleaved in_proj [z | xBC | dt]; 0 -> d_inner + conv_ch + H
    float rms_eps = 1e-5f;                  // MambaRMSNormGated epsilon
    float time_step_limit_min = 0.0f;       // runtime dt clamp lower bound (Nemotron-H default: 0.0f)
    float time_step_limit_max = std::numeric_limits<float>::infinity();  // runtime dt clamp upper bound (+inf default)
    bool conv_bias = true;                  // add conv_bias[c] before SiLU
    bool norm_before_gate = false;          // false: RMSNorm_group(y * silu(z)) * w; true: RMSNorm_group(y) * w * silu(z)
    bool a_is_log = false;                  // false: ssm_a stores A = -exp(A_log) (GGUF); true: ssm_a stores raw A_log (HF/oracle)

    [[nodiscard]] STRIX_MAMBA2_HD constexpr std::uint32_t d_inner() const noexcept {
        return num_heads * head_dim;
    }
    [[nodiscard]] STRIX_MAMBA2_HD constexpr std::uint32_t gn() const noexcept {
        return n_groups * state_size;
    }
    [[nodiscard]] STRIX_MAMBA2_HD constexpr std::uint32_t conv_channels() const noexcept {
        return d_inner() + 2u * gn();
    }
    [[nodiscard]] STRIX_MAMBA2_HD constexpr std::uint32_t heads_per_group() const noexcept {
        return n_groups != 0u ? num_heads / n_groups : 0u;
    }
    [[nodiscard]] STRIX_MAMBA2_HD constexpr std::uint32_t group_size() const noexcept {
        return n_groups != 0u ? d_inner() / n_groups : 0u;
    }
    [[nodiscard]] STRIX_MAMBA2_HD constexpr std::uint32_t effective_in_proj_stride() const noexcept {
        return in_proj_stride != 0u ? in_proj_stride : (d_inner() + conv_channels() + num_heads);
    }
    [[nodiscard]] STRIX_MAMBA2_HD constexpr std::uint32_t effective_conv_state_taps() const noexcept {
        return conv_state_taps != 0u ? conv_state_taps : (conv_kernel > 0u ? conv_kernel - 1u : 0u);
    }
    [[nodiscard]] STRIX_MAMBA2_HD constexpr std::uint64_t ssm_state_elements() const noexcept {
        return static_cast<std::uint64_t>(num_heads) * head_dim * state_size;
    }
    [[nodiscard]] STRIX_MAMBA2_HD constexpr std::uint64_t conv_state_elements() const noexcept {
        return static_cast<std::uint64_t>(conv_channels()) * effective_conv_state_taps();
    }
    // Retained SSM replay row width in floats:
    //   with_c == true:  [x (d_inner) | B (G*N) | C (G*N) | dt (H)] = conv_channels + H (6208)
    //   with_c == false: [x (d_inner) | B (G*N) | dt (H)]           = d_inner + G*N + H (5184, reference_cpu packed format)
    [[nodiscard]] STRIX_MAMBA2_HD constexpr std::uint32_t replay_row_floats(bool with_c = true) const noexcept {
        return with_c ? (conv_channels() + num_heads) : (d_inner() + gn() + num_heads);
    }
};

// Device pointers to FP32 per-layer Mamba-2 auxiliary weights.
struct Mamba2Weights {
    const float* conv_weight = nullptr;  // [conv_channels][conv_kernel], oldest tap first (tap 0..K-1)
    const float* conv_bias = nullptr;    // [conv_channels], required when params.conv_bias == true
    const float* dt_bias = nullptr;      // [num_heads]
    const float* ssm_a = nullptr;        // [num_heads] (A = -exp(A_log) if !a_is_log; raw A_log if a_is_log)
    const float* ssm_d = nullptr;        // [num_heads]
    const float* norm_weight = nullptr;  // [d_inner]
};

// Single-row (num_slots = 1) or multi-slot cohort decode step arguments.
// Each active slot s in [0, num_slots) reads row s of `in_proj` (interleaved [z | xBC | dt], stride `in_proj_stride`),
// updates its independent FP32 conv ring and SSM state, and writes row s of `out` (post-MambaRMSNormGated [d_inner]).
struct Mamba2StepArgs {
    Mamba2Weights weights{};

    const float* in_proj = nullptr;      // [num_slots][in_proj_stride]: [z (d_inner) | xBC_raw (conv_ch) | dt_raw (H)]
    float* out = nullptr;                // [num_slots][out_stride]: post-MambaRMSNormGated [d_inner]

    // Per-slot state images. When `*_in` is nullptr, updates `ssm_state` / `conv_state` in place.
    const float* ssm_state_in = nullptr;   // optional read source [phys_slots][H][P][N]
    float* ssm_state = nullptr;            // destination / in-place [phys_slots][H][P][N]
    const float* conv_state_in = nullptr;  // optional read source [phys_slots][conv_ch][conv_state_taps]
    float* conv_state = nullptr;           // destination / in-place [phys_slots][conv_ch][conv_state_taps]

    // Optional scratch buffer (sized by decode_scratch_bytes()). When provided and num_slots < 8,
    // enables the high-SM-occupancy split-head schedule; when nullptr, runs the zero-scratch fused group kernel.
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0u;

    // Optional speculative replay capture outputs (nullptr disables capture):
    //   replay_conv_out: [num_slots][conv_channels], pre-conv raw xBC row
    //   replay_ssm_out:  [num_slots][replay_ssm_stride], post-conv+SiLU [x | B | C | dt] (or [x | B | dt] if !replay_has_c)
    float* replay_conv_out = nullptr;
    float* replay_ssm_out = nullptr;
    std::uint32_t replay_ssm_stride = 0u;  // 0 -> params.replay_row_floats(replay_has_c)
    bool replay_has_c = true;

    // Multi-slot cohort indexing & strides (0 defaults to tightly packed sizes):
    std::uint32_t num_slots = 1u;
    const std::uint32_t* slot_ids = nullptr;  // optional device map [num_slots] -> physical state slot (kInvalidSlot = skip)
    std::uint32_t out_stride = 0u;            // 0 -> params.d_inner()
    std::uint64_t ssm_state_stride = 0ull;    // 0 -> params.ssm_state_elements()
    std::uint64_t conv_state_stride = 0ull;   // 0 -> params.conv_state_elements()
};

// Transactional speculative rollback arguments for enqueue_replay().
// Replays accepted prefix [0..accepted-1] from published state images into target state images
// using retained per-token (x, B, C, dt) and optional pre-conv raw xBC rows.
struct Mamba2ReplayArgs {
    const float* published_ssm_state = nullptr;   // [phys_slots][H][P][N]
    float* target_ssm_state = nullptr;            // [phys_slots][H][P][N] (may alias published_ssm_state)
    const float* published_conv_state = nullptr;  // [phys_slots][conv_ch][conv_state_taps] (optional)
    float* target_conv_state = nullptr;           // [phys_slots][conv_ch][conv_state_taps] (may alias published)

    // Retained rows per slot:
    //   replay_ssm_rows:  [slot][step][replay_ssm_row_stride] -> [x | B | C | dt] (or [x | B | dt] if !replay_has_c)
    //   replay_conv_rows: [slot][step][replay_conv_row_stride] -> pre-conv raw xBC (optional; nullptr skips conv replay)
    const float* replay_ssm_rows = nullptr;
    const float* replay_conv_rows = nullptr;

    const float* ssm_a = nullptr;    // [num_heads]
    const float* ssm_d = nullptr;    // [num_heads] (required only when replay_y_out != nullptr)
    const float* dt_bias = nullptr;  // [num_heads] (required only when dt_is_raw == true)

    // Optional output [num_slots][accepted][d_inner] if caller also wants replayed pre-norm y = S @ C + D * x.
    float* replay_y_out = nullptr;

    // Accepted prefix length: uniform `accepted`, or per-slot device array `accepted_per_slot[num_slots]`.
    std::uint32_t accepted = 0u;
    const std::uint32_t* accepted_per_slot = nullptr;
    std::uint32_t num_slots = 1u;
    const std::uint32_t* slot_ids = nullptr;  // optional device map [num_slots] -> physical state slot (kInvalidSlot = skip)

    // Strides in floats (0 defaults to tightly packed sizes):
    std::uint64_t ssm_state_stride = 0ull;         // 0 -> params.ssm_state_elements()
    std::uint64_t conv_state_stride = 0ull;        // 0 -> params.conv_state_elements()
    std::uint64_t replay_ssm_slot_stride = 0ull;   // 0 -> max_steps * replay_ssm_row_stride
    std::uint64_t replay_conv_slot_stride = 0ull;  // 0 -> max_steps * replay_conv_row_stride
    std::uint32_t replay_ssm_row_stride = 0u;      // 0 -> params.replay_row_floats(replay_has_c)
    std::uint32_t replay_conv_row_stride = 0u;     // 0 -> params.conv_channels()
    std::uint32_t max_steps = 0u;                  // retained row capacity per slot (required when num_slots > 1 and slot_stride == 0)

    bool replay_has_c = true;   // true: [x | B | C | dt]; false: [x | B | dt]
    bool dt_is_raw = false;     // false: retained dt is already post-softplus clamped; true: apply softplus(dt + dt_bias) + clamp
};

// Chunked SSD prefill arguments (chunk_size = params.chunk_size, default 128).
// Supports arbitrary seq_len >= 1 (including non-multiple tails) and arbitrary non-zero initial conv & SSM state.
struct Mamba2ChunkArgs {
    Mamba2Weights weights{};

    // Standard full-mixer path: interleaved in_proj [seq_len][in_proj_stride] = [z | xBC_raw | dt_raw].
    // Optional pre-activated override: if skip_conv_and_dt == true, reads xbc_act_in [seq_len][conv_ch] and dt_in [seq_len][H].
    const float* in_proj = nullptr;
    const float* xbc_act_in = nullptr;  // used only when skip_conv_and_dt == true
    const float* dt_in = nullptr;       // used only when skip_conv_and_dt == true
    const float* z_in = nullptr;        // optional separate z [seq_len][d_inner] when skip_conv_and_dt && !skip_norm_gate

    float* out = nullptr;               // [seq_len][out_stride] (post-MambaRMSNormGated, or pre-norm y if skip_norm_gate)

    // Initial (read) and final (written) states. When `*_in` is nullptr, updates `ssm_state` / `conv_state` in place.
    const float* ssm_state_in = nullptr;   // [H][P][N]
    float* ssm_state = nullptr;            // [H][P][N]
    const float* conv_state_in = nullptr;  // [conv_ch][conv_state_taps] (unused when skip_conv_and_dt == true)
    float* conv_state = nullptr;           // [conv_ch][conv_state_taps] (unused when skip_conv_and_dt == true)

    // Caller-allocated device workspace sized by chunk_workspace_bytes(params, seq_len).
    void* workspace = nullptr;
    std::size_t workspace_bytes = 0u;

    std::uint32_t seq_len = 0u;
    std::uint32_t out_stride = 0u;   // 0 -> params.d_inner()
    bool skip_conv_and_dt = false;   // true: run pure chunked SSD (+ optional norm_gate) on pre-activated xbc_act_in & dt_in
    bool skip_norm_gate = false;     // true: write raw SSM output y directly to `out` (skipping MambaRMSNormGated)
};

// Parameter validation helper (returns true iff all geometry & layout invariants hold).
[[nodiscard]] STRIX_MAMBA2_HD inline bool valid_params(const Mamba2Params& p) noexcept {
    if (p.num_heads == 0u || p.head_dim == 0u || p.state_size == 0u || p.n_groups == 0u) return false;
    if ((p.num_heads % p.n_groups) != 0u) return false;
    if (p.conv_kernel == 0u || p.conv_kernel > kMaxConvKernel) return false;
    const std::uint32_t taps = p.effective_conv_state_taps();
    if (taps != p.conv_kernel - 1u && taps != p.conv_kernel) return false;
    if (p.chunk_size == 0u || p.chunk_size > kMaxChunkSize) return false;
    const std::uint32_t min_proj = p.d_inner() + p.conv_channels() + p.num_heads;
    if (p.effective_in_proj_stride() < min_proj) return false;
    if (!(p.rms_eps >= 0.0f) || !(p.time_step_limit_min <= p.time_step_limit_max)) return false;
    return true;
}

// Optional scratch bytes for high-SM-occupancy split-head decode (num_slots < 8); 0 if invalid.
[[nodiscard]] std::size_t decode_scratch_bytes(const Mamba2Params& params, std::uint32_t num_slots) noexcept;

// Required workspace bytes for enqueue_chunk(params, args); 0 if seq_len == 0 or params invalid.
[[nodiscard]] std::size_t chunk_workspace_bytes(const Mamba2Params& params, std::uint32_t seq_len) noexcept;

// Enqueue single-row or multi-slot cohort Mamba-2 decode step (conv1d + SiLU + dt + SSM + D*x + MambaRMSNormGated).
cudaError_t enqueue_decode(const Mamba2Params& params, const Mamba2StepArgs& args, cudaStream_t stream);

// Enqueue transactional replay rollback over accepted prefix [0..accepted-1] from published state images.
cudaError_t enqueue_replay(const Mamba2Params& params, const Mamba2ReplayArgs& args, cudaStream_t stream);

// Enqueue chunked SSD prefill (chunk_size = params.chunk_size, non-multiple tails, non-zero initial state, fused norm_gate).
cudaError_t enqueue_chunk(const Mamba2Params& params, const Mamba2ChunkArgs& args, cudaStream_t stream);

}  // namespace strix::cuda::mamba2

#undef STRIX_MAMBA2_HD
