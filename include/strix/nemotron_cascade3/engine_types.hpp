#pragma once
// Backend-agnostic engine vocabulary shared by the CPU reference oracle and future CUDA/HIP Cascade-3 engines.
// Home: shared (host): no device runtime types.

#include <cstdint>
#include <vector>

namespace strix::nemotron_cascade3 {

enum class LogitRows : std::uint8_t { none, last, all };

enum class MambaPrefillMode : std::uint8_t { step, chunked_ssd };

// Recurrent Mamba-2 SSM state for one Mamba layer: [mamba_num_heads, mamba_head_dim, ssm_state_size] in FP32.
struct MambaSsmState {
    std::uint32_t num_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t state_size = 0;
    std::vector<float> data;

    void init(std::uint32_t h, std::uint32_t d, std::uint32_t n) {
        num_heads = h;
        head_dim = d;
        state_size = n;
        data.assign(static_cast<std::size_t>(h) * d * n, 0.0f);
    }

    [[nodiscard]] std::size_t index(std::uint32_t h, std::uint32_t p, std::uint32_t n) const noexcept {
        return (static_cast<std::size_t>(h) * head_dim + p) * state_size + n;
    }
};

// Causal depthwise Conv1d ring state for one Mamba layer: [conv_channels, conv_kernel] in FP32, oldest tap first.
struct MambaConvState {
    std::uint32_t channels = 0;
    std::uint32_t kernel = 0;
    std::vector<float> data;

    void init(std::uint32_t c, std::uint32_t k) {
        channels = c;
        kernel = k;
        data.assign(static_cast<std::size_t>(c) * k, 0.0f);
    }

    [[nodiscard]] std::size_t index(std::uint32_t c, std::uint32_t tap) const noexcept {
        return static_cast<std::size_t>(c) * kernel + tap;
    }
};

// Dense KV cache for one NoPE GQA Attention layer: K and V each [seq_len, num_kv_heads, head_dim] in FP32.
struct AttentionKvState {
    std::uint32_t num_kv_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t seq_len = 0;
    std::vector<float> k;
    std::vector<float> v;

    void init(std::uint32_t kv_heads, std::uint32_t hd) {
        num_kv_heads = kv_heads;
        head_dim = hd;
        seq_len = 0;
        k.clear();
        v.clear();
    }

    void truncate(std::uint32_t new_seq_len) {
        if (new_seq_len >= seq_len) return;
        seq_len = new_seq_len;
        const std::size_t stride = static_cast<std::size_t>(num_kv_heads) * head_dim;
        k.resize(static_cast<std::size_t>(seq_len) * stride);
        v.resize(static_cast<std::size_t>(seq_len) * stride);
    }
};

// Per-token replay payload captured for speculative rollback of a single Mamba-2 layer.
struct MambaSsmReplayToken {
    std::vector<float> x;   // [d_inner]
    std::vector<float> b;   // [n_groups * ssm_state_size]
    std::vector<float> dt;  // [mamba_num_heads] (post-softplus, clamped)
};

}  // namespace strix::nemotron_cascade3
