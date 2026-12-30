#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

namespace strix::tinyasr {

// Execution backend selector for TinyASR Zipformer2 Transducer kernels.
enum class BackendKind : std::uint8_t {
    Auto = 0,
    Cpu  = 1,
    Hip  = 2,   // AMD ROCm / gfx1151 Wave32
    Cuda = 3,   // NVIDIA CUDA / sm_120a warp32
};

inline constexpr const char* backend_kind_name(BackendKind kind) noexcept {
    switch (kind) {
        case BackendKind::Auto: return "auto";
        case BackendKind::Cpu:  return "cpu";
        case BackendKind::Hip:  return "hip";
        case BackendKind::Cuda: return "cuda";
    }
    return "unknown";
}

enum class DType : std::uint8_t {
    F32  = 0,
    F16  = 1,
    Int4 = 2,
};

enum class ActivationKind : std::uint8_t {
    Silu    = 0,   // x * sigmoid(x)
    SwooshR = 1,   // log(1 + exp(x - 1)) - 0.08 * x - 0.313261687
    SwooshL = 2,   // log(1 + exp(x - 4)) - 0.08 * x - 0.035
};

// Lightweight status type returned by backend allocations, copies, and launches.
struct Status {
    bool ok = true;
    std::string message;

    static Status success() { return Status{true, {}}; }
    static Status error(std::string msg) { return Status{false, std::move(msg)}; }

    explicit operator bool() const noexcept { return ok; }
};

// Backend-agnostic launch configuration (stream is an opaque hipStream_t / cudaStream_t).
struct LaunchConfig {
    std::uint32_t block_size   = 256;
    std::uint32_t warp_size    = 32;    // Wave32 on gfx1151, warp32 on sm_120a
    std::uint32_t grid_x       = 1;
    std::uint32_t grid_y       = 1;
    std::uint32_t grid_z       = 1;
    std::uint32_t shared_bytes = 0;
    void*         stream       = nullptr;
    bool          fp16_output  = false; // Used by INT4 linear to emit FP16 instead of FP32
    bool          fp16_scales  = false; // True when INT4 scales buffer stores FP16 (TZF native)
};

// Move-only buffer handle owned by a TinyAsrBackend (or non-owning view when deleter is null).
struct DeviceBuffer {
    using Deleter = void (*)(void* ptr, void* ctx);

    void*       data        = nullptr;
    std::size_t bytes       = 0;
    BackendKind backend     = BackendKind::Cpu;
    Deleter     deleter     = nullptr;
    void*       deleter_ctx = nullptr;

    DeviceBuffer() = default;
    DeviceBuffer(void* p, std::size_t n, BackendKind b,
                 Deleter d = nullptr, void* ctx = nullptr) noexcept
        : data(p), bytes(n), backend(b), deleter(d), deleter_ctx(ctx) {}

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : data(other.data),
          bytes(other.bytes),
          backend(other.backend),
          deleter(other.deleter),
          deleter_ctx(other.deleter_ctx) {
        other.data        = nullptr;
        other.bytes       = 0;
        other.deleter     = nullptr;
        other.deleter_ctx = nullptr;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            data        = other.data;
            bytes       = other.bytes;
            backend     = other.backend;
            deleter     = other.deleter;
            deleter_ctx = other.deleter_ctx;
            other.data        = nullptr;
            other.bytes       = 0;
            other.deleter     = nullptr;
            other.deleter_ctx = nullptr;
        }
        return *this;
    }

    ~DeviceBuffer() { reset(); }

    void reset() noexcept {
        if (data && deleter) {
            deleter(data, deleter_ctx);
        }
        data        = nullptr;
        bytes       = 0;
        deleter     = nullptr;
        deleter_ctx = nullptr;
    }

    bool valid() const noexcept { return data != nullptr; }

    template <typename T>
    T* as() noexcept { return static_cast<T*>(data); }

    template <typename T>
    const T* as() const noexcept { return static_cast<const T*>(data); }

    static DeviceBuffer view(void* ptr, std::size_t n, BackendKind b) noexcept {
        return DeviceBuffer(ptr, n, b, nullptr, nullptr);
    }

    static DeviceBuffer view_const(const void* ptr, std::size_t n, BackendKind b) noexcept {
        return DeviceBuffer(const_cast<void*>(ptr), n, b, nullptr, nullptr);
    }
};

// Backend-agnostic execution interface for Zipformer2 Transducer inference.
//
// TZF INT4 packing convention for linear_int4:
//   Each byte in `w_packed` stores two 4-bit weights:
//     low  nibble (b & 0x0F) -> column 2 * i
//     high nibble (b >> 4)   -> column 2 * i + 1
//   Rows are padded to a multiple of `group_size` (64 for TZF native):
//     padded_k    = ceil(K / group_size) * group_size
//     row_bytes   = padded_k / 2
//   (e.g., K=48, group_size=64 -> padded_k=64 -> 32 bytes/row, NOT 24 bytes/row).
//   If `zeros == nullptr`, symmetric signed offset 8 is used: (float(q) - 8.0f) * scales[g].
//   NOTE: TZF checkpoints are symmetric-only (group 64, FP16 scales).
//   `scales` has shape [N, ceil(K / group_size)] in FP16 when cfg.fp16_scales == true,
//   or FP32 when cfg.fp16_scales == false.
class TinyAsrBackend {
public:
    virtual ~TinyAsrBackend() = default;

    virtual BackendKind kind() const noexcept = 0;
    virtual const char* name() const noexcept = 0;
    virtual const char* arch() const noexcept = 0;

    // Memory management and stream synchronization.
    virtual Status allocate(std::size_t bytes, DeviceBuffer& out) = 0;
    virtual Status upload(const void* host_src, DeviceBuffer& dst,
                          std::size_t bytes, std::size_t dst_offset = 0) = 0;
    virtual Status download(const DeviceBuffer& src, void* host_dst,
                            std::size_t bytes, std::size_t src_offset = 0) = 0;
    virtual Status synchronize(void* stream = nullptr) = 0;

    // FP32 linear (tiled warp-cooperative): y[M, N] = x[M, K] @ w[N, K]^T + bias[N]
    virtual Status linear_fp32(const DeviceBuffer& x,
                               const DeviceBuffer& w,
                               const DeviceBuffer* bias,
                               DeviceBuffer&       y,
                               std::uint32_t       M,
                               std::uint32_t       N,
                               std::uint32_t       K,
                               const LaunchConfig& cfg = {}) = 0;

    // TZF INT4 group-dequantized linear (row-padded to group_size, tiled warp-cooperative):
    //   y[M, N] = x[M, K] @ dequant(w_packed)[N, K]^T + bias[N]
    // Output `y` is FP32 when cfg.fp16_output == false, FP16 when true.
    // Scales are FP16 when cfg.fp16_scales == true (TZF native), FP32 when false.
    virtual Status linear_int4(const DeviceBuffer& x,
                               const DeviceBuffer& w_packed,
                               const DeviceBuffer& scales,
                               const DeviceBuffer* zeros,
                               const DeviceBuffer* bias,
                               DeviceBuffer&       y,
                               std::uint32_t       M,
                               std::uint32_t       N,
                               std::uint32_t       K,
                               std::uint32_t       group_size,
                               const LaunchConfig& cfg = {}) = 0;

    // Zipformer2 BiasNorm: y[t, c] = x[t, c] * exp(log_scale) / sqrt(mean_c((x - b)^2) + eps)
    virtual Status bias_norm(const DeviceBuffer& x,
                             const DeviceBuffer& bias,
                             float               log_scale,
                             DeviceBuffer&       y,
                             std::uint32_t       T,
                             std::uint32_t       C,
                             float               eps = 1e-6f,
                             const LaunchConfig& cfg = {}) = 0;

    // Legacy depthwise Conv1d over [T, C] sequence layout followed by SiLU activation.
    virtual Status dwconv1d_silu(const DeviceBuffer& x,
                                 const DeviceBuffer& weight,
                                 const DeviceBuffer* bias,
                                 DeviceBuffer&       y,
                                 std::uint32_t       T,
                                 std::uint32_t       C,
                                 std::uint32_t       kernel_size,
                                 bool                causal = false,
                                 const LaunchConfig& cfg = {}) = 0;

    // Zipformer2 v9a causal + chunkwise depthwise Conv1d with edge scales and SwooshR (default).
    // x, y: [B, T, C] contiguous.
    // causal_weight: [C, k_causal] (left-padded by k_causal - 1).
    // chunkwise_weight: optional [C, k_chunk] (centered, padded by k_chunk / 2).
    // chunkwise_scale: optional [2, C, k_chunk] (left[t] if t < k_chunk, right[k_chunk-(L-t)] if L-t <= k_chunk).
    // valid_lens: optional [B] uint32 real lengths (padding past valid_lens[b] is zeroed).
    virtual Status dwconv1d_causal_chunkwise(const DeviceBuffer& x,
                                             const DeviceBuffer& causal_weight,
                                             const DeviceBuffer* chunkwise_weight,
                                             const DeviceBuffer* chunkwise_scale,
                                             const DeviceBuffer* bias,
                                             const DeviceBuffer* valid_lens,
                                             DeviceBuffer&       y,
                                             std::uint32_t       B,
                                             std::uint32_t       T,
                                             std::uint32_t       C,
                                             std::uint32_t       k_causal,
                                             std::uint32_t       k_chunk,
                                             ActivationKind      act = ActivationKind::SwooshR,
                                             const LaunchConfig& cfg = {}) = 0;

    // Extended causal + chunkwise Conv1d accepting separate causal_bias and chunk_bias
    // per scaling.py:642-702: (chunk_conv + chunk_bias) * edge + (causal_conv + causal_bias).
    virtual Status dwconv1d_causal_chunkwise_with_bias(const DeviceBuffer& x,
                                                       const DeviceBuffer& causal_weight,
                                                       const DeviceBuffer* chunkwise_weight,
                                                       const DeviceBuffer* chunkwise_scale,
                                                       const DeviceBuffer* causal_bias,
                                                       const DeviceBuffer* chunk_bias,
                                                       const DeviceBuffer* valid_lens,
                                                       DeviceBuffer&       y,
                                                       std::uint32_t       B,
                                                       std::uint32_t       T,
                                                       std::uint32_t       C,
                                                       std::uint32_t       k_causal,
                                                       std::uint32_t       k_chunk,
                                                       ActivationKind      act = ActivationKind::SwooshR,
                                                       const LaunchConfig& cfg = {}) {
        if (chunk_bias && chunk_bias->valid()) {
            return Status::error(
                "TinyAsrBackend::dwconv1d_causal_chunkwise_with_bias: chunk_bias not supported by backend");
        }
        return dwconv1d_causal_chunkwise(
            x, causal_weight, chunkwise_weight, chunkwise_scale, causal_bias, valid_lens,
            y, B, T, C, k_causal, k_chunk, act, cfg);
    }

    // Elementwise SwooshR / SwooshL / SiLU activation.
    virtual Status activation(const DeviceBuffer& x,
                              DeviceBuffer&       y,
                              std::size_t         n,
                              ActivationKind      act = ActivationKind::Silu,
                              const LaunchConfig& cfg = {}) = 0;

    // Split attention step 1 (Zipformer2 reusable weights — NOT Flash-style!):
    //   Computes A[B, H, T, S] = softmax((q @ k^T) * scale + p, key_mask=-1000).
    //   q: [B, T, H * qk_dim], k: [B, S, H * qk_dim]
    //   pos_bias: optional [B, H, T, S] (if pos_bias_batched) or [H, T, S]
    //   valid_lens: optional [B] uint32 key lengths; positions s >= valid_lens[b] get -1000.0f.
    //   Note: Zipformer2 uses scale = 1.0f (no 1/sqrt(d) scaling).
    virtual Status attn_weights(const DeviceBuffer& q,
                                const DeviceBuffer& k,
                                const DeviceBuffer* pos_bias,
                                const DeviceBuffer* valid_lens,
                                DeviceBuffer&       attn_w,
                                std::uint32_t       B,
                                std::uint32_t       H,
                                std::uint32_t       T,
                                std::uint32_t       S,
                                std::uint32_t       qk_dim,
                                float               scale = 1.0f,
                                bool                pos_bias_batched = false,
                                const LaunchConfig& cfg = {}) = 0;

    // Split attention step 2: applies precomputed weights A[B, H, T, S] to V[B, S, active_heads * v_dim].
    //   Supports distinct v_dim vs qk_dim (e.g. Zipformer2 qk_dim=32, v_dim=12).
    //   Supports head_offset + active_heads so NLA can reuse head 0 only while SA1/SA2 use all H heads.
    virtual Status attn_apply(const DeviceBuffer& attn_w,
                              const DeviceBuffer& v,
                              DeviceBuffer&       out,
                              std::uint32_t       B,
                              std::uint32_t       H,
                              std::uint32_t       T,
                              std::uint32_t       S,
                              std::uint32_t       v_dim,
                              std::uint32_t       head_offset = 0,
                              std::uint32_t       active_heads = 0,
                              const LaunchConfig& cfg = {}) = 0;

    // Multi-head attention with relative position bias (single-batch convenience wrapper).
    // q, k, v, out: [T, num_heads * head_dim]
    // rel_pos_bias: optional [num_heads, T, T]
    virtual Status mha_rel_bias(const DeviceBuffer& q,
                                const DeviceBuffer& k,
                                const DeviceBuffer& v,
                                const DeviceBuffer* rel_pos_bias,
                                DeviceBuffer&       out,
                                std::uint32_t       T,
                                std::uint32_t       num_heads,
                                std::uint32_t       head_dim,
                                float               scale,
                                const LaunchConfig& cfg = {}) = 0;

    // Fused transducer joiner: logits[M, V] = tanh(enc[M, D] + pred[M, D]) @ w_proj[V, D]^T + b_proj[V]
    virtual Status joiner_tanh_proj(const DeviceBuffer& enc,
                                    const DeviceBuffer& pred,
                                    const DeviceBuffer& w_proj,
                                    const DeviceBuffer* b_proj,
                                    DeviceBuffer&       logits,
                                    std::uint32_t       M,
                                    std::uint32_t       D,
                                    std::uint32_t       V,
                                    const LaunchConfig& cfg = {}) = 0;
};

using BackendFactory = std::unique_ptr<TinyAsrBackend> (*)();

// Portable runtime registration for linked backend libraries (CPU / HIP / CUDA).
namespace detail {

inline BackendFactory& factory_slot(BackendKind kind) noexcept {
    static BackendFactory slots[4] = {nullptr, nullptr, nullptr, nullptr};
    const auto idx = static_cast<std::size_t>(kind);
    return slots[idx < 4 ? idx : 0];
}

}  // namespace detail

inline void register_tinyasr_backend(BackendKind kind, BackendFactory factory) noexcept {
    if (kind == BackendKind::Auto) return;
    detail::factory_slot(kind) = factory;
}

inline bool tinyasr_backend_registered(BackendKind kind) noexcept {
    if (kind == BackendKind::Auto) return false;
    return detail::factory_slot(kind) != nullptr;
}

// Explicit backend constructors (P1 #15).
// Prefer calling these directly (behind STRIX_TINYASR_HAS_HIP / STRIX_TINYASR_HAS_CUDA)
// instead of relying solely on static registrars that linkers can drop from static archives.
std::unique_ptr<TinyAsrBackend> make_tinyasr_cpu_backend();
std::unique_ptr<TinyAsrBackend> make_tinyasr_hip_backend();
std::unique_ptr<TinyAsrBackend> make_tinyasr_cuda_backend();

#ifndef STRIX_TINYASR_HAS_HIP
#define STRIX_TINYASR_HAS_HIP 0
#endif
#ifndef STRIX_TINYASR_HAS_CUDA
#define STRIX_TINYASR_HAS_CUDA 0
#endif
#ifndef STRIX_TINYASR_HAS_CPU
#define STRIX_TINYASR_HAS_CPU 0
#endif

// Selects and instantiates a TinyAsrBackend.
// When `kind == BackendKind::Auto`, prefers HIP -> CUDA -> CPU in that order.
// Calls explicit constructors when enabled via STRIX_TINYASR_HAS_* macros, falling back
// to the runtime registry slot if present.
inline std::unique_ptr<TinyAsrBackend> select_tinyasr_backend(BackendKind kind = BackendKind::Auto) {
    if (kind == BackendKind::Auto) {
#if STRIX_TINYASR_HAS_HIP
        if (auto b = make_tinyasr_hip_backend()) return b;
#else
        if (auto f = detail::factory_slot(BackendKind::Hip)) return f();
#endif
#if STRIX_TINYASR_HAS_CUDA
        if (auto b = make_tinyasr_cuda_backend()) return b;
#else
        if (auto f = detail::factory_slot(BackendKind::Cuda)) return f();
#endif
#if STRIX_TINYASR_HAS_CPU
        return make_tinyasr_cpu_backend();
#else
        if (auto f = detail::factory_slot(BackendKind::Cpu)) return f();
        return nullptr;
#endif
    }
    if (kind == BackendKind::Hip) {
#if STRIX_TINYASR_HAS_HIP
        return make_tinyasr_hip_backend();
#else
        if (auto f = detail::factory_slot(BackendKind::Hip)) return f();
        return nullptr;
#endif
    }
    if (kind == BackendKind::Cuda) {
#if STRIX_TINYASR_HAS_CUDA
        return make_tinyasr_cuda_backend();
#else
        if (auto f = detail::factory_slot(BackendKind::Cuda)) return f();
        return nullptr;
#endif
    }
    if (kind == BackendKind::Cpu) {
#if STRIX_TINYASR_HAS_CPU
        return make_tinyasr_cpu_backend();
#else
        if (auto f = detail::factory_slot(BackendKind::Cpu)) return f();
        return nullptr;
#endif
    }
    return nullptr;
}

}  // namespace strix::tinyasr
