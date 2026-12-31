#include "strix/tinyasr/backend.hpp"
#include "strix/tinyasr/zipformer_device.cuh"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace strix::tinyasr {

namespace {

inline Status hip_status(hipError_t err, const char* context) {
    if (err == hipSuccess) return Status::success();
    std::string msg = context ? context : "HIP error";
    msg += ": ";
    msg += hipGetErrorString(err);
    return Status::error(std::move(msg));
}

inline void hip_buffer_deleter(void* ptr, void* /*ctx*/) {
    if (ptr) {
        (void)hipFree(ptr);
    }
}

inline hipStream_t to_hip_stream(void* s) noexcept {
    return reinterpret_cast<hipStream_t>(s);
}

constexpr std::uint32_t kLinearTileM = 8U;
constexpr std::uint32_t kJoinerTileM = 4U;

}  // namespace

// -----------------------------------------------------------------------------
// Public kernel launchers (thin wrappers over zipformer_device.cuh, Wave32)
// -----------------------------------------------------------------------------
Status tinyasr_int4_gemv_gemm_hip(const float*        x,
                                  const std::uint8_t* w_packed,
                                  const void*         scales,
                                  const float*        zeros,
                                  const float*        bias,
                                  void*               y_out,
                                  std::uint32_t       M,
                                  std::uint32_t       N,
                                  std::uint32_t       K,
                                  std::uint32_t       group_size,
                                  const LaunchConfig& cfg) {
    if (!x || !w_packed || !scales || !y_out) {
        return Status::error("tinyasr_int4_gemv_gemm_hip: null pointer argument");
    }
    if (M == 0 || N == 0 || K == 0 || group_size == 0) {
        return Status::error("tinyasr_int4_gemv_gemm_hip: zero dimension or group_size");
    }
    const dim3 block(128, 1, 1);
    const dim3 grid((N + 3U) / 4U, (M + kLinearTileM - 1U) / kLinearTileM, 1);
    const hipStream_t stream = to_hip_stream(cfg.stream);
    if (cfg.fp16_output && cfg.fp16_scales) {
        device::linear_int4_tiled_kernel<true, true, kLinearTileM><<<grid, block, 0, stream>>>(
            x, w_packed, scales, zeros, bias, y_out, M, N, K, group_size);
    } else if (cfg.fp16_output) {
        device::linear_int4_tiled_kernel<true, false, kLinearTileM><<<grid, block, 0, stream>>>(
            x, w_packed, scales, zeros, bias, y_out, M, N, K, group_size);
    } else if (cfg.fp16_scales) {
        device::linear_int4_tiled_kernel<false, true, kLinearTileM><<<grid, block, 0, stream>>>(
            x, w_packed, scales, zeros, bias, y_out, M, N, K, group_size);
    } else {
        device::linear_int4_tiled_kernel<false, false, kLinearTileM><<<grid, block, 0, stream>>>(
            x, w_packed, scales, zeros, bias, y_out, M, N, K, group_size);
    }
    return hip_status(hipGetLastError(), "tinyasr_int4_gemv_gemm_hip");
}

Status tinyasr_bias_norm_hip(const float*        x,
                             const float*        bias,
                             float               log_scale,
                             float*              y,
                             std::uint32_t       T,
                             std::uint32_t       C,
                             float               eps,
                             const LaunchConfig& cfg) {
    if (!x || !bias || !y) {
        return Status::error("tinyasr_bias_norm_hip: null pointer argument");
    }
    if (T == 0 || C == 0) {
        return Status::error("tinyasr_bias_norm_hip: zero dimension");
    }
    const float scale_gain = std::exp(log_scale);
    const dim3 block(256, 1, 1);
    const dim3 grid(T, 1, 1);
    device::bias_norm_kernel<<<grid, block, 0, to_hip_stream(cfg.stream)>>>(
        x, bias, y, T, C, scale_gain, eps);
    return hip_status(hipGetLastError(), "tinyasr_bias_norm_hip");
}

Status tinyasr_dwconv1d_causal_chunkwise_hip(const float*        x,
                                             const float*        causal_weight,
                                             const float*        chunkwise_weight,
                                             const float*        chunkwise_scale,
                                             const float*        bias,
                                             const std::uint32_t* valid_lens,
                                             float*              y,
                                             std::uint32_t       B,
                                             std::uint32_t       T,
                                             std::uint32_t       C,
                                             std::uint32_t       k_causal,
                                             std::uint32_t       k_chunk,
                                             ActivationKind      act,
                                             const LaunchConfig& cfg) {
    if (!x || !causal_weight || !y) {
        return Status::error("tinyasr_dwconv1d_causal_chunkwise_hip: null pointer argument");
    }
    if (B == 0 || T == 0 || C == 0) {
        return Status::error("tinyasr_dwconv1d_causal_chunkwise_hip: zero dimension");
    }
    const dim3 block(256, 1, 1);
    const dim3 grid((C + 255U) / 256U, T, B);
    device::dwconv1d_causal_chunkwise_kernel<<<grid, block, 0, to_hip_stream(cfg.stream)>>>(
        x, causal_weight, chunkwise_weight, chunkwise_scale, bias, valid_lens, y,
        B, T, C, k_causal, k_chunk, static_cast<std::uint32_t>(act));
    return hip_status(hipGetLastError(), "tinyasr_dwconv1d_causal_chunkwise_hip");
}

Status tinyasr_dwconv1d_silu_hip(const float*        x,
                                 const float*        weight,
                                 const float*        bias,
                                 float*              y,
                                 std::uint32_t       T,
                                 std::uint32_t       C,
                                 std::uint32_t       kernel_size,
                                 bool                causal,
                                 const LaunchConfig& cfg) {
    return tinyasr_dwconv1d_causal_chunkwise_hip(
        x,
        causal ? weight : weight,
        causal ? nullptr : weight,
        nullptr,
        bias,
        nullptr,
        y,
        1U, T, C,
        causal ? kernel_size : 0U,
        causal ? 0U : kernel_size,
        ActivationKind::Silu,
        cfg);
}

Status tinyasr_attn_weights_hip(const float*         q,
                                const float*         k,
                                const float*         pos_bias,
                                const std::uint32_t* valid_lens,
                                float*               attn_w,
                                std::uint32_t        B,
                                std::uint32_t        H,
                                std::uint32_t        T,
                                std::uint32_t        S,
                                std::uint32_t        qk_dim,
                                float                scale,
                                bool                 pos_bias_batched,
                                const LaunchConfig&  cfg) {
    if (!q || !k || !attn_w) {
        return Status::error("tinyasr_attn_weights_hip: null pointer argument");
    }
    if (B == 0 || H == 0 || T == 0 || S == 0 || qk_dim == 0) {
        return Status::error("tinyasr_attn_weights_hip: zero dimension");
    }
    const dim3 block(128, 1, 1);
    const dim3 grid((T + 3U) / 4U, H, B);
    device::attn_weights_kernel<<<grid, block, 0, to_hip_stream(cfg.stream)>>>(
        q, k, pos_bias, valid_lens, attn_w, B, H, T, S, qk_dim, scale, pos_bias_batched ? 1U : 0U);
    return hip_status(hipGetLastError(), "tinyasr_attn_weights_hip");
}

Status tinyasr_attn_apply_hip(const float*        attn_w,
                              const float*        v,
                              float*              out,
                              std::uint32_t       B,
                              std::uint32_t       H,
                              std::uint32_t       T,
                              std::uint32_t       S,
                              std::uint32_t       v_dim,
                              std::uint32_t       head_offset,
                              std::uint32_t       active_heads,
                              const LaunchConfig& cfg) {
    if (!attn_w || !v || !out) {
        return Status::error("tinyasr_attn_apply_hip: null pointer argument");
    }
    const std::uint32_t n_heads = (active_heads == 0U) ? (H - head_offset) : active_heads;
    if (B == 0 || H == 0 || T == 0 || S == 0 || v_dim == 0 || n_heads == 0 || head_offset + n_heads > H) {
        return Status::error("tinyasr_attn_apply_hip: invalid dimensions");
    }
    const dim3 block(128, 1, 1);
    const dim3 grid((T + 3U) / 4U, n_heads, B);
    device::attn_apply_kernel<<<grid, block, 0, to_hip_stream(cfg.stream)>>>(
        attn_w, v, out, B, H, T, S, v_dim, head_offset, n_heads);
    return hip_status(hipGetLastError(), "tinyasr_attn_apply_hip");
}

Status tinyasr_joiner_tanh_proj_hip(const float*        enc,
                                    const float*        pred,
                                    const float*        w_proj,
                                    const float*        b_proj,
                                    float*              logits,
                                    std::uint32_t       M,
                                    std::uint32_t       D,
                                    std::uint32_t       V,
                                    const LaunchConfig& cfg) {
    if (!enc || !pred || !w_proj || !logits) {
        return Status::error("tinyasr_joiner_tanh_proj_hip: null pointer argument");
    }
    if (M == 0 || D == 0 || V == 0) {
        return Status::error("tinyasr_joiner_tanh_proj_hip: zero dimension");
    }
    const dim3 block(128, 1, 1);
    const dim3 grid((V + 3U) / 4U, (M + kJoinerTileM - 1U) / kJoinerTileM, 1);
    device::joiner_tanh_proj_tiled_kernel<kJoinerTileM><<<grid, block, 0, to_hip_stream(cfg.stream)>>>(
        enc, pred, w_proj, b_proj, logits, M, D, V);
    return hip_status(hipGetLastError(), "tinyasr_joiner_tanh_proj_hip");
}

// -----------------------------------------------------------------------------
// TinyAsrHipBackend host wrapper (gfx1151 Wave32)
// -----------------------------------------------------------------------------
class TinyAsrHipBackend final : public TinyAsrBackend {
public:
    BackendKind kind() const noexcept override { return BackendKind::Hip; }
    const char* name() const noexcept override { return "tinyasr-hip"; }
    const char* arch() const noexcept override { return "gfx1151-wave32"; }

    Status allocate(std::size_t bytes, DeviceBuffer& out) override {
        out.reset();
        if (bytes == 0) {
            return Status::success();
        }
        void* ptr = nullptr;
        const hipError_t err = hipMalloc(&ptr, bytes);
        if (err != hipSuccess) {
            return hip_status(err, "hipMalloc");
        }
        out = DeviceBuffer(ptr, bytes, BackendKind::Hip, &hip_buffer_deleter, nullptr);
        return Status::success();
    }

    Status upload(const void* host_src, DeviceBuffer& dst,
                  std::size_t bytes, std::size_t dst_offset) override {
        if (!host_src || !dst.valid()) {
            return Status::error("TinyAsrHipBackend::upload: null buffer");
        }
        if (dst_offset + bytes > dst.bytes) {
            return Status::error("TinyAsrHipBackend::upload: destination overflow");
        }
        auto* dst_ptr = static_cast<std::uint8_t*>(dst.data) + dst_offset;
        return hip_status(hipMemcpy(dst_ptr, host_src, bytes, hipMemcpyHostToDevice),
                          "hipMemcpy(H2D)");
    }

    Status download(const DeviceBuffer& src, void* host_dst,
                    std::size_t bytes, std::size_t src_offset) override {
        if (!src.valid() || !host_dst) {
            return Status::error("TinyAsrHipBackend::download: null buffer");
        }
        if (src_offset + bytes > src.bytes) {
            return Status::error("TinyAsrHipBackend::download: source overflow");
        }
        const auto* src_ptr = static_cast<const std::uint8_t*>(src.data) + src_offset;
        return hip_status(hipMemcpy(host_dst, src_ptr, bytes, hipMemcpyDeviceToHost),
                          "hipMemcpy(D2H)");
    }

    Status synchronize(void* stream) override {
        if (stream) {
            return hip_status(hipStreamSynchronize(to_hip_stream(stream)),
                              "hipStreamSynchronize");
        }
        return hip_status(hipDeviceSynchronize(), "hipDeviceSynchronize");
    }

    Status linear_fp32(const DeviceBuffer& x,
                       const DeviceBuffer& w,
                       const DeviceBuffer* bias,
                       DeviceBuffer&       y,
                       std::uint32_t       M,
                       std::uint32_t       N,
                       std::uint32_t       K,
                       const LaunchConfig& cfg) override {
        if (!x.valid() || !w.valid() || !y.valid()) {
            return Status::error("TinyAsrHipBackend::linear_fp32: invalid buffer");
        }
        if (M == 0 || N == 0 || K == 0) {
            return Status::error("TinyAsrHipBackend::linear_fp32: zero dimension");
        }
        const dim3 block(128, 1, 1);
        const dim3 grid((N + 3U) / 4U, (M + kLinearTileM - 1U) / kLinearTileM, 1);
        device::linear_fp32_tiled_kernel<kLinearTileM><<<grid, block, 0, to_hip_stream(cfg.stream)>>>(
            x.as<float>(), w.as<float>(), bias ? bias->as<float>() : nullptr,
            y.as<float>(), M, N, K);
        return hip_status(hipGetLastError(), "tinyasr_linear_fp32_hip");
    }

    Status linear_int4(const DeviceBuffer& x,
                       const DeviceBuffer& w_packed,
                       const DeviceBuffer& scales,
                       const DeviceBuffer* zeros,
                       const DeviceBuffer* bias,
                       DeviceBuffer&       y,
                       std::uint32_t       M,
                       std::uint32_t       N,
                       std::uint32_t       K,
                       std::uint32_t       group_size,
                       const LaunchConfig& cfg) override {
        return tinyasr_int4_gemv_gemm_hip(
            x.as<float>(),
            w_packed.as<std::uint8_t>(),
            scales.data,
            zeros ? zeros->as<float>() : nullptr,
            bias ? bias->as<float>() : nullptr,
            y.data,
            M, N, K, group_size, cfg);
    }

    Status bias_norm(const DeviceBuffer& x,
                     const DeviceBuffer& bias,
                     float               log_scale,
                     DeviceBuffer&       y,
                     std::uint32_t       T,
                     std::uint32_t       C,
                     float               eps,
                     const LaunchConfig& cfg) override {
        return tinyasr_bias_norm_hip(
            x.as<float>(), bias.as<float>(), log_scale, y.as<float>(), T, C, eps, cfg);
    }

    Status dwconv1d_silu(const DeviceBuffer& x,
                         const DeviceBuffer& weight,
                         const DeviceBuffer* bias,
                         DeviceBuffer&       y,
                         std::uint32_t       T,
                         std::uint32_t       C,
                         std::uint32_t       kernel_size,
                         bool                causal,
                         const LaunchConfig& cfg) override {
        return tinyasr_dwconv1d_silu_hip(
            x.as<float>(), weight.as<float>(), bias ? bias->as<float>() : nullptr,
            y.as<float>(), T, C, kernel_size, causal, cfg);
    }

    Status dwconv1d_causal_chunkwise(const DeviceBuffer& x,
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
                                     ActivationKind      act,
                                     const LaunchConfig& cfg) override {
        return tinyasr_dwconv1d_causal_chunkwise_hip(
            x.as<float>(),
            causal_weight.as<float>(),
            chunkwise_weight ? chunkwise_weight->as<float>() : nullptr,
            chunkwise_scale ? chunkwise_scale->as<float>() : nullptr,
            bias ? bias->as<float>() : nullptr,
            valid_lens ? valid_lens->as<std::uint32_t>() : nullptr,
            y.as<float>(),
            B, T, C, k_causal, k_chunk, act, cfg);
    }

    Status activation(const DeviceBuffer& x,
                      DeviceBuffer&       y,
                      std::size_t         n,
                      ActivationKind      act,
                      const LaunchConfig& cfg) override {
        if (!x.valid() || !y.valid()) {
            return Status::error("TinyAsrHipBackend::activation: invalid buffer");
        }
        if (n == 0) return Status::success();
        const std::uint32_t block = 256;
        const std::uint32_t grid  = static_cast<std::uint32_t>((n + block - 1U) / block);
        device::activation_kernel<<<grid, block, 0, to_hip_stream(cfg.stream)>>>(
            x.as<float>(), y.as<float>(), n, static_cast<std::uint32_t>(act));
        return hip_status(hipGetLastError(), "tinyasr_activation_hip");
    }

    Status attn_weights(const DeviceBuffer& q,
                        const DeviceBuffer& k,
                        const DeviceBuffer* pos_bias,
                        const DeviceBuffer* valid_lens,
                        DeviceBuffer&       attn_w,
                        std::uint32_t       B,
                        std::uint32_t       H,
                        std::uint32_t       T,
                        std::uint32_t       S,
                        std::uint32_t       qk_dim,
                        float               scale,
                        bool                pos_bias_batched,
                        const LaunchConfig& cfg) override {
        return tinyasr_attn_weights_hip(
            q.as<float>(), k.as<float>(),
            pos_bias ? pos_bias->as<float>() : nullptr,
            valid_lens ? valid_lens->as<std::uint32_t>() : nullptr,
            attn_w.as<float>(),
            B, H, T, S, qk_dim, scale, pos_bias_batched, cfg);
    }

    Status attn_apply(const DeviceBuffer& attn_w,
                      const DeviceBuffer& v,
                      DeviceBuffer&       out,
                      std::uint32_t       B,
                      std::uint32_t       H,
                      std::uint32_t       T,
                      std::uint32_t       S,
                      std::uint32_t       v_dim,
                      std::uint32_t       head_offset,
                      std::uint32_t       active_heads,
                      const LaunchConfig& cfg) override {
        return tinyasr_attn_apply_hip(
            attn_w.as<float>(), v.as<float>(), out.as<float>(),
            B, H, T, S, v_dim, head_offset, active_heads, cfg);
    }

    Status mha_rel_bias(const DeviceBuffer& q,
                        const DeviceBuffer& k,
                        const DeviceBuffer& v,
                        const DeviceBuffer* rel_pos_bias,
                        DeviceBuffer&       out,
                        std::uint32_t       T,
                        std::uint32_t       num_heads,
                        std::uint32_t       head_dim,
                        float               scale,
                        const LaunchConfig& cfg) override {
        DeviceBuffer tmp;
        auto st = allocate(static_cast<std::size_t>(num_heads) * T * T * sizeof(float), tmp);
        if (!st) return st;
        st = attn_weights(q, k, rel_pos_bias, nullptr, tmp, 1U, num_heads, T, T, head_dim, scale, false, cfg);
        if (!st) return st;
        return attn_apply(tmp, v, out, 1U, num_heads, T, T, head_dim, 0U, num_heads, cfg);
    }

    Status joiner_tanh_proj(const DeviceBuffer& enc,
                            const DeviceBuffer& pred,
                            const DeviceBuffer& w_proj,
                            const DeviceBuffer* b_proj,
                            DeviceBuffer&       logits,
                            std::uint32_t       M,
                            std::uint32_t       D,
                            std::uint32_t       V,
                            const LaunchConfig& cfg) override {
        return tinyasr_joiner_tanh_proj_hip(
            enc.as<float>(), pred.as<float>(), w_proj.as<float>(),
            b_proj ? b_proj->as<float>() : nullptr,
            logits.as<float>(), M, D, V, cfg);
    }
};

std::unique_ptr<TinyAsrBackend> make_tinyasr_hip_backend() {
    return std::make_unique<TinyAsrHipBackend>();
}

namespace {
struct HipBackendRegistrar {
    HipBackendRegistrar() {
        register_tinyasr_backend(BackendKind::Hip, &make_tinyasr_hip_backend);
    }
};
const HipBackendRegistrar kHipBackendRegistrar{};
}  // namespace

}  // namespace strix::tinyasr
