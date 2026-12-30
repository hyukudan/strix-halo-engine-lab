#include "strix/tinyasr/backend.hpp"
#include "strix/core/warp_reduce_inline.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace strix::tinyasr {

namespace {

inline Status cuda_status(cudaError_t err, const char* context) {
    if (err == cudaSuccess) return Status::success();
    std::string msg = context ? context : "CUDA error";
    msg += ": ";
    msg += cudaGetErrorString(err);
    return Status::error(std::move(msg));
}

inline void cuda_buffer_deleter(void* ptr, void* /*ctx*/) {
    if (ptr) {
        (void)cudaFree(ptr);
    }
}

inline cudaStream_t to_cuda_stream(void* s) noexcept {
    return reinterpret_cast<cudaStream_t>(s);
}

__device__ __forceinline__ float eval_activation(float x, std::uint32_t act) {
    if (act == static_cast<std::uint32_t>(ActivationKind::SwooshR)) {
        // log(1 + exp(x - 1)) - 0.08 * x - 0.313261687
        const float z = x - 1.0f;
        const float softplus = (z > 20.0f) ? z : log1pf(expf(z));
        return softplus - 0.08f * x - 0.313261687f;
    }
    if (act == static_cast<std::uint32_t>(ActivationKind::SwooshL)) {
        // log(1 + exp(x - 4)) - 0.08 * x - 0.035
        const float z = x - 4.0f;
        const float softplus = (z > 20.0f) ? z : log1pf(expf(z));
        return softplus - 0.08f * x - 0.035f;
    }
    // SiLU: x * sigmoid(x)
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float dequant_nibble(std::uint8_t nibble,
                                                std::size_t  g_idx,
                                                const float* scales,
                                                const float* zeros) {
    const float q = static_cast<float>(nibble & 0x0FU);
    const float z = zeros ? zeros[g_idx] : 8.0f;
    return (q - z) * scales[g_idx];
}

// -----------------------------------------------------------------------------
// Kernel 1: INT4 packed weight -> FP32/FP16 linear (warp32 zero-spill design)
//   Grid:  (ceil(N / 4), M)
//   Block: (128, 1, 1) -> 4 warps of 32 lanes, one warp per output column n.
// -----------------------------------------------------------------------------
template <bool Fp16Out>
__global__ __launch_bounds__(128, 8)
void tinyasr_int4_gemv_gemm_cuda_kernel(const float* __restrict__        x,
                                        const std::uint8_t* __restrict__ w_packed,
                                        const float* __restrict__        scales,
                                        const float* __restrict__        zeros,
                                        const float* __restrict__        bias,
                                        void* __restrict__               y_out,
                                        std::uint32_t                    M,
                                        std::uint32_t                    N,
                                        std::uint32_t                    K,
                                        std::uint32_t                    group_size) {
    const std::uint32_t warp_id = threadIdx.x >> 5;
    const std::uint32_t lane    = threadIdx.x & 31U;
    const std::uint32_t n       = blockIdx.x * 4U + warp_id;
    const std::uint32_t m       = blockIdx.y;
    if (m >= M || n >= N) return;

    const std::uint32_t packed_cols = (K + 1U) >> 1;
    const std::uint32_t num_groups  = (K + group_size - 1U) / group_size;

    const float*        x_row = x + static_cast<std::size_t>(m) * K;
    const std::uint8_t* w_row = w_packed + static_cast<std::size_t>(n) * packed_cols;
    const std::size_t   s_off = static_cast<std::size_t>(n) * num_groups;

    float acc = 0.0f;
    for (std::uint32_t p = lane; p < packed_cols; p += 32U) {
        const std::uint8_t byte = w_row[p];
        const std::uint32_t k0  = p << 1;
        const std::uint32_t g0  = k0 / group_size;
        const float w0 = dequant_nibble(byte & 0x0FU, s_off + g0, scales, zeros);
        acc = fmaf(x_row[k0], w0, acc);

        const std::uint32_t k1 = k0 + 1U;
        if (k1 < K) {
            const std::uint32_t g1 = k1 / group_size;
            const float w1 = dequant_nibble(byte >> 4, s_off + g1, scales, zeros);
            acc = fmaf(x_row[k1], w1, acc);
        }
    }

    acc = strix::core::warp_sum32(acc);
    if (lane == 0U) {
        if (bias) acc += bias[n];
        const std::size_t out_idx = static_cast<std::size_t>(m) * N + n;
        if constexpr (Fp16Out) {
            static_cast<__half*>(y_out)[out_idx] = __float2half(acc);
        } else {
            static_cast<float*>(y_out)[out_idx] = acc;
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: FP32 linear (warp32 reduction, zero-spill)
//   Grid:  (ceil(N / 4), M)
//   Block: (128, 1, 1)
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(128, 8)
void tinyasr_linear_fp32_cuda_kernel(const float* __restrict__ x,
                                     const float* __restrict__ w,
                                     const float* __restrict__ bias,
                                     float* __restrict__       y,
                                     std::uint32_t             M,
                                     std::uint32_t             N,
                                     std::uint32_t             K) {
    const std::uint32_t warp_id = threadIdx.x >> 5;
    const std::uint32_t lane    = threadIdx.x & 31U;
    const std::uint32_t n       = blockIdx.x * 4U + warp_id;
    const std::uint32_t m       = blockIdx.y;
    if (m >= M || n >= N) return;

    const float* x_row = x + static_cast<std::size_t>(m) * K;
    const float* w_row = w + static_cast<std::size_t>(n) * K;

    float acc = 0.0f;
    for (std::uint32_t k = lane; k < K; k += 32U) {
        acc = fmaf(x_row[k], w_row[k], acc);
    }

    acc = strix::core::warp_sum32(acc);
    if (lane == 0U) {
        if (bias) acc += bias[n];
        y[static_cast<std::size_t>(m) * N + n] = acc;
    }
}

// -----------------------------------------------------------------------------
// Kernel 3: Zipformer2 BiasNorm (one block per frame t)
//   y[t, c] = x[t, c] * exp(log_scale) / sqrt(mean_c((x[t, c] - bias[c])^2) + eps)
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void tinyasr_bias_norm_cuda_kernel(const float* __restrict__ x,
                                   const float* __restrict__ bias,
                                   float* __restrict__       y,
                                   std::uint32_t             T,
                                   std::uint32_t             C,
                                   float                     scale_gain,
                                   float                     eps) {
    __shared__ float smem[32];
    const std::uint32_t t = blockIdx.x;
    if (t >= T) return;

    const float* x_row = x + static_cast<std::size_t>(t) * C;
    float*       y_row = y + static_cast<std::size_t>(t) * C;

    float sq_sum = 0.0f;
    for (std::uint32_t c = threadIdx.x; c < C; c += blockDim.x) {
        const float d = x_row[c] - bias[c];
        sq_sum = fmaf(d, d, sq_sum);
    }
    const float mean_sq = strix::core::block_sum(sq_sum, smem) / static_cast<float>(C);
    const float factor  = scale_gain * rsqrtf(mean_sq + eps);

    for (std::uint32_t c = threadIdx.x; c < C; c += blockDim.x) {
        y_row[c] = x_row[c] * factor;
    }
}

// -----------------------------------------------------------------------------
// Kernel 4: Depthwise Conv1d over [T, C] + optional bias + SiLU
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void tinyasr_dwconv1d_silu_cuda_kernel(const float* __restrict__ x,
                                       const float* __restrict__ weight,
                                       const float* __restrict__ bias,
                                       float* __restrict__       y,
                                       std::uint32_t             T,
                                       std::uint32_t             C,
                                       std::uint32_t             kernel_size,
                                       std::uint32_t             causal) {
    const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t t = blockIdx.y;
    if (t >= T || c >= C) return;

    const std::int32_t pad_left = causal
        ? static_cast<std::int32_t>(kernel_size - 1U)
        : static_cast<std::int32_t>(kernel_size / 2U);

    const float* w_ch = weight + static_cast<std::size_t>(c) * kernel_size;
    float acc = bias ? bias[c] : 0.0f;

    for (std::uint32_t k = 0; k < kernel_size; ++k) {
        const std::int32_t src_t = static_cast<std::int32_t>(t) - pad_left + static_cast<std::int32_t>(k);
        if (src_t >= 0 && static_cast<std::uint32_t>(src_t) < T) {
            acc = fmaf(x[static_cast<std::size_t>(src_t) * C + c], w_ch[k], acc);
        }
    }

    y[static_cast<std::size_t>(t) * C + c] = acc / (1.0f + expf(-acc));
}

// -----------------------------------------------------------------------------
// Kernel 5: Elementwise activation (SiLU / SwooshR / SwooshL)
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void tinyasr_activation_cuda_kernel(const float* __restrict__ x,
                                    float* __restrict__       y,
                                    std::size_t               n,
                                    std::uint32_t             act) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    y[idx] = eval_activation(x[idx], act);
}

// -----------------------------------------------------------------------------
// Kernel 6: MHA with relative position bias (one warp per query position q_t)
//   Grid:  (ceil(T / 4), num_heads)
//   Block: (128, 1, 1) -> 4 warps of 32 lanes
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(128, 4)
void tinyasr_mha_rel_bias_cuda_kernel(const float* __restrict__ q,
                                      const float* __restrict__ k,
                                      const float* __restrict__ v,
                                      const float* __restrict__ rel_pos_bias,
                                      float* __restrict__       out,
                                      std::uint32_t             T,
                                      std::uint32_t             num_heads,
                                      std::uint32_t             head_dim,
                                      float                     scale) {
    const std::uint32_t warp_id = threadIdx.x >> 5;
    const std::uint32_t lane    = threadIdx.x & 31U;
    const std::uint32_t qt      = blockIdx.x * 4U + warp_id;
    const std::uint32_t h       = blockIdx.y;
    if (qt >= T || h >= num_heads) return;

    const std::uint32_t stride   = num_heads * head_dim;
    const std::uint32_t head_off = h * head_dim;
    const float*        q_ptr    = q + static_cast<std::size_t>(qt) * stride + head_off;
    const float*        bias_row = rel_pos_bias
        ? (rel_pos_bias + (static_cast<std::size_t>(h) * T + qt) * T)
        : nullptr;

    // Pass 1: find max score for numerical stability.
    float max_score = -INFINITY;
    for (std::uint32_t kt = 0; kt < T; ++kt) {
        const float* k_ptr = k + static_cast<std::size_t>(kt) * stride + head_off;
        float dot = 0.0f;
        for (std::uint32_t d = lane; d < head_dim; d += 32U) {
            dot = fmaf(q_ptr[d], k_ptr[d], dot);
        }
        dot = strix::core::warp_sum32(dot) * scale;
        if (bias_row) dot += bias_row[kt];
        if (dot > max_score) max_score = dot;
    }

    // Pass 2: compute softmax weights and accumulate V.
    float denom = 0.0f;
    for (std::uint32_t d = lane; d < head_dim; d += 32U) {
        out[static_cast<std::size_t>(qt) * stride + head_off + d] = 0.0f;
    }

    for (std::uint32_t kt = 0; kt < T; ++kt) {
        const float* k_ptr = k + static_cast<std::size_t>(kt) * stride + head_off;
        float dot = 0.0f;
        for (std::uint32_t d = lane; d < head_dim; d += 32U) {
            dot = fmaf(q_ptr[d], k_ptr[d], dot);
        }
        dot = strix::core::warp_sum32(dot) * scale;
        if (bias_row) dot += bias_row[kt];
        const float w = expf(dot - max_score);
        denom += w;

        const float* v_ptr = v + static_cast<std::size_t>(kt) * stride + head_off;
        float*       o_ptr = out + static_cast<std::size_t>(qt) * stride + head_off;
        for (std::uint32_t d = lane; d < head_dim; d += 32U) {
            o_ptr[d] = fmaf(w, v_ptr[d], o_ptr[d]);
        }
    }

    const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    float* o_ptr = out + static_cast<std::size_t>(qt) * stride + head_off;
    for (std::uint32_t d = lane; d < head_dim; d += 32U) {
        o_ptr[d] *= inv_denom;
    }
}

// -----------------------------------------------------------------------------
// Kernel 7: Fused transducer joiner: tanh(enc + pred) @ W_proj^T + b_proj
//   Grid:  (ceil(V / 4), M)
//   Block: (128, 1, 1) -> 4 warps of 32 lanes
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(128, 8)
void tinyasr_joiner_tanh_proj_cuda_kernel(const float* __restrict__ enc,
                                          const float* __restrict__ pred,
                                          const float* __restrict__ w_proj,
                                          const float* __restrict__ b_proj,
                                          float* __restrict__       logits,
                                          std::uint32_t             M,
                                          std::uint32_t             D,
                                          std::uint32_t             V) {
    const std::uint32_t warp_id = threadIdx.x >> 5;
    const std::uint32_t lane    = threadIdx.x & 31U;
    const std::uint32_t v       = blockIdx.x * 4U + warp_id;
    const std::uint32_t m       = blockIdx.y;
    if (m >= M || v >= V) return;

    const float* e_row = enc + static_cast<std::size_t>(m) * D;
    const float* p_row = pred + static_cast<std::size_t>(m) * D;
    const float* w_row = w_proj + static_cast<std::size_t>(v) * D;

    float acc = 0.0f;
    for (std::uint32_t d = lane; d < D; d += 32U) {
        const float h = tanhf(e_row[d] + p_row[d]);
        acc = fmaf(h, w_row[d], acc);
    }

    acc = strix::core::warp_sum32(acc);
    if (lane == 0U) {
        if (b_proj) acc += b_proj[v];
        logits[static_cast<std::size_t>(m) * V + v] = acc;
    }
}

}  // namespace

// -----------------------------------------------------------------------------
// Public kernel launchers (matched 1-to-1 with HIP backend)
// -----------------------------------------------------------------------------
Status tinyasr_int4_gemv_gemm_cuda(const float*        x,
                                   const std::uint8_t* w_packed,
                                   const float*        scales,
                                   const float*        zeros,
                                   const float*        bias,
                                   void*               y_out,
                                   std::uint32_t       M,
                                   std::uint32_t       N,
                                   std::uint32_t       K,
                                   std::uint32_t       group_size,
                                   const LaunchConfig& cfg) {
    if (!x || !w_packed || !scales || !y_out) {
        return Status::error("tinyasr_int4_gemv_gemm_cuda: null pointer argument");
    }
    if (M == 0 || N == 0 || K == 0 || group_size == 0) {
        return Status::error("tinyasr_int4_gemv_gemm_cuda: zero dimension or group_size");
    }
    const dim3 block(128, 1, 1);
    const dim3 grid((N + 3U) / 4U, M, 1);
    const cudaStream_t stream = to_cuda_stream(cfg.stream);
    if (cfg.fp16_output) {
        tinyasr_int4_gemv_gemm_cuda_kernel<true><<<grid, block, 0, stream>>>(
            x, w_packed, scales, zeros, bias, y_out, M, N, K, group_size);
    } else {
        tinyasr_int4_gemv_gemm_cuda_kernel<false><<<grid, block, 0, stream>>>(
            x, w_packed, scales, zeros, bias, y_out, M, N, K, group_size);
    }
    return cuda_status(cudaGetLastError(), "tinyasr_int4_gemv_gemm_cuda");
}

Status tinyasr_bias_norm_cuda(const float*        x,
                              const float*        bias,
                              float               log_scale,
                              float*              y,
                              std::uint32_t       T,
                              std::uint32_t       C,
                              float               eps,
                              const LaunchConfig& cfg) {
    if (!x || !bias || !y) {
        return Status::error("tinyasr_bias_norm_cuda: null pointer argument");
    }
    if (T == 0 || C == 0) {
        return Status::error("tinyasr_bias_norm_cuda: zero dimension");
    }
    const float scale_gain = std::exp(log_scale);
    const dim3 block(256, 1, 1);
    const dim3 grid(T, 1, 1);
    tinyasr_bias_norm_cuda_kernel<<<grid, block, 0, to_cuda_stream(cfg.stream)>>>(
        x, bias, y, T, C, scale_gain, eps);
    return cuda_status(cudaGetLastError(), "tinyasr_bias_norm_cuda");
}

Status tinyasr_dwconv1d_silu_cuda(const float*        x,
                                  const float*        weight,
                                  const float*        bias,
                                  float*              y,
                                  std::uint32_t       T,
                                  std::uint32_t       C,
                                  std::uint32_t       kernel_size,
                                  bool                causal,
                                  const LaunchConfig& cfg) {
    if (!x || !weight || !y) {
        return Status::error("tinyasr_dwconv1d_silu_cuda: null pointer argument");
    }
    if (T == 0 || C == 0 || kernel_size == 0) {
        return Status::error("tinyasr_dwconv1d_silu_cuda: zero dimension or kernel_size");
    }
    const dim3 block(256, 1, 1);
    const dim3 grid((C + 255U) / 256U, T, 1);
    tinyasr_dwconv1d_silu_cuda_kernel<<<grid, block, 0, to_cuda_stream(cfg.stream)>>>(
        x, weight, bias, y, T, C, kernel_size, causal ? 1U : 0U);
    return cuda_status(cudaGetLastError(), "tinyasr_dwconv1d_silu_cuda");
}

Status tinyasr_joiner_tanh_proj_cuda(const float*        enc,
                                     const float*        pred,
                                     const float*        w_proj,
                                     const float*        b_proj,
                                     float*              logits,
                                     std::uint32_t       M,
                                     std::uint32_t       D,
                                     std::uint32_t       V,
                                     const LaunchConfig& cfg) {
    if (!enc || !pred || !w_proj || !logits) {
        return Status::error("tinyasr_joiner_tanh_proj_cuda: null pointer argument");
    }
    if (M == 0 || D == 0 || V == 0) {
        return Status::error("tinyasr_joiner_tanh_proj_cuda: zero dimension");
    }
    const dim3 block(128, 1, 1);
    const dim3 grid((V + 3U) / 4U, M, 1);
    tinyasr_joiner_tanh_proj_cuda_kernel<<<grid, block, 0, to_cuda_stream(cfg.stream)>>>(
        enc, pred, w_proj, b_proj, logits, M, D, V);
    return cuda_status(cudaGetLastError(), "tinyasr_joiner_tanh_proj_cuda");
}

// -----------------------------------------------------------------------------
// TinyAsrCudaBackend host wrapper
// -----------------------------------------------------------------------------
class TinyAsrCudaBackend final : public TinyAsrBackend {
public:
    BackendKind kind() const noexcept override { return BackendKind::Cuda; }
    const char* name() const noexcept override { return "tinyasr-cuda"; }
    const char* arch() const noexcept override { return "sm_120a-warp32"; }

    Status allocate(std::size_t bytes, DeviceBuffer& out) override {
        out.reset();
        if (bytes == 0) {
            return Status::success();
        }
        void* ptr = nullptr;
        const cudaError_t err = cudaMalloc(&ptr, bytes);
        if (err != cudaSuccess) {
            return cuda_status(err, "cudaMalloc");
        }
        out = DeviceBuffer(ptr, bytes, BackendKind::Cuda, &cuda_buffer_deleter, nullptr);
        return Status::success();
    }

    Status upload(const void* host_src, DeviceBuffer& dst,
                  std::size_t bytes, std::size_t dst_offset) override {
        if (!host_src || !dst.valid()) {
            return Status::error("TinyAsrCudaBackend::upload: null buffer");
        }
        if (dst_offset + bytes > dst.bytes) {
            return Status::error("TinyAsrCudaBackend::upload: destination overflow");
        }
        auto* dst_ptr = static_cast<std::uint8_t*>(dst.data) + dst_offset;
        return cuda_status(cudaMemcpy(dst_ptr, host_src, bytes, cudaMemcpyHostToDevice),
                           "cudaMemcpy(H2D)");
    }

    Status download(const DeviceBuffer& src, void* host_dst,
                    std::size_t bytes, std::size_t src_offset) override {
        if (!src.valid() || !host_dst) {
            return Status::error("TinyAsrCudaBackend::download: null buffer");
        }
        if (src_offset + bytes > src.bytes) {
            return Status::error("TinyAsrCudaBackend::download: source overflow");
        }
        const auto* src_ptr = static_cast<const std::uint8_t*>(src.data) + src_offset;
        return cuda_status(cudaMemcpy(host_dst, src_ptr, bytes, cudaMemcpyDeviceToHost),
                           "cudaMemcpy(D2H)");
    }

    Status synchronize(void* stream) override {
        if (stream) {
            return cuda_status(cudaStreamSynchronize(to_cuda_stream(stream)),
                               "cudaStreamSynchronize");
        }
        return cuda_status(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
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
            return Status::error("TinyAsrCudaBackend::linear_fp32: invalid buffer");
        }
        if (M == 0 || N == 0 || K == 0) {
            return Status::error("TinyAsrCudaBackend::linear_fp32: zero dimension");
        }
        const dim3 block(128, 1, 1);
        const dim3 grid((N + 3U) / 4U, M, 1);
        tinyasr_linear_fp32_cuda_kernel<<<grid, block, 0, to_cuda_stream(cfg.stream)>>>(
            x.as<float>(), w.as<float>(), bias ? bias->as<float>() : nullptr,
            y.as<float>(), M, N, K);
        return cuda_status(cudaGetLastError(), "tinyasr_linear_fp32_cuda");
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
        return tinyasr_int4_gemv_gemm_cuda(
            x.as<float>(),
            w_packed.as<std::uint8_t>(),
            scales.as<float>(),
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
        return tinyasr_bias_norm_cuda(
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
        return tinyasr_dwconv1d_silu_cuda(
            x.as<float>(), weight.as<float>(), bias ? bias->as<float>() : nullptr,
            y.as<float>(), T, C, kernel_size, causal, cfg);
    }

    Status activation(const DeviceBuffer& x,
                      DeviceBuffer&       y,
                      std::size_t         n,
                      ActivationKind      act,
                      const LaunchConfig& cfg) override {
        if (!x.valid() || !y.valid()) {
            return Status::error("TinyAsrCudaBackend::activation: invalid buffer");
        }
        if (n == 0) return Status::success();
        const std::uint32_t block = 256;
        const std::uint32_t grid  = static_cast<std::uint32_t>((n + block - 1U) / block);
        tinyasr_activation_cuda_kernel<<<grid, block, 0, to_cuda_stream(cfg.stream)>>>(
            x.as<float>(), y.as<float>(), n, static_cast<std::uint32_t>(act));
        return cuda_status(cudaGetLastError(), "tinyasr_activation_cuda");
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
        if (!q.valid() || !k.valid() || !v.valid() || !out.valid()) {
            return Status::error("TinyAsrCudaBackend::mha_rel_bias: invalid buffer");
        }
        if (T == 0 || num_heads == 0 || head_dim == 0) {
            return Status::error("TinyAsrCudaBackend::mha_rel_bias: zero dimension");
        }
        const dim3 block(128, 1, 1);
        const dim3 grid((T + 3U) / 4U, num_heads, 1);
        tinyasr_mha_rel_bias_cuda_kernel<<<grid, block, 0, to_cuda_stream(cfg.stream)>>>(
            q.as<float>(), k.as<float>(), v.as<float>(),
            rel_pos_bias ? rel_pos_bias->as<float>() : nullptr,
            out.as<float>(), T, num_heads, head_dim, scale);
        return cuda_status(cudaGetLastError(), "tinyasr_mha_rel_bias_cuda");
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
        return tinyasr_joiner_tanh_proj_cuda(
            enc.as<float>(), pred.as<float>(), w_proj.as<float>(),
            b_proj ? b_proj->as<float>() : nullptr,
            logits.as<float>(), M, D, V, cfg);
    }
};

std::unique_ptr<TinyAsrBackend> make_tinyasr_cuda_backend() {
    return std::make_unique<TinyAsrCudaBackend>();
}

namespace {
struct CudaBackendRegistrar {
    CudaBackendRegistrar() {
        register_tinyasr_backend(BackendKind::Cuda, &make_tinyasr_cuda_backend);
    }
};
const CudaBackendRegistrar kCudaBackendRegistrar{};
}  // namespace

}  // namespace strix::tinyasr
