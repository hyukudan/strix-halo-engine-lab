#include "engine_internal.cuh"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace strix::nemotron_cascade3::detail {
namespace {

__global__ void set_decode_scalars_kernel(std::uint32_t* __restrict__ d_tok, std::uint32_t tok,
                                          std::uint32_t* __restrict__ d_pos, std::uint32_t pos) {
    d_tok[0] = tok;
    d_pos[0] = pos;
}

__global__ void fp32_router_gemv_kernel(const float* __restrict__ weight, const float* __restrict__ x,
                                        float* __restrict__ y, std::uint32_t n_experts,
                                        std::uint32_t hidden) {
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t row = blockIdx.x * 4U + warp;
    if (row >= n_experts) return;

    const float* w_row = weight + static_cast<std::size_t>(row) * hidden;
    float acc = 0.0f;
    if ((hidden & 3U) == 0U) {
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const std::uint32_t chunks = hidden >> 2U;
        for (std::uint32_t c = lane; c < chunks; c += 32U) {
            const float4 wv = __ldg(w4 + c);
            const float4 xv = x4[c];
            acc = fmaf(wv.x, xv.x, acc);
            acc = fmaf(wv.y, xv.y, acc);
            acc = fmaf(wv.z, xv.z, acc);
            acc = fmaf(wv.w, xv.w, acc);
        }
    } else {
        for (std::uint32_t k = lane; k < hidden; k += 32U) {
            acc = fmaf(w_row[k], x[k], acc);
        }
    }
    acc = c3_warp_sum(acc);
    if (lane == 0U) y[row] = acc;
}

// Device-side MoE routed up_proj + relu2 for C=1 decode.
// Grid: ((moe_inter + 3) / 4, top_k), Block: 128 (4 warps, 1 output row per warp).
__global__ void moe_routed_up_relu2_decode_kernel(const __nv_bfloat16* __restrict__ experts_up,
                                                  const float* __restrict__ x,
                                                  const std::uint32_t* __restrict__ topk_ids,
                                                  float* __restrict__ act_out,
                                                  std::uint32_t moe_inter, std::uint32_t hidden) {
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t row = blockIdx.x * 4U + warp;
    const std::uint32_t slot = blockIdx.y;
    if (row >= moe_inter) return;

    const std::uint32_t expert = topk_ids[slot];
    const std::size_t expert_stride = static_cast<std::size_t>(moe_inter) * hidden;
    const __nv_bfloat16* w_row = experts_up + expert * expert_stride + static_cast<std::size_t>(row) * hidden;

    float acc = 0.0f;
    if ((hidden & 7U) == 0U) {
        const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
        const float4* x_vec = reinterpret_cast<const float4*>(x);
        const std::uint32_t chunks = hidden >> 3U;
        for (std::uint32_t c = lane; c < chunks; c += 32U) {
            const uint4 wq = __ldg(w_vec + c);
            const float4 x0 = x_vec[c * 2U + 0U];
            const float4 x1 = x_vec[c * 2U + 1U];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.w));
            acc = fmaf(f0.x, x0.x, acc);
            acc = fmaf(f0.y, x0.y, acc);
            acc = fmaf(f1.x, x0.z, acc);
            acc = fmaf(f1.y, x0.w, acc);
            acc = fmaf(f2.x, x1.x, acc);
            acc = fmaf(f2.y, x1.y, acc);
            acc = fmaf(f3.x, x1.z, acc);
            acc = fmaf(f3.y, x1.w, acc);
        }
    } else {
        for (std::uint32_t k = lane; k < hidden; k += 32U) {
            acc = fmaf(__bfloat162float(w_row[k]), x[k], acc);
        }
    }
    acc = c3_warp_sum(acc);
    if (lane == 0U) {
        act_out[static_cast<std::size_t>(slot) * moe_inter + row] = c3_relu2(acc);
    }
}

// Device-side MoE routed down_proj + weighted sum + residual add into h for C=1 decode.
// Grid: ((hidden + 3) / 4), Block: 128 (4 warps, 1 output row per warp).
__global__ void moe_routed_down_add_decode_kernel(const __nv_bfloat16* __restrict__ experts_down,
                                                  const float* __restrict__ act_in,
                                                  const std::uint32_t* __restrict__ topk_ids,
                                                  const float* __restrict__ topk_weights,
                                                  float* __restrict__ h_inout,
                                                  std::uint32_t hidden, std::uint32_t moe_inter,
                                                  std::uint32_t top_k) {
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t row = blockIdx.x * 4U + warp;
    if (row >= hidden) return;

    const std::size_t expert_stride = static_cast<std::size_t>(hidden) * moe_inter;
    float total = 0.0f;

    for (std::uint32_t slot = 0U; slot < top_k; ++slot) {
        const std::uint32_t expert = topk_ids[slot];
        const float wt = topk_weights[slot];
        const __nv_bfloat16* w_row =
            experts_down + expert * expert_stride + static_cast<std::size_t>(row) * moe_inter;
        const float* a_row = act_in + static_cast<std::size_t>(slot) * moe_inter;

        float acc = 0.0f;
        if ((moe_inter & 7U) == 0U) {
            const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
            const float4* a_vec = reinterpret_cast<const float4*>(a_row);
            const std::uint32_t chunks = moe_inter >> 3U;
            for (std::uint32_t c = lane; c < chunks; c += 32U) {
                const uint4 wq = __ldg(w_vec + c);
                const float4 a0 = a_vec[c * 2U + 0U];
                const float4 a1 = a_vec[c * 2U + 1U];
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.w));
                acc = fmaf(f0.x, a0.x, acc);
                acc = fmaf(f0.y, a0.y, acc);
                acc = fmaf(f1.x, a0.z, acc);
                acc = fmaf(f1.y, a0.w, acc);
                acc = fmaf(f2.x, a1.x, acc);
                acc = fmaf(f2.y, a1.y, acc);
                acc = fmaf(f3.x, a1.z, acc);
                acc = fmaf(f3.y, a1.w, acc);
            }
        } else {
            for (std::uint32_t k = lane; k < moe_inter; k += 32U) {
                acc = fmaf(__bfloat162float(w_row[k]), a_row[k], acc);
            }
        }
        acc = c3_warp_sum(acc);
        if (lane == 0U) {
            total = fmaf(wt, acc, total);
        }
    }

    if (lane == 0U) {
        h_inout[row] += total;
    }
}

// Appends single decode token's K and V into interleaved FP16 KV cache at *d_pos.
// Layout matches gqa_fa_wide.cuh: cache[(pos * num_kv + kv_h) * (2 * head_dim) + {0|head_dim} + d].
__global__ void kv_append_decode_kernel(const float* __restrict__ qkv_f32,
                                        __half* __restrict__ kv_cache,
                                        const std::uint32_t* __restrict__ d_pos,
                                        std::uint32_t q_w, std::uint32_t num_kv_heads,
                                        std::uint32_t head_dim) {
    const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t kv_w = num_kv_heads * head_dim;
    if (idx >= kv_w) return;

    const std::uint32_t kv_h = idx / head_dim;
    const std::uint32_t d = idx - kv_h * head_dim;
    const std::uint32_t pos = d_pos[0];

    const std::size_t dst_base =
        (static_cast<std::size_t>(pos) * num_kv_heads + kv_h) * (2U * head_dim);
    kv_cache[dst_base + d] = __float2half_rn(qkv_f32[q_w + idx]);
    kv_cache[dst_base + head_dim + d] = __float2half_rn(qkv_f32[q_w + kv_w + idx]);
}

// NoPE GQA Attention decode kernel for C=1.
// 1 block (256 threads = 8 warps) per Q head; supports arbitrary head_dim <= 256 and arbitrary seq_len >= 1.
// Reads *d_pos on device so it is 100% CUDA Graph capturable across all decode steps.
__global__ void nope_gqa_decode_kernel(const float* __restrict__ q_f32,
                                       const __half* __restrict__ kv_cache,
                                       const std::uint32_t* __restrict__ d_pos,
                                       std::uint32_t num_q_heads, std::uint32_t num_kv_heads,
                                       std::uint32_t head_dim, float* __restrict__ out_f32) {
    const std::uint32_t q_h = blockIdx.x;
    if (q_h >= num_q_heads) return;

    const std::uint32_t group = num_q_heads / num_kv_heads;
    const std::uint32_t kv_h = q_h / group;
    const std::uint32_t seq_len = d_pos[0] + 1U;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    constexpr std::uint32_t kWarps = 8U;
    constexpr std::uint32_t kMaxHeadDim = 256U;
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;

    __shared__ float s_q[kMaxHeadDim];
    __shared__ float s_m[kWarps];
    __shared__ float s_l[kWarps];
    __shared__ float s_o[kWarps * kMaxHeadDim];

    const float* q_ptr = q_f32 + static_cast<std::size_t>(q_h) * head_dim;
    for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        s_q[d] = q_ptr[d];
    }
    __syncthreads();

    // Each lane owns up to 8 dimensions (d = lane, lane+32, ..., < head_dim).
    float q_reg[8];
    float o_reg[8];
    const std::uint32_t n_iters = (head_dim + 31U) >> 5U;
    for (std::uint32_t it = 0U; it < n_iters; ++it) {
        const std::uint32_t d = lane + it * 32U;
        q_reg[it] = (d < head_dim) ? s_q[d] : 0.0f;
        o_reg[it] = 0.0f;
    }

    float m_val = c3_neg_inf();
    float l_val = 0.0f;
    const std::size_t kv_stride_pos = static_cast<std::size_t>(num_kv_heads) * (2U * head_dim);
    const std::size_t kv_head_off = static_cast<std::size_t>(kv_h) * (2U * head_dim);

    for (std::uint32_t pos = warp; pos < seq_len; pos += kWarps) {
        const __half* k_ptr = kv_cache + pos * kv_stride_pos + kv_head_off;
        const __half* v_ptr = k_ptr + head_dim;

        float dot = 0.0f;
        for (std::uint32_t it = 0U; it < n_iters; ++it) {
            const std::uint32_t d = lane + it * 32U;
            if (d < head_dim) {
                dot = fmaf(q_reg[it], __half2float(__ldg(k_ptr + d)), dot);
            }
        }
        dot = c3_warp_sum(dot) * scale;

        const float m_new = fmaxf(m_val, dot);
        const float alpha = isfinite(m_val) ? expf(m_val - m_new) : 0.0f;
        const float p = expf(dot - m_new);
        l_val = l_val * alpha + p;
        m_val = m_new;

        for (std::uint32_t it = 0U; it < n_iters; ++it) {
            const std::uint32_t d = lane + it * 32U;
            if (d < head_dim) {
                o_reg[it] = fmaf(p, __half2float(__ldg(v_ptr + d)), o_reg[it] * alpha);
            }
        }
    }

    // Store per-warp (m, l, o) to shared memory.
    if (lane == 0U) {
        s_m[warp] = m_val;
        s_l[warp] = l_val;
    }
    for (std::uint32_t it = 0U; it < n_iters; ++it) {
        const std::uint32_t d = lane + it * 32U;
        if (d < head_dim) {
            s_o[warp * head_dim + d] = o_reg[it];
        }
    }
    __syncthreads();

    // Combine across all 8 warps in parallel over d = threadIdx.x < head_dim.
    if (threadIdx.x < head_dim) {
        const std::uint32_t d = threadIdx.x;
        float global_m = c3_neg_inf();
        for (std::uint32_t w = 0U; w < kWarps; ++w) {
            if (s_l[w] > 0.0f) global_m = fmaxf(global_m, s_m[w]);
        }
        float total_l = 0.0f;
        float total_o = 0.0f;
        for (std::uint32_t w = 0U; w < kWarps; ++w) {
            if (s_l[w] > 0.0f) {
                const float scale_w = expf(s_m[w] - global_m);
                total_l += s_l[w] * scale_w;
                total_o += s_o[w * head_dim + d] * scale_w;
            }
        }
        out_f32[static_cast<std::size_t>(q_h) * head_dim + d] = total_o / total_l;
    }
}

// Fused KV-append + NoPE GQA decode emitting FP16 directly (eliminates separate kv_append launch!).
// Past tokens [0..cur_pos-1] are read from kv_cache; current token cur_pos is read directly from qkv_f32 (zero race!).
__global__ void nope_gqa_decode_fused_f16_kernel(const float* __restrict__ qkv_f32,
                                                 __half* __restrict__ kv_cache,
                                                 const std::uint32_t* __restrict__ d_pos,
                                                 std::uint32_t num_q_heads, std::uint32_t num_kv_heads,
                                                 std::uint32_t head_dim, __half* __restrict__ out_f16) {
    const std::uint32_t q_h = blockIdx.x;
    if (q_h >= num_q_heads) return;

    const std::uint32_t group = num_q_heads / num_kv_heads;
    const std::uint32_t kv_h = q_h / group;
    const std::uint32_t cur_pos = d_pos[0];
    const std::uint32_t seq_len = cur_pos + 1U;
    const std::uint32_t q_w = num_q_heads * head_dim;
    const std::uint32_t kv_w = num_kv_heads * head_dim;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    const float* cur_k_ptr = qkv_f32 + q_w + static_cast<std::size_t>(kv_h) * head_dim;
    const float* cur_v_ptr = qkv_f32 + q_w + kv_w + static_cast<std::size_t>(kv_h) * head_dim;
    const std::size_t kv_stride_pos = static_cast<std::size_t>(num_kv_heads) * (2U * head_dim);
    const std::size_t kv_head_off = static_cast<std::size_t>(kv_h) * (2U * head_dim);

    // First Q-head of each KV group persists current token's K and V into kv_cache[cur_pos].
    if (q_h == kv_h * group) {
        __half* dst_kv = kv_cache + static_cast<std::size_t>(cur_pos) * kv_stride_pos + kv_head_off;
        for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            dst_kv[d] = __float2half_rn(cur_k_ptr[d]);
            dst_kv[head_dim + d] = __float2half_rn(cur_v_ptr[d]);
        }
    }

    constexpr std::uint32_t kWarps = 8U;
    constexpr std::uint32_t kMaxHeadDim = 256U;
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;

    __shared__ float s_q[kMaxHeadDim];
    __shared__ float s_m[kWarps];
    __shared__ float s_l[kWarps];
    __shared__ float s_o[kWarps * kMaxHeadDim];

    const float* q_ptr = qkv_f32 + static_cast<std::size_t>(q_h) * head_dim;
    for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        s_q[d] = q_ptr[d];
    }
    __syncthreads();

    float q_reg[8];
    float o_reg[8];
    const std::uint32_t n_iters = (head_dim + 31U) >> 5U;
    for (std::uint32_t it = 0U; it < n_iters; ++it) {
        const std::uint32_t d = lane + it * 32U;
        q_reg[it] = (d < head_dim) ? s_q[d] : 0.0f;
        o_reg[it] = 0.0f;
    }

    float m_val = c3_neg_inf();
    float l_val = 0.0f;

    for (std::uint32_t pos = warp; pos < seq_len; pos += kWarps) {
        float dot = 0.0f;
        if (pos == cur_pos) {
            for (std::uint32_t it = 0U; it < n_iters; ++it) {
                const std::uint32_t d = lane + it * 32U;
                if (d < head_dim) dot = fmaf(q_reg[it], cur_k_ptr[d], dot);
            }
        } else {
            const __half* k_ptr = kv_cache + pos * kv_stride_pos + kv_head_off;
            for (std::uint32_t it = 0U; it < n_iters; ++it) {
                const std::uint32_t d = lane + it * 32U;
                if (d < head_dim) dot = fmaf(q_reg[it], __half2float(__ldg(k_ptr + d)), dot);
            }
        }
        dot = c3_warp_sum(dot) * scale;

        const float m_new = fmaxf(m_val, dot);
        const float alpha = isfinite(m_val) ? expf(m_val - m_new) : 0.0f;
        const float p = expf(dot - m_new);
        l_val = l_val * alpha + p;
        m_val = m_new;

        if (pos == cur_pos) {
            for (std::uint32_t it = 0U; it < n_iters; ++it) {
                const std::uint32_t d = lane + it * 32U;
                if (d < head_dim) o_reg[it] = fmaf(p, cur_v_ptr[d], o_reg[it] * alpha);
            }
        } else {
            const __half* v_ptr = kv_cache + pos * kv_stride_pos + kv_head_off + head_dim;
            for (std::uint32_t it = 0U; it < n_iters; ++it) {
                const std::uint32_t d = lane + it * 32U;
                if (d < head_dim) o_reg[it] = fmaf(p, __half2float(__ldg(v_ptr + d)), o_reg[it] * alpha);
            }
        }
    }

    if (lane == 0U) {
        s_m[warp] = m_val;
        s_l[warp] = l_val;
    }
    for (std::uint32_t it = 0U; it < n_iters; ++it) {
        const std::uint32_t d = lane + it * 32U;
        if (d < head_dim) s_o[warp * head_dim + d] = o_reg[it];
    }
    __syncthreads();

    if (threadIdx.x < head_dim) {
        const std::uint32_t d = threadIdx.x;
        float global_m = c3_neg_inf();
        for (std::uint32_t w = 0U; w < kWarps; ++w) {
            if (s_l[w] > 0.0f) global_m = fmaxf(global_m, s_m[w]);
        }
        float total_l = 0.0f;
        float total_o = 0.0f;
        for (std::uint32_t w = 0U; w < kWarps; ++w) {
            if (s_l[w] > 0.0f) {
                const float scale_w = expf(s_m[w] - global_m);
                total_l += s_l[w] * scale_w;
                total_o += s_o[w * head_dim + d] * scale_w;
            }
        }
        out_f16[static_cast<std::size_t>(q_h) * head_dim + d] = __float2half_rn(total_o / total_l);
    }
}

cudaError_t launch_linear_gemv_h2(const LinearWeight& w, const __half* x_f16, const float* x_f32, float* y,
                                  std::uint32_t out_dim, std::uint32_t in_dim,
                                  GemvEpilogue epilogue, cudaStream_t stream) {
    switch (w.quant) {
    case WeightQuant::bf16:
        return launch_bf16_gemv(w.bf16, x_f32, y, out_dim, in_dim, epilogue, stream);
    case WeightQuant::fp8:
        return launch_fp8_gemv_h2(w.fp8, x_f16, y, out_dim, in_dim, epilogue, stream);
    case WeightQuant::nvfp4:
        return launch_nvfp4_gemv_h2(w.nvfp4, x_f16, y, out_dim, in_dim, epilogue, stream);
    }
    return cudaErrorInvalidValue;
}

cudaError_t launch_linear_gemv(const LinearWeight& w, const float* x, float* y,
                               std::uint32_t out_dim, std::uint32_t in_dim,
                               GemvEpilogue epilogue, cudaStream_t stream) {
    switch (w.quant) {
    case WeightQuant::bf16:
        return launch_bf16_gemv(w.bf16, x, y, out_dim, in_dim, epilogue, stream);
    case WeightQuant::fp8:
        return launch_fp8_gemv(w.fp8, x, y, out_dim, in_dim, epilogue, stream);
    case WeightQuant::nvfp4:
        return launch_nvfp4_gemv(w.nvfp4, x, y, out_dim, in_dim, epilogue, stream);
    }
    return cudaErrorInvalidValue;
}

// Asynchronous per-stage CUDA event recorder: zero cudaEventSynchronize inside the decode loop!
struct DecodeEventLog {
    struct Span {
        cudaEvent_t start = nullptr;
        cudaEvent_t stop = nullptr;
        double* accum = nullptr;
    };
    std::vector<Span> spans;
    std::size_t cursor = 0U;

    ~DecodeEventLog() noexcept {
        for (const auto& s : spans) {
            if (s.start) (void)cudaEventDestroy(s.start);
            if (s.stop) (void)cudaEventDestroy(s.stop);
        }
    }

    void reset_step() noexcept { cursor = 0U; }

    void begin(double* accum, cudaStream_t stream) {
        if (cursor == spans.size()) {
            Span sp{};
            C3_CK(cudaEventCreate(&sp.start));
            C3_CK(cudaEventCreate(&sp.stop));
            spans.push_back(sp);
        }
        spans[cursor].accum = accum;
        C3_CK(cudaEventRecord(spans[cursor].start, stream));
    }

    void end(cudaStream_t stream) {
        C3_CK(cudaEventRecord(spans[cursor].stop, stream));
        ++cursor;
    }

    void flush() {
        if (cursor == 0U) return;
        C3_CK(cudaEventSynchronize(spans[cursor - 1U].stop));
        for (std::size_t i = 0U; i < cursor; ++i) {
            float ms = 0.0f;
            C3_CK(cudaEventElapsedTime(&ms, spans[i].start, spans[i].stop));
            *(spans[i].accum) += static_cast<double>(ms);
        }
    }
};

template <bool Profile>
void enqueue_decode_body(CudaEngine::Impl& impl, bool compute_logits,
                         DecodeProfile* prof = nullptr, DecodeEventLog* log = nullptr) {
    const Config& c = impl.config;
    const std::uint32_t H = c.hidden;
    const std::uint32_t d_inner = c.mamba_d_inner();
    const std::uint32_t in_proj_w = c.mamba_in_proj_width();
    const std::uint32_t q_w = c.attn_q_width();
    const std::uint32_t kv_w = c.attn_kv_width();
    const std::uint32_t qkv_w = q_w + 2U * kv_w;
    const WeightQuant body_q = impl.stats.quant;
    cudaStream_t stream = impl.stream;

    // 1. Embedding lookup from d_token_ids[0] -> d_h[H]
    if constexpr (Profile) log->begin(&prof->embed_ms, stream);
    C3_CK(launch_embedding_lookup_batch(impl.embeddings, impl.d_token_ids, 1U, H, impl.d_h, stream));
    if constexpr (Profile) log->end(stream);

    // 2. Hybrid 52-layer stack
    const bool use_fast_q = (body_q != WeightQuant::bf16);
    for (std::uint32_t l = 0U; l < c.layers; ++l) {
        const LayerDevice& ld = impl.layers[l];
        if constexpr (Profile) log->begin(&prof->rmsnorm_ms, stream);
        if (!use_fast_q) {
            C3_CK(launch_rmsnorm_bf16_gain(impl.d_h, ld.norm_weight, c.rms_eps, 1U, H,
                                           impl.d_normed_f32, nullptr, stream));
        } else {
            // Only MoE layers need FP32 d_normed_f32 (for exact FP32 router); Mamba/Attn only need FP16!
            float* out_f32_opt = (ld.kind == LayerKind::moe) ? impl.d_normed_f32 : nullptr;
            C3_CK(launch_rmsnorm_bf16_gain_c1_f16(impl.d_h, ld.norm_weight, c.rms_eps, H,
                                                  out_f32_opt, impl.d_normed_f16, stream));
        }
        if constexpr (Profile) log->end(stream);

        switch (ld.kind) {
        case LayerKind::mamba2: {
            const std::uint32_t m = ld.kind_index;
            if (!use_fast_q) {
                if constexpr (Profile) log->begin(&prof->mamba_in_proj_ms, stream);
                C3_CK(launch_linear_gemv(ld.mamba.in_proj_w, impl.d_normed_f32, impl.d_mamba_in_proj,
                                         in_proj_w, H, GemvEpilogue::none, stream));
                if constexpr (Profile) log->end(stream);

                if constexpr (Profile) log->begin(&prof->mamba_ssm_core_ms, stream);
                cuda::mamba2::Mamba2StepArgs args{};
                args.weights.conv_weight = ld.mamba.conv_weight;
                args.weights.conv_bias = ld.mamba.conv_bias;
                args.weights.dt_bias = ld.mamba.dt_bias;
                args.weights.ssm_a = ld.mamba.ssm_a;
                args.weights.ssm_d = ld.mamba.ssm_d;
                args.weights.norm_weight = ld.mamba.norm_weight;
                args.in_proj = impl.d_mamba_in_proj;
                args.out = impl.d_mamba_out_f32;
                args.ssm_state = impl.mamba_ssm_states[m];
                args.conv_state = impl.mamba_conv_states[m];
                args.scratch = impl.d_mamba_decode_scratch;
                args.scratch_bytes = impl.mamba_decode_scratch_bytes;
                args.num_slots = 1U;
                C3_CK(cuda::mamba2::enqueue_decode(impl.mamba_params, args, stream));
                if constexpr (Profile) log->end(stream);

                if constexpr (Profile) log->begin(&prof->mamba_out_proj_ms, stream);
                C3_CK(launch_linear_gemv(ld.mamba.out_proj_w, impl.d_mamba_out_f32, impl.d_h,
                                         H, d_inner, GemvEpilogue::add_inplace, stream));
                if constexpr (Profile) log->end(stream);
            } else {
                if constexpr (Profile) log->begin(&prof->mamba_in_proj_ms, stream);
                C3_CK(launch_linear_gemv_h2(ld.mamba.in_proj_w, impl.d_normed_f16, impl.d_normed_f32,
                                            impl.d_mamba_in_proj, in_proj_w, H, GemvEpilogue::none, stream));
                if constexpr (Profile) log->end(stream);

                if constexpr (Profile) log->begin(&prof->mamba_ssm_core_ms, stream);
                if (c.conv_kernel == 4U && !c.norm_before_gate && (c.ssm_state_size & 3U) == 0U) {
                    C3_CK(launch_mamba2_c1_fast_decode(
                        impl.d_mamba_in_proj, ld.mamba.conv_weight, ld.mamba.conv_bias, c.conv_bias,
                        ld.mamba.dt_bias, ld.mamba.ssm_a, ld.mamba.ssm_d, ld.mamba.norm_weight,
                        impl.mamba_conv_states[m], impl.mamba_ssm_states[m], impl.d_mamba_decode_scratch,
                        impl.d_mamba_group_sq, impl.d_mamba_group_done, impl.d_mamba_out_f16,
                        c.mamba_num_heads, c.mamba_head_dim, c.ssm_state_size, c.n_groups, c.conv_kernel,
                        c.rms_eps, stream));
                    if constexpr (Profile) log->end(stream);

                    if constexpr (Profile) log->begin(&prof->mamba_out_proj_ms, stream);
                    C3_CK(launch_linear_gemv_h2(ld.mamba.out_proj_w, impl.d_mamba_out_f16, impl.d_mamba_out_f32,
                                                impl.d_h, H, d_inner, GemvEpilogue::add_inplace, stream));
                    if constexpr (Profile) log->end(stream);
                } else {
                    cuda::mamba2::Mamba2StepArgs args{};
                    args.weights.conv_weight = ld.mamba.conv_weight;
                    args.weights.conv_bias = ld.mamba.conv_bias;
                    args.weights.dt_bias = ld.mamba.dt_bias;
                    args.weights.ssm_a = ld.mamba.ssm_a;
                    args.weights.ssm_d = ld.mamba.ssm_d;
                    args.weights.norm_weight = ld.mamba.norm_weight;
                    args.in_proj = impl.d_mamba_in_proj;
                    args.out = impl.d_mamba_out_f32;
                    args.ssm_state = impl.mamba_ssm_states[m];
                    args.conv_state = impl.mamba_conv_states[m];
                    args.scratch = impl.d_mamba_decode_scratch;
                    args.scratch_bytes = impl.mamba_decode_scratch_bytes;
                    args.num_slots = 1U;
                    C3_CK(cuda::mamba2::enqueue_decode(impl.mamba_params, args, stream));
                    if constexpr (Profile) log->end(stream);

                    if constexpr (Profile) log->begin(&prof->mamba_out_proj_ms, stream);
                    C3_CK(launch_linear_gemv(ld.mamba.out_proj_w, impl.d_mamba_out_f32, impl.d_h,
                                             H, d_inner, GemvEpilogue::add_inplace, stream));
                    if constexpr (Profile) log->end(stream);
                }
            }
            break;
        }
        case LayerKind::attention: {
            const std::uint32_t a = ld.kind_index;
            if (!use_fast_q) {
                if constexpr (Profile) log->begin(&prof->attn_qkv_proj_ms, stream);
                C3_CK(launch_linear_gemv(ld.attn.qkv_proj_w, impl.d_normed_f32, impl.d_attn_qkv_f32,
                                         qkv_w, H, GemvEpilogue::none, stream));
                if constexpr (Profile) log->end(stream);

                if constexpr (Profile) log->begin(&prof->attn_kv_gqa_ms, stream);
                const std::uint32_t kv_blocks = (kv_w + 127U) / 128U;
                kv_append_decode_kernel<<<kv_blocks, 128U, 0, stream>>>(
                    impl.d_attn_qkv_f32, impl.attn_kv_caches[a], impl.d_decode_pos,
                    q_w, c.num_key_value_heads, c.head_dim);
                C3_CK(cudaGetLastError());

                nope_gqa_decode_kernel<<<c.num_attention_heads, 256U, 0, stream>>>(
                    impl.d_attn_qkv_f32, impl.attn_kv_caches[a], impl.d_decode_pos,
                    c.num_attention_heads, c.num_key_value_heads, c.head_dim, impl.d_attn_q_f32);
                C3_CK(cudaGetLastError());
                if constexpr (Profile) log->end(stream);

                if constexpr (Profile) log->begin(&prof->attn_o_proj_ms, stream);
                C3_CK(launch_linear_gemv(ld.attn.o_proj_w, impl.d_attn_q_f32, impl.d_h,
                                         H, q_w, GemvEpilogue::add_inplace, stream));
                if constexpr (Profile) log->end(stream);
            } else {
                if constexpr (Profile) log->begin(&prof->attn_qkv_proj_ms, stream);
                C3_CK(launch_linear_gemv_h2(ld.attn.qkv_proj_w, impl.d_normed_f16, impl.d_normed_f32,
                                            impl.d_attn_qkv_f32, qkv_w, H, GemvEpilogue::none, stream));
                if constexpr (Profile) log->end(stream);

                if constexpr (Profile) log->begin(&prof->attn_kv_gqa_ms, stream);
                nope_gqa_decode_fused_f16_kernel<<<c.num_attention_heads, 256U, 0, stream>>>(
                    impl.d_attn_qkv_f32, impl.attn_kv_caches[a], impl.d_decode_pos,
                    c.num_attention_heads, c.num_key_value_heads, c.head_dim, impl.d_attn_out_f16);
                C3_CK(cudaGetLastError());
                if constexpr (Profile) log->end(stream);

                if constexpr (Profile) log->begin(&prof->attn_o_proj_ms, stream);
                C3_CK(launch_linear_gemv_h2(ld.attn.o_proj_w, impl.d_attn_out_f16, impl.d_attn_q_f32,
                                            impl.d_h, H, q_w, GemvEpilogue::add_inplace, stream));
                if constexpr (Profile) log->end(stream);
            }
            break;
        }
        case LayerKind::moe: {
            if (!use_fast_q) {
                // Exact untouched BF16 reference path
                if constexpr (Profile) log->begin(&prof->moe_router_ms, stream);
                const std::uint32_t r_blocks = (c.n_routed_experts + 3U) / 4U;
                fp32_router_gemv_kernel<<<r_blocks, 128U, 0, stream>>>(
                    ld.moe.router_weight, impl.d_normed_f32, impl.d_router_logits, c.n_routed_experts, H);
                C3_CK(cudaGetLastError());

                C3_CK(launch_moe_router_topk_from_logits(
                    impl.d_router_logits, ld.moe.router_bias, 1U, c.n_routed_experts, c.num_experts_per_tok,
                    c.n_group, c.topk_group, c.norm_topk_prob, c.routed_scaling_factor,
                    impl.d_topk_ids, impl.d_topk_weights, stream));
                if constexpr (Profile) log->end(stream);

                if (c.n_shared_experts > 0U) {
                    if constexpr (Profile) log->begin(&prof->moe_shared_ms, stream);
                    C3_CK(launch_bf16_gemv(ld.moe.shared_up, impl.d_normed_f32, impl.d_shared_act_f32,
                                           c.shared_intermediate_size, H, GemvEpilogue::relu2, stream));
                    C3_CK(launch_bf16_gemv(ld.moe.shared_down, impl.d_shared_act_f32, impl.d_h,
                                           H, c.shared_intermediate_size, GemvEpilogue::add_inplace, stream));
                    if constexpr (Profile) log->end(stream);
                }

                if constexpr (Profile) log->begin(&prof->moe_routed_up_ms, stream);
                const dim3 up_grid((c.moe_intermediate_size + 3U) / 4U, c.num_experts_per_tok);
                moe_routed_up_relu2_decode_kernel<<<up_grid, 128U, 0, stream>>>(
                    ld.moe.experts_up, impl.d_normed_f32, impl.d_topk_ids, impl.d_routed_decode_act,
                    c.moe_intermediate_size, H);
                C3_CK(cudaGetLastError());
                if constexpr (Profile) log->end(stream);

                if constexpr (Profile) log->begin(&prof->moe_routed_down_ms, stream);
                const std::uint32_t dn_blocks = (H + 3U) / 4U;
                moe_routed_down_add_decode_kernel<<<dn_blocks, 128U, 0, stream>>>(
                    ld.moe.experts_down, impl.d_routed_decode_act, impl.d_topk_ids, impl.d_topk_weights,
                    impl.d_h, H, c.moe_intermediate_size, c.num_experts_per_tok);
                C3_CK(cudaGetLastError());
                if constexpr (Profile) log->end(stream);
            } else {
                // Fast Blackwell sm_120a FP8 / NVFP4 path: 1-launch fused router+topk + half2 2-row-per-warp fused MoE!
                if constexpr (Profile) log->begin(&prof->moe_router_ms, stream);
                C3_CK(launch_moe_router_gemv_topk_c1_fused(
                    ld.moe.router_weight, ld.moe.router_bias, impl.d_normed_f32, impl.d_router_logits,
                    c.n_routed_experts, H, c.num_experts_per_tok, c.n_group, c.topk_group,
                    c.norm_topk_prob, c.routed_scaling_factor, impl.d_router_done,
                    impl.d_topk_ids, impl.d_topk_weights, stream));
                if constexpr (Profile) log->end(stream);

                const bool has_shared = (c.n_shared_experts > 0U);
                if constexpr (Profile) log->begin(&prof->moe_routed_up_ms, stream);
                if (body_q == WeightQuant::fp8) {
                    C3_CK(launch_moe_fused_up_relu2_decode_fp8_h2(
                        ld.moe.experts_up_w.fp8, ld.moe.shared_up_w.fp8, has_shared,
                        impl.d_normed_f16, impl.d_topk_ids,
                        impl.d_routed_decode_act_f16, impl.d_shared_act_f16,
                        c.moe_intermediate_size, c.shared_intermediate_size, H,
                        c.num_experts_per_tok, stream));
                } else {
                    C3_CK(launch_moe_fused_up_relu2_decode_nvfp4_h2(
                        ld.moe.experts_up_w.nvfp4, ld.moe.shared_up_w.nvfp4, has_shared,
                        impl.d_normed_f16, impl.d_topk_ids,
                        impl.d_routed_decode_act_f16, impl.d_shared_act_f16,
                        c.moe_intermediate_size, c.shared_intermediate_size, H,
                        c.num_experts_per_tok, stream));
                }
                if constexpr (Profile) log->end(stream);

                if constexpr (Profile) log->begin(&prof->moe_routed_down_ms, stream);
                if (body_q == WeightQuant::fp8) {
                    C3_CK(launch_moe_fused_down_add_decode_fp8_h2(
                        ld.moe.experts_down_w.fp8, ld.moe.shared_down_w.fp8, has_shared,
                        impl.d_routed_decode_act_f16, impl.d_shared_act_f16,
                        impl.d_topk_ids, impl.d_topk_weights, impl.d_h,
                        H, c.moe_intermediate_size, c.shared_intermediate_size,
                        c.num_experts_per_tok, stream));
                } else {
                    C3_CK(launch_moe_fused_down_add_decode_nvfp4_h2(
                        ld.moe.experts_down_w.nvfp4, ld.moe.shared_down_w.nvfp4, has_shared,
                        impl.d_routed_decode_act_f16, impl.d_shared_act_f16,
                        impl.d_topk_ids, impl.d_topk_weights, impl.d_h,
                        H, c.moe_intermediate_size, c.shared_intermediate_size,
                        c.num_experts_per_tok, stream));
                }
                if constexpr (Profile) log->end(stream);
            }
            break;
        }
        }
    }

    // 3. Final RMSNorm + LM Head + greedy argmax
    if (compute_logits) {
        if constexpr (Profile) log->begin(&prof->rmsnorm_ms, stream);
        if (impl.lm_head_w.quant == WeightQuant::bf16) {
            C3_CK(launch_rmsnorm_bf16_gain(impl.d_h, impl.norm_f, c.rms_eps, 1U, H,
                                           impl.d_normed_f32, nullptr, stream));
        } else {
            C3_CK(launch_rmsnorm_bf16_gain_c1_f16(impl.d_h, impl.norm_f, c.rms_eps, H,
                                                  nullptr, impl.d_normed_f16, stream));
        }
        if constexpr (Profile) log->end(stream);

#ifdef STRIX_HAS_CUDA_CORE_KERNELS
        const bool use_screened = impl.screened_head && impl.screened_head->usable() &&
                                  impl.lm_head_w.quant == WeightQuant::bf16;
#else
        constexpr bool use_screened = false;
#endif
        if (use_screened) {
#ifdef STRIX_HAS_CUDA_CORE_KERNELS
            if constexpr (Profile) log->begin(&prof->lm_head_ms, stream);
            C3_CK(impl.screened_head->enqueue(
                impl.d_normed_f32, ::strix::cuda::core::head_argmax::EmitIndexOrNone{impl.d_out_token},
                stream, 1U, H));
            if constexpr (Profile) log->end(stream);
#endif
        } else {
            if constexpr (Profile) log->begin(&prof->lm_head_ms, stream);
            C3_CK(launch_linear_gemv_h2(impl.lm_head_w, impl.d_normed_f16, impl.d_normed_f32, impl.d_logits,
                                        c.vocab, H, GemvEpilogue::none, stream));
            if constexpr (Profile) log->end(stream);

            if constexpr (Profile) log->begin(&prof->argmax_ms, stream);
            C3_CK(launch_argmax_f32(impl.d_logits, c.vocab, impl.d_argmax_vals, impl.d_argmax_ids,
                                    impl.d_out_token, stream));
            if constexpr (Profile) log->end(stream);
        }
    }
}

}  // namespace

void materialize_last_logits(CudaEngine::Impl& impl) {
    C3_CK(launch_linear_gemv_h2(impl.lm_head_w, impl.d_normed_f16, impl.d_normed_f32, impl.d_logits,
                                impl.config.vocab, impl.config.hidden, GemvEpilogue::none, impl.stream));
    impl.last_step_screened = false;
}

std::uint32_t run_decode_step(CudaEngine::Impl& impl, std::uint32_t token_id, bool compute_logits) {
    if (token_id >= impl.config.vocab) {
        throw std::out_of_range("nemotron_cascade3: decode_step token_id out of vocab range");
    }
    if (impl.position >= impl.options.max_positions) {
        throw std::runtime_error("nemotron_cascade3: decode_step exceeded max_positions");
    }

    C3_CK(cudaSetDevice(impl.options.device_index));

    // Update device token & position scalars before graph launch / eager execution.
    set_decode_scalars_kernel<<<1U, 1U, 0, impl.stream>>>(
        impl.d_token_ids, token_id, impl.d_decode_pos, impl.position);
    C3_CK(cudaGetLastError());

    if (impl.options.use_cuda_graph && compute_logits) {
        if (!impl.decode_graph_captured) {
            // Capture the full 52-layer + LM head + argmax decode body into a CUDA Graph.
            C3_CK(cudaStreamBeginCapture(impl.stream, cudaStreamCaptureModeThreadLocal));
            enqueue_decode_body<false>(impl, true);
            C3_CK(cudaStreamEndCapture(impl.stream, &impl.decode_graph));
            C3_CK(cudaGraphInstantiate(&impl.decode_graph_exec, impl.decode_graph, nullptr, nullptr, 0U));
            impl.decode_graph_captured = true;
        }
        C3_CK(cudaGraphLaunch(impl.decode_graph_exec, impl.stream));
    } else {
        enqueue_decode_body<false>(impl, compute_logits);
    }

    std::uint32_t next_token = 0xFFFFFFFFU;
    if (compute_logits) {
#ifdef STRIX_HAS_CUDA_CORE_KERNELS
        impl.last_step_screened = impl.screened_head && impl.screened_head->usable() &&
                                  impl.lm_head_w.quant == WeightQuant::bf16;
#else
        impl.last_step_screened = false;
#endif
        C3_CK(cudaMemcpyAsync(impl.h_pinned_out_token, impl.d_out_token, sizeof(std::uint32_t),
                              cudaMemcpyDeviceToHost, impl.stream));
        C3_CK(cudaStreamSynchronize(impl.stream));
        next_token = *impl.h_pinned_out_token;
    } else {
        impl.last_step_screened = false;
        C3_CK(cudaStreamSynchronize(impl.stream));
    }

    ++impl.position;
    return next_token;
}

DecodeProfile run_profile_decode(CudaEngine::Impl& impl, std::uint32_t steps) {
    if (steps == 0U) steps = 1U;
    C3_CK(cudaSetDevice(impl.options.device_index));
    DecodeProfile prof{};
    DecodeEventLog log;
    std::uint32_t tok = 100U % impl.config.vocab;
#ifdef STRIX_HAS_CUDA_CORE_KERNELS
    const bool use_screened = impl.screened_head && impl.screened_head->usable() &&
                              impl.lm_head_w.quant == WeightQuant::bf16;
#else
    constexpr bool use_screened = false;
#endif
    for (std::uint32_t s = 0U; s < steps; ++s) {
        if (impl.position >= impl.options.max_positions) break;
        log.reset_step();
        set_decode_scalars_kernel<<<1U, 1U, 0, impl.stream>>>(
            impl.d_token_ids, tok, impl.d_decode_pos, impl.position);
        C3_CK(cudaGetLastError());
        enqueue_decode_body<true>(impl, true, &prof, &log);
        impl.last_step_screened = use_screened;
        C3_CK(cudaMemcpyAsync(impl.h_pinned_out_token, impl.d_out_token, sizeof(std::uint32_t),
                              cudaMemcpyDeviceToHost, impl.stream));
        log.flush();
        C3_CK(cudaStreamSynchronize(impl.stream));
        tok = *impl.h_pinned_out_token;
        ++impl.position;
        ++prof.steps_averaged;
    }
    const double inv = 1.0 / static_cast<double>(std::max(1U, prof.steps_averaged));
    prof.embed_ms *= inv;
    prof.rmsnorm_ms *= inv;
    prof.mamba_in_proj_ms *= inv;
    prof.mamba_ssm_core_ms *= inv;
    prof.mamba_out_proj_ms *= inv;
    prof.attn_qkv_proj_ms *= inv;
    prof.attn_kv_gqa_ms *= inv;
    prof.attn_o_proj_ms *= inv;
    prof.moe_router_ms *= inv;
    prof.moe_shared_ms *= inv;
    prof.moe_routed_up_ms *= inv;
    prof.moe_routed_down_ms *= inv;
    prof.lm_head_ms *= inv;
    prof.argmax_ms *= inv;
    prof.total_gpu_ms = prof.embed_ms + prof.rmsnorm_ms +
                        prof.mamba_in_proj_ms + prof.mamba_ssm_core_ms + prof.mamba_out_proj_ms +
                        prof.attn_qkv_proj_ms + prof.attn_kv_gqa_ms + prof.attn_o_proj_ms +
                        prof.moe_router_ms + prof.moe_shared_ms + prof.moe_routed_up_ms + prof.moe_routed_down_ms +
                        prof.lm_head_ms + prof.argmax_ms;
    return prof;
}

}  // namespace strix::nemotron_cascade3::detail
