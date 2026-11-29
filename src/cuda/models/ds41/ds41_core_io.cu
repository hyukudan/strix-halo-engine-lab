// deepseek41 CUDA layer core: F16 projections (lane dot), embedding, Engram (gather, decode, projection, gated
// injection) and the greedy head selection. Bitwise the host reference of ds41_layer.hpp.

#include "ds41_cuda_common.cuh"
#include "../../core/engram_rows.cuh"
#include "../../core/head_argmax.cuh"

#include "strix/cuda/ds41_core.hpp"

namespace strix::ds41::cuda {
namespace {

using detail::chunk;
using detail::full_mask;
using detail::require;

// ---- F16 rows ------------------------------------------------------------------------------------------------------
// One warp per output row. Segments of 256 weights are staged in shared memory by 16-byte loads; lane l then takes
// the segment's elements l, l + 32, ... so it keeps the lane class of the reference (elements l, l + 32, ... of the
// row, ascending, acc = acc + w * x from 0).
constexpr std::uint32_t kF16Warps = 8;

template <int R>
__global__ void __launch_bounds__(kF16Warps * 32)
f16_rows_kernel(const std::uint16_t* __restrict__ weight, std::uint32_t width, std::uint32_t first, std::uint32_t count,
                const float* __restrict__ x, std::uint32_t x_stride, float* __restrict__ out, std::uint32_t out_stride) {
    __shared__ __align__(16) std::uint16_t stage[kF16Warps][256];
    const std::uint32_t wib = threadIdx.x / 32U, lane = threadIdx.x & 31U, o = blockIdx.x * kF16Warps + wib;
    if (o >= count) return;
    const std::uint16_t* w = weight + std::size_t{first + o} * width;
    const bool aligned = (reinterpret_cast<std::uintptr_t>(w) & 15U) == 0;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0F;
    std::uint16_t* s = stage[wib];
    for (std::uint32_t s0 = 0; s0 < width; s0 += 256U) {
        const std::uint32_t len = width - s0 < 256U ? width - s0 : 256U;
        __syncwarp();
        if (aligned && len == 256U) reinterpret_cast<uint4*>(s)[lane] = __ldg(reinterpret_cast<const uint4*>(w + s0) + lane);
        else
            for (std::uint32_t i = lane; i < len; i += 32U) s[i] = w[s0 + i];
        __syncwarp();
        for (std::uint32_t i = lane; i < len; i += 32U) {
            const float wv = f16_to_float(s[i]);
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = acc[r] + wv * x[std::size_t(r) * x_stride + s0 + i];
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float v = detail::butterfly(acc[r]);
        if (lane == 0) out[std::size_t(r) * out_stride + o] = v;
    }
}

template <int R>
void launch_f16(const F16RowsView& v, std::uint32_t x_stride, std::uint32_t out_stride, std::uint32_t r0, cudaStream_t stream) {
    f16_rows_kernel<R><<<(v.count + kF16Warps - 1U) / kF16Warps, kF16Warps * 32U, 0, stream>>>(
        v.weight.data, v.weight.width, v.first, v.count, v.x + std::size_t{r0} * x_stride, x_stride, v.out + std::size_t{r0} * out_stride,
        out_stride);
}

// ---- embedding -----------------------------------------------------------------------------------------------------
__global__ void embed_kernel(const std::uint16_t* __restrict__ table, std::uint32_t hidden, const std::uint32_t* __restrict__ tokens,
                             std::uint32_t rows, float* __restrict__ stream, float* __restrict__ pre_carry) {
    const std::size_t idx = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (idx >= std::size_t{rows} * hidden) return;
    const std::uint32_t r = static_cast<std::uint32_t>(idx / hidden), i = static_cast<std::uint32_t>(idx % hidden);
    const float v = f16_to_float(table[std::size_t{tokens[r]} * hidden + i]);
    for (int c = 0; c < 4; ++c) stream[(std::size_t{r} * 4U + c) * hidden + i] = v;
    if (pre_carry && i < 4U) pre_carry[std::size_t{r} * 4U + i] = i == 0 ? 1.0F : 0.0F;
}

// ---- Engram workspace
std::size_t align256(std::size_t n) { return (n + 255U) / 256U * 256U; }

// ---- argmax: the shared head pick (src/cuda/core/head_argmax.cuh); this adapter writes ArgmaxCandidate words --
struct EmitCandidate {
    ArgmaxCandidate* out;
    __device__ void operator()(std::uint32_t row, const ::strix::head_argmax::Pick& p) const {
        out[row] = ArgmaxCandidate{p.index == ::strix::head_argmax::kNone ? __int_as_float(static_cast<int>(0xff800000U)) : p.value, p.index, p.nonfinite == 0U ? 1U : 0U};
    }
};

}  // namespace

void enqueue_f16_rows(const F16RowsView& v, cudaStream_t stream) {
    const std::uint32_t x_stride = v.x_stride ? v.x_stride : v.weight.width, out_stride = v.out_stride ? v.out_stride : v.count;
    require(v.count > 0 && v.first + v.count <= v.weight.rows && v.weight.width > 0 && v.rows > 0, "F16 rows geometry");
    for (std::uint32_t r0 = 0; r0 < v.rows; r0 += 8U) {
        const std::uint32_t n = v.rows - r0 < 8U ? v.rows - r0 : 8U;
        switch (n) {
        case 1: launch_f16<1>(v, x_stride, out_stride, r0, stream); break;
        case 2: launch_f16<2>(v, x_stride, out_stride, r0, stream); break;
        case 3: launch_f16<3>(v, x_stride, out_stride, r0, stream); break;
        case 4: launch_f16<4>(v, x_stride, out_stride, r0, stream); break;
        case 5: launch_f16<5>(v, x_stride, out_stride, r0, stream); break;
        case 6: launch_f16<6>(v, x_stride, out_stride, r0, stream); break;
        case 7: launch_f16<7>(v, x_stride, out_stride, r0, stream); break;
        default: launch_f16<8>(v, x_stride, out_stride, r0, stream); break;
        }
        STRIX_CUDA_CHECK(cudaGetLastError());
    }
}

void enqueue_embed(const EmbedView& v, cudaStream_t stream) {
    require(v.rows > 0 && v.table.width >= 4U, "embedding geometry");
    const std::size_t n = std::size_t{v.rows} * v.table.width;
    embed_kernel<<<static_cast<unsigned>((n + 255U) / 256U), 256, 0, stream>>>(v.table.data, v.table.width, v.tokens, v.rows, v.stream,
                                                                               v.pre_carry);
    STRIX_CUDA_CHECK(cudaGetLastError());
}

void enqueue_engram_gather(const std::uint8_t* table, const std::uint64_t* ids, std::uint32_t count, std::uint8_t* out,
                           cudaStream_t stream) {
    require(count > 0 && reinterpret_cast<std::uintptr_t>(table) % 8U == 0, "Engram gather geometry");
    STRIX_CUDA_CHECK(::strix::engram::cuda::gather_e4m3_e8m0_256(table, ids, count, out, stream));
}

std::size_t engram_workspace_bytes(std::uint32_t rows, std::uint32_t cols, std::uint32_t hidden) {
    return align256(std::size_t{rows} * cols * engram_row_elements * 4U) + align256(std::size_t{rows} * 5U * hidden * 4U);
}

void enqueue_engram(const EngramView& v, cudaStream_t stream) {
    const std::uint32_t width = v.cols * engram_row_elements;
    require(v.rows > 0 && v.cols > 0 && v.hidden > 0 && (v.hidden + chunk - 1U) / chunk <= ::strix::engram::cuda::folded_max_chunks && v.kv.width == width &&
                v.kv.rows == 5U * v.hidden && v.workspace,
            "Engram geometry");
    auto* base = static_cast<std::uint8_t*>(v.workspace);
    float* emb = reinterpret_cast<float*>(base);
    float* kv = v.kv_out ? v.kv_out : reinterpret_cast<float*>(base + align256(std::size_t{v.rows} * width * 4U));
    const std::size_t n = std::size_t{v.rows} * width;
    STRIX_CUDA_CHECK(::strix::engram::cuda::decode_e4m3_e8m0_256_bf16(v.row_bytes, v.rows * v.cols, n, emb, stream));
    F16RowsView f;
    f.weight = v.kv;
    f.count = v.kv.rows;
    f.x = emb;
    f.rows = v.rows;
    f.out = kv;
    enqueue_f16_rows(f, stream);
    STRIX_CUDA_CHECK(::strix::engram::cuda::inject_folded_four(
        {::strix::engram::InjectForm::folded, v.stream, kv, v.q_norm, v.k_norm, nullptr, v.rows, v.hidden, 4, v.eps}, stream));
}

void enqueue_argmax(const ArgmaxView& v, cudaStream_t stream) {
    require(v.rows > 0 && v.count > 0, "argmax geometry");
    require(v.partial != nullptr, "argmax workspace");
    ::strix::cuda::core::head_argmax::View h;
    h.logits = v.logits;
    h.stride = v.stride ? v.stride : v.count;
    h.count = v.count;
    h.rows = v.rows;
    h.first_index = v.first_index;
    h.partial = static_cast<::strix::head_argmax::Pick*>(v.partial);
    STRIX_CUDA_CHECK(::strix::cuda::core::head_argmax::pick_rows(h, EmitCandidate{static_cast<ArgmaxCandidate*>(v.out)}, stream));
    STRIX_CUDA_CHECK(cudaGetLastError());
}

}  // namespace strix::ds41::cuda
