#include "engram_rows.cuh"
#include "dense/lane_dot.cuh"

#include "strix/engram/spec.hpp"
#include "strix/weight/formats/scalar_float.hpp"

namespace strix::engram::cuda {
namespace {

namespace codec = ::strix::weight::scalar_float;
using numeric::declared_rsqrt;
using numeric::engram_gate_of;
using numeric::round_to_bf16;

constexpr RowFormat kPackedRow{256, RowScale::e8m0_per32};
constexpr std::uint32_t kPackedElements = kPackedRow.elements, kPackedBytes = kPackedRow.bytes();

__global__ void engram_gather_kernel(const std::uint8_t* __restrict__ table, const std::uint64_t* __restrict__ ids,
                                     std::uint32_t count, std::uint8_t* __restrict__ out) {
    const std::uint32_t k = blockIdx.x * (blockDim.x / 32U) + threadIdx.x / 32U, lane = threadIdx.x & 31U;
    if (k >= count) return;
    const auto* src = reinterpret_cast<const std::uint64_t*>(table + ids[k] * kPackedBytes);
    auto* dst = reinterpret_cast<std::uint64_t*>(out + std::size_t{k} * kPackedBytes);
    for (std::uint32_t i = lane; i < kPackedBytes / 8U; i += 32U) dst[i] = src[i];
}

// emb[r][k * 256 + j] = round_to_bf16(e4m3(code j) * e8m0(scale j / 32)) of row (r, k).
__global__ void engram_decode_kernel(const std::uint8_t* __restrict__ rows, std::uint32_t n_rows, float* __restrict__ emb) {
    const std::size_t idx = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (idx >= std::size_t{n_rows} * kPackedElements) return;
    const std::size_t row = idx / kPackedElements, j = idx % kPackedElements;
    const std::uint8_t* p = rows + row * kPackedBytes;
    emb[idx] = round_to_bf16(codec::e4m3(p[j]) * codec::e8m0(p[kPackedElements + j / 32U]));
}

constexpr std::uint32_t kInjectThreads = 256;

// grid (rows, 4 copies): the three chunked dots of engram_gates for copy c (h.h, key.key, (h * (q * k)).key), the
// gate, then h = h + gate * value in place.
__global__ void __launch_bounds__(kInjectThreads)
engram_inject_kernel(float* stream, const float* __restrict__ kv, const float* __restrict__ qn, const float* __restrict__ kn,
                     std::uint32_t hidden, float eps, float inv_sqrt_hidden) {
    __shared__ float part[3][folded_max_chunks];
    __shared__ float gate_s;
    const std::uint32_t r = blockIdx.x, c = blockIdx.y, lane = threadIdx.x & 31U, warp = threadIdx.x / 32U, warps = blockDim.x / 32U;
    float* h = stream + (std::size_t{r} * 4U + c) * hidden;
    const float* key = kv + std::size_t{r} * 5U * hidden + std::size_t{c} * hidden;
    const float* value = kv + std::size_t{r} * 5U * hidden + 4U * std::size_t{hidden};
    const float* q = qn + std::size_t{c} * hidden;
    const float* k = kn + std::size_t{c} * hidden;
    const std::uint32_t chunks = (hidden + inject_chunk - 1U) / inject_chunk;
    for (std::uint32_t ch = warp; ch < chunks; ch += warps) {
        const std::uint32_t c0 = ch * inject_chunk, len = hidden - c0 < inject_chunk ? hidden - c0 : inject_chunk;
        const float* hh = h + c0;
        const float* kk = key + c0;
        const float* qq = q + c0;
        const float* kq = k + c0;
        const float a = ::strix::cuda::core::lane_dot([&](std::uint32_t i) { return hh[i]; }, [&](std::uint32_t i) { return hh[i]; }, len, lane);
        const float b = ::strix::cuda::core::lane_dot([&](std::uint32_t i) { return kk[i]; }, [&](std::uint32_t i) { return kk[i]; }, len, lane);
        const float d = ::strix::cuda::core::lane_dot([&](std::uint32_t i) { return hh[i] * (qq[i] * kq[i]); }, [&](std::uint32_t i) { return kk[i]; },
                                         len, lane);
        if (lane == 0) { part[0][ch] = a; part[1][ch] = b; part[2][ch] = d; }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float t[3] = {0.0F, 0.0F, 0.0F};
        for (int s = 0; s < 3; ++s)
            for (std::uint32_t ch = 0; ch < chunks; ++ch) t[s] = t[s] + part[s][ch];
        const float rh = declared_rsqrt(t[0] / static_cast<float>(hidden) + eps);
        const float rk = declared_rsqrt(t[1] / static_cast<float>(hidden) + eps);
        const float dot = (t[2] * (rh * rk)) * inv_sqrt_hidden;
        gate_s = engram_gate_of(dot);
    }
    __syncthreads();
    const float g = gate_s;
    for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) h[i] = h[i] + g * value[i];
}

}  // namespace

cudaError_t gather_e4m3_e8m0_256(const std::uint8_t* table, const std::uint64_t* ids, std::uint32_t count,
                                std::uint8_t* out, cudaStream_t stream) {
    engram_gather_kernel<<<(count + 7U) / 8U, 256, 0, stream>>>(table, ids, count, out);
    return cudaGetLastError();
}

cudaError_t decode_e4m3_e8m0_256_bf16(const std::uint8_t* rows, std::uint32_t count, std::size_t values, float* out,
                                     cudaStream_t stream) {
    engram_decode_kernel<<<static_cast<unsigned>((values + 255U) / 256U), 256, 0, stream>>>(rows, count, out);
    return cudaGetLastError();
}

cudaError_t inject_folded_four(const InjectView& v, cudaStream_t stream) {
    if (v.form != InjectForm::folded || v.copies != 4U || v.gate_off != nullptr ||
        v.rows == 0U || v.hidden == 0U || (v.hidden + inject_chunk - 1U) / inject_chunk > folded_max_chunks)
        return cudaErrorInvalidValue;
    engram_inject_kernel<<<dim3(v.rows, 4), kInjectThreads, 0, stream>>>(
        v.stream, v.kv, v.w0, v.w1, v.hidden, v.eps, inv_sqrt_hidden_of(v.hidden));
    return cudaGetLastError();
}

}  // namespace strix::engram::cuda
