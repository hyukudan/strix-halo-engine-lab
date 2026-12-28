// Fast warp-shuffle RMSNorm + partial RoPE (replaces 52 MB bit-table gathers in amd_rsqrtf + 8-step LDS tree!).
template <unsigned HD>
__global__ __launch_bounds__(HD) void norm_rope_fast_kernel(
    float* __restrict__ values, std::uint64_t row_stride, std::uint32_t head_stride,
    const float* __restrict__ norm, std::uint64_t first_position, const float2* __restrict__ cs) {
    const auto head = blockIdx.x, row = blockIdx.y, f = threadIdx.x;
    const auto lane = f & 31U, warp = f >> 5U;
    float* v = values + row * row_stride + static_cast<std::uint64_t>(head) * head_stride;
    const float x = v[f];
    float sq = x * x;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(kFull, sq, d);
    __shared__ float wsum[HD / 32U];
    __shared__ float rot_buf[kRotaryDim];
    if (lane == 0U) wsum[warp] = sq;
    __syncthreads();
    float tot = 0.0F;
#pragma unroll
    for (unsigned w = 0; w < HD / 32U; ++w) tot += wsum[w];
    const float inv = rsqrtf(tot * (1.0F / static_cast<float>(HD)) + kEpsilon);
    const float y = round_bf16((x * inv) * norm[f]);
    if (f < kRotaryDim) rot_buf[f] = y;
    __syncthreads();
    float res = y;
    if (f < kRotaryDim) {
        const auto pair = f % kRotaryPairs;
        const float2 c = cs[(first_position + row) * kRotaryPairs + pair];
        res = f < kRotaryPairs ? fmaf(-rot_buf[f + kRotaryPairs], c.y, y * c.x)
                               : fmaf(rot_buf[f - kRotaryPairs], c.y, y * c.x);
    }
    v[f] = round_bf16(res);
}
