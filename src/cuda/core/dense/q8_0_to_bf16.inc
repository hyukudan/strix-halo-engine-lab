__global__ __launch_bounds__(256) void dequant_q8_0_to_bf16_kernel(
    const std::uint8_t* __restrict__ src, __nv_bfloat16* __restrict__ dst, std::uint64_t total_blocks) {
    const std::uint64_t blk = static_cast<std::uint64_t>(blockIdx.x) * 8U + (threadIdx.x >> 5U);
    if (blk >= total_blocks) return;
    const unsigned lane = threadIdx.x & 31U;
    const std::uint8_t* b = src + blk * 34ULL;
    const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(b[0]) | (static_cast<unsigned short>(b[1]) << 8U)));
    const float v = d * static_cast<float>(reinterpret_cast<const std::int8_t*>(b + 2)[lane]);
    dst[blk * 32ULL + lane] = __float2bfloat16_rn(v);
}
