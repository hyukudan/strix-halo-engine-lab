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

__global__ __launch_bounds__(256) void f32_to_bf16_strided_kernel(
    const float* __restrict__ src, std::uint64_t src_stride,
    __nv_bfloat16* __restrict__ dst, std::uint32_t rows, std::uint32_t width) {
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t col = blockIdx.x * 256U + threadIdx.x;
    if (row >= rows || col >= width) return;
    dst[static_cast<std::size_t>(row) * width + col] = __float2bfloat16_rn(src[static_cast<std::size_t>(row) * src_stride + col]);
}

__global__ __launch_bounds__(256) void round_f32_to_bf16_in_f32_kernel(
    float* __restrict__ data, std::uint64_t stride, std::uint32_t rows, std::uint32_t width) {
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t col4 = blockIdx.x * 256U + threadIdx.x;
    if (row >= rows || col4 * 4U >= width) return;
    float4* p = reinterpret_cast<float4*>(data + static_cast<std::size_t>(row) * stride) + col4;
    float4 v = *p;
    v.x = __bfloat162float(__float2bfloat16_rn(v.x));
    v.y = __bfloat162float(__float2bfloat16_rn(v.y));
    v.z = __bfloat162float(__float2bfloat16_rn(v.z));
    v.w = __bfloat162float(__float2bfloat16_rn(v.w));
    *p = v;
}

__global__ __launch_bounds__(256) void gate_f32_to_bf16_kernel(
    const float* __restrict__ src, std::uint64_t src_stride,
    const float* __restrict__ gate, std::uint64_t gate_stride,
    std::uint16_t* __restrict__ dst, std::uint64_t dst_stride,
    std::uint32_t rows, std::uint32_t width) {
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t col = blockIdx.x * 256U + threadIdx.x;
    if (row >= rows || col >= width) return;
    const float g = gate[static_cast<std::size_t>(row) * gate_stride];
    const __nv_bfloat16 b = __float2bfloat16_rn(g * src[static_cast<std::size_t>(row) * src_stride + col]);
    dst[static_cast<std::size_t>(row) * dst_stride + col] = *reinterpret_cast<const std::uint16_t*>(&b);
}

// Vectorized write-only BF16 -> FP32 unpack (replaces FP32 GEMM write + FP32 read + FP32 write round-trip!).
__global__ __launch_bounds__(256) void bf16_to_f32_strided_vec_kernel(
    const __nv_bfloat16* __restrict__ src, std::uint64_t src_stride,
    float* __restrict__ dst, std::uint64_t dst_stride, std::uint32_t rows, std::uint32_t width) {
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t col8 = blockIdx.x * 256U + threadIdx.x;
    if (row >= rows || col8 * 8U >= width) return;
    const uint4 packed = reinterpret_cast<const uint4*>(src + static_cast<std::size_t>(row) * src_stride)[col8];
    const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&packed);
    const float2 f0 = __bfloat1622float2(b2[0]);
    const float2 f1 = __bfloat1622float2(b2[1]);
    const float2 f2 = __bfloat1622float2(b2[2]);
    const float2 f3 = __bfloat1622float2(b2[3]);
    float4* out = reinterpret_cast<float4*>(dst + static_cast<std::size_t>(row) * dst_stride + col8 * 8U);
    out[0] = make_float4(f0.x, f0.y, f1.x, f1.y);
    out[1] = make_float4(f2.x, f2.y, f3.x, f3.y);
}

__global__ __launch_bounds__(256) void f32_to_bf16_strided_vec_kernel(
    const float* __restrict__ src, std::uint64_t src_stride,
    __nv_bfloat16* __restrict__ dst, std::uint32_t rows, std::uint32_t width) {
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t col8 = blockIdx.x * 256U + threadIdx.x;
    if (row >= rows || col8 * 8U >= width) return;
    const float4* in = reinterpret_cast<const float4*>(src + static_cast<std::size_t>(row) * src_stride + col8 * 8U);
    const float4 a = in[0], b = in[1];
    uint4 out;
    auto* b2 = reinterpret_cast<__nv_bfloat162*>(&out);
    b2[0] = __floats2bfloat162_rn(a.x, a.y);
    b2[1] = __floats2bfloat162_rn(a.z, a.w);
    b2[2] = __floats2bfloat162_rn(b.x, b.y);
    b2[3] = __floats2bfloat162_rn(b.z, b.w);
    reinterpret_cast<uint4*>(dst + static_cast<std::size_t>(row) * width)[col8] = out;
}

__global__ __launch_bounds__(256) void gate_bf16_to_bf16_vec_kernel(
    const __nv_bfloat16* __restrict__ src, std::uint64_t src_stride,
    const float* __restrict__ gate, std::uint64_t gate_stride,
    std::uint16_t* __restrict__ dst, std::uint64_t dst_stride,
    std::uint32_t rows, std::uint32_t width) {
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t col8 = blockIdx.x * 256U + threadIdx.x;
    if (row >= rows || col8 * 8U >= width) return;
    const float g = gate[static_cast<std::size_t>(row) * gate_stride];
    const uint4 v = reinterpret_cast<const uint4*>(src + static_cast<std::size_t>(row) * src_stride)[col8];
    const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    uint4 o;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 f = __bfloat1622float2(b2[k]);
        ob[k] = __floats2bfloat162_rn(g * f.x, g * f.y);
    }
    reinterpret_cast<uint4*>(dst + static_cast<std::size_t>(row) * dst_stride)[col8] = o;
}
