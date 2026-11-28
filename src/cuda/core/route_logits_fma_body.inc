// Sequential-FMA router logits, with tiled and row-shaped CUDA schedules.

// ---------------------------------------------------------------------------------------------------------------------
// Router logits (lanes_tiles_moe_route_logits_kernel, hip_moe_route_launcher.hip:1280-1336): per (row, expert) one
// chain sum = fma(x_f, w_f, sum), f = 0..2559 ascending from 0. CUDA: 64 rows x 64 experts per block, 4 x 4 outputs
// per thread, K staged 32 at a time in shared memory; each output keeps its own sequential chain.
constexpr unsigned kRtRows = 64U, kRtExperts = 64U, kRtK = 32U;
__global__ __launch_bounds__(256) void route_logits_kernel(const std::uint16_t* __restrict__ hidden, const float* __restrict__ w,
    std::uint32_t rows, float* __restrict__ logits) {
    __shared__ __align__(16) float xs[kRtK][kRtRows + 4U];  // +4: fewer bank conflicts on the transposing stores
    __shared__ __align__(16) float ws[kRtK][kRtExperts + 4U];
    const unsigned tx = threadIdx.x % 16U, ty = threadIdx.x / 16U;
    const unsigned row0 = blockIdx.x * kRtRows, e0 = blockIdx.y * kRtExperts;
    float acc[4][4];
#pragma unroll
    for (unsigned i = 0; i < 4U; ++i)
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) acc[i][j] = 0.0F;
    for (unsigned k0 = 0; k0 < kHidden; k0 += kRtK) {
#pragma unroll
        for (unsigned m = 0; m < 8U; ++m) {
            const unsigned idx = threadIdx.x + 256U * m, r = idx / kRtK, k = idx % kRtK;
            xs[k][r] = row0 + r < rows ? bf16_to_float(hidden[static_cast<std::size_t>(row0 + r) * kHidden + k0 + k]) : 0.0F;
            ws[k][r] = w[static_cast<std::size_t>(e0 + r) * kHidden + k0 + k];
        }
        __syncthreads();
#pragma unroll
        for (unsigned k = 0; k < kRtK; ++k) {
            const float4 a = *reinterpret_cast<const float4*>(&xs[k][ty * 4U]);
            const float4 b = *reinterpret_cast<const float4*>(&ws[k][tx * 4U]);
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (unsigned i = 0; i < 4U; ++i)
#pragma unroll
                for (unsigned j = 0; j < 4U; ++j) acc[i][j] = __fmaf_rn(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned i = 0; i < 4U; ++i) {
        const unsigned r = row0 + ty * 4U + i;
        if (r >= rows) continue;
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) logits[static_cast<std::size_t>(r) * kExperts + e0 + tx * 4U + j] = acc[i][j];
    }
}

// Router logits for R rows: block = 4 experts (128 blocks); its 4 x 2560 FP32 weights and the R rows are staged in
// shared memory in one go, then the sequential chain over f ascending from 0 runs per (expert, row). SPLIT (default,
// STRIX_QRTX_ROUTE_SPLIT=0 = the old form): thread (e, r) < 4 R owns one chain (was: thread e < 4 ran all R chains,
// 2560 x R FMAs on 4 lanes); row pitch 2562 BF16 so the R chains read distinct banks. Same chains, bit-identical.
constexpr unsigned kRtePerBlock = 4U, kRtePitch = kHidden + 1U;   // +1: the 4 chains read distinct banks
template <unsigned R, bool SPLIT>
__global__ __launch_bounds__(256) void route_logits_rows_kernel(const std::uint16_t* __restrict__ hidden, const float* __restrict__ w,
    float* __restrict__ logits) {
    constexpr unsigned kXs = SPLIT ? kHidden + 2U : kHidden;
    extern __shared__ float rt_smem[];
    float* ws = rt_smem;                                   // [4][kRtePitch]
    auto* xs = reinterpret_cast<std::uint16_t*>(rt_smem + kRtePerBlock * kRtePitch);   // BF16 [R][kXs]
    const unsigned e0 = blockIdx.x * kRtePerBlock;
    for (unsigned i = threadIdx.x; i < kRtePerBlock * kHidden; i += 256U)
        ws[(i / kHidden) * kRtePitch + i % kHidden] = w[static_cast<std::size_t>(e0) * kHidden + i];
    for (unsigned i = threadIdx.x; i < R * kHidden; i += 256U) xs[(i / kHidden) * kXs + i % kHidden] = hidden[i];
    __syncthreads();
    if constexpr (SPLIT) {
        if (threadIdx.x >= kRtePerBlock * R) return;
        const unsigned e = threadIdx.x / R, r = threadIdx.x % R;
        const float* we = ws + e * kRtePitch;
        const std::uint16_t* xr = xs + r * kXs;
        float acc = 0.0F;
#pragma unroll 8
        for (unsigned k = 0; k < kHidden; ++k) acc = __fmaf_rn(bf16_to_float(xr[k]), we[k], acc);
        logits[static_cast<std::size_t>(r) * kExperts + e0 + e] = acc;
    } else {
        if (threadIdx.x >= kRtePerBlock) return;
        const float* we = ws + threadIdx.x * kRtePitch;
        float acc[R];
#pragma unroll
        for (unsigned r = 0; r < R; ++r) acc[r] = 0.0F;
#pragma unroll 8
        for (unsigned k = 0; k < kHidden; ++k) {
            const float wv = we[k];
#pragma unroll
            for (unsigned r = 0; r < R; ++r) acc[r] = __fmaf_rn(bf16_to_float(xs[r * kHidden + k]), wv, acc[r]);
        }
#pragma unroll
        for (unsigned r = 0; r < R; ++r) logits[static_cast<std::size_t>(r) * kExperts + e0 + threadIdx.x] = acc[r];
    }
}

// Latency-hiding forms of the decode router and HC-up kernels (STRIX_QRTX_ROUTE_PIPE,
// STRIX_QRTX_HC_OUT_REG; default on). Same FP32 chains in the same order as the kernels above.
__device__ __forceinline__ void hc_cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))), "l"(src)
                 : "memory");
}
__device__ __forceinline__ void hc_cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void hc_cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }

// Router logits: block = 4 experts (128 blocks, 128 threads). The 4 x 2560 FP32 weights and the R BF16 rows are staged with
// 16 B cp.async in 10 chunks of 256 k, ALL issued up front (10 MB in flight card-wide); the chain threads (e, r) < 4 R
// wait chunk by chunk and run the same serial fmaf chain k = 0..2559 from 0, 8 k per LDS.128 pair.
constexpr unsigned kRtvChunk = 256U, kRtvChunks = kHidden / kRtvChunk, kRtvWP = kHidden + 4U, kRtvXP = kHidden + 8U;
// One 256-k chunk of the pipelined router chain, then the next (compile-time recursion: wait_group needs an immediate).
template <unsigned C>
__device__ __forceinline__ void route_pipe_chunk(const float* wrow, const std::uint16_t* xrow, bool chain, float& acc) {
    hc_cp_wait<static_cast<int>(kRtvChunks - 1U - C)>();
    __syncthreads();
    if (chain) {
        const float4* wp = reinterpret_cast<const float4*>(wrow + C * kRtvChunk);
        const uint4* xp = reinterpret_cast<const uint4*>(xrow + C * kRtvChunk);
#pragma unroll 4
        for (unsigned g = 0; g < kRtvChunk / 8U; ++g) {
            const uint4 xv = xp[g];
            const float4 a = wp[2U * g], b = wp[2U * g + 1U];
            acc = __fmaf_rn(__uint_as_float(xv.x << 16U), a.x, acc);
            acc = __fmaf_rn(__uint_as_float(xv.x & 0xffff0000U), a.y, acc);
            acc = __fmaf_rn(__uint_as_float(xv.y << 16U), a.z, acc);
            acc = __fmaf_rn(__uint_as_float(xv.y & 0xffff0000U), a.w, acc);
            acc = __fmaf_rn(__uint_as_float(xv.z << 16U), b.x, acc);
            acc = __fmaf_rn(__uint_as_float(xv.z & 0xffff0000U), b.y, acc);
            acc = __fmaf_rn(__uint_as_float(xv.w << 16U), b.z, acc);
            acc = __fmaf_rn(__uint_as_float(xv.w & 0xffff0000U), b.w, acc);
        }
    }
    if constexpr (C + 1U < kRtvChunks) route_pipe_chunk<C + 1U>(wrow, xrow, chain, acc);
}
template <unsigned R>
__global__ __launch_bounds__(128) void route_logits_pipe_kernel(const std::uint16_t* __restrict__ hidden, const float* __restrict__ w,
    float* __restrict__ logits) {
    extern __shared__ __align__(16) float rtv_smem[];
    float* ws = rtv_smem;                                                                  // [4][kRtvWP]
    auto* xs = reinterpret_cast<std::uint16_t*>(rtv_smem + kRtePerBlock * kRtvWP);          // BF16 [R][kRtvXP]
    const unsigned e0 = blockIdx.x * kRtePerBlock, tid = threadIdx.x;
#pragma unroll
    for (unsigned c = 0; c < kRtvChunks; ++c) {
        for (unsigned i = tid; i < kRtePerBlock * (kRtvChunk / 4U); i += 128U) {
            const unsigned e = i / (kRtvChunk / 4U), v = i % (kRtvChunk / 4U);
            hc_cp16(ws + e * kRtvWP + c * kRtvChunk + v * 4U, w + static_cast<std::size_t>(e0 + e) * kHidden + c * kRtvChunk + v * 4U);
        }
        for (unsigned i = tid; i < R * (kRtvChunk / 8U); i += 128U) {
            const unsigned r = i / (kRtvChunk / 8U), v = i % (kRtvChunk / 8U);
            hc_cp16(xs + r * kRtvXP + c * kRtvChunk + v * 8U, hidden + static_cast<std::size_t>(r) * kHidden + c * kRtvChunk + v * 8U);
        }
        hc_cp_commit();
    }
    const unsigned e = tid / R, r = tid % R;
    const bool chain = tid < kRtePerBlock * R;
    float acc = 0.0F;
    route_pipe_chunk<0U>(ws + e * kRtvWP, xs + r * kRtvXP, chain, acc);
    if (chain) logits[static_cast<std::size_t>(r) * kExperts + e0 + e] = acc;
}
