__global__ __launch_bounds__(128) void indexer_bf16_tc_kernel(
    const std::uint16_t* __restrict__ hidden, std::uint32_t rows,
    const std::uint16_t* __restrict__ q_proj, const std::uint16_t* __restrict__ k_proj,
    float* __restrict__ q_out, float* __restrict__ k_out) {
    extern __shared__ __align__(16) unsigned char smem[];
    const unsigned tid = threadIdx.x, warp = tid >> 5U, lane = tid & 31U;
    const unsigned wm = warp >> 1U, wn = warp & 1U;  // 2x2 warps -> 32x32 each
    const unsigned row0 = blockIdx.x * BM;
    const unsigned out0 = blockIdx.y * BN;
    const bool is_k = out0 >= kIndexQWidth;
    const std::uint16_t* w_base = is_k ? (k_proj + static_cast<std::size_t>(out0 - kIndexQWidth) * kHidden)
                                       : (q_proj + static_cast<std::size_t>(out0) * kHidden);
    float* y_base = is_k ? k_out : q_out;
    const unsigned y_stride = is_k ? kIndexDim : kIndexQWidth;
    const unsigned y_col0 = is_k ? (out0 - kIndexQWidth) : out0;

    auto load_stage = [&](unsigned k0, unsigned stage) {
        std::uint16_t* sa = reinterpret_cast<std::uint16_t*>(smem + stage * kStageBytes);
        std::uint16_t* sb = sa + BM * kSmemPitch;
        // BM*BK / 8 = 64*32/8 = 256 int4 copies, 2 per thread
#pragma unroll
        for (unsigned i = 0; i < 2U; ++i) {
            const unsigned idx = tid + i * 128U;
            const unsigned r = idx >> 2U, c8 = (idx & 3U) * 8U;
            const unsigned gr = row0 + r;
            if (gr < rows) cp16(sa + r * kSmemPitch + c8, hidden + static_cast<std::size_t>(gr) * kHidden + k0 + c8);
            else *reinterpret_cast<uint4*>(sa + r * kSmemPitch + c8) = make_uint4(0, 0, 0, 0);
            cp16(sb + r * kSmemPitch + c8, w_base + static_cast<std::size_t>(r) * kHidden + k0 + c8);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float acc[2][4][4] = {};
    constexpr unsigned kSteps = kHidden / BK;
    load_stage(0U, 0U);
    for (unsigned s = 0; s < kSteps; ++s) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const std::uint16_t* sa = reinterpret_cast<const std::uint16_t*>(smem + (s & 1U) * kStageBytes);
        const std::uint16_t* sb = sa + BM * kSmemPitch;
#pragma unroll
        for (unsigned ks = 0; ks < BK; ks += 16U) {
            unsigned a[2][4], b[4][2];
#pragma unroll
            for (unsigned m = 0; m < 2U; ++m) {
                const unsigned ar = wm * 32U + m * 16U + (lane & 15U);
                const unsigned ac = ks + ((lane >> 4U) * 8U);
                ldsm_x4(a[m], sa + ar * kSmemPitch + ac);
            }
#pragma unroll
            for (unsigned n = 0; n < 4U; ++n) {
                const unsigned br = wn * 32U + n * 8U + (lane & 7U);
                const unsigned bc = ks + (((lane >> 3U) & 1U) * 8U);
                ldsm_x2(b[n], sb + br * kSmemPitch + bc);
            }
#pragma unroll
            for (unsigned m = 0; m < 2U; ++m)
#pragma unroll
                for (unsigned n = 0; n < 4U; ++n)
                    mma_bf16(acc[m][n], a[m], b[n]);
        }
        __syncthreads();
        if (s + 1U < kSteps) load_stage((s + 1U) * BK, (s + 1U) & 1U);
    }
    const unsigned g = lane >> 2U, t = lane & 3U;
    auto rbf16 = [](float v) -> float {
        const std::uint32_t b = __float_as_uint(v);
        return __uint_as_float(((b + 0x7fffU + ((b >> 16) & 1U)) >> 16) << 16);
    };
#pragma unroll
    for (unsigned m = 0; m < 2U; ++m) {
        const unsigned r0 = row0 + wm * 32U + m * 16U + g;
        const unsigned r1 = r0 + 8U;
#pragma unroll
        for (unsigned n = 0; n < 4U; ++n) {
            const unsigned c = y_col0 + wn * 32U + n * 8U + 2U * t;
            if (r0 < rows) *reinterpret_cast<float2*>(y_base + static_cast<std::size_t>(r0) * y_stride + c) = make_float2(rbf16(acc[m][n][0]), rbf16(acc[m][n][1]));
            if (r1 < rows) *reinterpret_cast<float2*>(y_base + static_cast<std::size_t>(r1) * y_stride + c) = make_float2(rbf16(acc[m][n][2]), rbf16(acc[m][n][3]));
        }
    }
}
