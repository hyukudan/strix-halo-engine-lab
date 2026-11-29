// Q8 language-model head. The binding supplies the activation width, conversion and dot-product order.

// ---------------------------------------------------------------------------------------------------------------------
// [L] prefetch8_wave_q8_lm_head_kernel<u16, 8> (hip_lm_head_launcher.hip:475-520): warp per vocab row; lane L leaf l
// accumulates partial[l] = fma(x[c + 8L + l], scale * code, partial[l]) over chunks c = 0, 256, ..., 2304; then
// for d = 16, 8, 4, 2, 1: lanes < d add lane + d; lane 0: p0+=p4, p1+=p5, p2+=p6, p3+=p7; p0+=p2, p1+=p3; p0+=p1.
__global__ __launch_bounds__(256) void lm_head_kernel(const std::uint16_t* __restrict__ hidden, const unsigned char* __restrict__ w,
    std::uint32_t vocab, float* __restrict__ logits) {
    __shared__ float x[kHidden];
    for (unsigned f = threadIdx.x; f < kHidden; f += blockDim.x) x[f] = bf16_to_float(hidden[f]);
    __syncthreads();
    const unsigned row = blockIdx.x * 8U + threadIdx.x / 32U, lane = threadIdx.x % 32U;
    if (row >= vocab) return;
    const unsigned char* blocks = w + static_cast<std::size_t>(row) * (kHidden / 32U) * 34U;
    float partial[8];
#pragma unroll
    for (unsigned l = 0; l < 8U; ++l) partial[l] = 0.0F;
#pragma unroll
    for (unsigned chunk = 0; chunk < kHidden; chunk += 256U) {
        const unsigned feature = chunk + 8U * lane;
        const unsigned char* block = blocks + (feature / 32U) * 34U;
        const std::uint16_t* h = reinterpret_cast<const std::uint16_t*>(block);  // block offsets are even
        const float scale = half_bits_to_float(h[0]);
        const unsigned o = 1U + (feature % 32U) / 2U;
        const std::uint16_t c01 = h[o], c23 = h[o + 1U], c45 = h[o + 2U], c67 = h[o + 3U];
        const std::uint16_t pairs[4] = {c01, c23, c45, c67};
#pragma unroll
        for (unsigned l = 0; l < 8U; ++l) {
            const signed char code = static_cast<signed char>((pairs[l / 2U] >> (8U * (l % 2U))) & 255U);
            partial[l] = __fmaf_rn(x[feature + l], __fmul_rn(scale, static_cast<float>(code)), partial[l]);
        }
    }
#pragma unroll
    for (unsigned d = 16U; d > 0U; d /= 2U)
#pragma unroll
        for (unsigned l = 0; l < 8U; ++l) {
            const float partner = __shfl_down_sync(0xffffffffU, partial[l], d);
            if (lane < d) partial[l] = __fadd_rn(partial[l], partner);
        }
    if (lane == 0U) {
        partial[0] = __fadd_rn(partial[0], partial[4]); partial[1] = __fadd_rn(partial[1], partial[5]);
        partial[2] = __fadd_rn(partial[2], partial[6]); partial[3] = __fadd_rn(partial[3], partial[7]);
        partial[0] = __fadd_rn(partial[0], partial[2]); partial[1] = __fadd_rn(partial[1], partial[3]);
        partial[0] = __fadd_rn(partial[0], partial[1]);
        logits[row] = partial[0];
    }
}

// lm_head_kernel for R rows sharing each weight read: row r's partials, leaf order and reduction tree are exactly the
// one-row kernel's (the HIP rows variant keeps the same DAG, hip_lm_head_launcher.hip:573-664). RPW vocab rows per warp
// (STRIX_QRTX_HEAD_ROWS_TILE, default 8; 1 = the old form): the R x 5 KB BF16 staging was done per 8 vocab rows (about
// twice the weight bytes from L2 at R = 8); with RPW = 8 once per 64, and the 8 features of a lane are one 16-byte LDS.
// Same values, same chains: bit-identical.
template <unsigned R, unsigned RPW>
__global__ __launch_bounds__(256) void lm_head_rows_kernel(const std::uint16_t* __restrict__ hidden, std::uint64_t hidden_stride,
    const unsigned char* __restrict__ w, std::uint32_t vocab, float* __restrict__ logits, std::uint64_t logits_stride) {
    __shared__ __align__(16) std::uint16_t xs[R][kHidden];
    for (unsigned i = threadIdx.x; i < R * kHidden; i += blockDim.x)
        xs[i / kHidden][i % kHidden] = hidden[static_cast<std::size_t>(i / kHidden) * hidden_stride + i % kHidden];
    __syncthreads();
    const unsigned lane = threadIdx.x % 32U;
    for (unsigned it = 0; it < RPW; ++it) {
    const unsigned row = (blockIdx.x * RPW + it) * 8U + threadIdx.x / 32U;
    if (row >= vocab) return;
    const unsigned char* blocks = w + static_cast<std::size_t>(row) * (kHidden / 32U) * 34U;
    float partial[R][8];
#pragma unroll
    for (unsigned r = 0; r < R; ++r)
#pragma unroll
        for (unsigned l = 0; l < 8U; ++l) partial[r][l] = 0.0F;
#pragma unroll
    for (unsigned chunk = 0; chunk < kHidden; chunk += 256U) {
        const unsigned feature = chunk + 8U * lane;
        const unsigned char* block = blocks + (feature / 32U) * 34U;
        const std::uint16_t* h = reinterpret_cast<const std::uint16_t*>(block);
        const float scale = half_bits_to_float(h[0]);
        const unsigned o = 1U + (feature % 32U) / 2U;
        const std::uint16_t pairs[4] = {h[o], h[o + 1U], h[o + 2U], h[o + 3U]};
        float coef[8];
#pragma unroll
        for (unsigned l = 0; l < 8U; ++l)
            coef[l] = __fmul_rn(scale, static_cast<float>(static_cast<signed char>((pairs[l / 2U] >> (8U * (l % 2U))) & 255U)));
#pragma unroll
        for (unsigned r = 0; r < R; ++r) {
            std::uint16_t xv[8];
            if constexpr (RPW > 1U) {
                const uint4 v = *reinterpret_cast<const uint4*>(&xs[r][feature]);
                const std::uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (unsigned l = 0; l < 8U; ++l) xv[l] = static_cast<std::uint16_t>(u[l / 2U] >> (16U * (l % 2U)));
            } else {
#pragma unroll
                for (unsigned l = 0; l < 8U; ++l) xv[l] = xs[r][feature + l];
            }
#pragma unroll
            for (unsigned l = 0; l < 8U; ++l) partial[r][l] = __fmaf_rn(bf16_to_float(xv[l]), coef[l], partial[r][l]);
        }
    }
#pragma unroll
    for (unsigned r = 0; r < R; ++r) {
#pragma unroll
        for (unsigned d = 16U; d > 0U; d /= 2U)
#pragma unroll
            for (unsigned l = 0; l < 8U; ++l) {
                const float partner = __shfl_down_sync(0xffffffffU, partial[r][l], d);
                if (lane < d) partial[r][l] = __fadd_rn(partial[r][l], partner);
            }
        if (lane == 0U) {
            float* p = partial[r];
            p[0] = __fadd_rn(p[0], p[4]); p[1] = __fadd_rn(p[1], p[5]);
            p[2] = __fadd_rn(p[2], p[6]); p[3] = __fadd_rn(p[3], p[7]);
            p[0] = __fadd_rn(p[0], p[2]); p[1] = __fadd_rn(p[1], p[3]);
            p[0] = __fadd_rn(p[0], p[1]);
            logits[static_cast<std::size_t>(r) * logits_stride + row] = p[0];
        }
    }
    }
}

unsigned blocks_for(std::size_t total, unsigned threads) { return static_cast<unsigned>((total + threads - 1U) / threads); }
