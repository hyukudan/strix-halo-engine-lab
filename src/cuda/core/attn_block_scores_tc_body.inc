// Fast BF16 Tensor Core ReLU block scorer (replaces 7.4 ms scalar FP32 tree_relu_tile!).
// Computes scores[r, g] = sum_{h=0..3} max(0, dot(q[r, h], k[g])) / sqrt(128) in a single pass with zero intermediate DRAM traffic.
constexpr unsigned kBlkM = 64U, kBlkN = 64U, kBlkPitch = kIndexDim + 8U;  // 136 bf16 (272 B)
__global__ __launch_bounds__(128) void block_scores_bf16_tc_kernel(
    const float* __restrict__ q_all, std::uint32_t rows, std::uint64_t first_position,
    const float* __restrict__ k_all, std::uint32_t groups,
    float* __restrict__ scores, std::uint32_t max_blocks) {
    __shared__ __align__(16) std::uint16_t ks[kBlkN][kBlkPitch];
    __shared__ __align__(16) std::uint16_t qs[kBlkM][kBlkPitch];
    const unsigned tid = threadIdx.x, warp = tid >> 5U, lane = tid & 31U;
    const unsigned g = lane >> 2U, t = lane & 3U;
    const unsigned b0 = blockIdx.x * kBlkN;
    const unsigned r0 = blockIdx.y * kBlkM;
    if (r0 >= rows || b0 >= groups) return;
    // Causal early exit if even the last row in this tile cannot see block b0.
    const std::uint64_t last_pos = first_position + min(rows - 1U, r0 + kBlkM - 1U);
    const unsigned last_lim = static_cast<unsigned>((last_pos + 1ULL) / kRatio);
    if (last_lim <= kTopK || b0 >= last_lim) return;

    // Load pooled keys K [64, 128] FP32 -> BF16 once for all 4 index heads.
    for (unsigned idx = tid; idx < kBlkN * (kIndexDim / 4U); idx += 128U) {
        const unsigned j = idx >> 5U, f = (idx & 31U) * 4U;
        const unsigned blk = b0 + j;
        float4 v = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        if (blk < groups) v = *reinterpret_cast<const float4*>(k_all + static_cast<std::size_t>(blk) * kIndexDim + f);
        *reinterpret_cast<unsigned*>(&ks[j][f]) = pack_bf16(v.x, v.y);
        *reinterpret_cast<unsigned*>(&ks[j][f + 2U]) = pack_bf16(v.z, v.w);
    }
    // 4 warps cover 4 x 16 = 64 rows, ALL 64 key blocks (8 m16n8 tiles!).
    const unsigned wm = warp * 16U;
    float total[8][4]{};
    const unsigned mm = lane >> 3U, rr = lane & 7U;
    __syncthreads();
    // Loop over the 4 index heads, accumulating ReLU(q_h . k) directly in registers!
    for (unsigned h = 0; h < kIndexHeads; ++h) {
        for (unsigned idx = tid; idx < kBlkM * (kIndexDim / 4U); idx += 128U) {
            const unsigned r = idx >> 5U, f = (idx & 31U) * 4U;
            const unsigned gr = r0 + r;
            float4 v = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
            if (gr < rows) v = *reinterpret_cast<const float4*>(q_all + static_cast<std::size_t>(gr) * kIndexQWidth + h * kIndexDim + f);
            *reinterpret_cast<unsigned*>(&qs[r][f]) = pack_bf16(v.x, v.y);
            *reinterpret_cast<unsigned*>(&qs[r][f + 2U]) = pack_bf16(v.z, v.w);
        }
        __syncthreads();
        float acc[8][4]{};
        const std::uint16_t* qp = &qs[wm + (lane & 15U)][(lane >> 4U) * 8U];
#pragma unroll
        for (unsigned ks_i = 0; ks_i < kIndexDim / 16U; ++ks_i) {
            unsigned qa[4];
            ldsm_x4(qa, qp + ks_i * 16U);
#pragma unroll
            for (unsigned n2 = 0; n2 < 4U; ++n2) {
                unsigned kb[4];
                ldsm_x4(kb, &ks[n2 * 16U + (mm >> 1U) * 8U + rr][(mm & 1U) * 8U + ks_i * 16U]);
                mma_bf16(acc[2U * n2], qa, kb[0], kb[1]);
                mma_bf16(acc[2U * n2 + 1U], qa, kb[2], kb[3]);
            }
        }
#pragma unroll
        for (unsigned nt = 0; nt < 8U; ++nt)
#pragma unroll
            for (unsigned e = 0; e < 4U; ++e)
                total[nt][e] += fmaxf(acc[nt][e], 0.0F);
        __syncthreads();
    }
    const float inv_sqrt_d = 0.08838834764831845F;  // 1 / sqrt(128)
    const unsigned row_a = r0 + wm + g;
    const unsigned row_b = row_a + 8U;
    const unsigned lim_a = row_a < rows ? static_cast<unsigned>((first_position + row_a + 1ULL) / kRatio) : 0U;
    const unsigned lim_b = row_b < rows ? static_cast<unsigned>((first_position + row_b + 1ULL) / kRatio) : 0U;
#pragma unroll
    for (unsigned nt = 0; nt < 8U; ++nt) {
        const unsigned blk0 = b0 + nt * 8U + 2U * t;
        if (lim_a > kTopK && blk0 < lim_a) {
            float* dst = scores + static_cast<std::size_t>(row_a) * max_blocks + blk0;
            dst[0] = total[nt][0] * inv_sqrt_d;
            if (blk0 + 1U < lim_a) dst[1] = total[nt][1] * inv_sqrt_d;
        }
        if (lim_b > kTopK && blk0 < lim_b) {
            float* dst = scores + static_cast<std::size_t>(row_b) * max_blocks + blk0;
            dst[0] = total[nt][2] * inv_sqrt_d;
            if (blk0 + 1U < lim_b) dst[1] = total[nt][3] * inv_sqrt_d;
        }
    }
}
