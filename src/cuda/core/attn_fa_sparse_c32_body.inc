// Sparse FlashAttention for 8-row union tiles (4 paired warps = 8 warps = 256 threads, Chunk=32 keys, full M16!).
// Fetches each K/V row ONCE per 8 query rows (~2x fewer L2/DRAM gathers vs Rows=4) with half the barriers vs Chunk=16.
__global__ __launch_bounds__(256, 1) void fa_sparse_c32_kernel(
    const float* __restrict__ q_gate, std::uint32_t rows,
    const std::uint32_t* __restrict__ tok_all, const std::uint8_t* __restrict__ mask_all, const std::uint32_t* __restrict__ count_all,
    const std::uint16_t* __restrict__ kv, float* __restrict__ output) {
    extern __shared__ __align__(16) std::uint16_t smem[];
    const unsigned tid = threadIdx.x, warp = tid >> 5U, lane = tid & 31U;
    const unsigned kvh = blockIdx.x, tile = blockIdx.y;
    const unsigned tile_r0 = tile * kRows8;
    const unsigned pair = warp >> 1U, half = warp & 1U;
    const unsigned row0 = tile_r0 + pair * 2U;
    const unsigned row1 = row0 + 1U;
    const unsigned col0 = half * 128U;
    const unsigned g = lane >> 2U, t = lane & 3U;

    std::uint16_t* const qs = smem + pair * 16U * kPitch;
    for (unsigned i = half * 32U + lane; i < 16U * kD; i += 64U) {
        const unsigned h16 = i / kD, d = i % kD;
        const unsigned qrow = row0 + (h16 >> 3U);
        const unsigned head = kvh * kG + (h16 & 7U);
        float x = 0.0F;
        if (qrow < rows) x = q_gate[static_cast<std::uint64_t>(qrow) * kQGateWidth + static_cast<std::uint64_t>(head) * kD * 2ULL + d];
        qs[h16 * kPitch + d] = static_cast<std::uint16_t>(pack_bf16(x, 0.0F) & 0xffffU);
    }
    __syncthreads();
    unsigned qa[kD / 16U][4];
    {
        const std::uint16_t* qp = qs + (lane & 15U) * kPitch + (lane >> 4U) * 8U;
#pragma unroll
        for (unsigned ks = 0; ks < kD / 16U; ++ks) ldsm_x4(qa[ks], qp + ks * 16U);
    }
    __syncthreads();

    const unsigned count = count_all[tile];
    const std::uint32_t* const tok = tok_all + std::size_t{tile} * kUnionCap8;
    const std::uint8_t* const mask = mask_all + std::size_t{tile} * kUnionCap8;
    const unsigned chunks = (count + kChunk - 1U) / kChunk;
    const bool my_row0_ok = row0 < rows, my_row1_ok = row1 < rows;

    constexpr unsigned kPieces = kD / 8U;
    const auto issue = [&](unsigned c) {
        if (c < chunks) {
            std::uint16_t* const ring = smem + (c & 1U) * 2U * kSlot;
            for (unsigned piece = tid; piece < 2U * kChunk * kPieces; piece += 256U) {
                const unsigned which = piece >= kChunk * kPieces ? 1U : 0U;
                const unsigned rest = which ? piece - kChunk * kPieces : piece;
                const unsigned k = rest / kPieces, col = rest % kPieces;
                const unsigned e = c * kChunk + k;
                const std::uint32_t key = tok[e < count ? e : 0U];
                const std::uint16_t* src = kv + static_cast<std::uint64_t>(key) * (kKvWidth * 2ULL) +
                                           (which ? kKvWidth : 0U) + static_cast<std::uint64_t>(kvh) * kD + col * 8U;
                cp16(ring + which * kSlot + k * kPitch + col * 8U, src);
            }
        }
        asm volatile("cp.async.commit_group;" :::);
    };

    float o[16][4]{};
    float m[2] = {__uint_as_float(0xff800000U), __uint_as_float(0xff800000U)};
    float l[2] = {0.0F, 0.0F};
    const float ninf = __uint_as_float(0xff800000U);

    issue(0U);
#pragma unroll 1
    for (unsigned c = 0; c < chunks; ++c) {
        issue(c + 1U);
        asm volatile("cp.async.wait_group 1;" :::);
        __syncthreads();
        const unsigned e = c * kChunk + lane;
        const std::uint8_t mb = e < count ? mask[e] : 0U;
        const unsigned mask0 = __ballot_sync(kFull, my_row0_ok && ((mb >> (pair * 2U)) & 1U) != 0U);
        const unsigned mask1 = __ballot_sync(kFull, my_row1_ok && ((mb >> (pair * 2U + 1U)) & 1U) != 0U);
        if ((mask0 | mask1) != 0U) {
            const std::uint16_t* const K = smem + (c & 1U) * 2U * kSlot;
            const std::uint16_t* const V = K + kSlot;
            float s[4][4]{};
            const unsigned mm = lane >> 3U, rr = lane & 7U;
            const std::uint16_t* kp0 = K + ((mm >> 1U) * 8U + rr) * kPitch + (mm & 1U) * 8U;
            const std::uint16_t* kp1 = kp0 + 16U * kPitch;
#pragma unroll
            for (unsigned ks = 0; ks < kD / 16U; ++ks) {
                unsigned b0[4], b1[4];
                ldsm_x4(b0, kp0 + ks * 16U);
                ldsm_x4(b1, kp1 + ks * 16U);
                mma_bf16(s[0], qa[ks], b0[0], b0[1]);
                mma_bf16(s[1], qa[ks], b0[2], b0[3]);
                mma_bf16(s[2], qa[ks], b1[0], b1[1]);
                mma_bf16(s[3], qa[ks], b1[2], b1[3]);
            }
            const bool live0 = mask0 != 0U, live1 = mask1 != 0U;
            float mx0 = ninf, mx1 = ninf;
            float x[4][4];
#pragma unroll
            for (unsigned j = 0; j < 4U; ++j) {
#pragma unroll
                for (unsigned ee = 0; ee < 4U; ++ee) {
                    const unsigned bit = 8U * j + 2U * t + (ee & 1U);
                    const bool ok = ee < 2U ? (((mask0 >> bit) & 1U) != 0U) : (((mask1 >> bit) & 1U) != 0U);
                    const float xv = ok ? s[j][ee] * kScaleLog2 : ninf;
                    x[j][ee] = xv;
                    if (ee < 2U) mx0 = fmaxf(mx0, xv); else mx1 = fmaxf(mx1, xv);
                }
            }
            mx0 = fmaxf(mx0, __shfl_xor_sync(kFull, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(kFull, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(kFull, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(kFull, mx1, 2));
            const float n0 = live0 ? fmaxf(m[0], mx0) : m[0];
            const float n1 = live1 ? fmaxf(m[1], mx1) : m[1];
            const float al0 = live0 ? ex2_fast(m[0] - n0) : 1.0F;
            const float al1 = live1 ? ex2_fast(m[1] - n1) : 1.0F;
            if (live0) m[0] = n0;
            if (live1) m[1] = n1;
            const float d0 = live0 ? n0 : 0.0F, d1 = live1 ? n1 : 0.0F;
            float p[4][4], ps0 = 0.0F, ps1 = 0.0F;
#pragma unroll
            for (unsigned j = 0; j < 4U; ++j) {
#pragma unroll
                for (unsigned ee = 0; ee < 4U; ++ee) {
                    const unsigned bit = 8U * j + 2U * t + (ee & 1U);
                    const bool ok = ee < 2U ? (((mask0 >> bit) & 1U) != 0U) : (((mask1 >> bit) & 1U) != 0U);
                    const float pv = ok ? ex2_fast(x[j][ee] - (ee < 2U ? d0 : d1)) : 0.0F;
                    p[j][ee] = pv;
                    if (ee < 2U) ps0 += pv; else ps1 += pv;
                }
            }
            if (live0) l[0] = l[0] * al0 + ps0;
            if (live1) l[1] = l[1] * al1 + ps1;
#pragma unroll
            for (unsigned i = 0; i < 16U; ++i) {
                if (live0) { o[i][0] *= al0; o[i][1] *= al0; }
                if (live1) { o[i][2] *= al1; o[i][3] *= al1; }
            }
            unsigned pa0[4] = {pack_bf16(p[0][0], p[0][1]), pack_bf16(p[0][2], p[0][3]),
                               pack_bf16(p[1][0], p[1][1]), pack_bf16(p[1][2], p[1][3])};
            unsigned pa1[4] = {pack_bf16(p[2][0], p[2][1]), pack_bf16(p[2][2], p[2][3]),
                               pack_bf16(p[3][0], p[3][1]), pack_bf16(p[3][2], p[3][3])};
            const std::uint16_t* vp0 = V + col0 + ((mm & 1U) * 8U + rr) * kPitch + (mm >> 1U) * 8U;
            const std::uint16_t* vp1 = vp0 + 16U * kPitch;
#pragma unroll
            for (unsigned i = 0; i < 8U; ++i) {
                unsigned b0[4], b1[4];
                ldsm_x4_trans(b0, vp0 + i * 16U);
                ldsm_x4_trans(b1, vp1 + i * 16U);
                mma_bf16(o[2U * i], pa0, b0[0], b0[1]);
                mma_bf16(o[2U * i + 1U], pa0, b0[2], b0[3]);
                mma_bf16(o[2U * i], pa1, b1[0], b1[1]);
                mma_bf16(o[2U * i + 1U], pa1, b1[2], b1[3]);
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;" :::);
    l[0] += __shfl_xor_sync(kFull, l[0], 1); l[0] += __shfl_xor_sync(kFull, l[0], 2);
    l[1] += __shfl_xor_sync(kFull, l[1], 1); l[1] += __shfl_xor_sync(kFull, l[1], 2);
    const float inv0 = my_row0_ok ? (1.0F / l[0]) : 0.0F;
    const float inv1 = my_row1_ok ? (1.0F / l[1]) : 0.0F;
#pragma unroll
    for (unsigned i = 0; i < 16U; ++i) {
        const unsigned d = col0 + i * 8U + 2U * t;
        if (my_row0_ok) {
            const unsigned head = kvh * kG + g;
            const float* gp = q_gate + static_cast<std::uint64_t>(row0) * kQGateWidth + static_cast<std::uint64_t>(head) * kD * 2ULL + kD + d;
            const float g0 = round_bf16(1.0F / (1.0F + __expf(-gp[0]))), g1 = round_bf16(1.0F / (1.0F + __expf(-gp[1])));
            *reinterpret_cast<float2*>(output + static_cast<std::uint64_t>(row0) * kAttnWidth + static_cast<std::uint64_t>(head) * kD + d) =
                make_float2(round_bf16(round_bf16(o[i][0] * inv0) * g0), round_bf16(round_bf16(o[i][1] * inv0) * g1));
        }
        if (my_row1_ok) {
            const unsigned head = kvh * kG + g;
            const float* gp = q_gate + static_cast<std::uint64_t>(row1) * kQGateWidth + static_cast<std::uint64_t>(head) * kD * 2ULL + kD + d;
            const float g0 = round_bf16(1.0F / (1.0F + __expf(-gp[0]))), g1 = round_bf16(1.0F / (1.0F + __expf(-gp[1])));
            *reinterpret_cast<float2*>(output + static_cast<std::uint64_t>(row1) * kAttnWidth + static_cast<std::uint64_t>(head) * kD + d) =
                make_float2(round_bf16(round_bf16(o[i][2] * inv1) * g0), round_bf16(round_bf16(o[i][3] * inv1) * g1));
        }
    }
}
