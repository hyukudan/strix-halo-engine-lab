// Fast FlashAttention for dense causal prefix (first_position + rows <= kMaxSelected, e.g., ALL of PF 2K and most of PF 8K!):
// Grid: (kKvHeads, cdiv(rows, 8)), 256 threads = 8 warps = 4 row-pairs (each pair covers 2 rows x 8 heads = FULL M16 tile!).
// Each warp owns 128 output cols of V/O (NT=16), streams K/V sequentially in 32-key tiles directly from KV cache (ZERO union kernel, ZERO gather!).
__global__ __launch_bounds__(256, 1) void fa_dense_c32_kernel(
    const float* __restrict__ q_gate, std::uint32_t rows, std::uint64_t first_position,
    const std::uint16_t* __restrict__ kv, float* __restrict__ output) {
    extern __shared__ __align__(16) std::uint16_t smem[];
    const unsigned tid = threadIdx.x, warp = tid >> 5U, lane = tid & 31U;
    const unsigned kvh = blockIdx.x, tile = blockIdx.y;
    const unsigned tile_r0 = tile * 8U;
    const unsigned pair = warp >> 1U, half = warp & 1U;
    const unsigned row0 = tile_r0 + pair * 2U;
    const unsigned row1 = row0 + 1U;
    const unsigned col0 = half * 128U;
    const unsigned g = lane >> 2U, t = lane & 3U;

    // Stage 8 rows x 8 heads x 256 D in smem (reuse first 4 pairs x 16 x 264 x 2B = 33,792 B < 67,584 B!)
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
    // Q kept in smem (only 33 KB? Wait: we reuse smem for K/V ring, so load Q into regs? 16*4 = 64 regs/thread -> OK with 1 CTA/SM!)
    unsigned qa[kD / 16U][4];
    {
        const std::uint16_t* qp = qs + (lane & 15U) * kPitch + (lane >> 4U) * 8U;
#pragma unroll
        for (unsigned ks = 0; ks < kD / 16U; ++ks) ldsm_x4(qa[ks], qp + ks * 16U);
    }
    __syncthreads();

    const std::uint64_t max_pos_tile = first_position + min(rows - 1U, tile_r0 + 7U);
    const unsigned total_keys = static_cast<unsigned>(max_pos_tile + 1ULL);
    const unsigned chunks = (total_keys + kChunk - 1U) / kChunk;
    const unsigned p0 = static_cast<unsigned>(first_position + row0);
    const unsigned p1 = static_cast<unsigned>(first_position + row1);
    const unsigned my_row0_ok = row0 < rows, my_row1_ok = row1 < rows;

    constexpr unsigned kPieces = kD / 8U;  // 32 int4s per row
    const auto issue = [&](unsigned c) {
        if (c < chunks) {
            std::uint16_t* const ring = smem + (c & 1U) * 2U * kSlot;
            const unsigned base_tok = c * kChunk;
            for (unsigned piece = tid; piece < 2U * kChunk * kPieces; piece += 256U) {
                const unsigned which = piece >= kChunk * kPieces ? 1U : 0U;
                const unsigned rest = which ? piece - kChunk * kPieces : piece;
                const unsigned k = rest / kPieces, col = rest % kPieces;
                const unsigned tok = base_tok + k;
                const unsigned src_tok = tok < total_keys ? tok : 0U;
                const std::uint16_t* src = kv + static_cast<std::uint64_t>(src_tok) * (kKvWidth * 2ULL) +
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
        const unsigned base_tok = c * kChunk;
        const std::uint16_t* const K = smem + (c & 1U) * 2U * kSlot;
        const std::uint16_t* const V = K + kSlot;
        // Skip entire chunk if both rows are strictly causal before base_tok
        if (base_tok <= p1) {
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
            const bool full_causal = (base_tok + kChunk - 1U) <= p0 && my_row0_ok && my_row1_ok;
            float mx0 = ninf, mx1 = ninf;
            float x[4][4];
#pragma unroll
            for (unsigned j = 0; j < 4U; ++j) {
#pragma unroll
                for (unsigned e = 0; e < 4U; ++e) {
                    const unsigned key = base_tok + 8U * j + 2U * t + (e & 1U);
                    const bool ok = full_causal ? true : (e < 2U ? (my_row0_ok && key <= p0) : (my_row1_ok && key <= p1));
                    const float xv = ok ? s[j][e] * kScaleLog2 : ninf;
                    x[j][e] = xv;
                    if (e < 2U) mx0 = fmaxf(mx0, xv); else mx1 = fmaxf(mx1, xv);
                }
            }
            mx0 = fmaxf(mx0, __shfl_xor_sync(kFull, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(kFull, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(kFull, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(kFull, mx1, 2));
            const bool live0 = my_row0_ok && base_tok <= p0;
            const bool live1 = my_row1_ok && base_tok <= p1;
            const float n0 = live0 ? fmaxf(m[0], mx0) : m[0];
            const float n1 = live1 ? fmaxf(m[1], mx1) : m[1];
            const float al0 = live0 ? ex2_fast(m[0] - n0) : 1.0F;
            const float al1 = live1 ? ex2_fast(m[1] - n1) : 1.0F;
            m[0] = n0; m[1] = n1;
            const float d0 = live0 ? n0 : 0.0F, d1 = live1 ? n1 : 0.0F;
            float p[4][4], ps0 = 0.0F, ps1 = 0.0F;
#pragma unroll
            for (unsigned j = 0; j < 4U; ++j) {
#pragma unroll
                for (unsigned e = 0; e < 4U; ++e) {
                    const unsigned key = base_tok + 8U * j + 2U * t + (e & 1U);
                    const bool ok = full_causal ? true : (e < 2U ? (my_row0_ok && key <= p0) : (my_row1_ok && key <= p1));
                    const float pv = ok ? ex2_fast(x[j][e] - (e < 2U ? d0 : d1)) : 0.0F;
                    p[j][e] = pv;
                    if (e < 2U) ps0 += pv; else ps1 += pv;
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
