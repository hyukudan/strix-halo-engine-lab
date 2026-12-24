__global__ void __launch_bounds__(128) chunk_prep_bf16_kernel(
    Rows rows, std::uint16_t* __restrict__ ws, std::uint16_t* __restrict__ qk_ws, std::uint32_t count) {
    __shared__ __align__(16) std::uint16_t qs[C][kWS], ks[C][kWS], vs[C][kWS];
    __shared__ __align__(16) float A[C][C], T[C][C + 1];
    __shared__ __align__(16) std::uint16_t Ts[C][kPS];
    __shared__ float G[C], beta[C], kb[C];
    const std::uint32_t c = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const std::uint32_t warp = tid >> 5U, lane = tid & 31U, g = lane >> 2U, tq = lane & 3U;
    const std::uint32_t kh = h % kKeyHeads;

    // Vectorized float4 load of 16 rows x 128 floats -> BF16 smem (128 threads x 16 float4s -> 4 iterations)
    for (int idx = static_cast<int>(tid); idx < C * (D / 4); idx += 128) {
        const int i = idx >> 5, f = (idx & 31) * 4;
        const std::uint32_t r = c * C + static_cast<std::uint32_t>(i);
        float4 qv = make_float4(0, 0, 0, 0), kv = make_float4(0, 0, 0, 0), vv = make_float4(0, 0, 0, 0);
        if (r < count) {
            const float* qkv = rows.qkv + static_cast<std::size_t>(r) * rows.stride;
            qv = *reinterpret_cast<const float4*>(qkv + kh * D + f);
            kv = *reinterpret_cast<const float4*>(qkv + kKeyWidth + kh * D + f);
            vv = *reinterpret_cast<const float4*>(qkv + 2U * kKeyWidth + h * D + f);
        }
        *reinterpret_cast<unsigned*>(&qs[i][f]) = pack_bf16(qv.x, qv.y);
        *reinterpret_cast<unsigned*>(&qs[i][f + 2]) = pack_bf16(qv.z, qv.w);
        *reinterpret_cast<unsigned*>(&ks[i][f]) = pack_bf16(kv.x, kv.y);
        *reinterpret_cast<unsigned*>(&ks[i][f + 2]) = pack_bf16(kv.z, kv.w);
        *reinterpret_cast<unsigned*>(&vs[i][f]) = pack_bf16(vv.x, vv.y);
        *reinterpret_cast<unsigned*>(&vs[i][f + 2]) = pack_bf16(vv.z, vv.w);
        if (qk_ws && h < kKeyHeads) {
            std::uint16_t* qkb = qk_ws + (static_cast<std::size_t>(c) * kKeyHeads + h) * kQkHalfs;
            *reinterpret_cast<unsigned*>(qkb + i * D + f) = pack_bf16(qv.x, qv.y);
            *reinterpret_cast<unsigned*>(qkb + i * D + f + 2) = pack_bf16(qv.z, qv.w);
            *reinterpret_cast<unsigned*>(qkb + C * D + i * D + f) = pack_bf16(kv.x, kv.y);
            *reinterpret_cast<unsigned*>(qkb + C * D + i * D + f + 2) = pack_bf16(kv.z, kv.w);
        }
    }
    if (tid < C) {
        const std::uint32_t r = c * C + tid;
        G[tid] = r < count ? rows.gate[static_cast<std::size_t>(r) * rows.stride + h] : 0.0F;
        beta[tid] = r < count ? rows.beta[static_cast<std::size_t>(r) * rows.stride + h] : 0.0F;
    }
    __syncthreads();
    if (tid == 0) {
        float s = 0.0F;
        for (int i = 0; i < C; ++i) G[i] = s = s + G[i];
    }
    __syncthreads();
    if (tid < C) kb[tid] = beta[tid] * __expf(G[tid]);

    std::uint16_t* blk = ws + (static_cast<std::size_t>(c) * kValueHeads + h) * kBlkHalfs;
    std::uint16_t* out_w = blk;
    std::uint16_t* out_u = blk + kBlkW;
    std::uint16_t* out_p = out_u + kBlkU;
    float* out_g = reinterpret_cast<float*>(out_p + kBlkP);

    // Warp 0: KK^T [16x16] via mma.m16n8k16; Warp 1: QK^T [16x16] via mma.m16n8k16.
    if (warp < 2U) {
        const std::uint16_t (*lhs)[kWS] = (warp == 0U) ? ks : qs;
        float acc[2][4]{};
#pragma unroll
        for (int k0 = 0; k0 < D; k0 += 16) {
            unsigned a[4];
            a[0] = *reinterpret_cast<const unsigned*>(&lhs[g][k0 + 2 * tq]);
            a[1] = *reinterpret_cast<const unsigned*>(&lhs[g + 8][k0 + 2 * tq]);
            a[2] = *reinterpret_cast<const unsigned*>(&lhs[g][k0 + 2 * tq + 8]);
            a[3] = *reinterpret_cast<const unsigned*>(&lhs[g + 8][k0 + 2 * tq + 8]);
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int j = n * 8 + static_cast<int>(g);
                const unsigned b0 = *reinterpret_cast<const unsigned*>(&ks[j][k0 + 2 * tq]);
                const unsigned b1 = *reinterpret_cast<const unsigned*>(&ks[j][k0 + 2 * tq + 8]);
                mma_bf16(acc[n], a, b0, b1);
            }
        }
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int j0 = n * 8 + static_cast<int>(tq) * 2;
            const int r0 = static_cast<int>(g), r1 = r0 + 8;
            if (warp == 0U) {
                A[r0][j0]     = (j0 < r0) ? beta[r0] * __expf(G[r0] - G[j0]) * acc[n][0] : 0.0F;
                A[r0][j0 + 1] = (j0 + 1 < r0) ? beta[r0] * __expf(G[r0] - G[j0 + 1]) * acc[n][1] : 0.0F;
                A[r1][j0]     = (j0 < r1) ? beta[r1] * __expf(G[r1] - G[j0]) * acc[n][2] : 0.0F;
                A[r1][j0 + 1] = (j0 + 1 < r1) ? beta[r1] * __expf(G[r1] - G[j0 + 1]) * acc[n][3] : 0.0F;
            } else {
                const float p00 = (j0 <= r0) ? __expf(G[r0] - G[j0]) * acc[n][0] : 0.0F;
                const float p01 = (j0 + 1 <= r0) ? __expf(G[r0] - G[j0 + 1]) * acc[n][1] : 0.0F;
                const float p10 = (j0 <= r1) ? __expf(G[r1] - G[j0]) * acc[n][2] : 0.0F;
                const float p11 = (j0 + 1 <= r1) ? __expf(G[r1] - G[j0 + 1]) * acc[n][3] : 0.0F;
                *reinterpret_cast<unsigned*>(out_p + r0 * C + j0) = pack_bf16(p00, p01);
                *reinterpret_cast<unsigned*>(out_p + r1 * C + j0) = pack_bf16(p10, p11);
            }
        }
    }
    __syncthreads();
    if (warp == 0U) {
        for (int i = 0; i < C; ++i) {
            if (lane < C) {
                float s = (static_cast<int>(lane) == i) ? 1.0F : 0.0F;
                for (int j = 0; j < i; ++j) s = fmaf(-A[i][j], T[j][lane], s);
                T[i][lane] = s;
            }
            __syncwarp();
        }
    }
    __syncthreads();
    // Pre-scale T for W (Ts) and V in smem -> compute W = T_kb @ K and U = T_beta @ V on 4 warps via mma.m16n8k16
    for (int idx = static_cast<int>(tid); idx < C * C; idx += 128) {
        const int i = idx >> 4, j = idx & 15;
        const float tij = (j <= i) ? T[i][j] : 0.0F;
        A[i][j] = tij * kb[j];  // reuse A for T_kb
        T[i][j] = tij * beta[j];
    }
    __syncthreads();
    // Pack T_kb into Ts (BF16) and run W, then T_beta into Ts and run U (4 warps x 32 cols = 128 cols!)
    if (tid < C * (C / 2)) {
        const int i = static_cast<int>(tid >> 3U), j2 = static_cast<int>(tid & 7U) * 2;
        *reinterpret_cast<unsigned*>(&Ts[i][j2]) = pack_bf16(A[i][j2], A[i][j2 + 1]);
    }
    __syncthreads();
    {
        unsigned ta[4];
        ta[0] = *reinterpret_cast<const unsigned*>(&Ts[g][2 * tq]);
        ta[1] = *reinterpret_cast<const unsigned*>(&Ts[g + 8][2 * tq]);
        ta[2] = *reinterpret_cast<const unsigned*>(&Ts[g][2 * tq + 8]);
        ta[3] = *reinterpret_cast<const unsigned*>(&Ts[g + 8][2 * tq + 8]);
        const int col0 = static_cast<int>(warp) * 32;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            float acc[4]{};
            const int dcol = col0 + n * 8 + static_cast<int>(g);
            const unsigned b0 = pack_bf16(__uint_as_float(static_cast<unsigned>(ks[2 * tq][dcol]) << 16U),
                                          __uint_as_float(static_cast<unsigned>(ks[2 * tq + 1][dcol]) << 16U));
            const unsigned b1 = pack_bf16(__uint_as_float(static_cast<unsigned>(ks[2 * tq + 8][dcol]) << 16U),
                                          __uint_as_float(static_cast<unsigned>(ks[2 * tq + 9][dcol]) << 16U));
            mma_bf16(acc, ta, b0, b1);
            const int dc = col0 + n * 8 + static_cast<int>(tq) * 2;
            *reinterpret_cast<unsigned*>(out_w + g * D + dc) = pack_bf16(acc[0], acc[1]);
            *reinterpret_cast<unsigned*>(out_w + (g + 8) * D + dc) = pack_bf16(acc[2], acc[3]);
        }
    }
    __syncthreads();
    if (tid < C * (C / 2)) {
        const int i = static_cast<int>(tid >> 3U), j2 = static_cast<int>(tid & 7U) * 2;
        *reinterpret_cast<unsigned*>(&Ts[i][j2]) = pack_bf16(T[i][j2], T[i][j2 + 1]);
    }
    __syncthreads();
    {
        unsigned ta[4];
        ta[0] = *reinterpret_cast<const unsigned*>(&Ts[g][2 * tq]);
        ta[1] = *reinterpret_cast<const unsigned*>(&Ts[g + 8][2 * tq]);
        ta[2] = *reinterpret_cast<const unsigned*>(&Ts[g][2 * tq + 8]);
        ta[3] = *reinterpret_cast<const unsigned*>(&Ts[g + 8][2 * tq + 8]);
        const int col0 = static_cast<int>(warp) * 32;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            float acc[4]{};
            const int dcol = col0 + n * 8 + static_cast<int>(g);
            const unsigned b0 = pack_bf16(__uint_as_float(static_cast<unsigned>(vs[2 * tq][dcol]) << 16U),
                                          __uint_as_float(static_cast<unsigned>(vs[2 * tq + 1][dcol]) << 16U));
            const unsigned b1 = pack_bf16(__uint_as_float(static_cast<unsigned>(vs[2 * tq + 8][dcol]) << 16U),
                                          __uint_as_float(static_cast<unsigned>(vs[2 * tq + 9][dcol]) << 16U));
            mma_bf16(acc, ta, b0, b1);
            const int dc = col0 + n * 8 + static_cast<int>(tq) * 2;
            *reinterpret_cast<unsigned*>(out_u + g * D + dc) = pack_bf16(acc[0], acc[1]);
            *reinterpret_cast<unsigned*>(out_u + (g + 8) * D + dc) = pack_bf16(acc[2], acc[3]);
        }
    }
    if (tid < C) out_g[tid] = G[tid];
}

struct StageLayout32 {
    static constexpr int off_w = 0;
    static constexpr int off_q = off_w + C * kWS;
    static constexpr int off_k = off_q + C * kWS;
    static constexpr int off_u = off_k + C * kWS;
    static constexpr int off_p = off_u + C * kUS32;
    static constexpr int off_g = off_p + C * kPS;
    static constexpr int halfs = off_g + C * 2;  // 7,584 bf16 = 15,168 B/stage -> 30,336 B double-buffered!
};
constexpr std::size_t kSmemBytes32 = 2ULL * StageLayout32::halfs * sizeof(std::uint16_t);

// 128 CTAs (32 heads x 4 col-tiles of 32 cols), 2 warps (64 threads)/CTA, 100% cp.async double-buffered BF16 MMA.
// Carries the recurrent state in FP32 registers across the entire prefill call and narrows once on store when
// ST != f32 (window cadence: !tuning.round_each_row), preserving TC chunked GDN scan throughput under TURBO bf16.
template <::strix::RecurrentStateType ST = ::strix::RecurrentStateType::f32>
__global__ void __launch_bounds__(64, 4) chunk_scan_bf16_c32_kernel(
    Rows rows, const std::uint16_t* __restrict__ ws, const std::uint16_t* __restrict__ qk_ws,
    const float* __restrict__ state_in, float* __restrict__ state_out, std::uint32_t count) {
    extern __shared__ __align__(16) std::uint16_t smem[];
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const std::uint32_t h = blockIdx.x, kh = h % kKeyHeads, nch = gc::chunks(count);
    const int c0 = static_cast<int>(blockIdx.y * 32U);
    const int vw = warp * 16;
    const std::size_t head_base = static_cast<std::size_t>(h) * D * D;

    auto load = [&](std::uint32_t c, std::uint16_t* st) {
        const std::uint16_t* blk = ws + (static_cast<std::size_t>(c) * kValueHeads + h) * kBlkHalfs;
        const std::uint16_t* bw = blk;
        const std::uint16_t* bu = blk + kBlkW;
        const std::uint16_t* bp = bu + kBlkU;
        const float* bg = reinterpret_cast<const float*>(bp + kBlkP);
        const std::uint16_t* qkb = qk_ws + (static_cast<std::size_t>(c) * kKeyHeads + kh) * kQkHalfs;
#pragma unroll
        for (int n = tid; n < C * (D / 8); n += 64) {
            const int i = n >> 4, f = (n & 15) * 8;
            cp16z_u16(st + StageLayout32::off_w + i * kWS + f, bw + i * D + f, true);
            cp16z_u16(st + StageLayout32::off_q + i * kWS + f, qkb + i * D + f, true);
            cp16z_u16(st + StageLayout32::off_k + i * kWS + f, qkb + C * D + i * D + f, true);
        }
        {
            const int i = tid >> 2, f = (tid & 3) * 8;
            cp16z_u16(st + StageLayout32::off_u + i * kUS32 + f, bu + i * D + c0 + f, true);
        }
        if (tid < 32) {
            const int i = tid >> 1, f = (tid & 1) * 8;
            cp16z_u16(st + StageLayout32::off_p + i * kPS + f, bp + i * C + f, true);
        }
        if (tid < 4) cp16z_u16(st + StageLayout32::off_g + tid * 8, bg + tid * 4, true);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float acc[D / 8][4];
#pragma unroll
    for (int nt = 0; nt < D / 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const std::size_t idx = head_base + static_cast<std::size_t>(8 * nt + tcs::c_col(lane, e)) * D + c0 + vw + tcs::c_row(lane, e);
            if constexpr (ST == ::strix::RecurrentStateType::f32) acc[nt][e] = state_in[idx];
            else acc[nt][e] = ::strix::attn_core::rstate::Codec<ST>::load(reinterpret_cast<const std::uint16_t*>(state_in)[idx]);
        }
    load(0U, smem);
    for (std::uint32_t c = 0; c < nch; ++c) {
        if (c + 1U < nch) load(c + 1U, smem + static_cast<int>((c + 1U) & 1U) * StageLayout32::halfs);
        else asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();

        const std::uint16_t* st = smem + static_cast<int>(c & 1U) * StageLayout32::halfs;
        const std::uint16_t* sw = st + StageLayout32::off_w;
        const std::uint16_t* sq = st + StageLayout32::off_q;
        const std::uint16_t* sk = st + StageLayout32::off_k;
        const std::uint16_t* su = st + StageLayout32::off_u;
        const std::uint16_t* sp = st + StageLayout32::off_p;
        const float* sg = reinterpret_cast<const float*>(st + StageLayout32::off_g);

        float x[2][4]{}, y[2][4]{};
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks) {
            unsigned sa[4];
            sa[0] = pack_bf16(acc[2 * ks][0], acc[2 * ks][1]);
            sa[1] = pack_bf16(acc[2 * ks][2], acc[2 * ks][3]);
            sa[2] = pack_bf16(acc[2 * ks + 1][0], acc[2 * ks + 1][1]);
            sa[3] = pack_bf16(acc[2 * ks + 1][2], acc[2 * ks + 1][3]);
            const int k0 = 16 * ks + 2 * tq;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int i = 8 * ni + g;
                const unsigned wb0 = *reinterpret_cast<const unsigned*>(sw + i * kWS + k0);
                const unsigned wb1 = *reinterpret_cast<const unsigned*>(sw + i * kWS + k0 + 8);
                mma_bf16(x[ni], sa, wb0, wb1);
                const unsigned qb0 = *reinterpret_cast<const unsigned*>(sq + i * kWS + k0);
                const unsigned qb1 = *reinterpret_cast<const unsigned*>(sq + i * kWS + k0 + 8);
                mma_bf16(y[ni], sa, qb0, qb1);
            }
        }
        float u[2][4], o[2][4];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = 8 * ni + tcs::c_col(lane, e);
                const float uv = __uint_as_float(static_cast<unsigned>(su[i * kUS32 + vw + tcs::c_row(lane, e)]) << 16U);
                u[ni][e] = uv - x[ni][e];
                o[ni][e] = __expf(sg[i]) * y[ni][e];
            }
        unsigned ua[4];
        ua[0] = pack_bf16(u[0][0], u[0][1]);
        ua[1] = pack_bf16(u[0][2], u[0][3]);
        ua[2] = pack_bf16(u[1][0], u[1][1]);
        ua[3] = pack_bf16(u[1][2], u[1][3]);
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int i = 8 * ni + g;
            const unsigned pb0 = *reinterpret_cast<const unsigned*>(sp + i * kPS + 2 * tq);
            const unsigned pb1 = *reinterpret_cast<const unsigned*>(sp + i * kPS + 2 * tq + 8);
            mma_bf16(o[ni], ua, pb0, pb1);
        }
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const std::uint32_t r = c * C + static_cast<std::uint32_t>(8 * ni + tcs::c_col(lane, e));
                if (r < count) rows.core[static_cast<std::size_t>(r) * rows.stride + h * D + static_cast<std::uint32_t>(c0 + vw + tcs::c_row(lane, e))] = o[ni][e];
            }
        const float glast = sg[C - 1], dlast = __expf(glast);
        unsigned up[4];
        {
            const float d0 = __expf(glast - sg[2 * tq]);
            const float d1 = __expf(glast - sg[2 * tq + 1]);
            const float d2 = __expf(glast - sg[8 + 2 * tq]);
            const float d3 = __expf(glast - sg[8 + 2 * tq + 1]);
            up[0] = pack_bf16(u[0][0] * d0, u[0][1] * d1);
            up[1] = pack_bf16(u[0][2] * d0, u[0][3] * d1);
            up[2] = pack_bf16(u[1][0] * d2, u[1][1] * d3);
            up[3] = pack_bf16(u[1][2] * d2, u[1][3] * d3);
        }
#pragma unroll
        for (int nt = 0; nt < D / 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[nt][e] *= dlast;
            const int kk = 8 * nt + g;
            const unsigned kb0 = static_cast<unsigned>(sk[(2 * tq) * kWS + kk]) | (static_cast<unsigned>(sk[(2 * tq + 1) * kWS + kk]) << 16U);
            const unsigned kb1 = static_cast<unsigned>(sk[(8 + 2 * tq) * kWS + kk]) | (static_cast<unsigned>(sk[(9 + 2 * tq) * kWS + kk]) << 16U);
            mma_bf16(acc[nt], up, kb0, kb1);
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#pragma unroll
    for (int nt = 0; nt < D / 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const std::size_t idx = head_base + static_cast<std::size_t>(8 * nt + tcs::c_col(lane, e)) * D + c0 + vw + tcs::c_row(lane, e);
            if constexpr (ST == ::strix::RecurrentStateType::f32) state_out[idx] = acc[nt][e];
            else reinterpret_cast<std::uint16_t*>(state_out)[idx] = ::strix::attn_core::rstate::Codec<ST>::store(acc[nt][e]);
        }
}
