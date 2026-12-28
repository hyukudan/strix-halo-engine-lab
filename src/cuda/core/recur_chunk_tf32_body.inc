__global__ void __launch_bounds__(128) chunk_prep_qwen_kernel(Rows rows, float* __restrict__ ws, std::uint32_t count) {
    __shared__ float ks[C][D + 1], qs[C][D + 1], vs[C][D];
    __shared__ float A[C][C], T[C][C + 1];
    __shared__ float G[C], beta[C], kb[C];
    const std::uint32_t c = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    const std::uint32_t kh = h % kKeyHeads;
#pragma unroll 4
    for (int i = 0; i < C; ++i) {
        const std::uint32_t r = c * C + i;
        float q = 0.f, k = 0.f, v = 0.f;
        if (r < count) {
            const float* qkv = rows.qkv + static_cast<std::size_t>(r) * rows.stride;
            q = qkv[kh * D + t];
            k = qkv[kKeyWidth + kh * D + t];
            v = qkv[2U * kKeyWidth + h * D + t];
        }
        qs[i][t] = q; ks[i][t] = k; vs[i][t] = v;
    }
    if (t < C) {
        const std::uint32_t r = c * C + t;
        float g = 0.f, b = 0.f;
        if (r < count) {
            g = rows.gate[static_cast<std::size_t>(r) * rows.stride + h];
            b = rows.beta[static_cast<std::size_t>(r) * rows.stride + h];
        }
        G[t] = g; beta[t] = b;
    }
    __syncthreads();
    if (t == 0) {
        float s = 0.f;
        for (int i = 0; i < C; ++i) G[i] = s = s + G[i];
    }
    __syncthreads();
    float* blk = ws + gc::block_offset(c, h, kValueHeads);
    {
        const int i = static_cast<int>(t >> 3), j0 = static_cast<int>(t & 7) * 2;
        float kk0 = 0.f, kk1 = 0.f, qk0 = 0.f, qk1 = 0.f;
#pragma unroll 8
        for (int e = 0; e < D; ++e) {
            const float ki = ks[i][e], qi = qs[i][e], a0 = ks[j0][e], a1 = ks[j0 + 1][e];
            kk0 = fmaf(ki, a0, kk0); kk1 = fmaf(ki, a1, kk1);
            qk0 = fmaf(qi, a0, qk0); qk1 = fmaf(qi, a1, qk1);
        }
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int j = j0 + q;
            const float dec = j <= i ? expf(G[i] - G[j]) : 0.f;
            A[i][j] = j < i ? beta[i] * dec * (q ? kk1 : kk0) : 0.f;
            blk[L::pt + static_cast<std::size_t>(j) * C + i] = dec * (q ? qk1 : qk0);
        }
    }
    if (t < C) kb[t] = beta[t] * expf(G[t]);
    __syncthreads();
    if (t < 32) {
        for (int i = 0; i < C; ++i) {
            if (t < C) {
                float s = t == static_cast<std::uint32_t>(i) ? 1.f : 0.f;
                for (int j = 0; j < i; ++j) s = fmaf(-A[i][j], T[j][t], s);
                T[i][t] = s;
            }
            __syncwarp();
        }
    }
    __syncthreads();
    float wcol[C];
#pragma unroll
    for (int i = 0; i < C; ++i) {
        float w = 0.f, u = 0.f;
        for (int j = 0; j <= i; ++j) {
            const float tij = T[i][j];
            w = fmaf(tij * kb[j], ks[j][t], w);
            u = fmaf(tij * beta[j], vs[j][t], u);
        }
        wcol[i] = w;
        blk[L::u + static_cast<std::size_t>(i) * D + t] = u;
    }
    float4* wt = reinterpret_cast<float4*>(blk + L::wt + static_cast<std::size_t>(t) * C);
#pragma unroll
    for (int q = 0; q < C / 4; ++q) wt[q] = make_float4(wcol[4 * q], wcol[4 * q + 1], wcol[4 * q + 2], wcol[4 * q + 3]);
    if (t < C) blk[L::g + t] = G[t];
}

__global__ void __launch_bounds__(128) chunk_scan_tc_qwen_kernel(Rows rows, const float* __restrict__ ws,
    const float* __restrict__ state_in, float* __restrict__ state_out, std::uint32_t count) {
    extern __shared__ __align__(16) float smem[];
    const int t = static_cast<int>(threadIdx.x), lane = t & 31, warp = t >> 5, g = lane >> 2, tq = lane & 3;
    const std::uint32_t h = blockIdx.x, kh = h % kKeyHeads, nch = gc::chunks(count);
    const int c0 = static_cast<int>(blockIdx.y * tcs::kCtaCols);
    const int vw = static_cast<int>(warp * static_cast<int>(tcs::kVCols));
    const float* s_in = state_in + static_cast<std::size_t>(h) * D * D;
    float* s_out = state_out + static_cast<std::size_t>(h) * D * D;

    auto load = [&](std::uint32_t c, float* st) {
        const float* blk = ws + gc::block_offset(c, h, kValueHeads);
        for (int n = t; n < D * 4; n += 128) {
            const int k = n >> 2, f = (n & 3) * 4;
            cp16z(st + SWT + k * WTS + f, blk + L::wt + k * C + f, true);
        }
        for (int n = t; n < C * (D / 4); n += 128) {
            const int i = n >> 5, f = (n & 31) * 4;
            const std::uint32_t r = c * C + static_cast<std::uint32_t>(i);
            const bool in = r < count;
            const float* qkv = rows.qkv + static_cast<std::size_t>(in ? r : 0u) * rows.stride;
            cp16z(st + SQ + i * QS + f, qkv + kh * D + f, in);
            cp16z(st + SK + i * KS + f, qkv + kKeyWidth + kh * D + f, in);
        }
        for (int n = t; n < C * 16; n += 128) {
            const int i = n >> 4, f = (n & 15) * 4;
            cp16z(st + SU + i * US + f, blk + L::u + i * D + c0 + f, true);
        }
        if (t < C * 4) cp16z(st + SPT + (t >> 2) * PTS + (t & 3) * 4, blk + L::pt + (t >> 2) * C + (t & 3) * 4, true);
        if (t < C / 4) cp16z(st + SG + t * 4, blk + L::g + t * 4, true);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float acc[D / 8][4];
#pragma unroll
    for (int nt = 0; nt < D / 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e)
            acc[nt][e] = s_in[static_cast<std::size_t>(8 * nt + tcs::c_col(lane, e)) * D + c0 + vw + tcs::c_row(lane, e)];
    load(0, smem);
    for (std::uint32_t c = 0; c < nch; ++c) {
        const float* st = smem + static_cast<int>(c & 1u) * SFL;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (c + 1 < nch) load(c + 1, smem + static_cast<int>((c + 1) & 1u) * SFL);

        float x[2][4] = {}, y[2][4] = {}, xs[2][4] = {}, ys[2][4] = {};
#pragma unroll
        for (int nt = 0; nt < D / 8; ++nt) {
            std::uint32_t ah[4], al[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const Tf32Pair s = split_tf32(acc[nt][tcs::a_from_c(e)]);
                ah[e] = s.hi; al[e] = s.lo;
            }
            const int k0 = 8 * nt + 2 * tq;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int i = 8 * ni + g;
                mma_tf32x3_apart(x[ni], xs[ni], ah, al, split_tf32(st[SWT + k0 * WTS + i]), split_tf32(st[SWT + (k0 + 1) * WTS + i]));
                const float2 qq = *reinterpret_cast<const float2*>(st + SQ + i * QS + k0);
                mma_tf32x3_apart(y[ni], ys[ni], ah, al, split_tf32(qq.x), split_tf32(qq.y));
            }
        }
        float u[2][4], o[2][4];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = 8 * ni + tcs::c_col(lane, e);
                u[ni][e] = st[SU + i * US + vw + tcs::c_row(lane, e)] - (x[ni][e] + xs[ni][e]);
                o[ni][e] = expf(st[SG + i]) * (y[ni][e] + ys[ni][e]);
            }
#pragma unroll
        for (int kj = 0; kj < 2; ++kj) {
            std::uint32_t ah[4], al[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const Tf32Pair s = split_tf32(u[kj][tcs::a_from_c(e)]);
                ah[e] = s.hi; al[e] = s.lo;
            }
            const int j0 = 8 * kj + 2 * tq;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int i = 8 * ni + g;
                mma_tf32x3(o[ni], ah, al, split_tf32(st[SPT + j0 * PTS + i]), split_tf32(st[SPT + (j0 + 1) * PTS + i]));
            }
        }
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const std::uint32_t r = c * C + static_cast<std::uint32_t>(8 * ni + tcs::c_col(lane, e));
                if (r < count) rows.core[static_cast<std::size_t>(r) * rows.stride + h * D + static_cast<std::uint32_t>(c0 + vw + tcs::c_row(lane, e))] = o[ni][e];
            }
        const float glast = st[SG + C - 1], dlast = expf(glast);
        std::uint32_t uh[2][4], ul[2][4];
#pragma unroll
        for (int kj = 0; kj < 2; ++kj) {
#pragma unroll
            for (int e = 0; e < 4; ++e) u[kj][e] *= expf(glast - st[SG + 8 * kj + tcs::c_col(lane, e)]);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const Tf32Pair s = split_tf32(u[kj][tcs::a_from_c(e)]);
                uh[kj][e] = s.hi; ul[kj][e] = s.lo;
            }
        }
#pragma unroll
        for (int nt = 0; nt < D / 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[nt][e] *= dlast;
            const int kk = 8 * nt + g;
#pragma unroll
            for (int kj = 0; kj < 2; ++kj) {
                const int j0 = 8 * kj + 2 * tq;
                mma_tf32x3(acc[nt], uh[kj], ul[kj], split_tf32(st[SK + j0 * KS + kk]), split_tf32(st[SK + (j0 + 1) * KS + kk]));
            }
        }
    }
#pragma unroll
    for (int nt = 0; nt < D / 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e)
            s_out[static_cast<std::size_t>(8 * nt + tcs::c_col(lane, e)) * D + c0 + vw + tcs::c_row(lane, e)] = acc[nt][e];
}

// Fast single-TF32 chunk scan with kCtaCols=32 (2 warps/CTA -> 128 CTAs on 188 SMs for 32 heads, 3x fewer MMAs than split-TF32).
__global__ void __launch_bounds__(64) chunk_scan_tf32_fast_kernel(Rows rows, const float* __restrict__ ws,
    const float* __restrict__ state_in, float* __restrict__ state_out, std::uint32_t count) {
    extern __shared__ __align__(16) float smem[];
    const int t = static_cast<int>(threadIdx.x), lane = t & 31, warp = t >> 5, g = lane >> 2, tq = lane & 3;
    const std::uint32_t h = blockIdx.x, kh = h % kKeyHeads, nch = gc::chunks(count);
    const int c0 = static_cast<int>(blockIdx.y * 32U);
    const int vw = static_cast<int>(warp * 16);
    const float* s_in = state_in + static_cast<std::size_t>(h) * D * D;
    float* s_out = state_out + static_cast<std::size_t>(h) * D * D;

    auto load = [&](std::uint32_t c, float* st) {
        const float* blk = ws + gc::block_offset(c, h, kValueHeads);
        for (int n = t; n < D * 4; n += 64) {
            const int k = n >> 2, f = (n & 3) * 4;
            cp16z(st + SWT + k * WTS + f, blk + L::wt + k * C + f, true);
        }
        for (int n = t; n < C * (D / 4); n += 64) {
            const int i = n >> 5, f = (n & 31) * 4;
            const std::uint32_t r = c * C + static_cast<std::uint32_t>(i);
            const bool in = r < count;
            const float* qkv = rows.qkv + static_cast<std::size_t>(in ? r : 0u) * rows.stride;
            cp16z(st + SQ + i * QS + f, qkv + kh * D + f, in);
            cp16z(st + SK + i * KS + f, qkv + kKeyWidth + kh * D + f, in);
        }
        for (int n = t; n < C * 8; n += 64) {
            const int i = n >> 3, f = (n & 7) * 4;
            cp16z(st + SU + i * US + f, blk + L::u + i * D + c0 + f, true);
        }
        if (t < C * 4) cp16z(st + SPT + (t >> 2) * PTS + (t & 3) * 4, blk + L::pt + (t >> 2) * C + (t & 3) * 4, true);
        if (t < C / 4) cp16z(st + SG + t * 4, blk + L::g + t * 4, true);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float acc[D / 8][4];
#pragma unroll
    for (int nt = 0; nt < D / 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e)
            acc[nt][e] = s_in[static_cast<std::size_t>(8 * nt + tcs::c_col(lane, e)) * D + c0 + vw + tcs::c_row(lane, e)];
    load(0, smem);
    for (std::uint32_t c = 0; c < nch; ++c) {
        const float* st = smem + static_cast<int>(c & 1u) * SFL;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (c + 1 < nch) load(c + 1, smem + static_cast<int>((c + 1) & 1u) * SFL);

        float x[2][4] = {}, y[2][4] = {};
#pragma unroll
        for (int nt = 0; nt < D / 8; ++nt) {
            std::uint32_t ah[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) ah[e] = to_tf32(acc[nt][tcs::a_from_c(e)]);
            const int k0 = 8 * nt + 2 * tq;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int i = 8 * ni + g;
                mma_tf32(x[ni], ah, to_tf32(st[SWT + k0 * WTS + i]), to_tf32(st[SWT + (k0 + 1) * WTS + i]));
                const float2 qq = *reinterpret_cast<const float2*>(st + SQ + i * QS + k0);
                mma_tf32(y[ni], ah, to_tf32(qq.x), to_tf32(qq.y));
            }
        }
        float u[2][4], o[2][4];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = 8 * ni + tcs::c_col(lane, e);
                u[ni][e] = st[SU + i * US + vw + tcs::c_row(lane, e)] - x[ni][e];
                o[ni][e] = __expf(st[SG + i]) * y[ni][e];
            }
#pragma unroll
        for (int kj = 0; kj < 2; ++kj) {
            std::uint32_t ah[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) ah[e] = to_tf32(u[kj][tcs::a_from_c(e)]);
            const int j0 = 8 * kj + 2 * tq;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int i = 8 * ni + g;
                mma_tf32(o[ni], ah, to_tf32(st[SPT + j0 * PTS + i]), to_tf32(st[SPT + (j0 + 1) * PTS + i]));
            }
        }
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const std::uint32_t r = c * C + static_cast<std::uint32_t>(8 * ni + tcs::c_col(lane, e));
                if (r < count) rows.core[static_cast<std::size_t>(r) * rows.stride + h * D + static_cast<std::uint32_t>(c0 + vw + tcs::c_row(lane, e))] = o[ni][e];
            }
        const float glast = st[SG + C - 1], dlast = __expf(glast);
        std::uint32_t uh[2][4];
#pragma unroll
        for (int kj = 0; kj < 2; ++kj) {
#pragma unroll
            for (int e = 0; e < 4; ++e) u[kj][e] *= __expf(glast - st[SG + 8 * kj + tcs::c_col(lane, e)]);
#pragma unroll
            for (int e = 0; e < 4; ++e) uh[kj][e] = to_tf32(u[kj][tcs::a_from_c(e)]);
        }
#pragma unroll
        for (int nt = 0; nt < D / 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[nt][e] *= dlast;
            const int kk = 8 * nt + g;
#pragma unroll
            for (int kj = 0; kj < 2; ++kj) {
                const int j0 = 8 * kj + 2 * tq;
                mma_tf32(acc[nt], uh[kj], to_tf32(st[SK + j0 * KS + kk]), to_tf32(st[SK + (j0 + 1) * KS + kk]));
            }
        }
    }
#pragma unroll
    for (int nt = 0; nt < D / 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e)
            s_out[static_cast<std::size_t>(8 * nt + tcs::c_col(lane, e)) * D + c0 + vw + tcs::c_row(lane, e)] = acc[nt][e];
}

// Fast conv kernel: avoids 52 MB random bit-table gather in amd_expf/amd_rsqrtf during prefill.
__global__ __launch_bounds__(256) void conv_fast_kernel(Rows rows, std::uint32_t count, const std::uint16_t* __restrict__ boundary,
    const float* __restrict__ conv_w, float epsilon) {
    __shared__ std::uint16_t raw[kConvChunk + 3U][kHeadDim];
    const unsigned thread = threadIdx.x, lane = thread % 32U, wave = thread / 32U;
    const unsigned block = blockIdx.x, chunk = blockIdx.y, base = block * kHeadDim, first = chunk * kConvChunk;
    const bool is_qk = block < kKeyHeads * 2U, is_key = is_qk && block >= kKeyHeads;
    for (unsigned i = thread; i < (kConvChunk + 3U) * kHeadDim; i += 256U) {
        const unsigned rr = i / kHeadDim, c = i % kHeadDim;
        if (rr < 3U) raw[rr][c] = boundary[(static_cast<std::uint64_t>(chunk) * 3U + rr) * kConvWidth + base + c];
        else if (first + rr - 3U < count)
            raw[rr][c] = float_to_bf16(rows.qkv[static_cast<std::uint64_t>(first + rr - 3U) * rows.stride + base + c]);
    }
    float weight[4][kConvKernel];
#pragma unroll
    for (unsigned part = 0; part < 4U; ++part)
#pragma unroll
        for (unsigned i = 0; i < kConvKernel; ++i)
            weight[part][i] = conv_w[static_cast<std::uint64_t>(base + part * 32U + lane) * kConvKernel + i];
    const float q_scale = is_key ? 1.0F : rsqrtf(static_cast<float>(kHeadDim));
    __syncthreads();
    for (unsigned local = wave; local < kConvChunk && first + local < count; local += 8U) {
        float value[4], square[4];
#pragma unroll
        for (unsigned part = 0; part < 4U; ++part) {
            const unsigned channel = part * 32U + lane;
            float sum = fmaf(bf16_to_float(raw[local][channel]), weight[part][0], 0.0F);
#pragma unroll
            for (unsigned i = 1; i < kConvKernel; ++i) sum = fmaf(bf16_to_float(raw[local + i][channel]), weight[part][i], sum);
            const float silu = sum / (1.0F + __expf(-sum));
            value[part] = round_bf16(silu);
            square[part] = value[part] * value[part];
        }
        if (is_qk) {
            const float inverse = rsqrtf(key_sum(square) + epsilon);
#pragma unroll
            for (unsigned part = 0; part < 4U; ++part) value[part] = (value[part] * inverse) * q_scale;
        }
        float* out = rows.qkv + static_cast<std::uint64_t>(first + local) * rows.stride + base + lane;
#pragma unroll
        for (unsigned part = 0; part < 4U; ++part) out[part * 32U] = value[part];
    }
}

// Fast single-pass gates kernel: stages 8 rows of BF16 input ONCE into smem (32 KB) and computes ALL 64 heads (32 beta + 32 alpha)
// in 1 CTA per 8 rows — cuts global input traffic by 16x vs H=4!
template <unsigned R>
__global__ __launch_bounds__(256) void gates_fast_all_kernel(const std::uint16_t* __restrict__ input, std::uint64_t input_stride,
    Rows rows, std::uint32_t count, const float* __restrict__ beta_w, const float* __restrict__ alpha_w,
    const float* __restrict__ dt, const float* __restrict__ a) {
    __shared__ __align__(16) std::uint16_t xs[R][kHidden];
    const unsigned tid = threadIdx.x, lane = tid & 31U, warp = tid >> 5U;
    const unsigned first = blockIdx.x * R;
    const unsigned vec_total = R * (kHidden / 8U);
    for (unsigned i = tid; i < vec_total; i += 256U) {
        const unsigned r = i / (kHidden / 8U), c8 = i % (kHidden / 8U);
        const uint4 v = (first + r < count)
            ? reinterpret_cast<const uint4*>(input + static_cast<std::uint64_t>(first + r) * input_stride)[c8]
            : make_uint4(0U, 0U, 0U, 0U);
        reinterpret_cast<uint4*>(xs[r])[c8] = v;
    }
    __syncthreads();
    // 8 warps process 64 outputs (32 beta + 32 alpha): 8 outputs per warp, float4 weight loads!
    for (unsigned out_idx = warp; out_idx < kValueHeads * 2U; out_idx += 8U) {
        const bool alpha = out_idx >= kValueHeads;
        const unsigned h = alpha ? (out_idx - kValueHeads) : out_idx;
        const float* wrow = (alpha ? alpha_w : beta_w) + static_cast<std::uint64_t>(h) * kHidden;
        float sum[R]{};
        for (unsigned f4 = lane; f4 < kHidden / 4U; f4 += 32U) {
            const float4 w = reinterpret_cast<const float4*>(wrow)[f4];
#pragma unroll
            for (unsigned r = 0; r < R; ++r) {
                const uint2 xv = reinterpret_cast<const uint2*>(xs[r])[f4];
                const float x0 = __uint_as_float((xv.x & 0xffffU) << 16U);
                const float x1 = __uint_as_float(xv.x & 0xffff0000U);
                const float x2 = __uint_as_float((xv.y & 0xffffU) << 16U);
                const float x3 = __uint_as_float(xv.y & 0xffff0000U);
                sum[r] = fmaf(x0, w.x, fmaf(x1, w.y, fmaf(x2, w.z, fmaf(x3, w.w, sum[r]))));
            }
        }
#pragma unroll
        for (unsigned r = 0; r < R; ++r) {
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) sum[r] += __shfl_xor_sync(kFull, sum[r], d);
        }
        if (lane < R && first + lane < count) {
            const float raw = round_bf16(sum[lane]);
            const std::uint64_t offset = static_cast<std::uint64_t>(first + lane) * rows.stride + h;
            if (alpha) {
                const float biased = raw + dt[h];
                float sp;
                if (biased > 20.0F) sp = biased;
                else {
                    const float e = __expf(biased);
                    sp = biased < -20.0F ? e : log1pf(e);
                }
                rows.gate[offset] = a[h] * sp;
            } else {
                rows.beta[offset] = round_bf16(1.0F / (1.0F + __expf(-raw)));
            }
        }
    }
}

// Fast norm kernel: float4 vectorized loads/stores + hardware rsqrtf / __expf, zero 52 MB bit-table gathers.
__global__ __launch_bounds__(256) void norm_fast_kernel(Rows rows, std::uint32_t count, const float* __restrict__ norm_w,
    float epsilon) {
    const unsigned lane = threadIdx.x & 31U;
    const unsigned item = blockIdx.x * 8U + (threadIdx.x >> 5U);
    if (item >= count * kValueHeads) return;
    const unsigned row = item / kValueHeads, head = item % kValueHeads;
    const std::uint64_t base = static_cast<std::uint64_t>(row) * rows.stride + head * kHeadDim;
    const float4 v4 = reinterpret_cast<const float4*>(rows.core + base)[lane];
    const float4 z4 = reinterpret_cast<const float4*>(rows.z + base)[lane];
    const float4 w4 = reinterpret_cast<const float4*>(norm_w)[lane];
    float sq = v4.x * v4.x + v4.y * v4.y + v4.z * v4.z + v4.w * v4.w;
#pragma unroll
    for (int d = 16; d; d >>= 1) sq += __shfl_xor_sync(kFull, sq, d);
    const float inv = rsqrtf(sq * (1.0F / static_cast<float>(kHeadDim)) + epsilon);
    float4 o4;
    o4.x = (v4.x * inv) * w4.x / (1.0F + __expf(-z4.x));
    o4.y = (v4.y * inv) * w4.y / (1.0F + __expf(-z4.y));
    o4.z = (v4.z * inv) * w4.z / (1.0F + __expf(-z4.z));
    o4.w = (v4.w * inv) * w4.w / (1.0F + __expf(-z4.w));
    reinterpret_cast<float4*>(rows.core + base)[lane] = o4;
}

// Vectorized conv_fast_kernel (float4 loads/stores of rows.qkv).
__global__ __launch_bounds__(256, 2) void conv_fast_vec_kernel(Rows rows, std::uint32_t count, const std::uint16_t* __restrict__ boundary,
    const float* __restrict__ conv_w, float epsilon) {
    __shared__ float raw[kConvChunk + 3U][kHeadDim];
    const unsigned thread = threadIdx.x, lane = thread & 31U, wave = thread >> 5U;
    const unsigned block = blockIdx.x, chunk = blockIdx.y, base = block * kHeadDim, first = chunk * kConvChunk;
    const bool is_qk = block < kKeyHeads * 2U, is_key = is_qk && block >= kKeyHeads;
    // Load boundary (3 rows x 128 BF16) + chunk rows (32 rows x 128 FP32) via float4
    for (unsigned i = thread; i < 3U * kHeadDim; i += 256U) {
        const unsigned rr = i / kHeadDim, c = i % kHeadDim;
        raw[rr][c] = bf16_to_float(boundary[(static_cast<std::uint64_t>(chunk) * 3U + rr) * kConvWidth + base + c]);
    }
    for (unsigned i = thread; i < kConvChunk * (kHeadDim / 4U); i += 256U) {
        const unsigned rr = i >> 5U, c4 = i & 31U;
        if (first + rr < count) {
            const float4 v = reinterpret_cast<const float4*>(rows.qkv + static_cast<std::uint64_t>(first + rr) * rows.stride + base)[c4];
            raw[rr + 3U][c4 * 4U + 0U] = bf16_to_float(float_to_bf16(v.x));
            raw[rr + 3U][c4 * 4U + 1U] = bf16_to_float(float_to_bf16(v.y));
            raw[rr + 3U][c4 * 4U + 2U] = bf16_to_float(float_to_bf16(v.z));
            raw[rr + 3U][c4 * 4U + 3U] = bf16_to_float(float_to_bf16(v.w));
        }
    }
    float4 w[kConvKernel];
#pragma unroll
    for (unsigned i = 0; i < kConvKernel; ++i) {
        const unsigned ch = base + lane * 4U;
        w[i] = make_float4(conv_w[static_cast<std::uint64_t>(ch + 0U) * kConvKernel + i],
                           conv_w[static_cast<std::uint64_t>(ch + 1U) * kConvKernel + i],
                           conv_w[static_cast<std::uint64_t>(ch + 2U) * kConvKernel + i],
                           conv_w[static_cast<std::uint64_t>(ch + 3U) * kConvKernel + i]);
    }
    const float q_scale = is_key ? 1.0F : rsqrtf(static_cast<float>(kHeadDim));
    __syncthreads();
    for (unsigned local = wave; local < kConvChunk && first + local < count; local += 8U) {
        const unsigned c0 = lane * 4U;
        float4 s = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
#pragma unroll
        for (unsigned i = 0; i < kConvKernel; ++i) {
            const float4 x = *reinterpret_cast<const float4*>(&raw[local + i][c0]);
            s.x = fmaf(x.x, w[i].x, s.x);
            s.y = fmaf(x.y, w[i].y, s.y);
            s.z = fmaf(x.z, w[i].z, s.z);
            s.w = fmaf(x.w, w[i].w, s.w);
        }
        s.x = round_bf16(s.x / (1.0F + __expf(-s.x)));
        s.y = round_bf16(s.y / (1.0F + __expf(-s.y)));
        s.z = round_bf16(s.z / (1.0F + __expf(-s.z)));
        s.w = round_bf16(s.w / (1.0F + __expf(-s.w)));
        if (is_qk) {
            float sq = s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
#pragma unroll
            for (int d = 16; d; d >>= 1) sq += __shfl_xor_sync(kFull, sq, d);
            const float sc = rsqrtf(sq + epsilon) * q_scale;
            s.x *= sc; s.y *= sc; s.z *= sc; s.w *= sc;
        }
        reinterpret_cast<float4*>(rows.qkv + static_cast<std::uint64_t>(first + local) * rows.stride + base)[lane] = s;
    }
}
