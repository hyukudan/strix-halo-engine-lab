// RMSNorm per (row, stream) -> BF16 [rows, kWide] (vectorized uint4/float4 loads/stores).
__global__ __launch_bounds__(256) void norm_to_bf16_kernel(
    const std::uint16_t* __restrict__ input, const float* __restrict__ norm, float epsilon,
    __nv_bfloat16* __restrict__ out, std::uint32_t rows) {
    const unsigned row = blockIdx.x, stream = blockIdx.y, lane = threadIdx.x;
    if (row >= rows) return;
    constexpr unsigned kVecs = kHidden / 8U;  // 256 for kHidden=2048
    const std::uint16_t* in = input + static_cast<std::size_t>(row) * kWide + stream * kHidden;
    const float* w = norm + stream * kHidden;
    __nv_bfloat16* dst = out + static_cast<std::size_t>(row) * kWide + stream * kHidden;
    float sum = 0.0F;
    if constexpr (kVecs == 256U) {
        const uint4 xv = reinterpret_cast<const uint4*>(in)[lane];
        const unsigned ws[4] = {xv.x, xv.y, xv.z, xv.w};
        float v[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v[2 * k]     = __uint_as_float((ws[k] & 0xffffU) << 16U);
            v[2 * k + 1] = __uint_as_float(ws[k] & 0xffff0000U);
            sum += v[2 * k] * v[2 * k] + v[2 * k + 1] * v[2 * k + 1];
        }
        __shared__ float red[8];
        const unsigned warp = lane >> 5U, l = lane & 31U;
#pragma unroll
        for (unsigned d = 16U; d > 0U; d >>= 1U) sum += __shfl_xor_sync(0xffffffffU, sum, d);
        if (l == 0U) red[warp] = sum;
        __syncthreads();
        float total = (l < 8U) ? red[l] : 0.0F;
#pragma unroll
        for (unsigned d = 4U; d > 0U; d >>= 1U) total += __shfl_xor_sync(0xffffffffU, total, d);
        if (warp == 0U && l == 0U) red[0] = rsqrtf(total * (1.0F / static_cast<float>(kHidden)) + epsilon);
        __syncthreads();
        const float inv = red[0];
        const float4 w0 = reinterpret_cast<const float4*>(w)[2U * lane];
        const float4 w1 = reinterpret_cast<const float4*>(w)[2U * lane + 1U];
        uint4 ov;
        auto* b2 = reinterpret_cast<__nv_bfloat162*>(&ov);
        b2[0] = __floats2bfloat162_rn((v[0] * inv) * w0.x, (v[1] * inv) * w0.y);
        b2[1] = __floats2bfloat162_rn((v[2] * inv) * w0.z, (v[3] * inv) * w0.w);
        b2[2] = __floats2bfloat162_rn((v[4] * inv) * w1.x, (v[5] * inv) * w1.y);
        b2[3] = __floats2bfloat162_rn((v[6] * inv) * w1.z, (v[7] * inv) * w1.w);
        reinterpret_cast<uint4*>(dst)[lane] = ov;
    } else {
        constexpr unsigned kElems = kHidden / 256U;
        float vals[kElems];
#pragma unroll
        for (unsigned i = 0; i < kElems; ++i) {
            const float v = __uint_as_float(static_cast<std::uint32_t>(in[lane + 256U * i]) << 16U);
            vals[i] = v;
            sum += v * v;
        }
        __shared__ float red[8];
        const unsigned warp = lane >> 5U, l = lane & 31U;
#pragma unroll
        for (unsigned d = 16U; d > 0U; d >>= 1U) sum += __shfl_xor_sync(0xffffffffU, sum, d);
        if (l == 0U) red[warp] = sum;
        __syncthreads();
        float total = (l < 8U) ? red[l] : 0.0F;
#pragma unroll
        for (unsigned d = 4U; d > 0U; d >>= 1U) total += __shfl_xor_sync(0xffffffffU, total, d);
        if (warp == 0U && l == 0U) red[0] = rsqrtf(total * (1.0F / static_cast<float>(kHidden)) + epsilon);
        __syncthreads();
        const float inv = red[0];
#pragma unroll
        for (unsigned i = 0; i < kElems; ++i) {
            const unsigned f = lane + 256U * i;
            dst[f] = __float2bfloat16_rn((vals[i] * inv) * w[f]);
        }
    }
}

// Dequant down [kRank, kWide] int8 + fp32 scale/32 (and optionally inject [kStreams, kWide] fp32) -> BF16 [kDownN, kWide].
__global__ __launch_bounds__(256) void dequant_down_bf16_kernel(
    const std::int8_t* __restrict__ codes, const float* __restrict__ scales,
    const float* __restrict__ inject, __nv_bfloat16* __restrict__ dst) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    constexpr std::size_t kTotalGroups = std::size_t{kDownN} * (kWide / 32U);
    if (idx >= kTotalGroups) return;
    const unsigned o = static_cast<unsigned>(idx / (kWide / 32U));
    const unsigned b = static_cast<unsigned>(idx % (kWide / 32U));
    __nv_bfloat16* out = dst + idx * 32U;
    if (o < kRank) {
        const float s = scales[idx];
        const char4* src4 = reinterpret_cast<const char4*>(codes + idx * 32U);
        __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(out);
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) {
            const char4 c = src4[j];
            dst2[2U * j] = __floats2bfloat162_rn(static_cast<float>(c.x) * s, static_cast<float>(c.y) * s);
            dst2[2U * j + 1U] = __floats2bfloat162_rn(static_cast<float>(c.z) * s, static_cast<float>(c.w) * s);
        }
    } else if (inject && o < kRank + kStreams) {
        const float4* src4 = reinterpret_cast<const float4*>(inject + static_cast<std::size_t>(o - kRank) * kWide + b * 32U);
        __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(out);
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) {
            const float4 v = src4[j];
            dst2[2U * j] = __floats2bfloat162_rn(v.x, v.y);
            dst2[2U * j + 1U] = __floats2bfloat162_rn(v.z, v.w);
        }
    } else {
        uint4* dst4 = reinterpret_cast<uint4*>(out);
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) dst4[j] = make_uint4(0U, 0U, 0U, 0U);
    }
}

// Epilogue after down GEMM: [rows, kDownN] FP32 -> low_bf16 [rows, kRank] BF16 + injection [rows, kStreams] FP32.
__global__ __launch_bounds__(256) void low_epilogue_kernel(
    const float* __restrict__ pre, __nv_bfloat16* __restrict__ low_bf16,
    float* __restrict__ injection, std::uint32_t rows) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(rows) * kDownN;
    if (idx >= total) return;
    const unsigned r = static_cast<unsigned>(idx / kDownN);
    const unsigned o = static_cast<unsigned>(idx % kDownN);
    const float scaled = pre[idx] * (1.0F / static_cast<float>(kStreams));
    const float g = lt_sigmoid(scaled);
    if (o < kRank) {
        low_bf16[static_cast<std::size_t>(r) * kRank + o] = __float2bfloat16_rn(scaled * g);
    } else if (injection && o < kRank + kStreams) {
        injection[static_cast<std::size_t>(r) * kStreams + (o - kRank)] = g + g;
    }
}

// Dequant up_codes [kRank/4, kStreams, kHidden] uint32 + up_scales [kRank/32, kStreams, kHidden] -> [kWide, kRank] BF16.
__global__ __launch_bounds__(256) void dequant_up_bf16_kernel(
    const std::uint32_t* __restrict__ codes, const float* __restrict__ scales,
    __nv_bfloat16* __restrict__ dst) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    constexpr std::size_t kTotalQuads = std::size_t{kRank / 4U} * kWide;
    if (idx >= kTotalQuads) return;
    const unsigned q = static_cast<unsigned>(idx / kWide);
    const unsigned sf = static_cast<unsigned>(idx % kWide);
    const unsigned s = sf / kHidden, f = sf % kHidden;
    const unsigned b = q >> 3U;
    const std::uint32_t word = codes[(static_cast<std::size_t>(q) * kStreams + s) * kHidden + f];
    const float sc = scales[(static_cast<std::size_t>(b) * kStreams + s) * kHidden + f];
    const signed char c0 = static_cast<signed char>(word & 255U);
    const signed char c1 = static_cast<signed char>((word >> 8U) & 255U);
    const signed char c2 = static_cast<signed char>((word >> 16U) & 255U);
    const signed char c3 = static_cast<signed char>((word >> 24U) & 255U);
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(dst + static_cast<std::size_t>(sf) * kRank + q * 4U);
    dst2[0] = __floats2bfloat162_rn(static_cast<float>(c0) * sc, static_cast<float>(c1) * sc);
    dst2[1] = __floats2bfloat162_rn(static_cast<float>(c2) * sc, static_cast<float>(c3) * sc);
}

// Mix epilogue: out[r, f] = bf16(0.25f * sum_s x_bf16[r, s, f] * sigmoid(gates_bf16[r, s, f])) (vectorized uint4 = 8 BF16).
__global__ __launch_bounds__(256) void mix_epilogue_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_bf16, const __nv_bfloat16* __restrict__ gates_bf16,
    std::uint16_t* __restrict__ output, std::uint32_t rows) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(rows) * (kHidden / 8U);
    if (idx >= total) return;
    const unsigned r = static_cast<unsigned>(idx / (kHidden / 8U));
    const unsigned f8 = static_cast<unsigned>(idx % (kHidden / 8U));
    float m[8]{};
#pragma unroll
    for (unsigned s = 0; s < kStreams; ++s) {
        const std::size_t off = (static_cast<std::size_t>(r) * kWide + s * kHidden) / 8U + f8;
        const uint4 xv = reinterpret_cast<const uint4*>(x_bf16)[off];
        const uint4 gv = reinterpret_cast<const uint4*>(gates_bf16)[off];
        const auto* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 xf = __bfloat1622float2(xb[k]);
            const float2 gf = __bfloat1622float2(gb[k]);
            m[2 * k]     += xf.x * lt_sigmoid(gf.x);
            m[2 * k + 1] += xf.y * lt_sigmoid(gf.y);
        }
    }
    uint4 ov;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int k = 0; k < 4; ++k) ob[k] = __floats2bfloat162_rn(m[2 * k] * 0.25F, m[2 * k + 1] * 0.25F);
    reinterpret_cast<uint4*>(output)[idx] = ov;
}

// Fast router helpers for turbo mode (replaces scalar FP32 route_logits + 52 MB bit-table route_select).
__global__ __launch_bounds__(256) void f32_to_bf16_vec_kernel(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, std::size_t n4) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = reinterpret_cast<const float4*>(src)[i];
    uint2 out;
    auto* b2 = reinterpret_cast<__nv_bfloat162*>(&out);
    b2[0] = __floats2bfloat162_rn(v.x, v.y);
    b2[1] = __floats2bfloat162_rn(v.z, v.w);
    reinterpret_cast<uint2*>(dst)[i] = out;
}

template <unsigned K>
__global__ __launch_bounds__(256) void fast_route_select_256_kernel(
    const float* __restrict__ logits, std::uint32_t rows, bool normalize,
    std::uint32_t* __restrict__ ids, float* __restrict__ weights) {
    const unsigned lane = threadIdx.x & 31U;
    const unsigned row = blockIdx.x * 8U + (threadIdx.x >> 5U);
    if (row >= rows) return;
    const float* lr = logits + static_cast<std::size_t>(row) * 256ULL;
    float v[8];
    float mx = -1e30F;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float x = lr[j * 32U + lane];
        v[j] = x;
        mx = fmaxf(mx, x);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, d));
    float p[8];
    float sum = 0.0F;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float e = __expf(v[j] - mx);
        p[j] = e;
        sum += e;
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffU, sum, d);
    const float inv_sum = 1.0F / sum;
#pragma unroll
    for (int j = 0; j < 8; ++j) p[j] *= inv_sum;

    unsigned picked = 0U;
    float top_sum = 0.0F;
    float out_w[8];
    unsigned out_id[8];
#pragma unroll
    for (unsigned s = 0; s < K; ++s) {
        float best_p = -1.0F;
        unsigned best_i = 0xffffffffU;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if ((picked & (1U << j)) != 0U) continue;
            const unsigned idx = static_cast<unsigned>(j) * 32U + lane;
            if (p[j] > best_p || (p[j] == best_p && idx < best_i)) { best_p = p[j]; best_i = idx; }
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const float op = __shfl_xor_sync(0xffffffffU, best_p, d);
            const unsigned oi = __shfl_xor_sync(0xffffffffU, best_i, d);
            if (op > best_p || (op == best_p && oi < best_i)) { best_p = op; best_i = oi; }
        }
        if ((best_i & 31U) == lane) picked |= (1U << (best_i >> 5U));
        out_id[s] = best_i;
        out_w[s] = best_p;
        top_sum += best_p;
    }
    const float norm_inv = (normalize && top_sum > 0.0F) ? (1.0F / top_sum) : 1.0F;
    if (lane < K) {
        ids[static_cast<std::size_t>(row) * K + lane] = out_id[lane];
        weights[static_cast<std::size_t>(row) * K + lane] = out_w[lane] * norm_inv;
    }
}
