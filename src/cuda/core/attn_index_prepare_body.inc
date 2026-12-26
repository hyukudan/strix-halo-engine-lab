// Indexed attention: projection, RMS/rotary preparation, KV storage and pooled keys.

// ------------------------------------------------------------------------------------------------------------------
// Indexer projection: linear_to_float_rows_kernel<bf16,16> (H:3566-3591; S:182274 = ..._kernelILNS0_10WeightKindE2ELj16E..).
// Per (row, output o): thread t (256) keeps sum = fma(act[t+256k], w[o][t+256k], sum), k = 0..9 ascending from 0
// (S:182477-182494 v_fmac_f32 vSUM, vW, vACT: contracted); then the LDS tree strides 128, 64, ..., 1
// (scratch[t] += scratch[t+stride], S:182536-), round_bf16. One addition commutes, so any (lower, upper) operand order.
// CUDA: block = 8 rows x a slice of 64 outputs, 4 outputs per pass; the 8 activation rows staged once in shared memory
// (BF16), each activation read from shared memory feeds 4 FMAs (4 weight rows in registers); strides 128/64/32 in shared
// memory, 16..1 by shuffles (4 (row, output) pairs per warp).
constexpr unsigned kIdxRows = 8, kIdxOuts = 4, kIdxOutputs = kIndexQWidth + kIndexDim, kIdxSlice = 64;
constexpr unsigned kIdxK = kHidden / 256U;
constexpr unsigned kIdxPairs = kIdxRows * kIdxOuts;  // 32
constexpr std::size_t kIdxSmem = kIdxRows * kHidden * sizeof(std::uint16_t) + kIdxPairs * 256U * sizeof(float);
// Decode form (rows <= 8): kIdxWide outputs per CTA (same per-output arithmetic), 640/kIdxWide CTAs instead of 10.
constexpr unsigned kIdxWide = 4;
static_assert(kHidden % 256U == 0U && kIdxK > 0U);
static_assert(kIdxSlice % kIdxOuts == 0 && kIdxOutputs % kIdxSlice == 0 && kIdxWide % kIdxOuts == 0 && kIdxOutputs % kIdxWide == 0);

template <unsigned kSlice>
__global__ __launch_bounds__(256) void indexer_kernel(const std::uint16_t* __restrict__ hidden, std::uint32_t rows,
    const std::uint16_t* __restrict__ wq, const std::uint16_t* __restrict__ wk, float* __restrict__ iq, float* __restrict__ ik) {
    extern __shared__ __align__(16) unsigned char smem[];
    auto* act = reinterpret_cast<std::uint16_t*>(smem);
    auto* red = reinterpret_cast<float*>(smem + kIdxRows * kHidden * sizeof(std::uint16_t));  // [pair = r*4+oo][256]
    const unsigned t = threadIdx.x, lane = t & 31U, warp = t >> 5U;
    const std::uint32_t r0 = blockIdx.x * kIdxRows;
    const unsigned nr = min(kIdxRows, rows - r0);
    {
        const auto* src = reinterpret_cast<const uint4*>(hidden + static_cast<std::uint64_t>(r0) * kHidden);
        auto* dst = reinterpret_cast<uint4*>(act);
        const unsigned n = nr * kHidden / 8U, total = kIdxRows * kHidden / 8U;
        for (unsigned i = t; i < total; i += 256U) dst[i] = i < n ? src[i] : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    for (unsigned o0 = blockIdx.y * kSlice; o0 < (blockIdx.y + 1U) * kSlice; o0 += kIdxOuts) {
        float w[kIdxOuts][kIdxK];
#pragma unroll
        for (unsigned oo = 0; oo < kIdxOuts; ++oo) {
            const unsigned o = o0 + oo;
            const std::uint16_t* wrow = o < kIndexQWidth ? wq + static_cast<std::uint64_t>(o) * kHidden
                                                         : wk + static_cast<std::uint64_t>(o - kIndexQWidth) * kHidden;
#pragma unroll
            for (unsigned k = 0; k < kIdxK; ++k) w[oo][k] = bf16f(__ldg(wrow + t + 256U * k));
        }
#pragma unroll 2
        for (unsigned r = 0; r < kIdxRows; ++r) {
            float sum[kIdxOuts];
#pragma unroll
            for (unsigned oo = 0; oo < kIdxOuts; ++oo) sum[oo] = 0.0F;
#pragma unroll
            for (unsigned k = 0; k < kIdxK; ++k) {
                const float a = bf16f(act[r * kHidden + t + 256U * k]);
#pragma unroll
                for (unsigned oo = 0; oo < kIdxOuts; ++oo) sum[oo] = __fmaf_rn(a, w[oo][k], sum[oo]);
            }
#pragma unroll
            for (unsigned oo = 0; oo < kIdxOuts; ++oo) red[(r * kIdxOuts + oo) * 256U + t] = sum[oo];
        }
        __syncthreads();
#pragma unroll
        for (unsigned level = 0; level < 3U; ++level) {
            const unsigned half = 128U >> level, shift = 7U - level;
            for (unsigned i = t; i < kIdxPairs * half; i += 256U) {
                const unsigned pr = i >> shift, j = i & (half - 1U);
                red[pr * 256U + j] = __fadd_rn(red[pr * 256U + j], red[pr * 256U + j + half]);
            }
            __syncthreads();
        }
#pragma unroll
        for (unsigned pp = 0; pp < kIdxPairs / 8U; ++pp) {
            const unsigned pr = warp * (kIdxPairs / 8U) + pp, r = pr / kIdxOuts, o = o0 + pr % kIdxOuts;
            float v = red[pr * 256U + lane];
#pragma unroll
            for (unsigned d = 16U; d > 0U; d >>= 1U) v = __fadd_rn(v, __shfl_down_sync(kFull, v, d));
            if (lane == 0U && r < nr) {
                const auto row = static_cast<std::uint64_t>(r0 + r);
                if (o < kIndexQWidth) iq[row * kIndexQWidth + o] = round_bf16(v);
                else ik[row * kIndexDim + (o - kIndexQWidth)] = round_bf16(v);
            }
        }
        __syncthreads();
    }
}

// ------------------------------------------------------------------------------------------------------------------
// norm_rope_body (H:865-996), kernel norm_rope_rows_kernel<f32,64> (S:314600-315315). One block per (head, row), one
// thread per feature:
//   red[f] = x*x (S:314638 v_mul), LDS tree strides hd/2..1 (S:314662 v_add);
//   mean = red/hd + eps (S:314676-314694: correctly rounded v_div sequence, then v_add); inv = rsqrtf(mean) (S:314696-314701
//   OCML: scale by 2^24 below 2^-126, v_rsq, scale 2^12) = amd_rsqrtf;
//   y = round_bf16((x*inv)*w) (S:314704, 314707: two v_mul);
//   RoPE f < 64, pair = f % 32: res = a*cos (S:315272 v_mul) then f >= 32: fma(b, sin, a*cos) (S:315293 v_fmac),
//   f < 32: fma(-b, sin, a*cos) (S:315302 v_fma -v0); b = y[f -/+ 32]; round_bf16.
__device__ __forceinline__ void norm_rope_kernel_body(float* __restrict__ values, std::uint64_t row_stride, std::uint32_t head_dim,
    std::uint32_t head_stride, const float* __restrict__ norm, std::uint64_t first_position, const float2* __restrict__ cs,
    am::Tables tables) {
    extern __shared__ float nsm[];
    float* source = nsm;
    float* reduction = nsm + head_dim;
    const auto head = blockIdx.x, row = blockIdx.y, f = threadIdx.x;
    const auto position = first_position + row;
    float* v = values + row * row_stride + static_cast<std::uint64_t>(head) * head_stride;
    const float input = v[f];
    source[f] = input;
    reduction[f] = __fmul_rn(input, input);
    __syncthreads();
    for (std::uint32_t stride = head_dim / 2U; stride > 0; stride >>= 1U) {
        if (f < stride) reduction[f] = __fadd_rn(reduction[f], reduction[f + stride]);
        __syncthreads();
    }
    const float mean = __fadd_rn(__fdiv_rn(reduction[0], static_cast<float>(head_dim)), kEpsilon);
    const float inv = am::amd_rsqrtf(tables, mean);
    const float y = round_bf16(__fmul_rn(__fmul_rn(input, inv), norm[f]));
    source[f] = y;
    __syncthreads();
    float result = y;
    if (f < kRotaryDim) {
        const auto pair = f % kRotaryPairs;
        const float2 c = cs[position * kRotaryPairs + pair];
        result = f < kRotaryPairs
                      ? core::row_math::rotate_half_fma<false>(y, source[f + kRotaryPairs], c.x, c.y)
                      : core::row_math::rotate_half_fma<true>(y, source[f - kRotaryPairs], c.x, c.y);
    }
    v[f] = round_bf16(result);
}
__global__ void norm_rope_kernel(float* __restrict__ values, std::uint64_t row_stride, std::uint32_t head_dim,
    std::uint32_t head_stride, const float* __restrict__ norm, std::uint64_t first_position, const float2* __restrict__ cs,
    am::Tables tables) {
    norm_rope_kernel_body(values, row_stride, head_dim, head_stride, norm, first_position, cs, tables);
}

// ------------------------------------------------------------------------------------------------------------------
// store_rows_kernel<Rows> (H:3647-3671): raw index key, K, V -> BF16 (exact for BF16-valued inputs).
template <bool Fp16>
__device__ __forceinline__ std::uint16_t encode_kv16(float value) {
    if constexpr (Fp16) return __half_as_ushort(__float2half_rn(value));
    return to_bf16(value);
}

template <bool Fp16 = false>
__device__ __forceinline__ void store_kernel_body(const float* __restrict__ ik, const float* __restrict__ k, const float* __restrict__ v,
    std::uint64_t first_position, std::uint16_t* __restrict__ raw, std::uint16_t* __restrict__ kv) {
    const auto r = blockIdx.y;
    const auto f = blockIdx.x * blockDim.x + threadIdx.x;
    const auto position = first_position + r;
    if (f < kIndexDim) raw[position * kIndexDim + f] = to_bf16(ik[static_cast<std::uint64_t>(r) * kIndexDim + f]);
    if (f < kKvWidth) {
        const auto base = position * kKvWidth * 2ULL;
        kv[base + f] = encode_kv16<Fp16>(k[static_cast<std::uint64_t>(r) * kKvWidth + f]);
        kv[base + kKvWidth + f] = encode_kv16<Fp16>(v[static_cast<std::uint64_t>(r) * kKvWidth + f]);
    }
}
template <bool Fp16 = false>
__global__ void store_kernel(const float* __restrict__ ik, const float* __restrict__ k, const float* __restrict__ v,
    std::uint64_t first_position, std::uint16_t* __restrict__ raw, std::uint16_t* __restrict__ kv) {
    store_kernel_body<Fp16>(ik, k, v, first_position, raw, kv);
}

// ------------------------------------------------------------------------------------------------------------------
// block_pool_kernel<f32> (H:4172-4208 via the listing at H:3973-4010; S:317565-318324). One block per 4-token block,
// 128 threads:
//   mean = 0 + k0 + k1 + k2 + k3 (S:317611 v_add chain), mean /= 4 (correctly rounded div S:317616-317631), round_bf16;
//   sq = mean*mean (S:317641), LDS tree 64..1; inv = rsqrtf(sq/128 + eps) (S:317677-317705);
//   round_bf16((mean*inv)*w) (S:317706, 317709); RoPE at position 4*block: fma(+-b, sin, a*cos) (S:318275, 318296,
//   318305) exactly as norm_rope; round_bf16.
// block = the pooled block this CTA computes (the launchers pass first_block + blockIdx.x, or a grid-stride index)
__device__ __forceinline__ void block_pool_kernel_body(const std::uint16_t* __restrict__ raw, std::uint32_t block,
    const float* __restrict__ key_norm, const float2* __restrict__ cs, am::Tables tables, float* __restrict__ pooled_keys) {
    __shared__ float pooled[kIndexDim], scratch[kIndexDim];
    const auto f = threadIdx.x;
    const auto token_start = static_cast<std::uint64_t>(block) * kRatio;
    float mean = 0.0F;
    for (std::uint32_t o = 0; o < kRatio; ++o) mean = __fadd_rn(mean, bf16f(raw[(token_start + o) * kIndexDim + f]));
    mean = __fdiv_rn(mean, static_cast<float>(kRatio));
    mean = round_bf16(mean);
    pooled[f] = mean;
    scratch[f] = __fmul_rn(mean, mean);
    __syncthreads();
    for (std::uint32_t stride = kIndexDim / 2U; stride > 0; stride >>= 1U) {
        if (f < stride) scratch[f] = __fadd_rn(scratch[f], scratch[f + stride]);
        __syncthreads();
    }
    const float inv = am::amd_rsqrtf(tables, __fadd_rn(__fdiv_rn(scratch[0], static_cast<float>(kIndexDim)), kEpsilon));
    const float y = round_bf16(__fmul_rn(__fmul_rn(mean, inv), key_norm[f]));
    pooled[f] = y;
    __syncthreads();
    float rotated = y;
    if (f < kRotaryDim) {
        const auto pair = f % kRotaryPairs;
        const float2 c = cs[token_start * kRotaryPairs + pair];
        rotated = f < kRotaryPairs
                      ? core::row_math::rotate_half_fma<false>(y, pooled[f + kRotaryPairs], c.x, c.y)
                      : core::row_math::rotate_half_fma<true>(y, pooled[f - kRotaryPairs], c.x, c.y);
    }
    pooled_keys[static_cast<std::uint64_t>(block) * kIndexDim + f] = round_bf16(rotated);
}
__global__ void block_pool_kernel(const std::uint16_t* __restrict__ raw, std::uint32_t first_block,
    const float* __restrict__ key_norm, const float2* __restrict__ cs, am::Tables tables, float* __restrict__ pooled_keys) {
    block_pool_kernel_body(raw, first_block + blockIdx.x, key_norm, cs, tables, pooled_keys);
}

// ------------------------------------------------------------------------------------------------------------------
// Lane-xor reduce-scatter qsa_scatter<P> (H:3882-3913): step D = 16 (permlanex16 identity = lane ^ 16), 8, 4, 2, 1
// (DPP row_xmask = lane ^ D) halves the carried values, the lower lane keeping the lower half; each step adds the
// partials of lanes L and L ^ D (one addition: operand order irrelevant). Per value this is the 32-lane tree
// x_L + x_{L^16}, then ^8, ^4, ^2, ^1, i.e. lane 0's shfl_down 16..1 tree.
