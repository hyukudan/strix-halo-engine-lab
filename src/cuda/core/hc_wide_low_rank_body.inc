// Wide low-rank hyper-connection stages. The binding supplies the shape, packed-weight layout and math policy.

// ---------------------------------------------------------------------------------------------------------------------
// HC pack (replaces wide2_pack_down_kernel, hip_hyper_mix_launcher.hip:2887-2905: data movement only).
constexpr std::size_t kDownCodeBytes = std::size_t{kRank} * kWide;                  // int8
constexpr std::size_t kDownScaleBytes = std::size_t{kRank} * (kWide / 32U) * 4U;
constexpr std::size_t kUpCodeBytes = std::size_t{kRank / 4U} * kStreams * kHidden * 4U;
constexpr std::size_t kUpScaleBytes = std::size_t{kRank / 32U} * kStreams * kHidden * 4U;

__global__ void hc_pack_kernel(const unsigned char* __restrict__ down, const unsigned char* __restrict__ up, HcPacked p) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr unsigned kDownItems = kRank * (kWide / 32U), kUpItems = kWide * (kRank / 32U);
    if (id < kDownItems) {
        const unsigned o = id / (kWide / 32U), b = id % (kWide / 32U);
        const unsigned char* block = down + (static_cast<std::size_t>(o) * (kWide / 32U) + b) * 34U;
        p.down_scales[id] = half_bits_to_float(static_cast<std::uint16_t>(block[0] | (block[1] << 8U)));
        std::uint32_t* dst = reinterpret_cast<std::uint32_t*>(p.down_codes + static_cast<std::size_t>(o) * kWide + b * 32U);
#pragma unroll
        for (unsigned w = 0; w < 8U; ++w)
            dst[w] = static_cast<std::uint32_t>(block[2 + 4 * w]) | (static_cast<std::uint32_t>(block[3 + 4 * w]) << 8U) |
                (static_cast<std::uint32_t>(block[4 + 4 * w]) << 16U) | (static_cast<std::uint32_t>(block[5 + 4 * w]) << 24U);
    } else if (id < kDownItems + kUpItems) {
        const unsigned u = id - kDownItems, row = u / (kRank / 32U), b = u % (kRank / 32U);
        const unsigned s = row / kHidden, f = row % kHidden;
        const unsigned char* block = up + (static_cast<std::size_t>(row) * (kRank / 32U) + b) * 34U;
        p.up_scales[(static_cast<std::size_t>(b) * kStreams + s) * kHidden + f] =
            half_bits_to_float(static_cast<std::uint16_t>(block[0] | (block[1] << 8U)));
#pragma unroll
        for (unsigned w = 0; w < 8U; ++w)
            p.up_codes[(static_cast<std::size_t>(b * 8U + w) * kStreams + s) * kHidden + f] =
                static_cast<std::uint32_t>(block[2 + 4 * w]) | (static_cast<std::uint32_t>(block[3 + 4 * w]) << 8U) |
                (static_cast<std::uint32_t>(block[4 + 4 * w]) << 16U) | (static_cast<std::uint32_t>(block[5 + 4 * w]) << 24U);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// [N] rows_prepare_hyper_norm_kernel (hip_hyper_mix_launcher.hip:1757-1776): one block per (row, stream), 256 threads.
// Compact (lever qwen_hc_compact_norm, tiled paths): only the inverse is stored, at normalized[row][stream]
// (the wide part of the row is otherwise unused); the consumers rebuild (x * inverse) * w from the BF16 input with the
// same two roundings (norm_value), so every value they use is bit-identical while 40 KB per row are neither written
// nor read twice.
__device__ __forceinline__ float norm_value(std::uint16_t x, float inverse, float w) {
    return __fmul_rn(__fmul_rn(bf16_to_float(x), inverse), w);
}
// Four normalized values of features col..col+3 (col % 4 == 0, inside one stream) of one row: the stored FP32 values,
// or (Compact) the bit-identical rebuild from the BF16 input and the stored inverse.
template <bool Compact>
__device__ __forceinline__ float4 load_x4(const float* x_rows, const std::uint16_t* xin, const float* xnorm, std::size_t row, unsigned col) {
    if constexpr (Compact) {
        const uint2 v = *reinterpret_cast<const uint2*>(xin + row * kWide + col);
        const float inv = x_rows[row * kNormalizedPitch + col / kHidden];
        const float4 w = *reinterpret_cast<const float4*>(xnorm + col);
        return make_float4(norm_value(static_cast<std::uint16_t>(v.x), inv, w.x), norm_value(static_cast<std::uint16_t>(v.x >> 16U), inv, w.y),
                           norm_value(static_cast<std::uint16_t>(v.y), inv, w.z), norm_value(static_cast<std::uint16_t>(v.y >> 16U), inv, w.w));
    } else {
        return *reinterpret_cast<const float4*>(x_rows + row * kNormalizedPitch + col);
    }
}
template <bool Compact = false, class Stream = std::uint16_t>
__global__ __launch_bounds__(256) void hc_norm_kernel(const Stream* __restrict__ input, const float* __restrict__ norm,
    float epsilon, float* __restrict__ normalized, am::Tables t) {
    const unsigned row = blockIdx.x, stream = blockIdx.y, lane = threadIdx.x;
    const Stream* in = input + static_cast<std::size_t>(row) * kWide + stream * kHidden;
    float* out = normalized + static_cast<std::size_t>(row) * kNormalizedPitch + stream * kHidden;
    __shared__ float reduction[256];
    __shared__ float inverse;
    float values[kHidden / 256U];
    float sum = 0.0F;
#pragma unroll
    for (unsigned i = 0; i < kHidden / 256U; ++i) {  // features lane, lane + 256, ... ascending
        values[i] = activation_value(in[lane + 256U * i]);
        sum = __fmaf_rn(values[i], values[i], sum);
    }
    reduction[lane] = sum;
    __syncthreads();
    // LDS tree :1768-1771: reduction[l] += reduction[l + stride], stride 128, 64, ..., 1, barrier after each level.
    for (unsigned stride = 128U; stride > 16U; stride >>= 1U) {
        if (lane < stride) reduction[lane] = __fadd_rn(reduction[lane], reduction[lane + stride]);
        __syncthreads();
    }
    if (lane < 32U) {  // strides 16..1 inside warp 0: the same pairs (l, l + stride) as the LDS levels
        float v = __fadd_rn(reduction[lane], reduction[lane + 16U]);
#pragma unroll
        for (unsigned stride = 8U; stride > 0U; stride >>= 1U) v = __fadd_rn(v, __shfl_down_sync(0xffffffffU, v, stride));
        if (lane == 0U) inverse = am::amd_rsqrtf(t, __fadd_rn(__fdiv_rn(v, static_cast<float>(kHidden)), epsilon));
        if (Compact && lane == 0U) normalized[static_cast<std::size_t>(row) * kNormalizedPitch + stream] = inverse;
    }
    if constexpr (Compact) return;
    __syncthreads();
    const float inv = inverse;
    const float* w = norm + stream * kHidden;
#pragma unroll
    for (unsigned i = 0; i < kHidden / 256U; ++i)
        out[lane + 256U * i] = __fmul_rn(__fmul_rn(values[i], inv), w[lane + 256U * i]);
}

// ---------------------------------------------------------------------------------------------------------------------
// [P] wide2_splitk_hyper_projection_kernel<8, true> (hip_hyper_mix_launcher.hip:2907-3050).
// Per (row, output) the HIP DAG is (window lane l = 0..31, tile T = 0..15, sub-chunk s = 0..4, j = 0..3):
//   leaf(T, l)  = fma chain from 0 over s, j ascending: acc = fma(x[f], c[f], acc), f = 640 T + 128 s + 4 l + j
//   tile(T)     = xor butterfly over l with distances 16, 8, 4, 2, 1 (wide2_lane_tree :2865-2876 on bit-reversed
//                 hardware lanes = window-lane distances 16, 8, 4, 2, 1; same as the serial __shfl_xor 16..1 :1081-1086)
//   total       = ((0 + tile(0)) + tile(1)) + ... + tile(15)   (:3000-3006)
//   low         = (total/4) * sigmoid(total/4);  injection = 2 * sigmoid(total/4)   (:3016-3030)
// CUDA mapping (same as HIP): block = 8 warps x 8 outputs, 16 rows; hardware lane = window lane; 128 accumulators
// (16 rows x 8 outputs) per lane. The butterfly is a transpose-reduce: at each level a lane keeps the half of its
// items selected by its lane bit and receives its partner's value of the same items, so after 5 levels lane L holds
// 4 finished (row, output) pairs: row q = 8 b4 + 4 b3 + 2 b2 + b1, outputs 4 b0 + i (b = bits of L).
namespace hcs = exact_shape;
constexpr unsigned kProjRows = hcs::kProjRows, kProjOutputs = hcs::kProjOutputs, kProjWarps = hcs::kProjWarps, kProjItems = hcs::kProjItems;
constexpr unsigned kProjLowBlocks = hcs::kProjLowBlocks;  // 5
constexpr unsigned kProjInjRows = hcs::kProjInjRows, kProjInjItems = hcs::kProjInjItems;  // 2 rows x 4 outputs per warp
static_assert(hcs::kStreams == kStreams && hcs::kHidden == kHidden && hcs::kWide == kWide && hcs::kRank == kRank, "shape header");

// One butterfly level at distance 16 >> Level: items [0, half) keep the lane's half and add the partner's same items.
template <unsigned Level> __device__ __forceinline__ void fold_level(float (&acc)[kProjItems], unsigned lane) {
    constexpr unsigned distance = 16U >> Level, half = 64U >> Level;
    const bool upper = (lane & distance) != 0U;
#pragma unroll
    for (unsigned i = 0; i < half; ++i) {
        const float keep = upper ? acc[i + half] : acc[i];
        const float send = upper ? acc[i] : acc[i + half];
        acc[i] = __fadd_rn(keep, __shfl_xor_sync(0xffffffffU, send, distance));
    }
}

// x_rows and low_rows are the same workspace (normalized part read, low part written): no __restrict__ on them.
template <bool Compact = false>
__global__ __launch_bounds__(256, 1) void hc_projection_kernel(const float* x_rows, std::uint32_t rows,
    const std::int8_t* __restrict__ down_codes, const float* __restrict__ down_scales, const float* __restrict__ inject,
    float* low_rows, float* __restrict__ injection, am::Tables t, const std::uint16_t* __restrict__ xin = nullptr,
    const float* __restrict__ xnorm = nullptr) {
    __shared__ float4 xs[2][kProjRows][32];
    const unsigned warp = threadIdx.x / 32U, lane = threadIdx.x % 32U, row0 = blockIdx.y * kProjRows;
    // Injection block: every warp works, warp w owns rows 2w, 2w + 1 of the block x the 4 injection outputs (8 chains per lane);
    // the same leaves, the same xor tree and the same tile sum as one warp running all 16 rows with 4 zero outputs did.
    const bool is_inject = blockIdx.x >= kProjLowBlocks;
    const unsigned first = is_inject ? 0U : (blockIdx.x * kProjWarps + warp) * kProjOutputs;
    const unsigned total_outputs = is_inject ? kStreams : kRank;
    const bool active = first < total_outputs;

    const auto fetch = [&](unsigned chunk, float4 (&next)[2]) {
#pragma unroll
        for (unsigned m = 0; m < 2U; ++m) {
            const unsigned e = threadIdx.x + 256U * m, r = e / 32U, k = e % 32U;
            next[m] = row0 + r < rows ? load_x4<Compact>(x_rows, xin, xnorm, row0 + r, (chunk / hcs::kSub) * hcs::kTileW + (chunk % hcs::kSub) * 128U + k * 4U)
                                      : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        }
    };

    float acc[kProjItems], total[4], inj_total[kProjInjItems];
#pragma unroll
    for (unsigned i = 0; i < kProjItems; ++i) acc[i] = 0.0F;
#pragma unroll
    for (unsigned i = 0; i < 4U; ++i) total[i] = 0.0F;
#pragma unroll
    for (unsigned i = 0; i < kProjInjItems; ++i) inj_total[i] = 0.0F;
    // Weights of the next chunk are loaded one chunk ahead (as HIP's load_weights, :2975): raw[] holds, for the Q8
    // blocks, the 8 code words then the 8 scales (bits); for the injection block, the 4 x 4 FP32 weights.
    std::uint32_t raw[16];
    const auto load_raw = [&](unsigned chunk) {
        const unsigned feature = (chunk / hcs::kSub) * hcs::kTileW + (chunk % hcs::kSub) * 128U + lane * 4U;
        if (is_inject) {
#pragma unroll
            for (unsigned p = 0; p < 4U; ++p) {
                const float4 w = first + p < total_outputs ?
                    *reinterpret_cast<const float4*>(inject + static_cast<std::size_t>(first + p) * kWide + feature) :
                    make_float4(0.0F, 0.0F, 0.0F, 0.0F);
                raw[4U * p] = __float_as_uint(w.x); raw[4U * p + 1U] = __float_as_uint(w.y);
                raw[4U * p + 2U] = __float_as_uint(w.z); raw[4U * p + 3U] = __float_as_uint(w.w);
            }
        } else {
#pragma unroll
            for (unsigned p = 0; p < kProjOutputs; ++p) {
                raw[p] = *reinterpret_cast<const std::uint32_t*>(down_codes + static_cast<std::size_t>(first + p) * kWide + feature);
                raw[8U + p] = __float_as_uint(down_scales[static_cast<std::size_t>(first + p) * (kWide / 32U) + feature / 32U]);
            }
        }
    };
    // Chunk order: hcs::proj_pipeline (request chunk + 1 at the top, decode its coefficients after the body of chunk).
    float c[kProjOutputs][4];
    float4 next[2];
    const auto request = [&](unsigned chunk) {  // x tile (every thread stages) and weight words (active warps) of one chunk
        fetch(chunk, next);
        if (active) load_raw(chunk);
    };
    const auto decode = [&]() {
        if (!active) return;
#pragma unroll
        for (unsigned p = 0; p < kProjOutputs; ++p)
#pragma unroll
            for (unsigned j = 0; j < 4U; ++j)
                // injection: FP32 weights (outputs 4..7 of the injection warp are zero, as HIP's padding);
                // Q8: coefficient = scale * float(code), exact (:2967-2971)
                c[p][j] = is_inject ? (p < 4U ? __uint_as_float(raw[4U * p + j]) : 0.0F) :
                    __fmul_rn(__uint_as_float(raw[8U + p]), static_cast<float>(static_cast<signed char>((raw[p] >> (8U * j)) & 255U)));
    };
    const auto store = [&](unsigned chunk) {
#pragma unroll
        for (unsigned m = 0; m < 2U; ++m) {
            const unsigned e = threadIdx.x + 256U * m;
            xs[chunk & 1U][e / 32U][e % 32U] = next[m];
        }
    };
    const auto body = [&](unsigned chunk) {
        if (active) {
            const float4 (*x)[32] = xs[chunk & 1U];
            if (is_inject) {
#pragma unroll
                for (unsigned rr = 0; rr < kProjInjRows; ++rr) {
                    const float4 v = x[kProjInjRows * warp + rr][lane];
                    const float in[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                    for (unsigned j = 0; j < 4U; ++j)
#pragma unroll
                        for (unsigned p = 0; p < kStreams; ++p)
                            acc[rr * kStreams + p] = __fmaf_rn(in[j], c[p][j], acc[rr * kStreams + p]);
                }
                if (chunk % hcs::kSub == hcs::kSub - 1U) {
                    // Tile fold: xor butterfly, distances 16, 8, 4, 2, 1 -- per item the same pairs as the transpose-reduce form.
#pragma unroll
                    for (unsigned i = 0; i < kProjInjItems; ++i) {
                        float v = acc[i];
#pragma unroll
                        for (unsigned d = 16U; d > 0U; d >>= 1U) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffU, v, d));
                        inj_total[i] = __fadd_rn(inj_total[i], v);
                        acc[i] = 0.0F;
                    }
                }
            } else {
#pragma unroll
            for (unsigned r = 0; r < kProjRows; ++r) {
                const float4 v = x[r][lane];
                const float in[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (unsigned j = 0; j < 4U; ++j)
#pragma unroll
                    for (unsigned p = 0; p < kProjOutputs; ++p) acc[r * kProjOutputs + p] = __fmaf_rn(in[j], c[p][j], acc[r * kProjOutputs + p]);
            }
            if (chunk % hcs::kSub == hcs::kSub - 1U) {
                // Tile fold: xor butterfly, distances 16, 8, 4, 2, 1 (transpose-reduce form, see above).
                fold_level<0>(acc, lane); fold_level<1>(acc, lane); fold_level<2>(acc, lane); fold_level<3>(acc, lane);
                fold_level<4>(acc, lane);
#pragma unroll
                for (unsigned i = 0; i < 4U; ++i) total[i] = __fadd_rn(total[i], acc[i]);
#pragma unroll
                for (unsigned i = 0; i < kProjItems; ++i) acc[i] = 0.0F;
            }
            }
        }
    };
    hcs::proj_pipeline(request, decode, store, body, [] { __syncthreads(); });
    if (!active) return;
    if (is_inject) {  // lane i < 8 finishes item i = (row 2w + i / 4, output i % 4); every lane holds all 8 folded totals
        float v = inj_total[0];
#pragma unroll
        for (unsigned i = 1; i < kProjInjItems; ++i) v = lane == i ? inj_total[i] : v;
        const unsigned row = row0 + kProjInjRows * warp + lane / kStreams;
        if (lane >= kProjInjItems || row >= rows) return;
        const float sig = amd_sigmoid(t, __fdiv_rn(v, static_cast<float>(kStreams)));
        injection[static_cast<std::size_t>(row) * kStreams + lane % kStreams] = __fadd_rn(sig, sig);
        return;
    }
    const unsigned b = lane;
    const unsigned r = 8U * ((b >> 4U) & 1U) + 4U * ((b >> 3U) & 1U) + 2U * ((b >> 2U) & 1U) + ((b >> 1U) & 1U);
    const unsigned out_base = first + 4U * (b & 1U);
    if (row0 + r >= rows) return;
#pragma unroll
    for (unsigned i = 0; i < 4U; ++i) {
        const unsigned o = out_base + i;
        if (o >= total_outputs) continue;
        const float scaled = __fdiv_rn(total[i], static_cast<float>(kStreams));
        const float sig = amd_sigmoid(t, scaled);
        if (is_inject) injection[static_cast<std::size_t>(row0 + r) * kStreams + o] = __fadd_rn(sig, sig);
        else low_rows[static_cast<std::size_t>(row0 + r) * kNormalizedPitch + kWide + o] = __fmul_rn(scaled, sig);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// [O] wide2_hyper_output_kernel<u16, 32, true> (hip_hyper_mix_launcher.hip:3193-3268). Thread = one output feature f,
// 32 rows x 4 streams gate chains g = fma(low[k], c_s(k), g), k = 0..319 ascending from 0; then
// mixed = fma(n3, sig3, fma(n2, sig2, fma(n1, sig1, fma(n0, sig0, 0)))) and bf16(mixed * 0.25).
// The 32 rows' low values sit in shared memory (HIP reads a transposed copy low_t through scalar loads; the values
// are the same FP32 lows, so this kernel has no 8192-row pitch limit: above 8192 rows HIP switches to
// wide_lane_chain_hyper_output_kernel<u16,32> (:3075-3180), whose ISA (hip_hyper_mix_launcher.s:355815) also
// contracts `gate += low * c` to v_fmac_f32 and the mix to v_fma(.., 0)/v_fmac: the same DAG, so no change).
constexpr unsigned kOutRows = hcs::kOutRows, kOutThreads = hcs::kOutThreads;
// Staging pitch 36 (16-B aligned float4 reads, 4-way staging writes) and the rolled fused epilogue (halves of 16 rows in thread-private
// float4 slots of the idle lows buffer, 2 rows per iteration, one copy of the sigmoid code instead of 128 inline copies = 1.24 MB of
// SASS that every CTA re-fetched): see include/strix/cuda/qwen_hc_exact_shape.hpp. Layout and loop shape only: same values.
constexpr unsigned kOutLowPitch = hcs::kOutLowPitch, kOutHalfRows = hcs::kOutHalfRows, kOutMixRows = hcs::kOutMixRows;
// Batched epilogue step: the same 2 rows x 4 streams = 8 sigmoids per step (same inline code size as the per-element loop,
// whose 8 copies already fill the loop body), but 2 dependent gather round trips per step instead of 16.
constexpr unsigned kOutSigRows = kOutMixRows;

// Batched (lever qwen_hc_output_batched_sigmoid, default on): the fused epilogue takes kOutSigRows rows x 4 streams per step and
// computes their sigmoids with amd_sigmoid_batch (all table gathers issued before the first is consumed). Same values, same
// mix order; only the memory schedule differs. Off: the per-element amd_sigmoid loop (kOutMixRows rows per step).
template <bool Fused, bool Compact = false, bool Batched = false, bool RouterCopy = false>
__global__ __launch_bounds__(128) void hc_output_kernel(const float* __restrict__ normalized, std::uint32_t rows,
    const std::uint32_t* __restrict__ up_codes, const float* __restrict__ up_scales, std::uint16_t* __restrict__ output,
    float* __restrict__ gates, am::Tables t, const std::uint16_t* __restrict__ xin = nullptr, const float* __restrict__ xnorm = nullptr,
    float* __restrict__ router_input = nullptr) {
    static_assert(!RouterCopy || (Fused && !Compact && !Batched));
    __shared__ __align__(16) float lows[kRank][kOutLowPitch];
    const unsigned row0 = blockIdx.x * kOutRows, f = blockIdx.y * kOutThreads + threadIdx.x;
    {   // all staging loads in flight before the first store (the chains are not live yet, so the 80 registers are free)
        constexpr unsigned kPer = hcs::kOutStagePerThread;  // 80
        float staged[kPer];
#pragma unroll
        for (unsigned i = 0; i < kPer; ++i) {
            const unsigned idx = threadIdx.x + kOutThreads * i, r = idx / kRank, k = idx % kRank;
            staged[i] = row0 + r < rows ? normalized[static_cast<std::size_t>(row0 + r) * kNormalizedPitch + kWide + k] : 0.0F;
        }
#pragma unroll
        for (unsigned i = 0; i < kPer; ++i) {
            const unsigned idx = threadIdx.x + kOutThreads * i;
            lows[idx % kRank][idx / kRank] = staged[i];
        }
    }
    __syncthreads();
    float g[kStreams][kOutRows];
#pragma unroll
    for (unsigned s = 0; s < kStreams; ++s)
#pragma unroll
        for (unsigned r = 0; r < kOutRows; ++r) g[s][r] = 0.0F;
    float scale_next[kStreams];
    std::uint32_t word_next[kStreams];
    const auto load_q = [&](unsigned q) {
#pragma unroll
        for (unsigned s = 0; s < kStreams; ++s) {
            scale_next[s] = up_scales[(static_cast<std::size_t>(q / 8U) * kStreams + s) * kHidden + f];
            word_next[s] = up_codes[(static_cast<std::size_t>(q) * kStreams + s) * kHidden + f];
        }
    };
    load_q(0U);
#pragma unroll 1
    for (unsigned q = 0; q < kRank / 4U; ++q) {
        float scale[kStreams];
        std::uint32_t word[kStreams];
#pragma unroll
        for (unsigned s = 0; s < kStreams; ++s) { scale[s] = scale_next[s]; word[s] = word_next[s]; }
        if (q + 1U < kRank / 4U) load_q(q + 1U);  // one k-quad ahead
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) {
            float c[kStreams];
#pragma unroll
            for (unsigned s = 0; s < kStreams; ++s)  // scale * (float(code ^ 0x80) - 128) == scale * float(int8), exact
                c[s] = __fmul_rn(scale[s], static_cast<float>(static_cast<signed char>((word[s] >> (8U * j)) & 255U)));
            const float4* low = reinterpret_cast<const float4*>(lows[4U * q + j]);
#pragma unroll
            for (unsigned r4 = 0; r4 < kOutRows / 4U; ++r4) {
                const float4 v = low[r4];
#pragma unroll
                for (unsigned s = 0; s < kStreams; ++s) {
                    g[s][4U * r4 + 0U] = __fmaf_rn(v.x, c[s], g[s][4U * r4 + 0U]);
                    g[s][4U * r4 + 1U] = __fmaf_rn(v.y, c[s], g[s][4U * r4 + 1U]);
                    g[s][4U * r4 + 2U] = __fmaf_rn(v.z, c[s], g[s][4U * r4 + 2U]);
                    g[s][4U * r4 + 3U] = __fmaf_rn(v.w, c[s], g[s][4U * r4 + 3U]);
                }
            }
        }
    }
    if constexpr (!Fused) {
#pragma unroll
        for (unsigned r = 0; r < kOutRows; ++r) {
            if (row0 + r >= rows) break;
#pragma unroll
            for (unsigned s = 0; s < kStreams; ++s) gates[(static_cast<std::size_t>(row0 + r) * kStreams + s) * kHidden + f] = g[s][r];
        }
        return;
    }
    // Per (row, f): mixed = fma(n3, sig3, fma(n2, sig2, fma(n1, sig1, fma(n0, sig0, 0)))), bf16(mixed * 0.25) -- unchanged; only the
    // place where g waits (thread-private shared slots) and the loop shape (rolled, kOutMixRows rows per iteration) differ.
    __syncthreads();  // every warp has finished reading lows; from here each thread touches only its own slots
    float4* slots = reinterpret_cast<float4*>(&lows[0][0]);
    float wn[kStreams];
    if constexpr (Compact) {
#pragma unroll
        for (unsigned s = 0; s < kStreams; ++s) wn[s] = xnorm[s * kHidden + f];
    }
#pragma unroll 1
    for (unsigned h = 0; h < 2U; ++h) {
        if (row0 + kOutHalfRows * h >= rows) break;
#pragma unroll
        for (unsigned r = 0; r < kOutHalfRows; ++r)
            slots[r * kOutThreads + threadIdx.x] = h == 0U ? make_float4(g[0][r], g[1][r], g[2][r], g[3][r])
                : make_float4(g[0][kOutHalfRows + r], g[1][kOutHalfRows + r], g[2][kOutHalfRows + r], g[3][kOutHalfRows + r]);
        if constexpr (Batched) {
#pragma unroll 1
            for (unsigned r0 = 0; r0 < kOutHalfRows; r0 += kOutSigRows) {
                float n[kOutSigRows][kStreams], gs[kOutSigRows * kStreams], sig[kOutSigRows * kStreams];
#pragma unroll
                for (unsigned i = 0; i < kOutSigRows; ++i) {
                    const unsigned row = row0 + kOutHalfRows * h + r0 + i;
#pragma unroll
                    for (unsigned s = 0; s < kStreams; ++s) {
                        if (row >= rows) n[i][s] = 0.0F;
                        else if constexpr (Compact)
                            n[i][s] = norm_value(xin[static_cast<std::size_t>(row) * kWide + s * kHidden + f],
                                                 normalized[static_cast<std::size_t>(row) * kNormalizedPitch + s], wn[s]);
                        else n[i][s] = normalized[static_cast<std::size_t>(row) * kNormalizedPitch + s * kHidden + f];
                    }
                    const float4 gv = slots[(r0 + i) * kOutThreads + threadIdx.x];
                    gs[i * kStreams + 0U] = gv.x; gs[i * kStreams + 1U] = gv.y; gs[i * kStreams + 2U] = gv.z; gs[i * kStreams + 3U] = gv.w;
                }
                amd_sigmoid_batch(t, gs, sig);
#pragma unroll
                for (unsigned i = 0; i < kOutSigRows; ++i) {
                    const unsigned row = row0 + kOutHalfRows * h + r0 + i;
                    float mixed = 0.0F;
#pragma unroll
                    for (unsigned s = 0; s < kStreams; ++s) mixed = __fmaf_rn(n[i][s], sig[i * kStreams + s], mixed);
                    if (row < rows) output[static_cast<std::size_t>(row) * kHidden + f] = float_to_bf16(__fmul_rn(mixed, 0.25F));
                }
            }
        } else {
#pragma unroll 1
            for (unsigned r0 = 0; r0 < kOutHalfRows; r0 += kOutMixRows) {
                float n[kOutMixRows][kStreams], sig[kOutMixRows][kStreams];
#pragma unroll
                for (unsigned i = 0; i < kOutMixRows; ++i) {
                    const unsigned row = row0 + kOutHalfRows * h + r0 + i;
                    const float4 gv = slots[(r0 + i) * kOutThreads + threadIdx.x];
                    const float gs[kStreams] = {gv.x, gv.y, gv.z, gv.w};
#pragma unroll
                    for (unsigned s = 0; s < kStreams; ++s) {
                        sig[i][s] = amd_sigmoid(t, gs[s]);
                        if (row >= rows) n[i][s] = 0.0F;
                        else if constexpr (Compact)   // bit-identical rebuild (norm_value); the inverse sits at normalized[row][s]
                            n[i][s] = norm_value(xin[static_cast<std::size_t>(row) * kWide + s * kHidden + f],
                                                 normalized[static_cast<std::size_t>(row) * kNormalizedPitch + s], wn[s]);
                        else n[i][s] = normalized[static_cast<std::size_t>(row) * kNormalizedPitch + s * kHidden + f];
                    }
                }
#pragma unroll
                for (unsigned i = 0; i < kOutMixRows; ++i) {
                    const unsigned row = row0 + kOutHalfRows * h + r0 + i;
                    float mixed = 0.0F;
#pragma unroll
                    for (unsigned s = 0; s < kStreams; ++s) mixed = __fmaf_rn(n[i][s], sig[i][s], mixed);
                    if (row < rows) {
                        const std::size_t i = static_cast<std::size_t>(row) * kHidden + f;
                        const float value = __fmul_rn(mixed, 0.25F);
                        output[i] = float_to_bf16(value);
                        if constexpr (RouterCopy) router_input[i] = value;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// FAST forms (Config::forms.hc_mma): the [P] and [O] GEMMs on FP16 tensor cores (core/mma_tile.cuh: perm8 K order, int8 codes
// exact in FP16, FP32 accumulation, per-32-K FP32 scale epilogue). Activations x = normalized values (|x| <= sqrt(2560) * |norm
// weight|) and low = s * sigmoid(s) are far inside the FP16 range, so FP16 (not BF16) is used for the 10-bit mantissa. The
// FP32 inject weights are rounded to FP16 (the Q8 weights are not rounded). Everything that is not the GEMM (the /4, sigmoid,
// mix, 0.25, bf16) is the exact kernels' FP32 code.
namespace cm = strix::cuda::core::mma;
namespace cp = strix::cuda::core::ptx;

// FP32 sigmoid for the FAST form: the exact kernels emulate the HIP expf/division bit for bit (amd_sigmoid, ~10x the
// instructions); this is 1 / (1 + expf(-x)) with CUDA's FP32 expf (~1-2 ulp) and a correctly rounded reciprocal.
__device__ __forceinline__ float fast_sigmoid(float x) { return __frcp_rn(__fadd_rn(1.0F, expf(-x))); }

constexpr unsigned kMmaPitch = 64U + cm::kPadHalves;   // A smem row pitch (halves), chunk = 64 K = 2 scale blocks
constexpr unsigned kMmaCodePitch = 80U;                // bytes per weight row in smem (64 B + 16 pad)
constexpr unsigned kMmaOutRows = 64U;                  // rows per CTA of the output kernel (4 m16 tiles)

// MT m16 tiles (16 * MT rows) x (NW * 40) low outputs per CTA; NW warps of 5 n8 tiles each. gridDim.y = 8 / NW splits of the
// 320 outputs (x is read once per split). Warps also own the inject n tile (4 outputs) of the m tiles w, w + NW, ... (split 0).
// n8 tiles per warp: 8 warps x kMmaNPW x 8 = kRank low outputs per split set (5 for rank 320, 4 for rank 256).
constexpr unsigned kMmaNPW = kRank / 64U;
static_assert(STRIX_QWEN_EXP_SHAPE != 0 || kMmaNPW == 5U, "Flash Next: 5 n8 tiles per warp");
static_assert(kMmaNPW * 64U == kRank, "mma projection: 8 warps x n8 tiles cover the low outputs");

template <unsigned MT, unsigned NW>
struct ProjCfg {
    static constexpr unsigned kRowsCta = 16U * MT, kThreads = NW * 32U, kOutCta = NW * 8U * kMmaNPW;  // NW * 40 for Flash Next
    static_assert(STRIX_QWEN_EXP_SHAPE != 0 || kOutCta == NW * 40U, "Flash Next: NW * 40 outputs per CTA");
    static constexpr unsigned kSmem = 2U * kRowsCta * kMmaPitch * 2U + 2U * kOutCta * kMmaCodePitch + 2U * kOutCta * 8U;
};

template <unsigned MT, unsigned NW, bool Compact = false>
__global__ __launch_bounds__(NW * 32U, 1) void hc_projection_mma_kernel(const float* x_rows, std::uint32_t rows,
    const std::int8_t* __restrict__ down_codes, const float* __restrict__ down_scales, const float* __restrict__ inject,
    float* low_rows, float* __restrict__ injection, am::Tables t_, const std::uint16_t* __restrict__ xin,
    const float* __restrict__ xnorm, float inj_scale, float inj_unscale) {
    using Cfg = ProjCfg<MT, NW>;
    constexpr unsigned kT = Cfg::kThreads, kBM = Cfg::kRowsCta, kNR = Cfg::kOutCta;
    constexpr unsigned kXI = (kBM * 16U + kT - 1U) / kT, kSI = (kNR + kT - 1U) / kT, kIK = (MT + NW - 1U) / NW;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* a_s = reinterpret_cast<__half*>(smem_raw);                                        // [2][BM][72]
    unsigned char* c_s = smem_raw + 2U * kBM * kMmaPitch * 2U;                                // [2][NR][80]
    float2* s_s = reinterpret_cast<float2*>(c_s + 2U * kNR * kMmaCodePitch);                  // [2][NR]
    const unsigned tid = threadIdx.x, warp = tid >> 5U, lane = tid & 31U, g = lane >> 2U, t = lane & 3U;
    const unsigned row0 = blockIdx.x * kBM, nbase = blockIdx.y * kNR;
    constexpr unsigned kChunks = kWide / 64U;

    float4 xr[kXI];
    float2 sr[kSI];
    const auto load_x = [&](unsigned c) {
#pragma unroll
        for (unsigned i = 0; i < kXI; ++i) {
            const unsigned e = tid + kT * i, r = e >> 4U, m4 = e & 15U;
            xr[i] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
            if (e < kBM * 16U && row0 + r < rows) {
                xr[i] = load_x4<Compact>(x_rows, xin, xnorm, row0 + r, c * 64U + m4 * 4U);   // 64-chunks stay in one stream
            }
        }
#pragma unroll
        for (unsigned i = 0; i < kSI; ++i) {
            const unsigned o = tid + kT * i;
            if (o < kNR) sr[i] = *reinterpret_cast<const float2*>(down_scales + static_cast<std::size_t>(nbase + o) * (kWide / 32U) + c * 2U);
        }
    };
    const auto store_x = [&](unsigned stage) {
#pragma unroll
        for (unsigned i = 0; i < kXI; ++i) {
            const unsigned e = tid + kT * i, r = e >> 4U, m4 = e & 15U;
            if (e < kBM * 16U) cm::stage_k4(a_s + (stage * kBM + r) * kMmaPitch + (m4 >> 3U) * 32U, m4 & 7U, xr[i]);
        }
#pragma unroll
        for (unsigned i = 0; i < kSI; ++i) {
            const unsigned o = tid + kT * i;
            if (o < kNR) s_s[stage * kNR + o] = sr[i];
        }
    };
    const auto issue_codes = [&](unsigned c, unsigned stage) {
#pragma unroll
        for (unsigned e = tid; e < kNR * 4U; e += kT) {
            const unsigned n = e >> 2U, q = e & 3U;
            cp::cp_async16(c_s + stage * kNR * kMmaCodePitch + n * kMmaCodePitch + q * 16U,
                down_codes + static_cast<std::size_t>(nbase + n) * kWide + c * 64U + q * 16U);
        }
        cp::cp_async_commit();
    };

    float acc[kMmaNPW][MT][4];  // [n tile][m tile][frag]
    float ai[kIK][4];
#pragma unroll
    for (unsigned m = 0; m < MT; ++m)
#pragma unroll
        for (unsigned n = 0; n < kMmaNPW; ++n)
#pragma unroll
            for (unsigned i = 0; i < 4U; ++i) acc[n][m][i] = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < kIK; ++k)
#pragma unroll
        for (unsigned i = 0; i < 4U; ++i) ai[k][i] = 0.0F;
    const bool inj_on = inject != nullptr && blockIdx.y == 0;
    float iw[2][8];  // inject weights (FP32) of the next chunk's 2 blocks: row g (< 4), k 8t .. 8t+7 of each block
    const auto load_inj = [&](unsigned c) {
#pragma unroll
        for (unsigned b = 0; b < 2U; ++b) {
            float4 v0 = make_float4(0.0F, 0.0F, 0.0F, 0.0F), v1 = v0;
            if (g < kStreams) {
                const float* p = inject + static_cast<std::size_t>(g) * kWide + c * 64U + b * 32U + 8U * t;
                v0 = *reinterpret_cast<const float4*>(p); v1 = *reinterpret_cast<const float4*>(p + 4);
            }
            // v2 operand shift: w * 2^e is exact in FP32 (power of two), so the FP16 rounding below is the only rounding
            // and no non-zero weight reaches FP16 zero (qwen_hc_fp16_range.hpp); inj_scale = 1 is v1 bit for bit.
            iw[b][0] = __fmul_rn(v0.x, inj_scale); iw[b][1] = __fmul_rn(v0.y, inj_scale);
            iw[b][2] = __fmul_rn(v0.z, inj_scale); iw[b][3] = __fmul_rn(v0.w, inj_scale);
            iw[b][4] = __fmul_rn(v1.x, inj_scale); iw[b][5] = __fmul_rn(v1.y, inj_scale);
            iw[b][6] = __fmul_rn(v1.z, inj_scale); iw[b][7] = __fmul_rn(v1.w, inj_scale);
        }
    };

    load_x(0U);
    issue_codes(0U, 0U);
    if (inj_on && warp < MT) load_inj(0U);
    store_x(0U);
    cp::cp_async_wait<0>();
    __syncthreads();
    for (unsigned c = 0; c < kChunks; ++c) {
        const unsigned stage = c & 1U;
        if (c + 1U < kChunks) {
            issue_codes(c + 1U, stage ^ 1U);
            load_x(c + 1U);
        }
#pragma unroll
        for (unsigned b = 0; b < 2U; ++b) {
            unsigned a[MT][2][4];
#pragma unroll
            for (unsigned m = 0; m < MT; ++m)
#pragma unroll
                for (unsigned j = 0; j < 2U; ++j)
                    cm::ldsm_a(a[m][j], a_s + (stage * kBM + m * 16U) * kMmaPitch + b * 32U + j * 16U, kMmaPitch, lane);
#pragma unroll
            for (unsigned n = 0; n < kMmaNPW; ++n) {
                const unsigned nt = warp * kMmaNPW + n;
                unsigned w[2];
                const uint2 raw = *reinterpret_cast<const uint2*>(c_s + stage * kNR * kMmaCodePitch +
                    (nt * 8U + g) * kMmaCodePitch + b * 32U + 8U * t);
                w[0] = raw.x; w[1] = raw.y;
                const float2 q0 = s_s[stage * kNR + nt * 8U + 2U * t], q1 = s_s[stage * kNR + nt * 8U + 2U * t + 1U];
                const float s0 = b ? q0.y : q0.x, s1 = b ? q1.y : q1.x;
                cm::warp_gemm_k32<MT, cm::Int8Codes>(acc[n], a, w, s0, s1);
            }
        }
        if (inj_on) {
            float cur[2][8];
#pragma unroll
            for (unsigned b = 0; b < 2U; ++b)
#pragma unroll
                for (unsigned i = 0; i < 8U; ++i) cur[b][i] = iw[b][i];
            if (warp < MT && c + 1U < kChunks) load_inj(c + 1U);
#pragma unroll
            for (unsigned k = 0; k < kIK; ++k) {
                const unsigned m = warp + k * NW;
                if (m < MT) {
#pragma unroll
                    for (unsigned b = 0; b < 2U; ++b)
#pragma unroll
                        for (unsigned j = 0; j < 2U; ++j) {
                            unsigned a[4];
                            cm::ldsm_a(a, a_s + (stage * kBM + m * 16U) * kMmaPitch + b * 32U + j * 16U, kMmaPitch, lane);
                            __half2 h0 = __floats2half2_rn(cur[b][4 * j], cur[b][4 * j + 1]);
                            __half2 h1 = __floats2half2_rn(cur[b][4 * j + 2], cur[b][4 * j + 3]);
                            cp::mma_f16(ai[k], a[0], a[1], a[2], a[3], *reinterpret_cast<unsigned*>(&h0), *reinterpret_cast<unsigned*>(&h1));
                        }
                }
            }
        }
        if (c + 1U < kChunks) {
            store_x(stage ^ 1U);
            cp::cp_async_wait<0>();
        }
        __syncthreads();
    }
    // Epilogue (exact kernels' FP32 code): scaled = total / 4, sigmoid. The inject total is also unshifted: inj_unscale =
    // 2^-(e+2), a power of two, so v * inj_unscale is v / 2^e / 4 correctly rounded (== __fdiv_rn(v, 4) when e = 0).
    const auto finish = [&](float v0, float v1, unsigned row, unsigned o, bool inj) {
        if (row >= rows) return;
        const float s0 = inj ? __fmul_rn(v0, inj_unscale) : __fdiv_rn(v0, static_cast<float>(kStreams));
        const float s1 = inj ? __fmul_rn(v1, inj_unscale) : __fdiv_rn(v1, static_cast<float>(kStreams));
        const float g0 = fast_sigmoid(s0), g1 = fast_sigmoid(s1);
        if (inj) {
            if (o < kStreams) {
                injection[static_cast<std::size_t>(row) * kStreams + o] = __fadd_rn(g0, g0);
                injection[static_cast<std::size_t>(row) * kStreams + o + 1U] = __fadd_rn(g1, g1);
            }
        } else {
            *reinterpret_cast<float2*>(low_rows + static_cast<std::size_t>(row) * kNormalizedPitch + kWide + o) =
                make_float2(__fmul_rn(s0, g0), __fmul_rn(s1, g1));
        }
    };
#pragma unroll
    for (unsigned m = 0; m < MT; ++m)
#pragma unroll
        for (unsigned n = 0; n < kMmaNPW; ++n) {
            const unsigned o = nbase + (warp * kMmaNPW + n) * 8U + 2U * t;
            finish(acc[n][m][0], acc[n][m][1], row0 + m * 16U + g, o, false);
            finish(acc[n][m][2], acc[n][m][3], row0 + m * 16U + g + 8U, o, false);
        }
    if (inj_on) {
#pragma unroll
        for (unsigned k = 0; k < kIK; ++k) {
            const unsigned m = warp + k * NW;
            if (m < MT) {
                finish(ai[k][0], ai[k][1], row0 + m * 16U + g, 2U * t, true);
                finish(ai[k][2], ai[k][3], row0 + m * 16U + g + 8U, 2U * t, true);
            }
        }
    }
}

template <unsigned MT, unsigned NW, bool Compact>
void launch_projection_mma_c(const HcMixArgs& a, const am::Tables& tables, cudaStream_t stream) {
    using Cfg = ProjCfg<MT, NW>;
    static const bool attr = [] {
        check(cudaFuncSetAttribute(hc_projection_mma_kernel<MT, NW, Compact>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(Cfg::kSmem)), "mma projection attr");
        return true;
    }();
    (void)attr;
    hc_projection_mma_kernel<MT, NW, Compact><<<dim3((a.rows + Cfg::kRowsCta - 1U) / Cfg::kRowsCta, 8U / NW), Cfg::kThreads, Cfg::kSmem, stream>>>(
        a.normalized, a.rows, a.packed.down_codes, a.packed.down_scales, a.inject, a.normalized, a.injection, tables, a.input, a.norm,
        std::ldexp(1.0F, a.inject_exp), std::ldexp(1.0F, -(a.inject_exp + 2)));
}
template <unsigned MT, unsigned NW>
void launch_projection_mma(const HcMixArgs& a, const am::Tables& tables, cudaStream_t stream, bool compact) {
    if (compact) launch_projection_mma_c<MT, NW, true>(a, tables, stream);
    else launch_projection_mma_c<MT, NW, false>(a, tables, stream);
}
static_assert(STRIX_QWEN_EXP_SHAPE != 0 || (kMmaNPW * 8U == 40U && hcs::kTileW == 640U), "Flash Next: autotune cost terms 40 / 640");
// Tile shape per row count: fill the 188 SMs (one wave, no tail) while keeping the weight re-reads (per row tile) low.
void projection_mma(const HcMixArgs& a, const am::Tables& tables, cudaStream_t stream, bool compact) {
    struct Opt { unsigned mt, nw; };
    static const Opt opts[] = {{4U, 8U}, {3U, 8U}, {2U, 8U}, {4U, 4U}, {2U, 4U}, {1U, 4U}};
    unsigned best = 0; double best_cost = 1e30;
    for (unsigned i = 0; i < 6U; ++i) {
        const double tiles = std::ceil(a.rows / (16.0 * opts[i].mt)) * (8U / opts[i].nw);
        const double res = opts[i].nw == 8U ? 1.0 : 2.0;  // resident CTAs per SM (smem)
        const double waves = std::ceil(tiles / (188.0 * res));
        // time ~ waves x CTA work; CTA work ~ (rows per CTA) x (outputs per CTA) / throughput (+ weight stream per row tile)
        // outputs per CTA = nw warps x kMmaNPW n8 tiles x 8; weight stream per row tile ~ one kTileW feature tile.
        const double outs = opts[i].nw * 8.0 * kMmaNPW;
        const double work = (16.0 * opts[i].mt) * outs + static_cast<double>(hcs::kTileW) * outs / 8.0 / opts[i].mt;
        const double cost = waves * work / res;
        if (cost < best_cost) { best_cost = cost; best = i; }
    }
    switch (best) {
    case 0: launch_projection_mma<4U, 8U>(a, tables, stream, compact); break;
    case 1: launch_projection_mma<3U, 8U>(a, tables, stream, compact); break;
    case 2: launch_projection_mma<2U, 8U>(a, tables, stream, compact); break;
    case 3: launch_projection_mma<4U, 4U>(a, tables, stream, compact); break;
    case 4: launch_projection_mma<2U, 4U>(a, tables, stream, compact); break;
    default: launch_projection_mma<1U, 4U>(a, tables, stream, compact); break;
    }
}

// [O] up-projection + mix. CTA = 4 warps x (8 features x 4 streams) per pass, kMmaOutPasses passes over features; A = the
// CTA's 64 rows of low (K = 320) staged once as FP16.
constexpr unsigned kMmaOutPasses = kHidden / 512U, kMmaOutPitch = kRank + cm::kPadHalves;
static_assert(STRIX_QWEN_EXP_SHAPE != 0 || kMmaOutPasses == 5U, "Flash Next: 5 output passes");
static_assert(kHidden % (32U * kMmaOutPasses) == 0U && kHidden % 512U == 0U, "output grid covers the features exactly");
constexpr unsigned kMmaOutSmem = kMmaOutRows * kMmaOutPitch * 2U;

template <bool Compact = false>
__global__ __launch_bounds__(128) void hc_output_mma_kernel(const float* __restrict__ normalized, std::uint32_t rows,
    const std::uint32_t* __restrict__ up_codes, const float* __restrict__ up_scales, std::uint16_t* __restrict__ output,
    float* __restrict__ gates, am::Tables t_,
    const std::uint16_t* __restrict__ xin, const float* __restrict__ xnorm) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* a_s = reinterpret_cast<__half*>(smem_raw);  // [64][328]
    const unsigned tid = threadIdx.x, warp = tid >> 5U, lane = tid & 31U, g = lane >> 2U, t = lane & 3U;
    const unsigned row0 = blockIdx.x * kMmaOutRows;
    for (unsigned e0 = 0; e0 < kMmaOutRows * (kRank / 4U); e0 += 128U * 8U) {  // 8 loads in flight, then the stores
        float4 v[8];
#pragma unroll
        for (unsigned i = 0; i < 8U; ++i) {
            const unsigned e = e0 + tid + 128U * i, r = e / (kRank / 4U), m4 = e % (kRank / 4U);
            v[i] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
            if (row0 + r < rows) v[i] = *reinterpret_cast<const float4*>(normalized + static_cast<std::size_t>(row0 + r) * kNormalizedPitch + kWide + m4 * 4U);
        }
#pragma unroll
        for (unsigned i = 0; i < 8U; ++i) {
            const unsigned e = e0 + tid + 128U * i, r = e / (kRank / 4U), m4 = e % (kRank / 4U);
            cm::stage_k4(a_s + r * kMmaOutPitch + (m4 >> 3U) * 32U, m4 & 7U, v[i]);
        }
    }
    __syncthreads();
    for (unsigned pass = 0; pass < kMmaOutPasses; ++pass) {
        const unsigned f0 = (blockIdx.y * kMmaOutPasses + pass) * 32U + warp * 8U;
        float acc[kStreams][4][4];  // [stream][m tile][frag]
#pragma unroll
        for (unsigned s = 0; s < kStreams; ++s)
#pragma unroll
            for (unsigned m = 0; m < 4U; ++m)
#pragma unroll
                for (unsigned i = 0; i < 4U; ++i) acc[s][m][i] = 0.0F;
        unsigned wn[kStreams][2];
        float2 sn[kStreams];
        const auto load_b = [&](unsigned blk) {
#pragma unroll
            for (unsigned s = 0; s < kStreams; ++s) {
                wn[s][0] = up_codes[(static_cast<std::size_t>(8U * blk + 2U * t) * kStreams + s) * kHidden + f0 + g];
                wn[s][1] = up_codes[(static_cast<std::size_t>(8U * blk + 2U * t + 1U) * kStreams + s) * kHidden + f0 + g];
                sn[s] = *reinterpret_cast<const float2*>(up_scales + (static_cast<std::size_t>(blk) * kStreams + s) * kHidden + f0 + 2U * t);
            }
        };
        load_b(0U);
#pragma unroll
        for (unsigned blk = 0; blk < kRank / 32U; ++blk) {
            unsigned w[kStreams][2];
            float2 sc[kStreams];
#pragma unroll
            for (unsigned s = 0; s < kStreams; ++s) { w[s][0] = wn[s][0]; w[s][1] = wn[s][1]; sc[s] = sn[s]; }
            if (blk + 1U < kRank / 32U) load_b(blk + 1U);
            unsigned a[4][2][4];
#pragma unroll
            for (unsigned m = 0; m < 4U; ++m)
#pragma unroll
                for (unsigned j = 0; j < 2U; ++j)
                    cm::ldsm_a(a[m][j], a_s + (m * 16U) * kMmaOutPitch + blk * 32U + j * 16U, kMmaOutPitch, lane);
#pragma unroll
            for (unsigned s = 0; s < kStreams; ++s) cm::warp_gemm_k32<4U, cm::Int8Codes>(acc[s], a, w[s], sc[s].x, sc[s].y);
        }
        const unsigned f = f0 + 2U * t;
#pragma unroll
        for (unsigned m = 0; m < 4U; ++m)
#pragma unroll
            for (unsigned h = 0; h < 2U; ++h) {
                const unsigned row_raw = row0 + m * 16U + g + 8U * h, row = row_raw < rows ? row_raw : rows - 1U;  // clamp: loads stay in flight
                if (gates) {
                    if (row_raw >= rows) continue;
#pragma unroll
                    for (unsigned s = 0; s < kStreams; ++s)
                        *reinterpret_cast<float2*>(gates + (static_cast<std::size_t>(row) * kStreams + s) * kHidden + f) =
                            make_float2(acc[s][m][2U * h], acc[s][m][2U * h + 1U]);
                    continue;
                }
                float mixed0 = 0.0F, mixed1 = 0.0F;
#pragma unroll
                for (unsigned s = 0; s < kStreams; ++s) {
                    float2 n;
                    if constexpr (Compact) {   // bit-identical rebuild of the normalized pair (norm_value)
                        const std::uint32_t xv = *reinterpret_cast<const std::uint32_t*>(xin + static_cast<std::size_t>(row) * kWide + s * kHidden + f);
                        const float inv = normalized[static_cast<std::size_t>(row) * kNormalizedPitch + s];
                        const float2 w = *reinterpret_cast<const float2*>(xnorm + s * kHidden + f);
                        n = make_float2(norm_value(static_cast<std::uint16_t>(xv), inv, w.x), norm_value(static_cast<std::uint16_t>(xv >> 16U), inv, w.y));
                    } else {
                        n = *reinterpret_cast<const float2*>(normalized + static_cast<std::size_t>(row) * kNormalizedPitch + s * kHidden + f);
                    }
                    mixed0 = __fmaf_rn(n.x, fast_sigmoid(acc[s][m][2U * h]), mixed0);
                    mixed1 = __fmaf_rn(n.y, fast_sigmoid(acc[s][m][2U * h + 1U]), mixed1);
                }
                const std::uint32_t packed = static_cast<std::uint32_t>(float_to_bf16(__fmul_rn(mixed0, 0.25F))) |
                    (static_cast<std::uint32_t>(float_to_bf16(__fmul_rn(mixed1, 0.25F))) << 16U);
                if (row_raw < rows) *reinterpret_cast<std::uint32_t*>(output + static_cast<std::size_t>(row) * kHidden + f) = packed;
            }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Decode shapes (rows <= 8): the [P], [O] and router DAGs above, laid out for few rows.
// STRIX_QRTX_DECODE_KERNELS=0 keeps the tiled kernels (reference seam).
bool decode_rows_enabled() {
    static const bool on = strix::envcfg::flag("STRIX_QRTX_DECODE_KERNELS", true);
    return on;
}

// [P] for R rows: warp w = tile w (16 warps). Lane l keeps the leaf chain over s = 0..4, j = 0..3 of feature
// 640 w + 128 s + 4 l + j; the xor butterfly 16..1 gives tile(w) (every lane the same sum: IEEE addition is
// commutative); thread (o, r) then adds the tiles in order from 0. A block covers OG low outputs (or the 4 injection
// outputs, last block) of RG rows. OG = 1, RG = R (one output, all rows) was the only form; with STRIX_QRTX_HC_ROWS_SPLIT
// (default) OG/RG follow R so the FP32 rows (R x 40 KB) are read by 320/OG blocks instead of 320 (L2 traffic / OG)
// while the grid stays >= 160 blocks. Every (row, output) chain, butterfly and tile sum is unchanged: bit-identical.
template <unsigned R, unsigned OG, unsigned RG, bool Compact = false>
__global__ __launch_bounds__(512) void hc_projection_rows_kernel(const float* x_rows, const std::int8_t* __restrict__ down_codes,
    const float* __restrict__ down_scales, const float* __restrict__ inject, float* low_rows, float* __restrict__ injection,
    am::Tables t, const std::uint16_t* __restrict__ xin = nullptr, const float* __restrict__ xnorm = nullptr) {
    constexpr unsigned OT = OG > 4U ? OG : 4U;
    __shared__ float tiles[16][OT][RG];
    const unsigned warp = threadIdx.x / 32U, lane = threadIdx.x % 32U;
    const bool is_inject = blockIdx.x >= kRank / OG;
    const unsigned outputs = is_inject ? kStreams : OG, r0 = blockIdx.y * RG;
    float acc[OT][RG];
#pragma unroll
    for (unsigned o = 0; o < OT; ++o)
#pragma unroll
        for (unsigned r = 0; r < RG; ++r) acc[o][r] = 0.0F;
#pragma unroll
    for (unsigned sub = 0; sub < hcs::kSub; ++sub) {
        const unsigned f = hcs::kTileW * warp + 128U * sub + 4U * lane;
        float x[RG][4];
#pragma unroll
        for (unsigned r = 0; r < RG; ++r) {
            const float4 v = r0 + r < R ? load_x4<Compact>(x_rows, xin, xnorm, r0 + r, f)
                                        : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
            x[r][0] = v.x; x[r][1] = v.y; x[r][2] = v.z; x[r][3] = v.w;
        }
        if (is_inject) {
#pragma unroll
            for (unsigned o = 0; o < 4U; ++o) {
                const float4 w = *reinterpret_cast<const float4*>(inject + static_cast<std::size_t>(o) * kWide + f);
                const float c[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                for (unsigned j = 0; j < 4U; ++j)
#pragma unroll
                    for (unsigned r = 0; r < RG; ++r) acc[o][r] = __fmaf_rn(x[r][j], c[j], acc[o][r]);
            }
        } else {
#pragma unroll
            for (unsigned oo = 0; oo < OG; ++oo) {
                const unsigned o = blockIdx.x * OG + oo;
                const std::uint32_t word = *reinterpret_cast<const std::uint32_t*>(down_codes + static_cast<std::size_t>(o) * kWide + f);
                const float scale = down_scales[static_cast<std::size_t>(o) * (kWide / 32U) + f / 32U];
#pragma unroll
                for (unsigned j = 0; j < 4U; ++j) {
                    const float c = __fmul_rn(scale, static_cast<float>(static_cast<signed char>((word >> (8U * j)) & 255U)));
#pragma unroll
                    for (unsigned r = 0; r < RG; ++r) acc[oo][r] = __fmaf_rn(x[r][j], c, acc[oo][r]);
                }
            }
        }
    }
#pragma unroll
    for (unsigned o = 0; o < OT; ++o) {
        if (o >= outputs) break;
#pragma unroll
        for (unsigned r = 0; r < RG; ++r) {
            float v = acc[o][r];
#pragma unroll
            for (unsigned d = 16U; d > 0U; d >>= 1U) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffU, v, d));
            if (lane == 0U) tiles[warp][o][r] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x >= outputs * RG) return;
    const unsigned o = threadIdx.x / RG, r = r0 + threadIdx.x % RG;
    if (r >= R) return;
    float total = 0.0F;
#pragma unroll
    for (unsigned w = 0; w < 16U; ++w) total = __fadd_rn(total, tiles[w][o][r - r0]);
    const float scaled = __fdiv_rn(total, static_cast<float>(kStreams));
    const float sig = amd_sigmoid(t, scaled);
    if (is_inject) injection[static_cast<std::size_t>(r) * kStreams + o] = __fadd_rn(sig, sig);
    else low_rows[static_cast<std::size_t>(r) * kNormalizedPitch + kWide + blockIdx.x * OG + o] = __fmul_rn(scaled, sig);
}

// [O] for R rows: thread = (feature f, stream s), lane = 4 f' + s; the 4 streams of a feature are adjacent lanes, so
// the stream mix fma(n_s, sig_s, ..) s ascending from 0 is done by lane s = 0 after shuffles. A block covers RG rows
// (blockIdx.y). RG = R was the only form (80 blocks of 4 warps: 1.7 warps per SM); STRIX_QRTX_HC_ROWS_SPLIT (default)
// uses RG = 1..2 (320-640 blocks). Same chains: bit-identical.
template <unsigned R, unsigned RG>
__global__ __launch_bounds__(128) void hc_output_rows_kernel(const float* __restrict__ normalized,
    const std::uint32_t* __restrict__ up_codes, const float* __restrict__ up_scales, std::uint16_t* __restrict__ output,
    am::Tables t) {
    __shared__ float lows[kRank][RG];
    const unsigned r0 = blockIdx.y * RG;
    for (unsigned i = threadIdx.x; i < kRank * RG; i += blockDim.x)
        lows[i / RG][i % RG] =
            r0 + i % RG < R ? normalized[static_cast<std::size_t>(r0 + i % RG) * kNormalizedPitch + kWide + i / RG] : 0.0F;
    __syncthreads();
    const unsigned s = threadIdx.x % 4U, f = blockIdx.x * (blockDim.x / 4U) + threadIdx.x / 4U;
    float g[RG];
#pragma unroll
    for (unsigned r = 0; r < RG; ++r) g[r] = 0.0F;
#pragma unroll 4
    for (unsigned q = 0; q < kRank / 4U; ++q) {
        const float scale = up_scales[(static_cast<std::size_t>(q / 8U) * kStreams + s) * kHidden + f];
        const std::uint32_t word = up_codes[(static_cast<std::size_t>(q) * kStreams + s) * kHidden + f];
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) {
            const float c = __fmul_rn(scale, static_cast<float>(static_cast<signed char>((word >> (8U * j)) & 255U)));
#pragma unroll
            for (unsigned r = 0; r < RG; ++r) g[r] = __fmaf_rn(lows[4U * q + j][r], c, g[r]);
        }
    }
    const unsigned base = (threadIdx.x % 32U) & ~3U;
#pragma unroll
    for (unsigned rr = 0; rr < RG; ++rr) {
        if (r0 + rr >= R) break;
        const unsigned r = r0 + rr;
        const float term = amd_sigmoid(t, g[rr]);
        const float n = normalized[static_cast<std::size_t>(r) * kNormalizedPitch + s * kHidden + f];
        float sig[4], nv[4];
#pragma unroll
        for (unsigned k = 0; k < 4U; ++k) {
            sig[k] = __shfl_sync(0xffffffffU, term, base + k);
            nv[k] = __shfl_sync(0xffffffffU, n, base + k);
        }
        if (s == 0U) {
            float mixed = 0.0F;
#pragma unroll
            for (unsigned k = 0; k < 4U; ++k) mixed = __fmaf_rn(nv[k], sig[k], mixed);
            output[static_cast<std::size_t>(r) * kHidden + f] = float_to_bf16(__fmul_rn(mixed, 0.25F));
        }
    }
}

// Split epilogue: the same stream mix per (row, feature) from the stored gates.
template <bool Fast>
__global__ __launch_bounds__(256) void hc_mix_epilogue_kernel(const float* __restrict__ normalized, const float* __restrict__ gates,
    std::uint32_t rows, std::uint16_t* __restrict__ output, am::Tables t) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<std::size_t>(rows) * kHidden) return;
    const std::size_t row = i / kHidden, f = i % kHidden;
    const float* n = normalized + row * kNormalizedPitch + f;
    const float* g = gates + row * kStreams * kHidden + f;
    float mixed = 0.0F;
#pragma unroll
    for (unsigned s = 0; s < kStreams; ++s) {
        if constexpr (Fast) mixed = __fmaf_rn(n[s * kHidden], fast_sigmoid(g[s * kHidden]), mixed);
        else mixed = __fmaf_rn(n[s * kHidden], amd_sigmoid(t, g[s * kHidden]), mixed);
    }
    output[i] = float_to_bf16(__fmul_rn(mixed, 0.25F));
}
