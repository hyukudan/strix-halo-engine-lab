// Selected-key attention CUDA stages for the declared FP32 score, softmax and value order.

__global__ __launch_bounds__(256) void attention_score_kernel(const float* __restrict__ q_gate, std::uint32_t rows,
    std::uint64_t first_position, const std::uint32_t* __restrict__ all_selected, const std::uint16_t* __restrict__ kv,
    float* __restrict__ all_scores, std::uint32_t slots) {
    const unsigned lane = threadIdx.x & 31U;
    const auto wave = blockIdx.x * 8U + threadIdx.x / 32U;
    const auto groups = (slots + kSlots - 1U) / kSlots;
    constexpr unsigned head_groups = kHeads / kG;
    const auto r = wave / (head_groups * groups);
    if (r >= rows) return;
    const auto count = selected_count(first_position + r);
    const auto head0 = wave / groups % head_groups * kG, first = wave % groups * kSlots;
    if (first >= count) return;
    const auto kv_head = head0 / (kHeads / kKvHeads);
    float qv[kG][8];
#pragma unroll
    for (unsigned h = 0; h < kG; ++h) {
        const float* q = q_gate + static_cast<std::uint64_t>(r) * kQGateWidth + static_cast<std::uint64_t>(head0 + h) * kHeadDim * 2ULL;
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) qv[h][j] = q[lane + 32U * j];
    }
    const float scale = __fsqrt_rn(static_cast<float>(kHeadDim));
    const auto last = min(first + kSlots, count);
    const std::uint32_t* selected = all_selected + static_cast<std::uint64_t>(r) * kMaxSelected;
    const auto tokens = lane < last - first ? selected[first + lane] : 0U;
    float* const scores = all_scores + static_cast<std::uint64_t>(r) * kHeads * kMaxSelected;
    const std::uint16_t* kbase = kv + static_cast<std::uint64_t>(kv_head) * kHeadDim + lane;
    std::uint16_t raw[8];
    const auto load = [&](unsigned index) {
        const auto token = __shfl_sync(kFull, tokens, static_cast<int>(index));
        const auto* row = kbase + static_cast<std::uint64_t>(token) * (kKvWidth * 2ULL);
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) raw[j] = row[32U * j];
    };
    load(0U);
    constexpr unsigned P = 16;
    for (auto slot = first; slot < last; ++slot) {
        float kf[8];
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) kf[j] = bf16f(raw[j]);
        if (slot + 1U < last) load(slot + 1U - first);
        float partial[P];
#pragma unroll
        for (unsigned h = 0; h < P; ++h) {
            if (h >= kG) { partial[h] = 0.0F; continue; }
            float p[8];
#pragma unroll
            for (unsigned j = 0; j < 8U; ++j) p[j] = __fmul_rn(qv[h][j], kf[j]);
#pragma unroll
            for (unsigned j = 0; j < 4U; ++j) p[j] = __fadd_rn(p[j], p[j + 4U]);
            p[0] = __fadd_rn(p[0], p[2]); p[1] = __fadd_rn(p[1], p[3]);
            partial[h] = __fadd_rn(p[0], p[1]);
        }
        scatter<P>(partial, lane);
        const auto h = scatter_head<P>(lane);
        if (h < kG && (lane & 1U) == 0U)
            scores[static_cast<std::uint64_t>(head0 + h) * kMaxSelected + slot] = __fdiv_rn(partial[0], scale);
    }
}

// Same scores, half-warp form (default): the HIP kernel's shuffles bound it on sm_120 (60 SHFL per slot for 12 heads).
// A half-warp of 16 lanes serves one slot, lane l holding features l + 16j (j = 0..15) of 6 heads; the in-lane pairs
// (j, j+8), (j, j+4), (j, j+2), (0, 1) are strides 128, 64, 32, 16 and the xor reduce-scatter over lanes 8, 4, 2, 1
// (scatter over 16 lanes, 8 values) the strides 8..1: the identical 256-feature tree (strides 128..1), now with 15 SHFL
// per (2 slots x 6 heads). Block = 4 warps = (2 head halves) x (2 slot pairs) of one (row, KV head, 32-slot run); both
// head halves read the same K rows (L1).
constexpr unsigned kHalfHeads = 6, kRun = 32;
template <unsigned P, unsigned Step = 1U> __device__ __forceinline__ void scatter16(float (&v)[P], unsigned lane) {
    // steps D = 8, 4, 2, 1 of scatter (Step 1..4); P <= 8 values over the 16 lanes of a half-warp
    if constexpr (Step < 5U) {
        constexpr unsigned D = 16U >> Step, Count = (P >> (Step - 1U)) > 0U ? (P >> (Step - 1U)) : 1U;
        if constexpr (Count > 1U) {
            constexpr unsigned H = Count / 2U;
            const bool upper = (lane & D) != 0U;
#pragma unroll
            for (unsigned j = 0; j < H; ++j) {
                const float low = __shfl_xor_sync(kFull, v[j], D), high = __shfl_xor_sync(kFull, v[j + H], D);
                v[j] = upper ? __fadd_rn(v[j + H], high) : __fadd_rn(v[j], low);
            }
        } else {
            v[0] = __fadd_rn(v[0], __shfl_xor_sync(kFull, v[0], D));
        }
        scatter16<P, Step + 1U>(v, lane);
    }
}
// One slot of the half-warp form, shared by score_half and the fused kernel: the 6 heads' products and the 256-feature
// tree (strides 128..16 in-lane, 8..1 by scatter16). Every lane of the warp must call it (shuffles). Lane l returns the
// sum of head score6_head(l) of its half-warp's slot (meaningful on even l).
__device__ __forceinline__ float score6_slot(const float (&qv)[kHalfHeads][16], const float (&kf)[16], unsigned lane) {
    float partial[8];
#pragma unroll
    for (unsigned h = 0; h < 8U; ++h) {
        if (h >= kHalfHeads) { partial[h] = 0.0F; continue; }
        float p[16];
#pragma unroll
        for (unsigned j = 0; j < 16U; ++j) p[j] = __fmul_rn(qv[h][j], kf[j]);
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) p[j] = __fadd_rn(p[j], p[j + 8U]);
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) p[j] = __fadd_rn(p[j], p[j + 4U]);
        p[0] = __fadd_rn(p[0], p[2]); p[1] = __fadd_rn(p[1], p[3]);
        partial[h] = __fadd_rn(p[0], p[1]);
    }
    scatter16<8>(partial, lane);
    return partial[0];
}
__device__ __forceinline__ unsigned score6_head(unsigned l) {
    return ((l & 8U) ? 4U : 0U) + ((l & 4U) ? 2U : 0U) + ((l & 2U) ? 1U : 0U);
}
__device__ __forceinline__ void attention_score_half_kernel_body(const float* __restrict__ q_gate, std::uint64_t first_position,
    const std::uint32_t* __restrict__ all_selected, const std::uint16_t* __restrict__ kv, float* __restrict__ all_scores) {
    const unsigned lane = threadIdx.x & 31U, warp = threadIdx.x >> 5U, l = lane & 15U, half = lane >> 4U;
    const auto run = blockIdx.x, kvh = blockIdx.y, r = blockIdx.z;
    const auto count = selected_count(first_position + r);
    const auto first = run * kRun;
    if (first >= count) return;
    const unsigned hh = warp & 1U, sp = warp >> 1U;
    const auto head0 = kvh * kG + hh * kHalfHeads;
    float qv[kHalfHeads][16];
#pragma unroll
    for (unsigned h = 0; h < kHalfHeads; ++h) {
        const float* qp = q_gate + static_cast<std::uint64_t>(r) * kQGateWidth + static_cast<std::uint64_t>(head0 + h) * kHeadDim * 2ULL + l;
#pragma unroll
        for (unsigned j = 0; j < 16U; ++j) qv[h][j] = qp[16U * j];
    }
    const float scale = __fsqrt_rn(static_cast<float>(kHeadDim));
    const std::uint32_t* selected = all_selected + static_cast<std::uint64_t>(r) * kMaxSelected;
    float* const scores = all_scores + static_cast<std::uint64_t>(r) * kHeads * kMaxSelected;
    const std::uint16_t* kbase = kv + static_cast<std::uint64_t>(kvh) * kHeadDim + l;
    // slot of iteration i for this half-warp: first + 4i + 2sp + half (i = 0..7)
    const auto slot_of = [&](unsigned i) { return first + 4U * i + 2U * sp + half; };
    std::uint16_t raw[16];
    const auto load = [&](unsigned i) {
        const auto slot = slot_of(i);
        const auto token = slot < count ? selected[slot] : 0U;
        const auto* row = kbase + static_cast<std::uint64_t>(token) * (kKvWidth * 2ULL);
#pragma unroll
        for (unsigned j = 0; j < 16U; ++j) raw[j] = row[16U * j];
    };
    load(0U);
#pragma unroll 1
    for (unsigned i = 0; i < kRun / 4U; ++i) {
        if (first + 4U * i >= count) break;  // uniform per block
        float kf[16];
#pragma unroll
        for (unsigned j = 0; j < 16U; ++j) kf[j] = bf16f(raw[j]);
        if (i + 1U < kRun / 4U) load(i + 1U);
        const float partial = score6_slot(qv, kf, lane);
        const unsigned h = score6_head(l);
        const auto slot = slot_of(i);
        if (h < kHalfHeads && (l & 1U) == 0U && slot < count)
            scores[static_cast<std::uint64_t>(head0 + h) * kMaxSelected + slot] = __fdiv_rn(partial, scale);
    }
}
__global__ __launch_bounds__(128) void attention_score_half_kernel(const float* __restrict__ q_gate, std::uint64_t first_position,
    const std::uint32_t* __restrict__ all_selected, const std::uint16_t* __restrict__ kv, float* __restrict__ all_scores) {
    attention_score_half_kernel_body(q_gate, first_position, all_selected, kv, all_scores);
}

// attention_softmax_rows_kernel<64> -> attention_softmax_body (H:1680-1786; S:408329-408725). Grid (24 heads, rows),
// 256 threads. max: fmaxf over slots l, l+256, ... then LDS fmaxf tree (order-free); local_sum += expf(s - max)
// ascending (S:408533-408553: v_sub, OCML expf, v_add); LDS tree 128..1 (S:408571-408655);
// weight = round_bf16(expf(s - max) / den) (S:408678-408712: correctly rounded division).
__device__ __forceinline__ void softmax_kernel_body(float* __restrict__ all_scores, std::uint64_t first_position, am::Tables tables) {
    __shared__ float scratch[256];
    const auto head = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;
    const auto count = selected_count(first_position + r);
    float* scores = all_scores + (static_cast<std::uint64_t>(r) * kHeads + head) * kMaxSelected;
    float local_max = (-kInf);
    for (std::uint32_t i = lane; i < count; i += 256U) local_max = fmaxf(local_max, scores[i]);
    scratch[lane] = local_max;
    __syncthreads();
    for (std::uint32_t stride = 128U; stride > 0; stride >>= 1U) {
        if (lane < stride) scratch[lane] = fmaxf(scratch[lane], scratch[lane + stride]);
        __syncthreads();
    }
    const float maximum = scratch[0];
    __syncthreads();
    float local_sum = 0.0F;
    // HIP recomputes expf(s - max) in the weight pass; the value is the same, so it is kept in place of the score.
    for (std::uint32_t i = lane; i < count; i += 256U) {
        const float e = am::amd_expf(tables, __fsub_rn(scores[i], maximum));
        scores[i] = e;
        local_sum = __fadd_rn(local_sum, e);
    }
    scratch[lane] = local_sum;
    __syncthreads();
    for (std::uint32_t stride = 128U; stride > 0; stride >>= 1U) {
        if (lane < stride) scratch[lane] = __fadd_rn(scratch[lane], scratch[lane + stride]);
        __syncthreads();
    }
    const float denominator = scratch[0];
    for (std::uint32_t i = lane; i < count; i += 256U)
        scores[i] = round_bf16(__fdiv_rn(scores[i], denominator));
}
__global__ __launch_bounds__(256) void softmax_kernel(float* __restrict__ all_scores, std::uint64_t first_position, am::Tables tables) {
    softmax_kernel_body(all_scores, first_position, tables);
}

// attention_output_rows_group_prefetch_kernel<64,12> (H:4102-4163; S:414951). Per (row, head, feature):
// sum = fma(w[slot], v[slot], sum) over all selected slots ascending from 0 (S: v_fmac/v_fma chain, `__builtin_fmaf`);
// attn = round_bf16(sum); gate = round_bf16(1 / (1 + expf(-g))) (S:415646-415678: OCML expf with the negation folded
// into the constants = expf(-g) exactly, v_add 1.0, correctly rounded division); out = round_bf16(attn * gate).
// CUDA: block per (row, KV head), 128 threads x 2 features x 12 heads (24 chains per thread); the weights of a chunk of
// slots are staged in shared memory as [slot][12] (3 x 16-byte broadcast loads per slot), tokens too.
constexpr unsigned kOutThreads = 128, kOutChunk = 256;
// The gated output value of one (head, feature) from its finished chain `sum` and the gate input g (shared epilogue).
__device__ __forceinline__ float qsa_gated(float sum, float g, const am::Tables& tables) {
    const float attn = round_bf16(sum);
    const float gate = round_bf16(__fdiv_rn(1.0F, __fadd_rn(1.0F, am::amd_expf(tables, -g))));
    return round_bf16(__fmul_rn(attn, gate));
}
__device__ __forceinline__ void attention_output_kernel_body(const float* __restrict__ q_gate,
    std::uint64_t first_position, const std::uint32_t* __restrict__ all_selected, const std::uint16_t* __restrict__ kv,
    const float* __restrict__ all_scores, float* __restrict__ output, am::Tables tables) {
    __shared__ __align__(16) float ws[kOutChunk * kG];
    __shared__ std::uint32_t tok[kOutChunk];
    const auto kvh = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
    const auto head0 = kvh * kG;
    const auto count = selected_count(first_position + r);
    const std::uint32_t* selected = all_selected + static_cast<std::uint64_t>(r) * kMaxSelected;
    const float* scores = all_scores + (static_cast<std::uint64_t>(r) * kHeads + head0) * kMaxSelected;
    const std::uint16_t* vbase = kv + kKvWidth + kvh * kHeadDim + 2U * t;
    float s0[kG], s1[kG];
#pragma unroll
    for (unsigned h = 0; h < kG; ++h) { s0[h] = 0.0F; s1[h] = 0.0F; }
    for (std::uint32_t c0 = 0; c0 < count; c0 += kOutChunk) {
        const auto n = min(kOutChunk, count - c0);
        __syncthreads();
        for (unsigned i = t; i < n * kG; i += kOutThreads) {
            const unsigned slot = i % n, h = i / n;
            ws[slot * kG + h] = scores[static_cast<std::uint64_t>(h) * kMaxSelected + c0 + slot];
        }
        for (unsigned i = t; i < n; i += kOutThreads) tok[i] = selected[c0 + i];
        __syncthreads();
        constexpr unsigned B = 8;
        unsigned i = 0;
        for (; i + B <= n; i += B) {
            std::uint32_t raw[B];
#pragma unroll
            for (unsigned b = 0; b < B; ++b)
                raw[b] = *reinterpret_cast<const std::uint32_t*>(vbase + static_cast<std::uint64_t>(tok[i + b]) * (kKvWidth * 2ULL));
#pragma unroll
            for (unsigned b = 0; b < B; ++b) {
                const float v0 = __uint_as_float(raw[b] << 16U), v1 = __uint_as_float(raw[b] & 0xffff0000U);
                const float4* wp = reinterpret_cast<const float4*>(ws + (i + b) * kG);
                const float4 a = wp[0], bq = wp[1], cq = wp[2];
                const float w[kG] = {a.x, a.y, a.z, a.w, bq.x, bq.y, bq.z, bq.w, cq.x, cq.y, cq.z, cq.w};
#pragma unroll
                for (unsigned h = 0; h < kG; ++h) { s0[h] = __fmaf_rn(w[h], v0, s0[h]); s1[h] = __fmaf_rn(w[h], v1, s1[h]); }
            }
        }
        for (; i < n; ++i) {
            const auto raw = *reinterpret_cast<const std::uint32_t*>(vbase + static_cast<std::uint64_t>(tok[i]) * (kKvWidth * 2ULL));
            const float v0 = __uint_as_float(raw << 16U), v1 = __uint_as_float(raw & 0xffff0000U);
#pragma unroll
            for (unsigned h = 0; h < kG; ++h) {
                const float w = ws[i * kG + h];
                s0[h] = __fmaf_rn(w, v0, s0[h]); s1[h] = __fmaf_rn(w, v1, s1[h]);
            }
        }
    }
    const float* qg = q_gate + static_cast<std::uint64_t>(r) * kQGateWidth;
    float* out = output + static_cast<std::uint64_t>(r) * kAttnWidth;
#pragma unroll
    for (unsigned h = 0; h < kG; ++h) {
        const auto head = head0 + h;
#pragma unroll
        for (unsigned e = 0; e < 2U; ++e) {
            const auto f = 2U * t + e;
            const float g = qg[static_cast<std::uint64_t>(head) * kHeadDim * 2ULL + kHeadDim + f];
            out[static_cast<std::uint64_t>(head) * kHeadDim + f] = qsa_gated(e ? s1[h] : s0[h], g, tables);
        }
    }
}
__global__ __launch_bounds__(kOutThreads) void attention_output_kernel(const float* __restrict__ q_gate,
    std::uint64_t first_position, const std::uint32_t* __restrict__ all_selected, const std::uint16_t* __restrict__ kv,
    const float* __restrict__ all_scores, float* __restrict__ output, am::Tables tables) {
    attention_output_kernel_body(q_gate, first_position, all_selected, kv, all_scores, output, tables);
}

// Decode shape (few rows): one block per (query head, row), so a row runs 24 blocks instead of 2. Each thread keeps the
// same two chains sum = fma(w[slot], v[slot], sum), slots ascending from 0, and the same epilogue.
// STRIX_QRTX_DECODE_KERNELS=0 keeps the per-KV-head kernel (reference seam).
bool decode_rows_enabled() {
    static const bool on = strix::envcfg::flag("STRIX_QRTX_DECODE_KERNELS", true);
    return on;
}
__device__ __forceinline__ void attention_output_head_kernel_body(const float* __restrict__ q_gate,
    std::uint64_t first_position, const std::uint32_t* __restrict__ all_selected, const std::uint16_t* __restrict__ kv,
    const float* __restrict__ all_scores, float* __restrict__ output, am::Tables tables) {
    __shared__ float ws[kOutChunk];
    __shared__ std::uint32_t tok[kOutChunk];
    const auto head = blockIdx.x, r = blockIdx.y, t = threadIdx.x, kvh = head / kG;
    const auto count = selected_count(first_position + r);
    const std::uint32_t* selected = all_selected + static_cast<std::uint64_t>(r) * kMaxSelected;
    const float* scores = all_scores + (static_cast<std::uint64_t>(r) * kHeads + head) * kMaxSelected;
    const std::uint16_t* vbase = kv + kKvWidth + kvh * kHeadDim + 2U * t;
    float s0 = 0.0F, s1 = 0.0F;
    for (std::uint32_t c0 = 0; c0 < count; c0 += kOutChunk) {
        const auto n = min(kOutChunk, count - c0);
        __syncthreads();
        for (unsigned i = t; i < n; i += kOutThreads) { ws[i] = scores[c0 + i]; tok[i] = selected[c0 + i]; }
        __syncthreads();
        constexpr unsigned B = 8;
        unsigned i = 0;
        for (; i + B <= n; i += B) {
            std::uint32_t raw[B];
#pragma unroll
            for (unsigned b = 0; b < B; ++b)
                raw[b] = *reinterpret_cast<const std::uint32_t*>(vbase + static_cast<std::uint64_t>(tok[i + b]) * (kKvWidth * 2ULL));
#pragma unroll
            for (unsigned b = 0; b < B; ++b) {
                const float w = ws[i + b];
                s0 = __fmaf_rn(w, __uint_as_float(raw[b] << 16U), s0);
                s1 = __fmaf_rn(w, __uint_as_float(raw[b] & 0xffff0000U), s1);
            }
        }
        for (; i < n; ++i) {
            const auto raw = *reinterpret_cast<const std::uint32_t*>(vbase + static_cast<std::uint64_t>(tok[i]) * (kKvWidth * 2ULL));
            s0 = __fmaf_rn(ws[i], __uint_as_float(raw << 16U), s0);
            s1 = __fmaf_rn(ws[i], __uint_as_float(raw & 0xffff0000U), s1);
        }
    }
    const float* qg = q_gate + static_cast<std::uint64_t>(r) * kQGateWidth;
    float* out = output + static_cast<std::uint64_t>(r) * kAttnWidth;
#pragma unroll
    for (unsigned e = 0; e < 2U; ++e) {
        const auto f = 2U * t + e;
        const float attn = round_bf16(e ? s1 : s0);
        const float g = qg[static_cast<std::uint64_t>(head) * kHeadDim * 2ULL + kHeadDim + f];
        const float gate = round_bf16(__fdiv_rn(1.0F, __fadd_rn(1.0F, am::amd_expf(tables, -g))));
        out[static_cast<std::uint64_t>(head) * kHeadDim + f] = round_bf16(__fmul_rn(attn, gate));
    }
}
__global__ __launch_bounds__(kOutThreads) void attention_output_head_kernel(const float* __restrict__ q_gate,
    std::uint64_t first_position, const std::uint32_t* __restrict__ all_selected, const std::uint16_t* __restrict__ kv,
    const float* __restrict__ all_scores, float* __restrict__ output, am::Tables tables) {
    attention_output_head_kernel_body(q_gate, first_position, all_selected, kv, all_scores, output, tables);
}

// STRIX_QRTX_QSA_HEAD (default 1): same per-thread chains (s0/s1 = fma(w[slot], v, s), slots ascending from 0) and epilogue as the
// body above, but the V rows (512 B per slot for this KV head) are streamed by cp.async into a ring of 7 stages x 8 slots
// (6 stages in flight, one __syncthreads per stage) and the scores/tokens of every slot are preloaded once, so the walk over the
// slots no longer pays one L2 round trip per 8 slots. Static smem 45 KB.
constexpr unsigned kPipeKeys = 8, kPipeStages = 7, kVRowBytes = kHeadDim * 2U;
__device__ __forceinline__ void qsa_cp16(void* dst, const void* src) {
    const auto d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void qsa_cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void qsa_cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void attention_output_head_pipe_body(const float* __restrict__ q_gate,
    std::uint64_t first_position, const std::uint32_t* __restrict__ all_selected, const std::uint16_t* __restrict__ kv,
    const float* __restrict__ all_scores, float* __restrict__ output, am::Tables tables) {
    __shared__ __align__(16) unsigned char ring[kPipeStages * kPipeKeys * kVRowBytes];
    __shared__ float ws[kMaxSelected];
    __shared__ std::uint32_t tok[kMaxSelected];
    const auto head = blockIdx.x, r = blockIdx.y, t = threadIdx.x, kvh = head / kG;
    const auto count = selected_count(first_position + r);
    const std::uint32_t* selected = all_selected + static_cast<std::uint64_t>(r) * kMaxSelected;
    const float* scores = all_scores + (static_cast<std::uint64_t>(r) * kHeads + head) * kMaxSelected;
    const std::uint16_t* vsrc = kv + kKvWidth + kvh * kHeadDim;
    for (unsigned i = t; i < count; i += kOutThreads) { ws[i] = scores[i]; tok[i] = selected[i]; }
    __syncthreads();
    const unsigned nst = (count + kPipeKeys - 1U) / kPipeKeys;
    auto issue = [&](unsigned st) {
        if (st < nst) {
            unsigned char* slot = ring + (st % kPipeStages) * kPipeKeys * kVRowBytes;
            for (unsigned j = t; j < kPipeKeys * 32U; j += kOutThreads) {
                const unsigned b = j >> 5U, key = st * kPipeKeys + b;
                if (key < count) qsa_cp16(slot + b * kVRowBytes + (j & 31U) * 16U, vsrc + static_cast<std::uint64_t>(tok[key]) * (kKvWidth * 2ULL) + (j & 31U) * 8U);
            }
        }
        qsa_cp_commit();
    };
#pragma unroll
    for (unsigned s = 0; s + 1U < kPipeStages; ++s) issue(s);
    float s0 = 0.0F, s1 = 0.0F;
    for (unsigned st = 0; st < nst; ++st) {
        qsa_cp_wait<static_cast<int>(kPipeStages) - 2>();
        __syncthreads();
        issue(st + kPipeStages - 1U);
        const unsigned char* slot = ring + (st % kPipeStages) * kPipeKeys * kVRowBytes + 4U * t;
        const unsigned n = min(kPipeKeys, count - st * kPipeKeys);
        if (n == kPipeKeys) {
#pragma unroll
            for (unsigned b = 0; b < kPipeKeys; ++b) {
                const auto raw = *reinterpret_cast<const std::uint32_t*>(slot + b * kVRowBytes);
                const float w = ws[st * kPipeKeys + b];
                s0 = __fmaf_rn(w, __uint_as_float(raw << 16U), s0);
                s1 = __fmaf_rn(w, __uint_as_float(raw & 0xffff0000U), s1);
            }
        } else {
            for (unsigned b = 0; b < n; ++b) {
                const auto raw = *reinterpret_cast<const std::uint32_t*>(slot + b * kVRowBytes);
                const float w = ws[st * kPipeKeys + b];
                s0 = __fmaf_rn(w, __uint_as_float(raw << 16U), s0);
                s1 = __fmaf_rn(w, __uint_as_float(raw & 0xffff0000U), s1);
            }
        }
    }
    const float* qg = q_gate + static_cast<std::uint64_t>(r) * kQGateWidth;
    float* out = output + static_cast<std::uint64_t>(r) * kAttnWidth;
#pragma unroll
    for (unsigned e = 0; e < 2U; ++e) {
        const auto f = 2U * t + e;
        const float attn = round_bf16(e ? s1 : s0);
        const float g = qg[static_cast<std::uint64_t>(head) * kHeadDim * 2ULL + kHeadDim + f];
        const float gate = round_bf16(__fdiv_rn(1.0F, __fadd_rn(1.0F, am::amd_expf(tables, -g))));
        out[static_cast<std::uint64_t>(head) * kHeadDim + f] = round_bf16(__fmul_rn(attn, gate));
    }
}
__global__ __launch_bounds__(kOutThreads) void attention_output_head_pipe_kernel(const float* __restrict__ q_gate,
    std::uint64_t first_position, const std::uint32_t* __restrict__ all_selected, const std::uint16_t* __restrict__ kv,
    const float* __restrict__ all_scores, float* __restrict__ output, am::Tables tables) {
    attention_output_head_pipe_body(q_gate, first_position, all_selected, kv, all_scores, output, tables);
}
bool head_pipe_enabled() {
    static const bool on = strix::envcfg::flag("STRIX_QRTX_QSA_HEAD", true);
    return on;
}
bool idx_wide_enabled() {
    static const bool on = strix::envcfg::flag("STRIX_QRTX_QSA_IDX", true);
    return on;
}
// ------------------------------------------------------------------------------------------------------------------
// Exact fused form (STRIX_QRTX_QSA_FUSED): score_half + softmax + output of one (KV head, row) in one block, with the same
// bits. The scores of a (row, KV head) are count x 12 FP32 <= 98,448 B and stay in dynamic shared memory ([slot][12]), so
// the three-launch form's [rows][24][2051] round trip through DRAM (a 1,024-row chunk is 201 MB > L2) and its q reload
// per 32-slot run disappear. 12 warps:
//  1. scores: warp w = (6-head half w & 1, slot pair w >> 1); half-warp slot = 12 i + 2 (w >> 1) + half; q stays in
//     registers for the whole row; per slot the arithmetic is score6_slot (shared with score_half), then / sqrt(256);
//  2. softmax: warp w owns head w: max by fmaxf (order-free); e = amd_expf(s - max) in place; the denominator in the
//     reference lane order (qsa_fused_order.hpp); weight = round_bf16(__fdiv_rn(e, den)) in place;
//  3. output: thread = (4-head group t / 128, features 2 (t % 128), +1): chains fmaf(w, v, s) over slots ascending from 0
//     (each (head, feature) chain equals attention_output_kernel's), V rows from a two-buffer register prefetch of 8
//     slots, then the shared gate epilogue.
constexpr unsigned kFusedWarps = 12, kFusedThreads = kFusedWarps * 32U, kFusedGroup = 4, kFusedStep = kFusedWarps, kFusedVB = 8;
static_assert(kG == kFusedWarps && kG == 2U * kHalfHeads, "fused softmax: warp w owns head w of the KV head");
static_assert(kFusedThreads == (kG / kFusedGroup) * (kHeadDim / 2U), "fused output: one (4-head group, feature pair) per thread");
constexpr std::size_t fused_smem_bytes(std::uint32_t slots) { return std::size_t{slots} * kG * sizeof(float); }
static_assert(fused_smem_bytes(kMaxSelected) <= 99U * 1024U, "qsa fused: one (row, KV head) of scores in shared memory");
__device__ __forceinline__ void attention_fused_body(const float* __restrict__ q_gate, std::uint64_t first_position,
    const std::uint32_t* __restrict__ all_selected, const std::uint16_t* __restrict__ kv, float* __restrict__ output,
    const am::Tables& tables) {
    extern __shared__ __align__(16) float sc[];   // [slot][12]: score, then e, then weight
    const unsigned lane = threadIdx.x & 31U, warp = threadIdx.x >> 5U;
    const auto kvh = blockIdx.x, r = blockIdx.y;
    const auto count = selected_count(first_position + r);
    const std::uint32_t* selected = all_selected + static_cast<std::uint64_t>(r) * kMaxSelected;
    const float* qg = q_gate + static_cast<std::uint64_t>(r) * kQGateWidth;
    {   // 1. scores
        const unsigned l = lane & 15U, half = lane >> 4U, hh = warp & 1U, sp = warp >> 1U;
        const auto head0 = kvh * kG + hh * kHalfHeads;
        float qv[kHalfHeads][16];
#pragma unroll
        for (unsigned h = 0; h < kHalfHeads; ++h) {
            const float* qp = qg + static_cast<std::uint64_t>(head0 + h) * kHeadDim * 2ULL + l;
#pragma unroll
            for (unsigned j = 0; j < 16U; ++j) qv[h][j] = qp[16U * j];
        }
        const float scale = __fsqrt_rn(static_cast<float>(kHeadDim));
        const std::uint16_t* kbase = kv + static_cast<std::uint64_t>(kvh) * kHeadDim + l;
        const auto slot_of = [&](unsigned i) { return kFusedStep * i + 2U * sp + half; };
        std::uint16_t raw[16];
        const auto load = [&](unsigned i) {
            const auto slot = slot_of(i);
            const auto token = slot < count ? selected[slot] : 0U;
            const auto* row = kbase + static_cast<std::uint64_t>(token) * (kKvWidth * 2ULL);
#pragma unroll
            for (unsigned j = 0; j < 16U; ++j) raw[j] = row[16U * j];
        };
        const unsigned iters = (count + kFusedStep - 1U) / kFusedStep;   // block-uniform: every lane runs the shuffles
        load(0U);
#pragma unroll 1
        for (unsigned i = 0; i < iters; ++i) {
            float kf[16];
#pragma unroll
            for (unsigned j = 0; j < 16U; ++j) kf[j] = bf16f(raw[j]);
            if (i + 1U < iters) load(i + 1U);
            const float partial = score6_slot(qv, kf, lane);
            const unsigned h = score6_head(l);
            const auto slot = slot_of(i);
            if (h < kHalfHeads && (l & 1U) == 0U && slot < count) sc[slot * kG + hh * kHalfHeads + h] = __fdiv_rn(partial, scale);
        }
    }
    __syncthreads();
    {   // 2. softmax of head `warp`
        float* const col = sc + warp;
        float maximum = (-kInf);
        for (unsigned i = lane; i < count; i += 32U) maximum = fmaxf(maximum, col[i * kG]);
#pragma unroll
        for (unsigned d = 16U; d > 0U; d >>= 1U) maximum = fmaxf(maximum, __shfl_xor_sync(kFull, maximum, static_cast<int>(d)));
        const auto add = [](float a, float b) { return __fadd_rn(a, b); };
        const auto exp_store = [&](unsigned i) {
            const float e = am::amd_expf(tables, __fsub_rn(col[i * kG], maximum));
            col[i * kG] = e;
            return e;
        };
        float den = fused_order::lane_partial(lane, count, add, exp_store);
#pragma unroll
        for (unsigned d = 16U; d > 0U; d >>= 1U) den = __fadd_rn(den, __shfl_down_sync(kFull, den, d));
        den = __shfl_sync(kFull, den, 0);
        __syncwarp();
        for (unsigned i = lane; i < count; i += 32U) col[i * kG] = round_bf16(__fdiv_rn(col[i * kG], den));
    }
    __syncthreads();
    {   // 3. weighted values + gate
        const unsigned g = threadIdx.x >> 7U, tau = threadIdx.x & 127U, hq = g * kFusedGroup;
        const std::uint16_t* vbase = kv + kKvWidth + kvh * kHeadDim + 2U * tau;
        float s0[kFusedGroup], s1[kFusedGroup];
#pragma unroll
        for (unsigned h = 0; h < kFusedGroup; ++h) { s0[h] = 0.0F; s1[h] = 0.0F; }
        const auto vrow = [&](unsigned slot) {
            return *reinterpret_cast<const std::uint32_t*>(vbase + static_cast<std::uint64_t>(selected[slot]) * (kKvWidth * 2ULL));
        };
        const auto step = [&](std::uint32_t raw, unsigned slot) {
            const float v0 = __uint_as_float(raw << 16U), v1 = __uint_as_float(raw & 0xffff0000U);
            const float4 w = *reinterpret_cast<const float4*>(sc + slot * kG + hq);
            const float wv[kFusedGroup] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (unsigned h = 0; h < kFusedGroup; ++h) { s0[h] = __fmaf_rn(wv[h], v0, s0[h]); s1[h] = __fmaf_rn(wv[h], v1, s1[h]); }
        };
        const auto fill = [&](std::uint32_t (&buf)[kFusedVB], unsigned i0) {
#pragma unroll
            for (unsigned b = 0; b < kFusedVB; ++b) buf[b] = vrow(i0 + b);
        };
        const auto drain = [&](const std::uint32_t (&buf)[kFusedVB], unsigned i0) {
#pragma unroll
            for (unsigned b = 0; b < kFusedVB; ++b) step(buf[b], i0 + b);
        };
        const unsigned full = count / kFusedVB * kFusedVB;
        std::uint32_t ra[kFusedVB], rb[kFusedVB];
        if (full) fill(ra, 0U);
#pragma unroll 1
        for (unsigned i0 = 0; i0 < full; i0 += 2U * kFusedVB) {   // slots ascending: ra = [i0, i0+8), rb = [i0+8, i0+16)
            if (i0 + kFusedVB < full) fill(rb, i0 + kFusedVB);
            drain(ra, i0);
            if (i0 + kFusedVB >= full) break;
            if (i0 + 2U * kFusedVB < full) fill(ra, i0 + 2U * kFusedVB);
            drain(rb, i0 + kFusedVB);
        }
        for (unsigned i = full; i < count; ++i) step(vrow(i), i);
        float* out = output + static_cast<std::uint64_t>(r) * kAttnWidth;
#pragma unroll
        for (unsigned h = 0; h < kFusedGroup; ++h) {
            const auto head = kvh * kG + hq + h;
#pragma unroll
            for (unsigned e = 0; e < 2U; ++e) {
                const auto f = 2U * tau + e;
                const float gin = qg[static_cast<std::uint64_t>(head) * kHeadDim * 2ULL + kHeadDim + f];
                out[static_cast<std::uint64_t>(head) * kHeadDim + f] = qsa_gated(e ? s1[h] : s0[h], gin, tables);
            }
        }
    }
}
__global__ __launch_bounds__(kFusedThreads, 1) void attention_fused_kernel(const float* __restrict__ q_gate,
    std::uint64_t first_position, const std::uint32_t* __restrict__ all_selected, const std::uint16_t* __restrict__ kv,
    float* __restrict__ output, am::Tables tables) {
    attention_fused_body(q_gate, first_position, all_selected, kv, output, tables);
}
bool fused_enabled() {
    static const bool on = strix::envcfg::flag("STRIX_QRTX_QSA_FUSED", false);
    return on;
}
