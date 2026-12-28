#include "attn_decode.cuh"

#include "attn_core/masks.hpp"
#include "attn_core/position_split.hpp"
#include "attn_core/relative_bias.hpp"
#include "core/row_transforms.hpp"
#include "common.cuh"
#include "resident_tail.cuh"
#include "ptx.cuh"
#include "strix/cuda_core/attention_score_reduce.hpp"
#include "strix/env_flags.hpp"

#include <algorithm>
#include <type_traits>
#include <iterator>
#include <utility>

namespace strix::cuda::core::attn {
namespace {

namespace legacy = ::strix::cuda_core;
constexpr unsigned kWarps = kSplitKeys / 32U;
// Width of the vector-lane score body (score_splits<.., Dim256>): 32 lanes, one 16-byte load of 8 BF16 per lane. A body
// geometry, not a model value; the native split width is head_shapes::kNativeHeadDim (kNativeSplitHeadDim).
constexpr unsigned kLaneVectorDim = 32U * 8U;
static_assert(kSplitKeys == attn_core::position_split_keys);

// Only the generic kernels' device operands are passed to the fallback grid.
struct FallbackInput {
    const float* q;
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
    const float* relative_bias;
    const float* sinks;
    const float* gate;
    std::uint32_t first_position;
    const std::uint32_t* device_position;
};

struct Job {
    DecodePlan plan;
    FallbackInput in;
    float* out;
    float* scratch;

    __device__ unsigned first() const {
        return in.device_position ? *in.device_position : in.first_position;
    }
    __device__ __forceinline__ unsigned row_start(unsigned) const { return first(); }
    __device__ __forceinline__ bool valid_start(unsigned start) const {
        return start <= plan.spec.max_context - plan.spec.rows;
    }
    __device__ __forceinline__ unsigned position(unsigned start, unsigned row) const {
        return start + row;
    }
    __device__ __forceinline__ unsigned first_key(unsigned pos) const {
        return attn_core::mask::window_lo(pos, plan.spec.window);
    }
    __device__ std::size_t row_head(unsigned row, unsigned head) const {
        return std::size_t{row} * plan.spec.heads + head;
    }
    __device__ const float* query(unsigned row, unsigned head) const {
        const unsigned stride = plan.spec.head_dim *
            (plan.spec.gate == OutputGate::sigmoid_interleaved ? 2U : 1U);
        return in.q + row_head(row, head) * stride;
    }
    __device__ std::size_t kv_offset(unsigned head, unsigned key, unsigned dim = 0) const {
        const auto& spec = plan.spec;
        if (spec.layout == KvLayout::head_major)
            return (std::size_t{head} * spec.cache_slots + key) * spec.head_dim + dim;
        const unsigned slot = spec.layout == KvLayout::ring ? key % spec.cache_slots : key;
        return (std::size_t{slot} * spec.kv_heads + head) * spec.head_dim + dim;
    }
    __device__ __forceinline__ std::size_t key_offset(unsigned, unsigned, unsigned head,
                                                      unsigned key, unsigned dim = 0) const {
        return kv_offset(head, key, dim);
    }
    __device__ void store(unsigned row, unsigned head, unsigned dim, float value) const {
        const auto offset = row_head(row, head) * plan.spec.head_dim + dim;
        if (plan.spec.gate == OutputGate::sigmoid_bf16) {
            ::strix::core::row_transforms::Bf16SigmoidProduct{&value, in.gate + offset, out + offset}(0);
            return;
        }
        if (plan.spec.gate == OutputGate::sigmoid_interleaved)
            value = __fmul_rn(value, legacy::cc_sigmoid(query(row, head)[plan.spec.head_dim + dim]));
        out[offset] = value;
    }
    __device__ float* scores(std::size_t rh) const { return scratch + rh * plan.spec.max_context; }
    __device__ float* maxima(std::size_t rh) const { return scratch + plan.score_floats + rh * plan.splits; }
    __device__ float* denoms(std::size_t rh) const { return maxima(rh) + plan.stat_floats; }
    __device__ float* partial(std::size_t rh, unsigned split) const {
        return scratch + plan.score_floats + 2 * plan.stat_floats +
            (rh * plan.splits + split) * plan.spec.head_dim;
    }
};

struct PositionJob : Job {
    attn_core::PositionSplitPlan geometry;
    legacy::RowMap map;

    __device__ __forceinline__ unsigned row_start(unsigned row) const {
        return map.pos ? map.pos[row] : first();
    }
    __device__ __forceinline__ bool valid_start(unsigned start) const {
        return map.pos ? start < geometry.context : Job::valid_start(start);
    }
    __device__ __forceinline__ unsigned position(unsigned start, unsigned row) const {
        return map.pos ? start : Job::position(start, row);
    }
    __device__ __forceinline__ unsigned first_key(unsigned pos) const {
        return geometry.first_key(pos);
    }
    __device__ __forceinline__ std::size_t key_offset(unsigned row, unsigned pos, unsigned head,
                                                      unsigned key, unsigned dim = 0) const {
        const auto base = map.slot ? map.slot[row] * map.slot_stride : 0;
        const auto slot = map.self && key == pos ? map.self[row] : key;
        return base + kv_offset(head, slot, dim);
    }
};

// FP32 split fallback for shapes outside the native D256 head-major ABI. A CTA
// shares a K/V chunk among the heads of one group. The transposed butterfly
// preserves the order of each dot, and no chunk normalizes independently.
template <int GT, bool Dim256, class Work>
__global__ void __launch_bounds__(256, 2) score_splits(Work job, bool overlap) {
    ::strix::cuda_core::resident_tail::enter_if(overlap);
    using namespace legacy::score_reduce;
    constexpr int P = score_positions(GT);
    using Map = ScoreMap<GT, P>;
    __shared__ float warp_max[kWarps][GT];
    const auto& spec = job.plan.spec;
    const unsigned row = blockIdx.z, kv_head = blockIdx.y, split = blockIdx.x;
    const unsigned first = job.row_start(row);
    if (!job.valid_start(first)) return;
    const unsigned pos = job.position(first, row);
    const unsigned lo = job.first_key(pos);
    const unsigned begin = attn_core::position_split_begin(split), end = min(pos + 1U, begin + kSplitKeys);
    if (begin >= end || end <= lo) return;
    const unsigned lane = threadIdx.x & 31U, warp = threadIdx.x >> 5;
    const unsigned head0 = kv_head * job.plan.group;
    const unsigned lane_dims = Dim256 ? 8U : (spec.head_dim + 31U) / 32U;
    const unsigned dim0 = lane * lane_dims;
    const auto rh0 = job.row_head(row, head0);

    float query[GT][Dim256 ? 8 : 1];
    if constexpr (Dim256) {
#pragma unroll
        for (int g = 0; g < GT; ++g) {
            const bool live = static_cast<unsigned>(g) < job.plan.group;
            const float* q = job.query(row, live ? head0 + g : head0) + dim0;
#pragma unroll
            for (int d = 0; d < 8; ++d) query[g][d] = live ? q[d] : 0.0F;
        }
    }
    float mx[Map::C];
#pragma unroll
    for (int i = 0; i < Map::C; ++i) mx[i] = attn_core::mask::excluded_score;
    auto shuffle = [](float x, unsigned off) { return __shfl_xor_sync(0xffffffffU, x, static_cast<int>(off)); };
    auto add = [](float a, float b) { return __fadd_rn(a, b); };

    for (unsigned p0 = begin + warp; p0 < end; p0 += P * kWarps) {
        float dots[Map::N]{};
#pragma unroll
        for (int j = 0; j < P; ++j) {
            const unsigned key = p0 + j * kWarps;
            if (key < lo || key >= end) continue;
            const auto* k = job.in.k + job.key_offset(row, pos, kv_head, key);
            if constexpr (Dim256) {
                const uint4 packed = __ldg(reinterpret_cast<const uint4*>(k + dim0));
                const float values[8] = {
                    legacy::bf16_lo(packed.x), legacy::bf16_hi(packed.x),
                    legacy::bf16_lo(packed.y), legacy::bf16_hi(packed.y),
                    legacy::bf16_lo(packed.z), legacy::bf16_hi(packed.z),
                    legacy::bf16_lo(packed.w), legacy::bf16_hi(packed.w)};
#pragma unroll
                for (int d = 0; d < 8; ++d)
#pragma unroll
                    for (int g = 0; g < GT; ++g)
                        dots[j * GT + g] = __fadd_rn(dots[j * GT + g], __fmul_rn(query[g][d], values[d]));
            } else {
                const unsigned dim_end = min(spec.head_dim, dim0 + lane_dims);
                for (unsigned d = dim0; d < dim_end; ++d) {
                    const float value = __bfloat162float(k[d]);
                    for (unsigned g = 0; g < job.plan.group; ++g)
                        dots[j * GT + g] = __fadd_rn(dots[j * GT + g],
                            __fmul_rn(job.query(row, head0 + g)[d], value));
                }
            }
        }
        reduce<Map::N>(dots, lane, shuffle, add);
        const unsigned key = p0 + Map::position(lane) * kWarps;
        if (key >= lo && key < end) {
#pragma unroll
            for (int i = 0; i < Map::C; ++i) {
                const unsigned g = Map::head(lane, i);
                if (g < job.plan.group) {
                    const float score = __fmul_rn(dots[i], spec.scale);
                    mx[i] = fmaxf(mx[i], score);
                    if ((lane & replica_mask(Map::N)) == 0) job.scores(rh0 + g)[key] = score;
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < Map::C; ++i) {
        if constexpr (P == 2) mx[i] = fmaxf(mx[i], shuffle(mx[i], 16));
        const unsigned g = Map::head(lane, i);
        if (Map::position(lane) == 0 && (lane & replica_mask(Map::N)) == 0)
            warp_max[warp][g] = mx[i];
    }
    __syncthreads();
    if (threadIdx.x < job.plan.group) {
        const unsigned g = threadIdx.x;
        float mx_all = warp_max[0][g];
#pragma unroll
        for (unsigned w = 1; w < kWarps; ++w) mx_all = fmaxf(mx_all, warp_max[w][g]);
        job.maxima(rh0 + g)[split] = mx_all;
    }
}

template <unsigned Dim, class Work>
__global__ void __launch_bounds__(256) value_splits(Work job, bool overlap) {
    ::strix::cuda_core::resident_tail::enter_if(overlap);
    __shared__ float maxima[kMaxGroup], warp_sum[kMaxGroup][kWarps];
    __shared__ float weights[kSplitKeys][kMaxGroup];
    const auto& spec = job.plan.spec;
    const unsigned row = blockIdx.z, kv_head = blockIdx.y, split = blockIdx.x;
    const unsigned first = job.row_start(row);
    if (!job.valid_start(first)) return;
    const unsigned pos = job.position(first, row);
    const unsigned lo = job.first_key(pos);
    const unsigned begin = attn_core::position_split_begin(split), end = min(pos + 1U, begin + kSplitKeys);
    if (begin >= end || end <= lo) return;
    const unsigned tid = threadIdx.x, lane = tid & 31U, warp = tid >> 5;
    const auto rh = job.row_head(row, kv_head * job.plan.group);
    const unsigned dim = Dim == 0 ? spec.head_dim : Dim;
    if (warp < job.plan.group) {
        float mx = attn_core::mask::excluded_score;
        for (unsigned c = attn_core::position_split(lo) + lane; c <= attn_core::position_split(pos); c += 32U)
            mx = fmaxf(mx, job.maxima(rh + warp)[c]);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, off));
        if (lane == 0) maxima[warp] = mx;
    }
    __syncthreads();
    const unsigned key = begin + tid;
    for (unsigned g = 0; g < job.plan.group; ++g) {
        const float e = key >= lo && key < end ?
            legacy::cc_expf(__fsub_rn(job.scores(rh + g)[key], maxima[g])) : 0.0F;
        weights[tid][g] = e;
        const float sum = legacy::warp_sum_xor(e);
        if (lane == 0) warp_sum[g][warp] = sum;
    }
    __syncthreads();
    if (tid < job.plan.group) {
        float sum = warp_sum[tid][0];
#pragma unroll
        for (unsigned w = 1; w < kWarps; ++w) sum = __fadd_rn(sum, warp_sum[tid][w]);
        job.denoms(rh + tid)[split] = sum;
    }
    for (unsigned d = tid; d < dim; d += kSplitKeys) {
        float acc[kMaxGroup]{};
        for (unsigned p = max(lo, begin); p < end; ++p) {
            const float value = __bfloat162float(job.in.v[job.key_offset(row, pos, kv_head, p, d)]);
#pragma unroll
            for (unsigned g = 0; g < kMaxGroup; ++g)
                if (g < job.plan.group) acc[g] = __fadd_rn(acc[g], __fmul_rn(weights[p - begin][g], value));
        }
#pragma unroll
        for (unsigned g = 0; g < kMaxGroup; ++g)
            if (g < job.plan.group) job.partial(rh + g, split)[d] = acc[g];
    }
}

template <class Work>
__global__ void __launch_bounds__(256) merge_splits(Work job, bool overlap) {
    ::strix::cuda_core::resident_tail::enter_if(overlap);
    const auto& spec = job.plan.spec;
    const unsigned first = [&] {
        if constexpr (std::is_same_v<Work, Job>) return job.first();
        else return job.row_start(blockIdx.y);
    }();
    if (!job.valid_start(first)) return;
    const unsigned head = blockIdx.x, row = blockIdx.y, pos = job.position(first, row);
    const unsigned begin = attn_core::position_split(job.first_key(pos));
    const auto rh = job.row_head(row, head);
    for (unsigned d = threadIdx.x; d < spec.head_dim; d += kSplitKeys) {
        float denom = 0.0F, acc = 0.0F;
        for (unsigned c = begin; c <= attn_core::position_split(pos); ++c) {
            denom = __fadd_rn(denom, job.denoms(rh)[c]);
            acc = __fadd_rn(acc, job.partial(rh, c)[d]);
        }
        job.store(row, head, d, __fdiv_rn(acc, denom));
    }
}

template <bool Dim256, class Work>
cudaError_t launch_scores(Work job, dim3 grid, cudaStream_t stream) {
    const auto kernel = job.plan.group <= 4 ? score_splits<4, Dim256, Work>
        : (job.plan.group <= 6 ? score_splits<6, Dim256, Work> : score_splits<8, Dim256, Work>);
    return ::strix::cuda_core::resident_tail::launch_step(kernel, grid, kSplitKeys, 0, stream, job);
}

template <unsigned Dim, class Work>
cudaError_t launch_global_legacy(Work job, unsigned splits, cudaStream_t stream) {
    const auto& spec = job.plan.spec;
    const dim3 grid(splits, spec.kv_heads, spec.rows);
    if (const auto status = launch_scores<Dim == kLaneVectorDim>(job, grid, stream); status != cudaSuccess) return status;
    if (const auto status = ::strix::cuda_core::resident_tail::launch_step(value_splits<Dim, Work>, grid, kSplitKeys, 0, stream, job);
        status != cudaSuccess) return status;
    return ::strix::cuda_core::resident_tail::launch_step(merge_splits<Work>, dim3(spec.heads, spec.rows), kSplitKeys, 0, stream, job);
}

constexpr unsigned kMaxFusedSplits = 128U;
constexpr unsigned kFusedTileKeys = 128U;

bool fused_flash_decode_enabled() {
    static const bool enabled = ::strix::envcfg::strict_flag("STRIX_CUDA_ATTN_FUSED_FLASH_DECODE", false);
    return enabled;
}

__device__ __forceinline__ float fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

template <unsigned VecElems>
__device__ __forceinline__ void load_bf16_vec(const __nv_bfloat16* ptr, float (&vals)[VecElems]) {
    if constexpr (VecElems == 2U) {
        const std::uint32_t w = __ldg(reinterpret_cast<const std::uint32_t*>(ptr));
        vals[0] = legacy::bf16_lo(w);
        vals[1] = legacy::bf16_hi(w);
    } else if constexpr (VecElems == 4U) {
        const uint2 w = __ldg(reinterpret_cast<const uint2*>(ptr));
        vals[0] = legacy::bf16_lo(w.x);
        vals[1] = legacy::bf16_hi(w.x);
        vals[2] = legacy::bf16_lo(w.y);
        vals[3] = legacy::bf16_hi(w.y);
    } else if constexpr (VecElems == 8U) {
        const uint4 w = __ldg(reinterpret_cast<const uint4*>(ptr));
        vals[0] = legacy::bf16_lo(w.x);
        vals[1] = legacy::bf16_hi(w.x);
        vals[2] = legacy::bf16_lo(w.y);
        vals[3] = legacy::bf16_hi(w.y);
        vals[4] = legacy::bf16_lo(w.z);
        vals[5] = legacy::bf16_hi(w.z);
        vals[6] = legacy::bf16_lo(w.w);
        vals[7] = legacy::bf16_hi(w.w);
    } else {
        static_assert(VecElems == 16U);
        const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(ptr));
        const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(ptr + 8U));
        vals[0] = legacy::bf16_lo(w0.x);
        vals[1] = legacy::bf16_hi(w0.x);
        vals[2] = legacy::bf16_lo(w0.y);
        vals[3] = legacy::bf16_hi(w0.y);
        vals[4] = legacy::bf16_lo(w0.z);
        vals[5] = legacy::bf16_hi(w0.z);
        vals[6] = legacy::bf16_lo(w0.w);
        vals[7] = legacy::bf16_hi(w0.w);
        vals[8] = legacy::bf16_lo(w1.x);
        vals[9] = legacy::bf16_hi(w1.x);
        vals[10] = legacy::bf16_lo(w1.y);
        vals[11] = legacy::bf16_hi(w1.y);
        vals[12] = legacy::bf16_lo(w1.z);
        vals[13] = legacy::bf16_hi(w1.z);
        vals[14] = legacy::bf16_lo(w1.w);
        vals[15] = legacy::bf16_hi(w1.w);
    }
}

// Block-tiled fused online-softmax FlashDecoding kernel:
//   - Zero global-memory Q*K^T score roundtrip (128-key tile kept in SMEM)
//   - Bank-conflict-free lane-transposed Q in SMEM (sq[GT][kKVec][kKLanes])
//   - Vectorized pipelined K loads (uint4/uint2) and 4-way pipelined V loads (uint2/u32)
//   - GQA Gx K/V reuse across all query heads sharing a KV head
//   - Only 1 online softmax rescale per 128 keys using hardware SFU ex2.approx.ftz
//   - Grid (rows, kv_heads, splits) co-schedules sibling rows on the same KV split in L2
template <unsigned GT, unsigned Dim, bool SingleSplit, class Work>
__global__ void __launch_bounds__(256, 2) fused_flash_decode_vec(Work job, unsigned num_splits, bool overlap) {
    ::strix::cuda_core::resident_tail::enter_if(overlap);
    using namespace legacy::score_reduce;
    constexpr int kScoreGT = static_cast<int>(GT);
    constexpr int kScoreP = score_positions(kScoreGT);
    using Map = ScoreMap<kScoreGT, kScoreP>;

    constexpr unsigned kKVec = (Dim == 64U) ? 2U : (Dim == 96U || Dim == 128U) ? 4U
                             : (Dim == 192U || Dim == 256U) ? 8U : 16U;
    constexpr unsigned kKLanes = Dim / kKVec;
    // Keep acc[GT][kVVec] <= 16 regs for D<=256 & GT>4 (3+ CTAs/SM) while maintaining
    // full 128B/256B warp-coalesced BF16 V loads.
    constexpr unsigned kVVec = (Dim == 64U || (Dim == 256U && GT > 4U)) ? 2U : 4U;
    constexpr unsigned kVDimActive = Dim / kVVec;
    constexpr unsigned kVDimStride = (kVDimActive <= 32U) ? 32U : (kVDimActive <= 64U) ? 64U : 128U;
    constexpr unsigned kVKeyGroups = kSplitKeys / kVDimStride;
    static_assert(kVDimActive <= kVDimStride && (kFusedTileKeys % kVKeyGroups) == 0U);

    constexpr float kLog2E = 1.4426950408889634F;
    constexpr float kExcluded = attn_core::mask::excluded_score;

    __shared__ float sm_m[GT];
    __shared__ float sm_l[GT];
    __shared__ float sm_alpha[GT];
    __shared__ union {
        struct {
            // Transposed [g][elem][lane] -> 0 bank conflicts across all 32 warp lanes!
            float sq[GT][kKVec][kKLanes];
            // +1 stride eliminates SMEM bank conflicts during Phase 2 warp softmax scan.
            float sp[kFusedTileKeys][GT + 1U];
        } tile;
        float red[kVKeyGroups > 1U ? kVKeyGroups : 1U][Dim];
    } smem;

    const auto& spec = job.plan.spec;
    const unsigned row = blockIdx.x, kv_head = blockIdx.y, split = blockIdx.z;
    const unsigned first = job.row_start(row);
    if (!job.valid_start(first)) return;
    const unsigned pos = job.position(first, row);
    const unsigned lo = job.first_key(pos);
    const unsigned end = pos + 1U;
    const unsigned group = job.plan.group;
    const unsigned head0 = kv_head * group;
    const auto rh0 = job.row_head(row, head0);

    unsigned split_begin = lo;
    unsigned split_end = end;
    if constexpr (!SingleSplit) {
        const unsigned total_keys = end - lo;
        const unsigned chunk = (total_keys + num_splits - 1U) / num_splits;
        split_begin = lo + split * chunk;
        split_end = min(end, split_begin + chunk);
        if (split_begin >= split_end) {
            if (threadIdx.x < group) {
                job.maxima(rh0 + threadIdx.x)[split] = kExcluded;
                job.denoms(rh0 + threadIdx.x)[split] = 0.0F;
            }
            return;
        }
    }

    const unsigned tid = threadIdx.x, lane = tid & 31U, warp = tid >> 5;
    const bool k_live = lane < kKLanes;
    const unsigned k_dim0 = lane * kKVec;
    const unsigned v_dim_tid = tid & (kVDimStride - 1U);
    const unsigned v_kgrp = tid / kVDimStride;
    const bool v_live = v_dim_tid < kVDimActive;
    const unsigned v_dim0 = v_dim_tid * kVVec;
    const float scale_l2 = spec.scale * kLog2E;

    for (unsigned i = tid; i < GT * Dim; i += kSplitKeys) {
        const unsigned g = i / Dim, d = i % Dim;
        smem.tile.sq[g][d % kKVec][d / kKVec] = (g < group) ? job.query(row, head0 + g)[d] : 0.0F;
    }
    if (tid < GT) {
        sm_m[tid] = kExcluded;
        sm_l[tid] = 0.0F;
        sm_alpha[tid] = 0.0F;
    }
    __syncthreads();

    float acc[GT][kVVec];
#pragma unroll
    for (unsigned g = 0; g < GT; ++g)
#pragma unroll
        for (unsigned d = 0; d < kVVec; ++d) acc[g][d] = 0.0F;

    for (unsigned tile_base = split_begin; tile_base < split_end; tile_base += kFusedTileKeys) {
        const unsigned tile_n = min(kFusedTileKeys, split_end - tile_base);

        // Phase 1: Vectorized Q*K^T over up to 128 keys using transposed-butterfly reduction.
        // Issue all kScoreP K loads back-to-back before FMA to saturate GDDR7 Little's Law;
        // zero-padded sq[g>=group] eliminates all runtime branches in the inner loop.
        auto shuffle = [](float x, unsigned off) { return __shfl_xor_sync(0xffffffffU, x, static_cast<int>(off)); };
        auto add = [](float a, float b) { return a + b; };
        for (unsigned k0_local = warp; k0_local < tile_n; k0_local += static_cast<unsigned>(kScoreP) * kWarps) {
            float kv[kScoreP][kKVec];
            if (k_live) {
#pragma unroll
                for (int j = 0; j < kScoreP; ++j) {
                    const unsigned kl = k0_local + static_cast<unsigned>(j) * kWarps;
                    if (kl < tile_n) {
                        load_bf16_vec<kKVec>(job.in.k + job.key_offset(row, pos, kv_head, tile_base + kl, k_dim0), kv[j]);
                    } else {
#pragma unroll
                        for (unsigned d = 0; d < kKVec; ++d) kv[j][d] = 0.0F;
                    }
                }
            }
            float dots[Map::N]{};
            if (k_live) {
#pragma unroll
                for (unsigned d = 0; d < kKVec; ++d) {
#pragma unroll
                    for (unsigned g = 0; g < GT; ++g) {
                        const float qv = smem.tile.sq[g][d][lane];
#pragma unroll
                        for (int j = 0; j < kScoreP; ++j)
                            dots[j * kScoreGT + static_cast<int>(g)] =
                                fmaf(qv, kv[j][d], dots[j * kScoreGT + static_cast<int>(g)]);
                    }
                }
            }
            reduce<Map::N>(dots, lane, shuffle, add);
            const unsigned kl = k0_local + Map::position(lane) * kWarps;
            if (kl < tile_n && (lane & replica_mask(Map::N)) == 0U) {
#pragma unroll
                for (int i = 0; i < Map::C; ++i) {
                    const unsigned g = Map::head(lane, i);
                    smem.tile.sp[kl][g] = dots[i] * scale_l2;
                }
            }
        }
        __syncthreads();

        // Phase 2: Online softmax over the 128-key SMEM tile (1 warp per query head, 4 keys/lane).
        if (warp < GT) {
            const unsigned g = warp;
            const bool g_live = g < group;
            float s[4];
            float tmax = kExcluded;
#pragma unroll
            for (unsigned u = 0; u < 4U; ++u) {
                const unsigned idx = lane + u * 32U;
                s[u] = (g_live && idx < tile_n) ? smem.tile.sp[idx][g] : kExcluded;
                tmax = fmaxf(tmax, s[u]);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffU, tmax, off));
            const float m_old = sm_m[g];
            const float m_new = fmaxf(m_old, tmax);
            const float alpha = (m_old == kExcluded || !g_live) ? 0.0F : fast_exp2f(m_old - m_new);
            float l_tile = 0.0F;
#pragma unroll
            for (unsigned u = 0; u < 4U; ++u) {
                const unsigned idx = lane + u * 32U;
                const float p = (g_live && idx < tile_n) ? fast_exp2f(s[u] - m_new) : 0.0F;
                if (idx < tile_n) smem.tile.sp[idx][g] = p;
                l_tile += p;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                l_tile += __shfl_xor_sync(0xffffffffU, l_tile, off);
            if (lane == 0U && g_live) {
                sm_m[g] = m_new;
                sm_l[g] = fmaf(sm_l[g], alpha, l_tile);
                sm_alpha[g] = alpha;
            }
        }
        __syncthreads();

        // Phase 3: Rescale acc ONCE per 128 keys, then 4-way pipelined vectorized V accumulation
        // with zero inner-loop branches.
        if (v_live) {
#pragma unroll
            for (unsigned g = 0; g < GT; ++g) {
                const float alpha = sm_alpha[g];
#pragma unroll
                for (unsigned d = 0; d < kVVec; ++d) acc[g][d] *= alpha;
            }
            unsigned k_local = v_kgrp;
            for (; k_local + 3U * kVKeyGroups < tile_n; k_local += 4U * kVKeyGroups) {
                float vv0[kVVec], vv1[kVVec], vv2[kVVec], vv3[kVVec];
                const unsigned k0 = k_local;
                const unsigned k1 = k_local + kVKeyGroups;
                const unsigned k2 = k_local + 2U * kVKeyGroups;
                const unsigned k3 = k_local + 3U * kVKeyGroups;
                load_bf16_vec<kVVec>(job.in.v + job.key_offset(row, pos, kv_head, tile_base + k0, v_dim0), vv0);
                load_bf16_vec<kVVec>(job.in.v + job.key_offset(row, pos, kv_head, tile_base + k1, v_dim0), vv1);
                load_bf16_vec<kVVec>(job.in.v + job.key_offset(row, pos, kv_head, tile_base + k2, v_dim0), vv2);
                load_bf16_vec<kVVec>(job.in.v + job.key_offset(row, pos, kv_head, tile_base + k3, v_dim0), vv3);
#pragma unroll
                for (unsigned g = 0; g < GT; ++g) {
                    const float p0 = smem.tile.sp[k0][g];
                    const float p1 = smem.tile.sp[k1][g];
                    const float p2 = smem.tile.sp[k2][g];
                    const float p3 = smem.tile.sp[k3][g];
#pragma unroll
                    for (unsigned d = 0; d < kVVec; ++d) {
                        float a = acc[g][d];
                        a = fmaf(p0, vv0[d], a);
                        a = fmaf(p1, vv1[d], a);
                        a = fmaf(p2, vv2[d], a);
                        a = fmaf(p3, vv3[d], a);
                        acc[g][d] = a;
                    }
                }
            }
            for (; k_local < tile_n; k_local += kVKeyGroups) {
                float vv[kVVec];
                load_bf16_vec<kVVec>(job.in.v + job.key_offset(row, pos, kv_head, tile_base + k_local, v_dim0), vv);
#pragma unroll
                for (unsigned g = 0; g < GT; ++g) {
                    const float p = smem.tile.sp[k_local][g];
#pragma unroll
                    for (unsigned d = 0; d < kVVec; ++d) acc[g][d] = fmaf(p, vv[d], acc[g][d]);
                }
            }
        }
        __syncthreads();
    }

    // Finalize: reduce partial acc across kVKeyGroups in SMEM (reusing tile union) and write output/split.
    // Keep the loop bound compile-time (GT) with #pragma unroll so acc[GT][kVVec] stays 100% in registers (STACK:0).
#pragma unroll
    for (unsigned g = 0; g < GT; ++g) {
        if (g >= group) break;
        if constexpr (kVKeyGroups > 1U) {
            if (v_live) {
#pragma unroll
                for (unsigned d = 0; d < kVVec; ++d) smem.red[v_kgrp][v_dim0 + d] = acc[g][d];
            }
            __syncthreads();
        }
        if (v_kgrp == 0U) {
            const float cta_m = sm_m[g];
            const float cta_l = sm_l[g];
            if constexpr (!SingleSplit) {
                if (v_dim_tid == 0U) {
                    job.maxima(rh0 + g)[split] = cta_m;
                    job.denoms(rh0 + g)[split] = cta_l;
                }
            }
            if (v_live) {
                const float inv_l = SingleSplit ? (1.0F / cta_l) : 1.0F;
#pragma unroll
                for (unsigned d = 0; d < kVVec; ++d) {
                    float total = (kVKeyGroups > 1U) ? smem.red[0][v_dim0 + d] : acc[g][d];
                    if constexpr (kVKeyGroups > 1U) {
#pragma unroll
                        for (unsigned kg = 1U; kg < kVKeyGroups; ++kg) total += smem.red[kg][v_dim0 + d];
                    }
                    if constexpr (SingleSplit) job.store(row, head0 + g, v_dim0 + d, total * inv_l);
                    else job.partial(rh0 + g, split)[v_dim0 + d] = total;
                }
            }
        }
        if constexpr (kVKeyGroups > 1U) __syncthreads();
    }
}

// Generic runtime-head_dim / unaligned fused online-softmax FlashDecoding kernel.
template <bool SingleSplit, class Work>
__global__ void __launch_bounds__(256, 1) fused_flash_decode_generic(Work job, unsigned num_splits, bool overlap) {
    ::strix::cuda_core::resident_tail::enter_if(overlap);
    constexpr float kLog2E = 1.4426950408889634F;
    constexpr float kExcluded = attn_core::mask::excluded_score;
    constexpr unsigned kMaxLaneSteps = kMaxHeadDim / 32U;

    __shared__ float warp_m[kWarps][kMaxGroup];
    __shared__ float warp_l[kWarps][kMaxGroup];
    __shared__ union {
        float sq[kMaxGroup][kMaxHeadDim];
        float red[kWarps][kMaxHeadDim];
    } smem;

    const auto& spec = job.plan.spec;
    const unsigned dim = spec.head_dim;
    const unsigned row = blockIdx.x, kv_head = blockIdx.y, split = blockIdx.z;
    const unsigned first = job.row_start(row);
    if (!job.valid_start(first)) return;
    const unsigned pos = job.position(first, row);
    const unsigned lo = job.first_key(pos);
    const unsigned end = pos + 1U;
    const unsigned group = job.plan.group;
    const unsigned head0 = kv_head * group;
    const auto rh0 = job.row_head(row, head0);

    unsigned split_begin = lo;
    unsigned split_end = end;
    if constexpr (!SingleSplit) {
        const unsigned total_keys = end - lo;
        const unsigned chunk = (total_keys + num_splits - 1U) / num_splits;
        split_begin = lo + split * chunk;
        split_end = min(end, split_begin + chunk);
        if (split_begin >= split_end) {
            if (threadIdx.x < group) {
                job.maxima(rh0 + threadIdx.x)[split] = kExcluded;
                job.denoms(rh0 + threadIdx.x)[split] = 0.0F;
            }
            return;
        }
    }

    const unsigned tid = threadIdx.x, lane = tid & 31U, warp = tid >> 5;
    const float scale_l2 = spec.scale * kLog2E;

    for (unsigned i = tid; i < group * dim; i += kSplitKeys) {
        const unsigned g = i / dim, d = i % dim;
        smem.sq[g][d] = job.query(row, head0 + g)[d];
    }
    __syncthreads();

    float m[kMaxGroup], l[kMaxGroup];
    float acc[kMaxGroup][kMaxLaneSteps];
#pragma unroll
    for (unsigned g = 0; g < kMaxGroup; ++g) {
        m[g] = kExcluded;
        l[g] = 0.0F;
#pragma unroll
        for (unsigned s = 0; s < kMaxLaneSteps; ++s) acc[g][s] = 0.0F;
    }

    for (unsigned p = split_begin + warp; p < split_end; p += kWarps) {
        const auto* k_ptr = job.in.k + job.key_offset(row, pos, kv_head, p);
        float dot[kMaxGroup]{};
        for (unsigned d = lane; d < dim; d += 32U) {
            const float kv = __bfloat162float(__ldg(k_ptr + d));
            for (unsigned g = 0; g < group; ++g) dot[g] = fmaf(smem.sq[g][d], kv, dot[g]);
        }
        for (unsigned g = 0; g < group; ++g) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot[g] += __shfl_xor_sync(0xffffffffU, dot[g], off);
        }
        const auto* v_ptr = job.in.v + job.key_offset(row, pos, kv_head, p);
        float alpha_g[kMaxGroup], w_g[kMaxGroup];
        for (unsigned g = 0; g < group; ++g) {
            const float sc = dot[g] * scale_l2;
            const float m_new = fmaxf(m[g], sc);
            const float alpha = (m[g] == kExcluded) ? 0.0F : fast_exp2f(m[g] - m_new);
            const float w = fast_exp2f(sc - m_new);
            l[g] = fmaf(l[g], alpha, w);
            m[g] = m_new;
            alpha_g[g] = alpha;
            w_g[g] = w;
        }
        for (unsigned s = 0, d = lane; d < dim; ++s, d += 32U) {
            const float vv = __bfloat162float(__ldg(v_ptr + d));
            for (unsigned g = 0; g < group; ++g)
                acc[g][s] = fmaf(w_g[g], vv, acc[g][s] * alpha_g[g]);
        }
    }

    if (lane == 0U) {
        for (unsigned g = 0; g < group; ++g) {
            warp_m[warp][g] = m[g];
            warp_l[warp][g] = l[g];
        }
    }
    __syncthreads();

    for (unsigned g = 0; g < group; ++g) {
        float cta_m = warp_m[0][g];
#pragma unroll
        for (unsigned w = 1U; w < kWarps; ++w) cta_m = fmaxf(cta_m, warp_m[w][g]);
        const float w_scale = (m[g] == kExcluded) ? 0.0F : fast_exp2f(m[g] - cta_m);
        for (unsigned s = 0, d = lane; d < dim; ++s, d += 32U)
            smem.red[warp][d] = acc[g][s] * w_scale;
        __syncthreads();
        if (warp == 0U) {
            float cta_l = 0.0F;
#pragma unroll
            for (unsigned w = 0; w < kWarps; ++w) {
                const float wm = warp_m[w][g];
                if (wm != kExcluded) cta_l = fmaf(warp_l[w][g], fast_exp2f(wm - cta_m), cta_l);
            }
            if constexpr (!SingleSplit) {
                if (lane == 0U) {
                    job.maxima(rh0 + g)[split] = cta_m;
                    job.denoms(rh0 + g)[split] = cta_l;
                }
            }
            const float inv_l = SingleSplit ? (1.0F / cta_l) : 1.0F;
            for (unsigned d = lane; d < dim; d += 32U) {
                float total = smem.red[0][d];
#pragma unroll
                for (unsigned w = 1U; w < kWarps; ++w) total += smem.red[w][d];
                if constexpr (SingleSplit) job.store(row, head0 + g, d, total * inv_l);
                else job.partial(rh0 + g, split)[d] = total;
            }
        }
        __syncthreads();
    }
}

template <class Work>
__global__ void __launch_bounds__(256) merge_online_splits(Work job, unsigned num_splits, bool overlap) {
    ::strix::cuda_core::resident_tail::enter_if(overlap);
    constexpr float kExcluded = attn_core::mask::excluded_score;
    __shared__ float sw[kMaxFusedSplits];
    const auto& spec = job.plan.spec;
    const unsigned first = [&] {
        if constexpr (std::is_same_v<Work, Job>) return job.first();
        else return job.row_start(blockIdx.y);
    }();
    if (!job.valid_start(first)) return;
    const unsigned head = blockIdx.x, row = blockIdx.y;
    const auto rh = job.row_head(row, head);

    if (threadIdx.x < 32U) {
        const unsigned lane = threadIdx.x;
        float m_all = kExcluded;
        for (unsigned c = lane; c < num_splits; c += 32U)
            m_all = fmaxf(m_all, job.maxima(rh)[c]);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            m_all = fmaxf(m_all, __shfl_xor_sync(0xffffffffU, m_all, off));
        float l_all = 0.0F;
        for (unsigned c = lane; c < num_splits; c += 32U) {
            const float ms = job.maxima(rh)[c];
            const float ls = job.denoms(rh)[c];
            const float sc = (ms == kExcluded || ls == 0.0F) ? 0.0F : fast_exp2f(ms - m_all);
            sw[c] = sc;
            l_all = fmaf(ls, sc, l_all);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            l_all += __shfl_xor_sync(0xffffffffU, l_all, off);
        const float inv_l = l_all > 0.0F ? (1.0F / l_all) : 0.0F;
        for (unsigned c = lane; c < num_splits; c += 32U) sw[c] *= inv_l;
    }
    __syncthreads();

    for (unsigned d = threadIdx.x; d < spec.head_dim; d += kSplitKeys) {
        float acc = 0.0F;
        for (unsigned c = 0; c < num_splits; ++c) {
            const float w = sw[c];
            if (w != 0.0F) acc = fmaf(w, job.partial(rh, c)[d], acc);
        }
        job.store(row, head, d, acc);
    }
}

template <unsigned Dim, bool SingleSplit, class Work>
cudaError_t launch_fused_vec_group(Work job, unsigned num_splits, dim3 grid, cudaStream_t stream) {
    const auto kernel = job.plan.group <= 2U ? fused_flash_decode_vec<2U, Dim, SingleSplit, Work>
        : (job.plan.group <= 4U ? fused_flash_decode_vec<4U, Dim, SingleSplit, Work>
        : (job.plan.group <= 6U ? fused_flash_decode_vec<6U, Dim, SingleSplit, Work>
        : fused_flash_decode_vec<8U, Dim, SingleSplit, Work>));
    return ::strix::cuda_core::resident_tail::launch_step(kernel, grid, kSplitKeys, 0, stream, job, num_splits);
}

template <unsigned Dim, class Work>
bool kv_vec_aligned(const Work& job) {
    if constexpr (Dim == 0U) {
        return false;
    } else {
        constexpr unsigned kVecElems = (Dim == 64U) ? 2U : (Dim == 96U || Dim == 128U) ? 4U
                                     : (Dim == 192U || Dim == 256U) ? 8U : 16U;
        constexpr std::uintptr_t kAlignBytes = kVecElems >= 8U ? 16U : std::uintptr_t{kVecElems} * sizeof(__nv_bfloat16);
        if ((reinterpret_cast<std::uintptr_t>(job.in.k) % kAlignBytes) != 0U ||
            (reinterpret_cast<std::uintptr_t>(job.in.v) % kAlignBytes) != 0U)
            return false;
        if constexpr (std::is_same_v<Work, PositionJob>) {
            if (job.map.slot != nullptr && ((job.map.slot_stride * sizeof(__nv_bfloat16)) % kAlignBytes) != 0U)
                return false;
        }
        return true;
    }
}

template <unsigned Dim, class Work>
cudaError_t launch_global_fused(Work job, unsigned splits, cudaStream_t stream) {
    const auto& spec = job.plan.spec;
    const unsigned base_ctas = spec.rows * spec.kv_heads;
    const unsigned max_splits = std::min(splits, kMaxFusedSplits);
    unsigned num_splits = 1U;
    if (max_splits > 1U) {
        // Fit cleanly within full 2-CTA/SM occupancy waves on RTX PRO 6000 (188 SMs x 2 = 376 CTAs/wave)
        // using floor division so we never spill a tiny tail wave of 8 CTAs onto 184 idle SMs!
        const unsigned full_wave_splits = 376U / base_ctas;
        const unsigned two_wave_splits = 752U / base_ctas;
        if (splits > 2U || job.in.device_position != nullptr) {
            if (max_splits >= full_wave_splits && full_wave_splits >= 1U) {
                // For very long contexts with small base_ctas (or multi-row L2 reuse),
                // prefer 1 full wave (<= 376 CTAs) unless 2 full waves still have >= 512 keys/CTA.
                const unsigned keys_at_two = (two_wave_splits > 0U) ? (splits * kSplitKeys) / two_wave_splits : 0U;
                if (two_wave_splits <= max_splits && keys_at_two >= 512U && base_ctas >= 8U)
                    num_splits = two_wave_splits;
                else
                    num_splits = full_wave_splits;
            } else {
                num_splits = max_splits;
            }
            if (num_splits == 0U) num_splits = 1U;
        }
    }
    // Grid (rows, kv_heads, splits) co-schedules sibling rows on the same KV split for L2 reuse.
    const dim3 grid(spec.rows, spec.kv_heads, num_splits);
    const bool use_vec = kv_vec_aligned<Dim>(job);
    if (num_splits == 1U) {
        if constexpr (Dim != 0U) {
            if (use_vec) return launch_fused_vec_group<Dim, true>(job, 1U, grid, stream);
        }
        return ::strix::cuda_core::resident_tail::launch_step(
            fused_flash_decode_generic<true, Work>, grid, kSplitKeys, 0, stream, job, 1U);
    }
    cudaError_t status = cudaSuccess;
    if constexpr (Dim != 0U) {
        if (use_vec) status = launch_fused_vec_group<Dim, false>(job, num_splits, grid, stream);
        else status = ::strix::cuda_core::resident_tail::launch_step(
            fused_flash_decode_generic<false, Work>, grid, kSplitKeys, 0, stream, job, num_splits);
    } else {
        status = ::strix::cuda_core::resident_tail::launch_step(
            fused_flash_decode_generic<false, Work>, grid, kSplitKeys, 0, stream, job, num_splits);
    }
    if (status != cudaSuccess) return status;
    return ::strix::cuda_core::resident_tail::launch_step(
        merge_online_splits<Work>, dim3(spec.heads, spec.rows), kSplitKeys, 0, stream, job, num_splits);
}

template <unsigned Dim, class Work>
cudaError_t launch_global(Work job, unsigned splits, cudaStream_t stream) {
    if (fused_flash_decode_enabled()) return launch_global_fused<Dim>(job, splits, stream);
    return launch_global_legacy<Dim>(job, splits, stream);
}

// Prepared BF16 fallback for dimensions and views outside the native flash ABI.
// One warp owns a query/head; other lanes of the MMA row tile are masked.
// The 32-key absolute tile, paired denominator adds, MMA order and PV
// rounding match the incumbent Pad2 path. Splitting the walk would change P.
template <unsigned Dim>
struct FlashTile {
    static constexpr unsigned kStride = 2U * Dim + 32U;
    static constexpr unsigned vStride = 2U * Dim + 16U;
    static constexpr unsigned vOffset = kFlashKeys * kStride;
    static constexpr unsigned bytes = vOffset + kFlashKeys * vStride;
    static constexpr unsigned stages = Dim <= 256 ? 2U : 1U;

    __device__ static void load(unsigned char* dst, Job job, unsigned kv_head,
                                unsigned base, unsigned first_key, unsigned last_key) {
        constexpr unsigned pieces = Dim / 8U;
        for (unsigned i = threadIdx.x; i < kFlashKeys * pieces; i += blockDim.x) {
            const unsigned r = i / pieces, c = i % pieces;
            const unsigned key = min(max(base + r, first_key), last_key);
            const auto offset = job.kv_offset(kv_head, key, c * 8U);
            ptx_mem::cp_async16(dst + r * kStride + c * 16U, job.in.k + offset);
            ptx_mem::cp_async16(dst + vOffset + r * vStride + c * 16U, job.in.v + offset);
        }
        ptx_mem::cp_async_commit();
    }
};

__device__ __forceinline__ unsigned pack2(float lo, float hi) {
    unsigned bits;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bits) : "f"(hi), "f"(lo));
    return bits;
}

template <unsigned Dim>
__global__ void __launch_bounds__(128) online_flash(Job job, bool overlap) {
    ::strix::cuda_core::resident_tail::enter_if(overlap);
    using Tile = FlashTile<Dim>;
    extern __shared__ __align__(16) unsigned char smem[];
    const auto& spec = job.plan.spec;
    const unsigned first = job.first();
    if (first > spec.max_context - spec.rows) return;
    const unsigned head = blockIdx.x, row = blockIdx.y, kv_head = head / job.plan.group;
    const unsigned pos = first + row, last_key = first + spec.rows - 1U;
    const unsigned first_key = attn_core::mask::window_lo(first, spec.window);
    const unsigned lo = attn_core::mask::window_lo(pos, spec.window);
    const unsigned tile_start = first_key / kFlashKeys * kFlashKeys;
    const unsigned tiles = (last_key - tile_start) / kFlashKeys + 1U;
    constexpr float log2e = 1.4426950408889634F;
    constexpr float excluded = attn_core::mask::excluded_score;
    const float scale = spec.scale * log2e;
    const attn_core::RelativeBiasRows bias{job.in.relative_bias, spec.heads, spec.relative_extent};
    const unsigned lane = threadIdx.x & 31U, g = lane >> 2, q4 = lane & 3U;
    // Wide heads share the staged tile. Each warp repeats the same score
    // reduction and owns disjoint V columns in the original MMA order.
    constexpr unsigned width = Dim == 512U ? 128U : Dim;
    const unsigned col0 = (threadIdx.x >> 5U) * width;
    const bool active = col0 < Dim;
    // Retain the fixed MMA row and lane indices from the reference. Only
    // low row zero is live, so the two high-row probabilities stay zero.
    float m = excluded, denom = 0.0F;
    unsigned q[Dim / 16U][2];
    float acc[width / 8U][2]{};
    if (active) {
        if (g == 0 && spec.sinks) {
            m = job.in.sinks[job.row_head(row, head)] * log2e;
            denom = q4 == 0 ? 1.0F : 0.0F;
        }
        const float* query = job.query(row, head) + 4U * q4;
#pragma unroll
        for (unsigned k = 0; k < Dim / 16U; ++k) {
            const float* qk = query + 16U * k;
            q[k][0] = pack2(qk[0], qk[1]);
            q[k][1] = pack2(qk[2], qk[3]);
        }
    }
    if constexpr (Tile::stages == 2) Tile::load(smem, job, kv_head, tile_start, first_key, last_key);

    for (unsigned tile = 0; tile < tiles; ++tile) {
        const unsigned base = tile_start + tile * kFlashKeys;
        auto* stage = smem + (tile % Tile::stages) * Tile::bytes;
        if constexpr (Tile::stages == 2) {
            if (tile + 1U < tiles) {
                Tile::load(smem + ((tile + 1U) % Tile::stages) * Tile::bytes, job, kv_head,
                           base + kFlashKeys, first_key, last_key);
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                ptx_mem::cp_async_wait_all();
            }
        } else {
            Tile::load(stage, job, kv_head, base, first_key, last_key);
            ptx_mem::cp_async_wait_all();
        }
        __syncthreads();
        if (active) {
            float score[4][4]{};
#pragma unroll
            for (unsigned k = 0; k < Dim / 16U; ++k) {
#pragma unroll
                for (unsigned nt = 0; nt < 4U; ++nt) {
                    const uint2 b = *reinterpret_cast<const uint2*>(
                        stage + (8U * nt + g) * Tile::kStride + 32U * k + 8U * q4);
                    ptx::mma_bf16(score[nt], q[k][0], q[k][0], q[k][1], q[k][1], b.x, b.y);
                }
            }
            float mx = excluded;
#pragma unroll
            for (unsigned nt = 0; nt < 4U; ++nt) {
#pragma unroll
                for (unsigned j = 0; j < 2U; ++j) {
                    const unsigned key = base + 8U * nt + 2U * q4 + j;
                    if (g == 0 && attn_core::mask::causal_ok(key, pos, lo)) {
                        float v = score[nt][j] * scale;
                        v += bias.score_bias(row, head, pos, key) * log2e;
                        score[nt][j] = v;
                    } else {
                        score[nt][j] = excluded;
                    }
                }
                mx = fmaxf(mx, fmaxf(score[nt][0], score[nt][1]));
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, 2));
            const float next = fmaxf(m, mx);
            const float safe_next = next == excluded ? 0.0F : next;
            const float alpha = exp2f(m - safe_next);
            m = next;
            denom *= alpha;
#pragma unroll
            for (unsigned i = 0; i < width / 8U; ++i) {
                acc[i][0] *= alpha;
                acc[i][1] *= alpha;
            }
            unsigned probability[4];
#pragma unroll
            for (unsigned nt = 0; nt < 4U; ++nt) {
                const float pa = exp2f(score[nt][0] - safe_next), pb = exp2f(score[nt][1] - safe_next);
                denom += pa + pb;
                probability[nt] = pack2(pa, pb);
            }
#pragma unroll
            for (unsigned j = 0; j < 2U; ++j) {
                const unsigned key = 16U * j + ((lane >> 3) & 1U) * 8U + (lane & 7U);
#pragma unroll
                for (unsigned d = 0; d < width / 16U; ++d) {
                    unsigned b[4];
                    const unsigned col = col0 + 8U * (2U * d + (lane >> 4));
                    ptx::ldsm_x4_trans(b, stage + Tile::vOffset + key * Tile::vStride + 2U * col);
#pragma unroll
                    for (unsigned half = 0; half < 2U; ++half) {
                        auto& low = acc[2U * d + half];
                        float tile_acc[4]{low[0], low[1], 0.0F, 0.0F};
                        ptx::mma_bf16(tile_acc, probability[2U * j], 0, probability[2U * j + 1U], 0,
                                      b[2U * half], b[2U * half + 1U]);
                        low[0] = tile_acc[0];
                        low[1] = tile_acc[1];
                    }
                }
            }
        }
        __syncthreads();
    }
    if (active) {
        denom += __shfl_xor_sync(0xffffffffU, denom, 1);
        denom += __shfl_xor_sync(0xffffffffU, denom, 2);
        if (g == 0) {
            const float inv = 1.0F / denom;
#pragma unroll
            for (unsigned i = 0; i < width / 8U; ++i) {
                const unsigned d = col0 + 8U * i + 2U * q4;
                job.store(row, head, d, acc[i][0] * inv);
                job.store(row, head, d + 1U, acc[i][1] * inv);
            }
        }
    }
}

template <unsigned Dim>
cudaError_t launch(Job job, cudaStream_t stream) {
    const auto& spec = job.plan.spec;
    if constexpr (Dim != 0) {
        if (spec.order == DecodeOrder::online_bf16) {
            constexpr unsigned bytes = FlashTile<Dim>::stages * FlashTile<Dim>::bytes;
            if constexpr (bytes > 48U * 1024U) {
                if (auto status = cudaFuncSetAttribute(online_flash<Dim>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, bytes); status != cudaSuccess) return status;
            }
            return ::strix::cuda_core::resident_tail::launch_step(online_flash<Dim>, dim3(spec.heads, spec.rows), 128, bytes, stream, job);
        }
    }
    const unsigned splits = job.in.device_position ? job.plan.splits :
        (job.in.first_position + spec.rows + kSplitKeys - 1U) / kSplitKeys;
    return launch_global<Dim>(job, splits, stream);
}

// The compiled members of head_shapes::kDecodeDimClasses, the list the plan's dim_class is drawn from.
template <std::size_t... I>
cudaError_t launch_dim_class(std::uint32_t dim_class, const Job& job, cudaStream_t stream, std::index_sequence<I...>) {
    namespace hs = ::strix::attn::head_shapes;
    cudaError_t status = cudaSuccess;
    const bool member = ((dim_class == hs::kDecodeDimClasses[I] &&
                          (status = launch<hs::kDecodeDimClasses[I]>(job, stream), true)) || ...);
    return member ? status : launch<0>(job, stream);
}

}  // namespace

cudaError_t decode(const DecodePlan& plan, const DecodeInput& in, float* out,
                   float* scratch, std::size_t scratch_floats, cudaStream_t stream) {
    const auto& spec = plan.spec;
    const auto aligned = [](const void* ptr) { return (reinterpret_cast<std::uintptr_t>(ptr) & 15U) == 0; };
    const bool mapped = in.row_map.pos || in.row_map.slot || in.row_map.self;
    const bool strided = in.q_view.n || in.gate_view.n;
    const bool separate_gate = spec.gate == OutputGate::sigmoid_bf16 ||
                               spec.gate == OutputGate::sigmoid_strided;
    if (!in.q || !in.k || !in.v || !out || in.q == out ||
        (separate_gate && (!in.gate || in.gate == out)) ||
        (spec.sinks && !in.sinks) || (spec.relative_extent != 0 && !in.relative_bias) ||
        (plan.scratch_floats != 0 && (!scratch || scratch_floats < plan.scratch_floats)) ||
        (!in.row_map.pos && !in.device_position && in.first_position > spec.max_context - spec.rows) ||
        ((spec.order == DecodeOrder::online_bf16 || spec.head_dim == kNativeSplitHeadDim ||
          spec.head_dim == kLaneVectorDim) &&
            (!aligned(in.k) || !aligned(in.v)))) return cudaErrorInvalidValue;

    const cuda_core::AttentionDims dims{spec.heads, spec.kv_heads, spec.head_dim, spec.scale, spec.cache_slots};
    const detail::PlanPosition position{in.device_position, in.first_position, spec.max_context - spec.rows};
    if (uses_native_split(spec, kNativeSplitHeadDim)) {
        const bool interleaved = spec.gate == OutputGate::sigmoid_interleaved;
        const auto stride = spec.head_dim * (interleaved ? 2U : 1U);
        const cuda_core::GroupedView packed{spec.rows, spec.heads, spec.head_dim};
        const cuda_core::GroupedView q_view = in.q_view.n ? in.q_view :
            cuda_core::GroupedView{spec.rows, spec.heads, spec.head_dim, spec.heads * stride, stride};
        const cuda_core::GroupedView gate_view = interleaved ? q_view : (in.gate_view.n ? in.gate_view : packed);
        const auto valid_view = [&](const cuda_core::GroupedView& view) {
            return view.n == spec.head_dim && view.rows >= spec.rows && view.groups == spec.heads;
        };
        if (!valid_view(q_view) || (separate_gate && !valid_view(gate_view))) return cudaErrorInvalidValue;
        const float* gate = interleaved ? in.q + spec.head_dim : (separate_gate ? in.gate : nullptr);
        if (spec.order == DecodeOrder::online_e4m3) {
            if (!in.shadow || !in.shadow->k8 || !in.shadow->ks || !in.shadow->v8t || !in.shadow->vs ||
                (!in.device_position && !in.row_map.pos) || !aligned(in.q) ||
                q_view.rs() % 4U != 0 || q_view.gs() % 4U != 0) return cudaErrorInvalidValue;
            return cuda_core::attention_decode_kv(dims, in.q, q_view, gate, gate_view, in.k, in.v, in.shadow,
                                                   in.device_position, spec.rows, out, scratch, stream, in.row_map);
        }
        if (in.shadow) return cudaErrorInvalidValue;
        return detail::decode_split(dims, in.q, q_view, gate, gate_view, in.k, in.v, position, spec.rows,
                                    out, scratch, stream, in.row_map);
    }
    if (mapped || strided || in.shadow || spec.order == DecodeOrder::online_e4m3 ||
        spec.gate == OutputGate::sigmoid_strided) return cudaErrorInvalidValue;
    if (spec.order == DecodeOrder::online_bf16 && spec.head_dim == ::strix::attn::head_shapes::kPreparedHeadDim) {
        const cuda_core::PreparedBf16Flash prepared{
            in.relative_bias, spec.sinks ? in.sinks : nullptr, spec.relative_extent, spec.window,
            spec.layout == KvLayout::ring};
        const auto first = in.device_position ? 0U : in.first_position;
        if (cuda_core::can_launch_prepared_bf16_flash(dims, prepared, in.q, in.k, in.v, first,
                                                       spec.rows, out, cuda_core::FlashPipe::pad2)) {
            return detail::decode_prepared(dims, prepared, in.q, in.k, in.v, position,
                                           spec.rows, separate_gate ? in.gate : nullptr, out, stream);
        }
    }
    const Job job{plan, {in.q, in.k, in.v, in.relative_bias, in.sinks, in.gate,
                         in.first_position, in.device_position}, out, scratch};
    return launch_dim_class(plan.dim_class, job, stream,
                            std::make_index_sequence<std::size(::strix::attn::head_shapes::kDecodeDimClasses)>{});
}

cudaError_t decode_position_split(const DecodePlan& plan, const DecodeInput& in, float* out,
                                  float* scratch, std::size_t scratch_floats, cudaStream_t stream) {
    const auto& spec = plan.spec;
    const auto& map = in.row_map;
    const auto plane = std::size_t{spec.cache_slots} * spec.kv_heads * spec.head_dim;
    if (spec.order != DecodeOrder::global_max || spec.gate != OutputGate::none ||
        in.shadow || in.q_view.n || in.gate_view.n || !in.q || !in.k || !in.v ||
        !out || in.q == out || !scratch || scratch_floats < plan.scratch_floats ||
        (map.slot && map.slot_stride < plane) ||
        (!map.pos && !in.device_position && in.first_position > spec.max_context - spec.rows))
        return cudaErrorInvalidValue;

    if (spec.head_dim == kLaneVectorDim &&
        ((reinterpret_cast<std::uintptr_t>(in.k) | reinterpret_cast<std::uintptr_t>(in.v)) % 16U != 0 ||
         (map.slot && map.slot_stride % 8U != 0))) return cudaErrorInvalidValue;

    const attn_core::PositionSplitPlan geometry{spec.max_context, spec.window};
    const PositionJob job{{plan, {in.q, in.k, in.v, nullptr, nullptr, nullptr,
                                 in.first_position, in.device_position}, out, scratch}, geometry, map};
    const unsigned splits = map.pos || in.device_position ? geometry.split_count() :
        attn_core::position_split(in.first_position + spec.rows - 1U) + 1U;
    if (fused_flash_decode_enabled()) {
        namespace hs = ::strix::attn::head_shapes;
        cudaError_t status = cudaSuccess;
        const bool member = [&]<std::size_t... I>(std::index_sequence<I...>) {
            return ((plan.dim_class == hs::kDecodeDimClasses[I] &&
                     (status = launch_global_fused<hs::kDecodeDimClasses[I]>(job, splits, stream), true)) || ...);
        }(std::make_index_sequence<std::size(hs::kDecodeDimClasses)>{});
        return member ? status : launch_global_fused<0>(job, splits, stream);
    }
    if (spec.head_dim == kLaneVectorDim) return launch_global<kLaneVectorDim>(job, splits, stream);
    return launch_global<0>(job, splits, stream);
}

}  // namespace strix::cuda::core::attn
