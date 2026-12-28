// GQA decode attention over a BF16 KV cache, rows 1..32 with causal masking inside the window. See attention.hpp.
// Three kernels (scores, values, combine) parallel over position chunks; the reduction order is defined per 256-position chunk.
#include "strix/device/decode_geometry.hpp"
#include "attn_decode.cuh"
#include <cuda_fp16.h>
#include <type_traits>
#include "attn_core/prepared_step.hpp"
#include "attn_lanes.cuh"
#include "lowprec/kv_q_pack_head.cuh"
#include "attn_core/decode_lane_tile.hpp"
#include "attn_core/paged_prepared_kv.hpp"
#include "strix/attn/kv_grouped_rows.hpp"
#include "strix/session/kv_pages.hpp"
#include "strix/lever.hpp"
#include "strix/env_flags.hpp"

#include <atomic>
#include <limits>
#include <mutex>
#include <string>

#include "common.cuh"
#include "norms/row_math.cuh"
#include "resident_tail.cuh"
#include "prepared_kv_write.cuh"
#include "attn_core/masks.hpp"
#include "attn_core/prepared_gqa_attention.hpp"
#include "core/byte_range.hpp"
#include "core/dense_row_plan.hpp"
#include "strix/cuda_core/attention_row_walk.hpp"
#include "strix/cuda_core/attention_score_reduce.hpp"

namespace strix::cuda_core {
namespace {

bool verify_graph_invariants() {
    static const bool on = strix::envcfg::flag("STRIX_VERIFY_GRAPH_INVARIANTS", false);
    return on;
}


constexpr std::uint32_t CH = kAttnChunk;  // 256 positions per chunk
constexpr int D = static_cast<int>(::strix::attn::head_shapes::kNativeHeadDim);  // the native-path users' width
static_assert(attn_group_width(::strix::attn::head_shapes::kNativeGroupCapacity) ==
              ::strix::attn::head_shapes::kNativeGroupCapacity, "the native group capacity is a compiled bucket");
using cuda::core::attn::detail::PlanPosition;

__device__ __forceinline__ std::uint32_t first_position(const std::uint32_t* position) { return *position; }
__device__ __forceinline__ std::uint32_t first_position(PlanPosition position) {
    return position.device ? *position.device : position.host;
}

__device__ __forceinline__ bool valid_position(const std::uint32_t*, const RowMap&) { return true; }
__device__ __forceinline__ bool valid_position(PlanPosition position, const RowMap& rm) {
    return rm.pos || first_position(position) <= position.last_start;
}
// Longest row walk per kernel. Scores keep a running max per (row of the walk, warp, head) in shared memory (12 x 8 x 8
// FP32 = 3 KiB) and re-read q of a row (L1) when a warp switches rows. Values keep the weights of every (row, head) pair of
// the walk for the whole chunk in shared memory, transposed [position][pair] (256 x 36 FP32 = 36 KiB), and one accumulator
// per pair per thread: a values walk takes value_walk_rows(GT) rows (attention_row_walk.hpp). A kernel runs GT =
// attn_group_width(heads / kv_heads) query heads of a kv head as independent chains; heads past G compute on zero q /
// unused weights and are never stored.
constexpr std::uint32_t kScoreWalkRows = 12;
constexpr std::uint32_t kValuePairs = kValueWalkPairs;
// Loads in flight per warp (scores: K rows of positions p, p+8, ...) and per thread (values: V elements, double-buffered).
constexpr int kScoreBatch = 8;
constexpr int kValueBatch = 16;
template <int GT>
constexpr std::uint32_t kValueWalk = value_walk_rows(static_cast<std::uint32_t>(GT));

// Cache placement is a store policy. The append entry points retain their
// stream dependencies and row-walk schedules.
template <bool SlotMajor, bool SELF = false, class Operand = __nv_bfloat16>
__device__ __forceinline__ void store_kv_head(AttentionDims d, const float* k, const float* v, Operand* kc,
                                             Operand* vc, std::uint32_t r, std::uint32_t h,
                                             std::uint32_t pos, const RowMap& rm, bool wrapped) {
    const std::size_t src = (static_cast<std::size_t>(r) * d.kv_heads + h) * d.head_dim;
    std::size_t dst;
    if constexpr (SlotMajor) {
        const auto slot = wrapped ? pos % d.max_positions : pos;
        dst = (std::size_t{slot} * d.kv_heads + h) * d.head_dim;
    } else {
        const std::size_t so = rm.slot ? rm.slot[r] * rm.slot_stride : 0;
        const std::uint32_t at = SELF ? rm.self[r] : pos;  // token-tree leaf cache index
        dst = so + (static_cast<std::size_t>(h) * d.max_positions + at) * d.head_dim;
    }
    for (std::uint32_t i = threadIdx.x; i < d.head_dim; i += blockDim.x) {
        if constexpr (std::is_same_v<Operand, __half>) {
            kc[dst + i] = __float2half_rn(k[src + i]);
            vc[dst + i] = __float2half_rn(v[src + i]);
        } else {
            kc[dst + i] = __float2bfloat16_rn(k[src + i]);
            vc[dst + i] = __float2bfloat16_rn(v[src + i]);
        }
    }
}

template <bool SELF>
__global__ void kv_store_kernel(AttentionDims d, const float* k, const float* v, __nv_bfloat16* kc, __nv_bfloat16* vc,
                                const std::uint32_t* pos0p, RowMap rm) {
    pdl_trigger();
    pdl_wait();
    const std::uint32_t r = blockIdx.y, h = blockIdx.x;
    const std::uint32_t pos = rm.pos ? rm.pos[r] : *pos0p + r;
    store_kv_head<false, SELF>(d, k, v, kc, vc, r, h, pos, rm, false);
}

__global__ void kv_store_prepared_kernel(AttentionDims d, const float* k, const float* v, __nv_bfloat16* kc,
                                         __nv_bfloat16* vc, std::uint32_t pos0, std::uint32_t rows, bool wrapped, bool overlap) {
    resident_tail::enter_if(overlap);
    const std::uint32_t head = blockIdx.x;
    for (std::uint32_t row = blockIdx.y; row < rows; row += gridDim.y) {
        store_kv_head<true>(d, k, v, kc, vc, row, head, pos0 + row, {}, wrapped);
    }
}

__global__ void kv_store_prepared_step_kernel(AttentionDims d, const float* k, const float* v,
                                              __nv_bfloat16* kc, __nv_bfloat16* vc,
                                              const std::uint32_t* position, bool wrapped, bool overlap) {
    resident_tail::enter_if(overlap);
    store_kv_head<true>(d, k, v, kc, vc, 0U, blockIdx.x, *position, {}, wrapped);
}

__global__ void kv_store_prepared_block_kernel(AttentionDims d, const float* k, const float* v,
                                               __nv_bfloat16* kc, __nv_bfloat16* vc,
                                               const std::uint32_t* position, std::uint32_t rows,
                                               bool wrapped, std::uint32_t window, bool row_window, unsigned* failure, bool overlap) {
    resident_tail::enter_if(overlap);
    const auto first = *position;
    constexpr std::uint32_t limit = UINT32_MAX - 65535U;
    if (first > limit - rows) {
        if (failure && blockIdx.x == 0U && blockIdx.y == 0U && threadIdx.x == 0U) atomicOr(failure, 1U);
        return;
    }
    const auto keys = attn_core::mask::block_tile_range(first, rows, window, row_window);
    if (wrapped ? keys.end - keys.begin > d.max_positions : keys.end > d.max_positions) {
        if (failure && blockIdx.x == 0U && blockIdx.y == 0U && threadIdx.x == 0U) atomicOr(failure, 1U);
        return;
    }
    for (auto row = blockIdx.y; row < rows; row += gridDim.y)
        store_kv_head<true>(d, k, v, kc, vc, row, blockIdx.x, first + row, {}, wrapped);
}

template <unsigned Rows, class Operand>
__global__ void kv_store_prepared_step_rows(const attn_core::PreparedStepKv args, bool overlap) {
    resident_tail::enter_if(overlap);
    const unsigned row = blockIdx.y;
    if (row >= Rows || !exec::step_row_valid(*args.step, row)) return;
    const auto& step = args.step->row[row];
    const auto* keys = args.cache.keys.slots.entry(step.slot);
    const auto* values = args.cache.values.slots.entry(step.slot);
    using core::decode_state::accepts;
    if (!accepts(keys, step.position) || !accepts(values, step.position) || keys->frontier != values->frontier) return;

    const AttentionDims dims{args.kv_heads, args.kv_heads, args.width, 0.0F, Rows};
    store_kv_head<true>(dims, args.keys, args.values,
        reinterpret_cast<Operand*>(args.cache.pending_keys),
        reinterpret_cast<Operand*>(args.cache.pending_values), row, blockIdx.x, row, {}, false);
}

struct Scratch {
    float* scores;  // [rows][heads][max_positions]
    float* cmax;    // [rows][heads][maxchunks]
    float* dpart;   // [rows][heads][maxchunks]
    float* part;    // [rows][heads][maxchunks][D]
};
__host__ __device__ inline Scratch carve(float* base, const AttentionDims& d, std::uint32_t rows) {
    const std::size_t rh = static_cast<std::size_t>(rows) * d.heads, mc = attn_max_chunks(d);
    Scratch s;
    s.scores = base;
    s.cmax = s.scores + rh * d.max_positions;
    s.dpart = s.cmax + rh * mc;
    s.part = s.dpart + rh * mc;
    return s;
}


// Rows of the launch, read once per block. s_len[r] = positions attended by row r. A walk = rows r0 .. r0 + n - 1 of one
// cache slot (rows_per_walk of the active chunk count, never across a slot: attention_row_walk.hpp); s_walk[k] = first
// row of walk k in ascending order, s_walk[nwalks] = rows. Block-synchronised.
// SELF (token tree, RowMap::self): a leaf row (own K/V index off its position) starts a walk and the row after it starts
// the next one, so a leaf always walks alone (n == 1) and a shared walk never holds a leaf: the K/V row a walk loads at a
// position is then the right key for every row of the walk, and the kernels read a lone leaf's own key from rm.self.
template <bool SELF>
__device__ __forceinline__ std::uint32_t leaf_walk_starts(const RowMap& rm, std::uint32_t lane, std::uint32_t rows, std::uint32_t len) {
    if constexpr (SELF) {
        const std::uint32_t lv = __ballot_sync(0xffffffffu, lane < rows && rm.self[lane] != len - 1);
        return lv | (lv << 1);
    } else {
        return 0u;
    }
}
struct RowSet {
    std::uint32_t nwalks = 0, active = 0;  // active = chunks of the longest row
};
template <bool SELF, class Position>
__device__ __forceinline__ RowSet row_set(Position pos0p, std::uint32_t rows, const RowMap& rm, const RowWalk& rw,
                                          std::uint32_t* s_len, std::uint32_t* s_walk) {
    const std::uint32_t lane = threadIdx.x & 31;
    std::uint32_t len = 0, slot = 0;
    if (lane < rows) {
        len = (rm.pos ? rm.pos[lane] : first_position(pos0p) + lane) + 1;
        slot = rm.slot ? rm.slot[lane] : 0u;
    }
    const std::uint32_t longest = __reduce_max_sync(0xffffffffu, len);
    const std::uint32_t active = (longest + CH - 1) / CH;
    const std::uint32_t per = rows_per_walk(rw, active);
    const std::uint32_t prev = __shfl_up_sync(0xffffffffu, slot, 1);
    const std::uint32_t starts = __ballot_sync(0xffffffffu, lane == 0 || slot != prev)  // first row of each cache slot
                                 | leaf_walk_starts<SELF>(rm, lane, rows, len);
    const std::uint32_t slot_start = 31u - static_cast<std::uint32_t>(__clz(static_cast<int>(starts & ((2u << lane) - 1u))));
    const std::uint32_t leads = __ballot_sync(0xffffffffu, lane < rows && walk_start(lane, slot_start, per));
    const std::uint32_t nwalks = static_cast<std::uint32_t>(__popc(static_cast<int>(leads)));
    if (threadIdx.x < 32) {
        if (lane < rows) s_len[lane] = len;
        if ((leads >> lane) & 1u) s_walk[__popc(static_cast<int>(leads & ((1u << lane) - 1u)))] = lane;
        if (lane == 0) s_walk[nwalks] = rows;
    }
    __syncthreads();
    RowSet rs;
    rs.nwalks = nwalks;
    rs.active = active;
    return rs;
}

// Work item = (chunk, kv head, walk). Shared walks (rw.adjacent = 1): items in a persistent loop over a grid of at most
// two resident waves, walk fastest, then kv head, then chunk, so the walks of one chunk run next to each other (a
// repeated K/V line is an L2 hit) and no block is launched without work. One row per block (rw.adjacent = 0): the grid
// (max chunks, kv heads, rows) of the one-row form, one item per block.
struct Walk {
    std::uint32_t chunk = 0, kvh = 0, r0 = 0, n = 0, lmax = 0;  // lmax = longest row of the walk
};
__device__ __forceinline__ std::uint32_t item_count(const RowWalk& rw, const RowSet& rs, std::uint32_t kv_heads) {
    return rw.adjacent ? rs.active * kv_heads * rs.nwalks : 1u;
}
__device__ __forceinline__ Walk item_walk(std::uint32_t item, const RowWalk& rw, const RowSet& rs, std::uint32_t kv_heads,
                                          const std::uint32_t* s_len, const std::uint32_t* s_walk) {
    Walk wk;
    std::uint32_t k = blockIdx.z;
    if (rw.adjacent) {
        const RowWalkItem ri = row_walk_item(item, rs.nwalks, kv_heads);
        k = ri.walk;
        wk.kvh = ri.kv_head;
        wk.chunk = ri.chunk;
    } else {
        wk.chunk = blockIdx.x;
        wk.kvh = blockIdx.y;
    }
    wk.r0 = s_walk[k];
    const std::uint32_t next = s_walk[k + 1];
    wk.n = next - wk.r0;
    for (std::uint32_t r = wk.r0; r < next; ++r) wk.lmax = max(wk.lmax, s_len[r]);
    return wk;
}

// Phase A: item = (chunk, kv head, rows r0 .. r0 + n - 1); warp w handles positions base + w + 8 i for the G query heads
// of the group and every row of the walk (a K row is loaded once per walk). dot: lane owns 8 consecutive dims
// (sequential), xor butterfly 16..1; score = fl(dot) * scale. The GT heads run as independent chains (same per-head
// operations and order). Per (row, head) a warp takes its positions in the same ascending order with the same running max
// as the one-row form; between load batches the running max of (row, warp) waits in shared memory and q of the next row is
// re-read (L1). The butterfly runs as the transposed halving over P positions (attention_score_reduce.hpp, same bits);
// the lane that ends with a dot stores it (one store per (head, position)).
template <int GT>
using ScorePair = score_reduce::ScoreMap<GT, score_reduce::score_positions(GT)>;
// mx[g] = fmaxf(mx[g], max of head g's slot over the step positions), read from the slot's fold lane (compile-time lane / slot).
template <int GT, int G0 = 0>
__device__ __forceinline__ void fold_heads(float (&mx)[GT], const float (&smx)[ScorePair<GT>::C]) {
    if constexpr (G0 < GT) {
        constexpr int slot = ScorePair<GT>::fold_slot(G0);
        constexpr std::uint32_t src = ScorePair<GT>::fold_lane(G0);
        static_assert(slot >= 0 && src < 32u, "every head has a fold source");
        mx[G0] = fmaxf(mx[G0], __shfl_sync(0xffffffffu, smx[slot], static_cast<int>(src)));
        fold_heads<GT, G0 + 1>(mx, smx);
    }
}
__device__ __forceinline__ float score_xor(float x, std::uint32_t off) { return __shfl_xor_sync(0xffffffffu, x, static_cast<int>(off)); }
__device__ __forceinline__ float score_add(float a, float b) { return __fadd_rn(a, b); }
template <int GT, bool SELF, class Position>
__global__ void __launch_bounds__(256, 2) attn_scores_kernel(AttentionDims d, const float* q, GroupedView qv, const __nv_bfloat16* kc,
                                                          Position pos0p, std::uint32_t rows, Scratch sc, RowMap rm,
                                                          RowWalk rw, std::uint32_t qvec) {
    pdl_trigger();
    pdl_wait();
    if (!valid_position(pos0p, rm)) return;
    __shared__ std::uint32_t s_len[kMaxShortRows], s_walk[kMaxShortRows + 1];
    __shared__ float wm[kScoreWalkRows][8][GT];  // running max per (row of the walk, warp, head)
    // Loads of kScoreBatch positions (p, p+8, ...) are issued together and the next batch is issued before the current one
    // is computed, so a warp waits for memory about once per batch. The batch is staged in shared memory (each lane reads
    // back only its own slots) so the position loop stays rolled.
    __shared__ uint4 kst[kScoreBatch][8][32];
    const RowSet rs = row_set<SELF>(pos0p, rows, rm, rw, s_len, s_walk);
    const std::uint32_t G = d.heads / d.kv_heads, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const std::uint32_t mc = attn_max_chunks(d), items = item_count(rw, rs, d.kv_heads);
    const float scale = d.scale;
    const std::size_t qrs = qv.rs(), qgs = qv.gs(), mp = d.max_positions;
    using PM = ScorePair<GT>;
    constexpr int P = score_reduce::score_positions(GT);  // positions per reduction step
    static_assert(kScoreBatch % P == 0, "a batch holds whole steps");
    // this lane's dots after the halving: position pq of the pair, head hs[i] of slot i; store_lane = replica representative
    const std::uint32_t pq = PM::position(lane);
    const bool store_lane = (lane & score_reduce::replica_mask(PM::N)) == 0u;
    std::uint32_t hs[PM::C];
#pragma unroll
    for (int i = 0; i < PM::C; ++i) hs[i] = PM::head(lane, i);
    for (std::uint32_t it = rw.adjacent ? blockIdx.x : 0u; it < items; it += rw.adjacent ? gridDim.x : 1u) {
        const Walk wk = item_walk(it, rw, rs, d.kv_heads, s_len, s_walk);
        const std::uint32_t base = wk.chunk * CH, kvh = wk.kvh, chunk = wk.chunk;
        if (base >= wk.lmax) continue;  // block-uniform
        const __nv_bfloat16* kb = kc + (rm.slot ? rm.slot[wk.r0] * rm.slot_stride : 0) + static_cast<std::size_t>(kvh) * mp * D + lane * 8;
        // SELF: a one-row walk reads its own key (position len - 1) at rm.self[r0] (a token-tree leaf's K/V index; a chain
        // row's index is its position); kp() is the identity otherwise.
        const std::uint32_t own_p = SELF && wk.n == 1u ? s_len[wk.r0] - 1u : 0xffffffffu, own = SELF ? rm.self[wk.r0] : 0u;
        const auto kp = [&](std::uint32_t p) { return SELF && p == own_p ? own : p; };
        for (std::uint32_t i = lane; i < wk.n * GT; i += 32u) wm[i / GT][w][i % GT] = __int_as_float(0xff800000);
        __syncwarp();
        float qr[GT][8], mx[GT];
        std::uint32_t cur = wk.n;  // row of the walk whose q and running max are in registers (none yet)
        float* srow = nullptr;     // scores of row cur, head kvh * G
        const std::uint32_t endw = min(wk.lmax, base + CH);
        uint4 u[kScoreBatch];
#pragma unroll
        for (int b = 0; b < kScoreBatch; ++b) {
            const std::uint32_t p = base + w + 8u * static_cast<std::uint32_t>(b);
            u[b] = p < endw ? __ldg(reinterpret_cast<const uint4*>(kb + static_cast<std::size_t>(kp(p)) * D)) : make_uint4(0, 0, 0, 0);
        }
        for (std::uint32_t p0 = base + w; p0 < endw; p0 += 8u * kScoreBatch) {
#pragma unroll
            for (int b = 0; b < kScoreBatch; ++b) kst[b][w][lane] = u[b];
            const std::uint32_t p1 = p0 + 8u * kScoreBatch;
#pragma unroll
            for (int b = 0; b < kScoreBatch; ++b) {
                const std::uint32_t p = p1 + 8u * static_cast<std::uint32_t>(b);
                u[b] = p < endw ? __ldg(reinterpret_cast<const uint4*>(kb + static_cast<std::size_t>(kp(p)) * D)) : make_uint4(0, 0, 0, 0);
            }
#pragma unroll 1
            for (std::uint32_t j = 0; j < wk.n; ++j) {
                const std::uint32_t r = wk.r0 + j, end = min(s_len[r], base + CH);
                if (p0 >= end) continue;  // warp-uniform
                if (j != cur) {
                    if (cur < wk.n) {
#pragma unroll
                        for (int g = 0; g < GT; ++g) wm[cur][w][g] = mx[g];
                    }
                    const float* qp = q + static_cast<std::size_t>(r) * qrs + static_cast<std::size_t>(kvh) * G * qgs + lane * 8;
#pragma unroll
                    for (int g = 0; g < GT; ++g) {
                        if (static_cast<std::uint32_t>(g) < G) {
                            const float* qg = qp + static_cast<std::size_t>(g) * qgs;
                            if (qvec) {
                                const float4 a = *reinterpret_cast<const float4*>(qg), c = *reinterpret_cast<const float4*>(qg + 4);
                                qr[g][0] = a.x; qr[g][1] = a.y; qr[g][2] = a.z; qr[g][3] = a.w;
                                qr[g][4] = c.x; qr[g][5] = c.y; qr[g][6] = c.z; qr[g][7] = c.w;
                            } else {
#pragma unroll
                                for (int k = 0; k < 8; ++k) qr[g][k] = qg[k];
                            }
                        } else {
#pragma unroll
                            for (int k = 0; k < 8; ++k) qr[g][k] = 0.0f;
                        }
                    }
#pragma unroll
                    for (int g = 0; g < GT; ++g) mx[g] = wm[j][w][g];
                    cur = j;
                    srow = sc.scores + (static_cast<std::size_t>(r) * d.heads + static_cast<std::size_t>(kvh) * G) * mp;
                }
                // P positions per step (score_positions: 2 for GT <= 6, 1 for GT 8): the P GT dots (position q, head g;
                // index q * GT + g) go through the transposed butterfly halving (attention_score_reduce.hpp): each dot keeps
                // the contract's butterfly tree, so the same bits, with 1.1-1.5 shuffles per dot instead of 5. A lane then holds
                // PM::C complete dots (position pq, heads hs[i]); one lane per replica group stores them and keeps a running
                // max per slot, folded into the per-head max once per row and batch (fmaxf over the same scores).
                float smx[PM::C];
#pragma unroll
                for (int i = 0; i < PM::C; ++i) smx[i] = __int_as_float(0xff800000);
#pragma unroll 1
                for (std::uint32_t b = 0; b < static_cast<std::uint32_t>(kScoreBatch); b += static_cast<std::uint32_t>(P)) {
                    if (p0 + 8u * b >= end) break;  // warp-uniform
                    float dot[PM::N];
#pragma unroll
                    for (int q2 = 0; q2 < P; ++q2) {
                        const uint4 k4 = kst[b + static_cast<std::uint32_t>(q2)][w][lane];
                        const float kf[8] = {bf16_lo(k4.x), bf16_hi(k4.x), bf16_lo(k4.y), bf16_hi(k4.y),
                                             bf16_lo(k4.z), bf16_hi(k4.z), bf16_lo(k4.w), bf16_hi(k4.w)};
#pragma unroll
                        for (int g = 0; g < GT; ++g) dot[q2 * GT + g] = 0.0f;
#pragma unroll
                        for (int k = 0; k < 8; ++k)
#pragma unroll
                            for (int g = 0; g < GT; ++g)
                                dot[q2 * GT + g] = __fadd_rn(dot[q2 * GT + g], __fmul_rn(qr[g][k], kf[k]));
                    }
                    score_reduce::reduce<PM::N>(dot, lane, score_xor, score_add);
                    const std::uint32_t p = p0 + 8u * (b + pq);
#pragma unroll
                    for (int i = 0; i < PM::C; ++i) {
                        const float s = __fmul_rn(dot[i], scale);
                        if (p < end && hs[i] < G) {
                            smx[i] = fmaxf(smx[i], s);
                            if (store_lane) srow[static_cast<std::size_t>(hs[i]) * mp + p] = s;
                        }
                    }
                }
                if constexpr (P == 2) {  // the two positions of a slot sit in lanes l and l ^ 16
#pragma unroll
                    for (int i = 0; i < PM::C; ++i) smx[i] = fmaxf(smx[i], __shfl_xor_sync(0xffffffffu, smx[i], 16));
                }
                fold_heads<GT>(mx, smx);
            }
        }
        if (cur < wk.n) {
#pragma unroll
            for (int g = 0; g < GT; ++g) wm[cur][w][g] = mx[g];
        }
        __syncthreads();
        for (std::uint32_t i = threadIdx.x; i < wk.n * G; i += blockDim.x) {
            const std::uint32_t j = i / G, g = i - j * G, r = wk.r0 + j;
            if (base >= s_len[r]) continue;  // the row ends before this chunk: nothing written (as the one-row form)
            float m = wm[j][0][g];
            for (int k = 1; k < 8; ++k) m = fmaxf(m, wm[j][k][g]);
            sc.cmax[(static_cast<std::size_t>(r) * d.heads + kvh * G + g) * mc + chunk] = m;
        }
        __syncthreads();  // wm of the next item
    }
}

// Phase C accumulation of a walk of n <= NR rows: thread t = output dim; acc[j][g] = sum over i ascending below lim[j] (the
// row's positions in this chunk) of fl(e[j][g][i] * v[i][t]), rounded mul then add, as the one-row form. The weights of
// position i for every pair of the walk are one row es[i][.] read as 128-bit broadcasts. V in batches of kValueBatch
// positions: the next batch is issued before the current one is accumulated; the batch is staged in shared memory (each
// thread reads back only its own column). Each V element is loaded once for the whole walk. Rows of a walk differ only in
// the causal tail of the last chunk: batches below every row's count skip the per-row check. Rows j >= n (a shorter walk
// on a wider instantiation) run on stale weights and are never stored.
// SELF (one-row walks only, NR == 1): chunk offset own_i (the row's own position) is read from vown (rm.self).
template <int GT, int NR, bool SELF = false>
__device__ __forceinline__ void values_accumulate(const AttentionDims& d, const __nv_bfloat16* vp, const float (*es)[kValuePairs],
                                                  const std::uint32_t* lim, std::uint32_t n, std::uint32_t G, std::uint32_t r0,
                                                  std::uint32_t kvh, std::uint32_t chunk, const Scratch& sc, __nv_bfloat16 (*vst)[CH],
                                                  std::uint32_t own_i = 0xffffffffu, const __nv_bfloat16* vown = nullptr) {
    static_assert(!SELF || NR == 1, "a token-tree leaf walks alone");
    const auto vat = [&](std::uint32_t i) { return SELF && i == own_i ? *vown : vp[static_cast<std::size_t>(i) * D]; };
    constexpr int M = GT * NR, MV = (M + 3) / 4;
    static_assert(MV * 4 <= static_cast<int>(kValuePairs), "walk weights exceed the shared row");
    const std::uint32_t t = threadIdx.x, mc = attn_max_chunks(d);
    std::uint32_t lr[NR], n_hi = 0, n_lo = CH;
#pragma unroll
    for (int j = 0; j < NR; ++j) {
        lr[j] = static_cast<std::uint32_t>(j) < n ? lim[j] : 0u;
        if (static_cast<std::uint32_t>(j) < n) {
            n_hi = max(n_hi, lr[j]);
            n_lo = min(n_lo, lr[j]);
        }
    }
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    const __nv_bfloat16 vzero = __ushort_as_bfloat16(static_cast<unsigned short>(0));
    __nv_bfloat16 u[kValueBatch];
#pragma unroll
    for (int b = 0; b < kValueBatch; ++b) u[b] = static_cast<std::uint32_t>(b) < n_hi ? vat(static_cast<std::uint32_t>(b)) : vzero;
    for (std::uint32_t i0 = 0; i0 < n_hi; i0 += kValueBatch) {
#pragma unroll
        for (int b = 0; b < kValueBatch; ++b) vst[b][t] = u[b];
        const std::uint32_t i1 = i0 + kValueBatch;
#pragma unroll
        for (int b = 0; b < kValueBatch; ++b) {
            const std::uint32_t i = i1 + static_cast<std::uint32_t>(b);
            u[b] = i < n_hi ? vat(i) : vzero;
        }
        const std::uint32_t nb = min(n_hi - i0, static_cast<std::uint32_t>(kValueBatch));
        if (i0 + nb <= n_lo) {
#pragma unroll 2
            for (std::uint32_t b = 0; b < nb; ++b) {
                const float vv = __bfloat162float(vst[b][t]);
                const float4* wr = reinterpret_cast<const float4*>(es[i0 + b]);
#pragma unroll
                for (int v = 0; v < MV; ++v) {
                    const float4 x = wr[v];
                    const float xs[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        if (4 * v + e < M) acc[4 * v + e] = __fadd_rn(acc[4 * v + e], __fmul_rn(xs[e], vv));
                }
            }
        } else {
#pragma unroll 1
            for (std::uint32_t b = 0; b < nb; ++b) {
                const float vv = __bfloat162float(vst[b][t]);
                const std::uint32_t i = i0 + b;
#pragma unroll
                for (int j = 0; j < NR; ++j) {
                    if (i >= lr[j]) continue;
#pragma unroll
                    for (int g = 0; g < GT; ++g) acc[j * GT + g] = __fadd_rn(acc[j * GT + g], __fmul_rn(es[i][j * GT + g], vv));
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NR; ++j) {
        if (lr[j] == 0) continue;  // the row ends before this chunk (or j >= n): nothing written
#pragma unroll
        for (int g = 0; g < GT; ++g)
            if (static_cast<std::uint32_t>(g) < G)
                sc.part[((static_cast<std::size_t>(r0 + static_cast<std::uint32_t>(j)) * d.heads + kvh * G + static_cast<std::uint32_t>(g)) * mc + chunk) * D + t] =
                    acc[j * GT + g];
    }
}

// Phase C: item = (chunk, kv head, rows r0 .. r0 + n - 1, n <= value_walk_rows(GT)); thread t = output dim and (for the
// weights) position base + t. Per (row, head): e_p = expf(s_p - m) with the exact global max m; chunk denominator = the
// block tree of block_sum256 (warp xor butterfly, then the 8 warp sums added in order 0..7; thread t holds position
// base + t), here run for every pair of the walk with one barrier; chunk value partial = sum over the chunk positions
// ascending of e_p * v[p][t] (separate rounded mul, add).
template <int GT, bool SELF, class Position>
__global__ void __launch_bounds__(256, 2) attn_values_kernel(AttentionDims d, const __nv_bfloat16* vc, Position pos0p,
                                                          std::uint32_t rows, Scratch sc, RowMap rm, RowWalk rw) {
    pdl_trigger();
    pdl_wait();
    if (!valid_position(pos0p, rm)) return;
    constexpr std::uint32_t WR = kValueWalk<GT>;
    __shared__ std::uint32_t s_len[kMaxShortRows], s_walk[kMaxShortRows + 1];
    __shared__ float mg[kValuePairs];
    __shared__ float red[kValuePairs][9];  // odd stride for conflict-free column reads
    __shared__ std::uint32_t lim[WR];
    __shared__ __align__(16) float es[CH][kValuePairs];
    __shared__ __nv_bfloat16 vst[kValueBatch][CH];
    const RowSet rs = row_set<SELF>(pos0p, rows, rm, rw, s_len, s_walk);
    const std::uint32_t G = d.heads / d.kv_heads, t = threadIdx.x, lane = t & 31, w = t >> 5;
    const std::uint32_t mc = attn_max_chunks(d), items = item_count(rw, rs, d.kv_heads);
    for (std::uint32_t it = rw.adjacent ? blockIdx.x : 0u; it < items; it += rw.adjacent ? gridDim.x : 1u) {
        const Walk wk = item_walk(it, rw, rs, d.kv_heads, s_len, s_walk);
        const std::uint32_t base = wk.chunk * CH, kvh = wk.kvh, chunk = wk.chunk, n = wk.n;
        if (base >= wk.lmax) continue;  // block-uniform
        const __nv_bfloat16* vcs = vc + (rm.slot ? rm.slot[wk.r0] * rm.slot_stride : 0);
        // exact global max of each (row, head) over the row's chunk maxima: one warp per (row, head); lane-strided maxima
        // in ascending order, then the xor butterfly (8 loads in flight; -inf padding leaves the max unchanged)
        for (std::uint32_t s = w; s < n * G; s += 8u) {
            const std::uint32_t j = s / G, g = s - j * G, r = wk.r0 + j, len = s_len[r];
            if (base >= len) continue;  // warp-uniform
            const std::uint32_t nch = (len + CH - 1) / CH;
            const float* cm = sc.cmax + (static_cast<std::size_t>(r) * d.heads + kvh * G + g) * mc;
            float m = __int_as_float(0xff800000);
            for (std::uint32_t c0 = lane; c0 < nch; c0 += 256u) {
                float v[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const std::uint32_t c = c0 + 32u * static_cast<std::uint32_t>(k);
                    v[k] = c < nch ? cm[c] : __int_as_float(0xff800000);
                }
#pragma unroll
                for (int k = 0; k < 8; ++k) m = fmaxf(m, v[k]);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
            if (lane == 0) mg[j * GT + g] = m;
        }
        if (t < n) {
            const std::uint32_t len = s_len[wk.r0 + t];
            lim[t] = base < len ? min(len - base, CH) : 0u;
        }
        __syncthreads();
        // weights of position p = base + t for every pair, and the warp stage of the chunk denominators
        const std::uint32_t p = base + t;
#pragma unroll 1
        for (std::uint32_t j = 0; j < n; ++j) {
            const std::uint32_t r = wk.r0 + j, len = s_len[r];
            if (base >= len) continue;  // block-uniform
            float e[GT];
#pragma unroll
            for (int g = 0; g < GT; ++g)
                e[g] = (static_cast<std::uint32_t>(g) < G && p < len)
                           ? sc.scores[(static_cast<std::size_t>(r) * d.heads + kvh * G + static_cast<std::uint32_t>(g)) * d.max_positions + p]
                           : 0.0f;
#pragma unroll
            for (int g = 0; g < GT; ++g) {
                if (static_cast<std::uint32_t>(g) < G && p < len) e[g] = cc_expf(__fsub_rn(e[g], mg[j * GT + static_cast<std::uint32_t>(g)]));
            }
            if constexpr (GT % 4 == 0) {
                static_assert(kValuePairs % 4 == 0);
#pragma unroll
                for (int g = 0; g < GT; g += 4)
                    *reinterpret_cast<float4*>(&es[t][j * GT + static_cast<std::uint32_t>(g)]) =
                        make_float4(e[g], e[g + 1], e[g + 2], e[g + 3]);
            } else {
#pragma unroll
                for (int g = 0; g < GT; ++g) es[t][j * GT + static_cast<std::uint32_t>(g)] = e[g];
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
#pragma unroll
                for (int g = 0; g < GT; ++g) e[g] = __fadd_rn(e[g], __shfl_xor_sync(0xffffffffu, e[g], off));
            if (lane == 0) {
#pragma unroll
                for (int g = 0; g < GT; ++g) red[j * GT + static_cast<std::uint32_t>(g)][w] = e[g];
            }
        }
        __syncthreads();
        // block stage of the chunk denominators: thread = pair (j, g), warp sums 0..7 in order (as block_sum256)
        if (t < n * GT) {
            const std::uint32_t j = t / GT, g = t - j * GT, r = wk.r0 + j;
            if (g < G && base < s_len[r]) {
                float ds = red[t][0];
#pragma unroll
                for (int i = 1; i < 8; ++i) ds = __fadd_rn(ds, red[t][i]);
                sc.dpart[(static_cast<std::size_t>(r) * d.heads + kvh * G + g) * mc + chunk] = ds;
            }
        }
        const __nv_bfloat16* vp = vcs + (static_cast<std::size_t>(kvh) * d.max_positions + base) * D + t;
        if constexpr (SELF) {
            if (n <= 1) {  // token tree: the row's own value (chunk offset len - 1 - base) at rm.self[r0]
                const std::uint32_t own_p = s_len[wk.r0] - 1u;
                const __nv_bfloat16* vown = vcs + (static_cast<std::size_t>(kvh) * d.max_positions + rm.self[wk.r0]) * D + t;
                values_accumulate<GT, 1, true>(d, vp, es, lim, n, G, wk.r0, kvh, chunk, sc, vst, own_p - base, vown);
                __syncthreads();  // es / red / lim / vst of the next item
                continue;
            }
        }
        if (n <= 1) values_accumulate<GT, 1>(d, vp, es, lim, n, G, wk.r0, kvh, chunk, sc, vst);
        else if (n <= 2) values_accumulate<GT, 2>(d, vp, es, lim, n, G, wk.r0, kvh, chunk, sc, vst);
        else if (n <= 3 || WR < 6) values_accumulate<GT, 3>(d, vp, es, lim, n, G, wk.r0, kvh, chunk, sc, vst);
        else if constexpr (WR >= 6) values_accumulate<GT, 6>(d, vp, es, lim, n, G, wk.r0, kvh, chunk, sc, vst);
        __syncthreads();  // es / red / lim / vst of the next item
    }
}

// Phase D: block (head, row), thread = dim. out = (sum over chunks ascending of the partials) / (sum of chunk denominators
// ascending), times sigmoid(gate).
template <class Position>
__global__ void __launch_bounds__(256) attn_combine_kernel(AttentionDims d, const float* gate, GroupedView gv, Position pos0p,
                                                           float* out, Scratch sc, RowMap rm) {
    pdl_trigger();
    pdl_wait();
    if (!valid_position(pos0p, rm)) return;
    const std::uint32_t h = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
    const std::uint32_t len = (rm.pos ? rm.pos[r] : first_position(pos0p) + r) + 1, nch = (len + CH - 1) / CH, mc = attn_max_chunks(d);
    const std::size_t rh = static_cast<std::size_t>(r) * d.heads + h;
    float denom = 0.0f, acc = 0.0f;
    for (std::uint32_t c = 0; c < nch; ++c) {
        denom = __fadd_rn(denom, sc.dpart[rh * mc + c]);
        acc = __fadd_rn(acc, sc.part[(rh * mc + c) * D + t]);
    }
    float o = __fdiv_rn(acc, denom);
    if (gate != nullptr) o = __fmul_rn(o, cc_sigmoid(gate[static_cast<std::size_t>(r) * gv.rs() + static_cast<std::size_t>(h) * gv.gs() + t]));
    out[rh * D + t] = o;
}

// Occupancy floor of the shared plan and size of the shared-walk grid: two waves of resident blocks of `kernel` on the
// current device (SM count and the kernel's real occupancy, read once per device and kernel). 0 = unknown: the caller keeps
// one row per block.
constexpr int kWaveKernels = 12;  // scores / values x group widths 4 / 6 / 8 x SELF (token tree)
template <class Position>
std::uint32_t two_waves(const void* kernel, int which) {
    constexpr int kDevices = 64;
    static std::atomic<std::uint32_t> cache[kDevices][kWaveKernels];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kDevices) {
        (void)cudaGetLastError();
        return 0;
    }
    std::uint32_t v = cache[dev][which].load(std::memory_order_relaxed);
    if (v != 0) return v;
    int sms = 0, per_sm = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, 256, 0) != cudaSuccess || sms <= 0 || per_sm <= 0) {
        (void)cudaGetLastError();
        return 0;
    }
    v = 2u * static_cast<std::uint32_t>(sms) * static_cast<std::uint32_t>(per_sm);
    cache[dev][which].store(v, std::memory_order_relaxed);
    return v;
}

// The shared plan's measured table of the current device and this head shape (attn_row_share::dense_decode_tables),
// nullptr when either was not measured or the device is unreadable. Device key read once per device.
const attn_row_share::DeviceTable* row_share_table(const AttentionDims& d) {
    constexpr int kDevices = 64;
    static std::once_flag once[kDevices];
    static std::string arch[kDevices];
    static unsigned sms[kDevices];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kDevices) {
        (void)cudaGetLastError();
        return nullptr;
    }
    std::call_once(once[dev], [dev] {
        int major = 0, minor = 0, n = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || major <= 0 || n <= 0) {
            (void)cudaGetLastError();
            return;  // no key: no table
        }
        arch[dev] = cuda_arch_key(major, minor);
        sms[dev] = static_cast<unsigned>(n);
    });
    if (d.kv_heads == 0 || d.heads % d.kv_heads != 0) return nullptr;
    return attn_row_share::find_table(arch[dev], sms[dev], d.heads / d.kv_heads, d.kv_heads, d.head_dim);
}

constexpr std::uint8_t kRowShareUnset = 0xffu;  // not set yet: the first decode_row_share() reads the switch
std::atomic<std::uint8_t> g_row_share{kRowShareUnset};

template <int GT, bool SELF, bool OnePhase, class Position>
cudaError_t decode_attention(const AttentionDims& d, const float* q, const GroupedView& qv, const float* gate, const GroupedView& gv,
                             const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, Position pos0, std::uint32_t rows,
                             float* out, const Scratch& sc, cudaStream_t stream, const RowMap& rm, int which,
                             AttentionDecodePhase phase) {
    const std::uint32_t mc = attn_max_chunks(d);
    // q rows of 8 floats per lane as two 128-bit loads when every (row, head) start is 16-byte aligned
    const std::uint32_t qvec = (reinterpret_cast<std::uintptr_t>(q) % 16u == 0 && qv.rs() % 4u == 0 && qv.gs() % 4u == 0) ? 1u : 0u;
    // Row walks (same bits, attention_row_walk.hpp): the step tables of the shared plan for this launch shape, capped by
    // the device's measured table (none: one row per block); shared walks run as a persistent item loop on a grid of two
    // resident waves (no block without work).
    RowWalk rs, rv;
    const auto splits = device::decode_geometry::attention_splits(mc, d.kv_heads, rows);
    auto gs = splits.grid<dim3>(), gvd = gs;
    const auto block = splits.block<dim3>();
    const DecodeRowShare mode = rows > 1 ? decode_row_share() : DecodeRowShare::off;
    const attn_row_share::DeviceTable* table = mode == DecodeRowShare::automatic ? row_share_table(d) : nullptr;
    const std::uint32_t cs = walk_cap(mode, table, rows, kScoreWalkRows), cv = walk_cap(mode, table, rows, value_walk_rows(GT));
    if (cs > 1 && cv > 1) {
        const int ws = which + (SELF ? 6 : 0);  // the SELF instantiations have their own occupancy
        const std::uint32_t fs = two_waves<Position>(reinterpret_cast<const void*>(attn_scores_kernel<GT, SELF, Position>), ws);
        const std::uint32_t fv = two_waves<Position>(reinterpret_cast<const void*>(attn_values_kernel<GT, SELF, Position>), ws + 3);
        if (fs != 0 && fv != 0) {
            rs = row_walk(mode, rows, d.kv_heads, mc, cs, fs);
            rv = row_walk(mode, rows, d.kv_heads, mc, cv, fv);
            const std::uint32_t cap = mc * d.kv_heads * rows;
            if (rs.adjacent) gs = dim3(min(cap, fs));
            if (rv.adjacent) gvd = dim3(min(cap, fv));
        }
    }
    if (!OnePhase || phase == AttentionDecodePhase::scores) {
        const auto e = launch_pdl(attn_scores_kernel<GT, SELF, Position>, gs, block, stream, d, q, qv, k_cache, pos0, rows, sc, rm, rs, qvec);
        if (OnePhase || e != cudaSuccess) return e;
    }
    if (!OnePhase || phase == AttentionDecodePhase::values) {
        const auto e = launch_pdl(attn_values_kernel<GT, SELF, Position>, gvd, block, stream, d, v_cache, pos0, rows, sc, rm, rv);
        if (OnePhase || e != cudaSuccess) return e;
    }
    if (!OnePhase || phase == AttentionDecodePhase::combine) {
        const device::LaunchGeometry geometry = device::decode_geometry::row_groups(d.heads, rows);
        return launch_pdl(attn_combine_kernel<Position>, geometry.grid<dim3>(), geometry.block<dim3>(), stream,
                          d, gate, gv, pos0, out, sc, rm);
    }
    return cudaErrorInvalidValue;
}

template <bool OnePhase = false, class Position>
cudaError_t dispatch_split(const AttentionDims& d, const float* q, const GroupedView& qv, const float* gate,
                           const GroupedView& gv, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                           Position pos0, std::uint32_t rows, float* out, float* scratch, cudaStream_t stream,
                           const RowMap& rm, AttentionDecodePhase phase = AttentionDecodePhase::scores) {
    const Scratch sc = carve(scratch, d, rows);
    const auto group_width = attn_group_width(d.heads / d.kv_heads);
    if constexpr (!OnePhase) {
        if (rm.self != nullptr) {  // token tree (RowMap::self): leaf rows walk alone and read their own K/V there
            switch (group_width) {
                case 4: return decode_attention<4, true, false>(d, q, qv, gate, gv, k_cache, v_cache, pos0, rows, out, sc, stream, rm, 0, phase);
                case 6: return decode_attention<6, true, false>(d, q, qv, gate, gv, k_cache, v_cache, pos0, rows, out, sc, stream, rm, 1, phase);
                default: return decode_attention<8, true, false>(d, q, qv, gate, gv, k_cache, v_cache, pos0, rows, out, sc, stream, rm, 2, phase);
            }
        }
    }
    switch (group_width) {
        case 4: return decode_attention<4, false, OnePhase>(d, q, qv, gate, gv, k_cache, v_cache, pos0, rows, out, sc, stream, rm, 0, phase);
        case 6: return decode_attention<6, false, OnePhase>(d, q, qv, gate, gv, k_cache, v_cache, pos0, rows, out, sc, stream, rm, 1, phase);
        default: return decode_attention<8, false, OnePhase>(d, q, qv, gate, gv, k_cache, v_cache, pos0, rows, out, sc, stream, rm, 2, phase);
    }
}

bool valid_decode_shape(const AttentionDims& d, std::uint32_t rows) {
    // Width and group buckets (attn_group_width 4/6/8) of the compiled short-row body: strix/attn/head_shapes.hpp.
    return rows > 0 && rows <= kMaxShortRows && ::strix::attn::head_shapes::native_admits(d.head_dim, d.heads, d.kv_heads);
}

}  // namespace

void set_decode_row_share(DecodeRowShare mode) { g_row_share.store(static_cast<std::uint8_t>(mode), std::memory_order_relaxed); }
DecodeRowShare decode_row_share() {
    std::uint8_t v = g_row_share.load(std::memory_order_relaxed);
    if (v == kRowShareUnset) {
        const auto want = static_cast<std::uint8_t>(row_share_from_env());
        // a set_decode_row_share() that raced ahead keeps its mode
        v = g_row_share.compare_exchange_strong(v, want, std::memory_order_relaxed) ? want : v;
    }
    return static_cast<DecodeRowShare>(v);
}

cudaError_t kv_store(const AttentionDims& d, const float* k, const float* v, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
                     const std::uint32_t* pos0, std::uint32_t rows, cudaStream_t stream, const RowMap& rm) {
    if (rows == 0) return cudaErrorInvalidValue;
    const device::LaunchGeometry geometry = device::decode_geometry::row_groups(d.kv_heads, rows);
    return launch_pdl(rm.self ? kv_store_kernel<true> : kv_store_kernel<false>, geometry.grid<dim3>(), geometry.block<dim3>(), stream, d, k, v, k_cache, v_cache, pos0, rm);
}

namespace {

// STRIX_CUDA_QK_ROPE_STORE: bitwise (q, k and both caches equal those of rmsnorm x2, rope_apply x2 and kv_store;
// tests/cuda_core/qk_rope_store_test.cu); default ON. =0 restores the five launches.
inline constexpr ::strix::lever::Decl qk_rope_store_lever{
    .name = "cuda_qk_rope_store", .env = "STRIX_CUDA_QK_ROPE_STORE", .exactness = ::strix::lever::Exactness::bitwise,
    .default_on = true, .source = "tests/cuda_core/qk_rope_store_test.cu (bitwise vs rmsnorm + rope_apply + kv_store)"};
int g_qk_rope_store_mode = -1;

struct QkRopeStore {
    AttentionDims d;
    const float* q_src;
    GroupedView q_src_view;
    const float* q_gain;
    float* q;
    GroupedView q_view;
    float* k;
    const float* k_gain;
    const float* v;
    std::uint32_t half;
    const float* cos_t;
    const float* sin_t;
    float eps;
    __nv_bfloat16* kc;
    __nv_bfloat16* vc;
    const std::uint32_t* pos0;
};

// Block (h, r), 256 threads, thread t = element t of one head (head_dim <= 256). h < q_heads: q head h; else k head
// h - q_heads, followed by its K/V cache row. Norm: norm_body.inc at NREG = 1 (p = 0 + x*x, padding lanes add +0, the
// block_sum256 tree, the RN inverse, (x * inv) * gain). Rope: rope_kernel's rotate_pair of (i, i + half) for i < half on
// the normalised values. Store: kv_store_kernel's RNE rounding of the roped k and of v.
template <bool SELF>
__global__ void __launch_bounds__(256) qk_rope_store_kernel(const QkRopeStore a, std::uint32_t q_heads, RowMap rm) {
    __shared__ float red[8];
    __shared__ float vals[256];
    pdl_trigger();
    pdl_wait();
    const std::uint32_t r = blockIdx.y, n = a.d.head_dim, t = threadIdx.x;
    const bool is_q = blockIdx.x < q_heads;
    const std::uint32_t h = is_q ? blockIdx.x : blockIdx.x - q_heads;
    const float* xp;
    float* yp;
    const float* gain;
    if (is_q) {
        xp = a.q_src + static_cast<std::size_t>(r) * a.q_src_view.rs() + static_cast<std::size_t>(h) * a.q_src_view.gs();
        yp = a.q + static_cast<std::size_t>(r) * a.q_view.rs() + static_cast<std::size_t>(h) * a.q_view.gs();
        gain = a.q_gain;
    } else {
        yp = a.k + (static_cast<std::size_t>(r) * a.d.kv_heads + h) * n;
        xp = yp;
        gain = a.k_gain;
    }
    const float x = t < n ? xp[t] : 0.0f;
    const float g = (gain != nullptr && t < n) ? gain[t] : 1.0f;
    const float p = __fadd_rn(0.0f, __fmul_rn(x, x));
    const float ss = block_sum256<false>(p, red);
    const float inv = STRIX_CUDA_RMS_INVERSE_RN(ss, static_cast<float>(n), a.eps);
    float y = __fmul_rn(x, inv);
    if (gain != nullptr) y = __fmul_rn(y, g);
    vals[t] = y;
    __syncthreads();
    const std::uint32_t pos = rm.pos ? rm.pos[r] : *a.pos0 + r;
    if (t < a.half) {
        const std::size_t tb = static_cast<std::size_t>(pos) * a.half + t;
        y = cuda::core::row_math::rotate_half(y, vals[t + a.half], a.cos_t[tb], a.sin_t[tb], false);
    } else if (t < 2 * a.half) {
        const std::size_t tb = static_cast<std::size_t>(pos) * a.half + (t - a.half);
        y = cuda::core::row_math::rotate_half(y, vals[t - a.half], a.cos_t[tb], a.sin_t[tb], true);
    }
    if (t < n) yp[t] = y;
    if (is_q) return;
    const std::size_t so = rm.slot ? rm.slot[r] * rm.slot_stride : 0;
    const std::uint32_t at = SELF ? rm.self[r] : pos;
    const std::size_t dst = so + (static_cast<std::size_t>(h) * a.d.max_positions + at) * n;
    if (t < n) {
        a.kc[dst + t] = __float2bfloat16_rn(y);
        a.vc[dst + t] = __float2bfloat16_rn(a.v[(static_cast<std::size_t>(r) * a.d.kv_heads + h) * n + t]);
    }
}

}  // namespace

bool qk_rope_store_enabled() {
    if (g_qk_rope_store_mode >= 0) return g_qk_rope_store_mode == 1;
    static const bool on = ::strix::lever::select(qk_rope_store_lever, {}).on;
    return on;
}
void qk_rope_store_set(int mode) { g_qk_rope_store_mode = mode < 0 ? -1 : (mode ? 1 : 0); }

cudaError_t qk_norm_rope_kv_store(const AttentionDims& d, const float* q_src, const GroupedView& q_src_view,
                                  const float* q_gain, float* q, const GroupedView& q_view, float* k, const float* k_gain,
                                  const float* v, std::uint32_t rotary_dim, const float* cos_table, const float* sin_table,
                                  float eps, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, const std::uint32_t* pos0,
                                  std::uint32_t rows, cudaStream_t stream, const RowMap& rm) {
    if (!qk_rope_store_enabled() || d.head_dim == 0 || d.head_dim > device::decode_geometry::row_threads)
        return cudaErrorNotSupported;
    if (rows == 0 || rows > 65535U || d.kv_heads == 0 || !k || !v || !k_cache || !v_cache || !cos_table || !sin_table ||
        rotary_dim == 0 || rotary_dim % 2 != 0 || rotary_dim > d.head_dim || (!rm.pos && !pos0))
        return cudaErrorInvalidValue;
    std::uint32_t q_heads = 0;
    if (q_src != nullptr) {
        // the views rmsnorm / rope_apply accept for q: same shape, head width = head_dim, rows = rows
        if (!q || q_src_view.rows != rows || q_view.rows != rows || q_src_view.groups != q_view.groups ||
            q_src_view.n != d.head_dim || q_view.n != d.head_dim)
            return cudaErrorInvalidValue;
        q_heads = q_view.groups;
    }
    const QkRopeStore a{d, q_src, q_src_view, q_gain, q, q_view, k, k_gain, v, rotary_dim / 2, cos_table, sin_table, eps,
                        k_cache, v_cache, pos0};
    const auto geometry = device::decode_geometry::row_groups(q_heads + d.kv_heads, rows);
    return launch_pdl(rm.self ? qk_rope_store_kernel<true> : qk_rope_store_kernel<false>, geometry.grid<dim3>(),
                      geometry.block<dim3>(), stream, a, q_heads, rm);
}

namespace {

constexpr std::uint32_t kMaxStoreGridRows = 65535U;

// Admission of one prepared cache append (shared by the per-lane and lane-batched stores).
bool prepared_store_admits(const AttentionDims& d, const float* k, const float* v, const __nv_bfloat16* k_cache,
                           const __nv_bfloat16* v_cache, std::uint32_t pos0, std::uint32_t rows, bool wrapped) {
    constexpr auto limit = std::numeric_limits<std::uint32_t>::max() - kMaxStoreGridRows;
    return k && v && k_cache && v_cache && k_cache != v_cache && d.kv_heads != 0 && d.head_dim != 0 && rows != 0 &&
           pos0 <= limit && rows <= limit - pos0 &&
           (wrapped ? rows <= d.max_positions : pos0 + rows <= d.max_positions);
}

// blockIdx = (kv head, lane of the block): the one-row store of kv_store_prepared_kernel for that lane.
// A store is a rounding copy, so the batched form writes the same bytes as the per-lane launches.
__global__ void kv_store_prepared_lanes_kernel(AttentionDims d, PreparedBf16Flash shape, PreparedBf16LaneImages images,
                                               attn::lanes::LaneBlock block, bool overlap) {
    resident_tail::enter_if(overlap);
    const auto lane = lanes_detail::bind_lane(d, shape, images, block.lane[blockIdx.y],
                                              std::size_t{block.first_row} + blockIdx.y);
    store_kv_head<true>(lane.dims, lane.k, lane.v, lane.k_cache, lane.v_cache, 0U, blockIdx.x, lane.pos0, {},
                        lane.prepared.wrapped);
}

// blockIdx = (kv head, lane of a replayed step): the store of kv_store_prepared_lanes_kernel for a valid lane,
// resolved on the device. A padded lane writes nothing.
__global__ void kv_store_prepared_step_lanes_kernel(AttentionDims d, PreparedBf16Flash shape, PreparedBf16LaneImages images,
                                                    PreparedBf16StepLanes lanes, bool overlap) {
    resident_tail::enter_if(overlap);
    if (!state::lane_writes(lanes.lanes, blockIdx.y)) return;
    const auto lane = lanes_detail::bind_lane(d, shape, images, lanes_detail::resolve_step_lane(lanes, blockIdx.y),
                                              blockIdx.y);
    store_kv_head<true>(lane.dims, lane.k, lane.v, lane.k_cache, lane.v_cache, 0U, blockIdx.x, lane.pos0, {},
                        lane.prepared.wrapped);
}

// The step columns and the tile writer both belong to the device.
template <class Emit>
__device__ unsigned describe_step_decode_tiles(const state::LaneView& lanes, unsigned tile_rows, Emit emit) {
    unsigned tiles = 0U;
    for (unsigned first = 0U; first < lanes.lanes;) {
        if (!state::lane_writes(lanes, first)) {
            ++first;
            continue;
        }
        const unsigned window_rows = state::lane_window_rows(lanes, first);
        for (unsigned offset = 0U; offset < window_rows;) {
            const unsigned rows = min(tile_rows, window_rows - offset);
            emit(tiles++, attn::DecodeRequestTile{first + offset, rows});
            offset += rows;
        }
        first += window_rows;
    }
    return tiles;
}

// The attention launch depends on all cache stores, so one store CTA can
// also publish the compact descriptors without adding a graph node.
__global__ void kv_store_planned_step_lanes_kernel(AttentionDims d, PreparedBf16Flash shape, PreparedBf16LaneImages images,
                                                 PreparedBf16StepLanes lanes, attn::DecodePlan plan,
                                                 attn::DecodeRequestTile* tiles, float* row_map, std::uint16_t* direct_bf16_output,
                                                 bool kv_written, bool overlap) {
    resident_tail::enter_if(overlap);
    if (blockIdx.x == 0U && blockIdx.y == 0U && threadIdx.x == 0U) {
        unsigned partial_row = 0U;
        const auto count = describe_step_decode_tiles(lanes.lanes, plan.tile_rows,
            [&](unsigned index, attn::DecodeRequestTile tile) {
                if (index >= plan.tiles) return;
                tiles[index] = tile;
                if (row_map) {
                    for (unsigned row = 0U; row < tile.live_rows; ++row)
                        row_map[tile.first_row + row] = static_cast<float>(partial_row + row);
                    partial_row += tile.live_rows;
                }
            });
        for (unsigned index = count; index < plan.tiles; ++index) tiles[index] = {};
    }
    const unsigned row = blockIdx.y;
    if (!state::lane_writes(lanes.lanes, row)) {
        const unsigned group = d.heads / d.kv_heads;
        const unsigned width = d.head_dim * group;
        const auto offset = (std::size_t{row} * d.heads + blockIdx.x * group) * d.head_dim;
        if (direct_bf16_output) {
            for (unsigned col = threadIdx.x; col < width; col += blockDim.x)
                direct_bf16_output[offset + col] = 0U;
        } else {
            for (unsigned col = threadIdx.x; col < width; col += blockDim.x)
                images.out[offset + col] = 0.0F;
        }
        return;
    }
    if (kv_written) return;
    const auto lane = lanes_detail::bind_lane(d, shape, images, lanes_detail::resolve_step_lane(lanes, row), row);
    store_kv_head<true>(lane.dims, lane.k, lane.v, lane.k_cache, lane.v_cache, 0U, blockIdx.x, lane.pos0, {},
                        lane.prepared.wrapped);
}

// Unit = false: E4M3 codes with E8M0 group scales (kv-e4m3-e8m0-g32-token-rows-v1); Unit = true: unit-scale E4M3 rows
// (kv-fp8-e4m3-unit-v1, kv_grouped_rows::Fp8Unit, FAST explicit) on the same row allocation.
template <bool Write, bool Unit = false>
__global__ void store_grouped_fp8(AttentionDims dims, const float* k, const float* v,
                                  void* keys, void* values, unsigned first, bool wrapped, unsigned* failure,
                                  PreparedKvTail tail) {
    if constexpr (Write) {
        if (*failure != 0U) return;
    }
    using Layout = std::conditional_t<Unit, attn::kv_grouped_rows::Fp8Unit, attn::kv_grouped_rows::Fp8>;
    const Layout layout{dims.kv_heads * dims.head_dim};
    const unsigned position = first + blockIdx.y;
    const unsigned slot = wrapped ? position % dims.max_positions : session::kv_tail_local_row(position, tail.device_rows);
    const bool mapped = tail.keys && position >= tail.device_rows;
    if (mapped) {
        keys = tail.keys;
        values = tail.values;
    }
    const unsigned column = blockIdx.x * dims.head_dim;
    const auto source = (blockIdx.z == 0U ? k : v) + std::size_t{blockIdx.y} * layout.width + column;
    auto* row = static_cast<std::uint8_t*>(blockIdx.z == 0U ? keys : values) + layout.offset(slot);
    struct Bf16Source {
        const float* data;
        __device__ std::uint16_t operator[](unsigned i) const {
            return weight::scalar_float::bf16_encode(data[i]);
        }
        __device__ float fp32_value(unsigned i) const { return data[i]; }  // the unit-scale rows read the FP32 value
    };
    if constexpr (Unit)
        ::strix::attn_core::kv_pack::pack_e4m3_unit<Write>(Bf16Source{source}, dims.head_dim, row + column,
                                                                      failure);
    else
        cuda::core::lowprec::kv_q_pack::detail::pack_head<Layout::form, Write>(
            Bf16Source{source}, dims.head_dim, row + column, row + layout.scale_offset(column), nullptr, failure);
}

}  // namespace

static cudaError_t kv_store_prepared_bf16_impl(const AttentionDims& d, const float* k, const float* v,
                                              __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, std::uint32_t pos0,
                                              std::uint32_t rows, bool wrapped, cudaStream_t stream,
                                              const std::uint32_t* device_position, std::uint32_t retained_window,
                                              bool row_window, unsigned* failure) {
    // For a device position the admission must cover the largest possible context.
    // The inclusive per-row window counts the first query, which is already in the block.
    if (!prepared_store_admits(d, k, v, k_cache, v_cache, pos0, rows, wrapped) ||
        (device_position && rows > 1U && wrapped &&
         (retained_window == 0U ||
          retained_window - static_cast<unsigned>(row_window) > d.max_positions - rows))) {
        return cudaErrorInvalidValue;
    }
    const device::LaunchGeometry geometry = device::decode_geometry::prepared_kv(d.kv_heads, rows, d.head_dim);
    const auto grid = geometry.grid<dim3>(), block = geometry.block<dim3>();
    if (!device_position)
        return resident_tail::launch_step(kv_store_prepared_kernel, grid, block, 0, stream,
                                          d, k, v, k_cache, v_cache, pos0, rows, wrapped);
    if (rows == 1U)
        return resident_tail::launch_step(kv_store_prepared_step_kernel, grid, block, 0, stream,
                                          d, k, v, k_cache, v_cache, device_position, wrapped);
    return resident_tail::launch_step(kv_store_prepared_block_kernel, grid, block, 0, stream,
                                      d, k, v, k_cache, v_cache, device_position, rows, wrapped,
                                      retained_window, row_window, failure);
}

cudaError_t kv_store_prepared_bf16(const AttentionDims& d, const float* k, const float* v,
                                   __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, std::uint32_t pos0,
                                   std::uint32_t rows, bool wrapped, cudaStream_t stream,
                                   const std::uint32_t* device_position, std::uint32_t retained_window,
                                   unsigned* failure) {
    return kv_store_prepared_bf16_impl(d, k, v, k_cache, v_cache, pos0, rows, wrapped, stream,
                                       device_position, retained_window, false, failure);
}

template <unsigned Rows>
cudaError_t prepared_step_kv(const attn_core::PreparedStepKv& a, cudaStream_t stream) {
    if (!a.step || !a.keys || !a.values || a.kv_heads == 0U || a.width == 0U ||
        a.width > 256U || !attn_core::valid_prepared_cache(a.cache, a.kv_heads, a.width)) return cudaErrorInvalidValue;
    const device::LaunchGeometry geometry = device::decode_geometry::prepared_kv(a.kv_heads, Rows, a.width);
    const auto grid = geometry.grid<dim3>(), block = geometry.block<dim3>();
    const auto kernel = a.cache.operands != attn_core::PreparedOperands::bf16
        ? kv_store_prepared_step_rows<Rows, __half> : kv_store_prepared_step_rows<Rows, __nv_bfloat16>;
    return resident_tail::launch_step(kernel, grid, block, 0, stream, a);
}

template cudaError_t prepared_step_kv<1>(const attn_core::PreparedStepKv&, cudaStream_t);
template cudaError_t prepared_step_kv<2>(const attn_core::PreparedStepKv&, cudaStream_t);
template cudaError_t prepared_step_kv<4>(const attn_core::PreparedStepKv&, cudaStream_t);
template cudaError_t prepared_step_kv<8>(const attn_core::PreparedStepKv&, cudaStream_t);
template cudaError_t prepared_step_kv<16>(const attn_core::PreparedStepKv&, cudaStream_t);

cudaError_t append_attention_prepared_bf16(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                           const float* q, const float* k, const float* v,
                                           __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, std::uint32_t pos0,
                                           std::uint32_t rows, float* out, cudaStream_t stream,
                                           FlashPipe pipe, unsigned* failure, const std::uint32_t* device_position, bool kv_written) {
    if ((device_position && rows > 1U && !(prepared.bidirectional || prepared.row_window)) ||
        !can_launch_prepared_bf16_flash(d, prepared, q, k_cache, v_cache, pos0, rows, out, pipe))
        return cudaErrorInvalidValue;
    if (!kv_written) {
        const auto status = kv_store_prepared_bf16_impl(d, k, v, k_cache, v_cache, pos0, rows, prepared.wrapped, stream,
                                                       device_position, prepared.window, prepared.row_window, failure);
        if (status != cudaSuccess) return status;
    }
    const auto status = attention_prefill_prepared_bf16(d, prepared, q, k_cache, v_cache, pos0, rows, out, stream, pipe, device_position);
    if (status != cudaSuccess || !failure || !verify_graph_invariants()) return status;
    return attn_core::enqueue_validate_prepared_finite(
        {q, k, v, prepared.relative_bias, prepared.sinks, out, pos0, rows},
        d.heads, d.kv_heads, d.head_dim, prepared.relative_extent, failure, stream);
}

namespace {

bool admits_prepared_kv_view(const AttentionDims& d, const PreparedBf16Flash& prepared, const float* q,
                             const float* k, const float* v, void* keys, void* values, std::uint32_t first,
                             std::uint32_t rows, float* out, unsigned* failure, PreparedKvTail tail) {
    if (!k || !v || !failure || prepared.bidirectional || prepared.row_window || rows > kMaxStoreGridRows ||
        !can_launch_prepared_bf16_flash(d, prepared, q, static_cast<const __nv_bfloat16*>(keys),
            static_cast<const __nv_bfloat16*>(values), first, rows, out, FlashPipe::pad2)) return false;
    if (!tail.keys && !tail.values) return tail.device_rows == 0U;
    const auto aligned = [](const void* ptr) { return ptr && reinterpret_cast<std::uintptr_t>(ptr) % 16U == 0U; };
    return !prepared.wrapped && prepared.window == 0U && tail.device_rows != 0U && tail.device_rows < d.max_positions &&
           aligned(tail.keys) && aligned(tail.values) && tail.keys != tail.values &&
           tail.keys != keys && tail.keys != values && tail.values != keys && tail.values != values;
}

bool admits_paged_row_split(const AttentionDims& d, const PreparedBf16Flash& shape, kv::Form form,
                            PreparedPagedRowSplit split) {
    if (split.workspace.empty()) return true;
    const unsigned splits = attn::DecodeRowSplit::capacity(shape.window == 0U ? d.max_positions : shape.window);
    return attn::kv_grouped_rows::row_split_paged_form(form) &&
        lanes_detail::row_split_slice_rows(d, split.workspace, splits) != 0U;
}

cudaError_t finish_kv_view(const AttentionDims& d, const PreparedBf16Flash& prepared, const float* q,
                           const float* k, const float* v, const void* keys, const void* values,
                           std::uint32_t first, std::uint32_t rows, float* out, cudaStream_t stream,
                           unsigned* failure, PreparedKvTail tail, KvViewForm form) {
    const auto status = flash_prepared_kv_view(d, prepared, q, keys, values, first, rows, out, failure, stream, tail, form);
    if (status != cudaSuccess || !verify_graph_invariants()) return status;
    return attn_core::enqueue_validate_prepared_finite(
        {q, k, v, prepared.relative_bias, prepared.sinks, out, first, rows},
        d.heads, d.kv_heads, d.head_dim, prepared.relative_extent, failure, stream);
}

}  // namespace

cudaError_t append_attention_prepared_bf16_tail(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                               const float* q, const float* k, const float* v, void* keys, void* values,
                                               std::uint32_t first, std::uint32_t rows, float* out, cudaStream_t stream,
                                               unsigned* failure, PreparedKvTail tail) {
    if (!tail.keys || !admits_prepared_kv_view(d, prepared, q, k, v, keys, values, first, rows, out, failure, tail))
        return cudaErrorInvalidValue;
    const auto device_rows = first < tail.device_rows ? std::min(rows, tail.device_rows - first) : 0U;
    const auto host_rows = rows - device_rows;
    auto span = d;
    if (device_rows != 0U) {
        span.max_positions = tail.device_rows;
        const auto status = kv_store_prepared_bf16(span, k, v, static_cast<__nv_bfloat16*>(keys),
            static_cast<__nv_bfloat16*>(values), first, device_rows, false, stream);
        if (status != cudaSuccess) return status;
    }
    if (host_rows != 0U) {
        span.max_positions = d.max_positions - tail.device_rows;
        const auto skip = std::size_t{device_rows} * d.kv_heads * d.head_dim;
        const auto status = kv_store_prepared_bf16(span, k + skip, v + skip, static_cast<__nv_bfloat16*>(tail.keys),
            static_cast<__nv_bfloat16*>(tail.values), first + device_rows - tail.device_rows, host_rows, false, stream);
        if (status != cudaSuccess) return status;
    }
    return finish_kv_view(d, prepared, q, k, v, keys, values, first, rows, out, stream, failure, tail, KvViewForm::bf16);
}

cudaError_t append_attention_prepared_paged(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                           const float* q, const float* k, const float* v,
                                           attn::kv_grouped_rows::Pages pages, kv::Form form,
                                           std::uint32_t first, std::uint32_t rows, float* out,
                                           cudaStream_t stream, unsigned* failure,
                                           const std::uint32_t* device_position, PreparedPagedRowSplit row_split, bool kv_written,
                                           kv::Writer writer) {
    namespace pk = attn_core::paged_kv;
    const pk::Append append{pages, k, v, first, rows, d.kv_heads, d.head_dim, d.max_positions, prepared.wrapped, failure,
                            writer};
    if (!pk::valid(append) || prepared.bidirectional || prepared.row_window ||
        !admits_paged_row_split(d, prepared, form, row_split) ||
        !can_launch_prepared_flash_geometry(d, prepared, q, first, rows, out, FlashPipe::pad2))
        return cudaErrorInvalidValue;
    auto status = kv_written ? cudaSuccess : attn::kv_grouped_rows::dispatch(form, [&]<kv::Form F>() {
        return pk::enqueue<F>(append, stream, device_position);
    }, cudaErrorNotSupported);
    if (status != cudaSuccess) return status;
    status = flash_prepared_paged_rows(d, prepared, q, pages, form, first, rows, out, failure, stream, device_position,
                                       row_split);
    if (status != cudaSuccess || !verify_graph_invariants()) return status;
    return attn_core::enqueue_validate_prepared_finite(
        {q, k, v, prepared.relative_bias, prepared.sinks, out, first, rows},
        d.heads, d.kv_heads, d.head_dim, prepared.relative_extent, failure, stream);
}

cudaError_t append_attention_prepared_paged_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                                 const PreparedBf16LaneImages& images,
                                                 std::span<const attn::kv_grouped_rows::Lane> lanes, kv::Form form,
                                                 cudaStream_t stream, unsigned* failure,
                                                 attn::kv_grouped_rows::DeviceLaneBlock metadata,
                                                 std::span<float> split_records, PreparedPagedRowSplit row_split, bool kv_written,
                                                 kv::Writer writer) {
    namespace grouped = attn::kv_grouped_rows;
    namespace pk = attn_core::paged_kv;
    if (shape.bidirectional || shape.row_window || lanes.empty() || !admits_paged_row_split(d, shape, form, row_split) ||
        (metadata.lanes ? metadata.count != lanes.size() :
        !grouped::valid_lanes(lanes, d.max_positions, shape.wrapped, shape.window))) return cudaErrorInvalidValue;
    const auto count = static_cast<unsigned>(lanes.size());
    const pk::Append stores{lanes.front().pages, images.k, images.v, 0U, count, d.kv_heads, d.head_dim,
                            d.max_positions, shape.wrapped, failure, writer};
    auto geometry = stores;
    geometry.count = 1U;
    if (!pk::valid(geometry) || !images.q || !images.out) return cudaErrorInvalidValue;
    auto prepared = shape;
    for (unsigned row = 0; row < count; ++row) {
        const auto offset = std::size_t{row} * d.heads * d.head_dim;
        prepared.relative_bias = images.relative_bias;
        prepared.sinks = images.sinks;
        if (!can_launch_prepared_flash_geometry(d, prepared, images.q + offset, lanes[row].position, 1U,
                                                images.out + offset, FlashPipe::pad2))
            return cudaErrorInvalidValue;
    }
    const auto launch = [&](const auto& block, unsigned splits) {
        const auto status = kv_written ? cudaSuccess : grouped::dispatch(form, [&]<kv::Form F>() {
            return pk::enqueue_lanes<F>(stores, block, stream);
        }, cudaErrorNotSupported);
        if (status != cudaSuccess) return status;
        return flash_prepared_paged_lanes(d, shape, images, block, form, failure, stream, split_records.data(), splits,
                                          row_split);
    };
    using Split = attn_core::DecodeLaneKeySplit;
    const auto split_plan = Split::for_capacity(d.max_positions, shape.window);
    for (unsigned first = 0U; first < count;) {
        const auto width = std::min(count - first, grouped::lane_block_width);
        metadata.first_row = first;
        metadata.count = width;
        unsigned splits = 1U;
        const auto need = std::size_t{Split::max_splits} * width * d.heads * (d.head_dim + 2U);
        if (split_records.size() >= need && reinterpret_cast<std::uintptr_t>(split_records.data()) % 8U == 0U &&
            (shape.window == 0U || shape.window > Split::min_keys_per_split)) {
            for (const auto& lane : lanes.subspan(first, width)) {
                const auto lo = attn_core::mask::window_lo(lane.position, shape.window);
                if (split_plan.shard(lane.position) != split_plan.shard(lo)) {
                    splits = Split::max_splits;
                    break;
                }
            }
        }
        const auto status = metadata.lanes ? launch(metadata, splits) : launch(grouped::lane_block(lanes, first), splits);
        if (status != cudaSuccess) return status;
        first += width;
    }
    if (!verify_graph_invariants()) return cudaSuccess;
    return attn_core::enqueue_validate_prepared_finite(
        {images.q, images.k, images.v, images.relative_bias, images.sinks, images.out, 0U, count},
        d.heads, d.kv_heads, d.head_dim, shape.relative_extent, failure, stream);
}

cudaError_t append_attention_prepared_paged_step_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                                        const PreparedBf16LaneImages& images,
                                                        const attn::PagedStepLanes& lanes, kv::Form form,
                                                        cudaStream_t stream, unsigned* failure,
                                                        PreparedPagedRowSplit row_split, bool kv_written,
                                                        kv::Writer writer) {
    namespace pk = attn_core::paged_kv;
    auto geometry = shape;
    geometry.relative_bias = images.relative_bias;
    geometry.sinks = images.sinks;
    const auto& view = lanes.view;
    if (lanes.first_row != 0U || lanes.count == 0U || lanes.count > 65535U || lanes.count != view.lanes ||
        !view.entries || !view.position || !view.slot || !view.flags || view.slots == 0U || view.stride == 0U ||
        lanes.table.state == state::kNoLanePlane || lanes.table.offset % alignof(std::uintptr_t) != 0U ||
        shape.bidirectional || shape.row_window || !images.k || !images.v || !failure || !admits_paged_row_split(d, shape, form, row_split) ||
        !can_launch_prepared_flash_geometry(d, geometry, images.q, 0U, 1U, images.out, FlashPipe::pad2))
        return cudaErrorInvalidValue;
    const pk::Append stores{{}, images.k, images.v, 0U, lanes.count, d.kv_heads, d.head_dim,
                            d.max_positions, shape.wrapped, failure, writer};
    auto status = kv_written ? cudaSuccess : attn::kv_grouped_rows::dispatch(form, [&]<kv::Form F>() {
        return pk::enqueue_lanes<F>(stores, lanes, stream);
    }, cudaErrorNotSupported);
    if (status != cudaSuccess) return status;
    status = flash_prepared_paged_lanes(d, shape, images, lanes, form, failure, stream, row_split);
    if (status != cudaSuccess || !verify_graph_invariants()) return status;
    return attn_core::enqueue_validate_prepared_finite(
        {images.q, images.k, images.v, images.relative_bias, images.sinks, images.out, 0U, lanes.count},
        d.heads, d.kv_heads, d.head_dim, shape.relative_extent, failure, stream);
}

cudaError_t append_attention_prepared_fp8(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                         const float* q, const float* k, const float* v, void* keys, void* values,
                                         std::uint32_t first, std::uint32_t rows, float* out,
                                         cudaStream_t stream, unsigned* failure, PreparedKvTail tail, kv::Writer writer) {
    if (!admits_prepared_kv_view(d, prepared, q, k, v, keys, values, first, rows, out, failure, tail))
        return cudaErrorInvalidValue;

    const dim3 grid(d.kv_heads, rows, 2U);
    const bool unit = writer == kv::Writer::fp8_unit;
    const auto store = [&]<bool Unit>() {
        store_grouped_fp8<false, Unit><<<grid, 32U, 0U, stream>>>(d, k, v, keys, values, first, prepared.wrapped, failure,
                                                                  tail);
        if (const auto status = cudaGetLastError(); status != cudaSuccess) return status;
        store_grouped_fp8<true, Unit><<<grid, 32U, 0U, stream>>>(d, k, v, keys, values, first, prepared.wrapped, failure,
                                                                 tail);
        return cudaGetLastError();
    };
    if (const auto status = unit ? store.template operator()<true>() : store.template operator()<false>();
        status != cudaSuccess) return status;
    return finish_kv_view(d, prepared, q, k, v, keys, values, first, rows, out, stream, failure, tail,
                          unit ? KvViewForm::fp8_unit : KvViewForm::fp8_g32);
}

namespace {
std::atomic<void (*)()> append_boundary_hook{nullptr};  // test seam: runs between the K/V store and the flash launch
}  // namespace

// Test seam (declared by the fixture only): `hook` runs inside the projected append after its preparation and K/V store
// and before the prepared launch is submitted (nullptr = none). Production never sets it: the append reads the pointer
// once per submission, and a null pointer costs one predicted branch on the host.
void set_append_boundary_hook_for_test(void (*hook)()) { append_boundary_hook.store(hook); }

cudaError_t prepare_append_prepared_bf16(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                         const PreparedBf16Projection& projection, const float* q, const float* k,
                                         const float* v, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
                                         std::uint32_t pos0, std::uint32_t rows, float* out, FlashPipe pipe,
                                         unsigned* failure, PreparedProjectedAppend& append, bool& declined) {
    // Every refusal of the append (flash admission, overlaps, failure word, device opt-in, K/V store admission, K/V input
    // rows against the failure word) is decided here, before anything is enqueued.
    append = {};
    if (auto status = prepare_prepared_bf16_projected(d, prepared, projection, q, k_cache, v_cache, pos0, rows, out, pipe,
                                                      failure, append.launch_, declined);
        status != cudaSuccess || declined) return status;
    const std::size_t kv_bytes = std::size_t{rows} * d.kv_heads * d.head_dim * sizeof(float);  // bounded by the admission
    if (!prepared_store_admits(d, k, v, k_cache, v_cache, pos0, rows, prepared.wrapped) ||
        !core::reads_disjoint_from_writes({{k, kv_bytes}, {v, kv_bytes}}, {{failure, sizeof(unsigned)}})) {
        append = {};
        declined = true;
        return cudaSuccess;
    }
    append.dims_ = d;
    append.q_ = q;
    append.k_ = k;
    append.v_ = v;
    append.sinks_ = prepared.sinks;
    append.k_cache_ = k_cache;
    append.v_cache_ = v_cache;
    append.pos0_ = pos0;
    append.rows_ = rows;
    append.wrapped_ = prepared.wrapped;
    append.out_ = out;
    append.failure_ = failure;
    return cudaSuccess;
}

cudaError_t prepare_append_prepared_bf16(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                         const PreparedBf16Projection& projection, const float* q, const float* k,
                                         const float* v, attn::kv_grouped_rows::Pages pages, kv::Form form,
                                         kv::Writer writer, std::uint32_t pos0, std::uint32_t rows, float* out,
                                         FlashPipe pipe, unsigned* failure, PreparedProjectedAppend& append,
                                         bool& declined) {
    namespace pk = attn_core::paged_kv;
    append = {};
    declined = true;
    const pk::Append pk_append{pages, k, v, pos0, rows, d.kv_heads, d.head_dim, d.max_positions, prepared.wrapped,
                               failure, writer};
    if (!pk::valid(pk_append)) return cudaSuccess;
    if (auto status = prepare_prepared_bf16_projected(d, prepared, projection, q, pages, form, pos0, rows, out, pipe,
                                                      failure, append.launch_, declined);
        status != cudaSuccess || declined) return status;
    const std::size_t kv_bytes = std::size_t{rows} * d.kv_heads * d.head_dim * sizeof(float);
    if (!core::reads_disjoint_from_writes({{k, kv_bytes}, {v, kv_bytes}}, {{failure, sizeof(unsigned)}})) {
        append = {};
        declined = true;
        return cudaSuccess;
    }
    append.dims_ = d;
    append.q_ = q;
    append.k_ = k;
    append.v_ = v;
    append.sinks_ = prepared.sinks;
    append.pages_ = pages;
    append.kv_form_ = form;
    append.kv_writer_ = writer;
    append.pos0_ = pos0;
    append.rows_ = rows;
    append.wrapped_ = prepared.wrapped;
    append.out_ = out;
    append.failure_ = failure;
    return cudaSuccess;
}

cudaError_t submit_append_prepared_bf16(const PreparedProjectedAppend& append, cudaStream_t stream, bool kv_written) {
    if (!append.admitted()) return cudaErrorInvalidValue;  // never prepared, or the preparation was refused
    const auto hook = append_boundary_hook.load(std::memory_order_relaxed);  // read once per submission
    cudaError_t status = cudaSuccess;
    if (!kv_written) {
        if (append.pages_) {
            namespace pk = attn_core::paged_kv;
            const pk::Append pk_append{append.pages_, append.k_, append.v_, append.pos0_, append.rows_,
                                       append.dims_.kv_heads, append.dims_.head_dim, append.dims_.max_positions,
                                       append.wrapped_, append.failure_, append.kv_writer_};
            status = attn::kv_grouped_rows::dispatch(append.kv_form_, [&]<kv::Form F>() {
                return pk::enqueue<F>(pk_append, stream, nullptr);
            }, cudaErrorNotSupported);
        } else {
            status = kv_store_prepared_bf16(append.dims_, append.k_, append.v_, append.k_cache_, append.v_cache_,
                                            append.pos0_, append.rows_, append.wrapped_, stream);
        }
    }
    if (status != cudaSuccess) return status;
    if (hook) hook();  // test seam: null in production
    status = launch_prepared_bf16_projected(append.launch_, stream);
    if (status != cudaSuccess || !append.failure_ || !verify_graph_invariants()) return status;
    // The flash flagged the projected logits; the remaining operands are checked as on the image route.
    const auto& d = append.dims_;
    return attn_core::enqueue_validate_prepared_finite(
        {append.q_, append.k_, append.v_, nullptr, append.sinks_, append.out_, append.pos0_, append.rows_}, d.heads,
        d.kv_heads, d.head_dim, 0U, append.failure_, stream);
}

cudaError_t append_attention_prepared_bf16(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                           const PreparedBf16Projection& projection,
                                           const float* q, const float* k, const float* v,
                                           __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, std::uint32_t pos0,
                                           std::uint32_t rows, float* out, cudaStream_t stream,
                                           FlashPipe pipe, unsigned* failure) {
    PreparedProjectedAppend append;
    bool declined = false;
    if (auto status = prepare_append_prepared_bf16(d, prepared, projection, q, k, v, k_cache, v_cache, pos0, rows, out,
                                                   pipe, failure, append, declined);
        status != cudaSuccess) return status;
    return declined ? cudaErrorInvalidValue : submit_append_prepared_bf16(append, stream);
}

cudaError_t append_attention_prepared_bf16_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                                 const PreparedBf16LaneImages& images,
                                                 std::span<const attn::lanes::PreparedBf16Lane> lanes,
                                                 cudaStream_t stream, FlashPipe pipe, unsigned* failure,
                                                 PreparedDecodeLanes layout, unsigned multiprocessors,
                                                 PreparedBf16EagerRowSplit row_split, bool kv_written) {
    // Admit every lane before the first store (the one-lane call admits its own row the same way).
    if (!can_launch_prepared_bf16_lanes(d, shape, images, lanes, pipe)) return cudaErrorInvalidValue;
    const bool stable_split = !row_split.workspace.empty();
    if (row_split.position && (!stable_split || lanes.size() != 1U ||
        reinterpret_cast<std::uintptr_t>(row_split.position) % alignof(unsigned) != 0U))
        return cudaErrorInvalidValue;
    unsigned split_bound = 1U;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const auto lane = lanes_detail::bind_lane(d, shape, images, lanes[row], row);
        if (!prepared_store_admits(lane.dims, lane.k, lane.v, lane.k_cache, lane.v_cache, lane.pos0, 1U,
                                   lane.prepared.wrapped))
            return cudaErrorInvalidValue;
        if (stable_split) {
            const unsigned keys = row_split.position ? lane.dims.max_positions : lane.pos0 + 1U;
            split_bound = std::max(split_bound, lanes_detail::row_split_capacity(keys, shape.window));
        }
    }
    if (stable_split && lanes_detail::row_split_slice_rows(d, row_split.workspace, split_bound) == 0U)
        return cudaErrorInvalidValue;
    const auto threads = d.head_dim < 256U ? d.head_dim : 256U;
    const auto plan = !stable_split && layout == PreparedDecodeLanes::packed_queries ?
        lanes_detail::plan_prepared_bf16_lanes(d, shape, lanes, layout, multiprocessors) : attn::DecodePlan{};
    const auto launches = attn::lanes::launch_count(lanes.size());
    for (unsigned i = 0; i < launches; ++i) {
        const auto block = attn::lanes::make_block(lanes, i);
        const dim3 grid(d.kv_heads, block.count);
        auto status = cudaSuccess;
        if (!kv_written && row_split.position) {
            const auto b = lanes_detail::bind_lane(d, shape, images, block.lane[0], 0U);
            status = resident_tail::launch_step(kv_store_prepared_step_kernel, grid, threads, 0, stream,
                b.dims, b.k, b.v, b.k_cache, b.v_cache, row_split.position, b.prepared.wrapped);
        } else if (!kv_written) {
            status = resident_tail::launch_step(kv_store_prepared_lanes_kernel, grid, threads, 0, stream,
                d, shape, images, block);
        }
        if (status != cudaSuccess) return status;
        status = stable_split ? lanes_detail::launch_prepared_bf16_row_split(d, shape, images,
                {.eager = block, .device_position = row_split.position}, row_split.workspace, split_bound,
                true, stream)
            : lanes_detail::launch_prepared_bf16_lanes_flash(d, shape, images, block, stream, pipe, layout, plan);
        if (status != cudaSuccess) return status;
    }
    if (!failure || !verify_graph_invariants()) return cudaSuccess;
    // Element-wise and row independent: one pass over the packed rows checks exactly the per-lane elements.
    return attn_core::enqueue_validate_prepared_finite(
        {images.q, images.k, images.v, images.relative_bias, images.sinks, images.out, 0U,
         static_cast<unsigned>(lanes.size())},
        d.heads, d.kv_heads, d.head_dim, shape.relative_extent, failure, stream);
}

bool can_launch_prepared_bf16_step_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                         const PreparedBf16LaneImages& images, const PreparedBf16StepLanes& lanes,
                                         FlashPipe pipe) {
    const auto& view = lanes.lanes;
    if (shape.bidirectional || shape.row_window || !view.position || !view.slot || !view.flags || !view.entries || view.slots == 0U ||
        view.lanes == 0U || view.lanes > 65535U || lanes.cache_slots == 0U || lanes.keys.offset % 16U != 0U ||
        lanes.values.offset % 16U != 0U || (lanes.keys.state == lanes.values.state &&
                                            lanes.keys.offset == lanes.values.offset))
        return false;
    // Geometry of every row at position 0 on stand-in aligned caches (the device resolves the real ones).
    auto* keys = reinterpret_cast<std::uint16_t*>(std::uintptr_t{16});
    auto* values = reinterpret_cast<std::uint16_t*>(std::uintptr_t{32});
    for (unsigned row = 0; row < view.lanes; ++row) {
        const attn::lanes::PreparedBf16Lane stand_in{keys, values, 0U, lanes.cache_slots, lanes.wrapped};
        const auto b = lanes_detail::bind_lane(d, shape, images, stand_in, row);
        if (!can_launch_prepared_bf16_flash(b.dims, b.prepared, b.q, b.k_cache, b.v_cache, 0U, 1U, b.out, pipe) ||
            !prepared_store_admits(b.dims, b.k, b.v, b.k_cache, b.v_cache, 0U, 1U, b.prepared.wrapped))
            return false;
    }
    return true;
}

cudaError_t append_attention_prepared_bf16_step_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                                      const PreparedBf16LaneImages& images,
                                                      const PreparedBf16StepLanes& lanes, cudaStream_t stream,
                                                      FlashPipe pipe, unsigned* failure,
                                                      PreparedDecodeLanes layout, PreparedBf16DecodePlanning planning,
                                                      bool* used_bf16_output, bool kv_written, bool* used_gate) {
    if (used_bf16_output) *used_bf16_output = false;
    if (used_gate) *used_gate = false;
    if (!can_launch_prepared_bf16_step_lanes(d, shape, images, lanes, pipe)) return cudaErrorInvalidValue;
    const unsigned split_bound = lanes_detail::row_split_capacity(lanes.cache_slots, shape.window);
    if (planning.row_split && lanes_detail::row_split_slice_rows(d, lanes.split.workspace, split_bound) == 0U)
        return cudaErrorInvalidValue;
    const auto plan = planning.row_split ? attn::DecodePlan{} :
        lanes_detail::plan_prepared_bf16_step_lanes(d, shape, lanes, layout, planning);
    if (!used_bf16_output || plan.matrix_rows == 0U || plan.splits != 1U ||
        reinterpret_cast<std::uintptr_t>(planning.direct_bf16_output) % alignof(std::uint32_t) != 0U)
        planning.direct_bf16_output = nullptr;
    // The output gate rides on a split merge that stores every row: the row-split merge (always runs) or the planned
    // split merge (splits > 1).
    if (!used_gate || (!planning.row_split && (plan.matrix_rows == 0U || plan.splits <= 1U)) || !planning.gate_logits ||
        !planning.gated_output || planning.gated_output == images.out) {
        planning.gate_logits = nullptr;
        planning.gated_output = nullptr;
    }

    const auto threads = d.head_dim < 256U ? d.head_dim : 256U;
    const dim3 grid(d.kv_heads, lanes.lanes.lanes);
    auto* row_map = plan.splits > 1U ? lanes.split.workspace.data() + lanes.lanes.lanes : nullptr;
    auto status = plan.matrix_rows != 0U && !planning.one_full_window ?
        resident_tail::launch_step(kv_store_planned_step_lanes_kernel, grid, threads, 0, stream,
            d, shape, images, lanes, plan, planning.tiles.data(), row_map, planning.direct_bf16_output, kv_written) :
        kv_written ? cudaSuccess : resident_tail::launch_step(kv_store_prepared_step_lanes_kernel, grid, threads, 0, stream, d, shape, images, lanes);
    if (status == cudaSuccess) {
        status = planning.row_split ? lanes_detail::launch_prepared_bf16_row_split(d, shape, images,
                {.step = lanes}, lanes.split.workspace, split_bound, true, stream,
                planning.gate_logits, planning.gated_output)
            : lanes_detail::launch_prepared_bf16_step_lanes_flash(d, shape, images, lanes, stream, pipe, layout, plan, planning);
    }
    if (status != cudaSuccess) return status;
    if (used_bf16_output) *used_bf16_output = planning.direct_bf16_output != nullptr;
    if (used_gate) *used_gate = planning.gate_logits != nullptr;
    if (!failure || !verify_graph_invariants()) return cudaSuccess;
    // The usual operand check also accepts a packed BF16 result.
    const attn_core::PreparedGqaAttentionRows operands{images.q, images.k, images.v, images.relative_bias, images.sinks,
                                                       images.out, 0U, lanes.lanes.lanes};
    if (planning.direct_bf16_output) return attn_core::enqueue_validate_prepared_bf16_image(
        operands, d.heads, d.kv_heads, d.head_dim, shape.relative_extent, failure, stream, planning.direct_bf16_output);
    return attn_core::enqueue_validate_prepared_finite(
        operands, d.heads, d.kv_heads, d.head_dim, shape.relative_extent, failure, stream);
}

cudaError_t attention_decode(const AttentionDims& d, const float* q, const GroupedView& qv, const float* gate,
                             const GroupedView& gv, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                             const std::uint32_t* pos0, std::uint32_t rows, float* out, float* scratch, cudaStream_t stream, const RowMap& rm) {
    if (rows > kMaxShortRows) {
        if (rows > kMaxRows || !rm.pos || !rm.slot || rm.self || !q || !out || !valid_decode_shape(d, kMaxShortRows))
            return cudaErrorInvalidValue;
        // Each mapped query reads its absolute causal prefix. Tiles reuse the score workspace in stream order.
        return core::for_each_dense_chunk<kMaxShortRows>(rows, cudaSuccess,
            [&](std::uint32_t first, std::uint32_t count) {
                auto q_tile = qv;
                auto gate_tile = gv;
                q_tile.rows = gate_tile.rows = count;
                const RowMap tile_map{rm.pos + first, rm.slot + first, rm.slot_stride};
                const auto* tile_gate = gate ? gate + std::size_t{first} * gv.rs() : nullptr;
                return dispatch_split(d, q + std::size_t{first} * qv.rs(), q_tile, tile_gate, gate_tile,
                    k_cache, v_cache, pos0, count, out + std::size_t{first} * d.heads * d.head_dim, scratch, stream, tile_map);
            });
    }
    if (!valid_decode_shape(d, rows)) return cudaErrorInvalidValue;
    return dispatch_split(d, q, qv, gate, gv, k_cache, v_cache, pos0, rows, out, scratch, stream, rm);
}

cudaError_t attention_decode_row_phase(const AttentionDims& d, const float* q, const GroupedView& qv, const float* gate,
                                       const GroupedView& gv, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                                       const std::uint32_t* pos0, float* out, float* scratch, AttentionDecodePhase phase,
                                       cudaStream_t stream) {
    if (!valid_decode_shape(d, 1)) return cudaErrorInvalidValue;
    return dispatch_split<true>(d, q, qv, gate, gv, k_cache, v_cache, pos0, 1, out, scratch, stream, {}, phase);
}

namespace {
__global__ void kv_move_row_kernel(AttentionDims d, KvLayerCaches c, std::uint32_t from, std::uint32_t to) {
    const std::uint32_t h = blockIdx.x, l = blockIdx.y;
    const std::size_t src = (static_cast<std::size_t>(h) * d.max_positions + from) * d.head_dim;
    const std::size_t dst = (static_cast<std::size_t>(h) * d.max_positions + to) * d.head_dim;
    for (std::uint32_t i = threadIdx.x; i < d.head_dim; i += blockDim.x) {
        c.k[l][dst + i] = c.k[l][src + i];
        c.v[l][dst + i] = c.v[l][src + i];
    }
}
}  // namespace

cudaError_t kv_move_row(const AttentionDims& d, const KvLayerCaches& caches, std::uint32_t layers, std::uint32_t from, std::uint32_t to,
                        cudaStream_t stream) {
    if (layers > kMaxKvMoveLayers || from >= d.max_positions || to >= d.max_positions) return cudaErrorInvalidValue;
    if (layers == 0 || from == to) return cudaSuccess;
    kv_move_row_kernel<<<dim3(d.kv_heads, layers), dim3(256), 0, stream>>>(d, caches, from, to);
    return cudaGetLastError();
}

}  // namespace strix::cuda_core

namespace strix::cuda::core::attn::detail {

cudaError_t decode_split(const cuda_core::AttentionDims& dims,
                         const float* q, const cuda_core::GroupedView& q_view,
                         const float* gate, const cuda_core::GroupedView& gate_view,
                         const __nv_bfloat16* k, const __nv_bfloat16* v, PlanPosition position,
                         std::uint32_t rows, float* out, float* scratch, cudaStream_t stream,
                         const cuda_core::RowMap& row_map) {
    if (row_map.pos) {
        return cuda_core::attention_decode(dims, q, q_view, gate, gate_view, k, v, position.device,
                                           rows, out, scratch, stream, row_map);
    }
    return cuda_core::dispatch_split(dims, q, q_view, gate, gate_view, k, v, position,
                                     rows, out, scratch, stream, row_map);
}

}  // namespace strix::cuda::core::attn::detail
