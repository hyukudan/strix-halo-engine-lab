// CUDA QSA layer core, bit-identical to the HIP single-A8-profile tiled prefill (see include/strix/cuda/qwen_qsa.hpp).
// HIP references: src/hip_indexed_attention_launcher.hip (H: line numbers below), ISA
// the gfx1151 disassembly of hip_indexed_attention_launcher (S: line numbers).
// Every FP operation is an explicit IEEE intrinsic (__fadd_rn, __fmul_rn, __fmaf_rn, __fdiv_rn) in the HIP order.
#include "../../core/attn_rowgroup_launch.cuh"
#include "cuda/core/norms/row_math.cuh"
#include "cuda/core/kv_scalar16.cuh"
#include "../../core/select_rows.cuh"
#include "../../core/select_relu_screen.cuh"
#include "qsa_fused_order.hpp"
#include "strix/env_flags.hpp"
#include "strix/cuda/core/decode_rows.hpp"
#include "strix/lever.hpp"
#include "strix/cuda/qwen_qsa.hpp"
#include "qwen_qsa_rowgroup.hpp"
#include "qwen_qsa_segments.hpp"
#include "strix/cuda/vram_guard.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace strix::cuda::qwen_qsa {
namespace {

namespace am = strix::cuda::amdmath;
namespace selection = strix::cuda::core::select;

constexpr unsigned kFull = 0xffffffffU;
#define kInf __uint_as_float(0x7f800000U)

__device__ __forceinline__ float bf16f(std::uint16_t b) { return __uint_as_float(static_cast<std::uint32_t>(b) << 16U); }
// H:328-343 float_to_bf16: (bits + 0x7fff + lsb) >> 16, no NaN special case.
__device__ __forceinline__ std::uint16_t to_bf16(float v) {
    const auto b = __float_as_uint(v);
    return static_cast<std::uint16_t>((b + 0x7fffU + ((b >> 16U) & 1U)) >> 16U);
}
__device__ __forceinline__ float round_bf16(float v) { return bf16f(to_bf16(v)); }

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("qwen_qsa: ") + what + ": " + cudaGetErrorString(e));
}

#include "cuda/core/attn_index_prepare_body.inc"

template <unsigned P, unsigned Step = 0U> __device__ __forceinline__ void scatter(float (&v)[P], unsigned lane) {
    if constexpr (Step < 5U) {
        constexpr unsigned D = 16U >> Step, Count = (P >> Step) > 0U ? (P >> Step) : 1U;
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
        scatter<P, Step + 1U>(v, lane);
    }
}
template <unsigned P> __device__ __forceinline__ unsigned scatter_head(unsigned lane) {
    unsigned head = 0, weight = P / 2U;
#pragma unroll
    for (unsigned D = 16U; D > 0U && weight > 0U; D >>= 1U, weight >>= 1U) if (lane & D) head += weight;
    return head;
}

// ------------------------------------------------------------------------------------------------------------------
constexpr unsigned kScoreRowsPerWave = 4;
inline constexpr strix::lever::Decl score_tree_lever{
    .name = "qwen_qsa_score_tree", .env = "STRIX_QRTX_QSA_SCORE_TREE", .exactness = strix::lever::Exactness::bitwise,
    .default_on = true, .source = "tests/cuda/qwen_qsa_score_tree_test.cu: byte equality vs frozen scorers"};
bool score_tree_enabled() {
    static const bool on = strix::lever::select(score_tree_lever, {}).on;
    return on;
}
// The tree body reads the query rows and pooled keys as float4; the shuffle scorer reads floats. A base pointer that is
// not 16-B aligned gets the shuffle scorer (same bits) instead of a misaligned vector load.
bool tree_aligned(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U; }
constexpr unsigned kTreeRows = 64, kTreeSeg = 256;
static_assert(kMaxSegments == ScoreMap::capacity);
constexpr selection::ScoreSpec kBlockScoreSpec{kTopK, kIndexHeads, kIndexDim, kRatio};
constexpr selection::PickSpec kBlockPickSpec{kTopK, kRatio, selection::KeyOrder::eligible_float};

template <class Map>
void enqueue_block_scores(selection::SegmentRows<Map> input, selection::SegmentScoreShape shape, bool tree,
    cudaStream_t stream, unsigned shuffle_blocks = 0) {
    constexpr auto relu = selection::ScoreForm::relu_tree;
    if (tree) {
        check(selection::enqueue_scores<relu, selection::ScoreSchedule::row_tree>(input, shape, kBlockScoreSpec, stream),
            "block score tree launch");
    } else {
        check(selection::enqueue_scores<relu, selection::ScoreSchedule::warp_shuffle>(input, shape, kBlockScoreSpec, stream,
            shuffle_blocks), "block score launch");
    }
}

// ------------------------------------------------------------------------------------------------------------------
// attention_score_rows_group256_kernel<64,12,16> (H:3981-4050, contract off; S:383040). One warp per (row, 12-head
// group = KV head, 16-slot run). Lane l holds q features l+32j (j=0..7) of the 12 heads; per slot k from the KV row;
// p_j = q*k; p[j] += p[j+4] (j<4); p0 += p2; p1 += p3; partial = p0 + p1; scatter<16> (heads 12..15 zero); lane with
// head h (lane & 1 == 0) writes partial / sqrtf(256) (= /16, exact). = the 256-feature tree strides 128..1.
constexpr unsigned kG = ::strix::cuda::qwen_exp::kShape.qsa_group(), kSlots = 16;
static_assert(STRIX_QWEN_EXP_SHAPE != 0 || kG == 12U, "flash next: GQA group 12");
static_assert(kG == kHeads / kKvHeads && kG <= kSlots, "qsa score scatter<16> holds the heads of one KV group");
#include "cuda/core/attn_selected_exact_body.inc"

// ------------------------------------------------------------------------------------------------------------------
// FAST form (Config::forms.qsa_mma, identity qwen-cuda-qsa-bf16mma-v2): the whole attention of a prefill row (scores +
// softmax + weighted values + gate) on BF16 tensor cores through the shared row-group core (core/attention_rowgroup.cuh).
// Four neighbouring rows walk the union of their selections (selected[] is ascending: blocks, then the tail, see
// the shared picker), so each K/V row is gathered from L2 once per 4 rows instead of once per row; one warp per row with
// its 12 heads as the M rows. Numerics: BF16 Q (RNE), BF16 K/V (the cache), FP32 accumulation, base-2 online softmax with
// ex2.approx over the union chunks ascending, P in BF16, attn = round_bf16(O / l), gate via __expf. Not bit-comparable
// with the exact path (v1, the per-row 3-warp kernel, merged three warp partials and is retired).
struct QsaRowgroup {
    static constexpr unsigned D = kHeadDim, Heads = kG, Rows = 4, Cap = kMaxSelected;
    static constexpr float kScaleLog2 = 0.0625F * 1.44269504088896341F;  // 1/sqrt(256) * log2(e)
    const float* q_gate;
    std::uint64_t first_position;
    const std::uint32_t* selected;
    const std::uint16_t* kv;
    float* output;
    std::uint32_t rows;
    __device__ unsigned count(unsigned row) const { return selected_count(first_position + row); }
    __device__ std::uint32_t key(unsigned row, unsigned j) const { return selected[static_cast<std::uint64_t>(row) * kMaxSelected + j]; }
    __device__ const std::uint16_t* key_row(std::uint32_t token, unsigned kvh) const {
        return kv + static_cast<std::uint64_t>(token) * (kKvWidth * 2ULL) + static_cast<std::uint64_t>(kvh) * kHeadDim;
    }
    __device__ const std::uint16_t* value_row(std::uint32_t token, unsigned kvh) const { return key_row(token, kvh) + kKvWidth; }
    __device__ float query(unsigned row, unsigned kvh, unsigned h, unsigned d) const {
        return q_gate[static_cast<std::uint64_t>(row) * kQGateWidth + static_cast<std::uint64_t>(kvh * kG + h) * kHeadDim * 2ULL + d];
    }
    __device__ void store2(unsigned row, unsigned kvh, unsigned h, unsigned d, float a0, float a1) const {
        const auto head = kvh * kG + h;
        const float* g = q_gate + static_cast<std::uint64_t>(row) * kQGateWidth + static_cast<std::uint64_t>(head) * kHeadDim * 2ULL + kHeadDim + d;
        const float g0 = round_bf16(1.0F / (1.0F + __expf(-g[0]))), g1 = round_bf16(1.0F / (1.0F + __expf(-g[1])));
        *reinterpret_cast<float2*>(output + static_cast<std::uint64_t>(row) * kAttnWidth + static_cast<std::uint64_t>(head) * kHeadDim + d) =
            make_float2(round_bf16(round_bf16(a0) * g0), round_bf16(round_bf16(a1) * g1));
    }
};
namespace rg = strix::cuda::core::rowgroup;
using QsaRg = rg::Shape<QsaRowgroup>;
static_assert(QsaRg::FlashSmem <= 48U * 1024U && QsaRg::UnionSmem <= 99U * 1024U, "qsa rowgroup smem");
// attention() hands its scores workspace ([rows][24][2051] f32) to the FAST form: 4 rows need 41 KB of union, scores give 788 KB.
static_assert(rg::workspace_bytes<QsaRowgroup>(1) <= std::size_t{QsaRowgroup::Rows} * kHeads * kMaxSelected * sizeof(float), "union fits the scores workspace");

// ------------------------------------------------------------------------------------------------------------------
// Multi-segment launches (decode cohort windows, layer_core_multi): one launch per step for every session of a window.
// Every block (score kernel: every wave) belongs to one segment and runs the single-call body with that segment's
// pointers; its first_position argument is position[s] - first_row[s] (modulo 2^64), so first_position + r, with r the
// window row the block already uses for the row buffers, is the session's own position. Same code, same per-row and
// per-head arithmetic as one call per session.
__device__ __forceinline__ unsigned seg_of(const SegmentMap& m, unsigned row) {
    unsigned seg = 0;
    while (seg + 1U < m.n && row >= m.first_row[seg + 1U]) ++seg;
    return seg;
}
__device__ __forceinline__ std::uint64_t base_position(const SegmentMap& m, unsigned seg) { return m.position[seg] - m.first_row[seg]; }
// The map arrives by value (eager launches) or as a device descriptor (graph replays: the positions, pooled ranges and wave
// counts change every window while the captured launches stay fixed). Same bodies either way.
__device__ __forceinline__ const SegmentMap& map_of(const SegmentMap& m) { return m; }
__device__ __forceinline__ const SegmentMap& map_of(const SegmentMap* m) { return *m; }

#include "cuda/core/attn_selected_segment_body.inc"

}  // namespace

// ------------------------------------------------------------------------------------------------------------------
std::size_t workspace_bytes(std::uint32_t chunk_rows, std::uint64_t max_positions) {
    const auto max_blocks = (max_positions + kRatio - 1U) / kRatio;
    return max_blocks * kIndexDim * 4ULL + static_cast<std::uint64_t>(chunk_rows) * max_blocks * 4ULL +
        static_cast<std::uint64_t>(chunk_rows) * kMaxSelected * 4ULL + static_cast<std::uint64_t>(chunk_rows) * kHeads * kMaxSelected * 4ULL;
}

Workspace allocate_workspace(std::uint32_t chunk_rows, std::uint64_t max_positions) {
    Workspace w;
    w.chunk_rows = chunk_rows;
    w.max_blocks = static_cast<std::uint32_t>((max_positions + kRatio - 1U) / kRatio);
    strix::cuda::require_vram(workspace_bytes(chunk_rows, max_positions), "qsa workspace");
    check(cudaMalloc(&w.pooled_keys, std::max<std::size_t>(1, static_cast<std::size_t>(w.max_blocks) * kIndexDim * 4U)), "alloc pooled");
    check(cudaMalloc(&w.block_scores, std::max<std::size_t>(1, static_cast<std::size_t>(chunk_rows) * w.max_blocks * 4U)), "alloc block scores");
    check(cudaMalloc(&w.selected, static_cast<std::size_t>(chunk_rows) * kMaxSelected * 4U), "alloc selected");
    check(cudaMalloc(&w.scores, static_cast<std::size_t>(chunk_rows) * kHeads * kMaxSelected * 4U), "alloc scores");
    return w;
}
void free_workspace(Workspace& w) {
    cudaFree(w.pooled_keys); cudaFree(w.block_scores); cudaFree(w.selected); cudaFree(w.scores);
    w = Workspace{};
}

namespace idx_tc {
// BF16 Tensor Core GEMM for QSA indexer projection: hidden [rows, kHidden] x [index_q_proj (512) | index_k_proj (128)]^T -> FP32.
// Tile: BM=64, BN=64, BK=32, 4 warps (2x2 warp layout, each warp owns 32x32 = 2x4 m16n8 tiles).
constexpr unsigned BM = 64U, BN = 64U, BK = 32U, kSmemPitch = BK + 8U;
constexpr unsigned kStageBytes = (BM + BN) * kSmemPitch * sizeof(std::uint16_t);

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    const auto s = static_cast<std::uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(src) : "memory");
}
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], const void* p) {
    const auto s = static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void ldsm_x2(unsigned (&r)[2], const void* p) {
    const auto s = static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(s));
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__global__ __launch_bounds__(128) void indexer_bf16_tc_kernel(
    const std::uint16_t* __restrict__ hidden, std::uint32_t rows,
    const std::uint16_t* __restrict__ q_proj, const std::uint16_t* __restrict__ k_proj,
    float* __restrict__ q_out, float* __restrict__ k_out) {
    extern __shared__ __align__(16) unsigned char smem[];
    const unsigned tid = threadIdx.x, warp = tid >> 5U, lane = tid & 31U;
    const unsigned wm = warp >> 1U, wn = warp & 1U;  // 2x2 warps -> 32x32 each
    const unsigned row0 = blockIdx.x * BM;
    const unsigned out0 = blockIdx.y * BN;
    const bool is_k = out0 >= kIndexQWidth;
    const std::uint16_t* w_base = is_k ? (k_proj + static_cast<std::size_t>(out0 - kIndexQWidth) * kHidden)
                                       : (q_proj + static_cast<std::size_t>(out0) * kHidden);
    float* y_base = is_k ? k_out : q_out;
    const unsigned y_stride = is_k ? kIndexDim : kIndexQWidth;
    const unsigned y_col0 = is_k ? (out0 - kIndexQWidth) : out0;

    auto load_stage = [&](unsigned k0, unsigned stage) {
        std::uint16_t* sa = reinterpret_cast<std::uint16_t*>(smem + stage * kStageBytes);
        std::uint16_t* sb = sa + BM * kSmemPitch;
        // BM*BK / 8 = 64*32/8 = 256 int4 copies, 2 per thread
#pragma unroll
        for (unsigned i = 0; i < 2U; ++i) {
            const unsigned idx = tid + i * 128U;
            const unsigned r = idx >> 2U, c8 = (idx & 3U) * 8U;
            const unsigned gr = row0 + r;
            if (gr < rows) cp16(sa + r * kSmemPitch + c8, hidden + static_cast<std::size_t>(gr) * kHidden + k0 + c8);
            else *reinterpret_cast<uint4*>(sa + r * kSmemPitch + c8) = make_uint4(0, 0, 0, 0);
            cp16(sb + r * kSmemPitch + c8, w_base + static_cast<std::size_t>(r) * kHidden + k0 + c8);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float acc[2][4][4] = {};
    constexpr unsigned kSteps = kHidden / BK;
    load_stage(0U, 0U);
    for (unsigned s = 0; s < kSteps; ++s) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const std::uint16_t* sa = reinterpret_cast<const std::uint16_t*>(smem + (s & 1U) * kStageBytes);
        const std::uint16_t* sb = sa + BM * kSmemPitch;
#pragma unroll
        for (unsigned ks = 0; ks < BK; ks += 16U) {
            unsigned a[2][4], b[4][2];
#pragma unroll
            for (unsigned m = 0; m < 2U; ++m) {
                const unsigned ar = wm * 32U + m * 16U + (lane & 15U);
                const unsigned ac = ks + ((lane >> 4U) * 8U);
                ldsm_x4(a[m], sa + ar * kSmemPitch + ac);
            }
#pragma unroll
            for (unsigned n = 0; n < 4U; ++n) {
                const unsigned br = wn * 32U + n * 8U + (lane & 7U);
                const unsigned bc = ks + (((lane >> 3U) & 1U) * 8U);
                ldsm_x2(b[n], sb + br * kSmemPitch + bc);
            }
#pragma unroll
            for (unsigned m = 0; m < 2U; ++m)
#pragma unroll
                for (unsigned n = 0; n < 4U; ++n)
                    mma_bf16(acc[m][n], a[m], b[n]);
        }
        __syncthreads();
        if (s + 1U < kSteps) load_stage((s + 1U) * BK, (s + 1U) & 1U);
    }
    const unsigned g = lane >> 2U, t = lane & 3U;
    auto rbf16 = [](float v) -> float {
        const std::uint32_t b = __float_as_uint(v);
        return __uint_as_float(((b + 0x7fffU + ((b >> 16) & 1U)) >> 16) << 16);
    };
#pragma unroll
    for (unsigned m = 0; m < 2U; ++m) {
        const unsigned r0 = row0 + wm * 32U + m * 16U + g;
        const unsigned r1 = r0 + 8U;
#pragma unroll
        for (unsigned n = 0; n < 4U; ++n) {
            const unsigned c = y_col0 + wn * 32U + n * 8U + 2U * t;
            if (r0 < rows) *reinterpret_cast<float2*>(y_base + static_cast<std::size_t>(r0) * y_stride + c) = make_float2(rbf16(acc[m][n][0]), rbf16(acc[m][n][1]));
            if (r1 < rows) *reinterpret_cast<float2*>(y_base + static_cast<std::size_t>(r1) * y_stride + c) = make_float2(rbf16(acc[m][n][2]), rbf16(acc[m][n][3]));
        }
    }
}

bool enabled() {
    static const bool on = envcfg::flag("STRIX_QRTX_QSA_IDX_TC", false);
    return on;
}
}  // namespace idx_tc

void indexer_projection(const std::uint16_t* hidden, std::uint32_t rows, const LayerWeights& w, float* index_query,
    float* index_key, cudaStream_t stream) {
    if (!rows) return;
    if (rows >= 32U && idx_tc::enabled() && (kIndexQWidth % idx_tc::BN == 0U) && (kIndexDim % idx_tc::BN == 0U) && (kHidden % idx_tc::BK == 0U)) {
        static bool attr_done = false;
        if (!attr_done) {
            check(cudaFuncSetAttribute(idx_tc::indexer_bf16_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       static_cast<int>(2U * idx_tc::kStageBytes)), "idx_tc smem");
            attr_done = true;
        }
        const dim3 grid((rows + idx_tc::BM - 1U) / idx_tc::BM, kIdxOutputs / idx_tc::BN);
        idx_tc::indexer_bf16_tc_kernel<<<grid, 128, 2U * idx_tc::kStageBytes, stream>>>(
            hidden, rows, w.index_q_proj, w.index_k_proj, index_query, index_key);
        check(cudaGetLastError(), "indexer bf16 tc launch");
        return;
    }
    static const bool attr = [] {
        check(cudaFuncSetAttribute(indexer_kernel<kIdxSlice>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kIdxSmem)), "indexer smem attr");
        check(cudaFuncSetAttribute(indexer_kernel<kIdxWide>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kIdxSmem)), "indexer smem attr");
        return true;
    }();
    (void)attr;
    if (rows <= kIdxRows && idx_wide_enabled())
        indexer_kernel<kIdxWide><<<dim3(1, kIdxOutputs / kIdxWide), 256, kIdxSmem, stream>>>(hidden, rows, w.index_q_proj, w.index_k_proj, index_query, index_key);
    else
    indexer_kernel<kIdxSlice><<<dim3((rows + kIdxRows - 1U) / kIdxRows, (kIdxOutputs + kIdxSlice - 1U) / kIdxSlice), 256, kIdxSmem, stream>>>(hidden, rows, w.index_q_proj, w.index_k_proj, index_query, index_key);
    check(cudaGetLastError(), "indexer launch");
}

void norm_rope(float* values, std::uint32_t rows, std::uint64_t row_stride, std::uint32_t heads, std::uint32_t head_dim,
    std::uint32_t head_stride, const float* norm, std::uint64_t first_position, const RopeTable* cs,
    const amdmath::Tables& tables, cudaStream_t stream) {
    if (!rows) return;
    if (head_dim != 128U && head_dim != 256U) throw std::invalid_argument("qwen_qsa norm_rope: head_dim 128 or 256");
    norm_rope_kernel<<<dim3(heads, rows), head_dim, 2U * head_dim * sizeof(float), stream>>>(values, row_stride, head_dim,
        head_stride, norm, first_position, cs, tables);
    check(cudaGetLastError(), "norm_rope launch");
}

void store_rows(const float* index_key, const float* k, const float* v, std::uint32_t rows, std::uint64_t first_position,
    const LayerState& state, cudaStream_t stream) {
    if (!rows) return;
    const dim3 grid(kKvWidth / 256U, rows);
    if (state.kv_fp16)
        store_kernel<true><<<grid, 256, 0, stream>>>(index_key, k, v, first_position, state.raw_index, state.kv);
    else
        store_kernel<false><<<grid, 256, 0, stream>>>(index_key, k, v, first_position, state.raw_index, state.kv);
    check(cudaGetLastError(), "store launch");
}

void block_pool(const std::uint16_t* raw_index, std::uint32_t first_block, std::uint32_t count, const float* index_k_norm,
    const RopeTable* cs, const amdmath::Tables& tables, float* pooled_keys, cudaStream_t stream) {
    if (!count) return;
    block_pool_kernel<<<count, kIndexDim, 0, stream>>>(raw_index, first_block, index_k_norm, cs, tables, pooled_keys);
    check(cudaGetLastError(), "block pool launch");
}

void block_scores(const float* index_query, std::uint32_t rows, std::uint64_t first_position, const float* pooled_keys,
    float* scores, std::uint32_t max_blocks, cudaStream_t stream) {
    block_scores_form(score_tree_enabled() ? ScoreForm::tree : ScoreForm::shuffle, index_query, rows, first_position, pooled_keys,
        scores, max_blocks, stream);
}

void block_scores_form(ScoreForm form, const float* index_query, std::uint32_t rows, std::uint64_t first_position,
    const float* pooled_keys, float* scores, std::uint32_t max_blocks, cudaStream_t stream) {
    if (!rows) return;
    if (first_position > std::numeric_limits<std::uint64_t>::max() - rows)
        throw std::invalid_argument("qwen_qsa block_scores: visible length exceeds uint64_t");
    const auto groups = (first_position + rows) / kRatio;
    if (groups <= kTopK) return;
    const selection::ScoreSegmentInput segment{rows, first_position, pooled_keys};
    ScoreMap map;
    const selection::SegmentScoreShape shape{rows, rows, max_blocks};
    if (!selection::pack_score_segments(std::span{&segment, 1U}, shape, kBlockScoreSpec, map))
        throw std::invalid_argument("qwen_qsa block_scores: invalid segment");
    const selection::SegmentRows input{{index_query, nullptr, scores, nullptr}, {kIndexQWidth, max_blocks, 0}, map};
    enqueue_block_scores(input, {rows, rows, static_cast<unsigned>(groups)},
        form == ScoreForm::tree && tree_aligned(index_query) && tree_aligned(pooled_keys), stream);
}

// The largest selected count of rows [first_position, first_position + rows) (kMaxSelected at most).
static std::uint32_t max_selected_count(std::uint64_t first_position, std::uint32_t rows) {
    std::uint32_t slots = 0;
    for (std::uint64_t p = first_position; p < first_position + rows && slots < kMaxSelected; ++p) slots = std::max(slots, selected_count(p));
    return slots;
}

bool block_scores_screened(const float* index_query, std::uint32_t rows, std::uint64_t first_position,
    const float* pooled_keys, float* scores, std::uint32_t max_blocks, void* scratch, std::size_t bytes,
    cudaStream_t stream) {
    if (!rows || first_position > std::numeric_limits<std::uint32_t>::max() - rows) return false;
    const auto groups = static_cast<unsigned>((first_position + rows) / kRatio);
    if (groups <= kTopK || groups > max_blocks || bytes < selection::screened_score_bytes(rows, groups)) return false;
    const selection::AffineRows input{{index_query, pooled_keys, scores, nullptr},
        {kIndexQWidth, max_blocks, 0}, static_cast<std::uint32_t>(first_position)};
    check(selection::enqueue_screened_scores(input, rows, groups, kBlockScoreSpec, scratch, bytes, stream),
        "screened block scores");
    return true;
}

void select_rows(float* scores, std::uint32_t max_blocks, std::uint32_t rows, std::uint64_t first_position,
    std::uint32_t* selected, cudaStream_t stream) {
    if (!rows) return;
    if (first_position > std::numeric_limits<std::uint32_t>::max() - rows)
        throw std::invalid_argument("qwen_qsa select_rows: visible length exceeds uint32_t");
    const selection::AffineRows affine{{nullptr, nullptr, scores, selected}, {0, max_blocks, kMaxSelected},
        static_cast<std::uint32_t>(first_position)};
    check(selection::enqueue_pick(affine, rows, kBlockPickSpec, stream), "select launch");
}

template <bool Fp16>
void attention_scores_storage(const float* q_gate, std::uint32_t rows, std::uint64_t first_position, const std::uint32_t* selected,
    const std::uint16_t* kv, float* scores, cudaStream_t stream) {
    if (!rows) return;
    const auto slots = max_selected_count(first_position, rows);
    static const bool wave = strix::envcfg::flag("STRIX_QSA_SCORE_WAVE", false);
    if (wave) {
        const auto waves = static_cast<std::uint64_t>(rows) * (kHeads / kG) * ((slots + kSlots - 1U) / kSlots);
        attention_score_kernel<Fp16><<<static_cast<std::uint32_t>((waves + 7U) / 8U), 256, 0, stream>>>(q_gate, rows, first_position,
            selected, kv, scores, slots);
    } else {
        attention_score_half_kernel<Fp16><<<dim3((slots + kRun - 1U) / kRun, kKvHeads, rows), 128, 0, stream>>>(q_gate, first_position,
            selected, kv, scores);
    }
    check(cudaGetLastError(), "score launch");
}
void attention_scores(const float* q_gate, std::uint32_t rows, std::uint64_t first_position, const std::uint32_t* selected,
    const std::uint16_t* kv, float* scores, cudaStream_t stream) {
    attention_scores_storage<false>(q_gate, rows, first_position, selected, kv, scores, stream);
}
void attention_softmax(std::uint32_t rows, std::uint64_t first_position, float* scores, const amdmath::Tables& tables, cudaStream_t stream) {
    if (!rows) return;
    softmax_kernel<<<dim3(kHeads, rows), 256, 0, stream>>>(scores, first_position, tables);
    check(cudaGetLastError(), "softmax launch");
}
template <bool Fp16>
void attention_values_storage(const float* q_gate, std::uint32_t rows, std::uint64_t first_position, const std::uint32_t* selected,
    const std::uint16_t* kv, const float* scores, float* attention_output, const amdmath::Tables& tables, cudaStream_t stream) {
    if (!rows) return;
    if (rows <= core::decode_rows_max() && decode_rows_enabled() && head_pipe_enabled())   // per-(head, row) blocks: any row count
        attention_output_head_pipe_kernel<Fp16><<<dim3(kHeads, rows), kOutThreads, 0, stream>>>(q_gate, first_position, selected, kv, scores,
            attention_output, tables);
    else if (rows <= core::decode_rows_max() && decode_rows_enabled())
        attention_output_head_kernel<Fp16><<<dim3(kHeads, rows), kOutThreads, 0, stream>>>(q_gate, first_position, selected, kv, scores,
            attention_output, tables);
    else
        attention_output_kernel<Fp16><<<dim3(kKvHeads, rows), kOutThreads, 0, stream>>>(q_gate, first_position, selected, kv, scores,
            attention_output, tables);
    check(cudaGetLastError(), "output launch");
}
void attention_values(const float* q_gate, std::uint32_t rows, std::uint64_t first_position, const std::uint32_t* selected,
    const std::uint16_t* kv, const float* scores, float* attention_output, const amdmath::Tables& tables, cudaStream_t stream) {
    attention_values_storage<false>(q_gate, rows, first_position, selected, kv, scores, attention_output, tables, stream);
}
template <bool Fp16>
void attention_fused_storage(const float* q_gate, std::uint32_t rows, std::uint64_t first_position,
    const std::uint32_t* selected, const std::uint16_t* kv, float* attention_output, const amdmath::Tables& tables,
    cudaStream_t stream);

template <bool Fp16>
void attention_storage(const float* q_gate, std::uint32_t rows, std::uint64_t first_position, const std::uint32_t* selected,
    const std::uint16_t* kv, float* scores, float* attention_output, const amdmath::Tables& tables, cudaStream_t stream) {
    // the decode shape keeps the per-head output kernels (attention_values); the fused form serves the prefill shape
    if (fused_enabled() && !(rows <= core::decode_rows_max() && decode_rows_enabled())) {
        attention_fused_storage<Fp16>(q_gate, rows, first_position, selected, kv, attention_output, tables, stream);
        return;
    }
    attention_scores_storage<Fp16>(q_gate, rows, first_position, selected, kv, scores, stream);
    attention_softmax(rows, first_position, scores, tables, stream);
    attention_values_storage<Fp16>(q_gate, rows, first_position, selected, kv, scores, attention_output, tables, stream);
}
namespace {
template <bool Fp16 = false>
void fused_smem_attr() {
    static const bool attr = [] {
        check(cudaFuncSetAttribute(attention_fused_kernel<Fp16>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(fused_smem_bytes(kMaxSelected))), "fused smem attr");
        return true;
    }();
    (void)attr;
}
}  // namespace
template <bool Fp16>
void attention_fused_storage(const float* q_gate, std::uint32_t rows, std::uint64_t first_position, const std::uint32_t* selected,
    const std::uint16_t* kv, float* attention_output, const amdmath::Tables& tables, cudaStream_t stream) {
    if (!rows) return;
    fused_smem_attr<Fp16>();
    attention_fused_kernel<Fp16><<<dim3(kKvHeads, rows), kFusedThreads, fused_smem_bytes(max_selected_count(first_position, rows)), stream>>>(
        q_gate, first_position, selected, kv, attention_output, tables);
    check(cudaGetLastError(), "fused attention launch");
}
void attention(const float* q_gate, std::uint32_t rows, std::uint64_t first_position, const std::uint32_t* selected,
    const std::uint16_t* kv, float* scores, float* attention_output, const amdmath::Tables& tables, cudaStream_t stream, bool mma) {
    if (mma) { attention_mma(q_gate, rows, first_position, selected, kv, scores, attention_output, stream); return; }
    attention_storage<false>(q_gate, rows, first_position, selected, kv, scores, attention_output, tables, stream);
}

void attention_fused(const float* q_gate, std::uint32_t rows, std::uint64_t first_position, const std::uint32_t* selected,
    const std::uint16_t* kv, float* attention_output, const amdmath::Tables& tables, cudaStream_t stream) {
    attention_fused_storage<false>(q_gate, rows, first_position, selected, kv, attention_output, tables, stream);
}

std::size_t attention_mma_workspace_bytes(std::uint32_t rows) {
    const auto tiles = rows ? 1U + (rows - 1U) / QsaRowgroup::Rows : 0U;
    return rg::workspace_bytes<QsaRowgroup>(tiles);
}
void prepare_attention_mma() {
    rg::prepare_rowgroup<QsaRowgroup>();
}
void enqueue_attention_mma(const float* q_gate, std::uint32_t rows, std::uint64_t first_position,
    const std::uint32_t* selected, const std::uint16_t* kv, void* workspace, float* attention_output,
    cudaStream_t stream) {
    const QsaRowgroup p{q_gate, first_position, selected, kv, attention_output, rows};
    rg::enqueue_rowgroup(p, kKvHeads, workspace, attention_mma_workspace_bytes(rows), stream);
}
namespace {
// Keep direct eager callers working. Streaming engine enqueues use the explicit
// prepare call at context setup. A direct captured call must be warmed first.
void prepare_attention_mma_if_eager(cudaStream_t stream) {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (stream != nullptr && stream != cudaStreamLegacy)
        check(cudaStreamIsCapturing(stream, &capture), "rowgroup capture status");
    if (capture == cudaStreamCaptureStatusNone) prepare_attention_mma();
}
}  // namespace

void attention_mma(const float* q_gate, std::uint32_t rows, std::uint64_t first_position, const std::uint32_t* selected,
    const std::uint16_t* kv, void* workspace, float* attention_output, cudaStream_t stream) {
    if (!rows) return;
    prepare_attention_mma_if_eager(stream);
    enqueue_attention_mma(q_gate, rows, first_position, selected, kv, workspace, attention_output, stream);
}

void layer_core_prepared(const RowBuffers& b, std::uint32_t rows, std::uint64_t first_position, const LayerWeights& w,
    const LayerState& state, const RopeTable* cs, const amdmath::Tables& tables, Workspace& ws, cudaStream_t stream, bool mma_attention) {
    if (!rows) return;
    if (first_position + rows > static_cast<std::uint64_t>(ws.max_blocks) * kRatio + kRatio)
        throw std::invalid_argument("qwen_qsa layer_core: workspace too small for the positions");
    if (state.kv_fp16 && mma_attention)
        throw std::invalid_argument("QSA FP16 K/V requires the FP32 attention body");
    indexer_projection(b.hidden, rows, w, b.index_query, b.index_key, stream);
    // H:4588-4599: index_q, q, k norms (each row only touches its own values; launch order irrelevant).
    norm_rope(b.index_query, rows, kIndexQWidth, kIndexHeads, kIndexDim, kIndexDim, w.index_q_norm, first_position, cs, tables, stream);
    norm_rope(b.q_gate, rows, kQGateWidth, kHeads, kHeadDim, kHeadDim * 2U, w.q_norm, first_position, cs, tables, stream);
    norm_rope(b.k, rows, kKvWidth, kKvHeads, kHeadDim, kHeadDim, w.k_norm, first_position, cs, tables, stream);
    // Every row's state before any row attends: rows read only positions <= their own, so storing the whole range first
    // equals the HIP group-by-group order (H:5148-5159).
    store_rows(b.index_key, b.k, b.v, rows, first_position, state, stream);
    const auto last_complete = static_cast<std::uint32_t>((first_position + rows) / kRatio);
    float* pooled = state.pooled ? state.pooled : ws.pooled_keys;
    if (last_complete > kTopK) {
        if (last_complete > ws.max_blocks) throw std::invalid_argument("qwen_qsa layer_core: max_blocks");
        std::uint32_t first = 0;
        if (state.pooled) first = std::min(*state.pooled_valid, static_cast<std::uint32_t>(first_position / kRatio));
        if (last_complete > first) block_pool(state.raw_index, first, last_complete - first, w.index_k_norm, cs, tables, pooled, stream);
        if (state.pooled) *state.pooled_valid = last_complete;
    }
    for (std::uint32_t c = 0; c < rows; c += ws.chunk_rows) {
        const auto n = std::min(ws.chunk_rows, rows - c);
        const auto p0 = first_position + c;
        const auto* query = b.index_query + static_cast<std::uint64_t>(c) * kIndexQWidth;
        static const bool screen = envcfg::flag("STRIX_QRTX_QSA_SCORE_SCREEN", false, EnvFlagMatch::exact);
        constexpr unsigned screen_min_groups = 16384U;
        constexpr unsigned screen_min_rows = 32U;
        const auto score_scratch_bytes = std::size_t{ws.chunk_rows} * kHeads * kMaxSelected * sizeof(float);
        if (!(screen && n >= screen_min_rows && (p0 + n) / kRatio >= screen_min_groups &&
            block_scores_screened(query, n, p0, pooled, ws.block_scores, ws.max_blocks, ws.scores, score_scratch_bytes, stream)))
            block_scores(query, n, p0, pooled, ws.block_scores, ws.max_blocks, stream);
        select_rows(ws.block_scores, ws.max_blocks, n, p0, ws.selected, stream);
        const auto* q_gate = b.q_gate + static_cast<std::uint64_t>(c) * kQGateWidth;
        auto* out = b.attention_output + static_cast<std::uint64_t>(c) * kAttnWidth;
        if (mma_attention) enqueue_attention_mma(q_gate, n, p0, ws.selected, state.kv, ws.scores, out, stream);
        else if (state.kv_fp16) attention_storage<true>(q_gate, n, p0, ws.selected, state.kv, ws.scores, out, tables, stream);
        else attention_storage<false>(q_gate, n, p0, ws.selected, state.kv, ws.scores, out, tables, stream);
    }
}

void layer_core(const RowBuffers& b, std::uint32_t rows, std::uint64_t first_position, const LayerWeights& w,
    const LayerState& state, const RopeTable* cs, const amdmath::Tables& tables, Workspace& ws, cudaStream_t stream, bool mma_attention) {
    if (rows && mma_attention) prepare_attention_mma_if_eager(stream);
    layer_core_prepared(b, rows, first_position, w, state, cs, tables, ws, stream, mma_attention);
}

bool prepare_multi(const SegmentState* segs, std::uint32_t n, const Workspace& ws, SegmentMap& map, MultiShape& shape,
    std::uint32_t* valid_after) {
    if (n == 0 || n > kMaxSegments) throw std::invalid_argument("qwen_qsa layer_core_multi: 1..8 segments");
    static const bool score_wave = strix::envcfg::flag("STRIX_QSA_SCORE_WAVE", false);
    // Every check and the whole segment map before the first launch; the host pooled-valid counts are written only after
    // the launches (a throw here leaves the sessions as they were).
    map = SegmentMap{};
    map.n = n;
    std::uint32_t rows = 0, max_rows = 0, min_rows = 0xffffffffU;
    for (std::uint32_t i = 0; i < n; ++i) {
        const auto& g = segs[i];
        if (g.state.kv_fp16 != segs[0].state.kv_fp16)
            throw std::invalid_argument("QSA window has mixed K/V storage");
        if (g.rows == 0) throw std::invalid_argument("qwen_qsa layer_core_multi: empty segment");
        if (g.first_position > std::numeric_limits<std::uint32_t>::max() - g.rows ||
            g.first_position + g.rows > static_cast<std::uint64_t>(ws.max_blocks) * kRatio + kRatio)
            throw std::invalid_argument("qwen_qsa layer_core: workspace too small for the positions");
        if (!g.state.pooled && n > 1) throw std::invalid_argument("qwen_qsa layer_core_multi: sessions need their own pooled cache");
        if (static_cast<std::uint32_t>((g.first_position + g.rows) / kRatio) > ws.max_blocks && (g.first_position + g.rows) / kRatio > kTopK)
            throw std::invalid_argument("qwen_qsa layer_core: max_blocks");
        map.first_row[i] = rows;
        map.position[i] = g.first_position;
        map.kv[i] = g.state.kv;
        map.raw_index[i] = g.state.raw_index;
        rows += g.rows;
        max_rows = std::max(max_rows, g.rows);
        min_rows = std::min(min_rows, g.rows);
    }
    map.first_row[n] = rows;
    shape = MultiShape{};
    // the output kernel per-segment layer_core chooses for each segment (head kernel: <= 8 rows with the decode kernels on);
    // the multi launch needs one choice for all, else per segment
    const bool head_all = max_rows <= core::decode_rows_max() && decode_rows_enabled(), rows_all = !decode_rows_enabled() || min_rows > core::decode_rows_max();
    if (rows > ws.chunk_rows || score_wave || !(head_all || rows_all)) return false;  // outside the multi-launch shapes
    // pooled keys per session (host-side valid counts, as layer_core), block-score waves, attention slots
    std::uint32_t pool = 0, waves = 0, slots = 0, tree_x = 0, tree_y = 0;
    for (std::uint32_t i = 0; i < n; ++i) {
        const auto& g = segs[i];
        const auto last_complete = static_cast<std::uint32_t>((g.first_position + g.rows) / kRatio);
        map.pooled[i] = g.state.pooled ? g.state.pooled : ws.pooled_keys;
        map.pool_begin[i] = pool;
        map.pool_first[i] = 0;
        valid_after[i] = g.state.pooled ? *g.state.pooled_valid : 0U;
        if (last_complete > kTopK) {
            std::uint32_t first = 0;
            if (g.state.pooled) first = std::min(*g.state.pooled_valid, static_cast<std::uint32_t>(g.first_position / kRatio));
            map.pool_first[i] = first;
            if (last_complete > first) pool += last_complete - first;
            valid_after[i] = last_complete;
        }
        // block scores: as block_scores() for this segment's rows
        map.score_begin[i] = waves;
        const auto scored = last_complete;  // (first_position + rows) / kRatio: complete blocks of the segment's last row
        map.scored[i] = scored;
        if (scored > kTopK) {
            waves += static_cast<std::uint32_t>((g.rows + kScoreRowsPerWave - 1U) / kScoreRowsPerWave * ((scored + 31U) / 32U));
            tree_x = std::max(tree_x, (g.rows + kTreeRows - 1U) / kTreeRows);
            tree_y = std::max(tree_y, (scored + kTreeSeg - 1U) / kTreeSeg);
        }
        for (std::uint64_t p = g.first_position; p < g.first_position + g.rows && slots < kMaxSelected; ++p) slots = std::max(slots, selected_count(p));
    }
    map.pool_begin[n] = pool;
    map.score_begin[n] = waves;
    shape.rows = rows;
    shape.head_all = head_all;
    shape.kv_fp16 = segs[0].state.kv_fp16;
    shape.pool_grid = pool;
    shape.score_grid = (waves + 7U) / 8U;
    shape.tree_grid = dim3(tree_x, tree_y, n);
    for (std::uint32_t i = 0; i < n; ++i) shape.tree_aligned = shape.tree_aligned && tree_aligned(map.pooled[i]);
    shape.slot_runs = (slots + kRun - 1U) / kRun;
    return true;
}

namespace {
selection::SegmentScoreShape score_shape(const MultiShape& shape, const Workspace& ws) {
    // The existing Qwen shape records rounded launch extents.
    const auto max_rows = std::min<std::uint64_t>(shape.rows, std::uint64_t{shape.tree_grid.x} * kTreeRows);
    const auto groups = std::min<std::uint64_t>(ws.max_blocks, std::uint64_t{shape.tree_grid.y} * kTreeSeg);
    return {shape.rows, static_cast<unsigned>(max_rows), static_cast<unsigned>(groups)};
}

ScoreMap pack_scores(const SegmentMap& map, const Workspace& ws, std::uint32_t rows) {
    selection::ScoreSegmentInput input[kMaxSegments]{};
    for (std::uint32_t i = 0; i < map.n; ++i)
        input[i] = {map.first_row[i + 1U] - map.first_row[i], map.position[i], map.pooled[i]};
    ScoreMap packed;
    // A dense prefix can have more groups than its unused score storage.
    if (!selection::pack_score_segments(std::span<const selection::ScoreSegmentInput>{input, map.n},
            {rows, rows, std::max(ws.max_blocks, kTopK)}, kBlockScoreSpec, packed))
        throw std::invalid_argument("qwen_qsa layer_core_multi: invalid score segments");
    return packed;
}

// The public launcher also accepts an older, state-only device descriptor.
// Project its fields into K5B's segment layout. Capture reads the fixed count
// and shuffle grid from MultiShape; only device code reads the replay payload.
struct StateMapScoreView {
    static constexpr auto capacity = kMaxSegments;
    struct Count {
        const SegmentMap* device;
        unsigned captured;
        __host__ __device__ operator unsigned() const {
#if defined(__CUDA_ARCH__)
            return device->n;
#else
            return captured;
#endif
        }
    } count;
    struct Segments {
        const SegmentMap* device;
        __host__ __device__ selection::detail::ScoreSegment operator[](unsigned i) const {
#if defined(__CUDA_ARCH__)
            return {device->position[i], device->pooled[i], device->first_row[i],
                device->first_row[i + 1U] - device->first_row[i], device->scored[i], device->score_begin[i + 1U]};
#else
            // A nonzero marker keeps the node in the graph even for a cold
            // descriptor. launch_multi supplies the fixed shuffle budget.
            (void)i;
            return {.wave_end = 1};
#endif
        }
    } segments;
};

template <bool Fp16, class MapArg, class ScoreArg>
void launch_multi(const RowBuffers& b, MapArg map, ScoreArg score_map, const MultiShape& shape, const LayerWeights& w,
    const RopeTable* cs, const amdmath::Tables& tables, Workspace& ws, cudaStream_t stream) {
    const auto rows = shape.rows;
    indexer_projection(b.hidden, rows, w, b.index_query, b.index_key, stream);  // row-wise
    norm_rope_multi_kernel<<<dim3(kIndexHeads, rows), kIndexDim, 2U * kIndexDim * sizeof(float), stream>>>(b.index_query, kIndexQWidth,
        kIndexDim, kIndexDim, w.index_q_norm, map, cs, tables);
    norm_rope_multi_kernel<<<dim3(kHeads, rows), kHeadDim, 2U * kHeadDim * sizeof(float), stream>>>(b.q_gate, kQGateWidth, kHeadDim,
        kHeadDim * 2U, w.q_norm, map, cs, tables);
    norm_rope_multi_kernel<<<dim3(kKvHeads, rows), kHeadDim, 2U * kHeadDim * sizeof(float), stream>>>(b.k, kKvWidth, kHeadDim, kHeadDim,
        w.k_norm, map, cs, tables);
    check(cudaGetLastError(), "norm_rope multi launch");
    store_multi_kernel<Fp16><<<dim3(kKvWidth / 256U, rows), 256, 0, stream>>>(b.index_key, b.k, b.v, map);
    check(cudaGetLastError(), "store multi launch");
    if (shape.pool_grid) {
        block_pool_multi_kernel<<<shape.pool_grid, kIndexDim, 0, stream>>>(map, w.index_k_norm, cs, tables);
        check(cudaGetLastError(), "block pool multi launch");
    }
    const selection::SegmentRows input{{b.index_query, nullptr, ws.block_scores, ws.selected},
        {kIndexQWidth, ws.max_blocks, kMaxSelected}, score_map};
    if (shape.score_grid)
        enqueue_block_scores(input, score_shape(shape, ws),
            score_tree_enabled() && shape.tree_aligned && tree_aligned(b.index_query), stream, shape.score_grid);
    check(selection::enqueue_pick(input, rows, kBlockPickSpec, stream), "select multi launch");
    if (!shape.head_all && fused_enabled()) {   // a prefill-shaped segment: the exact fused form (same bits as below)
        fused_smem_attr<Fp16>();
        const auto slots = std::min<std::uint32_t>(shape.slot_runs * kRun, kMaxSelected);
        attention_fused_multi_kernel<Fp16><<<dim3(kKvHeads, rows), kFusedThreads, fused_smem_bytes(slots), stream>>>(b.q_gate, map,
            ws.selected, b.attention_output, tables);
        check(cudaGetLastError(), "fused attention multi launch");
        return;
    }
    attention_score_half_multi_kernel<Fp16><<<dim3(shape.slot_runs, kKvHeads, rows), 128, 0, stream>>>(b.q_gate, map, ws.selected, ws.scores);
    check(cudaGetLastError(), "score multi launch");
    softmax_multi_kernel<<<dim3(kHeads, rows), 256, 0, stream>>>(ws.scores, map, tables);
    check(cudaGetLastError(), "softmax multi launch");
    // keyed on the segment rows (as per-segment layer_core), not on the window total
    if (shape.head_all && head_pipe_enabled())
        attention_output_head_multi_pipe_kernel<Fp16><<<dim3(kHeads, rows), kOutThreads, 0, stream>>>(b.q_gate, map, ws.selected, ws.scores,
            b.attention_output, tables);
    else if (shape.head_all)
        attention_output_head_multi_kernel<Fp16><<<dim3(kHeads, rows), kOutThreads, 0, stream>>>(b.q_gate, map, ws.selected, ws.scores,
            b.attention_output, tables);
    else
        attention_output_multi_kernel<Fp16><<<dim3(kKvHeads, rows), kOutThreads, 0, stream>>>(b.q_gate, map, ws.selected, ws.scores,
            b.attention_output, tables);
    check(cudaGetLastError(), "output multi launch");
}
}  // namespace

void layer_core_multi(const RowBuffers& b, const SegmentState* segs, std::uint32_t n, const LayerWeights& w, const RopeTable* cs,
    const amdmath::Tables& tables, Workspace& ws, cudaStream_t stream) {
    SegmentMap map{};
    MultiShape shape{};
    std::uint32_t valid_after[kMaxSegments] = {};
    if (!prepare_multi(segs, n, ws, map, shape, valid_after)) {  // outside the multi-launch shapes: one call per segment
        for (std::uint32_t i = 0; i < n; ++i) {
            const std::uint64_t r = map.first_row[i];
            const RowBuffers sb{b.hidden + r * kHidden, b.q_gate + r * kQGateWidth, b.k + r * kKvWidth, b.v + r * kKvWidth,
                                b.index_query + r * kIndexQWidth, b.index_key + r * kIndexDim, b.attention_output + r * kAttnWidth};
            layer_core(sb, segs[i].rows, segs[i].first_position, w, segs[i].state, cs, tables, ws, stream);
        }
        return;
    }
    const auto scores = pack_scores(map, ws, shape.rows);
    if (shape.kv_fp16) launch_multi<true>(b, map, scores, shape, w, cs, tables, ws, stream);
    else launch_multi<false>(b, map, scores, shape, w, cs, tables, ws, stream);
    for (std::uint32_t i = 0; i < n; ++i)
        if (segs[i].state.pooled) *segs[i].state.pooled_valid = valid_after[i];
}

bool graph_shape(const std::uint32_t* seg_rows, std::uint32_t n, const Workspace& ws, MultiShape& shape, bool kv_fp16) {
    if (n == 0 || n > kMaxSegments) return false;
    static const bool score_wave = strix::envcfg::flag("STRIX_QSA_SCORE_WAVE", false);
    std::uint32_t rows = 0, max_rows = 0, min_rows = 0xffffffffU, waves = 0;
    const std::uint32_t chunks = (ws.max_blocks + 31U) / 32U;  // waves per row group at the workspace's last block
    for (std::uint32_t i = 0; i < n; ++i) {
        if (seg_rows[i] == 0) return false;
        rows += seg_rows[i];
        max_rows = std::max(max_rows, seg_rows[i]);
        min_rows = std::min(min_rows, seg_rows[i]);
        waves += (seg_rows[i] + kScoreRowsPerWave - 1U) / kScoreRowsPerWave * chunks;
    }
    const bool head_all = max_rows <= core::decode_rows_max() && decode_rows_enabled(), rows_all = !decode_rows_enabled() || min_rows > core::decode_rows_max();
    if (rows > ws.chunk_rows || score_wave || !(head_all || rows_all)) return false;
    int dev = 0, count = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        count <= 0) return false;
    const auto sms = static_cast<std::uint32_t>(count);
    shape.rows = rows;
    shape.head_all = head_all;
    shape.kv_fp16 = kv_fp16;
    // Replay may start with a cold pool, regardless of the window's row count. Empty CTAs exit in the existing kernel.
    shape.pool_grid = 2U * sms;
    shape.score_grid = std::max(1U, std::min((waves + 7U) / 8U, 2U * sms));   // grid-stride beyond
    shape.tree_grid = dim3((max_rows + kTreeRows - 1U) / kTreeRows, (ws.max_blocks + kTreeSeg - 1U) / kTreeSeg, n);
    shape.slot_runs = (kMaxSelected + kRun - 1U) / kRun;                      // runs past a row's selected count return at once
    return true;
}

void layer_core_device(const RowBuffers& b, const ReplaySegmentMap* device_map, const MultiShape& shape, const LayerWeights& w,
    const RopeTable* cs, const amdmath::Tables& tables, Workspace& ws, cudaStream_t stream) {
    if (shape.kv_fp16) launch_multi<true>(b, &device_map->state, &device_map->score, shape, w, cs, tables, ws, stream);
    else launch_multi<false>(b, &device_map->state, &device_map->score, shape, w, cs, tables, ws, stream);
}

void layer_core_device(const RowBuffers& b, const SegmentMap* device_map, const MultiShape& shape, const LayerWeights& w,
    const RopeTable* cs, const amdmath::Tables& tables, Workspace& ws, cudaStream_t stream) {
    const StateMapScoreView scores{{device_map, shape.tree_grid.z}, {device_map}};
    if (shape.kv_fp16) launch_multi<true>(b, device_map, scores, shape, w, cs, tables, ws, stream);
    else launch_multi<false>(b, device_map, scores, shape, w, cs, tables, ws, stream);
}

void prepare_replay(const SegmentState* segs, std::uint32_t n, const Workspace& ws, ReplaySegmentMap& map) {
    MultiShape shape{};
    std::uint32_t valid_after[kMaxSegments] = {};
    if (!prepare_multi(segs, n, ws, map.state, shape, valid_after))
        throw std::logic_error("qwen_qsa prepare_replay: window outside the captured multi-launch shape");
    // a captured graph keeps the scorer chosen at capture: refuse pooled keys the captured tree scorer cannot read
    if (score_tree_enabled() && !shape.tree_aligned)
        throw std::logic_error("qwen_qsa prepare_replay: pooled keys not 16-B aligned for the captured tree scorer");
    map.score = pack_scores(map.state, ws, shape.rows);
    for (std::uint32_t i = 0; i < n; ++i)
        if (segs[i].state.pooled) *segs[i].state.pooled_valid = valid_after[i];
}

void prepare_replay(const SegmentState* segs, std::uint32_t n, const Workspace& ws, SegmentMap& map) {
    ReplaySegmentMap replay;
    prepare_replay(segs, n, ws, replay);
    map = replay.state;
}

}  // namespace strix::cuda::qwen_qsa
