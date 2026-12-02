// Dense rows 1..32 on tensor cores: BF16 mma.sync m16n8k16 (FP32 accumulate). The FP32 activation is split exactly into three
// bf16 terms (hi + mid + lo = x, products with bf16 weights exact in FP32), accumulated lo, mid, hi. Fixed order (independent of
// the row count: rows ride the N dimension, every output element is its own accumulator): the K axis is cut into blocks of 32;
// warp w (of 8) owns groups of U consecutive blocks (U = 4 bf16, 8 q8_0): blocks U(8i+w) .. U(8i+w)+U-1 for i = 0, 1, ... (blocks ascending); inside a block two k16 steps, each with its terms; the 8 warp partials are summed in
// ascending warp order. q8_0: int8 values are exact in bf16; each 32-block partial starts from zero and is folded into the
// running sum as tot = tot + fl(d * part), blocks ascending per warp. Thread-level k permutation: thread q of a quad owns 8
// consecutive k of the 32-block (same permutation for A and B, so the sum is unchanged).
#include "strix/device/decode_geometry.hpp"
#include "dense_mma.hpp"
#include "rows_bf16_narrow.cuh"
#include "core/dense_bf16_narrow_plan.hpp"
#include "controller_block_cuda.hpp"
#include "core/controller_mix.hpp"
#include "core/residual_mix.hpp"
#include "ops/norm/norm_device.hpp"
#include "../norms/row_math.cuh"
#include "strix/attn/group_indexer.hpp"
#include "strix/core/rows.hpp"
#include "strix/weight/registry.hpp"

#include "../common.cuh"
#include "../step_rows.cuh"

#include <algorithm>
#include <limits>

namespace strix::cuda_core {
namespace {

struct MmaArgs {
    const void* w[kMmaMaxMulti];
    float* y[kMmaMaxMulti];
    std::uint32_t out[kMmaMaxMulti];
    std::uint32_t tile_end[kMmaMaxMulti];
};

struct Sp4MmaArgs {
    MmaArgs mma;
    int base[kMmaMaxMulti];
};

namespace rows = core::rows;

// Keep the native kernel parameter type and its layout stable.
struct MmaGroupArgs : MmaGroupTable {};
static_assert(sizeof(MmaGroupArgs) == sizeof(MmaGroupTable));

__device__ __forceinline__ void mma16816(float* c, const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// low half = lo_val, high half = hi_val (round to nearest even)
__device__ __forceinline__ std::uint32_t pack_bf16(float lo_val, float hi_val) {
    std::uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi_val), "f"(lo_val));
    return r;
}

#if defined(STRIX_CUDA_EXPERIMENTAL_MMA_PDL_PREFETCH)
constexpr bool kPrefetchMmaWeights = true;
#else
constexpr bool kPrefetchMmaWeights = false;
#endif

// L2 prefetch of the tile's 16 contiguous weight rows before pdl_wait: the weights do not depend on the predecessor, so
// they stream while it still runs and the K chains after the wait read L2 instead of DRAM. No arithmetic changes. Row
// CTAs of one tile (grid.y > 1) share it; the first one prefetches.
template <WeightFormat F>
__device__ __forceinline__ void prefetch_tile(const void* base, std::uint32_t in, std::uint32_t o0) {
    if (blockIdx.y != 0) return;
    const std::uint32_t row_bytes = F == WeightFormat::bf16 ? in * 2U : (in >> 5) * 34U;
    // 16 rows in 32 bits; a row of 2^28 bytes or more (no real shape) skips the hint.
    const std::uint32_t bytes = row_bytes < (1U << 28) ? row_bytes * core::rows::kTileOut : 0U;
    const char* p = static_cast<const char*>(base) + std::size_t{o0} * row_bytes;
    for (std::uint32_t off = threadIdx.x * 128U; off < bytes; off += 256U * 128U)  // the 256-thread tile CTA
        asm volatile("prefetch.global.L2 [%0];" ::"l"(p + off));
}

// x terms of 8 consecutive k for one activation row: t[term][word] (term 0 = hi, 1 = mid, 2 = lo), word w = elements 2w, 2w+1.
template <int TERMS>
__device__ __forceinline__ void split8(const float* xp, bool valid, std::uint32_t (&t)[3][4]) {
    float v[8];
    if (valid) {
        const float4 a = reinterpret_cast<const float4*>(xp)[0], b = reinterpret_cast<const float4*>(xp)[1];
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = 0.0f;
    }
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        t[0][w] = pack_bf16(v[2 * w], v[2 * w + 1]);
        t[1][w] = t[2][w] = 0;
        if constexpr (TERMS > 1) {
            const float r0 = __fsub_rn(v[2 * w], __uint_as_float(t[0][w] << 16));
            const float r1 = __fsub_rn(v[2 * w + 1], __uint_as_float(t[0][w] & 0xFFFF0000u));
            t[1][w] = pack_bf16(r0, r1);
            if constexpr (TERMS > 2)
                t[2][w] = pack_bf16(__fsub_rn(r0, __uint_as_float(t[1][w] << 16)), __fsub_rn(r1, __uint_as_float(t[1][w] & 0xFFFF0000u)));
        }
    }
}

// Raw weight data of one k32 block for the thread's two rows (g and g + 8).
template <WeightFormat F>
struct WLoad {
    uint4 u[2];             // bf16: 8 elements as 4 words
    std::uint32_t q[2][2];  // q8: 8 int8 as two words
    float d[2];             // q8 scales
};

template <WeightFormat F>
__device__ __forceinline__ void wload(WLoad<F>& l, const void* base, std::uint32_t in, std::uint32_t o0, int g, int qd, std::uint32_t kb,
                                      const unsigned char* sbase, int ub) {
    if constexpr (F == WeightFormat::bf16) {
        const uint4* p = reinterpret_cast<const uint4*>(static_cast<const std::uint16_t*>(base) + static_cast<std::size_t>(o0 + g) * in) + kb * 4 + qd;
        l.u[0] = __ldg(p);
        l.u[1] = __ldg(p + in);  // row + 8: 8 * in elements = in uint4
    } else {
        const std::size_t rb = static_cast<std::size_t>(in >> 5) * 34;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const std::uint16_t* p = reinterpret_cast<const std::uint16_t*>(
                sbase != nullptr ? sbase + (g + 8 * h) * 272 + ub * 34 : static_cast<const unsigned char*>(base) + (o0 + g + 8 * h) * rb + kb * 34);
            l.d[h] = __half2float(__ushort_as_half(*p));
            const std::uint16_t* q = p + 1 + 4 * qd;
            const std::uint32_t v0 = q[0], v1 = q[1], v2 = q[2], v3 = q[3];
            l.q[h][0] = v0 | (v1 << 16);
            l.q[h][1] = v2 | (v3 << 16);
        }
    }
}

// the 4 words of the thread's 8 elements of row half h
template <WeightFormat F>
__device__ __forceinline__ void a_words(const WLoad<F>& l, int h, std::uint32_t (&w)[4]) {
    if constexpr (F == WeightFormat::bf16) {
        const uint4 u = l.u[h];
        w[0] = u.x; w[1] = u.y; w[2] = u.z; w[3] = u.w;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const std::uint32_t v = l.q[h][i >> 1] >> (16 * (i & 1));
            w[i] = pack_bf16(static_cast<float>(static_cast<std::int8_t>(v & 0xFF)), static_cast<float>(static_cast<std::int8_t>((v >> 8) & 0xFF)));
        }
    }
}

// Fixed-table SP4 expands exactly to BF16. Keep the codes and scales packed in global memory.
__device__ __forceinline__ float sp4_value(std::uint32_t code, float scale) {
    const auto magnitude = static_cast<unsigned>((weight::sp::kPackedDefaultSp4Table >> (8U * (code & 7U))) & 255U);
    return __fmul_rn(static_cast<float>(magnitude), (code & 8U) ? -scale : scale);
}

__device__ __forceinline__ void wload_sp4(WLoad<WeightFormat::bf16>& load, const void* base,
                                          unsigned in, unsigned out, unsigned o0, int g, int qd, unsigned kb, int exponent) {
    using Storage = weight::sp::SP4Storage;
    const auto row_bytes = Storage::row_bytes(in);
    const auto* block = static_cast<const std::uint8_t*>(base) +
        std::size_t{kb / Storage::groups} * Storage::bytes;
    const unsigned group = kb % Storage::groups;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const unsigned col = o0 + g + 8 * h;
        const auto* row = block + (col < out ? col : o0) * row_bytes;
        const auto* codes = row + (group * Storage::group / 2U) + 4 * qd;
        const auto packed = __ldg(reinterpret_cast<const std::uint32_t*>(codes));
        const float scale = __uint_as_float(weight::sp::scale_bits(Storage::scale_byte(row, group), exponent));
        std::uint32_t words[4];
#pragma unroll
        for (unsigned i = 0; i < 4U; ++i) {
            const unsigned pair = packed >> (8U * i);
            words[i] = pack_bf16(sp4_value(pair & 15U, scale), sp4_value((pair >> 4U) & 15U, scale));
        }
        load.u[h] = make_uint4(words[0], words[1], words[2], words[3]);
    }
}

template <WeightFormat F, int NT, int TERMS, int U, bool SplitOutputs = false, bool Sp4 = false>
__device__ __forceinline__ void mma_dot(const void* base, std::uint32_t in, std::uint32_t o0, const float* x, std::uint32_t rows, int warp,
                                        int g, int qd, float (&tot)[NT][4], uint4* stg, int lane, bool upper = false,
                                        int exponent = 0, unsigned outputs = 0U) {
    const std::uint32_t nkb = in >> 5;
    const bool staged = F == WeightFormat::q8_0 && (in & 255) == 0;  // rows 16 B aligned: stage 16 rows x 8 blocks (272 B each) through smem
    for (std::uint32_t kb0 = warp * U; kb0 < nkb; kb0 += 8 * U) {
        const unsigned char* sbase = nullptr;
        if constexpr (F == WeightFormat::q8_0) {
            if (staged) {
                const std::size_t rb = static_cast<std::size_t>(nkb) * 34;
                uint4 v[9];
#pragma unroll
                for (int t = 0; t < 9; ++t) {
                    const int j = lane + 32 * t, r = j / 17, c = j % 17;
                    if (j < 272) v[t] = __ldg(reinterpret_cast<const uint4*>(static_cast<const unsigned char*>(base) + (o0 + r) * rb + kb0 * 34) + c);
                }
                __syncwarp();
#pragma unroll
                for (int t = 0; t < 9; ++t)
                    if (lane + 32 * t < 272) stg[lane + 32 * t] = v[t];
                __syncwarp();
                sbase = reinterpret_cast<const unsigned char*>(stg);
            }
        }
        WLoad<F> l[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const std::uint32_t kb = kb0 + u;
            if (kb < nkb) {
                if constexpr (Sp4) {
                    wload_sp4(l[u], base, in, outputs, o0, g, qd, kb, exponent);
                } else if constexpr (SplitOutputs) {
                    static_assert(F == WeightFormat::bf16);
                    const auto* p = reinterpret_cast<const uint4*>(
                        static_cast<const std::uint16_t*>(base) + static_cast<std::size_t>(o0 + g) * in) + kb * 4 + qd;
                    const uint4 weights = __ldg(p);
                    l[u].u[0] = upper ? uint4{} : weights;
                    l[u].u[1] = upper ? weights : uint4{};
                } else {
                    wload<F>(l[u], base, in, o0, g, qd, kb, sbase, u);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const std::uint32_t kb = kb0 + u;
            if (kb >= nkb) break;
            std::uint32_t aw[2][4];
            a_words<F>(l[u], 0, aw[0]);
            a_words<F>(l[u], 1, aw[1]);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                std::uint32_t t[3][4];
                const std::uint32_t r = nt * 8 + g;
                split8<TERMS>(x + static_cast<std::size_t>(r) * in + kb * 32 + 8 * qd, r < rows, t);
                float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float* c = (F == WeightFormat::bf16) ? tot[nt] : part;
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const std::uint32_t a[4] = {aw[0][2 * s], aw[1][2 * s], aw[0][2 * s + 1], aw[1][2 * s + 1]};
#pragma unroll
                    for (int tt = TERMS - 1; tt >= 0; --tt) mma16816(c, a, t[tt][2 * s], t[tt][2 * s + 1]);
                }
                if constexpr (F != WeightFormat::bf16) {
                    tot[nt][0] = __fadd_rn(tot[nt][0], __fmul_rn(l[u].d[0], part[0]));
                    tot[nt][1] = __fadd_rn(tot[nt][1], __fmul_rn(l[u].d[0], part[1]));
                    tot[nt][2] = __fadd_rn(tot[nt][2], __fmul_rn(l[u].d[1], part[2]));
                    tot[nt][3] = __fadd_rn(tot[nt][3], __fmul_rn(l[u].d[1], part[3]));
                }
            }
        }
    }
}

__device__ __forceinline__ int warp_id_of(int t) { return t >> 5; }

// Keep the arithmetic in each entry's scope. An inlined device function
// changed nvcc's thread-index range analysis and the legacy SASS.
// The staging area is reused for reduction. Element e = nt * 128 + o * 8 + c,
// where o is the output within the tile and c is the activation row within nt.
#define STRIX_MMA_TILE_BODY_WEIGHT(Sp4, Exponent) \
    float a0[NT][4], a1[NT][4]; \
_Pragma("unroll") \
    for (int nt = 0; nt < NT; ++nt) \
_Pragma("unroll") \
        for (int i = 0; i < 4; ++i) a0[nt][i] = a1[nt][i] = 0.0f; \
    if constexpr (kPrefetchMmaWeights) { \
        prefetch_tile<F>(wsel, in, o0); \
        if constexpr (FUSED) prefetch_tile<F>(w1, in, o0); \
    } \
    pdl_wait(); \
    mma_dot<F, NT, TERMS, U, false, Sp4>(wsel, in, o0, x, rows, warp, g, qd, a0, stg, lane, false, Exponent, out); \
    if constexpr (FUSED) { __syncwarp(); mma_dot<F, NT, TERMS, U>(w1, in, o0, x, rows, warp, g, qd, a1, stg, lane); } \
    __syncthreads(); \
_Pragma("unroll") \
    for (int nt = 0; nt < NT; ++nt) { \
        const int e0 = nt * 128 + g * 8 + 2 * qd, e2 = nt * 128 + (g + 8) * 8 + 2 * qd; \
        red[0][warp][e0] = a0[nt][0]; red[0][warp][e0 + 1] = a0[nt][1]; \
        red[0][warp][e2] = a0[nt][2]; red[0][warp][e2 + 1] = a0[nt][3]; \
        if constexpr (FUSED) { \
            red[1][warp][e0] = a1[nt][0]; red[1][warp][e0 + 1] = a1[nt][1]; \
            red[1][warp][e2] = a1[nt][2]; red[1][warp][e2 + 1] = a1[nt][3]; \
        } \
    } \
    __syncthreads(); \
    for (int e = threadIdx.x; e < NT * 128; e += 256) { \
        float s = red[0][0][e], u = 0.0f; \
        if constexpr (FUSED) u = red[1][0][e]; \
_Pragma("unroll") \
        for (int w = 1; w < 8; ++w) { \
            s = __fadd_rn(s, red[0][w][e]); \
            if constexpr (FUSED) u = __fadd_rn(u, red[1][w][e]); \
        } \
        const std::uint32_t r = (e >> 7) * 8 + (e & 7), o = o0 + ((e & 127) >> 3); \
        if (r >= rows || (Sp4 && o >= out)) continue; \
        const std::size_t idx = static_cast<std::size_t>(r) * out + o; \
        float v = s; \
        if constexpr (FUSED) v = __fmul_rn(cc_silu(s), u); \
        else if (resid != nullptr) v = __fadd_rn(resid[idx], s); \
        y[idx] = RoundBf16 ? attn::group_indexer::bf16_round(v) : v; \
    }

#define STRIX_MMA_TILE_BODY STRIX_MMA_TILE_BODY_WEIGHT(false, 0)

template <WeightFormat F, int NT, int TERMS, bool FUSED, bool RoundBf16 = false>
__global__ void __launch_bounds__(256) mma_kernel(MmaArgs ma, const void* w1, const float* x, const float* resid,
                                                  std::uint32_t in, std::uint32_t rows) {
#include "rows_mma_body.inc"
}

template <int NT>
__global__ void __launch_bounds__(256) sp4t_mma1_kernel(Sp4MmaArgs args, const float* x, unsigned in, unsigned rows) {
    const auto& ma = args.mma;
    constexpr auto F = WeightFormat::bf16;
    constexpr int TERMS = 1;
    constexpr bool FUSED = false, RoundBf16 = false;
    constexpr const void* w1 = nullptr;
    constexpr const float* resid = nullptr;
#define STRIX_MMA_TILE_BODY_SP4
#include "rows_mma_body.inc"
#undef STRIX_MMA_TILE_BODY_SP4
}

template <unsigned Width, bool RoundBf16>
__global__ void __launch_bounds__(256) mma_step_kernel(MmaArgs ma, const float* x, unsigned in,
                                                       cuda::core::StepRows<Width> binding) {
    const unsigned row = blockIdx.y;
    if (!binding.valid(row)) return;
    x += std::size_t{row} * in;
    for (unsigned j = 0; j < kMmaMaxMulti; ++j)
        if (ma.y[j]) ma.y[j] += std::size_t{row} * ma.out[j];
    constexpr auto F = WeightFormat::bf16;
    constexpr int NT = 1, TERMS = 3;
    constexpr bool FUSED = false;
    constexpr unsigned rows = 1;
    constexpr const void* w1 = nullptr;
    constexpr const float* resid = nullptr;
#include "rows_mma_body.inc"
}

template <WeightFormat F, int NT, bool Striped = false>
__global__ void __launch_bounds__(256) mma_kernel(const __grid_constant__ MmaGroupArgs args, std::uint32_t rows) {
    constexpr int U = F == WeightFormat::bf16 ? 4 : 8;
    constexpr int TERMS = 3;
    constexpr bool FUSED = false;
    constexpr const void* w1 = nullptr;
    constexpr std::size_t kRed = 8 * NT * 128 * sizeof(float), kStg = F == WeightFormat::q8_0 ? 8 * 272 * 16 : 0;
    __shared__ __align__(16) unsigned char smem[kRed > kStg ? kRed : kStg];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, qd = lane & 3;
    auto* red = reinterpret_cast<float(*)[8][NT * 128]>(smem);
    auto* stg = reinterpret_cast<uint4*>(smem) + warp * 272;
    pdl_trigger();
    unsigned member;
    std::uint32_t local;
    decode::locate(args.tiles.first, args.tiles.count, blockIdx.x, member, local);
    const auto& job = args.jobs[member];
    const auto* wsel = job.w;
    const auto in = job.in, out = job.out, o0 = local * core::rows::kTileOut;
    const auto* x = job.x;
    auto* y = job.y;
    const auto* resid = job.residual;
    if constexpr (Striped) {
        constexpr unsigned bucket = NT * 8U;
        const unsigned first = blockIdx.y * bucket;
        x += std::size_t{first} * in;
        y += std::size_t{first} * out;
        if (resid) resid += std::size_t{first} * out;
        rows = rows - first < bucket ? rows - first : bucket;
    }
    const bool RoundBf16 = F == WeightFormat::bf16 && job.round_bf16;
    STRIX_MMA_TILE_BODY
}

#undef STRIX_MMA_TILE_BODY
#undef STRIX_MMA_TILE_BODY_WEIGHT

#include "rows_bf16_narrow_body.inc"
#include "controller_block_body.inc"

template <WeightFormat F>
cudaError_t grouped_by_nt(const MmaGroupArgs& args, std::uint32_t row_count, cudaStream_t stream,
                          std::uint64_t target_blocks = 0U) {
    const auto shape = rows::row_grid(row_count, args.tiles.total(), 8U, kMaxShortRows, target_blocks);
    const auto geometry = device::decode_geometry::dense_mma(args.tiles.total(), shape.row_blocks);
    const auto grid = geometry.grid<dim3>(), block = geometry.block<dim3>();
    if (shape.row_blocks > 1U) {
        switch (shape.rows_per_block / 8U) {
        case 1U: return launch_pdl(mma_kernel<F, 1, true>, grid, block, stream, args, row_count);
        case 2U: return launch_pdl(mma_kernel<F, 2, true>, grid, block, stream, args, row_count);
        case 3U: return launch_pdl(mma_kernel<F, 3, true>, grid, block, stream, args, row_count);
        default: return launch_pdl(mma_kernel<F, 4, true>, grid, block, stream, args, row_count);
        }
    }
    if (row_count <= 8) return launch_pdl(mma_kernel<F, 1>, grid, block, stream, args, row_count);
    if (row_count <= 16) return launch_pdl(mma_kernel<F, 2>, grid, block, stream, args, row_count);
    if (row_count <= 24) return launch_pdl(mma_kernel<F, 3>, grid, block, stream, args, row_count);
    return launch_pdl(mma_kernel<F, 4>, grid, block, stream, args, row_count);
}

// Move each of the incumbent eight K chains intact to its owning CTA.
// The epilogue fold still adds all eight individual partials in warp order.
template <int NT, bool Single>
__global__ void __launch_bounds__(256) bf16_k_chains(const __grid_constant__ MmaGroupArgs args, float* scratch,
                                                    unsigned row_count) {
    const auto range = rows::split_range(kBf16RowsSplitChains, gridDim.y, blockIdx.y);
    const unsigned chain = range.begin + threadIdx.x / 32U;
    if (chain >= range.end) return;  // uniform for one warp
    const int lane = threadIdx.x & 31, g = lane >> 2, qd = lane & 3;
    unsigned member;
    std::uint32_t local;
    decode::locate(args.tiles.first, args.tiles.count, blockIdx.x, member, local);
    const auto& job = args.jobs[member];
    const unsigned live = Single ? 1U : row_count;
    float sum[NT][4]{};
    if constexpr (Single) {
        pdl_trigger();
        pdl_wait();
    }
    mma_dot<WeightFormat::bf16, NT, 3, 4>(
        job.w, job.in, local * rows::kTileOut, job.x, live, static_cast<int>(chain), g, qd, sum, nullptr, lane);
    auto* const dst = scratch + (std::size_t{blockIdx.x} * kBf16RowsSplitChains + chain) * live * rows::kTileOut;
#pragma unroll
    for (unsigned nt = 0; nt < NT; ++nt) {
        const unsigned r = nt * 8U + static_cast<unsigned>(2 * qd);
        if (r < live) {
            dst[r * rows::kTileOut + g] = sum[nt][0];
            dst[r * rows::kTileOut + g + 8] = sum[nt][2];
        }
        if (!Single && r + 1U < live) {
            dst[(r + 1U) * rows::kTileOut + g] = sum[nt][1];
            dst[(r + 1U) * rows::kTileOut + g + 8] = sum[nt][3];
        }
    }
}

template <bool Single>
__global__ void bf16_k_fold(const __grid_constant__ MmaGroupArgs args, const float* scratch, unsigned row_count) {
    if constexpr (Single) {
        pdl_wait();
        pdl_trigger();
    }
    const unsigned tile_cells = (Single ? 1U : row_count) * rows::kTileOut;
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned tile = idx / tile_cells, cell = idx % tile_cells;
    if (tile >= args.tiles.first[args.tiles.count]) return;
    unsigned member;
    std::uint32_t local;
    decode::locate(args.tiles.first, args.tiles.count, tile, member, local);
    const auto& job = args.jobs[member];
    const auto out = std::size_t{cell / rows::kTileOut} * job.out + local * rows::kTileOut + cell % rows::kTileOut;
    const auto* part = scratch + std::size_t{tile} * kBf16RowsSplitChains * tile_cells + cell;
    float value = part[0];
#pragma unroll
    for (unsigned chain = 1; chain < kBf16RowsSplitChains; ++chain) value = __fadd_rn(value, part[chain * tile_cells]);
    if (job.residual) value = __fadd_rn(job.residual[out], value);
    job.y[out] = job.round_bf16 ? attn::group_indexer::bf16_round(value) : value;
}

template <int NT, bool Single = false>
cudaError_t launch_bf16_k_chains(const MmaGroupArgs& args, unsigned row_count, unsigned splits, float* scratch,
                                cudaStream_t stream) {
    const unsigned cols = args.tiles.total();
    const dim3 grid(cols, splits);
    const dim3 block(static_cast<unsigned>(rows::ceil_div(kBf16RowsSplitChains, splits)) * 32U);
    // Use full stream completion for the multirow scratch lifecycle. The
    // producer owns every cell, and the next producer may reuse the plane
    // only after the previous fold completes. Capture preserves the edges.
    const auto status = launch_pdl_smem_if(Single, bf16_k_chains<NT, Single>, grid, block, 0, stream,
                                           args, scratch, row_count);
    if (status != cudaSuccess) return status;
    const auto folds = static_cast<unsigned>(rows::ceil_div(std::uint64_t{cols} * rows::kTileOut * row_count, 128U));
    return launch_pdl_smem_if(Single, bf16_k_fold<Single>, dim3(folds), dim3(128U), 0, stream, args, scratch, row_count);
}

template <WeightFormat F, int NT, int TERMS, bool FUSED, bool RoundBf16 = false>
cudaError_t go(const MmaCall& c, const MmaArgs& ma, std::uint32_t tiles, cudaStream_t s) {
    const device::LaunchGeometry geometry = device::decode_geometry::dense_mma(tiles);
    return launch_pdl(mma_kernel<F, NT, TERMS, FUSED, RoundBf16>, geometry.grid<dim3>(), geometry.block<dim3>(), s, ma, c.w1, c.x, c.residual, c.in, c.rows);
}
template <WeightFormat F, int TERMS, bool FUSED, bool RoundBf16 = false>
cudaError_t by_nt(const MmaCall& c, const MmaArgs& ma, std::uint32_t tiles, cudaStream_t s) {
    if (c.rows <= 8) return go<F, 1, TERMS, FUSED, RoundBf16>(c, ma, tiles, s);
    if (c.rows <= 16) return go<F, 2, TERMS, FUSED, RoundBf16>(c, ma, tiles, s);
    if (c.rows <= 24) return go<F, 3, TERMS, FUSED, RoundBf16>(c, ma, tiles, s);
    return go<F, 4, TERMS, FUSED, RoundBf16>(c, ma, tiles, s);
}
template <WeightFormat F, bool FUSED>
cudaError_t by_terms(const MmaCall& c, const MmaArgs& ma, std::uint32_t tiles, cudaStream_t s) {
    if (c.terms <= 1) return by_nt<F, 1, FUSED>(c, ma, tiles, s);
    if (c.terms == 2) return by_nt<F, 2, FUSED>(c, ma, tiles, s);
    return by_nt<F, 3, FUSED>(c, ma, tiles, s);
}

}  // namespace

template <bool RoundBf16, bool Wide = false>
static cudaError_t launch_mma(const MmaCall& c, cudaStream_t s) {
    MmaArgs ma{};
    std::uint32_t tiles = 0;
    for (int j = 0; j < c.n; ++j) {
        ma.w[j] = c.w[j];
        ma.y[j] = c.y[j];
        ma.out[j] = c.out[j];
        tiles += c.out[j] / core::rows::kTileOut;
        ma.tile_end[j] = tiles;
    }
    for (int j = c.n; j < kMmaMaxMulti; ++j) ma.tile_end[j] = tiles;
    if constexpr (Wide) {
        if (c.rows <= kMaxWideBf16Rows)
            return go<WeightFormat::bf16, 8, 3, false, RoundBf16>(c, ma, tiles, s);
        // Bind the existing striped row kernel. Each stripe keeps the short tile's K reduction.
        MmaGroupArgs group{};
        for (int j = 0; j < c.n; ++j) {
            group.jobs[j] = {c.w[j], c.x, c.y[j], c.residual, c.out[j], c.in, RoundBf16};
            group.tiles.add(c.out[j] / core::rows::kTileOut);
        }
        return grouped_by_nt<WeightFormat::bf16>(group, c.rows, s);
    } else if constexpr (RoundBf16) {
        return by_nt<WeightFormat::bf16, 3, false, true>(c, ma, tiles, s);
    } else {
        const bool fused = c.w1 != nullptr;
        if (c.format == WeightFormat::bf16)
            return fused ? by_terms<WeightFormat::bf16, true>(c, ma, tiles, s) : by_terms<WeightFormat::bf16, false>(c, ma, tiles, s);
        return fused ? by_terms<WeightFormat::q8_0, true>(c, ma, tiles, s) : by_terms<WeightFormat::q8_0, false>(c, ma, tiles, s);
    }
}

static bool dense_mma_supported_up_to(const MmaCall& c, unsigned cap) {
    if (c.format == WeightFormat::f32 || c.in % 32 != 0 || c.rows == 0 || c.rows > cap) return false;
    for (int j = 0; j < c.n; ++j)
        if (c.out[j] % 16 != 0) return false;
    return true;
}

cudaError_t dense_sp4t_mma1_rows(const core::Sp4Mma1Rows& group, cudaStream_t stream, DenseArith arithmetic) {
    using namespace core;
    using Storage = weight::sp::SP4Storage;
    const auto aligned = [](const void* p, std::uintptr_t bytes) {
        return p && reinterpret_cast<std::uintptr_t>(p) % bytes == 0U;
    };
    static_assert(kMmaMaxMulti == kSp4Mma1MaxProjections);
    if (arithmetic != DenseArith::mma1 || !aligned(group.input, 16U) || group.width == 0U ||
        group.width % Storage::elements != 0U || group.rows == 0U || group.rows > kSp4Mma1MaxRows ||
        group.count == 0U || group.count > group.projections.size())
        return cudaErrorInvalidValue;
    Sp4MmaArgs args{};
    unsigned tiles = 0U;
    for (unsigned i = 0; i < group.count; ++i) {
        const auto& p = group.projections[i];
        if (!aligned(p.weights, 4U) || !aligned(p.output, alignof(float)) || p.outputs == 0U ||
            p.base < weight::sp::kMinBase || p.base > weight::sp::kMaxBase)
            return cudaErrorInvalidValue;
        args.mma.w[i] = p.weights;
        args.mma.y[i] = p.output;
        args.mma.out[i] = p.outputs;
        tiles += 1U + (p.outputs - 1U) / rows::kTileOut;
        args.mma.tile_end[i] = tiles;
        args.base[i] = p.base;
    }
    for (unsigned i = group.count; i < kSp4Mma1MaxProjections; ++i) args.mma.tile_end[i] = tiles;
    const auto geometry = device::decode_geometry::dense_mma(tiles);
    const auto launch = [&]<int NT> {
        return launch_pdl(sp4t_mma1_kernel<NT>, geometry.grid<dim3>(), geometry.block<dim3>(), stream,
                          args, group.input, group.width, group.rows);
    };
    if (group.rows <= 8U) return launch.template operator()<1>();
    if (group.rows <= 16U) return launch.template operator()<2>();
    if (group.rows <= 24U) return launch.template operator()<3>();
    return launch.template operator()<4>();
}

bool dense_mma_supported(const MmaCall& c) {
    return dense_mma_supported_up_to(c, kMaxShortRows);
}

cudaError_t dense_mma_launch(const MmaCall& c, cudaStream_t s) {
    return launch_mma<false>(c, s);
}

cudaError_t dense_bf16_mma3_r1(const MmaGroupTable& args, cudaStream_t stream) {
    if (!valid_bf16_mma3_r1(args)) return cudaErrorInvalidValue;
    return grouped_by_nt<WeightFormat::bf16>(MmaGroupArgs{args}, 1, stream);
}

std::size_t dense_mma3_rows_split_floats(const rows::Plan& plan, Bf16KChainPolicy policy) {
    std::size_t floats = 0;
    for (const auto& launch : plan.launches())
        if (launch.jobs[0].w.has_format(weight::kBf16WeightStorage))
            floats = std::max(floats, rows::bf16_k_chains(plan, launch, true, policy).scratch_floats);
    return floats;
}

cudaError_t dense_mma3_rows_grouped(const rows::Plan& plan, cudaStream_t stream, bool fill_waves,
                                    std::span<float> split_scratch, Bf16KChainPolicy policy) {
    if (plan.launches().empty() || plan.prologue() != 0) return cudaErrorInvalidValue;
    const auto aligned = [](const void* p, std::uintptr_t bytes) {
        return reinterpret_cast<std::uintptr_t>(p) % bytes == 0;
    };
    for (const auto& launch : plan.launches()) {
        const auto& weight = launch.jobs[0].w;
        const bool is_bf16 = weight.has_format(weight::kBf16WeightStorage);
        if (!is_bf16 && !weight.has_format(weight::kQ8WeightStorage)) return cudaErrorInvalidValue;
        for (unsigned j = 0; j < launch.tiles.count; ++j) {
            const auto& job = launch.jobs[j];
            const std::uintptr_t weight_align = is_bf16 || job.in % 256 == 0 ? 16 : 2;
            if (!aligned(job.w.data, weight_align) || !aligned(job.x.data, 16) || !aligned(job.y.data, alignof(float)))
                return cudaErrorInvalidValue;
            if (job.epilogue != 0 &&
                !(job.epilogue == kRowsAddResidual && job.aux[0].data && aligned(job.aux[0].data, alignof(float))) &&
                !(job.epilogue == kRowsRoundBf16 && is_bf16))
                return cudaErrorInvalidValue;
        }
    }

    const auto live = plan.rows();
    const auto target = fill_waves ? plan.target_tiles() : 0U;
    for (const auto& launch : plan.launches()) {
        const MmaGroupArgs args{mma_group_args(launch, kRowsAddResidual, kRowsRoundBf16)};
        const bool bf16 = launch.jobs[0].w.has_format(weight::kBf16WeightStorage);
        const auto split = bf16 && !split_scratch.empty() ? rows::bf16_k_chains(plan, launch, fill_waves, policy)
                                                         : rows::Bf16KChains{};
        cudaError_t status;
        if (split.ctas_per_tile == 0 || split_scratch.size() < split.scratch_floats) {
            status = bf16 ? grouped_by_nt<WeightFormat::bf16>(args, live, stream, target) :
                            grouped_by_nt<WeightFormat::q8_0>(args, live, stream, target);
        } else if (live == 1U) {
            status = launch_bf16_k_chains<1, true>(args, live, split.ctas_per_tile, split_scratch.data(), stream);
        } else if (live <= 8U) {
            status = launch_bf16_k_chains<1>(args, live, split.ctas_per_tile, split_scratch.data(), stream);
        } else {
            status = launch_bf16_k_chains<2>(args, live, split.ctas_per_tile, split_scratch.data(), stream);
        }
        if (status != cudaSuccess) return status;
    }
    return cudaSuccess;
}

static bool bf16_mma3_rows_call(MmaCall& call, const DenseWeight* ws, float* const* ys, int n,
                               const float* x, std::uint32_t rows) {
    if (!ws || !ys || !x || n < 1 || n > kMmaMaxMulti || ws[0].in == 0U) return false;
    call.n = n;
    call.format = WeightFormat::bf16;
    call.in = ws[0].in;
    call.rows = rows;
    call.terms = 3;
    call.x = x;
    for (int i = 0; i < n; ++i) {
        if (ws[i].format != call.format || ws[i].in != call.in || ws[i].out == 0U || !ws[i].data || !ys[i])
            return false;
        call.w[i] = ws[i].data;
        call.y[i] = ys[i];
        call.out[i] = ws[i].out;
    }
    return true;
}

cudaError_t dense_bf16_mma3_rows_round(const DenseWeight* ws, float* const* ys, int n, const float* x,
                                      std::uint32_t rows, cudaStream_t stream) {
    MmaCall call{};
    if (!bf16_mma3_rows_call(call, ws, ys, n, x, rows) || !dense_mma_supported(call))
        return cudaErrorInvalidValue;
    return launch_mma<true>(call, stream);
}

cudaError_t dense_bf16_mma3_rows_wide(const DenseWeight* ws, float* const* ys, int n, const float* x,
                                     std::uint32_t rows, bool round_bf16, cudaStream_t stream) {
    MmaCall call{};
    if (rows <= kMaxShortRows || !bf16_mma3_rows_call(call, ws, ys, n, x, rows) ||
        !dense_mma_supported_up_to(call, kMaxDecodeRows))
        return cudaErrorInvalidValue;
    return round_bf16 ? launch_mma<true, true>(call, stream) : launch_mma<false, true>(call, stream);
}

cudaError_t dense_bf16_mma3_r1_output_split(const DenseWeight& weight, float* output,
                                           const float* input, cudaStream_t stream) {
    const auto geometry = bf16_narrow_geometry(weight.in, weight.out);
    const auto aligned = [](const void* p, std::uintptr_t bytes) {
        return p && reinterpret_cast<std::uintptr_t>(p) % bytes == 0U;
    };
    if (geometry.blocks[0] == 0U || weight.format != WeightFormat::bf16 || !aligned(weight.data, 16U) ||
        !aligned(input, 16U) || !aligned(output, alignof(float)) || output == input ||
        weight.out > static_cast<std::size_t>(-1) / sizeof(std::uint16_t) / weight.in)
        return cudaErrorInvalidValue;
    return launch_pdl(mma3_r1_output_split, geometry.grid<dim3>(), geometry.block<dim3>(), stream,
                      weight.data, weight.in, input, output);
}

cudaError_t dense_bf16_mma3_step(const float* input, unsigned in,
    std::span<const core::Bf16RowProjection> projections, bool round,
    const exec::StepBlock* descriptor, dim3 grid, cudaStream_t stream) {
    MmaArgs args{};
    unsigned tiles = 0;
    for (std::size_t i = 0; i < projections.size(); ++i) {
        const auto& p = projections[i];
        args.w[i] = p.weights;
        args.y[i] = p.output;
        args.out[i] = p.outputs;
        tiles += p.outputs / core::rows::kTileOut;
        args.tile_end[i] = tiles;
    }
    for (std::size_t i = projections.size(); i < kMmaMaxMulti; ++i) args.tile_end[i] = tiles;
    return cuda::core::dispatch_step_rows(grid.y, [&]<unsigned Width> {
        const cuda::core::StepRows<Width> binding{descriptor};
        if (round) mma_step_kernel<Width, true><<<grid, device::decode_geometry::row_threads, 0, stream>>>(args, input, in, binding);
        else mma_step_kernel<Width, false><<<grid, device::decode_geometry::row_threads, 0, stream>>>(args, input, in, binding);
        return cudaGetLastError();
    });
}

cudaError_t controller_block_down(const core::controller_block::Args& args, cudaStream_t stream) {
    if (!controller_block_admits(args)) return cudaErrorInvalidValue;
    const auto geometry = controller_down_geometry(args.rows);
    return launch_pdl(controller_down_kernel, geometry.grid<dim3>(), geometry.block<dim3>(), stream, args);
}

cudaError_t controller_block_gate(const core::controller_block::Args& args, cudaStream_t stream) {
    if (!controller_block_admits(args)) return cudaErrorInvalidValue;
    const auto geometry = controller_gate_geometry(args.width, args.rows);
    return launch_pdl(controller_gate_kernel, geometry.grid<dim3>(), geometry.block<dim3>(), stream, args);
}

}  // namespace strix::cuda_core
