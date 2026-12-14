// Large-M dense GEMM on tensor cores with the decode kernels' reduction order (see dense_big.hpp for the contract).
//
// Tile: 128 outputs (A = weights, mma m dimension) x BN activation rows (mma n dimension), 8 warps (2 along out x 4 along rows),
// BK = 32 (one decode "block": two k16 steps), STAGES-deep cp.async pipeline. The decode kernels sum each output as SEGMENTS of
// K (warp partials / split-K ranges), each segment a chain of mma accumulations from zero, then the segments in ascending order.
// Here the CTA walks the segments one after the other (a per-shape table lists the 32-blocks of every segment in chain order),
// accumulates the chain in `acc`, and folds it into the running sum S at the end of the segment: same bits, any tile size.
// Shared memory rows are 32 bf16/f16 (64 B); the 8-byte unit u of a row is stored at u ^ ((row >> 1) & 1) so the LDS.64 fragment
// reads (4 rows x 4 quad lanes per half warp) are conflict free.
#include "strix/cuda_core/dense_big.hpp"
#include "strix/cuda_core/dense_prefill.hpp"
#include "strix/cuda_core/dense.hpp"
#include "bf16_row_abi.hpp"
#include "row_plan.hpp"
#include "strix/attn/group_indexer.hpp"
#include "strix/lowprec/prefill_gemm.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <map>
#include <mutex>
#include <memory>
#include <string_view>
#include <tuple>
#include <vector>

#include "strix/env_flags.hpp"
#include "strix/cuda_core/nvfp4.hpp"
#include "strix/cuda/core/nvfp4_tile_cuda.hpp"
namespace ftile = ::strix::cuda::core::nvfp4::tile;  // FAST4 operand layouts and kernels (shared CUDA core)
#include "../common.cuh"
#include "../launch_smem.hpp"
#include "../lowprec/fp8_mma.cuh"
#include "core/tall_k_plan.hpp"

namespace strix::cuda_core {
struct Table {
    int* kbs = nullptr;
    int* seg_end = nullptr;
    std::uint32_t nseg = 0, nkb = 0;
    ~Table() {
        if (kbs) (void)cudaFree(kbs);
        if (seg_end) (void)cudaFree(seg_end);
    }
};
// Scratch of one stream context: activation planes, expanded weight, q8 scales (grow-only).
struct BigCtx {
    int device = -1;
    std::map<std::tuple<int, std::uint32_t, std::uint32_t, std::uint32_t>, std::unique_ptr<Table>> tables;
    ~BigCtx();
    void* planes[2] = {nullptr, nullptr};  // slot 0: bf16 planes, slot 1: f16 plane (both may be live for one x)
    std::uint64_t planes_bytes[2] = {0, 0};
    void* wexp = nullptr;
    std::uint64_t wexp_bytes = 0;
    float* scales = nullptr;
    std::uint64_t scales_bytes = 0;
    float* rscale = nullptr;  // f8 activation row scales [rows_pad]
    std::uint64_t rscale_bytes = 0;
    BigOperandCache* cache = nullptr;  // resident expanded operands shared with other contexts (not owned)
    ftile::Feed feed = ftile::kDefaultFeed;  // stage feed of the FAST4 tile GEMMs on this context (scheduling only, bitwise)
};
// Resident expanded operands (dense_big.hpp): one arena, one entry per (weight data, operand class), filled on first use.
struct BigOperandCache {
    struct Entry {
        std::uint64_t offset = 0;
        std::uint32_t out = 0, in = 0;
        operand_cache::EntryState state;
        cudaEvent_t filled = nullptr;
    };
    std::mutex mu;
    int device = -1;
    bool reserved = false;
    bool ready_for_capture = false; // immutable operands after the preparation stream drains
    void* arena = nullptr;
    BigCacheReport report;
    std::map<std::pair<const void*, int>, Entry> entries;
    ~BigOperandCache() {
        int previous = -1;
        (void)cudaGetDevice(&previous);
        if (device != -1) (void)cudaSetDevice(device);
        for (auto& kv : entries)
            if (kv.second.filled) (void)cudaEventDestroy(kv.second.filled);
        if (arena) (void)cudaFree(arena);
        if (previous != -1) (void)cudaSetDevice(previous);
    }
};

namespace {

namespace tall = ::strix::cuda::core::tall;
constexpr int BM = 128;

enum Mode { kChain = 0, kFold = 1, kSplit = 2 };  // bf16 | q8_0 fold per block | nvfp4 (split-K ranges, gscale)

constexpr tall::Reduction reduction(Mode mode) {
    return mode == kChain ? tall::Reduction::warp_chain
        : mode == kFold ? tall::Reduction::q8_group_fold : tall::Reduction::nvfp4_split;
}

template <bool F16, int T, int NT, int MODE, int BKB, bool RoundBf16, int MT, int OutWarps>
using Tall16 = tall::Dense16<F16, T, NT, reduction(static_cast<Mode>(MODE)), BKB, RoundBf16, MT, OutWarps>;

struct BigArgs {
    const std::uint16_t* A;     // [out][in] 16-bit weights (bf16 / f16 / int8-as-bf16)
    const std::uint16_t* P;     // planes [T][rows_pad][in]
    const float* scales;        // fold: [out][in/32]
    const int* kbs;             // block sequence in chain order
    const int* seg_end;         // cumulative block count per segment
    float* y;
    const float* aux;
    std::uint32_t out, in, rows, rows_pad, nseg, nkb;
    std::uint32_t tiles_x, tiles_y, group;  // CTA raster: groups of `group` out tiles walk all row tiles (weight panel stays in L2)
    float gscale;
    int epi;
    const float* rscale;        // f8 kernel: per activation row dequant scale
};

namespace pf = ::strix::core::dense_prefill;

struct RowE4m3Args {
    unsigned char* output;
    const unsigned* activation_failure;
    const unsigned* weight_failure;
    std::size_t activation_row, weight_row, output_row, activation_scale_row, weight_scale_row;
    bool bf16_output;
};

__device__ __forceinline__ void cp8(std::uint32_t smem_addr, const void* g) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(smem_addr), "l"(g));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

template <bool F16>
__device__ __forceinline__ void mma(float (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    if constexpr (F16)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    else
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// BKB = 32-blocks per pipeline unit (1 or 2): a unit is BKB consecutive blocks of one segment.
template <int T, int NT, int BKB, int MT = 4, int OutWarps = 2>
using Cfg = tall::Dense16Tile<T, NT, BKB, MT, OutWarps>;
// XOR mask on the 8-byte unit index of a shared row (conflict-free LDS.64 fragment reads)
template <int BKB>
__device__ __forceinline__ int swz_mask(std::uint32_t row) {
    if constexpr (BKB == 1) return (row >> 1) & 1;
    else return (row & 1) | (((row >> 1) & 1) << 3);
}

template <int T>
__device__ __forceinline__ void split_pair(float x0, float x1, std::uint32_t (&words)[T]) {
    const auto bits = [](__nv_bfloat162 pair) {
        return static_cast<std::uint32_t>(__bfloat16_as_ushort(pair.x)) |
               (static_cast<std::uint32_t>(__bfloat16_as_ushort(pair.y)) << 16);
    };
    const __nv_bfloat162 hi = __floats2bfloat162_rn(x0, x1);
    words[0] = bits(hi);
    if constexpr (T > 1) {
        const auto h = __bfloat1622float2(hi);
        const float r0 = __fsub_rn(x0, h.x), r1 = __fsub_rn(x1, h.y);
        const __nv_bfloat162 mid = __floats2bfloat162_rn(r0, r1);
        words[1] = bits(mid);
        if constexpr (T > 2) {
            const auto m = __bfloat1622float2(mid);
            words[2] = bits(__floats2bfloat162_rn(__fsub_rn(r0, m.x), __fsub_rn(r1, m.y)));
        }
    }
}

template <int T, int NT, int BKB, int MT = 4, int OutWarps = 2, bool Direct = false>
__device__ __forceinline__ void load_unit(const BigArgs& a, std::uint16_t* sbase, std::uint32_t o0,
                                          std::uint32_t r0, std::uint32_t kb, const float* input = nullptr) {
    using C = Cfg<T, NT, BKB, MT, OutWarps>;
    static_assert(C::Outputs * C::RU % C::Threads == 0 && C::BN * C::RU % C::Threads == 0);
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t sb = static_cast<std::uint32_t>(__cvta_generic_to_shared(sbase));
#pragma unroll
    for (int i = 0; i < C::Outputs * C::RU / C::Threads; ++i) {
        const std::uint32_t idx = tid + C::Threads * i, r = idx / C::RU, u = idx % C::RU;
        const std::uint32_t orow = min(o0 + r, a.out - 1);
        const std::uint16_t* src = a.A + static_cast<std::size_t>(orow) * a.in + kb * 32 + u * 4;
        cp8(sb + (r * C::UK + ((u ^ swz_mask<BKB>(r)) * 4)) * 2, src);
    }
    if constexpr (Direct) {
#pragma unroll
        for (int i = 0; i < C::BN * C::RU / C::Threads; ++i) {
            const std::uint32_t idx = tid + C::Threads * i, r = idx / C::RU, u = idx % C::RU;
            float4 values{};
            if (r0 + r < a.rows) {
                const auto* src = input + static_cast<std::size_t>(r0 + r) * a.in + kb * 32 + u * 4;
                values = *reinterpret_cast<const float4*>(src);
            }
            std::uint32_t low[T], high[T];
            split_pair(values.x, values.y, low);
            split_pair(values.z, values.w, high);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                auto* dst = sbase + C::A_ELEMS + (t * C::BN + r) * C::UK + (u ^ swz_mask<BKB>(r)) * 4;
                *reinterpret_cast<uint2*>(dst) = make_uint2(low[t], high[t]);
            }
        }
    } else {
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
            for (int i = 0; i < C::BN * C::RU / C::Threads; ++i) {
                const std::uint32_t idx = tid + C::Threads * i, r = idx / C::RU, u = idx % C::RU;
                const std::uint16_t* src = a.P + (static_cast<std::size_t>(t) * a.rows_pad + r0 + r) * a.in + kb * 32 + u * 4;
                cp8(sb + (C::A_ELEMS + (t * C::BN + r) * C::UK + ((u ^ swz_mask<BKB>(r)) * 4)) * 2, src);
            }
    }
}

// Epilogue of big_kernel and big_kernel_f8: fragment slot [mt][nt][h * 2 + j] = element (out o0 + wm 64 + mt 16 + h 8 + g,
// row r0 + wn NT 8 + nt 8 + 2 q + j); y = epi(value(mt, nt, h * 2 + j, j), aux). y may alias aux (residual / silu_mul run in
// place) and the f8 row scales, so written per element the compiler had to issue every load after the previous store: 16 NT
// serialised load latencies per thread (32 NT for residual f8) while the 1-CTA/SM tile held its SM (same pattern measured in the
// FAST4 tile GEMM: +0.19-0.20 ms per residual launch, rtx_dense3 11-18). Each element is read and written only by the thread
// that owns its accumulator, so a mt group's aux loads all go before its stores (f8 row scales are hoisted by the caller): the
// same operations on the same values, bitwise equal.
template <int NT, bool RoundBf16 = false, int MT = 4, bool RowScaled = false, class Value>
__device__ __forceinline__ void big_epilogue(const BigArgs& a, std::uint32_t o0, std::uint32_t r0, int wm, int wn, int g, int q,
                                             const Value& value, const RowE4m3Args* row_args = nullptr) {
    const bool use_aux = !RowScaled && (a.epi == 1 || a.epi == 2);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        float av[2][NT][2];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const std::uint32_t o = o0 + wm * (16 * MT) + mt * 16 + h * 8 + g;
                    const std::uint32_t r = r0 + wn * NT * 8 + nt * 8 + 2 * q + j;
                    av[h][nt][j] = use_aux && o < a.out && r < a.rows ? a.aux[static_cast<std::size_t>(r) * a.out + o] : 0.0f;
                }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const std::uint32_t o = o0 + wm * (16 * MT) + mt * 16 + h * 8 + g;
            if (o >= a.out) continue;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const std::uint32_t r = r0 + wn * NT * 8 + nt * 8 + 2 * q + j;
                    if (r >= a.rows) continue;
                    float v = value(mt, nt, h * 2 + j, j);
                    if constexpr (RowScaled) {
                        auto* dst = row_args->output + static_cast<std::size_t>(r) * row_args->output_row;
                        if (row_args->bf16_output)
                            reinterpret_cast<std::uint16_t*>(dst)[o] = weight::scalar_float::bf16_encode(v);
                        else
                            reinterpret_cast<float*>(dst)[o] = v;
                    } else {
                        if (a.epi == 1) v = __fadd_rn(av[h][nt][j], v);
                        else if (a.epi == 2) v = __fmul_rn(cc_silu(av[h][nt][j]), v);
                        a.y[static_cast<std::size_t>(r) * a.out + o] = RoundBf16 ? attn::group_indexer::bf16_round(v) : v;
                    }
                }
        }
    }
}

template <bool F16, int T, int NT, int MODE, int BKB, bool RoundBf16 = false, int MT = 4, int OutWarps = 2>
__global__ void __launch_bounds__(4 * OutWarps * 32, 1) big_kernel(const BigArgs a) {
    using C = Tall16<F16, T, NT, MODE, BKB, RoundBf16, MT, OutWarps>;
    extern __shared__ __align__(16) std::uint16_t smem[];
    std::uint32_t tx, ty;
    {
        const std::uint32_t per = a.group * a.tiles_y, grp = blockIdx.x / per, rem = blockIdx.x % per;
        const std::uint32_t gsz = min(a.group, a.tiles_x - grp * a.group);
        ty = rem / gsz;
        tx = grp * a.group + rem % gsz;
    }
    const std::uint32_t o0 = tx * C::Outputs, r0 = ty * C::BN;
#include "big_tile_body.inc"
}

struct FusedBf16Rows {
    struct Projection {
        const std::uint16_t* weights;
        float* output;
        unsigned outputs, end_tile;
    };
    Projection projections[kMaxBf16RowProjections];
    const float* input;
    unsigned width, rows;
};

template <int T, bool RoundBf16>
using FusedBf16Tile = Tall16<false, T, 1, kChain, 1, RoundBf16, 2, 1>;

template <int T, bool RoundBf16>
__global__ void __launch_bounds__(FusedBf16Tile<T, RoundBf16>::Threads) fused_bf16_rows_kernel(
    const __grid_constant__ FusedBf16Rows call) {
    using C = FusedBf16Tile<T, RoundBf16>;
    __shared__ __align__(16) std::uint16_t smem[C::SMEM / sizeof(std::uint16_t)];
    unsigned projection = 0, first_tile = 0;
#pragma unroll
    for (unsigned i = 0; i + 1U < kMaxBf16RowProjections; ++i) {
        if (blockIdx.x >= call.projections[i].end_tile) {
            first_tile = call.projections[i].end_tile;
            projection = i + 1U;
        }
    }
    const auto p = call.projections[projection];
    BigArgs a{};
    a.A = p.weights;
    a.y = p.output;
    a.in = call.width;
    a.out = p.outputs;
    a.rows = call.rows;
    a.nseg = core::tall::Bf16ExactPlan::segments;
    a.nkb = call.width / C::UK;
    const std::uint32_t o0 = (blockIdx.x - first_tile) * C::Outputs, r0 = blockIdx.y * C::BN;
    constexpr bool F16 = false;
    constexpr int NT = 1, MODE = kChain, BKB = 1, MT = 2, OutWarps = 1;
#define STRIX_DENSE_BIG_DIRECT_INPUT
#include "big_tile_body.inc"
#undef STRIX_DENSE_BIG_DIRECT_INPUT
}


// ---------------------------------------------------------------------------------------------------- split / expand kernels
// planes: [T][rows_pad][in] bf16; thread = 8 consecutive k of one row.
template <int T>
__global__ void split_bf16_kernel(const float* x, std::uint16_t* planes, std::uint32_t rows, std::uint32_t rows_pad, std::uint32_t in) {
    const std::size_t i8 = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t per_row = in >> 3;
    if (i8 >= per_row * rows_pad) return;
    const std::uint32_t r = static_cast<std::uint32_t>(i8 / per_row), c = static_cast<std::uint32_t>(i8 % per_row);
    float v[8];
    if (r < rows) {
        const float4 p0 = reinterpret_cast<const float4*>(x + static_cast<std::size_t>(r) * in)[2 * c];
        const float4 p1 = reinterpret_cast<const float4*>(x + static_cast<std::size_t>(r) * in)[2 * c + 1];
        v[0] = p0.x; v[1] = p0.y; v[2] = p0.z; v[3] = p0.w; v[4] = p1.x; v[5] = p1.y; v[6] = p1.z; v[7] = p1.w;
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = 0.0f;
    }
    std::uint32_t w[T][4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const __nv_bfloat16 h0 = __float2bfloat16_rn(v[2 * k]), h1 = __float2bfloat16_rn(v[2 * k + 1]);
        w[0][k] = static_cast<std::uint32_t>(__bfloat16_as_ushort(h0)) | (static_cast<std::uint32_t>(__bfloat16_as_ushort(h1)) << 16);
        if constexpr (T > 1) {
            const float r0 = __fsub_rn(v[2 * k], __bfloat162float(h0)), r1 = __fsub_rn(v[2 * k + 1], __bfloat162float(h1));
            const __nv_bfloat16 m0 = __float2bfloat16_rn(r0), m1 = __float2bfloat16_rn(r1);
            w[1][k] = static_cast<std::uint32_t>(__bfloat16_as_ushort(m0)) | (static_cast<std::uint32_t>(__bfloat16_as_ushort(m1)) << 16);
            if constexpr (T > 2) {
                const __nv_bfloat16 l0 = __float2bfloat16_rn(__fsub_rn(r0, __bfloat162float(m0)));
                const __nv_bfloat16 l1 = __float2bfloat16_rn(__fsub_rn(r1, __bfloat162float(m1)));
                w[2][k] = static_cast<std::uint32_t>(__bfloat16_as_ushort(l0)) | (static_cast<std::uint32_t>(__bfloat16_as_ushort(l1)) << 16);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t)
        reinterpret_cast<uint4*>(planes + (static_cast<std::size_t>(t) * rows_pad + r) * in)[c] = make_uint4(w[t][0], w[t][1], w[t][2], w[t][3]);
}

// f16 plane in the k-fragment order of nvfp4_expand_f16: thread = one 8-byte unit (4 elements) of a 32-block.
__global__ void split_f16_kernel(const float* x, std::uint16_t* plane, std::uint32_t rows, std::uint32_t rows_pad, std::uint32_t in) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t per_row = in >> 2;  // units
    if (i >= per_row * rows_pad) return;
    const std::uint32_t r = static_cast<std::uint32_t>(i / per_row), u = static_cast<std::uint32_t>(i % per_row);
    const std::uint32_t kb = u >> 3, pu = u & 7, q = pu >> 1, s = pu & 1;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    if (r < rows) {
        const float* xr = x + static_cast<std::size_t>(r) * in + kb * 32 + 16 * s + 2 * q;
        const float2 lo = *reinterpret_cast<const float2*>(xr), hi = *reinterpret_cast<const float2*>(xr + 8);
        v[0] = lo.x; v[1] = lo.y; v[2] = hi.x; v[3] = hi.y;
    }
    const __half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
    reinterpret_cast<uint2*>(plane + static_cast<std::size_t>(r) * in)[u] =
        make_uint2(*reinterpret_cast<const std::uint32_t*>(&a), *reinterpret_cast<const std::uint32_t*>(&b));
}

// q8_0 [out][in/32] x {f16 d, int8 q[32]} -> bf16 ints [out][in] + float scales [out][in/32]; thread = one block.
__global__ void expand_q8_kernel(const unsigned char* w, std::size_t nblocks, std::uint16_t* dst, float* scales) {
    const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const std::uint16_t* p = reinterpret_cast<const std::uint16_t*>(w + b * 34);
    scales[b] = __half2float(__ushort_as_half(p[0]));
    const std::int8_t* qv = reinterpret_cast<const std::int8_t*>(p + 1);
    std::uint32_t o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const __nv_bfloat16 h0 = __float2bfloat16_rn(static_cast<float>(qv[2 * i])), h1 = __float2bfloat16_rn(static_cast<float>(qv[2 * i + 1]));
        o[i] = static_cast<std::uint32_t>(__bfloat16_as_ushort(h0)) | (static_cast<std::uint32_t>(__bfloat16_as_ushort(h1)) << 16);
    }
    uint4* d = reinterpret_cast<uint4*>(dst + b * 32);
#pragma unroll
    for (int i = 0; i < 4; ++i) d[i] = make_uint4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
}

// ---------------------------------------------------------------------------------------------------- host state
using Scratch = BigCtx;
bool g_bkb2 = true;
std::uint32_t g_group = 16;
Scratch& scratch() {
    // The implicit single-stream context is isolated by host thread and device.
    thread_local std::map<int, std::unique_ptr<Scratch>> contexts;
    int device = -1;
    (void)cudaGetDevice(&device);
    auto& ctx = contexts[device];
    if (!ctx) ctx = std::make_unique<Scratch>();
    return *ctx;
}

cudaError_t bind_device(BigCtx& ctx) {
    int device = -1;
    if (auto e = cudaGetDevice(&device); e != cudaSuccess) return e;
    if (ctx.device != -1 && ctx.device != device) return cudaErrorInvalidValue;
    ctx.device = device;
    return cudaSuccess;
}

// The old buffer stays bound until the larger one exists: a refused growth (for example a first use inside a stream
// capture, where cudaMalloc is illegal) leaves the context as it was for the eager retry. Only a plain out-of-memory
// refusal releases the old buffer first and tries once more (the previous order, for the peak it avoids).
cudaError_t grow(void** p, std::uint64_t* have, std::uint64_t need) {
    if (*have >= need) return cudaSuccess;
    void* fresh = nullptr;
    auto e = cudaMalloc(&fresh, need);
    if (e == cudaErrorMemoryAllocation && *p) {
        (void)cudaGetLastError();
        (void)cudaFree(*p);
        *p = nullptr;
        *have = 0;
        e = cudaMalloc(&fresh, need);
    }
    if (e != cudaSuccess) return e;
    if (*p) (void)cudaFree(*p);
    *p = fresh;
    *have = need;
    return cudaSuccess;
}

// The resident operand of w (class k) when ctx has a cache that admitted it: the first use enqueues `expand(dst)` on s and records
// the entry event; later uses (any stream) wait on it. *out = nullptr: not cached here, the caller expands into its scratch.
template <class Expand>
cudaError_t cached_operand(BigCtx& S, const DenseWeight& w, operand_cache::Kind k, cudaStream_t s, Expand&& expand, unsigned char** out) {
    *out = nullptr;
    BigOperandCache* C = S.cache;
    if (C == nullptr || !C->reserved || C->arena == nullptr || C->device != S.device) return cudaSuccess;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (auto e = cudaStreamIsCapturing(s, &cap); e != cudaSuccess) return e;
    if (cap != cudaStreamCaptureStatusNone && !C->ready_for_capture) return cudaSuccess;
    std::lock_guard<std::mutex> lock(C->mu);
    const auto it = C->entries.find({w.data, static_cast<int>(k)});
    if (it == C->entries.end()) return cudaSuccess;
    auto& en = it->second;
    if (en.out != w.out || en.in != w.in) return cudaErrorInvalidValue;  // key reused by another weight: never serve stale bytes
    unsigned char* dst = static_cast<unsigned char*>(C->arena) + en.offset;
    if (C->ready_for_capture) {
        if (!en.state.filled) return cudaErrorInvalidValue;
    } else if (operand_cache::on_use(en.state) == operand_cache::Use::fill) {
        cudaError_t e = expand(dst);
        if (e == cudaSuccess) e = cudaEventRecord(en.filled, s);
        if (e != cudaSuccess) {
            operand_cache::on_fill_failed(en.state);
            return e;
        }
    } else if (auto e = cudaStreamWaitEvent(s, en.filled, 0); e != cudaSuccess) {
        return e;
    }
    *out = dst;
    return cudaSuccess;
}

cudaError_t get_table(BigCtx& ctx, Mode mode, std::uint32_t out, std::uint32_t in, int bkb, const Table*& table,
                      std::uint32_t splits = 0) {
    std::uint32_t key2 = 0;
    if (mode == kSplit) {
        key2 = splits ? splits : nvfp4_split_k(out, in);
        if (!key2 || key2 > in / 128U) return cudaErrorInvalidValue;
    }
    const auto key = std::make_tuple(static_cast<int>(mode), in, mode == kSplit ? key2 : 0u, static_cast<std::uint32_t>(bkb));
    if (const auto it = ctx.tables.find(key); it != ctx.tables.end()) {
        table = it->second.get();
        return cudaSuccess;
    }
    const auto [kbs, ends] = core::tall::k_plan(reduction(mode), in, key2, bkb);
    auto t = std::make_unique<Table>();
    t->nkb = static_cast<std::uint32_t>(kbs.size());
    t->nseg = static_cast<std::uint32_t>(ends.size());
    if (auto status = cudaMalloc(reinterpret_cast<void**>(&t->kbs), kbs.size() * sizeof(int)); status != cudaSuccess)
        return status;
    if (auto status = cudaMalloc(reinterpret_cast<void**>(&t->seg_end), ends.size() * sizeof(int)); status != cudaSuccess)
        return status;
    if (auto status = cudaMemcpy(t->kbs, kbs.data(), kbs.size() * sizeof(int), cudaMemcpyHostToDevice);
        status != cudaSuccess) return status;
    if (auto status = cudaMemcpy(t->seg_end, ends.data(), ends.size() * sizeof(int), cudaMemcpyHostToDevice);
        status != cudaSuccess) return status;
    // The pageable copies can return before the device transfer completes.
    // Publish only after nonblocking consumer streams can safely read the table.
    if (auto status = cudaStreamSynchronize(nullptr); status != cudaSuccess) return status;
    table = ctx.tables.emplace(key, std::move(t)).first->second.get();
    return cudaSuccess;
}

// big_epilogue issues a thread's aux / row-scale loads before its y stores: aux must be y itself or disjoint from it, and the
// f8 row scales must not overlap y.
bool epilogue_alias_ok(const BigArgs& a, std::uint32_t out, std::uint32_t rows, bool row_scales) {
    const auto disjoint = [](const void* p, std::size_t pb, const void* q, std::size_t qb) {
        const std::uintptr_t x = reinterpret_cast<std::uintptr_t>(p), y = reinterpret_cast<std::uintptr_t>(q);
        return x + pb <= y || y + qb <= x;
    };
    const std::size_t ybytes = static_cast<std::size_t>(rows) * out * sizeof(float);
    if (a.aux && a.aux != a.y && !disjoint(a.aux, ybytes, a.y, ybytes)) return false;
    return !row_scales || !a.rscale || disjoint(a.rscale, static_cast<std::size_t>(rows) * sizeof(float), a.y, ybytes);
}

// Launch facts that are one value for the life of a CUDA context are resolved once per (context, key) in the shared
// table (launch_smem.hpp: shared mutex, context ids, so a second device, a second host thread and a context
// recreated by a reset each resolve their own). A failed resolution is not recorded and is tried again by the next
// launch. STRIX_CUDA_DENSE_BIG_LAUNCH_CACHE=0, or a runtime without context ids, resolves on every launch as before.
bool launch_cache_enabled() {
    static const bool enabled = envcfg::flag("STRIX_CUDA_DENSE_BIG_LAUNCH_CACHE", true, EnvFlagMatch::exact);
    return enabled;
}

// The dynamic shared memory ceiling of one kernel specialization: CUDA applies the attribute to the current
// context, and a specialization always asks for the same bytes.
template <class Kernel>
cudaError_t reserve_smem(Kernel kernel, int bytes) {
    const auto symbol = reinterpret_cast<const void*>(kernel);
    if (!launch_cache_enabled()) return launch_smem::set_ceiling(symbol, bytes);
    int ceiling = 0;
    return launch_smem::context_value(launch_smem::current_context(), symbol, [symbol, bytes](int& size) {
        size = bytes;
        return launch_smem::set_ceiling(symbol, size);
    }, ceiling);
}

template <bool F16, int T, int NT, int MODE, int BKB, bool RoundBf16 = false, int MT = 4, int OutWarps = 2>
cudaError_t launch(const BigArgs& a, std::uint32_t out, std::uint32_t rows, cudaStream_t s) {
    using C = Tall16<F16, T, NT, MODE, BKB, RoundBf16, MT, OutWarps>;
    if (!epilogue_alias_ok(a, out, rows, false)) return cudaErrorInvalidValue;
    if (auto e = reserve_smem(big_kernel<F16, T, NT, MODE, BKB, RoundBf16, MT, OutWarps>, C::SMEM); e != cudaSuccess) return e;
    BigArgs b = a;
    b.tiles_x = (out + C::Outputs - 1) / C::Outputs;
    b.tiles_y = (rows + C::BN - 1) / C::BN;
    b.group = std::min<std::uint32_t>(b.tiles_x, g_group);
    big_kernel<F16, T, NT, MODE, BKB, RoundBf16, MT, OutWarps><<<b.tiles_x * b.tiles_y, C::Threads, C::SMEM, s>>>(b);
    return cudaGetLastError();
}

#include "../lowprec/bound_fp8.cuh"

}  // namespace

bool dense_big_fast8_supported() {
#if defined(STRIX_CUDA_FAST8_SM120A) || defined(STRIX_CUDA_FAST8_SM121A)
    // The properties of the current device against the images of this build. A failed query answers false and is
    // asked again.
    const auto probe = [](int& supported) -> cudaError_t {
        int device = -1;
        cudaDeviceProp prop{};
        if (const auto status = cudaGetDevice(&device); status != cudaSuccess) return status;
        if (const auto status = cudaGetDeviceProperties(&prop, device); status != cudaSuccess) return status;
        const auto arch = lowprec::device_for_sm(static_cast<unsigned>(prop.major), static_cast<unsigned>(prop.minor));
        bool image = false;
#if defined(STRIX_CUDA_FAST8_SM120A)
        image = prop.minor == 0;
#endif
#if defined(STRIX_CUDA_FAST8_SM121A)
        image = image || prop.minor == 1;
#endif
        supported = prop.major == 12 && image &&
                    lowprec::has_prefill_gemm(lowprec::PrefillGemm::row_e4m3, lowprec::capabilities(arch)) ? 1 : 0;
        return cudaSuccess;
    };
    int supported = 0;
    // One answer per context (a context is one device), under a key no kernel symbol can equal.
    static const char admission_key = 0;
    const auto status = launch_cache_enabled()
        ? launch_smem::context_value(launch_smem::current_context(), &admission_key, probe, supported)
        : probe(supported);
    return status == cudaSuccess && supported != 0;
#else
    return false;
#endif
}

namespace {

constexpr std::size_t kMaxE4m3Dimension = 0x7fffff00U;

struct E4m3Range {
    std::uintptr_t begin{}, end{};
    explicit operator bool() const { return begin != 0U; }
};

E4m3Range e4m3_range(const void* ptr, std::size_t rows, std::size_t stride, std::size_t width,
                     std::size_t alignment) {
    const auto address = reinterpret_cast<std::uintptr_t>(ptr);
    const auto available = std::numeric_limits<std::uintptr_t>::max() - address;
    if (!address || address % alignment != 0U || !rows || !width || stride < width ||
        stride % alignment != 0U || width > available || rows - 1U > (available - width) / stride) return {};
    return {address, address + (rows - 1U) * stride + width};
}

bool overlaps(E4m3Range a, E4m3Range b) { return a.begin < b.end && b.begin < a.end; }

using E4m3Ranges = std::array<E4m3Range, 3>;

E4m3Ranges e4m3_ranges(const lowprec::OperandView& view, const unsigned* failure, std::size_t rows, std::size_t padded_k) {
    if (view.outer_scales || view.metadata || view.plane_stride_bytes != 0U || view.scale_plane_stride_bytes != 0U ||
        view.column_stride_bytes != 0U) return {};
    return {e4m3_range(view.data, rows, view.row_stride_bytes, padded_k, 8U),
            e4m3_range(view.scales, rows, view.scale_row_stride_bytes, sizeof(float), alignof(float)),
            e4m3_range(failure, 1U, sizeof(unsigned), sizeof(unsigned), alignof(unsigned))};
}

bool valid_ranges(const E4m3Ranges& ranges) {
    return ranges[0] && ranges[1] && ranges[2] && !overlaps(ranges[0], ranges[1]) &&
           !overlaps(ranges[0], ranges[2]) && !overlaps(ranges[1], ranges[2]);
}

}  // namespace

cudaError_t dense_big_pack_e4m3_rows(const void* source, std::size_t source_stride_bytes, lowprec::Format source_format,
                                    std::size_t rows, std::size_t k, DenseE4m3Image image, cudaStream_t stream) {
    if ((source_format != lowprec::Format::bf16 && source_format != lowprec::Format::fp32) ||
        !rows || rows > kMaxE4m3Dimension || !k || k > kMaxE4m3Dimension) return cudaErrorInvalidValue;
    const std::size_t padded_k = pf::row_e4m3_padded_k(k);
    const auto source_size = lowprec::format_info(source_format).block_bytes;
    if (k > std::numeric_limits<std::size_t>::max() / source_size) return cudaErrorInvalidValue;
    const auto input = e4m3_range(source, rows, source_stride_bytes, k * source_size, source_size);
    const auto dst = e4m3_ranges(image.view(), image.failure, rows, padded_k);
    if (!input || !valid_ranges(dst) || std::ranges::any_of(dst, [&](auto r) { return overlaps(r, input); }))
        return cudaErrorInvalidValue;
    if (image.sticky_failure) {
        const auto sticky = e4m3_range(image.sticky_failure, 1U, sizeof(unsigned), sizeof(unsigned), alignof(unsigned));
        if (!sticky || overlaps(sticky, input) ||
            std::ranges::any_of(dst, [&](auto r) { return overlaps(r, sticky); }))
            return cudaErrorInvalidValue;
    }
    if (!dense_big_fast8_supported()) return cudaErrorNotSupported;
    if (auto status = cudaMemsetAsync(image.failure, 0, sizeof(unsigned), stream); status != cudaSuccess) return status;
    const auto grid = static_cast<unsigned>(rows);
    const auto width = static_cast<unsigned>(k), packed_width = static_cast<unsigned>(padded_k);
    if (source_format == lowprec::Format::bf16)
        pack_row_e4m3<<<grid, 256, 0, stream>>>(static_cast<const std::uint16_t*>(source),
            source_stride_bytes / source_size, width, packed_width, image);
    else
        pack_row_e4m3<<<grid, 256, 0, stream>>>(static_cast<const float*>(source),
            source_stride_bytes / source_size, width, packed_width, image);
    return cudaGetLastError();
}

cudaError_t dense_big_repack_e4m3_weights(lowprec::OperandView source, std::size_t rows, std::size_t k,
                                        DenseE4m3Image image, cudaStream_t stream) {
    if (!rows || rows > kMaxE4m3Dimension || !k || k > kMaxE4m3Dimension || source.outer_scales ||
        source.metadata || source.plane_stride_bytes || source.scale_plane_stride_bytes ||
        source.column_stride_bytes > 1U) return cudaErrorInvalidValue;
    const auto padded_k = pf::row_e4m3_padded_k(k);
    const auto codes = e4m3_range(source.data, rows, source.row_stride_bytes, k, 1U);
    const auto scales = e4m3_range(source.scales, rows, source.scale_row_stride_bytes, sizeof(float), alignof(float));
    const auto dst = e4m3_ranges(image.view(), image.failure, rows, padded_k);
    if (!codes || !scales || overlaps(codes, scales) || !valid_ranges(dst) ||
        std::ranges::any_of(dst, [&](auto r) { return overlaps(r, codes) || overlaps(r, scales); }))
        return cudaErrorInvalidValue;
    if (!dense_big_fast8_supported()) return cudaErrorNotSupported;
    if (auto status = cudaMemsetAsync(image.failure, 0, sizeof(unsigned), stream); status != cudaSuccess) return status;
    repack_row_e4m3<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        source, static_cast<unsigned>(k), static_cast<unsigned>(padded_k), image);
    return cudaGetLastError();
}

cudaError_t dense_big_e4m3_rows(const lowprec::Resolution<lowprec::GemmQContract>& route,
                               std::span<const DenseE4m3Projection> projections, cudaStream_t stream) {
    if (!pf::is_row_e4m3(route)) return cudaErrorNotSupported;
    if (projections.empty()) return cudaErrorInvalidValue;
    using C = Cfg8<4, 2, 3>;
    const auto format = route.candidate.contract.output;
    const auto output_size = lowprec::format_info(format).block_bytes;
    const auto output_range = [output_size](const lowprec::GemmQArgs& a) {
        if (a.output.plane_stride_bytes != 0U || a.n > std::numeric_limits<std::size_t>::max() / output_size)
            return E4m3Range{};
        return e4m3_range(a.output.data, a.m, a.output.row_stride_bytes, a.n * output_size, output_size);
    };
    for (std::size_t i = 0; i < projections.size(); ++i) {
        const auto& a = projections[i].args;
        if (!a.m || !a.n || !a.k || a.m > kMaxE4m3Dimension || a.n > kMaxE4m3Dimension || a.k > kMaxE4m3Dimension)
            return cudaErrorInvalidValue;
        const auto tiles_x = (a.n + C::Outputs - 1U) / C::Outputs;
        const auto tiles_y = (a.m + C::BN - 1U) / C::BN;
        const auto out = output_range(a);
        if (!out || tiles_y > 0x7fffffffU / tiles_x) return cudaErrorInvalidValue;
        for (std::size_t j = 0; j < projections.size(); ++j) {
            const auto& other = projections[j];
            const auto& b = other.args;
            const auto k = pf::row_e4m3_padded_k(b.k);
            const auto ra = e4m3_ranges(b.a, other.activation_failure, b.m, k);
            const auto rb = e4m3_ranges(b.b, other.weight_failure, b.n, k);
            const auto aliases = [out](auto r) { return overlaps(r, out); };
            if (!valid_ranges(ra) || !valid_ranges(rb) || std::ranges::any_of(ra, aliases) ||
                std::ranges::any_of(rb, aliases) || (j < i && overlaps(out, output_range(b))))
                return cudaErrorInvalidValue;
        }
    }
    if (!dense_big_fast8_supported()) return cudaErrorNotSupported;
    if (const auto status = reserve_smem(big_kernel_f8_rows<4, 2, 3>, C::SMEM); status != cudaSuccess) return status;
    for (const auto& projection : projections) {
        const auto& p = projection.args;
        BigArgs a{};
        a.A = static_cast<const std::uint16_t*>(p.b.data);
        a.P = static_cast<const std::uint16_t*>(p.a.data);
        a.scales = static_cast<const float*>(p.b.scales);
        a.rscale = static_cast<const float*>(p.a.scales);
        a.in = static_cast<std::uint32_t>(pf::row_e4m3_padded_k(p.k));
        a.out = static_cast<std::uint32_t>(p.n);
        a.rows = static_cast<std::uint32_t>(p.m);
        a.tiles_x = (a.out + C::Outputs - 1U) / C::Outputs;
        a.tiles_y = (a.rows + C::BN - 1U) / C::BN;
        a.group = std::min(a.tiles_x, g_group);
        const RowE4m3Args row_args{static_cast<unsigned char*>(p.output.data), projection.activation_failure,
                                  projection.weight_failure, p.a.row_stride_bytes, p.b.row_stride_bytes,
                                  p.output.row_stride_bytes, p.a.scale_row_stride_bytes, p.b.scale_row_stride_bytes,
                                  format == lowprec::Format::bf16};
        big_kernel_f8_rows<4, 2, 3><<<a.tiles_x * a.tiles_y, C::Threads, C::SMEM, stream>>>(a, row_args);
        if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
    }
    return cudaSuccess;
}

bool dense_big_supported(const DenseWeight& w) {
    if (w.out % 16 != 0 || w.data == nullptr) return false;
    if (w.format == WeightFormat::bf16 || w.format == WeightFormat::q8_0) return w.in % 32 == 0;
    if (w.format == WeightFormat::nvfp4) return w.in % 128 == 0;
    return false;
}

cudaError_t dense_big_prepare_bf16(std::span<const unsigned> input_widths, BigCtx& ctx) {
    if (const auto status = bind_device(ctx); status != cudaSuccess) return status;
    for (const auto width : input_widths) {
        if (width == 0U || width % 32U != 0U) return cudaErrorInvalidValue;
        const Table* table = nullptr;
        if (const auto status = get_table(ctx, kChain, 0U, width, 1, table); status != cudaSuccess) return status;
        if (!g_bkb2 || width % 128U != 0U) continue;
        if (const auto status = get_table(ctx, kChain, 0U, width, 2, table); status != cudaSuccess) return status;
    }
    return cudaSuccess;
}

cudaError_t dense_big_reserve(std::uint32_t max_rows, std::uint32_t max_in, std::uint64_t max_weight_elems, int max_terms, BigCtx* ctx) {
    Scratch& S = ctx ? *ctx : scratch();
    if (auto e = bind_device(S); e != cudaSuccess) return e;
    const std::uint32_t rp = (max_rows + 127) / 128 * 128;
    if (auto e = grow(&S.planes[0], &S.planes_bytes[0], static_cast<std::uint64_t>(std::max(1, max_terms)) * rp * max_in * 2); e != cudaSuccess) return e;
    if (auto e = grow(&S.planes[1], &S.planes_bytes[1], static_cast<std::uint64_t>(rp) * max_in * 2); e != cudaSuccess) return e;
    if (auto e = grow(&S.wexp, &S.wexp_bytes, max_weight_elems * 2); e != cudaSuccess) return e;
    if (auto e = grow(reinterpret_cast<void**>(&S.rscale), &S.rscale_bytes, static_cast<std::uint64_t>(rp) * 4); e != cudaSuccess) return e;
    return grow(reinterpret_cast<void**>(&S.scales), &S.scales_bytes, max_weight_elems / 32 * 4);
}

void dense_big_release(BigCtx* ctx) {
    Scratch& S = ctx ? *ctx : scratch();
    int previous = -1;
    (void)cudaGetDevice(&previous);
    if (S.device != -1) (void)cudaSetDevice(S.device);
    S.tables.clear();
    for (void* p : S.planes)
        if (p) cudaFree(p);
    if (S.wexp) cudaFree(S.wexp);
    if (S.scales) cudaFree(S.scales);
    if (S.rscale) cudaFree(S.rscale);
    S.planes[0] = S.planes[1] = S.wexp = nullptr;
    S.scales = S.rscale = nullptr;
    S.planes_bytes[0] = S.planes_bytes[1] = S.wexp_bytes = S.scales_bytes = S.rscale_bytes = 0;
    if (previous != -1) (void)cudaSetDevice(previous);
}
std::uint64_t dense_big_reserved_bytes(const BigCtx* ctx) {
    const Scratch& S = ctx ? *ctx : scratch();
    return S.planes_bytes[0] + S.planes_bytes[1] + S.wexp_bytes + S.scales_bytes + S.rscale_bytes;
}
BigCtx::~BigCtx() { dense_big_release(this); }
BigCtx* dense_big_ctx_create() { return new BigCtx(); }
void dense_big_ctx_destroy(BigCtx* ctx) {
    if (!ctx) return;
    delete ctx;
}

BigOperandCache* dense_big_cache_create() { return new BigOperandCache(); }
void dense_big_cache_destroy(BigOperandCache* cache) { delete cache; }
void dense_big_ctx_attach_cache(BigCtx* ctx, BigOperandCache* cache) {
    if (ctx) ctx->cache = cache;
}
void dense_big_ctx_set_tile_feed(BigCtx* ctx, ftile::Feed feed) {
    if (ctx) ctx->feed = feed;
}

cudaError_t dense_big_cache_reserve(BigOperandCache* cache, const DenseWeight* weights, std::size_t n, BigClass cls, operand_cache::Mode mode,
                                    std::uint64_t cap_bytes, BigCacheReport* report) {
    if (cache == nullptr || (n > 0 && weights == nullptr)) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(cache->mu);
    if (cache->reserved) {
        if (report) *report = cache->report;
        return cudaSuccess;
    }
    int device = -1;
    if (auto e = cudaGetDevice(&device); e != cudaSuccess) return e;
    // the operand class dense_big_gemm uses for each weight (q8_0 always folds; nvfp4 is e4m3 under FAST8, the e2m1 W tile under
    // FAST4, f16 otherwise)
    const bool f8 = cls == BigClass::fast8, f4 = cls == BigClass::fast4;
    std::vector<operand_cache::Candidate> cand;
    std::vector<std::pair<const DenseWeight*, operand_cache::Kind>> who;
    for (std::size_t i = 0; i < n; ++i) {
        const DenseWeight& w = weights[i];
        if (!dense_big_supported(w)) continue;
        operand_cache::Kind k;
        if (w.format == WeightFormat::nvfp4) k = f4 ? operand_cache::Kind::e2m1_tile : f8 ? operand_cache::Kind::e4m3 : operand_cache::Kind::f16;
        else if (w.format == WeightFormat::q8_0) k = operand_cache::Kind::q8_bf16;
        else continue;  // bf16: the GEMM reads the weight directly
        if (!operand_cache::admits(mode, k)) continue;
        cand.push_back({w.data, operand_cache::entry_bytes(k, w.out, w.in)});
        who.emplace_back(&w, k);
    }
    std::size_t free_b = 0, total_b = 0;
    if (auto e = cudaMemGetInfo(&free_b, &total_b); e != cudaSuccess) return e;
    BigCacheReport rep;
    rep.f8 = f8;
    rep.f4 = f4;
    rep.budget_bytes = operand_cache::budget(mode, free_b, total_b, cap_bytes);
    const operand_cache::Plan p = operand_cache::plan(cand, rep.budget_bytes);
    rep.wanted_bytes = p.wanted_bytes;
    rep.arena_bytes = p.arena_bytes;
    rep.admitted = p.admitted;
    rep.rejected = p.rejected;
    if (p.arena_bytes > 0 && cudaMalloc(&cache->arena, p.arena_bytes) != cudaSuccess) {
        (void)cudaGetLastError();  // not sticky: degrade to per-call expansion, report nothing resident
        cache->arena = nullptr;
        rep.rejected += rep.admitted;
        rep.admitted = 0;
        rep.arena_bytes = 0;
    }
    if (cache->arena != nullptr) {
        for (std::size_t i = 0; i < who.size(); ++i) {
            if (p.offset[i] == operand_cache::kNone) continue;
            const auto key = std::make_pair(who[i].first->data, static_cast<int>(who[i].second));
            if (cache->entries.count(key)) continue;  // duplicate weight: one entry
            BigOperandCache::Entry en;
            en.offset = p.offset[i];
            en.out = who[i].first->out;
            en.in = who[i].first->in;
            if (auto e = cudaEventCreateWithFlags(&en.filled, cudaEventDisableTiming); e != cudaSuccess) {
                for (auto& kv : cache->entries) (void)cudaEventDestroy(kv.second.filled);
                cache->entries.clear();
                (void)cudaFree(cache->arena);
                cache->arena = nullptr;
                return e;
            }
            cache->entries.emplace(key, en);
        }
    }
    cache->device = device;
    cache->reserved = true;
    cache->report = rep;
    if (report) *report = rep;
    return cudaSuccess;
}

cudaError_t dense_big_split(const float* x, std::uint32_t rows, std::uint32_t in, WeightFormat fmt, int terms, BigAct* out, cudaStream_t s, BigCtx* ctx, bool f8) {
    if (f8 && !dense_big_fast8_supported()) return cudaErrorNotSupported;
    if (rows == 0 || in % 32 != 0 || terms < 1 || terms > 3) return cudaErrorInvalidValue;
    Scratch& S = ctx ? *ctx : scratch();
    if (auto e = bind_device(S); e != cudaSuccess) return e;
    const std::uint32_t rp = (rows + 127) / 128 * 128;
    const bool f16 = fmt == WeightFormat::nvfp4;
    const int T = f16 ? 1 : terms;
    const int slot = f16 ? 1 : 0;
    if (auto e = grow(&S.planes[slot], &S.planes_bytes[slot], static_cast<std::uint64_t>(T) * rp * in * 2); e != cudaSuccess) return e;
    std::uint16_t* pl = static_cast<std::uint16_t*>(S.planes[slot]);
    if (f8 && f16 && in % 128 == 0) {
        if (auto e = grow(reinterpret_cast<void**>(&S.rscale), &S.rscale_bytes, static_cast<std::uint64_t>(rp) * 4); e != cudaSuccess) return e;
        quant_e4m3_kernel<<<rp, 256, 0, s>>>(x, static_cast<unsigned char*>(S.planes[slot]), S.rscale, rows, in);
        out->f8 = true;
    } else if (f16) {
        out->f8 = false;
        const std::size_t n = static_cast<std::size_t>(rp) * (in >> 2);
        split_f16_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(x, pl, rows, rp, in);
    } else {
        out->f8 = false;
        const std::size_t n = static_cast<std::size_t>(rp) * (in >> 3);
        const unsigned g = static_cast<unsigned>((n + 255) / 256);
        if (T == 1) split_bf16_kernel<1><<<g, 256, 0, s>>>(x, pl, rows, rp, in);
        else if (T == 2) split_bf16_kernel<2><<<g, 256, 0, s>>>(x, pl, rows, rp, in);
        else split_bf16_kernel<3><<<g, 256, 0, s>>>(x, pl, rows, rp, in);
    }
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    out->planes = S.planes[slot];
    out->rows = rows;
    out->rows_pad = rp;
    out->in = in;
    out->terms = T;
    out->f16 = f16;
    return cudaSuccess;
}

bool dense_big_fast4_supported() {
    // The independently linked tile object checks its own native images.
    return ftile::supported();
}

namespace {
// The FAST4 X tile + row scales of one activation into the context scratch; `quantise(x_tile, rs)` enqueues the producer.
template <class Quantise>
cudaError_t split4_into(std::uint32_t rows, std::uint32_t in, BigAct* out, BigCtx* ctx, Quantise quantise) {
    if (!dense_big_fast4_supported()) return cudaErrorNotSupported;
    if (out == nullptr || rows == 0 || in % ftile::kK != 0) return cudaErrorInvalidValue;
    Scratch& S = ctx ? *ctx : scratch();
    if (auto e = bind_device(S); e != cudaSuccess) return e;
    const std::uint32_t rp = ftile::rows_padded(rows);
    if (auto e = grow(&S.planes[1], &S.planes_bytes[1], ftile::x_tile_bytes(rp, in)); e != cudaSuccess) return e;
    if (auto e = grow(reinterpret_cast<void**>(&S.rscale), &S.rscale_bytes, static_cast<std::uint64_t>(rp) * 4); e != cudaSuccess) return e;
    if (auto e = quantise(static_cast<std::uint8_t*>(S.planes[1]), S.rscale); e != cudaSuccess) return e;
    *out = BigAct{};
    out->planes = S.planes[1];
    out->rows = rows;
    out->rows_pad = rp;
    out->in = in;
    out->terms = 1;
    out->f16 = true;  // the nvfp4 weight class
    out->f4 = true;
    return cudaSuccess;
}
}  // namespace

cudaError_t dense_big_split4(const float* x, std::uint32_t rows, std::uint32_t in, BigAct* out, cudaStream_t s, BigCtx* ctx) {
    if (!dense_big_fast4_supported()) return cudaErrorNotSupported;
    if (x == nullptr) return cudaErrorInvalidValue;
    return split4_into(rows, in, out, ctx, [&](std::uint8_t* xt, float* rs) { return ftile::quantize_enqueue(x, rows, in, xt, rs, s); });
}

cudaError_t dense_big_split4(const std::uint16_t* x_bf16, std::uint32_t rows, std::uint32_t in, BigAct* out, cudaStream_t s, BigCtx* ctx) {
    if (!dense_big_fast4_supported()) return cudaErrorNotSupported;
    if (x_bf16 == nullptr) return cudaErrorInvalidValue;
    return split4_into(rows, in, out, ctx,
                       [&](std::uint8_t* xt, float* rs) { return ftile::quantize_enqueue(x_bf16, rows, in, xt, rs, s); });
}

bool dense_big_norm_split4_fits(std::uint32_t in) { return ftile::norm_quantize_fits(in); }

cudaError_t dense_big_norm_split4(const float* x, const float* gain, float eps, std::uint32_t rows, std::uint32_t in, BigAct* out,
                                  cudaStream_t s, BigCtx* ctx) {
    if (!dense_big_fast4_supported()) return cudaErrorNotSupported;
    if (x == nullptr || !ftile::norm_quantize_fits(in)) return cudaErrorInvalidValue;
    return split4_into(rows, in, out, ctx,
                       [&](std::uint8_t* xt, float* rs) { return ftile::norm_quantize_enqueue(x, gain, eps, rows, in, xt, rs, s); });
}

cudaError_t dense_big_gated_norm_split4(const float* x, const float* z, const float* gain, float eps, std::uint32_t rows, std::uint32_t in,
                                        BigAct* out, cudaStream_t s, BigCtx* ctx) {
    if (!dense_big_fast4_supported()) return cudaErrorNotSupported;
    if (x == nullptr || z == nullptr || gain == nullptr || !ftile::norm_quantize_fits(in)) return cudaErrorInvalidValue;
    return split4_into(rows, in, out, ctx, [&](std::uint8_t* xt, float* rs) {
        return ftile::gated_norm_quantize_enqueue(x, z, gain, eps, rows, in, xt, rs, s);
    });
}

namespace {
// W tile operand of w: the resident entry (repacked once) or, without a cache, a per-call repack into the context scratch at `slot`
// (0 or 1, so a fused gate/up call keeps both operands live).
cudaError_t tile_operand(Scratch& S, const DenseWeight& w, cudaStream_t s, int slot, const std::uint8_t** out) {
    const auto repack = [&](unsigned char* d) {
        return ftile::repack_enqueue(static_cast<const std::uint8_t*>(w.data), w.out, w.in, d, s);
    };
    unsigned char* res = nullptr;
    if (auto e = cached_operand(S, w, operand_cache::Kind::e2m1_tile, s, repack, &res); e != cudaSuccess) return e;
    if (res == nullptr) {
        const std::uint64_t bytes = ftile::w_tile_bytes(w.out, w.in);
        if (auto e = grow(&S.wexp, &S.wexp_bytes, 2 * bytes); e != cudaSuccess) return e;
        res = static_cast<unsigned char*>(S.wexp) + slot * bytes;
        if (auto e = repack(res); e != cudaSuccess) return e;
    }
    *out = res;
    return cudaSuccess;
}
struct BulkFeedShape {
    std::uint32_t in = 0, out = 0;
    ftile::Epi epilogue = ftile::Epi::store;
    bool restricted = false;
    bool valid = true;
};

BulkFeedShape bulk_feed_shape() {
    const char* raw = envcfg::text("STRIX_CUDA_FAST4_BULK_SHAPE");
    if (!raw || !*raw) return {};

    BulkFeedShape shape;
    shape.restricted = true;
    std::string_view rest(raw);
    for (auto* dimension : {&shape.in, &shape.out}) {
        const auto colon = rest.find(':');
        if (colon == std::string_view::npos) return {.restricted = true, .valid = false};
        const char* end = rest.data() + colon;
        const auto result = std::from_chars(rest.data(), end, *dimension);
        if (result.ec != std::errc{} || result.ptr != end || *dimension == 0)
            return {.restricted = true, .valid = false};
        rest.remove_prefix(colon + 1U);
    }
    if (rest == "glu") shape.epilogue = ftile::Epi::glu;
    else if (rest == "residual") shape.epilogue = ftile::Epi::residual;
    else if (rest == "silu_mul") shape.epilogue = ftile::Epi::silu_mul;
    else if (rest != "store") shape.valid = false;
    return shape;
}

cudaError_t enqueue_gemm4(ftile::GemmArgs& g, ftile::Feed requested, cudaStream_t stream) {
    g.feed = requested;
    if (requested == ftile::Feed::bulk) {
        static const BulkFeedShape shape = bulk_feed_shape();
        if (!shape.valid) return cudaErrorInvalidValue;
        if (shape.restricted && (shape.in != g.in || shape.out != g.out || shape.epilogue != g.epi))
            g.feed = ftile::Feed::lsu;
    }
    return ftile::gemm_enqueue(g, stream);
}

cudaError_t gemm4(Scratch& S, const DenseWeight& w, const BigAct& a, float* y, const float* aux, BigEpi epi, cudaStream_t s) {
    ftile::GemmArgs g;
    if (auto e = tile_operand(S, w, s, 0, &g.w); e != cudaSuccess) return e;
    g.x = static_cast<const std::uint8_t*>(a.planes);
    g.rs = S.rscale;
    g.aux = aux;
    g.y = y;
    g.gs = w.gscale;
    g.out = w.out;
    g.in = w.in;
    g.rows = a.rows;
    g.rows_pad = a.rows_pad;
    g.epi = epi == BigEpi::residual ? ftile::Epi::residual : epi == BigEpi::silu_mul ? ftile::Epi::silu_mul : ftile::Epi::store;
    return enqueue_gemm4(g, S.feed, s);
}
}  // namespace

namespace {
// one fused gate/up launch; exactly one of y (FP32 rows) / y16 (BF16 rows, nvfp4-tile-h16-v1) is set
cudaError_t glu4(const DenseWeight& gate, const DenseWeight& up, const BigAct& a, float* y, std::uint16_t* y16, cudaStream_t s,
                 BigCtx* ctx) {
    if (!a.f4 || !dense_big_fast4_supported()) return cudaErrorInvalidValue;
    if (gate.format != WeightFormat::nvfp4 || up.format != WeightFormat::nvfp4 || gate.out != up.out || gate.in != up.in ||
        a.in != gate.in || !dense_big_supported(gate) || !dense_big_supported(up))
        return cudaErrorInvalidValue;
    Scratch& S = ctx ? *ctx : scratch();
    if (auto e = bind_device(S); e != cudaSuccess) return e;
    ftile::GemmArgs g;
    if (auto e = tile_operand(S, gate, s, 0, &g.w); e != cudaSuccess) return e;
    if (auto e = tile_operand(S, up, s, 1, &g.w2); e != cudaSuccess) return e;
    g.x = static_cast<const std::uint8_t*>(a.planes);
    g.rs = S.rscale;
    g.y = y;
    g.y16 = y16;
    g.gs = gate.gscale;
    g.gs2 = up.gscale;
    g.out = gate.out;
    g.in = gate.in;
    g.rows = a.rows;
    g.rows_pad = a.rows_pad;
    g.epi = ftile::Epi::glu;
    return enqueue_gemm4(g, S.feed, s);
}
}  // namespace

cudaError_t dense_big_glu4(const DenseWeight& gate, const DenseWeight& up, const BigAct& a, float* y, cudaStream_t s, BigCtx* ctx) {
    if (y == nullptr) return cudaErrorInvalidValue;
    return glu4(gate, up, a, y, nullptr, s, ctx);
}
cudaError_t dense_big_glu4(const DenseWeight& gate, const DenseWeight& up, const BigAct& a, std::uint16_t* y_bf16, cudaStream_t s,
                           BigCtx* ctx) {
    if (y_bf16 == nullptr) return cudaErrorInvalidValue;
    return glu4(gate, up, a, nullptr, y_bf16, s, ctx);
}

namespace {
cudaError_t cached_e4m3_operand(BigCtx& ctx, const DenseWeight& w, cudaStream_t s, unsigned char** out) {
    return cached_operand(ctx, w, operand_cache::Kind::e4m3, s, [&](unsigned char* dst) {
        return nvfp4_expand_e4m3(w, dst, s);
    }, out);
}
} // namespace

struct NarrowRows {
    struct Operands {
        BigOperandCache cache;
        BigCtx ctx;
    };
    Operands fp4, fp8;
    std::uint32_t max_rows;
    cudaStream_t stream;
    // Preparation is synchronous; the caller drains its stream before destruction.
    Operands& get(core::dense::Activation activation) {
        return activation == core::dense::Activation::fp4 ? fp4 : fp8;
    }
};

cudaError_t narrow_rows_create(std::span<const NarrowWeight> weights, std::uint32_t max_rows,
                              cudaStream_t stream, NarrowRows** out) {
    using core::dense::Activation;
    if (!out || weights.empty() || max_rows == 0 || max_rows > kMaxShortRows) return cudaErrorInvalidValue;
    std::unique_ptr<NarrowRows> plan(new NarrowRows{.fp4 = {}, .fp8 = {}, .max_rows = max_rows, .stream = stream});
    for (const auto& job : weights) {
        const auto& w = job.weight;
        if (job.activation == Activation::native ||
            core::dense::select(job.activation, w.format == WeightFormat::nvfp4, w.in, w.out) == Activation::native ||
            !dense_big_supported(w)) return cudaErrorInvalidValue;
    }
    for (const auto activation : {Activation::fp4, Activation::fp8}) {
        std::vector<DenseWeight> selected;
        std::uint32_t max_in = 0;
        for (const auto& job : weights) {
            if (job.activation != activation) continue;
            selected.push_back(job.weight);
            max_in = std::max(max_in, job.weight.in);
        }
        if (selected.empty()) continue;
        const bool fp4 = activation == Activation::fp4;
        if (!(fp4 ? dense_big_fast4_supported() : dense_big_fast8_supported())) return cudaErrorNotSupported;
        auto& op = plan->get(activation);
        // Only activation storage is needed because every weight must fit the resident arena.
        if (auto e = dense_big_reserve(max_rows, max_in, 0, 1, &op.ctx); e != cudaSuccess) return e;
        BigCacheReport report;
        if (auto e = dense_big_cache_reserve(&op.cache, selected.data(), selected.size(),
                                            fp4 ? BigClass::fast4 : BigClass::fast8,
                                            operand_cache::Mode::on, 0, &report); e != cudaSuccess) return e;
        if (report.rejected != 0) return cudaErrorMemoryAllocation;
        dense_big_ctx_attach_cache(&op.ctx, &op.cache);
        cudaError_t status = cudaSuccess;
        for (const auto& w : selected) {
            if (fp4) {
                const std::uint8_t* tile = nullptr;
                status = tile_operand(op.ctx, w, stream, 0, &tile);
            } else {
                unsigned char* operand = nullptr;
                status = cached_e4m3_operand(op.ctx, w, stream, &operand);
            }
            if (status != cudaSuccess) break;
        }
        const auto drained = cudaStreamSynchronize(stream);
        if (status != cudaSuccess) return status;
        if (drained != cudaSuccess) return drained;
        op.cache.ready_for_capture = true;
    }
    *out = plan.release();
    return cudaSuccess;
}

void narrow_rows_destroy(NarrowRows* plan) { delete plan; }

cudaError_t narrow_rows_project(NarrowRows* plan, const NarrowWeight& job, const float* x,
                               std::uint32_t rows, float* y, const float* residual) {
    using core::dense::Activation;
    if (!plan || !x || !y || rows == 0 || rows > plan->max_rows || job.activation == Activation::native)
        return cudaErrorInvalidValue;
    auto& op = plan->get(job.activation);
    // The projection must be one of the resident weights prepared on this plan.
    const auto kind = job.activation == Activation::fp4 ? operand_cache::Kind::e2m1_tile : operand_cache::Kind::e4m3;
    if (!op.cache.entries.contains({job.weight.data, static_cast<int>(kind)})) return cudaErrorInvalidValue;
    BigAct act;
    const auto e = job.activation == Activation::fp4
        ? dense_big_split4(x, rows, job.weight.in, &act, plan->stream, &op.ctx)
        : dense_big_split(x, rows, job.weight.in, job.weight.format, 1, &act, plan->stream, &op.ctx, true);
    if (e != cudaSuccess) return e;
    return dense_big_gemm(job.weight, act, y, residual, residual ? BigEpi::residual : BigEpi::none, plan->stream, &op.ctx);
}

enum class Bf16Tile { regular, compact, fixture };

static cudaError_t dense_big_gemm_impl(const DenseWeight& w, const BigAct& a, float* y, const float* aux,
                                      BigEpi epi, cudaStream_t s, BigCtx* ctx, Bf16Tile tile);

cudaError_t dense_big_gemm(const DenseWeight& w, const BigAct& a, float* y, const float* aux,
                           BigEpi epi, cudaStream_t s, BigCtx* ctx) {
    return dense_big_gemm_impl(w, a, y, aux, epi, s, ctx, Bf16Tile::regular);
}

cudaError_t dense_big_bf16_compact(const DenseWeight& w, const BigAct& a, float* y,
                                  BigEpi epi, cudaStream_t s, BigCtx* ctx) {
    if (w.format != WeightFormat::bf16 || w.out == 0 || w.out > kCompactBf16Outputs ||
        a.terms != 3 || a.f4 || a.f8 || (epi != BigEpi::none && epi != BigEpi::round_bf16))
        return cudaErrorInvalidValue;
    return dense_big_gemm_impl(w, a, y, nullptr, epi, s, ctx, Bf16Tile::compact);
}

cudaError_t dense_big_bf16_fused_rows(const Bf16DenseRowGroup& group, unsigned rows,
                                     core::Bf16Operand operand, cudaStream_t stream) {
    if (!detail::fused_bf16_rows_admitted(group, rows)) return cudaErrorInvalidValue;
    FusedBf16Rows call{};
    call.input = group.input;
    call.width = group.input_width;
    call.rows = rows;
    unsigned tiles = 0;
    constexpr unsigned tile_outputs = FusedBf16Tile<3, false>::Outputs;
    for (std::size_t i = 0; i < group.projections.size(); ++i) {
        const auto& p = group.projections[i];
        tiles += 1U + (p.outputs - 1U) / tile_outputs;
        call.projections[i] = {p.weights, p.output, p.outputs, tiles};
    }
    for (auto i = group.projections.size(); i < kMaxBf16RowProjections; ++i)
        call.projections[i].end_tile = tiles;

    const auto launch = [&]<int Terms, bool Round>() {
        using C = FusedBf16Tile<Terms, Round>;
        const dim3 grid(tiles, (rows + C::BN - 1U) / C::BN);
        fused_bf16_rows_kernel<Terms, Round><<<grid, C::Threads, 0, stream>>>(call);
        return cudaGetLastError();
    };
    const bool round = group.projections.front().round_bf16;
    if (core::exact_bf16_planes(operand) == 1)
        return round ? launch.template operator()<1, true>() : launch.template operator()<1, false>();
    return round ? launch.template operator()<3, true>() : launch.template operator()<3, false>();
}

#if defined(STRIX_B4_CUDA_FIXTURE)
cudaError_t dense_big_bf16_fixture(const DenseWeight& w, const BigAct& a, float* y, cudaStream_t s, BigCtx* ctx) {
    using Plan = strix::core::tall::Bf16ExactPlan;
    const auto padded_rows = (std::uint64_t{a.rows} + Plan::rows - 1) / Plan::rows * Plan::rows;
    if (w.format != WeightFormat::bf16 || w.out == 0 || w.in == 0 || a.rows == 0 || a.rows_pad < padded_rows ||
        a.planes == nullptr || y == nullptr || a.f4 || a.f8 || a.terms != Plan::planes)
        return cudaErrorInvalidValue;
    return dense_big_gemm_impl(w, a, y, nullptr, BigEpi::none, s, ctx, Bf16Tile::fixture);
}
#endif

static cudaError_t dense_big_gemm_impl(const DenseWeight& w, const BigAct& a, float* y, const float* aux,
                                      BigEpi epi, cudaStream_t s, BigCtx* ctx, Bf16Tile tile) {
    if (a.f8 && !dense_big_fast8_supported()) return cudaErrorNotSupported;
    if (!dense_big_supported(w) || a.in != w.in || a.f16 != (w.format == WeightFormat::nvfp4)) return cudaErrorInvalidValue;
    const bool round_bf16 = epi == BigEpi::round_bf16;
    // The rounded epilogue runs on the three-term chain and on the one-plane chain of a BF16-exact operand
    // (bf16_rows: same accumulator bits as three terms, so the same rounded output).
    if (round_bf16 && (w.format != WeightFormat::bf16 || (a.terms != 3 && a.terms != 1) || a.f4 || a.f8))
        return cudaErrorInvalidValue;
    if (!round_bf16 && epi != BigEpi::none && aux == nullptr) return cudaErrorInvalidValue;
    Scratch& S = ctx ? *ctx : scratch();
    if (auto e = bind_device(S); e != cudaSuccess) return e;
    if (a.f4) {
        if (w.format != WeightFormat::nvfp4 || !dense_big_fast4_supported()) return cudaErrorInvalidValue;
        return gemm4(S, w, a, y, aux, epi, s);
    }
    BigArgs ba{};
    ba.P = static_cast<const std::uint16_t*>(a.planes);
    ba.y = y;
    ba.aux = round_bf16 ? nullptr : aux;
    ba.out = w.out;
    ba.in = w.in;
    ba.rows = a.rows;
    ba.rows_pad = a.rows_pad;
    ba.gscale = w.gscale;
    ba.epi = round_bf16 ? static_cast<int>(BigEpi::none) : static_cast<int>(epi);
    const std::uint64_t elems = static_cast<std::uint64_t>(w.out) * w.in;
    Mode mode = kChain;
    if (w.format == WeightFormat::bf16) {
        ba.A = static_cast<const std::uint16_t*>(w.data);
    } else if (w.format == WeightFormat::q8_0) {
        mode = kFold;
        const std::size_t nb = elems / 32;
        const std::uint64_t soff = operand_cache::scales_offset(operand_cache::Kind::q8_bf16, w.out, w.in);
        const auto expand_q8 = [&](std::uint16_t* vals, float* scales) {
            expand_q8_kernel<<<static_cast<unsigned>((nb + 255) / 256), 256, 0, s>>>(static_cast<const unsigned char*>(w.data), nb, vals, scales);
            return cudaGetLastError();
        };
        unsigned char* res = nullptr;
        if (auto e = cached_operand(S, w, operand_cache::Kind::q8_bf16, s,
                                    [&](unsigned char* d) { return expand_q8(reinterpret_cast<std::uint16_t*>(d), reinterpret_cast<float*>(d + soff)); }, &res);
            e != cudaSuccess)
            return e;
        if (res != nullptr) {
            ba.A = reinterpret_cast<const std::uint16_t*>(res);
            ba.scales = reinterpret_cast<float*>(res + soff);
        } else {
            if (auto e = grow(&S.wexp, &S.wexp_bytes, elems * 2); e != cudaSuccess) return e;
            if (auto e = grow(reinterpret_cast<void**>(&S.scales), &S.scales_bytes, elems / 32 * 4); e != cudaSuccess) return e;
            if (auto e = expand_q8(static_cast<std::uint16_t*>(S.wexp), S.scales); e != cudaSuccess) return e;
            ba.A = static_cast<const std::uint16_t*>(S.wexp);
            ba.scales = S.scales;
        }
    } else if (a.f8) {
        unsigned char* res = nullptr;
        if (auto e = cached_e4m3_operand(S, w, s, &res);
            e != cudaSuccess)
            return e;
        if (res != nullptr) {
            ba.A = reinterpret_cast<const std::uint16_t*>(res);
        } else {
            if (auto e = grow(&S.wexp, &S.wexp_bytes, elems * 2); e != cudaSuccess) return e;
            if (auto e = nvfp4_expand_e4m3(w, S.wexp, s); e != cudaSuccess) return e;
            ba.A = static_cast<const std::uint16_t*>(S.wexp);
        }
        ba.rscale = S.rscale;
        return enqueue_bound_fp8<4, 2, 3>(ba, w.out, a.rows, s);
    } else {
        mode = kSplit;
        unsigned char* res = nullptr;
        if (auto e = cached_operand(S, w, operand_cache::Kind::f16, s, [&](unsigned char* d) { return nvfp4_expand_f16(w, d, s); }, &res);
            e != cudaSuccess)
            return e;
        if (res != nullptr) {
            ba.A = reinterpret_cast<const std::uint16_t*>(res);
        } else {
            if (auto e = grow(&S.wexp, &S.wexp_bytes, elems * 2); e != cudaSuccess) return e;
            if (auto e = nvfp4_expand_f16(w, S.wexp, s); e != cudaSuccess) return e;
            ba.A = static_cast<const std::uint16_t*>(S.wexp);
        }
    }
    const int bkb = (w.in % 128 == 0 && a.terms <= 2 && g_bkb2) ? 2 : 1;
    const Table* tb = nullptr;
    if (const auto status = get_table(S, mode, w.out, w.in, bkb, tb, w.nvfp4_splits); status != cudaSuccess) return status;
    ba.kbs = tb->kbs;
    ba.seg_end = tb->seg_end;
    ba.nseg = tb->nseg;
    ba.nkb = tb->nkb;
    if (mode == kSplit) return bkb == 2 ? launch<true, 1, 4, kSplit, 2>(ba, w.out, a.rows, s) : launch<true, 1, 4, kSplit, 1>(ba, w.out, a.rows, s);
    if (mode == kFold) {
        if (a.terms == 1) return bkb == 2 ? launch<false, 1, 4, kFold, 2>(ba, w.out, a.rows, s) : launch<false, 1, 2, kFold, 1>(ba, w.out, a.rows, s);
        if (a.terms == 2) return bkb == 2 ? launch<false, 2, 2, kFold, 2>(ba, w.out, a.rows, s) : launch<false, 2, 2, kFold, 1>(ba, w.out, a.rows, s);
        return launch<false, 3, 2, kFold, 1>(ba, w.out, a.rows, s);
    }
    if (a.terms == 1 && round_bf16)
        return bkb == 2 ? launch<false, 1, 4, kChain, 2, true>(ba, w.out, a.rows, s) : launch<false, 1, 4, kChain, 1, true>(ba, w.out, a.rows, s);
    if (a.terms == 1) return bkb == 2 ? launch<false, 1, 4, kChain, 2>(ba, w.out, a.rows, s) : launch<false, 1, 4, kChain, 1>(ba, w.out, a.rows, s);
    if (a.terms == 2) return bkb == 2 ? launch<false, 2, 4, kChain, 2>(ba, w.out, a.rows, s) : launch<false, 2, 4, kChain, 1>(ba, w.out, a.rows, s);
#if defined(STRIX_B4_CUDA_FIXTURE)
    if (tile == Bf16Tile::fixture) {
        using Plan = strix::core::tall::Bf16ExactPlan;
        constexpr int row_fragments = Plan::rows / (4 * 8);
        constexpr int output_fragments = Plan::outputs / (2 * 16);
        using Shape = Tall16<false, Plan::planes, row_fragments, kChain, 1, false, output_fragments, 2>;
        static_assert(Shape::tile.rows == Plan::rows && Shape::tile.outputs == Plan::outputs &&
                      Shape::tile.k == Plan::block_k);
        return launch<false, Plan::planes, row_fragments, kChain, 1, false, output_fragments, 2>(ba, w.out, a.rows, s);
    }
#endif
    if (tile == Bf16Tile::compact) {
        // 32 outputs x 32 rows. The CTA reads the same K table and each
        // accumulator sees the same two K16 steps and lo/mid/hi MMA sequence.
        if (round_bf16) return launch<false, 3, 1, kChain, 1, true, 2, 1>(ba, w.out, a.rows, s);
        return launch<false, 3, 1, kChain, 1, false, 2, 1>(ba, w.out, a.rows, s);
    }
    if (round_bf16) return launch<false, 3, 4, kChain, 1, true>(ba, w.out, a.rows, s);
    return launch<false, 3, 4, kChain, 1>(ba, w.out, a.rows, s);
}

}  // namespace strix::cuda_core
