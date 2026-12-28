// Dense rows: BF16 / Q8_0 / F32 weights, FP32 accumulation in the fixed order documented in dense.hpp.
#include "strix/device/decode_geometry.hpp"
#include "../head_argmax.cuh"
#include "strix/cuda_core/dense.hpp"
#include "strix/cuda_core/nvfp4.hpp"
#include "strix/env_flags.hpp"
#include "strix/serve/head_raster.hpp"

#include "../resident_tail.cuh"
#include "../step_rows.cuh"
#include "dense_mma.hpp"
#include "row_dot.cuh"
#include "row_plan.hpp"
#include "rows_bf16_epilogue.cuh"
#include "rows_f32_input_major.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>

namespace strix::cuda_core {
namespace {

using row_dot::dot_bf16;
using row_dot::dot_q8;
using row_dot::prefetch_row;

template <int R>
__device__ __forceinline__ void dot_f32(const float* wrow, const float* x, std::uint32_t in, std::uint32_t rows, int lane,
                                        float (&acc)[R]) {
    const std::uint32_t nch = in >> 3;
    for (std::uint32_t c = lane; c < nch; c += 32) {
        const float4 wa = reinterpret_cast<const float4*>(wrow)[c * 2], wb = reinterpret_cast<const float4*>(wrow)[c * 2 + 1];
        const float w[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (static_cast<std::uint32_t>(r) < rows) {
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<std::size_t>(r) * in + c * 8);
                const float4 a = xp[0], b = xp[1];
                const float xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                float s = acc[r];
#pragma unroll
                for (int j = 0; j < 8; ++j) s = __fadd_rn(s, __fmul_rn(w[j], xv[j]));
                acc[r] = s;
            }
        }
    }
}

template <WeightFormat F, int R, int ORO>
__device__ __forceinline__ void dot_any(const void* w, std::uint32_t o, const float* x, std::uint32_t in, std::uint32_t rows,
                                        int lane, float (&acc)[ORO][R], bool stream_weights) {
    if constexpr (F == WeightFormat::bf16) {
        dot_bf16<R, ORO>(static_cast<const std::uint16_t*>(w) + static_cast<std::size_t>(o) * in,
                        in, x, in, rows, lane, acc, stream_weights);
    } else {
        static_assert(ORO == 1, "only bf16 has multi-row warps");
        float(&a1)[R] = acc[0];
        if constexpr (F == WeightFormat::f32)
            dot_f32<R>(static_cast<const float*>(w) + static_cast<std::size_t>(o) * in, x, in, rows, lane, a1);
        else
            dot_q8<R>(static_cast<const unsigned char*>(w) + static_cast<std::size_t>(o) * (in >> 5) * 34, x, in, rows, lane, a1);
    }
}

// Up to four weights sharing x (and format/in) are served by ONE launch: warp g of the grid owns global output row g, mapped to
// (weight j, row o). The per-row arithmetic does not depend on the mapping.
constexpr int kMaxMulti = 4;
constexpr int kWarpsPerBlock = device::decode_geometry::dense_warps;
struct MultiArgs {
    const void* w[kMaxMulti];
    float* y[kMaxMulti];
    std::uint32_t out[kMaxMulti];
    std::uint32_t row_end[kMaxMulti];  // cumulative rows
    int n;
    bool stream_weights;
};


template <WeightFormat F, int R, bool FUSED, int ORO, bool RowGrid = false>
__global__ void __launch_bounds__(kWarpsPerBlock * 32)
    dense_kernel(MultiArgs ma, const void* w1, const float* x, const float* resid, std::uint32_t in, std::uint32_t rows) {
#define STRIX_DENSE_STORE(value) (value)
#include "rows_body.inc"
#undef STRIX_DENSE_STORE
}

// Small-output BF16 row-split kernel with tunable WarpsPerBlock (1, 2, 4, or 8) so routers (e.g. 512 experts on
// 188-SM Blackwell at R=1..8) saturate all SMs instead of collapsing to 16-64 CTAs. Uses the exact same rows_body.inc
// one-row dot_bf16<1, 1> chain, so output bits are 0 ULP identical to dense_rows(..., DenseArith::fp32).
template <int Warps>
__global__ void __launch_bounds__(Warps * 32)
    dense_bf16_row_split_kernel(MultiArgs ma, const float* x, std::uint32_t in, std::uint32_t rows) {
    constexpr auto F = WeightFormat::bf16;
    constexpr int R = 1, ORO = 1;
    constexpr bool FUSED = false, RowGrid = true;
    constexpr int kWarpsPerBlock = Warps;
    constexpr const void* w1 = nullptr;
    constexpr const float* resid = nullptr;
#define STRIX_DENSE_STORE(value) (value)
#include "rows_body.inc"
#undef STRIX_DENSE_STORE
}

std::uint32_t device_sm_count() {
    constexpr int kDevices = 16;
    static std::atomic<std::uint32_t> cache[kDevices];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kDevices) {
        (void)cudaGetLastError();
        return 0U;
    }
    std::uint32_t v = cache[dev].load(std::memory_order_relaxed);
    if (v != 0U) return v;
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
        (void)cudaGetLastError();
        return 0U;
    }
    v = static_cast<std::uint32_t>(sms);
    cache[dev].store(v, std::memory_order_relaxed);
    return v;
}

cudaError_t launch_bf16_row_split(MultiArgs ma, const float* x, std::uint32_t in, std::uint32_t rows,
                                  std::uint32_t sms, cudaStream_t s) {
    ma.stream_weights = serve::resident_tail_overlap_enabled();
    const std::uint32_t total = ma.row_end[kMaxMulti - 1];
    auto go = [&]<int Warps>() {
        const dim3 grid((total + static_cast<std::uint32_t>(Warps) - 1U) / static_cast<std::uint32_t>(Warps), rows);
        const dim3 block(static_cast<std::uint32_t>(Warps) * 32U);
        return launch_pdl(dense_bf16_row_split_kernel<Warps>, grid, block, s, ma, x, in, rows);
    };
    const std::uint32_t target = sms > 0U ? sms : 1U;
    if (((total + 7U) / 8U) * rows >= target) return go.template operator()<8>();
    if (((total + 3U) / 4U) * rows >= target) return go.template operator()<4>();
    if (((total + 1U) / 2U) * rows >= target) return go.template operator()<2>();
    return go.template operator()<1>();
}

// A tile of Tile descriptor rows (CTA stripe blockIdx.y) shares one warp per output and one read of its weight row;
// dot_bf16 keeps every (output, row) on the one-row chain, so each row is bitwise the R = 1 form. Padding rows are
// read (the window workspace holds Width rows); a row not valid in the step block stores nothing.
template <unsigned Width>
__global__ void __launch_bounds__(kWarpsPerBlock * 32)
    dense_step_kernel(MultiArgs ma, const float* x, std::uint32_t in, cuda::core::StepRows<Width> binding) {
    constexpr unsigned Tile = Width < ::strix::core::kDenseStepRowTile ? Width : ::strix::core::kDenseStepRowTile;
    static_assert(Width % Tile == 0U);
    constexpr auto F = WeightFormat::bf16;
    constexpr int R = static_cast<int>(Tile), ORO = 1;
    constexpr bool FUSED = false, RowGrid = true;
    constexpr const void* w1 = nullptr;
    constexpr const float* resid = nullptr;
    std::uint32_t rows = Width;
#define STRIX_DENSE_STORE(value) (value)
#define STRIX_DENSE_ROW_LIVE(r) binding.valid(blockIdx.y * Tile + static_cast<unsigned>(r))
#include "rows_body.inc"
#undef STRIX_DENSE_ROW_LIVE
#undef STRIX_DENSE_STORE
}

template <Bf16Fp32Store Store, int R = 1>
__global__ void __launch_bounds__(kWarpsPerBlock * 32)
    dense_bf16_fp32_store(MultiArgs ma, const float* x, std::uint32_t in, float cap) {
    constexpr auto F = WeightFormat::bf16;
    constexpr int ORO = 1;
    constexpr bool FUSED = false, RowGrid = false;
    constexpr const void* w1 = nullptr;
    constexpr const float* resid = nullptr;
    std::uint32_t rows = R;
    const Bf16Store<Store> store{cap};
#define STRIX_DENSE_STORE(value) store(value)
#include "rows_body.inc"
#undef STRIX_DENSE_STORE
}

// Pitched trait of the store kernel (score rows at a padded logit pitch): up to R <= 8 live rows read the head once,
// every (output, row) on the same one-row dot_bf16 chain as the tile-4 batch below, so the stored bits are equal.
template <int R>
__global__ void __launch_bounds__(kWarpsPerBlock * 32)
    dense_bf16_fp32_softcap_pitched(MultiArgs ma, const float* x, std::uint32_t in, std::uint32_t rows,
                                    std::uint32_t pitch, float cap) {
    constexpr auto F = WeightFormat::bf16;
    constexpr int ORO = 1;
    constexpr bool FUSED = false, RowGrid = false;
    constexpr const void* w1 = nullptr;
    constexpr const float* resid = nullptr;
    const Bf16Store<Bf16Fp32Store::softcap> store{cap};
#define STRIX_DENSE_OUTPUT_PITCH pitch
#define STRIX_DENSE_STORE(value) store(value)
#include "rows_body.inc"
#undef STRIX_DENSE_STORE
#undef STRIX_DENSE_OUTPUT_PITCH
}

// Score stripes reuse each BF16 weight load across four input rows and keep
// the same FP32 dot and softcap as the separate rows. Padding is never written.
constexpr int kSoftcapRowTile = 4;
__global__ void __launch_bounds__(kWarpsPerBlock * 32)
    dense_bf16_fp32_softcap_batch(MultiArgs ma, const float* x, std::uint32_t in, std::uint32_t rows,
                                 std::uint32_t pitch, float cap) {
    constexpr auto F = WeightFormat::bf16;
    constexpr int R = kSoftcapRowTile, ORO = 1;
    constexpr bool FUSED = false, RowGrid = true;
    constexpr const void* w1 = nullptr;
    constexpr const float* resid = nullptr;
    const Bf16Store<Bf16Fp32Store::softcap> store{cap};
#define STRIX_DENSE_OUTPUT_PITCH pitch
#define STRIX_DENSE_STORE(value) store(value)
#include "rows_body.inc"
#undef STRIX_DENSE_STORE
#undef STRIX_DENSE_OUTPUT_PITCH
}

// Raster trait of the same family (decode_geometry::head_raster, STRIX_CUDA_HEAD_RASTER): R rows per CTA, ORO outputs
// per warp, and the linear block id split as (output block = id / tiles, row tile = id % tiles), so the row tiles of
// one output block run back to back and read its weight block through L2 (the tile-4 grid above re-streams the whole
// head for every 4 rows). The identical rows_body.inc and dot_bf16 keep each (output, row) on its one-row chain:
// stored bits equal the tile-4 form. Padding is never written.
template <int R, int ORO>
__global__ void __launch_bounds__(kWarpsPerBlock * 32)
    dense_bf16_fp32_softcap_raster(MultiArgs ma, const float* x, std::uint32_t in, std::uint32_t rows,
                                   std::uint32_t pitch, float cap, std::uint32_t tiles) {
    constexpr auto F = WeightFormat::bf16;
    constexpr bool FUSED = false, RowGrid = true;
    constexpr const void* w1 = nullptr;
    constexpr const float* resid = nullptr;
    const Bf16Store<Bf16Fp32Store::softcap> store{cap};
    const std::uint32_t raster_group = blockIdx.x / tiles, raster_tile = blockIdx.x % tiles;  // = raster_block()
#define STRIX_DENSE_BLOCK_GROUP raster_group
#define STRIX_DENSE_BLOCK_TILE raster_tile
#define STRIX_DENSE_OUTPUT_PITCH pitch
#define STRIX_DENSE_STORE(value) store(value)
#include "rows_body.inc"
#undef STRIX_DENSE_STORE
#undef STRIX_DENSE_OUTPUT_PITCH
#undef STRIX_DENSE_BLOCK_TILE
#undef STRIX_DENSE_BLOCK_GROUP
}
static_assert(device::decode_geometry::head_raster_rows == 16U, "raster instances below are R = 16");

// Mapped-rows trait of the same R=1 family (screened greedy head, pass 2): the identical rows_body.inc, so every output
// runs the incumbent instruction sequence (bf16 chunk loads, the documented mac order, warp_sum_xor, Bf16Store); only the
// group -> row map differs. Group g computes row ids[g] (all rows 0..rows-1 when *count > capacity) of the head and stores
// y[g]. Warps loop over the groups, so any grid gives the same y. ids / count are the predecessor's output: wait first.
// Lanes: blockIdx.y = lane l reads x + l * lanes.x, ids + l * lanes.ids, count_ptr + l * lanes.count and stores
// ystore + l * lanes.y (one lane: gridDim.y = 1, the R=1 form). Each lane is an R=1 row of the incumbent.
template <Bf16Fp32Store Store>
__global__ void __launch_bounds__(kWarpsPerBlock * 32)
    dense_bf16_fp32_r1_mapped(const std::uint16_t* weights, const float* x, float* ystore, const std::uint32_t* ids,
                              const std::uint32_t* count_ptr, std::uint32_t capacity, std::uint32_t head_rows,
                              std::uint32_t in, float cap, MappedLaneStrides lanes, bool overlap) {
    constexpr auto F = WeightFormat::bf16;
    constexpr int R = 1, ORO = 1;
    constexpr bool FUSED = false, RowGrid = false;
    constexpr const void* w1 = nullptr;
    constexpr const float* resid = nullptr;
    std::uint32_t rows = 1;
    x += static_cast<std::size_t>(blockIdx.y) * lanes.x;
    ystore += static_cast<std::size_t>(blockIdx.y) * lanes.y;
    ids += static_cast<std::size_t>(blockIdx.y) * lanes.ids;
    count_ptr += static_cast<std::size_t>(blockIdx.y) * lanes.count;
    resident_tail::enter_if(overlap);
    const std::uint32_t count = *count_ptr;
    const bool all = count > capacity;
    const std::uint32_t limit = all ? head_rows : count;
    MultiArgs ma{};
    ma.n = 1;
    ma.w[0] = weights;
    ma.stream_weights = overlap;
    ma.y[0] = ystore;
    ma.out[0] = limit;
    for (auto& end : ma.row_end) end = limit;
    const Bf16Store<Store> store{cap};
    const std::uint32_t stride = gridDim.x * kWarpsPerBlock;
    for (std::uint32_t group = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);; group += stride) {
#define STRIX_DENSE_MAPPED
#define STRIX_DENSE_MAPPED_GROUP group
#define STRIX_DENSE_MAPPED_DONE break
#define STRIX_DENSE_MAPPED_ROW(g) (all ? (g) : ids[(g)])
#define STRIX_DENSE_STORE(value) store(value)
#include "rows_body.inc"
#undef STRIX_DENSE_STORE
#undef STRIX_DENSE_MAPPED_ROW
#undef STRIX_DENSE_MAPPED_DONE
#undef STRIX_DENSE_MAPPED_GROUP
#undef STRIX_DENSE_MAPPED
    }
}

template <WeightFormat F, int R, bool FUSED, int ORO, bool RowGrid = false>
cudaError_t launch(MultiArgs ma, const void* w1, const float* x, const float* resid, std::uint32_t in, std::uint32_t rows,
                   cudaStream_t s) {
    ma.stream_weights = F == WeightFormat::bf16 && serve::resident_tail_overlap_enabled();
    const std::uint32_t total = ma.row_end[kMaxMulti - 1];
    const device::LaunchGeometry geometry = device::decode_geometry::dense_fma(total, RowGrid ? (rows - 1) / R + 1 : 1U);
    const auto grid = geometry.grid<dim3>(), block = geometry.block<dim3>();
    if constexpr (RowGrid) {
        return launch_pdl(dense_kernel<F, R, FUSED, ORO, true>, grid, block, s,
                          ma, w1, x, resid, in, rows);
    } else {
        return launch_pdl(dense_kernel<F, R, FUSED, ORO>, grid, block, s, ma, w1, x, resid, in, rows);
    }
}

// Output rows per warp by row count (bf16 only): more rows share each x load as the row count grows.
template <WeightFormat F, int R, bool FUSED>
cudaError_t launch_oro(const MultiArgs& ma, std::uint32_t oro, const void* w1, const float* x, const float* resid, std::uint32_t in,
                       std::uint32_t rows, cudaStream_t s) {
    if constexpr (F == WeightFormat::bf16) {
        if constexpr (R >= 4 && R <= 8) {
            if (oro == 4) return launch<F, R, FUSED, 4>(ma, w1, x, resid, in, rows, s);
        }
        if constexpr (R >= 16 && !(FUSED && R > 16)) {
            if (oro == 2) return launch<F, R, FUSED, 2>(ma, w1, x, resid, in, rows, s);
        }
    }
    return launch<F, R, FUSED, 1>(ma, w1, x, resid, in, rows, s);
}

template <WeightFormat F, bool FUSED>
cudaError_t by_rows(const MultiArgs& ma, std::uint32_t oro, const void* w1, const float* x, const float* resid, std::uint32_t in,
                    std::uint32_t rows, cudaStream_t s) {
    if (rows <= 1) return launch_oro<F, 1, FUSED>(ma, oro, w1, x, resid, in, rows, s);
    if (rows <= 2) return launch_oro<F, 2, FUSED>(ma, oro, w1, x, resid, in, rows, s);
    if (rows <= 4) return launch_oro<F, 4, FUSED>(ma, oro, w1, x, resid, in, rows, s);
    if (rows <= 8) return launch_oro<F, 8, FUSED>(ma, oro, w1, x, resid, in, rows, s);
    if (rows <= 16) return launch_oro<F, 16, FUSED>(ma, oro, w1, x, resid, in, rows, s);
    return launch_oro<F, 32, FUSED>(ma, oro, w1, x, resid, in, rows, s);
}

bool valid(const DenseWeight& w, std::uint32_t rows) {
    if (w.data == nullptr || rows == 0 || rows > kMaxShortRows || w.out == 0) return false;
    return w.format == WeightFormat::q8_0 ? (w.in % 32 == 0) : (w.in % 8 == 0);
}

// ma.row_end is given in ROWS here; it is converted to groups of `oro` rows when every weight has out % oro == 0.
template <bool FUSED>
cudaError_t dispatch(MultiArgs ma, const DenseWeight& a, const void* w1, const float* x, const float* resid,
                     std::uint32_t rows, cudaStream_t s) {
    // Few outputs: one row per CTA row (decode_geometry::dense_fma_rows_split). dot_bf16 keeps every (output, row) on
    // its one-row chain, so the R = 1, ORO = 1 form stores the same bits as the R / ORO bucket it replaces.
    static const bool rows_split = envcfg::flag("STRIX_DENSE_FMA_ROWS_SPLIT", false, EnvFlagMatch::exact);
    if constexpr (!FUSED) {
        if (rows_split && a.format == WeightFormat::bf16 && resid == nullptr &&
            device::decode_geometry::dense_fma_rows_split(ma.row_end[kMaxMulti - 1], rows))
            return launch<WeightFormat::bf16, 1, false, 1, true>(ma, nullptr, x, nullptr, a.in, rows, s);
    }
    std::uint32_t oro = 1;
    if (a.format == WeightFormat::bf16 && rows >= 4) {
        const bool small = rows <= 8;  // row bucket 4 / 8 -> 4 outputs per warp; bucket 16 / 32 -> 2 (32 only unfused)
        oro = small ? 4 : ((FUSED && rows > 16) ? 1 : 2);
        for (int j = 0; j < ma.n; ++j) {
            if (ma.out[j] % oro != 0) oro = 1;
        }
        // Guard against ORO > 1 collapsing a small-output grid (e.g. 512-row router -> 16 CTAs) below GPU SM count.
        if (oro > 1) {
            const std::uint32_t sms = device_sm_count();
            const std::uint32_t oro_ctas = (ma.row_end[kMaxMulti - 1] / oro + kWarpsPerBlock - 1U) / kWarpsPerBlock;
            if (sms > 0U && oro_ctas < sms) oro = 1;
        }
        if (oro > 1) {
            for (int j = 0; j < kMaxMulti; ++j) ma.row_end[j] /= oro;
        }
    }
    switch (a.format) {
        case WeightFormat::bf16: return by_rows<WeightFormat::bf16, FUSED>(ma, oro, w1, x, resid, a.in, rows, s);
        case WeightFormat::q8_0: return by_rows<WeightFormat::q8_0, FUSED>(ma, 1, w1, x, resid, a.in, rows, s);
        case WeightFormat::f32: return by_rows<WeightFormat::f32, FUSED>(ma, 1, w1, x, resid, a.in, rows, s);
        case WeightFormat::nvfp4: break;  // handled by nvfp4_dense_rows before dispatch
        default: break;
    }
    return cudaErrorInvalidValue;
}

__global__ void embedding_kernel(const unsigned char* table, WeightFormat fmt, std::uint32_t in, const std::uint32_t* ids,
                                 float* out) {
    pdl_trigger();
    pdl_wait();
    const std::size_t id = ids[blockIdx.x];
    float* o = out + static_cast<std::size_t>(blockIdx.x) * in;
    for (std::uint32_t i = threadIdx.x; i < in; i += blockDim.x) {
        float v;
        if (fmt == WeightFormat::bf16) {
            v = __uint_as_float(static_cast<std::uint32_t>(reinterpret_cast<const std::uint16_t*>(table)[id * in + i]) << 16);
        } else if (fmt == WeightFormat::f32) {
            v = reinterpret_cast<const float*>(table)[id * in + i];
        } else {
            const unsigned char* blk = table + (id * (in >> 5) + (i >> 5)) * 34;
            const std::uint16_t hb = static_cast<std::uint16_t>(blk[0] | (blk[1] << 8));
            v = __fmul_rn(__half2float(__ushort_as_half(hb)), static_cast<float>(static_cast<std::int8_t>(blk[2 + (i & 31)])));
        }
        o[i] = v;
    }
}

}  // namespace

void set_programmatic_launch(bool on) { pdl_enabled() = on; }

namespace {
DenseArith g_arith = DenseArith::mma3;
}
void set_dense_arith(DenseArith a) { g_arith = a; }
DenseArith dense_arith() { return g_arith; }

cudaError_t dense_rows(const DenseWeight& w, const float* x, float* y, std::uint32_t rows, const float* residual,
                       cudaStream_t stream, DenseArith arithmetic) {
    if (w.format == WeightFormat::nvfp4) return nvfp4_dense_rows(w, x, y, rows, residual, stream);
    return dense_rows_multi(&w, &y, 1, x, rows, residual, stream, arithmetic);
}

cudaError_t dense_bf16_fp32_r1_epilogue(const std::uint16_t* weights, const float* input, float* output,
                                       unsigned in, unsigned out, Bf16Fp32Store store, float cap,
                                       cudaStream_t stream) {
    if (!weights || !input || !output || out == 0 || in == 0 || in % 8U != 0)
        return cudaErrorInvalidValue;
    MultiArgs args{};
    args.stream_weights = serve::resident_tail_overlap_enabled();
    args.n = 1;
    args.w[0] = weights;
    args.y[0] = output;
    args.out[0] = out;
    for (auto& end : args.row_end) end = out;
    const device::LaunchGeometry geometry = device::decode_geometry::dense_fma(out);
    const auto grid = geometry.grid<dim3>(), block = geometry.block<dim3>();
    switch (store) {
    case Bf16Fp32Store::round:
        return launch_pdl(dense_bf16_fp32_store<Bf16Fp32Store::round>, grid, block, stream, args, input, in, 0.0F);
    case Bf16Fp32Store::softcap:
        if (!(cap > 0.0F) || !std::isfinite(cap)) return cudaErrorInvalidValue;
        return launch_pdl(dense_bf16_fp32_store<Bf16Fp32Store::softcap>, grid, block, stream, args, input, in, cap);
    case Bf16Fp32Store::identity:
        return launch_pdl(dense_bf16_fp32_store<Bf16Fp32Store::identity>, grid, block, stream, args, input, in, 0.0F);
    }
    return cudaErrorInvalidValue;
}

// One entry for the batched softcap head (folded from two reviews). Every output keeps the R=1 instruction sequence of
// rows_body.inc, so the two forms below store identical values; they differ only in how many input rows share a
// weight load. Dense pitch (pitch == out) and 2, 4 or 8 rows: the Rows-template form (one weight load per 2/4/8
// rows). Any other count or a padded pitch: the RowGrid tile-4 form, which never writes the padding.
cudaError_t dense_bf16_fp32_softcap_rows(const std::uint16_t* weights, const float* input, float* output,
                                       unsigned in, unsigned out, unsigned rows, unsigned pitch, float cap,
                                       cudaStream_t stream) {
    serve::report_head_raster_once(device::decode_geometry::head_raster_rows, device::decode_geometry::head_raster_min_rows);
    return dense_bf16_fp32_softcap_rows(weights, input, output, in, out, rows, pitch, cap, stream,
                                        serve::head_raster_enabled());
}

cudaError_t dense_bf16_fp32_softcap_rows(const std::uint16_t* weights, const float* input, float* output,
                                       unsigned in, unsigned out, unsigned rows, unsigned pitch, float cap,
                                       cudaStream_t stream, bool raster) {
    constexpr unsigned tile = kSoftcapRowTile;
    if (!weights || !input || !output || in == 0U || in % 8U != 0U || out == 0U || pitch < out ||
        rows == 0U || rows > 65535U * tile || !(cap > 0.0F) || !std::isfinite(cap))
        return cudaErrorInvalidValue;
    MultiArgs args{};
    args.stream_weights = serve::resident_tail_overlap_enabled();
    args.n = 1;
    args.w[0] = weights;
    args.y[0] = output;
    args.out[0] = out;
    for (auto& end : args.row_end) end = out;
    if (pitch == out && (rows == 2U || rows == 4U || rows == 8U)) {
        const auto geometry = device::decode_geometry::dense_fma(out);
        const auto grid = geometry.grid<dim3>(), block = geometry.block<dim3>();
        const auto enqueue = [&]<int Rows>() {
            return launch_pdl(dense_bf16_fp32_store<Bf16Fp32Store::softcap, Rows>, grid, block, stream, args, input, in,
                              cap);
        };
        if (rows == 2U) return enqueue.template operator()<2>();
        if (rows == 4U) return enqueue.template operator()<4>();
        return enqueue.template operator()<8>();
    }
    if (reinterpret_cast<std::uintptr_t>(weights) % 16U != 0U || reinterpret_cast<std::uintptr_t>(input) % 16U != 0U)
        return cudaErrorInvalidValue;
    if (pitch != out && rows >= 2U && rows <= 8U && serve::head_pitched_rows_enabled()) {
        // One head read for 2..8 pitched rows (verify windows up to depth 7): bits of the tile-4 batch below.
        const auto geometry = device::decode_geometry::dense_fma(out);
        const auto grid = geometry.grid<dim3>(), block = geometry.block<dim3>();
        if (rows == 2U)
            return launch_pdl(dense_bf16_fp32_softcap_pitched<2>, grid, block, stream, args, input, in, rows, pitch, cap);
        if (rows <= 4U)
            return launch_pdl(dense_bf16_fp32_softcap_pitched<4>, grid, block, stream, args, input, in, rows, pitch, cap);
        return launch_pdl(dense_bf16_fp32_softcap_pitched<8>, grid, block, stream, args, input, in, rows, pitch, cap);
    }
    if (const auto plan = device::decode_geometry::head_raster(out, rows); raster && plan.active()) {
        // Row tiles of one output block reuse its weight block from L2: keep the default cache policy (a hint only).
        args.stream_weights = false;
        for (auto& end : args.row_end) end = plan.warp_groups(out);
        const auto launch = device::decode_geometry::dense_fma_raster(plan);
        if (plan.outputs_per_warp == 2U)
            return launch_pdl(dense_bf16_fp32_softcap_raster<16, 2>, launch.grid<dim3>(), launch.block<dim3>(), stream,
                              args, input, in, rows, pitch, cap, plan.tiles);
        return launch_pdl(dense_bf16_fp32_softcap_raster<16, 1>, launch.grid<dim3>(), launch.block<dim3>(), stream,
                          args, input, in, rows, pitch, cap, plan.tiles);
    }
    const auto geometry = device::decode_geometry::dense_fma(out, 1U + (rows - 1U) / tile);
    return launch_pdl(dense_bf16_fp32_softcap_batch, geometry.grid<dim3>(), geometry.block<dim3>(), stream,
                      args, input, in, rows, pitch, cap);
}

cudaError_t dense_bf16_fp32_r1_mapped_epilogue(const std::uint16_t* weights, const float* input, float* output,
                                               const std::uint32_t* ids, const std::uint32_t* count,
                                               unsigned capacity, unsigned rows, unsigned in, Bf16Fp32Store store,
                                               float cap, unsigned blocks, cudaStream_t stream, unsigned lane_count,
                                               MappedLaneStrides lanes) {
    if (!weights || !input || !output || !ids || !count || capacity == 0 || rows == 0 || in == 0 || in % 8U != 0 ||
        blocks == 0 || lane_count == 0 || lane_count > 65535U ||
        (lane_count > 1U && (lanes.x < in || lanes.x % 4U != 0U || lanes.y == 0 || lanes.ids < capacity ||
                             lanes.count == 0)))
        return cudaErrorInvalidValue;
    const device::LaunchGeometry geometry = device::decode_geometry::mapped_dense(blocks, lane_count);
    const auto grid = geometry.grid<dim3>(), block = geometry.block<dim3>();
    switch (store) {
    case Bf16Fp32Store::round:
        return resident_tail::launch_step(dense_bf16_fp32_r1_mapped<Bf16Fp32Store::round>,
            grid, block, 0, stream, weights, input, output, ids, count,
            capacity, rows, in, 0.0F, lanes);
    case Bf16Fp32Store::softcap:
        if (!(cap > 0.0F) || !std::isfinite(cap)) return cudaErrorInvalidValue;
        return resident_tail::launch_step(dense_bf16_fp32_r1_mapped<Bf16Fp32Store::softcap>,
            grid, block, 0, stream, weights, input, output, ids, count,
            capacity, rows, in, cap, lanes);
    case Bf16Fp32Store::identity:
        return resident_tail::launch_step(dense_bf16_fp32_r1_mapped<Bf16Fp32Store::identity>,
            grid, block, 0, stream, weights, input, output, ids, count,
            capacity, rows, in, 0.0F, lanes);
    }
    return cudaErrorInvalidValue;
}

cudaError_t dense_rows_multi(const DenseWeight* ws, float* const* ys, int n, const float* x, std::uint32_t rows,
                             const float* residual, cudaStream_t stream, DenseArith arithmetic) {
    if (n < 1 || n > kMaxMulti || (residual != nullptr && n != 1)) return cudaErrorInvalidValue;
    if (ws[0].format == WeightFormat::nvfp4) {  // W4A16 GEMV: one launch for jobs sharing x, bitwise equal to separate calls
        Nvfp4Job jobs[kMaxMulti];
        for (int j = 0; j < n; ++j) {
            if (ws[j].format != WeightFormat::nvfp4 || ws[j].in != ws[0].in) return cudaErrorInvalidValue;
            jobs[j] = Nvfp4Job{ws[j], ys[j], residual};
        }
        return nvfp4_dense_rows_multi(jobs, static_cast<std::uint32_t>(n), x, rows, stream);
    }
    if (rows > kMaxShortRows) {
        if (rows > kMaxRows || !x || !ys || std::any_of(ys, ys + n, [](const float* y) { return !y; }))
            return cudaErrorInvalidValue;
        // The public row limit is wider than a short-row kernel. Keep each span on the existing arithmetic.
        return core::for_each_dense_chunk<kMaxShortRows>(rows, cudaSuccess,
            [&](std::uint32_t first, std::uint32_t count) {
                float* outputs[kMaxMulti];
                for (int j = 0; j < n; ++j) outputs[j] = ys[j] + std::size_t{first} * ws[j].out;
                const auto* add = residual ? residual + std::size_t{first} * ws[0].out : nullptr;
                return dense_rows_multi(ws, outputs, n, x + std::size_t{first} * ws[0].in, count, add, stream, arithmetic);
            });
    }
    MultiArgs ma{};
    ma.n = n;
    std::uint32_t total = 0;
    for (int j = 0; j < n; ++j) {
        if (!valid(ws[j], rows) || ws[j].format != ws[0].format || ws[j].in != ws[0].in) return cudaErrorInvalidValue;
        ma.w[j] = ws[j].data;
        ma.y[j] = ys[j];
        ma.out[j] = ws[j].out;
        total += ws[j].out;
        ma.row_end[j] = total;
    }
    for (int j = n; j < kMaxMulti; ++j) ma.row_end[j] = total;
    if (arithmetic != DenseArith::fp32) {
        MmaCall mc{};
        mc.n = n; mc.format = ws[0].format; mc.in = ws[0].in; mc.rows = rows; mc.x = x; mc.residual = residual;
        mc.terms = arithmetic == DenseArith::mma3 ? 3 : arithmetic == DenseArith::mma2 ? 2 : 1;
        for (int j = 0; j < n; ++j) { mc.w[j] = ws[j].data; mc.y[j] = ys[j]; mc.out[j] = ws[j].out; }
        if (dense_mma_supported(mc)) return dense_mma_launch(mc, stream);
        // A sibling's fallback must not change another matrix's arithmetic.
        if (n > 1) {
            DenseWeight grouped[2][kMaxMulti];
            float* outputs[2][kMaxMulti];
            int counts[2]{};
            for (int j = 0; j < n; ++j) {
                MmaCall one = mc;
                one.n = 1; one.out[0] = ws[j].out;
                const int route = dense_mma_supported(one) ? 1 : 0;
                outputs[route][counts[route]] = ys[j];
                grouped[route][counts[route]++] = ws[j];
            }
            if (counts[1]) {
                for (int route = 0; route < 2; ++route) {
                    if (!counts[route]) continue;
                    const auto error = dense_rows_multi(grouped[route], outputs[route], counts[route], x, rows,
                                                        nullptr, stream, arithmetic);
                    if (error != cudaSuccess) return error;
                }
                return cudaSuccess;
            }
        }
    }
    return dispatch<false>(ma, ws[0], nullptr, x, residual, rows, stream);
}

cudaError_t dense_bf16_fp32_step(const float* input, unsigned in,
    std::span<const core::Bf16RowProjection> projections, const exec::StepBlock* descriptor,
    unsigned width, dim3 grid, cudaStream_t stream) {
    MultiArgs args{};
    args.stream_weights = serve::resident_tail_overlap_enabled();
    unsigned total = 0;
    for (std::size_t i = 0; i < projections.size(); ++i) {
        const auto& p = projections[i];
        args.w[i] = p.weights;
        args.y[i] = p.output;
        args.out[i] = p.outputs;
        total += p.outputs;
        args.row_end[i] = total;
    }
    for (std::size_t i = projections.size(); i < kMaxMulti; ++i) args.row_end[i] = total;
    return cuda::core::dispatch_step_rows(width, [&]<unsigned Width> {
        if (grid.y != Width / ::strix::core::dense_step_row_tile(Width)) return cudaErrorInvalidValue;
        return resident_tail::launch(dense_step_kernel<Width>, grid, dim3(kWarpsPerBlock * 32), stream,
                                     args, input, in, cuda::core::StepRows<Width>{descriptor});
    });
}

cudaError_t dense_gate_up_silu_rows(const DenseWeight& gate, const DenseWeight& up, const float* x, float* y,
                                    std::uint32_t rows, cudaStream_t stream, DenseArith arithmetic) {
    if (gate.format == WeightFormat::nvfp4) return nvfp4_gate_up_silu_rows(gate, up, x, y, rows, stream);
    if (rows > kMaxShortRows) {
        if (rows > kMaxRows || !x || !y) return cudaErrorInvalidValue;
        return core::for_each_dense_chunk<kMaxShortRows>(rows, cudaSuccess,
            [&](std::uint32_t first, std::uint32_t count) {
                return dense_gate_up_silu_rows(gate, up, x + std::size_t{first} * gate.in,
                    y + std::size_t{first} * gate.out, count, stream, arithmetic);
            });
    }
    if (!valid(gate, rows) || !valid(up, rows) || gate.format != up.format || gate.in != up.in || gate.out != up.out)
        return cudaErrorInvalidValue;
    MultiArgs ma{};
    ma.n = 1;
    ma.w[0] = gate.data;
    ma.y[0] = y;
    ma.out[0] = gate.out;
    for (int j = 0; j < kMaxMulti; ++j) ma.row_end[j] = gate.out;
    if (arithmetic != DenseArith::fp32) {
        MmaCall mc{};
        mc.n = 1; mc.format = gate.format; mc.in = gate.in; mc.rows = rows; mc.x = x; mc.w1 = up.data;
        mc.terms = arithmetic == DenseArith::mma3 ? 3 : arithmetic == DenseArith::mma2 ? 2 : 1;
        mc.w[0] = gate.data; mc.y[0] = y; mc.out[0] = gate.out;
        if (dense_mma_supported(mc)) return dense_mma_launch(mc, stream);
    }
    return dispatch<true>(ma, gate, up.data, x, nullptr, rows, stream);
}

cudaError_t embedding_rows(const DenseWeight& table, const std::uint32_t* ids, float* out, std::uint32_t rows,
                           cudaStream_t stream) {
    if (table.data == nullptr || rows == 0) return cudaErrorInvalidValue;
    const device::LaunchGeometry geometry = device::decode_geometry::embedding(rows);
    return launch_pdl(embedding_kernel, geometry.grid<dim3>(), geometry.block<dim3>(), stream, static_cast<const unsigned char*>(table.data), table.format, table.in, ids, out);
}

cudaError_t argmax_rows(const float* logits, std::uint32_t vocab, std::uint32_t rows, std::uint32_t* out, void* workspace,
                        cudaStream_t stream) {
    if (workspace == nullptr || rows == 0 || rows > kMaxRows) return cudaErrorInvalidValue;
    if (rows > kMaxShortRows) {
        if (!logits || !out) return cudaErrorInvalidValue;
        return core::for_each_dense_chunk<kMaxShortRows>(rows, cudaSuccess,
            [&](std::uint32_t first, std::uint32_t count) {
                return argmax_rows(logits + std::size_t{first} * vocab, vocab, count, out + first, workspace, stream);
            });
    }
    namespace hp = strix::cuda::core::head_argmax;  // the shared head pick (strix/head_argmax.hpp)
    hp::View v;
    v.logits = logits;
    v.count = vocab;
    v.rows = rows;
    v.partial = static_cast<strix::head_argmax::Pick*>(workspace);
    return hp::pick_rows<hp::Launch::pdl>(v, hp::EmitIndex{out}, stream);  // main's launch form for this core (PDL)
}

cudaError_t argmax2_rows(const float* logits, std::uint32_t vocab, std::uint32_t rows, std::uint32_t* out, std::uint32_t* out2,
                         void* workspace, cudaStream_t stream, float* gap) {
    if (workspace == nullptr || out2 == nullptr || rows == 0 || rows > kMaxShortRows) return cudaErrorInvalidValue;
    namespace hp = strix::cuda::core::head_argmax;  // runner-up trait of the same shared head pick
    hp::View v;
    v.logits = logits;
    v.count = vocab;
    v.rows = rows;
    return hp::pick2_rows<hp::Launch::pdl>(v, static_cast<strix::head_argmax::Pick2*>(workspace), hp::EmitIndex2{out, out2, gap},
                                           stream);
}

cudaError_t dense_fp32_rows_grid(const DenseWeight& w, const float* x, float* y, std::uint32_t rows,
                                cudaStream_t stream) {
    if (w.format != WeightFormat::bf16 && w.format != WeightFormat::f32) return cudaErrorInvalidValue;
    // Few BF16 outputs (128- or 512-expert routers, rows > 1): split rows across grid.y and tune warps/CTA so
    // small-output routers saturate high-SM GPUs (e.g. 512-row router on 188-SM Blackwell gets 192-512 CTAs across
    // R=2..8 instead of 16 CTAs with ORO=4). R=1 stays on the 8-warp/CTA path (faster than splitting to 2 warps/CTA).
    // dot_bf16 keeps each (output, row) on its exact one-row chain (0 ULP).
    // STRIX_CUDA_ROUTER_ROWS_SPLIT=0 keeps the short-row bucket (serve::router_rows_split_enabled, leave-one-out).
    if (w.format == WeightFormat::bf16 && rows > 1U && rows <= kMaxShortRows && serve::router_rows_split_enabled()) {
        const std::uint32_t sms = device_sm_count();
        const std::uint32_t base_ctas = (w.out + kWarpsPerBlock - 1U) / kWarpsPerBlock;
        const bool l2_small_router =
            sms > 0U && base_ctas < sms &&
            static_cast<std::size_t>(w.out) * static_cast<std::size_t>(w.in) * sizeof(std::uint16_t) <=
                16ULL * 1024ULL * 1024ULL;
        if (device::decode_geometry::dense_fma_rows_split(w.out, rows) || l2_small_router) {
            if (!valid(w, rows) || !x || !y) return cudaErrorInvalidValue;
            MultiArgs ma{};
            ma.n = 1;
            ma.w[0] = w.data;
            ma.y[0] = y;
            ma.out[0] = w.out;
            for (auto& end : ma.row_end) end = w.out;
            return launch_bf16_row_split(ma, x, w.in, rows, sms, stream);
        }
    }
    if (rows <= kMaxShortRows) return dense_rows(w, x, y, rows, nullptr, stream, DenseArith::fp32);
    if (rows > kFp32GridMaxRows || !valid(w, 1) || w.in == 0 || !x || !y) return cudaErrorInvalidValue;
    MultiArgs ma{};
    ma.n = 1;
    ma.w[0] = w.data;
    ma.y[0] = y;
    ma.out[0] = w.out;
    const auto enqueue = [&]<WeightFormat F, int Oro>() {
        for (auto& end : ma.row_end) end = w.out / Oro;
        return launch<F, kFp32GridRows, false, Oro, true>(ma, nullptr, x, nullptr, w.in, rows, stream);
    };
    if (w.format == WeightFormat::f32) return enqueue.template operator()<WeightFormat::f32, 1>();
    // Two outputs reuse activation reads without the stack traffic of the four-output grid tile.
    if (w.out % 2U == 0) return enqueue.template operator()<WeightFormat::bf16, 2>();
    return enqueue.template operator()<WeightFormat::bf16, 1>();
}

cudaError_t dense_f32_input_major_rows(const float* x, const float* w, float* y,
    std::size_t rows, unsigned in, unsigned out, unsigned out_stride, cudaStream_t stream) {
    const auto grid = plan_f32_input_major_rows(rows, in, out, out_stride);
    if (!grid.valid()) return cudaErrorInvalidValue;
    if (grid.row_tiles == 0) return cudaSuccess;
    if (!x || !w || !y) return cudaErrorInvalidValue;
    using Tile = F32InputMajorRows;
    dense_detail::f32_input_major_rows<Tile><<<dim3(grid.row_tiles, grid.output_tiles), Tile::outputs, 0, stream>>>(
        x, w, y, rows, in, out, out_stride);
    return cudaGetLastError();
}

}  // namespace strix::cuda_core
