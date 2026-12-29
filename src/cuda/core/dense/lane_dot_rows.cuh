#pragma once

#include "../ptx.cuh"
#include "../common.cuh"
#include "strix/weight/formats/scalar_float.hpp"

#include <cuda_fp16.h>
#include <atomic>
#include <cstddef>
#include <iterator>
#include <cstdint>

namespace strix::cuda::core::dense {

inline constexpr std::uint32_t lane_dot_stage = 128;

namespace {

// ---- lane-dot GEMM -------------------------------------------------------------------------------------------------
constexpr unsigned full_mask = 0xffffffffU;

template <class Job>
struct Launch {
    Job jobs[4];
    std::uint32_t tile_end[4];  // cumulative output tiles per job
    std::uint32_t job_count, rows;
};

using ::strix::cuda::core::ptx::cp_async16;
using ::strix::cuda::core::ptx::cp_async_commit;
using ::strix::cuda::core::ptx::cp_async_wait;

// Exact conversions of the weight to FP32 (F16 -> F32 is exact; arithmetic NaN results are canonical either way).
__device__ __forceinline__ float wvalue(std::uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ float wvalue(float f) { return f; }

// One step of the reduce-scatter butterfly over the LEN values a[0, LEN): lane l keeps the half selected by bit D of l
// and adds the partner's (l ^ D) copy of it into a[0, LEN / 2); then the steps D / 2 .. 1.
template <int N, int LEN, int D>
__device__ __forceinline__ void reduce_scatter(float (&a)[N], int lane) {
    if constexpr (D > 0) {
        constexpr int half = LEN / 2;
        const bool upper = (lane & D) != 0;
#pragma unroll
        for (int i = 0; i < half; ++i) {
            const float keep = upper ? a[i + half] : a[i];
            const float send = upper ? a[i] : a[i + half];
            a[i] = keep + __shfl_xor_sync(full_mask, send, D);
        }
        reduce_scatter<N, half, D / 2>(a, lane);
    }
}

template <class WT, int TM, int TN, int WM, int WN, int STAGES>
struct Shape {
    static constexpr int BM = TM * WM, BN = TN * WN, threads = WM * WN * 32, N = TM * TN;
    static constexpr std::size_t w_stage = std::size_t{BM} * lane_dot_stage * sizeof(WT), x_stage = std::size_t{BN} * lane_dot_stage * 4U;
    static constexpr std::size_t smem = STAGES * (w_stage + x_stage);
    static_assert(N >= 32 && (N & (N - 1)) == 0, "tile values: a power of two >= 32 (reduce-scatter)");
};

template <class WT, int TM, int TN, int WM, int WN, int STAGES, class Epilogue, class Job, bool Pdl>
__global__ void __launch_bounds__(WM * WN * 32) lane_dot_kernel(const Launch<Job> L) {
    using S = Shape<WT, TM, TN, WM, WN, STAGES>;
    constexpr int BM = S::BM, BN = S::BN, NT = S::threads, N = S::N;
    extern __shared__ __align__(16) unsigned char smem[];
    WT* ws = reinterpret_cast<WT*>(smem);                              // [STAGES][BM][lane_dot_stage]
    float* xs = reinterpret_cast<float*>(smem + STAGES * S::w_stage);  // [STAGES][BN][lane_dot_stage]

    std::uint32_t tile = blockIdx.y, j = 0;
    while (tile >= L.tile_end[j]) ++j;
    const Job& job = L.jobs[j];
    const std::uint32_t o0 = (tile - (j == 0 ? 0U : L.tile_end[j - 1])) * BM, r0 = blockIdx.x * BN;
    const std::uint32_t width = job.width, count = job.count, rows = L.rows;
    const std::uint32_t x_stride = job.x_stride ? job.x_stride : width;
    const WT* wbase = static_cast<const WT*>(job.weight);
    // Weight storage is immutable for the complete chain. The token rows
    // and destination belong to the preceding decode and following inject.
    if constexpr (Pdl) {
        const unsigned o = o0 + threadIdx.x / 2U;
        if (o < count && threadIdx.x < 2U * BM)
            ::strix::cuda_core::prefetch_l2(wbase + std::size_t{o} * width + (threadIdx.x % 2U) * (128U / sizeof(WT)));
        ::strix::cuda_core::pdl_wait();
        ::strix::cuda_core::pdl_trigger();
    }


    const auto load = [&](int stage, std::uint32_t k0) {
        constexpr int WCH = lane_dot_stage * sizeof(WT) / 16;  // 16-byte chunks per weight row
        for (int i = threadIdx.x; i < BM * WCH; i += NT) {
            const int row = i / WCH, ch = i % WCH;
            const std::uint32_t o = min(o0 + row, count - 1U);  // rows past the end: read and discarded
            cp_async16(reinterpret_cast<unsigned char*>(ws + (static_cast<std::size_t>(stage) * BM + row) * lane_dot_stage) + ch * 16,
                       reinterpret_cast<const unsigned char*>(wbase + std::size_t{o} * width + k0) + ch * 16);
        }
        constexpr int XCH = lane_dot_stage * 4 / 16;
        for (int i = threadIdx.x; i < BN * XCH; i += NT) {
            const int row = i / XCH, ch = i % XCH;
            const std::uint32_t r = min(r0 + row, rows - 1U);
            cp_async16(xs + (static_cast<std::size_t>(stage) * BN + row) * lane_dot_stage + ch * 4, job.x + std::size_t{r} * x_stride + k0 + ch * 4);
        }
    };

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wm = warp % WM, wn = warp / WM;
    float acc[N];
#pragma unroll
    for (int i = 0; i < N; ++i) acc[i] = 0.0F;

    const std::uint32_t nk = width / lane_dot_stage;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (static_cast<std::uint32_t>(s) < nk) load(s, s * lane_dot_stage);
        cp_async_commit();
    }
    for (std::uint32_t kt = 0; kt < nk; ++kt) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        const int stage = static_cast<int>(kt % STAGES);
        const WT* wt = ws + (static_cast<std::size_t>(stage) * BM + wm * TM) * lane_dot_stage + lane;
        const float* xt = xs + (static_cast<std::size_t>(stage) * BN + wn * TN) * lane_dot_stage + lane;
#pragma unroll
        for (int g = 0; g < static_cast<int>(lane_dot_stage / 32); ++g) {
            float wv[TM], xv[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) wv[i] = wvalue(wt[i * lane_dot_stage + g * 32]);
#pragma unroll
            for (int r = 0; r < TN; ++r) xv[r] = xt[r * lane_dot_stage + g * 32];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int r = 0; r < TN; ++r) acc[i * TN + r] = __fadd_rn(acc[i * TN + r], __fmul_rn(wv[i], xv[r]));
        }
        const std::uint32_t next = kt + STAGES - 1;
        if (next < nk) load(static_cast<int>(next % STAGES), next * lane_dot_stage);
        cp_async_commit();
    }
    cp_async_wait<0>();

    // reduce-scatter butterfly: after the step of distance d, lane l holds the kept half (bit d of l) of the values,
    // each the butterfly's v[l] + v[l ^ d]; at the end lane l holds tile values [l * N / 32, (l + 1) * N / 32).
    reduce_scatter<N, N, 16>(acc, lane);
    constexpr int per_lane = N / 32;
#pragma unroll
    for (int q = 0; q < per_lane; ++q) {
        const int idx = lane * per_lane + q, i = idx / TN, r = idx % TN;
        const std::uint32_t o = o0 + wm * TM + i, row = r0 + wn * TN + r;
        if (o < count && row < rows) {
            const float v = Epilogue{}(acc[q]);
            job.out[std::size_t{row} * (job.out_stride ? job.out_stride : count) + o] = v;
        }
    }
}

template <class Job>
bool lane_dot_stride_valid(const Job& job, std::uint32_t rows) {
    return rows == 1 || !job.out_stride || job.out_stride >= job.count;
}

template <int BM, class Job>
cudaError_t prepare_lane_dot(Launch<Job>& args, const Job* jobs, std::uint32_t job_count, std::uint32_t rows) {
    if (!jobs || !rows || !job_count || job_count > std::size(args.jobs)) return cudaErrorInvalidValue;
    std::uint64_t tiles = 0;
    for (std::uint32_t j = 0; j < job_count; ++j) {
        const auto& job = jobs[j];
        if (!job.count || !lane_dot_stride_valid(job, rows)) return cudaErrorInvalidValue;
        tiles += (std::uint64_t{job.count} + BM - 1U) / BM;
        if (tiles > 65535U) return cudaErrorInvalidConfiguration;
        args.tile_end[j] = static_cast<std::uint32_t>(tiles);
    }
    for (std::uint32_t j = 0; j < job_count; ++j) args.jobs[j] = jobs[j];
    args.job_count = job_count;
    args.rows = rows;
    return cudaSuccess;
}

template <auto Kernel, std::size_t Bytes>
cudaError_t ensure_lane_dot_smem() {
    if constexpr (Bytes <= 48U * 1024U) return cudaSuccess;
    static std::atomic<std::uint64_t> configured{0};
    int device = 0;
    auto status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    // Uncached ordinals still go through both checks. Concurrent setters request the same size.
    const auto bit = static_cast<unsigned>(device) < 64U ? (1ULL << device) : 0ULL;
    if (configured.load(std::memory_order_acquire) & bit) return cudaSuccess;
    int limit = 0;
    status = cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (status != cudaSuccess) return status;
    if (limit < static_cast<int>(Bytes)) return cudaErrorInvalidConfiguration;
    status = cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(Bytes));
    if (status == cudaSuccess && bit) configured.fetch_or(bit, std::memory_order_release);
    return status;
}

template <int TN, class WT, class Epilogue, bool Pdl, class Job>
cudaError_t launch_lane_dot_tile(const Job* jobs, std::uint32_t job_count, std::uint32_t rows, cudaStream_t stream) {
    constexpr int TM = 8, WM = 4, WN = 2, STAGES = 3;
    using S = Shape<WT, TM, TN, WM, WN, STAGES>;
    Launch<Job> args{};
    auto status = prepare_lane_dot<S::BM>(args, jobs, job_count, rows);
    if (status != cudaSuccess) return status;
    constexpr auto kernel = &lane_dot_kernel<WT, TM, TN, WM, WN, STAGES, Epilogue, Job, Pdl>;
    status = ensure_lane_dot_smem<kernel, S::smem>();
    if (status != cudaSuccess) return status;
    const dim3 grid(1U + (rows - 1U) / S::BN, args.tile_end[job_count - 1U]);
    if constexpr (Pdl) return ::strix::cuda_core::launch_pdl_smem(kernel, grid, S::threads, S::smem, stream, args);
    else {
        kernel<<<grid, S::threads, S::smem, stream>>>(args);
        return cudaGetLastError();
    }
}

}  // namespace

// Both tiles cover 32 outputs and use the same K loop and five butterfly steps.
template <class WT, class Epilogue, bool Pdl = false, class Job>
cudaError_t launch_lane_dot(const Job* jobs, std::uint32_t job_count, std::uint32_t rows, cudaStream_t stream) {
    if (rows <= 8U) return launch_lane_dot_tile<4, WT, Epilogue, Pdl>(jobs, job_count, rows, stream);
    return launch_lane_dot_tile<16, WT, Epilogue, Pdl>(jobs, job_count, rows, stream);
}

// FAST tensor form for a single F16-weight matrix. Both operands narrow
// to BF16, then one tiled GEMM writes the original FP32 result layout.
// Block tile: 32 rows x 64 outputs, K staged 32 at a time through shared
// memory with coalesced 16-byte loads (register prefetch of the next stage),
// so each weight byte is read once per 32 rows. Every output keeps the
// m16n8k16 chain over K in ascending 16-wide steps: the same values as the
// earlier one-fragment-per-warp form.
template <class Job>
__global__ __launch_bounds__(128) void lane_dot_bf16_tensor(Job job, unsigned rows) {
    constexpr unsigned BR = 32U, BO = 64U, KS = 32U, LD = KS + 8U;  // LD in BF16 elements
    __shared__ __align__(16) std::uint16_t xs[BR * LD];
    __shared__ __align__(16) std::uint16_t wsm[BO * LD];
    const unsigned tid = threadIdx.x, warp = tid / 32U, lane = tid % 32U, g = lane / 4U, t = lane % 4U;
    const unsigned r0 = blockIdx.x * BR, o0 = blockIdx.y * BO;
    const unsigned stride = job.x_stride ? job.x_stride : job.width;
    const auto* w = static_cast<const std::uint16_t*>(job.weight);
    float4 xr[2];
    uint4 wr[2];
    const auto load = [&](unsigned k0) {
#pragma unroll
        for (unsigned i = 0; i < 2U; ++i) {
            const unsigned idx = tid + i * 128U;
            const unsigned xrow = idx / 8U, xc = idx % 8U * 4U, r = r0 + xrow;
            xr[i] = r < rows ? *reinterpret_cast<const float4*>(job.x + std::size_t{r} * stride + k0 + xc) : make_float4(0.F, 0.F, 0.F, 0.F);
            const unsigned wout = idx / 4U, wc = idx % 4U * 8U, o = o0 + wout;
            wr[i] = o < job.count ? *reinterpret_cast<const uint4*>(w + std::size_t{o} * job.width + k0 + wc) : make_uint4(0U, 0U, 0U, 0U);
        }
    };
    const auto bf = [](float f) { return std::uint32_t{::strix::weight::scalar_float::bf16_encode(f)}; };
    const auto wb = [&](std::uint32_t h2) {
        return bf(wvalue(static_cast<std::uint16_t>(h2 & 0xFFFFU))) | (bf(wvalue(static_cast<std::uint16_t>(h2 >> 16U))) << 16U);
    };
    const auto store = [&] {
#pragma unroll
        for (unsigned i = 0; i < 2U; ++i) {
            const unsigned idx = tid + i * 128U;
            auto* xd = reinterpret_cast<std::uint32_t*>(xs + (idx / 8U) * LD + idx % 8U * 4U);
            xd[0] = bf(xr[i].x) | (bf(xr[i].y) << 16U);
            xd[1] = bf(xr[i].z) | (bf(xr[i].w) << 16U);
            auto* wd = reinterpret_cast<std::uint32_t*>(wsm + (idx / 4U) * LD + idx % 4U * 8U);
            wd[0] = wb(wr[i].x);
            wd[1] = wb(wr[i].y);
            wd[2] = wb(wr[i].z);
            wd[3] = wb(wr[i].w);
        }
    };
    const auto u32 = [](const std::uint16_t* p) { return *reinterpret_cast<const std::uint32_t*>(p); };
    float acc[2][2][4] = {};
    load(0U);
    for (unsigned k0 = 0; k0 < job.width; k0 += KS) {
        __syncthreads();
        store();
        __syncthreads();
        if (k0 + KS < job.width) load(k0 + KS);
#pragma unroll
        for (unsigned kk = 0; kk < KS; kk += 16U) {
            unsigned b[2][2];
#pragma unroll
            for (unsigned ni = 0; ni < 2U; ++ni) {
                const std::uint16_t* wp = wsm + (warp * 16U + ni * 8U + g) * LD + kk + 2U * t;
                b[ni][0] = u32(wp);
                b[ni][1] = u32(wp + 8);
            }
#pragma unroll
            for (unsigned mi = 0; mi < 2U; ++mi) {
                const std::uint16_t* xp = xs + (mi * 16U + g) * LD + kk + 2U * t;
                const unsigned a0 = u32(xp), a1 = u32(xp + 8U * LD), a2 = u32(xp + 8), a3 = u32(xp + 8U * LD + 8);
#pragma unroll
                for (unsigned ni = 0; ni < 2U; ++ni) ::strix::cuda::core::ptx::mma_bf16(acc[mi][ni], a0, a1, a2, a3, b[ni][0], b[ni][1]);
            }
        }
    }
    const unsigned out_stride = job.out_stride ? job.out_stride : job.count;
#pragma unroll
    for (unsigned mi = 0; mi < 2U; ++mi)
#pragma unroll
        for (unsigned ni = 0; ni < 2U; ++ni)
#pragma unroll
            for (unsigned i = 0; i < 4U; ++i) {
                const unsigned r = r0 + mi * 16U + g + (i / 2U) * 8U, o = o0 + warp * 16U + ni * 8U + 2U * t + i % 2U;
                if (r < rows && o < job.count) job.out[std::size_t{r} * out_stride + o] = acc[mi][ni][i];
            }
}
// Geometry the tiled BF16 kernel needs (K=32 stages, 16-byte loads). Callers
// check this and fall back to the ordered lane-dot when it does not hold.
template <class Job>
bool lane_dot_bf16_tensor_supported(const Job& job, unsigned rows) {
    const unsigned stride = job.x_stride ? job.x_stride : job.width;
    return rows && job.count && lane_dot_stride_valid(job, rows) && job.width && job.width % 32U == 0U && stride % 4U == 0U && job.weight && job.x && job.out &&
           (reinterpret_cast<std::uintptr_t>(job.x) & 15U) == 0U && (reinterpret_cast<std::uintptr_t>(job.weight) & 15U) == 0U;
}
template <class Job>
cudaError_t launch_lane_dot_bf16_tensor(const Job& job, unsigned rows, cudaStream_t stream) {
    if (!lane_dot_bf16_tensor_supported(job, rows)) return cudaErrorInvalidValue;
    const dim3 grid(1U + (rows - 1U) / 32U, 1U + (job.count - 1U) / 64U);
    if (grid.y > 65535U) return cudaErrorInvalidConfiguration;
    lane_dot_bf16_tensor<<<grid, 128, 0, stream>>>(job, rows);
    return cudaGetLastError();
}

struct LaneDotIdentity {
    __device__ __forceinline__ float operator()(float value) const { return value; }
};

}  // namespace strix::cuda::core::dense
