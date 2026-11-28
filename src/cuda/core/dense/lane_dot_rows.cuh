#pragma once

#include "../ptx.cuh"

#include <cuda_fp16.h>
#include <cstddef>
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

template <class WT, int TM, int TN, int WM, int WN, int STAGES, class Epilogue, class Job>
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

}  // namespace

// Tile shapes: TM outputs x TN rows per warp, WM x WN warps per block, 3 stages.
template <class WT, class Epilogue, class Job>
cudaError_t launch_lane_dot(const Job* jobs, std::uint32_t job_count, std::uint32_t rows, cudaStream_t stream) {
    constexpr int TM = 8, TN = 16, WM = 4, WN = 2, STAGES = 3;
    using S = Shape<WT, TM, TN, WM, WN, STAGES>;
    Launch<Job> args{};
    std::uint32_t tiles = 0;
    for (std::uint32_t j = 0; j < job_count; ++j) {
        args.jobs[j] = jobs[j];
        tiles += (jobs[j].count + TM * WM - 1U) / (TM * WM);
        args.tile_end[j] = tiles;
    }
    if (tiles > 65535U) return cudaErrorInvalidConfiguration;
    args.job_count = job_count;
    args.rows = rows;
    auto* kernel = &lane_dot_kernel<WT, TM, TN, WM, WN, STAGES, Epilogue, Job>;
    static bool configured = false;  // first launch after binding the device
    if (!configured) {
        const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(S::smem));
        if (status != cudaSuccess) return status;
        configured = true;
    }
    const dim3 grid((rows + S::BN - 1U) / S::BN, tiles);
    kernel<<<grid, S::threads, S::smem, stream>>>(args);
    return cudaGetLastError();
}

struct LaneDotIdentity {
    __device__ __forceinline__ float operator()(float value) const { return value; }
};

}  // namespace strix::cuda::core::dense
