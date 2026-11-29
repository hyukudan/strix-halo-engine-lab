// Grouped FP32 trellis CUDA stages. Include after declaring the shared FP32 stage bodies and job layout.

// Last job whose begin (row_begin or tile_begin) is <= key.
__device__ __forceinline__ unsigned find_job(const F32Job* jobs, unsigned n, unsigned key, bool tiles) {
    unsigned lo = 0, hi = n;
    while (hi - lo > 1) {
        const unsigned mid = (lo + hi) / 2;
        if ((tiles ? jobs[mid].tile_begin : jobs[mid].row_begin) <= key) lo = mid;
        else hi = mid;
    }
    return lo;
}

__global__ __launch_bounds__(256) void transform_kernel(const F32Job* jobs, unsigned njobs, const float* x, std::uint32_t x_stride,
                                                        const std::uint32_t* xmap, std::uint32_t input, std::uint32_t entries,
                                                        float* xt) {
    const unsigned item = blockIdx.x * 8U + threadIdx.x / 32U, lane = threadIdx.x & 31U;
    if (item >= entries * (input / 128)) return;
    const unsigned j = find_job(jobs, njobs, item / (input / 128), false);
    f32_transform_body(x, x_stride, xmap, jobs[j].suh, input, entries, xt, item, lane);
}
__device__ __forceinline__ float mul1_v31(std::uint32_t state) {
    const unsigned p = state * 0x83dcd12dU;
    // Unsigned dot sums all four bytes exactly, including the 1024 bias.
    const unsigned sum = __dp4a(p, 0x01010101U, 1024U);
    return mmx_round_half(__fmaf_rn(static_cast<float>(sum), 0x1.bb8p-8F, -0x1.4c4p+3F));
}
template<unsigned Version>
struct CoreDecode {
    __device__ __forceinline__ float operator()(std::uint32_t state) const {
        if constexpr (Version == 31) return mul1_v31(state);
        else return f32_mul1(state);
    }
};
// v3.1 preserves v3 geometry, next-tile prefetch, accumulator order and grid.
template <unsigned TR, unsigned Version = 3>
// TR 128: no register cap (1 CTA per SM; capping at 128 registers spilled and was 7-9 % slower, bench/core_bench.cu).
// TR 64 fits 128 registers without spills: 2 CTAs per SM.
__global__ __launch_bounds__(256, TR == 128 ? 1 : 2) void core_kernel(const F32Job* jobs, unsigned njobs, const float* xt, float* raw) {
    __shared__ alignas(16) float as[16][TR + 4];
    __shared__ alignas(16) float ws[16][kF32TileCols + 4];
    __shared__ std::uint32_t wsrc[8][64];
    const unsigned j = find_job(jobs, njobs, blockIdx.x, true);
    const F32Job& jb = jobs[j];
    const unsigned local = blockIdx.x - jb.tile_begin, cols = jb.output / kF32TileCols;
    f32_core_body<TR, CoreDecode<Version>>(jb.trellis, jb.input, jb.output, static_cast<int>(jb.bits), xt + static_cast<std::size_t>(jb.row_begin) * jb.input,
                      jb.rows, raw + static_cast<std::size_t>(jb.row_begin) * jb.output, local / cols, local % cols, as, ws, wsrc, threadIdx.x);
}
__global__ __launch_bounds__(256) void output_kernel(const F32Job* jobs, unsigned njobs, const float* raw, std::uint32_t output,
                                                     std::uint32_t entries, float* y, std::uint32_t y_stride, const std::uint32_t* ymap) {
    const unsigned item = blockIdx.x * 8U + threadIdx.x / 32U, lane = threadIdx.x & 31U;
    if (item >= entries * (output / 128)) return;
    const unsigned j = find_job(jobs, njobs, item / (output / 128), false);
    f32_output_body(raw, jobs[j].svh, output, entries, y, y_stride, ymap, item, lane);
}
__global__ __launch_bounds__(256) void combine_kernel(const float* ye, const float* ys, const std::uint32_t* slot, const float* weight,
                                                      std::uint32_t rows, float* out) {
    f32_combine_body(ye, ys, slot, weight, rows, out, blockIdx.x * 256U + threadIdx.x);
}

__global__ __launch_bounds__(256) void swiglu_kernel(const float* g, const float* u, float* a, std::size_t n) {
    f32_swiglu_body(g, u, a, n, static_cast<std::size_t>(blockIdx.x) * 256U + threadIdx.x);
}
