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

// Device-side MoE route packing and indirect grouped job execution (zero host sync, exact FP32 identity).
struct F32DevicePlanCounts {
    std::uint32_t jobs;
    std::uint32_t tiles;
    std::uint32_t tail_jobs;
    std::uint32_t tail_tiles;
};

__global__ __launch_bounds__(256) void route_count_and_scan_kernel(const std::uint32_t* __restrict__ ids_d,
                                                                   std::uint32_t pairs, std::uint32_t experts,
                                                                   std::uint32_t* __restrict__ first_d,
                                                                   std::uint32_t* __restrict__ fill_d) {
    __shared__ std::uint32_t cnt[256];
    const unsigned tid = threadIdx.x;
    if (tid < experts) cnt[tid] = 0U;
    __syncthreads();
    for (std::uint32_t i = tid; i < pairs; i += 256U) atomicAdd(&cnt[ids_d[i]], 1U);
    __syncthreads();
    if (tid == 0U) {
        std::uint32_t sum = 0U;
        for (std::uint32_t e = 0U; e < experts; ++e) {
            first_d[e] = sum;
            fill_d[e] = 0U;
            sum += cnt[e];
        }
        first_d[experts] = sum;
    }
}

__global__ __launch_bounds__(256) void route_scatter_kernel(const std::uint32_t* __restrict__ ids_d,
                                                            std::uint32_t rows, std::uint32_t top_e,
                                                            const std::uint32_t* __restrict__ first_d,
                                                            std::uint32_t* __restrict__ fill_d,
                                                            std::uint32_t* __restrict__ maps_d) {
    const std::uint32_t t = blockIdx.x * 256U + threadIdx.x;
    if (t >= rows) return;
    const std::uint32_t pairs = rows * top_e;
    std::uint32_t* xmap = maps_d;
    std::uint32_t* slot = maps_d + pairs;
    std::uint32_t* wt = maps_d + 2U * pairs;
    std::uint32_t e[8];
    std::uint32_t w[8];
    for (std::uint32_t i = 0U; i < top_e; ++i) {
        e[i] = ids_d[t * top_e + i];
        w[i] = ids_d[pairs + t * top_e + i];
    }
    // Insertion sort by ascending expert ID (exact same combine order as host std::sort).
    for (std::uint32_t i = 1U; i < top_e; ++i) {
        const std::uint32_t ke = e[i], kw = w[i];
        std::uint32_t j = i;
        while (j > 0U && e[j - 1U] > ke) {
            e[j] = e[j - 1U];
            w[j] = w[j - 1U];
            --j;
        }
        e[j] = ke;
        w[j] = kw;
    }
    for (std::uint32_t i = 0U; i < top_e; ++i) {
        const std::uint32_t at = first_d[e[i]] + atomicAdd(&fill_d[e[i]], 1U);
        xmap[at] = t;
        slot[t * top_e + i] = at;
        wt[t * top_e + i] = w[i];
    }
}

__global__ __launch_bounds__(1) void plan_moe_jobs_kernel(const F32Job* __restrict__ templates_d,
                                                          const std::uint32_t* __restrict__ first_d,
                                                          std::uint32_t experts, std::uint32_t tile_rows,
                                                          bool split_tail, F32Job* __restrict__ jobs_out_d,
                                                          F32DevicePlanCounts* __restrict__ counts_d) {
    F32Job tail_buf[256];
    std::uint32_t njobs = 0U, tiles = 0U, tail_n = 0U, tail_tiles = 0U, row_off = 0U;
    for (std::uint32_t e = 0U; e < experts; ++e) {
        const std::uint32_t m = first_d[e + 1U] - first_d[e];
        if (m == 0U) continue;
        F32Job j = templates_d[e];
        j.rows = m;
        j.row_begin = row_off;
        row_off += m;
        const std::uint32_t cols = j.output / kF32TileCols;
        if (tile_rows == 128U && split_tail) {
            const std::uint32_t rem = j.rows % 128U;
            if (rem != 0U && rem <= 64U) {
                tail_buf[tail_n++] = F32Job{j.trellis, j.suh, j.svh, j.input, j.output, j.bits, rem,
                                            j.row_begin + j.rows - rem, tail_tiles};
                tail_tiles += cols;
                j.rows -= rem;
            }
        }
        j.tile_begin = tiles;
        tiles += (j.rows + tile_rows - 1U) / tile_rows * cols;
        jobs_out_d[njobs++] = j;
    }
    for (std::uint32_t i = 0U; i < tail_n; ++i) jobs_out_d[njobs + i] = tail_buf[i];
    counts_d->jobs = njobs;
    counts_d->tiles = tiles;
    counts_d->tail_jobs = tail_n;
    counts_d->tail_tiles = tail_tiles;
}

__global__ __launch_bounds__(256) void transform_kernel_dev(const F32Job* jobs, const F32DevicePlanCounts* counts,
                                                            const float* x, std::uint32_t x_stride,
                                                            const std::uint32_t* xmap, std::uint32_t input,
                                                            std::uint32_t entries, float* xt) {
    const unsigned njobs = counts->jobs;
    if (njobs == 0U) return;
    const unsigned item = blockIdx.x * 8U + threadIdx.x / 32U, lane = threadIdx.x & 31U;
    if (item >= entries * (input / 128U)) return;
    const unsigned j = find_job(jobs, njobs, item / (input / 128U), false);
    f32_transform_body(x, x_stride, xmap, jobs[j].suh, input, entries, xt, item, lane);
}

template <unsigned TR, unsigned Version = 3, bool Tail = false>
__global__ __launch_bounds__(256, TR == 128 ? 1 : 2) void core_kernel_dev(const F32Job* jobs,
                                                                          const F32DevicePlanCounts* counts,
                                                                          const float* xt, float* raw) {
    __shared__ alignas(16) float as[16][TR + 4];
    __shared__ alignas(16) float ws[16][kF32TileCols + 4];
    __shared__ std::uint32_t wsrc[8][64];
    const unsigned njobs = Tail ? counts->tail_jobs : counts->jobs;
    const unsigned ntiles = Tail ? counts->tail_tiles : counts->tiles;
    if (njobs == 0U || blockIdx.x >= ntiles) return;
    const F32Job* base = Tail ? (jobs + counts->jobs) : jobs;
    const unsigned j = find_job(base, njobs, blockIdx.x, true);
    const F32Job& jb = base[j];
    const unsigned local = blockIdx.x - jb.tile_begin, cols = jb.output / kF32TileCols;
    f32_core_body<TR, CoreDecode<Version>>(jb.trellis, jb.input, jb.output, static_cast<int>(jb.bits),
                                           xt + static_cast<std::size_t>(jb.row_begin) * jb.input,
                                           jb.rows, raw + static_cast<std::size_t>(jb.row_begin) * jb.output,
                                           local / cols, local % cols, as, ws, wsrc, threadIdx.x);
}

__global__ __launch_bounds__(256) void output_kernel_dev(const F32Job* jobs, const F32DevicePlanCounts* counts,
                                                         const float* raw, std::uint32_t output,
                                                         std::uint32_t entries, float* y, std::uint32_t y_stride,
                                                         const std::uint32_t* ymap) {
    const unsigned njobs = counts->jobs;
    if (njobs == 0U) return;
    const unsigned item = blockIdx.x * 8U + threadIdx.x / 32U, lane = threadIdx.x & 31U;
    if (item >= entries * (output / 128U)) return;
    const unsigned j = find_job(jobs, njobs, item / (output / 128U), false);
    f32_output_body(raw, jobs[j].svh, output, entries, y, y_stride, ymap, item, lane);
}
