// minimax-m3 FP32 prefill identity, RTX PRO (CUDA) instantiation of fp32_identity_device.inc.
// Build with --fmad=false (no contraction) and IEEE div/sqrt: the bits must equal the gfx1151 instantiation.
#include "minimax/rtxpf/fp32_identity.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "strix/levers.hpp"

#include <stdexcept>
#include <cstdlib>

namespace strix::minimax::rtxpf {
namespace dev {

#define MMX_DEV __device__ __forceinline__
#define MMX_SHFL_XOR(v, s) __shfl_xor_sync(0xffffffffU, (v), (s), 32)
#define MMX_FMA(a, b, c) __fmaf_rn((a), (b), (c))
#define mmx_sync() __syncthreads()
#define mmx_sync_wave() __syncwarp()
__device__ __forceinline__ float mmx_round_half(float v) { return __half2float(__float2half_rn(v)); }
__device__ __forceinline__ float mmx_half_to_float(std::uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ float mmx_rint(float v) { return rintf(v); }
__device__ __forceinline__ float mmx_u2f(std::uint32_t b) { return __uint_as_float(b); }
#include "minimax/rtxpf/fp32_identity_device.inc"
#undef MMX_DEV
#undef MMX_SHFL_XOR
#undef MMX_FMA
#undef mmx_sync
#undef mmx_sync_wave

#include "cuda/core/dense/trellis_grouped_f32_body.inc"

}  // namespace dev

static_assert(sizeof(F32Job) == sizeof(dev::F32Job), "F32Job layout");
static_assert(sizeof(DevicePlanCounts) == sizeof(dev::F32DevicePlanCounts), "DevicePlanCounts layout");

Extent layout_jobs(std::vector<F32Job>& jobs, std::uint32_t tile_rows) {
    if (tile_rows != 64 && tile_rows != 128) throw std::invalid_argument("fp32 identity: tile rows 64 or 128");
    Extent e;
    for (auto& j : jobs) {
        if (j.input % 128 || j.output % 128 || (j.bits < 1 || j.bits > 8)) throw std::invalid_argument("fp32 identity: bad matrix");
        j.row_begin = e.entries;
        j.tile_begin = e.tiles;
        e.entries += j.rows;
        e.tiles += (j.rows + tile_rows - 1) / tile_rows * (j.output / dev::kF32TileCols);
    }
    return e;
}

// Shared by enqueue_grouped and the stage benchmark.
template<unsigned Version>
static void launch_core_version(const GroupedCall& c, float* xt, float* raw, cudaStream_t stream) {
    const auto* jobs = reinterpret_cast<const dev::F32Job*>(c.jobs_d);
    if (c.device_counts_d != nullptr) {
        const auto* counts = reinterpret_cast<const dev::F32DevicePlanCounts*>(c.device_counts_d);
        if (c.tile_rows == 128) {
            if (c.max_tiles) dev::core_kernel_dev<128, Version, false><<<c.max_tiles, 256, 0, stream>>>(jobs, counts, xt, raw);
            if (c.max_tail_tiles) dev::core_kernel_dev<64, Version, true><<<c.max_tail_tiles, 256, 0, stream>>>(jobs, counts, xt, raw);
        } else if (c.max_tiles) {
            dev::core_kernel_dev<64, Version, false><<<c.max_tiles, 256, 0, stream>>>(jobs, counts, xt, raw);
        }
        return;
    }
    if (c.tile_rows == 128) {
        if (c.tiles) dev::core_kernel<128, Version><<<c.tiles, 256, 0, stream>>>(jobs, c.jobs, xt, raw);
        if (c.tail_tiles) dev::core_kernel<64, Version><<<c.tail_tiles, 256, 0, stream>>>(jobs + c.jobs, c.tail_jobs, xt, raw);
    } else if (c.tiles) dev::core_kernel<64, Version><<<c.tiles, 256, 0, stream>>>(jobs, c.jobs, xt, raw);
}
static void launch_grouped_core(const GroupedCall& c, float* xt, float* raw, cudaStream_t stream) {
    if (resolve_core_version(c.core_version, ::strix::levers::raw("STRIX_MM_FP32_CORE")) == 3)
        launch_core_version<3>(c, xt, raw, stream);
    else launch_core_version<31>(c, xt, raw, stream);
}

void enqueue_grouped(const GroupedCall& c, float* xt, float* raw, void* stream_v) {
    const auto stream = static_cast<cudaStream_t>(stream_v);
    if (c.entries == 0) return;
    const unsigned ti = c.entries * (c.input / 128), to = c.entries * (c.output / 128);
    if (c.device_counts_d != nullptr) {
        const auto* jobs = reinterpret_cast<const dev::F32Job*>(c.jobs_d);
        const auto* counts = reinterpret_cast<const dev::F32DevicePlanCounts*>(c.device_counts_d);
        dev::transform_kernel_dev<<<dim3((ti + 7) / 8), dim3(256), 0, stream>>>(jobs, counts, c.x, c.x_stride, c.xmap, c.input, c.entries, xt);
        launch_grouped_core(c, xt, raw, stream);
        dev::output_kernel_dev<<<dim3((to + 7) / 8), dim3(256), 0, stream>>>(jobs, counts, raw, c.output, c.entries, c.y, c.y_stride, c.ymap);
        return;
    }
    dev::transform_kernel<<<dim3((ti + 7) / 8), dim3(256), 0, stream>>>(reinterpret_cast<const dev::F32Job*>(c.jobs_d), c.jobs, c.x, c.x_stride, c.xmap, c.input, c.entries, xt);
    launch_grouped_core(c, xt, raw, stream);
    dev::output_kernel<<<dim3((to + 7) / 8), dim3(256), 0, stream>>>(reinterpret_cast<const dev::F32Job*>(c.jobs_d), c.jobs, raw, c.output, c.entries, c.y, c.y_stride, c.ymap);
}

void enqueue_pack_routes(const std::uint32_t* ids_d, std::uint32_t rows, std::uint32_t experts, std::uint32_t top_e,
                         std::uint32_t* first_d, std::uint32_t* fill_d, std::uint32_t* maps_d, void* stream_v) {
    if (rows == 0U || experts == 0U || top_e == 0U) return;
    if (experts > 256U || top_e > 8U) throw std::invalid_argument("fp32 identity: device route packing exceeds limits");
    const auto stream = static_cast<cudaStream_t>(stream_v);
    dev::route_count_and_scan_kernel<<<dim3(1), dim3(256), 0, stream>>>(ids_d, rows * top_e, experts, first_d, fill_d);
    dev::route_scatter_kernel<<<dim3((rows + 255U) / 256U), dim3(256), 0, stream>>>(ids_d, rows, top_e, first_d, fill_d, maps_d);
}

void enqueue_plan_moe_jobs(const F32Job* templates_d, const std::uint32_t* first_d, std::uint32_t experts,
                           std::uint32_t tile_rows, bool split_tail, F32Job* jobs_out_d,
                           DevicePlanCounts* counts_d, void* stream_v) {
    if (experts == 0U || experts > 256U) throw std::invalid_argument("fp32 identity: device moe job plan exceeds limits");
    if (tile_rows != 64U && tile_rows != 128U) throw std::invalid_argument("fp32 identity: tile rows 64 or 128");
    const auto stream = static_cast<cudaStream_t>(stream_v);
    dev::plan_moe_jobs_kernel<<<dim3(1), dim3(1), 0, stream>>>(
        reinterpret_cast<const dev::F32Job*>(templates_d), first_d, experts, tile_rows, split_tail,
        reinterpret_cast<dev::F32Job*>(jobs_out_d), reinterpret_cast<dev::F32DevicePlanCounts*>(counts_d));
}

void enqueue_combine(const float* ye, const float* shared, const std::uint32_t* slot, const float* weight, std::uint32_t rows, float* out,
                     void* stream_v) {
    const auto stream = static_cast<cudaStream_t>(stream_v);
    const unsigned n = rows * 6144U;
    dev::combine_kernel<<<dim3((n + 255) / 256), dim3(256), 0, stream>>>(ye, shared, slot, weight, rows, out);
}

void enqueue_swiglu(const float* g, const float* u, float* a, std::size_t n, void* stream_v) {
    if (n == 0) return;
    dev::swiglu_kernel<<<dim3(static_cast<unsigned>((n + 255) / 256)), dim3(256), 0, static_cast<cudaStream_t>(stream_v)>>>(g, u, a, n);
}

}  // namespace strix::minimax::rtxpf
