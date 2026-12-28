// deepseek41 CUDA binding of the shared nvfp4-a8-v1 core (strix/cuda/ds41_dense_nvfp4.hpp): the site operands and
// store form of this engine around strix::cuda::core::nvfp4_a8::rows_gemv_kernel. The arithmetic is the core's.

#include "strix/cuda/ds41_dense_nvfp4.hpp"

#include "strix/cuda/core/nvfp4_a8.cuh"
#include "strix/cuda/core/nvfp4_a8_cuda.hpp"

#include "ds41_cuda_common.cuh"

namespace strix::ds41::cuda {
namespace {

namespace a8 = ::strix::cuda::core::nvfp4_a8;
using detail::require;

// One site: image rows [first, first + count), row first + o -> output o. Activations in ds41's A8 layout (deltas of
// a row contiguous: kDeltasRowMajor).
struct SitePolicy {
    static constexpr bool kDeltasRowMajor = true;
    const std::uint8_t* codes;
    const std::uint8_t* scales;
    std::uint32_t width, first, count, split;  // split: first image row of the second source tensor
    float half_ts0, half_ts1;
    float* out;
    std::uint32_t out_stride;
    __device__ __forceinline__ std::uint32_t outputs() const { return count; }
    __device__ __forceinline__ a8::Row operand(std::uint32_t n) const {
        const std::uint64_t row = std::uint64_t{first} + n;
        return {codes + row * (width / 2U), scales + row * (width / 16U), row < split ? half_ts0 : half_ts1};
    }
    __device__ __forceinline__ void store(std::uint32_t r, std::uint32_t n, float y) const {
        out[static_cast<std::uint64_t>(r) * out_stride + n] = y;
    }
};
// Grouped site (attn_output_a): output o reads the activation columns of group o / per_group.
struct GroupedPolicy : SitePolicy {
    std::uint32_t per_group;
    __device__ __forceinline__ std::uint32_t column(std::uint32_t n) const { return (n / per_group) * width; }
};

template <class P, std::uint32_t OUT, std::uint32_t RMAX>
void launch_shape(const P& p, const A8Rows& x, cudaStream_t stream) {
    constexpr std::uint32_t kWarps = 8;
    const dim3 grid((p.count + OUT * kWarps - 1U) / (OUT * kWarps), (x.rows + RMAX - 1U) / RMAX);
    a8::rows_gemv_kernel<P, OUT, RMAX, kWarps><<<grid, kWarps * 32U, 0, stream>>>(p, x.rows, p.width, x.codes, x.stride, x.deltas,
                                                                               x.stride / a8::kBlock);
    STRIX_CUDA_CHECK(cudaGetLastError());
}
template <class P, std::uint32_t OUT>
void launch_rw(const P& p, std::uint32_t rw, const A8Rows& x, cudaStream_t stream) {
    switch (rw) {
    case 1: return launch_shape<P, OUT, 1>(p, x, stream);
    case 2: return launch_shape<P, OUT, 2>(p, x, stream);
    case 4: return launch_shape<P, OUT, 4>(p, x, stream);
    default: return launch_shape<P, OUT, 8>(p, x, stream);
    }
}
// Launch shape only (rows per warp chunk, outputs per warp): parallelism, never the bits. The shared core's measured
// table (nvfp4_a8_bench, sm_120): wide sites (>= 8192 outputs) min(pow2(rows), 8) rows per warp and two outputs per warp
// above two rows; narrow sites half the rows per warp and one output per warp.
template <class P>
void launch(const P& p, const A8Rows& x, bool allow_two, cudaStream_t stream) {
    if (x.rows >= 32) {
        bool pairs = false;
        if constexpr (a8::HasColumn<P>::value) pairs = p.per_group % 4 != 0;
        if (pairs) a8::launch_prompt<2>(p, p.count, x.rows, p.width, x.codes, x.stride, x.deltas, x.stride / a8::kBlock, stream);
        else a8::launch_prompt<4>(p, p.count, x.rows, p.width, x.codes, x.stride, x.deltas, x.stride / a8::kBlock, stream);
        STRIX_CUDA_CHECK(cudaGetLastError());
        return;
    }
    const bool wide = p.count >= 8192U;
    std::uint32_t p2 = 1;
    while (p2 < x.rows && p2 < 8U) p2 <<= 1U;
    const std::uint32_t rw = wide ? p2 : (x.rows <= 2U ? 1U : (p2 / 2U < 8U ? p2 / 2U : 8U));
    if (allow_two && wide && x.rows > 2U) launch_rw<P, 2>(p, rw, x, stream);
    else launch_rw<P, 1>(p, rw, x, stream);
}

}  // namespace

const char* dense_onfly_name(DenseOnfly mode) noexcept {
    switch (mode) {
    case DenseOnfly::keep: return "keep";
    case DenseOnfly::free: return "free";
    default: return "off";
    }
}

void Nvfp4DenseBuffer::convert(const std::uint8_t* q8, std::span<const std::uint32_t> tensor_rows, std::uint32_t width,
                               float* scratch, cudaStream_t stream) {
    require(q8 && scratch && !tensor_rows.empty() && tensor_rows.size() <= Nvfp4Dense::kMaxSegments && width % 64U == 0U,
            "nvfp4 dense site geometry");
    std::uint64_t total = 0;
    for (const auto n : tensor_rows) {
        require(n > 0U, "nvfp4 dense site rows");
        total += n;
    }
    require(total <= 0xFFFFFFFFULL, "nvfp4 dense site rows");
    codes.resize(static_cast<std::size_t>(total) * (width / 2U));
    scales.resize(static_cast<std::size_t>(total) * (width / 16U));
    image = {};
    image.codes = codes.get();
    image.scales = scales.get();
    image.rows = static_cast<std::uint32_t>(total);
    image.width = width;
    image.segments = static_cast<std::uint32_t>(tensor_rows.size());
    std::uint32_t row0 = 0;
    for (std::size_t m = 0; m < tensor_rows.size(); ++m) {
        const std::uint32_t n = tensor_rows[m];
        a8::Image im;
        im.codes = codes.get() + std::size_t{row0} * (width / 2U);
        im.scales = scales.get() + std::size_t{row0} * (width / 16U);
        STRIX_CUDA_CHECK(a8::convert_q8_0(q8 + std::size_t{row0} * q8_0_row_bytes(width), n, width, im, scratch, stream));
        row0 += n;
        image.segment_end[m] = row0;
        image.tensor_scale[m] = im.tensor_scale;
    }
}

void enqueue_nvfp4_a8(const Nvfp4A8View& v, cudaStream_t stream) {
    const auto& w = v.weight;
    require(!w.empty() && w.segments >= 1U && w.segments <= Nvfp4Dense::kMaxSegments && w.width % 32U == 0U, "nvfp4 dense weights");
    require(v.count > 0U && v.first <= w.rows && v.count <= w.rows - v.first, "nvfp4 dense outputs");
    require(v.x.codes && v.x.deltas && v.x.rows > 0U && v.x.rows <= 65535U * 8U && v.out, "nvfp4 dense rows");
    require(v.x.stride % 32U == 0U && v.x.stride >= w.width, "nvfp4 dense activation stride");
    require(reinterpret_cast<std::uintptr_t>(v.x.codes) % 16U == 0U, "nvfp4 dense activation alignment");
    SitePolicy p{};
    p.codes = w.codes;
    p.scales = w.scales;
    p.width = w.width;
    p.first = v.first;
    p.count = v.count;
    p.split = w.segments > 1U ? w.segment_end[0] : w.rows;
    p.half_ts0 = 0.5F * w.tensor_scale[0];
    p.half_ts1 = 0.5F * w.tensor_scale[w.segments > 1U ? 1U : 0U];
    p.out = v.out;
    p.out_stride = v.out_stride ? v.out_stride : v.count;
    if (v.per_group == 0U) return launch(p, v.x, true, stream);
    require(v.per_group % 2U == 0U && v.count % v.per_group == 0U &&
                std::uint64_t{v.count / v.per_group} * w.width <= v.x.stride,
            "nvfp4 grouped site geometry");
    GroupedPolicy g{p, v.per_group};
    launch(g, v.x, false, stream);  // one output per warp (the two-output shape needs a stack frame here)
}

}  // namespace strix::ds41::cuda
