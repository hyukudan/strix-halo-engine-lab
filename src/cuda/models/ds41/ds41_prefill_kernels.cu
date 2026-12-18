// deepseek41 CUDA prefill-shape lane-dot kernels (cuda_ds41_prefill_kernels.hpp): the F16 / F32 projections of the
// prefill (Engram kv, compressor kv / gate, indexer q_b / proj, router logits) over many rows per weight read, with
// the bits of the decode kernels. Engram and router selection use the shared CUDA operations.

#include "../../core/dense/lane_dot_rows.cuh"
#include "../../core/route_select_ordered.cuh"
#include "ds41_cuda_common.cuh"
#include "../../core/engram_rows.cuh"

#include "strix/cuda/ds41_prefill_kernels.hpp"
#include "strix/ds41_moe.hpp"
#include "strix/env_flags.hpp"

namespace strix::ds41::cuda::pk {
namespace {

using detail::chunk;
using detail::require;
namespace dense = ::strix::cuda::core::dense;

struct RouterScore {
    __device__ __forceinline__ float operator()(float value) const { return router_score(value); }
};

std::size_t align256(std::size_t n) { return (n + 255U) / 256U * 256U; }

}  // namespace

namespace {

void enqueue_lane_dot_impl(const LaneDotView& v, cudaStream_t stream, bool pdl) {
    require(v.job_count > 0 && v.job_count <= 4U && v.rows > 0, "lane dot: 1..4 jobs, rows > 0");
    for (std::uint32_t j = 0; j < v.job_count; ++j) {
        const LaneDotJob& job = v.jobs[j];
        const std::uint32_t xs = job.x_stride ? job.x_stride : job.width;
        require(job.weight && job.x && job.out && job.count > 0 && job.width > 0 && job.width % dense::lane_dot_stage == 0 && xs % 4U == 0 &&
                    (reinterpret_cast<std::uintptr_t>(job.weight) & 15U) == 0 && (reinterpret_cast<std::uintptr_t>(job.x) & 15U) == 0,
                "lane dot: width % 128, 16-byte aligned weight and x rows");
    }
    std::uint64_t tiles = 0;
    for (std::uint32_t j = 0; j < v.job_count; ++j) tiles += (v.jobs[j].count + 31U) / 32U;
    require(tiles <= 65535U, "lane dot: output tiles");
    const bool rs = v.epilogue == Epilogue::router_score;
    if (v.type == WeightType::f16) {
        if (rs) STRIX_CUDA_CHECK((dense::launch_lane_dot<std::uint16_t, RouterScore>(v.jobs, v.job_count, v.rows, stream)));
        else if (pdl) STRIX_CUDA_CHECK((dense::launch_lane_dot<std::uint16_t, dense::LaneDotIdentity, true>(v.jobs, v.job_count, v.rows, stream)));
        else STRIX_CUDA_CHECK((dense::launch_lane_dot<std::uint16_t, dense::LaneDotIdentity>(v.jobs, v.job_count, v.rows, stream)));
    } else {
        if (rs) STRIX_CUDA_CHECK((dense::launch_lane_dot<float, RouterScore>(v.jobs, v.job_count, v.rows, stream)));
        else STRIX_CUDA_CHECK((dense::launch_lane_dot<float, dense::LaneDotIdentity>(v.jobs, v.job_count, v.rows, stream)));
    }
}

}  // namespace

void enqueue_lane_dot(const LaneDotView& v, cudaStream_t stream) {
    enqueue_lane_dot_impl(v, stream, false);
}

void enqueue_engram(const EngramView& v, cudaStream_t stream) {
    const std::uint32_t width = v.cols * engram_row_elements;
    require(v.rows > 0 && v.cols > 0 && v.hidden > 0 && (v.hidden + chunk - 1U) / chunk <= ::strix::engram::cuda::folded_max_chunks && v.kv.width == width &&
                v.kv.rows == 5U * v.hidden && v.workspace,
            "Engram geometry");
    auto* base = static_cast<std::uint8_t*>(v.workspace);
    float* emb = reinterpret_cast<float*>(base);
    float* kv = v.kv_out ? v.kv_out : reinterpret_cast<float*>(base + align256(std::size_t{v.rows} * width * 4U));
    const std::size_t n = std::size_t{v.rows} * width;
    static const bool requested = ::strix::env_flag_default_off("STRIX_CUDA_ENGRAM_PDL");
    const bool pdl = requested && !v.fast_tensor_projection && ::strix::engram::cuda::folded_pdl_supported();
    STRIX_CUDA_CHECK(::strix::engram::cuda::decode_e4m3_e8m0_256_bf16(v.row_bytes, v.rows * v.cols, n, emb, stream, pdl));
    LaneDotView f;
    f.jobs[0] = LaneDotJob{v.kv.data, width, v.kv.rows, emb, width, kv, v.kv.rows};
    f.job_count = 1;
    f.rows = v.rows;
    if (v.fast_tensor_projection && dense::lane_dot_bf16_tensor_supported(f.jobs[0], f.rows))
        STRIX_CUDA_CHECK(dense::launch_lane_dot_bf16_tensor(f.jobs[0], f.rows, stream));
    else
        enqueue_lane_dot_impl(f, stream, pdl);
    STRIX_CUDA_CHECK(::strix::engram::cuda::inject_folded_four(
        {::strix::engram::InjectForm::folded, v.stream, kv, v.q_norm, v.k_norm, nullptr, v.rows, v.hidden, 4, v.eps}, stream, pdl));
}

void enqueue_router(const RouterView& v, cudaStream_t stream) {
    if (v.band) return ::strix::ds41::cuda::enqueue_router(v, stream);
    const std::uint32_t experts = v.weight.rows, hidden = v.weight.width;
    require(v.rows > 0 && experts > 0 && experts <= 32U * ::strix::cuda::core::ordered_route_experts_per_lane && hidden > 0 && v.top_k > 0 && v.top_k <= 32U &&
                v.top_k <= experts && v.scores && v.ids && v.weights && v.bias && (!v.image_rows || v.bias_image),
            "router geometry");
    LaneDotView f;
    f.jobs[0] = LaneDotJob{v.weight.data, hidden, experts, v.x, v.x_stride ? v.x_stride : hidden, v.scores, experts};
    f.job_count = 1;
    f.rows = v.rows;
    f.type = WeightType::f32;
    f.epilogue = Epilogue::router_score;
    enqueue_lane_dot(f, stream);
    STRIX_CUDA_CHECK(::strix::cuda::core::launch_ordered_route_select(
        v.rows, v.scores, experts, v.bias, v.bias_image, v.image_rows, v.top_k, v.route_scale, v.ids, v.weights, stream));
}

}  // namespace strix::ds41::cuda::pk
