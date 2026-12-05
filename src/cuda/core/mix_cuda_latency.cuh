#pragma once

#include "mix_cuda.cuh"
#include "mix_cuda_latency_plan.hpp"
#include "common.cuh"

#include <type_traits>

namespace strix::cuda::mix {
namespace detail {

// Each physical bank lane has already combined virtual lanes x and x+128.
// Each lower warp lane then evaluates exactly the 64 and 32 levels of that
// tree; the remaining 16..1 levels exchange the same operands via shuffles.
__device__ __forceinline__ float bank_halving_lane_zero(float part, unsigned lane, float* scratch) {
    scratch[lane] = part;
    __syncthreads();
    if (lane < 32U) {
        const float low = part + scratch[lane + 64U];
        const float high = scratch[lane + 32U] + scratch[lane + 96U];
        float sum = low + high;
#pragma unroll
        for (unsigned delta = 16U; delta != 0U; delta >>= 1U)
            sum = sum + __shfl_down_sync(0xffffffffU, sum, delta);
        return sum;
    }
    return 0.0F;
}

// CUDA copies of the register-form loads of the legacy residual readout (src/core/residual_mix.hpp keeps them for
// HIP only since the K8 binding): the same strided order and the same FMA chain (square_partial<kThreads> on the
// loaded values).
__device__ __forceinline__ void latency_load_strided(const float* row, unsigned width, unsigned lane,
                                                     float (&v)[residual::detail::kMixRegs]) {
#pragma unroll
    for (unsigned k = 0; k < residual::detail::kMixRegs; ++k) {
        const unsigned i = lane + k * residual::detail::kThreads;
        v[k] = i < width ? row[i] : 0.0F;
    }
}

__device__ __forceinline__ float latency_square_chain(const float (&v)[residual::detail::kMixRegs], unsigned width,
                                                      unsigned lane) {
    float sum = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < residual::detail::kMixRegs; ++k) {
        if (lane + k * residual::detail::kThreads < width) sum = __builtin_fmaf(v[k], v[k], sum);
    }
    return sum;
}

// Job addressing of the batch: job q = blockIdx.y is (set, index), the single-query readout job_args(args, q). The
// tiled kernel body below is the same for MixArgs (job q = query q of the row) and for the batch, so each job's bits
// are the single-query bits; the MixArgs instance spells its addressing as before (same machine code).
struct BatchJobs {
    __device__ __forceinline__ static const float* query(const residual::BankBatchArgs& args, unsigned q) {
        const auto job = residual::locate(args, q);
        return args.sets[job.set].queries + std::size_t{job.index} * args.width;
    }
    __device__ __forceinline__ static float* output(const residual::BankBatchArgs& args, unsigned q) {
        const auto job = residual::locate(args, q);
        return args.sets[job.set].output + std::size_t{job.index} * args.width;
    }
};

template <bool Normalized, class Args = MixArgs, class Jobs = void>
__global__ void __launch_bounds__(kLatencyBankThreads * residual::kMaxBanks)
bank_softmax_tiled(const __grid_constant__ Args args) {
    static_assert(kLatencyBankThreads == kPairedLanes);
    namespace reference = residual::detail;
    static_assert(kLatencyMaxWidth <= reference::kMixRegisterWidth);
    __shared__ float scratch[residual::kMaxBanks][kPairedLanes];
    __shared__ float inverse[residual::kMaxBanks];
    __shared__ float probabilities[residual::kMaxBanks];
    const unsigned lane = threadIdx.x, bank = threadIdx.y, q = blockIdx.y;
    const float width = static_cast<float>(args.width);
    const float score_scale = 1.0F / sqrtf(width);
    cuda_core::pdl_wait();
    cuda_core::pdl_trigger();
    // One-row jobs (BankBatchArgs) launch rows = 1; a MixArgs readout row r sits at r x width in every bank and output.
    const std::size_t offset = std::size_t{blockIdx.z} * args.width;
    const auto* source = args.banks[bank] + offset;
    const float* query;
    if constexpr (std::is_same_v<Args, MixArgs>) query = args.queries + std::size_t{q} * args.width;
    else query = Jobs::query(args, q);
    float low[reference::kMixRegs], high[reference::kMixRegs];
    latency_load_strided(source, args.width, lane, low);
    latency_load_strided(source, args.width, lane + kPairedLanes, high);
    float scale = 1.0F;
    if constexpr (!Normalized) {
        const float norm_low = latency_square_chain(low, args.width, lane);
        const float norm_high = latency_square_chain(high, args.width, lane + kPairedLanes);
        const float squares = bank_halving_lane_zero(norm_low + norm_high, lane, scratch[bank]);
        if (lane == 0U) inverse[bank] = 1.0F / sqrtf(squares / width + args.epsilon);
        // This also retires all reads of scratch before its use for scores.
        __syncthreads();
        scale = inverse[bank];
    }
    float dot_low = 0.0F, dot_high = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < reference::kMixRegs; ++k) {
        const unsigned i = lane + k * kLanes;
        if (i < args.width) dot_low = fmaf(query[i], bank_value<Normalized>(low[k], scale), dot_low);
        if (i + kPairedLanes < args.width)
            dot_high = fmaf(query[i + kPairedLanes], bank_value<Normalized>(high[k], scale), dot_high);
    }
    const float dot = bank_halving_lane_zero(dot_low + dot_high, lane, scratch[bank]);
    if (lane == 0U) probabilities[bank] = dot * score_scale;
    __syncthreads();
    if (lane == 0U && bank == 0U) {
        float maximum = probabilities[0];
        for (unsigned b = 1; b < args.bank_count; ++b) maximum = fmaxf(maximum, probabilities[b]);
        float denominator = 0.0F;
        for (unsigned b = 0; b < args.bank_count; ++b) {
            probabilities[b] = expf(probabilities[b] - maximum);
            denominator += probabilities[b];
        }
        for (unsigned b = 0; b < args.bank_count; ++b) probabilities[b] /= denominator;
    }
    __syncthreads();
    const unsigned first = blockIdx.x * kLatencyTile;
    const unsigned end = min(first + kLatencyTile, args.width);
    const unsigned stride = blockDim.y * kPairedLanes;
    for (unsigned i = first + bank * kPairedLanes + lane; i < end; i += stride) {
        float values[residual::kMaxBanks];
#pragma unroll
        for (unsigned b = 0; b < residual::kMaxBanks; ++b)
            if (b < args.bank_count) values[b] = args.banks[b][offset + i];
        float value = 0.0F;
#pragma unroll
        for (unsigned b = 0; b < residual::kMaxBanks; ++b)
            if (b < args.bank_count)
                value = fmaf(probabilities[b], bank_value<Normalized>(values[b], Normalized ? 1.0F : inverse[b]), value);
        if constexpr (std::is_same_v<Args, MixArgs>) args.output[q][offset + i] = value;
        else Jobs::output(args, q)[i] = value;
    }
}

} // namespace detail

[[nodiscard]] inline cudaError_t enqueue_tiled(const ::strix::core::residual_mix::MixArgs& args, cudaStream_t stream) {
    const auto grid = latency_grid(args);
    if (grid.tiles == 0U) return cudaErrorInvalidValue;
    const auto kernel = args.normalized ? detail::bank_softmax_tiled<true> : detail::bank_softmax_tiled<false>;
    const auto geometry = latency_geometry(grid);
    return cuda_core::launch_pdl(kernel, geometry.grid<dim3>(), geometry.block<dim3>(), stream, args);
}

// The residual readout the shared launch_mix binds (core/residual_mix.hpp): a readout whose shape the tiled plan
// admits (latency_grid: rows 1..kLatencyMaxRows on grid.z, width <= kLatencyMaxWidth, fits) takes enqueue_tiled,
// every other readout the incumbent enqueue (one block per row). Same bits either way: rows are independent in both
// forms (tests/cuda_core/mixlat_cuda_fixture.cu: tiled vs K8c at rows 1 and 8, and resident CUDA).
[[nodiscard]] inline cudaError_t enqueue_selected(const ::strix::core::residual_mix::MixArgs& args,
                                                  cudaStream_t stream) {
    if (latency_grid(args).tiles != 0U) return enqueue_tiled(args, stream);
    return enqueue(args, stream);
}

// One launch for every job of the batch; each job's bits are those of enqueue_tiled with that single query.
[[nodiscard]] inline cudaError_t enqueue_batch(const ::strix::core::residual_mix::BankBatchArgs& args, cudaStream_t stream) {
    using Args = ::strix::core::residual_mix::BankBatchArgs;
    const auto grid = latency_batch_grid(args);
    if (grid.tiles == 0U) return cudaErrorInvalidValue;
    const auto kernel = args.normalized ? detail::bank_softmax_tiled<true, Args, detail::BatchJobs>
                                        : detail::bank_softmax_tiled<false, Args, detail::BatchJobs>;
    const auto geometry = latency_geometry(grid);
    return cuda_core::launch_pdl(kernel, geometry.grid<dim3>(), geometry.block<dim3>(), stream, args);
}

} // namespace strix::cuda::mix
