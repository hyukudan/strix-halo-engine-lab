// deepseek41 CUDA router, decode v2 (cuda_ds41_router_v2.hpp): the bits of enqueue_router (ds41_core_moe.cu) with the
// weight rows streamed at full width. One warp per expert copies its F32 row into shared memory by 16-byte cp.async
// (every row of the router in flight at once instead of 48 blocks of one 4-byte load per lane), then each lane runs
// the declared chain over its class from shared memory (elements l, l + 32, ... ascending, acc = acc + w * x from 0),
// the butterfly and router_score. The block that finishes last (a self-resetting arrival counter, threadfence
// publication) runs the top-k selection of router_select_kernel unchanged, one warp per row.
// Form 2 (set_router_v2_form, rows <= 2): the same arithmetic with the loads moved earlier. The finisher's bias row
// (with the image-row flag) is read at the kernel's entry, while the weight rows are in flight, instead of after the
// arrival counter; and the x rows are prefetched into L1 (the weights bypass it: cp.async.cg) during the ~5 us weight
// load, so the score chain's round trips (nvcc unrolls 4 steps: 5 per row) hit L1 instead of L2.
// (Form 1, an x prefetch one step ahead, measured slower on the PRO (scores 14.2 vs 9.8 us): the
// loop-carried registers stopped nvcc's 4-step unroll, so every step waited for its own L2 round trip.)

#include "../../core/common.cuh"
#include "../../core/launch_smem.hpp"
#include "../../core/ptx.cuh"
#include "../../core/route_pick_ordered.cuh"
#include "../../core/route_select_ordered.cuh"
#include "ds41_cuda_common.cuh"

#include "strix/cuda/ds41_router_v2.hpp"
#include "strix/model_data/deepseek_v4_1_flash.hpp"

#include <algorithm>
#include <cmath>

namespace strix::ds41::cuda {
namespace {

using detail::full_mask;
using detail::require;

constexpr std::uint32_t kWarpsPerBlock = 2, kMaxHidden = 8192;
constexpr auto kMaxExpertsPerLane = ::strix::cuda::core::ordered_route_experts_per_lane;

constexpr unsigned kTargetExperts = model_data::deepseek_v4_1_flash::moe::n_routed_experts;
static_assert(kTargetExperts % 32U == 0U && kTargetExperts <= 32U * kMaxExpertsPerLane);

using ::strix::cuda::core::ptx_mem::cp_async16;

using ::strix::cuda::core::ordered_route_pick;

// router_select_kernel's body for row r (one warp), scores read through L2 (written by other blocks). PRE: this
// lane's bias values are already in bpre (the values the load below would give)
template <bool PRE, unsigned PerLane>
__device__ __forceinline__ void select_row(std::uint32_t r, const float* __restrict__ scores, std::uint32_t experts,
                                           const float* __restrict__ bias, const float* __restrict__ bias_image,
                                           const std::uint8_t* __restrict__ image_rows, std::uint32_t top_k, float route_scale,
                                           std::uint32_t* __restrict__ ids, float* __restrict__ weights,
                                           const float (&bpre)[PerLane], float* row_scores) {
    const std::uint32_t lane = threadIdx.x & 31U;
    const float* s = scores + std::size_t{r} * experts;
    const float* b = PRE ? nullptr : image_rows && image_rows[r] ? bias_image : bias;
    float key[PerLane];
    std::uint32_t taken = 0;
#pragma unroll
    for (std::uint32_t t = 0; t < PerLane; ++t) {
        const std::uint32_t e = lane + 32U * t;
        const float score = e < experts ? __ldcg(s + e) : 0.0F;
        if (e < experts) row_scores[e] = score;
        key[t] = e < experts ? score + (PRE ? bpre[t] : b[e]) : 0.0F;
    }
    // Reuse the warp's retired weight tile for unbiased scores. Lane k keeps
    // pick k and reads its score once, after all picks, in selection order.
    __syncwarp();
    std::uint32_t my_id = 0;
    bool nan_here = false;
#pragma unroll
    for (std::uint32_t t = 0; t < PerLane; ++t) nan_here |= lane + 32U * t < experts && key[t] != key[t];
    if (!__any_sync(full_mask, nan_here)) {
        // no NaN key: the reference's pick is the largest untaken key, the lower id on ties (-0 == +0), so one warp
        // max over (order-preserving key bits, ~id) per pick
        std::uint64_t packed[PerLane];
#pragma unroll
        for (std::uint32_t t = 0; t < PerLane; ++t) {
            const std::uint32_t e = lane + 32U * t;
            const std::uint32_t bits = __float_as_uint(key[t] + 0.0F);  // -0 -> +0: equal keys tie by id
            const std::uint32_t ord = (bits & 0x80000000U) ? ~bits : (bits | 0x80000000U);
            packed[t] = e < experts ? (std::uint64_t{ord} << 32U) | (0xffffffffU - e) : 0ULL;
        }
        for (std::uint32_t k = 0; k < top_k; ++k) {
            std::uint64_t best = 0ULL;
#pragma unroll
            for (std::uint32_t t = 0; t < PerLane; ++t)
                if (!((taken >> t) & 1U) && packed[t] > best) best = packed[t];
#pragma unroll
            for (unsigned d = 16U; d; d >>= 1U) {
                const std::uint64_t o = __shfl_xor_sync(full_mask, best, d);
                best = o > best ? o : best;
            }
            const std::uint32_t pick = 0xffffffffU - static_cast<std::uint32_t>(best);
            if (lane == k) my_id = pick;
            if (pick % 32U == lane) taken |= 1U << (pick / 32U);
        }
    } else
    for (std::uint32_t k = 0; k < top_k; ++k) {
        const std::uint32_t pick = ordered_route_pick(key, experts, taken, lane);
        if (lane == k) my_id = pick;
        if (pick % 32U == lane) taken |= 1U << (pick / 32U);
    }
    const float my_score = lane < top_k ? row_scores[my_id] : 0.0F;
    __syncwarp();  // finish reading before this warp reuses its tile for the next row
    float sum = 0.0F;
    for (std::uint32_t k = 0; k < top_k; ++k) sum = sum + __shfl_sync(full_mask, my_score, k);
    const float denominator = sum + 1e-20F;
    if (lane < top_k) {
        ids[std::size_t{r} * top_k + lane] = my_id;
        weights[std::size_t{r} * top_k + lane] = (top_k > 1U ? my_score / denominator : my_score) * route_scale;
    }
}

struct RouterArgs {
    const float* x;
    std::uint32_t x_stride, rows, experts, hidden;
    const float* w;
    float* scores;
    const float* bias;
    const float* bias_image;
    const std::uint8_t* image_rows;
    std::uint32_t top_k;
    float route_scale;
    std::uint32_t* ids;
    float* weights;
    std::uint32_t* counter;  // one word, zero between launches
    unsigned long long* stamps;  // diagnostics: [block][8] globaltimer at start / row loaded / scores / select done /
                                 // finisher past the arrival counter
};
__device__ __forceinline__ unsigned long long gtime() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// PDL (set_router_v2_pdl): the PDL = false instantiations are the kernels as before (same machine code)
template <int RR, int FORM, unsigned FixedExperts, bool PDL = false>
__global__ void __launch_bounds__(kWarpsPerBlock * 32) router_v2_kernel(RouterArgs a) {
    constexpr unsigned PerLane = FixedExperts ? FixedExperts / 32U : kMaxExpertsPerLane;
    const unsigned experts = FixedExperts ? FixedExperts : a.experts;
    constexpr bool kPre = FORM == 2 && RR <= static_cast<int>(kWarpsPerBlock);
    extern __shared__ __align__(16) float rowbuf[];  // [kWarpsPerBlock][hidden]
    __shared__ bool last;
    const std::uint32_t warp = threadIdx.x / 32U, lane = threadIdx.x & 31U, e = blockIdx.x * kWarpsPerBlock + warp;
    // no early PDL trigger: a dependent GEMV launched at this kernel's entry sat resident beside it and slowed this
    // latency-bound kernel ~2x on the PRO; every CTA triggers implicitly when it exits
    float* row = rowbuf + std::size_t{warp} * a.hidden;
    if (a.stamps && threadIdx.x == 0) a.stamps[blockIdx.x * 8U] = gtime();
    float bpre[PerLane];
    if (e < experts) {
        const float* src = a.w + std::size_t{e} * a.hidden;
        for (std::uint32_t i = lane; i < a.hidden / 4U; i += 32U) cp_async16(row + 4U * i, src + 4U * i);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    // PDL: the constant weight rows above stream while the predecessor (the norm that writes x) drains; every thread
    // waits here before anything else (x, image flags, scores, the counter)
    if constexpr (PDL) (void)::strix::cuda_core::pdl_wait();
    if constexpr (kPre) {  // row `warp`'s bias for the finisher and the x rows into L1, while the weight rows are in flight
        for (std::uint32_t i = 32U * threadIdx.x; i < a.hidden; i += 32U * blockDim.x)  // one 128-byte line per thread
#pragma unroll
            for (int r = 0; r < RR; ++r) asm volatile("prefetch.global.L1 [%0];" ::"l"(a.x + std::size_t(r) * a.x_stride + i));
        const bool mine = static_cast<int>(warp) < RR;
        const float* b = mine && a.image_rows && a.image_rows[warp] ? a.bias_image : a.bias;
#pragma unroll
        for (std::uint32_t t = 0; t < PerLane; ++t) {
            const std::uint32_t x = lane + 32U * t;
            bpre[t] = mine && x < experts ? __ldg(b + x) : 0.0F;
        }
    }
    if (e < experts) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncwarp();
        if (a.stamps && threadIdx.x == 0) a.stamps[blockIdx.x * 8U + 1U] = gtime();
        float acc[RR];
#pragma unroll
        for (int r = 0; r < RR; ++r) acc[r] = 0.0F;
        // steps of 8 elements of the lane's class: every load of a step issued before its products (hidden % 256 == 0),
        // the products then added in ascending element order
        for (std::uint32_t i0 = 0; i0 < a.hidden; i0 += 256U) {
            float wv[8], xv[RR][8];
#pragma unroll
            for (int k = 0; k < 8; ++k) wv[k] = row[i0 + 32U * k + lane];
#pragma unroll
            for (int r = 0; r < RR; ++r)
#pragma unroll
                for (int k = 0; k < 8; ++k) xv[r][k] = __ldg(a.x + std::size_t(r) * a.x_stride + i0 + 32U * k + lane);
#pragma unroll
            for (int k = 0; k < 8; ++k)
#pragma unroll
                for (int r = 0; r < RR; ++r) acc[r] = acc[r] + wv[k] * xv[r][k];
        }
#pragma unroll
        for (int r = 0; r < RR; ++r) {
            const float z = detail::butterfly(acc[r]);
            if (lane == 0) a.scores[std::size_t(r) * experts + e] = router_score(z);
        }
    }
    if (a.stamps && threadIdx.x == 0) a.stamps[blockIdx.x * 8U + 2U] = gtime();
    // publication: every score store, then the arrival; the last block selects
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const std::uint32_t old = atomicAdd(a.counter, 1U);
        last = old + 1U == gridDim.x;
        if (last) *a.counter = 0U;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (a.stamps && threadIdx.x == 0) a.stamps[blockIdx.x * 8U + 4U] = gtime();
    for (std::uint32_t r = warp; r < static_cast<std::uint32_t>(RR); r += kWarpsPerBlock)
        select_row<kPre>(r, a.scores, experts, a.bias, a.bias_image, a.image_rows, a.top_k, a.route_scale, a.ids, a.weights, bpre,
                         rowbuf + warp * experts);
    __syncthreads();
    if (a.stamps && threadIdx.x == 0) a.stamps[blockIdx.x * 8U + 3U] = gtime();
}

}  // namespace

bool router_v2_supported(const RouterView& v) noexcept {
    return !v.band && v.rows >= 1U && v.rows <= 8U && v.weight.rows > 0U && v.weight.rows <= 32U * kMaxExpertsPerLane && v.weight.width % 256U == 0U &&
           v.weight.width <= kMaxHidden && v.top_k > 0U && v.top_k <= 32U && v.top_k <= v.weight.rows &&
           reinterpret_cast<std::uintptr_t>(v.weight.data) % 16U == 0U;
}

unsigned long long* g_router_v2_stamps = nullptr;
void set_router_v2_stamps(unsigned long long* stamps) { g_router_v2_stamps = stamps; }
int g_router_v2_form = 0;
void set_router_v2_form(int form) { g_router_v2_form = form; }
bool g_router_v2_pdl = false;
void set_router_v2_pdl(bool on) { g_router_v2_pdl = on; }

void enqueue_router_v2(const RouterView& v, std::uint32_t* counter, cudaStream_t stream, bool allow_pdl) {
    require(router_v2_supported(v) && counter && v.scores && v.ids && v.weights && v.bias && (!v.image_rows || v.bias_image),
            "router v2 geometry");
    const std::uint32_t experts = v.weight.rows, hidden = v.weight.width;
    const RouterArgs a{v.x, v.x_stride ? v.x_stride : hidden, v.rows, experts, hidden, v.weight.data, v.scores, v.bias, v.bias_image,
                       v.image_rows, v.top_k, v.route_scale, v.ids, v.weights, counter, g_router_v2_stamps};
    const std::size_t smem = std::size_t{kWarpsPerBlock} * std::max(hidden, experts) * sizeof(float);
    const unsigned blocks = (experts + kWarpsPerBlock - 1U) / kWarpsPerBlock;
    const bool pdl = allow_pdl && g_router_v2_pdl;
    auto go = [&](auto kernel) {
        STRIX_CUDA_CHECK(::strix::cuda_core::launch_smem::ensure_smem(reinterpret_cast<const void*>(kernel), smem));
        kernel<<<blocks, kWarpsPerBlock * 32U, smem, stream>>>(a);
    };
    auto go_pdl = [&](auto kernel) {  // the PDL instantiation with programmatic stream serialization
        STRIX_CUDA_CHECK(::strix::cuda_core::launch_smem::ensure_smem(reinterpret_cast<const void*>(kernel), smem));
        STRIX_CUDA_CHECK(::strix::cuda_core::launch_pdl_smem(kernel, dim3(blocks), dim3(kWarpsPerBlock * 32U), smem, stream, a));
    };
    // Keep only the twelve live keys per lane for the released router.
    // The dynamic form still admits smaller, wider and partial-warp tables.
    auto dispatch = [&]<unsigned N>() {
        const bool f2 = g_router_v2_form == 2;
        switch (v.rows) {
        case 1: f2 ? go(router_v2_kernel<1, 2, N>) : go(router_v2_kernel<1, 0, N>); break;
        case 2: f2 ? go(router_v2_kernel<2, 2, N>) : go(router_v2_kernel<2, 0, N>); break;
        case 3: go(router_v2_kernel<3, 0, N>); break;
        case 4: go(router_v2_kernel<4, 0, N>); break;
        case 5: go(router_v2_kernel<5, 0, N>); break;
        case 6: go(router_v2_kernel<6, 0, N>); break;
        case 7: go(router_v2_kernel<7, 0, N>); break;
        default: go(router_v2_kernel<8, 0, N>); break;
        }
    };
    // PDL instantiations for the target's expert count only (any other table keeps the ordinary launch)
    auto dispatch_pdl = [&]() {
        constexpr unsigned N = kTargetExperts;
        const bool f2 = g_router_v2_form == 2;
        switch (v.rows) {
        case 1: f2 ? go_pdl(router_v2_kernel<1, 2, N, true>) : go_pdl(router_v2_kernel<1, 0, N, true>); break;
        case 2: f2 ? go_pdl(router_v2_kernel<2, 2, N, true>) : go_pdl(router_v2_kernel<2, 0, N, true>); break;
        case 3: go_pdl(router_v2_kernel<3, 0, N, true>); break;
        case 4: go_pdl(router_v2_kernel<4, 0, N, true>); break;
        case 5: go_pdl(router_v2_kernel<5, 0, N, true>); break;
        case 6: go_pdl(router_v2_kernel<6, 0, N, true>); break;
        case 7: go_pdl(router_v2_kernel<7, 0, N, true>); break;
        default: go_pdl(router_v2_kernel<8, 0, N, true>); break;
        }
    };
    if (pdl && experts == kTargetExperts) dispatch_pdl();
    else if (experts == kTargetExperts) dispatch.template operator()<kTargetExperts>();
    else dispatch.template operator()<0>();
    STRIX_CUDA_CHECK(cudaGetLastError());
}

}  // namespace strix::ds41::cuda
