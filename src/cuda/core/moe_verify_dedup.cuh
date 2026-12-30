#pragma once
// Shared device-side expert deduplication kernels for batched MTP verify (BM = 2..4).
// When multiple verify rows route to the same expert on a layer, the expert's
// TierStream slot lookup, weight read, and dequantization are performed once
// across all sharing slots while preserving exact per-slot accumulation order.
//
// Zero host synchronization: safe to capture and replay inside CUDA Graphs.
#if !defined(__HIPCC__)

#include "common.cuh"

#include <cuda_runtime.h>

#include <cassert>
#include <cstddef>
#include <cstdint>

namespace strix::cuda_core::moe_verify_dedup {

// Device-side deduplicated expert group for MTP verify (BM = 2..4, n_slots <= 64).
struct __align__(16) VerifyExpertGroup {
    unsigned eid;
    unsigned count;   // 0 = unused trailing group, 1..4 = active slots sharing `eid`
    unsigned slot[4]; // flat slot_k = tok * kTopK + k
};

// Groups `n_slots` (<= 64) routed expert IDs into unique expert entries on the
// device with zero host sync (CUDA Graph capture safe). Deterministic order
// matches first appearance in `routed_ids`.
template <unsigned kTopK>
__global__ void build_verify_expert_groups_kernel(const unsigned *__restrict__ routed_ids,
                                                    unsigned n_slots,
                                                    VerifyExpertGroup *__restrict__ groups) {
    static_assert(kTopK <= 16U, "build_verify_expert_groups_kernel expects kTopK <= 16");
    constexpr unsigned kMaxSlots = 64U;
    if (n_slots > kMaxSlots) {
        assert(false && "build_verify_expert_groups_kernel requires n_slots <= 64");
        return;
    }
    __shared__ unsigned s_ids[kMaxSlots];
    __shared__ unsigned s_warp_cnt[2];

    const unsigned tid = threadIdx.x; // 0..63
    const unsigned eid = (tid < n_slots) ? __ldg(routed_ids + tid) : 0xffffffffU;
    s_ids[tid] = eid;
    __syncthreads();

    // Start a new group at every 4th duplicate (prior % 4 == 0) so no slot is ever
    // dropped even if NaN logits emit the same expert more than 4 times. Total groups <= n_slots.
    bool is_group_head = false;
    if (tid < n_slots) {
        unsigned prior = 0U;
        for (unsigned j = 0U; j < tid; ++j) {
            if (s_ids[j] == eid)
                ++prior;
        }
        is_group_head = ((prior & 3U) == 0U);
    }
    const unsigned wid = tid >> 5;
    const unsigned lane = tid & 31U;
    const unsigned mask = __ballot_sync(0xffffffffU, is_group_head);
    if (lane == 0U)
        s_warp_cnt[wid] = __popc(mask);
    __syncthreads();

    const unsigned total_groups = s_warp_cnt[0] + s_warp_cnt[1];
    if (is_group_head) {
        const unsigned g_idx = (wid ? s_warp_cnt[0] : 0U) + __popc(mask & ((1U << lane) - 1U));
        VerifyExpertGroup grp{};
        grp.eid = eid;
        unsigned cnt = 0U;
        for (unsigned j = tid; j < n_slots && cnt < 4U; ++j) {
            if (s_ids[j] == eid)
                grp.slot[cnt++] = j;
        }
        grp.count = cnt;
        groups[g_idx] = grp;
    }
    if (tid < n_slots && tid >= total_groups) {
        VerifyExpertGroup empty{};
        empty.count = 0U;
        groups[tid] = empty;
    }
}

// Deduplicated batched routed MXFP4+E8M0 W1 for verify (BM = 2..4):
// `Traits` provides:
//   - static __device__ int64_t slot(const ViewT &, int gated_layer, int32_t unit)
//   - static __device__ float e2m1_2x(std::uint32_t nib)
//   - static __device__ float e8m0(std::uint8_t e)
//   - static __device__ float apply_act(float v, float clamp)
//   - static constexpr std::size_t kW1WOff, kW1SOff
template <class Traits, class ViewT, unsigned kLatent, unsigned kHidden, unsigned kTopK>
__global__ void mxfp4_w1_routed_ts_dedup_kernel(ViewT view,
                                                int gated_layer,
                                                const VerifyExpertGroup *__restrict__ groups,
                                                const float *__restrict__ z,
                                                float *__restrict__ act_slots,
                                                float clamp) {
    __shared__ VerifyExpertGroup s_grp;
    __shared__ int64_t s_ts_slot;
    __shared__ float4 s_z4[4][kLatent >> 2]; // 24 KiB for kLatent == 1536
    if (threadIdx.x == 0U) {
        s_grp = groups[blockIdx.y];
        s_ts_slot = (s_grp.count > 0U) ? Traits::slot(view, gated_layer, int32_t(s_grp.eid)) : -1;
    }
    __syncthreads();
    const unsigned cnt = s_grp.count;
    if (cnt == 0U) return;
    const int64_t ts_slot = s_ts_slot;
    if (ts_slot < 0) return;

    for (unsigned c = 0U; c < cnt; ++c) {
        const unsigned tok = s_grp.slot[c] / kTopK;
        const float4 *z4_in = reinterpret_cast<const float4 *>(z + std::size_t(tok) * kLatent);
        for (unsigned i = threadIdx.x; i < (kLatent >> 2); i += blockDim.x)
            s_z4[c][i] = __ldg(z4_in + i);
    }
    __syncthreads();

    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * 8U + wid;
    if (r >= kHidden) return;

    const auto part = view.parts[0];
    const std::uint8_t *base = static_cast<const std::uint8_t *>(part.base) + std::size_t(ts_slot) * part.stride;
    constexpr unsigned n_grp = kLatent >> 5;
    const uint4 *w4 = reinterpret_cast<const uint4 *>(base + Traits::kW1WOff + std::size_t(r) * (kLatent >> 1));
    const std::uint8_t *s_row = base + Traits::kW1SOff + std::size_t(r) * n_grp;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned g = lane; g < n_grp; g += 32U) {
        const uint4 wv = __ldg(w4 + g);
        const float sc = 0.5f * Traits::e8m0(__ldg(s_row + g));
        const unsigned xb = g << 3;
        float part_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        auto dot_u32 = [&](std::uint32_t u, unsigned off) {
            const float d0 = Traits::e2m1_2x(u);
            const float d1 = Traits::e2m1_2x(u >> 4);
            const float d2 = Traits::e2m1_2x(u >> 8);
            const float d3 = Traits::e2m1_2x(u >> 12);
            const float d4 = Traits::e2m1_2x(u >> 16);
            const float d5 = Traits::e2m1_2x(u >> 20);
            const float d6 = Traits::e2m1_2x(u >> 24);
            const float d7 = Traits::e2m1_2x(u >> 28);
            for (unsigned c = 0U; c < cnt; ++c) {
                const float4 a = s_z4[c][xb + off];
                const float4 b = s_z4[c][xb + off + 1U];
                float ps = part_sum[c];
                ps = fmaf(d0, a.x, ps);
                ps = fmaf(d1, a.y, ps);
                ps = fmaf(d2, a.z, ps);
                ps = fmaf(d3, a.w, ps);
                ps = fmaf(d4, b.x, ps);
                ps = fmaf(d5, b.y, ps);
                ps = fmaf(d6, b.z, ps);
                ps = fmaf(d7, b.w, ps);
                part_sum[c] = ps;
            }
        };
        dot_u32(wv.x, 0U);
        dot_u32(wv.y, 2U);
        dot_u32(wv.z, 4U);
        dot_u32(wv.w, 6U);
        for (unsigned c = 0U; c < cnt; ++c)
            acc[c] = fmaf(part_sum[c], sc, acc[c]);
    }
    for (unsigned c = 0U; c < cnt; ++c) {
        const float sum = ::strix::cuda_core::warp_sum_xor(acc[c]);
        if (lane == 0U)
            act_slots[std::size_t(s_grp.slot[c]) * kHidden + r] = Traits::apply_act(sum, clamp);
    }
}

// Deduplicated batched routed MXFP4+E8M0 W2 for verify (BM = 2..4).
template <class Traits, class ViewT, unsigned kLatent, unsigned kHidden>
__global__ void mxfp4_w2_routed_ts_dedup_kernel(ViewT view,
                                                int gated_layer,
                                                const VerifyExpertGroup *__restrict__ groups,
                                                const float *__restrict__ act_slots,
                                                float *__restrict__ y_slots) {
    __shared__ VerifyExpertGroup s_grp;
    __shared__ int64_t s_ts_slot;
    if (threadIdx.x == 0U) {
        s_grp = groups[blockIdx.y];
        s_ts_slot = (s_grp.count > 0U) ? Traits::slot(view, gated_layer, int32_t(s_grp.eid)) : -1;
    }
    __syncthreads();
    const unsigned cnt = s_grp.count;
    if (cnt == 0U) return;
    const int64_t ts_slot = s_ts_slot;
    if (ts_slot < 0) return;

    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * 8U + wid;
    if (r >= kLatent) return;

    const auto part = view.parts[0];
    const std::uint8_t *base = static_cast<const std::uint8_t *>(part.base) + std::size_t(ts_slot) * part.stride;
    constexpr unsigned n_grp = kHidden >> 5;
    const uint4 *w4 = reinterpret_cast<const uint4 *>(base + Traits::kW2WOff + std::size_t(r) * (kHidden >> 1));
    const std::uint8_t *s_row = base + Traits::kW2SOff + std::size_t(r) * n_grp;
    const float4 *x4[4]{};
    for (unsigned c = 0U; c < cnt; ++c)
        x4[c] = reinterpret_cast<const float4 *>(act_slots + std::size_t(s_grp.slot[c]) * kHidden);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned g = lane; g < n_grp; g += 32U) {
        const uint4 wv = __ldg(w4 + g);
        const float sc = 0.5f * Traits::e8m0(__ldg(s_row + g));
        const unsigned xb = g << 3;
        float part_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        auto dot_u32 = [&](std::uint32_t u, unsigned off) {
            const float d0 = Traits::e2m1_2x(u);
            const float d1 = Traits::e2m1_2x(u >> 4);
            const float d2 = Traits::e2m1_2x(u >> 8);
            const float d3 = Traits::e2m1_2x(u >> 12);
            const float d4 = Traits::e2m1_2x(u >> 16);
            const float d5 = Traits::e2m1_2x(u >> 20);
            const float d6 = Traits::e2m1_2x(u >> 24);
            const float d7 = Traits::e2m1_2x(u >> 28);
            for (unsigned c = 0U; c < cnt; ++c) {
                const float4 a = __ldg(x4[c] + xb + off);
                const float4 b = __ldg(x4[c] + xb + off + 1U);
                float ps = part_sum[c];
                ps = fmaf(d0, a.x, ps);
                ps = fmaf(d1, a.y, ps);
                ps = fmaf(d2, a.z, ps);
                ps = fmaf(d3, a.w, ps);
                ps = fmaf(d4, b.x, ps);
                ps = fmaf(d5, b.y, ps);
                ps = fmaf(d6, b.z, ps);
                ps = fmaf(d7, b.w, ps);
                part_sum[c] = ps;
            }
        };
        dot_u32(wv.x, 0U);
        dot_u32(wv.y, 2U);
        dot_u32(wv.z, 4U);
        dot_u32(wv.w, 6U);
        for (unsigned c = 0U; c < cnt; ++c)
            acc[c] = fmaf(part_sum[c], sc, acc[c]);
    }
    for (unsigned c = 0U; c < cnt; ++c) {
        const float sum = ::strix::cuda_core::warp_sum_xor(acc[c]);
        if (lane == 0U)
            y_slots[std::size_t(s_grp.slot[c]) * kLatent + r] = sum;
    }
}

// Deduplicated batched routed rot-lut W1 for verify (BM = 2..4).
template <class Ops, class Traits, class ViewT,
          unsigned kLatent, unsigned kHidden, unsigned kTopK,
          unsigned kW1Groups, unsigned kW1Lanes, unsigned kW1PanelRows,
          unsigned kW1Panels, unsigned kW1KSteps>
__global__ __launch_bounds__(128) void rot_lut_w1_routed_ts_dedup_kernel(
    ViewT view,
    int gated_layer,
    const VerifyExpertGroup *__restrict__ groups,
    const std::int8_t *__restrict__ z_codes,
    const float *__restrict__ z_steps,
    float *__restrict__ act_slots,
    float clamp) {
    using Format = typename Ops::Format;
    constexpr unsigned kTileBytes = Format::kTileBytes;
    constexpr unsigned kZVecs = kLatent / 16U;
    __shared__ VerifyExpertGroup s_grp;
    __shared__ int64_t s_ts_slot;
    __shared__ uint4 s_z_codes[4][kZVecs];
    __shared__ float s_z_steps[4][kW1Groups];

    if (threadIdx.x == 0U) {
        s_grp = groups[blockIdx.y];
        s_ts_slot = (s_grp.count > 0U) ? Traits::slot(view, gated_layer, int32_t(s_grp.eid)) : -1;
    }
    __syncthreads();
    const unsigned cnt = s_grp.count;
    if (cnt == 0U) return;
    const int64_t ts_slot = s_ts_slot;
    if (ts_slot < 0) return;

    for (unsigned c = 0U; c < cnt; ++c) {
        const unsigned tok = s_grp.slot[c] / kTopK;
        const uint4 *zc_in = reinterpret_cast<const uint4 *>(z_codes + std::size_t(tok) * kLatent);
        const float *zs_in = z_steps + std::size_t(tok) * kW1Groups;
        if (threadIdx.x < kZVecs) s_z_codes[c][threadIdx.x] = __ldg(zc_in + threadIdx.x);
        if (threadIdx.x < kW1Groups) s_z_steps[c][threadIdx.x] = __ldg(zs_in + threadIdx.x);
    }
    __syncthreads();

    const unsigned wid = threadIdx.x >> 5;
    const unsigned panel = blockIdx.x * 4U + wid;
    if (panel >= kW1Panels) return;

    const unsigned lane = threadIdx.x & 31U;
    const unsigned within = lane & (kW1Lanes - 1U);
    const unsigned row = panel * kW1PanelRows + (lane >> 3U);

    const auto part = view.parts[0];
    const std::uint8_t *base = static_cast<const std::uint8_t *>(part.base) + std::size_t(ts_slot) * part.stride;
    const std::size_t tile0 = std::size_t(panel) * (kW1KSteps * kTileBytes);
    const std::size_t tile_end = tile0 + std::size_t(kW1KSteps) * kTileBytes;

    typename Format::Words pref = Format::load_global(base + tile0, lane);
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (unsigned step = 0U; step < kW1KSteps; ++step) {
        const typename Format::Words cur = pref;
        const std::size_t next_off = tile0 + std::size_t(step + 1U) * kTileBytes;
        const std::size_t fetch_off = (next_off < tile_end) ? next_off : (tile_end - kTileBytes);
        if (step + 1U < kW1KSteps) pref = Format::load_global(base + fetch_off, lane);

        const unsigned g = step * kW1Lanes + within;
        const float sc = Ops::widen(Traits::half_bits(cur.f)) * Traits::kUnit;
        for (unsigned c = 0U; c < cnt; ++c) {
            const uint4 *qp = s_z_codes[c] + g * 4U;
            const uint4 q[4]{qp[0], qp[1], qp[2], qp[3]};
            const float x = s_z_steps[c][g];
            const int dot = Format::template dot_group<Ops>(cur, q);
            sum[c] = fmaf(static_cast<float>(dot), sc * x, sum[c]);
        }
    }
    for (unsigned c = 0U; c < cnt; ++c) {
        float s = sum[c];
        s += Ops::template peer<1>(s);
        s += Ops::template peer<2>(s);
        s += Ops::template peer<4>(s);
        if (within == 0U)
            act_slots[std::size_t(s_grp.slot[c]) * kHidden + row] = Traits::apply_act(s, clamp);
    }
}

// Deduplicated batched routed rot-lut W2 for verify (BM = 2..4).
template <class Ops, class Traits, class ViewT,
          unsigned kLatent, unsigned kHidden,
          unsigned kW2Groups, unsigned kW2Lanes, unsigned kW2PanelRows,
          unsigned kW2Panels, unsigned kW2KSteps>
__global__ __launch_bounds__(128) void rot_lut_w2_routed_ts_dedup_kernel(
    ViewT view,
    int gated_layer,
    std::size_t w2_offset,
    const VerifyExpertGroup *__restrict__ groups,
    const std::int8_t *__restrict__ h_codes,
    const float *__restrict__ h_steps,
    float *__restrict__ y_slots) {
    using Format = typename Ops::Format;
    constexpr unsigned kTileBytes = Format::kTileBytes;
    __shared__ VerifyExpertGroup s_grp;
    __shared__ int64_t s_ts_slot;

    if (threadIdx.x == 0U) {
        s_grp = groups[blockIdx.y];
        s_ts_slot = (s_grp.count > 0U) ? Traits::slot(view, gated_layer, int32_t(s_grp.eid)) : -1;
    }
    __syncthreads();
    const unsigned cnt = s_grp.count;
    if (cnt == 0U) return;
    const int64_t ts_slot = s_ts_slot;
    if (ts_slot < 0) return;

    const unsigned wid = threadIdx.x >> 5;
    const unsigned panel = blockIdx.x * 4U + wid;
    if (panel >= kW2Panels) return;

    const unsigned lane = threadIdx.x & 31U;
    const unsigned within = lane & (kW2Lanes - 1U);
    const unsigned row = panel * kW2PanelRows + (lane >> 4U);

    const auto part = (view.n_parts >= 2U) ? view.parts[1] : view.parts[0];
    const std::size_t w2_off = (view.n_parts >= 2U) ? 0U : w2_offset;
    const std::uint8_t *base = static_cast<const std::uint8_t *>(part.base) + std::size_t(ts_slot) * part.stride + w2_off;
    const std::size_t tile0 = std::size_t(panel) * (kW2KSteps * kTileBytes);
    const std::size_t tile_end = tile0 + std::size_t(kW2KSteps) * kTileBytes;
    const uint4 *h_c[4]{};
    const float *h_s[4]{};
    for (unsigned c = 0U; c < cnt; ++c) {
        const std::size_t sk = s_grp.slot[c];
        h_c[c] = reinterpret_cast<const uint4 *>(h_codes + sk * kHidden);
        h_s[c] = h_steps + sk * kW2Groups;
    }

    typename Format::Words pref = Format::load_global(base + tile0, lane);
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (unsigned step = 0U; step < kW2KSteps; ++step) {
        const typename Format::Words cur = pref;
        const std::size_t next_off = tile0 + std::size_t(step + 1U) * kTileBytes;
        const std::size_t fetch_off = (next_off < tile_end) ? next_off : (tile_end - kTileBytes);
        if (step + 1U < kW2KSteps) pref = Format::load_global(base + fetch_off, lane);

        const unsigned g = step * kW2Lanes + within;
        const float sc = Ops::widen(Traits::half_bits(cur.f)) * Traits::kUnit;
        for (unsigned c = 0U; c < cnt; ++c) {
            const uint4 *qp = h_c[c] + g * 4U;
            const uint4 q[4]{__ldg(qp), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3)};
            const float x = __ldg(h_s[c] + g);
            const int dot = Format::template dot_group<Ops>(cur, q);
            sum[c] = fmaf(static_cast<float>(dot), sc * x, sum[c]);
        }
    }
    for (unsigned c = 0U; c < cnt; ++c) {
        float s = sum[c];
        s += Ops::template peer<1>(s);
        s += Ops::template peer<2>(s);
        s += Ops::template peer<4>(s);
        s += Ops::template peer<8>(s);
        if (within == 0U)
            y_slots[std::size_t(s_grp.slot[c]) * kLatent + row] = s;
    }
}

} // namespace strix::cuda_core::moe_verify_dedup
#endif // !defined(__HIPCC__)
