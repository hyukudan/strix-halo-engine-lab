#pragma once

#if defined(__HIPCC__)
#include "attn_core/select.hpp"
#include "ops/norm/row_reduction.hpp"
#include "strix/attn/cache_rows.hpp"
#include "strix/attn/group_pool.hpp"
#include "strix/moe/route_policy.hpp"
#include "strix/numeric/bf16_bits.hpp"
#include "strix/numeric/declared.hpp"

namespace strix::attn_core {

// Selected latent attention and its compressed index for one decode row per cache slot.
// ---------------------------------------------------------------- append (R4 LayerNorm, cache writes, R12 pooling)
template <class Policy>
static __global__ __launch_bounds__(128) void dsa_store_kernel(const typename Policy::Cache* slots, const unsigned* tpos, const float* latent,
                                                        typename Policy::Weights w, const float* key, const float* gs, unsigned* flag) {
    constexpr unsigned kIdxDim = Policy::index_dim, kKvLora = Policy::latent_dim, kKpool = Policy::pool;
    static_assert(kIdxDim == 128);
    __shared__ float s[128];
    const unsigned r = blockIdx.x, i = threadIdx.x;
    const typename Policy::Cache sl = slots[r];
    const unsigned t = tpos[r];
    const float k = key[static_cast<std::size_t>(r) * kIdxDim + i];
    const float mu = ops::norm::lds_halving_sum<128>(s, 0.0F + k) / static_cast<float>(kIdxDim);
    const float d = k - mu;
    const float var = ops::norm::lds_halving_sum<128>(s, __builtin_fmaf(d, d, 0.0F)) / static_cast<float>(kIdxDim);
    const float rr = numeric::declared_rsqrt(var + Policy::norm_epsilon);
    const std::uint16_t kb = attn::cache_rows::encode((d * rr) * numeric::f16_to_float(w.k_norm_w[i]) + numeric::f16_to_float(w.k_norm_b[i]));
    const std::uint16_t gb = attn::cache_rows::encode(gs[static_cast<std::size_t>(r) * kIdxDim + i]);
    if (!attn::cache_rows::finite(kb) || !attn::cache_rows::finite(gb)) atomicOr(flag, 1U);
    sl.ikey[static_cast<std::size_t>(t) * kIdxDim + i] = kb;
    sl.igate[static_cast<std::size_t>(t) * kIdxDim + i] = gb;
    for (unsigned l = i; l < kKvLora; l += 128) {
        const std::uint16_t lb = attn::cache_rows::encode(latent[static_cast<std::size_t>(r) * kKvLora + l]);
        if (!attn::cache_rows::finite(lb)) atomicOr(flag, 1U);
        sl.latent[static_cast<std::size_t>(t) * kKvLora + l] = lb;
    }
    __syncthreads();
    if ((t + 1) % kKpool == 0) {  // A complete group can now be pooled.
        const unsigned t0 = t + 1 - kKpool;
        const std::size_t offset = static_cast<std::size_t>(t0) * kIdxDim;
        const float K = attn::group_pool::gated_bf16_channel<kKpool>(
            sl.ikey + offset, sl.igate + offset, w.ape, i, kIdxDim, attn::group_pool::Fn<numeric::declared_exp>{});
        if (!attn::cache_rows::finite(K)) atomicOr(flag, 1U);
        sl.pooled[static_cast<std::size_t>(t / kKpool) * kIdxDim + i] = K;
    }
}

// ---------------------------------------------------------------- scores (R11)
template <unsigned Threads>
static __global__ void scale_index_weights_kernel(float* v, unsigned n, float c) {
    const unsigned i = blockIdx.x * Threads + threadIdx.x;
    if (i < n) v[i] = v[i] * c;
}
template <class Policy>
static __global__ void idx_score_kernel(const float* pooled, unsigned P, const float* qI, const float* wh, float* score,
                                 std::uint32_t* keys) {
    constexpr unsigned kIdxDim = Policy::index_dim;
    const unsigned p = blockIdx.x * 256 + threadIdx.x;
    if (p >= P) return;
    const float* K = pooled + static_cast<std::size_t>(p) * kIdxDim;
    namespace gi = attn::group_indexer;
    constexpr gi::Shape shape{Policy::pool, Policy::index_heads, kIdxDim, Policy::max_pools,
                              gi::Pooling::GatedSoftmax, gi::OwnGroup::CompleteOnly, gi::ScoreScale::InsideRelu};
    const float acc = attn::group_indexer::score_group(shape, qI, K, wh, Policy::score_scale);
    score[p] = acc;
    keys[p] = moe::route_ordered_key(acc);
}
template <class Policy>
static __global__ void idx_score_scaled_kernel(const float* pooled, unsigned P, const float* qI, const float* wh,
                                               float wh_scale, float* score, std::uint32_t* keys) {
    constexpr unsigned kIdxDim = Policy::index_dim;
    constexpr unsigned kIdxHeads = Policy::index_heads;
    __shared__ float wh_s[kIdxHeads];
    for (unsigned h = threadIdx.x; h < kIdxHeads; h += blockDim.x) wh_s[h] = wh[h] * wh_scale;
    __syncthreads();
    const unsigned p = blockIdx.x * 256 + threadIdx.x;
    if (p >= P) return;
    const float* K = pooled + static_cast<std::size_t>(p) * kIdxDim;
    namespace gi = attn::group_indexer;
    constexpr gi::Shape shape{Policy::pool, kIdxHeads, kIdxDim, Policy::max_pools,
                              gi::Pooling::GatedSoftmax, gi::OwnGroup::CompleteOnly, gi::ScoreScale::InsideRelu};
    const float acc = attn::group_indexer::score_group(shape, qI, K, wh_s, Policy::score_scale);
    score[p] = acc;
    keys[p] = moe::route_ordered_key(acc);
}

// ---------------------------------------------------------------- exact top-k (R5) + canonical token list (section 1.4)
// One block of 1024 threads. Radix select on the 32-bit ordered keys finds the k-th largest key K*; selected = key > K*
// plus the lowest-index pools with key == K* to fill k. Output in ascending pool order by an ordered block scan.
template <class Policy>
static __global__ __launch_bounds__(1024) void idx_select_kernel(const std::uint32_t* keys, unsigned P, unsigned t,
                                                          std::uint32_t* tokens, std::uint32_t* n_out) {
    __shared__ unsigned hist[256];
    __shared__ unsigned sh_prefix, sh_mask, sh_remaining, sh_carry_eq, sh_carry_out;
    __shared__ unsigned scan_eq[1024], scan_sel[1024];
    const unsigned l = threadIdx.x;
    const unsigned k = P < Policy::max_pools ? P : Policy::max_pools;
    select::select_row<select::ChunkPolicy<Policy::pool, true>>(
        keys, P, t, k, l, tokens, n_out,
        select::ChunkStorage{hist, sh_prefix, sh_mask, sh_remaining, sh_carry_eq, sh_carry_out, scan_eq, scan_sel});
}

// ---------------------------------------------------------------- MLA (R13)
template <class Policy>
static __global__ void mla_absorb_kernel(const float* q, const std::uint16_t* kv_b, unsigned heads, float* qt) {
    constexpr unsigned kKvLora = Policy::latent_dim, kMlaDim = Policy::head_dim;
    const unsigned l = blockIdx.x * 256 + threadIdx.x, h = blockIdx.y;
    if (l >= kKvLora || h >= heads) return;
    float acc = 0.0F;
    for (unsigned d = 0; d < kMlaDim; ++d)
        acc = __builtin_fmaf(q[h * kMlaDim + d], numeric::f16_to_float(kv_b[static_cast<std::size_t>(h * 2 * kMlaDim + d) * kKvLora + l]), acc);
    qt[h * kKvLora + l] = acc;
}

template <class Policy>
static __global__ __launch_bounds__(256) void mla_attn_kernel(typename Policy::Cache sl, const std::uint32_t* tokens, const std::uint32_t* n_ptr,
                                                       const float* qt, const std::uint16_t* kv_b, float* o) {
    constexpr unsigned kKvLora = Policy::latent_dim, kMlaDim = Policy::head_dim;
    static_assert(kMlaDim == 256);
    __shared__ float e[Policy::max_pools * Policy::pool + Policy::pool - 1];
    __shared__ float s[256];
    __shared__ float ob[kKvLora];
    const unsigned h = blockIdx.x, l = threadIdx.x, n = *n_ptr;
    const float* q = qt + h * kKvLora;
    float mx = -__builtin_huge_valf();
    for (unsigned t = l; t < n; t += 256) {
        const std::uint16_t* lat = sl.latent + static_cast<std::size_t>(tokens[t]) * kKvLora;
        float acc = 0.0F;
        for (unsigned i = 0; i < kKvLora; ++i) acc = __builtin_fmaf(q[i], numeric::bf16_bits::bf16_to_float(lat[i]), acc);
        e[t] = acc * Policy::attention_scale;
        mx = e[t] > mx ? e[t] : mx;
    }
    s[l] = mx;  // max tree (exact in any order)
    __syncthreads();
    for (unsigned hh = 128; hh > 0; hh >>= 1U) {
        if (l < hh) s[l] = s[l + hh] > s[l] ? s[l + hh] : s[l];
        __syncthreads();
    }
    const float m = s[0];
    __syncthreads();
    float a = 0.0F;
    for (unsigned t = l; t < n; t += 256) {
        e[t] = numeric::declared_exp(e[t] - m);
        a = a + e[t];
    }
    const float sum = ops::norm::lds_halving_sum<256>(s, a);
    for (unsigned t = l; t < n; t += 256) e[t] = e[t] / sum;
    __syncthreads();
    for (unsigned li = 0; li < kKvLora; ++li) {  // o-bar: lane-strided fmaf over tokens, then the tree
        float b = 0.0F;
        for (unsigned t = l; t < n; t += 256)
            b = __builtin_fmaf(e[t], numeric::bf16_bits::bf16_to_float(sl.latent[static_cast<std::size_t>(tokens[t]) * kKvLora + li]), b);
        const float v = ops::norm::lds_halving_sum<256>(s, b);
        if (l == 0) ob[li] = v;
    }
    __syncthreads();
    const unsigned d = l;  // 256 lanes = 256 output dims
    float acc = 0.0F;
    for (unsigned i = 0; i < kKvLora; ++i)
        acc = __builtin_fmaf(ob[i], numeric::f16_to_float(kv_b[static_cast<std::size_t>(h * 2 * kMlaDim + kMlaDim + d) * kKvLora + i]), acc);
    o[h * kMlaDim + d] = acc;
}

}  // namespace strix::attn_core
#endif
