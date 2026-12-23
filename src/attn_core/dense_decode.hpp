#pragma once
// Shared dense decode attention (rows 1..16 per window, GQA any group, BF16 KV cache, FP32 math).
// Two kernels; every reduction has a fixed order independent of the row count, so row r of a window
// has the bits it has alone:
//   prep    per-head RMSNorm ((x*rsqrt(mean+eps)) * gain) + NeoX partial RoPE of q and k, K/V -> BF16 cache
//   attend  per (row, q head) pair: 8 waves take positions w, w+8, ... with an online softmax, the waves merge in
//           wave order; optional sigmoid output gate; causal (row r sees keys 0..pos0+r). One block walks the K/V
//           of a kv head once for P pairs (strix/attn_row_share.hpp plan); per pair the arithmetic is the P = 1 form's.
// Optional learned sink (Sink = true, the main schedule only): a per-head F32 logit with a zero value; it seeds the wave
// merge as one more partial (m = sink, l = 1, acc = 0), the host's online softmax seeded with the sink. Sink = false
// is the unchanged incumbent code.
// Layouts: q_in [row][head][q_stride] (q at +0, gate at +Dim when q_stride == 2*Dim);
//          k_in/v_in [row][kv_head][Dim]; cache [position][kv_head][Dim] bf16.
// Home: shared (attn_core): no model names; Dim is a template parameter (256 instantiated by qwen35).
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <type_traits>
#include <hip/hip_runtime.h>
#include "attn_core/packed_row_read.hpp"
#include "strix/attn/decode_kv.hpp"
#include "core/wave_uniform.hpp"
#include "strix/attn_row_share.hpp"
#include "strix/env_flags.hpp"
#include "strix/numeric/declared.hpp"
#include "strix/session/slot_row_map.hpp"

namespace strix::attn_core::dense_decode {

inline constexpr unsigned max_rows = 16U;
inline constexpr unsigned waves = 8U;

struct Params {
    unsigned rows, heads, kv_heads, q_stride, rot_dim, pos0;
    float eps, scale;
    double theta;
    bool gated;
};

__device__ __forceinline__ std::uint16_t to_bf16(float x) {
    const auto u = __builtin_bit_cast(std::uint32_t, x);
    if ((u & 0x7fffffffU) > 0x7f800000U)
        return std::uint16_t((u >> 16U) | 0x40U);
    return std::uint16_t((u + 0x7fffU + ((u >> 16U) & 1U)) >> 16U);
}
__device__ __forceinline__ float from_bf16(std::uint32_t h) { return __builtin_bit_cast(float, h << 16U); }

// NeoX RoPE (cos, sin) of position pos, frequency index i < rot_dim / 2: the one expression of both prep forms.
__device__ __forceinline__ void rope_cs(const Params& p, unsigned pos, unsigned i, float& c, float& s) {
    const double ang = double(pos) * pow(p.theta, -2.0 * double(i) / double(p.rot_dim));
    c = float(cos(ang));
    s = float(sin(ang));
}
// rope[2 * (row * half + i) + {0, 1}] = rope_cs(pos0 + row, i) for the window's rows: evaluated once per (row, i) instead of
// once per (row, q/k head, lane) inside prep (FP64 pow/cos/sin; 56x fewer for 24 + 4 heads of Dim 256, rot_dim 64).
[[maybe_unused]] static __global__ void __launch_bounds__(256) rope_table_kernel(Params p, float* rope) {
    const unsigned half = p.rot_dim / 2U, idx = blockIdx.x * 256U + threadIdx.x;
    if (idx >= p.rows * half)
        return;
    float c, s;
    rope_cs(p, p.pos0 + idx / half, idx % half, c, s);
    rope[2U * idx] = c;
    rope[2U * idx + 1U] = s;
}

struct MropeAxisTable {
    std::uint8_t axis[32];
};

// Multi-axis RoPE table: selects the position axis per frequency pair from `map`.
[[maybe_unused]] static __global__ void __launch_bounds__(256) mrope_table_kernel(Params p,
                                                                                  const std::int64_t* positions,
                                                                                  std::uint32_t pos_extent,
                                                                                  MropeAxisTable map, float* rope) {
    const unsigned half = p.rot_dim / 2U;
    const unsigned idx = blockIdx.x * 256U + threadIdx.x;
    if (idx >= p.rows * half) return;
    const unsigned row = idx / half, pair = idx % half;
    const unsigned kv_pos = p.pos0 + row;
    const std::int64_t axis_pos = kv_pos < pos_extent ? positions[std::size_t(kv_pos) * 3U + map.axis[pair]] : kv_pos;
    float c, s;
    rope_cs(p, static_cast<unsigned>(axis_pos), pair, c, s);
    rope[2U * idx] = c;
    rope[2U * idx + 1U] = s;
}

// Map a logical position to a row. A block's payload can contain many
// layers and both K and V; plane selects the corresponding slice.
template <class T, unsigned BlockRows>
struct PagedCache {
    static_assert(BlockRows > 0 && (BlockRows & (BlockRows - 1U)) == 0);
    T* const* blocks;
    std::size_t plane;
};

template <class T>
__device__ __forceinline__ T* cache_row(T* cache, unsigned pos, std::size_t stride) {
    return cache + std::size_t(pos) * stride;
}

template <class T, unsigned BlockRows>
__device__ __forceinline__ T* cache_row(PagedCache<T, BlockRows> cache, unsigned pos, std::size_t stride) {
    return attn::decode_kv::pointer_page_row<BlockRows>(cache.blocks, cache.plane, pos, stride);
}

// Slot caches (launch_slots): the K or V plane of every group of a multi-slot batch behind ONE position space. Group g owns
// positions [g << shift, (g + 1) << shift) (1 << shift >= the slot capacity), so a kernel that knows a row's group addresses
// its slot's cache through the position alone. Linear: base[g] = the slot's plane; paged: blocks[g] = the slot's block table
// (PagedCache semantics, plane = element offset of the plane in a block).
template <class T>
struct SlotLinearCache {
    T* base[session::kRowMapRows];
    unsigned shift;
    SlotLinearCache<const T> as_const() const {
        SlotLinearCache<const T> c{};
        for (unsigned g = 0; g < session::kRowMapRows; ++g) c.base[g] = base[g];
        c.shift = shift;
        return c;
    }
};
template <class T, unsigned BlockRows>
struct SlotPagedCache {
    static_assert(BlockRows > 0 && (BlockRows & (BlockRows - 1U)) == 0);
    T* const* blocks[session::kRowMapRows];
    std::size_t plane;
    unsigned shift;
    SlotPagedCache<const T, BlockRows> as_const() const {
        SlotPagedCache<const T, BlockRows> c{};
        for (unsigned g = 0; g < session::kRowMapRows; ++g) c.blocks[g] = blocks[g];
        c.plane = plane;
        c.shift = shift;
        return c;
    }
};
template <class T>
__device__ __forceinline__ T* cache_row(SlotLinearCache<T> cache, unsigned pos, std::size_t stride) {
    return cache.base[pos >> cache.shift] + std::size_t(pos & ((1U << cache.shift) - 1U)) * stride;
}
template <class T, unsigned BlockRows>
__device__ __forceinline__ T* cache_row(SlotPagedCache<T, BlockRows> cache, unsigned pos, std::size_t stride) {
    const unsigned at = pos & ((1U << cache.shift) - 1U);
    return attn::decode_kv::pointer_page_row<BlockRows>(cache.blocks[pos >> cache.shift], cache.plane, at, stride);
}

// prep of one (row, head slot) block: row `row` of the window at position `pos` (RoPE), its K/V stored at cache position `at`.
// The prep body of the slot walk (the row's position and its group's cache range); the window prep_kernel below keeps its own body.
// grid (rows, heads + 2 * kv_heads): [0,heads) q, [heads, heads+kv) k, then v. block = Dim threads.
// Table = true: (cos, sin) from rope (rope_table_kernel of the same window), the same floats as the inline form.
template <unsigned Dim, bool Table, class Cache>
__device__ __forceinline__ void prep_block(const Params& p, unsigned row, unsigned pos, unsigned at, const float* q_in,
                                           const float* k_in, const float* v_in, const float* q_gain, const float* k_gain,
                                           float* q_out, Cache k_cache, Cache v_cache, const float* rope) {
    static_assert(Dim % 64U == 0U);
    __shared__ float red[Dim];
    __shared__ float vec[Dim];
    const unsigned slot = blockIdx.y, t = threadIdx.x;
    if (slot >= p.heads + p.kv_heads) {
        const unsigned kh = slot - p.heads - p.kv_heads;
        cache_row(v_cache, at,std::size_t(p.kv_heads) * Dim)[kh * Dim + t] = to_bf16(v_in[(std::size_t(row) * p.kv_heads + kh) * Dim + t]);
        return;
    }
    const bool is_q = slot < p.heads;
    const float x = is_q ? q_in[(std::size_t(row) * p.heads + slot) * p.q_stride + t]
                         : k_in[(std::size_t(row) * p.kv_heads + (slot - p.heads)) * Dim + t];
    red[t] = x * x;
    __syncthreads();
    for (unsigned s = Dim / 2U; s > 0U; s >>= 1U) {
        if (t < s)
            red[t] += red[t + s];
        __syncthreads();
    }
    const float r = 1.0F / sqrtf(red[0] / float(Dim) + p.eps);
    vec[t] = (x * r) * (is_q ? q_gain : k_gain)[t];
    __syncthreads();
    float y = vec[t];
    const unsigned half = p.rot_dim / 2U;
    if (t < p.rot_dim) {
        const unsigned i = t % half;
        float c, s;
        if constexpr (Table) {
            c = rope[2U * (row * half + i)];
            s = rope[2U * (row * half + i) + 1U];
        } else {
            rope_cs(p, pos, i, c, s);
        }
        y = t < half ? vec[t] * c - vec[t + half] * s : vec[t] * c + vec[t - half] * s;
    }
    if (is_q)
        q_out[(std::size_t(row) * p.heads + slot) * Dim + t] = y;
    else
        cache_row(k_cache, at, std::size_t(p.kv_heads) * Dim)[(slot - p.heads) * Dim + t] = to_bf16(y);
}
// The window prep keeps its own body (default-path machine code unchanged); prep_block above is the slot walk form.
template <unsigned Dim, bool Table = false, class Cache = std::uint16_t*>
__global__ void __launch_bounds__(Dim) prep_kernel(Params p, const float* q_in, const float* k_in, const float* v_in,
                                                   const float* q_gain, const float* k_gain, float* q_out,
                                                   Cache k_cache, Cache v_cache,
                                                   const float* rope = nullptr) {
    static_assert(Dim % 64U == 0U);
    __shared__ float red[Dim];
    __shared__ float vec[Dim];
    const unsigned row = blockIdx.x, slot = blockIdx.y, t = threadIdx.x;
    const unsigned pos = p.pos0 + row;
    if (slot >= p.heads + p.kv_heads) {
        const unsigned kh = slot - p.heads - p.kv_heads;
        cache_row(v_cache, pos, std::size_t(p.kv_heads) * Dim)[kh * Dim + t] = to_bf16(v_in[(std::size_t(row) * p.kv_heads + kh) * Dim + t]);
        return;
    }
    const bool is_q = slot < p.heads;
    const float x = is_q ? q_in[(std::size_t(row) * p.heads + slot) * p.q_stride + t]
                         : k_in[(std::size_t(row) * p.kv_heads + (slot - p.heads)) * Dim + t];
    red[t] = x * x;
    __syncthreads();
    for (unsigned s = Dim / 2U; s > 0U; s >>= 1U) {
        if (t < s)
            red[t] += red[t + s];
        __syncthreads();
    }
    const float r = 1.0F / sqrtf(red[0] / float(Dim) + p.eps);
    vec[t] = (x * r) * (is_q ? q_gain : k_gain)[t];
    __syncthreads();
    float y = vec[t];
    const unsigned half = p.rot_dim / 2U;
    if (t < p.rot_dim) {
        const unsigned i = t % half;
        float c, s;
        if constexpr (Table) {
            c = rope[2U * (row * half + i)];
            s = rope[2U * (row * half + i) + 1U];
        } else {
            rope_cs(p, pos, i, c, s);
        }
        y = t < half ? vec[t] * c - vec[t + half] * s : vec[t] * c + vec[t - half] * s;
    }
    if (is_q)
        q_out[(std::size_t(row) * p.heads + slot) * Dim + t] = y;
    else
        cache_row(k_cache, pos, std::size_t(p.kv_heads) * Dim)[(slot - p.heads) * Dim + t] = to_bf16(y);
}

// EXACT arithmetic of every attend form: main's source order with no contraction. The engine builds this header
// with -ffp-contract=off; `#pragma clang fp contract(off)` gives the same instructions under the HIP default
// (contraction that honours pragmas), so the bits do not depend on that flag. -ffp-contract=fast ignores pragmas: never build an EXACT
// includer with it. The only fused operation is the dot's explicit fmaf (in each kernel's walk).
// Per position, after the dot (one copy, used by both kernels; the loop over a lane's elements stays in the kernel,
// which keeps main's kernel instruction-identical to main): s = rnd(s * scale); the max and the exponent take that s;
// l = rnd(l * corr) + w; acc = rnd(acc * corr) + rnd(w * v). The wave merge is main's text in both kernels, each kernel
// body under the pragma (tests/dense_decode_exact_form_tests.py keeps the two copies byte-identical).
struct Step {
    float mn, corr, w;
};
// The exponential of the softmax (online weights, wave merge, sink term). ExpfMath is the library expf (every
// incumbent binding: the default of every kernel below); DeclaredExpMath is strix::numeric::declared_exp, the one
// definition host and device share, so a host reference that calls declared_exp reproduces the device bits.
struct ExpfMath {
    __device__ __forceinline__ static float exp(float x) { return expf(x); }
};
struct DeclaredExpMath {
    __device__ __forceinline__ static float exp(float x) {
#pragma clang fp contract(off)
        return numeric::declared_exp(x);
    }
};
template <class Math = ExpfMath>
__device__ __forceinline__ Step online_step(float s, float scale, float m, float& l, Math = Math()) {
#pragma clang fp contract(off)
    s *= scale;
    const float mn = fmaxf(m, s), corr = Math::exp(m - mn), w = Math::exp(s - mn);
    l = l * corr + w;
    return Step{mn, corr, w};
}
__device__ __forceinline__ float acc_step(float acc, float corr, float w, float v) {
#pragma clang fp contract(off)
    return acc * corr + w * v;
}

// Key list of the main schedule (`Keys` trait): which rows of the K/V row array a query at position t walks and in which
// logical order (the wave of logical key k is k % waves). last(t) is the inclusive last logical key, slot(t, k) the row of
// logical key k. LinearKeys is the incumbent (rows 0..t, slot == k): the kernels' machine code is what it was without the
// trait. attn_core/window_pool_keys.hpp is the sliding window + pooled rows list (host contract in the same header).
struct LinearKeys {
    __device__ __forceinline__ unsigned last(unsigned t) const { return t; }
    __device__ __forceinline__ unsigned slot(unsigned, unsigned k) const { return k; }
};

// The main schedule (main's kernel; per-position arithmetic in online_step / acc_step): grid (rows, heads), block =
// 32 * waves threads, one block walks the K/V prefix for one (row, q head). It is the off switch, the form for devices
// and heads shapes without a measured table and the table's (1, 1) choice. ctx [row][head][Dim].
// Packed rows can omit a suffix of BF16 +0. Keep Dim as the arithmetic width and visit every original term.
template <unsigned Dim, bool Sink = false, class Math = ExpfMath, class Keys = LinearKeys, unsigned CacheWidth = Dim,
          class Cache = const std::uint16_t*>
__global__ void __launch_bounds__(32U * waves) attend_main_kernel(Params p, const float* q_n, const float* q_in,
                                                             Cache k_cache, Cache v_cache,
                                                             float* ctx, const float* sinks = nullptr, Keys keys = Keys()) {
#pragma clang fp contract(off)  // the merge below is main's text; see online_step
    constexpr unsigned per_lane = Dim / 32U;
    static_assert(per_lane % 8U == 0U);
    static_assert(CacheWidth > 0U && CacheWidth <= Dim);
    static_assert(CacheWidth == Dim || CacheWidth % 8U == 0U);
    __shared__ float m_s[waves], l_s[waves];
    __shared__ float acc_s[waves][Dim];
    const unsigned row = blockIdx.x, head = blockIdx.y, wave = threadIdx.x / 32U, lane = threadIdx.x % 32U;
    const unsigned group = p.heads / p.kv_heads, kh = head / group;
    const unsigned last = p.pos0 + row;
    float q[per_lane];
    for (unsigned e = 0; e < per_lane; ++e)
        q[e] = q_n[(std::size_t(row) * p.heads + head) * Dim + lane * per_lane + e];
    float m = -INFINITY, l = 0.0F, acc[per_lane] = {};
    const unsigned top_key = keys.last(last);
    for (unsigned key = wave; key <= top_key; key += waves) {
        const unsigned pos = keys.slot(last, key);
        const std::size_t stride = std::size_t(p.kv_heads) * CacheWidth;
        const std::size_t at = std::size_t(kh) * CacheWidth;
        const unsigned column = lane * per_lane;
        [[maybe_unused]] const auto read = [&](Cache cache, unsigned d) {
            if constexpr (CacheWidth < Dim) {
                if (d >= CacheWidth) return 0.0F;
            }
            return from_bf16(cache_row(cache, pos, stride)[at + d]);
        };
        // Packed rows: eight columns per 16-byte load (packed_row_read.hpp), +0 past the width; the same terms in the same
        // order as the per-column read, which the equal-width form keeps (its machine code unchanged). One dot, one update.
        [[maybe_unused]] float kr[per_lane], vr[per_lane];
        const auto term = [&]([[maybe_unused]] Cache cache, [[maybe_unused]] const float (&packed)[per_lane], unsigned e) {
            if constexpr (CacheWidth < Dim) {
                return packed[e];
            } else {
                return read(cache, column + e);
            }
        };
        if constexpr (CacheWidth < Dim) {
            const auto* const k_at = cache_row(k_cache, pos, stride) + at;
            for (unsigned c = 0; c < per_lane; c += 8U) packed_row::load8<CacheWidth>(k_at, column + c, kr + c);
        }
        float s = 0.0F;
        for (unsigned e = 0; e < per_lane; ++e)
            s = __builtin_fmaf(q[e], term(k_cache, kr, e), s);
#pragma unroll
        for (unsigned o = 16U; o > 0U; o >>= 1U)
            s += __shfl_xor(s, int(o), 32);
        const Step st = online_step(s, p.scale, m, l, Math{});
        if constexpr (CacheWidth < Dim) {
            const auto* const v_at = cache_row(v_cache, pos, stride) + at;
            for (unsigned c = 0; c < per_lane; c += 8U) packed_row::load8<CacheWidth>(v_at, column + c, vr + c);
        }
        for (unsigned e = 0; e < per_lane; ++e)
            acc[e] = acc_step(acc[e], st.corr, st.w, term(v_cache, vr, e));
        m = st.mn;
    }
    for (unsigned e = 0; e < per_lane; ++e)
        acc_s[wave][lane * per_lane + e] = acc[e];
    if (lane == 0) {
        m_s[wave] = m;
        l_s[wave] = l;
    }
    __syncthreads();
    for (unsigned d = threadIdx.x; d < Dim; d += 32U * waves) {
        float M = -INFINITY;
        for (unsigned w = 0; w < waves; ++w)
            M = fmaxf(M, m_s[w]);
        if constexpr (Sink)
            M = fmaxf(M, sinks[head]);
        float L = 0.0F, O = 0.0F;
        if constexpr (Sink)
            L = Math::exp(sinks[head] - M);
        for (unsigned w = 0; w < waves; ++w) {
            const float f = m_s[w] == -INFINITY ? 0.0F : Math::exp(m_s[w] - M);
            L += l_s[w] * f;
            O += acc_s[w][d] * f;
        }
        float o = O / L;
        if (p.gated) {
            const float g = q_in[(std::size_t(row) * p.heads + head) * p.q_stride + Dim + d];
            o *= 1.0F / (1.0F + Math::exp(-g));
        }
        ctx[(std::size_t(row) * p.heads + head) * Dim + d] = o;
    }
}

// grid (blocks per kv head, kv_heads), block = 32 * waves threads; block b of kv head kh takes pairs j = b*P .. b*P+P-1
// (attn_row_share pair order: row = j / group, q head = kh * group + j % group). Each K/V position is loaded once per
// wave and applied to every pair whose row sees it; per pair: the same dot / butterfly / online-softmax sequence and
// the same wave-order merge as P = 1, so the bits do not depend on P. ctx [row][head][Dim].
// Keys / CacheWidth: the main schedule's traits (logical key k of the walk, cache row Keys::slot; packed rows read +0
// past CacheWidth). A key list differs per row, so a list walk needs the block's pairs in one row
// (attn_row_share::per_row_keys); LinearKeys and CacheWidth == Dim are the incumbent form, text unchanged.
template <unsigned Dim, unsigned P = 1U, unsigned U = 1U, bool Sink = false, class Math = ExpfMath,
          class Cache = const std::uint16_t*, class Keys = LinearKeys, unsigned CacheWidth = Dim>
__global__ void __launch_bounds__(32U * waves) attend_kernel(Params p, const float* q_n, const float* q_in,
                                                             Cache k_cache, Cache v_cache,
                                                             float* ctx, const float* sinks = nullptr, Keys keys = Keys()) {
#pragma clang fp contract(off)  // the merge below is main's text; see online_step
    constexpr unsigned per_lane = Dim / 32U;
    static_assert(per_lane % 8U == 0U && P >= 1U && U >= 1U);
    static_assert(CacheWidth > 0U && CacheWidth <= Dim && (CacheWidth == Dim || CacheWidth % 8U == 0U));
    __shared__ float m_s[waves], l_s[waves];
    __shared__ float acc_s[waves][Dim];
    // wave in an SGPR: the walk's position, its bounds and the per-pair causal test are then scalar (SALU compare and
    // branch, no exec-mask save / restore), and the butterfly's lane addresses stay hoisted out of the loop.
    const unsigned wave = core::wave_index(threadIdx.x), lane = threadIdx.x % 32U;
    const unsigned group = p.heads / p.kv_heads, kh = blockIdx.y, j0 = blockIdx.x * P, total = p.rows * group;
    const unsigned n = total - j0 < P ? total - j0 : P;  // valid pairs of this block, >= 1
    const unsigned t_top = p.pos0 + attn_row_share::pair_row(j0 + n - 1U, group);  // the block's last query position
    const unsigned top = keys.last(t_top);
    float q[P][per_lane], m[P], l[P], acc[P][per_lane];
    unsigned last[P];
#pragma unroll
    for (unsigned i = 0; i < P; ++i) {
        const unsigned j = j0 + (i < n ? i : 0U), row = attn_row_share::pair_row(j, group);
        const unsigned head = attn_row_share::pair_head(j, kh, group);
        last[i] = keys.last(p.pos0 + row);
        for (unsigned e = 0; e < per_lane; ++e)
            q[i][e] = q_n[(std::size_t(row) * p.heads + head) * Dim + lane * per_lane + e];
        m[i] = -INFINITY;
        l[i] = 0.0F;
        for (unsigned e = 0; e < per_lane; ++e)
            acc[i][e] = 0.0F;
    }
    // U positions per iteration (pos, pos + 8, ...): all their K/V loads are issued first, then the positions are
    // applied in ascending order, so a wave keeps U load pairs in flight (a 1-row walk is latency-bound) and every
    // pair still sees its positions in the one-at-a-time order.
    for (unsigned base = wave; base <= top; base += waves * U) {
        std::uint16_t kr[U][per_lane], vr[U][per_lane];
#pragma unroll
        for (unsigned u = 0; u < U; ++u) {
            if (base + u * waves > top)
                continue;
            const unsigned pos = keys.slot(t_top, base + u * waves);  // one row per block for a list (per_row_keys)
            const std::size_t stride = std::size_t(p.kv_heads) * CacheWidth;
            const auto* const k_row = cache_row(k_cache, pos, stride);
            const auto* const v_row = cache_row(v_cache, pos, stride);
            if constexpr (CacheWidth < Dim) {
                const std::size_t at = std::size_t(kh) * CacheWidth;
                for (unsigned c = 0; c < per_lane; c += 8U) {
                    packed_row::load8_raw<CacheWidth>(k_row + at, lane * per_lane + c, kr[u] + c);
                    packed_row::load8_raw<CacheWidth>(v_row + at, lane * per_lane + c, vr[u] + c);
                }
            } else {
                const std::size_t at = std::size_t(kh) * Dim + lane * per_lane;
                for (unsigned e = 0; e < per_lane; ++e) {
                    kr[u][e] = k_row[at + e];
                    vr[u][e] = v_row[at + e];
                }
            }
        }
#pragma unroll
        for (unsigned u = 0; u < U; ++u) {
            const unsigned pos = base + u * waves;
            if (pos > top)
                continue;
            float kf[per_lane];
            for (unsigned e = 0; e < per_lane; ++e)
                kf[e] = from_bf16(kr[u][e]);
#pragma unroll
            for (unsigned i = 0; i < P; ++i) {
                if (i >= n || pos > last[i])  // wave-uniform: the causal tail of the earlier rows of the block
                    continue;
                float s = 0.0F;
                for (unsigned e = 0; e < per_lane; ++e)
                    s = __builtin_fmaf(q[i][e], kf[e], s);
#pragma unroll
                for (unsigned o = 16U; o > 0U; o >>= 1U)
                    s += __shfl_xor(s, int(o), 32);
                const Step st = online_step(s, p.scale, m[i], l[i], Math{});
                for (unsigned e = 0; e < per_lane; ++e)
                    acc[i][e] = acc_step(acc[i][e], st.corr, st.w, from_bf16(vr[u][e]));
                m[i] = st.mn;
            }
        }
    }
#pragma unroll
    for (unsigned i = 0; i < P; ++i) {
        if (i >= n)  // block-uniform; no break, so the loop stays fully unrolled (acc[i] in registers)
            continue;
        const unsigned j = j0 + i, row = attn_row_share::pair_row(j, group), head = attn_row_share::pair_head(j, kh, group);
        if (i > 0U)
            __syncthreads();  // the previous pair's merge has read acc_s / m_s / l_s
        for (unsigned e = 0; e < per_lane; ++e)
            acc_s[wave][lane * per_lane + e] = acc[i][e];
        if (lane == 0) {
            m_s[wave] = m[i];
            l_s[wave] = l[i];
        }
        __syncthreads();
        for (unsigned d = threadIdx.x; d < Dim; d += 32U * waves) {
            float M = -INFINITY;
            for (unsigned w = 0; w < waves; ++w)
                M = fmaxf(M, m_s[w]);
            if constexpr (Sink)
                M = fmaxf(M, sinks[head]);
            float L = 0.0F, O = 0.0F;
            if constexpr (Sink)
                L = Math::exp(sinks[head] - M);
            for (unsigned w = 0; w < waves; ++w) {
                const float f = m_s[w] == -INFINITY ? 0.0F : Math::exp(m_s[w] - M);
                L += l_s[w] * f;
                O += acc_s[w][d] * f;
            }
            float o = O / L;
            if (p.gated) {
                const float g = q_in[(std::size_t(row) * p.heads + head) * p.q_stride + Dim + d];
                o *= 1.0F / (1.0F + Math::exp(-g));
            }
            ctx[(std::size_t(row) * p.heads + head) * Dim + d] = o;
        }
    }
}

// The measured row-share table of the current device for this head shape (strix/attn_row_share.hpp
// dense_decode_tables, keyed by gcnArchName without features + multiProcessorCount, as include/strix/device/hip_enumerator.hpp
// reads it), or nullptr. Device properties are read once per device.
inline const attn_row_share::DeviceTable* device_table(unsigned group, unsigned kv_heads, unsigned dim) {
    struct Key {
        std::string arch;
        unsigned multiprocessors = 0U;
    };
    static std::mutex mu;
    static std::map<int, Key> keys;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess)
        return nullptr;
    std::lock_guard<std::mutex> lock(mu);
    const auto [it, fresh] = keys.try_emplace(dev);
    if (fresh) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
            it->second.arch = prop.gcnArchName;
            it->second.arch = it->second.arch.substr(0, it->second.arch.find(':'));
            it->second.multiprocessors = unsigned(prop.multiProcessorCount);
        }
    }
    return attn_row_share::find_table(it->second.arch, it->second.multiprocessors, group, kv_heads, dim);
}

// attend of a window whose prep has run: the device's measured plan (pairs per block and positions per walk step by
// (walk length band, row count); rows past the table read its last row); no table for the device or head shape, or
// STRIX_DECODE_ATTN_ROW_SHARE=0 launch the main schedule (attend_main_kernel). Same bits in every case. P = 6 (142 VGPR)
// is never the fastest for <= 16 rows and P = 12 spills (253 VGPR + 400 B scratch), so neither is instantiated.
template <unsigned Dim, class Cache = const std::uint16_t*>
inline void attend(const Params& p, const float* q_scratch, const float* q_in, Cache k_cache,
                   Cache v_cache, float* ctx, hipStream_t stream) {
    static const bool share = attn_row_share::switch_enabled();
    namespace rs = attn_row_share;
    const unsigned group = p.kv_heads == 0U ? 0U : p.heads / p.kv_heads;
    const rs::DeviceTable* table = share ? device_table(group, p.kv_heads, Dim) : nullptr;
    // Walk length = positions the window's last row sees; the table's band for it (the best form flips with length).
    const auto plan = rs::plan_device(p.rows, group, p.pos0 + p.rows, table);
    const dim3 grid(plan.blocks, p.kv_heads), block(32U * waves);
    const unsigned form = plan.pairs * 10U + plan.walk;
    if (form == 12U)
        attend_kernel<Dim, 1U, 2U><<<grid, block, 0, stream>>>(p, q_scratch, q_in, k_cache, v_cache, ctx);
    else if (form == 22U)
        attend_kernel<Dim, 2U, 2U><<<grid, block, 0, stream>>>(p, q_scratch, q_in, k_cache, v_cache, ctx);
    else if (form == 21U)
        attend_kernel<Dim, 2U, 1U><<<grid, block, 0, stream>>>(p, q_scratch, q_in, k_cache, v_cache, ctx);
    else if (form == 31U)
        attend_kernel<Dim, 3U, 1U><<<grid, block, 0, stream>>>(p, q_scratch, q_in, k_cache, v_cache, ctx);
    else  // (1, 1): the main schedule
        attend_main_kernel<Dim><<<dim3(p.rows, p.heads), block, 0, stream>>>(p, q_scratch, q_in, k_cache, v_cache, ctx);
}

// Sink attend (sinks [heads] F32 logits) on the shared row-share plan, as `attend`: the device's measured table for
// (group, kv heads, Dim) picks the pairs per block and positions per step (a key list keeps one row per block:
// attn_row_share::per_row_keys); no table, the off switch or the (1, 1) choice launch the main schedule, one block per
// (row, head). Same bits in every case (attend_kernel's contract). walk_len = positions the window's last row walks
// (the table band); 0 = the linear walk p.pos0 + p.rows.
template <unsigned Dim, class Math, class Keys, unsigned CacheWidth>
inline void attend_sink_planned(const Params& p, const float* q_scratch, const float* q_in, const std::uint16_t* k_cache,
                                const std::uint16_t* v_cache, float* ctx, const float* sinks, const Keys& keys,
                                unsigned walk_len, hipStream_t stream) {
    static const bool share = attn_row_share::switch_enabled();
    namespace rs = attn_row_share;
    using C = const std::uint16_t*;
    const unsigned group = p.kv_heads == 0U ? 0U : p.heads / p.kv_heads;
    const rs::DeviceTable* table = share ? device_table(group, p.kv_heads, Dim) : nullptr;
    rs::Plan plan = rs::plan_device(p.rows, group, walk_len != 0U ? walk_len : p.pos0 + p.rows, table);
    if constexpr (!std::is_same_v<Keys, LinearKeys>)
        plan = rs::per_row_keys(plan, p.rows, group);
    const dim3 grid(plan.blocks, p.kv_heads), block(32U * waves);
    const unsigned form = plan.pairs * 10U + plan.walk;
    if (form == 12U)
        attend_kernel<Dim, 1U, 2U, true, Math, C, Keys, CacheWidth><<<grid, block, 0, stream>>>(p, q_scratch, q_in, k_cache,
                                                                                               v_cache, ctx, sinks, keys);
    else if (form == 22U)
        attend_kernel<Dim, 2U, 2U, true, Math, C, Keys, CacheWidth><<<grid, block, 0, stream>>>(p, q_scratch, q_in, k_cache,
                                                                                               v_cache, ctx, sinks, keys);
    else if (form == 21U)
        attend_kernel<Dim, 2U, 1U, true, Math, C, Keys, CacheWidth><<<grid, block, 0, stream>>>(p, q_scratch, q_in, k_cache,
                                                                                               v_cache, ctx, sinks, keys);
    else if (form == 31U)
        attend_kernel<Dim, 3U, 1U, true, Math, C, Keys, CacheWidth><<<grid, block, 0, stream>>>(p, q_scratch, q_in, k_cache,
                                                                                               v_cache, ctx, sinks, keys);
    else  // (1, 1): the main schedule
        attend_main_kernel<Dim, true, Math, Keys, CacheWidth><<<dim3(p.rows, p.heads), block, 0, stream>>>(
            p, q_scratch, q_in, k_cache, v_cache, ctx, sinks, keys);
}
// attend with the learned sink, linear walk (rows 0..position).
template <unsigned Dim, class Math = ExpfMath, unsigned CacheWidth = Dim>
inline void attend_sink(const Params& p, const float* q_scratch, const float* q_in, const std::uint16_t* k_cache,
                        const std::uint16_t* v_cache, float* ctx, const float* sinks, hipStream_t stream) {
    attend_sink_planned<Dim, Math, LinearKeys, CacheWidth>(p, q_scratch, q_in, k_cache, v_cache, ctx, sinks, LinearKeys{},
                                                           0U, stream);
}
// The same with a key list (`Keys` trait above; rows past a position's list are never read, p.pos0 + row = the position).
// walk_len = the longest list the window's rows can walk (0: p.pos0 + p.rows).
template <unsigned Dim, class Math, class Keys, unsigned CacheWidth = Dim>
inline void attend_sink_keys(const Params& p, const float* q_scratch, const float* q_in, const std::uint16_t* k_cache,
                             const std::uint16_t* v_cache, float* ctx, const float* sinks, const Keys& keys,
                             hipStream_t stream, unsigned walk_len = 0U) {
    attend_sink_planned<Dim, Math, Keys, CacheWidth>(p, q_scratch, q_in, k_cache, v_cache, ctx, sinks, keys, walk_len,
                                                     stream);
}

// A per-row selected position list as a `Keys` list: Sel has bound(row) = the last slot (inclusive) and at(row, slot) = the
// position; the row is the query position minus p.pos0.
template <class Sel>
struct RowListKeys {
    Sel sel;
    unsigned pos0;
    __device__ __forceinline__ unsigned last(unsigned t) const { return sel.bound(t - pos0); }
    __device__ __forceinline__ unsigned slot(unsigned t, unsigned k) const { return sel.at(t - pos0, k); }
};

// The same with a selected position list per row (the `Keys` trait through RowListKeys); `sel` is passed by value.
template <unsigned Dim, class Math, class Sel>
inline void attend_sink_selected(const Params& p, const float* q_scratch, const float* q_in, const std::uint16_t* k_cache,
                                 const std::uint16_t* v_cache, float* ctx, const float* sinks, Sel sel, hipStream_t stream) {
    attend_sink_keys<Dim, Math>(p, q_scratch, q_in, k_cache, v_cache, ctx, sinks, RowListKeys<Sel>{sel, p.pos0}, stream);
}

// The prep of a window alone (q into q_scratch, K / V into the cache): the first launch of launch() below, for a binder
// whose attention is another shared walk over the same cache (attn_core/split_decode.hpp, the prepared BF16 core).
// Cache: a linear BF16 plane or a PagedCache (the slot groups' page tables), as launch() below.
template <unsigned Dim, class Cache = std::uint16_t*>
inline void prep(const Params& p, const float* q_in, const float* k_in, const float* v_in, const float* q_gain,
                 const float* k_gain, float* q_scratch, Cache k_cache, Cache v_cache, hipStream_t stream) {
    prep_kernel<Dim><<<dim3(p.rows, p.heads + 2U * p.kv_heads), Dim, 0, stream>>>(p, q_in, k_in, v_in, q_gain, k_gain,
                                                                                  q_scratch, k_cache, v_cache);
}

template <unsigned Dim, class Cache = std::uint16_t*>
inline void launch(const Params& p, const float* q_in, const float* k_in, const float* v_in, const float* q_gain,
                   const float* k_gain, float* q_scratch, Cache k_cache, Cache v_cache, float* ctx,
                   hipStream_t stream) {
    prep_kernel<Dim><<<dim3(p.rows, p.heads + 2U * p.kv_heads), Dim, 0, stream>>>(p, q_in, k_in, v_in, q_gain, k_gain,
                                                                                  q_scratch, k_cache, v_cache);
    if constexpr (std::is_pointer_v<Cache>)
        attend<Dim, const std::uint16_t*>(p, q_scratch, q_in, k_cache, v_cache, ctx, stream);
    else
        attend<Dim>(p, q_scratch, q_in, k_cache, v_cache, ctx, stream);
}

// Slot form (ONE launch for every group of a multi-slot batch, session::RowSlotMap): row r of the batch is at position pos[r]
// of its group; its K/V live in the group's range of a slot cache (SlotLinearCache / SlotPagedCache), position space
// base[r] = group << shift. prep stores row r's K/V at base[r] + pos[r] with the RoPE of pos[r]; attend walks the lone
// window's logical keys 0..pos[r] at positions base[r] + k (the main schedule's `Keys` trait; every attend form has its bits).
// So row r runs the operations the lone slot window runs for it, whatever the batch. p.rows = the batch rows; p.pos0 unused.
struct SlotKeys {
    unsigned pos[session::kRowMapRows];
    unsigned base[session::kRowMapRows];
    __device__ __forceinline__ unsigned last(unsigned t) const { return pos[t]; }
    __device__ __forceinline__ unsigned slot(unsigned t, unsigned k) const { return base[t] + k; }
};
// Host: the keys of a map whose groups address the slot cache by group index (needs groups << shift to fit 32 bits).
inline SlotKeys slot_keys(const session::RowSlotMap& m, unsigned shift) {
    SlotKeys k{};
    for (unsigned r = 0; r < m.rows; ++r) {
        k.pos[r] = m.pos[r];
        k.base[r] = m.group_of[r] << shift;
    }
    return k;
}
template <unsigned Dim, class Cache>
__global__ void __launch_bounds__(Dim) prep_slots_kernel(Params p, SlotKeys rows, const float* q_in, const float* k_in,
                                                         const float* v_in, const float* q_gain, const float* k_gain,
                                                         float* q_out, Cache k_cache, Cache v_cache) {
    const unsigned row = blockIdx.x;
    prep_block<Dim, false>(p, row, rows.pos[row], rows.base[row] + rows.pos[row], q_in, k_in, v_in, q_gain, k_gain, q_out,
                           k_cache, v_cache, nullptr);
}
template <unsigned Dim, class Cache>
inline void launch_slots(Params p, const SlotKeys& rows, const float* q_in, const float* k_in, const float* v_in,
                         const float* q_gain, const float* k_gain, float* q_scratch, Cache k_cache, Cache v_cache, float* ctx,
                         hipStream_t stream) {
    p.pos0 = 0U;  // the keys trait reads row t = p.pos0 + row
    prep_slots_kernel<Dim><<<dim3(p.rows, p.heads + 2U * p.kv_heads), Dim, 0, stream>>>(p, rows, q_in, k_in, v_in, q_gain,
                                                                                         k_gain, q_scratch, k_cache, v_cache);
    using ReadCache = decltype(k_cache.as_const());
    attend_main_kernel<Dim, false, ExpfMath, SlotKeys, Dim, ReadCache><<<dim3(p.rows, p.heads), dim3(32U * waves), 0, stream>>>(
        p, q_scratch, q_in, k_cache.as_const(), v_cache.as_const(), ctx, nullptr, rows);
}

// K/V-only prep of a window whose attention output nobody reads (an MTP catch-up chunk): prep_kernel with no q heads, so the
// grid is (rows, 2 * kv_heads) and only the k (RMSNorm + RoPE -> BF16) and v (-> BF16) cache rows are written. Every block is
// the one prep_kernel computes for that (row, kv head) in launch(): the same K/V bytes, with the q slots and attend skipped.
template <unsigned Dim>
inline void launch_kv(Params p, const float* k_in, const float* v_in, const float* k_gain, std::uint16_t* k_cache,
                      std::uint16_t* v_cache, hipStream_t stream) {
    p.heads = 0;
    prep_kernel<Dim><<<dim3(p.rows, 2U * p.kv_heads), Dim, 0, stream>>>(p, nullptr, k_in, v_in, nullptr, k_gain, nullptr, k_cache, v_cache);
}

} // namespace strix::attn_core::dense_decode
