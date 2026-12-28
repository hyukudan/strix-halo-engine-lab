#pragma once
#include "strix/attn/causal_split.hpp"
// Shared HIP split-K decode attention over a dense causal GQA cache (FAST family; backend-neutral plan
// strix/attn/split_decode_plan.hpp, KV-form trait src/attn_core/shadow_kv_read.hpp, contract strix/attn/cache_shadow.hpp).
//
// Why: the exact decode walk (dense_decode.hpp attend_kernel) gives each (kv head, pair block) one block whose 8 waves
// walk every position in series; a 1-row step launches a few blocks per kv head and reads the cache at a fraction of the
// memory bandwidth (latency-bound). Here every (row, kv head, Tile absolute positions) is one block, so a step at context
// L launches rows x kv_heads x L / Tile blocks and the step is bound by the bytes it reads; the Int8G16 read form
// (kv-shadow-i8g16-v1, 1.125 B per element instead of 2) shortens it further.
//
// Read forms (template trait, never a model-local copy):
//   Read::bf16  the BF16 cache [position][kv_head][Dim] itself (differs from the exact walk only by summation order).
//   Read::fp16  FP16 planes with the same layout as the BF16 cache.
//   Read::kv8   the Int8G16 shadow of that cache at the same element index (scales per 16 features), written from the
//               BF16 rows by attn_core/cache_shadow.hpp mirror_i8g16_bf16 (the same writer after prefill and decode).
//   Read::i4    the Int4G16 shadow (kv-shadow-i4g16-v1, 0.625 B per element), writer mirror_q4_bf16<Form::i4>.
//   Read::fp4   the Fp4G16 shadow (values of kv-nvfp4-g16-row-pow2-v1, 0.625 B per element), mirror_q4_bf16<Form::fp4>;
//   Read::k8v4  Int8G16 keys and Int4G16 values (0.875 B per element on average), mirror_q4_bf16<Form::k8v4>.
//               gfx1151 has no FP4 unit: codes are decoded in registers (nibble table, exact power-of-two scale).
// Contract (FAST: bits depend on Tile and on this order, never on the row count, the window or the launch):
//   split  per (row, kv head, tile): wave w scores keys w, w + 8, ... of the tile; lane l holds features
//          [Dim/32 l, +Dim/32) of the key and of each of the Group query heads; score = FP32 fma chain over the lane's
//          features, the xor butterfly 16, 8, 4, 2, 1, times `scale`. Wave h < Group then forms head h's tile maximum
//          (lane-strided, xor tree), exp(s - m) and the denominator (lane-strided in key order, xor tree). Values: wave w
//          owns features [Dim/8 w, +Dim/8), lane l the Dim/32 features (l mod 4) of them over keys l/4, l/4 + 8, ... in
//          order; the eight key subsets are added by the xor tree 4, 8, 16. Partials per (row, kv head, tile):
//          maxima[Group], denominators[Group], values[Group][Dim].
//   merge  per (row, query head, 32-feature slice): M = max of the row's tile maxima (thread-strided, xor tree, waves in
//          order); w_t = exp(m_t - M); L = sum w_t l_t (same order); wave w sums w_t O_t over tiles w, w + 8, ... in
//          order (lane = feature), the eight wave sums are added in wave order; out = O / L, then the optional sigmoid
//          output gate 1 / (1 + exp(-g)).
// Home: shared (backend core, attn_core): Dim, Group and Tile are template parameters; no model names.
#include <hip/hip_runtime.h>

#include "attn_core/shadow_kv_read.hpp"
#include "attn_core/split_decode_e4m3.cuh"
#include "core/wave_uniform.hpp"
#include "strix/attn/cache_shadow.hpp"
#include "strix/attn/decode_kv.hpp"
#include "strix/attn/kv_bf16_window.hpp"
#include "strix/env_flags.hpp"
#include "strix/hip_wave32_dpp.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strix::attn_core::split_decode {
namespace cs = strix::attn::cache_shadow;
namespace dk = strix::attn::decode_kv;

enum class Read : std::uint32_t { bf16 = 0, kv8 = 1, i4 = 2, fp4 = 3, k8v4 = 4, fp16 = 5 };
// Shadow form a read takes (Form::none for the BF16 cache).
constexpr bool reads_high_precision(Read r) { return r == Read::bf16 || r == Read::fp16; }

constexpr cs::Form shadow_form(Read r) {
    return r == Read::kv8 ? cs::Form::kv8 : r == Read::i4 ? cs::Form::i4 : r == Read::fp4 ? cs::Form::fp4
           : r == Read::k8v4 ? cs::Form::k8v4 : cs::Form::none;
}
inline constexpr unsigned threads = 256U, waves = threads / 32U;

// Register DPP / permlanex16 lane exchange on gfx1151 wave32 (strix/hip_wave32_dpp.hpp); HIP shuffle on wave64
// (e.g. gfx950) and every other ISA, preserving identical bits and butterfly order either way. DppExchange is named
// explicitly because targets linking strix_hip_policy build with STRIX_DPP_REDUCE=0 by default.
template <unsigned D>
__device__ __forceinline__ float lane_xor(float x) {
    return strix::hip_wave32_dpp::xor32<D, strix::hip_wave32_dpp::DppExchange>(x);
}
__device__ __forceinline__ float wave_max32(float x) {
    x = fmaxf(x, lane_xor<16U>(x));
    x = fmaxf(x, lane_xor<8U>(x));
    x = fmaxf(x, lane_xor<4U>(x));
    x = fmaxf(x, lane_xor<2U>(x));
    return fmaxf(x, lane_xor<1U>(x));
}
__device__ __forceinline__ float wave_sum32(float x) {
#pragma clang fp contract(off)
    x += lane_xor<16U>(x);
    x += lane_xor<8U>(x);
    x += lane_xor<4U>(x);
    x += lane_xor<2U>(x);
    return x + lane_xor<1U>(x);
}
template <unsigned D, unsigned Group>
__device__ __forceinline__ void xor_add_group(float (&s)[Group]) {
#pragma clang fp contract(off)
#pragma unroll
    for (unsigned h = 0; h < Group; ++h)
        s[h] += lane_xor<D>(s[h]);
}
template <unsigned D, unsigned Group, unsigned Count>
__device__ __forceinline__ void xor_add_acc(float (&acc)[Group][Count]) {
#pragma clang fp contract(off)
#pragma unroll
    for (unsigned h = 0; h < Group; ++h)
#pragma unroll
        for (unsigned e = 0; e < Count; ++e)
            acc[h][e] += lane_xor<D>(acc[h][e]);
}

// K / V of one attention layer. `width` = kv_heads * Dim (row stride of the cache and of the shadow) for both forms.
struct Kv {
    const std::uint16_t* k = nullptr;  // BF16 or FP16 cache [physical row][kv_head][Dim]
    const std::uint16_t* v = nullptr;
    cs::ShadowRead shadow{};           // codes and scales at the same physical row; shadow.width = width
    dk::PageMap pages{};
    dk::Word16 edge_format = dk::Word16::bf16;
};

struct Args {
    unsigned rows = 0, heads = 0, kv_heads = 0, pos0 = 0;  // row r attends to keys [0, pos0 + r]
    float scale = 0.0F;                                    // score scale
    const float* gate = nullptr;                           // optional sigmoid gate[(row * heads + head) * gate_stride + d]
    unsigned gate_stride = 0;
    // Shadow read precision policy (every shadow form; shared, tile-granular, depends only on the row's position): a tile
    // that holds a key below bf16_head (sink rows) or one of the row's last bf16_tail keys (recent rows) is read from the
    // high-precision cache (Kv::edge_format); the other tiles read the shadow. 0 / 0 = every tile from the shadow.
    unsigned bf16_head = 0, bf16_tail = 0;
};

template <unsigned Dim, unsigned Group>
inline constexpr unsigned partial_floats = 2U * Group + Group * Dim;
// Tiles of the window's last row (the split grid's y); the merge of row r reads tiles [0, (pos0 + r) / Tile].
template <unsigned Tile>
constexpr unsigned tiles(const Args& a) {
    return (a.pos0 + a.rows - 1U) / Tile + 1U;
}
// Scratch floats of the partials of `rows` rows whose last key is below `positions`.
template <unsigned Dim, unsigned Group, unsigned Tile>
constexpr std::size_t scratch_floats(unsigned rows, unsigned kv_heads, std::uint64_t positions) {
    return std::size_t(rows) * kv_heads * std::size_t((positions + Tile - 1U) / Tile) * partial_floats<Dim, Group>;
}

// Raw operands of one lane (Count features) issued ahead of their use, then decoded.
template <unsigned Count, Read R>
struct Raw {
    uint4 a, b;
    unsigned short scale;
};
template <unsigned Count, Read R, bool Value, bool Custom>
__device__ inline Raw<Count, R> fetch(const Kv& kv, std::uint64_t p, unsigned at) {
    static_assert(Count == 8U || Count == 16U);
    Raw<Count, R> raw{};
    if constexpr (Custom)
        p = kv.pages.row(p);
    if constexpr (reads_high_precision(R)) {
        const std::uint16_t* src = (Value ? kv.v : kv.k) + std::size_t(p) * kv.shadow.width + at;
        raw.a = *reinterpret_cast<const uint4*>(src);
        if constexpr (Count == 16U)
            raw.b = *reinterpret_cast<const uint4*>(src + 8U);
    } else {
        const auto s = shadow_kv::fetch_raw<Count, cs::plane_form(shadow_form(R), Value)>(kv.shadow, p, Value, at);
        raw.a = s.a;
        raw.b = s.b;
        raw.scale = s.scale;
    }
    return raw;
}
template <unsigned Count, Read R, bool Value>
__device__ inline void decode(const Raw<Count, R>& raw, float (&out)[Count]) {
    if constexpr (reads_high_precision(R)) {
        constexpr auto format = R == Read::fp16 ? dk::Word16::fp16 : dk::Word16::bf16;
        const unsigned w[8] = {raw.a.x, raw.a.y, raw.a.z, raw.a.w, raw.b.x, raw.b.y, raw.b.z, raw.b.w};
#pragma unroll
        for (unsigned i = 0; i < Count / 2U; ++i)
            dk::unpack16<format>(w[i], out + 2U * i);
    } else {
        constexpr auto format = cs::plane_form(shadow_form(R), Value);
        shadow_kv::RawKv<Count, format> s{};
        s.a = raw.a;
        s.b = raw.b;
        s.scale = raw.scale;
        shadow_kv::decode_raw<Count, format>(s, out);
    }
}

template <unsigned Group, unsigned Tile, unsigned Count, Read R, bool Custom, unsigned Batch, unsigned Stride = 8U>
__device__ inline void accumulate_values(const Kv& kv, std::uint64_t begin, unsigned count, unsigned first, unsigned at,
                                         const float (&prob)[Group][Tile], float (&acc)[Group][Count]) {
    dk::ordered_batches<Batch>(first, Stride, count,
        [&](unsigned j) { return fetch<Count, R, true, Custom>(kv, begin + j, at); },
        [&](unsigned j, const Raw<Count, R>& raw) {
            float v[Count];
            decode<Count, R, true>(raw, v);
#pragma unroll
            for (unsigned h = 0; h < Group; ++h) {
                const float w = prob[h][j];
#pragma unroll
                for (unsigned e = 0; e < Count; ++e)
                    acc[h][e] = __builtin_fmaf(w, v[e], acc[h][e]);
            }
        });
}

// q [row][head][Dim] FP32 (normed / rotated); partials [row][kv head][tile stride = gridDim.y][partial_floats].
template <unsigned Dim, unsigned Group, unsigned Tile, Read R, bool Custom, unsigned ValueBatch>
__device__ inline void split_body(const Args& a, const float* q, const Kv& kv, float* partials, float (&prob)[Group][Tile]) {
#pragma clang fp contract(off)  // the bits do not depend on the translation unit's contraction option
    constexpr unsigned per_lane = Dim / 32U;
    static_assert(per_lane == 8U || per_lane == 16U, "Dim 256 or 512");
    static_assert(Group >= 1U && Group <= waves && Tile % 32U == 0U);
    constexpr unsigned stride = partial_floats<Dim, Group>;
    const unsigned row = blockIdx.x / a.kv_heads, kvh = blockIdx.x % a.kv_heads, tile = blockIdx.y;
    const std::uint64_t begin = std::uint64_t(tile) * Tile, last = std::uint64_t(a.pos0) + row;
    if (begin > last)
        return;  // the merge reads only the tiles of keys [0, pos0 + row]
    const unsigned count = last + 1U - begin < Tile ? unsigned(last + 1U - begin) : Tile;
    const unsigned lane = threadIdx.x % 32U, wave = core::wave_index(threadIdx.x);
    float* out = partials + (std::size_t(row) * a.kv_heads + kvh) * gridDim.y * std::size_t(stride) + std::size_t(tile) * stride;
    {
        constexpr unsigned batch = (Group * per_lane > 64U) ? 2U : 4U;  // keys of one wave in flight
        float query[Group][per_lane];
        const float* qrow = q + (std::size_t(row) * a.heads + kvh * Group) * Dim + per_lane * lane;
#pragma unroll
        for (unsigned h = 0; h < Group; ++h)
#pragma unroll
            for (unsigned i = 0; i < per_lane; ++i)
                query[h][i] = qrow[h * Dim + i];
        const unsigned at = kvh * Dim + per_lane * lane;
        for (unsigned j0 = wave; j0 < count; j0 += batch * waves) {
            Raw<per_lane, R> raw[batch];
#pragma unroll
            for (unsigned b = 0; b < batch; ++b)
                if (j0 + b * waves < count)
                    raw[b] = fetch<per_lane, R, false, Custom>(kv, begin + j0 + b * waves, at);
#pragma unroll
            for (unsigned b = 0; b < batch; ++b) {
                const unsigned j = j0 + b * waves;
                if (j >= count)
                    continue;  // wave-uniform
                float key[per_lane];
                decode<per_lane, R, false>(raw[b], key);
                float s[Group];
#pragma unroll
                for (unsigned h = 0; h < Group; ++h) {
                    s[h] = 0.0F;
#pragma unroll
                    for (unsigned i = 0; i < per_lane; ++i)
                        s[h] = __builtin_fmaf(query[h][i], key[i], s[h]);
                }
                xor_add_group<16U>(s);
                xor_add_group<8U>(s);
                xor_add_group<4U>(s);
                xor_add_group<2U>(s);
                xor_add_group<1U>(s);
                if (lane == 0U)
#pragma unroll
                    for (unsigned h = 0; h < Group; ++h)
                        prob[h][j] = s[h] * a.scale;
            }
        }
    }
    __syncthreads();
    if (wave < Group) {
        const unsigned h = wave;
        float m = -INFINITY;
        for (unsigned j = lane; j < count; j += 32U)
            m = fmaxf(m, prob[h][j]);
        m = wave_max32(m);
        float l = 0.0F;
        for (unsigned j = lane; j < count; j += 32U) {
            const float e = expf(prob[h][j] - m);
            prob[h][j] = e;
            l += e;
        }
        l = wave_sum32(l);
        if (lane == 0U) {
            out[h] = m;
            out[Group + h] = l;
        }
    }
    __syncthreads();
    {
        constexpr unsigned per_wave = Dim / waves;
        constexpr bool split_v = (Group * per_lane > 64U && per_lane == 16U);
        constexpr unsigned v_count = split_v ? 8U : per_lane;
        constexpr unsigned v_subs = per_wave / v_count;
        constexpr unsigned v_stride = 32U / v_subs;
        const unsigned sub = lane % v_subs, first = lane / v_subs;
        const unsigned at = kvh * Dim + wave * per_wave + sub * v_count;
        float acc[Group][v_count];
#pragma unroll
        for (unsigned h = 0; h < Group; ++h)
#pragma unroll
            for (unsigned e = 0; e < v_count; ++e)
                acc[h][e] = 0.0F;
        accumulate_values<Group, Tile, v_count, R, Custom, ValueBatch, v_stride>(kv, begin, count, first, at, prob, acc);
        if constexpr (!split_v)
            xor_add_acc<4U>(acc);
        xor_add_acc<8U>(acc);
        xor_add_acc<16U>(acc);
        if (lane < v_subs)
#pragma unroll
            for (unsigned h = 0; h < Group; ++h)
#pragma unroll
                for (unsigned e = 0; e < v_count; ++e)
                    out[2U * Group + h * Dim + wave * per_wave + sub * v_count + e] = acc[h][e];
    }
}

template <unsigned Dim, unsigned Group, unsigned Tile, Read R, bool Custom = false, unsigned ValueBatch = 2U>
__global__ void __launch_bounds__(threads) split_kernel(Args a, const float* q, Kv kv, float* partials) {
    __shared__ float prob[Group][Tile];
    if constexpr (!reads_high_precision(R)) {
        const std::uint64_t begin = std::uint64_t(blockIdx.y) * Tile, last = std::uint64_t(a.pos0) + blockIdx.x / a.kv_heads;
        if (strix::attn::KvBf16Window{a.bf16_head, a.bf16_tail}.reads_bf16(begin, last, Tile)) {
            if constexpr (Custom) {
                if (kv.edge_format == dk::Word16::fp16) {
                    split_body<Dim, Group, Tile, Read::fp16, true, 2U>(a, q, kv, partials, prob);
                    return;
                }
            }
            split_body<Dim, Group, Tile, Read::bf16, Custom, 2U>(a, q, kv, partials, prob);
            return;
        }
    }
#if defined(__gfx1151__)
    constexpr unsigned batch = ValueBatch;
#else
    constexpr unsigned batch = 2U;
#endif
    split_body<Dim, Group, Tile, R, Custom, batch>(a, q, kv, partials, prob);
}

// ctx [row][head][Dim] FP32; tiles_stride = the split grid's y.
template <unsigned Dim, unsigned Group, unsigned Tile>
__global__ void __launch_bounds__(threads) merge_kernel(Args a, unsigned tiles_stride, const float* partials, float* ctx) {
#pragma clang fp contract(off)  // the bits do not depend on the translation unit's contraction option
    constexpr unsigned stride = partial_floats<Dim, Group>;
    const unsigned row = blockIdx.x / a.heads, head = blockIdx.x % a.heads, slice = blockIdx.y;
    const unsigned kvh = head / Group, h = head % Group;
    const unsigned count = (a.pos0 + row) / Tile + 1U;
    const float* base = partials + (std::size_t(row) * a.kv_heads + kvh) * tiles_stride * std::size_t(stride);
    const unsigned lane = threadIdx.x % 32U, wave = core::wave_index(threadIdx.x);
    __shared__ float red[waves];
    __shared__ float sums[waves][32];
    float m = -INFINITY;
    for (unsigned t = threadIdx.x; t < count; t += threads)
        m = fmaxf(m, base[std::size_t(t) * stride + h]);
    m = wave_max32(m);
    if (lane == 0U)
        red[wave] = m;
    __syncthreads();
    float M = red[0];
#pragma unroll
    for (unsigned w = 1; w < waves; ++w)
        M = fmaxf(M, red[w]);
    __syncthreads();  // red is reused below
    float l = 0.0F;
    for (unsigned t = threadIdx.x; t < count; t += threads) {
        const float* pt = base + std::size_t(t) * stride;
        l += expf(pt[h] - M) * pt[Group + h];
    }
    l = wave_sum32(l);
    if (lane == 0U)
        red[wave] = l;
    const unsigned d = slice * 32U + lane;
    float o_sum = 0.0F;
    for (unsigned t = wave; t < count; t += waves) {
        const float* pt = base + std::size_t(t) * stride;
        o_sum += expf(pt[h] - M) * pt[2U * Group + h * Dim + d];
    }
    sums[wave][lane] = o_sum;
    __syncthreads();
    if (wave == 0U) {
        float L = 0.0F, O = 0.0F;
#pragma unroll
        for (unsigned w = 0; w < waves; ++w) {
            L += red[w];
            O += sums[w][lane];
        }
        float y = O / L;
        if (a.gate != nullptr)
            y *= 1.0F / (1.0F + expf(-a.gate[(std::size_t(row) * a.heads + head) * a.gate_stride + d]));
        ctx[(std::size_t(row) * a.heads + head) * Dim + d] = y;
    }
}

template <unsigned Dim, unsigned Group, unsigned Tile, bool Custom>
inline void enqueue_splits(const Args& a, const float* q, const Kv& kv, Read read, float* partials,
                           dim3 grid, hipStream_t stream) {
    static const bool c1 = envcfg::flag("STRIX_DECODE_KV_C1", true);
    if (read == Read::kv8 && c1 && a.rows == 1U && grid.y >= 8U)
        split_kernel<Dim, Group, Tile, Read::kv8, Custom, 4U><<<grid, threads, 0, stream>>>(a, q, kv, partials);
    else if (read == Read::kv8)
        split_kernel<Dim, Group, Tile, Read::kv8, Custom><<<grid, threads, 0, stream>>>(a, q, kv, partials);
    else if (read == Read::i4)
        split_kernel<Dim, Group, Tile, Read::i4, Custom><<<grid, threads, 0, stream>>>(a, q, kv, partials);
    else if (read == Read::fp4)
        split_kernel<Dim, Group, Tile, Read::fp4, Custom><<<grid, threads, 0, stream>>>(a, q, kv, partials);
    else if (read == Read::k8v4)
        split_kernel<Dim, Group, Tile, Read::k8v4, Custom><<<grid, threads, 0, stream>>>(a, q, kv, partials);
    else if (read == Read::fp16)
        split_kernel<Dim, Group, Tile, Read::fp16, Custom><<<grid, threads, 0, stream>>>(a, q, kv, partials);
    else
        split_kernel<Dim, Group, Tile, Read::bf16, Custom><<<grid, threads, 0, stream>>>(a, q, kv, partials);
}

// One decode / verify window: q [rows][heads][Dim] prepared, the cache rows [0, pos0 + rows)
// written and mirrored as needed. Partials have scratch_floats(rows, kv_heads, pos0 + rows) floats.
template <unsigned Dim, unsigned Group, unsigned Tile>
inline void attend(const Args& a, const float* q, const Kv& kv, Read read, float* partials, float* ctx, hipStream_t stream) {
    const unsigned t = tiles<Tile>(a);
    const dim3 split_grid(a.rows * a.kv_heads, t), merge_grid(a.rows * a.heads, Dim / 32U);
    if (kv.pages.pages || kv.edge_format == dk::Word16::fp16)
        enqueue_splits<Dim, Group, Tile, true>(a, q, kv, read, partials, split_grid, stream);
    else
        enqueue_splits<Dim, Group, Tile, false>(a, q, kv, read, partials, split_grid, stream);
    merge_kernel<Dim, Group, Tile><<<merge_grid, threads, 0, stream>>>(a, t, partials, ctx);
}


// One wave merges 32 contiguous partitions. Empty tails have
// zero mass. Broadcast the rescaled masses in fixed sequence order.
inline constexpr unsigned gate_parts=32;
inline constexpr unsigned gate_workspace=gate_parts*132;
template<unsigned Dim, bool Adaptive=false>
__global__ void combine_gate(float* q, const float* gate, const float* partial,
                             const unsigned* start=nullptr, unsigned heads=0, unsigned window=0) {
    static_assert(Dim == 128);
    unsigned lane=threadIdx.x, head=blockIdx.x;
    partial+=head*gate_workspace;
    // Preserve the maximum stride. Inactive lanes contribute neutral states
    // without touching stale scratch from previous graph replays.
    const unsigned parts=Adaptive ? attn::causal_parts(*start+head/heads,window) : gate_parts;
    const bool active=!Adaptive || lane<parts;
    float peak=active ? partial[lane*132+Dim] : -1e30F, top=peak;
    for (unsigned d=16; d; d/=2) top=fmaxf(top,__shfl_xor(top,d,32));
    float scale=expf(peak-top);
    float mass=active ? partial[lane*132+Dim+1]*scale : 0.F;
    for (unsigned d=16; d; d/=2) mass+=__shfl_xor(mass,d,32);
    float sum[4]{};
    for (unsigned p=0; p<parts; ++p) {
        float factor=__shfl(scale,p,32);
#pragma unroll
        for (unsigned d=0; d<4; ++d)
            sum[d]+=partial[p*132+lane+32*d]*factor;
    }
#pragma unroll
    for (unsigned d=0; d<4; ++d) {
        unsigned col=head*Dim+lane+32*d;
        q[col]=weight::scalar_float::bf16_round(sum[d]/mass/(gate ? 1.F+expf(-gate[col]) : 1.F));
    }
}

// Online BF16 policy for a single graph-replayed row. Split only the independent
// scores: merging tile-local softmax states would reassociate the FP32 recurrence.
// Scratch is [query head][capacity], with no padding required for the final tile.
__device__ __forceinline__ float online_bf16(std::uint16_t bits) {
    return __uint_as_float(static_cast<unsigned>(bits) << 16U);
}

__device__ __forceinline__ float online_score128(float4 q4, uint2 k2, float scale) {
    float dot = 0.0f;
    dot = fmaf(q4.x, online_bf16(static_cast<std::uint16_t>(k2.x & 0xFFFFU)), dot);
    dot = fmaf(q4.y, online_bf16(static_cast<std::uint16_t>(k2.x >> 16U)), dot);
    dot = fmaf(q4.z, online_bf16(static_cast<std::uint16_t>(k2.y & 0xFFFFU)), dot);
    dot = fmaf(q4.w, online_bf16(static_cast<std::uint16_t>(k2.y >> 16U)), dot);
    dot = wave_sum32(dot) * scale;
    return dot;
}

template <unsigned Tile>
__global__ __launch_bounds__(threads) void online_scores128(
    const float* q, const std::uint16_t* keys, const unsigned* position,
    unsigned heads, unsigned kv_heads, unsigned capacity, float* scores) {
    static_assert(Tile > 0 && Tile % waves == 0);
    const unsigned h = blockIdx.x, begin = blockIdx.y * Tile;
    const unsigned last = *position;
    if (begin > last) return;
    const unsigned lane = threadIdx.x % 32U, wave = threadIdx.x / 32U;
    const unsigned kvh = h / (heads / kv_heads);
    const float4 q4 = *reinterpret_cast<const float4*>(q + h * 128U + lane * 4U);
    const float scale = 1.0f / sqrtf(128.0f);
    for (unsigned j = wave; j < Tile && j <= last - begin; j += waves) {
        const unsigned pos = begin + j;
        const auto base = (std::size_t(pos) * kv_heads + kvh) * 128U + lane * 4U;
        const uint2 k2 = *reinterpret_cast<const uint2*>(keys + base);
        const float score = online_score128(q4, k2, scale);
        if (lane == 0U) scores[std::size_t(h) * capacity + pos] = score;
    }
}

template <bool Tiled>
__global__ __launch_bounds__(threads) void online_decode_kernel(const float* __restrict__ q_f32,
                                                              const std::uint16_t* __restrict__ k_cache,
                                                              const std::uint16_t* __restrict__ v_cache,
                                                              const std::uint32_t* __restrict__ d_pos,
                                                              std::uint32_t local_q_heads,
                                                              std::uint32_t local_kv_heads,
                                                              std::uint32_t head_dim,
                                                              float* __restrict__ out_f32,
                                                              const float* scores, unsigned capacity) {
    const std::uint32_t q_h = static_cast<std::uint32_t>(blockIdx.x);
    if (q_h >= local_q_heads) return;

    const std::uint32_t group = local_q_heads / local_kv_heads;
    const std::uint32_t kv_h = q_h / group;
    const std::uint32_t seq_len = d_pos[0] + 1U;
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    constexpr std::uint32_t kWaves = waves;
    constexpr std::uint32_t kMaxHeadDim = 256U;
    const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
    const std::uint32_t wave = tid >> 5U;
    const std::uint32_t lane = tid & 31U;

    __shared__ float s_m[kWaves];
    __shared__ float s_l[kWaves];
    __shared__ float s_o[kWaves * kMaxHeadDim];

    const float* q_ptr = q_f32 + static_cast<std::size_t>(q_h) * head_dim;
    const std::size_t kv_stride_pos = static_cast<std::size_t>(local_kv_heads) * head_dim;
    const std::size_t kv_head_off = static_cast<std::size_t>(kv_h) * head_dim;

    float m_val = -__builtin_huge_valf();
    float l_val = 0.0f;

    if (head_dim == 128U) {
        const std::uint32_t d0 = lane * 4U;
        float4 q4{};
        if constexpr (!Tiled) q4 = *reinterpret_cast<const float4*>(q_ptr + d0);
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

        for (std::uint32_t pos = wave; pos < seq_len; pos += kWaves) {
            const std::size_t base = pos * kv_stride_pos + kv_head_off + d0;
            const uint2 v2 = *reinterpret_cast<const uint2*>(v_cache + base);

            float dot;
            if constexpr (Tiled) {
                dot = scores[std::size_t(q_h) * capacity + pos];
            } else {
                dot = online_score128(q4, *reinterpret_cast<const uint2*>(k_cache + base), scale);
            }

            const float m_new = fmaxf(m_val, dot);
            const float alpha = isfinite(m_val) ? expf(m_val - m_new) : 0.0f;
            const float p = expf(dot - m_new);
            l_val = l_val * alpha + p;
            m_val = m_new;

            o0 = fmaf(p, online_bf16(static_cast<std::uint16_t>(v2.x & 0xFFFFU)), o0 * alpha);
            o1 = fmaf(p, online_bf16(static_cast<std::uint16_t>(v2.x >> 16U)), o1 * alpha);
            o2 = fmaf(p, online_bf16(static_cast<std::uint16_t>(v2.y & 0xFFFFU)), o2 * alpha);
            o3 = fmaf(p, online_bf16(static_cast<std::uint16_t>(v2.y >> 16U)), o3 * alpha);
        }

        if (lane == 0U) {
            s_m[wave] = m_val;
            s_l[wave] = l_val;
        }
        s_o[wave * 128U + d0 + 0U] = o0;
        s_o[wave * 128U + d0 + 1U] = o1;
        s_o[wave * 128U + d0 + 2U] = o2;
        s_o[wave * 128U + d0 + 3U] = o3;
    } else {
        float q_reg[8];
        float o_reg[8];
        const std::uint32_t n_iters = (head_dim + 31U) >> 5U;
        for (std::uint32_t it = 0U; it < n_iters; ++it) {
            const std::uint32_t d = lane + it * 32U;
            q_reg[it] = (d < head_dim) ? q_ptr[d] : 0.0f;
            o_reg[it] = 0.0f;
        }

        for (std::uint32_t pos = wave; pos < seq_len; pos += kWaves) {
            const std::uint16_t* k_ptr = k_cache + pos * kv_stride_pos + kv_head_off;
            const std::uint16_t* v_ptr = v_cache + pos * kv_stride_pos + kv_head_off;

            float dot = 0.0f;
            for (std::uint32_t it = 0U; it < n_iters; ++it) {
                const std::uint32_t d = lane + it * 32U;
                if (d < head_dim) dot = fmaf(q_reg[it], online_bf16(k_ptr[d]), dot);
            }
            dot = wave_sum32(dot) * scale;

            const float m_new = fmaxf(m_val, dot);
            const float alpha = isfinite(m_val) ? expf(m_val - m_new) : 0.0f;
            const float p = expf(dot - m_new);
            l_val = l_val * alpha + p;
            m_val = m_new;

            for (std::uint32_t it = 0U; it < n_iters; ++it) {
                const std::uint32_t d = lane + it * 32U;
                if (d < head_dim) o_reg[it] = fmaf(p, online_bf16(v_ptr[d]), o_reg[it] * alpha);
            }
        }

        if (lane == 0U) {
            s_m[wave] = m_val;
            s_l[wave] = l_val;
        }
        for (std::uint32_t it = 0U; it < n_iters; ++it) {
            const std::uint32_t d = lane + it * 32U;
            if (d < head_dim) s_o[wave * head_dim + d] = o_reg[it];
        }
    }
    __syncthreads();

    if (tid < head_dim) {
        const std::uint32_t d = tid;
        float global_m = -__builtin_huge_valf();
        for (std::uint32_t w = 0U; w < kWaves; ++w) {
            if (s_l[w] > 0.0f) global_m = fmaxf(global_m, s_m[w]);
        }
        float total_l = 0.0f;
        float total_o = 0.0f;
        for (std::uint32_t w = 0U; w < kWaves; ++w) {
            if (s_l[w] > 0.0f) {
                const float scale_w = expf(s_m[w] - global_m);
                total_l += s_l[w] * scale_w;
                total_o += s_o[w * head_dim + d] * scale_w;
            }
        }
        out_f32[static_cast<std::size_t>(q_h) * head_dim + d] = total_o / total_l;
    }
}

inline hipError_t launch_online_bf16(const float* q, const std::uint16_t* k, const std::uint16_t* v,
                                     const unsigned* position, unsigned heads, unsigned kv_heads,
                                     unsigned dim, float* out, unsigned capacity, float* scores,
                                     hipStream_t stream) {
    if (!heads || !kv_heads || heads % kv_heads || !dim || dim > 256U || !capacity)
        return hipErrorInvalidValue;
    if (scores) {
        if (dim != 128U) return hipErrorInvalidValue;
        constexpr unsigned tile = 256U;
        const dim3 grid(heads, (capacity - 1U) / tile + 1U);
        online_scores128<tile><<<grid, threads, 0, stream>>>(q, k, position, heads, kv_heads, capacity, scores);
        const auto status = hipGetLastError();
        if (status != hipSuccess) return status;
        online_decode_kernel<true><<<heads, threads, 0, stream>>>(
            q, k, v, position, heads, kv_heads, dim, out, scores, capacity);
    } else {
        online_decode_kernel<false><<<heads, threads, 0, stream>>>(
            q, k, v, position, heads, kv_heads, dim, out, nullptr, capacity);
    }
    return hipGetLastError();
}

}  // namespace strix::attn_core::split_decode
