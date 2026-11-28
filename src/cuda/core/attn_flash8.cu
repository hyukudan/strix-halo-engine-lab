// Prefill attention, FAST8 class: causal flash attention with both products on e4m3 tensor cores (mma.sync m16n8k32 e4m3, FP32
// accumulate), head_dim 256, GQA. See attention.hpp attention_prefill_flash8 / kv_shadow_e4m3 for the contract (NOT bitwise equal to
// attention_prefill_flash; gated by the FAST quality gate).
//
// Shadow cache (written by kv_shadow_e4m3 from the BF16 cache, per kv head): K8 [P8][256] e4m3 with a per-position scale ks (k = K8 * ks),
// V8T [256][P8] e4m3 transposed with a per-position scale vs (v = V8T * vs); inside every 32-key group the V8T keys are stored in the
// mma k order (byte b of a group holds key 16 w + 2 q + (i & 1) + 8 (i >> 1), b = 8 q + 4 w + i), so a thread reads its B fragment
// with one LDS.64. P8 rounds the shadow capacity up to a multiple of 64 (kAttn8Align).
//
// CTA = 128 query rows x 1 query head, 8 warps of 16 rows, key tiles of 64 through a 3-stage cp.async ring (one barrier per tile).
// Q is quantised per (row, head) to e4m3 in registers (scale sq = amax / 448). S = (Q8 K8^T) * sq * ks * scale (log2 domain), online
// softmax FP32 (exp2), P'' = p * vs / c_t (c_t = max vs of the tile / 256, so P'' <= 256) rounded to e4m3, O_acc += P'' V8 with the
// running multiplier mu (O = mu * O_acc; per tile O_acc *= alpha * mu / c_t, mu = c_t), out = mu * O_acc / l * sigmoid(gate).
#include "strix/cuda_core/attention.hpp"

#include <algorithm>

#include "common.cuh"
#include "attn_core/masks.hpp"
#include "ptx.cuh"
#include "strix/env_flags.hpp"

namespace strix::cuda_core {
namespace {

namespace fp8 = strix::attn::fp8;
namespace ptx = strix::cuda::core::ptx;
constexpr int QB = 128, KT = fp8::capacity_alignment, D = fp8::head_dim, STAGES = 3;

auto plan_for(const AttentionDims& d) { return fp8::make_plan(d.head_dim, d.heads, d.kv_heads, d.max_positions); }
bool neutral_fp8_tail() {
    static const bool enabled = envcfg::flag("STRIX_CUDA_FP8_NEUTRAL_TAIL", true, EnvFlagMatch::exact);
    return enabled;
}
constexpr int K_TILE = KT * D;                       // 16 KiB: [64 keys][256 B], 32-B units swizzled by key & 3
constexpr int V_TILE = D * KT;                       // 16 KiB: [256 dims][64 B], 32-B units swizzled by (dim >> 1) & 1
constexpr int S_TILE = 2 * KT * 4;                   // ks[64], vs[64]
constexpr int STAGE = K_TILE + V_TILE + S_TILE;      // 33,280 B
constexpr int SMEM = STAGES * STAGE;                 // 99,840 B (<= 99 KiB opt-in)

__device__ __forceinline__ void cp16(std::uint32_t smem_addr, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_addr), "l"(g));
}
__device__ __forceinline__ void mma_e4m3(float (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// 4 floats (lowest k first) -> 4 e4m3 bytes, round to nearest even, saturating
__device__ __forceinline__ std::uint32_t pack4_e4m3(float e0, float e1, float e2, float e3) {
    std::uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(e1), "f"(e0));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(e3), "f"(e2));
    return static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16);
}

__device__ __forceinline__ std::uint32_t k_chunk(std::uint32_t r, std::uint32_t ch) {  // ch 0..15 of a 256-B key row
    return r * 256 + ((((ch >> 1) ^ (r & 3)) << 5) | ((ch & 1) << 4));
}
__device__ __forceinline__ std::uint32_t k_read(std::uint32_t r, int ks, int q4) { return r * 256 + ((ks ^ (r & 3)) << 5) + 8 * q4; }
__device__ __forceinline__ std::uint32_t v_chunk(std::uint32_t dim, std::uint32_t ch) {  // ch 0..3 of a 64-B dim row
    return K_TILE + dim * 64 + ((((ch >> 1) ^ ((dim >> 1) & 1)) << 5) | ((ch & 1) << 4));
}
__device__ __forceinline__ std::uint32_t v_read(std::uint32_t dim, int kk, int q4) {
    return K_TILE + dim * 64 + ((kk ^ ((dim >> 1) & 1)) << 5) + 8 * q4;
}

struct Shadow {
    const std::uint8_t* k8;
    const float* ks;
    const std::uint8_t* v8t;
    const float* vs;
    std::uint32_t p8;
};

__device__ __forceinline__ void load_tile(std::uint32_t st, const Shadow& sh, std::uint32_t kvh, std::uint32_t key0, std::uint32_t nkeys,
                                         bool neutral_tail) {
    const auto live = fp8::live_tile_keys(key0, nkeys);
    const bool bounded = neutral_tail && live < fp8::capacity_alignment;
    const std::uint8_t* kb = sh.k8 + static_cast<std::size_t>(kvh) * sh.p8 * D;
    const std::uint8_t* vb = sh.v8t + static_cast<std::size_t>(kvh) * D * sh.p8;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t idx = threadIdx.x + 256 * i;
        const std::uint32_t r = idx >> 4, ch = idx & 15;  // K: 64 rows x 16 chunks
        const auto kd = st + k_chunk(r, ch);
        if (bounded) {
            const bool valid = r < live;
            const auto key = key0 + (valid ? r : 0U);
            ptx::cp_async16_zfill(kd, kb + static_cast<std::size_t>(key) * D + ch * 16, valid);
        } else {
            const auto key = key0 + min(r, live - 1U);
            cp16(kd, kb + static_cast<std::size_t>(key) * D + ch * 16);
        }
        const std::uint32_t dim = idx >> 2, vc = idx & 3;  // V: 256 dims x 4 packed chunks
        const auto vd = st + v_chunk(dim, vc);
        const auto* vrow = vb + static_cast<std::size_t>(dim) * sh.p8 + key0;
        const auto group = (vc & ~1U) * 16U;
        if (!bounded || live >= group + 32U) {
            cp16(vd, vrow + vc * 16U);
        } else if (live <= group) {
            ptx::cp_async16_zfill(vd, vrow, false);
        } else {
#pragma unroll
            for (std::uint32_t w = 0; w < 16; w += 4) {
                const auto packed = vc * 16U + w;
                const auto bytes = fp8::live_value_word_bytes(packed, live);
                ptx::cp_async4(vd + w, vrow + (bytes != 0U ? packed : 0U), bytes);
            }
        }
    }
    if (threadIdx.x < 32) {
        const std::uint32_t c = threadIdx.x & 15;
        const auto* src = (threadIdx.x < 16 ? sh.ks : sh.vs) + static_cast<std::size_t>(kvh) * sh.p8 + key0;
        const auto dst = st + K_TILE + V_TILE + (threadIdx.x < 16 ? 0 : KT * 4) + c * 16;
        const auto first = c * 4U;
        if (bounded) {
            const auto count = first < live ? min(4U, live - first) : 0U;
            ptx::cp_async16(dst, src + (count != 0U ? first : 0U), count * static_cast<unsigned>(sizeof(float)));
        } else {
            cp16(dst, src + first);
        }
    }
}

__device__ __forceinline__ float quad_max(float x) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
    return fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
}

// Q8 A fragments of the two mma rows of this thread (p0 / p1 = the rows' FP32 q + 8 * q4), quantised per (row, head) to e4m3
// with sq = amax / 448. Logical k 4 q4 + i <-> dim 32 ks + 8 q4 + i, logical 16 + 4 q4 + i <-> dim 32 ks + 8 q4 + 4 + i.
__device__ __forceinline__ void quant_q8(const float* p0, const float* p1, std::uint32_t (&qa)[8][4], float& sq0, float& sq1) {
    float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const float4 x = *reinterpret_cast<const float4*>(p0 + 32 * ks), y = *reinterpret_cast<const float4*>(p0 + 32 * ks + 4);
        const float4 u = *reinterpret_cast<const float4*>(p1 + 32 * ks), w = *reinterpret_cast<const float4*>(p1 + 32 * ks + 4);
        a0 = fmaxf(a0, fmaxf(fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))),
                             fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w)))));
        a1 = fmaxf(a1, fmaxf(fmaxf(fmaxf(fabsf(u.x), fabsf(u.y)), fmaxf(fabsf(u.z), fabsf(u.w))),
                             fmaxf(fmaxf(fabsf(w.x), fabsf(w.y)), fmaxf(fabsf(w.z), fabsf(w.w)))));
    }
    a0 = quad_max(a0);
    a1 = quad_max(a1);
    sq0 = fmaxf(a0, 1e-30f) * (1.0f / 448.0f);
    sq1 = fmaxf(a1, 1e-30f) * (1.0f / 448.0f);
    const float i0 = 1.0f / sq0, i1 = 1.0f / sq1;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const float4 x = *reinterpret_cast<const float4*>(p0 + 32 * ks), y = *reinterpret_cast<const float4*>(p0 + 32 * ks + 4);
        const float4 u = *reinterpret_cast<const float4*>(p1 + 32 * ks), w = *reinterpret_cast<const float4*>(p1 + 32 * ks + 4);
        qa[ks][0] = pack4_e4m3(x.x * i0, x.y * i0, x.z * i0, x.w * i0);
        qa[ks][1] = pack4_e4m3(u.x * i1, u.y * i1, u.z * i1, u.w * i1);
        qa[ks][2] = pack4_e4m3(y.x * i0, y.y * i0, y.z * i0, y.w * i0);
        qa[ks][3] = pack4_e4m3(w.x * i1, w.y * i1, w.z * i1, w.w * i1);
    }
}

__global__ void __launch_bounds__(256, 1)
    flash8_kernel(AttentionDims d, const float* q, GroupedView qv, const float* gate, GroupedView gv, Shadow sh, std::uint32_t pos0,
                  std::uint32_t rows, float* out, bool neutral_tail) {
    extern __shared__ __align__(16) unsigned char smem[];
    const std::uint32_t qb = gridDim.x - 1 - blockIdx.x;  // heavy (late) blocks first
    const std::uint32_t head = blockIdx.y, G = d.heads / d.kv_heads, kvh = head / G;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q4 = lane & 3;
    const std::uint32_t row_base = qb * QB, wrow0 = row_base + warp * 16;
    const std::uint32_t nkeys = pos0 + min(rows, row_base + QB);
    const std::uint32_t ntiles = (nkeys + KT - 1) / KT;
    const std::uint32_t smem_base = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem));

#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        if (st < static_cast<int>(ntiles)) load_tile(smem_base + st * STAGE, sh, kvh, st * KT, nkeys, neutral_tail);
        asm volatile("cp.async.commit_group;");
    }

    std::uint32_t qa[8][4];
    float sq0, sq1;
    {
        const std::uint32_t r0 = wrow0 + g, r1 = wrow0 + g + 8;
        const float* p0 = q + static_cast<std::size_t>(min(r0, rows - 1)) * qv.rs() + static_cast<std::size_t>(head) * qv.gs() + 8 * q4;
        const float* p1 = q + static_cast<std::size_t>(min(r1, rows - 1)) * qv.rs() + static_cast<std::size_t>(head) * qv.gs() + 8 * q4;
        quant_q8(p0, p1, qa, sq0, sq1);
    }
    float o[32][4];
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = attn_core::mask::excluded_score, m1 = attn_core::mask::excluded_score, l0 = 0.0f, l1 = 0.0f, mu = 1.0f;
    const float sl2 = d.scale * 1.4426950408889634f, r0s = sl2 * sq0, r1s = sl2 * sq1;
    const std::uint32_t qpos0 = pos0 + wrow0 + g, qpos1 = qpos0 + 8;

    std::uint32_t stage_idx = 0;
    for (std::uint32_t t = 0; t < ntiles; ++t) {
        asm volatile("cp.async.wait_group %0;" ::"n"(STAGES - 2) : "memory");
        __syncthreads();
        {
            const std::uint32_t t_load = t + STAGES - 1;
            if (t_load < ntiles) {
                const std::uint32_t ls = stage_idx == 0 ? STAGES - 1 : stage_idx - 1;
                load_tile(smem_base + ls * STAGE, sh, kvh, t_load * KT, nkeys, neutral_tail);
            }
            asm volatile("cp.async.commit_group;");
        }
        const std::uint32_t stage = stage_idx * STAGE;
        stage_idx = stage_idx + 1 == STAGES ? 0 : stage_idx + 1;
        const unsigned char* sb = smem + stage;
        const float* sks = reinterpret_cast<const float*>(sb + K_TILE + V_TILE);
        const float* svs = sks + KT;

        float s[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint2 b = *reinterpret_cast<const uint2*>(sb + k_read(nt * 8 + g, ks, q4));
                mma_e4m3(s[nt], qa[ks], b.x, b.y);
            }
        }
        const std::uint32_t key0 = t * KT;
        const bool need_mask = key0 + KT - 1 > pos0 + wrow0;
        float vmax = 0.0f;  // The tile scale uses the staged V scales; inactive slots contribute +0.
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const float2 kf = *reinterpret_cast<const float2*>(sks + nt * 8 + 2 * q4);
            const float2 vv = *reinterpret_cast<const float2*>(svs + nt * 8 + 2 * q4);
            vmax = fmaxf(vmax, fmaxf(vv.x, vv.y));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v = s[nt][j] * ((j < 2 ? r0s : r1s) * ((j & 1) ? kf.y : kf.x));
                if (need_mask) {
                    const std::uint32_t kp = key0 + nt * 8 + 2 * q4 + (j & 1), qp = j < 2 ? qpos0 : qpos1;
                    if (kp > qp) v = attn_core::mask::excluded_score;
                }
                s[nt][j] = v;
            }
        }
        vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, 1));
        vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, 2));
        const float ct = fmaxf(vmax, 1e-30f) * (1.0f / 256.0f), ict = 1.0f / ct;
        float mx0 = attn_core::mask::excluded_score, mx1 = attn_core::mask::excluded_score;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
        const float n0s = n0 == attn_core::mask::excluded_score ? 0.0f : n0, n1s = n1 == attn_core::mask::excluded_score ? 0.0f : n1;
        const float al0 = exp2f(m0 - n0s), al1 = exp2f(m1 - n1s);
        m0 = n0;
        m1 = n1;
        l0 *= al0;
        l1 *= al1;
        const float f0 = al0 * mu * ict, f1 = al1 * mu * ict;
        mu = ct;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            o[i][0] *= f0; o[i][1] *= f0; o[i][2] *= f1; o[i][3] *= f1;
        }
        // P'' fragments: k step kk covers keys 32 kk .. 32 kk + 31 = n-tiles 4 kk .. 4 kk + 3 (see the V8T key order above)
        std::uint32_t pa[2][4];
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            float p[4][4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int nt = 4 * kk + u;
                p[u][0] = exp2f(s[nt][0] - n0s);
                p[u][1] = exp2f(s[nt][1] - n0s);
                p[u][2] = exp2f(s[nt][2] - n1s);
                p[u][3] = exp2f(s[nt][3] - n1s);
                l0 += p[u][0] + p[u][1];
                l1 += p[u][2] + p[u][3];
                const float2 vv = *reinterpret_cast<const float2*>(svs + nt * 8 + 2 * q4);  // re-read: keeps registers for O
                const float w0 = vv.x * ict, w1 = vv.y * ict;
                p[u][0] *= w0;
                p[u][1] *= w1;
                p[u][2] *= w0;
                p[u][3] *= w1;
            }
            pa[kk][0] = pack4_e4m3(p[0][0], p[0][1], p[1][0], p[1][1]);
            pa[kk][1] = pack4_e4m3(p[0][2], p[0][3], p[1][2], p[1][3]);
            pa[kk][2] = pack4_e4m3(p[2][0], p[2][1], p[3][0], p[3][1]);
            pa[kk][3] = pack4_e4m3(p[2][2], p[2][3], p[3][2], p[3][3]);
        }
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
            for (int np = 0; np < 32; ++np) {
                const uint2 b = *reinterpret_cast<const uint2*>(sb + v_read(np * 8 + g, kk, q4));
                mma_e4m3(o[np], pa[kk], b.x, b.y);
            }
        }
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float i0 = mu / l0, i1 = mu / l1;
    const std::uint32_t r0 = wrow0 + g, r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
        const std::uint32_t dd = 8 * nt + 2 * q4;
        for (int h = 0; h < 2; ++h) {
            const std::uint32_t r = h ? r1 : r0;
            if (r >= rows) continue;
            float v0 = o[nt][2 * h] * (h ? i1 : i0), v1 = o[nt][2 * h + 1] * (h ? i1 : i0);
            if (gate != nullptr) {
                const float2 gt = *reinterpret_cast<const float2*>(gate + static_cast<std::size_t>(r) * gv.rs() + static_cast<std::size_t>(head) * gv.gs() + dd);
                v0 *= cc_sigmoid(gt.x);
                v1 *= cc_sigmoid(gt.y);
            }
            *reinterpret_cast<float2*>(out + (static_cast<std::size_t>(r) * d.heads + head) * D + dd) = make_float2(v0, v1);
        }
    }
}

// One warp per (position, kv head): K row -> K8 + ks, V row -> V8T column (mma key order inside 32-key groups) + vs.
// The position source is the only difference between the two launches (host range / device decode rows): same bytes.
__device__ __forceinline__ void shadow_one(const AttentionDims& d, const __nv_bfloat16* kc, const __nv_bfloat16* vc, std::uint8_t* k8, float* ks,
                                           std::uint8_t* v8t, float* vs, std::uint32_t p8, std::uint32_t kvh, std::uint32_t pos, std::uint32_t lane) {
    const std::size_t src = (static_cast<std::size_t>(kvh) * d.max_positions + pos) * D + 8 * lane;
    float kv[8], vv[8];
    const uint4 kr = *reinterpret_cast<const uint4*>(kc + src), vr = *reinterpret_cast<const uint4*>(vc + src);
    const std::uint32_t kw[4] = {kr.x, kr.y, kr.z, kr.w}, vw[4] = {vr.x, vr.y, vr.z, vr.w};
    float ka = 0.0f, va = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        kv[2 * i] = bf16_lo(kw[i]);
        kv[2 * i + 1] = bf16_hi(kw[i]);
        vv[2 * i] = bf16_lo(vw[i]);
        vv[2 * i + 1] = bf16_hi(vw[i]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ka = fmaxf(ka, fabsf(kv[i]));
        va = fmaxf(va, fabsf(vv[i]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ka = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, o));
        va = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, o));
    }
    const float ksc = fmaxf(ka, 1e-30f) * (1.0f / 448.0f), vsc = fmaxf(va, 1e-30f) * (1.0f / 448.0f);
    const float ik = 1.0f / ksc, iv = 1.0f / vsc;
    const std::uint32_t lo = pack4_e4m3(kv[0] * ik, kv[1] * ik, kv[2] * ik, kv[3] * ik), hi = pack4_e4m3(kv[4] * ik, kv[5] * ik, kv[6] * ik, kv[7] * ik);
    *reinterpret_cast<uint2*>(k8 + (static_cast<std::size_t>(kvh) * p8 + pos) * D + 8 * lane) = make_uint2(lo, hi);
    // V8T byte position of this key inside its 32-key group: j = pos & 31, w = j >> 4, jj = j & 15, b = 8 q + 4 w + i
    const std::uint32_t j = pos & 31u, w = j >> 4, jj = j & 15u, qq = (jj & 7u) >> 1, ii = ((jj >> 3) << 1) | (jj & 1u);
    const std::uint32_t col = (pos & ~31u) + 8 * qq + 4 * w + ii;
    const std::uint32_t vp[2] = {pack4_e4m3(vv[0] * iv, vv[1] * iv, vv[2] * iv, vv[3] * iv), pack4_e4m3(vv[4] * iv, vv[5] * iv, vv[6] * iv, vv[7] * iv)};
#pragma unroll
    for (int i = 0; i < 8; ++i)
        v8t[(static_cast<std::size_t>(kvh) * D + 8 * lane + i) * p8 + col] = static_cast<std::uint8_t>(vp[i >> 2] >> (8 * (i & 3)));
    if (lane == 0) {
        ks[static_cast<std::size_t>(kvh) * p8 + pos] = ksc;
        vs[static_cast<std::size_t>(kvh) * p8 + pos] = vsc;
    }
}

__global__ void shadow_kernel(AttentionDims d, const __nv_bfloat16* kc, const __nv_bfloat16* vc, std::uint8_t* k8, float* ks, std::uint8_t* v8t,
                              float* vs, std::uint32_t p8, std::uint32_t pos_begin, std::uint32_t count) {
    const std::uint32_t wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (wid >= count * d.kv_heads) return;
    shadow_one(d, kc, vc, k8, ks, v8t, vs, p8, wid % d.kv_heads, pos_begin + wid / d.kv_heads, lane);
}

// ---------------------------------------------------------------------------------------------------------------------
// FAST8 decode / verify (attention_decode8). Positions are device-side (graph capture), rows ascending.
struct DecodeRows {
    const std::uint32_t* pos0;  // device scalar: row r sits at *pos0 + r
    const std::uint32_t* pos;   // optional per-row positions (RowMap::pos); null = *pos0 + r
};
__device__ __forceinline__ std::uint32_t row_pos(const DecodeRows& rp, std::uint32_t r) { return rp.pos != nullptr ? rp.pos[r] : *rp.pos0 + r; }

__global__ void shadow_rows_kernel(AttentionDims d, const __nv_bfloat16* kc, const __nv_bfloat16* vc, std::uint8_t* k8, float* ks, std::uint8_t* v8t,
                                   float* vs, std::uint32_t p8, DecodeRows rp, std::uint32_t rows) {
    const std::uint32_t wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (wid >= rows * d.kv_heads) return;
    shadow_one(d, kc, vc, k8, ks, v8t, vs, p8, wid % d.kv_heads, row_pos(rp, wid / d.kv_heads), lane);
}

constexpr std::uint32_t MB = 128;           // (row, q head) pairs per M-block = 8 warps x 16 mma rows
constexpr std::uint32_t CH8 = kAttn8Chunk;  // keys per work item (absolute chunk boundaries)
static_assert(CH8 % KT == 0, "a chunk is whole key tiles");

// Persistent CTAs over items (chunk c, kv head, M-block). The mma M dimension holds the (row, q head) pairs p = r * G + j of
// one kv head (q head kvh * G + j), so every K/V tile of the chunk is read once for all rows and heads of the kv head.
// Per pair the bits depend only on (q row, shadow keys 0 .. pos_row): a tile wholly past the row's last key is skipped for
// that row (no rescale, mu kept), the P'' scale c_t is the max vs over the row's own unmasked keys, chunk boundaries are
// absolute. So R verify rows give the same bits per row as R separate one-row calls (drafted == serial inside the class).
// Writes per (chunk, kv head, pair): o = mu * O_acc [256] and (m, l) (log2 domain), only for pairs whose row reaches the chunk.
__global__ void __launch_bounds__(256, 1)
    flash8_decode_kernel(AttentionDims d, const float* q, GroupedView qv, Shadow sh, DecodeRows rp, std::uint32_t rows, float* part_o,
                         float2* part_ml, bool neutral_tail) {
    extern __shared__ __align__(16) unsigned char smem[];
    const std::uint32_t G = d.heads / d.kv_heads, pairs = rows * G, mblocks = (pairs + MB - 1) / MB;
    const std::uint32_t nch = (row_pos(rp, rows - 1) + CH8) / CH8;  // chunks reached by the last (longest) row
    const std::uint32_t items = nch * d.kv_heads * mblocks;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q4 = lane & 3;
    const std::uint32_t smem_base = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem));
    const float sl2 = d.scale * 1.4426950408889634f;

    for (std::uint32_t item = blockIdx.x; item < items; item += gridDim.x) {
        const std::uint32_t mb = item % mblocks, kvh = (item / mblocks) % d.kv_heads, c = item / (mblocks * d.kv_heads);
        const std::uint32_t pb = mb * MB, pe = min(pairs, pb + MB), k0 = c * CH8;
        const std::uint32_t kend = min(k0 + CH8, row_pos(rp, (pe - 1) / G) + 1);  // longest row of the block
        if (kend <= k0) continue;                                                // CTA-uniform
        const std::uint32_t ntiles = (kend - k0 + KT - 1) / KT;
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();  // the previous item's tiles are consumed before the ring is refilled
#pragma unroll
        for (int st = 0; st < STAGES - 1; ++st) {
            if (st < static_cast<int>(ntiles)) load_tile(smem_base + st * STAGE, sh, kvh, k0 + st * KT, kend, neutral_tail);
            asm volatile("cp.async.commit_group;");
        }
        const std::uint32_t w0 = pb + warp * 16;
        const bool act = w0 < pe;  // warp-uniform: idle warps only load
        const std::uint32_t p0 = min(w0 + g, pe - 1), p1 = min(w0 + g + 8, pe - 1);
        const std::uint32_t r0 = p0 / G, r1 = p1 / G, h0 = kvh * G + p0 % G, h1 = kvh * G + p1 % G;
        const std::uint32_t kl0 = row_pos(rp, r0), kl1 = row_pos(rp, r1);  // last key of each row (inclusive)

        std::uint32_t qa[8][4];
        float sq0 = 1.0f, sq1 = 1.0f;
        if (act) {
            const float* qp0 = q + static_cast<std::size_t>(r0) * qv.rs() + static_cast<std::size_t>(h0) * qv.gs() + 8 * q4;
            const float* qp1 = q + static_cast<std::size_t>(r1) * qv.rs() + static_cast<std::size_t>(h1) * qv.gs() + 8 * q4;
            quant_q8(qp0, qp1, qa, sq0, sq1);
        }
        float o[32][4];
#pragma unroll
        for (int i = 0; i < 32; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
        float m0 = attn_core::mask::excluded_score, m1 = attn_core::mask::excluded_score, l0 = 0.0f, l1 = 0.0f, mu0 = 1.0f, mu1 = 1.0f;
        const float r0s = sl2 * sq0, r1s = sl2 * sq1;

        std::uint32_t stage_idx = 0;
        for (std::uint32_t t = 0; t < ntiles; ++t) {
            asm volatile("cp.async.wait_group %0;" ::"n"(STAGES - 2) : "memory");
            __syncthreads();
            {
                const std::uint32_t t_load = t + STAGES - 1;
                if (t_load < ntiles) {
                    const std::uint32_t ls = stage_idx == 0 ? STAGES - 1 : stage_idx - 1;
                    load_tile(smem_base + ls * STAGE, sh, kvh, k0 + t_load * KT, kend, neutral_tail);
                }
                asm volatile("cp.async.commit_group;");
            }
            const std::uint32_t stage = stage_idx * STAGE;
            stage_idx = stage_idx + 1 == STAGES ? 0 : stage_idx + 1;
            if (!act) continue;
            const std::uint32_t key0 = k0 + t * KT;
            const bool skip0 = key0 > kl0, skip1 = key0 > kl1;
            if (__all_sync(0xffffffffu, skip0 && skip1)) continue;  // warp-uniform: no row of the warp reaches this tile
            const unsigned char* sb = smem + stage;
            const float* sks = reinterpret_cast<const float*>(sb + K_TILE + V_TILE);
            const float* svs = sks + KT;
            float s[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const uint2 b = *reinterpret_cast<const uint2*>(sb + k_read(nt * 8 + g, ks, q4));
                    mma_e4m3(s[nt], qa[ks], b.x, b.y);
                }
            }
            float vm0 = 0.0f, vm1 = 0.0f;  // per-row tile scale over the row's own keys only (vs > 0)
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const std::uint32_t kp = key0 + nt * 8 + 2 * q4;
                const float2 kf = *reinterpret_cast<const float2*>(sks + nt * 8 + 2 * q4);
                const float2 vv = *reinterpret_cast<const float2*>(svs + nt * 8 + 2 * q4);
                const bool a0 = kp <= kl0, b0 = kp + 1 <= kl0, a1 = kp <= kl1, b1 = kp + 1 <= kl1;
                vm0 = fmaxf(vm0, fmaxf(a0 ? vv.x : 0.0f, b0 ? vv.y : 0.0f));
                vm1 = fmaxf(vm1, fmaxf(a1 ? vv.x : 0.0f, b1 ? vv.y : 0.0f));
                s[nt][0] = a0 ? s[nt][0] * (r0s * kf.x) : attn_core::mask::excluded_score;
                s[nt][1] = b0 ? s[nt][1] * (r0s * kf.y) : attn_core::mask::excluded_score;
                s[nt][2] = a1 ? s[nt][2] * (r1s * kf.x) : attn_core::mask::excluded_score;
                s[nt][3] = b1 ? s[nt][3] * (r1s * kf.y) : attn_core::mask::excluded_score;
            }
            float mx0 = attn_core::mask::excluded_score, mx1 = attn_core::mask::excluded_score;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
                mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
            }
            vm0 = quad_max(vm0);
            vm1 = quad_max(vm1);
            mx0 = quad_max(mx0);
            mx1 = quad_max(mx1);
            const float ct0 = fmaxf(vm0, 1e-30f) * (1.0f / 256.0f), ict0 = 1.0f / ct0;
            const float ct1 = fmaxf(vm1, 1e-30f) * (1.0f / 256.0f), ict1 = 1.0f / ct1;
            const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
            const float n0s = n0 == attn_core::mask::excluded_score ? 0.0f : n0, n1s = n1 == attn_core::mask::excluded_score ? 0.0f : n1;
            const float al0 = exp2f(m0 - n0s), al1 = exp2f(m1 - n1s);
            float f0 = 1.0f, f1 = 1.0f;  // a skipped row keeps m, l, mu and O exactly (x 1, + 0)
            if (!skip0) {
                m0 = n0;
                l0 *= al0;
                f0 = al0 * mu0 * ict0;
                mu0 = ct0;
            }
            if (!skip1) {
                m1 = n1;
                l1 *= al1;
                f1 = al1 * mu1 * ict1;
                mu1 = ct1;
            }
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                o[i][0] *= f0; o[i][1] *= f0; o[i][2] *= f1; o[i][3] *= f1;
            }
            std::uint32_t pa[2][4];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                float p[4][4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int nt = 4 * kk + u;
                    p[u][0] = exp2f(s[nt][0] - n0s);  // masked keys: exp2(-inf) = +0
                    p[u][1] = exp2f(s[nt][1] - n0s);
                    p[u][2] = exp2f(s[nt][2] - n1s);
                    p[u][3] = exp2f(s[nt][3] - n1s);
                    l0 += p[u][0] + p[u][1];
                    l1 += p[u][2] + p[u][3];
                    const float2 vv = *reinterpret_cast<const float2*>(svs + nt * 8 + 2 * q4);
                    const float w00 = vv.x * ict0, w01 = vv.y * ict0, w10 = vv.x * ict1, w11 = vv.y * ict1;
                    p[u][0] *= w00;
                    p[u][1] *= w01;
                    p[u][2] *= w10;
                    p[u][3] *= w11;
                }
                pa[kk][0] = pack4_e4m3(p[0][0], p[0][1], p[1][0], p[1][1]);
                pa[kk][1] = pack4_e4m3(p[0][2], p[0][3], p[1][2], p[1][3]);
                pa[kk][2] = pack4_e4m3(p[2][0], p[2][1], p[3][0], p[3][1]);
                pa[kk][3] = pack4_e4m3(p[2][2], p[2][3], p[3][2], p[3][3]);
            }
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
                for (int np = 0; np < 32; ++np) {
                    const uint2 b = *reinterpret_cast<const uint2*>(sb + v_read(np * 8 + g, kk, q4));
                    mma_e4m3(o[np], pa[kk], b.x, b.y);
                }
            }
        }
        if (!act) continue;
        l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
        l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
        const std::size_t base = (static_cast<std::size_t>(c) * d.kv_heads + kvh) * pairs;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const std::uint32_t p = w0 + g + 8 * static_cast<std::uint32_t>(h);
            if (p >= pe || (h ? kl1 : kl0) < k0) continue;
            const float mu = h ? mu1 : mu0;
            float* dst = part_o + (base + p) * D;
#pragma unroll
            for (int nt = 0; nt < 32; ++nt)
                *reinterpret_cast<float2*>(dst + 8 * nt + 2 * q4) = make_float2(o[nt][2 * h] * mu, o[nt][2 * h + 1] * mu);
            if (q4 == 0) part_ml[base + p] = make_float2(h ? m1 : m0, h ? l1 : l0);
        }
    }
}

// One CTA per (row, q head), thread = dim: out = sum_c 2^(m_c - M) o_c / sum_c 2^(m_c - M) l_c over the row's chunks
// ascending, then * sigmoid(gate). Depends only on the row's own partials.
__global__ void __launch_bounds__(256)
    flash8_combine_kernel(AttentionDims d, DecodeRows rp, std::uint32_t rows, const float* part_o, const float2* part_ml, const float* gate,
                          GroupedView gv, float* out) {
    const std::uint32_t r = blockIdx.x / d.heads, head = blockIdx.x % d.heads, G = d.heads / d.kv_heads;
    const std::uint32_t kvh = head / G, pairs = rows * G, p = r * G + head % G, dim = threadIdx.x;
    const std::uint32_t nc = row_pos(rp, r) / CH8 + 1;
    float mx = attn_core::mask::excluded_score;
    for (std::uint32_t c = 0; c < nc; ++c) mx = fmaxf(mx, part_ml[(static_cast<std::size_t>(c) * d.kv_heads + kvh) * pairs + p].x);
    float num = 0.0f, den = 0.0f;
    for (std::uint32_t c = 0; c < nc; ++c) {
        const std::size_t i = (static_cast<std::size_t>(c) * d.kv_heads + kvh) * pairs + p;
        const float2 ml = part_ml[i];
        const float w = exp2f(ml.x - mx);
        den = __fmaf_rn(w, ml.y, den);
        num = __fmaf_rn(w, part_o[i * D + dim], num);
    }
    float v = num / den;
    if (gate != nullptr) v *= cc_sigmoid(gate[static_cast<std::size_t>(r) * gv.rs() + static_cast<std::size_t>(head) * gv.gs() + dim]);
    out[(static_cast<std::size_t>(r) * d.heads + head) * D + dim] = v;
}

}  // namespace

std::uint32_t attn8_capacity(const AttentionDims& d) {
    const auto plan = plan_for(d);
    return plan ? plan->padded_capacity : 0U;
}

std::size_t kv_shadow_e4m3_bytes(const AttentionDims& d) {
    const auto plan = plan_for(d);
    return plan ? plan->shadow_bytes() : 0U;
}

cudaError_t kv_shadow_e4m3(const AttentionDims& d, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, const KvShadowE4m3& sh,
                           std::uint32_t pos_begin, std::uint32_t count, cudaStream_t stream) {
    if (count == 0) return cudaSuccess;
    const auto plan = plan_for(d);
    if (!plan || !plan->covers(pos_begin, count) || count > (UINT32_MAX - 7U) / d.kv_heads)
        return cudaErrorInvalidValue;
    const std::uint32_t warps = count * d.kv_heads;
    shadow_kernel<<<(warps + 7) / 8, 256, 0, stream>>>(d, k_cache, v_cache, sh.k8, sh.ks, sh.v8t, sh.vs, plan->padded_capacity, pos_begin, count);
    return cudaGetLastError();
}

cudaError_t attention_prefill_flash8(const AttentionDims& d, const float* q, const GroupedView& qv, const float* gate, const GroupedView& gv,
                                     const KvShadowE4m3& sh, std::uint32_t pos0, std::uint32_t rows, float* out, cudaStream_t stream) {
    const auto plan = plan_for(d);
    if (!plan || !plan->covers(pos0, rows)) return cudaErrorInvalidValue;
    // Attributes belong to the current device; CUDA serializes the update.
    if (auto e = cudaFuncSetAttribute(flash8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); e != cudaSuccess) return e;
    const Shadow s{sh.k8, sh.ks, sh.v8t, sh.vs, plan->padded_capacity};
    flash8_kernel<<<dim3((rows + QB - 1) / QB, d.heads), 256, SMEM, stream>>>(d, q, qv, gate, gv, s, pos0, rows, out, neutral_fp8_tail());
    return cudaGetLastError();
}

std::size_t attention_decode8_scratch_floats(const AttentionDims& d, std::uint32_t rows) {
    const auto plan = plan_for(d);
    return plan ? plan->scratch_floats(rows) : 0U;
}

cudaError_t kv_shadow_e4m3_rows(const AttentionDims& d, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, const KvShadowE4m3& sh,
                                const std::uint32_t* pos0_dev, std::uint32_t rows, cudaStream_t stream, const RowMap& rm) {
    const auto plan = plan_for(d);
    if (!plan || rows > kMaxRows) return cudaErrorInvalidValue;
    if (rm.slot || rm.self) return cudaErrorNotSupported;
    if (rows == 0) return cudaSuccess;
    const std::uint32_t warps = rows * d.kv_heads;
    shadow_rows_kernel<<<(warps + 7) / 8, 256, 0, stream>>>(d, k_cache, v_cache, sh.k8, sh.ks, sh.v8t, sh.vs, plan->padded_capacity,
                                                             DecodeRows{pos0_dev, rm.pos}, rows);
    return cudaGetLastError();
}

cudaError_t attention_decode8(const AttentionDims& d, const float* q, const GroupedView& qv, const float* gate, const GroupedView& gv,
                              const KvShadowE4m3& sh, const std::uint32_t* pos0_dev, std::uint32_t rows, float* out, float* scratch,
                              cudaStream_t stream, const RowMap& rm) {
    const auto plan = plan_for(d);
    if (!plan || rows == 0 || rows > kMaxRows || plan->scratch_floats(rows) == 0) return cudaErrorInvalidValue;
    if (rm.slot || rm.self) return cudaErrorNotSupported;  // the shadow has no slot dimension (attention.hpp KvShadowE4m3)
    if (auto e = cudaFuncSetAttribute(flash8_decode_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); e != cudaSuccess) return e;
    int dev = 0, sms = 0;
    if (auto e = cudaGetDevice(&dev); e != cudaSuccess) return e;
    if (auto e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev); e != cudaSuccess) return e;
    const std::uint32_t G = plan->group, mblocks = (rows * G + MB - 1) / MB;
    const std::size_t items_max = std::size_t{plan->splits} * d.kv_heads * mblocks;  // the grid is fixed per (capacity, rows): graph safe
    const std::uint32_t grid = static_cast<std::uint32_t>(std::min<std::size_t>(items_max, static_cast<std::size_t>(sms)));
    const std::size_t no = std::size_t{plan->splits} * d.kv_heads * static_cast<std::size_t>(rows) * G * D;
    float* part_o = scratch;
    auto* part_ml = reinterpret_cast<float2*>(scratch + no);
    const Shadow s{sh.k8, sh.ks, sh.v8t, sh.vs, plan->padded_capacity};
    const DecodeRows rp{pos0_dev, rm.pos};
    flash8_decode_kernel<<<grid, 256, SMEM, stream>>>(d, q, qv, s, rp, rows, part_o, part_ml, neutral_fp8_tail());
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    flash8_combine_kernel<<<rows * d.heads, D, 0, stream>>>(d, rp, rows, part_o, part_ml, gate, gv, out);
    return cudaGetLastError();
}

}  // namespace strix::cuda_core
