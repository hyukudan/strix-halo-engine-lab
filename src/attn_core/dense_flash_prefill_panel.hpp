#pragma once
// Dense flash prefill for K16-panel producers and consumers.
#include "core/f16_panel.hpp"
#include "core/lds_barrier.hpp"
#include "strix/hip/legacy_intrinsics.hpp"

#if defined(__HIPCC__)
namespace strix::attn_core::dense::panel {

using namespace ::strix::core::f16_tile_gemm::panel;

// Flash attention, head dim Dim (multiple of 16, zero-padded beyond the model's head dim), Group
// query heads per KV head. One workgroup = 16 * QueryWaves rows x the Group query heads of one KV head (one
// wave each); key blocks of 32 in increasing order from key 0 (a row's result does not depend on
// the sequence length beyond its own key range). Causal: key <= query; otherwise key < rows.
// Scores and online softmax in FP32, P rounded to FP16 (the row sum uses the rounded P).
// Epilogue: o / l (* prescale) -> FP16 panels [K/16][rows][16] of the projection input, column
// h * out_dim + d for d < out_dim. q/k/v: [head][padded rows][Dim] FP16.
// Split: Q, K, V carry hi + lo FP16 planes (lo plane at +qplane / +kvplane elements, lo stored
// x 2^11 so that it stays in the FP16 normal range), P is split the same way. The lo cross terms
// are accumulated in their own chains, never in the hi chain:
//   S  = chain_kd(qh.kh) + 2^-11 * chain_kd(qh.kl', ql'.kh)
//   O += chain_kk(ph.vh) and, per block, 2^-11 * chain_kk(ph.vl', pl'.vh)      (lo.lo dropped)
// in that fixed order; the row sum uses ph + 2^-11 pl'.
// Optional per-launch probe. One 512-float record per key block of one row
// of head zero. It never mutates a device-global pointer.
struct Probe {
    float* data;
    unsigned row;
};
template <unsigned Dim, unsigned Group, bool Causal, bool Split, bool SplitS = Split, bool SplitO = Split,
          unsigned QueryWaves = 1, bool Trace = false>
__global__ __launch_bounds__(Group * QueryWaves * 32) void attention_kernel(const _Float16* q, const _Float16* k, const _Float16* v,
                                                              unsigned rows, unsigned padded, float scale,
                                                              unsigned out_dim, const float* prescale, _Float16* out,
                                                              std::size_t plane, std::size_t qplane, std::size_t kvplane, Probe probe) {
    static_assert(!Causal || QueryWaves == 1);  // all waves visit the same key blocks
    static_assert(Dim % 16 == 0 && (Split || (!SplitS && !SplitO)));
    constexpr unsigned DT = Dim / 16, threads = Group * QueryWaves * 32, NP = Split ? 2 : 1;
    constexpr float kLoInv = 1.0F / kLoScale;
    __shared__ _Float16 ks[NP][32][Dim];
    __shared__ _Float16 vt[NP][Dim][32];
    __shared__ _Float16 ps[NP][Group * QueryWaves][16][32];
    const unsigned tid = threadIdx.x, lane = tid % 32;
    const unsigned wave = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(tid / 32)));
    const unsigned q0 = (blockIdx.x * QueryWaves + (QueryWaves > 1 ? wave / Group : 0U)) * 16;
    const unsigned g = blockIdx.y, h = g * Group + (QueryWaves > 1 ? wave % Group : wave);
    // In a short final group the extra waves must also stage K and V. Their
    // output rows are suppressed and their speculative Q loads stay in range.
    const unsigned read_q = QueryWaves == 1 || q0 < rows ? q0 : 0U;
    // With split D128 the live output, probabilities and Q exceed the wave's
    // register budget. Park four high fragments per row in the unused LDS.
    // The first loop barrier publishes them. Each wave owns disjoint rows.
    constexpr unsigned parked = Causal && SplitO && Dim == 128 ? 4U : 0U;
    const _Float16* qrow = q + (std::size_t(h) * padded + read_q + lane % 16) * Dim;
    __shared__ volatile Vec4 cache[parked ? Group * 16 * parked * 2 : 1];
    const unsigned slot = (wave * 16U + lane % 16U) * parked * 2;
    if constexpr (parked != 0) {
        if (lane < 16) {
#pragma unroll
            for (unsigned j = 0; j < parked * 2; ++j)
                cache[slot + j] = reinterpret_cast<const Vec4*>(qrow)[j];
        }
    }
    Half16 aq[DT - parked];
#pragma unroll
    for (unsigned kd = parked; kd < DT; ++kd)
        aq[kd - parked] = *reinterpret_cast<const Half16*>(qrow + kd * 16);
    Float8 o[DT]{};
    float m[8], l[8];
#pragma unroll
    for (unsigned e = 0; e < 8; ++e) { m[e] = -INFINITY; l[e] = 0.0F; }
    const unsigned kend = Causal ? min(q0 + 16U, rows) : rows, blocks = (kend + 31U) / 32U;
    for (unsigned kb = 0; kb < blocks; ++kb) {
        core::lds_barrier();
        for (unsigned i = tid; i < NP * 32 * Dim / 8; i += threads) {  // 8 halves per step
            const unsigned pl = i / (32 * Dim / 8), j0 = i % (32 * Dim / 8);
            const unsigned key = j0 / (Dim / 8), d0 = (j0 % (Dim / 8)) * 8;
            const std::size_t src = pl * kvplane + (std::size_t(g) * padded + kb * 32 + key) * Dim + d0;
            // causal: keys past the tile's last query are masked for every row; load them as zeros so
            // that no WMMA ever sees their values (a zero P entry does not make the WMMA result
            // independent of the matching V entry on this hardware, see the probe notes)
            const bool dead = Causal && kb * 32 + key > q0 + 15U;
            *reinterpret_cast<Vec4*>(&ks[pl][key][d0]) = dead ? Vec4{} : *reinterpret_cast<const Vec4*>(k + src);
            const Vec4 vv = dead ? Vec4{} : *reinterpret_cast<const Vec4*>(v + src);
            const _Float16* vh = reinterpret_cast<const _Float16*>(&vv);
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) vt[pl][d0 + j][key] = vh[j];
        }
        core::lds_barrier();
        Float8 s[2];
#pragma unroll
        for (unsigned t = 0; t < 2; ++t) {
            s[t] = Float8{};
            Float8 lo{};
#pragma unroll
            for (unsigned kd = 0; kd < DT; ++kd) {
                const Half16 bh = *reinterpret_cast<const Half16*>(&ks[0][t * 16 + lane % 16][kd * 16]);
                Half16 qh;
                if (kd < parked) {
                    struct Pair { Vec4 a, b; };
                    qh = __builtin_bit_cast(Half16, (Pair{cache[slot + 2 * kd], cache[slot + 2 * kd + 1]}));
                } else {
                    qh = aq[kd - parked];
                }
                s[t] = STRIX_HIP_WMMA_F16(qh, bh, s[t]);
                if constexpr (SplitS) {
                    const Half16 bl = *reinterpret_cast<const Half16*>(&ks[NP - 1][t * 16 + lane % 16][kd * 16]);
                    const Half16 ql = *reinterpret_cast<const Half16*>(qrow + qplane + kd * 16);
                    lo = STRIX_HIP_WMMA_F16(qh, bl, lo);
                    lo = STRIX_HIP_WMMA_F16(ql, bh, lo);
                }
                if constexpr (Causal) __builtin_amdgcn_sched_barrier(0);
            }
            if (Trace && probe.data && h == 0)
#pragma unroll
                for (unsigned e = 0; e < 8; ++e)
                    if (q0 + 2 * e + lane / 16 == probe.row) probe.data[kb * 512 + 32 + t * 16 + lane % 16] = s[t][e];
            if constexpr (SplitS) {
                if (Trace && probe.data && h == 0)
#pragma unroll
                    for (unsigned e = 0; e < 8; ++e)
                        if (q0 + 2 * e + lane / 16 == probe.row) probe.data[kb * 512 + 64 + t * 16 + lane % 16] = lo[e];
#pragma unroll
                for (unsigned e = 0; e < 8; ++e) s[t][e] = s[t][e] + lo[e] * kLoInv;
            }
        }
#pragma unroll
        for (unsigned e = 0; e < 8; ++e) {
            __builtin_amdgcn_sched_barrier(0);
            const unsigned qi = q0 + 2 * e + lane / 16;
            float bm = -INFINITY;
#pragma unroll
            for (unsigned t = 0; t < 2; ++t) {
                const unsigned key = kb * 32 + t * 16 + lane % 16;
                const bool ok = Causal ? key <= qi : key < rows;
                const float val = ok ? s[t][e] * scale : -INFINITY;
                s[t][e] = val;
                bm = fmaxf(bm, val);
            }
            for (unsigned d = 1; d < 16; d <<= 1U) bm = fmaxf(bm, __shfl_xor(bm, d, 32));
            const float mn = fmaxf(m[e], bm);
            const float alpha = m[e] == -INFINITY ? 0.0F : expf(m[e] - mn);
            float sum = 0.0F;
#pragma unroll
            for (unsigned t = 0; t < 2; ++t) {
                const float p = s[t][e] == -INFINITY ? 0.0F : expf(s[t][e] - mn);
                const _Float16 ph = static_cast<_Float16>(p);
                ps[0][wave][2 * e + lane / 16][t * 16 + lane % 16] = ph;
                float pv = static_cast<float>(ph);
                if constexpr (SplitO) {
                    const _Float16 plo = static_cast<_Float16>((p - pv) * kLoScale);
                    ps[NP - 1][wave][2 * e + lane / 16][t * 16 + lane % 16] = plo;
                    pv = pv + static_cast<float>(plo) * kLoInv;
                }
                if (Trace && probe.data && h == 0 && qi == probe.row) {
                    probe.data[kb * 512 + t * 16 + lane % 16] = s[t][e];
                    probe.data[kb * 512 + 96 + t * 16 + lane % 16] = pv;
                }
                sum += pv;
            }
            for (unsigned d = 1; d < 16; d <<= 1U) sum += __shfl_xor(sum, d, 32);
            l[e] = l[e] * alpha + sum;
            m[e] = mn;
            if (Trace && probe.data && h == 0 && qi == probe.row && lane % 16 == 0) {
                probe.data[kb * 512 + 128] = mn;
                probe.data[kb * 512 + 129] = l[e];
            }
#pragma unroll
            for (unsigned dt = 0; dt < DT; ++dt) o[dt][e] *= alpha;
        }
        core::lds_barrier();
        Half16 aph[2], apl[2];
#pragma unroll
        for (unsigned kk = 0; kk < 2; ++kk) {
            aph[kk] = *reinterpret_cast<const Half16*>(&ps[0][wave][lane % 16][kk * 16]);
            if constexpr (SplitO) apl[kk] = *reinterpret_cast<const Half16*>(&ps[NP - 1][wave][lane % 16][kk * 16]);
        }
        // causal diagonal slice (keys q0..q0+15, masked per row above the diagonal): explicit FP32 sums
        // over each row's own keys 0..row, ascending, so masked V entries are never touched
        const unsigned diag_kk = Causal && kb * 32 <= q0 && q0 < kb * 32 + 32 ? (q0 - kb * 32) / 16 : 2U;
#pragma unroll
        for (unsigned dt = 0; dt < DT; ++dt) {
            __builtin_amdgcn_sched_barrier(0);
            Float8 lo{};
#pragma unroll
            for (unsigned kk = 0; kk < 2; ++kk) {
                if (kk == diag_kk) continue;
                const Half16 bh = *reinterpret_cast<const Half16*>(&vt[0][dt * 16 + lane % 16][kk * 16]);
                o[dt] = STRIX_HIP_WMMA_F16(aph[kk], bh, o[dt]);
                if constexpr (SplitO) {
                    const Half16 bl = *reinterpret_cast<const Half16*>(&vt[NP - 1][dt * 16 + lane % 16][kk * 16]);
                    lo = STRIX_HIP_WMMA_F16(aph[kk], bl, lo);
                    lo = STRIX_HIP_WMMA_F16(apl[kk], bh, lo);
                }
            }
            if constexpr (SplitO) {
#pragma unroll
                for (unsigned e = 0; e < 8; ++e) o[dt][e] = o[dt][e] + lo[e] * kLoInv;
            }
            if (diag_kk < 2U) {
                const unsigned d = dt * 16 + lane % 16;
#pragma unroll
                for (unsigned e = 0; e < 8; ++e) {
                    const unsigned row = 2 * e + lane / 16;  // tile row; keys q0..q0+row are visible
                    float acc = 0.0F;
                    for (unsigned j = 0; j <= row; ++j) {
                        const unsigned kc = diag_kk * 16 + j;
                        float pj = static_cast<float>(ps[0][wave][row][kc]);
                        float vj = static_cast<float>(vt[0][d][kc]);
                        if constexpr (SplitO) {
                            pj = pj + static_cast<float>(ps[NP - 1][wave][row][kc]) * kLoInv;
                            vj = vj + static_cast<float>(vt[NP - 1][d][kc]) * kLoInv;
                        }
                        acc = acc + pj * vj;
                    }
                    o[dt][e] = o[dt][e] + acc;
                }
            }
        }
        if (Trace && probe.data && h == 0)
#pragma unroll
            for (unsigned e = 0; e < 8; ++e)
                if (q0 + 2 * e + lane / 16 == probe.row)
#pragma unroll
                    for (unsigned dt = 0; dt < DT; ++dt) probe.data[kb * 512 + 256 + dt * 16 + lane % 16] = o[dt][e];
    }
#pragma unroll
    for (unsigned e = 0; e < 8; ++e) {
        __builtin_amdgcn_sched_barrier(0);
        const unsigned r = q0 + 2 * e + lane / 16;
        if (r >= rows) continue;
#pragma unroll
        for (unsigned dt = 0; dt < DT; ++dt) {
            const unsigned d = dt * 16 + lane % 16;
            if (d >= out_dim) continue;
            const unsigned c = h * out_dim + d;
            float val = o[dt][e] / l[e];
            if (prescale) val = val * prescale[c];
            put(out, (std::size_t(c / 16U) * rows + r) * 16U + c % 16U, val, plane);
        }
    }
}

}  // namespace strix::attn_core::dense::panel
#endif
