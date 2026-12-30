#pragma once
// H3 K1 has one online recurrence. A key walk supplies dense or validated
// LUT offsets. The step, tail masks, bound telemetry and partial layout agree.
#include "strix/hip/legacy_intrinsics.hpp"
#include "attn_core/wmma_types.hpp"
#include "core/lds_barrier.hpp"
#include "h3/attn/attn.hpp"

namespace strix::h3::attn::flash {

using u32x4 = attn_core::tile::U4;
using bf16x16 = attn_core::tile::Frag;
using f8 = attn_core::tile::Acc;
using core::lds_barrier;
typedef unsigned u32x8 __attribute__((ext_vector_type(8)));
typedef float f4 __attribute__((ext_vector_type(4)));

constexpr unsigned kVP = 72;  // V^T LDS pitch in halves (64 keys + 8)
// fp32(log2(e) / sqrt(D)) of the head dims the kernel is built for (sqrt(128) = 11.3137..., sqrt(64) = 8).
template <unsigned D> constexpr float scale_log2() {
    static_assert(D == 128U || D == 64U);
    return static_cast<float>(D == 128U ? 1.4426950408889634073599 / 11.313708498984760390231 : 1.4426950408889634073599 / 8.0);
}
// Telemetry bound: every 64-key step's max score s satisfies |s c| <= 2^15 (log2 units) under the operand contract
// (|s c| <= ||q|| ||k|| c <= 2^14, see attn.hpp); then mc = round(m c) is within 2^-10 of m c, so the p of the
// running maximum is within 2^(+-2^-10) of 1 (keys of a later step below that maximum may all have p ~ 0, which is
// the exact behaviour). A (row, head, block) with any step beyond it (or NaN) is counted once.
constexpr float kScoreBound = 32768.0F;

__device__ __forceinline__ u32x4 g16(const void* p) {
    return *reinterpret_cast<const __attribute__((address_space(1))) u32x4*>(reinterpret_cast<std::uintptr_t>(p));
}
__device__ __forceinline__ void s16(void* p, u32x4 v) {
    *reinterpret_cast<__attribute__((address_space(1))) u32x4*>(reinterpret_cast<std::uintptr_t>(p)) = v;
}
__device__ __forceinline__ void s16f(void* p, f4 v) {
    *reinterpret_cast<__attribute__((address_space(1))) f4*>(reinterpret_cast<std::uintptr_t>(p)) = v;
}
__device__ __forceinline__ f8 wmma(u32x8 a, u32x8 b, f8 c) {
    return attn_core::tile::mma<attn_core::tile::Operand::bf16>(__builtin_bit_cast(bf16x16, a), __builtin_bit_cast(bf16x16, b), c);
}
__device__ __forceinline__ float other_half(float x) {
    return __builtin_bit_cast(float, STRIX_HIP_EXCHANGE16(0U, __builtin_bit_cast(unsigned, x), false, false));
}
__device__ __forceinline__ float exp2_hw(float x) { return __builtin_amdgcn_exp2f(x); }
// RNE to bf16, two values packed (lo, hi). p is finite or NaN (NaN stays NaN).
__device__ __forceinline__ unsigned pack_bf16(float a, float b) {
    const unsigned ua = __builtin_bit_cast(unsigned, a), ub = __builtin_bit_cast(unsigned, b);
    const unsigned ra = ua + 0x7fffU + ((ua >> 16) & 1U), rb = ub + 0x7fffU + ((ub >> 16) & 1U);
    return __builtin_amdgcn_perm(rb, ra, 0x07060302U);
}
__device__ __forceinline__ unsigned short bf16_rne(float a) {
    const unsigned u = __builtin_bit_cast(unsigned, a);
    if ((u & 0x7fffffffU) > 0x7f800000U) return static_cast<unsigned short>((u >> 16) | 0x40U);
    return static_cast<unsigned short>((u + 0x7fffU + ((u >> 16) & 1U)) >> 16);
}
// Merge weight of a slot: an empty partial (mc = -inf, l = 0, o = 0) weighs 0, also when every slot is empty.
__device__ __forceinline__ float slot_weight(float mc, float M) { return mc == -__builtin_inff() ? 0.0F : exp2_hw(mc - M); }
// out = O / L, and 0 when L == 0 (every slot empty).
__device__ __forceinline__ float normalise(float O, float L) { return L == 0.0F ? 0.0F : O / L; }
// The canonical finalisation of one merged value set (shared by the merge and the fused path so their bits agree).
__device__ __forceinline__ void store_out8(const Output& out, std::uint64_t index, const float* v) {
    unsigned w[4];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) w[i] = static_cast<unsigned>(bf16_rne(v[2 * i])) | (static_cast<unsigned>(bf16_rne(v[2 * i + 1])) << 16);
    s16(out.out + index, u32x4{w[0], w[1], w[2], w[3]});
    if (out.out_f32) {
        s16f(out.out_f32 + index, f4{v[0], v[1], v[2], v[3]});
        s16f(out.out_f32 + index + 4, f4{v[4], v[5], v[6], v[7]});
    }
}

// A operand row order: lane m of a 16-row fragment holds row 8 (m & 1) + (m >> 1). The tiles are stored in LDS with
// row r of each 16-row group at slot slot(r) = 2 (r & 7) + (r >> 3) (the inverse), so a fragment reads 16
// consecutive LDS rows (b128 reads of 8 consecutive rows start on distinct 4-bank groups for both pitches).
__device__ __forceinline__ unsigned slot(unsigned r) { return (r & ~15U) + 2U * (r & 7U) + ((r >> 3U) & 1U); }

// Ablate (bench only, wrong results): 1 no softmax VALU, 2 no K/V tile loads after the first, 4 no PV WMMA, 8 no QK WMMA.
// D: head dim (128 for the DiT, 64 for the VAE decoder), a multiple of 32.
// W: waves per work-group (8: 128 query rows, 16: 256 rows); a row's arithmetic does not depend on W.
// Early issues next K before QK and next V before softmax (both before
// QK on the grid single-buffer default). Late loads after softmax. Same values.
// Persistent: a grid of (resident work-groups) walks the (block, head, row tile) items in that order, item g + k G
// on work-group g, so the work-groups of a round start together and stream the same K/V tiles at about the same
// time (L2 reuse) instead of drifting apart head by head. Scheduling only: same values.
// PP (ping-pong): two K/V tile buffers in LDS, unpadded rows with 16-byte chunks XOR-swizzled by the row
// (K: chunk ^ (row % chunks), V^T: chunk ^ ((row / 2) % 8)), 64 KB per work-group; the next tile is stored into the
// other buffer during the current step and each step ends with ONE barrier. Same values in the same order.
// Tune (scheduling only, same values): 4 = swizzled unpadded K / V^T rows in a single buffer (layout probe);
// bit 0 builds P^T with v_permlanex16 + selects (VALU) instead of ds_swizzle
// (keeps the LGKM queue for the K / V^T fragment reads); bit 1 interleaves each WMMA with the next fragment's two
// ds_read_b128 (sched_group_barrier), so fragment reads run one WMMA ahead.
template <unsigned D, bool Fused, unsigned Ablate, unsigned W, bool Early, bool Persistent, bool PP, unsigned Tune,
          class Walk, class Args, bool TailPool = false>
__device__ __forceinline__ void run(const Args& a) {
    static_assert(D % 32U == 0U && D <= 128U && (W == 8U || W == 16U));
    constexpr float kC = scale_log2<D>();
    // With one independent item the grid can prefetch both K and V
    // immediately. Bound fragment lifetimes more tightly for the
    // persistent, two-buffer and late schedules.
    constexpr bool ahead = Early && !Persistent && !PP && Tune == 0U;
    constexpr unsigned kThreads = 32U * W, kRowsWg = 16U * W;
    // K LDS pitch, dim chunks (WMMA K16), staging chunks per thread, 16-byte chunks per key row
    constexpr unsigned kKP = D + 8U, NC = D / 16U, NS = 8U * D / kThreads, KCH = D / 8U;
    constexpr bool SW = PP || (Tune & 4U) != 0U;  // swizzled unpadded rows (ping-pong, or tune bit 2 with one buffer)
    constexpr unsigned kKPitch = SW ? D : kKP, kVPitch = SW ? 64U : kVP, KT = 64U * kKPitch, VT = D * kVPitch, NBUF = PP ? 2U : 1U;
    __shared__ __align__(16) unsigned short smem[NBUF * (KT + VT)];
    unsigned short* const ks = smem;            // K buffer b at ks + b KT
    unsigned short* const vs = smem + NBUF * KT;  // V^T buffer b at vs + b VT
    // LDS half index of 16-byte chunk `chunk` of LDS row R
    const auto kaddr = [](unsigned R, unsigned chunk) { return R * kKPitch + 8U * (SW ? (chunk ^ (R & (KCH - 1U))) : chunk); };
    const auto vaddr = [](unsigned R, unsigned chunk) { return R * kVPitch + 8U * (SW ? (chunk ^ ((R >> 1U) & 7U)) : chunk); };
    const auto frag = [](const unsigned short* base, unsigned lo, unsigned hi) {
        const u32x4 x = *reinterpret_cast<const u32x4*>(base + lo), y = *reinterpret_cast<const u32x4*>(base + hi);
        return u32x8{x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
    };
    const unsigned tid = threadIdx.x, lane = tid & 31U, n = lane & 15U, hh = lane >> 4U;
    const unsigned wave = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(tid >> 5U)));
    const unsigned tiles = (a.q.rows + kRowsWg - 1U) / kRowsWg, per_z = tiles * a.q.heads;
    unsigned items = 1U;
    if constexpr (Persistent) items = per_z * a.nz;
#pragma unroll 1
    for (unsigned item = Persistent ? blockIdx.x : 0U; item < (Persistent ? items : 1U); item += Persistent ? gridDim.x : 1U) {
    if (Persistent && item != blockIdx.x) lds_barrier();  // the previous item's LDS reads are done
    const unsigned head = Persistent ? item % per_z / tiles : blockIdx.y, z = Persistent ? item / per_z : blockIdx.z;
    unsigned tile_base = 0U;
    if constexpr (TailPool) tile_base = a.tile0;
    const unsigned tile = Persistent ? item % tiles : (tile_base + blockIdx.x);
    const auto& kb = a.blocks[z];
    const std::uint16_t* kp = kb.k;
    const std::uint16_t* vp = kb.vt;
    const std::uint64_t k_hs = kb.k_hs, k_rs = kb.k_rs, vt_hs = kb.vt_hs, vt_ds = kb.vt_ds;
    const unsigned keys = kb.keys;
    if (keys) { kp += head * k_hs; vp += head * vt_hs; }
    const unsigned rows = a.q.rows, row = tile * kRowsWg + wave * 16U + n;
    const bool row_ok = row < rows;

    // Half-waves consume the same Q row. Keep half of each fragment
    // resident per lane and expand only the current K16 slice.
    u32x4 qf[NC];
    const std::uint16_t* qr = a.q.q + head * a.q.q_hs + static_cast<std::uint64_t>(row_ok ? row : 0U) * a.q.q_rs;
#pragma unroll
    for (unsigned c = 0; c < NC; ++c) qf[c] = row_ok ? g16(qr + 16U * c + 8U * hh) : u32x4{};
    // Keep only the unexpanded halves live across the loop. The empty
    // asm is a compiler dependency and emits no device instruction.
    const auto query = [&](unsigned c) {
        u32x4 v = qf[c];
        asm volatile("" : "+v"(v));
        u32x8 r;
#pragma unroll
        for (unsigned i = 0; i < 4U; ++i) {
            r[i] = static_cast<unsigned>(__builtin_amdgcn_ds_swizzle(static_cast<int>(v[i]), 0x000f));
            r[i + 4U] = static_cast<unsigned>(__builtin_amdgcn_ds_swizzle(static_cast<int>(v[i]), 0x020f));
        }
        return r;
    };

    // Staging: K tile = 64 keys x 16 chunks of 16 B; V^T tile = 128 dims x 8 chunks of 16 B; 4 chunks per thread each.
    u32x4 pre[NS], vpre[NS];
    const auto load_k = [&](unsigned key0) {
#pragma unroll
        for (unsigned i = 0; i < NS; ++i) {
            const unsigned c = tid + kThreads * i, key = key0 + c / KCH, part = c % KCH;
            pre[i] = key < keys ? g16(kp + key * k_rs + 8U * part) : u32x4{0, 0, 0, 0};
        }
    };
    const auto store_k = [&](unsigned buf) {
#pragma unroll
        for (unsigned i = 0; i < NS; ++i) {
            const unsigned c = tid + kThreads * i;
            *reinterpret_cast<u32x4*>(ks + buf * KT + kaddr(slot(c / KCH), c % KCH)) = pre[i];
        }
    };
    const auto load_v = [&](unsigned key0) {
#pragma unroll
        for (unsigned i = 0; i < NS; ++i) {
            const unsigned c = tid + kThreads * i, d = c >> 3U, j = key0 + 8U * (c & 7U);
            u32x4 x{0, 0, 0, 0};
            if (j < keys) {
                x = g16(vp + d * vt_ds + j);
                if (j + 8U > keys) {  // the block's last chunk: keys >= keys are zero
                    const unsigned cnt = keys - j;
#pragma unroll
                    for (unsigned w = 0; w < 4; ++w) {
                        const unsigned keep = 2U * w + 1U < cnt ? 0xffffffffU : 2U * w < cnt ? 0x0000ffffU : 0U;
                        x[w] &= keep;
                    }
                }
            }
            vpre[i] = x;
        }
    };
    const auto store_v = [&](unsigned buf) {
#pragma unroll
        for (unsigned i = 0; i < NS; ++i) {
            const unsigned c = tid + kThreads * i;
            *reinterpret_cast<u32x4*>(vs + buf * VT + vaddr(slot(c >> 3U), c & 7U)) = vpre[i];
        }
    };

    f8 o[NC];
#pragma unroll
    for (unsigned d = 0; d < NC; ++d) o[d] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    const float ninf = -__builtin_inff();
    float m = ninf, mc = ninf, lh = 0.0F;
    bool out_of_bound = false;  // latched: some step's max score beyond kScoreBound (telemetry only)
    Walk walk;
    walk.begin(a, z, tile * a.q.heads + head, keys);
    int current = walk.next();
    const unsigned ka = n;  // LDS row of this lane within a 16-row fragment (see slot())
    if (current >= 0) {
        load_k(64U * static_cast<unsigned>(current));
        store_k(0);
        load_v(64U * static_cast<unsigned>(current));
        store_v(0);
        lds_barrier();
    }
#pragma unroll 1
    for (unsigned step = 0; current >= 0; ++step) {
        const unsigned key0 = static_cast<unsigned>(current) * 64U;
        current = walk.next();
        const bool more = (Ablate & 2U) == 0U && current >= 0;
        const unsigned key_next = static_cast<unsigned>(current) * 64U;
        const unsigned cur = PP ? (step & 1U) : 0U;
        if ((Early || PP) && more) {
            load_k(key_next);
            if constexpr (ahead) load_v(key_next);
        }
        // S^T: 4 key tiles, K16 dim chunks ascending per accumulator.
        // VMEM and LDS scheduling must not pull the entire fragment set
        // live. The ahead schedule fences pairs of QK and groups of four
        // PV instructions on W8. W16 and the other schedules bound PV
        // live ranges with a pairwise accumulator dependency.
        f8 s[4];
#pragma unroll
        for (unsigned t = 0; t < 4; ++t) s[t] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        if constexpr ((Ablate & 8U) == 0U) {
#pragma unroll
            for (unsigned c = 0; c < NC; ++c) {
                const u32x8 q = query(c);
#pragma unroll
                for (unsigned t = 0; t < 4; ++t) {
                    s[t] = wmma(frag(ks + cur * KT, kaddr(16U * t + ka, 2U * c), kaddr(16U * t + ka, 2U * c + 1U)), q, s[t]);
                    if constexpr (ahead) {
                        if ((t + 1U) % 2U == 0U) __builtin_amdgcn_sched_barrier(0);
                    } else if ((t & 1U) != 0U) asm volatile("" : "+v"(s[t - 1U]), "+v"(s[t]) : : "memory");
                }
            }
            if constexpr ((Tune & 2U) != 0U) {
                __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);  // the first two fragments' reads
#pragma unroll
                for (unsigned i = 0; i < 4U * NC; ++i) {
                    __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);  // WMMA i
                    __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);  // reads of fragment i + 2
                }
            }
        } else {
#pragma unroll
            for (unsigned t = 0; t < 4; ++t)
#pragma unroll
                for (unsigned e = 0; e < 8; ++e) s[t][e] = __builtin_bit_cast(float, query(t)[e] & 0x3f00ffffU) + static_cast<float>(ks[ka + t]);
        }
        if (!ahead && (Early || PP) && more) load_v(key_next);
        if (key0 + 64U > keys) {
#pragma unroll
            for (unsigned t = 0; t < 4; ++t)
#pragma unroll
                for (unsigned e = 0; e < 8; ++e) s[t][e] = key0 + 16U * t + 8U * hh + e < keys ? s[t][e] : ninf;
        }
        float alpha = 1.0F, sum = 0.0F;
        unsigned x[4][4];
        if constexpr ((Ablate & 1U) != 0U) {
#pragma unroll
            for (unsigned t = 0; t < 4; ++t)
#pragma unroll
                for (unsigned j = 0; j < 4; ++j) x[t][j] = __builtin_bit_cast(unsigned, s[t][2 * j]) ^ __builtin_bit_cast(unsigned, s[t][2 * j + 1]);
        } else {
        float mx = s[0][0];
#pragma unroll
        for (unsigned t = 0; t < 4; ++t)
#pragma unroll
            for (unsigned e = 0; e < 8; ++e) mx = __builtin_fmaxf(mx, s[t][e]);
        mx = __builtin_fmaxf(mx, other_half(mx));
        out_of_bound |= !(__builtin_fabsf(mx * kC) <= kScoreBound);
        const float m_new = __builtin_fmaxf(m, mx), mc_new = m_new * kC;
        const bool none = mc_new == ninf;  // no key seen yet: p = 0, alpha = 1
        alpha = none ? 1.0F : exp2_hw(mc - mc_new);
        const float mc_sub = none ? 0.0F : mc_new;
#pragma unroll
        for (unsigned t = 0; t < 4; ++t) {
            float p[8];
#pragma unroll
            for (unsigned e = 0; e < 8; ++e) {
                p[e] = exp2_hw(__builtin_fmaf(s[t][e], kC, -mc_sub));
                sum = sum + p[e];
            }
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) x[t][j] = pack_bf16(p[2 * j], p[2 * j + 1]);
        }
        lh = lh * alpha;
        lh = lh + sum;
        m = m_new;
        mc = mc_new;
        }
        if constexpr (PP) {
            if (more) {  // the other buffer: its readers (step - 1) passed the previous barrier
                store_k(cur ^ 1U);
                store_v(cur ^ 1U);
            }
        } else {
            if (!Early && more) load_k(key_next);
            lds_barrier();  // A: every wave is done with K(step)
            if (more) {
                store_k(0);
                if (!Early) load_v(key_next);
            }
        }
        if (STRIX_HIP_BALLOT32(alpha != 1.0F) != 0U) {
#pragma unroll
            for (unsigned d = 0; d < NC; ++d)
#pragma unroll
                for (unsigned e = 0; e < 8; ++e) o[d][e] = o[d][e] * alpha;
        }
#pragma unroll
        for (unsigned t = 0; t < 4; ++t) {
            u32x8 f;
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                if constexpr ((Tune & 1U) != 0U) {
                    // the other half-wave's packed pair: lanes < 16 hold keys 2j, 2j+1 (low half), lanes >= 16 keys 8+2j, 9+2j
                    const unsigned xp = STRIX_HIP_EXCHANGE16(0U, x[t][j], false, false);
                    f[j] = hh ? xp : x[t][j];
                    f[4 + j] = hh ? x[t][j] : xp;
                } else {
                    f[j] = static_cast<unsigned>(__builtin_amdgcn_ds_swizzle(static_cast<int>(x[t][j]), 0x000f));      // keys 2j, 2j+1
                    f[4 + j] = static_cast<unsigned>(__builtin_amdgcn_ds_swizzle(static_cast<int>(x[t][j]), 0x020f));  // keys 8+2j, 9+2j
                }
            }
            if constexpr ((Ablate & 4U) == 0U) {
#pragma unroll
                for (unsigned d = 0; d < NC; ++d) {
                    o[d] = wmma(frag(vs + cur * VT, vaddr(16U * d + ka, 2U * t), vaddr(16U * d + ka, 2U * t + 1U)), f, o[d]);
                    if constexpr (ahead && W == 8U) {
                        if ((d + 1U) % 4U == 0U) __builtin_amdgcn_sched_barrier(0);
                    } else if ((d & 1U) != 0U) asm volatile("" : "+v"(o[d - 1U]), "+v"(o[d]) : : "memory");
                }
                if constexpr ((Tune & 2U) != 0U) {
                    __builtin_amdgcn_sched_group_barrier(0x100, 4, 1);
#pragma unroll
                    for (unsigned i = 0; i < NC; ++i) {
                        __builtin_amdgcn_sched_group_barrier(0x008, 1, 1);
                        __builtin_amdgcn_sched_group_barrier(0x100, 2, 1);
                    }
                }
            } else {
                o[t % NC][0] = o[t % NC][0] + __builtin_bit_cast(float, (f[0] ^ f[5]) & 0x3f00ffffU);
            }
        }
        lds_barrier();  // B: every wave is done with V(step); K(step + 1) is visible (PP: both tiles of step + 1)
        if (!PP && more) store_v(0);
    }
    walk.finish(a);
    const float l = lh + other_half(lh);
    {   // telemetry (not a reduction): rows whose scaled running max leaves the qualified bound, or is NaN
        unsigned* bound = a.p.bound_rows;
        if constexpr (Fused) bound = a.out.bound_rows;
        if (bound && row_ok && hh == 0U && out_of_bound) atomicAdd(bound, 1U);
    }
    if (row_ok) {
    if constexpr (Fused) {
        // == launch_merge with one slot: M = mc, e = exp2(mc - M), L = l e, O = o e, out = O / L.
        const float M = mc, eb = slot_weight(mc, M), L = l * eb;
        const std::uint64_t base = static_cast<std::uint64_t>(row) * a.out.out_rs + head * D + 8U * hh;
#pragma unroll
        for (unsigned d = 0; d < NC; ++d) {
            float v[8];
#pragma unroll
            for (unsigned e = 0; e < 8; ++e) {
                const float O = o[d][e] * eb;
                v[e] = normalise(O, L);
            }
            store_out8(a.out, base + 16U * d, v);
        }
    } else {
        const std::uint64_t pr = (static_cast<std::uint64_t>(a.slot0 + z) * a.p.heads + head) * a.p.rows + row;
        float* op = a.p.o + pr * D + 8U * hh;
#pragma unroll
        for (unsigned d = 0; d < NC; ++d) {
            s16f(op + 16U * d, f4{o[d][0], o[d][1], o[d][2], o[d][3]});
            s16f(op + 16U * d + 4U, f4{o[d][4], o[d][5], o[d][6], o[d][7]});
        }
        if (hh == 0U) {
            a.p.ml[2U * pr] = mc;
            a.p.ml[2U * pr + 1U] = l;
        }
    }
    }  // row_ok
    }  // items
}

}  // namespace strix::h3::attn::flash
