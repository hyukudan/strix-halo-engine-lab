#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_B17_INLINE __device__ __forceinline__
#else
#define STRIX_B17_INLINE inline
#endif

namespace strix::moe_core::q8_1 {

STRIX_B17_INLINE std::uint32_t load_u32_unaligned(const std::uint8_t *p) {
    return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) |
           (std::uint32_t(p[2]) << 16) | (std::uint32_t(p[3]) << 24);
}

// Load 17-byte GGML MXFP4 block (1-byte e8m0 scale + 16-byte packed E2M1 codes)
// via 5 aligned 32-bit loads when at least 3 trailing bytes follow blk[16]
// (guaranteed whenever safe_tail == true: either b+1 < nblocks or a following row exists).
// Extracts e8m0 directly from a0 with zero extra memory ops on both HIP gfx11xx and CUDA.
STRIX_B17_INLINE void load_b17_e8m0_u32x4(
    const std::uint8_t *blk, bool safe_tail,
    std::uint8_t &e8m0,
    std::uint32_t &w0, std::uint32_t &w1, std::uint32_t &w2, std::uint32_t &w3) {
#if defined(__CUDACC__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    if (safe_tail) {
        const unsigned mis = static_cast<unsigned>(reinterpret_cast<std::uintptr_t>(blk) & 3U);
        const auto *ap = reinterpret_cast<const std::uint32_t *>(blk - mis);
        const std::uint32_t a0 = __ldg(ap + 0);
        const std::uint32_t a1 = __ldg(ap + 1);
        const std::uint32_t a2 = __ldg(ap + 2);
        const std::uint32_t a3 = __ldg(ap + 3);
        const std::uint32_t a4 = __ldg(ap + 4);
        e8m0 = static_cast<std::uint8_t>(a0 >> (mis << 3U));
#if defined(__CUDACC__)
        const unsigned sh = (mis + 1U) << 3U;
        w0 = __funnelshift_rc(a0, a1, sh);
        w1 = __funnelshift_rc(a1, a2, sh);
        w2 = __funnelshift_rc(a2, a3, sh);
        w3 = __funnelshift_rc(a3, a4, sh);
#elif defined(__gfx1151__) && defined(STRIX_MOE_B17_PERMUTE) && STRIX_MOE_B17_PERMUTE
        // The 17-byte stride cycles through all four alignments per wave.
        // Skip the scale and select bytes [mis+1, mis+4] from each pair.
        // At mis=3 selectors 4..7 take the entire upper word without a split.
        const unsigned sel = 0x04030201U + mis * 0x01010101U;
        w0 = __builtin_amdgcn_perm(a1, a0, sel);
        w1 = __builtin_amdgcn_perm(a2, a1, sel);
        w2 = __builtin_amdgcn_perm(a3, a2, sel);
        w3 = __builtin_amdgcn_perm(a4, a3, sel);
#else
        if (mis == 3U) {
            w0 = a1;
            w1 = a2;
            w2 = a3;
            w3 = a4;
        } else {
            const unsigned sh = mis + 1U;
            w0 = __builtin_amdgcn_alignbyte(a1, a0, sh);
            w1 = __builtin_amdgcn_alignbyte(a2, a1, sh);
            w2 = __builtin_amdgcn_alignbyte(a3, a2, sh);
            w3 = __builtin_amdgcn_alignbyte(a4, a3, sh);
        }
#endif
        return;
    }
#endif
#if defined(__HIPCC__) || defined(__CUDACC__)
    e8m0 = __ldg(blk);
#else
    (void)safe_tail;
    e8m0 = *blk;
#endif
    w0 = load_u32_unaligned(blk + 1);
    w1 = load_u32_unaligned(blk + 5);
    w2 = load_u32_unaligned(blk + 9);
    w3 = load_u32_unaligned(blk + 13);
}

// Experimental gfx1151 schedule. Keep the incumbent reader on other builds.
struct B17LaneReader {
    struct Block {
        std::uint8_t scale;
        std::uint32_t w0, w1, w2, w3;
    };
    struct RawBlock {
        const std::uint8_t *blk;
        std::uint32_t a0, a1, a2, a3, a4;
        unsigned mis;
        bool safe;
    };

    const std::uint8_t *row;
    unsigned count;
    bool following_row;
    bool aligned_origin;
#if defined(__gfx1151__) && defined(STRIX_MOE_B17_PREFETCH) && STRIX_MOE_B17_PREFETCH
    Block pending{};
#endif

    static STRIX_B17_INLINE B17LaneReader expert_row(
        const std::uint8_t *base, unsigned eid, unsigned r, unsigned rows,
        unsigned blocks, unsigned experts) {
        const std::size_t idx = std::size_t(eid) * rows + r;
        const bool following = experts ? idx + 1U < std::size_t(experts) * rows : r + 1U < rows;
        return {base + idx * blocks * 17U, blocks, following,
                (reinterpret_cast<std::uintptr_t>(base) & 3U) == 0U};
    }

    STRIX_B17_INLINE Block read(unsigned b) const {
        Block v;
        // An unaligned allocation cannot supply bytes before its first block.
        const bool safe = (aligned_origin || b != 0U) && (following_row || b + 1U < count);
        load_b17_e8m0_u32x4(row + std::size_t(b) * 17U, safe, v.scale, v.w0, v.w1, v.w2, v.w3);
        return v;
    }

    STRIX_B17_INLINE RawBlock read_raw(unsigned b) const {
        RawBlock r{};
        r.blk = row + std::size_t(b) * 17U;
        r.safe = (aligned_origin || b != 0U) && (following_row || b + 1U < count);
#if defined(__CUDACC__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
        if (r.safe) {
            r.mis = static_cast<unsigned>(reinterpret_cast<std::uintptr_t>(r.blk) & 3U);
            const auto *ap = reinterpret_cast<const std::uint32_t *>(r.blk - r.mis);
            r.a0 = __ldg(ap + 0);
            r.a1 = __ldg(ap + 1);
            r.a2 = __ldg(ap + 2);
            r.a3 = __ldg(ap + 3);
            r.a4 = __ldg(ap + 4);
            return r;
        }
#endif
        return r;
    }

    static STRIX_B17_INLINE Block decode_raw(const RawBlock &r) {
        Block v{};
#if defined(__CUDACC__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
        if (r.safe) {
            v.scale = static_cast<std::uint8_t>(r.a0 >> (r.mis << 3U));
#if defined(__CUDACC__)
            const unsigned sh = (r.mis + 1U) << 3U;
            v.w0 = __funnelshift_rc(r.a0, r.a1, sh);
            v.w1 = __funnelshift_rc(r.a1, r.a2, sh);
            v.w2 = __funnelshift_rc(r.a2, r.a3, sh);
            v.w3 = __funnelshift_rc(r.a3, r.a4, sh);
#elif defined(__gfx1151__) && defined(STRIX_MOE_B17_PERMUTE) && STRIX_MOE_B17_PERMUTE
            const unsigned sel = 0x04030201U + r.mis * 0x01010101U;
            v.w0 = __builtin_amdgcn_perm(r.a1, r.a0, sel);
            v.w1 = __builtin_amdgcn_perm(r.a2, r.a1, sel);
            v.w2 = __builtin_amdgcn_perm(r.a3, r.a2, sel);
            v.w3 = __builtin_amdgcn_perm(r.a4, r.a3, sel);
#else
            if (r.mis == 3U) {
                v.w0 = r.a1;
                v.w1 = r.a2;
                v.w2 = r.a3;
                v.w3 = r.a4;
            } else {
                const unsigned sh = r.mis + 1U;
                v.w0 = __builtin_amdgcn_alignbyte(r.a1, r.a0, sh);
                v.w1 = __builtin_amdgcn_alignbyte(r.a2, r.a1, sh);
                v.w2 = __builtin_amdgcn_alignbyte(r.a3, r.a2, sh);
                v.w3 = __builtin_amdgcn_alignbyte(r.a4, r.a3, sh);
            }
#endif
            return v;
        }
#endif
        load_b17_e8m0_u32x4(r.blk, false, v.scale, v.w0, v.w1, v.w2, v.w3);
        return v;
    }

    // Called in lane order b = lane, lane + 32, ... once per token chunk.
    STRIX_B17_INLINE Block take(unsigned b) {
#if defined(__gfx1151__) && defined(STRIX_MOE_B17_PREFETCH) && STRIX_MOE_B17_PREFETCH
        const Block current = b < 32U ? read(b) : pending;
        if (count - b > 32U) pending = read(b + 32U);
        return current;
#else
        return read(b);
#endif
    }
};

} // namespace strix::moe_core::q8_1

#undef STRIX_B17_INLINE
