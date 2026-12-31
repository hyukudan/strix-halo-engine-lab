#pragma once

#include <strix/moe/w2_pair_block.cuh>
#include <bit>
#include <cstring>
#include <strix/weight/formats/scalar_float.hpp>

namespace strix::moe {
#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_PAIR_HD __host__ __device__ __forceinline__
#else
#define STRIX_PAIR_HD inline
#endif

// Routed rows have independent expert IDs, weights and activations. Grid Y
// indexes the flattened [token, choice] array, including nonlocal slots.
constexpr unsigned w2_pair_slots(unsigned rows, unsigned choices) {
    return (rows >= 1 && rows <= 4) && choices <= 65535U / rows ? rows * choices : 0U;
}

// Global IDs select resident experts in [first, first + count).
// Each output slot is overwritten. A null weights pointer means unit weights.
struct W2PairShard {
    unsigned first, count;
    const float* weights = nullptr;
    float accum_scale = 1.f;

    STRIX_PAIR_HD bool local(unsigned id, unsigned& index) const {
        if (id < first || id - first >= count) return false;
        index = id - first;
        return true;
    }

    STRIX_PAIR_HD float project(unsigned slot, float dot) const {
        return accum_scale * (weights ? weights[slot] : 1.f) * dot;
    }
};

// One row per compact expert, with disjoint masks covering the routed slots.
struct W2PairMasks {
    const std::uint64_t* masks = nullptr;
    const unsigned* count = nullptr;
    unsigned words = 0;
    unsigned* mates = nullptr;
};

namespace w2_pair_detail {
// Flatten expert and K block together. Each pair spans all output rows.
STRIX_PAIR_HD void pack_block(const std::uint8_t* src, std::uint8_t* planes,
                               std::size_t count, unsigned blocks, unsigned width, std::size_t idx) {
    const auto row = idx % width;
    const auto b = idx / width;
    const auto* raw = src + ((b / blocks * width + row) * blocks + b % blocks) * 17;
    planes[count * 16 + idx] = raw[0];
    for (unsigned j = 0; j < 16; ++j)
        planes[(b * 16 + j) * width + row] = raw[1 + j];
}

inline constexpr unsigned tile_rows = 128;
inline constexpr unsigned waves = 16;
inline constexpr unsigned max_slots = 65535U;
// Bound the per-CTA route scan. Pair consecutive occurrences in slot order.
// A follower returns itself, a singleton returns slots, a leader returns its mate.
constexpr bool admits_pairs(unsigned slots) { return slots >= 2 && slots <= 160; }

STRIX_PAIR_HD unsigned pair_mate(const unsigned* ids, unsigned slots, unsigned slot) {
    unsigned prior = 0;
    for (unsigned j = 0; j < slot; ++j) prior += ids[j] == ids[slot];
    if (prior & 1U) return slot;
    for (unsigned j = slot + 1; j < slots; ++j)
        if (ids[j] == ids[slot]) return j;
    return slots;
}

// Walk one expert in slot order, carrying an unmatched leader across words.
STRIX_PAIR_HD void emit_pair_mates(const std::uint64_t* mask, unsigned words,
                                   unsigned slots, unsigned* mates) {
    unsigned leader = slots;
    for (unsigned w = 0; w < words; ++w) {
        for (auto bits = mask[w]; bits; bits &= bits - 1) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
            const unsigned bit = unsigned(__ffsll(static_cast<long long>(bits)) - 1);
#else
            const unsigned bit = unsigned(std::countr_zero(bits));
#endif
            const unsigned slot = 64U * w + bit;
            if (slot >= slots) break;
            if (leader == slots) {
                leader = slot;
            } else {
                mates[leader] = slot;
                mates[slot] = slot;
                leader = slots;
            }
        }
    }
    if (leader != slots) mates[leader] = slots;
}

inline constexpr unsigned k_block = 32U;
inline constexpr unsigned max_mid_standard = 4096U;
inline constexpr unsigned max_mid_wide = 7168U;

constexpr bool admits_shape(unsigned mid, unsigned width, unsigned slots = 1U) noexcept {
    return slots && slots <= max_slots && width && width % tile_rows == 0U &&
           mid && mid % k_block == 0U && (mid <= max_mid_standard || mid == max_mid_wide);
}

inline bool aligned_tile(const std::uint8_t* codes, const std::uint8_t* exps, unsigned width) {
    return width % tile_rows == 0 &&
           ((reinterpret_cast<std::uintptr_t>(codes) | reinterpret_cast<std::uintptr_t>(exps)) & 3U) == 0;
}

inline bool admit_routed(const std::uint8_t* codes, const std::uint8_t* exps,
                         unsigned mid, unsigned width, const unsigned* ids, unsigned slots) {
    return codes && exps && ids && admits_shape(mid, width, slots) && aligned_tile(codes, exps, width);
}

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_PAIR_DEVICE __device__ __forceinline__
#else
#define STRIX_PAIR_DEVICE inline
#endif

STRIX_PAIR_DEVICE std::uint32_t load_four(const std::uint8_t* p) {
#if defined(__HIPCC__) || defined(__CUDACC__)
    return *reinterpret_cast<const std::uint32_t*>(p);
#else
    std::uint32_t word;
    std::memcpy(&word, p, sizeof(word));
    return word;
#endif
}

// CUDA trades registers for more independent loads per warp.
#if defined(__CUDACC__) && !defined(__HIPCC__)
inline constexpr bool batch_loads = true;
#else
inline constexpr bool batch_loads = false;
#endif

// Visit four lows before their highs, as in B17. Either scalar in a
// live pair may still be zero.
template<bool Batched = batch_loads, class Dot>
STRIX_PAIR_DEVICE void visit_four(const std::uint8_t* pair, unsigned width, unsigned nz, Dot& dot) {
    constexpr unsigned batch = Batched ? 16 : 4;
    const unsigned pm = (nz | (nz >> 16)) & 0xffffU;
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
    for (unsigned g = 0; g < 16; g += batch) {
        std::uint32_t words[batch];
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
        for (unsigned i = 0; i < batch; ++i)
            words[i] = (pm & (1U << (g+i))) ? load_four(pair + (g+i)*width) : 0U;
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
        for (unsigned i = 0; i < 2*batch; ++i) {
            const unsigned word = (i/8)*4 + i%4;
            const unsigned high = (i/4)%2;
            const unsigned t = g + word + high*16;
            if (nz & (1U << t)) dot.add(t, words[word] >> (4*high));
        }
    }
}
// One load per live packed word in the union. Never feed an inactive
// nibble to either dot, even when its partner uses the same byte.
template<class Dot>
struct PairDots {
    Dot& a;
    Dot& b;
    unsigned ma, mb;

    STRIX_PAIR_DEVICE void add(unsigned t, unsigned word) {
        if (ma & (1U << t)) a.add(t, word);
        if (mb & (1U << t)) b.add(t, word);
    }
};
#undef STRIX_PAIR_DEVICE
#undef STRIX_PAIR_HD

#if defined(__HIPCC__) || defined(__CUDACC__)
static __global__ void pack_planes(const std::uint8_t* src, std::uint8_t* planes,
                                   std::size_t count, unsigned blocks, unsigned width) {
    const auto idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) pack_block(src, planes, count, blocks, width, idx);
}

// Transpose partials back to the incumbent lane order before its XOR butterfly.
template<class... Route>
__device__ __forceinline__ void store_four(float (&acc)[4], float* out, Route... route) {
#if defined(__HIPCC__)
    // On 32 dword banks, adjacent rows use opposite bank parity for the two 16-lane reads.
    __shared__ float partial[4][waves][34];
#else
    __shared__ float partial[4][waves][33];
#endif
    const unsigned lane = threadIdx.x % waves;
    const unsigned row = threadIdx.x / waves;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
        partial[i][threadIdx.x / 32][threadIdx.x % 32] = acc[i];
    __syncthreads();
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        float v = partial[i][lane][row];
        for (unsigned offset = waves / 2; offset; offset >>= 1) {
#if defined(__HIPCC__)
            v += __shfl_xor(v, int(offset), waves);
#else
            v += __shfl_xor_sync(0xffffffffU, v, offset, waves);
#endif
        }
        if (!lane) {
            ((v = route.project(blockIdx.y, v)), ...);
            out[row*4+i] = v;
        }
    }
}

// HIP's two logical waves per physical wave retain independent b += 32
// sums. Their first XOR (offset 16) is local, leaving CUDA's 16-way tree.
template<class Dot, unsigned Groups, bool Paired, class... Route>
__device__ __forceinline__ void routed_four_impl(const std::uint8_t* codes, const std::uint8_t* exps,
                                            const float* x, float* y, unsigned mid,
                                            unsigned width, const unsigned* ids,
                                            unsigned mate, Route... route) {
    static_assert(!Paired || (!batch_loads && sizeof...(Route) == 0));
    const unsigned slot = blockIdx.y;
    const unsigned tile = blockIdx.x * tile_rows;
    const unsigned lane = threadIdx.x % 32;
    const unsigned row = tile + 4*lane;
    const unsigned blocks = mid / 32;
    unsigned expert = ids[slot];
    if constexpr (sizeof...(Route)) {
        static_assert(sizeof...(Route) == 1);
        // Uniform across the CTA. Skip all activation and weight reads.
        if (!(route.local(expert, expert) && ...)) {
            if (threadIdx.x < tile_rows)
                y[std::size_t(slot)*width + tile + threadIdx.x] = 0.f;
            return;
        }
    }
    const auto base = std::size_t(expert) * blocks;
    const float* other = x + std::size_t(mate) * mid;
    x += std::size_t(slot) * mid;
    float acc2[4]{};
    float acc[4]{};
#pragma unroll 1
    for (unsigned group = 0; group < Groups; ++group) {
        float sum[4]{}, sum2[4]{};
        constexpr unsigned stride = Groups*waves;
        constexpr unsigned depth = 8;
        const unsigned first = threadIdx.x/32 + group*waves;
        float pending[depth];
        if constexpr (batch_loads) {
#pragma unroll
            for (unsigned i = 0; i < depth; ++i) {
                const unsigned b = first + i*stride;
                pending[i] = b < blocks ? x[32*b + lane] : 0.f;
            }
        }
        for (unsigned b = first; b < blocks; b += stride) {
            float xl;
            if constexpr (batch_loads) {
                // Shift before the zero-mask skip. Only K > 4096 needs a refill.
                xl = pending[0];
#pragma unroll
                for (unsigned i = 1; i < depth; ++i)
                    pending[i-1] = pending[i];
                const unsigned next = b + depth*stride;
                pending[depth-1] = next < blocks ? x[32*next + lane] : 0.f;
            } else {
                xl = x[32*b + lane];
            }
            const unsigned nz = Dot::vote(xl);
            float xl2 = 0.f;
            unsigned nz2 = 0;
            if constexpr (Paired) {
                xl2 = other[32*b + lane];
                nz2 = Dot::vote(xl2);
            }
            if (!(nz | nz2)) continue;
            const auto scales = load_four(exps + (base+b)*width + row);
            Dot dot{xl};
            const auto* p = codes + (base+b)*16*width + row;
            if constexpr (Paired) {
                Dot dot2{xl2};
                PairDots<Dot> dots{dot, dot2, nz, nz2};
                visit_four(p, width, nz | nz2, dots);
#pragma unroll
                for (unsigned i = 0; i < 4; ++i)
                    if (nz2) sum2[i] += dot2.result(i) * weight::scalar_float::e8m0(std::uint8_t(scales >> (8*i)));
            } else {
                visit_four(p, width, nz, dot);
            }
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
                if (nz) sum[i] += dot.result(i) * weight::scalar_float::e8m0(std::uint8_t(scales >> (8*i)));
        }
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            acc[i] = group == 0 ? sum[i] : acc[i] + sum[i];
            if constexpr (Paired) acc2[i] = group == 0 ? sum2[i] : acc2[i] + sum2[i];
        }
    }
    if constexpr (Paired) {
        store_four(acc, y + std::size_t(slot)*width + tile);
        __syncthreads(); // All readers must finish before reusing partials.
        store_four(acc2, y + std::size_t(mate)*width + tile);
    } else {
        store_four(acc, y + std::size_t(slot)*width + tile, route...);
    }
}

template<class Dot, unsigned Groups, class... Route>
__device__ __forceinline__ void routed_four(const std::uint8_t* codes, const std::uint8_t* exps,
                                            const float* x, float* y, unsigned mid,
                                            unsigned width, const unsigned* ids, Route... route) {
    routed_four_impl<Dot, Groups, false>(codes, exps, x, y, mid, width, ids, blockIdx.y, route...);
}
#endif
} // namespace w2_pair_detail
} // namespace strix::moe
