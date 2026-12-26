// Shared CUDA (sm_80+ BF16, sm_89+/sm_120a FP8 & NVFP4) model-agnostic device-side CSR builder
// and grouped MoE Tensor Core GEMM kernels.

#include "moe_grouped_csr.cuh"

#include "lowprec/fp8_mma.cuh"
#include "ptx.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strix::cuda::core::moe_grouped_csr {
namespace {

constexpr std::size_t kAlign256 = 256U;
constexpr std::size_t align_up(std::size_t n, std::size_t a) noexcept {
    return (n + a - 1U) & ~(a - 1U);
}

constexpr unsigned kCsrWarps = 8U;  // 256 threads / 32 lanes
constexpr std::uint32_t kMaxCsrMultiBlocks = 64U;
constexpr std::uint32_t kCsrMultiMinAssign = 4096U;
constexpr std::uint32_t kCsrAssignPerBlock = 1024U;
constexpr std::uint32_t kCsrScanBlocksPerWarpMax = kMaxCsrMultiBlocks / kCsrWarps;
constexpr std::uint32_t kCsrMultiScanMinCells = 8192U;  // E * num_blocks threshold for multi-CTA block prefix
static_assert(kMaxCsrMultiBlocks == kCsrWarps * kCsrScanBlocksPerWarpMax,
              "kMaxCsrMultiBlocks must be divisible by kCsrWarps");
static_assert(kMaxFastExperts <= 1024U, "packed scatter cache assumes expert index fits in 10 bits");

constexpr std::uint32_t csr_multi_blocks_for(std::uint32_t rows, std::uint32_t top_k,
                                             std::uint32_t experts) noexcept {
    const std::uint64_t assign = static_cast<std::uint64_t>(rows) * top_k;
    if (experts == 0U || experts > kMaxFastExperts || assign < kCsrMultiMinAssign) return 0U;
    const std::uint64_t blocks = assign / kCsrAssignPerBlock;
    if (blocks < 2U) return 0U;
    return static_cast<std::uint32_t>((blocks < kMaxCsrMultiBlocks) ? blocks : kMaxCsrMultiBlocks);
}

// ============================================================================================================
// 1. Deterministic Warp-Parallel Device CSR Builder (Single-CTA & Multi-CTA)
//    Preserves exact ascending (row, slot) order within every expert bucket.
//    Emits sorted_tok_idx[pos] = flat / top_k and tok_to_sorted[flat] = pos.
// ============================================================================================================

__global__ __launch_bounds__(256) void build_csr_hist_kernel(
    const std::uint32_t* __restrict__ routes, std::uint32_t total, std::uint32_t experts,
    std::uint32_t num_blocks, std::uint32_t* __restrict__ block_counts) {
    __shared__ std::uint32_t s_counts[kMaxFastExperts];
    const unsigned t = threadIdx.x;
    const unsigned w = t >> 5U;
    const unsigned lane = t & 31U;
    const std::uint32_t b = blockIdx.x;

    for (std::uint32_t e = t; e < experts; e += 256U) s_counts[e] = 0U;
    __syncthreads();

    const std::uint32_t per_block = (total + num_blocks - 1U) / num_blocks;
    const std::uint64_t bb64 = static_cast<std::uint64_t>(b) * per_block;
    const std::uint64_t be64 = static_cast<std::uint64_t>(b + 1U) * per_block;
    const std::uint32_t b_begin = (bb64 < total) ? static_cast<std::uint32_t>(bb64) : total;
    const std::uint32_t b_end = (be64 < total) ? static_cast<std::uint32_t>(be64) : total;

    for (std::uint32_t base = b_begin + w * 32U; base < b_end; base += 256U) {
        const std::uint32_t i = base + lane;
        const bool in_range = (i < b_end);
        const std::uint32_t e = in_range ? routes[i] : 0xFFFFFFFFU;
        const bool valid = in_range && (e < experts);
        const unsigned active = __ballot_sync(0xFFFFFFFFU, valid);
        if (valid) {
            const unsigned match = __match_any_sync(active, e);
            const unsigned leader = static_cast<unsigned>(__ffs(static_cast<int>(match)) - 1);
            if (lane == leader) {
                atomicAdd(&s_counts[e], static_cast<std::uint32_t>(__popc(match)));
            }
        }
    }
    __syncthreads();

    std::uint32_t* dst = block_counts + static_cast<std::size_t>(b) * experts;
    for (std::uint32_t e = t; e < experts; e += 256U) dst[e] = s_counts[e];
}

__device__ __forceinline__ std::uint32_t scan_block_counts_tile32(
    std::uint32_t* __restrict__ block_counts, std::uint32_t experts,
    std::uint32_t e_base, std::uint32_t b_begin, std::uint32_t b_end,
    unsigned w, unsigned lane, std::uint32_t (&s_bpart)[kCsrWarps][32U]) {
    const std::uint32_t e = e_base + lane;
    std::uint32_t vals[kCsrScanBlocksPerWarpMax];
    std::uint32_t local_sum = 0U;
    if (e < experts) {
#pragma unroll
        for (std::uint32_t k = 0U; k < kCsrScanBlocksPerWarpMax; ++k) {
            const std::uint32_t b = b_begin + k;
            if (b < b_end) {
                const std::uint32_t c = block_counts[static_cast<std::size_t>(b) * experts + e];
                vals[k] = c;
                local_sum += c;
            }
        }
    }
    s_bpart[w][lane] = local_sum;
    __syncthreads();

    std::uint32_t w_base = 0U;
    std::uint32_t e_total = 0U;
#pragma unroll
    for (unsigned u = 0U; u < kCsrWarps; ++u) {
        const std::uint32_t part = s_bpart[u][lane];
        if (u == w) w_base = e_total;
        e_total += part;
    }

    if (e < experts) {
        std::uint32_t run = w_base;
#pragma unroll
        for (std::uint32_t k = 0U; k < kCsrScanBlocksPerWarpMax; ++k) {
            const std::uint32_t b = b_begin + k;
            if (b < b_end) {
                block_counts[static_cast<std::size_t>(b) * experts + e] = run;
                run += vals[k];
            }
        }
    }
    return e_total;
}

__device__ __forceinline__ void finish_expert_and_tile_scan(
    std::uint32_t experts, const CsrPlan& csr, unsigned t, unsigned w, unsigned lane,
    std::uint32_t (&s_offsets)[kMaxFastExperts + 1U],
    std::uint32_t (&s_tile_base)[kMaxFastExperts + 1U],
    std::uint32_t (&s_wsum_off)[kCsrWarps],
    std::uint32_t (&s_wsum_tile)[kCsrWarps],
    std::uint32_t& s_chunk_off,
    std::uint32_t& s_chunk_tile,
    bool write_counts) {
    const std::uint32_t tile_m = csr.tile_m;
    std::uint32_t carry_off = 0U;
    std::uint32_t carry_tile = 0U;
    for (std::uint32_t chunk_base = 0U; chunk_base < experts; chunk_base += 256U) {
        const std::uint32_t e = chunk_base + t;
        const std::uint32_t v_off = (e < experts) ? s_offsets[e] : 0U;
        const std::uint32_t v_tile = (e < experts) ? s_tile_base[e] : 0U;

        std::uint32_t inc_off = v_off;
        std::uint32_t inc_tile = v_tile;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const std::uint32_t up_off = __shfl_up_sync(0xFFFFFFFFU, inc_off, d);
            const std::uint32_t up_tile = __shfl_up_sync(0xFFFFFFFFU, inc_tile, d);
            if (lane >= static_cast<unsigned>(d)) {
                inc_off += up_off;
                inc_tile += up_tile;
            }
        }
        if (lane == 31U) {
            s_wsum_off[w] = inc_off;
            s_wsum_tile[w] = inc_tile;
        }
        __syncthreads();

        if (w == 0U) {
            const std::uint32_t wo = (lane < kCsrWarps) ? s_wsum_off[lane] : 0U;
            const std::uint32_t wt = (lane < kCsrWarps) ? s_wsum_tile[lane] : 0U;
            std::uint32_t io = wo;
            std::uint32_t it = wt;
#pragma unroll
            for (int d = 1; d < static_cast<int>(kCsrWarps); d <<= 1) {
                const std::uint32_t uo = __shfl_up_sync(0xFFFFFFFFU, io, d);
                const std::uint32_t ut = __shfl_up_sync(0xFFFFFFFFU, it, d);
                if (lane >= static_cast<unsigned>(d)) {
                    io += uo;
                    it += ut;
                }
            }
            if (lane < kCsrWarps) {
                s_wsum_off[lane] = io - wo;
                s_wsum_tile[lane] = it - wt;
            }
            if (lane == kCsrWarps - 1U) {
                s_chunk_off = io;
                s_chunk_tile = it;
            }
        }
        __syncthreads();

        if (e < experts) {
            const std::uint32_t ex_off = carry_off + s_wsum_off[w] + (inc_off - v_off);
            const std::uint32_t ex_tile = carry_tile + s_wsum_tile[w] + (inc_tile - v_tile);
            if (write_counts) csr.counts[e] = v_off;
            csr.offsets[e] = ex_off;
            s_offsets[e] = ex_off;
            s_tile_base[e] = ex_tile;
        }
        carry_off += s_chunk_off;
        carry_tile += s_chunk_tile;
        __syncthreads();
    }

    const std::uint32_t clamped_tiles = (carry_tile <= csr.max_tiles) ? carry_tile : csr.max_tiles;
    if (t == 0U) {
        s_offsets[experts] = carry_off;
        s_tile_base[experts] = carry_tile;
        csr.offsets[experts] = carry_off;
        csr.tile_begins[clamped_tiles] = carry_off;
        *csr.tile_count = clamped_tiles;
    }
    __syncthreads();

    // Load-balanced, coalesced tile schedule emission across all 256 threads (robust under hot-expert skew).
    for (std::uint32_t tid = t; tid < clamped_tiles; tid += 256U) {
        std::uint32_t lo = 0U;
        std::uint32_t hi = experts;
        while (lo + 1U < hi) {
            const std::uint32_t mid = (lo + hi) >> 1U;
            if (s_tile_base[mid] <= tid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        csr.tile_experts[tid] = lo;
        csr.tile_begins[tid] = s_offsets[lo] + (tid - s_tile_base[lo]) * tile_m;
    }
}

__global__ __launch_bounds__(256) void build_csr_block_prefix_kernel(
    std::uint32_t experts, std::uint32_t num_blocks,
    std::uint32_t* __restrict__ block_counts, std::uint32_t* __restrict__ counts) {
    __shared__ std::uint32_t s_bpart[kCsrWarps][32U];
    const unsigned t = threadIdx.x;
    const unsigned w = t >> 5U;
    const unsigned lane = t & 31U;
    const std::uint32_t e_base = blockIdx.x * 32U;
    const std::uint32_t b_chunk = (num_blocks + kCsrWarps - 1U) / kCsrWarps;
    const std::uint32_t b_begin = w * b_chunk;
    const std::uint32_t b_end = (b_begin + b_chunk < num_blocks) ? (b_begin + b_chunk) : num_blocks;

    const std::uint32_t e_total = scan_block_counts_tile32(
        block_counts, experts, e_base, b_begin, b_end, w, lane, s_bpart);
    const std::uint32_t e = e_base + lane;
    if (w == 0U && e < experts) {
        counts[e] = e_total;
    }
}

__global__ __launch_bounds__(256) void build_csr_expert_scan_kernel(
    std::uint32_t experts, CsrPlan csr) {
    __shared__ std::uint32_t s_offsets[kMaxFastExperts + 1U];
    __shared__ std::uint32_t s_tile_base[kMaxFastExperts + 1U];
    __shared__ std::uint32_t s_wsum_off[kCsrWarps];
    __shared__ std::uint32_t s_wsum_tile[kCsrWarps];
    __shared__ std::uint32_t s_chunk_off;
    __shared__ std::uint32_t s_chunk_tile;

    const unsigned t = threadIdx.x;
    const unsigned w = t >> 5U;
    const unsigned lane = t & 31U;
    const std::uint32_t tile_m = csr.tile_m;
    const std::uint32_t* __restrict__ counts = csr.counts;

    for (std::uint32_t e = t; e < experts; e += 256U) {
        const std::uint32_t c = counts[e];
        s_offsets[e] = c;
        s_tile_base[e] = (c + tile_m - 1U) / tile_m;
    }
    __syncthreads();

    finish_expert_and_tile_scan(
        experts, csr, t, w, lane, s_offsets, s_tile_base,
        s_wsum_off, s_wsum_tile, s_chunk_off, s_chunk_tile, false);
}

__global__ __launch_bounds__(256) void build_csr_scan_kernel(
    std::uint32_t experts, std::uint32_t num_blocks, CsrPlan csr) {
    __shared__ std::uint32_t s_offsets[kMaxFastExperts + 1U];
    __shared__ std::uint32_t s_tile_base[kMaxFastExperts + 1U];
    __shared__ std::uint32_t s_bpart[2U][kCsrWarps][32U];
    __shared__ std::uint32_t s_wsum_off[kCsrWarps];
    __shared__ std::uint32_t s_wsum_tile[kCsrWarps];
    __shared__ std::uint32_t s_chunk_off;
    __shared__ std::uint32_t s_chunk_tile;

    const unsigned t = threadIdx.x;
    const unsigned w = t >> 5U;
    const unsigned lane = t & 31U;
    const std::uint32_t tile_m = csr.tile_m;
    std::uint32_t* __restrict__ block_counts = csr.block_counts;

    // Single-pass warp-parallel exclusive prefix across histogram blocks for each 32-expert tile.
    // Leaves block_counts[b * experts + e] as the intra-expert exclusive block prefix (starting at 0);
    // build_csr_scatter_kernel adds csr.offsets[e] on read, eliminating the second full global pass.
    const std::uint32_t b_chunk = (num_blocks + kCsrWarps - 1U) / kCsrWarps;
    const std::uint32_t b_begin = w * b_chunk;
    const std::uint32_t b_end = (b_begin + b_chunk < num_blocks) ? (b_begin + b_chunk) : num_blocks;

    for (std::uint32_t e_base = 0U, tile_idx = 0U; e_base < experts; e_base += 32U, ++tile_idx) {
        const std::uint32_t e_total = scan_block_counts_tile32(
            block_counts, experts, e_base, b_begin, b_end, w, lane, s_bpart[tile_idx & 1U]);
        const std::uint32_t e = e_base + lane;
        if (w == 0U && e < experts) {
            s_offsets[e] = e_total;
            s_tile_base[e] = (e_total + tile_m - 1U) / tile_m;
        }
    }
    __syncthreads();

    finish_expert_and_tile_scan(
        experts, csr, t, w, lane, s_offsets, s_tile_base,
        s_wsum_off, s_wsum_tile, s_chunk_off, s_chunk_tile, true);
}

template <unsigned RegCache>
__global__ __launch_bounds__(256) void build_csr_scatter_kernel(
    const std::uint32_t* __restrict__ routes, std::uint32_t total, std::uint32_t top_k,
    std::uint32_t experts, std::uint32_t num_blocks, CsrPlan csr) {
    extern __shared__ std::uint32_t s_warp_counts[];
    constexpr std::uint32_t kInvalidPacked = 0xFFFFFFFFU;
    const unsigned t = threadIdx.x;
    const unsigned w = t >> 5U;
    const unsigned lane = t & 31U;
    const std::uint32_t b = blockIdx.x;

    const std::uint32_t total_slots = kCsrWarps * experts;
    for (std::uint32_t idx = t; idx < total_slots; idx += 256U) {
        s_warp_counts[idx] = 0U;
    }
    __syncthreads();

    const std::uint32_t per_block = (total + num_blocks - 1U) / num_blocks;
    const std::uint64_t bb64 = static_cast<std::uint64_t>(b) * per_block;
    const std::uint64_t be64 = static_cast<std::uint64_t>(b + 1U) * per_block;
    const std::uint32_t b_begin = (bb64 < total) ? static_cast<std::uint32_t>(bb64) : total;
    const std::uint32_t b_end = (be64 < total) ? static_cast<std::uint32_t>(be64) : total;
    const std::uint32_t b_len = b_end - b_begin;

    const std::uint32_t per_warp = (b_len + kCsrWarps - 1U) / kCsrWarps;
    const std::uint64_t wb64 = static_cast<std::uint64_t>(b_begin) + static_cast<std::uint64_t>(w) * per_warp;
    const std::uint64_t we64 = static_cast<std::uint64_t>(b_begin) + static_cast<std::uint64_t>(w + 1U) * per_warp;
    const std::uint32_t w_begin = (wb64 < b_end) ? static_cast<std::uint32_t>(wb64) : b_end;
    const std::uint32_t w_end = (we64 < b_end) ? static_cast<std::uint32_t>(we64) : b_end;

    std::uint32_t* const w_counts = s_warp_counts + static_cast<std::size_t>(w) * experts;

    if constexpr (RegCache > 0U) {
        // Single route traversal: compute per-warp histogram AND cache (expert, intra-warp rank)
        // in registers so scatter needs zero route reloads and zero repeat ballot/match ops.
        std::uint32_t cached[RegCache];
#pragma unroll
        for (unsigned iter = 0U; iter < RegCache; ++iter) {
            const std::uint32_t base = w_begin + (iter << 5U);
            std::uint32_t packed = kInvalidPacked;
            if (base < w_end) {
                const std::uint32_t i = base + lane;
                const bool in_range = (i < w_end);
                const std::uint32_t e = in_range ? routes[i] : 0xFFFFFFFFU;
                const bool valid = in_range && (e < experts);
                const unsigned active = __ballot_sync(0xFFFFFFFFU, valid);
                if (valid) {
                    const unsigned match = __match_any_sync(active, e);
                    const unsigned rank = static_cast<unsigned>(__popc(match & ((1U << lane) - 1U)));
                    const unsigned leader = static_cast<unsigned>(__ffs(static_cast<int>(match)) - 1);
                    const std::uint32_t prev = w_counts[e];
                    __syncwarp(active);
                    if (lane == leader) {
                        w_counts[e] = prev + static_cast<std::uint32_t>(__popc(match));
                    }
                    packed = ((prev + rank) << 11U) | e;
                }
                __syncwarp(0xFFFFFFFFU);
            }
            cached[iter] = packed;
        }
        __syncthreads();

        const std::uint32_t* __restrict__ block_base = csr.block_counts + static_cast<std::size_t>(b) * experts;
        const std::uint32_t* __restrict__ expert_off = csr.offsets;
        for (std::uint32_t e = t; e < experts; e += 256U) {
            std::uint32_t cur = expert_off[e] + block_base[e];
#pragma unroll
            for (unsigned u = 0U; u < kCsrWarps; ++u) {
                const std::size_t slot = static_cast<std::size_t>(u) * experts + e;
                const std::uint32_t c = s_warp_counts[slot];
                s_warp_counts[slot] = cur;
                cur += c;
            }
        }
        __syncthreads();

        const bool pow2_topk = (top_k & (top_k - 1U)) == 0U;
        const unsigned topk_shift = pow2_topk ? static_cast<unsigned>(__ffs(static_cast<int>(top_k)) - 1) : 0U;

#pragma unroll
        for (unsigned iter = 0U; iter < RegCache; ++iter) {
            const std::uint32_t packed = cached[iter];
            if (packed != kInvalidPacked) {
                const std::uint32_t i = w_begin + (iter << 5U) + lane;
                const std::uint32_t e = packed & 0x3FFU;
                const std::uint32_t local_off = packed >> 11U;
                const std::uint32_t pos = w_counts[e] + local_off;
                csr.sorted_tok_idx[pos] = pow2_topk ? (i >> topk_shift) : (i / top_k);
                csr.tok_to_sorted[i] = pos;
            }
        }
    } else {
        for (std::uint32_t base = w_begin; base < w_end; base += 32U) {
            const std::uint32_t i = base + lane;
            const bool in_range = (i < w_end);
            const std::uint32_t e = in_range ? routes[i] : 0xFFFFFFFFU;
            const bool valid = in_range && (e < experts);
            const unsigned active = __ballot_sync(0xFFFFFFFFU, valid);
            if (valid) {
                const unsigned match = __match_any_sync(active, e);
                const unsigned leader = static_cast<unsigned>(__ffs(static_cast<int>(match)) - 1);
                if (lane == leader) {
                    w_counts[e] += static_cast<std::uint32_t>(__popc(match));
                }
            }
            __syncwarp(0xFFFFFFFFU);
        }
        __syncthreads();

        const std::uint32_t* __restrict__ block_base = csr.block_counts + static_cast<std::size_t>(b) * experts;
        const std::uint32_t* __restrict__ expert_off = csr.offsets;
        for (std::uint32_t e = t; e < experts; e += 256U) {
            std::uint32_t cur = expert_off[e] + block_base[e];
#pragma unroll
            for (unsigned u = 0U; u < kCsrWarps; ++u) {
                const std::size_t slot = static_cast<std::size_t>(u) * experts + e;
                const std::uint32_t c = s_warp_counts[slot];
                s_warp_counts[slot] = cur;
                cur += c;
            }
        }
        __syncthreads();

        const bool pow2_topk = (top_k & (top_k - 1U)) == 0U;
        const unsigned topk_shift = pow2_topk ? static_cast<unsigned>(__ffs(static_cast<int>(top_k)) - 1) : 0U;

        for (std::uint32_t base = w_begin; base < w_end; base += 32U) {
            const std::uint32_t i = base + lane;
            const bool in_range = (i < w_end);
            const std::uint32_t e = in_range ? routes[i] : 0xFFFFFFFFU;
            const bool valid = in_range && (e < experts);
            const unsigned active = __ballot_sync(0xFFFFFFFFU, valid);
            if (valid) {
                const unsigned match = __match_any_sync(active, e);
                const unsigned rank = static_cast<unsigned>(__popc(match & ((1U << lane) - 1U)));
                const unsigned leader = static_cast<unsigned>(__ffs(static_cast<int>(match)) - 1);
                const std::uint32_t base_pos = w_counts[e];
                __syncwarp(active);
                if (lane == leader) {
                    w_counts[e] = base_pos + static_cast<std::uint32_t>(__popc(match));
                }
                const std::uint32_t pos = base_pos + rank;
                csr.sorted_tok_idx[pos] = pow2_topk ? (i >> topk_shift) : (i / top_k);
                csr.tok_to_sorted[i] = pos;
            }
            __syncwarp(0xFFFFFFFFU);
        }
    }
}

__global__ __launch_bounds__(256) void build_csr_single_cta_kernel(
    const std::uint32_t* __restrict__ routes, std::uint32_t rows, std::uint32_t top_k,
    std::uint32_t experts, CsrPlan csr) {
    __shared__ std::uint32_t s_warp_counts[kCsrWarps][kMaxFastExperts];
    __shared__ std::uint32_t s_offsets[kMaxFastExperts + 1U];
    __shared__ std::uint32_t s_tile_base[kMaxFastExperts + 1U];
    __shared__ std::uint32_t s_wsum_off[kCsrWarps];
    __shared__ std::uint32_t s_wsum_tile[kCsrWarps];
    __shared__ std::uint32_t s_chunk_off;
    __shared__ std::uint32_t s_chunk_tile;

    const unsigned t = threadIdx.x;
    const unsigned w = t >> 5U;
    const unsigned lane = t & 31U;
    const std::uint32_t total = rows * top_k;
    const std::uint32_t tile_m = csr.tile_m;
    const bool pow2_topk = (top_k & (top_k - 1U)) == 0U;
    const unsigned topk_shift = pow2_topk ? static_cast<unsigned>(__ffs(static_cast<int>(top_k)) - 1) : 0U;

    for (unsigned u = 0U; u < kCsrWarps; ++u) {
        for (std::uint32_t e = t; e < experts; e += 256U) s_warp_counts[u][e] = 0U;
    }
    __syncthreads();

    const std::uint32_t per_warp = (total + kCsrWarps - 1U) / kCsrWarps;
    const std::uint64_t wb64 = static_cast<std::uint64_t>(w) * per_warp;
    const std::uint64_t we64 = static_cast<std::uint64_t>(w + 1U) * per_warp;
    const std::uint32_t w_begin = (wb64 < total) ? static_cast<std::uint32_t>(wb64) : total;
    const std::uint32_t w_end = (we64 < total) ? static_cast<std::uint32_t>(we64) : total;

    // Pass 1: Lock-free per-warp histogram via __match_any_sync.
    for (std::uint32_t base = w_begin; base < w_end; base += 32U) {
        const std::uint32_t i = base + lane;
        const bool in_range = (i < w_end);
        const std::uint32_t e = in_range ? routes[i] : 0xFFFFFFFFU;
        const bool valid = in_range && (e < experts);
        const unsigned active = __ballot_sync(0xFFFFFFFFU, valid);
        if (valid) {
            const unsigned match = __match_any_sync(active, e);
            const unsigned leader = static_cast<unsigned>(__ffs(static_cast<int>(match)) - 1);
            if (lane == leader) {
                s_warp_counts[w][e] += static_cast<std::uint32_t>(__popc(match));
            }
        }
        __syncwarp(0xFFFFFFFFU);
    }
    __syncthreads();

    // Pass 2: Per-expert warp prefix & parallel expert/tile scan.
    for (std::uint32_t e = t; e < experts; e += 256U) {
        std::uint32_t sum = 0U;
#pragma unroll
        for (unsigned u = 0U; u < kCsrWarps; ++u) {
            const std::uint32_t c = s_warp_counts[u][e];
            s_warp_counts[u][e] = sum;
            sum += c;
        }
        s_offsets[e] = sum;
        s_tile_base[e] = (sum + tile_m - 1U) / tile_m;
    }
    __syncthreads();

    std::uint32_t carry_off = 0U;
    std::uint32_t carry_tile = 0U;
    for (std::uint32_t chunk_base = 0U; chunk_base < experts; chunk_base += 256U) {
        const std::uint32_t e = chunk_base + t;
        const std::uint32_t v_off = (e < experts) ? s_offsets[e] : 0U;
        const std::uint32_t v_tile = (e < experts) ? s_tile_base[e] : 0U;

        std::uint32_t inc_off = v_off;
        std::uint32_t inc_tile = v_tile;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const std::uint32_t up_off = __shfl_up_sync(0xFFFFFFFFU, inc_off, d);
            const std::uint32_t up_tile = __shfl_up_sync(0xFFFFFFFFU, inc_tile, d);
            if (lane >= static_cast<unsigned>(d)) {
                inc_off += up_off;
                inc_tile += up_tile;
            }
        }
        if (lane == 31U) {
            s_wsum_off[w] = inc_off;
            s_wsum_tile[w] = inc_tile;
        }
        __syncthreads();

        if (w == 0U) {
            const std::uint32_t wo = (lane < kCsrWarps) ? s_wsum_off[lane] : 0U;
            const std::uint32_t wt = (lane < kCsrWarps) ? s_wsum_tile[lane] : 0U;
            std::uint32_t io = wo;
            std::uint32_t it = wt;
#pragma unroll
            for (int d = 1; d < static_cast<int>(kCsrWarps); d <<= 1) {
                const std::uint32_t uo = __shfl_up_sync(0xFFFFFFFFU, io, d);
                const std::uint32_t ut = __shfl_up_sync(0xFFFFFFFFU, it, d);
                if (lane >= static_cast<unsigned>(d)) {
                    io += uo;
                    it += ut;
                }
            }
            if (lane < kCsrWarps) {
                s_wsum_off[lane] = io - wo;
                s_wsum_tile[lane] = it - wt;
            }
            if (lane == kCsrWarps - 1U) {
                s_chunk_off = io;
                s_chunk_tile = it;
            }
        }
        __syncthreads();

        if (e < experts) {
            const std::uint32_t ex_off = carry_off + s_wsum_off[w] + (inc_off - v_off);
            const std::uint32_t ex_tile = carry_tile + s_wsum_tile[w] + (inc_tile - v_tile);
            csr.counts[e] = v_off;
            csr.offsets[e] = ex_off;
            for (std::uint32_t k = 0U; k < v_tile; ++k) {
                if (ex_tile + k < csr.max_tiles) {
                    csr.tile_experts[ex_tile + k] = e;
                    csr.tile_begins[ex_tile + k] = ex_off + k * tile_m;
                }
            }
#pragma unroll
            for (unsigned u = 0U; u < kCsrWarps; ++u) {
                s_warp_counts[u][e] += ex_off;
            }
        }
        carry_off += s_chunk_off;
        carry_tile += s_chunk_tile;
        __syncthreads();
    }

    if (t == 0U) {
        const std::uint32_t clamped_tiles = (carry_tile <= csr.max_tiles) ? carry_tile : csr.max_tiles;
        csr.offsets[experts] = carry_off;
        csr.tile_begins[clamped_tiles] = carry_off;
        *csr.tile_count = clamped_tiles;
    }

    // Pass 3: Deterministic scatter in ascending (row, slot) order.
    for (std::uint32_t base = w_begin; base < w_end; base += 32U) {
        const std::uint32_t i = base + lane;
        const bool in_range = (i < w_end);
        const std::uint32_t e = in_range ? routes[i] : 0xFFFFFFFFU;
        const bool valid = in_range && (e < experts);
        const unsigned active = __ballot_sync(0xFFFFFFFFU, valid);
        if (valid) {
            const unsigned match = __match_any_sync(active, e);
            const unsigned rank = static_cast<unsigned>(__popc(match & ((1U << lane) - 1U)));
            const unsigned leader = static_cast<unsigned>(__ffs(static_cast<int>(match)) - 1);
            const std::uint32_t base_pos = s_warp_counts[w][e];
            __syncwarp(active);
            if (lane == leader) {
                s_warp_counts[w][e] = base_pos + static_cast<std::uint32_t>(__popc(match));
            }
            const std::uint32_t pos = base_pos + rank;
            csr.sorted_tok_idx[pos] = pow2_topk ? (i >> topk_shift) : (i / top_k);
            csr.tok_to_sorted[i] = pos;
        }
        __syncwarp(0xFFFFFFFFU);
    }
}

// ============================================================================================================
// 2. Shared Device Helpers (BF16 / FP8 / NVFP4 conversions & ReLU^2)
// ============================================================================================================

__device__ __forceinline__ float relu2_f32(float x) {
    const float r = (x > 0.0f) ? x : 0.0f;
    return __fmul_rn(r, r);
}

__device__ __forceinline__ std::uint32_t pack_bf16x2_rn(float lo, float hi) {
    std::uint16_t b0, b1;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b0) : "f"(lo));
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b1) : "f"(hi));
    return static_cast<std::uint32_t>(b0) | (static_cast<std::uint32_t>(b1) << 16U);
}

__device__ __forceinline__ uint4 ld_global_stream_u4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
#else
    return __ldg(static_cast<const uint4*>(p));
#endif
}

__device__ __forceinline__ std::uint16_t ld_global_stream_u16(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    std::uint16_t r;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(r) : "l"(p));
    return r;
#else
    return __ldg(static_cast<const std::uint16_t*>(p));
#endif
}

__device__ __forceinline__ __half2 e4m3x2_to_half2(std::uint32_t v) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
    std::uint32_t r;
    asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n cvt.rn.f16x2.e4m3x2 %0, lo;\n}" : "=r"(r) : "r"(v));
    return *reinterpret_cast<const __half2*>(&r);
#else
    const __nv_fp8x2_storage_t st = static_cast<__nv_fp8x2_storage_t>(v & 0xFFFFU);
    const __half2_raw raw = __nv_cvt_fp8x2_to_halfraw2(st, __NV_E4M3);
    return __half2(raw);
#endif
}

__device__ __forceinline__ void e2m1x8_to_half2x4(std::uint32_t w, __half2 (&out)[4]) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
    std::uint32_t r0, r1, r2, r3;
    asm("{\n .reg .b8 b0, b1, b2, b3;\n mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        " cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        " cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        " cvt.rn.f16x2.e2m1x2 %3, b3;\n}"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(w));
    out[0] = *reinterpret_cast<const __half2*>(&r0);
    out[1] = *reinterpret_cast<const __half2*>(&r1);
    out[2] = *reinterpret_cast<const __half2*>(&r2);
    out[3] = *reinterpret_cast<const __half2*>(&r3);
#else
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t b = (w >> (i * 8)) & 0xFFU;
        out[i] = __floats2half2_rn(kLut[b & 0xFU], kLut[(b >> 4U) & 0xFU]);
    }
#endif
}

__device__ __forceinline__ uint2 unpack_nvfp4_8_to_fp8(std::uint32_t w, __half2 sh) {
    __half2 h[4];
    e2m1x8_to_half2x4(w, h);
    const __nv_fp8x2_storage_t p0 =
        __nv_cvt_halfraw2_to_fp8x2(__half2_raw(__hmul2(h[0], sh)), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t p1 =
        __nv_cvt_halfraw2_to_fp8x2(__half2_raw(__hmul2(h[1], sh)), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t p2 =
        __nv_cvt_halfraw2_to_fp8x2(__half2_raw(__hmul2(h[2], sh)), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t p3 =
        __nv_cvt_halfraw2_to_fp8x2(__half2_raw(__hmul2(h[3], sh)), __NV_SATFINITE, __NV_E4M3);
    return make_uint2(static_cast<unsigned>(p0) | (static_cast<unsigned>(p1) << 16U),
                      static_cast<unsigned>(p2) | (static_cast<unsigned>(p3) << 16U));
}

// ============================================================================================================
// 3. Grouped BF16 Tensor Core GEMM (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32)
//    Grid: (max_tiles_launch, cdiv(N, BN))  [tile_id in blockIdx.x for L2 weight reuse across M-tiles]
//    BM = 64 -> 256 threads (8 warps: 2x4, each warp 32x32), Stages = 3 (45.25 KiB static SMEM -> 2 CTAs/SM)
//    BM = 32 -> 128 threads (4 warps: 1x4, each warp 32x32), Stages = 3 (37.6 KiB static SMEM -> 2 CTAs/SM)
// ============================================================================================================

template <unsigned BM, bool IndirectA, bool Relu2Bf16>
__global__ __launch_bounds__(BM * 4U, 2) void grouped_bf16_gemm_kernel(
    const __nv_bfloat16* __restrict__ a_bf16, const __nv_bfloat16* __restrict__ w_bf16,
    void* __restrict__ out_ptr, CsrPlan csr, std::uint32_t N, std::uint32_t K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr unsigned kBN = 128U;
    constexpr unsigned kBK = 32U;
    constexpr unsigned kLd = 40U;  // 80 B row stride -> conflict-free ldmatrix.x4
    constexpr unsigned kStages = 3U;
    constexpr unsigned kThreads = BM * 4U;
    constexpr unsigned kBCopies = (kBN * 4U) / kThreads;

    const std::uint32_t tid = blockIdx.x;
    if (tid >= *csr.tile_count) return;
    const std::uint32_t begin = csr.tile_begins[tid];
    const std::uint32_t end = csr.tile_begins[tid + 1U];
    const std::uint32_t count = end - begin;
    if (count == 0U) return;

    const std::uint32_t expert = csr.tile_experts[tid];
    const std::uint32_t out0 = blockIdx.y * kBN;

    __shared__ __align__(16) std::uint16_t sA[kStages][BM][kLd];
    __shared__ __align__(16) std::uint16_t sB[kStages][kBN][kLd];
    __shared__ std::uint32_t s_tok_idx[BM];

    const unsigned t = threadIdx.x;
    if constexpr (IndirectA) {
        if (t < count) s_tok_idx[t] = csr.sorted_tok_idx[begin + t];
        __syncthreads();
    }

    const unsigned warp = t >> 5U;
    const unsigned lane = t & 31U;
    const unsigned wm = (BM == 64U) ? (warp >> 2U) : 0U;
    const unsigned wn = warp & 3U;
    const unsigned warp_m = wm * 32U;
    const unsigned warp_n = wn * 32U;

    const auto* const a_base = reinterpret_cast<const std::uint16_t*>(a_bf16);
    const auto* const w_exp =
        reinterpret_cast<const std::uint16_t*>(w_bf16) + static_cast<std::size_t>(expert) * N * K;
    const std::uint64_t evict_pol = ptx::cp_async_streaming_policy();

    const unsigned a_r = t >> 2U;
    const unsigned a_c8 = t & 3U;
    const bool a_row_valid = (a_r < count);
    const std::uint32_t a_src_row = a_row_valid ? (IndirectA ? s_tok_idx[a_r] : (begin + a_r)) : 0U;
    const std::uint16_t* const a_row_ptr = a_base + static_cast<std::size_t>(a_src_row) * K;

    auto issue_stage = [&](unsigned step, unsigned slot) {
        const std::uint32_t k_base = step * kBK;
        const std::uint32_t ka = k_base + a_c8 * 8U;
        const bool a_ok = a_row_valid && (ka < K);
        ptx::cp_async16_zfill(ptx::smem_addr(&sA[slot][a_r][a_c8 * 8U]),
                              a_ok ? (a_row_ptr + ka) : a_base, a_ok);

#pragma unroll
        for (unsigned p = 0U; p < kBCopies; ++p) {
            const unsigned idx = t + p * kThreads;
            const unsigned bn = idx >> 2U;
            const unsigned bc8 = idx & 3U;
            const std::uint32_t col = out0 + bn;
            const std::uint32_t kb = k_base + bc8 * 8U;
            const std::uint32_t dst = ptx::smem_addr(&sB[slot][bn][bc8 * 8U]);
            if (col < N && kb < K) {
                ptx::cp_async16_streaming(dst, w_exp + static_cast<std::size_t>(col) * K + kb, evict_pol);
            } else {
                ptx::cp_async16_zfill(dst, w_exp, false);
            }
        }
    };

    float acc[2][4][4];
#pragma unroll
    for (unsigned m = 0U; m < 2U; ++m)
#pragma unroll
        for (unsigned n = 0U; n < 4U; ++n)
#pragma unroll
            for (unsigned e = 0U; e < 4U; ++e) acc[m][n][e] = 0.0f;

    const unsigned steps = (K + kBK - 1U) / kBK;
    const bool warp_live = (warp_m < count) && (out0 + warp_n < N);
    const unsigned a_ld_row = lane & 15U;
    const unsigned a_ld_seg = (lane >> 4U) * 8U;
    const unsigned b_ld_row = ((lane >> 4U) * 8U) + (lane & 7U);
    const unsigned b_ld_seg = ((lane >> 3U) & 1U) * 8U;

#pragma unroll
    for (unsigned s = 0U; s < kStages - 1U; ++s) {
        if (s < steps) issue_stage(s, s);
        ptx::cp_async_commit();
    }

    for (unsigned step = 0U; step < steps; ++step) {
        const unsigned cur = step % kStages;
        const unsigned prefetch = step + (kStages - 1U);
        if (prefetch < steps) issue_stage(prefetch, prefetch % kStages);
        ptx::cp_async_commit();
        ptx::cp_async_wait<kStages - 1U>();
        __syncthreads();

        if (warp_live) {
#pragma unroll
            for (unsigned kk = 0U; kk < 2U; ++kk) {
                unsigned af[2][4];
#pragma unroll
                for (unsigned m = 0U; m < 2U; ++m) {
                    ptx::ldsm_x4(af[m], &sA[cur][warp_m + m * 16U + a_ld_row][kk * 16U + a_ld_seg]);
                }
#pragma unroll
                for (unsigned n = 0U; n < 4U; n += 2U) {
                    unsigned bf[4];
                    ptx::ldsm_x4(bf, &sB[cur][warp_n + n * 8U + b_ld_row][kk * 16U + b_ld_seg]);
#pragma unroll
                    for (unsigned m = 0U; m < 2U; ++m) {
                        ptx::mma_bf16(acc[m][n], af[m][0], af[m][1], af[m][2], af[m][3], bf[0], bf[1]);
                        ptx::mma_bf16(acc[m][n + 1U], af[m][0], af[m][1], af[m][2], af[m][3], bf[2], bf[3]);
                    }
                }
            }
        }
        __syncthreads();
    }
    ptx::cp_async_wait<0>();

    if (!warp_live) return;

    const unsigned g = lane >> 2U;
    const unsigned q = lane & 3U;
#pragma unroll
    for (unsigned m = 0U; m < 2U; ++m) {
        const unsigned r0 = warp_m + m * 16U + g;
        const unsigned r1 = r0 + 8U;
#pragma unroll
        for (unsigned n = 0U; n < 4U; ++n) {
            const std::uint32_t col = out0 + warp_n + n * 8U + 2U * q;
            if (col >= N) continue;
            if constexpr (Relu2Bf16) {
                auto* const dst_u16 = static_cast<std::uint16_t*>(out_ptr);
                if (r0 < count) {
                    const std::uint32_t packed =
                        pack_bf16x2_rn(relu2_f32(acc[m][n][0]), relu2_f32(acc[m][n][1]));
                    *reinterpret_cast<std::uint32_t*>(
                        dst_u16 + static_cast<std::size_t>(begin + r0) * N + col) = packed;
                }
                if (r1 < count) {
                    const std::uint32_t packed =
                        pack_bf16x2_rn(relu2_f32(acc[m][n][2]), relu2_f32(acc[m][n][3]));
                    *reinterpret_cast<std::uint32_t*>(
                        dst_u16 + static_cast<std::size_t>(begin + r1) * N + col) = packed;
                }
            } else {
                auto* const dst_f32 = static_cast<float*>(out_ptr);
                if (r0 < count) {
                    *reinterpret_cast<float2*>(
                        dst_f32 + static_cast<std::size_t>(begin + r0) * N + col) =
                        make_float2(acc[m][n][0], acc[m][n][1]);
                }
                if (r1 < count) {
                    *reinterpret_cast<float2*>(
                        dst_f32 + static_cast<std::size_t>(begin + r1) * N + col) =
                        make_float2(acc[m][n][2], acc[m][n][3]);
                }
            }
        }
    }
#else
    (void)a_bf16;
    (void)w_bf16;
    (void)out_ptr;
    (void)csr;
    (void)N;
    (void)K;
#endif
}

// ============================================================================================================
// 4. Grouped FP8 E4M3 Tensor Core GEMM (mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32, sm_89+)
//    BK = 64 (2 k32 steps/stage), kLd = 80 B (conflict-free ldmatrix.x4), Stages = 3 (45.25 KiB SMEM).
// ============================================================================================================

template <unsigned BM, bool IndirectA, bool ScaleRelu2>
__global__ __launch_bounds__(BM * 4U, 2) void grouped_fp8_gemm_kernel(
    const std::uint8_t* __restrict__ a_fp8, const float* __restrict__ x_scale_dev,
    const std::uint8_t* __restrict__ w_fp8, const float* __restrict__ w_row_scale,
    float* __restrict__ out_f32, CsrPlan csr, std::uint32_t N, std::uint32_t K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr unsigned kBN = 128U;
    constexpr unsigned kBK = 64U;
    constexpr unsigned kLd = 80U;  // 80 B row stride -> conflict-free ldmatrix.x4
    constexpr unsigned kStages = 3U;
    constexpr unsigned kThreads = BM * 4U;
    constexpr unsigned kBCopies = (kBN * 4U) / kThreads;

    const std::uint32_t tid = blockIdx.x;
    if (tid >= *csr.tile_count) return;
    const std::uint32_t begin = csr.tile_begins[tid];
    const std::uint32_t end = csr.tile_begins[tid + 1U];
    const std::uint32_t count = end - begin;
    if (count == 0U) return;

    const std::uint32_t expert = csr.tile_experts[tid];
    const std::uint32_t out0 = blockIdx.y * kBN;

    __shared__ __align__(16) std::uint8_t sA[kStages][BM][kLd];
    __shared__ __align__(16) std::uint8_t sB[kStages][kBN][kLd];
    __shared__ std::uint32_t s_tok_idx[BM];

    const unsigned t = threadIdx.x;
    if constexpr (IndirectA) {
        if (t < count) s_tok_idx[t] = csr.sorted_tok_idx[begin + t];
        __syncthreads();
    }

    const unsigned warp = t >> 5U;
    const unsigned lane = t & 31U;
    const unsigned wm = (BM == 64U) ? (warp >> 2U) : 0U;
    const unsigned wn = warp & 3U;
    const unsigned warp_m = wm * 32U;
    const unsigned warp_n = wn * 32U;

    const std::uint8_t* const w_exp = w_fp8 + static_cast<std::size_t>(expert) * N * K;
    const std::uint64_t evict_pol = ptx::cp_async_streaming_policy();

    const unsigned a_r = t >> 2U;
    const unsigned a_c16 = t & 3U;
    const bool a_row_valid = (a_r < count);
    const std::uint32_t a_src_row = a_row_valid ? (IndirectA ? s_tok_idx[a_r] : (begin + a_r)) : 0U;
    const std::uint8_t* const a_row_ptr = a_fp8 + static_cast<std::size_t>(a_src_row) * K;

    auto issue_stage = [&](unsigned step, unsigned slot) {
        const std::uint32_t k_base = step * kBK;
        const std::uint32_t ka = k_base + a_c16 * 16U;
        const bool a_ok = a_row_valid && (ka < K);
        ptx::cp_async16_zfill(ptx::smem_addr(&sA[slot][a_r][a_c16 * 16U]),
                              a_ok ? (a_row_ptr + ka) : a_fp8, a_ok);

#pragma unroll
        for (unsigned p = 0U; p < kBCopies; ++p) {
            const unsigned idx = t + p * kThreads;
            const unsigned bn = idx >> 2U;
            const unsigned bc16 = idx & 3U;
            const std::uint32_t col = out0 + bn;
            const std::uint32_t kb = k_base + bc16 * 16U;
            const std::uint32_t dst = ptx::smem_addr(&sB[slot][bn][bc16 * 16U]);
            if (col < N && kb < K) {
                ptx::cp_async16_streaming(dst, w_exp + static_cast<std::size_t>(col) * K + kb, evict_pol);
            } else {
                ptx::cp_async16_zfill(dst, w_exp, false);
            }
        }
    };

    float acc[2][4][4];
#pragma unroll
    for (unsigned m = 0U; m < 2U; ++m)
#pragma unroll
        for (unsigned n = 0U; n < 4U; ++n)
#pragma unroll
            for (unsigned e = 0U; e < 4U; ++e) acc[m][n][e] = 0.0f;

    const unsigned steps = (K + kBK - 1U) / kBK;
    const bool warp_live = (warp_m < count) && (out0 + warp_n < N);
    const unsigned a_ld_row = lane & 15U;
    const unsigned a_ld_seg = (lane >> 4U) * 16U;
    const unsigned b_ld_row = ((lane >> 4U) * 8U) + (lane & 7U);
    const unsigned b_ld_seg = ((lane >> 3U) & 1U) * 16U;

#pragma unroll
    for (unsigned s = 0U; s < kStages - 1U; ++s) {
        if (s < steps) issue_stage(s, s);
        ptx::cp_async_commit();
    }

    for (unsigned step = 0U; step < steps; ++step) {
        const unsigned cur = step % kStages;
        const unsigned prefetch = step + (kStages - 1U);
        if (prefetch < steps) issue_stage(prefetch, prefetch % kStages);
        ptx::cp_async_commit();
        ptx::cp_async_wait<kStages - 1U>();
        __syncthreads();

        if (warp_live) {
#pragma unroll
            for (unsigned kk = 0U; kk < 2U; ++kk) {
                unsigned af[2][4];
#pragma unroll
                for (unsigned m = 0U; m < 2U; ++m) {
                    ptx::ldsm_x4(af[m], &sA[cur][warp_m + m * 16U + a_ld_row][kk * 32U + a_ld_seg]);
                }
#pragma unroll
                for (unsigned n = 0U; n < 4U; n += 2U) {
                    unsigned bf[4];
                    ptx::ldsm_x4(bf, &sB[cur][warp_n + n * 8U + b_ld_row][kk * 32U + b_ld_seg]);
#pragma unroll
                    for (unsigned m = 0U; m < 2U; ++m) {
                        lowprec::mma_fp8<false, false, false>(acc[m][n], af[m], bf[0], bf[1]);
                        lowprec::mma_fp8<false, false, false>(acc[m][n + 1U], af[m], bf[2], bf[3]);
                    }
                }
            }
        }
        __syncthreads();
    }
    ptx::cp_async_wait<0>();

    if (!warp_live) return;

    const float x_scale = *x_scale_dev;
    const float* const rs_exp = ScaleRelu2 ? (w_row_scale + static_cast<std::size_t>(expert) * N) : nullptr;
    const unsigned g = lane >> 2U;
    const unsigned q = lane & 3U;

#pragma unroll
    for (unsigned n = 0U; n < 4U; ++n) {
        const std::uint32_t col = out0 + warp_n + n * 8U + 2U * q;
        if (col >= N) continue;
        float s0 = x_scale;
        float s1 = x_scale;
        if constexpr (ScaleRelu2) {
            s0 = __fmul_rn(x_scale, rs_exp[col]);
            s1 = __fmul_rn(x_scale, rs_exp[col + 1U]);
        }
#pragma unroll
        for (unsigned m = 0U; m < 2U; ++m) {
            const unsigned r0 = warp_m + m * 16U + g;
            const unsigned r1 = r0 + 8U;
            if (r0 < count) {
                float v0 = __fmul_rn(acc[m][n][0], s0);
                float v1 = __fmul_rn(acc[m][n][1], s1);
                if constexpr (ScaleRelu2) {
                    v0 = relu2_f32(v0);
                    v1 = relu2_f32(v1);
                }
                *reinterpret_cast<float2*>(
                    out_f32 + static_cast<std::size_t>(begin + r0) * N + col) = make_float2(v0, v1);
            }
            if (r1 < count) {
                float v2 = __fmul_rn(acc[m][n][2], s0);
                float v3 = __fmul_rn(acc[m][n][3], s1);
                if constexpr (ScaleRelu2) {
                    v2 = relu2_f32(v2);
                    v3 = relu2_f32(v3);
                }
                *reinterpret_cast<float2*>(
                    out_f32 + static_cast<std::size_t>(begin + r1) * N + col) = make_float2(v2, v3);
            }
        }
    }
#else
    (void)a_fp8;
    (void)x_scale_dev;
    (void)w_fp8;
    (void)w_row_scale;
    (void)out_f32;
    (void)csr;
    (void)N;
    (void)K;
#endif
}

// ============================================================================================================
// 5. Grouped NVFP4 (on-the-fly E2M1 -> E4M3 SMEM unpack) Tensor Core GEMM (sm_89+ / sm_120a)
//    Reads packed E2M1 nibbles + E4M3 per-16 scales directly from DRAM into registers and unpacks
//    into double-buffered E4M3 SMEM, eliminating global NVFP4->FP8 dequant scratch buffers.
// ============================================================================================================

template <unsigned BM, bool IndirectA, bool ScaleRelu2>
__global__ __launch_bounds__(BM * 4U, 2) void grouped_nvfp4_gemm_kernel(
    const std::uint8_t* __restrict__ a_fp8, const float* __restrict__ x_scale_dev,
    const std::uint8_t* __restrict__ w_fp4, const std::uint8_t* __restrict__ w_block_scales,
    const float* __restrict__ w_row_scale, float* __restrict__ out_f32, CsrPlan csr,
    std::uint32_t N, std::uint32_t K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr unsigned kBN = 128U;
    constexpr unsigned kBK = 64U;
    constexpr unsigned kLd = 80U;
    constexpr unsigned kStages = 2U;
    constexpr unsigned kThreads = BM * 4U;
    constexpr unsigned kChunksPerThread = (kBN * 2U) / kThreads;  // 1 for BM=64, 2 for BM=32

    const std::uint32_t tid = blockIdx.x;
    if (tid >= *csr.tile_count) return;
    const std::uint32_t begin = csr.tile_begins[tid];
    const std::uint32_t end = csr.tile_begins[tid + 1U];
    const std::uint32_t count = end - begin;
    if (count == 0U) return;

    const std::uint32_t expert = csr.tile_experts[tid];
    const std::uint32_t out0 = blockIdx.y * kBN;

    __shared__ __align__(16) std::uint8_t sA[kStages][BM][kLd];
    __shared__ __align__(16) std::uint8_t sB[kStages][kBN][kLd];
    __shared__ std::uint32_t s_tok_idx[BM];

    const unsigned t = threadIdx.x;
    if constexpr (IndirectA) {
        if (t < count) s_tok_idx[t] = csr.sorted_tok_idx[begin + t];
        __syncthreads();
    }

    const unsigned warp = t >> 5U;
    const unsigned lane = t & 31U;
    const unsigned wm = (BM == 64U) ? (warp >> 2U) : 0U;
    const unsigned wn = warp & 3U;
    const unsigned warp_m = wm * 32U;
    const unsigned warp_n = wn * 32U;

    const std::size_t row_fp4_bytes = K >> 1U;
    const std::size_t row_sc_bytes = K >> 4U;
    const std::uint8_t* const w_fp4_exp = w_fp4 + static_cast<std::size_t>(expert) * N * row_fp4_bytes;
    const std::uint8_t* const w_sc_exp = w_block_scales + static_cast<std::size_t>(expert) * N * row_sc_bytes;

    const unsigned a_r = t >> 2U;
    const unsigned a_c16 = t & 3U;
    const bool a_row_valid = (a_r < count);
    const std::uint32_t a_src_row = a_row_valid ? (IndirectA ? s_tok_idx[a_r] : (begin + a_r)) : 0U;
    const std::uint8_t* const a_row_ptr = a_fp8 + static_cast<std::size_t>(a_src_row) * K;

    auto issue_a = [&](unsigned step, unsigned slot) {
        const std::uint32_t ka = step * kBK + a_c16 * 16U;
        const bool a_ok = a_row_valid && (ka < K);
        ptx::cp_async16_zfill(ptx::smem_addr(&sA[slot][a_r][a_c16 * 16U]),
                              a_ok ? (a_row_ptr + ka) : a_fp8, a_ok);
        ptx::cp_async_commit();
    };

    struct Nvfp4RegChunk {
        uint4 raw;
        std::uint16_t sp;
        bool valid;
    };

    auto load_b_regs = [&](unsigned step, Nvfp4RegChunk (&reg)[kChunksPerThread]) {
        const std::uint32_t k_base = step * kBK;
#pragma unroll
        for (unsigned p = 0U; p < kChunksPerThread; ++p) {
            const unsigned idx = t + p * kThreads;
            const unsigned bn = idx >> 1U;
            const unsigned h32 = idx & 1U;
            const std::uint32_t col = out0 + bn;
            const std::uint32_t kb = k_base + h32 * 32U;
            reg[p].valid = (col < N) && (kb < K);
            if (reg[p].valid) {
                reg[p].raw = ld_global_stream_u4(w_fp4_exp + static_cast<std::size_t>(col) * row_fp4_bytes + (kb >> 1U));
                reg[p].sp = ld_global_stream_u16(w_sc_exp + static_cast<std::size_t>(col) * row_sc_bytes + (kb >> 4U));
            }
        }
    };

    const __half2 inv6 = __float2half2_rn(1.0f / 6.0f);
    auto unpack_b_smem = [&](const Nvfp4RegChunk (&reg)[kChunksPerThread], unsigned slot) {
#pragma unroll
        for (unsigned p = 0U; p < kChunksPerThread; ++p) {
            const unsigned idx = t + p * kThreads;
            const unsigned bn = idx >> 1U;
            const unsigned h32 = idx & 1U;
            auto* dst = reinterpret_cast<uint4*>(&sB[slot][bn][h32 * 32U]);
            if (reg[p].valid) {
                const __half2 sc_h = __hmul2(e4m3x2_to_half2(static_cast<std::uint32_t>(reg[p].sp)), inv6);
                const __half2 s0_h = __low2half2(sc_h);
                const __half2 s1_h = __high2half2(sc_h);
                const uint2 r0 = unpack_nvfp4_8_to_fp8(reg[p].raw.x, s0_h);
                const uint2 r1 = unpack_nvfp4_8_to_fp8(reg[p].raw.y, s0_h);
                const uint2 r2 = unpack_nvfp4_8_to_fp8(reg[p].raw.z, s1_h);
                const uint2 r3 = unpack_nvfp4_8_to_fp8(reg[p].raw.w, s1_h);
                dst[0] = make_uint4(r0.x, r0.y, r1.x, r1.y);
                dst[1] = make_uint4(r2.x, r2.y, r3.x, r3.y);
            } else {
                dst[0] = make_uint4(0U, 0U, 0U, 0U);
                dst[1] = make_uint4(0U, 0U, 0U, 0U);
            }
        }
    };

    float acc[2][4][4];
#pragma unroll
    for (unsigned m = 0U; m < 2U; ++m)
#pragma unroll
        for (unsigned n = 0U; n < 4U; ++n)
#pragma unroll
            for (unsigned e = 0U; e < 4U; ++e) acc[m][n][e] = 0.0f;

    const unsigned steps = (K + kBK - 1U) / kBK;
    const bool warp_live = (warp_m < count) && (out0 + warp_n < N);
    const unsigned a_ld_row = lane & 15U;
    const unsigned a_ld_seg = (lane >> 4U) * 16U;
    const unsigned b_ld_row = ((lane >> 4U) * 8U) + (lane & 7U);
    const unsigned b_ld_seg = ((lane >> 3U) & 1U) * 16U;

    Nvfp4RegChunk b_regs[kChunksPerThread];
    issue_a(0U, 0U);
    load_b_regs(0U, b_regs);
    unpack_b_smem(b_regs, 0U);
    ptx::cp_async_wait<0>();
    __syncthreads();

    for (unsigned step = 0U; step < steps; ++step) {
        const unsigned cur = step & 1U;
        const unsigned nxt = cur ^ 1U;
        if (step + 1U < steps) {
            issue_a(step + 1U, nxt);
            load_b_regs(step + 1U, b_regs);
        }

        if (warp_live) {
#pragma unroll
            for (unsigned kk = 0U; kk < 2U; ++kk) {
                unsigned af[2][4];
#pragma unroll
                for (unsigned m = 0U; m < 2U; ++m) {
                    ptx::ldsm_x4(af[m], &sA[cur][warp_m + m * 16U + a_ld_row][kk * 32U + a_ld_seg]);
                }
#pragma unroll
                for (unsigned n = 0U; n < 4U; n += 2U) {
                    unsigned bf[4];
                    ptx::ldsm_x4(bf, &sB[cur][warp_n + n * 8U + b_ld_row][kk * 32U + b_ld_seg]);
#pragma unroll
                    for (unsigned m = 0U; m < 2U; ++m) {
                        lowprec::mma_fp8<false, false, false>(acc[m][n], af[m], bf[0], bf[1]);
                        lowprec::mma_fp8<false, false, false>(acc[m][n + 1U], af[m], bf[2], bf[3]);
                    }
                }
            }
        }

        if (step + 1U < steps) {
            unpack_b_smem(b_regs, nxt);
            ptx::cp_async_wait<0>();
            __syncthreads();
        }
    }

    if (!warp_live) return;

    const float scale_base = __fmul_rn(*x_scale_dev, 6.0f);
    const float* const rs_exp = ScaleRelu2 ? (w_row_scale + static_cast<std::size_t>(expert) * N) : nullptr;
    const unsigned g = lane >> 2U;
    const unsigned q = lane & 3U;

#pragma unroll
    for (unsigned n = 0U; n < 4U; ++n) {
        const std::uint32_t col = out0 + warp_n + n * 8U + 2U * q;
        if (col >= N) continue;
        float s0 = scale_base;
        float s1 = scale_base;
        if constexpr (ScaleRelu2) {
            s0 = __fmul_rn(scale_base, rs_exp[col]);
            s1 = __fmul_rn(scale_base, rs_exp[col + 1U]);
        }
#pragma unroll
        for (unsigned m = 0U; m < 2U; ++m) {
            const unsigned r0 = warp_m + m * 16U + g;
            const unsigned r1 = r0 + 8U;
            if (r0 < count) {
                float v0 = __fmul_rn(acc[m][n][0], s0);
                float v1 = __fmul_rn(acc[m][n][1], s1);
                if constexpr (ScaleRelu2) {
                    v0 = relu2_f32(v0);
                    v1 = relu2_f32(v1);
                }
                *reinterpret_cast<float2*>(
                    out_f32 + static_cast<std::size_t>(begin + r0) * N + col) = make_float2(v0, v1);
            }
            if (r1 < count) {
                float v2 = __fmul_rn(acc[m][n][2], s0);
                float v3 = __fmul_rn(acc[m][n][3], s1);
                if constexpr (ScaleRelu2) {
                    v2 = relu2_f32(v2);
                    v3 = relu2_f32(v3);
                }
                *reinterpret_cast<float2*>(
                    out_f32 + static_cast<std::size_t>(begin + r1) * N + col) = make_float2(v2, v3);
            }
        }
    }
#else
    (void)a_fp8;
    (void)x_scale_dev;
    (void)w_fp4;
    (void)w_block_scales;
    (void)w_row_scale;
    (void)out_f32;
    (void)csr;
    (void)N;
    (void)K;
#endif
}

}  // namespace

// ============================================================================================================
// Public Host API
// ============================================================================================================

std::size_t csr_workspace_bytes(std::uint32_t max_rows, std::uint32_t top_k, std::uint32_t experts) noexcept {
    const std::uint32_t max_tiles = max_tiles_for(max_rows, top_k, experts, kMinTileM);
    const std::uint32_t max_blocks = csr_multi_blocks_for(max_rows, top_k, experts);
    std::size_t bytes = 0U;
    bytes += align_up(static_cast<std::size_t>(experts) * sizeof(std::uint32_t), kAlign256);            // counts
    bytes += align_up(static_cast<std::size_t>(experts + 1U) * sizeof(std::uint32_t), kAlign256);       // offsets
    bytes += align_up(static_cast<std::size_t>(max_tiles) * sizeof(std::uint32_t), kAlign256);          // tile_experts
    bytes += align_up(static_cast<std::size_t>(max_tiles + 1U) * sizeof(std::uint32_t), kAlign256);     // tile_begins
    bytes += align_up(sizeof(std::uint32_t), kAlign256);                                                 // tile_count
    if (max_blocks > 0U) {
        bytes += align_up(static_cast<std::size_t>(max_blocks) * experts * sizeof(std::uint32_t), kAlign256);
    }
    return bytes;
}

CsrPlan bind_csr_plan(void* workspace, std::uint32_t max_rows, std::uint32_t top_k,
                      std::uint32_t experts, std::uint32_t tile_m,
                      std::uint32_t* sorted_tok_idx, std::uint32_t* tok_to_sorted) noexcept {
    CsrPlan plan{};
    plan.sorted_tok_idx = sorted_tok_idx;
    plan.tok_to_sorted = tok_to_sorted;
    plan.max_tiles = max_tiles_for(max_rows, top_k, experts, kMinTileM);
    plan.max_blocks = csr_multi_blocks_for(max_rows, top_k, experts);
    plan.tile_m = (tile_m == kMinTileM) ? kMinTileM : kWideTileM;

    auto* p = static_cast<std::uint8_t*>(workspace);
    auto take = [&](std::size_t count) -> std::uint32_t* {
        auto* out = reinterpret_cast<std::uint32_t*>(p);
        p += align_up(count * sizeof(std::uint32_t), kAlign256);
        return out;
    };
    plan.counts = take(experts);
    plan.offsets = take(static_cast<std::size_t>(experts) + 1U);
    plan.tile_experts = take(plan.max_tiles);
    plan.tile_begins = take(static_cast<std::size_t>(plan.max_tiles) + 1U);
    plan.tile_count = take(1U);
    if (plan.max_blocks > 0U) {
        plan.block_counts = take(static_cast<std::size_t>(plan.max_blocks) * experts);
    }
    return plan;
}

cudaError_t enqueue_build_csr(const std::uint32_t* routes, std::uint32_t rows, std::uint32_t top_k,
                              std::uint32_t experts, const CsrPlan& csr, cudaStream_t stream) {
    if (rows == 0U || top_k == 0U) return cudaSuccess;
    if (routes == nullptr || experts == 0U || experts > kMaxFastExperts ||
        csr.counts == nullptr || csr.offsets == nullptr ||
        csr.sorted_tok_idx == nullptr || csr.tok_to_sorted == nullptr ||
        csr.tile_experts == nullptr || csr.tile_begins == nullptr || csr.tile_count == nullptr ||
        (csr.tile_m != kMinTileM && csr.tile_m != kWideTileM)) {
        return cudaErrorInvalidValue;
    }

    const std::uint32_t total = rows * top_k;
    const std::uint32_t num_blocks = csr_multi_blocks_for(rows, top_k, experts);
    if (num_blocks >= 2U && csr.block_counts != nullptr && num_blocks <= csr.max_blocks) {
        build_csr_hist_kernel<<<num_blocks, 256U, 0, stream>>>(routes, total, experts, num_blocks, csr.block_counts);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        if (static_cast<std::uint64_t>(experts) * num_blocks >= kCsrMultiScanMinCells && experts > 32U) {
            const std::uint32_t scan_blocks = (experts + 31U) >> 5U;
            build_csr_block_prefix_kernel<<<scan_blocks, 256U, 0, stream>>>(
                experts, num_blocks, csr.block_counts, csr.counts);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            build_csr_expert_scan_kernel<<<1U, 256U, 0, stream>>>(experts, csr);
        } else {
            build_csr_scan_kernel<<<1U, 256U, 0, stream>>>(experts, num_blocks, csr);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        const std::uint32_t per_block = (total + num_blocks - 1U) / num_blocks;
        const std::uint32_t per_warp = (per_block + kCsrWarps - 1U) / kCsrWarps;
        const std::uint32_t max_w_iters = (per_warp + 31U) >> 5U;
        const std::size_t scatter_smem = static_cast<std::size_t>(kCsrWarps) * experts * sizeof(std::uint32_t);
        if (max_w_iters <= 5U) {
            build_csr_scatter_kernel<5U><<<num_blocks, 256U, scatter_smem, stream>>>(
                routes, total, top_k, experts, num_blocks, csr);
        } else if (max_w_iters <= 8U) {
            build_csr_scatter_kernel<8U><<<num_blocks, 256U, scatter_smem, stream>>>(
                routes, total, top_k, experts, num_blocks, csr);
        } else if (max_w_iters <= 16U) {
            build_csr_scatter_kernel<16U><<<num_blocks, 256U, scatter_smem, stream>>>(
                routes, total, top_k, experts, num_blocks, csr);
        } else if (max_w_iters <= 32U) {
            build_csr_scatter_kernel<32U><<<num_blocks, 256U, scatter_smem, stream>>>(
                routes, total, top_k, experts, num_blocks, csr);
        } else {
            build_csr_scatter_kernel<0U><<<num_blocks, 256U, scatter_smem, stream>>>(
                routes, total, top_k, experts, num_blocks, csr);
        }
        return cudaGetLastError();
    }

    build_csr_single_cta_kernel<<<1U, 256U, 0, stream>>>(routes, rows, top_k, experts, csr);
    return cudaGetLastError();
}

cudaError_t enqueue_grouped_bf16_up_relu2(const __nv_bfloat16* x_bf16, const __nv_bfloat16* w_bf16,
                                          __nv_bfloat16* out_bf16, const CsrPlan& csr,
                                          std::uint32_t max_tiles_launch, std::uint32_t N, std::uint32_t K,
                                          cudaStream_t stream) {
    if (max_tiles_launch == 0U || N == 0U || K == 0U) return cudaSuccess;
    const std::uint32_t n_blocks = (N + 127U) / 128U;
    const dim3 grid(max_tiles_launch, n_blocks);
    if (csr.tile_m == kMinTileM) {
        grouped_bf16_gemm_kernel<kMinTileM, true, true><<<grid, kMinTileM * 4U, 0, stream>>>(
            x_bf16, w_bf16, out_bf16, csr, N, K);
    } else {
        grouped_bf16_gemm_kernel<kWideTileM, true, true><<<grid, kWideTileM * 4U, 0, stream>>>(
            x_bf16, w_bf16, out_bf16, csr, N, K);
    }
    return cudaGetLastError();
}

cudaError_t enqueue_grouped_bf16_down_f32(const __nv_bfloat16* act_bf16, const __nv_bfloat16* w_bf16,
                                          float* out_f32, const CsrPlan& csr,
                                          std::uint32_t max_tiles_launch, std::uint32_t N, std::uint32_t K,
                                          cudaStream_t stream) {
    if (max_tiles_launch == 0U || N == 0U || K == 0U) return cudaSuccess;
    const std::uint32_t n_blocks = (N + 127U) / 128U;
    const dim3 grid(max_tiles_launch, n_blocks);
    if (csr.tile_m == kMinTileM) {
        grouped_bf16_gemm_kernel<kMinTileM, false, false><<<grid, kMinTileM * 4U, 0, stream>>>(
            act_bf16, w_bf16, out_f32, csr, N, K);
    } else {
        grouped_bf16_gemm_kernel<kWideTileM, false, false><<<grid, kWideTileM * 4U, 0, stream>>>(
            act_bf16, w_bf16, out_f32, csr, N, K);
    }
    return cudaGetLastError();
}

cudaError_t enqueue_grouped_fp8_up_relu2(const std::uint8_t* x_fp8, const float* x_scale_dev,
                                         const std::uint8_t* w_fp8, const float* w_row_scale,
                                         float* out_f32, const CsrPlan& csr,
                                         std::uint32_t max_tiles_launch, std::uint32_t N, std::uint32_t K,
                                         cudaStream_t stream) {
    if (max_tiles_launch == 0U || N == 0U || K == 0U) return cudaSuccess;
    const std::uint32_t n_blocks = (N + 127U) / 128U;
    const dim3 grid(max_tiles_launch, n_blocks);
    if (csr.tile_m == kMinTileM) {
        grouped_fp8_gemm_kernel<kMinTileM, true, true><<<grid, kMinTileM * 4U, 0, stream>>>(
            x_fp8, x_scale_dev, w_fp8, w_row_scale, out_f32, csr, N, K);
    } else {
        grouped_fp8_gemm_kernel<kWideTileM, true, true><<<grid, kWideTileM * 4U, 0, stream>>>(
            x_fp8, x_scale_dev, w_fp8, w_row_scale, out_f32, csr, N, K);
    }
    return cudaGetLastError();
}

cudaError_t enqueue_grouped_fp8_down_f32(const std::uint8_t* act_fp8, const float* x_scale_dev,
                                         const std::uint8_t* w_fp8, float* out_f32, const CsrPlan& csr,
                                         std::uint32_t max_tiles_launch, std::uint32_t N, std::uint32_t K,
                                         cudaStream_t stream) {
    if (max_tiles_launch == 0U || N == 0U || K == 0U) return cudaSuccess;
    const std::uint32_t n_blocks = (N + 127U) / 128U;
    const dim3 grid(max_tiles_launch, n_blocks);
    if (csr.tile_m == kMinTileM) {
        grouped_fp8_gemm_kernel<kMinTileM, false, false><<<grid, kMinTileM * 4U, 0, stream>>>(
            act_fp8, x_scale_dev, w_fp8, nullptr, out_f32, csr, N, K);
    } else {
        grouped_fp8_gemm_kernel<kWideTileM, false, false><<<grid, kWideTileM * 4U, 0, stream>>>(
            act_fp8, x_scale_dev, w_fp8, nullptr, out_f32, csr, N, K);
    }
    return cudaGetLastError();
}

cudaError_t enqueue_grouped_nvfp4_up_relu2(const std::uint8_t* x_fp8, const float* x_scale_dev,
                                           const std::uint8_t* w_fp4, const std::uint8_t* w_block_scales,
                                           const float* w_row_scale, float* out_f32, const CsrPlan& csr,
                                           std::uint32_t max_tiles_launch, std::uint32_t N, std::uint32_t K,
                                           cudaStream_t stream) {
    if (max_tiles_launch == 0U || N == 0U || K == 0U) return cudaSuccess;
    const std::uint32_t n_blocks = (N + 127U) / 128U;
    const dim3 grid(max_tiles_launch, n_blocks);
    if (csr.tile_m == kMinTileM) {
        grouped_nvfp4_gemm_kernel<kMinTileM, true, true><<<grid, kMinTileM * 4U, 0, stream>>>(
            x_fp8, x_scale_dev, w_fp4, w_block_scales, w_row_scale, out_f32, csr, N, K);
    } else {
        grouped_nvfp4_gemm_kernel<kWideTileM, true, true><<<grid, kWideTileM * 4U, 0, stream>>>(
            x_fp8, x_scale_dev, w_fp4, w_block_scales, w_row_scale, out_f32, csr, N, K);
    }
    return cudaGetLastError();
}

cudaError_t enqueue_grouped_nvfp4_down_f32(const std::uint8_t* act_fp8, const float* x_scale_dev,
                                           const std::uint8_t* w_fp4, const std::uint8_t* w_block_scales,
                                           float* out_f32, const CsrPlan& csr,
                                           std::uint32_t max_tiles_launch, std::uint32_t N, std::uint32_t K,
                                           cudaStream_t stream) {
    if (max_tiles_launch == 0U || N == 0U || K == 0U) return cudaSuccess;
    const std::uint32_t n_blocks = (N + 127U) / 128U;
    const dim3 grid(max_tiles_launch, n_blocks);
    if (csr.tile_m == kMinTileM) {
        grouped_nvfp4_gemm_kernel<kMinTileM, false, false><<<grid, kMinTileM * 4U, 0, stream>>>(
            act_fp8, x_scale_dev, w_fp4, w_block_scales, nullptr, out_f32, csr, N, K);
    } else {
        grouped_nvfp4_gemm_kernel<kWideTileM, false, false><<<grid, kWideTileM * 4U, 0, stream>>>(
            act_fp8, x_scale_dev, w_fp4, w_block_scales, nullptr, out_f32, csr, N, K);
    }
    return cudaGetLastError();
}

}  // namespace strix::cuda::core::moe_grouped_csr
