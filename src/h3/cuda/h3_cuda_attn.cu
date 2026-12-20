// MiniMax-H3-Image CUDA sm_120a Non-Causal Tensor Core Flash Attention.
//   1. BF16 D128 (DiT 56 heads + Token Refiner), fused single-pass (no split-KV partials).
//   2. FP16 D64  (Image VAE 16 heads), reads interleaved QKV directly.
// Reuses strix::cuda::core::ptx (cp_async16_zfill, mma_bf16, mma_f16).

#include "h3_cuda_backend.hpp"
#include "h3_cuda_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace strix::h3::cuda {

namespace {

using strix::cuda::core::ptx::cp_async16_zfill;
using strix::cuda::core::ptx::cp_async_commit;
using strix::cuda::core::ptx::cp_async_wait;
using strix::cuda::core::ptx::mma_bf16;
using strix::cuda::core::ptx::mma_f16;
using strix::cuda::core::ptx::smem_addr;

constexpr float kLog2e = 1.4426950408889634074F;

// =================================================================================================
// 1. BF16 D128 Non-Causal Flash Attention (DiT)
//    Each block: 1 head, 64 query rows (4 warps x 16 rows).
//    Keys processed in tiles of 32. Exact FP32 online exp2 softmax.
//    Wait-free Q in registers? Even simpler & fast in shared memory:
//      sQ [64][128] bf16 (16 KB), sK [32][128] bf16 (8 KB), sV [32][128] bf16 (8 KB) -> 32 KB total.
//    For each key tile:
//      - S = Q * K^T  (m16n8k16 bf16, 4 n8 tiles per warp = 16x32 scores)
//      - Online softmax update (row max m, row sum l, rescale O)
//      - O += P * V   (m16n8k16 bf16, 16 n8 tiles across d=128)
// =================================================================================================

constexpr int kQB128 = 64, kKB128 = 32, kD128 = 128, kHeads128 = 56;
constexpr int kStride128 = kD128 + 8;  // 136 bf16 = 272 bytes (16B aligned, bank-conflict friendly)

__device__ __forceinline__ unsigned pack_bf16x2(std::uint16_t lo, std::uint16_t hi) {
    return static_cast<unsigned>(lo) | (static_cast<unsigned>(hi) << 16U);
}

__global__ __launch_bounds__(128) void flash_attn_bf16_d128_kernel(
    const std::uint16_t* __restrict__ Q,
    const std::uint16_t* __restrict__ K,
    const std::uint16_t* __restrict__ Vt,
    std::uint64_t vt_pitch,
    std::uint32_t rows,
    std::uint32_t keys,
    std::uint16_t* __restrict__ O) {
    __shared__ __align__(16) std::uint16_t sQ[kQB128 * kStride128];
    __shared__ __align__(16) std::uint16_t sK[kKB128 * kStride128];
    __shared__ __align__(16) std::uint16_t sV[kKB128 * kStride128];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gid = lane >> 2;  // 0..7
    const int tig = lane & 3;   // 0..3

    const std::uint32_t q_base = blockIdx.x * kQB128;
    const std::uint32_t h = blockIdx.y;
    const std::uint32_t inner = kHeads128 * kD128;
    const float scale = (1.0F / 11.313708498984761F) * kLog2e;  // 1/sqrt(128) * log2(e)

    // Load Q tile [64][128] (64*128*2 = 16KB = 1024 uint4 => 8 uint4 per thread)
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128;
        const int r = idx >> 4;          // 0..63
        const int c = (idx & 15) << 3;   // 0, 8, ..., 120
        const std::uint32_t gr = q_base + r;
        const bool ok = gr < rows;
        cp_async16_zfill(smem_addr(&sQ[r * kStride128 + c]),
                         ok ? (Q + static_cast<std::uint64_t>(gr) * inner + h * kD128 + c) : Q, ok);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    // Per-warp output accumulator: 16 rows x 128 dims => 16 n8 tiles x 4 floats = 64 floats
    float o_acc[16][4];
#pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
        o_acc[ni][0] = 0.0F; o_acc[ni][1] = 0.0F;
        o_acc[ni][2] = 0.0F; o_acc[ni][3] = 0.0F;
    }
    // Online softmax state for the two rows owned by this thread (gid and gid + 8)
    float m0 = -1e30F, m1 = -1e30F;
    float l0 = 0.0F, l1 = 0.0F;

    const std::uint16_t* vt_head = Vt + static_cast<std::uint64_t>(h) * kD128 * vt_pitch;
    const std::uint32_t k_tiles = (keys + kKB128 - 1U) / kKB128;
    const int wr = warp * 16;

    for (std::uint32_t kt = 0; kt < k_tiles; ++kt) {
        const std::uint32_t k_base = kt * kKB128;

        // Load K [32][128] via cp.async (512 uint4 => 4 uint4/thread)
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 128;
            const int r = idx >> 4;
            const int c = (idx & 15) << 3;
            const std::uint32_t gk = k_base + r;
            const bool ok = gk < keys;
            cp_async16_zfill(smem_addr(&sK[r * kStride128 + c]),
                             ok ? (K + static_cast<std::uint64_t>(gk) * inner + h * kD128 + c) : K, ok);
        }
        cp_async_commit();

        // Load V^T [128][32] transposed into sV[32][128]
        for (int idx = tid; idx < kD128 * kKB128; idx += 128) {
            const int d = idx >> 5;   // 0..127
            const int kk = idx & 31;  // 0..31
            const std::uint32_t gk = k_base + kk;
            sV[kk * kStride128 + d] = (gk < keys) ? vt_head[static_cast<std::uint64_t>(d) * vt_pitch + gk] : 0;
        }
        cp_async_wait<0>();
        __syncthreads();

        // S = Q * K^T : 16 x 32 per warp (4 n8 tiles)
        float s_acc[4][4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            s_acc[ni][0] = 0.0F; s_acc[ni][1] = 0.0F;
            s_acc[ni][2] = 0.0F; s_acc[ni][3] = 0.0F;
        }
#pragma unroll
        for (int ks = 0; ks < kD128 / 16; ++ks) {
            const int d0 = ks * 16 + tig * 2;
            const int d1 = d0 + 8;
            const unsigned a0 = *reinterpret_cast<const unsigned*>(&sQ[(wr + gid) * kStride128 + d0]);
            const unsigned a1 = *reinterpret_cast<const unsigned*>(&sQ[(wr + gid + 8) * kStride128 + d0]);
            const unsigned a2 = *reinterpret_cast<const unsigned*>(&sQ[(wr + gid) * kStride128 + d1]);
            const unsigned a3 = *reinterpret_cast<const unsigned*>(&sQ[(wr + gid + 8) * kStride128 + d1]);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int kk = ni * 8 + gid;
                const unsigned b0 = *reinterpret_cast<const unsigned*>(&sK[kk * kStride128 + d0]);
                const unsigned b1 = *reinterpret_cast<const unsigned*>(&sK[kk * kStride128 + d1]);
                mma_bf16(s_acc[ni], a0, a1, a2, a3, b0, b1);
            }
        }

        // Mask out-of-bounds keys & scale by 1/sqrt(128) * log2(e)
        float rm0 = -1e30F, rm1 = -1e30F;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const std::uint32_t k0 = k_base + ni * 8 + tig * 2;
            const std::uint32_t k1 = k0 + 1;
            const float s00 = k0 < keys ? s_acc[ni][0] * scale : -1e30F;
            const float s01 = k1 < keys ? s_acc[ni][1] * scale : -1e30F;
            const float s10 = k0 < keys ? s_acc[ni][2] * scale : -1e30F;
            const float s11 = k1 < keys ? s_acc[ni][3] * scale : -1e30F;
            s_acc[ni][0] = s00; s_acc[ni][1] = s01;
            s_acc[ni][2] = s10; s_acc[ni][3] = s11;
            rm0 = fmaxf(rm0, fmaxf(s00, s01));
            rm1 = fmaxf(rm1, fmaxf(s10, s11));
        }
        // Warp reduction across tig (4 lanes share a row)
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffU, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffU, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffU, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffU, rm1, 2));

        const float nm0 = fmaxf(m0, rm0);
        const float nm1 = fmaxf(m1, rm1);
        const float alpha0 = (m0 == -1e30F) ? 0.0F : exp2f(m0 - nm0);
        const float alpha1 = (m1 == -1e30F) ? 0.0F : exp2f(m1 - nm1);

        float rl0 = 0.0F, rl1 = 0.0F;
        std::uint16_t p_bf16[4][4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const float p00 = exp2f(s_acc[ni][0] - nm0);
            const float p01 = exp2f(s_acc[ni][1] - nm0);
            const float p10 = exp2f(s_acc[ni][2] - nm1);
            const float p11 = exp2f(s_acc[ni][3] - nm1);
            rl0 += p00 + p01;
            rl1 += p10 + p11;
            p_bf16[ni][0] = dev_f32_to_bf16_rne(p00);
            p_bf16[ni][1] = dev_f32_to_bf16_rne(p01);
            p_bf16[ni][2] = dev_f32_to_bf16_rne(p10);
            p_bf16[ni][3] = dev_f32_to_bf16_rne(p11);
        }
        rl0 += __shfl_xor_sync(0xffffffffU, rl0, 1);
        rl0 += __shfl_xor_sync(0xffffffffU, rl0, 2);
        rl1 += __shfl_xor_sync(0xffffffffU, rl1, 1);
        rl1 += __shfl_xor_sync(0xffffffffU, rl1, 2);

        l0 = l0 * alpha0 + rl0;
        l1 = l1 * alpha1 + rl1;
        m0 = nm0;
        m1 = nm1;

        // Rescale O
#pragma unroll
        for (int ni = 0; ni < 16; ++ni) {
            o_acc[ni][0] *= alpha0; o_acc[ni][1] *= alpha0;
            o_acc[ni][2] *= alpha1; o_acc[ni][3] *= alpha1;
        }

        // O += P * V (2 x k16 steps across 32 keys)
        // P fragment matches C fragment layout of s_acc directly!
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int n0 = ks * 2;
            const int n1 = n0 + 1;
            const unsigned a0 = pack_bf16x2(p_bf16[n0][0], p_bf16[n0][1]);
            const unsigned a1 = pack_bf16x2(p_bf16[n0][2], p_bf16[n0][3]);
            const unsigned a2 = pack_bf16x2(p_bf16[n1][0], p_bf16[n1][1]);
            const unsigned a3 = pack_bf16x2(p_bf16[n1][2], p_bf16[n1][3]);
            const int k0 = ks * 16 + tig * 2;
#pragma unroll
            for (int ni = 0; ni < 16; ++ni) {
                const int d = ni * 8 + gid;
                const unsigned b0 = pack_bf16x2(sV[(k0 + 0) * kStride128 + d], sV[(k0 + 1) * kStride128 + d]);
                const unsigned b1 = pack_bf16x2(sV[(k0 + 8) * kStride128 + d], sV[(k0 + 9) * kStride128 + d]);
                mma_bf16(o_acc[ni], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    // Write normalized output O[row][h*128 + d]
    const float inv_l0 = l0 > 0.0F ? (1.0F / l0) : 0.0F;
    const float inv_l1 = l1 > 0.0F ? (1.0F / l1) : 0.0F;
    const std::uint32_t r0 = q_base + wr + gid;
    const std::uint32_t r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
        const std::uint32_t d0 = h * kD128 + ni * 8 + tig * 2;
        const std::uint32_t d1 = d0 + 1;
        if (r0 < rows) {
            O[static_cast<std::uint64_t>(r0) * inner + d0] = dev_f32_to_bf16_rne(o_acc[ni][0] * inv_l0);
            O[static_cast<std::uint64_t>(r0) * inner + d1] = dev_f32_to_bf16_rne(o_acc[ni][1] * inv_l0);
        }
        if (r1 < rows) {
            O[static_cast<std::uint64_t>(r1) * inner + d0] = dev_f32_to_bf16_rne(o_acc[ni][2] * inv_l1);
            O[static_cast<std::uint64_t>(r1) * inner + d1] = dev_f32_to_bf16_rne(o_acc[ni][3] * inv_l1);
        }
    }
}

// =================================================================================================
// 2. FP16 D64 Non-Causal Flash Attention (Image VAE, 16 heads)
//    Reads interleaved QKV [rows][3 * heads * 64], writes O [rows][heads * 64].
// =================================================================================================

constexpr int kQB64 = 64, kKB64 = 32, kD64 = 64, kStride64 = 72;

__global__ __launch_bounds__(128) void flash_attn_f16_d64_kernel(
    const std::uint16_t* __restrict__ QKV,
    std::uint32_t rows,
    std::uint32_t heads,
    std::uint16_t* __restrict__ O) {
    __shared__ __align__(16) std::uint16_t sQ[kQB64 * kStride64];
    __shared__ __align__(16) std::uint16_t sK[kKB64 * kStride64];
    __shared__ __align__(16) std::uint16_t sV[kKB64 * kStride64];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    const std::uint32_t q_base = blockIdx.x * kQB64;
    const std::uint32_t h = blockIdx.y;
    const std::uint32_t width = heads * kD64;
    const std::uint32_t qkv_stride = 3U * width;
    const float scale = 0.125F * kLog2e;  // 1/sqrt(64) * log2(e)

    for (int idx = tid; idx < kQB64 * kD64; idx += 128) {
        const int r = idx >> 6;
        const int c = idx & 63;
        const std::uint32_t gr = q_base + r;
        sQ[r * kStride64 + c] = (gr < rows) ? QKV[static_cast<std::uint64_t>(gr) * qkv_stride + h * kD64 + c] : 0;
    }
    __syncthreads();

    float o_acc[8][4];
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        o_acc[ni][0] = 0.0F; o_acc[ni][1] = 0.0F;
        o_acc[ni][2] = 0.0F; o_acc[ni][3] = 0.0F;
    }
    float m0 = -1e30F, m1 = -1e30F;
    float l0 = 0.0F, l1 = 0.0F;
    const std::uint32_t k_tiles = (rows + kKB64 - 1U) / kKB64;
    const int wr = warp * 16;

    for (std::uint32_t kt = 0; kt < k_tiles; ++kt) {
        const std::uint32_t k_base = kt * kKB64;
        for (int idx = tid; idx < kKB64 * kD64; idx += 128) {
            const int r = idx >> 6;
            const int c = idx & 63;
            const std::uint32_t gk = k_base + r;
            if (gk < rows) {
                const std::uint64_t base = static_cast<std::uint64_t>(gk) * qkv_stride + h * kD64 + c;
                sK[r * kStride64 + c] = QKV[base + width];
                sV[r * kStride64 + c] = QKV[base + 2U * width];
            } else {
                sK[r * kStride64 + c] = 0;
                sV[r * kStride64 + c] = 0;
            }
        }
        __syncthreads();

        float s_acc[4][4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            s_acc[ni][0] = 0.0F; s_acc[ni][1] = 0.0F;
            s_acc[ni][2] = 0.0F; s_acc[ni][3] = 0.0F;
        }
#pragma unroll
        for (int ks = 0; ks < kD64 / 16; ++ks) {
            const int d0 = ks * 16 + tig * 2;
            const int d1 = d0 + 8;
            const unsigned a0 = *reinterpret_cast<const unsigned*>(&sQ[(wr + gid) * kStride64 + d0]);
            const unsigned a1 = *reinterpret_cast<const unsigned*>(&sQ[(wr + gid + 8) * kStride64 + d0]);
            const unsigned a2 = *reinterpret_cast<const unsigned*>(&sQ[(wr + gid) * kStride64 + d1]);
            const unsigned a3 = *reinterpret_cast<const unsigned*>(&sQ[(wr + gid + 8) * kStride64 + d1]);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int kk = ni * 8 + gid;
                const unsigned b0 = *reinterpret_cast<const unsigned*>(&sK[kk * kStride64 + d0]);
                const unsigned b1 = *reinterpret_cast<const unsigned*>(&sK[kk * kStride64 + d1]);
                mma_f16(s_acc[ni], a0, a1, a2, a3, b0, b1);
            }
        }

        float rm0 = -1e30F, rm1 = -1e30F;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const std::uint32_t k0 = k_base + ni * 8 + tig * 2;
            const std::uint32_t k1 = k0 + 1;
            const float s00 = k0 < rows ? s_acc[ni][0] * scale : -1e30F;
            const float s01 = k1 < rows ? s_acc[ni][1] * scale : -1e30F;
            const float s10 = k0 < rows ? s_acc[ni][2] * scale : -1e30F;
            const float s11 = k1 < rows ? s_acc[ni][3] * scale : -1e30F;
            s_acc[ni][0] = s00; s_acc[ni][1] = s01;
            s_acc[ni][2] = s10; s_acc[ni][3] = s11;
            rm0 = fmaxf(rm0, fmaxf(s00, s01));
            rm1 = fmaxf(rm1, fmaxf(s10, s11));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffU, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffU, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffU, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffU, rm1, 2));

        const float nm0 = fmaxf(m0, rm0);
        const float nm1 = fmaxf(m1, rm1);
        const float alpha0 = (m0 == -1e30F) ? 0.0F : exp2f(m0 - nm0);
        const float alpha1 = (m1 == -1e30F) ? 0.0F : exp2f(m1 - nm1);

        float rl0 = 0.0F, rl1 = 0.0F;
        std::uint16_t p_f16[4][4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const float p00 = exp2f(s_acc[ni][0] - nm0);
            const float p01 = exp2f(s_acc[ni][1] - nm0);
            const float p10 = exp2f(s_acc[ni][2] - nm1);
            const float p11 = exp2f(s_acc[ni][3] - nm1);
            rl0 += p00 + p01;
            rl1 += p10 + p11;
            p_f16[ni][0] = dev_f32_to_f16_rne(p00);
            p_f16[ni][1] = dev_f32_to_f16_rne(p01);
            p_f16[ni][2] = dev_f32_to_f16_rne(p10);
            p_f16[ni][3] = dev_f32_to_f16_rne(p11);
        }
        rl0 += __shfl_xor_sync(0xffffffffU, rl0, 1);
        rl0 += __shfl_xor_sync(0xffffffffU, rl0, 2);
        rl1 += __shfl_xor_sync(0xffffffffU, rl1, 1);
        rl1 += __shfl_xor_sync(0xffffffffU, rl1, 2);

        l0 = l0 * alpha0 + rl0;
        l1 = l1 * alpha1 + rl1;
        m0 = nm0;
        m1 = nm1;

#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            o_acc[ni][0] *= alpha0; o_acc[ni][1] *= alpha0;
            o_acc[ni][2] *= alpha1; o_acc[ni][3] *= alpha1;
        }

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int n0 = ks * 2, n1 = n0 + 1;
            const unsigned a0 = pack_bf16x2(p_f16[n0][0], p_f16[n0][1]);
            const unsigned a1 = pack_bf16x2(p_f16[n0][2], p_f16[n0][3]);
            const unsigned a2 = pack_bf16x2(p_f16[n1][0], p_f16[n1][1]);
            const unsigned a3 = pack_bf16x2(p_f16[n1][2], p_f16[n1][3]);
            const int k0 = ks * 16 + tig * 2;
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int d = ni * 8 + gid;
                const unsigned b0 = pack_bf16x2(sV[(k0 + 0) * kStride64 + d], sV[(k0 + 1) * kStride64 + d]);
                const unsigned b1 = pack_bf16x2(sV[(k0 + 8) * kStride64 + d], sV[(k0 + 9) * kStride64 + d]);
                mma_f16(o_acc[ni], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = l0 > 0.0F ? (1.0F / l0) : 0.0F;
    const float inv_l1 = l1 > 0.0F ? (1.0F / l1) : 0.0F;
    const std::uint32_t r0 = q_base + wr + gid;
    const std::uint32_t r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const std::uint32_t d0 = h * kD64 + ni * 8 + tig * 2;
        const std::uint32_t d1 = d0 + 1;
        if (r0 < rows) {
            O[static_cast<std::uint64_t>(r0) * width + d0] = dev_f32_to_f16_rne(o_acc[ni][0] * inv_l0);
            O[static_cast<std::uint64_t>(r0) * width + d1] = dev_f32_to_f16_rne(o_acc[ni][1] * inv_l0);
        }
        if (r1 < rows) {
            O[static_cast<std::uint64_t>(r1) * width + d0] = dev_f32_to_f16_rne(o_acc[ni][2] * inv_l1);
            O[static_cast<std::uint64_t>(r1) * width + d1] = dev_f32_to_f16_rne(o_acc[ni][3] * inv_l1);
        }
    }
}

}  // namespace

void launch_flash_attn_bf16_d128(const std::uint16_t* d_q, const std::uint16_t* d_k,
                                 const std::uint16_t* d_vt, std::uint64_t vt_pitch,
                                 std::uint32_t rows, std::uint32_t keys,
                                 std::uint16_t* d_out, void* stream) {
    if (rows == 0 || keys == 0) return;
    dim3 grid(div_up(rows, kQB128), kHeads128);
    flash_attn_bf16_d128_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        d_q, d_k, d_vt, vt_pitch, rows, keys, d_out);
    check_launch("flash_attn_bf16_d128");
}

void launch_flash_attn_f16_d64(const std::uint16_t* d_qkv, std::uint32_t rows,
                               std::uint32_t heads, std::uint16_t* d_out,
                               void* stream) {
    if (rows == 0 || heads == 0) return;
    dim3 grid(div_up(rows, kQB64), heads);
    flash_attn_f16_d64_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        d_qkv, rows, heads, d_out);
    check_launch("flash_attn_f16_d64");
}

}  // namespace strix::h3::cuda
