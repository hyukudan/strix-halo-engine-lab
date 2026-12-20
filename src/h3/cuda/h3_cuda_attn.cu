// MiniMax-H3-Image CUDA sm_120a Non-Causal Tensor Core Flash Attention v2.
//   1. BF16 D128 (DiT 56 heads + Token Refiner), BM=128 BN=64:
//      - Q held in registers (0 B extra smem; staged via sK[0]/sV[0]).
//      - 2-stage cp.async double-buffered K and row-major V (kills transpose_v & d_vt).
//      - XOR-swizzled smem + ldmatrix.x4 / ldmatrix.x4.trans (bank-conflict free).
//      - Hardware cvt.rn.bf16x2.f32 + __any_sync(alpha != 1) rescale skip.
//   2. FP16 D64 (Image VAE 16 heads), batched (grid.z = batch), BM=64 BN=64:
//      - Fixes head-interleaved to_qkv [L][heads][3][64] (h*192 + 0/64/128).
//      - Q in registers, 2-stage cp.async, ldmatrix.x4 / ldmatrix.x4.trans, hw f16x2.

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
using strix::cuda::core::ptx::ldsm_x4;
using strix::cuda::core::ptx::ldsm_x4_trans;
using strix::cuda::core::ptx::mma_bf16;
using strix::cuda::core::ptx::mma_f16;
using strix::cuda::core::ptx::smem_addr;

constexpr float kLog2e = 1.4426950408889634074F;

// PTX: pack lo in lower 16 bits, hi in upper 16 bits (cvt packs first src into high half).
__device__ __forceinline__ unsigned f32x2_to_bf16x2_rn(float lo, float hi) {
    unsigned r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ unsigned f32x2_to_f16x2_rn(float lo, float hi) {
    unsigned r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ int swz(int r, int c16) {
    return c16 ^ (r & 7);
}

// =================================================================================================
// 1. BF16 D128 Flash Attention v2 (BM=128, BN=64, 8 warps = 256 threads, 64 KB smem)
// =================================================================================================

constexpr int kBM128 = 128, kBN128 = 64, kD128 = 128, kHeads128 = 56;
constexpr int kThreads128 = 256;
constexpr int kStageElems128 = kBN128 * kD128;  // 8192 bf16 = 16 KB

__global__ __launch_bounds__(kThreads128) void flash_attn_bf16_d128_v2_kernel(
    const std::uint16_t* __restrict__ Q,
    const std::uint16_t* __restrict__ K,
    const std::uint16_t* __restrict__ V,
    std::uint64_t v_stride,
    std::uint32_t rows,
    std::uint32_t keys,
    std::uint16_t* __restrict__ O) {
    // 2 stages of K [64][128] + V [64][128] = 64 KB total.
    // Stage 0's (sK[0], sV[0]) doubles as temporary staging for Q [128][128] (32 KB).
    __shared__ __align__(16) std::uint16_t sK[2][kStageElems128];
    __shared__ __align__(16) std::uint16_t sV[2][kStageElems128];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gid = lane >> 2;  // 0..7
    const int tig = lane & 3;   // 0..3

    const std::uint32_t q_base = blockIdx.x * kBM128;
    const std::uint32_t h = blockIdx.y;
    const std::uint32_t inner = kHeads128 * kD128;
    const std::uint32_t h_off = h * kD128;
    const float scale = (1.0F / 11.313708498984761F) * kLog2e;  // 1/sqrt(128) * log2(e)

    // 1. Load Q [128][128] into (sK[0], sV[0]) via cp.async (2048 uint4 / 256 = 8 uint4/thread)
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * kThreads128;  // 0..1023
        const int r = idx >> 4;                  // 0..63
        const int c16 = idx & 15;                // 0..15
        const int sc16 = swz(r, c16);
        const std::uint32_t gr0 = q_base + r;
        const std::uint32_t gr1 = q_base + 64 + r;
        const bool ok0 = gr0 < rows;
        const bool ok1 = gr1 < rows;
        cp_async16_zfill(smem_addr(&sK[0][r * kD128 + sc16 * 8]),
                         ok0 ? (Q + static_cast<std::uint64_t>(gr0) * inner + h_off + c16 * 8) : Q, ok0);
        cp_async16_zfill(smem_addr(&sV[0][r * kD128 + sc16 * 8]),
                         ok1 ? (Q + static_cast<std::uint64_t>(gr1) * inner + h_off + c16 * 8) : Q, ok1);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    // Load Q slice [16][128] for this warp permanently into registers q_reg[8][4]
    unsigned q_reg[8][4];
    {
        const bool hi = warp >= 4;
        const std::uint16_t* q_src = hi ? sV[0] : sK[0];
        const int qr = (warp & 3) * 16 + (lane & 15);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int c16 = swz(qr, ks * 2 + (lane >> 4));
            ldsm_x4(q_reg[ks], &q_src[qr * kD128 + c16 * 8]);
        }
    }
    __syncthreads();

    // Accumulator O [16][128] = 16 n8 tiles x 4 floats
    float o_acc[16][4];
#pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
        o_acc[ni][0] = 0.0F; o_acc[ni][1] = 0.0F;
        o_acc[ni][2] = 0.0F; o_acc[ni][3] = 0.0F;
    }
    float m0 = -1e30F, m1 = -1e30F;
    float l0 = 0.0F, l1 = 0.0F;

    const std::uint32_t k_tiles = (keys + kBN128 - 1U) / kBN128;

    auto issue_kv = [&](std::uint32_t kt, int buf) {
        const std::uint32_t k_base = kt * kBN128;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * kThreads128;
            const int r = idx >> 4;
            const int c16 = idx & 15;
            const int sc16 = swz(r, c16);
            const std::uint32_t gk = k_base + r;
            const bool ok = gk < keys;
            cp_async16_zfill(smem_addr(&sK[buf][r * kD128 + sc16 * 8]),
                             ok ? (K + static_cast<std::uint64_t>(gk) * inner + h_off + c16 * 8) : K, ok);
            cp_async16_zfill(smem_addr(&sV[buf][r * kD128 + sc16 * 8]),
                             ok ? (V + static_cast<std::uint64_t>(gk) * v_stride + h_off + c16 * 8) : V, ok);
        }
        cp_async_commit();
    };

    // Prefetch first K/V tile into stage 0
    if (k_tiles > 0) issue_kv(0U, 0);

    for (std::uint32_t kt = 0; kt < k_tiles; ++kt) {
        const int cur = static_cast<int>(kt & 1U);
        const std::uint32_t k_base = kt * kBN128;
        const bool has_next = (kt + 1U) < k_tiles;
        if (has_next) {
            issue_kv(kt + 1U, cur ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        // S = Q * K^T : 16 x 64 per warp (8 n8 tiles = 4 pairs)
        float s_acc[8][4];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            s_acc[ni][0] = 0.0F; s_acc[ni][1] = 0.0F;
            s_acc[ni][2] = 0.0F; s_acc[ni][3] = 0.0F;
        }
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const unsigned* qa = q_reg[ks];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kr = j * 16 + (lane & 15);
                const int c16 = swz(kr, ks * 2 + (lane >> 4));
                unsigned kb[4];
                ldsm_x4(kb, &sK[cur][kr * kD128 + c16 * 8]);
                mma_bf16(s_acc[2 * j + 0], qa[0], qa[1], qa[2], qa[3], kb[0], kb[2]);
                mma_bf16(s_acc[2 * j + 1], qa[0], qa[1], qa[2], qa[3], kb[1], kb[3]);
            }
        }

        // Scale, mask tail tile, find row max
        float rm0 = -1e30F, rm1 = -1e30F;
        const bool full_tile = (k_base + kBN128) <= keys;
        if (full_tile) {
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                s_acc[ni][0] *= scale;
                s_acc[ni][1] *= scale;
                s_acc[ni][2] *= scale;
                s_acc[ni][3] *= scale;
                rm0 = fmaxf(rm0, fmaxf(s_acc[ni][0], s_acc[ni][1]));
                rm1 = fmaxf(rm1, fmaxf(s_acc[ni][2], s_acc[ni][3]));
            }
        } else {
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const std::uint32_t k0 = k_base + ni * 8 + tig * 2;
                const std::uint32_t k1 = k0 + 1U;
                const float s00 = k0 < keys ? s_acc[ni][0] * scale : -1e30F;
                const float s01 = k1 < keys ? s_acc[ni][1] * scale : -1e30F;
                const float s10 = k0 < keys ? s_acc[ni][2] * scale : -1e30F;
                const float s11 = k1 < keys ? s_acc[ni][3] * scale : -1e30F;
                s_acc[ni][0] = s00; s_acc[ni][1] = s01;
                s_acc[ni][2] = s10; s_acc[ni][3] = s11;
                rm0 = fmaxf(rm0, fmaxf(s00, s01));
                rm1 = fmaxf(rm1, fmaxf(s10, s11));
            }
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
        unsigned p_bf16x2[8][2];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const float p00 = exp2f(s_acc[ni][0] - nm0);
            const float p01 = exp2f(s_acc[ni][1] - nm0);
            const float p10 = exp2f(s_acc[ni][2] - nm1);
            const float p11 = exp2f(s_acc[ni][3] - nm1);
            rl0 += p00 + p01;
            rl1 += p10 + p11;
            p_bf16x2[ni][0] = f32x2_to_bf16x2_rn(p00, p01);
            p_bf16x2[ni][1] = f32x2_to_bf16x2_rn(p10, p11);
        }
        rl0 += __shfl_xor_sync(0xffffffffU, rl0, 1);
        rl0 += __shfl_xor_sync(0xffffffffU, rl0, 2);
        rl1 += __shfl_xor_sync(0xffffffffU, rl1, 1);
        rl1 += __shfl_xor_sync(0xffffffffU, rl1, 2);

        l0 = l0 * alpha0 + rl0;
        l1 = l1 * alpha1 + rl1;
        m0 = nm0;
        m1 = nm1;

        // Skip 64 multiplies when max did not increase in any lane of the warp
        if (__any_sync(0xffffffffU, alpha0 != 1.0F || alpha1 != 1.0F)) {
#pragma unroll
            for (int ni = 0; ni < 16; ++ni) {
                o_acc[ni][0] *= alpha0; o_acc[ni][1] *= alpha0;
                o_acc[ni][2] *= alpha1; o_acc[ni][3] *= alpha1;
            }
        }

        // O += P * V (4 x k16 steps across 64 keys, 8 x d16 pairs = 16 n8 tiles)
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const unsigned a0 = p_bf16x2[2 * ks + 0][0];
            const unsigned a1 = p_bf16x2[2 * ks + 0][1];
            const unsigned a2 = p_bf16x2[2 * ks + 1][0];
            const unsigned a3 = p_bf16x2[2 * ks + 1][1];
            const int vr = ks * 16 + (lane & 15);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int c16 = swz(vr, j * 2 + (lane >> 4));
                unsigned vb[4];
                ldsm_x4_trans(vb, &sV[cur][vr * kD128 + c16 * 8]);
                mma_bf16(o_acc[2 * j + 0], a0, a1, a2, a3, vb[0], vb[1]);
                mma_bf16(o_acc[2 * j + 1], a0, a1, a2, a3, vb[2], vb[3]);
            }
        }
        __syncthreads();
    }

    // Write normalized output O[row][h*128 + d] using packed 32-bit bf16x2 stores
    const float inv_l0 = l0 > 0.0F ? (1.0F / l0) : 0.0F;
    const float inv_l1 = l1 > 0.0F ? (1.0F / l1) : 0.0F;
    const std::uint32_t r0 = q_base + warp * 16 + gid;
    const std::uint32_t r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
        const std::uint32_t d0 = h_off + ni * 8 + tig * 2;
        if (r0 < rows) {
            *reinterpret_cast<unsigned*>(&O[static_cast<std::uint64_t>(r0) * inner + d0]) =
                f32x2_to_bf16x2_rn(o_acc[ni][0] * inv_l0, o_acc[ni][1] * inv_l0);
        }
        if (r1 < rows) {
            *reinterpret_cast<unsigned*>(&O[static_cast<std::uint64_t>(r1) * inner + d0]) =
                f32x2_to_bf16x2_rn(o_acc[ni][2] * inv_l1, o_acc[ni][3] * inv_l1);
        }
    }
}

// =================================================================================================
// 2. FP16 D64 Batched Flash Attention v2 (Image VAE, 16 heads)
//    Head-interleaved QKV: [batch][rows][heads][3][64], per-head stride = 192.
//    Output: [batch][rows][heads * 64].
// =================================================================================================

constexpr int kBM64 = 64, kBN64 = 64, kD64 = 64;
constexpr int kThreads64 = 128;
constexpr int kStageElems64 = kBN64 * kD64;  // 4096 f16 = 8 KB

__global__ __launch_bounds__(kThreads64) void flash_attn_f16_d64_batched_kernel(
    const std::uint16_t* __restrict__ QKV,
    std::uint32_t rows,
    std::uint32_t heads,
    std::uint16_t* __restrict__ O) {
    // 2 stages of K [64][64] + V [64][64] = 32 KB total.
    __shared__ __align__(16) std::uint16_t sK[2][kStageElems64];
    __shared__ __align__(16) std::uint16_t sV[2][kStageElems64];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    const std::uint32_t q_base = blockIdx.x * kBM64;
    const std::uint32_t h = blockIdx.y;
    const std::uint32_t b = blockIdx.z;
    const std::uint32_t width = heads * kD64;
    const std::uint32_t qkv_stride = 3U * width;
    const std::uint32_t h_off_qkv = h * (3U * kD64);  // head-interleaved [heads][3][64]
    const std::uint32_t h_off_o = h * kD64;
    const float scale = 0.125F * kLog2e;  // 1/sqrt(64) * log2(e)

    const std::uint16_t* qkv_b = QKV + static_cast<std::uint64_t>(b) * rows * qkv_stride;
    std::uint16_t* o_b = O + static_cast<std::uint64_t>(b) * rows * width;

    // 1. Load Q [64][64] into sK[0] via cp.async (512 uint4 / 128 = 4 uint4/thread)
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * kThreads64;
        const int r = idx >> 3;        // 0..63
        const int c16 = idx & 7;       // 0..7
        const int sc16 = swz(r, c16);
        const std::uint32_t gr = q_base + r;
        const bool ok = gr < rows;
        cp_async16_zfill(smem_addr(&sK[0][r * kD64 + sc16 * 8]),
                         ok ? (qkv_b + static_cast<std::uint64_t>(gr) * qkv_stride + h_off_qkv + c16 * 8) : qkv_b, ok);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    // Load Q [16][64] into registers q_reg[4][4]
    unsigned q_reg[4][4];
    {
        const int qr = warp * 16 + (lane & 15);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int c16 = swz(qr, ks * 2 + (lane >> 4));
            ldsm_x4(q_reg[ks], &sK[0][qr * kD64 + c16 * 8]);
        }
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
    const std::uint32_t k_tiles = (rows + kBN64 - 1U) / kBN64;

    auto issue_kv = [&](std::uint32_t kt, int buf) {
        const std::uint32_t k_base = kt * kBN64;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * kThreads64;
            const int r = idx >> 3;
            const int c16 = idx & 7;
            const int sc16 = swz(r, c16);
            const std::uint32_t gk = k_base + r;
            const bool ok = gk < rows;
            const std::uint64_t row_off = static_cast<std::uint64_t>(gk) * qkv_stride + h_off_qkv + c16 * 8;
            cp_async16_zfill(smem_addr(&sK[buf][r * kD64 + sc16 * 8]), ok ? (qkv_b + row_off + kD64) : qkv_b, ok);
            cp_async16_zfill(smem_addr(&sV[buf][r * kD64 + sc16 * 8]), ok ? (qkv_b + row_off + 2U * kD64) : qkv_b, ok);
        }
        cp_async_commit();
    };

    if (k_tiles > 0) issue_kv(0U, 0);

    for (std::uint32_t kt = 0; kt < k_tiles; ++kt) {
        const int cur = static_cast<int>(kt & 1U);
        const std::uint32_t k_base = kt * kBN64;
        if (kt + 1U < k_tiles) {
            issue_kv(kt + 1U, cur ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        float s_acc[8][4];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            s_acc[ni][0] = 0.0F; s_acc[ni][1] = 0.0F;
            s_acc[ni][2] = 0.0F; s_acc[ni][3] = 0.0F;
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const unsigned* qa = q_reg[ks];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kr = j * 16 + (lane & 15);
                const int c16 = swz(kr, ks * 2 + (lane >> 4));
                unsigned kb[4];
                ldsm_x4(kb, &sK[cur][kr * kD64 + c16 * 8]);
                mma_f16(s_acc[2 * j + 0], qa[0], qa[1], qa[2], qa[3], kb[0], kb[2]);
                mma_f16(s_acc[2 * j + 1], qa[0], qa[1], qa[2], qa[3], kb[1], kb[3]);
            }
        }

        float rm0 = -1e30F, rm1 = -1e30F;
        const bool full_tile = (k_base + kBN64) <= rows;
        if (full_tile) {
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                s_acc[ni][0] *= scale; s_acc[ni][1] *= scale;
                s_acc[ni][2] *= scale; s_acc[ni][3] *= scale;
                rm0 = fmaxf(rm0, fmaxf(s_acc[ni][0], s_acc[ni][1]));
                rm1 = fmaxf(rm1, fmaxf(s_acc[ni][2], s_acc[ni][3]));
            }
        } else {
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const std::uint32_t k0 = k_base + ni * 8 + tig * 2;
                const std::uint32_t k1 = k0 + 1U;
                const float s00 = k0 < rows ? s_acc[ni][0] * scale : -1e30F;
                const float s01 = k1 < rows ? s_acc[ni][1] * scale : -1e30F;
                const float s10 = k0 < rows ? s_acc[ni][2] * scale : -1e30F;
                const float s11 = k1 < rows ? s_acc[ni][3] * scale : -1e30F;
                s_acc[ni][0] = s00; s_acc[ni][1] = s01;
                s_acc[ni][2] = s10; s_acc[ni][3] = s11;
                rm0 = fmaxf(rm0, fmaxf(s00, s01));
                rm1 = fmaxf(rm1, fmaxf(s10, s11));
            }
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
        unsigned p_f16x2[8][2];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const float p00 = exp2f(s_acc[ni][0] - nm0);
            const float p01 = exp2f(s_acc[ni][1] - nm0);
            const float p10 = exp2f(s_acc[ni][2] - nm1);
            const float p11 = exp2f(s_acc[ni][3] - nm1);
            rl0 += p00 + p01;
            rl1 += p10 + p11;
            p_f16x2[ni][0] = f32x2_to_f16x2_rn(p00, p01);
            p_f16x2[ni][1] = f32x2_to_f16x2_rn(p10, p11);
        }
        rl0 += __shfl_xor_sync(0xffffffffU, rl0, 1);
        rl0 += __shfl_xor_sync(0xffffffffU, rl0, 2);
        rl1 += __shfl_xor_sync(0xffffffffU, rl1, 1);
        rl1 += __shfl_xor_sync(0xffffffffU, rl1, 2);

        l0 = l0 * alpha0 + rl0;
        l1 = l1 * alpha1 + rl1;
        m0 = nm0;
        m1 = nm1;

        if (__any_sync(0xffffffffU, alpha0 != 1.0F || alpha1 != 1.0F)) {
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                o_acc[ni][0] *= alpha0; o_acc[ni][1] *= alpha0;
                o_acc[ni][2] *= alpha1; o_acc[ni][3] *= alpha1;
            }
        }

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const unsigned a0 = p_f16x2[2 * ks + 0][0];
            const unsigned a1 = p_f16x2[2 * ks + 0][1];
            const unsigned a2 = p_f16x2[2 * ks + 1][0];
            const unsigned a3 = p_f16x2[2 * ks + 1][1];
            const int vr = ks * 16 + (lane & 15);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c16 = swz(vr, j * 2 + (lane >> 4));
                unsigned vb[4];
                ldsm_x4_trans(vb, &sV[cur][vr * kD64 + c16 * 8]);
                mma_f16(o_acc[2 * j + 0], a0, a1, a2, a3, vb[0], vb[1]);
                mma_f16(o_acc[2 * j + 1], a0, a1, a2, a3, vb[2], vb[3]);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = l0 > 0.0F ? (1.0F / l0) : 0.0F;
    const float inv_l1 = l1 > 0.0F ? (1.0F / l1) : 0.0F;
    const std::uint32_t r0 = q_base + warp * 16 + gid;
    const std::uint32_t r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const std::uint32_t d0 = h_off_o + ni * 8 + tig * 2;
        if (r0 < rows) {
            *reinterpret_cast<unsigned*>(&o_b[static_cast<std::uint64_t>(r0) * width + d0]) =
                f32x2_to_f16x2_rn(o_acc[ni][0] * inv_l0, o_acc[ni][1] * inv_l0);
        }
        if (r1 < rows) {
            *reinterpret_cast<unsigned*>(&o_b[static_cast<std::uint64_t>(r1) * width + d0]) =
                f32x2_to_f16x2_rn(o_acc[ni][2] * inv_l1, o_acc[ni][3] * inv_l1);
        }
    }
}

}  // namespace

void launch_flash_attn_bf16_d128(const std::uint16_t* d_q, const std::uint16_t* d_k,
                                 const std::uint16_t* d_v, std::uint64_t v_stride,
                                 std::uint32_t rows, std::uint32_t keys,
                                 std::uint16_t* d_out, void* stream) {
    if (rows == 0 || keys == 0) return;
    dim3 grid(div_up(rows, kBM128), kHeads128);
    flash_attn_bf16_d128_v2_kernel<<<grid, kThreads128, 0, static_cast<cudaStream_t>(stream)>>>(
        d_q, d_k, d_v, v_stride, rows, keys, d_out);
    check_launch("flash_attn_bf16_d128_v2");
}

void launch_flash_attn_f16_d64(const std::uint16_t* d_qkv, std::uint32_t rows,
                               std::uint32_t heads, std::uint16_t* d_out,
                               void* stream) {
    launch_flash_attn_f16_d64_batched(d_qkv, 1U, rows, heads, d_out, stream);
}

void launch_flash_attn_f16_d64_batched(const std::uint16_t* d_qkv, std::uint32_t batch,
                                       std::uint32_t rows, std::uint32_t heads,
                                       std::uint16_t* d_out, void* stream) {
    if (batch == 0 || rows == 0 || heads == 0) return;
    dim3 grid(div_up(rows, kBM64), heads, batch);
    flash_attn_f16_d64_batched_kernel<<<grid, kThreads64, 0, static_cast<cudaStream_t>(stream)>>>(
        d_qkv, rows, heads, d_out);
    check_launch("flash_attn_f16_d64_batched");
}

}  // namespace strix::h3::cuda
