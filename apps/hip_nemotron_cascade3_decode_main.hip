// strix-hip-nemotron-cascade3:
// End-to-end NVIDIA Nemotron-Labs-Cascade-3-30B-A3B HIP (gfx1151 Wave32) CLI, parity verifier, and benchmark.
// Supports 1x Strix Halo (128 GiB UMA) and 2x Strix Halo TP2 (--tp-world 2 --tp-rank 0|1 --tp-link <SPEC>)
// with direct BF16 safetensors loading and optional in-memory FP16 / Q8_0 / INT4 quantization at load time.
//
// Usage:
//   strix-hip-nemotron-cascade3 --parity-test [--device 0]
//   strix-hip-nemotron-cascade3 --model-dir <DIR> [--weight-format bf16|fp16|q8_0|int4]
//                               [--tp-world 1|2 --tp-rank 0|1 --tp-link <SPEC>] [--moe-tp tp_split|ep_experts]
//                               [--prompt-ids 1,2,3 | --text "Hello"] [--max-new-tokens 64]
//                               [--max-positions 16384] [--max-prefill-chunk 2048] [--no-graph] [--bench]

#include "strix/env_flags.hpp"
#include "strix/nemotron_cascade3/hip_engine.hpp"
#include "strix/nemotron_cascade3/reference_cpu.hpp"
#include "strix/pair/layer_pipeline.hpp"
#include "strix/pair/link_mux.hpp"
#include "strix/pair/window_ring.hpp"
#include "strix/serve/json.hpp"

#include <hip/hip_runtime.h>

#if !defined(STRIX_C3_MOCK_HIP)
#include "strix/dist/communicator_hip.hpp"
#include "strix/dist/open_transport.hpp"
#include "xport/exchange_format_hip.hpp"
#include "xport/int8_g256_wire_hip.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace c3 = strix::nemotron_cascade3;
namespace ref = strix::nemotron_cascade3::ref;

namespace {

[[maybe_unused]] __global__ __launch_bounds__(256) void tp_sum_add_f32_kernel(
    float* __restrict__ dst_h, const float* __restrict__ rank0_p, const float* __restrict__ rank1_p,
    std::size_t count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    if ((count & 3U) == 0U) {
        const std::size_t n4 = count >> 2U;
        float4* dv = reinterpret_cast<float4*>(dst_h);
        const float4* l0 = reinterpret_cast<const float4*>(rank0_p);
        const float4* l1 = reinterpret_cast<const float4*>(rank1_p);
        for (std::size_t i = idx; i < n4; i += stride) {
            float4 h = dv[i];
            const float4 a = l0[i];
            const float4 b = l1[i];
            h.x += a.x + b.x;
            h.y += a.y + b.y;
            h.z += a.z + b.z;
            h.w += a.w + b.w;
            dv[i] = h;
        }
        return;
    }
    for (std::size_t i = idx; i < count; i += stride) {
        dst_h[i] += rank0_p[i] + rank1_p[i];
    }
}

[[maybe_unused]] __global__ __launch_bounds__(256) void tp_pack_bf16_kernel(
    const float* __restrict__ src, std::uint16_t* __restrict__ dst, std::size_t count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < count; i += stride) {
        dst[i] = strix::weight::scalar_float::bf16_encode(src[i]);
    }
}

[[maybe_unused]] __global__ __launch_bounds__(256) void tp_sum_add_bf16_kernel(
    float* __restrict__ dst_h, const std::uint16_t* __restrict__ rank0_bf16,
    const std::uint16_t* __restrict__ rank1_bf16, std::size_t count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < count; i += stride) {
        const float a = strix::weight::scalar_float::u2f(static_cast<std::uint32_t>(rank0_bf16[i]) << 16U);
        const float b = strix::weight::scalar_float::u2f(static_cast<std::uint32_t>(rank1_bf16[i]) << 16U);
        dst_h[i] += a + b;
    }
}

#if !defined(STRIX_C3_MOCK_HIP)
// Fused INT8_G256 unpack + deterministic peer_order sum + residual add directly into dst_h.
[[maybe_unused]] __global__ __launch_bounds__(64) void tp_sum_add_int8_g256_kernel(
    float* __restrict__ dst_h, const std::uint32_t* __restrict__ rank0_wire,
    const std::uint32_t* __restrict__ rank1_wire, std::size_t count, std::size_t groups) {
    const std::size_t g = static_cast<std::size_t>(blockIdx.x);
    if (g >= groups) return;
    const unsigned t = threadIdx.x;
    const std::size_t base = g * 256U + static_cast<std::size_t>(t) * 4U;
    if (base >= count) return;

    const auto* s0 = reinterpret_cast<const __half*>(rank0_wire + groups * 64U);
    const auto* s1 = reinterpret_cast<const __half*>(rank1_wire + groups * 64U);
    const float f0 = __half2float(s0[g]);
    const float f1 = __half2float(s1[g]);
    const std::uint32_t w0 = rank0_wire[g * 64U + t];
    const std::uint32_t w1 = rank1_wire[g * 64U + t];

    auto dec = [&](unsigned shift) -> float {
        const float v0 = static_cast<float>(static_cast<signed char>((w0 >> shift) & 0xFFU));
        const float v1 = static_cast<float>(static_cast<signed char>((w1 >> shift) & 0xFFU));
        return strix::xport::rank_order_sum(f0 * v0, f1 * v1);
    };
    if (base + 4U <= count) {
        float4 h = *reinterpret_cast<const float4*>(dst_h + base);
        h.x += dec(0U);
        h.y += dec(8U);
        h.z += dec(16U);
        h.w += dec(24U);
        *reinterpret_cast<float4*>(dst_h + base) = h;
    } else {
        if (base + 0U < count) dst_h[base + 0U] += dec(0U);
        if (base + 1U < count) dst_h[base + 1U] += dec(8U);
        if (base + 2U < count) dst_h[base + 2U] += dec(16U);
        if (base + 3U < count) dst_h[base + 3U] += dec(24U);
    }
}

// Opt-in I4B64 (36B / 64 elems, exact for H=2688) vectorized pack + fused peer_order sum+add kernels.
[[maybe_unused]] __global__ __launch_bounds__(256) void tp_pack_i4b64_kernel(
    const float* __restrict__ src, void* __restrict__ dst, std::size_t elems,
    unsigned* __restrict__ invalid_count) {
    using namespace strix::dist::block_partials;
    const auto thread = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto stride = static_cast<std::size_t>(gridDim.x) * blockDim.x / kPackets;
    const unsigned packet = threadIdx.x % kPackets;
    const auto count = blocks(elems);
    const bool aligned_src = (reinterpret_cast<std::uintptr_t>(src) & 15U) == 0U;
    bool invalid_lane = false;
    for (std::size_t b = thread / kPackets; b < count; b += stride) {
        std::uint32_t words[kPacketValues], scale = 0U;
        const auto first = b * kValues + packet * kPacketValues;
        if (aligned_src && first + kPacketValues <= elems) {
            const float4 v = *reinterpret_cast<const float4*>(src + first);
            words[0] = float_word(v.x);
            words[1] = float_word(v.y);
            words[2] = float_word(v.z);
            words[3] = float_word(v.w);
        } else {
            #pragma unroll
            for (unsigned i = 0U; i < kPacketValues; ++i) {
                words[i] = first + i < elems ? float_word(src[first + i]) : 0U;
            }
        }
        #pragma unroll
        for (unsigned i = 0U; i < kPacketValues; ++i) {
            const auto mag = magnitude(words[i]);
            if (mag >= kInfinity) invalid_lane = true;
            else if (mag > scale) scale = mag;
        }
        #pragma unroll
        for (int step = static_cast<int>(kPackets) / 2; step != 0; step >>= 1) {
            const auto peer = __shfl_xor(scale, step, static_cast<int>(kPackets));
            if (peer > scale) scale = peer;
        }
        auto* block = static_cast<std::byte*>(dst) + b * kBlockBytes<4>;
        if (packet == 0U) write_word<kScaleBytes>(block, scale);
        pack_packet<4>(block + kScaleBytes + packet * kPacketBytes<4>, words, scale);
    }
    if (invalid_lane && invalid_count != nullptr) {
        __hip_atomic_fetch_add(invalid_count, 1U, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

[[maybe_unused]] __global__ __launch_bounds__(256) void tp_sum_add_i4b64_kernel(
    float* __restrict__ dst_h, const void* __restrict__ rank0_wire,
    const void* __restrict__ rank1_wire, std::size_t count) {
    const std::size_t packets = (count + 3U) / 4U;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; p < packets; p += stride) {
        float sum[4];
        strix::xport::hip::load_peer_sum<strix::xport::ExchangeFormat::i4b64>(rank0_wire, rank1_wire, p, sum);
        const std::size_t base = p * 4U;
        if (base + 4U <= count) {
            float4 h = *reinterpret_cast<const float4*>(dst_h + base);
            h.x = strix::xport::rank_order_sum(h.x, sum[0]);
            h.y = strix::xport::rank_order_sum(h.y, sum[1]);
            h.z = strix::xport::rank_order_sum(h.z, sum[2]);
            h.w = strix::xport::rank_order_sum(h.w, sum[3]);
            *reinterpret_cast<float4*>(dst_h + base) = h;
        } else {
            for (unsigned i = 0U; i < 4U && base + i < count; ++i) {
                dst_h[base + i] = strix::xport::rank_order_sum(dst_h[base + i], sum[i]);
            }
        }
    }
}

// Multi-row fused tp_sum_add + residual + next RMSNorm (`grid.x = rows`, 1 CTA of 256 threads per row).
// Works for both C=1 decode and full prefill chunks (eliminating 51 RMSNorm launches and ~2.25 GB d_h
// round-trips per 2K TP2 prefill chunk!). Supports fp32 / bf16 / int8_g256 / i4b64 with deterministic
// peer_order (rank0 + rank1) and skips redundant FP32 writes when !emit_f32.
template <int WireKind>
__global__ __launch_bounds__(256) void tp_sum_add_rmsnorm_kernel(
    float* __restrict__ dst_h, const void* __restrict__ rank0_wire, const void* __restrict__ rank1_wire,
    const std::uint16_t* __restrict__ gain_bf16, float eps, std::uint32_t hidden,
    float* __restrict__ out_f32, std::uint16_t* __restrict__ out_16,
    bool emit_f32, bool emit_16, bool out_is_f16) {
    const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
    const std::size_t row = static_cast<std::size_t>(blockIdx.x);
    const std::size_t row_off = row * static_cast<std::size_t>(hidden);
    const std::size_t total_count = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(hidden);
    const std::size_t g256_groups = (total_count + 255U) / 256U;
    float* row_dst_h = dst_h + row_off;
    float* row_out_f32 = (out_f32 != nullptr) ? (out_f32 + row_off) : nullptr;
    std::uint16_t* row_out_16 = (out_16 != nullptr) ? (out_16 + row_off) : nullptr;

    __shared__ float s_waves[8];
    __shared__ float s_inv_rms;

    // Vectorized packet fast path: 1 load_peer_sum per 4 elements + register-cached h_new (no Pass 2 dst_h read).
    // Covers hidden <= 4096 (Cascade-3 hidden=2688 -> 672 packets -> at most 3 float4 packets / 12 regs per thread).
    if ((hidden & 3U) == 0U && hidden <= 4096U) {
        constexpr std::uint32_t kMaxPktsPerThread = 4U;
        const std::uint32_t num_pkts = hidden >> 2U;
        const std::size_t row_pkt_off = row_off >> 2U;
        float4 h_reg[kMaxPktsPerThread];
        float sum_sq = 0.0f;

        #pragma unroll
        for (std::uint32_t k = 0U; k < kMaxPktsPerThread; ++k) {
            const std::uint32_t p = tid + k * 256U;
            if (p < num_pkts) {
                const std::size_t gp = row_pkt_off + static_cast<std::size_t>(p);
                float sum[4];
                if constexpr (WireKind == 0) {  // fp32
                    const float4 a = static_cast<const float4*>(rank0_wire)[gp];
                    const float4 b = static_cast<const float4*>(rank1_wire)[gp];
                    sum[0] = strix::xport::rank_order_sum(a.x, b.x);
                    sum[1] = strix::xport::rank_order_sum(a.y, b.y);
                    sum[2] = strix::xport::rank_order_sum(a.z, b.z);
                    sum[3] = strix::xport::rank_order_sum(a.w, b.w);
                } else if constexpr (WireKind == 1) {  // bf16
                    const uint2 q0 = static_cast<const uint2*>(rank0_wire)[gp];
                    const uint2 q1 = static_cast<const uint2*>(rank1_wire)[gp];
                    const float a0 = strix::weight::scalar_float::u2f((q0.x & 0xFFFFU) << 16U);
                    const float b0 = strix::weight::scalar_float::u2f((q1.x & 0xFFFFU) << 16U);
                    const float a1 = strix::weight::scalar_float::u2f(q0.x & 0xFFFF0000U);
                    const float b1 = strix::weight::scalar_float::u2f(q1.x & 0xFFFF0000U);
                    const float a2 = strix::weight::scalar_float::u2f((q0.y & 0xFFFFU) << 16U);
                    const float b2 = strix::weight::scalar_float::u2f((q1.y & 0xFFFFU) << 16U);
                    const float a3 = strix::weight::scalar_float::u2f(q0.y & 0xFFFF0000U);
                    const float b3 = strix::weight::scalar_float::u2f(q1.y & 0xFFFF0000U);
                    sum[0] = strix::xport::rank_order_sum(a0, b0);
                    sum[1] = strix::xport::rank_order_sum(a1, b1);
                    sum[2] = strix::xport::rank_order_sum(a2, b2);
                    sum[3] = strix::xport::rank_order_sum(a3, b3);
                } else if constexpr (WireKind == 2) {  // int8_g256
                    const auto* w0 = static_cast<const std::uint32_t*>(rank0_wire);
                    const auto* w1 = static_cast<const std::uint32_t*>(rank1_wire);
                    const auto* s0 = reinterpret_cast<const __half*>(w0 + g256_groups * 64U);
                    const auto* s1 = reinterpret_cast<const __half*>(w1 + g256_groups * 64U);
                    const std::size_t global_i = gp << 2U;
                    const std::size_t g = global_i >> 8U;
                    const std::size_t in_g = global_i & 255U;
                    const std::uint32_t word0 = w0[g * 64U + (in_g >> 2U)];
                    const std::uint32_t word1 = w1[g * 64U + (in_g >> 2U)];
                    const float sc0 = __half2float(s0[g]);
                    const float sc1 = __half2float(s1[g]);
                    #pragma unroll
                    for (unsigned j = 0U; j < 4U; ++j) {
                        const unsigned shift = j * 8U;
                        const float v0 = sc0 * static_cast<float>(static_cast<signed char>((word0 >> shift) & 0xFFU));
                        const float v1 = sc1 * static_cast<float>(static_cast<signed char>((word1 >> shift) & 0xFFU));
                        sum[j] = strix::xport::rank_order_sum(v0, v1);
                    }
                } else {  // i4b64 (36B / 64 elems) - ONCE per 4 elements!
                    strix::xport::hip::load_peer_sum<strix::xport::ExchangeFormat::i4b64>(rank0_wire, rank1_wire, gp, sum);
                }

                float4 h = reinterpret_cast<const float4*>(row_dst_h)[p];
                h.x = strix::xport::rank_order_sum(h.x, sum[0]);
                h.y = strix::xport::rank_order_sum(h.y, sum[1]);
                h.z = strix::xport::rank_order_sum(h.z, sum[2]);
                h.w = strix::xport::rank_order_sum(h.w, sum[3]);
                reinterpret_cast<float4*>(row_dst_h)[p] = h;
                h_reg[k] = h;
                sum_sq = fmaf(h.x, h.x, sum_sq);
                sum_sq = fmaf(h.y, h.y, sum_sq);
                sum_sq = fmaf(h.z, h.z, sum_sq);
                sum_sq = fmaf(h.w, h.w, sum_sq);
            }
        }

        // Wave32 reduction + CTA reduction
        sum_sq += __shfl_xor(sum_sq, 16, 32);
        sum_sq += __shfl_xor(sum_sq, 8, 32);
        sum_sq += __shfl_xor(sum_sq, 4, 32);
        sum_sq += __shfl_xor(sum_sq, 2, 32);
        sum_sq += __shfl_xor(sum_sq, 1, 32);

        const std::uint32_t wave = tid >> 5U;
        const std::uint32_t lane = tid & 31U;
        if (lane == 0U) s_waves[wave] = sum_sq;
        __syncthreads();
        if (tid == 0U) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_waves[w];
            s_inv_rms = 1.0f / sqrtf(tot / static_cast<float>(hidden) + eps);
        }
        __syncthreads();

        const float inv_rms = s_inv_rms;
        auto pack16 = [out_is_f16](float o) -> std::uint16_t {
            if (out_is_f16) {
                const float clamped = (o != o) ? o : fminf(65504.0f, fmaxf(-65504.0f, o));
                return __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(clamped));
            }
            return strix::weight::scalar_float::bf16_encode(o);
        };

        #pragma unroll
        for (std::uint32_t k = 0U; k < kMaxPktsPerThread; ++k) {
            const std::uint32_t p = tid + k * 256U;
            if (p < num_pkts) {
                const uint2 g_raw = reinterpret_cast<const uint2*>(gain_bf16)[p];
                const float g0 = strix::weight::scalar_float::u2f((g_raw.x & 0xFFFFU) << 16U);
                const float g1 = strix::weight::scalar_float::u2f(g_raw.x & 0xFFFF0000U);
                const float g2 = strix::weight::scalar_float::u2f((g_raw.y & 0xFFFFU) << 16U);
                const float g3 = strix::weight::scalar_float::u2f(g_raw.y & 0xFFFF0000U);
                const float4 h = h_reg[k];
                const float o0 = h.x * inv_rms * g0;
                const float o1 = h.y * inv_rms * g1;
                const float o2 = h.z * inv_rms * g2;
                const float o3 = h.w * inv_rms * g3;
                if (emit_f32 && row_out_f32 != nullptr) {
                    reinterpret_cast<float4*>(row_out_f32)[p] = make_float4(o0, o1, o2, o3);
                }
                if (emit_16 && row_out_16 != nullptr) {
                    uint2 q;
                    q.x = static_cast<std::uint32_t>(pack16(o0)) | (static_cast<std::uint32_t>(pack16(o1)) << 16U);
                    q.y = static_cast<std::uint32_t>(pack16(o2)) | (static_cast<std::uint32_t>(pack16(o3)) << 16U);
                    reinterpret_cast<uint2*>(row_out_16)[p] = q;
                }
            }
        }
        return;
    }

    auto load_sum_elem = [&](std::uint32_t i) -> float {
        const std::size_t global_i = row_off + static_cast<std::size_t>(i);
        if constexpr (WireKind == 0) {  // fp32
            const auto* r0 = static_cast<const float*>(rank0_wire);
            const auto* r1 = static_cast<const float*>(rank1_wire);
            return strix::xport::rank_order_sum(r0[global_i], r1[global_i]);
        } else if constexpr (WireKind == 1) {  // bf16
            const auto* r0 = static_cast<const std::uint16_t*>(rank0_wire);
            const auto* r1 = static_cast<const std::uint16_t*>(rank1_wire);
            const float a = strix::weight::scalar_float::u2f(static_cast<std::uint32_t>(r0[global_i]) << 16U);
            const float b = strix::weight::scalar_float::u2f(static_cast<std::uint32_t>(r1[global_i]) << 16U);
            return strix::xport::rank_order_sum(a, b);
        } else if constexpr (WireKind == 2) {  // int8_g256 (global trailing scale array across all rows)
            const auto* w0 = static_cast<const std::uint32_t*>(rank0_wire);
            const auto* w1 = static_cast<const std::uint32_t*>(rank1_wire);
            const auto* s0 = reinterpret_cast<const __half*>(w0 + g256_groups * 64U);
            const auto* s1 = reinterpret_cast<const __half*>(w1 + g256_groups * 64U);
            const std::size_t g = global_i >> 8U;
            const std::size_t in_g = global_i & 255U;
            const std::uint32_t word0 = w0[g * 64U + (in_g >> 2U)];
            const std::uint32_t word1 = w1[g * 64U + (in_g >> 2U)];
            const unsigned shift = static_cast<unsigned>((in_g & 3U) * 8U);
            const float v0 = __half2float(s0[g]) * static_cast<float>(static_cast<signed char>((word0 >> shift) & 0xFFU));
            const float v1 = __half2float(s1[g]) * static_cast<float>(static_cast<signed char>((word1 >> shift) & 0xFFU));
            return strix::xport::rank_order_sum(v0, v1);
        } else {  // i4b64 (36B / 64 elems)
            float sum[4];
            const std::size_t p = global_i >> 2U;
            strix::xport::hip::load_peer_sum<strix::xport::ExchangeFormat::i4b64>(rank0_wire, rank1_wire, p, sum);
            return sum[global_i & 3U];
        }
    };

    // Pass 1: row_dst_h[i] += rank0[i] + rank1[i], accumulate sum_sq in registers/LDS.
    float sum_sq = 0.0f;
    for (std::uint32_t i = tid; i < hidden; i += 256U) {
        const float h_new = strix::xport::rank_order_sum(row_dst_h[i], load_sum_elem(i));
        row_dst_h[i] = h_new;
        sum_sq = fmaf(h_new, h_new, sum_sq);
    }

    // Wave32 reduction + CTA reduction
    sum_sq += __shfl_xor(sum_sq, 16, 32);
    sum_sq += __shfl_xor(sum_sq, 8, 32);
    sum_sq += __shfl_xor(sum_sq, 4, 32);
    sum_sq += __shfl_xor(sum_sq, 2, 32);
    sum_sq += __shfl_xor(sum_sq, 1, 32);

    const std::uint32_t wave = tid >> 5U;
    const std::uint32_t lane = tid & 31U;
    if (lane == 0U) s_waves[wave] = sum_sq;
    __syncthreads();
    if (tid == 0U) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_waves[w];
        s_inv_rms = 1.0f / sqrtf(tot / static_cast<float>(hidden) + eps);
    }
    __syncthreads();

    // Pass 2: RMSNorm * BF16 gain -> optional FP32 (skipped for non-MoE!) + optional FP16/BF16
    const float inv_rms = s_inv_rms;
    for (std::uint32_t i = tid; i < hidden; i += 256U) {
        const float gain = strix::weight::scalar_float::u2f(static_cast<std::uint32_t>(gain_bf16[i]) << 16U);
        const float o = row_dst_h[i] * inv_rms * gain;
        if (emit_f32 && row_out_f32 != nullptr) row_out_f32[i] = o;
        if (emit_16 && row_out_16 != nullptr) {
            if (out_is_f16) {
                const float clamped = (o != o) ? o : fminf(65504.0f, fmaxf(-65504.0f, o));
                row_out_16[i] = __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(clamped));
            } else {
                row_out_16[i] = strix::weight::scalar_float::bf16_encode(o);
            }
        }
    }
}
#endif

// Minimal Hugging Face ByteLevel BPE tokenizer reader (loads tokenizer.json for --text and live detokenization).
class SimpleHfByteBpe {
public:
    bool load(const std::filesystem::path& tokenizer_json) {
        std::ifstream in(tokenizer_json, std::ios::binary);
        if (!in) return false;
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const auto root = strix::serve::parse_json(text);
        const auto* model = root.find("model");
        if (!model || !model->is_object()) return false;
        const auto* vocab = model->find("vocab");
        if (!vocab || !vocab->is_object()) return false;

        init_byte_tables();

        std::size_t max_id = 0U;
        for (const auto& [tok, id_val] : vocab->as_object()) {
            const auto id = static_cast<std::size_t>(id_val.as_int());
            if (id > max_id) max_id = id;
        }
        if (const auto* added = root.find("added_tokens"); added && added->is_array()) {
            for (const auto& item : added->as_array()) {
                const auto* id_v = item.find("id");
                if (id_v && id_v->is_number()) {
                    const auto id = static_cast<std::size_t>(id_v->as_int());
                    if (id > max_id) max_id = id;
                }
            }
        }

        id_to_raw_.assign(max_id + 1U, {});
        id_is_special_.assign(max_id + 1U, false);
        token_to_id_.reserve(max_id + 1U);

        for (const auto& [tok, id_val] : vocab->as_object()) {
            const auto id = static_cast<std::uint32_t>(id_val.as_int());
            id_to_raw_[id] = tok;
            token_to_id_[tok] = id;
        }
        if (const auto* added = root.find("added_tokens"); added && added->is_array()) {
            for (const auto& item : added->as_array()) {
                const auto* id_v = item.find("id");
                const auto* content_v = item.find("content");
                if (id_v && content_v && id_v->is_number() && content_v->is_string()) {
                    const auto id = static_cast<std::uint32_t>(id_v->as_int());
                    id_to_raw_[id] = content_v->as_string();
                    id_is_special_[id] = true;
                    special_to_id_[content_v->as_string()] = id;
                }
            }
        }

        if (const auto* merges = model->find("merges"); merges && merges->is_array()) {
            merge_ranks_.reserve(merges->size());
            std::uint32_t rank = 0U;
            for (const auto& m : merges->as_array()) {
                if (m.is_string()) {
                    merge_ranks_[m.as_string()] = rank++;
                } else if (m.is_array() && m.size() == 2U) {
                    merge_ranks_[m.as_array()[0].as_string() + " " + m.as_array()[1].as_string()] = rank++;
                }
            }
        }
        loaded_ = true;
        return true;
    }

    [[nodiscard]] bool loaded() const noexcept { return loaded_; }

    [[nodiscard]] std::string decode_token(std::uint32_t id) const {
        if (!loaded_ || id >= id_to_raw_.size()) return "<" + std::to_string(id) + ">";
        if (id_is_special_[id]) return id_to_raw_[id];
        return decode_byte_level(id_to_raw_[id]);
    }

    [[nodiscard]] std::string decode(const std::vector<std::uint32_t>& ids) const {
        std::string out;
        for (const std::uint32_t id : ids) out += decode_token(id);
        return out;
    }

    [[nodiscard]] std::vector<std::uint32_t> encode(std::string_view text) const {
        std::vector<std::uint32_t> ids;
        if (!loaded_ || text.empty()) return ids;

        std::size_t pos = 0U;
        while (pos < text.size()) {
            std::size_t best_len = 0U;
            std::uint32_t best_id = 0U;
            for (const auto& [sp, id] : special_to_id_) {
                if (!sp.empty() && sp.size() > best_len && pos + sp.size() <= text.size() &&
                    text.compare(pos, sp.size(), sp) == 0) {
                    best_len = sp.size();
                    best_id = id;
                }
            }
            if (best_len > 0U) {
                ids.push_back(best_id);
                pos += best_len;
                continue;
            }

            std::size_t end = pos;
            if (text[end] == '\n' || text[end] == '\r') {
                while (end < text.size() && (text[end] == '\n' || text[end] == '\r')) ++end;
            } else {
                if (text[end] == ' ') ++end;
                while (end < text.size() && text[end] != ' ' && text[end] != '\n' && text[end] != '\r') {
                    bool sp_start = false;
                    for (const auto& [sp, id] : special_to_id_) {
                        (void)id;
                        if (!sp.empty() && pos < end && end + sp.size() <= text.size() &&
                            text.compare(end, sp.size(), sp) == 0) {
                            sp_start = true;
                            break;
                        }
                    }
                    if (sp_start) break;
                    ++end;
                }
            }
            if (end == pos) end = pos + 1U;
            encode_bpe_piece(text.substr(pos, end - pos), ids);
            pos = end;
        }
        return ids;
    }

private:
    bool loaded_ = false;
    std::array<std::string, 256> byte_to_utf8_{};
    std::unordered_map<std::uint32_t, std::uint8_t> cp_to_byte_;
    std::vector<std::string> id_to_raw_;
    std::vector<bool> id_is_special_;
    std::unordered_map<std::string, std::uint32_t> token_to_id_;
    std::unordered_map<std::string, std::uint32_t> special_to_id_;
    std::unordered_map<std::string, std::uint32_t> merge_ranks_;

    static std::string utf8_encode(std::uint32_t cp) {
        std::string s;
        if (cp < 0x80U) {
            s.push_back(static_cast<char>(cp));
        } else if (cp < 0x800U) {
            s.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
            s.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else {
            s.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
            s.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
            s.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        }
        return s;
    }

    void init_byte_tables() {
        std::array<bool, 256> direct{};
        for (int b = 33; b <= 126; ++b) direct[static_cast<std::size_t>(b)] = true;
        for (int b = 161; b <= 172; ++b) direct[static_cast<std::size_t>(b)] = true;
        for (int b = 174; b <= 255; ++b) direct[static_cast<std::size_t>(b)] = true;

        std::uint32_t next_cp = 256U;
        for (std::uint32_t b = 0U; b < 256U; ++b) {
            const std::uint32_t cp = direct[b] ? b : next_cp++;
            byte_to_utf8_[b] = utf8_encode(cp);
            cp_to_byte_[cp] = static_cast<std::uint8_t>(b);
        }
    }

    [[nodiscard]] std::string decode_byte_level(const std::string& raw) const {
        std::string out;
        out.reserve(raw.size());
        std::size_t i = 0U;
        while (i < raw.size()) {
            const auto c0 = static_cast<std::uint8_t>(raw[i]);
            std::uint32_t cp = 0U;
            if ((c0 & 0x80U) == 0U) {
                cp = c0;
                i += 1U;
            } else if ((c0 & 0xE0U) == 0xC0U && i + 1U < raw.size()) {
                cp = ((c0 & 0x1FU) << 6U) | (static_cast<std::uint8_t>(raw[i + 1U]) & 0x3FU);
                i += 2U;
            } else if ((c0 & 0xF0U) == 0xE0U && i + 2U < raw.size()) {
                cp = ((c0 & 0x0FU) << 12U) |
                     ((static_cast<std::uint8_t>(raw[i + 1U]) & 0x3FU) << 6U) |
                     (static_cast<std::uint8_t>(raw[i + 2U]) & 0x3FU);
                i += 3U;
            } else {
                out.push_back(static_cast<char>(c0));
                i += 1U;
                continue;
            }
            if (const auto it = cp_to_byte_.find(cp); it != cp_to_byte_.end()) {
                out.push_back(static_cast<char>(it->second));
            } else {
                out += utf8_encode(cp);
            }
        }
        return out;
    }

    void encode_bpe_piece(std::string_view piece, std::vector<std::uint32_t>& out) const {
        std::vector<std::string> syms;
        syms.reserve(piece.size());
        for (const char ch : piece) {
            syms.push_back(byte_to_utf8_[static_cast<std::uint8_t>(ch)]);
        }
        while (syms.size() >= 2U) {
            std::uint32_t best_rank = std::numeric_limits<std::uint32_t>::max();
            std::size_t best_idx = syms.size();
            for (std::size_t i = 0U; i + 1U < syms.size(); ++i) {
                const auto it = merge_ranks_.find(syms[i] + " " + syms[i + 1U]);
                if (it != merge_ranks_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx == syms.size()) break;
            syms[best_idx] += syms[best_idx + 1U];
            syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_idx + 1U));
        }
        for (const auto& s : syms) {
            if (const auto it = token_to_id_.find(s); it != token_to_id_.end()) {
                out.push_back(it->second);
            }
        }
    }
};

std::vector<std::uint32_t> parse_csv_u32(std::string_view s) {
    std::vector<std::uint32_t> out;
    std::string tmp(s);
    for (char& ch : tmp) {
        if (ch == ',') ch = ' ';
    }
    std::istringstream iss(tmp);
    std::uint64_t v = 0ULL;
    while (iss >> v) out.push_back(static_cast<std::uint32_t>(v));
    return out;
}

bool check_finite_logits(const std::vector<float>& logits, float& min_v, float& max_v) {
    min_v = std::numeric_limits<float>::infinity();
    max_v = -std::numeric_limits<float>::infinity();
    for (const float v : logits) {
        if (!std::isfinite(v)) return false;
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }
    return true;
}

// In-process 2-rank loopback all-reduce for --parity-test TP2 verification on a single GPU.
class LocalTp2AllReduce {
public:
    void sum(std::uint32_t rank, float* dev_buf, std::size_t count, void* raw_stream) {
        auto stream = static_cast<hipStream_t>(raw_stream);
        std::vector<float> local(count);
        if (hipMemcpyAsync(local.data(), dev_buf, count * sizeof(float), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            throw std::runtime_error("LocalTp2AllReduce: D2H failed");
        }

        std::vector<float> summed;
        {
            std::unique_lock<std::mutex> lk(mu_);
            const std::uint64_t my_gen = gen_;
            bufs_[rank] = std::move(local);
            ++arrived_;
            if (arrived_ == 2U) {
                if (bufs_[0].size() != bufs_[1].size()) {
                    throw std::runtime_error("LocalTp2AllReduce: rank payload size mismatch");
                }
                sum_buf_.resize(bufs_[0].size());
                for (std::size_t i = 0U; i < sum_buf_.size(); ++i) {
                    sum_buf_[i] = bufs_[0][i] + bufs_[1][i];
                }
                arrived_ = 0U;
                ++gen_;
                cv_.notify_all();
            } else {
                cv_.wait(lk, [&] { return gen_ != my_gen; });
            }
            summed = sum_buf_;
        }

        if (hipMemcpyAsync(dev_buf, summed.data(), count * sizeof(float), hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            throw std::runtime_error("LocalTp2AllReduce: H2D failed");
        }
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::array<std::vector<float>, 2> bufs_{};
    std::vector<float> sum_buf_;
    std::uint32_t arrived_ = 0U;
    std::uint64_t gen_ = 0ULL;
};

// Micro-shape parity test against FP32 CPU oracle (strix::nemotron_cascade3::ref::forward_tokens).
// Covers:
//   1. 3-layer hybrid 'M*E' BF16 prefill + multi-step decode (HIP Graph & eager bitwise parity)
//   2. Load-time in-memory FP16, Q8_0, and INT4 quantization parity
//   3. In-process 2-rank TP2 parity (both tp_split and ep_experts)
//   4. Full head_dim=128, group=16 dense_flash_prefill (32Q/2KV TP1)
int run_micro_parity_test(int device_index) {
    std::printf("=== Nemotron-Cascade-3 HIP vs FP32 Host Oracle Micro-Parity Test ===\n");
    c3::Config cfg{};
    cfg.layers = 3U;
    cfg.hybrid_override_pattern = "M*E";
    cfg.hidden = 64U;
    cfg.vocab = 128U;
    cfg.context = 256U;
    cfg.rms_eps = 1e-5f;
    cfg.tie_word_embeddings = false;
    cfg.mamba_num_heads = 4U;
    cfg.mamba_head_dim = 16U;
    cfg.ssm_state_size = 16U;
    cfg.n_groups = 2U;
    cfg.conv_kernel = 4U;
    cfg.conv_bias = true;
    cfg.chunk_size = 8U;
    cfg.n_routed_experts = 8U;
    cfg.num_experts_per_tok = 2U;
    cfg.n_shared_experts = 1U;
    cfg.moe_intermediate_size = 64U;
    cfg.shared_intermediate_size = 64U;
    cfg.n_group = 1U;
    cfg.topk_group = 1U;
    cfg.norm_topk_prob = true;
    cfg.routed_scaling_factor = 2.5f;
    cfg.num_attention_heads = 4U;
    cfg.num_key_value_heads = 2U;
    cfg.head_dim = 32U;
    cfg.rotary_dim = 0U;
    c3::validate_config(cfg);

    std::mt19937 rng(42U);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    auto fill_vec = [&](std::size_t n, float scale = 1.0f) {
        std::vector<float> v(n);
        for (float& x : v) x = dist(rng) * scale;
        return v;
    };

    ref::BackboneWeights w{};
    w.embeddings = fill_vec(static_cast<std::size_t>(cfg.vocab) * cfg.hidden);
    w.norm_f = fill_vec(cfg.hidden);
    for (float& x : w.norm_f) x = 1.0f + 0.1f * x;
    w.lm_head = fill_vec(static_cast<std::size_t>(cfg.vocab) * cfg.hidden);
    w.layers.resize(3U);

    // Layer 0: Mamba-2
    w.layers[0].kind = c3::LayerKind::mamba2;
    w.layers[0].norm_weight = fill_vec(cfg.hidden);
    for (float& x : w.layers[0].norm_weight) x = 1.0f + 0.1f * x;
    w.layers[0].mamba2.in_proj = fill_vec(static_cast<std::size_t>(cfg.mamba_in_proj_width()) * cfg.hidden, 0.5f);
    w.layers[0].mamba2.out_proj = fill_vec(static_cast<std::size_t>(cfg.hidden) * cfg.mamba_d_inner(), 0.5f);
    w.layers[0].mamba2.conv_weight = fill_vec(static_cast<std::size_t>(cfg.mamba_conv_channels()) * cfg.conv_kernel, 0.5f);
    w.layers[0].mamba2.conv_bias = fill_vec(cfg.mamba_conv_channels(), 0.1f);
    w.layers[0].mamba2.dt_bias = fill_vec(cfg.mamba_num_heads, 0.2f);
    w.layers[0].mamba2.a_log = fill_vec(cfg.mamba_num_heads, 0.3f);
    w.layers[0].mamba2.d = fill_vec(cfg.mamba_num_heads, 0.5f);
    w.layers[0].mamba2.norm_weight = fill_vec(cfg.mamba_d_inner());
    for (float& x : w.layers[0].mamba2.norm_weight) x = 1.0f + 0.1f * x;

    // Layer 1: NoPE GQA Attention
    w.layers[1].kind = c3::LayerKind::attention;
    w.layers[1].norm_weight = fill_vec(cfg.hidden);
    for (float& x : w.layers[1].norm_weight) x = 1.0f + 0.1f * x;
    w.layers[1].attention.q_proj = fill_vec(static_cast<std::size_t>(cfg.attn_q_width()) * cfg.hidden, 0.5f);
    w.layers[1].attention.k_proj = fill_vec(static_cast<std::size_t>(cfg.attn_kv_width()) * cfg.hidden, 0.5f);
    w.layers[1].attention.v_proj = fill_vec(static_cast<std::size_t>(cfg.attn_kv_width()) * cfg.hidden, 0.5f);
    w.layers[1].attention.o_proj = fill_vec(static_cast<std::size_t>(cfg.hidden) * cfg.attn_q_width(), 0.5f);

    // Layer 2: Unary ReLU^2 MoE
    w.layers[2].kind = c3::LayerKind::moe;
    w.layers[2].norm_weight = fill_vec(cfg.hidden);
    for (float& x : w.layers[2].norm_weight) x = 1.0f + 0.1f * x;
    w.layers[2].moe.router_weight = fill_vec(static_cast<std::size_t>(cfg.n_routed_experts) * cfg.hidden, 0.5f);
    w.layers[2].moe.e_score_correction_bias = fill_vec(cfg.n_routed_experts, 0.1f);
    w.layers[2].moe.shared_expert.intermediate = cfg.shared_intermediate_size;
    w.layers[2].moe.shared_expert.up_proj =
        fill_vec(static_cast<std::size_t>(cfg.shared_intermediate_size) * cfg.hidden, 0.5f);
    w.layers[2].moe.shared_expert.down_proj =
        fill_vec(static_cast<std::size_t>(cfg.hidden) * cfg.shared_intermediate_size, 0.5f);
    w.layers[2].moe.experts.resize(cfg.n_routed_experts);
    for (std::uint32_t e = 0U; e < cfg.n_routed_experts; ++e) {
        w.layers[2].moe.experts[e].intermediate = cfg.moe_intermediate_size;
        w.layers[2].moe.experts[e].up_proj =
            fill_vec(static_cast<std::size_t>(cfg.moe_intermediate_size) * cfg.hidden, 0.5f);
        w.layers[2].moe.experts[e].down_proj =
            fill_vec(static_cast<std::size_t>(cfg.hidden) * cfg.moe_intermediate_size, 0.5f);
    }

    const std::vector<std::uint32_t> prompt = {1, 7, 13, 25, 42, 3, 99, 64, 18, 55, 11, 88, 5};
    const std::vector<std::uint32_t> decode_toks = {12, 34, 56, 78};

    auto max_abs_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
        float m = 0.0f;
        for (std::size_t i = 0U; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
        return m;
    };
    auto argmax_cpu = [](const std::vector<float>& v) {
        std::uint32_t best = 0U;
        for (std::uint32_t i = 1U; i < v.size(); ++i) {
            if (v[i] > v[best]) best = i;
        }
        return best;
    };

    // CPU FP32 oracle
    auto cpu_state = ref::init_backbone_state(cfg);
    const auto cpu_pf_logits =
        ref::forward_tokens(cfg, w, prompt, c3::MambaPrefillMode::chunked_ssd, c3::LogitRows::last, cpu_state);
    std::vector<std::vector<float>> cpu_dec_logits_all;
    for (const std::uint32_t tok : decode_toks) {
        const std::array<std::uint32_t, 1> t_arr{tok};
        cpu_dec_logits_all.push_back(
            ref::forward_tokens(cfg, w, t_arr, c3::MambaPrefillMode::step, c3::LogitRows::last, cpu_state));
    }

    // 1. TP1 BF16 + FP16 + Q8_0 + INT4 checks
    const std::array<std::pair<c3::WeightFormat, float>, 4> format_checks{{
        {c3::WeightFormat::bf16, 0.05f},
        {c3::WeightFormat::fp16, 0.05f},
        {c3::WeightFormat::q8_0, 0.08f},
        {c3::WeightFormat::int4, 0.55f},
    }};
    for (const auto& [fmt, tol] : format_checks) {
        c3::HipEngineOptions opts{};
        opts.device_index = device_index;
        opts.max_positions = 128U;
        opts.max_prefill_chunk = 32U;
        opts.weight_format = fmt;
        opts.use_hip_graph = true;
        opts.quiet = true;
        auto eng = c3::HipEngine::from_host_weights(cfg, w, opts);

        const std::uint32_t gpu_pf_tok = eng->prefill(prompt, true);
        std::vector<float> gpu_pf_logits(cfg.vocab);
        eng->copy_last_logits(gpu_pf_logits);
        const float pf_diff = max_abs_diff(cpu_pf_logits, gpu_pf_logits);
        const std::uint32_t cpu_pf_tok = argmax_cpu(cpu_pf_logits);
        std::printf("  [%4s] prefill(13): cpu_tok=%u gpu_tok=%u max_abs_diff=%.6f\n",
                    c3::weight_format_name(fmt), cpu_pf_tok, gpu_pf_tok, pf_diff);
        if (!std::isfinite(pf_diff) || pf_diff > tol || (fmt != c3::WeightFormat::int4 && cpu_pf_tok != gpu_pf_tok)) {
            std::fprintf(stderr, "FAIL: [%s] prefill parity mismatch!\n", c3::weight_format_name(fmt));
            return 1;
        }

        std::vector<float> last_dec_logits(cfg.vocab);
        std::uint32_t last_dec_tok = 0U;
        for (std::size_t s = 0U; s < decode_toks.size(); ++s) {
            const std::uint32_t gpu_dec_tok = eng->decode_step(decode_toks[s], true);
            std::vector<float> gpu_dec_logits(cfg.vocab);
            eng->copy_last_logits(gpu_dec_logits);
            last_dec_logits = gpu_dec_logits;
            last_dec_tok = gpu_dec_tok;
            const float diff = max_abs_diff(cpu_dec_logits_all[s], gpu_dec_logits);
            const std::uint32_t cpu_dec_tok = argmax_cpu(cpu_dec_logits_all[s]);
            if (s + 1U == decode_toks.size()) {
                std::printf("  [%4s] decode[%zu] (graph): cpu_tok=%u gpu_tok=%u max_abs_diff=%.6f\n",
                            c3::weight_format_name(fmt), s, cpu_dec_tok, gpu_dec_tok, diff);
            }
            if (!std::isfinite(diff) ||
                (fmt != c3::WeightFormat::int4 && (diff > tol || cpu_dec_tok != gpu_dec_tok))) {
                std::fprintf(stderr, "FAIL: [%s] decode[%zu] parity mismatch (diff=%.6f > tol=%.6f, cpu=%u gpu=%u)!\n",
                             c3::weight_format_name(fmt), s, diff, tol, cpu_dec_tok, gpu_dec_tok);
                return 1;
            }
        }

        // For INT4, verify tight prefill-vs-decode self-consistency (synthetic random-weight top-2
        // routing can flip vs unquantized FP32, so compare INT4 chunked prefill against INT4 decode).
        if (fmt == c3::WeightFormat::int4) {
            std::vector<std::uint32_t> full_seq = prompt;
            full_seq.insert(full_seq.end(), decode_toks.begin(), decode_toks.end());
            eng->reset();
            const std::uint32_t pf_full_tok = eng->prefill(full_seq, true);
            std::vector<float> pf_full_logits(cfg.vocab);
            eng->copy_last_logits(pf_full_logits);
            const float pf_vs_dec = max_abs_diff(pf_full_logits, last_dec_logits);
            std::printf("  [int4] prefill-vs-decode self-consistency: pf_tok=%u dec_tok=%u max_abs_diff=%.6f\n",
                        pf_full_tok, last_dec_tok, pf_vs_dec);
            if (!std::isfinite(pf_vs_dec) || pf_vs_dec > 0.05f || pf_full_tok != last_dec_tok) {
                std::fprintf(stderr, "FAIL: [int4] prefill-vs-decode self-consistency mismatch (diff=%.6f)!\n",
                             pf_vs_dec);
                return 1;
            }
        }

        // Verify HIP Graph vs eager bitwise agreement on BF16
        if (fmt == c3::WeightFormat::bf16) {
            eng->reset();
            eng->set_use_hip_graph(false);
            (void)eng->prefill(prompt, true);
            std::vector<float> eager_logits(cfg.vocab);
            for (std::uint32_t tok : decode_toks) (void)eng->decode_step(tok, true);
            eng->copy_last_logits(eager_logits);

            eng->reset();
            eng->set_use_hip_graph(true);
            (void)eng->prefill(prompt, true);
            std::vector<float> graph_logits(cfg.vocab);
            for (std::uint32_t tok : decode_toks) (void)eng->decode_step(tok, true);
            eng->copy_last_logits(graph_logits);

            const float ge_diff = max_abs_diff(eager_logits, graph_logits);
            std::printf("  [bf16] HIP Graph vs eager max_abs_diff=%.9f\n", ge_diff);
            if (ge_diff != 0.0f) {
                std::fprintf(stderr, "FAIL: HIP Graph vs eager not bitwise identical!\n");
                return 1;
            }
        }
    }

    // 2. In-process 2-rank TP2 parity (both tp_split and ep_experts)
    for (const c3::MoeTpStrategy strat : {c3::MoeTpStrategy::tp_split, c3::MoeTpStrategy::ep_experts}) {
        LocalTp2AllReduce ar;
        std::array<std::vector<float>, 2> rank_pf_logits;
        std::array<std::vector<float>, 2> rank_dec_logits;
        std::array<std::uint32_t, 2> rank_dec_tok{};
        std::exception_ptr thread_err;
        std::mutex err_mu;

        auto run_rank = [&](std::uint32_t r) {
            try {
                c3::HipEngineOptions opts{};
                opts.device_index = device_index;
                opts.max_positions = 128U;
                opts.max_prefill_chunk = 32U;
                opts.weight_format = c3::WeightFormat::bf16;
                opts.use_hip_graph = false;
                opts.world_size = 2U;
                opts.rank = r;
                opts.moe_tp_strategy = strat;
                opts.quiet = true;
                opts.all_reduce = [&ar, r](float* buf, std::size_t n, void* st, std::uint32_t, std::uint32_t) {
                    ar.sum(r, buf, n, st);
                };
                auto eng = c3::HipEngine::from_host_weights(cfg, w, opts);
                (void)eng->prefill(prompt, true);
                rank_pf_logits[r].resize(cfg.vocab);
                eng->copy_last_logits(rank_pf_logits[r]);

                std::uint32_t last_t = 0U;
                for (std::uint32_t tok : decode_toks) last_t = eng->decode_step(tok, true);
                rank_dec_tok[r] = last_t;
                rank_dec_logits[r].resize(cfg.vocab);
                eng->copy_last_logits(rank_dec_logits[r]);
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!thread_err) thread_err = std::current_exception();
            }
        };

        std::thread t0(run_rank, 0U);
        std::thread t1(run_rank, 1U);
        t0.join();
        t1.join();
        if (thread_err) std::rethrow_exception(thread_err);

        const float pf_diff = max_abs_diff(cpu_pf_logits, rank_pf_logits[0]);
        const float dec_diff = max_abs_diff(cpu_dec_logits_all.back(), rank_dec_logits[0]);
        const float r01_diff = max_abs_diff(rank_dec_logits[0], rank_dec_logits[1]);
        const std::uint32_t cpu_tok = argmax_cpu(cpu_dec_logits_all.back());
        std::printf("  [TP2 %10s] pf_diff=%.6f dec_diff=%.6f r0_vs_r1=%.9f cpu_tok=%u r0_tok=%u\n",
                    c3::moe_tp_strategy_name(strat), pf_diff, dec_diff, r01_diff, cpu_tok, rank_dec_tok[0]);
        if (!std::isfinite(pf_diff) || pf_diff > 0.05f || !std::isfinite(dec_diff) || dec_diff > 0.05f ||
            r01_diff > 1e-6f || rank_dec_tok[0] != cpu_tok || rank_dec_tok[1] != cpu_tok) {
            std::fprintf(stderr, "FAIL: TP2 (%s) parity mismatch!\n", c3::moe_tp_strategy_name(strat));
            return 1;
        }
    }

    // 3. Full head_dim=128, group=16 dense_flash_prefill (32Q/2KV) vs FP32 CPU oracle
    {
        c3::Config fa_cfg = cfg;
        fa_cfg.layers = 1U;
        fa_cfg.hybrid_override_pattern = "*";
        fa_cfg.hidden = 128U;
        fa_cfg.num_attention_heads = 32U;
        fa_cfg.num_key_value_heads = 2U;
        fa_cfg.head_dim = 128U;
        c3::validate_config(fa_cfg);

        ref::BackboneWeights fw{};
        fw.embeddings = fill_vec(static_cast<std::size_t>(fa_cfg.vocab) * fa_cfg.hidden, 0.25f);
        fw.norm_f = fill_vec(fa_cfg.hidden);
        for (float& x : fw.norm_f) x = 1.0f + 0.1f * x;
        fw.lm_head = fill_vec(static_cast<std::size_t>(fa_cfg.vocab) * fa_cfg.hidden, 0.25f);
        fw.layers.resize(1U);
        fw.layers[0].kind = c3::LayerKind::attention;
        fw.layers[0].norm_weight = fill_vec(fa_cfg.hidden);
        for (float& x : fw.layers[0].norm_weight) x = 1.0f + 0.1f * x;
        fw.layers[0].attention.q_proj = fill_vec(static_cast<std::size_t>(fa_cfg.attn_q_width()) * fa_cfg.hidden, 0.15f);
        fw.layers[0].attention.k_proj = fill_vec(static_cast<std::size_t>(fa_cfg.attn_kv_width()) * fa_cfg.hidden, 0.15f);
        fw.layers[0].attention.v_proj = fill_vec(static_cast<std::size_t>(fa_cfg.attn_kv_width()) * fa_cfg.hidden, 0.15f);
        fw.layers[0].attention.o_proj = fill_vec(static_cast<std::size_t>(fa_cfg.hidden) * fa_cfg.attn_q_width(), 0.15f);

        std::vector<std::uint32_t> fa_prompt(32U);
        for (std::uint32_t i = 0U; i < 32U; ++i) fa_prompt[i] = (i * 7U + 3U) % fa_cfg.vocab;

        auto fa_cpu_st = ref::init_backbone_state(fa_cfg);
        const auto fa_cpu_logits =
            ref::forward_tokens(fa_cfg, fw, fa_prompt, c3::MambaPrefillMode::chunked_ssd, c3::LogitRows::last, fa_cpu_st);

        c3::HipEngineOptions fa_opts{};
        fa_opts.device_index = device_index;
        fa_opts.max_positions = 128U;
        fa_opts.max_prefill_chunk = 64U;
        fa_opts.quiet = true;
        auto fa_eng = c3::HipEngine::from_host_weights(fa_cfg, fw, fa_opts);
        const std::uint32_t fa_gpu_tok = fa_eng->prefill(fa_prompt, true);
        std::vector<float> fa_gpu_logits(fa_cfg.vocab);
        fa_eng->copy_last_logits(fa_gpu_logits);

        const float fa_diff = max_abs_diff(fa_cpu_logits, fa_gpu_logits);
        const std::uint32_t fa_cpu_tok = argmax_cpu(fa_cpu_logits);
        std::printf("  [flash 32Q/2KV/D128] cpu_tok=%u gpu_tok=%u max_abs_diff=%.6f\n",
                    fa_cpu_tok, fa_gpu_tok, fa_diff);
        if (!std::isfinite(fa_diff) || fa_diff > 0.05f || fa_cpu_tok != fa_gpu_tok) {
            std::fprintf(stderr, "FAIL: dense_flash_prefill parity mismatch!\n");
            return 1;
        }
    }

    std::printf("PASS: All HIP micro-parity checks passed!\n");
    return 0;
}

void run_benchmarks(c3::HipEngine& eng, std::uint32_t max_positions, const char* profile_name,
                    const char* wire_name, const char* moe_tp_name) {
    const bool print_out = (eng.rank() == 0U);
    if (print_out) {
        std::printf("\n=== Nemotron-Labs-Cascade-3-30B-A3B HIP Benchmarks (%s, TP%u, moe=%s, profile=%s, wire=%s, %s, %s, %d CUs) ===\n",
                    c3::weight_format_name(eng.stats().weight_format), eng.world_size(),
                    moe_tp_name, profile_name, wire_name,
                    eng.stats().device_name.c_str(), eng.stats().gcn_arch_name.c_str(),
                    eng.stats().compute_units);
    }

    const std::vector<std::uint32_t> prefill_lengths = {512U, 2048U, 8192U};
    std::vector<float> logits(eng.config().vocab);

    for (const std::uint32_t len : prefill_lengths) {
        if (len + 64U > eng.config().context || len > max_positions) continue;
        std::vector<std::uint32_t> toks(len);
        for (std::uint32_t i = 0U; i < len; ++i) toks[i] = 100U + (i * 131U) % 50000U;

        eng.reset();
        (void)eng.prefill(toks, true);

        eng.reset();
        const auto t0 = std::chrono::steady_clock::now();
        const std::uint32_t next_tok = eng.prefill(toks, true);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        eng.copy_last_logits(logits);
        float mn = 0.0f, mx = 0.0f;
        const bool ok = check_finite_logits(logits, mn, mx);
        if (print_out) {
            std::printf("  prefill %4u tok: %7.2f ms | %9.1f tok/s | next_tok=%u | logits=[%.2f, %.2f] finite=%s\n",
                        len, sec * 1e3, static_cast<double>(len) / sec, next_tok, mn, mx, ok ? "YES" : "NO");
        }
        if (!ok) throw std::runtime_error("Non-finite logits detected during prefill benchmark!");
    }

    const std::uint32_t prompt_len = 128U;
    const std::uint32_t decode_steps = 64U;
    std::vector<std::uint32_t> prompt(prompt_len);
    for (std::uint32_t i = 0U; i < prompt_len; ++i) prompt[i] = 200U + (i * 37U) % 20000U;

    const std::vector<bool> graph_modes = (eng.world_size() == 1U) ? std::vector<bool>{false, true}
                                                                   : std::vector<bool>{false};
    for (const bool use_graph : graph_modes) {
        eng.set_use_hip_graph(use_graph);
        eng.reset();
        std::uint32_t tok = eng.prefill(prompt, true);

        for (int w = 0; w < 4; ++w) tok = eng.decode_step(tok, true);

        const auto t0 = std::chrono::steady_clock::now();
        for (std::uint32_t s = 0U; s < decode_steps; ++s) {
            tok = eng.decode_step(tok, true);
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double ms_per_step = (sec * 1e3) / static_cast<double>(decode_steps);
        const double tok_per_s = static_cast<double>(decode_steps) / sec;

        eng.copy_last_logits(logits);
        float mn = 0.0f, mx = 0.0f;
        const bool ok = check_finite_logits(logits, mn, mx);
        if (print_out) {
            std::printf("  decode C=1 (%s, %u steps @ ctx=%u..%u): %.3f ms/step | %7.2f tok/s | last_tok=%u | finite=%s\n",
                        use_graph ? "HIP Graph " : "Eager     ",
                        decode_steps, prompt_len + 4U, prompt_len + 4U + decode_steps,
                        ms_per_step, tok_per_s, tok, ok ? "YES" : "NO");
        }
        if (!ok) throw std::runtime_error("Non-finite logits detected during decode benchmark!");
    }
}

void print_usage() {
    std::printf(
        "Usage: strix-hip-nemotron-cascade3 [options]\n"
        "  --model-dir <DIR>            Path to Nemotron-Labs-Cascade-3-30B-A3B safetensors directory\n"
        "  --device <N>                 HIP device index (default: 0)\n"
        "  --weight-format <FMT>        In-memory weight format: bf16 (default), fp16, q8_0, int4\n"
        "  --quantize-lm-head           Also quantize lm_head to --weight-format (default: keep BF16)\n"
        "  --moe-iu4-turbo              Opt-in rotated IU4 W4A4 routed MoE prefill (STRIX_C3_MOE_IU4_TURBO=1)\n"
        "  --iu4-dense-turbo            Opt-in rotated IU4 W4A4 dense + shared expert prefill (STRIX_C3_IU4_DENSE_TURBO=1)\n"
        "  --turbo-iu4-all              Shorthand for --moe-iu4-turbo --iu4-dense-turbo\n"
        "  --tp-world <1|2>             Tensor-parallel world size (default: 1)\n"
        "  --tp-rank <0|1>              Tensor-parallel rank (default: 0)\n"
        "  --tp-link <SPEC>             Pair link spec for TP2 (tcp-listen:P, tcp-connect:H:P, rdma-*, usb4-auto, usb4-gpu)\n"
        "  --moe-tp <STRATEGY>          TP2 MoE sharding: tp_split (default, 1856->928) or ep_experts (128->64/rank)\n"
        "  --profile <exact|turbo>      Execution profile: exact (default, FP32 wire) or turbo (INT8_G256 TP2 wire)\n"
        "  --wire-format <FMT>          TP2 all-reduce wire format: fp32, bf16, int8_g256, or i4b64/int4 (requires --profile turbo; overrides --profile)\n"
        "  --no-lm-tp                   Disable vocab-sharded LM head in TP2 (default: enabled for TP2)\n"
        "  --tp2-graph                  Enable segmented HIP Graph capture for TP2 C=1 decode\n"
        "  --no-fused-norm              Disable fused tp_sum_add + residual + next RMSNorm in TP2 decode/prefill\n"
        "  --ring-chunk-bytes <N>       Cascade-3 direct-ring subchunk cap in bytes (default: 0 for usb4-gpu packed wire, 1048576 otherwise)\n"
        "  --prompt-ids <CSV>           Comma-separated prompt token IDs\n"
        "  --text <STR>                 Prompt text (encoded with model_dir/tokenizer.json)\n"
        "  --max-new-tokens <N>         Greedy tokens to generate (default: 64)\n"
        "  --max-positions <N>          KV cache capacity (default: 16384)\n"
        "  --max-prefill-chunk <N>      Max tokens per prefill chunk (default: 2048; supports 8192)\n"
        "  --no-graph                   Disable HIP Graph capture for C=1 decode\n"
        "  --bench                      Run prefill (512/2K/8K) and C=1 decode benchmarks\n"
        "  --parity-test                Run synthetic micro-shape parity suite (BF16/FP16/Q8_0/INT4/TP2/Flash)\n"
        "  --quiet                      Suppress load progress logs\n");
}

}  // namespace

int main(int argc, char** argv) try {
    std::filesystem::path model_dir;
    std::string prompt_ids_csv;
    std::string prompt_text;
    std::string tp_link;
    std::string profile_name = "exact";
    std::string wire_override;
    std::uint32_t max_new_tokens = 64U;
    c3::HipEngineOptions opts{};
    bool lm_tp_enabled = true;
    bool fused_norm_enabled = true;
    bool ring_chunk_explicit = false;
    bool run_bench = false;
    bool run_parity = false;
    if (const char* ev = strix::envcfg::lookup_unrecorded("STRIX_C3_TP2_GRAPH"); ev && ev[0] == '1') {
        opts.use_tp2_graph = true;
    }
    if (const char* ev = strix::envcfg::lookup_unrecorded("STRIX_C3_MOE_IU4_TURBO"); ev && ev[0] == '1') {
        opts.moe_iu4_turbo = true;
    }
    if (const char* ev = strix::envcfg::lookup_unrecorded("STRIX_C3_IU4_DENSE_TURBO"); ev && ev[0] == '1') {
        opts.iu4_dense_turbo = true;
    }
    if (const char* ev = strix::envcfg::lookup_unrecorded("STRIX_C3_DIRECT_RING_CHUNK"); ev && ev[0] != '\0') {
        opts.max_ring_chunk_bytes = static_cast<std::size_t>(std::stoull(ev));
        ring_chunk_explicit = true;
    }

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        auto next = [&]() -> std::string_view {
            if (++i >= argc) throw std::invalid_argument("missing value for " + std::string(arg));
            return argv[i];
        };
        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else if (arg == "--model-dir") {
            model_dir = next();
        } else if (arg == "--device") {
            opts.device_index = std::stoi(std::string(next()));
        } else if (arg == "--weight-format") {
            opts.weight_format = c3::parse_weight_format(next());
        } else if (arg == "--quantize-lm-head") {
            opts.quantize_lm_head = true;
        } else if (arg == "--moe-iu4-turbo") {
            opts.moe_iu4_turbo = true;
        } else if (arg == "--iu4-dense-turbo") {
            opts.iu4_dense_turbo = true;
        } else if (arg == "--turbo-iu4-all") {
            opts.moe_iu4_turbo = true;
            opts.iu4_dense_turbo = true;
        } else if (arg == "--tp-world") {
            opts.world_size = static_cast<std::uint32_t>(std::stoul(std::string(next())));
        } else if (arg == "--tp-rank") {
            opts.rank = static_cast<std::uint32_t>(std::stoul(std::string(next())));
        } else if (arg == "--tp-link") {
            tp_link = std::string(next());
        } else if (arg == "--moe-tp") {
            opts.moe_tp_strategy = c3::parse_moe_tp_strategy(next());
        } else if (arg == "--profile") {
            profile_name = std::string(next());
            if (profile_name != "exact" && profile_name != "turbo") {
                throw std::invalid_argument("unknown --profile (expected exact or turbo): " + profile_name);
            }
        } else if (arg == "--wire-format") {
            wire_override = std::string(next());
        } else if (arg == "--no-lm-tp") {
            lm_tp_enabled = false;
        } else if (arg == "--tp2-graph") {
            opts.use_tp2_graph = true;
        } else if (arg == "--no-fused-norm") {
            fused_norm_enabled = false;
        } else if (arg == "--ring-chunk-bytes") {
            opts.max_ring_chunk_bytes = static_cast<std::size_t>(std::stoull(std::string(next())));
            ring_chunk_explicit = true;
        } else if (arg == "--prompt-ids") {
            prompt_ids_csv = std::string(next());
        } else if (arg == "--text") {
            prompt_text = std::string(next());
        } else if (arg == "--max-new-tokens") {
            max_new_tokens = static_cast<std::uint32_t>(std::stoul(std::string(next())));
        } else if (arg == "--max-positions") {
            opts.max_positions = static_cast<std::uint32_t>(std::stoul(std::string(next())));
        } else if (arg == "--max-prefill-chunk") {
            opts.max_prefill_chunk = static_cast<std::uint32_t>(std::stoul(std::string(next())));
        } else if (arg == "--no-graph") {
            opts.use_hip_graph = false;
        } else if (arg == "--bench") {
            run_bench = true;
        } else if (arg == "--parity-test") {
            run_parity = true;
        } else if (arg == "--quiet") {
            opts.quiet = true;
        } else {
            throw std::invalid_argument("unknown argument: " + std::string(arg));
        }
    }

    if (run_parity) {
        const int rc = run_micro_parity_test(opts.device_index);
        if (rc != 0 || model_dir.empty()) return rc;
    }

    if (model_dir.empty()) {
        print_usage();
        return 2;
    }

    // Wire TP2 pair communicator when --tp-world 2 is selected.
    enum class TpWireMode : std::uint8_t { fp32 = 0, bf16 = 1, int8_g256 = 2, i4b64 = 3 };
    TpWireMode wire_mode = TpWireMode::fp32;
    const bool is_turbo = (profile_name == "turbo");
#if !defined(STRIX_C3_MOCK_HIP)
    if (!wire_override.empty()) {
        if (wire_override == "fp32" || wire_override == "f32") wire_mode = TpWireMode::fp32;
        else if (wire_override == "bf16") wire_mode = TpWireMode::bf16;
        else if (wire_override == "int8_g256" || wire_override == "int8") wire_mode = TpWireMode::int8_g256;
        else if (wire_override == "i4b64" || wire_override == "int4") {
            if (!is_turbo) {
                throw std::invalid_argument(
                    "strix-hip-nemotron-cascade3: --wire-format i4b64 requires --profile turbo");
            }
            wire_mode = TpWireMode::i4b64;
        }
        else throw std::invalid_argument("unknown --wire-format (expected fp32, bf16, int8_g256, or i4b64): " + wire_override);
    } else if (strix::pair::int8_g256_wire::int8_wire_enabled(is_turbo)) {
        wire_mode = TpWireMode::int8_g256;
    }
#else
    (void)is_turbo;
#endif
    const char* wire_name = (wire_mode == TpWireMode::i4b64) ? "i4b64"
                            : ((wire_mode == TpWireMode::int8_g256) ? "int8_g256"
                            : ((wire_mode == TpWireMode::bf16) ? "bf16" : "fp32"));

    void* d_wire_tx = nullptr;
    void* d_wire_rx = nullptr;
    unsigned* d_i4b64_invalid = nullptr;
    struct WireBufGuard {
        void** tx = nullptr;
        void** rx = nullptr;
        unsigned** i4b64_invalid = nullptr;
        ~WireBufGuard() noexcept {
            if (tx && *tx) (void)hipFree(*tx);
            if (rx && *rx) (void)hipFree(*rx);
            if (i4b64_invalid && *i4b64_invalid) (void)hipFree(*i4b64_invalid);
        }
    } wire_guard{&d_wire_tx, &d_wire_rx, &d_i4b64_invalid};

#if !defined(STRIX_C3_MOCK_HIP)
    std::unique_ptr<strix::dist::Communicator> comm;
    if (opts.world_size > 1U) {
        // Cascade-3-scoped direct-ring default: on usb4-gpu with packed wire (e.g. i4b64), route all sizes over
        // GPU-direct rings natively (ring_chunk_bytes=0 lets Communicator::finish() drive the full 2 MiB direct_cap
        // without runt subchunks or host-path fallback) WITHOUT modifying src/dist_communicator.cpp:2759 globally.
        // Preserves DS41's intentional host-tail default while boosting Cascade-3 PF 8K (+147 tok/s) and Decode C=1 (+10%).
        if (wire_mode != TpWireMode::fp32 && tp_link == "usb4-gpu") {
            if (!ring_chunk_explicit) {
                opts.max_ring_chunk_bytes = 0U;
            }
            if (strix::envcfg::lookup_unrecorded("STRIX_DIST_ROUTE") == nullptr) {
                (void)setenv("STRIX_DIST_ROUTE", "gpu", 0);
            }
        } else if (wire_mode != TpWireMode::fp32 && !ring_chunk_explicit) {
            opts.max_ring_chunk_bytes = 1048576U;
        }
        if (opts.world_size != 2U || opts.rank >= 2U) {
            throw std::invalid_argument("strix-hip-nemotron-cascade3: --tp-world must be 1 or 2 and --tp-rank 0 or 1");
        }
        if (tp_link.empty()) {
            throw std::invalid_argument("strix-hip-nemotron-cascade3: --tp-link is required when --tp-world 2");
        }
        const auto cfg = c3::HipEngine::config_from_hf_json(model_dir / "config.json");
        const std::size_t max_elems = static_cast<std::size_t>(std::max(1U, opts.max_prefill_chunk)) * cfg.hidden;
        auto wire_bytes_for = [wire_mode](std::size_t elems) -> std::size_t {
            if (elems == 0U) return 0U;
            if (wire_mode == TpWireMode::i4b64) {
                return strix::xport::exchange_payload_bytes(strix::xport::ExchangeFormat::i4b64, 1U, elems);
            }
            if (wire_mode == TpWireMode::int8_g256) return strix::pair::int8_g256_wire::wire_bytes(elems);
            if (wire_mode == TpWireMode::bf16) return elems * sizeof(std::uint16_t);
            return elems * sizeof(float);
        };
        const std::size_t max_wire_bytes =
            std::max<std::size_t>(wire_bytes_for(max_elems), static_cast<std::size_t>(cfg.vocab / 2U) * sizeof(float));
        if (hipSetDevice(opts.device_index) != hipSuccess ||
            hipMalloc(&d_wire_rx, max_wire_bytes) != hipSuccess ||
            (wire_mode != TpWireMode::fp32 && hipMalloc(&d_wire_tx, max_wire_bytes) != hipSuccess) ||
            (wire_mode == TpWireMode::i4b64 &&
             (hipMalloc(reinterpret_cast<void**>(&d_i4b64_invalid), sizeof(unsigned)) != hipSuccess ||
              hipMemset(d_i4b64_invalid, 0, sizeof(unsigned)) != hipSuccess))) {
            throw std::runtime_error("strix-hip-nemotron-cascade3: failed to allocate TP2 wire buffers");
        }
        strix::dist::PairOptions po{};
        po.print_receipt = !opts.quiet;
        auto opened = strix::dist::open_pair(tp_link, opts.rank, po);
        const std::size_t direct_cap = opened.direct ? opened.direct->capacity() : 0U;
        const bool ar_breakdown = []() {
            const char* ev = strix::envcfg::lookup_unrecorded("STRIX_C3_AR_BREAKDOWN");
            return ev != nullptr && ev[0] != '\0' && ev[0] != '0';
        }();
        struct ArBreakStats {
            double pack_ms = 0.0;
            double exch_ms = 0.0;
            double unpack_ms = 0.0;
            std::uint64_t calls = 0U;
            std::uint64_t subchunks = 0U;
            std::uint64_t bytes = 0U;
            std::size_t last_count = 0U;
            hipEvent_t e0 = nullptr;
            hipEvent_t e1 = nullptr;
            hipEvent_t e2 = nullptr;
            hipEvent_t e3 = nullptr;
            void ensure_events() {
                if (!e0) {
                    (void)hipEventCreate(&e0);
                    (void)hipEventCreate(&e1);
                    (void)hipEventCreate(&e2);
                    (void)hipEventCreate(&e3);
                }
            }
            void flush_and_print(std::uint32_t rank, std::size_t dcap, std::size_t rcap) {
                if (calls == 0U) return;
                if (rank == 0U) {
                    std::fprintf(stderr,
                                 "[c3-ar-bd count=%zu calls=%llu subchunks=%llu bytes=%llu direct_cap=%zu ring_cap=%zu] "
                                 "pack=%.2f ms exch=%.2f ms unpack=%.2f ms sum=%.2f ms\n",
                                 last_count,
                                 static_cast<unsigned long long>(calls),
                                 static_cast<unsigned long long>(subchunks),
                                 static_cast<unsigned long long>(bytes),
                                 dcap, rcap, pack_ms, exch_ms, unpack_ms, pack_ms + exch_ms + unpack_ms);
                }
                pack_ms = exch_ms = unpack_ms = 0.0;
                calls = subchunks = bytes = 0U;
            }
            ~ArBreakStats() noexcept {
                if (e0) (void)hipEventDestroy(e0);
                if (e1) (void)hipEventDestroy(e1);
                if (e2) (void)hipEventDestroy(e2);
                if (e3) (void)hipEventDestroy(e3);
            }
        };
        auto ar_bd = std::make_shared<ArBreakStats>();
        if (ar_breakdown) {
            ar_bd->ensure_events();
            if (opts.rank == 0U) {
                std::fprintf(stderr, "[c3-ar-bd] enabled direct_cap=%zu ring_chunk_cap=%zu wire=%d\n",
                             direct_cap, opts.max_ring_chunk_bytes, static_cast<int>(wire_mode));
            }
        }
        strix::dist::Group grp{};
        grp.rank = opts.rank;
        grp.world = opts.world_size;
        comm = std::make_unique<strix::dist::Communicator>(
            grp, std::move(opened.host), std::move(opened.direct), max_wire_bytes);

        opts.shard_lm_head_tp = lm_tp_enabled;
        opts.exchange_bytes = [&comm](const void* local_dev, void* remote_dev, std::size_t bytes,
                                      void* raw_stream, std::uint32_t layer_idx, std::uint32_t tag_kind) {
            auto stream = static_cast<hipStream_t>(raw_stream);
            comm->set_next_direct_hint(0U);
            strix::dist::Tag tag{};
            tag.kind = tag_kind;
            tag.layer = layer_idx;
            comm->exchange(stream, local_dev, remote_dev, bytes, tag);
        };

        const std::size_t ring_chunk_cap = opts.max_ring_chunk_bytes;
        const std::uint32_t local_rank = opts.rank;
        auto exchange_direct_subchunked = [&comm, ring_chunk_cap, ar_breakdown, ar_bd](hipStream_t stream,
                                                                   const void* tx_base, void* rx_base,
                                                                   std::size_t total_bytes, std::size_t next_total_bytes,
                                                                   std::size_t align_bytes, strix::dist::Tag tag) {
            const std::size_t aligned_cap =
                std::max<std::size_t>(align_bytes, (ring_chunk_cap / align_bytes) * align_bytes);
            if (ring_chunk_cap == 0U || total_bytes <= ring_chunk_cap) {
                const std::size_t clamped_hint =
                    (ring_chunk_cap > 0U && next_total_bytes > ring_chunk_cap)
                        ? std::min<std::size_t>(aligned_cap, next_total_bytes)
                        : next_total_bytes;
                if (ar_breakdown) {
                    ar_bd->subchunks += 1U;
                    ar_bd->bytes += total_bytes;
                }
                comm->set_next_direct_hint(clamped_hint);
                comm->exchange(stream, tx_base, rx_base, total_bytes, tag);
                return;
            }
            std::size_t off = 0U;
            std::uint64_t sub_idx = 0U;
            while (off < total_bytes) {
                const std::size_t rem = total_bytes - off;
                const std::size_t chunk = (rem <= aligned_cap) ? rem : aligned_cap;
                const std::size_t next_off = off + chunk;
                const std::size_t next_hint = (next_off < total_bytes)
                                                  ? std::min<std::size_t>(aligned_cap, total_bytes - next_off)
                                                  : std::min<std::size_t>(aligned_cap, next_total_bytes);
                strix::dist::Tag sub_tag = tag;
                sub_tag.request = sub_idx++;
                if (ar_breakdown) {
                    ar_bd->subchunks += 1U;
                    ar_bd->bytes += chunk;
                }
                comm->set_next_direct_hint(next_hint);
                comm->exchange(stream,
                               static_cast<const std::byte*>(tx_base) + off,
                               static_cast<std::byte*>(rx_base) + off,
                               chunk, sub_tag);
                off = next_off;
            }
        };

        auto run_exchange_and_pack = [&comm, d_wire_tx, d_wire_rx, d_i4b64_invalid, wire_mode, wire_bytes_for,
                                      exchange_direct_subchunked, ar_breakdown, ar_bd](
                                         float* local_partial, std::size_t count, std::size_t next_count,
                                         hipStream_t stream, std::uint32_t layer_idx, std::uint32_t tag_kind) -> const void* {
            strix::dist::Tag tag{};
            tag.kind = tag_kind;
            tag.layer = layer_idx;
            const std::size_t bytes = wire_bytes_for(count);
            const std::size_t next_bytes = wire_bytes_for(next_count);
            if (ar_breakdown) (void)hipEventRecord(ar_bd->e0, stream);
            if (wire_mode == TpWireMode::fp32) {
                if (ar_breakdown) (void)hipEventRecord(ar_bd->e1, stream);
                exchange_direct_subchunked(stream, local_partial, d_wire_rx, bytes, next_bytes, sizeof(float), tag);
                if (ar_breakdown) (void)hipEventRecord(ar_bd->e2, stream);
                return local_partial;
            }
            if (wire_mode == TpWireMode::bf16) {
                const std::uint32_t blocks =
                    static_cast<std::uint32_t>(std::min<std::size_t>((count + 255U) / 256U, 65535U));
                auto* tx_bf16 = static_cast<std::uint16_t*>(d_wire_tx);
                hipLaunchKernelGGL(tp_pack_bf16_kernel, dim3(blocks), dim3(256U), 0, stream,
                                   local_partial, tx_bf16, count);
                if (const hipError_t err = hipGetLastError(); err != hipSuccess) {
                    throw std::runtime_error(std::string("tp_pack_bf16_kernel: ") + hipGetErrorString(err));
                }
                if (ar_breakdown) (void)hipEventRecord(ar_bd->e1, stream);
                exchange_direct_subchunked(stream, tx_bf16, d_wire_rx, bytes, next_bytes, sizeof(std::uint16_t), tag);
                if (ar_breakdown) (void)hipEventRecord(ar_bd->e2, stream);
                return d_wire_tx;
            }
            if (wire_mode == TpWireMode::int8_g256) {
                auto* tx_u32 = static_cast<std::uint32_t*>(d_wire_tx);
                if (const hipError_t err = strix::xport::int8_g256_wire::enqueue_pack(local_partial, tx_u32, count, stream);
                    err != hipSuccess) {
                    throw std::runtime_error(std::string("int8_g256 enqueue_pack: ") + hipGetErrorString(err));
                }
                if (ar_breakdown) {
                    (void)hipEventRecord(ar_bd->e1, stream);
                    ar_bd->subchunks += 1U;
                    ar_bd->bytes += bytes;
                }
                // int8_g256 has trailing scale array at offset groups*64*4, so exchange whole message atomically.
                comm->set_next_direct_hint(next_bytes);
                comm->exchange(stream, tx_u32, d_wire_rx, bytes, tag);
                if (ar_breakdown) (void)hipEventRecord(ar_bd->e2, stream);
                return d_wire_tx;
            }
            // i4b64: 36 bytes per 64 elements (interleaved blocks -> trivially subchunkable at 36B boundary!)
            const std::size_t total_blocks = strix::dist::block_partials::blocks(count);
            const std::uint32_t blocks =
                static_cast<std::uint32_t>(std::clamp<std::size_t>((total_blocks * 16U + 255U) / 256U, 1U, 512U));
            if (const hipError_t err = hipMemsetAsync(d_i4b64_invalid, 0, sizeof(unsigned), stream); err != hipSuccess) {
                throw std::runtime_error(std::string("i4b64 invalid counter reset: ") + hipGetErrorString(err));
            }
            hipLaunchKernelGGL(tp_pack_i4b64_kernel, dim3(blocks), dim3(256U), 0, stream,
                               local_partial, d_wire_tx, count, d_i4b64_invalid);
            if (const hipError_t err = hipGetLastError(); err != hipSuccess) {
                throw std::runtime_error(std::string("tp_pack_i4b64_kernel: ") + hipGetErrorString(err));
            }
            unsigned invalid_count = 0U;
            if (const hipError_t err =
                    hipMemcpyAsync(&invalid_count, d_i4b64_invalid, sizeof(unsigned), hipMemcpyDeviceToHost, stream);
                err != hipSuccess) {
                throw std::runtime_error(std::string("i4b64 invalid counter copy: ") + hipGetErrorString(err));
            }
            if (const hipError_t err = hipStreamSynchronize(stream); err != hipSuccess) {
                throw std::runtime_error(std::string("i4b64 invalid counter sync: ") + hipGetErrorString(err));
            }
            if (invalid_count != 0U) {
                throw std::runtime_error(
                    "strix-hip-nemotron-cascade3: tp_pack_i4b64_kernel encountered " +
                    std::to_string(invalid_count) + " non-finite (NaN/Inf) lane(s)");
            }
            if (ar_breakdown) (void)hipEventRecord(ar_bd->e1, stream);
            exchange_direct_subchunked(stream, d_wire_tx, d_wire_rx, bytes, next_bytes,
                                       strix::dist::block_partials::kBlockBytes<4>, tag);
            if (ar_breakdown) (void)hipEventRecord(ar_bd->e2, stream);
            return d_wire_tx;
        };

        auto record_ar_bd_done = [ar_breakdown, ar_bd, local_rank, direct_cap, ring_chunk_cap](
                                     hipStream_t stream, std::size_t count) {
            if (!ar_breakdown) return;
            (void)hipEventRecord(ar_bd->e3, stream);
            (void)hipEventSynchronize(ar_bd->e3);
            float p = 0.0f, e = 0.0f, u = 0.0f;
            (void)hipEventElapsedTime(&p, ar_bd->e0, ar_bd->e1);
            (void)hipEventElapsedTime(&e, ar_bd->e1, ar_bd->e2);
            (void)hipEventElapsedTime(&u, ar_bd->e2, ar_bd->e3);
            if (ar_bd->last_count != 0U && ar_bd->last_count != count) {
                ar_bd->flush_and_print(local_rank, direct_cap, ring_chunk_cap);
            }
            ar_bd->last_count = count;
            ar_bd->pack_ms += p;
            ar_bd->exch_ms += e;
            ar_bd->unpack_ms += u;
            ar_bd->calls += 1U;
            if (count >= 2688U * 512U && ar_bd->calls == 52U) {
                ar_bd->flush_and_print(local_rank, direct_cap, ring_chunk_cap);
            }
        };

        auto launch_sum_add = [d_wire_rx, wire_mode, local_rank](
                                  const void* local_wire, float* dst_h, std::size_t count, hipStream_t stream) {
            const void* rank0_w = (local_rank == 0U) ? local_wire : d_wire_rx;
            const void* rank1_w = (local_rank == 0U) ? d_wire_rx : local_wire;
            if (wire_mode == TpWireMode::fp32) {
                const std::size_t work = ((count & 3U) == 0U) ? (count >> 2U) : count;
                const std::uint32_t blocks =
                    static_cast<std::uint32_t>(std::min<std::size_t>((work + 255U) / 256U, 65535U));
                hipLaunchKernelGGL(tp_sum_add_f32_kernel, dim3(blocks), dim3(256U), 0, stream,
                                   dst_h, static_cast<const float*>(rank0_w), static_cast<const float*>(rank1_w), count);
            } else if (wire_mode == TpWireMode::bf16) {
                const std::uint32_t blocks =
                    static_cast<std::uint32_t>(std::min<std::size_t>((count + 255U) / 256U, 65535U));
                hipLaunchKernelGGL(tp_sum_add_bf16_kernel, dim3(blocks), dim3(256U), 0, stream,
                                   dst_h, static_cast<const std::uint16_t*>(rank0_w),
                                   static_cast<const std::uint16_t*>(rank1_w), count);
            } else if (wire_mode == TpWireMode::int8_g256) {
                const std::size_t groups = strix::pair::int8_g256_wire::groups(count);
                hipLaunchKernelGGL(tp_sum_add_int8_g256_kernel, dim3(static_cast<std::uint32_t>(groups)), dim3(64U),
                                   0, stream, dst_h, static_cast<const std::uint32_t*>(rank0_w),
                                   static_cast<const std::uint32_t*>(rank1_w), count, groups);
            } else {
                const std::size_t packets = (count + 3U) / 4U;
                const std::uint32_t blocks =
                    static_cast<std::uint32_t>(std::clamp<std::size_t>((packets + 255U) / 256U, 1U, 512U));
                hipLaunchKernelGGL(tp_sum_add_i4b64_kernel, dim3(blocks), dim3(256U), 0, stream,
                                   dst_h, rank0_w, rank1_w, count);
            }
            if (const hipError_t err = hipGetLastError(); err != hipSuccess) {
                throw std::runtime_error(std::string("tp_sum_add_kernel: ") + hipGetErrorString(err));
            }
        };

        opts.all_reduce_add = [run_exchange_and_pack, launch_sum_add, record_ar_bd_done](
                                  float* local_partial, float* dst_h, std::size_t count, std::size_t next_count,
                                  void* raw_stream, std::uint32_t layer_idx, std::uint32_t tag_kind) {
            auto stream = static_cast<hipStream_t>(raw_stream);
            const void* local_wire = run_exchange_and_pack(local_partial, count, next_count, stream, layer_idx, tag_kind);
            launch_sum_add(local_wire, dst_h, count, stream);
            record_ar_bd_done(stream, count);
        };

        if (fused_norm_enabled) {
            opts.all_reduce_add_norm = [run_exchange_and_pack, launch_sum_add, record_ar_bd_done, d_wire_rx, wire_mode, local_rank](
                                           float* local_partial, float* dst_h, std::size_t count, std::size_t next_count,
                                           const c3::HipNextNormHint& next_norm, void* raw_stream,
                                           std::uint32_t layer_idx, std::uint32_t tag_kind) -> bool {
                auto stream = static_cast<hipStream_t>(raw_stream);
                const void* local_wire = run_exchange_and_pack(local_partial, count, next_count, stream, layer_idx, tag_kind);
                if (next_norm.rows >= 1U && next_norm.norm_weight != nullptr && next_norm.hidden > 0U &&
                    count == static_cast<std::size_t>(next_norm.rows) * static_cast<std::size_t>(next_norm.hidden)) {
                    const void* rank0_w = (local_rank == 0U) ? local_wire : d_wire_rx;
                    const void* rank1_w = (local_rank == 0U) ? d_wire_rx : local_wire;
                    const dim3 grid(next_norm.rows);
                    if (wire_mode == TpWireMode::fp32) {
                        hipLaunchKernelGGL((tp_sum_add_rmsnorm_kernel<0>), grid, dim3(256U), 0, stream,
                                           dst_h, rank0_w, rank1_w, next_norm.norm_weight, next_norm.eps, next_norm.hidden,
                                           next_norm.out_f32, next_norm.out_16, next_norm.emit_f32, next_norm.emit_16,
                                           next_norm.out_is_f16);
                    } else if (wire_mode == TpWireMode::bf16) {
                        hipLaunchKernelGGL((tp_sum_add_rmsnorm_kernel<1>), grid, dim3(256U), 0, stream,
                                           dst_h, rank0_w, rank1_w, next_norm.norm_weight, next_norm.eps, next_norm.hidden,
                                           next_norm.out_f32, next_norm.out_16, next_norm.emit_f32, next_norm.emit_16,
                                           next_norm.out_is_f16);
                    } else if (wire_mode == TpWireMode::int8_g256) {
                        hipLaunchKernelGGL((tp_sum_add_rmsnorm_kernel<2>), grid, dim3(256U), 0, stream,
                                           dst_h, rank0_w, rank1_w, next_norm.norm_weight, next_norm.eps, next_norm.hidden,
                                           next_norm.out_f32, next_norm.out_16, next_norm.emit_f32, next_norm.emit_16,
                                           next_norm.out_is_f16);
                    } else {
                        hipLaunchKernelGGL((tp_sum_add_rmsnorm_kernel<3>), grid, dim3(256U), 0, stream,
                                           dst_h, rank0_w, rank1_w, next_norm.norm_weight, next_norm.eps, next_norm.hidden,
                                           next_norm.out_f32, next_norm.out_16, next_norm.emit_f32, next_norm.emit_16,
                                           next_norm.out_is_f16);
                    }
                    if (const hipError_t err = hipGetLastError(); err != hipSuccess) {
                        throw std::runtime_error(std::string("tp_sum_add_rmsnorm_kernel: ") + hipGetErrorString(err));
                    }
                    record_ar_bd_done(stream, count);
                    return true;
                }
                launch_sum_add(local_wire, dst_h, count, stream);
                record_ar_bd_done(stream, count);
                return false;
            };
        }
    }
#else
    (void)tp_link;
    (void)lm_tp_enabled;
    (void)fused_norm_enabled;
    (void)ring_chunk_explicit;
#endif

    SimpleHfByteBpe tok;
    const auto tok_path = model_dir / "tokenizer.json";
    if (std::filesystem::exists(tok_path)) {
        if (!opts.quiet && opts.rank == 0U) {
            std::fprintf(stderr, "[cascade3-hip] loading tokenizer: %s\n", tok_path.string().c_str());
        }
        (void)tok.load(tok_path);
    }

    auto engine = c3::HipEngine::load_safetensors(model_dir, opts);

    std::vector<std::uint32_t> prompt_ids;
    if (!prompt_ids_csv.empty()) {
        prompt_ids = parse_csv_u32(prompt_ids_csv);
    } else if (!prompt_text.empty()) {
        if (!tok.loaded()) throw std::runtime_error("--text requested but tokenizer.json could not be loaded");
        prompt_ids = tok.encode(prompt_text);
    } else if (!run_bench) {
        if (tok.loaded()) {
            prompt_ids = tok.encode("The capital of France is");
        } else {
            prompt_ids = {1U};
        }
    }

    if (!prompt_ids.empty()) {
        const bool print_out = (engine->rank() == 0U);
        if (print_out) {
            std::printf("\n=== Greedy Generation (%zu prompt tokens, max_new=%u, fmt=%s, TP%u, graph=%s) ===\n",
                        prompt_ids.size(), max_new_tokens, c3::weight_format_name(opts.weight_format),
                        engine->world_size(), engine->using_hip_graph() ? "ON" : "OFF");
            std::printf("Prompt IDs:");
            for (std::size_t i = 0U; i < prompt_ids.size(); ++i) std::printf("%s%u", i ? "," : " ", prompt_ids[i]);
            std::printf("\n");
            if (tok.loaded()) {
                std::printf("Prompt text: %s\n", tok.decode(prompt_ids).c_str());
            }
        }

        // Opt-in context-parallel window_ring prefill (strix/pair/window_ring.hpp, default off until hardware-gated).
        // Window k runs on rank k % 2 through every layer with LinkMux framing and per-layer state_row_bytes /
        // export_state_rows / import_state_rows handoff. Requires world == 2, full unsharded weights on both ranks,
        // and >= 2 prefill windows. Today Cascade-3 TP2 loads only rank-local TP shards (has_full_weights() == false),
        // so STRIX_CASCADE3_PF_WINDOW_RING=1 emits an explicit notice and falls back cleanly to standard prefill.
        const bool pf_window_ring = strix::envcfg::flag("STRIX_CASCADE3_PF_WINDOW_RING", false);
        const std::uint32_t pf_window_width = std::max(1U, opts.max_prefill_chunk);
        const bool ring_has_windows = strix::pair::ring::admits(prompt_ids.size(), pf_window_width);
        const bool ring_prefill = pf_window_ring && engine->world_size() == 2U && engine->has_full_weights() &&
                                  ring_has_windows && engine->config().layers >= 2U;
        if (pf_window_ring && !ring_prefill) {
            std::string reason;
            auto add_reason = [&](const char* r) {
                if (!reason.empty()) reason += ", ";
                reason += r;
            };
            if (engine->world_size() != 2U) add_reason("world != 2");
            if (!engine->has_full_weights()) add_reason("TP shards only (no full weights on both ranks)");
            if (!ring_has_windows) add_reason("prompt too short for >= 2 windows");
            if (engine->config().layers < 2U) add_reason("layers < 2");
            std::fprintf(stderr,
                         "[cascade3-hip] STRIX_CASCADE3_PF_WINDOW_RING=1 ignored (%s); "
                         "falling back to standard prefill (%zu tokens, chunk=%u)\n",
                         reason.c_str(), prompt_ids.size(), pf_window_width);
        }

        const auto t_pf0 = std::chrono::steady_clock::now();
        std::uint32_t next_tok = engine->prefill(prompt_ids, true);
        const double pf_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();

        std::vector<float> logits(engine->config().vocab);
        engine->copy_last_logits(logits);
        float mn = 0.0f, mx = 0.0f;
        if (!check_finite_logits(logits, mn, mx)) {
            throw std::runtime_error("Non-finite logits after prefill!");
        }

        std::vector<std::uint32_t> generated;
        generated.reserve(max_new_tokens);
        generated.push_back(next_tok);

        const auto t_dec0 = std::chrono::steady_clock::now();
        for (std::uint32_t step = 1U; step < max_new_tokens; ++step) {
            if (next_tok == 11U || next_tok == 2U) break;  // <|im_end|> or </s>
            next_tok = engine->decode_step(next_tok, true);
            generated.push_back(next_tok);
        }
        const double dec_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();

        engine->copy_last_logits(logits);
        if (!check_finite_logits(logits, mn, mx)) {
            throw std::runtime_error("Non-finite logits after decode!");
        }

        if (print_out) {
            std::printf("Generated IDs:");
            for (std::size_t i = 0U; i < generated.size(); ++i) std::printf("%s%u", i ? "," : " ", generated[i]);
            std::printf("\n");
            if (tok.loaded()) {
                std::printf("Generated text:\n%s\n", tok.decode(generated).c_str());
            }
            const std::size_t dec_steps = generated.size() > 1U ? (generated.size() - 1U) : 0U;
            std::printf("Timing: prefill=%.2f ms (%zu tok), decode=%.2f ms (%zu steps, %.2f tok/s), logits=[%.2f, %.2f] finite=YES\n",
                        pf_ms, prompt_ids.size(), dec_ms, dec_steps,
                        dec_steps > 0U ? (static_cast<double>(dec_steps) / (dec_ms * 1e-3)) : 0.0, mn, mx);
        }
    }

    if (run_bench) {
        run_benchmarks(*engine, opts.max_positions, profile_name.c_str(), wire_name,
                       c3::moe_tp_strategy_name(opts.moe_tp_strategy));
    }

    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "strix-hip-nemotron-cascade3 error: %s\n", e.what());
    return 1;
}
