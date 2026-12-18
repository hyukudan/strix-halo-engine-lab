#include "strix/cuda/moe_mxfp4.hpp"
#include "strix/moe/declared_exp.hpp"
#include "moe_microscaled_r1.cuh"
#include <cuda_fp16.h>

namespace strix::cuda::core {
namespace {
using namespace ::strix::moe_core::microscaled_r1::cuda_body;
using Operand = packed::PackedOperand<packed::MatrixFormat::mxfp4>;

struct Plane {
    const unsigned char *codes, *scales;
};

template<bool Gate>
__device__ void store(Mxfp4Routes v, unsigned entry, unsigned out, float a, float b) {
    const unsigned slot = v.slots[entry];
    if constexpr (Gate)
        v.act[slot * v.inter + out] = moe::declared_math::swiglu_clamped(a, b, v.limit);
    else v.raw[slot * v.hidden + out] = a;
}

// One warp shares a weight row across up to eight routed entries. Decode
// the unscaled pair to half exactly, widen before scaling and accumulating.
template<bool Gate, unsigned N, bool Single = false>
__device__ void fma_tile(Mxfp4Routes v, Plane w, unsigned first, unsigned end, unsigned out) {
    const unsigned k = Gate ? v.hidden : v.inter, lane = threadIdx.x % 32;
    const unsigned size = v.hidden * v.inter;
    float sum[2][N]{};
    for (unsigned i = lane * 2; i < k; i += 64) {
        float2 weight[2];
#pragma unroll
        for (unsigned p = 0; p < (Gate && !Single ? 2 : 1); ++p) {
            const unsigned pos = 2 * p * size + out * k + i;
            const unsigned bits = e2m1_half_pair(w.codes[pos / 2]);
            const float scale = Operand::decode_scale(w.scales[pos / 32]);
            weight[p] = make_float2(__half2float(__ushort_as_half(bits & 65535U)) * scale,
                                    __half2float(__ushort_as_half(bits >> 16)) * scale);
        }
#pragma unroll
        for (unsigned t = 0; t < N; ++t) {
            if (first + t >= end) continue;
            const float* x = Single ? (Gate ? v.input : v.act) : Gate ? v.input + v.rows[first+t] * k : v.act + v.slots[first+t] * k;
#pragma unroll
            for (unsigned p = 0; p < (Gate && !Single ? 2 : 1); ++p)
                sum[p][t] = fmaf(weight[p].y, x[i+1], fmaf(weight[p].x, x[i], sum[p][t]));
        }
    }
#pragma unroll
    for (unsigned t = 0; t < N; ++t) {
        if (first + t >= end) break;
#pragma unroll
        for (unsigned p = 0; p < (Gate && !Single ? 2 : 1); ++p)
            for (int d = 16; d; d >>= 1) sum[p][t] += __shfl_down_sync(~0U, sum[p][t], d);
        if (!lane) {
            if constexpr (Single && Gate) {
                float a = fmaxf(sum[0][t], 0.f);
                if (v.limit > 0) a = v.limit * tanhf(a / v.limit);
                v.act[out] = a * a;
            } else if constexpr (Single) v.raw[out] = sum[0][t];
            else store<Gate>(v, first+t, out, sum[0][t], sum[1][t]);
        }
    }
}


template<bool First>
__global__ void two_matrix_row(Mxfp4Routes v) {
    const unsigned size = v.hidden * v.inter;
    const auto* base = v.arena + (First ? 0 : Operand::row_bytes(size));
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 32;
    fma_tile<First, 1, true>(v, {base, base + size/2}, 0, 1, row);
}

#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
// mxf8f6f4 stores each nibble in bits 5:2 of an eight-bit container.
__device__ unsigned expand4(const unsigned char* ptr) {
    unsigned x = *reinterpret_cast<const unsigned short*>(ptr);
    x = (x | (x << 8)) & 0x00ff00ffU;
    return ((x | (x << 4)) & 0x0f0f0f0fU) << 2;
}

template<bool Gate>
__device__ void mma_tile(Mxfp4Routes v, Plane w, unsigned first, unsigned end, unsigned out) {
    const unsigned k = Gate ? v.hidden : v.inter;
    const unsigned g = (threadIdx.x / 4) % 8, t = threadIdx.x % 4;
    const unsigned entry = min(first + g, end - 1);
    const float* x = Gate ? v.input + v.rows[entry] * k : v.act + v.slots[entry] * k;
    float acc[2][4]{};
    for (unsigned i = 0; i < k; i += 32) {
        float amax = 0, vals[8];
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            vals[j] = x[i + 4*t + j%4 + 16*(j/4)];
            amax = fmaxf(amax, fabsf(vals[j]));
        }
        amax = fmaxf(amax, __shfl_xor_sync(~0U, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(~0U, amax, 2));
        const unsigned sb = min(254U, max(1U, (__float_as_uint(amax / 448.f) + 0x7fffffU) >> 23));
        unsigned b[2]{};
#pragma unroll
        for (unsigned j = 0; j < 8; j += 2) {
            unsigned short pair;
            const float scale = __uint_as_float(sb << 23);
            asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(pair) : "f"(vals[j+1]/scale), "f"(vals[j]/scale));
            b[j/4] |= unsigned(pair) << (8*(j%4));
        }
#pragma unroll
        for (unsigned p = 0; p < (Gate ? 2 : 1); ++p) {
            const unsigned pos = 2*p*v.hidden*v.inter + (out+g)*k + i;
            const auto* a = w.codes + pos/2 + 2*t;
            const unsigned sa = w.scales[(pos + (t%2)*8*k)/32];
            auto& c = acc[p];
            asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X"
                         ".f32.e2m1.e4m3.f32.ue8m0 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
                         : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                         : "r"(expand4(a)), "r"(expand4(a+4*k)), "r"(expand4(a+8)), "r"(expand4(a+4*k+8)),
                           "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
        }
    }
#pragma unroll
    for (unsigned j = 0; j < 4; ++j)
        if (first + 2*t + j%2 < end)
            store<Gate>(v, first+2*t+j%2, out+g+8*(j/2), acc[0][j], acc[1][j]);
}
#endif

template<bool Gate, bool Fast>
__global__ void grouped(Mxfp4Routes v) {
    const unsigned group = v.first + blockIdx.y;
    if (group >= *v.counts) return;
    const unsigned id = v.experts[group];
    const unsigned slot = v.slot_of ? unsigned(v.slot_of[id]) : id;
    const unsigned size = v.hidden * v.inter;
    const auto* base = v.arena + size_t(slot) * 3 * Operand::row_bytes(size);
    Plane w{base + (Gate ? 0 : size/2), base + 3*size/2 + (Gate ? 0 : size/32)};
    const unsigned out = (blockIdx.x * 4 + threadIdx.x/32) * (Fast ? 16 : 1);
    const unsigned end = v.begins[group+1];
    for (unsigned i = v.begins[group]; i < end; i += 8) {
        if constexpr (Fast) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
            mma_tile<Gate>(v, w, i, end, out);
#else
            __trap();
#endif
        } else if (end-i == 1) fma_tile<Gate,1>(v, w, i, end, out);
        else fma_tile<Gate,8>(v, w, i, end, out);
    }
}
} // namespace

cudaError_t enqueue_mxfp4_squared_row(Mxfp4Routes v, cudaStream_t st) {
    if (!v.hidden || !v.inter || v.hidden % 64 || v.inter % 64 || v.hidden > UINT32_MAX / v.inter ||
        !v.arena || !v.input || !v.act || !v.raw || !(v.limit >= 0)) return cudaErrorInvalidValue;
    two_matrix_row<true><<<v.inter/4,128,0,st>>>(v);
    if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
    two_matrix_row<false><<<v.hidden/4,128,0,st>>>(v);
    return cudaGetLastError();
}

cudaError_t enqueue_mxfp4(Mxfp4Routes v, cudaStream_t st, bool fast) {
    if (!v.groups || !v.hidden || !v.inter || v.hidden%64 || v.inter%64 || !v.input)
        return cudaErrorInvalidValue;
    const unsigned tile = fast ? 64 : 4;
    const dim3 gate(v.inter/tile, v.groups), down(v.hidden/tile, v.groups);
    if (fast) grouped<true,true><<<gate,128,0,st>>>(v);
    else grouped<true,false><<<gate,128,0,st>>>(v);
    if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
    if (fast) grouped<false,true><<<down,128,0,st>>>(v);
    else grouped<false,false><<<down,128,0,st>>>(v);
    return cudaGetLastError();
}
} // namespace strix::cuda::core
